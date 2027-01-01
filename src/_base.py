"""Shared scikit-learn context preparation and ensemble inference for Neu."""

from __future__ import annotations

from abc import ABC, abstractmethod
from numbers import Integral
from pathlib import Path
from threading import Lock
from typing import Literal

import numpy as np
import torch
from sklearn.base import BaseEstimator
from sklearn.utils import check_random_state
from sklearn.utils.validation import check_is_fitted, validate_data

from .config import config
from .memory import (
    MemoryEstimate,
    MemoryEstimator,
    estimate_classifier_memory,
    prefer_host_cache,
)
from .model import KVCache, Neu

Thinking = Literal["instant", "medium", "high", "max"]
_LOOP_RANGES = {
    "instant": (1, 1),
    "medium": (1, 4),
    "high": (5, 8),
    "max": (8, 8),
}


def _loop_counts(thinking: Thinking, draws: np.ndarray) -> tuple[int, ...]:
    """Map fixed uniform draws to integers in the chosen log-uniform interval."""
    if thinking not in _LOOP_RANGES:
        raise ValueError(f"thinking must be one of {tuple(_LOOP_RANGES)}")
    low, high = _LOOP_RANGES[thinking]
    if low == high:
        return (low,) * len(draws)
    # A bin [k, k + 1) gets probability proportional to log((k + 1) / k).
    log_depth = np.log(low) + draws * np.log((high + 1) / low)
    return tuple(np.floor(np.exp(log_depth)).clip(low, high).astype(int).tolist())


def _checkpoint(model_path: str | Path | None, task: str) -> Path:
    if model_path is not None:
        return Path(model_path).expanduser().resolve()
    checkpoint = Path(__file__).resolve().parents[1] / "ckpt" / f"neu-{task}.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"Missing Neu {task} checkpoint at {checkpoint}. "
            "Install the 500K weights there or pass model_path explicitly."
        )
    return checkpoint


def _load_network(
    *,
    task: Literal["classification", "regression"],
    model_path: str,
    device: str,
) -> Neu:
    """Load a frozen Neu network independently of any fitted context."""
    state = torch.load(model_path, map_location="cpu", weights_only=True)
    with torch.random.fork_rng(devices=[]):
        model = Neu(config(task=task))
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise ValueError(
            f"Incompatible Neu {task} checkpoint: {model_path}. "
            "Use the matching architecture and weights."
        ) from exc
    return model.eval().requires_grad_(False).to(device)


def _validation_input(X):
    # Keep DataFrame column names while preventing nullable numeric dtypes
    # from coercing adjacent string categories to floats during validation.
    if hasattr(X, "columns") and any(not isinstance(dt, np.dtype) for dt in X.dtypes):
        return X.astype(object).where(X.notna(), np.nan)
    return X


def _categorical_mask(X, values, categorical_features):
    """Resolve original feature positions before dropping constant columns."""
    n_features = values.shape[1]
    if categorical_features is None:
        if hasattr(X, "columns"):
            return np.array([dtype.kind in "bOUS" for dtype in X.dtypes])
        if values.dtype.kind == "O":
            return np.array(
                [
                    any(isinstance(v, (str, bytes, bool)) for v in col)
                    for col in values.T
                ]
            )
        return np.full(n_features, values.dtype.kind in "bUS")

    mask = np.zeros(n_features, dtype=bool)
    names = list(getattr(X, "columns", ()))
    for feature in categorical_features:
        if isinstance(feature, str):
            if feature not in names:
                raise ValueError(f"Unknown categorical column: {feature}")
            feature = names.index(feature)
        if (
            not isinstance(feature, Integral)
            or isinstance(feature, bool)
            or not 0 <= feature < n_features
        ):
            raise ValueError(
                "categorical_features must contain valid column indices or names"
            )
        mask[feature] = True
    return mask


class _CacheRuntime:
    """Per-estimator state that must never follow a serialized network.

    SharedWeights saves vars(estimator) directly. Slots keep the derived
    tensors out of its attribute walk, and pickle rebuilds an empty runtime
    without touching a live prediction's locks or cache snapshot.
    """

    __slots__ = ("caches", "lock")
    caches: tuple[KVCache, ...]

    def __init__(self):
        self.lock = Lock()

    def __reduce__(self):
        return type(self), ()


class _NeuEstimator(BaseEstimator, ABC):
    """Share a frozen model across feature and target views of a fitted context."""

    _task: Literal["classification", "regression"]

    def __init__(
        self,
        *,
        model_path: str | Path | None = None,
        n_estimators: int = 8,
        thinking: Thinking = "max",
        categorical_features=None,
        device: str = "auto",
        batch_size: int = 512,
        random_state=0,
        kv_cache: bool = False,
    ) -> None:
        self.model_path = model_path
        self.n_estimators = n_estimators
        self.thinking = thinking
        self.categorical_features = categorical_features
        self.device = device
        self.batch_size = batch_size
        self.random_state = random_state
        self.kv_cache = kv_cache

    def __getstate__(self):
        state = super().__getstate__().copy()
        state.pop("_cache_runtime", None)
        return state

    def __setstate__(self, state):
        # Estimators saved before context limits used the complete table.
        state.setdefault("max_context_size", None)
        super().__setstate__(state)
        if hasattr(self, "model_"):
            self._cache_runtime = _CacheRuntime()

    @property
    def _cache_lock(self):
        return self._cache_runtime.lock

    @property
    def kv_caches_(self) -> tuple[KVCache, ...]:
        # The slot stays unset until all members finish building their caches.
        return self._cache_runtime.caches

    @kv_caches_.setter
    def kv_caches_(self, caches: tuple[KVCache, ...]) -> None:
        self._cache_runtime.caches = caches

    def set_params(self, **params):
        super().set_params(**params)
        if self.kv_cache is False:
            self.clear_cache()
        return self

    def clear_cache(self):
        """Drop caches for future calls. In-flight predictions keep their snapshot."""
        runtime = getattr(self, "_cache_runtime", None)
        if runtime is not None:
            with runtime.lock:
                if hasattr(runtime, "caches"):
                    del runtime.caches
        return self

    def _retain_caches(self, builds, groups: int) -> tuple[KVCache, ...]:
        """Offload completed views immediately, without first accumulating them on CUDA."""
        result = []
        offload = False
        for cache in builds:
            if not result and self.device_.type == "cuda":
                # The first view is already included in the live allocation.
                offload = prefer_host_cache(self.device_, (groups - 1) * cache.nbytes)
            result.append(cache.offload() if offload else cache)
            del cache
        return tuple(result)

    @property
    def cache_size_bytes_(self) -> int:
        """Total tensor storage retained by the fitted ensemble's KV caches."""
        check_is_fitted(self, "model_")
        return sum(cache.nbytes for cache in getattr(self, "kv_caches_", ()))

    def estimate_memory(
        self,
        query_rows: int | None = None,
        *,
        thinking: Thinking | None = None,
        kv_cache: bool | None = None,
        sdpa: Literal["math", "fused"] = "math",
    ) -> MemoryEstimate:
        """Estimate bytes before CPU offload without building or extending caches.

        query_rows counts query rows and defaults to batch_size. Overrides
        are hypothetical. Disabling caching here assumes all caches are released.
        Estimates use the fitted recipe and its projection precision.
        Large CUDA requests may hold the token buffer and some cached K/V
        in host RAM, so these totals are not a minimum VRAM requirement.
        Choose "fused" only if SDPA avoids materializing attention matrices.
        """
        check_is_fitted(self, "model_")
        if query_rows is None:
            query_rows = self.batch_size
        if (
            isinstance(query_rows, bool)
            or not isinstance(query_rows, Integral)
            or query_rows < 1
        ):
            raise ValueError("query_rows must be a positive integer")
        counts = _loop_counts(
            self.thinking if thinking is None else thinking, self._draws
        )
        use_cache = self.kv_cache if kv_cache is None else kv_cache
        if not isinstance(use_cache, bool):
            raise TypeError("kv_cache must be a boolean")
        caches = getattr(self, "kv_caches_", ()) if use_cache else ()
        if self._task == "classification":
            return estimate_classifier_memory(
                self, counts, caches, use_cache, query_rows, sdpa
            )
        precision = {}
        if caches:
            key, value = caches[0].loops[0][0]
            precision = {"key_dtype": key.dtype, "value_dtype": value.dtype}
        estimator = MemoryEstimator(self.model_, sdpa=sdpa, **precision)
        transient = not use_cache and not self._constant_target
        widths = [view.size(1) for view in self._context]
        plan = estimator.estimate(
            context_rows=self.context_size_,
            context_bytes=self._context_bytes(),
            n_features=max(widths),
            query_rows=min(query_rows, self.batch_size),
            loop_counts=(max(counts),) if transient else counts,
            kv_cache=True if transient else use_cache,
            cached_loops=tuple(cache.num_loops for cache in caches) or None,
            constant_target=self._constant_target,
        )
        if self._constant_target:
            return plan
        # Each sampled member may retain a different set of nonconstant columns.
        retained = (
            ()
            if transient
            else tuple(
                estimator.estimate_cache(
                    self.context_size_,
                    width,
                    max(depth, caches[i].num_loops) if caches else depth,
                )
                for i, (width, depth) in enumerate(zip(widths, counts, strict=True))
            )
        )
        per_row = len(counts) * self.model_.config.num_quantiles * 4
        staging = query_rows * per_row
        reduction = min(query_rows, self.batch_size) * per_row
        # Sorting produces int64 indices. Sample-specific target inversion
        # also materializes double-precision predictions before trimming.
        reduction *= 6 if self._sample_stats is not None else 4
        return MemoryEstimate(
            plan.model_bytes,
            plan.context_bytes,
            retained,
            plan.prefill_peak_bytes + (staging if transient else 0),
            staging + max(plan.predict_peak_bytes, plan.resident_bytes + reduction),
        )

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        return tags

    @property
    def loop_counts_(self) -> tuple[int, ...]:
        """Current default loop count for each fitted ensemble member."""
        check_is_fitted(self, "model_")
        return _loop_counts(self.thinking, self._draws)

    @abstractmethod
    def _encode_target(self, y, cfg: config) -> np.ndarray:
        """Prepare context labels and fit any task-specific target transformation."""

    @abstractmethod
    def _fit_context(self, X, values, labels, rng, model: Neu) -> None:
        """Fit the task-specific input recipe and ensemble."""

    def fit(self, X, y):
        """Load the model and store labeled context without updating its weights."""
        # A failed refit must not pair a previous model with new preprocessing.
        self.clear_cache()
        for attr in ("model_", "category_encoder_", "_recipe", "_members"):
            if hasattr(self, attr):
                delattr(self, attr)
        sizes = ("n_estimators", "batch_size")
        if self.max_context_size is not None:
            sizes += ("max_context_size",)
        for name in sizes:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.thinking not in _LOOP_RANGES:
            raise ValueError(f"thinking must be one of {tuple(_LOOP_RANGES)}")
        if not isinstance(self.kv_cache, bool):
            raise TypeError("kv_cache must be a boolean")

        values, y = validate_data(
            self,
            _validation_input(X),
            y,
            dtype=None,
            ensure_all_finite="allow-nan",
            ensure_min_samples=2,
            y_numeric=self._task == "regression",
        )
        cfg = config(task=self._task)
        labels = self._encode_target(y, cfg)

        self.categorical_mask_ = _categorical_mask(X, values, self.categorical_features)
        device = self.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device_ = torch.device(device)
        self.model_path_ = _checkpoint(self.model_path, self._task)
        model = _load_network(
            task=self._task, model_path=str(self.model_path_), device=str(self.device_)
        )

        rng = check_random_state(self.random_state)
        self._draws = rng.random_sample(self.n_estimators)
        self._fit_context(X, values, labels, rng, model)
        # A mixed DataFrame can have a large temporary object array. Do not
        # retain it alongside the encoder bands and the fitted view caches.
        del values
        self._cache_runtime = _CacheRuntime()
        self.model_ = model
        if self.kv_cache:
            try:
                self._prepare_caches(self.loop_counts_)
            except Exception:
                del self.model_
                raise
        return self

    def _sample_context(self, n_rows, rng):
        if self.max_context_size is None or n_rows <= self.max_context_size:
            return None
        # Match the Arena sampling order on every device without advancing
        # torch's global RNG or changing the draws for the ensemble views.
        seed = (
            int(self.random_state)
            if isinstance(self.random_state, Integral)
            else int(rng.randint(2**31))
        )
        generator = torch.Generator(device="cpu").manual_seed(seed)
        count = int(self.n_estimators) * int(self.max_context_size)
        indices = torch.empty(count, dtype=torch.long, device="cpu")
        for start in range(0, count, n_rows):
            draw = torch.randperm(n_rows, generator=generator, device="cpu")
            chunk = indices[start : start + n_rows]
            chunk.copy_(draw[: len(chunk)])
        return indices.view(int(self.n_estimators), -1).to(self.device_)


class _RegressionEstimator(_NeuEstimator):
    """Per-member regression contexts and query-independent projection caches."""

    @property
    def context_size_(self) -> int:
        check_is_fitted(self, "model_")
        return self._context[0].size(0)

    def _context_bytes(self):
        size = self._recipe.fitted_bytes() + sum(t.nbytes for t in self._context)
        size += self._labels.nbytes
        if self._sample_stats is not None:
            size += sum(t.nbytes for t in self._sample_stats)
        for group in (self._recipe.masks, self._recipe.orders, self._recipe.signs):
            size += sum(t.nbytes for t in group)
        if self._context_indices is not None:
            size += self._context_indices.nbytes
        return size

    def _build_member(self, i, depth):
        labels = self._labels if self._context_indices is None else self._labels[i]
        return self.model_.build_cache(
            self._context[i].unsqueeze(0),
            (self._target_signs[i] * labels).unsqueeze(0),
            self._recipe.masks[i].unsqueeze(0),
            num_loops=depth,
        )

    @torch.inference_mode()
    def _prepare_caches(self, counts) -> tuple[KVCache, ...]:
        """Build one complete set of views, even on concurrent cold starts."""
        if self._constant_target:
            return ()
        with self._cache_lock:
            if not hasattr(self, "kv_caches_"):
                self.kv_caches_ = self._retain_caches(
                    (self._build_member(i, depth) for i, depth in enumerate(counts)),
                    len(counts),
                )
            return self.kv_caches_

"""Scikit-learn interface for Neu in-context quantile regression."""

from __future__ import annotations

from numbers import Integral
from pathlib import Path

import numpy as np
import torch
from sklearn.base import RegressorMixin
from sklearn.utils.validation import check_is_fitted, validate_data

from . import memory
from ._base import Thinking, _loop_counts, _RegressionEstimator, _validation_input
from .config import config
from .preprocess import FeaturePreprocessor, _frame


class NeuRegressor(RegressorMixin, _RegressionEstimator):
    """Predict a continuous target from a labeled context using frozen Neu weights.

    Parameters
    ----------
    model_path : str or Path, optional
        Native Neu regression state_dict. Defaults to the 500K regressor in
        ckpt/neu-regression.pt.
    n_estimators : int, default=8
        Number of views. Members cycle through four feature transforms,
        select up to 500 columns in Latin order and draw target and feature
        signs. Each prediction is transformed back before aggregation.
    thinking : {"instant", "medium", "high", "max"}, default="max"
        Loop counts are 1, 1-4, 5-8 and 8 respectively. Each member reuses
        its log-uniform draw across batches and prediction calls.
    categorical_features : sequence of int or str, optional
        Original column indices or DataFrame names. Inferred by default.
    device : str, default="auto"
        PyTorch device. Auto selects CUDA if available and CPU otherwise.
    batch_size : int, default=512
        Maximum real queries per batch, independent of the context limit.
    max_context_size : int or None, default=200000
        Maximum labeled rows per ensemble member. None uses every training
        row. Larger tables are shuffled in repeated passes at fit time and
        each member takes a consecutive slice. All query rows are predicted.
    random_state : int, RandomState or None, default=0
        Controls context sampling, loop draws, column permutations and target signs.
    kv_cache : bool, default=False
        Cache context projections for each view at fit time. Deeper predictions
        extend the cache. Use clear_cache() to release the extra memory.
        Large ensembles keep projections in CPU RAM and stage one view at a
        time. Without persistent caching, one temporary view is reused
        across batches and released before the next member.

    Attributes
    ----------
    quantile_levels_ : ndarray
        Probability levels for the columns of predict_quantiles.
    loop_counts_ : tuple of int
        Effective depths of the fitted ensemble at the current thinking level.
    model_path_ : Path
        Checkpoint selected at fit time.
    context_size_ : int
        Number of training rows selected for each ensemble member.

    Notes
    -----
    Each member fits preprocessing on its selected training rows.
    The fitted estimator retains the transformed training data and reuses
    the same member samples across batches and cache rebuilds.
    Serializing the estimator also serializes that data. Per quantile level,
    floor(0.2 * n_estimators) predictions are trimmed from each tail.
    """

    _task = "regression"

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
        max_context_size: int | None = 200_000,
    ):
        super().__init__(
            model_path=model_path,
            n_estimators=n_estimators,
            thinking=thinking,
            categorical_features=categorical_features,
            device=device,
            batch_size=batch_size,
            random_state=random_state,
            kv_cache=kv_cache,
        )
        self.max_context_size = max_context_size

    def _encode_target(self, y, cfg: config) -> np.ndarray:
        values = np.ascontiguousarray(y, dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError("Input y contains NaN or infinity")
        self.quantile_levels_ = np.arange(1, cfg.num_quantiles + 1) / (
            cfg.num_quantiles + 1
        )
        self.target_mean_ = float(values.mean())
        self.target_scale_ = float(values.std(ddof=0))
        if self.target_scale_ < 1e-8:
            self.target_scale_ = 1.0
        self._constant_target = bool(np.all(values == values[0]))
        if self._constant_target:
            self.target_mean_ = float(values[0])
        return values

    @torch.no_grad()
    def _fit_context(self, X, values, labels, rng, model):
        seed = (
            int(self.random_state)
            if isinstance(self.random_state, Integral)
            else int(rng.randint(2**31))
        )
        generator = torch.Generator(self.device_).manual_seed(seed)
        # SDM draws one target sign per member before drawing feature signs.
        flips = torch.stack(
            [
                torch.empty(1, 1, device=self.device_).bernoulli_(
                    0.5, generator=generator
                )
                for _ in range(self.n_estimators)
            ]
        )
        self._target_signs = tuple((1 - 2 * flips.flatten()).to(torch.int8).tolist())
        self._context_indices = self._sample_context(len(values), rng)
        self._recipe = FeaturePreprocessor(self.device_, self.n_estimators)
        explicit = (
            self.categorical_mask_ if self.categorical_features is not None else None
        )
        with torch.autocast(self.device_.type, enabled=False):
            self._context = self._recipe.fit_transform(
                X,
                values,
                explicit,
                generator,
                context_indices=self._context_indices,
                fit_on_sample=True,
            )
        self.categorical_mask_ = self._recipe.categorical_mask.copy()
        self.feature_mask_ = self._recipe.input_mask()
        self._labels = torch.as_tensor(labels, device=self.device_)
        self._sample_stats = None
        if self._context_indices is None:
            self._labels = (
                (self._labels - self.target_mean_) / self.target_scale_
            ).float()
        else:
            # The old capped runner samples X and y together, then fits the
            # target transform separately for each member.
            target = self._labels[self._context_indices]
            mean = target.mean(1, keepdim=True)
            scale = target.std(1, correction=0, keepdim=True)
            scale.masked_fill_(scale == 0, 1)
            self._labels = ((target - mean) / scale).float()
            self._sample_stats = (mean.unsqueeze(-1), scale.unsqueeze(-1))

    @torch.inference_mode()
    def _predict(self, X, thinking, reduce_batch=None):
        check_is_fitted(self, "model_")
        counts = _loop_counts(
            self.thinking if thinking is None else thinking, self._draws
        )
        values = validate_data(
            self,
            _validation_input(X),
            reset=False,
            dtype=None,
            ensure_all_finite="allow-nan",
        )
        frame = _frame(X, values)
        n = len(frame)
        batch = int(self.batch_size)
        width = len(self.quantile_levels_)
        if self._constant_target:
            output = np.broadcast_to(np.float64(self.target_mean_), (n, width))
            return output if reduce_batch is None else reduce_batch(output)

        caches = self._prepare_caches(counts) if self.kv_cache else None
        # Keep one transient context live across *all* query batches. Spill
        # member outputs instead of rebuilding the context for each window.
        shape = (len(counts), n, width)
        host = self.device_.type == "cuda" and (
            len(counts) * n * width * 4 > memory.available_cuda_bytes(self.device_) // 8
        )
        predictions = memory.allocate_staging(
            shape, dtype=torch.float32, device=self.device_, host=host
        )
        tile = batch * max(1, (4 * 2**20) // (batch * frame.shape[1]))
        for i, depth in enumerate(counts):
            cache = self._build_member(i, depth) if caches is None else caches[i]
            for start in range(0, n, tile):
                with torch.autocast(self.device_.type, enabled=False):
                    queries = self._recipe.transform_member(
                        frame.iloc[start : start + tile], i
                    )
                if start == 0 and cache.on_host:
                    cache = cache.stage(self.model_, queries[None, :1], depth)
                for offset in range(0, len(queries), batch):
                    query = queries[offset : offset + batch]
                    size = len(query)
                    if size < 4 and query.device.type == "cpu":
                        query = torch.cat((query, query[-1:].expand(4 - size, -1)))
                    raw = self.model_.predict_cached(
                        query[None], cache, num_loops=depth
                    )[0, :size]
                    dest = start + offset
                    predictions[i, dest : dest + size].copy_(
                        (self._target_signs[i] * raw).sort(dim=-1).values
                    )
                    del query, raw
                del queries
            del cache

        results = []
        for block in predictions.split(batch, dim=1):
            output = self._aggregate(block.to(self.device_)).cpu().numpy()
            results.append(output if reduce_batch is None else reduce_batch(output))
        return np.concatenate(results, axis=0)

    def _aggregate(self, predictions):
        # With sampled contexts, invert each member's scale before trimming.
        if self._sample_stats is not None:
            mean, scale = self._sample_stats
            predictions = mean + scale * predictions
        cut = int(0.2 * len(predictions))
        if cut:
            predictions = predictions.sort(dim=0).values[cut:-cut]
        quantiles = predictions.mean(dim=0, dtype=torch.float64)
        if self._sample_stats is not None:
            return quantiles
        return self.target_mean_ + self.target_scale_ * quantiles

    def predict(self, X, *, thinking: Thinking | None = None) -> np.ndarray:
        """Approximate the conditional mean by averaging the equally spaced quantiles."""
        return self._predict(X, thinking, lambda q: q.mean(axis=1))

    def predict_quantiles(
        self, X, quantiles=None, *, thinking: Thinking | None = None
    ) -> np.ndarray:
        """Return [n_samples, n_levels] quantiles in the original target units.

        By default return the full grid. Requested probabilities must lie within
        the trained grid. Intermediate levels use linear interpolation.
        """
        check_is_fitted(self, "model_")
        if quantiles is None:
            return self._predict(X, thinking)

        levels = np.atleast_1d(np.asarray(quantiles, dtype=np.float64))
        grid = self.quantile_levels_
        if (
            levels.ndim != 1
            or not levels.size
            or not np.isfinite(levels).all()
            or (levels < grid[0]).any()
            or (levels > grid[-1]).any()
        ):
            raise ValueError(
                f"quantiles must be a nonempty vector in [{grid[0]}, {grid[-1]}]"
            )

        positions = np.interp(levels, grid, np.arange(len(grid)))
        lower = np.floor(positions).astype(int)
        upper = np.ceil(positions).astype(int)
        weight = positions - lower

        def select(q):
            return q[:, lower] + weight * (q[:, upper] - q[:, lower])

        return self._predict(X, thinking, select)

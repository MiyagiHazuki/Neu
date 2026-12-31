"""Scikit-learn interface to the Stage 1 Neu classifier."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path

import numpy as np
import torch
from sklearn.base import ClassifierMixin
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted, validate_data

from ._base import Thinking, _loop_counts, _NeuEstimator, _validation_input
from .config import config
from .model import KVCache, Neu
from .preprocess import ClassificationPreprocessor

# Output coding adapted for Neu from NVIDIA Structured Data Models and
# TabPFN Extensions. See the License section of README.md for attribution and terms.
def _draw_codebook(
    classes: int, capacity: int, generator: torch.Generator
) -> torch.Tensor:
    """Balance class coverage, then maximize minimum pairwise Hamming distance."""
    rest = capacity - 1
    tasks = max(math.ceil(classes / rest), 4 * math.ceil(math.log(classes, capacity)))
    trials = 50 if classes <= 200 else 1
    device = generator.device
    books = torch.full((trials, tasks, classes), rest, dtype=torch.long, device=device)
    coverage = torch.zeros(trials, classes, device=device)
    for task in books.unbind(1):
        jitter = torch.rand(trials, classes, device=device, generator=generator)
        chosen = (coverage + 0.1 * jitter).argsort(1)[:, :rest]
        symbols = torch.rand(trials, rest, device=device, generator=generator).argsort(
            1
        )
        task.scatter_(1, chosen, symbols)
        coverage.scatter_add_(1, chosen, torch.ones_like(symbols, dtype=coverage.dtype))
    if trials == 1:
        return books[0]
    i, j = torch.triu_indices(classes, classes, offset=1, device=device)
    distance = torch.zeros(trials, i.numel(), dtype=torch.long, device=device)
    for task in books.unbind(1):
        distance += task[:, i] != task[:, j]
    score = distance.amin(1) * (i.numel() * tasks + 1) + distance.sum(1)
    return books.index_select(0, score.argmax().view(1))[0]


def _decode(logits: torch.Tensor, codes: torch.Tensor) -> torch.Tensor:
    """Average class log probabilities only across tasks that isolate that class."""
    ids = codes[:, None, :].expand(-1, logits.size(-2), -1)
    scores = logits.log_softmax(-1).gather(-1, ids)
    active = ids != logits.size(-1) - 1
    return scores.masked_fill(~active, 0).sum(0) / active.sum(0)


def _batch(tensors):
    return tensors[0] if len(tensors) == 1 else torch.stack(list(tensors))


@dataclass
class _MemberBatch:
    members: slice
    context: torch.Tensor
    labels: torch.Tensor
    categorical: torch.Tensor
    columns: torch.Tensor
    codebook: torch.Tensor | None

    def prefill(self, model: Neu, depths: tuple[int, ...]) -> KVCache:
        x, y = self.context, self.labels
        if self.codebook is not None:
            y = self.codebook.index_select(1, y)
            x = x.expand(len(self.codebook), *x.shape)
        return model.build_cache(
            x, y, self.categorical, num_loops=max(depths[self.members])
        )

    def predict(self, model, queries, cache, depths, chunk_size):
        order = depths[self.members]
        x = _batch(queries[self.members])
        if self.codebook is not None:
            x = x.expand(len(self.codebook), *x.shape)
        parts = []
        for part in x.split(chunk_size, dim=-2):
            scores = {}
            for depth in dict.fromkeys(order):
                logits = model.predict_cached(part, cache, num_loops=depth)
                scores[depth] = (
                    logits[..., : self.columns.size(-1)]
                    if self.codebook is None
                    else _decode(logits, self.codebook)
                )
            parts.append(
                scores[order[0]]
                if len(scores) == 1
                else torch.stack([scores[d][i] for i, d in enumerate(order)])
            )
        logits = torch.cat(parts, dim=-2)
        return [logits] if len(order) == 1 else list(logits.unbind(0))


class NeuClassifier(ClassifierMixin, _NeuEstimator):
    """Classify query rows using an ensemble of labeled Neu contexts.

    Parameters
    ----------
    model_path : str or Path, optional
        Native Neu state_dict without cell corrections. Defaults to the 500K
        classifier in ckpt/neu-classification.pt.
    n_estimators : int, default=8
        Number of views. Transformations and class order are fitted on context
        rows only. Aligned logits are averaged before the final softmax.
    thinking : {"instant", "medium", "high", "max"}, default="max"
        Inference loops per view. The ranges are 1, 1-4, 5-8 and 8 respectively.
    categorical_features : sequence of int or str, optional
        Original feature positions or names. By default Neu infers column types.
    device : str, default="auto"
        CUDA uses FP16 autocast. CPU inference uses FP32.
    batch_size : int, default=2048
        Maximum query rows per forward pass, subject to the recipe's chunk limit.
    random_state : int, RandomState or None, default=0
        Seed for context sampling, view transformations and inference depths.
    kv_cache : bool, default=False
        Retain context projections across predict calls. By default only the
        current estimator batch's projections are kept during prediction.
    max_context_size : int or None, default=200000
        Maximum labeled rows per member. Larger tables are shuffled in
        repeated passes at fit time and each member takes a consecutive
        slice. None uses all training rows. All query rows are predicted.

    Attributes
    ----------
    context_size_ : int
        Number of training rows selected for each ensemble member.

    Notes
    -----
    Preprocessing and class encoding use the full training table. Each
    view uses at most 500 transformed columns. Neu uses error-correcting
    output codes above ten classes. A fitted estimator retains context data.
    """

    _task = "classification"

    def __init__(
        self,
        *,
        model_path: str | Path | None = None,
        n_estimators: int = 8,
        thinking: Thinking = "max",
        categorical_features=None,
        device: str = "auto",
        batch_size: int = 2048,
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

    @property
    def context_size_(self) -> int:
        check_is_fitted(self, "model_")
        return self._members[0].context.size(-2)

    def _encode_target(self, y, cfg: config) -> np.ndarray:
        check_classification_targets(y)
        self.classes_, labels = np.unique(y, return_inverse=True)
        self.n_classes_ = len(self.classes_)
        if self.n_classes_ < 2:
            raise ValueError("NeuClassifier requires at least two classes")
        return labels.astype(np.int64, copy=False)

    @torch.no_grad()
    def _fit_context(self, X, values, labels, rng, model: Neu) -> None:
        # Preserve the draw order: target shifts, feature signs, Latin column
        # permutations, then output codes (only for tasks above head capacity).
        seed = (
            int(self.random_state)
            if isinstance(self.random_state, Integral)
            else int(rng.randint(2**31))
        )
        gen = torch.Generator(self.device_).manual_seed(seed)
        k, count = self.n_classes_, self.n_estimators
        shifts = torch.cat(
            [
                torch.randperm(k, device=self.device_, generator=gen)
                for _ in range(0, count, k)
            ]
        )[:count]
        self._recipe = ClassificationPreprocessor(self.device_, count)
        explicit = (
            self.categorical_mask_ if self.categorical_features is not None else None
        )
        indices = self._sample_context(len(values), rng)
        with torch.autocast(self.device_.type, enabled=False):
            views = self._recipe.fit_transform(
                X, values, explicit, gen, context_indices=indices
            )
        self.categorical_mask_ = self._recipe.categorical_mask.copy()
        rows, width = values.shape
        capacity = model.config.max_num_classes
        streamed = rows >= 10_000 or rows * width >= 750_000
        self._chunk_limit = (
            2048 if streamed or (width <= 250 and k <= capacity) else 1024
        )
        group = 1
        if (
            self.device_.type == "cuda"
            and k <= capacity
            and rows <= 1500
            and rows * width <= 40_000
        ):
            group = min(count, 4)

        target = torch.as_tensor(labels, device=self.device_)
        classes = torch.arange(k, device=self.device_)
        self._class_order = (classes + shifts[:, None]) % k
        self._members = []
        for start in range(0, count, group):
            span = slice(start, min(start + group, count))
            codes = _draw_codebook(k, capacity, gen) if k > capacity else None
            member_labels = []
            for i in range(span.start, span.stop):
                y = target if indices is None else target.index_select(0, indices[i])
                member_labels.append((y - shifts[i]) % k)
            self._members.append(
                _MemberBatch(
                    span,
                    _batch(views[span]),
                    _batch(member_labels),
                    _batch(self._recipe.masks[span]),
                    _batch(self._class_order[span]),
                    codes,
                )
            )
        self._members = tuple(self._members)

    @torch.inference_mode()
    def _prepare_caches(self, counts):
        with self._cache_lock:
            if not hasattr(self, "kv_caches_"):
                with torch.autocast(
                    self.device_.type,
                    dtype=torch.float16,
                    enabled=self.device_.type == "cuda",
                ):
                    self.kv_caches_ = tuple(
                        batch.prefill(self.model_, counts) for batch in self._members
                    )
            return self.kv_caches_

    def predict_proba(self, X, *, thinking: Thinking | None = None) -> np.ndarray:
        """Return probabilities in classes_ order, optionally overriding thinking once."""
        check_is_fitted(self, "model_")
        depths = _loop_counts(
            self.thinking if thinking is None else thinking, self._draws
        )
        values = validate_data(
            self,
            _validation_input(X),
            reset=False,
            dtype=None,
            ensure_all_finite="allow-nan",
        )
        caches = self._prepare_caches(depths) if self.kv_cache else None
        with torch.inference_mode(), torch.autocast(self.device_.type, enabled=False):
            queries = self._recipe.transform(X, values)
            outputs = []
            limit = min(self.batch_size, self._chunk_limit)
            with torch.autocast(
                self.device_.type,
                dtype=torch.float16,
                enabled=self.device_.type == "cuda",
            ):
                for i, batch in enumerate(self._members):
                    cache = (
                        batch.prefill(self.model_, depths)
                        if caches is None
                        else caches[i]
                    )
                    outputs.extend(
                        batch.predict(self.model_, queries, cache, depths, limit)
                    )
                    del cache

            # Reduce in the first member's order, then restore classes_ order.
            first = self._class_order[0]
            align = (first - self._class_order[:, :1]) % self.n_classes_
            logits = torch.stack(outputs)
            aligned = logits.gather(-1, align[:, None, :].expand_as(logits))
            probabilities = aligned.mean(0).softmax(-1)
            return probabilities[:, first.argsort()].float().cpu().numpy()

    def predict(self, X, *, thinking: Thinking | None = None) -> np.ndarray:
        """Return class labels in the original target dtype."""
        probabilities = self.predict_proba(X, thinking=thinking)
        return self.classes_[probabilities.argmax(axis=1)]

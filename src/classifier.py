"""Scikit-learn interface for Neu in-context classification."""

from __future__ import annotations

import numpy as np
import torch
from sklearn.base import ClassifierMixin
from sklearn.utils.multiclass import check_classification_targets

from ._base import (
    Thinking,
    _loop_counts,  # noqa: F401 - preserve the existing sampler import
    _NeuEstimator,
)
from .config import config


class NeuClassifier(ClassifierMixin, _NeuEstimator):
    """Classify using a frozen Neu checkpoint and a fitted table as context.

    Parameters
    ----------
    model_path : str or Path, optional
        Native Neu classification state_dict. By default, use the highest
        numbered neu-classification-step*.pt in the local weights directory.
    n_estimators : int, default=8
        Number of views of the same context. The first preserves column and
        class order. The remaining views permute columns and class codes.
    thinking : {"instant", "medium", "high", "max"}, default="max"
        Inference loops per view. The ranges are 1, 1-4, 5-8 and 8 respectively.
        Each view uses a fixed log-uniform draw, reusable across query batches.
    categorical_features : sequence of int or str, optional
        Original column indices or DataFrame names. By default infer categorical
        columns from string, boolean and categorical types.
    device : str, default="auto"
        PyTorch device. Auto selects CUDA if available and CPU otherwise.
    batch_size : int, default=512
        Maximum number of query rows per forward pass. All context rows are kept.
    random_state : int, RandomState or None, default=0
        Controls the loop draws and feature and class permutations.
    kv_cache : bool, default=False
        Cache context projections for each view at fit time. Deeper predictions
        extend the cache. Use clear_cache() to release the extra memory.

    Attributes
    ----------
    classes_ : ndarray
        Original labels in the column order of predict_proba.
    loop_counts_ : tuple of int
        Effective depths for the current thinking level. Changing thinking
        reuses the same draws and views without refitting.
    model_path_ : Path
        Checkpoint selected at fit time.

    Notes
    -----
    The fitted estimator stores the labeled context. Serializing it also
    serializes the transformed training data. Use 2 to 10 distinct classes.
    """

    _task = "classification"

    def _encode_target(self, y, cfg: config) -> np.ndarray:
        check_classification_targets(y)
        classes, labels = np.unique(y, return_inverse=True)
        if not 2 <= len(classes) <= cfg.max_num_classes:
            raise ValueError(
                f"NeuClassifier requires 2 to {cfg.max_num_classes} classes, got {len(classes)} classes"
            )
        self.classes_ = classes
        self.n_classes_ = len(classes)
        return labels.astype(np.int64, copy=False)

    def _target_view(self, rng, first):
        codes = (
            np.arange(self.n_classes_) if first else rng.permutation(self.n_classes_)
        )
        return torch.as_tensor(codes, dtype=torch.long, device=self.device_)

    def _predict_batch(self, table, counts, caches):
        members = []
        for index, depth in enumerate(counts):
            _, codes = self._views[index]
            logits = self._forward_view(table, index, depth, caches)
            # Select the observed classes in their original order before softmax.
            aligned = logits.index_select(-1, codes)
            members.append(aligned.softmax(dim=-1, dtype=torch.float64))
        return torch.stack(members).mean(dim=0)

    def predict_proba(self, X, *, thinking: Thinking | None = None) -> np.ndarray:
        """Return probabilities in classes_ order, optionally overriding thinking once."""
        return self._predict(X, thinking)

    def predict(self, X, *, thinking: Thinking | None = None) -> np.ndarray:
        """Return class labels in the original target dtype."""
        probabilities = self.predict_proba(X, thinking=thinking)
        return self.classes_[probabilities.argmax(axis=1)]

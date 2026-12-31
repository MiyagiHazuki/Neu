"""Scikit-learn interface for Neu in-context quantile regression."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from sklearn.base import RegressorMixin
from sklearn.utils.validation import check_is_fitted

from ._base import Thinking, _RegressionEstimator
from .config import config


class NeuRegressor(RegressorMixin, _RegressionEstimator):
    """Predict a continuous target from a labeled context using frozen Neu weights.

    Parameters
    ----------
    model_path : str or Path, optional
        Native Neu regression state_dict. Defaults to the 500K regressor in
        ckpt/neu-regression.pt.
    n_estimators : int, default=8
        Number of views. The first preserves column order and target sign.
        Subsequent views permute columns and randomly flip the standardized
        target sign. Each prediction is transformed back before aggregation.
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
    Preprocessing uses the full training table before context sampling.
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
        values = np.asarray(y, dtype=np.float64)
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
        return ((values - self.target_mean_) / self.target_scale_).astype(np.float32)

    def _target_view(self, rng, first):
        return 1 if first or rng.randint(2) == 0 else -1

    def _predict_batch(self, table, counts, caches):
        n_query = len(table)
        if self._constant_target:
            return torch.full(
                (n_query, len(self.quantile_levels_)),
                self.target_mean_,
                dtype=torch.float64,
            )

        # Small CPU projections can use a different reduction order for 1-3 rows.
        # Pad only independent queries, keeping the labeled context unchanged.
        if table.device.type == "cpu" and n_query < 4:
            table = torch.cat((table, table[-1:].expand(4 - n_query, -1)))

        members = []
        for index, depth in enumerate(counts):
            _, sign = self._views[index]
            raw = self._forward_view(table, index, depth, caches)[:n_query]
            # Undo the sign first. Sorting restores the quantile order and
            # corrects any crossings between predicted quantiles.
            members.append((sign * raw).sort(dim=-1).values)

        # Trim across members at each level, keeping the entire quantile grid.
        predictions = torch.stack(members)
        cut = int(0.2 * len(members))
        if cut:
            predictions = predictions.sort(dim=0).values[cut:-cut]
        quantiles = predictions.mean(dim=0, dtype=torch.float64)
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

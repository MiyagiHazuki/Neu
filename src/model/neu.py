"""Neu tabular foundation model for classification and quantile regression."""

import torch
from torch import Tensor, nn

from ..config import config
from .cache import KVCache
from .encoder import TableEncoder
from .icl import LoopedICL
from .statistics import EquivariantSufficiencyHead


class Neu(nn.Module):
    """Encode a table and predict its query rows using the labeled context."""

    def __init__(self, cfg: config) -> None:
        super().__init__()
        self.config = cfg
        self.encoder = TableEncoder(cfg)
        self.icl = LoopedICL(cfg)
        self.sufficiency_head = (
            EquivariantSufficiencyHead(cfg) if cfg.task == "classification" else None
        )

    def forward(
        self,
        x: Tensor,
        y: Tensor,
        categorical_mask: Tensor,
        num_columns: Tensor | None = None,
        *,
        num_loops: int | None = None,
    ) -> Tensor:
        """Predict all rows following the labeled context.

        Args:
            x: Floating-point features [..., rows, columns], context first.
            y: Unpadded context labels [..., train_size]. Use zero-based class
                indices or continuous targets standardized on the context.
            categorical_mask: Boolean mask [..., columns], True for categorical
                features.
            num_columns: Valid column count per table when columns are padded.
            num_loops: Optional inference depth passed to the shared ICL stack.

        Returns:
            FP32 predictions [..., rows - train_size, output_dim]. Classification
            returns logits before softmax. Regression returns quantile predictions
            on the same scale as y.
        """
        rows, statistics = self.encoder(
            x, y, categorical_mask, num_columns, return_statistics=True
        )
        predictions = self.icl(rows, y, num_loops=num_loops)

        if self.sufficiency_head is None:
            return predictions.float()

        # Reuse the context statistics that already conditioned the cells.
        assert statistics is not None
        return self.sufficiency_head.correct_logits(
            predictions, statistics, categorical_mask, num_columns
        )

    @torch.inference_mode()
    def build_cache(
        self,
        x: Tensor,
        y: Tensor,
        categorical_mask: Tensor,
        num_columns: Tensor | None = None,
        *,
        num_loops: int | None = None,
    ) -> KVCache:
        """Encode only labeled rows and cache one K/V pair per block visit."""
        if self.training:
            raise RuntimeError("Call eval() before building a context cache")
        if x.ndim < 2 or x.shape[:-1] != y.shape or not x.size(-2) or not x.size(-1):
            raise ValueError("Expected a nonempty context with one label per row")
        if not x.is_floating_point() or categorical_mask.dtype != torch.bool:
            raise TypeError(
                "Expected floating-point features and a boolean column mask"
            )
        if not categorical_mask.ndim or categorical_mask.size(-1) != x.size(-1):
            raise ValueError("Expected one mask entry per column")
        depth = self.icl.resolve_depth(num_loops)
        rows, encoder = self.encoder.build_cache(x, y, categorical_mask, num_columns)
        initial = self.icl.bridge(rows)
        initial = initial + self.icl.label_embedding(y).to(initial.dtype)
        cache = KVCache.create(self, encoder, initial, depth)
        self.icl.extend_cache(cache, depth)
        return cache

    @torch.inference_mode()
    def predict_cached(
        self, x: Tensor, cache: KVCache, *, num_loops: int | None = None
    ) -> Tensor:
        """Predict only new rows, in the feature order used to build the cache.

        By default use the depth chosen at construction. A deeper request
        extends the cache without changing that default.
        """
        if self.training:
            raise RuntimeError("Call eval() before using a context cache")
        cache.validate(self, x)
        depth = self.icl.resolve_depth(
            cache.default_num_loops if num_loops is None else num_loops
        )
        rows, statistics = self.encoder.from_cache(x, cache.encoder)
        predictions = self.icl.from_cache(rows, cache, depth).float()
        if self.sufficiency_head is not None:
            assert statistics is not None
            predictions = predictions + self.sufficiency_head(
                statistics.features,
                statistics.prior,
                cache.encoder.categorical_mask,
                cache.encoder.num_columns,
            )
        return predictions

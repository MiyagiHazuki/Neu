# Copyright 2026 Google LLC
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from kumo_a/features.py for Neu's configurable classes and padded batches.

"""Context-only class statistics for cell embeddings and classification logits."""

import math
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..config import config
from .cache import ColumnHistograms, Histogram, StatisticsCache

_MAX_QUANTILE_ROWS = 2048


class CellStatistics(NamedTuple):
    """Shared statistics for the cell conditioner and the classification head."""

    features: Tensor  # [..., rows, columns, 3 * classes + 3]
    prior: Tensor  # [..., rows, 1, classes]


def _histogram(buckets: Tensor, labels: Tensor, num_buckets: int) -> Tensor:
    """Count context classes per column and bucket."""
    # buckets: [..., columns, rows], labels: [..., context_rows, classes]
    t, classes = labels.shape[-2:]
    indices = buckets.unsqueeze(-1).expand(*buckets.shape, classes)
    counts = labels.new_zeros((*buckets.shape[:-1], num_buckets, classes))
    source = labels.unsqueeze(-3).expand(*buckets.shape[:-1], t, classes)
    counts.scatter_add_(-2, indices[..., :t, :], source)
    return counts


def _lookup(counts: Tensor, buckets: Tensor) -> Tensor:
    indices = buckets.unsqueeze(-1).expand(*buckets.shape, counts.size(-1))
    return counts.gather(-2, indices).transpose(-3, -2)


def _category_ids(values: Tensor, keys: Tensor) -> Tensor:
    """Group equal values, including a distinct group for missing values."""
    left = torch.searchsorted(keys, values)
    right = torch.searchsorted(keys, values, right=True)
    # An unseen value may have the same insertion index as a known category.
    return left.masked_fill(left == right, keys.size(-1))


def _categorical_counts(x: Tensor, labels: Tensor) -> tuple[Tensor, Histogram]:
    t = labels.size(-2)
    values = x.transpose(-2, -1).nan_to_num(nan=torch.inf).contiguous()
    keys = values[..., :t].sort(dim=-1).values.contiguous()
    buckets = _category_ids(values, keys)
    counts = _histogram(buckets, labels, t + 1)
    return _lookup(counts, buckets), Histogram(keys, counts)


def _quantile_sample(context: Tensor, sizes: Tensor | None) -> Tensor:
    """Select up to 2,048 evenly spaced context rows per table."""
    limit = _MAX_QUANTILE_ROWS
    t = context.size(-2)
    if t <= limit:
        return context
    if sizes is None:
        indices = torch.linspace(0, t - 1, limit, device=context.device).long()
        return context.index_select(-2, indices)

    # Match FP32 linspace rounding from both endpoints for variable context sizes.
    positions = torch.arange(limit, device=context.device)
    end = (sizes[..., None] - 1).float()
    step = end / (limit - 1)
    spaced = torch.where(
        positions < limit // 2, step * positions, end - step * (limit - 1 - positions)
    )
    indices = torch.where(sizes[..., None] > limit, spaced.long(), positions)
    return context.gather(
        -2, indices[..., None].expand(*indices.shape, context.size(-1))
    )


def _numeric_ids(values: Tensor, edges: Tensor) -> Tensor:
    buckets = torch.searchsorted(edges, values.nan_to_num()) + 1
    return buckets.masked_fill_(values.isnan(), 0)


def _numerical_counts(
    x: Tensor, labels: Tensor, grid: Tensor, sizes: Tensor | None
) -> tuple[Tensor, Histogram]:
    """Fit quantile edges on context rows. Bucket zero is reserved for NaNs."""
    sample = _quantile_sample(x[..., : labels.size(-2), :], sizes)
    if sizes is not None:
        positions = torch.arange(sample.size(-2), device=x.device)
        padding = positions[:, None] >= sizes[..., None, None]
        sample = sample.masked_fill(padding, torch.nan)

    mean = sample.nanmean(dim=-2, keepdim=True).nan_to_num()
    filled = torch.where(sample.isnan(), mean, sample)
    if sizes is None:
        edges = torch.quantile(filled, grid, dim=-2)
    else:
        # Missing cells participate after imputation. Padded rows never participate.
        edges = torch.nanquantile(filled.masked_fill(padding, torch.nan), grid, dim=-2)

    edges = edges.movedim(0, -1).contiguous()
    buckets = _numeric_ids(x.transpose(-2, -1).contiguous(), edges)
    counts = _histogram(buckets, labels, grid.numel() + 2)
    return _lookup(counts, buckets), Histogram(edges, counts)


class CellSufficiencyConditioner(nn.Module):
    """Turn leave-one-out class frequencies into a correction for each cell.

    The statistics are independent of the learnable projections. They can also
    be reused by a classification head without recomputing the counts.
    """

    TAUS = (1.0, 5.0, 25.0)

    def __init__(self, cfg: config, *, chunk_cols: int = 32) -> None:
        super().__init__()
        if cfg.task != "classification" or cfg.max_num_classes < 2:
            raise ValueError("Expected a classification task with at least two classes")
        if type(chunk_cols) is not int or chunk_cols < 1:
            raise ValueError("chunk_cols must be a positive integer")

        self.num_classes = cfg.max_num_classes
        self.chunk_cols = chunk_cols
        self.register_buffer("q_grid", torch.arange(1, 32) / 32, persistent=False)

        self.proto_mix = nn.Linear(len(self.TAUS), 1, bias=False)
        with torch.no_grad():
            self.proto_mix.weight.copy_(torch.tensor([[0.2, 0.6, 0.2]]))
        self.proto_gate = nn.Sequential(nn.Linear(5, 32), nn.GELU(), nn.Linear(32, 1))
        nn.init.zeros_(self.proto_gate[-1].weight)
        nn.init.constant_(self.proto_gate[-1].bias, 0.5)

        self.inv_proj = nn.Sequential(
            nn.Linear(5, 64), nn.GELU(), nn.Linear(64, cfg.embedding_dim)
        )
        nn.init.normal_(self.inv_proj[-1].weight, std=0.02)
        nn.init.zeros_(self.inv_proj[-1].bias)

        # Start with the original cell embedding and learn how much to add.
        self.alpha_proto = nn.Parameter(torch.zeros(()))
        self.alpha_inv = nn.Parameter(torch.zeros(()))

    def _features_from_counts(self, counts: Tensor, prior: Tensor) -> Tensor:
        support = counts.sum(dim=-1, keepdim=True)
        probabilities = [(counts + tau * prior) / (support + tau) for tau in self.TAUS]
        middle = probabilities[1]
        entropy = -(middle * middle.clamp_min(1e-7).log()).sum(dim=-1, keepdim=True)
        entropy = entropy / math.log(self.num_classes)
        log_support = support.log1p() / 8.0
        unseen = (support == 0).float()
        return torch.cat([*probabilities, log_support, unseen, entropy], dim=-1)

    @torch.no_grad()
    def statistics(
        self,
        x: Tensor,
        y: Tensor,
        categorical_mask: Tensor,
        num_columns: Tensor | None = None,
        *,
        train_size: int | Tensor | None = None,
        cache: StatisticsCache | None = None,
    ) -> CellStatistics:
        """Compute features [..., rows, columns, 3*K + 3] and priors [..., rows, 1, K].

        x contains raw cells, including NaNs. y contains context labels only,
        optionally padded on the right. K is the configured class count.
        """
        if x.ndim < 2 or y.ndim < 1 or x.size(-1) == 0:
            raise ValueError("Expected a table and its context labels")
        rows, columns = x.shape[-2:]
        if x.shape[:-2] != y.shape[:-1] or not 1 <= y.size(-1) <= rows:
            raise ValueError("Expected context labels matching the table batch")
        if (
            y.dtype not in (torch.int32, torch.int64)
            or categorical_mask.dtype != torch.bool
        ):
            raise TypeError("Expected integer class indices and a boolean column mask")
        if categorical_mask.ndim < 1 or categorical_mask.size(-1) != columns:
            raise ValueError("categorical_mask must have one entry per column")
        categorical = categorical_mask.expand(*x.shape[:-2], columns)
        sizes = None
        if train_size is None:
            train_size = y.size(-1)
        if isinstance(train_size, Tensor):
            if train_size.dtype not in (torch.int32, torch.int64):
                raise TypeError("train_size must contain integers")
            if (
                train_size.device.type == "cpu"
                and ((train_size < 1) | (train_size > y.size(-1))).any()
            ):
                raise ValueError("train_size must be in [1, context_rows]")
            sizes = train_size.to(x.device).expand(x.shape[:-2])
            padding = torch.arange(y.size(-1), device=x.device) >= sizes[..., None]
            y = y.masked_fill(padding, 0)
        elif type(train_size) is int and 1 <= train_size <= y.size(-1):
            y = y[..., :train_size]
        else:
            raise ValueError("train_size must be in [1, context_rows]")

        with torch.autocast(x.device.type, enabled=False):
            labels = F.one_hot(y.long(), self.num_classes).int()
            if sizes is not None:
                labels.masked_fill_(padding[..., None], 0)

            # Subtract the row's own label from both the prior and local counts.
            # Query rows have no label and use the complete context.
            t = labels.size(-2)
            own = F.pad(labels, (0, 0, 0, rows - t))
            totals = labels.sum(dim=-2, keepdim=True)
            if cache is not None:
                cache.prior = (
                    totals.float() / totals.sum(dim=-1, keepdim=True)
                ).unsqueeze(-2)
                cache.chunks.clear()
            others = (totals - own).float()
            total = others.sum(dim=-1, keepdim=True).clamp_min(1)
            prior = (others / total).unsqueeze(-2)

            feature_dim = len(self.TAUS) * self.num_classes + 3
            features = x.new_empty((*x.shape, feature_dim), dtype=torch.float32)
            for start in range(0, columns, self.chunk_cols):
                chunk = slice(start, start + self.chunk_cols)
                values = x[..., chunk].float()
                category = categorical[..., chunk]
                cat_table = num_table = None
                if category.all():
                    counts, cat_table = _categorical_counts(values, labels)
                else:
                    counts, num_table = _numerical_counts(
                        values, labels, self.q_grid.float(), sizes
                    )
                    if category.any():
                        categorical_counts, cat_table = _categorical_counts(
                            values, labels
                        )
                        counts = torch.where(
                            category[..., None, :, None],
                            categorical_counts,
                            counts,
                        )
                if cache is not None:
                    cache.chunks.append(ColumnHistograms(cat_table, num_table))
                counts -= own.unsqueeze(-2)
                features[..., chunk, :] = self._features_from_counts(
                    counts.float(), prior
                )

            if num_columns is not None:
                positions = torch.arange(columns, device=x.device)
                valid = positions < num_columns.to(x.device)[..., None]
                features.masked_fill_(~valid[..., None, :, None], 0)
            return CellStatistics(features, prior)

    def query_statistics(
        self,
        x: Tensor,
        categorical_mask: Tensor,
        num_columns: Tensor | None,
        cache: StatisticsCache,
    ) -> CellStatistics:
        """Look up query cells in the full context, without leave-one-out subtraction."""
        if cache.prior is None:
            raise ValueError("No context statistics in cache")
        prior = cache.prior.expand(*x.shape[:-1], 1, self.num_classes)
        parts = []
        with torch.autocast(x.device.type, enabled=False):
            for i, tables in enumerate(cache.chunks):
                chunk = slice(i * self.chunk_cols, (i + 1) * self.chunk_cols)
                values = x[..., chunk].float().transpose(-2, -1).contiguous()
                counts = None
                if tables.numerical is not None:
                    edges, hist = tables.numerical
                    counts = _lookup(hist, _numeric_ids(values, edges))
                if tables.categorical is not None:
                    keys, hist = tables.categorical
                    ids = _category_ids(values.nan_to_num(nan=torch.inf), keys)
                    cat_counts = _lookup(hist, ids)
                    category = categorical_mask[..., chunk]
                    counts = (
                        cat_counts
                        if counts is None
                        else torch.where(
                            category[..., None, :, None], cat_counts, counts
                        )
                    )
                assert counts is not None
                parts.append(self._features_from_counts(counts.float(), prior))
            features = torch.cat(parts, dim=-2)
            if num_columns is not None:
                valid = (
                    torch.arange(x.size(-1), device=x.device) < num_columns[..., None]
                )
                features.masked_fill_(~valid[..., None, :, None], 0)
        return CellStatistics(features, prior)

    def forward(
        self,
        features: Tensor,
        prior: Tensor,
        categorical_mask: Tensor,
        label_weight: Tensor,
        num_columns: Tensor | None = None,
        out_dtype: torch.dtype = torch.float32,
    ) -> Tensor:
        """Return an additive correction [..., rows, columns, embedding_dim].

        Pass the features and prior from statistics() and the encoder's
        LabelEmbedding.weight. The prototype branch reads these class vectors
        without updating them. Both branches ignore unseen and padded cells.
        """
        with torch.no_grad(), torch.autocast(features.device.type, enabled=False):
            k = self.num_classes
            p1, p5, p25, log_support, unseen, entropy = features.float().split(
                (k, k, k, 1, 1, 1), dim=-1
            )
            # A padded feature vector is all zeros, including its unseen flag.
            visible = (1.0 - unseen) * (log_support > 0)
            if num_columns is not None:
                columns = torch.arange(features.size(-2), device=features.device)
                valid = columns < num_columns.to(features.device)[..., None]
                visible = visible * valid[..., None, :, None]

            deviations = torch.stack(
                [(p - prior.float()) * visible for p in (p1, p5, p25)], dim=-1
            )
            max_deviation = deviations[..., 1].abs().amax(dim=-1, keepdim=True)
            is_cat = categorical_mask[..., None, :, None].expand_as(log_support).float()
            signals = (log_support, visible, 1.0 - entropy, max_deviation, is_cat)
            metadata = torch.cat(signals, dim=-1) * visible

        with torch.autocast(features.device.type, enabled=False):
            mixture = self.proto_mix(deviations).squeeze(-1)
            prototype = mixture @ label_weight.detach().float()
            gate = self.proto_gate(metadata).sigmoid()
            correction = self.alpha_proto * (gate * prototype)
            invariant = self.alpha_inv * (visible * self.inv_proj(metadata))
            return (correction + invariant).to(out_dtype)


class EquivariantSufficiencyHead(nn.Module):
    """Compute an additive logit correction from query-cell statistics.

    The same MLP scores every class. Each column has one gate shared across
    classes, so permuting class indices permutes the corrections identically.
    """

    def __init__(self, cfg: config) -> None:
        super().__init__()
        if cfg.task != "classification" or cfg.max_num_classes < 2:
            raise ValueError("Expected a classification task with at least two classes")
        self.num_classes = cfg.max_num_classes

        self.cls_mlp = nn.Sequential(nn.Linear(8, 32), nn.GELU(), nn.Linear(32, 1))
        nn.init.zeros_(self.cls_mlp[-1].weight)
        nn.init.zeros_(self.cls_mlp[-1].bias)

        self.col_gate = nn.Sequential(nn.Linear(5, 16), nn.GELU(), nn.Linear(16, 1))
        nn.init.zeros_(self.col_gate[-1].weight)
        nn.init.ones_(self.col_gate[-1].bias)

        # The initial classifier exactly preserves the ICL logits.
        self.gamma = nn.Parameter(torch.zeros(()))

    def forward(
        self,
        features: Tensor,
        prior: Tensor,
        categorical_mask: Tensor,
        num_columns: Tensor | None = None,
    ) -> Tensor:
        """Return FP32 logit offsets [..., query_rows, classes] before softmax.

        Use the same categorical mask and valid column counts as the encoder.
        The normalization counts valid columns, including previously unseen values.
        """
        k = self.num_classes
        columns = features.size(-2)
        with torch.autocast(features.device.type, enabled=False):
            p1, p5, p25, log_support, unseen, entropy = features.float().split(
                (k, k, k, 1, 1, 1), dim=-1
            )
            visible = 1.0 - unseen
            valid = None
            if num_columns is None:
                denominator = math.sqrt(columns)
            else:
                widths = num_columns.to(features.device).expand(features.shape[:-3])
                positions = torch.arange(columns, device=features.device)
                valid = (positions < widths[..., None])[..., None, :, None]
                visible = visible * valid
                denominator = widths.float().clamp_min(1).sqrt()[..., None, None]

            # Compare each local class frequency with its context-wide prior.
            base = prior.float().clamp_min(1e-4)
            log1, log5, log25 = [
                ((p + 1e-4) / base).log() * visible for p in (p1, p5, p25)
            ]
            deviation = (p5 - prior.float()) * visible
            confidence = 1.0 - entropy
            is_cat = categorical_mask[..., None, :, None].expand_as(log_support).float()

            # Four class-specific and four class-independent signals per cell.
            shared = torch.cat((log_support, visible, confidence, is_cat), dim=-1)
            class_inputs = torch.cat(
                (
                    log1.unsqueeze(-1),
                    log5.unsqueeze(-1),
                    log25.unsqueeze(-1),
                    deviation.unsqueeze(-1),
                    shared.unsqueeze(-2).expand(*log5.shape, 4),
                ),
                dim=-1,
            )
            scores = log5 + self.cls_mlp(class_inputs).squeeze(-1)

            max_deviation = deviation.abs().amax(dim=-1, keepdim=True)
            signals = (log_support, visible, confidence, max_deviation, is_cat)
            gates = self.col_gate(torch.cat(signals, dim=-1)).sigmoid()
            if valid is not None:
                gates = gates * valid
            return self.gamma * ((gates * scores).sum(dim=-2) / denominator)

    def correct_logits(
        self,
        logits: Tensor,
        statistics: CellStatistics,
        categorical_mask: Tensor,
        num_columns: Tensor | None = None,
    ) -> Tensor:
        """Add offsets for the trailing query rows to the raw ICL logits.

        Pass the full statistics from TableEncoder with return_statistics=True.
        """
        if logits.ndim < 2 or logits.shape[:-2] != statistics.features.shape[:-3]:
            raise ValueError("Logits and statistics must have matching batches")
        queries, classes = logits.shape[-2:]
        rows = statistics.features.size(-3)
        if classes != self.num_classes or not 0 < queries < rows:
            raise ValueError("Expected query-only logits with the correct class count")
        delta = self(
            statistics.features[..., -queries:, :, :],
            statistics.prior[..., -queries:, :, :],
            categorical_mask,
            num_columns,
        )
        return logits.float() + delta

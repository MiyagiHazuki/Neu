"""CUDA chunk sizing and shape-only estimates for Neu inference."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Integral
from typing import TYPE_CHECKING, Literal

import torch

from .config import config

if TYPE_CHECKING:
    from .model import Neu


def chunk_memory_limit(device: torch.device) -> int | None:
    """Target 5% of the process's CUDA capacity per operation."""
    if device.type != "cuda":
        return None
    total = torch.cuda.get_device_properties(device).total_memory
    fraction = torch.cuda.get_per_process_memory_fraction(device)
    return int(total * fraction * 0.05)


def split_size(count: int, item_bytes: int, budget: int) -> int:
    """Balance chunks and process at least one item even if it exceeds the budget."""
    capacity = max(1, budget // item_bytes)
    chunks = (count + capacity - 1) // capacity
    return (count + chunks - 1) // chunks


def _encoder_costs(cfg: config, rows: int, columns: int, cached: bool, dense: bool):
    """FP32 workspace per independent row and column, in bytes."""
    dim, heads = cfg.embedding_dim, cfg.num_encoder_heads
    width = columns + cfg.num_readout_tokens
    points = cfg.num_inducing_points
    # Fourier features, row gate, attention and FFN have separate lifetimes.
    fourier = 5 * cfg.feature_group_size * cfg.num_frequencies * columns
    gate = 8 * dim + 2 * heads * cfg.gate_hidden_dim
    ffn = (5 + 2 * cfg.encoder_ffn_ratio) * dim
    attention = 12 * dim + (2 * heads * width if dense else 0)
    row = max(fourier, width * max(gate, ffn, attention))
    # Column attention uses all rows but only a small bank of inducing points.
    column = 7 * rows * dim
    if dense:
        column += 2 * points * (heads * rows + dim)
    if not cached:
        inducing = (2 + 2 * cfg.encoder_ffn_ratio) * dim
        column = max(column + 3 * points * dim, 3 * rows * dim + inducing * points)
    return 4 * row, 4 * column


def encoder_chunks(
    cfg: config, rows: int, columns: int, budget: int | None, *, cached: bool = False
) -> tuple[int, int]:
    """Choose row and column steps without relying on a specific SDPA kernel."""
    if budget is None:
        return rows, columns
    row, column = _encoder_costs(cfg, rows, columns, cached, dense=True)
    return split_size(rows, row, budget), split_size(columns, column, budget)


@dataclass(frozen=True)
class CacheEstimate:
    """Retained tensor storage of one unpadded ensemble member, in bytes."""

    column_bytes: int
    icl_bytes: int
    pending_bytes: int
    statistics_bytes: int
    metadata_bytes: int

    @property
    def encoder_bytes(self) -> int:
        return self.column_bytes + self.statistics_bytes + self.metadata_bytes

    @property
    def total_bytes(self) -> int:
        return self.encoder_bytes + self.icl_bytes + self.pending_bytes


@dataclass(frozen=True)
class MemoryEstimate:
    """Device totals. A warm cache has zero prefill and grows during prediction."""

    model_bytes: int
    context_bytes: int
    caches: tuple[CacheEstimate, ...]
    prefill_peak_bytes: int
    predict_peak_bytes: int

    @property
    def cache_bytes(self) -> int:
        return sum(cache.total_bytes for cache in self.caches)

    @property
    def resident_bytes(self) -> int:
        return self.model_bytes + self.context_bytes + self.cache_bytes

    @property
    def peak_bytes(self) -> int:
        return max(
            self.resident_bytes, self.prefill_peak_bytes, self.predict_peak_bytes
        )


def _positive(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


class MemoryEstimator:
    """Estimate one unpadded table. Config-only estimates assume no chunking.

    Use the projected K/V dtypes for exact cache storage. FP32 workspace
    estimates exclude fragmentation, library scratch and concurrent requests.
    """

    def __init__(
        self,
        model: config | Neu,
        *,
        sdpa: Literal["math", "fused"] = "math",
        key_dtype: torch.dtype = torch.float32,
        value_dtype: torch.dtype = torch.float32,
    ):
        if sdpa not in ("math", "fused"):
            raise ValueError("sdpa must be 'math' or 'fused'")
        from .model import Neu

        if isinstance(model, config):
            with torch.device("meta"):
                model = Neu(model)
        elif not isinstance(model, Neu):
            raise TypeError("Expected a Neu model or config")
        if not (key_dtype.is_floating_point and value_dtype.is_floating_point):
            raise ValueError("Expected floating-point K/V dtypes")
        self.cfg = model.config
        self._budget = chunk_memory_limit(next(model.parameters()).device)
        self.sdpa = sdpa
        self._kv_size = key_dtype.itemsize + value_dtype.itemsize
        self._state_size = value_dtype.itemsize
        self.model_bytes = sum(
            t.nbytes for t in (*model.parameters(), *model.buffers())
        )
        conditioner = model.encoder.cell_conditioner
        if conditioner is not None:
            self._chunk_cols = conditioner.chunk_cols
            self._edges = conditioner.q_grid.numel()

    def _depth(self, depth: int) -> int:
        depth = _positive(depth, "num_loops")
        if depth > self.cfg.num_loops:
            raise ValueError(f"num_loops cannot exceed {self.cfg.num_loops}")
        return depth

    def _statistics_bytes(
        self, rows: int, columns: int, mask: Sequence[bool] | None
    ) -> int:
        if self.cfg.task == "regression":
            return 0
        classes = self.cfg.max_num_classes
        # FP32 boundaries, int32 counts and one FP32 prior per table.
        numeric = self._edges + (self._edges + 2) * classes
        categorical = rows + (rows + 1) * classes
        if mask is None:
            return 4 * (classes + columns * numeric)
        elements = classes
        for start in range(0, columns, self._chunk_cols):
            chunk = mask[start : start + self._chunk_cols]
            # A mixed chunk stores BOTH histograms for every column in it.
            if any(chunk):
                elements += len(chunk) * categorical
            if not all(chunk):
                elements += len(chunk) * numeric
        return 4 * elements

    def estimate_cache(
        self,
        context_rows: int,
        n_features: int,
        num_loops: int,
        *,
        categorical_mask: Sequence[bool] | None = None,
    ) -> CacheEstimate:
        """Estimate one view in its permuted column order. Default to numeric."""
        rows = _positive(context_rows, "context_rows")
        columns = _positive(n_features, "n_features")
        depth = self._depth(num_loops)
        if categorical_mask is not None:
            if isinstance(categorical_mask, torch.Tensor):
                categorical_mask = categorical_mask.tolist()
            if len(categorical_mask) != columns:
                raise ValueError("Expected one categorical flag per feature")
        cfg = self.cfg
        summaries = columns * cfg.num_inducing_points * cfg.embedding_dim
        states = rows * cfg.icl_dim
        # Only the latest E0, A1, H1, ... are needed to resume a partial run.
        candidates = 1 + 2 * cfg.num_icl_layers if depth < cfg.num_loops else 0
        return CacheEstimate(
            column_bytes=self._kv_size * summaries * cfg.num_encoder_layers,
            icl_bytes=self._kv_size * states * cfg.num_icl_layers * depth,
            pending_bytes=self._state_size * states * candidates,
            statistics_bytes=self._statistics_bytes(rows, columns, categorical_mask),
            metadata_bytes=columns * (4 + 1),  # FP32 imputation mean and bool mask
        )

    def _encoder_peak(self, rows, columns, cached, building=0):
        cfg = self.cfg
        r, c = encoder_chunks(cfg, rows, columns, self._budget, cached=cached)
        row, column = _encoder_costs(cfg, rows, columns, cached, self.sdpa == "math")
        dim = cfg.embedding_dim
        freq = cfg.feature_group_size * cfg.num_frequencies
        projection = 4 * columns * (2 * dim * freq + r * (3 * freq + 2 * dim))
        # A shared buffer replaces the two full input/output copies per block.
        buffer = 0
        if r < rows or c < columns:
            token_row = 4 * (columns + cfg.num_readout_tokens) * dim
            buffer = rows * token_row
            row -= 2 * token_row
            column -= 8 * rows * dim
        # Only readouts are queried once the final layer's K/V are stored.
        previous = building - building // cfg.num_encoder_layers
        return buffer + max(row * r + previous, column * c + previous, projection)

    def _icl_peak(self, rows, context, depth, *, prefill=False, cached=False):
        """Allow for overlapping candidates and K/V already built in earlier loops."""
        cfg = self.cfg
        state = 4 * rows * cfg.icl_dim
        candidates = 1 + 2 * cfg.num_icl_layers
        retained = candidates if depth > 1 or prefill else 1
        if prefill and depth > 1:
            retained += candidates - 1
        if not (prefill or cached):
            retained += 6  # Bridge inputs and packed projections
        scores = (
            4 * context * (2 * cfg.num_icl_heads * rows + cfg.icl_dim)
            if self.sdpa == "math"
            else 0
        )
        block = retained * state + max(
            (4 + 2 * cfg.icl_ffn_ratio) * state, 8 * state + scores
        )
        per_loop = (
            self._kv_size * context * cfg.icl_dim * cfg.num_icl_layers if prefill else 0
        )
        evoke = (4 * candidates + 1) * state if depth > 1 else 0
        return (depth - 1) * per_loop + max(evoke, per_loop + block)

    def estimate(
        self,
        *,
        context_rows: int,
        n_features: int,
        query_rows: int,
        loop_counts: Sequence[int],
        kv_cache: bool = True,
        categorical_masks: Sequence[Sequence[bool]] | None = None,
        cached_loops: Sequence[int] | None = None,
        n_classes: int | None = None,
        constant_target: bool = False,
    ) -> MemoryEstimate:
        """Preview one serial ensemble batch. Masks follow each view's column order.

        Omit cached_loops for a cold build and categorical_masks for numeric data.
        """
        context = _positive(context_rows, "context_rows")
        columns = _positive(n_features, "n_features")
        queries = _positive(query_rows, "query_rows")
        depths = tuple(map(self._depth, loop_counts))
        members = len(depths)
        masks = (None,) * members if categorical_masks is None else categorical_masks
        if not members or len(masks) != members:
            raise ValueError("Expected a depth and optional mask per member")
        if not isinstance(kv_cache, bool):
            raise TypeError("kv_cache must be a boolean")
        if cached_loops is not None:
            if not kv_cache or len(cached_loops) != members:
                raise ValueError("Expected one cached depth per member")
            cached_loops = tuple(map(self._depth, cached_loops))

        cfg = self.cfg
        classes = cfg.max_num_classes if cfg.task == "classification" else 0
        observed = classes if n_classes is None else _positive(n_classes, "n_classes")
        if observed > classes or (classes and observed < 2):
            raise ValueError("Invalid n_classes for this model")
        # Shared table, labels, categorical mask and member permutations.
        inputs = 4 * context * columns + context * (8 if classes else 4) + columns
        context_bytes = inputs + 8 * members * (columns + observed)
        resident = self.model_bytes + context_bytes
        rows = queries if kv_cache else context + queries
        table = 4 * rows * columns
        if constant_target:
            if classes or cached_loops is not None:
                raise ValueError("Constant regression targets have no cache")
            peak = resident + table + (0 if kv_cache else 4 * queries * columns)
            return MemoryEstimate(self.model_bytes, context_bytes, (), 0, peak)

        stats = 4 * (columns * (3 * classes + 3) + classes) if classes else 0

        def view_cache(i, depth):
            return self.estimate_cache(
                context, columns, depth, categorical_mask=masks[i]
            )

        # Prefill builds members in order. Only the current member needs scratch.
        caches = []
        prefill = 0
        if kv_cache:
            for i, depth in enumerate(cached_loops or depths):
                cache = view_cache(i, depth)
                if cached_loops is None:
                    encoder = self._encoder_peak(
                        context, columns, False, cache.column_bytes
                    )
                    icl = self._icl_peak(context, context, depth, prefill=True)
                    build = inputs + cache.statistics_bytes + cache.metadata_bytes
                    build += max(
                        encoder + context * stats,
                        cache.column_bytes + icl + 4 * context * cfg.row_dim,
                    )
                    prefill = max(prefill, resident + build)
                caches.append(cache)
                resident += cache.total_bytes

        output = queries * (8 * observed if classes else 4 * cfg.output_dim)
        head = 4 * queries * (cfg.icl_dim + 2 * cfg.head_hidden_dim + cfg.output_dim)
        if classes:
            head = max(head, 4 * queries * columns * (76 * classes + 8))
        encoder = self._encoder_peak(rows, columns, kv_cache)
        peak = resident
        for i, depth in enumerate(depths):
            live = table + (table if kv_cache else inputs + 4 * queries * columns)
            live += i * output + rows * stats
            peak = max(peak, resident + live + encoder)
            live += 4 * rows * cfg.row_dim
            if cached_loops is not None and depth > cached_loops[i]:
                # Keep the old pending states live until the new prefix is ready.
                old = caches[i]
                growth = (
                    self._icl_peak(context, context, depth, prefill=True)
                    - old.icl_bytes
                )
                peak = max(peak, resident + live + growth)
                caches[i] = view_cache(i, depth)
                resident += caches[i].total_bytes - old.total_bytes
            icl = self._icl_peak(rows, context, depth, cached=kv_cache)
            peak = max(peak, resident + live + max(icl, head))

        # Regression sorts a stack of quantiles, retaining values and int64 indices.
        copies = (
            2 * members + 1
            if classes
            else max(2 * members + 6, 5 * members if members >= 5 else 0)
        )
        peak = max(peak, resident + table + copies * output)
        return MemoryEstimate(
            self.model_bytes, context_bytes, tuple(caches), prefill, peak
        )

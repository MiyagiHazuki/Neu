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
    fraction = torch.cuda.get_per_process_memory_fraction(device.index)
    return int(total * fraction * 0.05)


def available_cuda_bytes(device: torch.device) -> int:
    """Room for new tensors, including allocator reuse within the process cap."""
    free, total = torch.cuda.mem_get_info(device)
    allocated = torch.cuda.memory_allocated(device)
    cap = int(total * torch.cuda.get_per_process_memory_fraction(device.index))
    return max(0, min(cap, free + torch.cuda.memory_reserved(device)) - allocated)


def prefer_host_cache(device: torch.device, ensemble_bytes: int) -> bool:
    """Reserve at least half the available VRAM for encoding and queries."""
    return device.type == "cuda" and ensemble_bytes > available_cuda_bytes(device) // 2


def use_host_storage(
    device: torch.device, extra_bytes: int, *, cache: bool = False
) -> bool:
    """Keep space for the next encoder tile, projections and CUDA workspaces.

    A retained cache can overlap the next member's prefill, so it has a lower
    watermark than a temporary token table. Neither changes model precision.
    """
    if device.type != "cuda":
        return False
    chunk = chunk_memory_limit(device)
    assert chunk is not None
    limit = (12 if cache else 16) * chunk
    return torch.cuda.memory_allocated(device) + extra_bytes > limit


def allocate_staging(shape, *, dtype, device, host: bool) -> torch.Tensor:
    """Allocate a transferable buffer, allowing a fragmented GPU to spill to RAM."""
    if not host:
        try:
            return torch.empty(shape, dtype=dtype, device=device)
        except torch.cuda.OutOfMemoryError:
            if device.type != "cuda":
                raise
    return torch.empty(shape, dtype=dtype, device="cpu")


def split_size(count: int, item_bytes: int, budget: int) -> int:
    """Balance chunks and process at least one item even if it exceeds the budget."""
    capacity = max(1, budget // item_bytes)
    chunks = (count + capacity - 1) // capacity
    return (count + chunks - 1) // chunks


def classifier_chunks(
    cfg: config, x: torch.Tensor, mask: torch.Tensor, budget: int
) -> tuple[int, int, int]:
    """Return the benchmark's embedding, row and column batch limits.

    Embedding chunks preserve table boundaries. Attention chunks span all
    independent rows or columns across the leading dimensions. Their sizes
    affect GEMM rounding in mixed precision.
    """
    dim = cfg.embedding_dim
    rows, columns = x.shape[-2:]
    size = torch.get_autocast_dtype(x.device.type).itemsize
    frequencies = cfg.num_frequencies * cfg.feature_group_size
    fixed = mask.numel() * (4 * frequencies + size * dim * (2 * frequencies + 1))
    per_row = (x.numel() // rows) * 2 * size * (frequencies + dim)
    embedding = max(1, (budget - fixed) // per_row)

    def limit(length: int) -> int:
        return min(65_535, max(1, budget // (8 * size * dim * length)))

    return (
        embedding,
        limit(columns + cfg.num_readout_tokens),
        limit(max(rows, cfg.num_inducing_points)),
    )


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
    metadata_bytes: int

    @property
    def encoder_bytes(self) -> int:
        return self.column_bytes + self.metadata_bytes

    @property
    def total_bytes(self) -> int:
        return self.encoder_bytes + self.icl_bytes + self.pending_bytes


@dataclass(frozen=True)
class MemoryEstimate:
    """Storage before CPU offload. A warm cache has zero prefill.

    Peak estimates assume the full token buffer and all K/V are on-device.
    Cache bytes count both host and device tensors after offload.
    """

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
        # CUDA classification rounds both column projections to the activation
        # dtype. ICL keys still use their own normalization precision.
        self._column_kv_size = (
            2 * value_dtype.itemsize
            if self.cfg.task == "classification" and next(model.parameters()).is_cuda
            else self._kv_size
        )
        self._state_size = value_dtype.itemsize
        self.model_bytes = sum(
            t.nbytes for t in (*model.parameters(), *model.buffers())
        )

    def _depth(self, depth: int) -> int:
        depth = _positive(depth, "num_loops")
        if depth > self.cfg.num_loops:
            raise ValueError(f"num_loops cannot exceed {self.cfg.num_loops}")
        return depth

    def estimate_cache(
        self,
        context_rows: int,
        n_features: int,
        num_loops: int,
        *,
        categorical_mask: Sequence[bool] | None = None,
    ) -> CacheEstimate:
        """Column types do not change retained cache size."""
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
            column_bytes=self._column_kv_size * summaries * cfg.num_encoder_layers,
            icl_bytes=self._kv_size * states * cfg.num_icl_layers * depth,
            pending_bytes=self._state_size * states * candidates,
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
        context_bytes: int | None = None,
    ) -> MemoryEstimate:
        """Estimate one serial ensemble batch. Masks follow each view's column order.

        Omit cached_loops for a cold build and categorical_masks for numeric data.
        For subsampled views, context_rows counts rows per member and context_bytes
        includes the full retained table and its sampling indices.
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
        if context_bytes is None:
            context_bytes = inputs + 8 * members * (columns + observed)
        else:
            context_bytes = _positive(context_bytes, "context_bytes")
        resident = self.model_bytes + context_bytes
        rows = queries if kv_cache else context + queries
        table = 4 * rows * columns
        if constant_target:
            if classes or cached_loops is not None:
                raise ValueError("Constant regression targets have no cache")
            peak = resident + table + (0 if kv_cache else 4 * queries * columns)
            return MemoryEstimate(self.model_bytes, context_bytes, (), 0, peak)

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
                    build = inputs + cache.metadata_bytes
                    build += max(
                        encoder,
                        cache.column_bytes + icl + 4 * context * cfg.row_dim,
                    )
                    prefill = max(prefill, resident + build)
                caches.append(cache)
                resident += cache.total_bytes

        output = queries * (8 * observed if classes else 4 * cfg.output_dim)
        head = 4 * queries * (cfg.icl_dim + 2 * cfg.head_hidden_dim + cfg.output_dim)
        encoder = self._encoder_peak(rows, columns, kv_cache)
        peak = resident
        for i, depth in enumerate(depths):
            live = table + (table if kv_cache else inputs + 4 * queries * columns)
            live += i * output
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


def estimate_classifier_memory(est, counts, caches, retain, query_rows, sdpa):
    """Estimate batched classifier projections, including temporary one-batch caches.

    Persistent K/V bytes are exact. Workspace excludes pandas and recipe fitting.
    Use the retained projections' precision or the current inference precision.
    ECOC shares one categorical mask across codes.
    """
    if not isinstance(retain, bool):
        raise TypeError("kv_cache must be a boolean")
    key_dtype = value_dtype = torch.float32
    if caches:
        key, value = caches[0].loops[0][0]
        key_dtype, value_dtype = key.dtype, value.dtype
    elif torch.is_autocast_enabled(est.device_.type):
        value_dtype = torch.get_autocast_dtype(est.device_.type)
    planner = MemoryEstimator(
        est.model_, sdpa=sdpa, key_dtype=key_dtype, value_dtype=value_dtype
    )
    query_rows = min(query_rows, est.batch_size, est._chunk_limit)
    sizes = []
    context = sum(
        t.nbytes
        for m in est._members
        for t in (m.context, m.labels, m.categorical, m.codebook)
        if t is not None
    )
    resident = planner.model_bytes + context
    prefill = peak = 0
    for i, group in enumerate(est._members):
        n, width = group.context.shape[-2:]
        depth = max(counts[group.members])
        previous = caches[i].num_loops if caches else 0
        total_depth = max(depth, previous)
        members = group.members.stop - group.members.start
        copies = members if group.codebook is None else len(group.codebook)
        one = planner.estimate_cache(n, width, total_depth)
        col = copies * one.column_bytes
        size = CacheEstimate(
            column_bytes=col,
            icl_bytes=copies * one.icl_bytes,
            pending_bytes=copies * one.pending_bytes,
            metadata_bytes=width * (4 * copies + members),
        )
        if retain:
            sizes.append(size)
        # Context projections are built transiently even without a persistent cache.
        if not caches:
            workspace = max(
                planner._encoder_peak(n, width, False),
                planner._icl_peak(n, n, depth, prefill=True),
            )
            prefill = max(prefill, resident + size.total_bytes + copies * workspace)
        if previous and depth > previous:
            peak = max(
                peak,
                resident
                + caches[i].nbytes
                + copies * planner._icl_peak(n, n, depth, prefill=True),
            )
        workspace = max(
            planner._encoder_peak(query_rows, width, True),
            planner._icl_peak(query_rows, n, depth, cached=True),
        )
        peak = max(peak, resident + size.total_bytes + copies * workspace)
        if retain:
            resident += size.total_bytes
    return MemoryEstimate(planner.model_bytes, context, tuple(sizes), prefill, peak)

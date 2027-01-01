"""Inference-only context state for a single Neu ensemble member."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from threading import Lock
from typing import NamedTuple

import torch
from torch import Tensor, nn

from .. import memory


class ProjectedKV(NamedTuple):
    """Normalized keys and projected values in [..., length, heads, head_dim]."""

    key: Tensor
    value: Tensor

    def to(self, device: torch.device) -> ProjectedKV:
        # Finish host copies before publishing a snapshot to other readers.
        return ProjectedKV(
            self.key.to(device, non_blocking=device.type == "cuda"),
            self.value.to(device, non_blocking=device.type == "cuda"),
        )


class _LoopState(NamedTuple):
    """One complete, append-only prefix and the states needed to extend it."""

    loops: tuple[tuple[ProjectedKV, ...], ...]
    pending: tuple[Tensor, ...]
    ready: torch.cuda.Event | None = None

    def wait(self, device: torch.device) -> None:
        if self.ready is not None:
            torch.cuda.current_stream(device).wait_event(self.ready)


@dataclass
class EncoderCache:
    categorical_mask: Tensor
    num_columns: Tensor | None
    impute_mean: Tensor
    columns: list[ProjectedKV] = field(default_factory=list)

    def column_slice(self, layer: int, part: slice) -> ProjectedKV:
        """Column K/V end with [columns, inducing points, heads, head_dim]."""
        k, v = self.columns[layer]
        return ProjectedKV(k[..., part, :, :, :], v[..., part, :, :, :])

    def store_columns(self, layer: int, part: slice, kv: ProjectedKV) -> None:
        """Fill a layer in column order without concatenating copies of its K/V."""
        width = self.categorical_mask.size(-1)
        if kv.key.size(-4) == width:
            self.columns.append(kv)
            return
        if part.start == 0:
            shape = (*kv.key.shape[:-4], width, *kv.key.shape[-3:])
            self.columns.append(
                ProjectedKV(kv.key.new_empty(shape), kv.value.new_empty(shape))
            )
        target = self.column_slice(layer, part)
        target.key.copy_(kv.key)
        target.value.copy_(kv.value)


def _signature(model: nn.Module) -> tuple:
    # Tensor versions also change on in-place updates and load_state_dict().
    return tuple(
        (id(p), p.device, p.dtype, None if p.is_inference() else p._version)
        for p in (*model.parameters(), *model.buffers())
    )


def _precision(device: str) -> torch.dtype | None:
    return (
        torch.get_autocast_dtype(device) if torch.is_autocast_enabled(device) else None
    )


@dataclass(eq=False, repr=False)
class KVCache:
    """Context for one model, feature order, target transform and precision.

    loops[step][layer] indexes a particular visit to a shared ICL block.
    pending keeps E0 and the final loop's candidates only while more loops
    can be requested. Query states are never appended to the cache.
    """

    encoder: EncoderCache
    _state: _LoopState
    default_num_loops: int
    _signature: tuple = field(repr=False)
    _autocast_dtype: torch.dtype | None = field(repr=False)
    _extension_lock: Lock = field(default_factory=Lock, init=False)

    @classmethod
    def create(
        cls, model: nn.Module, encoder: EncoderCache, initial: Tensor, depth: int
    ) -> KVCache:
        return cls(
            encoder,
            _LoopState((), (initial,)),
            depth,
            _signature(model),
            _precision(initial.device.type),
        )

    def validate(self, model: nn.Module, query: Tensor) -> None:
        if self._signature != _signature(model):
            raise ValueError(
                "Cache belongs to a different or modified model. Rebuild it."
            )
        mean = self.encoder.impute_mean
        if query.device != mean.device or query.dtype != mean.dtype:
            raise ValueError("Query and context must have the same device and dtype")
        if query.shape[:-2] != mean.shape[:-2] or query.shape[-1:] != mean.shape[-1:]:
            raise ValueError("Query and context must match in batch shape and columns")
        if query.ndim < 2 or not query.size(-2):
            raise ValueError("Expected at least one query row")
        if _precision(query.device.type) != self._autocast_dtype:
            raise ValueError("Cache and query must use the same autocast precision")
        # Encoder projections may have been built on another CUDA stream.
        self._state.wait(query.device)

    @property
    def loops(self) -> tuple[tuple[ProjectedKV, ...], ...]:
        return self._state.loops

    @property
    def pending(self) -> tuple[Tensor, ...]:
        return self._state.pending

    @property
    def num_loops(self) -> int:
        """Number of context passes currently available for reuse."""
        return len(self.loops)

    @property
    def on_host(self) -> bool:
        """The input metadata stays on the compute device."""
        return self.encoder.impute_mean.is_cuda and self.encoder.columns[0].key.is_cpu

    def _copy_projections(self, device: torch.device, depth: int) -> KVCache:
        state = self._state
        state.wait(self.encoder.impute_mean.device)
        encoder = replace(
            self.encoder, columns=[pair.to(device) for pair in self.encoder.columns]
        )
        # A shallower request does not pull later loops onto the GPU. Keep
        # their CPU references so even the staged snapshot remains valid.
        loops = (
            tuple(
                tuple(pair.to(device) for pair in loop) for loop in state.loops[:depth]
            )
            + state.loops[depth:]
        )
        pending = tuple(t.cpu() for t in state.pending)
        ready = (
            torch.cuda.current_stream(device).record_event()
            if device.type == "cuda"
            else None
        )
        return replace(self, encoder=encoder, _state=_LoopState(loops, pending, ready))

    def offload(self) -> KVCache:
        """Store a completed view's projections in RAM before publishing it."""
        if not self.encoder.impute_mean.is_cuda or self.on_host:
            return self
        return self._copy_projections(torch.device("cpu"), self.num_loops)

    def stage(self, model, query: Tensor, depth: int) -> KVCache:
        """Transfer a view once for all its query batches, if it fits."""
        if not self.on_host:
            return self
        self.validate(model, query)
        model.icl.extend_cache(self, depth)
        if self.nbytes > memory.available_cuda_bytes(query.device) // 2:
            # Keep the block-at-a-time fallback on constrained devices.
            return self
        return self._copy_projections(query.device, depth)

    def ensure_depth(
        self,
        depth: int,
        step: Callable[
            [int, tuple[Tensor, ...]],
            tuple[tuple[ProjectedKV, ...], tuple[Tensor, ...]],
        ],
    ) -> None:
        """Publish a complete extension once. Readers can keep using older prefixes."""
        state = self._state
        device = self.encoder.impute_mean.device
        if depth <= len(state.loops):
            state.wait(device)
            return

        with self._extension_lock:
            # Another writer may have filled some or all of the gap while we waited.
            state = self._state
            state.wait(device)
            if depth <= len(state.loops):
                return
            stream = (
                torch.cuda.current_stream(device) if device.type == "cuda" else None
            )

            loops = list(state.loops)
            pending = tuple(t.to(device) for t in state.pending)
            if stream is not None:
                # The old candidates may be freed before this stream finishes.
                for tensor in pending:
                    tensor.record_stream(stream)
            while len(loops) < depth:
                projections, pending = step(len(loops), pending)
                # Finished loop projections are read-only until query time.
                # Spill before building the next loop, even on lazy extension.
                if self.on_host or memory.use_host_storage(device, 0, cache=True):
                    projections = tuple(
                        ProjectedKV(k.cpu(), v.cpu()) for k, v in projections
                    )
                loops.append(projections)

            if self.on_host:
                pending = tuple(t.cpu() for t in pending)
            # Publish K/V, continuation states and CUDA readiness as one snapshot.
            ready = stream.record_event() if stream is not None else None
            self._state = _LoopState(tuple(loops), pending, ready)

    @property
    def nbytes(self) -> int:
        """Storage used by retained tensors, counting shared storage once."""
        storages = {}

        def collect(item):
            if isinstance(item, Tensor):
                storage = item.untyped_storage()
                storages[storage.data_ptr()] = storage.nbytes()
            elif isinstance(item, (list, tuple)):
                for child in item:
                    collect(child)
            elif isinstance(item, EncoderCache):
                for child in vars(item).values():
                    collect(child)

        state = self._state
        collect((self.encoder, state.loops, state.pending))
        return sum(storages.values())

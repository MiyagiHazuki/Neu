"""Looped in-context learning over encoded table rows."""

from numbers import Integral

import torch
from torch import Tensor, nn

from ..config import config
from .attention import EvokeAttention
from .blocks import ICLBlock
from .cache import KVCache, ProjectedKV
from .embedding import LabelEmbedding


class LoopedICL(nn.Module):
    """Reuse one stack of ICL blocks across successive refinement loops."""

    def __init__(self, cfg: config) -> None:
        super().__init__()
        self.num_loops = cfg.num_loops
        self.bridge = nn.Linear(cfg.row_dim, cfg.icl_dim, bias=False)
        self.label_embedding = LabelEmbedding(cfg, cfg.icl_dim)
        self.blocks = nn.ModuleList(ICLBlock(cfg) for _ in range(cfg.num_icl_layers))
        self.evoke = (
            EvokeAttention(cfg.icl_dim, cfg.num_loops) if cfg.num_loops > 1 else None
        )
        self.norm = nn.LayerNorm(cfg.icl_dim)
        self.head = nn.Sequential(
            nn.Linear(cfg.icl_dim, cfg.head_hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.head_hidden_dim, cfg.output_dim),
        )

    def forward(
        self,
        rows: Tensor,
        y: Tensor,
        *,
        num_loops: int | None = None,
    ) -> Tensor:
        """Predict query rows, optionally stopping early at inference.

        Args:
            rows: Encoded rows [..., rows, row_dim], with context first.
            y: Context labels [..., train_size], without padding.
            num_loops: Pass count for this call, defaulting to the training
                depth. In eval mode the caller can pass a sampled count per
                estimator. All tables in this call use the same count.

        Returns:
            Class logits or quantiles [..., rows - train_size, output_dim].
        """
        if rows.ndim < 2 or y.ndim < 1 or rows.shape[:-2] != y.shape[:-1]:
            raise ValueError("rows and y must have matching table batch dimensions")
        train_size = y.size(-1)
        if not 0 < train_size < rows.size(-2):
            raise ValueError("Expected at least one context row and one query row")

        num_loops = self.resolve_depth(num_loops)
        x = self.bridge(rows)
        context = x[..., :train_size, :] + self.label_embedding(y).to(x.dtype)
        initial = torch.cat((context, x[..., train_size:, :]), dim=-2)
        x = self._run_loops(initial, num_loops, train_size=train_size)
        return self.head(self.norm(x[..., train_size:, :]))

    def resolve_depth(self, num_loops: int | None) -> int:
        if num_loops is None:
            num_loops = self.num_loops
        if isinstance(num_loops, bool) or not isinstance(num_loops, Integral):
            raise TypeError("num_loops must be an integer")
        num_loops = int(num_loops)
        if not 1 <= num_loops <= self.num_loops:
            raise ValueError(f"num_loops must be an integer in [1, {self.num_loops}]")
        if self.training and num_loops != self.num_loops:
            raise ValueError("Call eval() before reducing num_loops for inference")

        return num_loops

    def extend_cache(self, cache: KVCache, depth: int) -> None:
        """Append only missing context passes, keeping earlier K/V unchanged."""
        cache.ensure_depth(depth, self._context_step)

    def _context_step(
        self, step: int, pending: tuple[Tensor, ...]
    ) -> tuple[tuple[ProjectedKV, ...], tuple[Tensor, ...]]:
        """Compute a single context pass without mutating the shared cache."""
        x = pending[-1]
        if step:
            assert self.evoke is not None
            x = x + self.evoke(pending)

        final = step + 1 == self.num_loops
        states = [pending[0]]
        projections = []
        for layer, block in enumerate(self.blocks):
            if final and layer + 1 == len(self.blocks):
                # Queries only need the keys and values of this visit. No later
                # block or loop consumes the final context attention or FFN.
                projections.append(block.attn.project_kv(block.attn_norm(x)))
                return tuple(projections), ()
            a, x, kv = block.forward_cached(x)
            projections.append(kv)
            if not final:
                states.extend((a, x))
        return tuple(projections), tuple(states)

    def from_cache(self, rows: Tensor, cache: KVCache, depth: int) -> Tensor:
        self.extend_cache(cache, depth)
        x = self._run_loops(self.bridge(rows), depth, cache=cache)
        return self.head(self.norm(x))

    def _run_loops(
        self,
        initial: Tensor,
        num_loops: int,
        *,
        train_size: int | None = None,
        cache: KVCache | None = None,
    ) -> Tensor:
        x = initial
        for step in range(num_loops):
            # Keep E0 fixed. Only the current loop contributes A and H states.
            needs_feedback = step + 1 < num_loops
            candidate_states = [initial]
            for layer, block in enumerate(self.blocks):
                if cache is None:
                    assert train_size is not None
                    a, x = block(x, train_size)
                else:
                    a, x, _ = block.forward_cached(x, cache.loops[step][layer])
                if needs_feedback:
                    candidate_states.extend((a, x))

            if needs_feedback and self.evoke is not None:
                x = x + self.evoke(tuple(candidate_states))

        return x

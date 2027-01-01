from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .. import memory
from .cache import ProjectedKV


def _inference_sdpa(q: Tensor, k: Tensor, v: Tensor, mask: Tensor | None) -> Tensor:
    """Bound the dense fallback without splitting a softmax across keys."""
    if q.is_cuda and not torch.is_grad_enabled() and not torch.compiler.is_compiling():
        # A 100k-row FP32 context would need 149 GiB just for four score
        # matrices. Keep fused kernels on their native full-query path.
        batch, heads, rows, _ = q.shape
        row_bytes = batch * heads * k.size(-2) * max(4, q.element_size())
        if rows * row_bytes > 256 * 2**20:
            budget = memory.chunk_memory_limit(q.device)
            if budget is not None and 3 * rows * row_bytes > budget:
                cuda = torch.backends.cuda
                params = cuda.SDPAParams(q, k, v, mask, 0.0, False, False)
                if not (
                    cuda.can_use_efficient_attention(params)
                    or cuda.can_use_flash_attention(params)
                ):
                    # The only mask we construct broadcasts over all queries.
                    step = memory.split_size(rows, 3 * row_bytes, budget)
                    out = torch.empty_like(q)
                    for start in range(0, rows, step):
                        part = slice(start, start + step)
                        out[..., part, :] = F.scaled_dot_product_attention(
                            q[..., part, :], k, v, attn_mask=mask
                        )
                    return out
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)


class LogScale(nn.Module):
    """Scale queries shaped [..., seq_len, num_heads, head_dim]."""

    def __init__(
        self,
        num_heads: int,
        init_scale: float = 0.43,
    ):
        super().__init__()

        self.head_scale = nn.Parameter(torch.full((num_heads,), float(init_scale)))

    def forward(
        self,
        query: Tensor,
        key_length: int | Tensor,
    ) -> Tensor:
        if isinstance(key_length, int):
            lengths = query.new_full((), key_length, dtype=torch.float32)
        else:
            lengths = key_length.to(device=query.device, dtype=torch.float32)

        # Round the log to the query dtype before multiplying, even for a shared length.
        log_lengths = lengths.clamp_min(1).log().to(query.dtype)
        extra_dims = (1,) * (query.ndim - lengths.ndim)
        log_key_length = log_lengths.reshape(lengths.shape + extra_dims)
        head_scale = self.head_scale.to(query.dtype)[:, None]

        return query * log_key_length * head_scale


class GatedLogScale(LogScale):
    """Apply content-dependent gating to logarithmic query scaling."""

    def __init__(
        self,
        num_heads: int,
        head_dim: int,
        gate_hidden_dim: int,
        init_scale: float = 0.43,
    ):
        super().__init__(num_heads, init_scale)

        self.gate_mlp = nn.Sequential(
            nn.Linear(head_dim, gate_hidden_dim),
            nn.GELU(),
            nn.Linear(gate_hidden_dim, head_dim),
        )

        # Initialize the multiplicative gate to one.
        nn.init.zeros_(self.gate_mlp[-1].weight)
        nn.init.zeros_(self.gate_mlp[-1].bias)

    def forward(
        self,
        query: Tensor,
        key_length: int | Tensor,
    ) -> Tensor:

        gate = 1.0 + self.gate_mlp(query).tanh()

        scaled_query = super().forward(query, key_length)

        return scaled_query * gate.to(query.dtype)


class MultiHeadAttention(nn.Module):
    """Self- or cross-attention over the penultimate axis.

    query:     [..., Lq, dim]
    key_value: [..., Lkv, dim], defaults to query
    output:    [..., Lq, dim], with broadcast batch dimensions

    Optional modules operate on [..., length, num_heads, head_dim]:
        q, k = rope(q, k)
        q = query_scaling(q, valid_kv_length)

    The caller selects the context and owns pre-norm and residual addition.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        *,
        query_scaling: nn.Module | None = None,
        rope: nn.Module | None = None,
        qk_norm_eps: float = 1e-6,
        norm_cls: type[nn.RMSNorm] = nn.RMSNorm,
    ) -> None:
        super().__init__()
        if dim <= 0 or num_heads <= 0 or dim % num_heads != 0:
            raise ValueError("dim must be a positive multiple of num_heads")

        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.q_proj = nn.Linear(dim, dim)
        self.kv_proj = nn.Linear(dim, 2 * dim)
        self.out_proj = nn.Linear(dim, dim)

        self.qk_norm = norm_cls(
            self.head_dim, eps=qk_norm_eps, elementwise_affine=False
        )
        self.query_scaling = query_scaling
        self.rope = rope

    @staticmethod
    def _build_attention_mask(
        kv_len: Tensor, batch_shape: torch.Size, kv_size: int
    ) -> Tensor:
        """Build a boolean SDPA attention mask.

        Args:
            kv_len: Valid key/value lengths (int32/int64), aligned to leading `batch_shape` axes.
            batch_shape: Target batch dimensions before flattening (e.g., `[B, R]`).
            kv_size: Total key/value sequence length.

        Returns:
            Bool tensor of shape `(prod(batch_shape), 1, 1, kv_size)`; `True` = visible.
        """
        if kv_len.dtype not in (torch.int32, torch.int64):
            raise TypeError("kv_len must contain int32 or int64 lengths")
        if kv_len.ndim > len(batch_shape) or any(
            size not in (1, batch) for size, batch in zip(kv_len.shape, batch_shape)
        ):
            raise ValueError("kv_len must match the leading batch dimensions")

        extra_axes = len(batch_shape) - kv_len.ndim
        lengths = kv_len.reshape(kv_len.shape + (1,) * (extra_axes + 1))
        positions = torch.arange(kv_size, device=kv_len.device)
        # SDPA uses True for visible keys. Share the mask across heads and queries.
        valid = positions < lengths
        return valid.expand(*batch_shape, kv_size).reshape(-1, 1, 1, kv_size)

    @staticmethod
    def _to_sdpa_layout(x: Tensor, batch_shape: torch.Size) -> Tensor:
        """Convert an attention tensor to SDPA layout.

        Args:
            x: Input tensor of shape `(*leading_dims, L, H, Dh)`, broadcastable to `batch_shape`.
            batch_shape: Target batch dimensions before flattening (e.g., `[B, R]`).

        Returns:
            Tensor of shape `(prod(batch_shape), H, L, Dh)` ready for SDPA.
        """
        x = x.expand(*batch_shape, *x.shape[-3:])
        x = x.reshape(math.prod(batch_shape), *x.shape[-3:])
        return x.transpose(1, 2)

    def project_kv(self, context: Tensor) -> ProjectedKV:
        """Project a fixed context for the column output or ICL attention."""
        if self.rope is not None:
            raise ValueError("Row attention has no reusable context across rows")
        heads = (self.num_heads, self.head_dim)
        k, v = self.kv_proj(context).chunk(2, dim=-1)
        # Clone V so it does not retain the unnormalized K in the packed storage.
        return ProjectedKV(
            self.qk_norm(k.unflatten(-1, heads)), v.clone().unflatten(-1, heads)
        )

    def forward(
        self,
        query: Tensor,
        key_value: Tensor | ProjectedKV | None = None,
        *,
        kv_len: int | Tensor | None = None,
    ) -> Tensor:
        """kv_len counts valid KV prefix tokens, including any leading readouts.

        Use an int for a shared length, [B] for per-table lengths, or [B, R]
        for per-row lengths. Each length must be in [1, Lkv]. Validate GPU
        lengths before training to avoid synchronizing each forward pass.
        Only keys are masked. To compute fewer outputs, pass a shorter query.
        """
        if isinstance(key_value, ProjectedKV):
            if self.rope is not None or kv_len is not None:
                raise ValueError("Cached K/V require a complete non-rotary context")
            k, v = key_value
            if k.device != query.device:
                # Only the current block visit needs its offloaded K/V.
                k, v = k.to(query.device), v.to(query.device)
            q = self.q_proj(query).unflatten(-1, (self.num_heads, self.head_dim))
            return self._attend(self.qk_norm(q), k, v, k.size(-3), None)

        if key_value is None:
            key_value = query
        if query.ndim < 2 or key_value.ndim < 2:
            raise ValueError("Expected query and key_value shaped [..., length, dim]")

        batch_shape = torch.broadcast_shapes(query.shape[:-2], key_value.shape[:-2])
        kv_size = key_value.size(-2)
        if kv_size == 0:
            raise ValueError("Attention requires at least one key")

        # A shared prefix can be sliced before projection, avoiding a dense mask.
        mask = None
        if kv_len is None:
            kv_len = kv_size
        elif isinstance(kv_len, int) and not isinstance(kv_len, bool):
            if not 1 <= kv_len <= kv_size:
                raise ValueError("kv_len must be in [1, Lkv]")
            key_value = key_value[..., :kv_len, :]
        elif isinstance(kv_len, Tensor):
            if (
                kv_len.device.type == "cpu"
                and ((kv_len < 1) | (kv_len > kv_size)).any()
            ):
                raise ValueError("kv_len entries must be in [1, Lkv]")
            kv_len = kv_len.to(query.device)
            mask = self._build_attention_mask(kv_len, batch_shape, kv_size)
        else:
            raise TypeError("kv_len must be an integer or an integer tensor")

        # Split K and V before splitting heads. The packing is [K_all, V_all].
        q = self.q_proj(query)
        k, v = self.kv_proj(key_value).chunk(2, dim=-1)
        heads = (self.num_heads, self.head_dim)
        q = q.unflatten(-1, heads)
        k = k.unflatten(-1, heads)
        v = v.unflatten(-1, heads)

        if self.rope is not None:
            q, k = self.rope(q, k)
        q = self.qk_norm(q)
        k = self.qk_norm(k)
        return self._attend(q, k, v, kv_len, mask)

    def _attend(
        self, q: Tensor, k: Tensor, v: Tensor, kv_len: int | Tensor, mask: Tensor | None
    ) -> Tensor:
        batch_shape = torch.broadcast_shapes(q.shape[:-3], k.shape[:-3])
        if self.query_scaling is not None:
            # Align per-table lengths, but broadcast shared queries only after scaling.
            extra_axes = len(batch_shape) - len(q.shape[:-3])
            if extra_axes:
                q = q.reshape((1,) * extra_axes + q.shape)
            q = self.query_scaling(q, kv_len)

        # SDPA supplies the 1 / sqrt(head_dim) factor.
        out = _inference_sdpa(
            self._to_sdpa_layout(q, batch_shape),
            self._to_sdpa_layout(k, batch_shape),
            self._to_sdpa_layout(v, batch_shape),
            mask,
        )
        out = out.transpose(1, 2).reshape(*batch_shape, q.size(-3), self.dim)
        return self.out_proj(out)


class EvokeAttention(nn.Module):
    """Compute single-head feedback over hidden states independently for each row.

    The last candidate supplies the query. All candidates, including the last,
    supply keys and values. The caller adds the feedback between ICL loops.
    """

    def __init__(self, dim: int, num_loops: int) -> None:
        super().__init__()
        if type(dim) is not int or dim < 1:
            raise ValueError("dim must be a positive integer")
        if type(num_loops) is not int or num_loops < 1:
            raise ValueError("num_loops must be a positive integer")

        self.dim = dim
        self.norm = nn.RMSNorm(dim, eps=1e-6)
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)

        # The same value projection contributes to every loop except the last.
        if num_loops > 1:
            std = 1.0 / math.sqrt(2 * (num_loops - 1) * dim)
            nn.init.normal_(self.v.weight, std=std)

    def weights(self, normalized_states: Tensor) -> Tensor:
        """Return FP32 attention weights over the candidate axis [..., candidates]."""
        query = self.q(normalized_states[..., -1, :]).unsqueeze(-2)
        keys = self.k(normalized_states).float()
        # Only the private projection is disposable. Keep the original GEMM
        # shapes and FP32 reductions, including the order of the seven states.
        if keys.is_cuda and not torch.is_grad_enabled():
            products = keys.mul_(query.float())
        else:
            products = query.float() * keys
        scores = products.sum(dim=-1) / math.sqrt(self.dim)
        return scores.softmax(dim=-1)

    def forward(self, candidate_states: tuple[Tensor, ...]) -> Tensor:
        """Fuse equal-shaped states [..., rows, dim] into one feedback tensor.

        For three ICL blocks the candidate order is (E0, A1, H1, A2, H2, A3, H3).
        The result has the same shape and dtype as the last state.
        """
        if not candidate_states:
            raise ValueError("Expected at least one candidate state")

        states = self.norm(torch.stack(candidate_states, dim=-2))
        weights = self.weights(states)
        values = self.v(states)
        del states
        if values.is_cuda and not torch.is_grad_enabled():
            weighted = values.float().mul_(weights.unsqueeze(-1))
        else:
            weighted = weights.unsqueeze(-1) * values.float()
        feedback = weighted.sum(dim=-2)
        return feedback.to(candidate_states[-1].dtype)

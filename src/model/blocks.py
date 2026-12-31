import math

import torch
from torch import Tensor, nn

from ..config import config
from .attention import LogScale, MultiHeadAttention
from .cache import ProjectedKV


class FeedForward(nn.Module):
    """Apply a two-layer MLP independently to each token in [..., dim]."""

    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(self.act(self.fc1(x)))


def _init_residual_projections(
    attn: MultiHeadAttention,
    ffn: FeedForward,
    *,
    num_blocks: int,
) -> None:
    """Initialize residual output projections in place with normal weights scaled by depth.

    Args:
        attn: Attention module whose `out_proj` weight and bias are initialized.
        ffn: Feedforward module whose `fc2` weight and bias are initialized.
        num_blocks: Number of residual blocks (two residual branches per block),
            scaling weight std to `1 / sqrt(2 * num_blocks * in_features)`.
    """
    for proj in (attn.out_proj, ffn.fc2):
        std = 1.0 / math.sqrt(2 * num_blocks * proj.in_features)
        nn.init.normal_(proj.weight, std=std)
        nn.init.zeros_(proj.bias)


class EncoderRMSNorm(nn.RMSNorm):
    """Round the normalized output before the next CUDA inference operation."""

    def forward(self, x: Tensor) -> Tensor:
        result = super().forward(x)
        if (
            x.is_cuda
            and not torch.is_grad_enabled()
            and torch.is_autocast_enabled("cuda")
        ):
            return result.to(torch.get_autocast_dtype("cuda"))
        return result


class EncoderBlock(nn.Module):
    """Pre-norm transformer block for column and row attention."""

    def __init__(
        self,
        cfg: config,
        *,
        query_scaling: nn.Module | None = None,
        rope: nn.Module | None = None,
    ) -> None:
        super().__init__()
        dim = cfg.embedding_dim

        norm = EncoderRMSNorm if cfg.task == "classification" else nn.RMSNorm
        self.query_norm = norm(dim)
        self.kv_norm = norm(dim)
        self.attn = MultiHeadAttention(
            dim=dim,
            num_heads=cfg.num_encoder_heads,
            query_scaling=query_scaling,
            rope=rope,
            norm_cls=norm,
        )
        self.ffn_norm = norm(dim)
        self.ffn = FeedForward(dim, cfg.encoder_ffn_dim)

        # Each encoder layer has two column blocks and one row block.
        _init_residual_projections(
            self.attn, self.ffn, num_blocks=3 * cfg.num_encoder_layers
        )

    def forward(
        self,
        query: Tensor,
        key_value: Tensor | ProjectedKV | None = None,
        *,
        kv_len: int | Tensor | None = None,
    ) -> Tensor:
        """Update query tokens using the valid prefix of key_value (default: query)."""
        if key_value is None:
            key_value = query

        # Match the training model's gradient accumulation order for shared inputs.
        if not isinstance(key_value, ProjectedKV):
            key_value = self.kv_norm(key_value)
        x = query + self.attn(
            query=self.query_norm(query),
            key_value=key_value,
            kv_len=kv_len,
        )
        return x + self.ffn(self.ffn_norm(x))


class ICLBlock(nn.Module):
    """Pre-norm ICL block with context-only keys and values."""

    def __init__(self, cfg: config) -> None:
        super().__init__()
        dim = cfg.icl_dim

        self.attn_norm = nn.LayerNorm(dim)
        self.attn = MultiHeadAttention(
            dim=dim,
            num_heads=cfg.num_icl_heads,
            query_scaling=LogScale(cfg.num_icl_heads),
        )
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = FeedForward(dim, cfg.icl_ffn_dim)

        # The same ICL blocks are reused on every loop.
        _init_residual_projections(
            self.attn, self.ffn, num_blocks=cfg.num_icl_layers * cfg.num_loops
        )

    def forward(self, x: Tensor, train_size: int) -> tuple[Tensor, Tensor]:
        """Return the post-attention (A) and post-FFN (H) states for depth feedback.

        All rows in x [..., rows, dim] supply queries. Only the first
        train_size rows supply keys and values. H feeds the next block.
        """
        if type(train_size) is not int:
            raise TypeError("train_size must be an integer")
        if not 0 < train_size < x.size(-2):
            raise ValueError("Expected at least one context row and one query row")

        a = x + self.attn(self.attn_norm(x), kv_len=train_size)
        h = a + self.ffn(self.ffn_norm(a))
        return a, h

    def forward_cached(
        self, x: Tensor, kv: ProjectedKV | None = None
    ) -> tuple[Tensor, Tensor, ProjectedKV]:
        """Project K/V during context prefill, or reuse them for query rows."""
        normalized = self.attn_norm(x)
        if kv is None:
            kv = self.attn.project_kv(normalized)
        a = x + self.attn(normalized, kv)
        h = a + self.ffn(self.ffn_norm(a))
        return a, h, kv

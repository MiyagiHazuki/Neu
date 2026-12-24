import torch
from torch import Tensor, nn

class RotaryEmbedding(nn.Module):
    """Split-half rotary positional embeddings."""

    def __init__(
        self,
        head_dim: int,
        theta: float = 100_000.0,
    ):
        super().__init__()

        if head_dim <= 0 or head_dim % 2:
            raise ValueError("head_dim must be a positive even integer.")

        if theta <= 0:
            raise ValueError("theta must be positive.")

        # Compute inverse frequencies.
        exponents = torch.arange(
            0,
            head_dim,
            2,
            dtype=torch.float32,
        ) / head_dim

        inv_freq = 1.0 / (theta ** exponents)

        self.register_buffer(
            "inv_freq",
            inv_freq,
            persistent=False,
        )

    @staticmethod
    def _apply_rotation(
        x: Tensor,
        cos: Tensor,
        sin: Tensor,
    ) -> Tensor:

        seq_len = x.size(-3)

        cos = cos[:seq_len].to(x.dtype)
        sin = sin[:seq_len].to(x.dtype)

        first_half, second_half = x.chunk(2, dim=-1)

        rotated_first = first_half * cos - second_half * sin
        rotated_second = first_half * sin + second_half * cos

        return torch.cat(
            (rotated_first, rotated_second),
            dim=-1,
        )

    def forward(
        self,
        query: Tensor,
        key: Tensor,
    ) -> tuple[Tensor, Tensor]:

        max_seq_len = max(
            query.size(-3),
            key.size(-3),
        )

        positions = torch.arange(
            max_seq_len,
            device=query.device,
            dtype=torch.float32,
        )

        # [seq_len, head_dim // 2]
        angles = torch.outer(
            positions,
            self.inv_freq.float(),
        )

        # Broadcast across attention heads.
        angles = angles.unsqueeze(1)

        cos = angles.cos()
        sin = angles.sin()

        rotated_query = self._apply_rotation(query, cos, sin)
        rotated_key = self._apply_rotation(key, cos, sin)

        return rotated_query, rotated_key
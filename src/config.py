from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class config:
    """Model settings and derived dimensions for classification and regression."""

    # ----- General -----
    task: Literal["classification", "regression"] = "classification"

    # ----- Cell Embedding -----
    embedding_dim: int = 128
    feature_offsets: tuple[int, ...] = (0, 1, 3)
    num_frequencies: int = 32

    # ----- Column & Row Encoder -----
    num_encoder_layers: int = 4
    num_encoder_heads: int = 4
    num_inducing_points: int = 128
    num_readout_tokens: int = 4
    encoder_ffn_ratio: int = 2
    rope_theta: float = 100_000.0
    gate_hidden_dim: int = 64

    # ----- Looped ICL Transformer -----
    icl_dim: int = 256
    num_icl_layers: int = 3
    num_icl_heads: int = 4
    icl_ffn_ratio: int = 2
    num_loops: int = 8

    # ----- Prediction Head -----
    head_hidden_dim: int = 640
    max_num_classes: int = 10
    num_quantiles: int = 999

    # ----- Derived Properties -----
    @property
    def feature_group_size(self) -> int:
        return len(self.feature_offsets)

    @property
    def row_dim(self) -> int:
        return self.embedding_dim * self.num_readout_tokens

    @property
    def encoder_ffn_dim(self) -> int:
        return self.embedding_dim * self.encoder_ffn_ratio

    @property
    def icl_ffn_dim(self) -> int:
        return self.icl_dim * self.icl_ffn_ratio

    @property
    def output_dim(self) -> int:
        if self.task == "classification":
            return self.max_num_classes
        return self.num_quantiles

    # ----- Validation -----
    def __post_init__(self) -> None:
        if self.task not in ("classification", "regression"):
            raise ValueError("Invalid task.")

        if not self.feature_offsets or any(
            type(offset) is not int for offset in self.feature_offsets
        ):
            raise ValueError(
                "feature_offsets must be non-empty and contain only integers."
            )

        for name in (
            "embedding_dim",
            "num_frequencies",
            "num_encoder_layers",
            "num_encoder_heads",
            "num_inducing_points",
            "num_readout_tokens",
            "encoder_ffn_ratio",
            "gate_hidden_dim",
            "icl_dim",
            "num_icl_layers",
            "num_icl_heads",
            "icl_ffn_ratio",
            "num_loops",
            "head_hidden_dim",
            "max_num_classes",
            "num_quantiles",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}.")

        encoder_head_dim, remainder = divmod(self.embedding_dim, self.num_encoder_heads)
        if remainder:
            raise ValueError("embedding_dim must be divisible by num_encoder_heads.")
        if encoder_head_dim % 2:
            raise ValueError(
                "Row Attention RoPE requires an even encoder head dimension "
                f"(embedding_dim / num_encoder_heads), got {encoder_head_dim}."
            )

        if self.icl_dim % self.num_icl_heads:
            raise ValueError("icl_dim must be divisible by num_icl_heads.")

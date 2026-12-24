"""Embeddings for table cells and context labels."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..config import config


class CellEmbedding(nn.Module):
    """Encode each cell together with a circular group of neighboring columns.

    Each group position has its own learnable Fourier frequencies. Numerical
    and categorical values use separate frequencies and projection weights.
    """

    def __init__(self, cfg: config) -> None:
        super().__init__()
        dim = cfg.embedding_dim
        group_size = cfg.feature_group_size
        num_freq = cfg.num_frequencies

        self.register_buffer(
            "feature_offsets",
            torch.tensor(cfg.feature_offsets, dtype=torch.long),
            persistent=False,
        )
        self.num_freq = nn.Parameter(torch.randn(group_size, num_freq))
        self.cat_freq = nn.Parameter(torch.randn(group_size, num_freq))
        self.num_lin = nn.Linear(2 * num_freq, dim)
        self.cat_lin = nn.Linear(2 * num_freq, dim)
        self.nan_lin = nn.Linear(group_size, dim, bias=False)

    @staticmethod
    def _counts(counts: Tensor, x: Tensor, limit: int, name: str) -> Tensor:
        """Broadcast per-table counts without synchronizing the GPU."""
        if not isinstance(counts, Tensor) or counts.dtype not in (
            torch.int32,
            torch.int64,
        ):
            raise TypeError(f"{name} must be an int32 or int64 tensor")
        if counts.device.type == "cpu" and ((counts < 1) | (counts > limit)).any():
            raise ValueError(f"{name} must be in [1, {limit}]")
        return counts.to(x.device).expand(x.shape[:-2])

    def context_mean(self, x: Tensor, train_size: int | Tensor) -> Tensor:
        """Compute imputation values using only observed context cells."""
        if x.ndim < 2 or not x.is_floating_point() or x.size(-1) == 0:
            raise ValueError("Expected a floating-point table with at least one column")
        rows = x.size(-2)
        if isinstance(train_size, Tensor):
            sizes = self._counts(train_size, x, rows, "train_size")
            in_context = torch.arange(rows, device=x.device) < sizes[..., None]
            context = x.masked_fill(~in_context.unsqueeze(-1), torch.nan)
        else:
            if type(train_size) is not int or not 1 <= train_size <= rows:
                raise ValueError("train_size must be an integer in [1, rows]")
            context = x[..., :train_size, :]

        # A zero count yields a zero mean and avoids division by zero in backward.
        count = (~context.isnan()).sum(dim=-2, keepdim=True)
        return context.nansum(dim=-2, keepdim=True) / count.clamp_min(1)

    def _project(self, values: Tensor, categorical: Tensor) -> Tensor:
        """Project grouped values [..., rows, columns, group] into cell vectors."""
        # Select by the type of each group member, shared across all rows.
        mask = categorical.unsqueeze(-1)  # [..., columns, group, 1]
        freq = torch.where(mask, self.cat_freq, self.num_freq)
        bias = torch.where(mask, self.cat_lin.bias, self.num_lin.bias).sum(dim=-2)

        # Batch by column so a single matrix product sums all group contributions.
        values = values.transpose(-3, -2)  # [..., columns, rows, group]
        angles = values.float().unsqueeze(-1) * freq.float().unsqueeze(-3)
        features = torch.cat((angles.sin(), angles.cos()), dim=-1).flatten(-2)
        weights = torch.where(
            mask.unsqueeze(-3),
            self.cat_lin.weight.unsqueeze(-2),
            self.num_lin.weight.unsqueeze(-2),
        ).flatten(-2)  # [..., columns, dim, group * 2 * num_frequencies]

        projected = features.to(weights.dtype) @ weights.mT
        projected = projected + bias.unsqueeze(-2).to(projected.dtype)
        return projected.transpose(-3, -2)

    def forward(
        self,
        x: Tensor,
        categorical_mask: Tensor,
        *,
        train_size: int | Tensor,
        num_columns: Tensor | None = None,
    ) -> Tensor:
        """Map [..., rows, columns] to [..., rows, columns, embedding_dim].

        x contains floating-point values with NaN for missing cells.
        categorical_mask is boolean [..., columns], True for categorical columns.
        train_size counts leading context rows. num_columns gives the valid
        column prefix per table, defaulting to all columns. Validate GPU counts
        before calling. Downstream row attention masks padded output columns.
        """
        return self.embed_rows(
            x, categorical_mask, self.context_mean(x, train_size), num_columns
        )

    def embed_rows(
        self,
        x: Tensor,
        categorical_mask: Tensor,
        mean: Tensor,
        num_columns: Tensor | None,
    ) -> Tensor:
        """Embed context or query rows using the same imputation values."""
        if categorical_mask.dtype != torch.bool:
            raise TypeError("categorical_mask must be boolean")
        if categorical_mask.ndim == 0 or categorical_mask.size(-1) != x.size(-1):
            raise ValueError("categorical_mask must have one entry per column")
        *batch, rows, columns = x.shape
        missing = x.isnan()
        values = torch.where(missing, mean, x)

        # Wrap offsets at each table's valid width, never at its padded width.
        indices = torch.arange(columns, device=x.device)[:, None] + self.feature_offsets
        if num_columns is None:
            indices = (indices % columns).expand(*batch, -1, -1)
        else:
            widths = self._counts(num_columns, x, columns, "num_columns")
            indices = indices % widths[..., None, None]

        group_shape = indices.shape[-2:]
        indices = indices.flatten(-2)
        row_indices = indices.unsqueeze(-2).expand(*batch, rows, -1)
        values = values.gather(-1, row_indices).unflatten(-1, group_shape)
        missing = missing.gather(-1, row_indices).unflatten(-1, group_shape)
        categorical = categorical_mask.expand(*batch, columns).gather(-1, indices)

        cells = self._project(values, categorical.unflatten(-1, group_shape))
        return cells + self.nan_lin(missing.to(cells.dtype))


class LabelEmbedding(nn.Module):
    """Project context labels into the cell or ICL representation space.

    Args:
        cfg: Model configuration specifying the task and class count.
        dim: Output width. Use separate instances for the encoder and ICL.
    """

    def __init__(self, cfg: config, dim: int) -> None:
        super().__init__()
        if type(dim) is not int or dim < 1:
            raise ValueError("dim must be a positive integer")

        self.task = cfg.task
        if self.task == "classification":
            self.linear = nn.Linear(cfg.max_num_classes, dim)
        else:
            self.linear = nn.Linear(1, dim, bias=False)

    @property
    def weight(self) -> Tensor:
        """Return one vector per class, or the vector for a unit regression target."""
        vectors = self.linear.weight.T
        if self.linear.bias is not None:
            vectors = vectors + self.linear.bias
        return vectors

    def forward(self, y: Tensor) -> Tensor:
        """Map context labels [..., train_size] to [..., train_size, dim].

        Classification expects zero-based class indices. Regression expects
        floating-point targets already standardized using the context rows.
        """
        if self.task == "classification":
            if y.dtype not in (torch.int32, torch.int64):
                raise TypeError("Classification labels must be int32 or int64")
            num_classes = self.linear.in_features
            if y.device.type == "cpu" and ((y < 0) | (y >= num_classes)).any():
                raise ValueError(f"Class indices must be in [0, {num_classes})")
            inputs = F.one_hot(y.long(), num_classes=num_classes)
        else:
            if not y.is_floating_point():
                raise TypeError("Regression targets must be floating-point values")
            inputs = y.unsqueeze(-1)

        return self.linear(inputs.to(self.linear.weight.dtype))

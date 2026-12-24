"""Encoder components for tabular data."""

import math

import torch
from torch import Tensor, nn

from .. import memory
from ..config import config
from .attention import GatedLogScale, LogScale
from .blocks import EncoderBlock
from .cache import EncoderCache, ProjectedKV, StatisticsCache
from .embedding import CellEmbedding, LabelEmbedding
from .pe import RotaryEmbedding
from .statistics import CellStatistics, CellSufficiencyConditioner


class ColumnBlock(nn.Module):
    """Summarize each column's context rows and update all rows from that summary."""

    def __init__(self, cfg: config) -> None:
        super().__init__()
        self.inducing_block = EncoderBlock(
            cfg, query_scaling=LogScale(cfg.num_encoder_heads)
        )
        self.output_block = EncoderBlock(cfg)

        # Shared across tables and columns, with a separate set in each layer.
        self.inducing_points = nn.Parameter(
            torch.empty(cfg.num_inducing_points, cfg.embedding_dim)
        )
        nn.init.trunc_normal_(self.inducing_points, std=0.02)

    def forward(self, x: Tensor, train_size: int | Tensor) -> Tensor:
        """Update cells without mixing columns.

        Args:
            x: Cell embeddings shaped [..., rows, columns, dim].
            train_size: Number of leading context rows, shared or per table.

        Returns:
            Updated cell embeddings with the same shape as x.
        """
        if x.ndim < 3:
            raise ValueError("Expected x shaped [..., rows, columns, dim]")

        columns = x.transpose(-3, -2)  # [..., columns, rows, dim]
        if isinstance(train_size, Tensor):
            context = columns
            lengths = train_size.expand(x.shape[:-3])
        elif type(train_size) is int:
            if not 1 <= train_size <= x.size(-3):
                raise ValueError("train_size must be in [1, rows]")
            # Slice before normalization and projection when all tables agree.
            context = columns[..., :train_size, :]
            lengths = None
        else:
            raise TypeError("train_size must be an integer or an integer tensor")

        summaries = self.inducing_block(
            query=self.inducing_points, key_value=context, kv_len=lengths
        )
        updated = self.output_block(query=columns, key_value=summaries)
        return updated.transpose(-3, -2)

    def project_context(self, cells: Tensor) -> ProjectedKV:
        """Compress the context once, then cache the output block's K/V."""
        summaries = self.inducing_block(self.inducing_points, cells.transpose(-3, -2))
        normalized = self.output_block.kv_norm(summaries)
        return self.output_block.attn.project_kv(normalized)

    def from_cache(self, cells: Tensor, kv: ProjectedKV) -> Tensor:
        columns = cells.transpose(-3, -2)
        return self.output_block(columns, kv).transpose(-3, -2)


class RowBlock(nn.Module):
    """Mix readout and feature tokens independently within each row."""

    def __init__(self, cfg: config) -> None:
        super().__init__()
        self.num_readout_tokens = cfg.num_readout_tokens
        head_dim = cfg.embedding_dim // cfg.num_encoder_heads
        self.block = EncoderBlock(
            cfg,
            query_scaling=GatedLogScale(
                num_heads=cfg.num_encoder_heads,
                head_dim=head_dim,
                gate_hidden_dim=cfg.gate_hidden_dim,
            ),
            rope=RotaryEmbedding(head_dim, theta=cfg.rope_theta),
        )

    def forward(
        self,
        x: Tensor,
        num_columns: int | Tensor | None = None,
        *,
        readout_only: bool = False,
    ) -> Tensor:
        """Attend over the valid tokens in each row.

        Args:
            x: Tokens shaped [..., rows, K + columns, dim], readouts first.
            num_columns: Valid feature count excluding the K readouts, shared
                or per table. Defaults to all columns. Validate GPU counts upstream.
            readout_only: Return only the K readout tokens on the final layer.

        Returns:
            A tensor shaped like x, or [..., rows, K, dim] for readout_only.
        """
        k = self.num_readout_tokens
        if x.ndim < 3 or x.size(-2) <= k:
            raise ValueError("Expected readout tokens followed by at least one column")

        # Only shorten Q. Readouts still attend to all valid feature tokens.
        query = x[..., :k, :] if readout_only else x
        key_value = x
        kv_len = None
        columns = x.size(-2) - k
        if isinstance(num_columns, Tensor):
            if num_columns.dtype not in (torch.int32, torch.int64):
                raise TypeError("num_columns must contain integers")
            if (
                num_columns.device.type == "cpu"
                and ((num_columns < 1) | (num_columns > columns)).any()
            ):
                raise ValueError("num_columns must be in [1, columns]")
            kv_len = k + num_columns.expand(x.shape[:-3])
        elif type(num_columns) is int:
            if not 1 <= num_columns <= columns:
                raise ValueError("num_columns must be in [1, columns]")
            # With a shared width, drop padding before KV normalization.
            key_value = x[..., : k + num_columns, :]
        elif num_columns is not None:
            raise TypeError("num_columns must be an integer or an integer tensor")

        return self.block(query=query, key_value=key_value, kv_len=kv_len)


class TableEncoder(nn.Module):
    """Encode a table into one fixed-width vector per context or query row."""

    def __init__(self, cfg: config) -> None:
        super().__init__()
        self.config = cfg
        self.cell_embedding = CellEmbedding(cfg)
        self.label_embedding = LabelEmbedding(cfg, cfg.embedding_dim)

        self.readout_tokens = nn.Parameter(
            torch.empty(cfg.num_readout_tokens, cfg.embedding_dim)
        )
        nn.init.trunc_normal_(self.readout_tokens, std=0.02)

        self.column_blocks = nn.ModuleList(
            ColumnBlock(cfg) for _ in range(cfg.num_encoder_layers)
        )
        self.row_blocks = nn.ModuleList(
            RowBlock(cfg) for _ in range(cfg.num_encoder_layers)
        )
        self.norm = nn.RMSNorm(cfg.embedding_dim)
        self.cell_conditioner = (
            CellSufficiencyConditioner(cfg) if cfg.task == "classification" else None
        )

    def _context_labels(self, y: Tensor, train_size: int | Tensor) -> Tensor:
        if isinstance(train_size, int):
            return self.label_embedding(y[..., :train_size])

        # Ignore padding before projection (e.g. -1 or NaN) and mask the bias after it.
        positions = torch.arange(y.size(-1), device=y.device)
        padding = positions >= train_size[..., None]
        labels = self.label_embedding(y.masked_fill(padding, 0))
        return labels.masked_fill(padding.unsqueeze(-1), 0)

    def forward(
        self,
        x: Tensor,
        y: Tensor,
        categorical_mask: Tensor,
        num_columns: Tensor | None = None,
        *,
        train_size: int | Tensor | None = None,
        return_statistics: bool = False,
    ) -> Tensor | tuple[Tensor, CellStatistics | None]:
        """Map a batch of tables to row representations.

        Args:
            x: Features [..., rows, columns], with context rows first.
            y: Context labels [..., context_rows], optionally padded on the right.
            categorical_mask: Boolean column types [..., columns].
            num_columns: Valid feature count per table, excluding readouts.
            train_size: Valid label count, shared or per table. Defaults to
                the length of y. Validate GPU lengths before calling.
            return_statistics: Also return the statistics used for cell corrections.

        Returns:
            Row vectors [..., rows, num_readout_tokens * embedding_dim]. With
            return_statistics=True, return (vectors, statistics) for classification
            or (vectors, None) for regression.
        """
        if x.ndim < 2 or y.ndim < 1 or x.shape[:-2] != y.shape[:-1]:
            raise ValueError("x and y must have matching table batch dimensions")
        rows = x.size(-2)
        if rows < 2 or not 0 < y.size(-1) <= rows:
            raise ValueError("Expected context labels and at least one query row")

        if train_size is None:
            train_size = y.size(-1)
        limit = min(y.size(-1), rows - 1)
        if isinstance(train_size, Tensor):
            if train_size.dtype not in (torch.int32, torch.int64):
                raise TypeError("train_size must contain integers")
            if (
                train_size.device.type == "cpu"
                and ((train_size < 1) | (train_size > limit)).any()
            ):
                raise ValueError(f"train_size must be in [1, {limit}]")
            train_size = train_size.to(x.device).expand(x.shape[:-2])
        elif type(train_size) is not int or not 1 <= train_size <= limit:
            raise ValueError(f"train_size must be in [1, {limit}]")

        vectors, statistics = self._encode(
            x, y, categorical_mask, num_columns, train_size
        )
        if return_statistics:
            return vectors, statistics
        return vectors

    def build_cache(
        self, x: Tensor, y: Tensor, categorical_mask: Tensor, num_columns: Tensor | None
    ) -> tuple[Tensor, EncoderCache]:
        """Run the labeled rows alone and retain their column projections."""
        cache = EncoderCache(
            categorical_mask=categorical_mask.clone(),
            num_columns=None
            if num_columns is None
            else num_columns.to(x.device).clone(),
            impute_mean=self.cell_embedding.context_mean(x, x.size(-2)),
            statistics=StatisticsCache() if self.cell_conditioner is not None else None,
        )
        rows, _ = self._encode(
            x, y, cache.categorical_mask, cache.num_columns, x.size(-2), cache
        )
        return rows, cache

    def from_cache(
        self, x: Tensor, cache: EncoderCache
    ) -> tuple[Tensor, CellStatistics | None]:
        """Encode only new query rows, using a completed context cache."""
        return self._encode(
            x, None, cache.categorical_mask, cache.num_columns, None, cache
        )

    def _encode(
        self,
        x: Tensor,
        y: Tensor | None,
        categorical_mask: Tensor,
        num_columns: Tensor | None,
        train_size: int | Tensor | None,
        cache: EncoderCache | None = None,
    ) -> tuple[Tensor, CellStatistics | None]:
        rows, columns = x.shape[-2:]
        row_step, column_step = rows, columns
        if (
            not self.training
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
        ):
            budget = memory.chunk_memory_limit(x.device)
            if budget is not None and x.numel():
                batch = math.prod(x.shape[:-2])
                row_step, column_step = memory.encoder_chunks(
                    self.config, rows, columns, budget // batch, cached=y is None
                )

        # All chunks see the same context, including rows outside their slice.
        mean = cache.impute_mean if cache is not None else None
        if mean is None and row_step < rows:
            assert train_size is not None
            mean = self.cell_embedding.context_mean(x, train_size)
        labels = None
        if y is not None:
            assert train_size is not None
            labels = self._context_labels(y, train_size)
        statistics = None
        if self.cell_conditioner is not None:
            if y is None:
                assert cache is not None and cache.statistics is not None
                statistics = self.cell_conditioner.query_statistics(
                    x, categorical_mask, num_columns, cache.statistics
                )
            else:
                statistics = self.cell_conditioner.statistics(
                    x,
                    y,
                    categorical_mask,
                    num_columns,
                    train_size=train_size,
                    cache=cache.statistics if cache is not None else None,
                )

        def embed(part: slice) -> Tensor:
            if mean is None:
                assert train_size is not None
                cells = self.cell_embedding(
                    x, categorical_mask, train_size=train_size, num_columns=num_columns
                )
            else:
                cells = self.cell_embedding.embed_rows(
                    x[..., part, :], categorical_mask, mean, num_columns
                )
            if statistics is not None:
                cells = cells + self.cell_conditioner(
                    statistics.features[..., part, :, :],
                    statistics.prior[..., part, :, :],
                    categorical_mask,
                    self.label_embedding.weight,
                    num_columns,
                    out_dtype=cells.dtype,
                )
            if labels is not None:
                local = labels[..., part, :].to(cells.dtype)
                t = local.size(-2)
                if t == cells.size(-3):
                    cells = cells + local.unsqueeze(-2)
                elif t:
                    cells = torch.cat(
                        (
                            cells[..., :t, :, :] + local.unsqueeze(-2),
                            cells[..., t:, :, :],
                        ),
                        dim=-3,
                    )
            return cells

        k = self.config.num_readout_tokens
        if row_step < rows or column_step < columns:
            # Only inference uses this private buffer. Never overwrite input or cache.
            for start in range(0, rows, row_step):
                part = slice(start, start + row_step)
                cells = embed(part)
                if start == 0:
                    tokens = cells.new_empty(*x.shape[:-1], k + columns, cells.size(-1))
                    tokens[..., :k, :] = self.readout_tokens
                tokens[..., part, k:, :] = cells
                del cells
            readouts = self._chunked_layers(
                tokens, row_step, column_step, train_size, num_columns, cache
            )
            return self.norm(readouts).flatten(-2), statistics

        cells = embed(slice(None))
        readouts = self.readout_tokens.expand(*x.shape[:-1], -1, -1)
        layers = zip(self.column_blocks, self.row_blocks, strict=True)
        for i, (column, row) in enumerate(layers):
            if cache is None:
                assert train_size is not None
                cells = column(cells, train_size)
            else:
                if y is not None:
                    cache.columns.append(column.project_context(cells))
                cells = column.from_cache(cells, cache.columns[i])
            tokens = torch.cat((readouts.to(cells.dtype), cells), dim=-2)
            last = i == len(self.row_blocks) - 1
            readouts = row(tokens, num_columns, readout_only=last)
            if not last:
                readouts, cells = readouts.split((k, columns), dim=-2)
                # Avoid keeping the full row output alive through a small readout view.
                readouts = readouts.clone()

        return self.norm(readouts).flatten(-2), statistics

    def _chunked_layers(
        self,
        tokens: Tensor,
        row_step: int,
        column_step: int,
        train_size: int | Tensor | None,
        num_columns: Tensor | None,
        cache: EncoderCache | None,
    ) -> Tensor:
        """Reuse one token buffer across alternating column and row passes."""
        k = self.config.num_readout_tokens
        cells = tokens[..., k:, :]
        columns = cells.size(-2)
        layers = zip(self.column_blocks, self.row_blocks, strict=True)
        for i, (column, row) in enumerate(layers):
            # Every column sees its complete context, even in the final partial chunk.
            for start in range(0, columns, column_step):
                part = slice(start, start + column_step)
                group = cells[..., part, :]
                if cache is None:
                    group.copy_(column(group, train_size))
                    continue
                if train_size is None:
                    kv = cache.column_slice(i, part)
                else:
                    kv = column.project_context(group)
                    cache.store_columns(i, part, kv)
                group.copy_(column.from_cache(group, kv))
                del kv

            # Row attention needs every feature and all readouts for each row.
            last = i == len(self.row_blocks) - 1
            for group in tokens.split(row_step, dim=-3):
                output = group[..., :k, :] if last else group
                output.copy_(row(group, num_columns, readout_only=last))

        return tokens[..., :k, :]

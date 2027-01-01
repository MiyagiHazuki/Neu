"""Encoder components for tabular data."""

import math

import torch
from torch import Tensor, nn

from .. import memory
from ..config import config
from .attention import GatedLogScale, LogScale
from .blocks import EncoderBlock, EncoderRMSNorm
from .cache import EncoderCache, ProjectedKV
from .embedding import CellEmbedding, LabelEmbedding
from .pe import RotaryEmbedding


def _token_buffer(cells, shape, budget):
    """Return None to use full-height bands before writing any projections."""
    size = math.prod(shape) * cells.element_size()
    device = cells.device
    # Avoid one giant segment that the caching allocator can later split
    # around long-lived tensors. Ten operation budgets are half the card.
    if cells.is_cuda and size > 10 * budget:
        return None
    if memory.use_host_storage(device, size):
        return None
    if cells.is_cuda and size > budget and size > torch.cuda.mem_get_info(device)[0]:
        with torch.cuda.device(device):
            torch.cuda.empty_cache()
        # A split segment cannot be released while a slice is still live.
        if size > torch.cuda.mem_get_info(device)[0]:
            return None
    try:
        return cells.new_empty(shape)
    except torch.cuda.OutOfMemoryError:
        if not cells.is_cuda:
            raise
        return None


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

    def update_columns(self, cells, step, train_size, cache, layer, offset=0):
        """Update a contiguous range of columns, retaining the global cache order."""
        for start in range(0, cells.size(-2), step):
            group = cells[..., start : start + step, :]
            if cache is None:
                group.copy_(self(group, train_size))
                continue
            part = slice(offset + start, offset + start + group.size(-2))
            if train_size is None:
                kv = cache.column_slice(layer, part)
            else:
                kv = self.project_context(group)
                cache.store_columns(layer, part, kv)
            group.copy_(self.from_cache(group, kv))
            del kv

    def update_column_batches(
        self, cells: Tensor, cache: EncoderCache, layer: int, step: int, prefill: bool
    ) -> None:
        """Update a private cell buffer in batches of complete columns."""
        columns = cells.transpose(-3, -2)
        leading = columns.shape[:-2]
        total = math.prod(leading)
        tables = columns.reshape(-1, *columns.shape[-3:])
        if not prefill:
            keys, values = (t.flatten(0, -4) for t in cache.columns[layer])

        for start in range(0, total, step):
            part = slice(start, min(total, start + step))
            if len(leading) == 1:
                group = columns[part]
            else:
                index = torch.arange(part.start, part.stop, device=cells.device)
                table_id, col_id = index // leading[-1], index % leading[-1]
                group = tables[table_id, col_id]
            if prefill:
                # The inducing queries must be batched with the columns here.
                points = self.inducing_points.expand(len(group), -1, -1)
                summary = self.inducing_block(points, group)
                projected = self.output_block.attn.project_kv(
                    self.output_block.kv_norm(summary)
                )
                if start == 0:
                    shape = (total, *projected.key.shape[-3:])
                    keys = projected.key.new_empty(shape)
                    values = projected.value.new_empty(shape)
                    cache.columns.append(
                        ProjectedKV(
                            keys.unflatten(0, leading), values.unflatten(0, leading)
                        )
                    )
                keys[part].copy_(projected.key)
                values[part].copy_(projected.value)
            updated = self.output_block(group, ProjectedKV(keys[part], values[part]))
            if len(leading) == 1:
                group.copy_(updated)
            else:
                tables[table_id, col_id] = updated
            del updated, group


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
        norm = EncoderRMSNorm if cfg.task == "classification" else nn.RMSNorm
        self.norm = norm(cfg.embedding_dim)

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
    ) -> Tensor:
        """Map a batch of tables to row representations.

        Args:
            x: Features [..., rows, columns], with context rows first.
            y: Context labels [..., context_rows], optionally padded on the right.
            categorical_mask: Boolean column types [..., columns].
            num_columns: Valid feature count per table, excluding readouts.
            train_size: Valid label count, shared or per table. Defaults to
                the length of y. Validate GPU lengths before calling.

        Returns:
            Row vectors [..., rows, num_readout_tokens * embedding_dim].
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

        return self._encode(x, y, categorical_mask, num_columns, train_size)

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
        )
        rows = self._encode(
            x, y, cache.categorical_mask, cache.num_columns, x.size(-2), cache
        )
        return rows, cache

    def from_cache(self, x: Tensor, cache: EncoderCache) -> Tensor:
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
    ) -> Tensor:
        rows, columns = x.shape[-2:]
        embedding_step, row_step, column_step = rows, rows, columns
        flat_batches = False
        if (
            not self.training
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
        ):
            budget = memory.chunk_memory_limit(x.device)
            if budget is not None and x.numel():
                batch = math.prod(x.shape[:-2])
                flat_batches = (
                    self.config.task == "classification"
                    and cache is not None
                    and num_columns is None
                    and x.is_cuda
                    and torch.is_autocast_enabled("cuda")
                )
                if flat_batches:
                    embedding_step, row_step, column_step = memory.classifier_chunks(
                        self.config, x, categorical_mask, budget
                    )
                else:
                    row_step, column_step = memory.encoder_chunks(
                        self.config, rows, columns, budget // batch, cached=y is None
                    )
                    embedding_step = row_step

        # All chunks see the same context, including rows outside their slice.
        mean = cache.impute_mean if cache is not None else None
        if mean is None and embedding_step < rows:
            assert train_size is not None
            mean = self.cell_embedding.context_mean(x, train_size)
        labels = None
        if y is not None:
            assert train_size is not None
            labels = self._context_labels(y, train_size)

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
        if flat_batches or row_step < rows or column_step < columns:
            # Only inference uses this private buffer. Never overwrite input or cache.
            for start in range(0, rows, embedding_step):
                part = slice(start, start + embedding_step)
                cells = embed(part)
                if start == 0:
                    shape = (*x.shape[:-1], k + columns, cells.size(-1))
                    tokens = _token_buffer(cells, shape, budget)
                    if tokens is None:
                        readouts = self._staged_layers(
                            cells,
                            embed,
                            rows,
                            embedding_step,
                            row_step,
                            column_step,
                            train_size,
                            num_columns,
                            cache,
                            budget,
                        )
                        return self.norm(readouts).flatten(-2)
                    tokens[..., :k, :] = self.readout_tokens
                tokens[..., part, k:, :] = cells
                del cells
            readouts = self._chunked_layers(
                tokens,
                row_step,
                column_step,
                train_size,
                num_columns,
                cache,
                flat_batches,
            )
            return self.norm(readouts).flatten(-2)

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

        return self.norm(readouts).flatten(-2)

    def _chunked_layers(
        self,
        tokens: Tensor,
        row_step: int,
        column_step: int,
        train_size: int | Tensor | None,
        num_columns: Tensor | None,
        cache: EncoderCache | None,
        flat_batches: bool,
    ) -> Tensor:
        """Reuse one token buffer across alternating column and row passes."""
        k = self.config.num_readout_tokens
        cells = tokens[..., k:, :]
        columns = cells.size(-2)
        column_count = math.prod(cells.shape[:-3]) * columns
        row_tokens = tokens.flatten(0, -3) if flat_batches else tokens
        layers = zip(self.column_blocks, self.row_blocks, strict=True)
        for i, (column, row) in enumerate(layers):
            # Every column sees its complete context, even in the final partial chunk.
            if flat_batches and column_step < column_count:
                assert cache is not None
                column.update_column_batches(
                    cells, cache, i, column_step, train_size is not None
                )
            else:
                column.update_columns(cells, column_step, train_size, cache, i)

            # Row attention needs every feature and all readouts for each row.
            last = i == len(self.row_blocks) - 1
            for group in row_tokens.split(row_step, dim=-3):
                output = group[..., :k, :] if last else group
                output.copy_(row(group, num_columns, readout_only=last))

        return tokens[..., :k, :]

    def _staged_layers(
        self,
        first,
        embed,
        rows,
        embedding_step,
        row_step,
        column_step,
        train_size,
        num_columns,
        cache,
        budget,
    ):
        """Keep as many full-height column bands as fit on CUDA.

        Host bands are contiguous on the long axis. Transfers use larger tiles
        than the attention batches so we never copy one strided column at a
        time through PCIe. Readouts stay on the device throughout.
        """
        *batch, _, width, dim = first.shape
        k = self.config.num_readout_tokens
        device = first.device
        cell_bytes = math.prod(batch) * dim * first.element_size()
        tile_bytes = budget // 2
        band = column_step * max(1, tile_bytes // (rows * cell_bytes * column_step))
        readouts = (
            self.readout_tokens.to(first.dtype).expand(*batch, rows, k, dim).clone()
        )
        bands = []
        for start in range(0, width, band):
            count = min(band, width - start)
            host = memory.use_host_storage(
                device, rows * count * cell_bytes, cache=True
            )
            storage = memory.allocate_staging(
                (*batch, rows, count, dim), dtype=first.dtype, device=device, host=host
            )
            bands.append((start, storage))

        def row_tiles(step):
            size = step * max(1, tile_bytes // (step * (width + k) * cell_bytes))
            for start in range(0, rows, size):
                part = slice(start, min(rows, start + size))
                yield part, first.new_empty((*batch, part.stop - start, width + k, dim))

        def store(part, tokens):
            for start, storage in bands:
                source = tokens[..., k + start : k + start + storage.size(-2), :]
                storage[..., part, :, :].copy_(
                    source if storage.is_cuda else source.contiguous()
                )

        for part, tokens in row_tiles(embedding_step):
            for start in range(part.start, part.stop, embedding_step):
                block = (
                    first if start == 0 else embed(slice(start, start + embedding_step))
                )
                pos = start - part.start
                tokens[..., pos : pos + block.size(-3), k:, :].copy_(block)
                del block
            store(part, tokens)
            del tokens

        for i, (column, row) in enumerate(
            zip(self.column_blocks, self.row_blocks, strict=True)
        ):
            for offset, storage in bands:
                block = storage.to(device)
                column.update_columns(block, column_step, train_size, cache, i, offset)
                if not storage.is_cuda:
                    storage.copy_(block)
                del block
            last = i == len(self.row_blocks) - 1
            for part, tokens in row_tiles(row_step):
                tokens[..., :k, :].copy_(readouts[..., part, :, :])
                for offset, storage in bands:
                    dest = tokens[..., k + offset : k + offset + storage.size(-2), :]
                    dest.copy_(storage[..., part, :, :].to(device))
                for group in tokens.split(row_step, dim=-3):
                    output = group[..., :k, :] if last else group
                    output.copy_(row(group, num_columns, readout_only=last))
                readouts[..., part, :, :].copy_(tokens[..., :k, :])
                if not last:
                    store(part, tokens)
                del tokens, dest, group, output
        return readouts

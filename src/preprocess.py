# Transforms adapted for Neu from NVIDIA Structured Data Models 0.3.0.
# See the License section of README.md for attribution and terms.
"""Context-fitted ensemble views for Neu.

Each four-member cycle uses identity, Yeo-Johnson, robust scaling with
saturation, then Gaussian midranks. The second cycle reuses these fits with
new numerical signs and Latin column permutations. All input statistics are
fitted without labels. Unknown and missing categories share ordinal code -1.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import Tensor


def _moments(x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    finite = x.isfinite()
    count = finite.sum(0).clamp_min(1)
    x = x.masked_fill(~finite, torch.nan)
    mean = x.nansum(0) / count
    variance = (x - mean).square().nansum(0) / count
    return mean, variance, count


def _constant(mean: Tensor, var: Tensor, n: Tensor) -> Tensor:
    eps = torch.finfo(var.dtype).eps
    return var <= n * eps * var + (n * mean * eps).square()


def _yeo_johnson(x: Tensor, exponent: Tensor, log_abs: Tensor) -> Tensor:
    power = torch.where(x >= 0, exponent, 2 - exponent)
    magnitude = (power * log_abs).expm1_().div_(power)
    return torch.where(
        power.abs() < torch.finfo(x.dtype).eps, log_abs, magnitude
    ).copysign_(x)


def _fit_power(x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Fit independent Yeo-Johnson exponents with a batched golden-section search."""
    mean, var, count = _moments(x)
    fixed = _constant(mean, var, count)
    log_abs = x.abs().log1p_()
    jacobian = log_abs.copysign(x).nansum(0)

    def likelihood(exponent):
        z = _yeo_johnson(x, exponent, log_abs)
        z -= z.nansum(0) / count
        variance = z.square_().nansum(0) / count
        valid = variance.isfinite() & (variance >= limits.tiny)
        score = variance.log() * (-count / 2) + (exponent - 1) * jacobian
        return score.masked_fill(~valid, -math.inf)

    # Constrain both branches to keep squared magnitudes representable.
    limits = torch.finfo(x.dtype)
    log_range = (20 * x.abs().nan_to_num_(nan=0).amax(0)).log1p()
    log_range.masked_fill_(log_range == 0, 1.0)
    lo = ((math.log(limits.tiny) - math.log(limits.eps)) / 2) / log_range
    hi = ((math.log(limits.max) + math.log(limits.eps)) / 2) / log_range
    negative = x < 0
    mixed_lo = torch.maximum(lo, 2 - hi)
    mixed_hi = torch.minimum(hi, 2 - mixed_lo)
    all_negative = (negative | x.isnan()).all(0)
    left = torch.where(all_negative, 2 - hi, torch.where(negative.any(0), mixed_lo, lo))
    right = torch.where(
        all_negative, 2 - lo, torch.where(negative.any(0), mixed_hi, hi)
    )
    left.masked_fill_(fixed, 1)
    right.masked_fill_(fixed, 1)
    ratio = (math.sqrt(5) - 1) / 2
    span = (right - left) * ratio
    a, b = right - span, left + span
    fa, fb = likelihood(a), likelihood(b)
    for _ in range(44):
        higher = fb > fa
        left = torch.where(higher, a, left)
        right = torch.where(higher, right, b)
        span = (right - left) * ratio
        a, b = torch.where(higher, b, right - span), torch.where(higher, left + span, a)
        score = likelihood(torch.where(higher, b, a))
        fa, fb = torch.where(higher, fb, score), torch.where(higher, score, fa)

    exponent = (left + right) / 2
    mu, variance, n = _moments(_yeo_johnson(x, exponent, log_abs))
    sigma = variance.sqrt().masked_fill_(_constant(mu, variance, n), 1)
    return exponent, mu, sigma


# Ranking uses several int64 index arrays and float64 workspaces per cell.
# Columns are independent, but all rows of each column must be ranked together.
_RANK_TILE_CELLS = 16 * 2**20


def _rank_knots(x: Tensor, limit: int = 8192) -> tuple[Tensor, Tensor]:
    """Store empirical midranks. Preserve ties, endpoints and small vocabularies."""
    if x.is_cuda and x.numel() > _RANK_TILE_CELLS and x.size(1) > 1:
        width = max(1, _RANK_TILE_CELLS // len(x))
        blocks = [_rank_knots(part, limit) for part in x.split(width, dim=1)]
        knots, probs = zip(*blocks, strict=True)
        return torch.cat(knots), torch.cat(probs)
    values = x.T.nan_to_num(nan=math.inf).sort(dim=-1).values.contiguous()
    count = values.isfinite().sum(-1, keepdim=True)
    last = count - 1
    first_idx = torch.searchsorted(values, values)
    after_idx = torch.searchsorted(values, values, right=True)
    prob = (first_idx + after_idx).to(x.dtype) / (2 * count)
    prob.clamp_(max=1 - torch.finfo(x.dtype).eps)
    rows = torch.arange(len(x), device=x.device)
    if len(x) <= limit:
        indices = rows.minimum(last)
    else:
        distinct = (first_idx == rows).cumsum(-1) - 1
        end = distinct.gather(1, last)
        step = rows[:limit]
        exact = torch.searchsorted(distinct, step.minimum(end))
        lower = torch.special.ndtri(prob[:, :1])
        upper = torch.special.ndtri(prob.gather(1, last))
        targets = torch.special.ndtr(
            torch.lerp(lower, upper, step.to(x.dtype) / (limit - 1))
        )
        high = torch.searchsorted(prob, targets).minimum(last)
        low = (high - 1).clamp_min(0)
        nearer_low = targets - prob.gather(1, low) < prob.gather(1, high) - targets
        spaced = torch.where(nearer_low, low, high)
        spaced[:, :1], spaced[:, -1:] = 0, last
        indices = torch.where(end < limit, exact, spaced)
    return values.gather(1, indices), prob.gather(1, indices)


def _rank_gaussian(x: Tensor, knots: Tensor, prob: Tensor) -> Tensor:
    if x.is_cuda and x.numel() > _RANK_TILE_CELLS and x.size(1) > 1:
        width = max(1, _RANK_TILE_CELLS // len(x))
        output = x.new_empty(x.T.shape).T
        for start in range(0, x.size(1), width):
            part = slice(start, start + width)
            output[:, part] = _rank_gaussian(x[:, part], knots[part], prob[part])
        return output
    query = x.T.contiguous()
    right = torch.searchsorted(knots, query, right=True).clamp_(1, knots.size(1) - 1)
    left = right - 1
    low = knots.gather(1, left)
    width = knots.gather(1, right) - low
    weight = torch.where(width != 0, (query - low) / width, 0.0)
    p = torch.lerp(prob.gather(1, left), prob.gather(1, right), weight)
    p = torch.where(query <= knots[:, :1], prob[:, :1], p)
    p = torch.where(query >= knots[:, -1:], prob[:, -1:], p)
    return torch.special.ndtri(p).T.masked_fill_(x.isnan(), torch.nan)


def _bounds(x: Tensor) -> tuple[Tensor, Tensor]:
    """Estimate four-sigma bounds twice, omitting outliers in the second pass."""
    valid = x.isfinite()
    for _ in range(2):
        count = valid.sum(0)
        mean = torch.where(valid, x, 0.0).sum(0) / count.clamp_min(1)
        centered = (x - mean).masked_fill_(~valid, 0)
        deviation = (centered.square_().sum(0) / (count - 1).clamp_min(1)).sqrt_()
        radius = 4 * deviation.clamp_min_(1e-6)
        lower, upper = mean - radius, mean + radius
        valid = (x >= lower) & (x <= upper)
    return lower, upper


@dataclass
class _Transform:
    """One of four transforms fitted once for all members that use it."""

    kind: int
    params: tuple[Tensor, ...]
    lower: Tensor
    upper: Tensor

    @staticmethod
    def _apply(x, kind, params):
        if kind == 0:
            return x
        if kind == 1:
            exponent, mean, scale = params
            z = _yeo_johnson(x, exponent, x.abs().log1p_())
            bound = torch.finfo(x.dtype).max
            return z.sub_(mean).div_(scale).clamp_(-bound, bound)
        if kind == 2:
            median, scale = params
            z = (x - median) / scale
            unit = (z / 3).abs_()
            return unit / (1 + unit.square()).sqrt_() * 3 * z.sign()
        return _rank_gaussian(x, *params)

    @classmethod
    def fit(cls, x: Tensor, kind: int):
        if kind == 1:
            params = _fit_power(x)
        elif kind == 2:
            low, median, high = x.nanquantile(x.new_tensor([0.25, 0.5, 0.75]), dim=0)
            params = (median, torch.where(low == high, 1.0, high - low))
        elif kind == 3:
            params = _rank_knots(x)
        else:
            params = ()
        z = cls._apply(x, kind, params)
        return cls(kind, params, *_bounds(z))

    def transform(self, x: Tensor) -> Tensor:
        z = self._apply(x, self.kind, self.params)
        slack = z.abs().log1p_()
        return z.clamp(self.lower - slack, self.upper + slack)


@dataclass
class _Block:
    keep: Tensor
    mean: Tensor
    scale: Tensor
    transforms: list[_Transform]

    @classmethod
    def fit(cls, x: Tensor, count: int, *, member: int | None = None):
        keep = (x != x[:1]).any(0) & ~x.isnan().all(0)
        if len(x) == 1:
            keep = ~x.isnan().all(0)
        x = x[:, keep].double()
        mean, variance, _ = _moments(x)
        scale = variance.sqrt() + 1e-6
        z = ((x - mean) / scale).clamp_(-100, 100)
        kinds = range(min(4, count)) if member is None else (member % 4,)
        transforms = [_Transform.fit(z, i) for i in kinds] if z.size(1) else []
        return cls(keep, mean, scale, transforms)

    def transform(self, x: Tensor, member: int | None = None) -> list[Tensor]:
        z = ((x[:, self.keep].double() - self.mean) / self.scale).clamp_(-100, 100)
        if member is not None and self.transforms:
            return [self.transforms[member % len(self.transforms)].transform(z)]
        return [view.transform(z) for view in self.transforms] or [z]


def _categorical(series: pd.Series) -> bool:
    dtype = series.dtype
    if pd.api.types.is_datetime64_any_dtype(dtype):
        return False
    if isinstance(dtype, pd.CategoricalDtype) or pd.api.types.is_bool_dtype(dtype):
        return True
    if pd.api.types.is_numeric_dtype(dtype):
        return (
            len(series) >= 151
            and series.iloc[:1024].nunique(dropna=False) <= 3
            and 1 < series.nunique(dropna=False) <= 3
        )
    return True


def _frame(X, values) -> pd.DataFrame:
    return X if isinstance(X, pd.DataFrame) else pd.DataFrame(values).infer_objects()


@dataclass
class _TableFit:
    """Fitted statistics and category dictionaries for one context."""

    numeric: _Block
    categorical: _Block
    categories: dict[int, pd.Index]
    log_counts: dict[int, Tensor]


class FeaturePreprocessor:
    """Fit transforms, vocabularies and ensemble randomness on context rows only."""

    def __init__(self, device: torch.device, count: int):
        self.device = device
        self.count = count

    def input_mask(self) -> np.ndarray:
        """Original columns retained by at least one fit, before Latin selection."""
        mask = torch.zeros(
            len(self.categorical_mask), dtype=torch.bool, device=self.device
        )
        cat = torch.as_tensor(self.categorical_mask, device=self.device)
        for state in getattr(self, "samples", (self,)):
            mask[~cat] |= state.numeric.keep
            mask[cat] |= state.categorical.keep[len(state.log_counts) :]
        return mask.cpu().numpy()

    def fitted_bytes(self) -> int:
        """Payload of feature statistics, including empirical-rank knots."""
        size = 0
        for state in getattr(self, "samples", (self,)):
            size += sum(x.nbytes for x in state.log_counts.values())
            for block in (state.numeric, state.categorical):
                size += block.keep.nbytes + block.mean.nbytes + block.scale.nbytes
                for view in block.transforms:
                    size += view.lower.nbytes + view.upper.nbytes
                    size += sum(t.nbytes for t in view.params)
        return size

    def _encode(
        self, df, categories, log_counts, *, fit: bool
    ) -> tuple[Tensor, Tensor]:
        numerical = df.iloc[:, ~self.categorical_mask].copy()
        for name, column in numerical.items():
            if pd.api.types.is_datetime64_any_dtype(column.dtype):
                numerical[name] = column.astype("int64")
            elif not pd.api.types.is_numeric_dtype(column.dtype):
                numerical[name] = pd.to_numeric(column, errors="coerce")
        numbers = numerical.to_numpy(dtype=np.float32, na_value=np.nan)
        x = torch.as_tensor(
            numbers if numbers.flags.writeable else numbers.copy(), device=self.device
        )

        encoded = []
        counts = []
        for i in np.flatnonzero(self.categorical_mask):
            series = df.iloc[:, i]
            if fit:
                categories[i] = pd.Index(
                    np.asarray(series.dropna().unique())
                ).sort_values()
            vocab = categories[i]
            codes = vocab.get_indexer(series)
            ids = torch.tensor(codes, dtype=torch.long, device=self.device)
            encoded.append(ids)
            if len(vocab) > 50:
                # Unknown and missing values share the last bucket. No labels are used.
                bucket = ids.masked_fill(ids < 0, len(vocab))
                if fit:
                    hist = torch.bincount(bucket, minlength=len(vocab) + 1)
                    log_counts[i] = hist.float().log1p()
                counts.append(log_counts[i][bucket])
        cat = torch.stack(counts + encoded, dim=1).float() if encoded else x[:, :0]
        return x, cat

    def _fit_table(self, df, member=None):
        categories, log_counts = {}, {}
        x, cat = self._encode(df, categories, log_counts, fit=True)
        numeric = _Block.fit(x, self.count, member=member)
        categorical = _Block.fit(cat, self.count, member=member)
        # Count features are numerical but go through the categorical branch.
        types = torch.arange(cat.size(1), device=self.device) >= len(log_counts)
        types = torch.cat(
            (
                torch.zeros_like(numeric.mean, dtype=torch.bool),
                types[categorical.keep],
            )
        )
        if not len(types):
            raise ValueError("X contains no informative features")
        return _TableFit(numeric, categorical, categories, log_counts), x, cat, types

    @staticmethod
    def _draw_signs(numeric, generator):
        negate = numeric.mean.new_empty(1, numeric.mean.numel())
        return 1 - 2 * negate.bernoulli_(0.5, generator=generator)

    def fit_transform(
        self,
        X,
        values,
        mask,
        generator,
        *,
        context_indices: Tensor | None = None,
        fit_on_sample: bool = False,
    ) -> tuple[Tensor, ...]:
        df = _frame(X, values)
        self.categorical_mask = (
            np.array([_categorical(df.iloc[:, i]) for i in range(df.shape[1])])
            if mask is None
            else mask.copy()
        )
        if fit_on_sample and context_indices is not None:
            return self._fit_samples(df, context_indices, generator)
        state, x, cat, types = self._fit_table(df)
        self.numeric, self.categorical = state.numeric, state.categorical
        self.categories, self.log_counts = state.categories, state.log_counts
        width = len(types)
        self.signs = [
            self._draw_signs(self.numeric, generator) for _ in range(self.count)
        ]
        base = torch.randperm(width, device=self.device, generator=generator)
        rows = torch.randperm(width, device=self.device, generator=generator)[:500]
        self.orders = [base[(i - rows) % width] for i in range(self.count)]
        self.masks = [types[order] for order in self.orders]
        return self._views(x, cat, context_indices)

    def _fit_samples(self, df, indices, generator):
        # Each member has a different vocabulary, numerical fit and possibly
        # width. Draw the shared Latin permutations after all numerical signs.
        self.samples = []
        self.signs = []
        types, tables = [], []
        for i, rows in enumerate(indices.cpu().numpy()):
            state, x, cat, flags = self._fit_table(df.iloc[rows], member=i)
            self.samples.append(state)
            types.append(flags)
            self.signs.append(self._draw_signs(state.numeric, generator))
            tables.append(self._member_features(state, x, cat, i))
            del x, cat
        width = max(map(len, types))
        base = torch.randperm(width, device=self.device, generator=generator)
        rows = torch.randperm(width, device=self.device, generator=generator)
        self.orders, self.masks = [], []
        for i, flags in enumerate(types):
            n = len(flags)
            order = base[base < n][(i - rows[rows < n][:500]) % n]
            self.orders.append(order)
            self.masks.append(flags[order])
            tables[i] = tables[i].index_select(1, order)
        return tuple(tables)

    def _member_features(self, state, x, cat, i):
        values = state.numeric.transform(x, i)[0] * self.signs[i]
        codes = state.categorical.transform(cat, i)[0]
        return torch.cat((values, codes), dim=1).float()

    def _views(
        self, x: Tensor, cat: Tensor, context_indices: Tensor | None = None
    ) -> tuple[Tensor, ...]:
        numbers = self.numeric.transform(x)
        categories = self.categorical.transform(cat)
        views = []
        for i, order in enumerate(self.orders):
            values = numbers[i % len(numbers)]
            codes = categories[i % len(categories)]
            # Select training rows before materializing each member's view.
            # Query transforms always use every row.
            if context_indices is not None:
                rows = context_indices[i]
                values = values.index_select(0, rows)
                codes = codes.index_select(0, rows)
            values = values * self.signs[i]
            views.append(
                torch.cat((values, codes), dim=1).index_select(1, order).float()
            )
        return tuple(views)

    def transform_member(self, df, i):
        """Transform a query tile without materializing other members."""
        state = self.samples[i] if hasattr(self, "samples") else self
        x, cat = self._encode(df, state.categories, state.log_counts, fit=False)
        return self._member_features(state, x, cat, i).index_select(1, self.orders[i])

    def transform(self, X, values) -> tuple[Tensor, ...]:
        df = _frame(X, values)
        if hasattr(self, "samples"):
            return tuple(self.transform_member(df, i) for i in range(self.count))
        return self._views(
            *self._encode(df, self.categories, self.log_counts, fit=False)
        )


# Existing fitted classifiers are pickled with this module attribute.
ClassificationPreprocessor = FeaturePreprocessor

"""GPU/CPU vectorized strictly-causal PyTorch tensor operator library for 2D panels.

Panel convention:
- Every tensor `x` has shape `(T, N)` where axis 0 is chronologically ordered
  time (`t = 0 .. T - 1`) and axis 1 is the cross-section (`i = 0 .. N - 1`).
- Every operator is strictly causal: output at time `t` depends ONLY on inputs
  at times `<= t` (never `t + 1` or later).
- Every operator is NaN-safe and supports both CPU and CUDA (`float32` / `float64`).
- `OP_REGISTRY` exposes `OpSpec` descriptors ready for Wave 3 AlphaGen RL mining.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any

import numpy as np
import polars as pl
import torch

__all__ = [
    "OpSpec",
    "OP_REGISTRY",
    "DEFAULT_ROLLING_WINDOWS",
    "op_abs",
    "op_log",
    "op_sign",
    "op_cs_rank",
    "op_add",
    "op_sub",
    "op_mul",
    "op_div",
    "op_greater",
    "op_less",
    "op_ref",
    "op_delta",
    "op_ts_mean",
    "op_ts_std",
    "op_ts_max",
    "op_ts_min",
    "op_ts_rank",
    "op_ts_corr",
    "polars_to_panel_tensors",
    "panel_tensor_to_polars",
    "panel_tensors_to_polars",
]

DEFAULT_ROLLING_WINDOWS: tuple[int, ...] = (5, 10, 20, 60)
_DIV_EPS: float = 1e-8
_CORR_EPS: float = 1e-12


def _check_panel_2d(x: torch.Tensor, name: str = "x") -> None:
    if x.ndim != 2:
        raise ValueError(f"Expected 2D panel tensor `(T, N)` for '{name}', got shape {tuple(x.shape)}.")


def _check_window(d: int, op_name: str, allow_zero: bool = False) -> None:
    min_d = 0 if allow_zero else 1
    if not isinstance(d, int) or d < min_d:
        raise ValueError(f"{op_name} requires integer window d >= {min_d}, got {d!r}.")


def _check_pair_2d(x: torch.Tensor, y: torch.Tensor) -> None:
    _check_panel_2d(x, "x")
    _check_panel_2d(y, "y")
    if x.shape != y.shape:
        raise ValueError(f"Panel shape mismatch: {tuple(x.shape)} vs {tuple(y.shape)}.")


# ---------------------------------------------------------------------------
# 1. Unary Operators (lookback = 0)
# ---------------------------------------------------------------------------


def op_abs(x: torch.Tensor) -> torch.Tensor:
    """Element-wise absolute value `|x|`."""
    _check_panel_2d(x)
    return torch.abs(x)


def op_log(x: torch.Tensor) -> torch.Tensor:
    """Signed log transform `sign(x) * log1p(|x|)` (NaN-safe, smooth at 0)."""
    _check_panel_2d(x)
    return torch.sign(x) * torch.log1p(torch.abs(x))


def op_sign(x: torch.Tensor) -> torch.Tensor:
    """Element-wise sign in `{-1, 0, +1}` (NaN preserved)."""
    _check_panel_2d(x)
    return torch.sign(x)


def op_cs_rank(x: torch.Tensor) -> torch.Tensor:
    """Per-row cross-sectional percentile rank in `[-0.5, 0.5]` (NaN-safe, tie-averaged).

    Each row `t` is ranked strictly independently (zero cross-day look-ahead).
    Non-finite entries (`NaN`, `±inf`) are excluded from ranking and returned as `NaN`.
    Ties receive their exact average rank; a row with 1 valid element maps to `0.0`.
    """
    _check_panel_2d(x)
    T, N = x.shape
    if T == 0 or N == 0:
        return x.clone()

    valid = torch.isfinite(x)
    count = valid.sum(dim=1, keepdim=True)
    pos = torch.arange(N, device=x.device, dtype=x.dtype).unsqueeze(0).expand(T, N)

    inf_val = torch.full_like(x, float("inf"))
    x_asc = torch.where(valid, x, inf_val)
    order_asc = torch.argsort(x_asc, dim=1, descending=False, stable=True)
    r_asc = torch.empty_like(x)
    r_asc.scatter_(1, order_asc, pos)

    x_desc_neg = torch.where(valid, -x + 0.0, inf_val)
    order_desc = torch.argsort(x_desc_neg, dim=1, descending=False, stable=True)
    r_desc = torch.empty_like(x)
    r_desc.scatter_(1, order_desc, pos)

    count_f = count.to(x.dtype)
    avg_rank = 0.5 * (r_asc + (count_f - 1.0 - r_desc))
    denom = (count_f - 1.0).clamp(min=1.0)
    pct = torch.where(count > 1, avg_rank / denom - 0.5, torch.zeros_like(x))
    return torch.where(valid, pct, torch.full_like(x, float("nan")))


# ---------------------------------------------------------------------------
# 2. Binary Operators (lookback = 0)
# ---------------------------------------------------------------------------


def op_add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Element-wise addition `x + y`."""
    _check_pair_2d(x, y)
    return x + y


def op_sub(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Element-wise subtraction `x - y`."""
    _check_pair_2d(x, y)
    return x - y


def op_mul(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Element-wise multiplication `x * y`."""
    _check_pair_2d(x, y)
    return x * y


def op_div(x: torch.Tensor, y: torch.Tensor, eps: float = _DIV_EPS) -> torch.Tensor:
    """Safe element-wise division `x / y` guarding `|y| < eps` while preserving NaNs."""
    _check_pair_2d(x, y)
    eps_pos = torch.full_like(y, float(eps))
    eps_neg = torch.full_like(y, -float(eps))
    safe_small = torch.where(y >= 0.0, eps_pos, eps_neg)
    denom = torch.where(torch.abs(y) < eps, safe_small, y)
    return x / denom


def op_greater(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Element-wise maximum `max(x, y)`."""
    _check_pair_2d(x, y)
    return torch.maximum(x, y)


def op_less(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Element-wise minimum `min(x, y)`."""
    _check_pair_2d(x, y)
    return torch.minimum(x, y)


# ---------------------------------------------------------------------------
# 3. Strictly Causal Rolling Time-Series Operators (axis 0)
# ---------------------------------------------------------------------------


def op_ref(x: torch.Tensor, d: int) -> torch.Tensor:
    """Causal lag `out[t] = x[t - d]` for `t >= d`, `NaN` for `t < d`."""
    _check_panel_2d(x)
    _check_window(d, "op_ref", allow_zero=True)
    if d == 0:
        return x.clone()
    T, N = x.shape
    out = torch.full((T, N), float("nan"), dtype=x.dtype, device=x.device)
    if d < T:
        out[d:] = x[:-d]
    return out


def op_delta(x: torch.Tensor, d: int) -> torch.Tensor:
    """Causal difference `x[t] - x[t - d]` for `t >= d`, `NaN` for `t < d`."""
    _check_panel_2d(x)
    _check_window(d, "op_delta", allow_zero=True)
    if d == 0:
        return torch.where(torch.isnan(x), x, torch.zeros_like(x))
    return x - op_ref(x, d)


def op_ts_mean(x: torch.Tensor, d: int) -> torch.Tensor:
    """Strictly causal rolling mean over `[t - d + 1 .. t]` (NaN-safe)."""
    _check_panel_2d(x)
    _check_window(d, "op_ts_mean")
    T, N = x.shape
    out = torch.full((T, N), float("nan"), dtype=x.dtype, device=x.device)
    if T < d:
        return out
    win = x.unfold(0, d, 1).contiguous()  # (T - d + 1, N, d)
    valid = ~torch.isnan(win)
    count = valid.sum(dim=-1)
    total = torch.where(valid, win, torch.zeros_like(win)).sum(dim=-1)
    mean = total / count.clamp(min=1).to(x.dtype)
    out[d - 1 :] = torch.where(count > 0, mean, torch.full_like(mean, float("nan")))
    return out


def op_ts_std(x: torch.Tensor, d: int) -> torch.Tensor:
    """Strictly causal rolling unbiased standard deviation over `[t - d + 1 .. t]` (NaN-safe)."""
    _check_panel_2d(x)
    _check_window(d, "op_ts_std")
    T, N = x.shape
    out = torch.full((T, N), float("nan"), dtype=x.dtype, device=x.device)
    if T < d or d < 2:
        return out
    win = x.unfold(0, d, 1).contiguous()  # (T - d + 1, N, d)
    valid = ~torch.isnan(win)
    count = valid.sum(dim=-1)
    mean = (
        torch.where(valid, win, torch.zeros_like(win)).sum(dim=-1, keepdim=True)
        / count.clamp(min=1).to(x.dtype).unsqueeze(-1)
    )
    diff = torch.where(valid, win - mean, torch.zeros_like(win))
    var = (diff * diff).sum(dim=-1) / (count - 1).clamp(min=1).to(x.dtype)
    std = torch.sqrt(var.clamp(min=0.0))
    out[d - 1 :] = torch.where(count >= 2, std, torch.full_like(std, float("nan")))
    return out


def op_ts_max(x: torch.Tensor, d: int) -> torch.Tensor:
    """Strictly causal rolling maximum over `[t - d + 1 .. t]` (NaN-safe)."""
    _check_panel_2d(x)
    _check_window(d, "op_ts_max")
    T, N = x.shape
    out = torch.full((T, N), float("nan"), dtype=x.dtype, device=x.device)
    if T < d:
        return out
    win = x.unfold(0, d, 1).contiguous()
    valid = ~torch.isnan(win)
    count = valid.sum(dim=-1)
    filled = torch.where(valid, win, torch.full_like(win, float("-inf")))
    mx = filled.max(dim=-1).values
    out[d - 1 :] = torch.where(count > 0, mx, torch.full_like(mx, float("nan")))
    return out


def op_ts_min(x: torch.Tensor, d: int) -> torch.Tensor:
    """Strictly causal rolling minimum over `[t - d + 1 .. t]` (NaN-safe)."""
    _check_panel_2d(x)
    _check_window(d, "op_ts_min")
    T, N = x.shape
    out = torch.full((T, N), float("nan"), dtype=x.dtype, device=x.device)
    if T < d:
        return out
    win = x.unfold(0, d, 1).contiguous()
    valid = ~torch.isnan(win)
    count = valid.sum(dim=-1)
    filled = torch.where(valid, win, torch.full_like(win, float("inf")))
    mn = filled.min(dim=-1).values
    out[d - 1 :] = torch.where(count > 0, mn, torch.full_like(mn, float("nan")))
    return out


def op_ts_rank(x: torch.Tensor, d: int) -> torch.Tensor:
    """Strictly causal rolling percentile rank of `x[t]` inside `[t - d + 1 .. t]` in `[0, 1]`.

    Uses tie-averaged ranking over valid observations in the window. Returns `0.5`
    when only `x[t]` itself is valid (`count == 1`), and `NaN` when `x[t]` is `NaN`.
    """
    _check_panel_2d(x)
    _check_window(d, "op_ts_rank")
    T, N = x.shape
    out = torch.full((T, N), float("nan"), dtype=x.dtype, device=x.device)
    if T < d:
        return out
    win = x.unfold(0, d, 1).contiguous()  # (T - d + 1, N, d)
    valid = ~torch.isnan(win)
    cur = win[..., -1:]  # (T - d + 1, N, 1)
    cur_valid = ~torch.isnan(cur.squeeze(-1))
    count = valid.sum(dim=-1)

    lt = (valid & (win < cur)).sum(dim=-1).to(x.dtype)
    eq = (valid & (win == cur)).sum(dim=-1).to(x.dtype)
    avg_pos = lt + 0.5 * (eq - 1.0)
    rank = torch.where(
        count > 1,
        avg_pos / (count - 1).clamp(min=1).to(x.dtype),
        torch.full_like(avg_pos, 0.5),
    )
    out[d - 1 :] = torch.where(cur_valid & (count > 0), rank, torch.full_like(rank, float("nan")))
    return out


def op_ts_corr(x: torch.Tensor, y: torch.Tensor, d: int) -> torch.Tensor:
    """Strictly causal rolling Pearson correlation between `x` and `y` over `[t - d + 1 .. t]`."""
    _check_pair_2d(x, y)
    _check_window(d, "op_ts_corr")
    T, N = x.shape
    out = torch.full((T, N), float("nan"), dtype=x.dtype, device=x.device)
    if T < d or d < 2:
        return out
    wx = x.unfold(0, d, 1).contiguous()
    wy = y.unfold(0, d, 1).contiguous()
    valid = (~torch.isnan(wx)) & (~torch.isnan(wy))
    count = valid.sum(dim=-1)
    denom_cnt = count.clamp(min=1).to(x.dtype).unsqueeze(-1)

    mx = torch.where(valid, wx, torch.zeros_like(wx)).sum(dim=-1, keepdim=True) / denom_cnt
    my = torch.where(valid, wy, torch.zeros_like(wy)).sum(dim=-1, keepdim=True) / denom_cnt
    dx = torch.where(valid, wx - mx, torch.zeros_like(wx))
    dy = torch.where(valid, wy - my, torch.zeros_like(wy))

    cov = (dx * dy).sum(dim=-1)
    vx = (dx * dx).sum(dim=-1)
    vy = (dy * dy).sum(dim=-1)
    denom = torch.sqrt((vx * vy).clamp(min=0.0))
    raw_corr = (cov / denom.clamp(min=_CORR_EPS)).clamp(-1.0, 1.0)
    out[d - 1 :] = torch.where(
        (count >= 2) & (denom > _CORR_EPS),
        raw_corr,
        torch.full_like(raw_corr, float("nan")),
    )
    return out


# ---------------------------------------------------------------------------
# 4. Operator Specification & Registry (for Wave 3 AlphaGen RL Mining)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OpSpec:
    """Descriptor for an expression-tree tensor operator."""

    name: str
    arity: int
    fn: Callable[..., torch.Tensor]
    lookback: int = 0
    window: int | None = None


def _build_op_registry() -> dict[str, OpSpec]:
    reg: dict[str, OpSpec] = {}

    unary_ops: list[tuple[str, Callable[[torch.Tensor], torch.Tensor]]] = [
        ("abs", op_abs),
        ("log", op_log),
        ("sign", op_sign),
        ("cs_rank", op_cs_rank),
    ]
    for name, fn in unary_ops:
        reg[name] = OpSpec(name=name, arity=1, fn=fn, lookback=0, window=None)

    binary_ops: list[tuple[str, Callable[[torch.Tensor, torch.Tensor], torch.Tensor]]] = [
        ("add", op_add),
        ("sub", op_sub),
        ("mul", op_mul),
        ("div", op_div),
        ("greater", op_greater),
        ("less", op_less),
    ]
    for name, fn in binary_ops:
        reg[name] = OpSpec(name=name, arity=2, fn=fn, lookback=0, window=None)

    rolling_unary: list[tuple[str, Callable[..., torch.Tensor]]] = [
        ("ref", op_ref),
        ("delta", op_delta),
        ("ts_mean", op_ts_mean),
        ("ts_std", op_ts_std),
        ("ts_max", op_ts_max),
        ("ts_min", op_ts_min),
        ("ts_rank", op_ts_rank),
    ]
    for d in DEFAULT_ROLLING_WINDOWS:
        for base_name, base_fn in rolling_unary:
            op_name = f"{base_name}_{d}"
            reg[op_name] = OpSpec(
                name=op_name,
                arity=1,
                fn=partial(base_fn, d=d),
                lookback=d,
                window=d,
            )
        corr_name = f"ts_corr_{d}"
        reg[corr_name] = OpSpec(
            name=corr_name,
            arity=2,
            fn=partial(op_ts_corr, d=d),
            lookback=d,
            window=d,
        )

    return reg


OP_REGISTRY: dict[str, OpSpec] = _build_op_registry()


# ---------------------------------------------------------------------------
# 5. Polars <-> 2D Panel Tensor Conversion Helpers
# ---------------------------------------------------------------------------


def polars_to_panel_tensors(
    df: pl.DataFrame,
    feature_cols: list[str],
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[dict[str, torch.Tensor], list[Any], list[str]]:
    """Convert a long `(date, code, *feature_cols)` Polars panel into `(T, N)` tensors.

    Returns
    -------
    tensors : dict[str, torch.Tensor]
        Mapping `col -> tensor` of shape `(T, N)` on `device` with `dtype`.
        Missing `(date, code)` cells are filled with `NaN`.
    dates : list
        Sorted unique dates along axis 0 (`len == T`).
    codes : list[str]
        Sorted unique stock codes along axis 1 (`len == N`).
    """
    missing = [c for c in ["date", "code", *feature_cols] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in polars_to_panel_tensors: {missing}")

    if df.height == 0:
        empty = torch.empty((0, 0), dtype=dtype, device=device)
        return {c: empty.clone() for c in feature_cols}, [], []

    dates = sorted(df["date"].unique().to_list())
    codes = sorted(df["code"].unique().to_list())
    T = len(dates)
    N = len(codes)

    date_to_idx = {d: i for i, d in enumerate(dates)}
    code_to_idx = {c: j for j, c in enumerate(codes)}

    row_dates = df["date"].to_list()
    row_codes = df["code"].to_list()
    t_idx = np.fromiter((date_to_idx[d] for d in row_dates), dtype=np.int64, count=df.height)
    n_idx = np.fromiter((code_to_idx[c] for c in row_codes), dtype=np.int64, count=df.height)

    np_dtype = np.float64 if dtype == torch.float64 else np.float32
    tensors: dict[str, torch.Tensor] = {}
    for col in feature_cols:
        mat = np.full((T, N), np.nan, dtype=np_dtype)
        vals = df[col].cast(pl.Float64).fill_null(float("nan")).to_numpy()
        mat[t_idx, n_idx] = vals.astype(np_dtype, copy=False)
        tensors[col] = torch.as_tensor(mat, dtype=dtype, device=device)

    return tensors, dates, codes


def panel_tensor_to_polars(
    tensor: torch.Tensor,
    dates: list[Any],
    codes: list[str],
    col_name: str = "factor",
    nan_to_null: bool = True,
) -> pl.DataFrame:
    """Convert a single `(T, N)` panel tensor back into a long `(date, code, col_name)` DataFrame."""
    return panel_tensors_to_polars(
        {col_name: tensor},
        dates=dates,
        codes=codes,
        nan_to_null=nan_to_null,
    )


def panel_tensors_to_polars(
    tensors: dict[str, torch.Tensor],
    dates: list[Any],
    codes: list[str],
    nan_to_null: bool = True,
) -> pl.DataFrame:
    """Convert a dict of `(T, N)` panel tensors into a long Polars DataFrame."""
    T = len(dates)
    N = len(codes)
    for name, ten in tensors.items():
        _check_panel_2d(ten, name)
        if ten.shape != (T, N):
            raise ValueError(
                f"Tensor '{name}' has shape {tuple(ten.shape)}, expected ({T}, {N})."
            )

    if T == 0 or N == 0:
        schema: dict[str, pl.DataType] = {"date": pl.Date, "code": pl.Utf8}
        for name in tensors:
            schema[name] = pl.Float64
        return pl.DataFrame(schema=schema)

    date_col = [d for d in dates for _ in range(N)]
    code_col = codes * T
    data: dict[str, Any] = {"date": date_col, "code": code_col}
    for name, ten in tensors.items():
        arr = ten.detach().cpu().to(torch.float64).numpy().reshape(T * N)
        data[name] = arr

    df = pl.DataFrame(data)
    if nan_to_null:
        df = df.with_columns(
            [
                pl.when(pl.col(name).is_finite())
                .then(pl.col(name))
                .otherwise(None)
                .cast(pl.Float64)
                .alias(name)
                for name in tensors
            ]
        )
    return df

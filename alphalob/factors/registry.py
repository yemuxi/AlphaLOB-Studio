"""Factor registry and strictly causal cross-sectional normalization.

Design guarantees:
- Every registered factor declares its exact `lookback` (in trading days) and is
  wrapped in a `FactorSpec` with both `.compute(df)` and `__call__(df)`.
- Importing `alphalob.factors.registry` automatically registers all base daily
  factors defined in `alphalob.factors.price_volume`, so downstream pipelines
  and the automated anti-lookahead suite (`tests/lookahead/test_perturbation.py`)
  always see the full factor catalog immediately.
- `cross_sectional_normalize` operates strictly per-date (`over("date")`) with
  deterministic sorting (`["date", "code"]`) to guarantee zero cross-day
  look-ahead bias (bit-for-bit invariant under future perturbation/truncation).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import polars as pl

__all__ = [
    "FactorSpec",
    "FACTOR_REGISTRY",
    "REGISTRY",
    "register_factor",
    "list_registered_factors",
    "get_factor",
    "compute_factor",
    "compute_all_registered_factors",
    "cross_sectional_normalize",
]

_MAD_SCALE: float = 1.4826
_STD_EPS: float = 1e-12


@dataclass(frozen=True)
class FactorSpec:
    """Specification and callable wrapper for a registered causal factor."""

    name: str
    lookback: int
    fn: Callable[[pl.DataFrame], pl.DataFrame]
    category: str = "price_volume"
    description: str = ""

    def compute(self, df: pl.DataFrame) -> pl.DataFrame:
        """Compute this factor on `df`."""
        return self.fn(df)

    def __call__(self, df: pl.DataFrame) -> pl.DataFrame:
        """Allow `FactorSpec` instances to be called directly."""
        return self.compute(df)


FACTOR_REGISTRY: dict[str, FactorSpec] = {}
REGISTRY: dict[str, FactorSpec] = FACTOR_REGISTRY


def register_factor(
    name: str,
    lookback: int,
    category: str = "price_volume",
    description: str = "",
) -> Callable[[Callable[[pl.DataFrame], pl.DataFrame]], Callable[[pl.DataFrame], pl.DataFrame]]:
    """Decorator to register a strictly causal factor in `FACTOR_REGISTRY`."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Factor name must be a non-empty string.")
    if not isinstance(lookback, int) or lookback < 0:
        raise ValueError(f"Factor '{name}' lookback must be a non-negative integer, got {lookback!r}.")

    def _decorator(
        fn: Callable[[pl.DataFrame], pl.DataFrame],
    ) -> Callable[[pl.DataFrame], pl.DataFrame]:
        spec = FactorSpec(
            name=name,
            lookback=lookback,
            fn=fn,
            category=category,
            description=description,
        )
        FACTOR_REGISTRY[name] = spec
        return fn

    return _decorator


def list_registered_factors(category: str | None = None) -> list[FactorSpec]:
    """Return all registered `FactorSpec` entries (optionally filtered by category)."""
    specs = list(FACTOR_REGISTRY.values())
    if category is not None:
        return [s for s in specs if s.category == category]
    return specs


def get_factor(name: str) -> FactorSpec:
    """Retrieve a registered `FactorSpec` by name."""
    if name not in FACTOR_REGISTRY:
        raise KeyError(
            f"Factor '{name}' is not registered. Available: {sorted(FACTOR_REGISTRY.keys())}"
        )
    return FACTOR_REGISTRY[name]


def compute_factor(name: str, df: pl.DataFrame) -> pl.DataFrame:
    """Compute a single registered factor by name on `df`."""
    spec = get_factor(name)
    return spec.compute(df)


def compute_all_registered_factors(
    df: pl.DataFrame,
    names: Sequence[str] | None = None,
) -> pl.DataFrame:
    """Compute all registered factors (or a selected subset) onto `df`.

    Each factor is evaluated on a panel sorted by `["code", "date"]`. If a
    factor returns a reduced DataFrame containing only `["date", "code", <col>]`,
    its new column(s) are left-joined back on `["date", "code"]`.
    """
    target_names = list(FACTOR_REGISTRY.keys()) if names is None else list(names)
    out = df.sort(["code", "date"])
    if out.height == 0:
        return out.with_columns([pl.lit(None, dtype=pl.Float64).alias(n) for n in target_names])

    for name in target_names:
        spec = get_factor(name)
        existing_cols = set(out.columns)
        res = spec.compute(out)
        if isinstance(res, pl.Series):
            out = out.with_columns(res.cast(pl.Float64).alias(name))
            continue
        if isinstance(res, pl.Expr):
            out = out.with_columns(res.cast(pl.Float64).alias(name))
            continue

        new_cols = [c for c in res.columns if c not in existing_cols]
        if set(existing_cols).issubset(set(res.columns)) and res.height == out.height:
            out = res.sort(["code", "date"])
        else:
            attach_cols = new_cols if new_cols else ([name] if name in res.columns else [])
            if not attach_cols:
                raise ValueError(f"Factor '{name}' produced no new column(s) to attach.")
            join_df = res.select(["date", "code", *attach_cols])
            drop_existing = [c for c in attach_cols if c in out.columns]
            if drop_existing:
                out = out.drop(drop_existing)
            out = out.join(join_df, on=["date", "code"], how="left").sort(["code", "date"])

    return out


def cross_sectional_normalize(
    df: pl.DataFrame,
    factor_cols: list[str],
    winsorize_mad_k: float = 5.0,
) -> pl.DataFrame:
    """Strictly per-date MAD winsorization followed by cross-sectional z-score.

    Parameters
    ----------
    df : pl.DataFrame
        Input panel containing at least `"date"`, `"code"`, and `factor_cols`.
    factor_cols : list[str]
        Names of factor columns to normalize in-place (on the returned copy).
    winsorize_mad_k : float, default 5.0
        Clipping half-width in robust MAD sigma units (`k * 1.4826 * MAD`).
        Values strictly outside `[median - k * 1.4826 * MAD, median + k * 1.4826 * MAD]`
        are clipped within each date cross-section. If `MAD == 0` on a date,
        no clipping is applied on that date.

    Returns
    -------
    pl.DataFrame
        Panel sorted by `["date", "code"]` with each column in `factor_cols`
        replaced by its per-date winsorized z-score (`Float64`). Non-finite
        entries (`NaN`, `±inf`) are converted to `null` prior to normalization.
    """
    if winsorize_mad_k <= 0.0:
        raise ValueError(f"winsorize_mad_k must be positive, got {winsorize_mad_k}.")
    missing = [c for c in ["date", *factor_cols] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns for cross_sectional_normalize: {missing}")

    sort_keys = ["date", "code"] if "code" in df.columns else ["date"]
    work = df.sort(sort_keys)
    if work.height == 0 or not factor_cols:
        return work

    # Step 1: sanitize non-finite values to null so per-date stats never get poisoned
    clean_exprs = [
        pl.when(pl.col(c).cast(pl.Float64).is_finite())
        .then(pl.col(c).cast(pl.Float64))
        .otherwise(None)
        .alias(c)
        for c in factor_cols
    ]
    work = work.with_columns(clean_exprs)

    # Step 2: per-date MAD winsorization (strictly over("date"))
    wins_exprs: list[pl.Expr] = []
    for c in factor_cols:
        col = pl.col(c)
        med = col.median().over("date")
        mad = (col - med).abs().median().over("date")
        half_width = mad * (_MAD_SCALE * float(winsorize_mad_k))
        lower = med - half_width
        upper = med + half_width
        wins = (
            pl.when(col.is_null())
            .then(None)
            .when(mad.is_not_null() & (mad > 0.0))
            .then(col.clip(lower_bound=lower, upper_bound=upper))
            .otherwise(col)
            .alias(c)
        )
        wins_exprs.append(wins)
    work = work.with_columns(wins_exprs)

    # Step 3: per-date cross-sectional z-score (strictly over("date"))
    z_exprs: list[pl.Expr] = []
    for c in factor_cols:
        col = pl.col(c)
        mu = col.mean().over("date")
        sd = col.std(ddof=1).over("date")
        z = (
            pl.when(col.is_null())
            .then(None)
            .when(sd.is_not_null() & (sd > _STD_EPS))
            .then((col - mu) / sd)
            .otherwise(0.0)
            .cast(pl.Float64)
            .alias(c)
        )
        z_exprs.append(z)

    return work.with_columns(z_exprs)


# Populate FACTOR_REGISTRY automatically on import of `alphalob.factors.registry`.
import alphalob.factors.price_volume as _price_volume  # noqa: E402, F401

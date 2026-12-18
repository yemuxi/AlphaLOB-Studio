"""Real Binance crypto aggTrades & bookDepth loader with strict test-period lock.

Conforms strictly to `CRYPTO_TRADES_SCHEMA` and `CRYPTO_DEPTH_SCHEMA` in `alphalob.schema`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import polars as pl

from alphalob.config import load_yaml
from alphalob.schema import (
    CRYPTO_DEPTH_SCHEMA,
    CRYPTO_TRADES_SCHEMA,
    cast_polars_schema,
    validate_polars_schema,
)


def _extract_crypto_cfg(cfg: dict[str, Any] | None) -> dict[str, Any]:
    """Return the `crypto` section of `configs/data.yaml` or a user-supplied dict."""
    if cfg is None:
        return dict(load_yaml("data").get("crypto", {}))
    if "crypto" in cfg and isinstance(cfg["crypto"], dict):
        return dict(cfg["crypto"])
    return dict(cfg)


def load_aggtrades(raw_dir: Path | str, symbol: str, date_str: str) -> pl.DataFrame:
    """Load one day of Binance `aggTrades` parquet, cast/validate schema, and sort by `ts_ms`.

    Args:
        raw_dir: Root crypto raw directory (containing `aggTrades/<symbol>/<date>.parquet`).
        symbol: Trading pair symbol (e.g. `"BTCUSDT"`).
        date_str: Date string in `YYYY-MM-DD` format.

    Returns:
        Polars DataFrame strictly matching `CRYPTO_TRADES_SCHEMA`, sorted by `ts_ms`.
    """
    path = Path(raw_dir) / "aggTrades" / symbol / f"{date_str}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"aggTrades parquet not found: {path}")

    df = pl.read_parquet(path)
    df = cast_polars_schema(df, CRYPTO_TRADES_SCHEMA, select_only=True)
    validate_polars_schema(df, CRYPTO_TRADES_SCHEMA)
    return df.sort("ts_ms", maintain_order=True)


def load_bookdepth(raw_dir: Path | str, symbol: str, date_str: str) -> pl.DataFrame:
    """Load one day of Binance `bookDepth` parquet, cast/validate schema, and sort.

    Args:
        raw_dir: Root crypto raw directory (containing `bookDepth/<symbol>/<date>.parquet`).
        symbol: Trading pair symbol (e.g. `"BTCUSDT"`).
        date_str: Date string in `YYYY-MM-DD` format.

    Returns:
        Polars DataFrame strictly matching `CRYPTO_DEPTH_SCHEMA`, sorted by `["ts_ms", "percentage"]`.
    """
    path = Path(raw_dir) / "bookDepth" / symbol / f"{date_str}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"bookDepth parquet not found: {path}")

    df = pl.read_parquet(path)
    df = cast_polars_schema(df, CRYPTO_DEPTH_SCHEMA, select_only=True)
    validate_polars_schema(df, CRYPTO_DEPTH_SCHEMA)
    return df.sort(["ts_ms", "percentage"], maintain_order=True)


def clean_aggtrades(df: pl.DataFrame) -> pl.DataFrame:
    """Clean raw `aggTrades` data: remove invalid/non-positive rows and ensure monotonic `ts_ms`.

    Args:
        df: Input DataFrame with `CRYPTO_TRADES_SCHEMA` columns.

    Returns:
        Cleaned Polars DataFrame strictly matching `CRYPTO_TRADES_SCHEMA` with monotonic `ts_ms`,
        strictly positive finite `price` and `qty`, and no nulls.
    """
    df = cast_polars_schema(df, CRYPTO_TRADES_SCHEMA, select_only=True)
    cleaned = (
        df.drop_nulls(subset=list(CRYPTO_TRADES_SCHEMA.keys()))
        .filter(
            pl.col("price").is_finite()
            & (pl.col("price") > 0.0)
            & pl.col("qty").is_finite()
            & (pl.col("qty") > 0.0)
        )
        .sort("ts_ms", maintain_order=True)
    )
    validate_polars_schema(cleaned, CRYPTO_TRADES_SCHEMA)
    return cleaned


def load_crypto_split(
    raw_dir: Path | str,
    split: str = "train",
    allow_test: bool = False,
    cfg: dict[str, Any] | None = None,
    max_dates: int | None = None,
) -> dict[str, tuple[pl.DataFrame, pl.DataFrame]]:
    """Load `(aggTrades, bookDepth)` pairs for the requested split, enforcing test-period lock.

    Args:
        raw_dir: Root crypto raw data directory.
        split: `"train"` or `"test"`.
        allow_test: Must be explicitly `True` to read `split == "test"` (reserved for `final_eval.py`).
        cfg: Optional config dict (full `data.yaml` or `crypto` section). Loads `configs/data.yaml` if None.
        max_dates: Optional limit on the number of dates to load.

    Returns:
        Mapping `{date_str: (cleaned_trades_df, bookdepth_df)}` in chronological date order.

    Raises:
        PermissionError: If `split == "test"` and `allow_test` is False, or if a train split
            inadvertently contains any date configured in `test_dates`.
        ValueError: If `split` is invalid or `max_dates < 0`.
    """
    if split not in ("train", "test"):
        raise ValueError(f"Invalid split {split!r}: expected 'train' or 'test'.")
    if split == "test" and not allow_test:
        raise PermissionError(
            "Test-period lock violation: loading crypto 'test' split requires allow_test=True "
            "(reserved exclusively for scripts/final_eval.py)."
        )
    if max_dates is not None and max_dates < 0:
        raise ValueError(f"max_dates must be non-negative, got {max_dates}.")

    crypto_cfg = _extract_crypto_cfg(cfg)
    symbol = str(crypto_cfg.get("symbol", "BTCUSDT"))
    train_dates = [str(d) for d in crypto_cfg.get("train_dates", [])]
    test_dates = [str(d) for d in crypto_cfg.get("test_dates", [])]

    if split == "train":
        overlap = set(train_dates).intersection(test_dates)
        if overlap and not allow_test:
            raise PermissionError(
                f"Test-period lock violation: train_dates overlaps test_dates: {sorted(overlap)}"
            )
        dates = train_dates
    else:
        dates = test_dates

    if max_dates is not None:
        dates = dates[:max_dates]

    result: dict[str, tuple[pl.DataFrame, pl.DataFrame]] = {}
    for date_str in dates:
        trades_df = clean_aggtrades(load_aggtrades(raw_dir, symbol, date_str))
        depth_df = load_bookdepth(raw_dir, symbol, date_str)
        result[date_str] = (trades_df, depth_df)
    return result

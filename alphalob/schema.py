"""Frozen data contracts and shared constants for AlphaLOB-Studio.

FROZEN CONTRACT (Wave 0):
- Builders and Verifiers MUST NOT modify this file.
- Any change requires explicit Coordinator approval and re-verification.

Causality convention:
- `adj_factor` is a strictly causal backward-adjustment multiplier (normalized to 1.0
  at each stock's first available date) so that `adj_close_t = close_t * adj_factor_t`
  never depends on future corporate actions and guarantees zero look-ahead bias under
  perturbation tests.
- `turn` is decimal turnover fraction (e.g., 0.0125 = 1.25%), so `float_shares = volume / turn`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl

# ---------------------------------------------------------------------------
# 1. A-Share Market Data Schemas (Polars)
# ---------------------------------------------------------------------------

ASHARE_DAILY_SCHEMA: dict[str, pl.DataType] = {
    "date": pl.Date,
    "code": pl.Utf8,
    "open": pl.Float64,
    "high": pl.Float64,
    "low": pl.Float64,
    "close": pl.Float64,
    "pre_close": pl.Float64,
    "vwap": pl.Float64,
    "adj_factor": pl.Float64,
    "adj_open": pl.Float64,
    "adj_high": pl.Float64,
    "adj_low": pl.Float64,
    "adj_close": pl.Float64,
    "adj_vwap": pl.Float64,
    "volume": pl.Float64,
    "amount": pl.Float64,
    "turn": pl.Float64,
    "float_mktcap": pl.Float64,
    "pe_ttm": pl.Float64,
    "pb_mrq": pl.Float64,
    "industry": pl.Utf8,
    "is_st": pl.Boolean,
    "is_suspended": pl.Boolean,
    "is_limit_up": pl.Boolean,
    "is_limit_down": pl.Boolean,
    "is_one_word_up": pl.Boolean,
    "is_one_word_down": pl.Boolean,
    "is_anomaly": pl.Boolean,
}

ASHARE_MIN5_SCHEMA: dict[str, pl.DataType] = {
    "datetime": pl.Datetime("ms"),
    "date": pl.Date,
    "code": pl.Utf8,
    "open": pl.Float64,
    "high": pl.Float64,
    "low": pl.Float64,
    "close": pl.Float64,
    "volume": pl.Float64,
    "amount": pl.Float64,
    "is_anomaly": pl.Boolean,
}

ASHARE_UNIVERSE_SCHEMA: dict[str, pl.DataType] = {
    "date": pl.Date,
    "code": pl.Utf8,
    "in_hs300": pl.Boolean,
    "in_zz500": pl.Boolean,
    "bench_weight": pl.Float64,
}

# ---------------------------------------------------------------------------
# 2. Crypto L2 / Trades Data Schemas (Polars)
# ---------------------------------------------------------------------------

CRYPTO_TRADES_SCHEMA: dict[str, pl.DataType] = {
    "ts_ms": pl.Int64,
    "price": pl.Float64,
    "qty": pl.Float64,
    "is_buyer_maker": pl.Boolean,
}

CRYPTO_DEPTH_SCHEMA: dict[str, pl.DataType] = {
    "ts_ms": pl.Int64,
    "percentage": pl.Float64,
    "depth": pl.Float64,
    "notional": pl.Float64,
}

# ---------------------------------------------------------------------------
# 3. Unified L2 Event Stream Contract (NumPy / Numba @njit)
# ---------------------------------------------------------------------------

EVENT_SNAPSHOT_RESET: np.int8 = np.int8(0)
EVENT_LIMIT_ADD: np.int8 = np.int8(1)
EVENT_LIMIT_CANCEL: np.int8 = np.int8(2)
EVENT_TRADE_MARKET: np.int8 = np.int8(3)
EVENT_LEVEL_SET: np.int8 = np.int8(4)

SIDE_BID: np.int8 = np.int8(1)
SIDE_ASK: np.int8 = np.int8(-1)

QUEUE_MODEL_RISK_AVERSE: np.int8 = np.int8(0)
QUEUE_MODEL_PROPORTIONAL: np.int8 = np.int8(1)
QUEUE_MODEL_PROB_POWER: np.int8 = np.int8(2)

ORDER_TYPE_LIMIT: np.int8 = np.int8(0)
ORDER_TYPE_MARKET: np.int8 = np.int8(1)
ORDER_TYPE_CANCEL: np.int8 = np.int8(2)

ORDER_STATUS_NEW: np.int8 = np.int8(0)
ORDER_STATUS_ACTIVE: np.int8 = np.int8(1)
ORDER_STATUS_PARTIAL: np.int8 = np.int8(2)
ORDER_STATUS_FILLED: np.int8 = np.int8(3)
ORDER_STATUS_CANCELLED: np.int8 = np.int8(4)
ORDER_STATUS_REJECTED: np.int8 = np.int8(5)

LOB_EVENT_DTYPE = np.dtype(
    [
        ("ts_ns", np.int64),
        ("event_type", np.int8),
        ("side", np.int8),
        ("price_tick", np.int64),
        ("qty", np.float64),
    ]
)

FILL_RECORD_DTYPE = np.dtype(
    [
        ("ts_ns", np.int64),
        ("order_id", np.int64),
        ("side", np.int8),
        ("price_tick", np.int64),
        ("qty", np.float64),
        ("is_maker", np.int8),
    ]
)

# ---------------------------------------------------------------------------
# 4. Research / Modeling / Portfolio / Execution Schemas
# ---------------------------------------------------------------------------

PREDICTION_SCHEMA: dict[str, pl.DataType] = {
    "date": pl.Date,
    "code": pl.Utf8,
    "model": pl.Utf8,
    "split": pl.Utf8,  # "val" or "test"
    "pred": pl.Float64,
    "label": pl.Float64,
}

PORTFOLIO_WEIGHT_SCHEMA: dict[str, pl.DataType] = {
    "date": pl.Date,
    "code": pl.Utf8,
    "weight": pl.Float64,
    "bench_weight": pl.Float64,
}

EXECUTION_IS_SCHEMA: dict[str, pl.DataType] = {
    "episode_id": pl.Utf8,
    "date": pl.Utf8,
    "split": pl.Utf8,  # "train" or "test"
    "algo": pl.Utf8,  # "twap", "vwap", "almgren_chriss", "rl_ppo"
    "side": pl.Int8,
    "participation_rate": pl.Float64,
    "target_qty": pl.Float64,
    "filled_qty": pl.Float64,
    "fill_ratio": pl.Float64,
    "arrival_price": pl.Float64,
    "exec_vwap": pl.Float64,
    "is_bps": pl.Float64,  # positive = cost/slippage, negative = price improvement
    "latency_ms": pl.Float64,
    "queue_model": pl.Utf8,
}


# ---------------------------------------------------------------------------
# 5. Schema Validation Helpers & Metrics Provenance
# ---------------------------------------------------------------------------


def validate_polars_schema(
    df: pl.DataFrame,
    expected: dict[str, pl.DataType],
    allow_extra: bool = False,
) -> None:
    """Validate that a Polars DataFrame strictly matches expected columns and dtypes."""
    missing = [col for col in expected if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if not allow_extra:
        extra = [col for col in df.columns if col not in expected]
        if extra:
            raise ValueError(f"Unexpected extra columns: {extra}")
    for col, dtype in expected.items():
        actual = df.schema[col]
        if actual != dtype:
            raise TypeError(f"Column '{col}' dtype mismatch: expected {dtype}, got {actual}")


def cast_polars_schema(
    df: pl.DataFrame,
    expected: dict[str, pl.DataType],
    select_only: bool = True,
) -> pl.DataFrame:
    """Cast columns to expected Polars dtypes in canonical column order."""
    exprs = [pl.col(c).cast(dt) for c, dt in expected.items()]
    if select_only:
        return df.select(exprs)
    return df.with_columns(exprs)


@dataclass(frozen=True)
class MetricProvenance:
    """Required provenance metadata for every value written to reports/metrics.json."""

    value: float | int | str | bool | None
    source_file: str
    git_commit: str
    config_hash: str
    data_range: str
    n_trials: int = 1
    provisional: bool = True
    simulated: bool = False
    notes: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "value": self.value,
            "source_file": self.source_file,
            "git_commit": self.git_commit,
            "config_hash": self.config_hash,
            "data_range": self.data_range,
            "n_trials": self.n_trials,
            "provisional": self.provisional,
            "simulated": self.simulated,
            "notes": self.notes,
        }
        if self.extra:
            d["extra"] = self.extra
        return d

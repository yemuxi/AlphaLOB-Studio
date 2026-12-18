"""Implementation Shortfall (IS) and paired bootstrap evaluation metrics.

Sign Convention (consistent with ``EXECUTION_IS_SCHEMA`` in ``alphalob.schema``):
- ``side = +1`` (BUY / ``SIDE_BID``), ``side = -1`` (SELL / ``SIDE_ASK``).
- ``is_bps = side * (exec_vwap - arrival_price) / arrival_price * 10000.0``.
- Positive ``is_bps`` = slippage / execution cost; negative ``is_bps`` = price improvement.

Unfilled Remainder / Opportunity Cost Convention (anti-gaming):
- When ``unfilled_qty = max(0.0, target_qty - filled_qty) > 0`` and ``terminal_price``
  is supplied, total Implementation Shortfall combines the executed slice cost and the
  unfilled opportunity / terminal sweep cost:
      ``is_bps = (filled_qty / target_qty) * exec_is_bps
                 + (unfilled_qty / target_qty) * (max(raw_opp_bps, 0.0) + unfilled_penalty_bps)``
  where ``raw_opp_bps = side * (terminal_price - arrival_price) / arrival_price * 10000.0``.
- Clamping ``raw_opp_bps`` below at ``0.0`` guarantees that an algorithm can NEVER earn
  artificial negative IS ("price improvement") on shares it failed to execute when the
  market moved favorably, while still paying the full Perold opportunity cost when the
  market moved adversely.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import polars as pl

from alphalob.schema import SIDE_ASK, SIDE_BID

QTY_EPS: float = 1e-12

__all__ = [
    "compute_implementation_shortfall",
    "compute_paired_is_stats",
]


def compute_implementation_shortfall(
    fills: np.ndarray,
    target_qty: float,
    side: int,
    arrival_price: float,
    tick_size: float,
    terminal_price: float | None = None,
    unfilled_penalty_bps: float = 0.0,
) -> dict[str, Any]:
    """Compute Implementation Shortfall (IS) in basis points for an execution episode.

    Args:
        fills: 1D structured NumPy array of dtype ``FILL_RECORD_DTYPE`` (may be empty).
        target_qty: Target parent-order quantity (> 0).
        side: Parent-order side: ``+1`` (BUY / ``SIDE_BID``) or ``-1`` (SELL / ``SIDE_ASK``).
        arrival_price: Mid-price at episode start in price units (> 0).
        tick_size: Tick size used to convert ``fills["price_tick"]`` to price units (> 0).
        terminal_price: Optional terminal reference price (in price units) used to charge
            opportunity / terminal sweep cost on any unfilled remainder so algorithms
            cannot game IS by leaving orders unfilled.
        unfilled_penalty_bps: Optional additional non-negative penalty (in bps) applied
            to the unfilled fraction when ``terminal_price`` is provided.

    Returns:
        Dictionary containing ``filled_qty``, ``fill_ratio``, ``unfilled_qty``,
        ``exec_vwap``, ``exec_is_bps``, ``opportunity_cost_bps``, ``is_bps``,
        ``arrival_price``, ``terminal_price``, ``target_qty``, ``side``,
        ``maker_qty``, ``taker_qty``, ``maker_ratio``, and ``n_fills``.
    """
    side_int = int(side)
    if side_int not in (int(SIDE_BID), int(SIDE_ASK)):
        raise ValueError(f"side must be +1 (BUY) or -1 (SELL), got {side}")

    tgt = float(target_qty)
    if not math.isfinite(tgt) or tgt <= 0.0:
        raise ValueError(f"target_qty must be positive finite, got {target_qty}")

    arr_px = float(arrival_price)
    if not math.isfinite(arr_px) or arr_px <= 0.0:
        raise ValueError(f"arrival_price must be positive finite, got {arrival_price}")

    tsize = float(tick_size)
    if not math.isfinite(tsize) or tsize <= 0.0:
        raise ValueError(f"tick_size must be positive finite, got {tick_size}")

    pen_bps = float(unfilled_penalty_bps)
    if not math.isfinite(pen_bps) or pen_bps < 0.0:
        raise ValueError(
            f"unfilled_penalty_bps must be non-negative finite, got {unfilled_penalty_bps}"
        )

    term_px: float | None = None
    if terminal_price is not None:
        term_px = float(terminal_price)
        if not math.isfinite(term_px) or term_px <= 0.0:
            raise ValueError(f"terminal_price must be positive finite, got {terminal_price}")

    n_fills = int(len(fills))
    if n_fills > 0:
        qtys = np.asarray(fills["qty"], dtype=np.float64)
        prices = np.asarray(fills["price_tick"], dtype=np.float64) * tsize
        valid = np.isfinite(qtys) & (qtys > 0.0) & np.isfinite(prices) & (prices > 0.0)
        qtys = qtys[valid]
        prices = prices[valid]
        if "is_maker" in fills.dtype.names:
            makers = np.asarray(fills["is_maker"], dtype=np.int8)[valid] == 1
        else:
            makers = np.zeros(len(qtys), dtype=np.bool_)
        filled_qty = float(np.sum(qtys))
        maker_qty = float(np.sum(qtys[makers])) if len(qtys) > 0 else 0.0
        taker_qty = float(filled_qty - maker_qty)
        n_fills = int(len(qtys))
    else:
        qtys = np.empty(0, dtype=np.float64)
        prices = np.empty(0, dtype=np.float64)
        filled_qty = 0.0
        maker_qty = 0.0
        taker_qty = 0.0

    fill_ratio = float(filled_qty / tgt)
    unfilled_qty = float(max(0.0, tgt - filled_qty))
    maker_ratio = float(maker_qty / filled_qty) if filled_qty > QTY_EPS else 0.0

    if filled_qty > QTY_EPS:
        exec_vwap = float(np.dot(prices, qtys) / filled_qty)
        exec_is_bps = float(side_int * (exec_vwap - arr_px) / arr_px * 10000.0)
    else:
        exec_vwap = float("nan")
        exec_is_bps = float("nan")

    if unfilled_qty > QTY_EPS and term_px is not None:
        filled_frac = float(filled_qty / tgt)
        unfilled_frac = float(unfilled_qty / tgt)
        raw_opp_bps = float(side_int * (term_px - arr_px) / arr_px * 10000.0)
        # Charge full adverse move; disallow negative opportunity cost on unfilled shares.
        effective_opp_bps = max(raw_opp_bps, 0.0) + pen_bps
        opportunity_cost_bps = float(unfilled_frac * effective_opp_bps)
        exec_contrib = filled_frac * exec_is_bps if filled_qty > QTY_EPS else 0.0
        is_bps = float(exec_contrib + opportunity_cost_bps)
    else:
        opportunity_cost_bps = 0.0 if filled_qty > QTY_EPS else float("nan")
        is_bps = exec_is_bps

    return {
        "filled_qty": filled_qty,
        "fill_ratio": fill_ratio,
        "unfilled_qty": unfilled_qty,
        "exec_vwap": exec_vwap,
        "exec_is_bps": exec_is_bps,
        "opportunity_cost_bps": opportunity_cost_bps,
        "is_bps": is_bps,
        "arrival_price": arr_px,
        "terminal_price": term_px,
        "target_qty": tgt,
        "side": side_int,
        "maker_qty": maker_qty,
        "taker_qty": taker_qty,
        "maker_ratio": maker_ratio,
        "n_fills": n_fills,
    }


def compute_paired_is_stats(
    df: pl.DataFrame,
    candidate_algo: str,
    baseline_algo: str,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute paired episode-level IS reduction and 95% bootstrap confidence interval.

    Pairs episodes by ``episode_id`` (and by ``latency_ms`` / ``queue_model`` if
    multiple execution configs are present in ``df``), computing:
        ``diff = baseline_is_bps - candidate_is_bps``
    so positive ``mean_reduction_bps`` means ``candidate_algo`` reduced slippage
    relative to ``baseline_algo``.

    Args:
        df: Polars DataFrame containing at least ``episode_id``, ``algo``, and ``is_bps``
            (and optionally ``fill_ratio``, ``latency_ms``, ``queue_model``).
        candidate_algo: Name of the candidate algorithm (e.g. ``"rl_ppo"``).
        baseline_algo: Name of the baseline algorithm (e.g. ``"twap"``).
        n_boot: Number of bootstrap resamples (must be >= 1).
        seed: Deterministic RNG seed for bootstrap resampling.

    Returns:
        Dictionary with ``candidate_algo``, ``baseline_algo``, ``mean_reduction_bps``,
        ``std_bps``, ``ci95_low``, ``ci95_high``, ``n_episodes``,
        ``mean_candidate_is_bps``, ``mean_baseline_is_bps``,
        ``mean_candidate_fill_ratio``, and ``mean_baseline_fill_ratio``.
    """
    if int(n_boot) < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")
    required_cols = {"episode_id", "algo", "is_bps"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in df: {sorted(missing)}")

    has_fill_ratio = "fill_ratio" in df.columns

    cand_raw = df.filter(pl.col("algo") == candidate_algo)
    base_raw = df.filter(pl.col("algo") == baseline_algo)

    join_keys = ["episode_id"]
    if cand_raw.height > 0 and cand_raw["episode_id"].n_unique() < cand_raw.height:
        for extra_k in ("latency_ms", "queue_model"):
            if extra_k in df.columns:
                join_keys.append(extra_k)

    cand_cols = join_keys + [pl.col("is_bps").cast(pl.Float64).alias("cand_is_bps")]
    base_cols = join_keys + [pl.col("is_bps").cast(pl.Float64).alias("base_is_bps")]
    if has_fill_ratio:
        cand_cols.append(pl.col("fill_ratio").cast(pl.Float64).alias("cand_fill_ratio"))
        base_cols.append(pl.col("fill_ratio").cast(pl.Float64).alias("base_fill_ratio"))

    cand_sub = cand_raw.select(cand_cols)
    base_sub = base_raw.select(base_cols)

    paired = (
        cand_sub.join(base_sub, on=join_keys, how="inner")
        .filter(
            pl.col("cand_is_bps").is_not_null()
            & pl.col("cand_is_bps").is_finite()
            & pl.col("base_is_bps").is_not_null()
            & pl.col("base_is_bps").is_finite()
        )
        .sort(join_keys)
    )

    n_ep = int(paired.height)
    if n_ep == 0:
        return {
            "candidate_algo": str(candidate_algo),
            "baseline_algo": str(baseline_algo),
            "mean_reduction_bps": float("nan"),
            "std_bps": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
            "n_episodes": 0,
            "mean_candidate_is_bps": float("nan"),
            "mean_baseline_is_bps": float("nan"),
            "mean_candidate_fill_ratio": float("nan"),
            "mean_baseline_fill_ratio": float("nan"),
        }

    cand_is = paired["cand_is_bps"].to_numpy().astype(np.float64)
    base_is = paired["base_is_bps"].to_numpy().astype(np.float64)
    diff = base_is - cand_is  # positive => candidate reduces slippage

    mean_red = float(np.mean(diff))
    std_bps = float(np.std(diff, ddof=1)) if n_ep > 1 else 0.0

    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n_ep, size=(int(n_boot), n_ep))
    boot_means = np.mean(diff[idx], axis=1)
    ci95_low = float(np.percentile(boot_means, 2.5))
    ci95_high = float(np.percentile(boot_means, 97.5))

    if has_fill_ratio:
        cand_fr = float(paired["cand_fill_ratio"].mean())
        base_fr = float(paired["base_fill_ratio"].mean())
    else:
        cand_fr = float("nan")
        base_fr = float("nan")

    return {
        "candidate_algo": str(candidate_algo),
        "baseline_algo": str(baseline_algo),
        "mean_reduction_bps": mean_red,
        "std_bps": std_bps,
        "ci95_low": ci95_low,
        "ci95_high": ci95_high,
        "n_episodes": n_ep,
        "mean_candidate_is_bps": float(np.mean(cand_is)),
        "mean_baseline_is_bps": float(np.mean(base_is)),
        "mean_candidate_fill_ratio": cand_fr,
        "mean_baseline_fill_ratio": base_fr,
    }

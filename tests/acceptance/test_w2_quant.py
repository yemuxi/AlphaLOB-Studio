"""Independent adversarial Wave 2 acceptance tests (Tasks W2-M3a & W2-M4).

Covers:
1. Zero look-ahead perturbation across ALL registered daily factors, 5-min intraday
   features, cross-sectional normalization, ALL 42 PyTorch tensor ops (CPU + CUDA),
   and ALL L2 microstructure features.
2. Independent pure-NumPy hand-calculation accuracy (< 1e-6) for daily factors,
   GPU tensor ops, OFI, micro-price, and forward excess return labels.
3. Exhaustive purged walk-forward zero-overlap & embargo proofs, adversarial 1e9
   outlier scaler-invariance checks, GRU causal inference checks (CPU + CUDA),
   test-period lock guards, and multi-fold ablation validation integrity.
"""

from __future__ import annotations

import datetime as dt
import math

import numpy as np
import polars as pl
import pytest
import torch
from polars.testing import assert_frame_equal

from alphalob.factors.microstructure import (
    compute_depth_skew,
    compute_micro_price,
    compute_multilevel_ofi,
    compute_ofi,
    compute_vpin,
    extract_lob_microstructure_features,
)
from alphalob.factors.ops import (
    OP_REGISTRY,
    op_cs_rank,
    op_delta,
    op_ts_corr,
    op_ts_mean,
)
from alphalob.factors.price_volume import (
    compute_forward_excess_label,
    compute_min5_intraday_features,
)
from alphalob.factors.registry import (
    FACTOR_REGISTRY,
    compute_factor,
    cross_sectional_normalize,
)
from alphalob.models.ensemble import ABLATION_MODEL_ORDER, run_ablation_study
from alphalob.models.gru import GRUAlphaModel
from alphalob.models.ridge import RidgeAlphaModel
from alphalob.models.splits import fixed_date_split, purged_walk_forward
from alphalob.schema import (
    CRYPTO_TRADES_SCHEMA,
    EVENT_LEVEL_SET,
    EVENT_LIMIT_ADD,
    EVENT_LIMIT_CANCEL,
    EVENT_SNAPSHOT_RESET,
    EVENT_TRADE_MARKET,
    LOB_EVENT_DTYPE,
    PREDICTION_SCHEMA,
    SIDE_ASK,
    SIDE_BID,
    cast_polars_schema,
    validate_polars_schema,
)


def _trading_dates(n: int, start: dt.date = dt.date(2021, 1, 4)) -> list[dt.date]:
    out: list[dt.date] = []
    cur = start
    while len(out) < n:
        if cur.weekday() < 5:
            out.append(cur)
        cur += dt.timedelta(days=1)
    return out


# ---------------------------------------------------------------------------
# 1. Zero Look-Ahead Perturbation Across ALL Features & Ops
# ---------------------------------------------------------------------------


class TestWave2ZeroLookaheadPerturbation:
    def test_registered_daily_factors_catalog_and_shuffled_perturbation(
        self, sample_ashare_daily: pl.DataFrame
    ) -> None:
        assert len(FACTOR_REGISTRY) >= 16
        # Supervised labels MUST NEVER enter FACTOR_REGISTRY
        forbidden = {"label", "fwd_ret", "forward_excess_label", "compute_forward_excess_label"}
        assert forbidden.isdisjoint(set(FACTOR_REGISTRY.keys()))

        for name, spec in FACTOR_REGISTRY.items():
            assert isinstance(spec.lookback, int) and spec.lookback >= 0, (
                f"Factor {name} has invalid lookback={spec.lookback!r}"
            )

        dates = sorted(sample_ashare_daily["date"].unique().to_list())
        # Cutoff right before corporate-action split at index 80 in sample_ashare_daily
        cutoff = dates[79]
        rng = np.random.default_rng(202601)

        # Shuffle input rows to verify sorting determinism + strict causality
        perm = rng.permutation(sample_ashare_daily.height)
        shuffled = sample_ashare_daily[perm]

        past = shuffled.filter(pl.col("date") <= cutoff)
        future = shuffled.filter(pl.col("date") > cutoff)
        n_fut = future.height
        assert n_fut > 0

        rand_c = rng.uniform(5.0, 200.0, size=n_fut)
        rand_af = rng.uniform(0.5, 10.0, size=n_fut)
        future_mut = future.with_columns(
            pl.Series("adj_close", rand_c * rand_af),
            pl.Series("adj_high", rand_c * 1.05 * rand_af),
            pl.Series("adj_low", rand_c * 0.95 * rand_af),
            pl.Series("adj_vwap", rand_c * 1.01 * rand_af),
            pl.Series("volume", rng.uniform(1e4, 1e9, size=n_fut)),
            pl.Series("amount", rng.uniform(1e5, 1e10, size=n_fut)),
            pl.Series("turn", rng.uniform(0.001, 0.25, size=n_fut)),
            pl.Series("float_mktcap", rng.uniform(1e8, 1e12, size=n_fut)),
            pl.Series("pb_mrq", rng.uniform(0.2, 20.0, size=n_fut)),
        )
        mut_df = pl.concat([past, future_mut], how="vertical")

        for name in FACTOR_REGISTRY:
            base_out = (
                compute_factor(name, shuffled)
                .filter(pl.col("date") <= cutoff)
                .select(["date", "code", name])
                .sort(["date", "code"])
            )
            mut_out = (
                compute_factor(name, mut_df)
                .filter(pl.col("date") <= cutoff)
                .select(["date", "code", name])
                .sort(["date", "code"])
            )
            trunc_out = (
                compute_factor(name, past)
                .select(["date", "code", name])
                .sort(["date", "code"])
            )
            assert_frame_equal(base_out, mut_out, check_exact=True, check_dtypes=True)
            assert_frame_equal(base_out, trunc_out, check_exact=True, check_dtypes=True)

    def test_min5_intraday_features_zero_lookahead_future_and_past(
        self, sample_ashare_min5: pl.DataFrame
    ) -> None:
        dates = sorted(sample_ashare_min5["date"].unique().to_list())
        cutoff = dates[len(dates) // 2]
        rng = np.random.default_rng(202602)

        base = compute_min5_intraday_features(sample_ashare_min5)
        base_le = base.filter(pl.col("date") <= cutoff).sort(["date", "code"])
        assert base_le.height > 0

        # Mutate ALL non-key columns strictly after cutoff date
        past = sample_ashare_min5.filter(pl.col("date") <= cutoff)
        future = sample_ashare_min5.filter(pl.col("date") > cutoff)
        n_fut = future.height
        assert n_fut > 0
        rand_o = rng.uniform(5.0, 300.0, size=n_fut)
        rand_c = rand_o * rng.uniform(0.95, 1.05, size=n_fut)
        future_mut = future.with_columns(
            pl.Series("open", rand_o),
            pl.Series("high", np.maximum(rand_o, rand_c) * 1.02),
            pl.Series("low", np.minimum(rand_o, rand_c) * 0.98),
            pl.Series("close", rand_c),
            pl.Series("volume", rng.uniform(1.0, 1e8, size=n_fut)),
            pl.Series("amount", rng.uniform(1.0, 1e10, size=n_fut)),
            pl.Series("is_anomaly", rng.integers(0, 2, size=n_fut).astype(bool)),
        )
        mut_df = pl.concat([past, future_mut], how="vertical")

        mut_out = compute_min5_intraday_features(mut_df).filter(pl.col("date") <= cutoff).sort(
            ["date", "code"]
        )
        trunc_out = compute_min5_intraday_features(past).sort(["date", "code"])
        assert_frame_equal(base_le, mut_out, check_exact=True, check_dtypes=True)
        assert_frame_equal(base_le, trunc_out, check_exact=True, check_dtypes=True)

        # Strict within-day isolation: mutating BOTH past (< cutoff) and future (> cutoff)
        # MUST NOT change cutoff date itself!
        other_mut = sample_ashare_min5.with_columns(
            pl.when(pl.col("date") != cutoff).then(pl.col("close") * 7.77).otherwise(pl.col("close")).alias("close"),
            pl.when(pl.col("date") != cutoff).then(pl.col("volume") * 999.0).otherwise(pl.col("volume")).alias("volume"),
        )
        base_day = base.filter(pl.col("date") == cutoff).sort(["date", "code"])
        other_day = compute_min5_intraday_features(other_mut).filter(pl.col("date") == cutoff).sort(
            ["date", "code"]
        )
        assert_frame_equal(base_day, other_day, check_exact=True, check_dtypes=True)

    def test_cross_sectional_normalize_strict_per_date_isolation(self) -> None:
        rng = np.random.default_rng(202603)
        dates = _trading_dates(12)
        codes = [f"sh.6000{i:02d}" for i in range(15)]
        rows = []
        for d_idx, d in enumerate(dates):
            for c_idx, c in enumerate(codes):
                val1 = float(rng.normal(0.0, 5.0))
                val2 = float(rng.uniform(-10.0, 10.0))
                # Inject NaN, +inf, -inf, and extreme outlier on target day
                if d_idx == 6 and c_idx == 0:
                    val1 = float("nan")
                elif d_idx == 6 and c_idx == 1:
                    val1 = float("inf")
                elif d_idx == 6 and c_idx == 2:
                    val1 = 5000.0
                rows.append({"date": d, "code": c, "f1": val1, "f2": val2})

        df = pl.DataFrame(rows).with_columns(pl.col("date").cast(pl.Date))
        target_date = dates[6]

        base = cross_sectional_normalize(df, ["f1", "f2"], winsorize_mad_k=5.0)
        base_t = base.filter(pl.col("date") == target_date).sort(["date", "code"])

        # Mutate ALL other dates != target_date (both earlier < t and later > t) with extreme values
        mut_other = df.with_columns(
            pl.when(pl.col("date") != target_date)
            .then(pl.lit(1e9))
            .otherwise(pl.col("f1"))
            .alias("f1"),
            pl.when(pl.col("date") != target_date)
            .then(pl.lit(-1e9))
            .otherwise(pl.col("f2"))
            .alias("f2"),
        )
        mut_t = (
            cross_sectional_normalize(mut_other, ["f1", "f2"], winsorize_mad_k=5.0)
            .filter(pl.col("date") == target_date)
            .sort(["date", "code"])
        )
        single_day_t = cross_sectional_normalize(
            df.filter(pl.col("date") == target_date), ["f1", "f2"], winsorize_mad_k=5.0
        ).sort(["date", "code"])

        assert_frame_equal(base_t, mut_t, check_exact=True, check_dtypes=True)
        assert_frame_equal(base_t, single_day_t, check_exact=True, check_dtypes=True)

    @pytest.mark.parametrize(
        "device",
        ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"],
    )
    def test_all_42_pytorch_ops_bit_for_bit_zero_lookahead(self, device: str) -> None:
        assert len(OP_REGISTRY) == 42
        rng = np.random.default_rng(202604)
        T, N = 90, 18
        cutoff = 68

        x_np = rng.normal(0.0, 3.0, size=(T, N)).astype(np.float32)
        y_np = rng.normal(0.0, 3.0, size=(T, N)).astype(np.float32)
        # Inject NaNs, exact zeros, and ties
        x_np[rng.random((T, N)) < 0.07] = np.nan
        y_np[rng.random((T, N)) < 0.07] = np.nan
        x_np[:, 0] = np.round(x_np[:, 0], 0)
        y_np[10, 1] = 0.0

        x_base = torch.tensor(x_np, dtype=torch.float32, device=device)
        y_base = torch.tensor(y_np, dtype=torch.float32, device=device)

        x_pert = x_base.clone()
        y_pert = y_base.clone()
        fut_x = rng.uniform(-1e5, 1e5, size=(T - cutoff - 1, N)).astype(np.float32)
        fut_y = rng.uniform(-1e5, 1e5, size=(T - cutoff - 1, N)).astype(np.float32)
        fut_x[0, 0] = np.nan
        fut_y[0, 1] = np.nan
        x_pert[cutoff + 1 :] = torch.tensor(fut_x, dtype=torch.float32, device=device)
        y_pert[cutoff + 1 :] = torch.tensor(fut_y, dtype=torch.float32, device=device)

        for name, spec in OP_REGISTRY.items():
            if spec.arity == 1:
                o_base = spec.fn(x_base)
                o_pert = spec.fn(x_pert)
                o_trunc = spec.fn(x_base[: cutoff + 1])
            elif spec.arity == 2:
                o_base = spec.fn(x_base, y_base)
                o_pert = spec.fn(x_pert, y_pert)
                o_trunc = spec.fn(x_base[: cutoff + 1], y_base[: cutoff + 1])
            else:
                pytest.fail(f"Unexpected arity {spec.arity} for op {name}")

            assert o_base.device.type == device, f"Op {name} moved off {device}"
            assert o_base.shape == (T, N), f"Op {name} wrong shape {o_base.shape}"

            # Bit-for-bit check on NaN mask AND raw float bits for rows <= cutoff
            s_base = o_base[: cutoff + 1]
            s_pert = o_pert[: cutoff + 1]
            assert torch.equal(torch.isnan(s_base), torch.isnan(s_pert)), (
                f"[{device}] NaN mask mismatch under future perturbation in op '{name}'"
            )
            assert torch.equal(
                torch.nan_to_num(s_base, nan=0.0),
                torch.nan_to_num(s_pert, nan=0.0),
            ), f"[{device}] Bit-for-bit perturbation failure in op '{name}'"

            assert torch.equal(torch.isnan(s_base), torch.isnan(o_trunc)), (
                f"[{device}] NaN mask mismatch under truncation in op '{name}'"
            )
            assert torch.equal(
                torch.nan_to_num(s_base, nan=0.0),
                torch.nan_to_num(o_trunc, nan=0.0),
            ), f"[{device}] Bit-for-bit truncation failure in op '{name}'"

    def test_all_microstructure_features_zero_lookahead(self) -> None:
        rng = np.random.default_rng(202605)
        T, L = 60, 10
        cutoff = 35

        bp = 1000.0 + np.cumsum(rng.choice([-0.1, 0.0, 0.1], size=T))[:, None] - np.arange(L) * 0.1
        ap = bp[:, :1] + 0.2 + np.arange(L) * 0.1
        bq = rng.uniform(1.0, 50.0, size=(T, L))
        aq = rng.uniform(1.0, 50.0, size=(T, L))

        bp_m, ap_m, bq_m, aq_m = bp.copy(), ap.copy(), bq.copy(), aq.copy()
        bp_m[cutoff + 1 :] = rng.uniform(10.0, 9999.0, size=(T - cutoff - 1, L))
        ap_m[cutoff + 1 :] = bp_m[cutoff + 1 :] + 1.0
        bq_m[cutoff + 1 :] = rng.uniform(1e3, 1e6, size=(T - cutoff - 1, L))
        aq_m[cutoff + 1 :] = rng.uniform(1e3, 1e6, size=(T - cutoff - 1, L))

        # 1. compute_ofi
        ofi_base = compute_ofi(bp[:, 0], bq[:, 0], ap[:, 0], aq[:, 0])
        ofi_mut = compute_ofi(bp_m[:, 0], bq_m[:, 0], ap_m[:, 0], aq_m[:, 0])
        ofi_trunc = compute_ofi(
            bp[: cutoff + 1, 0], bq[: cutoff + 1, 0], ap[: cutoff + 1, 0], aq[: cutoff + 1, 0]
        )
        assert np.array_equal(ofi_base[: cutoff + 1], ofi_mut[: cutoff + 1])
        assert np.array_equal(ofi_base[: cutoff + 1], ofi_trunc)

        # 2. compute_multilevel_ofi
        mofi_base = compute_multilevel_ofi(bp, bq, ap, aq, levels=5)
        mofi_mut = compute_multilevel_ofi(bp_m, bq_m, ap_m, aq_m, levels=5)
        mofi_trunc = compute_multilevel_ofi(
            bp[: cutoff + 1], bq[: cutoff + 1], ap[: cutoff + 1], aq[: cutoff + 1], levels=5
        )
        assert np.array_equal(mofi_base[: cutoff + 1], mofi_mut[: cutoff + 1])
        assert np.array_equal(mofi_base[: cutoff + 1], mofi_trunc)

        # 3. compute_depth_skew
        ds_base = compute_depth_skew(bq, aq, levels=10)
        ds_mut = compute_depth_skew(bq_m, aq_m, levels=10)
        assert np.array_equal(ds_base[: cutoff + 1], ds_mut[: cutoff + 1])

        # 4. compute_micro_price
        mp_base = compute_micro_price(bp[:, 0], bq[:, 0], ap[:, 0], aq[:, 0])
        mp_mut = compute_micro_price(bp_m[:, 0], bq_m[:, 0], ap_m[:, 0], aq_m[:, 0])
        assert np.array_equal(mp_base[: cutoff + 1], mp_mut[: cutoff + 1])

        # 5. compute_vpin (with realistic trades, mutation AND truncation)
        n_tr = 400
        ts_ms = np.arange(10_000, 10_000 + n_tr * 50, 50, dtype=np.int64)
        trades = cast_polars_schema(
            pl.DataFrame(
                {
                    "ts_ms": ts_ms,
                    "price": 50000.0 + np.cumsum(rng.normal(0.0, 2.0, size=n_tr)),
                    "qty": rng.uniform(0.5, 12.0, size=n_tr),
                    "is_buyer_maker": rng.integers(0, 2, size=n_tr).astype(bool),
                }
            ),
            CRYPTO_TRADES_SCHEMA,
        )
        cutoff_ms = int(ts_ms[220])
        vpin_base = compute_vpin(trades, bucket_volume=30.0, window=5).filter(
            pl.col("ts_ms") <= cutoff_ms
        )
        trades_mut = trades.with_columns(
            pl.when(pl.col("ts_ms") > cutoff_ms)
            .then(pl.col("qty") * 15.0 + 7.0)
            .otherwise(pl.col("qty"))
            .alias("qty"),
            pl.when(pl.col("ts_ms") > cutoff_ms)
            .then(~pl.col("is_buyer_maker"))
            .otherwise(pl.col("is_buyer_maker"))
            .alias("is_buyer_maker"),
        )
        vpin_mut = compute_vpin(trades_mut, bucket_volume=30.0, window=5).filter(
            pl.col("ts_ms") <= cutoff_ms
        )
        vpin_trunc = compute_vpin(
            trades.filter(pl.col("ts_ms") <= cutoff_ms), bucket_volume=30.0, window=5
        )
        assert vpin_base.height > 10
        assert_frame_equal(vpin_base, vpin_mut, check_exact=True, check_dtypes=True)
        assert_frame_equal(vpin_base, vpin_trunc, check_exact=True, check_dtypes=True)

        # 6. extract_lob_microstructure_features (all 5 event types + future mutation & truncation)
        events = np.zeros(24, dtype=LOB_EVENT_DTYPE)
        t0 = 10_000_000_000
        events[0] = (t0, EVENT_SNAPSHOT_RESET, SIDE_BID, 5000, 12.0)
        events[1] = (t0, EVENT_LIMIT_ADD, SIDE_BID, 4999, 20.0)
        events[2] = (t0, EVENT_LIMIT_ADD, SIDE_BID, 4998, 25.0)
        events[3] = (t0, EVENT_LIMIT_ADD, SIDE_ASK, 5001, 10.0)
        events[4] = (t0, EVENT_LIMIT_ADD, SIDE_ASK, 5002, 18.0)
        events[5] = (t0, EVENT_LIMIT_ADD, SIDE_ASK, 5003, 30.0)
        events[6] = (t0 + 50_000_000, EVENT_LIMIT_ADD, SIDE_BID, 5000, 8.0)
        events[7] = (t0 + 100_000_000, EVENT_TRADE_MARKET, SIDE_ASK, 5000, 15.0)
        events[8] = (t0 + 150_000_000, EVENT_LEVEL_SET, SIDE_ASK, 5001, 14.0)
        events[9] = (t0 + 200_000_000, EVENT_LIMIT_CANCEL, SIDE_BID, 4999, 6.0)
        events[10] = (t0 + 250_000_000, EVENT_TRADE_MARKET, SIDE_BID, 5001, 20.0)  # sweeps ask 5001->5002
        events[11] = (t0 + 300_000_000, EVENT_LIMIT_ADD, SIDE_ASK, 5001, 9.0)
        # Future events strictly after cutoff = t0 + 300ms
        cutoff_ns = t0 + 300_000_000
        for idx in range(12, 24):
            events[idx] = (
                t0 + (idx - 5) * 50_000_000,
                EVENT_LIMIT_ADD if idx % 2 == 0 else EVENT_TRADE_MARKET,
                SIDE_BID if idx % 3 == 0 else SIDE_ASK,
                5000 + (idx % 5) - 2,
                float(idx * 2.5),
            )

        lob_base = extract_lob_microstructure_features(
            events, tick_size=0.1, sample_interval_ms=100, n_levels=5
        )
        events_mut = events.copy()
        fut_mask = events_mut["ts_ns"] > cutoff_ns
        events_mut["event_type"][fut_mask] = EVENT_SNAPSHOT_RESET
        events_mut["price_tick"][fut_mask] = 5200
        events_mut["qty"][fut_mask] = 9999.0
        lob_mut = extract_lob_microstructure_features(
            events_mut, tick_size=0.1, sample_interval_ms=100, n_levels=5
        )
        lob_trunc = extract_lob_microstructure_features(
            events[events["ts_ns"] <= cutoff_ns], tick_size=0.1, sample_interval_ms=100, n_levels=5
        )
        assert_frame_equal(
            lob_base.filter(pl.col("ts_ns") <= cutoff_ns),
            lob_mut.filter(pl.col("ts_ns") <= cutoff_ns),
            check_exact=True,
            check_dtypes=True,
        )
        assert_frame_equal(
            lob_base.filter(pl.col("ts_ns") <= cutoff_ns),
            lob_trunc,
            check_exact=True,
            check_dtypes=True,
        )


# ---------------------------------------------------------------------------
# 2. Independent Pure-NumPy Hand-Calculation Accuracy (< 1e-6)
# ---------------------------------------------------------------------------


class TestWave2HandCalculations:
    def test_daily_factors_pure_numpy_hand_calculation(self) -> None:
        rng = np.random.default_rng(777)
        n_days = 40
        dates = _trading_dates(n_days)
        codes = ["sh.600001", "sz.000002", "sz.300003"]

        rows = []
        raw_by_code: dict[str, dict[str, np.ndarray]] = {}
        for s_idx, code in enumerate(codes):
            rets = rng.normal(0.001, 0.025, size=n_days)
            adj_close = 15.0 * (s_idx + 1) * np.cumprod(1.0 + rets)
            adj_vwap = adj_close * rng.uniform(0.985, 1.015, size=n_days)
            adj_high = np.maximum(adj_close, adj_vwap) * rng.uniform(1.005, 1.03, size=n_days)
            adj_low = np.minimum(adj_close, adj_vwap) * rng.uniform(0.97, 0.995, size=n_days)
            amount = rng.uniform(1e6, 5e8, size=n_days)
            # Inject a zero-amount suspended day to test max(amount, 1e-6) floor in amihud_20d
            if s_idx == 1:
                amount[15] = 0.0
            raw_by_code[code] = {
                "adj_close": adj_close,
                "adj_vwap": adj_vwap,
                "adj_high": adj_high,
                "adj_low": adj_low,
                "amount": amount,
            }
            for t in range(n_days):
                rows.append(
                    {
                        "date": dates[t],
                        "code": code,
                        "adj_close": float(adj_close[t]),
                        "adj_vwap": float(adj_vwap[t]),
                        "adj_high": float(adj_high[t]),
                        "adj_low": float(adj_low[t]),
                        "amount": float(amount[t]),
                    }
                )

        df = pl.DataFrame(rows).with_columns(pl.col("date").cast(pl.Date))

        out_ret5 = compute_factor("ret_5d", df).sort(["code", "date"])
        out_ami20 = compute_factor("amihud_20d", df).sort(["code", "date"])
        out_vb5 = compute_factor("vwap_close_bias_5d", df).sort(["code", "date"])

        for code in codes:
            ac = raw_by_code[code]["adj_close"]
            av = raw_by_code[code]["adj_vwap"]
            amt = raw_by_code[code]["amount"]

            # Pure-NumPy reference: ret_5d
            exp_ret5 = np.full(n_days, np.nan, dtype=np.float64)
            for t in range(5, n_days):
                exp_ret5[t] = ac[t] / ac[t - 5] - 1.0

            # Pure-NumPy reference: amihud_20d
            daily_ret = np.full(n_days, np.nan, dtype=np.float64)
            daily_ret[1:] = ac[1:] / ac[:-1] - 1.0
            daily_illiq = np.abs(daily_ret) / np.maximum(amt, 1e-6)
            exp_ami20 = np.full(n_days, np.nan, dtype=np.float64)
            for t in range(20, n_days):
                exp_ami20[t] = float(np.mean(daily_illiq[t - 19 : t + 1]))

            # Pure-NumPy reference: vwap_close_bias_5d
            daily_bias = (av - ac) / ac
            exp_vb5 = np.full(n_days, np.nan, dtype=np.float64)
            for t in range(4, n_days):
                exp_vb5[t] = float(np.mean(daily_bias[t - 4 : t + 1]))

            got_ret5 = (
                out_ret5.filter(pl.col("code") == code)["ret_5d"]
                .fill_null(float("nan"))
                .to_numpy()
            )
            got_ami20 = (
                out_ami20.filter(pl.col("code") == code)["amihud_20d"]
                .fill_null(float("nan"))
                .to_numpy()
            )
            got_vb5 = (
                out_vb5.filter(pl.col("code") == code)["vwap_close_bias_5d"]
                .fill_null(float("nan"))
                .to_numpy()
            )

            np.testing.assert_allclose(got_ret5, exp_ret5, rtol=1e-10, atol=1e-10, equal_nan=True)
            np.testing.assert_allclose(got_ami20, exp_ami20, rtol=1e-10, atol=1e-10, equal_nan=True)
            np.testing.assert_allclose(got_vb5, exp_vb5, rtol=1e-10, atol=1e-10, equal_nan=True)

    @pytest.mark.parametrize(
        "device",
        ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"],
    )
    def test_gpu_tensor_ops_pure_numpy_hand_calculation(self, device: str) -> None:
        rng = np.random.default_rng(888)
        T, N = 30, 10
        x_np = rng.normal(2.0, 5.0, size=(T, N))
        y_np = 0.6 * x_np + rng.normal(0.0, 2.0, size=(T, N))
        # Inject ties & NaNs
        x_np[4, 2] = x_np[4, 3] = x_np[4, 5] = 7.5
        x_np[12, 0] = np.nan
        y_np[14, 0] = np.nan
        x_np[18, 4] = np.nan
        y_np[18, 4] = np.nan
        # Constant window for corr NaN check
        x_np[20:26, 9] = 3.0

        x_t = torch.tensor(x_np, dtype=torch.float64, device=device)
        y_t = torch.tensor(y_np, dtype=torch.float64, device=device)

        # 1. op_delta(x, d=5)
        d_del = 5
        exp_delta = np.full((T, N), np.nan, dtype=np.float64)
        exp_delta[d_del:] = x_np[d_del:] - x_np[:-d_del]
        got_delta = op_delta(x_t, d_del).cpu().numpy()
        np.testing.assert_allclose(got_delta, exp_delta, rtol=1e-12, atol=1e-12, equal_nan=True)

        # 2. op_ts_mean(x, d=5)
        d_mean = 5
        exp_mean = np.full((T, N), np.nan, dtype=np.float64)
        for t in range(d_mean - 1, T):
            for j in range(N):
                w = x_np[t - d_mean + 1 : t + 1, j]
                w = w[~np.isnan(w)]
                if w.size > 0:
                    exp_mean[t, j] = float(np.mean(w))
        got_mean = op_ts_mean(x_t, d_mean).cpu().numpy()
        np.testing.assert_allclose(got_mean, exp_mean, rtol=1e-12, atol=1e-12, equal_nan=True)

        # 3. op_ts_corr(x, y, d=6)
        d_corr = 6
        exp_corr = np.full((T, N), np.nan, dtype=np.float64)
        for t in range(d_corr - 1, T):
            for j in range(N):
                wx = x_np[t - d_corr + 1 : t + 1, j]
                wy = y_np[t - d_corr + 1 : t + 1, j]
                mask = (~np.isnan(wx)) & (~np.isnan(wy))
                if int(mask.sum()) >= 2:
                    vx = wx[mask] - np.mean(wx[mask])
                    vy = wy[mask] - np.mean(wy[mask])
                    den = math.sqrt(float(np.sum(vx * vx) * np.sum(vy * vy)))
                    if den > 1e-12:
                        exp_corr[t, j] = float(np.clip(np.sum(vx * vy) / den, -1.0, 1.0))
        got_corr = op_ts_corr(x_t, y_t, d_corr).cpu().numpy()
        np.testing.assert_allclose(got_corr, exp_corr, rtol=1e-10, atol=1e-10, equal_nan=True)

        # 4. op_cs_rank(x) (tie-averaged in [-0.5, 0.5], NaN preserved)
        exp_rank = np.full((T, N), np.nan, dtype=np.float64)
        for t in range(T):
            row = x_np[t]
            valid_idx = np.where(np.isfinite(row))[0]
            k = len(valid_idx)
            if k == 1:
                exp_rank[t, valid_idx[0]] = 0.0
            elif k > 1:
                vals = row[valid_idx]
                for idx_pos, orig_j in enumerate(valid_idx):
                    v = vals[idx_pos]
                    lt = int(np.sum(vals < v))
                    eq = int(np.sum(vals == v))
                    avg_r = lt + 0.5 * (eq - 1)
                    exp_rank[t, orig_j] = avg_r / (k - 1) - 0.5
        got_rank = op_cs_rank(x_t).cpu().numpy()
        np.testing.assert_allclose(got_rank, exp_rank, rtol=1e-12, atol=1e-12, equal_nan=True)

    def test_ofi_and_micro_price_pure_numpy_hand_calculation(self) -> None:
        rng = np.random.default_rng(999)
        T = 50
        bp = 100.0 + np.cumsum(rng.choice([-0.5, 0.0, 0.5], size=T))
        ap = bp + rng.choice([0.5, 1.0], size=T)
        bq = rng.uniform(1.0, 40.0, size=T)
        aq = rng.uniform(1.0, 40.0, size=T)
        # Zero-qty fallback test + NaN test
        bq[10] = 0.0
        aq[10] = 0.0
        bp[20] = np.nan

        # Hand-computed OFI
        exp_ofi = np.zeros(T, dtype=np.float64)
        for t in range(1, T):
            vals = (bp[t - 1], bp[t], bq[t - 1], bq[t], ap[t - 1], ap[t], aq[t - 1], aq[t])
            if not all(np.isfinite(vals)):
                exp_ofi[t] = np.nan
                continue
            if bp[t] > bp[t - 1]:
                eb = bq[t]
            elif bp[t] == bp[t - 1]:
                eb = bq[t] - bq[t - 1]
            else:
                eb = -bq[t - 1]

            if ap[t] < ap[t - 1]:
                ea = aq[t]
            elif ap[t] == ap[t - 1]:
                ea = aq[t] - aq[t - 1]
            else:
                ea = -aq[t - 1]
            exp_ofi[t] = eb - ea

        got_ofi = compute_ofi(bp, bq, ap, aq)
        np.testing.assert_allclose(got_ofi, exp_ofi, rtol=1e-12, atol=1e-12, equal_nan=True)

        # Hand-computed Stoikov micro-price
        exp_mp = np.empty(T, dtype=np.float64)
        for t in range(T):
            tot = bq[t] + aq[t]
            if np.isfinite(tot) and tot > 1e-12 and bq[t] >= 0.0 and aq[t] >= 0.0:
                exp_mp[t] = (bp[t] * aq[t] + ap[t] * bq[t]) / tot
            else:
                exp_mp[t] = 0.5 * (bp[t] + ap[t])
        got_mp = compute_micro_price(bp, bq, ap, aq)
        np.testing.assert_allclose(got_mp, exp_mp, rtol=1e-12, atol=1e-12, equal_nan=True)

    def test_forward_excess_label_strict_alignment_and_time_varying_csi800(self) -> None:
        assert "compute_forward_excess_label" not in FACTOR_REGISTRY
        assert "label" not in FACTOR_REGISTRY
        assert "fwd_ret" not in FACTOR_REGISTRY

        rng = np.random.default_rng(1010)
        n_days = 20
        horizon = 5
        dates = _trading_dates(n_days)
        codes = ["sh.600001", "sh.600002", "sz.000001", "sz.000002", "sz.300099"]

        vwap_mat = np.zeros((n_days, len(codes)), dtype=np.float64)
        in_hs300 = np.zeros((n_days, len(codes)), dtype=bool)
        in_zz500 = np.zeros((n_days, len(codes)), dtype=bool)

        daily_rows = []
        univ_rows = []
        for s_idx, code in enumerate(codes):
            px = 10.0 * (s_idx + 1) * np.cumprod(1.0 + rng.normal(0.002, 0.03, size=n_days))
            vwap_mat[:, s_idx] = px
            for t, d in enumerate(dates):
                hs = (s_idx == 0) or (s_idx == 1 and t < 10)
                zz = (s_idx == 2) or (s_idx == 3 and t >= 5)
                # s_idx == 4 is NEVER in CSI800!
                in_hs300[t, s_idx] = hs
                in_zz500[t, s_idx] = zz
                daily_rows.append({"date": d, "code": code, "adj_vwap": float(px[t])})
                univ_rows.append(
                    {
                        "date": d,
                        "code": code,
                        "in_hs300": hs,
                        "in_zz500": zz,
                        "bench_weight": 0.25 if (hs or zz) else 0.0,
                    }
                )

        daily_df = pl.DataFrame(daily_rows).with_columns(pl.col("date").cast(pl.Date))
        univ_df = pl.DataFrame(univ_rows).with_columns(pl.col("date").cast(pl.Date))

        out = compute_forward_excess_label(daily_df, universe_df=univ_df, horizon=horizon)
        lookup = {
            (r["date"], r["code"]): (r["fwd_ret"], r["label"])
            for r in out.iter_rows(named=True)
        }

        for t, d in enumerate(dates):
            if t + 1 + horizon >= n_days:
                for code in codes:
                    fr, lb = lookup[(d, code)]
                    assert fr is None and lb is None
                continue

            fwd_rets = vwap_mat[t + 1 + horizon, :] / vwap_mat[t + 1, :] - 1.0
            active_csi800 = in_hs300[t, :] | in_zz500[t, :]
            bench_mean = float(np.mean(fwd_rets[active_csi800]))

            for s_idx, code in enumerate(codes):
                fr, lb = lookup[(d, code)]
                assert fr is not None and lb is not None
                assert math.isclose(fr, float(fwd_rets[s_idx]), rel_tol=1e-12, abs_tol=1e-12)
                assert math.isclose(
                    lb, float(fwd_rets[s_idx] - bench_mean), rel_tol=1e-12, abs_tol=1e-12
                )


# ---------------------------------------------------------------------------
# 3. Purged Walk-Forward, Scaler Anti-Leakage, GRU Causality, Test Lock & Ablation
# ---------------------------------------------------------------------------


def _make_model_panel(
    n_days: int = 120,
    n_stocks: int = 16,
    seed: int = 2026,
) -> tuple[pl.DataFrame, list[str], list[str], list[dt.date]]:
    rng = np.random.default_rng(seed)
    dates = _trading_dates(n_days)
    codes = [f"sh.6000{i:02d}" for i in range(n_stocks)]
    base_cols = ["f_base_a", "f_base_b", "f_base_c"]
    rl_cols = ["f_rl_a", "f_rl_b"]
    rows = []
    for c in codes:
        fa = rng.normal(0.0, 1.0, size=n_days)
        fb = rng.normal(0.0, 1.0, size=n_days)
        fc = rng.normal(0.0, 1.0, size=n_days)
        ra = rng.normal(0.0, 1.0, size=n_days)
        rb = rng.normal(0.0, 1.0, size=n_days)
        for t in range(1, n_days):
            fa[t] = 0.35 * fa[t - 1] + 0.9 * fa[t]
        for t in range(n_days):
            y = 0.02 * fa[t] - 0.015 * fb[t] + 0.015 * ra[t] + rng.normal(0.0, 0.015)
            rows.append(
                {
                    "date": dates[t],
                    "code": c,
                    "f_base_a": float(fa[t]),
                    "f_base_b": float(fb[t]),
                    "f_base_c": float(fc[t]),
                    "f_rl_a": float(ra[t]),
                    "f_rl_b": float(rb[t]),
                    "label": float(y),
                }
            )
    return pl.DataFrame(rows).with_columns(pl.col("date").cast(pl.Date)), base_cols, rl_cols, dates


class TestWave2SplitsAndModelsAntiLeakage:
    @pytest.mark.parametrize(
        "n_dates,train_days,val_days,test_days,horizon,embargo,step_days",
        [
            (300, 100, 40, 40, 5, 5, None),
            (1500, 756, 126, 126, 5, 5, 126),  # configs/models.yaml production params
            (120, 30, 15, 15, 1, 0, 10),
            (120, 30, 15, 15, 0, 0, 15),
            (220, 50, 25, 25, 10, 7, 20),
            (90, 12, 12, 10, 5, 5, 10),
            (160, 60, 30, 0, 5, 5, 30),
        ],
    )
    def test_purged_walk_forward_exhaustive_zero_overlap_and_embargo(
        self,
        n_dates: int,
        train_days: int,
        val_days: int,
        test_days: int,
        horizon: int,
        embargo: int,
        step_days: int | None,
    ) -> None:
        all_dates = _trading_dates(n_dates)
        # Pass reversed + duplicated dates to verify canonicalization
        messy_dates = list(reversed(all_dates)) + all_dates[:5]
        date_to_idx = {d: i for i, d in enumerate(all_dates)}

        folds = purged_walk_forward(
            messy_dates,
            train_days=train_days,
            val_days=val_days,
            test_days=test_days,
            horizon=horizon,
            embargo=embargo,
            step_days=step_days,
        )
        assert len(folds) >= 1

        for fold in folds:
            tr_idx = [date_to_idx[d] for d in fold.train_dates]
            va_idx = [date_to_idx[d] for d in fold.val_dates]
            te_idx = [date_to_idx[d] for d in fold.test_dates]

            assert tr_idx and va_idx
            assert tr_idx == sorted(set(tr_idx))
            assert va_idx == sorted(set(va_idx))
            assert te_idx == sorted(set(te_idx))

            tr_set, va_set, te_set = set(tr_idx), set(va_idx), set(te_idx)
            assert tr_set.isdisjoint(va_set)
            assert tr_set.isdisjoint(te_set)
            assert va_set.isdisjoint(te_set)

            # Strict inequalities required by contract
            assert tr_idx[-1] + horizon + embargo < va_idx[0]
            assert fold.n_purged_train_val == horizon + embargo

            # Exhaustive label-window [i, i + horizon] non-intersection with downstream splits
            downstream_from_train = va_set | te_set
            for i in tr_idx:
                label_window = set(range(i, i + horizon + 1))
                assert label_window.isdisjoint(downstream_from_train), (
                    f"Train idx {i} label window intersects val/test!"
                )

            if test_days > 0:
                assert te_idx
                assert va_idx[-1] + horizon + embargo < te_idx[0]
                assert fold.n_purged_val_test == horizon + embargo
                for j in va_idx:
                    label_window = set(range(j, j + horizon + 1))
                    assert label_window.isdisjoint(te_set), (
                        f"Val idx {j} label window intersects test!"
                    )
            else:
                assert te_idx == []
                assert fold.n_purged_val_test == 0

    def test_adversarial_1e9_outliers_do_not_change_ridge_or_gru_scalers(self) -> None:
        panel, base_cols, rl_cols, dates = _make_model_panel(n_days=75, n_stocks=16, seed=303)
        all_cols = base_cols + rl_cols
        tr_dates = dates[:40]
        va_dates = dates[50:62]
        te_dates = dates[63:75]

        tr_df = panel.filter(pl.col("date").is_in(tr_dates))
        va_df = panel.filter(pl.col("date").is_in(va_dates))
        te_df = panel.filter(pl.col("date").is_in(te_dates))

        X_tr = tr_df.select(all_cols).to_numpy().copy()
        y_tr = tr_df["label"].to_numpy()
        X_va = va_df.select(all_cols).to_numpy().copy()
        y_va = va_df["label"].to_numpy()
        va_date_arr = va_df["date"].to_list()
        X_te = te_df.select(all_cols).to_numpy().copy()

        # Inject NaN in train and massive 1e9 / -1e9 outliers in val & test
        X_tr[0, 0] = np.nan
        X_va_ext = X_va.copy()
        X_va_ext[::2, :] = 1e9
        X_va_ext[1::2, :] = -1e9
        X_te_ext = X_te.copy()
        X_te_ext[:, :] = 1e9

        # RidgeAlphaModel: scaler params must be 100% bit-for-bit invariant
        r_clean = RidgeAlphaModel(alphas=(0.1, 1.0, 10.0), seed=42).fit(
            X_tr, y_tr, X_va, y_va, va_date_arr
        )
        r_ext = RidgeAlphaModel(alphas=(0.1, 1.0, 10.0), seed=42).fit(
            X_tr, y_tr, X_va_ext, y_va, va_date_arr
        )
        _ = r_ext.predict(X_te_ext)

        assert r_clean.scaler_ is not None and r_ext.scaler_ is not None
        assert np.array_equal(r_clean.scaler_.mean_, r_ext.scaler_.mean_)
        assert np.array_equal(r_clean.scaler_.scale_, r_ext.scaler_.scale_)
        assert np.array_equal(r_clean.scaler_.var_, r_ext.scaler_.var_)
        assert np.array_equal(r_clean.impute_values_, r_ext.impute_values_)

        # GRUAlphaModel: scaler (mean_, std_, impute_values_) must be 100% unchanged
        # even when panel_df has massive 1e9 outliers in val_dates AND test_dates!
        tr_set = set(tr_dates)
        panel_ext = panel.with_columns(
            [
                pl.when(~pl.col("date").is_in(list(tr_set)))
                .then(pl.lit(1e9 if i % 2 == 0 else -1e9))
                .otherwise(pl.col(c))
                .alias(c)
                for i, c in enumerate(all_cols)
            ]
        )

        devices = [False, True] if torch.cuda.is_available() else [False]
        for use_cuda in devices:
            g_clean = GRUAlphaModel(
                seq_len=8,
                hidden_dim=16,
                max_epochs=2,
                early_stopping_patience=2,
                use_cuda=use_cuda,
                seed=42,
            ).fit_panel(panel, all_cols, "label", tr_dates, va_dates)
            g_ext = GRUAlphaModel(
                seq_len=8,
                hidden_dim=16,
                max_epochs=2,
                early_stopping_patience=2,
                use_cuda=use_cuda,
                seed=42,
            ).fit_panel(panel_ext, all_cols, "label", tr_dates, va_dates)
            _ = g_ext.predict_panel(panel_ext, all_cols, te_dates)

            assert np.array_equal(g_clean.mean_, g_ext.mean_)
            assert np.array_equal(g_clean.std_, g_ext.std_)
            assert np.array_equal(g_clean.impute_values_, g_ext.impute_values_)

    @pytest.mark.parametrize(
        "use_cuda",
        [False, True] if torch.cuda.is_available() else [False],
    )
    def test_adversarial_gru_predict_panel_strict_causality(self, use_cuda: bool) -> None:
        panel, base_cols, rl_cols, dates = _make_model_panel(n_days=75, n_stocks=14, seed=404)
        all_cols = base_cols + rl_cols
        tr_dates = dates[:35]
        va_dates = dates[45:58]
        eval_dates = dates[45:75]
        cutoff = dates[60]

        gru = GRUAlphaModel(
            seq_len=10,
            hidden_dim=16,
            max_epochs=3,
            early_stopping_patience=2,
            use_cuda=use_cuda,
            seed=42,
        ).fit_panel(panel, all_cols, "label", tr_dates, va_dates)

        p_base = gru.predict_panel(panel, all_cols, eval_dates)
        panel_mut = panel.with_columns(
            [
                pl.when(pl.col("date") > cutoff)
                .then(pl.lit(1e9 if i % 2 == 0 else -1e9))
                .otherwise(pl.col(c))
                .alias(c)
                for i, c in enumerate(all_cols)
            ]
        )
        p_mut = gru.predict_panel(panel_mut, all_cols, eval_dates)
        p_trunc = gru.predict_panel(
            panel.filter(pl.col("date") <= cutoff),
            all_cols,
            [d for d in eval_dates if d <= cutoff],
        )

        base_le = p_base.filter(pl.col("date") <= cutoff).sort(["date", "code"])
        mut_le = p_mut.filter(pl.col("date") <= cutoff).sort(["date", "code"])
        trunc_le = p_trunc.sort(["date", "code"])

        assert base_le.height > 0
        assert_frame_equal(base_le, mut_le, check_exact=True, check_dtypes=True)
        # Truncation changes total inference batch count (CPU MKL SGEMM tiling can differ by ~1 float32 ULP),
        # so verify exact keys + tight float32 tolerance (< 1e-6) AND bit-for-bit identical causal sequences.
        assert_frame_equal(
            base_le.select(["date", "code"]),
            trunc_le.select(["date", "code"]),
            check_exact=True,
            check_dtypes=True,
        )
        np.testing.assert_allclose(
            base_le["pred"].to_numpy(),
            trunc_le["pred"].to_numpy(),
            rtol=1e-6,
            atol=1e-6,
        )
        le_dates = {d for d in eval_dates if d <= cutoff}
        x_seq_full, _, d_full, c_full = gru._build_causal_sequences(panel, all_cols, le_dates)
        x_seq_trunc, _, d_trunc, c_trunc = gru._build_causal_sequences(
            panel.filter(pl.col("date") <= cutoff), all_cols, le_dates
        )
        assert d_full == d_trunc and c_full == c_trunc
        assert np.array_equal(x_seq_full, x_seq_trunc)

        # Verify perturbation actually changed future predictions (> cutoff)
        base_gt = p_base.filter(pl.col("date") > cutoff).sort(["date", "code"])["pred"].to_numpy()
        mut_gt = p_mut.filter(pl.col("date") > cutoff).sort(["date", "code"])["pred"].to_numpy()
        assert not np.allclose(base_gt, mut_gt)

    def test_period_lock_permission_errors_and_ablation_4_configs(self) -> None:
        panel, base_cols, rl_cols, dates = _make_model_panel(n_days=90, n_stocks=16, seed=505)

        # 1. fixed_date_split test-period lock
        with pytest.raises(PermissionError):
            fixed_date_split(
                dates,
                train_end=dates[44],
                val_start=dates[45],
                val_end=dates[69],
                test_start=dates[70],
                test_end=dates[89],
                horizon=3,
                embargo=2,
                include_test=True,
                allow_test=False,
            )

        locked_fold = fixed_date_split(
            dates,
            train_end=dates[44],
            val_start=dates[45],
            val_end=dates[69],
            test_start=dates[70],
            test_end=dates[89],
            horizon=3,
            embargo=2,
            include_test=False,
            allow_test=False,
        )
        assert locked_fold.test_dates == []
        assert locked_fold.n_purged_val_test == 5

        # 2. run_ablation_study test-period lock
        fast_cfg = {
            "seed": 42,
            "walk_forward": {"horizon_days": 3, "embargo_days": 2},
            "ridge": {"alphas": [0.1, 1.0, 10.0]},
            "lightgbm": {
                "num_leaves_grid": [7],
                "learning_rate_grid": [0.05],
                "n_estimators": 30,
                "early_stopping_rounds": 8,
                "min_child_samples": 6,
                "n_jobs": 1,
            },
            "gru": {
                "seq_len": 6,
                "hidden_dim": 12,
                "max_epochs": 3,
                "early_stopping_patience": 2,
                "use_cuda": False,
            },
        }
        single_fold = purged_walk_forward(
            dates, train_days=45, val_days=22, test_days=20, horizon=3, embargo=2
        )[0]

        with pytest.raises(PermissionError):
            run_ablation_study(
                panel,
                base_feature_cols=base_cols,
                rl_feature_cols=rl_cols,
                splits=single_fold,
                cfg=fast_cfg,
                allow_test=False,
                eval_test=True,
            )

        # 3. Single-fold ablation runs all 4 configs & strictly matches PREDICTION_SCHEMA
        preds, ablation = run_ablation_study(
            panel,
            base_feature_cols=base_cols,
            rl_feature_cols=rl_cols,
            splits=single_fold,
            cfg=fast_cfg,
            allow_test=False,
        )
        validate_polars_schema(preds, PREDICTION_SCHEMA)
        assert set(preds["model"].unique().to_list()) == {
            "base_ridge",
            "base_rl_lgbm",
            "base_rl_gru",
            "ensemble_all",
        }
        assert ablation["model"].to_list() == list(ABLATION_MODEL_ORDER)
        assert set(preds["split"].unique().to_list()) == {"val"}

    def test_run_ablation_study_multifold_allow_test_false_preserves_all_val_folds(self) -> None:
        """Adversarial multi-fold check: rolling folds where fold k's test_dates overlap
        fold k+1's val_dates MUST NOT drop validation dates of folds >= 1 when allow_test=False."""
        panel, base_cols, rl_cols, dates = _make_model_panel(n_days=130, n_stocks=12, seed=606)
        folds = purged_walk_forward(
            dates,
            train_days=50,
            val_days=20,
            test_days=20,
            horizon=3,
            embargo=2,
            step_days=20,
        )
        assert len(folds) == 3

        fast_cfg = {
            "seed": 42,
            "walk_forward": {"horizon_days": 3, "embargo_days": 2},
            "ridge": {"alphas": [1.0]},
            "lightgbm": {
                "num_leaves_grid": [7],
                "learning_rate_grid": [0.05],
                "n_estimators": 20,
                "early_stopping_rounds": 5,
                "min_child_samples": 5,
                "n_jobs": 1,
            },
            "gru": {
                "seq_len": 5,
                "hidden_dim": 8,
                "max_epochs": 2,
                "early_stopping_patience": 2,
                "use_cuda": False,
            },
        }
        preds, ablation = run_ablation_study(
            panel,
            base_feature_cols=base_cols,
            rl_feature_cols=rl_cols,
            splits=folds,
            cfg=fast_cfg,
            allow_test=False,
        )
        validate_polars_schema(preds, PREDICTION_SCHEMA)
        assert set(preds["split"].unique().to_list()) == {"val"}

        expected_val_dates = sorted({d for f in folds for d in f.val_dates})
        for model_name in ABLATION_MODEL_ORDER:
            got_dates = sorted(
                preds.filter(pl.col("model") == model_name)["date"].unique().to_list()
            )
            assert got_dates == expected_val_dates, (
                f"Model '{model_name}' silently lost validation dates across multi-fold "
                f"walk-forward with allow_test=False: expected {len(expected_val_dates)} dates, "
                f"got {len(got_dates)} dates."
            )

    def test_run_ablation_study_multifold_per_fold_test_isolation_and_consistency(self) -> None:
        """Adversarial R2 verification of D1 fix:
        1. Mutating final holdout dates (> max(folds[-1].val_dates)) leaves allow_test=False
           predictions_df & ablation_df bit-for-bit identical.
        2. Mutating dates > max(folds[0].val_dates) (including folds[0].test_dates) leaves
           fold 0's validation predictions bit-for-bit identical in a multi-fold run.
        3. allow_test=True emits all 3 folds' val & test dates, with val rows bit-for-bit
           identical to allow_test=False.
        4. Missing fold data raises ValueError rather than silently dropping a fold.
        """
        panel, base_cols, rl_cols, dates = _make_model_panel(n_days=130, n_stocks=12, seed=707)
        all_cols = base_cols + rl_cols
        folds = purged_walk_forward(
            dates,
            train_days=50,
            val_days=20,
            test_days=20,
            horizon=3,
            embargo=2,
            step_days=20,
        )
        assert len(folds) == 3

        fast_cfg = {
            "seed": 42,
            "walk_forward": {"horizon_days": 3, "embargo_days": 2},
            "ridge": {"alphas": [1.0, 10.0]},
            "lightgbm": {
                "num_leaves_grid": [7],
                "learning_rate_grid": [0.05],
                "n_estimators": 20,
                "early_stopping_rounds": 5,
                "min_child_samples": 5,
                "n_jobs": 1,
            },
            "gru": {
                "seq_len": 5,
                "hidden_dim": 8,
                "max_epochs": 2,
                "early_stopping_patience": 2,
                "use_cuda": False,
            },
        }

        base_preds, base_ablation = run_ablation_study(
            panel,
            base_feature_cols=base_cols,
            rl_feature_cols=rl_cols,
            splits=folds,
            cfg=fast_cfg,
            allow_test=False,
        )

        # 1. Corrupt all dates strictly after final fold's max(val_dates) (includes final test holdout)
        final_val_max = max(folds[-1].val_dates)
        assert min(folds[-1].test_dates) > final_val_max
        panel_corrupt_final = panel.with_columns(
            [
                pl.when(pl.col("date") > final_val_max)
                .then(pl.lit(1e9 if i % 2 == 0 else -1e9))
                .otherwise(pl.col(c))
                .alias(c)
                for i, c in enumerate(all_cols)
            ]
            + [
                pl.when(pl.col("date") > final_val_max)
                .then(pl.lit(1e6))
                .otherwise(pl.col("label"))
                .alias("label")
            ]
        )
        corrupt_final_preds, corrupt_final_ablation = run_ablation_study(
            panel_corrupt_final,
            base_feature_cols=base_cols,
            rl_feature_cols=rl_cols,
            splits=folds,
            cfg=fast_cfg,
            allow_test=False,
        )
        assert_frame_equal(base_preds, corrupt_final_preds, check_exact=True, check_dtypes=True)
        assert_frame_equal(base_ablation, corrupt_final_ablation, check_exact=True, check_dtypes=True)

        # 2. Per-fold isolation: corrupt all dates > max(folds[0].val_dates) (includes folds[0].test_dates)
        fold0_val_max = max(folds[0].val_dates)
        assert min(folds[0].test_dates) > fold0_val_max
        panel_corrupt_after_f0 = panel.with_columns(
            [
                pl.when(pl.col("date") > fold0_val_max)
                .then(pl.lit(1e9 if i % 2 == 0 else -1e9))
                .otherwise(pl.col(c))
                .alias(c)
                for i, c in enumerate(all_cols)
            ]
            + [
                pl.when(pl.col("date") > fold0_val_max)
                .then(pl.lit(1e6))
                .otherwise(pl.col("label"))
                .alias("label")
            ]
        )
        corrupt_f0_preds, _ = run_ablation_study(
            panel_corrupt_after_f0,
            base_feature_cols=base_cols,
            rl_feature_cols=rl_cols,
            splits=folds,
            cfg=fast_cfg,
            allow_test=False,
        )
        f0_val_dates = folds[0].val_dates
        assert_frame_equal(
            base_preds.filter(pl.col("date").is_in(f0_val_dates)),
            corrupt_f0_preds.filter(pl.col("date").is_in(f0_val_dates)),
            check_exact=True,
            check_dtypes=True,
        )

        # 3. Multi-fold allow_test=True preserves all val + test dates and matches allow_test=False val rows
        all_preds, all_ablation = run_ablation_study(
            panel,
            base_feature_cols=base_cols,
            rl_feature_cols=rl_cols,
            splits=folds,
            cfg=fast_cfg,
            allow_test=True,
            eval_test=True,
        )
        validate_polars_schema(all_preds, PREDICTION_SCHEMA)
        assert set(all_preds["split"].unique().to_list()) == {"val", "test"}
        assert all_ablation.height == 8
        assert_frame_equal(
            base_preds,
            all_preds.filter(pl.col("split") == "val"),
            check_exact=True,
            check_dtypes=True,
        )
        expected_test_dates = sorted({d for f in folds for d in f.test_dates})
        for model_name in ABLATION_MODEL_ORDER:
            got_test_dates = sorted(
                all_preds.filter(
                    (pl.col("model") == model_name) & (pl.col("split") == "test")
                )["date"]
                .unique()
                .to_list()
            )
            assert got_test_dates == expected_test_dates

        # 4. Empty slice in a later fold raises ValueError rather than silently dropping fold
        panel_missing_f2_val = panel.filter(~pl.col("date").is_in(folds[2].val_dates))
        with pytest.raises(ValueError, match="empty split slice"):
            run_ablation_study(
                panel_missing_f2_val,
                base_feature_cols=base_cols,
                rl_feature_cols=rl_cols,
                splits=folds,
                cfg=fast_cfg,
                allow_test=False,
            )

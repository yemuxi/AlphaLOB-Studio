"""Unit tests for Wave 2 factor registry, daily/5-min factors, PyTorch ops, and L2 microstructure."""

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
    OpSpec,
    op_abs,
    op_add,
    op_cs_rank,
    op_delta,
    op_div,
    op_greater,
    op_less,
    op_log,
    op_mul,
    op_ref,
    op_sign,
    op_sub,
    op_ts_corr,
    op_ts_max,
    op_ts_mean,
    op_ts_min,
    op_ts_rank,
    op_ts_std,
    panel_tensor_to_polars,
    polars_to_panel_tensors,
)
from alphalob.factors.price_volume import (
    BASE_DAILY_FACTORS,
    compute_forward_excess_label,
    compute_min5_intraday_features,
)
from alphalob.factors.registry import (
    FACTOR_REGISTRY,
    REGISTRY,
    FactorSpec,
    compute_all_registered_factors,
    compute_factor,
    cross_sectional_normalize,
    get_factor,
    list_registered_factors,
    register_factor,
)
from alphalob.schema import (
    CRYPTO_TRADES_SCHEMA,
    EVENT_LIMIT_ADD,
    EVENT_LIMIT_CANCEL,
    EVENT_SNAPSHOT_RESET,
    EVENT_TRADE_MARKET,
    LOB_EVENT_DTYPE,
    SIDE_ASK,
    SIDE_BID,
    cast_polars_schema,
)


# ---------------------------------------------------------------------------
# 1. Registry & Daily Price-Volume Factors
# ---------------------------------------------------------------------------


class TestFactorRegistryAndDailyFactors:
    def test_auto_registration_and_metadata(self) -> None:
        assert REGISTRY is FACTOR_REGISTRY
        assert len(FACTOR_REGISTRY) >= 16
        for name in BASE_DAILY_FACTORS:
            assert name in FACTOR_REGISTRY
            spec = get_factor(name)
            assert isinstance(spec, FactorSpec)
            assert spec.name == name
            assert spec.lookback >= 0
            assert callable(spec)
            assert callable(spec.compute)

        all_specs = list_registered_factors()
        assert len(all_specs) == len(FACTOR_REGISTRY)
        assert "label" not in FACTOR_REGISTRY
        assert "fwd_ret" not in FACTOR_REGISTRY

        with pytest.raises(KeyError):
            get_factor("non_existent_factor_xyz")

    def test_compute_all_registered_factors(self, sample_ashare_daily: pl.DataFrame) -> None:
        out = compute_all_registered_factors(sample_ashare_daily)
        assert out.height == sample_ashare_daily.height
        for name in BASE_DAILY_FACTORS:
            assert name in out.columns
            assert out.schema[name] == pl.Float64
            # Ensure factors produce finite non-null observations after warm-up
            non_null = out[name].drop_nulls()
            assert non_null.len() > 0
            assert bool(non_null.is_finite().all())

        # Exact symmetry: rev_5d == -ret_5d
        valid = out.filter(pl.col("ret_5d").is_not_null())
        np.testing.assert_allclose(
            valid["rev_5d"].to_numpy(),
            -valid["ret_5d"].to_numpy(),
            rtol=0.0,
            atol=1e-15,
        )

        # vp_corr_20d bounded in [-1, 1]
        corr_vals = out["vp_corr_20d"].drop_nulls().to_numpy()
        assert np.all(corr_vals >= -1.0 - 1e-12)
        assert np.all(corr_vals <= 1.0 + 1e-12)

    def test_daily_factors_hand_calculated_accuracy(self) -> None:
        dates = [dt.date(2022, 1, 3) + dt.timedelta(days=i) for i in range(25)]
        adj_close = np.array([10.0 + 0.5 * i for i in range(25)], dtype=np.float64)
        adj_high = adj_close * 1.02
        adj_low = adj_close * 0.98
        adj_vwap = adj_close * 1.01
        turn = np.array([0.01 * (1.0 + (i % 3)) for i in range(25)], dtype=np.float64)
        volume = np.array([1e6 * (i + 1) for i in range(25)], dtype=np.float64)
        amount = volume * adj_vwap
        float_mktcap = np.full(25, 1e10, dtype=np.float64)
        pb_mrq = np.full(25, 2.5, dtype=np.float64)

        df = pl.DataFrame(
            {
                "date": dates,
                "code": ["sh.600000"] * 25,
                "adj_close": adj_close,
                "adj_high": adj_high,
                "adj_low": adj_low,
                "adj_vwap": adj_vwap,
                "turn": turn,
                "volume": volume,
                "amount": amount,
                "float_mktcap": float_mktcap,
                "pb_mrq": pb_mrq,
            }
        )

        out = compute_all_registered_factors(df, names=list(BASE_DAILY_FACTORS))

        # Check ret_5d at index 5
        expected_ret5 = adj_close[5] / adj_close[0] - 1.0
        assert out["ret_5d"][4] is None
        assert math.isclose(out["ret_5d"][5], expected_ret5, rel_tol=1e-12)
        assert math.isclose(out["rev_5d"][5], -expected_ret5, rel_tol=1e-12)

        # Check vol_10d at index 10 (returns from index 1..10 inclusive)
        rets = adj_close[1:] / adj_close[:-1] - 1.0
        expected_vol10 = float(np.std(rets[:10], ddof=1))
        assert out["vol_10d"][9] is None
        assert math.isclose(out["vol_10d"][10], expected_vol10, rel_tol=1e-12)

        # Check turn_mean_5d, turn_mean_20d, turn_ratio_5_20 at index 20
        expected_t5 = float(np.mean(turn[16:21]))
        expected_t20 = float(np.mean(turn[1:21]))
        assert math.isclose(out["turn_mean_5d"][20], expected_t5, rel_tol=1e-12)
        assert math.isclose(out["turn_mean_20d"][20], expected_t20, rel_tol=1e-12)
        assert math.isclose(out["turn_ratio_5_20"][20], expected_t5 / expected_t20, rel_tol=1e-12)

        # Check amihud_20d at index 20
        illiq = np.abs(rets[:20]) / np.maximum(amount[1:21], 1e-6)
        assert math.isclose(out["amihud_20d"][20], float(np.mean(illiq)), rel_tol=1e-12)

        # Check hl_range_20d == 0.04 and vwap_close_bias_5d == 0.01
        assert math.isclose(out["hl_range_20d"][19], 0.04, rel_tol=1e-12)
        assert math.isclose(out["vwap_close_bias_5d"][4], 0.01, rel_tol=1e-12)

        # Check style proxies
        assert math.isclose(out["log_mktcap"][0], math.log(1e10), rel_tol=1e-12)
        assert math.isclose(out["bp_ratio"][0], 1.0 / 2.5, rel_tol=1e-12)

    def test_cross_sectional_normalize_accuracy_and_no_lookahead(
        self, sample_ashare_daily: pl.DataFrame
    ) -> None:
        # Build 2 dates with an extreme outlier on date 0
        d0, d1 = dt.date(2022, 1, 4), dt.date(2022, 1, 5)
        codes = [f"sh.6000{i:02d}" for i in range(10)]
        vals_d0 = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 1000.0]
        vals_d1 = [10.0] * 10  # constant cross-section
        df = pl.DataFrame(
            {
                "date": [d0] * 10 + [d1] * 10,
                "code": codes * 2,
                "f1": vals_d0 + vals_d1,
            }
        )
        norm = cross_sectional_normalize(df, ["f1"], winsorize_mad_k=3.0)
        sub0 = norm.filter(pl.col("date") == d0)["f1"].to_numpy()
        sub1 = norm.filter(pl.col("date") == d1)["f1"].to_numpy()

        # Per-date z-score has mean ~0 and std ~1, and outlier is moderated
        assert abs(float(np.mean(sub0))) < 1e-12
        assert abs(float(np.std(sub0, ddof=1)) - 1.0) < 1e-12
        assert float(np.max(sub0)) < 2.8  # without winsorization, 1000.0 z-score would be ~2.85

        # Constant cross-section maps cleanly to 0.0 (not NaN/inf)
        np.testing.assert_allclose(sub1, np.zeros(10), atol=1e-15)

        # Strict zero cross-day look-ahead: mutating date > cutoff leaves date <= cutoff identical
        feat_df = compute_factor("ret_5d", sample_ashare_daily)
        dates = sorted(feat_df["date"].unique().to_list())
        cutoff = dates[len(dates) // 2]

        base = cross_sectional_normalize(feat_df, ["ret_5d"]).filter(pl.col("date") <= cutoff)
        mut_in = feat_df.with_columns(
            pl.when(pl.col("date") > cutoff)
            .then(pl.col("ret_5d") * -123.45 + 99.0)
            .otherwise(pl.col("ret_5d"))
            .alias("ret_5d")
        )
        mut = cross_sectional_normalize(mut_in, ["ret_5d"]).filter(pl.col("date") <= cutoff)
        trunc = cross_sectional_normalize(
            feat_df.filter(pl.col("date") <= cutoff), ["ret_5d"]
        )
        assert_frame_equal(base, mut, check_exact=True, check_dtypes=True)
        assert_frame_equal(base, trunc, check_exact=True, check_dtypes=True)


# ---------------------------------------------------------------------------
# 2. 5-Minute Intraday Features & Forward Excess Label
# ---------------------------------------------------------------------------


class TestMin5AndForwardLabel:
    def test_min5_intraday_features_and_causality(self, sample_ashare_min5: pl.DataFrame) -> None:
        feat = compute_min5_intraday_features(sample_ashare_min5)
        expected_cols = [
            "date",
            "code",
            "rv_5m",
            "rskew_5m",
            "rkurt_5m",
            "vp_corr_5m",
            "tail_vol_ratio_5m",
            "ud_vol_ratio_5m",
        ]
        assert feat.columns == expected_cols
        assert feat.height == 5 * 10  # 5 stocks x 10 days

        assert bool((feat["rv_5m"].drop_nulls() >= 0.0).all())
        assert bool((feat["vp_corr_5m"].drop_nulls().is_between(-1.0, 1.0)).all())
        assert bool((feat["tail_vol_ratio_5m"].drop_nulls().is_between(0.0, 1.0)).all())
        assert bool((feat["ud_vol_ratio_5m"].drop_nulls().is_between(0.0, 1.0)).all())
        assert feat["rskew_5m"].drop_nulls().len() == feat.height
        assert feat["rkurt_5m"].drop_nulls().len() == feat.height

        # Perturb all rows strictly after midpoint date -> dates <= cutoff bit-for-bit identical
        dates = sorted(sample_ashare_min5["date"].unique().to_list())
        cutoff = dates[4]
        mut_min5 = sample_ashare_min5.with_columns(
            pl.when(pl.col("date") > cutoff)
            .then(pl.col("close") * 3.7)
            .otherwise(pl.col("close"))
            .alias("close"),
            pl.when(pl.col("date") > cutoff)
            .then(pl.col("volume") * 99.0)
            .otherwise(pl.col("volume"))
            .alias("volume"),
        )
        feat_mut = compute_min5_intraday_features(mut_min5)
        assert_frame_equal(
            feat.filter(pl.col("date") <= cutoff),
            feat_mut.filter(pl.col("date") <= cutoff),
            check_exact=True,
            check_dtypes=True,
        )

    def test_min5_hand_calculated_values(self) -> None:
        # 10 bars with monotonic +1% bar returns and known tail volume share
        d = dt.date(2022, 1, 4)
        rows = []
        px = 100.0
        for i in range(10):
            o = px
            c = o * 1.01
            vol = 100.0 if i < 4 else 200.0  # last 6 bars have 6*200 = 1200 of 1600 total
            rows.append(
                {
                    "datetime": dt.datetime(2022, 1, 4, 9, 35) + dt.timedelta(minutes=5 * i),
                    "date": d,
                    "code": "sh.600000",
                    "open": o,
                    "high": c,
                    "low": o,
                    "close": c,
                    "volume": vol,
                    "amount": vol * c,
                    "is_anomaly": False,
                }
            )
            px = c
        df = pl.DataFrame(rows)
        out = compute_min5_intraday_features(df)
        assert out.height == 1
        assert math.isclose(out["rv_5m"][0], math.sqrt(10 * (0.01**2)), rel_tol=1e-12)
        assert math.isclose(out["tail_vol_ratio_5m"][0], 1200.0 / 1600.0, rel_tol=1e-12)
        assert math.isclose(out["ud_vol_ratio_5m"][0], 1.0, rel_tol=1e-12)
        # Constant positive returns: rskew = sqrt(10)*10*r^3 / (10*r^2)^1.5 = 1.0, rkurt = 10*10*r^4 / (10*r^2)^2 = 1.0
        assert math.isclose(out["rskew_5m"][0], 1.0, rel_tol=1e-12)
        assert math.isclose(out["rkurt_5m"][0], 1.0, rel_tol=1e-12)

    def test_forward_excess_label_alignment_and_universe_mean(self) -> None:
        dates = [dt.date(2022, 1, 3) + dt.timedelta(days=i) for i in range(12)]
        # 3 stocks: A and B in CSI800, C outside CSI800
        vwaps = {
            "sh.600001": [10.0 * (1.02**i) for i in range(12)],
            "sz.000001": [20.0 * (1.01**i) for i in range(12)],
            "sz.300999": [30.0 * (1.10**i) for i in range(12)],
        }
        rows = [
            {"date": d, "code": code, "adj_vwap": vwaps[code][i]}
            for code in vwaps
            for i, d in enumerate(dates)
        ]
        daily = pl.DataFrame(rows)
        univ = pl.DataFrame(
            [
                {
                    "date": d,
                    "code": code,
                    "in_hs300": code == "sh.600001",
                    "in_zz500": code == "sz.000001",
                    "bench_weight": 0.5 if code != "sz.300999" else 0.0,
                }
                for code in vwaps
                for d in dates
            ]
        )

        labeled = compute_forward_excess_label(daily, universe_df=univ, horizon=5)
        assert "fwd_ret" in labeled.columns
        assert "label" in labeled.columns

        # At t=0: entry at t=1, exit at t=6 -> exact compound 5-day return
        r_a = (1.02**6) / (1.02**1) - 1.0
        r_b = (1.01**6) / (1.01**1) - 1.0
        r_c = (1.10**6) / (1.10**1) - 1.0
        bench = 0.5 * (r_a + r_b)  # C is excluded from CSI800!

        day0 = labeled.filter(pl.col("date") == dates[0]).sort("code")
        row_map = {r["code"]: r for r in day0.to_dicts()}
        assert math.isclose(row_map["sh.600001"]["fwd_ret"], r_a, rel_tol=1e-12)
        assert math.isclose(row_map["sz.000001"]["fwd_ret"], r_b, rel_tol=1e-12)
        assert math.isclose(row_map["sz.300999"]["fwd_ret"], r_c, rel_tol=1e-12)
        assert math.isclose(row_map["sh.600001"]["label"], r_a - bench, rel_tol=1e-12)
        assert math.isclose(row_map["sz.000001"]["label"], r_b - bench, rel_tol=1e-12)
        assert math.isclose(row_map["sz.300999"]["label"], r_c - bench, rel_tol=1e-12)
        assert abs(row_map["sh.600001"]["label"] + row_map["sz.000001"]["label"]) < 1e-12

        # Last horizon + 1 = 6 dates (indices 6..11) MUST have null label
        tail = labeled.filter(pl.col("date") >= dates[6])
        assert tail["fwd_ret"].null_count() == tail.height
        assert tail["label"].null_count() == tail.height


# ---------------------------------------------------------------------------
# 3. GPU / CPU PyTorch Tensor Operator Library (`ops.py`)
# ---------------------------------------------------------------------------


class TestTensorOps:
    def test_unary_and_binary_hand_calculated(self) -> None:
        x = torch.tensor(
            [[10.0, 20.0, 20.0, 30.0, float("nan")], [-2.0, 0.0, 4.0, float("nan"), 8.0]],
            dtype=torch.float64,
        )
        y = torch.tensor(
            [[2.0, 0.0, -4.0, 5.0, 1.0], [1.0, 2.0, 2.0, 3.0, 4.0]],
            dtype=torch.float64,
        )

        # op_abs & op_sign & op_log
        assert torch.allclose(op_abs(x)[1, :3], torch.tensor([2.0, 0.0, 4.0], dtype=torch.float64))
        assert torch.isnan(op_abs(x)[0, 4])
        assert torch.allclose(op_sign(x)[1, :3], torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float64))
        expected_log = torch.tensor([-math.log1p(2.0), 0.0, math.log1p(4.0)], dtype=torch.float64)
        assert torch.allclose(op_log(x)[1, :3], expected_log)

        # op_cs_rank with ties and NaN: row 0 valid values [10, 20, 20, 30] -> [-0.5, 0.0, 0.0, +0.5]
        r = op_cs_rank(x)
        assert torch.allclose(r[0, :4], torch.tensor([-0.5, 0.0, 0.0, 0.5], dtype=torch.float64))
        assert torch.isnan(r[0, 4])
        assert torch.allclose(
            r[1, [0, 1, 2, 4]],
            torch.tensor([-0.5, -1.0 / 6.0, 1.0 / 6.0, 0.5], dtype=torch.float64),
        )
        assert torch.isnan(r[1, 3])

        # Binary ops & safe division by 0
        assert torch.allclose(op_add(x, y)[0, :4], torch.tensor([12.0, 20.0, 16.0, 35.0], dtype=torch.float64))
        assert torch.allclose(op_sub(x, y)[0, :4], torch.tensor([8.0, 20.0, 24.0, 25.0], dtype=torch.float64))
        assert torch.allclose(op_mul(x, y)[0, :4], torch.tensor([20.0, 0.0, -80.0, 150.0], dtype=torch.float64))
        div_res = op_div(x, y, eps=1e-8)
        assert torch.isfinite(div_res[0, 1])  # y == 0 guarded by eps
        assert math.isclose(float(div_res[0, 0]), 5.0, rel_tol=1e-12)
        assert math.isclose(float(div_res[0, 2]), -5.0, rel_tol=1e-12)
        assert torch.isnan(div_res[0, 4])
        assert torch.allclose(op_greater(x, y)[0, :4], torch.tensor([10.0, 20.0, 20.0, 30.0], dtype=torch.float64))
        assert torch.allclose(op_less(x, y)[0, :4], torch.tensor([2.0, 0.0, -4.0, 5.0], dtype=torch.float64))

    def test_rolling_ops_hand_calculated_and_nan_safe(self) -> None:
        x = torch.tensor(
            [[1.0, 10.0], [2.0, float("nan")], [3.0, 20.0], [4.0, 30.0], [2.0, 20.0]],
            dtype=torch.float64,
        )
        y = torch.tensor(
            [[2.0, 1.0], [4.0, 2.0], [6.0, 3.0], [8.0, 4.0], [4.0, 3.0]],
            dtype=torch.float64,
        )

        # op_ref & op_delta
        ref2 = op_ref(x, 2)
        assert torch.isnan(ref2[0, 0]) and torch.isnan(ref2[1, 0])
        assert float(ref2[2, 0]) == 1.0 and float(ref2[4, 0]) == 3.0
        d2 = op_delta(x, 2)
        assert float(d2[2, 0]) == 2.0 and float(d2[4, 0]) == -1.0

        # op_ts_mean (d=3): col 0 at t=2 -> mean(1,2,3)=2.0; col 1 at t=2 -> mean(10, nan, 20)=15.0
        m3 = op_ts_mean(x, 3)
        assert torch.isnan(m3[1, 0])
        assert math.isclose(float(m3[2, 0]), 2.0, rel_tol=1e-12)
        assert math.isclose(float(m3[2, 1]), 15.0, rel_tol=1e-12)

        # op_ts_std (d=3): col 0 at t=2 -> std([1,2,3], ddof=1)=1.0
        s3 = op_ts_std(x, 3)
        assert math.isclose(float(s3[2, 0]), 1.0, rel_tol=1e-12)

        # op_ts_max & op_ts_min (d=3)
        assert float(op_ts_max(x, 3)[4, 0]) == 4.0
        assert float(op_ts_min(x, 3)[4, 0]) == 2.0
        assert float(op_ts_max(x, 3)[2, 1]) == 20.0
        assert float(op_ts_min(x, 3)[2, 1]) == 10.0

        # op_ts_rank (d=3): col 0 window at t=2 is [1,2,3], cur=3 -> 1.0; at t=4 is [3,4,2], cur=2 -> 0.0
        rk3 = op_ts_rank(x, 3)
        assert math.isclose(float(rk3[2, 0]), 1.0, rel_tol=1e-12)
        assert math.isclose(float(rk3[4, 0]), 0.0, rel_tol=1e-12)

        # op_ts_corr (d=3): y[:, 0] == 2 * x[:, 0] -> exact +1.0 correlation
        c3 = op_ts_corr(x, y, 3)
        assert math.isclose(float(c3[2, 0]), 1.0, rel_tol=1e-12)
        assert math.isclose(float(c3[4, 0]), 1.0, rel_tol=1e-12)

    def test_all_registered_ops_strict_causality_and_gpu_parity(self) -> None:
        assert len(OP_REGISTRY) >= 30
        rng = np.random.default_rng(2025)
        T, N = 80, 12
        x_np = rng.normal(0.0, 2.0, size=(T, N)).astype(np.float32)
        y_np = rng.normal(0.0, 2.0, size=(T, N)).astype(np.float32)
        # Inject realistic NaNs
        x_np[rng.random((T, N)) < 0.05] = np.nan
        y_np[rng.random((T, N)) < 0.05] = np.nan

        cutoff = 65
        x_base = torch.from_numpy(x_np.copy())
        y_base = torch.from_numpy(y_np.copy())

        x_pert = x_base.clone()
        y_pert = y_base.clone()
        x_pert[cutoff + 1 :] = torch.from_numpy(rng.uniform(-100.0, 100.0, size=(T - cutoff - 1, N)).astype(np.float32))
        y_pert[cutoff + 1 :] = torch.from_numpy(rng.uniform(-100.0, 100.0, size=(T - cutoff - 1, N)).astype(np.float32))

        use_cuda = torch.cuda.is_available()
        x_gpu = x_base.to("cuda") if use_cuda else None
        y_gpu = y_base.to("cuda") if use_cuda else None

        for name, spec in OP_REGISTRY.items():
            assert isinstance(spec, OpSpec)
            if spec.arity == 1:
                out_base = spec.fn(x_base)
                out_pert = spec.fn(x_pert)
                out_trunc = spec.fn(x_base[: cutoff + 1])
                out_gpu = spec.fn(x_gpu).cpu() if use_cuda else None
            else:
                out_base = spec.fn(x_base, y_base)
                out_pert = spec.fn(x_pert, y_pert)
                out_trunc = spec.fn(x_base[: cutoff + 1], y_base[: cutoff + 1])
                out_gpu = spec.fn(x_gpu, y_gpu).cpu() if use_cuda else None

            assert out_base.shape == (T, N), f"{name} returned wrong shape"
            # Strict causality: <= cutoff bit-for-bit identical under future perturbation & truncation
            assert torch.equal(
                torch.nan_to_num(out_base[: cutoff + 1], nan=-99999.0),
                torch.nan_to_num(out_pert[: cutoff + 1], nan=-99999.0),
            ), f"Look-ahead perturbation failure in op '{name}'"
            assert torch.equal(
                torch.nan_to_num(out_base[: cutoff + 1], nan=-99999.0),
                torch.nan_to_num(out_trunc, nan=-99999.0),
            ), f"Look-ahead truncation failure in op '{name}'"

            if out_gpu is not None:
                torch.testing.assert_close(
                    out_base,
                    out_gpu,
                    rtol=1e-4,
                    atol=1e-5,
                    equal_nan=True,
                )

    def test_polars_panel_roundtrip(self, sample_ashare_daily: pl.DataFrame) -> None:
        sub = sample_ashare_daily.head(200)
        tensors, dates, codes = polars_to_panel_tensors(
            sub, ["adj_close", "volume"], device="cpu", dtype=torch.float64
        )
        assert tensors["adj_close"].shape == (len(dates), len(codes))
        back = panel_tensor_to_polars(tensors["adj_close"], dates, codes, col_name="adj_close_rt")
        joined = sub.select(["date", "code", "adj_close"]).join(back, on=["date", "code"], how="left")
        np.testing.assert_allclose(
            joined["adj_close"].to_numpy(),
            joined["adj_close_rt"].to_numpy(),
            rtol=1e-12,
            atol=1e-12,
        )


# ---------------------------------------------------------------------------
# 4. L2 Microstructure Features (`microstructure.py`)
# ---------------------------------------------------------------------------


class TestMicrostructureFeatures:
    def test_ofi_all_six_cases_and_multilevel(self) -> None:
        # 5 snapshots testing bid up/same/down and ask down/same/up
        bp = np.array([100.0, 100.0, 100.5, 100.0, 100.0])
        bq = np.array([10.0, 15.0, 8.0, 12.0, 12.0])
        ap = np.array([101.0, 101.0, 101.0, 100.5, 101.5])
        aq = np.array([10.0, 7.0, 7.0, 9.0, 20.0])

        ofi = compute_ofi(bp, bq, ap, aq)
        # t=0: 0
        # t=1: B same (+5), A same (-3) -> 5 - (-3) = +8
        # t=2: B up (+8), A same (0) -> +8
        # t=3: B down (-8), A down (+9) -> -8 - 9 = -17
        # t=4: B same (0), A up (-9) -> 0 - (-9) = +9
        expected = np.array([0.0, 8.0, 8.0, -17.0, 9.0])
        np.testing.assert_allclose(ofi, expected, atol=1e-12)

        # Multi-level OFI: levels=1 matches compute_ofi, levels=2 sums both levels
        bid_px = np.column_stack([bp, bp - 1.0])
        bid_qty = np.column_stack([bq, bq * 0.5])
        ask_px = np.column_stack([ap, ap + 1.0])
        ask_qty = np.column_stack([aq, aq * 0.5])

        ofi_1 = compute_multilevel_ofi(bid_px, bid_qty, ask_px, ask_qty, levels=1)
        np.testing.assert_allclose(ofi_1, ofi, atol=1e-12)

        ofi_2 = compute_multilevel_ofi(bid_px, bid_qty, ask_px, ask_qty, levels=2)
        np.testing.assert_allclose(ofi_2, 1.5 * ofi, atol=1e-12)

        ofi_w = compute_multilevel_ofi(
            bid_px, bid_qty, ask_px, ask_qty, levels=2, weights=np.array([1.0, 0.5])
        )
        np.testing.assert_allclose(ofi_w, 1.25 * ofi, atol=1e-12)

    def test_vpin_hand_calculated_and_causal(self) -> None:
        # Bucket volume = 10.0, window = 2
        # Bucket 0: 10 buy -> |10 - 0| = 10
        # Bucket 1: 5 buy + 5 sell -> |5 - 5| = 0  => VPIN_1 = (10 + 0) / 20 = 0.5
        # Bucket 2 & 3: single large 20 sell trade splits into two 10-sell buckets!
        #   VPIN_2 = (0 + 10) / 20 = 0.5
        #   VPIN_3 = (10 + 10) / 20 = 1.0
        trades = cast_polars_schema(
            pl.DataFrame(
                {
                    "ts_ms": [1000, 2000, 3000, 4000, 5000],
                    "price": [100.0] * 5,
                    "qty": [10.0, 5.0, 5.0, 20.0, 3.0],  # last 3.0 is partial bucket (not emitted)
                    "is_buyer_maker": [False, False, True, True, False],
                }
            ),
            CRYPTO_TRADES_SCHEMA,
        )
        res = compute_vpin(trades, bucket_volume=10.0, window=2)
        assert res.height == 4
        assert res["vpin"][0] is None
        np.testing.assert_allclose(res["vpin"][1:].to_numpy(), [0.5, 0.5, 1.0], atol=1e-12)
        np.testing.assert_allclose(res["total_vol"].to_numpy(), [10.0, 10.0, 10.0, 10.0], atol=1e-12)

        # Strict causality: adding future trades does not alter earlier completed buckets
        extra = cast_polars_schema(
            pl.DataFrame(
                {
                    "ts_ms": [6000, 7000],
                    "price": [101.0, 102.0],
                    "qty": [17.0, 10.0],
                    "is_buyer_maker": [False, True],
                }
            ),
            CRYPTO_TRADES_SCHEMA,
        )
        res_ext = compute_vpin(pl.concat([trades, extra]), bucket_volume=10.0, window=2)
        assert_frame_equal(res, res_ext.head(4), check_exact=True, check_dtypes=True)

    def test_depth_skew_and_micro_price(self) -> None:
        b = np.array([[10.0, 20.0, 30.0], [5.0, 5.0, 5.0]])
        a = np.array([[10.0, 10.0, 10.0], [5.0, 5.0, 5.0]])
        skew = compute_depth_skew(b, a, levels=3)
        assert math.isclose(float(skew[0]), math.log(60.0 + 1e-12) - math.log(30.0 + 1e-12), rel_tol=1e-10)
        assert abs(float(skew[1])) < 1e-12

        # Micro-price: heavy bid (30) vs light ask (10) -> 0.75 of the way toward ask
        mp = compute_micro_price(
            np.array([100.0, 100.0, 100.0]),
            np.array([30.0, 10.0, 0.0]),
            np.array([102.0, 102.0, 102.0]),
            np.array([10.0, 10.0, 0.0]),
        )
        np.testing.assert_allclose(mp, [101.5, 101.0, 101.0], atol=1e-12)

    def test_extract_lob_microstructure_features_and_causality(
        self, sample_lob_events: np.ndarray
    ) -> None:
        feat = extract_lob_microstructure_features(
            sample_lob_events,
            tick_size=0.1,
            sample_interval_ms=20,
            n_levels=5,
        )
        expected_cols = [
            "ts_ns",
            "mid_price",
            "spread_bps",
            "micro_price",
            "ofi_1",
            "ofi_5",
            "depth_skew_10",
            "trade_imbalance",
        ]
        assert feat.columns == expected_cols
        assert feat.height == 5  # 1000ms, 1020ms, 1040ms, 1060ms, 1080ms

        # At t=1000ms: best bid 10000*0.1=1000.0 (qty 10), best ask 10001*0.1=1000.1 (qty 10)
        assert math.isclose(feat["mid_price"][0], 1000.05, rel_tol=1e-12)
        assert math.isclose(feat["micro_price"][0], 1000.05, rel_tol=1e-12)
        assert math.isclose(feat["spread_bps"][0], (0.1 / 1000.05) * 1e4, rel_tol=1e-10)
        assert feat["ofi_1"][0] == 0.0
        assert feat["trade_imbalance"][0] == 0.0

        # At t=1020ms: +5 bid add at 10000, then seller hits bid for 8 -> bid qty 10+5-8=7, trade_imb=-1.0
        assert math.isclose(feat["trade_imbalance"][1], -1.0, rel_tol=1e-12)
        assert math.isclose(feat["ofi_1"][1], -3.0, rel_tol=1e-12)

        # Strict causality: perturbing/truncating events after t=1040ms leaves <=1040ms identical
        cutoff_ns = 1_040_000_000
        trunc_events = sample_lob_events[sample_lob_events["ts_ns"] <= cutoff_ns]
        feat_trunc = extract_lob_microstructure_features(
            trunc_events,
            tick_size=0.1,
            sample_interval_ms=20,
            n_levels=5,
        )
        assert_frame_equal(
            feat.filter(pl.col("ts_ns") <= cutoff_ns),
            feat_trunc,
            check_exact=True,
            check_dtypes=True,
        )

        # Perturb future events after cutoff_ns
        pert_events = sample_lob_events.copy()
        future_mask = pert_events["ts_ns"] > cutoff_ns
        pert_events["qty"][future_mask] = 999.0
        pert_events["price_tick"][future_mask] = 10050
        feat_pert = extract_lob_microstructure_features(
            pert_events,
            tick_size=0.1,
            sample_interval_ms=20,
            n_levels=5,
        )
        assert_frame_equal(
            feat.filter(pl.col("ts_ns") <= cutoff_ns),
            feat_pert.filter(pl.col("ts_ns") <= cutoff_ns),
            check_exact=True,
            check_dtypes=True,
        )

"""Independent adversarial acceptance test suite for Wave 3 (Tasks W3-M3b & W3-M5b).

Covers:
1. RL Alpha Mining (`alphalob.mining`):
   - >= 500 random masked rollouts across diverse (max_expr_len, max_depth) bounds
     with independent RPN parser checking 0 syntax errors, 0 stack underflows,
     0 depth violations, and 100% evaluability.
   - Hand-calculated compound RPN evaluation (pure NumPy reference, < 1e-6) and
     bit-for-bit future-data perturbation causality (tensor & Polars).
   - Strict `n_trials` accounting, orthogonal dedup (|corr| = 0.85 > 0.70 rejected),
     exact Holm-Bonferroni & Deflated Sharpe Ratio checks.
   - Test-period lock (`PermissionError` in `mine_factors` & `evaluate_on_split`).
   - Strictly frozen weights during OOS evaluation (`val` & `test`).
2. A-Share Event Backtest & CNE Style Attribution (`alphalob.backtest`, `alphalob.analytics`):
   - Strict `t -> t+1` VWAP execution and bit-for-bit future-data perturbation.
   - Microstructure rules: T+1, one-word limit-up/down, suspension freeze at prior
     mark price, 5% liquidity cap with split `adj_factor != 1.0` unit consistency.
   - Exact daily NAV/cash conservation, buy-and-hold zero-cost exactness, 30 bps
     round-trip reconciliation, and cost sensitivity monotonicity (10/30/50 bps).
   - CNE style exposure causality, Barra exact additive identity (< 1e-10/day),
     strict `t-1` exposure timing proof, and explicit disclosure string.
   - IC decay, 5-quintile monotonicity, and `run_full_backtest_and_attribution`.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Sequence

import numpy as np
import polars as pl
import pytest
from scipy import stats as scipy_stats
import torch
import yaml

from alphalob.analytics.barra import (
    BARRA_DISCLOSURE,
    STYLE_FACTORS,
    build_cne_style_exposures,
    run_barra_attribution,
)
from alphalob.analytics.ic import (
    compute_ic_decay,
    compute_ic_series,
    compute_quantile_backtest,
    summarize_ic,
)
from alphalob.backtest.ashare_bt import AShareBacktester, run_cost_sensitivity
from alphalob.backtest.attribution import run_full_backtest_and_attribution
from alphalob.factors.ops import OP_REGISTRY, polars_to_panel_tensors
from alphalob.mining.pool import AlphaFactorPool, cross_sectional_standardize_tensor
from alphalob.mining.ppo import mine_factors
from alphalob.mining.rl_env import END_TOKEN, RPNExpressionEnv, evaluate_rpn_tokens
from alphalob.mining.stats import (
    compute_tensor_rankic,
    deflated_sharpe_ratio,
    holm_bonferroni_adjust,
)
from alphalob.portfolio.costs import compute_detailed_ashare_cost
from alphalob.schema import (
    ASHARE_DAILY_SCHEMA,
    ASHARE_UNIVERSE_SCHEMA,
    PORTFOLIO_WEIGHT_SCHEMA,
    cast_polars_schema,
    validate_polars_schema,
)


# ---------------------------------------------------------------------------
# Independent Reference Helpers (No Production Logic Reused)
# ---------------------------------------------------------------------------


def _independent_parse_rpn(
    tokens: Sequence[str],
    feature_names: set[str],
    op_arities: dict[str, int],
) -> tuple[int, int]:
    """Independently parse RPN tokens; return (final_stack_size, ast_depth).

    Raises AssertionError on any stack underflow or unknown token.
    """
    depth_stack: list[int] = []
    for tok in tokens:
        assert tok != END_TOKEN, "END_TOKEN must not appear inside decoded expression"
        if tok in feature_names:
            depth_stack.append(1)
        elif tok in op_arities:
            arity = op_arities[tok]
            assert len(depth_stack) >= arity, (
                f"Stack underflow at op={tok!r} (arity={arity}, stack={len(depth_stack)}) "
                f"in expr={tokens!r}"
            )
            popped = depth_stack[-arity:]
            del depth_stack[-arity:]
            depth_stack.append(1 + max(popped))
        else:
            raise AssertionError(f"Unknown token {tok!r} in expr={tokens!r}")
    assert len(depth_stack) == 1, f"Syntax error: final stack size={len(depth_stack)} for {tokens!r}"
    return len(depth_stack), depth_stack[0]


def _np_cs_rank(x: np.ndarray) -> np.ndarray:
    """Pure NumPy/SciPy reference for per-row cross-sectional percentile rank in [-0.5, 0.5]."""
    T, N = x.shape
    out = np.full((T, N), np.nan, dtype=np.float64)
    for t in range(T):
        mask = np.isfinite(x[t])
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        if cnt == 1:
            out[t, mask] = 0.0
        else:
            r = scipy_stats.rankdata(x[t, mask], method="average") - 1.0
            out[t, mask] = r / (cnt - 1.0) - 0.5
    return out


def _np_ts_mean(x: np.ndarray, d: int) -> np.ndarray:
    T, N = x.shape
    out = np.full((T, N), np.nan, dtype=np.float64)
    for t in range(d - 1, T):
        win = x[t - d + 1 : t + 1]
        for j in range(N):
            vals = win[:, j]
            vals = vals[~np.isnan(vals)]
            if vals.size > 0:
                out[t, j] = np.mean(vals)
    return out


def _np_ts_max(x: np.ndarray, d: int) -> np.ndarray:
    T, N = x.shape
    out = np.full((T, N), np.nan, dtype=np.float64)
    for t in range(d - 1, T):
        win = x[t - d + 1 : t + 1]
        for j in range(N):
            vals = win[:, j]
            vals = vals[~np.isnan(vals)]
            if vals.size > 0:
                out[t, j] = np.max(vals)
    return out


def _np_ts_min(x: np.ndarray, d: int) -> np.ndarray:
    T, N = x.shape
    out = np.full((T, N), np.nan, dtype=np.float64)
    for t in range(d - 1, T):
        win = x[t - d + 1 : t + 1]
        for j in range(N):
            vals = win[:, j]
            vals = vals[~np.isnan(vals)]
            if vals.size > 0:
                out[t, j] = np.min(vals)
    return out


def _np_ts_corr(x: np.ndarray, y: np.ndarray, d: int) -> np.ndarray:
    T, N = x.shape
    out = np.full((T, N), np.nan, dtype=np.float64)
    for t in range(d - 1, T):
        for j in range(N):
            wx = x[t - d + 1 : t + 1, j]
            wy = y[t - d + 1 : t + 1, j]
            m = (~np.isnan(wx)) & (~np.isnan(wy))
            if m.sum() < 2:
                continue
            dx = wx[m] - np.mean(wx[m])
            dy = wy[m] - np.mean(wy[m])
            denom = np.sqrt(np.sum(dx * dx) * np.sum(dy * dy))
            if denom > 1e-12:
                out[t, j] = np.clip(np.sum(dx * dy) / denom, -1.0, 1.0)
    return out


def _np_ts_rank(x: np.ndarray, d: int) -> np.ndarray:
    T, N = x.shape
    out = np.full((T, N), np.nan, dtype=np.float64)
    for t in range(d - 1, T):
        for j in range(N):
            cur = x[t, j]
            if np.isnan(cur):
                continue
            win = x[t - d + 1 : t + 1, j]
            vals = win[~np.isnan(win)]
            cnt = vals.size
            if cnt == 1:
                out[t, j] = 0.5
            else:
                lt = np.sum(vals < cur)
                eq = np.sum(vals == cur)
                out[t, j] = (lt + 0.5 * (eq - 1.0)) / (cnt - 1.0)
    return out


def _np_safe_div(x: np.ndarray, y: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    denom = np.where(np.abs(y) < eps, np.where(y >= 0.0, eps, -eps), y)
    return x / denom


def _make_daily_panel(
    n_days: int = 12,
    codes: tuple[str, ...] = ("sh.600001", "sh.600002", "sz.000001"),
    base_prices: dict[str, float] | None = None,
    daily_amount: float = 5e8,
    overrides: dict[tuple[int, str], dict] | None = None,
    start_date: dt.date = dt.date(2023, 2, 1),
) -> tuple[pl.DataFrame, pl.DataFrame, list[dt.date]]:
    """Construct an independent deterministic ASHARE_DAILY_SCHEMA + universe panel."""
    dates: list[dt.date] = []
    cur = start_date
    while len(dates) < n_days:
        if cur.weekday() < 5:
            dates.append(cur)
        cur += dt.timedelta(days=1)

    base_prices = base_prices or {c: 10.0 + 2.0 * i for i, c in enumerate(codes)}
    overrides = overrides or {}
    industries = ["Bank", "Tech", "Consumer", "Pharma", "Industrial"]

    rows: list[dict] = []
    uni_rows: list[dict] = []
    for d_idx, d in enumerate(dates):
        for s_idx, code in enumerate(codes):
            px = base_prices[code] * (1.0 + 0.005 * d_idx + 0.001 * s_idx)
            row = {
                "date": d,
                "code": code,
                "open": px,
                "high": px * 1.015,
                "low": px * 0.985,
                "close": px,
                "pre_close": px,
                "vwap": px,
                "adj_factor": 1.0,
                "adj_open": px,
                "adj_high": px * 1.015,
                "adj_low": px * 0.985,
                "adj_close": px,
                "adj_vwap": px,
                "volume": daily_amount / px,
                "amount": daily_amount,
                "turn": 0.015 + 0.002 * s_idx,
                "float_mktcap": (1e10) * (1.0 + 0.3 * s_idx),
                "pe_ttm": 12.0 + 3.0 * s_idx,
                "pb_mrq": 1.5 + 0.4 * s_idx,
                "industry": industries[s_idx % len(industries)],
                "is_st": False,
                "is_suspended": False,
                "is_limit_up": False,
                "is_limit_down": False,
                "is_one_word_up": False,
                "is_one_word_down": False,
                "is_anomaly": False,
            }
            ov = overrides.get((d_idx, code))
            if ov:
                row.update(ov)
            rows.append(row)
            uni_rows.append(
                {
                    "date": d,
                    "code": code,
                    "in_hs300": True,
                    "in_zz500": False,
                    "bench_weight": 1.0 / len(codes),
                }
            )

    daily_df = cast_polars_schema(pl.DataFrame(rows), ASHARE_DAILY_SCHEMA)
    uni_df = cast_polars_schema(pl.DataFrame(uni_rows), ASHARE_UNIVERSE_SCHEMA)
    return daily_df, uni_df, dates


# ===========================================================================
# PART 1: RL ALPHA MINING (alphalob.mining)
# ===========================================================================


def test_rpn_grammar_mask_stress_650_random_rollouts() -> None:
    """Stress-test >= 500 random masked rollouts across diverse (max_expr_len, max_depth) configs."""
    rng = np.random.default_rng(202603)
    T, N = 30, 12
    feat_names = ["f_ret", "f_vol", "f_turn", "f_mom", "f_val"]
    feat_tensors: dict[str, torch.Tensor] = {}
    for k in feat_names:
        arr = rng.normal(0.0, 1.0, size=(T, N)).astype(np.float32)
        arr[0, 0] = np.nan
        arr[5, 3:5] = np.nan
        feat_tensors[k] = torch.tensor(arr)

    op_arities = {name: spec.arity for name, spec in OP_REGISTRY.items()}
    feat_set = set(feat_names)

    configs: list[tuple[int, int, list[str] | None, int]] = [
        (15, 5, None, 250),  # Full OP_REGISTRY default config
        (3, 2, None, 80),  # Tight edge length 3
        (5, 3, None, 80),  # Tight edge length 5
        (1, 1, None, 30),  # Minimal length=1, depth=1
        (3, 1, None, 30),  # Depth=1 forces single leaf
        (15, 2, None, 60),  # Wide-shallow edge
        (9, 4, ["add", "sub", "mul", "div", "greater", "less", "ts_corr_5"], 60),  # Binary-only
        (7, 4, ["abs", "log", "sign", "cs_rank", "ts_mean_5", "ref_5"], 60),  # Unary-only
    ]

    total_rollouts = 0
    for max_len, max_depth, ops, n_runs in configs:
        env = RPNExpressionEnv(
            feature_names=feat_names,
            op_names=ops,
            max_expr_len=max_len,
            max_depth=max_depth,
        )
        for _ in range(n_runs):
            env.reset()
            steps = 0
            while not env.done:
                mask = env.get_valid_action_mask()
                valid_ids = np.flatnonzero(mask)
                assert valid_ids.size > 0, (
                    f"Dead-end mask at prefix={env.decode_tokens(env.token_ids)} "
                    f"for (max_len={max_len}, max_depth={max_depth})"
                )
                act = int(rng.choice(valid_ids))
                _, done, info = env.step(act)
                steps += 1
                assert steps <= max_len + 1
                if done:
                    expr = tuple(info["expr_rpn"])
            assert 1 <= len(expr) <= max_len
            stack_sz, ast_depth = _independent_parse_rpn(expr, feat_set, op_arities)
            assert stack_sz == 1
            assert ast_depth <= max_depth, (
                f"Depth violation: depth={ast_depth} > max_depth={max_depth} for {expr}"
            )
            # 100% evaluable
            val, expr_str = evaluate_rpn_tokens(expr, feat_tensors)
            assert val.shape == (T, N)
            assert isinstance(expr_str, str) and len(expr_str) > 0
            total_rollouts += 1

    assert total_rollouts == 650 >= 500

    # Adversarial check: attempting an illegal action MUST raise ValueError
    env_chk = RPNExpressionEnv(feature_names=feat_names, op_names=["add", "abs"], max_expr_len=5, max_depth=3)
    env_chk.reset()
    with pytest.raises(ValueError):
        env_chk.step(END_TOKEN)  # Empty expression cannot terminate
    with pytest.raises(ValueError):
        env_chk.step("add")  # Binary op on empty stack must be rejected


def test_hand_calculated_rpn_evaluation_and_causality() -> None:
    """Independently hand-calculate 4 compound RPN expressions (< 1e-6) + future-data perturbation."""
    rng = np.random.default_rng(31415)
    T, N = 22, 9
    a_np = rng.normal(1.0, 2.0, size=(T, N))
    b_np = rng.normal(-0.5, 1.5, size=(T, N))
    c_np = rng.normal(0.0, 1.0, size=(T, N))
    # Inject realistic NaNs and ties
    a_np[2, 1] = np.nan
    b_np[7, 4] = np.nan
    c_np[10, 2:5] = 0.42  # cross-sectional ties

    feats = {
        "a": torch.tensor(a_np, dtype=torch.float64),
        "b": torch.tensor(b_np, dtype=torch.float64),
        "c": torch.tensor(c_np, dtype=torch.float64),
    }

    # 1. Compound: binary + rolling mean + cross-sectional rank + binary mul
    expr1 = ("a", "b", "sub", "ts_mean_5", "c", "cs_rank", "mul")
    got1, _ = evaluate_rpn_tokens(expr1, feats)
    ref1 = _np_ts_mean(a_np - b_np, 5) * _np_cs_rank(c_np)
    np.testing.assert_allclose(got1.numpy(), ref1, atol=1e-10, rtol=1e-10, equal_nan=True)

    # 2. Compound: rolling corr + delta + add + abs + signed log
    expr2 = ("a", "b", "ts_corr_5", "c", "delta_5", "add", "abs", "log")
    got2, _ = evaluate_rpn_tokens(expr2, feats)
    c_ref5 = np.full_like(c_np, np.nan)
    c_ref5[5:] = c_np[:-5]
    inner2 = np.abs(_np_ts_corr(a_np, b_np, 5) + (c_np - c_ref5))
    ref2 = np.sign(inner2) * np.log1p(np.abs(inner2))
    np.testing.assert_allclose(got2.numpy(), ref2, atol=1e-10, rtol=1e-10, equal_nan=True)

    # 3. Compound: rolling max / rolling min -> cs_rank
    expr3 = ("a", "ts_max_5", "b", "ts_min_5", "div", "cs_rank")
    got3, _ = evaluate_rpn_tokens(expr3, feats)
    ref3 = _np_cs_rank(_np_safe_div(_np_ts_max(a_np, 5), _np_ts_min(b_np, 5)))
    np.testing.assert_allclose(got3.numpy(), ref3, atol=1e-10, rtol=1e-10, equal_nan=True)

    # 4. Compound: ref_5 + greater + ts_rank_5 + sub
    expr4 = ("a", "ref_5", "b", "greater", "ts_rank_5", "c", "sub")
    got4, _ = evaluate_rpn_tokens(expr4, feats)
    a_ref5 = np.full_like(a_np, np.nan)
    a_ref5[5:] = a_np[:-5]
    # Note: torch.maximum propagates NaN (matches np.maximum)
    ref4 = _np_ts_rank(np.maximum(a_ref5, b_np), 5) - c_np
    np.testing.assert_allclose(got4.numpy(), ref4, atol=1e-10, rtol=1e-10, equal_nan=True)

    # Future-data perturbation test on tensor evaluation (bit-for-bit <= t_cut)
    t_cut = 13
    feats_pert = {}
    for k, ten in feats.items():
        cloned = ten.clone()
        cloned[t_cut + 1 :] = torch.tensor(rng.normal(1e5, 1e4, size=(T - t_cut - 1, N)), dtype=torch.float64)
        cloned[t_cut + 2, :3] = float("nan")
        feats_pert[k] = cloned

    for expr in (expr1, expr2, expr3, expr4):
        raw_orig, _ = evaluate_rpn_tokens(expr, feats)
        raw_pert, _ = evaluate_rpn_tokens(expr, feats_pert)
        assert torch.allclose(raw_orig[: t_cut + 1], raw_pert[: t_cut + 1], atol=0.0, rtol=0.0, equal_nan=True)
        std_orig = cross_sectional_standardize_tensor(raw_orig)
        std_pert = cross_sectional_standardize_tensor(raw_pert)
        assert torch.allclose(std_orig[: t_cut + 1], std_pert[: t_cut + 1], atol=0.0, rtol=0.0, equal_nan=True)

    # Future-data perturbation on compute_pool_features_polars (including adding a new IPO stock after t_cut!)
    dates = [dt.date(2022, 6, 1) + dt.timedelta(days=i) for i in range(T)]
    codes = [f"sh.600{j:03d}" for j in range(N)]
    rows = []
    for t_i, d in enumerate(dates):
        for n_j, code in enumerate(codes):
            rows.append(
                {
                    "date": d,
                    "code": code,
                    "a": float(a_np[t_i, n_j]),
                    "b": float(b_np[t_i, n_j]),
                    "c": float(c_np[t_i, n_j]),
                    "label": float(0.7 * a_np[t_i, n_j] - 0.5 * b_np[t_i, n_j] + 0.3 * c_np[t_i, n_j]),
                }
            )
    panel_df = pl.DataFrame(rows)
    pt_tensors, _, _ = polars_to_panel_tensors(panel_df, ["a", "b", "c", "label"])
    pool = AlphaFactorPool(capacity=4, max_corr_threshold=0.70)
    for expr in (expr1, expr3, expr4):
        raw_t, s = evaluate_rpn_tokens(expr, {k: pt_tensors[k] for k in ("a", "b", "c")})
        pool.try_add(expr, s, raw_t, pt_tensors["label"])
    assert len(pool) >= 2

    cut_date = dates[t_cut]
    pert_panel = panel_df.with_columns(
        [
            pl.when(pl.col("date") > cut_date).then(pl.col("a") * -50.0 + 999.0).otherwise(pl.col("a")).alias("a"),
            pl.when(pl.col("date") > cut_date).then(pl.col("b") * 77.0 - 500.0).otherwise(pl.col("b")).alias("b"),
            pl.when(pl.col("date") > cut_date).then(pl.col("c") * 13.0 + 25.0).otherwise(pl.col("c")).alias("c"),
        ]
    )
    # Also append a brand-new stock appearing strictly after cut_date
    ipo_rows = [
        {"date": d, "code": "sz.300999", "a": 50.0, "b": -10.0, "c": 3.0, "label": 0.1}
        for d in dates[t_cut + 1 :]
    ]
    pert_panel = pl.concat([pert_panel, pl.DataFrame(ipo_rows)], how="vertical")

    res_orig = pool.compute_pool_features_polars(panel_df, ["a", "b", "c"])
    res_pert = pool.compute_pool_features_polars(pert_panel, ["a", "b", "c"])

    orig_le = res_orig.filter(pl.col("date") <= cut_date).sort(["date", "code"])
    pert_le = res_pert.filter(pl.col("date") <= cut_date).sort(["date", "code"])
    assert orig_le.height == pert_le.height
    for i in range(len(pool)):
        col = f"rl_factor_{i}"
        np.testing.assert_allclose(
            orig_le[col].fill_null(float("nan")).to_numpy(),
            pert_le[col].fill_null(float("nan")).to_numpy(),
            atol=0.0,
            rtol=0.0,
            equal_nan=True,
        )


def test_ntrials_honesty_orthogonal_dedup_and_multiple_testing() -> None:
    """Verify strict n_trials monotonicity, |corr|=0.85 dedup, Holm-Bonferroni & DSR math."""
    rng = np.random.default_rng(707)
    T, N = 80, 40

    # Construct exact cross-sectionally orthonormal factors z1, z2, z3
    raw1 = rng.normal(size=(T, N))
    raw2 = rng.normal(size=(T, N))
    raw3 = rng.normal(size=(T, N))
    z1 = np.empty((T, N), dtype=np.float64)
    z2 = np.empty((T, N), dtype=np.float64)
    z3 = np.empty((T, N), dtype=np.float64)
    for t in range(T):
        u1 = raw1[t] - raw1[t].mean()
        u1 /= np.linalg.norm(u1)
        u2 = raw2[t] - raw2[t].mean()
        u2 -= np.dot(u2, u1) * u1
        u2 /= np.linalg.norm(u2)
        u3 = raw3[t] - raw3[t].mean()
        u3 -= np.dot(u3, u1) * u1 + np.dot(u3, u2) * u2
        u3 /= np.linalg.norm(u3)
        z1[t], z2[t], z3[t] = u1, u2, u3

    # Exact daily cross-sectional correlation = +0.85 and -0.85 with z1
    rho = 0.85
    z1_corr_pos = rho * z1 + np.sqrt(1.0 - rho**2) * z2
    z1_corr_neg = -rho * z1 + np.sqrt(1.0 - rho**2) * z2
    label = 0.6 * z1 + 0.5 * z2 + 0.4 * z3 + 0.6 * rng.normal(size=(T, N)) / np.sqrt(N)

    t_z1 = torch.tensor(z1, dtype=torch.float64)
    t_z2 = torch.tensor(z2, dtype=torch.float64)
    t_z3 = torch.tensor(z3, dtype=torch.float64)
    t_corr_pos = torch.tensor(z1_corr_pos, dtype=torch.float64)
    t_corr_neg = torch.tensor(z1_corr_neg, dtype=torch.float64)
    t_lbl = torch.tensor(label, dtype=torch.float64)

    pool = AlphaFactorPool(capacity=2, max_corr_threshold=0.70, ridge_alpha=1.0)
    expected_trials = 0

    def _check_trial(res: dict) -> None:
        nonlocal expected_trials
        expected_trials += 1
        assert pool.n_trials == expected_trials
        assert res["n_trials"] == expected_trials

    # 1. Accept z1
    r = pool.try_add(("z1",), "z1", t_z1, t_lbl)
    _check_trial(r)
    assert r["accepted"] is True

    # 2. Reject exact duplicate
    r = pool.try_add(("z1",), "z1", t_z1, t_lbl)
    _check_trial(r)
    assert r["accepted"] is False and r["reason"] == "duplicate"

    # 3. Reject +0.85 correlated candidate
    r = pool.try_add(("z1_corr_pos",), "z1_corr_pos", t_corr_pos, t_lbl)
    _check_trial(r)
    assert r["accepted"] is False and r["reason"] == "high_correlation"
    assert abs(r["max_corr"] - 0.85) < 1e-6

    # 4. Reject -0.85 correlated candidate
    r = pool.try_add(("z1_corr_neg",), "z1_corr_neg", t_corr_neg, t_lbl)
    _check_trial(r)
    assert r["accepted"] is False and r["reason"] == "high_correlation"
    assert abs(r["max_corr"] - 0.85) < 1e-6

    # 5. Reject constant, all-NaN, and all-inf candidates
    for name, bad_t in [
        ("const", torch.full((T, N), 7.0, dtype=torch.float64)),
        ("nan", torch.full((T, N), float("nan"), dtype=torch.float64)),
        ("inf", torch.full((T, N), float("inf"), dtype=torch.float64)),
    ]:
        r = pool.try_add((name,), name, bad_t, t_lbl)
        _check_trial(r)
        assert r["accepted"] is False and r["reason"] == "invalid_or_constant"

    # 6. Accept orthogonal z2 (corr == 0.0 <= 0.70)
    r = pool.try_add(("z2",), "z2", t_z2, t_lbl)
    _check_trial(r)
    assert r["accepted"] is True
    assert len(pool) == 2
    assert all(f.max_pool_corr <= 0.70 for f in pool.factors)

    # 7. Pool full: reject weaker orthogonal noise (still increments n_trials!)
    weak_noise = torch.tensor(rng.normal(size=(T, N)), dtype=torch.float64)
    r = pool.try_add(("weak_noise",), "weak_noise", weak_noise, t_lbl)
    _check_trial(r)
    assert r["accepted"] is False

    # 8. Ensure n_trials never decreases on to_polars or evaluate_on_split
    df_pool = pool.to_polars()
    assert pool.n_trials == expected_trials
    assert all(v == expected_trials for v in df_pool["n_trials"].to_list())
    pool.evaluate_on_split({"z1": t_z1, "z2": t_z2, "z3": t_z3}, t_lbl, split="val")
    assert pool.n_trials == expected_trials

    # 9. Independent Holm-Bonferroni step-down check
    raw_ps = np.array([0.015, 0.0004, 0.002, 0.0019, 0.25], dtype=np.float64)
    M = 200
    got_holm = holm_bonferroni_adjust(raw_ps, n_total_trials=M)
    # Reference step-down implementation
    order = np.argsort(raw_ps, kind="mergesort")
    ref_sorted = np.empty_like(raw_ps)
    running_max = 0.0
    for k, idx in enumerate(order):
        val = (M - k) * raw_ps[idx]
        running_max = max(running_max, val)
        ref_sorted[k] = min(1.0, running_max)
    ref_holm = np.empty_like(raw_ps)
    ref_holm[order] = ref_sorted
    np.testing.assert_allclose(got_holm, ref_holm, atol=1e-14, rtol=1e-14)
    assert np.all((got_holm >= 0.0) & (got_holm <= 1.0))
    # Must raise ValueError if n_total_trials < len(p_values)
    with pytest.raises(ValueError):
        holm_bonferroni_adjust(raw_ps, n_total_trials=len(raw_ps) - 1)

    # 10. Independent Deflated Sharpe Ratio check & monotonicity in n_trials
    rets = rng.normal(loc=0.05, scale=0.35, size=250)
    trial_grid = [1, 2, 5, 20, 100, 1000, 10000]
    dsr_probs = []
    sr0s = []
    for n_tr in trial_grid:
        d = deflated_sharpe_ratio(rets, n_trials=n_tr, sr_benchmark=0.0, annualization=252.0)
        assert 0.0 <= d["dsr_prob"] <= 1.0
        dsr_probs.append(d["dsr_prob"])
        sr0s.append(d["sr_0"])

        # Exact independent formula verification
        sr_obs = float(np.mean(rets) / np.std(rets, ddof=1))
        skew = float(scipy_stats.skew(rets, bias=False))
        kurt = float(scipy_stats.kurtosis(rets, fisher=False, bias=False))
        if n_tr == 1:
            sr0_ref = 0.0
        else:
            q1 = scipy_stats.norm.ppf(1.0 - 1.0 / n_tr)
            q2 = scipy_stats.norm.ppf(1.0 - 1.0 / (n_tr * np.e))
            sr0_ref = np.sqrt(1.0 / (len(rets) - 1)) * ((1.0 - np.euler_gamma) * q1 + np.euler_gamma * q2)
        se_ref = np.sqrt((1.0 - skew * sr_obs + 0.25 * (kurt - 1.0) * sr_obs**2) / (len(rets) - 1))
        prob_ref = float(scipy_stats.norm.cdf((sr_obs - sr0_ref) / se_ref))
        assert d["dsr_prob"] == pytest.approx(prob_ref, abs=1e-12)

    # Strictly increasing hurdle SR_0 and monotonically non-increasing DSR probability
    for i in range(len(trial_grid) - 1):
        assert sr0s[i] < sr0s[i + 1]
        assert dsr_probs[i] >= dsr_probs[i + 1]
    assert dsr_probs[0] > dsr_probs[-1]


def test_mining_test_period_lock_and_frozen_oos_weights() -> None:
    """Verify hard PermissionError test-period locks and bit-for-bit frozen weights on OOS."""
    rng = np.random.default_rng(999)
    T, N = 30, 15
    f1 = torch.tensor(rng.normal(size=(T, N)), dtype=torch.float32)
    f2 = torch.tensor(rng.normal(size=(T, N)), dtype=torch.float32)
    lbl = 0.6 * f1 - 0.5 * f2 + 0.4 * torch.tensor(rng.normal(size=(T, N)), dtype=torch.float32)
    feats = {"f1": f1, "f2": f2}

    # 1. Test-period lock in mine_factors across date types (date, str, np.datetime64, pl.Series)
    ok_train_dates = [dt.date(2022, 1, 3) + dt.timedelta(days=i) for i in range(T)]
    leak_boundary_date = ok_train_dates[:-1] + [dt.date(2024, 1, 1)]
    leak_str_date = [d.isoformat() for d in ok_train_dates[:-1]] + ["2024-01-01"]
    leak_np_date = np.array(leak_str_date, dtype="datetime64[D]")
    leak_pl_series = pl.Series("date", leak_boundary_date)

    fast_cfg = {"total_updates": 1, "batch_episodes": 2, "pool_capacity": 3}
    for bad_train in (leak_boundary_date, leak_str_date, leak_np_date, leak_pl_series):
        with pytest.raises(PermissionError):
            mine_factors(feats, lbl, train_dates=bad_train, cfg=fast_cfg)

    # Leak in val_dates MUST raise PermissionError even when train_dates are clean
    with pytest.raises(PermissionError):
        mine_factors(
            feats,
            lbl,
            val_features=feats,
            val_label=lbl,
            train_dates=ok_train_dates,
            val_dates=leak_boundary_date,
            cfg=fast_cfg,
        )
    with pytest.raises(PermissionError):
        mine_factors(
            feats,
            lbl,
            train_dates=ok_train_dates,
            val_dates=["2024-02-01"],
            cfg=fast_cfg,
        )

    # 2. Test-period lock in pool.evaluate_on_split & bit-for-bit frozen weights check
    pool = AlphaFactorPool(capacity=4, max_corr_threshold=0.70)
    pool.try_add(("f1",), "f1", f1, lbl)
    pool.try_add(("f2",), "f2", f2, lbl)
    assert len(pool) == 2

    frozen_weights_before = [f.weight for f in pool.factors]
    assert all(w != 0.0 for w in frozen_weights_before)

    with pytest.raises(PermissionError):
        pool.evaluate_on_split(feats, lbl, split="test", allow_test=False)
    with pytest.raises(PermissionError):
        pool.evaluate_on_split(feats, lbl, split="test")
    with pytest.raises(PermissionError):
        pool.evaluate_on_split(feats, lbl, split="TEST", allow_test=False)

    # Evaluate on adversarial INVERTED label (-lbl): if weights refitted, signs would flip!
    val_res = pool.evaluate_on_split(feats, -lbl, split="val", allow_test=False)
    assert [f.weight for f in pool.factors] == frozen_weights_before  # bit-for-bit identical
    assert val_res["oos_mean_rankic"] < -0.3  # Frozen weights produce negative IC on inverted label

    test_res = pool.evaluate_on_split(feats, -lbl, split="test", allow_test=True)
    assert [f.weight for f in pool.factors] == frozen_weights_before  # bit-for-bit identical
    assert test_res["oos_mean_rankic"] < -0.3


# ===========================================================================
# PART 2: A-SHARE EVENT BACKTEST & CNE STYLE ATTRIBUTION
# ===========================================================================


def test_backtest_strict_t_plus_1_and_zero_lookahead_perturbation() -> None:
    """Verify target weight change on day t only executes at t+1 adj_vwap & zero look-ahead <= t."""
    n_days = 15
    codes = ("sh.600001", "sh.600002", "sz.000001")
    # Make adj_vwap intentionally distinct from adj_close on day 6 (t+1 for t=5)
    overrides = {
        (6, "sh.600001"): {"vwap": 10.0, "adj_vwap": 10.0, "close": 11.0, "adj_close": 11.0},
        (6, "sh.600002"): {"vwap": 20.0, "adj_vwap": 20.0, "close": 18.0, "adj_close": 18.0},
    }
    daily_df, uni_df, dates = _make_daily_panel(n_days=n_days, codes=codes, overrides=overrides)

    # Baseline target weights: 100% sh.600001 on all signal days 0..13
    base_w_rows = []
    for d in dates[:-1]:
        base_w_rows.append({"date": d, "code": "sh.600001", "weight": 1.0})
        base_w_rows.append({"date": d, "code": "sh.600002", "weight": 0.0})
    w_base = pl.DataFrame(base_w_rows)

    # Variant: flip target weight on day t = dates[5] to 100% sh.600002
    t_change = dates[5]
    w_changed = w_base.with_columns(
        pl.when((pl.col("date") == t_change) & (pl.col("code") == "sh.600001"))
        .then(0.0)
        .when((pl.col("date") == t_change) & (pl.col("code") == "sh.600002"))
        .then(1.0)
        .otherwise(pl.col("weight"))
        .alias("weight")
    )

    bt = AShareBacktester(cost_bps_two_side=0.0, initial_capital=1e7)
    eq_base, _, _ = bt.run(w_base, daily_df, uni_df)
    eq_chg, _, _ = bt.run(w_changed, daily_df, uni_df)

    # Rows <= t_change (INCLUDING t_change itself!) must be bit-for-bit identical
    pre_base = eq_base.filter(pl.col("date") <= t_change)
    pre_chg = eq_chg.filter(pl.col("date") <= t_change)
    assert pre_base.height == 5  # dates[1]..dates[5]
    for col in ("nav", "cash", "holdings_value", "port_ret", "turnover", "cost_drag"):
        np.testing.assert_array_equal(pre_base[col].to_numpy(), pre_chg[col].to_numpy())

    # On day t+1 = dates[6], the trade executes at adj_vwap (sh.600001 sold at 10.0, sh.600002 bought at 20.0 -> marked at 18.0)
    row_t1_base = eq_base.filter(pl.col("date") == dates[6])
    row_t1_chg = eq_chg.filter(pl.col("date") == dates[6])
    assert float(row_t1_chg["sell_notional"][0]) > 0.0
    assert float(row_t1_chg["buy_notional"][0]) > 0.0
    # Base stayed in sh.600001 (adj_close=11 vs adj_vwap=10); changed moved to sh.600002 (adj_close=18 vs adj_vwap=20)
    # Exact check: nav_chg(d6) / nav_base(d6) == (18/20) / (11/10) = 9/11
    ratio = float(row_t1_chg["nav"][0]) / float(row_t1_base["nav"][0])
    assert ratio == pytest.approx((18.0 / 20.0) / (11.0 / 10.0), rel=1e-9)

    # Full future-data perturbation strictly AFTER cutoff date t_cut = dates[7]
    t_cut = dates[7]
    daily_pert = daily_df.with_columns(
        [
            pl.when(pl.col("date") > t_cut).then(pl.col("adj_close") * 4.5).otherwise(pl.col("adj_close")).alias("adj_close"),
            pl.when(pl.col("date") > t_cut).then(pl.col("adj_vwap") * 3.1).otherwise(pl.col("adj_vwap")).alias("adj_vwap"),
            pl.when(pl.col("date") > t_cut).then(pl.col("volume") * 0.01).otherwise(pl.col("volume")).alias("volume"),
            pl.when(pl.col("date") > t_cut).then(pl.col("amount") * 0.01).otherwise(pl.col("amount")).alias("amount"),
        ]
    )
    w_pert = w_changed.with_columns(
        pl.when(pl.col("date") > t_cut).then(0.33).otherwise(pl.col("weight")).alias("weight")
    )

    bt30 = AShareBacktester(cost_bps_two_side=30.0, initial_capital=1e7)
    eq_a, _, _ = bt30.run(w_changed, daily_df, uni_df)
    eq_b, _, _ = bt30.run(w_pert, daily_pert, uni_df)
    a_le = eq_a.filter(pl.col("date") <= t_cut)
    b_le = eq_b.filter(pl.col("date") <= t_cut)
    assert a_le.height == b_le.height == 7
    for col in ("nav", "cash", "holdings_value", "port_ret", "bench_ret", "excess_ret", "turnover", "cost_drag", "cost_cny"):
        np.testing.assert_array_equal(a_le[col].to_numpy(), b_le[col].to_numpy())


def test_ashare_microstructure_t1_limits_suspension_and_liquidity_split() -> None:
    """Adversarial checks for T+1, limit-up/down, suspension freeze at prior mark, and 5% cap with adj_factor=2.5."""
    # 1. T+1: full & partial same-day sell blocking, next-day release
    bt = AShareBacktester(cost_bps_two_side=30.0, enforce_t_plus_1=True, initial_capital=1e6)
    st = bt.create_initial_state()
    bt.execute_order(st, "sh.600001", side=1, qty=1000.0, exec_price=10.0)
    # Same-day sell blocked completely
    res_block = bt.execute_order(st, "sh.600001", side=-1, qty=400.0, exec_price=10.5)
    assert res_block["executed_qty"] == 0.0
    assert res_block["blocked_reason"] == "t_plus_1"
    assert st.shares["sh.600001"] == pytest.approx(1000.0)

    # Next day rollover -> buy 500 more -> attempt to sell 1200 -> only 1000 sellable!
    st.rollover_day()
    bt.execute_order(st, "sh.600001", side=1, qty=500.0, exec_price=10.0)
    res_partial = bt.execute_order(st, "sh.600001", side=-1, qty=1200.0, exec_price=10.5)
    assert res_partial["executed_qty"] == pytest.approx(1000.0)
    assert res_partial["blocked_reason"] == "t_plus_1"
    assert st.shares["sh.600001"] == pytest.approx(500.0)
    # Day after -> remaining 500 sellable
    st.rollover_day()
    res_rem = bt.execute_order(st, "sh.600001", side=-1, qty=500.0, exec_price=10.5)
    assert res_rem["executed_qty"] == pytest.approx(500.0)
    assert res_rem["blocked_reason"] is None
    assert st.shares.get("sh.600001", 0.0) == pytest.approx(0.0)

    # 2. One-word limit-up blocks buy; one-word limit-down blocks sell
    overrides_lim = {
        (1, "sh.600001"): {
            "is_limit_up": True, "is_one_word_up": True,
            "open": 11.0, "high": 11.0, "low": 11.0, "close": 11.0,
            "vwap": 11.0, "adj_close": 11.0, "adj_vwap": 11.0,
        },
        (2, "sh.600002"): {
            "is_limit_down": True, "is_one_word_down": True,
            "open": 10.8, "high": 10.8, "low": 10.8, "close": 10.8,
            "vwap": 10.8, "adj_close": 10.8, "adj_vwap": 10.8,
        },
    }
    daily_lim, uni_lim, d_lim = _make_daily_panel(n_days=5, codes=("sh.600001", "sh.600002"), overrides=overrides_lim)
    w_lim = pl.DataFrame(
        [
            {"date": d_lim[0], "code": "sh.600001", "weight": 0.5},
            {"date": d_lim[0], "code": "sh.600002", "weight": 0.5},
            {"date": d_lim[1], "code": "sh.600001", "weight": 0.5},
            {"date": d_lim[1], "code": "sh.600002", "weight": 0.0},
        ]
    )
    eq_lim, rw_lim, sum_lim = AShareBacktester(cost_bps_two_side=30.0, initial_capital=1e7).run(w_lim, daily_lim, uni_lim)
    assert sum_lim["n_blocked_buys"] >= 1 and sum_lim["n_blocked_limit_up"] == 1
    assert sum_lim["n_blocked_sells"] >= 1 and sum_lim["n_blocked_limit_down"] == 1
    assert float(rw_lim.filter((pl.col("date") == d_lim[1]) & (pl.col("code") == "sh.600001"))["weight"][0]) == 0.0
    assert float(rw_lim.filter((pl.col("date") == d_lim[2]) & (pl.col("code") == "sh.600002"))["weight"][0]) > 0.4

    # 3. Suspension: blocks BOTH buy and sell AND freezes held shares at PREVIOUS mark price
    # Day 1: buy 50% sh.600001 at adj_vwap=10.0, mark at adj_close=10.0 (holdings=5M, cash=5M, nav=10M).
    # Day 2: BOTH stocks suspended! Even if suspended row carries a stale/changed adj_close=14.0,
    #        holdings MUST remain frozen at prior mark price 10.0 (zero phantom PnL while suspended)!
    overrides_susp = {
        (1, "sh.600001"): {"vwap": 10.0, "adj_vwap": 10.0, "close": 10.0, "adj_close": 10.0},
        (2, "sh.600001"): {
            "is_suspended": True, "volume": 0.0, "amount": 0.0,
            "close": 14.0, "adj_close": 14.0, "vwap": 14.0, "adj_vwap": 14.0,
        },
        (2, "sh.600002"): {
            "is_suspended": True, "volume": 0.0, "amount": 0.0,
            "close": 15.0, "adj_close": 15.0, "vwap": 15.0, "adj_vwap": 15.0,
        },
    }
    daily_susp, uni_susp, d_susp = _make_daily_panel(n_days=4, codes=("sh.600001", "sh.600002"), overrides=overrides_susp)
    w_susp = pl.DataFrame(
        [
            {"date": d_susp[0], "code": "sh.600001", "weight": 0.5},
            {"date": d_susp[0], "code": "sh.600002", "weight": 0.0},
            {"date": d_susp[1], "code": "sh.600001", "weight": 0.0},  # try sell -> blocked
            {"date": d_susp[1], "code": "sh.600002", "weight": 0.5},  # try buy -> blocked
        ]
    )
    eq_susp, _, sum_susp = AShareBacktester(cost_bps_two_side=0.0, initial_capital=1e7).run(w_susp, daily_susp, uni_susp)
    assert sum_susp["n_blocked_buys"] == 1
    assert sum_susp["n_blocked_sells"] == 1
    assert sum_susp["n_blocked_suspended"] == 2
    d1_row = eq_susp.filter(pl.col("date") == d_susp[1])
    d2_row = eq_susp.filter(pl.col("date") == d_susp[2])
    assert float(d2_row["buy_notional"][0]) == 0.0
    assert float(d2_row["sell_notional"][0]) == 0.0
    # Frozen at previous mark price (10.0) -> holdings_value and nav unchanged on suspended day!
    assert float(d2_row["holdings_value"][0]) == pytest.approx(float(d1_row["holdings_value"][0]), rel=1e-9), (
        f"Suspended stock was NOT frozen at previous mark price! "
        f"day1 holdings={float(d1_row['holdings_value'][0])}, day2 holdings={float(d2_row['holdings_value'][0])}"
    )
    assert float(d2_row["port_ret"][0]) == pytest.approx(0.0, abs=1e-12)


def test_multiday_suspension_freeze_exact_resumption_and_non_suspended_rebalance() -> None:
    """Independently verify multi-day suspension mark freeze, exact resumption PnL, and rebalance isolation.

    Covers:
    - 3-day suspension combining explicit is_suspended=True with bogus +60% adj_close (Day 2),
      zero-volume implicit suspension with bogus -60% adj_close (Day 3), and missing bar row (Day 4).
    - Zero phantom PnL during all 3 suspended days.
    - Bit-for-bit identical rebalance of other non-suspended holdings (nav_ref uncontaminated by
      suspended bogus prices) vs a control run with unchanged suspended prices.
    - Exact resumption PnL on Day 5 (both held mark-to-market and immediate resumption liquidation
      with 30 bps cost reconciliation).
    """
    codes = ("sh.600001", "sh.600002", "sz.000001")
    n_days = 7
    base_px = {"sh.600001": 10.0, "sh.600002": 20.0, "sz.000001": 25.0}

    def _build_panel(bogus_d2_px: float, bogus_d3_px: float, drop_d4: bool) -> tuple[pl.DataFrame, pl.DataFrame, list[dt.date]]:
        overrides: dict[tuple[int, str], dict] = {}
        # Flatten all baseline prices across all days for exact analytical accounting
        for d_idx in range(n_days):
            for c, p in base_px.items():
                overrides[(d_idx, c)] = {
                    "open": p, "high": p, "low": p, "close": p, "vwap": p,
                    "adj_open": p, "adj_high": p, "adj_low": p, "adj_close": p, "adj_vwap": p,
                }
        # Day 2: explicit suspension with bogus price jump (+60% in adversarial case)
        overrides[(2, "sh.600001")].update(
            {
                "is_suspended": True,
                "volume": 0.0,
                "amount": 0.0,
                "close": bogus_d2_px,
                "vwap": bogus_d2_px,
                "adj_close": bogus_d2_px,
                "adj_vwap": bogus_d2_px,
            }
        )
        # Day 3: implicit zero-volume suspension with bogus price crash (-60% in adversarial case)
        overrides[(3, "sh.600001")].update(
            {
                "is_suspended": False,
                "volume": 0.0,
                "amount": 0.0,
                "close": bogus_d3_px,
                "vwap": bogus_d3_px,
                "adj_close": bogus_d3_px,
                "adj_vwap": bogus_d3_px,
            }
        )
        # Day 4: explicit suspension (or completely dropped row if drop_d4=True)
        overrides[(4, "sh.600001")].update(
            {
                "is_suspended": True,
                "volume": 0.0,
                "amount": 0.0,
                "close": 19.0,
                "vwap": 19.0,
                "adj_close": 19.0,
                "adj_vwap": 19.0,
            }
        )
        # Day 5: resumption at adj_vwap=12.5, adj_close=13.5
        overrides[(5, "sh.600001")].update(
            {
                "is_suspended": False,
                "open": 12.5,
                "high": 13.5,
                "low": 12.5,
                "close": 13.5,
                "vwap": 12.5,
                "adj_open": 12.5,
                "adj_high": 13.5,
                "adj_low": 12.5,
                "adj_close": 13.5,
                "adj_vwap": 12.5,
            }
        )
        # Day 6: post-resumption tradable at 14.0
        overrides[(6, "sh.600001")].update(
            {
                "is_suspended": False,
                "open": 14.0,
                "high": 14.0,
                "low": 14.0,
                "close": 14.0,
                "vwap": 14.0,
                "adj_open": 14.0,
                "adj_high": 14.0,
                "adj_low": 14.0,
                "adj_close": 14.0,
                "adj_vwap": 14.0,
            }
        )
        daily_df, uni_df, dates = _make_daily_panel(n_days=n_days, codes=codes, overrides=overrides)
        if drop_d4:
            daily_df = daily_df.filter(~((pl.col("date") == dates[4]) & (pl.col("code") == "sh.600001")))
        return daily_df, uni_df, dates

    daily_adv, uni_df, dates = _build_panel(bogus_d2_px=16.0, bogus_d3_px=4.0, drop_d4=True)
    daily_ctrl, _, _ = _build_panel(bogus_d2_px=10.0, bogus_d3_px=10.0, drop_d4=False)

    # Sub-case A: Held through Day 5 resumption (no signal on Day 4 -> pure MTM on Day 5), liquidated on Day 6
    w_hold = pl.DataFrame(
        [
            # Day 0 -> executes Day 1: 40% sh.600001 (4M), 40% sh.600002 (4M), 0% sz.000001, 20% cash (2M)
            {"date": dates[0], "code": "sh.600001", "weight": 0.40},
            {"date": dates[0], "code": "sh.600002", "weight": 0.40},
            {"date": dates[0], "code": "sz.000001", "weight": 0.00},
            # Day 1 -> executes Day 2: try selling suspended sh.600001 (blocked), rebalance B 0.4->0.1 & C 0.0->0.3
            {"date": dates[1], "code": "sh.600001", "weight": 0.00},
            {"date": dates[1], "code": "sh.600002", "weight": 0.10},
            {"date": dates[1], "code": "sz.000001", "weight": 0.30},
            # Day 2 -> executes Day 3: hold during Day 3 zero-volume suspension
            {"date": dates[2], "code": "sh.600001", "weight": 0.40},
            {"date": dates[2], "code": "sh.600002", "weight": 0.10},
            {"date": dates[2], "code": "sz.000001", "weight": 0.30},
            # Day 3 -> executes Day 4 (missing bar for sh.600001): rebalance B 0.10->0.25 & C 0.30->0.15
            {"date": dates[3], "code": "sh.600001", "weight": 0.40},
            {"date": dates[3], "code": "sh.600002", "weight": 0.25},
            {"date": dates[3], "code": "sz.000001", "weight": 0.15},
            # Day 4 omitted -> Day 5 has pure MTM resumption of sh.600001 (10.0 -> 13.5 = +1.4M)
            # Day 5 -> executes Day 6: liquidate sh.600001 at 14.0
            {"date": dates[5], "code": "sh.600001", "weight": 0.00},
            {"date": dates[5], "code": "sh.600002", "weight": 0.25},
            {"date": dates[5], "code": "sz.000001", "weight": 0.15},
        ]
    )

    bt0 = AShareBacktester(cost_bps_two_side=0.0, initial_capital=1e7)
    eq_adv, rw_adv, sum_adv = bt0.run(w_hold, daily_adv, uni_df)
    eq_ctrl, rw_ctrl, _ = bt0.run(w_hold, daily_ctrl, uni_df)

    # 1. Zero phantom PnL across ALL 3 suspended days (Day 2, Day 3, Day 4)
    for susp_idx in (2, 3, 4):
        r = eq_adv.filter(pl.col("date") == dates[susp_idx])
        assert float(r["holdings_value"][0]) == pytest.approx(8_000_000.0, abs=1e-6)
        assert float(r["cash"][0]) == pytest.approx(2_000_000.0, abs=1e-6)
        assert float(r["nav"][0]) == pytest.approx(10_000_000.0, abs=1e-6)
        assert float(r["port_ret"][0]) == pytest.approx(0.0, abs=1e-12)

    # 2. Zero impact on non-suspended holdings' rebalance on Day 2 and Day 4
    d2 = eq_adv.filter(pl.col("date") == dates[2])
    assert float(d2["sell_notional"][0]) == pytest.approx(3_000_000.0, abs=1e-6)
    assert float(d2["buy_notional"][0]) == pytest.approx(3_000_000.0, abs=1e-6)
    assert int(d2["n_blocked_sells"][0]) == 1

    d4 = eq_adv.filter(pl.col("date") == dates[4])
    assert float(d4["sell_notional"][0]) == pytest.approx(1_500_000.0, abs=1e-6)
    assert float(d4["buy_notional"][0]) == pytest.approx(1_500_000.0, abs=1e-6)

    # Exact bit-for-bit parity with control run across the entire curve and realized weights!
    for col in ("nav", "cash", "holdings_value", "port_ret", "buy_notional", "sell_notional"):
        np.testing.assert_allclose(eq_adv[col].to_numpy(), eq_ctrl[col].to_numpy(), atol=0.0, rtol=0.0)
    np.testing.assert_allclose(rw_adv["weight"].to_numpy(), rw_ctrl["weight"].to_numpy(), atol=0.0, rtol=0.0)

    # 3. Exact resumption PnL on Day 5: 400,000 shares jump 10.0 -> 13.5 (+1.4M), NAV = 11.4M, port_ret = +14%
    d5 = eq_adv.filter(pl.col("date") == dates[5])
    assert float(d5["buy_notional"][0]) == 0.0
    assert float(d5["sell_notional"][0]) == 0.0
    assert float(d5["holdings_value"][0]) == pytest.approx(9_400_000.0, abs=1e-6)
    assert float(d5["nav"][0]) == pytest.approx(11_400_000.0, abs=1e-6)
    assert float(d5["port_ret"][0]) == pytest.approx(0.14, abs=1e-12)
    w1_d5 = float(rw_adv.filter((pl.col("date") == dates[5]) & (pl.col("code") == "sh.600001"))["weight"][0])
    assert w1_d5 == pytest.approx(5_400_000.0 / 11_400_000.0, rel=1e-12)

    # Day 6 post-resumption liquidation of sh.600001 at 14.0 -> +0.2M more, NAV = 11.6M
    d6 = eq_adv.filter(pl.col("date") == dates[6])
    assert float(d6["nav"][0]) == pytest.approx(11_600_000.0, abs=1e-6)
    assert sum_adv["n_blocked_suspended"] == 1
    assert sum_adv["n_blocked_sells"] == 1

    # Sub-case B: Immediate liquidation on Day 5 resumption at adj_vwap=12.5 + rotate into B with 30 bps cost
    w_sell_res = pl.DataFrame(
        [
            {"date": dates[0], "code": "sh.600001", "weight": 0.40},  # Day 1 buy 4M A (cost=5,000 -> NAV=9,995,000)
            {"date": dates[0], "code": "sh.600002", "weight": 0.00},
            {"date": dates[1], "code": "sh.600001", "weight": 0.00},  # blocked Day 2
            {"date": dates[1], "code": "sh.600002", "weight": 0.00},
            {"date": dates[2], "code": "sh.600001", "weight": 0.00},  # blocked Day 3
            {"date": dates[2], "code": "sh.600002", "weight": 0.00},
            {"date": dates[3], "code": "sh.600001", "weight": 0.00},  # blocked Day 4 (missing bar)
            {"date": dates[3], "code": "sh.600002", "weight": 0.00},
            {"date": dates[4], "code": "sh.600001", "weight": 0.00},  # executes Day 5 at adj_vwap=12.5!
            {"date": dates[4], "code": "sh.600002", "weight": 0.40},  # rotates 40% into B on Day 5
        ]
    )
    bt30 = AShareBacktester(
        cost_bps_two_side=30.0,
        commission_one_side_bps=2.5,
        stamp_duty_sell_bps=5.0,
        initial_capital=1e7,
    )
    eq_b, rw_b, sum_b = bt30.run(w_sell_res, daily_adv, uni_df)
    assert sum_b["n_blocked_suspended"] == 3
    assert sum_b["n_blocked_sells"] == 3
    # Days 2, 3, 4: strictly zero return & zero trades while sh.600001 is frozen at 10.0
    for susp_idx in (2, 3, 4):
        r = eq_b.filter(pl.col("date") == dates[susp_idx])
        assert float(r["nav"][0]) == pytest.approx(9_995_000.0, abs=1e-6)
        assert float(r["port_ret"][0]) == pytest.approx(0.0, abs=1e-12)
        assert float(r["buy_notional"][0]) == 0.0
        assert float(r["sell_notional"][0]) == 0.0
    # Day 5: 400,000 shares of sh.600001 sold at 12.5 (= 5M notional, +1M gross gain)
    # Day 5 nav_ref = cash(5,995,000) + A(400k*12.5=5,000,000) = 10,995,000.0
    # Target for B = 0.40 * 10,995,000 = 4,398,000 -> buys 4,398,000 CNY of B; sells 5,000,000 CNY of A
    d5_b = eq_b.filter(pl.col("date") == dates[5])
    assert float(d5_b["sell_notional"][0]) == pytest.approx(5_000_000.0, rel=1e-9)
    assert float(d5_b["buy_notional"][0]) == pytest.approx(4_398_000.0, rel=1e-9)
    expected_d5_cost = compute_detailed_ashare_cost(
        buy_notional=4_398_000.0,
        sell_notional=5_000_000.0,
        commission_bps=2.5,
        stamp_duty_sell_bps=5.0,
        slippage_one_side_bps=10.0,
    )["total_cost"]
    assert float(d5_b["cost_cny"][0]) == pytest.approx(expected_d5_cost, rel=1e-9)
    assert float(d5_b["nav"][0]) == pytest.approx(10_995_000.0 - expected_d5_cost, abs=1e-5)
    assert float(rw_b.filter((pl.col("date") == dates[5]) & (pl.col("code") == "sh.600001"))["weight"][0]) == pytest.approx(0.0, abs=1e-12)
    assert sum_b["max_nav_conservation_error"] < 1e-6
    assert sum_b["min_cash"] >= -1e-6


def test_ashare_liquidity_cap_and_split_unit_consistency() -> None:
    """Verify 5% liquidity participation cap on buy & sell when adj_factor = 2.5 and across splits."""
    # Raw vwap=8.0, adj_factor=2.5 -> adj_vwap=20.0, raw volume=100,000, amount=800,000 CNY -> 5% cap = 40,000 CNY
    overrides_liq = {
        (1, "sh.600001"): {
            "adj_factor": 2.5,
            "vwap": 8.0, "close": 8.0,
            "adj_vwap": 20.0, "adj_close": 20.0,
            "volume": 100_000.0, "amount": 800_000.0,  # 5% cap = 40,000 CNY
        },
        (2, "sh.600001"): {
            "adj_factor": 2.5,
            "vwap": 8.0, "close": 8.0,
            "adj_vwap": 20.0, "adj_close": 20.0,
            "volume": 50_000.0, "amount": 400_000.0,  # 5% cap = 20,000 CNY (on sell!)
        },
    }
    daily_liq, uni_liq, d_liq = _make_daily_panel(n_days=4, codes=("sh.600001", "sh.600002"), overrides=overrides_liq)
    w_liq = pl.DataFrame(
        [
            {"date": d_liq[0], "code": "sh.600001", "weight": 0.5},  # wants 5M >> 40k cap
            {"date": d_liq[1], "code": "sh.600001", "weight": 0.0},  # wants sell 40k >> 20k cap
        ]
    )
    eq_liq, _, sum_liq = AShareBacktester(
        cost_bps_two_side=30.0, max_participation_of_amount=0.05, initial_capital=1e7
    ).run(w_liq, daily_liq, uni_liq)
    assert sum_liq["n_liquidity_clipped"] == 2
    assert sum_liq["max_realized_participation"] <= 0.05 + 1e-12
    assert float(eq_liq["buy_notional"][0]) == pytest.approx(40_000.0, rel=1e-9)
    assert float(eq_liq["sell_notional"][1]) == pytest.approx(20_000.0, rel=1e-9)

    # Mid-holding 2.5x stock split: adj_factor jumps 1.0 -> 2.5 while adj_close stays 20.0 -> 0% phantom return
    overrides_split = {
        (1, "sh.600001"): {
            "adj_factor": 1.0,
            "vwap": 20.0, "close": 20.0,
            "adj_vwap": 20.0, "adj_close": 20.0,
            "volume": 5_000_000.0, "amount": 100_000_000.0,
        },
        (2, "sh.600001"): {
            "adj_factor": 2.5,
            "vwap": 8.0, "close": 8.0,
            "adj_vwap": 20.0, "adj_close": 20.0,
            "volume": 12_500_000.0, "amount": 100_000_000.0,
        },
    }
    daily_sp, uni_sp, d_sp = _make_daily_panel(n_days=4, codes=("sh.600001",), overrides=overrides_split)
    w_sp = pl.DataFrame(
        [
            {"date": d_sp[0], "code": "sh.600001", "weight": 1.0},
            {"date": d_sp[1], "code": "sh.600001", "weight": 1.0},
        ]
    )
    eq_sp, _, _ = AShareBacktester(cost_bps_two_side=0.0, initial_capital=1e6).run(w_sp, daily_sp, uni_sp)
    assert float(eq_sp["port_ret"][1]) == pytest.approx(0.0, abs=1e-12)
    assert float(eq_sp["nav"][1]) == pytest.approx(1e6, rel=1e-12)


def test_accounting_conservation_buy_hold_cost_reconciliation_and_monotonicity(
    sample_ashare_daily: pl.DataFrame,
    sample_ashare_universe: pl.DataFrame,
) -> None:
    """Verify exact daily NAV/cash conservation, buy-and-hold, 30 bps round-trip, and cost monotonicity."""
    # 1. Zero-cost single-stock buy-and-hold matches exact adj_close return
    codes = ("sh.600001",)
    prices = [10.0, 10.4, 9.88, 10.67, 11.20, 10.95]
    overrides = {
        (i, "sh.600001"): {
            "open": p, "high": p, "low": p, "close": p, "vwap": p,
            "adj_open": p, "adj_high": p, "adj_low": p, "adj_close": p, "adj_vwap": p,
        }
        for i, p in enumerate(prices)
    }
    daily_bh, uni_bh, d_bh = _make_daily_panel(n_days=len(prices), codes=codes, overrides=overrides)
    w_bh = pl.DataFrame([{"date": d, "code": "sh.600001", "weight": 1.0} for d in d_bh[:-1]])
    eq_bh, rw_bh, _ = AShareBacktester(cost_bps_two_side=0.0, initial_capital=1e6).run(w_bh, daily_bh, uni_bh)
    validate_polars_schema(rw_bh, PORTFOLIO_WEIGHT_SCHEMA)
    # Day 1 entry at adj_vwap=prices[1]=adj_close[1] -> port_ret[0]==0, then exact adj_close[i]/adj_close[i-1]-1
    expected_rets = [0.0] + [prices[i] / prices[i - 1] - 1.0 for i in range(2, len(prices))]
    np.testing.assert_allclose(eq_bh["port_ret"].to_numpy(), expected_rets, atol=1e-12, rtol=1e-12)
    assert float(eq_bh["nav"][-1]) == pytest.approx(1e6 * (prices[-1] / prices[1]), rel=1e-11)

    # 2. Exact 30 bps round-trip reconciliation against compute_detailed_ashare_cost
    flat_ov = {
        (i, "sh.600001"): {
            "open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0, "vwap": 10.0,
            "adj_open": 10.0, "adj_high": 10.0, "adj_low": 10.0, "adj_close": 10.0, "adj_vwap": 10.0,
        }
        for i in range(4)
    }
    daily_rt, uni_rt, d_rt = _make_daily_panel(n_days=4, codes=("sh.600001",), overrides=flat_ov)
    w_rt = pl.DataFrame(
        [
            {"date": d_rt[0], "code": "sh.600001", "weight": 0.5},  # Day 1 buy 500k
            {"date": d_rt[1], "code": "sh.600001", "weight": 0.0},  # Day 2 sell 500k
        ]
    )
    eq_rt, _, sum_rt = AShareBacktester(
        cost_bps_two_side=30.0, commission_one_side_bps=2.5, stamp_duty_sell_bps=5.0, initial_capital=1e6
    ).run(w_rt, daily_rt, uni_rt)
    ref_cost = compute_detailed_ashare_cost(
        buy_notional=500_000.0,
        sell_notional=500_000.0,
        commission_bps=2.5,
        stamp_duty_sell_bps=5.0,
        slippage_one_side_bps=10.0,
    )
    assert sum_rt["total_cost_cny"] == pytest.approx(ref_cost["total_cost"], rel=1e-9)
    assert sum_rt["total_commission_cny"] == pytest.approx(ref_cost["commission"], rel=1e-9)
    assert sum_rt["total_stamp_duty_cny"] == pytest.approx(ref_cost["stamp_duty"], rel=1e-9)
    assert sum_rt["total_slippage_cny"] == pytest.approx(ref_cost["slippage"], rel=1e-9)
    assert float(eq_rt["nav"][-1]) == pytest.approx(1e6 - ref_cost["total_cost"], rel=1e-9)

    # 3. Full multi-stock daily conservation + weight sum + cost sensitivity monotonicity
    all_dates = sorted(sample_ashare_daily["date"].unique().to_list())[15:95]
    all_codes = sorted(sample_ashare_daily["code"].unique().to_list())
    rot_rows = []
    for i, d in enumerate(all_dates):
        picks = [all_codes[(i + k) % len(all_codes)] for k in range(6)]
        for c in all_codes:
            rot_rows.append({"date": d, "code": c, "weight": (1.0 / 6.0) if c in picks else 0.0})
    w_rot = pl.DataFrame(rot_rows)

    bt30 = AShareBacktester(cost_bps_two_side=30.0, initial_capital=1e8)
    eq_rot, rw_rot, _ = bt30.run(w_rot, sample_ashare_daily, sample_ashare_universe)
    validate_polars_schema(rw_rot, PORTFOLIO_WEIGHT_SCHEMA)

    # Every day: |nav - (cash + holdings_value)| < 1e-6, cash >= -1e-6, sum(w) + cash_w == 1
    assert float((eq_rot["nav"] - (eq_rot["cash"] + eq_rot["holdings_value"])).abs().max()) < 1e-6
    assert float(eq_rot["cash"].min()) >= -1e-6
    w_sums = rw_rot.group_by("date").agg(pl.col("weight").sum().alias("w_sum"))
    joined = eq_rot.select(["date", "cash_weight", "holdings_value", "nav"]).join(w_sums, on="date", how="inner")
    assert float((joined["w_sum"] + joined["cash_weight"] - 1.0).abs().max()) < 1e-9
    assert float((joined["w_sum"] * joined["nav"] - joined["holdings_value"]).abs().max()) < 1e-5

    sens = run_cost_sensitivity(
        target_weights_df=w_rot,
        daily_df=sample_ashare_daily,
        universe_df=sample_ashare_universe,
        cost_levels_bps=(10.0, 30.0, 50.0),
    )
    navs = sens["final_nav"].to_list()
    assert navs[0] > navs[1] > navs[2]
    assert sens["ann_return"][0] > sens["ann_return"][1] > sens["ann_return"][2]
    assert sens["total_cost_drag"][0] < sens["total_cost_drag"][1] < sens["total_cost_drag"][2]


def test_barra_cne_attribution_causality_exact_identity_and_t_minus_1_timing(
    sample_ashare_daily: pl.DataFrame,
    sample_ashare_universe: pl.DataFrame,
) -> None:
    """Verify CNE exposure perturbation causality, exact < 1e-10 identity, t-1 exposure timing, & disclosure."""
    all_dates = sorted(sample_ashare_daily["date"].unique().to_list())
    t_cut = all_dates[80]

    # 1. Future-data perturbation on build_cne_style_exposures (bit-for-bit <= t_cut)
    pert_daily = sample_ashare_daily.with_columns(
        [
            pl.when(pl.col("date") > t_cut).then(pl.col("adj_close") * 9.0).otherwise(pl.col("adj_close")).alias("adj_close"),
            pl.when(pl.col("date") > t_cut).then(pl.col("float_mktcap") * 0.1).otherwise(pl.col("float_mktcap")).alias("float_mktcap"),
            pl.when(pl.col("date") > t_cut).then(pl.col("turn") * 8.0).otherwise(pl.col("turn")).alias("turn"),
            pl.when(pl.col("date") > t_cut).then(pl.col("pb_mrq") * 5.0).otherwise(pl.col("pb_mrq")).alias("pb_mrq"),
        ]
    )
    exp_orig = build_cne_style_exposures(sample_ashare_daily)
    exp_pert = build_cne_style_exposures(pert_daily)
    o_le = exp_orig.filter(pl.col("date") <= t_cut).sort(["date", "code"])
    p_le = exp_pert.filter(pl.col("date") <= t_cut).sort(["date", "code"])
    assert o_le.height == p_le.height > 1000
    for f in STYLE_FACTORS:
        np.testing.assert_array_equal(o_le[f].to_numpy(), p_le[f].to_numpy())

    # 2. Exact additive identity every single day (< 1e-10) + disclosure check
    codes = sorted(sample_ashare_daily["code"].unique().to_list())
    w_rows = []
    for i, d in enumerate(all_dates[25:115]):
        picks = [codes[(i + k) % len(codes)] for k in range(7)]
        for c in codes:
            w_rows.append({"date": d, "code": c, "weight": (1.0 / 7.0) if c in picks else 0.0})
    w_df = pl.DataFrame(w_rows).join(
        sample_ashare_universe.select(["date", "code", "bench_weight"]),
        on=["date", "code"],
        how="left",
    ).with_columns(pl.col("bench_weight").fill_null(0.0))

    attr_df, summary = run_barra_attribution(w_df, sample_ashare_daily, style_df=exp_orig)
    assert attr_df.height >= 85
    assert summary["disclosure"] == BARRA_DISCLOSURE
    assert summary["disclosure"] == "Barra-style attribution using self-constructed CNE-like style factors"

    # Independent per-day check of sum(style_k_contrib) + industry_contrib + specific_alpha == total_active_ret
    style_sum = np.zeros(attr_df.height, dtype=np.float64)
    for f in STYLE_FACTORS:
        style_sum += attr_df[f"{f}_contrib"].to_numpy()
    err = np.abs(
        style_sum
        + attr_df["industry_contrib"].to_numpy()
        + attr_df["specific_alpha"].to_numpy()
        - attr_df["total_active_ret"].to_numpy()
    )
    assert float(np.max(err)) < 1e-10

    # 3. Direct proof that day t attribution uses STRICTLY t-1 exposures (NEVER day t exposures!)
    t_target = all_dates[60]
    exp_scramble_t = exp_orig.with_columns(
        [
            pl.when(pl.col("date") == t_target).then(pl.col(f) * 100.0 + 7.5).otherwise(pl.col(f)).alias(f)
            for f in STYLE_FACTORS
        ]
    )
    attr_scramble_t, _ = run_barra_attribution(w_df, sample_ashare_daily, style_df=exp_scramble_t)
    row_base = attr_df.filter(pl.col("date") == t_target)
    row_scram = attr_scramble_t.filter(pl.col("date") == t_target)
    assert row_base.height == 1 and row_scram.height == 1
    for col in ("total_active_ret", "style_total_contrib", "industry_contrib", "specific_alpha", *[f"{f}_contrib" for f in STYLE_FACTORS]):
        assert float(row_base[col][0]) == float(row_scram[col][0]), (
            f"Day t exposure leaked into day t Barra attribution column '{col}'!"
        )

    # 4. Rank-deficient edge case (3 stocks < 5 style factors + 2 industries): identity MUST still hold < 1e-10!
    small_daily, small_uni, small_dates = _make_daily_panel(n_days=8, codes=("sh.600001", "sh.600002", "sz.000001"))
    small_w = pl.DataFrame(
        [
            {"date": d, "code": c, "weight": 0.6 if c == "sh.600001" else 0.2, "bench_weight": 1.0 / 3.0}
            for d in small_dates[1:-1]
            for c in ("sh.600001", "sh.600002", "sz.000001")
        ]
    )
    small_attr, small_sum = run_barra_attribution(small_w, small_daily)
    assert small_attr.height > 0
    assert small_sum["max_daily_identity_error"] < 1e-10


def test_ic_decay_quintile_monotonicity_and_full_pipeline_integration(
    sample_ashare_daily: pl.DataFrame,
    sample_ashare_universe: pl.DataFrame,
) -> None:
    """Verify positive RankIC, monotonic Q5 > Q1 cumulative NAV, and run_full_backtest_and_attribution."""
    rng = np.random.default_rng(1234)
    n_days, n_stocks = 80, 40
    dates = [dt.date(2023, 1, 3) + dt.timedelta(days=i) for i in range(n_days)]
    codes = [f"sh.60{i:04d}" for i in range(n_stocks)]

    signals = rng.normal(0.0, 1.0, size=(n_days, n_stocks))
    prices = np.full((n_days, n_stocks), 15.0, dtype=np.float64)
    for t in range(1, n_days):
        sig = signals[t - 2] if t >= 2 else np.zeros(n_stocks)
        ret = 0.006 * sig + rng.normal(0.0, 0.008, size=n_stocks)
        prices[t] = prices[t - 1] * (1.0 + ret)

    rows = []
    for t, d in enumerate(dates):
        for s, c in enumerate(codes):
            lbl = (prices[t + 2, s] / prices[t + 1, s] - 1.0) if t + 2 < n_days else None
            rows.append(
                {
                    "date": d,
                    "code": c,
                    "pred": float(signals[t, s]),
                    "label": float(lbl) if lbl is not None else None,
                    "adj_vwap": float(prices[t, s]),
                }
            )
    panel_df = pl.DataFrame(rows)

    ic_df = compute_ic_series(panel_df)
    ic_sum = summarize_ic(ic_df)
    assert ic_sum["mean_rankic"] > 0.40
    # Spot-check day 5 against independent scipy.stats.spearmanr
    d5_rankic = float(ic_df.filter(pl.col("date") == dates[5])["rank_ic"][0])
    ref_d5 = float(scipy_stats.spearmanr(signals[5], prices[7] / prices[6] - 1.0).statistic)
    assert d5_rankic == pytest.approx(ref_d5, abs=1e-12)

    decay_df = compute_ic_decay(panel_df, horizons=(1, 5, 10, 20), entry_delay=1)
    ics = decay_df["mean_rankic"].to_list()
    assert ics[0] > ics[1] > ics[2] > ics[3] > 0.0

    q_daily, q_sum = compute_quantile_backtest(panel_df, n_quantiles=5)
    q_navs = q_sum["cum_nav"].to_list()
    assert q_navs == sorted(q_navs)  # Strictly monotonic Q1 < Q2 < Q3 < Q4 < Q5
    assert q_navs[-1] > q_navs[0]
    assert float(q_sum["ls_cum_nav"][0]) > 1.2
    assert q_daily.height == n_days - 2

    # End-to-end integration of run_full_backtest_and_attribution with configs/portfolio.yaml
    cfg_path = Path(__file__).resolve().parents[2] / "configs" / "portfolio.yaml"
    with cfg_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    all_dates = sorted(sample_ashare_daily["date"].unique().to_list())[20:100]
    all_codes = sorted(sample_ashare_daily["code"].unique().to_list())
    w_rows = [
        {"date": d, "code": c, "weight": (1.0 / 5.0) if c in all_codes[(i % 5) : (i % 5) + 5] else 0.0}
        for i, d in enumerate(all_dates)
        for c in all_codes
    ]
    w_df = pl.DataFrame(w_rows)
    pred_df = (
        sample_ashare_daily.select(["date", "code", "adj_vwap"])
        .sort(["code", "date"])
        .with_columns(
            [
                pl.lit("ensemble").alias("model"),
                pl.lit("val").alias("split"),
                (pl.col("adj_vwap").shift(-6).over("code") / pl.col("adj_vwap").shift(-1).over("code") - 1.0).alias("label"),
            ]
        )
        .with_columns((pl.col("label") * 0.8).alias("pred"))
        .drop_nulls()
        .select(["date", "code", "model", "split", "pred", "label"])
    )

    out = run_full_backtest_and_attribution(
        target_weights_df=w_df,
        daily_df=sample_ashare_daily,
        universe_df=sample_ashare_universe,
        pred_df=pred_df,
        cfg=cfg,
    )
    expected_keys = {
        "equity_df",
        "realized_weights_df",
        "backtest_summary",
        "performance",
        "barra_daily_df",
        "barra_summary",
        "cost_sensitivity_df",
        "ic_series_df",
        "ic_summary",
        "ic_decay_df",
        "quantile_daily_df",
        "quantile_summary_df",
    }
    assert set(out.keys()) == expected_keys
    validate_polars_schema(out["realized_weights_df"], PORTFOLIO_WEIGHT_SCHEMA)
    assert out["barra_summary"]["max_daily_identity_error"] < 1e-10
    assert out["barra_summary"]["disclosure"] == cfg["barra_attribution"]["disclosure"]
    assert out["cost_sensitivity_df"]["final_nav"][0] >= out["cost_sensitivity_df"]["final_nav"][1] >= out["cost_sensitivity_df"]["final_nav"][2]
    assert out["ic_summary"]["mean_rankic"] > 0.5
    assert out["quantile_summary_df"]["cum_nav"][-1] > out["quantile_summary_df"]["cum_nav"][0]

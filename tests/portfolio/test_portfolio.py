"""Unit tests for alphalob.portfolio (costs, constraints, and CVXPY optimizer)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest
import yaml

from alphalob.portfolio.constraints import (
    build_constraint_matrices,
    estimate_multifactor_cov,
)
from alphalob.portfolio.costs import (
    TransactionCostModel,
    compute_detailed_ashare_cost,
    compute_impact_cost,
    compute_trade_cost,
)
from alphalob.portfolio.optimizer import (
    EnhancedIndexOptimizer,
    OptimizationResult,
    optimize_portfolio_series,
)
from alphalob.schema import (
    PORTFOLIO_WEIGHT_SCHEMA,
    PREDICTION_SCHEMA,
    cast_polars_schema,
    validate_polars_schema,
)


def _make_60_stock_problem(seed: int = 42) -> dict:
    """Create a well-posed deterministic 60-stock enhanced-index problem."""
    rng = np.random.default_rng(seed)
    n_stocks = 60
    n_days = 120
    ind_pool = ["Bank", "Tech", "Consumer", "Pharma", "Industrial", "Energy"]
    industries = [ind_pool[i % len(ind_pool)] for i in range(n_stocks)]

    raw_mc = rng.lognormal(mean=22.0, sigma=0.8, size=n_stocks)
    w_b = raw_mc / raw_mc.sum()
    # Keep benchmark weights below 0.025 so strict 0.03 cap has headroom
    w_b = np.minimum(w_b, 0.024)
    w_b = w_b / w_b.sum()
    log_mktcap = np.log(raw_mc)

    a_mat, size_vec, ind_names = build_constraint_matrices(industries, log_mktcap, w_b)

    # Synthetic factor-driven returns (T x N)
    style_mat = np.column_stack([size_vec, rng.normal(0.0, 1.0, size=(n_stocks, 3))])
    b_true = np.concatenate([style_mat, a_mat.T], axis=1)
    factor_ret = rng.normal(0.0, 0.008, size=(n_days, b_true.shape[1]))
    idio_ret = rng.normal(0.0, 0.015, size=(n_days, n_stocks))
    returns = factor_ret @ b_true.T + idio_ret

    cov = estimate_multifactor_cov(
        returns_matrix=returns,
        style_exposures=style_mat,
        industry_dummies=a_mat.T,
    )
    alpha = rng.normal(0.0, 0.015, size=n_stocks)
    w_prev = w_b.copy()

    return {
        "n_stocks": n_stocks,
        "industries": industries,
        "ind_names": ind_names,
        "log_mktcap": log_mktcap,
        "w_b": w_b,
        "w_prev": w_prev,
        "a_mat": a_mat,
        "size_vec": size_vec,
        "style_mat": style_mat,
        "returns": returns,
        "cov": cov,
        "alpha": alpha,
    }


# ---------------------------------------------------------------------------
# 1. Transaction Cost Model Tests
# ---------------------------------------------------------------------------


def test_transaction_cost_model_and_reconciliation() -> None:
    cfg_path = Path("configs/portfolio.yaml")
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    model = TransactionCostModel.from_config(cfg)
    assert model.cost_bps_two_side == pytest.approx(30.0)
    assert model.commission_one_side_bps == pytest.approx(2.5)
    assert model.stamp_duty_sell_bps == pytest.approx(5.0)
    assert model.implied_slippage_one_side_bps == pytest.approx(10.0)

    # Selling 100% of stock 0 and buying 100% of stock 1 -> one_way=1.0, two_way=2.0, cost=30bps
    w_prev = np.array([1.0, 0.0, 0.0])
    w_new = np.array([0.0, 1.0, 0.0])
    tc = compute_trade_cost(w_prev, w_new, cost_bps_two_side=30.0)
    assert tc["one_way_turnover"] == pytest.approx(1.0)
    assert tc["two_way_turnover"] == pytest.approx(2.0)
    assert tc["linear_cost"] == pytest.approx(0.003)
    assert tc["cost_bps"] == pytest.approx(30.0)

    # Reconcile detailed A-share cost on balanced 1M buy + 1M sell
    detailed = compute_detailed_ashare_cost(
        buy_notional=1_000_000.0,
        sell_notional=1_000_000.0,
        commission_bps=2.5,
        stamp_duty_sell_bps=5.0,
        slippage_one_side_bps=10.0,
    )
    assert detailed["commission"] == pytest.approx(500.0)
    assert detailed["stamp_duty"] == pytest.approx(500.0)
    assert detailed["slippage"] == pytest.approx(2_000.0)
    assert detailed["total_cost"] == pytest.approx(3_000.0)
    assert detailed["effective_two_side_bps"] == pytest.approx(30.0)

    # Stamp duty applies to sells ONLY
    buy_only = compute_detailed_ashare_cost(buy_notional=1_000_000.0, sell_notional=0.0)
    assert buy_only["stamp_duty"] == pytest.approx(0.0)
    assert buy_only["commission"] == pytest.approx(250.0)

    # Nonlinear impact cost sanity
    impact = compute_impact_cost(w_prev, w_new, impact_penalty_c=0.01)
    assert impact == pytest.approx(0.02)


# ---------------------------------------------------------------------------
# 2. Multi-Factor Covariance & Constraint Matrix Tests
# ---------------------------------------------------------------------------


def test_multifactor_cov_symmetry_psd_and_edge_cases() -> None:
    prob = _make_60_stock_problem(seed=7)
    cov = prob["cov"]
    n = prob["n_stocks"]

    assert cov.shape == (n, n)
    assert np.all(np.isfinite(cov))
    assert np.allclose(cov, cov.T, atol=1e-15)
    min_eig = float(np.linalg.eigvalsh(cov)[0])
    assert min_eig >= 1e-6

    # Rank-deficient B (duplicate collinear columns) + small sample T < K + NaNs
    rng = np.random.default_rng(11)
    t_small = 5
    ret_small = rng.normal(0.0, 0.02, size=(t_small, n))
    ret_small[0, 3] = np.nan
    ret_small[2, 10] = np.inf
    dup_style = np.column_stack([prob["style_mat"], prob["style_mat"]])  # collinear!
    cov_small = estimate_multifactor_cov(
        returns_matrix=ret_small,
        style_exposures=dup_style,
        industry_dummies=prob["a_mat"].T,
        min_var=1e-5,
        shrink=0.2,
    )
    assert cov_small.shape == (n, n)
    assert np.all(np.isfinite(cov_small))
    assert np.allclose(cov_small, cov_small.T, atol=1e-15)
    assert float(np.linalg.eigvalsh(cov_small)[0]) >= 1e-5

    # Degenerate T = 1 fallback
    cov_t1 = estimate_multifactor_cov(
        returns_matrix=ret_small[:1, :],
        style_exposures=prob["style_mat"],
        industry_dummies=prob["a_mat"].T,
        min_var=1e-6,
    )
    assert np.allclose(cov_t1, cov_t1.T, atol=1e-15)
    assert float(np.linalg.eigvalsh(cov_t1)[0]) >= 1e-6


def test_build_constraint_matrices_nan_safe() -> None:
    industries = ["Tech", "Bank", "Tech", None, "Consumer", "Bank"]
    log_mc = np.array([20.0, 22.0, np.nan, 21.0, 23.0, 24.0])
    wb = np.full(6, 1.0 / 6.0)

    a_mat, s_vec, ind_names = build_constraint_matrices(industries, log_mc, wb)
    assert ind_names == ["Bank", "Consumer", "Tech", "UNKNOWN"]
    assert a_mat.shape == (4, 6)
    assert np.allclose(a_mat.sum(axis=0), 1.0)
    assert np.all(np.isfinite(s_vec))
    assert abs(float(np.mean(s_vec))) < 1e-12
    assert abs(float(np.std(s_vec))) == pytest.approx(1.0, abs=1e-12)
    # NaN stock imputed to mean -> standardized value 0.0
    assert abs(float(s_vec[2])) < 1e-12


# ---------------------------------------------------------------------------
# 3. EnhancedIndexOptimizer Tests
# ---------------------------------------------------------------------------


def test_optimizer_60_stock_exact_constraints() -> None:
    prob = _make_60_stock_problem(seed=42)
    opt = EnhancedIndexOptimizer(
        max_weight=0.03,
        min_weight=0.0,
        industry_active_limit=0.02,
        size_active_limit=0.10,
        max_daily_turnover=0.30,
        risk_aversion_gamma=2.0,
        turnover_penalty_kappa=0.003,
        impact_penalty_c=0.01,
        solver_order=("CLARABEL", "OSQP", "SCS"),
    )

    res = opt.solve(
        alpha=prob["alpha"],
        cov=prob["cov"],
        bench_weights=prob["w_b"],
        industry_matrix=prob["a_mat"],
        size_exposure=prob["size_vec"],
        w_prev=prob["w_prev"],
    )

    assert isinstance(res, OptimizationResult)
    assert res.relaxed is False
    assert res.solver_used == "CLARABEL"
    assert np.all(np.isfinite(res.weights))
    assert float(np.sum(res.weights)) == pytest.approx(1.0, abs=1e-8)
    assert float(np.min(res.weights)) >= -1e-10
    assert float(np.max(res.weights)) <= 0.03 + 1e-8
    assert res.max_industry_active <= 0.02 + 1e-5
    assert res.abs_size_active <= 0.10 + 1e-5
    assert res.turnover <= 0.30 + 1e-5


def test_optimizer_tradability_locks() -> None:
    prob = _make_60_stock_problem(seed=99)
    n = prob["n_stocks"]
    alpha = prob["alpha"].copy()
    w_prev = prob["w_prev"].copy()

    # Stock 0: suspended (neither buy nor sell)
    # Stock 1: one-word limit-up (cannot buy, even with huge positive alpha)
    # Stock 2: one-word limit-down (cannot sell, even with huge negative alpha)
    alpha[0] = 0.50
    alpha[1] = 0.50
    alpha[2] = -0.50

    can_buy = np.ones(n, dtype=bool)
    can_sell = np.ones(n, dtype=bool)
    can_buy[0] = False
    can_sell[0] = False
    can_buy[1] = False
    can_sell[2] = False

    opt = EnhancedIndexOptimizer()
    res = opt.solve(
        alpha=alpha,
        cov=prob["cov"],
        bench_weights=prob["w_b"],
        industry_matrix=prob["a_mat"],
        size_exposure=prob["size_vec"],
        w_prev=w_prev,
        can_buy=can_buy,
        can_sell=can_sell,
    )

    assert res.relaxed is False
    assert float(np.sum(res.weights)) == pytest.approx(1.0, abs=1e-8)
    assert res.weights[0] == pytest.approx(w_prev[0], abs=1e-7)
    assert res.weights[1] <= w_prev[1] + 1e-7
    assert res.weights[2] >= w_prev[2] - 1e-7


def test_optimizer_infeasible_soft_relaxation_fallback() -> None:
    prob = _make_60_stock_problem(seed=101)
    n = prob["n_stocks"]

    # Force strict infeasibility: previous portfolio has 100% weight in industry 0,
    # while turnover cap is 0.01 and industry active limit is 0.02 (impossible to move
    # ~83% out of industry 0 within 1% turnover!)
    ind0_mask = prob["a_mat"][0] > 0.5
    w_prev_extreme = np.zeros(n, dtype=np.float64)
    w_prev_extreme[ind0_mask] = 1.0 / float(np.sum(ind0_mask))

    opt = EnhancedIndexOptimizer(
        max_weight=0.03,
        industry_active_limit=0.02,
        size_active_limit=0.10,
        max_daily_turnover=0.01,
    )
    res = opt.solve(
        alpha=prob["alpha"],
        cov=prob["cov"],
        bench_weights=prob["w_b"],
        industry_matrix=prob["a_mat"],
        size_exposure=prob["size_vec"],
        w_prev=w_prev_extreme,
    )

    assert res.relaxed is True
    assert np.all(np.isfinite(res.weights))
    assert float(np.sum(res.weights)) == pytest.approx(1.0, abs=1e-8)
    assert float(np.min(res.weights)) >= -1e-10
    assert float(np.max(res.weights)) <= 0.03 + 1e-8


def test_optimizer_turnover_penalty_sensitivity() -> None:
    prob = _make_60_stock_problem(seed=202)
    alpha = prob["alpha"] * 3.0  # strong signal to induce active trading

    opt_low_kappa = EnhancedIndexOptimizer(
        turnover_penalty_kappa=0.0005,
        impact_penalty_c=0.005,
    )
    opt_high_kappa = EnhancedIndexOptimizer(
        turnover_penalty_kappa=0.04,
        impact_penalty_c=0.005,
    )

    res_low = opt_low_kappa.solve(
        alpha=alpha,
        cov=prob["cov"],
        bench_weights=prob["w_b"],
        industry_matrix=prob["a_mat"],
        size_exposure=prob["size_vec"],
        w_prev=prob["w_prev"],
    )
    res_high = opt_high_kappa.solve(
        alpha=alpha,
        cov=prob["cov"],
        bench_weights=prob["w_b"],
        industry_matrix=prob["a_mat"],
        size_exposure=prob["size_vec"],
        w_prev=prob["w_prev"],
    )

    assert res_low.relaxed is False
    assert res_high.relaxed is False
    assert res_high.turnover < res_low.turnover


def test_optimizer_solver_cascade_scs_and_osqp() -> None:
    prob = _make_60_stock_problem(seed=303)
    for solver_name in ("SCS", "OSQP"):
        opt = EnhancedIndexOptimizer(solver_order=(solver_name,))
        res = opt.solve(
            alpha=prob["alpha"],
            cov=prob["cov"],
            bench_weights=prob["w_b"],
            industry_matrix=prob["a_mat"],
            size_exposure=prob["size_vec"],
            w_prev=prob["w_prev"],
        )
        assert res.solver_used == solver_name
        assert res.relaxed is False
        assert float(np.sum(res.weights)) == pytest.approx(1.0, abs=1e-7)
        assert float(np.min(res.weights)) >= -1e-9
        assert float(np.max(res.weights)) <= 0.03 + 1e-6


def test_optimizer_small_universe_auto_relaxes_max_weight() -> None:
    """When N * max_weight < 1.0 (e.g. N=20, max_weight=0.03), max_weight relaxes and sets relaxed=True."""
    rng = np.random.default_rng(55)
    n = 20
    industries = ["Bank", "Tech", "Consumer", "Pharma", "Industrial"] * 4
    log_mc = rng.normal(22.0, 0.7, size=n)
    w_b = np.full(n, 1.0 / n)
    a_mat, s_vec, _ = build_constraint_matrices(industries, log_mc, w_b)
    cov = np.eye(n) * 4e-4
    alpha = rng.normal(0.0, 0.01, size=n)

    opt = EnhancedIndexOptimizer(max_weight=0.03)
    res = opt.solve(
        alpha=alpha,
        cov=cov,
        bench_weights=w_b,
        industry_matrix=a_mat,
        size_exposure=s_vec,
        w_prev=w_b,
    )
    assert res.relaxed is True
    assert float(np.sum(res.weights)) == pytest.approx(1.0, abs=1e-8)
    assert float(np.min(res.weights)) >= -1e-10
    assert res.max_industry_active <= 0.02 + 1e-5
    assert res.abs_size_active <= 0.10 + 1e-5


def test_optimize_portfolio_series_schema_and_causality(
    sample_ashare_daily: pl.DataFrame,
    sample_ashare_universe: pl.DataFrame,
) -> None:
    cfg_path = Path("configs/portfolio.yaml")
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["backtest"]["rebalance_freq_days"] = 1

    dates = sorted(sample_ashare_daily["date"].unique().to_list())
    # Includes suspension days (d_idx 40, 41 for sh.600005)
    rebal_dates = dates[38:45]

    rng = np.random.default_rng(77)
    base_slice = sample_ashare_daily.filter(pl.col("date").is_in(rebal_dates)).select(
        ["date", "code"]
    )
    n_rows = base_slice.height
    pred_df = base_slice.with_columns(
        pl.lit("lgbm").alias("model"),
        pl.lit("val").alias("split"),
        pl.Series("pred", rng.normal(0.0, 0.015, size=n_rows)),
        pl.Series("label", rng.normal(0.0, 0.02, size=n_rows)),
    )
    pred_df = cast_polars_schema(pred_df, PREDICTION_SCHEMA)

    weights_df = optimize_portfolio_series(
        pred_df=pred_df,
        daily_df=sample_ashare_daily,
        universe_df=sample_ashare_universe,
        cfg=cfg,
    )

    validate_polars_schema(weights_df, PORTFOLIO_WEIGHT_SCHEMA)
    assert weights_df.height == pred_df.height

    per_day = weights_df.group_by("date").agg(
        pl.col("weight").sum().alias("w_sum"),
        pl.col("weight").min().alias("w_min"),
        pl.col("bench_weight").sum().alias("b_sum"),
    )
    for row in per_day.iter_rows(named=True):
        assert row["w_sum"] == pytest.approx(1.0, abs=1e-7)
        assert row["b_sum"] == pytest.approx(1.0, abs=1e-7)
        assert row["w_min"] >= -1e-10

    # Verify suspended stock sh.600005 holds constant weight on suspended dates d_idx 40 & 41
    susp_code = "sh.600005"
    susp_weights = (
        weights_df.filter(pl.col("code") == susp_code)
        .sort("date")
        .select(["date", "weight"])
        .to_dict(as_series=False)
    )
    w_by_date = dict(zip(susp_weights["date"], susp_weights["weight"]))
    assert w_by_date[dates[40]] == pytest.approx(w_by_date[dates[39]], abs=1e-7)
    assert w_by_date[dates[41]] == pytest.approx(w_by_date[dates[40]], abs=1e-7)

    # Strict causality check: perturb daily_df strictly AFTER cutoff_date
    cutoff_date = rebal_dates[3]
    perturbed_daily = sample_ashare_daily.with_columns(
        pl.when(pl.col("date") > cutoff_date)
        .then(pl.col("adj_close") * 3.5)
        .otherwise(pl.col("adj_close"))
        .alias("adj_close")
    )
    weights_perturbed = optimize_portfolio_series(
        pred_df=pred_df,
        daily_df=perturbed_daily,
        universe_df=sample_ashare_universe,
        cfg=cfg,
    )

    before_orig = (
        weights_df.filter(pl.col("date") <= cutoff_date)
        .sort(["date", "code"])["weight"]
        .to_numpy()
    )
    before_pert = (
        weights_perturbed.filter(pl.col("date") <= cutoff_date)
        .sort(["date", "code"])["weight"]
        .to_numpy()
    )
    assert np.allclose(before_orig, before_pert, atol=1e-12)


def test_optimize_portfolio_series_weekly_rebalance_and_causality(
    sample_ashare_daily: pl.DataFrame,
    sample_ashare_universe: pl.DataFrame,
) -> None:
    """Verify rebalance_freq_days=5 slices rebalance dates, matches schema, and is strictly causal."""
    cfg_path = Path("configs/portfolio.yaml")
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["backtest"]["rebalance_freq_days"] = 5

    dates = sorted(sample_ashare_daily["date"].unique().to_list())
    # 23 trading days -> pred_dates[::5] has 5 rebalance dates (indices 0, 5, 10, 15, 20)
    pred_dates = dates[30:53]
    expected_rebal_dates = pred_dates[::5]

    rng = np.random.default_rng(123)
    base_slice = sample_ashare_daily.filter(pl.col("date").is_in(pred_dates)).select(
        ["date", "code"]
    )
    n_rows = base_slice.height
    pred_df = base_slice.with_columns(
        pl.lit("lgbm").alias("model"),
        pl.lit("val").alias("split"),
        pl.Series("pred", rng.normal(0.0, 0.015, size=n_rows)),
        pl.Series("label", rng.normal(0.0, 0.02, size=n_rows)),
    )
    pred_df = cast_polars_schema(pred_df, PREDICTION_SCHEMA)

    weights_weekly = optimize_portfolio_series(
        pred_df=pred_df,
        daily_df=sample_ashare_daily,
        universe_df=sample_ashare_universe,
        cfg=cfg,
    )

    validate_polars_schema(weights_weekly, PORTFOLIO_WEIGHT_SCHEMA)
    actual_dates = sorted(weights_weekly["date"].unique().to_list())
    assert len(actual_dates) == len(expected_rebal_dates)
    assert actual_dates == expected_rebal_dates

    per_day = weights_weekly.group_by("date").agg(
        pl.col("weight").sum().alias("w_sum"),
        pl.col("weight").min().alias("w_min"),
        pl.col("bench_weight").sum().alias("b_sum"),
    )
    for row in per_day.iter_rows(named=True):
        assert row["w_sum"] == pytest.approx(1.0, abs=1e-7)
        assert row["b_sum"] == pytest.approx(1.0, abs=1e-7)
        assert row["w_min"] >= -1e-10

    # Strict causal perturbation invariance: mutate both daily_df and pred_df strictly AFTER cutoff t
    cutoff_date = pred_dates[11]  # keeps 3 rebalance dates <= t and 2 rebalance dates > t
    perturbed_daily = sample_ashare_daily.with_columns(
        pl.when(pl.col("date") > cutoff_date)
        .then(pl.col("adj_close") * 3.5)
        .otherwise(pl.col("adj_close"))
        .alias("adj_close"),
        pl.when(pl.col("date") > cutoff_date)
        .then(pl.col("float_mktcap") * 0.25)
        .otherwise(pl.col("float_mktcap"))
        .alias("float_mktcap"),
        pl.when(pl.col("date") > cutoff_date)
        .then(pl.col("turn") * 4.0)
        .otherwise(pl.col("turn"))
        .alias("turn"),
    )
    perturbed_pred = pred_df.with_columns(
        pl.when(pl.col("date") > cutoff_date)
        .then(-pl.col("pred") * 8.0)
        .otherwise(pl.col("pred"))
        .alias("pred")
    )

    weights_perturbed = optimize_portfolio_series(
        pred_df=perturbed_pred,
        daily_df=perturbed_daily,
        universe_df=sample_ashare_universe,
        cfg=cfg,
    )
    validate_polars_schema(weights_perturbed, PORTFOLIO_WEIGHT_SCHEMA)

    orig_le = weights_weekly.filter(pl.col("date") <= cutoff_date).sort(["date", "code"])
    pert_le = weights_perturbed.filter(pl.col("date") <= cutoff_date).sort(["date", "code"])
    assert orig_le.height == pert_le.height
    assert orig_le.height > 0
    assert np.array_equal(orig_le["weight"].to_numpy(), pert_le["weight"].to_numpy())
    assert np.array_equal(
        orig_le["bench_weight"].to_numpy(), pert_le["bench_weight"].to_numpy()
    )

    # Backward compatibility: default cfg=None uses rebalance_freq_days=1
    weights_default = optimize_portfolio_series(
        pred_df=pred_df.filter(pl.col("date").is_in(pred_dates[:6])),
        daily_df=sample_ashare_daily,
        universe_df=sample_ashare_universe,
        cfg=None,
    )
    validate_polars_schema(weights_default, PORTFOLIO_WEIGHT_SCHEMA)
    assert sorted(weights_default["date"].unique().to_list()) == pred_dates[:6]

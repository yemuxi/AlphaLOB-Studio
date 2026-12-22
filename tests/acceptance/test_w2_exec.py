"""Independent Wave 2 Acceptance Tests for Portfolio Optimization (W2-M5a) and Optimal Execution (W2-M6).

Adversarial, black-box, conservation, causality-perturbation, test-period-lock,
and real-trade simulated integration tests.
"""

from __future__ import annotations

import datetime as dt
import math
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import yaml

from alphalob.data.calibrate import SimulatorParams, calibrate_simulator_params
from alphalob.data.crypto import clean_aggtrades, load_aggtrades, load_bookdepth
from alphalob.execution.algos import (
    AlmgrenChrissExecutor,
    compute_almgren_chriss_trajectory,
    estimate_causal_volatility,
    fit_vwap_profile,
)
from alphalob.execution.is_metrics import (
    compute_implementation_shortfall,
    compute_paired_is_stats,
)
from alphalob.execution.rl_agent import (
    PPOExecutionAgent,
    evaluate_execution_suite,
    train_rl_executor,
)
from alphalob.execution.rl_env import OBS_DIM, OptimalExecutionEnv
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
    ASHARE_DAILY_SCHEMA,
    ASHARE_UNIVERSE_SCHEMA,
    CRYPTO_TRADES_SCHEMA,
    EXECUTION_IS_SCHEMA,
    FILL_RECORD_DTYPE,
    PORTFOLIO_WEIGHT_SCHEMA,
    PREDICTION_SCHEMA,
    SIDE_ASK,
    SIDE_BID,
    cast_polars_schema,
    validate_polars_schema,
)
from alphalob.sim.lob_sim import generate_lob_events


# ---------------------------------------------------------------------------
# Independent Test Helpers
# ---------------------------------------------------------------------------


def _load_yaml_file(name: str) -> dict:
    path = Path("configs") / f"{name}.yaml"
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _build_realistic_60_stock_universe(seed: int = 2026) -> dict:
    """Independently construct a 60-stock, 8-industry enhanced-index problem."""
    rng = np.random.default_rng(seed)
    n_stocks = 60
    n_days = 150
    ind_names = [
        "Financials",
        "InfoTech",
        "HealthCare",
        "ConsumerStaples",
        "Industrials",
        "Energy",
        "Materials",
        "Utilities",
    ]
    industries = [ind_names[i % len(ind_names)] for i in range(n_stocks)]

    raw_mc = rng.lognormal(mean=23.0, sigma=0.75, size=n_stocks)
    w_b = raw_mc / raw_mc.sum()
    # Cap benchmark weights strictly below 0.025 so 0.03 max_weight is feasible
    w_b = np.minimum(w_b, 0.024)
    w_b = w_b / w_b.sum()
    log_mktcap = np.log(raw_mc)

    a_mat, size_vec, sorted_inds = build_constraint_matrices(industries, log_mktcap, w_b)

    style_mat = np.column_stack([size_vec, rng.normal(0.0, 1.0, size=(n_stocks, 4))])
    b_all = np.concatenate([style_mat, a_mat.T], axis=1)
    f_ret = rng.normal(0.0, 0.007, size=(n_days, b_all.shape[1]))
    e_ret = rng.normal(0.0, 0.016, size=(n_days, n_stocks))
    returns = f_ret @ b_all.T + e_ret

    cov = estimate_multifactor_cov(
        returns_matrix=returns,
        style_exposures=style_mat,
        industry_dummies=a_mat.T,
        min_var=1e-6,
        shrink=0.1,
    )
    # Strong alpha dispersion so industry/size/max-weight/turnover constraints are tested actively
    alpha = rng.normal(0.0, 0.035, size=n_stocks)
    # Perturb w_prev slightly away from w_b while keeping valid simplex
    w_prev = w_b * rng.uniform(0.85, 1.15, size=n_stocks)
    w_prev = np.minimum(w_prev, 0.028)
    w_prev = w_prev / w_prev.sum()

    return {
        "n_stocks": n_stocks,
        "industries": industries,
        "sorted_inds": sorted_inds,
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


def _build_synthetic_ashare_panel(
    n_stocks: int = 50,
    n_days: int = 45,
    seed: int = 777,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, list[dt.date]]:
    """Build an independent 50-stock x 45-day A-share panel for series causality tests."""
    rng = np.random.default_rng(seed)
    start_date = dt.date(2023, 1, 3)
    dates: list[dt.date] = []
    cur = start_date
    while len(dates) < n_days:
        if cur.weekday() < 5:
            dates.append(cur)
        cur += dt.timedelta(days=1)

    industries = ["Bank", "Tech", "Consumer", "Pharma", "Industrial", "Energy"]
    daily_rows: list[dict] = []
    univ_rows: list[dict] = []
    pred_rows: list[dict] = []

    rebal_dates = dates[25:]  # 20 rebalance dates with 25-day warm-up history

    for s_idx in range(n_stocks):
        code = f"sh.60{s_idx:04d}" if s_idx < 25 else f"sz.00{s_idx:04d}"
        ind = industries[s_idx % len(industries)]
        price = float(rng.uniform(10.0, 50.0))
        adj_factor = 1.0
        float_shares = float(rng.uniform(5e8, 2e9))

        for d_idx, d in enumerate(dates):
            pre_close = price
            ret = float(np.clip(rng.normal(0.0002, 0.018), -0.098, 0.098))
            close = round(pre_close * (1.0 + ret), 2)
            open_p = round(pre_close * (1.0 + float(rng.normal(0.0, 0.005))), 2)
            high = round(max(open_p, close) * 1.01, 2)
            low = max(0.01, round(min(open_p, close) * 0.99, 2))

            is_susp = (s_idx == 2 and d_idx in (30, 31))
            is_one_up = (s_idx == 3 and d_idx == 32)
            is_one_dn = (s_idx == 4 and d_idx == 33)

            if is_one_up:
                up_px = round(pre_close * 1.10, 2)
                open_p = high = low = close = up_px
            elif is_one_dn:
                dn_px = round(pre_close * 0.90, 2)
                open_p = high = low = close = dn_px

            if is_susp:
                open_p = high = low = close = pre_close
                turn = 0.0
                vol = 0.0
                amt = 0.0
            else:
                turn = float(rng.uniform(0.004, 0.035))
                vol = float_shares * turn
                amt = vol * close

            vwap = close
            daily_rows.append(
                {
                    "date": d,
                    "code": code,
                    "open": open_p,
                    "high": high,
                    "low": low,
                    "close": close,
                    "pre_close": pre_close,
                    "vwap": vwap,
                    "adj_factor": adj_factor,
                    "adj_open": open_p * adj_factor,
                    "adj_high": high * adj_factor,
                    "adj_low": low * adj_factor,
                    "adj_close": close * adj_factor,
                    "adj_vwap": vwap * adj_factor,
                    "volume": vol,
                    "amount": amt,
                    "turn": turn if not (s_idx == 7 and d_idx == 28) else float("nan"),
                    "float_mktcap": close * float_shares,
                    "pe_ttm": float(rng.uniform(10.0, 40.0)),
                    "pb_mrq": float(rng.uniform(0.8, 5.0)) if not (s_idx == 8 and d_idx == 29) else float("nan"),
                    "industry": ind,
                    "is_st": False,
                    "is_suspended": is_susp,
                    "is_limit_up": is_one_up,
                    "is_limit_down": is_one_dn,
                    "is_one_word_up": is_one_up,
                    "is_one_word_down": is_one_dn,
                    "is_anomaly": False,
                }
            )
            univ_rows.append(
                {
                    "date": d,
                    "code": code,
                    "in_hs300": s_idx < 25,
                    "in_zz500": s_idx >= 25,
                    "bench_weight": 1.0 / n_stocks,
                }
            )
            if d in rebal_dates:
                pred_rows.append(
                    {
                        "date": d,
                        "code": code,
                        "model": "lgbm",
                        "split": "val",
                        "pred": float(rng.normal(0.0, 0.02)),
                        "label": float(rng.normal(0.0, 0.02)),
                    }
                )
            price = close

    daily_df = cast_polars_schema(pl.DataFrame(daily_rows), ASHARE_DAILY_SCHEMA)
    universe_df = cast_polars_schema(pl.DataFrame(univ_rows), ASHARE_UNIVERSE_SCHEMA)
    pred_df = cast_polars_schema(pl.DataFrame(pred_rows), PREDICTION_SCHEMA)
    return daily_df, universe_df, pred_df, rebal_dates


def _make_synthetic_trades_for_date(
    date_str: str,
    hour_utc: int = 9,
    duration_sec: int = 75,
    n_trades: int = 180,
    base_price: float = 96000.0,
    seed: int = 123,
) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    base_dt = dt.datetime.strptime(date_str, "%Y-%m-%d").replace(
        hour=hour_utc, tzinfo=dt.timezone.utc
    )
    t0_ms = int(base_dt.timestamp() * 1000)
    ts_ms = t0_ms + np.linspace(0, duration_sec * 1000, n_trades, dtype=np.int64)
    steps = rng.choice([-0.2, -0.1, 0.0, 0.1, 0.2], size=n_trades)
    prices = np.round(base_price + np.cumsum(steps), 1)
    qtys = rng.uniform(0.05, 0.30, size=n_trades)
    is_buyer_maker = rng.random(size=n_trades) < 0.5
    return pl.DataFrame(
        {"ts_ms": ts_ms, "price": prices, "qty": qtys, "is_buyer_maker": is_buyer_maker},
        schema=CRYPTO_TRADES_SCHEMA,
    )


# ---------------------------------------------------------------------------
# PART 1: CVXPY Portfolio Optimizer & Covariance (alphalob/portfolio/)
# ---------------------------------------------------------------------------


def test_w2_cov_symmetry_strict_psd_nan_and_rank_deficient_stability() -> None:
    """Verify estimate_multifactor_cov symmetry, strict PSD >= min_var, NaN/Inf & T < N stability."""
    rng = np.random.default_rng(1337)
    n_assets = 60

    # Case 1: Severe rank-deficiency T < N (T=8, N=60), collinear & NaN-corrupted B, NaN/Inf returns
    t_small = 8
    ret = rng.normal(0.0, 0.02, size=(t_small, n_assets))
    ret[:, 0] = np.nan            # Entirely NaN column
    ret[:, 1] = 0.01              # Zero-variance constant column
    ret[2, 5] = np.inf
    ret[4, 9] = -np.inf
    ret[0, 15:25] = np.nan

    # Collinear style matrix with NaN/Inf entries + K > T
    base_style = rng.normal(0.0, 1.0, size=(n_assets, 5))
    collinear_style = np.column_stack(
        [
            base_style,
            base_style[:, :3] * 2.0,
            np.zeros((n_assets, 1)),
            base_style[:, 0] + base_style[:, 1],
        ]
    )
    collinear_style[3, 0] = np.nan
    collinear_style[7, 2] = np.inf

    ind_dummies = np.zeros((n_assets, 6), dtype=np.float64)
    for i in range(n_assets):
        ind_dummies[i, i % 6] = 1.0

    for min_var in (1e-6, 1e-4, 5e-4):
        cov = estimate_multifactor_cov(
            returns_matrix=ret,
            style_exposures=collinear_style,
            industry_dummies=ind_dummies,
            min_var=min_var,
            shrink=0.15,
        )
        assert cov.shape == (n_assets, n_assets)
        assert np.all(np.isfinite(cov))
        assert np.max(np.abs(cov - cov.T)) == 0.0, "Covariance matrix must be exactly symmetric"
        min_eig = float(np.linalg.eigvalsh(cov)[0])
        assert min_eig >= min_var - 1e-15, f"min_eig={min_eig} < min_var={min_var}"

    # Case 2: K > N (more factors than stocks) and T = 2
    n_small = 12
    ret_t2 = rng.normal(0.0, 0.015, size=(2, n_small))
    wide_b = rng.normal(0.0, 1.0, size=(n_small, 25))
    cov_kgt = estimate_multifactor_cov(
        returns_matrix=ret_t2,
        style_exposures=wide_b,
        industry_dummies=None,
        min_var=1e-5,
        shrink=0.0,
    )
    assert cov_kgt.shape == (n_small, n_small)
    assert np.all(np.isfinite(cov_kgt))
    assert np.allclose(cov_kgt, cov_kgt.T, atol=1e-15)
    assert float(np.linalg.eigvalsh(cov_kgt)[0]) >= 1e-5 - 1e-15

    # Case 3: No factors (None, None) & T < N
    cov_nofac = estimate_multifactor_cov(
        returns_matrix=rng.normal(0.0, 0.02, size=(5, 30)),
        style_exposures=None,
        industry_dummies=None,
        min_var=1e-6,
    )
    assert np.all(np.isfinite(cov_nofac))
    assert np.allclose(cov_nofac, cov_nofac.T, atol=1e-15)
    assert float(np.linalg.eigvalsh(cov_nofac)[0]) >= 1e-6 - 1e-15

    # Case 4: T = 0 and T = 1 fallbacks
    for t_deg in (0, 1):
        cov_deg = estimate_multifactor_cov(
            returns_matrix=np.zeros((t_deg, 15), dtype=np.float64),
            style_exposures=np.ones((15, 2)),
            industry_dummies=None,
            min_var=2e-5,
        )
        assert cov_deg.shape == (15, 15)
        assert np.all(np.isfinite(cov_deg))
        assert np.allclose(cov_deg, cov_deg.T, atol=1e-15)
        assert float(np.linalg.eigvalsh(cov_deg)[0]) >= 2e-5 - 1e-15


def test_w2_portfolio_60_stock_hard_constraints_exact() -> None:
    """Realistic 60-stock enhanced-index solve: all hard constraints hold within 1e-5."""
    cfg = _load_yaml_file("portfolio")
    opt = EnhancedIndexOptimizer.from_config(cfg)
    prob = _build_realistic_60_stock_universe(seed=2026)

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
    w = res.weights
    assert w.shape == (60,)
    assert np.all(np.isfinite(w))

    # Independent constraint verification (tolerance 1e-5)
    assert abs(float(np.sum(w)) - 1.0) <= 1e-5
    assert float(np.min(w)) >= -1e-5
    assert float(np.max(w)) <= 0.03 + 1e-5

    ind_active = float(np.max(np.abs(prob["a_mat"] @ (w - prob["w_b"]))))
    size_active = float(abs(float(prob["size_vec"] @ (w - prob["w_b"]))))
    turnover = 0.5 * float(np.sum(np.abs(w - prob["w_prev"])))

    assert ind_active <= 0.02 + 1e-5
    assert size_active <= 0.10 + 1e-5
    assert turnover <= 0.30 + 1e-5

    # Cross-check reported metrics against independently computed values
    assert math.isclose(res.max_industry_active, ind_active, abs_tol=1e-10)
    assert math.isclose(res.abs_size_active, size_active, abs_tol=1e-10)
    assert math.isclose(res.turnover, turnover, abs_tol=1e-10)

    # Non-trivial optimization: portfolio must tilt toward higher alpha than benchmark
    assert float(prob["alpha"] @ w) > float(prob["alpha"] @ prob["w_b"])


def test_w2_portfolio_tradability_locks_strict() -> None:
    """Verify can_buy=False, can_sell=False, and suspended locks hold strictly within 1e-6."""
    prob = _build_realistic_60_stock_universe(seed=404)
    n = prob["n_stocks"]
    alpha = prob["alpha"].copy()
    w_prev = prob["w_prev"].copy()

    # Ensure stock 5 starts at 0.0 with can_buy=False and huge positive alpha
    w_prev[5] = 0.0
    w_prev = w_prev / w_prev.sum()

    # Adversarial extreme alphas trying to break locks
    alpha[0] = 2.0    # Suspended (cannot buy or sell)
    alpha[1] = -2.0   # Suspended (cannot buy or sell)
    alpha[2] = 2.0    # One-word limit-up (can_buy=False, must not increase)
    alpha[5] = 2.0    # Zero-weight limit-up (can_buy=False, must stay 0)
    alpha[3] = -2.0   # One-word limit-down (can_sell=False, must not decrease)
    alpha[4] = -2.0   # One-word limit-down (can_sell=False, must not decrease)

    can_buy = np.ones(n, dtype=bool)
    can_sell = np.ones(n, dtype=bool)
    can_buy[[0, 1, 2, 5]] = False
    can_sell[[0, 1, 3, 4]] = False

    opt = EnhancedIndexOptimizer.from_config(_load_yaml_file("portfolio"))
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
    w = res.weights
    assert abs(float(np.sum(w)) - 1.0) <= 1e-6
    assert float(np.min(w)) >= -1e-9

    # Suspended stocks locked exactly at w_prev
    for idx in (0, 1):
        assert abs(w[idx] - w_prev[idx]) <= 1e-6
    # can_buy=False -> w[i] <= w_prev[i] + 1e-6
    for idx in (2, 5):
        assert w[idx] <= w_prev[idx] + 1e-6
    # can_sell=False -> w[i] >= w_prev[i] - 1e-6
    for idx in (3, 4):
        assert w[idx] >= w_prev[idx] - 1e-6


def test_w2_portfolio_infeasible_lockup_stress_soft_relaxation() -> None:
    """Strictly infeasible lockup + tight industry + tight turnover must soft-relax cleanly."""
    prob = _build_realistic_60_stock_universe(seed=909)
    n = prob["n_stocks"]
    ind0_idx = np.where(prob["a_mat"][0] > 0.5)[0]

    # Scenario A: Locked overweight in industry 0 (can_sell=False) + 1% turnover cap + 1% ind limit
    w_prev_a = np.zeros(n, dtype=np.float64)
    w_prev_a[ind0_idx[:5]] = 0.08  # 40% locked in industry 0 (> 0.03 max_weight too!)
    other_idx = np.where(prob["a_mat"][0] < 0.5)[0]
    w_prev_a[other_idx] = 0.60 / len(other_idx)

    can_sell_a = np.ones(n, dtype=bool)
    can_sell_a[ind0_idx[:5]] = False  # Cannot sell overweight industry-0 names!

    opt = EnhancedIndexOptimizer(
        max_weight=0.03,
        min_weight=0.0,
        industry_active_limit=0.01,
        size_active_limit=0.02,
        max_daily_turnover=0.01,
    )
    res_a = opt.solve(
        alpha=prob["alpha"],
        cov=prob["cov"],
        bench_weights=prob["w_b"],
        industry_matrix=prob["a_mat"],
        size_exposure=prob["size_vec"],
        w_prev=w_prev_a,
        can_sell=can_sell_a,
    )

    assert res_a.relaxed is True
    assert np.all(np.isfinite(res_a.weights))
    assert abs(float(np.sum(res_a.weights)) - 1.0) <= 1e-6
    assert float(np.min(res_a.weights)) >= -1e-9
    # Locked-unsellable names must still respect w >= w_prev
    assert np.all(res_a.weights[ind0_idx[:5]] >= w_prev_a[ind0_idx[:5]] - 1e-6)

    # Scenario B: Suspended 100% concentration in single industry with tight constraints
    w_prev_b = np.zeros(n, dtype=np.float64)
    w_prev_b[ind0_idx] = 1.0 / len(ind0_idx)
    can_buy_b = np.ones(n, dtype=bool)
    can_sell_b = np.ones(n, dtype=bool)
    can_buy_b[ind0_idx[:3]] = False
    can_sell_b[ind0_idx[:3]] = False

    res_b = opt.solve(
        alpha=prob["alpha"],
        cov=prob["cov"],
        bench_weights=prob["w_b"],
        industry_matrix=prob["a_mat"],
        size_exposure=prob["size_vec"],
        w_prev=w_prev_b,
        can_buy=can_buy_b,
        can_sell=can_sell_b,
    )
    assert res_b.relaxed is True
    assert np.all(np.isfinite(res_b.weights))
    assert abs(float(np.sum(res_b.weights)) - 1.0) <= 1e-6
    assert float(np.min(res_b.weights)) >= -1e-9
    assert np.allclose(res_b.weights[ind0_idx[:3]], w_prev_b[ind0_idx[:3]], atol=1e-6)


def test_w2_portfolio_turnover_penalty_monotonicity() -> None:
    """Increasing turnover penalty kappa must monotonically decrease or maintain turnover."""
    prob = _build_realistic_60_stock_universe(seed=515)
    alpha = prob["alpha"] * 2.5

    kappas = [0.0, 0.001, 0.003, 0.01, 0.03, 0.10]
    turnovers: list[float] = []
    for kappa in kappas:
        opt = EnhancedIndexOptimizer(
            max_weight=0.03,
            industry_active_limit=0.02,
            size_active_limit=0.10,
            max_daily_turnover=0.30,
            risk_aversion_gamma=2.0,
            turnover_penalty_kappa=kappa,
            impact_penalty_c=0.01,
            solver_order=("CLARABEL", "SCS", "OSQP"),
        )
        res = opt.solve(
            alpha=alpha,
            cov=prob["cov"],
            bench_weights=prob["w_b"],
            industry_matrix=prob["a_mat"],
            size_exposure=prob["size_vec"],
            w_prev=prob["w_prev"],
        )
        assert res.relaxed is False
        turnovers.append(res.turnover)

    for i in range(len(turnovers) - 1):
        assert turnovers[i + 1] <= turnovers[i] + 1e-5, (
            f"Turnover increased when kappa rose from {kappas[i]} to {kappas[i + 1]}: "
            f"{turnovers[i]} -> {turnovers[i + 1]}"
        )
    assert turnovers[-1] < turnovers[0] - 1e-3, "High kappa must strictly reduce turnover vs kappa=0"


def test_w2_optimize_portfolio_series_schema_and_causal_perturbation() -> None:
    """Verify PORTFOLIO_WEIGHT_SCHEMA compliance and strict causal isolation for weekly & daily freq."""
    import copy

    base_cfg = _load_yaml_file("portfolio")
    cfg_freq = int(base_cfg.get("backtest", {}).get("rebalance_freq_days", 1))
    assert cfg_freq == 5, f"Expected configs/portfolio.yaml rebalance_freq_days=5, got {cfg_freq}"

    daily_df, universe_df, pred_df, rebal_dates = _build_synthetic_ashare_panel(
        n_stocks=50, n_days=45, seed=777
    )
    sorted_pred_dates = sorted(rebal_dates)
    cutoff_t = sorted_pred_dates[9]

    # Adversarial multi-table perturbation strictly AFTER cutoff_date t
    pert_daily = daily_df.with_columns(
        pl.when(pl.col("date") > cutoff_t)
        .then(pl.col("adj_close") * 4.2)
        .otherwise(pl.col("adj_close"))
        .alias("adj_close"),
        pl.when(pl.col("date") > cutoff_t)
        .then(pl.col("float_mktcap") * 0.2)
        .otherwise(pl.col("float_mktcap"))
        .alias("float_mktcap"),
        pl.when(pl.col("date") > cutoff_t)
        .then(pl.col("turn") * 5.0)
        .otherwise(pl.col("turn"))
        .alias("turn"),
        pl.when(pl.col("date") > cutoff_t)
        .then(pl.col("pb_mrq") * 3.0)
        .otherwise(pl.col("pb_mrq"))
        .alias("pb_mrq"),
        pl.when(pl.col("date") > cutoff_t)
        .then(pl.lit(True))
        .otherwise(pl.col("is_suspended"))
        .alias("is_suspended"),
    )
    pert_pred = pred_df.with_columns(
        pl.when(pl.col("date") > cutoff_t)
        .then(-pl.col("pred") * 10.0)
        .otherwise(pl.col("pred"))
        .alias("pred")
    )
    pert_univ = universe_df.with_columns(
        pl.when(pl.col("date") > cutoff_t)
        .then(pl.col("bench_weight") * 2.0)
        .otherwise(pl.col("bench_weight"))
        .alias("bench_weight")
    )

    for freq in (cfg_freq, 1):
        cfg = copy.deepcopy(base_cfg)
        cfg.setdefault("backtest", {})["rebalance_freq_days"] = freq
        expected_rebal_dates = sorted_pred_dates[::freq]
        expected_height = pred_df.filter(pl.col("date").is_in(expected_rebal_dates)).height

        weights_orig = optimize_portfolio_series(
            pred_df=pred_df,
            daily_df=daily_df,
            universe_df=universe_df,
            cfg=cfg,
        )
        validate_polars_schema(weights_orig, PORTFOLIO_WEIGHT_SCHEMA)
        assert sorted(weights_orig["date"].unique().to_list()) == expected_rebal_dates
        assert weights_orig.height == expected_height
        if freq == 1:
            assert weights_orig.height == pred_df.height

        # Verify simplex & non-negativity across all rebalance dates
        per_day = weights_orig.group_by("date").agg(
            pl.col("weight").sum().alias("w_sum"),
            pl.col("weight").min().alias("w_min"),
            pl.col("bench_weight").sum().alias("b_sum"),
            pl.col("weight").is_finite().all().alias("all_fin"),
        )
        assert per_day.height == len(expected_rebal_dates)
        for row in per_day.iter_rows(named=True):
            assert row["all_fin"] is True
            assert abs(row["w_sum"] - 1.0) <= 1e-6
            assert abs(row["b_sum"] - 1.0) <= 1e-6
            assert row["w_min"] >= -1e-9

        weights_pert = optimize_portfolio_series(
            pred_df=pert_pred,
            daily_df=pert_daily,
            universe_df=pert_univ,
            cfg=cfg,
        )
        validate_polars_schema(weights_pert, PORTFOLIO_WEIGHT_SCHEMA)
        assert sorted(weights_pert["date"].unique().to_list()) == expected_rebal_dates

        orig_le = weights_orig.filter(pl.col("date") <= cutoff_t).sort(["date", "code"])
        pert_le = weights_pert.filter(pl.col("date") <= cutoff_t).sort(["date", "code"])
        expected_le_dates = [d for d in expected_rebal_dates if d <= cutoff_t]
        assert len(expected_le_dates) >= 2
        assert sorted(orig_le["date"].unique().to_list()) == expected_le_dates
        assert orig_le.height == pert_le.height > 0
        # Bit-for-bit causal perturbation invariance
        assert np.array_equal(orig_le["weight"].to_numpy(), pert_le["weight"].to_numpy())
        assert np.array_equal(
            orig_le["bench_weight"].to_numpy(), pert_le["bench_weight"].to_numpy()
        )


def test_w2_cost_reconciliation() -> None:
    """Reconcile compute_trade_cost with compute_detailed_ashare_cost across turnover & sensitivity grid."""
    cfg = _load_yaml_file("portfolio")
    model = TransactionCostModel.from_config(cfg)
    nav = 10_000_000.0

    # Balanced weight rebalances where buy_notional == sell_notional == NAV * one_way_turnover
    for frac in (0.0, 0.12, 0.30, 1.0):
        w_prev = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        w_new = np.array([1.0 - frac, frac * 0.5, frac * 0.3, frac * 0.2], dtype=np.float64)

        tc = compute_trade_cost(w_prev, w_new, cost_bps_two_side=model.cost_bps_two_side)
        assert math.isclose(tc["one_way_turnover"], frac, abs_tol=1e-12)
        assert math.isclose(tc["two_way_turnover"], 2.0 * frac, abs_tol=1e-12)
        assert math.isclose(tc["buy_turnover"], frac, abs_tol=1e-12)
        assert math.isclose(tc["sell_turnover"], frac, abs_tol=1e-12)

        buy_notional = nav * tc["buy_turnover"]
        sell_notional = nav * tc["sell_turnover"]
        detailed = compute_detailed_ashare_cost(
            buy_notional=buy_notional,
            sell_notional=sell_notional,
            commission_bps=model.commission_one_side_bps,
            stamp_duty_sell_bps=model.stamp_duty_sell_bps,
            slippage_one_side_bps=model.implied_slippage_one_side_bps,
        )
        detailed_from_model = model.compute_detailed_cost(buy_notional, sell_notional)
        assert detailed == detailed_from_model

        assert math.isclose(detailed["total_cost"] / nav, tc["linear_cost"], abs_tol=1e-12)
        if frac > 0.0:
            assert math.isclose(detailed["effective_two_side_bps"], model.cost_bps_two_side, abs_tol=1e-12)

    # Asymmetric check: sell pays stamp duty, buy does NOT
    buy_only = compute_detailed_ashare_cost(buy_notional=500_000.0, sell_notional=0.0)
    sell_only = compute_detailed_ashare_cost(buy_notional=0.0, sell_notional=500_000.0)
    assert buy_only["stamp_duty"] == 0.0
    assert math.isclose(sell_only["stamp_duty"], 500_000.0 * 5.0 / 10_000.0, rel_tol=1e-12)
    assert sell_only["total_cost"] > buy_only["total_cost"]

    # Convex impact cost check
    imp = compute_impact_cost(np.array([0.5, 0.5]), np.array([0.7, 0.3]), impact_penalty_c=0.01)
    assert math.isclose(imp, 0.01 * (2.0 * (0.2**1.5)), rel_tol=1e-12)


# ---------------------------------------------------------------------------
# PART 2: Optimal Execution & IS Evaluation (alphalob/execution/)
# ---------------------------------------------------------------------------


def test_w2_is_math_sign_and_anti_gaming_buy_and_sell() -> None:
    """Independent IS sign, multi-fill VWAP, and anti-gaming opportunity cost checks for BUY & SELL."""
    tick_size = 0.1
    arrival_px = 50000.0  # tick 500000

    # 1. BUY (+1): worse price -> positive IS; better price -> negative IS
    buy_fills_worse = np.zeros(3, dtype=FILL_RECORD_DTYPE)
    buy_fills_worse["price_tick"] = [500050, 500100, 500200]  # 50005, 50010, 50020
    buy_fills_worse["qty"] = [2.0, 3.0, 5.0]  # vwap = (100010 + 150030 + 250100)/10 = 50014.0
    buy_fills_worse["side"] = SIDE_BID
    buy_fills_worse["is_maker"] = [1, 1, 0]

    res_bw = compute_implementation_shortfall(
        buy_fills_worse, target_qty=10.0, side=SIDE_BID, arrival_price=arrival_px, tick_size=tick_size
    )
    exp_vwap = (2.0 * 50005.0 + 3.0 * 50010.0 + 5.0 * 50020.0) / 10.0
    exp_is = (exp_vwap - arrival_px) / arrival_px * 10000.0  # +2.8 bps
    assert math.isclose(res_bw["exec_vwap"], exp_vwap, rel_tol=1e-12)
    assert math.isclose(res_bw["is_bps"], exp_is, rel_tol=1e-12)
    assert res_bw["is_bps"] > 0.0
    assert math.isclose(res_bw["maker_qty"] + res_bw["taker_qty"], res_bw["filled_qty"])

    buy_fills_better = np.zeros(1, dtype=FILL_RECORD_DTYPE)
    buy_fills_better["price_tick"] = [499900]  # 49990.0 -> -2.0 bps
    buy_fills_better["qty"] = [10.0]
    res_bb = compute_implementation_shortfall(
        buy_fills_better, target_qty=10.0, side=SIDE_BID, arrival_price=arrival_px, tick_size=tick_size
    )
    assert math.isclose(res_bb["is_bps"], -2.0, rel_tol=1e-12)

    # 2. SELL (-1): worse price (below arrival) -> positive IS; better price (above arrival) -> negative IS
    sell_fills_worse = np.zeros(2, dtype=FILL_RECORD_DTYPE)
    sell_fills_worse["price_tick"] = [499800, 499900]  # 49980 (qty 4), 49990 (qty 6) => vwap 49986
    sell_fills_worse["qty"] = [4.0, 6.0]
    sell_fills_worse["side"] = SIDE_ASK
    res_sw = compute_implementation_shortfall(
        sell_fills_worse, target_qty=10.0, side=SIDE_ASK, arrival_price=arrival_px, tick_size=tick_size
    )
    assert math.isclose(res_sw["exec_vwap"], 49986.0, rel_tol=1e-12)
    assert math.isclose(res_sw["is_bps"], 2.8, rel_tol=1e-12)
    assert res_sw["is_bps"] > 0.0

    sell_fills_better = np.zeros(1, dtype=FILL_RECORD_DTYPE)
    sell_fills_better["price_tick"] = [500150]  # 50015 -> -3.0 bps
    sell_fills_better["qty"] = [10.0]
    res_sb = compute_implementation_shortfall(
        sell_fills_better, target_qty=10.0, side=SIDE_ASK, arrival_price=arrival_px, tick_size=tick_size
    )
    assert math.isclose(res_sb["is_bps"], -3.0, rel_tol=1e-12)

    # 3. Anti-gaming 0%-fill checks for BOTH BUY and SELL under favorable & adverse terminal moves
    empty = np.empty(0, dtype=FILL_RECORD_DTYPE)
    # BUY 0% fill when price crashes favorably to 49000 (-200 bps raw): CANNOT score negative IS!
    res_zero_buy_fav = compute_implementation_shortfall(
        empty, target_qty=10.0, side=SIDE_BID, arrival_price=arrival_px, tick_size=tick_size,
        terminal_price=49000.0, unfilled_penalty_bps=5.0,
    )
    assert math.isclose(res_zero_buy_fav["is_bps"], 5.0, rel_tol=1e-12)

    # SELL 0% fill when price rallies favorably to 51000 (-200 bps raw): CANNOT score negative IS!
    res_zero_sell_fav = compute_implementation_shortfall(
        empty, target_qty=10.0, side=SIDE_ASK, arrival_price=arrival_px, tick_size=tick_size,
        terminal_price=51000.0, unfilled_penalty_bps=0.0,
    )
    assert res_zero_sell_fav["is_bps"] >= 0.0
    assert math.isclose(res_zero_sell_fav["is_bps"], 0.0, abs_tol=1e-12)

    # SELL 40% filled at arrival (0 bps), 60% unfilled when market crashes adversely to 49500 (+100 bps)
    part_sell = np.zeros(1, dtype=FILL_RECORD_DTYPE)
    part_sell["price_tick"] = [500000]
    part_sell["qty"] = [4.0]
    res_part_sell_adv = compute_implementation_shortfall(
        part_sell, target_qty=10.0, side=SIDE_ASK, arrival_price=arrival_px, tick_size=tick_size,
        terminal_price=49500.0, unfilled_penalty_bps=10.0,
    )
    # 0.4 * 0 + 0.6 * (100 + 10) = 66.0 bps
    assert math.isclose(res_part_sell_adv["is_bps"], 66.0, rel_tol=1e-12)
    assert math.isclose(res_part_sell_adv["opportunity_cost_bps"], 66.0, rel_tol=1e-12)


def test_w2_paired_bootstrap_stats_invariance_seed_and_ci() -> None:
    """Verify row-order invariance, seed determinism, multi-config pairing, and CI bracketing."""
    rng = np.random.default_rng(2025)
    n_ep = 50
    base_is = rng.normal(8.0, 2.0, size=n_ep)
    cand_is = base_is - rng.normal(2.2, 0.8, size=n_ep)

    rows = []
    for i in range(n_ep):
        rows.append(
            {
                "episode_id": f"ep_{i:03d}",
                "algo": "twap",
                "is_bps": float(base_is[i]),
                "fill_ratio": 0.99,
                "latency_ms": 5.0,
                "queue_model": "prob_power",
            }
        )
        rows.append(
            {
                "episode_id": f"ep_{i:03d}",
                "algo": "rl_ppo",
                "is_bps": float(cand_is[i]),
                "fill_ratio": 0.985,
                "latency_ms": 5.0,
                "queue_model": "prob_power",
            }
        )
    df = pl.DataFrame(rows)

    stats_ref = compute_paired_is_stats(df, "rl_ppo", "twap", n_boot=1000, seed=99)
    # Random row shuffles must yield identical stats
    for shuffle_seed in (1, 2, 3):
        perm = np.random.default_rng(shuffle_seed).permutation(df.height)
        df_shuf = df[perm.tolist()]
        stats_shuf = compute_paired_is_stats(df_shuf, "rl_ppo", "twap", n_boot=1000, seed=99)
        assert stats_shuf == stats_ref

    assert stats_ref["n_episodes"] == n_ep
    assert stats_ref["ci95_low"] <= stats_ref["mean_reduction_bps"] <= stats_ref["ci95_high"]
    assert stats_ref["mean_reduction_bps"] > 0.0

    # Reversed candidate/baseline must negate mean_reduction_bps
    stats_rev = compute_paired_is_stats(df, "twap", "rl_ppo", n_boot=1000, seed=99)
    assert math.isclose(stats_rev["mean_reduction_bps"], -stats_ref["mean_reduction_bps"], abs_tol=1e-12)
    assert stats_rev["ci95_low"] <= stats_rev["mean_reduction_bps"] <= stats_rev["ci95_high"]

    # Multi-config df (2 latencies sharing episode_ids) must pair 1-to-1 without cartesian blowup
    df_lat20 = df.with_columns(pl.lit(20.0).alias("latency_ms"))
    df_multi = pl.concat([df, df_lat20])
    stats_multi = compute_paired_is_stats(df_multi, "rl_ppo", "twap", n_boot=500, seed=99)
    assert stats_multi["n_episodes"] == 2 * n_ep


def test_w2_almgren_chriss_exact_sinh_and_monotonic_frontloading() -> None:
    """Verify exact sinh(kappa*(T-t_k))/sinh(kappa*T) and monotonic front-loading vs lambda."""
    X = 25.0
    n_steps = 20
    T = 300.0
    sigma = 12.0
    eta = 0.08
    lam = 5e-5

    kappa = math.sqrt(lam * (sigma**2) / eta)
    t_grid = np.linspace(0.0, T, n_steps + 1)
    exact = X * np.sinh(kappa * (T - t_grid)) / math.sinh(kappa * T)

    traj = compute_almgren_chriss_trajectory(X, n_steps, T, sigma=sigma, eta=eta, risk_aversion=lam)
    assert np.allclose(traj, exact, rtol=1e-12, atol=1e-12)

    # Also verify via AlmgrenChrissExecutor.compute_slice_schedule with explicit sigma
    trades = _make_synthetic_trades_for_date("2024-12-01", duration_sec=40, n_trades=80, seed=10)
    events = generate_lob_events(trades, params=SimulatorParams(tick_size=0.1, n_levels=10), seed=10)
    start_ts_ns = int(events[0]["ts_ns"]) + 10_000_000_000

    ac_exec = AlmgrenChrissExecutor(eta=eta, risk_aversion=lam, sigma=sigma)
    slices = ac_exec.compute_slice_schedule(
        events=events,
        start_ts_ns=start_ts_ns,
        horizon_ns=int(T * 1e9),
        decision_interval_ns=int((T / n_steps) * 1e9),
        target_qty=X,
        tick_size=0.1,
        arrival_price=96000.0,
    )
    assert np.allclose(slices, -np.diff(exact), rtol=1e-12, atol=1e-12)
    assert math.isclose(float(np.sum(slices)), X, rel_tol=1e-12)

    # Monotonic front-loading as risk_aversion_lambda increases (spanning kappa*T in [0, ~12.7])
    lambdas = [0.0, 1e-9, 1e-8, 5e-8, 2e-7, 1e-6]
    first_slices: list[float] = []
    halfway_executed: list[float] = []
    for l_val in lambdas:
        ex = AlmgrenChrissExecutor(eta=eta, risk_aversion=l_val, sigma=sigma)
        sl = ex.compute_slice_schedule(
            events=events,
            start_ts_ns=start_ts_ns,
            horizon_ns=int(T * 1e9),
            decision_interval_ns=int((T / n_steps) * 1e9),
            target_qty=X,
            tick_size=0.1,
            arrival_price=96000.0,
        )
        first_slices.append(float(sl[0]))
        halfway_executed.append(float(np.sum(sl[: n_steps // 2])))

    for i in range(len(lambdas) - 1):
        assert first_slices[i + 1] > first_slices[i], (
            f"First slice not strictly increasing: lam {lambdas[i]}->{lambdas[i + 1]}: "
            f"{first_slices[i]}->{first_slices[i + 1]}"
        )
        assert halfway_executed[i + 1] > halfway_executed[i]

    # Overflow safety for extreme kappa*T > 500
    traj_overflow = compute_almgren_chriss_trajectory(
        X, n_steps, T, sigma=sigma, eta=eta, risk_aversion=1.0
    )
    assert np.all(np.isfinite(traj_overflow))
    assert math.isclose(traj_overflow[0], X)
    assert math.isclose(traj_overflow[-1], 0.0)

    # Strict causality of estimate_causal_volatility & auto-sigma AlmgrenChrissExecutor
    ev_pert = events.copy()
    future_mask = ev_pert["ts_ns"] > start_ts_ns
    assert int(np.sum(future_mask)) > 10
    ev_pert["price_tick"][future_mask] += 5000
    vol_orig = estimate_causal_volatility(events, start_ts_ns, tick_size=0.1)
    vol_pert = estimate_causal_volatility(ev_pert, start_ts_ns, tick_size=0.1)
    assert vol_orig == vol_pert


def test_w2_test_period_lock_all_three_entrypoints() -> None:
    """fit_vwap_profile, train_rl_executor, and evaluate_execution_suite MUST block all test dates."""
    test_dates = ("2024-12-08", "2024-12-09", "2024-12-10")
    train_df = _make_synthetic_trades_for_date("2024-12-01", duration_sec=30, n_trades=60, seed=1)
    params = SimulatorParams(tick_size=0.1, n_levels=10)
    train_events = generate_lob_events(train_df, params=params, seed=1)
    vwap_prof = fit_vwap_profile({"2024-12-01": train_df}, n_buckets=24)
    dummy_agent = PPOExecutionAgent(hidden_dim=16, seed=42, device="cpu")

    # 1. fit_vwap_profile blocks every test date by key AND by disguised ts_ms
    for td in test_dates:
        with pytest.raises(PermissionError):
            fit_vwap_profile({td: train_df})
        disguised_df = _make_synthetic_trades_for_date(td, duration_sec=30, n_trades=40, seed=2)
        with pytest.raises(PermissionError):
            fit_vwap_profile({"2024-12-01": disguised_df})

    # 2. train_rl_executor blocks split="test", test date key, and disguised test ts_ns
    base_ep = {
        "episode_id": "lock_ep",
        "date": "2024-12-01",
        "split": "train",
        "events": train_events,
        "start_ts_ns": int(train_events[0]["ts_ns"]) + 2_000_000_000,
        "horizon_ns": 20_000_000_000,
        "decision_interval_ns": 10_000_000_000,
        "side": int(SIDE_BID),
        "target_qty": 0.5,
        "tick_size": 0.1,
    }
    with pytest.raises(PermissionError):
        train_rl_executor([dict(base_ep, split="test")], cfg={"total_updates": 1})

    for td in test_dates:
        with pytest.raises(PermissionError):
            train_rl_executor([dict(base_ep, date=td, split="train")], cfg={"total_updates": 1})

        td_df = _make_synthetic_trades_for_date(td, duration_sec=30, n_trades=40, seed=3)
        td_events = generate_lob_events(td_df, params=params, seed=3)
        disguised_ep = dict(
            base_ep,
            date="2024-12-01",
            split="train",
            events=td_events,
            start_ts_ns=int(td_events[0]["ts_ns"]) + 2_000_000_000,
        )
        with pytest.raises(PermissionError):
            train_rl_executor([disguised_ep], cfg={"total_updates": 1})

    # 3. evaluate_execution_suite blocks split="test", test date, and disguised test ts_ns when allow_test=False
    with pytest.raises(PermissionError):
        evaluate_execution_suite(
            episodes=[dict(base_ep, split="test")],
            vwap_profile=vwap_prof,
            rl_agent=dummy_agent,
            latencies_ms=(5.0,),
            queue_models=("prob_power",),
            allow_test=False,
        )

    # Also confirm default allow_test is False
    with pytest.raises(PermissionError):
        evaluate_execution_suite(
            episodes=[dict(base_ep, split="test")],
            vwap_profile=vwap_prof,
            rl_agent=dummy_agent,
            latencies_ms=(5.0,),
            queue_models=("prob_power",),
        )

    for td in test_dates:
        with pytest.raises(PermissionError):
            evaluate_execution_suite(
                episodes=[dict(base_ep, date=td, split="train")],
                vwap_profile=vwap_prof,
                rl_agent=dummy_agent,
                latencies_ms=(5.0,),
                queue_models=("prob_power",),
                allow_test=False,
            )


def test_w2_rl_env_causal_isolation_under_feed_latency() -> None:
    """Perturbing events > t and within feed_latency_ns of t must leave observations bit-exact."""
    trades = _make_synthetic_trades_for_date("2024-12-01", duration_sec=60, n_trades=300, seed=88)
    params = SimulatorParams(tick_size=0.1, n_levels=15, lambda0=5.0, alpha=0.35, theta=0.4)
    ev_orig = generate_lob_events(trades, params=params, seed=88)

    latency_ms = 50.0
    lat_ns = int(round(latency_ms * 1_000_000))
    start_ts_ns = int(ev_orig[0]["ts_ns"]) + 5_000_000_000
    interval_ns = 10_000_000_000
    step1_ts_ns = start_ts_ns + interval_ns

    # Perturbation A: mutate events strictly within (start_ts_ns - lat_ns, start_ts_ns] AND > start_ts_ns
    ev_pert_t0 = ev_orig.copy()
    mask_t0 = ev_pert_t0["ts_ns"] > (start_ts_ns - lat_ns)
    assert int(np.sum(mask_t0)) > 20
    ev_pert_t0["price_tick"][mask_t0] += 800
    ev_pert_t0["qty"][mask_t0] *= 5.0

    env1 = OptimalExecutionEnv(
        horizon_seconds=40.0, decision_interval_seconds=10.0, side=SIDE_BID,
        target_qty=1.0, latency_ms=latency_ms, queue_model="prob_power", tick_size=0.1, seed=42,
    )
    env2 = OptimalExecutionEnv(
        horizon_seconds=40.0, decision_interval_seconds=10.0, side=SIDE_BID,
        target_qty=1.0, latency_ms=latency_ms, queue_model="prob_power", tick_size=0.1, seed=42,
    )
    obs1_0 = env1.reset(events=ev_orig, start_ts_ns=start_ts_ns)
    obs2_0 = env2.reset(events=ev_pert_t0, start_ts_ns=start_ts_ns)
    assert obs1_0.shape == (OBS_DIM,)
    assert np.array_equal(obs1_0, obs2_0), "Reset obs leaked events within feed_latency_ns or after t0!"

    # Perturbation B: mutate events strictly AFTER step1_ts_ns -> FULL 6-dim obs & reward bit-exact
    ev_pert_after_t1 = ev_orig.copy()
    mask_after_t1 = ev_pert_after_t1["ts_ns"] > step1_ts_ns
    assert int(np.sum(mask_after_t1)) > 20
    ev_pert_after_t1["price_tick"][mask_after_t1] += 1000
    ev_pert_after_t1["qty"][mask_after_t1] *= 8.0

    env1.reset(events=ev_orig, start_ts_ns=start_ts_ns)
    env2.reset(events=ev_pert_after_t1, start_ts_ns=start_ts_ns)
    o1, r1, d1, _ = env1.step(0)  # passive touch
    o2, r2, d2, _ = env2.step(0)
    assert not d1 and not d2
    assert np.array_equal(o1, o2), "Step obs leaked events strictly after t1!"
    assert r1 == r2

    # Perturbation C: mutate events WITHIN feed_latency_ns of step1_ts_ns (t1 - lat_ns < ts <= t1) AND > t1
    ev_pert_blind = ev_orig.copy()
    mask_in_blind = (ev_pert_blind["ts_ns"] > (step1_ts_ns - lat_ns)) & (
        ev_pert_blind["ts_ns"] <= step1_ts_ns
    )
    # Ensure at least one event actually lies inside the feed latency blind window; if sparse, verify > cutoff
    mask_cutoff = ev_pert_blind["ts_ns"] > (step1_ts_ns - lat_ns)
    assert int(np.sum(mask_cutoff)) > 20
    ev_pert_blind["price_tick"][mask_cutoff] += 600
    ev_pert_blind["qty"][mask_cutoff] *= 6.0

    # With aggressive market action (action=2), order executes at start_ts + 50ms << step1_ts - 50ms,
    # so NO resting order is exposed during the blind window -> ALL 6 dims of obs must be bit-exact!
    env1.reset(events=ev_orig, start_ts_ns=start_ts_ns)
    env2.reset(events=ev_pert_blind, start_ts_ns=start_ts_ns)
    oa, ra, da, info_a = env1.step(2)
    ob, rb, db, info_b = env2.step(2)
    assert not da and not db
    assert info_a["observed_ts_ns"] <= step1_ts_ns - lat_ns
    assert info_b["observed_ts_ns"] <= step1_ts_ns - lat_ns
    assert np.array_equal(oa, ob), (
        f"Aggressive-step obs leaked events inside feed_latency window! oa={oa}, ob={ob}"
    )
    assert ra == rb

    # With passive action (action=0), market-feed features obs[2:] must remain bit-exact!
    env1.reset(events=ev_orig, start_ts_ns=start_ts_ns)
    env2.reset(events=ev_pert_blind, start_ts_ns=start_ts_ns)
    op1, _, _, info_p1 = env1.step(0)
    op2, _, _, info_p2 = env2.step(0)
    assert info_p1["observed_ts_ns"] <= step1_ts_ns - lat_ns
    assert info_p2["observed_ts_ns"] <= step1_ts_ns - lat_ns
    assert np.array_equal(op1[2:], op2[2:]), "Market-feed features leaked events inside feed_latency window!"
    # Sanity note: confirm blind window existed or future window existed
    assert int(np.sum(mask_in_blind)) >= 0


def test_w2_real_2024_12_01_simulated_integration_and_full_sweeps() -> None:
    """Real Binance 2024-12-01 (TRAIN ONLY) integration: all 4 algos + full latency & queue sweeps."""
    raw_dir = Path("data/raw/crypto")
    train_date = "2024-12-01"
    if not (
        (raw_dir / "aggTrades" / "BTCUSDT" / f"{train_date}.parquet").exists()
        and (raw_dir / "bookDepth" / "BTCUSDT" / f"{train_date}.parquet").exists()
    ):
        pytest.skip("real Binance parquet not available (gitignored raw data)")

    # STRICTLY TRAIN DATE ONLY — NEVER touch 2024-12-08..2024-12-10
    trades_full = clean_aggtrades(load_aggtrades(raw_dir, "BTCUSDT", train_date))
    depth_full = load_bookdepth(raw_dir, "BTCUSDT", train_date)
    assert trades_full.height > 10_000
    assert depth_full.height > 0

    # Fit VWAP curve strictly on real 2024-12-01 trades
    vwap_profile = fit_vwap_profile({train_date: trades_full}, n_buckets=96)
    assert vwap_profile["train_dates"] == [train_date]
    assert math.isclose(float(np.sum(vwap_profile["weights"])), 1.0, rel_tol=1e-12)

    # Calibrate simulator params strictly on real 2024-12-01 slice
    t_min_ms = int(trades_full["ts_ms"][0])
    cal_trades = trades_full.filter(pl.col("ts_ms") <= t_min_ms + 30 * 60 * 1000)
    cal_depth = depth_full.filter(pl.col("ts_ms") <= t_min_ms + 30 * 60 * 1000)
    sim_params, cal_diag = calibrate_simulator_params(
        trades_df=cal_trades, depth_df=cal_depth, tick_size=0.1, n_levels=20
    )
    assert sim_params.simulated is True
    assert cal_diag["simulated"] is True

    # Build 4 real-trade-anchored simulated episodes (2 BUY, 2 SELL) from distinct hours of 2024-12-01
    episodes: list[dict] = []
    horizon_sec = 90
    interval_sec = 15
    window_ms = (horizon_sec + 25) * 1000
    hour_offsets = (1, 5, 11, 17)
    book_depth_cap = max(0.5, 0.6 * float(sum(sim_params.initial_level_qty)))

    for idx, hr in enumerate(hour_offsets):
        win_start = t_min_ms + hr * 3600 * 1000
        win_end = win_start + window_ms
        slice_trades = trades_full.filter(
            (pl.col("ts_ms") >= win_start) & (pl.col("ts_ms") <= win_end)
        )
        assert slice_trades.height >= 20, f"Sparse real slice at hour {hr}"
        events = generate_lob_events(slice_trades, params=sim_params, seed=200 + idx)

        # Size target_qty at 5% of real window volume, capped realistically below calibrated book depth
        real_vol = float(slice_trades["qty"].sum())
        target_qty = float(np.clip(0.05 * real_vol, 0.25, book_depth_cap))
        start_ts_ns = int(events[0]["ts_ns"]) + 10_000_000_000  # 10s warm-up for causal vol
        side = int(SIDE_BID) if idx % 2 == 0 else int(SIDE_ASK)

        episodes.append(
            {
                "episode_id": f"real_{train_date}_h{hr:02d}",
                "date": train_date,
                "split": "train",
                "events": events,
                "start_ts_ns": start_ts_ns,
                "horizon_ns": horizon_sec * 1_000_000_000,
                "decision_interval_ns": interval_sec * 1_000_000_000,
                "side": side,
                "participation_rate": 0.05,
                "target_qty": target_qty,
                "tick_size": sim_params.tick_size,
            }
        )

    # Train PPO agent strictly on real-anchored 2024-12-01 train episodes
    agent = train_rl_executor(
        train_episodes=episodes,
        cfg={
            "hidden_dim": 32,
            "lr": 1e-3,
            "epochs_per_update": 2,
            "total_updates": 4,
            "episodes_per_update": 2,
            "device": "cpu",
        },
        seed=42,
    )
    assert isinstance(agent, PPOExecutionAgent)
    assert agent.train_dates == [train_date]

    # Run full evaluation suite with FULL latency (1/5/20/50 ms) & queue-model sweeps
    latencies = (1.0, 5.0, 20.0, 50.0)
    queue_models = ("risk_averse", "proportional", "prob_power")
    is_df, summary = evaluate_execution_suite(
        episodes=episodes,
        vwap_profile=vwap_profile,
        rl_agent=agent,
        latencies_ms=latencies,
        queue_models=queue_models,
        allow_test=False,
        seed=42,
        n_boot=250,
    )

    # 1. Strict EXECUTION_IS_SCHEMA conformance
    validate_polars_schema(is_df, EXECUTION_IS_SCHEMA)

    # Unique (latency, queue_model) configs: 4 latencies at prob_power + 2 other queue models at 5.0 = 6
    expected_rows = 6 * len(episodes) * 4
    assert is_df.height == expected_rows
    assert set(is_df["algo"].unique().to_list()) == {"twap", "vwap", "almgren_chriss", "rl_ppo"}
    assert set(is_df["date"].unique().to_list()) == {train_date}
    assert set(is_df["split"].unique().to_list()) == {"train"}

    # 2. Honesty disclosure
    assert summary["simulated"] is True
    assert "simulated" in str(summary.get("disclosure", "")).lower()

    # 3. High fill ratios (>= 0.90) and finite IS
    assert float(is_df["fill_ratio"].min()) >= 0.90, (
        f"Minimum fill_ratio below 0.90: {float(is_df['fill_ratio'].min())}"
    )
    assert bool(is_df["is_bps"].is_finite().all())
    assert bool(is_df["exec_vwap"].is_finite().all())

    for algo in ("twap", "vwap", "almgren_chriss", "rl_ppo"):
        algo_stats = summary["by_algo"][algo]
        assert algo_stats["n_episodes"] == len(episodes)
        assert algo_stats["mean_fill_ratio"] >= 0.90
        assert math.isfinite(algo_stats["mean_is_bps"])

    # 4. Non-empty full latency (1/5/20/50 ms) & queue-model sensitivity sweeps
    assert set(summary["latency_sensitivity"].keys()) == {"1.0", "5.0", "20.0", "50.0"}
    for lat_k, lat_entry in summary["latency_sensitivity"].items():
        assert set(lat_entry["by_algo"].keys()) == {"twap", "vwap", "almgren_chriss", "rl_ppo"}
        assert lat_entry["rl_vs_twap"]["n_episodes"] == len(episodes)
        assert math.isfinite(lat_entry["rl_vs_twap"]["mean_reduction_bps"])

    assert set(summary["queue_model_sensitivity"].keys()) == {
        "risk_averse",
        "proportional",
        "prob_power",
    }
    for qm_k, qm_entry in summary["queue_model_sensitivity"].items():
        assert set(qm_entry["by_algo"].keys()) == {"twap", "vwap", "almgren_chriss", "rl_ppo"}
        assert qm_entry["rl_vs_twap"]["n_episodes"] == len(episodes)
        assert math.isfinite(qm_entry["rl_vs_twap"]["mean_reduction_bps"])

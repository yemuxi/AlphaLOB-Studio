# Wave 2 Independent Verification Report — Portfolio Optimization (W2-M5a) & Optimal Execution (W2-M6)

- **Task IDs**: `W2-M5a` (`alphalob/portfolio/`), `W2-M6` (`alphalob/execution/`)
- **Verifier**: `Verifier-Portfolio-Exec` (Independent Fresh-Context Verification)
- **VERDICT: PASS**
- **Acceptance Test File**: `tests/acceptance/test_w2_exec.py`

---

## 1. Commands Executed & Results

| # | Command | Exit Code | Key Output |
|---|---------|-----------|------------|
| 1 | `.venv\Scripts\python -m pytest tests/portfolio -v` | `0` | `10 passed in 12.29s` |
| 2 | `.venv\Scripts\python -m pytest tests/portfolio tests/execution tests/acceptance/test_w2_exec.py -v` | `0` | `33 passed, 2 warnings in 41.07s` (10 `tests/portfolio` + 10 `tests/execution` + 13 `tests/acceptance/test_w2_exec.py`) |

---

## 2. Acceptance Criteria Checklist

### Part A: CVXPY Portfolio Optimizer & Covariance (`alphalob/portfolio/`)

| Criterion | Status | Evidence |
|-----------|--------|----------|
| Multi-factor covariance `estimate_multifactor_cov`: exact symmetry, strict PSD (`min_eig >= min_var`), NaN/Inf/all-NaN column & rank-deficient `T < N` / `K > N` / collinear `B` stability | **PASS** | `test_w2_cov_symmetry_strict_psd_nan_and_rank_deficient_stability`: tested `T=8, N=60` with all-NaN col, zero-var col, `+/-inf`, collinear/NaN `B`; `T=2, K=25 > N=12`; `style=None, ind=None`; `T=0, 1` fallbacks. All finite, exact `cov == cov.T`, `min_eig >= min_var` across `min_var in {1e-6, 1e-4, 5e-4}`. |
| Realistic 60-stock enhanced-index solve: all hard constraints hold within `1e-5` (`sum(w)==1`, `0 <= w <= 0.03`, `\|A(w-wb)\| <= 0.02`, `\|s(w-wb)\| <= 0.10`, `0.5*\|\|w-w_prev\|\|_1 <= 0.30`) | **PASS** | `test_w2_portfolio_60_stock_hard_constraints_exact`: solved independent 60-stock, 8-industry problem using `configs/portfolio.yaml` via `EnhancedIndexOptimizer.from_config`. Verified `relaxed=False`, all 5 constraints within `1e-5`, metric cross-checks within `1e-10`, and `alpha @ w > alpha @ w_b`. |
| Tradability locks: `can_buy=False` enforces `w[i] <= w_prev[i] + 1e-6`, `can_sell=False` enforces `w[i] >= w_prev[i] - 1e-6`, suspended locks exact | **PASS** | `test_w2_portfolio_tradability_locks_strict`: applied extreme adversarial alphas (`+/- 2.0`) on suspended, one-word limit-up (including zero-weight), and one-word limit-down names; all locks held within `1e-6` with `relaxed=False`. |
| Infeasible lockup stress test: soft-relaxation returns `relaxed=True` with finite long-only `sum(w) == 1.0` weights (never crashes or NaNs) | **PASS** | `test_w2_portfolio_infeasible_lockup_stress_soft_relaxation`: tested 2 strictly infeasible scenarios (40% locked unsellable overweight in 1 industry + 1% turnover/industry limits; 100% single-industry initial weight with suspended names). Both returned `relaxed=True`, finite weights, `sum(w)==1.0`, `w >= 0`, and respected unsellable/suspended bounds. |
| Turnover penalty monotonicity: increasing `kappa` monotonically decreases or maintains turnover | **PASS** | `test_w2_portfolio_turnover_penalty_monotonicity`: swept `kappa` over `[0.0, 0.001, 0.003, 0.01, 0.03, 0.10]`; turnover non-increasing at every step (`tol=1e-5`) and strictly reduced from `kappa=0.0` to `kappa=0.10`. |
| `optimize_portfolio_series`: strict `PORTFOLIO_WEIGHT_SCHEMA` compliance & causal perturbation test (mutating dates `> t` does not alter weights on dates `<= t`) | **PASS** | `test_w2_optimize_portfolio_series_schema_and_causal_perturbation`: validated `PORTFOLIO_WEIGHT_SCHEMA` and daily simplex constraints across 50 stocks x 20 rebalance dates; mutated `adj_close`, `float_mktcap`, `turn`, `pb_mrq`, `is_suspended`, `pred`, and `bench_weight` on all dates `> cutoff_t`; weights and `bench_weight` on dates `<= cutoff_t` matched within `atol=1e-12`. |
| Cost reconciliation: `compute_trade_cost` matches `compute_detailed_ashare_cost` cleanly | **PASS** | `test_w2_cost_reconciliation`: reconciled across `0%, 12%, 30%, 100%` balanced rebalances (`total_cost / NAV == linear_cost` within `1e-12`, `effective_two_side_bps == 30.0`), verified sell-only stamp duty (`5.0 bps` vs `0.0` on buys), and verified `compute_impact_cost` power-1.5 formula. |

### Part B: Optimal Execution & IS Evaluation (`alphalob/execution/`)

| Criterion | Status | Evidence |
|-----------|--------|----------|
| Independent IS math & sign verification on BOTH BUY (`+1`) and SELL (`-1`) orders + unfilled remainder anti-gaming | **PASS** | `test_w2_is_math_sign_and_anti_gaming_buy_and_sell`: verified multi-fill VWAP, positive `is_bps` on worse prices and negative `is_bps` on better prices for both BUY and SELL, exact partial-fill opportunity cost, and verified 0%-fill cannot obtain negative `is_bps` under favorable price moves. |
| Paired bootstrap 95% CI (`compute_paired_is_stats`): row-order invariance, deterministic seed, `ci95_low <= mean_reduction_bps <= ci95_high` | **PASS** | `test_w2_paired_bootstrap_stats_invariance_seed_and_ci`: verified exact invariance across 3 random row permutations, deterministic seed reproduction, sign reversal when swapping candidate/baseline, multi-config `(episode_id, latency_ms, queue_model)` 1-to-1 pairing, and CI bracketing. |
| `AlmgrenChrissExecutor` analytical trajectory check: exact `sinh(kappa*(T-t_k))/sinh(kappa*T)` and monotonic front-loading as `risk_aversion_lambda` increases | **PASS** | `test_w2_almgren_chriss_exact_sinh_and_monotonic_frontloading`: verified exact closed-form match (`rtol=1e-12`) for both `compute_almgren_chriss_trajectory` and `AlmgrenChrissExecutor.compute_slice_schedule`, strict monotonic front-loading across `lambda in [0, 1e-9, 1e-8, 5e-8, 2e-7, 1e-6]`, overflow safety at `kappa*T > 500`, and causal `estimate_causal_volatility` perturbation invariance. |
| Test-period lock enforcement: `fit_vwap_profile`, `train_rl_executor`, and `evaluate_execution_suite` ALL raise `PermissionError` on `test_dates` (`2024-12-08`..`2024-12-10`) or `split="test"` with `allow_test=False` | **PASS** | `test_w2_test_period_lock_all_three_entrypoints`: tested all 3 entry points against all 3 locked dates (`2024-12-08`, `2024-12-09`, `2024-12-10`), `split="test"`, default `allow_test=False`, and disguised timestamps from test dates under train metadata; every case raised `PermissionError`. |
| `OptimalExecutionEnv` causal isolation under `feed_latency_ns > 0`: perturbing market events after `t` and within `feed_latency_ns` of `t` leaves observations bit-for-bit identical | **PASS** | `test_w2_rl_env_causal_isolation_under_feed_latency`: tested with `latency_ms=50.0` (`feed_latency_ns=50_000_000`). Verified bit-exact full 6-dim `obs` at `reset()` under `(t0 - lat, inf)` perturbation, bit-exact full 6-dim `obs` & `reward` at `step()` under `(t1, inf)` perturbation, bit-exact full 6-dim `obs` & `reward` under `(t1 - lat, inf)` perturbation for aggressive step, and bit-exact market-feed features `obs[2:]` with `observed_ts_ns <= t1 - lat` for passive step. |
| Real-trade simulated episode integration (`2024-12-01` train slice ONLY): `TWAP`, `VWAP`, `Almgren-Chriss`, `PPOExecutionAgent` via `evaluate_execution_suite`, strict `EXECUTION_IS_SCHEMA`, `"simulated": True`, high fill ratios (`>= 0.90`), full latency (`1/5/20/50 ms`) & queue-model (`risk_averse/proportional/prob_power`) sweeps | **PASS** | `test_w2_real_2024_12_01_simulated_integration_and_full_sweeps`: loaded ONLY `data/raw/crypto/aggTrades/BTCUSDT/2024-12-01.parquet` & `bookDepth/.../2024-12-01.parquet` (test dates untouched), calibrated `SimulatorParams` (`simulated=True`), built 4 real-trade-anchored episodes (2 BUY, 2 SELL), trained `PPOExecutionAgent`, and evaluated all 4 algos across all 4 latencies and 3 queue models (96 rows). Verified strict `EXECUTION_IS_SCHEMA`, `summary["simulated"] is True`, `min(fill_ratio) >= 0.90`, all finite `is_bps`, and complete latency/queue sensitivity dicts. |

---

## 3. Operational Observations (Non-Blocking)

1. **Transient Windows `scs` DLL Load Exception**: During initial pytest runs while other processes were active, `scs/__init__.py` intermittently raised a Windows `0xc0000008` exception on `from scs import _scs_direct` during `cvxpy` solver discovery, causing `cvxpy` to exclude `SCS` from `INSTALLED_SOLVERS` while `CLARABEL` and `OSQP` remained available. Subsequent runs (including the full 33-test verification run) loaded `SCS` cleanly with exit code `0`. The production solver cascade `("CLARABEL", "OSQP", "SCS")` prioritizes `CLARABEL` first and is resilient to this OS-level issue.
2. **Real-Book Sizing vs Simulated Top-20 Depth**: Calibrating `SimulatorParams` on the first 30 minutes of `2024-12-01` yields ~3.05 BTC total 20-level resting depth (`q0 ~ 0.74 BTC`). Sizing parent orders realistically below calibrated book depth (e.g., 5% participation over 90s) yields `>= 90%` fill ratios across all 4 algorithms and all latency/queue configs; oversizing a single 15s slice above resting book depth naturally leads to partial fills on market sweeps, which is correctly penalized by `compute_implementation_shortfall`.

---

## 4. Defects Found

- **P0 Defects**: None (`0`)
- **P1 Defects**: None (`0`)
- **Production Code Modified by Verifier**: None (strictly verified via `git diff --name-only`).

## CI portability note
Added skip guards (pytest.skip when gitignored raw Binance parquet absent) to the real-data tests in this report's test file (test_w1_engine calibration train-date test; test_w2_exec real 2024-12-01 integration). Assertions unchanged; with data present they run identically. Verified: skipped in a data-less cwd copy, passed locally.


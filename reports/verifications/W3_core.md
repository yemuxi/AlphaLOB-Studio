# Wave 3 Independent Verification Report (`W3_core`)

**VERDICT: FAIL**

- **Scope**: Wave 3 Tasks `W3-M3b` (`alphalob/mining/`) and `W3-M5b` (`alphalob/backtest/`, `alphalob/analytics/`)
- **Sub-Verdicts**:
  - `W3-M3b` (RL Alpha Mining — `alphalob/mining/`): **PASS** (all criteria verified with zero defects)
  - `W3-M5b` (A-Share Event Backtest & CNE Style Attribution — `alphalob/backtest/`, `alphalob/analytics/`): **FAIL** (1 reproducible P1 defect in `alphalob/backtest/ashare_bt.py` suspension mark-to-market freeze)
- **Independent Acceptance Suite**: `tests/acceptance/test_w3_core.py`

---

## 1. Commands Executed & Key Outputs

### Command 1 — Builder Unit Tests Only
```powershell
.venv\Scripts\python -m pytest tests/mining tests/backtest -v
```
- **Exit Code**: `0`
- **Summary**: `24 passed in 9.14s` (12 mining tests including CUDA test, 12 backtest/analytics tests).

### Command 2 — Full Wave 3 Verification (Builder Unit Tests + Independent Acceptance Suite)
```powershell
.venv\Scripts\python -m pytest tests/mining tests/backtest tests/acceptance/test_w3_core.py -v
```
- **Exit Code**: `1`
- **Summary**: `1 failed, 33 passed in 11.20s`
- **Passed (33)**:
  - All 12 tests in `tests/mining/test_mining.py`
  - All 12 tests in `tests/backtest/test_backtest.py`
  - 9 / 10 independent adversarial tests in `tests/acceptance/test_w3_core.py`:
    - `test_rpn_grammar_mask_stress_650_random_rollouts` — PASSED
    - `test_hand_calculated_rpn_evaluation_and_causality` — PASSED
    - `test_ntrials_honesty_orthogonal_dedup_and_multiple_testing` — PASSED
    - `test_mining_test_period_lock_and_frozen_oos_weights` — PASSED
    - `test_backtest_strict_t_plus_1_and_zero_lookahead_perturbation` — PASSED
    - `test_ashare_liquidity_cap_and_split_unit_consistency` — PASSED
    - `test_accounting_conservation_buy_hold_cost_reconciliation_and_monotonicity` — PASSED
    - `test_barra_cne_attribution_causality_exact_identity_and_t_minus_1_timing` — PASSED
    - `test_ic_decay_quintile_monotonicity_and_full_pipeline_integration` — PASSED
- **Failed (1)**:
  - `tests/acceptance/test_w3_core.py::test_ashare_microstructure_t1_limits_suspension_and_liquidity_split` — FAILED
  - Failure excerpt:
    ```
    AssertionError: Suspended stock was NOT frozen at previous mark price! day1 holdings=5000000.0, day2 holdings=7000000.0
    assert 7000000.0 == 5000000.0 ± 0.005
    ```

---

## 2. Acceptance Criteria Checklist

### Part A — RL Alpha Mining (`alphalob/mining/`) — **PASS**

| # | Criterion | Status | Evidence |
|---|-----------|--------|----------|
| A1 | RPN grammar mask stress test (`>= 500` random masked rollouts across diverse `(max_expr_len, max_depth)` including 3, 5, 15, depth=1, binary-only, unary-only) — 0 syntax errors, 0 stack underflows, 0 depth violations, 100% evaluable | **PASS** | `test_rpn_grammar_mask_stress_650_random_rollouts` ran 650 masked rollouts across 8 configs and independently parsed every RPN expression (`_independent_parse_rpn`) + evaluated all 650 on `(30, 12)` NaN-containing tensors; also verified `ValueError` on illegal actions. |
| A2 | Independent hand-calculated compound RPN evaluation (`>= 3` expressions combining binary + rolling + cross-sectional ops, `< 1e-6`) + bit-for-bit future-data perturbation (tensor & `compute_pool_features_polars`) | **PASS** | `test_hand_calculated_rpn_evaluation_and_causality` verified 4 compound RPN expressions against pure NumPy/SciPy reference implementations (`atol=1e-10`), plus bit-for-bit (`atol=0, rtol=0`) causality on raw tensor, `cross_sectional_standardize_tensor`, and `compute_pool_features_polars` (including injecting a new IPO stock strictly after `t_cut`). |
| A3 | `n_trials` strictly increments on every evaluated candidate (accepted, duplicate, high-corr, constant, NaN, inf, weak/rejected) and never decreases; correlated candidates (`\|corr\| = 0.85 > 0.70`) cannot coexist | **PASS** | `test_ntrials_honesty_orthogonal_dedup_and_multiple_testing` verified monotonic `n_trials` across all accept/reject branches and exact rejection of both `+0.85` and `-0.85` correlated candidates. |
| A4 | Independent verification of `holm_bonferroni_adjust` (exact step-down formula with `n_total_trials >= len(p)`) and `deflated_sharpe_ratio` (monotonically non-increasing in `n_trials`, in `[0, 1]`) | **PASS** | `test_ntrials_honesty_orthogonal_dedup_and_multiple_testing` matched independent step-down Holm-Bonferroni (`atol=1e-14`) and independent Bailey & López de Prado (2014) DSR (`abs=1e-12`) across `n_trials in [1, 2, 5, 20, 100, 1000, 10000]`. |
| A5 | Test-period lock (`PermissionError` in `mine_factors` when `train_dates` or `val_dates` contain `>= 2024-01-01`, and in `pool.evaluate_on_split(..., split="test", allow_test=False)`) | **PASS** | `test_mining_test_period_lock_and_frozen_oos_weights` verified `PermissionError` across `datetime.date`, ISO string, `np.datetime64`, `pl.Series` for `train_dates` & `val_dates`, and `split="test"` / `"TEST"` when `allow_test=False` or omitted. |
| A6 | Frozen weights on OOS (`val` and `test` evaluation do NOT refit weights; bit-for-bit identical before/after) | **PASS** | `test_mining_test_period_lock_and_frozen_oos_weights` evaluated on adversarial inverted labels (`-lbl`) for both `val` and `test` (`allow_test=True`); pool weights stayed bit-for-bit identical and `oos_mean_rankic < -0.3` confirmed no refit. |

### Part B — A-Share Event Backtest & CNE Style Attribution (`alphalob/backtest/`, `alphalob/analytics/`) — **FAIL**

| # | Criterion | Status | Evidence |
|---|-----------|--------|----------|
| B1 | Strict `t -> t+1` execution (weight change on day `t` does NOT affect day `t` NAV, executes at day `t+1` `adj_vwap`) & bit-for-bit future-data perturbation (`<= t`) | **PASS** | `test_backtest_strict_t_plus_1_and_zero_lookahead_perturbation` verified bit-for-bit equality `<= t`, exact `9/11` NAV ratio at `t+1` when `adj_vwap != adj_close`, and bit-for-bit equality across all equity columns under full `daily_df` + `target_weights_df` perturbation `> t_cut`. |
| B2 | T+1 rule (same-day sell blocked, next-day sell succeeds; partial T+1 respected) | **PASS** | `test_ashare_microstructure_t1_limits_suspension_and_liquidity_split` (section 1) passed full and partial T+1 assertions. |
| B3 | One-word limit-up blocks buy (`n_blocked_buys >= 1`, shares unchanged); one-word limit-down blocks sell (`n_blocked_sells >= 1`, shares unchanged) | **PASS** | `test_ashare_microstructure_t1_limits_suspension_and_liquidity_split` (section 2) passed both limit-up buy block and limit-down sell block assertions. |
| B4 | Suspension blocks both buy & sell AND freezes held shares at previous mark price | **FAIL** | Buy & sell are blocked (`n_blocked_buys == 1, n_blocked_sells == 1, n_blocked_suspended == 2`), **BUT** held shares are NOT frozen at the previous mark price when the suspended row carries a non-null `adj_close != prior_mark` (see Defect D1 below). |
| B5 | 5% liquidity participation cap + split unit consistency (`adj_factor = 2.5`) | **PASS** | `test_ashare_liquidity_cap_and_split_unit_consistency` verified both buy (`40,000 CNY = 5% * 800,000`) and sell (`20,000 CNY = 5% * 400,000`) clipping at `adj_factor = 2.5`, plus 0% phantom return across a mid-holding `1.0 -> 2.5` split. |
| B6 | Exact daily accounting conservation (`\|nav - (cash + holdings)\| < 1e-6`, `cash >= -1e-6`, `PORTFOLIO_WEIGHT_SCHEMA`), zero-cost buy-and-hold exactness, 30 bps round-trip reconciliation, and cost monotonicity (`10 >= 30 >= 50 bps`) | **PASS** | `test_accounting_conservation_buy_hold_cost_reconciliation_and_monotonicity` verified all accounting identities, exact `adj_close` buy-and-hold return (`atol=1e-12`), exact `compute_detailed_ashare_cost` 30 bps match, and strict `final_nav(10bps) > final_nav(30bps) > final_nav(50bps)`. |
| B7 | CNE style exposures causality + Barra attribution exact additive identity (`< 1e-10` every day, including rank-deficient case), strict `t-1` exposures for day `t` returns, and explicit CNE disclosure | **PASS** | `test_barra_cne_attribution_causality_exact_identity_and_t_minus_1_timing` verified bit-for-bit exposure causality, `< 1e-10` additive identity on full & 3-stock rank-deficient panels, zero sensitivity of day `t` attribution to 100x scrambling of day `t` exposures, and exact disclosure string matching `configs/portfolio.yaml`. |
| B8 | IC decay, 5-quintile monotonicity (`Q5 > Q1`), and clean `run_full_backtest_and_attribution` integration | **PASS** | `test_ic_decay_quintile_monotonicity_and_full_pipeline_integration` verified exact `scipy.stats.spearmanr` parity, decaying IC across `(1, 5, 10, 20)`, strictly monotonic `Q1..Q5` cumulative NAV, and clean end-to-end integration with `configs/portfolio.yaml`. |

---

## 3. Reproducible Defect List

### Defect D1 (P1) — Suspended Stock Holdings Not Frozen at Previous Mark Price

- **File**: `alphalob/backtest/ashare_bt.py`
- **Function / Lines**: `AShareBacktester.run()` — lines `628–640` (`nav_ref`), `654–665` (`exec_px`), `808–811` (`last_mark_price` update), and `819–839` (end-of-day mark-to-market).
- **Reproduction Command**:
  ```powershell
  .venv\Scripts\python -m pytest tests/acceptance/test_w3_core.py -k test_ashare_microstructure_t1_limits_suspension_and_liquidity_split -v
  ```
- **Root Cause**:
  1. At lines `808–811`, `state.last_mark_price[code] = float(ac)` overwrites the prior mark price for **every** bar in `bars_curr` unconditionally, even when `is_suspended == True` (or `_is_suspended_bar(bar)` is True).
  2. At lines `820–836`, the `if` branch checks `not bool(bar.get("is_suspended", False))` and sets `mark_px = float(bar["adj_close"])`, but the immediately following `elif` branch checks `bar["adj_close"] > 0.0` **without** the `not is_suspended` check and also assigns `mark_px = float(bar["adj_close"])`, rendering the `not is_suspended` guard dead code.
  3. Similarly, lines `628–639` and `654–664` fall back to the suspended bar's `adj_close` instead of `state.last_mark_price[code]` when computing `nav_ref` / `exec_px`.
- **Expected**:
  When `self.enforce_suspension` is `True` and a held stock is suspended on day `t` (`_is_suspended_bar(bar)` / `is_suspended == True`), its shares MUST remain frozen at `state.last_mark_price[code]` (the prior tradable day's mark price, e.g., `10.0` -> `holdings_value == 5,000,000.0`, `port_ret == 0.0`), only falling back to `bar["adj_close"]` if `code` has no prior `last_mark_price`.
- **Actual**:
  On day 2 (suspended with `is_suspended=True, volume=0.0, amount=0.0, adj_close=14.0`), `holdings_value` jumped from `5,000,000.0` to `7,000,000.0` (`+40%` phantom return while suspended). Even in the Builder's own unit test `test_suspension_blocks_both_buy_and_sell_and_freezes_shares`, the suspended stock on day 2 silently earned a phantom return because `_make_mini_daily` incremented `adj_close` on day 2 and the test never asserted unchanged `holdings_value` or `port_ret == 0.0`.
- **Recommended Fix**:
  1. At lines `808–811`, skip overwriting `state.last_mark_price[code]` when `self.enforce_suspension and _is_suspended_bar(bar)` (only initialize it if `code not in state.last_mark_price`).
  2. At lines `819–836` (and `628–639` / `654–664`), if `self.enforce_suspension and _is_suspended_bar(bar)` and `state.last_mark_price.get(code, 0.0) > 0.0`, use `float(state.last_mark_price[code])` directly so suspended positions are strictly frozen at their prior mark price.

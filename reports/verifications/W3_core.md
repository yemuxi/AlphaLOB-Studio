# Wave 3 Independent Verification Report (`W3_core`)

**VERDICT: PASS**

- **Verification Round**: Round 2 (Fresh-Context Re-Verification after Fix Commit `e34c208`)
- **Scope**: Wave 3 Tasks `W3-M3b` (`alphalob/mining/`) and `W3-M5b` (`alphalob/backtest/`, `alphalob/analytics/`)
- **Sub-Verdicts**:
  - `W3-M3b` (RL Alpha Mining — `alphalob/mining/`): **PASS** (verified Round 1 & re-confirmed Round 2)
  - `W3-M5b` (A-Share Event Backtest & CNE Style Attribution — `alphalob/backtest/`, `alphalob/analytics/`): **PASS** (Defect D1 genuinely fixed in `e34c208` and verified against multi-day suspension, resumption PnL, and non-suspended rebalance isolation)
- **Independent Acceptance Suite**: `tests/acceptance/test_w3_core.py` (11 adversarial tests)

---

## 1. Fix Commit Audit (`git show e34c208`)

- **Command**: `git show e34c208` (Exit Code `0`)
- **Commit**: `e34c2088300db89e4812b5c95c2b89f1255d30c0` — `fix(wave3): freeze suspended mark price to eliminate phantom PnL (D1 P1 fix)`
- **Audit Findings**:
  1. `alphalob/backtest/ashare_bt.py`:
     - Added `_resolve_ref_price` (lines 244–277) and `_resolve_mark_price` (lines 279–305), both checking `self.enforce_suspension and _is_suspended_bar(bar)` first and returning `state.last_mark_price[code]` whenever `> 0.0` (only falling back to `bar["adj_close"]` if unseen).
     - Replaced inline reference/mark price fallbacks in `AShareBacktester.run()` for `nav_ref` (line 692), `exec_px` (line 707), and end-of-day mark-to-market (line 869).
     - Fixed the end-of-day `state.last_mark_price` update loop (lines 852–860) so suspended bars never overwrite an existing `last_mark_price[code]`.
  2. `tests/backtest/test_backtest.py`:
     - Strengthened `test_suspension_blocks_both_buy_and_sell_and_freezes_shares` with strict assertions that Day 2 `holdings_value`, `nav`, and `port_ret == 0.0` stay frozen at Day 1 mark price.
     - Added regression test `test_suspended_stock_freezes_mark_price_against_phantom_pnl`.
     - **Zero** existing tests were removed, skipped, or weakened.

---

## 2. Commands Executed & Key Outputs (Round 2)

### Command 1 — Commit Diff Inspection
```powershell
git show e34c208
```
- **Exit Code**: `0`
- **Result**: Confirmed targeted fix in `alphalob/backtest/ashare_bt.py` and strengthened unit tests in `tests/backtest/test_backtest.py`.

### Command 2 — Full Wave 3 Verification (Builder Unit Tests + Independent Acceptance Suite)
```powershell
.venv\Scripts\python -m pytest tests/mining tests/backtest tests/acceptance/test_w3_core.py -v
```
- **Exit Code**: `0`
- **Summary**: `36 passed in 11.22s`
- **Breakdown**:
  - `tests/mining/test_mining.py`: **12 / 12 PASSED** (including CUDA test)
  - `tests/backtest/test_backtest.py`: **13 / 13 PASSED** (including D1 regression test)
  - `tests/acceptance/test_w3_core.py`: **11 / 11 PASSED**:
    - `test_rpn_grammar_mask_stress_650_random_rollouts` — PASSED
    - `test_hand_calculated_rpn_evaluation_and_causality` — PASSED
    - `test_ntrials_honesty_orthogonal_dedup_and_multiple_testing` — PASSED
    - `test_mining_test_period_lock_and_frozen_oos_weights` — PASSED
    - `test_backtest_strict_t_plus_1_and_zero_lookahead_perturbation` — PASSED
    - `test_ashare_microstructure_t1_limits_suspension_and_liquidity_split` — PASSED (previously FAILED on D1; now PASSES)
    - `test_multiday_suspension_freeze_exact_resumption_and_non_suspended_rebalance` — PASSED (new Round 2 independent adversarial test)
    - `test_ashare_liquidity_cap_and_split_unit_consistency` — PASSED
    - `test_accounting_conservation_buy_hold_cost_reconciliation_and_monotonicity` — PASSED
    - `test_barra_cne_attribution_causality_exact_identity_and_t_minus_1_timing` — PASSED
    - `test_ic_decay_quintile_monotonicity_and_full_pipeline_integration` — PASSED

---

## 3. Acceptance Criteria Checklist

### Part A — RL Alpha Mining (`alphalob/mining/`) — **PASS**

| # | Criterion | Status | Evidence |
|---|-----------|--------|----------|
| A1 | RPN grammar mask stress test (`>= 500` random masked rollouts across diverse `(max_expr_len, max_depth)` including 3, 5, 15, depth=1, binary-only, unary-only) — 0 syntax errors, 0 stack underflows, 0 depth violations, 100% evaluable | **PASS** | `test_rpn_grammar_mask_stress_650_random_rollouts` ran 650 masked rollouts across 8 configs and independently parsed every RPN expression (`_independent_parse_rpn`) + evaluated all 650 on `(30, 12)` NaN-containing tensors; also verified `ValueError` on illegal actions. |
| A2 | Independent hand-calculated compound RPN evaluation (`>= 3` expressions combining binary + rolling + cross-sectional ops, `< 1e-6`) + bit-for-bit future-data perturbation (tensor & `compute_pool_features_polars`) | **PASS** | `test_hand_calculated_rpn_evaluation_and_causality` verified 4 compound RPN expressions against pure NumPy/SciPy reference implementations (`atol=1e-10`), plus bit-for-bit (`atol=0, rtol=0`) causality on raw tensor, `cross_sectional_standardize_tensor`, and `compute_pool_features_polars` (including injecting a new IPO stock strictly after `t_cut`). |
| A3 | `n_trials` strictly increments on every evaluated candidate (accepted, duplicate, high-corr, constant, NaN, inf, weak/rejected) and never decreases; correlated candidates (`\|corr\| = 0.85 > 0.70`) cannot coexist | **PASS** | `test_ntrials_honesty_orthogonal_dedup_and_multiple_testing` verified monotonic `n_trials` across all accept/reject branches and exact rejection of both `+0.85` and `-0.85` correlated candidates. |
| A4 | Independent verification of `holm_bonferroni_adjust` (exact step-down formula with `n_total_trials >= len(p)`) and `deflated_sharpe_ratio` (monotonically non-increasing in `n_trials`, in `[0, 1]`) | **PASS** | `test_ntrials_honesty_orthogonal_dedup_and_multiple_testing` matched independent step-down Holm-Bonferroni (`atol=1e-14`) and independent Bailey & López de Prado (2014) DSR (`abs=1e-12`) across `n_trials in [1, 2, 5, 20, 100, 1000, 10000]`. |
| A5 | Test-period lock (`PermissionError` in `mine_factors` when `train_dates` or `val_dates` contain `>= 2024-01-01`, and in `pool.evaluate_on_split(..., split="test", allow_test=False)`) | **PASS** | `test_mining_test_period_lock_and_frozen_oos_weights` verified `PermissionError` across `datetime.date`, ISO string, `np.datetime64`, `pl.Series` for `train_dates` & `val_dates`, and `split="test"` / `"TEST"` when `allow_test=False` or omitted. |
| A6 | Frozen weights on OOS (`val` and `test` evaluation do NOT refit weights; bit-for-bit identical before/after) | **PASS** | `test_mining_test_period_lock_and_frozen_oos_weights` evaluated on adversarial inverted labels (`-lbl`) for both `val` and `test` (`allow_test=True`); pool weights stayed bit-for-bit identical and `oos_mean_rankic < -0.3` confirmed no refit. |

### Part B — A-Share Event Backtest & CNE Style Attribution (`alphalob/backtest/`, `alphalob/analytics/`) — **PASS**

| # | Criterion | Status | Evidence |
|---|-----------|--------|----------|
| B1 | Strict `t -> t+1` execution (weight change on day `t` does NOT affect day `t` NAV, executes at day `t+1` `adj_vwap`) & bit-for-bit future-data perturbation (`<= t`) | **PASS** | `test_backtest_strict_t_plus_1_and_zero_lookahead_perturbation` verified bit-for-bit equality `<= t`, exact `9/11` NAV ratio at `t+1` when `adj_vwap != adj_close`, and bit-for-bit equality across all equity columns under full `daily_df` + `target_weights_df` perturbation `> t_cut`. |
| B2 | T+1 rule (same-day sell blocked, next-day sell succeeds; partial T+1 respected) | **PASS** | `test_ashare_microstructure_t1_limits_suspension_and_liquidity_split` (section 1) passed full and partial T+1 assertions. |
| B3 | One-word limit-up blocks buy (`n_blocked_buys >= 1`, shares unchanged); one-word limit-down blocks sell (`n_blocked_sells >= 1`, shares unchanged) | **PASS** | `test_ashare_microstructure_t1_limits_suspension_and_liquidity_split` (section 2) passed both limit-up buy block and limit-down sell block assertions. |
| B4 | Suspension blocks both buy & sell, freezes held shares at previous mark price across multi-day suspensions (zero phantom PnL), recognizes exact resumption PnL on first resumed day, and has zero impact on non-suspended holdings' rebalance | **PASS** | Both `test_ashare_microstructure_t1_limits_suspension_and_liquidity_split` (section 3) and `test_multiday_suspension_freeze_exact_resumption_and_non_suspended_rebalance` passed: 3-day suspension combining explicit `is_suspended=True` (`+60%` bogus `adj_close`), zero-volume implicit suspension (`-60%` bogus `adj_close`), and missing bar row produced strictly `0.0` phantom return (`atol=1e-12`), bit-for-bit identical non-suspended rebalance (`buy_notional`, `sell_notional`, `nav`, `cash`, realized weights) vs control run, exact `+14.0%` Day 5 resumption MTM PnL (`10.0 -> 13.5`, NAV `11.4M`), and exact Day 5 immediate resumption liquidation at `adj_vwap=12.5` with 30 bps cost reconciliation (`compute_detailed_ashare_cost`). |
| B5 | 5% liquidity participation cap + split unit consistency (`adj_factor = 2.5`) | **PASS** | `test_ashare_liquidity_cap_and_split_unit_consistency` verified both buy (`40,000 CNY = 5% * 800,000`) and sell (`20,000 CNY = 5% * 400,000`) clipping at `adj_factor = 2.5`, plus 0% phantom return across a mid-holding `1.0 -> 2.5` split. |
| B6 | Exact daily accounting conservation (`\|nav - (cash + holdings)\| < 1e-6`, `cash >= -1e-6`, `PORTFOLIO_WEIGHT_SCHEMA`), zero-cost buy-and-hold exactness, 30 bps round-trip reconciliation, and cost monotonicity (`10 >= 30 >= 50 bps`) | **PASS** | `test_accounting_conservation_buy_hold_cost_reconciliation_and_monotonicity` verified all accounting identities, exact `adj_close` buy-and-hold return (`atol=1e-12`), exact `compute_detailed_ashare_cost` 30 bps match, and strict `final_nav(10bps) > final_nav(30bps) > final_nav(50bps)`. |
| B7 | CNE style exposures causality + Barra attribution exact additive identity (`< 1e-10` every day, including rank-deficient case), strict `t-1` exposures for day `t` returns, and explicit CNE disclosure | **PASS** | `test_barra_cne_attribution_causality_exact_identity_and_t_minus_1_timing` verified bit-for-bit exposure causality, `< 1e-10` additive identity on full & 3-stock rank-deficient panels, zero sensitivity of day `t` attribution to 100x scrambling of day `t` exposures, and exact disclosure string matching `configs/portfolio.yaml`. |
| B8 | IC decay, 5-quintile monotonicity (`Q5 > Q1`), and clean `run_full_backtest_and_attribution` integration | **PASS** | `test_ic_decay_quintile_monotonicity_and_full_pipeline_integration` verified exact `scipy.stats.spearmanr` parity, decaying IC across `(1, 5, 10, 20)`, strictly monotonic `Q1..Q5` cumulative NAV, and clean end-to-end integration with `configs/portfolio.yaml`. |

---

## 4. Defect Resolution Ledger

| Defect ID | Severity | Status | Resolution Evidence |
|-----------|----------|--------|---------------------|
| **D1** | P1 | **CLOSED (VERIFIED)** | Fixed in commit `e34c208` via `_resolve_ref_price`, `_resolve_mark_price`, and guarded `state.last_mark_price` updates in `alphalob/backtest/ashare_bt.py`. Verified by Round 1 failing test (now passing), Builder regression test, and new Round 2 multi-day suspension + resumption + rebalance isolation test (`test_multiday_suspension_freeze_exact_resumption_and_non_suspended_rebalance`). |

# Independent Verification Report — `UPGRADE_WEEKLY_CSI800`

- **VERDICT: PASS**
- **Target Commit Audited**: `83d96449c5e306c8b3dd66dae9b0fefe284d5c9b` (`feat(ashare): align 5-day weekly rebalance and add validation-only 2023 kappa grid search`)
- **Verifier Role**: Independent Fresh-Context Verifier (read-only on all production code)
- **Date**: 2026-12-22
- **Verification Scope**:
  - `configs/portfolio.yaml` (`rebalance_freq_days: 5`, `turnover_penalty_kappa: 0.15`, `kappa_grid`)
  - `alphalob/portfolio/optimizer.py` (`optimize_portfolio_series` weekly slicing & causality)
  - `alphalob/backtest/ashare_bt.py` (`end_date` MTM continuation, sparse holding days, `rebalance_days`, `avg_rebalance_turnover`, `last_bench_w` carry-forward)
  - `alphalob/backtest/attribution.py` (`end_date` forwarding to backtester & cost sensitivity)
  - `scripts/run_pipeline.py` (Stage 4b strictly validation-only `kappa` grid search & artifact freezing)
  - `scripts/final_eval.py` (strict single-pass frozen `selected_kappa` consumption & reporting)

---

## 1. Exact Commands Executed & Key Outputs

| # | Command | Exit Code | Key Output |
|---|---------|-----------|------------|
| 1 | `git show --stat 83d9644; git status --short` | `0` | Verified 9 files modified in `83d9644` (`+562/-19`); clean working tree prior to verification |
| 2 | `.venv\Scripts\python -m pytest -q` (baseline before updating `test_w2_exec.py`) | `1` | `1 failed, 287 passed in 115.21s` — sole failure was stale daily-only height check (`200 == 1000`) in `tests/acceptance/test_w2_exec.py::test_w2_optimize_portfolio_series_schema_and_causal_perturbation` after `configs/portfolio.yaml` moved to `rebalance_freq_days: 5` |
| 3 | `.venv\Scripts\python -m pytest tests/acceptance/test_w2_exec.py::test_w2_optimize_portfolio_series_schema_and_causal_perturbation tests/acceptance/test_w5_weekly_upgrade.py -v` (first run) | `1` | 4/5 passed; raw `models_bundle.pkl` bytes differed solely at PyTorch `FloatStorage` C++ heap pointer IDs (`1407991625360` vs `1407562731904`), while all serialized non-GRU entries and all GRU IEEE-754 tensor bytes were 100% identical |
| 4 | `.venv\Scripts\python -m pytest tests/acceptance/test_w2_exec.py::test_w2_optimize_portfolio_series_schema_and_causal_perturbation tests/acceptance/test_w5_weekly_upgrade.py -v` (after comparing GRU tensors by raw IEEE-754 bytes & all other keys by raw pickle bytes) | `0` | `5 passed, 9 warnings in 28.32s` |
| 5 | `.venv\Scripts\python -m pytest -q` (full repository regression) | `0` | `292 passed, 16 warnings in 127.09s (0:02:07)` — **0 failures** |

---

## 2. Adversarial Verification Checklist

| # | Acceptance Criterion | Status | Independent Evidence |
|---|----------------------|--------|----------------------|
| 1 | Update `tests/acceptance/test_w2_exec.py::test_w2_optimize_portfolio_series_schema_and_causal_perturbation` for `rebalance_freq_days` without weakening assertions | **PASS** | Verifies `configs/portfolio.yaml` `rebalance_freq_days == 5`, checks exact rebalance date sets & row counts for **both** weekly (`5`) and daily (`1`, retaining exact `weights_orig.height == pred_df.height`), daily simplex constraints, and **bit-for-bit** (`np.array_equal`) causal perturbation invariance on both frequencies (`PASSED`). |
| 2 | Weekly Rebalance Zero-Turnover Holding Invariant (`optimize_portfolio_series(freq=5)` -> `AShareBacktester.run(..., end_date=last_date)` on 35-day multi-stock fixture) | **PASS** | `tests/acceptance/test_w5_weekly_upgrade.py::test_w5_weekly_rebalance_zero_turnover_holding_and_mtm_invariants`: 45-stock x 60-day (25 warmup + 35 eval) fixture yields 7 weekly signals / 34 execution+MTM days. All 27 non-rebalance holding days verified to have **exact** `0.0` `turnover`, `cost_drag`, `cost_cny`, `commission_cny`, `stamp_duty_cny`, `slippage_cny`, `buy_notional`, `sell_notional`, exact `cash[t] == cash[t-1]`, and invariant share quantities across holding transitions. |
| 3 | Trailing MTM continuation through `end_date` & `end_date` edge cases | **PASS** | 3 trailing MTM days after final weekly rebalance (`eval_dates[32..34]`) actively mark to market (`port_ret` & `bench_ret` non-zero, `turnover == 0.0`, `cost_drag == 0.0`, `equity_df["date"][-1] == last_date`). `run_full_backtest_and_attribution(..., end_date=last_date)` matches `equity_df` bit-for-bit and forwards `end_date` to `cost_sensitivity_df` (`n_days == 34` across all bps levels, strictly increasing cost drags). `test_w5_backtest_end_date_types_and_sparse_benchmark_fallback` also confirms `date`/`datetime`/ISO-str parity, non-shrinking early `end_date` floor, and `universe_df=None` sparse benchmark carry-forward. |
| 4 | Exact NAV & cash conservation, `rebalance_days`, and strict cost reduction vs daily (`freq=1`) | **PASS** | `max_nav_conservation_error == 0.0`, per-row `abs(nav - (cash + holdings_value)) <= 1e-6`, per-row cash-flow identity verified within `1e-3` CNY on 1e8 capital, `min_cash >= 0.0`, `rebalance_days == 7 < 34`, and weekly `total_cost_drag`, `total_cost_cny`, and `avg_daily_turnover` are strictly lower than daily (`freq=1`). |
| 5 | Strict Zero-Leakage on Validation-Only `kappa` Search (bit-exact invariance under `±1e9` test corruption & absent test rows) | **PASS** | `test_w5_val_only_kappa_search_strict_zero_test_leakage_bit_exact`: ran `run_pipeline(..., fast_smoke=True)` across 3 isolated temp dirs: (A) clean train+val+test, (B) ALL A-share test rows (`>= 2024-01-01`) corrupted by `±1e9` + adversarial `2024` constituent snapshot + `±1e9` Crypto test parquets (`2024-12-08..10`), and (C) test rows completely absent. Across A vs B vs C: `val_kappa_search.json`, `ablation_val.csv`, and `factor_pool_val.parquet` are **100% byte-for-byte identical**; `selected_kappa` is exact-equal; `pipeline_manifest.json` is 100% identical on all non-timestamp keys; every non-GRU key of `models_bundle.pkl` is 100% byte-for-byte identical and every `base_rl_gru` attribute & parameter tensor matches 100% bit-for-bit on raw IEEE-754 bytes; `val_range` lies strictly within `2023-01-01..2023-12-31 < 2024-01-01`. |
| 6 | `final_eval` strictly consumes frozen `selected_kappa` without re-searching & records metadata | **PASS** | `test_w5_final_eval_strictly_consumes_frozen_kappa_without_re_search`: spy on `scripts.final_eval.optimize_portfolio_series` confirms call count `== 1` (zero re-search) with exact `(selected_kappa, 5)` and `equity_curve.parquet` extending to `max(test_dates)`. Both `backtest_summary.json` and `final_eval_manifest.json` record `selected_kappa` and `rebalance_freq_days == 5`. Adversarial sentinel tamper test (`selected_kappa = 0.777`, outside `kappa_grid` and config default `0.15`) confirms `final_eval` strictly obeys `models_bundle.pkl` (`call_log == [(0.777, 5)]`). |
| 7 | Full repository pytest regression | **PASS** | `.venv\Scripts\python -m pytest -q` passed **292/292** tests with 0 failures (including static AST anti-test-leakage checks in `tests/test_no_test_leak.py` and all Wave 0–4 acceptance & look-ahead suites). |
| 8 | Verifier write-boundary compliance | **PASS** | Only the 3 explicitly authorized files were created/modified (`tests/acceptance/test_w2_exec.py`, `tests/acceptance/test_w5_weekly_upgrade.py`, `reports/verifications/UPGRADE_WEEKLY_CSI800.md`); zero production files touched. |

---

## 3. Defects Found

- **None (0 P0, 0 P1, 0 P2 defects in commit `83d9644`).**
- *Note (non-defect observation)*: Pickling PyTorch `nn.Module` (`base_rl_gru` inside `models_bundle.pkl`) embeds the process's C++ `FloatStorage` heap pointer address in the pickle header, so raw `.pkl` byte comparison across separate runs differs at those pointer strings even when every single model weight tensor and non-tensor field is 100% bit-for-bit identical (verified directly on raw IEEE-754 tensor bytes and raw pickle bytes of all other bundle keys).

---

## 4. Final Verdict

**VERDICT: PASS**

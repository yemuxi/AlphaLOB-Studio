# AlphaLOB-Studio Wave 5 Final Read-Only Audit Report (Round 2 Re-Audit)

- **Audit Role**: Wave 5 Strictly Read-Only Global Final Auditor (Round 2 Re-Audit)
- **Audit Scope**: Full repository verification across frozen contracts (`alphalob/schema.py`), pipelines (`scripts/run_pipeline.py`, `scripts/final_eval.py`, `scripts/make_metrics.py`), benchmarks (`benchmarks/`), read-only dashboard (`dashboard/`), anti-leakage tests (`tests/test_no_test_leak.py`), real MVP artifacts (`reports/*.json`), documentation (`README.md`, `docs/design.md`, `PROGRESS.md`), rendered resume (`resume_final.md`), and all 7 Wave 0–Wave 4 independent verification reports (`reports/verifications/*.md`).
- **Real MVP Evaluation Baseline Commit**: `ab198bb` (`config_hash: 1667cfb0830c`)
- **Round 1 -> Round 2 Fix Commit Audited**: `8291d4a` (`scripts/make_metrics.py`, `tests/test_no_test_leak.py`, `resume_final.md`, `PROGRESS.md`)
- **Open Defects**: **0 P0 (Critical) | 0 P1 (Major) | 3 Advisory Non-Blocking P2 (Minor)**

---

## 1. Executive Summary & Round 1 Defect Closure

Round 1 certified **0 P0** across causality, test-period isolation, metrics provenance, and Wave 0–Wave 4 independent verification, and raised **1 blocking P1 (`P1-1`)** plus **5 advisory P2s (`P2-1`–`P2-5`)**. Direct read-only file inspection in Round 2 confirms that **`P1-1`**, **`P2-1`**, and **`P2-2`** are genuinely and completely resolved, leaving **0 P0** and **0 P1** defects:

| ID | Severity | Round 1 Finding | Round 2 Evidence & Verification | Status |
|---|---|---|---|---|
| **P1-1** | **P1 (Blocking)** | Sign-inverted wording of negative Polars `peak_rss_reduction_pct` (`-36.3%`) in `scripts/make_metrics.py` & `resume_final.md`. | `scripts/make_metrics.py:540-549` now branches explicitly on `pp_rss >= 0.0` (`峰值 RSS 内存降低 **X%**`) vs `pp_rss < 0.0` (`峰值 RSS 较 Pandas 增加 **+{abs(pp_rss):.1f}%**（降幅 **{pp_rss:.1f}%**，多线程缓冲换取提速）` / short form). `resume_final.md:13,22,31` unambiguously state Polars used **+36.3% MORE** peak RSS than Pandas (`1129.4 MB` vs `828.6 MB`, reduction `-36.3%`) with zero sign inversion. Covered by unit test `tests/test_no_test_leak.py:437-468` (`test_render_resume_rss_sign_and_cne_disclosure`) testing both `+50.0%` and `-36.3%` branches. `dashboard/pages/6_Benchmarks.py:149-152,180-194` also displays `-36.3%` reduction alongside the explicit `Pandas: 828.6 MB` vs `Polars: 1129.4 MB` bar chart. | **CLOSED (VERIFIED)** |
| **P2-1** | P2 (Advisory) | Missing explicit self-constructed CNE qualifier in `resume_final.md` style attribution phrasing. | `scripts/make_metrics.py:557,565` and `resume_final.md:15,32` now explicitly state `"自建类 CNE 风格归因"`, matching `reports/barra_summary.json:2`, `README.md:132`, and `dashboard/data_loader.py:25-28`. Asserted in `tests/test_no_test_leak.py:452,467`. | **CLOSED (VERIFIED)** |
| **P2-2** | P2 (Advisory) | Stale narrative in `PROGRESS.md` lagging real MVP execution state. | `PROGRESS.md:3-53` synced to `WAVE5_FINAL_AUDIT_R2`, matching real disk counts (`657` HS300 daily stocks, `49` ZZ500 5-min stocks, `10/10` BTCUSDT dates), `sim_calibration.json` (`depth_profile_mape=0.0074`), `factor_pool_summary.json` (`1280` trials, `10` factors), and all 7 Wave 0–4 verification gates. | **CLOSED (VERIFIED)** |
| **P2-3** | P2 (Advisory) | Upstream `akshare==1.20.81` renamed `stock_zh_a_hist` to `stock_zh_a_hist_em`. | Transparently recorded in `reports/data_quality.json:52-54` (`status: "offline_skipped"`) and rendered cleanly via `st.info` in `dashboard/pages/1_Overview.py:90-93`. Non-blocking. | **OPEN (Non-Blocking)** |
| **P2-4** | P2 (Advisory) | Stage 1a in `scripts/final_eval.py:340-354` evaluates `AlphaFactorPool` on the test-date slice without prepending pre-test warmup rows for rolling RL ops. | Strictly conservative (zero future leakage); Stage 1b (`scripts/final_eval.py:379-390`) prepends 100-day causal lookback prior to `test_start`. Non-blocking. | **OPEN (Non-Blocking)** |
| **P2-5** | P2 (Advisory) | Static BaoStock industry classification snapshot (`2.90%` unknown rate in `reports/data_quality.json:33`). | Inherent limitation of free public BaoStock archives (no historical industry reassignment log). Non-blocking. | **OPEN (Non-Blocking)** |

---

## 2. P0 (Critical) Anti-Cheating & Causality Audit — 0 Issues Found

### 2.1 Zero Look-Ahead Bias & Strict Causality
- **Causal Backward Adjustment & PIT Constituents**: Frozen contract `alphalob/schema.py:7-12` enforces causal `adj_factor` normalized to `1.0` at each security's first date. Independently verified bit-for-bit under future perturbation and truncation across all 28 columns of `clean_ashare_daily`, `build_universe`, `clean_ashare_min5` (`reports/verifications/W1_data.md:23-28`), all 17 registered daily factors + 42 CPU/CUDA PyTorch operators + 6 LOB microstructure functions (`reports/verifications/W2_quant.md:68-72`), `optimize_portfolio_series` (`reports/verifications/W2_exec.md:30`), `OptimalExecutionEnv` under `50 ms` feed latency (`reports/verifications/W2_exec.md:41`), and `AShareBacktester` + CNE `t-1` attribution (`reports/verifications/W3_core.md:80,86`).
- **Train-Only Scalers & Purged Walk-Forward**: Verified zero label overlap + embargo and bit-exact invariance of `RidgeAlphaModel` / `GRUAlphaModel` scalers to `±1e9` val/test outliers (`reports/verifications/W2_quant.md:77-79`).

### 2.2 Test-Period Single-Read Lock (`allow_test=True`)
- **Static AST Gate (`tests/test_no_test_leak.py:114-152`)**: Scans every `.py` file in `alphalob/`, `scripts/` (excluding `final_eval.py`), and `benchmarks/` for both `allow_test=True` calls/defaults and locked test-date literals (`2024-01-01`, `2024-12-08`, `2024-12-09`, `2024-12-10`).
- **Direct Code Verification**:
  - `scripts/run_pipeline.py`: Explicitly passes `allow_test=False` at every split load / split builder / ablation call (`L403, L404, L431, L432, L482, L579, L696`), filters `universe.parquet` and `min5/*.parquet` strictly `<= val_end` (`L439, L450-455`), and calibrates Binance L2 strictly on `train_dates` (`2024-12-01..2024-12-07`, confirmed in `reports/sim_calibration.json:7,78-86`).
  - `scripts/final_eval.py`: The **sole** file passing `allow_test=True` (`L283, L352, L512, L562`), strictly loading frozen serialized artifacts (`factor_pool.pkl`, `models_bundle.pkl`, `exec_bundle.pkl`, `rl_exec_agent.pt`) at `L259-265` with zero retraining, refitting, factor selection, or hyperparameter tuning on test splits.
  - `benchmarks/bench_polars_vs_pandas.py:116-122`: Filters processed A-share daily data strictly `<= val_end` (`2015-01-05..2023-12-29`).
  - `benchmarks/bench_numba_vs_python.py:106-127`: Reads only `train_dates[0]` (`2024-12-01`).

### 2.3 Exhaustive Numerical Audit: `resume_final.md` ↔ `reports/metrics.json` ↔ Source Artifacts
Every single numerical value in `resume_final.md` was cross-checked verbatim against `reports/metrics.json` and the underlying `source_file` JSON artifacts:

| # | `resume_final.md` Claim & Lines | `reports/metrics.json` Key & Raw Value | Source Artifact Raw Value | Audit Result |
|---|---|---|---|---|
| 1 | Polars speedup `2.96x` (L13, L22, L31) | `bench.polars_vs_pandas.speedup_median`: `2.956065175485173` | `reports/bench_polars_vs_pandas.json:2`: `2.956065175485173` (`2.14337s / 0.72508s`) | **EXACT** |
| 2 | Polars Peak RSS `+36.3%` higher / reduction `-36.3%` (L13, L22, L31) | `bench.polars_vs_pandas.peak_rss_reduction_pct`: `-36.2978536847514` | `reports/bench_polars_vs_pandas.json:5-7`: `polars=1129.414 MB`, `pandas=828.637 MB`, `reduction=-36.2979%` | **EXACT** |
| 3 | Polars vs Pandas parity `< 1e-5` (L22) | `extra.parity_max_abs_diff`: `4.511946372076636e-13` | `reports/bench_polars_vs_pandas.json:10`: `4.51e-13` (`< 1e-5` hard assertion) | **EXACT** |
| 4 | RL mining trials `1280` (L14, L32, L43) | `factor_pool.oos_mean_rankic.n_trials`: `1280` | `reports/factor_pool_summary.json:9`: `1280` | **EXACT** |
| 5 | Factor pool OOS RankIC `0.0435` (L14, L32) | `factor_pool.oos_mean_rankic`: `0.0434759465114458` | `reports/factor_pool_summary.json:2`: `0.0434759465114458` | **EXACT** |
| 6 | Factor pool OOS ICIR `0.27` (L14, L32) | `factor_pool.oos_icir`: `0.2713169359525548` | `reports/factor_pool_summary.json:4`: `0.2713169359525548` | **EXACT** |
| 7 | Two-side cost `30 bps` (L15, L32) | `backtest.cost_bps_two_side`: `30.0` | `reports/backtest_summary.json:15,34-37`: `30.0` (`2×2.5 + 5.0 + 2×10.0`) | **EXACT** |
| 8 | A-share test range `2024-01-02..2025-12-31` (L15, L32, L41) | `backtest.oos_ann_excess.data_range` | `reports/backtest_summary.json:70` | **EXACT** |
| 9 | OOS Ann. Excess `-20.02%` (L15, L32) | `backtest.oos_ann_excess`: `-0.20015612144827077` | `reports/backtest_summary.json:4`: `-0.20015612144827077` (honest decay framing triggered) | **EXACT** |
| 10 | OOS IR `-3.76` (L15, L32) | `backtest.oos_ir`: `-3.7645844235738313` | `reports/backtest_summary.json:6`: `-3.7645844235738313` | **EXACT** |
| 11 | OOS Max Drawdown `19.78%` (L15, L32) | `backtest.oos_max_dd`: `0.1977567571499973` | `reports/backtest_summary.json:8`: `0.1977567571499973` | **EXACT** |
| 12 | Numba warm speedup `24.92x` (L23, L31) | `bench.numba_vs_python.speedup`: `24.92076232085249` | `reports/bench_numba_vs_python.json:2`: `24.92076232085249` (`145.931ms / 5.8558ms`, cold `440.77ms`, `bit_exact_parity=true`) | **EXACT** |
| 13 | Numba warm throughput `3415.42 万笔/秒` (L23, L31) | `bench.numba_vs_python.ticks_per_sec_wan`: `3415.41719317339` | `reports/bench_numba_vs_python.json:3`: `3415.41719317339` (`200k / 5.8558ms / 1e4`) | **EXACT** |
| 14 | Crypto test range `2024-12-08..2024-12-10 (Binance BTCUSDT test, simulated L2)` (L24, L33, L42) | `execution.is_reduction_bps_vs_twap.data_range` | `reports/execution_summary.json:393` | **EXACT** |
| 15 | RL PPO IS reduction vs TWAP `0.90 bps`, 95% CI `[0.50, 1.27]`, fill ratio `84.4%` (L24, L33) | `execution.is_reduction_bps_vs_twap`: `0.901014`, CI `[0.502897, 1.267620]`, fill `0.844424` | `reports/execution_summary.json:63,65-66,70` (`n_episodes=24`) | **EXACT** |
| 16 | RL PPO IS reduction vs VWAP `0.91 bps`, 95% CI `[0.50, 1.27]` (L24, L33) | `execution.is_reduction_bps_vs_vwap`: `0.906258`, CI `[0.503177, 1.273001]` | `reports/execution_summary.json:91,93-94` (`n_episodes=24`) | **EXACT** |
| 17 | Provenance block (`git_commit=ab198bb`, `config_hash=1667cfb0830c`, `provisional=True`) (L39-44) | Matches all 12 entries in `reports/metrics.json` | Matches `reports/final_eval_manifest.json` & all 5 source JSON artifacts | **EXACT** |

### 2.4 Honesty Disclosures & Zero Hardcoded Metrics
- **Synthetic L2 Disclosure**: All 4 L2/execution entries in `reports/metrics.json` carry `"simulated": true`, dynamically propagated from `bench_numba_vs_python.json:23` and `execution_summary.json:2` via `scripts/make_metrics.py:275,319` (failing `--check` if tampered to `false`, tested in `tests/test_no_test_leak.py:398-434`). Prominent disclaimers appear in `resume_final.md:6,23,24,31,33`, `README.md:42,130`, `dashboard/data_loader.py:29-33`, and `dashboard/pages/5_Optimal_Execution.py:189-194`.
- **Provisional MVP Banner**: All 12 entries carry `"provisional": true`; rendered at `resume_final.md:3-4` and via `dl.render_provenance_badges` across all dashboard pages.
- **Honest Weak/Negative OOS Reporting**: Negative A-share OOS excess return (`-20.02%`, IR `-3.76`) is reported verbatim with automatic `"稳健性与衰减分析"` framing (`scripts/make_metrics.py:551-567`, `resume_final.md:10,15,32`).
- **Zero Hardcoded Metrics**: Verified across `scripts/make_metrics.py`, `dashboard/**/*.py`, `README.md`, and `docs/design.md`.

---

## 3. P1 (Major) Provenance, Dashboard & A-Share Rules Audit — 0 Issues Found

1. **Provenance Integrity (`reports/metrics.json`)**: All 12 `REQUIRED_METRIC_KEYS` present with finite values, existing relative `source_file` paths, valid `git_commit` (`ab198bb`), `config_hash` (`1667cfb0830c`), explicit `data_range`, integer `n_trials >= 1`, and boolean `provisional`/`simulated` flags.
2. **Strict Read-Only Dashboard (`dashboard/app.py`, `dashboard/data_loader.py`, `dashboard/pages/1..6`)**: Direct inspection of all 8 Python files confirms zero imports from `alphalob.*` compute/data/model/engine/sim/portfolio/backtest modules. Every page strictly reads pre-generated `reports/` artifacts, handles missing files gracefully, and renders provenance footers and mandatory disclosures (`PROVISIONAL`, `SIMULATED L2`, `BARRA_DISCLOSURE_TEXT`).
3. **A-Share Microstructure & Accounting Audit (`reports/backtest_summary.json:16-58`, `reports/barra_summary.json:22-23`)**:
   - `enforce_t_plus_1: true`, `enforce_limit_up_down: true` (`n_blocked_limit_up: 51`, `n_blocked_limit_down: 44`), `enforce_suspension: true` (`n_blocked_suspended: 1233`).
   - `max_participation_of_amount: 0.05` (`n_liquidity_clipped: 383`, `max_realized_participation: 0.05000000000000002`).
   - Exact daily NAV conservation (`max_nav_conservation_error: 0.0`, `min_cash: 1.15e-05 >= 0`).
   - Exact 30 bps two-side cost breakdown (`commission: 2.5 bps/side`, `stamp_duty_sell: 5.0 bps`, `slippage: 10.0 bps/side`, total cost `35,339,037.41 CNY`).
   - Exact CNE-like Barra additive identity (`max_daily_identity_error: 8.67e-18`, `cum_identity_error: 5.55e-17`).

---

## 4. Wave 0–Wave 4 Independent Verification Trail Audit

All 7 independent verification reports under `reports/verifications/` were directly inspected and remain `VERDICT: PASS`:

| Report | Wave / Scope | Verdict | Key Recorded Result |
|---|---|---|---|
| `reports/verifications/W0.md` | Wave 0 Contract, Env, GPU, CVXPY, Numba | **PASS** | `36 passed` (`tests/acceptance/test_w0_contract.py`) |
| `reports/verifications/W1_data.md` | W1-M1 A-Share Causal ETL & Perturbation Gate | **PASS** | `31 passed` (`tests/data`, `tests/lookahead`, `tests/acceptance/test_w1_data.py`) |
| `reports/verifications/W1_engine.md` | W1-M2a/M2b Crypto Sim & Numba/Python LOB Engine | **PASS** (R2) | `61 passed` post-`f2abbae`; 0 crossed books over 10k real trades; bit-exact parity |
| `reports/verifications/W2_quant.md` | W2-M3a Factors (17+42 ops) & W2-M4 Purged Models | **PASS** (R2) | `58 passed` post-`053a03a`; 8/8 lookahead perturbation tests incl. all 17 daily factors |
| `reports/verifications/W2_exec.md` | W2-M5a CVXPY Optimizer & W2-M6 Optimal Execution | **PASS** | `33 passed`; exact `power(1.5)` cone, A-C closed form, `50 ms` RL causal isolation |
| `reports/verifications/W3_core.md` | W3-M3b AlphaGen RL Mining & W3-M5b Backtest/CNE | **PASS** (R2) | `36 passed` post-`e34c208`; 650 RPN rollouts, multi-day suspension mark-price freeze |
| `reports/verifications/W4_delivery.md` | W4-M7a/M7b Dashboard, Benchmarks, Scripts, CI, Docs | **PASS** (R2) | `36 passed` post-`c4ea058`; headless `AppTest` 7/7 pages on real E2E reports; `compileall` 0 |

---

## 5. Non-Blocking P2 Notes (Informational Only)

1. **`P2-3` (`reports/data_quality.json:52-54`)**: `akshare==1.20.81` renamed `stock_zh_a_hist` -> `stock_zh_a_hist_em`; cross-check gracefully recorded `offline_skipped`. Future maintenance can update the API name in `alphalob/data/ashare.py`.
2. **`P2-4` (`scripts/final_eval.py:340-354`)**: Stage 1a evaluates `AlphaFactorPool` directly on the test-date slice without prepending pre-test warmup rows (strictly conservative, zero leakage).
3. **`P2-5` (`reports/data_quality.json:33`)**: Static BaoStock industry snapshot (`2.90%` unknown rate) due to public archive availability.
4. **Cosmetic Notes**:
   - `reports/metrics.json` retains `git_commit: "ab198bb"` because the underlying numerical evaluation artifacts were generated at `ab198bb` (commit `8291d4a` modified only the resume renderer, unit test, and `PROGRESS.md` without re-evaluating test splits — honoring the single-pass test-evaluation discipline).
   - `resume_final.md:31` contains nested Chinese parentheses `（峰值 RSS 较 Pandas 增加 **+36.3%**（降幅 **-36.3%**））`, which is semantically clear and purely cosmetic.

---

## 6. Final Audit Certification

- **P0 (Critical) Findings**: `0`
- **P1 (Major) Findings**: `0`
- **P2 (Advisory / Non-Blocking) Findings**: `3` (`P2-3`, `P2-4`, `P2-5`)

AUDIT_VERDICT: PASS

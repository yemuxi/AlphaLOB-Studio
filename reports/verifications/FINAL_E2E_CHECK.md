# AlphaLOB-Studio Independent End-to-End Full-Pipeline Verification Report

- **VERDICT: PASS**
- **Verification Scope**: Fresh, adversarial, end-to-end re-verification of the entire AlphaLOB-Studio repository, frozen contracts, full test suite, all real MVP output artifacts (`reports/`), `resume_final.md`, isolated 5-step E2E pipeline reproducibility, live headless Streamlit server + `AppTest` rendering across all 7 pages on real `reports/`, anti-leakage / test-period lock audit, and processed data schema audit.
- **Repository HEAD Audited**: `69b28e0` (`chore(wave5): archive Wave 5 Round 2 Read-Only Final Audit PASS (0 P0, 0 P1) and mark GOAL_COMPLETE`)
- **Real MVP Artifacts Baseline Commit / Config Hash**: `ab198bb` / `1667cfb0830c`
- **Defect Summary**: **0 P0 (Critical)** | **0 P1 (Major)** | **6 P2 (Minor / Hygiene / Warnings — Non-Blocking)** | **5 Empirical / MVP Limitations (Honest Research Findings, Not Bugs)**

---

## Executive Checklist of All 7 Verification Gates

| # | Verification Gate | Status | Key Evidence |
|---|---|---|---|
| 1 | Workspace, Git & Contract Integrity | **PASS** *(with P2 hygiene note)* | `compileall` exit `0`; `compute_config_hash() == 1667cfb0830c` matches all 12 `metrics.json` entries; `git diff --stat` empty; 1 untracked stray intermediate file `reports/ablation_val.csv` flagged as P2. |
| 2 | Full Repository Test Suite | **PASS** | `.venv\Scripts\python -m pytest -q`: **`285 passed, 4 warnings in 78.22s`** (0 failed, 0 skipped, exit `0`). All 4 warnings inspected (2 expected CVXPY stress-test warnings + 2 benign `Pandas4Warning` deprecations). |
| 3 | Real MVP Artifacts & `resume_final.md` Deep Integrity Audit | **PASS** | Every artifact in `reports/` inspected: strict `EXECUTION_IS_SCHEMA` PASS, Barra additive identity error `8.67e-18 < 1e-10`, monotonic cost sensitivity `10/30/50 bps`, `max_pool_corr = 0.4067 <= 0.70`, `make_metrics.py --check` PASS, **19/19** `resume_final.md` cross-checks EXACT. |
| 4 | Fresh Isolated 5-Step E2E Reproducibility Check | **PASS** | Complete 5-step smoke pipeline (`run_pipeline` → `final_eval` → `bench_polars_vs_pandas` → `bench_numba_vs_python` → `make_metrics --check`) executed in `.pytest_tmp\e2e_verify_smoke` with exit `0` at every stage; temp dir cleaned; real `reports/` untouched. |
| 5 | Live Streamlit Server & Real-Data `AppTest` (All 7 Pages) | **PASS** | Live headless probe `http://127.0.0.1:8509/_stcore/health` → `200 'ok'`; `AppTest` across `app.py` + 6 pages on real `reports/`: **0 exceptions, 0 errors, 0 `"N/A"`/`NaN` KPIs across all 43 metric cards**, **15/15** artifacts Available, **20/20** Plotly charts rendered, all mandatory banners (`PROVISIONAL`, `SIMULATED L2`, `self-constructed CNE`) verified. |
| 6 | Anti-Leakage, Test-Period Lock & Processed Data Schemas | **PASS** | `allow_test=True` exists **exclusively** in `scripts/final_eval.py` (`L283, L352, L512, L562`); `daily.parquet`, `universe.parquet`, and `min5/*.parquet` strictly pass `ASHARE_*_SCHEMA` (`allow_extra=False`) with zero NaNs. |
| 7 | Honest Risk / Defect Classification | **PASS** | 0 P0, 0 P1; 6 non-blocking P2 items and 5 empirical/MVP limitations cleanly separated and documented below. |

---

## Detailed Evidence by Check

### Check 1: Workspace, Git & Contract Integrity

**Commands Executed & Outputs**:
1. `git status --short -uall` (exit `0`):
   ```text
   ?? reports/ablation_val.csv
   ```
   - Zero modified/dirty tracked files (`git diff --stat` empty).
   - **Flagged (P2-1)**: `reports/ablation_val.csv` is an untracked stray intermediate validation file written by `scripts/run_pipeline.py` (`.gitignore` ignores `*.parquet` so `reports/factor_pool_val.parquet` is ignored, but does not ignore `reports/ablation_val.csv`).
2. `git log -n 8 --oneline` (exit `0`):
   ```text
   69b28e0 chore(wave5): archive Wave 5 Round 2 Read-Only Final Audit PASS (0 P0, 0 P1) and mark GOAL_COMPLETE
   8291d4a fix(audit): resolve P1-1 Polars RSS sign wording, P2-1 CNE disclosure, and P2-2 PROGRESS sync
   7a285ac chore(mvp): commit real MVP pipeline reports, metrics.json, and resume_final.md for Wave 5 audit
   ab198bb test(wave4): record W4_delivery PASS (all Wave 0-4 tasks VERIFIED_DONE)
   c4ea058 fix(wave4): resolve D1-D6 dashboard schema binding, make_metrics simulated propagation, and CI coverage
   935d6b5 test(wave4): record W4_delivery FAIL (6 integration defects for Fix Round 1)
   cc67c4e feat(wave4): implement read-only Streamlit dashboard, benchmarks, pipeline/final_eval/make_metrics, docs, and CI (pending verify)
   6f1dc0d test(wave3): record W3_core PASS (all Wave 3 tasks VERIFIED_DONE)
   ```
3. Config Hash Verification (exit `0`):
   - `alphalob.config.compute_config_hash()` = `1667cfb0830c`
   - Unique `config_hash` across all 12 entries in `reports/metrics.json` = `['1667cfb0830c']` (`MATCH: True`).
   - Unique `git_commit` across `reports/metrics.json` = `['ab198bb']` (real MVP evaluation baseline; subsequent commits `7a285ac`, `8291d4a`, `69b28e0` did not re-run test evaluation, honoring single-pass test-split discipline).
4. `.venv\Scripts\python -m compileall -q alphalob dashboard benchmarks scripts tests` (exit `0`):
   - Zero syntax/compilation errors across all 5 packages/directories.

---

### Check 2: Full Repository Test Suite

**Command Executed**:
```powershell
.venv\Scripts\python -m pytest -q
```
**Result**: Exit code `0` — **`285 passed, 4 warnings in 78.22s (0:01:18)`** (0 failed, 0 skipped, 0 xfailed).

**Warning-by-Warning Inspection**:
1. `tests/acceptance/test_w2_exec.py::test_w2_portfolio_infeasible_lockup_stress_soft_relaxation` — `alphalob/portfolio/optimizer.py:117: UserWarning: Solution may be inaccurate...`
   - **Assessment**: Benign. This acceptance test intentionally constructs an infeasible lockup stress scenario to verify soft-relaxation fallback behavior in CVXPY.
2. `tests/acceptance/test_w2_exec.py::test_w2_portfolio_turnover_penalty_monotonicity` — `alphalob/portfolio/optimizer.py:117: UserWarning: Solution may be inaccurate...`
   - **Assessment**: Benign. Solver precision notice during extreme turnover-penalty sweep; all monotonicity assertions passed cleanly.
3. & 4. `tests/acceptance/test_w4_delivery.py::test_bench_polars_vs_pandas_methodology_and_parity` — `benchmarks/bench_polars_vs_pandas.py:243` and `:271`: `Pandas4Warning: The inplace keyword in DataFrame.drop is deprecated (PDEP-8)`.
   - **Assessment**: Non-blocking **P2-2** deprecation tech debt. Zero numerical impact (`parity_max_abs_diff = 4.51e-13`).

---

### Check 3: Real MVP Artifacts Deep Data Integrity Inspection

Every single file in `reports/` was audited via read-only Python scripts:

1. **`reports/metrics.json` & `scripts/make_metrics.py --check`**:
   - Command: `.venv\Scripts\python scripts\make_metrics.py --check` → Exit `0`:
     `[METRICS CHECK PASS] 12 required metrics verified with full provenance -> ...\reports\metrics.json`
   - Verified `git diff --stat` remained completely empty after running `--check`, confirming byte-for-byte deterministic reproduction. (Note **P2-5**: `make_metrics.py --check` always rewrites `metrics.json` prior to checking.)
   - All 12 required metrics have finite values, valid `source_file`, `git_commit="ab198bb"`, `config_hash="1667cfb0830c"`, `provisional=true`, and accurate `simulated` flags (`true` on all 4 L2/execution entries, `false` on all 8 A-share/Polars entries).

2. **`reports/factor_pool.parquet` & `reports/factor_pool_summary.json`**:
   - Shape: `10 × 12`, zero nulls/NaNs.
   - All 10 `expr_str` / `expr_rpn` formulas are valid non-empty symbolic expressions.
   - Pairwise correlation constraint: `max(max_pool_corr) = 0.4067 <= 0.70` (**PASS**).
   - Multiple-testing provenance: `n_trials = 1280` for all 10 factors; `holm_p_val` in `[7.536e-36, 0.8473]` (strictly in `[0, 1]`, **9 / 10** significant at `p < 0.05`).
   - Pool OOS summary (`2024-01-02..2025-12-31`, `479` days): `oos_mean_rankic = 0.043476`, `oos_icir = 0.271317`, `oos_t_stat = 5.938`, `oos_p_val = 5.55e-09`, `dsr_prob = 0.9956`.

3. **`reports/ablation.csv`**:
   - Shape: `8 × 9` — all 4 models (`base_ridge`, `base_rl_lgbm`, `base_rl_gru`, `ensemble_all`) present across both `val` and `test` splits, all values finite:
     - **`val` split**: `base_ridge` (`RankIC=-0.0059`, `Sharpe=0.32`) → `base_rl_lgbm` (`0.0289`, `3.09`) → `base_rl_gru` (`0.0359`, `3.10`) → **`ensemble_all` (`0.0368`, `3.33`)** (ensemble best on val).
     - **`test` split**: `base_ridge` (`0.0101`, `0.87`) → `base_rl_lgbm` (`0.0173`, `1.24`) → `base_rl_gru` (`0.0261`, `1.12`) → `ensemble_all` (`0.0239`, `1.06`) (honest OOS behavior: GRU slightly outperforms ensemble on test RankIC while ensemble stabilizes turnover at `0.217` vs GRU `0.280`).

4. **`reports/equity_curve.parquet` & `reports/backtest_summary.json`**:
   - Shape: `484 × 23`, date range `2024-01-03` to `2025-12-31`, strictly monotonic with 484 unique dates.
   - Zero NaN/Inf across all float columns.
   - Accounting invariants: `nav` in `[82.50M, 106.00M]` (`> 0`, final `89.36M`), `cash` in `[1.15e-05, 5.23M]` (`>= 0`), `max_nav_conservation_error = 0.0`.
   - Recomputed peak-to-trough drawdown `0.1977567571499973` matches `backtest_summary.json` (`oos_max_dd = 0.1977567571499973`) identically.
   - Turnover & costs: `avg_daily_turnover = 0.2563` (`min 0.1255`, `max 0.4994`), `total_cost_drag = 0.3720` (`35,339,037.41 CNY` at 30 bps two-sided).
   - A-share constraints active & verified: `enforce_t_plus_1=true`, `n_blocked_limit_up=51`, `n_blocked_limit_down=44`, `n_blocked_suspended=1233`, `n_liquidity_clipped=383`, `max_realized_participation=0.05000000000000002`.

5. **`reports/cost_sensitivity.parquet`**:
   - Shape: `3 × 15` across `10 / 30 / 50 bps`:
     - `10 bps`: `final_nav = 114,541,187.13`, `ann_return = +7.32%`, `oos_ann_excess = -8.96%`, `oos_ir = -1.57`, `oos_max_dd = 15.49%`, `total_cost_drag = 12.41%`
     - `30 bps`: `final_nav = 89,355,877.11`, `ann_return = -5.69%`, `oos_ann_excess = -20.02%`, `oos_ir = -3.76`, `oos_max_dd = 19.78%`, `total_cost_drag = 37.20%`
     - `50 bps`: `final_nav = 69,817,329.60`, `ann_return = -17.06%`, `oos_ann_excess = -29.67%`, `oos_ir = -5.95`, `oos_max_dd = 30.77%`, `total_cost_drag = 61.79%`
   - **Monotonicity**: Strictly decreasing `ann_return` and `oos_ann_excess` across `10 < 30 < 50 bps` (**PASS**).

6. **`reports/barra_attribution.parquet` & `reports/barra_summary.json`**:
   - Shape: `483 × 16`, zero nulls/NaNs/Infs.
   - Independent exact additive identity verification:
     - `max|sum(5 styles) - style_total_contrib| = 0.000e+00`
     - `max|(style_total_contrib + industry_contrib + specific_alpha) - total_active_ret| = 8.674e-18 < 1e-10` (**PASS**)
   - Cumulative decomposition: `cum_total_active_ret = -5.03%` = `style (+0.06%) + industry (+0.36%) + specific_alpha (-5.44%)`.
   - Explicit CNE disclosure present: `"Barra-style attribution using self-constructed CNE-like style factors"`.

7. **`reports/quantile_nav.parquet` & `reports/ic_decay.parquet`**:
   - `quantile_nav.parquet`: `479 × 13`, zero NaN/Inf. Final cumulative NAV is strictly monotonic across all 5 quintiles: `Q1 = 0.7292 < Q2 = 0.9179 < Q3 = 0.9475 < Q4 = 1.1685 < Q5 = 1.5061`, `long_short_nav = 1.8495`.
   - `ic_decay.parquet`: `4 × 8` across horizons `1D / 5D / 10D / 20D` — all positive and rising with holding horizon (`1D: 0.0125 [t=1.62]`, `5D: 0.0239 [t=3.15]`, `10D: 0.0294 [t=3.92]`, `20D: 0.0370 [t=5.07]`).

8. **`reports/execution_is.parquet` & `reports/execution_summary.json`**:
   - Strict `validate_polars_schema(ex, EXECUTION_IS_SCHEMA, allow_extra=False)`: **PASS**.
   - Shape: `576 × 14` (`24` test episodes × `4` algos × `6` configurations: latencies `1/5/20/50 ms` at `prob_power` + queue models `proportional/risk_averse` at `5 ms`).
   - All 4 algos (`twap`, `vwap`, `almgren_chriss`, `rl_ppo`), 4 latencies (`1, 5, 20, 50`), 3 queue models (`prob_power`, `proportional`, `risk_averse`), and all 3 locked test dates (`2024-12-08..2024-12-10`) present; zero NaN/Inf; `fill_ratio` in `[0.1653, 1.0000]` (RL PPO mean `0.8444` vs TWAP `0.8075`).
   - `simulated: true`, disclosure `"simulated, calibrated on Binance trades and bookDepth"`.
   - Independent paired IS recomputation on default slice (`5.0 ms`, `prob_power`, `n=24` episodes):
     - `mean(twap - rl_ppo) = 0.9010140191 bps` (diff vs `execution_summary.json` = `2.22e-16`), 95% CI `[0.5029, 1.2676]` bps.
     - `mean(vwap - rl_ppo) = 0.9062577214 bps` (diff vs `execution_summary.json` = `2.22e-16`), 95% CI `[0.5032, 1.2730]` bps.

9. **Other JSON Artifacts**:
   - `data_quality.json`: `1,582,445` daily rows (`657` stocks, `0.0%` daily anomaly), `2,213,983` 5-min rows (`49` stocks, `48` monthly files, `0.305%` anomaly), `akshare_cross_check.status = "offline_skipped"` with upstream rename reason.
   - `sim_calibration.json`: `simulated=true`, trained strictly on `2024-12-01..2024-12-07` (`12,339,519` trades, `201,600` depth rows), `depth_profile_mape = 0.00739` (`0.74%`), `impact_r2 = 0.2588`.
   - `bench_polars_vs_pandas.json`: `speedup_median = 2.956x` (`0.725s` vs `2.143s`, `2,000,000` rows, `5` repeats), `peak_rss_reduction_pct = -36.30%` (`1129.41 MB` vs `828.64 MB`), `parity_max_abs_diff = 4.51e-13`.
   - `bench_numba_vs_python.json`: `speedup = 24.92x` (`5.856 ms` warm vs `145.931 ms` Python; `440.77 ms` cold JIT), `3415.42 万/s`, `bit_exact_parity = true`, `simulated = true`.
   - `final_eval_manifest.json`: `profile="mvp"`, `fast_smoke=false`, `provisional=true`, `n_trials=1280`, `simulated_l2=true`, `git_commit="ab198bb"`, `config_hash="1667cfb0830c"`.

10. **`resume_final.md` vs `reports/metrics.json` Line-by-Line Cross-Check**:
    - **19 / 19** checks passed verbatim (`2.96x`, `+36.3%` / `-36.3%`, `1280`, `0.0435`, `0.27`, `30 bps`, `-20.02%`, `-3.76`, `19.78%`, `24.92x`, `3415.42 万笔/秒`, `0.90 bps`, `0.91 bps`, `[0.50, 1.27]`, `84.4%`, `1667cfb0830c`, `ab198bb`).
    - Zero misleading claims: negative OOS excess return uses honest `"稳健性与衰减分析"` framing; Polars RSS increase is unambiguously stated as `"较 Pandas 增加 +36.3%（降幅 -36.3%）"`; style attribution explicitly states `"自建类 CNE 风格归因"`; `PROVISIONAL` and `simulated=true` disclosures are prominent.

---

### Check 4: Fresh Isolated End-to-End Pipeline Reproducibility Check

Executed all 5 pipeline stages cleanly into an isolated temporary directory (`.pytest_tmp\e2e_verify_smoke`), never touching real `reports/` or `data/processed/`:

| Stage | Command | Exit Code | Key Output |
|---|---|---|---|
| 1 | `.venv\Scripts\python scripts\run_pipeline.py --fast-smoke --skip-akshare --cpu --data-dir ... --artifacts-dir ... --reports-dir ...` | `0` | `n_trials=8`, `pool_size=4`, `config_hash=1667cfb0830c` |
| 2 | `.venv\Scripts\python scripts\final_eval.py --fast-smoke --data-dir ... --artifacts-dir ... --reports-dir ...` | `0` | `simulated_l2=true`, `provisional=true` |
| 3 | `.venv\Scripts\python benchmarks\bench_polars_vs_pandas.py --rows 50000 --repeats 1 --output ...` | `0` | `speedup=1.99x`, `parity_max_abs_diff=3.32e-13` |
| 4 | `.venv\Scripts\python benchmarks\bench_numba_vs_python.py --events 20000 --repeats 1 --n-orders 100 --output ...` | `0` | `speedup=17.82x`, `bit_exact_parity=true` |
| 5 | `.venv\Scripts\python scripts\make_metrics.py --reports-dir ... --output ... --render-resume ... --check` | `0` | `[METRICS CHECK PASS] 12 required metrics verified` + `[RESUME RENDERED]` |

- Generated all 22 expected smoke artifacts cleanly; temporary directory deleted (`CLEANED_TMP=True`); `git diff --stat` remained empty.

---

### Check 5: Live Streamlit Dashboard & Real-Data KPI Rendering Verification

1. **Live Headless Server Probe**:
   - Started `streamlit run dashboard/app.py --server.headless=true --server.port=8509 --server.address=127.0.0.1`
   - HTTP GET `http://127.0.0.1:8509/_stcore/health` → **`status=200, body='ok'`**; subprocess cleanly terminated.

2. **`streamlit.testing.v1.AppTest` Against REAL `reports/` Across All 7 Pages**:

| Page | Exceptions / Errors | Metrics Rendered | Any `"N/A"` / `NaN`? | DataFrames | Plotly Charts | Required Banners Verified |
|---|---|---|---|---|---|---|
| `dashboard/app.py` | `0 / 0` | `8` (`-20.02%`, `-3.76`, `19.78%`, `0.0435`, `0.90 bps`, `2.96x`, `24.92x`, `3415.42 万 Tick/s`) | **No (0)** | `2` (`15/15` artifacts `✅ Available`) | `0` (home) | `PROVISIONAL` warning + `SIMULATED` info |
| `pages/1_Overview.py` | `0 / 0` | `11` (`-20.02%`, `-3.76`, `19.78%`, `25.63%`, `1,582,445`, `657`, `2.36%`, `0.000%`, `2,213,983`, `49`, `0.305%`) | **No (0)** | `2` (`7×3`, `7×2`) | `3` (NAV, DD, Turnover) | `PROVISIONAL` warning + `SIMULATED` info + AKShare `offline_skipped` info |
| `pages/2_Factor_Pool.py` | `0 / 0` | `4` (`10`, `1,280`, `0.407`, `9 / 10`) | **No (0)** | `1` (`10×12`) | `2` (IC Decay, 5-Quintile NAV) | `PROVISIONAL` warning + `SIMULATED` info |
| `pages/3_Model_Ablation.py` | `0 / 0` | `0` (table+charts) | **No (0)** | `1` (`4×9`, both `test` & `val` selectbox verified) | `2` (RankIC/ICIR, Return/Risk/Sharpe) | `PROVISIONAL` warning + `SIMULATED` info |
| `pages/4_Portfolio_Attribution.py` | `0 / 0` | `4` (`-5.03%`, `-5.44%`, `0.41%`, `8.67e-18`) | **No (0)** | `1` (`3×15`) | `5` (Cum Attr, Breakdown, Exposures, Cost Drag, Cost IR) | `PROVISIONAL` warning + `SIMULATED` info + **`self-constructed CNE`** info |
| `pages/5_Optimal_Execution.py` | `0 / 0` | `8` (`0.74%`, `0.2588`, `20.40`, `12,339,519`, `1.498`, `0.197`, `2.149`, `1`) | **No (0)** | `2` (`4×7`, `5×5`) | `4` (IS+CI, Latency, Queue, Depth Profile) | `PROVISIONAL` warning + **`SIMULATED L2`** warning |
| `pages/6_Benchmarks.py` | `0 / 0` | `8` (`2.96x`, `-36.3%`, `725.08 ms`, `2.143 s`, `24.9x`, `3415.42 万 Tick/s`, `5.86 ms`, `440.77 ms`) | **No (0)** | `1` (`16×2`) | `4` (Polars RT, Polars RSS, Numba RT, Throughput) | `PROVISIONAL` warning + **`SIMULATED L2`** warning |

- **Source-Code Audit of All 7 Pages**: Verified zero charts, tables, or sections silently skipped due to column or key mismatches on real `reports/`. Interactive split switcher on `3_Model_Ablation.py` verified for both `'test'` and `'val'` (`0` exceptions).

---

### Check 6: Anti-Leakage, Test-Period Lock & Processed Data Schemas

1. **Repository-Wide `allow_test` Audit** (`alphalob/`, `dashboard/`, `benchmarks/`, `scripts/`):
   - `allow_test=True` appears **exclusively** in `scripts/final_eval.py` (`L283`, `L352`, `L512`, `L562`).
   - All other call sites (`scripts/run_pipeline.py`, `alphalob/data/calibrate.py`, `alphalob/mining/ppo.py`) explicitly pass `allow_test=False`, and all loaders/evaluators default to `allow_test: bool = False` with `PermissionError` guards.

2. **Processed Data Schema & Completeness Audit (`data/processed/ashare/`)**:
   - `daily.parquet`: Strict `ASHARE_DAILY_SCHEMA` (`allow_extra=False`) **PASS** | `1,582,445 × 28`, `657` stocks, `2,674` dates (`2015-01-05..2025-12-31`), **0 NaNs**, expected nulls only (`volume/amount`: `0.0828%`, `float_mktcap`: `0.0979%`, `turn`: `2.3570%` matching `2.3571%` suspension rate).
   - `universe.parquet`: Strict `ASHARE_UNIVERSE_SCHEMA` (`allow_extra=False`) **PASS** | `1,582,445 × 5`, `657` stocks, `2,674` dates.
   - `min5/*.parquet`: Strict `ASHARE_MIN5_SCHEMA` (`allow_extra=False`) **PASS** | `48` monthly parquet files, `2,213,983 × 10`, `49` stocks integrated out of `49` raw `min5` stock files (`2022-01-04..2025-12-31`).

---

## Check 7: Honest Risk / Defect Classification

### P0 (Critical Bugs / Integrity Failures) — `0`
- None found.

### P1 (Major Functional / UX / Data Bugs) — `0`
- None found.

### P2 (Minor Technical Debt / Hygiene / Warnings — Non-Blocking) — `6`
1. **P2-1 (Workspace Hygiene)**: Untracked intermediate file `reports/ablation_val.csv` remains in `git status` (`?? reports/ablation_val.csv`) because `.gitignore` ignores `*.parquet` (hiding `factor_pool_val.parquet`) but not `reports/ablation_val.csv`. Recommend adding `reports/ablation_val.csv` to `.gitignore` or writing validation intermediates into `artifacts/`.
2. **P2-2 (Deprecation Warning)**: `benchmarks/bench_polars_vs_pandas.py:243` and `:271` use `work.drop(..., inplace=True)`, emitting 2 `Pandas4Warning` deprecation warnings under Pandas 3.x. Recommend replacing with `work = work.drop(...)`.
3. **P2-3 (Upstream API Rename)**: `akshare==1.20.81` renamed `stock_zh_a_hist` to `stock_zh_a_hist_em`, causing `akshare_cross_check` in `alphalob/data/ashare.py` to degrade gracefully to `offline_skipped`.
4. **P2-4 (Conservative Test Warmup)**: `scripts/final_eval.py:340-354` Stage 1a evaluates `AlphaFactorPool` directly on the test-date slice without prepending pre-test lookback warmup rows (strictly conservative, zero future leakage).
5. **P2-5 (CLI Side Effect)**: `scripts/make_metrics.py --check` always rewrites `reports/metrics.json` before running validation checks (deterministic and produced zero git diff, though a strictly read-only `--check-only` mode would be cleaner).
6. **P2-6 (Cosmetic)**: `resume_final.md:31` contains nested Chinese parentheses `（峰值 RSS 较 Pandas 增加 **+36.3%**（降幅 **-36.3%**））`.

### Empirical / MVP Limitations (Honest Research Findings — Not Bugs) — `5`
1. **Negative A-Share OOS Net Excess Return (`-20.02%`, IR `-3.76`)**: Despite strong gross cross-sectional signal (`Q5=1.506` vs `Q1=0.729`, `Long-Short=1.850`, IC rising monotonically from `0.0125` at 1D to `0.0370` at 20D), daily rebalancing produces `25.63%` average daily turnover, incurring `37.20%` cumulative cost drag (`35.34M CNY`) at `30 bps` two-sided alongside `-5.03%` gross active return. Honestly disclosed in `resume_final.md` and `reports/`.
2. **Polars Higher Peak RSS (`+36.3%` vs Pandas)**: Polars achieves `2.96x` median speedup (`0.725s` vs `2.143s` on 2M rows) at the cost of higher multi-threaded peak RSS (`1129.4 MB` vs `828.6 MB`, reduction `-36.3%`). Accurately worded in `resume_final.md` and `6_Benchmarks.py`.
3. **Partial MVP 5-Min Coverage (`49 / 200` ZZ500 Stocks)**: `49` raw `min5` stock files were downloaded and 100% cleanly integrated into `48` monthly parquet files (`2.21M` rows). Appropriately flagged `provisional: true`.
4. **Static BaoStock Industry Snapshot**: `2.90%` unknown industry rate in `reports/data_quality.json` due to public archive availability.
5. **Simulated Crypto L2 LOB**: Optimal execution (`+0.90 bps` vs TWAP, `+0.91 bps` vs VWAP, 95% CI `[0.50, 1.27]`) and Numba throughput (`24.92x`, `3415.42 万/s`) run on a synthetic L2 simulator calibrated on real Binance `aggTrades` + `bookDepth` (`depth_profile_mape = 0.74%`), explicitly marked `simulated: true` everywhere.

---

## Final Determination

- **VERDICT: PASS** (0 P0, 0 P1 across all 7 independent end-to-end verification gates).

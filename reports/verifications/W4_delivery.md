# Wave 4 Independent Verification Report — Tasks W4-M7a & W4-M7b

**VERDICT: FAIL**

- **Verifier**: Verifier-UI-Benchmarks (Independent Fresh-Context Wave 4 Verifier)
- **Scope**: `dashboard/`, `benchmarks/`, `scripts/run_pipeline.py`, `scripts/final_eval.py`, `scripts/make_metrics.py`, `README.md`, `docs/design.md`, `.github/workflows/ci.yml`
- **Acceptance Test Suite Created**: `tests/acceptance/test_w4_delivery.py`
- **Summary**: Builder unit tests (`tests/dashboard/test_dashboard.py`, `tests/test_no_test_leak.py`) pass (18/18) ONLY because each Builder tested against its own hand-crafted mock JSON schemas. Independent end-to-end integration verification running the real pipeline (`run_pipeline.py` -> `final_eval.py` -> `bench_*.py` -> `make_metrics.py`) into `dashboard/` uncovered **5 reproducible defects** (4 P1 cross-module schema / provenance-check bugs + 1 P2 CI exclusion bug), causing **5/15** independent acceptance tests in `tests/acceptance/test_w4_delivery.py` to fail.

---

## 1. Exact Commands Executed & Exit Codes

| # | Command | Exit Code | Key Output |
|---|---------|-----------|------------|
| 1 | `.venv\Scripts\python -m pytest tests/dashboard tests/test_no_test_leak.py -v` | `0` | `18 passed in 8.76s` (Builder unit tests only) |
| 2 | Isolated E2E smoke in `%TEMP%\alphalob_w4_verify_*`: `run_pipeline.py --profile mvp --fast-smoke --cpu --skip-akshare` -> `final_eval.py --profile mvp --fast-smoke` -> `bench_polars_vs_pandas.py --rows 20000 --repeats 2` -> `bench_numba_vs_python.py --events 10000 --repeats 2 --n-orders 100` -> `make_metrics.py --check --render-resume` | `0` | All 5 stages succeeded in 37s; 21 artifacts generated; `parity_max_abs_diff=8.44e-15`; `bit_exact_parity=true`; `numba_cold_ms=442.12`, `numba_warm_ms_median=0.419`, `speedup=11.83x`; `[METRICS CHECK PASS] 12 required metrics verified` |
| 3 | Headless `AppTest` probe of `dashboard/app.py` + `1_Overview.py`..`6_Benchmarks.py` pointed at real isolated smoke `reports/` via `ALPHALOB_REPORTS_DIR` | `0` | Zero exceptions, **BUT** 5/8 KPIs on `app.py` rendered `N/A`, 6/8 KPIs on `6_Benchmarks.py` rendered `N/A` (incl. Cold JIT Compile Time & Warm Runtime), and `5_Optimal_Execution.py` omitted Paired Bootstrap IS table |
| 4 | `.venv\Scripts\python -m pytest tests/dashboard tests/test_no_test_leak.py tests/acceptance/test_w4_delivery.py -v` | `1` | `5 failed, 28 passed, 2 warnings in 47.34s` |

---

## 2. Acceptance Criteria Checklist

| # | Criterion | Status | Evidence |
|---|-----------|--------|----------|
| 1a | Dashboard AST read-only guard: ZERO static/dynamic imports of forbidden `alphalob.*` compute/data/model/engine modules across all `dashboard/**/*.py` | **PASS** | `test_dashboard_ast_zero_compute_imports_including_dynamic` PASSED across all 8 files in `dashboard/`. |
| 1b | Dashboard ZERO hardcoded metric values | **PASS** | `test_dashboard_ast_zero_hardcoded_metric_literals` PASSED (AST scan + `st.metric` literal audit). |
| 1c | Dashboard headless `AppTest` on empty `reports/` (zero exceptions, graceful fallbacks, CNE & SIMULATED disclosures) | **PASS** | `test_dashboard_empty_reports_headless_render` PASSED for `app.py` and all 6 pages. |
| 1d | Dashboard headless `AppTest` on **REAL** pipeline/benchmark/`metrics.json` reports (KPI binding, PROVISIONAL badge, SIMULATED banner, CNE disclosure, Cold JIT vs Warm runtime shown) | **FAIL** | **Defects D1, D2, D3, D6**: `app.py` shows `N/A` for 5/8 KPIs; `6_Benchmarks.py` shows `N/A` for 6/8 KPIs (including BOTH Cold JIT Compile Time & Warm Runtime) and skips 3/4 charts; `5_Optimal_Execution.py` skips Paired Bootstrap IS Reduction table; `1_Overview.py` ignores `akshare_cross_check`. |
| 2a | `benchmarks/bench_polars_vs_pandas.py`: isolated child subprocesses, `psutil` RSS polling (NO `tracemalloc`), identical Polars/Pandas ops, numerical parity `< 1e-5`, zero test-period dates, fast smoke run clean | **PASS** | `test_bench_polars_vs_pandas_methodology_and_parity` PASSED. Smoke run (`--rows 20000 --repeats 2`) produced `parity_max_abs_diff = 8.44e-15`; adversarial edge-case test (constant stock + 3.5x outlier spike) passed `< 1e-5`. |
| 2b | `benchmarks/bench_numba_vs_python.py`: separate fresh-subprocess cold JIT time (`numba_cold_ms`) vs warm median (`numba_warm_ms_median`), 100% bit-exact fills & status parity vs `run_matching_python`, never reads crypto `test_dates`, `simulated: true`, fast smoke run clean | **PASS** | `test_bench_numba_vs_python_methodology_and_bit_exact_parity` PASSED. Smoke run (`--events 10000 --repeats 2 --n-orders 100`) produced `bit_exact_parity=True`, `simulated=True`, `numba_cold_ms=442.12 > numba_warm_ms_median=0.419`. |
| 3a | AST & code audit: `run_pipeline.py` NEVER calls `allow_test=True` or reads test dates; `final_eval.py` NEVER retrains/refits/mines/tunes on test data | **PASS** | `test_pipeline_vs_final_eval_strict_lock_and_zero_test_retraining` PASSED. `final_eval.py` exclusively loads frozen artifacts and evaluates with `allow_test=True`. |
| 3b | Isolated end-to-end smoke pipeline (`run_pipeline` -> `final_eval` -> `bench_*` -> `make_metrics`) runs cleanly in temp dir without polluting repo `reports/` | **PASS** | `test_e2e_smoke_metrics_provenance_and_resume_content` PASSED. All 12 `REQUIRED_METRIC_KEYS` present with valid provenance & existing `source_file`. |
| 3c | `make_metrics.py --check` fails loudly (non-zero exit code) on missing key, missing `source_file`, `NaN` value, OR `simulated=False` on execution metrics | **FAIL** | **Defect D4**: Missing key, missing `source_file`, and `NaN` all fail loudly (exit code 1), **BUT** when `execution_summary.json` has `"simulated": false`, `build_metrics()` hardcodes `simulated=True`, causing `make_metrics.py --check` to exit `0` (`[METRICS CHECK PASS]`)! |
| 3d | `make_metrics.py --render-resume`: strictly uses `metrics.json`, renders `PROVISIONAL` badge and Binance L2 simulation disclosure, switches automatically to honest `"稳健性与衰减分析"` when `oos_ann_excess <= 0` | **PASS** | `test_make_metrics_render_resume_switches_framing_honestly` PASSED for both negative (`-3.15%` -> `"稳健性与衰减分析"`) and positive (`6.75%` -> `"样本外实测表现"`) OOS scenarios. |
| 4a | `README.md` & `docs/design.md`: zero hardcoded backtest/benchmark metric numbers, honest `simulated` & `provisional` & CNE disclosures, all 12 canonical keys documented | **PASS** | `test_readme_and_design_doc_integrity` PASSED. |
| 4b | `.github/workflows/ci.yml`: valid YAML referencing real test paths and running acceptance suite | **FAIL** | **Defect D5**: Valid YAML with real paths, **BUT** line 39 explicitly excludes Wave 4 acceptance tests (`--ignore=tests/acceptance/test_w4_delivery.py`), and line 31 omits `dashboard` from `compileall`. |

---

## 3. Reproducible Defect List

### Defect D1 (P1 — Critical Cross-Module Schema Breakage): `dashboard/pages/6_Benchmarks.py` cannot parse real benchmark JSON keys from `bench_polars_vs_pandas.py` & `bench_numba_vs_python.py`
- **File & Lines**:
  - `dashboard/pages/6_Benchmarks.py`, lines 48–75 (`_render_polars_vs_pandas`)
  - `dashboard/pages/6_Benchmarks.py`, lines 168–229 (`_render_numba_vs_python`)
- **Reproduction Command**:
  ```powershell
  .venv\Scripts\python -m pytest tests/acceptance/test_w4_delivery.py::test_dashboard_page_6_benchmarks_renders_real_cold_and_warm_kpis -v
  ```
- **Expected**: All 8 KPI cards on `6_Benchmarks.py` display numeric values from the real `reports/bench_polars_vs_pandas.json` and `reports/bench_numba_vs_python.json`, including **Cold JIT Compile Time (1st Call)** alongside **Warm Runtime (Numba @njit)**, and all 4 Plotly comparison charts render.
- **Actual**: 6 of 8 KPI cards render `"N/A"` and 3 of 4 Plotly charts are skipped:
  - `Polars Speedup: 'N/A'` (`bench_polars_vs_pandas.py` emits `"speedup_median"`, page looks for `"speedup"`/`"polars_speedup"`)
  - `Polars Median Runtime: 'N/A'` (emits `"polars_sec_median"`, page looks for `"polars_median_sec"`)
  - `Pandas Median Runtime: 'N/A'` (emits `"pandas_sec_median"`, page looks for `"pandas_median_sec"`)
  - `Single-Core Throughput: 'N/A'` (`bench_numba_vs_python.py` emits `"ticks_per_sec_wan"`, page looks for `"throughput_wan_ticks_per_sec"`)
  - `Warm Runtime (Numba @njit): 'N/A'` (emits `"numba_warm_ms_median"` in ms, page only looks for `*_sec` keys)
  - `Cold JIT Compile Time (1st Call): 'N/A'` (emits `"numba_cold_ms"` in ms, page only looks for `*_sec` keys)
  - `python_sec` is also `None` (emits `"python_ms_median"` in ms), so both Numba bar charts are skipped.
- **Suggested Fix**: Update `6_Benchmarks.py` to recognize `"speedup_median"`, `"polars_sec_median"`, `"pandas_sec_median"`, `"ticks_per_sec_wan"`, and millisecond keys `"numba_cold_ms"`, `"numba_warm_ms_median"`, `"python_ms_median"` (converting ms to seconds via `/ 1000.0`).

---

### Defect D2 (P1 — Critical Cross-Module Schema Breakage): `dashboard/app.py` fails to bind 5 of 8 KPI cards to the real `reports/metrics.json` keys emitted by `scripts/make_metrics.py`
- **File & Lines**: `dashboard/app.py`, lines 23–103 (`_extract_kpis`)
- **Reproduction Command**:
  ```powershell
  .venv\Scripts\python -m pytest tests/acceptance/test_w4_delivery.py::test_dashboard_app_binds_real_metrics_json_kpis -v
  ```
- **Expected**: All 8 Executive Summary KPI cards on `dashboard/app.py` display real numeric values from `reports/metrics.json`.
- **Actual**: 5 of 8 KPI cards render `"N/A"` on real `reports/metrics.json`:
  - `Ensemble OOS RankIC: 'N/A'` (`make_metrics.py` emits `"factor_pool.oos_mean_rankic"`)
  - `RL Execution IS Reduction vs TWAP: 'N/A'` (`make_metrics.py` emits `"execution.is_reduction_bps_vs_twap"`, page looks for `"execution.rl_vs_twap_is_reduction_bps"`)
  - `Polars vs Pandas Speedup: 'N/A'` (`make_metrics.py` emits `"bench.polars_vs_pandas.speedup_median"`, page looks for `"benchmarks.polars_speedup"`)
  - `Numba @njit Warm Speedup: 'N/A'` (`make_metrics.py` emits `"bench.numba_vs_python.speedup"`, page looks for `"benchmarks.numba_warm_speedup"`)
  - `Numba Throughput: 'N/A'` (`make_metrics.py` emits `"bench.numba_vs_python.ticks_per_sec_wan"`, page looks for `"benchmarks.numba_throughput_wan_ticks_per_sec"`)
- **Suggested Fix**: Add the canonical `scripts/make_metrics.py` keys (`bench.polars_vs_pandas.speedup_median`, `bench.numba_vs_python.speedup`, `bench.numba_vs_python.ticks_per_sec_wan`, `execution.is_reduction_bps_vs_twap`, `factor_pool.oos_mean_rankic`) as primary candidates in `dashboard/app.py:_extract_kpis`.

---

### Defect D3 (P1 — Cross-Module Schema Breakage): `dashboard/pages/5_Optimal_Execution.py` skips Paired Bootstrap IS Reduction table on real `reports/execution_summary.json`
- **File & Lines**: `dashboard/pages/5_Optimal_Execution.py`, lines 60–83 (`_render_paired_summary`)
- **Reproduction Command**:
  ```powershell
  .venv\Scripts\python -m pytest tests/acceptance/test_w4_delivery.py::test_dashboard_page_5_execution_renders_paired_summary_on_real_report -v
  ```
- **Expected**: `_render_paired_summary` renders the Paired Bootstrap IS Reduction table (95% CI vs TWAP & VWAP) from real `reports/execution_summary.json`.
- **Actual**: `alphalob/execution/rl_agent.py` & `scripts/final_eval.py` write `"paired_vs_twap"` and `"paired_vs_vwap"` (nested by algorithm, e.g. `{"rl_ppo": {"mean_reduction_bps": ..., "ci95_low": ..., "ci95_high": ..., "n_episodes": ...}}`), whereas `_render_paired_summary` only checks `"paired_vs_baselines"` / `"paired_stats"`. Result: table never renders (`len(at_p5.dataframe) == 1` instead of `>= 2`).
- **Suggested Fix**: Teach `_render_paired_summary` to also parse `"paired_vs_twap"` and `"paired_vs_vwap"` dicts and display rows such as `rl_ppo vs twap`, `rl_ppo vs vwap`, `almgren_chriss vs twap`, etc.

---

### Defect D4 (P1 — Provenance Verification Bypass): `scripts/make_metrics.py` hardcodes `simulated=True` in `build_metrics()`, so `--check` silently passes when `execution_summary.json` or `bench_numba_vs_python.json` has `"simulated": false`
- **File & Lines**: `scripts/make_metrics.py`, lines 287, 308, 336, 361 (`build_metrics`)
- **Reproduction Command**:
  ```powershell
  .venv\Scripts\python -m pytest tests/acceptance/test_w4_delivery.py::test_make_metrics_cli_check_fails_loudly_on_tampered_inputs -v
  ```
- **Expected**: Setting `"simulated": false` in `execution_summary.json` (or `bench_numba_vs_python.json`) and running `python scripts/make_metrics.py --reports-dir <dir> --output <dir>/metrics.json --check` MUST exit with non-zero code and report `MUST set simulated=True`.
- **Actual**: `build_metrics()` ignores `ex.get("simulated")` and `nb.get("simulated")` and hardcodes `simulated=True` on all four `SIMULATED_REQUIRED_KEYS`, so CLI `--check` exits with `returncode=0` (`[METRICS CHECK PASS]`).
- **Suggested Fix**: In `build_metrics()`, read `nb_sim = bool(nb.get("simulated", False))` and `ex_sim = bool(ex.get("simulated", False))` and pass `simulated=nb_sim` / `simulated=ex_sim` into `MetricProvenance(...)` so `check_metrics()` genuinely enforces `simulated=True` end-to-end via CLI.

---

### Defect D5 (P2 — CI Coverage Gap): `.github/workflows/ci.yml` excludes `tests/acceptance/test_w4_delivery.py` and omits `dashboard` from `compileall`
- **File & Lines**: `.github/workflows/ci.yml`, lines 31 and 39
- **Reproduction Command**:
  ```powershell
  .venv\Scripts\python -m pytest tests/acceptance/test_w4_delivery.py::test_ci_workflow_yaml_valid_and_runs_acceptance_suite -v
  ```
- **Expected**: CI runs the full offline unit + acceptance suite including `tests/acceptance/test_w4_delivery.py` and compiles `dashboard` alongside `alphalob benchmarks scripts tests`.
- **Actual**: Line 39 passes `--ignore=tests/acceptance/test_w4_delivery.py`, permanently bypassing Wave 4 acceptance verification in CI; line 31 runs `python -m compileall -q alphalob benchmarks scripts tests` (omitting `dashboard`).
- **Suggested Fix**: Remove `--ignore=tests/acceptance/test_w4_delivery.py` from line 39 and include `dashboard` in line 31 (`python -m compileall -q alphalob dashboard benchmarks scripts tests`).

---

### Defect D6 (P2 — Minor Schema Mismatch, Advisory): `dashboard/pages/1_Overview.py` ignores `"akshare_cross_check"` in real `reports/data_quality.json`
- **File & Lines**: `dashboard/pages/1_Overview.py`, line 39 (`_render_data_quality`)
- **Expected**: Render AKShare cross-check status/metrics when `data_quality.json` contains `"akshare_cross_check"` (as written by `scripts/run_pipeline.py` lines 184, 413, 419).
- **Actual**: Line 39 only checks `dq.get("cross_check")`, ignoring `"akshare_cross_check"`.
- **Suggested Fix**: Check `dq.get("cross_check") or dq.get("akshare_cross_check")` and handle `"status": "offline_skipped"` gracefully.

---

## 4. Verifier Scope Compliance Check
- Modified/created files strictly limited to:
  - `tests/acceptance/test_w4_delivery.py`
  - `reports/verifications/W4_delivery.md`
- Zero modifications to any production source file, config, doc, or repo `reports/` data artifact.

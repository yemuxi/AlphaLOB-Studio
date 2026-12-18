# Wave 1 Independent Verification Report (`W1-M1` Data + Anti-Lookahead Framework)

**VERDICT: PASS**

- **Verifier**: Verifier-Data-AntiLeak (Independent Wave 1 Verifier — Fresh Context)
- **Target Modules**: `alphalob/data/clean.py`, `alphalob/data/ashare.py`
- **Git Commit**: `df41e18`
- **Config Hash**: `1667cfb0830c`
- **Runtime**: Python `3.11.5` (`.venv\Scripts\python.exe`), `pytest 9.2.0`, Windows PowerShell 5.1
- **Verification Suites Created**:
  - `tests/lookahead/test_perturbation.py` (8 tests: 7 passed, 1 skipped pending Wave 2 `alphalob.factors.registry`)
  - `tests/acceptance/test_w1_data.py` (9 tests: 9 passed)
- **Builder Unit Tests Re-Run**:
  - `tests/data/test_ashare_clean.py` (15 tests: 15 passed)
- **Total Verification Run**: `31 passed, 1 skipped in 2.42s` (exit code `0`)

---

## 1. Acceptance Criteria Checklist

| # | Criterion | Status | Evidence |
|---|---|---|---|
| 1 | Zero look-ahead bias in `clean_ashare_daily` under future-data perturbation (prices, volume, turnover, `backAdjustFactor` + extra future corporate actions + truncation) | **PASS** | `tests/lookahead/test_perturbation.py::TestCleanAshareDailyNoLookahead::test_clean_ashare_daily_future_mutation_and_backadjust_perturbation` and `test_clean_ashare_daily_real_training_data_perturbation` (training period `<= 2022-12-31` only): ALL 28 columns on rows `<= t` are bit-for-bit identical (`assert_frame_equal(..., check_exact=True, check_dtypes=True)`). |
| 2 | Zero look-ahead bias in `build_universe` under future constituent snapshot mutations/additions & future `float_mktcap` perturbation | **PASS** | `tests/lookahead/test_perturbation.py::TestBuildUniverseAndMin5NoLookahead::test_build_universe_future_constituent_snapshot_perturbation`: `in_hs300`, `in_zz500`, `bench_weight` on all dates `<= t` are bit-for-bit identical under both future snapshot mutation/injection and strict truncation. Zero backward leakage on dates before the first snapshot. |
| 3 | Zero look-ahead bias in `clean_ashare_min5` | **PASS** | `tests/lookahead/test_perturbation.py::TestBuildUniverseAndMin5NoLookahead::test_clean_ashare_min5_future_perturbation`: bit-for-bit identical on rows `<= cutoff`. |
| 4 | Reusable `assert_panel_factor_no_lookahead(compute_fn, df, cutoff_date, cols)` helper + Wave 2 `alphalob.factors.registry` automatic hook | **PASS** | Helper verified by adversarial self-checks (`TestPerturbationHelperSelfCheck`): passes on strictly causal factor, raises `AssertionError` on `shift(-1)` forward leakage AND on global full-sample z-score leakage. Automatic Wave 2 hook (`test_all_registered_factors_zero_lookahead`) gracefully skips (`SKIPPED`) while `alphalob.factors.registry` does not yet exist, and will automatically test every registered factor once Wave 2 lands. |
| 5 | Board-aware price limits: ChiNext `sz.300001` pre-`2020-08-24` (10%) vs on/after `2020-08-24` (20%), STAR `sh.688001` (20%), ST (5%), Main board (10%), tolerance boundaries, one-word vs non-one-word, suspended suppression | **PASS** | `tests/acceptance/test_w1_data.py::TestBoardAwarePriceLimitsAcceptance` (2 tests): verified exact reform date boundary (`2020-08-21` vs `2020-08-24`), `sz.301*`, `sh.688*`, ST 5%, Main 10%, `limit_tolerance=0.002` upper/lower boundaries (`+9.81%`/`+9.79%`, `-9.81%`/`-9.79%`, `+19.81%`/`+19.79%`, `+4.81%`), custom tolerance override, one-word vs non-one-word, flat 0% bar, missing `pre_close`, and suspended days (`+25%`/`-25%` flat bar) strictly suppressed to `False`. |
| 6 | Strictly causal `float_mktcap` (forward-fill `float_shares` on suspended days only; NEVER backward-fill) | **PASS** | `tests/acceptance/test_w1_data.py::TestCausalFloatMktcapAcceptance::test_suspended_days_forward_fill_only_never_backward_fill`: initial suspended days remain `None` (never backward-filled), multi-day suspended rows use prior `float_shares` even when subsequent post-suspension day changes `float_shares` (4x unlock), and multi-stock isolation holds. |
| 7 | 5-min anomaly detection (`>20%` intraday jumps, non-positive/NaN prices, `high < low`, NO false positives across overnight gaps or stocks) | **PASS** | `tests/acceptance/test_w1_data.py::TestMin5AnomalyAcceptance` (2 tests): flags `+25%`/`-25%` intraday moves, `high < low`, negative/zero/NaN OHLC; does NOT flag `+19%`, `+45%` overnight gap, or cross-stock price jumps; invariant to shuffled input row ordering. |
| 8 | Real BaoStock training-period (`<= 2022-12-31` ONLY) integration test via `process_ashare_dataset` | **PASS** | `tests/acceptance/test_w1_data.py::TestRealBaoStockTrainingIntegration::test_process_ashare_dataset_on_real_training_parquets`: processed 5 real downloaded BaoStock stocks filtered strictly to `<= 2022-12-31` (never inspecting `2024+` test data); validated `ASHARE_DAILY_SCHEMA`, `ASHARE_UNIVERSE_SCHEMA`, `data_quality.json`, `adj_factor` starting at `1.0`, max `|adj_ret - (close/pre_close - 1)| < 1e-4` (observed `2.79e-7` across 10 real stocks / 18,037 rows), `vwap` within `[low, high]`, `bench_weight` summing to `1.0` on every active date and `0.0` before first constituent snapshot. |
| 9 | Test-period lock in `load_ashare_split` | **PASS** | `tests/acceptance/test_w1_data.py::TestSplitLockAcceptance::test_test_period_lock_and_exact_split_boundaries`: `split="test"` with `allow_test=False` (or default) raises `PermissionError` immediately; `split="train"` returns only `[2015-01-01, 2022-12-31]`; `split="val"` returns only `[2023-01-01, 2023-12-31]`; `split="test", allow_test=True` returns only `[2024-01-01, 2025-12-31]`; invalid split raises `ValueError`; missing file raises `FileNotFoundError`. |
| 10 | `compare_close_series` boundary checks (exact `0.001` tolerance, mismatched dates, pass ratio `< 0.99` vs `>= 0.99`) | **PASS** | `tests/acceptance/test_w1_data.py::TestCompareCloseSeriesAcceptance` (2 tests): exact `0.001` passes (`<= 0.001`), `0.001001` fails, mismatched/disjoint dates excluded cleanly (`n_compared=0` when disjoint), `99/100 >= 0.99` vs `98/100 < 0.99` verified against `configs/data.yaml`. |

---

## 2. Commands Executed & Key Outputs

### 2.1 Combined Builder + Anti-Lookahead + Independent Acceptance Suite
```powershell
.venv\Scripts\python -m pytest tests/data tests/lookahead tests/acceptance/test_w1_data.py -v
```
- **Exit Code**: `0`
- **Summary**: `31 passed, 1 skipped in 2.42s`
  - `tests/data/test_ashare_clean.py`: `15 passed`
  - `tests/lookahead/test_perturbation.py`: `7 passed, 1 skipped` (`test_all_registered_factors_zero_lookahead` skipped cleanly until Wave 2 `alphalob.factors.registry` lands)
  - `tests/acceptance/test_w1_data.py`: `9 passed`

### 2.2 Independent Real Training-Data Invariant Probes (`<= 2022-12-31` ONLY)
- Probed 10 real BaoStock stocks (`2015-01-05` to `2022-12-30`, 18,037 rows) through `clean_ashare_daily` + `build_universe`:
  - `max |adj_ret - (close/pre_close - 1)| = 2.79e-7` across all ex-dividend events (`0` rows > 0.2% diff).
  - `bad bench_weight sum days = 0`; `8` zero-active trading days strictly preceding first constituent snapshot (`2015-01-15`), confirming zero backward leakage.
- Probed 20 real BaoStock stocks (`<= 2022-12-31`, 36,786 rows):
  - `all first adj_factor == 1.0: True`
  - `susp & limit overlap: 0`
  - `one_word without limit: 0`
  - `vwap outside [low, high]: 0`

---

## 3. Defects Found

None (`0` P0, `0` P1, `0` P2).

---

## 4. File-Scope & Governance Audit

- **Files created by Verifier-Data-AntiLeak**:
  - `tests/lookahead/test_perturbation.py`
  - `tests/acceptance/test_w1_data.py`
  - `reports/verifications/W1_data.md`
- **Production files modified**: None (`0` changes in `alphalob/`, `configs/`, `scripts/`, `PROGRESS.md`, `AGENTS.md`).
- **Test-period lock compliance**: Zero rows from `2024-01-01` onward were read or inspected in any real-data probe or test.

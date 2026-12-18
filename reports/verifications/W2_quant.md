# Wave 2 Independent Verification Report — Tasks W2-M3a & W2-M4

**VERDICT: PASS**

- **Round 2 Re-Verifier**: Verifier-Factors-Splits-R2 (Independent Fresh-Context Re-Verifier, post-fix commit `053a03a`)
- **Round 1 Verifier**: Verifier-Factors-Splits (Independent Fresh-Context Wave 2 Verifier)
- **Scope**:
  - **W2-M3a** (`alphalob/factors/`): **PASS** (verified R1 & re-verified R2)
  - **W2-M4** (`alphalob/models/`): **PASS** (R1 Defect D1 fixed in `053a03a` and independently re-verified in R2)
- **Environment**: Python 3.11.5 (`.venv\Scripts\python.exe`), PyTorch CUDA (`NVIDIA GeForce RTX 3060 Laptop GPU`), Polars, Numba, LightGBM, Pytest 9.2.0.
- **Independent Acceptance Suite**: `tests/acceptance/test_w2_quant.py`

---

## 1. Round 2 Fix Audit (`git show 053a03a`)

- **Commit Audited**: `053a03a64fe01d122912545498c4ec51e3d5be31` — `fix(wave2): isolate test_dates per fold in run_ablation_study (D1 P1 fix)`
- **Files Changed in `053a03a`**:
  1. `alphalob/models/ensemble.py`:
     - Removed global union filtering of `f.test_dates` across all folds before the fold loop (which previously caused folds `>= 1` to silently lose 100% of validation rows and folds `>= 2` to lose training rows).
     - Enforced strict per-fold test-period isolation inside `for fold in folds:`:
       - Checks chronology `max(va_dates) >= min(raw_te_dates)` even when `allow_test=False`.
       - Restricts per-fold training/validation panel strictly via `fold_panel = panel_df.filter(pl.col("date") <= max(va_dates))` (used for `tr_df`, `va_df`, and `gru.fit_panel`/`gru.predict_panel` on `val`).
       - Raises `ValueError` if `tr_df.height == 0 or va_df.height == 0`, preventing silent degradation on empty split slices.
       - Keeps `te_dates = raw_te_dates if allow_test else []` and `te_df = None` whenever `allow_test=False`.
  2. `tests/models/test_models.py`:
     - Added `test_run_ablation_study_multifold_preserves_all_val_dates_and_rejects_empty_slices`.
     - Zero existing tests removed or weakened.
  3. `PROGRESS.md`:
     - Updated `W2-M4` status from `REJECTED` to `VERIFYING`.
- **Audit Conclusion**: Fix is genuine, minimal, preserves test-period isolation per fold, adds fail-fast empty-slice validation, and introduces zero test weakening or leakage.

---

## 2. Exact Verification Commands & Outputs

### Round 2 — Command 1: Inspect Fix Commit
```powershell
git show 053a03a
```
- **Exit Code**: `0`
- **Summary**: Confirmed clean per-fold `fold_panel = panel_df.filter(pl.col("date") <= max(va_dates))` isolation, fail-fast `ValueError` guard, and additive unit test in `tests/models/test_models.py`.

### Round 2 — Command 2: Full Wave 2 Suite (Pre-R2-Extension Check)
```powershell
.venv\Scripts\python -m pytest tests/factors tests/models tests/lookahead tests/acceptance/test_w2_quant.py -v
```
- **Exit Code**: `0`
- **Summary**: `57 passed in 40.93s` (including previously failing `test_run_ablation_study_multifold_allow_test_false_preserves_all_val_folds`).

### Round 2 — Command 3: Full Wave 2 Suite (With R2 Adversarial Per-Fold Isolation & Consistency Extension)
```powershell
.venv\Scripts\python -m pytest tests/factors tests/models tests/lookahead tests/acceptance/test_w2_quant.py -v
```
- **Exit Code**: `0`
- **Summary**: `58 passed in 27.03s`
  - `tests/factors/test_factors.py`: 15/15 PASSED
  - `tests/models/test_models.py`: 11/11 PASSED
  - `tests/lookahead/test_perturbation.py`: 8/8 PASSED
  - `tests/acceptance/test_w2_quant.py`: 24/24 PASSED (including new R2 test `test_run_ablation_study_multifold_per_fold_test_isolation_and_consistency`)

---

## 3. Acceptance Criteria Checklist

| # | Criterion | Status | Evidence |
|---|-----------|--------|----------|
| 1a | `tests/lookahead/test_perturbation.py` runs & passes ALL registered daily factors (`>= 16`) | **PASS** | 17 daily factors registered in `FACTOR_REGISTRY`; `test_all_registered_factors_zero_lookahead` PASSED; shuffled-input future perturbation & truncation across corporate-action split date (`test_registered_daily_factors_catalog_and_shuffled_perturbation`) PASSED bit-for-bit. |
| 1b | `compute_min5_intraday_features` zero look-ahead (future `> t` & past `< t` mutation) | **PASS** | `test_min5_intraday_features_zero_lookahead_future_and_past` PASSED bit-for-bit for future mutation, truncation, and past+future isolation. |
| 1c | `cross_sectional_normalize` strict per-date isolation (`!= t` mutation leaves day `t` identical) | **PASS** | `test_cross_sectional_normalize_strict_per_date_isolation` PASSED bit-for-bit even with `±1e9` injected on all dates `!= t` and NaN/`inf`/outliers on day `t`. |
| 1d | ALL 42 PyTorch ops in `OP_REGISTRY` bit-for-bit causal on CPU & CUDA | **PASS** | Confirmed `len(OP_REGISTRY) == 42`; `test_all_42_pytorch_ops_bit_for_bit_zero_lookahead[cpu]` and `[cuda]` PASSED bit-for-bit (`torch.equal` on both NaN mask and values) under `±1e5` future perturbation and truncation on RTX 3060 CUDA and CPU. |
| 1e | All microstructure functions (`compute_ofi`, `compute_multilevel_ofi`, `compute_vpin`, `compute_depth_skew`, `compute_micro_price`, `extract_lob_microstructure_features`) strictly causal | **PASS** | `test_all_microstructure_features_zero_lookahead` PASSED bit-for-bit across all 6 functions (mutation + truncation, including all 5 `LOB_EVENT_DTYPE` event types and multi-level sweep). |
| 2a | Independent pure-NumPy hand-calculation (`< 1e-6`) for `ret_5d`, `amihud_20d`, `vwap_close_bias_5d` | **PASS** | `test_daily_factors_pure_numpy_hand_calculation` PASSED within `1e-10` across multi-stock panel including zero-amount suspended day floor check (`max(amount, 1e-6)`). |
| 2b | Independent pure-NumPy hand-calculation (`< 1e-6`) for `op_delta`, `op_ts_mean`, `op_ts_corr`, `op_cs_rank` (CPU & CUDA) | **PASS** | `test_gpu_tensor_ops_pure_numpy_hand_calculation[cpu]` and `[cuda]` PASSED within `1e-10` (with NaNs, ties, and constant-window correlation NaN guard). |
| 2c | Independent pure-NumPy hand-calculation (`< 1e-6`) for `compute_ofi` and `compute_micro_price` | **PASS** | `test_ofi_and_micro_price_pure_numpy_hand_calculation` PASSED within `1e-12` (all 6 OFI price-movement regimes, zero-qty mid-price fallback, and NaN handling). |
| 2d | `compute_forward_excess_label` NOT in `FACTOR_REGISTRY` and exact `adj_vwap[t+1+h]/adj_vwap[t+1]-1` minus active CSI800 equal-weight mean | **PASS** | `test_forward_excess_label_strict_alignment_and_time_varying_csi800` PASSED within `1e-12` with time-varying `in_hs300`/`in_zz500` membership and exact null tail of length `horizon + 1`. |
| 3a | Exhaustive `purged_walk_forward` invariants (`train_end + h + e < val_start`, `val_end + h + e < test_start`, zero label-window `[i, i+h]` intersection) | **PASS** | `test_purged_walk_forward_exhaustive_zero_overlap_and_embargo` PASSED across 7 parameter grids (including `configs/models.yaml` `(756, 126, 126, 5, 5)`, `horizon=0`, `embargo=0`, `test_days=0`, tight boundary, and reversed/duplicated date inputs). |
| 3b | Adversarial `1e9` outliers in `X_val`/`X_test` leave `RidgeAlphaModel` & `GRUAlphaModel` scalers 100% unchanged | **PASS** | `test_adversarial_1e9_outliers_do_not_change_ridge_or_gru_scalers` PASSED bit-for-bit (`np.array_equal`) for Ridge (`mean_`, `scale_`, `var_`, `impute_values_`) and GRU (`mean_`, `std_`, `impute_values_`) on both CPU and CUDA. |
| 3c | Adversarial GRU causality: perturbing panel dates `> t` leaves `GRUAlphaModel.predict_panel` on dates `<= t` unchanged | **PASS** | `test_adversarial_gru_predict_panel_strict_causality[False]` and `[True]` PASSED (bit-for-bit exact under `±1e9` perturbation on CPU & CUDA; bit-for-bit identical causal input sequences and `< 1e-6` float32 prediction agreement under truncation). |
| 3d | Test-period lock (`fixed_date_split(..., include_test=True, allow_test=False)` & `run_ablation_study(..., allow_test=False, eval_test=True)` raise `PermissionError`) | **PASS** | `test_period_lock_permission_errors_and_ablation_4_configs` PASSED. |
| 3e | `run_ablation_study` runs all 4 configs (`base_ridge`, `base_rl_lgbm`, `base_rl_gru`, `ensemble_all`), strictly validates `PREDICTION_SCHEMA`, preserves all rolling validation folds with `allow_test=False`, isolates test dates per fold, and rejects empty slices | **PASS** | Verified in R2: `test_run_ablation_study_multifold_allow_test_false_preserves_all_val_folds` PASSED (all 45 val dates across 3 rolling folds preserved for all 4 models); `test_run_ablation_study_multifold_per_fold_test_isolation_and_consistency` PASSED (bit-for-bit invariance under `±1e9` feature + `1e6` label corruption of final holdout AND post-fold-0 dates including `folds[0].test_dates`; bit-for-bit `"val"` parity between `allow_test=False` and `allow_test=True`; `ValueError` raised on missing fold slice). |

---

## 4. Defect Resolution History

### Defect D1 (P1 — Resolved in `053a03a`, Verified in Round 2)
- **Original Defect (Round 1)**: `alphalob/models/ensemble.py::run_ablation_study` filtered out the global union of `f.test_dates` across all folds when `allow_test=False`, silently dropping 100% of validation rows for rolling folds `>= 1` and truncating training sets for folds `>= 2`.
- **Resolution (`053a03a`)**: Replaced global filtering with per-fold `fold_panel = panel_df.filter(pl.col("date") <= max(va_dates))` isolation, chronology checks against `raw_te_dates`, and fail-fast `ValueError` on empty split slices.
- **Round 2 Verification Evidence**:
  - `test_run_ablation_study_multifold_allow_test_false_preserves_all_val_folds`: **PASSED** (45/45 val dates across 3 folds for all 4 models).
  - `test_run_ablation_study_multifold_per_fold_test_isolation_and_consistency`: **PASSED** (bit-for-bit proof of final-holdout isolation, per-fold test isolation, `allow_test=False`/`True` `"val"` parity, and fail-fast empty-slice `ValueError`).
  - `test_run_ablation_study_multifold_preserves_all_val_dates_and_rejects_empty_slices`: **PASSED**.
- **Open Defects**: **0 P0, 0 P1**.

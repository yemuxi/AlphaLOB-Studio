# Wave 2 Independent Verification Report — Tasks W2-M3a & W2-M4

**VERDICT: FAIL**

- **Verifier**: Verifier-Factors-Splits (Independent Fresh-Context Wave 2 Verifier)
- **Scope**:
  - **W2-M3a** (`alphalob/factors/`): **PASS**
  - **W2-M4** (`alphalob/models/`): **FAIL** (1 reproducible P1 defect in `alphalob/models/ensemble.py::run_ablation_study`)
- **Environment**: Python 3.11.5 (`.venv\Scripts\python.exe`), PyTorch CUDA (`NVIDIA GeForce RTX 3060 Laptop GPU`), Polars, Numba, LightGBM, Pytest 9.2.0.
- **Independent Acceptance Suite**: `tests/acceptance/test_w2_quant.py`

---

## 1. Exact Verification Commands & Outputs

### Command 1 — Builder + Lookahead Baseline Suite
```powershell
.venv\Scripts\python -m pytest tests/factors tests/models tests/lookahead -v
```
- **Exit Code**: `0`
- **Summary**: `33 passed in 40.91s` (including `tests/lookahead/test_perturbation.py::test_all_registered_factors_zero_lookahead` across all 17 registered daily factors).

### Command 2 — Full Wave 2 Verification Suite (Builder + Lookahead + Independent Adversarial Acceptance)
```powershell
.venv\Scripts\python -m pytest tests/factors tests/models tests/lookahead tests/acceptance/test_w2_quant.py -v
```
- **Exit Code**: `1`
- **Summary**: `1 failed, 55 passed in 36.34s`
- **Passing**:
  - `tests/factors/test_factors.py`: 15/15 PASSED
  - `tests/models/test_models.py`: 10/10 PASSED
  - `tests/lookahead/test_perturbation.py`: 8/8 PASSED
  - `tests/acceptance/test_w2_quant.py`: 22/23 PASSED
- **Failing**:
  - `tests/acceptance/test_w2_quant.py::TestWave2SplitsAndModelsAntiLeakage::test_run_ablation_study_multifold_allow_test_false_preserves_all_val_folds` — FAILED (`AssertionError: Model 'base_ridge' silently lost validation dates across multi-fold walk-forward with allow_test=False: expected 45 dates, got 15 dates.`)

---

## 2. Acceptance Criteria Checklist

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
| 3e | `run_ablation_study` runs all 4 configs (`base_ridge`, `base_rl_lgbm`, `base_rl_gru`, `ensemble_all`) & strictly validates `PREDICTION_SCHEMA` across single-fold AND multi-fold walk-forward | **FAIL** | Single-fold passes (`test_period_lock_permission_errors_and_ablation_4_configs`), **but multi-fold rolling walk-forward with `allow_test=False` silently drops ALL validation predictions for folds `>= 1` and truncates training sets for folds `>= 2`** (see Defect D1). |

---

## 3. Reproducible Defects (Blocking)

### Defect D1 (P1 — Silent Multi-Fold Validation Data Loss & Training Truncation in `run_ablation_study`)
- **File & Location**: `alphalob/models/ensemble.py`, function `run_ablation_study`, lines 493–503.
- **Defective Code**:
  ```python
  # Hard test-period lock: physically remove all test dates from working_panel if allow_test=False
  if not allow_test:
      locked_test_dates: set[dt.date] = set()
      for f in folds:
          locked_test_dates.update(_normalize_date(d) for d in f.test_dates)
      if locked_test_dates:
          working_panel = panel_df.filter(~pl.col("date").is_in(list(locked_test_dates)))
      else:
          working_panel = panel_df
  ```
- **Reproduction Command**:
  ```powershell
  .venv\Scripts\python -m pytest tests/acceptance/test_w2_quant.py::TestWave2SplitsAndModelsAntiLeakage::test_run_ablation_study_multifold_allow_test_false_preserves_all_val_folds -v
  ```
- **Expected Behavior**:
  When `run_ablation_study` runs over multiple rolling walk-forward folds from `purged_walk_forward` (e.g., 3 folds with 15 purged validation dates each = 45 total unique validation dates) with `allow_test=False`:
  1. `split == "test"` is never computed or emitted.
  2. Within each fold `k`, `fold.test_dates` are never read or exposed to that fold's models.
  3. All 45 validation dates across all 3 folds are evaluated and present in `predictions_df` for all 4 ablation models (`base_ridge`, `base_rl_lgbm`, `base_rl_gru`, `ensemble_all`).
- **Actual Behavior**:
  Because `purged_walk_forward` rolls forward with `step_days = test_days` (including `configs/models.yaml`: `train_days=756, val_days=126, test_days=126`), Fold `k`'s `test_dates` overlap Fold `k + 1`'s `val_dates` and Fold `k + 2`'s `train_dates`.
  Taking the global union of `f.test_dates` across all folds and filtering them out of `working_panel` before the fold loop **silently strips 100% of `va_df` rows for every fold `>= 1` (30 of 45 validation dates lost, only 15 returned)** and removes dates from `tr_df` for folds `>= 2`. No exception is raised: validation alpha selection (Ridge) and validation early stopping (LightGBM & GRU) silently degrade to empty validation sets on all folds `>= 1`, and `predictions_df` silently omits all validation rows from folds `>= 1`.
- **Recommended Fix**:
  Enforce test-period isolation **per fold** inside `for fold in folds:` instead of globally across all folds:
  - When `allow_test=False`, restrict each fold's panel to `fold_panel = panel_df.filter(pl.col("date") <= max(va_dates))` (which strictly excludes `fold.test_dates` for that fold since `max(va_dates) < min(fold.test_dates)` and keeps `te_dates = []`), and also add a guard `if tr_df.height == 0 or va_df.height == 0: raise ValueError(...)` so empty split slices can never fail silently.
  - Note: If the caller passes folds from a rolling walk-forward where only a *final locked holdout* is excluded, per-fold `date <= max(va_dates)` still guarantees zero access to any fold's `test_dates` and zero `"test"` rows in `predictions_df`, while preserving all rolling validation folds.

"""Unit tests for alphalob.models (splits, ridge, gbm, gru, ensemble)."""

from __future__ import annotations

import datetime as dt
import tracemalloc

import numpy as np
import polars as pl
import pytest
import torch

from alphalob.models.ensemble import (
    ABLATION_MODEL_ORDER,
    ICWeightedEnsemble,
    compute_daily_rankic,
    run_ablation_study,
)
from alphalob.models.gbm import LightGBMAlphaModel
from alphalob.models.gru import GRUAlphaModel
from alphalob.models.ridge import RidgeAlphaModel
from alphalob.models.splits import (
    WalkForwardFold,
    fixed_date_split,
    purged_walk_forward,
    verify_fold_zero_overlap,
)
from alphalob.schema import PREDICTION_SCHEMA, validate_polars_schema


def _make_trading_dates(n_days: int, start: dt.date = dt.date(2020, 1, 2)) -> list[dt.date]:
    dates: list[dt.date] = []
    cur = start
    while len(dates) < n_days:
        if cur.weekday() < 5:
            dates.append(cur)
        cur += dt.timedelta(days=1)
    return dates


def _make_synthetic_panel(
    n_days: int = 120,
    n_stocks: int = 24,
    seed: int = 42,
) -> tuple[pl.DataFrame, list[str], list[str], list[dt.date]]:
    """Create a deterministic synthetic panel with planted base + RL + sequential alpha."""
    rng = np.random.default_rng(seed)
    dates = _make_trading_dates(n_days)
    codes = [f"sh.60{i:04d}" for i in range(n_stocks)]

    base_cols = ["f_base_1", "f_base_2", "f_base_3"]
    rl_cols = ["f_rl_1", "f_rl_2"]

    rows: list[dict] = []
    for code in codes:
        # AR(1) features per stock so GRU has genuine temporal structure
        f1 = rng.normal(0.0, 1.0, size=n_days)
        f2 = rng.normal(0.0, 1.0, size=n_days)
        f3 = rng.normal(0.0, 1.0, size=n_days)
        r1 = rng.normal(0.0, 1.0, size=n_days)
        r2 = rng.normal(0.0, 1.0, size=n_days)

        for t in range(1, n_days):
            f1[t] = 0.4 * f1[t - 1] + 0.9 * f1[t]
            r1[t] = 0.5 * r1[t - 1] + 0.85 * r1[t]

        for t in range(n_days):
            lag_f1 = f1[t - 1] if t > 0 else 0.0
            signal = (
                0.015 * f1[t]
                - 0.010 * f2[t]
                + 0.008 * lag_f1
                + 0.018 * np.tanh(r1[t])
                + 0.010 * (r1[t] * r2[t])
            )
            label = float(signal + rng.normal(0.0, 0.015))
            rows.append(
                {
                    "date": dates[t],
                    "code": code,
                    "f_base_1": float(f1[t]),
                    "f_base_2": float(f2[t]),
                    "f_base_3": float(f3[t]),
                    "f_rl_1": float(r1[t]),
                    "f_rl_2": float(r2[t]),
                    "label": label,
                }
            )

    df = pl.DataFrame(rows).with_columns(pl.col("date").cast(pl.Date))
    return df, base_cols, rl_cols, dates


# ---------------------------------------------------------------------------
# 1. Splits: Purged Walk-Forward & Fixed-Date Lock
# ---------------------------------------------------------------------------


def test_purged_walk_forward_zero_overlap_and_embargo() -> None:
    all_dates = _make_trading_dates(300)
    date_to_idx = {d: i for i, d in enumerate(all_dates)}
    horizon, embargo = 5, 5

    folds = purged_walk_forward(
        all_dates,
        train_days=100,
        val_days=40,
        test_days=40,
        horizon=horizon,
        embargo=embargo,
        step_days=40,
    )
    assert len(folds) == 4

    for fold in folds:
        verify_fold_zero_overlap(fold, all_dates, horizon=horizon, embargo=embargo)
        assert fold.n_purged_train_val == horizon + embargo
        assert fold.n_purged_val_test == horizon + embargo

        max_tr = date_to_idx[fold.train_dates[-1]]
        min_va = date_to_idx[fold.val_dates[0]]
        max_va = date_to_idx[fold.val_dates[-1]]
        min_te = date_to_idx[fold.test_dates[0]]

        # Exact strict inequality: i + horizon + embargo < next_start_idx
        assert max_tr + horizon + embargo < min_va
        assert max_va + horizon + embargo < min_te
        # No label intersection: [i, i + horizon] does not touch next split
        assert max_tr + horizon < min_va
        assert max_va + horizon < min_te


def test_verify_fold_rejects_overlap_and_short_embargo() -> None:
    all_dates = _make_trading_dates(60)

    # Violates embargo (gap is only 8, needs > 10 for horizon=5, embargo=5)
    bad_embargo = WalkForwardFold(
        fold_id=0,
        train_dates=all_dates[0:20],
        val_dates=all_dates[28:40],
        test_dates=all_dates[51:60],
        n_purged_train_val=8,
        n_purged_val_test=11,
    )
    with pytest.raises(AssertionError, match="Embargo violated"):
        verify_fold_zero_overlap(bad_embargo, all_dates, horizon=5, embargo=5)

    # Violates label overlap (max_tr=19, label ends at 24 >= min_va=22)
    bad_overlap = WalkForwardFold(
        fold_id=0,
        train_dates=all_dates[0:20],
        val_dates=all_dates[22:35],
        test_dates=[],
        n_purged_train_val=2,
        n_purged_val_test=0,
    )
    with pytest.raises(AssertionError, match="Label overlap"):
        verify_fold_zero_overlap(bad_overlap, all_dates, horizon=5, embargo=5)


def test_fixed_date_split_test_period_lock() -> None:
    all_dates = _make_trading_dates(200, start=dt.date(2022, 1, 3))
    train_end = all_dates[99]
    val_start = all_dates[100]
    val_end = all_dates[149]
    test_start = all_dates[150]
    test_end = all_dates[199]

    # Default allow_test=False must lock test_dates=[] AND still purge val before test_start
    locked = fixed_date_split(
        all_dates,
        train_end=train_end,
        val_start=val_start,
        val_end=val_end,
        test_start=test_start,
        test_end=test_end,
        horizon=5,
        embargo=5,
        allow_test=False,
    )
    assert locked.test_dates == []
    assert locked.n_purged_train_val == 10
    assert locked.n_purged_val_test == 10
    verify_fold_zero_overlap(locked, all_dates, horizon=5, embargo=5)

    # Requesting include_test=True without allow_test=True MUST raise PermissionError
    with pytest.raises(PermissionError):
        fixed_date_split(
            all_dates,
            train_end=train_end,
            val_start=val_start,
            val_end=val_end,
            test_start=test_start,
            test_end=test_end,
            horizon=5,
            embargo=5,
            allow_test=False,
            include_test=True,
        )

    # Explicitly unlocking with allow_test=True populates test_dates with identical purged val
    unlocked = fixed_date_split(
        all_dates,
        train_end=train_end,
        val_start=val_start,
        val_end=val_end,
        test_start=test_start,
        test_end=test_end,
        horizon=5,
        embargo=5,
        allow_test=True,
        include_test=True,
    )
    assert len(unlocked.test_dates) == 50
    assert unlocked.val_dates == locked.val_dates
    verify_fold_zero_overlap(unlocked, all_dates, horizon=5, embargo=5)


# ---------------------------------------------------------------------------
# 2. Ridge: Train-Only Scaler & Determinism
# ---------------------------------------------------------------------------


def test_ridge_scaler_fits_strictly_on_train_only() -> None:
    panel, base_cols, _, dates = _make_synthetic_panel(n_days=60, n_stocks=20, seed=7)
    tr_df = panel.filter(pl.col("date").is_in(dates[:35]))
    va_df = panel.filter(pl.col("date").is_in(dates[45:60]))

    X_tr = tr_df.select(base_cols).to_numpy().copy()
    y_tr = tr_df["label"].to_numpy()
    X_va = va_df.select(base_cols).to_numpy().copy()
    y_va = va_df["label"].to_numpy()
    va_dates = va_df["date"].to_list()

    # Inject a NaN into X_tr and an extreme shift into X_va
    X_tr[0, 0] = np.nan
    X_va_shifted = X_va + 1e5

    m1 = RidgeAlphaModel(alphas=(0.1, 1.0, 10.0), seed=42).fit(X_tr, y_tr, X_va, y_va, va_dates)
    m2 = RidgeAlphaModel(alphas=(0.1, 1.0, 10.0), seed=42).fit(
        X_tr, y_tr, X_va_shifted, y_va, va_dates
    )

    assert m1.scaler_ is not None and m2.scaler_ is not None
    assert m1.scaler_.n_samples_seen_ == len(X_tr)
    assert np.allclose(m1.scaler_.mean_, m2.scaler_.mean_, atol=0.0, rtol=0.0)
    assert np.allclose(m1.scaler_.scale_, m2.scaler_.scale_, atol=0.0, rtol=0.0)
    assert np.allclose(m1.impute_values_, m2.impute_values_, atol=0.0, rtol=0.0)

    # Determinism check
    m1_repeat = RidgeAlphaModel(alphas=(0.1, 1.0, 10.0), seed=42).fit(
        X_tr, y_tr, X_va, y_va, va_dates
    )
    assert np.allclose(m1.predict(X_va), m1_repeat.predict(X_va), atol=1e-12)
    assert m1.best_val_ic_ > 0.1


# ---------------------------------------------------------------------------
# 3. LightGBM: Deterministic Grid Search & Validation RankIC
# ---------------------------------------------------------------------------


def test_lightgbm_deterministic_fit_predict() -> None:
    panel, base_cols, rl_cols, dates = _make_synthetic_panel(n_days=70, n_stocks=24, seed=11)
    all_cols = base_cols + rl_cols
    tr_df = panel.filter(pl.col("date").is_in(dates[:40]))
    va_df = panel.filter(pl.col("date").is_in(dates[50:70]))

    X_tr = tr_df.select(all_cols).to_numpy()
    y_tr = tr_df["label"].to_numpy()
    X_va = va_df.select(all_cols).to_numpy()
    y_va = va_df["label"].to_numpy()
    va_dates = va_df["date"].to_list()

    m1 = LightGBMAlphaModel(
        num_leaves_grid=(7, 15),
        learning_rate_grid=(0.03, 0.05),
        n_estimators=80,
        early_stopping_rounds=15,
        min_child_samples=10,
        seed=42,
    ).fit(X_tr, y_tr, X_va, y_va, va_dates)

    m2 = LightGBMAlphaModel(
        num_leaves_grid=(7, 15),
        learning_rate_grid=(0.03, 0.05),
        n_estimators=80,
        early_stopping_rounds=15,
        min_child_samples=10,
        seed=42,
    ).fit(X_tr, y_tr, X_va, y_va, va_dates)

    p1 = m1.predict(X_va)
    p2 = m2.predict(X_va)
    assert p1.shape == (len(X_va),)
    assert np.all(np.isfinite(p1))
    assert np.allclose(p1, p2, atol=1e-12)
    assert len(m1.grid_results_) == 4
    assert m1.best_val_ic_ > 0.1


# ---------------------------------------------------------------------------
# 4. GRU: Train-Only Normalization, CUDA Smoke Test, Determinism & Causality
# ---------------------------------------------------------------------------


def test_gru_cuda_smoke_determinism_and_train_only_norm() -> None:
    panel, base_cols, rl_cols, dates = _make_synthetic_panel(n_days=75, n_stocks=20, seed=19)
    all_cols = base_cols + rl_cols
    tr_dates = dates[:45]
    va_dates = dates[55:75]

    gru1 = GRUAlphaModel(
        seq_len=10,
        hidden_dim=24,
        num_layers=1,
        dropout=0.1,
        lr=2e-3,
        batch_size=128,
        max_epochs=6,
        early_stopping_patience=3,
        use_cuda=True,
        seed=42,
    ).fit_panel(panel, all_cols, "label", tr_dates, va_dates)

    if torch.cuda.is_available():
        assert gru1.device_.type == "cuda"
    else:
        assert gru1.device_.type == "cpu"

    # Train-only normalization check: verify stats match training slice ONLY
    tr_slice = panel.filter(pl.col("date").is_in(tr_dates)).select(all_cols).to_numpy()
    assert gru1.n_train_norm_rows_ == len(tr_slice)
    assert np.allclose(gru1.mean_, tr_slice.mean(axis=0), atol=1e-10)
    assert np.allclose(gru1.std_, tr_slice.std(axis=0), atol=1e-10)

    # Determinism check
    gru2 = GRUAlphaModel(
        seq_len=10,
        hidden_dim=24,
        num_layers=1,
        dropout=0.1,
        lr=2e-3,
        batch_size=128,
        max_epochs=6,
        early_stopping_patience=3,
        use_cuda=True,
        seed=42,
    ).fit_panel(panel, all_cols, "label", tr_dates, va_dates)

    pred1 = gru1.predict_panel(panel, all_cols, va_dates)
    pred2 = gru2.predict_panel(panel, all_cols, va_dates)
    assert pred1.columns == ["date", "code", "pred"]
    assert pred1.height == len(va_dates) * 20
    assert np.allclose(pred1["pred"].to_numpy(), pred2["pred"].to_numpy(), atol=1e-6)


def test_gru_sequence_causality_perturbation() -> None:
    """Perturbing features strictly after cutoff date t_cut MUST NOT alter predictions <= t_cut."""
    panel, base_cols, rl_cols, dates = _make_synthetic_panel(n_days=80, n_stocks=16, seed=23)
    all_cols = base_cols + rl_cols
    tr_dates = dates[:40]
    va_dates = dates[50:65]
    eval_dates = dates[50:80]
    t_cut = dates[64]

    gru = GRUAlphaModel(
        seq_len=10,
        hidden_dim=16,
        max_epochs=4,
        early_stopping_patience=2,
        use_cuda=False,
        seed=42,
    ).fit_panel(panel, all_cols, "label", tr_dates, va_dates)

    # Predict on clean panel across eval_dates (including dates after t_cut)
    clean_preds = gru.predict_panel(panel, all_cols, eval_dates)

    # Wildly perturb all features strictly AFTER t_cut
    perturbed_panel = panel.with_columns(
        [
            pl.when(pl.col("date") > t_cut)
            .then(pl.col(c) * 100.0 + 500.0)
            .otherwise(pl.col(c))
            .alias(c)
            for c in all_cols
        ]
    )
    pert_preds = gru.predict_panel(perturbed_panel, all_cols, eval_dates)

    clean_before = clean_preds.filter(pl.col("date") <= t_cut).sort(["date", "code"])
    pert_before = pert_preds.filter(pl.col("date") <= t_cut).sort(["date", "code"])
    assert clean_before.height > 0
    assert np.array_equal(clean_before["pred"].to_numpy(), pert_before["pred"].to_numpy())

    # Sanity check: dates strictly AFTER t_cut SHOULD change under the perturbation
    clean_after = clean_preds.filter(pl.col("date") > t_cut).sort(["date", "code"])
    pert_after = pert_preds.filter(pl.col("date") > t_cut).sort(["date", "code"])
    assert not np.allclose(clean_after["pred"].to_numpy(), pert_after["pred"].to_numpy())


def test_gru_lazy_batch_windows_exact_match_and_flat_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Batch-sliced 2D flat_x windows must match brute-force causal 3D windows bit-for-bit
    AND keep RAM flat without ever materializing a full 3D `(N, seq_len, F)` array."""
    rng = np.random.default_rng(12345)
    dates = _make_trading_dates(30)
    feat_cols = ["f1", "f2", "f3", "f4"]

    # Deliberately jagged panel:
    # - stock A: full 30 days
    # - stock B: starts late (only 4 rows < seq_len=7 -> heavy zero padding & stock-boundary test)
    # - stock C: has a 6-day suspension gap in the middle + NaN feature + NaN label
    # - stock D: only has early dates before target_dates (inactive stock in mid-panel targets)
    stock_day_indices: dict[str, list[int]] = {
        "sh.600001": list(range(30)),
        "sh.600002": [2, 5, 14, 20],
        "sh.600003": [0, 1, 2, 3, 4, 11, 12, 13, 14, 15, 22, 23, 24, 25],
        "sh.600004": [0, 1, 2, 3],
    }
    rows: list[dict] = []
    for code, day_idxs in stock_day_indices.items():
        for d_i in day_idxs:
            vals = rng.normal(0.0, 2.0, size=len(feat_cols))
            lbl = float(rng.normal(0.0, 0.05))
            if code == "sh.600003" and d_i == 12:
                vals[1] = float("nan")
            if code == "sh.600003" and d_i == 14:
                lbl = float("nan")
            rows.append(
                {
                    "date": dates[d_i],
                    "code": code,
                    "f1": float(vals[0]),
                    "f2": float(vals[1]),
                    "f3": float(vals[2]),
                    "f4": float(vals[3]),
                    "label": lbl,
                }
            )
    # Shuffle rows to also verify deterministic (code, date) ordering
    perm = rng.permutation(len(rows))
    jagged_panel = pl.DataFrame([rows[int(i)] for i in perm]).with_columns(
        pl.col("date").cast(pl.Date)
    )
    tr_dates = dates[:15]

    def _brute_force_causal_windows(
        gru_model: GRUAlphaModel,
        panel_df: pl.DataFrame,
        target_dates: set[dt.date],
        require_label: bool,
    ) -> tuple[np.ndarray, np.ndarray, list[dt.date], list[str]]:
        assert gru_model.impute_values_ is not None
        assert gru_model.mean_ is not None
        assert gru_model.std_ is not None
        L = gru_model.seq_len
        F = len(feat_cols)
        sub = panel_df.filter(pl.col("date") <= max(target_dates)).sort(["code", "date"])
        exp_wins: list[np.ndarray] = []
        exp_y: list[float] = []
        exp_dates: list[dt.date] = []
        exp_codes: list[str] = []
        for code in sorted(sub["code"].unique().to_list()):
            sdf = sub.filter(pl.col("code") == code).sort("date")
            s_dates = sdf["date"].to_list()
            s_y = sdf["label"].to_numpy().astype(np.float64)
            s_x = sdf.select(feat_cols).to_numpy().astype(np.float64, copy=True)
            s_x[~np.isfinite(s_x)] = np.nan
            s_x = np.where(np.isnan(s_x), gru_model.impute_values_[None, :], s_x)
            s_x = ((s_x - gru_model.mean_[None, :]) / gru_model.std_[None, :]).astype(np.float32)

            for k, d in enumerate(s_dates):
                if d not in target_dates:
                    continue
                if require_label and not np.isfinite(s_y[k]):
                    continue
                win = np.zeros((L, F), dtype=np.float32)
                start_k = max(0, k - L + 1)
                hist = s_x[start_k : k + 1]
                win[L - len(hist) :] = hist
                exp_wins.append(win)
                exp_y.append(float(s_y[k]))
                exp_dates.append(d)
                exp_codes.append(code)
        return (
            np.stack(exp_wins, axis=0),
            np.asarray(exp_y, dtype=np.float32),
            exp_dates,
            exp_codes,
        )

    for seq_len in (1, 7):
        for target_slice, req_lbl in (
            (set(dates[:15]), True),    # starts at day 0 -> exercises leading zero-padding
            (set(dates[10:26]), True),  # mid-panel -> exercises per-stock lookback trimming + NaN label skip
            (set(dates[12:26]), False), # inference mode -> keeps NaN label rows
        ):
            gru = GRUAlphaModel(seq_len=seq_len, batch_size=5, use_cuda=False, seed=42)
            gru._fit_normalizer(jagged_panel, feat_cols, set(tr_dates))

            flat_x, end_idx, y_arr, out_dates, out_codes = gru._build_causal_sequence_index(
                jagged_panel,
                feature_cols=feat_cols,
                target_dates=target_slice,
                label_col="label",
                require_label=req_lbl,
            )
            assert flat_x.ndim == 2 and flat_x.dtype == np.float32
            assert end_idx.ndim == 1 and end_idx.dtype == np.int64

            exp_x, exp_y, exp_dates, exp_codes = _brute_force_causal_windows(
                gru, jagged_panel, target_slice, require_label=req_lbl
            )
            assert out_dates == exp_dates
            assert out_codes == exp_codes
            assert y_arr is not None
            np.testing.assert_allclose(y_arr, exp_y, rtol=0.0, atol=0.0, equal_nan=True)

            # Gather in mini-batches and check bit-for-bit equality with brute-force 3D windows
            offsets = np.arange(-seq_len + 1, 1, dtype=np.int64)
            gathered_batches: list[np.ndarray] = []
            for start_i in range(0, len(end_idx), gru.batch_size):
                batch_end = end_idx[start_i : start_i + gru.batch_size]
                batch_win = flat_x[batch_end[:, None] + offsets[None, :]]
                assert batch_win.shape == (len(batch_end), seq_len, len(feat_cols))
                assert batch_win.dtype == np.float32
                gathered_batches.append(batch_win)
            got_x = np.concatenate(gathered_batches, axis=0)
            assert np.array_equal(got_x, exp_x)

    # --- Memory-flatness & no-full-3D-materialization verification ---
    n_stocks_mem = 200
    n_days_mem = 200
    n_feat_mem = 24
    seq_len_mem = 20
    mem_dates = _make_trading_dates(n_days_mem)
    mem_feat_cols = [f"fm_{j}" for j in range(n_feat_mem)]
    total_rows = n_stocks_mem * n_days_mem

    data_dict: dict[str, object] = {
        "date": mem_dates * n_stocks_mem,
        "code": np.repeat([f"sh.60{i:04d}" for i in range(n_stocks_mem)], n_days_mem),
        "label": rng.normal(0.0, 0.02, size=total_rows).astype(np.float64),
    }
    for j, col in enumerate(mem_feat_cols):
        data_dict[col] = rng.normal(0.0, 1.0, size=total_rows).astype(np.float64)
    mem_panel = pl.DataFrame(data_dict).with_columns(pl.col("date").cast(pl.Date))

    # Forbid calling full-3D materialization during fit_panel and predict_panel
    def _forbid_full_3d(*args: object, **kwargs: object) -> None:
        raise AssertionError("fit_panel / predict_panel must never materialize full 3D windows!")

    monkeypatch.setattr(GRUAlphaModel, "_build_causal_sequences", _forbid_full_3d)

    gru_mem = GRUAlphaModel(
        seq_len=seq_len_mem,
        hidden_dim=8,
        batch_size=256,
        max_epochs=1,
        early_stopping_patience=1,
        use_cuda=False,
        seed=42,
    )
    gru_mem.fit_panel(
        mem_panel,
        mem_feat_cols,
        "label",
        train_dates=mem_dates[:150],
        val_dates=mem_dates[160:180],
    )

    # Measure 2D flat_x size & peak Python/NumPy memory across ALL 40,000 samples:
    # Full 3D window array would be 40,000 * 20 * 24 * 4 = 76.8 MB.
    full_3d_bytes = total_rows * seq_len_mem * n_feat_mem * 4
    tracemalloc.start()
    try:
        flat_x_all, end_idx_all, _, _, _ = gru_mem._build_causal_sequence_index(
            mem_panel,
            feature_cols=mem_feat_cols,
            target_dates=set(mem_dates),
            label_col=None,
            require_label=False,
        )
        preds_all = gru_mem._predict_from_index(flat_x_all, end_idx_all)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert len(end_idx_all) == total_rows
    assert len(preds_all) == total_rows
    assert np.all(np.isfinite(preds_all))
    # Compact 2D flat_x must be >10x smaller than a materialized 3D array
    assert flat_x_all.nbytes < full_3d_bytes / 10.0
    # Peak traced allocation during index build + batched inference stays well below full 3D size
    assert peak_bytes < full_3d_bytes * 0.5

    # Also verify predict_panel end-to-end under the forbidden-3D guard
    pred_df = gru_mem.predict_panel(mem_panel, mem_feat_cols, mem_dates[180:])
    assert pred_df.height == n_stocks_mem * 20


# ---------------------------------------------------------------------------
# 5. Daily RankIC & ICWeightedEnsemble
# ---------------------------------------------------------------------------


def test_compute_daily_rankic_handles_edge_cases() -> None:
    d1, d2, d3, d4 = _make_trading_dates(4)
    df = pl.DataFrame(
        {
            "date": [d1, d1, d1, d1, d2, d2, d2, d3, d4, d4, d4],
            "pred": [1.0, 2.0, 3.0, 4.0, 5.0, 5.0, 5.0, 1.0, 4.0, 2.0, 1.0],
            "label": [10.0, 20.0, 30.0, 40.0, 1.0, 2.0, 3.0, 2.0, 1.0, 2.0, 3.0],
        }
    ).with_columns(pl.col("date").cast(pl.Date))

    res = compute_daily_rankic(df)
    assert res.columns == ["date", "rankic", "n_obs"]
    rows = {r["date"]: (r["rankic"], r["n_obs"]) for r in res.iter_rows(named=True)}
    assert rows[d1][0] == pytest.approx(1.0)
    assert rows[d1][1] == 4
    # Constant predictions on d2 -> null RankIC cleanly
    assert rows[d2][0] is None
    # Single observation on d3 -> null RankIC cleanly
    assert rows[d3][0] is None
    assert rows[d3][1] == 1
    # Monotonically inverse on d4 -> -1.0
    assert rows[d4][0] == pytest.approx(-1.0)


def test_ic_weighted_ensemble_weights_and_fallback() -> None:
    dates = _make_trading_dates(5)
    codes = [f"s{i}" for i in range(10)]
    rows_good, rows_weak, rows_neg = [], [], []
    for d in dates:
        for i, c in enumerate(codes):
            y = float(i)
            rows_good.append({"date": d, "code": c, "pred": y * 10.0 + 3.0, "label": y})
            rows_weak.append(
                {"date": d, "code": c, "pred": float(i if i % 2 == 0 else 9 - i), "label": y}
            )
            rows_neg.append({"date": d, "code": c, "pred": -y, "label": y})

    df_good = pl.DataFrame(rows_good).with_columns(pl.col("date").cast(pl.Date))
    df_weak = pl.DataFrame(rows_weak).with_columns(pl.col("date").cast(pl.Date))
    df_neg = pl.DataFrame(rows_neg).with_columns(pl.col("date").cast(pl.Date))

    ens = ICWeightedEnsemble(model_names=("good", "weak", "neg")).fit(
        {"good": df_good, "weak": df_weak, "neg": df_neg}
    )
    assert ens.weights_["neg"] == pytest.approx(0.0)
    assert ens.weights_["good"] > ens.weights_["weak"] >= 0.0
    assert sum(ens.weights_.values()) == pytest.approx(1.0)
    assert all(w >= 0.0 for w in ens.weights_.values())

    combined = ens.predict({"good": df_good, "weak": df_weak, "neg": df_neg})
    assert combined.columns == ["date", "code", "pred"]
    assert combined.height == len(dates) * len(codes)

    # All <= 0 ICs -> exact equal-weight fallback
    ens_fallback = ICWeightedEnsemble(model_names=("m1", "m2", "m3")).fit(
        {"m1": df_neg, "m2": df_neg, "m3": df_neg}
    )
    for w in ens_fallback.weights_.values():
        assert w == pytest.approx(1.0 / 3.0)


# ---------------------------------------------------------------------------
# 6. Ablation Study: Schema Conformance & Test-Period Lock
# ---------------------------------------------------------------------------


def test_run_ablation_study_schema_and_test_lock() -> None:
    panel, base_cols, rl_cols, dates = _make_synthetic_panel(n_days=90, n_stocks=20, seed=31)
    folds = purged_walk_forward(
        dates,
        train_days=45,
        val_days=22,
        test_days=20,
        horizon=3,
        embargo=2,
    )
    assert len(folds) >= 1
    fold = folds[0]

    fast_cfg = {
        "seed": 42,
        "walk_forward": {"horizon_days": 3, "embargo_days": 2},
        "ridge": {"alphas": [0.1, 1.0, 10.0]},
        "lightgbm": {
            "num_leaves_grid": [7, 15],
            "learning_rate_grid": [0.05],
            "n_estimators": 50,
            "early_stopping_rounds": 10,
            "min_child_samples": 10,
            "n_jobs": 1,
        },
        "gru": {
            "seq_len": 8,
            "hidden_dim": 16,
            "num_layers": 1,
            "dropout": 0.1,
            "lr": 2e-3,
            "batch_size": 128,
            "max_epochs": 4,
            "early_stopping_patience": 2,
            "use_cuda": True,
        },
    }

    # Guard 1: eval_test=True with allow_test=False must raise PermissionError
    with pytest.raises(PermissionError):
        run_ablation_study(
            panel,
            base_feature_cols=base_cols,
            rl_feature_cols=rl_cols,
            splits=fold,
            cfg=fast_cfg,
            allow_test=False,
            eval_test=True,
        )

    # Guard 2: allow_test=False produces ONLY split == "val" even though fold has test_dates
    preds_val, ablation_val = run_ablation_study(
        panel,
        base_feature_cols=base_cols,
        rl_feature_cols=rl_cols,
        splits=fold,
        cfg=fast_cfg,
        allow_test=False,
    )
    validate_polars_schema(preds_val, PREDICTION_SCHEMA)
    assert set(preds_val["split"].unique().to_list()) == {"val"}
    assert set(preds_val["model"].unique().to_list()) == set(ABLATION_MODEL_ORDER)

    expected_ablation_cols = [
        "model",
        "split",
        "mean_rankic",
        "icir",
        "top_quintile_ann_ret",
        "long_short_ann_ret",
        "sharpe",
        "max_dd",
        "turnover",
    ]
    assert ablation_val.columns == expected_ablation_cols
    assert ablation_val["model"].to_list() == list(ABLATION_MODEL_ORDER)
    assert set(ablation_val["split"].unique().to_list()) == {"val"}
    assert all(0.0 <= v <= 1.0 for v in ablation_val["turnover"].to_list())
    assert all(v >= 0.0 for v in ablation_val["max_dd"].to_list())

    # Guard 3: allow_test=True evaluates both val and test splits cleanly
    preds_all, ablation_all = run_ablation_study(
        panel,
        base_feature_cols=base_cols,
        rl_feature_cols=rl_cols,
        splits=fold,
        cfg=fast_cfg,
        allow_test=True,
    )
    validate_polars_schema(preds_all, PREDICTION_SCHEMA)
    assert set(preds_all["split"].unique().to_list()) == {"val", "test"}
    assert ablation_all.height == 8  # 4 models x 2 splits


def test_run_ablation_study_multifold_preserves_all_val_dates_and_rejects_empty_slices() -> None:
    """Multi-fold walk-forward with allow_test=False must preserve 100% of val dates across folds."""
    panel, base_cols, rl_cols, dates = _make_synthetic_panel(n_days=140, n_stocks=16, seed=37)
    folds = purged_walk_forward(
        dates,
        train_days=50,
        val_days=20,
        test_days=20,
        horizon=3,
        embargo=2,
        step_days=20,
    )
    assert len(folds) == 3

    expected_val_dates = sorted({d for f in folds for d in f.val_dates})
    assert len(expected_val_dates) == 45  # 3 folds x (20 - 5) purged val dates

    fast_cfg = {
        "seed": 42,
        "walk_forward": {"horizon_days": 3, "embargo_days": 2},
        "ridge": {"alphas": [1.0, 10.0]},
        "lightgbm": {
            "num_leaves_grid": [7],
            "learning_rate_grid": [0.05],
            "n_estimators": 30,
            "early_stopping_rounds": 8,
            "min_child_samples": 10,
            "n_jobs": 1,
        },
        "gru": {
            "seq_len": 6,
            "hidden_dim": 12,
            "num_layers": 1,
            "dropout": 0.1,
            "lr": 2e-3,
            "batch_size": 128,
            "max_epochs": 3,
            "early_stopping_patience": 2,
            "use_cuda": False,
        },
    }

    preds_df, ablation_df = run_ablation_study(
        panel,
        base_feature_cols=base_cols,
        rl_feature_cols=rl_cols,
        splits=folds,
        cfg=fast_cfg,
        allow_test=False,
    )
    validate_polars_schema(preds_df, PREDICTION_SCHEMA)
    assert set(preds_df["split"].unique().to_list()) == {"val"}
    assert ablation_df.height == 4

    for model_name in ABLATION_MODEL_ORDER:
        m_dates = sorted(preds_df.filter(pl.col("model") == model_name)["date"].unique().to_list())
        assert m_dates == expected_val_dates

    # Empty split slice must raise ValueError rather than silently degrading
    truncated_panel = panel.filter(pl.col("date") < folds[0].val_dates[0])
    with pytest.raises(ValueError, match="empty split slice"):
        run_ablation_study(
            truncated_panel,
            base_feature_cols=base_cols,
            rl_feature_cols=rl_cols,
            splits=folds[0],
            cfg=fast_cfg,
            allow_test=False,
        )

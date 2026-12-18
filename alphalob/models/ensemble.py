"""Daily RankIC evaluation, validation-weighted model ensemble, and 4-step ablation runner."""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import polars as pl

from alphalob.models.gbm import LightGBMAlphaModel
from alphalob.models.gru import GRUAlphaModel
from alphalob.models.ridge import RidgeAlphaModel, _spearman_corr_1d
from alphalob.models.splits import WalkForwardFold, _normalize_date, purged_walk_forward
from alphalob.schema import PREDICTION_SCHEMA, cast_polars_schema, validate_polars_schema

ABLATION_MODEL_ORDER: tuple[str, ...] = (
    "base_ridge",
    "base_rl_lgbm",
    "base_rl_gru",
    "ensemble_all",
)

ABLATION_SCHEMA: dict[str, pl.DataType] = {
    "model": pl.Utf8,
    "split": pl.Utf8,
    "mean_rankic": pl.Float64,
    "icir": pl.Float64,
    "top_quintile_ann_ret": pl.Float64,
    "long_short_ann_ret": pl.Float64,
    "sharpe": pl.Float64,
    "max_dd": pl.Float64,
    "turnover": pl.Float64,
}


def compute_daily_rankic(
    df: pl.DataFrame,
    pred_col: str = "pred",
    label_col: str = "label",
) -> pl.DataFrame:
    """Compute per-date cross-sectional Spearman RankIC, handling constant/small dates cleanly.

    Returns a Polars DataFrame with columns `["date", "rankic", "n_obs"]` sorted by `date`.
    Dates with fewer than 2 finite `(pred, label)` observations or constant predictions/labels
    receive `rankic = None` (Polars null) rather than NaN or warnings.
    """
    if df.height == 0:
        return pl.DataFrame(schema={"date": pl.Date, "rankic": pl.Float64, "n_obs": pl.Int64})

    sub = df.select(["date", pred_col, label_col]).sort("date")
    dates = sub["date"].to_list()
    preds = sub[pred_col].to_numpy().astype(np.float64, copy=False)
    labels = sub[label_col].to_numpy().astype(np.float64, copy=False)

    out_dates: list[dt.date] = []
    out_ics: list[float | None] = []
    out_n: list[int] = []

    n_rows = len(dates)
    start = 0
    while start < n_rows:
        cur_date = dates[start]
        end = start + 1
        while end < n_rows and dates[end] == cur_date:
            end += 1

        p_slice = preds[start:end]
        y_slice = labels[start:end]
        finite_mask = np.isfinite(p_slice) & np.isfinite(y_slice)
        n_valid = int(finite_mask.sum())
        ic = _spearman_corr_1d(p_slice, y_slice)

        out_dates.append(cur_date)
        out_ics.append(ic if np.isfinite(ic) else None)
        out_n.append(n_valid)
        start = end

    return pl.DataFrame(
        {"date": out_dates, "rankic": out_ics, "n_obs": out_n},
        schema={"date": pl.Date, "rankic": pl.Float64, "n_obs": pl.Int64},
    )


def _cross_sectional_zscore(df: pl.DataFrame, pred_col: str = "pred") -> pl.DataFrame:
    """Cross-sectionally z-score `pred_col` strictly within each date `t` (zero lookahead)."""
    clean_expr = pl.when(pl.col(pred_col).is_finite()).then(pl.col(pred_col)).otherwise(None)
    mean_expr = clean_expr.mean().over("date")
    std_expr = clean_expr.std(ddof=0).over("date")

    return df.with_columns(
        pl.when(clean_expr.is_not_null() & std_expr.is_not_null() & (std_expr > 1e-12))
        .then((clean_expr - mean_expr) / std_expr)
        .otherwise(0.0)
        .cast(pl.Float64)
        .alias("_z_pred")
    )


def _normalize_model_frames(
    preds: Mapping[str, pl.DataFrame] | pl.DataFrame,
    model_col: str = "model",
) -> dict[str, pl.DataFrame]:
    """Accept either a dict `{model_name: df}` or a long DataFrame with `model_col`."""
    if isinstance(preds, Mapping):
        return {str(k): v for k, v in preds.items()}
    if not isinstance(preds, pl.DataFrame):
        raise TypeError(f"Expected Mapping[str, pl.DataFrame] or pl.DataFrame, got {type(preds)!r}")
    if model_col not in preds.columns:
        raise ValueError(f"Long prediction DataFrame must contain column '{model_col}'.")
    models = sorted(preds[model_col].unique().to_list())
    return {str(m): preds.filter(pl.col(model_col) == m) for m in models}


class ICWeightedEnsemble:
    """Validation-RankIC-weighted ensemble over cross-sectionally z-scored predictions.

    Weight rule (fitted STRICTLY on validation split):
        raw_w_m = max(val_ic_m, 0.0)
        if sum(raw_w) > 0:
            w_m = raw_w_m / sum(raw_w)
        else:
            w_m = 1.0 / M   (equal-weight fallback when all validation ICs <= 0)
    """

    def __init__(self, model_names: Sequence[str] | None = None) -> None:
        self.model_names: tuple[str, ...] | None = (
            tuple(str(m) for m in model_names) if model_names is not None else None
        )
        self.val_ics_: dict[str, float] = {}
        self.weights_: dict[str, float] = {}

    def fit_from_ics(self, val_ics: Mapping[str, float]) -> ICWeightedEnsemble:
        """Compute normalized non-negative weights directly from validation ICs."""
        if not val_ics:
            raise ValueError("val_ics must be non-empty.")
        ordered_names = (
            list(self.model_names) if self.model_names is not None else list(val_ics.keys())
        )
        self.val_ics_ = {}
        raw_weights: dict[str, float] = {}
        for name in ordered_names:
            ic_val = float(val_ics.get(name, 0.0))
            if not np.isfinite(ic_val):
                ic_val = 0.0
            self.val_ics_[name] = ic_val
            raw_weights[name] = max(ic_val, 0.0)

        total = float(sum(raw_weights.values()))
        if total > 0.0:
            self.weights_ = {k: v / total for k, v in raw_weights.items()}
        else:
            eq = 1.0 / float(len(ordered_names))
            self.weights_ = {k: eq for k in ordered_names}
        return self

    def fit(
        self,
        val_preds: Mapping[str, pl.DataFrame] | pl.DataFrame,
        pred_col: str = "pred",
        label_col: str = "label",
        model_col: str = "model",
    ) -> ICWeightedEnsemble:
        """Estimate validation RankICs and normalized non-negative weights strictly on val."""
        frames = _normalize_model_frames(val_preds, model_col=model_col)
        if not frames:
            raise ValueError("No models provided to ICWeightedEnsemble.fit.")

        names = list(self.model_names) if self.model_names is not None else list(frames.keys())
        val_ics: dict[str, float] = {}
        for name in names:
            if name not in frames:
                raise KeyError(f"Model '{name}' missing from val_preds.")
            daily_ic = compute_daily_rankic(frames[name], pred_col=pred_col, label_col=label_col)
            valid_ics = daily_ic["rankic"].drop_nulls()
            mean_ic = float(valid_ics.mean()) if valid_ics.len() > 0 else 0.0
            val_ics[name] = mean_ic if np.isfinite(mean_ic) else 0.0

        return self.fit_from_ics(val_ics)

    def predict(
        self,
        target_preds: Mapping[str, pl.DataFrame] | pl.DataFrame,
        pred_col: str = "pred",
        model_col: str = "model",
    ) -> pl.DataFrame:
        """Combine cross-sectionally z-scored predictions using frozen validation weights."""
        if not self.weights_:
            raise RuntimeError("ICWeightedEnsemble must be fitted before calling predict.")

        frames = _normalize_model_frames(target_preds, model_col=model_col)
        weighted_parts: list[pl.DataFrame] = []

        for name, weight in self.weights_.items():
            if name not in frames:
                raise KeyError(f"Model '{name}' missing from target_preds.")
            df_m = frames[name]
            if df_m.height == 0:
                continue
            z_df = _cross_sectional_zscore(
                df_m.select(["date", "code", pred_col]),
                pred_col=pred_col,
            ).select(
                [
                    pl.col("date").cast(pl.Date),
                    pl.col("code").cast(pl.Utf8),
                    (pl.col("_z_pred") * float(weight)).alias("_w_z"),
                    pl.lit(float(weight), dtype=pl.Float64).alias("_w"),
                ]
            )
            weighted_parts.append(z_df)

        if not weighted_parts:
            return pl.DataFrame(schema={"date": pl.Date, "code": pl.Utf8, "pred": pl.Float64})

        combined = (
            pl.concat(weighted_parts, how="vertical")
            .group_by(["date", "code"])
            .agg(
                pl.col("_w_z").sum().alias("_num"),
                pl.col("_w").sum().alias("_den"),
            )
            .with_columns(
                pl.when(pl.col("_den") > 1e-12)
                .then(pl.col("_num") / pl.col("_den"))
                .otherwise(0.0)
                .cast(pl.Float64)
                .alias("pred")
            )
            .select(["date", "code", "pred"])
            .sort(["date", "code"])
        )
        return combined


def _compute_ablation_metrics(
    sub_df: pl.DataFrame,
    model_name: str,
    split_name: str,
    horizon: int = 5,
) -> dict[str, Any]:
    """Compute RankIC, ICIR, quintile returns, Sharpe, max drawdown, and top-quintile turnover.

    Conventions:
    - `label` is a `horizon`-day forward return; daily-equivalent portfolio returns divide
      by `horizon` (matching overlapping `1/horizon` daily rebalanced tranches).
    - `max_dd` is reported as a non-negative drawdown magnitude in `[0.0, 1.0]`.
    - `turnover` is the mean daily one-way turnover of the equal-weight top-quintile basket.
    """
    daily_ic = compute_daily_rankic(sub_df, pred_col="pred", label_col="label")
    ic_arr = daily_ic["rankic"].drop_nulls().to_numpy().astype(np.float64, copy=False)

    if ic_arr.size > 0:
        mean_rankic = float(np.mean(ic_arr))
        ic_std = float(np.std(ic_arr, ddof=1)) if ic_arr.size > 1 else 0.0
        icir = float(mean_rankic / ic_std) if ic_std > 1e-12 else 0.0
    else:
        mean_rankic = float("nan")
        icir = 0.0

    # Daily quintile portfolio returns & top-quintile one-way turnover
    sorted_df = sub_df.select(["date", "code", "pred", "label"]).sort(["date", "code"])
    dates = sorted_df["date"].to_list()
    codes = sorted_df["code"].to_list()
    preds = sorted_df["pred"].to_numpy().astype(np.float64, copy=False)
    labels = sorted_df["label"].to_numpy().astype(np.float64, copy=False)

    h_scale = float(max(horizon, 1))
    top_daily_rets: list[float] = []
    ls_daily_rets: list[float] = []
    turnovers: list[float] = []
    prev_weights: dict[str, float] | None = None

    n_rows = len(dates)
    start = 0
    while start < n_rows:
        cur_date = dates[start]
        end = start + 1
        while end < n_rows and dates[end] == cur_date:
            end += 1

        p_s = preds[start:end]
        y_s = labels[start:end]
        c_s = codes[start:end]
        valid = np.isfinite(p_s) & np.isfinite(y_s)
        n_valid = int(valid.sum())

        if n_valid >= 2:
            pv = p_s[valid]
            yv = y_s[valid]
            cv = [c_s[i] for i in range(len(c_s)) if valid[i]]

            # Deterministic ranking (stable sort by pred ascending, tie-break by code order)
            order = np.argsort(pv, kind="mergesort")
            k = max(1, int(np.ceil(0.2 * n_valid)))
            bot_idx = order[:k]
            top_idx = order[-k:]

            r_top = float(np.mean(yv[top_idx])) / h_scale
            r_bot = float(np.mean(yv[bot_idx])) / h_scale
            top_daily_rets.append(r_top)
            ls_daily_rets.append(r_top - r_bot)

            w_val = 1.0 / float(len(top_idx))
            cur_weights = {cv[i]: w_val for i in top_idx}
            if prev_weights is not None:
                all_keys = set(prev_weights.keys()) | set(cur_weights.keys())
                to = 0.5 * sum(abs(cur_weights.get(c, 0.0) - prev_weights.get(c, 0.0)) for c in all_keys)
                turnovers.append(float(to))
            prev_weights = cur_weights

        start = end

    if top_daily_rets:
        top_arr = np.asarray(top_daily_rets, dtype=np.float64)
        ls_arr = np.asarray(ls_daily_rets, dtype=np.float64)
        top_ann_ret = float(np.mean(top_arr) * 252.0)
        ls_ann_ret = float(np.mean(ls_arr) * 252.0)

        ls_std = float(np.std(ls_arr, ddof=1)) if ls_arr.size > 1 else 0.0
        sharpe = float((np.mean(ls_arr) / ls_std) * np.sqrt(252.0)) if ls_std > 1e-12 else 0.0

        # Cumulative equity curve and max drawdown magnitude
        eq = np.cumprod(1.0 + np.clip(ls_arr, -0.95, 5.0))
        running_peak = np.maximum.accumulate(np.concatenate(([1.0], eq)))[1:]
        drawdowns = (eq - running_peak) / np.maximum(running_peak, 1e-12)
        max_dd = float(abs(np.min(drawdowns)))
    else:
        top_ann_ret = 0.0
        ls_ann_ret = 0.0
        sharpe = 0.0
        max_dd = 0.0

    mean_turnover = float(np.mean(turnovers)) if turnovers else 0.0

    return {
        "model": model_name,
        "split": split_name,
        "mean_rankic": mean_rankic,
        "icir": icir,
        "top_quintile_ann_ret": top_ann_ret,
        "long_short_ann_ret": ls_ann_ret,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "turnover": mean_turnover,
    }


def _pack_prediction_frame(
    base_df: pl.DataFrame,
    preds: np.ndarray,
    model_name: str,
    split_name: str,
    label_col: str,
) -> pl.DataFrame:
    """Attach prediction vector to `(date, code, label)` and cast to PREDICTION_SCHEMA."""
    out = pl.DataFrame(
        {
            "date": base_df["date"].to_list(),
            "code": base_df["code"].to_list(),
            "model": [model_name] * base_df.height,
            "split": [split_name] * base_df.height,
            "pred": preds.tolist(),
            "label": base_df[label_col].to_list(),
        }
    )
    return cast_polars_schema(out, PREDICTION_SCHEMA)


def _join_label_and_pack(
    pred_df: pl.DataFrame,
    split_df: pl.DataFrame,
    model_name: str,
    split_name: str,
    label_col: str,
) -> pl.DataFrame:
    """Join `(date, code, pred)` with ground-truth label and cast to PREDICTION_SCHEMA."""
    joined = (
        split_df.select(["date", "code", pl.col(label_col).alias("label")])
        .join(pred_df.select(["date", "code", "pred"]), on=["date", "code"], how="inner")
        .with_columns(
            pl.lit(model_name, dtype=pl.Utf8).alias("model"),
            pl.lit(split_name, dtype=pl.Utf8).alias("split"),
        )
    )
    return cast_polars_schema(joined, PREDICTION_SCHEMA)


def _resolve_folds(
    panel_df: pl.DataFrame,
    splits: WalkForwardFold | Sequence[WalkForwardFold] | None,
    cfg: Mapping[str, Any],
) -> list[WalkForwardFold]:
    """Normalize `splits` into a non-empty list of WalkForwardFold objects."""
    if isinstance(splits, WalkForwardFold):
        return [splits]
    if splits is not None:
        folds = list(splits)
        if not folds:
            raise ValueError("splits sequence must be non-empty.")
        return folds

    wf_cfg = cfg.get("walk_forward", {})
    all_dates = sorted(panel_df["date"].unique().to_list())
    n_dates = len(all_dates)
    horizon = int(wf_cfg.get("horizon_days", 5))
    embargo = int(wf_cfg.get("embargo_days", 5))

    train_days = int(wf_cfg.get("train_days", max(horizon + embargo + 10, int(n_dates * 0.6))))
    val_days = int(wf_cfg.get("val_days", max(horizon + embargo + 5, int(n_dates * 0.2))))
    test_days = int(wf_cfg.get("test_days", max(1, n_dates - train_days - val_days)))

    if train_days + val_days + test_days > n_dates:
        # Adapt proportionally when running on shorter panels without explicit folds
        train_days = max(horizon + embargo + 1, int(n_dates * 0.6))
        val_days = max(horizon + embargo + 1, int(n_dates * 0.2))
        test_days = max(0, n_dates - train_days - val_days)

    folds = purged_walk_forward(
        all_dates,
        train_days=train_days,
        val_days=val_days,
        test_days=test_days,
        horizon=horizon,
        embargo=embargo,
    )
    if not folds:
        raise ValueError("Unable to construct at least one WalkForwardFold from panel_df dates.")
    return folds


def run_ablation_study(
    panel_df: pl.DataFrame,
    base_feature_cols: Sequence[str],
    rl_feature_cols: Sequence[str],
    label_col: str = "label",
    splits: WalkForwardFold | Sequence[WalkForwardFold] | None = None,
    cfg: Mapping[str, Any] | None = None,
    allow_test: bool = False,
    eval_test: bool = False,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Run the 4-configuration progressive alpha modeling ablation study.

    Configurations:
      1. `base_ridge`:   RidgeAlphaModel on `base_feature_cols`
      2. `base_rl_lgbm`: LightGBMAlphaModel on `base_feature_cols + rl_feature_cols`
      3. `base_rl_gru`:  GRUAlphaModel on `base_feature_cols + rl_feature_cols`
      4. `ensemble_all`: ICWeightedEnsemble of Ridge + LightGBM + GRU on `base + rl` features
                         with weights learned strictly on validation predictions.

    Test-period lock guard:
    - If `eval_test=True` while `allow_test=False`, raises `PermissionError`.
    - When `allow_test=False`, `fold.test_dates` are NEVER read, predicted, or included
      in `predictions_df` or `ablation_df` (only `split == "val"` is emitted).

    Returns
    -------
    predictions_df : pl.DataFrame
        Strictly conforms to `PREDICTION_SCHEMA`.
    ablation_df : pl.DataFrame
        Summary metrics per `(model, split)` with columns:
        `model, split, mean_rankic, icir, top_quintile_ann_ret,
        long_short_ann_ret, sharpe, max_dd, turnover`.
    """
    if eval_test and not allow_test:
        raise PermissionError(
            "Test-period lock violation: eval_test=True is forbidden when allow_test=False."
        )

    cfg_map: Mapping[str, Any] = cfg if cfg is not None else {}
    seed = int(cfg_map.get("seed", 42))
    wf_cfg = cfg_map.get("walk_forward", {})
    horizon = int(wf_cfg.get("horizon_days", cfg_map.get("horizon", 5)))
    ridge_cfg = cfg_map.get("ridge", {})
    lgbm_cfg = cfg_map.get("lightgbm", {})
    gru_cfg = cfg_map.get("gru", {})

    base_cols = list(dict.fromkeys(str(c) for c in base_feature_cols))
    rl_cols = list(dict.fromkeys(str(c) for c in rl_feature_cols))
    all_cols = list(dict.fromkeys(base_cols + rl_cols))

    if not base_cols:
        raise ValueError("base_feature_cols must be non-empty.")

    required_cols = {"date", "code", label_col, *all_cols}
    missing = sorted(required_cols - set(panel_df.columns))
    if missing:
        raise ValueError(f"panel_df missing required columns: {missing}")

    folds = _resolve_folds(panel_df, splits, cfg_map)

    # Hard test-period lock: physically remove all test dates from working_panel if allow_test=False
    if not allow_test:
        locked_test_dates: set[dt.date] = set()
        for f in folds:
            locked_test_dates.update(_normalize_date(d) for d in f.test_dates)
        if locked_test_dates:
            working_panel = panel_df.filter(~pl.col("date").is_in(list(locked_test_dates)))
        else:
            working_panel = panel_df
    else:
        working_panel = panel_df

    pred_frames: list[pl.DataFrame] = []

    for fold in folds:
        tr_dates = [_normalize_date(d) for d in fold.train_dates]
        va_dates = [_normalize_date(d) for d in fold.val_dates]
        te_dates = [_normalize_date(d) for d in fold.test_dates] if allow_test else []

        if not tr_dates or not va_dates:
            raise ValueError(f"Fold {fold.fold_id} must have non-empty train_dates and val_dates.")
        if max(tr_dates) >= min(va_dates):
            raise AssertionError(
                f"Fold {fold.fold_id} chronology violated: max(train) >= min(val)."
            )
        if te_dates and max(va_dates) >= min(te_dates):
            raise AssertionError(
                f"Fold {fold.fold_id} chronology violated: max(val) >= min(test)."
            )

        tr_df = working_panel.filter(pl.col("date").is_in(tr_dates)).sort(["date", "code"])
        va_df = working_panel.filter(pl.col("date").is_in(va_dates)).sort(["date", "code"])
        te_df = (
            working_panel.filter(pl.col("date").is_in(te_dates)).sort(["date", "code"])
            if te_dates
            else None
        )

        y_tr = tr_df[label_col].to_numpy().astype(np.float64, copy=False)
        y_va = va_df[label_col].to_numpy().astype(np.float64, copy=False)
        va_date_arr = np.asarray(va_df["date"].to_list())

        X_tr_base = tr_df.select(base_cols).to_numpy()
        X_va_base = va_df.select(base_cols).to_numpy()
        X_tr_all = tr_df.select(all_cols).to_numpy()
        X_va_all = va_df.select(all_cols).to_numpy()

        # ------------------------------------------------------------------
        # 1. base_ridge (base features + Ridge)
        # ------------------------------------------------------------------
        base_ridge = RidgeAlphaModel(
            alphas=tuple(ridge_cfg.get("alphas", (0.1, 1.0, 10.0, 100.0, 1000.0))),
            seed=seed,
        )
        base_ridge.fit(X_tr_base, y_tr, X_va_base, y_va, va_date_arr)
        pred_frames.append(
            _pack_prediction_frame(va_df, base_ridge.predict(X_va_base), "base_ridge", "val", label_col)
        )
        if te_df is not None and te_df.height > 0:
            X_te_base = te_df.select(base_cols).to_numpy()
            pred_frames.append(
                _pack_prediction_frame(te_df, base_ridge.predict(X_te_base), "base_ridge", "test", label_col)
            )

        # Auxiliary Ridge on base + RL features (component of ensemble_all)
        all_ridge = RidgeAlphaModel(
            alphas=tuple(ridge_cfg.get("alphas", (0.1, 1.0, 10.0, 100.0, 1000.0))),
            seed=seed,
        )
        all_ridge.fit(X_tr_all, y_tr, X_va_all, y_va, va_date_arr)
        val_ridge_all_df = _pack_prediction_frame(
            va_df, all_ridge.predict(X_va_all), "ridge_all", "val", label_col
        )

        # ------------------------------------------------------------------
        # 2. base_rl_lgbm (base + RL features + LightGBM)
        # ------------------------------------------------------------------
        lgbm = LightGBMAlphaModel(
            num_leaves_grid=tuple(lgbm_cfg.get("num_leaves_grid", (15, 31))),
            learning_rate_grid=tuple(lgbm_cfg.get("learning_rate_grid", (0.03, 0.05))),
            n_estimators=int(lgbm_cfg.get("n_estimators", 300)),
            early_stopping_rounds=int(lgbm_cfg.get("early_stopping_rounds", 30)),
            subsample=float(lgbm_cfg.get("subsample", 0.8)),
            colsample_bytree=float(lgbm_cfg.get("colsample_bytree", 0.8)),
            min_child_samples=int(lgbm_cfg.get("min_child_samples", 50)),
            n_jobs=int(lgbm_cfg.get("n_jobs", -1)),
            seed=seed,
        )
        lgbm.fit(X_tr_all, y_tr, X_va_all, y_va, va_date_arr)
        val_lgbm_df = _pack_prediction_frame(
            va_df, lgbm.predict(X_va_all), "base_rl_lgbm", "val", label_col
        )
        pred_frames.append(val_lgbm_df)

        # ------------------------------------------------------------------
        # 3. base_rl_gru (base + RL features + GRU)
        # ------------------------------------------------------------------
        gru = GRUAlphaModel(
            seq_len=int(gru_cfg.get("seq_len", 20)),
            hidden_dim=int(gru_cfg.get("hidden_dim", 48)),
            num_layers=int(gru_cfg.get("num_layers", 1)),
            dropout=float(gru_cfg.get("dropout", 0.15)),
            lr=float(gru_cfg.get("lr", 1e-3)),
            weight_decay=float(gru_cfg.get("weight_decay", 1e-4)),
            batch_size=int(gru_cfg.get("batch_size", 256)),
            max_epochs=int(gru_cfg.get("max_epochs", 15)),
            early_stopping_patience=int(gru_cfg.get("early_stopping_patience", 4)),
            use_cuda=bool(gru_cfg.get("use_cuda", True)),
            seed=seed,
        )
        # Restrict GRU training panel strictly to <= max(va_dates)
        gru_fit_panel = working_panel.filter(pl.col("date") <= max(va_dates))
        gru.fit_panel(gru_fit_panel, all_cols, label_col, tr_dates, va_dates)
        val_gru_raw = gru.predict_panel(gru_fit_panel, all_cols, va_dates)
        val_gru_df = _join_label_and_pack(val_gru_raw, va_df, "base_rl_gru", "val", label_col)
        pred_frames.append(val_gru_df)

        # ------------------------------------------------------------------
        # 4. ensemble_all (IC-weighted Ridge + LightGBM + GRU on base + RL)
        # ------------------------------------------------------------------
        val_components = {
            "ridge": val_ridge_all_df,
            "lgbm": val_lgbm_df,
            "gru": val_gru_df,
        }
        ensemble = ICWeightedEnsemble(model_names=("ridge", "lgbm", "gru"))
        ensemble.fit(val_components, pred_col="pred", label_col="label")

        val_ens_raw = ensemble.predict(val_components, pred_col="pred")
        pred_frames.append(
            _join_label_and_pack(val_ens_raw, va_df, "ensemble_all", "val", label_col)
        )

        # Test split evaluation (ONLY when allow_test=True and test_dates non-empty)
        if allow_test and te_df is not None and te_df.height > 0:
            X_te_all = te_df.select(all_cols).to_numpy()
            test_ridge_all_df = _pack_prediction_frame(
                te_df, all_ridge.predict(X_te_all), "ridge_all", "test", label_col
            )
            test_lgbm_df = _pack_prediction_frame(
                te_df, lgbm.predict(X_te_all), "base_rl_lgbm", "test", label_col
            )
            pred_frames.append(test_lgbm_df)

            gru_test_panel = working_panel.filter(pl.col("date") <= max(te_dates))
            test_gru_raw = gru.predict_panel(gru_test_panel, all_cols, te_dates)
            test_gru_df = _join_label_and_pack(
                test_gru_raw, te_df, "base_rl_gru", "test", label_col
            )
            pred_frames.append(test_gru_df)

            test_components = {
                "ridge": test_ridge_all_df,
                "lgbm": test_lgbm_df,
                "gru": test_gru_df,
            }
            test_ens_raw = ensemble.predict(test_components, pred_col="pred")
            pred_frames.append(
                _join_label_and_pack(test_ens_raw, te_df, "ensemble_all", "test", label_col)
            )

    if pred_frames:
        predictions_df = (
            pl.concat(pred_frames, how="vertical")
            .unique(subset=["date", "code", "model", "split"], keep="last")
            .sort(["model", "split", "date", "code"])
        )
        predictions_df = cast_polars_schema(predictions_df, PREDICTION_SCHEMA)
    else:
        predictions_df = pl.DataFrame(schema=PREDICTION_SCHEMA)

    validate_polars_schema(predictions_df, PREDICTION_SCHEMA)

    # Compute summary ablation table per (model, split)
    splits_present = [s for s in ("val", "test") if s in predictions_df["split"].unique().to_list()]
    ablation_rows: list[dict[str, Any]] = []
    for split_name in splits_present:
        for model_name in ABLATION_MODEL_ORDER:
            sub = predictions_df.filter(
                (pl.col("model") == model_name) & (pl.col("split") == split_name)
            )
            if sub.height == 0:
                continue
            ablation_rows.append(
                _compute_ablation_metrics(
                    sub,
                    model_name=model_name,
                    split_name=split_name,
                    horizon=horizon,
                )
            )

    if ablation_rows:
        ablation_df = cast_polars_schema(pl.DataFrame(ablation_rows), ABLATION_SCHEMA)
    else:
        ablation_df = pl.DataFrame(schema=ABLATION_SCHEMA)

    return predictions_df, ablation_df

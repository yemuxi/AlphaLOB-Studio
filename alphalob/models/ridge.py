"""Causal Ridge regression alpha model with train-only scaling and validation RankIC tuning."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


def _spearman_corr_1d(x: np.ndarray, y: np.ndarray) -> float:
    """Compute Spearman rank correlation on two 1D arrays, returning NaN if degenerate."""
    mask = np.isfinite(x) & np.isfinite(y)
    if int(mask.sum()) < 2:
        return float("nan")
    xv = x[mask]
    yv = y[mask]
    if float(np.ptp(xv)) == 0.0 or float(np.ptp(yv)) == 0.0:
        return float("nan")
    rx = rankdata(xv, method="average")
    ry = rankdata(yv, method="average")
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.sqrt(np.dot(rx, rx) * np.dot(ry, ry)))
    if denom <= 0.0:
        return float("nan")
    return float(np.dot(rx, ry) / denom)


def _mean_daily_rankic(
    preds: np.ndarray,
    labels: np.ndarray,
    dates: Sequence[Any] | np.ndarray,
) -> float:
    """Compute mean daily cross-sectional Spearman RankIC across dates."""
    dates_arr = np.asarray(dates)
    if len(preds) != len(labels) or len(preds) != len(dates_arr):
        raise ValueError(
            f"Length mismatch: preds={len(preds)}, labels={len(labels)}, dates={len(dates_arr)}."
        )
    if len(preds) == 0:
        return float("nan")

    # Group indices by unique date preserving deterministic order
    date_groups: dict[Any, list[int]] = {}
    for idx, d in enumerate(dates_arr):
        date_groups.setdefault(d, []).append(idx)

    daily_ics: list[float] = []
    for idxs in date_groups.values():
        idx_arr = np.asarray(idxs, dtype=np.intp)
        ic = _spearman_corr_1d(preds[idx_arr], labels[idx_arr])
        if np.isfinite(ic):
            daily_ics.append(ic)

    if not daily_ics:
        return float("nan")
    return float(np.mean(daily_ics))


def _to_clean_2d(X: Any) -> np.ndarray:
    """Convert feature matrix to float64 2D array with +/-inf mapped to NaN."""
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D feature array, got shape {arr.shape}.")
    out = arr.copy()
    out[~np.isfinite(out)] = np.nan
    return out


class RidgeAlphaModel:
    """L2-regularized linear alpha model with strictly train-only preprocessing.

    Causality guarantees:
    - Median/zero NaN imputation values are computed ONLY on valid training rows.
    - `StandardScaler` mean and std are fitted ONLY on valid training rows.
    - Regularization parameter `alpha` is selected strictly by maximizing mean daily
      cross-sectional Spearman RankIC on the validation split.
    """

    def __init__(
        self,
        alphas: Sequence[float] = (0.1, 1.0, 10.0, 100.0, 1000.0),
        seed: int = 42,
    ) -> None:
        if not alphas:
            raise ValueError("alphas must be a non-empty sequence.")
        self.alphas: tuple[float, ...] = tuple(float(a) for a in alphas)
        self.seed: int = int(seed)

        self.impute_values_: np.ndarray | None = None
        self.scaler_: StandardScaler | None = None
        self.model_: Ridge | None = None
        self.best_alpha_: float | None = None
        self.best_val_ic_: float = float("nan")
        self.val_ic_by_alpha_: dict[float, float] = {}
        self.n_features_in_: int = 0

    def _fit_preprocessor(self, X_train: np.ndarray) -> np.ndarray:
        """Fit median/zero imputation and StandardScaler STRICTLY on X_train."""
        n_features = X_train.shape[1]
        medians = np.zeros(n_features, dtype=np.float64)
        for j in range(n_features):
            col = X_train[:, j]
            finite = col[np.isfinite(col)]
            if finite.size > 0:
                medians[j] = float(np.median(finite))
            else:
                medians[j] = 0.0

        self.impute_values_ = medians
        X_imp = np.where(np.isnan(X_train), medians[np.newaxis, :], X_train)

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_imp)
        self.scaler_ = scaler
        self.n_features_in_ = n_features
        return X_scaled

    def _transform(self, X: np.ndarray) -> np.ndarray:
        """Apply frozen train-fitted imputation and scaling to any feature matrix."""
        if self.impute_values_ is None or self.scaler_ is None:
            raise RuntimeError("RidgeAlphaModel must be fitted before calling transform/predict.")
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Feature count mismatch: expected {self.n_features_in_}, got {X.shape[1]}."
            )
        X_imp = np.where(np.isnan(X), self.impute_values_[np.newaxis, :], X)
        return self.scaler_.transform(X_imp)

    def fit(
        self,
        X_train: Any,
        y_train: Any,
        X_val: Any,
        y_val: Any,
        val_dates: Sequence[Any] | np.ndarray,
    ) -> RidgeAlphaModel:
        """Fit train-only scaler and tune Ridge alpha strictly on validation daily RankIC."""
        X_tr_raw = _to_clean_2d(X_train)
        y_tr_raw = np.asarray(y_train, dtype=np.float64).reshape(-1)
        if len(X_tr_raw) != len(y_tr_raw):
            raise ValueError(
                f"X_train ({len(X_tr_raw)}) and y_train ({len(y_tr_raw)}) length mismatch."
            )

        valid_tr = np.isfinite(y_tr_raw)
        if not np.any(valid_tr):
            raise ValueError("No finite training labels available for RidgeAlphaModel.")
        X_tr_valid = X_tr_raw[valid_tr]
        y_tr_valid = y_tr_raw[valid_tr]

        # Fit imputation + StandardScaler STRICTLY on X_train
        X_tr_scaled = self._fit_preprocessor(X_tr_valid)

        X_va_raw = _to_clean_2d(X_val)
        y_va_raw = np.asarray(y_val, dtype=np.float64).reshape(-1)
        val_dates_arr = np.asarray(val_dates)
        if len(X_va_raw) != len(y_va_raw) or len(X_va_raw) != len(val_dates_arr):
            raise ValueError(
                f"Validation length mismatch: X_val={len(X_va_raw)}, "
                f"y_val={len(y_va_raw)}, val_dates={len(val_dates_arr)}."
            )

        X_va_scaled = self._transform(X_va_raw) if len(X_va_raw) > 0 else X_va_raw

        best_model: Ridge | None = None
        best_alpha: float = self.alphas[0]
        best_ic: float = -np.inf
        self.val_ic_by_alpha_ = {}

        for alpha in self.alphas:
            candidate = Ridge(alpha=alpha, random_state=self.seed)
            candidate.fit(X_tr_scaled, y_tr_valid)

            if len(X_va_scaled) > 0:
                val_pred = candidate.predict(X_va_scaled)
                val_ic = _mean_daily_rankic(val_pred, y_va_raw, val_dates_arr)
            else:
                val_ic = float("nan")

            self.val_ic_by_alpha_[alpha] = val_ic

            score = val_ic if np.isfinite(val_ic) else -np.inf
            if best_model is None or score > best_ic:
                best_ic = score
                best_alpha = alpha
                best_model = candidate

        assert best_model is not None
        self.model_ = best_model
        self.best_alpha_ = best_alpha
        self.best_val_ic_ = float(self.val_ic_by_alpha_[best_alpha])
        return self

    def predict(self, X: Any) -> np.ndarray:
        """Predict alpha scores using train-fitted scaler and validation-selected Ridge model."""
        if self.model_ is None:
            raise RuntimeError("RidgeAlphaModel must be fitted before calling predict.")
        X_clean = _to_clean_2d(X)
        if len(X_clean) == 0:
            return np.empty(0, dtype=np.float64)
        X_scaled = self._transform(X_clean)
        return np.asarray(self.model_.predict(X_scaled), dtype=np.float64)

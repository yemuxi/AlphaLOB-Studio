"""Deterministic LightGBM alpha model with validation RankIC grid search & early stopping."""

from __future__ import annotations

import inspect
import warnings
from collections.abc import Sequence
from typing import Any

import lightgbm as lgb
import numpy as np

from alphalob.models.ridge import _mean_daily_rankic, _to_clean_2d

_LGBM_SUPPORTS_EVAL_XY: bool = "eval_X" in inspect.signature(lgb.LGBMRegressor.fit).parameters


class LightGBMAlphaModel:
    """Gradient-boosted tree alpha model tuned strictly on validation daily RankIC.

    Features:
    - Grid search over `(num_leaves, learning_rate)` strictly scored by validation RankIC.
    - Early stopping monitored on `(X_val, y_val)` with all LightGBM logging suppressed.
    - Deterministic training via fixed random seeds and `deterministic=True`.
    """

    def __init__(
        self,
        num_leaves_grid: Sequence[int] = (15, 31),
        learning_rate_grid: Sequence[float] = (0.03, 0.05),
        n_estimators: int = 300,
        early_stopping_rounds: int = 30,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        min_child_samples: int = 50,
        n_jobs: int = -1,
        seed: int = 42,
    ) -> None:
        if not num_leaves_grid or not learning_rate_grid:
            raise ValueError("num_leaves_grid and learning_rate_grid must be non-empty.")
        self.num_leaves_grid: tuple[int, ...] = tuple(int(v) for v in num_leaves_grid)
        self.learning_rate_grid: tuple[float, ...] = tuple(float(v) for v in learning_rate_grid)
        self.n_estimators: int = int(n_estimators)
        self.early_stopping_rounds: int = int(early_stopping_rounds)
        self.subsample: float = float(subsample)
        self.colsample_bytree: float = float(colsample_bytree)
        self.min_child_samples: int = int(min_child_samples)
        self.n_jobs: int = int(n_jobs)
        self.seed: int = int(seed)

        self.model_: lgb.LGBMRegressor | None = None
        self.best_params_: dict[str, Any] = {}
        self.best_val_ic_: float = float("nan")
        self.grid_results_: list[dict[str, Any]] = []
        self.n_features_in_: int = 0

    def fit(
        self,
        X_train: Any,
        y_train: Any,
        X_val: Any,
        y_val: Any,
        val_dates: Sequence[Any] | np.ndarray,
    ) -> LightGBMAlphaModel:
        """Grid search LightGBM hyperparameters strictly by validation daily RankIC."""
        X_tr_raw = _to_clean_2d(X_train)
        y_tr_raw = np.asarray(y_train, dtype=np.float64).reshape(-1)
        if len(X_tr_raw) != len(y_tr_raw):
            raise ValueError(
                f"X_train ({len(X_tr_raw)}) and y_train ({len(y_tr_raw)}) length mismatch."
            )

        valid_tr = np.isfinite(y_tr_raw)
        if not np.any(valid_tr):
            raise ValueError("No finite training labels available for LightGBMAlphaModel.")
        X_tr = X_tr_raw[valid_tr]
        y_tr = y_tr_raw[valid_tr]
        self.n_features_in_ = X_tr.shape[1]

        X_va_raw = _to_clean_2d(X_val)
        y_va_raw = np.asarray(y_val, dtype=np.float64).reshape(-1)
        val_dates_arr = np.asarray(val_dates)
        if len(X_va_raw) != len(y_va_raw) or len(X_va_raw) != len(val_dates_arr):
            raise ValueError(
                f"Validation length mismatch: X_val={len(X_va_raw)}, "
                f"y_val={len(y_va_raw)}, val_dates={len(val_dates_arr)}."
            )

        valid_va = np.isfinite(y_va_raw)
        has_val = bool(np.any(valid_va))
        X_va_es = X_va_raw[valid_va] if has_val else X_va_raw
        y_va_es = y_va_raw[valid_va] if has_val else y_va_raw

        # Guard min_child_samples on very small datasets so trees can still split
        effective_min_child = min(self.min_child_samples, max(2, len(X_tr) // 4))
        subsample_freq = 1 if self.subsample < 1.0 else 0

        best_model: lgb.LGBMRegressor | None = None
        best_params: dict[str, Any] = {}
        best_ic: float = -np.inf
        self.grid_results_ = []

        for num_leaves in self.num_leaves_grid:
            for lr in self.learning_rate_grid:
                candidate = lgb.LGBMRegressor(
                    objective="regression",
                    num_leaves=num_leaves,
                    learning_rate=lr,
                    n_estimators=self.n_estimators,
                    subsample=self.subsample,
                    subsample_freq=subsample_freq,
                    colsample_bytree=self.colsample_bytree,
                    min_child_samples=effective_min_child,
                    random_state=self.seed,
                    data_random_seed=self.seed,
                    feature_fraction_seed=self.seed,
                    bagging_seed=self.seed,
                    deterministic=True,
                    force_col_wise=True,
                    n_jobs=self.n_jobs,
                    verbose=-1,
                )

                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=UserWarning)
                    if has_val and self.early_stopping_rounds > 0:
                        callbacks = [
                            lgb.early_stopping(
                                stopping_rounds=self.early_stopping_rounds,
                                verbose=False,
                            ),
                            lgb.log_evaluation(period=0),
                        ]
                        if _LGBM_SUPPORTS_EVAL_XY:
                            candidate.fit(
                                X_tr,
                                y_tr,
                                eval_X=X_va_es,
                                eval_y=y_va_es,
                                eval_metric="l2",
                                callbacks=callbacks,
                            )
                        else:
                            candidate.fit(
                                X_tr,
                                y_tr,
                                eval_set=[(X_va_es, y_va_es)],
                                eval_metric="l2",
                                callbacks=callbacks,
                            )
                    else:
                        candidate.fit(X_tr, y_tr)

                    if len(X_va_raw) > 0:
                        val_pred = np.asarray(candidate.predict(X_va_raw), dtype=np.float64)
                        val_ic = _mean_daily_rankic(val_pred, y_va_raw, val_dates_arr)
                    else:
                        val_ic = float("nan")

                record = {
                    "num_leaves": num_leaves,
                    "learning_rate": lr,
                    "best_iteration": int(candidate.best_iteration_ or self.n_estimators),
                    "val_ic": val_ic,
                }
                self.grid_results_.append(record)

                score = val_ic if np.isfinite(val_ic) else -np.inf
                if best_model is None or score > best_ic:
                    best_ic = score
                    best_model = candidate
                    best_params = {
                        "num_leaves": num_leaves,
                        "learning_rate": lr,
                        "best_iteration": record["best_iteration"],
                    }

        assert best_model is not None
        self.model_ = best_model
        self.best_params_ = best_params
        self.best_val_ic_ = float(best_ic) if np.isfinite(best_ic) else float("nan")
        return self

    def predict(self, X: Any) -> np.ndarray:
        """Predict alpha scores using the validation-selected LightGBM model."""
        if self.model_ is None:
            raise RuntimeError("LightGBMAlphaModel must be fitted before calling predict.")
        X_clean = _to_clean_2d(X)
        if len(X_clean) == 0:
            return np.empty(0, dtype=np.float64)
        if X_clean.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Feature count mismatch: expected {self.n_features_in_}, got {X_clean.shape[1]}."
            )
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning)
            preds = self.model_.predict(X_clean)
        return np.asarray(preds, dtype=np.float64)

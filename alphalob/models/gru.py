"""Causal PyTorch GRU sequence alpha model with train-only normalization and CUDA support."""

from __future__ import annotations

import datetime as dt
import random
from collections.abc import Sequence

import numpy as np
import polars as pl
import torch
from numpy.lib.stride_tricks import sliding_window_view
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from alphalob.models.ridge import _mean_daily_rankic
from alphalob.models.splits import _normalize_date


class _GRUNet(nn.Module):
    """Single- or multi-layer GRU encoder with dropout and linear alpha head."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 48,
        num_layers: int = 1,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        gru_dropout = dropout if num_layers > 1 else 0.0
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=gru_dropout,
        )
        self.head_dropout = nn.Dropout(p=dropout)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, input_dim)
        _, h_n = self.gru(x)
        last_hidden = self.head_dropout(h_n[-1])
        return self.head(last_hidden).squeeze(-1)


def _seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class GRUAlphaModel:
    """Deterministic causal per-stock sequence GRU alpha model.

    Causality guarantees:
    - Feature imputation (median/zero) and z-score normalization `(mean, std)` are fitted
      STRICTLY on `train_dates` rows only.
    - Every per-stock rolling sequence `(seq_len, n_features)` anchored at date `t` uses
      ONLY observations for that stock with `date <= t` (left-padded with 0.0 when fewer
      than `seq_len` prior days exist). It NEVER reads `t + 1` or any future date.
    - Early stopping and best-weight checkpointing use validation data only.
    """

    def __init__(
        self,
        seq_len: int = 20,
        hidden_dim: int = 48,
        num_layers: int = 1,
        dropout: float = 0.15,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 256,
        max_epochs: int = 15,
        early_stopping_patience: int = 4,
        use_cuda: bool = True,
        seed: int = 42,
    ) -> None:
        if seq_len < 1:
            raise ValueError(f"seq_len must be >= 1, got {seq_len}.")
        self.seq_len: int = int(seq_len)
        self.hidden_dim: int = int(hidden_dim)
        self.num_layers: int = int(num_layers)
        self.dropout: float = float(dropout)
        self.lr: float = float(lr)
        self.weight_decay: float = float(weight_decay)
        self.batch_size: int = int(batch_size)
        self.max_epochs: int = int(max_epochs)
        self.early_stopping_patience: int = int(early_stopping_patience)
        self.use_cuda: bool = bool(use_cuda)
        self.seed: int = int(seed)

        self.device_: torch.device = torch.device(
            "cuda" if (self.use_cuda and torch.cuda.is_available()) else "cpu"
        )
        self.feature_cols_: list[str] = []
        self.impute_values_: np.ndarray | None = None
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.n_train_norm_rows_: int = 0
        self.model_: _GRUNet | None = None
        self.best_val_ic_: float = float("nan")
        self.best_val_mse_: float = float("nan")
        self.best_epoch_: int = 0
        self.history_: list[dict[str, float]] = []

    def _fit_normalizer(
        self,
        panel_df: pl.DataFrame,
        feature_cols: Sequence[str],
        train_dates_set: set[dt.date],
    ) -> None:
        """Fit per-feature median imputation and (mean, std) STRICTLY on train_dates rows."""
        train_df = panel_df.filter(pl.col("date").is_in(list(train_dates_set)))
        if train_df.height == 0:
            raise ValueError("No training rows found for GRUAlphaModel normalizer fit.")

        X_tr = train_df.select(list(feature_cols)).to_numpy().astype(np.float64, copy=True)
        X_tr[~np.isfinite(X_tr)] = np.nan

        n_features = X_tr.shape[1]
        impute = np.zeros(n_features, dtype=np.float64)
        for j in range(n_features):
            col = X_tr[:, j]
            finite = col[np.isfinite(col)]
            impute[j] = float(np.median(finite)) if finite.size > 0 else 0.0

        X_imp = np.where(np.isnan(X_tr), impute[np.newaxis, :], X_tr)
        mean = np.mean(X_imp, axis=0)
        std = np.std(X_imp, axis=0)
        std = np.where(std < 1e-12, 1.0, std)

        self.feature_cols_ = list(feature_cols)
        self.impute_values_ = impute
        self.mean_ = mean
        self.std_ = std
        self.n_train_norm_rows_ = int(train_df.height)

    def _normalize_features(self, X: np.ndarray) -> np.ndarray:
        """Apply frozen train-fitted imputation and z-score normalization."""
        if self.impute_values_ is None or self.mean_ is None or self.std_ is None:
            raise RuntimeError("Normalizer not fitted.")
        arr = X.astype(np.float64, copy=True)
        arr[~np.isfinite(arr)] = np.nan
        arr = np.where(np.isnan(arr), self.impute_values_[np.newaxis, :], arr)
        normed = (arr - self.mean_[np.newaxis, :]) / self.std_[np.newaxis, :]
        return normed.astype(np.float32, copy=False)

    def _build_causal_sequences(
        self,
        panel_df: pl.DataFrame,
        feature_cols: Sequence[str],
        target_dates: set[dt.date],
        label_col: str | None = None,
        require_label: bool = False,
    ) -> tuple[np.ndarray, np.ndarray | None, list[dt.date], list[str]]:
        """Build strictly causal per-stock sequences `(N, seq_len, F)` using ONLY dates <= t."""
        n_features = len(feature_cols)
        if not target_dates or panel_df.height == 0:
            empty_x = np.empty((0, self.seq_len, n_features), dtype=np.float32)
            empty_y = np.empty((0,), dtype=np.float32) if label_col is not None else None
            return empty_x, empty_y, [], []

        max_target_date = max(target_dates)
        select_cols = ["date", "code", *feature_cols]
        if label_col is not None and label_col in panel_df.columns:
            select_cols.append(label_col)

        # Restrict panel strictly to <= max_target_date and sort deterministically by (code, date)
        sub = (
            panel_df.filter(pl.col("date") <= max_target_date)
            .select(select_cols)
            .sort(["code", "date"])
        )
        if sub.height == 0:
            empty_x = np.empty((0, self.seq_len, n_features), dtype=np.float32)
            empty_y = np.empty((0,), dtype=np.float32) if label_col is not None else None
            return empty_x, empty_y, [], []

        dates_list: list[dt.date] = sub["date"].to_list()
        codes_list: list[str] = sub["code"].to_list()
        X_raw = sub.select(list(feature_cols)).to_numpy()
        X_norm = self._normalize_features(X_raw)

        has_label = label_col is not None and label_col in sub.columns
        y_all = (
            sub[label_col].to_numpy().astype(np.float64, copy=False) if has_label else None
        )

        # Identify contiguous slices per stock (already sorted by code, date)
        n_rows = len(codes_list)
        boundaries: list[tuple[int, int]] = []
        start = 0
        for i in range(1, n_rows):
            if codes_list[i] != codes_list[start]:
                boundaries.append((start, i))
                start = i
        boundaries.append((start, n_rows))

        seq_chunks: list[np.ndarray] = []
        y_chunks: list[np.ndarray] = []
        out_dates: list[dt.date] = []
        out_codes: list[str] = []
        L = self.seq_len

        for s, e in boundaries:
            stock_dates = dates_list[s:e]
            stock_code = codes_list[s]
            T = e - s

            selected_k: list[int] = []
            for k, d in enumerate(stock_dates):
                if d not in target_dates:
                    continue
                if require_label and y_all is not None and not np.isfinite(y_all[s + k]):
                    continue
                selected_k.append(k)

            if not selected_k:
                continue

            # Left-pad with zeros (= training mean after z-score); window k uses strictly <= k
            padded = np.zeros((L - 1 + T, n_features), dtype=np.float32)
            padded[L - 1 :, :] = X_norm[s:e, :]

            if L == 1:
                windows = X_norm[s:e, :][:, np.newaxis, :]
            else:
                # sliding_window_view on axis=0 -> shape (T, F, L) -> transpose to (T, L, F)
                windows = np.transpose(
                    sliding_window_view(padded, window_shape=L, axis=0),
                    (0, 2, 1),
                )

            sel_arr = np.asarray(selected_k, dtype=np.intp)
            seq_chunks.append(np.ascontiguousarray(windows[sel_arr], dtype=np.float32))
            if y_all is not None:
                y_chunks.append(y_all[s + sel_arr].astype(np.float32, copy=False))
            for k in selected_k:
                out_dates.append(stock_dates[k])
                out_codes.append(stock_code)

        if not seq_chunks:
            empty_x = np.empty((0, L, n_features), dtype=np.float32)
            empty_y = np.empty((0,), dtype=np.float32) if has_label else None
            return empty_x, empty_y, [], []

        X_seq = np.concatenate(seq_chunks, axis=0)
        y_seq = np.concatenate(y_chunks, axis=0) if has_label else None
        return X_seq, y_seq, out_dates, out_codes

    def _predict_sequences(self, X_seq: np.ndarray) -> np.ndarray:
        """Run batched inference on prebuilt sequence array."""
        assert self.model_ is not None
        if len(X_seq) == 0:
            return np.empty(0, dtype=np.float64)
        self.model_.eval()
        preds: list[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(X_seq), self.batch_size):
                batch_x = torch.from_numpy(X_seq[i : i + self.batch_size]).to(self.device_)
                out = self.model_(batch_x).detach().cpu().numpy().astype(np.float64)
                preds.append(out)
        return np.concatenate(preds, axis=0)

    def fit_panel(
        self,
        panel_df: pl.DataFrame,
        feature_cols: Sequence[str],
        label_col: str,
        train_dates: Sequence[dt.date | dt.datetime | str],
        val_dates: Sequence[dt.date | dt.datetime | str],
    ) -> GRUAlphaModel:
        """Fit train-only normalizer and train GRU with validation early stopping."""
        _seed_everything(self.seed)

        tr_dates_set = {_normalize_date(d) for d in train_dates}
        va_dates_set = {_normalize_date(d) for d in val_dates}
        if not tr_dates_set:
            raise ValueError("train_dates must be non-empty.")

        # 1. Fit feature normalization STRICTLY on train_dates
        self._fit_normalizer(panel_df, feature_cols, tr_dates_set)

        # 2. Build strictly causal sequences for train (panel restricted to <= max(train_dates))
        max_tr_date = max(tr_dates_set)
        train_panel = panel_df.filter(pl.col("date") <= max_tr_date)
        X_tr, y_tr, _, _ = self._build_causal_sequences(
            train_panel,
            feature_cols=feature_cols,
            target_dates=tr_dates_set,
            label_col=label_col,
            require_label=True,
        )
        if y_tr is None or len(X_tr) == 0:
            raise ValueError("No valid training sequences available for GRUAlphaModel.")

        # 3. Build strictly causal sequences for validation
        if va_dates_set:
            X_va, y_va, va_out_dates, _ = self._build_causal_sequences(
                panel_df,
                feature_cols=feature_cols,
                target_dates=va_dates_set,
                label_col=label_col,
                require_label=True,
            )
        else:
            X_va = np.empty((0, self.seq_len, len(feature_cols)), dtype=np.float32)
            y_va = np.empty((0,), dtype=np.float32)
            va_out_dates = []

        # 4. Initialize deterministic PyTorch GRU model
        _seed_everything(self.seed)
        model = _GRUNet(
            input_dim=len(feature_cols),
            hidden_dim=self.hidden_dim,
            num_layers=self.num_layers,
            dropout=self.dropout,
        ).to(self.device_)
        self.model_ = model

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )
        criterion = nn.MSELoss()

        train_dataset = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr))
        loader_gen = torch.Generator()
        loader_gen.manual_seed(self.seed)
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            generator=loader_gen,
        )

        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        best_metric = -np.inf
        best_val_ic = float("nan")
        best_val_mse = float("inf")
        best_epoch = 0
        no_improve = 0
        self.history_ = []

        has_val = y_va is not None and len(X_va) > 0

        for epoch in range(1, self.max_epochs + 1):
            model.train()
            epoch_loss_sum = 0.0
            epoch_count = 0
            for bx, by in train_loader:
                bx = bx.to(self.device_)
                by = by.to(self.device_)
                optimizer.zero_grad()
                out = model(bx)
                loss = criterion(out, by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                bs = int(bx.shape[0])
                epoch_loss_sum += float(loss.item()) * bs
                epoch_count += bs

            train_mse = epoch_loss_sum / max(epoch_count, 1)

            if has_val and y_va is not None:
                val_preds = self._predict_sequences(X_va)
                y_va_f64 = y_va.astype(np.float64, copy=False)
                val_mse = float(np.mean((val_preds - y_va_f64) ** 2))
                val_ic = _mean_daily_rankic(val_preds, y_va_f64, va_out_dates)
                # Prefer validation RankIC when finite; fallback to negative MSE
                metric = val_ic if np.isfinite(val_ic) else -val_mse
            else:
                val_mse = train_mse
                val_ic = float("nan")
                metric = -train_mse

            self.history_.append(
                {
                    "epoch": float(epoch),
                    "train_mse": train_mse,
                    "val_mse": val_mse,
                    "val_ic": val_ic,
                }
            )

            if metric > best_metric + 1e-7:
                best_metric = metric
                best_val_ic = val_ic
                best_val_mse = val_mse
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if has_val and no_improve >= self.early_stopping_patience:
                    break

        model.load_state_dict({k: v.to(self.device_) for k, v in best_state.items()})
        model.eval()
        self.best_val_ic_ = float(best_val_ic)
        self.best_val_mse_ = float(best_val_mse)
        self.best_epoch_ = int(best_epoch)
        return self

    def predict_panel(
        self,
        panel_df: pl.DataFrame,
        feature_cols: Sequence[str],
        target_dates: Sequence[dt.date | dt.datetime | str],
    ) -> pl.DataFrame:
        """Predict alpha scores for `(date, code)` pairs in `target_dates` using causal sequences."""
        if self.model_ is None:
            raise RuntimeError("GRUAlphaModel must be fitted before calling predict_panel.")
        if list(feature_cols) != self.feature_cols_:
            raise ValueError(
                f"feature_cols mismatch: expected {self.feature_cols_}, got {list(feature_cols)}."
            )

        target_set = {_normalize_date(d) for d in target_dates}
        X_seq, _, out_dates, out_codes = self._build_causal_sequences(
            panel_df,
            feature_cols=feature_cols,
            target_dates=target_set,
            label_col=None,
            require_label=False,
        )

        if len(X_seq) == 0:
            return pl.DataFrame(
                schema={"date": pl.Date, "code": pl.Utf8, "pred": pl.Float64}
            )

        preds = self._predict_sequences(X_seq)
        return (
            pl.DataFrame(
                {
                    "date": out_dates,
                    "code": out_codes,
                    "pred": preds.tolist(),
                },
                schema={"date": pl.Date, "code": pl.Utf8, "pred": pl.Float64},
            )
            .sort(["date", "code"])
        )

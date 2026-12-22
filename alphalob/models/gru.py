"""Causal PyTorch GRU sequence alpha model with train-only normalization and CUDA support."""

from __future__ import annotations

import datetime as dt
import random
from collections.abc import Sequence

import numpy as np
import polars as pl
import torch
from torch import nn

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
        train_df = panel_df.filter(pl.col("date").is_in(sorted(train_dates_set)))
        if train_df.height == 0:
            raise ValueError("No training rows found for GRUAlphaModel normalizer fit.")

        n_features = len(feature_cols)
        impute = np.zeros(n_features, dtype=np.float64)
        mean = np.zeros(n_features, dtype=np.float64)
        std = np.ones(n_features, dtype=np.float64)

        # Process column-by-column so peak RAM stays O(N) instead of O(N * F)
        for j, col_name in enumerate(feature_cols):
            col = train_df[col_name].cast(pl.Float64).to_numpy().astype(np.float64, copy=True)
            finite_mask = np.isfinite(col)
            finite = col[finite_mask]
            imp_val = float(np.median(finite)) if finite.size > 0 else 0.0
            impute[j] = imp_val
            if not np.all(finite_mask):
                col[~finite_mask] = imp_val
            mean[j] = float(np.mean(col))
            col_std = float(np.std(col))
            std[j] = col_std if col_std >= 1e-12 else 1.0

        self.feature_cols_ = list(feature_cols)
        self.impute_values_ = impute
        self.mean_ = mean
        self.std_ = std
        self.n_train_norm_rows_ = int(train_df.height)

    def _normalize_features(self, X: np.ndarray) -> np.ndarray:
        """Apply frozen train-fitted imputation and z-score normalization."""
        if self.impute_values_ is None or self.mean_ is None or self.std_ is None:
            raise RuntimeError("Normalizer not fitted.")
        out = np.empty(X.shape, dtype=np.float32)
        for j in range(X.shape[1]):
            col = X[:, j].astype(np.float64, copy=True)
            bad = ~np.isfinite(col)
            if np.any(bad):
                col[bad] = self.impute_values_[j]
            col -= self.mean_[j]
            col /= self.std_[j]
            out[:, j] = col.astype(np.float32, copy=False)
        return out

    def _build_causal_sequence_index(
        self,
        panel_df: pl.DataFrame,
        feature_cols: Sequence[str],
        target_dates: set[dt.date],
        label_col: str | None = None,
        require_label: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, list[dt.date], list[str]]:
        """Build a compact 2D zero-padded array `flat_x` and 1D sample `end_indices`.

        Avoids materializing a full `(N_samples, seq_len, n_features)` 3D tensor in RAM.
        Each stock's normalized rows are preceded by `seq_len - 1` zero-padding rows so
        that sliding windows gathered via:
            `offsets = np.arange(-seq_len + 1, 1, dtype=np.int64)`
            `batch_windows = flat_x[batch_end_idx[:, None] + offsets[None, :]]`
        NEVER bleed across stock boundaries and use strictly causal dates `<= t`.
        """
        if self.impute_values_ is None or self.mean_ is None or self.std_ is None:
            raise RuntimeError("Normalizer not fitted.")

        n_features = len(feature_cols)
        if not target_dates or panel_df.height == 0:
            empty_flat = np.empty((0, n_features), dtype=np.float32)
            empty_idx = np.empty((0,), dtype=np.int64)
            empty_y = np.empty((0,), dtype=np.float32) if label_col is not None else None
            return empty_flat, empty_idx, empty_y, [], []

        max_target_date = max(target_dates)
        select_cols = ["date", "code", *feature_cols]
        has_label = label_col is not None and label_col in panel_df.columns
        if has_label and label_col not in select_cols:
            select_cols.append(label_col)

        # Restrict panel strictly to <= max_target_date and sort deterministically by (code, date)
        sub = (
            panel_df.filter(pl.col("date") <= max_target_date)
            .select(select_cols)
            .sort(["code", "date"])
        )
        if sub.height == 0:
            empty_flat = np.empty((0, n_features), dtype=np.float32)
            empty_idx = np.empty((0,), dtype=np.int64)
            empty_y = np.empty((0,), dtype=np.float32) if label_col is not None else None
            return empty_flat, empty_idx, empty_y, [], []

        in_target = sub["date"].is_in(sorted(target_dates)).to_numpy()
        y_all = (
            sub[label_col].cast(pl.Float64).to_numpy().astype(np.float64, copy=False)
            if has_label and label_col is not None
            else None
        )
        if require_label and y_all is not None:
            sel_mask = in_target & np.isfinite(y_all)
        else:
            sel_mask = in_target

        sel_positions = np.flatnonzero(sel_mask).astype(np.int64, copy=False)
        if sel_positions.size == 0:
            empty_flat = np.empty((0, n_features), dtype=np.float32)
            empty_idx = np.empty((0,), dtype=np.int64)
            empty_y = np.empty((0,), dtype=np.float32) if has_label else None
            return empty_flat, empty_idx, empty_y, [], []

        # Contiguous stock boundaries via Polars run-length encoding (sorted by code, date)
        code_rle = sub["code"].rle()
        lengths = code_rle.struct.field("len").to_numpy().astype(np.int64)
        starts = np.empty_like(lengths)
        starts[0] = 0
        if lengths.size > 1:
            np.cumsum(lengths[:-1], out=starts[1:])
        ends = starts + lengths

        sel_lo = np.searchsorted(sel_positions, starts, side="left")
        sel_hi = np.searchsorted(sel_positions, ends, side="left")

        pad = self.seq_len - 1
        end_idx_chunks: list[np.ndarray] = []
        copy_spans: list[tuple[int, int, int, int]] = []
        base = 0

        for m in range(len(starts)):
            lo = int(sel_lo[m])
            hi = int(sel_hi[m])
            if lo == hi:
                continue
            s_pos = sel_positions[lo:hi]
            first_sel = int(s_pos[0])
            last_sel = int(s_pos[-1])
            # Keep only the exact causal lookback needed for this stock's selected rows
            win_start = max(int(starts[m]), first_sel - pad)
            win_end = last_sel + 1
            chunk_len = win_end - win_start

            dest_start = base + pad
            dest_end = dest_start + chunk_len
            copy_spans.append((win_start, win_end, dest_start, dest_end))
            end_idx_chunks.append(dest_start + (s_pos - win_start))
            base = dest_end

        total_flat_rows = base
        flat_x = np.zeros((total_flat_rows, n_features), dtype=np.float32)

        # Normalize & populate flat_x column-by-column so peak temp RAM is O(N_rows)
        for j, col_name in enumerate(feature_cols):
            col = sub[col_name].cast(pl.Float64).to_numpy().astype(np.float64, copy=True)
            bad = ~np.isfinite(col)
            if np.any(bad):
                col[bad] = self.impute_values_[j]
            col -= self.mean_[j]
            col /= self.std_[j]
            col_f32 = col.astype(np.float32, copy=False)
            for s0, s1, d0, d1 in copy_spans:
                flat_x[d0:d1, j] = col_f32[s0:s1]

        end_indices = np.concatenate(end_idx_chunks, axis=0).astype(np.int64, copy=False)
        y_seq = (
            y_all[sel_positions].astype(np.float32, copy=False)
            if (has_label and y_all is not None)
            else None
        )
        sel_meta = sub.select(["date", "code"]).filter(pl.Series(sel_mask))
        out_dates: list[dt.date] = sel_meta["date"].to_list()
        out_codes: list[str] = sel_meta["code"].to_list()
        return flat_x, end_indices, y_seq, out_dates, out_codes

    def _build_causal_sequences(
        self,
        panel_df: pl.DataFrame,
        feature_cols: Sequence[str],
        target_dates: set[dt.date],
        label_col: str | None = None,
        require_label: bool = False,
    ) -> tuple[np.ndarray, np.ndarray | None, list[dt.date], list[str]]:
        """Materialize causal `(N, seq_len, F)` windows from the compact 2D sequence index.

        Note: `fit_panel` and `predict_panel` do NOT call this method; they gather one
        mini-batch at a time from `_build_causal_sequence_index` to avoid full 3D RAM
        explosion. Retained for small-scale diagnostics and compatibility tests.
        """
        flat_x, end_indices, y_seq, out_dates, out_codes = self._build_causal_sequence_index(
            panel_df,
            feature_cols=feature_cols,
            target_dates=target_dates,
            label_col=label_col,
            require_label=require_label,
        )
        n_features = len(feature_cols)
        if len(end_indices) == 0:
            empty_x = np.empty((0, self.seq_len, n_features), dtype=np.float32)
            return empty_x, y_seq, out_dates, out_codes
        offsets = np.arange(-self.seq_len + 1, 1, dtype=np.int64)
        X_seq = np.ascontiguousarray(
            flat_x[end_indices[:, None] + offsets[None, :]],
            dtype=np.float32,
        )
        return X_seq, y_seq, out_dates, out_codes

    def _predict_from_index(
        self,
        flat_x: np.ndarray,
        end_indices: np.ndarray,
    ) -> np.ndarray:
        """Run batched inference gathering only one `(B, seq_len, F)` mini-batch at a time."""
        assert self.model_ is not None
        n_samples = len(end_indices)
        if n_samples == 0:
            return np.empty(0, dtype=np.float64)
        offsets = np.arange(-self.seq_len + 1, 1, dtype=np.int64)
        self.model_.eval()
        preds: list[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, n_samples, self.batch_size):
                batch_end = end_indices[i : i + self.batch_size]
                batch_win = flat_x[batch_end[:, None] + offsets[None, :]]
                batch_x = torch.from_numpy(batch_win).to(self.device_)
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

        # 2. Build compact 2D causal index for train (panel restricted to <= max(train_dates))
        max_tr_date = max(tr_dates_set)
        train_panel = panel_df.filter(pl.col("date") <= max_tr_date)
        tr_flat_x, tr_end_indices, y_tr, _, _ = self._build_causal_sequence_index(
            train_panel,
            feature_cols=feature_cols,
            target_dates=tr_dates_set,
            label_col=label_col,
            require_label=True,
        )
        if y_tr is None or len(tr_end_indices) == 0:
            raise ValueError("No valid training sequences available for GRUAlphaModel.")

        # 3. Build compact 2D causal index for validation
        if va_dates_set:
            va_flat_x, va_end_indices, y_va, va_out_dates, _ = self._build_causal_sequence_index(
                panel_df,
                feature_cols=feature_cols,
                target_dates=va_dates_set,
                label_col=label_col,
                require_label=True,
            )
        else:
            va_flat_x = np.empty((0, len(feature_cols)), dtype=np.float32)
            va_end_indices = np.empty((0,), dtype=np.int64)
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

        n_train = len(tr_end_indices)
        offsets = np.arange(-self.seq_len + 1, 1, dtype=np.int64)
        loader_gen = torch.Generator()
        loader_gen.manual_seed(self.seed)

        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        best_metric = -np.inf
        best_val_ic = float("nan")
        best_val_mse = float("inf")
        best_epoch = 0
        no_improve = 0
        self.history_ = []

        has_val = y_va is not None and len(va_end_indices) > 0

        for epoch in range(1, self.max_epochs + 1):
            model.train()
            perm = torch.randperm(n_train, generator=loader_gen).numpy()
            epoch_loss_sum = 0.0
            epoch_count = 0
            for start_i in range(0, n_train, self.batch_size):
                batch_pos = perm[start_i : start_i + self.batch_size]
                batch_end = tr_end_indices[batch_pos]
                batch_win = tr_flat_x[batch_end[:, None] + offsets[None, :]]
                bx = torch.from_numpy(batch_win).to(self.device_)
                by = torch.from_numpy(y_tr[batch_pos]).to(self.device_)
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
                val_preds = self._predict_from_index(va_flat_x, va_end_indices)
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
        flat_x, end_indices, _, out_dates, out_codes = self._build_causal_sequence_index(
            panel_df,
            feature_cols=feature_cols,
            target_dates=target_set,
            label_col=None,
            require_label=False,
        )

        if len(end_indices) == 0:
            return pl.DataFrame(
                schema={"date": pl.Date, "code": pl.Utf8, "pred": pl.Float64}
            )

        preds = self._predict_from_index(flat_x, end_indices)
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

"""Synergistic orthogonal alpha factor pool for AlphaGen RL mining.

Maintains up to `capacity` orthogonal mined expressions with:
- Strict `n_trials` tracking (incremented on EVERY evaluated candidate, never reset).
- Strictly causal per-row (`t`-only) cross-sectional standardization.
- Orthogonal deduplication (`max_abs_corr <= max_corr_threshold`, default 0.70).
- Synergistic Ridge-weighted pool RankIC (`delta_ic = new_pool_ic - old_pool_ic`).
- Hard test-period lock (`PermissionError` on `split="test"` unless `allow_test=True`).
- Holm-Bonferroni multiple-testing adjustment and Deflated Sharpe Ratio (DSR).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl
import torch

from alphalob.factors.ops import panel_tensors_to_polars, polars_to_panel_tensors
from alphalob.mining.rl_env import evaluate_rpn_tokens
from alphalob.mining.stats import (
    compute_tensor_rankic,
    deflated_sharpe_ratio,
    holm_bonferroni_adjust,
)

__all__ = [
    "MinedFactor",
    "AlphaFactorPool",
    "cross_sectional_standardize_tensor",
]

_EPS: float = 1e-12
_CLIP_ABS: float = 1e12


def cross_sectional_standardize_tensor(
    x: torch.Tensor,
    min_valid: int = 2,
) -> torch.Tensor:
    """Strictly per-row (`t` only, zero look-ahead) cross-sectional z-score.

    Non-finite entries (`NaN`, `±inf`) are excluded from per-row mean/std and
    returned as `NaN`. Rows with fewer than `min_valid` finite observations or
    near-zero standard deviation (`<= 1e-12`) are returned as `NaN`.
    """
    if x.ndim != 2:
        raise ValueError(f"Expected 2D panel tensor `(T, N)`, got shape {tuple(x.shape)}.")
    T, N = x.shape
    if T == 0 or N == 0:
        return x.clone()

    with torch.no_grad():
        x64 = x.detach().to(torch.float64)
        valid = torch.isfinite(x64)
        # Guard astronomical finite values from squaring to +inf in variance
        x_safe = torch.where(valid, x64.clamp(-_CLIP_ABS, _CLIP_ABS), torch.zeros_like(x64))
        count = valid.sum(dim=1, keepdim=True)
        cnt_f = count.clamp(min=1).to(torch.float64)

        mean = x_safe.sum(dim=1, keepdim=True) / cnt_f
        diff = torch.where(valid, x_safe - mean, torch.zeros_like(x_safe))
        var = (diff * diff).sum(dim=1, keepdim=True) / (count - 1).clamp(min=1).to(torch.float64)
        std = torch.sqrt(var.clamp(min=0.0))

        row_ok = (count >= min_valid) & (std > _EPS)
        z = diff / std.clamp(min=_EPS)
        nan_mat = torch.full_like(x64, float("nan"))
        out64 = torch.where(valid & row_ok, z, nan_mat)
        return out64.to(dtype=x.dtype)


def _mean_daily_abs_corr(
    a: torch.Tensor,
    b: torch.Tensor,
    min_valid: int = 5,
) -> float:
    """Average daily cross-sectional absolute Pearson correlation `mean_t(|corr_t(a, b)|)`."""
    with torch.no_grad():
        a64 = a.detach().to(torch.float64)
        b64 = b.detach().to(device=a64.device, dtype=torch.float64)
        valid = torch.isfinite(a64) & torch.isfinite(b64)
        cnt = valid.sum(dim=1)
        cnt_f = cnt.clamp(min=1).to(torch.float64).unsqueeze(1)

        ax = torch.where(valid, a64, torch.zeros_like(a64))
        bx = torch.where(valid, b64, torch.zeros_like(b64))
        ma = ax.sum(dim=1, keepdim=True) / cnt_f
        mb = bx.sum(dim=1, keepdim=True) / cnt_f
        da = torch.where(valid, a64 - ma, torch.zeros_like(a64))
        db = torch.where(valid, b64 - mb, torch.zeros_like(b64))

        cov = (da * db).sum(dim=1)
        va = (da * da).sum(dim=1)
        vb = (db * db).sum(dim=1)
        denom = torch.sqrt((va * vb).clamp(min=0.0))

        ok = (cnt >= min_valid) & (denom > _EPS)
        if not bool(ok.any()):
            return 0.0
        corr = (cov[ok] / denom[ok]).clamp(-1.0, 1.0)
        return float(corr.abs().mean().item())


def _combine_standardized_tensors(
    factor_tensors: Sequence[torch.Tensor],
    weights: Sequence[float] | np.ndarray,
) -> torch.Tensor:
    """Weighted sum of standardized `(T, N)` factor tensors (NaN-safe)."""
    if len(factor_tensors) != len(weights):
        raise ValueError("factor_tensors and weights length mismatch.")
    if not factor_tensors:
        raise ValueError("Cannot combine empty factor_tensors.")

    with torch.no_grad():
        ref = factor_tensors[0]
        device = ref.device
        T, N = ref.shape
        acc = torch.zeros((T, N), device=device, dtype=torch.float64)
        any_valid = torch.zeros((T, N), device=device, dtype=torch.bool)
        for ten, w in zip(factor_tensors, weights, strict=True):
            t64 = ten.detach().to(device=device, dtype=torch.float64)
            v = torch.isfinite(t64)
            any_valid = any_valid | v
            acc = acc + float(w) * torch.where(v, t64, torch.zeros_like(t64))
        nan_mat = torch.full((T, N), float("nan"), device=device, dtype=torch.float64)
        return torch.where(any_valid, acc, nan_mat)


@dataclass
class MinedFactor:
    """Metadata and statistics for a single factor in `AlphaFactorPool`."""

    expr_rpn: tuple[str, ...]
    expr_str: str
    train_ic: float
    train_icir: float
    val_ic: float | None = None
    val_icir: float | None = None
    test_ic: float | None = None
    max_pool_corr: float = 0.0
    raw_p_val: float = 1.0
    holm_p_val: float = 1.0
    weight: float = 0.0
    test_icir: float | None = None


class AlphaFactorPool:
    """Synergistic orthogonal factor pool with strict multiple-testing accounting."""

    def __init__(
        self,
        capacity: int = 12,
        max_corr_threshold: float = 0.70,
        ridge_alpha: float = 1.0,
        min_valid: int = 5,
    ) -> None:
        if capacity < 1:
            raise ValueError(f"capacity must be >= 1, got {capacity}.")
        if not (0.0 < max_corr_threshold <= 1.0):
            raise ValueError(f"max_corr_threshold must be in (0, 1], got {max_corr_threshold}.")
        if ridge_alpha < 0.0:
            raise ValueError(f"ridge_alpha must be >= 0, got {ridge_alpha}.")

        self.capacity: int = int(capacity)
        self.max_corr_threshold: float = float(max_corr_threshold)
        self.ridge_alpha: float = float(ridge_alpha)
        self.min_valid: int = int(min_valid)

        # Monotonically incremented on EVERY candidate expression evaluated (NEVER reset)
        self.n_trials: int = 0
        self.factors: list[MinedFactor] = []

        self._factor_tensors: list[torch.Tensor] = []
        self._train_label_raw: torch.Tensor | None = None
        self._train_label_std: torch.Tensor | None = None
        self._pool_train_ic: float = 0.0
        self._pool_train_daily_ic: np.ndarray = np.empty(0, dtype=np.float64)

    @property
    def pool_train_ic(self) -> float:
        """Current combined pool RankIC on the training panel."""
        return self._pool_train_ic

    def __len__(self) -> int:
        return len(self.factors)

    def _ensure_train_label(self, label_tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            self._train_label_raw is None
            or self._train_label_raw.shape != label_tensor.shape
            or self._train_label_raw.device != label_tensor.device
            or self._train_label_raw.data_ptr() != label_tensor.data_ptr()
        ):
            self._train_label_raw = label_tensor.detach()
            self._train_label_std = cross_sectional_standardize_tensor(
                self._train_label_raw, min_valid=2
            )
        assert self._train_label_std is not None
        return self._train_label_raw, self._train_label_std

    def _fit_ridge_weights(
        self,
        factor_tensors: Sequence[torch.Tensor],
        label_std: torch.Tensor,
        label_raw: torch.Tensor,
    ) -> tuple[np.ndarray, float, np.ndarray]:
        """Fit Ridge weights aligning standardized factors to standardized label; return (w, pool_ic, daily_ic)."""
        k = len(factor_tensors)
        if k == 0:
            return np.empty(0, dtype=np.float64), 0.0, np.empty(0, dtype=np.float64)

        with torch.no_grad():
            device = label_std.device
            y64 = label_std.to(device=device, dtype=torch.float64)
            y_valid = torch.isfinite(y64)
            n_obs = int(y_valid.sum().item())
            if n_obs < self.min_valid:
                w_zero = np.zeros(k, dtype=np.float64)
                return w_zero, 0.0, np.full(label_raw.shape[0], np.nan, dtype=np.float64)

            y_vec = y64[y_valid]  # (M,)
            cols: list[torch.Tensor] = []
            for ten in factor_tensors:
                t64 = ten.detach().to(device=device, dtype=torch.float64)
                col = t64[y_valid]
                col = torch.where(torch.isfinite(col), col, torch.zeros_like(col))
                cols.append(col)
            X = torch.stack(cols, dim=1)  # (M, k)

            xtx = X.T @ X
            xty = X.T @ y_vec
            reg = max(self.ridge_alpha, 1e-8) * torch.eye(k, device=device, dtype=torch.float64)
            w_t = torch.linalg.solve(xtx + reg, xty)
            w = w_t.cpu().numpy().astype(np.float64, copy=False)

        l1 = float(np.sum(np.abs(w)))
        if not np.isfinite(l1) or l1 <= _EPS:
            w = np.zeros(k, dtype=np.float64)
            return w, 0.0, np.full(label_raw.shape[0], np.nan, dtype=np.float64)

        w = w / l1
        combined = _combine_standardized_tensors(factor_tensors, w)
        st = compute_tensor_rankic(combined, label_raw, min_valid=self.min_valid)
        return w, float(st["mean_ic"]), st["daily_ic"]

    def _refresh_pool_correlations(self) -> None:
        """Recompute exact `max_pool_corr` for every factor currently in the pool."""
        k = len(self.factors)
        if k <= 1:
            for fac in self.factors:
                fac.max_pool_corr = 0.0
            return
        max_corrs = [0.0] * k
        for i in range(k):
            for j in range(i + 1, k):
                c = _mean_daily_abs_corr(
                    self._factor_tensors[i],
                    self._factor_tensors[j],
                    min_valid=self.min_valid,
                )
                if c > max_corrs[i]:
                    max_corrs[i] = c
                if c > max_corrs[j]:
                    max_corrs[j] = c
        for fac, mc in zip(self.factors, max_corrs, strict=True):
            fac.max_pool_corr = float(mc)

    def refresh_holm_pvalues(self) -> None:
        """Recompute Holm-Bonferroni adjusted p-values for all pool factors using `self.n_trials`."""
        if not self.factors:
            return
        raw_ps = [f.raw_p_val for f in self.factors]
        total_trials = max(self.n_trials, len(self.factors))
        adj = holm_bonferroni_adjust(raw_ps, n_total_trials=total_trials)
        for fac, hp in zip(self.factors, adj, strict=True):
            fac.holm_p_val = float(hp)

    def try_add(
        self,
        expr_rpn: Sequence[str],
        expr_str: str,
        factor_tensor: torch.Tensor,
        label_tensor: torch.Tensor,
    ) -> dict[str, Any]:
        """Evaluate one candidate expression and attempt to add it to the synergistic pool.

        ALWAYS increments `self.n_trials` by 1 regardless of acceptance or rejection.

        Returns
        -------
        dict[str, Any]
            Keys: `accepted`, `reason`, `delta_ic`, `pool_ic`, `factor_ic`,
            `factor_icir`, `max_corr`, `n_trials`.
        """
        self.n_trials += 1
        rpn_tuple = tuple(expr_rpn)
        label_raw, label_std = self._ensure_train_label(label_tensor)

        # 1. Duplicate expression check
        if any(f.expr_rpn == rpn_tuple for f in self.factors):
            self.refresh_holm_pvalues()
            return {
                "accepted": False,
                "reason": "duplicate",
                "delta_ic": 0.0,
                "pool_ic": self._pool_train_ic,
                "factor_ic": 0.0,
                "factor_icir": 0.0,
                "max_corr": 1.0,
                "n_trials": self.n_trials,
            }

        # 2. Strictly per-row cross-sectional standardization & validity check
        cand_raw = factor_tensor.detach().to(device=label_raw.device)
        cand_std = cross_sectional_standardize_tensor(cand_raw, min_valid=2)
        cand_stats = compute_tensor_rankic(cand_std, label_raw, min_valid=self.min_valid)
        if cand_stats["n_days"] < 2 or not np.isfinite(cand_stats["mean_ic"]):
            self.refresh_holm_pvalues()
            return {
                "accepted": False,
                "reason": "invalid_or_constant",
                "delta_ic": 0.0,
                "pool_ic": self._pool_train_ic,
                "factor_ic": 0.0,
                "factor_icir": 0.0,
                "max_corr": 0.0,
                "n_trials": self.n_trials,
            }

        # 3. Orthogonal deduplication against every existing factor in pool
        max_corr = 0.0
        for existing_t in self._factor_tensors:
            c = _mean_daily_abs_corr(cand_std, existing_t, min_valid=self.min_valid)
            if c > max_corr:
                max_corr = c
            if max_corr > self.max_corr_threshold:
                break

        if max_corr > self.max_corr_threshold:
            self.refresh_holm_pvalues()
            return {
                "accepted": False,
                "reason": "high_correlation",
                "delta_ic": 0.0,
                "pool_ic": self._pool_train_ic,
                "factor_ic": float(cand_stats["mean_ic"]),
                "factor_icir": float(cand_stats["icir"]),
                "max_corr": float(max_corr),
                "n_trials": self.n_trials,
            }

        old_pool_ic = self._pool_train_ic

        # 4. Synergistic pool IC via Ridge linear combination
        if len(self.factors) < self.capacity:
            trial_tensors = [*self._factor_tensors, cand_std]
            weights, new_pool_ic, new_daily_ic = self._fit_ridge_weights(
                trial_tensors, label_std, label_raw
            )
            delta_ic = float(new_pool_ic - old_pool_ic)
            if delta_ic > 0.0:
                new_fac = MinedFactor(
                    expr_rpn=rpn_tuple,
                    expr_str=expr_str,
                    train_ic=float(cand_stats["mean_ic"]),
                    train_icir=float(cand_stats["icir"]),
                    val_ic=None,
                    val_icir=None,
                    test_ic=None,
                    max_pool_corr=float(max_corr),
                    raw_p_val=float(cand_stats["p_val"]),
                    holm_p_val=1.0,
                    weight=0.0,
                )
                self.factors.append(new_fac)
                self._factor_tensors.append(cand_std)
                for fac, w in zip(self.factors, weights, strict=True):
                    fac.weight = float(w)
                self._pool_train_ic = float(new_pool_ic)
                self._pool_train_daily_ic = new_daily_ic
                self._refresh_pool_correlations()
                self.refresh_holm_pvalues()
                return {
                    "accepted": True,
                    "reason": "added",
                    "delta_ic": delta_ic,
                    "pool_ic": self._pool_train_ic,
                    "factor_ic": float(cand_stats["mean_ic"]),
                    "factor_icir": float(cand_stats["icir"]),
                    "max_corr": float(max_corr),
                    "n_trials": self.n_trials,
                }

            self.refresh_holm_pvalues()
            return {
                "accepted": False,
                "reason": "no_ic_improvement",
                "delta_ic": delta_ic,
                "pool_ic": self._pool_train_ic,
                "factor_ic": float(cand_stats["mean_ic"]),
                "factor_icir": float(cand_stats["icir"]),
                "max_corr": float(max_corr),
                "n_trials": self.n_trials,
            }

        # Pool is at capacity: test replacing each member to maximize pool IC
        best_idx = -1
        best_ic = old_pool_ic
        best_weights: np.ndarray | None = None
        best_daily_ic: np.ndarray | None = None
        for idx in range(len(self.factors)):
            trial_tensors = [
                cand_std if j == idx else self._factor_tensors[j]
                for j in range(len(self.factors))
            ]
            w_try, ic_try, daily_try = self._fit_ridge_weights(trial_tensors, label_std, label_raw)
            if ic_try > best_ic:
                best_ic = ic_try
                best_idx = idx
                best_weights = w_try
                best_daily_ic = daily_try

        delta_ic = float(best_ic - old_pool_ic)
        if best_idx >= 0 and best_weights is not None and best_daily_ic is not None:
            # Recompute max correlation against the remaining factors after replacement
            rem_corrs = [
                _mean_daily_abs_corr(cand_std, self._factor_tensors[j], min_valid=self.min_valid)
                for j in range(len(self.factors))
                if j != best_idx
            ]
            eff_max_corr = max(rem_corrs) if rem_corrs else 0.0
            self.factors[best_idx] = MinedFactor(
                expr_rpn=rpn_tuple,
                expr_str=expr_str,
                train_ic=float(cand_stats["mean_ic"]),
                train_icir=float(cand_stats["icir"]),
                val_ic=None,
                val_icir=None,
                test_ic=None,
                max_pool_corr=float(eff_max_corr),
                raw_p_val=float(cand_stats["p_val"]),
                holm_p_val=1.0,
                weight=0.0,
            )
            self._factor_tensors[best_idx] = cand_std
            for fac, w in zip(self.factors, best_weights, strict=True):
                fac.weight = float(w)
            self._pool_train_ic = float(best_ic)
            self._pool_train_daily_ic = best_daily_ic
            self._refresh_pool_correlations()
            self.refresh_holm_pvalues()
            return {
                "accepted": True,
                "reason": "replaced",
                "replaced_idx": best_idx,
                "delta_ic": delta_ic,
                "pool_ic": self._pool_train_ic,
                "factor_ic": float(cand_stats["mean_ic"]),
                "factor_icir": float(cand_stats["icir"]),
                "max_corr": float(eff_max_corr),
                "n_trials": self.n_trials,
            }

        self.refresh_holm_pvalues()
        return {
            "accepted": False,
            "reason": "pool_full_no_improvement",
            "delta_ic": 0.0,
            "pool_ic": self._pool_train_ic,
            "factor_ic": float(cand_stats["mean_ic"]),
            "factor_icir": float(cand_stats["icir"]),
            "max_corr": float(max_corr),
            "n_trials": self.n_trials,
        }

    def get_train_combined_daily_ic(self) -> np.ndarray:
        """Return daily training RankIC array of the combined Ridge-weighted pool."""
        return self._pool_train_daily_ic.copy()

    def evaluate_on_split(
        self,
        feature_tensors: dict[str, torch.Tensor],
        label_tensor: torch.Tensor,
        split: str = "val",
        allow_test: bool = False,
        sr_benchmark: float = 0.0,
    ) -> dict[str, Any]:
        """Evaluate every pool factor and the frozen-weight combined pool on a split.

        Raises `PermissionError` if `split == "test"` and `allow_test` is False.
        Weights learned on the training split are strictly frozen during evaluation.
        """
        split_norm = split.strip().lower()
        if split_norm not in {"train", "val", "test"}:
            raise ValueError(f"Unsupported split {split!r}; expected 'train', 'val', or 'test'.")
        if split_norm == "test" and not allow_test:
            raise PermissionError(
                "Test-period lock active: evaluate_on_split(..., split='test') requires "
                "allow_test=True (reserved exclusively for scripts/final_eval.py)."
            )

        self.refresh_holm_pvalues()
        total_trials = max(1, self.n_trials, len(self.factors))

        if not self.factors:
            empty_daily = np.full(label_tensor.shape[0], np.nan, dtype=np.float64)
            return {
                "split": split_norm,
                "oos_mean_rankic": 0.0,
                "oos_std_rankic": 0.0,
                "oos_icir": 0.0,
                "oos_t_stat": 0.0,
                "oos_p_val": 1.0,
                "oos_n_days": 0,
                "oos_daily_ic": empty_daily,
                "dsr": deflated_sharpe_ratio(empty_daily, n_trials=total_trials, sr_benchmark=sr_benchmark),
                "n_factors": 0,
                "n_trials": self.n_trials,
                "factor_metrics": [],
                "holm_p_vals": [],
            }

        eval_tensors: list[torch.Tensor] = []
        raw_p_vals: list[float] = []
        factor_metrics: list[dict[str, Any]] = []

        for fac in self.factors:
            raw_t, _ = evaluate_rpn_tokens(fac.expr_rpn, feature_tensors)
            std_t = cross_sectional_standardize_tensor(raw_t, min_valid=2)
            st = compute_tensor_rankic(std_t, label_tensor, min_valid=self.min_valid)
            eval_tensors.append(std_t)
            raw_p_vals.append(float(st["p_val"]))

            if split_norm == "val":
                fac.val_ic = float(st["mean_ic"])
                fac.val_icir = float(st["icir"])
            elif split_norm == "test":
                fac.test_ic = float(st["mean_ic"])
                fac.test_icir = float(st["icir"])

            factor_metrics.append(
                {
                    "expr_str": fac.expr_str,
                    "expr_rpn": " ".join(fac.expr_rpn),
                    "weight": fac.weight,
                    "mean_ic": float(st["mean_ic"]),
                    "icir": float(st["icir"]),
                    "t_stat": float(st["t_stat"]),
                    "raw_p_val": float(st["p_val"]),
                    "n_days": int(st["n_days"]),
                }
            )

        holm_split = holm_bonferroni_adjust(raw_p_vals, n_total_trials=total_trials)
        for m_dict, hp in zip(factor_metrics, holm_split, strict=True):
            m_dict["holm_p_val"] = float(hp)

        frozen_weights = np.array([f.weight for f in self.factors], dtype=np.float64)
        combined = _combine_standardized_tensors(eval_tensors, frozen_weights)
        pool_stats = compute_tensor_rankic(combined, label_tensor, min_valid=self.min_valid)
        dsr = deflated_sharpe_ratio(
            pool_stats["daily_ic"],
            n_trials=total_trials,
            sr_benchmark=sr_benchmark,
        )

        return {
            "split": split_norm,
            "oos_mean_rankic": float(pool_stats["mean_ic"]),
            "oos_std_rankic": float(pool_stats["std_ic"]),
            "oos_icir": float(pool_stats["icir"]),
            "oos_t_stat": float(pool_stats["t_stat"]),
            "oos_p_val": float(pool_stats["p_val"]),
            "oos_n_days": int(pool_stats["n_days"]),
            "oos_daily_ic": pool_stats["daily_ic"],
            "dsr": dsr,
            "n_factors": len(self.factors),
            "n_trials": self.n_trials,
            "factor_metrics": factor_metrics,
            "holm_p_vals": [float(x) for x in holm_split],
        }

    def to_polars(self) -> pl.DataFrame:
        """Export the factor pool as a Polars DataFrame ready for `reports/factor_pool.parquet`."""
        self.refresh_holm_pvalues()
        schema: dict[str, pl.DataType] = {
            "expr_str": pl.Utf8,
            "expr_rpn": pl.Utf8,
            "train_rankic": pl.Float64,
            "train_icir": pl.Float64,
            "val_rankic": pl.Float64,
            "val_icir": pl.Float64,
            "test_rankic": pl.Float64,
            "max_pool_corr": pl.Float64,
            "raw_p_val": pl.Float64,
            "holm_p_val": pl.Float64,
            "n_trials": pl.Int64,
            "weight": pl.Float64,
        }
        if not self.factors:
            return pl.DataFrame(schema=schema)

        rows = [
            {
                "expr_str": f.expr_str,
                "expr_rpn": " ".join(f.expr_rpn),
                "train_rankic": float(f.train_ic),
                "train_icir": float(f.train_icir),
                "val_rankic": None if f.val_ic is None else float(f.val_ic),
                "val_icir": None if f.val_icir is None else float(f.val_icir),
                "test_rankic": None if f.test_ic is None else float(f.test_ic),
                "max_pool_corr": float(f.max_pool_corr),
                "raw_p_val": float(f.raw_p_val),
                "holm_p_val": float(f.holm_p_val),
                "n_trials": int(self.n_trials),
                "weight": float(f.weight),
            }
            for f in self.factors
        ]
        return pl.DataFrame(rows, schema=schema)

    def compute_pool_features_polars(
        self,
        panel_df: pl.DataFrame,
        base_feature_cols: Sequence[str],
        device: str = "cpu",
    ) -> pl.DataFrame:
        """Evaluate all mined factors strictly causally on a Polars panel DataFrame.

        Returns a DataFrame aligned on `(date, code)` with columns
        `["date", "code", "rl_factor_0", ..., f"rl_factor_{k-1}"]`.
        """
        missing = [c for c in ["date", "code", *base_feature_cols] if c not in panel_df.columns]
        if missing:
            raise ValueError(f"Missing required columns in panel_df: {missing}.")

        keys_df = panel_df.select(["date", "code"])
        if not self.factors or panel_df.height == 0:
            if not self.factors:
                return keys_df
            return keys_df.with_columns(
                [pl.lit(None, dtype=pl.Float64).alias(f"rl_factor_{i}") for i in range(len(self.factors))]
            )

        feature_tensors, dates, codes = polars_to_panel_tensors(
            panel_df,
            list(base_feature_cols),
            device=device,
            dtype=torch.float32,
        )

        out_tensors: dict[str, torch.Tensor] = {}
        for i, fac in enumerate(self.factors):
            raw_t, _ = evaluate_rpn_tokens(fac.expr_rpn, feature_tensors)
            std_t = cross_sectional_standardize_tensor(raw_t, min_valid=2)
            out_tensors[f"rl_factor_{i}"] = std_t

        full_df = panel_tensors_to_polars(out_tensors, dates=dates, codes=codes, nan_to_null=True)
        return keys_df.join(full_df, on=["date", "code"], how="left")

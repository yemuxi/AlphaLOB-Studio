"""Statistical evaluation and multiple-testing correction for RL alpha mining.

Provides:
- `compute_tensor_rankic`: vectorized daily cross-sectional Spearman RankIC on
  `(T, N)` PyTorch tensors (NaN-safe, tie-averaged, constant-row safe).
- `holm_bonferroni_adjust`: strict Holm-Bonferroni step-down p-value adjustment
  accounting for ALL `n_total_trials >= len(p_values)` evaluated candidates.
- `deflated_sharpe_ratio`: Bailey & López de Prado (2014) Deflated Sharpe Ratio
  with Euler-Mascheroni expected max Sharpe and skewness/kurtosis-adjusted SE.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy import stats as scipy_stats
import torch

__all__ = [
    "compute_tensor_rankic",
    "holm_bonferroni_adjust",
    "deflated_sharpe_ratio",
]

_EPS: float = 1e-12
_EULER_GAMMA: float = float(np.euler_gamma)


def _rowwise_tie_avg_rank(x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Compute per-row 0-based tie-averaged ranks over `valid` entries only."""
    T, N = x.shape
    device = x.device
    dtype = torch.float64

    x64 = x.to(dtype)
    count = valid.sum(dim=1, keepdim=True).to(dtype)
    pos = torch.arange(N, device=device, dtype=dtype).unsqueeze(0).expand(T, N)
    inf_val = torch.full((T, N), float("inf"), device=device, dtype=dtype)

    x_asc = torch.where(valid, x64, inf_val)
    order_asc = torch.argsort(x_asc, dim=1, descending=False, stable=True)
    r_asc = torch.empty((T, N), device=device, dtype=dtype)
    r_asc.scatter_(1, order_asc, pos)

    x_desc = torch.where(valid, -x64 + 0.0, inf_val)
    order_desc = torch.argsort(x_desc, dim=1, descending=False, stable=True)
    r_desc = torch.empty((T, N), device=device, dtype=dtype)
    r_desc.scatter_(1, order_desc, pos)

    avg_rank = 0.5 * (r_asc + (count - 1.0 - r_desc))
    return torch.where(valid, avg_rank, torch.zeros((T, N), device=device, dtype=dtype))


def compute_tensor_rankic(
    pred: torch.Tensor,
    label: torch.Tensor,
    min_valid: int = 5,
) -> dict[str, Any]:
    """Compute daily cross-sectional Spearman RankIC across each row `t` of `(T, N)` tensors.

    Parameters
    ----------
    pred : torch.Tensor
        2D panel tensor `(T, N)` of factor / prediction values.
    label : torch.Tensor
        2D panel tensor `(T, N)` of forward-return labels.
    min_valid : int, default 5
        Minimum number of jointly finite cross-sectional observations required
        for a day `t` to be included.

    Returns
    -------
    dict[str, Any]
        Keys: `mean_ic`, `std_ic`, `icir`, `t_stat`, `p_val`, `n_days`, `daily_ic`.
        `daily_ic` is a `float64` NumPy array of length `T` with `np.nan` on
        days that have fewer than `min_valid` jointly finite entries or a
        constant cross-section in either `pred` or `label`.
    """
    if pred.ndim != 2 or label.ndim != 2:
        raise ValueError(
            f"Expected 2D tensors `(T, N)`, got pred={tuple(pred.shape)}, label={tuple(label.shape)}."
        )
    if pred.shape != label.shape:
        raise ValueError(
            f"Shape mismatch: pred={tuple(pred.shape)} vs label={tuple(label.shape)}."
        )
    if min_valid < 2:
        raise ValueError(f"min_valid must be >= 2, got {min_valid}.")

    T, N = pred.shape
    if T == 0 or N < min_valid:
        return {
            "mean_ic": 0.0,
            "std_ic": 0.0,
            "icir": 0.0,
            "t_stat": 0.0,
            "p_val": 1.0,
            "n_days": 0,
            "daily_ic": np.full(T, np.nan, dtype=np.float64),
        }

    with torch.no_grad():
        pred_t = pred.detach()
        label_t = label.detach().to(device=pred_t.device)

        valid = torch.isfinite(pred_t) & torch.isfinite(label_t)
        count = valid.sum(dim=1)

        rx = _rowwise_tie_avg_rank(pred_t, valid)
        ry = _rowwise_tie_avg_rank(label_t, valid)

        cnt_f = count.clamp(min=1).to(torch.float64).unsqueeze(1)
        mx = rx.sum(dim=1, keepdim=True) / cnt_f
        my = ry.sum(dim=1, keepdim=True) / cnt_f

        dx = torch.where(valid, rx - mx, torch.zeros_like(rx))
        dy = torch.where(valid, ry - my, torch.zeros_like(ry))

        cov = (dx * dy).sum(dim=1)
        vx = (dx * dx).sum(dim=1)
        vy = (dy * dy).sum(dim=1)
        denom = torch.sqrt((vx * vy).clamp(min=0.0))

        day_ok = (count >= min_valid) & (denom > _EPS)
        raw_ic = (cov / denom.clamp(min=_EPS)).clamp(-1.0, 1.0)
        nan_vec = torch.full((T,), float("nan"), device=pred_t.device, dtype=torch.float64)
        daily_ic_t = torch.where(day_ok, raw_ic, nan_vec)
        daily_ic = daily_ic_t.cpu().numpy().astype(np.float64, copy=False)

    finite_ic = daily_ic[np.isfinite(daily_ic)]
    n_days = int(finite_ic.size)
    if n_days == 0:
        return {
            "mean_ic": 0.0,
            "std_ic": 0.0,
            "icir": 0.0,
            "t_stat": 0.0,
            "p_val": 1.0,
            "n_days": 0,
            "daily_ic": daily_ic,
        }

    mean_ic = float(np.mean(finite_ic))
    if n_days < 2:
        return {
            "mean_ic": mean_ic,
            "std_ic": 0.0,
            "icir": 0.0,
            "t_stat": 0.0,
            "p_val": 1.0,
            "n_days": n_days,
            "daily_ic": daily_ic,
        }

    std_ic = float(np.std(finite_ic, ddof=1))
    if std_ic <= _EPS:
        if abs(mean_ic) <= _EPS:
            icir = 0.0
            t_stat = 0.0
            p_val = 1.0
        else:
            # Non-zero constant IC across all days
            icir = float(np.sign(mean_ic) * (abs(mean_ic) / _EPS))
            t_stat = float(icir * np.sqrt(n_days))
            p_val = float(2.0 * scipy_stats.t.sf(abs(t_stat), df=n_days - 1))
    else:
        icir = float(mean_ic / std_ic)
        t_stat = float(mean_ic / (std_ic / np.sqrt(n_days)))
        p_val = float(2.0 * scipy_stats.t.sf(abs(t_stat), df=n_days - 1))

    p_val = float(np.clip(p_val, 0.0, 1.0))
    return {
        "mean_ic": mean_ic,
        "std_ic": std_ic,
        "icir": icir,
        "t_stat": t_stat,
        "p_val": p_val,
        "n_days": n_days,
        "daily_ic": daily_ic,
    }


def holm_bonferroni_adjust(
    p_values: Sequence[float],
    n_total_trials: int,
) -> np.ndarray:
    """Strict Holm-Bonferroni step-down p-value adjustment over `n_total_trials`.

    Accounts for ALL `n_total_trials >= len(p_values)` candidate expressions
    evaluated during mining (not only the surviving pool members).

    For sorted p-values `p_(0) <= p_(1) <= ... <= p_(m-1)`:
        `adj_(k) = min(1.0, max_{j <= k} (n_total_trials - j) * p_(j))`

    Returns
    -------
    np.ndarray
        Float64 array of adjusted p-values in the original input order,
        clipped to `[0.0, 1.0]` and monotonic with respect to sorted raw p-values.
    """
    p = np.asarray(p_values, dtype=np.float64)
    if p.ndim != 1:
        raise ValueError(f"p_values must be 1D, got shape {p.shape}.")
    m = int(p.size)
    if m == 0:
        if n_total_trials < 0:
            raise ValueError(f"n_total_trials must be non-negative, got {n_total_trials}.")
        return np.empty(0, dtype=np.float64)

    if (
        isinstance(n_total_trials, bool)
        or not isinstance(n_total_trials, (int, np.integer))
        or int(n_total_trials) < m
    ):
        raise ValueError(
            f"n_total_trials ({n_total_trials}) must be an integer >= len(p_values) ({m})."
        )
    M = int(n_total_trials)

    # Sanitize NaN -> 1.0 and clip to [0, 1]
    p_clean = np.where(np.isfinite(p), np.clip(p, 0.0, 1.0), 1.0)
    order = np.argsort(p_clean, kind="mergesort")
    p_sorted = p_clean[order]

    multipliers = (M - np.arange(m, dtype=np.float64))
    raw_adj = multipliers * p_sorted
    adj_sorted = np.minimum(1.0, np.maximum.accumulate(raw_adj))

    adj = np.empty(m, dtype=np.float64)
    adj[order] = adj_sorted
    return adj


def deflated_sharpe_ratio(
    returns: np.ndarray,
    n_trials: int,
    sr_benchmark: float = 0.0,
    annualization: float = 252.0,
) -> dict[str, Any]:
    """Bailey & López de Prado (2014) Deflated Sharpe Ratio (DSR).

    Parameters
    ----------
    returns : np.ndarray
        1D periodic return or daily IC series (NaN/inf entries are ignored).
    n_trials : int
        Total number of independent trials / candidate expressions evaluated (`>= 1`).
    sr_benchmark : float, default 0.0
        Benchmark Sharpe ratio (in the same annualized units if `annualization > 0`
        when non-zero; converted to per-period units internally).
    annualization : float, default 252.0
        Periods per year used to report annualized Sharpe ratio.

    Returns
    -------
    dict[str, Any]
        Dictionary containing `observed_sr`, `annualized_sr`, `sr_0`,
        `annualized_sr_0`, `sr_se`, `skewness`, `kurtosis`, `dsr_z`, `dsr_prob`,
        `n_obs`, and `n_trials`.
    """
    if (
        isinstance(n_trials, bool)
        or not isinstance(n_trials, (int, np.integer))
        or int(n_trials) < 1
    ):
        raise ValueError(f"n_trials must be an integer >= 1, got {n_trials!r}.")
    N = int(n_trials)
    ann_scale = float(np.sqrt(annualization)) if annualization > 0.0 else 1.0
    sr_bench_periodic = float(sr_benchmark) / ann_scale

    arr = np.asarray(returns, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr)]
    T = int(arr.size)

    if T < 3:
        return {
            "observed_sr": 0.0,
            "annualized_sr": 0.0,
            "sr_0": float(sr_bench_periodic),
            "annualized_sr_0": float(sr_benchmark),
            "sr_se": 0.0,
            "skewness": 0.0,
            "kurtosis": 3.0,
            "dsr_z": 0.0,
            "dsr_prob": 0.0,
            "n_obs": T,
            "n_trials": N,
        }

    mean_r = float(np.mean(arr))
    std_r = float(np.std(arr, ddof=1))
    if std_r <= _EPS:
        return {
            "observed_sr": 0.0,
            "annualized_sr": 0.0,
            "sr_0": float(sr_bench_periodic),
            "annualized_sr_0": float(sr_benchmark),
            "sr_se": 0.0,
            "skewness": 0.0,
            "kurtosis": 3.0,
            "dsr_z": 0.0,
            "dsr_prob": 0.0,
            "n_obs": T,
            "n_trials": N,
        }

    sr_obs = mean_r / std_r
    skew = float(scipy_stats.skew(arr, bias=False))
    # Pearson kurtosis (normal = 3.0) so (kurt - 1) / 4 = 0.5 for normal
    kurt_pearson = float(scipy_stats.kurtosis(arr, fisher=False, bias=False))
    if not np.isfinite(skew):
        skew = 0.0
    if not np.isfinite(kurt_pearson):
        kurt_pearson = 3.0

    # Null sampling variance of periodic Sharpe ratio over T observations: V[SR] = 1 / (T - 1)
    v_sr = 1.0 / float(T - 1)
    if N == 1:
        sr_0 = sr_bench_periodic
    else:
        q1 = float(scipy_stats.norm.ppf(1.0 - 1.0 / float(N)))
        q2 = float(scipy_stats.norm.ppf(1.0 - 1.0 / (float(N) * np.e)))
        z_max = (1.0 - _EULER_GAMMA) * q1 + _EULER_GAMMA * q2
        sr_0 = sr_bench_periodic + float(np.sqrt(v_sr)) * z_max

    # Skewness and kurtosis adjusted standard error (Mertens 2002 / Bailey & López de Prado 2014)
    se_num = 1.0 - skew * sr_obs + 0.25 * (kurt_pearson - 1.0) * (sr_obs**2)
    se_num = max(se_num, _EPS)
    sr_se = float(np.sqrt(se_num / float(T - 1)))

    dsr_z = float((sr_obs - sr_0) / max(sr_se, _EPS))
    dsr_prob = float(np.clip(scipy_stats.norm.cdf(dsr_z), 0.0, 1.0))

    return {
        "observed_sr": float(sr_obs),
        "annualized_sr": float(sr_obs * ann_scale),
        "sr_0": float(sr_0),
        "annualized_sr_0": float(sr_0 * ann_scale),
        "sr_se": float(sr_se),
        "skewness": float(skew),
        "kurtosis": float(kurt_pearson),
        "dsr_z": float(dsr_z),
        "dsr_prob": float(dsr_prob),
        "n_obs": T,
        "n_trials": N,
    }

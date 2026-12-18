"""Causal multi-factor risk model and portfolio constraint matrix builders."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def _as_2d_exposure(arr: np.ndarray | None, n_assets: int, name: str) -> np.ndarray:
    """Coerce an optional exposure matrix to shape ``(n_assets, K)`` float64."""
    if arr is None:
        return np.empty((n_assets, 0), dtype=np.float64)
    mat = np.asarray(arr, dtype=np.float64)
    if mat.size == 0:
        return np.empty((n_assets, 0), dtype=np.float64)
    if mat.ndim == 1:
        if mat.shape[0] != n_assets:
            raise ValueError(f"{name} length {mat.shape[0]} != n_assets {n_assets}")
        mat = mat.reshape(n_assets, 1)
    elif mat.ndim == 2:
        if mat.shape[0] != n_assets:
            raise ValueError(f"{name} rows {mat.shape[0]} != n_assets {n_assets}")
    else:
        raise ValueError(f"{name} must be 1D or 2D, got ndim={mat.ndim}")
    return np.where(np.isfinite(mat), mat, 0.0)


def estimate_multifactor_cov(
    returns_matrix: np.ndarray,
    style_exposures: np.ndarray | None,
    industry_dummies: np.ndarray | None,
    min_var: float = 1e-6,
    shrink: float = 0.1,
) -> np.ndarray:
    """Estimate a strictly causal multi-factor covariance matrix ``Sigma = B F B^T + D``.

    Uses ONLY the historical returns passed in ``returns_matrix`` (shape ``T x N``) and
    exposure blocks ``B = [style_exposures, industry_dummies]`` (shape ``N x K``).

    Safeguards:
        - Handles rank-deficient ``B`` (e.g., collinear dummies or ``K > N``) via
          SVD ridge-damped cross-sectional regression.
        - Handles small-sample regimes (``T < K`` or ``T < 2``) via Ledoit-like shrinkage
          toward the diagonal.
        - Replaces non-finite entries safely without NaN propagation.
        - Guarantees exact symmetry ``0.5 * (Sigma + Sigma.T)`` and strict positive
          definiteness with minimum eigenvalue ``>= min_var``.
    """
    if min_var <= 0.0:
        raise ValueError(f"min_var must be > 0, got {min_var}")
    shrink_eff = float(np.clip(shrink, 0.0, 1.0))

    ret = np.asarray(returns_matrix, dtype=np.float64)
    if ret.ndim != 2:
        raise ValueError(f"returns_matrix must be 2D (T x N), got shape {ret.shape}")
    t_obs, n_assets = ret.shape
    if n_assets == 0:
        return np.empty((0, 0), dtype=np.float64)

    style_mat = _as_2d_exposure(style_exposures, n_assets, "style_exposures")
    ind_mat = _as_2d_exposure(industry_dummies, n_assets, "industry_dummies")
    b_mat = np.concatenate([style_mat, ind_mat], axis=1)  # (N, K)
    n_factors = b_mat.shape[1]

    # Small-sample fallback when fewer than 2 historical observations exist
    if t_obs < 2:
        base_var = max(float(min_var), 1e-4)
        return np.eye(n_assets, dtype=np.float64) * base_var

    # Clean non-finite return entries and demean causally across the provided window
    finite_mask = np.isfinite(ret)
    counts = np.sum(finite_mask, axis=0)
    col_sums = np.sum(np.where(finite_mask, ret, 0.0), axis=0)
    col_means = np.where(counts > 0, col_sums / np.maximum(counts, 1), 0.0)
    ret_centered = np.where(finite_mask, ret - col_means[None, :], 0.0)

    if n_factors > 0 and np.any(b_mat != 0.0):
        # Damped SVD pseudoinverse of B: F_ts = R @ (B^+)^T, shape (T, K)
        u_mat, sing_vals, vt_mat = np.linalg.svd(b_mat, full_matrices=False)
        ridge = 1e-6 * max(float(sing_vals[0] ** 2) if sing_vals.size > 0 else 1.0, 1.0)
        damped_inv = sing_vals / (sing_vals**2 + ridge)
        # B^+ = V @ diag(damped_inv) @ U^T  =>  (B^+)^T = U @ diag(damped_inv) @ V^T
        b_pinv_t = (u_mat * damped_inv[None, :]) @ vt_mat  # (N, K)
        factor_returns = ret_centered @ b_pinv_t  # (T, K)

        # Demean factor returns and compute sample covariance F_raw
        f_centered = factor_returns - np.mean(factor_returns, axis=0, keepdims=True)
        f_raw = (f_centered.T @ f_centered) / float(t_obs - 1)
        f_raw = 0.5 * (f_raw + f_raw.T)

        # Shrink factor covariance toward its diagonal (Ledoit-like regularization)
        f_diag = np.diag(np.diag(f_raw))
        # Increase effective shrinkage slightly when T <= K for extra stability
        f_shrink = max(shrink_eff, 0.25) if t_obs <= n_factors else shrink_eff
        f_cov = (1.0 - f_shrink) * f_raw + f_shrink * f_diag
        f_cov = 0.5 * (f_cov + f_cov.T)

        # Project F to PSD cone so B F B^T is guaranteed PSD
        f_evals, f_evecs = np.linalg.eigh(f_cov)
        if np.min(f_evals) < 0.0:
            f_cov = (f_evecs * np.maximum(f_evals, 0.0)) @ f_evecs.T
            f_cov = 0.5 * (f_cov + f_cov.T)

        # Specific (idiosyncratic) residual variances
        residuals = ret_centered - factor_returns @ b_mat.T
        spec_var = np.sum(residuals**2, axis=0) / float(t_obs - 1)
        spec_var = np.where(np.isfinite(spec_var), spec_var, float(min_var))
        spec_var = np.maximum(spec_var, float(min_var))

        systematic = b_mat @ f_cov @ b_mat.T
        sigma = systematic + np.diag(spec_var)
    else:
        # No factor exposures provided: sample covariance shrunk toward diagonal
        sample_cov = (ret_centered.T @ ret_centered) / float(t_obs - 1)
        sample_cov = 0.5 * (sample_cov + sample_cov.T)
        diag_var = np.maximum(np.diag(sample_cov), float(min_var))
        sigma = sample_cov.copy()
        np.fill_diagonal(sigma, diag_var)

    # Ledoit-like shrinkage of total covariance toward its diagonal (preserves B F' B^T + D' form)
    sigma_diag = np.diag(np.maximum(np.diag(sigma), float(min_var)))
    sigma = (1.0 - shrink_eff) * sigma + shrink_eff * sigma_diag

    # Exact symmetry
    sigma = 0.5 * (sigma + sigma.T)

    # Strict positive-definiteness guarantee (min eigenvalue >= min_var)
    min_eig = float(np.linalg.eigvalsh(sigma)[0])
    if min_eig < min_var:
        shift = (float(min_var) - min_eig) + 1e-12 * max(1.0, float(min_var))
        sigma = sigma + np.eye(n_assets, dtype=np.float64) * shift
        sigma = 0.5 * (sigma + sigma.T)

    return sigma


def build_constraint_matrices(
    industries: Sequence[str | None],
    log_mktcap: np.ndarray,
    bench_weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Build industry exposure matrix ``A`` and standardized size vector ``s``.

    Args:
        industries: Sequence of length ``N`` with industry names per stock.
        log_mktcap: Array-like of length ``N`` containing ``log(float_mktcap)``.
        bench_weights: Array-like of length ``N`` containing benchmark weights.

    Returns:
        Tuple ``(A, s, industry_names)`` where:
            - ``A``: ``(n_ind, N)`` float64 indicator matrix (1.0 if stock belongs to industry).
            - ``s``: ``(N,)`` float64 cross-sectionally standardized size vector
              (mean 0.0, std 1.0 when non-constant; NaN/inf-safe).
            - ``industry_names``: Sorted list of unique industry names corresponding to rows of ``A``.
    """
    n_assets = len(industries)
    lmc = np.asarray(log_mktcap, dtype=np.float64).reshape(-1)
    wb = np.asarray(bench_weights, dtype=np.float64).reshape(-1)

    if lmc.shape[0] != n_assets:
        raise ValueError(f"log_mktcap length {lmc.shape[0]} != industries length {n_assets}")
    if wb.shape[0] != n_assets:
        raise ValueError(f"bench_weights length {wb.shape[0]} != industries length {n_assets}")

    if n_assets == 0:
        return np.empty((0, 0), dtype=np.float64), np.empty((0,), dtype=np.float64), []

    cleaned_industries = [
        str(ind).strip() if (ind is not None and str(ind).strip() != "") else "UNKNOWN"
        for ind in industries
    ]
    industry_names = sorted(set(cleaned_industries))
    ind_to_row = {name: idx for idx, name in enumerate(industry_names)}

    a_mat = np.zeros((len(industry_names), n_assets), dtype=np.float64)
    for col_idx, ind_name in enumerate(cleaned_industries):
        a_mat[ind_to_row[ind_name], col_idx] = 1.0

    # Cross-sectionally standardize size vector (NaN/inf-safe, equal-weighted mean=0, std=1)
    finite_mask = np.isfinite(lmc)
    if np.any(finite_mask):
        fill_val = float(np.mean(lmc[finite_mask]))
        vals = np.where(finite_mask, lmc, fill_val)
        mu = float(np.mean(vals))
        std = float(np.std(vals, ddof=0))
        if std > 1e-12:
            size_vec = (vals - mu) / std
        else:
            size_vec = np.zeros(n_assets, dtype=np.float64)
    else:
        size_vec = np.zeros(n_assets, dtype=np.float64)

    return a_mat, size_vec, industry_names

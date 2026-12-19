"""Unit tests for Wave 3 RL alpha mining (`alphalob.mining`)."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest
from scipy import stats as scipy_stats
import torch

from alphalob.factors.ops import (
    OP_REGISTRY,
    op_abs,
    op_cs_rank,
    op_mul,
    op_sub,
    op_ts_mean,
    polars_to_panel_tensors,
)
from alphalob.mining.policy import RPNPolicyNet
from alphalob.mining.pool import (
    AlphaFactorPool,
    MinedFactor,
    cross_sectional_standardize_tensor,
)
from alphalob.mining.ppo import PPOFactorMiner, mine_factors
from alphalob.mining.rl_env import END_TOKEN, RPNExpressionEnv, evaluate_rpn_tokens
from alphalob.mining.stats import (
    compute_tensor_rankic,
    deflated_sharpe_ratio,
    holm_bonferroni_adjust,
)


def _make_synthetic_panel(
    T: int = 50,
    N: int = 24,
    seed: int = 123,
    device: str = "cpu",
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Create a synthetic `(T, N)` panel with embedded causal alpha structure."""
    rng = np.random.default_rng(seed)
    f1 = rng.normal(0.0, 1.0, size=(T, N)).astype(np.float32)
    f2 = rng.normal(0.0, 1.0, size=(T, N)).astype(np.float32)
    f3 = np.abs(rng.normal(1.0, 0.5, size=(T, N))).astype(np.float32) + 0.1
    f4 = rng.normal(0.0, 1.0, size=(T, N)).astype(np.float32)

    # True label depends causally on (f1 - f2) and f4 with noise
    noise = rng.normal(0.0, 0.8, size=(T, N)).astype(np.float32)
    label = 0.6 * f1 - 0.5 * f2 + 0.4 * f4 + noise

    feats = {
        "ret_5": torch.tensor(f1, device=device),
        "vol_5": torch.tensor(f2, device=device),
        "turn_5": torch.tensor(f3, device=device),
        "mom_20": torch.tensor(f4, device=device),
    }
    return feats, torch.tensor(label, device=device)


# ---------------------------------------------------------------------------
# 1. RPN evaluation & Grammar Legality Mask
# ---------------------------------------------------------------------------


def test_rpn_hand_calculated_evaluation() -> None:
    T, N = 12, 8
    rng = np.random.default_rng(7)
    x = torch.tensor(rng.normal(size=(T, N)), dtype=torch.float64)
    y = torch.tensor(rng.normal(size=(T, N)), dtype=torch.float64)
    z = torch.tensor(rng.normal(size=(T, N)), dtype=torch.float64)
    feats = {"x": x, "y": y, "z": z}

    # RPN: x y sub abs ts_mean_5 z cs_rank mul
    # Infix: (ts_mean_5(abs((x - y))) * cs_rank(z))
    tokens = ("x", "y", "sub", "abs", "ts_mean_5", "z", "cs_rank", "mul")
    got, expr_str = evaluate_rpn_tokens(tokens, feats)

    expected = op_mul(op_ts_mean(op_abs(op_sub(x, y)), 5), op_cs_rank(z))
    assert got.shape == (T, N)
    assert torch.allclose(got, expected, equal_nan=True, atol=1e-12, rtol=1e-12)
    assert expr_str == "(ts_mean_5(abs((x - y))) * cs_rank(z))"

    # Trailing END_TOKEN is cleanly ignored
    got2, expr_str2 = evaluate_rpn_tokens((*tokens, END_TOKEN), feats)
    assert torch.allclose(got2, expected, equal_nan=True)
    assert expr_str2 == expr_str


def test_200_random_masked_rollouts_zero_syntax_errors() -> None:
    feats, _ = _make_synthetic_panel(T=25, N=12, seed=11)
    feat_names = list(feats.keys())

    # Full OP_REGISTRY with default bounds (max_expr_len=15, max_depth=5)
    env = RPNExpressionEnv(feature_names=feat_names, op_names=None, max_expr_len=15, max_depth=5)
    rng = np.random.default_rng(42)

    for _ in range(200):
        expr = env.sample_random_expression(rng=rng)
        assert 1 <= len(expr) <= 15
        assert env.is_valid_expression(expr)
        tensor, expr_str = evaluate_rpn_tokens(expr, feats)
        assert tensor.shape == (25, 12)
        assert isinstance(expr_str, str) and len(expr_str) > 0

    # Tight bounds edge case (max_expr_len=6, max_depth=3)
    env_tight = RPNExpressionEnv(
        feature_names=feat_names,
        op_names=["abs", "cs_rank", "add", "sub", "ts_mean_5"],
        max_expr_len=6,
        max_depth=3,
    )
    for _ in range(50):
        expr = env_tight.sample_random_expression(rng=rng)
        assert 1 <= len(expr) <= 6
        assert env_tight.is_valid_expression(expr)
        tensor, _ = evaluate_rpn_tokens(expr, feats)
        assert tensor.shape == (25, 12)

    # Unary-only operators edge case
    env_unary = RPNExpressionEnv(
        feature_names=feat_names,
        op_names=["abs", "log", "cs_rank"],
        max_expr_len=4,
        max_depth=3,
    )
    for _ in range(30):
        expr = env_unary.sample_random_expression(rng=rng)
        assert 1 <= len(expr) <= 4
        assert env_unary.is_valid_expression(expr)


# ---------------------------------------------------------------------------
# 2. Strict Causality / Future-Data Perturbation Tests
# ---------------------------------------------------------------------------


def test_rpn_expressions_future_perturbation_zero_lookahead() -> None:
    T, N = 40, 15
    t_cut = 24
    feats_orig, _ = _make_synthetic_panel(T=T, N=N, seed=99)

    # Perturb every base feature strictly after t_cut
    rng = np.random.default_rng(777)
    feats_pert: dict[str, torch.Tensor] = {}
    for k, v in feats_orig.items():
        v_p = v.clone()
        v_p[t_cut + 1 :] = torch.tensor(
            rng.normal(1e4, 1e3, size=(T - t_cut - 1, N)), dtype=v.dtype
        )
        feats_pert[k] = v_p

    expressions = [
        ("ret_5", "ts_mean_5", "vol_5", "ts_std_10", "sub", "cs_rank"),
        ("ret_5", "vol_5", "ts_corr_5", "mom_20", "ts_rank_10", "add"),
        ("ret_5", "ref_5", "turn_5", "delta_5", "div", "log"),
        ("ret_5", "ts_max_20", "vol_5", "ts_min_10", "greater", "abs"),
    ]
    for expr in expressions:
        out_orig, _ = evaluate_rpn_tokens(expr, feats_orig)
        out_pert, _ = evaluate_rpn_tokens(expr, feats_pert)
        assert torch.allclose(
            out_orig[: t_cut + 1], out_pert[: t_cut + 1], equal_nan=True, atol=0.0, rtol=0.0
        ), f"Future perturbation leaked into past for expression {expr}!"

        std_orig = cross_sectional_standardize_tensor(out_orig)
        std_pert = cross_sectional_standardize_tensor(out_pert)
        assert torch.allclose(
            std_orig[: t_cut + 1], std_pert[: t_cut + 1], equal_nan=True, atol=0.0, rtol=0.0
        ), f"Cross-sectional standardization leaked future data for {expr}!"


# ---------------------------------------------------------------------------
# 3. Statistical Functions: RankIC, Holm-Bonferroni, Deflated Sharpe Ratio
# ---------------------------------------------------------------------------


def test_compute_tensor_rankic_matches_scipy_with_nans_ties_and_constants() -> None:
    rng = np.random.default_rng(2025)
    T, N = 15, 20
    pred = rng.normal(size=(T, N))
    label = 0.3 * pred + rng.normal(size=(T, N))

    # Inject ties on row 2
    pred[2, :4] = 1.5
    label[2, 5:9] = -0.2
    # Inject NaNs on row 3
    pred[3, :5] = np.nan
    label[3, 15:] = np.nan
    # Make row 4 constant pred -> must be skipped (NaN)
    pred[4, :] = 3.14
    # Make row 5 too few valid entries (< min_valid=5)
    pred[5, 4:] = np.nan

    res = compute_tensor_rankic(
        torch.tensor(pred, dtype=torch.float64),
        torch.tensor(label, dtype=torch.float64),
        min_valid=5,
    )

    expected_daily = np.full(T, np.nan, dtype=np.float64)
    for t in range(T):
        mask = np.isfinite(pred[t]) & np.isfinite(label[t])
        if mask.sum() < 5:
            continue
        p_t, l_t = pred[t, mask], label[t, mask]
        if np.std(p_t) < 1e-12 or np.std(l_t) < 1e-12:
            continue
        expected_daily[t] = scipy_stats.spearmanr(p_t, l_t).statistic

    np.testing.assert_allclose(res["daily_ic"], expected_daily, rtol=1e-10, atol=1e-10, equal_nan=True)
    valid = expected_daily[np.isfinite(expected_daily)]
    assert res["n_days"] == len(valid) == T - 2
    assert np.isclose(res["mean_ic"], np.mean(valid), atol=1e-10)
    assert np.isclose(res["std_ic"], np.std(valid, ddof=1), atol=1e-10)
    assert np.isclose(res["icir"], np.mean(valid) / np.std(valid, ddof=1), atol=1e-10)
    expected_t = np.mean(valid) / (np.std(valid, ddof=1) / np.sqrt(len(valid)))
    expected_p = 2.0 * scipy_stats.t.sf(abs(expected_t), df=len(valid) - 1)
    assert np.isclose(res["t_stat"], expected_t, atol=1e-10)
    assert np.isclose(res["p_val"], expected_p, atol=1e-10)


def test_holm_bonferroni_adjust_exact_and_total_trials() -> None:
    # Exact hand check with n_total_trials == len(p)
    p = [0.04, 0.005, 0.02]
    # Sorted: 0.005 (*3 = 0.015), 0.02 (*2 = 0.04), 0.04 (*1 = 0.04) -> monotonic [0.015, 0.04, 0.04]
    adj = holm_bonferroni_adjust(p, n_total_trials=3)
    np.testing.assert_allclose(adj, [0.04, 0.015, 0.04], atol=1e-12)

    # With n_total_trials = 100 (accounting for all candidate expressions evaluated!)
    # Multipliers: 100, 99, 98 -> 0.50, min(1, 1.98)=1.0, 1.0
    adj_100 = holm_bonferroni_adjust(p, n_total_trials=100)
    np.testing.assert_allclose(adj_100, [1.0, 0.50, 1.0], atol=1e-12)
    assert np.all((adj_100 >= 0.0) & (adj_100 <= 1.0))

    # Monotonicity enforcement: 0.01 * 10 = 0.10, 0.0105 * 9 = 0.0945 -> clamped up to 0.10
    adj_mono = holm_bonferroni_adjust([0.01, 0.0105], n_total_trials=10)
    np.testing.assert_allclose(adj_mono, [0.10, 0.10], atol=1e-12)

    with pytest.raises(ValueError):
        holm_bonferroni_adjust([0.01, 0.02, 0.03], n_total_trials=2)


def test_deflated_sharpe_ratio_math_and_monotonicity() -> None:
    rng = np.random.default_rng(101)
    # Strong genuine signal
    strong = rng.normal(loc=0.15, scale=0.30, size=252)
    d1 = deflated_sharpe_ratio(strong, n_trials=1)
    d10 = deflated_sharpe_ratio(strong, n_trials=10)
    d100 = deflated_sharpe_ratio(strong, n_trials=100)
    d1000 = deflated_sharpe_ratio(strong, n_trials=1000)

    assert 0.0 <= d1000["dsr_prob"] <= d100["dsr_prob"] <= d10["dsr_prob"] <= d1["dsr_prob"] <= 1.0
    assert d1["sr_0"] == 0.0
    assert d1["sr_0"] < d10["sr_0"] < d100["sr_0"] < d1000["sr_0"]
    assert d100["dsr_prob"] > 0.99

    # Verify Euler-Mascheroni SR_0 and Mertens SE by hand for n_trials=50
    N_trials = 50
    d50 = deflated_sharpe_ratio(strong, n_trials=N_trials)
    T = len(strong)
    gamma = float(np.euler_gamma)
    expected_sr0 = np.sqrt(1.0 / (T - 1)) * (
        (1.0 - gamma) * scipy_stats.norm.ppf(1.0 - 1.0 / N_trials)
        + gamma * scipy_stats.norm.ppf(1.0 - 1.0 / (N_trials * np.e))
    )
    assert np.isclose(d50["sr_0"], expected_sr0, atol=1e-12)

    # Pure zero-mean noise penalized heavily under n_trials=500
    noise = rng.normal(loc=0.0, scale=1.0, size=200)
    d_noise = deflated_sharpe_ratio(noise, n_trials=500)
    assert d_noise["dsr_prob"] < 0.05


# ---------------------------------------------------------------------------
# 4. AlphaFactorPool: Deduplication, Synergy, n_trials, Polars, Test Lock
# ---------------------------------------------------------------------------


def test_factor_pool_dedup_synergy_and_ntrials() -> None:
    rng = np.random.default_rng(55)
    T, N = 60, 30
    f1 = rng.normal(size=(T, N))
    f2 = rng.normal(size=(T, N))
    f3 = rng.normal(size=(T, N))
    # Correlated duplicate of f1 (|corr| > 0.95)
    f1_dup = 2.5 * f1 + 0.1 * rng.normal(size=(T, N))
    # Negated strong factor (|corr| with label > 0 via negative sign)
    f_neg = -f3
    label = 0.5 * f1 + 0.5 * f2 + 0.5 * f3 + 0.8 * rng.normal(size=(T, N))

    t_f1 = torch.tensor(f1, dtype=torch.float32)
    t_f2 = torch.tensor(f2, dtype=torch.float32)
    t_f1_dup = torch.tensor(f1_dup, dtype=torch.float32)
    t_f_neg = torch.tensor(f_neg, dtype=torch.float32)
    t_const = torch.ones((T, N), dtype=torch.float32)
    t_nan = torch.full((T, N), float("nan"), dtype=torch.float32)
    t_lbl = torch.tensor(label, dtype=torch.float32)

    pool = AlphaFactorPool(capacity=2, max_corr_threshold=0.70, ridge_alpha=1.0)

    # 1. Add first orthogonal signal
    r1 = pool.try_add(("f1",), "f1", t_f1, t_lbl)
    assert r1["accepted"] is True
    assert r1["delta_ic"] > 0.0
    assert pool.n_trials == 1
    ic_after_1 = pool.pool_train_ic

    # 2. Exact duplicate expr_rpn -> rejected, n_trials incremented
    r_dup_expr = pool.try_add(("f1",), "f1", t_f1, t_lbl)
    assert r_dup_expr["accepted"] is False
    assert r_dup_expr["reason"] == "duplicate"
    assert pool.n_trials == 2

    # 3. Correlated candidate (|corr| > 0.70) -> rejected, n_trials incremented
    r_corr = pool.try_add(("f1_scaled",), "f1_scaled", t_f1_dup, t_lbl)
    assert r_corr["accepted"] is False
    assert r_corr["reason"] == "high_correlation"
    assert r_corr["max_corr"] > 0.70
    assert pool.n_trials == 3

    # 4. Constant & all-NaN -> rejected, n_trials incremented
    r_const = pool.try_add(("c",), "c", t_const, t_lbl)
    r_nan = pool.try_add(("n",), "n", t_nan, t_lbl)
    assert r_const["accepted"] is False and r_const["reason"] == "invalid_or_constant"
    assert r_nan["accepted"] is False and r_nan["reason"] == "invalid_or_constant"
    assert pool.n_trials == 5

    # 5. Add second orthogonal signal -> synergistic pool IC strictly increases!
    r2 = pool.try_add(("f2",), "f2", t_f2, t_lbl)
    assert r2["accepted"] is True
    assert r2["delta_ic"] > 0.0
    assert pool.pool_train_ic > ic_after_1
    assert len(pool) == 2
    assert pool.n_trials == 6

    # 6. Capacity replacement: stronger orthogonal factor f3 replaces weaker member when pool is full
    t_f3 = torch.tensor(f3, dtype=torch.float32)
    # Construct a pool at capacity=2 with one weak noisy factor and f1, then replace weak with f3
    weak_noise = 0.08 * f2 + 0.99 * rng.normal(size=(T, N))
    t_weak = torch.tensor(weak_noise, dtype=torch.float32)
    pool_rep = AlphaFactorPool(capacity=2, max_corr_threshold=0.70, ridge_alpha=1.0)
    ra = pool_rep.try_add(("f1",), "f1", t_f1, t_lbl)
    rb = pool_rep.try_add(("weak",), "weak", t_weak, t_lbl)
    assert ra["accepted"] is True
    assert rb["accepted"] is True
    assert len(pool_rep) == 2
    ic_before_rep = pool_rep.pool_train_ic
    rc = pool_rep.try_add(("f3",), "f3", t_f3, t_lbl)
    assert rc["accepted"] is True
    assert rc["reason"] == "replaced"
    assert len(pool_rep) == 2
    assert pool_rep.n_trials == 3
    assert pool_rep.pool_train_ic > ic_before_rep
    assert all(f.max_pool_corr <= 0.70 for f in pool_rep.factors)
    assert np.isclose(pool_rep.factors[0].max_pool_corr, pool_rep.factors[1].max_pool_corr, atol=1e-12)

    # 7. Check negative-IC factor in a fresh pool gets negative weight and positive pool IC
    pool_neg = AlphaFactorPool(capacity=4, max_corr_threshold=0.70)
    rn = pool_neg.try_add(("f_neg",), "f_neg", t_f_neg, t_lbl)
    assert rn["accepted"] is True
    assert pool_neg.factors[0].train_ic < 0.0
    assert pool_neg.factors[0].weight < 0.0
    assert pool_neg.pool_train_ic > 0.0

    # 8. Export to Polars schema check
    df_pool = pool.to_polars()
    expected_cols = [
        "expr_str",
        "expr_rpn",
        "train_rankic",
        "train_icir",
        "val_rankic",
        "val_icir",
        "test_rankic",
        "max_pool_corr",
        "raw_p_val",
        "holm_p_val",
        "n_trials",
        "weight",
    ]
    assert df_pool.columns == expected_cols
    assert df_pool.height == 2
    assert all(v == 6 for v in df_pool["n_trials"].to_list())
    assert all(0.0 <= p <= 1.0 for p in df_pool["holm_p_val"].to_list())


def test_pool_compute_features_polars_and_test_lock() -> None:
    T, N = 25, 10
    start = date(2022, 1, 3)
    dates = [start + timedelta(days=i) for i in range(T)]
    codes = [f"sh.{600000 + j}" for j in range(N)]

    rng = np.random.default_rng(88)
    rows = []
    for d in dates:
        for c in codes:
            x1 = float(rng.normal())
            x2 = float(rng.normal())
            lbl = 0.6 * x1 - 0.4 * x2 + float(rng.normal(0.0, 0.5))
            rows.append({"date": d, "code": c, "f1": x1, "f2": x2, "label": lbl})
    panel_df = pl.DataFrame(rows)

    tensors, _, _ = polars_to_panel_tensors(panel_df, ["f1", "f2", "label"])
    feat_tensors = {"f1": tensors["f1"], "f2": tensors["f2"]}
    lbl_tensor = tensors["label"]

    pool = AlphaFactorPool(capacity=4, max_corr_threshold=0.70)
    r1_t, r1_s = evaluate_rpn_tokens(("f1",), feat_tensors)
    r2_t, r2_s = evaluate_rpn_tokens(("f2", "ts_mean_5"), feat_tensors)
    pool.try_add(("f1",), r1_s, r1_t, lbl_tensor)
    pool.try_add(("f2", "ts_mean_5"), r2_s, r2_t, lbl_tensor)

    # Polars causal feature computation aligned on (date, code)
    rl_df = pool.compute_pool_features_polars(panel_df, base_feature_cols=["f1", "f2"])
    assert rl_df.height == panel_df.height
    assert rl_df.columns == ["date", "code", *[f"rl_factor_{i}" for i in range(len(pool))]]

    # Future-perturbation causality check on compute_pool_features_polars
    cut_date = dates[15]
    pert_df = panel_df.with_columns(
        [
            pl.when(pl.col("date") > cut_date).then(pl.col("f1") * 100.0 + 50.0).otherwise(pl.col("f1")).alias("f1"),
            pl.when(pl.col("date") > cut_date).then(pl.col("f2") * -50.0 - 20.0).otherwise(pl.col("f2")).alias("f2"),
        ]
    )
    rl_df_pert = pool.compute_pool_features_polars(pert_df, base_feature_cols=["f1", "f2"])
    past_orig = rl_df.filter(pl.col("date") <= cut_date).sort(["date", "code"])
    past_pert = rl_df_pert.filter(pl.col("date") <= cut_date).sort(["date", "code"])
    for i in range(len(pool)):
        col = f"rl_factor_{i}"
        np.testing.assert_allclose(
            past_orig[col].fill_null(float("nan")).to_numpy(),
            past_pert[col].fill_null(float("nan")).to_numpy(),
            atol=0.0,
            rtol=0.0,
            equal_nan=True,
        )

    # Test-period lock in evaluate_on_split & frozen-weights check
    weights_before = [f.weight for f in pool.factors]
    with pytest.raises(PermissionError):
        pool.evaluate_on_split(feat_tensors, lbl_tensor, split="test", allow_test=False)

    with pytest.raises(PermissionError):
        pool.evaluate_on_split(feat_tensors, lbl_tensor, split="test")

    val_res = pool.evaluate_on_split(feat_tensors, lbl_tensor, split="val", allow_test=False)
    assert val_res["split"] == "val"
    assert np.isfinite(val_res["oos_mean_rankic"])
    assert 0.0 <= val_res["dsr"]["dsr_prob"] <= 1.0
    assert all(f.val_ic is not None for f in pool.factors)
    assert [f.weight for f in pool.factors] == weights_before

    test_res = pool.evaluate_on_split(feat_tensors, lbl_tensor, split="test", allow_test=True)
    assert test_res["split"] == "test"
    assert all(f.test_ic is not None for f in pool.factors)
    assert [f.weight for f in pool.factors] == weights_before


# ---------------------------------------------------------------------------
# 5. RPNPolicyNet Masking
# ---------------------------------------------------------------------------


def test_policy_net_strict_illegal_masking() -> None:
    env = RPNExpressionEnv(feature_names=["a", "b"], op_names=["abs", "add"], max_expr_len=6, max_depth=3)
    net = RPNPolicyNet(vocab_size=env.vocab_size, embed_dim=16, hidden_dim=32)

    # Empty prefix -> only features 'a', 'b' are legal
    mask0 = env.get_valid_action_mask([])
    dist0, val0 = net([], mask0)
    assert val0.ndim == 0
    probs0 = dist0.probs.detach().numpy()
    assert np.allclose(probs0[~mask0], 0.0, atol=1e-12)
    assert np.isclose(probs0[mask0].sum(), 1.0, atol=1e-6)

    # Batched padded forward pass
    prefixes = torch.tensor([[1, 0], [1, 2]], dtype=torch.long)
    lengths = torch.tensor([0, 2], dtype=torch.long)
    masks = np.stack([env.get_valid_action_mask([]), env.get_valid_action_mask(["a", "b"])])
    dist_b, val_b = net(prefixes, masks, lengths=lengths)
    assert val_b.shape == (2,)
    probs_b = dist_b.probs.detach().numpy()
    assert np.allclose(probs_b[~masks], 0.0, atol=1e-12)
    assert torch.isfinite(dist_b.entropy()).all()

    # Single legal action (<END> only when max_expr_len reached) -> zero entropy, prob=1 on END
    end_only_mask = np.zeros(env.vocab_size, dtype=bool)
    end_only_mask[env.end_id] = True
    dist_end, _ = net([1], end_only_mask)
    assert np.isclose(float(dist_end.probs[env.end_id].item()), 1.0, atol=1e-7)
    assert np.isfinite(float(dist_end.entropy().item()))
    assert float(dist_end.entropy().item()) < 1e-6


# ---------------------------------------------------------------------------
# 6. PPOFactorMiner & mine_factors End-to-End + Test-Period Lock
# ---------------------------------------------------------------------------


def test_mine_factors_test_period_lock() -> None:
    feats, lbl = _make_synthetic_panel(T=10, N=8, seed=1)

    # Contains date >= 2024-01-01 (as datetime.date)
    bad_dates = [date(2023, 12, 25) + timedelta(days=i) for i in range(10)]
    with pytest.raises(PermissionError):
        mine_factors(feats, lbl, train_dates=bad_dates, cfg={"total_updates": 1, "batch_episodes": 2})

    # Exact boundary date "2024-01-01" as string
    boundary_dates = [f"2023-12-{22 + i:02d}" for i in range(9)] + ["2024-01-01"]
    with pytest.raises(PermissionError):
        mine_factors(feats, lbl, train_dates=boundary_dates, cfg={"total_updates": 1, "batch_episodes": 2})

    # Leak in val_dates also blocked
    good_train_dates = [date(2022, 1, 1) + timedelta(days=i) for i in range(10)]
    with pytest.raises(PermissionError):
        mine_factors(
            feats,
            lbl,
            val_features=feats,
            val_label=lbl,
            train_dates=good_train_dates,
            val_dates=bad_dates,
            cfg={"total_updates": 1, "batch_episodes": 2},
        )


def test_mine_factors_ppo_end_to_end_synthetic() -> None:
    train_feats, train_lbl = _make_synthetic_panel(T=45, N=20, seed=42)
    val_feats, val_lbl = _make_synthetic_panel(T=25, N=20, seed=43)
    train_dates = [date(2022, 1, 3) + timedelta(days=i) for i in range(45)]
    val_dates = [date(2023, 1, 3) + timedelta(days=i) for i in range(25)]

    fast_cfg = {
        "max_expr_len": 8,
        "max_depth": 4,
        "pool_capacity": 5,
        "max_corr_threshold": 0.70,
        "length_penalty": 0.002,
        "embed_dim": 32,
        "hidden_dim": 64,
        "epochs_per_update": 2,
        "batch_episodes": 8,
        "total_updates": 4,
    }
    op_subset = ["abs", "log", "cs_rank", "add", "sub", "mul", "ts_mean_5", "ts_std_5"]

    pool1, hist1 = mine_factors(
        train_features=train_feats,
        train_label=train_lbl,
        val_features=val_feats,
        val_label=val_lbl,
        train_dates=train_dates,
        val_dates=val_dates,
        cfg=fast_cfg,
        seed=42,
        device="cpu",
        op_names=op_subset,
    )

    assert pool1.n_trials == 4 * 8
    assert hist1["n_trials"] == 32
    assert len(hist1["updates"]) == 4
    assert len(pool1) >= 1
    assert pool1.pool_train_ic > 0.10
    assert hist1["val_eval"] is not None
    assert hist1["val_eval"]["split"] == "val"
    assert hist1["val_eval"]["n_trials"] == 32
    assert 0.0 <= hist1["train_dsr"]["dsr_prob"] <= 1.0
    assert 0.0 <= hist1["val_eval"]["dsr"]["dsr_prob"] <= 1.0

    df_pool = pool1.to_polars()
    assert df_pool.height == len(pool1)
    assert all(p >= r - 1e-12 for p, r in zip(df_pool["holm_p_val"], df_pool["raw_p_val"], strict=True))

    # Determinism check with identical seed
    pool2, hist2 = mine_factors(
        train_features=train_feats,
        train_label=train_lbl,
        val_features=val_feats,
        val_label=val_lbl,
        train_dates=train_dates,
        val_dates=val_dates,
        cfg=fast_cfg,
        seed=42,
        device="cpu",
        op_names=op_subset,
    )
    assert [f.expr_rpn for f in pool1.factors] == [f.expr_rpn for f in pool2.factors]
    assert np.isclose(hist1["train_pool_ic"], hist2["train_pool_ic"], atol=1e-12)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_mine_factors_runs_on_cuda() -> None:
    train_feats, train_lbl = _make_synthetic_panel(T=30, N=16, seed=7)
    pool, hist = mine_factors(
        train_features=train_feats,
        train_label=train_lbl,
        cfg={"total_updates": 2, "batch_episodes": 4, "pool_capacity": 4, "hidden_dim": 32},
        seed=7,
        device="cuda",
        op_names=["abs", "cs_rank", "add", "sub", "ts_mean_5"],
    )
    assert hist["device"].startswith("cuda")
    assert pool.n_trials == 8
    assert len(pool) >= 1

"""Unit and integration tests for Wave 2 Execution (W2-M6)."""

from __future__ import annotations

import datetime as dt
import math

import numpy as np
import polars as pl
import pytest
import torch

from alphalob.data.calibrate import SimulatorParams
from alphalob.engine.lob_engine import InteractiveLOBEnv
from alphalob.execution.algos import (
    AlmgrenChrissExecutor,
    TWAPExecutor,
    VWAPExecutor,
    compute_almgren_chriss_trajectory,
    fit_vwap_profile,
)
from alphalob.execution.is_metrics import (
    compute_implementation_shortfall,
    compute_paired_is_stats,
)
from alphalob.execution.rl_agent import (
    PPOExecutionAgent,
    evaluate_execution_suite,
    train_rl_executor,
)
from alphalob.execution.rl_env import N_ACTIONS, OBS_DIM, OptimalExecutionEnv
from alphalob.schema import (
    CRYPTO_TRADES_SCHEMA,
    EXECUTION_IS_SCHEMA,
    FILL_RECORD_DTYPE,
    SIDE_ASK,
    SIDE_BID,
    validate_polars_schema,
)
from alphalob.sim.lob_sim import generate_lob_events


# ---------------------------------------------------------------------------
# Synthetic Real-Anchor Trade & L2 Event Helpers
# ---------------------------------------------------------------------------


def _make_synthetic_trades(
    date_str: str = "2024-12-01",
    hour_utc: int = 10,
    duration_sec: int = 120,
    n_trades: int = 240,
    base_price: float = 95000.0,
    seed: int = 42,
) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    base_dt = dt.datetime.strptime(date_str, "%Y-%m-%d").replace(
        hour=hour_utc, tzinfo=dt.timezone.utc
    )
    t0_ms = int(base_dt.timestamp() * 1000)

    offsets_ms = np.linspace(0, duration_sec * 1000, n_trades, dtype=np.int64)
    ts_ms = t0_ms + offsets_ms
    steps = rng.choice([-0.2, -0.1, 0.0, 0.1, 0.2], size=n_trades)
    prices = np.round(base_price + np.cumsum(steps), 1)
    qtys = rng.uniform(0.05, 0.35, size=n_trades)
    is_buyer_maker = rng.random(size=n_trades) < 0.5

    df = pl.DataFrame(
        {
            "ts_ms": ts_ms,
            "price": prices,
            "qty": qtys,
            "is_buyer_maker": is_buyer_maker,
        },
        schema=CRYPTO_TRADES_SCHEMA,
    )
    return df


def _make_sim_params(tick_size: float = 0.1) -> SimulatorParams:
    return SimulatorParams(
        tick_size=tick_size,
        n_levels=15,
        lambda0=4.0,
        alpha=0.35,
        theta=0.40,
        base_spread_ticks=1,
        impact_coef=0.05,
        mean_trade_rate_per_sec=2.0,
        mean_trade_qty=0.20,
    )


def _make_simulated_episodes(
    n_episodes: int = 4,
    date_str: str = "2024-12-01",
    split: str = "train",
    horizon_sec: int = 60,
    interval_sec: int = 10,
    seed: int = 42,
) -> tuple[list[dict], dict[str, pl.DataFrame]]:
    params = _make_sim_params()
    episodes: list[dict] = []
    trades_list: list[pl.DataFrame] = []

    for i in range(n_episodes):
        trades_df = _make_synthetic_trades(
            date_str=date_str,
            hour_utc=(6 + i * 3) % 24,
            duration_sec=horizon_sec + 20,
            n_trades=220,
            base_price=95000.0 + i * 50.0,
            seed=seed + i * 17,
        )
        trades_list.append(trades_df)
        events = generate_lob_events(trades_df, params=params, seed=seed + i * 31)
        start_ts_ns = int(events[0]["ts_ns"]) + 5_000_000_000  # 5s warm-up for causal vol
        side = int(SIDE_BID) if i % 2 == 0 else int(SIDE_ASK)
        episodes.append(
            {
                "episode_id": f"{date_str}_ep_{i:02d}",
                "date": date_str,
                "split": split,
                "events": events,
                "start_ts_ns": start_ts_ns,
                "horizon_ns": horizon_sec * 1_000_000_000,
                "decision_interval_ns": interval_sec * 1_000_000_000,
                "side": side,
                "participation_rate": 0.10,
                "target_qty": 2.0,
                "tick_size": params.tick_size,
            }
        )

    all_day_trades = pl.concat(trades_list, how="vertical").sort("ts_ms")
    return episodes, {date_str: all_day_trades}


# ---------------------------------------------------------------------------
# 1. Implementation Shortfall Sign & Paired Bootstrap Tests
# ---------------------------------------------------------------------------


def test_is_sign_conventions_buy_and_sell() -> None:
    tick_size = 0.1
    arrival_price = 100.0  # tick 1000

    # BUY paying above arrival (100.2 -> +20 bps slippage)
    fills_buy_slip = np.zeros(2, dtype=FILL_RECORD_DTYPE)
    fills_buy_slip["price_tick"] = [1001, 1003]  # 100.1 (qty 1), 100.3 (qty 1) => vwap 100.2
    fills_buy_slip["qty"] = [1.0, 1.0]
    fills_buy_slip["side"] = SIDE_BID
    fills_buy_slip["is_maker"] = [1, 0]

    res = compute_implementation_shortfall(
        fills_buy_slip, target_qty=2.0, side=SIDE_BID, arrival_price=arrival_price, tick_size=tick_size
    )
    assert math.isclose(res["filled_qty"], 2.0)
    assert math.isclose(res["fill_ratio"], 1.0)
    assert math.isclose(res["exec_vwap"], 100.2, rel_tol=1e-9)
    assert math.isclose(res["is_bps"], 20.0, rel_tol=1e-9)
    assert math.isclose(res["maker_ratio"], 0.5)

    # BUY paying below arrival (99.9 -> -10 bps price improvement)
    fills_buy_imp = np.zeros(1, dtype=FILL_RECORD_DTYPE)
    fills_buy_imp["price_tick"] = [999]
    fills_buy_imp["qty"] = [2.0]
    res_imp = compute_implementation_shortfall(
        fills_buy_imp, target_qty=2.0, side=SIDE_BID, arrival_price=arrival_price, tick_size=tick_size
    )
    assert math.isclose(res_imp["is_bps"], -10.0, rel_tol=1e-9)

    # SELL selling below arrival (99.8 -> +20 bps slippage)
    fills_sell_slip = np.zeros(1, dtype=FILL_RECORD_DTYPE)
    fills_sell_slip["price_tick"] = [998]
    fills_sell_slip["qty"] = [4.0]
    res_sell_slip = compute_implementation_shortfall(
        fills_sell_slip,
        target_qty=4.0,
        side=SIDE_ASK,
        arrival_price=arrival_price,
        tick_size=tick_size,
    )
    assert math.isclose(res_sell_slip["is_bps"], 20.0, rel_tol=1e-9)

    # SELL selling above arrival (100.3 -> -30 bps price improvement)
    fills_sell_imp = np.zeros(1, dtype=FILL_RECORD_DTYPE)
    fills_sell_imp["price_tick"] = [1003]
    fills_sell_imp["qty"] = [4.0]
    res_sell_imp = compute_implementation_shortfall(
        fills_sell_imp,
        target_qty=4.0,
        side=SIDE_ASK,
        arrival_price=arrival_price,
        tick_size=tick_size,
    )
    assert math.isclose(res_sell_imp["is_bps"], -30.0, rel_tol=1e-9)


def test_is_unfilled_remainder_anti_gaming() -> None:
    tick_size = 0.1
    arrival_price = 100.0

    # Half filled at arrival (0 bps), half unfilled, terminal moved adversely to 101.0 (+100 bps)
    fills_half = np.zeros(1, dtype=FILL_RECORD_DTYPE)
    fills_half["price_tick"] = [1000]
    fills_half["qty"] = [5.0]
    res_adv = compute_implementation_shortfall(
        fills_half,
        target_qty=10.0,
        side=SIDE_BID,
        arrival_price=arrival_price,
        tick_size=tick_size,
        terminal_price=101.0,
    )
    # 0.5 * 0 + 0.5 * 100 = 50 bps
    assert math.isclose(res_adv["is_bps"], 50.0, rel_tol=1e-9)
    assert math.isclose(res_adv["opportunity_cost_bps"], 50.0, rel_tol=1e-9)

    # Zero fills when price moved favorably (99.0 for BUY): MUST NOT get -100 bps fake profit!
    empty_fills = np.empty(0, dtype=FILL_RECORD_DTYPE)
    res_fav_unfilled = compute_implementation_shortfall(
        empty_fills,
        target_qty=10.0,
        side=SIDE_BID,
        arrival_price=arrival_price,
        tick_size=tick_size,
        terminal_price=99.0,
    )
    assert res_fav_unfilled["is_bps"] >= 0.0
    assert math.isclose(res_fav_unfilled["fill_ratio"], 0.0)


def test_paired_is_stats_ci_and_determinism() -> None:
    rng = np.random.default_rng(7)
    n = 40
    base_is = rng.normal(5.0, 1.5, size=n)
    # Candidate consistently improves by ~1.5 bps
    cand_is = base_is - rng.normal(1.5, 0.3, size=n)

    rows = []
    for i in range(n):
        rows.append(
            {"episode_id": f"ep_{i:02d}", "algo": "twap", "is_bps": float(base_is[i]), "fill_ratio": 1.0}
        )
        rows.append(
            {"episode_id": f"ep_{i:02d}", "algo": "rl_ppo", "is_bps": float(cand_is[i]), "fill_ratio": 0.995}
        )
    df = pl.DataFrame(rows)

    stats1 = compute_paired_is_stats(df, candidate_algo="rl_ppo", baseline_algo="twap", n_boot=500, seed=42)
    # Reverse row order: must produce identical output
    stats2 = compute_paired_is_stats(df.reverse(), candidate_algo="rl_ppo", baseline_algo="twap", n_boot=500, seed=42)

    assert stats1 == stats2
    assert stats1["n_episodes"] == n
    assert stats1["mean_reduction_bps"] > 1.0
    assert stats1["ci95_low"] > 0.0
    assert stats1["ci95_low"] <= stats1["mean_reduction_bps"] <= stats1["ci95_high"]
    assert math.isclose(stats1["mean_baseline_fill_ratio"], 1.0)
    assert math.isclose(stats1["mean_candidate_fill_ratio"], 0.995)


# ---------------------------------------------------------------------------
# 2. Baseline Executors: TWAP, VWAP, Almgren-Chriss
# ---------------------------------------------------------------------------


def test_almgren_chriss_trajectory_exact_math_and_limits() -> None:
    X = 100.0
    N = 10
    T = 300.0
    sigma = 2.0
    eta = 0.05
    lam = 1e-4

    traj = compute_almgren_chriss_trajectory(X, N, T, sigma=sigma, eta=eta, risk_aversion=lam)
    kappa = math.sqrt(lam * (sigma ** 2) / eta)
    t_grid = np.linspace(0.0, T, N + 1)
    expected = X * np.sinh(kappa * (T - t_grid)) / math.sinh(kappa * T)

    assert np.allclose(traj, expected, rtol=1e-12, atol=1e-12)
    slices = -np.diff(traj)
    # Strictly front-loaded when lambda > 0
    assert slices[0] > slices[-1] > 0.0
    assert np.all(np.diff(slices) < 0.0)

    # Higher risk aversion => strictly more front-loaded
    traj_hi = compute_almgren_chriss_trajectory(X, N, T, sigma=sigma, eta=eta, risk_aversion=lam * 10.0)
    assert (-np.diff(traj_hi))[0] > slices[0]

    # Linear limit as kappa * T -> 0
    traj_lin = compute_almgren_chriss_trajectory(X, N, T, sigma=sigma, eta=eta, risk_aversion=0.0)
    assert np.allclose(traj_lin, X * (1.0 - t_grid / T), rtol=1e-12, atol=1e-12)

    # Overflow safety for extreme kappa * T > 500
    traj_extreme = compute_almgren_chriss_trajectory(X, N, T, sigma=100.0, eta=1e-4, risk_aversion=1.0)
    assert np.all(np.isfinite(traj_extreme))
    assert math.isclose(traj_extreme[0], X)
    assert math.isclose(traj_extreme[-1], 0.0)


def test_fit_vwap_profile_and_test_date_lock() -> None:
    train_df = _make_synthetic_trades(date_str="2024-12-01", hour_utc=8, n_trades=120, seed=1)
    profile = fit_vwap_profile({"2024-12-01": train_df}, n_buckets=24)
    assert profile["weights"].shape == (24,)
    assert math.isclose(float(np.sum(profile["weights"])), 1.0, rel_tol=1e-12)
    assert np.all(profile["weights"] > 0.0)
    # Hour 8 bucket should have highest weight
    assert int(np.argmax(profile["weights"])) == 8

    # Passing tuple (trades_df, depth_df) format also works
    profile_tup = fit_vwap_profile({"2024-12-01": (train_df, None)}, n_buckets=24)
    assert np.allclose(profile["weights"], profile_tup["weights"])

    # Test-date key MUST raise PermissionError
    with pytest.raises(PermissionError):
        fit_vwap_profile({"2024-12-08": train_df})

    # Disguised test-date timestamps under train key MUST raise PermissionError
    test_ts_df = _make_synthetic_trades(date_str="2024-12-09", hour_utc=8, n_trades=50, seed=2)
    with pytest.raises(PermissionError):
        fit_vwap_profile({"2024-12-01": test_ts_df})


def test_baseline_executors_run_on_simulated_lob_high_fill_ratio() -> None:
    episodes, train_trades = _make_simulated_episodes(n_episodes=2, horizon_sec=60, interval_sec=10)
    vwap_profile = fit_vwap_profile(train_trades, n_buckets=24)

    executors = [
        TWAPExecutor(),
        VWAPExecutor(vwap_profile=vwap_profile),
        AlmgrenChrissExecutor(eta=0.0005, risk_aversion=1e-6),
    ]

    for ep in episodes:
        for ex in executors:
            env = InteractiveLOBEnv(
                tick_size=ep["tick_size"],
                queue_model_id="prob_power",
                order_latency_ns=5_000_000,
                feed_latency_ns=5_000_000,
                seed=42,
            )
            res = ex.execute_episode(
                env=env,
                events=ep["events"],
                start_ts_ns=ep["start_ts_ns"],
                horizon_ns=ep["horizon_ns"],
                decision_interval_ns=ep["decision_interval_ns"],
                side=ep["side"],
                target_qty=ep["target_qty"],
                tick_size=ep["tick_size"],
            )
            assert res["algo"] == ex.algo_name
            assert res["fill_ratio"] >= 0.99, f"{ex.algo_name} fill_ratio={res['fill_ratio']}"
            assert math.isfinite(res["is_bps"])
            assert math.isfinite(res["exec_vwap"])
            assert math.isclose(sum(res["slice_schedule"]), ep["target_qty"], rel_tol=1e-6)


# ---------------------------------------------------------------------------
# 3. OptimalExecutionEnv Causal Observation & Reward Telescoping
# ---------------------------------------------------------------------------


def test_rl_env_strict_causal_observation_and_completion() -> None:
    episodes, _ = _make_simulated_episodes(n_episodes=1, horizon_sec=60, interval_sec=10)
    ep = episodes[0]
    ev_orig = ep["events"].copy()

    # Feed latency = 50ms. Perturb ALL events after (step1_ts - 50ms) and verify obs at step1 is bit-exact!
    latency_ms = 50.0
    lat_ns = int(latency_ms * 1_000_000)
    start_ts_ns = ep["start_ts_ns"]
    step1_ts_ns = start_ts_ns + ep["decision_interval_ns"]

    ev_pert = ev_orig.copy()
    # Perturb everything strictly after observed cutoff (step1_ts_ns - lat_ns)
    future_mask = ev_pert["ts_ns"] > (step1_ts_ns - lat_ns)
    assert int(np.sum(future_mask)) > 10
    ev_pert["price_tick"][future_mask] += 500
    ev_pert["qty"][future_mask] *= 10.0

    env_a = OptimalExecutionEnv(
        horizon_seconds=60.0,
        decision_interval_seconds=10.0,
        side=ep["side"],
        target_qty=ep["target_qty"],
        latency_ms=latency_ms,
        queue_model="prob_power",
        tick_size=ep["tick_size"],
        seed=42,
    )
    env_b = OptimalExecutionEnv(
        horizon_seconds=60.0,
        decision_interval_seconds=10.0,
        side=ep["side"],
        target_qty=ep["target_qty"],
        latency_ms=latency_ms,
        queue_model="prob_power",
        tick_size=ep["tick_size"],
        seed=42,
    )

    obs_a0 = env_a.reset(events=ev_orig, start_ts_ns=start_ts_ns)
    obs_b0 = env_b.reset(events=ev_pert, start_ts_ns=start_ts_ns)
    assert obs_a0.shape == (OBS_DIM,)
    assert obs_a0.dtype == np.float32
    assert np.array_equal(obs_a0, obs_b0)

    # Take passive action 0 (0.5x passive touch).
    # At step 1, both envs may have different fills during (step1_ts - lat_ns, step1_ts] on exchange,
    # so check purely market-feed features [spread_bps, top5_depth_imbalance, recent_vol_bps, signed_drift_bps]
    # are bit-exact identical because feed_latency hides all perturbed future events!
    obs_a1, _, done_a, info_a = env_a.step(0)
    obs_b1, _, done_b, info_b = env_b.step(0)
    assert not done_a and not done_b
    assert info_a["observed_ts_ns"] <= step1_ts_ns - lat_ns
    assert np.array_equal(obs_a1[2:], obs_b1[2:])

    # Complete full episode with passive-only action 0 -> final-step sweep guarantees ~100% completion
    total_rew = 0.0
    obs = env_a.reset(events=ev_orig, start_ts_ns=start_ts_ns)
    done = False
    while not done:
        assert obs.shape == (OBS_DIM,)
        assert np.all(np.isfinite(obs))
        assert 0.0 <= obs[0] <= 1.0
        assert 0.0 <= obs[1] <= 1.0
        assert -1.0 <= obs[3] <= 1.0
        obs, rew, done, _ = env_a.step(0)
        total_rew += rew

    res = env_a.get_episode_result()
    assert res["fill_ratio"] >= 0.99
    # When fully filled, cumulative reward == -is_bps exactly
    assert math.isclose(total_rew, -res["is_bps"], abs_tol=1e-4)


# ---------------------------------------------------------------------------
# 4. Test-Period Lock & PPO Training + Evaluation Suite
# ---------------------------------------------------------------------------


def test_train_rl_executor_test_period_lock() -> None:
    train_eps, _ = _make_simulated_episodes(n_episodes=1, date_str="2024-12-01", split="train")

    # Case 1: split == "test"
    bad_split_ep = dict(train_eps[0], split="test")
    with pytest.raises(PermissionError):
        train_rl_executor([bad_split_ep], cfg={"total_updates": 1})

    # Case 2: date in configs/data.yaml test_dates even if split == "train"
    bad_date_ep = dict(train_eps[0], date="2024-12-08", split="train")
    with pytest.raises(PermissionError):
        train_rl_executor([bad_date_ep], cfg={"total_updates": 1})

    # Case 3: disguised timestamps from 2024-12-09 under train metadata
    test_ts_eps, _ = _make_simulated_episodes(n_episodes=1, date_str="2024-12-09", split="train")
    disguised = dict(test_ts_eps[0], date="2024-12-01", split="train")
    with pytest.raises(PermissionError):
        train_rl_executor([disguised], cfg={"total_updates": 1})


def test_ppo_training_and_evaluation_suite_schema_and_sweeps() -> None:
    train_eps, train_trades = _make_simulated_episodes(
        n_episodes=4, date_str="2024-12-01", split="train", horizon_sec=45, interval_sec=15, seed=101
    )
    vwap_profile = fit_vwap_profile(train_trades, n_buckets=24)

    fast_cfg = {
        "hidden_dim": 32,
        "lr": 1e-3,
        "epochs_per_update": 2,
        "total_updates": 4,
        "episodes_per_update": 2,
        "device": "cpu",
    }
    agent = train_rl_executor(train_eps, cfg=fast_cfg, seed=42)
    assert isinstance(agent, PPOExecutionAgent)
    assert len(agent.training_history) == 4
    assert agent.train_dates == ["2024-12-01"]

    # Quick CUDA compatibility check if GPU available
    if torch.cuda.is_available():
        cuda_agent = PPOExecutionAgent(hidden_dim=16, device="cuda", seed=42)
        act_c = cuda_agent.act(np.zeros(OBS_DIM, dtype=np.float32), deterministic=True)
        assert 0 <= act_c < N_ACTIONS

    latencies = (1.0, 5.0, 20.0)
    queue_models = ("risk_averse", "proportional", "prob_power")

    is_df, summary = evaluate_execution_suite(
        episodes=train_eps,
        vwap_profile=vwap_profile,
        rl_agent=agent,
        latencies_ms=latencies,
        queue_models=queue_models,
        allow_test=False,
        seed=42,
        n_boot=200,
    )

    # Strict schema conformance
    validate_polars_schema(is_df, EXECUTION_IS_SCHEMA)

    # Unique (lat, qm) configs = 3 latencies (at prob_power) + 2 other qms (at 5.0) = 5 configs
    # 5 configs * 4 episodes * 4 algos = 80 rows
    assert is_df.height == 5 * len(train_eps) * 4
    assert set(is_df["algo"].unique().to_list()) == {"twap", "vwap", "almgren_chriss", "rl_ppo"}
    assert float(is_df["fill_ratio"].min()) >= 0.95
    assert bool(is_df["is_bps"].is_finite().all())

    # Disclosure & sensitivity structure
    assert summary["simulated"] is True
    assert "disclosure" in summary and "simulated" in summary["disclosure"].lower()
    assert summary["n_episodes"] == len(train_eps)
    assert set(summary["by_algo"].keys()) == {"twap", "vwap", "almgren_chriss", "rl_ppo"}
    assert set(summary["paired_vs_twap"].keys()) == {"vwap", "almgren_chriss", "rl_ppo"}
    assert set(summary["latency_sensitivity"].keys()) == {str(float(x)) for x in latencies}
    assert set(summary["queue_model_sensitivity"].keys()) == set(queue_models)

    # evaluate_execution_suite MUST block test episodes unless allow_test=True
    test_eps, _ = _make_simulated_episodes(
        n_episodes=1, date_str="2024-12-08", split="test", horizon_sec=30, interval_sec=15, seed=99
    )
    with pytest.raises(PermissionError):
        evaluate_execution_suite(
            episodes=test_eps,
            vwap_profile=vwap_profile,
            rl_agent=agent,
            latencies_ms=(5.0,),
            queue_models=("prob_power",),
            allow_test=False,
        )

    test_df, test_summary = evaluate_execution_suite(
        episodes=test_eps,
        vwap_profile=vwap_profile,
        rl_agent=agent,
        latencies_ms=(5.0,),
        queue_models=("prob_power",),
        allow_test=True,
        n_boot=100,
    )
    validate_polars_schema(test_df, EXECUTION_IS_SCHEMA)
    assert test_summary["simulated"] is True
    assert test_df.height == 4


def test_ppo_determinism_and_save_load(tmp_path) -> None:
    train_eps, _ = _make_simulated_episodes(
        n_episodes=2, date_str="2024-12-01", split="train", horizon_sec=30, interval_sec=10, seed=55
    )
    cfg = {
        "hidden_dim": 16,
        "lr": 1e-3,
        "epochs_per_update": 2,
        "total_updates": 2,
        "episodes_per_update": 2,
        "device": "cpu",
    }
    agent_a = train_rl_executor(train_eps, cfg=cfg, seed=123)
    agent_b = train_rl_executor(train_eps, cfg=cfg, seed=123)

    sample_obs = np.array([0.8, 0.7, 0.2, 0.15, 0.5, -0.3], dtype=np.float32)
    a1, lp1, v1 = agent_a.select_action(sample_obs, deterministic=True)
    a2, lp2, v2 = agent_b.select_action(sample_obs, deterministic=True)
    assert a1 == a2
    assert math.isclose(lp1, lp2, rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(v1, v2, rel_tol=1e-6, abs_tol=1e-6)

    ckpt = tmp_path / "ppo_exec.pt"
    agent_a.save(ckpt)
    loaded = PPOExecutionAgent.load(ckpt, device="cpu")
    a3, lp3, v3 = loaded.select_action(sample_obs, deterministic=True)
    assert a3 == a1
    assert math.isclose(lp3, lp1, rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(v3, v1, rel_tol=1e-6, abs_tol=1e-6)
    assert loaded.train_dates == agent_a.train_dates


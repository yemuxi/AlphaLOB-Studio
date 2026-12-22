"""Single-pass out-of-sample final evaluation script for AlphaLOB-Studio.

STRICT TEST-PERIOD LOCK:
- This is the ONLY script in the entire repository permitted to pass `allow_test=True`.
- Loads frozen artifacts from `data/processed/artifacts/` (ZERO retraining, ZERO
  hyperparameter tuning, ZERO factor selection on test splits).
- Reports all out-of-sample metrics truthfully with full provenance metadata.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import inspect
import json
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from alphalob.backtest.attribution import run_full_backtest_and_attribution
from alphalob.config import compute_config_hash, get_git_commit, load_yaml
from alphalob.data.ashare import load_ashare_split
from alphalob.data.crypto import load_crypto_split
from alphalob.execution.rl_agent import PPOExecutionAgent, evaluate_execution_suite
from alphalob.factors.ops import polars_to_panel_tensors
from alphalob.factors.price_volume import (
    compute_forward_excess_label,
    compute_min5_intraday_features,
)
from alphalob.factors.registry import (
    compute_all_registered_factors,
    cross_sectional_normalize,
)
from alphalob.models.ensemble import (
    ABLATION_MODEL_ORDER,
    ABLATION_SCHEMA,
    _compute_ablation_metrics,
    _join_label_and_pack,
    _pack_prediction_frame,
)
from alphalob.portfolio.optimizer import optimize_portfolio_series
from alphalob.schema import (
    ASHARE_DAILY_SCHEMA,
    ASHARE_UNIVERSE_SCHEMA,
    CRYPTO_DEPTH_SCHEMA,
    CRYPTO_TRADES_SCHEMA,
    PREDICTION_SCHEMA,
    cast_polars_schema,
    validate_polars_schema,
)
from scripts.run_pipeline import build_crypto_episodes


def _ensure_fast_smoke_ashare_test(
    proc_dir: Path,
    data_cfg: dict[str, Any],
    seed: int = 42,
) -> None:
    """Append synthetic test-period rows strictly for --fast-smoke when test dates are absent."""
    splits = data_cfg["splits"]
    test_start = dt.date.fromisoformat(str(splits["test_start"]))
    test_end = dt.date.fromisoformat(str(splits["test_end"]))

    daily_path = proc_dir / "daily.parquet"
    univ_path = proc_dir / "universe.parquet"
    existing_daily = pl.read_parquet(daily_path)
    if existing_daily.filter(pl.col("date") >= test_start).height > 0:
        return

    rng = np.random.default_rng(int(seed) + 777)
    test_dates: list[dt.date] = []
    cur = test_start
    while cur <= test_end and len(test_dates) < 45:
        if cur.weekday() < 5:
            test_dates.append(cur)
        cur += dt.timedelta(days=1)

    last_day = existing_daily.sort(["code", "date"]).group_by("code", maintain_order=True).last()
    codes = last_day["code"].to_list()
    last_closes = last_day["close"].to_numpy()
    last_mcaps = last_day["float_mktcap"].to_numpy()
    last_pbs = last_day["pb_mrq"].to_numpy()
    last_inds = last_day["industry"].to_list()
    n_stocks = len(codes)

    rows: list[dict[str, Any]] = []
    univ_rows: list[dict[str, Any]] = []
    for idx, code in enumerate(codes):
        prev_c = float(last_closes[idx])
        base_mcap = float(last_mcaps[idx])
        pb = float(last_pbs[idx])
        ind = str(last_inds[idx])
        for d in test_dates:
            r = float(rng.normal(0.0002, 0.018))
            c = max(0.5, prev_c * float(np.exp(r)))
            o = float(c * (1.0 + rng.normal(0.0, 0.004)))
            h = float(max(o, c) * (1.0 + abs(rng.normal(0.0, 0.008))))
            lo = float(min(o, c) * (1.0 - abs(rng.normal(0.0, 0.008))))
            vwap = float((o + h + lo + c) / 4.0)
            turn = float(np.clip(rng.lognormal(-4.0, 0.5), 0.001, 0.25))
            mcap = base_mcap * (c / max(float(last_closes[idx]), 0.1))
            vol = float(max(1e4, (mcap / max(c, 0.1)) * turn))
            amt = vol * vwap
            rows.append(
                {
                    "date": d,
                    "code": code,
                    "open": o,
                    "high": h,
                    "low": lo,
                    "close": c,
                    "pre_close": prev_c,
                    "vwap": vwap,
                    "adj_factor": 1.0,
                    "adj_open": o,
                    "adj_high": h,
                    "adj_low": lo,
                    "adj_close": c,
                    "adj_vwap": vwap,
                    "volume": vol,
                    "amount": amt,
                    "turn": turn,
                    "float_mktcap": float(mcap),
                    "pe_ttm": 15.0,
                    "pb_mrq": pb,
                    "industry": ind,
                    "is_st": False,
                    "is_suspended": False,
                    "is_limit_up": False,
                    "is_limit_down": False,
                    "is_one_word_up": False,
                    "is_one_word_down": False,
                    "is_anomaly": False,
                }
            )
            univ_rows.append(
                {
                    "date": d,
                    "code": code,
                    "in_hs300": True,
                    "in_zz500": False,
                    "bench_weight": 1.0 / n_stocks,
                }
            )
            prev_c = c

    new_daily = cast_polars_schema(pl.DataFrame(rows), ASHARE_DAILY_SCHEMA)
    merged_daily = pl.concat([existing_daily, new_daily], how="vertical").sort(["date", "code"])
    merged_daily.write_parquet(daily_path)

    if univ_path.exists():
        existing_univ = pl.read_parquet(univ_path)
        new_univ = cast_polars_schema(pl.DataFrame(univ_rows), ASHARE_UNIVERSE_SCHEMA)
        pl.concat([existing_univ, new_univ], how="vertical").sort(["date", "code"]).write_parquet(
            univ_path
        )


def _ensure_fast_smoke_crypto_test(
    raw_crypto_dir: Path,
    data_cfg: dict[str, Any],
    seed: int = 42,
) -> dict[str, Any]:
    """Synthesize minimal test-split crypto parquets strictly for --fast-smoke if absent."""
    crypto_cfg = copy.deepcopy(data_cfg["crypto"])
    symbol = str(crypto_cfg.get("symbol", "BTCUSDT"))
    test_dates = [str(d) for d in crypto_cfg.get("test_dates", [])][:2]
    crypto_cfg["test_dates"] = test_dates

    t_dir = raw_crypto_dir / "aggTrades" / symbol
    d_dir = raw_crypto_dir / "bookDepth" / symbol
    t_dir.mkdir(parents=True, exist_ok=True)
    d_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(int(seed) + 888)
    for day_i, d_str in enumerate(test_dates):
        tp = t_dir / f"{d_str}.parquet"
        dp = d_dir / f"{d_str}.parquet"
        if tp.exists() and dp.exists():
            continue
        base_dt = dt.datetime.fromisoformat(f"{d_str}T00:00:00+00:00")
        base_ms = int(base_dt.timestamp() * 1000)
        n_trades = 4_000
        ts_ms = base_ms + np.sort(rng.integers(0, 7_200_000, size=n_trades, dtype=np.int64))
        steps = rng.choice([-0.2, -0.1, 0.0, 0.1, 0.2], size=n_trades)
        prices = np.round(97_000.0 + day_i * 40.0 + np.cumsum(steps), 1)
        qtys = np.clip(rng.exponential(0.18, size=n_trades), 0.005, 3.0)
        is_bm = rng.random(size=n_trades) < 0.5
        pl.DataFrame(
            {"ts_ms": ts_ms, "price": prices, "qty": qtys, "is_buyer_maker": is_bm},
            schema=CRYPTO_TRADES_SCHEMA,
        ).write_parquet(tp)

        pcts = [-5.0, -4.0, -3.0, -2.0, -1.0, 1.0, 2.0, 3.0, 4.0, 5.0]
        d_rows: list[dict[str, Any]] = []
        for s_idx in range(12):
            snap_ms = base_ms + s_idx * 600_000
            for pct in pcts:
                k = abs(pct)
                cum_d = float(15.0 * (1.0 - np.exp(-0.45 * k)) / 0.45 + 10.0)
                d_rows.append(
                    {
                        "ts_ms": snap_ms,
                        "percentage": float(pct),
                        "depth": cum_d,
                        "notional": cum_d * 97_000.0,
                    }
                )
        pl.DataFrame(d_rows, schema=CRYPTO_DEPTH_SCHEMA).write_parquet(dp)

    out_cfg = copy.deepcopy(data_cfg)
    out_cfg["crypto"] = crypto_cfg
    return out_cfg


def run_final_eval(
    profile: str = "mvp",
    fast_smoke: bool = False,
    seed: int = 42,
    data_dir: Path | None = None,
    artifacts_dir: Path | None = None,
    reports_dir: Path | None = None,
) -> dict[str, Any]:
    """Run frozen single-pass test evaluation across A-share and Crypto L2 tracks."""
    data_cfg = load_yaml("data")
    factors_cfg = load_yaml("factors")
    portfolio_cfg = copy.deepcopy(load_yaml("portfolio"))
    exec_cfg = load_yaml("exec")

    base_data = Path(data_dir) if data_dir is not None else (PROJECT_ROOT / "data")
    ashare_proc_dir = base_data / "processed" / "ashare"
    crypto_raw_dir = base_data / "raw" / "crypto"
    art_dir = (
        Path(artifacts_dir)
        if artifacts_dir is not None
        else (base_data / "processed" / "artifacts")
    )
    rep_dir = Path(reports_dir) if reports_dir is not None else (PROJECT_ROOT / "reports")
    rep_dir.mkdir(parents=True, exist_ok=True)

    # Load frozen artifacts (ZERO retraining on test)
    manifest_path = art_dir / "pipeline_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Frozen pipeline artifacts missing ({manifest_path}). Run scripts/run_pipeline.py first."
        )
    pipe_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    provisional = bool(pipe_manifest.get("provisional", profile == "mvp" or fast_smoke))

    with (art_dir / "factor_pool.pkl").open("rb") as fh:
        pool = pickle.load(fh)
    with (art_dir / "models_bundle.pkl").open("rb") as fh:
        models_bundle = pickle.load(fh)
    selected_kappa = models_bundle.get("selected_kappa")
    if selected_kappa is not None:
        portfolio_cfg.setdefault("portfolio", {})["turnover_penalty_kappa"] = float(
            selected_kappa
        )
    effective_kappa = float(
        portfolio_cfg.get("portfolio", {}).get("turnover_penalty_kappa", 0.01)
    )
    rebal_freq = int(portfolio_cfg.get("backtest", {}).get("rebalance_freq_days", 1))
    with (art_dir / "exec_bundle.pkl").open("rb") as fh:
        exec_bundle = pickle.load(fh)
    rl_agent = PPOExecutionAgent.load(art_dir / "rl_exec_agent.pt", device="cpu")

    git_commit = get_git_commit()
    config_hash = compute_config_hash()

    splits_cfg = data_cfg["splits"]
    test_start = dt.date.fromisoformat(str(splits_cfg["test_start"]))
    test_end = dt.date.fromisoformat(str(splits_cfg["test_end"]))
    horizon = int(splits_cfg.get("label_horizon_days", 5))

    # ------------------------------------------------------------------
    # 1. A-Share Test Evaluation (`allow_test=True`)
    # ------------------------------------------------------------------
    if fast_smoke:
        _ensure_fast_smoke_ashare_test(ashare_proc_dir, data_cfg, seed=seed)

    train_daily = load_ashare_split(ashare_proc_dir, split="train", allow_test=False)
    val_daily = load_ashare_split(ashare_proc_dir, split="val", allow_test=False)
    test_daily = load_ashare_split(ashare_proc_dir, split="test", allow_test=True)
    if test_daily.height == 0:
        raise RuntimeError("A-share test split is empty.")

    # Use tail of train + val purely as strictly causal rolling lookback history (never evaluated as test)
    causal_daily = pl.concat([train_daily, val_daily, test_daily], how="vertical").sort(
        ["code", "date"]
    )
    univ_path = ashare_proc_dir / "universe.parquet"
    full_univ = pl.read_parquet(univ_path) if univ_path.exists() else pl.DataFrame()

    base_daily_cols: list[str] = list(models_bundle["base_daily_cols"])
    min5_cols: list[str] = list(models_bundle.get("min5_cols", []))
    base_model_cols: list[str] = list(models_bundle["base_model_cols"])
    rl_cols: list[str] = list(models_bundle["rl_cols"])
    all_feature_cols: list[str] = list(models_bundle["all_feature_cols"])

    causal_panel = compute_all_registered_factors(causal_daily)
    if min5_cols:
        min5_dir = ashare_proc_dir / "min5"
        if min5_dir.exists():
            m5_parts = [
                compute_min5_intraday_features(pl.read_parquet(mp))
                for mp in sorted(min5_dir.glob("*.parquet"))
            ]
            m5_parts = [p for p in m5_parts if p.height > 0]
            if m5_parts:
                m5_feat = (
                    pl.concat(m5_parts, how="vertical")
                    .unique(subset=["date", "code"], keep="last")
                    .sort(["date", "code"])
                )
                causal_panel = causal_panel.join(m5_feat, on=["date", "code"], how="left")
        for mc in min5_cols:
            if mc not in causal_panel.columns:
                causal_panel = causal_panel.with_columns(pl.lit(None, dtype=pl.Float64).alias(mc))

    wins_k = float(factors_cfg.get("base_factors", {}).get("winsorize_mad_k", 5.0))
    causal_panel = cross_sectional_normalize(
        causal_panel, base_daily_cols + min5_cols, winsorize_mad_k=wins_k
    )
    causal_panel = compute_forward_excess_label(
        causal_panel,
        universe_df=full_univ if not full_univ.is_empty() else None,
        horizon=horizon,
    )

    test_dates = sorted(
        causal_panel.filter(
            (pl.col("date") >= test_start) & (pl.col("date") <= test_end)
        )["date"]
        .unique()
        .to_list()
    )
    ashare_test_range = f"{test_dates[0].isoformat()}..{test_dates[-1].isoformat()}"

    # 1a. Evaluate frozen AlphaFactorPool on test split (`allow_test=True`)
    te_base_panel = causal_panel.filter(pl.col("date").is_in(test_dates)).sort(["date", "code"])
    te_tensors, _, _ = polars_to_panel_tensors(
        te_base_panel, [*base_daily_cols, "label"], device="cpu", dtype=torch.float32
    )
    te_label_t = te_tensors.pop("label")
    dsr_bench = float(
        factors_cfg.get("rl_mining", {}).get("multiple_testing", {}).get("dsr_benchmark_sr", 0.0)
    )
    pool_test_eval = pool.evaluate_on_split(
        te_tensors,
        te_label_t,
        split="test",
        allow_test=True,
        sr_benchmark=dsr_bench,
    )
    pool.to_polars().write_parquet(rep_dir / "factor_pool.parquet")

    pool_summary: dict[str, Any] = {
        "oos_mean_rankic": float(pool_test_eval["oos_mean_rankic"]),
        "oos_std_rankic": float(pool_test_eval["oos_std_rankic"]),
        "oos_icir": float(pool_test_eval["oos_icir"]),
        "oos_t_stat": float(pool_test_eval["oos_t_stat"]),
        "oos_p_val": float(pool_test_eval["oos_p_val"]),
        "oos_n_days": int(pool_test_eval["oos_n_days"]),
        "n_factors": int(pool_test_eval["n_factors"]),
        "n_trials": int(pool_test_eval["n_trials"]),
        "dsr_prob": float(pool_test_eval["dsr"]["dsr_prob"]),
        "dsr": pool_test_eval["dsr"],
        "data_range": ashare_test_range,
        "git_commit": git_commit,
        "config_hash": config_hash,
        "provisional": provisional,
    }
    (rep_dir / "factor_pool_summary.json").write_text(
        json.dumps(pool_summary, indent=2), encoding="utf-8"
    )

    # 1b. Run frozen 4-model ablation predictions on test split
    # Keep causal lookback slice (last 100 trading days prior to test_start + test_dates)
    all_causal_dates = sorted(causal_panel["date"].unique().to_list())
    first_te_idx = all_causal_dates.index(test_dates[0])
    hist_start_idx = max(0, first_te_idx - 100)
    eval_window_dates = all_causal_dates[hist_start_idx:]
    eval_window_panel = causal_panel.filter(pl.col("date").is_in(eval_window_dates)).sort(
        ["date", "code"]
    )

    if rl_cols:
        rl_feats_eval = pool.compute_pool_features_polars(
            eval_window_panel, base_daily_cols, device="cpu"
        )
        eval_window_panel = eval_window_panel.join(rl_feats_eval, on=["date", "code"], how="left")
        for rc in rl_cols:
            if rc not in eval_window_panel.columns:
                eval_window_panel = eval_window_panel.with_columns(
                    pl.lit(None, dtype=pl.Float64).alias(rc)
                )

    te_panel = eval_window_panel.filter(pl.col("date").is_in(test_dates)).sort(["date", "code"])
    X_te_base = te_panel.select(base_model_cols).to_numpy()
    X_te_all = te_panel.select(all_feature_cols).to_numpy()

    base_ridge = models_bundle["base_ridge"]
    all_ridge = models_bundle["all_ridge"]
    base_rl_lgbm = models_bundle["base_rl_lgbm"]
    base_rl_gru = models_bundle["base_rl_gru"]
    ensemble = models_bundle["ensemble"]

    pred_base_ridge = _pack_prediction_frame(
        te_panel, base_ridge.predict(X_te_base), "base_ridge", "test", "label"
    )
    pred_ridge_all = _pack_prediction_frame(
        te_panel, all_ridge.predict(X_te_all), "ridge_all", "test", "label"
    )
    pred_lgbm = _pack_prediction_frame(
        te_panel, base_rl_lgbm.predict(X_te_all), "base_rl_lgbm", "test", "label"
    )
    pred_gru_raw = base_rl_gru.predict_panel(eval_window_panel, all_feature_cols, test_dates)
    pred_gru = _join_label_and_pack(pred_gru_raw, te_panel, "base_rl_gru", "test", "label")

    pred_ens_raw = ensemble.predict(
        {"ridge": pred_ridge_all, "lgbm": pred_lgbm, "gru": pred_gru},
        pred_col="pred",
    )
    pred_ens = _join_label_and_pack(pred_ens_raw, te_panel, "ensemble_all", "test", "label")

    test_preds_all = cast_polars_schema(
        pl.concat([pred_base_ridge, pred_lgbm, pred_gru, pred_ens], how="vertical").sort(
            ["model", "split", "date", "code"]
        ),
        PREDICTION_SCHEMA,
    )
    validate_polars_schema(test_preds_all, PREDICTION_SCHEMA)
    test_preds_all.write_parquet(rep_dir / "test_predictions.parquet")

    ablation_rows: list[dict[str, Any]] = list(models_bundle.get("val_ablation_records", []))
    for model_name in ABLATION_MODEL_ORDER:
        sub = test_preds_all.filter(pl.col("model") == model_name)
        if sub.height > 0:
            ablation_rows.append(
                _compute_ablation_metrics(
                    sub, model_name=model_name, split_name="test", horizon=horizon
                )
            )
    ablation_df = cast_polars_schema(pl.DataFrame(ablation_rows), ABLATION_SCHEMA)
    ablation_df.write_csv(rep_dir / "ablation.csv")

    # 1c. Portfolio optimization + full A-share backtest + Barra style attribution
    target_weights_df = optimize_portfolio_series(
        pred_df=pred_ens,
        daily_df=causal_daily,
        universe_df=full_univ,
        cfg=portfolio_cfg,
    )
    bt_attr_kwargs: dict[str, Any] = {
        "target_weights_df": target_weights_df,
        "daily_df": causal_daily,
        "universe_df": full_univ if not full_univ.is_empty() else None,
        "pred_df": pred_ens,
        "cfg": portfolio_cfg,
        "model": "ensemble_all",
    }
    if "end_date" in inspect.signature(run_full_backtest_and_attribution).parameters:
        bt_attr_kwargs["end_date"] = max(test_dates)
    bt_res = run_full_backtest_and_attribution(**bt_attr_kwargs)

    bt_res["equity_df"].write_parquet(rep_dir / "equity_curve.parquet")
    bt_res["cost_sensitivity_df"].write_parquet(rep_dir / "cost_sensitivity.parquet")
    bt_res["barra_daily_df"].write_parquet(rep_dir / "barra_attribution.parquet")
    if bt_res["ic_decay_df"] is not None:
        bt_res["ic_decay_df"].write_parquet(rep_dir / "ic_decay.parquet")
    if bt_res["quantile_daily_df"] is not None:
        bt_res["quantile_daily_df"].write_parquet(rep_dir / "quantile_nav.parquet")

    barra_summary = {
        **bt_res["barra_summary"],
        "data_range": ashare_test_range,
        "git_commit": git_commit,
        "config_hash": config_hash,
        "provisional": provisional,
    }
    (rep_dir / "barra_summary.json").write_text(
        json.dumps(barra_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    cost_bps_two_side = float(
        portfolio_cfg.get("backtest", {}).get("cost_bps_two_side", 30.0)
    )
    backtest_summary: dict[str, Any] = {
        **bt_res["performance"],
        "cost_bps_two_side": cost_bps_two_side,
        "selected_kappa": effective_kappa,
        "rebalance_freq_days": rebal_freq,
        "execution_audit": bt_res["backtest_summary"],
        "ic_summary": bt_res["ic_summary"],
        "n_trials": int(pool_summary["n_trials"]),
        "data_range": ashare_test_range,
        "git_commit": git_commit,
        "config_hash": config_hash,
        "provisional": provisional,
    }
    (rep_dir / "backtest_summary.json").write_text(
        json.dumps(backtest_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # ------------------------------------------------------------------
    # 2. Crypto L2 Test Evaluation (`allow_test=True`)
    # ------------------------------------------------------------------
    crypto_cfg_run = copy.deepcopy(data_cfg)
    if fast_smoke:
        crypto_cfg_run = _ensure_fast_smoke_crypto_test(
            crypto_raw_dir, crypto_cfg_run, seed=seed
        )

    test_crypto = load_crypto_split(
        raw_dir=crypto_raw_dir,
        split="test",
        allow_test=True,
        cfg=crypto_cfg_run,
    )
    crypto_test_dates = sorted(test_crypto.keys())
    crypto_test_range = f"{crypto_test_dates[0]}..{crypto_test_dates[-1]}"

    sim_params = exec_bundle["params"]
    vwap_profile = exec_bundle["vwap_profile"]
    horizon_sec = int(exec_bundle.get("horizon_seconds", 300))
    interval_sec = int(exec_bundle.get("decision_interval_seconds", 15))
    part_rates = list(exec_bundle.get("participation_rates", [0.05, 0.10, 0.15, 0.20]))

    sens_cfg = exec_cfg.get("execution", {}).get("sensitivity", {})
    latencies_ms = [float(x) for x in sens_cfg.get("latencies_ms", [1.0, 5.0, 20.0, 50.0])]
    queue_models = [
        str(x) for x in sens_cfg.get("queue_models", ["risk_averse", "proportional", "prob_power"])
    ]
    cfg_ep_per_day = int(exec_cfg.get("execution", {}).get("episodes_per_day", 24))

    if fast_smoke:
        ep_per_day = 2
        latencies_ms = [1.0, 5.0]
        queue_models = ["risk_averse", "prob_power"]
        n_boot = 200
    elif profile == "mvp":
        ep_per_day = min(cfg_ep_per_day, 8)
        n_boot = 1000
    else:
        ep_per_day = cfg_ep_per_day
        n_boot = 1000

    test_episodes = build_crypto_episodes(
        crypto_split_data=test_crypto,
        params=sim_params,
        split_name="test",
        episodes_per_day=ep_per_day,
        horizon_sec=horizon_sec,
        decision_interval_sec=interval_sec,
        participation_rates=part_rates,
        seed=seed + 10_000,
    )
    if not test_episodes:
        raise RuntimeError("No Crypto L2 test episodes could be constructed.")

    is_df, exec_summary = evaluate_execution_suite(
        episodes=test_episodes,
        vwap_profile=vwap_profile,
        rl_agent=rl_agent,
        latencies_ms=latencies_ms,
        queue_models=queue_models,
        allow_test=True,
        cfg=exec_cfg,
        seed=seed,
        n_boot=n_boot,
    )
    is_df.write_parquet(rep_dir / "execution_is.parquet")

    exec_summary_out: dict[str, Any] = {
        **exec_summary,
        "simulated": True,
        "data_range": f"{crypto_test_range} (Binance BTCUSDT test, simulated L2)",
        "git_commit": git_commit,
        "config_hash": config_hash,
        "provisional": provisional,
    }
    (rep_dir / "execution_summary.json").write_text(
        json.dumps(exec_summary_out, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # ------------------------------------------------------------------
    # 3. Write Final Evaluation Manifest
    # ------------------------------------------------------------------
    final_manifest: dict[str, Any] = {
        "profile": profile,
        "fast_smoke": bool(fast_smoke),
        "provisional": provisional,
        "git_commit": git_commit,
        "config_hash": config_hash,
        "ashare_test_range": ashare_test_range,
        "crypto_test_range": crypto_test_range,
        "selected_kappa": effective_kappa,
        "rebalance_freq_days": rebal_freq,
        "n_trials": int(pool_summary["n_trials"]),
        "simulated_l2": True,
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    (rep_dir / "final_eval_manifest.json").write_text(
        json.dumps(final_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return final_manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AlphaLOB-Studio single-pass OOS final evaluation (allow_test=True)."
    )
    parser.add_argument("--profile", choices=["mvp", "full"], default="mvp")
    parser.add_argument("--fast-smoke", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--artifacts-dir", type=str, default=None)
    parser.add_argument("--reports-dir", type=str, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    manifest = run_final_eval(
        profile=args.profile,
        fast_smoke=args.fast_smoke,
        seed=args.seed,
        data_dir=Path(args.data_dir) if args.data_dir else None,
        artifacts_dir=Path(args.artifacts_dir) if args.artifacts_dir else None,
        reports_dir=Path(args.reports_dir) if args.reports_dir else None,
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

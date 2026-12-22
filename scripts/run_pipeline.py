"""End-to-end training & validation pipeline for AlphaLOB-Studio.

STRICT TEST-PERIOD LOCK:
- This script NEVER passes `allow_test=True` anywhere.
- This script NEVER reads A-share test-period data or Crypto test dates.
- All split boundaries are loaded exclusively from `configs/data.yaml`.
- All learned artifacts are frozen to `data/processed/artifacts/` for single-pass
  out-of-sample evaluation by `scripts/final_eval.py`.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import gc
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

from alphalob.analytics.perf import compute_performance_metrics
from alphalob.backtest.ashare_bt import AShareBacktester
from alphalob.config import compute_config_hash, get_git_commit, load_yaml
from alphalob.data.ashare import (
    cross_check_with_akshare,
    load_ashare_split,
    process_ashare_dataset,
)
from alphalob.data.calibrate import SimulatorParams, run_calibration
from alphalob.data.crypto import load_crypto_split
from alphalob.execution.algos import fit_vwap_profile
from alphalob.execution.rl_agent import train_rl_executor
from alphalob.factors.ops import polars_to_panel_tensors
from alphalob.factors.price_volume import (
    BASE_DAILY_FACTORS,
    compute_forward_excess_label,
    compute_min5_intraday_features,
)
from alphalob.factors.registry import (
    compute_all_registered_factors,
    cross_sectional_normalize,
)
from alphalob.mining.ppo import mine_factors
from alphalob.models.ensemble import (
    ICWeightedEnsemble,
    _join_label_and_pack,
    _pack_prediction_frame,
    run_ablation_study,
)
from alphalob.models.gbm import LightGBMAlphaModel
from alphalob.models.gru import GRUAlphaModel
from alphalob.models.ridge import RidgeAlphaModel
from alphalob.models.splits import fixed_date_split
from alphalob.portfolio.optimizer import optimize_portfolio_series
from alphalob.schema import (
    ASHARE_DAILY_SCHEMA,
    ASHARE_UNIVERSE_SCHEMA,
    CRYPTO_DEPTH_SCHEMA,
    CRYPTO_TRADES_SCHEMA,
    SIDE_ASK,
    SIDE_BID,
    cast_polars_schema,
)
from alphalob.sim.lob_sim import generate_lob_events, slice_trade_window


def _synthesize_fast_smoke_ashare(
    proc_dir: Path,
    reports_dir: Path,
    data_cfg: dict[str, Any],
    seed: int = 42,
) -> None:
    """Create a compact synthetic train+val A-share dataset strictly <= val_end for --fast-smoke."""
    rng = np.random.default_rng(int(seed))
    splits = data_cfg["splits"]
    train_end = dt.date.fromisoformat(str(splits["train_end"]))
    val_start = dt.date.fromisoformat(str(splits["val_start"]))
    val_end = dt.date.fromisoformat(str(splits["val_end"]))

    # Generate ~140 trading days before train_end and ~50 trading days inside [val_start, val_end]
    train_dates: list[dt.date] = []
    cur = train_end
    while len(train_dates) < 140:
        if cur.weekday() < 5:
            train_dates.append(cur)
        cur -= dt.timedelta(days=1)
    train_dates.reverse()

    val_dates: list[dt.date] = []
    cur = val_start
    while cur <= val_end and len(val_dates) < 55:
        if cur.weekday() < 5:
            val_dates.append(cur)
        cur += dt.timedelta(days=1)

    all_dates = train_dates + val_dates
    n_days = len(all_dates)
    n_stocks = 30
    codes = [f"sh.{600000 + i:06d}" for i in range(n_stocks)]
    industries = [f"IND_{i % 5}" for i in range(n_stocks)]

    rows: list[dict[str, Any]] = []
    univ_rows: list[dict[str, Any]] = []
    for idx, code in enumerate(codes):
        rets = rng.normal(0.0003, 0.018, size=n_days)
        closes = 10.0 * np.exp(np.cumsum(rets))
        turns = np.clip(rng.lognormal(-4.0, 0.5, size=n_days), 0.001, 0.25)
        base_mcap = float(rng.uniform(5e9, 8e10))
        pb = float(rng.uniform(0.8, 5.0))
        for t, d in enumerate(all_dates):
            c = float(closes[t])
            pc = float(closes[t - 1]) if t > 0 else c
            o = float(c * (1.0 + rng.normal(0.0, 0.004)))
            h = float(max(o, c) * (1.0 + abs(rng.normal(0.0, 0.008))))
            lo = float(min(o, c) * (1.0 - abs(rng.normal(0.0, 0.008))))
            vwap = float((o + h + lo + c) / 4.0)
            mcap = base_mcap * (c / 10.0)
            vol = float(max(1e4, (mcap / max(c, 0.1)) * turns[t]))
            amt = vol * vwap
            rows.append(
                {
                    "date": d,
                    "code": code,
                    "open": o,
                    "high": h,
                    "low": lo,
                    "close": c,
                    "pre_close": pc,
                    "vwap": vwap,
                    "adj_factor": 1.0,
                    "adj_open": o,
                    "adj_high": h,
                    "adj_low": lo,
                    "adj_close": c,
                    "adj_vwap": vwap,
                    "volume": vol,
                    "amount": amt,
                    "turn": float(turns[t]),
                    "float_mktcap": float(mcap),
                    "pe_ttm": 15.0,
                    "pb_mrq": pb,
                    "industry": industries[idx],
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

    proc_dir.mkdir(parents=True, exist_ok=True)
    daily_df = cast_polars_schema(pl.DataFrame(rows), ASHARE_DAILY_SCHEMA).sort(["date", "code"])
    univ_df = cast_polars_schema(pl.DataFrame(univ_rows), ASHARE_UNIVERSE_SCHEMA).sort(
        ["date", "code"]
    )
    daily_df.write_parquet(proc_dir / "daily.parquet")
    univ_df.write_parquet(proc_dir / "universe.parquet")

    reports_dir.mkdir(parents=True, exist_ok=True)
    quality = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "git_commit": get_git_commit(),
        "config_hash": compute_config_hash(),
        "mode": "fast_smoke_synthetic",
        "daily": {"n_rows": daily_df.height, "n_stocks": n_stocks},
        "universe": {"n_rows": univ_df.height},
        "akshare_cross_check": {"status": "offline_skipped", "reason": "fast_smoke"},
    }
    (reports_dir / "data_quality.json").write_text(
        json.dumps(quality, indent=2), encoding="utf-8"
    )


def _synthesize_fast_smoke_crypto(
    raw_crypto_dir: Path,
    data_cfg: dict[str, Any],
    seed: int = 42,
) -> dict[str, Any]:
    """Synthesize minimal train-split crypto parquets strictly on configured train_dates."""
    rng = np.random.default_rng(int(seed))
    crypto_cfg = copy.deepcopy(data_cfg["crypto"])
    symbol = str(crypto_cfg.get("symbol", "BTCUSDT"))
    train_dates = [str(d) for d in crypto_cfg.get("train_dates", [])][:2]
    crypto_cfg["train_dates"] = train_dates

    t_dir = raw_crypto_dir / "aggTrades" / symbol
    d_dir = raw_crypto_dir / "bookDepth" / symbol
    t_dir.mkdir(parents=True, exist_ok=True)
    d_dir.mkdir(parents=True, exist_ok=True)

    for day_i, d_str in enumerate(train_dates):
        base_dt = dt.datetime.fromisoformat(f"{d_str}T00:00:00+00:00")
        base_ms = int(base_dt.timestamp() * 1000)
        n_trades = 4_000
        # Spread trades across 2 hours so 5-minute windows have rich activity
        ts_offsets = np.sort(rng.integers(0, 7_200_000, size=n_trades, dtype=np.int64))
        ts_ms = base_ms + ts_offsets
        steps = rng.choice([-0.2, -0.1, 0.0, 0.1, 0.2], size=n_trades)
        prices = np.round(96_000.0 + day_i * 50.0 + np.cumsum(steps), 1)
        qtys = np.clip(rng.exponential(0.18, size=n_trades), 0.005, 3.0)
        is_bm = rng.random(size=n_trades) < 0.5
        t_df = pl.DataFrame(
            {"ts_ms": ts_ms, "price": prices, "qty": qtys, "is_buyer_maker": is_bm},
            schema=CRYPTO_TRADES_SCHEMA,
        )
        t_df.write_parquet(t_dir / f"{d_str}.parquet")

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
                        "notional": cum_d * 96_000.0,
                    }
                )
        pl.DataFrame(d_rows, schema=CRYPTO_DEPTH_SCHEMA).write_parquet(
            d_dir / f"{d_str}.parquet"
        )

    out_cfg = copy.deepcopy(data_cfg)
    out_cfg["crypto"] = crypto_cfg
    return out_cfg


def build_crypto_episodes(
    crypto_split_data: dict[str, tuple[pl.DataFrame, pl.DataFrame]],
    params: SimulatorParams,
    split_name: str,
    episodes_per_day: int,
    horizon_sec: int,
    decision_interval_sec: int,
    participation_rates: list[float],
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Build deterministic simulated L2 execution episodes from real Binance trade windows."""
    episodes: list[dict[str, Any]] = []
    # Strictly causal expected window volume from train-calibrated SimulatorParams
    causal_window_vol = max(
        params.mean_trade_rate_per_sec * params.mean_trade_qty * float(horizon_sec),
        1.0,
    )
    ep_counter = 0

    for day_idx, (date_str, (trades_df, _)) in enumerate(sorted(crypto_split_data.items())):
        if trades_df.height < 20:
            continue
        t_min = int(trades_df["ts_ms"][0])
        t_max = int(trades_df["ts_ms"][-1])
        win_ms = int((horizon_sec + 30) * 1000)
        usable_span = t_max - t_min - win_ms
        if usable_span <= 0:
            starts = [t_min]
        else:
            margin = min(300_000, usable_span // 10)
            lo = t_min + margin
            hi = max(lo, t_max - win_ms - margin)
            if episodes_per_day <= 1:
                starts = [lo]
            else:
                starts = [
                    int(x)
                    for x in np.linspace(lo, hi, num=int(episodes_per_day), dtype=np.int64)
                ]

        for slot_i, start_ms in enumerate(starts):
            win_trades = slice_trade_window(
                trades_df, start_ts_ms=int(start_ms), duration_sec=int(horizon_sec + 30)
            )
            if win_trades.height < 10:
                continue
            events = generate_lob_events(
                win_trades,
                params=params,
                seed=int(seed) + day_idx * 100 + slot_i,
                max_trades=min(win_trades.height, 4_000),
            )
            if len(events) < 20:
                continue
            part_rate = float(participation_rates[ep_counter % len(participation_rates)])
            side = int(SIDE_BID) if (ep_counter % 2 == 0) else int(SIDE_ASK)
            target_qty = float(max(0.10, min(part_rate * causal_window_vol, 25.0)))

            episodes.append(
                {
                    "episode_id": f"{split_name}_{date_str}_ep{slot_i:02d}",
                    "date": date_str,
                    "split": split_name,
                    "side": side,
                    "participation_rate": part_rate,
                    "target_qty": target_qty,
                    "events": events,
                    "start_ts_ns": int(events[0]["ts_ns"]),
                    "horizon_seconds": float(horizon_sec),
                    "decision_interval_seconds": float(decision_interval_sec),
                    "tick_size": float(params.tick_size),
                }
            )
            ep_counter += 1

    return episodes


def _prepare_pool_for_pickle(pool: Any) -> Any:
    """Move internal PyTorch tensors on AlphaFactorPool to CPU before serialization."""
    if hasattr(pool, "_factor_tensors"):
        pool._factor_tensors = [t.detach().cpu() for t in pool._factor_tensors]
    if getattr(pool, "_train_label_raw", None) is not None:
        pool._train_label_raw = pool._train_label_raw.detach().cpu()
    if getattr(pool, "_train_label_std", None) is not None:
        pool._train_label_std = pool._train_label_std.detach().cpu()
    return pool


def _load_and_validate_reused_factor_pool(pool_path: Path) -> Any:
    """Load frozen `factor_pool.pkl` and enforce integrity & zero test-period leakage."""
    if not pool_path.exists():
        raise FileNotFoundError(
            f"--reuse-factor-pool requested, but frozen factor pool does not exist: {pool_path}"
        )
    with pool_path.open("rb") as fh:
        pool_cpu = pickle.load(fh)
    n_trials = int(getattr(pool_cpu, "n_trials", 0))
    factors = getattr(pool_cpu, "factors", None)
    if n_trials < 1:
        raise ValueError(
            f"Reused factor pool {pool_path} has invalid n_trials={n_trials} (expected >= 1)."
        )
    if not factors or len(factors) < 1:
        raise ValueError(
            f"Reused factor pool {pool_path} contains no factors (expected >= 1)."
        )
    leaked_indices = [
        idx
        for idx, fac in enumerate(factors)
        if getattr(fac, "test_ic", None) is not None
        or getattr(fac, "test_icir", None) is not None
    ]
    if leaked_indices:
        raise PermissionError(
            f"Test-period lock violation: reused factor pool {pool_path} has "
            f"test_ic/test_icir populated on factor indices {leaked_indices}."
        )
    return _prepare_pool_for_pickle(pool_cpu)


def _move_gru_to_cpu(gru: GRUAlphaModel) -> GRUAlphaModel:
    if gru.model_ is not None:
        gru.model_ = gru.model_.to("cpu")
        gru.model_.eval()
    gru.device_ = torch.device("cpu")
    return gru


def run_pipeline(
    profile: str = "mvp",
    fast_smoke: bool = False,
    seed: int = 42,
    data_dir: Path | None = None,
    artifacts_dir: Path | None = None,
    reports_dir: Path | None = None,
    skip_akshare: bool = False,
    force_cpu: bool = False,
    reuse_factor_pool: bool = False,
) -> dict[str, Any]:
    """Execute strictly train+val end-to-end pipeline and persist frozen artifacts."""
    if profile not in ("mvp", "full"):
        raise ValueError(f"Unsupported profile '{profile}'; expected 'mvp' or 'full'.")

    data_cfg = load_yaml("data")
    factors_cfg = load_yaml("factors")
    models_cfg = load_yaml("models")
    portfolio_cfg = load_yaml("portfolio")
    exec_cfg = load_yaml("exec")

    rebal_freq = int(portfolio_cfg.get("backtest", {}).get("rebalance_freq_days", 1))
    default_kappa = float(
        portfolio_cfg.get("portfolio", {}).get("turnover_penalty_kappa", 0.01)
    )
    raw_kappa_grid = portfolio_cfg.get("portfolio", {}).get("kappa_grid", [default_kappa])
    kappa_grid = [float(k) for k in raw_kappa_grid] if raw_kappa_grid else [default_kappa]
    if fast_smoke:
        kappa_grid = [0.01, 0.15]

    base_data = Path(data_dir) if data_dir is not None else (PROJECT_ROOT / "data")
    ashare_raw_dir = base_data / "raw" / "ashare"
    ashare_proc_dir = base_data / "processed" / "ashare"
    crypto_raw_dir = base_data / "raw" / "crypto"
    art_dir = (
        Path(artifacts_dir)
        if artifacts_dir is not None
        else (base_data / "processed" / "artifacts")
    )
    rep_dir = Path(reports_dir) if reports_dir is not None else (PROJECT_ROOT / "reports")
    art_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)

    reused_pool: Any | None = None
    if reuse_factor_pool:
        reused_pool = _load_and_validate_reused_factor_pool(art_dir / "factor_pool.pkl")

    splits_cfg = data_cfg["splits"]
    train_start = dt.date.fromisoformat(str(splits_cfg["train_start"]))
    train_end = dt.date.fromisoformat(str(splits_cfg["train_end"]))
    val_start = dt.date.fromisoformat(str(splits_cfg["val_start"]))
    val_end = dt.date.fromisoformat(str(splits_cfg["val_end"]))
    horizon = int(splits_cfg.get("label_horizon_days", 5))
    embargo = int(splits_cfg.get("embargo_days", 5))

    # ------------------------------------------------------------------
    # Stage 1: A-Share ETL
    # ------------------------------------------------------------------
    raw_daily_exists = (ashare_raw_dir / "daily").exists() and any(
        (ashare_raw_dir / "daily").glob("*.parquet")
    )
    if fast_smoke and not raw_daily_exists:
        _synthesize_fast_smoke_ashare(ashare_proc_dir, rep_dir, data_cfg, seed=seed)
    else:
        quality_report = process_ashare_dataset(
            raw_dir=ashare_raw_dir,
            processed_dir=ashare_proc_dir,
            cfg=data_cfg,
            report_path=rep_dir / "data_quality.json",
        )
        # Strictly load train+val only for optional offline-safe AKShare cross-check
        if not fast_smoke and not skip_akshare:
            tr_tmp = load_ashare_split(ashare_proc_dir, split="train", allow_test=False)
            va_tmp = load_ashare_split(ashare_proc_dir, split="val", allow_test=False)
            tv_tmp = pl.concat([tr_tmp, va_tmp], how="vertical")
            ak_cfg = data_cfg.get("ashare", {})
            ak_res = cross_check_with_akshare(
                tv_tmp,
                sample_size=int(ak_cfg.get("cross_check_sample_size", 30)),
                max_rel_diff=float(ak_cfg.get("cross_check_max_rel_diff", 0.001)),
                seed=seed,
            )
            quality_report["akshare_cross_check"] = ak_res
            (rep_dir / "data_quality.json").write_text(
                json.dumps(quality_report, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        else:
            quality_report["akshare_cross_check"] = {
                "status": "offline_skipped",
                "reason": "skip_akshare_or_fast_smoke",
            }
            (rep_dir / "data_quality.json").write_text(
                json.dumps(quality_report, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

    # ------------------------------------------------------------------
    # Stage 2: Load strictly Train + Val (`allow_test=False`) & Factors
    # ------------------------------------------------------------------
    train_daily = load_ashare_split(ashare_proc_dir, split="train", allow_test=False)
    val_daily = load_ashare_split(ashare_proc_dir, split="val", allow_test=False)
    tv_daily = pl.concat([train_daily, val_daily], how="vertical").sort(["code", "date"])
    if tv_daily.height == 0:
        raise RuntimeError("No A-share train+val rows found after ETL.")

    univ_path = ashare_proc_dir / "universe.parquet"
    if univ_path.exists():
        tv_univ = pl.read_parquet(univ_path).filter(pl.col("date") <= val_end)
    else:
        tv_univ = None

    panel = compute_all_registered_factors(tv_daily)
    base_cols = list(BASE_DAILY_FACTORS)

    # Optional 5-min intraday features strictly <= val_end
    min5_dir = ashare_proc_dir / "min5"
    min5_feature_cols: list[str] = []
    if min5_dir.exists() and not fast_smoke:
        val_ym = val_end.strftime("%Y-%m")
        m5_files = sorted(p for p in min5_dir.glob("*.parquet") if p.stem <= val_ym)
        if m5_files:
            m5_parts: list[pl.DataFrame] = []
            for mp in m5_files:
                mdf = pl.read_parquet(mp).filter(pl.col("date") <= val_end)
                if mdf.height > 0:
                    m5_parts.append(compute_min5_intraday_features(mdf))
            if m5_parts:
                m5_feat = (
                    pl.concat(m5_parts, how="vertical")
                    .unique(subset=["date", "code"], keep="last")
                    .sort(["date", "code"])
                )
                min5_feature_cols = [c for c in m5_feat.columns if c not in ("date", "code")]
                panel = panel.join(m5_feat, on=["date", "code"], how="left")

    wins_k = float(factors_cfg.get("base_factors", {}).get("winsorize_mad_k", 5.0))
    norm_cols = base_cols + min5_feature_cols
    panel = cross_sectional_normalize(panel, norm_cols, winsorize_mad_k=wins_k)
    panel = compute_forward_excess_label(panel, universe_df=tv_univ, horizon=horizon)

    all_tv_dates = sorted(panel["date"].unique().to_list())
    tv_fold = fixed_date_split(
        all_tv_dates,
        train_end=train_end,
        val_start=val_start,
        val_end=val_end,
        test_start=None,
        test_end=None,
        horizon=horizon,
        embargo=embargo,
        allow_test=False,
    )

    # ------------------------------------------------------------------
    # Stage 3: AlphaGen PPO RL Factor Mining (Strictly on Train)
    # ------------------------------------------------------------------
    if reuse_factor_pool:
        assert reused_pool is not None
        pool_cpu = reused_pool
        reused_pool = None
        mining_history: dict[str, Any] = {
            "reused_factor_pool": True,
            "n_trials": int(pool_cpu.n_trials),
        }
        pool_cpu.to_polars().write_parquet(rep_dir / "factor_pool_val.parquet")
    else:
        tr_panel = panel.filter(pl.col("date").is_in(tv_fold.train_dates)).sort(["date", "code"])
        va_panel = panel.filter(pl.col("date").is_in(tv_fold.val_dates)).sort(["date", "code"])

        device = "cpu" if (force_cpu or fast_smoke or not torch.cuda.is_available()) else "cuda"
        tr_tensors, tr_dates_t, _ = polars_to_panel_tensors(
            tr_panel, [*base_cols, "label"], device=device, dtype=torch.float32
        )
        tr_label_t = tr_tensors.pop("label")

        va_tensors, va_dates_t, _ = polars_to_panel_tensors(
            va_panel, [*base_cols, "label"], device=device, dtype=torch.float32
        )
        va_label_t = va_tensors.pop("label")

        rl_cfg = copy.deepcopy(factors_cfg.get("rl_mining", {}))
        ppo_rl_cfg = dict(rl_cfg.get("ppo", {}))
        if fast_smoke:
            pool_cap = 4
            total_updates = 2
            batch_ep = 4
        elif profile == "mvp":
            pool_cap = int(rl_cfg.get("mvp_pool_capacity", 10))
            total_updates = int(ppo_rl_cfg.get("total_updates_mvp", 40))
            batch_ep = int(ppo_rl_cfg.get("batch_episodes", 32))
        else:
            pool_cap = int(rl_cfg.get("pool_capacity", 12))
            total_updates = int(ppo_rl_cfg.get("total_updates_full", 120))
            batch_ep = int(ppo_rl_cfg.get("batch_episodes", 32))

        mining_cfg: dict[str, Any] = {
            **rl_cfg,
            "pool_capacity": pool_cap,
            "ppo": {
                **ppo_rl_cfg,
                "total_updates": total_updates,
                "batch_episodes": batch_ep,
            },
        }

        pool, mining_history = mine_factors(
            train_features=tr_tensors,
            train_label=tr_label_t,
            val_features=va_tensors,
            val_label=va_label_t,
            train_dates=tr_dates_t,
            val_dates=va_dates_t,
            cfg=mining_cfg,
            seed=seed,
            device=device,
        )

        pool_cpu = _prepare_pool_for_pickle(pool)
        with (art_dir / "factor_pool.pkl").open("wb") as fh:
            pickle.dump(pool_cpu, fh)
        pool_cpu.to_polars().write_parquet(rep_dir / "factor_pool_val.parquet")
        del tr_panel, va_panel, tr_tensors, tr_label_t, va_tensors, va_label_t, pool

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Stage 4: Multi-Model Ablation (`allow_test=False`) & Frozen Models
    # ------------------------------------------------------------------
    rl_feats_df = pool_cpu.compute_pool_features_polars(panel, base_cols, device="cpu")
    rl_cols = [c for c in rl_feats_df.columns if c not in ("date", "code")]
    if rl_cols:
        panel = panel.join(rl_feats_df, on=["date", "code"], how="left")
    del rl_feats_df

    all_feature_cols = list(dict.fromkeys(base_cols + min5_feature_cols + rl_cols))
    base_model_cols = list(dict.fromkeys(base_cols + min5_feature_cols))

    models_run_cfg = copy.deepcopy(models_cfg)
    models_run_cfg["seed"] = int(seed)
    if fast_smoke:
        models_run_cfg.setdefault("lightgbm", {})
        models_run_cfg["lightgbm"]["num_leaves_grid"] = [15]
        models_run_cfg["lightgbm"]["learning_rate_grid"] = [0.05]
        models_run_cfg["lightgbm"]["n_estimators"] = 20
        models_run_cfg["lightgbm"]["early_stopping_rounds"] = 5
        models_run_cfg.setdefault("gru", {})
        models_run_cfg["gru"]["seq_len"] = 5
        models_run_cfg["gru"]["hidden_dim"] = 16
        models_run_cfg["gru"]["max_epochs"] = 2
        models_run_cfg["gru"]["early_stopping_patience"] = 2
        models_run_cfg["gru"]["use_cuda"] = False
    elif force_cpu:
        models_run_cfg.setdefault("gru", {})["use_cuda"] = False

    ablation_preds_df, val_ablation_df = run_ablation_study(
        panel_df=panel,
        base_feature_cols=base_model_cols,
        rl_feature_cols=rl_cols,
        label_col="label",
        splits=[tv_fold],
        cfg=models_run_cfg,
        allow_test=False,
        eval_test=False,
    )
    val_ablation_df.write_csv(rep_dir / "ablation_val.csv")
    del ablation_preds_df
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Fit frozen production models strictly on (tv_fold.train_dates, tv_fold.val_dates)
    tr_df = panel.filter(pl.col("date").is_in(tv_fold.train_dates)).sort(["date", "code"])
    va_df = panel.filter(pl.col("date").is_in(tv_fold.val_dates)).sort(["date", "code"])
    y_tr = tr_df["label"].to_numpy().astype(np.float64, copy=False)
    y_va = va_df["label"].to_numpy().astype(np.float64, copy=False)
    va_date_arr = np.asarray(va_df["date"].to_list())

    X_tr_base = tr_df.select(base_model_cols).to_numpy()
    X_va_base = va_df.select(base_model_cols).to_numpy()
    X_tr_all = tr_df.select(all_feature_cols).to_numpy()
    X_va_all = va_df.select(all_feature_cols).to_numpy()

    ridge_cfg = models_run_cfg.get("ridge", {})
    lgbm_cfg = models_run_cfg.get("lightgbm", {})
    gru_cfg = models_run_cfg.get("gru", {})

    base_ridge = RidgeAlphaModel(
        alphas=tuple(ridge_cfg.get("alphas", (0.1, 1.0, 10.0, 100.0, 1000.0))),
        seed=seed,
    ).fit(X_tr_base, y_tr, X_va_base, y_va, va_date_arr)

    all_ridge = RidgeAlphaModel(
        alphas=tuple(ridge_cfg.get("alphas", (0.1, 1.0, 10.0, 100.0, 1000.0))),
        seed=seed,
    ).fit(X_tr_all, y_tr, X_va_all, y_va, va_date_arr)
    val_ridge_all_df = _pack_prediction_frame(
        va_df, all_ridge.predict(X_va_all), "ridge_all", "val", "label"
    )

    base_rl_lgbm = LightGBMAlphaModel(
        num_leaves_grid=tuple(lgbm_cfg.get("num_leaves_grid", (15, 31))),
        learning_rate_grid=tuple(lgbm_cfg.get("learning_rate_grid", (0.03, 0.05))),
        n_estimators=int(lgbm_cfg.get("n_estimators", 300)),
        early_stopping_rounds=int(lgbm_cfg.get("early_stopping_rounds", 30)),
        subsample=float(lgbm_cfg.get("subsample", 0.8)),
        colsample_bytree=float(lgbm_cfg.get("colsample_bytree", 0.8)),
        min_child_samples=int(lgbm_cfg.get("min_child_samples", 50)),
        n_jobs=int(lgbm_cfg.get("n_jobs", -1)),
        seed=seed,
    ).fit(X_tr_all, y_tr, X_va_all, y_va, va_date_arr)
    val_lgbm_df = _pack_prediction_frame(
        va_df, base_rl_lgbm.predict(X_va_all), "base_rl_lgbm", "val", "label"
    )

    base_rl_gru = GRUAlphaModel(
        seq_len=int(gru_cfg.get("seq_len", 20)),
        hidden_dim=int(gru_cfg.get("hidden_dim", 48)),
        num_layers=int(gru_cfg.get("num_layers", 1)),
        dropout=float(gru_cfg.get("dropout", 0.15)),
        lr=float(gru_cfg.get("lr", 1e-3)),
        weight_decay=float(gru_cfg.get("weight_decay", 1e-4)),
        batch_size=int(gru_cfg.get("batch_size", 256)),
        max_epochs=int(gru_cfg.get("max_epochs", 15)),
        early_stopping_patience=int(gru_cfg.get("early_stopping_patience", 4)),
        use_cuda=bool(gru_cfg.get("use_cuda", True)),
        seed=seed,
    ).fit_panel(panel, all_feature_cols, "label", tv_fold.train_dates, tv_fold.val_dates)
    val_gru_raw = base_rl_gru.predict_panel(panel, all_feature_cols, tv_fold.val_dates)
    val_gru_df = _join_label_and_pack(val_gru_raw, va_df, "base_rl_gru", "val", "label")
    del X_tr_base, X_va_base, X_tr_all, X_va_all, y_tr, y_va, tr_df, panel
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    ensemble = ICWeightedEnsemble(model_names=("ridge", "lgbm", "gru")).fit(
        {"ridge": val_ridge_all_df, "lgbm": val_lgbm_df, "gru": val_gru_df},
        pred_col="pred",
        label_col="label",
    )

    # ------------------------------------------------------------------
    # Stage 4b: Validation-Only `kappa` Grid Search on `tv_fold.val_dates`
    # ------------------------------------------------------------------
    val_ens_raw = ensemble.predict(
        {"ridge": val_ridge_all_df, "lgbm": val_lgbm_df, "gru": val_gru_df},
        pred_col="pred",
    )
    val_ens_df = _join_label_and_pack(val_ens_raw, va_df, "ensemble_all", "val", "label")

    val_end_date = max(tv_fold.val_dates) if tv_fold.val_dates else val_end
    val_eval_range = (
        f"{min(tv_fold.val_dates).isoformat()}..{val_end_date.isoformat()}"
        if tv_fold.val_dates
        else f"{val_start.isoformat()}..{val_end.isoformat()}"
    )
    tv_univ_opt = tv_univ if tv_univ is not None else pl.DataFrame()
    bt_accepts_end_date = "end_date" in inspect.signature(AShareBacktester.run).parameters

    kappa_candidates: list[dict[str, Any]] = []
    for cand_kappa in kappa_grid:
        cand_cfg = copy.deepcopy(portfolio_cfg)
        cand_cfg.setdefault("portfolio", {})["turnover_penalty_kappa"] = float(cand_kappa)
        val_w_df = optimize_portfolio_series(
            pred_df=val_ens_df,
            daily_df=tv_daily,
            universe_df=tv_univ_opt,
            cfg=cand_cfg,
        )
        val_bt = AShareBacktester.from_config(cand_cfg)
        bt_run_kwargs: dict[str, Any] = {"universe_df": tv_univ}
        if bt_accepts_end_date:
            bt_run_kwargs["end_date"] = val_end_date
        eq_df, _, _ = val_bt.run(val_w_df, tv_daily, **bt_run_kwargs)
        val_perf = compute_performance_metrics(eq_df)
        kappa_candidates.append(
            {
                "kappa": float(cand_kappa),
                "val_ann_excess": float(val_perf["oos_ann_excess"]),
                "val_ir": float(val_perf["oos_ir"]),
                "val_sharpe": float(val_perf["sharpe"]),
                "val_max_dd": float(val_perf["oos_max_dd"]),
                "val_avg_daily_turnover": float(val_perf["avg_daily_turnover"]),
                "val_total_cost_drag": float(val_perf["total_cost_drag"]),
            }
        )

    def _safe_val_score(v: float) -> float:
        return float(v) if np.isfinite(v) else -1e9

    best_cand = max(
        kappa_candidates,
        key=lambda c: (
            _safe_val_score(c["val_ir"]),
            _safe_val_score(c["val_ann_excess"]),
            float(c["kappa"]),
        ),
    )
    best_kappa = float(best_cand["kappa"])

    val_kappa_report: dict[str, Any] = {
        "selected_kappa": best_kappa,
        "rebalance_freq_days": int(rebal_freq),
        "val_range": val_eval_range,
        "selection_criterion": "max_val_net_ir",
        "candidates": kappa_candidates,
        "git_commit": get_git_commit(),
        "config_hash": compute_config_hash(),
    }
    (rep_dir / "val_kappa_search.json").write_text(
        json.dumps(val_kappa_report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    models_bundle = {
        "base_ridge": base_ridge,
        "all_ridge": all_ridge,
        "base_rl_lgbm": base_rl_lgbm,
        "base_rl_gru": _move_gru_to_cpu(base_rl_gru),
        "ensemble": ensemble,
        "base_daily_cols": base_cols,
        "min5_cols": min5_feature_cols,
        "base_model_cols": base_model_cols,
        "rl_cols": rl_cols,
        "all_feature_cols": all_feature_cols,
        "val_ablation_records": val_ablation_df.to_dicts(),
        "selected_kappa": float(best_kappa),
        "rebalance_freq_days": int(rebal_freq),
        "seed": int(seed),
        "profile": profile,
    }
    with (art_dir / "models_bundle.pkl").open("wb") as fh:
        pickle.dump(models_bundle, fh)

    # ------------------------------------------------------------------
    # Stage 5: Crypto L2 Calibration + VWAP Profile + RL PPO Training
    # ------------------------------------------------------------------
    crypto_cfg_run = copy.deepcopy(data_cfg)
    symbol = str(crypto_cfg_run["crypto"].get("symbol", "BTCUSDT"))
    first_train_crypto = str(crypto_cfg_run["crypto"]["train_dates"][0])
    raw_crypto_exists = (
        crypto_raw_dir / "aggTrades" / symbol / f"{first_train_crypto}.parquet"
    ).exists()

    if fast_smoke and not raw_crypto_exists:
        crypto_cfg_run = _synthesize_fast_smoke_crypto(
            crypto_raw_dir, crypto_cfg_run, seed=seed
        )
    elif fast_smoke:
        # Use only first 2 train dates for rapid smoke execution
        crypto_cfg_run["crypto"]["train_dates"] = list(
            crypto_cfg_run["crypto"]["train_dates"]
        )[:2]

    sim_params, calib_report = run_calibration(
        raw_dir=crypto_raw_dir,
        report_path=rep_dir / "sim_calibration.json",
        cfg=crypto_cfg_run,
    )
    train_crypto = load_crypto_split(
        raw_dir=crypto_raw_dir,
        split="train",
        allow_test=False,
        cfg=crypto_cfg_run,
    )
    vwap_profile = fit_vwap_profile(train_crypto, n_buckets=96, cfg=crypto_cfg_run)

    ex_section = exec_cfg.get("execution", {})
    horizon_sec = int(ex_section.get("horizon_seconds", 300))
    interval_sec = int(ex_section.get("decision_interval_seconds", 15))
    part_rates = [float(x) for x in ex_section.get("participation_rates", [0.05, 0.10, 0.15, 0.20])]
    cfg_ep_per_day = int(ex_section.get("episodes_per_day", 24))

    if fast_smoke:
        ep_per_day = 2
        horizon_sec = 60
        interval_sec = 15
    elif profile == "mvp":
        ep_per_day = min(cfg_ep_per_day, 6)
    else:
        ep_per_day = cfg_ep_per_day

    train_episodes = build_crypto_episodes(
        crypto_split_data=train_crypto,
        params=sim_params,
        split_name="train",
        episodes_per_day=ep_per_day,
        horizon_sec=horizon_sec,
        decision_interval_sec=interval_sec,
        participation_rates=part_rates,
        seed=seed,
    )
    if not train_episodes:
        raise RuntimeError("No Crypto L2 training episodes could be constructed.")

    exec_train_cfg = copy.deepcopy(exec_cfg)
    ppo_exec_cfg = exec_train_cfg.setdefault("execution", {}).setdefault("rl_ppo", {})
    if fast_smoke:
        ppo_exec_cfg["total_updates"] = 2
        ppo_exec_cfg["episodes_per_update"] = 2
        ppo_exec_cfg["epochs_per_update"] = 2
        ppo_exec_cfg["device"] = "cpu"
    elif profile == "mvp":
        ppo_exec_cfg["total_updates"] = int(ppo_exec_cfg.get("total_updates_mvp", 40))
        ppo_exec_cfg["device"] = "cpu"
    else:
        ppo_exec_cfg["total_updates"] = int(ppo_exec_cfg.get("total_updates_full", 120))
        ppo_exec_cfg["device"] = "cpu" if force_cpu else "auto"

    rl_agent = train_rl_executor(train_episodes, cfg=exec_train_cfg, seed=seed)
    rl_agent.save(art_dir / "rl_exec_agent.pt")

    exec_bundle = {
        "params": sim_params,
        "vwap_profile": vwap_profile,
        "calibration_report": calib_report,
        "train_dates": sorted(train_crypto.keys()),
        "horizon_seconds": horizon_sec,
        "decision_interval_seconds": interval_sec,
        "participation_rates": part_rates,
        "profile": profile,
        "seed": int(seed),
    }
    with (art_dir / "exec_bundle.pkl").open("wb") as fh:
        pickle.dump(exec_bundle, fh)

    # ------------------------------------------------------------------
    # Stage 6: Write Pipeline Manifest
    # ------------------------------------------------------------------
    crypto_tr_dates = sorted(train_crypto.keys())
    manifest: dict[str, Any] = {
        "profile": profile,
        "fast_smoke": bool(fast_smoke),
        "provisional": bool(profile == "mvp" or fast_smoke),
        "git_commit": get_git_commit(),
        "config_hash": compute_config_hash(),
        "train_range": f"{train_start.isoformat()}..{train_end.isoformat()}",
        "val_range": f"{val_start.isoformat()}..{val_end.isoformat()}",
        "crypto_train_range": f"{crypto_tr_dates[0]}..{crypto_tr_dates[-1]}",
        "n_trials": int(pool_cpu.n_trials),
        "pool_size": len(pool_cpu),
        "ensemble_weights": dict(ensemble.weights_),
        "selected_kappa": float(best_kappa),
        "rebalance_freq_days": int(rebal_freq),
        "seed": int(seed),
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    if reuse_factor_pool:
        manifest["reused_factor_pool"] = True
    (art_dir / "pipeline_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AlphaLOB-Studio strictly train+val pipeline (allow_test=False always)."
    )
    parser.add_argument("--profile", choices=["mvp", "full"], default="mvp")
    parser.add_argument("--fast-smoke", action="store_true", help="Fast synthetic/tiny smoke mode.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--artifacts-dir", type=str, default=None)
    parser.add_argument("--reports-dir", type=str, default=None)
    parser.add_argument("--skip-akshare", action="store_true")
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution.")
    parser.add_argument(
        "--reuse-factor-pool",
        action="store_true",
        help="Reuse frozen artifacts/factor_pool.pkl (skip Stage 3 RL mining; enforces zero test_ic).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    manifest = run_pipeline(
        profile=args.profile,
        fast_smoke=args.fast_smoke,
        seed=args.seed,
        data_dir=Path(args.data_dir) if args.data_dir else None,
        artifacts_dir=Path(args.artifacts_dir) if args.artifacts_dir else None,
        reports_dir=Path(args.reports_dir) if args.reports_dir else None,
        skip_akshare=args.skip_akshare,
        force_cpu=args.cpu,
        reuse_factor_pool=args.reuse_factor_pool,
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

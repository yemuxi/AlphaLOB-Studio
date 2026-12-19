"""Page 5: Optimal Execution IS, Latency/Queue Sensitivity & L2 Calibration (Read-Only)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from dashboard import data_loader as dl  # noqa: E402

ALGO_ORDER: tuple[str, ...] = ("twap", "vwap", "almgren_chriss", "rl_ppo")
QUEUE_ORDER: tuple[str, ...] = ("risk_averse", "proportional", "prob_power")


def _sort_algos(algos: list[str]) -> list[str]:
    rank = {a: i for i, a in enumerate(ALGO_ORDER)}
    return sorted(algos, key=lambda a: (rank.get(a, len(rank)), a))


def _compute_algo_ci_table(df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-algorithm mean IS (bps), 95% normal CI half-width, fill ratio, and n."""
    rows: list[dict[str, Any]] = []
    for algo in _sort_algos(df["algo"].dropna().astype(str).unique().tolist()):
        sub = df[df["algo"].astype(str) == algo]
        vals = sub["is_bps"].astype(float).replace([np.inf, -np.inf], np.nan).dropna().to_numpy()
        n = int(vals.size)
        if n == 0:
            continue
        mean_is = float(np.mean(vals))
        se = float(np.std(vals, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
        ci95 = 1.96 * se
        fill_r = (
            float(sub["fill_ratio"].astype(float).mean())
            if "fill_ratio" in sub.columns
            else float("nan")
        )
        rows.append(
            {
                "algo": algo,
                "mean_is_bps": mean_is,
                "ci95_half_bps": ci95,
                "ci95_low": mean_is - ci95,
                "ci95_high": mean_is + ci95,
                "mean_fill_ratio": fill_r,
                "n_episodes": n,
            }
        )
    return pd.DataFrame(rows)


def _render_paired_summary(exec_sum: dict[str, Any] | None) -> None:
    if not isinstance(exec_sum, dict):
        return

    rows: list[dict[str, Any]] = []

    # Canonical execution_summary.json keys: paired_vs_twap and paired_vs_vwap
    for section_key, baseline_label in (
        ("paired_vs_twap", "twap"),
        ("paired_vs_vwap", "vwap"),
    ):
        section = exec_sum.get(section_key)
        if isinstance(section, dict):
            for algo_name, item in section.items():
                if isinstance(item, dict):
                    cand = str(item.get("candidate_algo", algo_name))
                    base = str(item.get("baseline_algo", baseline_label))
                    rows.append(
                        {
                            "Comparison": f"{cand} vs {base}",
                            "Mean IS Reduction (bps)": item.get("mean_reduction_bps"),
                            "95% CI Low (bps)": item.get("ci95_low"),
                            "95% CI High (bps)": item.get("ci95_high"),
                            "Episodes": item.get("n_episodes"),
                        }
                    )

    # Legacy / generic fallback keys: paired_vs_baselines or paired_stats
    if not rows:
        paired = exec_sum.get("paired_vs_baselines") or exec_sum.get("paired_stats")
        if isinstance(paired, dict):
            for name, item in paired.items():
                if isinstance(item, dict):
                    rows.append(
                        {
                            "Comparison": str(name),
                            "Mean IS Reduction (bps)": item.get("mean_reduction_bps"),
                            "95% CI Low (bps)": item.get("ci95_low"),
                            "95% CI High (bps)": item.get("ci95_high"),
                            "Episodes": item.get("n_episodes"),
                        }
                    )
        elif isinstance(paired, list):
            for item in paired:
                if isinstance(item, dict):
                    rows.append(item)

    if rows:
        st.subheader("Paired Bootstrap IS Reduction (Positive = Lower Slippage)")
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def _render_sim_calibration(sim_cal: dict[str, Any] | None) -> None:
    st.subheader("Binance L2 Simulator Calibration Diagnostics")
    if sim_cal is None:
        st.info(
            "`reports/sim_calibration.json` is not yet available. Run simulator calibration "
            "on real Binance `aggTrades` + `bookDepth` to inspect depth fit & impact diagnostics."
        )
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Depth Profile MAPE", dl.format_pct(sim_cal.get("depth_profile_mape"), digits=2))
    c2.metric("Price Impact R²", dl.format_float(sim_cal.get("impact_r2"), digits=4))
    c3.metric(
        "Trade Rate (/sec)",
        dl.format_float(sim_cal.get("trade_rate_per_sec"), digits=2),
    )
    c4.metric(
        "Trades Used",
        f"{int(sim_cal['n_trades_used']):,}" if sim_cal.get("n_trades_used") is not None else "N/A",
    )

    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Calibrated λ₀", dl.format_float(sim_cal.get("calibrated_lambda0"), digits=3))
    p2.metric("Calibrated α (decay)", dl.format_float(sim_cal.get("calibrated_alpha"), digits=3))
    p3.metric("Calibrated θ (cancel)", dl.format_float(sim_cal.get("calibrated_theta"), digits=3))
    p4.metric("Base Spread (ticks)", str(sim_cal.get("base_spread_ticks", "N/A")))

    pcts = sim_cal.get("depth_bands_pct")
    emp = sim_cal.get("depth_bands_empirical")
    mod = sim_cal.get("depth_bands_modeled")
    if isinstance(pcts, list) and isinstance(emp, list) and isinstance(mod, list) and pcts:
        fig_cal = go.Figure()
        fig_cal.add_trace(
            go.Scatter(
                x=pcts,
                y=emp,
                mode="lines+markers",
                name="Empirical Binance bookDepth",
            )
        )
        fig_cal.add_trace(
            go.Scatter(
                x=pcts,
                y=mod,
                mode="lines+markers",
                name="Calibrated Exponential Model",
                line={"dash": "dash"},
            )
        )
        fig_cal.update_layout(
            title="Cumulative Depth Profile: Empirical Binance vs Calibrated Simulator",
            xaxis_title="Distance from Mid (%)",
            yaxis_title="Cumulative Depth (BTC)",
            hovermode="x unified",
            legend={"orientation": "h", "y": 1.1},
            margin={"l": 40, "r": 20, "t": 50, "b": 40},
        )
        st.plotly_chart(fig_cal, width="stretch")


def main() -> None:
    st.set_page_config(
        page_title="Optimal Execution — AlphaLOB-Studio",
        page_icon="⚡",
        layout="wide",
    )
    st.title("⚡ Optimal Execution & L2 LOB Simulation")

    metrics_raw = dl.load_json_report("metrics.json")
    metrics = metrics_raw if isinstance(metrics_raw, dict) else None
    exec_sum_raw = dl.load_json_report("execution_summary.json")
    exec_sum = exec_sum_raw if isinstance(exec_sum_raw, dict) else None
    sim_cal_raw = dl.load_json_report("sim_calibration.json")
    sim_cal = sim_cal_raw if isinstance(sim_cal_raw, dict) else None
    exec_pl = dl.load_parquet_report("execution_is.parquet")

    # Mandatory SIMULATED L2 honesty banner on Optimal Execution page
    dl.render_provenance_badges(
        metrics,
        extra_reports=(exec_sum, sim_cal),
        show_simulated_banner=True,
        force_simulated_banner=True,
    )

    if exec_pl is None or exec_pl.is_empty():
        st.info(
            "`reports/execution_is.parquet` is not yet available. Run the crypto execution "
            "evaluation pipeline to compare TWAP, VWAP, Almgren-Chriss, and RL PPO."
        )
    else:
        edf = exec_pl.to_pandas()
        if "split" in edf.columns:
            splits = sorted(edf["split"].dropna().astype(str).unique().tolist())
            if len(splits) > 1:
                def_idx = splits.index("test") if "test" in splits else 0
                sel_split = st.selectbox("Execution Split", options=splits, index=def_idx)
                edf = edf[edf["split"].astype(str) == sel_split].copy()

        # Baseline slice for primary algorithm comparison (default latency=5ms, queue=prob_power if available)
        base_df = edf.copy()
        if "latency_ms" in base_df.columns and base_df["latency_ms"].nunique() > 1:
            lats = sorted(base_df["latency_ms"].dropna().astype(float).unique().tolist())
            default_lat = 5.0 if 5.0 in lats else lats[0]
            base_df = base_df[base_df["latency_ms"].astype(float) == default_lat]
        if "queue_model" in base_df.columns and base_df["queue_model"].nunique() > 1:
            qms = base_df["queue_model"].dropna().astype(str).unique().tolist()
            default_qm = "prob_power" if "prob_power" in qms else sorted(qms)[0]
            base_df = base_df[base_df["queue_model"].astype(str) == default_qm]

        st.subheader("Implementation Shortfall (bps) by Algorithm (with 95% CI)")
        if {"algo", "is_bps"}.issubset(set(base_df.columns)):
            ci_df = _compute_algo_ci_table(base_df)
            if not ci_df.empty:
                fig_is = go.Figure(
                    go.Bar(
                        x=ci_df["algo"],
                        y=ci_df["mean_is_bps"],
                        error_y={"type": "data", "array": ci_df["ci95_half_bps"], "visible": True},
                        text=[f"{v:.2f} bps" for v in ci_df["mean_is_bps"]],
                        textposition="outside",
                        name="Mean IS (bps)",
                    )
                )
                fig_is.update_layout(
                    xaxis_title="Execution Algorithm",
                    yaxis_title="Implementation Shortfall (bps, lower = better)",
                    margin={"l": 40, "r": 20, "t": 40, "b": 40},
                )
                st.plotly_chart(fig_is, width="stretch")
                st.dataframe(ci_df, width="stretch", hide_index=True)
        else:
            st.info("Required columns (`algo`, `is_bps`) missing from `execution_is.parquet`.")

        _render_paired_summary(exec_sum)

        col_lat, col_q = st.columns(2)

        # Latency sensitivity curve (1 / 5 / 20 / 50 ms)
        with col_lat:
            st.subheader("Latency Sensitivity (1 / 5 / 20 / 50 ms)")
            if {"latency_ms", "algo", "is_bps"}.issubset(set(edf.columns)):
                lat_df = edf.copy()
                if "queue_model" in lat_df.columns and lat_df["queue_model"].nunique() > 1:
                    qms = lat_df["queue_model"].dropna().astype(str).unique().tolist()
                    qm_use = "prob_power" if "prob_power" in qms else sorted(qms)[0]
                    lat_df = lat_df[lat_df["queue_model"].astype(str) == qm_use]
                agg_lat = (
                    lat_df.groupby(["algo", "latency_ms"], as_index=False)["is_bps"]
                    .mean()
                    .sort_values("latency_ms")
                )
                fig_lat = go.Figure()
                for algo in _sort_algos(agg_lat["algo"].astype(str).unique().tolist()):
                    sub = agg_lat[agg_lat["algo"].astype(str) == algo]
                    fig_lat.add_trace(
                        go.Scatter(
                            x=sub["latency_ms"].astype(float),
                            y=sub["is_bps"].astype(float),
                            mode="lines+markers",
                            name=algo,
                        )
                    )
                fig_lat.update_layout(
                    xaxis_title="Round-Trip / Feed Latency (ms)",
                    yaxis_title="Mean IS (bps)",
                    hovermode="x unified",
                    legend={"orientation": "h", "y": 1.12},
                    margin={"l": 40, "r": 20, "t": 40, "b": 40},
                )
                st.plotly_chart(fig_lat, width="stretch")
            else:
                st.info("Latency sensitivity columns not present in `execution_is.parquet`.")

        # Queue-model sensitivity (risk_averse / proportional / prob_power)
        with col_q:
            st.subheader("Queue-Model Sensitivity")
            if {"queue_model", "algo", "is_bps"}.issubset(set(edf.columns)):
                q_df = edf.copy()
                if "latency_ms" in q_df.columns and q_df["latency_ms"].nunique() > 1:
                    lats = sorted(q_df["latency_ms"].dropna().astype(float).unique().tolist())
                    lat_use = 5.0 if 5.0 in lats else lats[0]
                    q_df = q_df[q_df["latency_ms"].astype(float) == lat_use]
                agg_q = q_df.groupby(["queue_model", "algo"], as_index=False)["is_bps"].mean()
                q_rank = {q: i for i, q in enumerate(QUEUE_ORDER)}
                q_models = sorted(
                    agg_q["queue_model"].astype(str).unique().tolist(),
                    key=lambda q: (q_rank.get(q, len(q_rank)), q),
                )
                fig_qm = go.Figure()
                for algo in _sort_algos(agg_q["algo"].astype(str).unique().tolist()):
                    sub = agg_q[agg_q["algo"].astype(str) == algo].set_index("queue_model")
                    y_vals = [float(sub.loc[q, "is_bps"]) if q in sub.index else np.nan for q in q_models]
                    fig_qm.add_trace(go.Bar(x=q_models, y=y_vals, name=algo))
                fig_qm.update_layout(
                    barmode="group",
                    xaxis_title="Queue Priority Model",
                    yaxis_title="Mean IS (bps)",
                    legend={"orientation": "h", "y": 1.12},
                    margin={"l": 40, "r": 20, "t": 40, "b": 40},
                )
                st.plotly_chart(fig_qm, width="stretch")
            else:
                st.info("Queue-model columns not present in `execution_is.parquet`.")

    _render_sim_calibration(sim_cal)

    dl.render_provenance_footer(
        metrics,
        extra_reports=(exec_sum, sim_cal),
        report_files=(
            "metrics.json",
            "execution_is.parquet",
            "execution_summary.json",
            "sim_calibration.json",
        ),
    )


if __name__ == "__main__":
    main()

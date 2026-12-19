"""AlphaLOB-Studio — Read-Only Quantitative Research & Execution Dashboard.

Strictly reads pre-generated reports from ``reports/`` without triggering any
model training, factor mining, backtesting, or LOB simulation.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from dashboard import data_loader as dl  # noqa: E402


def _extract_kpis(metrics: dict[str, Any] | None) -> list[tuple[str, str, str]]:
    """Build executive summary KPI cards strictly from ``reports/metrics.json``."""
    specs: list[tuple[str, tuple[str, ...], str]] = [
        (
            "OOS Ann. Excess Return",
            (
                "backtest.oos_ann_excess",
                "ashare.oos_ann_excess",
                "portfolio.oos_ann_excess",
                "oos_ann_excess",
            ),
            "pct",
        ),
        (
            "OOS Information Ratio",
            (
                "backtest.oos_ir",
                "ashare.oos_ir",
                "portfolio.oos_ir",
                "oos_ir",
            ),
            "float2",
        ),
        (
            "OOS Max Drawdown",
            (
                "backtest.oos_max_dd",
                "ashare.oos_max_dd",
                "portfolio.oos_max_dd",
                "oos_max_dd",
            ),
            "pct",
        ),
        (
            "Factor Pool OOS RankIC",
            (
                "factor_pool.oos_mean_rankic",
                "models.ensemble_oos_rankic",
                "models.ensemble_all_rankic",
                "ashare.ensemble_rankic",
                "ensemble_oos_rankic",
            ),
            "float4",
        ),
        (
            "RL Execution IS Reduction vs TWAP",
            (
                "execution.is_reduction_bps_vs_twap",
                "execution.rl_vs_twap_is_reduction_bps",
                "crypto.rl_vs_twap_is_reduction_bps",
                "rl_vs_twap_is_reduction_bps",
            ),
            "bps",
        ),
        (
            "Polars vs Pandas Speedup",
            (
                "bench.polars_vs_pandas.speedup_median",
                "benchmarks.polars_speedup",
                "benchmarks.polars_vs_pandas_speedup",
                "polars_speedup",
            ),
            "x",
        ),
        (
            "Numba @njit Warm Speedup",
            (
                "bench.numba_vs_python.speedup",
                "benchmarks.numba_warm_speedup",
                "benchmarks.numba_vs_python_speedup",
                "numba_warm_speedup",
            ),
            "x",
        ),
        (
            "Numba Throughput",
            (
                "bench.numba_vs_python.ticks_per_sec_wan",
                "benchmarks.numba_throughput_wan_ticks_per_sec",
                "benchmarks.throughput_wan_ticks_per_sec",
                "numba_throughput_wan_ticks_per_sec",
            ),
            "wan_tps",
        ),
    ]

    cards: list[tuple[str, str, str]] = []
    for label, keys, fmt in specs:
        entry = dl.find_metric_entry(metrics, keys)
        val = entry.get("value") if entry else None
        if fmt == "pct":
            formatted = dl.format_pct(val, digits=2)
        elif fmt == "float2":
            formatted = dl.format_float(val, digits=2)
        elif fmt == "float4":
            formatted = dl.format_float(val, digits=4)
        elif fmt == "bps":
            formatted = dl.format_float(val, digits=2, suffix=" bps")
        elif fmt == "x":
            formatted = dl.format_float(val, digits=2, suffix="x")
        elif fmt == "wan_tps":
            formatted = dl.format_float(val, digits=2, suffix=" 万 Tick/s")
        else:
            formatted = str(val) if val is not None else "N/A"

        source_note = ""
        if entry:
            parts: list[str] = []
            if entry.get("source_file"):
                parts.append(f"src: {entry['source_file']}")
            if entry.get("provisional") is True:
                parts.append("PROVISIONAL")
            if entry.get("simulated") is True:
                parts.append("SIMULATED L2")
            source_note = " | ".join(parts)
        cards.append((label, formatted, source_note))
    return cards


def main() -> None:
    st.set_page_config(
        page_title="AlphaLOB-Studio Dashboard",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.title("📊 AlphaLOB-Studio — Research & Execution Dashboard")
    st.caption(
        "Read-only analytics portal backed exclusively by generated artifacts under `reports/`."
    )

    metrics_raw = dl.load_json_report("metrics.json")
    metrics = metrics_raw if isinstance(metrics_raw, dict) else None
    sim_cal_raw = dl.load_json_report("sim_calibration.json")
    sim_cal = sim_cal_raw if isinstance(sim_cal_raw, dict) else None
    exec_sum_raw = dl.load_json_report("execution_summary.json")
    exec_sum = exec_sum_raw if isinstance(exec_sum_raw, dict) else None

    dl.render_provenance_badges(
        metrics,
        extra_reports=(sim_cal, exec_sum),
        show_simulated_banner=False,
    )

    st.subheader("Executive Summary KPIs")
    if metrics is None:
        st.info(
            "`reports/metrics.json` has not been generated yet. Run the pipeline and "
            "`scripts/make_metrics.py` to populate verified metrics."
        )
    else:
        cards = _extract_kpis(metrics)
        row1 = st.columns(4)
        for col, (label, val_str, help_txt) in zip(row1, cards[:4], strict=True):
            col.metric(label=label, value=val_str, help=help_txt or None)
        row2 = st.columns(4)
        for col, (label, val_str, help_txt) in zip(row2, cards[4:], strict=True):
            col.metric(label=label, value=val_str, help=help_txt or None)

    st.subheader("Navigation Guide")
    nav_rows = [
        (
            "1. Overview",
            "A-Share portfolio NAV vs Benchmark, excess NAV, drawdown, daily turnover, and data quality audit.",
            "equity_curve.parquet, data_quality.json",
        ),
        (
            "2. Factor Pool",
            "RL-mined orthogonal alpha expressions, Holm-Bonferroni p-values, IC decay, and 5-quintile monotonicity.",
            "factor_pool.parquet, ic_decay.parquet, quantile_nav.parquet",
        ),
        (
            "3. Model Ablation",
            "Progressive walk-forward ablation from Base+Ridge through LightGBM, GRU, and IC-weighted Ensemble.",
            "ablation.csv",
        ),
        (
            "4. Portfolio Attribution",
            "Self-constructed CNE-like Barra style + industry + specific Alpha decomposition and 10/30/50 bps cost sensitivity.",
            "barra_attribution.parquet, barra_summary.json, cost_sensitivity.parquet",
        ),
        (
            "5. Optimal Execution",
            "Simulated L2 TWAP/VWAP/Almgren-Chriss/RL PPO Implementation Shortfall (95% CI), latency & queue sensitivity, calibration diagnostics.",
            "execution_is.parquet, execution_summary.json, sim_calibration.json",
        ),
        (
            "6. Benchmarks",
            "Polars vs Pandas runtime & peak RSS memory; Numba @njit vs Python warm speedup, cold JIT compile time, and throughput.",
            "bench_polars_vs_pandas.json, bench_numba_vs_python.json",
        ),
    ]
    st.dataframe(
        pd.DataFrame(nav_rows, columns=["Page", "Contents", "Source Artifacts"]),
        width="stretch",
        hide_index=True,
    )

    with st.expander("Report Artifact Availability (`reports/`)"):
        avail = dl.list_available_reports()
        status_df = pd.DataFrame(
            [
                {"Artifact": fname, "Status": "✅ Available" if ok else "⏳ Missing"}
                for fname, ok in avail.items()
            ]
        )
        st.dataframe(status_df, width="stretch", hide_index=True)

    dl.render_provenance_footer(
        metrics,
        extra_reports=(sim_cal, exec_sum),
        report_files=("metrics.json",),
    )


if __name__ == "__main__":
    main()

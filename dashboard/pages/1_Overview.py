"""Page 1: A-Share Portfolio Overview & Data Quality Audit (Read-Only)."""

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


def _compute_drawdown_series(nav_values: np.ndarray) -> np.ndarray:
    """Compute running drawdown series (<= 0) from a NAV array."""
    if nav_values.size == 0:
        return np.empty(0, dtype=np.float64)
    safe_nav = np.where(np.isfinite(nav_values) & (nav_values > 0.0), nav_values, 1.0)
    peak = np.maximum.accumulate(safe_nav)
    return safe_nav / np.maximum(peak, 1e-12) - 1.0


def _render_data_quality(dq: dict[str, Any] | None) -> None:
    st.subheader("Data Quality Summary")
    if dq is None:
        st.info("`reports/data_quality.json` is not yet available.")
        return

    # Support either flat dict or nested {"daily": {...}, "min5": {...}, "akshare_cross_check": {...}}
    daily = dq.get("daily") if isinstance(dq.get("daily"), dict) else dq
    min5 = dq.get("min5") if isinstance(dq.get("min5"), dict) else None
    raw_cc = dq.get("akshare_cross_check")
    if not isinstance(raw_cc, dict):
        raw_cc = dq.get("cross_check")
    cross_check = raw_cc if isinstance(raw_cc, dict) else None

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Daily Rows", f"{int(daily['n_rows']):,}" if "n_rows" in daily else "N/A")
    c2.metric("Unique Stocks", f"{int(daily['n_stocks']):,}" if "n_stocks" in daily else "N/A")
    c3.metric("Suspended Rate", dl.format_pct(daily.get("suspended_rate"), digits=2))
    c4.metric("Anomaly Rate", dl.format_pct(daily.get("anomaly_rate"), digits=3))

    flag_rows: list[dict[str, Any]] = []
    for label, cnt_k, rate_k in (
        ("Suspended", "suspended_count", "suspended_rate"),
        ("Limit Up", "limit_up_count", "limit_up_rate"),
        ("Limit Down", "limit_down_count", "limit_down_rate"),
        ("One-Word Limit Up", "one_word_up_count", "one_word_up_rate"),
        ("One-Word Limit Down", "one_word_down_count", "one_word_down_rate"),
        ("ST Stock", "st_count", "st_rate"),
        ("Daily Anomaly", "anomaly_count", "anomaly_rate"),
    ):
        if cnt_k in daily or rate_k in daily:
            flag_rows.append(
                {
                    "Quality Flag": label,
                    "Count": int(daily[cnt_k]) if daily.get(cnt_k) is not None else None,
                    "Rate": dl.format_pct(daily.get(rate_k), digits=3),
                }
            )
    if flag_rows:
        st.dataframe(pd.DataFrame(flag_rows), width="stretch", hide_index=True)

    missing_rates = daily.get("missing_rates")
    if isinstance(missing_rates, dict) and missing_rates:
        miss_df = pd.DataFrame(
            [
                {"Field": k, "Missing / Unknown Rate": dl.format_pct(v, digits=3)}
                for k, v in missing_rates.items()
            ]
        )
        with st.expander("Column Missing Rates"):
            st.dataframe(miss_df, width="stretch", hide_index=True)

    if min5 is not None:
        m1, m2, m3 = st.columns(3)
        m1.metric("5-Min Rows", f"{int(min5['n_rows']):,}" if "n_rows" in min5 else "N/A")
        m2.metric("5-Min Stocks", f"{int(min5['n_stocks']):,}" if "n_stocks" in min5 else "N/A")
        m3.metric("5-Min Anomaly Rate", dl.format_pct(min5.get("anomaly_rate"), digits=3))

    if cross_check is not None:
        st.caption("AKShare vs BaoStock Cross-Check")
        status = cross_check.get("status")
        if isinstance(status, str) and status.lower().startswith("offline"):
            reason = cross_check.get("reason", "skipped")
            st.info(f"AKShare cross-check status: `{status}` ({reason}).")
        else:
            cc1, cc2, cc3 = st.columns(3)
            cc1.metric(
                "Pass Ratio",
                dl.format_pct(cross_check.get("pass_ratio"), digits=2),
            )
            cc2.metric(
                "Sample Stocks",
                str(cross_check.get("n_stocks", cross_check.get("sample_size", "N/A"))),
            )
            cc3.metric(
                "Max Median Rel Diff",
                dl.format_pct(
                    cross_check.get("median_rel_diff", cross_check.get("max_rel_diff")),
                    digits=4,
                ),
            )


def main() -> None:
    st.set_page_config(page_title="Overview — AlphaLOB-Studio", page_icon="📈", layout="wide")
    st.title("📈 Overview — Portfolio NAV, Drawdown & Data Quality")

    metrics_raw = dl.load_json_report("metrics.json")
    metrics = metrics_raw if isinstance(metrics_raw, dict) else None
    dq_raw = dl.load_json_report("data_quality.json")
    dq = dq_raw if isinstance(dq_raw, dict) else None
    eq_pl = dl.load_parquet_report("equity_curve.parquet")

    dl.render_provenance_badges(metrics, extra_reports=(dq,))

    if eq_pl is None or eq_pl.is_empty():
        st.info(
            "`reports/equity_curve.parquet` is not yet available. Run the A-Share backtest "
            "pipeline to visualize NAV, excess return, drawdown, and turnover curves."
        )
    else:
        eq = eq_pl.sort("date").to_pandas() if "date" in eq_pl.columns else eq_pl.to_pandas()
        x_axis = eq["date"] if "date" in eq.columns else np.arange(len(eq))

        if "norm_nav" in eq.columns:
            port_nav = eq["norm_nav"].astype(float).to_numpy()
        elif "nav" in eq.columns:
            raw_nav = eq["nav"].astype(float).to_numpy()
            base = raw_nav[0] if raw_nav.size > 0 and raw_nav[0] > 0 else 1.0
            port_nav = raw_nav / base
        else:
            port_nav = np.ones(len(eq), dtype=np.float64)

        if "bench_nav" in eq.columns:
            bench_nav = eq["bench_nav"].astype(float).to_numpy()
        elif "bench_ret" in eq.columns:
            bench_nav = np.cumprod(1.0 + eq["bench_ret"].fillna(0.0).astype(float).to_numpy())
        else:
            bench_nav = np.ones(len(eq), dtype=np.float64)

        if "excess_nav" in eq.columns:
            excess_nav = eq["excess_nav"].astype(float).to_numpy()
        elif "excess_ret" in eq.columns:
            excess_nav = np.cumprod(1.0 + eq["excess_ret"].fillna(0.0).astype(float).to_numpy())
        else:
            excess_nav = port_nav / np.maximum(bench_nav, 1e-12)

        port_dd = _compute_drawdown_series(port_nav)
        excess_dd = _compute_drawdown_series(excess_nav)

        # KPI strip preferring metrics.json, falling back to equity_curve summary
        ann_ex_entry = dl.find_metric_entry(
            metrics,
            ("ashare.oos_ann_excess", "backtest.oos_ann_excess", "oos_ann_excess"),
        )
        ir_entry = dl.find_metric_entry(
            metrics, ("ashare.oos_ir", "backtest.oos_ir", "oos_ir")
        )
        dd_entry = dl.find_metric_entry(
            metrics, ("ashare.oos_max_dd", "backtest.oos_max_dd", "oos_max_dd")
        )
        to_entry = dl.find_metric_entry(
            metrics,
            (
                "ashare.avg_daily_turnover",
                "backtest.avg_daily_turnover",
                "avg_daily_turnover",
            ),
        )

        n_days = len(eq)
        fallback_excess = (
            float(excess_nav[-1] ** (252.0 / n_days) - 1.0)
            if n_days > 0 and excess_nav[-1] > 0
            else None
        )
        fallback_max_dd = float(-np.min(port_dd)) if port_dd.size > 0 else None
        fallback_to = (
            float(eq["turnover"].astype(float).mean()) if "turnover" in eq.columns else None
        )

        k1, k2, k3, k4 = st.columns(4)
        k1.metric(
            "Ann. Excess Return",
            dl.format_pct(ann_ex_entry["value"] if ann_ex_entry else fallback_excess),
        )
        k2.metric(
            "Information Ratio (IR)",
            dl.format_float(ir_entry["value"] if ir_entry else None, digits=2),
        )
        k3.metric(
            "Max Drawdown",
            dl.format_pct(dd_entry["value"] if dd_entry else fallback_max_dd),
        )
        k4.metric(
            "Avg Daily Turnover",
            dl.format_pct(to_entry["value"] if to_entry else fallback_to),
        )

        # Chart 1: Portfolio NAV vs Benchmark NAV & Excess NAV
        st.subheader("Portfolio NAV vs Benchmark & Excess NAV")
        fig_nav = go.Figure()
        fig_nav.add_trace(
            go.Scatter(
                x=x_axis,
                y=port_nav,
                mode="lines",
                name="Portfolio NAV",
                line={"width": 2.2},
            )
        )
        fig_nav.add_trace(
            go.Scatter(
                x=x_axis,
                y=bench_nav,
                mode="lines",
                name="Benchmark NAV",
                line={"width": 1.8, "dash": "dot"},
            )
        )
        fig_nav.add_trace(
            go.Scatter(
                x=x_axis,
                y=excess_nav,
                mode="lines",
                name="Excess NAV",
                line={"width": 2.0},
            )
        )
        fig_nav.update_layout(
            xaxis_title="Date",
            yaxis_title="Normalized NAV (Start = 1.0)",
            hovermode="x unified",
            legend={"orientation": "h", "y": 1.08},
            margin={"l": 40, "r": 20, "t": 40, "b": 40},
        )
        st.plotly_chart(fig_nav, width="stretch")

        col_l, col_r = st.columns(2)
        with col_l:
            st.subheader("Drawdown Curve")
            fig_dd = go.Figure()
            fig_dd.add_trace(
                go.Scatter(
                    x=x_axis,
                    y=port_dd * 100.0,
                    mode="lines",
                    fill="tozeroy",
                    name="Portfolio Drawdown (%)",
                )
            )
            fig_dd.add_trace(
                go.Scatter(
                    x=x_axis,
                    y=excess_dd * 100.0,
                    mode="lines",
                    name="Excess Drawdown (%)",
                    line={"dash": "dash"},
                )
            )
            fig_dd.update_layout(
                xaxis_title="Date",
                yaxis_title="Drawdown (%)",
                hovermode="x unified",
                legend={"orientation": "h", "y": 1.1},
                margin={"l": 40, "r": 20, "t": 40, "b": 40},
            )
            st.plotly_chart(fig_dd, width="stretch")

        with col_r:
            st.subheader("Daily Turnover")
            if "turnover" in eq.columns:
                to_series = eq["turnover"].astype(float) * 100.0
                to_ma20 = to_series.rolling(window=20, min_periods=1).mean()
                fig_to = go.Figure()
                fig_to.add_trace(
                    go.Bar(
                        x=x_axis,
                        y=to_series,
                        name="Daily Turnover (%)",
                        opacity=0.65,
                    )
                )
                fig_to.add_trace(
                    go.Scatter(
                        x=x_axis,
                        y=to_ma20,
                        mode="lines",
                        name="20D Rolling Mean (%)",
                        line={"width": 2.0},
                    )
                )
                fig_to.update_layout(
                    xaxis_title="Date",
                    yaxis_title="Turnover (%)",
                    hovermode="x unified",
                    legend={"orientation": "h", "y": 1.1},
                    margin={"l": 40, "r": 20, "t": 40, "b": 40},
                )
                st.plotly_chart(fig_to, width="stretch")
            else:
                st.info("Turnover column not present in `equity_curve.parquet`.")

    _render_data_quality(dq)

    dl.render_provenance_footer(
        metrics,
        extra_reports=(dq,),
        report_files=("metrics.json", "equity_curve.parquet", "data_quality.json"),
    )


if __name__ == "__main__":
    main()

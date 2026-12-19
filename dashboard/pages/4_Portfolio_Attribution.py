"""Page 4: Barra-Style Portfolio Attribution & Transaction Cost Sensitivity (Read-Only)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from dashboard import data_loader as dl  # noqa: E402

CNE_STYLE_FACTORS: tuple[str, ...] = (
    "size",
    "momentum",
    "volatility",
    "liquidity",
    "value_bp",
)


def main() -> None:
    st.set_page_config(
        page_title="Portfolio Attribution — AlphaLOB-Studio",
        page_icon="🧭",
        layout="wide",
    )
    st.title("🧭 Portfolio Attribution & Cost Sensitivity")

    metrics_raw = dl.load_json_report("metrics.json")
    metrics = metrics_raw if isinstance(metrics_raw, dict) else None
    barra_sum_raw = dl.load_json_report("barra_summary.json")
    barra_sum = barra_sum_raw if isinstance(barra_sum_raw, dict) else None
    barra_pl = dl.load_parquet_report("barra_attribution.parquet")
    cost_pl = dl.load_parquet_report("cost_sensitivity.parquet")

    dl.render_provenance_badges(
        metrics,
        extra_reports=(barra_sum,),
        show_barra_disclosure=True,
    )

    # 1. Barra-style summary KPIs & Cumulative Decomposition
    st.subheader("CNE-Like Style, Industry & Specific Alpha Decomposition")
    if barra_sum is not None:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Cum. Total Active Return", dl.format_pct(barra_sum.get("cum_total_active_ret")))
        k2.metric("Cum. Specific Alpha", dl.format_pct(barra_sum.get("cum_specific_alpha")))
        k3.metric("Cum. Style + Industry", dl.format_pct(
            (barra_sum.get("cum_style_total_contrib") or 0.0)
            + (barra_sum.get("cum_industry_contrib") or 0.0)
            if barra_sum.get("cum_style_total_contrib") is not None
            and barra_sum.get("cum_industry_contrib") is not None
            else None
        ))
        k4.metric(
            "Max Daily Identity Error",
            f"{float(barra_sum['max_daily_identity_error']):.2e}"
            if barra_sum.get("max_daily_identity_error") is not None
            else "N/A",
        )

    if barra_pl is None or barra_pl.is_empty():
        st.info(
            "`reports/barra_attribution.parquet` is not yet available. Run portfolio "
            "attribution to view cumulative CNE style, industry, and specific Alpha curves."
        )
    else:
        bdf = barra_pl.sort("date").to_pandas() if "date" in barra_pl.columns else barra_pl.to_pandas()
        x_dates = bdf["date"] if "date" in bdf.columns else bdf.index

        col_l, col_r = st.columns([3, 2])
        with col_l:
            fig_cum = go.Figure()
            series_specs: list[tuple[str, str, dict]] = [
                ("size_contrib", "Style: Size", {}),
                ("momentum_contrib", "Style: Momentum", {}),
                ("volatility_contrib", "Style: Volatility", {}),
                ("liquidity_contrib", "Style: Liquidity", {}),
                ("value_bp_contrib", "Style: Value (B/P)", {}),
                ("industry_contrib", "Industry", {"dash": "dot"}),
                ("specific_alpha", "Specific Alpha", {"width": 2.5}),
                ("total_active_ret", "Total Active Return", {"width": 2.5, "dash": "dash"}),
            ]
            for col_name, label, line_kw in series_specs:
                if col_name in bdf.columns:
                    cum_vals = bdf[col_name].astype(float).cumsum() * 100.0
                    fig_cum.add_trace(
                        go.Scatter(
                            x=x_dates,
                            y=cum_vals,
                            mode="lines",
                            name=label,
                            line=line_kw or None,
                        )
                    )
            fig_cum.update_layout(
                title="Cumulative Active Return Attribution (%)",
                xaxis_title="Date",
                yaxis_title="Cumulative Contribution (%)",
                hovermode="x unified",
                legend={"orientation": "h", "y": -0.22},
                margin={"l": 40, "r": 20, "t": 50, "b": 80},
            )
            st.plotly_chart(fig_cum, width="stretch")

        with col_r:
            breakdown_labels: list[str] = []
            breakdown_vals: list[float] = []
            for fac in CNE_STYLE_FACTORS:
                col_c = f"{fac}_contrib"
                if col_c in bdf.columns:
                    breakdown_labels.append(f"Style: {fac}")
                    breakdown_vals.append(float(bdf[col_c].astype(float).sum()) * 100.0)
            if "industry_contrib" in bdf.columns:
                breakdown_labels.append("Industry")
                breakdown_vals.append(float(bdf["industry_contrib"].astype(float).sum()) * 100.0)
            if "specific_alpha" in bdf.columns:
                breakdown_labels.append("Specific Alpha")
                breakdown_vals.append(float(bdf["specific_alpha"].astype(float).sum()) * 100.0)
            if "total_active_ret" in bdf.columns:
                breakdown_labels.append("Total Active")
                breakdown_vals.append(float(bdf["total_active_ret"].astype(float).sum()) * 100.0)

            fig_bar = go.Figure(
                go.Bar(
                    x=breakdown_labels,
                    y=breakdown_vals,
                    text=[f"{v:.2f}%" for v in breakdown_vals],
                    textposition="outside",
                )
            )
            fig_bar.update_layout(
                title="Total Cumulative Contribution Breakdown (%)",
                xaxis_title="Component",
                yaxis_title="Contribution (%)",
                margin={"l": 40, "r": 20, "t": 50, "b": 60},
            )
            st.plotly_chart(fig_bar, width="stretch")

        exp_cols = [f"{f}_exp" for f in CNE_STYLE_FACTORS if f"{f}_exp" in bdf.columns]
        if exp_cols:
            with st.expander("Daily Active CNE Style Exposures"):
                fig_exp = go.Figure()
                for col_e in exp_cols:
                    fig_exp.add_trace(
                        go.Scatter(
                            x=x_dates,
                            y=bdf[col_e].astype(float),
                            mode="lines",
                            name=col_e.replace("_exp", ""),
                        )
                    )
                fig_exp.update_layout(
                    xaxis_title="Date",
                    yaxis_title="Active Z-Score Exposure",
                    hovermode="x unified",
                    legend={"orientation": "h", "y": 1.1},
                    margin={"l": 40, "r": 20, "t": 40, "b": 40},
                )
                st.plotly_chart(fig_exp, width="stretch")

    # 2. Transaction Cost Sensitivity (10 / 30 / 50 bps)
    st.subheader("Transaction Cost Sensitivity (10 / 30 / 50 bps Two-Sided)")
    if cost_pl is None or cost_pl.is_empty():
        st.info(
            "`reports/cost_sensitivity.parquet` is not yet available. Run the A-Share "
            "cost-sensitivity sweep (10 / 30 / 50 bps) to populate this section."
        )
    else:
        cdf = (
            cost_pl.sort("cost_bps_two_side").to_pandas()
            if "cost_bps_two_side" in cost_pl.columns
            else cost_pl.to_pandas()
        )
        cost_col = "cost_bps_two_side" if "cost_bps_two_side" in cdf.columns else cdf.columns[0]
        x_bps = [f"{float(v):.0f} bps" for v in cdf[cost_col]]

        c_left, c_right = st.columns(2)
        with c_left:
            fig_cost = go.Figure()
            if "oos_ann_excess" in cdf.columns:
                vals_ex = cdf["oos_ann_excess"].astype(float) * 100.0
                fig_cost.add_trace(
                    go.Bar(
                        x=x_bps,
                        y=vals_ex,
                        name="Ann. Excess Return (%)",
                        text=[f"{v:.2f}%" for v in vals_ex],
                        textposition="outside",
                    )
                )
            if "total_cost_drag" in cdf.columns:
                vals_drag = cdf["total_cost_drag"].astype(float) * 100.0
                fig_cost.add_trace(
                    go.Bar(
                        x=x_bps,
                        y=vals_drag,
                        name="Total Cost Drag (%)",
                        text=[f"{v:.2f}%" for v in vals_drag],
                        textposition="outside",
                    )
                )
            fig_cost.update_layout(
                barmode="group",
                xaxis_title="Two-Sided Cost Level",
                yaxis_title="Percentage (%)",
                legend={"orientation": "h", "y": 1.12},
                margin={"l": 40, "r": 20, "t": 40, "b": 40},
            )
            st.plotly_chart(fig_cost, width="stretch")

        with c_right:
            fig_ir = go.Figure()
            if "oos_ir" in cdf.columns:
                vals_ir = cdf["oos_ir"].astype(float)
                fig_ir.add_trace(
                    go.Bar(
                        x=x_bps,
                        y=vals_ir,
                        name="OOS IR",
                        text=[f"{v:.2f}" for v in vals_ir],
                        textposition="outside",
                    )
                )
            if "sharpe" in cdf.columns:
                vals_sh = cdf["sharpe"].astype(float)
                fig_ir.add_trace(
                    go.Bar(
                        x=x_bps,
                        y=vals_sh,
                        name="Sharpe Ratio",
                        text=[f"{v:.2f}" for v in vals_sh],
                        textposition="outside",
                    )
                )
            fig_ir.update_layout(
                barmode="group",
                xaxis_title="Two-Sided Cost Level",
                yaxis_title="Ratio",
                legend={"orientation": "h", "y": 1.12},
                margin={"l": 40, "r": 20, "t": 40, "b": 40},
            )
            st.plotly_chart(fig_ir, width="stretch")

        st.dataframe(pd.DataFrame(cdf), width="stretch", hide_index=True)

    dl.render_provenance_footer(
        metrics,
        extra_reports=(barra_sum,),
        report_files=(
            "metrics.json",
            "barra_attribution.parquet",
            "barra_summary.json",
            "cost_sensitivity.parquet",
        ),
    )


if __name__ == "__main__":
    main()

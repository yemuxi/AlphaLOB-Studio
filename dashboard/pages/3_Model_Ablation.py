"""Page 3: Progressive Model Ablation Study (Read-Only)."""

from __future__ import annotations

import sys
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from dashboard import data_loader as dl  # noqa: E402

CANONICAL_ORDER: tuple[str, ...] = (
    "base_ridge",
    "base_rl_lgbm",
    "base_rl_gru",
    "ensemble_all",
)


def _sort_models(df):
    order_map = {m: idx for idx, m in enumerate(CANONICAL_ORDER)}
    return (
        df.assign(_ord=df["model"].map(lambda m: order_map.get(str(m), len(order_map))))
        .sort_values(["_ord", "model"])
        .drop(columns=["_ord"])
    )


def main() -> None:
    st.set_page_config(page_title="Model Ablation — AlphaLOB-Studio", page_icon="🔬", layout="wide")
    st.title("🔬 Progressive Model Ablation")
    st.caption(
        "Walk-forward progression: `base_ridge` → `base_rl_lgbm` → `base_rl_gru` → `ensemble_all`."
    )

    metrics_raw = dl.load_json_report("metrics.json")
    metrics = metrics_raw if isinstance(metrics_raw, dict) else None
    ablation_pl = dl.load_csv_report("ablation.csv")

    dl.render_provenance_badges(metrics)

    if ablation_pl is None or ablation_pl.is_empty():
        st.info(
            "`reports/ablation.csv` is not yet available. Run the walk-forward modeling & "
            "ablation pipeline to compare Ridge, LightGBM, GRU, and IC-weighted Ensemble."
        )
        dl.render_provenance_footer(metrics, report_files=("metrics.json", "ablation.csv"))
        return

    ab_df = ablation_pl.to_pandas()
    if "split" in ab_df.columns:
        splits = sorted(ab_df["split"].dropna().astype(str).unique().tolist())
        if len(splits) > 1:
            default_idx = splits.index("test") if "test" in splits else 0
            selected_split = st.selectbox("Evaluation Split", options=splits, index=default_idx)
            view_df = ab_df[ab_df["split"].astype(str) == selected_split].copy()
        else:
            view_df = ab_df.copy()
    else:
        view_df = ab_df.copy()

    if "model" in view_df.columns:
        view_df = _sort_models(view_df)

    st.subheader("Ablation Results Table")
    st.dataframe(view_df, width="stretch", hide_index=True)

    if "model" in view_df.columns:
        models = view_df["model"].astype(str).tolist()
        col_l, col_r = st.columns(2)

        with col_l:
            st.subheader("Signal Quality (RankIC & ICIR)")
            fig_sig = go.Figure()
            if "mean_rankic" in view_df.columns:
                vals = view_df["mean_rankic"].astype(float)
                fig_sig.add_trace(
                    go.Bar(
                        x=models,
                        y=vals,
                        name="Mean RankIC",
                        text=[f"{v:.4f}" for v in vals],
                        textposition="outside",
                    )
                )
            if "icir" in view_df.columns:
                vals_icir = view_df["icir"].astype(float)
                fig_sig.add_trace(
                    go.Bar(
                        x=models,
                        y=vals_icir,
                        name="ICIR",
                        text=[f"{v:.2f}" for v in vals_icir],
                        textposition="outside",
                    )
                )
            fig_sig.update_layout(
                barmode="group",
                xaxis_title="Model Stage",
                yaxis_title="Metric Value",
                legend={"orientation": "h", "y": 1.1},
                margin={"l": 40, "r": 20, "t": 40, "b": 40},
            )
            st.plotly_chart(fig_sig, width="stretch")

        with col_r:
            st.subheader("Strategy Return & Risk Comparison")
            fig_strat = go.Figure()
            for col_name, label, scale in (
                ("top_quintile_ann_ret", "Top-Quintile Ann. Ret (%)", 100.0),
                ("long_short_ann_ret", "Long-Short Ann. Ret (%)", 100.0),
                ("max_dd", "Max Drawdown (%)", 100.0),
            ):
                if col_name in view_df.columns:
                    vals = view_df[col_name].astype(float) * scale
                    fig_strat.add_trace(
                        go.Bar(
                            x=models,
                            y=vals,
                            name=label,
                            text=[f"{v:.1f}%" for v in vals],
                            textposition="outside",
                        )
                    )
            if "sharpe" in view_df.columns:
                fig_strat.add_trace(
                    go.Scatter(
                        x=models,
                        y=view_df["sharpe"].astype(float),
                        mode="lines+markers",
                        name="Sharpe Ratio",
                        yaxis="y2",
                    )
                )
                fig_strat.update_layout(
                    yaxis2={
                        "title": "Sharpe Ratio",
                        "overlaying": "y",
                        "side": "right",
                        "showgrid": False,
                    }
                )
            fig_strat.update_layout(
                barmode="group",
                xaxis_title="Model Stage",
                yaxis_title="Percentage (%)",
                legend={"orientation": "h", "y": 1.15},
                margin={"l": 40, "r": 40, "t": 40, "b": 40},
            )
            st.plotly_chart(fig_strat, width="stretch")

    dl.render_provenance_footer(metrics, report_files=("metrics.json", "ablation.csv"))


if __name__ == "__main__":
    main()

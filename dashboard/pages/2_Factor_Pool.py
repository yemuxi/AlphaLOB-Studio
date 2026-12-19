"""Page 2: RL-Mined Alpha Factor Pool, IC Decay & 5-Quintile Monotonicity (Read-Only)."""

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

PREFERRED_POOL_COLS: tuple[str, ...] = (
    "expr_str",
    "train_rankic",
    "val_rankic",
    "test_rankic",
    "max_pool_corr",
    "holm_p_val",
    "n_trials",
    "weight",
)


def main() -> None:
    st.set_page_config(page_title="Factor Pool — AlphaLOB-Studio", page_icon="🧬", layout="wide")
    st.title("🧬 RL-Mined Factor Pool & Signal Diagnostics")

    metrics_raw = dl.load_json_report("metrics.json")
    metrics = metrics_raw if isinstance(metrics_raw, dict) else None
    pool_pl = dl.load_parquet_report("factor_pool.parquet")
    ic_decay_pl = dl.load_parquet_report("ic_decay.parquet")
    qnav_pl = dl.load_parquet_report("quantile_nav.parquet")

    dl.render_provenance_badges(metrics)

    # 1. RL-Mined Factor Pool Table
    st.subheader("RL-Mined Orthogonal Factor Pool")
    if pool_pl is None or pool_pl.is_empty():
        st.info(
            "`reports/factor_pool.parquet` is not yet available. Run the RL alpha mining "
            "pipeline to populate discovered expressions and multiple-testing diagnostics."
        )
    else:
        pool_df = pool_pl.to_pandas()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Pool Factors", str(len(pool_df)))
        n_trials_val = (
            int(pool_df["n_trials"].max())
            if "n_trials" in pool_df.columns and not pool_df["n_trials"].isna().all()
            else None
        )
        c2.metric("Total Trials (`n_trials`)", f"{n_trials_val:,}" if n_trials_val is not None else "N/A")
        max_corr = (
            float(pool_df["max_pool_corr"].max())
            if "max_pool_corr" in pool_df.columns and not pool_df["max_pool_corr"].isna().all()
            else None
        )
        c3.metric("Max Pairwise |Corr|", dl.format_float(max_corr, digits=3))
        if "holm_p_val" in pool_df.columns:
            n_sig = int((pool_df["holm_p_val"].astype(float) < 0.05).sum())
            c4.metric("Holm-Bonferroni p < 0.05", f"{n_sig} / {len(pool_df)}")
        else:
            c4.metric("Holm-Bonferroni p < 0.05", "N/A")

        ordered_cols = [c for c in PREFERRED_POOL_COLS if c in pool_df.columns]
        extra_cols = [c for c in pool_df.columns if c not in ordered_cols]
        st.dataframe(pool_df[ordered_cols + extra_cols], width="stretch", hide_index=True)

    col_left, col_right = st.columns(2)

    # 2. IC Decay Bar Chart
    with col_left:
        st.subheader("Forward-Return IC Decay")
        if ic_decay_pl is None or ic_decay_pl.is_empty():
            st.info("`reports/ic_decay.parquet` is not yet available.")
        else:
            ic_df = ic_decay_pl.sort("horizon").to_pandas() if "horizon" in ic_decay_pl.columns else ic_decay_pl.to_pandas()
            x_labels = [f"{int(h)}D" for h in ic_df["horizon"]] if "horizon" in ic_df.columns else ic_df.index.astype(str)
            y_ic = ic_df["mean_rankic"].astype(float) if "mean_rankic" in ic_df.columns else pd.Series(dtype=float)

            fig_ic = go.Figure()
            fig_ic.add_trace(
                go.Bar(
                    x=x_labels,
                    y=y_ic,
                    name="Mean RankIC",
                    text=[f"{v:.4f}" for v in y_ic],
                    textposition="outside",
                )
            )
            if "icir" in ic_df.columns:
                fig_ic.add_trace(
                    go.Scatter(
                        x=x_labels,
                        y=ic_df["icir"].astype(float),
                        name="ICIR",
                        mode="lines+markers",
                        yaxis="y2",
                    )
                )
                fig_ic.update_layout(
                    yaxis2={
                        "title": "ICIR",
                        "overlaying": "y",
                        "side": "right",
                        "showgrid": False,
                    }
                )
            fig_ic.update_layout(
                xaxis_title="Holding Horizon (Trading Days)",
                yaxis_title="Mean RankIC",
                legend={"orientation": "h", "y": 1.12},
                margin={"l": 40, "r": 40, "t": 40, "b": 40},
            )
            st.plotly_chart(fig_ic, width="stretch")

    # 3. 5-Quintile Cumulative NAV Monotonicity Curves
    with col_right:
        st.subheader("5-Quintile Cumulative NAV Monotonicity")
        if qnav_pl is None or qnav_pl.is_empty():
            st.info("`reports/quantile_nav.parquet` is not yet available.")
        else:
            q_df = qnav_pl.sort("date").to_pandas() if "date" in qnav_pl.columns else qnav_pl.to_pandas()
            fig_q = go.Figure()

            q_nav_cols = sorted(
                [c for c in q_df.columns if c.lower().startswith("q") and c.lower().endswith("_nav")]
            )
            if q_nav_cols:
                x_vals = q_df["date"] if "date" in q_df.columns else q_df.index
                for col_name in q_nav_cols:
                    label = col_name.split("_")[0].upper()
                    fig_q.add_trace(
                        go.Scatter(
                            x=x_vals,
                            y=q_df[col_name].astype(float),
                            mode="lines",
                            name=label,
                        )
                    )
                if "long_short_nav" in q_df.columns:
                    fig_q.add_trace(
                        go.Scatter(
                            x=x_vals,
                            y=q_df["long_short_nav"].astype(float),
                            mode="lines",
                            name="Long-Short (Top-Bottom)",
                            line={"dash": "dash", "width": 2.2},
                        )
                    )
            elif {"date", "quantile", "nav"}.issubset(set(q_df.columns)):
                for q_val, grp in q_df.groupby("quantile", sort=True):
                    fig_q.add_trace(
                        go.Scatter(
                            x=grp["date"],
                            y=grp["nav"].astype(float),
                            mode="lines",
                            name=str(q_val),
                        )
                    )
            else:
                st.info("Unrecognized column schema in `reports/quantile_nav.parquet`.")

            if fig_q.data:
                fig_q.update_layout(
                    xaxis_title="Date",
                    yaxis_title="Cumulative NAV",
                    hovermode="x unified",
                    legend={"orientation": "h", "y": 1.12},
                    margin={"l": 40, "r": 20, "t": 40, "b": 40},
                )
                st.plotly_chart(fig_q, width="stretch")

    dl.render_provenance_footer(
        metrics,
        report_files=(
            "metrics.json",
            "factor_pool.parquet",
            "ic_decay.parquet",
            "quantile_nav.parquet",
        ),
    )


if __name__ == "__main__":
    main()

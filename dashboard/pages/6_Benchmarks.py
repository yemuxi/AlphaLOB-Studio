"""Page 6: Systems Benchmarks — Polars vs Pandas & Numba @njit vs Python (Read-Only)."""

from __future__ import annotations

import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from dashboard import data_loader as dl  # noqa: E402


def _first_numeric(d: Mapping[str, Any] | None, keys: tuple[str, ...]) -> float | None:
    if not isinstance(d, Mapping):
        return None
    for k in keys:
        cur: Any = d
        for part in k.split("."):
            if isinstance(cur, Mapping) and part in cur:
                cur = cur[part]
            else:
                cur = None
                break
        if isinstance(cur, (int, float)) and not isinstance(cur, bool):
            val = float(cur)
            if val == val:  # finite / non-NaN
                return val
    return None


def _first_duration_sec(
    d: Mapping[str, Any] | None,
    sec_keys: tuple[str, ...],
    ms_keys: tuple[str, ...],
) -> float | None:
    """Resolve a duration in seconds from either second-unit or millisecond-unit keys."""
    val_sec = _first_numeric(d, sec_keys)
    if val_sec is not None:
        return val_sec
    val_ms = _first_numeric(d, ms_keys)
    if val_ms is not None:
        return val_ms / 1000.0
    return None


def _format_duration(sec: float | None) -> str:
    """Format a duration cleanly in ms (< 1s) or s (>= 1s), or 'N/A' if missing."""
    if sec is None or sec != sec:
        return "N/A"
    if sec < 1.0:
        return f"{sec * 1000.0:.2f} ms"
    return f"{sec:.3f} s"


def _render_polars_vs_pandas(bench: dict[str, Any] | None) -> None:
    st.subheader("1. Feature Pipeline: Polars vs Pandas")
    if bench is None:
        st.info(
            "`reports/bench_polars_vs_pandas.json` is not yet available. Run "
            "`benchmarks/bench_polars_vs_pandas.py` to generate runtime and peak RSS metrics."
        )
        return

    polars_sec = _first_numeric(
        bench,
        (
            "polars_sec_median",
            "polars_median_sec",
            "polars_sec",
            "polars.median_sec",
            "polars.runtime_sec",
            "polars.wall_sec",
            "summary.polars_sec_median",
            "summary.polars_median_sec",
            "summary.polars_sec",
        ),
    )
    pandas_sec = _first_numeric(
        bench,
        (
            "pandas_sec_median",
            "pandas_median_sec",
            "pandas_sec",
            "pandas.median_sec",
            "pandas.runtime_sec",
            "pandas.wall_sec",
            "summary.pandas_sec_median",
            "summary.pandas_median_sec",
            "summary.pandas_sec",
        ),
    )
    speedup = _first_numeric(
        bench,
        (
            "speedup_median",
            "speedup",
            "runtime_speedup",
            "polars_speedup",
            "summary.speedup_median",
            "summary.speedup",
        ),
    )
    if speedup is None and polars_sec and pandas_sec and polars_sec > 0:
        speedup = pandas_sec / polars_sec

    polars_rss = _first_numeric(
        bench,
        (
            "polars_peak_rss_mb",
            "polars_rss_mb",
            "polars.peak_rss_mb",
            "summary.polars_peak_rss_mb",
        ),
    )
    pandas_rss = _first_numeric(
        bench,
        (
            "pandas_peak_rss_mb",
            "pandas_rss_mb",
            "pandas.peak_rss_mb",
            "summary.pandas_peak_rss_mb",
        ),
    )
    rss_red_pct = _first_numeric(
        bench,
        (
            "peak_rss_reduction_pct",
            "rss_reduction_pct",
            "memory_reduction_pct",
            "summary.peak_rss_reduction_pct",
            "summary.rss_reduction_pct",
        ),
    )
    if rss_red_pct is None and polars_rss is not None and pandas_rss and pandas_rss > 0:
        rss_red_pct = (1.0 - polars_rss / pandas_rss) * 100.0

    parity_diff = _first_numeric(bench, ("parity_max_abs_diff",))

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Polars Speedup", dl.format_float(speedup, digits=2, suffix="x"))
    k2.metric(
        "Peak RSS Reduction",
        dl.format_float(rss_red_pct, digits=1, suffix="%"),
    )
    k3.metric("Polars Median Runtime", _format_duration(polars_sec))
    k4.metric("Pandas Median Runtime", _format_duration(pandas_sec))

    if parity_diff is not None:
        st.caption(
            f"Numerical Parity Verified (Polars vs Pandas `max_abs_diff`): `{parity_diff:.2e}`"
        )

    col_l, col_r = st.columns(2)
    with col_l:
        if polars_sec is not None and pandas_sec is not None:
            fig_rt = go.Figure(
                go.Bar(
                    x=["Pandas", "Polars"],
                    y=[pandas_sec, polars_sec],
                    text=[_format_duration(pandas_sec), _format_duration(polars_sec)],
                    textposition="outside",
                )
            )
            fig_rt.update_layout(
                title="Median Wall-Clock Runtime (Seconds, Lower = Better)",
                yaxis_title="Seconds",
                margin={"l": 40, "r": 20, "t": 50, "b": 40},
            )
            st.plotly_chart(fig_rt, width="stretch")

    with col_r:
        if polars_rss is not None and pandas_rss is not None:
            fig_mem = go.Figure(
                go.Bar(
                    x=["Pandas", "Polars"],
                    y=[pandas_rss, polars_rss],
                    text=[f"{pandas_rss:.1f} MB", f"{polars_rss:.1f} MB"],
                    textposition="outside",
                )
            )
            fig_mem.update_layout(
                title="Peak RSS Memory Usage (MB, Lower = Better)",
                yaxis_title="Peak RSS (MB)",
                margin={"l": 40, "r": 20, "t": 50, "b": 40},
            )
            st.plotly_chart(fig_mem, width="stretch")

    tasks = bench.get("tasks") or bench.get("operations") or bench.get("workloads")
    if isinstance(tasks, list) and tasks:
        st.dataframe(pd.DataFrame(tasks), width="stretch", hide_index=True)


def _render_numba_vs_python(bench: dict[str, Any] | None) -> None:
    st.subheader("2. L2 Matching Engine: Numba `@njit` vs Pure Python")
    if bench is None:
        st.info(
            "`reports/bench_numba_vs_python.json` is not yet available. Run "
            "`benchmarks/bench_numba_vs_python.py` to generate warm speedup, cold JIT "
            "compile time, and throughput metrics."
        )
        return

    cold_compile_sec = _first_duration_sec(
        bench,
        sec_keys=(
            "cold_jit_compile_sec",
            "cold_compile_sec",
            "numba_cold_compile_sec",
            "numba_cold_sec",
            "numba.cold_compile_sec",
            "numba.cold_sec",
            "jit_compile_sec",
        ),
        ms_keys=(
            "numba_cold_ms",
            "cold_jit_compile_ms",
            "cold_compile_ms",
            "numba.cold_ms",
        ),
    )
    numba_warm_sec = _first_duration_sec(
        bench,
        sec_keys=(
            "numba_warm_sec_median",
            "numba_warm_median_sec",
            "numba_warm_sec",
            "warm_runtime_sec",
            "numba.warm_median_sec",
            "numba.warm_sec",
        ),
        ms_keys=(
            "numba_warm_ms_median",
            "numba_warm_ms",
            "warm_runtime_ms",
            "numba.warm_ms_median",
            "numba.warm_ms",
        ),
    )
    python_sec = _first_duration_sec(
        bench,
        sec_keys=(
            "python_sec_median",
            "python_median_sec",
            "python_sec",
            "pure_python_sec",
            "python.median_sec",
            "python.runtime_sec",
        ),
        ms_keys=(
            "python_ms_median",
            "python_ms",
            "pure_python_ms",
            "python.ms_median",
            "python.ms",
        ),
    )
    warm_speedup = _first_numeric(
        bench,
        ("speedup", "warm_speedup", "numba_warm_speedup", "numba.warm_speedup"),
    )
    if warm_speedup is None and numba_warm_sec and python_sec and numba_warm_sec > 0:
        warm_speedup = python_sec / numba_warm_sec

    n_events = _first_numeric(bench, ("n_events", "events", "num_events"))
    wan_tps = _first_numeric(
        bench,
        (
            "ticks_per_sec_wan",
            "throughput_wan_ticks_per_sec",
            "numba_throughput_wan_ticks_per_sec",
            "warm_throughput_wan_ticks_per_sec",
            "numba.ticks_per_sec_wan",
            "numba.throughput_wan_ticks_per_sec",
        ),
    )
    raw_tps = _first_numeric(
        bench,
        (
            "throughput_events_per_sec",
            "numba_throughput_events_per_sec",
            "warm_throughput_events_per_sec",
            "numba.throughput_events_per_sec",
        ),
    )
    if wan_tps is None and raw_tps is not None:
        wan_tps = raw_tps / 10_000.0
    if wan_tps is None and n_events and numba_warm_sec and numba_warm_sec > 0:
        wan_tps = (n_events / numba_warm_sec) / 10_000.0

    # Explicitly display cold JIT compile time alongside warm runtime (anti-cherry-picking)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Warm Speedup (Numba vs Python)", dl.format_float(warm_speedup, digits=1, suffix="x"))
    k2.metric(
        "Single-Core Throughput",
        dl.format_float(wan_tps, digits=2, suffix=" 万 Tick/s"),
    )
    k3.metric("Warm Runtime (Numba @njit)", _format_duration(numba_warm_sec))
    k4.metric("Cold JIT Compile Time (1st Call)", _format_duration(cold_compile_sec))

    if "bit_exact_parity" in bench:
        parity_status = "PASS (100% bit-exact fills & order statuses)" if bench.get("bit_exact_parity") else "FAIL"
        st.caption(f"Numba `@njit` vs Pure Python Parity: `{parity_status}`")

    col_l, col_r = st.columns(2)
    with col_l:
        labels: list[str] = []
        values_ms: list[float] = []
        if python_sec is not None:
            labels.append("Pure Python")
            values_ms.append(python_sec * 1000.0)
        if cold_compile_sec is not None:
            labels.append("Numba Cold (incl. JIT)")
            values_ms.append(cold_compile_sec * 1000.0)
        if numba_warm_sec is not None:
            labels.append("Numba Warm (@njit)")
            values_ms.append(numba_warm_sec * 1000.0)

        if labels:
            fig_nb = go.Figure(
                go.Bar(
                    x=labels,
                    y=values_ms,
                    text=[f"{v:.2f} ms" for v in values_ms],
                    textposition="outside",
                )
            )
            use_log = min(values_ms) > 0 and max(values_ms) > 20 * min(values_ms)
            fig_nb.update_layout(
                title="Runtime Comparison: Pure Python vs Numba Cold vs Numba Warm",
                yaxis_title="Milliseconds (Log Scale)" if use_log else "Milliseconds",
                yaxis_type="log" if use_log else "linear",
                margin={"l": 40, "r": 20, "t": 50, "b": 40},
            )
            st.plotly_chart(fig_nb, width="stretch")

    with col_r:
        py_wan_tps = (
            (n_events / python_sec) / 10_000.0
            if n_events and python_sec and python_sec > 0
            else None
        )
        tp_labels: list[str] = []
        tp_vals: list[float] = []
        if py_wan_tps is not None:
            tp_labels.append("Pure Python")
            tp_vals.append(py_wan_tps)
        if wan_tps is not None:
            tp_labels.append("Numba Warm (@njit)")
            tp_vals.append(wan_tps)

        if tp_labels:
            fig_tp = go.Figure(
                go.Bar(
                    x=tp_labels,
                    y=tp_vals,
                    text=[f"{v:.2f} 万/s" for v in tp_vals],
                    textposition="outside",
                )
            )
            fig_tp.update_layout(
                title="Single-Core L2 Event Throughput (万 Tick/sec, Higher = Better)",
                yaxis_title="万 Tick / sec",
                margin={"l": 40, "r": 20, "t": 50, "b": 40},
            )
            st.plotly_chart(fig_tp, width="stretch")

    meta_rows = [
        {"Field": k, "Value": str(v)}
        for k, v in bench.items()
        if not isinstance(v, (dict, list))
    ]
    if meta_rows:
        with st.expander("Raw Numba Benchmark Metadata"):
            st.dataframe(pd.DataFrame(meta_rows), width="stretch", hide_index=True)


def main() -> None:
    st.set_page_config(page_title="Benchmarks — AlphaLOB-Studio", page_icon="🚀", layout="wide")
    st.title("🚀 Systems Performance Benchmarks")

    metrics_raw = dl.load_json_report("metrics.json")
    metrics = metrics_raw if isinstance(metrics_raw, dict) else None
    polars_raw = dl.load_json_report("bench_polars_vs_pandas.json")
    polars_bench = polars_raw if isinstance(polars_raw, dict) else None
    numba_raw = dl.load_json_report("bench_numba_vs_python.json")
    numba_bench = numba_raw if isinstance(numba_raw, dict) else None

    dl.render_provenance_badges(
        metrics,
        extra_reports=(polars_bench, numba_bench),
        show_simulated_banner=True,
    )

    _render_polars_vs_pandas(polars_bench)
    st.divider()
    _render_numba_vs_python(numba_bench)

    dl.render_provenance_footer(
        metrics,
        extra_reports=(polars_bench, numba_bench),
        report_files=(
            "metrics.json",
            "bench_polars_vs_pandas.json",
            "bench_numba_vs_python.json",
        ),
    )


if __name__ == "__main__":
    main()

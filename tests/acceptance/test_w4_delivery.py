"""Independent adversarial Wave 4 acceptance test suite (Tasks W4-M7a & W4-M7b).

Covers:
1. Dashboard read-only AST import guard, zero hardcoded metrics, and headless Streamlit
   AppTest rendering on BOTH empty reports/ AND real end-to-end smoke pipeline artifacts.
2. Benchmark methodological rigor (isolated subprocesses, psutil RSS polling, no tracemalloc,
   numerical/bit-exact parity, cold vs warm Numba separation, zero test-date reads).
3. Pipeline & single-read test-period lock AST audit, zero retraining in final_eval.py,
   end-to-end isolated smoke run, make_metrics.py --check negative/adversarial gates, and
   --render-resume honesty/framing checks.
4. Docs & CI YAML integrity checks.
"""

from __future__ import annotations

import ast
import datetime as dt
import json
import math
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
import yaml
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DASHBOARD_DIR = PROJECT_ROOT / "dashboard"
BENCHMARKS_DIR = PROJECT_ROOT / "benchmarks"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"

FORBIDDEN_DASHBOARD_PREFIXES: tuple[str, ...] = (
    "alphalob.mining",
    "alphalob.models",
    "alphalob.portfolio",
    "alphalob.backtest",
    "alphalob.execution",
    "alphalob.engine",
    "alphalob.sim",
    "alphalob.data",
    "alphalob.factors",
    "alphalob.analytics",
)

DASHBOARD_PAGES: tuple[Path, ...] = (
    DASHBOARD_DIR / "app.py",
    DASHBOARD_DIR / "pages" / "1_Overview.py",
    DASHBOARD_DIR / "pages" / "2_Factor_Pool.py",
    DASHBOARD_DIR / "pages" / "3_Model_Ablation.py",
    DASHBOARD_DIR / "pages" / "4_Portfolio_Attribution.py",
    DASHBOARD_DIR / "pages" / "5_Optimal_Execution.py",
    DASHBOARD_DIR / "pages" / "6_Benchmarks.py",
)

LOCKED_TEST_DATES: tuple[str, ...] = (
    "2024-01-01",
    "2024-12-08",
    "2024-12-09",
    "2024-12-10",
)

REQUIRED_12_KEYS: tuple[str, ...] = (
    "bench.polars_vs_pandas.speedup_median",
    "bench.polars_vs_pandas.peak_rss_reduction_pct",
    "factor_pool.oos_mean_rankic",
    "factor_pool.oos_icir",
    "backtest.cost_bps_two_side",
    "backtest.oos_ann_excess",
    "backtest.oos_ir",
    "backtest.oos_max_dd",
    "bench.numba_vs_python.speedup",
    "bench.numba_vs_python.ticks_per_sec_wan",
    "execution.is_reduction_bps_vs_twap",
    "execution.is_reduction_bps_vs_vwap",
)


def _run_cmd(args: list[str], timeout: int = 180) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args,
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _docstring_ids(tree: ast.AST) -> set[int]:
    ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                ids.add(id(node.body[0].value))
    return ids


# ---------------------------------------------------------------------------
# Module-scoped isolated end-to-end smoke run (NEVER pollutes repo reports/)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def e2e_smoke_env(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Execute full isolated smoke pipeline into a temporary directory."""
    root = tmp_path_factory.mktemp("w4_e2e_smoke")
    data_dir = root / "data"
    art_dir = root / "artifacts"
    rep_dir = root / "reports"
    resume_path = root / "resume_final.md"

    # 1. Train & validate pipeline (allow_test=False)
    r1 = _run_cmd(
        [
            sys.executable,
            str(SCRIPTS_DIR / "run_pipeline.py"),
            "--profile",
            "mvp",
            "--fast-smoke",
            "--seed",
            "42",
            "--data-dir",
            str(data_dir),
            "--artifacts-dir",
            str(art_dir),
            "--reports-dir",
            str(rep_dir),
            "--cpu",
            "--skip-akshare",
        ],
        timeout=240,
    )
    assert r1.returncode == 0, f"run_pipeline.py failed:\nSTDOUT:\n{r1.stdout}\nSTDERR:\n{r1.stderr}"

    # 2. Single-pass frozen test evaluation (allow_test=True)
    r2 = _run_cmd(
        [
            sys.executable,
            str(SCRIPTS_DIR / "final_eval.py"),
            "--profile",
            "mvp",
            "--fast-smoke",
            "--seed",
            "42",
            "--data-dir",
            str(data_dir),
            "--artifacts-dir",
            str(art_dir),
            "--reports-dir",
            str(rep_dir),
        ],
        timeout=240,
    )
    assert r2.returncode == 0, f"final_eval.py failed:\nSTDOUT:\n{r2.stdout}\nSTDERR:\n{r2.stderr}"

    # 3. Polars vs Pandas fast smoke benchmark
    r3 = _run_cmd(
        [
            sys.executable,
            str(BENCHMARKS_DIR / "bench_polars_vs_pandas.py"),
            "--rows",
            "20000",
            "--repeats",
            "2",
            "--output",
            str(rep_dir / "bench_polars_vs_pandas.json"),
        ],
        timeout=120,
    )
    assert r3.returncode == 0, f"bench_polars_vs_pandas.py failed:\nSTDOUT:\n{r3.stdout}\nSTDERR:\n{r3.stderr}"

    # 4. Numba vs Python fast smoke benchmark
    r4 = _run_cmd(
        [
            sys.executable,
            str(BENCHMARKS_DIR / "bench_numba_vs_python.py"),
            "--events",
            "10000",
            "--repeats",
            "2",
            "--n-orders",
            "100",
            "--output",
            str(rep_dir / "bench_numba_vs_python.json"),
        ],
        timeout=120,
    )
    assert r4.returncode == 0, f"bench_numba_vs_python.py failed:\nSTDOUT:\n{r4.stdout}\nSTDERR:\n{r4.stderr}"

    # 5. Aggregate, verify provenance, and render resume copy
    r5 = _run_cmd(
        [
            sys.executable,
            str(SCRIPTS_DIR / "make_metrics.py"),
            "--reports-dir",
            str(rep_dir),
            "--output",
            str(rep_dir / "metrics.json"),
            "--check",
            "--render-resume",
            str(resume_path),
        ],
        timeout=60,
    )
    assert r5.returncode == 0, f"make_metrics.py failed:\nSTDOUT:\n{r5.stdout}\nSTDERR:\n{r5.stderr}"

    return {
        "root": root,
        "data_dir": data_dir,
        "art_dir": art_dir,
        "rep_dir": rep_dir,
        "metrics_json": rep_dir / "metrics.json",
        "resume_md": resume_path,
    }


# ---------------------------------------------------------------------------
# 1. Dashboard Read-Only Audit, Zero Hardcoded Metrics & Real-Artifact Render
# ---------------------------------------------------------------------------


def test_dashboard_ast_zero_compute_imports_including_dynamic() -> None:
    """Independent AST scan across ALL dashboard/**/*.py for static & dynamic forbidden imports."""
    py_files = sorted(DASHBOARD_DIR.rglob("*.py"))
    assert len(py_files) >= 8

    violations: list[str] = []
    for py_path in py_files:
        tree = ast.parse(py_path.read_text(encoding="utf-8-sig"), filename=str(py_path))
        rel = py_path.relative_to(PROJECT_ROOT).as_posix()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if any(
                        alias.name == p or alias.name.startswith(f"{p}.")
                        for p in FORBIDDEN_DASHBOARD_PREFIXES
                    ):
                        violations.append(f"{rel}:{node.lineno} import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if any(mod == p or mod.startswith(f"{p}.") for p in FORBIDDEN_DASHBOARD_PREFIXES):
                    violations.append(f"{rel}:{node.lineno} from {mod} import ...")
                if mod == "alphalob":
                    for alias in node.names:
                        full = f"alphalob.{alias.name}"
                        if full in FORBIDDEN_DASHBOARD_PREFIXES:
                            violations.append(f"{rel}:{node.lineno} from alphalob import {alias.name}")
            elif isinstance(node, ast.Call):
                fn_name = ""
                if isinstance(node.func, ast.Name):
                    fn_name = node.func.id
                elif isinstance(node.func, ast.Attribute):
                    fn_name = node.func.attr
                if fn_name in ("__import__", "import_module") and node.args:
                    arg0 = node.args[0]
                    if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                        if any(
                            arg0.value == p or arg0.value.startswith(f"{p}.")
                            for p in FORBIDDEN_DASHBOARD_PREFIXES
                        ):
                            violations.append(f"{rel}:{node.lineno} dynamic import {arg0.value!r}")

    assert not violations, f"Forbidden compute imports in dashboard/:\n" + "\n".join(violations)


def test_dashboard_ast_zero_hardcoded_metric_literals() -> None:
    """Independent AST scan: dashboard/ must never hardcode metric values or default metric numbers."""
    from scripts.make_metrics import _scan_hardcoded_metric_literals

    py_files = sorted(DASHBOARD_DIR.rglob("*.py"))
    violations = _scan_hardcoded_metric_literals(py_files)

    # Also ensure no st.metric(..., value=<numeric literal>) calls exist in dashboard/
    for py_path in py_files:
        tree = ast.parse(py_path.read_text(encoding="utf-8-sig"), filename=str(py_path))
        rel = py_path.relative_to(PROJECT_ROOT).as_posix()
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr == "metric":
                    # Check 2nd positional arg or 'value' kwarg
                    val_node = node.args[1] if len(node.args) >= 2 else None
                    for kw in node.keywords:
                        if kw.arg == "value":
                            val_node = kw.value
                    if isinstance(val_node, ast.Constant) and isinstance(
                        val_node.value, (int, float)
                    ):
                        violations.append(
                            f"{rel}:{node.lineno} st.metric with hardcoded numeric value {val_node.value!r}"
                        )

    assert not violations, "Hardcoded metrics found in dashboard/:\n" + "\n".join(violations)


def test_dashboard_empty_reports_headless_render(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """App and all 6 pages render cleanly with empty reports/ and required static disclosures."""
    monkeypatch.setenv("ALPHALOB_REPORTS_DIR", str(tmp_path))

    for page_path in DASHBOARD_PAGES:
        at = AppTest.from_file(str(page_path), default_timeout=25)
        at.run()
        assert len(at.exception) == 0, f"{page_path.name} raised on empty reports: {at.exception}"
        assert len(at.info) >= 1, f"{page_path.name} missing fallback notice on empty reports"

        if page_path.name == "4_Portfolio_Attribution.py":
            assert any("CNE-like style factors" in el.value for el in at.info)
        if page_path.name == "5_Optimal_Execution.py":
            assert any("SIMULATED L2" in el.value for el in at.warning)


def test_dashboard_app_binds_real_metrics_json_kpis(
    e2e_smoke_env: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """dashboard/app.py must bind real reports/metrics.json keys emitted by scripts/make_metrics.py."""
    monkeypatch.setenv("ALPHALOB_REPORTS_DIR", str(e2e_smoke_env["rep_dir"]))

    at_app = AppTest.from_file(str(DASHBOARD_DIR / "app.py"), default_timeout=25)
    at_app.run()
    assert len(at_app.exception) == 0, f"app.py raised: {at_app.exception}"
    assert any("PROVISIONAL" in w.value for w in at_app.warning)

    app_metrics = {m.label: m.value for m in at_app.metric}
    assert len(app_metrics) >= 7
    na_app_kpis = {lbl: val for lbl, val in app_metrics.items() if val == "N/A"}
    assert not na_app_kpis, (
        f"dashboard/app.py failed to bind real reports/metrics.json keys (got N/A): {na_app_kpis}. "
        f"All metrics: {app_metrics}"
    )


def test_dashboard_pages_1_to_4_render_real_e2e_reports(
    e2e_smoke_env: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pages 1..4 render cleanly on real end-to-end smoke artifacts with PROVISIONAL & CNE disclosures."""
    monkeypatch.setenv("ALPHALOB_REPORTS_DIR", str(e2e_smoke_env["rep_dir"]))

    # Page 1: Overview
    at_p1 = AppTest.from_file(str(DASHBOARD_DIR / "pages" / "1_Overview.py"), default_timeout=25)
    at_p1.run()
    assert len(at_p1.exception) == 0, f"1_Overview.py raised: {at_p1.exception}"
    assert any("PROVISIONAL" in w.value for w in at_p1.warning)
    assert any("offline_skipped" in el.value for el in at_p1.info), (
        "1_Overview.py did not render akshare_cross_check offline_skipped status from real data_quality.json."
    )
    p1_metrics = {m.label: m.value for m in at_p1.metric}
    assert p1_metrics.get("Ann. Excess Return") != "N/A"
    assert p1_metrics.get("Information Ratio (IR)") != "N/A"
    assert p1_metrics.get("Max Drawdown") != "N/A"

    # Page 2: Factor Pool
    at_p2 = AppTest.from_file(str(DASHBOARD_DIR / "pages" / "2_Factor_Pool.py"), default_timeout=25)
    at_p2.run()
    assert len(at_p2.exception) == 0, f"2_Factor_Pool.py raised: {at_p2.exception}"
    assert any("PROVISIONAL" in w.value for w in at_p2.warning)
    assert len(at_p2.dataframe) >= 1

    # Page 3: Model Ablation
    at_p3 = AppTest.from_file(str(DASHBOARD_DIR / "pages" / "3_Model_Ablation.py"), default_timeout=25)
    at_p3.run()
    assert len(at_p3.exception) == 0, f"3_Model_Ablation.py raised: {at_p3.exception}"
    assert any("PROVISIONAL" in w.value for w in at_p3.warning)
    assert len(at_p3.dataframe) >= 1

    # Page 4: Portfolio Attribution
    at_p4 = AppTest.from_file(
        str(DASHBOARD_DIR / "pages" / "4_Portfolio_Attribution.py"), default_timeout=25
    )
    at_p4.run()
    assert len(at_p4.exception) == 0, f"4_Portfolio_Attribution.py raised: {at_p4.exception}"
    assert any("PROVISIONAL" in w.value for w in at_p4.warning)
    assert any("CNE-like style factors" in el.value for el in at_p4.info)
    p4_metrics = {m.label: m.value for m in at_p4.metric}
    assert p4_metrics.get("Cum. Total Active Return") != "N/A"
    assert p4_metrics.get("Cum. Specific Alpha") != "N/A"


def test_dashboard_page_5_execution_renders_paired_summary_on_real_report(
    e2e_smoke_env: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Page 5 must display SIMULATED L2 banner AND Paired Bootstrap IS Reduction table from real execution_summary.json."""
    monkeypatch.setenv("ALPHALOB_REPORTS_DIR", str(e2e_smoke_env["rep_dir"]))

    at_p5 = AppTest.from_file(
        str(DASHBOARD_DIR / "pages" / "5_Optimal_Execution.py"), default_timeout=25
    )
    at_p5.run()
    assert len(at_p5.exception) == 0, f"5_Optimal_Execution.py raised: {at_p5.exception}"
    assert any("PROVISIONAL" in w.value for w in at_p5.warning)
    assert any("SIMULATED L2" in w.value for w in at_p5.warning)
    assert len(at_p5.dataframe) >= 2, (
        "5_Optimal_Execution.py did not render Paired Bootstrap IS Reduction table from real "
        "execution_summary.json (uses 'paired_vs_twap'/'paired_vs_vwap', not 'paired_vs_baselines')."
    )


def test_dashboard_page_6_benchmarks_renders_real_cold_and_warm_kpis(
    e2e_smoke_env: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Page 6 must display SIMULATED L2 banner AND real numeric Polars + Numba Cold JIT + Warm KPIs."""
    monkeypatch.setenv("ALPHALOB_REPORTS_DIR", str(e2e_smoke_env["rep_dir"]))

    at_p6 = AppTest.from_file(str(DASHBOARD_DIR / "pages" / "6_Benchmarks.py"), default_timeout=25)
    at_p6.run()
    assert len(at_p6.exception) == 0, f"6_Benchmarks.py raised: {at_p6.exception}"
    assert any("PROVISIONAL" in w.value for w in at_p6.warning)
    assert any("SIMULATED L2" in w.value for w in at_p6.warning)

    p6_metrics = {m.label: m.value for m in at_p6.metric}
    assert len(p6_metrics) == 8, f"Expected 8 KPI cards on 6_Benchmarks.py, got {len(p6_metrics)}: {p6_metrics}"
    na_p6_kpis = {lbl: val for lbl, val in p6_metrics.items() if val == "N/A"}
    assert not na_p6_kpis, (
        f"6_Benchmarks.py failed to bind real benchmark JSON fields (got N/A): {na_p6_kpis}. "
        f"All metrics: {p6_metrics}"
    )
    assert any(u in p6_metrics["Cold JIT Compile Time (1st Call)"] for u in ("ms", "s"))
    assert any(u in p6_metrics["Warm Runtime (Numba @njit)"] for u in ("ms", "s"))
    assert any("bit-exact" in c.value for c in at_p6.caption)


# ---------------------------------------------------------------------------
# 2. Benchmark Methodological Rigor
# ---------------------------------------------------------------------------


def test_bench_polars_vs_pandas_methodology_and_parity(e2e_smoke_env: dict[str, Path]) -> None:
    """Verify isolated subprocesses + psutil RSS (NO tracemalloc), parity < 1e-5, no test dates."""
    src_path = BENCHMARKS_DIR / "bench_polars_vs_pandas.py"
    src = src_path.read_text(encoding="utf-8-sig")
    tree = ast.parse(src, filename=str(src_path))

    # Must NOT import or reference tracemalloc in code (comments/docstrings excluded)
    doc_ids = _docstring_ids(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "tracemalloc"
        elif isinstance(node, ast.ImportFrom):
            assert (node.module or "") != "tracemalloc"
        elif isinstance(node, ast.Name):
            assert node.id != "tracemalloc"
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in doc_ids:
            for dlit in LOCKED_TEST_DATES:
                assert dlit not in node.value, f"Locked test date {dlit} found in bench_polars_vs_pandas.py"

    # Must use subprocess.Popen + psutil.Process(...).memory_info().rss
    assert "subprocess.Popen" in src
    assert "psutil.Process" in src
    assert "memory_info().rss" in src

    # Validate actual smoke benchmark JSON artifact
    report = json.loads(
        (e2e_smoke_env["rep_dir"] / "bench_polars_vs_pandas.json").read_text(encoding="utf-8")
    )
    assert report["n_rows"] == 20000
    assert report["repeats"] == 2
    assert math.isfinite(report["speedup_median"]) and report["speedup_median"] > 0.0
    assert math.isfinite(report["polars_sec_median"]) and report["polars_sec_median"] > 0.0
    assert math.isfinite(report["pandas_sec_median"]) and report["pandas_sec_median"] > 0.0
    assert math.isfinite(report["polars_peak_rss_mb"]) and report["polars_peak_rss_mb"] > 10.0
    assert math.isfinite(report["pandas_peak_rss_mb"]) and report["pandas_peak_rss_mb"] > 10.0
    assert report["parity_max_abs_diff"] < 1e-5

    # Independent adversarial edge-case parity check (including constant stock + outlier spike)
    from benchmarks.bench_polars_vs_pandas import (
        FEATURE_COLS,
        compute_features_pandas,
        compute_features_polars,
    )

    rng = np.random.default_rng(123)
    dates = [dt.date(2021, 1, 4) + dt.timedelta(days=i) for i in range(40)]
    rows: list[dict[str, Any]] = []
    for s_idx in range(12):
        code = f"sh.{600100 + s_idx:06d}"
        if s_idx == 0:
            # Constant price series (tests zero-variance / zero-MAD edge case)
            prices = np.full(len(dates), 10.0)
            turns = np.full(len(dates), 0.01)
        else:
            prices = 10.0 * np.exp(np.cumsum(rng.normal(0.0, 0.02, size=len(dates))))
            if s_idx == 1:
                prices[-5] *= 3.5  # Extreme outlier to trigger MAD winsorization
            turns = np.clip(rng.lognormal(-4.0, 0.6, size=len(dates)), 1e-4, 0.3)
        for d, p, t in zip(dates, prices, turns):
            rows.append({"date": d, "code": code, "adj_close": float(p), "turn": float(t)})

    pl_in = pl.DataFrame(rows)
    pl_out = compute_features_polars(pl_in)
    pd_out = compute_features_pandas(pl_in.to_pandas())

    for col in FEATURE_COLS:
        a = pl_out[col].cast(pl.Float64).fill_null(float("nan")).to_numpy()
        b = pd_out[col].to_numpy(dtype=np.float64)
        assert np.array_equal(np.isfinite(a), np.isfinite(b)), f"Finite mask mismatch on {col}"
        fin = np.isfinite(a)
        if np.any(fin):
            assert float(np.max(np.abs(a[fin] - b[fin]))) < 1e-5


def test_bench_numba_vs_python_methodology_and_bit_exact_parity(
    e2e_smoke_env: dict[str, Path]
) -> None:
    """Verify fresh subprocess cold JIT timing, warm median, bit-exact parity, simulated=True, no test dates."""
    src_path = BENCHMARKS_DIR / "bench_numba_vs_python.py"
    src = src_path.read_text(encoding="utf-8-sig")
    tree = ast.parse(src, filename=str(src_path))
    doc_ids = _docstring_ids(tree)

    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in doc_ids:
            for dlit in LOCKED_TEST_DATES:
                assert dlit not in node.value, f"Locked test date {dlit} found in bench_numba_vs_python.py"
            assert node.value != "test_dates", "bench_numba_vs_python.py must never read crypto test_dates"

    assert "--_cold-worker" in src
    assert "subprocess.run" in src
    assert "np.array_equal" in src

    report = json.loads(
        (e2e_smoke_env["rep_dir"] / "bench_numba_vs_python.json").read_text(encoding="utf-8")
    )
    assert report["n_events"] == 10000
    assert report["n_orders"] == 100
    assert report["repeats"] == 2
    assert report["bit_exact_parity"] is True
    assert report["simulated"] is True
    assert "Binance" in report["disclosure"]
    assert math.isfinite(report["numba_cold_ms"]) and report["numba_cold_ms"] > 0.0
    assert math.isfinite(report["numba_warm_ms_median"]) and report["numba_warm_ms_median"] > 0.0
    assert math.isfinite(report["python_ms_median"]) and report["python_ms_median"] > 0.0
    assert report["numba_cold_ms"] > report["numba_warm_ms_median"], (
        "Expected cold subprocess JIT/load time to exceed warm in-process execution time."
    )
    assert report["speedup"] == pytest.approx(
        report["python_ms_median"] / report["numba_warm_ms_median"], rel=1e-6
    )


# ---------------------------------------------------------------------------
# 3. Pipeline, Single-Read Test Lock & make_metrics.py Provenance
# ---------------------------------------------------------------------------


def test_pipeline_vs_final_eval_strict_lock_and_zero_test_retraining() -> None:
    """AST audit: run_pipeline.py never unlocks test; final_eval.py never fits/trains/mines on test."""
    run_pipe_path = SCRIPTS_DIR / "run_pipeline.py"
    final_eval_path = SCRIPTS_DIR / "final_eval.py"

    # 1. Check run_pipeline.py for allow_test=True or locked test dates
    rp_tree = ast.parse(run_pipe_path.read_text(encoding="utf-8-sig"), filename=str(run_pipe_path))
    rp_doc_ids = _docstring_ids(rp_tree)
    for node in ast.walk(rp_tree):
        if isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg == "allow_test" and isinstance(kw.value, ast.Constant):
                    assert kw.value.value is False, f"run_pipeline.py:{node.lineno} allow_test={kw.value.value}"
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in rp_doc_ids:
            for dlit in LOCKED_TEST_DATES:
                assert dlit not in node.value, f"run_pipeline.py:{node.lineno} contains {dlit}"

    # 2. Check final_eval.py NEVER calls training/fitting/mining/calibration functions
    fe_tree = ast.parse(final_eval_path.read_text(encoding="utf-8-sig"), filename=str(final_eval_path))
    forbidden_train_calls = {
        "fit",
        "fit_panel",
        "mine_factors",
        "train_rl_executor",
        "run_calibration",
        "calibrate_simulator_params",
        "fit_vwap_profile",
        "run_ablation_study",
    }
    found_train_calls: list[str] = []
    allow_test_true_count = 0
    for node in ast.walk(fe_tree):
        if isinstance(node, ast.Call):
            fn_name = ""
            if isinstance(node.func, ast.Name):
                fn_name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                fn_name = node.func.attr
            if fn_name in forbidden_train_calls:
                found_train_calls.append(f"final_eval.py:{node.lineno} calls {fn_name}()")
            for kw in node.keywords:
                if (
                    kw.arg == "allow_test"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value is True
                ):
                    allow_test_true_count += 1

    assert not found_train_calls, f"Training/fitting calls found in final_eval.py: {found_train_calls}"
    assert allow_test_true_count >= 3, "Expected final_eval.py to unlock A-share, pool, and Crypto test splits"


def test_e2e_smoke_metrics_provenance_and_resume_content(e2e_smoke_env: dict[str, Path]) -> None:
    """Verify all 12 required keys have valid provenance & resume renders values strictly from metrics.json."""
    metrics: dict[str, Any] = json.loads(
        e2e_smoke_env["metrics_json"].read_text(encoding="utf-8")
    )
    resume_txt = e2e_smoke_env["resume_md"].read_text(encoding="utf-8")

    for k in REQUIRED_12_KEYS:
        assert k in metrics, f"Missing required key {k}"
        entry = metrics[k]
        assert isinstance(entry["value"], (int, float)) and math.isfinite(float(entry["value"]))
        assert Path(entry["source_file"]).exists() or (PROJECT_ROOT / entry["source_file"]).exists()
        assert entry["git_commit"] and entry["git_commit"] != "unknown"
        assert entry["config_hash"] and entry["config_hash"] != "unknown"
        assert entry["data_range"] and entry["data_range"] != "unknown"
        assert isinstance(entry["n_trials"], int) and entry["n_trials"] >= 1
        assert isinstance(entry["provisional"], bool)
        assert isinstance(entry["simulated"], bool)

    # Honesty disclosures in rendered resume
    assert "PROVISIONAL" in resume_txt
    assert "基于 Binance 真实成交" in resume_txt and "L2 仿真" in resume_txt

    # Confirm rendered numbers match metrics.json
    ann_ex = float(metrics["backtest.oos_ann_excess"]["value"])
    assert f"{ann_ex * 100:.2f}%" in resume_txt
    if ann_ex <= 0.0:
        assert "稳健性与衰减分析" in resume_txt


def test_make_metrics_cli_check_fails_loudly_on_tampered_inputs(
    e2e_smoke_env: dict[str, Path], tmp_path: Path
) -> None:
    """make_metrics.py --check MUST exit non-zero on missing key, missing source_file, NaN, or simulated=False."""
    import shutil

    from scripts.make_metrics import check_metrics

    def _clone_reports(name: str) -> Path:
        dst = tmp_path / name
        shutil.copytree(e2e_smoke_env["rep_dir"], dst)
        return dst

    # Case 1: Missing required key in backtest_summary.json -> CLI exits non-zero
    d1 = _clone_reports("case_missing_key")
    bt1 = json.loads((d1 / "backtest_summary.json").read_text(encoding="utf-8"))
    del bt1["oos_ir"]
    (d1 / "backtest_summary.json").write_text(json.dumps(bt1), encoding="utf-8")
    p1 = _run_cmd(
        [
            sys.executable,
            str(SCRIPTS_DIR / "make_metrics.py"),
            "--reports-dir",
            str(d1),
            "--output",
            str(d1 / "metrics.json"),
            "--check",
        ]
    )
    assert p1.returncode != 0, "make_metrics.py --check must fail when a required key is missing"

    # Case 2: Missing source_file (bench_polars_vs_pandas.json deleted) -> CLI exits non-zero
    d2 = _clone_reports("case_missing_source")
    (d2 / "bench_polars_vs_pandas.json").unlink()
    p2 = _run_cmd(
        [
            sys.executable,
            str(SCRIPTS_DIR / "make_metrics.py"),
            "--reports-dir",
            str(d2),
            "--output",
            str(d2 / "metrics.json"),
            "--check",
        ]
    )
    assert p2.returncode != 0, "make_metrics.py --check must fail when a source report is missing"

    # Case 3: NaN metric value -> CLI exits non-zero AND check_metrics catches NaN
    d3 = _clone_reports("case_nan_val")
    bt3 = json.loads((d3 / "backtest_summary.json").read_text(encoding="utf-8"))
    bt3["oos_ann_excess"] = float("nan")
    (d3 / "backtest_summary.json").write_text(json.dumps(bt3, allow_nan=True), encoding="utf-8")
    p3 = _run_cmd(
        [
            sys.executable,
            str(SCRIPTS_DIR / "make_metrics.py"),
            "--reports-dir",
            str(d3),
            "--output",
            str(d3 / "metrics.json"),
            "--check",
        ]
    )
    assert p3.returncode != 0, "make_metrics.py --check must fail on NaN metric value"

    base_metrics = json.loads(e2e_smoke_env["metrics_json"].read_text(encoding="utf-8"))
    nan_metrics = json.loads(json.dumps(base_metrics))
    nan_metrics["backtest.oos_ann_excess"]["value"] = float("nan")
    assert any("non-finite" in e for e in check_metrics(nan_metrics, reports_dir=e2e_smoke_env["rep_dir"]))

    # Case 4: simulated=False on execution_summary.json -> CLI MUST fail loudly, not silently force True!
    d4 = _clone_reports("case_simulated_false")
    ex4 = json.loads((d4 / "execution_summary.json").read_text(encoding="utf-8"))
    ex4["simulated"] = False
    (d4 / "execution_summary.json").write_text(json.dumps(ex4), encoding="utf-8")
    p4 = _run_cmd(
        [
            sys.executable,
            str(SCRIPTS_DIR / "make_metrics.py"),
            "--reports-dir",
            str(d4),
            "--output",
            str(d4 / "metrics.json"),
            "--check",
        ]
    )
    assert p4.returncode != 0, (
        "make_metrics.py --check silently overwrote execution_summary.json simulated=False to True "
        "instead of failing loudly!"
    )

    # Case 5: simulated=False on bench_numba_vs_python.json -> CLI MUST fail loudly
    d5 = _clone_reports("case_numba_simulated_false")
    nb5 = json.loads((d5 / "bench_numba_vs_python.json").read_text(encoding="utf-8"))
    nb5["simulated"] = False
    (d5 / "bench_numba_vs_python.json").write_text(json.dumps(nb5), encoding="utf-8")
    p5 = _run_cmd(
        [
            sys.executable,
            str(SCRIPTS_DIR / "make_metrics.py"),
            "--reports-dir",
            str(d5),
            "--output",
            str(d5 / "metrics.json"),
            "--check",
        ]
    )
    assert p5.returncode != 0, (
        "make_metrics.py --check silently overwrote bench_numba_vs_python.json simulated=False to True!"
    )

    # Case 6: missing 'simulated' key on execution_summary.json -> defaults to False and MUST fail loudly
    d6 = _clone_reports("case_simulated_missing")
    ex6 = json.loads((d6 / "execution_summary.json").read_text(encoding="utf-8"))
    ex6.pop("simulated", None)
    (d6 / "execution_summary.json").write_text(json.dumps(ex6), encoding="utf-8")
    p6 = _run_cmd(
        [
            sys.executable,
            str(SCRIPTS_DIR / "make_metrics.py"),
            "--reports-dir",
            str(d6),
            "--output",
            str(d6 / "metrics.json"),
            "--check",
        ]
    )
    assert p6.returncode != 0, (
        "make_metrics.py --check must fail when execution_summary.json omits 'simulated'!"
    )


def test_make_metrics_render_resume_switches_framing_honestly(
    e2e_smoke_env: dict[str, Path], tmp_path: Path
) -> None:
    """Verify --render-resume switches cleanly between positive alpha and honest decay framing."""
    import shutil

    # Negative OOS excess -> must use honest "稳健性与衰减分析" framing
    d_neg = tmp_path / "neg"
    shutil.copytree(e2e_smoke_env["rep_dir"], d_neg)
    bt_neg = json.loads((d_neg / "backtest_summary.json").read_text(encoding="utf-8"))
    bt_neg["oos_ann_excess"] = -0.0315
    bt_neg["oos_ir"] = -0.42
    (d_neg / "backtest_summary.json").write_text(json.dumps(bt_neg), encoding="utf-8")
    res_neg = tmp_path / "resume_neg.md"
    p_neg = _run_cmd(
        [
            sys.executable,
            str(SCRIPTS_DIR / "make_metrics.py"),
            "--reports-dir",
            str(d_neg),
            "--output",
            str(d_neg / "metrics.json"),
            "--check",
            "--render-resume",
            str(res_neg),
        ]
    )
    assert p_neg.returncode == 0, p_neg.stderr
    txt_neg = res_neg.read_text(encoding="utf-8")
    assert "稳健性与衰减分析" in txt_neg
    assert "-3.15%" in txt_neg
    assert "基于 Binance 真实成交" in txt_neg

    # Positive OOS excess + IR -> uses positive reporting without decay heading
    d_pos = tmp_path / "pos"
    shutil.copytree(e2e_smoke_env["rep_dir"], d_pos)
    bt_pos = json.loads((d_pos / "backtest_summary.json").read_text(encoding="utf-8"))
    bt_pos["oos_ann_excess"] = 0.0675
    bt_pos["oos_ir"] = 1.25
    (d_pos / "backtest_summary.json").write_text(json.dumps(bt_pos), encoding="utf-8")
    res_pos = tmp_path / "resume_pos.md"
    p_pos = _run_cmd(
        [
            sys.executable,
            str(SCRIPTS_DIR / "make_metrics.py"),
            "--reports-dir",
            str(d_pos),
            "--output",
            str(d_pos / "metrics.json"),
            "--check",
            "--render-resume",
            str(res_pos),
        ]
    )
    assert p_pos.returncode == 0, p_pos.stderr
    txt_pos = res_pos.read_text(encoding="utf-8")
    assert "样本外实测表现" in txt_pos
    assert "6.75%" in txt_pos
    assert "稳健性与衰减分析" not in txt_pos


# ---------------------------------------------------------------------------
# 4. Docs & CI Integrity
# ---------------------------------------------------------------------------


def test_readme_and_design_doc_integrity() -> None:
    """Verify README.md has zero hardcoded backtest/benchmark metric numbers & honest disclosures."""
    readme_path = PROJECT_ROOT / "README.md"
    design_path = PROJECT_ROOT / "docs" / "design.md"
    assert readme_path.is_file()
    assert design_path.is_file()

    readme = readme_path.read_text(encoding="utf-8")
    design = design_path.read_text(encoding="utf-8")

    # All 12 canonical metric keys must be documented in README provenance table
    for k in REQUIRED_12_KEYS:
        assert k in readme, f"README.md missing metric key documentation: {k}"

    # Honest disclosures
    assert "simulated" in readme.lower() and "binance" in readme.lower()
    assert "provisional" in readme.lower()
    assert "CNE" in readme

    # Must NOT contain hardcoded backtest/benchmark result claims (e.g., "6.5x", "42x", "RankIC 0.04")
    forbidden_claim_patterns = [
        r"(?i)speedup[:\s]+\d+(?:\.\d+)?x",
        r"(?i)rankic[:\s]+0\.\d+",
        r"(?i)ann\.?\s*excess[:\s]+[-+]?\d+(?:\.\d+)?%",
        r"(?i)sharpe[:\s]+\d+\.\d+",
        r"(?i)is\s+reduction[:\s]+\d+(?:\.\d+)?\s*bps",
    ]
    for pat in forbidden_claim_patterns:
        assert re.search(pat, readme) is None, f"Suspicious hardcoded metric claim in README.md matching {pat}"

    assert len(design) > 2000
    assert "allow_test" in design
    assert "MetricProvenance" in design


def test_ci_workflow_yaml_valid_and_runs_acceptance_suite() -> None:
    """Verify .github/workflows/ci.yml is valid YAML, references real test paths, and doesn't skip W4 acceptance."""
    ci_path = PROJECT_ROOT / ".github" / "workflows" / "ci.yml"
    assert ci_path.is_file()
    cfg = yaml.safe_load(ci_path.read_text(encoding="utf-8"))
    assert isinstance(cfg, dict)
    assert "jobs" in cfg and isinstance(cfg["jobs"], dict)

    all_runs: list[str] = []
    for job in cfg["jobs"].values():
        for step in job.get("steps", []):
            if isinstance(step, dict) and "run" in step:
                all_runs.append(str(step["run"]))

    combined = "\n".join(all_runs)
    # Referenced explicit test paths must exist
    for match in re.findall(r"tests/[A-Za-z0-9_./-]+\.py", combined):
        assert (PROJECT_ROOT / match).is_file(), f"CI references non-existent test file: {match}"

    # CI must NOT ignore tests/acceptance/test_w4_delivery.py and must compile dashboard
    assert "--ignore=tests/acceptance/test_w4_delivery.py" not in combined, (
        ".github/workflows/ci.yml permanently ignores tests/acceptance/test_w4_delivery.py!"
    )
    assert re.search(r"compileall[^\n]*\bdashboard\b", combined) is not None, (
        ".github/workflows/ci.yml compileall step does not include dashboard!"
    )

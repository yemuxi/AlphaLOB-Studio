"""Tests for the read-only AlphaLOB-Studio Streamlit dashboard."""

from __future__ import annotations

import ast
import datetime as dt
import json
import py_compile
from pathlib import Path

import polars as pl
import pytest
from streamlit.testing.v1 import AppTest

from dashboard import data_loader as dl

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DASHBOARD_DIR = PROJECT_ROOT / "dashboard"

DASHBOARD_FILES: tuple[Path, ...] = (
    DASHBOARD_DIR / "data_loader.py",
    DASHBOARD_DIR / "app.py",
    DASHBOARD_DIR / "pages" / "1_Overview.py",
    DASHBOARD_DIR / "pages" / "2_Factor_Pool.py",
    DASHBOARD_DIR / "pages" / "3_Model_Ablation.py",
    DASHBOARD_DIR / "pages" / "4_Portfolio_Attribution.py",
    DASHBOARD_DIR / "pages" / "5_Optimal_Execution.py",
    DASHBOARD_DIR / "pages" / "6_Benchmarks.py",
)

FORBIDDEN_ALPHALOB_PREFIXES: tuple[str, ...] = (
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


def _populate_mock_reports(reports_dir: Path) -> None:
    """Create a complete, schema-faithful synthetic mock reports directory for testing."""
    reports_dir.mkdir(parents=True, exist_ok=True)

    # 1. metrics.json
    metrics_payload = {
        "generated_at": "2025-01-01T00:00:00Z",
        "git_commit": "abc1234",
        "config_hash": "deadbeef1234",
        "provisional": True,
        "metrics": {
            "ashare": {
                "oos_ann_excess": {
                    "value": 0.0825,
                    "source_file": "reports/equity_curve.parquet",
                    "git_commit": "abc1234",
                    "config_hash": "deadbeef1234",
                    "data_range": "2024-01-01..2025-12-31",
                    "n_trials": 1280,
                    "provisional": True,
                    "simulated": False,
                    "notes": "mock metric",
                },
                "oos_ir": {
                    "value": 1.45,
                    "source_file": "reports/equity_curve.parquet",
                    "git_commit": "abc1234",
                    "config_hash": "deadbeef1234",
                    "data_range": "2024-01-01..2025-12-31",
                    "n_trials": 1,
                    "provisional": True,
                    "simulated": False,
                    "notes": "",
                },
                "oos_max_dd": {
                    "value": 0.095,
                    "source_file": "reports/equity_curve.parquet",
                    "git_commit": "abc1234",
                    "config_hash": "deadbeef1234",
                    "data_range": "2024-01-01..2025-12-31",
                    "n_trials": 1,
                    "provisional": True,
                    "simulated": False,
                    "notes": "",
                },
            },
            "models": {
                "ensemble_oos_rankic": {
                    "value": 0.0412,
                    "source_file": "reports/ablation.csv",
                    "git_commit": "abc1234",
                    "config_hash": "deadbeef1234",
                    "data_range": "2024-01-01..2025-12-31",
                    "n_trials": 1,
                    "provisional": True,
                    "simulated": False,
                    "notes": "",
                }
            },
            "execution": {
                "rl_vs_twap_is_reduction_bps": {
                    "value": 1.85,
                    "source_file": "reports/execution_is.parquet",
                    "git_commit": "abc1234",
                    "config_hash": "deadbeef1234",
                    "data_range": "2024-12-08..2024-12-10",
                    "n_trials": 1,
                    "provisional": True,
                    "simulated": True,
                    "notes": "simulated L2",
                }
            },
            "benchmarks": {
                "polars_speedup": {
                    "value": 6.4,
                    "source_file": "reports/bench_polars_vs_pandas.json",
                    "git_commit": "abc1234",
                    "config_hash": "deadbeef1234",
                    "data_range": "synthetic_panel",
                    "n_trials": 5,
                    "provisional": False,
                    "simulated": False,
                    "notes": "",
                },
                "numba_warm_speedup": {
                    "value": 42.0,
                    "source_file": "reports/bench_numba_vs_python.json",
                    "git_commit": "abc1234",
                    "config_hash": "deadbeef1234",
                    "data_range": "2024-12-08",
                    "n_trials": 3,
                    "provisional": False,
                    "simulated": True,
                    "notes": "",
                },
                "numba_throughput_wan_ticks_per_sec": {
                    "value": 38.5,
                    "source_file": "reports/bench_numba_vs_python.json",
                    "git_commit": "abc1234",
                    "config_hash": "deadbeef1234",
                    "data_range": "2024-12-08",
                    "n_trials": 3,
                    "provisional": False,
                    "simulated": True,
                    "notes": "",
                },
            },
        },
    }
    (reports_dir / "metrics.json").write_text(json.dumps(metrics_payload), encoding="utf-8")

    # 2. equity_curve.parquet
    dates = [dt.date(2024, 1, 2) + dt.timedelta(days=i) for i in range(10)]
    pl.DataFrame(
        {
            "date": dates,
            "nav": [1e8 * (1.0 + 0.004 * i) for i in range(10)],
            "norm_nav": [1.0 + 0.004 * i for i in range(10)],
            "bench_nav": [1.0 + 0.002 * i for i in range(10)],
            "excess_nav": [1.0 + 0.002 * i for i in range(10)],
            "port_ret": [0.004] * 10,
            "bench_ret": [0.002] * 10,
            "excess_ret": [0.002] * 10,
            "turnover": [0.12 + 0.01 * (i % 3) for i in range(10)],
            "cost_drag": [0.0003] * 10,
        }
    ).write_parquet(reports_dir / "equity_curve.parquet")

    # 3. data_quality.json
    dq = {
        "daily": {
            "n_rows": 50000,
            "n_stocks": 300,
            "suspended_count": 250,
            "suspended_rate": 0.005,
            "limit_up_count": 400,
            "limit_up_rate": 0.008,
            "limit_down_count": 300,
            "limit_down_rate": 0.006,
            "one_word_up_count": 50,
            "one_word_up_rate": 0.001,
            "one_word_down_count": 40,
            "one_word_down_rate": 0.0008,
            "st_count": 100,
            "st_rate": 0.002,
            "anomaly_count": 15,
            "anomaly_rate": 0.0003,
            "missing_rates": {"vwap": 0.0, "pb_mrq": 0.002},
        },
        "min5": {"n_rows": 120000, "n_stocks": 200, "anomaly_rate": 0.0002},
        "cross_check": {"pass_ratio": 0.995, "n_stocks": 30, "median_rel_diff": 0.0002},
    }
    (reports_dir / "data_quality.json").write_text(json.dumps(dq), encoding="utf-8")

    # 4. factor_pool.parquet, ic_decay.parquet, quantile_nav.parquet
    pl.DataFrame(
        {
            "expr_str": ["cs_rank(ts_mean(ret1d, 5))", "ts_corr(close, volume, 10)"],
            "expr_rpn": ["ret1d 5 ts_mean cs_rank", "close volume 10 ts_corr"],
            "train_rankic": [0.038, 0.031],
            "train_icir": [0.42, 0.35],
            "val_rankic": [0.032, 0.028],
            "val_icir": [0.36, 0.30],
            "test_rankic": [0.029, 0.024],
            "max_pool_corr": [0.18, 0.18],
            "raw_p_val": [0.0001, 0.0005],
            "holm_p_val": [0.012, 0.045],
            "n_trials": [1280, 1280],
            "weight": [0.55, 0.45],
        }
    ).write_parquet(reports_dir / "factor_pool.parquet")

    pl.DataFrame(
        {
            "horizon": [1, 5, 10, 20],
            "mean_rankic": [0.025, 0.041, 0.035, 0.022],
            "std_rankic": [0.08, 0.09, 0.09, 0.10],
            "icir": [0.31, 0.45, 0.39, 0.22],
            "t_stat": [4.1, 6.2, 5.1, 2.8],
            "positive_ratio": [0.58, 0.65, 0.62, 0.55],
            "mean_pearson_ic": [0.021, 0.036, 0.030, 0.019],
            "n_days": [240, 240, 235, 225],
        }
    ).write_parquet(reports_dir / "ic_decay.parquet")

    pl.DataFrame(
        {
            "date": dates,
            "q1_nav": [1.0 - 0.001 * i for i in range(10)],
            "q2_nav": [1.0 + 0.000 * i for i in range(10)],
            "q3_nav": [1.0 + 0.001 * i for i in range(10)],
            "q4_nav": [1.0 + 0.002 * i for i in range(10)],
            "q5_nav": [1.0 + 0.004 * i for i in range(10)],
            "long_short_nav": [1.0 + 0.005 * i for i in range(10)],
        }
    ).write_parquet(reports_dir / "quantile_nav.parquet")

    # 5. ablation.csv
    pl.DataFrame(
        {
            "model": ["base_ridge", "base_rl_lgbm", "base_rl_gru", "ensemble_all"],
            "split": ["test", "test", "test", "test"],
            "mean_rankic": [0.024, 0.033, 0.036, 0.041],
            "icir": [0.28, 0.38, 0.41, 0.49],
            "top_quintile_ann_ret": [0.06, 0.09, 0.10, 0.12],
            "long_short_ann_ret": [0.08, 0.12, 0.13, 0.16],
            "sharpe": [0.75, 1.05, 1.12, 1.38],
            "max_dd": [0.14, 0.11, 0.10, 0.09],
            "turnover": [0.18, 0.16, 0.17, 0.15],
        }
    ).write_csv(reports_dir / "ablation.csv")

    # 6. barra_attribution.parquet, barra_summary.json, cost_sensitivity.parquet
    pl.DataFrame(
        {
            "date": dates,
            "total_active_ret": [0.0020] * 10,
            "size_contrib": [0.0002] * 10,
            "momentum_contrib": [0.0001] * 10,
            "volatility_contrib": [-0.0001] * 10,
            "liquidity_contrib": [0.0001] * 10,
            "value_bp_contrib": [0.0001] * 10,
            "style_total_contrib": [0.0004] * 10,
            "industry_contrib": [0.0002] * 10,
            "specific_alpha": [0.0014] * 10,
            "identity_error": [0.0] * 10,
            "size_exp": [0.05] * 10,
            "momentum_exp": [0.08] * 10,
            "volatility_exp": [-0.03] * 10,
            "liquidity_exp": [0.02] * 10,
            "value_bp_exp": [0.04] * 10,
        }
    ).write_parquet(reports_dir / "barra_attribution.parquet")

    barra_sum = {
        "disclosure": dl.BARRA_DISCLOSURE_TEXT,
        "style_factors": ["size", "momentum", "volatility", "liquidity", "value_bp"],
        "n_days": 10,
        "cum_total_active_ret": 0.020,
        "cum_style_total_contrib": 0.004,
        "cum_industry_contrib": 0.002,
        "cum_specific_alpha": 0.014,
        "max_daily_identity_error": 1e-16,
    }
    (reports_dir / "barra_summary.json").write_text(json.dumps(barra_sum), encoding="utf-8")

    pl.DataFrame(
        {
            "cost_bps_two_side": [10.0, 30.0, 50.0],
            "ann_return": [0.14, 0.12, 0.10],
            "oos_ann_excess": [0.10, 0.08, 0.06],
            "oos_ir": [1.7, 1.45, 1.15],
            "sharpe": [1.4, 1.2, 0.95],
            "oos_max_dd": [0.085, 0.095, 0.11],
            "avg_daily_turnover": [0.15, 0.15, 0.15],
            "total_cost_drag": [0.015, 0.045, 0.075],
            "total_cost_cny": [1.5e6, 4.5e6, 7.5e6],
        }
    ).write_parquet(reports_dir / "cost_sensitivity.parquet")

    # 7. execution_is.parquet, execution_summary.json, sim_calibration.json
    exec_rows = []
    for ep in range(4):
        for lat in (1.0, 5.0, 20.0, 50.0):
            for qm in ("risk_averse", "proportional", "prob_power"):
                for algo, base_is in (
                    ("twap", 4.5),
                    ("vwap", 4.0),
                    ("almgren_chriss", 3.6),
                    ("rl_ppo", 2.7),
                ):
                    exec_rows.append(
                        {
                            "episode_id": f"ep_{ep}",
                            "date": "2024-12-08",
                            "split": "test",
                            "algo": algo,
                            "side": 1,
                            "participation_rate": 0.10,
                            "target_qty": 10.0,
                            "filled_qty": 9.9,
                            "fill_ratio": 0.99,
                            "arrival_price": 98000.0,
                            "exec_vwap": 98000.0 * (1.0 + base_is / 10000.0),
                            "is_bps": base_is + 0.03 * lat + 0.1 * ep,
                            "latency_ms": lat,
                            "queue_model": qm,
                        }
                    )
    pl.DataFrame(exec_rows).write_parquet(reports_dir / "execution_is.parquet")

    exec_summary = {
        "simulated": True,
        "disclosure": dl.SIMULATED_L2_DISCLOSURE_TEXT,
        "paired_vs_baselines": {
            "rl_ppo_vs_twap": {
                "mean_reduction_bps": 1.85,
                "ci95_low": 1.12,
                "ci95_high": 2.55,
                "n_episodes": 24,
            }
        },
    }
    (reports_dir / "execution_summary.json").write_text(json.dumps(exec_summary), encoding="utf-8")

    sim_cal = {
        "simulated": True,
        "disclosure": "simulated, calibrated on Binance trades and bookDepth",
        "depth_profile_mape": 0.085,
        "impact_r2": 0.42,
        "trade_rate_per_sec": 18.4,
        "n_trades_used": 250000,
        "calibrated_lambda0": 6.2,
        "calibrated_alpha": 0.44,
        "calibrated_theta": 0.37,
        "base_spread_ticks": 1,
        "depth_bands_pct": [1.0, 2.0, 3.0, 4.0, 5.0],
        "depth_bands_empirical": [100.0, 180.0, 240.0, 290.0, 330.0],
        "depth_bands_modeled": [104.0, 178.0, 238.0, 286.0, 325.0],
        "git_commit": "abc1234",
        "config_hash": "deadbeef1234",
        "data_range": "2024-12-01..2024-12-07",
    }
    (reports_dir / "sim_calibration.json").write_text(json.dumps(sim_cal), encoding="utf-8")

    # 8. bench_polars_vs_pandas.json, bench_numba_vs_python.json
    bench_pp = {
        "polars_median_sec": 0.42,
        "pandas_median_sec": 2.68,
        "speedup": 6.38,
        "polars_peak_rss_mb": 210.0,
        "pandas_peak_rss_mb": 540.0,
        "rss_reduction_pct": 61.1,
        "git_commit": "abc1234",
        "config_hash": "deadbeef1234",
    }
    (reports_dir / "bench_polars_vs_pandas.json").write_text(json.dumps(bench_pp), encoding="utf-8")

    bench_nb = {
        "simulated": True,
        "n_events": 200000,
        "cold_jit_compile_sec": 1.85,
        "numba_warm_median_sec": 0.52,
        "python_median_sec": 21.84,
        "warm_speedup": 42.0,
        "throughput_wan_ticks_per_sec": 38.46,
        "git_commit": "abc1234",
        "config_hash": "deadbeef1234",
    }
    (reports_dir / "bench_numba_vs_python.json").write_text(json.dumps(bench_nb), encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. AST Import-Guard & Syntax Tests
# ---------------------------------------------------------------------------


def test_dashboard_strict_readonly_ast_import_guard() -> None:
    """Prove ZERO files under dashboard/ import compute/training/engine/data modules."""
    py_files = sorted(DASHBOARD_DIR.rglob("*.py"))
    assert len(py_files) >= len(DASHBOARD_FILES)

    violations: list[str] = []
    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    mod = alias.name
                    if any(mod == p or mod.startswith(f"{p}.") for p in FORBIDDEN_ALPHALOB_PREFIXES):
                        violations.append(f"{path.relative_to(PROJECT_ROOT)}: import {mod}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if any(mod == p or mod.startswith(f"{p}.") for p in FORBIDDEN_ALPHALOB_PREFIXES):
                    violations.append(f"{path.relative_to(PROJECT_ROOT)}: from {mod} import ...")
                if mod == "alphalob":
                    for alias in node.names:
                        full = f"alphalob.{alias.name}"
                        if any(full == p for p in FORBIDDEN_ALPHALOB_PREFIXES):
                            violations.append(
                                f"{path.relative_to(PROJECT_ROOT)}: from alphalob import {alias.name}"
                            )

    assert not violations, f"Forbidden compute imports found in dashboard/: {violations}"


@pytest.mark.parametrize("path", DASHBOARD_FILES, ids=lambda p: str(p.relative_to(PROJECT_ROOT)))
def test_dashboard_files_syntax_and_compile(path: Path) -> None:
    """Every dashboard module and page must exist, parse cleanly, and py_compile."""
    assert path.is_file(), f"Expected dashboard file missing: {path}"
    source = path.read_text(encoding="utf-8")
    ast.parse(source, filename=str(path))
    py_compile.compile(str(path), doraise=True)


# ---------------------------------------------------------------------------
# 2. Data Loader Unit Tests (Empty Dir & Mock Reports Dir)
# ---------------------------------------------------------------------------


def test_data_loader_empty_directory_graceful(tmp_path: Path) -> None:
    """Missing reports return None cleanly with zero exceptions."""
    assert dl.load_json_report("metrics.json", reports_dir=tmp_path) is None
    assert dl.load_parquet_report("equity_curve.parquet", reports_dir=tmp_path) is None
    assert dl.load_csv_report("ablation.csv", reports_dir=tmp_path) is None
    assert dl.get_metric_entry(None, "ashare.oos_ann_excess") is None
    assert dl.get_metric_value(None, "ashare.oos_ann_excess", default="fallback") == "fallback"

    prov = dl.extract_provenance_summary(None)
    assert prov["is_provisional"] is False
    assert prov["is_simulated"] is False
    assert prov["git_commits"] == []
    assert prov["config_hashes"] == []
    assert prov["data_ranges"] == []
    assert prov["n_entries"] == 0

    avail = dl.list_available_reports(reports_dir=tmp_path)
    assert all(ok is False for ok in avail.values())


def test_data_loader_mock_reports_and_provenance(tmp_path: Path) -> None:
    """Data loader extracts nested/dotted keys, provisional/simulated flags, and provenance."""
    _populate_mock_reports(tmp_path)

    metrics = dl.load_json_report("metrics.json", reports_dir=tmp_path)
    assert isinstance(metrics, dict)

    # Nested lookup inside metrics["metrics"]
    ex_entry = dl.get_metric_entry(metrics, "ashare.oos_ann_excess")
    assert ex_entry is not None
    assert ex_entry["value"] == pytest.approx(0.0825)
    assert ex_entry["provisional"] is True

    # Flat dotted key lookup
    flat_metrics = {"ashare.oos_ir": {"value": 1.23, "provisional": False, "simulated": True}}
    flat_entry = dl.get_metric_entry(flat_metrics, "ashare.oos_ir")
    assert flat_entry is not None
    assert flat_entry["value"] == pytest.approx(1.23)

    # Provenance & badge detection
    prov = dl.extract_provenance_summary(metrics)
    assert prov["is_provisional"] is True
    assert prov["is_simulated"] is True
    assert "abc1234" in prov["git_commits"]
    assert "deadbeef1234" in prov["config_hashes"]
    assert "2024-01-01..2025-12-31" in prov["data_ranges"]
    assert prov["max_n_trials"] == 1280
    assert prov["n_entries"] >= 7

    # Parquet and CSV loaders
    eq_df = dl.load_parquet_report("equity_curve.parquet", reports_dir=tmp_path)
    assert eq_df is not None and eq_df.height == 10
    ab_df = dl.load_csv_report("ablation.csv", reports_dir=tmp_path)
    assert ab_df is not None and ab_df.height == 4

    avail = dl.list_available_reports(reports_dir=tmp_path)
    assert all(ok is True for ok in avail.values())


# ---------------------------------------------------------------------------
# 3. Streamlit AppTest Headless Render Tests
# ---------------------------------------------------------------------------


def test_app_headless_render_empty_reports(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """app.py and all 6 pages render cleanly with empty reports/ and emit st.info fallbacks."""
    monkeypatch.setenv("ALPHALOB_REPORTS_DIR", str(tmp_path))
    for page_path in DASHBOARD_FILES[1:]:
        at = AppTest.from_file(str(page_path), default_timeout=20)
        at.run()
        assert len(at.exception) == 0, f"{page_path.name} raised on empty reports: {at.exception}"
        assert len(at.info) >= 1, f"{page_path.name} missing st.info fallback on empty reports"
        if page_path.name == "app.py":
            assert any("metrics.json" in elem.value for elem in at.info)
        if page_path.name == "4_Portfolio_Attribution.py":
            assert any("CNE-like style factors" in elem.value for elem in at.info)
        if page_path.name == "5_Optimal_Execution.py":
            assert any("SIMULATED L2" in elem.value for elem in at.warning)


def test_app_and_all_pages_headless_render_with_mock_reports(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """app.py and all 6 pages render headlessly with mock reports and required disclosures."""
    _populate_mock_reports(tmp_path)
    monkeypatch.setenv("ALPHALOB_REPORTS_DIR", str(tmp_path))

    page_paths = [
        DASHBOARD_DIR / "app.py",
        DASHBOARD_DIR / "pages" / "1_Overview.py",
        DASHBOARD_DIR / "pages" / "2_Factor_Pool.py",
        DASHBOARD_DIR / "pages" / "3_Model_Ablation.py",
        DASHBOARD_DIR / "pages" / "4_Portfolio_Attribution.py",
        DASHBOARD_DIR / "pages" / "5_Optimal_Execution.py",
        DASHBOARD_DIR / "pages" / "6_Benchmarks.py",
    ]

    for page_path in page_paths:
        at = AppTest.from_file(str(page_path), default_timeout=25)
        at.run()
        assert len(at.exception) == 0, f"{page_path.name} raised: {at.exception}"

        # Every page must display the PROVISIONAL (MVP) warning because mock metrics have provisional=True
        warnings_text = " ".join(w.value for w in at.warning)
        infos_text = " ".join(i.value for i in at.info)
        assert "PROVISIONAL (MVP)" in warnings_text, f"{page_path.name} missing PROVISIONAL badge"

        if page_path.name == "4_Portfolio_Attribution.py":
            assert "CNE-like style factors" in infos_text
        if page_path.name in ("5_Optimal_Execution.py", "6_Benchmarks.py"):
            assert "SIMULATED L2" in warnings_text
        if page_path.name == "6_Benchmarks.py":
            metric_labels = [m.label for m in at.metric]
            assert any("Cold JIT Compile" in lbl for lbl in metric_labels)
            assert any("Warm Runtime" in lbl for lbl in metric_labels)


def test_dashboard_canonical_real_schemas_regression(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression test for D1/D2/D3/D6 using exact canonical make_metrics/bench/exec/dq schemas."""
    _populate_mock_reports(tmp_path)

    # Overwrite with exact canonical make_metrics.py flat dotted schema
    def _entry(val: float, src: str, simulated: bool = False) -> dict:
        return {
            "value": val,
            "source_file": src,
            "git_commit": "abc1234",
            "config_hash": "deadbeef1234",
            "data_range": "2024-01-01..2025-12-31",
            "n_trials": 5,
            "provisional": True,
            "simulated": simulated,
            "notes": "canonical schema test",
        }

    canonical_metrics = {
        "bench.polars_vs_pandas.speedup_median": _entry(5.8, "reports/bench_polars_vs_pandas.json"),
        "bench.polars_vs_pandas.peak_rss_reduction_pct": _entry(
            48.5, "reports/bench_polars_vs_pandas.json"
        ),
        "factor_pool.oos_mean_rankic": _entry(0.0365, "reports/factor_pool_summary.json"),
        "factor_pool.oos_icir": _entry(0.42, "reports/factor_pool_summary.json"),
        "backtest.cost_bps_two_side": _entry(30.0, "reports/backtest_summary.json"),
        "backtest.oos_ann_excess": _entry(0.064, "reports/backtest_summary.json"),
        "backtest.oos_ir": _entry(1.18, "reports/backtest_summary.json"),
        "backtest.oos_max_dd": _entry(0.088, "reports/backtest_summary.json"),
        "bench.numba_vs_python.speedup": _entry(
            18.4, "reports/bench_numba_vs_python.json", simulated=True
        ),
        "bench.numba_vs_python.ticks_per_sec_wan": _entry(
            24.7, "reports/bench_numba_vs_python.json", simulated=True
        ),
        "execution.is_reduction_bps_vs_twap": _entry(
            1.42, "reports/execution_summary.json", simulated=True
        ),
        "execution.is_reduction_bps_vs_vwap": _entry(
            0.95, "reports/execution_summary.json", simulated=True
        ),
    }
    (tmp_path / "metrics.json").write_text(json.dumps(canonical_metrics), encoding="utf-8")

    # Canonical bench_polars_vs_pandas.json keys (D1)
    canonical_pp = {
        "speedup_median": 5.8,
        "polars_sec_median": 0.145,
        "pandas_sec_median": 0.841,
        "polars_peak_rss_mb": 195.0,
        "pandas_peak_rss_mb": 378.6,
        "peak_rss_reduction_pct": 48.5,
        "n_rows": 20000,
        "repeats": 2,
        "parity_max_abs_diff": 8.44e-15,
        "git_commit": "abc1234",
        "config_hash": "deadbeef1234",
        "data_range": "2015-01-01..2023-12-31",
    }
    (tmp_path / "bench_polars_vs_pandas.json").write_text(
        json.dumps(canonical_pp), encoding="utf-8"
    )

    # Canonical bench_numba_vs_python.json ms-based keys (D1)
    canonical_nb = {
        "speedup": 18.4,
        "ticks_per_sec_wan": 24.7,
        "numba_cold_ms": 442.12,
        "numba_warm_ms_median": 0.419,
        "python_ms_median": 7.71,
        "n_events": 10000,
        "n_orders": 100,
        "n_fills": 64,
        "repeats": 2,
        "bit_exact_parity": True,
        "simulated": True,
        "disclosure": dl.SIMULATED_L2_DISCLOSURE_TEXT,
        "git_commit": "abc1234",
        "config_hash": "deadbeef1234",
        "data_range": "2024-12-01..2024-12-07",
    }
    (tmp_path / "bench_numba_vs_python.json").write_text(
        json.dumps(canonical_nb), encoding="utf-8"
    )

    # Canonical execution_summary.json with paired_vs_twap & paired_vs_vwap (D3)
    canonical_exec_sum = {
        "simulated": True,
        "disclosure": dl.SIMULATED_L2_DISCLOSURE_TEXT,
        "paired_vs_twap": {
            "vwap": {
                "candidate_algo": "vwap",
                "baseline_algo": "twap",
                "mean_reduction_bps": 0.47,
                "ci95_low": 0.12,
                "ci95_high": 0.82,
                "n_episodes": 12,
            },
            "rl_ppo": {
                "candidate_algo": "rl_ppo",
                "baseline_algo": "twap",
                "mean_reduction_bps": 1.42,
                "ci95_low": 0.88,
                "ci95_high": 1.96,
                "n_episodes": 12,
            },
        },
        "paired_vs_vwap": {
            "rl_ppo": {
                "candidate_algo": "rl_ppo",
                "baseline_algo": "vwap",
                "mean_reduction_bps": 0.95,
                "ci95_low": 0.41,
                "ci95_high": 1.49,
                "n_episodes": 12,
            }
        },
    }
    (tmp_path / "execution_summary.json").write_text(
        json.dumps(canonical_exec_sum), encoding="utf-8"
    )

    # Canonical data_quality.json with akshare_cross_check (D6)
    canonical_dq = {
        "daily": {
            "n_rows": 50000,
            "n_stocks": 300,
            "suspended_rate": 0.005,
            "anomaly_rate": 0.0003,
        },
        "akshare_cross_check": {
            "status": "offline_skipped",
            "reason": "skip_akshare_or_fast_smoke",
        },
    }
    (tmp_path / "data_quality.json").write_text(json.dumps(canonical_dq), encoding="utf-8")

    monkeypatch.setenv("ALPHALOB_REPORTS_DIR", str(tmp_path))

    # D2: app.py binds all 8 canonical KPIs with zero N/A
    at_app = AppTest.from_file(str(DASHBOARD_DIR / "app.py"), default_timeout=25)
    at_app.run()
    assert len(at_app.exception) == 0
    app_kpis = {m.label: m.value for m in at_app.metric}
    assert len(app_kpis) == 8
    assert all(v != "N/A" for v in app_kpis.values()), f"Unbound KPIs in app.py: {app_kpis}"

    # D6: 1_Overview.py handles akshare_cross_check offline_skipped cleanly
    at_p1 = AppTest.from_file(str(DASHBOARD_DIR / "pages" / "1_Overview.py"), default_timeout=25)
    at_p1.run()
    assert len(at_p1.exception) == 0
    assert any("offline_skipped" in el.value for el in at_p1.info)

    # D3: 5_Optimal_Execution.py renders Paired Bootstrap IS Reduction table from paired_vs_twap/vwap
    at_p5 = AppTest.from_file(
        str(DASHBOARD_DIR / "pages" / "5_Optimal_Execution.py"), default_timeout=25
    )
    at_p5.run()
    assert len(at_p5.exception) == 0
    assert len(at_p5.dataframe) >= 2
    paired_df = at_p5.dataframe[1].value
    assert "rl_ppo vs twap" in paired_df["Comparison"].tolist()
    assert "rl_ppo vs vwap" in paired_df["Comparison"].tolist()

    # D1: 6_Benchmarks.py renders ALL 8 KPIs (incl. Cold JIT & Warm Runtime) with zero N/A
    at_p6 = AppTest.from_file(
        str(DASHBOARD_DIR / "pages" / "6_Benchmarks.py"), default_timeout=25
    )
    at_p6.run()
    assert len(at_p6.exception) == 0
    p6_kpis = {m.label: m.value for m in at_p6.metric}
    assert len(p6_kpis) == 8
    assert all(v != "N/A" for v in p6_kpis.values()), f"Unbound KPIs in 6_Benchmarks.py: {p6_kpis}"
    assert "ms" in p6_kpis["Cold JIT Compile Time (1st Call)"]
    assert "ms" in p6_kpis["Warm Runtime (Numba @njit)"]


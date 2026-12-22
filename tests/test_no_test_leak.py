"""Static AST anti-test-leakage tests and make_metrics provenance/resume tests."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEST_DATE_LITERALS: tuple[str, ...] = (
    "2024-01-01",
    "2024-12-08",
    "2024-12-09",
    "2024-12-10",
)


def _docstring_node_ids(tree: ast.AST) -> set[int]:
    """Collect AST node ids of module/class/function docstrings so executable code is checked."""
    doc_ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                doc_ids.add(id(node.body[0].value))
    return doc_ids


def _find_allow_test_true_calls(py_path: Path) -> list[str]:
    """Find any AST call passing `allow_test=True` or function defaulting `allow_test=True`."""
    tree = ast.parse(py_path.read_text(encoding="utf-8-sig"), filename=str(py_path))
    findings: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for kw in node.keywords:
                if (
                    kw.arg == "allow_test"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value is True
                ):
                    findings.append(f"{py_path.relative_to(PROJECT_ROOT)}:{node.lineno} call allow_test=True")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = node.args
            all_pos = list(args.posonlyargs) + list(args.args)
            n_def = len(args.defaults)
            for arg, default_node in zip(all_pos[len(all_pos) - n_def :], args.defaults):
                if (
                    arg.arg == "allow_test"
                    and isinstance(default_node, ast.Constant)
                    and default_node.value is True
                ):
                    findings.append(
                        f"{py_path.relative_to(PROJECT_ROOT)}:{node.lineno} def {node.name}(allow_test=True)"
                    )
            for arg, default_node in zip(args.kwonlyargs, args.kw_defaults):
                if (
                    arg.arg == "allow_test"
                    and isinstance(default_node, ast.Constant)
                    and default_node.value is True
                ):
                    findings.append(
                        f"{py_path.relative_to(PROJECT_ROOT)}:{node.lineno} def {node.name}(*, allow_test=True)"
                    )
    return findings


def _find_hardcoded_test_dates(py_path: Path) -> list[str]:
    """Find any executable string literal containing a locked test-split date."""
    tree = ast.parse(py_path.read_text(encoding="utf-8-sig"), filename=str(py_path))
    doc_ids = _docstring_node_ids(tree)
    rel = py_path.relative_to(PROJECT_ROOT).as_posix()

    # Map every node to its enclosing function name (if any)
    parent_fn: dict[int, str] = {}

    def _visit(node: ast.AST, cur_fn: str) -> None:
        next_fn = node.name if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) else cur_fn
        parent_fn[id(node)] = next_fn
        for child in ast.iter_child_nodes(node):
            _visit(child, next_fn)

    _visit(tree, "")

    findings: list[str] = []
    for node in ast.walk(tree):
        if id(node) in doc_ids:
            continue
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            val = node.value
            for date_lit in TEST_DATE_LITERALS:
                if date_lit in val:
                    # Only permitted exception in frozen Wave 3 code: fallback default in
                    # the test-period lock guard function `load_test_start_date` itself.
                    if (
                        rel == "alphalob/mining/ppo.py"
                        and parent_fn.get(id(node)) == "load_test_start_date"
                        and date_lit == "2024-01-01"
                    ):
                        continue
                    findings.append(f"{rel}:{node.lineno} literal {val!r} contains {date_lit!r}")
    return findings


def test_allow_test_true_only_in_final_eval() -> None:
    """AST scan: `allow_test=True` must NEVER appear in `alphalob/` or `scripts/` except `final_eval.py`."""
    violations: list[str] = []

    for py_path in sorted((PROJECT_ROOT / "alphalob").rglob("*.py")):
        violations.extend(_find_allow_test_true_calls(py_path))

    for py_path in sorted((PROJECT_ROOT / "scripts").glob("*.py")):
        if py_path.name == "final_eval.py":
            continue
        violations.extend(_find_allow_test_true_calls(py_path))

    for py_path in sorted((PROJECT_ROOT / "benchmarks").glob("*.py")):
        violations.extend(_find_allow_test_true_calls(py_path))

    assert violations == [], f"Unauthorized `allow_test=True` found:\n" + "\n".join(violations)

    # Confirm final_eval.py actually uses allow_test=True as the single designated evaluator
    final_eval_path = PROJECT_ROOT / "scripts" / "final_eval.py"
    assert final_eval_path.exists()
    assert len(_find_allow_test_true_calls(final_eval_path)) >= 1


def test_no_hardcoded_test_dates_in_alphalob_or_run_pipeline() -> None:
    """AST scan: hardcoded test-split dates must NOT appear in `alphalob/` or `scripts/run_pipeline.py`."""
    violations: list[str] = []

    for py_path in sorted((PROJECT_ROOT / "alphalob").rglob("*.py")):
        violations.extend(_find_hardcoded_test_dates(py_path))

    run_pipe = PROJECT_ROOT / "scripts" / "run_pipeline.py"
    assert run_pipe.exists()
    violations.extend(_find_hardcoded_test_dates(run_pipe))

    for py_path in sorted((PROJECT_ROOT / "benchmarks").glob("*.py")):
        violations.extend(_find_hardcoded_test_dates(py_path))

    assert violations == [], f"Hardcoded test-split date literals found:\n" + "\n".join(violations)


def _write_mock_reports(
    reports_dir: Path,
    oos_ann_excess: float = 0.085,
    oos_ir: float = 1.15,
    provisional: bool = True,
) -> None:
    """Populate a self-consistent mock reports directory for make_metrics testing."""
    reports_dir.mkdir(parents=True, exist_ok=True)

    (reports_dir / "bench_polars_vs_pandas.json").write_text(
        json.dumps(
            {
                "speedup_median": 6.4,
                "polars_sec_median": 0.45,
                "pandas_sec_median": 2.88,
                "polars_peak_rss_mb": 420.0,
                "pandas_peak_rss_mb": 980.0,
                "peak_rss_reduction_pct": 57.14,
                "n_rows": 2000000,
                "repeats": 5,
                "parity_max_abs_diff": 1.2e-11,
                "git_commit": "abc1234",
                "config_hash": "deadbeef1234",
                "data_range": "2015-01-01..2023-12-31 (mock)",
            }
        ),
        encoding="utf-8",
    )

    (reports_dir / "bench_numba_vs_python.json").write_text(
        json.dumps(
            {
                "speedup": 28.5,
                "ticks_per_sec_wan": 145.2,
                "numba_cold_ms": 480.0,
                "numba_warm_ms_median": 13.77,
                "python_ms_median": 392.4,
                "n_events": 200000,
                "n_orders": 1000,
                "n_fills": 612,
                "repeats": 3,
                "bit_exact_parity": True,
                "simulated": True,
                "disclosure": "simulated, calibrated on Binance trades and bookDepth",
                "git_commit": "abc1234",
                "config_hash": "deadbeef1234",
                "data_range": "2024-12-01 (Binance BTCUSDT train, simulated L2)",
            }
        ),
        encoding="utf-8",
    )

    (reports_dir / "factor_pool_summary.json").write_text(
        json.dumps(
            {
                "oos_mean_rankic": 0.0412,
                "oos_std_rankic": 0.068,
                "oos_icir": 0.6059,
                "oos_t_stat": 4.2,
                "oos_p_val": 0.0001,
                "oos_n_days": 240,
                "n_factors": 10,
                "n_trials": 1280,
                "dsr_prob": 0.87,
                "data_range": "2024-01-01..2025-12-31",
                "git_commit": "abc1234",
                "config_hash": "deadbeef1234",
                "provisional": provisional,
            }
        ),
        encoding="utf-8",
    )

    (reports_dir / "backtest_summary.json").write_text(
        json.dumps(
            {
                "ann_return": 0.145,
                "bench_ann_return": 0.060,
                "oos_ann_excess": oos_ann_excess,
                "tracking_error": 0.074,
                "oos_ir": oos_ir,
                "sharpe": 1.05,
                "oos_max_dd": 0.112,
                "excess_max_dd": 0.048,
                "avg_daily_turnover": 0.14,
                "cost_bps_two_side": 30.0,
                "n_trials": 1280,
                "data_range": "2024-01-01..2025-12-31",
                "git_commit": "abc1234",
                "config_hash": "deadbeef1234",
                "provisional": provisional,
            }
        ),
        encoding="utf-8",
    )

    (reports_dir / "execution_summary.json").write_text(
        json.dumps(
            {
                "simulated": True,
                "disclosure": "simulated, calibrated on Binance trades and bookDepth",
                "n_episodes": 24,
                "paired_vs_twap": {
                    "rl_ppo": {
                        "mean_reduction_bps": 1.85,
                        "ci95_low": 0.62,
                        "ci95_high": 3.10,
                        "mean_candidate_fill_ratio": 0.996,
                        "mean_baseline_fill_ratio": 0.998,
                        "n_episodes": 24,
                    }
                },
                "paired_vs_vwap": {
                    "rl_ppo": {
                        "mean_reduction_bps": 1.42,
                        "ci95_low": 0.25,
                        "ci95_high": 2.65,
                        "mean_candidate_fill_ratio": 0.996,
                        "mean_baseline_fill_ratio": 0.997,
                        "n_episodes": 24,
                    }
                },
                "data_range": "2024-12-08..2024-12-10 (Binance BTCUSDT test, simulated L2)",
                "git_commit": "abc1234",
                "config_hash": "deadbeef1234",
                "provisional": provisional,
            }
        ),
        encoding="utf-8",
    )

    (reports_dir / "final_eval_manifest.json").write_text(
        json.dumps(
            {
                "profile": "mvp",
                "provisional": provisional,
                "git_commit": "abc1234",
                "config_hash": "deadbeef1234",
                "ashare_test_range": "2024-01-01..2025-12-31",
                "crypto_test_range": "2024-12-08..2024-12-10",
                "n_trials": 1280,
            }
        ),
        encoding="utf-8",
    )


def test_make_metrics_check_and_render_resume_positive(tmp_path: Path) -> None:
    """Verify make_metrics.py CLI --check and --render-resume on a mock reports directory."""
    rep_dir = tmp_path / "reports"
    out_json = rep_dir / "metrics.json"
    out_resume = tmp_path / "resume_final.md"
    _write_mock_reports(rep_dir, oos_ann_excess=0.085, oos_ir=1.15, provisional=True)

    proc = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "make_metrics.py"),
            "--reports-dir",
            str(rep_dir),
            "--output",
            str(out_json),
            "--check",
            "--render-resume",
            str(out_resume),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert out_json.exists()
    assert out_resume.exists()

    metrics: dict[str, Any] = json.loads(out_json.read_text(encoding="utf-8"))
    from scripts.make_metrics import REQUIRED_METRIC_KEYS, SIMULATED_REQUIRED_KEYS

    for k in REQUIRED_METRIC_KEYS:
        assert k in metrics
        assert metrics[k]["value"] is not None
        assert Path(metrics[k]["source_file"]).exists()
    for k in SIMULATED_REQUIRED_KEYS:
        assert metrics[k]["simulated"] is True

    resume_txt = out_resume.read_text(encoding="utf-8")
    assert "PROVISIONAL" in resume_txt
    assert "基于 Binance 真实成交校准的 L2 仿真" in resume_txt
    assert "模板 A" in resume_txt
    assert "模板 B" in resume_txt
    assert "模板 C" in resume_txt
    assert "8.50%" in resume_txt


def test_make_metrics_honest_negative_oos_framing(tmp_path: Path) -> None:
    """When OOS excess return <= 0, --render-resume must automatically use honest decay framing."""
    rep_dir = tmp_path / "reports"
    out_json = rep_dir / "metrics.json"
    out_resume = tmp_path / "resume_neg.md"
    _write_mock_reports(rep_dir, oos_ann_excess=-0.024, oos_ir=-0.35, provisional=True)

    proc = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "make_metrics.py"),
            "--reports-dir",
            str(rep_dir),
            "--output",
            str(out_json),
            "--check",
            "--render-resume",
            str(out_resume),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDERR:\n{proc.stderr}"
    resume_txt = out_resume.read_text(encoding="utf-8")
    assert "稳健性与衰减分析" in resume_txt
    assert "-2.40%" in resume_txt


def test_make_metrics_check_catches_invalid_provenance(tmp_path: Path) -> None:
    """check_metrics must fail on missing source_file, simulated=False on L2, or non-finite value."""
    from scripts.make_metrics import build_metrics, check_metrics

    rep_dir = tmp_path / "reports"
    _write_mock_reports(rep_dir)
    metrics = build_metrics(rep_dir)
    assert check_metrics(metrics, reports_dir=rep_dir) == []

    # Break simulated flag on execution metric
    bad_sim = json.loads(json.dumps(metrics))
    bad_sim["execution.is_reduction_bps_vs_twap"]["simulated"] = False
    errs = check_metrics(bad_sim, reports_dir=rep_dir)
    assert any("simulated=True" in e for e in errs)

    # Break source_file existence
    bad_src = json.loads(json.dumps(metrics))
    bad_src["backtest.oos_ir"]["source_file"] = str(tmp_path / "does_not_exist.json")
    errs2 = check_metrics(bad_src, reports_dir=rep_dir)
    assert any("source_file does not exist" in e for e in errs2)


@pytest.mark.parametrize(
    "tampered_file",
    ["execution_summary.json", "bench_numba_vs_python.json"],
)
def test_make_metrics_cli_check_fails_when_source_simulated_is_false(
    tmp_path: Path,
    tampered_file: str,
) -> None:
    """CLI regression (D4): make_metrics.py --check must exit non-zero when source sets simulated=False."""
    rep_dir = tmp_path / "reports"
    out_json = rep_dir / "metrics.json"
    _write_mock_reports(rep_dir)

    target = rep_dir / tampered_file
    payload = json.loads(target.read_text(encoding="utf-8"))
    payload["simulated"] = False
    target.write_text(json.dumps(payload), encoding="utf-8")

    proc = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "make_metrics.py"),
            "--reports-dir",
            str(rep_dir),
            "--output",
            str(out_json),
            "--check",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0, (
        f"Expected non-zero exit code when {tampered_file} has simulated=False.\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert "MUST set simulated=True" in proc.stderr


def test_render_resume_rss_sign_and_cne_disclosure(tmp_path: Path) -> None:
    """Verify unambiguous RSS wording for +/- peak_rss_reduction_pct and self-constructed CNE disclosure."""
    from scripts.make_metrics import build_metrics, render_resume_markdown

    # Case 1: Positive RSS reduction (+50.0% -> Polars uses less memory)
    rep_pos = tmp_path / "reports_pos"
    _write_mock_reports(rep_pos, oos_ann_excess=0.06, oos_ir=0.95)
    pp_pos = rep_pos / "bench_polars_vs_pandas.json"
    d_pos = json.loads(pp_pos.read_text(encoding="utf-8"))
    d_pos["peak_rss_reduction_pct"] = 50.0
    pp_pos.write_text(json.dumps(d_pos), encoding="utf-8")

    md_pos = render_resume_markdown(build_metrics(rep_pos))
    assert "峰值 RSS 内存降低 **50.0%**" in md_pos
    assert "峰值 RSS 降低 **50.0%**" in md_pos
    assert "自建类 CNE 风格归因" in md_pos

    # Case 2: Negative RSS reduction (-36.3% -> Polars uses +36.3% MORE peak RSS)
    rep_neg = tmp_path / "reports_neg"
    _write_mock_reports(rep_neg, oos_ann_excess=-0.02, oos_ir=-0.30)
    pp_neg = rep_neg / "bench_polars_vs_pandas.json"
    d_neg = json.loads(pp_neg.read_text(encoding="utf-8"))
    d_neg["peak_rss_reduction_pct"] = -36.3
    pp_neg.write_text(json.dumps(d_neg), encoding="utf-8")

    md_neg = render_resume_markdown(build_metrics(rep_neg))
    assert "峰值 RSS 较 Pandas 增加 **+36.3%**（降幅 **-36.3%**，多线程缓冲换取提速）" in md_neg
    assert "峰值 RSS 较 Pandas 增加 **+36.3%**（降幅 **-36.3%**）" in md_neg
    assert "变化 -36.3%" not in md_neg
    assert "变化 **-36.3%**" not in md_neg
    assert "自建类 CNE 风格归因" in md_neg


def test_val_only_kappa_search_and_frozen_final_eval_smoke(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Smoke test: run_pipeline tunes kappa strictly on val, freezes it, and final_eval consumes it."""
    import datetime as dt
    import pickle

    from alphalob.config import load_yaml
    import scripts.final_eval as final_eval_mod
    from scripts.run_pipeline import run_pipeline

    data_cfg = load_yaml("data")
    portfolio_cfg = load_yaml("portfolio")
    expected_rebal_freq = int(portfolio_cfg.get("backtest", {}).get("rebalance_freq_days", 1))
    val_start = dt.date.fromisoformat(str(data_cfg["splits"]["val_start"]))
    val_end = dt.date.fromisoformat(str(data_cfg["splits"]["val_end"]))
    test_start = dt.date.fromisoformat(str(data_cfg["splits"]["test_start"]))

    data_dir = tmp_path / "data"
    art_dir = tmp_path / "artifacts"
    rep_dir = tmp_path / "reports"

    pipe_manifest = run_pipeline(
        profile="mvp",
        fast_smoke=True,
        seed=42,
        data_dir=data_dir,
        artifacts_dir=art_dir,
        reports_dir=rep_dir,
        skip_akshare=True,
        force_cpu=True,
    )

    kappa_path = rep_dir / "val_kappa_search.json"
    assert kappa_path.exists(), "run_pipeline must write reports/val_kappa_search.json"
    kappa_report = json.loads(kappa_path.read_text(encoding="utf-8"))

    assert kappa_report["selection_criterion"] == "max_val_net_ir"
    assert kappa_report["rebalance_freq_days"] == expected_rebal_freq
    candidates = kappa_report["candidates"]
    assert [float(c["kappa"]) for c in candidates] == [0.01, 0.15]
    for cand in candidates:
        for field in (
            "kappa",
            "val_ann_excess",
            "val_ir",
            "val_sharpe",
            "val_max_dd",
            "val_avg_daily_turnover",
            "val_total_cost_drag",
        ):
            assert field in cand

    # Strictly validation-only date range (zero test-period dates)
    vr_start_str, vr_end_str = str(kappa_report["val_range"]).split("..")
    vr_start = dt.date.fromisoformat(vr_start_str)
    vr_end = dt.date.fromisoformat(vr_end_str)
    assert val_start <= vr_start <= vr_end <= val_end < test_start

    selected_kappa = float(kappa_report["selected_kappa"])
    assert selected_kappa in (0.01, 0.15)
    assert float(pipe_manifest["selected_kappa"]) == pytest.approx(selected_kappa)
    assert int(pipe_manifest["rebalance_freq_days"]) == expected_rebal_freq

    with (art_dir / "models_bundle.pkl").open("rb") as fh:
        models_bundle = pickle.load(fh)
    assert float(models_bundle["selected_kappa"]) == pytest.approx(selected_kappa)
    assert int(models_bundle["rebalance_freq_days"]) == expected_rebal_freq

    # Spy on optimize_portfolio_series in final_eval to confirm frozen selected_kappa is consumed
    seen_kappas: list[float] = []
    orig_opt = final_eval_mod.optimize_portfolio_series

    def _spy_optimize(*args: Any, **kwargs: Any) -> Any:
        cfg_arg = kwargs.get("cfg")
        if cfg_arg is not None:
            seen_kappas.append(float(cfg_arg["portfolio"]["turnover_penalty_kappa"]))
        return orig_opt(*args, **kwargs)

    monkeypatch.setattr(final_eval_mod, "optimize_portfolio_series", _spy_optimize)

    final_manifest = final_eval_mod.run_final_eval(
        profile="mvp",
        fast_smoke=True,
        seed=42,
        data_dir=data_dir,
        artifacts_dir=art_dir,
        reports_dir=rep_dir,
    )

    assert seen_kappas == [pytest.approx(selected_kappa)]
    assert float(final_manifest["selected_kappa"]) == pytest.approx(selected_kappa)
    assert int(final_manifest["rebalance_freq_days"]) == expected_rebal_freq

    bt_summary = json.loads((rep_dir / "backtest_summary.json").read_text(encoding="utf-8"))
    assert float(bt_summary["selected_kappa"]) == pytest.approx(selected_kappa)
    assert int(bt_summary["rebalance_freq_days"]) == expected_rebal_freq


def test_reuse_factor_pool_guards_and_cli_flag(tmp_path: Path) -> None:
    """Verify --reuse-factor-pool CLI flag and missing/empty/test_ic-tampered pool guards."""
    import pickle

    from alphalob.mining.pool import AlphaFactorPool, MinedFactor
    from scripts.run_pipeline import parse_args, run_pipeline

    assert parse_args([]).reuse_factor_pool is False
    assert parse_args(["--reuse-factor-pool"]).reuse_factor_pool is True

    data_dir = tmp_path / "data"
    art_dir = tmp_path / "artifacts"
    rep_dir = tmp_path / "reports"
    art_dir.mkdir(parents=True, exist_ok=True)

    # 1. Missing factor_pool.pkl must raise FileNotFoundError
    with pytest.raises(FileNotFoundError, match="factor_pool.pkl"):
        run_pipeline(
            profile="mvp",
            fast_smoke=True,
            data_dir=data_dir,
            artifacts_dir=art_dir,
            reports_dir=rep_dir,
            skip_akshare=True,
            force_cpu=True,
            reuse_factor_pool=True,
        )

    # 2. Empty pool / n_trials == 0 must raise ValueError
    empty_pool = AlphaFactorPool(capacity=4)
    with (art_dir / "factor_pool.pkl").open("wb") as fh:
        pickle.dump(empty_pool, fh)
    with pytest.raises(ValueError, match="n_trials"):
        run_pipeline(
            profile="mvp",
            fast_smoke=True,
            data_dir=data_dir,
            artifacts_dir=art_dir,
            reports_dir=rep_dir,
            skip_akshare=True,
            force_cpu=True,
            reuse_factor_pool=True,
        )

    empty_pool.n_trials = 16
    with (art_dir / "factor_pool.pkl").open("wb") as fh:
        pickle.dump(empty_pool, fh)
    with pytest.raises(ValueError, match="no factors"):
        run_pipeline(
            profile="mvp",
            fast_smoke=True,
            data_dir=data_dir,
            artifacts_dir=art_dir,
            reports_dir=rep_dir,
            skip_akshare=True,
            force_cpu=True,
            reuse_factor_pool=True,
        )

    # 3. Tampered pool with non-None test_ic MUST be rejected (zero test-leakage guard)
    tampered_pool = AlphaFactorPool(capacity=4)
    tampered_pool.n_trials = 64
    tampered_pool.factors.append(
        MinedFactor(
            expr_rpn=("ret_5d",),
            expr_str="ret_5d",
            train_ic=0.03,
            train_icir=0.45,
            val_ic=0.02,
            val_icir=0.30,
            test_ic=0.055,
            weight=1.0,
        )
    )
    with (art_dir / "factor_pool.pkl").open("wb") as fh:
        pickle.dump(tampered_pool, fh)
    with pytest.raises(PermissionError, match="Test-period lock violation"):
        run_pipeline(
            profile="mvp",
            fast_smoke=True,
            data_dir=data_dir,
            artifacts_dir=art_dir,
            reports_dir=rep_dir,
            skip_akshare=True,
            force_cpu=True,
            reuse_factor_pool=True,
        )

    # 4. Tampered pool with test_icir populated must also be rejected
    tampered_pool.factors[0].test_ic = None
    tampered_pool.factors[0].test_icir = 0.72
    with (art_dir / "factor_pool.pkl").open("wb") as fh:
        pickle.dump(tampered_pool, fh)
    with pytest.raises(PermissionError, match="Test-period lock violation"):
        run_pipeline(
            profile="mvp",
            fast_smoke=True,
            data_dir=data_dir,
            artifacts_dir=art_dir,
            reports_dir=rep_dir,
            skip_akshare=True,
            force_cpu=True,
            reuse_factor_pool=True,
        )


def test_reuse_factor_pool_skips_mining_smoke(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Valid frozen factor_pool.pkl with test_ic=None skips mine_factors cleanly."""
    import pickle

    from alphalob.mining.pool import AlphaFactorPool, MinedFactor
    import scripts.run_pipeline as run_pipe_mod

    data_dir = tmp_path / "data"
    art_dir = tmp_path / "artifacts"
    rep_dir = tmp_path / "reports"
    art_dir.mkdir(parents=True, exist_ok=True)

    clean_pool = AlphaFactorPool(capacity=4)
    clean_pool.n_trials = 32
    clean_pool.factors.append(
        MinedFactor(
            expr_rpn=("ret_5d",),
            expr_str="ret_5d",
            train_ic=0.025,
            train_icir=0.35,
            val_ic=0.018,
            val_icir=0.25,
            test_ic=None,
            test_icir=None,
            weight=1.0,
        )
    )
    with (art_dir / "factor_pool.pkl").open("wb") as fh:
        pickle.dump(clean_pool, fh)

    def _forbid_mine_factors(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("mine_factors must NOT be called when reuse_factor_pool=True")

    monkeypatch.setattr(run_pipe_mod, "mine_factors", _forbid_mine_factors)

    manifest = run_pipe_mod.run_pipeline(
        profile="mvp",
        fast_smoke=True,
        seed=42,
        data_dir=data_dir,
        artifacts_dir=art_dir,
        reports_dir=rep_dir,
        skip_akshare=True,
        force_cpu=True,
        reuse_factor_pool=True,
    )

    assert manifest["n_trials"] == 32
    assert manifest["pool_size"] == 1
    assert manifest["reused_factor_pool"] is True
    assert (rep_dir / "factor_pool_val.parquet").exists()





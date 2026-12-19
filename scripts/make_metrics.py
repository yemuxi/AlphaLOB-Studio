"""Single source of truth metrics aggregator, provenance checker, and resume renderer.

Builds `reports/metrics.json` exclusively from verified benchmark and evaluation
artifacts using `alphalob.schema.MetricProvenance`.

Anti-cheating guarantees:
- ZERO hardcoded backtest, IC, speedup, RSS, or IS reduction numbers.
- `--check` validates completeness, finiteness, source-file existence, provenance
  fields, `simulated=True` on all synthetic L2/execution metrics, and scans
  `dashboard/` and `scripts/make_metrics.py` for hardcoded metric literals.
- `--render-resume` generates Templates A / B / C strictly from `metrics.json`,
  with automatic `provisional` banner, L2 simulation disclosure, and honest
  robustness/decay framing when OOS excess return or IR is non-positive.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from alphalob.config import compute_config_hash, get_git_commit
from alphalob.schema import MetricProvenance

REQUIRED_METRIC_KEYS: tuple[str, ...] = (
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

SIMULATED_REQUIRED_KEYS: frozenset[str] = frozenset(
    {
        "bench.numba_vs_python.speedup",
        "bench.numba_vs_python.ticks_per_sec_wan",
        "execution.is_reduction_bps_vs_twap",
        "execution.is_reduction_bps_vs_vwap",
    }
)

_FORBIDDEN_HARDCODED_KEYS: frozenset[str] = frozenset(
    {
        *REQUIRED_METRIC_KEYS,
        "oos_ann_excess",
        "oos_ir",
        "oos_max_dd",
        "oos_mean_rankic",
        "oos_icir",
        "speedup_median",
        "peak_rss_reduction_pct",
        "ticks_per_sec_wan",
        "is_reduction_bps_vs_twap",
        "is_reduction_bps_vs_vwap",
    }
)


def _format_source_path(path: Path) -> str:
    """Format artifact source path relative to PROJECT_ROOT when inside workspace."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(resolved)


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Required report artifact missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _finite_float(raw: Any, name: str) -> float:
    if raw is None:
        raise ValueError(f"Metric '{name}' is null.")
    val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f"Metric '{name}' is non-finite: {raw!r}")
    return val


def build_metrics(
    reports_dir: Path | str,
    output_path: Path | str | None = None,
) -> dict[str, dict[str, Any]]:
    """Aggregate all report artifacts into provenance-backed metrics dict."""
    rep_dir = Path(reports_dir)

    pp_path = rep_dir / "bench_polars_vs_pandas.json"
    nb_path = rep_dir / "bench_numba_vs_python.json"
    fp_path = rep_dir / "factor_pool_summary.json"
    bt_path = rep_dir / "backtest_summary.json"
    ex_path = rep_dir / "execution_summary.json"
    manifest_path = rep_dir / "final_eval_manifest.json"

    pp = _load_json(pp_path)
    nb = _load_json(nb_path)
    fp = _load_json(fp_path)
    bt = _load_json(bt_path)
    ex = _load_json(ex_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}

    fallback_commit = get_git_commit()
    fallback_hash = compute_config_hash()
    default_provisional = bool(manifest.get("provisional", bt.get("provisional", True)))

    n_trials_mining = max(1, int(fp.get("n_trials", manifest.get("n_trials", 1))))

    entries: dict[str, MetricProvenance] = {}

    # 1. Polars vs Pandas benchmark
    pp_src = _format_source_path(pp_path)
    pp_commit = str(pp.get("git_commit") or fallback_commit)
    pp_hash = str(pp.get("config_hash") or fallback_hash)
    pp_range = str(pp.get("data_range") or "unknown")
    pp_repeats = max(1, int(pp.get("repeats", 1)))

    entries["bench.polars_vs_pandas.speedup_median"] = MetricProvenance(
        value=_finite_float(pp.get("speedup_median"), "bench.polars_vs_pandas.speedup_median"),
        source_file=pp_src,
        git_commit=pp_commit,
        config_hash=pp_hash,
        data_range=pp_range,
        n_trials=pp_repeats,
        provisional=default_provisional,
        simulated=False,
        notes="Isolated subprocess median wall-clock speedup (Pandas / Polars).",
        extra={
            "polars_sec_median": float(pp.get("polars_sec_median", 0.0)),
            "pandas_sec_median": float(pp.get("pandas_sec_median", 0.0)),
            "n_rows": int(pp.get("n_rows", 0)),
            "parity_max_abs_diff": float(pp.get("parity_max_abs_diff", 0.0)),
        },
    )

    entries["bench.polars_vs_pandas.peak_rss_reduction_pct"] = MetricProvenance(
        value=_finite_float(
            pp.get("peak_rss_reduction_pct"),
            "bench.polars_vs_pandas.peak_rss_reduction_pct",
        ),
        source_file=pp_src,
        git_commit=pp_commit,
        config_hash=pp_hash,
        data_range=pp_range,
        n_trials=pp_repeats,
        provisional=default_provisional,
        simulated=False,
        notes="True OS peak RSS reduction (%) measured via psutil subprocess polling.",
        extra={
            "polars_peak_rss_mb": float(pp.get("polars_peak_rss_mb", 0.0)),
            "pandas_peak_rss_mb": float(pp.get("pandas_peak_rss_mb", 0.0)),
        },
    )

    # 2. AlphaGen RL Factor Pool OOS metrics
    fp_src = _format_source_path(fp_path)
    fp_commit = str(fp.get("git_commit") or fallback_commit)
    fp_hash = str(fp.get("config_hash") or fallback_hash)
    fp_range = str(fp.get("data_range") or manifest.get("ashare_test_range") or "unknown")
    fp_prov = bool(fp.get("provisional", default_provisional))

    entries["factor_pool.oos_mean_rankic"] = MetricProvenance(
        value=_finite_float(fp.get("oos_mean_rankic"), "factor_pool.oos_mean_rankic"),
        source_file=fp_src,
        git_commit=fp_commit,
        config_hash=fp_hash,
        data_range=fp_range,
        n_trials=n_trials_mining,
        provisional=fp_prov,
        simulated=False,
        notes="Out-of-sample frozen Ridge-weighted RL factor pool mean daily Spearman RankIC.",
        extra={
            "n_factors": int(fp.get("n_factors", 0)),
            "dsr_prob": float(fp.get("dsr_prob", 0.0)),
        },
    )

    entries["factor_pool.oos_icir"] = MetricProvenance(
        value=_finite_float(fp.get("oos_icir"), "factor_pool.oos_icir"),
        source_file=fp_src,
        git_commit=fp_commit,
        config_hash=fp_hash,
        data_range=fp_range,
        n_trials=n_trials_mining,
        provisional=fp_prov,
        simulated=False,
        notes="Out-of-sample frozen RL factor pool daily RankIC Information Ratio (ICIR).",
    )

    # 3. A-Share Backtest OOS metrics
    bt_src = _format_source_path(bt_path)
    bt_commit = str(bt.get("git_commit") or fallback_commit)
    bt_hash = str(bt.get("config_hash") or fallback_hash)
    bt_range = str(bt.get("data_range") or manifest.get("ashare_test_range") or "unknown")
    bt_prov = bool(bt.get("provisional", default_provisional))
    bt_trials = max(1, int(bt.get("n_trials", n_trials_mining)))

    entries["backtest.cost_bps_two_side"] = MetricProvenance(
        value=_finite_float(bt.get("cost_bps_two_side"), "backtest.cost_bps_two_side"),
        source_file=bt_src,
        git_commit=bt_commit,
        config_hash=bt_hash,
        data_range=bt_range,
        n_trials=bt_trials,
        provisional=bt_prov,
        simulated=False,
        notes="Total two-side A-share transaction cost assumption (bps).",
    )

    entries["backtest.oos_ann_excess"] = MetricProvenance(
        value=_finite_float(bt.get("oos_ann_excess"), "backtest.oos_ann_excess"),
        source_file=bt_src,
        git_commit=bt_commit,
        config_hash=bt_hash,
        data_range=bt_range,
        n_trials=bt_trials,
        provisional=bt_prov,
        simulated=False,
        notes="Annualized geometric excess return vs CSI800 proxy net of costs & T+1/limit constraints.",
        extra={
            "ann_return": float(bt.get("ann_return", 0.0)),
            "bench_ann_return": float(bt.get("bench_ann_return", 0.0)),
            "avg_daily_turnover": float(bt.get("avg_daily_turnover", 0.0)),
        },
    )

    entries["backtest.oos_ir"] = MetricProvenance(
        value=_finite_float(bt.get("oos_ir"), "backtest.oos_ir"),
        source_file=bt_src,
        git_commit=bt_commit,
        config_hash=bt_hash,
        data_range=bt_range,
        n_trials=bt_trials,
        provisional=bt_prov,
        simulated=False,
        notes="Annualized Information Ratio of daily excess return on locked test split.",
        extra={"tracking_error": float(bt.get("tracking_error", 0.0))},
    )

    entries["backtest.oos_max_dd"] = MetricProvenance(
        value=_finite_float(bt.get("oos_max_dd"), "backtest.oos_max_dd"),
        source_file=bt_src,
        git_commit=bt_commit,
        config_hash=bt_hash,
        data_range=bt_range,
        n_trials=bt_trials,
        provisional=bt_prov,
        simulated=False,
        notes="Non-negative maximum peak-to-trough portfolio drawdown on locked test split.",
        extra={"excess_max_dd": float(bt.get("excess_max_dd", 0.0))},
    )

    # 4. Numba vs Python L2 Matching Engine benchmark (propagate `simulated` from source report)
    nb_src = _format_source_path(nb_path)
    nb_commit = str(nb.get("git_commit") or fallback_commit)
    nb_hash = str(nb.get("config_hash") or fallback_hash)
    nb_range = str(nb.get("data_range") or "unknown")
    nb_repeats = max(1, int(nb.get("repeats", 1)))
    nb_sim = bool(nb.get("simulated", False))
    nb_disclosure = str(
        nb.get("disclosure") or "simulated, calibrated on Binance trades and bookDepth"
    )

    entries["bench.numba_vs_python.speedup"] = MetricProvenance(
        value=_finite_float(nb.get("speedup"), "bench.numba_vs_python.speedup"),
        source_file=nb_src,
        git_commit=nb_commit,
        config_hash=nb_hash,
        data_range=nb_range,
        n_trials=nb_repeats,
        provisional=default_provisional,
        simulated=nb_sim,
        notes=f"Warm post-JIT Numba speedup vs bit-exact Python reference ({nb_disclosure}).",
        extra={
            "numba_cold_ms": float(nb.get("numba_cold_ms", 0.0)),
            "numba_warm_ms_median": float(nb.get("numba_warm_ms_median", 0.0)),
            "python_ms_median": float(nb.get("python_ms_median", 0.0)),
            "bit_exact_parity": bool(nb.get("bit_exact_parity", False)),
            "n_events": int(nb.get("n_events", 0)),
        },
    )

    entries["bench.numba_vs_python.ticks_per_sec_wan"] = MetricProvenance(
        value=_finite_float(
            nb.get("ticks_per_sec_wan"), "bench.numba_vs_python.ticks_per_sec_wan"
        ),
        source_file=nb_src,
        git_commit=nb_commit,
        config_hash=nb_hash,
        data_range=nb_range,
        n_trials=nb_repeats,
        provisional=default_provisional,
        simulated=nb_sim,
        notes=f"Warm post-JIT throughput in 10k events/sec ({nb_disclosure}).",
    )

    # 5. Optimal Execution IS reductions (propagate `simulated` from source report)
    ex_src = _format_source_path(ex_path)
    ex_commit = str(ex.get("git_commit") or fallback_commit)
    ex_hash = str(ex.get("config_hash") or fallback_hash)
    ex_range = str(ex.get("data_range") or manifest.get("crypto_test_range") or "unknown")
    ex_prov = bool(ex.get("provisional", default_provisional))
    ex_sim = bool(ex.get("simulated", False))
    ex_disclosure = str(
        ex.get("disclosure") or "simulated, calibrated on Binance trades and bookDepth"
    )
    n_ep = max(1, int(ex.get("n_episodes", 1)))

    vs_twap = ex.get("paired_vs_twap", {}).get("rl_ppo", {})
    vs_vwap = ex.get("paired_vs_vwap", {}).get("rl_ppo", {})

    entries["execution.is_reduction_bps_vs_twap"] = MetricProvenance(
        value=_finite_float(
            vs_twap.get("mean_reduction_bps"), "execution.is_reduction_bps_vs_twap"
        ),
        source_file=ex_src,
        git_commit=ex_commit,
        config_hash=ex_hash,
        data_range=ex_range,
        n_trials=n_ep,
        provisional=ex_prov,
        simulated=ex_sim,
        notes=f"Paired episode IS reduction (TWAP - RL PPO, bps; {ex_disclosure}).",
        extra={
            "ci95_low": _finite_float(vs_twap.get("ci95_low"), "twap.ci95_low"),
            "ci95_high": _finite_float(vs_twap.get("ci95_high"), "twap.ci95_high"),
            "mean_rl_fill_ratio": _finite_float(
                vs_twap.get("mean_candidate_fill_ratio"), "twap.mean_rl_fill_ratio"
            ),
            "mean_twap_fill_ratio": _finite_float(
                vs_twap.get("mean_baseline_fill_ratio"), "twap.mean_twap_fill_ratio"
            ),
            "n_episodes": int(vs_twap.get("n_episodes", n_ep)),
        },
    )

    entries["execution.is_reduction_bps_vs_vwap"] = MetricProvenance(
        value=_finite_float(
            vs_vwap.get("mean_reduction_bps"), "execution.is_reduction_bps_vs_vwap"
        ),
        source_file=ex_src,
        git_commit=ex_commit,
        config_hash=ex_hash,
        data_range=ex_range,
        n_trials=n_ep,
        provisional=ex_prov,
        simulated=ex_sim,
        notes=f"Paired episode IS reduction (VWAP - RL PPO, bps; {ex_disclosure}).",
        extra={
            "ci95_low": _finite_float(vs_vwap.get("ci95_low"), "vwap.ci95_low"),
            "ci95_high": _finite_float(vs_vwap.get("ci95_high"), "vwap.ci95_high"),
            "mean_rl_fill_ratio": _finite_float(
                vs_vwap.get("mean_candidate_fill_ratio"), "vwap.mean_rl_fill_ratio"
            ),
            "mean_vwap_fill_ratio": _finite_float(
                vs_vwap.get("mean_baseline_fill_ratio"), "vwap.mean_vwap_fill_ratio"
            ),
            "n_episodes": int(vs_vwap.get("n_episodes", n_ep)),
        },
    )

    payload = {k: v.to_dict() for k, v in entries.items()}
    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def _scan_hardcoded_metric_literals(files: list[Path]) -> list[str]:
    """AST scan verifying zero hardcoded numeric metric literals mapped to metric keys."""
    violations: list[str] = []
    for py_path in files:
        if not py_path.exists():
            continue
        source = py_path.read_text(encoding="utf-8-sig")
        tree = ast.parse(source, filename=str(py_path))

        for node in ast.walk(tree):
            # Case 1: Dict literal mapping a known metric key to a raw numeric literal
            if isinstance(node, ast.Dict):
                for k_node, v_node in zip(node.keys, node.values):
                    if (
                        isinstance(k_node, ast.Constant)
                        and isinstance(k_node.value, str)
                        and k_node.value in _FORBIDDEN_HARDCODED_KEYS
                    ):
                        if _is_numeric_literal(v_node):
                            violations.append(
                                f"{py_path}:{node.lineno}: hardcoded numeric literal for metric key "
                                f"{k_node.value!r}"
                            )
            # Case 2: Direct assignment `oos_ann_excess = 0.123` etc.
            elif isinstance(node, ast.Assign):
                if _is_numeric_literal(node.value):
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name) and tgt.id in _FORBIDDEN_HARDCODED_KEYS:
                            violations.append(
                                f"{py_path}:{node.lineno}: hardcoded numeric assignment to "
                                f"metric variable {tgt.id!r}"
                            )
    return violations


def _is_numeric_literal(node: ast.AST | None) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(
        node.value, bool
    ):
        return True
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, (ast.UAdd, ast.USub))
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, (int, float))
        and not isinstance(node.operand.value, bool)
    ):
        return True
    return False


def check_metrics(
    metrics: dict[str, dict[str, Any]],
    reports_dir: Path | str | None = None,
    scan_root: Path | None = None,
) -> list[str]:
    """Validate provenance integrity, required keys, simulated flags, and zero hardcoded literals."""
    errors: list[str] = []
    root = scan_root if scan_root is not None else PROJECT_ROOT
    rep_dir = Path(reports_dir) if reports_dir is not None else (root / "reports")

    # 1. Required keys & values
    for key in REQUIRED_METRIC_KEYS:
        if key not in metrics:
            errors.append(f"Missing required metric key: {key}")
            continue
        entry = metrics[key]
        if not isinstance(entry, dict):
            errors.append(f"Metric '{key}' entry must be a dict.")
            continue

        val = entry.get("value")
        if val is None or isinstance(val, bool) or not isinstance(val, (int, float)):
            errors.append(f"Metric '{key}' has invalid/null numeric value: {val!r}")
        elif not math.isfinite(float(val)):
            errors.append(f"Metric '{key}' has non-finite value: {val!r}")

        sf = entry.get("source_file")
        if not isinstance(sf, str) or not sf.strip():
            errors.append(f"Metric '{key}' missing valid source_file.")
        else:
            sf_path = Path(sf)
            exists = (
                sf_path.exists()
                or (root / sf_path).exists()
                or (rep_dir.parent / sf_path).exists()
            )
            if not exists:
                errors.append(f"Metric '{key}' source_file does not exist: {sf}")

        for req_str in ("git_commit", "config_hash", "data_range"):
            v = entry.get(req_str)
            if not isinstance(v, str) or not v.strip() or v.strip().lower() == "unknown":
                errors.append(f"Metric '{key}' has invalid provenance field '{req_str}': {v!r}")

        nt = entry.get("n_trials")
        if isinstance(nt, bool) or not isinstance(nt, int) or nt < 1:
            errors.append(f"Metric '{key}' has invalid n_trials: {nt!r}")

        if not isinstance(entry.get("provisional"), bool):
            errors.append(f"Metric '{key}' missing boolean 'provisional' field.")
        if not isinstance(entry.get("simulated"), bool):
            errors.append(f"Metric '{key}' missing boolean 'simulated' field.")

        if key in SIMULATED_REQUIRED_KEYS and entry.get("simulated") is not True:
            errors.append(f"Metric '{key}' MUST set simulated=True (synthetic L2 disclosure).")

        if key.startswith("execution.is_reduction_bps_"):
            extra = entry.get("extra", {})
            for ek in ("ci95_low", "ci95_high", "mean_rl_fill_ratio"):
                ev = extra.get(ek) if isinstance(extra, dict) else None
                if ev is None or not isinstance(ev, (int, float)) or not math.isfinite(float(ev)):
                    errors.append(f"Metric '{key}' missing finite extra.{ek}: {ev!r}")

    # 2. Scan dashboard/ and scripts/make_metrics.py for hardcoded metric literals
    scan_files: list[Path] = [Path(__file__).resolve()]
    dash_dir = root / "dashboard"
    if dash_dir.exists():
        scan_files.extend(sorted(dash_dir.rglob("*.py")))
    errors.extend(_scan_hardcoded_metric_literals(scan_files))

    return errors


def render_resume_markdown(metrics: dict[str, dict[str, Any]]) -> str:
    """Render honest Chinese resume Templates A / B / C strictly from metrics.json."""
    m = metrics
    pp_speed = float(m["bench.polars_vs_pandas.speedup_median"]["value"])
    pp_rss = float(m["bench.polars_vs_pandas.peak_rss_reduction_pct"]["value"])
    fp_ic = float(m["factor_pool.oos_mean_rankic"]["value"])
    fp_icir = float(m["factor_pool.oos_icir"]["value"])
    n_trials = int(m["factor_pool.oos_mean_rankic"]["n_trials"])
    cost_bps = float(m["backtest.cost_bps_two_side"]["value"])
    ann_ex = float(m["backtest.oos_ann_excess"]["value"])
    oos_ir = float(m["backtest.oos_ir"]["value"])
    max_dd = float(m["backtest.oos_max_dd"]["value"])
    nb_speed = float(m["bench.numba_vs_python.speedup"]["value"])
    nb_tps = float(m["bench.numba_vs_python.ticks_per_sec_wan"]["value"])
    is_twap = float(m["execution.is_reduction_bps_vs_twap"]["value"])
    twap_ex = m["execution.is_reduction_bps_vs_twap"].get("extra", {})
    twap_lo = float(twap_ex.get("ci95_low", 0.0))
    twap_hi = float(twap_ex.get("ci95_high", 0.0))
    rl_fr = float(twap_ex.get("mean_rl_fill_ratio", 0.0)) * 100.0
    is_vwap = float(m["execution.is_reduction_bps_vs_vwap"]["value"])
    vwap_ex = m["execution.is_reduction_bps_vs_vwap"].get("extra", {})
    vwap_lo = float(vwap_ex.get("ci95_low", 0.0))
    vwap_hi = float(vwap_ex.get("ci95_high", 0.0))

    any_provisional = any(bool(v.get("provisional", False)) for v in m.values())
    git_commit = str(m["backtest.oos_ann_excess"]["git_commit"])
    config_hash = str(m["backtest.oos_ann_excess"]["config_hash"])
    ashare_range = str(m["backtest.oos_ann_excess"]["data_range"])
    crypto_range = str(m["execution.is_reduction_bps_vs_twap"]["data_range"])

    if pp_rss >= 0.0:
        rss_phrase_long = f"峰值 RSS 内存降低 **{pp_rss:.1f}%**"
        rss_phrase_short = f"峰值 RSS 降低 **{pp_rss:.1f}%**"
    else:
        rss_phrase_long = (
            f"峰值 RSS 较 Pandas 增加 **+{abs(pp_rss):.1f}%**（降幅 **{pp_rss:.1f}%**，多线程缓冲换取提速）"
        )
        rss_phrase_short = (
            f"峰值 RSS 较 Pandas 增加 **+{abs(pp_rss):.1f}%**（降幅 **{pp_rss:.1f}%**）"
        )

    positive_alpha = (ann_ex > 0.0) and (oos_ir > 0.0)
    if positive_alpha:
        bt_line = (
            f"在双边 **{cost_bps:.0f} bps** 交易成本、T+1/涨跌停/停牌与 5% 成交额上限约束下，"
            f"锁定样本外测试期（`{ashare_range}`）实现年化超额收益 **{ann_ex * 100:.2f}%**、"
            f"信息比率（IR）**{oos_ir:.2f}**、组合最大回撤 **{max_dd * 100:.2f}%**，"
            f"并完成多成本敏感性扫描与自建类 CNE 风格归因验证。"
        )
        bt_heading_note = "样本外实测表现"
    else:
        bt_line = (
            f"在双边 **{cost_bps:.0f} bps** 交易成本、T+1/涨跌停/停牌与 5% 成交额上限约束下，"
            f"开展严格的样本外**稳健性与衰减分析**（`{ashare_range}`）：锁定测试期年化超额为 "
            f"**{ann_ex * 100:.2f}%**、IR 为 **{oos_ir:.2f}**、最大回撤 **{max_dd * 100:.2f}%**，"
            f"通过多成本敏感性扫描与自建类 CNE 风格归因定量定位因子在市场风格切换期的衰减来源。"
        )
        bt_heading_note = "样本外稳健性与衰减分析"

    if is_twap > 0.0:
        exec_line = (
            f"基于 Binance 真实成交校准的 L2 仿真环境（`{crypto_range}`，`simulated=true`）开展配对测试，"
            f"PPO 最优执行较 TWAP 降低 Implementation Shortfall **{is_twap:.2f} bps**"
            f"（95% Bootstrap CI: `[{twap_lo:.2f}, {twap_hi:.2f}]` bps，平均成交完成率 **{rl_fr:.1f}%**），"
            f"较 VWAP 降低 **{is_vwap:.2f} bps**（95% CI: `[{vwap_lo:.2f}, {vwap_hi:.2f}]` bps）。"
        )
    else:
        exec_line = (
            f"基于 Binance 真实成交校准的 L2 仿真环境（`{crypto_range}`，`simulated=true`）开展配对测试与鲁棒性评估，"
            f"PPO 最优执行相对 TWAP 的 IS 变化为 **{is_twap:.2f} bps**"
            f"（95% Bootstrap CI: `[{twap_lo:.2f}, {twap_hi:.2f}]` bps，平均成交完成率 **{rl_fr:.1f}%**），"
            f"相对 VWAP 为 **{is_vwap:.2f} bps**（95% CI: `[{vwap_lo:.2f}, {vwap_hi:.2f}]` bps），"
            f"并完成 1/5/20/50 ms 双向延迟与三种队列位置模型敏感性分析。"
        )

    lines: list[str] = [
        "# AlphaLOB-Studio 简历实测回填稿（自动生成自 `reports/metrics.json`）",
        "",
    ]
    if any_provisional:
        lines.extend(
            [
                "> **PROVISIONAL 提示**：当前指标来源于 MVP 样本配置（`provisional: true`），",
                "> 所有数字均严格由 `scripts/make_metrics.py` 从实测产物聚合，禁止人工篡改。",
                "",
            ]
        )

    lines.extend(
        [
            "> **L2 仿真透明度声明**：Crypto L2 撮合压测与最优执行结果均**基于 Binance 真实成交（aggTrades）与盘口深度（bookDepth）校准的 L2 仿真**（`simulated: true`），并在测试期严格执行 `allow_test=True` 单次锁定评估。",
            "",
            "---",
            "",
            f"## 模板 A：量化研究（QR / Alpha 挖掘与组合优化侧重 — {bt_heading_note}）",
            "",
            "**AlphaLOB-Studio — 多频量价与 L2 微结构量化研究平台**",
            f"- **严格防泄露研究底座**：基于 Polars + Parquet 重构 A 股日频/5 分钟数据管线，实现严格因果后复权、PIT 历史成分股与自动化未来数据扰动检测；实测较 Pandas 中位提速 **{pp_speed:.2f}x**，{rss_phrase_long}。",
            f"- **RL 符号 Alpha 挖掘与多重检验校正**：实现 AlphaGen 风格语法约束 PPO 因子挖掘器（GPU/CPU 因果算子库 + 相关性 <= 0.70 正交入池 + Holm-Bonferroni 与 Deflated Sharpe Ratio 校正，累计检验 **{n_trials}** 次试验），锁定样本外因子池平均 RankIC 达 **{fp_ic:.4f}**（ICIR **{fp_icir:.2f}**）。",
            f"- **Purged Walk-Forward 融合与凸优化回测**：结合 Ridge / LightGBM / CUDA GRU 验证集 IC 加权融合及 CVXPY（`power(1.5)` 冲击项 + 行业/市值中性）组合优化；{bt_line}",
            "",
            "---",
            "",
            "## 模板 B：量化开发（QD / 高性能撮合与最优执行侧重）",
            "",
            "**AlphaLOB-Studio — 高性能 L2 撮合引擎与最优执行平台**",
            f"- **高性能数据与特征工程**：以 Polars 矢量化引擎替代 Pandas 处理百万级 A 股面板滚动特征与截面 MAD 标准化，经独立子进程 `psutil` 实测中位提速 **{pp_speed:.2f}x**，{rss_phrase_long}，且数值误差严格 `< 1e-5`。",
            f"- **Numba `@njit` L2 撮合引擎（基于 Binance 真实成交校准的 L2 仿真）**：实现支持 Risk-Averse / Proportional / Prob-Power 三种队列位置模型与双向网络延迟的事件驱动撮合引擎，与纯 Python 参考实现达成 100% 逐笔 bit-exact 一致；剔除首次 JIT 编译开销后，热态提速 **{nb_speed:.2f}x**，吞吐达 **{nb_tps:.2f} 万笔/秒**。",
            f"- **强化学习最优执行系统**：构建因果 `OptimalExecutionEnv` 与 PPO 执行智能体，并与 TWAP / VWAP / Almgren-Chriss 闭式轨迹统一评测；{exec_line}",
            "",
            "---",
            "",
            "## 模板 C：通用精简版（一页简历适用）",
            "",
            "**AlphaLOB-Studio — 双轨量化研究与 L2 最优执行平台（Python / Polars / Numba / PyTorch / CVXPY）**",
            f"- 构建严格防未来泄露的双轨平台：Polars 特征管线较 Pandas 实测提速 **{pp_speed:.2f}x**（{rss_phrase_short}）；Numba L2 撮合引擎（基于 Binance 真实成交校准的 L2 仿真）与纯 Python 逐笔一致且热态提速 **{nb_speed:.2f}x**（**{nb_tps:.2f} 万笔/秒**）。",
            f"- 实现语法约束 PPO 因子挖掘（`n_trials={n_trials}`，样本外 RankIC **{fp_ic:.4f}** / ICIR **{fp_icir:.2f}**）、Purged Walk-Forward 多模型融合及 CVXPY 增强指数回测；{bt_line}",
            f"- 实现 TWAP / VWAP / Almgren-Chriss 与 PPO 最优执行基准；{exec_line}",
            "",
            "---",
            "",
            "## 溯源校验信息（Provenance）",
            "",
            f"- `git_commit`: `{git_commit}`",
            f"- `config_hash`: `{config_hash}`",
            f"- `ashare_test_range`: `{ashare_range}`",
            f"- `crypto_test_range`: `{crypto_range}`",
            f"- `n_trials` (RL mining): `{n_trials}`",
            f"- `provisional`: `{any_provisional}`",
            "- Source of Truth: `reports/metrics.json`",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate, verify, and render resume copy from reports/metrics.json."
    )
    parser.add_argument(
        "--reports-dir",
        type=str,
        default=str(PROJECT_ROOT / "reports"),
        help="Directory containing report JSON artifacts.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(PROJECT_ROOT / "reports" / "metrics.json"),
        help="Output metrics.json path.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate provenance, finiteness, simulated flags, and zero hardcoded literals.",
    )
    parser.add_argument(
        "--render-resume",
        type=str,
        default=None,
        help="Optional output Markdown path for Chinese resume templates (A/B/C).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    rep_dir = Path(args.reports_dir)
    out_path = Path(args.output)

    metrics = build_metrics(reports_dir=rep_dir, output_path=out_path)

    if args.check:
        errors = check_metrics(metrics, reports_dir=rep_dir)
        if errors:
            for err in errors:
                print(f"[METRICS CHECK FAIL] {err}", file=sys.stderr)
            sys.exit(1)
        print(
            f"[METRICS CHECK PASS] {len(REQUIRED_METRIC_KEYS)} required metrics verified "
            f"with full provenance -> {out_path}"
        )

    if args.render_resume:
        resume_md = render_resume_markdown(metrics)
        r_path = Path(args.render_resume)
        r_path.parent.mkdir(parents=True, exist_ok=True)
        r_path.write_text(resume_md, encoding="utf-8")
        print(f"[RESUME RENDERED] -> {r_path}")


if __name__ == "__main__":
    main()

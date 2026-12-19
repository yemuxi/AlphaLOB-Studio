"""Benchmark Polars vs Pandas on realistic A-share rolling + cross-sectional feature pipelines.

Measures:
- Wall-clock execution time (median across repeats) in isolated child subprocesses.
- True OS-level peak RSS in MB via `psutil` background polling thread (NEVER `tracemalloc`).
- Strict numerical parity (`max_abs_diff < 1e-5`) between Polars and Pandas on a shared slice.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import psutil

if TYPE_CHECKING:
    import pandas as pd
    import polars as pl

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from alphalob.config import compute_config_hash, get_git_commit, load_yaml

FEATURE_COLS: tuple[str, ...] = ("ret_20d", "vol_20d", "turn_20d")
_MAD_SCALE: float = 1.4826
_WINSORIZE_K: float = 5.0
_EPS: float = 1e-12


def _default_repeats() -> int:
    try:
        cfg = load_yaml("exec")
        return int(cfg.get("benchmarks", {}).get("polars_vs_pandas_repeats", 5))
    except Exception:
        return 5


def _generate_synthetic_panel(n_rows: int, seed: int = 42) -> tuple[pl.DataFrame, str]:
    """Generate a deterministic synthetic A-share daily panel of exact length `n_rows`."""
    import polars as pl

    rng = np.random.default_rng(int(seed))
    n_days = min(500, max(60, n_rows // 200 if n_rows >= 12_000 else max(40, n_rows // 25)))
    n_stocks = max(10, int(math.ceil(n_rows / float(n_days))))

    start_date = dt.date(2019, 1, 2)
    dates: list[dt.date] = []
    cur = start_date
    while len(dates) < n_days:
        if cur.weekday() < 5:
            dates.append(cur)
        cur += dt.timedelta(days=1)

    codes = [f"sh.{600000 + i:06d}" for i in range(n_stocks)]
    log_rets = rng.normal(loc=0.0002, scale=0.02, size=(n_stocks, n_days))
    prices = 10.0 * np.exp(np.cumsum(log_rets, axis=1))
    turns = np.clip(rng.lognormal(mean=-4.0, sigma=0.7, size=(n_stocks, n_days)), 1e-4, 0.4)

    code_arr = np.repeat(codes, n_days)
    date_list = dates * n_stocks
    price_arr = prices.reshape(-1)
    turn_arr = turns.reshape(-1)

    # Slice to exact n_rows while keeping complete per-stock prefixes
    n_keep = min(int(n_rows), len(code_arr))
    df = pl.DataFrame(
        {
            "date": date_list[:n_keep],
            "code": code_arr[:n_keep].tolist(),
            "adj_close": price_arr[:n_keep],
            "turn": turn_arr[:n_keep],
        },
        schema={
            "date": pl.Date,
            "code": pl.Utf8,
            "adj_close": pl.Float64,
            "turn": pl.Float64,
        },
    ).sort(["code", "date"])
    data_range = f"{dates[0].isoformat()}..{dates[-1].isoformat()} (synthetic)"
    return df, data_range


def build_benchmark_dataset(
    n_rows: int,
    daily_parquet: Path | None = None,
    seed: int = 42,
) -> tuple[pl.DataFrame, str]:
    """Load and cleanly tile processed A-share daily data (train+val only) or synthesize."""
    import polars as pl

    if n_rows < 100:
        raise ValueError(f"--rows must be >= 100, got {n_rows}")

    target_path = (
        daily_parquet
        if daily_parquet is not None
        else (PROJECT_ROOT / "data" / "processed" / "ashare" / "daily.parquet")
    )

    if target_path.exists():
        try:
            data_cfg = load_yaml("data")
            val_end = dt.date.fromisoformat(str(data_cfg["splits"]["val_end"]))
        except Exception:
            val_end = None

        raw = pl.read_parquet(target_path, columns=["date", "code", "adj_close", "turn"])
        if val_end is not None:
            raw = raw.filter(pl.col("date") <= val_end)
        raw = raw.filter(
            pl.col("date").is_not_null()
            & pl.col("code").is_not_null()
            & pl.col("adj_close").is_finite()
            & (pl.col("adj_close") > 0.0)
            & pl.col("turn").is_finite()
            & (pl.col("turn") >= 0.0)
        ).sort(["code", "date"])

        if raw.height >= 100:
            d_min = raw["date"].min()
            d_max = raw["date"].max()
            base_h = raw.height
            if base_h >= n_rows:
                # Keep full stock time series up to exact n_rows
                out = raw.head(n_rows).sort(["code", "date"])
                dr = f"{d_min}..{d_max} (ashare_processed)"
                return out, dr

            n_tiles = int(math.ceil(n_rows / float(base_h)))
            tiles: list[pl.DataFrame] = []
            for k in range(n_tiles):
                if k == 0:
                    tiles.append(raw)
                else:
                    tiles.append(
                        raw.with_columns(
                            (pl.col("code") + pl.lit(f"_t{k}")).alias("code")
                        )
                    )
            tiled = pl.concat(tiles, how="vertical").head(n_rows).sort(["code", "date"])
            dr = f"{d_min}..{d_max} (ashare_tiled_x{n_tiles})"
            return tiled, dr

    return _generate_synthetic_panel(n_rows=n_rows, seed=seed)


def compute_features_polars(df: pl.DataFrame) -> pl.DataFrame:
    """Compute rolling 20d return/volatility/turnover + per-date MAD winsorize & z-score in Polars."""
    import polars as pl

    work = df.sort(["code", "date"])
    prev1 = pl.col("adj_close").shift(1).over("code")
    prev20 = pl.col("adj_close").shift(20).over("code")

    work = (
        work.with_columns(
            (pl.col("adj_close") / prev1 - 1.0).alias("_ret_1d"),
            (pl.col("adj_close") / prev20 - 1.0).alias("ret_20d"),
            pl.col("turn")
            .rolling_mean(window_size=20, min_samples=20)
            .over("code")
            .alias("turn_20d"),
        )
        .with_columns(
            pl.col("_ret_1d")
            .rolling_std(window_size=20, min_samples=20, ddof=1)
            .over("code")
            .alias("vol_20d")
        )
        .drop("_ret_1d")
    )

    # Per-date MAD winsorization (strictly over("date"))
    wins_exprs: list[pl.Expr] = []
    for c in FEATURE_COLS:
        col = pl.col(c)
        med = col.median().over("date")
        mad = (col - med).abs().median().over("date")
        hw = mad * (_MAD_SCALE * _WINSORIZE_K)
        wins = (
            pl.when(col.is_null() | col.is_nan())
            .then(None)
            .when(mad.is_not_null() & (mad > _EPS))
            .then(col.clip(lower_bound=med - hw, upper_bound=med + hw))
            .otherwise(col)
            .alias(c)
        )
        wins_exprs.append(wins)
    work = work.with_columns(wins_exprs)

    # Per-date cross-sectional z-score (ddof=1)
    z_exprs: list[pl.Expr] = []
    for c in FEATURE_COLS:
        col = pl.col(c)
        mu = col.mean().over("date")
        sd = col.std(ddof=1).over("date")
        z = (
            pl.when(col.is_null() | col.is_nan())
            .then(None)
            .when(sd.is_not_null() & (sd > _EPS))
            .then((col - mu) / sd)
            .otherwise(0.0)
            .cast(pl.Float64)
            .alias(c)
        )
        z_exprs.append(z)

    return work.with_columns(z_exprs).sort(["date", "code"])


def compute_features_pandas(pdf: pd.DataFrame) -> pd.DataFrame:
    """Compute identical rolling 20d return/volatility/turnover + MAD winsorize & z-score in Pandas."""
    work = pdf.sort_values(["code", "date"], kind="mergesort").reset_index(drop=True)
    g_code = work.groupby("code", sort=False)

    work["_ret_1d"] = work["adj_close"] / g_code["adj_close"].shift(1) - 1.0
    work["ret_20d"] = work["adj_close"] / g_code["adj_close"].shift(20) - 1.0
    work["vol_20d"] = (
        work.groupby("code", sort=False)["_ret_1d"]
        .rolling(20, min_periods=20)
        .std(ddof=1)
        .reset_index(level=0, drop=True)
    )
    work["turn_20d"] = (
        work.groupby("code", sort=False)["turn"]
        .rolling(20, min_periods=20)
        .mean()
        .reset_index(level=0, drop=True)
    )
    work.drop(columns=["_ret_1d"], inplace=True)

    for c in FEATURE_COLS:
        s = work[c].to_numpy(dtype=np.float64, copy=True)
        work[c] = s
        med = work.groupby("date", sort=False)[c].transform("median")
        work["_abs_dev"] = (work[c] - med).abs()
        mad = work.groupby("date", sort=False)["_abs_dev"].transform("median")
        hw = mad * (_MAD_SCALE * _WINSORIZE_K)
        lo = med - hw
        hi = med + hw
        mask_clip = mad.notna() & (mad > _EPS)
        clipped = work[c].where(~mask_clip, work[c].clip(lower=lo, upper=hi))
        work[c] = clipped

        mu = work.groupby("date", sort=False)[c].transform("mean")
        sd = work.groupby("date", sort=False)[c].transform("std")
        c_arr = clipped.to_numpy(dtype=np.float64, copy=False)
        mu_arr = mu.to_numpy(dtype=np.float64, copy=False)
        sd_arr = sd.to_numpy(dtype=np.float64, copy=False)
        valid_sd = np.isfinite(sd_arr) & (sd_arr > _EPS)
        z_arr = np.where(
            np.isnan(c_arr),
            np.nan,
            np.where(valid_sd, (c_arr - mu_arr) / np.where(valid_sd, sd_arr, 1.0), 0.0),
        )
        work[c] = z_arr

    work.drop(columns=["_abs_dev"], inplace=True)
    return work.sort_values(["date", "code"], kind="mergesort").reset_index(drop=True)


def _run_worker(
    backend: str,
    input_parquet: Path,
    repeats: int,
    result_json: Path,
    val_slice_parquet: Path,
) -> None:
    """Isolated child-process worker executing one backend and recording timings & validation slice."""
    times: list[float] = []
    proc = psutil.Process()
    local_peak_rss = float(proc.memory_info().rss)

    if backend == "polars":
        import polars as pl

        base_df = pl.read_parquet(input_parquet)
        out_df: pl.DataFrame | None = None
        for _ in range(repeats):
            t0 = time.perf_counter()
            out_df = compute_features_polars(base_df)
            elapsed = time.perf_counter() - t0
            times.append(float(elapsed))
            local_peak_rss = max(local_peak_rss, float(proc.memory_info().rss))
        assert out_df is not None
        # Export shared validation slice (tail rows after rolling warm-up)
        n_val = min(5000, out_df.height)
        val_df = out_df.tail(n_val).select(["date", "code", *FEATURE_COLS])
        val_df.write_parquet(val_slice_parquet)
    elif backend == "pandas":
        import pandas as pd

        base_pdf = pd.read_parquet(input_parquet)
        out_pdf: pd.DataFrame | None = None
        for _ in range(repeats):
            t0 = time.perf_counter()
            out_pdf = compute_features_pandas(base_pdf.copy())
            elapsed = time.perf_counter() - t0
            times.append(float(elapsed))
            local_peak_rss = max(local_peak_rss, float(proc.memory_info().rss))
        assert out_pdf is not None
        n_val = min(5000, len(out_pdf))
        val_pdf = out_pdf.tail(n_val)[["date", "code", *FEATURE_COLS]].copy()
        val_pdf.to_parquet(val_slice_parquet, index=False)
    else:
        raise ValueError(f"Unsupported backend: {backend}")

    payload = {
        "backend": backend,
        "times_sec": times,
        "median_sec": float(np.median(times)),
        "worker_peak_rss_mb": float(local_peak_rss / (1024.0 * 1024.0)),
    }
    result_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _run_isolated_backend(
    backend: str,
    input_parquet: Path,
    repeats: int,
    work_dir: Path,
) -> tuple[dict[str, Any], float, Path]:
    """Launch backend in an isolated child subprocess and poll true OS peak RSS via psutil."""
    result_json = work_dir / f"{backend}_result.json"
    val_slice_parquet = work_dir / f"{backend}_val_slice.parquet"

    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--_worker",
        backend,
        "--_input",
        str(input_parquet),
        "--_repeats",
        str(repeats),
        "--_result",
        str(result_json),
        "--_val-slice",
        str(val_slice_parquet),
    ]

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    peak_rss_bytes = 0
    stop_event = threading.Event()

    def _poll_rss() -> None:
        nonlocal peak_rss_bytes
        try:
            ps_proc = psutil.Process(proc.pid)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            return
        while not stop_event.is_set():
            try:
                rss = int(ps_proc.memory_info().rss)
                for child in ps_proc.children(recursive=True):
                    try:
                        rss += int(child.memory_info().rss)
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass
                if rss > peak_rss_bytes:
                    peak_rss_bytes = rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                break
            time.sleep(0.005)

    poller = threading.Thread(target=_poll_rss, daemon=True)
    poller.start()
    stdout, stderr = proc.communicate()
    stop_event.set()
    poller.join(timeout=2.0)

    if proc.returncode != 0:
        raise RuntimeError(
            f"Benchmark worker '{backend}' failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{stdout}\nSTDERR:\n{stderr}"
        )

    res = json.loads(result_json.read_text(encoding="utf-8"))
    polled_mb = float(peak_rss_bytes / (1024.0 * 1024.0))
    peak_rss_mb = max(polled_mb, float(res.get("worker_peak_rss_mb", 0.0)))
    return res, peak_rss_mb, val_slice_parquet


def verify_parity(polars_slice_path: Path, pandas_slice_path: Path) -> float:
    """Assert numerical parity (`max_abs_diff < 1e-5`) between Polars and Pandas slices."""
    import polars as pl

    pl_df = pl.read_parquet(polars_slice_path).with_columns(pl.col("date").cast(pl.Date)).sort(
        ["date", "code"]
    )
    pd_df = pl.read_parquet(pandas_slice_path).with_columns(pl.col("date").cast(pl.Date)).sort(
        ["date", "code"]
    )

    if pl_df.height != pd_df.height:
        raise AssertionError(f"Parity slice height mismatch: {pl_df.height} vs {pd_df.height}")

    max_diff = 0.0
    for c in FEATURE_COLS:
        a = pl_df[c].cast(pl.Float64).fill_null(float("nan")).to_numpy()
        b = pd_df[c].cast(pl.Float64).fill_null(float("nan")).to_numpy()
        a_fin = np.isfinite(a)
        b_fin = np.isfinite(b)
        if not np.array_equal(a_fin, b_fin):
            n_mismatch = int(np.sum(a_fin != b_fin))
            raise AssertionError(
                f"Parity NaN/null mask mismatch on column '{c}': {n_mismatch} rows differ."
            )
        if np.any(a_fin):
            diff = float(np.max(np.abs(a[a_fin] - b[b_fin])))
            if diff > max_diff:
                max_diff = diff

    if max_diff >= 1e-5:
        raise AssertionError(f"Numerical parity failed: max_abs_diff={max_diff:.3e} >= 1e-5")
    return max_diff


def run_benchmark(
    n_rows: int = 2_000_000,
    repeats: int | None = None,
    output_path: Path | str = "reports/bench_polars_vs_pandas.json",
    daily_parquet: Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Run full isolated Polars vs Pandas benchmark and write JSON report."""
    n_rep = _default_repeats() if repeats is None else int(repeats)
    if n_rep < 1:
        raise ValueError(f"repeats must be >= 1, got {n_rep}")

    df, data_range = build_benchmark_dataset(
        n_rows=int(n_rows),
        daily_parquet=daily_parquet,
        seed=int(seed),
    )

    with tempfile.TemporaryDirectory(prefix="alphalob_bench_pp_") as tmp:
        work_dir = Path(tmp)
        input_parquet = work_dir / "input.parquet"
        df.write_parquet(input_parquet)

        pl_res, pl_peak_rss_mb, pl_slice = _run_isolated_backend(
            "polars", input_parquet, n_rep, work_dir
        )
        pd_res, pd_peak_rss_mb, pd_slice = _run_isolated_backend(
            "pandas", input_parquet, n_rep, work_dir
        )
        parity_max_abs_diff = verify_parity(pl_slice, pd_slice)

    pl_sec = float(pl_res["median_sec"])
    pd_sec = float(pd_res["median_sec"])
    speedup = float(pd_sec / max(pl_sec, 1e-9))
    rss_red_pct = float(
        (pd_peak_rss_mb - pl_peak_rss_mb) / max(pd_peak_rss_mb, 1e-9) * 100.0
    )

    report: dict[str, Any] = {
        "speedup_median": speedup,
        "polars_sec_median": pl_sec,
        "pandas_sec_median": pd_sec,
        "polars_peak_rss_mb": pl_peak_rss_mb,
        "pandas_peak_rss_mb": pd_peak_rss_mb,
        "peak_rss_reduction_pct": rss_red_pct,
        "n_rows": int(df.height),
        "repeats": n_rep,
        "parity_max_abs_diff": float(parity_max_abs_diff),
        "polars_times_sec": pl_res["times_sec"],
        "pandas_times_sec": pd_res["times_sec"],
        "git_commit": get_git_commit(),
        "config_hash": compute_config_hash(),
        "data_range": data_range,
    }

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark Polars vs Pandas speed and true psutil peak RSS."
    )
    parser.add_argument("--rows", type=int, default=2_000_000, help="Panel row count.")
    parser.add_argument(
        "--repeats",
        type=int,
        default=_default_repeats(),
        help="Timing repeats per backend.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(PROJECT_ROOT / "reports" / "bench_polars_vs_pandas.json"),
        help="Output JSON report path.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    # Internal isolated worker flags
    parser.add_argument("--_worker", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_input", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_repeats", type=int, default=1, help=argparse.SUPPRESS)
    parser.add_argument("--_result", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_val-slice", type=str, default=None, help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args._worker is not None:
        _run_worker(
            backend=args._worker,
            input_parquet=Path(args._input),
            repeats=int(args._repeats),
            result_json=Path(args._result),
            val_slice_parquet=Path(args._val_slice),
        )
        return

    report = run_benchmark(
        n_rows=args.rows,
        repeats=args.repeats,
        output_path=args.output,
        seed=args.seed,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

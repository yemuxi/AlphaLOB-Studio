"""A-share dataset processing, point-in-time universe builder, cross-check, and split loader.

Enforces:
- Strict point-in-time historical constituent expansion (`query_date <= date`, zero backward leakage).
- Canonical Polars schemas from `alphalob/schema.py`.
- Test-period lock in `load_ashare_split` (`split == 'test'` requires `allow_test=True`).
"""

from __future__ import annotations

import datetime as dt
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from alphalob.config import PROJECT_ROOT, compute_config_hash, get_git_commit, load_yaml
from alphalob.data.clean import (
    _empty_from_schema,
    _to_date_expr,
    _to_float_expr,
    clean_ashare_daily,
    clean_ashare_min5,
)
from alphalob.schema import (
    ASHARE_DAILY_SCHEMA,
    ASHARE_MIN5_SCHEMA,
    ASHARE_UNIVERSE_SCHEMA,
    cast_polars_schema,
    validate_polars_schema,
)


def _read_parquet_dir(directory: Path) -> pl.DataFrame | None:
    """Read and vertically concatenate all non-empty parquet files in `directory`."""
    if not directory.exists() or not directory.is_dir():
        return None
    files = sorted(directory.glob("*.parquet"))
    if not files:
        return None
    frames: list[pl.DataFrame] = []
    for p in files:
        df = pl.read_parquet(p)
        if df.height > 0:
            frames.append(df)
    if not frames:
        return None
    return pl.concat(frames, how="vertical_relaxed")


def _normalize_code_6(expr: pl.Expr) -> pl.Expr:
    """Normalize stock code ('sh.600000' or '600000') to 6-digit bare symbol."""
    return expr.cast(pl.Utf8).str.strip_chars().str.replace(r"^(sh|sz|bj)\.", "")


def build_universe(
    constituents_df: pl.DataFrame,
    daily_df: pl.DataFrame,
) -> pl.DataFrame:
    """Build strictly causal point-in-time CSI300/CSI500/CSI800 universe table.

    For each trading date `d` present in `daily_df`, selects the latest constituent
    snapshot with `query_date <= d` (never looking ahead to future snapshots; dates
    strictly preceding the first snapshot have `in_hs300=False`, `in_zz500=False`,
    `bench_weight=0.0`).

    `bench_weight` is float-market-cap weighted across active CSI800 (`in_hs300 | in_zz500`)
    constituents on date `d`, normalized to sum to 1.0 per date, with equal-weight
    fallback when `float_mktcap` is unavailable or non-positive on that date.
    """
    if daily_df.height == 0:
        empty = _empty_from_schema(ASHARE_UNIVERSE_SCHEMA)
        validate_polars_schema(empty, ASHARE_UNIVERSE_SCHEMA)
        return empty

    base_cols = [
        _to_date_expr("date", daily_df.schema["date"]).alias("date"),
        pl.col("code").cast(pl.Utf8).str.strip_chars().alias("code"),
    ]
    if "float_mktcap" in daily_df.columns:
        base_cols.append(
            _to_float_expr("float_mktcap", daily_df.schema["float_mktcap"]).alias("float_mktcap")
        )
    else:
        base_cols.append(pl.lit(None, dtype=pl.Float64).alias("float_mktcap"))

    base = (
        daily_df.select(base_cols)
        .filter(pl.col("date").is_not_null() & pl.col("code").is_not_null())
        .sort(["date", "code"])
        .unique(subset=["date", "code"], keep="last")
        .sort(["date", "code"])
    )

    if constituents_df.height == 0:
        out = base.select(
            pl.col("date"),
            pl.col("code"),
            pl.lit(False, dtype=pl.Boolean).alias("in_hs300"),
            pl.lit(False, dtype=pl.Boolean).alias("in_zz500"),
            pl.lit(0.0, dtype=pl.Float64).alias("bench_weight"),
        )
        out = cast_polars_schema(out, ASHARE_UNIVERSE_SCHEMA, select_only=True).sort(
            ["date", "code"]
        )
        validate_polars_schema(out, ASHARE_UNIVERSE_SCHEMA)
        return out

    snap_col = (
        "query_date"
        if "query_date" in constituents_df.columns
        else ("updateDate" if "updateDate" in constituents_df.columns else "date")
    )
    const_clean = (
        constituents_df.select(
            _to_date_expr(snap_col, constituents_df.schema[snap_col]).alias("_snap_date"),
            pl.col("code").cast(pl.Utf8).str.strip_chars().alias("code"),
            pl.col("index_name")
            .cast(pl.Utf8)
            .str.strip_chars()
            .str.to_lowercase()
            .alias("_index_name"),
        )
        .filter(
            pl.col("_snap_date").is_not_null()
            & pl.col("code").is_not_null()
            & pl.col("_index_name").is_not_null()
        )
        .unique(subset=["_snap_date", "_index_name", "code"])
    )

    trading_dates = base.select("date").unique().sort("date")

    def _expand_index(index_key: str, flag_col: str) -> pl.DataFrame:
        sub = const_clean.filter(pl.col("_index_name") == index_key).select(
            "_snap_date", "code"
        )
        if sub.height == 0:
            return pl.DataFrame(
                {
                    "date": pl.Series("date", [], dtype=pl.Date),
                    "code": pl.Series("code", [], dtype=pl.Utf8),
                    flag_col: pl.Series(flag_col, [], dtype=pl.Boolean),
                }
            )
        snap_dates = sub.select("_snap_date").unique().sort("_snap_date")
        date_to_snap = trading_dates.join_asof(
            snap_dates,
            left_on="date",
            right_on="_snap_date",
            strategy="backward",
        ).filter(pl.col("_snap_date").is_not_null())
        if date_to_snap.height == 0:
            return pl.DataFrame(
                {
                    "date": pl.Series("date", [], dtype=pl.Date),
                    "code": pl.Series("code", [], dtype=pl.Utf8),
                    flag_col: pl.Series(flag_col, [], dtype=pl.Boolean),
                }
            )
        return (
            date_to_snap.join(sub, on="_snap_date", how="inner")
            .select(
                pl.col("date"),
                pl.col("code"),
                pl.lit(True, dtype=pl.Boolean).alias(flag_col),
            )
            .unique(subset=["date", "code"])
        )

    hs300_mem = _expand_index("hs300", "in_hs300")
    zz500_mem = _expand_index("zz500", "in_zz500")

    merged = (
        base.join(hs300_mem, on=["date", "code"], how="left")
        .join(zz500_mem, on=["date", "code"], how="left")
        .with_columns(
            pl.col("in_hs300").fill_null(False),
            pl.col("in_zz500").fill_null(False),
        )
    )

    active = pl.col("in_hs300") | pl.col("in_zz500")
    pos_mcap = (
        pl.when(
            active
            & pl.col("float_mktcap").is_not_null()
            & pl.col("float_mktcap").is_finite()
            & (pl.col("float_mktcap") > 0.0)
        )
        .then(pl.col("float_mktcap"))
        .otherwise(0.0)
    )

    merged = (
        merged.with_columns(
            active.alias("_active"),
            pos_mcap.alias("_pos_mcap"),
        )
        .with_columns(
            pl.col("_pos_mcap").sum().over("date").alias("_sum_mcap"),
            pl.col("_active").cast(pl.Float64).sum().over("date").alias("_n_active"),
        )
        .with_columns(
            pl.when(~pl.col("_active"))
            .then(0.0)
            .when(pl.col("_sum_mcap") > 0.0)
            .then(pl.col("_pos_mcap") / pl.col("_sum_mcap"))
            .when(pl.col("_n_active") > 0.0)
            .then(1.0 / pl.col("_n_active"))
            .otherwise(0.0)
            .cast(pl.Float64)
            .alias("bench_weight")
        )
    )

    out = cast_polars_schema(merged, ASHARE_UNIVERSE_SCHEMA, select_only=True).sort(
        ["date", "code"]
    )
    validate_polars_schema(out, ASHARE_UNIVERSE_SCHEMA)
    return out


def _extract_cleaning_cfg(cfg: dict[str, Any] | None) -> dict[str, Any]:
    if cfg is None:
        return load_yaml("data").get("ashare", {}).get("cleaning", {})
    if "ashare" in cfg and isinstance(cfg["ashare"], dict):
        return cfg["ashare"].get("cleaning", {})
    if "cleaning" in cfg and isinstance(cfg["cleaning"], dict):
        return cfg["cleaning"]
    return cfg


def process_ashare_dataset(
    raw_dir: Path | str,
    processed_dir: Path | str,
    cfg: dict[str, Any] | None = None,
    report_path: Path | str | None = None,
) -> dict[str, Any]:
    """Process raw BaoStock A-share parquets into cleaned datasets and quality report.

    Reads:
    - `raw_dir/daily/*.parquet`
    - `raw_dir/adjust/*.parquet` (optional)
    - `raw_dir/industry.parquet` (optional)
    - `raw_dir/constituents.parquet` (optional)
    - `raw_dir/min5/*.parquet` (optional)

    Writes:
    - `processed_dir/daily.parquet`
    - `processed_dir/universe.parquet`
    - `processed_dir/min5/YYYY-MM.parquet` (when raw min5 data exists)
    - `report_path` (defaults to `reports/data_quality.json`)
    """
    raw_path = Path(raw_dir)
    proc_path = Path(processed_dir)
    proc_path.mkdir(parents=True, exist_ok=True)
    cleaning_cfg = _extract_cleaning_cfg(cfg)

    raw_daily = _read_parquet_dir(raw_path / "daily")
    if raw_daily is None:
        raw_daily = pl.DataFrame()
    raw_adj = _read_parquet_dir(raw_path / "adjust")

    industry_path = raw_path / "industry.parquet"
    industry_df = pl.read_parquet(industry_path) if industry_path.exists() else None

    daily_clean, daily_stats = clean_ashare_daily(
        raw_daily=raw_daily,
        raw_adj=raw_adj,
        industry_df=industry_df,
        cleaning_cfg=cleaning_cfg,
    )
    daily_clean.write_parquet(proc_path / "daily.parquet")

    const_path = raw_path / "constituents.parquet"
    if const_path.exists():
        constituents_df = pl.read_parquet(const_path)
    else:
        constituents_df = pl.DataFrame()
    universe_df = build_universe(constituents_df, daily_clean)
    universe_df.write_parquet(proc_path / "universe.parquet")

    active_univ = universe_df.filter(pl.col("in_hs300") | pl.col("in_zz500"))
    universe_stats: dict[str, Any] = {
        "n_rows": universe_df.height,
        "n_dates": int(universe_df["date"].n_unique()) if universe_df.height > 0 else 0,
        "n_active_rows": active_univ.height,
        "hs300_rows": int(universe_df["in_hs300"].sum()) if universe_df.height > 0 else 0,
        "zz500_rows": int(universe_df["in_zz500"].sum()) if universe_df.height > 0 else 0,
    }

    # Optional 5-min cleaning & month partitioning
    min5_dir = raw_path / "min5"
    min5_stats: dict[str, Any] = {
        "n_rows": 0,
        "n_stocks": 0,
        "date_min": None,
        "date_max": None,
        "anomaly_count": 0,
        "anomaly_rate": 0.0,
        "n_month_files": 0,
    }
    if min5_dir.exists() and min5_dir.is_dir():
        min5_files = sorted(min5_dir.glob("*.parquet"))
        month_buckets: dict[str, list[pl.DataFrame]] = defaultdict(list)
        all_min5_codes: set[str] = set()
        for p in min5_files:
            raw_m = pl.read_parquet(p)
            if raw_m.height == 0:
                continue
            cleaned_m, _ = clean_ashare_min5(raw_m, cleaning_cfg=cleaning_cfg)
            if cleaned_m.height == 0:
                continue
            all_min5_codes.update(cleaned_m["code"].unique().to_list())
            with_ym = cleaned_m.with_columns(
                pl.col("date").dt.strftime("%Y-%m").alias("_ym")
            )
            for part in with_ym.partition_by("_ym", maintain_order=False):
                ym = str(part["_ym"][0])
                month_buckets[ym].append(part.drop("_ym"))

        if month_buckets:
            out_min5_dir = proc_path / "min5"
            out_min5_dir.mkdir(parents=True, exist_ok=True)
            total_rows = 0
            total_anom = 0
            min_date: dt.date | None = None
            max_date: dt.date | None = None
            for ym in sorted(month_buckets):
                m_df = (
                    pl.concat(month_buckets[ym], how="vertical")
                    .unique(subset=["code", "datetime"], keep="last")
                    .sort(["datetime", "code"])
                )
                m_df = cast_polars_schema(m_df, ASHARE_MIN5_SCHEMA, select_only=True)
                validate_polars_schema(m_df, ASHARE_MIN5_SCHEMA)
                m_df.write_parquet(out_min5_dir / f"{ym}.parquet")

                total_rows += m_df.height
                total_anom += int(m_df["is_anomaly"].sum())  # type: ignore[arg-type]
                cur_min = m_df["date"].min()
                cur_max = m_df["date"].max()
                if isinstance(cur_min, dt.date):
                    min_date = cur_min if min_date is None else min(min_date, cur_min)
                if isinstance(cur_max, dt.date):
                    max_date = cur_max if max_date is None else max(max_date, cur_max)

            min5_stats = {
                "n_rows": total_rows,
                "n_stocks": len(all_min5_codes),
                "date_min": min_date.isoformat() if min_date is not None else None,
                "date_max": max_date.isoformat() if max_date is not None else None,
                "anomaly_count": total_anom,
                "anomaly_rate": (total_anom / total_rows if total_rows > 0 else 0.0),
                "n_month_files": len(month_buckets),
            }

    quality_report: dict[str, Any] = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "git_commit": get_git_commit(),
        "config_hash": compute_config_hash(),
        "raw_dir": str(raw_path),
        "processed_dir": str(proc_path),
        "daily": daily_stats,
        "universe": universe_stats,
        "min5": min5_stats,
    }

    rep_path = (
        Path(report_path)
        if report_path is not None
        else (PROJECT_ROOT / "reports" / "data_quality.json")
    )
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(
        json.dumps(quality_report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return quality_report


def compare_close_series(
    bs_df: pl.DataFrame,
    ak_df: pl.DataFrame,
    max_rel_diff: float = 0.001,
) -> dict[str, Any]:
    """Compare BaoStock unadjusted close against AKShare unadjusted close on `(date, code)`.

    Accepts either `sh.600000` or `600000` codes and either English (`date`, `close`)
    or AKShare Chinese (`日期`, `收盘`) column names.
    """
    if bs_df.height == 0 or ak_df.height == 0:
        return {
            "n_compared": 0,
            "n_pass": 0,
            "pass_ratio": 0.0,
            "max_observed_rel_diff": None,
            "median_rel_diff": None,
        }

    bs_date_col = "date" if "date" in bs_df.columns else "日期"
    bs_close_col = "close" if "close" in bs_df.columns else "收盘"
    ak_date_col = "date" if "date" in ak_df.columns else "日期"
    ak_close_col = "close" if "close" in ak_df.columns else "收盘"

    bs_norm = (
        bs_df.select(
            _to_date_expr(bs_date_col, bs_df.schema[bs_date_col]).alias("date"),
            _normalize_code_6(pl.col("code")).alias("_code6"),
            _to_float_expr(bs_close_col, bs_df.schema[bs_close_col]).alias("_bs_close"),
        )
        .filter(
            pl.col("date").is_not_null()
            & pl.col("_code6").is_not_null()
            & pl.col("_bs_close").is_not_null()
            & pl.col("_bs_close").is_finite()
            & (pl.col("_bs_close") > 0.0)
        )
        .unique(subset=["date", "_code6"], keep="last")
    )

    ak_norm = (
        ak_df.select(
            _to_date_expr(ak_date_col, ak_df.schema[ak_date_col]).alias("date"),
            _normalize_code_6(pl.col("code")).alias("_code6"),
            _to_float_expr(ak_close_col, ak_df.schema[ak_close_col]).alias("_ak_close"),
        )
        .filter(
            pl.col("date").is_not_null()
            & pl.col("_code6").is_not_null()
            & pl.col("_ak_close").is_not_null()
            & pl.col("_ak_close").is_finite()
            & (pl.col("_ak_close") > 0.0)
        )
        .unique(subset=["date", "_code6"], keep="last")
    )

    joined = bs_norm.join(ak_norm, on=["date", "_code6"], how="inner").with_columns(
        ((pl.col("_bs_close") - pl.col("_ak_close")).abs() / pl.col("_bs_close")).alias(
            "_rel_diff"
        )
    )

    n_compared = joined.height
    if n_compared == 0:
        return {
            "n_compared": 0,
            "n_pass": 0,
            "pass_ratio": 0.0,
            "max_observed_rel_diff": None,
            "median_rel_diff": None,
        }

    n_pass = int((joined["_rel_diff"] <= float(max_rel_diff)).sum())  # type: ignore[arg-type]
    max_obs = float(joined["_rel_diff"].max())  # type: ignore[arg-type]
    med_obs = float(joined["_rel_diff"].median())  # type: ignore[arg-type]

    return {
        "n_compared": n_compared,
        "n_pass": n_pass,
        "pass_ratio": float(n_pass / n_compared),
        "max_observed_rel_diff": max_obs,
        "median_rel_diff": med_obs,
    }


def cross_check_with_akshare(
    daily_df: pl.DataFrame,
    sample_size: int = 30,
    max_rel_diff: float = 0.001,
    seed: int = 42,
) -> dict[str, Any]:
    """Deterministically sample stocks and cross-check unadjusted close against AKShare.

    Gracefully returns `status="offline_skipped"` on network/import failures instead
    of crashing offline test suites.
    """
    if daily_df.height == 0:
        return {
            "status": "offline_skipped",
            "reason": "empty_daily_df",
            "n_compared": 0,
            "n_pass": 0,
            "pass_ratio": 0.0,
            "max_observed_rel_diff": None,
            "median_rel_diff": None,
            "sample_codes": [],
        }

    work = daily_df.select(
        _to_date_expr("date", daily_df.schema["date"]).alias("date"),
        pl.col("code").cast(pl.Utf8).alias("code"),
        _to_float_expr("close", daily_df.schema["close"]).alias("close"),
    ).filter(pl.col("date").is_not_null() & pl.col("code").is_not_null())

    codes = sorted(work["code"].unique().to_list())
    rng = np.random.default_rng(int(seed))
    k = min(int(sample_size), len(codes))
    sample_codes = sorted(rng.choice(codes, size=k, replace=False).tolist())

    d_min = work["date"].min()
    d_max = work["date"].max()
    start_str = d_min.strftime("%Y%m%d") if isinstance(d_min, dt.date) else "20150101"
    end_str = d_max.strftime("%Y%m%d") if isinstance(d_max, dt.date) else "20251231"

    try:
        import akshare as ak
    except Exception as exc:
        return {
            "status": "offline_skipped",
            "reason": f"akshare_import_failed: {exc}",
            "n_compared": 0,
            "n_pass": 0,
            "pass_ratio": 0.0,
            "max_observed_rel_diff": None,
            "median_rel_diff": None,
            "sample_codes": sample_codes,
        }

    ak_frames: list[pl.DataFrame] = []
    n_failed = 0
    last_error = ""
    for full_code in sample_codes:
        code6 = full_code.split(".")[-1]
        try:
            pdf = ak.stock_zh_a_hist(
                symbol=code6,
                period="daily",
                start_date=start_str,
                end_date=end_str,
                adjust="",
            )
            if pdf is None or len(pdf) == 0:
                n_failed += 1
                continue
            pl_df = pl.from_pandas(pdf).with_columns(pl.lit(full_code).alias("code"))
            ak_frames.append(pl_df)
        except Exception as exc:
            n_failed += 1
            last_error = str(exc)

    if not ak_frames:
        return {
            "status": "offline_skipped",
            "reason": last_error or "no_akshare_data_returned",
            "n_compared": 0,
            "n_pass": 0,
            "pass_ratio": 0.0,
            "max_observed_rel_diff": None,
            "median_rel_diff": None,
            "sample_codes": sample_codes,
            "n_stocks_fetched": 0,
            "n_stocks_failed": n_failed,
        }

    ak_all = pl.concat(ak_frames, how="vertical_relaxed")
    bs_sub = work.filter(pl.col("code").is_in(sample_codes))
    stats = compare_close_series(bs_sub, ak_all, max_rel_diff=max_rel_diff)
    return {
        "status": "ok",
        "sample_codes": sample_codes,
        "n_stocks_fetched": len(ak_frames),
        "n_stocks_failed": n_failed,
        **stats,
    }


def load_ashare_split(
    processed_dir: Path | str,
    split: str = "train",
    allow_test: bool = False,
) -> pl.DataFrame:
    """Load an A-share daily split while strictly enforcing the test-period lock.

    Raises:
    - `ValueError`: if `split` is not one of `'train'`, `'val'`, `'test'`.
    - `PermissionError`: if `split == 'test'` and `allow_test` is False.
    - `FileNotFoundError`: if `processed_dir/daily.parquet` does not exist.
    """
    valid_splits = ("train", "val", "test")
    if split not in valid_splits:
        raise ValueError(f"Invalid split '{split}'. Expected one of {valid_splits}.")
    if split == "test" and not allow_test:
        raise PermissionError(
            "Test split is locked to prevent OOS leakage. "
            "Set allow_test=True only in scripts/final_eval.py."
        )

    splits_cfg = load_yaml("data")["splits"]
    start_date = dt.date.fromisoformat(str(splits_cfg[f"{split}_start"]))
    end_date = dt.date.fromisoformat(str(splits_cfg[f"{split}_end"]))

    daily_path = Path(processed_dir) / "daily.parquet"
    if not daily_path.exists():
        raise FileNotFoundError(f"Processed daily parquet not found: {daily_path}")

    df = pl.read_parquet(daily_path)
    if df.height > 0:
        validate_polars_schema(df, ASHARE_DAILY_SCHEMA)
    return df.filter(
        (pl.col("date") >= start_date) & (pl.col("date") <= end_date)
    ).sort(["date", "code"])

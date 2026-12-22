"""Resumable BaoStock A-share downloader (daily + 5-min + historical constituents + industry).

Fixed network script: intended to be run outside the sandbox with user approval.
Supports incremental resume (skips existing per-stock parquet files).
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import socket
import sys
import time
from pathlib import Path

import baostock as bs
import numpy as np
import polars as pl

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from alphalob.config import load_yaml


def setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("download_ashare")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def rs_to_polars(rs) -> pl.DataFrame:
    if rs.error_code != "0":
        raise ConnectionError(f"BaoStock query error {rs.error_code}: {rs.error_msg}")
    rows = []
    while rs.next():
        rows.append(rs.get_row_data())
    if not rows:
        return pl.DataFrame({c: [] for c in rs.fields})
    return pl.DataFrame(rows, schema=rs.fields, orient="row")


def relogin_baostock(logger: logging.Logger, max_retries: int = 20) -> None:
    backoffs = [5.0, 15.0, 30.0, 60.0, 60.0, 60.0]
    last_err = ""
    for idx in range(max_retries):
        try:
            bs.logout()
        except Exception:
            pass
        wait_s = backoffs[min(idx, len(backoffs) - 1)]
        logger.info("Sleeping %.0fs before BaoStock login (attempt %d/%d) ...", wait_s, idx + 1, max_retries)
        time.sleep(wait_s)
        try:
            lg = bs.login()
            if lg.error_code == "0":
                logger.info("Logged in to BaoStock successfully.")
                return
            last_err = f"{lg.error_code}: {lg.error_msg}"
        except Exception as exc:
            last_err = str(exc)
        logger.warning("BaoStock login attempt %d/%d failed: %s", idx + 1, max_retries, last_err)
    raise RuntimeError(f"BaoStock login failed after {max_retries} attempts: {last_err}")


def is_valid_nonempty_parquet(path: Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        return pl.scan_parquet(path).select(pl.len()).collect().item() > 0
    except Exception:
        return False


def generate_rebalance_dates(start_str: str, end_str: str, freq_months: int = 6) -> list[str]:
    start = dt.date.fromisoformat(start_str)
    end = min(dt.date.fromisoformat(end_str), dt.date.today())
    dates = []
    y, m = start.year, start.month
    while True:
        d = dt.date(y, m, 15)
        if d > end:
            break
        if d >= start:
            dates.append(d.isoformat())
        m += freq_months
        while m > 12:
            m -= 12
            y += 1
    if not dates or dates[-1] < end.isoformat():
        dates.append(end.isoformat())
    return dates


def fetch_constituents(raw_dir: Path, start_str: str, end_str: str, freq_months: int, logger: logging.Logger) -> pl.DataFrame:
    out_path = raw_dir / "constituents.parquet"
    if out_path.exists():
        logger.info("Constituents already exist at %s, reusing.", out_path)
        return pl.read_parquet(out_path)

    snap_dates = generate_rebalance_dates(start_str, end_str, freq_months)
    frames = []
    for d in snap_dates:
        for idx_name, fn in [("hs300", bs.query_hs300_stocks), ("zz500", bs.query_zz500_stocks)]:
            rs = fn(date=d)
            df = rs_to_polars(rs)
            if df.height > 0:
                df = df.with_columns(
                    pl.lit(d).alias("query_date"),
                    pl.lit(idx_name).alias("index_name"),
                )
                frames.append(df)
        logger.info("Fetched constituents for snapshot %s", d)

    if not frames:
        raise RuntimeError("Failed to fetch any HS300/ZZ500 constituents from BaoStock.")
    all_df = pl.concat(frames, how="vertical_relaxed")
    all_df.write_parquet(out_path)
    logger.info("Saved %d constituent rows to %s", all_df.height, out_path)
    return all_df


def fetch_industry(raw_dir: Path, logger: logging.Logger) -> pl.DataFrame:
    out_path = raw_dir / "industry.parquet"
    if out_path.exists():
        logger.info("Industry table already exists at %s, reusing.", out_path)
        return pl.read_parquet(out_path)
    rs = bs.query_stock_industry()
    df = rs_to_polars(rs)
    df.write_parquet(out_path)
    logger.info("Saved %d industry rows to %s", df.height, out_path)
    return df


def fetch_indices(raw_dir: Path, start_str: str, end_str: str, logger: logging.Logger) -> None:
    out_path = raw_dir / "indices.parquet"
    if out_path.exists():
        logger.info("Indices already exist at %s, reusing.", out_path)
        return
    frames = []
    for idx_code in ["sh.000300", "sh.000905"]:
        rs = bs.query_history_k_data_plus(
            idx_code,
            "date,code,open,high,low,close,preclose,volume,amount,pctChg",
            start_date=start_str,
            end_date=end_str,
            frequency="d",
            adjustflag="3",
        )
        df = rs_to_polars(rs)
        if df.height > 0:
            frames.append(df)
    if frames:
        pl.concat(frames, how="vertical_relaxed").write_parquet(out_path)
        logger.info("Saved index bars to %s", out_path)


def fetch_daily_and_adjust(
    codes: list[str],
    raw_dir: Path,
    start_str: str,
    end_str: str,
    logger: logging.Logger,
) -> None:
    daily_dir = raw_dir / "daily"
    adj_dir = raw_dir / "adjust"
    daily_dir.mkdir(parents=True, exist_ok=True)
    adj_dir.mkdir(parents=True, exist_ok=True)

    fields = (
        "date,code,open,high,low,close,preclose,volume,amount,adjustflag,"
        "turn,tradestatus,pctChg,peTTM,pbMRQ,isST"
    )
    total = len(codes)
    done = 0
    skipped = 0
    failed = 0
    for i, code in enumerate(codes, 1):
        safe_code = code.replace(".", "_")
        d_path = daily_dir / f"{safe_code}.parquet"
        a_path = adj_dir / f"{safe_code}.parquet"
        if is_valid_nonempty_parquet(d_path) and a_path.exists() and a_path.stat().st_size > 0:
            skipped += 1
            continue
        ok = False
        for attempt in range(3):
            try:
                if not is_valid_nonempty_parquet(d_path):
                    rs = bs.query_history_k_data_plus(
                        code,
                        fields,
                        start_date=start_str,
                        end_date=end_str,
                        frequency="d",
                        adjustflag="3",
                    )
                    df = rs_to_polars(rs)
                    if df.height > 0:
                        df.write_parquet(d_path)
                if not (a_path.exists() and a_path.stat().st_size > 0):
                    rs_a = bs.query_adjust_factor(code=code, start_date=start_str, end_date=end_str)
                    df_a = rs_to_polars(rs_a)
                    df_a.write_parquet(a_path)
                ok = True
                break
            except Exception as exc:
                logger.warning("Attempt %d failed daily/adjust for %s: %s", attempt + 1, code, exc)
                relogin_baostock(logger)
        if ok:
            done += 1
        else:
            failed += 1
        if i % 25 == 0 or i == total:
            logger.info("Daily progress: %d/%d (fetched=%d, skipped=%d, failed=%d)", i, total, done, skipped, failed)


def fetch_min5(
    codes: list[str],
    raw_dir: Path,
    start_str: str,
    end_str: str,
    logger: logging.Logger,
) -> None:
    min5_dir = raw_dir / "min5"
    min5_dir.mkdir(parents=True, exist_ok=True)
    fields = "date,time,code,open,high,low,close,volume,amount,adjustflag"
    total = len(codes)
    done = 0
    skipped = 0
    failed = 0
    for i, code in enumerate(codes, 1):
        safe_code = code.replace(".", "_")
        m_path = min5_dir / f"{safe_code}.parquet"
        if is_valid_nonempty_parquet(m_path):
            skipped += 1
            continue
        ok = False
        for attempt in range(3):
            try:
                rs = bs.query_history_k_data_plus(
                    code,
                    fields,
                    start_date=start_str,
                    end_date=end_str,
                    frequency="5",
                    adjustflag="3",
                )
                df = rs_to_polars(rs)
                if df.height > 0:
                    df.write_parquet(m_path)
                ok = True
                break
            except Exception as exc:
                logger.warning("Attempt %d failed min5 for %s: %s", attempt + 1, code, exc)
                relogin_baostock(logger)
        if ok:
            done += 1
        else:
            failed += 1
        if i % 10 == 0 or i == total:
            logger.info("Min5 progress: %d/%d (fetched=%d, skipped=%d, failed=%d)", i, total, done, skipped, failed)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download A-share historical data via BaoStock")
    parser.add_argument("--profile", choices=["mvp", "full"], default="mvp")
    parser.add_argument("--skip-min5", action="store_true", help="Only fetch daily/constituents/industry")
    args = parser.parse_args()

    cfg = load_yaml("data")["ashare"]
    raw_dir = PROJECT_ROOT / cfg["raw_dir"]
    raw_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(PROJECT_ROOT / "logs" / "download_ashare.log")
    socket.setdefaulttimeout(30.0)

    logger.info("Starting BaoStock download (profile=%s) ...", args.profile)
    lg = bs.login()
    if lg.error_code != "0":
        logger.warning("Initial BaoStock login failed (%s); entering resilient retry loop ...", lg.error_msg)
        relogin_baostock(logger, max_retries=25)

    try:
        prof = cfg[args.profile]
        const_df = fetch_constituents(
            raw_dir,
            cfg["daily_start"],
            cfg["daily_end"],
            int(prof.get("constituent_freq_months", 6)),
            logger,
        )
        fetch_industry(raw_dir, logger)
        fetch_indices(raw_dir, cfg["daily_start"], cfg["daily_end"], logger)

        # Daily universe
        daily_indices = prof["daily_universes"]
        daily_codes = sorted(
            const_df.filter(pl.col("index_name").is_in(daily_indices))["code"].unique().to_list()
        )
        logger.info("Daily download target: %d unique historical stocks (%s)", len(daily_codes), daily_indices)
        fetch_daily_and_adjust(daily_codes, raw_dir, cfg["daily_start"], cfg["daily_end"], logger)

        # 5-min universe
        if not args.skip_min5:
            if args.profile == "mvp":
                zz_codes = sorted(
                    const_df.filter(pl.col("index_name") == prof["min5_universe"])["code"].unique().to_list()
                )
                rng = np.random.default_rng(int(prof["min5_sample_seed"]))
                n_sample = min(int(prof["min5_sample_count"]), len(zz_codes))
                min5_codes = sorted(rng.choice(zz_codes, size=n_sample, replace=False).tolist())
            else:
                min5_codes = sorted(
                    const_df.filter(pl.col("index_name").is_in(prof["min5_universes"]))["code"].unique().to_list()
                )
            # Also persist the exact sampled list for reproducibility
            pl.DataFrame({"code": min5_codes}).write_parquet(raw_dir / f"min5_codes_{args.profile}.parquet")
            logger.info("Min5 download target: %d stocks (%s to %s)", len(min5_codes), prof["min5_start"], prof["min5_end"])
            fetch_min5(min5_codes, raw_dir, prof["min5_start"], prof["min5_end"], logger)

        logger.info("BaoStock download finished successfully (profile=%s).", args.profile)
    finally:
        bs.logout()


if __name__ == "__main__":
    main()

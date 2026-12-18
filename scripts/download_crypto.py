"""Resumable Binance Public Data downloader (UM Futures aggTrades + bookDepth).

Fixed network script: intended to be run outside the sandbox with user approval.
Downloads zip archives from data.binance.vision and stores clean raw Parquet files.
"""

from __future__ import annotations

import argparse
import io
import logging
import sys
import zipfile
from pathlib import Path

import polars as pl
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from alphalob.config import load_yaml


def setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("download_crypto")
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


def download_and_extract_csv(url: str, timeout: int = 120) -> bytes:
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        csv_names = [n for n in zf.namelist() if n.endswith(".csv")]
        if not csv_names:
            raise ValueError(f"No CSV found inside {url}")
        return zf.read(csv_names[0])


def parse_aggtrades_csv(raw_bytes: bytes) -> pl.DataFrame:
    first_line = raw_bytes[:200].decode("utf-8", errors="ignore").splitlines()[0]
    has_header = "agg_trade_id" in first_line.lower() or "price" in first_line.lower()
    if has_header:
        df = pl.read_csv(io.BytesIO(raw_bytes))
        cols = {c.lower(): c for c in df.columns}
        ts_col = cols.get("transact_time") or cols.get("timestamp") or df.columns[5]
        px_col = cols.get("price") or df.columns[1]
        qty_col = cols.get("quantity") or cols.get("qty") or df.columns[2]
        ibm_col = cols.get("is_buyer_maker") or df.columns[6]
    else:
        df = pl.read_csv(
            io.BytesIO(raw_bytes),
            has_header=False,
            new_columns=[
                "agg_trade_id",
                "price",
                "quantity",
                "first_trade_id",
                "last_trade_id",
                "transact_time",
                "is_buyer_maker",
            ],
        )
        ts_col, px_col, qty_col, ibm_col = "transact_time", "price", "quantity", "is_buyer_maker"

    return df.select(
        pl.col(ts_col).cast(pl.Int64).alias("ts_ms"),
        pl.col(px_col).cast(pl.Float64).alias("price"),
        pl.col(qty_col).cast(pl.Float64).alias("qty"),
        pl.col(ibm_col).cast(pl.Utf8).str.to_lowercase().eq("true").alias("is_buyer_maker"),
    ).sort("ts_ms")


def parse_bookdepth_csv(raw_bytes: bytes) -> pl.DataFrame:
    df = pl.read_csv(io.BytesIO(raw_bytes))
    cols = {c.lower(): c for c in df.columns}
    ts_col = cols.get("timestamp") or df.columns[0]
    pct_col = cols.get("percentage") or df.columns[1]
    dep_col = cols.get("depth") or df.columns[2]
    not_col = cols.get("notional") or df.columns[3]

    # timestamp in bookDepth is typically ISO string 'YYYY-MM-DD HH:MM:SS' or epoch ms
    if df.schema[ts_col] == pl.Utf8:
        ts_expr = pl.col(ts_col).str.to_datetime(strict=False).dt.epoch("ms").cast(pl.Int64)
    else:
        ts_expr = pl.col(ts_col).cast(pl.Int64)

    return df.select(
        ts_expr.alias("ts_ms"),
        pl.col(pct_col).cast(pl.Float64).alias("percentage"),
        pl.col(dep_col).cast(pl.Float64).alias("depth"),
        pl.col(not_col).cast(pl.Float64).alias("notional"),
    ).sort(["ts_ms", "percentage"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Binance UM Futures aggTrades & bookDepth")
    parser.add_argument("--symbol", default=None)
    parser.add_argument("--dates", nargs="*", default=None, help="Override YYYY-MM-DD dates")
    args = parser.parse_args()

    cfg = load_yaml("data")["crypto"]
    symbol = args.symbol or cfg["symbol"]
    base_url = cfg["base_url"].rstrip("/")
    dates = args.dates or (list(cfg["train_dates"]) + list(cfg["test_dates"]))

    raw_dir = PROJECT_ROOT / cfg["raw_dir"]
    trades_dir = raw_dir / "aggTrades" / symbol
    depth_dir = raw_dir / "bookDepth" / symbol
    trades_dir.mkdir(parents=True, exist_ok=True)
    depth_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logger(PROJECT_ROOT / "logs" / "download_crypto.log")
    logger.info("Starting Binance download for %s (%d dates) ...", symbol, len(dates))

    for d in dates:
        # 1. aggTrades
        t_out = trades_dir / f"{d}.parquet"
        if t_out.exists():
            logger.info("[aggTrades %s] exists, skipping.", d)
        else:
            url = f"{base_url}/aggTrades/{symbol}/{symbol}-aggTrades-{d}.zip"
            try:
                raw = download_and_extract_csv(url)
                df = parse_aggtrades_csv(raw)
                df.write_parquet(t_out)
                logger.info("[aggTrades %s] saved %d rows -> %s", d, df.height, t_out)
            except Exception as exc:
                logger.error("[aggTrades %s] FAILED (%s): %s", d, url, exc)

        # 2. bookDepth
        b_out = depth_dir / f"{d}.parquet"
        if b_out.exists():
            logger.info("[bookDepth %s] exists, skipping.", d)
        else:
            url = f"{base_url}/bookDepth/{symbol}/{symbol}-bookDepth-{d}.zip"
            try:
                raw = download_and_extract_csv(url)
                df = parse_bookdepth_csv(raw)
                df.write_parquet(b_out)
                logger.info("[bookDepth %s] saved %d rows -> %s", d, df.height, b_out)
            except Exception as exc:
                logger.error("[bookDepth %s] FAILED (%s): %s", d, url, exc)

    logger.info("Binance download finished.")


if __name__ == "__main__":
    main()

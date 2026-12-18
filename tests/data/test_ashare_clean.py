"""Comprehensive unit tests for A-share cleaning, universe construction, and split locks."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from types import SimpleNamespace

import polars as pl
import pytest

from alphalob.data.ashare import (
    build_universe,
    compare_close_series,
    cross_check_with_akshare,
    load_ashare_split,
    process_ashare_dataset,
)
from alphalob.data.clean import (
    apply_causal_adjust,
    clean_ashare_daily,
    clean_ashare_min5,
    compute_float_mktcap,
    detect_limit_up_down,
    detect_min5_anomalies,
    detect_suspension,
)
from alphalob.schema import (
    ASHARE_DAILY_SCHEMA,
    ASHARE_MIN5_SCHEMA,
    ASHARE_UNIVERSE_SCHEMA,
    validate_polars_schema,
)


def _make_raw_daily_df() -> pl.DataFrame:
    """Create a realistic synthetic BaoStock-format raw daily DataFrame."""
    return pl.DataFrame(
        {
            "date": [
                "2015-06-18",
                "2015-06-19",
                "2015-06-23",
                "2015-06-24",
                "2016-06-22",
                "2016-06-23",
            ],
            "code": ["sh.600000"] * 6,
            "open": ["17.50", "17.58", "16.45", "17.03", "17.80", "15.90"],
            "high": ["17.80", "17.65", "17.10", "17.30", "17.95", "16.00"],
            "low": ["17.40", "17.00", "16.30", "16.95", "17.70", "15.65"],
            "close": ["17.72", "17.07", "17.02", "17.25", "17.89", "15.72"],
            "preclose": ["17.60", "17.72", "16.31", "17.02", "17.78", "15.80"],
            "volume": ["250000000", "278090224", "297748896", "0", "14227501", "12882295"],
            "amount": [
                "4400000000",
                "4810000000",
                "4980000000",
                "0.0",
                "254000000",
                "203000000",
            ],
            "adjustflag": ["3"] * 6,
            "turn": ["1.675", "1.863529", "1.995265", "", "0.076273", "0.062783"],
            "tradestatus": ["1", "1", "1", "0", "1", "1"],
            "pctChg": ["0.6818", "-3.6682", "4.3532", "0.0", "0.6187", "-0.5063"],
            "peTTM": ["6.5", "6.4", "6.3", "", "6.1", "6.0"],
            "pbMRQ": ["1.3", "1.2", "1.2", "", "1.1", "1.1"],
            "isST": ["0"] * 6,
        }
    )


def _make_raw_adj_df() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "code": ["sh.600000", "sh.600000"],
            "dividOperateDate": ["2015-06-23", "2016-06-23"],
            "foreAdjustFactor": ["0.471008", "0.533312"],
            "backAdjustFactor": ["6.295967", "7.128788"],
            "adjustFactor": ["6.295967", "7.128788"],
        }
    )


class TestCausalAdjust:
    def test_baostock_prewindow_backadjust_has_no_jump_and_starts_at_one(self) -> None:
        daily = _make_raw_daily_df()
        adj = _make_raw_adj_df()

        out = apply_causal_adjust(daily, adj).sort("date")
        af = out["adj_factor"].to_list()

        # First available date normalized strictly to 1.0
        assert af[0] == pytest.approx(1.0, abs=1e-12)
        assert af[1] == pytest.approx(1.0, abs=1e-12)

        # First ex-div (2015-06-23): causal step = 17.07 / 16.31 (NOT raw 6.295967!)
        expected_step1 = 17.07 / 16.31
        assert af[2] == pytest.approx(expected_step1, rel=1e-9)
        assert af[3] == pytest.approx(expected_step1, rel=1e-9)
        assert af[4] == pytest.approx(expected_step1, rel=1e-9)

        # Second ex-div (2016-06-23): exact backAdjustFactor ratio
        expected_step2 = expected_step1 * (7.128788 / 6.295967)
        assert af[5] == pytest.approx(expected_step2, rel=1e-9)

        # Adjusted returns match true ex-div returns across both ex-div dates
        adj_close = out["adj_close"].to_list()
        ret_exdiv1 = adj_close[2] / adj_close[1] - 1.0
        assert ret_exdiv1 == pytest.approx(17.02 / 16.31 - 1.0, abs=1e-6)
        ret_exdiv2 = adj_close[5] / adj_close[4] - 1.0
        assert ret_exdiv2 == pytest.approx(15.72 / 15.80 - 1.0, abs=1e-3)

    def test_perturbation_invariance_truncation_and_future_mutation(self) -> None:
        daily = _make_raw_daily_df()
        adj = _make_raw_adj_df()
        cutoff = dt.date(2015, 6, 24)

        full_out = apply_causal_adjust(daily, adj).filter(pl.col("date") <= cutoff).sort("date")

        # 1. Truncate rows strictly after cutoff
        daily_trunc = daily.filter(pl.col("date") <= "2015-06-24")
        adj_trunc = adj.filter(pl.col("dividOperateDate") <= "2015-06-24")
        trunc_out = apply_causal_adjust(daily_trunc, adj_trunc).sort("date")

        for col in ("adj_factor", "adj_open", "adj_high", "adj_low", "adj_close", "adj_vwap"):
            assert full_out[col].to_list() == pytest.approx(trunc_out[col].to_list(), abs=1e-12)

        # 2. Mutate future corporate action after cutoff dramatically (10x split)
        adj_mut = pl.DataFrame(
            {
                "code": ["sh.600000", "sh.600000", "sh.600000"],
                "dividOperateDate": ["2015-06-23", "2016-06-23", "2017-01-05"],
                "backAdjustFactor": ["6.295967", "62.95967", "125.91934"],
            }
        )
        mut_out = (
            apply_causal_adjust(daily, adj_mut).filter(pl.col("date") <= cutoff).sort("date")
        )
        for col in ("adj_factor", "adj_open", "adj_high", "adj_low", "adj_close", "adj_vwap"):
            assert full_out[col].to_list() == pytest.approx(mut_out[col].to_list(), abs=1e-12)

    def test_fore_adjust_factor_converted_causally_under_rescaling(self) -> None:
        daily = pl.DataFrame(
            {
                "date": ["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07"],
                "code": ["sh.600000"] * 4,
                "open": [10.0, 10.0, 5.0, 5.0],
                "high": [10.0, 10.0, 5.0, 5.0],
                "low": [10.0, 10.0, 5.0, 5.0],
                "close": [10.0, 10.0, 5.0, 5.0],
                "pre_close": [10.0, 10.0, 5.0, 5.0],
            }
        )
        # Suppose a future split rescales ALL foreAdjustFactor values by 0.5
        adj_v1 = pl.DataFrame(
            {
                "code": ["sh.600000", "sh.600000"],
                "dividOperateDate": ["2020-01-02", "2020-01-06"],
                "foreAdjustFactor": [0.5, 1.0],
            }
        )
        adj_v2 = pl.DataFrame(
            {
                "code": ["sh.600000", "sh.600000", "2020-future-ignored"[:0] + "sh.600000"],
                "dividOperateDate": ["2020-01-02", "2020-01-06", "2020-06-01"],
                "foreAdjustFactor": [0.25, 0.5, 1.0],
            }
        )
        out1 = apply_causal_adjust(daily, adj_v1).sort("date")
        out2 = apply_causal_adjust(daily, adj_v2).sort("date")
        assert out1["adj_factor"].to_list() == pytest.approx([1.0, 1.0, 2.0, 2.0], abs=1e-12)
        assert out2["adj_factor"].to_list() == pytest.approx(
            out1["adj_factor"].to_list(), abs=1e-12
        )

    def test_none_adj_df_defaults_to_one(self) -> None:
        daily = _make_raw_daily_df()
        out = apply_causal_adjust(daily, None)
        assert out["adj_factor"].to_list() == [1.0] * daily.height

    def test_multi_stock_causal_adjust_independence(self) -> None:
        daily = pl.DataFrame(
            {
                "date": [
                    "2020-01-02",
                    "2020-01-03",
                    "2020-01-06",
                    "2020-01-02",
                    "2020-01-03",
                    "2020-01-06",
                ],
                "code": [
                    "sh.600000",
                    "sh.600000",
                    "sh.600000",
                    "sz.000001",
                    "sz.000001",
                    "sz.000001",
                ],
                "open": [10.0, 5.0, 5.0, 20.0, 20.0, 10.0],
                "high": [10.0, 5.0, 5.0, 20.0, 20.0, 10.0],
                "low": [10.0, 5.0, 5.0, 20.0, 20.0, 10.0],
                "close": [10.0, 5.0, 5.0, 20.0, 20.0, 10.0],
                "pre_close": [10.0, 5.0, 5.0, 20.0, 20.0, 10.0],
            }
        )
        adj = pl.DataFrame(
            {
                "code": ["sh.600000", "sz.000001"],
                "dividOperateDate": ["2020-01-03", "2020-01-06"],
                "backAdjustFactor": [2.0, 2.0],
            }
        )
        out = apply_causal_adjust(daily, adj).sort(["code", "date"])
        s1 = out.filter(pl.col("code") == "sh.600000")["adj_factor"].to_list()
        s2 = out.filter(pl.col("code") == "sz.000001")["adj_factor"].to_list()
        assert s1 == pytest.approx([1.0, 2.0, 2.0])
        assert s2 == pytest.approx([1.0, 1.0, 2.0])


class TestFloatMktcapAndSuspension:
    def test_float_mktcap_baostock_pct_and_causal_ffill(self) -> None:
        df = pl.DataFrame(
            {
                "date": ["2020-01-02", "2020-01-03", "2020-01-06"],
                "code": ["sh.600000"] * 3,
                "close": ["10.0", "10.0", "12.0"],
                "volume": ["1000000", "0", "2000000"],
                "turn": ["2.0", "", "4.0"],  # 2% -> 0.02, suspended '', 4% -> 0.04
            }
        )
        out = compute_float_mktcap(df).sort("date")
        assert out["turn"].to_list()[0] == pytest.approx(0.02)
        assert out["turn"].to_list()[1] is None
        assert out["turn"].to_list()[2] == pytest.approx(0.04)

        # Day 1: float_shares = 1e6 / 0.02 = 5e7 -> mktcap = 5e8
        # Day 2 (suspended): ffill float_shares = 5e7 -> mktcap = 10 * 5e7 = 5e8
        # Day 3: float_shares = 2e6 / 0.04 = 5e7 -> mktcap = 12 * 5e7 = 6e8
        assert out["float_mktcap"].to_list() == pytest.approx([5e8, 5e8, 6e8], rel=1e-9)

    def test_float_mktcap_low_turn_string_still_pct_and_decimal_float_preserved(self) -> None:
        # Raw BaoStock string with low bank turnover (0.08%): must divide by 100
        df_str = pl.DataFrame(
            {
                "date": ["2020-01-02", "2020-01-03"],
                "code": ["sh.600000", "sh.600000"],
                "close": ["10.0", "10.0"],
                "volume": ["8000000", "8000000"],
                "turn": ["0.08", "0.08"],
            }
        )
        out_str = compute_float_mktcap(df_str)
        assert out_str["turn"].to_list() == pytest.approx([0.0008, 0.0008])
        assert out_str["float_mktcap"].to_list() == pytest.approx([1e11, 1e11])

        # Already-decimal float turnover (0.02): must NOT double divide
        df_dec = pl.DataFrame(
            {
                "date": ["2020-01-02", "2020-01-03"],
                "code": ["sh.600000", "sh.600000"],
                "close": [10.0, 10.0],
                "volume": [1000000.0, 1000000.0],
                "turn": [0.02, 0.02],
            }
        )
        out_dec = compute_float_mktcap(df_dec)
        assert out_dec["turn"].to_list() == pytest.approx([0.02, 0.02])
        assert out_dec["float_mktcap"].to_list() == pytest.approx([5e8, 5e8])

    def test_detect_suspension_rules(self) -> None:
        df = pl.DataFrame(
            {
                "tradestatus": ["1", "0", "1", "1"],
                "volume": ["1000", "500", "0", ""],
            }
        )
        out = detect_suspension(df)
        assert out["is_suspended"].to_list() == [False, True, True, True]


class TestLimitUpDownAndMin5:
    def test_board_aware_limits_and_one_word_and_suspension(self) -> None:
        df = pl.DataFrame(
            {
                "date": [
                    dt.date(2020, 8, 21),  # Main board normal limit up (10%)
                    dt.date(2020, 8, 21),  # Main board one-word limit down (-10%)
                    dt.date(2020, 8, 21),  # ST stock 5% one-word limit up
                    dt.date(2020, 8, 21),  # STAR 11% (NOT limit up, limit is 20%)
                    dt.date(2020, 8, 21),  # STAR 20% limit up
                    dt.date(2020, 8, 21),  # ChiNext BEFORE 2020-08-24: 10% IS limit up
                    dt.date(2020, 8, 24),  # ChiNext ON 2020-08-24: 10% is NOT limit up
                    dt.date(2020, 8, 24),  # ChiNext ON 2020-08-24: 20% IS limit up
                    dt.date(2020, 8, 24),  # Suspended row with 10% close jump -> False
                ],
                "code": [
                    "sh.600000",
                    "sz.000001",
                    "sh.600001",
                    "sh.688001",
                    "sh.688001",
                    "sz.300001",
                    "sz.300001",
                    "sz.300001",
                    "sh.600000",
                ],
                "pre_close": [10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0],
                "open": [10.5, 9.0, 10.5, 10.2, 11.5, 10.5, 10.5, 11.8, 11.0],
                "high": [11.0, 9.0, 10.5, 11.2, 12.0, 11.0, 11.0, 12.0, 11.0],
                "low": [10.4, 9.0, 10.5, 10.1, 11.2, 10.3, 10.4, 11.7, 11.0],
                "close": [11.0, 9.0, 10.5, 11.1, 12.0, 11.0, 11.0, 12.0, 11.0],
                "is_st": [False, False, True, False, False, False, False, False, False],
                "is_suspended": [
                    False,
                    False,
                    False,
                    False,
                    False,
                    False,
                    False,
                    False,
                    True,
                ],
            }
        )
        out = detect_limit_up_down(df)
        assert out["is_limit_up"].to_list() == [
            True,
            False,
            True,
            False,
            True,
            True,
            False,
            True,
            False,
        ]
        assert out["is_limit_down"].to_list() == [
            False,
            True,
            False,
            False,
            False,
            False,
            False,
            False,
            False,
        ]
        assert out["is_one_word_up"].to_list() == [
            False,
            False,
            True,
            False,
            False,
            False,
            False,
            False,
            False,
        ]
        assert out["is_one_word_down"].to_list() == [
            False,
            True,
            False,
            False,
            False,
            False,
            False,
            False,
            False,
        ]

    def test_clean_ashare_min5_and_anomaly_detection(self) -> None:
        raw_min5 = pl.DataFrame(
            {
                "date": [
                    "2022-01-04",
                    "2022-01-04",
                    "2022-01-04",
                    "2022-01-04",
                    "2022-01-05",
                ],
                "time": [
                    "20220104093500000",
                    "20220104094000000",  # +25% jump -> anomaly
                    "20220104094500000",  # high < low -> anomaly
                    "20220104095000000",  # non-positive close -> anomaly
                    "20220105093500000",  # new day first bar -> NOT anomaly
                ],
                "code": ["sh.600000"] * 5,
                "open": ["10.0", "10.0", "12.5", "12.5", "20.0"],
                "high": ["10.1", "12.6", "12.0", "12.5", "20.2"],
                "low": ["9.9", "10.0", "12.4", "0.0", "19.9"],
                "close": ["10.0", "12.5", "12.2", "0.0", "20.1"],
                "volume": ["1000", "2000", "1500", "100", "3000"],
                "amount": ["10000", "24000", "18300", "0", "60300"],
                "adjustflag": ["3"] * 5,
            }
        )
        cleaned, stats = clean_ashare_min5(raw_min5)
        validate_polars_schema(cleaned, ASHARE_MIN5_SCHEMA)
        assert cleaned.height == 5
        assert cleaned["is_anomaly"].to_list() == [False, True, True, True, False]
        assert stats["anomaly_count"] == 3
        assert stats["anomaly_rate"] == pytest.approx(0.6)

        # Direct call to detect_min5_anomalies with custom threshold
        direct = detect_min5_anomalies(cleaned.drop("is_anomaly"), threshold=0.30)
        # +25% is <= 30%, so only high<low and close<=0 remain anomalous
        assert direct["is_anomaly"].to_list() == [False, False, True, True, False]


class TestCleanDailyAndUniverse:
    def test_clean_ashare_daily_schema_vwap_and_industry(self) -> None:
        raw_daily = _make_raw_daily_df()
        raw_adj = _make_raw_adj_df()
        ind = pl.DataFrame(
            {
                "updateDate": ["2025-01-01", "2025-01-01"],
                "code": ["sh.600000", "sh.600001"],
                "industry": ["J66货币金融服务", ""],
            }
        )
        cleaned, stats = clean_ashare_daily(raw_daily, raw_adj=raw_adj, industry_df=ind)
        validate_polars_schema(cleaned, ASHARE_DAILY_SCHEMA)
        assert cleaned.height == 6
        assert cleaned["industry"].to_list() == ["J66货币金融服务"] * 6
        # Suspended row (2015-06-24) falls back vwap to close
        susp_row = cleaned.filter(pl.col("date") == dt.date(2015, 6, 24))
        assert susp_row["is_suspended"][0] is True
        assert susp_row["vwap"][0] == pytest.approx(susp_row["close"][0])
        assert stats["n_rows"] == 6
        assert stats["suspended_count"] == 1
        assert stats["missing_rates"]["industry_unknown"] == 0.0

        # Without industry_df -> defaults to "Unknown"
        cleaned_no_ind, stats_no_ind = clean_ashare_daily(raw_daily, raw_adj=raw_adj)
        assert cleaned_no_ind["industry"].to_list() == ["Unknown"] * 6
        assert stats_no_ind["missing_rates"]["industry_unknown"] == pytest.approx(1.0)

    def test_build_universe_point_in_time_no_backward_leakage(self) -> None:
        constituents = pl.DataFrame(
            {
                "query_date": [
                    "2015-01-15",
                    "2015-01-15",
                    "2015-07-15",
                    "2015-07-15",
                ],
                "code": ["sh.600000", "sh.600001", "sh.600000", "sz.000001"],
                "index_name": ["hs300", "zz500", "hs300", "zz500"],
            }
        )
        daily = pl.DataFrame(
            {
                "date": [
                    # Before first snapshot (2015-01-10): MUST NOT leak from 2015-01-15!
                    dt.date(2015, 1, 10),
                    dt.date(2015, 1, 10),
                    # Snapshot 1 active (2015-03-01): 600000 (hs300), 600001 (zz500), 000001 (none)
                    dt.date(2015, 3, 1),
                    dt.date(2015, 3, 1),
                    dt.date(2015, 3, 1),
                    # Snapshot 2 active (2015-07-15): 600000 (hs300), 600001 (removed!), 000001 (zz500)
                    dt.date(2015, 7, 15),
                    dt.date(2015, 7, 15),
                    dt.date(2015, 7, 15),
                    # Missing mktcap date (2015-08-01): equal-weight fallback
                    dt.date(2015, 8, 1),
                    dt.date(2015, 8, 1),
                ],
                "code": [
                    "sh.600000",
                    "sh.600001",
                    "sh.600000",
                    "sh.600001",
                    "sz.000001",
                    "sh.600000",
                    "sh.600001",
                    "sz.000001",
                    "sh.600000",
                    "sz.000001",
                ],
                "float_mktcap": [
                    300.0,
                    100.0,
                    300.0,
                    100.0,
                    500.0,
                    300.0,
                    100.0,
                    700.0,
                    None,
                    None,
                ],
            }
        )
        univ = build_universe(constituents, daily)
        validate_polars_schema(univ, ASHARE_UNIVERSE_SCHEMA)

        # 2015-01-10: strictly before first snapshot -> all False, weights 0.0
        d0 = univ.filter(pl.col("date") == dt.date(2015, 1, 10))
        assert d0["in_hs300"].to_list() == [False, False]
        assert d0["in_zz500"].to_list() == [False, False]
        assert d0["bench_weight"].to_list() == [0.0, 0.0]

        # 2015-03-01: 600000 (300) and 600001 (100) active -> weights 0.75, 0.25; 000001 -> 0.0
        d1 = univ.filter(pl.col("date") == dt.date(2015, 3, 1)).sort("code")
        assert d1["code"].to_list() == ["sh.600000", "sh.600001", "sz.000001"]
        assert d1["in_hs300"].to_list() == [True, False, False]
        assert d1["in_zz500"].to_list() == [False, True, False]
        assert d1["bench_weight"].to_list() == pytest.approx([0.75, 0.25, 0.0])

        # 2015-07-15: 600000 (300) and 000001 (700) active -> weights 0.3, 0.7; 600001 removed -> 0.0
        d2 = univ.filter(pl.col("date") == dt.date(2015, 7, 15)).sort("code")
        assert d2["in_hs300"].to_list() == [True, False, False]
        assert d2["in_zz500"].to_list() == [False, False, True]
        assert d2["bench_weight"].to_list() == pytest.approx([0.3, 0.0, 0.7])

        # 2015-08-01: mktcap missing -> equal-weight 0.5, 0.5
        d3 = univ.filter(pl.col("date") == dt.date(2015, 8, 1)).sort("code")
        assert d3["bench_weight"].to_list() == pytest.approx([0.5, 0.5])


class TestPipelineCrossCheckAndSplitLock:
    def test_process_ashare_dataset_end_to_end(self, tmp_path: Path) -> None:
        raw_dir = tmp_path / "raw"
        proc_dir = tmp_path / "processed"
        report_path = tmp_path / "data_quality.json"
        (raw_dir / "daily").mkdir(parents=True)
        (raw_dir / "adjust").mkdir(parents=True)
        (raw_dir / "min5").mkdir(parents=True)

        _make_raw_daily_df().write_parquet(raw_dir / "daily" / "sh_600000.parquet")
        _make_raw_adj_df().write_parquet(raw_dir / "adjust" / "sh_600000.parquet")
        # Include an empty adjust file (as BaoStock emits for stocks with zero dividends)
        pl.DataFrame(
            {
                "code": pl.Series([], dtype=pl.Null),
                "dividOperateDate": pl.Series([], dtype=pl.Null),
                "foreAdjustFactor": pl.Series([], dtype=pl.Null),
                "backAdjustFactor": pl.Series([], dtype=pl.Null),
                "adjustFactor": pl.Series([], dtype=pl.Null),
            }
        ).write_parquet(raw_dir / "adjust" / "sh_600074.parquet")

        pl.DataFrame(
            {
                "updateDate": ["2025-01-01"],
                "code": ["sh.600000"],
                "industry": ["J66货币金融服务"],
            }
        ).write_parquet(raw_dir / "industry.parquet")

        pl.DataFrame(
            {
                "query_date": ["2015-01-15"],
                "code": ["sh.600000"],
                "index_name": ["hs300"],
            }
        ).write_parquet(raw_dir / "constituents.parquet")

        # 5-min data spanning two months
        pl.DataFrame(
            {
                "date": ["2022-01-04", "2022-02-07"],
                "time": ["20220104093500000", "20220207093500000"],
                "code": ["sh.600000", "sh.600000"],
                "open": ["10.0", "11.0"],
                "high": ["10.2", "11.2"],
                "low": ["9.9", "10.9"],
                "close": ["10.1", "11.1"],
                "volume": ["1000", "2000"],
                "amount": ["10100", "22200"],
                "adjustflag": ["3", "3"],
            }
        ).write_parquet(raw_dir / "min5" / "sh_600000.parquet")

        report = process_ashare_dataset(raw_dir, proc_dir, report_path=report_path)
        assert (proc_dir / "daily.parquet").exists()
        assert (proc_dir / "universe.parquet").exists()
        assert (proc_dir / "min5" / "2022-01.parquet").exists()
        assert (proc_dir / "min5" / "2022-02.parquet").exists()
        assert report_path.exists()

        saved_report = json.loads(report_path.read_text(encoding="utf-8"))
        assert saved_report["daily"]["n_rows"] == 6
        assert saved_report["min5"]["n_month_files"] == 2
        assert report["universe"]["hs300_rows"] == 6

        validate_polars_schema(pl.read_parquet(proc_dir / "daily.parquet"), ASHARE_DAILY_SCHEMA)
        validate_polars_schema(
            pl.read_parquet(proc_dir / "universe.parquet"), ASHARE_UNIVERSE_SCHEMA
        )
        validate_polars_schema(
            pl.read_parquet(proc_dir / "min5" / "2022-01.parquet"), ASHARE_MIN5_SCHEMA
        )

    def test_compare_close_series_and_offline_akshare(self, monkeypatch: pytest.MonkeyPatch) -> None:
        bs_df = pl.DataFrame(
            {
                "date": [dt.date(2022, 1, 4), dt.date(2022, 1, 5), dt.date(2022, 1, 6)],
                "code": ["sh.600000", "sh.600000", "sz.000001"],
                "close": [10.00, 10.00, 20.00],
            }
        )
        ak_df = pl.DataFrame(
            {
                "日期": ["2022-01-04", "2022-01-05", "2022-01-06"],
                "code": ["600000", "600000", "000001"],
                "收盘": [10.00, 10.005, 20.10],  # rel diffs: 0.0, 0.0005, 0.005
            }
        )
        res = compare_close_series(bs_df, ak_df, max_rel_diff=0.001)
        assert res["n_compared"] == 3
        assert res["n_pass"] == 2
        assert res["pass_ratio"] == pytest.approx(2.0 / 3.0)
        assert res["max_observed_rel_diff"] == pytest.approx(0.005)
        assert res["median_rel_diff"] == pytest.approx(0.0005)

        # Simulate offline akshare failure cleanly
        def _boom(**kwargs):
            raise ConnectionError("network disabled")

        import sys

        monkeypatch.setitem(sys.modules, "akshare", SimpleNamespace(stock_zh_a_hist=_boom))
        offline_res = cross_check_with_akshare(bs_df, sample_size=2, seed=42)
        assert offline_res["status"] == "offline_skipped"
        assert offline_res["n_compared"] == 0

    def test_load_ashare_split_enforces_test_lock(self, tmp_path: Path) -> None:
        raw_daily = pl.DataFrame(
            {
                "date": ["2020-06-01", "2023-06-01", "2024-06-03"],
                "code": ["sh.600000"] * 3,
                "open": ["10.0", "11.0", "12.0"],
                "high": ["10.5", "11.5", "12.5"],
                "low": ["9.8", "10.8", "11.8"],
                "close": ["10.2", "11.2", "12.2"],
                "preclose": ["10.0", "11.0", "12.0"],
                "volume": ["1000000", "1000000", "1000000"],
                "amount": ["10200000", "11200000", "12200000"],
                "turn": ["1.0", "1.0", "1.0"],
                "tradestatus": ["1", "1", "1"],
                "peTTM": ["6.0", "6.0", "6.0"],
                "pbMRQ": ["1.0", "1.0", "1.0"],
                "isST": ["0", "0", "0"],
            }
        )
        cleaned, _ = clean_ashare_daily(raw_daily)
        cleaned.write_parquet(tmp_path / "daily.parquet")

        train_df = load_ashare_split(tmp_path, split="train")
        assert train_df["date"].to_list() == [dt.date(2020, 6, 1)]

        val_df = load_ashare_split(tmp_path, split="val")
        assert val_df["date"].to_list() == [dt.date(2023, 6, 1)]

        # Default allow_test=False MUST raise PermissionError
        with pytest.raises(PermissionError):
            load_ashare_split(tmp_path, split="test")

        # Explicit allow_test=True loads test split
        test_df = load_ashare_split(tmp_path, split="test", allow_test=True)
        assert test_df["date"].to_list() == [dt.date(2024, 6, 3)]

        with pytest.raises(ValueError):
            load_ashare_split(tmp_path, split="unknown")

"""Lightweight tests for Tushare financial/hk_hold ETL helper functions."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import polars as pl


def _load_etl_module():
    path = Path(__file__).resolve().parents[1] / "etl" / "ashare" / "etl_financial_and_hkhold.py"
    spec = importlib.util.spec_from_file_location("etl_financial_and_hkhold", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


etl = _load_etl_module()


def test_ts_code_to_symbol():
    assert etl.ts_code_to_symbol("600519.SH") == "SH600519"
    assert etl.ts_code_to_symbol("000001.SZ") == "SZ000001"
    assert etl.ts_code_to_symbol("430017.BJ") == "BJ430017"
    df = pl.DataFrame({"ts_code": ["600519.SH", "000001.SZ"]})
    out = df.select(etl.symbol_expr("ts_code"))
    assert out["symbol"].to_list() == ["SH600519", "SZ000001"]


def test_hk_hold_a_share_filter_strict():
    df = pl.DataFrame(
        {
            "ts_code": [
                "600519.SH", "688001.SH", "689009.SH", "000001.SZ", "300750.SZ",
                "00700.HK", "00001.HK", "920001.BJ", "430017.BJ",
                "ETF030.SH", "900901.SH", "200002.SZ", "688001.SZ", "600000.SZ",
            ]
        }
    )
    out = etl.filter_hk_hold_a_share(df)
    assert out["ts_code"].to_list() == [
        "600519.SH", "688001.SH", "689009.SH", "000001.SZ", "300750.SZ",
    ]
    assert etl.is_a_share_ts_code("601318.SH")
    assert etl.is_a_share_ts_code("002594.SZ")
    assert not etl.is_a_share_ts_code("00700.HK")
    assert not etl.is_a_share_ts_code("430017.BJ")
    assert not etl.is_a_share_ts_code("ETF030.SH")


def test_dedupe_exact_and_preserve_correction_versions():
    df = pl.DataFrame(
        {
            "ts_code": ["000001.SZ", "000001.SZ", "000001.SZ", "000001.SZ", "600519.SH"],
            "ann_date": ["20240401", "20240401", "20240501", "20240401", "20240330"],
            "f_ann_date": ["20240401", "20240401", "20240501", "20240401", "20240330"],
            "end_date": ["20231231", "20231231", "20231231", "20231231", "20231231"],
            "report_type": ["1", "1", "1", "2", "1"],
            "comp_type": ["1", "1", "1", "1", "1"],
            "update_flag": ["0", "0", "1", "0", "0"],
            "total_revenue": [100.0, 100.0, 120.0, 99.0, 50.0],
        }
    )
    out = etl.clean_financial_frame(df, statement_meta=True)
    # Exact duplicate and non-consolidated report_type=2 are removed; both versions survive.
    assert out.height == 3
    sub = out.filter(pl.col("symbol") == "SZ000001").sort("effective_ann_date")
    assert sub.height == 2
    assert sub["ann_date"].to_list()[0].isoformat() == "2024-04-01"
    assert sub["effective_ann_date"].to_list()[1].isoformat() == "2024-05-01"
    assert sub["total_revenue"].to_list() == [100.0, 120.0]
    assert sub["update_flag"].to_list() == ["0", "1"]
    assert out["symbol"].to_list().count("SH600519") == 1
    assert "ts_code" not in out.columns
    assert out.schema["ann_date"] == pl.Date
    assert out.schema["effective_ann_date"] == pl.Date


def test_dedupe_keeps_rows_differing_only_by_update_flag():
    df = pl.DataFrame(
        {
            "ts_code": ["600519.SH", "600519.SH", "600519.SH"],
            "ann_date": ["20240330", "20240330", "20240330"],
            "f_ann_date": ["20240330", "20240330", "20240330"],
            "end_date": ["20231231", "20231231", "20231231"],
            "report_type": ["1", "1", "1"],
            "comp_type": ["1", "1", "1"],
            "update_flag": ["0", "1", "1"],
            "total_revenue": [50.0, 50.0, 50.0],
        }
    )
    out = etl.clean_financial_frame(df, statement_meta=True)
    assert out.height == 2
    assert sorted(out["update_flag"].to_list()) == ["0", "1"]
    duped = etl.dedupe_exact(df)
    assert duped.height == 2


def test_fina_indicator_missing_pit_columns_fallback():
    df = pl.DataFrame(
        {
            "ts_code": ["000001.SZ", "000001.SZ"],
            "ann_date": ["20240401", "20240401"],
            "end_date": ["20231231", "20231231"],
            "eps": [1.0, 1.0],
        }
    )
    out = etl.clean_financial_frame(df, statement_meta=False)
    assert out.height == 1
    assert out["effective_ann_date"].to_list()[0].isoformat() == "2024-04-01"
    assert out["f_ann_date"].null_count() == 1
    assert out["update_flag"].null_count() == 1

#!/usr/bin/env python3
"""Build compact yearly Parquet sidecar under <data_root>/extra/YYYY.parquet.

Sources (read-only Tushare caches):
  - daily_basic (2008-2026): turnover_rate, turnover_rate_f, volume_ratio, pe_ttm, pb, ps_ttm, dv_ttm, total_mv, circ_mv, free_share
  - moneyflow (2010-2026): small/med/lg/elg buy/sell amounts & net_mf_amount (in 10k CNY), net_mf_vol
  - margin_detail (2010-2026): rzye, rqye, rzmre, rzche, rqmcl, rqchl, rzrqye
    (NOTE: lagged by 1 trading day when loaded into research panel to eliminate publication-time ambiguity!)
"""

from __future__ import annotations

import datetime as dt
import time
from pathlib import Path

import polars as pl

from alphalab.config import check_disk_guard, load_research_config


def _sym_expr() -> pl.Expr:
    return (pl.col("ts_code").str.slice(7, 2) + pl.col("ts_code").str.slice(0, 6)).alias("symbol")


def _date_expr() -> pl.Expr:
    return pl.col("trade_date").str.to_date("%Y%m%d").alias("date")


def main() -> None:
    t0 = time.perf_counter()
    cfg = load_research_config()
    disk = check_disk_guard(cfg, require_write_gb=1.5)
    ts_root = Path(cfg["sources"]["tushare_cache"])
    data_root = Path(cfg["paths"]["data_root"])
    extra_dir = data_root / "extra"
    extra_dir.mkdir(parents=True, exist_ok=True)

    sec_df = pl.read_parquet(data_root / "reference" / "security.parquet").filter(
        ~pl.col("board").is_in(["BJ", "INDEX"])
    ).select(["symbol"])

    mf_dir = ts_root / "moneyflow"
    mg_dir = ts_root / "margin_detail"
    db_dir = ts_root / cfg["sources"]["daily_basic_dir"]

    print(f"Building {extra_dir}/ (2009-2026) | disk={disk}")
    total_mb = 0.0
    for y in range(2009, 2027):
        parts: list[pl.DataFrame] = []
        base_df = None

        db_fp = db_dir / f"{y}.parquet"
        if db_fp.exists():
            db = (
                pl.read_parquet(
                    db_fp,
                    columns=[
                        "trade_date", "ts_code",
                        "turnover_rate", "turnover_rate_f", "volume_ratio",
                        "pe_ttm", "pb", "ps_ttm", "dv_ttm",
                        "total_mv", "circ_mv", "free_share",
                    ],
                )
                .with_columns([_date_expr(), _sym_expr()])
                .drop(["trade_date", "ts_code"])
                .unique(subset=["date", "symbol"], keep="last")
                .join(sec_df, on="symbol", how="inner")
                .with_columns(
                    [
                        pl.col("turnover_rate").cast(pl.Float32),
                        pl.col("turnover_rate_f").cast(pl.Float32),
                        pl.col("volume_ratio").cast(pl.Float32),
                        pl.col("pe_ttm").cast(pl.Float32),
                        pl.col("pb").cast(pl.Float32),
                        pl.col("ps_ttm").cast(pl.Float32),
                        pl.col("dv_ttm").cast(pl.Float32),
                        pl.col("total_mv").cast(pl.Float64),
                        pl.col("circ_mv").cast(pl.Float64),
                        pl.col("free_share").cast(pl.Float64),
                    ]
                )
            )
            base_df = db

        mf_fp = mf_dir / f"{y}.parquet"
        if mf_fp.exists():
            mf = (
                pl.read_parquet(
                    mf_fp,
                    columns=[
                        "trade_date", "ts_code",
                        "buy_sm_amount", "sell_sm_amount",
                        "buy_md_amount", "sell_md_amount",
                        "buy_lg_amount", "sell_lg_amount",
                        "buy_elg_amount", "sell_elg_amount",
                        "net_mf_amount",
                    ],
                )
                .with_columns([_date_expr(), _sym_expr()])
                .drop(["trade_date", "ts_code"])
                .unique(subset=["date", "symbol"], keep="last")
                .join(sec_df, on="symbol", how="inner")
                .with_columns(
                    [
                        # Precompute compact net-flow components (10k CNY, Float32)
                        (pl.col("buy_elg_amount") - pl.col("sell_elg_amount")).cast(pl.Float32).alias("mf_net_elg"),
                        (pl.col("buy_lg_amount") - pl.col("sell_lg_amount")).cast(pl.Float32).alias("mf_net_lg"),
                        (pl.col("buy_md_amount") - pl.col("sell_md_amount")).cast(pl.Float32).alias("mf_net_md"),
                        (pl.col("buy_sm_amount") - pl.col("sell_sm_amount")).cast(pl.Float32).alias("mf_net_sm"),
                        (
                            (pl.col("buy_elg_amount") + pl.col("buy_lg_amount"))
                            - (pl.col("sell_elg_amount") + pl.col("sell_lg_amount"))
                        ).cast(pl.Float32).alias("mf_net_big"),
                        (
                            pl.col("buy_sm_amount") + pl.col("sell_sm_amount")
                            + pl.col("buy_md_amount") + pl.col("sell_md_amount")
                            + pl.col("buy_lg_amount") + pl.col("sell_lg_amount")
                            + pl.col("buy_elg_amount") + pl.col("sell_elg_amount")
                        ).cast(pl.Float32).alias("mf_gross_amt2"),
                        pl.col("net_mf_amount").cast(pl.Float32).alias("mf_net_total"),
                    ]
                )
                .select(["date", "symbol", "mf_net_elg", "mf_net_lg", "mf_net_md", "mf_net_sm", "mf_net_big", "mf_gross_amt2", "mf_net_total"])
            )
            base_df = mf if base_df is None else base_df.join(mf, on=["date", "symbol"], how="full", coalesce=True)

        mg_fp = mg_dir / f"{y}.parquet"
        if mg_fp.exists():
            mg = (
                pl.read_parquet(mg_fp, columns=["trade_date", "ts_code", "rzye", "rqye", "rzmre", "rzche", "rzrqye"])
                .with_columns([_date_expr(), _sym_expr()])
                .drop(["trade_date", "ts_code"])
                .unique(subset=["date", "symbol"], keep="last")
                .join(sec_df, on="symbol", how="inner")
                .with_columns(
                    [
                        pl.col("rzye").cast(pl.Float64).alias("mg_rzye"),
                        pl.col("rqye").cast(pl.Float64).alias("mg_rqye"),
                        (pl.col("rzmre") - pl.col("rzche")).cast(pl.Float64).alias("mg_rz_netbuy"),
                        pl.col("rzmre").cast(pl.Float64).alias("mg_rzmre"),
                        pl.col("rzrqye").cast(pl.Float64).alias("mg_rzrqye"),
                    ]
                )
                .select(["date", "symbol", "mg_rzye", "mg_rqye", "mg_rz_netbuy", "mg_rzmre", "mg_rzrqye"])
            )
            base_df = mg if base_df is None else base_df.join(mg, on=["date", "symbol"], how="full", coalesce=True)

        if base_df is not None:
            out_fp = extra_dir / f"{y}.parquet"
            base_df.sort(["date", "symbol"]).write_parquet(out_fp, compression="zstd")
            mb = out_fp.stat().st_size / (1024**2)
            total_mb += mb
            print(f"  {y}: rows={base_df.height:,}, size={mb:.1f} MB")

    print(f"EXTRA ETL DONE in {time.perf_counter()-t0:.1f}s | total={total_mb:.1f} MB")


if __name__ == "__main__":
    main()

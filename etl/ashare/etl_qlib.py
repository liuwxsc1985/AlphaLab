#!/usr/bin/env python3
"""One-shot ETL: convert qlib_bin + optional Tushare stk_limit/daily_basic into yearly Parquet.

Produces under <data_root>/:
  - market/YYYY.parquet                  (exact post-adj prices, rounded raw prices, factor, amount_cny, volume_shares, suspension flags)
  - reference/calendar.parquet
  - reference/security.parquet
  - reference/membership.parquet         (auxiliary index constituents from qlib instruments/*.txt)
  - reference/market_status/YYYY.parquet (vendor & derived limit prices, ST-width proxy, daily_basic share/MV)
And writes a health report to <results_dir>/reports/etl_health_report.md.
"""

from __future__ import annotations

import datetime as dt
import os
import time
from pathlib import Path

import numpy as np
import polars as pl

from alphalab.config import check_disk_guard, load_research_config

INDEX_PREFIXES = ("SH000", "SZ399")
INDEX_EXACT = {"SH000300", "SH000852", "SH000905", "SH000906", "SH000985", "SZ399300"}


def read_qlib_bin(path: Path) -> tuple[int, np.ndarray]:
    arr = np.fromfile(path, dtype="<f4")
    if arr.size == 0:
        return 0, np.empty(0, dtype=np.float32)
    return int(arr[0]), arr[1:].astype(np.float32, copy=False)


def classify_board(symbol: str) -> str:
    if symbol in INDEX_EXACT:
        return "INDEX"
    if symbol.startswith("BJ"):
        return "BJ"
    if symbol.startswith(("SH688", "SH689")):
        return "STAR"
    if symbol.startswith(("SZ300", "SZ301", "SZ302")):
        return "CHINEXT"
    if symbol.startswith("SH60"):
        return "MAIN_SH"
    if symbol.startswith(("SZ000", "SZ001", "SZ002", "SZ003")):
        return "MAIN_SZ"
    if symbol.startswith(INDEX_PREFIXES):
        return "INDEX"
    return "OTHER"


def ts_code_to_symbol(ts_code: str) -> str:
    """Convert '000001.SZ' -> 'SZ000001'."""
    code, exch = ts_code.split(".")
    return f"{exch.upper()}{code}"


def parse_instruments_file(path: Path, index_name: str) -> pl.DataFrame:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split("\t")
        if len(parts) < 3:
            continue
        rows.append(
            {
                "index_name": index_name,
                "symbol": parts[0].upper(),
                "start_date": dt.date.fromisoformat(parts[1]),
                "end_date": dt.date.fromisoformat(parts[2]),
            }
        )
    if not rows:
        return pl.DataFrame(
            schema={"index_name": pl.String, "symbol": pl.String, "start_date": pl.Date, "end_date": pl.Date}
        )
    return pl.DataFrame(rows)


def derive_limit_pct(board: np.ndarray, date_int: np.ndarray) -> np.ndarray:
    """Vectorized regular (non-ST) daily price limit ratio."""
    pct = np.full(len(board), 0.10, dtype=np.float64)
    is_star = board == "STAR"
    is_chinext = board == "CHINEXT"
    pct[is_star & (date_int >= 20190722)] = 0.20
    pct[is_chinext & (date_int >= 20200824)] = 0.20
    pct[(board == "BJ") | (board == "INDEX")] = np.nan
    return pct


def round_half_up_cents(arr: np.ndarray) -> np.ndarray:
    """Exchange-style rounding to 0.01 CNY (round half up for positive prices)."""
    return np.floor(arr * 100.0 + 0.5) / 100.0


def build_reference_and_market(cfg: dict) -> None:
    t0 = time.perf_counter()
    disk_stats = check_disk_guard(cfg, require_write_gb=2.0)

    qlib_env = os.environ.get("ALPHALAB_QLIB_BIN") or os.environ.get("ALPHALAB_QLIB_DIR")
    qlib_root = Path(qlib_env).expanduser() if qlib_env and qlib_env.strip() else Path(cfg["sources"]["qlib_bin"])
    data_root = Path(cfg["paths"]["data_root"])
    market_dir = data_root / "market"
    ref_dir = data_root / "reference"
    status_dir = ref_dir / "market_status"
    report_path = Path(cfg["paths"]["results_dir"]) / "reports" / "etl_health_report.md"

    market_dir.mkdir(parents=True, exist_ok=True)
    ref_dir.mkdir(parents=True, exist_ok=True)
    status_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Calendar
    cal_strs = (qlib_root / "calendars" / "day.txt").read_text(encoding="utf-8").strip().splitlines()
    cal_dates = np.array([dt.date.fromisoformat(s) for s in cal_strs], dtype="object")
    cal_df = pl.DataFrame(
        {
            "date": pl.Series(cal_strs).str.to_date("%Y-%m-%d"),
            "cal_idx": np.arange(len(cal_strs), dtype=np.int32),
            "year": np.array([int(s[:4]) for s in cal_strs], dtype=np.int16),
        }
    )
    cal_df.write_parquet(ref_dir / "calendar.parquet", compression="zstd")
    n_days = len(cal_strs)
    cal_year = np.array([int(s[:4]) for s in cal_strs], dtype=np.int16)
    cal_date_arr = cal_df["date"].to_numpy()

    # 2. All instruments & board classification
    all_lines = (qlib_root / "instruments" / "all.txt").read_text(encoding="utf-8").strip().splitlines()
    all_entries = []
    for line in all_lines:
        parts = line.strip().split("\t")
        if len(parts) >= 3:
            all_entries.append((parts[0].upper(), parts[1], parts[2]))

    # Load stock_basic metadata (read-only)
    ts_root = Path(cfg["sources"]["tushare_cache"])
    sb_path = ts_root / cfg["sources"]["stock_basic_file"]
    sb_map: dict[str, dict] = {}
    if sb_path.exists():
        sb = pl.read_parquet(sb_path)
        for row in sb.iter_rows(named=True):
            sym = ts_code_to_symbol(row["ts_code"])
            sb_map[sym] = row

    # Auxiliary membership
    mem_frames = []
    for idx_name in ("csi300", "csi500", "csi800", "csi1000", "csi1800"):
        p = qlib_root / "instruments" / f"{idx_name}.txt"
        if p.exists():
            mem_frames.append(parse_instruments_file(p, idx_name))
    if mem_frames:
        pl.concat(mem_frames).write_parquet(ref_dir / "membership.parquet", compression="zstd")

    # 3. Read qlib_bin into per-year buckets (avoid holding full multi-year raw table twice)
    features_dir = qlib_root / "features"
    fields = ("open", "high", "low", "close", "vwap", "volume", "amount", "factor")

    sec_rows = []
    year_chunks: dict[int, list[dict[str, np.ndarray]]] = {}
    index_chunks: list[dict[str, np.ndarray]] = []
    round_err_stats = {"total": 0, "gt_0004": 0, "gt_0004_pre2016": 0, "total_pre2016": 0, "max_err": 0.0}
    sample_exdiv: list[str] = []

    print(f"Reading qlib_bin: {len(all_entries)} symbols, {n_days} days ({cal_strs[0]}..{cal_strs[-1]})...")
    for i, (sym, q_start, q_end) in enumerate(all_entries):
        board = classify_board(sym)
        sdir = features_dir / sym.lower()
        if not sdir.exists():
            continue

        raw_map: dict[str, np.ndarray] = {}
        start_idx = None
        end_idx = None
        for f in fields:
            fp = sdir / f"{f}.day.bin"
            if not fp.exists():
                continue
            si, vals = read_qlib_bin(fp)
            if vals.size == 0:
                continue
            ei = min(si + vals.size, n_days)
            vals = vals[: ei - si]
            raw_map[f] = vals
            start_idx = si if start_idx is None else min(start_idx, si)
            end_idx = ei if end_idx is None else max(end_idx, ei)

        if start_idx is None or "close" not in raw_map or "factor" not in raw_map:
            continue

        # Align all fields to [start_idx, end_idx)
        length = end_idx - start_idx
        aligned: dict[str, np.ndarray] = {}
        for f in fields:
            arr = np.full(length, np.nan, dtype=np.float32)
            fp = sdir / f"{f}.day.bin"
            if fp.exists():
                si, vals = read_qlib_bin(fp)
                if vals.size > 0:
                    ei = min(si + vals.size, end_idx)
                    if ei > si:
                        arr[si - start_idx : ei - start_idx] = vals[: ei - start_idx]
            aligned[f] = arr

        close_adj = aligned["close"]
        factor = aligned["factor"]
        # Forward-fill factor across NaN if any
        if np.isnan(factor).any():
            last_f = np.nan
            for k in range(length):
                if np.isfinite(factor[k]):
                    last_f = factor[k]
                elif np.isfinite(last_f):
                    factor[k] = last_f

        valid_close = np.isfinite(close_adj) & np.isfinite(factor) & (factor > 0)
        if not valid_close.any():
            continue

        first_valid = int(np.argmax(valid_close))
        last_valid = int(length - 1 - np.argmax(valid_close[::-1]))
        first_date_str = cal_strs[start_idx + first_valid]
        last_date_str = cal_strs[start_idx + last_valid]

        # Track stock_basic info
        sb_info = sb_map.get(sym, {})
        sb_list_raw = sb_info.get("list_date")
        if sb_list_raw and len(sb_list_raw) == 8:
            list_date = dt.date(int(sb_list_raw[:4]), int(sb_list_raw[4:6]), int(sb_list_raw[6:8]))
        else:
            list_date = dt.date.fromisoformat(first_date_str)
        delist_date = dt.date.fromisoformat(last_date_str) if last_date_str < cal_strs[-1] else None

        sec_rows.append(
            {
                "symbol": sym,
                "board": board,
                "name": sb_info.get("name"),
                "industry": sb_info.get("industry"),
                "area": sb_info.get("area"),
                "list_date": list_date,
                "qlib_first_date": dt.date.fromisoformat(first_date_str),
                "qlib_last_date": dt.date.fromisoformat(last_date_str),
                "delist_date_est": delist_date,
                "in_stock_basic": sym in sb_map,
                "n_valid_days": int(valid_close.sum()),
                "n_suspended_days": int((~valid_close[first_valid : last_valid + 1]).sum()),
            }
        )

        # Slice to [first_valid, last_valid+1]
        sl = slice(first_valid, last_valid + 1)
        g_start = start_idx + first_valid
        g_end = start_idx + last_valid + 1
        dates_slice = cal_date_arr[g_start:g_end]
        years_slice = cal_year[g_start:g_end]

        o_adj = aligned["open"][sl]
        h_adj = aligned["high"][sl]
        l_adj = aligned["low"][sl]
        c_adj = close_adj[sl]
        w_adj = aligned["vwap"][sl]
        vol = aligned["volume"][sl]
        amt = aligned["amount"][sl]
        fac = factor[sl]

        # Exact-ish raw prices rounded to 0.01 CNY
        fac64 = fac.astype(np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            o_raw_f = o_adj.astype(np.float64) / fac64
            h_raw_f = h_adj.astype(np.float64) / fac64
            l_raw_f = l_adj.astype(np.float64) / fac64
            c_raw_f = c_adj.astype(np.float64) / fac64
            w_raw_f = w_adj.astype(np.float64) / fac64

        o_raw = np.round(o_raw_f, 2).astype(np.float32)
        h_raw = np.round(h_raw_f, 2).astype(np.float32)
        l_raw = np.round(l_raw_f, 2).astype(np.float32)
        c_raw = np.round(c_raw_f, 2).astype(np.float32)
        w_raw = np.round(w_raw_f, 2).astype(np.float32)

        # Rounding audit (stocks only, exclude INDEX)
        if board not in ("INDEX", "BJ"):
            ok = np.isfinite(c_raw_f) & np.isfinite(c_raw)
            err = np.abs(c_raw_f[ok] - np.round(c_raw_f[ok], 2))
            pre16 = years_slice[ok] < 2016
            round_err_stats["total"] += int(err.size)
            round_err_stats["gt_0004"] += int((err > 0.004).sum())
            round_err_stats["total_pre2016"] += int(pre16.sum())
            round_err_stats["gt_0004_pre2016"] += int((err[pre16] > 0.004).sum())
            if err.size > 0:
                m_err = float(err.max())
                if m_err > round_err_stats["max_err"]:
                    round_err_stats["max_err"] = m_err

        # Collect 20 sample ex-div checks
        if len(sample_exdiv) < 20 and board in ("MAIN_SH", "MAIN_SZ") and len(fac) > 200:
            fac_chg = np.where(np.isfinite(fac[1:]) & np.isfinite(fac[:-1]) & (np.abs(fac[1:] / fac[:-1] - 1.0) > 0.05))[0]
            if fac_chg.size > 0:
                k = int(fac_chg[-1]) + 1
                if np.isfinite(c_adj[k]) and np.isfinite(c_adj[k - 1]) and c_adj[k - 1] > 0:
                    adj_ret = float(c_adj[k] / c_adj[k - 1] - 1.0)
                    raw_ret = float(c_raw[k] / c_raw[k - 1] - 1.0) if c_raw[k - 1] > 0 else float("nan")
                    d_str = cal_strs[g_start + k]
                    sample_exdiv.append(
                        f"| {sym} | {d_str} | {fac[k-1]:.5f} → {fac[k]:.5f} | {c_raw[k-1]:.2f} → {c_raw[k]:.2f} ({raw_ret:+.2%}) | {adj_ret:+.2%} |"
                    )

        # Convert amount (thousand CNY -> CNY) and volume (raw lots = vol * factor -> shares = *100)
        amt_cny = (amt.astype(np.float64) * 1000.0)
        vol_shares_f = np.round(vol.astype(np.float64) * fac64 * 100.0)
        vol_shares = np.where(np.isfinite(vol_shares_f), vol_shares_f, 0.0).astype(np.int64)
        is_susp = ~np.isfinite(c_adj)
        is_zero_vol = (~is_susp) & (vol_shares == 0)

        # prev_close_raw and ref_price across valid days (strictly causal)
        prev_c_raw = np.full(len(c_raw), np.nan, dtype=np.float32)
        ref_price = np.full(len(c_raw), np.nan, dtype=np.float32)
        last_cr = np.nan
        last_fac = np.nan
        for k in range(len(c_raw)):
            if np.isfinite(last_cr) and np.isfinite(last_fac) and np.isfinite(fac[k]) and fac[k] > 0:
                prev_c_raw[k] = last_cr
                rp = (float(last_cr) * float(last_fac)) / float(fac[k])
                ref_price[k] = np.floor(rp * 100.0 + 0.5) / 100.0
            if np.isfinite(c_raw[k]) and np.isfinite(fac[k]):
                last_cr = float(c_raw[k])
                last_fac = float(fac[k])

        sym_arr = np.full(len(dates_slice), sym, dtype=object)
        payload = {
            "date": dates_slice,
            "symbol": sym_arr,
            "open_adj": o_adj,
            "high_adj": h_adj,
            "low_adj": l_adj,
            "close_adj": c_adj,
            "vwap_adj": w_adj,
            "factor": fac,
            "open_raw": o_raw,
            "high_raw": h_raw,
            "low_raw": l_raw,
            "close_raw": c_raw,
            "vwap_raw": w_raw,
            "prev_close_raw": prev_c_raw,
            "ref_price": ref_price,
            "amount_cny": amt_cny,
            "volume_shares": vol_shares,
            "is_suspended": is_susp,
            "is_zero_volume": is_zero_vol,
        }

        if board == "INDEX":
            index_chunks.append(payload)
            continue

        # Split by calendar year
        uniq_years, idx_start = np.unique(years_slice, return_index=True)
        for yi, y in enumerate(uniq_years):
            y_int = int(y)
            s = int(idx_start[yi])
            e = int(idx_start[yi + 1]) if yi + 1 < len(uniq_years) else len(years_slice)
            part = {k: v[s:e] for k, v in payload.items()}
            year_chunks.setdefault(y_int, []).append(part)

        if (i + 1) % 1000 == 0:
            print(f"  parsed {i+1}/{len(all_entries)} symbols ({time.perf_counter()-t0:.1f}s)")

    # Write security master (explicit schema avoids Null inference when early BJ symbols miss stock_basic)
    sec_schema = {
        "symbol": pl.String,
        "board": pl.String,
        "name": pl.String,
        "industry": pl.String,
        "area": pl.String,
        "list_date": pl.Date,
        "qlib_first_date": pl.Date,
        "qlib_last_date": pl.Date,
        "delist_date_est": pl.Date,
        "in_stock_basic": pl.Boolean,
        "n_valid_days": pl.Int32,
        "n_suspended_days": pl.Int32,
    }
    sec_df = pl.DataFrame(sec_rows, schema=sec_schema).sort("symbol")
    sec_df.write_parquet(ref_dir / "security.parquet", compression="zstd")
    board_map_df = sec_df.select(["symbol", "board"])

    # Write index benchmarks
    if index_chunks:
        idx_df = pl.concat([pl.DataFrame(c) for c in index_chunks]).sort(["date", "symbol"])
        idx_df.write_parquet(ref_dir / "index_daily.parquet", compression="zstd")

    # 4. Write market/YYYY.parquet and reference/market_status/YYYY.parquet (merging Tushare caches!)
    stk_limit_dir = ts_root / cfg["sources"]["stk_limit_dir"]
    daily_basic_dir = ts_root / cfg["sources"]["daily_basic_dir"]

    total_rows = 0
    vendor_limit_matched = 0
    derived_limit_used = 0
    limit_anomaly_cnt = 0
    limit_5pct_cnt = 0
    daily_basic_matched = 0
    total_non_susp_2008 = 0
    basic_close_diff_gt_002 = 0
    basic_close_checked = 0
    yearly_summary_rows = []

    print(f"Writing {len(year_chunks)} yearly market & market_status Parquet files...")
    for y in sorted(year_chunks.keys()):
        chunks = year_chunks[y]
        df_y = pl.concat([pl.DataFrame(c) for c in chunks]).sort(["date", "symbol"])
        total_rows += df_y.height

        # Market table (keep clean core OHLCVA + factor + raw + flags)
        market_cols = [
            "date",
            "symbol",
            "open_adj",
            "high_adj",
            "low_adj",
            "close_adj",
            "vwap_adj",
            "factor",
            "open_raw",
            "high_raw",
            "low_raw",
            "close_raw",
            "vwap_raw",
            "amount_cny",
            "volume_shares",
            "is_suspended",
            "is_zero_volume",
        ]
        df_y.select(market_cols).write_parquet(market_dir / f"{y}.parquet", compression="zstd")

        # Market status table: prev_close_raw, ref_price, derived & vendor limits, daily_basic
        st_df = df_y.select(
            ["date", "symbol", "prev_close_raw", "ref_price", "close_raw", "is_suspended"]
        ).join(board_map_df, on="symbol", how="left")

        date_int = (
            st_df["date"].dt.year().cast(pl.Int32) * 10000
            + st_df["date"].dt.month().cast(pl.Int32) * 100
            + st_df["date"].dt.day().cast(pl.Int32)
        ).to_numpy()
        boards = st_df["board"].to_numpy()
        rp_arr = st_df["ref_price"].to_numpy().astype(np.float64)
        pct_arr = derive_limit_pct(boards, date_int)
        up_der = np.where(np.isfinite(rp_arr) & np.isfinite(pct_arr), round_half_up_cents(rp_arr * (1.0 + pct_arr)), np.nan)
        dn_der = np.where(np.isfinite(rp_arr) & np.isfinite(pct_arr), round_half_up_cents(rp_arr * (1.0 - pct_arr)), np.nan)
        st_df = st_df.with_columns(
            [
                pl.Series("up_limit_derived", up_der.astype(np.float32)),
                pl.Series("down_limit_derived", dn_der.astype(np.float32)),
            ]
        )

        # Merge vendor stk_limit if exists
        sl_file = stk_limit_dir / f"{y}.parquet"
        if sl_file.exists():
            sl_raw = pl.read_parquet(sl_file, columns=["trade_date", "ts_code", "up_limit", "down_limit"])
            sl_clean = (
                sl_raw.with_columns(
                    [
                        pl.col("trade_date").str.to_date("%Y%m%d").alias("date"),
                        (pl.col("ts_code").str.slice(7, 2) + pl.col("ts_code").str.slice(0, 6)).alias("symbol"),
                        pl.col("up_limit").cast(pl.Float32).alias("up_limit_vendor"),
                        pl.col("down_limit").cast(pl.Float32).alias("down_limit_vendor"),
                    ]
                )
                .select(["date", "symbol", "up_limit_vendor", "down_limit_vendor"])
                .unique(subset=["date", "symbol"], keep="last")
            )
            st_df = st_df.join(sl_clean, on=["date", "symbol"], how="left")
        else:
            st_df = st_df.with_columns(
                [
                    pl.lit(None, dtype=pl.Float32).alias("up_limit_vendor"),
                    pl.lit(None, dtype=pl.Float32).alias("down_limit_vendor"),
                ]
            )

        # Resolve final up_limit / down_limit & limit_source
        st_df = st_df.with_columns(
            [
                pl.when(pl.col("up_limit_vendor").is_not_null() & pl.col("up_limit_vendor").is_finite() & (pl.col("up_limit_vendor") > 0))
                .then(pl.col("up_limit_vendor"))
                .otherwise(pl.col("up_limit_derived"))
                .alias("up_limit"),
                pl.when(pl.col("down_limit_vendor").is_not_null() & pl.col("down_limit_vendor").is_finite() & (pl.col("down_limit_vendor") > 0))
                .then(pl.col("down_limit_vendor"))
                .otherwise(pl.col("down_limit_derived"))
                .alias("down_limit"),
                pl.when(pl.col("up_limit_vendor").is_not_null() & pl.col("up_limit_vendor").is_finite() & (pl.col("up_limit_vendor") > 0))
                .then(pl.lit("vendor"))
                .when(pl.col("up_limit_derived").is_not_null() & pl.col("up_limit_derived").is_finite() & (pl.col("up_limit_derived") > 0))
                .then(pl.lit("derived"))
                .otherwise(pl.lit("none"))
                .alias("limit_source"),
            ]
        )

        # Infer 5% ST limit band from vendor stk_limit vs ref_price (for Main board diagnostic/guard!)
        st_df = st_df.with_columns(
            [
                (
                    (pl.col("limit_source") == "vendor")
                    & (pl.col("board").is_in(["MAIN_SH", "MAIN_SZ"]))
                    & pl.col("ref_price").is_finite()
                    & (pl.col("ref_price") > 0)
                    & ((pl.col("up_limit") / pl.col("ref_price") - 1.0).is_between(0.042, 0.058))
                )
                .fill_null(False)
                .alias("limit_is_5pct"),
                (
                    (~pl.col("is_suspended"))
                    & pl.col("up_limit").is_finite()
                    & pl.col("down_limit").is_finite()
                    & pl.col("close_raw").is_finite()
                    & (
                        (pl.col("close_raw") > pl.col("up_limit") + 0.015)
                        | (pl.col("close_raw") < pl.col("down_limit") - 0.015)
                    )
                )
                .fill_null(False)
                .alias("limit_anomaly"),
            ]
        )

        # Merge vendor daily_basic if exists
        db_file = daily_basic_dir / f"{y}.parquet"
        db_cols = ["total_share", "float_share", "total_mv", "circ_mv", "turnover_rate", "turnover_rate_f", "basic_close"]
        if db_file.exists():
            db_raw = pl.read_parquet(
                db_file,
                columns=["trade_date", "ts_code", "close", "turnover_rate", "turnover_rate_f", "total_share", "float_share", "total_mv", "circ_mv"],
            )
            db_clean = (
                db_raw.with_columns(
                    [
                        pl.col("trade_date").str.to_date("%Y%m%d").alias("date"),
                        (pl.col("ts_code").str.slice(7, 2) + pl.col("ts_code").str.slice(0, 6)).alias("symbol"),
                        pl.col("close").cast(pl.Float32).alias("basic_close"),
                        pl.col("turnover_rate").cast(pl.Float32),
                        pl.col("turnover_rate_f").cast(pl.Float32),
                        pl.col("total_share").cast(pl.Float64),
                        pl.col("float_share").cast(pl.Float64),
                        pl.col("total_mv").cast(pl.Float64),
                        pl.col("circ_mv").cast(pl.Float64),
                    ]
                )
                .select(["date", "symbol"] + db_cols)
                .unique(subset=["date", "symbol"], keep="last")
            )
            st_df = st_df.join(db_clean, on=["date", "symbol"], how="left")
        else:
            st_df = st_df.with_columns([pl.lit(None, dtype=pl.Float64).alias(c) for c in db_cols])

        # Save market_status/YYYY.parquet
        out_cols = [
            "date",
            "symbol",
            "prev_close_raw",
            "ref_price",
            "up_limit",
            "down_limit",
            "up_limit_vendor",
            "down_limit_vendor",
            "up_limit_derived",
            "down_limit_derived",
            "limit_source",
            "limit_is_5pct",
            "limit_anomaly",
        ] + db_cols
        st_df.select(out_cols).write_parquet(status_dir / f"{y}.parquet", compression="zstd")

        # Year diagnostics (A-share non-BJ, non-suspended)
        ash = st_df.filter((pl.col("board") != "BJ") & (~pl.col("is_suspended")))
        v_cnt = int((ash["limit_source"] == "vendor").sum())
        d_cnt = int((ash["limit_source"] == "derived").sum())
        anom_cnt = int(ash["limit_anomaly"].sum())
        st5_cnt = int(ash["limit_is_5pct"].sum())
        db_cnt = int(ash["total_mv"].is_not_null().sum())
        bc_ok = ash.filter(pl.col("basic_close").is_not_null() & pl.col("basic_close").is_finite() & pl.col("close_raw").is_finite())
        bc_diff = int(((bc_ok["close_raw"] - bc_ok["basic_close"]).abs() > 0.02).sum()) if bc_ok.height > 0 else 0
        n_ash = ash.height
        if y >= 2008:
            vendor_limit_matched += v_cnt
            derived_limit_used += d_cnt
            limit_anomaly_cnt += anom_cnt
            limit_5pct_cnt += st5_cnt
            daily_basic_matched += db_cnt
            total_non_susp_2008 += n_ash
            basic_close_checked += bc_ok.height
            basic_close_diff_gt_002 += bc_diff

        yearly_summary_rows.append(
            f"| {y} | {df_y.height:,} | {n_ash:,} | {v_cnt/max(n_ash,1):.1%} | {st5_cnt:,} | {anom_cnt:,} | {db_cnt/max(n_ash,1):.1%} |"
        )

    # Calculate disk usage
    def dir_mb(p: Path) -> float:
        return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / (1024**2)

    elapsed = time.perf_counter() - t0
    market_mb = dir_mb(market_dir)
    ref_mb = dir_mb(ref_dir)

    board_counts = sec_df.group_by("board").len().sort("board").to_dicts()
    board_summary = ", ".join(f"{r['board']}={r['len']}" for r in board_counts)
    in_sb_cnt = int(sec_df["in_stock_basic"].sum())

    report_lines = [
        "# AlphaLab ETL 体检报告",
        "",
        f"- 生成时间：{dt.datetime.now().isoformat(timespec='seconds')}",
        f"- 耗时：{elapsed:.1f} s",
        f"- 交易日：{cal_strs[0]} ~ {cal_strs[-1]}（{n_days:,} 天）",
        f"- 证券总数：{sec_df.height}（{board_summary}）",
        f"- `stock_basic` 命中：{in_sb_cnt} / {sec_df.height}（未命中的主要为早期退市或指数）",
        f"- 落盘体积：`market/` = {market_mb:.1f} MB，`reference/` = {ref_mb:.1f} MB，合计 = {market_mb + ref_mb:.1f} MB",
        f"- 磁盘快照：{disk_stats}",
        "",
        "## 1. 复权价反算 `raw_close` 舍入误差体检（非 BJ / 非指数）",
        "",
        f"- 总样本：{round_err_stats['total']:,}",
        f"- `|raw_f - round(raw_f, 2)| > 0.004`：{round_err_stats['gt_0004']:,}（{round_err_stats['gt_0004']/max(round_err_stats['total'],1):.2%}）",
        f"- 其中 2016 前：`{round_err_stats['gt_0004_pre2016']:,} / {round_err_stats['total_pre2016']:,}`（{round_err_stats['gt_0004_pre2016']/max(round_err_stats['total_pre2016'],1):.2%}）",
        f"- 最大误差：{round_err_stats['max_err']:.5f}",
        "",
        "> 引擎计算一律使用精确 `*_adj` 字段（原样保留 qlib 后复权 float32），仅在涨跌停与价格过滤时使用 `*_raw`。",
        "",
        "## 2. 2008–2026 涨跌停与 `daily_basic` 对齐汇总（沪深非停牌）",
        "",
        f"- `stk_limit` 供应商命中率：{vendor_limit_matched/max(total_non_susp_2008,1):.2%}（{vendor_limit_matched:,} / {total_non_susp_2008:,}）",
        f"- 退回规则推导：{derived_limit_used:,}",
        f"- 主板 5% 涨跌幅识别（ST 代理 `limit_is_5pct`）：{limit_5pct_cnt:,} 股日",
        f"- 涨跌停突破异常（`limit_anomaly`，多为新股/复牌/特殊规则）：{limit_anomaly_cnt:,} 股日（{limit_anomaly_cnt/max(total_non_susp_2008,1):.3%}）",
        f"- `daily_basic` 市值/股本命中率：{daily_basic_matched/max(total_non_susp_2008,1):.2%}",
        f"- `|close_raw - basic_close| > 0.02` 交叉差异：{basic_close_diff_gt_002:,} / {basic_close_checked:,}（{basic_close_diff_gt_002/max(basic_close_checked,1):.4%}）",
        "",
        "| 年份 | 总行数(含BJ) | 沪深非停牌 | stk_limit命中率 | 主板5%档股日 | 涨跌停异常 | daily_basic命中率 |",
        "|---:|---:|---:|---:|---:|---:|---:|",
        *yearly_summary_rows,
        "",
        "## 3. 20 只股票除权日复权连续性抽查",
        "",
        "| 代码 | 日期 | factor 变化 | raw_close 变化 | adj_close 收益 |",
        "|---|---|---|---|---|",
        *sample_exdiv,
        "",
    ]
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"ETL DONE in {elapsed:.1f}s | market={market_mb:.1f}MB, ref={ref_mb:.1f}MB | report={report_path}")


def main() -> None:
    cfg = load_research_config()
    build_reference_and_market(cfg)


if __name__ == "__main__":
    main()

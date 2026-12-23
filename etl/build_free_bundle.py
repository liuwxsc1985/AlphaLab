#!/usr/bin/env python
"""Pure-local schema adapter that turns the zero-cost raw feeds into AlphaLab tables.

No network access and no ``akshare`` / ``baostock`` imports: only
``pandas`` / ``numpy`` / ``pyarrow`` are used.

Inputs under ``--data-root`` (all optional except ``market/``):
  - ``market/YYYY.parquet``                    Qlib-converted prices (etl_qlib.py)
  - ``reference/security.parquet``             board / symbol metadata (optional)
  - ``raw/baostock/daily/<SYMBOL>.parquet``    is_st, turn, peTTM, pbMRQ, psTTM, pcfNcfTTM, preclose
  - ``raw/baostock/shares/<SYMBOL>.parquet``   quarterly totalShare / liqaShare (pubDate)
  - ``financial_ak/{yjbb,balancesheet,income,cashflow}.parquet``
  - ``pledge_raw/YYYY-MM-DD.parquet``          weekly pledge ratio snapshots
  - ``etf_daily/<symbol>.parquet``             core ETF daily bars

Outputs under ``--out-root`` (defaults to ``--data-root``):
  - ``reference/market_status/YYYY.parquet``   is_st + rounded +/-5% / +/-10% / +/-20% limits
  - ``extra/YYYY.parquet``                     valuation / turnover / causal market_cap / pledge
  - ``pit_daily/YYYY.parquet``                 strict PIT (effective_ann_date < trade_date)
  - ``dip_compat/val.parquet``                 DIP-compatible valuation panel
  - ``dip_compat/pledge.parquet``              DIP-compatible causal pledged-ratio panel
  - ``dip_compat/etf_daily/<code>.csv``        DIP ETF rotation CSV cache

Safety: existing output files are NEVER overwritten unless ``--overwrite`` is
passed (each file is skipped individually, preserving bytes and mtime).

Causality rules:
  - ``financial_ak`` PIT merge is strictly ``effective_ann_date < trade_date``.
  - Weekly pledge snapshots are forward-filled with ``snapshot_date <= trade_date``.
  - BaoStock quarterly shares are merged as-of publication ``date <= trade_date``;
    financial_ak balance-sheet share capital fallback is strict ``< trade_date``.
  - ``market_cap = close_raw * total_share``; left null when shares are missing.

Examples::

    python etl/build_free_bundle.py --dry-run
    python etl/build_free_bundle.py
    python etl/build_free_bundle.py --out-root data/free_bundle
    python etl/build_free_bundle.py --overwrite
    python etl/build_free_bundle.py --self-test
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]

INDEX_PREFIXES = ("SH000", "SZ399")
INDEX_EXACT = {"SH000300", "SH000852", "SH000905", "SH000906", "SH000985", "SZ399300"}

PIT_VALUE_COLS: tuple[str, ...] = (
    "roe_dt",
    "roa",
    "ocf_to_debt",
    "ocf_to_shortdebt",
    "debt_to_assets",
    "grossprofit_margin",
    "dt_netprofit_yoy",
    "profit_dedt",
    "total_assets",
    "goodwill",
    "accounts_receiv",
    "total_hldr_eqy_exc_min_int",
    "n_cashflow_act",
    "n_income_attr_p",
    "eps",
    "bps",
    "ocfps",
    "total_liab",
    "total_revenue",
)

STATUS_COLUMNS: tuple[str, ...] = (
    "date",
    "symbol",
    "prev_close_raw",
    "ref_price",
    "close_raw",
    "is_suspended",
    "board",
    "is_st",
    "up_limit",
    "down_limit",
    "up_limit_vendor",
    "down_limit_vendor",
    "up_limit_derived",
    "down_limit_derived",
    "limit_pct",
    "limit_source",
    "limit_is_5pct",
    "limit_anomaly",
    "total_share",
    "float_share",
    "total_mv",
    "circ_mv",
    "market_cap",
    "circ_market_cap",
    "turnover_rate",
    "pe_ttm",
    "pb",
    "ps_ttm",
    "pcf_ncf_ttm",
)

EXTRA_COLUMNS: tuple[str, ...] = (
    "date",
    "symbol",
    "close_raw",
    "pe_ttm",
    "pb",
    "ps_ttm",
    "pcf_ocf_ttm",
    "pcf_ncf_ttm",
    "turn",
    "turnover_rate",
    "turnover_rate_f",
    "volume_ratio",
    "dv_ttm",
    "total_share",
    "float_share",
    "market_cap",
    "circ_market_cap",
    "pledge_ratio",
    "pledge_shares",
    "pledge_count",
    "pledge_snapshot_date",
    "is_st",
    "trade_status",
)

VAL_COLUMNS: tuple[str, ...] = (
    "instrument",
    "TRADE_DATE",
    "CLOSE_PRICE",
    "PE_TTM",
    "PB_MRQ",
    "PS_TTM",
    "PCF_OCF_TTM",
    "TOTAL_MARKET_CAP",
    "NOTLIMITED_MARKETCAP_A",
    "TOTAL_SHARE",
    "FLOAT_SHARE",
    "TURNOVER_RATE",
    "IS_ST",
)

PLEDGE_DIP_COLUMNS: tuple[str, ...] = (
    "instrument",
    "TRADE_DATE",
    "SNAPSHOT_DATE",
    "PLEDGE_RATIO",
    "PLEDGE_SHARES",
    "PLEDGE_COUNT",
)


# ---------------------------------------------------------------------------
# Fundamental helpers (semantics reused from etl/ashare/etl_qlib.py)
# ---------------------------------------------------------------------------


def normalize_symbol(code: Any) -> str:
    """Normalize ``sh.600000`` / ``600000.SH`` / ``SH600000`` -> ``SH600000``."""
    s = str(code or "").strip()
    if not s:
        return ""
    low = s.lower()
    if low.startswith(("sh.", "sz.", "bj.")):
        digits = "".join(ch for ch in low[3:] if ch.isdigit())
        return f"{low[:2].upper()}{digits.zfill(6)[-6:]}" if digits else ""
    up = s.upper()
    if up.startswith(("SH", "SZ", "BJ")) and len(up) >= 8:
        digits = "".join(ch for ch in up[2:] if ch.isdigit())
        return f"{up[:2]}{digits.zfill(6)[-6:]}" if digits else ""
    if "." in s:
        left, right = s.split(".", 1)
        if right.upper() in ("SH", "SZ", "BJ"):
            digits = "".join(ch for ch in left if ch.isdigit())
            return f"{right.upper()}{digits.zfill(6)[-6:]}" if digits else ""
        if left.upper() in ("SH", "SZ", "BJ"):
            digits = "".join(ch for ch in right if ch.isdigit())
            return f"{left.upper()}{digits.zfill(6)[-6:]}" if digits else ""
    digits = "".join(ch for ch in s if ch.isdigit())
    if not digits:
        return ""
    d6 = digits.zfill(6)[-6:]
    if d6.startswith(("6", "9")):
        return f"SH{d6}"
    if d6.startswith(("4", "8")):
        return f"BJ{d6}"
    return f"SZ{d6}"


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


def round_half_up_cents(arr: Any) -> np.ndarray:
    """Exchange-style rounding to 0.01 CNY (round half up for positive prices)."""
    a = np.asarray(arr, dtype=np.float64)
    return np.floor(a * 100.0 + 0.5) / 100.0


def derive_limit_pct(board: np.ndarray, date_int: np.ndarray, is_st: np.ndarray | None = None) -> np.ndarray:
    """Vectorized regular/ST daily price-limit ratio.

    Mainboard non-ST 10%, mainboard ST 5%, STAR from 2019-07-22 20%,
    ChiNext from 2020-08-24 20%, BJ / INDEX NaN.
    """
    boards = np.asarray(board, dtype=object)
    dates = np.asarray(date_int, dtype=np.int64)
    pct = np.full(len(boards), 0.10, dtype=np.float64)
    is_star = boards == "STAR"
    is_chinext = boards == "CHINEXT"
    pct[is_star & (dates >= 20190722)] = 0.20
    pct[is_chinext & (dates >= 20200824)] = 0.20
    if is_st is not None:
        st_arr = np.asarray(is_st, dtype=bool)
        main_st = st_arr & ((boards == "MAIN_SH") | (boards == "MAIN_SZ"))
        pct[main_st] = 0.05
    pct[(boards == "BJ") | (boards == "INDEX")] = np.nan
    return pct


def _date_ints(dates: pd.Series) -> np.ndarray:
    dt_series = pd.to_datetime(dates)
    return (
        dt_series.dt.year.to_numpy(dtype=np.int64) * 10000
        + dt_series.dt.month.to_numpy(dtype=np.int64) * 100
        + dt_series.dt.day.to_numpy(dtype=np.int64)
    )


def _pick_col(columns: list[str], candidates: tuple[str, ...], contains: tuple[str, ...] = (), exclude: tuple[str, ...] = ()) -> str | None:
    for cand in candidates:
        if cand in columns:
            return cand
    for cand in contains:
        for col in columns:
            if cand in str(col) and not any(ex in str(col) for ex in exclude):
                return str(col)
    return None


def _normalize_bool_series(series: pd.Series) -> pd.Series:
    def conv(v: Any) -> Any:
        if v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NA:
            return pd.NA
        if isinstance(v, (bool, np.bool_)):
            return bool(v)
        if isinstance(v, (int, float, np.integer, np.floating)):
            if v != v:
                return pd.NA
            return bool(v) if v in (0, 1) else pd.NA
        s = str(v).strip().lower()
        if s in ("1", "1.0", "true", "t", "yes"):
            return True
        if s in ("0", "0.0", "false", "f", "no"):
            return False
        return pd.NA

    return pd.array([conv(v) for v in series.tolist()], dtype="boolean")


def _to_date64(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce").dt.normalize()


def _with_date_objects(df: pd.DataFrame, col: str = "date") -> pd.DataFrame:
    out = df.copy()
    if col in out.columns:
        out[col] = pd.to_datetime(out[col]).dt.date
    return out


# ---------------------------------------------------------------------------
# Input loaders
# ---------------------------------------------------------------------------


def _load_board_map(data_root: Path) -> dict[str, str]:
    fp = data_root / "reference" / "security.parquet"
    if not fp.exists():
        return {}
    try:
        sec = pd.read_parquet(fp)
    except Exception:
        return {}
    if "symbol" not in sec.columns:
        return {}
    board_map: dict[str, str] = {}
    has_board = "board" in sec.columns
    for _, row in sec.iterrows():
        sym = normalize_symbol(row["symbol"])
        if not sym:
            continue
        b = str(row["board"]) if has_board and pd.notna(row["board"]) else classify_board(sym)
        board_map[sym] = b
    return board_map


def _baostock_paths(data_root: Path, subdirs: tuple[str, ...]) -> list[Path]:
    """Collect cached Parquet files under ``raw/baostock/<subdir>`` plus direct files."""
    bdir = data_root / "raw" / "baostock"
    if not bdir.exists():
        return []
    found: list[Path] = []
    for sub in subdirs:
        d = bdir / sub
        if d.is_dir():
            found.extend(sorted(d.glob("*.parquet")))
    found.extend(sorted(p for p in bdir.glob("*.parquet") if p.is_file()))
    seen: set[str] = set()
    uniq: list[Path] = []
    for p in found:
        key = str(p.resolve())
        if key not in seen and p.is_file():
            seen.add(key)
            uniq.append(p)
    return uniq


def _load_baostock_daily(data_root: Path) -> pd.DataFrame:
    """Read all cached per-symbol BaoStock daily Parquets (accepts snake/camel case)."""
    empty = pd.DataFrame(
        columns=["date", "symbol", "is_st", "turn", "pe_ttm", "pb_mrq", "ps_ttm", "pcf_ncf_ttm", "preclose", "trade_status"]
    )
    frames: list[pd.DataFrame] = []
    for fp in _baostock_paths(data_root, ("daily",)):
        try:
            raw = pd.read_parquet(fp)
        except Exception:
            continue
        if raw is None or len(raw) == 0:
            continue
        cols = [str(c) for c in raw.columns]
        if _pick_col(cols, ("is_st", "isST", "turn", "pe_ttm", "peTTM", "pb_mrq", "pbMRQ", "ps_ttm", "psTTM")) is None:
            continue
        src = {str(c): c for c in raw.columns}
        out = pd.DataFrame(index=raw.index)
        date_col = _pick_col(cols, ("date", "trade_date", "TRADE_DATE"))
        if date_col is None:
            continue
        out["date"] = _to_date64(raw[src[date_col]])
        sym_col = _pick_col(cols, ("symbol", "code", "ts_code"))
        if sym_col is not None:
            out["symbol"] = raw[src[sym_col]].map(normalize_symbol)
        else:
            out["symbol"] = normalize_symbol(fp.stem)
        mapping = {
            "is_st": ("is_st", "isST", "st"),
            "turn": ("turn", "turnover"),
            "pe_ttm": ("pe_ttm", "peTTM"),
            "pb_mrq": ("pb_mrq", "pbMRQ", "pb"),
            "ps_ttm": ("ps_ttm", "psTTM"),
            "pcf_ncf_ttm": ("pcf_ncf_ttm", "pcfNcfTTM"),
            "preclose": ("preclose", "pre_close"),
            "trade_status": ("trade_status", "tradestatus"),
        }
        for target, cands in mapping.items():
            c = _pick_col(cols, cands)
            if c is None:
                out[target] = np.nan
            elif target == "is_st":
                out[target] = raw[src[c]]
            elif target == "trade_status":
                out[target] = pd.to_numeric(raw[src[c]], errors="coerce")
            else:
                out[target] = pd.to_numeric(raw[src[c]], errors="coerce").astype("float64")
        out = out[out["date"].notna() & (out["symbol"].astype(str) != "")]
        if len(out) > 0:
            frames.append(out)
    if not frames:
        return empty
    df = pd.concat(frames, ignore_index=True)
    df["is_st"] = _normalize_bool_series(df["is_st"])
    df["trade_status"] = pd.to_numeric(df["trade_status"], errors="coerce")
    df = df.sort_values(["symbol", "date"], kind="stable").drop_duplicates(subset=["symbol", "date"], keep="last")
    return df.reset_index(drop=True)


def _load_baostock_shares(data_root: Path) -> pd.DataFrame:
    empty = pd.DataFrame(columns=["date", "symbol", "total_share", "liqa_share"])
    frames: list[pd.DataFrame] = []
    for fp in _baostock_paths(data_root, ("shares", "profit", "profit_data")):
        try:
            raw = pd.read_parquet(fp)
        except Exception:
            continue
        if raw is None or len(raw) == 0:
            continue
        cols = [str(c) for c in raw.columns]
        src = {str(c): c for c in raw.columns}
        total_col = _pick_col(cols, ("total_share", "totalShare", "shares"))
        if total_col is None:
            continue
        date_col = _pick_col(cols, ("date", "pub_date", "pubDate", "effective_date", "stat_date", "statDate"))
        liqa_col = _pick_col(cols, ("liqa_share", "liqaShare", "float_share", "floatShare"))
        if date_col is None:
            continue
        out = pd.DataFrame(
            {
                "date": _to_date64(raw[src[date_col]]),
                "symbol": raw[src[_pick_col(cols, ("symbol", "code"))]].map(normalize_symbol)
                if _pick_col(cols, ("symbol", "code")) is not None
                else normalize_symbol(fp.stem),
                "total_share": pd.to_numeric(raw[src[total_col]], errors="coerce").astype("float64"),
                "liqa_share": pd.to_numeric(raw[src[liqa_col]], errors="coerce").astype("float64")
                if liqa_col is not None
                else np.nan,
            }
        )
        out = out[out["date"].notna() & (out["symbol"].astype(str) != "") & (out["total_share"] > 0)]
        if len(out) > 0:
            frames.append(out)
    if not frames:
        return empty
    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values(["symbol", "date"], kind="stable").drop_duplicates(subset=["symbol", "date"], keep="last")
    return df.reset_index(drop=True)


def _table_events(
    path: Path,
    field_map: dict[str, tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]],
) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """Read one financial_ak table -> (normalized events, optional share capital records)."""
    if not path.exists():
        return None, None
    try:
        raw = pd.read_parquet(path)
    except Exception:
        return None, None
    if raw is None or len(raw) == 0:
        return None, None
    cols = [str(c) for c in raw.columns]
    src = {str(c): c for c in raw.columns}

    code_col = _pick_col(cols, ("symbol", "股票代码", "代码", "SECUCODE"))
    eff_col = _pick_col(cols, ("effective_ann_date", "ann_date", "公告日期", "NOTICE_DATE", "notice_date", "最新公告日期"))
    end_col = _pick_col(cols, ("end_date", "REPORT_DATE", "report_date"))
    if code_col is None or eff_col is None:
        return None, None

    out = pd.DataFrame(
        {
            "symbol": raw[src[code_col]].map(normalize_symbol),
            "end_date": _to_date64(raw[src[end_col]]) if end_col is not None else pd.NaT,
            "effective_ann_date": _to_date64(raw[src[eff_col]]),
        }
    )
    for target, (cands, contains, exclude) in field_map.items():
        c = _pick_col(cols, cands, contains, exclude)
        if c is None:
            out[target] = np.nan
        else:
            out[target] = pd.to_numeric(raw[src[c]], errors="coerce").astype("float64")
    out = out[out["symbol"].astype(str) != ""]
    out = out.dropna(subset=["effective_ann_date"])
    if len(out) == 0:
        return None, None

    share_records = None
    if "share_capital" in out.columns:
        sc = out[["symbol", "effective_ann_date", "share_capital"]].dropna()
        sc = sc[sc["share_capital"] > 0]
        if len(sc) > 0:
            share_records = sc.rename(columns={"share_capital": "total_share"}).copy()
        out = out.drop(columns=["share_capital"])
    out = out.sort_values(["symbol", "end_date", "effective_ann_date"], kind="stable")
    out = out.drop_duplicates(subset=["symbol", "end_date"], keep="first")
    return out, share_records


def _load_financial_pit(data_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    fin_dir = data_root / "financial_ak"
    yjbb_map = {
        "roe_dt": (("roe_dt", "净资产收益率", "ROEJQ"), ("净资产收益率",), ()),
        "grossprofit_margin": (("grossprofit_margin", "销售毛利率", "毛利率"), ("毛利率",), ()),
        "dt_netprofit_yoy": (("dt_netprofit_yoy", "净利润-同比增长", "净利润同比增长"), ("净利润-同比",), ()),
        "eps": (("eps", "每股收益", "EPSJB"), ("每股收益",), ()),
        "bps": (("bps", "每股净资产", "BPS"), ("每股净资产",), ()),
        "ocfps": (("ocfps", "每股经营现金流量", "每股经营现金流"), ("每股经营现金",), ()),
    }
    bs_map = {
        "total_assets": (("total_assets", "资产-总资产", "总资产"), ("总资产",), ("同比",)),
        "accounts_receiv": (("accounts_receiv", "资产-应收账款", "应收账款"), ("应收账款",), ()),
        "goodwill": (("goodwill", "商誉"), ("商誉",), ()),
        "total_hldr_eqy_exc_min_int": (
            ("total_hldr_eqy_exc_min_int", "股东权益合计", "归属于母公司股东权益合计"),
            ("股东权益合计",),
            (),
        ),
        "debt_to_assets": (("debt_to_assets", "资产负债率"), ("资产负债率",), ()),
        "total_liab": (("total_liab", "负债-总负债", "总负债"), ("总负债",), ("同比",)),
        "share_capital": (
            ("share_capital", "实收资本（或股本）", "实收资本(或股本)", "实收资本", "股本"),
            ("股本",),
            ("公积", "溢价"),
        ),
    }
    inc_map = {
        "n_income_attr_p": (("n_income_attr_p", "归属于母公司所有者的净利润", "净利润"), ("归属于母公司", "净利润"), ("同比",)),
        "total_revenue": (("total_revenue", "营业总收入", "营业收入"), ("营业总收入",), ("同比",)),
    }
    cf_map = {
        "n_cashflow_act": (
            ("n_cashflow_act", "经营现金流-现金流量净额", "经营活动产生的现金流量净额", "经营性现金流-现金流量净额"),
            ("经营", "现金流"),
            ("占比", "净现金流-净现金流"),
        ),
    }

    tables: list[pd.DataFrame] = []
    share_frames: list[pd.DataFrame] = []
    for fname, fmap in (
        ("yjbb.parquet", yjbb_map),
        ("balancesheet.parquet", bs_map),
        ("income.parquet", inc_map),
        ("cashflow.parquet", cf_map),
    ):
        events, shares = _table_events(fin_dir / fname, fmap)
        if events is not None:
            tables.append(events)
        if shares is not None:
            share_frames.append(shares)

    if not tables:
        empty = pd.DataFrame(columns=["symbol", "end_date", "effective_ann_date", *PIT_VALUE_COLS])
        return empty, pd.DataFrame(columns=["symbol", "effective_ann_date", "total_share"])

    all_cols = ["symbol", "end_date", "effective_ann_date", *PIT_VALUE_COLS]
    for tbl in tables:
        for col in all_cols:
            if col not in tbl.columns:
                tbl[col] = np.nan
    stacked = pd.concat([t[all_cols] for t in tables], ignore_index=True)
    # NOTE: groupby.first() skips NaN so each table contributes its own fields.
    eff = stacked.groupby(["symbol", "end_date"], as_index=False, sort=False)["effective_ann_date"].max()
    vals = stacked.groupby(["symbol", "end_date"], as_index=False, sort=False)[list(PIT_VALUE_COLS)].first()
    combined = eff.merge(vals, on=["symbol", "end_date"], how="left")
    # Derive ocf_to_debt (%) when both operating cash flow and total liabilities exist.
    with np.errstate(divide="ignore", invalid="ignore"):
        ocf_to_debt = np.where(
            combined["total_liab"].to_numpy(dtype=np.float64) > 0,
            combined["n_cashflow_act"].to_numpy(dtype=np.float64)
            / combined["total_liab"].to_numpy(dtype=np.float64)
            * 100.0,
            np.nan,
        )
        current = combined["ocf_to_debt"].to_numpy(dtype=np.float64)
        combined["ocf_to_debt"] = np.where(np.isfinite(current), current, ocf_to_debt)
    for col in PIT_VALUE_COLS:
        combined[col] = pd.to_numeric(combined[col], errors="coerce").astype("float64")
    combined = combined.sort_values(["symbol", "effective_ann_date", "end_date"], kind="stable")
    combined = combined.drop_duplicates(subset=["symbol", "effective_ann_date"], keep="last")

    if share_frames:
        fin_shares = pd.concat(share_frames, ignore_index=True)
        fin_shares = fin_shares.sort_values(["symbol", "effective_ann_date"], kind="stable")
        fin_shares = fin_shares.drop_duplicates(subset=["symbol", "effective_ann_date"], keep="last")
    else:
        fin_shares = pd.DataFrame(columns=["symbol", "effective_ann_date", "total_share"])
    return combined.reset_index(drop=True), fin_shares.reset_index(drop=True)


def _load_pledge_raw(data_root: Path) -> pd.DataFrame:
    pdir = data_root / "pledge_raw"
    empty = pd.DataFrame(columns=["symbol", "snapshot_date", "pledge_ratio", "pledge_shares", "pledge_count"])
    if not pdir.exists():
        return empty
    frames: list[pd.DataFrame] = []
    for fp in sorted(pdir.glob("*.parquet")):
        if not fp.is_file():
            continue
        try:
            raw = pd.read_parquet(fp)
        except Exception:
            continue
        if raw is None or len(raw) == 0:
            continue
        cols = [str(c) for c in raw.columns]
        src = {str(c): c for c in raw.columns}
        code_col = _pick_col(cols, ("symbol", "股票代码", "代码", "SECUCODE"))
        ratio_col = _pick_col(cols, ("pledge_ratio", "质押比例", "PLEDGE_RATIO"))
        date_col = _pick_col(cols, ("snapshot_date", "交易日期", "TRADE_DATE"))
        if code_col is None or ratio_col is None:
            continue
        if date_col is not None:
            snap = _to_date64(raw[src[date_col]])
        else:
            try:
                fallback_date = pd.Timestamp(dt.date.fromisoformat(fp.stem))
            except ValueError:
                continue
            snap = pd.Series([fallback_date] * len(raw), index=raw.index)
        frames.append(
            pd.DataFrame(
                {
                    "symbol": raw[src[code_col]].map(normalize_symbol),
                    "snapshot_date": snap,
                    "pledge_ratio": pd.to_numeric(raw[src[ratio_col]], errors="coerce").astype("float64"),
                    "pledge_shares": pd.to_numeric(raw[src[_pick_col(cols, ("pledge_shares", "质押股数"))]], errors="coerce").astype("float64")
                    if _pick_col(cols, ("pledge_shares", "质押股数")) is not None
                    else np.nan,
                    "pledge_count": pd.to_numeric(raw[src[_pick_col(cols, ("pledge_count", "质押笔数"))]], errors="coerce").astype("float64")
                    if _pick_col(cols, ("pledge_count", "质押笔数")) is not None
                    else np.nan,
                }
            )
        )
    if not frames:
        return empty
    df = pd.concat(frames, ignore_index=True)
    df = df[df["symbol"].astype(str) != ""].dropna(subset=["snapshot_date"])
    df = df.sort_values(["symbol", "snapshot_date"], kind="stable")
    df = df.drop_duplicates(subset=["symbol", "snapshot_date"], keep="last")
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Causal as-of merges
# ---------------------------------------------------------------------------


def _asof_merge(
    market: pd.DataFrame,
    right: pd.DataFrame,
    right_date_col: str,
    right_value_cols: list[str],
    allow_exact_matches: bool,
) -> pd.DataFrame:
    """Attach right columns to market by symbol with right_date (<= or <) market date."""
    if right is None or len(right) == 0:
        out = market[["date", "symbol"]].copy()
        for c in right_value_cols:
            out[c] = np.nan
        return out
    left = market[["date", "symbol"]].copy().reset_index(drop=True)
    left["_row"] = np.arange(len(left), dtype=np.int64)
    left = left.sort_values("date", kind="stable")
    r = right[["symbol", right_date_col, *right_value_cols]].copy()
    r = r.rename(columns={right_date_col: "_asof_date"})
    r = r.sort_values("_asof_date", kind="stable")
    merged = pd.merge_asof(
        left,
        r,
        left_on="date",
        right_on="_asof_date",
        by="symbol",
        direction="backward",
        allow_exact_matches=allow_exact_matches,
    )
    merged = merged.sort_values("_row", kind="stable")
    return merged[["date", "symbol", "_asof_date", *right_value_cols]].reset_index(drop=True)


def _prev_close_and_ref(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Strictly causal previous close raw and exchange reference price (per symbol)."""
    work = df[["symbol", "date", "close_raw", "factor"]].copy()
    work["_close_valid"] = work["close_raw"].where(np.isfinite(work["close_raw"].to_numpy(dtype=np.float64)))
    work["_factor_valid"] = work["factor"].where(
        np.isfinite(work["factor"].to_numpy(dtype=np.float64)) & (work["factor"].to_numpy(dtype=np.float64) > 0)
    )
    grp = work.groupby("symbol", sort=False)
    last_close = grp["_close_valid"].ffill()
    prev_close = last_close.groupby(work["symbol"], sort=False).shift(1)
    last_factor = grp["_factor_valid"].ffill()
    prev_factor = last_factor.groupby(work["symbol"], sort=False).shift(1)
    cur_factor = work["factor"].to_numpy(dtype=np.float64)
    pc = pd.to_numeric(prev_close, errors="coerce").to_numpy(dtype=np.float64)
    pf = pd.to_numeric(prev_factor, errors="coerce").to_numpy(dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        rp = pc * pf / cur_factor
    rp = np.where(np.isfinite(rp) & (cur_factor > 0), round_half_up_cents(rp), np.nan)
    return pd.Series(pc, index=df.index, dtype="float64"), pd.Series(rp, index=df.index, dtype="float64")


# ---------------------------------------------------------------------------
# Year enrichment
# ---------------------------------------------------------------------------


def _enrich_year(
    market: pd.DataFrame,
    board_map: dict[str, str],
    bao_daily: pd.DataFrame,
    shares: pd.DataFrame,
    fin_shares: pd.DataFrame,
    pit_events: pd.DataFrame,
    pledge: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    df = market.copy()
    df["date"] = _to_date64(df["date"])
    df["symbol"] = df["symbol"].map(normalize_symbol)
    df = df[df["symbol"].astype(str) != ""].dropna(subset=["date"])
    df = df.sort_values(["symbol", "date"], kind="stable").drop_duplicates(subset=["symbol", "date"], keep="last")
    df = df.reset_index(drop=True)

    for col in ("factor", "close_raw", "amount_cny", "volume_shares"):
        if col not in df.columns:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    if "factor" in df.columns:
        df["factor"] = df["factor"].fillna(1.0)
    if "is_suspended" not in df.columns:
        df["is_suspended"] = ~np.isfinite(df["close_raw"])
    df["is_suspended"] = df["is_suspended"].fillna(~np.isfinite(df["close_raw"])).astype(bool)
    if "is_zero_volume" not in df.columns:
        df["is_zero_volume"] = False

    prev_close, ref_price = _prev_close_and_ref(df)
    df["prev_close_raw"] = prev_close
    df["ref_price"] = ref_price

    # BaoStock daily enrichments (is_st / turn / valuations / preclose)
    b = bao_daily
    if b is not None and len(b) > 0:
        b_year = b[(b["date"] >= df["date"].min()) & (b["date"] <= df["date"].max())]
        if len(b_year) > 0:
            b_cols = [c for c in ("symbol", "date", "is_st", "turn", "pe_ttm", "pb_mrq", "ps_ttm", "pcf_ncf_ttm", "preclose", "trade_status") if c in b_year.columns]
            df = df.merge(b_year[b_cols], on=["symbol", "date"], how="left")
    for col in ("turn", "pe_ttm", "pb_mrq", "ps_ttm", "pcf_ncf_ttm", "preclose", "trade_status"):
        if col not in df.columns:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    if "is_st" not in df.columns:
        df["is_st"] = pd.array([pd.NA] * len(df), dtype="boolean")
    else:
        df["is_st"] = _normalize_bool_series(df["is_st"])

    # Fallback prev_close from BaoStock preclose when the previous market row is unavailable.
    fill_prev = df["prev_close_raw"].isna() & np.isfinite(df["preclose"].to_numpy(dtype=np.float64))
    if fill_prev.any():
        df.loc[fill_prev, "prev_close_raw"] = df.loc[fill_prev, "preclose"]
        df.loc[fill_prev & df["ref_price"].isna(), "ref_price"] = round_half_up_cents(
            df.loc[fill_prev & df["ref_price"].isna(), "preclose"].to_numpy(dtype=np.float64)
        )

    # Strict PIT financials: effective_ann_date < trade_date
    pit_vals = _asof_merge(df, pit_events, "effective_ann_date", list(PIT_VALUE_COLS), allow_exact_matches=False)
    for col in PIT_VALUE_COLS:
        df[col] = pd.to_numeric(pit_vals[col], errors="coerce").astype("float64").to_numpy()

    # Shares: BaoStock pubDate <= trade_date, fallback financial_ak strict <
    bs_share_part = shares
    if bs_share_part is not None and len(bs_share_part) > 0:
        share_cols = ["total_share", "liqa_share"]
        sh = _asof_merge(df, bs_share_part, "date", share_cols, allow_exact_matches=True)
        df["total_share"] = pd.to_numeric(sh["total_share"], errors="coerce").to_numpy(dtype=np.float64)
        df["float_share"] = pd.to_numeric(sh["liqa_share"], errors="coerce").to_numpy(dtype=np.float64)
    else:
        df["total_share"] = np.nan
        df["float_share"] = np.nan
    if fin_shares is not None and len(fin_shares) > 0:
        fsh = _asof_merge(df, fin_shares, "effective_ann_date", ["total_share"], allow_exact_matches=False)
        fin_total = pd.to_numeric(fsh["total_share"], errors="coerce").to_numpy(dtype=np.float64)
        cur_total = df["total_share"].to_numpy(dtype=np.float64)
        df["total_share"] = np.where(np.isfinite(cur_total) & (cur_total > 0), cur_total, fin_total)
    df["total_share"] = np.where(df["total_share"] > 0, df["total_share"], np.nan)
    df["float_share"] = np.where(df["float_share"] > 0, df["float_share"], np.nan)

    with np.errstate(divide="ignore", invalid="ignore"):
        df["market_cap"] = np.where(
            np.isfinite(df["close_raw"].to_numpy(dtype=np.float64))
            & (df["close_raw"].to_numpy(dtype=np.float64) > 0)
            & np.isfinite(df["total_share"].to_numpy(dtype=np.float64)),
            df["close_raw"].to_numpy(dtype=np.float64) * df["total_share"].to_numpy(dtype=np.float64),
            np.nan,
        )
        df["circ_market_cap"] = np.where(
            np.isfinite(df["close_raw"].to_numpy(dtype=np.float64))
            & (df["close_raw"].to_numpy(dtype=np.float64) > 0)
            & np.isfinite(df["float_share"].to_numpy(dtype=np.float64)),
            df["close_raw"].to_numpy(dtype=np.float64) * df["float_share"].to_numpy(dtype=np.float64),
            np.nan,
        )

    # Weekly pledge snapshot <= trade_date, causal ffill
    if pledge is not None and len(pledge) > 0:
        pl = _asof_merge(
            df,
            pledge,
            "snapshot_date",
            ["pledge_ratio", "pledge_shares", "pledge_count"],
            allow_exact_matches=True,
        )
        df["pledge_ratio"] = pd.to_numeric(pl["pledge_ratio"], errors="coerce").to_numpy(dtype=np.float64)
        df["pledge_shares"] = pd.to_numeric(pl["pledge_shares"], errors="coerce").to_numpy(dtype=np.float64)
        df["pledge_count"] = pd.to_numeric(pl["pledge_count"], errors="coerce").to_numpy(dtype=np.float64)
        df["pledge_snapshot_date"] = pd.to_datetime(pl["_asof_date"], errors="coerce").to_numpy()
    else:
        df["pledge_ratio"] = np.nan
        df["pledge_shares"] = np.nan
        df["pledge_count"] = np.nan
        df["pledge_snapshot_date"] = pd.Series([pd.NaT] * len(df), dtype="datetime64[ns]")

    # Board & limits (causal ST-aware)
    boards = np.array([board_map.get(s, classify_board(s)) for s in df["symbol"].tolist()], dtype=object)
    df["board"] = boards
    date_int = _date_ints(df["date"])
    st_bool = df["is_st"].fillna(False).astype(bool).to_numpy()
    has_st = df["is_st"].notna().to_numpy()
    pct = derive_limit_pct(boards, date_int, st_bool)
    rp = df["ref_price"].to_numpy(dtype=np.float64)
    up_der = np.where(np.isfinite(rp) & np.isfinite(pct) & (pct > 0), round_half_up_cents(rp * (1.0 + pct)), np.nan)
    dn_der = np.where(np.isfinite(rp) & np.isfinite(pct) & (pct > 0), round_half_up_cents(rp * (1.0 - pct)), np.nan)
    valid = np.isfinite(up_der) & np.isfinite(dn_der) & (up_der > 0) & (dn_der > 0)
    source = np.where(valid, np.where(has_st, "derived_with_st", "derived"), "none")
    df["limit_pct"] = pct
    df["up_limit_derived"] = up_der
    df["down_limit_derived"] = dn_der
    df["up_limit"] = np.where(valid, up_der, np.nan)
    df["down_limit"] = np.where(valid, dn_der, np.nan)
    df["up_limit_vendor"] = np.nan
    df["down_limit_vendor"] = np.nan
    df["limit_source"] = source
    main_board = (boards == "MAIN_SH") | (boards == "MAIN_SZ")
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio_minus_one = df["up_limit"].to_numpy(dtype=np.float64) / rp - 1.0
    df["limit_is_5pct"] = (
        (source == "derived_with_st")
        & main_board
        & np.isfinite(rp)
        & (rp > 0)
        & np.isfinite(ratio_minus_one)
        & (ratio_minus_one >= 0.042)
        & (ratio_minus_one <= 0.058)
    )
    close_raw = df["close_raw"].to_numpy(dtype=np.float64)
    up_limit = df["up_limit"].to_numpy(dtype=np.float64)
    down_limit = df["down_limit"].to_numpy(dtype=np.float64)
    susp = df["is_suspended"].to_numpy(dtype=bool)
    df["limit_anomaly"] = (
        (~susp)
        & np.isfinite(up_limit)
        & np.isfinite(down_limit)
        & np.isfinite(close_raw)
        & ((close_raw > up_limit + 0.015) | (close_raw < down_limit - 0.015))
    )

    # Derived valuation / market-cap aliases
    df["pb"] = df["pb_mrq"]
    df["pcf_ocf_ttm"] = df["pcf_ncf_ttm"]
    df["turnover_rate"] = df["turn"]
    df["turnover_rate_f"] = np.nan
    df["volume_ratio"] = np.nan
    df["dv_ttm"] = np.nan
    df["total_mv"] = df["market_cap"] / 10000.0
    df["circ_mv"] = df["circ_market_cap"] / 10000.0

    status = df.reindex(columns=list(STATUS_COLUMNS)).copy()
    extra = df.reindex(columns=list(EXTRA_COLUMNS)).copy()
    pit_daily = df.reindex(columns=["date", "symbol", *PIT_VALUE_COLS]).copy()
    val = pd.DataFrame(
        {
            "instrument": df["symbol"].str.lower(),
            "TRADE_DATE": df["date"].dt.strftime("%Y-%m-%d"),
            "CLOSE_PRICE": df["close_raw"],
            "PE_TTM": df["pe_ttm"],
            "PB_MRQ": df["pb"],
            "PS_TTM": df["ps_ttm"],
            "PCF_OCF_TTM": df["pcf_ncf_ttm"],
            "TOTAL_MARKET_CAP": df["market_cap"],
            "NOTLIMITED_MARKETCAP_A": df["circ_market_cap"],
            "TOTAL_SHARE": df["total_share"],
            "FLOAT_SHARE": df["float_share"],
            "TURNOVER_RATE": df["turnover_rate"],
            "IS_ST": df["is_st"],
        }
    )
    pledge_dip = pd.DataFrame(
        {
            "instrument": df["symbol"].str.lower(),
            "TRADE_DATE": df["date"].dt.strftime("%Y-%m-%d"),
            "SNAPSHOT_DATE": pd.to_datetime(df["pledge_snapshot_date"]).dt.strftime("%Y-%m-%d"),
            "PLEDGE_RATIO": df["pledge_ratio"],
            "PLEDGE_SHARES": df["pledge_shares"],
            "PLEDGE_COUNT": df["pledge_count"],
        }
    )
    return {
        "status": status,
        "extra": extra,
        "pit_daily": pit_daily,
        "val": val,
        "pledge_dip": pledge_dip,
    }


# ---------------------------------------------------------------------------
# Safe writers
# ---------------------------------------------------------------------------


def should_write(path: Path, overwrite: bool) -> bool:
    return overwrite or not path.exists()


def _atomic_write_parquet(df: pd.DataFrame, path: Path, date_cols: tuple[str, ...] = ("date",)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    out = _with_date_objects(df, "date") if "date" in df.columns else df
    for col in date_cols:
        if col in out.columns and col != "date":
            out[col] = pd.to_datetime(out[col]).dt.date
    out.to_parquet(tmp, index=False, compression="zstd")
    tmp.replace(path)


class _ChunkWriter:
    """Append yearly frames into one atomic Parquet without holding all years in RAM."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.tmp = path.with_suffix(path.suffix + ".tmp")
        self._writer: Any = None
        self._schema: Any = None

    def write(self, df: pd.DataFrame) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        table = pa.Table.from_pandas(df, preserve_index=False)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self._writer is None:
            self._schema = table.schema
            self._writer = pq.ParquetWriter(self.tmp, self._schema, compression="zstd")
        else:
            table = table.cast(self._schema)
        self._writer.write_table(table)

    def close(self) -> bool:
        if self._writer is None:
            return False
        self._writer.close()
        self.tmp.replace(self.path)
        return True

    def abort(self) -> None:
        try:
            if self._writer is not None:
                self._writer.close()
        except Exception:
            pass
        try:
            if self.tmp.exists():
                self.tmp.unlink()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Main build orchestration
# ---------------------------------------------------------------------------


def _discover_market_years(data_root: Path) -> list[int]:
    mdir = data_root / "market"
    if not mdir.exists():
        return []
    years: list[int] = []
    for fp in sorted(mdir.glob("*.parquet")):
        try:
            years.append(int(fp.stem))
        except ValueError:
            continue
    return years


def build_bundle(
    data_root: Path,
    out_root: Path | None = None,
    *,
    overwrite: bool = False,
    dry_run: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    out_root = out_root or data_root
    market_years = _discover_market_years(data_root)

    baostock_files = sorted((data_root / "raw" / "baostock" / "daily").glob("*.parquet"))
    share_files = sorted((data_root / "raw" / "baostock" / "shares").glob("*.parquet"))
    fin_dir = data_root / "financial_ak"
    fin_files = sorted(fin_dir.glob("*.parquet")) if fin_dir.exists() else []
    pledge_files = sorted((data_root / "pledge_raw").glob("*.parquet")) if (data_root / "pledge_raw").exists() else []
    etf_files = sorted((data_root / "etf_daily").glob("*.parquet")) if (data_root / "etf_daily").exists() else []

    def log(msg: str) -> None:
        if verbose:
            print(msg, flush=True)

    if dry_run:
        log("[dry-run] AlphaLab 免费全量 A 股 schema 适配器：不联网、不写文件。")
        log(f"data_root  : {data_root}")
        log(f"out_root   : {out_root}")
        log(f"market/    : {len(market_years)} 个年份文件" + (f" ({market_years[0]}..{market_years[-1]})" if market_years else "（缺失）"))
        log(f"security   : {(data_root / 'reference' / 'security.parquet').exists()}")
        log(f"baostock   : daily={len(baostock_files)} 只, shares={len(share_files)} 只 -> {data_root / 'raw' / 'baostock'}")
        log(f"financial  : {len(fin_files)} 张表 -> {fin_dir}")
        log(f"pledge_raw : {len(pledge_files)} 期 -> {data_root / 'pledge_raw'}")
        log(f"etf_daily  : {len(etf_files)} 只 -> {data_root / 'etf_daily'}")
        log("planned outputs:")
        for y in market_years:
            for rel in (f"reference/market_status/{y}.parquet", f"extra/{y}.parquet", f"pit_daily/{y}.parquet"):
                dest = out_root / rel
                state = "跳过(已存在)" if (dest.exists() and not overwrite) else "写入"
                log(f"  - {rel}: {state}")
        for rel in ("dip_compat/val.parquet", "dip_compat/pledge.parquet"):
            dest = out_root / rel
            state = "跳过(已存在)" if (dest.exists() and not overwrite) else "写入"
            log(f"  - {rel}: {state}")
        for fp in etf_files:
            dest = out_root / "dip_compat" / "etf_daily" / f"{normalize_symbol(fp.stem)[2:] if len(normalize_symbol(fp.stem)) == 8 else fp.stem}.csv"
            state = "跳过(已存在)" if (dest.exists() and not overwrite) else "写入"
            log(f"  - dip_compat/etf_daily/{dest.name}: {state}")
        log("causality  : financial_ak 严格 effective_ann_date < trade_date；质押快照 snapshot_date <= trade_date 前向填充；股本 as-of 公布日。")
        log("guard      : 既有输出默认逐文件跳过，仅 --overwrite 才覆盖（不写 licensed Tushare/CSMAR 文件）。")
        if not market_years:
            log("note       : 未发现 market/YYYY.parquet；请先运行 python etl/fetch_free_data.py --preset free_full 的前置抓取步骤。")
        log(f"dry-run 完成，用时 {time.perf_counter() - t0:.2f}s；去掉 --dry-run 即执行（--overwrite 才覆盖已有文件）。")
        return {"dry_run": True, "years": market_years, "out_root": str(out_root)}

    if not market_years:
        log("错误：未找到 <data_root>/market/YYYY.parquet；请先运行 Qlib 抓取（python etl/fetch_qlib_data.py 或 --preset free_full）。")
        return {"error": "no_market", "years": [], "out_root": str(out_root)}

    stage_t0 = time.perf_counter()
    log(f"[build_free_bundle 1/4] 读取输入 | market={len(market_years)} 年, baostock={len(baostock_files)} 只, financial={len(fin_files)} 表, pledge={len(pledge_files)} 期, etf={len(etf_files)} 只")
    board_map = _load_board_map(data_root)
    bao_daily = _load_baostock_daily(data_root)
    shares = _load_baostock_shares(data_root)
    pit_events, fin_shares = _load_financial_pit(data_root)
    pledge = _load_pledge_raw(data_root)
    log(
        f"  输入就绪：baostock_daily={len(bao_daily):,} 行, shares={len(shares):,} 行, "
        f"pit_events={len(pit_events):,} 条, pledge={len(pledge):,} 行, 用时 {time.perf_counter() - stage_t0:.1f}s"
    )

    val_path = out_root / "dip_compat" / "val.parquet"
    pledge_dip_path = out_root / "dip_compat" / "pledge.parquet"
    write_val = should_write(val_path, overwrite)
    write_pledge_dip = should_write(pledge_dip_path, overwrite)
    val_writer = _ChunkWriter(val_path) if write_val else None
    pledge_writer = _ChunkWriter(pledge_dip_path) if write_pledge_dip else None
    if not write_val:
        log(f"  ！跳过已存在文件（未加 --overwrite）: {val_path}")
    if not write_pledge_dip:
        log(f"  ！跳过已存在文件（未加 --overwrite）: {pledge_dip_path}")

    written: list[str] = []
    skipped: list[str] = []
    rows_by_kind = {"status": 0, "extra": 0, "pit_daily": 0, "val": 0, "pledge": 0}
    try:
        total_years = len(market_years)
        for idx, y in enumerate(market_years, 1):
            pct = int(idx * 100 / max(total_years, 1))
            y_start = time.perf_counter()
            mp = data_root / "market" / f"{y}.parquet"
            market = pd.read_parquet(mp)
            enriched = _enrich_year(market, board_map, bao_daily, shares, fin_shares, pit_events, pledge)

            targets = [
                ("status", out_root / "reference" / "market_status" / f"{y}.parquet", enriched["status"]),
                ("extra", out_root / "extra" / f"{y}.parquet", enriched["extra"]),
                ("pit_daily", out_root / "pit_daily" / f"{y}.parquet", enriched["pit_daily"]),
            ]
            for kind, dest, frame in targets:
                if should_write(dest, overwrite):
                    _atomic_write_parquet(frame, dest)
                    written.append(str(dest.relative_to(out_root)) if dest.is_relative_to(out_root) else str(dest))
                    rows_by_kind[kind] += len(frame)
                else:
                    skipped.append(str(dest.relative_to(out_root)) if dest.is_relative_to(out_root) else str(dest))
                    log(f"  ！跳过已存在文件（未加 --overwrite）: {dest}")

            if val_writer is not None:
                val_writer.write(enriched["val"])
                rows_by_kind["val"] += len(enriched["val"])
            if pledge_writer is not None:
                pledge_writer.write(enriched["pledge_dip"])
                rows_by_kind["pledge"] += len(enriched["pledge_dip"])

            elapsed = time.perf_counter() - t0
            eta = (elapsed / idx) * (total_years - idx) if idx > 0 else 0.0
            log(
                f"[build_free_bundle 2/4] 年份 {y} {idx}/{total_years} ({pct}%) | "
                f"rows={len(enriched['status']):,} | 本年 {time.perf_counter() - y_start:.2f}s | "
                f"已用 {elapsed:.1f}s | 预计剩余 {eta:.1f}s"
            )

        log("[build_free_bundle 3/4] 写入 dip_compat 汇总表...")
        if val_writer is not None and val_writer.close():
            written.append("dip_compat/val.parquet")
            log(f"  写入 {val_path} ({rows_by_kind['val']:,} 行)")
        else:
            val_writer = None
        if pledge_writer is not None and pledge_writer.close():
            written.append("dip_compat/pledge.parquet")
            log(f"  写入 {pledge_dip_path} ({rows_by_kind['pledge']:,} 行)")
        else:
            pledge_writer = None

        log("[build_free_bundle 4/4] ETF 兼容 CSV 输出...")
        etf_written = 0
        etf_skipped = 0
        for fp in etf_files:
            sym = normalize_symbol(fp.stem)
            code = sym[2:] if len(sym) == 8 else fp.stem
            dest = out_root / "dip_compat" / "etf_daily" / f"{code}.csv"
            if not should_write(dest, overwrite):
                etf_skipped += 1
                log(f"  ！跳过已存在文件（未加 --overwrite）: {dest}")
                continue
            try:
                etf = pd.read_parquet(fp)
            except Exception as exc:  # noqa: BLE001
                log(f"  warn 读取 ETF {fp} 失败: {exc}")
                continue
            if etf is None or len(etf) == 0:
                continue
            cols = [str(c) for c in etf.columns]
            src = {str(c): c for c in etf.columns}
            out = pd.DataFrame(
                {
                    "date": pd.to_datetime(etf[src[_pick_col(cols, ("date", "日期"))]]).dt.strftime("%Y-%m-%d"),
                    "open": pd.to_numeric(etf[src[_pick_col(cols, ("open", "开盘"))]], errors="coerce"),
                    "close": pd.to_numeric(etf[src[_pick_col(cols, ("close", "收盘"))]], errors="coerce"),
                    "high": pd.to_numeric(etf[src[_pick_col(cols, ("high", "最高"))]], errors="coerce") if _pick_col(cols, ("high", "最高")) else np.nan,
                    "low": pd.to_numeric(etf[src[_pick_col(cols, ("low", "最低"))]], errors="coerce") if _pick_col(cols, ("low", "最低")) else np.nan,
                    "volume": pd.to_numeric(etf[src[_pick_col(cols, ("volume", "成交量"))]], errors="coerce") if _pick_col(cols, ("volume", "成交量")) else np.nan,
                }
            ).sort_values("date", kind="stable")
            dest.parent.mkdir(parents=True, exist_ok=True)
            out.to_csv(dest, index=False)
            etf_written += 1
            written.append(f"dip_compat/etf_daily/{code}.csv")
    finally:
        if val_writer is not None:
            val_writer.abort()
        if pledge_writer is not None:
            pledge_writer.abort()

    elapsed = time.perf_counter() - t0
    log(
        f"[build_free_bundle 完成] 用时 {elapsed:.1f}s | 年份 {len(market_years)} | "
        f"status={rows_by_kind['status']:,} extra={rows_by_kind['extra']:,} pit_daily={rows_by_kind['pit_daily']:,} "
        f"val={rows_by_kind['val']:,} pledge={rows_by_kind['pledge']:,} | 写入 {len(written)} 个文件, 跳过 {len(skipped)} 个"
    )
    return {
        "elapsed_s": round(elapsed, 2),
        "years": market_years,
        "out_root": str(out_root),
        "written": written,
        "skipped": skipped,
        "rows": rows_by_kind,
        "etf_written": etf_written,
        "etf_skipped": etf_skipped,
    }


# ---------------------------------------------------------------------------
# CLI / self-test
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="build_free_bundle.py",
        description=(
            "纯本地（无网络）把 Qlib market/ + BaoStock 日线/股本 + AKShare financial_ak/ + 周度质押快照 + ETF "
            "拼成 AlphaLab 标准 Parquet（含 ST/涨跌停、严格 PIT、causal 市值与质押）与 dip_compat 兼容输出；"
            "已有文件默认逐文件跳过，仅 --overwrite 覆盖。"
        ),
    )
    parser.add_argument(
        "--data-root",
        default=None,
        metavar="DIR",
        help="输入数据根目录（默认: $ALPHALAB_DATA_ROOT 或 ./data）",
    )
    parser.add_argument(
        "--out-root",
        default=None,
        metavar="DIR",
        help="输出根目录（默认与 --data-root 相同；可指向 <data_root>/free_bundle 以免覆盖既有文件）",
    )
    parser.add_argument("--overwrite", action="store_true", help="显式允许覆盖已存在的输出文件（默认逐文件跳过）")
    parser.add_argument("--dry-run", action="store_true", help="只扫描输入与打印输出计划，不写文件")
    parser.add_argument("--self-test", action="store_true", help="运行离线合成数据端到端自测（不联网、不写仓库文件）")
    return parser


def _self_test() -> int:
    # 1) Helper-level checks (rounding / limit bands)
    assert float(round_half_up_cents(np.array([10.50]))[0]) == 10.50
    assert float(round_half_up_cents(np.array([9.50]))[0]) == 9.50
    boards = np.array(["MAIN_SH", "MAIN_SZ", "STAR", "CHINEXT", "BJ", "MAIN_SH"], dtype=object)
    dates = np.array([20240419, 20240419, 20240419, 20240419, 20240419, 20190721], dtype=np.int64)
    sts = np.array([True, False, False, False, False, False], dtype=bool)
    pct = derive_limit_pct(boards, dates, sts)
    assert abs(pct[0] - 0.05) < 1e-12 and abs(pct[1] - 0.10) < 1e-12
    assert abs(pct[2] - 0.20) < 1e-12 and abs(pct[3] - 0.20) < 1e-12
    assert np.isnan(pct[4]) and abs(pct[5] - 0.10) < 1e-12

    # 2) Tiny end-to-end synthetic run in a temp directory
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "data"
        out = root / "out"
        dates_syn = [dt.date(2024, 4, 18), dt.date(2024, 4, 19), dt.date(2024, 4, 20), dt.date(2024, 4, 21), dt.date(2024, 4, 22)]
        rows = []
        for sym in ("SH600000", "SZ000001", "SH688001"):
            for d in dates_syn:
                rows.append(
                    {
                        "date": d, "symbol": sym,
                        "open_adj": 10.0, "high_adj": 10.0, "low_adj": 10.0, "close_adj": 10.0, "vwap_adj": 10.0,
                        "factor": 1.0, "open_raw": 10.0, "high_raw": 10.0, "low_raw": 10.0, "close_raw": 10.0,
                        "vwap_raw": 10.0, "amount_cny": 1e6, "volume_shares": 100000,
                        "is_suspended": False, "is_zero_volume": False,
                    }
                )
        (root / "market").mkdir(parents=True)
        pd.DataFrame(rows).to_parquet(root / "market" / "2024.parquet", index=False)
        (root / "raw" / "baostock" / "daily").mkdir(parents=True)
        for sym, st in (("SH600000", True), ("SZ000001", False), ("SH688001", False)):
            pd.DataFrame(
                {
                    "date": dates_syn, "symbol": sym, "is_st": st, "turn": 1.2,
                    "pe_ttm": 12.0, "pb_mrq": 1.1, "ps_ttm": 2.0, "pcf_ncf_ttm": 8.0, "preclose": 10.0,
                }
            ).to_parquet(root / "raw" / "baostock" / "daily" / f"{sym}.parquet", index=False)
        (root / "raw" / "baostock" / "shares").mkdir(parents=True)
        for sym in ("SH600000", "SZ000001", "SH688001"):
            pd.DataFrame({"date": [dt.date(2024, 4, 17)], "total_share": [1e8], "liqa_share": [8e7]}).to_parquet(
                root / "raw" / "baostock" / "shares" / f"{sym}.parquet", index=False
            )
        (root / "financial_ak").mkdir(parents=True)
        pd.DataFrame(
            {
                "symbol": ["SZ000001"], "end_date": [dt.date(2024, 3, 31)],
                "effective_ann_date": [dt.date(2024, 4, 20)], "净资产收益率": [15.0],
            }
        ).to_parquet(root / "financial_ak" / "yjbb.parquet", index=False)
        (root / "pledge_raw").mkdir(parents=True)
        pd.DataFrame(
            {"symbol": ["SZ000001"], "snapshot_date": [dt.date(2024, 4, 19)], "pledge_ratio": [35.5], "pledge_shares": [1e6], "pledge_count": [3.0]}
        ).to_parquet(root / "pledge_raw" / "2024-04-19.parquet", index=False)

        res = build_bundle(root, out, overwrite=False, verbose=False)
        assert res["years"] == [2024]
        status = pd.read_parquet(out / "reference" / "market_status" / "2024.parquet")
        r_st = status[(status["symbol"] == "SH600000") & (status["date"].astype(str) == "2024-04-19")].iloc[0]
        r_norm = status[(status["symbol"] == "SZ000001") & (status["date"].astype(str) == "2024-04-19")].iloc[0]
        r_star = status[(status["symbol"] == "SH688001") & (status["date"].astype(str) == "2024-04-19")].iloc[0]
        assert abs(float(r_st["up_limit"]) - 10.50) < 1e-12 and abs(float(r_st["down_limit"]) - 9.50) < 1e-12
        assert r_st["limit_source"] == "derived_with_st"
        assert abs(float(r_norm["up_limit"]) - 11.00) < 1e-12 and abs(float(r_norm["down_limit"]) - 9.00) < 1e-12
        assert abs(float(r_star["up_limit"]) - 12.00) < 1e-12 and abs(float(r_star["down_limit"]) - 8.00) < 1e-12
        pit = pd.read_parquet(out / "pit_daily" / "2024.parquet")
        def pit_val(day: str) -> Any:
            row = pit[(pit["symbol"] == "SZ000001") & (pit["date"].astype(str) == day)]
            return None if len(row) == 0 or pd.isna(row.iloc[0]["roe_dt"]) else float(row.iloc[0]["roe_dt"])
        assert pit_val("2024-04-19") is None and pit_val("2024-04-20") is None
        assert pit_val("2024-04-21") == 15.0
        extra = pd.read_parquet(out / "extra" / "2024.parquet")
        def extra_row(day: str) -> Any:
            return extra[(extra["symbol"] == "SZ000001") & (extra["date"].astype(str) == day)].iloc[0]
        assert pd.isna(extra_row("2024-04-18")["pledge_ratio"])
        assert float(extra_row("2024-04-19")["pledge_ratio"]) == 35.5
        assert float(extra_row("2024-04-22")["pledge_ratio"]) == 35.5
        val = pd.read_parquet(out / "dip_compat" / "val.parquet")
        vrow = val[(val["instrument"] == "sh600000") & (val["TRADE_DATE"] == "2024-04-19")].iloc[0]
        assert abs(float(vrow["TOTAL_MARKET_CAP"]) - 1e9) < 1e-6
        pledge_dip = pd.read_parquet(out / "dip_compat" / "pledge.parquet")
        assert list(pledge_dip.columns) == list(PLEDGE_DIP_COLUMNS)

    print("self-test OK")
    return 0


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except Exception:
            pass
    args = build_parser().parse_args(argv)
    if args.self_test:
        return _self_test()
    data_root = Path(args.data_root).expanduser() if args.data_root else Path(os.environ.get("ALPHALAB_DATA_ROOT", str(REPO_ROOT / "data"))).expanduser()
    out_root = Path(args.out_root).expanduser() if args.out_root else None
    res = build_bundle(data_root, out_root, overwrite=bool(args.overwrite), dry_run=bool(args.dry_run))
    if res.get("error"):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python
"""Resumable, polite BaoStock daily fetcher for AlphaLab's zero-cost A-share bundle.

Pulls per-symbol daily fields from BaoStock (``query_history_k_data_plus``):
``turn``, ``tradestatus``, ``peTTM``, ``pbMRQ``, ``psTTM``, ``pcfNcfTTM`` and
``isST`` (plus OHLCV for local checks).  An optional quarterly pass fetches
``totalShare`` / ``liqaShare`` from ``query_profit_data`` (BaoStock's only
share-count API; no bulk endpoint exists) and caches it so
``etl/build_free_bundle.py`` can compute causal ``market_cap``.

Layout under ``<data_root>/raw/baostock/`` (one Parquet per symbol checkpoint):
  - ``daily/<SYMBOL>.parquet``   normalized daily fields (e.g. ``SH600000``)
  - ``shares/<SYMBOL>.parquet``  quarterly share counts (``date`` = pubDate)

Re-running skips completed symbols.  No network access happens with
``--dry-run`` or ``--self-test`` (and neither requires ``baostock`` installed).

Examples::

    python etl/fetch_baostock_daily.py --dry-run
    python etl/fetch_baostock_daily.py --start-date 2019-01-01
    python etl/fetch_baostock_daily.py --only-symbols SH600000,SZ000001
    python etl/fetch_baostock_daily.py --skip-shares
    python etl/fetch_baostock_daily.py --self-test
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

REPO_ROOT = Path(__file__).resolve().parents[1]

DAILY_FIELDS: tuple[str, ...] = (
    "date",
    "code",
    "open",
    "high",
    "low",
    "close",
    "preclose",
    "volume",
    "amount",
    "adjustflag",
    "turn",
    "tradestatus",
    "pctChg",
    "peTTM",
    "pbMRQ",
    "psTTM",
    "pcfNcfTTM",
    "isST",
)

DAILY_COLUMNS: tuple[str, ...] = (
    "date",
    "symbol",
    "open",
    "high",
    "low",
    "close",
    "preclose",
    "volume",
    "amount",
    "turn",
    "trade_status",
    "pct_chg",
    "pe_ttm",
    "pb_mrq",
    "ps_ttm",
    "pcf_ncf_ttm",
    "is_st",
)

SHARES_COLUMNS: tuple[str, ...] = (
    "date",
    "stat_date",
    "total_share",
    "liqa_share",
)

# BaoStock rs.fields use camelCase; map each to our normalized column name.
_DAILY_NUMERIC_MAP: dict[str, str] = {
    "open": "open",
    "high": "high",
    "low": "low",
    "close": "close",
    "preclose": "preclose",
    "volume": "volume",
    "amount": "amount",
    "turn": "turn",
    "pctChg": "pct_chg",
    "peTTM": "pe_ttm",
    "pbMRQ": "pb_mrq",
    "psTTM": "ps_ttm",
    "pcfNcfTTM": "pcf_ncf_ttm",
}


def _ensure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except Exception:
            pass


def _default_data_root() -> Path:
    env = os.environ.get("ALPHALAB_DATA_ROOT")
    if env and env.strip():
        return Path(env.strip()).expanduser()
    return REPO_ROOT / "data"


def normalize_symbol(code: Any) -> str:
    """Normalize ``sh.600000`` / ``600000.SH`` / ``SH600000`` -> ``SH600000``.

    Returns ``""`` when no 6-digit code can be recovered.
    """
    s = str(code or "").strip()
    if not s:
        return ""
    low = s.lower()
    if low.startswith(("sh.", "sz.", "bj.")):
        exch, digits = low[:2].upper(), low[3:]
        digits = "".join(ch for ch in digits if ch.isdigit())
        return f"{exch}{digits.zfill(6)[-6:]}" if digits else ""
    up = s.upper()
    if up.startswith(("SH", "SZ", "BJ")) and len(up) >= 8:
        digits = "".join(ch for ch in up[2:] if ch.isdigit())
        return f"{up[:2]}{digits.zfill(6)[-6:]}" if digits else ""
    if "." in s:
        left, right = s.split(".", 1)
        if left.upper() in ("SH", "SZ", "BJ"):
            digits = "".join(ch for ch in right if ch.isdigit())
            return f"{left.upper()}{digits.zfill(6)[-6:]}" if digits else ""
        if right.upper() in ("SH", "SZ", "BJ"):
            digits = "".join(ch for ch in left if ch.isdigit())
            return f"{right.upper()}{digits.zfill(6)[-6:]}" if digits else ""
    digits = "".join(ch for ch in s if ch.isdigit())
    if not digits:
        return ""
    d6 = digits.zfill(6)[-6:]
    if d6.startswith(("6", "9")):
        return f"SH{d6}"
    if d6.startswith(("4", "8")):
        return f"BJ{d6}"
    return f"SZ{d6}"


def symbol_to_baostock(symbol: str) -> str:
    """``SH600000`` -> ``sh.600000`` (BaoStock's required format)."""
    sym = normalize_symbol(symbol)
    if len(sym) != 8:
        raise ValueError(f"invalid A-share symbol: {symbol!r}")
    return f"{sym[:2].lower()}.{sym[2:]}"


def baostock_to_symbol(code: str) -> str:
    """``sh.600000`` -> ``SH600000``."""
    return normalize_symbol(code)


def _is_index_symbol(symbol: str) -> bool:
    return symbol.startswith(("SH000", "SZ399"))


def _safe_float(value: Any) -> float:
    if value is None:
        return float("nan")
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text or text.lower() in ("nan", "none", "null"):
        return float("nan")
    try:
        return float(text)
    except ValueError:
        return float("nan")


def _safe_optional_int(value: Any) -> Any:
    num = _safe_float(value)
    if num != num:  # NaN
        return None
    return int(num)


def _safe_bool(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("1", "1.0", "true", "t", "yes"):
        return True
    if text in ("0", "0.0", "false", "f", "no"):
        return False
    return None


def _parse_date(value: Any) -> dt.date | None:
    if value is None:
        return None
    if isinstance(value, dt.datetime):
        return value.date()
    if isinstance(value, dt.date):
        return value
    text = str(value).strip()
    if len(text) < 10:
        return None
    try:
        return dt.date.fromisoformat(text[:10])
    except ValueError:
        return None


def _empty_daily_df(symbol: str = "") -> Any:
    import pandas as pd

    data: dict[str, Any] = {col: pd.Series(dtype="object") for col in DAILY_COLUMNS}
    if symbol:
        data["symbol"] = pd.Series([symbol], dtype="object")
        for col in ("open", "high", "low", "close", "preclose", "volume", "amount", "turn", "pct_chg", "pe_ttm", "pb_mrq", "ps_ttm", "pcf_ncf_ttm"):
            data[col] = pd.Series([float("nan")], dtype="float64")
        data["trade_status"] = pd.array([pd.NA], dtype="Int8")
        data["is_st"] = pd.array([pd.NA], dtype="boolean")
        data["date"] = pd.Series([None], dtype="object").astype("datetime64[ns]").astype("object")
        return pd.DataFrame(data)
    return pd.DataFrame(data)


def normalize_daily_rows(rows: list[list[Any]], fields: list[str], symbol: str) -> Any:
    """Convert BaoStock row lists into a typed, normalized daily DataFrame."""
    import pandas as pd

    sym = normalize_symbol(symbol)
    field_idx = {name: i for i, name in enumerate(fields)}

    def cell(row: list[Any], name: str) -> Any:
        idx = field_idx.get(name)
        if idx is None or idx >= len(row):
            return ""
        return row[idx]

    records: list[dict[str, Any]] = []
    for row in rows:
        d = _parse_date(cell(row, "date"))
        if d is None:
            continue
        rec: dict[str, Any] = {"date": d, "symbol": sym}
        for raw_name, out_name in _DAILY_NUMERIC_MAP.items():
            rec[out_name] = _safe_float(cell(row, raw_name))
        ts = _safe_optional_int(cell(row, "tradestatus"))
        rec["trade_status"] = ts
        rec["is_st"] = _safe_bool(cell(row, "isST"))
        records.append(rec)

    if not records:
        df = _empty_daily_df()
        df = df.drop(index=df.index[:0])
        return _coerce_daily_dtypes(pd.DataFrame(records, columns=list(DAILY_COLUMNS)))

    df = pd.DataFrame(records)
    df["symbol"] = sym
    return _coerce_daily_dtypes(df)


def _coerce_daily_dtypes(df: Any) -> Any:
    import pandas as pd

    for col in DAILY_COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA
    df = df[list(DAILY_COLUMNS)].copy()
    if len(df) > 0:
        df["date"] = pd.to_datetime(df["date"]).dt.date
        df["symbol"] = df["symbol"].astype(str)
    for col in (
        "open", "high", "low", "close", "preclose", "volume", "amount", "turn",
        "pct_chg", "pe_ttm", "pb_mrq", "ps_ttm", "pcf_ncf_ttm",
    ):
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    df["trade_status"] = pd.array(
        [None if pd.isna(v) else int(v) for v in df["trade_status"].tolist()], dtype="Int8"
    )
    df["is_st"] = pd.array(
        [None if pd.isna(v) else bool(v) for v in df["is_st"].tolist()], dtype="boolean"
    )
    return df.sort_values("date", kind="stable").reset_index(drop=True)


def normalize_share_rows(rows: list[list[Any]], fields: list[str], symbol: str) -> Any:
    """Normalize ``query_profit_data`` rows into share-count records.

    ``date`` is the publication date (``pubDate``) when present, otherwise the
    period end (``statDate``); build_free_bundle merges it causally.
    """
    import pandas as pd

    field_idx = {name: i for i, name in enumerate(fields)}

    def cell(row: list[Any], name: str) -> Any:
        idx = field_idx.get(name)
        if idx is None or idx >= len(row):
            return ""
        return row[idx]

    records: list[dict[str, Any]] = []
    for row in rows:
        stat = _parse_date(cell(row, "statDate"))
        pub = _parse_date(cell(row, "pubDate"))
        eff = pub or stat
        total_share = _safe_float(cell(row, "totalShare"))
        liqa_share = _safe_float(cell(row, "liqaShare"))
        if eff is None:
            continue
        if not (total_share == total_share and total_share > 0) and not (liqa_share == liqa_share and liqa_share > 0):
            continue
        records.append(
            {
                "date": eff,
                "stat_date": stat,
                "total_share": total_share,
                "liqa_share": liqa_share,
            }
        )
    df = pd.DataFrame(records, columns=list(SHARES_COLUMNS))
    if len(df) > 0:
        df = df.sort_values("date", kind="stable").drop_duplicates(subset=["date"], keep="last")
    return _coerce_share_dtypes(df)


def _coerce_share_dtypes(df: Any) -> Any:
    import pandas as pd

    df = df.copy()
    for col in SHARES_COLUMNS:
        if col not in df.columns:
            df[col] = pd.Series(dtype="object")
    df = df[list(SHARES_COLUMNS)]
    if len(df) > 0:
        df["date"] = pd.to_datetime(df["date"]).dt.date
        df["stat_date"] = pd.to_datetime(df["stat_date"], errors="coerce").dt.date
    for col in ("total_share", "liqa_share"):
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    return df.reset_index(drop=True)


def _atomic_write_parquet(df: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_parquet(tmp, index=False, compression="zstd")
    tmp.replace(path)


def _needs_fetch(path: Path, refresh: bool) -> bool:
    return refresh or not path.exists()


def _quarter_list(end_date: dt.date, lookback: int) -> list[tuple[int, int]]:
    """Return the last ``lookback`` completed (year, quarter) pairs up to ``end_date``."""
    import calendar

    if lookback <= 0:
        return []

    def quarter_end(year: int, quarter: int) -> dt.date:
        month = quarter * 3
        return dt.date(year, month, calendar.monthrange(year, month)[1])

    y, m = end_date.year, end_date.month
    q = (m - 1) // 3 + 1
    while quarter_end(y, q) > end_date:
        q -= 1
        if q == 0:
            q = 4
            y -= 1
    out: list[tuple[int, int]] = []
    for _ in range(lookback):
        out.append((y, q))
        q -= 1
        if q == 0:
            q = 4
            y -= 1
    out.reverse()
    return out


def _resolve_symbols(args: argparse.Namespace, data_root: Path) -> tuple[list[str], str]:
    if args.only_symbols:
        raw = [part.strip() for part in args.only_symbols.split(",") if part.strip()]
        syms = sorted({normalize_symbol(s) for s in raw if normalize_symbol(s)})
        return syms, "--only-symbols"

    sec_fp = data_root / "reference" / "security.parquet"
    if sec_fp.exists():
        try:
            import pandas as pd

            sec = pd.read_parquet(sec_fp)
            if "board" in sec.columns:
                sec = sec[~sec["board"].isin(["INDEX"])]
            syms = sorted({normalize_symbol(s) for s in sec["symbol"].tolist() if normalize_symbol(s)})
            if syms:
                return syms, f"reference/security.parquet ({len(syms)} symbols)"
        except Exception:
            pass
    return [], "runtime bs.query_all_stock()（全市场 A 股）"


def _list_symbols_via_baostock(bs: Any, end_date: dt.date) -> list[str]:
    day = end_date.isoformat()
    rs = bs.query_all_stock(day=day)
    if getattr(rs, "error_code", "1") != "0":
        # Some days have no snapshot; fall back to the previous weekday.
        for back in range(1, 8):
            alt = (end_date - dt.timedelta(days=back)).isoformat()
            rs = bs.query_all_stock(day=alt)
            if getattr(rs, "error_code", "1") == "0":
                break
    fields = list(getattr(rs, "fields", []) or [])
    code_idx = fields.index("code") if "code" in fields else 0
    syms: set[str] = set()
    while getattr(rs, "error_code", "1") == "0" and rs.next():
        row = rs.get_row_data()
        if code_idx >= len(row):
            continue
        sym = normalize_symbol(row[code_idx])
        if len(sym) == 8 and not _is_index_symbol(sym):
            syms.add(sym)
    return sorted(syms)


def _format_eta(elapsed: float, done: int, total: int) -> str:
    if done <= 0 or total <= 0 or done >= total:
        return "0s"
    rate = elapsed / done
    remain = int(max(0.0, (total - done) * rate))
    return f"{remain}s"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fetch_baostock_daily.py",
        description=(
            "使用 BaoStock 抓取 A 股日频 ST/换手/估值字段与季度股本（免 Key），"
            "按股票逐个缓存到 <data_root>/raw/baostock/，可断点续拉。"
        ),
    )
    parser.add_argument(
        "--data-root",
        default=None,
        metavar="DIR",
        help="AlphaLab 数据根目录（默认: $ALPHALAB_DATA_ROOT 或 ./data）",
    )
    parser.add_argument("--start-date", default="2009-01-01", help="起始日期 YYYY-MM-DD（默认 2009-01-01）")
    parser.add_argument("--end-date", default=None, help="结束日期 YYYY-MM-DD（默认今天）")
    parser.add_argument(
        "--only-symbols",
        default=None,
        metavar="SYM1,SYM2",
        help="只抓取指定股票（逗号分隔，如 SH600000,SZ000001）",
    )
    parser.add_argument("--limit", type=int, default=0, help="仅处理前 N 只股票（调试用，0=不限）")
    parser.add_argument("--sleep", type=float, default=0.15, help="日线每个请求后的礼貌间隔秒数（默认 0.15）")
    parser.add_argument(
        "--skip-shares",
        action="store_true",
        help="跳过季度总股本 totalShare 抓取（更快；build 时 market_cap 可能为空）",
    )
    parser.add_argument(
        "--shares-lookback-quarters",
        type=int,
        default=4,
        help="抓取最近 N 个季度的 totalShare/liqaShare（默认 4；设 0 等价 --skip-shares）",
    )
    parser.add_argument("--shares-sleep", type=float, default=0.05, help="股本每个季度请求后的间隔秒数（默认 0.05）")
    parser.add_argument("--refresh", action="store_true", help="忽略已有缓存，强制重新抓取")
    parser.add_argument("--dry-run", action="store_true", help="只打印抓取计划，不联网、不写文件")
    parser.add_argument("--self-test", action="store_true", help="运行离线字段解析/缓存自测（不联网）")
    return parser


def _self_test() -> int:
    import pandas as pd

    assert normalize_symbol("sh.600000") == "SH600000"
    assert normalize_symbol("600000.SH") == "SH600000"
    assert normalize_symbol("000001") == "SZ000001"
    assert normalize_symbol("830799") == "BJ830799"
    assert normalize_symbol("SH688001") == "SH688001"
    assert symbol_to_baostock("SH600000") == "sh.600000"
    assert baostock_to_symbol("sz.000001") == "SZ000001"

    fields = list(DAILY_FIELDS)
    row_st = [
        "2024-04-19", "sh.600000", "10.00", "10.50", "9.95", "10.20", "10.00",
        "100000", "1020000", "3", "1.25", "1", "2.00", "12.5", "1.1", "2.2", "8.8", "1",
    ]
    row_normal = list(row_st)
    row_normal[0] = "2024-04-22"
    row_normal[1] = "sh.600000"
    row_normal[-1] = "0"
    row_susp = [""] * len(fields)
    row_susp[0] = "2024-04-23"
    row_susp[1] = "sh.600000"
    row_susp[11] = "0"

    df = normalize_daily_rows([row_st, row_normal, row_susp], fields, "SH600000")
    assert len(df) == 3 and list(df.columns) == list(DAILY_COLUMNS)
    assert df.loc[0, "is_st"] == True  # noqa: E712
    assert df.loc[1, "is_st"] == False  # noqa: E712
    assert pd.isna(df.loc[2, "is_st"])
    assert abs(float(df.loc[0, "pe_ttm"]) - 12.5) < 1e-12
    assert abs(float(df.loc[0, "turn"]) - 1.25) < 1e-12
    assert int(df.loc[0, "trade_status"]) == 1
    assert pd.isna(df.loc[2, "close"])

    share_fields = ["code", "pubDate", "statDate", "roeAvg", "npMargin", "gpMargin", "netProfit", "epsTTM", "MBRevenue", "totalShare", "liqaShare"]
    share_row = ["sh.600000", "2024-04-30", "2024-03-31", "0.1", "0.2", "", "1", "1", "2", "100000000", "80000000"]
    sdf = normalize_share_rows([share_row], share_fields, "SH600000")
    assert len(sdf) == 1 and list(sdf.columns) == list(SHARES_COLUMNS)
    assert sdf.loc[0, "date"] == dt.date(2024, 4, 30)
    assert abs(float(sdf.loc[0, "total_share"]) - 1e8) < 1e-9

    with tempfile.TemporaryDirectory() as tmp:
        fp = Path(tmp) / "SH600000.parquet"
        _atomic_write_parquet(df, fp)
        assert fp.exists()
        assert _needs_fetch(fp, refresh=False) is False
        assert _needs_fetch(fp, refresh=True) is True
        back = pd.read_parquet(fp)
        assert len(back) == 3

    assert _quarter_list(dt.date(2024, 4, 22), 4) == [(2023, 2), (2023, 3), (2023, 4), (2024, 1)]
    print("self-test OK")
    return 0


def main(argv: list[str] | None = None) -> int:
    _ensure_utf8_stdio()
    args = build_parser().parse_args(argv)
    if args.self_test:
        return _self_test()

    data_root = Path(args.data_root).expanduser() if args.data_root else _default_data_root()
    raw_root = data_root / "raw" / "baostock"
    daily_dir = raw_root / "daily"
    shares_dir = raw_root / "shares"
    end_date = dt.date.fromisoformat(args.end_date) if args.end_date else dt.date.today()
    start_date = dt.date.fromisoformat(args.start_date)
    if start_date > end_date:
        print(f"错误：start-date ({start_date}) 晚于 end-date ({end_date})", file=sys.stderr)
        return 2

    symbols, symbol_source = _resolve_symbols(args, data_root)
    shares_lookback = 0 if args.skip_shares else max(0, int(args.shares_lookback_quarters))
    quarters = _quarter_list(end_date, shares_lookback)

    if args.dry_run:
        print("[dry-run] AlphaLab BaoStock 日线/股本抓取器：不联网、不写文件。")
        print(f"data_root  : {data_root}")
        print(f"daily_dir  : {daily_dir}  (每只股票一个 Parquet，已完成自动跳过)")
        print(f"shares_dir : {shares_dir}")
        print(f"date_range : {start_date} .. {end_date}")
        print(f"symbols    : {len(symbols) if symbols else '待运行时查询'} ({symbol_source})")
        print(f"fields     : {','.join(DAILY_FIELDS)}")
        if quarters:
            print(
                f"shares     : 最近 {len(quarters)} 个季度 "
                f"({quarters[0][0]}Q{quarters[0][1]}..{quarters[-1][0]}Q{quarters[-1][1]}) via query_profit_data"
            )
        else:
            print("shares     : 跳过（--skip-shares 或 lookback=0）")
        print(f"sleep      : daily={args.sleep}s/请求, shares={args.shares_sleep}s/请求；--refresh 强制重抓")
        print("note       : 需要 baostock（pip install baostock 或 pip install -e '.[etl]'）；首次全市场约 15-40 分钟。")
        return 0

    try:
        import baostock as bs
    except ImportError:
        print(
            "缺少依赖：baostock。请先安装：\n"
            "  pip install baostock   (或: pip install -e '.[etl]')",
            file=sys.stderr,
        )
        return 1

    started = time.perf_counter()
    lg = bs.login()
    if getattr(lg, "error_code", "1") != "0":
        print(f"BaoStock 登录失败: {lg.error_code} {lg.error_msg}", file=sys.stderr)
        return 1

    failures: list[str] = []
    daily_written = 0
    daily_skipped = 0
    total_rows = 0
    shares_written = 0
    shares_skipped = 0
    try:
        if not symbols:
            print("[BaoStock 阶段 1/2] 获取全市场股票列表...", flush=True)
            symbols = _list_symbols_via_baostock(bs, end_date)
        if args.limit and args.limit > 0:
            symbols = symbols[: args.limit]
        print(
            f"[BaoStock 阶段 1/2] 日线抓取 {len(symbols)} 只 ({start_date}..{end_date}) "
            f"-> {daily_dir}",
            flush=True,
        )
        t0 = time.perf_counter()
        for i, sym in enumerate(symbols, 1):
            out_fp = daily_dir / f"{sym}.parquet"
            pct = int(i * 100 / max(len(symbols), 1))
            if not _needs_fetch(out_fp, args.refresh):
                daily_skipped += 1
                elapsed = time.perf_counter() - t0
                eta = _format_eta(elapsed, i, len(symbols))
                print(
                    f"[BaoStock 日线 {i}/{len(symbols)} ({pct}%)] {sym} | 已缓存跳过 | "
                    f"已用 {elapsed:.0f}s | 预计剩余 {eta}",
                    flush=True,
                )
                continue
            code = symbol_to_baostock(sym)
            try:
                rs = bs.query_history_k_data_plus(
                    code,
                    ",".join(DAILY_FIELDS),
                    start_date=start_date.isoformat(),
                    end_date=end_date.isoformat(),
                    frequency="d",
                    adjustflag="3",
                )
                if getattr(rs, "error_code", "1") != "0":
                    raise RuntimeError(f"error_code={getattr(rs, 'error_code', '?')} {getattr(rs, 'error_msg', '')}")
                rows: list[list[Any]] = []
                while getattr(rs, "error_code", "1") == "0" and rs.next():
                    rows.append(rs.get_row_data())
                df = normalize_daily_rows(rows, list(getattr(rs, "fields", []) or DAILY_FIELDS), sym)
                _atomic_write_parquet(df, out_fp)
                daily_written += 1
                total_rows += len(df)
                elapsed = time.perf_counter() - t0
                eta = _format_eta(elapsed, i, len(symbols))
                print(
                    f"[BaoStock 日线 {i}/{len(symbols)} ({pct}%)] {sym} | 写入 {len(df)} 行 | "
                    f"已用 {elapsed:.0f}s | 预计剩余 {eta}",
                    flush=True,
                )
            except Exception as exc:  # noqa: BLE001 - keep fetching remaining symbols
                failures.append(f"daily:{sym}:{exc}")
                print(f"  warn 日线 {sym} 失败: {exc}", file=sys.stderr, flush=True)
            finally:
                if args.sleep > 0:
                    time.sleep(args.sleep)

        if quarters:
            print(
                f"[BaoStock 阶段 2/2] 季度股本抓取 {len(symbols)} 只 x {len(quarters)} 季 "
                f"-> {shares_dir}",
                flush=True,
            )
            t1 = time.perf_counter()
            for i, sym in enumerate(symbols, 1):
                out_fp = shares_dir / f"{sym}.parquet"
                pct = int(i * 100 / max(len(symbols), 1))
                if not _needs_fetch(out_fp, args.refresh):
                    shares_skipped += 1
                    elapsed = time.perf_counter() - t1
                    eta = _format_eta(elapsed, i, len(symbols))
                    print(
                        f"[BaoStock 股本 {i}/{len(symbols)} ({pct}%)] {sym} | 已缓存跳过 | "
                        f"已用 {elapsed:.0f}s | 预计剩余 {eta}",
                        flush=True,
                    )
                    continue
                code = symbol_to_baostock(sym)
                all_rows: list[list[Any]] = []
                share_fields: list[str] = []
                ok_any = False
                for (year, quarter) in quarters:
                    try:
                        rs = bs.query_profit_data(code=code, year=year, quarter=quarter)
                        if getattr(rs, "error_code", "1") == "0":
                            ok_any = True
                            share_fields = list(getattr(rs, "fields", []) or share_fields)
                            while rs.error_code == "0" and rs.next():
                                all_rows.append(rs.get_row_data())
                    except Exception as exc:  # noqa: BLE001
                        failures.append(f"shares:{sym}:{year}Q{quarter}:{exc}")
                    finally:
                        if args.shares_sleep > 0:
                            time.sleep(args.shares_sleep)
                if not ok_any:
                    failures.append(f"shares:{sym}:all_quarters_failed")
                    print(f"  warn 股本 {sym} 全部季度请求失败，未写缓存", file=sys.stderr, flush=True)
                    continue
                default_fields = ["code", "pubDate", "statDate", "roeAvg", "npMargin", "gpMargin", "netProfit", "epsTTM", "MBRevenue", "totalShare", "liqaShare"]
                sdf = normalize_share_rows(all_rows, share_fields or default_fields, sym)
                _atomic_write_parquet(sdf, out_fp)
                shares_written += 1
                elapsed = time.perf_counter() - t1
                eta = _format_eta(elapsed, i, len(symbols))
                print(
                    f"[BaoStock 股本 {i}/{len(symbols)} ({pct}%)] {sym} | 写入 {len(sdf)} 期 | "
                    f"已用 {elapsed:.0f}s | 预计剩余 {eta}",
                    flush=True,
                )
        else:
            print("[BaoStock 阶段 2/2] 已跳过季度股本抓取（--skip-shares / lookback=0）", flush=True)
    finally:
        try:
            bs.logout()
        except Exception:
            pass

    elapsed = time.perf_counter() - started
    print(
        f"[BaoStock 完成] 耗时 {elapsed:.1f}s | 日线: 写入 {daily_written} 只 / 跳过 {daily_skipped} 只 / "
        f"{total_rows:,} 行 | 股本: 写入 {shares_written} 只 / 跳过 {shares_skipped} 只 | "
        f"警告 {len(failures)} 条",
        flush=True,
    )
    if failures:
        print(f"  首条警告: {failures[0]}", file=sys.stderr)
    if daily_written + daily_skipped == 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

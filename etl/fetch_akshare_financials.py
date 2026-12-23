#!/usr/bin/env python
"""Fetch A-share quarterly financial statements via AKShare with PIT-safe dates.

Pulls full-market quarterly tables by report period (much faster and gentler
than looping over 5,000+ tickers):
  - stock_zcfz_em   -> balancesheet.parquet
  - stock_lrb_em    -> income.parquet
  - stock_xjll_em   -> cashflow.parquet
  - stock_yjbb_em   -> yjbb.parquet (carries announcement date for PIT alignment)

Anti-leakage date handling:
  - Joins ``yjbb`` announcement date (``最新公告日期`` / ``公告日期``) onto the
    three statements by ``(symbol, end_date)`` as ``ann_date``.
  - Computes ``effective_ann_date`` as: real ``ann_date`` when present and
    ``>= end_date``; otherwise falls back to the conservative statutory deadline
    (Q1: Apr 30, Q2: Aug 31, Q3: Oct 31, Q4: next Apr 30).
  - Tags every row with ``ann_date_source`` (``"yjbb_em"`` or
    ``"statutory_fallback"``) so downstream backtests never confuse the two.

Outputs to ``<data_root>/financial_ak/`` (isolated from Tushare ``financial/``).

Examples::

    python etl/fetch_akshare_financials.py --dry-run
    python etl/fetch_akshare_financials.py --start-year 2021
    python etl/fetch_akshare_financials.py --self-test
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
QUARTERS: tuple[str, ...] = ("0331", "0630", "0930", "1231")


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


def code6_to_symbol(code: Any) -> str:
    """Normalize A-share 6-digit code (e.g. ``600519`` / ``SH600519``) -> ``SH600519``."""
    s = str(code or "").strip().upper()
    if s.startswith(("SH", "SZ", "BJ")) and len(s) == 8:
        return s
    if "." in s:
        left, right = s.split(".", 1)
        if right in ("SH", "SZ", "BJ"):
            return f"{right}{left.zfill(6)}"
    digits = "".join(ch for ch in s if ch.isdigit())
    if not digits:
        return ""
    d6 = digits.zfill(6)[-6:]
    if d6.startswith(("6", "9")):
        return f"SH{d6}"
    if d6.startswith(("4", "8")):
        return f"BJ{d6}"
    return f"SZ{d6}"


def statutory_deadline(end_date: dt.date) -> dt.date:
    """Conservative A-share statutory filing deadline for a report period end date."""
    y, m = end_date.year, end_date.month
    if m == 3:
        return dt.date(y, 4, 30)
    if m == 6:
        return dt.date(y, 8, 31)
    if m == 9:
        return dt.date(y, 10, 31)
    return dt.date(y + 1, 4, 30)


def build_report_dates(start_year: int, end_year: int, today: dt.date | None = None) -> list[str]:
    """Return completed ``YYYYMMDD`` quarter-end report dates within [start_year, end_year]."""
    ref = today or dt.date.today()
    dates: list[str] = []
    for y in range(start_year, end_year + 1):
        for q in QUARTERS:
            d = dt.date(y, int(q[:2]), int(q[2:]))
            # Only fetch periods whose statutory deadline is at least plausibly underway
            if d < ref:
                dates.append(f"{y}{q}")
    return dates


def _pick_col(cols: list[str], candidates: tuple[str, ...]) -> str | None:
    for c in candidates:
        if c in cols:
            return c
    for c in cols:
        for cand in candidates:
            if cand in c:
                return c
    return None


def attach_pit_dates(df: Any, yjbb_ann_map: dict[tuple[str, dt.date], dt.date], end_date: dt.date) -> Any:
    """Standardize ``symbol``, ``end_date``, ``ann_date``, ``effective_ann_date`` and ``ann_date_source``."""
    import pandas as pd

    out = df.copy()
    code_col = _pick_col(list(out.columns), ("股票代码", "代码", "SECUCODE", "symbol"))
    if code_col is None:
        raise ValueError(f"Missing stock code column in DataFrame columns: {list(out.columns)[:10]}")
    out["symbol"] = out[code_col].map(code6_to_symbol)
    out = out[out["symbol"] != ""].copy()
    out["end_date"] = end_date

    fallback = statutory_deadline(end_date)
    ann_vals: list[dt.date | None] = []
    eff_vals: list[dt.date] = []
    src_vals: list[str] = []

    inline_ann_col = _pick_col(list(out.columns), ("公告日期", "最新公告日期", "NOTICE_DATE"))
    inline_ann_series = (
        pd.to_datetime(out[inline_ann_col], errors="coerce").dt.date if inline_ann_col else None
    )

    for idx, sym in enumerate(out["symbol"].tolist()):
        ann_d: dt.date | None = None
        if inline_ann_series is not None:
            raw_d = inline_ann_series.iloc[idx]
            if pd.notna(raw_d) and isinstance(raw_d, dt.date) and raw_d >= end_date:
                ann_d = raw_d
        if ann_d is None:
            mapped = yjbb_ann_map.get((sym, end_date))
            if mapped is not None and mapped >= end_date:
                ann_d = mapped
        if ann_d is not None:
            ann_vals.append(ann_d)
            eff_vals.append(ann_d)
            src_vals.append("yjbb_em")
        else:
            ann_vals.append(None)
            eff_vals.append(fallback)
            src_vals.append("statutory_fallback")

    out["ann_date"] = ann_vals
    out["effective_ann_date"] = eff_vals
    out["ann_date_source"] = src_vals
    return out


def _extract_yjbb_ann_map(yjbb_df: Any, end_date: dt.date) -> dict[tuple[str, dt.date], dt.date]:
    import pandas as pd

    if yjbb_df is None or len(yjbb_df) == 0:
        return {}
    cols = list(yjbb_df.columns)
    code_col = _pick_col(cols, ("股票代码", "代码", "SECUCODE"))
    ann_col = _pick_col(cols, ("最新公告日期", "公告日期", "NOTICE_DATE"))
    if not code_col or not ann_col:
        return {}
    codes = yjbb_df[code_col].map(code6_to_symbol)
    anns = pd.to_datetime(yjbb_df[ann_col], errors="coerce").dt.date
    mapping: dict[tuple[str, dt.date], dt.date] = {}
    for sym, ad in zip(codes.tolist(), anns.tolist()):
        if sym and pd.notna(ad) and isinstance(ad, dt.date) and ad >= end_date:
            key = (sym, end_date)
            # Keep earliest observed announcement date per (symbol, end_date) for PIT safety
            prev = mapping.get(key)
            if prev is None or ad < prev:
                mapping[key] = ad
    return mapping


def _self_test() -> int:
    import pandas as pd

    assert code6_to_symbol("600519") == "SH600519"
    assert code6_to_symbol("000001") == "SZ000001"
    assert code6_to_symbol("830799") == "BJ830799"
    assert code6_to_symbol("600519.SH") == "SH600519"
    assert statutory_deadline(dt.date(2024, 3, 31)) == dt.date(2024, 4, 30)
    assert statutory_deadline(dt.date(2024, 6, 30)) == dt.date(2024, 8, 31)
    assert statutory_deadline(dt.date(2024, 9, 30)) == dt.date(2024, 10, 31)
    assert statutory_deadline(dt.date(2024, 12, 31)) == dt.date(2025, 4, 30)

    ed = dt.date(2024, 12, 31)
    yjbb = pd.DataFrame(
        {"股票代码": ["600519", "000001"], "最新公告日期": ["2025-04-03", None]}
    )
    ann_map = _extract_yjbb_ann_map(yjbb, ed)
    stmt = pd.DataFrame({"股票代码": ["600519", "000001"], "营业收入": [100.0, 200.0]})
    res = attach_pit_dates(stmt, ann_map, ed)
    assert res.loc[res["symbol"] == "SH600519", "effective_ann_date"].iloc[0] == dt.date(2025, 4, 3)
    assert res.loc[res["symbol"] == "SH600519", "ann_date_source"].iloc[0] == "yjbb_em"
    assert res.loc[res["symbol"] == "SZ000001", "effective_ann_date"].iloc[0] == dt.date(2025, 4, 30)
    assert res.loc[res["symbol"] == "SZ000001", "ann_date_source"].iloc[0] == "statutory_fallback"
    print("self-test OK")
    return 0


def _fetch_one(fn: Any, report_date: str, sleep_s: float) -> Any:
    try:
        return fn(date=report_date)
    finally:
        if sleep_s > 0:
            time.sleep(sleep_s)


def _save_table(frames: list[Any], out_path: Path) -> int:
    import pandas as pd

    if not frames:
        return 0
    combined = pd.concat(frames, ignore_index=True)
    # Deduplicate exact (symbol, end_date) keeping earliest effective_ann_date
    if {"symbol", "end_date", "effective_ann_date"}.issubset(combined.columns):
        combined = combined.sort_values(["symbol", "end_date", "effective_ann_date"]).drop_duplicates(
            subset=["symbol", "end_date"], keep="first"
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(out_path, index=False, compression="zstd")
    return len(combined)


def build_parser() -> argparse.ArgumentParser:
    cur_year = dt.date.today().year
    parser = argparse.ArgumentParser(
        prog="fetch_akshare_financials.py",
        description=(
            "使用 AKShare 按报告期整表拉取 A 股三大财报 + 业绩报表公告日（写入 "
            "<data_root>/financial_ak/），自动计算 PIT 安全的 effective_ann_date。"
        ),
    )
    parser.add_argument("--start-year", type=int, default=cur_year - 4, help="起始报告年份（默认近 5 年）")
    parser.add_argument("--end-year", type=int, default=cur_year, help="结束报告年份（默认今年）")
    parser.add_argument(
        "--data-root",
        default=None,
        metavar="DIR",
        help="AlphaLab 数据根目录（默认: $ALPHALAB_DATA_ROOT 或 ./data）",
    )
    parser.add_argument("--sleep", type=float, default=0.8, help="每次接口请求间隔秒数（礼貌限速）")
    parser.add_argument("--dry-run", action="store_true", help="只打印将拉取的报告期与输出路径，不联网、不写文件")
    parser.add_argument("--self-test", action="store_true", help="运行离线 PIT 对齐与代码标准化自测")
    return parser


def main(argv: list[str] | None = None) -> int:
    _ensure_utf8_stdio()
    args = build_parser().parse_args(argv)
    if args.self_test:
        return _self_test()

    data_root = Path(args.data_root).expanduser() if args.data_root else _default_data_root()
    out_dir = data_root / "financial_ak"
    dates = build_report_dates(args.start_year, args.end_year)

    if args.dry_run:
        print("[dry-run] AlphaLab AKShare A-share quarterly financials fetcher: nothing is downloaded or written.")
        print(f"out_dir : {out_dir}")
        print(f"quarters: {len(dates)} ({dates[0]} .. {dates[-1]})" if dates else "quarters: 0")
        print("tables  : yjbb.parquet, balancesheet.parquet, income.parquet, cashflow.parquet")
        print("note    : requires akshare (pip install '.[etl]'); tags real vs statutory_fallback ann_date.")
        return 0

    try:
        import akshare as ak
    except ImportError:
        print(
            "Missing dependency: akshare. Install it with:\n"
            "  pip install akshare   (or: pip install -e '.[etl]')",
            file=sys.stderr,
        )
        return 1

    print(f"Fetching AKShare quarterly financials ({len(dates)} quarters: {dates[0]}..{dates[-1]}) -> {out_dir}", flush=True)
    yjbb_frames: list[Any] = []
    bs_frames: list[Any] = []
    inc_frames: list[Any] = []
    cf_frames: list[Any] = []
    failures: list[str] = []

    for idx, rd in enumerate(dates, 1):
        ed = dt.date(int(rd[:4]), int(rd[4:6]), int(rd[6:]))
        print(f"[AKShare 财报 {idx}/{len(dates)}] {rd} ({int(idx * 100 / len(dates))}%)", flush=True)
        ann_map: dict[tuple[str, dt.date], dt.date] = {}
        try:
            yjbb_df = _fetch_one(ak.stock_yjbb_em, rd, args.sleep)
            if yjbb_df is not None and len(yjbb_df) > 0:
                ann_map = _extract_yjbb_ann_map(yjbb_df, ed)
                yjbb_frames.append(attach_pit_dates(yjbb_df, ann_map, ed))
        except Exception as exc:
            failures.append(f"yjbb:{rd}:{exc}")
            print(f"  warn yjbb {rd}: {exc}", file=sys.stderr, flush=True)

        for label, fn, bucket in (
            ("balancesheet", ak.stock_zcfz_em, bs_frames),
            ("income", ak.stock_lrb_em, inc_frames),
            ("cashflow", ak.stock_xjll_em, cf_frames),
        ):
            try:
                raw_df = _fetch_one(fn, rd, args.sleep)
                if raw_df is not None and len(raw_df) > 0:
                    bucket.append(attach_pit_dates(raw_df, ann_map, ed))
            except Exception as exc:
                failures.append(f"{label}:{rd}:{exc}")
                print(f"  warn {label} {rd}: {exc}", file=sys.stderr, flush=True)

    counts = {
        "yjbb": _save_table(yjbb_frames, out_dir / "yjbb.parquet"),
        "balancesheet": _save_table(bs_frames, out_dir / "balancesheet.parquet"),
        "income": _save_table(inc_frames, out_dir / "income.parquet"),
        "cashflow": _save_table(cf_frames, out_dir / "cashflow.parquet"),
    }
    print(f"Saved AKShare financial tables to {out_dir}: {counts}", flush=True)
    if failures:
        print(f"Completed with {len(failures)} partial warning(s); first: {failures[0]}", file=sys.stderr)
    return 0 if any(v > 0 for v in counts.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())

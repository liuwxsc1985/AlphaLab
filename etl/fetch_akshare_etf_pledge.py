#!/usr/bin/env python
"""Resumable, polite AKShare fetcher for core ETFs and weekly pledge snapshots.

Fetches two zero-cost datasets into ``<data_root>/``:

1. Core ETF daily OHLCV via ``ak.fund_etf_hist_em`` (default ``qfq``) ->
   ``<data_root>/etf_daily/<symbol>.parquet`` (default 10 core ETFs).
2. Weekly A-share equity pledge ratio snapshots via the Eastmoney pledge API.
   AKShare has renamed this function across releases, so we dynamically try
   ``stock_gpzy_pledge_ratio_em`` then ``stock_em_gpzy_pledge_ratio`` and emit
   an explicit error listing available pledge functions if neither exists.
   One Parquet per snapshot under ``<data_root>/pledge_raw/YYYY-MM-DD.parquet``.

Completed files are skipped on re-run.  No network access happens with
``--dry-run`` or ``--self-test`` (and neither requires ``akshare`` installed).

Examples::

    python etl/fetch_akshare_etf_pledge.py --dry-run
    python etl/fetch_akshare_etf_pledge.py --skip-pledge
    python etl/fetch_akshare_etf_pledge.py --pledge-dates 2024-04-19,2024-04-26
    python etl/fetch_akshare_etf_pledge.py --self-test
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

DEFAULT_ETF_SYMBOLS: tuple[str, ...] = (
    "511260",
    "518880",
    "510300",
    "510500",
    "159915",
    "159985",
    "159980",
    "159981",
    "511880",
    "512890",
)

PLEDGE_FUNCTION_CANDIDATES: tuple[str, ...] = (
    "stock_gpzy_pledge_ratio_em",
    "stock_em_gpzy_pledge_ratio",
)

ETF_COLUMNS: tuple[str, ...] = (
    "date",
    "open",
    "close",
    "high",
    "low",
    "volume",
    "amount",
    "pct_chg",
    "turnover",
)

PLEDGE_COLUMNS: tuple[str, ...] = (
    "symbol",
    "name",
    "snapshot_date",
    "industry",
    "pledge_ratio",
    "pledge_shares",
    "pledge_mv",
    "pledge_count",
    "unrestricted_pledge_shares",
    "restricted_pledge_shares",
)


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
    """Normalize ``600000`` / ``sh.600000`` / ``600000.SH`` -> ``SH600000``."""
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


def _pick_col(columns: list[str], candidates: tuple[str, ...]) -> str | None:
    for cand in candidates:
        if cand in columns:
            return cand
    for col in columns:
        for cand in candidates:
            if cand and cand in str(col):
                return str(col)
    return None


def _atomic_write_parquet(df: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_parquet(tmp, index=False, compression="zstd")
    tmp.replace(path)


def _needs_fetch(path: Path, refresh: bool) -> bool:
    return refresh or not path.exists()


def parse_date_str(value: Any) -> dt.date | None:
    if value is None:
        return None
    if isinstance(value, dt.datetime):
        return value.date()
    if isinstance(value, dt.date):
        return value
    text = str(value).strip()
    if len(text) == 8 and text.isdigit():
        text = f"{text[:4]}-{text[4:6]}-{text[6:]}"
    if len(text) < 10:
        return None
    try:
        return dt.date.fromisoformat(text[:10])
    except ValueError:
        return None


def weekly_fridays(end_date: dt.date, weeks: int) -> list[dt.date]:
    """Return the last ``weeks`` Fridays on/before ``end_date`` (oldest first)."""
    if weeks <= 0:
        return []
    # weekday(): Monday=0 .. Friday=4 .. Sunday=6
    offset = (end_date.weekday() - 4) % 7
    last_friday = end_date - dt.timedelta(days=offset)
    dates = [last_friday - dt.timedelta(days=7 * k) for k in range(weeks)]
    dates.reverse()
    return dates


def normalize_etf_df(df: Any, symbol: str) -> Any:
    """Normalize ``fund_etf_hist_em`` columns to date/open/close/high/low/volume/..."""
    import pandas as pd

    if df is None or len(df) == 0:
        return pd.DataFrame({c: pd.Series(dtype="float64") for c in ETF_COLUMNS if c != "date"} | {"date": pd.Series(dtype="object")})
    cols = [str(c) for c in df.columns]
    src = {str(c): c for c in df.columns}

    date_col = _pick_col(cols, ("日期", "date", "交易日期"))
    open_col = _pick_col(cols, ("开盘", "open"))
    close_col = _pick_col(cols, ("收盘", "close"))
    high_col = _pick_col(cols, ("最高", "high"))
    low_col = _pick_col(cols, ("最低", "low"))
    if date_col is None or open_col is None or close_col is None:
        raise ValueError(f"ETF {symbol} 返回列缺少日期/开盘/收盘: {cols[:15]}")

    def opt(cands: tuple[str, ...]) -> Any:
        c = _pick_col(cols, cands)
        if c is None:
            return pd.Series([float("nan")] * len(df), index=df.index, dtype="float64")
        return pd.to_numeric(df[src[c]], errors="coerce")

    out = pd.DataFrame(
        {
            "date": pd.to_datetime(df[src[date_col]], errors="coerce").dt.date,
            "open": pd.to_numeric(df[src[open_col]], errors="coerce"),
            "close": pd.to_numeric(df[src[close_col]], errors="coerce"),
            "high": opt(("最高", "high")),
            "low": opt(("最低", "low")),
            "volume": opt(("成交量", "volume")),
            "amount": opt(("成交额", "amount")),
            "pct_chg": opt(("涨跌幅", "pct_chg")),
            "turnover": opt(("换手率", "turnover")),
        }
    )
    out = out.dropna(subset=["date"]).sort_values("date", kind="stable")
    out = out.drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
    return out[list(ETF_COLUMNS)]


def normalize_pledge_df(df: Any, snapshot_date: dt.date | None = None) -> Any:
    """Normalize Eastmoney/akshare pledge-ratio rows into our schema."""
    import pandas as pd

    if df is None or len(df) == 0:
        return pd.DataFrame({c: pd.Series(dtype="object") for c in PLEDGE_COLUMNS})
    cols = [str(c) for c in df.columns]
    src = {str(c): c for c in df.columns}

    code_col = _pick_col(cols, ("股票代码", "代码", "SECUCODE", "symbol"))
    if code_col is None:
        raise ValueError(f"质押数据返回列缺少股票代码: {cols[:15]}")
    ratio_col = _pick_col(cols, ("质押比例", "pledge_ratio", "PLEDGE_RATIO"))
    if ratio_col is None:
        raise ValueError(f"质押数据返回列缺少质押比例: {cols[:15]}")

    date_col = _pick_col(cols, ("交易日期", "TRADE_DATE", "snapshot_date"))
    if date_col is not None:
        parsed = pd.to_datetime(df[src[date_col]], errors="coerce").dt.date
    else:
        parsed = pd.Series([snapshot_date] * len(df), index=df.index, dtype="object")
    if snapshot_date is not None:
        fill = pd.Series([snapshot_date] * len(df), index=df.index, dtype="object")
        parsed = parsed.where(parsed.notna(), fill)

    def text_col(cands: tuple[str, ...]) -> Any:
        c = _pick_col(cols, cands)
        if c is None:
            return pd.Series([None] * len(df), index=df.index, dtype="object")
        return df[src[c]].astype("object")

    def num_col(cands: tuple[str, ...]) -> Any:
        c = _pick_col(cols, cands)
        if c is None:
            return pd.Series([float("nan")] * len(df), index=df.index, dtype="float64")
        return pd.to_numeric(df[src[c]], errors="coerce").astype("float64")

    out = pd.DataFrame(
        {
            "symbol": df[src[code_col]].map(normalize_symbol),
            "name": text_col(("股票简称", "name")),
            "snapshot_date": parsed,
            "industry": text_col(("所属行业", "行业", "industry")),
            "pledge_ratio": num_col(("质押比例", "pledge_ratio", "PLEDGE_RATIO")),
            "pledge_shares": num_col(("质押股数", "pledge_shares")),
            "pledge_mv": num_col(("质押市值", "pledge_mv")),
            "pledge_count": num_col(("质押笔数", "pledge_count")),
            "unrestricted_pledge_shares": num_col(("无限售股质押数", "unrestricted_pledge_shares")),
            "restricted_pledge_shares": num_col(("限售股质押数", "restricted_pledge_shares")),
        }
    )
    out = out[out["symbol"].astype(str) != ""].copy()
    out = out.dropna(subset=["snapshot_date"]).sort_values(["snapshot_date", "symbol"], kind="stable")
    out = out.drop_duplicates(subset=["symbol", "snapshot_date"], keep="last").reset_index(drop=True)
    return out[list(PLEDGE_COLUMNS)]


def resolve_ak_callable(ak: Any, candidates: tuple[str, ...] = PLEDGE_FUNCTION_CANDIDATES) -> tuple[str, Any]:
    """Return ``(name, callable)`` for the first existing AKShare pledge API."""
    for name in candidates:
        fn = getattr(ak, name, None)
        if callable(fn):
            return name, fn
    available = sorted(n for n in dir(ak) if "pledge" in n.lower() or "gpzy" in n.lower())
    raise RuntimeError(
        "AKShare 中未找到股权质押比例接口（尝试过: "
        + ", ".join(candidates)
        + "）。可能已改名，当前 akshare 可用相关函数: "
        + (", ".join(available) if available else "(无)")
        + "；请升级/降级 akshare 或在 etl/fetch_akshare_etf_pledge.py 中补充新函数名。"
    )


def _format_eta(elapsed: float, done: int, total: int) -> str:
    if done <= 0 or total <= 0 or done >= total:
        return "0s"
    remain = int(max(0.0, (total - done) * (elapsed / done)))
    return f"{remain}s"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fetch_akshare_etf_pledge.py",
        description=(
            "使用 AKShare 抓取核心 ETF 日线（fund_etf_hist_em）与每周股权质押比例快照，"
            "输出到 <data_root>/etf_daily/ 与 <data_root>/pledge_raw/，已完成自动跳过。"
        ),
    )
    parser.add_argument(
        "--data-root",
        default=None,
        metavar="DIR",
        help="AlphaLab 数据根目录（默认: $ALPHALAB_DATA_ROOT 或 ./data）",
    )
    parser.add_argument(
        "--etf-symbols",
        default=",".join(DEFAULT_ETF_SYMBOLS),
        help="ETF 代码列表（逗号分隔，默认 10 只核心 ETF）",
    )
    parser.add_argument("--etf-start-date", default="20180101", help="ETF 起始日期 YYYYMMDD（默认 20180101）")
    parser.add_argument("--etf-end-date", default=None, help="ETF 结束日期 YYYYMMDD（默认今天）")
    parser.add_argument("--etf-adjust", default="qfq", choices=("", "qfq", "hfq"), help="ETF 复权方式（默认 qfq 前复权）")
    parser.add_argument("--pledge-dates", default=None, help="显式质押快照日期列表 YYYY-MM-DD,YYYY-MM-DD（默认最近 N 个周五）")
    parser.add_argument("--pledge-weeks", type=int, default=52, help="默认抓取最近 N 个周五快照（默认 52）")
    parser.add_argument("--pledge-end-date", default=None, help="周度快照结束日期 YYYY-MM-DD（默认今天）")
    parser.add_argument("--skip-etf", action="store_true", help="跳过 ETF 抓取")
    parser.add_argument("--skip-pledge", action="store_true", help="跳过质押快照抓取")
    parser.add_argument("--sleep", type=float, default=0.6, help="每次接口调用后的礼貌间隔秒数（默认 0.6）")
    parser.add_argument("--refresh", action="store_true", help="忽略已有缓存，强制重新抓取")
    parser.add_argument("--dry-run", action="store_true", help="只打印抓取计划，不联网、不写文件")
    parser.add_argument("--self-test", action="store_true", help="运行离线列名标准化/周度日期自测（不联网）")
    return parser


def _self_test() -> int:
    import types

    import pandas as pd

    assert normalize_symbol("600000") == "SH600000"
    assert normalize_symbol("sz.000001") == "SZ000001"
    assert normalize_symbol("159915") == "SZ159915"
    assert normalize_symbol("510300.SH") == "SH510300"

    weeks = weekly_fridays(dt.date(2024, 4, 22), 2)
    assert weeks == [dt.date(2024, 4, 12), dt.date(2024, 4, 19)], weeks
    assert dt.date(2024, 4, 19) in weekly_fridays(dt.date(2024, 4, 26), 52)

    etf_raw = pd.DataFrame(
        {
            "日期": ["2024-04-18", "2024-04-19"],
            "开盘": [3.5, 3.6],
            "收盘": [3.55, 3.65],
            "最高": [3.6, 3.7],
            "最低": [3.45, 3.55],
            "成交量": [100000, 120000],
            "成交额": [355000.0, 438000.0],
            "振幅": [1.0, 1.0],
            "涨跌幅": [0.5, 1.0],
            "涨跌额": [0.01, 0.02],
            "换手率": [0.2, 0.3],
        }
    )
    etf = normalize_etf_df(etf_raw, "510300")
    assert list(etf.columns) == list(ETF_COLUMNS)
    assert len(etf) == 2 and etf.loc[0, "date"] == dt.date(2024, 4, 18)
    assert abs(float(etf.loc[1, "close"]) - 3.65) < 1e-12
    assert abs(float(etf.loc[1, "turnover"]) - 0.3) < 1e-12

    pledge_raw = pd.DataFrame(
        {
            "序号": [1],
            "股票代码": ["600000"],
            "股票简称": ["浦发银行"],
            "交易日期": [dt.date(2024, 4, 19)],
            "所属行业": ["银行"],
            "质押比例": [12.5],
            "质押股数": [1000000.0],
            "质押市值": [1.0e7],
            "质押笔数": [5.0],
            "无限售股质押数": [800000.0],
            "限售股质押数": [200000.0],
            "近一年涨跌幅": [1.0],
            "所属行业代码": ["BK0475"],
        }
    )
    pledge = normalize_pledge_df(pledge_raw, dt.date(2024, 4, 19))
    assert list(pledge.columns) == list(PLEDGE_COLUMNS)
    assert len(pledge) == 1 and pledge.loc[0, "symbol"] == "SH600000"
    assert pledge.loc[0, "snapshot_date"] == dt.date(2024, 4, 19)
    assert abs(float(pledge.loc[0, "pledge_ratio"]) - 12.5) < 1e-12

    fake_ak = types.SimpleNamespace(stock_gpzy_pledge_ratio_em=lambda date: None, stock_gpzy_profile_em=lambda: None)
    name, fn = resolve_ak_callable(fake_ak)
    assert name == "stock_gpzy_pledge_ratio_em" and callable(fn)
    fake_ak2 = types.SimpleNamespace(stock_em_gpzy_pledge_ratio=lambda date: None)
    name2, _ = resolve_ak_callable(fake_ak2)
    assert name2 == "stock_em_gpzy_pledge_ratio"
    try:
        resolve_ak_callable(types.SimpleNamespace())
        raise AssertionError("expected RuntimeError for missing pledge API")
    except RuntimeError as exc:
        assert "未找到股权质押比例接口" in str(exc)

    with tempfile.TemporaryDirectory() as tmp:
        fp = Path(tmp) / "510300.parquet"
        _atomic_write_parquet(etf, fp)
        assert fp.exists() and _needs_fetch(fp, refresh=False) is False
        assert _needs_fetch(fp, refresh=True) is True
        assert len(pd.read_parquet(fp)) == 2

    print("self-test OK")
    return 0


def main(argv: list[str] | None = None) -> int:
    _ensure_utf8_stdio()
    args = build_parser().parse_args(argv)
    if args.self_test:
        return _self_test()

    data_root = Path(args.data_root).expanduser() if args.data_root else _default_data_root()
    etf_dir = data_root / "etf_daily"
    pledge_dir = data_root / "pledge_raw"

    today = dt.date.today()
    etf_end = parse_date_str(args.etf_end_date) or today
    etf_start_str = str(args.etf_start_date).replace("-", "")
    etf_end_str = etf_end.strftime("%Y%m%d")
    etf_codes = [c.strip() for c in args.etf_symbols.split(",") if c.strip()]

    pledge_end = parse_date_str(args.pledge_end_date) or today
    if args.pledge_dates:
        pledge_dates: list[dt.date] = []
        for part in args.pledge_dates.split(","):
            d = parse_date_str(part.strip())
            if d is None:
                print(f"错误：无法解析质押快照日期 {part!r}", file=sys.stderr)
                return 2
            pledge_dates.append(d)
        pledge_dates = sorted(set(pledge_dates))
    else:
        pledge_dates = weekly_fridays(pledge_end, int(args.pledge_weeks))

    if args.dry_run:
        print("[dry-run] AlphaLab AKShare ETF + 周度股权质押抓取器：不联网、不写文件。")
        print(f"data_root  : {data_root}")
        print(f"etf_dir    : {etf_dir}  (每只 ETF 一个 Parquet，已完成自动跳过)")
        if args.skip_etf:
            print("etf        : 跳过（--skip-etf）")
        else:
            print(f"etf_symbols: {len(etf_codes)} 只 ({','.join(etf_codes)})")
            print(f"etf_range  : {etf_start_str} .. {etf_end_str} | adjust={args.etf_adjust or 'none'} | fund_etf_hist_em")
        print(f"pledge_dir : {pledge_dir}  (每个快照一个 YYYY-MM-DD.parquet，已完成自动跳过)")
        if args.skip_pledge:
            print("pledge     : 跳过（--skip-pledge）")
        else:
            if pledge_dates:
                print(
                    f"pledge     : {len(pledge_dates)} 个周度快照 "
                    f"({pledge_dates[0]} .. {pledge_dates[-1]})"
                )
            else:
                print("pledge     : 0 个快照（--pledge-weeks 0）")
            print(f"pledge_api : 依次尝试 {', '.join(PLEDGE_FUNCTION_CANDIDATES)}")
        print(f"sleep      : {args.sleep}s/请求；--refresh 强制重抓")
        print("note       : 需要 akshare（pip install akshare 或 pip install -e '.[etl]'）；请礼貌限速。")
        return 0

    try:
        import akshare as ak
    except ImportError:
        print(
            "缺少依赖：akshare。请先安装：\n"
            "  pip install akshare   (或: pip install -e '.[etl]')",
            file=sys.stderr,
        )
        return 1

    started = time.perf_counter()
    failures: list[str] = []
    etf_written = 0
    etf_skipped = 0
    etf_rows = 0
    pledge_written = 0
    pledge_skipped = 0
    pledge_rows = 0
    fatal_pledge_missing = False

    if not args.skip_etf:
        print(f"[AKShare 阶段 1/2] 核心 ETF 日线 {len(etf_codes)} 只 ({etf_start_str}..{etf_end_str}) -> {etf_dir}", flush=True)
        t0 = time.perf_counter()
        for i, code in enumerate(etf_codes, 1):
            out_fp = etf_dir / f"{code}.parquet"
            pct = int(i * 100 / max(len(etf_codes), 1))
            if not _needs_fetch(out_fp, args.refresh):
                etf_skipped += 1
                elapsed = time.perf_counter() - t0
                eta = _format_eta(elapsed, i, len(etf_codes))
                print(
                    f"[AKShare ETF {i}/{len(etf_codes)} ({pct}%)] {code} | 已缓存跳过 | "
                    f"已用 {elapsed:.0f}s | 预计剩余 {eta}",
                    flush=True,
                )
                continue
            try:
                raw = ak.fund_etf_hist_em(
                    symbol=code,
                    period="daily",
                    start_date=etf_start_str,
                    end_date=etf_end_str,
                    adjust=args.etf_adjust,
                )
                df = normalize_etf_df(raw, code)
                if len(df) == 0:
                    raise RuntimeError("返回空表")
                _atomic_write_parquet(df, out_fp)
                etf_written += 1
                etf_rows += len(df)
                elapsed = time.perf_counter() - t0
                eta = _format_eta(elapsed, i, len(etf_codes))
                print(
                    f"[AKShare ETF {i}/{len(etf_codes)} ({pct}%)] {code} | 写入 {len(df)} 行 | "
                    f"已用 {elapsed:.0f}s | 预计剩余 {eta}",
                    flush=True,
                )
            except Exception as exc:  # noqa: BLE001
                failures.append(f"etf:{code}:{exc}")
                print(f"  warn ETF {code} 失败: {exc}", file=sys.stderr, flush=True)
            finally:
                if args.sleep > 0:
                    time.sleep(args.sleep)
    else:
        print("[AKShare 阶段 1/2] 已跳过 ETF 抓取（--skip-etf）", flush=True)

    if not args.skip_pledge:
        try:
            pledge_name, pledge_fn = resolve_ak_callable(ak)
        except RuntimeError as exc:
            fatal_pledge_missing = True
            print(f"错误：{exc}", file=sys.stderr, flush=True)
            pledge_name, pledge_fn = "", None
        if pledge_fn is not None:
            print(
                f"[AKShare 阶段 2/2] 周度股权质押快照 {len(pledge_dates)} 期 "
                f"({pledge_dates[0] if pledge_dates else '-'}..{pledge_dates[-1] if pledge_dates else '-'}) "
                f"via {pledge_name} -> {pledge_dir}",
                flush=True,
            )
            t1 = time.perf_counter()
            for i, d in enumerate(pledge_dates, 1):
                ds = d.isoformat()
                out_fp = pledge_dir / f"{ds}.parquet"
                pct = int(i * 100 / max(len(pledge_dates), 1))
                if not _needs_fetch(out_fp, args.refresh):
                    pledge_skipped += 1
                    elapsed = time.perf_counter() - t1
                    eta = _format_eta(elapsed, i, len(pledge_dates))
                    print(
                        f"[AKShare 质押 {i}/{len(pledge_dates)} ({pct}%)] {ds} | 已缓存跳过 | "
                        f"已用 {elapsed:.0f}s | 预计剩余 {eta}",
                        flush=True,
                    )
                    continue
                try:
                    raw = pledge_fn(date=d.strftime("%Y%m%d"))
                    df = normalize_pledge_df(raw, d)
                    if len(df) == 0:
                        raise RuntimeError("返回空表")
                    _atomic_write_parquet(df, out_fp)
                    pledge_written += 1
                    pledge_rows += len(df)
                    elapsed = time.perf_counter() - t1
                    eta = _format_eta(elapsed, i, len(pledge_dates))
                    print(
                        f"[AKShare 质押 {i}/{len(pledge_dates)} ({pct}%)] {ds} | 写入 {len(df)} 行 | "
                        f"已用 {elapsed:.0f}s | 预计剩余 {eta}",
                        flush=True,
                    )
                except Exception as exc:  # noqa: BLE001
                    failures.append(f"pledge:{ds}:{exc}")
                    print(f"  warn 质押 {ds} 失败: {exc}", file=sys.stderr, flush=True)
                finally:
                    if args.sleep > 0:
                        time.sleep(args.sleep)
    else:
        print("[AKShare 阶段 2/2] 已跳过质押快照抓取（--skip-pledge）", flush=True)

    elapsed = time.perf_counter() - started
    print(
        f"[AKShare 完成] 耗时 {elapsed:.1f}s | ETF: 写入 {etf_written} 只 / 跳过 {etf_skipped} 只 / "
        f"{etf_rows:,} 行 | 质押: 写入 {pledge_written} 期 / 跳过 {pledge_skipped} 期 / "
        f"{pledge_rows:,} 行 | 警告 {len(failures)} 条",
        flush=True,
    )
    if failures:
        print(f"  首条警告: {failures[0]}", file=sys.stderr)
    if fatal_pledge_missing and etf_written + etf_skipped == 0:
        return 1
    if not args.skip_etf and etf_written + etf_skipped == 0 and not failures:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

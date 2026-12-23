#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A-share low-frequency event panel (cn_events) from Eastmoney public datacenter JSON.

Tables written (all strictly inside the allowed paths):
  <home>/raw/cn_events/<type>/pages/page_*.json.gz   raw API response per page (resume-safe)
  <home>/raw/cn_events/<type>/raw.jsonl.gz           assembled raw rows
  <home>/raw/cn_events/<type>/meta.json              fetch checkpoint
  <home>/raw/cn_events/_build/                       build stats + validation report
  <home>/parquet/cn_evt_earnings_forecast.parquet    wide table (业绩预告)
  <home>/parquet/cn_evt_buyback.parquet              wide table (股份回购)
  <home>/parquet/cn_evt_holder_change.parquet        wide table (重要股东增减持)
  <home>/parquet/cn_evt_lockup_release.parquet       wide table (限售解禁)
  <home>/parquet/cn_events.parquet                   unified PIT index

Design notes:
  - Standard library only for fetching (akshare/requests are not installed in the
    project venv; the venv is left untouched). pandas/pyarrow/duckdb are existing
    project dependencies used for the build/validation stage.
  - Domestic endpoints are contacted directly: urllib ProxyHandler({}) bypasses
    any ambient HTTP(S) proxy (e.g. 7890). No key, no login, no CAPTCHA bypass.
  - <=0.45-0.6s spacing per page, exponential backoff on 429/5xx/timeouts, and the
    table is stopped immediately on 401/403/captcha. A failed/blocked table is never
    silently turned into a complete table.
  - PIT: notice_date is always the real announcement date (NOTICE_DATE / DIM_DATE).
    It is never replaced by report_date or event_date. RPT_LIFT_STAGE carries no
    announcement date, so lockup_release.notice_date is left NULL instead of being
    fabricated (EUTIME is only a database update timestamp and is kept separately).

Usage:
  python fetch_cn_events.py                 # fetch (resumable) + build + validate
  python fetch_cn_events.py --fetch-only
  python fetch_cn_events.py --build-only
  python fetch_cn_events.py --validate-only
  python fetch_cn_events.py --force         # re-download pages
  python fetch_cn_events.py --tables earnings_forecast,buyback
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import random
import re
import socket
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except Exception:
        pass

DEFAULT_HOME = Path(os.environ.get("ALPHALAB_SCHOLAR_HOME", str(Path.home() / "AlphaLab" / "scholar")))
DATACENTER_URL = "https://datacenter-web.eastmoney.com/api/data/v1/get"
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)
HEADERS = {
    "User-Agent": USER_AGENT,
    "Referer": "https://data.eastmoney.com/",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "zh-CN,zh;q=0.9",
}
WINDOW_START = "2020-01-01"
WINDOW_END = "2026-12-23"
PAGE_SIZE = 500
MIN_INTERVAL = 0.45           # seconds between HTTP requests (polite 0.3-0.6s range)
POLL_JITTER = 0.10
MAX_RETRIES = 5
BACKOFF_BASE = 2.0
BACKOFF_CAP = 30.0
TIMEOUT = 30

SOURCE_EM = "eastmoney_datacenter"

PROGRESS_MAP = {
    "001": "董事会预案",
    "002": "股东大会通过",
    "003": "股东大会否决",
    "004": "实施中",
    "005": "停止实施",
    "006": "完成实施",
}

# ---------------------------------------------------------------------------
# Table definitions (report + server-side filter + deterministic sort)
# ---------------------------------------------------------------------------
TABLES: "OrderedDict[str, Dict[str, Any]]" = OrderedDict([
    ("earnings_forecast", {
        "key": "earnings_forecast",
        "report": "RPT_PUBLIC_OP_NEWPREDICT",
        "filter": f"(NOTICE_DATE>='{WINDOW_START}')(NOTICE_DATE<='{WINDOW_END}')",
        "sort_columns": "NOTICE_DATE,SECURITY_CODE,REPORT_DATE,PREDICT_FINANCE_CODE,PREDICT_TYPE",
        "sort_types": "-1,1,1,1,1",
        "page_size": PAGE_SIZE,
    }),
    ("buyback", {
        "key": "buyback",
        "report": "RPTA_WEB_GETHGLIST_NEW",
        "filter": f"(DIM_DATE>='{WINDOW_START}')(DIM_DATE<='{WINDOW_END}')",
        "sort_columns": "UPD,DIM_DATE,DIM_SCODE",
        "sort_types": "-1,-1,-1",
        "page_size": PAGE_SIZE,
    }),
    ("holder_change", {
        "key": "holder_change",
        "report": "RPT_SHARE_HOLDER_INCREASE",
        "filter": f"(NOTICE_DATE>='{WINDOW_START}')(NOTICE_DATE<='{WINDOW_END}')",
        "sort_columns": "NOTICE_DATE,SECURITY_CODE,HOLDER_NAME,START_DATE,END_DATE,EITIME",
        "sort_types": "-1,1,1,1,1,1",
        "page_size": PAGE_SIZE,
    }),
    ("lockup_release", {
        "key": "lockup_release",
        "report": "RPT_LIFT_STAGE",
        "filter": f"(FREE_DATE>='{WINDOW_START}')(FREE_DATE<='{WINDOW_END}')",
        "sort_columns": "FREE_DATE,SECURITY_CODE,FREE_SHARES_TYPE,CURRENT_FREE_SHARES,BATCH_HOLDER_NUM",
        "sort_types": "1,1,1,1,1",
        "page_size": PAGE_SIZE,
    }),
])


# ---------------------------------------------------------------------------
# Small IO helpers
# ---------------------------------------------------------------------------
def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _read_json(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as fh:
            obj = json.load(fh)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2, default=str)
    os.replace(tmp, path)


def _write_gz_json(path: Path, obj: Any) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, separators=(",", ":"))
    os.replace(tmp, path)


def _read_gz_json(path: Path) -> Any:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return json.load(fh)


class RateLimiter:
    """Minimum spacing across all datacenter requests (single-threaded)."""

    def __init__(self, min_interval: float = MIN_INTERVAL) -> None:
        self.min_interval = min_interval
        self._last = 0.0

    def wait(self) -> None:
        now = time.monotonic()
        target = self._last + self.min_interval + random.uniform(0.0, POLL_JITTER)
        if now < target:
            time.sleep(target - now)
        self._last = time.monotonic()


class BlockedError(RuntimeError):
    """401/403/captcha: stop the table immediately, never bypass."""


class SourceError(RuntimeError):
    """Protocol/API failure: stop the table, report honestly."""


# ---------------------------------------------------------------------------
# Fetch stage
# ---------------------------------------------------------------------------
def _request_json(opener: urllib.request.OpenerDirector, limiter: RateLimiter,
                  params: Dict[str, str]) -> Dict[str, Any]:
    url = DATACENTER_URL + "?" + urllib.parse.urlencode(params)
    last_err = ""
    for attempt in range(MAX_RETRIES):
        limiter.wait()
        req = urllib.request.Request(url, headers=HEADERS)
        try:
            with opener.open(req, timeout=TIMEOUT) as resp:
                raw = resp.read()
            text = raw.decode("utf-8", "replace")
            head = text[:600].lower()
            if any(tok in head for tok in ("captcha", "验证码", "访问过于频繁", "安全验证", "人机验证")):
                raise BlockedError(f"captcha/challenge page from datacenter: {text[:160]!r}")
            try:
                payload = json.loads(text)
            except Exception as exc:
                last_err = f"non-JSON response ({exc}): {text[:160]!r}"
                _sleep_backoff(attempt)
                continue
            if not isinstance(payload, dict):
                last_err = f"unexpected JSON root type {type(payload).__name__}"
                _sleep_backoff(attempt)
                continue
            return payload
        except urllib.error.HTTPError as exc:
            body = ""
            try:
                body = exc.read()[:300].decode("utf-8", "replace")
            except Exception:
                pass
            if exc.code in (401, 403, 418):
                raise BlockedError(f"HTTP {exc.code}: {body[:160]}") from exc
            if exc.code == 429 or 500 <= exc.code < 600:
                last_err = f"HTTP {exc.code}: {body[:120]}"
                delay = _sleep_backoff(attempt)
                ra = exc.headers.get("Retry-After") if exc.headers else None
                if ra and str(ra).strip().isdigit():
                    time.sleep(min(60.0, max(delay, float(ra))))
                continue
            raise SourceError(f"HTTP {exc.code}: {body[:160]}") from exc
        except BlockedError:
            raise
        except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError, OSError) as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            _sleep_backoff(attempt)
            continue
    raise SourceError(f"request failed after {MAX_RETRIES} attempts: {last_err}")


def _sleep_backoff(attempt: int) -> float:
    delay = min(BACKOFF_CAP, BACKOFF_BASE * (2 ** attempt)) + random.uniform(0.0, 0.3)
    time.sleep(delay)
    return delay


def _parse_envelope(payload: Dict[str, Any], report: str) -> Tuple[int, int, List[dict]]:
    """Return (pages, count, data); raises SourceError on any API-level failure."""
    code = payload.get("code")
    if code == 9201:
        return 0, 0, []
    if payload.get("success") is not True or code != 0:
        msg = str(payload.get("message"))[:160]
        raise SourceError(f"{report}: API error code={code} message={msg}")
    res = payload.get("result")
    if not isinstance(res, dict):
        raise SourceError(f"{report}: result missing/not an object")
    pages, count, data = res.get("pages"), res.get("count"), res.get("data")
    if data is None:
        data = []
    if not isinstance(data, list) or not all(isinstance(r, dict) for r in data):
        raise SourceError(f"{report}: result.data is not a list of objects")
    if (not isinstance(pages, int) or isinstance(pages, bool) or pages < 0
            or not isinstance(count, int) or isinstance(count, bool) or count < 0):
        raise SourceError(f"{report}: bad pagination pages={pages!r} count={count!r}")
    return pages, count, data


def _page_params(table: Dict[str, Any], page: int) -> Dict[str, str]:
    return {
        "reportName": table["report"],
        "columns": "ALL",
        "pageNumber": str(page),
        "pageSize": str(table["page_size"]),
        "sortColumns": table["sort_columns"],
        "sortTypes": table["sort_types"],
        "filter": table["filter"],
        "source": "WEB",
        "client": "WEB",
    }


def _expected_page_len(page: int, pages: int, count: int, page_size: int) -> int:
    if pages == 0:
        return 0
    if page < pages:
        return page_size
    return count - page_size * (pages - 1)


def _load_cached_page(path: Path, report: str) -> Tuple[int, int, List[dict]]:
    payload = _read_gz_json(path)
    if not isinstance(payload, dict):
        raise SourceError(f"{report}: cached page {path.name} is malformed")
    return _parse_envelope(payload, report)


def fetch_table(opener: urllib.request.OpenerDirector, limiter: RateLimiter,
                table: Dict[str, Any], raw_root: Path, force: bool = False) -> Dict[str, Any]:
    key, report = table["key"], table["report"]
    tdir = raw_root / key
    pdir = tdir / "pages"
    pdir.mkdir(parents=True, exist_ok=True)
    meta_path = tdir / "meta.json"
    signature = {
        "report": report, "filter": table["filter"],
        "sort_columns": table["sort_columns"], "sort_types": table["sort_types"],
        "page_size": table["page_size"], "columns": "ALL", "source": "WEB", "client": "WEB",
    }
    meta = _read_json(meta_path) or {}
    if force or meta.get("signature") != signature:
        for old in pdir.glob("page_*.json.gz"):
            old.unlink()
        meta = {
            "event_type": key, "report": report, "signature": signature,
            "status": "pending", "pages": None, "count": None, "fetched_pages": 0,
            "rows": 0, "started_at": _now(), "error": None,
        }
        _write_json(meta_path, meta)
    if meta.get("status") == "complete" and not force:
        print(f"[{key}] already complete: {meta.get('rows')} rows / {meta.get('pages')} pages (use --force to refetch)", flush=True)
        return meta

    def page_file(p: int) -> Path:
        return pdir / f"page_{p:05d}.json.gz"

    try:
        # Page 1 (or resume from cached metadata)
        if not (meta.get("pages") is not None and page_file(1).exists()):
            payload = _request_json(opener, limiter, _page_params(table, 1))
            pages, count, data = _parse_envelope(payload, report)
            if pages == 0 and count == 0:
                pass
            elif count == 0 or pages < 1:
                raise SourceError(f"{report}: inconsistent empty envelope pages={pages} count={count}")
            elif len(data) != _expected_page_len(1, pages, count, table["page_size"]):
                raise SourceError(
                    f"{report}: page 1 has {len(data)} rows, expected "
                    f"{_expected_page_len(1, pages, count, table['page_size'])} (pages={pages}, count={count})"
                )
            _write_gz_json(page_file(1), payload)
            meta.update({"pages": pages, "count": count, "status": "running", "error": None,
                         "fetched_pages": 0, "rows": 0, "first_seen_at": meta.get("first_seen_at") or _now()})
            _write_json(meta_path, meta)
        pages, count = int(meta["pages"]), int(meta["count"])
        if pages == 0:
            meta.update({"status": "complete", "fetched_pages": 0, "rows": 0, "completed_at": _now()})
            _write_json(meta_path, meta)
            print(f"[{key}] empty table (0 rows)", flush=True)
            return meta

        total = 0
        fetched_now = 0
        for p in range(1, pages + 1):
            pf = page_file(p)
            expected_len = _expected_page_len(p, pages, count, table["page_size"])
            if pf.exists():
                _, _, data = _load_cached_page(pf, report)
                if len(data) != expected_len:
                    raise SourceError(
                        f"{report}: cached page {p} has {len(data)} rows, expected {expected_len}; "
                        "delete the table raw dir or run with --force"
                    )
            else:
                payload = _request_json(opener, limiter, _page_params(table, p))
                p_pages, p_count, data = _parse_envelope(payload, report)
                if (p_pages, p_count) != (pages, count):
                    raise SourceError(
                        f"{report}: page {p} pagination changed from pages={pages},count={count} "
                        f"to pages={p_pages},count={p_count}; aborting table"
                    )
                if len(data) != expected_len:
                    raise SourceError(
                        f"{report}: page {p}/{pages} has {len(data)} rows, expected {expected_len}"
                    )
                _write_gz_json(pf, payload)
                fetched_now += 1
            total += len(data)
            if total != meta.get("rows") or p != meta.get("fetched_pages"):
                meta.update({"status": "running", "fetched_pages": p, "rows": total,
                             "last_fetch_at": _now()})
                _write_json(meta_path, meta)
            if fetched_now and (fetched_now % 10 == 0 or p == pages):
                print(f"[{key}] page {p}/{pages} rows={total}/{count} fetched_now={fetched_now}", flush=True)

        if total != count:
            raise SourceError(f"{report}: assembled {total} rows but API reported count={count}")
        # assemble raw.jsonl.gz (only after every page is present and validated)
        raw_path = tdir / "raw.jsonl.gz"
        tmp = raw_path.with_name(raw_path.name + ".tmp")
        n_written = 0
        with gzip.open(tmp, "wt", encoding="utf-8") as out:
            for p in range(1, pages + 1):
                _, _, data = _load_cached_page(page_file(p), report)
                for row in data:
                    out.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                    n_written += 1
        if n_written != count:
            tmp.unlink(missing_ok=True)
            raise SourceError(f"{report}: raw assembly wrote {n_written} rows, expected {count}")
        os.replace(tmp, raw_path)
        meta.update({"status": "complete", "fetched_pages": pages, "rows": count,
                     "error": None, "completed_at": _now(), "raw_jsonl": str(raw_path)})
        _write_json(meta_path, meta)
        print(f"[{key}] COMPLETE rows={count} pages={pages} fetched_this_run={fetched_now}", flush=True)
        return meta
    except BlockedError as exc:
        meta.update({"status": "blocked", "error": f"BLOCKED: {exc}", "stopped_at": _now()})
        _write_json(meta_path, meta)
        print(f"[{key}] BLOCKED - table stopped, no bypass attempted: {exc}", flush=True)
        return meta
    except SourceError as exc:
        meta.update({"status": "failed", "error": str(exc), "stopped_at": _now()})
        _write_json(meta_path, meta)
        print(f"[{key}] FAILED - table stopped: {exc}", flush=True)
        return meta


def fetch_all(home: Path, table_keys: Iterable[str], force: bool = False) -> Dict[str, Any]:
    raw_root = home / "raw" / "cn_events"
    raw_root.mkdir(parents=True, exist_ok=True)
    # direct connection: empty ProxyHandler overrides any HTTP(S)_PROXY / registry proxy
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    limiter = RateLimiter()
    results: Dict[str, Any] = {}
    for key in table_keys:
        table = TABLES[key]
        results[key] = fetch_table(opener, limiter, table, raw_root, force=force)
    return results


# ---------------------------------------------------------------------------
# Build stage (clean wide tables + unified index)
# ---------------------------------------------------------------------------
FORECAST_SCHEMA: "OrderedDict[str, str]" = OrderedDict([
    ("code6", "str"), ("symbol", "str"), ("name", "str"),
    ("notice_date", "date"), ("event_date", "date"), ("report_date", "date"),
    ("forecast_type", "str"), ("forecast_finance", "str"), ("forecast_finance_code", "str"),
    ("predict_amt_lower", "float"), ("predict_amt_upper", "float"),
    ("predict_ratio_lower", "float"), ("predict_ratio_upper", "float"),
    ("add_amp_lower", "float"), ("add_amp_upper", "float"),
    ("forecast_jz", "float"), ("increase_jz", "float"), ("preyear_same_period", "float"),
    ("predict_content", "str"), ("change_reason_explain", "str"),
    ("forecast_state", "str"), ("is_latest", "str"),
    ("trade_market", "str"), ("security_type", "str"), ("security_type_code", "str"),
    ("source", "str"), ("raw_json", "str"),
])

BUYBACK_SCHEMA: "OrderedDict[str, str]" = OrderedDict([
    ("code6", "str"), ("symbol", "str"), ("name", "str"),
    ("notice_date", "date"), ("event_date", "date"), ("update_date", "date"), ("board_date", "date"),
    ("plan_start_date", "date"), ("plan_end_date", "date"), ("finish_date", "date"),
    ("progress_code", "str"), ("progress", "str"), ("repurcode", "str"),
    ("plan_amount_lower", "float"), ("plan_amount_upper", "float"),
    ("plan_shares_lower", "float"), ("plan_shares_upper", "float"),
    ("price_cap", "float"), ("price_lower", "float"),
    ("ratio_total_lower", "float"), ("ratio_total_upper", "float"),
    ("done_amount", "float"), ("done_shares", "float"),
    ("done_price_lower", "float"), ("done_price_upper", "float"),
    ("repurchase_objective", "str"), ("share_type", "str"), ("market", "str"), ("remark", "str"),
    ("source", "str"), ("raw_json", "str"),
])

HOLDER_SCHEMA: "OrderedDict[str, str]" = OrderedDict([
    ("code6", "str"), ("symbol", "str"), ("name", "str"),
    ("notice_date", "date"), ("start_date", "date"), ("end_date", "date"), ("event_date", "date"),
    ("holder_name", "str"), ("holder_type", "str"), ("direction", "str"),
    ("change_num_10k", "float"), ("change_num_signed_10k", "float"),
    ("change_num_signed_shares", "float"),
    ("change_pct_total", "float"), ("change_pct_float", "float"),
    ("avg_price", "float"), ("real_price", "float"), ("close_price", "float"),
    ("after_holder_num_10k", "float"), ("hold_ratio_after", "float"),
    ("free_shares_10k", "float"), ("free_shares_ratio", "float"),
    ("trade_date", "date"), ("change_market", "str"), ("eitime", "str"),
    ("source", "str"), ("raw_json", "str"),
])

LOCKUP_SCHEMA: "OrderedDict[str, str]" = OrderedDict([
    ("code6", "str"), ("symbol", "str"), ("name", "str"),
    ("notice_date", "date"), ("event_date", "date"), ("free_shares_type", "str"),
    ("current_free_shares_10k", "float"), ("able_free_shares_10k", "float"),
    ("lift_market_cap_10k", "float"), ("alift_market_cap_10k", "float"),
    ("free_ratio", "float"), ("total_ratio", "float"), ("total_shares_ratio", "float"),
    ("free_shares_10k", "float"), ("non_free_shares_10k", "float"),
    ("batch_holder_num", "int"), ("new_price", "float"),
    ("b20_adjchrate", "float"), ("a20_adjchrate", "float"),
    ("market_type", "str"), ("trade_market_code", "str"), ("security_type_code", "str"),
    ("listing_state", "str"), ("is_new", "str"), ("eitime", "str"),
    ("source", "str"), ("raw_json", "str"),
])

WIDE_SCHEMAS: Dict[str, "OrderedDict[str, str]"] = {
    "earnings_forecast": FORECAST_SCHEMA,
    "buyback": BUYBACK_SCHEMA,
    "holder_change": HOLDER_SCHEMA,
    "lockup_release": LOCKUP_SCHEMA,
}

UNIFIED_SCHEMA: "OrderedDict[str, str]" = OrderedDict([
    ("event_type", "str"), ("code6", "str"), ("symbol", "str"),
    ("notice_date", "date"), ("event_date", "date"), ("report_date", "date"),
    ("subtype", "str"),
    ("val1", "float"), ("val1_name", "str"),
    ("val2", "float"), ("val2_name", "str"),
    ("source", "str"),
])


def _norm_code6(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    s = str(value).strip().upper()
    if not s or s in ("NAN", "NONE", "NULL"):
        return None
    if "." in s:
        s = s.split(".", 1)[0]
    if s.startswith(("SH", "SZ", "BJ")) and len(s) > 2:
        s = s[2:]
    if not re.fullmatch(r"\d{1,6}", s):
        return None
    return s.zfill(6)


def _symbol_for(code6: Optional[str]) -> Optional[str]:
    if not code6 or not re.fullmatch(r"\d{6}", code6):
        return None
    if code6.startswith("92") or code6.startswith(("4", "8")):
        return code6 + ".BJ"
    if code6.startswith("9") or code6.startswith("6"):
        return code6 + ".SH"
    if code6.startswith(("0", "2", "3")):
        return code6 + ".SZ"
    return None


def _is_b_share(code6: Optional[str]) -> bool:
    return bool(code6) and code6.startswith(("900", "200"))


def _infer_holder_type(name: Any) -> Optional[str]:
    if name is None or (isinstance(name, float) and math.isnan(name)):
        return None
    n = str(name).strip()
    if not n:
        return None
    inst_kw = (
        "公司", "企业", "合伙", "基金", "资管", "资产管理", "信托", "计划", "银行", "保险",
        "证券", "投资", "管理中心", "管理中心", "研究院", "研究所", "大学", "学院", "集团",
        "厂", "店", "中心", "事务所", "委员会", "协会", "基金会", "QFII", "社保", "政府",
        "财政", "国有资产", "控股", "实业", "科技", "贸易", "商行", "有限", "股份", "资本",
        "咨询", "经营", "开发", "建设", "发展", "服务", "工作室", "合作社", "研究院",
    )
    if any(k in n.upper() for k in inst_kw):
        return "institution_or_product_inferred"
    if re.fullmatch(r"[\u4e00-\u9fff·\s]{2,5}", n):
        return "individual_inferred"
    return "other_inferred"


def _clean_str_series(s: Any) -> Any:
    import pandas as pd
    if s is None:
        return pd.Series([None], dtype=object)
    return s.where(~s.isna(), None).astype(object)


def _str_col(df: Any, col: str) -> Any:
    import pandas as pd
    if col not in df.columns:
        return pd.Series([None] * len(df), index=df.index, dtype=object)
    s = df[col]
    return s.map(lambda v: None if (v is None or (isinstance(v, float) and math.isnan(v))) else str(v).strip() or None)


def _num_col(df: Any, col: str) -> Any:
    import pandas as pd
    if col not in df.columns:
        return pd.Series([float("nan")] * len(df), index=df.index, dtype="float64")
    return pd.to_numeric(df[col], errors="coerce").astype("float64")


def _date_col(df: Any, col: str) -> Any:
    import pandas as pd
    if col not in df.columns:
        return pd.Series([pd.NaT] * len(df), index=df.index)
    s = df[col]
    return pd.to_datetime(s, errors="coerce").dt.normalize()


def _load_raw_df(raw_path: Path) -> Any:
    import pandas as pd
    records: List[dict] = []
    with gzip.open(raw_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return pd.DataFrame(records)


def _base_drop_stats() -> Dict[str, Any]:
    return {
        "raw_rows": 0, "dropped_bad_code": 0, "dropped_non_a_share": 0,
        "dropped_bad_primary_date": 0, "dropped_out_of_window": 0,
        "dropped_duplicates": 0, "clean_rows": 0, "warnings": {},
        "dirty_examples": [],
    }


def _dedupe(df: Any, key_cols: List[str], stats: Dict[str, Any], prefer_col: Optional[str] = None) -> Any:
    before = len(df)
    if prefer_col and prefer_col in df.columns:
        rank = df[prefer_col].map(lambda v: 0 if str(v).upper() == "T" else 1)
        df = df.assign(_pref_rank=rank).sort_values("_pref_rank", kind="mergesort").drop(columns="_pref_rank")
    df = df.drop_duplicates(subset=key_cols, keep="first")
    stats["dropped_duplicates"] += before - len(df)
    return df


def _dirty_example(row: Any, reason: str) -> dict:
    keys = ("SECURITY_CODE", "SECUCODE", "DIM_SCODE", "NOTICE_DATE", "REPORT_DATE",
            "FREE_DATE", "END_DATE", "DIM_DATE", "HOLDER_NAME", "DIRECTION", "PREDICT_TYPE")
    out = {"reason": reason}
    for k in keys:
        if k in row.index and row[k] is not None and str(row[k]) != "nan":
            out[k] = str(row[k])[:40]
    return out


def _record_dirty(stats: Dict[str, Any], row: Any, reason: str) -> None:
    if len(stats["dirty_examples"]) < 8:
        stats["dirty_examples"].append(_dirty_example(row, reason))


def _attach_symbol(df: Any, code_col_raw: Optional[str] = None) -> Any:
    """Prefer source SECUCODE when its code matches code6; else derive from code6."""
    df["symbol"] = df["code6"].map(_symbol_for)
    if code_col_raw and code_col_raw in df.columns:
        src = df[code_col_raw].map(lambda v: None if (v is None or (isinstance(v, float) and math.isnan(v))) else str(v).strip().upper())
        valid = src.notna() & src.str.match(r"^\d{6}\.(SH|SZ|BJ)$") & (src.str[:6] == df["code6"])
        df.loc[valid, "symbol"] = src[valid]
    return df


def _parse_buyback_progress(code: Any) -> Optional[str]:
    """001-006 have known names; upstream codes 007/008 have no published label,
    so progress stays NULL and progress_code keeps the raw code (no guessing)."""
    if code is None:
        return None
    c = str(code).strip()
    return PROGRESS_MAP.get(c) if c else None


def build_earnings_forecast(raw: Any) -> Tuple[Any, Dict[str, Any]]:
    import pandas as pd
    stats = _base_drop_stats()
    stats["raw_rows"] = len(raw)
    df = raw.copy()
    df["code6"] = df["SECURITY_CODE"].map(_norm_code6) if "SECURITY_CODE" in df else None
    security_type = _str_col(df, "SECURITY_TYPE")

    bad_code = df["code6"].isna()
    for _, row in df[bad_code].head(5).iterrows():
        _record_dirty(stats, row, "bad_code")
    stats["dropped_bad_code"] = int(bad_code.sum())
    df = df[~bad_code].copy()
    security_type = security_type[df.index]

    non_a = df["code6"].map(_is_b_share) | security_type.reindex(df.index).fillna("").str.contains("B股")
    stats["dropped_non_a_share"] = int(non_a.sum())
    df = df[~non_a].copy()
    security_type = security_type.reindex(df.index)

    df["notice_date"] = _date_col(df, "NOTICE_DATE")
    df["report_date"] = _date_col(df, "REPORT_DATE")
    bad_date = df["notice_date"].isna() | df["report_date"].isna()
    for _, row in df[bad_date].head(5).iterrows():
        _record_dirty(stats, row, "bad_date")
    stats["dropped_bad_primary_date"] = int(bad_date.sum())
    df = df[~bad_date].copy()

    lo, hi = pd.Timestamp(WINDOW_START), pd.Timestamp(WINDOW_END)
    out_window = (df["notice_date"] < lo) | (df["notice_date"] > hi)
    stats["dropped_out_of_window"] = int(out_window.sum())
    df = df[~out_window].copy()

    df["name"] = _str_col(df, "SECURITY_NAME_ABBR")
    df["event_date"] = df["notice_date"]
    df["forecast_type"] = _str_col(df, "PREDICT_TYPE")
    df["forecast_finance"] = _str_col(df, "PREDICT_FINANCE")
    df["forecast_finance_code"] = _str_col(df, "PREDICT_FINANCE_CODE")
    df["predict_amt_lower"] = _num_col(df, "PREDICT_AMT_LOWER")
    df["predict_amt_upper"] = _num_col(df, "PREDICT_AMT_UPPER")
    df["predict_ratio_lower"] = _num_col(df, "PREDICT_RATIO_LOWER")
    df["predict_ratio_upper"] = _num_col(df, "PREDICT_RATIO_UPPER")
    df["add_amp_lower"] = _num_col(df, "ADD_AMP_LOWER")
    df["add_amp_upper"] = _num_col(df, "ADD_AMP_UPPER")
    df["forecast_jz"] = _num_col(df, "FORECAST_JZ")
    df["increase_jz"] = _num_col(df, "INCREASE_JZ")
    df["preyear_same_period"] = _num_col(df, "PREYEAR_SAME_PERIOD")
    df["predict_content"] = _str_col(df, "PREDICT_CONTENT")
    df["change_reason_explain"] = _str_col(df, "CHANGE_REASON_EXPLAIN")
    df["forecast_state"] = _str_col(df, "FORECAST_STATE")
    df["is_latest"] = _str_col(df, "IS_LATEST")
    df["trade_market"] = _str_col(df, "TRADE_MARKET")
    df["security_type"] = security_type.loc[df.index]
    df["security_type_code"] = _str_col(df, "SECURITY_TYPE_CODE")
    df["raw_json"] = _str_col(df, "raw_json") if "raw_json" in df.columns else None
    df["source"] = SOURCE_EM + ":RPT_PUBLIC_OP_NEWPREDICT"
    df = _attach_symbol(df, "SECUCODE")

    both = df["predict_amt_lower"].notna() & df["predict_amt_upper"].notna()
    inv = both & (df["predict_amt_lower"] > df["predict_amt_upper"])
    stats["warnings"]["amt_lower_gt_upper"] = int(inv.sum())
    both_a = df["add_amp_lower"].notna() & df["add_amp_upper"].notna()
    inv_a = both_a & (df["add_amp_lower"] > df["add_amp_upper"])
    stats["warnings"]["add_amp_lower_gt_upper"] = int(inv_a.sum())

    key = ["code6", "notice_date", "report_date", "forecast_finance_code", "forecast_type",
           "predict_amt_lower", "predict_amt_upper", "add_amp_lower", "add_amp_upper"]
    df = _dedupe(df, key, stats, prefer_col="is_latest")
    df = df.sort_values(["notice_date", "code6", "report_date"], kind="mergesort").reset_index(drop=True)
    stats["clean_rows"] = len(df)
    return df, stats


def build_buyback(raw: Any) -> Tuple[Any, Dict[str, Any]]:
    import pandas as pd
    stats = _base_drop_stats()
    stats["raw_rows"] = len(raw)
    df = raw.copy()
    df["code6"] = df["DIM_SCODE"].map(_norm_code6) if "DIM_SCODE" in df else None
    bad_code = df["code6"].isna()
    for _, row in df[bad_code].head(5).iterrows():
        _record_dirty(stats, row, "bad_code")
    stats["dropped_bad_code"] = int(bad_code.sum())
    df = df[~bad_code].copy()

    non_a = df["code6"].map(_is_b_share)
    stats["dropped_non_a_share"] = int(non_a.sum())
    df = df[~non_a].copy()

    df["notice_date"] = _date_col(df, "DIM_DATE")
    df["update_date"] = _date_col(df, "UPDATEDATE")
    bad_date = df["notice_date"].isna()
    for _, row in df[bad_date].head(5).iterrows():
        _record_dirty(stats, row, "bad_notice_date")
    stats["dropped_bad_primary_date"] = int(bad_date.sum())
    df = df[~bad_date].copy()

    lo, hi = pd.Timestamp(WINDOW_START), pd.Timestamp(WINDOW_END)
    out_window = (df["notice_date"] < lo) | (df["notice_date"] > hi)
    stats["dropped_out_of_window"] = int(out_window.sum())
    df = df[~out_window].copy()

    df["name"] = _str_col(df, "SECURITYSHORTNAME")
    df["event_date"] = df["notice_date"]
    df["board_date"] = _date_col(df, "DIM_TRADEDATE")
    df["plan_start_date"] = _date_col(df, "REPURSTARTDATE")
    df["plan_end_date"] = _date_col(df, "REPURENDDATE")
    df["finish_date"] = _date_col(df, "FINISHDATE")
    df["progress_code"] = _str_col(df, "REPURPROGRESS")
    df["progress"] = df["progress_code"].map(_parse_buyback_progress)
    df["repurcode"] = _str_col(df, "REPURCODE")

    rep_amount_lower = _num_col(df, "REPURAMOUNTLOWER")
    rep_amount_upper = _num_col(df, "REPURAMOUNTLIMIT")
    df["plan_amount_lower"] = rep_amount_lower.where(rep_amount_lower.notna(), _num_col(df, "JEXX"))
    df["plan_amount_upper"] = rep_amount_upper.where(rep_amount_upper.notna(), _num_col(df, "JESX"))
    df["plan_shares_lower"] = _num_col(df, "REPURNUMLOWER")
    df["plan_shares_upper"] = _num_col(df, "REPURNUMCAP")
    df["price_cap"] = _num_col(df, "REPURPRICECAP")
    df["price_lower"] = _num_col(df, "REPURPRICELOWER")
    df["ratio_total_lower"] = _num_col(df, "ZSZXX")
    df["ratio_total_upper"] = _num_col(df, "ZSZSX")
    df["done_amount"] = _num_col(df, "REPURAMOUNT")
    df["done_shares"] = _num_col(df, "REPURNUM")
    df["done_price_lower"] = _num_col(df, "REPURPRICELOWER1")
    df["done_price_upper"] = _num_col(df, "REPURPRICECAP1")
    df["repurchase_objective"] = _str_col(df, "REPUROBJECTIVE")
    df["share_type"] = _str_col(df, "SHARETYPE")
    df["market"] = _str_col(df, "MARKET")
    df["remark"] = _str_col(df, "REMARK")
    df["source"] = SOURCE_EM + ":RPTA_WEB_GETHGLIST_NEW"
    df["raw_json"] = _str_col(df, "raw_json")
    df = _attach_symbol(df, "SECUCODE")

    both = df["plan_amount_lower"].notna() & df["plan_amount_upper"].notna()
    stats["warnings"]["plan_amount_lower_gt_upper"] = int((both & (df["plan_amount_lower"] > df["plan_amount_upper"])).sum())

    # One row per plan: REPURCODE is the source plan id; rows without it fall back to an
    # event-signature key so unrelated anonymous plans are never collapsed together.
    fb = (
        "NA|" + df["notice_date"].dt.strftime("%Y-%m-%d").fillna("")
        + "|" + df["update_date"].dt.strftime("%Y-%m-%d").fillna("")
        + "|" + df["plan_amount_lower"].map(lambda v: "" if pd.isna(v) else f"{v:.2f}")
        + "|" + df["plan_amount_upper"].map(lambda v: "" if pd.isna(v) else f"{v:.2f}")
    )
    df["_bk"] = df["repurcode"].where(df["repurcode"].notna(), fb)
    key = ["code6", "_bk"]
    before = len(df)
    df = df.sort_values(["update_date", "notice_date"], kind="mergesort")
    df = df.drop_duplicates(subset=key, keep="last")
    stats["dropped_duplicates"] += before - len(df)
    if "_bk" in df.columns:
        df = df.drop(columns="_bk")
    df = df.sort_values(["notice_date", "code6", "repurcode"], kind="mergesort").reset_index(drop=True)
    stats["clean_rows"] = len(df)
    return df, stats


def build_holder_change(raw: Any) -> Tuple[Any, Dict[str, Any]]:
    import pandas as pd
    stats = _base_drop_stats()
    stats["raw_rows"] = len(raw)
    df = raw.copy()
    df["code6"] = df["SECURITY_CODE"].map(_norm_code6) if "SECURITY_CODE" in df else None
    bad_code = df["code6"].isna()
    for _, row in df[bad_code].head(5).iterrows():
        _record_dirty(stats, row, "bad_code")
    stats["dropped_bad_code"] = int(bad_code.sum())
    df = df[~bad_code].copy()

    non_a = df["code6"].map(_is_b_share)
    stats["dropped_non_a_share"] = int(non_a.sum())
    df = df[~non_a].copy()

    df["notice_date"] = _date_col(df, "NOTICE_DATE")
    df["start_date"] = _date_col(df, "START_DATE")
    df["end_date"] = _date_col(df, "END_DATE")
    direction = _str_col(df, "DIRECTION")
    bad_date = df["notice_date"].isna() | df["end_date"].isna() | (~direction.isin(["增持", "减持"]))
    for _, row in df[bad_date].head(5).iterrows():
        _record_dirty(stats, row, "bad_date_or_direction")
    stats["dropped_bad_primary_date"] = int(bad_date.sum())
    df = df[~bad_date].copy()
    direction = direction[df.index]

    lo, hi = pd.Timestamp(WINDOW_START), pd.Timestamp(WINDOW_END)
    out_window = (df["notice_date"] < lo) | (df["notice_date"] > hi)
    stats["dropped_out_of_window"] = int(out_window.sum())
    df = df[~out_window].copy()

    df["name"] = _str_col(df, "SECURITY_NAME_ABBR")
    df["event_date"] = df["end_date"]
    df["holder_name"] = _str_col(df, "HOLDER_NAME")
    df["holder_type"] = df["holder_name"].map(_infer_holder_type)
    df["direction"] = direction.loc[df.index]
    raw_change = _num_col(df, "CHANGE_NUM")
    signed_symbol = _num_col(df, "CHANGE_NUM_SYMBOL")
    sign = df["direction"].map({"增持": 1.0, "减持": -1.0})
    derived_signed = raw_change.abs() * sign
    signed = signed_symbol.where(signed_symbol.notna(), derived_signed)
    # consistency guard: sign of signed change must agree with DIRECTION (unless zero)
    agree = (signed == 0) | ((signed > 0) & (df["direction"] == "增持")) | ((signed < 0) & (df["direction"] == "减持"))
    stats["warnings"]["direction_sign_mismatch_raw"] = int((~agree).sum())
    signed = signed.where(agree, derived_signed)
    df["change_num_10k"] = raw_change
    df["change_num_signed_10k"] = signed
    df["change_num_signed_shares"] = signed * 10000.0
    df["change_pct_total"] = _num_col(df, "AFTER_CHANGE_RATE")
    df["change_pct_float"] = _num_col(df, "CHANGE_FREE_RATIO")
    df["avg_price"] = _num_col(df, "TRADE_AVERAGE_PRICE")
    df["real_price"] = _num_col(df, "REAL_PRICE")
    df["close_price"] = _num_col(df, "CLOSE_PRICE")
    df["after_holder_num_10k"] = _num_col(df, "AFTER_HOLDER_NUM")
    df["hold_ratio_after"] = _num_col(df, "HOLD_RATIO")
    df["free_shares_10k"] = _num_col(df, "FREE_SHARES")
    df["free_shares_ratio"] = _num_col(df, "FREE_SHARES_RATIO")
    df["trade_date"] = _date_col(df, "TRADE_DATE")
    df["change_market"] = _str_col(df, "MARKET")
    df["eitime"] = _str_col(df, "EITIME")
    df["source"] = SOURCE_EM + ":RPT_SHARE_HOLDER_INCREASE"
    df["raw_json"] = _str_col(df, "raw_json")
    df = _attach_symbol(df, None)

    zero_or_null = df["change_num_signed_10k"].isna() | (df["change_num_signed_10k"] == 0)
    stats["warnings"]["zero_or_null_change_num"] = int(zero_or_null.sum())
    bad_zero = zero_or_null
    for _, row in df[bad_zero].head(5).iterrows():
        _record_dirty(stats, row, "zero_or_null_change_num")
    stats["dropped_bad_primary_date"] += int(bad_zero.sum())
    df = df[~bad_zero].copy()

    key = ["code6", "notice_date", "holder_name", "start_date", "end_date", "direction",
           "change_num_signed_10k", "change_pct_total", "change_pct_float", "change_market"]
    df = _dedupe(df, key, stats)
    df = df.sort_values(["notice_date", "code6", "holder_name"], kind="mergesort").reset_index(drop=True)
    stats["clean_rows"] = len(df)
    return df, stats


def build_lockup_release(raw: Any) -> Tuple[Any, Dict[str, Any]]:
    import pandas as pd
    stats = _base_drop_stats()
    stats["raw_rows"] = len(raw)
    df = raw.copy()
    df["code6"] = df["SECURITY_CODE"].map(_norm_code6) if "SECURITY_CODE" in df else None
    bad_code = df["code6"].isna()
    for _, row in df[bad_code].head(5).iterrows():
        _record_dirty(stats, row, "bad_code")
    stats["dropped_bad_code"] = int(bad_code.sum())
    df = df[~bad_code].copy()

    non_a = df["code6"].map(_is_b_share)
    stats["dropped_non_a_share"] = int(non_a.sum())
    df = df[~non_a].copy()

    df["event_date"] = _date_col(df, "FREE_DATE")
    # RPT_LIFT_STAGE has no announcement date field; never substitute FREE_DATE/EUTIME.
    df["notice_date"] = pd.NaT
    bad_date = df["event_date"].isna()
    for _, row in df[bad_date].head(5).iterrows():
        _record_dirty(stats, row, "bad_event_date")
    stats["dropped_bad_primary_date"] = int(bad_date.sum())
    df = df[~bad_date].copy()

    lo, hi = pd.Timestamp(WINDOW_START), pd.Timestamp(WINDOW_END)
    out_window = (df["event_date"] < lo) | (df["event_date"] > hi)
    stats["dropped_out_of_window"] = int(out_window.sum())
    df = df[~out_window].copy()

    df["name"] = _str_col(df, "SECURITY_NAME_ABBR")
    df["free_shares_type"] = _str_col(df, "FREE_SHARES_TYPE")
    df["current_free_shares_10k"] = _num_col(df, "CURRENT_FREE_SHARES")
    df["able_free_shares_10k"] = _num_col(df, "ABLE_FREE_SHARES")
    df["lift_market_cap_10k"] = _num_col(df, "LIFT_MARKET_CAP")
    df["alift_market_cap_10k"] = _num_col(df, "ALIFT_MARKET_CAP")
    df["free_ratio"] = _num_col(df, "FREE_RATIO")
    df["total_ratio"] = _num_col(df, "TOTAL_RATIO")
    df["total_shares_ratio"] = _num_col(df, "TOTALSHARES_RATIO")
    df["free_shares_10k"] = _num_col(df, "FREE_SHARES")
    df["non_free_shares_10k"] = _num_col(df, "NON_FREE_SHARES")
    df["batch_holder_num"] = _num_col(df, "BATCH_HOLDER_NUM")
    df["new_price"] = _num_col(df, "NEW")
    df["b20_adjchrate"] = _num_col(df, "B20_ADJCHRATE")
    df["a20_adjchrate"] = _num_col(df, "A20_ADJCHRATE")
    df["market_type"] = _str_col(df, "MARKET_TYPE")
    df["trade_market_code"] = _str_col(df, "TRADE_MARKET_CODE")
    df["security_type_code"] = _str_col(df, "SECURITY_TYPE_CODE")
    df["listing_state"] = _str_col(df, "LISTING_STATE")
    df["is_new"] = _str_col(df, "IS_NEW")
    df["eitime"] = _str_col(df, "EUTIME")
    df["source"] = SOURCE_EM + ":RPT_LIFT_STAGE"
    df["raw_json"] = _str_col(df, "raw_json")
    df = _attach_symbol(df, "SECUCODE")

    neg = df["current_free_shares_10k"].notna() & (df["current_free_shares_10k"] < 0)
    stats["warnings"]["negative_current_free_shares"] = int(neg.sum())
    zero = df["current_free_shares_10k"].notna() & (df["current_free_shares_10k"] == 0)
    stats["warnings"]["zero_current_free_shares"] = int(zero.sum())

    key = ["code6", "event_date", "free_shares_type", "current_free_shares_10k",
           "able_free_shares_10k", "batch_holder_num"]
    df = _dedupe(df, key, stats)
    df = df.sort_values(["event_date", "code6", "free_shares_type"], kind="mergesort").reset_index(drop=True)
    stats["clean_rows"] = len(df)
    return df, stats


BUILDERS = {
    "earnings_forecast": build_earnings_forecast,
    "buyback": build_buyback,
    "holder_change": build_holder_change,
    "lockup_release": build_lockup_release,
}


def _write_parquet(df: Any, path: Path, schema: "OrderedDict[str, str]") -> None:
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    arrays = []
    names = []
    n = len(df)
    for col, typ in schema.items():
        if col in df.columns:
            s = df[col]
        else:
            s = pd.Series([None] * n, index=df.index, dtype=object)
        if typ == "date":
            dt = pd.to_datetime(s, errors="coerce")
            vals = [None if pd.isna(v) else v for v in dt.dt.date]
            arr = pa.array(vals, type=pa.date32())
        elif typ == "float":
            vals = pd.to_numeric(s, errors="coerce").astype("float64")
            arr = pa.array(vals, type=pa.float64())
        elif typ == "int":
            vals = pd.to_numeric(s, errors="coerce").round().astype("Int64")
            arr = pa.array(vals, type=pa.int64())
        else:
            vals = [None if (v is None or (isinstance(v, float) and math.isnan(v))) else str(v) for v in s]
            arr = pa.array(vals, type=pa.string())
        names.append(col)
        arrays.append(arr)
    table = pa.Table.from_arrays(arrays, names=names)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(table, tmp, compression="zstd", compression_level=3)
    os.replace(tmp, path)


def _unified_from_wide(key: str, df: Any) -> Any:
    import pandas as pd
    if key == "earnings_forecast":
        return pd.DataFrame({
            "event_type": "earnings_forecast",
            "code6": df["code6"], "symbol": df["symbol"],
            "notice_date": df["notice_date"], "event_date": df["notice_date"],
            "report_date": df["report_date"],
            "subtype": df["forecast_type"],
            "val1": df["predict_amt_lower"], "val1_name": "predict_amt_lower",
            "val2": df["predict_amt_upper"], "val2_name": "predict_amt_upper",
            "source": df["source"],
        })
    if key == "buyback":
        return pd.DataFrame({
            "event_type": "buyback",
            "code6": df["code6"], "symbol": df["symbol"],
            "notice_date": df["notice_date"], "event_date": df["notice_date"],
            "report_date": pd.Series([pd.NaT] * len(df), index=df.index),
            "subtype": df["progress"],
            "val1": df["plan_amount_lower"], "val1_name": "plan_amount_lower_cny",
            "val2": df["plan_amount_upper"], "val2_name": "plan_amount_upper_cny",
            "source": df["source"],
        })
    if key == "holder_change":
        return pd.DataFrame({
            "event_type": "holder_change",
            "code6": df["code6"], "symbol": df["symbol"],
            "notice_date": df["notice_date"], "event_date": df["end_date"],
            "report_date": pd.Series([pd.NaT] * len(df), index=df.index),
            "subtype": df["direction"],
            "val1": df["change_num_signed_10k"], "val1_name": "change_num_signed_10k",
            "val2": df["change_pct_total"], "val2_name": "change_pct_total",
            "source": df["source"],
        })
    if key == "lockup_release":
        return pd.DataFrame({
            "event_type": "lockup_release",
            "code6": df["code6"], "symbol": df["symbol"],
            "notice_date": pd.Series([pd.NaT] * len(df), index=df.index), "event_date": df["event_date"],
            "report_date": pd.Series([pd.NaT] * len(df), index=df.index),
            "subtype": df["free_shares_type"],
            # able_free_shares_10k = 解禁数量 (planned unlock, 万股; source ABLE_FREE_SHARES)
            # current_free_shares_10k = 实际解禁数量, kept in the wide table as well.
            "val1": df["able_free_shares_10k"], "val1_name": "able_free_shares_10k",
            "val2": df["lift_market_cap_10k"], "val2_name": "lift_market_cap_10k",
            "source": df["source"],
        })
    raise KeyError(key)


def build_all(home: Path, table_keys: Iterable[str]) -> Dict[str, Any]:
    import pandas as pd
    raw_root = home / "raw" / "cn_events"
    parquet_dir = home / "parquet"
    build_root = raw_root / "_build"
    parquet_dir.mkdir(parents=True, exist_ok=True)
    build_root.mkdir(parents=True, exist_ok=True)
    report: Dict[str, Any] = {"built_at": _now(), "tables": {}, "skipped": {}}
    unified_parts = []
    for key in table_keys:
        tdir = raw_root / key
        meta = _read_json(tdir / "meta.json") or {}
        raw_path = tdir / "raw.jsonl.gz"
        if meta.get("status") != "complete" or not raw_path.exists():
            report["skipped"][key] = {
                "status": meta.get("status", "missing"), "error": meta.get("error"),
                "raw_rows": meta.get("rows"),
            }
            print(f"[{key}] SKIP build: fetch status={meta.get('status', 'missing')} error={meta.get('error')}", flush=True)
            continue
        raw = _load_raw_df(raw_path)
        if "raw_json" in raw.columns:
            # rebuild canonical raw_json from source rows (do not trust an upstream column if present)
            raw = raw.drop(columns=["raw_json"])
        raw["raw_json"] = [
            json.dumps({k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in rec.items()},
                       ensure_ascii=False, separators=(",", ":"), default=str)
            for rec in raw.to_dict(orient="records")
        ]
        wide, stats = BUILDERS[key](raw)
        stats["double_check_raw_rows_match_meta"] = bool(stats["raw_rows"] == meta.get("rows"))
        out_path = parquet_dir / f"cn_evt_{key}.parquet"
        _write_parquet(wide, out_path, WIDE_SCHEMAS[key])
        stats["file"] = str(out_path)
        stats["bytes"] = out_path.stat().st_size
        stats["columns"] = list(WIDE_SCHEMAS[key].keys())
        report["tables"][key] = stats
        _write_json(build_root / f"stats_{key}.json", stats)
        unified_parts.append(_unified_from_wide(key, wide))
        print(f"[{key}] built clean={stats['clean_rows']} raw={stats['raw_rows']} dup={stats['dropped_duplicates']} "
              f"bad_code={stats['dropped_bad_code']} bad_date={stats['dropped_bad_primary_date']} -> {out_path.name}", flush=True)

    if unified_parts:
        # Rebuild only if all requested tables were built; otherwise keep previous unified table untouched
        # when some tables are missing, so a partial fetch never masquerades as a full panel.
        missing = [k for k in table_keys if k not in report["tables"]]
        if missing:
            report["unified"] = {"written": False, "reason": f"missing tables: {missing}"}
            print(f"[unified] not rewritten: missing tables {missing}", flush=True)
        else:
            unified = pd.concat(unified_parts, ignore_index=True)
            upath = parquet_dir / "cn_events.parquet"
            _write_parquet(unified, upath, UNIFIED_SCHEMA)
            report["unified"] = {"written": True, "rows": int(len(unified)), "file": str(upath),
                                 "bytes": upath.stat().st_size}
            print(f"[unified] rows={len(unified)} -> {upath.name}", flush=True)
    _write_json(build_root / "build_report.json", report)
    return report


# ---------------------------------------------------------------------------
# Validation stage (DuckDB)
# ---------------------------------------------------------------------------
def validate_all(home: Path) -> Dict[str, Any]:
    import duckdb
    raw_root = home / "raw" / "cn_events"
    parquet_dir = home / "parquet"
    build_root = raw_root / "_build"
    ref_path = Path(os.environ.get("ALPHALAB_SCHOLAR_REFERENCE", str(home.parent / "data" / "reference" / "security.parquet")))
    con = duckdb.connect()

    def scalar(sql: str, params: Optional[list] = None) -> Any:
        row = con.execute(sql, params or []).fetchone()
        return row[0] if row else None

    def rows(sql: str, params: Optional[list] = None) -> List[tuple]:
        return con.execute(sql, params or []).fetchall()

    # --- reference universe (exclude INDEX rows, which reuse numeric code shapes such
    # as 000300/000852/399300; compare canonical exchange-qualified symbols too) ---
    ref_cols = [r[0] for r in rows(f"DESCRIBE SELECT * FROM read_parquet('{ref_path.as_posix()}')")]
    ref_rows = rows(f"""
        SELECT symbol, board, name, in_stock_basic, delist_date_est
        FROM read_parquet('{ref_path.as_posix()}')
    """)
    ref_total = len(ref_rows)
    ref_boards: Dict[str, int] = {}
    ref_a_code6: set = set()
    ref_a_symbols: set = set()
    ref_in_stock_code6: set = set()
    ref_in_stock_rows = 0
    ref_a_rows = 0
    ref_a_delisted_rows = 0
    ref_bad_symbols: List[str] = []
    for symbol, board, _name, in_stock, _delist in ref_rows:
        ref_boards[str(board)] = ref_boards.get(str(board), 0) + 1
        if in_stock is True:
            ref_in_stock_rows += 1
        s = str(symbol or "")
        m = re.fullmatch(r"(SH|SZ|BJ)(\d{6})", s)
        if board == "INDEX":
            continue
        ref_a_rows += 1
        if in_stock is not True:
            ref_a_delisted_rows += 1
        if not m:
            ref_bad_symbols.append(s)
            continue
        c6, ex = m.group(2), m.group(1)
        ref_a_code6.add(c6)
        ref_a_symbols.add(f"{c6}.{ex}")
        if in_stock is True:
            ref_in_stock_code6.add(c6)
    ref_unique = ref_a_code6
    validation: Dict[str, Any] = {
        "validated_at": _now(),
        "reference": {
            "path": str(ref_path), "columns": ref_cols, "rows": ref_total,
            "unique_code6": len(ref_a_code6), "a_share_rows_excl_index": ref_a_rows,
            "index_rows": ref_boards.get("INDEX", 0),
            "non_index_unique_symbols": len(ref_a_symbols),
            "a_share_not_in_stock_basic_rows": ref_a_delisted_rows,
            "in_stock_basic_true_rows": ref_in_stock_rows,
            "in_stock_basic_true_unique_code6": len(ref_in_stock_code6),
            "bad_a_share_symbols": ref_bad_symbols[:10],
            "boards": ref_boards,
        },
        "tables": {}, "unified": {}, "queries": [],
        "notes": [
            "lockup_release: RPT_LIFT_STAGE has no announcement-date field; notice_date is intentionally NULL "
            "(notice_date_nonnull_pct=0) and is never replaced by event_date/FREE_DATE; eitime is only a "
            "database update timestamp and is kept separately. Unified val1=able_free_shares_10k (planned "
            "unlock, 万股), val2=lift_market_cap_10k (万元); wide table also has current_free_shares_10k.",
            "buyback: notice_date=DIM_DATE (plan/first announcement date; 5051/5052 parseable REMARK dates "
            "equal DIM_DATE, the sole mismatch is a remark text inconsistency); update_date=UPDATEDATE is the "
            "latest progress announcement date to use for done_amount/done_shares PIT alignment. Unknown "
            "upstream progress_code 007 (20 rows) keeps progress=NULL.",
            "holder_change: notice_date is the announcement date; event_date=END_DATE. 257 rows disclose "
            "historical changes with END_DATE before 2019 (down to 2009-03-28), retained as sourced.",
        ],
    }

    for key in TABLES:
        wide_path = parquet_dir / f"cn_evt_{key}.parquet"
        if not wide_path.exists():
            validation["tables"][key] = {"exists": False}
            continue
        p = wide_path.as_posix()
        schema = rows(f"DESCRIBE SELECT * FROM read_parquet('{p}')")
        cols = [r[0] for r in schema]
        n_rows = int(scalar(f"SELECT count(*) FROM read_parquet('{p}')"))
        n_codes = int(scalar(f"SELECT count(DISTINCT code6) FROM read_parquet('{p}')"))
        nd_ok = int(scalar(f"SELECT count(*) FROM read_parquet('{p}') WHERE notice_date IS NOT NULL"))
        # optional columns by table
        extra: Dict[str, Any] = {}
        if key == "earnings_forecast":
            extra["range_report_date"] = list(rows(f"SELECT min(report_date), max(report_date) FROM read_parquet('{p}')")[0])
            extra["forecast_types"] = {str(r[0]): int(r[1]) for r in rows(
                f"SELECT forecast_type, count(*) FROM read_parquet('{p}') GROUP BY 1 ORDER BY 2 DESC")}
            extra["distinct_report_dates"] = int(scalar(f"SELECT count(DISTINCT report_date) FROM read_parquet('{p}')"))
            extra["is_latest"] = {str(r[0]): int(r[1]) for r in rows(
                f"SELECT is_latest, count(*) FROM read_parquet('{p}') GROUP BY 1 ORDER BY 2 DESC")}
        elif key == "buyback":
            extra["progress"] = {str(r[0]): int(r[1]) for r in rows(
                f"SELECT progress, count(*) FROM read_parquet('{p}') GROUP BY 1 ORDER BY 2 DESC")}
            extra["range_update_date"] = [str(x) if x else None for x in rows(
                f"SELECT min(update_date), max(update_date) FROM read_parquet('{p}')")[0]]
            extra["done_amount_notnull"] = int(scalar(f"SELECT count(*) FROM read_parquet('{p}') WHERE done_amount IS NOT NULL"))
        elif key == "holder_change":
            extra["directions"] = {str(r[0]): int(r[1]) for r in rows(
                f"SELECT direction, count(*) FROM read_parquet('{p}') GROUP BY 1 ORDER BY 2 DESC")}
            extra["holder_types"] = {str(r[0]): int(r[1]) for r in rows(
                f"SELECT holder_type, count(*) FROM read_parquet('{p}') GROUP BY 1 ORDER BY 2 DESC")}
            extra["range_start_date"] = [str(x) if x else None for x in rows(
                f"SELECT min(start_date), max(start_date) FROM read_parquet('{p}')")[0]]
        elif key == "lockup_release":
            extra["types_top"] = {str(r[0]): int(r[1]) for r in rows(
                f"SELECT free_shares_type, count(*) FROM read_parquet('{p}') GROUP BY 1 ORDER BY 2 DESC LIMIT 8")}
            extra["eutime_range"] = [str(x) if x else None for x in rows(
                f"SELECT min(eitime), max(eitime) FROM read_parquet('{p}')")[0]]

        # coverage vs security.parquet (non-INDEX reference universe, canonical symbols)
        pairs = rows(f"SELECT DISTINCT code6, symbol FROM read_parquet('{p}')")
        codes = {r[0] for r in pairs}
        symbols = {r[1] for r in pairs}
        matched = codes & ref_a_code6
        matched_symbols = symbols & ref_a_symbols
        unmatched = sorted(code for code, sym in pairs if code not in ref_a_code6)
        unmatched_symbols = sorted(sym for code, sym in pairs if sym not in ref_a_symbols)
        extra["code6_all_six_digits"] = all(re.fullmatch(r"\d{6}", c or "") for c in codes)
        extra["symbol_canonical_all"] = all(_symbol_for(c) == sym for c, sym in pairs)
        extra["symbol_matched_ref"] = len(matched_symbols)
        extra["symbol_unmatched_examples"] = unmatched_symbols[:10]
        extra["unmatched_examples"] = unmatched[:10]
        extra["matched_in_stock_true_codes"] = len(codes & ref_in_stock_code6)
        validation["tables"][key] = {
            "exists": True, "path": str(wide_path), "bytes": wide_path.stat().st_size,
            "rows": n_rows, "distinct_code6": n_codes,
            "notice_date_min": str(scalar(f"SELECT min(notice_date) FROM read_parquet('{p}')") or "") or None,
            "notice_date_max": str(scalar(f"SELECT max(notice_date) FROM read_parquet('{p}')") or "") or None,
            "event_date_min": str(scalar(f"SELECT min(event_date) FROM read_parquet('{p}')") or "") or None,
            "event_date_max": str(scalar(f"SELECT max(event_date) FROM read_parquet('{p}')") or "") or None,
            "notice_date_nonnull_rows": nd_ok,
            "notice_date_nonnull_pct": round(100.0 * nd_ok / n_rows, 4) if n_rows else None,
            "ref_matched_codes": len(matched), "ref_unmatched_codes": len(unmatched),
            "ref_matched_symbols": len(matched_symbols),
            "coverage_of_event_codes_pct": round(100.0 * len(matched) / len(codes), 4) if codes else None,
            "coverage_of_ref_a_universe_pct": round(100.0 * len(matched) / len(ref_a_code6), 4) if ref_a_code6 else None,
            "coverage_of_ref_in_stock_pct": round(100.0 * len(codes & ref_in_stock_code6) / len(ref_in_stock_code6), 4) if ref_in_stock_code6 else None,
            "schema": {r[0]: r[1] for r in schema},
            **extra,
        }
        if unmatched:
            validation["notes"].append(f"{key}: {len(unmatched)} code6 not in security.parquet, examples={unmatched[:8]}")

    # --- unified index ---
    upath = parquet_dir / "cn_events.parquet"
    if upath.exists():
        p = upath.as_posix()
        validation["unified"] = {
            "path": str(upath), "bytes": upath.stat().st_size,
            "rows": int(scalar(f"SELECT count(*) FROM read_parquet('{p}')")),
            "by_type": {str(r[0]): {"rows": int(r[1]), "codes": int(r[2]),
                                    "notice_nonnull_pct": round(100.0 * r[3] / r[1], 4) if r[1] else None}
                        for r in rows(f"""
                            SELECT event_type, count(*), count(DISTINCT code6),
                                   count(notice_date)
                            FROM read_parquet('{p}') GROUP BY 1 ORDER BY 1
                        """)},
            "schema": {r[0]: r[1] for r in rows(f"DESCRIBE SELECT * FROM read_parquet('{p}')")},
        }

        # Timed DuckDB queries (after a warm-up)
        con.execute(f"SELECT count(*) FROM read_parquet('{p}')").fetchone()
        holder_path = parquet_dir / "cn_evt_holder_change.parquet"
        lockup_path = parquet_dir / "cn_evt_lockup_release.parquet"
        tests = [
            ("q1_unified_events_by_type_2025_2026", f"""
                SELECT event_type, year(notice_date) AS y, count(*) AS n
                FROM read_parquet('{p}')
                WHERE notice_date >= DATE '2025-01-01'
                GROUP BY 1, 2 ORDER BY 1, 2
            """),
            ("q2_pit_forecast_600519", f"""
                SELECT code6, notice_date, report_date, subtype,
                       val1 AS predict_amt_lower, val2 AS predict_amt_upper
                FROM read_parquet('{p}')
                WHERE event_type = 'earnings_forecast' AND code6 = '600519'
                  AND notice_date BETWEEN DATE '2024-01-01' AND DATE '2026-12-23'
                ORDER BY notice_date DESC
            """),
        ]
        if holder_path.exists():
            tests.append(("q3_wide_holder_agg_2026", f"""
                SELECT direction, count(*) AS events, count(DISTINCT code6) AS stocks,
                       round(sum(change_num_signed_shares) / 1e8, 4) AS signed_change_100m_shares
                FROM read_parquet('{holder_path.as_posix()}')
                WHERE notice_date >= DATE '2026-01-01'
                GROUP BY 1 ORDER BY 1
            """))
        if lockup_path.exists():
            tests.append(("q4_pit_lockup_2026_by_date", f"""
                SELECT event_date, count(*) AS events, count(DISTINCT code6) AS stocks,
                       round(sum(current_free_shares_10k) / 1e4, 4) AS free_shares_100m
                FROM read_parquet('{lockup_path.as_posix()}')
                WHERE event_date BETWEEN DATE '2026-01-01' AND DATE '2026-12-23'
                GROUP BY 1 ORDER BY 1 DESC LIMIT 15
            """))
        for name, sql in tests:
            t0 = time.perf_counter()
            res = rows(sql)
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            validation["queries"].append({
                "name": name, "ms": ms, "row_count": len(res),
                "sample": [[str(v) if v is not None else None for v in r] for r in res[:6]],
            })
            print(f"[validate] {name}: {ms} ms rows={len(res)}", flush=True)

    _write_json(build_root / "validation.json", validation)
    return validation


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Fetch/build/validate A-share low-frequency event panel (cn_events)")
    ap.add_argument("--home", default=str(DEFAULT_HOME), help="AlphaLab scholar home (default: $ALPHALAB_SCHOLAR_HOME or ~/AlphaLab/scholar)")
    ap.add_argument("--tables", default=",".join(TABLES.keys()), help="comma-separated event types")
    ap.add_argument("--fetch-only", action="store_true")
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--validate-only", action="store_true")
    ap.add_argument("--force", action="store_true", help="ignore cached pages and metadata")
    return ap.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = _parse_args(argv)
    table_keys = [t.strip() for t in args.tables.split(",") if t.strip()]
    bad = [t for t in table_keys if t not in TABLES]
    if bad:
        print(f"unknown tables: {bad}; choices={list(TABLES)}", file=sys.stderr)
        return 2
    home = Path(args.home)
    stages = []
    if args.fetch_only:
        stages = ["fetch"]
    elif args.build_only:
        stages = ["build"]
    elif args.validate_only:
        stages = ["validate"]
    else:
        stages = ["fetch", "build", "validate"]

    if "fetch" in stages:
        res = fetch_all(home, table_keys, force=args.force)
        for k, m in res.items():
            print(f"[fetch summary] {k}: status={m.get('status')} rows={m.get('rows')} pages={m.get('pages')} err={m.get('error')}", flush=True)
    if "build" in stages:
        build_all(home, table_keys)
    if "validate" in stages:
        v = validate_all(home)
        print("[validate summary] " + json.dumps({
            "tables": {k: {kk: vv for kk, vv in t.items() if kk in (
                "exists", "rows", "distinct_code6", "notice_date_min", "notice_date_max",
                "event_date_min", "event_date_max", "notice_date_nonnull_pct", "bytes",
                "ref_matched_codes", "ref_unmatched_codes", "coverage_of_event_codes_pct",
                "coverage_of_ref_a_universe_pct", "coverage_of_ref_in_stock_pct", "ref_matched_symbols")}
                for k, t in v["tables"].items()},
            "unified": {kk: vv for kk, vv in v.get("unified", {}).items() if kk != "schema"},
            "queries": v.get("queries", []),
            "notes": v.get("notes", []),
        }, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

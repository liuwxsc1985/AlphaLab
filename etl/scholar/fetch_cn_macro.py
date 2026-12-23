#!/usr/bin/env python
"""Fetch China mainland core macro panel (cn_macro.parquet).

Outputs (only these paths are written):
  <SCHOLAR_HOME>/raw\\cn_macro\\              (raw payloads, manifest, validation)
  <SCHOLAR_HOME>/parquet\\cn_macro.parquet   (unified long table, zstd)

Unified schema:
  series_id, category, name, freq, date, value, unit, source, fetched_at

Sources (stdlib HTTP only; akshare is NOT required):
  * Eastmoney datacenter  (direct, proxy bypassed)  monetary / activity / inflation / CGB yields / LPR / Shibor / 70-city HPI
  * MOFCOM data center    (direct, proxy bypassed)  social financing increments
  * Caixin / S&P PMI      (direct, proxy bypassed)  Caixin manufacturing / services / composite PMI
  * NIFD / CNBS           (direct, proxy bypassed)  China macro leverage ratio (quarterly xlsx)
  * World Bank API        (route auto-probed: direct vs 127.0.0.1:7890)
  * BIS SDMX API v2       (route auto-probed: direct vs 127.0.0.1:7890)  credit-to-GDP ratio/gap, residential property prices

NBS data.stats.gov.cn returns HTTP 403 (WAF UrlACL) from this host and is skipped;
the same NBS indicators are covered via Eastmoney datacenter mirrors.

Usage:
  .venv\\Scripts\\python.exe tools\\scholar\\fetch_cn_macro.py [--skip-validate]
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import random
import re
import socket
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path

import polars as pl

OUT_ROOT = Path(os.environ.get("ALPHALAB_SCHOLAR_HOME", str(Path.home() / "AlphaLab" / "scholar")))
RAW_DIR = OUT_ROOT / "raw" / "cn_macro"
PARQUET_PATH = OUT_ROOT / "parquet" / "cn_macro.parquet"
FRED_PARQUET = OUT_ROOT / "parquet" / "fred_macro.parquet"
PROXY = "http://127.0.0.1:7890"
UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)
EM_WEB = "https://datacenter-web.eastmoney.com/api/data/v1/get"
EM_DATA = "https://datacenter.eastmoney.com/api/data/get"
EM_HEADERS = {"Referer": "https://data.eastmoney.com/", "Accept": "*/*"}
FETCHED_AT = datetime.now().isoformat(timespec="seconds")

SCHEMA = {
    "series_id": pl.Utf8,
    "category": pl.Utf8,
    "name": pl.Utf8,
    "freq": pl.Utf8,
    "date": pl.Date,
    "value": pl.Float64,
    "unit": pl.Utf8,
    "source": pl.Utf8,
    "fetched_at": pl.Utf8,
}


# --------------------------------------------------------------------------- #
# Errors / throttling / HTTP
# --------------------------------------------------------------------------- #
class FetchError(RuntimeError):
    pass


class BlockedError(FetchError):
    """HTTP 403 / 401 / 407 / CAPTCHA: stop the source immediately, never retry hard."""


class Throttle:
    """Per-host polite spacing (default 0.3-0.8 s/request)."""

    def __init__(self, min_interval: float = 0.45):
        self.min_interval = min_interval
        self.last: dict[str, float] = defaultdict(float)
        self.requests = 0

    def wait(self, url: str) -> None:
        host = urllib.parse.urlsplit(url).netloc
        now = time.monotonic()
        delta = self.min_interval - (now - self.last[host])
        if delta > 0:
            time.sleep(delta + random.uniform(0.0, 0.12))
        self.last[host] = time.monotonic()
        self.requests += 1


THROTTLE = Throttle(0.45)


def build_opener(route: str):
    if route == "proxy":
        handler = urllib.request.ProxyHandler({"http": PROXY, "https": PROXY})
    else:
        handler = urllib.request.ProxyHandler({})  # bypass env HTTP(S)_PROXY
    return urllib.request.build_opener(handler)


def is_captcha_or_wall(body: bytes) -> bool:
    head = body[:4000].lower()
    markers = (b"captcha", b"verify", b"\xe9\xaa\x8c\xe8\xaf\x81\xe7\xa0\x81", b"waf", b"access denied", b"forbidden")
    return body[:200].lstrip().startswith(b"<!doctype html") and any(m in head for m in markers)


def http_request(
    url: str,
    route: str = "direct",
    headers: dict | None = None,
    data: bytes | None = None,
    timeout: float = 40.0,
    retries: int = 3,
) -> bytes:
    """GET/POST with polite throttle, 429/5xx backoff, immediate stop on 403/CAPTCHA."""
    hdr = {"User-Agent": UA, "Accept": "*/*", "Connection": "close"}
    if headers:
        hdr.update(headers)
    last_err = None
    for attempt in range(retries + 1):
        THROTTLE.wait(url)
        req = urllib.request.Request(url, headers=hdr, data=data)
        try:
            with build_opener(route).open(req, timeout=timeout) as resp:
                body = resp.read()
                status = resp.status
            if status == 200 and body:
                if is_captcha_or_wall(body):
                    raise BlockedError(f"CAPTCHA/WAF page returned (200) for {url[:120]}")
                return body
            raise FetchError(f"bad status={status} bytes={len(body)}")
        except BlockedError:
            raise
        except urllib.error.HTTPError as exc:
            code = exc.code
            try:
                exc.read()
            except Exception:
                pass
            if code in (401, 403, 407):
                raise BlockedError(f"HTTP {code} (access denied / WAF) for {url[:120]}") from None
            if code in (429, 500, 502, 503, 504) and attempt < retries:
                wait = min(20.0, 2.0 * (2 ** attempt) + random.uniform(0.0, 0.6))
                time.sleep(wait)
                last_err = f"HTTP {code}"
                continue
            raise FetchError(f"HTTP {code} for {url[:120]}") from None
        except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError) as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            if attempt < retries:
                wait = min(20.0, 2.0 * (2 ** attempt) + random.uniform(0.0, 0.6))
                time.sleep(wait)
                continue
            raise FetchError(last_err) from None
    raise FetchError(last_err or "unknown error")


# --------------------------------------------------------------------------- #
# Generic helpers
# --------------------------------------------------------------------------- #
def parse_date(raw: str) -> date | None:
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    m = re.match(r"^(\d{4})-(\d{2})-(\d{2})", s)
    if m:
        return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    m = re.match(r"^(\d{4})-(\d{2})$", s)
    if m:
        return date(int(m.group(1)), int(m.group(2)), 1)
    m = re.match(r"^(\d{4})(\d{2})$", s)
    if m:
        return date(int(m.group(1)), int(m.group(2)), 1)
    return None


def month_first(dt: date) -> date:
    return date(dt.year, dt.month, 1)


def quarter_end(dt: date) -> date:
    q = (dt.month - 1) // 3 + 1
    if q == 1:
        return date(dt.year, 3, 31)
    if q == 2:
        return date(dt.year, 6, 30)
    if q == 3:
        return date(dt.year, 9, 30)
    return date(dt.year, 12, 31)


def parse_quarter(raw: str) -> date | None:
    m = re.match(r"^(\d{4})-?Q([1-4])$", str(raw).strip())
    if not m:
        return None
    y, q = int(m.group(1)), int(m.group(2))
    return {1: date(y, 3, 31), 2: date(y, 6, 30), 3: date(y, 9, 30), 4: date(y, 12, 31)}[q]


def to_float(v) -> float | None:
    if v is None:
        return None
    if isinstance(v, (int, float)):
        f = float(v)
        return None if f != f else f
    s = str(v).strip().replace(",", "")
    if s in ("", "-", "--", "null", "None", "NA", "N/A", "nan", "NaN"):
        return None
    try:
        f = float(s)
    except ValueError:
        return None
    return None if f != f else f


class Panel:
    def __init__(self) -> None:
        self.rows: list[dict] = []
        self.series: dict[str, dict] = {}
        self.dates: dict[str, set] = defaultdict(set)

    def add(
        self,
        series_id: str,
        category: str,
        name: str,
        freq: str,
        dt: date | None,
        value,
        unit: str,
        source: str,
        allow_duplicate: bool = False,
    ) -> None:
        if dt is None:
            return
        v = to_float(value)
        if v is None:
            return
        if not allow_duplicate:
            if dt in self.dates[series_id]:
                return
            self.dates[series_id].add(dt)
        self.series.setdefault(
            series_id,
            {"series_id": series_id, "category": category, "name": name, "freq": freq, "unit": unit, "source": source},
        )
        self.rows.append(
            {
                "series_id": series_id,
                "category": category,
                "name": name,
                "freq": freq,
                "date": dt,
                "value": v,
                "unit": unit,
                "source": source,
                "fetched_at": FETCHED_AT,
            }
        )

    def frame(self) -> pl.DataFrame:
        if not self.rows:
            raise FetchError("no rows collected")
        df = pl.DataFrame(self.rows, schema=SCHEMA)
        return df.sort(["category", "series_id", "date"])


def write_raw(rel: str, payload) -> str:
    path = RAW_DIR / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(payload, bytes):
        path.write_bytes(payload)
    elif isinstance(payload, str):
        path.write_text(payload, encoding="utf-8")
    else:
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return str(path)


def probe_route(probe_url: str, service: str) -> tuple[str, dict]:
    """Probe direct vs local proxy; pick the fastest successful route."""
    attempts = []
    for route in ("direct", "proxy"):
        t0 = time.perf_counter()
        rec = {"route": route, "ok": False, "status": None, "seconds": None, "error": None}
        try:
            body = http_request(probe_url, route=route, timeout=15, retries=0)
            rec["ok"] = len(body) > 0
            rec["status"] = 200
        except urllib.error.HTTPError as exc:  # pragma: no cover - defensive
            rec["status"] = exc.code
            rec["error"] = f"HTTP {exc.code}"
        except Exception as exc:  # noqa: BLE001
            rec["status"] = getattr(exc, "code", None)
            rec["error"] = f"{type(exc).__name__}: {exc}"[:200]
        rec["seconds"] = round(time.perf_counter() - t0, 3)
        attempts.append(rec)
        time.sleep(0.35)
    ok = [a for a in attempts if a["ok"]]
    ok.sort(key=lambda a: a["seconds"])
    chosen = ok[0]["route"] if ok else None
    return (chosen, {"service": service, "url": probe_url, "attempts": attempts, "selected": chosen})


# --------------------------------------------------------------------------- #
# Eastmoney datacenter
# --------------------------------------------------------------------------- #
def em_get_json(url: str, params: dict, referer: str = "https://data.eastmoney.com/") -> dict:
    full = url + "?" + urllib.parse.urlencode(params, safe="(),")
    body = http_request(full, route="direct", headers={"Referer": referer, "Accept": "application/json, text/plain, */*"})
    try:
        js = json.loads(body.decode("utf-8", "replace"))
    except json.JSONDecodeError as exc:
        raise FetchError(f"invalid JSON from {url}: {exc}") from None
    return js


def em_fetch_all(
    report_name: str,
    raw_name: str,
    sort_columns: str = "REPORT_DATE",
    sort_types: str = "-1",
    extra: dict | None = None,
    base_url: str = EM_WEB,
    page_size: int = 500,
    max_pages: int = 60,
) -> list[dict]:
    rows: list[dict] = []
    page = 1
    pages = None
    meta = {"report_name": report_name, "base_url": base_url, "pages_fetched": 0, "page_size": page_size}
    while page <= (pages or max_pages) and page <= max_pages:
        if base_url == EM_DATA:
            params = {
                "type": report_name,
                "sty": "ALL",
                "st": sort_columns,
                "sr": sort_types,
                "p": page,
                "ps": page_size,
                "pageNo": page,
                "pageNum": page,
                "pageSize": page_size,
            }
        else:
            params = {
                "reportName": report_name,
                "columns": "ALL",
                "pageNumber": page,
                "pageSize": page_size,
                "sortColumns": sort_columns,
                "sortTypes": sort_types,
                "source": "WEB",
                "client": "WEB",
                "p": page,
                "pageNo": page,
                "pageNum": page,
            }
        if extra:
            params.update(extra)
        js = em_get_json(base_url, params)
        result = js.get("result") or {}
        data = result.get("data") or []
        if page == 1:
            pages = int(result.get("pages") or 0)
            meta["reported_pages"] = pages
            meta["reported_count"] = result.get("count")
        if not data:
            break
        rows.extend(data)
        meta["pages_fetched"] = page
        page += 1
        if pages is not None and page > pages:
            break
    if not rows:
        raise FetchError(f"eastmoney report {report_name} returned 0 rows")
    meta["rows"] = len(rows)
    write_raw(f"eastmoney/{raw_name}.json", {"meta": meta, "rows": rows})
    return rows


def fetch_eastmoney_macro(panel: Panel, manifest: dict) -> None:
    entries = []
    src = "eastmoney"

    def run(name: str, fn):
        t0 = time.perf_counter()
        try:
            fn()
            entries.append({"source": name, "ok": True, "seconds": round(time.perf_counter() - t0, 2)})
        except BlockedError as exc:
            entries.append({"source": name, "ok": False, "blocked": True, "error": str(exc),
                            "seconds": round(time.perf_counter() - t0, 2)})
        except Exception as exc:  # noqa: BLE001
            entries.append({"source": name, "ok": False, "error": f"{type(exc).__name__}: {exc}"[:300],
                            "seconds": round(time.perf_counter() - t0, 2)})

    def cpi():
        rows = em_fetch_all("RPT_ECONOMY_CPI", "cpi")
        for r in rows:
            d = parse_date(r.get("REPORT_DATE"))
            panel.add("CN_CPI_YOY", "activity_inflation", "CPI当月同比", "monthly", d, r.get("NATIONAL_SAME"), "%", src)
            panel.add("CN_CPI_MOM", "activity_inflation", "CPI当月环比", "monthly", d, r.get("NATIONAL_SEQUENTIAL"), "%", src)

    def ppi():
        rows = em_fetch_all("RPT_ECONOMY_PPI", "ppi")
        for r in rows:
            panel.add("CN_PPI_YOY", "activity_inflation", "PPI当月同比", "monthly",
                      parse_date(r.get("REPORT_DATE")), r.get("BASE_SAME"), "%", src)

    def pmi():
        rows = em_fetch_all("RPT_ECONOMY_PMI", "pmi")
        for r in rows:
            d = parse_date(r.get("REPORT_DATE"))
            panel.add("CN_PMI_MFG", "activity_inflation", "官方制造业PMI", "monthly", d, r.get("MAKE_INDEX"), "指数", src)
            panel.add("CN_PMI_NON_MFG", "activity_inflation", "官方非制造业PMI", "monthly", d, r.get("NMAKE_INDEX"), "指数", src)

    def gdp():
        rows = em_fetch_all("RPT_ECONOMY_GDP", "gdp")
        for r in rows:
            d = parse_date(r.get("REPORT_DATE"))
            dq = quarter_end(d) if d else None
            panel.add("CN_GDP_YOY", "activity_inflation", "GDP累计同比(现价)", "quarterly", dq, r.get("SUM_SAME"), "%", src)
            panel.add("CN_GDP_LEVEL", "activity_inflation", "GDP累计值(现价)", "quarterly", dq, r.get("DOMESTICL_PRODUCT_BASE"), "亿元", src)

    def money():
        rows = em_fetch_all("RPT_ECONOMY_CURRENCY_SUPPLY", "money_supply")
        for r in rows:
            d = month_first(parse_date(r.get("REPORT_DATE")))
            panel.add("CN_M0_BAL", "monetary_liquidity", "M0余额(流通中现金)", "monthly", d, r.get("FREE_CASH"), "亿元", src)
            panel.add("CN_M0_YOY", "monetary_liquidity", "M0同比", "monthly", d, r.get("FREE_CASH_SAME"), "%", src)
            panel.add("CN_M1_BAL", "monetary_liquidity", "M1余额", "monthly", d, r.get("CURRENCY"), "亿元", src)
            panel.add("CN_M1_YOY", "monetary_liquidity", "M1同比", "monthly", d, r.get("CURRENCY_SAME"), "%", src)
            panel.add("CN_M2_BAL", "monetary_liquidity", "M2余额", "monthly", d, r.get("BASIC_CURRENCY"), "亿元", src)
            panel.add("CN_M2_YOY", "monetary_liquidity", "M2同比", "monthly", d, r.get("BASIC_CURRENCY_SAME"), "%", src)

    def rmb_loan():
        rows = em_fetch_all("RPT_ECONOMY_RMB_LOAN", "rmb_loan")
        for r in rows:
            d = month_first(parse_date(r.get("REPORT_DATE")))
            panel.add("CN_NEW_RMB_LOAN", "monetary_liquidity", "新增人民币贷款(当月)", "monthly", d, r.get("RMB_LOAN"), "亿元", src)
            panel.add("CN_NEW_RMB_LOAN_YOY", "monetary_liquidity", "新增人民币贷款(当月)同比", "monthly", d, r.get("RMB_LOAN_SAME"), "%", src)
            panel.add("CN_NEW_RMB_LOAN_ACCUM", "monetary_liquidity", "新增人民币贷款(累计)", "monthly", d, r.get("RMB_LOAN_ACCUMULATE"), "亿元", src)

    def asset_invest():
        rows = em_fetch_all("RPT_ECONOMY_ASSET_INVEST", "asset_invest")
        for r in rows:
            d = month_first(parse_date(r.get("REPORT_DATE")))
            panel.add("CN_FAI_YOY", "activity_inflation", "固定资产投资(当月)同比", "monthly", d, r.get("BASE_SAME"), "%", src)
            panel.add("CN_FAI_ACCUM", "activity_inflation", "固定资产投资(自年初累计)", "monthly", d, r.get("BASE_ACCUMULATE"), "亿元", src)

    def indus():
        rows = em_fetch_all("RPT_ECONOMY_INDUS_GROW", "indus_value_added")
        for r in rows:
            d = month_first(parse_date(r.get("REPORT_DATE")))
            panel.add("CN_INDUS_VA_YOY", "activity_inflation", "规模以上工业增加值(当月)同比", "monthly", d, r.get("BASE_SAME"), "%", src)
            panel.add("CN_INDUS_VA_CUM_YOY", "activity_inflation", "规模以上工业增加值(累计)同比", "monthly", d, r.get("BASE_ACCUMULATE"), "%", src)

    def retail():
        rows = em_fetch_all("RPT_ECONOMY_TOTAL_RETAIL", "retail")
        for r in rows:
            d = month_first(parse_date(r.get("REPORT_DATE")))
            panel.add("CN_RETAIL_YOY", "activity_inflation", "社会消费品零售总额(当月)同比", "monthly", d, r.get("RETAIL_TOTAL_SAME"), "%", src)
            panel.add("CN_RETAIL_CUM_YOY", "activity_inflation", "社会消费品零售总额(累计)同比", "monthly", d, r.get("RETAIL_ACCUMULATE_SAME"), "%", src)

    def customs():
        rows = em_fetch_all("RPT_ECONOMY_CUSTOMS", "customs")
        for r in rows:
            d = month_first(parse_date(r.get("REPORT_DATE")))
            panel.add("CN_EXPORTS_USD_YOY", "activity_inflation", "出口金额(当月,美元)同比", "monthly", d, r.get("EXIT_BASE_SAME"), "%", src)
            panel.add("CN_IMPORTS_USD_YOY", "activity_inflation", "进口金额(当月,美元)同比", "monthly", d, r.get("IMPORT_BASE_SAME"), "%", src)
            panel.add("CN_EXPORTS_USD", "activity_inflation", "出口金额(当月,美元)", "monthly", d, r.get("EXIT_BASE"), "千美元", src)
            panel.add("CN_IMPORTS_USD", "activity_inflation", "进口金额(当月,美元)", "monthly", d, r.get("IMPORT_BASE"), "千美元", src)

    def house_price():
        rows = em_fetch_all("RPT_ECONOMY_HOUSE_PRICE", "house_price_70city",
                            sort_columns="REPORT_DATE,CITY", sort_types="-1,-1", page_size=500, max_pages=40)
        target_city = os.environ.get("CN_HPI_CITY", "上海").strip()
        agg = defaultdict(lambda: defaultdict(list))
        cities_by_month = defaultdict(set)
        city_rows = []
        for r in rows:
            d = parse_date(r.get("REPORT_DATE"))
            city = (r.get("CITY") or "").strip()
            if d is None or not city:
                continue
            d = month_first(d)
            cities_by_month[d].add(city)
            for col in ("FIRST_COMHOUSE_SAME", "FIRST_COMHOUSE_SEQUENTIAL", "SECOND_HOUSE_SAME", "SECOND_HOUSE_SEQUENTIAL"):
                v = to_float(r.get(col))
                if v is not None:
                    agg[d][col].append(v)
            if target_city and city == target_city:
                city_rows.append((d, r))
        specs = [
            ("CN_HPI_70CITY_NEW_YOY", "FIRST_COMHOUSE_SAME", "70城新建商品住宅价格指数(算术平均,同比)", "指数(上年同月=100)"),
            ("CN_HPI_70CITY_NEW_MOM", "FIRST_COMHOUSE_SEQUENTIAL", "70城新建商品住宅价格指数(算术平均,环比)", "指数(上月=100)"),
            ("CN_HPI_70CITY_SECOND_YOY", "SECOND_HOUSE_SAME", "70城二手住宅价格指数(算术平均,同比)", "指数(上年同月=100)"),
            ("CN_HPI_70CITY_SECOND_MOM", "SECOND_HOUSE_SEQUENTIAL", "70城二手住宅价格指数(算术平均,环比)", "指数(上月=100)"),
        ]
        for d, by_col in agg.items():
            for sid, col, name, unit in specs:
                vals = by_col.get(col) or []
                if vals:
                    panel.add(sid, "rates_property", name, "monthly", d, sum(vals) / len(vals), unit, src)
        if target_city:
            city_map = [
                ("CN_HPI_CITY_NEW_YOY", "FIRST_COMHOUSE_SAME", f"{target_city}新建商品住宅价格指数(同比)", "指数(上年同月=100)"),
                ("CN_HPI_CITY_NEW_MOM", "FIRST_COMHOUSE_SEQUENTIAL", f"{target_city}新建商品住宅价格指数(环比)", "指数(上月=100)"),
                ("CN_HPI_CITY_SECOND_YOY", "SECOND_HOUSE_SAME", f"{target_city}二手住宅价格指数(同比)", "指数(上年同月=100)"),
                ("CN_HPI_CITY_SECOND_MOM", "SECOND_HOUSE_SEQUENTIAL", f"{target_city}二手住宅价格指数(环比)", "指数(上月=100)"),
            ]
            for d, r in city_rows:
                for sid, col, name, unit in city_map:
                    panel.add(sid, "rates_property", name, "monthly", d, r.get(col), unit, src)
        months = sorted(cities_by_month)
        manifest.setdefault("house_price_notes", {})
        manifest["house_price_notes"] = {
            "rows": len(rows),
            "months": len(months),
            "latest_month": str(months[-1]) if months else None,
            "cities_latest_month": len(cities_by_month[months[-1]]) if months else 0,
            "target_city": target_city,
            "target_city_rows": len(city_rows),
            "national_avg_method": "simple arithmetic mean across all cities present for each month (70-city sample)",
        }

    def treasury():
        rows = em_fetch_all("RPTA_WEB_TREASURYYIELD", "treasury_yield", sort_columns="SOLAR_DATE",
                            sort_types="-1", base_url=EM_DATA, page_size=500, max_pages=30)
        cols = [
            ("CN_CGB_YIELD_2Y", "EMM00588704", "中债国债收益率:2年", "%"),
            ("CN_CGB_YIELD_5Y", "EMM00166462", "中债国债收益率:5年", "%"),
            ("CN_CGB_YIELD_10Y", "EMM00166466", "中债国债收益率:10年", "%"),
            ("CN_CGB_YIELD_30Y", "EMM00166469", "中债国债收益率:30年", "%"),
            ("CN_CGB_TERM_SPREAD_10Y2Y", "EMM01276014", "中债国债收益率:10年-2年利差", "%"),
        ]
        for r in rows:
            d = parse_date(r.get("SOLAR_DATE"))
            for sid, col, name, unit in cols:
                panel.add(sid, "rates_property", name, "daily", d, r.get(col), unit, src)

    def lpr():
        rows = em_fetch_all("RPTA_WEB_RATE", "lpr", sort_columns="TRADE_DATE", sort_types="1",
                            page_size=500, max_pages=10)
        rows.sort(key=lambda r: r.get("TRADE_DATE") or "")
        for r in rows:
            d = parse_date(r.get("TRADE_DATE"))
            panel.add("CN_LPR_1Y", "monetary_liquidity", "1年期LPR", "daily", d, r.get("LPR1Y"), "%", src)
            panel.add("CN_LPR_5Y", "monetary_liquidity", "5年期以上LPR", "monthly", d, r.get("LPR5Y"), "%", src)

    def shibor():
        for ind, sid, name in (
            ("001", "CN_SHIBOR_ON", "Shibor隔夜(O/N)"),
            ("101", "CN_SHIBOR_1W", "Shibor 1周(1W)"),
            ("203", "CN_SHIBOR_3M", "Shibor 3月(3M)"),
        ):
            rows = em_fetch_all(
                "RPT_IMP_INTRESTRATEN", f"shibor_{ind}", sort_columns="REPORT_DATE", sort_types="-1",
                extra={"filter": f'(MARKET_CODE="001")(CURRENCY_CODE="CNY")(INDICATOR_ID="{ind}")'},
                page_size=500, max_pages=15,
            )
            rows.sort(key=lambda r: r.get("REPORT_DATE") or "", reverse=True)
            for r in rows:
                d = parse_date(r.get("REPORT_DATE"))
                panel.add(sid, "monetary_liquidity", name, "daily", d, r.get("IR_RATE"), "%", src)

    for name, fn in [
        ("RPT_ECONOMY_CPI", cpi),
        ("RPT_ECONOMY_PPI", ppi),
        ("RPT_ECONOMY_PMI", pmi),
        ("RPT_ECONOMY_GDP", gdp),
        ("RPT_ECONOMY_CURRENCY_SUPPLY", money),
        ("RPT_ECONOMY_RMB_LOAN", rmb_loan),
        ("RPT_ECONOMY_ASSET_INVEST", asset_invest),
        ("RPT_ECONOMY_INDUS_GROW", indus),
        ("RPT_ECONOMY_TOTAL_RETAIL", retail),
        ("RPT_ECONOMY_CUSTOMS", customs),
        ("RPT_ECONOMY_HOUSE_PRICE", house_price),
        ("RPTA_WEB_TREASURYYIELD", treasury),
        ("RPTA_WEB_RATE", lpr),
        ("RPT_IMP_INTRESTRATEN", shibor),
    ]:
        run(name, fn)
    manifest["eastmoney"] = entries


# --------------------------------------------------------------------------- #
# MOFCOM social financing
# --------------------------------------------------------------------------- #
def fetch_mofcom(panel: Panel, manifest: dict) -> None:
    t0 = time.perf_counter()
    url = "https://data.mofcom.gov.cn/datamofcom/front/gnmy/shrzgmQuery"
    try:
        body = http_request(
            url,
            route="direct",
            headers={
                "Referer": "https://data.mofcom.gov.cn/gnmy/shrzgm.shtml",
                "Origin": "https://data.mofcom.gov.cn",
                "Content-Type": "application/x-www-form-urlencoded; charset=UTF-8",
                "X-Requested-With": "XMLHttpRequest",
                "Accept": "application/json, text/javascript, */*; q=0.01",
            },
            data=b"",
            timeout=45,
        )
        rows = json.loads(body.decode("utf-8", "replace"))
        if not isinstance(rows, list) or not rows:
            raise FetchError("empty mofcom response")
        write_raw("mofcom/shrzgm.json", rows)
        spec = [
            ("tiosfs", "CN_SOCIAL_FINANCING_INC", "社会融资规模增量(当月)"),
            ("rmblaon", "CN_SOCIAL_FINANCING_RMB_LOAN", "社会融资规模增量:其中人民币贷款"),
            ("forcloan", "CN_SOCIAL_FINANCING_FX_LOAN", "社会融资规模增量:其中外币贷款"),
            ("entrustloan", "CN_SOCIAL_FINANCING_ENTRUST_LOAN", "社会融资规模增量:其中委托贷款"),
            ("trustloan", "CN_SOCIAL_FINANCING_TRUST_LOAN", "社会融资规模增量:其中信托贷款"),
            ("ndbab", "CN_SOCIAL_FINANCING_UNDISCOUNTED_BILLS", "社会融资规模增量:其中未贴现银行承兑汇票"),
            ("bibae", "CN_SOCIAL_FINANCING_CORP_BONDS", "社会融资规模增量:其中企业债券"),
            ("sfinfe", "CN_SOCIAL_FINANCING_EQUITY", "社会融资规模增量:其中非金融企业境内股票融资"),
        ]
        dates = []
        for r in rows:
            d = parse_date(r.get("date"))
            if d:
                dates.append(d)
            for col, sid, name in spec:
                panel.add(sid, "monetary_liquidity", name, "monthly", d, r.get(col), "亿元", "mofcom")
        manifest["mofcom"] = {
            "ok": True,
            "rows": len(rows),
            "min_date": str(min(dates)) if dates else None,
            "max_date": str(max(dates)) if dates else None,
            "seconds": round(time.perf_counter() - t0, 2),
            "note": "source latest month is 2026-04 (MOFCOM page not updated after that); social-financing stock level not provided by source",
        }
    except Exception as exc:  # noqa: BLE001
        manifest["mofcom"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:300],
                              "seconds": round(time.perf_counter() - t0, 2)}


# --------------------------------------------------------------------------- #
# Caixin PMI (ccxe)
# --------------------------------------------------------------------------- #
def fetch_caixin(panel: Panel, manifest: dict) -> None:
    t0 = time.perf_counter()
    url = "https://yun.ccxe.com.cn/dataindices/pmi"
    spec = [
        ("MAN", "CN_CAIXIN_PMI_MFG", "财新/标普中国制造业PMI"),
        ("SER", "CN_CAIXIN_PMI_SERVICES", "财新/标普中国服务业PMI"),
        ("COM", "CN_CAIXIN_PMI_COMPOSITE", "财新/标普中国综合PMI"),
    ]
    results = []
    ok_cnt = 0
    for typ, sid, name in spec:
        try:
            body = http_request(
                url,
                route="direct",
                headers={
                    "Content-Type": "application/x-www-form-urlencoded",
                    "Origin": "https://yun.ccxe.com.cn",
                    "Referer": "https://yun.ccxe.com.cn/dataindices/indices",
                    "Accept": "application/json, text/plain, */*",
                },
                data=f"type={typ}".encode(),
                timeout=25,
            )
            js = json.loads(body.decode("utf-8", "replace"))
            write_raw(f"caixin/pmi_{typ}.json", js)
            if js.get("code") != 0 or not js.get("data"):
                raise FetchError(f"ccxe code={js.get('code')} msg={js.get('msg')}")
            data = js["data"]
            months, values = data.get("month") or [], data.get("data") or []
            if not months or not values:
                raise FetchError("empty month/data arrays")
            n = 0
            for m, v in zip(months, values):
                d = parse_date(m)
                if d is None:
                    continue
                panel.add(sid, "activity_inflation", name, "monthly", month_first(d), v, "指数", "caixin")
                n += 1
            ok_cnt += 1
            results.append({"type": typ, "series_id": sid, "ok": True, "rows": n})
        except Exception as exc:  # noqa: BLE001
            results.append({"type": typ, "series_id": sid, "ok": False, "error": f"{type(exc).__name__}: {exc}"[:250]})
    manifest["caixin"] = {"ok": ok_cnt > 0, "ok_count": ok_cnt, "details": results,
                          "seconds": round(time.perf_counter() - t0, 2)}


# --------------------------------------------------------------------------- #
# NIFD / CNBS macro leverage xlsx (stdlib xlsx reader)
# --------------------------------------------------------------------------- #
def _read_xlsx_rows(xlsx_bytes: bytes) -> list[list]:
    ns_uri = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    rel_ns = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    pkg_rel = "http://schemas.openxmlformats.org/package/2006/relationships"
    zf = zipfile.ZipFile(io.BytesIO(xlsx_bytes))
    shared: list[str] = []
    if "xl/sharedStrings.xml" in zf.namelist():
        sroot = ET.fromstring(zf.read("xl/sharedStrings.xml"))
        for si in sroot.findall(f"{{{ns_uri}}}si"):
            shared.append("".join(t.text or "" for t in si.iter(f"{{{ns_uri}}}t")))
    # locate sheet named "Data" via workbook + rels
    wb = ET.fromstring(zf.read("xl/workbook.xml"))
    rels = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
    rid_to_target = {r.attrib["Id"]: r.attrib["Target"] for r in rels.findall(f"{{{pkg_rel}}}Relationship")}
    target = None
    for sh in wb.findall(f".//{{{ns_uri}}}sheet"):
        if sh.attrib.get("name") == "Data":
            rid = sh.attrib.get(f"{{{rel_ns}}}id")
            target = rid_to_target.get(rid)
    if target is None:
        target = "worksheets/sheet2.xml"
    target = target.lstrip("/")
    if not target.startswith("xl/"):
        target = "xl/" + target
    sheet = ET.fromstring(zf.read(target))
    rows: list[list] = []
    for row in sheet.findall(f".//{{{ns_uri}}}row"):
        cells: dict[int, object] = {}
        for c in row.findall(f"{{{ns_uri}}}c"):
            ref = c.attrib.get("r", "")
            m = re.match(r"([A-Z]+)", ref)
            if not m:
                continue
            col_idx = 0
            for ch in m.group(1):
                col_idx = col_idx * 26 + (ord(ch) - 64)
            v = c.find(f"{{{ns_uri}}}v")
            val: object = None
            if v is not None and v.text is not None:
                raw = v.text
                if c.attrib.get("t") == "s":
                    try:
                        val = shared[int(raw)]
                    except Exception:
                        val = raw
                elif c.attrib.get("t") in ("str", "inlineStr"):
                    val = raw
                else:
                    val = to_float(raw)
            cells[col_idx - 1] = val
        if cells:
            width = max(cells) + 1
            rows.append([cells.get(i) for i in range(width)])
    return rows


def fetch_nifd(panel: Panel, manifest: dict) -> None:
    t0 = time.perf_counter()
    url = "http://www.nifd.cn/cdata/handler/download.ashx"
    try:
        body = http_request(url, route="direct",
                            headers={"Referer": "http://www.nifd.cn/", "Accept": "*/*"}, timeout=40)
        if len(body) < 1000 or not body.startswith(b"PK"):
            raise FetchError(f"unexpected payload bytes={len(body)}")
        write_raw("nifd/cnbs_macro_leverage.xlsx", body)
        rows = _read_xlsx_rows(body)
        col_map = [
            (1, "CN_NIFD_LEVERAGE_HOUSEHOLD", "中国宏观杠杆率:居民部门"),
            (2, "CN_NIFD_LEVERAGE_NFC", "中国宏观杠杆率:非金融企业部门"),
            (5, "CN_NIFD_LEVERAGE_GOVT", "中国宏观杠杆率:政府部门"),
            (6, "CN_NIFD_LEVERAGE_REAL_ECONOMY", "中国宏观杠杆率:实体经济部门"),
        ]
        n = 0
        dates = []
        for row in rows:
            if not row or len(row) < 7:
                continue
            serial = row[0]
            if not isinstance(serial, (int, float)) or serial < 30000:
                continue
            dt = date(1899, 12, 30) + timedelta(days=int(round(float(serial))))
            dt = quarter_end(dt)
            dates.append(dt)
            for idx, sid, name in col_map:
                if idx < len(row):
                    panel.add(sid, "leverage_cnbs", name, "quarterly", dt, row[idx], "% (债务/名义GDP)", "nifd_cnbs")
                    n += 1
        if not dates:
            raise FetchError("no data rows parsed from xlsx")
        manifest["nifd_cnbs"] = {
            "ok": True, "rows_written": n, "quarters": len(dates),
            "min_date": str(min(dates)), "max_date": str(max(dates)),
            "seconds": round(time.perf_counter() - t0, 2),
            "note": "Excel serial dates (quarter-end) parsed from sheet 'Data'; xlsx has 2 header rows",
        }
    except Exception as exc:  # noqa: BLE001
        manifest["nifd_cnbs"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:300],
                                 "seconds": round(time.perf_counter() - t0, 2)}


# --------------------------------------------------------------------------- #
# World Bank
# --------------------------------------------------------------------------- #
WB_INDICATORS = [
    ("NY.GDP.MKTP.CD", "WB_CN_GDP_USD", "GDP(现价美元)", "current US$"),
    ("NY.GDP.MKTP.KD.ZG", "WB_CN_GDP_REAL_GROWTH", "GDP实际增速", "%"),
    ("FP.CPI.TOTL.ZG", "WB_CN_CPI_INFLATION", "CPI通胀率", "%"),
    ("FM.LBL.BMNY.GD.ZS", "WB_CN_BROAD_MONEY_GDP", "广义货币(M2)/GDP", "% of GDP"),
    ("FS.AST.DOMS.GD.ZS", "WB_CN_DOMESTIC_CREDIT_FIN_GDP", "国内信贷(金融部门提供)/GDP", "% of GDP"),
    ("FS.AST.PRVT.GD.ZS", "WB_CN_DOMESTIC_CREDIT_PRIVATE_GDP", "国内信贷(私营部门)/GDP", "% of GDP"),
    ("BN.CAB.XOKA.GD.ZS", "WB_CN_CURRENT_ACCOUNT_GDP", "经常账户余额/GDP", "% of GDP"),
    ("BN.CAB.XOKA.CD", "WB_CN_CURRENT_ACCOUNT_USD", "经常账户余额(现价美元)", "current US$"),
]


def fetch_worldbank(panel: Panel, manifest: dict) -> None:
    t0 = time.perf_counter()
    probe_url = "https://api.worldbank.org/v2/country/CHN/indicator/NY.GDP.MKTP.CD?format=json&per_page=5"
    route, probe = probe_route(probe_url, "worldbank")
    manifest["worldbank_probe"] = probe
    if route is None:
        manifest["worldbank"] = {"ok": False, "error": "both direct and proxy probe failed", "probe": probe}
        return
    details = []
    ok_cnt = 0
    for code, sid, name, unit in WB_INDICATORS:
        try:
            url = (f"https://api.worldbank.org/v2/country/CHN/indicator/{code}"
                   f"?format=json&per_page=200&date=1960:2026")
            body = http_request(url, route=route, timeout=40)
            write_raw(f"worldbank/{code}.json", body)
            js = json.loads(body.decode("utf-8", "replace"))
            if not isinstance(js, list) or len(js) < 2 or not isinstance(js[1], list):
                raise FetchError(f"unexpected WB payload: {str(js)[:120]}")
            n = 0
            for row in js[1]:
                yr = row.get("date")
                val = row.get("value")
                if not yr or val is None:
                    continue
                try:
                    dt = date(int(str(yr)[:4]), 12, 31)
                except Exception:
                    continue
                panel.add(sid, "intl_worldbank", name, "annual", dt, val, unit, "worldbank")
                n += 1
            ok_cnt += 1
            details.append({"indicator": code, "series_id": sid, "ok": True, "rows": n})
        except Exception as exc:  # noqa: BLE001
            details.append({"indicator": code, "series_id": sid, "ok": False,
                            "error": f"{type(exc).__name__}: {exc}"[:200]})
    manifest["worldbank"] = {"ok": ok_cnt > 0, "route": route, "ok_count": ok_cnt,
                             "details": details, "seconds": round(time.perf_counter() - t0, 2)}


# --------------------------------------------------------------------------- #
# BIS SDMX API v2
# --------------------------------------------------------------------------- #
def parse_bis_csv(text: str) -> list[dict]:
    reader = csv.DictReader(io.StringIO(text))
    return [dict(r) for r in reader]


def fetch_bis(panel: Panel, manifest: dict) -> None:
    t0 = time.perf_counter()
    probe_url = "https://stats.bis.org/api/v2/data/dataflow/BIS/WS_CREDIT_GAP/1.0/Q.CN..?format=csv&startPeriod=2020"
    route, probe = probe_route(probe_url, "bis")
    manifest["bis_probe"] = probe
    if route is None:
        manifest["bis"] = {"ok": False, "error": "both direct and proxy probe failed", "probe": probe}
        return
    details = []
    ok_cnt = 0

    def run(name: str, url: str, raw_rel: str, parser):
        nonlocal ok_cnt
        try:
            body = http_request(url, route=route, timeout=50)
            write_raw(raw_rel, body)
            n = parser(body.decode("utf-8", "replace"))
            ok_cnt += 1
            details.append({"dataset": name, "ok": True, "rows": n})
        except Exception as exc:  # noqa: BLE001
            details.append({"dataset": name, "ok": False, "error": f"{type(exc).__name__}: {exc}"[:200]})

    # 1) Credit-to-GDP gaps (private non-financial sector): ratio (A), trend (B), gap (C)
    def parse_credit_gap(text: str) -> int:
        rows = parse_bis_csv(text)
        n = 0
        for r in rows:
            if r.get("BORROWERS_CTY") != "CN":
                continue
            dt = parse_quarter(r.get("TIME_PERIOD"))
            val = r.get("OBS_VALUE")
            if r.get("CG_DTYPE") == "A":
                panel.add("BIS_CN_CREDIT_GDP_RATIO", "intl_bis",
                          "BIS:中国私人非金融部门信贷/GDP(杠杆率)", "quarterly", dt, val, "% of GDP", "bis_ws_credit_gap")
                n += 1
            elif r.get("CG_DTYPE") == "C":
                panel.add("BIS_CN_CREDIT_GAP", "intl_bis",
                          "BIS:中国私人非金融部门信贷/GDP缺口", "quarterly", dt, val, "百分点", "bis_ws_credit_gap")
                n += 1
        return n

    # 2) Selected residential property prices: real/nominal index (2010=100) and YoY %
    def parse_spp(text: str) -> int:
        rows = parse_bis_csv(text)
        n = 0
        spec = {
            ("R", "628"): ("BIS_CN_HPI_REAL_INDEX", "BIS:中国实际住宅价格指数", "指数(2010=100)"),
            ("R", "771"): ("BIS_CN_HPI_REAL_YOY", "BIS:中国实际住宅价格指数同比", "%"),
            ("N", "628"): ("BIS_CN_HPI_NOMINAL_INDEX", "BIS:中国名义住宅价格指数", "指数(2010=100)"),
            ("N", "771"): ("BIS_CN_HPI_NOMINAL_YOY", "BIS:中国名义住宅价格指数同比", "%"),
        }
        for r in rows:
            if r.get("REF_AREA") != "CN":
                continue
            key = (r.get("VALUE"), r.get("UNIT_MEASURE"))
            if key not in spec:
                continue
            sid, name, unit = spec[key]
            panel.add(sid, "intl_bis", name, "quarterly", parse_quarter(r.get("TIME_PERIOD")),
                      r.get("OBS_VALUE"), unit, "bis_ws_spp")
            n += 1
        return n

    run("WS_CREDIT_GAP",
        "https://stats.bis.org/api/v2/data/dataflow/BIS/WS_CREDIT_GAP/1.0/Q.CN..?format=csv&startPeriod=1980",
        "bis/ws_credit_gap_cn.csv", parse_credit_gap)
    run("WS_SPP",
        "https://stats.bis.org/api/v2/data/dataflow/BIS/WS_SPP/1.0/Q.CN....?format=csv&startPeriod=1980",
        "bis/ws_spp_cn.csv", parse_spp)
    # Optional: WS_TC (total credit) is listed in the structure API but its v2 data query currently returns
    # 404 "No structures match query parameters"; record it as skipped rather than hammering the API.
    details.append({
        "dataset": "WS_TC",
        "ok": False,
        "skipped": True,
        "error": "BIS SDMX v2 data query for WS_TC returned 404 'No structures match query parameters' in probe; credit-to-GDP ratio from WS_CREDIT_GAP used as non-financial leverage proxy",
    })
    manifest["bis"] = {"ok": ok_cnt > 0, "route": route, "ok_count": ok_cnt,
                       "details": details, "seconds": round(time.perf_counter() - t0, 2)}


# --------------------------------------------------------------------------- #
# Parquet write + DuckDB validation
# --------------------------------------------------------------------------- #
def write_parquet(df: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.write_parquet(tmp, compression="zstd", statistics=True)
    tmp.replace(path)


def validate(manifest: dict) -> dict:
    import duckdb

    t0 = time.perf_counter()
    con = duckdb.connect()
    con.execute("SET threads TO 4")
    cn_path = str(PARQUET_PATH).replace("'", "''")
    fred_path = str(FRED_PARQUET).replace("'", "''")

    overall = con.execute(
        f"""SELECT count(*) AS rows, count(DISTINCT series_id) AS series,
                   count(DISTINCT category) AS categories,
                   min(date) AS min_date, max(date) AS max_date,
                   count(DISTINCT date) AS distinct_dates,
                   sum(CASE WHEN value IS NULL THEN 1 ELSE 0 END) AS null_values,
                   sum(CASE WHEN value IS NOT NULL THEN 1 ELSE 0 END) AS valid_values
            FROM read_parquet('{cn_path}')"""
    ).fetchone()
    cols = [d[0] for d in con.description]
    overall_d = dict(zip(cols, overall))
    for k in ("min_date", "max_date"):
        if overall_d.get(k) is not None:
            overall_d[k] = str(overall_d[k])

    by_series = con.execute(
        f"""SELECT series_id, category, name, freq, unit, source,
                   count(*) AS rows, min(date) AS min_date, max(date) AS max_date,
                   max(CASE WHEN value IS NOT NULL THEN date END) AS latest_valid_date,
                   arg_max(value, date) FILTER (WHERE value IS NOT NULL) AS latest_value,
                   min(value) AS min_value, max(value) AS max_value
            FROM read_parquet('{cn_path}')
            GROUP BY series_id, category, name, freq, unit, source
            ORDER BY category, series_id"""
    ).fetchall()
    scols = [d[0] for d in con.description]
    by_series_list = []
    for r in by_series:
        d = dict(zip(scols, r))
        for k in ("min_date", "max_date", "latest_valid_date"):
            if d.get(k) is not None:
                d[k] = str(d[k])
        by_series_list.append(d)

    spread: dict = {}
    if FRED_PARQUET.exists():
        daily = con.execute(
            f"""WITH cn AS (
                    SELECT date, value AS cn10y FROM read_parquet('{cn_path}')
                    WHERE series_id = 'CN_CGB_YIELD_10Y' AND value IS NOT NULL
                ), us AS (
                    SELECT date, value AS us10y FROM read_parquet('{fred_path}')
                    WHERE series_id = 'DGS10' AND value IS NOT NULL
                ), j AS (
                    SELECT cn.date, cn.cn10y, us.us10y, cn.cn10y - us.us10y AS spread
                    FROM cn JOIN us USING (date)
                )
                SELECT count(*) AS overlap_days, min(date) AS first_date, max(date) AS last_date,
                       min(spread) AS min_spread, max(spread) AS max_spread,
                       avg(spread) AS avg_spread, stddev_pop(spread) AS std_spread
                FROM j"""
        ).fetchone()
        dcols = [d[0] for d in con.description]
        daily_d = dict(zip(dcols, daily))
        for k in ("first_date", "last_date"):
            if daily_d.get(k) is not None:
                daily_d[k] = str(daily_d[k])
        latest = con.execute(
            f"""WITH cn AS (
                    SELECT date, value AS cn10y FROM read_parquet('{cn_path}')
                    WHERE series_id = 'CN_CGB_YIELD_10Y' AND value IS NOT NULL
                ), us AS (
                    SELECT date, value AS us10y FROM read_parquet('{fred_path}')
                    WHERE series_id = 'DGS10' AND value IS NOT NULL
                )
                SELECT cn.date, cn.cn10y, us.us10y, cn.cn10y - us.us10y AS spread
                FROM cn JOIN us USING (date)
                ORDER BY date DESC LIMIT 1"""
        ).fetchone()
        latest_d = None
        if latest:
            lcols = [d[0] for d in con.description]
            latest_d = dict(zip(lcols, latest))
            latest_d["date"] = str(latest_d["date"])
        extrema = con.execute(
            f"""WITH cn AS (
                    SELECT date, value AS cn10y FROM read_parquet('{cn_path}')
                    WHERE series_id = 'CN_CGB_YIELD_10Y' AND value IS NOT NULL
                ), us AS (
                    SELECT date, value AS us10y FROM read_parquet('{fred_path}')
                    WHERE series_id = 'DGS10' AND value IS NOT NULL
                ), j AS (
                    SELECT cn.date, cn.cn10y, us.us10y, cn.cn10y - us.us10y AS spread
                    FROM cn JOIN us USING (date)
                )
                (SELECT 'min' AS which, date, cn10y, us10y, spread FROM j ORDER BY spread ASC LIMIT 1)
                UNION ALL
                (SELECT 'max' AS which, date, cn10y, us10y, spread FROM j ORDER BY spread DESC LIMIT 1)"""
        ).fetchall()
        ecols = [d[0] for d in con.description]
        extrema_list = []
        for r in extrema:
            ed = dict(zip(ecols, r))
            ed["date"] = str(ed["date"])
            extrema_list.append(ed)
        monthly = con.execute(
            f"""WITH cn AS (
                    SELECT CAST(date_trunc('month', date) AS DATE) AS month,
                           avg(value) AS cn10y, count(*) AS cn_obs
                    FROM read_parquet('{cn_path}')
                    WHERE series_id = 'CN_CGB_YIELD_10Y' AND value IS NOT NULL
                    GROUP BY 1
                ), us AS (
                    SELECT CAST(date_trunc('month', date) AS DATE) AS month,
                           avg(value) AS us10y, count(*) AS us_obs
                    FROM read_parquet('{fred_path}')
                    WHERE series_id = 'DGS10' AND value IS NOT NULL
                    GROUP BY 1
                ), m AS (
                    SELECT cn.month, cn.cn10y, us.us10y, cn.cn10y - us.us10y AS spread
                    FROM cn JOIN us USING (month)
                )
                SELECT count(*) AS overlap_months, min(month) AS first_month, max(month) AS last_month,
                       avg(spread) AS avg_spread, min(spread) AS min_spread, max(spread) AS max_spread
                FROM m"""
        ).fetchone()
        mcols = [d[0] for d in con.description]
        monthly_d = dict(zip(mcols, monthly))
        for k in ("first_month", "last_month"):
            if monthly_d.get(k) is not None:
                monthly_d[k] = str(monthly_d[k])
        spread = {
            "daily": {**daily_d, "latest": latest_d, "extrema": extrema_list},
            "monthly": monthly_d,
        }

    # Credit impulse helper: 12-month rolling sum of social financing increment (not persisted)
    impulse = con.execute(
        f"""WITH s AS (
                SELECT date, value FROM read_parquet('{cn_path}')
                WHERE series_id = 'CN_SOCIAL_FINANCING_INC' AND value IS NOT NULL
            )
            SELECT count(*) AS months, min(date) AS first_month, max(date) AS last_month,
                   sum(CASE WHEN date >= DATE '2025-05-01' THEN value ELSE 0 END) AS sum_since_2025_05,
                   sum(CASE WHEN date >= DATE '2025-12-01' THEN value ELSE 0 END) AS sum_since_2025_12
            FROM s"""
    ).fetchone()
    icols = [d[0] for d in con.description]
    impulse_d = dict(zip(icols, impulse))
    for k in ("first_month", "last_month"):
        if impulse_d.get(k) is not None:
            impulse_d[k] = str(impulse_d[k])

    con.close()
    seconds = round(time.perf_counter() - t0, 3)
    validation = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "duckdb_seconds": seconds,
        "cn_macro": {
            "path": str(PARQUET_PATH),
            "bytes": PARQUET_PATH.stat().st_size,
            "overall": overall_d,
            "by_series": by_series_list,
        },
        "china_us_10y_spread": spread,
        "social_financing_increment_summary": impulse_d,
        "fetch_summary": {
            "sources": {k: v for k, v in manifest.items() if k.endswith(("eastmoney", "mofcom", "caixin", "nifd_cnbs", "worldbank", "bis"))},
            "house_price_notes": manifest.get("house_price_notes"),
            "failures_skipped": manifest.get("failures_skipped", []),
        },
    }
    return validation


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="Fetch China macro panel into cn_macro.parquet")
    ap.add_argument("--skip-validate", action="store_true")
    ap.add_argument("--validate-only", action="store_true",
                    help="Re-run DuckDB validation against the existing parquet and manifest.json")
    args = ap.parse_args()

    if args.validate_only:
        manifest = json.loads((RAW_DIR / "manifest.json").read_text(encoding="utf-8"))
        validation = validate(manifest)
        write_raw("validation.json", validation)
        ov = validation["cn_macro"]["overall"]
        sp = validation["china_us_10y_spread"]
        print(json.dumps({
            "duckdb_seconds": validation["duckdb_seconds"],
            "overall": ov,
            "spread_daily": sp.get("daily"),
            "spread_monthly": sp.get("monthly"),
        }, ensure_ascii=False, default=str))
        return 0

    t_start = time.perf_counter()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    panel = Panel()
    manifest: dict = {"started_at": datetime.now().isoformat(timespec="seconds")}

    fetch_eastmoney_macro(panel, manifest)
    fetch_mofcom(panel, manifest)
    fetch_caixin(panel, manifest)
    fetch_nifd(panel, manifest)
    fetch_worldbank(panel, manifest)
    fetch_bis(panel, manifest)

    failures = []
    for src in ("eastmoney", "mofcom", "caixin", "nifd_cnbs", "worldbank", "bis"):
        st = manifest.get(src)
        if isinstance(st, list):  # eastmoney per-report entries
            for e in st:
                if not e.get("ok"):
                    failures.append(f"eastmoney:{e.get('source')}: {e.get('error')}")
        elif isinstance(st, dict):
            if src == "caixin":
                for d in st.get("details", []):
                    if not d.get("ok"):
                        failures.append(f"caixin:{d.get('type')}: {d.get('error')}")
            elif src == "worldbank":
                for d in st.get("details", []):
                    if not d.get("ok"):
                        failures.append(f"worldbank:{d.get('indicator')}: {d.get('error')}")
                if not st.get("ok"):
                    failures.append(f"worldbank: {st.get('error')}")
            elif src == "bis":
                for d in st.get("details", []):
                    if not d.get("ok"):
                        failures.append(f"bis:{d.get('dataset')}: {d.get('error')}")
                if not st.get("ok"):
                    failures.append(f"bis: {st.get('error')}")
            elif not st.get("ok"):
                failures.append(f"{src}: {st.get('error')}")
    failures.append("nbs_stats_gov_cn: HTTP 403 WAF UrlACL (data.stats.gov.cn easyquery API blocked from this host); covered via Eastmoney datacenter mirror")
    failures.append("customs_rmb_yoy: Eastmoney customs report only exposes USD-denominated trade fields; RMB-denominated YoY not fetched")
    failures.append("social_financing_stock: not provided by MOFCOM endpoint; increment series stored (source latest 2026-04)")
    manifest["failures_skipped"] = failures

    df = panel.frame()
    write_parquet(df, PARQUET_PATH)
    fetch_seconds = round(time.perf_counter() - t_start, 3)
    manifest["parquet"] = {"path": str(PARQUET_PATH), "bytes": PARQUET_PATH.stat().st_size,
                           "rows": df.height, "series": df["series_id"].n_unique(),
                           "fetch_seconds": fetch_seconds,
                           "http_requests": THROTTLE.requests}
    manifest["finished_at"] = datetime.now().isoformat(timespec="seconds")
    write_raw("manifest.json", manifest)

    summary = {
        "rows": df.height,
        "series": df["series_id"].n_unique(),
        "min_date": str(df["date"].min()),
        "max_date": str(df["date"].max()),
        "bytes": PARQUET_PATH.stat().st_size,
        "fetch_seconds": fetch_seconds,
        "http_requests": THROTTLE.requests,
        "failures_count": len(failures),
    }
    print(json.dumps(summary, ensure_ascii=False))

    if not args.skip_validate:
        validation = validate(manifest)
        write_raw("validation.json", validation)
        ov = validation["cn_macro"]["overall"]
        sp = validation["china_us_10y_spread"]
        print(json.dumps({
            "duckdb_seconds": validation["duckdb_seconds"],
            "overall": {k: (str(v) if not isinstance(v, (int, float, type(None))) else v) for k, v in ov.items()},
            "spread_daily": sp.get("daily"),
            "spread_monthly": sp.get("monthly"),
        }, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

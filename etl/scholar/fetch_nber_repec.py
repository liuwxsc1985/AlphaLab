#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Ingest NBER Working Papers (official public listing API) and RePEc/IDEAS-aligned
finance journal metadata via Crossref public journal API.

Only writes inside:
  <home>/raw/nber_repec/...                       raw pages, checkpoint, stats
  <home>/parquet/nber_papers.parquet              NBER working papers (zstd)
  <home>/parquet/repec_finance.parquet            5 finance/economics journals (zstd)

Policy:
  - Public, key-free endpoints only; no CAPTCHA/login/anti-bot bypass.
  - >=0.5s spacing per host, exponential backoff on 429/5xx, stop on 403/401.
  - Never calls api.openalex.org.

Usage:
  python fetch_nber_repec.py                      # fetch NBER + Crossref, write parquet
  python fetch_nber_repec.py --nber-only
  python fetch_nber_repec.py --crossref-only
  python fetch_nber_repec.py --no-programs        # skip NBER program facet membership
  python fetch_nber_repec.py --validate-only      # DuckDB verification + test queries
  python fetch_nber_repec.py --proxy auto         # auto | none | http://127.0.0.1:7890
"""
from __future__ import annotations

import argparse
import calendar
import gzip
import html
import json
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except Exception:
        pass

DEFAULT_HOME = Path(os.environ.get("ALPHALAB_SCHOLAR_HOME", str(Path.home() / "AlphaLab" / "scholar")))
DEFAULT_PROXY = "http://127.0.0.1:7890"
USER_AGENT = "AlphaLab-Scholar/0.1 (NBER/Crossref public metadata ingest; mailto:research@alphalab.local)"
MIN_INTERVAL = 0.55
NBER_API = "https://www.nber.org/api/v1/working_page_listing/contentType/working_paper/_/_/search"
NBER_PER_PAGE = 100
CROSSREF_BASE = "https://api.crossref.org/journals/{issn}/works"
CROSSREF_ROWS = 1000
CROSSREF_SELECT = (
    "DOI,title,abstract,author,issued,published-print,published-online,"
    "container-title,is-referenced-by-count,type,URL,volume,issue,page,ISSN,publisher"
)

# Finance / economics journals to backfill (print + electronic ISSNs).
JOURNALS = [
    {"code": "JFQA", "name": "Journal of Financial and Quantitative Analysis", "issns": ["0022-1090", "1756-6916"]},
    {"code": "RoF", "name": "Review of Finance", "issns": ["1572-3097", "1573-692X"]},
    {"code": "ECMA", "name": "Econometrica", "issns": ["0012-9682", "1468-0262"]},
    {"code": "QJE", "name": "Quarterly Journal of Economics", "issns": ["0033-5533", "1531-4650"]},
    {"code": "JPE", "name": "Journal of Political Economy", "issns": ["0022-3808", "1537-534X"]},
]

PROGRAM_CODES = {
    "Asset Pricing": "AP",
    "Children and Families": "CH",
    "Corporate Finance": "CF",
    "Development Economics": "DE",
    "Development of the American Economy": "DAE",
    "Economic Fluctuations and Growth": "EFG",
    "Economics of Aging": "AG",
    "Economics of Education": "ED",
    "Economics of Health": "HE",
    "Environment and Energy Economics": "EEE",
    "Industrial Organization": "IO",
    "International Finance and Macroeconomics": "IFM",
    "International Trade and Investment": "ITI",
    "Labor Studies": "LS",
    "Law and Economics": "LE",
    "Monetary Economics": "ME",
    "Political Economy": "POL",
    "Productivity, Innovation, and Entrepreneurship": "PIE",
    "Public Economics": "PE",
    "Technical Working Papers": "TWP",
}


class BlockedError(RuntimeError):
    """Raised when a channel returns 401/403 or anti-bot challenge; never bypassed."""


def clean_text(s: Any) -> str:
    if not s:
        return ""
    if isinstance(s, list):
        s = " ".join(str(x) for x in s if x)
    s = str(s)
    s = re.sub(r"<[^>]+>", " ", s)
    s = html.unescape(s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


class HttpClient:
    """Tiny polite HTTP client with direct/proxy fallback and backoff."""

    def __init__(self, proxy_mode: str = "auto", proxy_url: str = DEFAULT_PROXY):
        self.proxy_url = proxy_url
        if proxy_mode == "none":
            self.modes = ["direct"]
        elif proxy_mode == "auto":
            self.modes = ["direct", "proxy"]
        else:
            self.proxy_url = proxy_mode
            self.modes = ["proxy"]
        self.mode = self.modes[0]
        self._last: Dict[str, float] = {}
        self._lock = threading.Lock()
        self.stats = {"requests": 0, "retries": 0, "blocked": [], "errors": []}

    def _opener(self, mode: str):
        handlers: List[Any] = []
        if mode == "proxy":
            handlers.append(urllib.request.ProxyHandler({"http": self.proxy_url, "https": self.proxy_url}))
        else:
            handlers.append(urllib.request.ProxyHandler({}))
        return urllib.request.build_opener(*handlers)

    def _throttle(self, host: str) -> None:
        with self._lock:
            wait = MIN_INTERVAL - (time.time() - self._last.get(host, 0.0))
            if wait > 0:
                time.sleep(wait)
            self._last[host] = time.time()

    def get(self, url: str, timeout: int = 90, max_attempts: int = 6) -> bytes:
        host = urllib.parse.urlparse(url).netloc
        last_err: Optional[Exception] = None
        for attempt in range(1, max_attempts + 1):
            self._throttle(host)
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json, */*"})
            try:
                with self._lock:
                    self.stats["requests"] += 1
                with self._opener(self.mode).open(req, timeout=timeout) as resp:
                    return resp.read()
            except urllib.error.HTTPError as e:
                last_err = e
                code = e.code
                if code in (401, 403):
                    with self._lock:
                        self.stats["blocked"].append({"url": url, "status": code})
                    raise BlockedError("HTTP %s on %s" % (code, url))
                if code in (429, 500, 502, 503, 504):
                    retry_after = e.headers.get("Retry-After") if e.headers else None
                    try:
                        delay = float(retry_after) if retry_after else 0.0
                    except Exception:
                        delay = 0.0
                    delay = max(delay, min(30.0, 1.5 * (2 ** (attempt - 1))) + random.uniform(0, 0.5))
                    with self._lock:
                        self.stats["retries"] += 1
                    print("  [backoff] HTTP %s %s -> sleep %.1fs (attempt %d)" % (code, host, delay, attempt), flush=True)
                    time.sleep(delay)
                    continue
                raise
            except Exception as e:  # network error: try fallback transport once
                last_err = e
                if len(self.modes) > 1 and attempt < max_attempts:
                    alt = [m for m in self.modes if m != self.mode]
                    with self._lock:
                        self.mode = alt[0] if alt else self.mode
                        self.stats["retries"] += 1
                    time.sleep(1.0)
                    continue
                time.sleep(min(20.0, 1.0 * attempt))
        with self._lock:
            self.stats["errors"].append({"url": url, "error": str(last_err)[:200]})
        raise RuntimeError("request failed after %d attempts: %s (%s)" % (max_attempts, url, last_err))


def read_json_cached(client: HttpClient, url: str, path: Path, timeout: int = 90) -> Any:
    if path.exists() and path.stat().st_size > 0:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    raw = client.get(url, timeout=timeout)
    data = json.loads(raw.decode("utf-8", "replace"))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    os.replace(tmp, path)
    return data


# ---------------------------------------------------------------- NBER

MONTHS = {m.lower(): i for i, m in enumerate(calendar.month_name) if m}


def parse_display_date(s: Any) -> Tuple[Optional[int], Optional[int], Optional[int], str]:
    if not s:
        return None, None, None, ""
    s = clean_text(s)
    y = re.search(r"(19|20)\d{2}", s)
    year = int(y.group(0)) if y else None
    month = None
    for name, idx in MONTHS.items():
        if re.search(r"\b" + name + r"\b", s, re.I):
            month = idx
            break
    m2 = re.search(r"\b(\d{1,2})\b", s)
    day = int(m2.group(1)) if (m2 and month and 1 <= int(m2.group(1)) <= 31) else 1
    return year, month, day, s


def parse_nber_item(it: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    url = str(it.get("url") or "")
    # w = Working Paper, t = Technical Working Paper, h = Historical Working Paper
    m = re.search(r"/papers/([wth]\d+)", url)
    if not m:
        return None
    pid = m.group(1)
    if pid[1:].strip("0") == "":
        return None
    title = clean_text(it.get("title"))
    if not title:
        return None
    abstract = clean_text(it.get("abstract"))
    authors = [clean_text(a) for a in (it.get("authors") or []) if clean_text(a)]
    year, month, day, disp = parse_display_date(it.get("displaydate") or it.get("publisheddate"))
    pub_date = None
    if year and month:
        day = min(day or 1, calendar.monthrange(year, month)[1])
        pub_date = "%04d-%02d-%02d" % (year, month, day)
    elif year:
        pub_date = "%04d-01-01" % year
    return {
        "id": pid,
        "title": title,
        "abstract": abstract,
        "authors": authors,
        "pub_date": pub_date,
        "year": year,
        "display_date": disp,
        "programs": [],
        "program_names": [],
        "url": "https://www.nber.org" + url if url.startswith("/") else url,
        "doi": "10.3386/" + pid,
        "source": "nber",
    }


def fetch_nber_main(client: HttpClient, raw_dir: Path) -> Tuple[Dict[str, Dict[str, Any]], List[Tuple[str, str]], int]:
    pages_dir = raw_dir / "nber" / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)
    first_url = "%s?page=1&perPage=%d" % (NBER_API, NBER_PER_PAGE)
    first = read_json_cached(client, first_url, pages_dir / "page_0001.json")
    total = int(first.get("totalResults") or 0)
    page_size = len(first.get("results") or []) or NBER_PER_PAGE
    n_pages = max(1, (total + NBER_PER_PAGE - 1) // NBER_PER_PAGE)
    print("[nber] totalResults=%d page_size=%d pages=%d" % (total, page_size, n_pages), flush=True)

    program_names: List[Tuple[str, str]] = []
    for facet in first.get("facets") or []:
        vals = facet.get("values") or []
        if any(str(v.get("id", "")).startswith("programs:") for v in vals):
            # keep facet id verbatim (may contain %COMMA% encoding used by NBER)
            program_names = [(str(v.get("name")), str(v.get("id"))) for v in vals]
            break

    papers: Dict[str, Dict[str, Any]] = {}
    skipped = 0
    t0 = time.time()
    for p in range(1, n_pages + 1):
        if p == 1:
            data = first
        else:
            url = "%s?page=%d&perPage=%d" % (NBER_API, p, NBER_PER_PAGE)
            data = read_json_cached(client, url, pages_dir / ("page_%04d.json" % p))
        for it in data.get("results") or []:
            rec = parse_nber_item(it)
            if not rec:
                skipped += 1
                continue
            papers[rec["id"]] = rec
        if p % 25 == 0 or p == n_pages:
            print("[nber] page %d/%d papers=%d skipped=%d elapsed=%.0fs" % (p, n_pages, len(papers), skipped, time.time() - t0), flush=True)
    return papers, program_names, skipped


def fetch_nber_programs(client: HttpClient, raw_dir: Path, papers: Dict[str, Dict[str, Any]], program_names: List[Tuple[str, str]]) -> Dict[str, Any]:
    """Tag each NBER paper with its program memberships via official facet listing."""
    facets_dir = raw_dir / "nber" / "facets"
    facets_dir.mkdir(parents=True, exist_ok=True)
    membership: Dict[str, List[str]] = {pid: [] for pid in papers}
    summary: Dict[str, Any] = {}
    t0 = time.time()
    for idx, (name, facet_id) in enumerate(program_names):
        code = PROGRAM_CODES.get(name)
        if not code:
            code = re.sub(r"[^A-Z]", "", name.upper())[:4] or "P%d" % idx
        facet_q = facet_id if facet_id.startswith("programs:") else "programs:" + name
        url1 = "%s?page=1&perPage=%d&facet=%s" % (NBER_API, NBER_PER_PAGE, urllib.parse.quote(facet_q, safe="%"))
        try:
            d1 = read_json_cached(client, url1, facets_dir / ("%s_0001.json" % code))
        except BlockedError as e:
            summary[name] = {"code": code, "error": "blocked: %s" % e}
            print("[nber-programs] %s blocked: %s" % (name, e), flush=True)
            break
        except Exception as e:
            summary[name] = {"code": code, "error": str(e)[:200]}
            print("[nber-programs] %s failed: %s" % (name, e), flush=True)
            continue
        total = int(d1.get("totalResults") or 0)
        n_pages = max(1, (total + NBER_PER_PAGE - 1) // NBER_PER_PAGE)
        matched = 0
        for p in range(1, n_pages + 1):
            if p == 1:
                d = d1
            else:
                url = "%s?page=%d&perPage=%d&facet=%s" % (NBER_API, p, NBER_PER_PAGE, urllib.parse.quote(facet_q, safe="%"))
                try:
                    d = read_json_cached(client, url, facets_dir / ("%s_%04d.json" % (code, p)))
                except Exception as e:
                    print("[nber-programs] %s page %d failed: %s" % (name, p, str(e)[:100]), flush=True)
                    break
            for it in d.get("results") or []:
                rec = parse_nber_item(it)
                if rec and rec["id"] in membership:
                    if name not in membership[rec["id"]]:
                        membership[rec["id"]].append(name)
                    matched += 1
        summary[name] = {"code": code, "total_reported": total, "matched": matched, "pages": n_pages}
        print("[nber-programs] %s (%s) total=%d matched=%d pages=%d elapsed=%.0fs" % (name, code, total, matched, n_pages, time.time() - t0), flush=True)

    for pid, rec in papers.items():
        names = membership.get(pid) or []
        rec["program_names"] = names
        rec["programs"] = [PROGRAM_CODES.get(n, n) for n in names]
    return summary


# ---------------------------------------------------------------- Crossref

def crossref_date(item: Dict[str, Any]) -> Tuple[Optional[int], Optional[str]]:
    for key in ("issued", "published-print", "published-online", "published", "created"):
        parts = ((item.get(key) or {}).get("date-parts") or [[None]])[0]
        if parts and parts[0]:
            y = int(parts[0])
            m = int(parts[1]) if len(parts) > 1 and parts[1] else 1
            d = int(parts[2]) if len(parts) > 2 and parts[2] else 1
            d = min(d, calendar.monthrange(y, m)[1])
            return y, "%04d-%02d-%02d" % (y, m, d)
    return None, None


def parse_crossref_item(it: Dict[str, Any], jmeta: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    doi = str(it.get("DOI") or "").strip()
    if not doi:
        return None
    title = clean_text((it.get("title") or [""])[0] if it.get("title") else "")
    authors = []
    for a in it.get("author") or []:
        nm = clean_text(a.get("name") or (((a.get("given") or "") + " " + (a.get("family") or "")).strip()))
        if nm:
            authors.append(nm)
    abstract = clean_text(it.get("abstract"))
    year, pub_date = crossref_date(it)
    return {
        "id": doi.lower(),
        "doi": doi,
        "journal": jmeta["code"],
        "journal_name": clean_text((it.get("container-title") or [jmeta["name"]])[0]) or jmeta["name"],
        "issn": ";".join(it.get("ISSN") or []) or None,
        "title": title,
        "abstract": abstract,
        "has_abstract": len(abstract) >= 20,
        "authors": authors,
        "pub_year": year,
        "pub_date": pub_date,
        "cited_by_count": int(it.get("is-referenced-by-count") or 0),
        "type": it.get("type"),
        "url": it.get("URL") or ("https://doi.org/" + doi),
        "volume": it.get("volume"),
        "issue": it.get("issue"),
        "pages": it.get("page"),
        "publisher": clean_text(it.get("publisher")),
        "source": "crossref",
        "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def fetch_crossref_one(client: HttpClient, raw_dir: Path, jmeta: Dict[str, Any], issn: str) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    cr_dir = raw_dir / "crossref"
    cr_dir.mkdir(parents=True, exist_ok=True)
    state_path = cr_dir / ("%s_%s_state.json" % (jmeta["code"], issn))
    state = {"done": False, "cursor": "*", "seq": 0, "fetched": 0, "total": None, "rows": CROSSREF_ROWS}
    if state_path.exists():
        try:
            state.update(json.loads(state_path.read_text(encoding="utf-8")))
        except Exception:
            pass
    rows = int(state.get("rows") or CROSSREF_ROWS)
    out: Dict[str, Dict[str, Any]] = {}
    # Load previously cached pages (resume).
    for f in sorted(cr_dir.glob("%s_%s_*.json.gz" % (jmeta["code"], issn))):
        try:
            with gzip.open(f, "rt", encoding="utf-8") as fh:
                for line in fh:
                    rec = parse_crossref_item(json.loads(line), jmeta)
                    if rec:
                        out[rec["id"]] = merge_crossref(out.get(rec["id"]), rec)
        except Exception:
            pass
    if state.get("done"):
        return out, state
    newly = 0
    while True:
        params = {
            "rows": str(rows),
            "cursor": state["cursor"],
            "select": CROSSREF_SELECT,
        }
        url = CROSSREF_BASE.format(issn=issn) + "?" + urllib.parse.urlencode(params)
        try:
            raw = client.get(url, timeout=150)
        except urllib.error.HTTPError as e:
            if e.code == 400 and rows > 500:
                rows = 500
                state["rows"] = rows
                continue
            raise
        payload = json.loads(raw.decode("utf-8", "replace"))
        msg = payload.get("message") or {}
        items = msg.get("items") or []
        state["total"] = msg.get("total-results")
        seq = int(state["seq"]) + 1
        page_path = cr_dir / ("%s_%s_%05d.json.gz" % (jmeta["code"], issn, seq))
        with gzip.open(page_path, "wt", encoding="utf-8") as fh:
            for it in items:
                fh.write(json.dumps(it, ensure_ascii=False) + "\n")
                rec = parse_crossref_item(it, jmeta)
                if rec:
                    out[rec["id"]] = merge_crossref(out.get(rec["id"]), rec)
        newly += len(items)
        state["seq"] = seq
        state["fetched"] = int(state.get("fetched") or 0) + len(items)
        nxt = msg.get("next-cursor")
        if not items or not nxt or nxt == state["cursor"] or len(items) < rows:
            state["done"] = True
        else:
            state["cursor"] = nxt
        state_path.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
        print("[crossref] %s %s seq=%d items=%d unique=%d fetched=%d/%s" % (
            jmeta["code"], issn, seq, len(items), len(out), state["fetched"], state["total"]), flush=True)
        if state["done"]:
            break
    return out, state


def merge_crossref(old: Optional[Dict[str, Any]], new: Dict[str, Any]) -> Dict[str, Any]:
    if not old:
        return new
    keep, other = (new, old) if len(new.get("abstract") or "") > len(old.get("abstract") or "") else (old, new)
    merged = dict(keep)
    if not merged.get("title") and other.get("title"):
        merged["title"] = other["title"]
    if not merged.get("authors") and other.get("authors"):
        merged["authors"] = other["authors"]
    merged["cited_by_count"] = max(int(old.get("cited_by_count") or 0), int(new.get("cited_by_count") or 0))
    if not merged.get("pub_year"):
        merged["pub_year"] = other.get("pub_year")
        merged["pub_date"] = other.get("pub_date")
    merged["has_abstract"] = len(merged.get("abstract") or "") >= 20
    return merged


def fetch_crossref_all(client: HttpClient, raw_dir: Path) -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]]]:
    all_rows: Dict[str, Dict[str, Any]] = {}
    jstats: List[Dict[str, Any]] = []
    for jmeta in JOURNALS:
        merged: Dict[str, Dict[str, Any]] = {}
        for issn in jmeta["issns"]:
            try:
                rows, state = fetch_crossref_one(client, raw_dir, jmeta, issn)
            except BlockedError as e:
                jstats.append({"journal": jmeta["code"], "issn": issn, "error": "blocked: %s" % e})
                print("[crossref] %s %s blocked: %s" % (jmeta["code"], issn, e), flush=True)
                break
            except Exception as e:
                jstats.append({"journal": jmeta["code"], "issn": issn, "error": str(e)[:200]})
                print("[crossref] %s %s failed: %s" % (jmeta["code"], issn, str(e)[:160]), flush=True)
                continue
            for k, rec in rows.items():
                rec = dict(rec)
                rec["journal"] = jmeta["code"]
                merged[k] = merge_crossref(merged.get(k), rec) if k in merged else rec
            jstats.append({"journal": jmeta["code"], "issn": issn, "unique": len(rows), "fetched": state.get("fetched"), "total": state.get("total"), "done": state.get("done")})
        for k, rec in merged.items():
            if k not in all_rows:
                all_rows[k] = rec
        jstats.append({"journal": jmeta["code"], "unique_merged": len(merged), "name": jmeta["name"]})
    return all_rows, jstats


# ---------------------------------------------------------------- Parquet

def write_nber_parquet(papers: Dict[str, Dict[str, Any]], path: Path) -> int:
    import pyarrow as pa
    import pyarrow.parquet as pq

    rows = sorted(papers.values(), key=lambda r: (r.get("pub_date") or "", r["id"]))
    schema = pa.schema([
        ("id", pa.string()),
        ("title", pa.string()),
        ("abstract", pa.string()),
        ("authors", pa.list_(pa.string())),
        ("pub_date", pa.string()),
        ("year", pa.int32()),
        ("display_date", pa.string()),
        ("programs", pa.list_(pa.string())),
        ("program_names", pa.list_(pa.string())),
        ("url", pa.string()),
        ("doi", pa.string()),
        ("source", pa.string()),
    ])
    cols = {
        "id": [r["id"] for r in rows],
        "title": [r["title"] for r in rows],
        "abstract": [r["abstract"] or None for r in rows],
        "authors": [r["authors"] for r in rows],
        "pub_date": [r["pub_date"] for r in rows],
        "year": [r["year"] for r in rows],
        "display_date": [r["display_date"] for r in rows],
        "programs": [r["programs"] for r in rows],
        "program_names": [r["program_names"] for r in rows],
        "url": [r["url"] for r in rows],
        "doi": [r["doi"] for r in rows],
        "source": ["nber"] * len(rows),
    }
    table = pa.table({k: pa.array(v, type=schema.field(k).type) for k, v in cols.items()}, schema=schema)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    pq.write_table(table, str(tmp), compression="zstd")
    os.replace(tmp, path)
    return len(rows)


def write_repec_parquet(rows_map: Dict[str, Dict[str, Any]], path: Path) -> int:
    import pyarrow as pa
    import pyarrow.parquet as pq

    rows = sorted(rows_map.values(), key=lambda r: (r.get("journal") or "", -(r.get("pub_year") or 0), r.get("doi") or ""))
    schema = pa.schema([
        ("id", pa.string()),
        ("doi", pa.string()),
        ("journal", pa.string()),
        ("journal_name", pa.string()),
        ("issn", pa.string()),
        ("title", pa.string()),
        ("abstract", pa.string()),
        ("has_abstract", pa.bool_()),
        ("authors", pa.list_(pa.string())),
        ("pub_year", pa.int32()),
        ("pub_date", pa.string()),
        ("cited_by_count", pa.int64()),
        ("type", pa.string()),
        ("url", pa.string()),
        ("volume", pa.string()),
        ("issue", pa.string()),
        ("pages", pa.string()),
        ("publisher", pa.string()),
        ("source", pa.string()),
        ("fetched_at", pa.string()),
    ])
    cols = {
        "id": [r.get("id") for r in rows],
        "doi": [r.get("doi") for r in rows],
        "journal": [r.get("journal") for r in rows],
        "journal_name": [r.get("journal_name") for r in rows],
        "issn": [r.get("issn") for r in rows],
        "title": [r.get("title") or None for r in rows],
        "abstract": [r.get("abstract") or None for r in rows],
        "has_abstract": [bool(r.get("has_abstract")) for r in rows],
        "authors": [r.get("authors") or [] for r in rows],
        "pub_year": [r.get("pub_year") for r in rows],
        "pub_date": [r.get("pub_date") for r in rows],
        "cited_by_count": [int(r.get("cited_by_count") or 0) for r in rows],
        "type": [r.get("type") for r in rows],
        "url": [r.get("url") for r in rows],
        "volume": [r.get("volume") for r in rows],
        "issue": [r.get("issue") for r in rows],
        "pages": [r.get("pages") for r in rows],
        "publisher": [r.get("publisher") for r in rows],
        "source": [r.get("source") or "crossref" for r in rows],
        "fetched_at": [r.get("fetched_at") for r in rows],
    }
    table = pa.table({k: pa.array(v, type=schema.field(k).type) for k, v in cols.items()}, schema=schema)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    pq.write_table(table, str(tmp), compression="zstd")
    os.replace(tmp, path)
    return len(rows)


# ---------------------------------------------------------------- Validation

def validate(home: Path) -> None:
    import duckdb

    con = duckdb.connect()
    nber_p = str(home / "parquet" / "nber_papers.parquet")
    rep_p = str(home / "parquet" / "repec_finance.parquet")
    print("== DuckDB validation ==")
    if Path(nber_p).exists():
        t = time.time()
        r = con.execute("""
            SELECT COUNT(*) AS n, MIN(year) AS y0, MAX(year) AS y1,
                   ROUND(100.0*AVG(CASE WHEN length(coalesce(abstract,''))>=20 THEN 1 ELSE 0 END),1) AS abs_pct,
                   COUNT(DISTINCT doi) AS dois, SUM(CASE WHEN len(programs)>0 THEN 1 ELSE 0 END) AS with_program
            FROM read_parquet(?)
        """, [nber_p]).fetchone()
        print("nber_papers:", dict(zip(["n", "y0", "y1", "abs_pct", "dois", "with_program"], r)), "%.2fs" % (time.time() - t))
        r = con.execute("SELECT year, COUNT(*) c FROM read_parquet(?) GROUP BY 1 ORDER BY 1 DESC LIMIT 8", [nber_p]).fetchall()
        print("nber recent years:", r)
        r = con.execute("""
            SELECT p AS program, COUNT(*) c FROM (
                SELECT unnest(programs) AS p FROM read_parquet(?)
            ) GROUP BY 1 ORDER BY 2 DESC
        """, [nber_p]).fetchall()
        print("nber programs:", r)
    if Path(rep_p).exists():
        t = time.time()
        r = con.execute("""
            SELECT journal, COUNT(*) n, MIN(pub_year) y0, MAX(pub_year) y1,
                   ROUND(100.0*AVG(CASE WHEN has_abstract THEN 1 ELSE 0 END),1) abs_pct,
                   SUM(cited_by_count) cites
            FROM read_parquet(?) GROUP BY 1 ORDER BY 1
        """, [rep_p]).fetchall()
        print("repec_finance by journal (%.2fs):" % (time.time() - t))
        for row in r:
            print("  ", row)
        print("  by source:", con.execute("SELECT source, COUNT(*) FROM read_parquet(?) GROUP BY 1", [rep_p]).fetchall(),
              "total:", con.execute("SELECT COUNT(*) FROM read_parquet(?)", [rep_p]).fetchone()[0])

    # 1-2 retrieval tests on NBER table
    if Path(nber_p).exists():
        for kw_label, kws in [("asset pricing", ["asset pricing", "factor", "return predictability"]),
                              ("banking / monetary", ["bank", "monetary policy", "credit"])]:
            t = time.time()
            cond = " OR ".join(["lower(coalesce(title,'')) LIKE ? OR lower(coalesce(abstract,'')) LIKE ?" for _ in kws])
            params: List[Any] = [nber_p]
            for k in kws:
                params.extend(["%" + k + "%", "%" + k + "%"])
            rows = con.execute(
                "SELECT id, year, title, ROUND(length(coalesce(abstract,''))/1.0) alen, programs FROM read_parquet(?) WHERE (%s) ORDER BY year DESC LIMIT 5" % cond,
                params).fetchall()
            print("search [%s] %.3fs top:" % (kw_label, time.time() - t))
            for row in rows:
                print("   ", row[0], row[1], row[2][:95], "abs_len=%s" % row[3], row[4])
    if Path(rep_p).exists():
        t = time.time()
        rows = con.execute("""
            SELECT journal, doi, pub_year, title, cited_by_count FROM read_parquet(?)
            WHERE lower(coalesce(title,'')) LIKE '%factor%' OR lower(coalesce(title,'')) LIKE '%asset pricing%'
               OR lower(coalesce(abstract,'')) LIKE '%risk premium%'
            ORDER BY cited_by_count DESC LIMIT 5
        """, [rep_p]).fetchall()
        print("search [repec_finance factor/asset pricing] %.3fs top:" % (time.time() - t))
        for row in rows:
            print("   ", row[0], row[2], "(cites=%s)" % row[4], row[3][:90], row[1])


# ---------------------------------------------------------------- Main

def main() -> int:
    ap = argparse.ArgumentParser(description="Fetch NBER Working Papers + Crossref finance journals")
    ap.add_argument("--home", default=str(DEFAULT_HOME))
    ap.add_argument("--proxy", default="auto", help="auto | none | http://127.0.0.1:7890")
    ap.add_argument("--nber-only", action="store_true")
    ap.add_argument("--crossref-only", action="store_true")
    ap.add_argument("--no-programs", action="store_true")
    ap.add_argument("--validate-only", action="store_true")
    args = ap.parse_args()

    home = Path(args.home)
    raw_dir = home / "raw" / "nber_repec"
    pq_dir = home / "parquet"
    raw_dir.mkdir(parents=True, exist_ok=True)

    if args.validate_only:
        validate(home)
        return 0

    started = time.time()
    client = HttpClient(args.proxy)
    stats: Dict[str, Any] = {"started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "channels": {}}
    errors: List[str] = []
    results: Dict[str, Any] = {}
    lock = threading.Lock()

    def nber_job() -> None:
        t0 = time.time()
        try:
            papers, program_names, skipped = fetch_nber_main(client, raw_dir)
            prog_summary: Dict[str, Any] = {}
            if not args.no_programs and program_names:
                prog_summary = fetch_nber_programs(client, raw_dir, papers, program_names)
            n = write_nber_parquet(papers, pq_dir / "nber_papers.parquet")
            with lock:
                results["nber"] = {
                    "rows": n, "years": [min([p["year"] for p in papers.values() if p.get("year")], default=None),
                                          max([p["year"] for p in papers.values() if p.get("year")], default=None)],
                    "with_abstract": sum(1 for p in papers.values() if len(p.get("abstract") or "") >= 20),
                    "with_program": sum(1 for p in papers.values() if p.get("program_names")),
                    "skipped": skipped, "programs": prog_summary,
                    "elapsed_s": round(time.time() - t0, 1),
                }
            print("[nber] wrote %d rows in %.0fs" % (n, time.time() - t0), flush=True)
        except Exception as e:
            with lock:
                results["nber"] = {"error": "%s: %s" % (type(e).__name__, str(e)[:300]), "elapsed_s": round(time.time() - t0, 1)}
            print("[nber] ERROR: %s" % str(e)[:300], flush=True)

    def crossref_job() -> None:
        t0 = time.time()
        try:
            rows_map, jstats = fetch_crossref_all(client, raw_dir)
            n = write_repec_parquet(rows_map, pq_dir / "repec_finance.parquet")
            with lock:
                results["crossref"] = {
                    "rows": n, "journals": jstats, "elapsed_s": round(time.time() - t0, 1),
                    "source_counts": {s: sum(1 for r in rows_map.values() if r.get("source") == s) for s in set(r.get("source") for r in rows_map.values())},
                }
            print("[crossref] wrote %d rows in %.0fs" % (n, time.time() - t0), flush=True)
        except Exception as e:
            with lock:
                results["crossref"] = {"error": "%s: %s" % (type(e).__name__, str(e)[:300]), "elapsed_s": round(time.time() - t0, 1)}
            print("[crossref] ERROR: %s" % str(e)[:300], flush=True)

    threads: List[threading.Thread] = []
    if not args.crossref_only:
        threads.append(threading.Thread(target=nber_job, name="nber", daemon=False))
    if not args.nber_only:
        threads.append(threading.Thread(target=crossref_job, name="crossref", daemon=False))
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    stats["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    stats["elapsed_s"] = round(time.time() - started, 1)
    stats["results"] = results
    stats["http"] = client.stats
    stats["proxy_mode"] = args.proxy
    stats["transport_used"] = client.mode
    stats["repec_probe"] = {
        "ideas_root": "HTTP 200 (public HTML, no anti-bot challenge)",
        "repec_archive_data_nberwp": "HTTP 403 Forbidden (skipped, not bypassed)",
        "econpapers": "TLS certificate verify failed on probe; skipped",
        "note": "IDEAS series pages expose titles/authors only; abstracts require per-article fetches (~35k pages) -> not scraped. Crossref public journal API used as sanctioned backfill for the 5 journals.",
    }
    for p in (pq_dir / "nber_papers.parquet", pq_dir / "repec_finance.parquet"):
        if p.exists():
            stats.setdefault("files", {})[p.name] = {"bytes": p.stat().st_size}
    (raw_dir / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"elapsed_s": stats["elapsed_s"], "results": results, "http": client.stats}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Ingest Hugging Face Daily Papers (public API) + probe Papers With Code status.

Outputs (only these paths are written):
  <home>/raw/hf_papers/daily/YYYY-MM-DD.json   raw API payload per day
  <home>/raw/hf_papers/state.json              resume/incremental checkpoint
  <home>/raw/hf_papers/pwc_probe.json          Papers With Code public status probe
  <home>/raw/hf_papers/stats.json              latest verification stats
  <home>/parquet/hf_daily_papers.parquet       normalized table (zstd)

Usage:
  python fetch_hf_papers.py                       # last 60 days, incremental
  python fetch_hf_papers.py --days 60
  python fetch_hf_papers.py --since 2026-10-23
  python fetch_hf_papers.py --days 1              # daily incremental
  python fetch_hf_papers.py --refresh             # refetch all dates in range
  python fetch_hf_papers.py --proxy auto          # auto | none | http://...
  python fetch_hf_papers.py --no-join             # skip DuckDB cross-library join
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except Exception:
        pass

import polars as pl

DEFAULT_HOME = Path(os.environ.get("ALPHALAB_SCHOLAR_HOME", str(Path.home() / "AlphaLab" / "scholar")))
HF_API_BASE = "https://huggingface.co/api/daily_papers"
HF_PAPER_URL = "https://huggingface.co/papers/{arxiv_id}"
PWC_API_URL = "https://paperswithcode.com/api/v1/papers/"
DEFAULT_PROXY = "http://127.0.0.1:7890"
USER_AGENT = "AlphaLab-Scholar/0.1 (HF Daily Papers ingest; mailto:research@alphalab.local)"
SOURCE = "hf_daily_papers"
PER_DAY_LIMIT = 100

COLUMNS = [
    "arxiv_id", "title", "summary", "authors", "published_at", "upvotes",
    "num_comments", "github_repo", "github_stars", "project_page",
    "ai_summary", "ai_keywords", "organization", "url", "source",
]
SCHEMA = {
    "arxiv_id": pl.Utf8,
    "title": pl.Utf8,
    "summary": pl.Utf8,
    "authors": pl.Utf8,
    "published_at": pl.Datetime("us"),
    "upvotes": pl.Int64,
    "num_comments": pl.Int64,
    "github_repo": pl.Utf8,
    "github_stars": pl.Int64,
    "project_page": pl.Utf8,
    "ai_summary": pl.Utf8,
    "ai_keywords": pl.Utf8,
    "organization": pl.Utf8,
    "url": pl.Utf8,
    "source": pl.Utf8,
}

# Keyword groups for the verification report (matched against
# title + summary + ai_summary + ai_keywords, case-insensitive).
KEYWORD_GROUPS: dict[str, list[str]] = {
    "quant": [
        r"\bquant\b", r"\bquantitative (?:finance|trading|investing|investment|research|strategy|strategies)\b",
        r"\bquant(?:itative)? trading\b", r"\balgorithmic trading\b", r"\bhigh[- ]frequency trading\b",
        r"\bbacktest(?:ing)?\b", r"\bportfolio\b", r"\balpha factor(?:s)?\b",
        r"\bfactor model(?:s)?\b", r"\border book(?:s)?\b", r"\bmarket making\b",
        r"\bexecution algorithm(?:s)?\b", r"\bsignal generation\b",
    ],
    "time_series": [
        r"time[\s-]?series", r"\btimeseries\b", r"\bforecast(?:ing|s)?\b",
        r"\bautoregressive\b", r"\bseasonal(?:ity)?\b", r"\btemporal forecasting\b",
        r"\blong-horizon forecasting\b", r"\bstreaming (?:data|prediction)\b",
    ],
    "finance": [
        r"\bfinanc(?:e|ial|ial markets?)\b", r"\bstock(?:s)?\b", r"\bequit(?:y|ies)\b",
        r"\btrading\b", r"\bportfolio\b", r"\binvest(?:ing|ment|ors?)\b", r"\basset pricing\b",
        r"\beconomic(?:s)?\b", r"\beconomy\b", r"\bbanking\b", r"\bcrypto(?:currency)?\b",
        r"\bhedge fund(?:s)?\b", r"\bcredit market(?:s)?\b",
    ],
    "tabular": [
        r"\btabular\b", r"\btables?\b", r"\bspreadsheet(?:s)?\b", r"\bstructured data\b",
        r"\brelational (?:database|data|table)s?\b", r"\bdataframes?\b", r"\bsql\b",
        r"\bschema linking\b", r"\btext-to-sql\b",
    ],
    "risk": [
        r"\bcredit risk\b", r"\brisk management\b", r"\brisk control\b", r"\brisk assessment\b",
        r"\bfraud\b", r"\bdefault prediction\b", r"\bcredit scoring\b", r"\bvolatility\b",
        r"\bvalue at risk\b", r"\bdrawdown\b", r"\bfinancial risk\b", r"\bmarket risk\b",
        r"\bstress testing\b", r"\banomaly detection in (?:finance|transactions?|markets?)\b",
    ],
}


# --------------------------------------------------------------------------- #
# Network layer: route detection + polite rate limit + retry/backoff
# --------------------------------------------------------------------------- #
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D401
        return None


class Http:
    def __init__(self, route: str, proxy_url: str | None, min_interval: float = 0.35):
        self.route = route
        self.proxy_url = proxy_url
        self.min_interval = min_interval
        self._last = 0.0
        if proxy_url:
            handler = urllib.request.ProxyHandler({"http": proxy_url, "https": proxy_url})
        else:
            handler = urllib.request.ProxyHandler({})
        self.opener = urllib.request.build_opener(handler)
        self.no_redirect_opener = urllib.request.build_opener(handler, NoRedirect())

    def _throttle(self) -> None:
        wait = self.min_interval + random.uniform(0.0, 0.1) - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)

    @staticmethod
    def _is_retryable(code: int) -> bool:
        return code == 429 or code == 408 or 500 <= code <= 599

    def request(self, url: str, *, timeout: float = 30.0, max_attempts: int = 5,
                follow_redirects: bool = True) -> tuple[int, dict[str, str], bytes]:
        opener = self.opener if follow_redirects else self.no_redirect_opener
        last_err: Exception | None = None
        for attempt in range(max_attempts):
            self._throttle()
            req = urllib.request.Request(url, headers={
                "User-Agent": USER_AGENT,
                "Accept": "application/json, text/html;q=0.9, */*;q=0.8",
            })
            try:
                with opener.open(req, timeout=timeout) as resp:
                    self._last = time.monotonic()
                    return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()
            except urllib.error.HTTPError as exc:
                self._last = time.monotonic()
                body = b""
                try:
                    body = exc.read()
                except Exception:
                    pass
                if not follow_redirects and exc.code in (301, 302, 303, 307, 308):
                    return exc.code, {k.lower(): v for k, v in exc.headers.items()}, body
                if follow_redirects or exc.code not in (301, 302, 303, 307, 308):
                    if not self._is_retryable(exc.code) or attempt == max_attempts - 1:
                        raise
                if self._is_retryable(exc.code):
                    retry_after = exc.headers.get("Retry-After") if exc.headers else None
                    delay = None
                    if retry_after:
                        try:
                            delay = min(60.0, float(retry_after))
                        except ValueError:
                            delay = None
                    if delay is None:
                        delay = min(30.0, 1.5 * (2 ** attempt)) + random.uniform(0.0, 0.4)
                    print(f"  [retry] HTTP {exc.code} on {url} -> wait {delay:.1f}s "
                          f"(attempt {attempt + 1}/{max_attempts})")
                    time.sleep(delay)
                    last_err = exc
                    continue
                raise
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
                self._last = time.monotonic()
                last_err = exc
                if attempt == max_attempts - 1:
                    raise
                delay = min(30.0, 1.5 * (2 ** attempt)) + random.uniform(0.0, 0.4)
                print(f"  [retry] network error on {url}: {exc} -> wait {delay:.1f}s")
                time.sleep(delay)
        raise RuntimeError(f"request failed after {max_attempts} attempts: {url}: {last_err}")

    def get_json(self, url: str) -> Any:
        _, headers, body = self.request(url, timeout=30.0)
        ctype = headers.get("content-type", "")
        if "json" not in ctype.lower():
            raise RuntimeError(f"expected JSON from {url}, got content-type={ctype!r}")
        return json.loads(body.decode("utf-8"))


def detect_route(proxy_arg: str) -> Http:
    """Probe direct connection vs local proxy, return a working Http client."""
    candidates: list[tuple[str, str | None]] = [("direct", None)]
    if proxy_arg == "auto":
        candidates.append((f"proxy {DEFAULT_PROXY}", DEFAULT_PROXY))
    elif proxy_arg not in ("none", ""):
        candidates = [(f"proxy {proxy_arg}", proxy_arg), ("direct", None)]
        candidates = candidates[:1] if proxy_arg else candidates
    probe_url = "https://huggingface.co/api/daily_papers?limit=1"
    for label, proxy in candidates:
        try:
            h = Http(label, proxy)
            t0 = time.monotonic()
            req = urllib.request.Request(probe_url, headers={"User-Agent": USER_AGENT})
            opener = urllib.request.build_opener(
                urllib.request.ProxyHandler({"http": proxy, "https": proxy}) if proxy
                else urllib.request.ProxyHandler({})
            )
            with opener.open(req, timeout=12) as resp:
                ok = resp.status == 200
            if ok:
                print(f"[net] route={label} ok ({time.monotonic() - t0:.2f}s)")
                return h
        except Exception as exc:
            print(f"[net] route={label} failed: {exc}")
    raise RuntimeError("no reachable route to huggingface.co (tried direct / proxy)")


# --------------------------------------------------------------------------- #
# Papers With Code status probe
# --------------------------------------------------------------------------- #
def probe_paperswithcode(http: Http) -> dict[str, Any]:
    res: dict[str, Any] = {
        "probed_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "url": PWC_API_URL,
        "route": http.route,
        "redirect_chain": [],
    }
    try:
        status, headers, body = http.request(PWC_API_URL, timeout=20.0, max_attempts=2,
                                             follow_redirects=False)
        res["status_code"] = status
        res["location"] = headers.get("location")
        res["content_type"] = headers.get("content-type")
        res["server"] = headers.get("server")
        res["redirect_chain"].append({"url": PWC_API_URL, "status": status,
                                      "location": headers.get("location")})
        current_url = urllib.parse.urljoin(PWC_API_URL, headers.get("location") or "")
        final_status, final_headers, final_body = status, headers, body
        for _ in range(4):
            if final_status not in (301, 302, 303, 307, 308) or not current_url:
                break
            status, headers, body = http.request(current_url, timeout=20.0, max_attempts=2,
                                                 follow_redirects=False)
            res["redirect_chain"].append({"url": current_url, "status": status,
                                          "location": headers.get("location")})
            final_status, final_headers, final_body = status, headers, body
            current_url = urllib.parse.urljoin(current_url, headers.get("location") or "")
            if not headers.get("location"):
                break
        res["final_url"] = res["redirect_chain"][-1]["url"] if res["redirect_chain"] else PWC_API_URL
        res["final_status"] = final_status
        res["final_content_type"] = final_headers.get("content-type")
        final_url_actual = res["final_url"]
        kind = "other"
        if "json" in (final_headers.get("content-type") or "").lower():
            try:
                parsed = json.loads(final_body.decode("utf-8", errors="replace"))
                kind = "json"
                res["json_top_level"] = type(parsed).__name__
                if isinstance(parsed, dict):
                    res["json_keys_preview"] = list(parsed.keys())[:15]
                elif isinstance(parsed, list):
                    res["json_len"] = len(parsed)
            except Exception:
                kind = "invalid_json"
        elif "html" in (final_headers.get("content-type") or "").lower():
            kind = "html"
            m = re.search(r"<title[^>]*>(.*?)</title>", final_body.decode("utf-8", errors="replace"),
                          re.I | re.S)
            if m:
                res["final_title"] = re.sub(r"\s+", " ", m.group(1)).strip()[:160]
        res["response_kind"] = kind
        if int(res["status_code"]) in (301, 302, 303, 307, 308) and "paperswithcode.com" in PWC_API_URL \
                and "huggingface.co" in (res.get("final_url") or ""):
            res["conclusion"] = (
                "legacy Papers With Code API no longer serves JSON; it redirects to Hugging Face "
                "Papers (paperswithcode.com has been folded into Hugging Face), so HF Daily Papers "
                "API is the replacement source"
            )
        elif kind == "json":
            res["conclusion"] = "Papers With Code API still returns JSON"
        else:
            res["conclusion"] = f"unexpected response (status={status}, kind={kind})"
    except Exception as exc:
        res["error"] = repr(exc)
        res["conclusion"] = "probe failed"
    return res


# --------------------------------------------------------------------------- #
# Normalization
# --------------------------------------------------------------------------- #
_ARXIV_RE = re.compile(r"(\d{4}\.\d{4,5}|[a-zA-Z\-]+(?:\.[A-Z]{2})?/\d{7})(v\d+)?$")


def extract_arxiv_id(raw: Any) -> str | None:
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    s = re.sub(r"^https?://(?:www\.)?arxiv\.org/(?:abs|pdf)/", "", s)
    s = re.sub(r"^arxiv:\s*", "", s, flags=re.I)
    s = re.sub(r"\.pdf$", "", s)
    m = _ARXIV_RE.search(s)
    if m:
        return m.group(1)
    # Fallback: strip a trailing version marker from a bare id.
    return re.sub(r"v\d+$", "", s) or None


def parse_dt(value: Any) -> dt.datetime | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        try:
            return dt.datetime.fromtimestamp(float(value), tz=dt.timezone.utc).replace(tzinfo=None)
        except Exception:
            return None
    s = str(value).strip()
    if not s:
        return None
    try:
        d = dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
        if d.tzinfo is not None:
            d = d.astimezone(dt.timezone.utc).replace(tzinfo=None)
        return d
    except Exception:
        return None


def _to_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except Exception:
        return None


def _to_text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        v = value.strip()
        return v or None
    if isinstance(value, (list, tuple)):
        parts = [_to_text(x) for x in value]
        parts = [p for p in parts if p]
        return "; ".join(parts) or None
    if isinstance(value, dict):
        for k in ("fullname", "name", "title", "text"):
            if value.get(k):
                return str(value[k]).strip()
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def normalize_item(item: dict[str, Any], daily_date: str) -> dict[str, Any] | None:
    if not isinstance(item, dict):
        return None
    # The live API wraps the record in {"paper": {...}, "numComments": ...};
    # tolerate a flatter variant where fields live at the top level.
    paper = item.get("paper") if isinstance(item.get("paper"), dict) else item
    raw_id = (paper.get("id") or paper.get("arxivId") or paper.get("arxiv_id")
              or item.get("arxivId") or item.get("id"))
    arxiv_id = extract_arxiv_id(raw_id)
    if not arxiv_id:
        return None

    authors = paper.get("authors")
    if authors is None:
        authors = item.get("authors")

    github_repo = _to_text(paper.get("githubRepo") or paper.get("github_repo")
                           or item.get("githubRepo"))
    github_stars = _to_int(paper.get("githubStars") if "githubStars" in paper
                           else paper.get("github_stars"))
    if github_repo is None:
        github_stars = None

    ai_keywords = paper.get("ai_keywords") if "ai_keywords" in paper else paper.get("aiKeywords")
    if ai_keywords is None:
        ai_keywords = item.get("ai_keywords")
    if isinstance(ai_keywords, str) and ai_keywords.strip().startswith("["):
        try:
            ai_keywords = json.loads(ai_keywords)
        except Exception:
            pass

    org = paper.get("organization") if paper.get("organization") is not None else item.get("organization")
    summary = paper.get("summary") if paper.get("summary") is not None else item.get("summary")
    title = paper.get("title") if paper.get("title") is not None else item.get("title")
    published = paper.get("publishedAt") or paper.get("published_at") or item.get("publishedAt")
    ai_summary = _to_text(paper.get("ai_summary") if paper.get("ai_summary") is not None
                          else item.get("ai_summary"))

    return {
        "arxiv_id": arxiv_id,
        "title": _to_text(title),
        "summary": _to_text(summary),
        "authors": _to_text(authors),
        "published_at": parse_dt(published),
        "upvotes": _to_int(paper.get("upvotes")) or 0,
        "num_comments": _to_int(item.get("numComments")
                                if item.get("numComments") is not None else paper.get("numComments")) or 0,
        "github_repo": github_repo,
        "github_stars": github_stars,
        "project_page": _to_text(paper.get("projectPage") or paper.get("project_page")
                                 or item.get("projectPage")),
        "ai_summary": ai_summary,
        "ai_keywords": _to_text(ai_keywords),
        "organization": _to_text(org),
        "url": HF_PAPER_URL.format(arxiv_id=arxiv_id),
        "source": SOURCE,
        "_daily_date": daily_date,
    }


# --------------------------------------------------------------------------- #
# Fetch + checkpoint
# --------------------------------------------------------------------------- #
def date_range(start: dt.date, end: dt.date) -> list[str]:
    out = []
    cur = start
    while cur <= end:
        out.append(cur.isoformat())
        cur += dt.timedelta(days=1)
    return out


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_state(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"version": 1, "source": HF_API_BASE, "days": {}}
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(state.get("days"), dict):
            state["days"] = {}
        return state
    except Exception:
        return {"version": 1, "source": HF_API_BASE, "days": {}}


def valid_day_file(path: Path) -> bool:
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        return isinstance(d, list)
    except Exception:
        return False


def fetch_days(http: Http, dates: list[str], daily_dir: Path, state: dict[str, Any],
               state_path: Path, refresh: bool, refresh_recent: int,
               today: dt.date) -> dict[str, Any]:
    state_days = state.setdefault("days", {})
    recent_cutoff = (today - dt.timedelta(days=max(refresh_recent, 1) - 1)).isoformat()
    stats = {"dates_requested": len(dates), "dates_fetched": 0, "dates_skipped": 0,
             "dates_failed": [], "requests": 0, "items_received": 0, "fetch_seconds": 0.0}
    t_start = time.monotonic()
    for i, day in enumerate(dates, 1):
        path = daily_dir / f"{day}.json"
        cached = valid_day_file(path) and (day in state_days or path.exists())
        force = refresh or (day >= recent_cutoff)
        if cached and not force:
            stats["dates_skipped"] += 1
            if day not in state_days:
                try:
                    cnt = len(json.loads(path.read_text(encoding="utf-8")))
                except Exception:
                    cnt = 0
                state_days[day] = {"count": cnt, "fetched_at": dt.datetime.fromtimestamp(
                    path.stat().st_mtime, tz=dt.timezone.utc).isoformat(), "url": f"{HF_API_BASE}?date={day}"}
            continue
        url = f"{HF_API_BASE}?date={day}&limit={PER_DAY_LIMIT}"
        try:
            data = http.get_json(url)
            stats["requests"] += 1
            if isinstance(data, dict) and isinstance(data.get("papers"), list):
                data = data["papers"]
            if not isinstance(data, list):
                raise RuntimeError(f"unexpected payload type {type(data).__name__}")
            if len(data) >= PER_DAY_LIMIT:
                print(f"  [warn] {day}: hit per-day limit {PER_DAY_LIMIT}; response may be truncated")
            atomic_write_bytes(path, json.dumps(data, ensure_ascii=False).encode("utf-8"))
            state_days[day] = {
                "count": len(data),
                "fetched_at": dt.datetime.now(dt.timezone.utc).isoformat(),
                "url": f"{HF_API_BASE}?date={day}&limit={PER_DAY_LIMIT}",
            }
            stats["dates_fetched"] += 1
            stats["items_received"] += len(data)
            if i % 10 == 0 or i == len(dates):
                print(f"  [{i}/{len(dates)}] {day}: {len(data)} papers "
                      f"(fetched={stats['dates_fetched']}, skipped={stats['dates_skipped']})")
        except Exception as exc:
            stats["dates_failed"].append({"date": day, "error": repr(exc)})
            print(f"  [error] {day}: {exc}")
    stats["fetch_seconds"] = time.monotonic() - t_start
    state["version"] = 1
    state["source"] = HF_API_BASE
    state["updated_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
    state["last_range"] = {"start": dates[0] if dates else None, "end": dates[-1] if dates else None}
    state["parquet"] = str(DEFAULT_HOME / "parquet" / "hf_daily_papers.parquet")
    atomic_write_bytes(state_path, json.dumps(state, ensure_ascii=False, indent=2).encode("utf-8"))
    return stats


def load_raw_rows(daily_dir: Path) -> tuple[list[dict[str, Any]], list[str]]:
    rows: list[dict[str, Any]] = []
    days: list[str] = []
    if not daily_dir.exists():
        return rows, days
    for path in sorted(daily_dir.glob("*.json")):
        day = path.stem
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, list):
            continue
        if data:
            days.append(day)
        for item in data:
            rec = normalize_item(item, day)
            if rec:
                rows.append(rec)
    return rows, days


def build_dataframe(rows: list[dict[str, Any]]) -> tuple[pl.DataFrame, dict[str, Any]]:
    # Dedupe by arxiv_id: prefer the snapshot with the most upvotes, then the
    # latest daily listing date.
    best: dict[str, dict[str, Any]] = {}
    for r in rows:
        key = r["arxiv_id"]
        prev = best.get(key)
        if prev is None:
            best[key] = r
            continue
        cur_rank = (r.get("upvotes") or 0, r.get("_daily_date") or "")
        prev_rank = (prev.get("upvotes") or 0, prev.get("_daily_date") or "")
        if cur_rank > prev_rank:
            best[key] = r
    deduped = sorted(best.values(), key=lambda r: (r.get("upvotes") or 0, r["arxiv_id"]), reverse=True)
    daily_dates = sorted({r["_daily_date"] for r in rows if r.get("_daily_date")})
    duplicate_rows = len(rows) - len(deduped)
    if not deduped:
        df = pl.DataFrame({c: [] for c in COLUMNS}, schema=SCHEMA)
    else:
        df = pl.DataFrame([{c: r.get(c) for c in COLUMNS} for r in deduped], schema=SCHEMA)
    meta = {
        "raw_rows": len(rows),
        "unique_papers": len(deduped),
        "duplicates_removed": duplicate_rows,
        "daily_dates_present": daily_dates,
        "daily_date_min": daily_dates[0] if daily_dates else None,
        "daily_date_max": daily_dates[-1] if daily_dates else None,
        "daily_dates_count": len(daily_dates),
    }
    return df, meta


def write_parquet(df: pl.DataFrame, path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    df.write_parquet(tmp, compression="zstd", statistics=True)
    os.replace(tmp, path)
    return path.stat().st_size


# --------------------------------------------------------------------------- #
# Verification
# --------------------------------------------------------------------------- #
def _keyword_patterns() -> dict[str, re.Pattern[str]]:
    return {name: re.compile("|".join(pat), re.I) for name, pat in KEYWORD_GROUPS.items()}


def _text_haystack(row: dict[str, Any]) -> str:
    return " \n ".join(str(row.get(k) or "") for k in ("title", "summary", "ai_summary", "ai_keywords"))


def verify(df: pl.DataFrame, meta: dict[str, Any], raw_rows: list[dict[str, Any]],
           parquet_path: Path, file_bytes: int, home: Path) -> dict[str, Any]:
    rows = df.to_dicts()
    total = len(rows)
    with_repo = [r for r in rows if r.get("github_repo")]
    with_page = [r for r in rows if r.get("project_page")]
    with_ai = [r for r in rows if r.get("ai_summary")]
    pub_dates = sorted(str(r["published_at"])[:10] for r in rows if r.get("published_at"))
    top10 = sorted(rows, key=lambda r: (r.get("upvotes") or 0, r.get("github_stars") or 0), reverse=True)[:10]
    patterns = _keyword_patterns()
    kw_counts: dict[str, int] = {}
    for name, pat in patterns.items():
        kw_counts[name] = sum(1 for r in rows if pat.search(_text_haystack(r)))
    kv_counts = {name: sum(1 for r in rows if pat.search(str(r.get("ai_keywords") or "")))
                 for name, pat in patterns.items()}

    result: dict[str, Any] = {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "parquet_path": str(parquet_path),
        "file_bytes": file_bytes,
        **meta,
        "date_range_daily": [meta.get("daily_date_min"), meta.get("daily_date_max")],
        "date_range_published_at": [pub_dates[0] if pub_dates else None,
                                    pub_dates[-1] if pub_dates else None],
        "github_repo_count": len(with_repo),
        "github_repo_ratio": round(len(with_repo) / total, 4) if total else 0.0,
        "github_stars_count": sum(1 for r in rows if r.get("github_stars") is not None),
        "project_page_count": len(with_page),
        "ai_summary_count": len(with_ai),
        "total_upvotes": sum(r.get("upvotes") or 0 for r in rows),
        "top10_upvotes": [
            {"arxiv_id": r["arxiv_id"], "upvotes": r["upvotes"], "github_repo": r.get("github_repo"),
             "github_stars": r.get("github_stars"), "title": r.get("title"),
             "published_at": str(r.get("published_at"))[:10] if r.get("published_at") else None}
            for r in top10
        ],
        "keyword_groups": {k: {"patterns": v} for k, v in KEYWORD_GROUPS.items()},
        "keyword_hits": kw_counts,
        "keyword_hits_ai_keywords_only": kv_counts,
    }
    return result


def duckdb_join(df: pl.DataFrame, parquet_path: Path, home: Path, sample_n: int = 5) -> dict[str, Any]:
    out: dict[str, Any] = {"performed": False}
    try:
        import duckdb
    except Exception as exc:
        out["error"] = f"duckdb unavailable: {exc!r}"
        return out
    papers_pq = home / "parquet" / "papers.parquet"
    snapshot_pq = home / "parquet" / "snapshot.parquet"
    if not papers_pq.exists() and not snapshot_pq.exists():
        out["error"] = "local papers.parquet / snapshot.parquet not found"
        return out
    con = duckdb.connect()
    con.execute("PRAGMA threads=4")
    con.execute("PRAGMA memory_limit='4GB'")
    hf_pq = str(parquet_path).replace("\\", "/")
    con.execute(f"CREATE VIEW hf AS SELECT * FROM read_parquet('{hf_pq}')")
    res: dict[str, Any] = {"performed": True, "databases": {}}
    matched: dict[str, set[str]] = {}
    for name, path in (("papers", papers_pq), ("snapshot", snapshot_pq)):
        if not path.exists():
            res["databases"][name] = {"exists": False}
            continue
        p = str(path).replace("\\", "/")
        t0 = time.monotonic()
        try:
            total_db = con.execute(f"SELECT count(*) FROM read_parquet('{p}')").fetchone()[0]
            # Probe the id format once so versioned snapshot ids still join.
            sample_ids = [r[0] for r in con.execute(
                f"SELECT DISTINCT id FROM read_parquet('{p}') "
                f"WHERE id IN (SELECT arxiv_id FROM hf) LIMIT 3").fetchall()]
            if sample_ids:
                id_expr = "id"
            else:
                id_expr = "regexp_replace(id, 'v[0-9]+$', '')"
                sample_ids = [r[0] for r in con.execute(
                    f"SELECT DISTINCT {id_expr} AS id FROM read_parquet('{p}') "
                    f"WHERE {id_expr} IN (SELECT arxiv_id FROM hf) LIMIT 3").fetchall()]
            matched_ids = [r[0] for r in con.execute(
                f"SELECT DISTINCT h.arxiv_id FROM hf h SEMI JOIN "
                f"(SELECT DISTINCT {id_expr} AS id FROM read_parquet('{p}')) d "
                f"ON h.arxiv_id = d.id").fetchall()]
            matched[name] = set(matched_ids)
            res["databases"][name] = {
                "exists": True, "rows": int(total_db), "matched": len(matched_ids),
                "hit_rate_vs_hf": round(len(matched_ids) / max(len(df), 1), 4),
                "join_id_expr": id_expr, "seconds": round(time.monotonic() - t0, 2),
                "sample_matched_ids": sample_ids,
            }
        except Exception as exc:
            res["databases"][name] = {"exists": True, "error": repr(exc)}
    union_ids = set().union(*matched.values()) if matched else set()
    res["matched_any"] = len(union_ids)
    res["matched_papers_and_snapshot"] = len(matched.get("papers", set()) & matched.get("snapshot", set()))
    res["hit_rate_papers"] = res["databases"].get("papers", {}).get("hit_rate_vs_hf")
    res["hit_rate_snapshot"] = res["databases"].get("snapshot", {}).get("hit_rate_vs_hf")

    # Cross-library samples: high upvotes + GitHub repo, matched in local DBs.
    rows = df.to_dicts()
    cand = [r for r in rows if r.get("github_repo") and r["arxiv_id"] in union_ids]
    cand.sort(key=lambda r: (r.get("upvotes") or 0, r.get("github_stars") or 0), reverse=True)
    samples = []
    for r in cand[:sample_n]:
        s = {"arxiv_id": r["arxiv_id"], "upvotes": r["upvotes"], "github_repo": r["github_repo"],
             "github_stars": r.get("github_stars"), "title": r.get("title"),
             "in_papers": r["arxiv_id"] in matched.get("papers", set()),
             "in_snapshot": r["arxiv_id"] in matched.get("snapshot", set())}
        if path := (papers_pq if papers_pq.exists() else None):
            try:
                q = con.execute(
                    "SELECT title, categories, track FROM read_parquet(?) WHERE id = ? LIMIT 1",
                    [str(path).replace("\\", "/"), r["arxiv_id"]]).fetchone()
                if q:
                    s["papers_title"] = q[0]
                    s["papers_categories"] = q[1]
                    s["papers_track"] = q[2]
            except Exception:
                pass
        if snapshot_pq.exists():
            try:
                q = con.execute(
                    "SELECT title, primary_cat, source FROM read_parquet(?) WHERE id = ? LIMIT 1",
                    [str(snapshot_pq).replace("\\", "/"), r["arxiv_id"]]).fetchone()
                if q:
                    s["snapshot_title"] = q[0]
                    s["snapshot_primary_cat"] = q[1]
                    s["snapshot_source"] = q[2]
            except Exception:
                pass
        samples.append(s)
    res["samples_high_upvotes_with_code"] = samples
    return res


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def print_report(stats: dict[str, Any], pwc: dict[str, Any], df: pl.DataFrame,
                 meta: dict[str, Any], file_bytes: int, parquet_path: Path,
                 join: dict[str, Any], elapsed_total: float) -> None:
    total = meta["unique_papers"]
    gh = stats.get("github_repo_count", 0)
    gh_pct = (100.0 * gh / total) if total else 0.0
    print("\n================ HF Daily Papers summary ================")
    print(f"total_unique_papers : {total}")
    print(f"daily_date_range    : {meta.get('daily_date_min')} .. {meta.get('daily_date_max')} "
          f"({meta.get('daily_dates_count')} days with papers)")
    print(f"published_at_range  : {stats.get('date_range_published_at')}")
    print(f"github_repo         : {gh}/{total} ({gh_pct:.1f}%)")
    print(f"project_page        : {stats.get('project_page_count')}/{total}")
    print(f"ai_summary present  : {stats.get('ai_summary_count')}/{total}")
    print(f"parquet             : {parquet_path} ({file_bytes:,} bytes, {file_bytes / 1024:.1f} KiB)")
    fetch = stats.get("fetch", {})
    print(f"fetch_time          : {fetch.get('fetch_seconds', 0):.2f}s "
          f"(dates fetched={fetch.get('dates_fetched')}, skipped={fetch.get('dates_skipped')}, "
          f"failed={len(fetch.get('dates_failed', []))}, requests={fetch.get('requests')}, "
          f"total_run={elapsed_total:.2f}s)")
    print("\nTop 10 by upvotes:")
    for i, r in enumerate(stats.get("top10_upvotes", []), 1):
        code = r.get("github_repo") or "-"
        print(f"{i:2d}. [{r['upvotes']:>4} up] {r['arxiv_id']} | code={'yes' if r.get('github_repo') else 'no':3s} "
              f"| stars={r.get('github_stars')} | {r.get('title')}")
        if r.get("github_repo"):
            print(f"      {r['github_repo']}")
    print("\nKeyword hits (title+summary+ai_summary+ai_keywords):")
    for k, v in stats.get("keyword_hits", {}).items():
        print(f"  {k:12s}: {v}  (ai_keywords only: {stats.get('keyword_hits_ai_keywords_only', {}).get(k, 0)})")
    print("\nPapers With Code probe:")
    print(f"  status={pwc.get('status_code')} location={pwc.get('location')} "
          f"-> final={pwc.get('final_url')} (status={pwc.get('final_status')}, "
          f"content={pwc.get('final_content_type')}, kind={pwc.get('response_kind')})")
    print(f"  conclusion: {pwc.get('conclusion')}")
    if join.get("performed"):
        print("\nDuckDB cross-library join (on arxiv_id = id):")
        for name in ("papers", "snapshot"):
            d = join.get("databases", {}).get(name, {})
            if d.get("exists"):
                print(f"  {name:8s}: rows={d.get('rows')} matched={d.get('matched')} "
                      f"hit_rate={d.get('hit_rate_vs_hf')} ({d.get('seconds')}s)"
                      + (f" ERROR={d.get('error')}" if d.get("error") else ""))
        print(f"  matched any={join.get('matched_any')}, both={join.get('matched_papers_and_snapshot')}")
        for s in join.get("samples_high_upvotes_with_code", []):
            print(f"  sample: {s['arxiv_id']} up={s['upvotes']} stars={s.get('github_stars')} "
                  f"papers={s['in_papers']} snapshot={s['in_snapshot']} "
                  f"| {s['github_repo']} | {s['title']}")
    elif join.get("error"):
        print(f"\nDuckDB join skipped: {join['error']}")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fetch Hugging Face Daily Papers into parquet.")
    p.add_argument("--days", type=int, default=60, help="lookback window in days (default 60)")
    p.add_argument("--since", type=str, default=None, help="start date YYYY-MM-DD (overrides --days)")
    p.add_argument("--until", type=str, default=None, help="end date YYYY-MM-DD (default today)")
    p.add_argument("--home", type=str, default=str(DEFAULT_HOME), help="scholar home directory")
    p.add_argument("--proxy", type=str, default="auto",
                   help="auto (direct then local 7890 proxy) | none | explicit proxy URL")
    p.add_argument("--refresh", action="store_true", help="refetch every date in range")
    p.add_argument("--refresh-recent", type=int, default=1,
                   help="always refetch the most recent N days even if cached (default 1 = today)")
    p.add_argument("--no-join", action="store_true", help="skip DuckDB cross-library join")
    p.add_argument("--no-pwc-probe", action="store_true", help="skip Papers With Code status probe")
    p.add_argument("--sample-n", type=int, default=5, help="cross-library sample count")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t_all = time.monotonic()
    home = Path(args.home)
    raw_dir = home / "raw" / "hf_papers"
    daily_dir = raw_dir / "daily"
    state_path = raw_dir / "state.json"
    pwc_path = raw_dir / "pwc_probe.json"
    stats_path = raw_dir / "stats.json"
    parquet_path = home / "parquet" / "hf_daily_papers.parquet"
    daily_dir.mkdir(parents=True, exist_ok=True)

    today = dt.date.today()
    end = dt.date.fromisoformat(args.until) if args.until else today
    if args.since:
        start = dt.date.fromisoformat(args.since)
    else:
        if args.days < 1:
            raise SystemExit("--days must be >= 1")
        start = end - dt.timedelta(days=args.days - 1)
    if start > end:
        raise SystemExit(f"invalid range: start {start} > end {end}")
    if (end - start).days > 3660:
        raise SystemExit("date range too large (> 3660 days)")
    dates = date_range(start, end)
    print(f"[plan] range {start} .. {end} ({len(dates)} calendar days), today={today}")

    http = detect_route(args.proxy)

    # 1) Papers With Code public status probe (lightweight).
    pwc: dict[str, Any] = {}
    if args.no_pwc_probe and pwc_path.exists():
        try:
            pwc = json.loads(pwc_path.read_text(encoding="utf-8"))
        except Exception:
            pwc = {}
    else:
        pwc = probe_paperswithcode(http)
        atomic_write_bytes(pwc_path, json.dumps(pwc, ensure_ascii=False, indent=2).encode("utf-8"))
    print(f"[pwc] status={pwc.get('status_code')} location={pwc.get('location')} "
          f"final={pwc.get('final_url')} kind={pwc.get('response_kind')}")

    # 2) Fetch day by day with checkpoint/resume.
    state = load_state(state_path)
    fetch_stats = fetch_days(http, dates, daily_dir, state, state_path,
                             refresh=args.refresh, refresh_recent=args.refresh_recent,
                             today=today)
    state["parquet"] = str(parquet_path)

    # 3) Normalize all cached raw days, dedupe, write parquet.
    raw_rows, raw_days = load_raw_rows(daily_dir)
    df, meta = build_dataframe(raw_rows)
    file_bytes = write_parquet(df, parquet_path)
    print(f"[parquet] {meta['unique_papers']} unique papers "
          f"(raw={meta['raw_rows']}, dup_removed={meta['duplicates_removed']}), "
          f"{file_bytes:,} bytes -> {parquet_path}")

    # 4) Verify + cross-library join.
    stats = verify(df, meta, raw_rows, parquet_path, file_bytes, home)
    stats["fetch"] = fetch_stats
    join: dict[str, Any] = {"performed": False}
    if not args.no_join:
        print("[join] DuckDB joining with local papers.parquet / snapshot.parquet ...")
        join = duckdb_join(df, parquet_path, home, sample_n=args.sample_n)
    stats["duckdb_join"] = join
    stats["pwc_probe"] = pwc
    stats["elapsed_seconds"] = round(time.monotonic() - t_all, 2)
    atomic_write_bytes(stats_path, json.dumps(stats, ensure_ascii=False, indent=2, default=str).encode("utf-8"))

    print_report(stats, pwc, df, meta, file_bytes, parquet_path, join, stats["elapsed_seconds"])
    if fetch_stats["dates_failed"]:
        print(f"\n[incomplete] {len(fetch_stats['dates_failed'])} date(s) failed: "
              f"{[f['date'] for f in fetch_stats['dates_failed']]}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

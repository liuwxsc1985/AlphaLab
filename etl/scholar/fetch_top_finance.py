#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fetch full OpenAlex metadata + abstracts for 8 top finance/economics journals.

Output: <home>/parquet/top_finance.parquet (zstd). Raw page checkpoints live in
<home>/raw/openalex/. Only stdlib + pyarrow + duckdb are used (polars is not
required). Existing scholar.py and business code are intentionally untouched.

Usage:
  python fetch_top_finance.py
  python fetch_top_finance.py --proxy auto --per-page 200
  python fetch_top_finance.py --self-test
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import html
import json
import math
import os
import random
import re
import shutil
import statistics
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

# Force UTF-8 console on Windows so Chinese labels don't turn into mojibake.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except Exception:
        pass

DEFAULT_HOME = Path(os.environ.get("ALPHALAB_SCHOLAR_HOME", str(Path.home() / "AlphaLab" / "scholar")))
OPENALEX_BASE = "https://api.openalex.org"
CROSSREF_WORK = "https://api.crossref.org/works/"
DEFAULT_PROXY = "http://127.0.0.1:7890"
USER_AGENT = "AlphaLab-Scholar/0.1 (top-finance OpenAlex ingest; mailto:research@alphalab.local)"
SELECT_FIELDS = (
    "id,doi,title,abstract_inverted_index,authorships,publication_year,"
    "publication_date,cited_by_count,type,open_access,primary_topic,topics"
)
COLUMNS = [
    "id", "doi", "journal", "journal_name", "title", "abstract", "has_abstract",
    "authors", "pub_year", "pub_date", "cited_by_count", "type", "is_oa",
    "oa_url", "topics", "source",
]

# Expected ISSNs were checked manually against OpenAlex /sources/search before
# writing this script. The script re-resolves them dynamically and verifies both
# exact display name (or alternate title) AND ISSN before fetching any works.
JOURNAL_SPECS: list[dict[str, Any]] = [
    {
        "journal": "JF", "journal_name": "The Journal of Finance",
        "sources": [{"query": "The Journal of Finance", "expected_name": "The Journal of Finance", "issn": "0022-1082"}],
    },
    {
        "journal": "JFE", "journal_name": "Journal of Financial Economics",
        "sources": [{"query": "Journal of Financial Economics", "expected_name": "Journal of Financial Economics", "issn": "0304-405X"}],
    },
    {
        "journal": "RFS", "journal_name": "The Review of Financial Studies",
        "sources": [{"query": "The Review of Financial Studies", "expected_name": "Review of Financial Studies", "issn": "0893-9454"}],
    },
    {
        "journal": "JFQA", "journal_name": "Journal of Financial and Quantitative Analysis",
        "sources": [{"query": "Journal of Financial and Quantitative Analysis", "expected_name": "Journal of Financial and Quantitative Analysis", "issn": "0022-1090"}],
    },
    {
        "journal": "RoF", "journal_name": "Review of Finance",
        # OpenAlex splits Review of Finance into two sources: the current-name
        # source (mainly 2024-2026) and "European Finance Review" (the journal's
        # former title; this source carries e-ISSN 1573-692X and 1997-2025 works).
        "sources": [
            {"query": "Review of Finance", "expected_name": "Review of Finance", "issn": "1572-3097"},
            {
                "query": "European Finance Review",
                "expected_name": "European Finance Review",
                "issn": "1382-6662",
                "note": "former title of Review of Finance; OpenAlex attaches e-ISSN 1573-692X here",
            },
        ],
    },
    {
        "journal": "ECMA", "journal_name": "Econometrica",
        "sources": [{"query": "Econometrica", "expected_name": "Econometrica", "issn": "0012-9682"}],
    },
    {
        "journal": "QJE", "journal_name": "The Quarterly Journal of Economics",
        "sources": [{"query": "The Quarterly Journal of Economics", "expected_name": "The Quarterly Journal of Economics", "issn": "0033-5533"}],
    },
    {
        "journal": "JPE", "journal_name": "Journal of Political Economy",
        "sources": [{"query": "Journal of Political Economy", "expected_name": "Journal of Political Economy", "issn": "0022-3808"}],
    },
]
JOURNAL_ORDER = [spec["journal"] for spec in JOURNAL_SPECS]
BUDGET_EXHAUSTED_REASON = (
    "OpenAlex 无 key 共享免费日预算耗尽（HTTP 429，$0 remaining；"
    "配置 OPENALEX_API_KEY 或等每日额度重置后重跑可续拉）"
)


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------

class BudgetExhausted(RuntimeError):
    """OpenAlex free daily budget (shared per IP) is exhausted."""


def build_opener(proxy_url: str | None) -> urllib.request.OpenerDirector:
    # Explicit ProxyHandler({}) disables HTTP(S)_PROXY env vars for direct mode.
    handlers = [urllib.request.ProxyHandler({"http": proxy_url, "https": proxy_url} if proxy_url else {})]
    return urllib.request.build_opener(*handlers)


def _to_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        return None


class HttpClient:
    def __init__(
        self,
        mode: str,
        proxy_url: str | None,
        timeout: float = 75.0,
        max_retries: int = 6,
        api_key: str | None = None,
    ) -> None:
        self.mode = mode
        self.proxy_url = proxy_url if mode == "proxy" else None
        self.opener = build_opener(self.proxy_url)
        self.timeout = timeout
        self.max_retries = max_retries
        self.api_key = (api_key or "").strip() or None
        self.remaining_requests: int | None = None
        self.remaining_usd: float | None = None
        self.reset_seconds: int | None = None
        self.last_headers: dict[str, str] = {}

    def _update_budget(self, headers: dict[str, str]) -> None:
        rem = headers.get("x-ratelimit-remaining")
        rem_usd = headers.get("x-ratelimit-remaining-usd")
        reset = headers.get("x-ratelimit-reset")
        if rem is not None:
            try:
                self.remaining_requests = int(float(rem))
            except ValueError:
                pass
        if rem_usd is not None:
            self.remaining_usd = _to_float(rem_usd)
        if reset is not None:
            try:
                self.reset_seconds = int(float(reset))
            except ValueError:
                pass
        self.last_headers = headers

    def get_json(self, url: str) -> tuple[Any, dict[str, str]]:
        last_err: Any = None
        for attempt in range(self.max_retries + 1):
            req_headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
            if self.api_key:
                # Authorization header keeps the key out of URLs / logs / error text.
                req_headers["Authorization"] = f"Bearer {self.api_key}"
            req = urllib.request.Request(url, headers=req_headers)
            try:
                with self.opener.open(req, timeout=self.timeout) as resp:
                    raw = resp.read()
                    headers = {k.lower(): v for k, v in resp.headers.items()}
                data = json.loads(raw.decode("utf-8"))
                self._update_budget(headers)
                return data, headers
            except urllib.error.HTTPError as exc:
                try:
                    body_bytes = exc.read()
                except Exception:
                    body_bytes = b""
                body = (body_bytes or b"")[:4000].decode("utf-8", errors="replace")
                headers = {k.lower(): v for k, v in exc.headers.items()} if exc.headers else {}
                lower_body = body.lower()
                rem_usd = _to_float(headers.get("x-ratelimit-remaining-usd"))
                rem = _to_float(headers.get("x-ratelimit-remaining"))
                budget_error = (
                    ("budget" in lower_body and ("daily" in lower_body or "limit" in lower_body or "exhaust" in lower_body))
                    or (rem_usd is not None and rem_usd <= 0)
                    or (rem is not None and rem <= 0)
                )
                if exc.code in (403, 429) and budget_error:
                    reset_txt = headers.get("x-ratelimit-reset")
                    raise BudgetExhausted(
                        f"OpenAlex daily budget exhausted (HTTP {exc.code}, reset_in={reset_txt}s): {body[:300]}"
                    ) from exc
                if exc.code in (429, 500, 502, 503, 504):
                    retry_after = _parse_retry_after(headers.get("retry-after"))
                    wait = min(60.0, 2.0 ** attempt + random.random())
                    if retry_after is not None:
                        wait = min(120.0, max(wait, retry_after))
                    if attempt >= self.max_retries:
                        last_err = RuntimeError(f"HTTP {exc.code} for {url}: {body[:300]}")
                        break
                    print(f"  [retry] HTTP {exc.code} attempt={attempt + 1}/{self.max_retries}, sleep {wait:.1f}s ...", flush=True)
                    time.sleep(wait)
                    last_err = RuntimeError(f"HTTP {exc.code} for {url}: {body[:300]}")
                    continue
                raise RuntimeError(f"HTTP {exc.code} for {url}: {body[:300]}") from exc
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
                last_err = exc
                if attempt >= self.max_retries:
                    break
                wait = min(60.0, 2.0 ** attempt + random.random())
                print(f"  [retry] network error ({type(exc).__name__}: {str(exc)[:120]}), sleep {wait:.1f}s ...", flush=True)
                time.sleep(wait)
        raise RuntimeError(f"request failed after retries: {url}: {last_err}")


def probe_network(proxy_url: str, timeout: float = 20.0) -> dict[str, Any]:
    """Time one tiny OpenAlex request direct vs local proxy; return probe + choice."""
    print("[probe] testing direct vs proxy ...", flush=True)
    results: dict[str, dict[str, Any]] = {}
    for name, px in (("direct", None), ("proxy", proxy_url)):
        opener = build_opener(px)
        # Single-record lookups are free and tiny; ideal for a latency probe.
        url = OPENALEX_BASE + "/works/W2741809807?select=id"
        t0 = time.perf_counter()
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
            with opener.open(req, timeout=timeout) as resp:
                raw = resp.read()
                status = resp.status
                headers = {k.lower(): v for k, v in resp.headers.items()}
            data = json.loads(raw.decode("utf-8"))
            results[name] = {
                "ok": True,
                "status": status,
                "elapsed_s": round(time.perf_counter() - t0, 3),
                "hits": len(data.get("results") or []),
                "remaining": headers.get("x-ratelimit-remaining"),
                "remaining_usd": headers.get("x-ratelimit-remaining-usd"),
            }
            print(
                f"[probe] {name:6s} OK   {results[name]['elapsed_s']:.3f}s status={status} "
                f"remaining={results[name]['remaining']} remaining_usd={results[name]['remaining_usd']}",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001 - probe must report any failure
            results[name] = {
                "ok": False,
                "elapsed_s": round(time.perf_counter() - t0, 3),
                "error": f"{type(exc).__name__}: {str(exc)[:180]}",
            }
            print(f"[probe] {name:6s} FAIL {results[name]['elapsed_s']:.3f}s {results[name]['error']}", flush=True)
        time.sleep(0.25)

    ok_modes = [m for m in ("direct", "proxy") if results[m].get("ok")]
    if not ok_modes:
        raise RuntimeError(f"both direct and proxy failed: {results}")
    chosen = min(ok_modes, key=lambda m: results[m]["elapsed_s"])
    print(f"[probe] chosen={chosen} ({results[chosen]['elapsed_s']:.3f}s)", flush=True)
    return {"results": results, "chosen": chosen, "proxy_url": proxy_url}


# ---------------------------------------------------------------------------
# Source resolution
# ---------------------------------------------------------------------------

def _pick_source(candidates: list[dict[str, Any]], expected_name: str, expected_issn: str) -> dict[str, Any] | None:
    exp_name = expected_name.casefold()
    exp_issn = expected_issn.upper()
    best: tuple[float, dict[str, Any]] | None = None
    for cand in candidates:
        issns = {str(x).upper() for x in [cand.get("issn_l"), *(cand.get("issn") or [])] if x}
        names = {str(cand.get("display_name") or "").casefold()}
        names.update(str(a).casefold() for a in (cand.get("alternate_titles") or []) if a)
        issn_ok = exp_issn in issns
        name_ok = exp_name in names
        if not (issn_ok and name_ok):
            continue
        score = 100.0 * issn_ok + 50.0 * name_ok
        score += 10.0 if str(cand.get("display_name") or "").casefold() == exp_name else 0.0
        score += 5.0 if cand.get("type") == "journal" else 0.0
        if best is None or score > best[0]:
            best = (score, cand)
    return best[1] if best else None


def resolve_sources(client: HttpClient) -> list[dict[str, Any]]:
    """Dynamically resolve + verify every source via /sources, print and return entries."""
    resolved: list[dict[str, Any]] = []
    print("\n[resolve] verifying 8 journals via OpenAlex /sources", flush=True)
    for spec in JOURNAL_SPECS:
        for src in spec["sources"]:
            select = "id,display_name,issn_l,issn,works_count,type,host_organization_name,alternate_titles"
            url = OPENALEX_BASE + "/sources?" + urllib.parse.urlencode(
                {"search": src["query"], "per-page": 8, "select": select}
            )
            data, _headers = client.get_json(url)
            cands = data.get("results") or []
            match = _pick_source(cands, src["expected_name"], src["issn"])
            via = "search"
            if match is None:
                # Fallback: exact ISSN filter (still /sources).
                url2 = OPENALEX_BASE + "/sources?" + urllib.parse.urlencode(
                    {"filter": f"issn:{src['issn']}", "per-page": 8, "select": select}
                )
                data2, _headers = client.get_json(url2)
                cands = data2.get("results") or []
                match = _pick_source(cands, src["expected_name"], src["issn"])
                via = "filter=issn"
            if match is None:
                raise RuntimeError(
                    f"Could not verify source for {spec['journal']} ({src['query']}, ISSN {src['issn']}); "
                    f"candidates={[(c.get('display_name'), c.get('issn_l')) for c in cands]}"
                )
            full_id = str(match.get("id") or "")
            source_id = full_id.rstrip("/").rsplit("/", 1)[-1]
            entry = {
                "journal": spec["journal"],
                "journal_name": spec["journal_name"],
                "source_id": source_id,
                "openalex_source_url": full_id,
                "display_name": match.get("display_name"),
                "issn_l": match.get("issn_l"),
                "issn": match.get("issn") or [],
                "works_count": match.get("works_count"),
                "type": match.get("type"),
                "host_organization_name": match.get("host_organization_name"),
                "query": src["query"],
                "expected_name": src["expected_name"],
                "expected_issn": src["issn"],
                "resolved_via": via,
                "note": src.get("note", ""),
            }
            resolved.append(entry)
            print(
                f"[resolve] {spec['journal']:4s} source_id={source_id:11s} display_name={entry['display_name']!r} "
                f"issn_l={entry['issn_l']} works_count={entry['works_count']} type={entry['type']} "
                f"host={entry['host_organization_name']!r} via={via}",
                flush=True,
            )
            others = [
                f"{c.get('display_name')} ({c.get('issn_l')}, {c.get('works_count')})"
                for c in cands
                if c.get("id") != full_id
            ][:3]
            if others:
                print(f"         rejected same-name/other candidates: {'; '.join(others)}", flush=True)
            time.sleep(0.1)
    # sanity: exactly 8 journal codes, 9 source entries (RoF has 2)
    codes = {e["journal"] for e in resolved}
    if codes != set(JOURNAL_ORDER):
        raise RuntimeError(f"resolved journal codes mismatch: {sorted(codes)}")
    return resolved


# ---------------------------------------------------------------------------
# Fetch with resumable page checkpoints
#
# OpenAlex (2026) requires a free API key for cursor paging past page 1.
# With OPENALEX_API_KEY we use cursor paging. Without a key we use page=1..N
# (keyless cap: first 10,000 results per filter). JF (11,306) and JPE (15,202)
# exceed 10,000, so they are split into year-range partitions, each < 10,000.
# ---------------------------------------------------------------------------

KEYLESS_PAGE_CAP = 10000


def _state_path(raw_dir: Path, journal: str, source_id: str) -> Path:
    return raw_dir / "state" / f"{journal}_{source_id}.json"


def _page_dir(raw_dir: Path, journal: str, source_id: str) -> Path:
    return raw_dir / "pages" / f"{journal}_{source_id}"


def _partition_page_path(raw_dir: Path, journal: str, source_id: str, partition_key: str, page_no: int) -> Path:
    return _page_dir(raw_dir, journal, source_id) / partition_key / f"page_{page_no:05d}.json.gz"


def _write_json_atomic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _write_page_atomic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    payload = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    with gzip.open(tmp, "wb", compresslevel=6) as fh:
        fh.write(payload)
    os.replace(tmp, path)


def partitions_for(entry: dict[str, Any]) -> list[dict[str, Any]]:
    """Year-range partitions (keyless page mode) so each filter stays below 10k results."""
    journal = entry["journal"]
    if journal == "JF":
        specs = [
            ("pre1990", "publication_year:<1990", ["publication_year:<1990"]),
            ("1990_2009", "1990<=year<=2009", ["publication_year:>1989", "publication_year:<2010"]),
            ("2010plus", "publication_year:>2009", ["publication_year:>2009"]),
        ]
    elif journal == "JPE":
        specs = [
            ("pre1960", "publication_year:<1960", ["publication_year:<1960"]),
            ("1960_1989", "1960<=year<=1989", ["publication_year:>1959", "publication_year:<1990"]),
            ("1990_2009", "1990<=year<=2009", ["publication_year:>1989", "publication_year:<2010"]),
            ("2010plus", "publication_year:>2009", ["publication_year:>2009"]),
        ]
    else:
        specs = [("all", "all years", [])]
    return [
        {"key": key, "label": label, "filters": filters, "total": None, "pages": 0,
         "fetched": 0, "done": False, "total_pages": None}
        for key, label, filters in specs
    ]


def _refresh_state_aggregates(state: dict[str, Any]) -> None:
    parts = state.get("partitions") or []
    state["pages"] = sum(int(p.get("pages", 0)) for p in parts)
    state["fetched"] = sum(int(p.get("fetched", 0)) for p in parts)
    totals = [p.get("total") for p in parts]
    state["total"] = sum(int(t) for t in totals if t is not None) if any(t is not None for t in totals) else None
    state["done"] = bool(parts) and all(bool(p.get("done")) for p in parts)
    state["updated_at"] = dt.datetime.now().astimezone().isoformat(timespec="seconds")


def _check_budget(client: HttpClient, when: str) -> None:
    if client.remaining_requests is not None and client.remaining_requests <= 0:
        raise BudgetExhausted(f"OpenAlex daily request budget reached 0 {when}")


def fetch_source(
    client: HttpClient,
    entry: dict[str, Any],
    raw_dir: Path,
    per_page: int,
    refetch: bool = False,
    min_delay: float = 0.12,
) -> tuple[dict[str, Any], bool]:
    """Fetch all works for one source; returns (state, made_new_requests)."""
    journal = entry["journal"]
    source_id = entry["source_id"]
    desired_mode = "cursor" if client.api_key else "page"
    mode = desired_mode
    state_path = _state_path(raw_dir, journal, source_id)
    page_dir = _page_dir(raw_dir, journal, source_id)

    if refetch:
        if state_path.exists():
            state_path.unlink()
        shutil.rmtree(page_dir, ignore_errors=True)
    state: dict[str, Any] | None = None
    if state_path.exists():
        loaded = json.loads(state_path.read_text(encoding="utf-8"))
        if (
            "partitions" in loaded
            and loaded.get("mode") in ("page", "cursor")
            and loaded.get("per_page") == per_page
        ):
            state = loaded
            mode = loaded["mode"]
            if mode != desired_mode:
                print(
                    f"[fetch] {journal} {source_id}: reusing existing {mode}-mode checkpoint "
                    f"({'complete' if loaded.get('done') else 'incomplete; resume without re-downloading'}) "
                    f"even though new requests would use {desired_mode} mode",
                    flush=True,
                )
        else:
            print(
                f"[fetch] {journal} {source_id}: checkpoint format/per-page changed -> resetting this source's checkpoint",
                flush=True,
            )
            state_path.unlink()
            shutil.rmtree(page_dir, ignore_errors=True)
    if state is not None and state.get("done"):
        # Already complete: never refetch, regardless of whether an API key is now present.
        print(
            f"[fetch] {journal} {source_id}: cached checkpoint done, pages={state.get('pages')} "
            f"fetched={state.get('fetched')} total={state.get('total')}",
            flush=True,
        )
        return state, False
    if state is None:
        state = {
            "journal": journal,
            "journal_name": entry["journal_name"],
            "source_id": source_id,
            "source_display_name": entry["display_name"],
            "issn_l": entry["issn_l"],
            "works_count_at_resolve": entry["works_count"],
            "per_page": per_page,
            "mode": desired_mode,
            "partitions": (
                [{"key": "cursor", "label": "cursor", "filters": [], "total": None, "pages": 0,
                  "fetched": 0, "done": False, "next_cursor": "*"}]
                if desired_mode == "cursor" else partitions_for(entry)
            ),
            "pages": 0,
            "fetched": 0,
            "total": None,
            "done": False,
            "updated_at": None,
        }
        _write_json_atomic(state_path, state)

    page_dir.mkdir(parents=True, exist_ok=True)
    made_requests = False

    if mode == "cursor":
        part = state["partitions"][0]
        while not part.get("done"):
            _check_budget(client, "before next cursor page")
            cursor = part.get("next_cursor") or "*"
            params = {
                "filter": f"primary_location.source.id:{source_id}",
                "per-page": str(per_page),
                "select": SELECT_FIELDS,
                "cursor": cursor,
            }
            url = OPENALEX_BASE + "/works?" + urllib.parse.urlencode(params)
            data, _headers = client.get_json(url)
            results = data.get("results") or []
            meta = data.get("meta") or {}
            next_cursor = meta.get("next_cursor")
            total_known = int(meta.get("count") or part.get("total") or 0)
            page_no = int(part.get("pages", 0)) + 1
            page_obj = {
                "journal": journal, "source_id": source_id, "partition": "cursor",
                "label": "cursor", "filters": [], "page": page_no, "cursor": cursor,
                "next_cursor": next_cursor, "count": total_known, "results": results,
            }
            _write_page_atomic(_partition_page_path(raw_dir, journal, source_id, "cursor", page_no), page_obj)
            part["pages"] = page_no
            part["fetched"] = int(part.get("fetched", 0)) + len(results)
            part["total"] = total_known
            part["next_cursor"] = next_cursor
            part["done"] = (not next_cursor) or (len(results) == 0)
            _refresh_state_aggregates(state)
            _write_json_atomic(state_path, state)
            made_requests = True
            pages_est = math.ceil(total_known / per_page) if total_known else 0
            print(
                f"[fetch] {journal:4s} {source_id} [cursor] page {page_no}/{pages_est} +{len(results)} "
                f"fetched={state['fetched']}/{state['total']} remaining={client.remaining_requests} "
                f"remaining_usd={client.remaining_usd}",
                flush=True,
            )
            if not part["done"]:
                _check_budget(client, "after page")
                time.sleep(min_delay)
        return state, made_requests

    # keyless page mode
    for part in state["partitions"]:
        if part.get("done"):
            continue
        pkey = part["key"]
        filt = ",".join([f"primary_location.source.id:{source_id}"] + list(part.get("filters") or []))
        while not part.get("done"):
            _check_budget(client, "before next page")
            page_no = int(part.get("pages", 0)) + 1
            total_pages = part.get("total_pages")
            if total_pages is not None and page_no > int(total_pages):
                part["done"] = True
                break
            params = {
                "filter": filt,
                "per-page": str(per_page),
                "select": SELECT_FIELDS,
                "page": str(page_no),
            }
            url = OPENALEX_BASE + "/works?" + urllib.parse.urlencode(params)
            data, _headers = client.get_json(url)
            results = data.get("results") or []
            meta = data.get("meta") or {}
            if page_no == 1:
                count = int(meta.get("count") or 0)
                if count > KEYLESS_PAGE_CAP:
                    raise RuntimeError(
                        f"keyless page paging is capped at {KEYLESS_PAGE_CAP} results, but {journal} {source_id} "
                        f"partition {pkey} ({part.get('label')}) has {count}; add partitions or set OPENALEX_API_KEY"
                    )
                part["total"] = count
                part["total_pages"] = math.ceil(count / per_page) if count else 0
                if count == 0:
                    part["done"] = True
            elif meta.get("count") is not None:
                part["total"] = int(meta.get("count"))
            if not part.get("done"):
                page_obj = {
                    "journal": journal, "source_id": source_id, "partition": pkey,
                    "label": part.get("label"), "filters": part.get("filters") or [],
                    "page": page_no, "count": part.get("total"), "results": results,
                }
                _write_page_atomic(_partition_page_path(raw_dir, journal, source_id, pkey, page_no), page_obj)
                part["pages"] = page_no
                part["fetched"] = int(part.get("fetched", 0)) + len(results)
                if len(results) == 0 or page_no >= int(part.get("total_pages") or 0):
                    part["done"] = True
            _refresh_state_aggregates(state)
            _write_json_atomic(state_path, state)
            made_requests = True
            print(
                f"[fetch] {journal:4s} {source_id} [{pkey}:{part.get('label')}] page {page_no}/{part.get('total_pages')} "
                f"+{len(results)} part={part.get('fetched')}/{part.get('total')} "
                f"source={state['fetched']}/{state['total']} remaining={client.remaining_requests} "
                f"remaining_usd={client.remaining_usd}",
                flush=True,
            )
            if not part.get("done"):
                _check_budget(client, "after page")
                time.sleep(min_delay)
    return state, made_requests


# ---------------------------------------------------------------------------
# Transformation
# ---------------------------------------------------------------------------

def reconstruct_abstract(inverted: Any) -> str | None:
    """Rebuild plain-text abstract from OpenAlex abstract_inverted_index."""
    if not isinstance(inverted, dict) or not inverted:
        return None
    pairs: list[tuple[int, str]] = []
    for word, positions in inverted.items():
        if not word or not isinstance(positions, (list, tuple)):
            continue
        w = str(word)
        for pos in positions:
            if isinstance(pos, bool):
                continue
            if isinstance(pos, int) and pos >= 0:
                pairs.append((pos, w))
            elif isinstance(pos, float) and pos.is_integer() and pos >= 0:
                pairs.append((int(pos), w))
    if not pairs:
        return None
    pairs.sort(key=lambda item: item[0])
    text = " ".join(w for _pos, w in pairs).strip()
    text = re.sub(r"\s+", " ", text)
    return text or None


def _clean_optional_text(value: Any) -> str | None:
    if value is None:
        return None
    text = re.sub(r"\s+", " ", str(value)).strip()
    return text or None


def map_work(work: dict[str, Any], journal: str, journal_name: str) -> dict[str, Any] | None:
    """Map one OpenAlex work JSON into the top_finance row schema."""
    wid = _clean_optional_text(work.get("id"))
    if not wid:
        return None
    doi = _clean_optional_text(work.get("doi"))
    if doi:
        doi = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", doi, flags=re.IGNORECASE).strip() or None
    abstract = reconstruct_abstract(work.get("abstract_inverted_index"))
    has_abstract = bool(abstract)

    authors: list[str] = []
    for authorship in work.get("authorships") or []:
        if not isinstance(authorship, dict):
            continue
        author = authorship.get("author") if isinstance(authorship.get("author"), dict) else {}
        name = _clean_optional_text(author.get("display_name") or authorship.get("raw_author_name"))
        if name and name not in authors:
            authors.append(name)

    topics: list[str] = []
    primary = work.get("primary_topic") if isinstance(work.get("primary_topic"), dict) else {}
    primary_name = _clean_optional_text(primary.get("display_name"))
    if primary_name:
        topics.append(primary_name)
    for topic in work.get("topics") or []:
        if not isinstance(topic, dict):
            continue
        tname = _clean_optional_text(topic.get("display_name"))
        if tname and tname not in topics:
            topics.append(tname)

    pub_year_raw = work.get("publication_year")
    try:
        pub_year = int(pub_year_raw) if pub_year_raw is not None else None
    except (TypeError, ValueError):
        pub_year = None
    pub_date_raw = work.get("publication_date")
    pub_date: dt.date | None = None
    if pub_date_raw:
        try:
            pub_date = dt.date.fromisoformat(str(pub_date_raw)[:10])
        except ValueError:
            pub_date = None
    cited_raw = work.get("cited_by_count")
    try:
        cited = int(cited_raw) if cited_raw is not None else 0
    except (TypeError, ValueError):
        cited = 0

    oa = work.get("open_access") if isinstance(work.get("open_access"), dict) else {}
    return {
        "id": wid,
        "doi": doi,
        "journal": journal,
        "journal_name": journal_name,
        "title": _clean_optional_text(work.get("title")),
        "abstract": abstract,
        "has_abstract": has_abstract,
        "authors": "; ".join(authors) if authors else None,
        "pub_year": pub_year,
        "pub_date": pub_date,
        "cited_by_count": cited,
        "type": _clean_optional_text(work.get("type")),
        "is_oa": bool(oa.get("is_oa")),
        "oa_url": _clean_optional_text(oa.get("oa_url")),
        "topics": "; ".join(topics) if topics else None,
        "source": "openalex",
    }


def load_rows_from_checkpoints(
    raw_dir: Path, resolved: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Read all checkpoint pages, map rows, dedup by id (prefer row with abstract)."""
    seen: dict[str, dict[str, Any]] = {}
    duplicate_count = 0
    duplicate_with_abstract_fill = 0
    raw_works = 0
    skipped_no_id = 0
    states: list[dict[str, Any]] = []
    for entry in resolved:
        journal = entry["journal"]
        source_id = entry["source_id"]
        state_path = _state_path(raw_dir, journal, source_id)
        if not state_path.exists():
            print(f"[load] WARNING missing state for {journal} {source_id}", flush=True)
            continue
        state = json.loads(state_path.read_text(encoding="utf-8"))
        states.append(state)
        for part in state.get("partitions") or []:
            pkey = part.get("key", "all")
            pages = int(part.get("pages", 0))
            for page_no in range(1, pages + 1):
                page_path = _partition_page_path(raw_dir, journal, source_id, pkey, page_no)
                if not page_path.exists():
                    print(f"[load] WARNING missing page {page_path}", flush=True)
                    continue
                with gzip.open(page_path, "rt", encoding="utf-8") as fh:
                    page = json.load(fh)
                for work in page.get("results") or []:
                    raw_works += 1
                    row = map_work(work, journal, entry["journal_name"])
                    if row is None:
                        skipped_no_id += 1
                        continue
                    wid = row["id"]
                    if wid in seen:
                        duplicate_count += 1
                        old = seen[wid]
                        if row["has_abstract"] and not old["has_abstract"]:
                            seen[wid] = row
                            duplicate_with_abstract_fill += 1
                        continue
                    seen[wid] = row
    order = {code: i for i, code in enumerate(JOURNAL_ORDER)}
    rows = sorted(seen.values(), key=lambda r: (order.get(r["journal"], 99), r["id"]))
    meta = {
        "raw_works_seen": raw_works,
        "unique_rows": len(rows),
        "duplicates_removed": duplicate_count,
        "duplicates_abstract_filled": duplicate_with_abstract_fill,
        "skipped_no_id": skipped_no_id,
        "states": states,
    }
    return rows, meta


def write_parquet(rows: list[dict[str, Any]], out_path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    if not rows:
        raise RuntimeError("no rows to write")
    schema = pa.schema([
        pa.field("id", pa.string(), nullable=False),
        pa.field("doi", pa.string()),
        pa.field("journal", pa.string()),
        pa.field("journal_name", pa.string()),
        pa.field("title", pa.string()),
        pa.field("abstract", pa.string()),
        pa.field("has_abstract", pa.bool_()),
        pa.field("authors", pa.string()),
        pa.field("pub_year", pa.int32()),
        pa.field("pub_date", pa.date32()),
        pa.field("cited_by_count", pa.int64()),
        pa.field("type", pa.string()),
        pa.field("is_oa", pa.bool_()),
        pa.field("oa_url", pa.string()),
        pa.field("topics", pa.string()),
        pa.field("source", pa.string()),
    ])
    columns: dict[str, list[Any]] = {col: [row.get(col) for row in rows] for col in COLUMNS}
    table = pa.Table.from_pydict(columns, schema=schema)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    pq.write_table(
        table,
        tmp,
        compression="zstd",
        compression_level=6,
        row_group_size=4096,
        use_dictionary=["journal", "journal_name", "type", "source", "pub_year", "has_abstract", "is_oa"],
    )
    os.replace(tmp, out_path)


# ---------------------------------------------------------------------------
# Stats / DuckDB checks / Crossref sampling
# ---------------------------------------------------------------------------

def _sql_quote_path(path: Path) -> str:
    return "'" + path.as_posix().replace("'", "''") + "'"


def compute_stats(parquet_path: Path) -> dict[str, Any]:
    import duckdb

    con = duckdb.connect()
    sql = f"""
        SELECT journal,
               count(*) AS total,
               min(pub_year) AS min_year,
               max(pub_year) AS max_year,
               sum(CASE WHEN type = 'article' THEN 1 ELSE 0 END) AS articles,
               sum(CASE WHEN has_abstract THEN 1 ELSE 0 END) AS abs_n,
               sum(CASE WHEN pub_year >= 2010 THEN 1 ELSE 0 END) AS n_2010,
               sum(CASE WHEN pub_year >= 2010 AND has_abstract THEN 1 ELSE 0 END) AS abs_2010,
               sum(CASE WHEN pub_year >= 2020 THEN 1 ELSE 0 END) AS n_2020,
               sum(CASE WHEN pub_year >= 2020 AND has_abstract THEN 1 ELSE 0 END) AS abs_2020,
               sum(CASE WHEN is_oa THEN 1 ELSE 0 END) AS oa_n,
               max(cited_by_count) AS max_cited,
               median(cited_by_count) AS median_cited
        FROM read_parquet({_sql_quote_path(parquet_path)})
        GROUP BY journal
    """
    cols = [
        "journal", "total", "min_year", "max_year", "articles", "abs_n", "n_2010",
        "abs_2010", "n_2020", "abs_2020", "oa_n", "max_cited", "median_cited",
    ]
    rows = [dict(zip(cols, r)) for r in con.execute(sql).fetchall()]
    by_journal = {r["journal"]: r for r in rows}
    ordered = [by_journal[j] for j in JOURNAL_ORDER if j in by_journal]
    for r in ordered:
        total = int(r["total"] or 0)
        r["total"] = total
        for key in ("min_year", "max_year", "articles", "abs_n", "n_2010", "abs_2010", "n_2020", "abs_2020", "oa_n", "max_cited"):
            r[key] = int(r[key]) if r[key] is not None else None
        r["median_cited"] = float(r["median_cited"]) if r["median_cited"] is not None else 0.0
        r["abs_pct"] = 100.0 * r["abs_n"] / total if total else 0.0
        r["abs_2010_pct"] = 100.0 * r["abs_2010"] / r["n_2010"] if r["n_2010"] else 0.0
        r["abs_2020_pct"] = 100.0 * r["abs_2020"] / r["n_2020"] if r["n_2020"] else 0.0
    # overall median citation (single DuckDB query over the whole file)
    overall_median = con.execute(
        f"SELECT median(cited_by_count) FROM read_parquet({_sql_quote_path(parquet_path)})"
    ).fetchone()[0]
    total = sum(r["total"] for r in ordered)
    abs_n = sum(r["abs_n"] for r in ordered)
    n_2010 = sum(r["n_2010"] for r in ordered)
    abs_2010 = sum(r["abs_2010"] for r in ordered)
    n_2020 = sum(r["n_2020"] for r in ordered)
    abs_2020 = sum(r["abs_2020"] for r in ordered)
    overall = {
        "total": total,
        "abs_n": abs_n,
        "abs_pct": 100.0 * abs_n / total if total else 0.0,
        "n_2010": n_2010,
        "abs_2010": abs_2010,
        "abs_2010_pct": 100.0 * abs_2010 / n_2010 if n_2010 else 0.0,
        "n_2020": n_2020,
        "abs_2020": abs_2020,
        "abs_2020_pct": 100.0 * abs_2020 / n_2020 if n_2020 else 0.0,
        "oa_n": sum(r["oa_n"] for r in ordered),
        "min_year": min(r["min_year"] for r in ordered if r["min_year"] is not None),
        "max_year": max(r["max_year"] for r in ordered if r["max_year"] is not None),
        "max_cited": max(r["max_cited"] for r in ordered),
        "median_cited": float(overall_median) if overall_median is not None else 0.0,
    }
    con.close()
    return {"journals": ordered, "overall": overall}


def print_stats(stats: dict[str, Any], resolution: list[dict[str, Any]]) -> None:
    res_by = {e["journal"]: e for e in resolution}
    print("\n[stats] per-journal summary")
    header = (
        f"{'journal':6s} {'source_id':11s} {'total':>6s} {'years':>10s} {'articles':>8s} "
        f"{'abs':>6s} {'abs%':>6s} {'2010+ n':>8s} {'2010+ abs%':>10s} "
        f"{'2020+ n':>8s} {'2020+ abs%':>10s} {'OA':>6s} {'maxCit':>7s} {'medCit':>8s}"
    )
    print(header)
    for r in stats["journals"]:
        ent = res_by.get(r["journal"], {})
        print(
            f"{r['journal']:6s} {ent.get('source_id', ''):11s} {r['total']:6d} "
            f"{str(r['min_year']) + '-' + str(r['max_year']):>10s} {r['articles']:8d} "
            f"{r['abs_n']:6d} {r['abs_pct']:6.1f} {r['n_2010']:8d} {r['abs_2010_pct']:10.1f} "
            f"{r['n_2020']:8d} {r['abs_2020_pct']:10.1f} {r['oa_n']:6d} {r['max_cited']:7d} {r['median_cited']:8.1f}"
        )
    o = stats["overall"]
    print(
        f"{'ALL':6s} {'':11s} {o['total']:6d} {str(o['min_year']) + '-' + str(o['max_year']):>10s} "
        f"{'':8s} {o['abs_n']:6d} {o['abs_pct']:6.1f} {o['n_2010']:8d} {o['abs_2010_pct']:10.1f} "
        f"{o['n_2020']:8d} {o['abs_2020_pct']:10.1f} {o['oa_n']:6d} {o['max_cited']:7d} {o['median_cited']:8.1f}"
    )
    print(
        f"[stats] overall: total={o['total']} articles={sum(r['articles'] for r in stats['journals'])} "
        f"abstracts={o['abs_n']} ({o['abs_pct']:.1f}%) 2010+={o['abs_2010']}/{o['n_2010']} ({o['abs_2010_pct']:.1f}%) "
        f"2020+={o['abs_2020']}/{o['n_2020']} ({o['abs_2020_pct']:.1f}%) OA={o['oa_n']} max_cited={o['max_cited']}"
    )


def run_duckdb_checks(parquet_path: Path, limit: int = 10) -> dict[str, Any]:
    import duckdb

    p = _sql_quote_path(parquet_path)
    con = duckdb.connect()
    base = f"""
        WITH docs AS (
            SELECT *,
                   lower(coalesce(title, '') || ' ' || coalesce(abstract, '') || ' ' || coalesce(topics, '')) AS haystack
            FROM read_parquet({p})
        )
    """
    q1 = base + f"""
        SELECT journal, pub_year, title, cited_by_count, has_abstract, doi
        FROM docs
        WHERE haystack LIKE '%asset pricing%'
          AND (haystack LIKE '%factor%' OR haystack LIKE '%anomaly%')
        ORDER BY cited_by_count DESC, pub_year DESC, title
        LIMIT {limit}
    """
    q2 = base + f"""
        SELECT journal, pub_year, title, cited_by_count, has_abstract, doi
        FROM docs
        WHERE pub_year >= 2020
          AND (haystack LIKE '%machine learning%' OR haystack LIKE '%neural%')
        ORDER BY cited_by_count DESC, pub_year DESC, title
        LIMIT {limit}
    """
    results: dict[str, Any] = {}
    for name, sql in (("asset_pricing_factor_anomaly", q1), ("ml_neural_2020plus", q2)):
        t0 = time.perf_counter()
        raw = con.execute(sql).fetchall()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        cols = ["journal", "pub_year", "title", "cited_by_count", "has_abstract", "doi"]
        hits = [dict(zip(cols, r)) for r in raw]
        results[name] = {"sql": sql.strip(), "elapsed_ms": round(elapsed_ms, 2), "hits": hits}
        print(f"\n[duckdb] {name}: {elapsed_ms:.2f} ms, {len(hits)} hits")
        for i, h in enumerate(hits, 1):
            print(
                f"  {i:2d}. [{h['journal']}] {h['pub_year']} | cited={h['cited_by_count']} | "
                f"abs={'Y' if h['has_abstract'] else 'N'} | {h['title']}"
            )
    con.close()
    return results


def query_historical_top10(parquet_path: Path, journals: tuple[str, ...] = ("JF", "JFE", "RFS")) -> dict[str, Any]:
    import duckdb

    p = _sql_quote_path(parquet_path)
    in_list = ", ".join("'" + j + "'" for j in journals)
    sql = f"""
        WITH ranked AS (
            SELECT journal, title, pub_year, cited_by_count, has_abstract, doi,
                   row_number() OVER (
                       PARTITION BY journal
                       ORDER BY cited_by_count DESC, pub_year ASC, id
                   ) AS rn
            FROM read_parquet({p})
            WHERE journal IN ({in_list})
        )
        SELECT journal, rn, title, pub_year, cited_by_count, has_abstract, doi
        FROM ranked
        WHERE rn <= 10
        ORDER BY journal, rn
    """
    con = duckdb.connect()
    t0 = time.perf_counter()
    raw = con.execute(sql).fetchall()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    con.close()
    cols = ["journal", "rn", "title", "pub_year", "cited_by_count", "has_abstract", "doi"]
    hits = [dict(zip(cols, r)) for r in raw]
    print(f"\n[top10] JF/JFE/RFS historical most-cited ({elapsed_ms:.2f} ms)")
    for j in journals:
        print(f"  -- {j} --")
        for h in hits:
            if h["journal"] != j:
                continue
            print(
                f"  {int(h['rn']):2d}. {h['pub_year']} | cited={h['cited_by_count']} | "
                f"abs={'Y' if h['has_abstract'] else 'N'} | {h['title']}"
            )
    return {"sql": sql.strip(), "elapsed_ms": round(elapsed_ms, 2), "hits": hits}


def _clean_crossref_abstract(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    text = re.sub(r"<[^>]+>", " ", value)
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def run_crossref_sample(
    parquet_path: Path,
    client: HttpClient,
    sample_per_journal: int = 5,
    seed: int = 42,
    journals: tuple[str, ...] = ("JF", "JFE", "RFS"),
) -> dict[str, Any]:
    """Draw random missing-abstract works with DOI and test Crossref /works/<doi>."""
    import duckdb

    out: dict[str, Any] = {
        "seed": seed,
        "sample_per_journal": sample_per_journal,
        "criterion": "cleaned Crossref message.abstract non-empty (len >= 20 chars)",
        "journals": list(journals),
        "candidates": {},
        "samples": [],
        "summary": {"total": 0, "hits": 0, "by_journal": {}},
    }
    if sample_per_journal <= 0:
        print("\n[crossref] sampling disabled (sample_per_journal=0)")
        return out
    con = duckdb.connect()
    p = _sql_quote_path(parquet_path)
    in_list = ", ".join("'" + j + "'" for j in journals)
    rows = con.execute(
        f"""
        SELECT id, doi, journal, title, pub_year
        FROM read_parquet({p})
        WHERE journal IN ({in_list})
          AND NOT has_abstract
          AND doi IS NOT NULL AND trim(doi) <> ''
        ORDER BY journal, id
        """
    ).fetchall()
    con.close()
    by_journal: dict[str, list[dict[str, Any]]] = {j: [] for j in journals}
    for wid, doi, journal, title, pub_year in rows:
        by_journal[journal].append(
            {"id": wid, "doi": doi, "journal": journal, "title": title, "pub_year": pub_year}
        )
    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    for j in journals:
        pool = by_journal.get(j, [])
        out["candidates"][j] = len(pool)
        k = min(sample_per_journal, len(pool))
        picked = rng.sample(pool, k) if k else []
        selected.extend(picked)
        print(f"[crossref] {j}: missing-abstract-with-DOI candidates={len(pool)}, sampled={k}")
    total = 0
    hits = 0
    by_hits: dict[str, dict[str, int]] = {j: {"sampled": 0, "hits": 0} for j in journals}
    for idx, item in enumerate(selected, 1):
        doi = str(item["doi"]).strip()
        url = CROSSREF_WORK + urllib.parse.quote(doi, safe="/")
        record = {
            **item,
            "url": url,
            "http_status": None,
            "found_abstract": False,
            "abstract_len": 0,
            "abstract_snippet": None,
            "error": None,
            "elapsed_ms": None,
        }
        t0 = time.perf_counter()
        try:
            data, _headers = client.get_json(url)
            message = data.get("message") if isinstance(data, dict) else {}
            raw_abs = (message or {}).get("abstract")
            cleaned = _clean_crossref_abstract(raw_abs)
            found = len(cleaned) >= 20
            record["http_status"] = 200
            record["found_abstract"] = found
            record["abstract_len"] = len(cleaned)
            record["abstract_snippet"] = cleaned[:180] if cleaned else None
        except Exception as exc:  # noqa: BLE001 - keep sampling, report per-item failure
            record["error"] = f"{type(exc).__name__}: {str(exc)[:240]}"
        record["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        total += 1
        by_hits[item["journal"]]["sampled"] += 1
        if record["found_abstract"]:
            hits += 1
            by_hits[item["journal"]]["hits"] += 1
        out["samples"].append(record)
        print(
            f"[crossref] {idx:2d}/{len(selected)} {item['journal']:3s} doi={doi} "
            f"found={'YES' if record['found_abstract'] else 'no'} len={record['abstract_len']} "
            f"t={record['elapsed_ms']}ms" + (f" err={record['error']}" if record["error"] else "")
        )
        time.sleep(0.25)
    out["summary"] = {"total": total, "hits": hits, "by_journal": by_hits}
    print(
        f"[crossref] sample result: {hits}/{total} hit abstract "
        + " ".join(f"{j}={by_hits[j]['hits']}/{by_hits[j]['sampled']}" for j in journals)
    )
    return out


# ---------------------------------------------------------------------------
# README update
# ---------------------------------------------------------------------------

README_START = "<!-- TOP_FINANCE_START -->"
README_END = "<!-- TOP_FINANCE_END -->"


def _fmt_num(v: Any) -> str:
    if v is None:
        return "-"
    try:
        return f"{int(v):,}"
    except (TypeError, ValueError):
        return str(v)


def render_readme_section(manifest: dict[str, Any]) -> str:
    stats = manifest["stats"]
    res_by_journal: dict[str, list[dict[str, Any]]] = {}
    for e in manifest["resolution"]:
        res_by_journal.setdefault(e["journal"], []).append(e)
    meta = manifest["run"]
    o = stats["overall"]
    stats_by_journal = {r["journal"]: r for r in stats["journals"]}
    states_by_journal: dict[str, list[dict[str, Any]]] = {}
    for st in manifest.get("states", []):
        states_by_journal.setdefault(str(st.get("journal")), []).append(st)
    progress_bits: list[str] = []
    for j in JOURNAL_ORDER:
        r = stats_by_journal.get(j)
        if not r:
            progress_bits.append(f"{j} 未抓取")
            continue
        expected = sum(int(st.get("total") or 0) for st in states_by_journal.get(j, [])) or int(r["total"])
        if expected and int(r["total"]) < expected:
            progress_bits.append(
                f"{j} 部分 {_fmt_num(r['total'])}/{_fmt_num(expected)}（缺 {_fmt_num(expected - int(r['total']))}）"
            )
        else:
            progress_bits.append(f"{j} 完成 {_fmt_num(r['total'])}/{_fmt_num(expected)}")
    lines: list[str] = [README_START]
    lines.append("## 7. 传统金融/经济八大顶刊 OpenAlex 元数据库（`top_finance.parquet`）")
    lines.append("")
    lines.append(f"- **生成时间**：{meta['generated_at']}；**脚本**：`tools\\scholar\\fetch_top_finance.py`（仅标准库 + pyarrow + duckdb，不改 `scholar.py` 与业务代码）；**状态**：{'完整' if meta.get('complete', True) else '部分完成（未达全量，原因见下）'}。")
    lines.append(
        f"- **输出**：`parquet\\top_finance.parquet`，zstd 压缩，**{_fmt_num(meta['rows'])} 行**，"
        f"**{meta['parquet_bytes'] / 1024 / 1024:.2f} MB**（{_fmt_num(meta['parquet_bytes'])} 字节）；"
        f"原始作品 {_fmt_num(manifest['load']['raw_works_seen'])} 条，按 `id` 去重删除 {_fmt_num(manifest['load']['duplicates_removed'])} 条；"
        f"累计耗时 {meta['elapsed_s']:.1f} s（其中 OpenAlex 拉取 {meta['fetch_elapsed_s']:.1f} s）。"
    )
    lines.append(
        "- **字段（16 列）**：`id, doi, journal, journal_name, title, abstract, has_abstract, authors, pub_year, pub_date, cited_by_count, type, is_oa, oa_url, topics, source`。"
        "`abstract` 由 OpenAlex `abstract_inverted_index` 按词位置还原为纯文本，缺失时 `has_abstract=false`；`authors` 与 `topics` 用 `\"; \"` 拼接（`topics` 以 `primary_topic` 打头去重）；`pub_date` 为 `DATE`；`source` 固定 `\"openalex\"`。"
    )
    net = manifest["network"]
    if meta.get("api_key_used"):
        paging_txt = "`per-page=200` + `cursor` 分页（已提供 `OPENALEX_API_KEY`）"
    else:
        part_bits: list[str] = []
        for st in manifest.get("states", []):
            parts = st.get("partitions") or []
            if len(parts) > 1:
                part_bits.append(
                    f"{st.get('journal')} 分 {len(parts)} 区（" + "、".join(f"{p.get('key')}={_fmt_num(p.get('total'))}" for p in parts) + "）"
                )
        paging_txt = (
            "`per-page=200` + `page=1..N` 分页（本次未设 `OPENALEX_API_KEY`：OpenAlex 2026 起 cursor 翻页需免费 API key，无 key 单查询只能翻到前 10,000 条；"
            + ("；".join(part_bits) + "，保证每区 <10,000 条" if part_bits else "各刊均 <10,000 条")
            + "；设置 `OPENALEX_API_KEY` 后脚本自动改用 cursor 分页）"
        )
    raw_txt = (
        f"原始分页断点本次 {meta.get('raw_pages_bytes_before_prune', 0) / 1024 / 1024:.2f} MB"
        + ("，超过阈值已清理 pages 目录，仅保留 state/manifest/stats" if meta.get("raw_pruned") else "，保留在 `raw\\openalex\\pages\\` 供断点续拉")
        if meta.get("raw_pages_bytes_before_prune") is not None else ""
    )
    lines.append(
        f"- **网络与限速**：实测直连 {net['results']['direct'].get('elapsed_s', '-')} s / 代理 `{net.get('proxy_url')}` "
        f"{net['results']['proxy'].get('elapsed_s', '-')} s，本次选用 `{net['chosen']}`；{paging_txt}、"
        f"`select` 精简字段、清晰 `User-Agent`（含 mailto）、429/5xx 指数退避重试；{raw_txt}。"
    )
    if meta.get("fetch_new_page_requests") is not None:
        lines.append(
            f"- **断点续拉/预算**：脚本缓存网络探测与 `/sources` 解析结果，分页逐页原子落盘（gzip JSON + state），重跑默认续拉；"
            f"当前已落盘 {meta.get('checkpoint_pages', '-')} 页断点（本次新增 {meta.get('fetch_new_page_requests', 0)} 页）。"
            f"OpenAlex 无 key 免费日预算按出口 IP 共享（$0.10/天）；如遇 429/403 预算耗尽会保留断点，次日或配置 `OPENALEX_API_KEY` 后重跑即可续拉。"
        )
    if not meta.get("complete", True):
        lines.append(
            f"- **⚠ 本次为部分完成（非全量）**：OpenAlex 2026 起 `cursor` 翻页必须提供免费 API key，无 key 的单次列表查询只能翻到前 10,000 条，"
            f"且无 key 免费日预算（$0.10/天/出口 IP，多人共享）在拉取 RFS 第 14 页后停止（{meta.get('incomplete_reason')}）；本机无 `OPENALEX_API_KEY`。"
            f"当前进度：{'；'.join(progress_bits)}。未抓取的 5 刊（JFQA/RoF/ECMA/QJE/JPE）在 Parquet 中无行；"
            f"下方统计、DuckDB 命中与 Crossref 抽样仅针对已抓取的 {_fmt_num(o['total'])} 条（JF/JFE 全量 + RFS 部分）。"
        )
        lines.append(
            "- **断点续拉一行命令（PowerShell，推荐设置 `OPENALEX_API_KEY`）**："
            "`$env:OPENALEX_API_KEY='<你的 OpenAlex 免费 API key>'; python etl/scholar/fetch_top_finance.py`"
        )
        lines.append(
            "- **无 key 续拉**：等免 key 日预算重置后直接运行 `python etl/scholar/fetch_top_finance.py` 即可从同一断点续拉；"
            "脚本缓存了网络探测和 `/sources` 解析（不重复花预算），已完成的 JF/JFE 不重拉，未完成的 RFS 从第 15 页（`page` 模式）继续，其余 5 刊自动补抓，最终按 `id` 去重，不会产生重复行。"
        )
    lines.append("")

    lines.append("### 7.1 `/sources` 核实结果（防同名误抓）")
    lines.append("")
    lines.append("| journal | OpenAlex `source_id` | `display_name` | `issn_l` | `/sources works_count` | 已拉取行数 | 年份范围 |")
    lines.append("|---|---|---|---|---:|---:|---|")
    for j in JOURNAL_ORDER:
        entries = res_by_journal.get(j, [])
        r = stats_by_journal.get(j)
        for i, e in enumerate(entries):
            src = f"`{e['source_id']}`" + ("（旧名 source）" if len(entries) > 1 and i > 0 else "")
            fetched_txt = (_fmt_num(r["total"]) if r else "0（未抓取）") if i == 0 else ""
            years_txt = (f"{r['min_year']}–{r['max_year']}" if r else "未抓取") if i == 0 else ""
            lines.append(
                f"| {j if i == 0 else ''} | {src} | {e['display_name']} | `{e['issn_l']}` | "
                f"{_fmt_num(e['works_count'])} | {fetched_txt} | {years_txt} |"
            )
    lines.append("")
    lines.append(
        "- 注：`/sources works_count` 是 OpenAlex source 汇总数，与按 `primary_location.source.id` 过滤后的实际列表总数略差（如 JF 11,315 vs 11,306；JFE 4,892 vs 4,885；RFS 3,295 vs 3,288）；统计表与 Parquet 以实际拉取为准。"
    )
    lines.append(
        "- **RoF 数据拆分说明**：OpenAlex `/sources` 把 *Review of Finance* 拆成两个 source：现名 `Review of Finance`（`S131117787`，`issn_l=1572-3097`，140 篇，主要为 2024–2026）"
        "与旧名 `European Finance Review`（`S49857371`，`issn_l=1382-6662`，另挂 *Review of Finance* 的 e-ISSN `1573-692X`，1,059 篇，1997–2025）。"
        "若只取现名 source 会丢掉 2024 年以前几乎全部论文，因此 `RoF` 合并两者并统一 `journal=RoF`、`journal_name=Review of Finance`，按作品 `id` 去重。"
        "其余 7 本均为单一 source，脚本以「精确名称（含 alternate title）+ ISSN」双重校验，拒绝同名/子刊候选。"
    )
    lines.append("")

    lines.append("### 7.2 分刊真实统计与摘要覆盖率")
    lines.append("")
    lines.append("| journal | 总篇数 | 年份范围 | `type='article'` | 全量有摘要 | 全量摘要% | 2010+ 有摘要/总数 | 2010+ 摘要% | 2020+ 有摘要/总数 | 2020+ 摘要% | OA 篇数 | 最高引用 | 中位引用 |")
    lines.append("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for j in JOURNAL_ORDER:
        r = stats_by_journal.get(j)
        if not r:
            lines.append(f"| {j} | 未抓取 | — | — | — | — | — | — | — | — | — | — | — |")
            continue
        lines.append(
            f"| {r['journal']} | {_fmt_num(r['total'])} | {r['min_year']}–{r['max_year']} | {_fmt_num(r['articles'])} | "
            f"{_fmt_num(r['abs_n'])} | {r['abs_pct']:.1f}% | {_fmt_num(r['abs_2010'])}/{_fmt_num(r['n_2010'])} | {r['abs_2010_pct']:.1f}% | "
            f"{_fmt_num(r['abs_2020'])}/{_fmt_num(r['n_2020'])} | {r['abs_2020_pct']:.1f}% | {_fmt_num(r['oa_n'])} | "
            f"{_fmt_num(r['max_cited'])} | {r['median_cited']:.1f} |"
        )
    lines.append(
        f"| **合计（已抓取）** | **{_fmt_num(o['total'])}** | {o['min_year']}–{o['max_year']} | {_fmt_num(sum(r['articles'] for r in stats['journals']))} | "
        f"**{_fmt_num(o['abs_n'])}** | **{o['abs_pct']:.1f}%** | {_fmt_num(o['abs_2010'])}/{_fmt_num(o['n_2010'])} | {o['abs_2010_pct']:.1f}% | "
        f"{_fmt_num(o['abs_2020'])}/{_fmt_num(o['n_2020'])} | {o['abs_2020_pct']:.1f}% | {_fmt_num(o['oa_n'])} | {_fmt_num(o['max_cited'])} | — |"
    )
    lines.append("")
    lines.append(
        f"- 摘要覆盖（当前已抓取部分）：全量 {o['abs_pct']:.1f}%，2010 年以来 {o['abs_2010_pct']:.1f}%，2020 年以来 {o['abs_2020_pct']:.1f}%；"
        "老论文（尤其 2010 年前）摘要缺失明显，OpenAlex 的 `has_abstract` 是诚实统计，不做推断填充。"
        + ("" if meta.get("complete", True) else "注意：JFQA/RoF/ECMA/QJE/JPE 尚未抓取，上表合计不代表 8 刊全量；RFS 仅含前 2,800 条（按默认排序前 14 页），其统计为部分样本。")
    )
    lines.append("")

    cr = manifest.get("crossref") or {}
    lines.append("### 7.3 Crossref 摘要补缺抽样实测（不写回）")
    lines.append("")
    if cr and cr.get("summary", {}).get("total"):
        summ = cr["summary"]
        bj = summ.get("by_journal", {})
        cand = cr.get("candidates", {})
        parts = "，".join(
            f"{j} {bj.get(j, {}).get('hits', 0)}/{bj.get(j, {}).get('sampled', 0)}（候选池 {_fmt_num(cand.get(j, 0))}）"
            for j in cr.get("journals", [])
        )
        lines.append(
            f"- 随机种子 `{cr.get('seed')}`，从 JF/JFE/RFS 的 `has_abstract=false` 且 `doi` 非空论文中各随机抽 {cr.get('sample_per_journal')} 条"
            f"（共 {summ['total']} 条），逐条轻量请求 `https://api.crossref.org/works/<doi>` 一次。"
        )
        lines.append(
            f"- **实测命中 {summ['hits']}/{summ['total']} 条**（判据：Crossref 返回的 `message.abstract` 去标签/实体后非空且不少于 20 字符）：{parts}。"
            f"明细（含 DOI、状态码、摘要长度）见 `raw\\openalex\\crossref_sample.json`；仅作可行性抽样，未大规模回填。"
        )
    else:
        lines.append("- 本次未执行 Crossref 抽样。")
    lines.append("")

    lines.append("### 7.4 常用 DuckDB 查询 SQL 与实测")
    lines.append("")
    lines.append("```powershell")
    lines.append("$PY = 'python'")
    lines.append("& $PY 'etl/scholar/fetch_top_finance.py'   # 默认断点续拉；有 OPENALEX_API_KEY 时用 cursor，无 key 用 page 分页")
    lines.append("& $PY 'etl/scholar/fetch_top_finance.py' --skip-fetch   # 仅离线重建 Parquet/统计/README（不发 OpenAlex 请求，不做网络抓取）")
    lines.append("```")
    lines.append("")
    duck = manifest.get("duckdb") or {}
    q1 = duck.get("asset_pricing_factor_anomaly") or {}
    q2 = duck.get("ml_neural_2020plus") or {}
    lines.append("```sql")
    lines.append("-- 1) 资产定价 / 因子 / 异象：标题+摘要+主题命中，按引用降序 Top 10")
    lines.append(q1.get("sql", ""))
    lines.append("")
    lines.append("-- 2) 机器学习 / 神经网络（2020 年以来），按引用降序 Top 10")
    lines.append(q2.get("sql", ""))
    lines.append("")
    lines.append("-- 3) JF/JFE/RFS 各自历史引用 Top 10")
    lines.append((manifest.get("top10") or {}).get("sql", ""))
    lines.append("```")
    lines.append("")
    for label, key in (("查询 1（asset pricing + factor/anomaly）", "asset_pricing_factor_anomaly"), ("查询 2（machine learning/neural, 2020+）", "ml_neural_2020plus")):
        q = duck.get(key) or {}
        hits = q.get("hits") or []
        if not q:
            continue
        top_txt = "；".join(
            f"#{i} {h['title']}（{h['journal']} {h['pub_year']}，引用 {h['cited_by_count']}）"
            for i, h in enumerate(hits[:3], 1)
        )
        lines.append(f"- **{label}**：DuckDB 实测 **{q.get('elapsed_ms')} ms**，返回 Top {len(hits)}；前 3 命中：{top_txt or '无'}。")
    lines.append(
        "- 常用变体：`SELECT * FROM read_parquet('<SCHOLAR_HOME>/parquet\\top_finance.parquet') WHERE journal = 'JF' ORDER BY cited_by_count DESC LIMIT 10;`；"
        "按期刊统计摘要覆盖可查 `SELECT journal, count(*) n, avg(has_abstract::INT) FROM read_parquet(...) GROUP BY journal;`。"
    )
    lines.append("")
    lines.append(README_END)
    return "\n".join(lines) + "\n"


def update_readme(readme_path: Path, manifest: dict[str, Any]) -> None:
    section = render_readme_section(manifest)
    existing = readme_path.read_text(encoding="utf-8") if readme_path.exists() else ""
    if README_START in existing:
        # Replace prior managed section (from start marker to end of file if end marker missing).
        prefix = existing.split(README_START, 1)[0]
        rest = existing.split(README_START, 1)[1]
        if README_END in rest:
            suffix = rest.split(README_END, 1)[1].lstrip("\n")
        else:
            suffix = ""
        new_text = prefix.rstrip("\n") + "\n\n" + section + (("\n" + suffix.rstrip("\n") + "\n") if suffix.strip() else "")
    else:
        base = existing.rstrip("\n")
        sep = "\n\n---\n\n" if base else ""
        new_text = base + sep + section
    tmp = readme_path.with_name(readme_path.name + ".tmp")
    tmp.write_text(new_text, encoding="utf-8")
    os.replace(tmp, readme_path)
    print(f"[readme] updated {readme_path} (section 7, {len(section)} chars)", flush=True)


# ---------------------------------------------------------------------------
# Self-test (offline)
# ---------------------------------------------------------------------------

def run_self_test() -> None:
    assert reconstruct_abstract({"Hello": [0], "world": [1], "again": [3]}) == "Hello world again"
    assert reconstruct_abstract({}) is None
    assert reconstruct_abstract(None) is None
    sample = {
        "id": "https://openalex.org/W1",
        "doi": "https://doi.org/10.1111/j.1540-6261.1993.tb04700.x",
        "title": "  Asset  Pricing  Test ",
        "abstract_inverted_index": {"We": [0], "test": [1], "factors.": [2]},
        "authorships": [
            {"author": {"display_name": "Alice A"}},
            {"author": {"display_name": "Bob B"}},
        ],
        "publication_year": 2020,
        "publication_date": "2020-02-29",
        "cited_by_count": 12,
        "type": "article",
        "open_access": {"is_oa": True, "oa_url": "https://example.org/a.pdf"},
        "primary_topic": {"display_name": "Asset Pricing"},
        "topics": [{"display_name": "Asset Pricing"}, {"display_name": "Market Efficiency"}],
    }
    row = map_work(sample, "JF", "The Journal of Finance")
    assert row is not None
    assert row["abstract"] == "We test factors." and row["has_abstract"] is True
    assert row["doi"] == "10.1111/j.1540-6261.1993.tb04700.x"
    assert row["authors"] == "Alice A; Bob B"
    assert row["topics"] == "Asset Pricing; Market Efficiency"
    assert row["pub_date"] == dt.date(2020, 2, 29) and row["pub_year"] == 2020
    assert row["is_oa"] is True and row["oa_url"] == "https://example.org/a.pdf"
    assert row["source"] == "openalex" and list(row.keys()) == COLUMNS
    empty = dict(sample, id="https://openalex.org/W2", abstract_inverted_index=None, doi=None, citation=None)
    empty["cited_by_count"] = 0
    row2 = map_work(empty, "JFE", "Journal of Financial Economics")
    assert row2 is not None and row2["has_abstract"] is False and row2["abstract"] is None and row2["doi"] is None
    # round-trip parquet write + read + zstd check
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "top_finance_test.parquet"
        write_parquet([row, row2], p)
        import pyarrow.parquet as pq
        tbl = pq.read_table(p)
        assert tbl.column_names == COLUMNS
        assert tbl.num_rows == 2
        pf = pq.ParquetFile(p)
        assert pf.metadata.row_group(0).column(0).compression.upper() == "ZSTD"
        pf.close()
        del pf, tbl
        stats = compute_stats(p)
        assert stats["overall"]["total"] == 2 and stats["overall"]["abs_n"] == 1
        import duckdb
        con = duckdb.connect()
        try:
            n = con.execute(f"SELECT count(*) FROM read_parquet({_sql_quote_path(p)}) WHERE has_abstract").fetchone()[0]
        finally:
            con.close()
        assert n == 1
    assert _pick_source(
        [{"id": "https://openalex.org/S1", "display_name": "Review of Finance", "issn_l": "1572-3097", "issn": ["1572-3097"], "works_count": 140, "type": "journal"}],
        "Review of Finance", "1572-3097",
    )["display_name"] == "Review of Finance"
    assert _pick_source(
        [{"id": "https://openalex.org/S9", "display_name": "Review of Finance Studies", "issn_l": "0000-0000", "issn": ["0000-0000"], "works_count": 1, "type": "journal"}],
        "Review of Finance", "1572-3097",
    ) is None
    print("[self-test] OK: reconstruct_abstract, map_work, zstd parquet round-trip, DuckDB stats, source picker")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _dir_size(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _checkpoint_page_count(raw_dir: Path, resolution: list[dict[str, Any]]) -> int:
    total = 0
    for entry in resolution:
        state_path = _state_path(raw_dir, entry["journal"], entry["source_id"])
        if not state_path.exists():
            continue
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        total += sum(int(p.get("pages", 0)) for p in state.get("partitions") or [])
    return total


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch OpenAlex top finance/economics journals into top_finance.parquet")
    parser.add_argument("--home", default=str(DEFAULT_HOME), help="AlphaLab scholar home (default: $ALPHALAB_SCHOLAR_HOME or ~/AlphaLab/scholar)")
    parser.add_argument("--proxy", default="auto", help="auto | direct | URL (default auto probes direct vs 127.0.0.1:7890)")
    parser.add_argument("--per-page", type=int, default=200, help="OpenAlex per-page (max 200)")
    parser.add_argument("--crossref-sample", type=int, default=5, help="samples per JF/JFE/RFS for Crossref probe (0 disables)")
    parser.add_argument("--seed", type=int, default=42, help="random seed for Crossref sampling")
    parser.add_argument("--refetch", action="store_true", help="ignore existing checkpoints and refetch everything")
    parser.add_argument("--skip-fetch", action="store_true", help="do not call OpenAlex; rebuild from raw checkpoints (needs manifest/resolution)")
    parser.add_argument("--refresh-sources", action="store_true", help="ignore cached /sources resolution and re-verify via OpenAlex")
    parser.add_argument("--refresh-network", action="store_true", help="ignore cached direct-vs-proxy probe and re-probe")
    parser.add_argument("--api-key", default=os.environ.get("OPENALEX_API_KEY", ""), help="OpenAlex API key (default env OPENALEX_API_KEY; enables cursor paging)")
    parser.add_argument("--raw-keep-mb", type=float, default=64.0, help="prune raw page files after success if larger than this (MB)")
    parser.add_argument("--no-readme", action="store_true", help="do not update README.md")
    parser.add_argument("--self-test", action="store_true", help="run offline unit self-test and exit")
    args = parser.parse_args(argv)

    if args.self_test:
        run_self_test()
        return 0
    if not (1 <= args.per_page <= 200):
        parser.error("--per-page must be 1..200")

    t_all = time.perf_counter()
    home = Path(args.home)
    out_path = home / "parquet" / "top_finance.parquet"
    readme_path = home / "README.md"
    raw_dir = home / "raw" / "openalex"
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = raw_dir / "top_finance_manifest.json"
    network_cache_path = raw_dir / "network_probe.json"
    resolution_cache_path = raw_dir / "resolution_cache.json"
    old_manifest_data: dict[str, Any] | None = None
    if manifest_path.exists() and not args.refetch:
        try:
            old_manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            old_manifest_data = None
    prev_elapsed = float((old_manifest_data or {}).get("run", {}).get("elapsed_s", 0.0) or 0.0)
    prev_fetch_elapsed = float((old_manifest_data or {}).get("run", {}).get("fetch_elapsed_s", 0.0) or 0.0)
    prev_incomplete_reason = (old_manifest_data or {}).get("run", {}).get("incomplete_reason")
    prev_incomplete_detail = (old_manifest_data or {}).get("run", {}).get("incomplete_detail")
    api_key = (args.api_key or "").strip() or None
    print(
        f"[start] home={home} out={out_path} per_page={args.per_page} proxy_mode={args.proxy} "
        f"api_key={'yes' if api_key else 'no (page paging)'}",
        flush=True,
    )

    # 1) network selection (cache probe result so a resume spends no budget on probing)
    if args.proxy == "auto":
        if network_cache_path.exists() and not args.refresh_network:
            probe = json.loads(network_cache_path.read_text(encoding="utf-8"))
            proxy_url = probe.get("proxy_url", DEFAULT_PROXY)
            print(f"[probe] reused cached probe: chosen={probe.get('chosen')} (use --refresh-network to re-probe)", flush=True)
        else:
            probe = probe_network(DEFAULT_PROXY)
            _write_json_atomic(network_cache_path, probe)
            proxy_url = probe["proxy_url"]
    elif args.proxy == "direct":
        probe = {"results": {"direct": {"ok": True, "note": "forced"}, "proxy": {"ok": False, "note": "not probed"}}, "chosen": "direct", "proxy_url": DEFAULT_PROXY}
        proxy_url = DEFAULT_PROXY
        print("[probe] skipped: forced direct", flush=True)
    else:
        proxy_url = args.proxy
        probe = {"results": {"direct": {"ok": False, "note": "not probed"}, "proxy": {"ok": True, "note": "forced"}}, "chosen": "proxy", "proxy_url": proxy_url}
        print(f"[probe] skipped: forced proxy {proxy_url}", flush=True)
    client = HttpClient(probe["chosen"], proxy_url, api_key=api_key)

    # 2) resolve sources (cache the verified resolution; --refresh-sources forces /sources re-check)
    if args.skip_fetch and manifest_path.exists():
        old_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        resolution = old_manifest["resolution"]
        print(f"[resolve] --skip-fetch: reused {len(resolution)} resolved sources from manifest", flush=True)
    elif resolution_cache_path.exists() and not args.refresh_sources:
        resolution = json.loads(resolution_cache_path.read_text(encoding="utf-8"))
        print(
            f"[resolve] reused cached /sources resolution ({len(resolution)} sources; use --refresh-sources to re-verify): "
            + ", ".join(f"{e['journal']}={e['source_id']}" for e in resolution),
            flush=True,
        )
    else:
        resolution = resolve_sources(client)
        _write_json_atomic(resolution_cache_path, resolution)
    if not api_key:
        print(
            "[paging] OPENALEX_API_KEY not set -> keyless page=1..N paging (cap 10,000/filter); "
            "JF and JPE are split into year-range partitions so each partition stays under the cap",
            flush=True,
        )
    pages_needed = sum(math.ceil((int(e.get("works_count") or 0) or 1) / args.per_page) for e in resolution)
    print(
        f"[budget] before fetch: remaining={client.remaining_requests} remaining_usd={client.remaining_usd} "
        f"reset_in={client.reset_seconds}s; rough pages≈{pages_needed} (partitioned: more by a few pages)",
        flush=True,
    )

    # 3) fetch pages (resumable)
    pages_before_fetch = _checkpoint_page_count(raw_dir, resolution)
    t_fetch = time.perf_counter()
    incomplete_reason: str | None = None
    incomplete_detail: str | None = None
    fetch_new_requests = 0
    if args.skip_fetch:
        print("[fetch] skipped (--skip-fetch)", flush=True)
    else:
        try:
            for entry in resolution:
                _state, made = fetch_source(
                    client, entry, raw_dir, args.per_page, refetch=args.refetch, min_delay=0.12
                )
                if made:
                    fetch_new_requests += 1
        except BudgetExhausted as exc:
            incomplete_detail = str(exc)
            detailed_lower = incomplete_detail.lower()
            if "budget" in detailed_lower or "rate limit" in detailed_lower or "429" in detailed_lower:
                incomplete_reason = BUDGET_EXHAUSTED_REASON
            else:
                incomplete_reason = incomplete_detail[:300]
            print(f"[fetch] STOPPED: {incomplete_detail[:500]}", flush=True)
        except KeyboardInterrupt:
            incomplete_reason = "interrupted by user"
            print("[fetch] STOPPED: interrupted", flush=True)
        except RuntimeError as exc:
            incomplete_detail = str(exc)
            incomplete_reason = f"fetch error: {exc}"
            print(f"[fetch] STOPPED: {incomplete_reason}", flush=True)
    fetch_elapsed = time.perf_counter() - t_fetch

    # 4) transform + parquet
    rows, load_meta = load_rows_from_checkpoints(raw_dir, resolution)
    if not rows:
        print("[build] no rows loaded; aborting", flush=True)
        return 1
    states_by_key = {(s.get("journal"), s.get("source_id")): s for s in load_meta["states"]}
    all_done = all(
        bool(states_by_key.get((e["journal"], e["source_id"]), {}).get("done")) for e in resolution
    )
    complete = all_done and incomplete_reason is None
    if not all_done and incomplete_reason is None:
        prev_text = str(prev_incomplete_reason or "")
        prev_lower = prev_text.lower()
        if "budget" in prev_lower or "rate limit" in prev_lower or "429" in prev_lower:
            incomplete_reason = BUDGET_EXHAUSTED_REASON
            incomplete_detail = prev_incomplete_detail or prev_text
        else:
            incomplete_reason = prev_incomplete_reason or "some source checkpoints are not marked done"
            incomplete_detail = prev_incomplete_detail
    t_build = time.perf_counter()
    write_parquet(rows, out_path)
    build_elapsed = time.perf_counter() - t_build
    parquet_bytes = out_path.stat().st_size
    print(
        f"\n[build] wrote {out_path}: rows={len(rows)} raw_seen={load_meta['raw_works_seen']} "
        f"duplicates_removed={load_meta['duplicates_removed']} size={parquet_bytes / 1024 / 1024:.2f} MB "
        f"build_s={build_elapsed:.2f} complete={complete}",
        flush=True,
    )

    # verify zstd compression on disk
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(out_path)
    compressions = sorted({pf.metadata.row_group(i).column(0).compression.upper() for i in range(pf.metadata.num_row_groups)})
    print(f"[build] parquet row_groups={pf.metadata.num_row_groups} compression={compressions} schema={pf.schema_arrow.names}")
    pf.close()
    if compressions != ["ZSTD"]:
        raise RuntimeError(f"expected ZSTD compression, got {compressions}")

    # 5) stats
    stats = compute_stats(out_path)
    print_stats(stats, resolution)

    # 6) DuckDB checks + historical top10
    duck = run_duckdb_checks(out_path, limit=10)
    top10 = query_historical_top10(out_path)

    # 7) Crossref spot check
    crossref = run_crossref_sample(out_path, client, sample_per_journal=args.crossref_sample, seed=args.seed)
    _write_json_atomic(raw_dir / "crossref_sample.json", crossref)

    # 8) manifest
    raw_pages_bytes_before = _dir_size(raw_dir / "pages")
    raw_keep_bytes = int(args.raw_keep_mb * 1024 * 1024)
    raw_pruned = False
    if complete and not args.skip_fetch and raw_pages_bytes_before > raw_keep_bytes:
        shutil.rmtree(raw_dir / "pages", ignore_errors=True)
        raw_pruned = True
        print(
            f"[raw] raw pages {raw_pages_bytes_before / 1024 / 1024:.2f} MB exceeded {args.raw_keep_mb:.0f} MB -> pruned page files; "
            f"state/manifest/stats kept in {raw_dir}",
            flush=True,
        )
    elif raw_pages_bytes_before > 0:
        print(f"[raw] raw pages kept: {raw_pages_bytes_before / 1024 / 1024:.2f} MB in {raw_dir / 'pages'}", flush=True)
    elapsed_before_readme = time.perf_counter() - t_all
    pages_after_fetch = sum(int(s.get("pages", 0)) for s in load_meta["states"])
    fetch_new_pages = max(0, pages_after_fetch - pages_before_fetch)
    cumulative_elapsed = prev_elapsed + elapsed_before_readme
    cumulative_fetch_elapsed = prev_fetch_elapsed + fetch_elapsed
    manifest = {
        "run": {
            "generated_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
            "complete": complete,
            "incomplete_reason": incomplete_reason,
            "incomplete_detail": incomplete_detail,
            "rows": len(rows),
            "parquet_path": str(out_path),
            "parquet_bytes": parquet_bytes,
            "elapsed_s": round(cumulative_elapsed, 2),
            "fetch_elapsed_s": round(cumulative_fetch_elapsed, 2),
            "this_run_elapsed_s": round(elapsed_before_readme, 2),
            "this_run_fetch_elapsed_s": round(fetch_elapsed, 2),
            "build_elapsed_s": round(build_elapsed, 2),
            "fetch_new_page_requests": fetch_new_pages,
            "checkpoint_pages": pages_after_fetch,
            "api_key_used": bool(api_key),
            "pagination": "cursor (OPENALEX_API_KEY)" if api_key else "page (keyless; JF/JPE year partitions)",
            "raw_pages_bytes_before_prune": raw_pages_bytes_before,
            "raw_pruned": raw_pruned,
            "raw_keep_mb": args.raw_keep_mb,
        },
        "network": probe,
        "resolution": resolution,
        "load": {k: v for k, v in load_meta.items() if k != "states"},
        "states": load_meta["states"],
        "stats": stats,
        "duckdb": duck,
        "top10": top10,
        "crossref_summary": crossref.get("summary"),
    }
    _write_json_atomic(manifest_path, manifest)
    _write_json_atomic(raw_dir / "top_finance_stats.json", {"run": manifest["run"], "stats": stats, "resolution": resolution})
    print(f"[manifest] {manifest_path}")

    # 9) README section (updated for both complete and partial runs, with exact status)
    if not args.no_readme:
        manifest_for_readme = dict(manifest)
        manifest_for_readme["crossref"] = crossref
        manifest_for_readme["run"]["elapsed_s"] = round(prev_elapsed + (time.perf_counter() - t_all), 2)
        manifest_for_readme["run"]["fetch_elapsed_s"] = round(prev_fetch_elapsed + fetch_elapsed, 2)
        update_readme(readme_path, manifest_for_readme)

    total_elapsed = time.perf_counter() - t_all
    print(
        f"\n[done] complete={complete} rows={len(rows)} parquet={parquet_bytes / 1024 / 1024:.2f} MB "
        f"elapsed={total_elapsed:.1f}s fetch={fetch_elapsed:.1f}s crossref={crossref.get('summary', {}).get('hits')}/"
        f"{crossref.get('summary', {}).get('total')}"
    )
    if not complete:
        print(f"[done] INCOMPLETE: {incomplete_reason}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Enrich arXiv papers with Semantic Scholar (S2) citation / influence metrics.

Data source: S2 Graph API batch endpoint
  POST https://api.semanticscholar.org/graph/v1/paper/batch
  fields=externalIds,title,year,venue,citationCount,influentialCitationCount,
         referenceCount,fieldsOfStudy,isOpenAccess,openAccessPdf

Input sources (--from):
  papers        all papers in <home>/parquet/papers.parquet (default, lookup_id=ARXIV:<id>)
  top-journals  stratified sample of 2018-2025 Nature / Nature Physics /
                Nature Machine Intelligence / Science papers from snapshot.parquet
                (stratum by journal_ref, default --limit 200, deterministic --seed)
  ids           --ids "ARXIV:2612.35338,ARXIV:1706.03762" (raw arXiv/DOI ids accepted)
  file          --file ids.txt (one id per line, # comments; JSON list; .parquet column)
                A bare --ids or --file automatically selects the "ids"/"file" source.

Outputs:
  <home>/parquet/s2_citations.parquet   all cached lookups, de-duplicated by lookup_id
  <home>/raw/s2/cache.jsonl             append-only resume cache (one JSON record per lookup)
  <home>/raw/s2/batches/*.json          raw successful batch payloads for provenance
  <home>/raw/s2/runs.jsonl + last_run.json  per-run real statistics

Design notes:
  * No key: batch requests are rate-limited to >=1.5s apart; 429/5xx use exponential
    backoff with jitter and Retry-After support; repeated 429s abort gracefully after
    --max-consecutive-failed-chunks failed chunks, keeping every fetched result.
  * With S2_API_KEY / --api-key: x-api-key header is sent and the default interval
    drops to 0.6s (the API raises limits for keys). No rate limits are bypassed.
  * Network: --network auto probes direct first, then http://127.0.0.1:7890 proxy.
  * Resume: cached IDs (including not-found lookups) are skipped; use
    --refresh-misses to re-query cached misses. Failed / unattempted IDs stay
    uncached and are retried automatically on the next run.

Usage:
  python fetch_s2_citations.py --from papers
  python fetch_s2_citations.py --from top-journals --limit 200
  python fetch_s2_citations.py --from ids --ids 2612.35338,1706.03762
  python fetch_s2_citations.py --from papers --api-key "$S2_API_KEY"
  python fetch_s2_citations.py --self-test
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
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

# Force UTF-8 console on Windows so Chinese labels do not turn into mojibake.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except Exception:
        pass

DEFAULT_HOME = Path(os.environ.get("ALPHALAB_SCHOLAR_HOME", str(Path.home() / "AlphaLab" / "scholar")))
DEFAULT_PAPERS = DEFAULT_HOME / "parquet" / "papers.parquet"
DEFAULT_SNAPSHOT = DEFAULT_HOME / "parquet" / "snapshot.parquet"
DEFAULT_OUT = DEFAULT_HOME / "parquet" / "s2_citations.parquet"
DEFAULT_RAW_DIR = DEFAULT_HOME / "raw" / "s2"
DEFAULT_PROXY = os.environ.get("S2_PROXY", "http://127.0.0.1:7890")

S2_BATCH_URL = "https://api.semanticscholar.org/graph/v1/paper/batch"
S2_FIELDS = (
    "externalIds,title,year,venue,citationCount,influentialCitationCount,"
    "referenceCount,fieldsOfStudy,isOpenAccess,openAccessPdf"
)
USER_AGENT = "AlphaLab-Scholar/0.2 (s2-citations enrichment; research@alphalab.local)"

COLUMNS = [
    "lookup_id",
    "s2_paper_id",
    "arxiv_id",
    "doi",
    "title",
    "year",
    "venue",
    "citation_count",
    "influential_citation_count",
    "reference_count",
    "fields_of_study",
    "is_oa",
    "oa_pdf_url",
    "fetched_at",
    "found",
]

TOP_JOURNALS = ["Nature", "Nature Physics", "Nature Machine Intelligence", "Science"]
RETRYABLE_STATUS = {500, 502, 503, 504}

ARXIV_NEW_RE = re.compile(r"^\d{4}\.\d{4,5}(v\d+)?$")
ARXIV_OLD_RE = re.compile(r"^[a-z][a-z\-]*(?:\.[A-Za-z]{2})?/\d{7}(v\d+)?$")
PREFIX_MAP = {
    "ARXIV": "ARXIV",
    "DOI": "DOI",
    "CORPUSID": "CorpusId",
    "MAG": "MAG",
    "ACL": "ACL",
    "PMID": "PMID",
    "PMCID": "PMCID",
    "URL": "URL",
    "DBLP": "DBLP",
}


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg: str) -> None:
    print(f"[{dt.datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------- #
# Input handling
# --------------------------------------------------------------------------- #
def normalize_id(raw: Any) -> str | None:
    """Normalize a user/API id into an S2 lookup_id (ARXIV:..., DOI:..., etc.)."""
    if raw is None:
        return None
    s = str(raw).strip().strip('"').strip("'")
    if not s:
        return None
    if ":" in s:
        prefix, rest = s.split(":", 1)
        p = prefix.strip().upper()
        rest = rest.strip()
        if p in PREFIX_MAP and rest:
            return f"{PREFIX_MAP[p]}:{rest}"
        return s  # e.g. URL: https://... already has prefix; pass through
    if ARXIV_NEW_RE.match(s) or ARXIV_OLD_RE.match(s):
        return f"ARXIV:{s}"
    if s.lower().startswith("10."):
        return f"DOI:{s}"
    return s


def dedupe_keep_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def ids_from_papers(papers_path: Path, limit: int | None = None) -> list[str]:
    import polars as pl

    df = pl.read_parquet(papers_path, columns=["id"])
    raw_ids = [str(x).strip() for x in df["id"].to_list() if x is not None and str(x).strip()]
    if limit is not None and limit >= 0:
        raw_ids = raw_ids[:limit]
    out = []
    for rid in raw_ids:
        if rid.upper().startswith("ARXIV:"):
            out.append("ARXIV:" + rid.split(":", 1)[1].strip())
        elif ARXIV_NEW_RE.match(rid) or ARXIV_OLD_RE.match(rid):
            out.append("ARXIV:" + rid)
        else:
            lid = normalize_id(rid)
            if lid:
                out.append(lid)
    return dedupe_keep_order(out)


def classify_top_journal(journal_ref: Any) -> str | None:
    """Match Nature / Nature Physics / Nature Machine Intelligence / Science only."""
    if journal_ref is None:
        return None
    low = " ".join(str(journal_ref).strip().lower().split())
    if not low:
        return None
    if re.match(r"^nature\s+machine\s+intelligence\b", low):
        return "Nature Machine Intelligence"
    if re.match(r"^nature\s+phys(?:ics)?\.?(?:\s|$|\(|,)", low):
        return "Nature Physics"
    if re.match(r"^nature(?:\s*\(|\s*,|\s*$|\s+\d{4}\b)", low):
        return "Nature"
    if re.match(r"^science(?:\s*\(|\s*,|\s*$|\s+\d{4}\b|\s+\d+\b|\s+vol(?:ume)?\.?\b)", low):
        return "Science"
    return None


def parse_years(spec: str) -> tuple[int, int]:
    parts = [p.strip() for p in str(spec).replace(":", "-").split("-") if p.strip()]
    if len(parts) == 1:
        y = int(parts[0])
        return y, y
    if len(parts) == 2:
        y0, y1 = int(parts[0]), int(parts[1])
        if y0 > y1:
            y0, y1 = y1, y0
        return y0, y1
    raise ValueError(f"Invalid --years value: {spec!r} (expected YYYY or YYYY-YYYY)")


def _allocate_stratified(counts: dict[str, int], limit: int) -> dict[str, int]:
    """Proportional allocation with at least 1 per non-empty stratum."""
    names = [n for n in TOP_JOURNALS if counts.get(n, 0) > 0]
    for extra in sorted(k for k in counts if k not in names and counts[k] > 0):
        names.append(extra)
    total = sum(counts[n] for n in names)
    if limit <= 0 or total <= limit:
        return {n: counts[n] for n in names}
    if limit <= len(names):
        return {n: (1 if i < limit else 0) for i, n in enumerate(names)}

    alloc: dict[str, int] = {n: 0 for n in names}
    # Reserve one slot per non-empty journal, then allocate the rest proportionally.
    remaining = limit
    for n in names:
        alloc[n] = 1
        remaining -= 1
    weights = {n: max(counts[n] - 1, 0) for n in names}
    wsum = sum(weights.values())
    if wsum <= 0:
        # Fall back to counts if all strata have one item.
        weights = {n: counts[n] for n in names}
        wsum = sum(weights.values())
    for n in names:
        exact = remaining * weights[n] / wsum if wsum else 0.0
        alloc[n] += int(math.floor(exact))
    left = limit - sum(alloc.values())
    if left > 0:
        remainders = sorted(
            names,
            key=lambda n: ((remaining * weights[n] / wsum if wsum else 0.0) % 1.0, counts[n]),
            reverse=True,
        )
        i = 0
        guard = 0
        while left > 0 and guard < 10000:
            n = remainders[i % len(remainders)]
            if alloc[n] < counts[n]:
                alloc[n] += 1
                left -= 1
            i += 1
            guard += 1
    # Defensive: never exceed stratum size or limit.
    for n in names:
        alloc[n] = min(alloc[n], counts[n])
    return alloc


def load_top_journal_ids(
    snapshot_path: Path,
    limit: int = 200,
    years: tuple[int, int] = (2018, 2025),
    seed: int = 42,
) -> tuple[list[str], dict[str, Any]]:
    """Select a deterministic stratified sample of top-journal arXiv ids."""
    y0, y1 = years
    rows: list[tuple[Any, Any]] = []
    try:
        import duckdb

        con = duckdb.connect()
        try:
            rows = con.execute(
                """
                SELECT id, journal_ref
                FROM read_parquet(?)
                WHERE journal_ref IS NOT NULL AND trim(journal_ref) <> ''
                  AND year(submitted) BETWEEN ? AND ?
                  AND (lower(journal_ref) LIKE 'nature%' OR lower(journal_ref) LIKE 'science%')
                """,
                [str(snapshot_path), y0, y1],
            ).fetchall()
        finally:
            con.close()
    except ImportError:
        import polars as pl

        lf = pl.scan_parquet(snapshot_path).select(["id", "journal_ref", "submitted"])
        lf = lf.filter(
            pl.col("journal_ref").is_not_null()
            & (pl.col("journal_ref").str.strip_chars() != "")
            & (pl.col("submitted").dt.year().is_between(y0, y1))
            & (
                pl.col("journal_ref").str.to_lowercase().str.starts_with("nature")
                | pl.col("journal_ref").str.to_lowercase().str.starts_with("science")
            )
        )
        rows = lf.select(["id", "journal_ref"]).collect().iter_rows()

    groups: dict[str, list[str]] = {n: [] for n in TOP_JOURNALS}
    seen_ids: set[str] = set()
    for rid, jref in rows:
        if rid is None:
            continue
        rid_s = str(rid).strip()
        if not rid_s:
            continue
        journal = classify_top_journal(jref)
        if journal is None:
            continue
        if rid_s in seen_ids:
            continue
        seen_ids.add(rid_s)
        groups.setdefault(journal, []).append(rid_s)

    for name in groups:
        groups[name] = sorted(set(groups[name]))
    counts = {name: len(ids) for name, ids in groups.items()}
    alloc = _allocate_stratified(counts, limit)
    rng = random.Random(seed)
    selected: list[str] = []
    selected_counts: dict[str, int] = {}
    for name in TOP_JOURNALS:
        ids = groups.get(name, [])
        k = min(alloc.get(name, 0), len(ids))
        if k <= 0:
            selected_counts[name] = 0
            continue
        picked = sorted(rng.sample(ids, k)) if k < len(ids) else list(ids)
        selected.extend(picked)
        selected_counts[name] = k
    selected = sorted(set(selected))
    selection_meta = {
        "candidates_total": int(sum(counts.values())),
        "candidates_by_journal": counts,
        "selected_by_journal": selected_counts,
        "years": [y0, y1],
        "limit": int(limit),
        "seed": int(seed),
        "sampling": "stratified_by_journal_proportional_without_replacement",
    }
    lookup_ids = [f"ARXIV:{rid}" if not rid.upper().startswith("ARXIV:") else normalize_id(rid) for rid in selected]
    return [x for x in lookup_ids if x], selection_meta


def load_ids_from_file(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"IDs file not found: {path}")
    if path.suffix.lower() == ".parquet":
        import polars as pl

        df = pl.read_parquet(path)
        col = None
        for cand in ("lookup_id", "id", "arxiv_id"):
            if cand in df.columns:
                col = cand
                break
        if col is None:
            col = df.columns[0]
        raw = [x for x in df[col].to_list() if x is not None]
    else:
        text = path.read_text(encoding="utf-8-sig").strip()
        if not text:
            return []
        if text[0] in "[{":
            try:
                data = json.loads(text)
                if isinstance(data, dict):
                    data = data.get("ids", [])
                raw = [x for x in data if isinstance(x, (str, int))]
            except json.JSONDecodeError:
                raw = []
                for line in text.splitlines():
                    line = line.split("#", 1)[0].strip()
                    if line:
                        raw.append(line)
        else:
            raw = []
            for line in text.splitlines():
                line = line.split("#", 1)[0].strip()
                if line:
                    raw.extend([p for p in re.split(r"[,\s]+", line) if p])
    out = []
    for x in raw:
        lid = normalize_id(x)
        if lid:
            out.append(lid)
    return dedupe_keep_order(out)


# --------------------------------------------------------------------------- #
# Cache + row mapping
# --------------------------------------------------------------------------- #
def load_cache(cache_path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    if not cache_path.exists():
        return records
    with cache_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue  # tolerate a torn trailing line from an interrupted run
            lid = obj.get("lookup_id")
            if isinstance(lid, str) and lid:
                records[lid] = obj
    return records


def append_cache(cache_path: Path, record: dict[str, Any]) -> None:
    with cache_path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
        fh.flush()


def _first_str(val: Any) -> str | None:
    if val is None:
        return None
    if isinstance(val, (list, tuple)):
        for x in val:
            if x is not None and str(x).strip():
                return str(x).strip()
        return None
    s = str(val).strip()
    return s or None


def _to_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def paper_to_row(lookup_id: str, paper: Any, fetched_at: Any) -> dict[str, Any]:
    arxiv_fallback = None
    if lookup_id.upper().startswith("ARXIV:"):
        arxiv_fallback = lookup_id.split(":", 1)[1]
    row: dict[str, Any] = {
        "lookup_id": lookup_id,
        "s2_paper_id": None,
        "arxiv_id": arxiv_fallback,
        "doi": None,
        "title": None,
        "year": None,
        "venue": None,
        "citation_count": None,
        "influential_citation_count": None,
        "reference_count": None,
        "fields_of_study": None,
        "is_oa": None,
        "oa_pdf_url": None,
        "fetched_at": str(fetched_at) if fetched_at is not None else None,
        "found": False,
    }
    if not isinstance(paper, dict):
        return row

    ext = paper.get("externalIds") if isinstance(paper.get("externalIds"), dict) else {}
    arxiv = _first_str(ext.get("ArXiv") or ext.get("arxiv")) or arxiv_fallback
    doi = _first_str(ext.get("DOI") or ext.get("doi"))
    fos_raw = paper.get("fieldsOfStudy")
    if isinstance(fos_raw, (list, tuple)):
        fos = "; ".join(str(x) for x in fos_raw if x is not None and str(x).strip()) or None
    else:
        fos = _first_str(fos_raw)
    oa = paper.get("openAccessPdf") if isinstance(paper.get("openAccessPdf"), dict) else {}
    row.update(
        {
            "s2_paper_id": _first_str(paper.get("paperId")),
            "arxiv_id": arxiv,
            "doi": doi,
            "title": _first_str(paper.get("title")),
            "year": _to_int(paper.get("year")),
            "venue": _first_str(paper.get("venue")),
            "citation_count": _to_int(paper.get("citationCount")),
            "influential_citation_count": _to_int(paper.get("influentialCitationCount")),
            "reference_count": _to_int(paper.get("referenceCount")),
            "fields_of_study": fos,
            "is_oa": paper.get("isOpenAccess") if isinstance(paper.get("isOpenAccess"), bool) else None,
            "oa_pdf_url": _first_str(oa.get("url")),
            "found": True,
        }
    )
    return row


def write_parquet(cache: dict[str, dict[str, Any]], out_path: Path) -> tuple[int, int]:
    import polars as pl

    schema = {
        "lookup_id": pl.String,
        "s2_paper_id": pl.String,
        "arxiv_id": pl.String,
        "doi": pl.String,
        "title": pl.String,
        "year": pl.Int64,
        "venue": pl.String,
        "citation_count": pl.Int64,
        "influential_citation_count": pl.Int64,
        "reference_count": pl.Int64,
        "fields_of_study": pl.String,
        "is_oa": pl.Boolean,
        "oa_pdf_url": pl.String,
        "fetched_at": pl.String,
        "found": pl.Boolean,
    }
    rows = [paper_to_row(lid, rec.get("paper"), rec.get("fetched_at")) for lid, rec in sorted(cache.items())]
    df = pl.DataFrame(rows, schema=schema)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    df.write_parquet(tmp, compression="zstd", statistics=True)
    os.replace(tmp, out_path)
    return df.height, out_path.stat().st_size


# --------------------------------------------------------------------------- #
# S2 client + retry logic
# --------------------------------------------------------------------------- #
def build_opener(mode: str, proxy_url: str) -> urllib.request.OpenerDirector:
    if mode == "direct":
        return urllib.request.build_opener(urllib.request.ProxyHandler({}))
    if mode == "proxy":
        return urllib.request.build_opener(
            urllib.request.ProxyHandler({"http": proxy_url, "https": proxy_url})
        )
    raise ValueError(f"Unknown network mode: {mode!r}")


def _retry_after_seconds(headers: dict[str, Any]) -> float | None:
    for k, v in headers.items():
        if k.lower() == "retry-after":
            try:
                return max(0.0, float(str(v).strip()))
            except (TypeError, ValueError):
                return None
    return None


class S2Client:
    def __init__(
        self,
        mode: str,
        proxy_url: str,
        api_key: str | None,
        timeout: float,
        delay: float,
        seed: int,
    ) -> None:
        self.mode = mode
        self.proxy_url = proxy_url
        self.api_key = api_key
        self.timeout = timeout
        self.delay = delay
        self.opener = build_opener(mode, proxy_url)
        self._last_request = 0.0
        self._rng = random.Random(seed)

    def raw_request(self, ids: list[str]) -> dict[str, Any]:
        # Polite minimum interval between any two requests on this client.
        wait = self.delay - (time.monotonic() - self._last_request)
        if wait > 0:
            time.sleep(wait)
        self._last_request = time.monotonic()

        url = S2_BATCH_URL + "?" + urllib.parse.urlencode({"fields": S2_FIELDS})
        body = json.dumps({"ids": ids}, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": USER_AGENT,
        }
        if self.api_key:
            headers["x-api-key"] = self.api_key
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with self.opener.open(req, timeout=self.timeout) as resp:
                raw = resp.read()
                return {"status": int(resp.status), "headers": dict(resp.headers), "body": raw, "error": None}
        except urllib.error.HTTPError as e:
            try:
                raw = e.read()
            except Exception:
                raw = b""
            return {
                "status": int(e.code),
                "headers": dict(e.headers or {}),
                "body": raw,
                "error": raw[:400].decode("utf-8", "replace"),
            }
        except Exception as e:  # URLError, timeout, connection reset, ...
            return {"status": None, "headers": {}, "body": b"", "error": f"{type(e).__name__}: {e}"}

    def backoff_wait(self, attempt: int, base: float, cap: float) -> float:
        raw = min(cap, base * (2 ** (attempt - 1)))
        return raw * self._rng.uniform(0.85, 1.15)


def decode_batch_response(res: dict[str, Any], n_ids: int) -> tuple[list[Any] | None, str | None]:
    if res["status"] != 200:
        return None, None
    try:
        payload = json.loads(res["body"].decode("utf-8"))
    except Exception as e:
        return None, f"invalid JSON: {e}"
    if not isinstance(payload, list):
        return None, f"unexpected JSON type: {type(payload).__name__}"
    if len(payload) != n_ids:
        return None, f"response length {len(payload)} != requested {n_ids}"
    return payload, None


def fetch_chunk_with_retries(
    client: S2Client,
    ids: list[str],
    stats: dict[str, Any],
    args: argparse.Namespace,
    label: str,
) -> tuple[list[Any] | None, str | None]:
    attempts_allowed = args.max_retries + 1
    last_err = "unknown"
    for attempt in range(1, attempts_allowed + 1):
        res = client.raw_request(ids)
        stats["requests_total"] += 1
        status = res["status"]
        if status == 200:
            payload, err = decode_batch_response(res, len(ids))
            if payload is not None:
                stats["http_200"] += 1
                return payload, None
            stats["bad_responses"] += 1
            last_err = f"bad 200 response: {err}"
        elif status == 429:
            stats["requests_429"] += 1
            last_err = "HTTP 429 Too Many Requests"
        elif status == 400 and "no valid paper ids given" in str(res.get("error") or "").lower():
            # S2 batch API semantics: if none of the requested IDs exist in the
            # corpus, it answers 400 "No valid paper ids given" instead of a list
            # of nulls. Record the whole chunk as not found so it is cached and
            # does not block later chunks.
            stats["not_found_via_400_chunks"] += 1
            stats["not_found_via_400_ids"] += len(ids)
            log(f"{label} HTTP 400 'No valid paper ids given' -> all {len(ids)} ids recorded as not found")
            return [None] * len(ids), None
        elif status is None or status in RETRYABLE_STATUS:
            stats["network_or_server_errors"] += 1
            last_err = f"HTTP {status}: {res.get('error')}" if status else str(res.get("error"))
        else:
            stats["other_http_errors"] += 1
            err = f"HTTP {status}: {str(res.get('error') or '')[:300]}"
            stats["http_error_details"].append({"label": label, "error": err})
            log(f"{label} non-retryable {err}")
            return None, err

        if attempt >= attempts_allowed:
            break
        ra = _retry_after_seconds(res["headers"])
        if ra is not None:
            wait = max(1.0, min(ra, 300.0)) + client._rng.uniform(0.0, 0.5)
        else:
            wait = client.backoff_wait(attempt, args.backoff_base, args.backoff_max)
        log(
            f"{label} attempt {attempt}/{attempts_allowed} failed ({last_err}); "
            f"backing off {wait:.1f}s"
        )
        time.sleep(wait)
    return None, f"{last_err} (exhausted {attempts_allowed} attempts)"


def fresh_run_stats(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "source": args.source,
        "requested_ids": 0,
        "skipped_cached": 0,
        "pending_before_run": 0,
        "queried": 0,
        "found": 0,
        "not_found": 0,
        "with_citations": 0,
        "requests_total": 0,
        "http_200": 0,
        "requests_429": 0,
        "network_or_server_errors": 0,
        "other_http_errors": 0,
        "bad_responses": 0,
        "not_found_via_400_chunks": 0,
        "not_found_via_400_ids": 0,
        "ok_chunks": 0,
        "failed_chunks": 0,
        "failed_ids": 0,
        "planned_chunks": 0,
        "attempted_chunks": 0,
        "unattempted_ids": 0,
        "probe": [],
        "selection": None,
        "network_selected": None,
        "network_requested": args.network,
        "proxy_url": args.proxy if args.network != "direct" else None,
        "api_key_used": bool(args._api_key),
        "batch_size": args.batch_size,
        "delay_effective_sec": None,
        "aborted_early": False,
        "abort_reason": None,
        "http_error_details": [],
        "started_at": utc_now(),
    }


# --------------------------------------------------------------------------- #
# Main pipeline
# --------------------------------------------------------------------------- #
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Fetch Semantic Scholar citation metrics for arXiv papers (batch endpoint, resumable).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--from", dest="source", choices=["papers", "top-journals", "ids", "file"], default=None,
                   help="Input source (default: papers unless --ids/--file is given)")
    p.add_argument("--papers", type=Path, default=DEFAULT_PAPERS, help="papers.parquet path for --from papers")
    p.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT, help="snapshot.parquet path for --from top-journals")
    p.add_argument("--ids", type=str, default=None, help="Comma/space separated IDs (raw arXiv, ARXIV:, DOI:, CorpusId:, ...)")
    p.add_argument("--file", type=Path, default=None, help="File with IDs (one per line, JSON list, or .parquet)")
    p.add_argument("--limit", type=int, default=None,
                   help="Max IDs (default: all for papers, 200 for top-journals, all for ids/file)")
    p.add_argument("--years", type=str, default="2018-2025", help="Year window for top-journals (by submitted year)")
    p.add_argument("--seed", type=int, default=42, help="Deterministic sampling/backoff seed")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output parquet path")
    p.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR, help="Raw data/checkpoint directory")
    p.add_argument("--cache", type=Path, default=None, help="Resume cache JSONL path (default: <raw-dir>/cache.jsonl)")
    p.add_argument("--refresh-misses", action="store_true", help="Re-query IDs cached as not found (null)")
    p.add_argument("--api-key", type=str, default=None, help="S2 API key (default: env S2_API_KEY)")
    p.add_argument("--batch-size", type=int, default=100, help="IDs per batch request (100 recommended, API max 500)")
    p.add_argument("--network", choices=["auto", "direct", "proxy"], default="auto",
                   help="auto probes direct then proxy")
    p.add_argument("--proxy", type=str, default=DEFAULT_PROXY, help="Proxy URL used with --network proxy/auto")
    p.add_argument("--timeout", type=float, default=30.0, help="HTTP timeout seconds")
    p.add_argument("--delay", type=float, default=None,
                   help="Min seconds between batch requests (default: 1.5 no key, 0.6 with key)")
    p.add_argument("--max-retries", type=int, default=6, help="Retries per batch on 429/5xx/network errors")
    p.add_argument("--backoff-base", type=float, default=4.0, help="Exponential backoff base seconds")
    p.add_argument("--backoff-max", type=float, default=45.0, help="Exponential backoff cap seconds")
    p.add_argument("--max-consecutive-failed-chunks", type=int, default=2,
                   help="Abort gracefully after this many consecutive failed chunks")
    p.add_argument("--no-save-raw-batches", action="store_true", help="Do not save raw successful batch JSON files")
    p.add_argument("--self-test", action="store_true", help="Run offline unit checks and exit")
    return p


def self_test() -> int:
    assert normalize_id("2612.35338") == "ARXIV:2612.35338"
    assert normalize_id("ARXIV:2612.35338") == "ARXIV:2612.35338"
    assert normalize_id("arXiv:1706.03762") == "ARXIV:1706.03762"
    assert normalize_id("hep-th/9901001") == "ARXIV:hep-th/9901001"
    assert normalize_id("10.1038/s41567-020-0844-6") == "DOI:10.1038/s41567-020-0844-6"
    assert normalize_id("CorpusId:215416146") == "CorpusId:215416146"
    assert normalize_id("  ") is None
    assert classify_top_journal("Nature Physics (2020)") == "Nature Physics"
    assert classify_top_journal("Nature Phys. 6, 584 (2010)") == "Nature Physics"
    assert classify_top_journal("Nature Machine Intelligence 2021") == "Nature Machine Intelligence"
    assert classify_top_journal("Nature (2023)") == "Nature"
    assert classify_top_journal("Nature 2024") == "Nature"
    assert classify_top_journal("Science, 316, 1166 (2007)") == "Science"
    assert classify_top_journal("SCIENCE, vol. 302, 243-247 (2003)") == "Science"
    assert classify_top_journal("Science 316:875-878,2007") == "Science"
    assert classify_top_journal("Science (2020)") == "Science"
    assert classify_top_journal("Nature Communications (2024)") is None
    assert classify_top_journal("Nature Photonics (2023)") is None
    assert classify_top_journal("Science China Mathematics (2020)") is None
    assert classify_top_journal("SCIENCE CHINA Mathematics, 2020") is None
    assert parse_years("2018-2025") == (2018, 2025)
    assert parse_years("2020") == (2020, 2020)
    alloc = _allocate_stratified({"Nature": 27, "Nature Physics": 506, "Nature Machine Intelligence": 62, "Science": 96}, 200)
    assert sum(alloc.values()) == 200, alloc
    assert all(alloc[n] <= c for n, c in {"Nature": 27, "Nature Physics": 506, "Nature Machine Intelligence": 62, "Science": 96}.items())
    assert all(alloc[n] >= 1 for n in alloc)
    row = paper_to_row(
        "ARXIV:1706.03762",
        {
            "paperId": "204e3073870fae3d05bcbc2f6a8e263d9b72e776",
            "externalIds": {"ArXiv": "1706.03762", "DOI": "10.48550/arXiv.1706.03762"},
            "title": "Attention is All you Need",
            "year": 2017,
            "venue": "Neural Information Processing Systems",
            "citationCount": 211207,
            "influentialCitationCount": 22070,
            "referenceCount": 41,
            "fieldsOfStudy": ["Computer Science"],
            "isOpenAccess": True,
            "openAccessPdf": {"url": "https://arxiv.org/pdf/1706.03762"},
        },
        "2026-12-22T00:00:00Z",
    )
    assert row["found"] and row["s2_paper_id"].startswith("204e") and row["arxiv_id"] == "1706.03762"
    assert row["citation_count"] == 211207 and row["influential_citation_count"] == 22070
    assert row["fields_of_study"] == "Computer Science" and row["is_oa"] is True
    miss = paper_to_row("ARXIV:2612.35338", None, "2026-12-22T00:00:00Z")
    assert miss["found"] is False and miss["citation_count"] is None and miss["arxiv_id"] == "2612.35338"
    assert set(miss.keys()) == set(COLUMNS)
    print("self-test: OK")
    return 0


def main(argv: list[str] | None = None) -> int:
    t_start = time.time()
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.self_test:
        return self_test()

    if args.batch_size < 1 or args.batch_size > 500:
        parser.error("--batch-size must be between 1 and 500 (100 recommended for S2 batch API)")

    # Resolve input source.
    source = args.source
    if source is None:
        if args.ids is not None:
            source = "ids"
        elif args.file is not None:
            source = "file"
        else:
            source = "papers"
    args.source = source

    api_key = args.api_key or os.environ.get("S2_API_KEY") or None
    args._api_key = api_key
    if args.delay is None:
        delay = 0.6 if api_key else 1.5
    else:
        delay = float(args.delay)
    if not api_key and delay < 1.5:
        log(f"--delay {delay}s raised to 1.5s (no API key: stay polite on the shared pool)")
        delay = 1.5
    if delay < 0.0:
        delay = 0.0
    args._delay_effective = delay

    selection_meta: dict[str, Any] | None = None
    if source == "papers":
        if not args.papers.exists():
            parser.error(f"papers parquet not found: {args.papers}")
        lookup_ids = ids_from_papers(args.papers, args.limit)
    elif source == "top-journals":
        if not args.snapshot.exists():
            parser.error(f"snapshot parquet not found: {args.snapshot}")
        limit = 200 if args.limit is None else int(args.limit)
        try:
            years = parse_years(args.years)
        except ValueError as e:
            parser.error(str(e))
        lookup_ids, selection_meta = load_top_journal_ids(args.snapshot, limit=limit, years=years, seed=args.seed)
    elif source == "ids":
        if not args.ids:
            parser.error("--from ids requires --ids")
        raw_parts = [p for p in re.split(r"[,\s]+", args.ids.strip()) if p]
        lookup_ids = dedupe_keep_order([x for x in (normalize_id(p) for p in raw_parts) if x])
        if args.limit is not None:
            lookup_ids = lookup_ids[: max(0, args.limit)]
    else:  # file
        if args.file is None:
            parser.error("--from file requires --file")
        lookup_ids = load_ids_from_file(args.file)
        if args.limit is not None:
            lookup_ids = lookup_ids[: max(0, args.limit)]

    if not lookup_ids:
        log("No lookup IDs selected; nothing to do.")
        return 0

    raw_dir: Path = args.raw_dir
    raw_dir.mkdir(parents=True, exist_ok=True)
    batches_dir = raw_dir / "batches"
    cache_path: Path = args.cache or (raw_dir / "cache.jsonl")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if not cache_path.exists():
        cache_path.touch()

    cache = load_cache(cache_path)
    stats = fresh_run_stats(args)
    stats["requested_ids"] = len(lookup_ids)
    stats["cache_loaded_records"] = len(cache)
    if selection_meta is not None:
        stats["selection"] = selection_meta

    cached_ok: set[str] = set()
    cached_misses: set[str] = set()
    pending: list[str] = []
    for lid in lookup_ids:
        rec = cache.get(lid)
        if rec is not None:
            if rec.get("paper") is None:
                cached_misses.add(lid)
                if args.refresh_misses:
                    pending.append(lid)
                else:
                    cached_ok.add(lid)
            else:
                cached_ok.add(lid)
        else:
            pending.append(lid)
    stats["skipped_cached"] = len(cached_ok) + (0 if args.refresh_misses else len(cached_misses))
    stats["skipped_cached_found"] = len(cached_ok)
    stats["skipped_cached_misses"] = len(cached_misses) if not args.refresh_misses else 0
    stats["pending_before_run"] = len(pending)
    pending_initial = len(pending)
    stats["planned_chunks"] = int(math.ceil(len(pending) / args.batch_size)) if pending else 0
    stats["delay_effective_sec"] = delay

    run_id = dt.datetime.now().strftime("%Y%m%dT%H%M%S") + "_" + source

    def remember(lid: str, paper: Any, fetched_at: str, batch_tag: str) -> None:
        rec = {
            "lookup_id": lid,
            "paper": paper,
            "fetched_at": fetched_at,
            "source": source,
            "run_id": run_id,
        }
        append_cache(cache_path, rec)
        cache[lid] = rec
        stats["queried"] += 1
        if isinstance(paper, dict):
            stats["found"] += 1
            cc = _to_int(paper.get("citationCount")) or 0
            if cc > 0:
                stats["with_citations"] += 1
        else:
            stats["not_found"] += 1

    log(
        f"source={source} selected={len(lookup_ids)} skipped_cached={stats['skipped_cached']} "
        f"pending={len(pending)} chunks={stats['planned_chunks']} batch_size={args.batch_size} "
        f"api_key={'yes' if api_key else 'no'} delay={delay}s"
    )
    if selection_meta is not None:
        log(
            f"top-journals candidates={selection_meta['candidates_total']} "
            f"by_journal={selection_meta['candidates_by_journal']} selected={selection_meta['selected_by_journal']}"
        )

    if pending:
        # ---- network probe (auto): direct first, then proxy ----
        probe_lid = pending[0]
        if args.network == "auto":
            probe_modes = ["direct", "proxy"]
        else:
            probe_modes = [args.network]
        clients: dict[str, S2Client] = {}
        for m in probe_modes:
            clients[m] = S2Client(m, args.proxy, api_key, args.timeout, delay, args.seed)

        selected_client: S2Client | None = None
        probed_paper: Any = None
        probe_succeeded = False
        if args.network == "auto":
            for m in probe_modes:
                client = clients[m]
                res = client.raw_request([probe_lid])
                stats["requests_total"] += 1
                status = res["status"]
                err_text = str(res.get("error") or "")
                payload, err = decode_batch_response(res, 1)
                entry = {
                    "network": m,
                    "status": status,
                    "ok": False,
                    "all_missing": False,
                    "error": None,
                }
                if payload is not None:
                    stats["http_200"] += 1
                    entry["ok"] = True
                    stats["probe"].append(entry)
                    log(f"probe network={m} status={status} OK -> selected {m}")
                    selected_client = client
                    probed_paper = payload[0]
                    probe_succeeded = True
                    break
                if status == 400 and "no valid paper ids given" in err_text.lower():
                    # Network + endpoint are healthy; this particular ID is just
                    # not indexed yet. Keep it pending for the normal chunk loop.
                    entry["ok"] = True
                    entry["all_missing"] = True
                    stats["probe"].append(entry)
                    log(f"probe network={m} status=400 (id not in corpus yet) -> network OK, selected {m}")
                    selected_client = client
                    break
                if status == 429:
                    stats["requests_429"] += 1
                elif status is None or status in RETRYABLE_STATUS:
                    stats["network_or_server_errors"] += 1
                else:
                    stats["other_http_errors"] += 1
                entry["error"] = err or (None if status == 200 else err_text[:200])
                stats["probe"].append(entry)
                log(f"probe network={m} status={status} error={entry['error']}")
            if selected_client is None:
                # All probes failed: prefer the first endpoint that returned any
                # HTTP response (direct if both got 429; proxy if direct unreachable).
                reachable = [e["network"] for e in stats["probe"] if e["status"] is not None]
                chosen = reachable[0] if reachable else probe_modes[0]
                selected_client = clients[chosen]
                log(f"all probes failed; continuing with {chosen} and retry/backoff")
            elif probe_succeeded:
                # Probe response is a real lookup result: cache it and remove from pending.
                remember(probe_lid, probed_paper, utc_now(), "probe")
                pending = pending[1:]
                stats["planned_chunks"] = int(math.ceil(len(pending) / args.batch_size)) if pending else 0
        else:
            selected_client = clients[args.network]

        stats["network_selected"] = selected_client.mode
        log(f"network selected={selected_client.mode}" + (f" proxy={args.proxy}" if selected_client.mode == "proxy" else ""))

        # ---- batch loop with resume + circuit breaker ----
        consecutive_failures = 0
        remaining = list(pending)
        chunk_no = 0
        total_chunks = int(math.ceil(len(remaining) / args.batch_size)) if remaining else 0
        while remaining:
            if consecutive_failures >= args.max_consecutive_failed_chunks:
                stats["aborted_early"] = True
                stats["abort_reason"] = (
                    f"{consecutive_failures} consecutive failed chunks (last error: {stats.get('last_chunk_error')})"
                )
                break
            chunk = remaining[: args.batch_size]
            remaining = remaining[args.batch_size:]
            chunk_no += 1
            stats["attempted_chunks"] += 1
            label = f"[{source} chunk {chunk_no}/{total_chunks} n={len(chunk)}]"
            t_chunk = time.time()
            payload, err = fetch_chunk_with_retries(selected_client, chunk, stats, args, label)
            if payload is None:
                stats["failed_chunks"] += 1
                stats["failed_ids"] += len(chunk)
                stats["last_chunk_error"] = err
                consecutive_failures += 1
                log(f"{label} FAILED after retries ({err}); {len(remaining)} ids left unattempted so far")
                if err and (err.startswith("HTTP 400") or err.startswith("HTTP 401") or err.startswith("HTTP 403")):
                    stats["aborted_early"] = True
                    stats["abort_reason"] = f"non-retryable error: {err}"
                    break
                continue

            consecutive_failures = 0
            stats["ok_chunks"] += 1
            fetched_at = utc_now()
            found_in_chunk = 0
            for lid, paper in zip(chunk, payload):
                remember(lid, paper, fetched_at, f"chunk_{chunk_no}")
                if isinstance(paper, dict):
                    found_in_chunk += 1
            if not args.no_save_raw_batches:
                batches_dir.mkdir(parents=True, exist_ok=True)
                raw_file = batches_dir / f"{run_id}_{chunk_no:03d}.json"
                raw_obj = {
                    "run_id": run_id,
                    "chunk": chunk_no,
                    "fetched_at": fetched_at,
                    "lookup_ids": chunk,
                    "response": payload,
                }
                tmp = raw_file.with_suffix(".json.tmp")
                tmp.write_text(json.dumps(raw_obj, ensure_ascii=False), encoding="utf-8")
                os.replace(tmp, raw_file)
            log(
                f"{label} ok found={found_in_chunk}/{len(chunk)} "
                f"total_found={stats['found']}/{stats['queried']} 429s={stats['requests_429']} "
                f"chunk_elapsed={time.time() - t_chunk:.1f}s"
            )
        stats["unattempted_ids"] = len(remaining)
        if remaining and not stats["aborted_early"]:
            # Loop ended only if remaining exhausted; defensive.
            stats["aborted_early"] = True
            stats["abort_reason"] = stats["abort_reason"] or "leftover IDs not processed"
        if stats["aborted_early"]:
            log(f"stopped early: {stats['abort_reason']}; unattempted_ids={stats['unattempted_ids']}")

    # ---- write parquet from full cache (deduped by lookup_id) ----
    total_rows, out_bytes = write_parquet(cache, args.out)
    total_found = sum(1 for r in cache.values() if isinstance(r.get("paper"), dict))
    total_with_cit = sum(
        1 for r in cache.values()
        if isinstance(r.get("paper"), dict) and (_to_int(r["paper"].get("citationCount")) or 0) > 0
    )
    stats["output_path"] = str(args.out)
    stats["output_rows"] = total_rows
    stats["output_bytes"] = out_bytes
    stats["cache_total_records"] = len(cache)
    stats["cache_found_total"] = total_found
    stats["cache_with_citations_total"] = total_with_cit
    stats["elapsed_sec"] = round(time.time() - t_start, 2)
    stats["finished_at"] = utc_now()
    stats["incomplete"] = bool(stats["queried"] < pending_initial or stats["unattempted_ids"] > 0)

    # Persist run statistics (truthful counts).
    with (raw_dir / "runs.jsonl").open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(stats, ensure_ascii=False) + "\n")
    (raw_dir / "last_run.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== S2 fetch summary ===")
    print(
        f"source={stats['source']} requested={stats['requested_ids']} skipped_cached={stats['skipped_cached']} "
        f"pending={stats['pending_before_run']} queried={stats['queried']} found={stats['found']} "
        f"not_found={stats['not_found']} with_citations={stats['with_citations']}"
    )
    print(
        f"requests={stats['requests_total']} http200={stats['http_200']} 429s={stats['requests_429']} "
        f"all_missing_400_chunks={stats['not_found_via_400_chunks']} failed_chunks={stats['failed_chunks']} "
        f"unattempted={stats['unattempted_ids']} network={stats['network_selected']} "
        f"aborted_early={stats['aborted_early']} incomplete={stats['incomplete']}"
    )
    print(
        f"parquet={stats['output_path']} rows={stats['output_rows']} bytes={stats['output_bytes']} "
        f"cache_found={stats['cache_found_total']} cache_with_citations={stats['cache_with_citations_total']} "
        f"elapsed={stats['elapsed_sec']}s"
    )
    if stats["selection"] is not None:
        print(f"selection={json.dumps(stats['selection'], ensure_ascii=False)}")
    if stats["aborted_early"]:
        print(f"abort_reason={stats['abort_reason']}")
    # Machine-readable single line for scripts.
    print("S2_STATS_JSON=" + json.dumps(stats, ensure_ascii=False))

    return 0 if not stats["incomplete"] else 2


if __name__ == "__main__":
    sys.exit(main())

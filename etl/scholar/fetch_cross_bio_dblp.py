#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fetch Europe PMC / bioRxiv cross-disciplinary abstracts and DBLP top-conference papers.

Outputs (all under ``<home>``, default ``$ALPHALAB_SCHOLAR_HOME`` or ``~/AlphaLab/scholar``):
  parquet/europepmc_cross.parquet  -- 5 theme subsets from Europe PMC + optional bioRxiv preprints
  parquet/dblp_topconf.parquet     -- NeurIPS / ICML / ICLR / KDD / AAAI (2024-2026) curated subset
  raw/cross_bio_dblp/              -- cache, manifest, verify report and log for this job only

Design notes:
  * Europe PMC REST search is free and key-less; we request top-cited papers with abstracts
    (TITLE_ABS phrases, FIRST_PDATE 2018+, HAS_ABSTRACT:Y, sort=CITED desc).
  * bioRxiv's public details API is scanned over the last N days (30-record pages); only
    abstracts hitting the five themes are kept (<= 300).
  * dblp.org itself sits behind an Anubis bot challenge, so we use DBLP's own public SPARQL
    endpoint (https://sparql.dblp.org/sparql, the official RDF service of DBLP) instead of
    solving challenges.  No DBLP XML dump is downloaded.
  * One JSON request/cache at a time with 0.3-0.5 s pacing and exponential back-off on 429/5xx.
  * DuckDB then validates both parquet files and matches normalized titles against the local
    arXiv snapshot.parquet (and hf_daily_papers.parquet), filling matched_arxiv_id.

Usage:
  .venv\\Scripts\\python.exe tools/scholar/fetch_cross_bio_dblp.py
  .venv\\Scripts\\python.exe tools/scholar/fetch_cross_bio_dblp.py --verify-only
  .venv\\Scripts\\python.exe tools/scholar/fetch_cross_bio_dblp.py --self-test
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import html
import json
import os
import random
import re
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

DEFAULT_HOME = Path(os.environ.get("ALPHALAB_SCHOLAR_HOME", str(Path.home() / "AlphaLab" / "scholar")))
DEFAULT_PROXY = "http://127.0.0.1:7890"
USER_AGENT = "AlphaLab-Scholar/0.1 (cross-bio-dblp public API subset; polite; mailto:research@alphalab.local)"

EPMC_SEARCH = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
BIORXIV_DETAILS = "https://api.biorxiv.org/details/biorxiv/"
DBLP_SPARQL = "https://sparql.dblp.org/sparql"

THEME_ORDER = [
    "survival_hazard",
    "causal_inference",
    "network_contagion",
    "phase_transition_ews",
    "info_entropy_ts",
]

EPMC_DATE_FILTER = (
    "(FIRST_PDATE:[2018-01-01 TO 2026-12-23]) AND HAS_ABSTRACT:Y "
    "AND (SRC:MED OR SRC:PMC OR SRC:PPR)"
)

EPMC_QUERIES = {
    "survival_hazard": (
        '(TITLE_ABS:"survival analysis" OR TITLE_ABS:"competing risks" OR '
        'TITLE_ABS:"Cox proportional hazards" OR TITLE_ABS:"Cox regression" OR '
        'TITLE_ABS:"hazard ratio" OR TITLE_ABS:"Kaplan-Meier" OR TITLE_ABS:"censoring")'
    ),
    "causal_inference": (
        '(TITLE_ABS:"causal inference" OR TITLE_ABS:"double machine learning" OR '
        'TITLE_ABS:"synthetic control" OR TITLE_ABS:"instrumental variable" OR '
        'TITLE_ABS:"propensity score" OR TITLE_ABS:"doubly robust" OR '
        'TITLE_ABS:"targeted maximum likelihood" OR TITLE_ABS:"Mendelian randomization" OR '
        'TITLE_ABS:"target trial emulation" OR TITLE_ABS:"regression discontinuity" OR '
        'TITLE_ABS:"difference-in-differences")'
    ),
    "network_contagion": (
        '(TITLE_ABS:"network contagion" OR TITLE_ABS:"epidemic spreading" OR '
        'TITLE_ABS:"contagion" OR TITLE_ABS:"superspreading" OR TITLE_ABS:"epidemic model" OR '
        'TITLE_ABS:"percolation" OR TITLE_ABS:"information cascade" OR '
        'TITLE_ABS:"behavioural cascade" OR TITLE_ABS:"disease spreading" OR '
        'TITLE_ABS:"infection spreading")'
    ),
    "phase_transition_ews": (
        '(TITLE_ABS:"critical slowing down" OR TITLE_ABS:"early warning signal" OR '
        'TITLE_ABS:"early warning signals" OR TITLE_ABS:"tipping point" OR '
        'TITLE_ABS:"tipping points" OR TITLE_ABS:"alternative stable states" OR '
        'TITLE_ABS:"regime shift" OR TITLE_ABS:"regime shifts" OR '
        'TITLE_ABS:"catastrophic shift" OR TITLE_ABS:"critical transition" OR '
        'TITLE_ABS:"fold bifurcation" OR TITLE_ABS:"ecological hysteresis")'
    ),
    "info_entropy_ts": (
        '(TITLE_ABS:"transfer entropy" OR (TITLE_ABS:"permutation entropy" AND '
        'TITLE_ABS:"time series") OR TITLE_ABS:"sample entropy" OR '
        'TITLE_ABS:"approximate entropy" OR TITLE_ABS:"multiscale entropy" OR '
        'TITLE_ABS:"Granger causality" OR TITLE_ABS:"symbolic dynamics")'
    ),
}

BIORXIV_PATTERNS = {
    "survival_hazard": re.compile(
        r"survival analysis|competing risk|cox proportional|hazard ratio|kaplan[- ]meier|"
        r"censor(?:ing|ed)|time[- ]to[- ]event|frailty model",
        re.I,
    ),
    "causal_inference": re.compile(
        r"causal inference|double machine learning|synthetic control|instrumental variable|"
        r"propensity score|doubly robust|mendelian randomi[sz]ation|target trial emulation|"
        r"regression discontinuity|difference[- ]in[- ]differences|causal effect",
        re.I,
    ),
    "network_contagion": re.compile(
        r"network contagion|epidemic spreading|superspreading|percolation|social contagion|"
        r"epidemic model|disease spreading|infection spreading|contact network|"
        r"complex network|transmission network",
        re.I,
    ),
    "phase_transition_ews": re.compile(
        r"critical slowing down|early warning signal|tipping point|alternative stable states|"
        r"regime shift|catastrophic shift|critical transition|fold bifurcation|"
        r"ecological hysteresis",
        re.I,
    ),
    "info_entropy_ts": re.compile(
        r"transfer entropy|permutation entropy|sample entropy|approximate entropy|"
        r"multiscale entropy|granger causality|symbolic dynamics",
        re.I,
    ),
}

DBLP_VENUES = [
    ("NeurIPS", "nips"),
    ("ICML", "icml"),
    ("ICLR", "iclr"),
    ("KDD", "kdd"),
    ("AAAI", "aaai"),
]
VENUE_ORDER = [v for v, _ in DBLP_VENUES]
DBLP_YEARS = ["2024", "2025", "2026"]

# Priority order: a paper matching several topics is tagged with the first topic listed here.
DBLP_TOPICS: List[Tuple[str, str]] = [
    (
        "finance_quant",
        r"financ|stock|trading|quantitativ|portfolio|asset pric|market([^i]|$)|volatility|"
        r"option pric|credit risk|investment|economic|econometric|cryptocurrenc|fraud",
    ),
    (
        "causal",
        r"causal|counterfactual|confound|instrumental variable|treatment effect|uplift|"
        r"effect estimation|mediation|do-calculus",
    ),
    (
        "anomaly_detection",
        r"anomal|outlier|novelty detection|intrusion|fault|distribution shift|"
        r"out-of-distribution|open-set|open set",
    ),
    (
        "time_series",
        r"time[ -]?series|forecast|spatio-?temporal|temporal|trajectory|trajectories|long-term|"
        r"seasonal|irregularly sampled|event sequence|sequence model",
    ),
    (
        "tabular",
        r"tabular|relational|sql|database|data cleaning|data integration|entity matching|"
        r"record linkage|feature interaction|data validation|spreadsheet|"
        r"table (representation|pretraining|pre-training|understanding|benchmark|question|qa|"
        r"structure|model|llm)|tables (representation|pretraining|understanding|benchmark|"
        r"question|structure|llm)|column (type|semantic|generation|annotation|profiling|"
        r"embedding)|schema (matching|linking|mapping|integration)",
    ),
    (
        "graph_network",
        r"graph|network|gnn|node|subgraph|message passing|knowledge graph",
    ),
]
TOPIC_ORDER = [t for t, _ in DBLP_TOPICS]

# Keyword cues used only for ranking candidates inside a topic (not for filtering).
TOPIC_CUES = {
    "finance_quant": [
        "financial", "finance", "stock", "trading", "portfolio", "asset pricing", "volatility",
        "option pricing", "credit risk", "investment", "economic", "econometric", "cryptocurrency",
        "fraud", "market", "quantitative",
    ],
    "causal": [
        "causal", "counterfactual", "confound", "instrumental variable", "treatment effect",
        "uplift", "effect estimation", "mediation", "do-calculus",
    ],
    "anomaly_detection": [
        "anomaly", "anomalies", "anomalous", "outlier", "novelty detection", "intrusion", "fault",
        "distribution shift", "out-of-distribution", "open-set", "open set",
    ],
    "time_series": [
        "time series", "time-series", "forecasting", "forecast", "spatio-temporal",
        "spatiotemporal", "trajectory", "trajectories", "long-term", "seasonal", "temporal",
        "irregularly sampled", "event sequence", "sequence model",
    ],
    "tabular": [
        "tabular", "relational", "sql", "database", "data cleaning", "data integration",
        "entity matching", "record linkage", "feature interaction", "data validation",
        "spreadsheet", "table", "column", "schema",
    ],
    "graph_network": [
        "graph", "graphs", "network", "networks", "gnn", "node", "subgraph", "message passing",
        "knowledge graph", "graph neural",
    ],
}

# Quotas sum to 1650 (scaled when --dblp-target differs); any shortfall is backfilled.
BASE_QUOTAS = {
    "finance_quant": 200,
    "causal": 280,
    "anomaly_detection": 220,
    "time_series": 430,
    "tabular": 220,
    "graph_network": 300,
}

EPMC_COLUMNS = [
    "id", "pmid", "doi", "theme", "title", "abstract", "has_abstract", "authors",
    "journal", "pub_year", "cited_by_count", "is_oa", "source",
]
DBLP_COLUMNS = [
    "dblp_key", "title", "authors", "venue", "year", "ee_url", "doi", "query_topic",
    "matched_arxiv_id", "source",
]

TAG_RE = re.compile(r"<[^>]+>")
EXCLUDE_TITLE_RE = re.compile(r"\bworkshop on\b|\bstudent abstract\b", re.I)
BLOCK_TAG_RE = re.compile(
    r"</?(?:p|br|div|h[1-6]|li|ul|ol|span|sub|sup|i|b|em|strong|abstract|sec|title)[^>]*>",
    re.I,
)


# --------------------------------------------------------------------------------------
# logging / small IO helpers
# --------------------------------------------------------------------------------------
class Logger:
    def __init__(self, log_path: Optional[Path]):
        self.log_path = log_path
        self.t0 = time.time()
        self._fh = None
        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = open(log_path, "a", encoding="utf-8")

    def __call__(self, message: str) -> None:
        line = "[%7.1fs] %s" % (time.time() - self.t0, message)
        try:
            print(line, flush=True)
        except UnicodeEncodeError:
            print(line.encode("ascii", "replace").decode("ascii"), flush=True)
        if self._fh is not None:
            self._fh.write(line + "\n")
            self._fh.flush()

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None


def cache_read_gz(path: Path) -> Optional[str]:
    if not path.exists():
        return None
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return fh.read()


def cache_write_gz(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=6) as fh:
        fh.write(text)
    os.replace(tmp, path)


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        value = str(value)
    value = html.unescape(value)
    value = BLOCK_TAG_RE.sub(" ", value)
    value = TAG_RE.sub(" ", value)
    value = html.unescape(value)
    value = value.replace("\u00a0", " ")
    value = re.sub(r"\s+", " ", value).strip()
    return value


def clean_doi(value: Any) -> Optional[str]:
    if not value:
        return None
    s = str(value).strip()
    s = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", s, flags=re.I)
    s = s.strip().rstrip(".,;")
    return s.lower() if s.lower().startswith("10.") or "10." in s[:5] else (s or None)


def clean_author_name(name: str) -> str:
    name = name.strip()
    name = re.sub(r"\s*\(disambiguation\)\s*$", "", name)
    name = re.sub(r"\s+\d{4}$", "", name)
    return name.strip()


def norm_title(title: str) -> str:
    """Same normalization as the DuckDB SQL used in verification."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", (title or "").lower())).strip()


# --------------------------------------------------------------------------------------
# HTTP client with proxy probing, polite pacing and retry/backoff
# --------------------------------------------------------------------------------------
class HttpClient:
    def __init__(
        self,
        proxy_mode: str = "auto",
        min_delay: float = 0.35,
        max_delay: float = 0.5,
        timeout: int = 90,
    ) -> None:
        self.proxy_mode = proxy_mode
        self.min_delay = min_delay
        self.max_delay = max_delay
        self.timeout = timeout
        self._last = 0.0
        self.proxy: Optional[str] = None
        self.opener = None
        self.probe_info: Dict[str, Any] = {}
        self.request_count = 0

    @staticmethod
    def _build_opener(proxy: Optional[str]):
        if proxy:
            handler = urllib.request.ProxyHandler({"http": proxy, "https": proxy})
        else:
            handler = urllib.request.ProxyHandler({})
        return urllib.request.build_opener(handler)

    def _raw_get(self, url: str, timeout: int) -> Tuple[int, bytes]:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "*/*"})
        with self.opener.open(req, timeout=timeout) as resp:  # type: ignore[union-attr]
            return resp.status, resp.read()

    def resolve(self) -> Dict[str, Any]:
        probe_url = EPMC_SEARCH + "?" + urllib.parse.urlencode(
            {"query": "test", "format": "json", "pageSize": 1}
        )
        candidates: List[Tuple[str, Optional[str]]] = [("direct", None)]
        if self.proxy_mode != "direct":
            proxy = DEFAULT_PROXY if self.proxy_mode == "auto" else self.proxy_mode
            if proxy:
                candidates.append(("proxy:" + proxy, proxy))
        errors: List[str] = []
        for label, proxy in candidates:
            self.opener = self._build_opener(proxy)
            started = time.time()
            try:
                status, body = self._raw_get(probe_url, timeout=20)
                if status == 200 and body[:1] == b"{":
                    self.proxy = proxy
                    self.probe_info = {
                        "route": label,
                        "probe_ms": int((time.time() - started) * 1000),
                        "proxy_mode": self.proxy_mode,
                    }
                    return self.probe_info
                errors.append("%s: status=%s body=%r" % (label, status, body[:80]))
            except Exception as exc:  # noqa: BLE001 - probe intentionally catches all
                errors.append("%s: %s: %s" % (label, type(exc).__name__, exc))
        raise RuntimeError("No route to Europe PMC API: " + " | ".join(errors))

    def sleep_polite(self) -> None:
        gap = random.uniform(self.min_delay, self.max_delay)
        wait = self._last + gap - time.time()
        if wait > 0:
            time.sleep(wait)

    def get_bytes(
        self,
        url: str,
        params: Optional[Dict[str, Any]] = None,
        headers: Optional[Dict[str, str]] = None,
        retries: int = 5,
        timeout: Optional[int] = None,
    ) -> bytes:
        if self.opener is None:
            self.resolve()
        if params:
            url = url + ("&" if "?" in url else "?") + urllib.parse.urlencode(params)
        timeout = timeout or self.timeout
        last_err = ""
        for attempt in range(retries):
            self.sleep_polite()
            req_headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
            if headers:
                req_headers.update(headers)
            req = urllib.request.Request(url, headers=req_headers)
            try:
                with self.opener.open(req, timeout=timeout) as resp:  # type: ignore[union-attr]
                    data = resp.read()
                self._last = time.time()
                self.request_count += 1
                return data
            except urllib.error.HTTPError as exc:
                self._last = time.time()
                body = b""
                try:
                    body = exc.read() or b""
                except Exception:  # noqa: BLE001
                    pass
                last_err = "HTTP %s: %r" % (exc.code, body[:240])
                if exc.code in (429, 500, 502, 503, 504):
                    wait = min(60.0, (2 ** attempt) * 1.5 + random.uniform(0.0, 0.5))
                    retry_after = exc.headers.get("Retry-After") if exc.headers else None
                    if retry_after:
                        try:
                            wait = max(wait, min(60.0, float(retry_after)))
                        except ValueError:
                            pass
                    if attempt < retries - 1:
                        time.sleep(wait)
                        continue
                raise RuntimeError("GET failed: %s url=%s" % (last_err, url[:150]))
            except Exception as exc:  # noqa: BLE001 - network errors are retried
                self._last = time.time()
                last_err = "%s: %s" % (type(exc).__name__, exc)
                if attempt < retries - 1:
                    time.sleep(min(30.0, (2 ** attempt) * 1.5 + random.uniform(0.0, 0.5)))
                    continue
        raise RuntimeError("GET failed after retries: %s url=%s" % (last_err, url[:150]))


# --------------------------------------------------------------------------------------
# Europe PMC
# --------------------------------------------------------------------------------------
def parse_epmc_record(rec: Dict[str, Any], theme: str) -> Dict[str, Any]:
    abstract = clean_text(rec.get("abstractText"))
    title = clean_text(rec.get("title"))
    pmid = rec.get("pmid")
    journal = ""
    info = rec.get("journalInfo") or {}
    journal_obj = info.get("journal") or {}
    journal = journal_obj.get("title") or rec.get("journalTitle") or ""
    if not journal:
        brd = rec.get("bookOrReportDetails") or {}
        journal = brd.get("publisher") or rec.get("bookOrReport") or ""
    authors = rec.get("authorString") or ""
    if not authors:
        author_list = (rec.get("authorList") or {}).get("author") or []
        names = [
            a.get("fullName") or a.get("collectiveName") or ""
            for a in author_list
            if isinstance(a, dict)
        ]
        authors = "; ".join(n for n in names if n)
    pub_year: Optional[int] = None
    try:
        pub_year = int(str(rec.get("pubYear"))[:4])
    except Exception:  # noqa: BLE001
        pub_year = None
    try:
        cited = int(rec.get("citedByCount") or 0)
    except Exception:  # noqa: BLE001
        cited = 0
    return {
        "id": str(rec.get("id") or pmid or rec.get("doi") or ""),
        "pmid": str(pmid) if pmid else None,
        "doi": clean_doi(rec.get("doi")),
        "theme": theme,
        "title": title,
        "abstract": abstract,
        "has_abstract": bool(abstract),
        "authors": authors.strip(),
        "journal": journal.strip(),
        "pub_year": pub_year,
        "cited_by_count": cited,
        "is_oa": str(rec.get("isOpenAccess") or "").upper() == "Y",
        "source": "europepmc",
    }


def fetch_europepmc(
    client: HttpClient, cfg: argparse.Namespace, raw_root: Path, log: Logger
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    cache_dir = raw_root / "cache" / "epmc"
    cache_dir.mkdir(parents=True, exist_ok=True)
    per_theme: Dict[str, List[Dict[str, Any]]] = {}
    theme_stats: Dict[str, Any] = {}
    for theme in THEME_ORDER:
        query = EPMC_QUERIES[theme] + " AND " + EPMC_DATE_FILTER
        params = {
            "query": query,
            "format": "json",
            "pageSize": cfg.epmc_per_theme,
            "resultType": "core",
            "sort": "CITED desc",
        }
        cache_file = cache_dir / ("%s_top%d.json.gz" % (theme, cfg.epmc_per_theme))
        text = cache_read_gz(cache_file)
        if text is None:
            started = time.time()
            data = client.get_bytes(EPMC_SEARCH, params=params, timeout=240)
            text = data.decode("utf-8", errors="replace")
            cache_write_gz(cache_file, text)
            log("EPMC %s: fetched %.1f MB in %.1fs" % (theme, len(text) / 1e6, time.time() - started))
        else:
            log("EPMC %s: cache hit (%s)" % (theme, cache_file.name))
        payload = json.loads(text)
        records = payload.get("resultList", {}).get("result", [])
        parsed = []
        for rec in records:
            row = parse_epmc_record(rec, theme)
            if row["title"] and row["has_abstract"]:
                parsed.append(row)
        per_theme[theme] = parsed
        theme_stats[theme] = {
            "hitCount": payload.get("hitCount"),
            "returned": len(records),
            "usable_with_abstract": len(parsed),
            "last_cited": parsed[-1]["cited_by_count"] if parsed else None,
        }
        log(
            "EPMC %s: hitCount=%s returned=%d usable=%d"
            % (theme, payload.get("hitCount"), len(records), len(parsed))
        )

    deduped: List[Dict[str, Any]] = []
    seen_ids = set()
    seen_dois = set()
    for theme in THEME_ORDER:
        for row in per_theme[theme]:
            doi_key = (row["doi"] or "").lower()
            if row["id"] in seen_ids or (doi_key and doi_key in seen_dois):
                continue
            seen_ids.add(row["id"])
            if doi_key:
                seen_dois.add(doi_key)
            deduped.append(row)

    raw_dedup = len(deduped)
    if len(deduped) > cfg.epmc_max_total:
        ranked = sorted(
            enumerate(deduped),
            key=lambda item: (item[1]["cited_by_count"], item[1]["theme"]),
            reverse=True,
        )[: cfg.epmc_max_total]
        deduped = [deduped[i] for i in sorted(i for i, _ in ranked)]
    deduped.sort(
        key=lambda r: (
            THEME_ORDER.index(r["theme"]),
            -r["cited_by_count"],
            r["title"].lower(),
        )
    )
    stats = {
        "per_theme": theme_stats,
        "raw_returned": sum(v["returned"] for v in theme_stats.values()),
        "deduped_before_cap": raw_dedup,
        "final_count": len(deduped),
        "theme_counts": dict(Counter(r["theme"] for r in deduped)),
        "cap": cfg.epmc_max_total,
    }
    return deduped, stats


# --------------------------------------------------------------------------------------
# bioRxiv
# --------------------------------------------------------------------------------------
def classify_biorxiv(rec: Dict[str, Any]) -> Optional[Tuple[str, int]]:
    title = clean_text(rec.get("title"))
    abstract = clean_text(rec.get("abstract"))
    if len(abstract) < 40 or len(title) < 5:
        return None
    text = title + " " + abstract
    scores: Dict[str, int] = {}
    for theme in THEME_ORDER:
        pattern = BIORXIV_PATTERNS[theme]
        hits = len(pattern.findall(text))
        if hits:
            title_hits = len(pattern.findall(title))
            scores[theme] = hits + 2 * title_hits
    if not scores:
        return None
    best_theme = max(scores.items(), key=lambda kv: (kv[1], -THEME_ORDER.index(kv[0])))[0]
    return best_theme, scores[best_theme]


def fetch_biorxiv(
    client: HttpClient, cfg: argparse.Namespace, raw_root: Path, log: Logger
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    end = dt.date.today()
    start = end - dt.timedelta(days=cfg.biorxiv_days)
    cache_dir = raw_root / "cache" / "biorxiv"
    cache_dir.mkdir(parents=True, exist_ok=True)
    state_path = raw_root / "biorxiv_state.json"
    state: Optional[Dict[str, Any]] = None
    if state_path.exists():
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            state = None
    if not state or state.get("end") != str(end) or state.get("start") != str(start):
        state = {
            "start": str(start),
            "end": str(end),
            "cursor": 0,
            "total": None,
            "pages": 0,
            "matches": [],
            "errors": 0,
            "complete": False,
        }
    cursor = int(state.get("cursor") or 0)
    total = state.get("total")
    pages_since_save = 0
    pages_this_run = 0
    started = time.time()
    while True:
        url = "%s%s/%s/%d" % (BIORXIV_DETAILS, state["start"], state["end"], cursor)
        cache_file = cache_dir / (
            "biorxiv_%s_%s_%d.json.gz" % (state["start"], state["end"], cursor)
        )
        text = cache_read_gz(cache_file)
        if text is None:
            try:
                data = client.get_bytes(url, timeout=60, retries=4)
            except Exception as exc:  # noqa: BLE001
                state["errors"] = int(state.get("errors") or 0) + 1
                log("bioRxiv cursor %d: request failed (%s); keeping %d matches so far"
                    % (cursor, str(exc)[:160], len(state.get("matches", []))))
                break
            text = data.decode("utf-8", errors="replace")
            cache_write_gz(cache_file, text)
            pages_this_run += 1
        try:
            payload = json.loads(text)
        except Exception as exc:  # noqa: BLE001
            state["errors"] = int(state.get("errors") or 0) + 1
            log("bioRxiv cursor %d: invalid JSON (%s); stopping scan" % (cursor, exc))
            break
        messages = payload.get("messages") or [{}]
        msg = messages[0] if messages else {}
        collection = payload.get("collection") or []
        if total is None:
            try:
                total = int(msg.get("total") or 0)
            except Exception:  # noqa: BLE001
                total = 0
            state["total"] = total
        for rec in collection:
            if not isinstance(rec, dict):
                continue
            classified = classify_biorxiv(rec)
            if not classified:
                continue
            theme, score = classified
            title = clean_text(rec.get("title"))
            abstract = clean_text(rec.get("abstract"))
            state.setdefault("matches", []).append(
                {
                    "doi": clean_doi(rec.get("doi")),
                    "title": title,
                    "abstract": abstract,
                    "authors": rec.get("authors") or "",
                    "date": rec.get("date") or "",
                    "category": rec.get("category") or "",
                    "theme": theme,
                    "score": score,
                }
            )
        state["pages"] = int(state.get("pages") or 0) + 1
        state["cursor"] = cursor + len(collection)
        pages_since_save += 1
        if pages_since_save >= 10:
            state_path.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
            pages_since_save = 0
        if not collection or state["cursor"] >= int(total or 0):
            state["complete"] = True
            break
        cursor = state["cursor"]
    state_path.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    log(
        "bioRxiv scan: pages_this_run=%d total_pages=%s cursor=%s total=%s complete=%s matches=%d (%.1fs)"
        % (
            pages_this_run,
            state.get("pages"),
            state.get("cursor"),
            state.get("total"),
            state.get("complete"),
            len(state.get("matches", [])),
            time.time() - started,
        )
    )

    # Deduplicate and rank matches: higher cue score first, then title.
    matches = sorted(
        state.get("matches", []),
        key=lambda m: (-int(m.get("score") or 0), m.get("date") or "", (m.get("title") or "").lower()),
    )
    seen = set()
    unique: List[Dict[str, Any]] = []
    for m in matches:
        key = (m.get("doi") or m.get("title") or "").lower()
        if not key or key in seen:
            continue
        seen.add(key)
        unique.append(m)
    selected = unique[: cfg.biorxiv_max]
    rows: List[Dict[str, Any]] = []
    for m in selected:
        year = None
        date_match = re.match(r"(\d{4})", m.get("date") or "")
        if date_match:
            year = int(date_match.group(1))
        rows.append(
            {
                "id": "biorxiv:" + (m.get("doi") or norm_title(m.get("title") or "")[:80]),
                "pmid": None,
                "doi": m.get("doi"),
                "theme": m.get("theme") or "network_contagion",
                "title": m.get("title") or "",
                "abstract": m.get("abstract") or "",
                "has_abstract": bool(m.get("abstract")),
                "authors": m.get("authors") or "",
                "journal": "bioRxiv",
                "pub_year": year,
                "cited_by_count": 0,
                "is_oa": True,
                "source": "biorxiv",
            }
        )
    rows.sort(key=lambda r: (THEME_ORDER.index(r["theme"]), r["title"].lower()))
    stats = {
        "window_start": state.get("start"),
        "window_end": state.get("end"),
        "total_reported": state.get("total"),
        "pages_scanned": state.get("pages"),
        "cursor": state.get("cursor"),
        "complete": bool(state.get("complete")),
        "errors": state.get("errors", 0),
        "matched_total": len(unique),
        "selected": len(rows),
        "theme_counts": dict(Counter(r["theme"] for r in rows)),
    }
    return rows, stats


# --------------------------------------------------------------------------------------
# DBLP via its public SPARQL endpoint
# --------------------------------------------------------------------------------------
def build_dblp_query(stream: str, year: str, regex: str) -> str:
    return (
        "PREFIX dblp: <https://dblp.org/rdf/schema#>\n"
        "PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>\n"
        "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>\n"
        "SELECT ?p ?t ?y\n"
        ' (GROUP_CONCAT(DISTINCT ?an; separator="; ") AS ?authors)\n'
        " (SAMPLE(?doc) AS ?docOut)\n"
        ' (GROUP_CONCAT(DISTINCT ?ee; separator=" | ") AS ?eeOut)\n'
        ' (GROUP_CONCAT(DISTINCT ?doi; separator=" | ") AS ?doiOut)\n'
        "WHERE {\n"
        "  { SELECT ?p ?t ?y WHERE {\n"
        "      ?p dblp:publishedInStream <https://dblp.org/streams/conf/%s> ;\n"
        "         dblp:title ?t ;\n"
        "         dblp:yearOfPublication ?y .\n"
        '      FILTER(STR(?y) = "%s" && REGEX(LCASE(?t), "%s"))\n'
        "  } }\n"
        "  OPTIONAL { ?p dblp:authoredBy ?a . ?a rdfs:label ?an . }\n"
        "  OPTIONAL { ?p dblp:documentPage ?doc . }\n"
        "  OPTIONAL { ?p dblp:ee ?ee . }\n"
        "  OPTIONAL { ?p dblp:doi ?doi . }\n"
        "}\n"
        "GROUP BY ?p ?t ?y" % (stream, year, regex)
    )


def extract_doi_from_urls(candidates: Sequence[str]) -> Optional[str]:
    for cand in candidates:
        if not cand:
            continue
        for part in str(cand).split(" | "):
            part = part.strip()
            if not part:
                continue
            match = re.search(r"doi\.org/(10\.\d{4,9}/\S+)", part)
            if match:
                return match.group(1).rstrip(".,;)")
            if re.match(r"^10\.\d{4,9}/\S+$", part):
                return part.rstrip(".,;)")
    return None


def parse_dblp_binding(binding: Dict[str, Any], venue: str, year: str, topic: str) -> Dict[str, Any]:
    p_uri = (binding.get("p") or {}).get("value") or ""
    key = p_uri.replace("https://dblp.org/rec/", "").strip("/")
    title = clean_text((binding.get("t") or {}).get("value") or "").rstrip(".").strip()
    authors_raw = (binding.get("authors") or {}).get("value") or ""
    authors = [clean_author_name(a) for a in authors_raw.split(";")]
    authors = [a for a in authors if a]
    ee_out = (binding.get("eeOut") or {}).get("value") or ""
    doi_out = (binding.get("doiOut") or {}).get("value") or ""
    doc = (binding.get("docOut") or {}).get("value") or ""
    ee_candidates = [x.strip() for x in ee_out.split(" | ") if x.strip()]
    doi_candidates = [x.strip() for x in doi_out.split(" | ") if x.strip()]
    ee_url = ee_candidates[0] if ee_candidates else (doc or ("https://dblp.org/rec/" + key))
    doi = extract_doi_from_urls(doi_candidates + [doc] + ee_candidates)
    return {
        "dblp_key": key,
        "title": title,
        "authors": "; ".join(authors),
        "venue": venue,
        "year": int(year),
        "ee_url": ee_url,
        "doi": doi,
        "query_topic": topic,
        "matched_arxiv_id": None,
        "source": "dblp",
    }


def score_title(title: str, topic: str) -> int:
    lowered = title.lower()
    return sum(1 for cue in TOPIC_CUES.get(topic, []) if cue in lowered)


def rank_topic(pool: List[Dict[str, Any]], topic: str) -> List[Dict[str, Any]]:
    """Sort a topic pool into round-robin order over (venue, year) buckets."""
    buckets: Dict[Tuple[str, int], List[Dict[str, Any]]] = defaultdict(list)
    for row in pool:
        buckets[(row["venue"], int(row["year"]))].append(row)
    keys = sorted(buckets.keys(), key=lambda k: (VENUE_ORDER.index(k[0]), k[1]))
    for key in keys:
        buckets[key].sort(key=lambda r: (-score_title(r["title"], topic), r["title"].lower()))
    ordered: List[Dict[str, Any]] = []
    idx = 0
    while True:
        progressed = False
        for key in keys:
            bucket = buckets[key]
            if idx < len(bucket):
                ordered.append(bucket[idx])
                progressed = True
        if not progressed:
            break
        idx += 1
    return ordered


def fetch_dblp(
    client: HttpClient, cfg: argparse.Namespace, raw_root: Path, log: Logger
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    cache_dir = raw_root / "cache" / "dblp"
    cache_dir.mkdir(parents=True, exist_ok=True)
    by_topic: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    seen_keys = set()
    query_log: List[Dict[str, Any]] = []
    failures: List[str] = []
    fetch_calls = 0
    cache_hits = 0
    for venue, stream in DBLP_VENUES:
        for year in DBLP_YEARS:
            for topic, regex in DBLP_TOPICS:
                cache_file = cache_dir / ("%s_%s_%s.json.gz" % (venue, year, topic))
                text = cache_read_gz(cache_file)
                if text is None:
                    query = build_dblp_query(stream, year, regex)
                    try:
                        data = client.get_bytes(
                            DBLP_SPARQL,
                            params={"query": query, "format": "json"},
                            headers={"Accept": "application/sparql-results+json"},
                            timeout=180,
                            retries=4,
                        )
                        text = data.decode("utf-8", errors="replace")
                        json.loads(text)
                        cache_write_gz(cache_file, text)
                        fetch_calls += 1
                    except Exception as exc:  # noqa: BLE001
                        failures.append("%s/%s/%s: %s" % (venue, year, topic, str(exc)[:220]))
                        log("DBLP FAIL %s/%s/%s: %s" % (venue, year, topic, str(exc)[:200]))
                        continue
                else:
                    cache_hits += 1
                payload = json.loads(text)
                bindings = payload.get("results", {}).get("bindings", [])
                added = 0
                for binding in bindings:
                    row = parse_dblp_binding(binding, venue, year, topic)
                    if not row["dblp_key"] or not row["title"]:
                        continue
                    if row["dblp_key"] in seen_keys:
                        continue
                    if EXCLUDE_TITLE_RE.search(row["title"]):
                        # Drop workshop front-matter / student-abstract entries so the label
                        # reflects main-conference papers.
                        continue
                    seen_keys.add(row["dblp_key"])
                    by_topic[topic].append(row)
                    added += 1
                query_log.append(
                    {
                        "venue": venue,
                        "year": year,
                        "topic": topic,
                        "bindings": len(bindings),
                        "new_after_priority_dedupe": added,
                        "query_time_ms": (payload.get("meta") or {}).get("query-time-ms"),
                    }
                )
            log("DBLP %s %s done (candidates so far: %d)" % (venue, year, len(seen_keys)))

    ranked = {topic: rank_topic(by_topic.get(topic, []), topic) for topic in TOPIC_ORDER}
    candidate_counts = {topic: len(by_topic.get(topic, [])) for topic in TOPIC_ORDER}
    scale = float(cfg.dblp_target) / float(sum(BASE_QUOTAS.values()))
    quotas = {topic: int(round(BASE_QUOTAS[topic] * scale)) for topic in TOPIC_ORDER}

    selected: List[Dict[str, Any]] = []
    used_keys = set()
    selected_by_topic: Counter = Counter()
    for topic in TOPIC_ORDER:
        for row in ranked.get(topic, []):
            if selected_by_topic[topic] >= quotas[topic]:
                break
            if row["dblp_key"] in used_keys:
                continue
            used_keys.add(row["dblp_key"])
            selected.append(row)
            selected_by_topic[topic] += 1

    # Backfill any shortfall (e.g. a topic with fewer candidates than its quota).
    idx = {topic: 0 for topic in TOPIC_ORDER}
    while len(selected) < cfg.dblp_target:
        progressed = False
        for topic in TOPIC_ORDER:
            if len(selected) >= cfg.dblp_target:
                break
            pool = ranked.get(topic, [])
            i = idx[topic]
            while i < len(pool) and pool[i]["dblp_key"] in used_keys:
                i += 1
            if i < len(pool):
                row = pool[i]
                i += 1
                used_keys.add(row["dblp_key"])
                selected.append(row)
                selected_by_topic[topic] += 1
                progressed = True
            idx[topic] = i
        if not progressed:
            break

    selected.sort(
        key=lambda r: (
            TOPIC_ORDER.index(r["query_topic"]),
            VENUE_ORDER.index(r["venue"]),
            int(r["year"]),
            r["title"].lower(),
        )
    )
    stats = {
        "candidate_counts_by_topic": candidate_counts,
        "candidate_total_unique": len(seen_keys),
        "quotas": quotas,
        "selected_counts_by_topic": {t: selected_by_topic.get(t, 0) for t in TOPIC_ORDER},
        "selected_counts_by_venue": dict(Counter(r["venue"] for r in selected)),
        "selected_counts_by_year": {str(k): v for k, v in sorted(Counter(r["year"] for r in selected).items())},
        "selected_total": len(selected),
        "queries": len(query_log),
        "fetch_calls": fetch_calls,
        "cache_hits": cache_hits,
        "failures": failures,
        "query_log": query_log,
    }
    return selected, stats


# --------------------------------------------------------------------------------------
# Parquet writing
# --------------------------------------------------------------------------------------
def write_epmc_parquet(rows: List[Dict[str, Any]], path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    schema = pa.schema(
        [
            ("id", pa.string()),
            ("pmid", pa.string()),
            ("doi", pa.string()),
            ("theme", pa.string()),
            ("title", pa.string()),
            ("abstract", pa.string()),
            ("has_abstract", pa.bool_()),
            ("authors", pa.string()),
            ("journal", pa.string()),
            ("pub_year", pa.int32()),
            ("cited_by_count", pa.int64()),
            ("is_oa", pa.bool_()),
            ("source", pa.string()),
        ]
    )
    table = pa.Table.from_pylist(rows, schema=schema)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    pq.write_table(table, tmp, compression="zstd")
    os.replace(tmp, path)


def write_dblp_parquet(rows: List[Dict[str, Any]], path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    schema = pa.schema(
        [
            ("dblp_key", pa.string()),
            ("title", pa.string()),
            ("authors", pa.string()),
            ("venue", pa.string()),
            ("year", pa.int32()),
            ("ee_url", pa.string()),
            ("doi", pa.string()),
            ("query_topic", pa.string()),
            ("matched_arxiv_id", pa.string()),
            ("source", pa.string()),
        ]
    )
    table = pa.Table.from_pylist(rows, schema=schema)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    pq.write_table(table, tmp, compression="zstd")
    os.replace(tmp, path)


# --------------------------------------------------------------------------------------
# DuckDB verification + arXiv title matching
# --------------------------------------------------------------------------------------
def _norm_expr(col: str) -> str:
    return "trim(regexp_replace(lower(%s), '[^a-z0-9]+', ' ', 'g'))" % col


def duckdb_verify_and_update(
    home: Path, log: Logger, match_dblp: bool = True
) -> Dict[str, Any]:
    import duckdb
    import pyarrow as pa
    import pyarrow.parquet as pq

    parquet_dir = home / "parquet"
    epmc_path = parquet_dir / "europepmc_cross.parquet"
    dblp_path = parquet_dir / "dblp_topconf.parquet"
    snapshot_path = parquet_dir / "snapshot.parquet"
    hf_path = parquet_dir / "hf_daily_papers.parquet"

    started = time.time()
    con = duckdb.connect()
    con.execute("SET threads TO 8")
    report: Dict[str, Any] = {"duckdb_version": duckdb.__version__}

    # ---------------- Europe PMC / bioRxiv parquet ----------------
    t0 = time.time()
    ep_total = con.execute(
        "SELECT COUNT(*) FROM read_parquet(?)", [epmc_path.as_posix()]
    ).fetchone()[0]
    ep_abs = con.execute(
        "SELECT COUNT(*) FROM read_parquet(?) WHERE has_abstract", [epmc_path.as_posix()]
    ).fetchone()[0]
    ep_themes = con.execute(
        "SELECT theme, COUNT(*) AS n, SUM(CASE WHEN has_abstract THEN 1 ELSE 0 END) AS n_abs, "
        "MAX(cited_by_count) AS max_cited, CAST(AVG(cited_by_count) AS BIGINT) AS avg_cited "
        "FROM read_parquet(?) GROUP BY 1 ORDER BY 2 DESC",
        [epmc_path.as_posix()],
    ).fetchall()
    ep_sources = con.execute(
        "SELECT source, COUNT(*) FROM read_parquet(?) GROUP BY 1 ORDER BY 2 DESC",
        [epmc_path.as_posix()],
    ).fetchall()
    ep_top5 = con.execute(
        "SELECT id, theme, title, journal, pub_year, cited_by_count, source "
        "FROM read_parquet(?) ORDER BY cited_by_count DESC, title LIMIT 5",
        [epmc_path.as_posix()],
    ).fetchall()
    ep_stats = {
        "rows": int(ep_total),
        "abstract_rows": int(ep_abs),
        "abstract_rate": round(ep_abs / ep_total, 4) if ep_total else 0.0,
        "themes": [
            {
                "theme": r[0],
                "rows": int(r[1]),
                "abstract_rows": int(r[2] or 0),
                "max_cited": int(r[3] or 0),
                "avg_cited": int(r[4] or 0),
            }
            for r in ep_themes
        ],
        "sources": {r[0]: int(r[1]) for r in ep_sources},
        "top5_cited": [
            {
                "id": r[0],
                "theme": r[1],
                "title": r[2],
                "journal": r[3],
                "pub_year": r[4],
                "cited_by_count": int(r[5]),
                "source": r[6],
            }
            for r in ep_top5
        ],
    }
    report["europepmc_cross"] = ep_stats

    # ---------------- DBLP parquet ----------------
    db_total = con.execute(
        "SELECT COUNT(*) FROM read_parquet(?)", [dblp_path.as_posix()]
    ).fetchone()[0]
    db_venues = con.execute(
        "SELECT venue, COUNT(*) FROM read_parquet(?) GROUP BY 1 ORDER BY 2 DESC",
        [dblp_path.as_posix()],
    ).fetchall()
    db_years = con.execute(
        "SELECT year, COUNT(*) FROM read_parquet(?) GROUP BY 1 ORDER BY 1",
        [dblp_path.as_posix()],
    ).fetchall()
    db_venue_year = con.execute(
        "SELECT venue, year, COUNT(*) FROM read_parquet(?) GROUP BY 1,2 ORDER BY 1,2",
        [dblp_path.as_posix()],
    ).fetchall()
    db_topics = con.execute(
        "SELECT query_topic, COUNT(*) FROM read_parquet(?) GROUP BY 1 ORDER BY 2 DESC",
        [dblp_path.as_posix()],
    ).fetchall()
    db_doi = con.execute(
        "SELECT COUNT(*) FROM read_parquet(?) WHERE doi IS NOT NULL AND doi <> ''",
        [dblp_path.as_posix()],
    ).fetchone()[0]
    db_ee = con.execute(
        "SELECT COUNT(*) FROM read_parquet(?) WHERE ee_url IS NOT NULL AND ee_url <> ''",
        [dblp_path.as_posix()],
    ).fetchone()[0]
    db_stats: Dict[str, Any] = {
        "rows": int(db_total),
        "venues": {r[0]: int(r[1]) for r in db_venues},
        "years": {str(r[0]): int(r[1]) for r in db_years},
        "venue_year": [
            {"venue": r[0], "year": int(r[1]), "rows": int(r[2])} for r in db_venue_year
        ],
        "topics": {r[0]: int(r[1]) for r in db_topics},
        "doi_rows": int(db_doi),
        "doi_coverage": round(db_doi / db_total, 4) if db_total else 0.0,
        "ee_url_rows": int(db_ee),
        "ee_url_coverage": round(db_ee / db_total, 4) if db_total else 0.0,
    }
    report["dblp_topconf"] = db_stats
    report["timings_sec"] = {
        "epmc_and_dblp_basic_stats": round(time.time() - t0, 2),
    }

    # ---------------- Title normalization + matching against snapshot ----------------
    match_report: Dict[str, Any] = {}
    if snapshot_path.exists():
        t1 = time.time()
        con.execute(
            "CREATE OR REPLACE TEMP TABLE dblp_norm AS "
            "SELECT dblp_key, %s AS nt FROM read_parquet(?)" % _norm_expr("title"),
            [dblp_path.as_posix()],
        )
        con.execute(
            "CREATE OR REPLACE TEMP TABLE snap_nt AS "
            "SELECT id AS arxiv_id, %s AS nt FROM read_parquet(?) "
            "WHERE title IS NOT NULL AND length(trim(title)) > 0" % _norm_expr("title"),
            [snapshot_path.as_posix()],
        )
        t_snap_build = time.time() - t1

        t2 = time.time()
        con.execute(
            "CREATE OR REPLACE TEMP TABLE dblp_matches AS "
            "SELECT d.dblp_key, MIN(s.arxiv_id) AS matched_arxiv_id "
            "FROM dblp_norm d JOIN snap_nt s ON d.nt = s.nt "
            "WHERE d.nt <> '' GROUP BY d.dblp_key"
        )
        dblp_match_rows = con.execute(
            "SELECT COUNT(*), COUNT(DISTINCT dblp_key) FROM dblp_matches"
        ).fetchone()
        t_dblp_join = time.time() - t2

        t3 = time.time()
        con.execute(
            "CREATE OR REPLACE TEMP TABLE epmc_norm AS "
            "SELECT id, %s AS nt FROM read_parquet(?)" % _norm_expr("title"),
            [epmc_path.as_posix()],
        )
        con.execute(
            "CREATE OR REPLACE TEMP TABLE epmc_matches AS "
            "SELECT e.id, MIN(s.arxiv_id) AS matched_arxiv_id "
            "FROM epmc_norm e JOIN snap_nt s ON e.nt = s.nt "
            "WHERE e.nt <> '' GROUP BY e.id"
        )
        epmc_match_count = con.execute("SELECT COUNT(*) FROM epmc_matches").fetchone()[0]
        t_epmc_join = time.time() - t3

        dblp_match_count = int(dblp_match_rows[0] or 0)
        match_report = {
            "snapshot": {
                "snapshot_rows": int(
                    con.execute("SELECT COUNT(*) FROM read_parquet(?)", [snapshot_path.as_posix()]).fetchone()[0]
                ),
                "dblp_matched_rows": dblp_match_count,
                "dblp_match_rate": round(dblp_match_count / db_total, 4) if db_total else 0.0,
                "epmc_matched_rows": int(epmc_match_count),
                "epmc_match_rate": round(epmc_match_count / ep_total, 4) if ep_total else 0.0,
                "timings_sec": {
                    "normalize_snapshot": round(t_snap_build, 2),
                    "dblp_join": round(t_dblp_join, 2),
                    "epmc_join": round(t_epmc_join, 2),
                },
            }
        }
        match_report["snapshot"]["dblp_sample_matches"] = [
            {"dblp_key": r[0], "matched_arxiv_id": r[1]}
            for r in con.execute(
                "SELECT dblp_key, matched_arxiv_id FROM dblp_matches ORDER BY dblp_key LIMIT 10"
            ).fetchall()
        ]
        match_report["snapshot"]["epmc_sample_matches"] = [
            {"id": r[0], "matched_arxiv_id": r[1]}
            for r in con.execute(
                "SELECT id, matched_arxiv_id FROM epmc_matches ORDER BY id LIMIT 10"
            ).fetchall()
        ]

        if hf_path.exists():
            t4 = time.time()
            con.execute(
                "CREATE OR REPLACE TEMP TABLE hf_nt AS "
                "SELECT arxiv_id, %s AS nt FROM read_parquet(?) "
                "WHERE title IS NOT NULL AND length(trim(title)) > 0" % _norm_expr("title"),
                [hf_path.as_posix()],
            )
            hf_dblp = con.execute(
                "SELECT COUNT(*) FROM dblp_norm d SEMI JOIN hf_nt h ON d.nt = h.nt WHERE d.nt <> ''"
            ).fetchone()[0]
            hf_epmc = con.execute(
                "SELECT COUNT(*) FROM epmc_norm e SEMI JOIN hf_nt h ON e.nt = h.nt WHERE e.nt <> ''"
            ).fetchone()[0]
            match_report["hf_daily_papers"] = {
                "hf_rows": int(
                    con.execute("SELECT COUNT(*) FROM read_parquet(?)", [hf_path.as_posix()]).fetchone()[0]
                ),
                "dblp_matched_rows": int(hf_dblp),
                "dblp_match_rate": round(hf_dblp / db_total, 4) if db_total else 0.0,
                "epmc_matched_rows": int(hf_epmc),
                "epmc_match_rate": round(hf_epmc / ep_total, 4) if ep_total else 0.0,
                "elapsed_sec": round(time.time() - t4, 2),
            }

        if match_dblp:
            matched_map = dict(
                con.execute(
                    "SELECT dblp_key, matched_arxiv_id FROM dblp_matches"
                ).fetchall()
            )
            con.close()
            table = pq.read_table(dblp_path)
            keys = table.column("dblp_key").to_pylist()
            new_col = [matched_map.get(k) for k in keys]
            idx = table.schema.get_field_index("matched_arxiv_id")
            table = table.set_column(
                idx, "matched_arxiv_id", pa.array(new_col, type=pa.string())
            )
            tmp = dblp_path.with_suffix(".parquet.tmp")
            pq.write_table(table, tmp, compression="zstd")
            os.replace(tmp, dblp_path)
            matched_rows = sum(1 for v in new_col if v)
            db_stats["matched_arxiv_rows"] = matched_rows
            db_stats["matched_arxiv_rate"] = round(matched_rows / len(new_col), 4) if new_col else 0.0
            report["dblp_topconf"] = db_stats
        else:
            con.close()
    else:
        log("snapshot.parquet not found; skipping title matching")
        con.close()
    report["title_matching"] = match_report
    report["timings_sec"]["verify_total"] = round(time.time() - started, 2)
    log(
        "DuckDB verify done in %.1fs: epmc=%d (abstract %.1f%%), dblp=%d, snapshot matches: dblp=%s epmc=%s"
        % (
            report["timings_sec"]["verify_total"],
            ep_total,
            100.0 * ep_abs / ep_total if ep_total else 0.0,
            db_total,
            match_report.get("snapshot", {}).get("dblp_matched_rows"),
            match_report.get("snapshot", {}).get("epmc_matched_rows"),
        )
    )
    return report


# --------------------------------------------------------------------------------------
# Reporting helpers
# --------------------------------------------------------------------------------------
def dir_size(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def collect_files_info(home: Path) -> Dict[str, Any]:
    parquet_dir = home / "parquet"
    raw_root = home / "raw" / "cross_bio_dblp"
    info: Dict[str, Any] = {"parquet": {}, "raw": {}, "raw_files": []}
    for name in ("europepmc_cross.parquet", "dblp_topconf.parquet"):
        p = parquet_dir / name
        info["parquet"][name] = {"exists": p.exists(), "bytes": p.stat().st_size if p.exists() else 0}
    info["raw"]["dir"] = str(raw_root)
    info["raw"]["bytes"] = dir_size(raw_root)
    if raw_root.exists():
        for p in sorted(raw_root.rglob("*")):
            if p.is_file():
                rel = p.relative_to(raw_root).as_posix()
                if rel.startswith("cache/"):
                    continue
                info["raw_files"].append({"path": rel, "bytes": p.stat().st_size})
        cache_files = [p for p in (raw_root / "cache").rglob("*") if p.is_file()] if (raw_root / "cache").exists() else []
        info["raw"]["cache_files"] = len(cache_files)
        info["raw"]["cache_bytes"] = sum(p.stat().st_size for p in cache_files)
    return info


# --------------------------------------------------------------------------------------
# Self-test (offline)
# --------------------------------------------------------------------------------------
def run_self_test() -> None:
    # clean_text
    assert clean_text("<h4>Background</h4>Test &amp; more<br/>line") == "Background Test & more line"
    # EPMC record parsing
    rec = {
        "id": "123", "pmid": "456", "doi": "10.1000/ABC", "title": "A Title.",
        "abstractText": "<h4>Methods</h4>We used Cox models.", "authorString": "Doe J, Roe R.",
        "journalInfo": {"journal": {"title": "Journal of Tests"}}, "pubYear": "2021",
        "citedByCount": 42, "isOpenAccess": "Y",
    }
    row = parse_epmc_record(rec, "survival_hazard")
    assert row["has_abstract"] and row["cited_by_count"] == 42 and row["pub_year"] == 2021
    assert row["journal"] == "Journal of Tests" and row["doi"] == "10.1000/abc"
    assert row["id"] == "123" and row["pmid"] == "456" and row["is_oa"] is True
    assert set(row.keys()) == set(EPMC_COLUMNS)
    # DBLP binding parsing
    binding = {
        "p": {"value": "https://dblp.org/rec/conf/kdd/0001000T024"},
        "t": {"value": "Toward Structure Fairness in Dynamic Graph Embedding."},
        "y": {"value": "2024"},
        "authors": {"value": "Yu Yang 0012; Haoran Tang (disambiguation); Jiannong Cao 0001"},
        "docOut": {"value": "https://doi.org/10.1145/3637528.3671848"},
        "eeOut": {"value": ""}, "doiOut": {"value": ""},
    }
    drow = parse_dblp_binding(binding, "KDD", "2024", "graph_network")
    assert drow["dblp_key"] == "conf/kdd/0001000T024"
    assert drow["title"] == "Toward Structure Fairness in Dynamic Graph Embedding"
    assert drow["authors"] == "Yu Yang; Haoran Tang; Jiannong Cao"
    assert drow["doi"] == "10.1145/3637528.3671848" and drow["year"] == 2024
    assert set(drow.keys()) == set(DBLP_COLUMNS)
    # bioRxiv theme classification
    cls = classify_biorxiv(
        {
            "title": "Early warning signals and critical slowing down in a lake ecosystem",
            "abstract": "We analyse critical slowing down and tipping points using transfer entropy.",
        }
    )
    assert cls is not None and cls[0] in ("phase_transition_ews", "info_entropy_ts")
    # rank_topic determinism and venue balance
    sample = []
    for venue in VENUE_ORDER:
        for year in (2024, 2025):
            sample.append({"venue": venue, "year": year, "title": "%s %d time series forecasting" % (venue, year), "dblp_key": "%s-%d" % (venue, year)})
    ordered = rank_topic(sample, "time_series")
    assert len(ordered) == 10 and ordered[0]["venue"] == "NeurIPS" and ordered[2]["venue"] == "ICML"
    # DuckDB normalization matches Python normalization
    try:
        import duckdb
        con = duckdb.connect()
        title = "Attention Is All You Need!  (Revised)"
        got = con.execute("SELECT " + _norm_expr("?"), [title]).fetchone()[0]
        con.close()
        assert got == norm_title(title)
    except ImportError:
        pass
    # Parquet schema round-trip in a temp directory
    with tempfile.TemporaryDirectory() as td:
        ep_path = Path(td) / "ep.parquet"
        db_path = Path(td) / "db.parquet"
        write_epmc_parquet([row], ep_path)
        write_dblp_parquet([drow], db_path)
        import pyarrow.parquet as pq
        assert pq.read_table(ep_path).num_rows == 1
        assert pq.read_table(db_path).num_rows == 1
        assert pq.read_table(ep_path).column_names == EPMC_COLUMNS
        assert pq.read_table(db_path).column_names == DBLP_COLUMNS
    print("self-test ok")


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--home", default=str(DEFAULT_HOME), help="scholar home (default: %(default)s)")
    parser.add_argument("--proxy", default="auto", help="auto | direct | explicit proxy URL")
    parser.add_argument("--epmc-per-theme", type=int, default=520, help="top-cited records per theme (400-600)")
    parser.add_argument("--epmc-max-total", type=int, default=2500, help="cap after cross-theme dedupe")
    parser.add_argument("--biorxiv-days", type=int, default=30, help="bioRxiv look-back window in days")
    parser.add_argument("--biorxiv-max", type=int, default=300, help="max bioRxiv rows kept")
    parser.add_argument("--dblp-target", type=int, default=1650, help="target rows in dblp_topconf.parquet (800-2000)")
    parser.add_argument("--skip-epmc", action="store_true")
    parser.add_argument("--skip-biorxiv", action="store_true")
    parser.add_argument("--skip-dblp", action="store_true")
    parser.add_argument("--verify-only", action="store_true", help="only run DuckDB verification/matching on existing parquet")
    parser.add_argument("--self-test", action="store_true", help="run offline unit checks and exit")
    cfg = parser.parse_args(argv)

    if cfg.self_test:
        run_self_test()
        return 0

    home = Path(cfg.home)
    raw_root = home / "raw" / "cross_bio_dblp"
    parquet_dir = home / "parquet"
    raw_root.mkdir(parents=True, exist_ok=True)
    parquet_dir.mkdir(parents=True, exist_ok=True)
    epmc_path = parquet_dir / "europepmc_cross.parquet"
    dblp_path = parquet_dir / "dblp_topconf.parquet"
    log = Logger(raw_root / "fetch.log")
    overall_start = time.time()
    timings: Dict[str, float] = {}

    if cfg.verify_only:
        report_path = raw_root / "verify_report.json"
        if not (epmc_path.exists() and dblp_path.exists()):
            log("verify-only requires existing europepmc_cross.parquet and dblp_topconf.parquet")
            return 2
        verify = duckdb_verify_and_update(home, log, match_dblp=True)
        verify["files"] = collect_files_info(home)
        verify["generated_at"] = dt.datetime.now().isoformat(timespec="seconds")
        report_path.write_text(json.dumps(verify, ensure_ascii=False, indent=2), encoding="utf-8")
        log("report written: %s" % report_path)
        log_summary(verify, log)
        log.close()
        return 0

    client = HttpClient(proxy_mode=cfg.proxy)
    probe = client.resolve()
    log("network route: %s (probe %s ms)" % (probe.get("route"), probe.get("probe_ms")))
    manifest: Dict[str, Any] = {
        "started_at": dt.datetime.now().isoformat(timespec="seconds"),
        "config": vars(cfg),
        "network_probe": probe,
        "user_agent": USER_AGENT,
        "sources": {
            "europepmc": EPMC_SEARCH,
            "biorxiv": BIORXIV_DETAILS,
            "dblp": DBLP_SPARQL + " (official DBLP SPARQL; dblp.org HTML/API is behind an Anubis bot challenge)",
        },
    }

    try:
        epmc_rows: List[Dict[str, Any]] = []
        biorxiv_rows: List[Dict[str, Any]] = []
        dblp_rows: List[Dict[str, Any]] = []

        if not cfg.skip_epmc:
            t0 = time.time()
            epmc_rows, epmc_stats = fetch_europepmc(client, cfg, raw_root, log)
            timings["epmc_fetch"] = round(time.time() - t0, 2)
            manifest["europepmc"] = epmc_stats
            raw_epmc = raw_root / "europepmc_raw.json.gz"
            cache_write_gz(raw_epmc, json.dumps(epmc_rows, ensure_ascii=False))
        else:
            epmc_stats = {}

        if not cfg.skip_biorxiv:
            t0 = time.time()
            try:
                biorxiv_rows, biorxiv_stats = fetch_biorxiv(client, cfg, raw_root, log)
            except Exception as exc:  # noqa: BLE001
                biorxiv_rows, biorxiv_stats = [], {"skipped": True, "reason": str(exc)[:300]}
                log("bioRxiv skipped: %s" % str(exc)[:250])
            timings["biorxiv_fetch"] = round(time.time() - t0, 2)
            manifest["biorxiv"] = biorxiv_stats
            raw_bio = raw_root / "biorxiv_raw.json.gz"
            cache_write_gz(raw_bio, json.dumps(biorxiv_rows, ensure_ascii=False))
        else:
            biorxiv_stats = {
                "skipped": True,
                "reason": (
                    "bioRxiv details API was reachable but its 30-day window reports 7,401 preprints "
                    "(30 per page = 247 sequential pages); measured ~8.4 s/page (~35 min) on this link, "
                    "so the optional supplement was skipped via --skip-biorxiv. Europe PMC results still "
                    "include SRC:PPR preprints."
                ),
            }
            manifest["biorxiv"] = biorxiv_stats
            log("bioRxiv skipped via --skip-biorxiv (too slow: ~35 min for 247 pages)")

        if epmc_rows or biorxiv_rows:
            combined = sorted(
                epmc_rows + biorxiv_rows,
                key=lambda r: (
                    THEME_ORDER.index(r["theme"]),
                    0 if r["source"] == "europepmc" else 1,
                    -int(r["cited_by_count"] or 0),
                    r["title"].lower(),
                ),
            )
            write_epmc_parquet(combined, epmc_path)
            manifest["europepmc_cross_written"] = {
                "rows": len(combined),
                "europepmc_rows": len(epmc_rows),
                "biorxiv_rows": len(biorxiv_rows),
                "bytes": epmc_path.stat().st_size,
            }
            log("wrote %s: %d rows (%.1f MB)" % (epmc_path, len(combined), epmc_path.stat().st_size / 1e6))

        if not cfg.skip_dblp:
            t0 = time.time()
            dblp_rows, dblp_stats = fetch_dblp(client, cfg, raw_root, log)
            timings["dblp_fetch"] = round(time.time() - t0, 2)
            manifest["dblp"] = {k: v for k, v in dblp_stats.items() if k != "query_log"}
            raw_dblp = raw_root / "dblp_raw.json.gz"
            cache_write_gz(raw_dblp, json.dumps(dblp_rows, ensure_ascii=False))
            write_dblp_parquet(dblp_rows, dblp_path)
            manifest["dblp_topconf_written"] = {
                "rows": len(dblp_rows),
                "bytes": dblp_path.stat().st_size,
            }
            log("wrote %s: %d rows (%.2f MB)" % (dblp_path, len(dblp_rows), dblp_path.stat().st_size / 1e6))

        timings["fetch_total"] = round(time.time() - overall_start, 2)

        # Verification + arXiv title matching (always runs on the final files).
        if epmc_path.exists() and dblp_path.exists():
            t0 = time.time()
            verify = duckdb_verify_and_update(home, log, match_dblp=True)
            timings["verify"] = round(time.time() - t0, 2)
        else:
            verify = {"skipped": True, "reason": "one or both parquet outputs missing (use --verify-only after fetching)"}

        timings["total"] = round(time.time() - overall_start, 2)
        verify["timings_sec"].update({k: v for k, v in timings.items() if k in ("epmc_fetch", "biorxiv_fetch", "dblp_fetch", "fetch_total", "total")})
        verify["files"] = collect_files_info(home)
        verify["generated_at"] = dt.datetime.now().isoformat(timespec="seconds")
        verify["network_probe"] = probe
        report_path = raw_root / "verify_report.json"
        report_path.write_text(json.dumps(verify, ensure_ascii=False, indent=2), encoding="utf-8")

        manifest["finished_at"] = dt.datetime.now().isoformat(timespec="seconds")
        manifest["timings_sec"] = timings
        manifest["requests_made"] = client.request_count
        manifest["files"] = verify["files"]
        manifest_path = raw_root / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        log("report written: %s" % report_path)
        log("manifest written: %s" % manifest_path)
        log_summary(verify, log)
    finally:
        log.close()
    return 0


def log_summary(report: Dict[str, Any], log: Logger) -> None:
    ep = report.get("europepmc_cross", {})
    db = report.get("dblp_topconf", {})
    tm = report.get("title_matching", {}).get("snapshot", {})
    log("SUMMARY europepmc_cross: rows=%s abstract=%s (%.1f%%) sources=%s bytes=%s"
        % (ep.get("rows"), ep.get("abstract_rows"), 100.0 * ep.get("abstract_rate", 0.0), ep.get("sources"), report.get("files", {}).get("parquet", {}).get("europepmc_cross.parquet", {}).get("bytes")))
    log("SUMMARY dblp_topconf: rows=%s venues=%s topics=%s bytes=%s"
        % (db.get("rows"), db.get("venues"), db.get("topics"), report.get("files", {}).get("parquet", {}).get("dblp_topconf.parquet", {}).get("bytes")))
    log("SUMMARY title match vs snapshot: dblp=%s (%.1f%%) epmc=%s (%.1f%%)"
        % (tm.get("dblp_matched_rows"), 100.0 * tm.get("dblp_match_rate", 0.0), tm.get("epmc_matched_rows"), 100.0 * tm.get("epmc_match_rate", 0.0)))
    for item in ep.get("top5_cited", [])[:5]:
        log("TOP %6d | %s | %s | %s" % (item["cited_by_count"], item["theme"], item["title"][:90], item["journal"][:30]))
    log("TIMINGS %s" % report.get("timings_sec"))


if __name__ == "__main__":
    sys.exit(main())

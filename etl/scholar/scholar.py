#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""AlphaLab Scholar — arXiv literature-driven factor discovery MVP.

Single-file, lightweight CLI. Data lives under <SCHOLAR_HOME> (override
with --home or ALPHALAB_SCHOLAR_HOME). Heavy packages are optional: polars +
pyarrow are required, duckdb accelerates `search`, everything else is stdlib.

Subcommands:
  env             环境/磁盘/包/Kaggle/代理端口自检
  sync            arXiv API 增量同步 (quant / ml_stat / cross_domain)
  import-snapshot 流式导入 Kaggle arxiv-metadata-oai-snapshot (json/jsonl/gz/zip)
  stats           按赛道/主分类/日期统计
  search          DuckDB 直查 Parquet (无 duckdb 时回落 polars)
  score           规则层粗筛打分 + 三池划分 + 候选卡
  digest          生成科研日报 + 因子灵感 + 写入实验血统表
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import io
import json
import os
import re
import shlex
import shutil
import socket
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any, Iterable

# Force UTF-8 console on Windows so Chinese labels don't turn into mojibake.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except Exception:
        pass

DEFAULT_HOME = Path(os.environ.get("ALPHALAB_SCHOLAR_HOME", str(Path.home() / "AlphaLab" / "scholar")))
ARXIV_API = "https://export.arxiv.org/api/query"
USER_AGENT = "AlphaLab-Scholar/0.1 (local research MVP; single-user)"
ARXIV_MIN_INTERVAL = 3.2  # seconds between HTTP requests (arXiv asks >= 3s)
POOLS = ("reproduce", "transfer", "evolve")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

def get_paths(home: Path | str | None = None) -> dict[str, Path]:
    root = Path(home) if home else DEFAULT_HOME
    p = {
        "root": root,
        "raw": root / "raw",
        "raw_sync": root / "raw" / "sync",
        "parquet": root / "parquet",
        "index": root / "index",
        "cards": root / "cards",
        "digests": root / "digests",
        "lineage": root / "lineage",
        "papers": root / "parquet" / "papers.parquet",
        "snapshot": root / "parquet" / "snapshot.parquet",
        "scored": root / "index" / "scored.parquet",
        "stats": root / "index" / "stats_latest.json",
        "experiments": root / "lineage" / "experiments.jsonl",
    }
    return p


def ensure_dirs(paths: dict[str, Path]) -> None:
    for k in ("raw", "raw_sync", "parquet", "index", "cards", "digests", "lineage"):
        paths[k].mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Track / category rules
# ---------------------------------------------------------------------------

TRACK_CATEGORIES: dict[str, list[str]] = {
    "quant": [
        "q-fin.CP", "q-fin.EC", "q-fin.GN", "q-fin.MF", "q-fin.PM",
        "q-fin.PR", "q-fin.RM", "q-fin.ST", "q-fin.TR",
    ],
    "ml_stat": ["stat.ML", "cs.LG", "math.ST", "math.PR"],
    "cross_domain": [
        "physics.soc-ph", "nlin.AO", "nlin.CD", "nlin.CG", "nlin.PS",
        "nlin.SI", "cs.SI",
    ],
}


def _is_cross_cat(cat: str) -> bool:
    return cat == "cs.SI" or cat.startswith("physics.soc-ph") or cat.startswith("nlin.")


def _is_ml_cat(cat: str) -> bool:
    return cat in ("stat.ML", "cs.LG", "math.ST", "math.PR") or cat.startswith("cs.LG.")


def classify_track(categories: str) -> str | None:
    """Priority: quant > cross_domain > ml_stat (cross-listed papers land in the
    highest-priority track; the other track query usually returns them too)."""
    cats = (categories or "").split()
    if any(c.startswith("q-fin.") for c in cats):
        return "quant"
    if any(_is_cross_cat(c) for c in cats):
        return "cross_domain"
    if any(_is_ml_cat(c) for c in cats):
        return "ml_stat"
    return None


# ---------------------------------------------------------------------------
# Parquet helpers (polars + pyarrow)
# ---------------------------------------------------------------------------

PAPER_COLUMNS = [
    "id", "title", "abstract", "authors", "categories", "primary_cat",
    "submitted", "updated", "doi", "journal_ref", "track", "source",
]


def _pl():
    import polars as pl  # lazy so `env` works without polars
    return pl


def empty_papers():
    pl = _pl()
    return pl.DataFrame(schema={
        "id": pl.String, "title": pl.String, "abstract": pl.String,
        "authors": pl.String, "categories": pl.String, "primary_cat": pl.String,
        "submitted": pl.Datetime("us"), "updated": pl.Datetime("us"),
        "doi": pl.String, "journal_ref": pl.String, "track": pl.String,
        "source": pl.String,
    })


def normalize_papers(df):
    pl = _pl()
    if df is None or df.height == 0:
        return empty_papers()
    for c in PAPER_COLUMNS:
        if c not in df.columns:
            df = df.with_columns(pl.lit("").alias(c))
    df = df.select(PAPER_COLUMNS)
    str_cols = [c for c in PAPER_COLUMNS if c not in ("submitted", "updated")]
    df = df.with_columns([pl.col(c).cast(pl.String).fill_null("") for c in str_cols])
    for c in ("submitted", "updated"):
        df = df.with_columns(pl.col(c).cast(pl.Datetime("us")))
    return df


def read_papers(path: Path):
    pl = _pl()
    if not Path(path).exists():
        return empty_papers()
    return normalize_papers(pl.read_parquet(path))


def dedupe_papers(df):
    """Dedupe by arXiv id. Prefer source=arxiv_sync over kaggle_snapshot, then
    the row with the latest `updated` timestamp."""
    pl = _pl()
    df = normalize_papers(df)
    df = df.filter(pl.col("id") != "")
    if df.height == 0:
        return empty_papers()
    df = df.with_columns(
        pl.when(pl.col("source") == "arxiv_sync").then(0).otherwise(1).alias("_prio")
    )
    df = df.sort(["_prio", "updated"], descending=[False, True], nulls_last=True)
    df = df.unique(subset=["id"], keep="first", maintain_order=True).drop("_prio")
    return df.sort(["submitted", "id"], descending=[True, False], nulls_last=True)


def save_papers(df, path: Path):
    df = dedupe_papers(df)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.write_parquet(tmp, compression="zstd")
    os.replace(tmp, path)
    return df


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def human_size(n: int | float) -> str:
    n = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024 or unit == "TB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024
    return f"{n:.1f} TB"


def format_table(headers: list[str], rows: list[Iterable[Any]], max_widths: dict[int, int] | None = None) -> str:
    max_widths = max_widths or {}
    srows = []
    for r in rows:
        rr = []
        for i, v in enumerate(r):
            s = "" if v is None else str(v)
            if i in max_widths and len(s) > max_widths[i]:
                s = s[: max(0, max_widths[i] - 1)] + "…"
            rr.append(s)
        srows.append(rr)
    widths = [len(h) for h in headers]
    for rr in srows:
        for i, s in enumerate(rr):
            widths[i] = max(widths[i], len(s))
    line = lambda vals: "  ".join(v.ljust(widths[i]) for i, v in enumerate(vals)).rstrip()
    out = [line(headers), "  ".join("-" * w for w in widths)]
    out += [line(rr) for rr in srows]
    return "\n".join(out)


def clean_text(s: Any) -> str:
    return " ".join(str(s or "").split())


def parse_date_any(s: Any) -> dt.datetime | None:
    if not s:
        return None
    s = str(s).strip()
    if not s:
        return None
    try:
        if "T" in s:
            return dt.datetime.fromisoformat(s.replace("Z", "+00:00")).replace(tzinfo=None)
        return dt.datetime.strptime(s[:10], "%Y-%m-%d")
    except Exception:
        return None


def arxiv_url(paper_id: str) -> str:
    return f"https://arxiv.org/abs/{paper_id}"


# ---------------------------------------------------------------------------
# arXiv API sync
# ---------------------------------------------------------------------------

ATOM_NS = {
    "a": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
    "os": "http://a9.com/-/spec/opensearch/1.1/",
}


def _proxy_port_open(host: str = "127.0.0.1", port: int = 7890, timeout: float = 0.4) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except Exception:
        return False


def _urlopen(url: str, proxy: str | None, timeout: float = 40):
    handler = urllib.request.ProxyHandler({"http": proxy, "https": proxy} if proxy else {})
    opener = urllib.request.build_opener(handler)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/atom+xml"})
    return opener.open(req, timeout=timeout)


def probe_route(proxy_arg: str = "auto", sleep_fn=None, timeout: float = 15) -> tuple[str | None, str]:
    """Return (proxy_url_or_None, label). Strictly one small probe request."""
    arg = (proxy_arg or "auto").strip()
    if arg.lower() in ("none", "direct", ""):
        candidates: list[tuple[str | None, str]] = [(None, "direct")]
    elif arg.lower() == "auto":
        candidates = [("http://127.0.0.1:7890", "local proxy 127.0.0.1:7890"), (None, "direct")]
    else:
        candidates = [(arg, f"explicit proxy {arg}"), (None, "direct (fallback)")]
    probe_url = ARXIV_API + "?" + urllib.parse.urlencode({"search_query": "cat:q-fin.ST", "max_results": 1})
    errors = []
    for proxy, label in candidates:
        try:
            t0 = time.time()
            resp = _urlopen(probe_url, proxy, timeout=timeout)
            resp.read(256)
            resp.close()
            if sleep_fn:
                sleep_fn()
            return proxy, f"{label} (probe {time.time() - t0:.2f}s)"
        except Exception as e:  # noqa: BLE001
            errors.append(f"{label}: {type(e).__name__}: {e}")
    raise RuntimeError("Cannot reach arXiv API. Tried: " + " | ".join(errors))


class ArxivFetcher:
    """Rate-limited GET with retries; every request is spaced >= 3.2s."""

    def __init__(self, proxy: str | None, min_interval: float = ARXIV_MIN_INTERVAL, verbose: bool = True):
        self.proxy = proxy
        self.min_interval = min_interval
        self.verbose = verbose
        self.request_count = 0
        self._last = 0.0

    def _wait(self) -> None:
        if self._last:
            remain = self.min_interval - (time.time() - self._last)
            if remain > 0:
                time.sleep(remain)

    def get(self, url: str) -> bytes:
        attempts = 4
        last_err: Exception | None = None
        for attempt in range(attempts):
            self._wait()
            try:
                self.request_count += 1
                resp = _urlopen(url, self.proxy)
                data = resp.read()
                resp.close()
                self._last = time.time()
                return data
            except urllib.error.HTTPError as e:
                self._last = time.time()
                last_err = e
                if e.code in (429, 500, 502, 503, 504):
                    wait = 5 * (attempt + 1)
                    if self.verbose:
                        print(f"  [arxiv] HTTP {e.code}, backoff {wait}s ...", flush=True)
                    time.sleep(wait)
                    continue
                raise
            except Exception as e:  # noqa: BLE001
                self._last = time.time()
                last_err = e
                if self.verbose:
                    print(f"  [arxiv] {type(e).__name__}, retrying ...", flush=True)
                time.sleep(4 * (attempt + 1))
        raise RuntimeError(f"arXiv request failed after {attempts} attempts: {last_err}")


def build_arxiv_query(categories: list[str], start: dt.date, end: dt.date) -> str:
    cat_q = " OR ".join(f"cat:{c}" for c in categories)
    return f"({cat_q}) AND submittedDate:[{start:%Y%m%d}0000 TO {end:%Y%m%d}2359]"


def parse_arxiv_feed(xml_bytes: bytes) -> tuple[list[dict], int | None]:
    root = ET.fromstring(xml_bytes)
    total_el = root.find("os:totalResults", ATOM_NS)
    total = None
    if total_el is not None and (total_el.text or "").strip().isdigit():
        total = int(total_el.text.strip())
    entries: list[dict] = []
    for e in root.findall("a:entry", ATOM_NS):
        raw_id = (e.findtext("a:id", default="", namespaces=ATOM_NS) or "").strip()
        m = re.search(r"arxiv\.org/abs/(.+?)(?:v\d+)?$", raw_id)
        pid = m.group(1) if m else raw_id
        pid = re.sub(r"v\d+$", "", pid)
        if not pid or pid.lower() == "error":
            continue
        title = clean_text(e.findtext("a:title", "", ATOM_NS))
        abstract = clean_text(e.findtext("a:summary", "", ATOM_NS))
        authors = "; ".join(
            clean_text(a.findtext("a:name", "", ATOM_NS))
            for a in e.findall("a:author", ATOM_NS)
            if clean_text(a.findtext("a:name", "", ATOM_NS))
        )
        cats = [c.get("term") for c in e.findall("a:category", ATOM_NS) if c.get("term")]
        pc_el = e.find("arxiv:primary_category", ATOM_NS)
        primary = pc_el.get("term") if pc_el is not None and pc_el.get("term") else (cats[0] if cats else "")
        published = parse_date_any(e.findtext("a:published", "", ATOM_NS))
        updated = parse_date_any(e.findtext("a:updated", "", ATOM_NS)) or published
        doi = clean_text(e.findtext("arxiv:doi", "", ATOM_NS))
        jref = clean_text(e.findtext("arxiv:journal_ref", "", ATOM_NS))
        entries.append({
            "id": pid,
            "title": title,
            "abstract": abstract,
            "authors": authors,
            "categories": " ".join(cats),
            "primary_cat": primary,
            "submitted": published or updated,
            "updated": updated or published,
            "doi": doi,
            "journal_ref": jref,
            "track": classify_track(" ".join(cats)) or "",
            "source": "arxiv_sync",
        })
    return entries, total


def fetch_track(
    fetcher: ArxivFetcher,
    track: str,
    categories: list[str],
    start: dt.date,
    end: dt.date,
    max_results: int,
    raw_dir: Path,
    page_size: int = 100,
) -> tuple[list[dict], int, int | None]:
    query = build_arxiv_query(categories, start, end)
    all_rows: list[dict] = []
    total: int | None = None
    offset = 0
    while len(all_rows) < max_results:
        n = min(page_size, max_results - len(all_rows))
        url = ARXIV_API + "?" + urllib.parse.urlencode({
            "search_query": query, "start": offset, "max_results": n,
            "sortBy": "submittedDate", "sortOrder": "descending",
        })
        raw = fetcher.get(url)
        (raw_dir / f"{track}_start{offset:04d}.xml").write_bytes(raw)
        entries, total = parse_arxiv_feed(raw)
        if not entries:
            break
        for e in entries:
            e["track"] = classify_track(e["categories"]) or track
        all_rows.extend(entries)
        offset += len(entries)
        if total is not None and offset >= total:
            break
        if len(all_rows) >= max_results:
            break
    return all_rows[:max_results], offset, total


def cmd_sync(args) -> int:
    paths = get_paths(args.home)
    ensure_dirs(paths)
    today = dt.date.today()
    days = max(1, int(args.days))
    start = today - dt.timedelta(days=days)
    end = today + dt.timedelta(days=1)
    run_id = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    raw_dir = paths["raw_sync"] / run_id
    raw_dir.mkdir(parents=True, exist_ok=True)

    route_proxy, route_label = probe_route(args.proxy, sleep_fn=lambda: time.sleep(ARXIV_MIN_INTERVAL))
    print(f"[sync] route: {route_label}; window: {start} .. {today} ({days}d incl. buffer to {end})")
    fetcher = ArxivFetcher(route_proxy, verbose=True)

    limits = {"quant": args.max_quant, "ml_stat": args.max_ml, "cross_domain": args.max_cross}
    fetched_rows: list[dict] = []
    per_track_meta: dict[str, Any] = {}
    for track in ("quant", "ml_stat", "cross_domain"):
        mx = max(1, int(limits[track]))
        rows, returned, total = fetch_track(
            fetcher, track, TRACK_CATEGORIES[track], start, end, mx, raw_dir
        )
        per_track_meta[track] = {
            "query_max_results": mx, "returned": returned, "api_total_in_window": total,
            "kept": len(rows),
        }
        fetched_rows.extend(rows)
        print(f"[sync] {track:<12} requested={mx:<4} returned={len(rows):<4} api_total={total} requests_so_far={fetcher.request_count}")

    new_df = pl_from_rows(fetched_rows)
    existing = read_papers(paths["papers"])
    before_ids = set(existing["id"].to_list()) if existing.height else set()
    merged = save_papers(pl_concat(existing, new_df), paths["papers"])

    rows_after_dedupe = set(new_df["id"].to_list()) if new_df.height else set()
    track_counts: dict[str, int] = {}
    for r in fetched_rows:
        track_counts[r["track"]] = track_counts.get(r["track"], 0) + 1

    meta = {
        "run_id": run_id,
        "created_at": dt.datetime.now().isoformat(timespec="seconds"),
        "date_window": [str(start), str(today)],
        "route": route_label,
        "requests": fetcher.request_count,
        "raw_entries": len(fetched_rows),
        "unique_entries": len(rows_after_dedupe),
        "new_ids": len(rows_after_dedupe - before_ids),
        "updated_ids": len(rows_after_dedupe & before_ids),
        "total_in_papers_parquet": merged.height,
        "tracks": per_track_meta,
        "raw_track_counts": track_counts,
        "raw_xml_dir": str(raw_dir),
    }
    atomic_write_text(raw_dir / "meta.json", json.dumps(meta, ensure_ascii=False, indent=2))
    print(f"[sync] fetched={len(fetched_rows)} unique={len(rows_after_dedupe)} new={meta['new_ids']} updated={meta['updated_ids']} total_in_parquet={merged.height} requests={fetcher.request_count}")
    print(f"[sync] raw XML pages: {raw_dir}")
    print(f"[sync] papers.parquet: {paths['papers']} ({human_size(paths['papers'].stat().st_size)})")
    return 0


def pl_from_rows(rows: list[dict]):
    pl = _pl()
    if not rows:
        return empty_papers()
    return normalize_papers(pl.from_dicts(rows))


def pl_concat(a, b):
    pl = _pl()
    if a.height == 0:
        return b
    if b.height == 0:
        return a
    return pl.concat([normalize_papers(a), normalize_papers(b)], how="vertical_relaxed")


# ---------------------------------------------------------------------------
# Kaggle snapshot streaming importer
# ---------------------------------------------------------------------------

def parse_snapshot_record(rec: dict) -> dict:
    """Map one Kaggle arxiv-metadata-oai-snapshot JSON object to our schema."""
    pid = str(rec.get("id", "")).strip()
    pid = re.sub(r"v\d+$", "", pid)
    cats = " ".join(str(rec.get("categories", "")).split())
    title = clean_text(rec.get("title", ""))
    abstract = clean_text(rec.get("abstract", ""))
    authors = clean_text(rec.get("authors", ""))
    update = parse_date_any(rec.get("update_date"))
    versions = rec.get("versions") or []
    created = []
    if isinstance(versions, list):
        for v in versions:
            if isinstance(v, dict):
                d = parse_date_any(v.get("created"))
                if d:
                    created.append(d)
    submitted = min(created) if created else update
    updated = update or submitted
    doi = clean_text(rec.get("doi", ""))
    jref = clean_text(rec.get("journal-ref", ""))
    primary = cats.split()[0] if cats else ""
    return {
        "id": pid, "title": title, "abstract": abstract, "authors": authors,
        "categories": cats, "primary_cat": primary,
        "submitted": submitted, "updated": updated,
        "doi": doi, "journal_ref": jref, "track": classify_track(cats),
        "source": "kaggle_snapshot",
    }


def _open_snapshot_stream(path: Path):
    """Return (text_stream, closer, member_name). Supports .json/.jsonl/.gz/.zip."""
    name = path.name.lower()
    if name.endswith(".zip"):
        zf = zipfile.ZipFile(path)
        member = None
        for n in zf.namelist():
            ln = n.lower()
            if ln.endswith((".json", ".jsonl", ".ndjson", ".json.gz", ".jsonl.gz")):
                member = n
                break
        if member is None:
            zf.close()
            raise ValueError(f"No .json/.jsonl member inside zip: {path}")
        raw = zf.open(member)
        if member.lower().endswith(".gz"):
            raw = gzip.GzipFile(fileobj=raw)
        return io.TextIOWrapper(raw, encoding="utf-8", errors="replace"), zf, member
    if name.endswith(".gz"):
        raw = gzip.open(path, "rb")
        return io.TextIOWrapper(raw, encoding="utf-8", errors="replace"), None, path.name
    return open(path, "r", encoding="utf-8", errors="replace"), None, path.name


def import_snapshot_file(
    input_path: Path | str,
    out_path: Path | str,
    batch_size: int = 20000,
    keep_other: bool = False,
    limit: int | None = None,
    progress_every: int = 200000,
) -> dict:
    """Stream-import Kaggle snapshot JSONL into a Parquet file without loading
    the whole dump into memory (PyArrow ParquetWriter + fixed batch size)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    input_path = Path(input_path)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    schema = pa.schema([
        ("id", pa.string()), ("title", pa.string()), ("abstract", pa.string()),
        ("authors", pa.string()), ("categories", pa.string()), ("primary_cat", pa.string()),
        ("submitted", pa.timestamp("us")), ("updated", pa.timestamp("us")),
        ("doi", pa.string()), ("journal_ref", pa.string()), ("track", pa.string()),
        ("source", pa.string()),
    ])
    cols = [f.name for f in schema]
    tmp = out_path.with_name(out_path.name + ".tmp")
    stats = {
        "input": str(input_path), "output": str(out_path), "lines_read": 0,
        "kept": 0, "skipped_other": 0, "malformed": 0, "empty_ids": 0,
        "tracks": {}, "min_submitted": None, "max_submitted": None,
        "batch_size": batch_size, "keep_other": keep_other, "limit": limit,
    }
    stream, closer, member = _open_snapshot_stream(input_path)
    writer = pq.ParquetWriter(tmp, schema, compression="zstd")
    buf: list[dict] = []

    def flush() -> None:
        if not buf:
            return
        data = {c: [row[c] for row in buf] for c in cols}
        table = pa.Table.from_pydict(data, schema=schema)
        writer.write_table(table)
        buf.clear()

    try:
        for line in stream:
            stats["lines_read"] += 1
            s = line.strip()
            if not s or s in ("[", "]"):
                continue
            if s.endswith(","):
                s = s[:-1]
            try:
                rec = json.loads(s)
            except Exception:
                stats["malformed"] += 1
                continue
            if not isinstance(rec, dict):
                stats["malformed"] += 1
                continue
            row = parse_snapshot_record(rec)
            if not row["id"]:
                stats["empty_ids"] += 1
                continue
            if row["track"] is None:
                if not keep_other:
                    stats["skipped_other"] += 1
                    if limit and stats["kept"] + stats["skipped_other"] + stats["malformed"] >= limit:
                        break
                    continue
                row["track"] = "other"
            buf.append(row)
            stats["kept"] += 1
            tr = row["track"]
            stats["tracks"][tr] = stats["tracks"].get(tr, 0) + 1
            sd = row["submitted"]
            if sd is not None:
                if stats["min_submitted"] is None or sd < stats["min_submitted"]:
                    stats["min_submitted"] = sd
                if stats["max_submitted"] is None or sd > stats["max_submitted"]:
                    stats["max_submitted"] = sd
            if len(buf) >= batch_size:
                flush()
                if progress_every and stats["kept"] % progress_every < batch_size:
                    print(f"[import] kept={stats['kept']} lines={stats['lines_read']} ...", flush=True)
            if limit and stats["lines_read"] >= limit:
                break
        flush()
    finally:
        writer.close()
        stream.close()
        if closer is not None:
            closer.close()

    if stats["kept"] == 0:
        try:
            tmp.unlink()
        except OSError:
            pass
        stats["output_bytes"] = 0
        stats["member"] = member
        return stats
    os.replace(tmp, out_path)
    stats["output_bytes"] = out_path.stat().st_size
    stats["member"] = member
    stats["min_submitted"] = stats["min_submitted"].strftime("%Y-%m-%d") if stats["min_submitted"] else None
    stats["max_submitted"] = stats["max_submitted"].strftime("%Y-%m-%d") if stats["max_submitted"] else None
    return stats


def cmd_import_snapshot(args) -> int:
    paths = get_paths(args.home)
    ensure_dirs(paths)
    if args.input:
        inp = Path(args.input)
    else:
        candidates = [
            paths["raw"] / "arxiv-metadata-oai-snapshot.json",
            paths["raw"] / "arxiv-metadata-oai-snapshot.json.gz",
            paths["raw"] / "arxiv-metadata-oai-snapshot.json.zip",
            paths["raw"] / "arxiv-metadata-oai-snapshot.zip",
        ]
        inp = next((c for c in candidates if c.exists()), candidates[0])
    if not inp.exists():
        print(f"[import] input not found: {inp}\n[import] put Kaggle snapshot under {paths['raw']} or pass --input <file.json|.jsonl|.gz|.zip>")
        return 2
    out = Path(args.out) if args.out else paths["snapshot"]
    stats = import_snapshot_file(
        inp, out, batch_size=args.batch_size, keep_other=args.keep_other, limit=args.limit
    )
    print(f"[import] input={stats['input']} member={stats.get('member')}")
    print(f"[import] lines_read={stats['lines_read']} kept={stats['kept']} skipped_other={stats['skipped_other']} malformed={stats['malformed']} empty_ids={stats['empty_ids']}")
    print(f"[import] tracks={stats['tracks']} submitted_range={stats['min_submitted']}..{stats['max_submitted']}")
    print(f"[import] output={stats['output']} size={human_size(stats['output_bytes'])}")
    if args.merge_into_papers and stats["kept"] > 0:
        snap = read_papers(out)
        merged = save_papers(pl_concat(read_papers(paths["papers"]), snap), paths["papers"])
        print(f"[import] merged into {paths['papers']} -> {merged.height} papers ({human_size(paths['papers'].stat().st_size)})")
    return 0


# ---------------------------------------------------------------------------
# env check
# ---------------------------------------------------------------------------

def cmd_env(args) -> int:
    paths = get_paths(args.home)
    ensure_dirs(paths)
    print("== AlphaLab Scholar environment ==")
    print(f"python           : {sys.version.split()[0]} ({sys.executable})")
    try:
        usage = shutil.disk_usage(paths["root"].anchor or str(paths["root"]))
        print(f"disk {paths['root'].anchor or '/'} free     : {human_size(usage.free)} / {human_size(usage.total)} (used {human_size(usage.used)})")
    except Exception as e:  # noqa: BLE001
        print(f"disk free        : unavailable ({e})")
    print(f"scholar home     : {paths['root']}")
    pkgs = ["polars", "pyarrow", "duckdb", "httpx", "requests", "pandas", "numpy", "kaggle"]
    import importlib.metadata as md
    parts = []
    for p in pkgs:
        try:
            parts.append(f"{p}={md.version(p)}")
        except md.PackageNotFoundError:
            parts.append(f"{p}=MISSING")
    print("python packages  : " + ", ".join(parts))
    kaggle_cli = shutil.which("kaggle")
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    env_user = bool(os.environ.get("KAGGLE_USERNAME"))
    env_key = bool(os.environ.get("KAGGLE_KEY"))
    print(f"kaggle cli       : {kaggle_cli or 'not found'}")
    print(f"kaggle creds     : ~/.kaggle/kaggle.json={'yes' if kaggle_json.exists() else 'no'}, env KAGGLE_USERNAME={'yes' if env_user else 'no'}, KAGGLE_KEY={'yes' if env_key else 'no'}")
    raw_files = sorted(p for p in paths["raw"].glob("*") if p.is_file())
    print(f"raw snapshot     : {[f.name + ' (' + human_size(f.stat().st_size) + ')' for f in raw_files] or 'none'}")
    print(f"proxy 127.0.0.1:7890 port: {'open' if _proxy_port_open() else 'closed'}")
    print(f"proxy env        : HTTP_PROXY={os.environ.get('HTTP_PROXY') or os.environ.get('http_proxy') or '-'} HTTPS_PROXY={os.environ.get('HTTPS_PROXY') or os.environ.get('https_proxy') or '-'}")
    if args.probe:
        try:
            proxy, label = probe_route(args.proxy)
            print(f"arxiv probe      : OK via {label}")
        except Exception as e:  # noqa: BLE001
            print(f"arxiv probe      : FAILED ({e})")
    else:
        print("arxiv probe      : skipped (use `env --probe` to test direct/proxy)")
    for key in ("papers", "snapshot", "scored", "experiments"):
        p = paths[key]
        if p.exists():
            extra = ""
            if p.suffix == ".parquet":
                try:
                    extra = f", rows={len(_pl().read_parquet(p, columns=['id']))}"
                except Exception:
                    extra = ""
            print(f"{key:<16} : {p} ({human_size(p.stat().st_size)}{extra})")
        else:
            print(f"{key:<16} : not created yet")
    return 0


# ---------------------------------------------------------------------------
# stats
# ---------------------------------------------------------------------------

def _group_counts(df, col: str, date_col: bool = False):
    pl = _pl()
    if date_col:
        out = df.filter(pl.col(col).is_not_null()).group_by(pl.col(col).dt.date().alias("key")).len()
    else:
        out = df.group_by(pl.col(col).fill_null("")).len()
    out = out.rename({out.columns[-1]: "n"})
    return out


def compute_stats(path: Path) -> dict:
    pl = _pl()
    if not Path(path).exists():
        raise FileNotFoundError(f"Parquet not found: {path}")
    df = read_papers(path)
    size = Path(path).stat().st_size
    total = df.height
    by_track = _group_counts(df, "track").sort("n", descending=True)
    by_cat = _group_counts(df, "primary_cat").sort("n", descending=True)
    dates_df = _group_counts(df, "submitted", date_col=True).sort("key", descending=True)
    valid_dates = df.filter(pl.col("submitted").is_not_null())["submitted"]
    min_date = valid_dates.min().strftime("%Y-%m-%d") if total and valid_dates.len() else None
    max_date = valid_dates.max().strftime("%Y-%m-%d") if total and valid_dates.len() else None
    date_rows = [(str(r["key"]), int(r["n"])) for r in dates_df.iter_rows(named=True)]
    return {
        "file": str(path),
        "parquet_bytes": size,
        "parquet_human": human_size(size),
        "total": total,
        "min_submitted": min_date,
        "max_submitted": max_date,
        "distinct_dates": len(date_rows),
        "date_counts": {d: n for d, n in date_rows},
        "track_counts": {str(r["track"]): int(r["n"]) for r in by_track.iter_rows(named=True)},
        "primary_cat_counts": {str(r["primary_cat"]): int(r["n"]) for r in by_cat.iter_rows(named=True)},
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
    }


def cmd_stats(args) -> int:
    paths = get_paths(args.home)
    ensure_dirs(paths)
    path = Path(args.file) if args.file else paths["papers"]
    if not path.exists():
        print(f"[stats] not found: {path} (run `sync` or `import-snapshot` first)")
        return 2
    st = compute_stats(path)
    print(f"== Scholar stats: {st['file']} ==")
    print(f"total={st['total']}  parquet={st['parquet_human']} ({st['parquet_bytes']} bytes)  submitted={st['min_submitted']}..{st['max_submitted']}  distinct_dates={st['distinct_dates']}")
    print("\n[by track]")
    rows = [(k, v, f"{100.0 * v / max(1, st['total']):.1f}%") for k, v in st["track_counts"].items()]
    print(format_table(["track", "papers", "share"], rows))
    print("\n[by primary_cat]")
    rows = [(k or "(empty)", v, f"{100.0 * v / max(1, st['total']):.1f}%") for k, v in list(st["primary_cat_counts"].items())[: args.top_cats]]
    print(format_table(["primary_cat", "papers", "share"], rows))
    print(f"\n[by submitted date] (latest {args.dates} of {st['distinct_dates']} dates)")
    rows = [(d, n) for d, n in list(st["date_counts"].items())[: args.dates]]
    print(format_table(["date", "papers"], rows))
    if args.save:
        payload = dict(st)
        payload["date_counts"] = dict(list(st["date_counts"].items())[: max(400, args.dates)])
        atomic_write_text(paths["stats"], json.dumps(payload, ensure_ascii=False, indent=2))
        print(f"\n[stats] saved -> {paths['stats']}")
    return 0


# ---------------------------------------------------------------------------
# search (DuckDB, fallback polars)
# ---------------------------------------------------------------------------

def _escape_like(s: str) -> str:
    return s.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _search_files(paths: dict[str, Path], args) -> list[Path]:
    files = [Path(args.file)] if getattr(args, "file", None) else [paths["papers"]]
    if getattr(args, "include_snapshot", False) and not getattr(args, "file", None):
        files.append(paths["snapshot"])
    return [f for f in files if f.exists()]


def search_duckdb(files: list[Path], terms: list[str], track: str | None, cat: str | None,
                  start: str | None, end: str | None, limit: int) -> list[dict]:
    import duckdb
    con = duckdb.connect()
    files_sql = ", ".join("'" + str(f).replace("'", "''") + "'" for f in files)
    sel_params: list[Any] = []
    if terms:
        parts = []
        for t in terms:
            pat = f"%{_escape_like(t)}%"
            parts.append("(CASE WHEN title ILIKE ? ESCAPE '\\' THEN 2 ELSE 0 END + CASE WHEN abstract ILIKE ? ESCAPE '\\' THEN 1 ELSE 0 END)")
            sel_params.extend([pat, pat])
        rel_sql = " + ".join(parts)
    else:
        rel_sql = "0"
    where = []
    where_params: list[Any] = []
    for t in terms:
        pat = f"%{_escape_like(t)}%"
        where.append("(title ILIKE ? ESCAPE '\\' OR abstract ILIKE ? ESCAPE '\\')")
        where_params.extend([pat, pat])
    if track:
        where.append("track = ?")
        where_params.append(track)
    if cat:
        if cat.endswith(".*"):
            prefix = cat[:-1]
            where.append("(' ' || categories || ' ') LIKE ?")
            where_params.append(f"% {prefix}%")
        else:
            where.append("list_contains(string_split(categories, ' '), ?)")
            where_params.append(cat)
    if start:
        where.append("CAST(submitted AS DATE) >= CAST(? AS DATE)")
        where_params.append(start)
    if end:
        where.append("CAST(submitted AS DATE) <= CAST(? AS DATE)")
        where_params.append(end)
    where_sql = (" WHERE " + " AND ".join(where)) if where else ""
    order_sql = " ORDER BY rel DESC, submitted DESC" if terms else " ORDER BY submitted DESC"
    sql = (
        f"SELECT id, title, track, primary_cat, CAST(submitted AS DATE) AS submitted, source, abstract, "
        f"CAST(({rel_sql}) AS DOUBLE) AS rel "
        f"FROM read_parquet([{files_sql}], union_by_name = true)"
        f"{where_sql}{order_sql} LIMIT ?"
    )
    cur = con.execute(sql, sel_params + where_params + [int(limit)])
    names = [d[0] for d in cur.description]
    out = []
    for row in cur.fetchall():
        d = dict(zip(names, row))
        d["submitted"] = str(d["submitted"]) if d["submitted"] is not None else ""
        d["url"] = arxiv_url(d["id"])
        out.append(d)
    con.close()
    return out


def search_polars(files: list[Path], terms: list[str], track: str | None, cat: str | None,
                  start: str | None, end: str | None, limit: int) -> list[dict]:
    pl = _pl()
    dfs = []
    for f in files:
        d = read_papers(f)
        if d.height:
            dfs.append(d)
    if not dfs:
        return []
    df = pl.concat(dfs, how="vertical_relaxed")
    rel_expr = pl.lit(0.0)
    for t in terms:
        esc = re.escape(t)
        cond = pl.col("title").str.contains(f"(?i){esc}") | pl.col("abstract").str.contains(f"(?i){esc}")
        df = df.filter(cond)
        rel_expr = rel_expr + pl.when(pl.col("title").str.contains(f"(?i){esc}")).then(2.0).otherwise(0.0) + \
            pl.when(pl.col("abstract").str.contains(f"(?i){esc}")).then(1.0).otherwise(0.0)
    if track:
        df = df.filter(pl.col("track") == track)
    if cat:
        if cat.endswith(".*"):
            df = df.filter(pl.col("categories").str.contains(f"(^| ){re.escape(cat[:-1])}"))
        else:
            df = df.filter(pl.col("categories").str.split(" ").list.contains(cat))
    if start:
        df = df.filter(pl.col("submitted").dt.date() >= dt.date.fromisoformat(start))
    if end:
        df = df.filter(pl.col("submitted").dt.date() <= dt.date.fromisoformat(end))
    df = df.with_columns(rel_expr.alias("rel"))
    sort_cols = ["rel", "submitted"] if terms else ["submitted"]
    df = df.sort(sort_cols, descending=[True, True]).head(int(limit))
    out = []
    for r in df.iter_rows(named=True):
        d = {k: r.get(k) for k in ("id", "title", "track", "primary_cat", "abstract", "source", "rel")}
        d["submitted"] = r["submitted"].strftime("%Y-%m-%d") if r["submitted"] else ""
        d["url"] = arxiv_url(d["id"])
        out.append(d)
    return out


def run_search(files: list[Path], terms: list[str], track: str | None, cat: str | None,
               start: str | None, end: str | None, limit: int) -> tuple[list[dict], str, float]:
    t0 = time.perf_counter()
    backend = "duckdb"
    try:
        rows = search_duckdb(files, terms, track, cat, start, end, limit)
    except ImportError:
        backend = "polars"
        rows = search_polars(files, terms, track, cat, start, end, limit)
    return rows, backend, (time.perf_counter() - t0) * 1000.0


def cmd_search(args) -> int:
    paths = get_paths(args.home)
    ensure_dirs(paths)
    files = _search_files(paths, args)
    if not files:
        print(f"[search] no parquet found at {paths['papers']} (run `sync` first)")
        return 2
    query = args.query or ""
    terms = [t for t in shlex.split(query, posix=True) if t.strip()] if query.strip() else []
    rows, backend, ms = run_search(files, terms, args.track, args.cat, args.start, args.end, args.limit)
    if args.json:
        print(json.dumps({"query": query, "terms": terms, "track": args.track, "cat": args.cat,
                          "start": args.start, "end": args.end, "backend": backend,
                          "elapsed_ms": round(ms, 2), "returned": len(rows), "results": rows},
                         ensure_ascii=False, indent=2))
        return 0
    print(f"[search] backend={backend} terms={terms} track={args.track} cat={args.cat} dates={args.start or '..'}..{args.end or '..'} hits={len(rows)} elapsed={ms:.1f}ms")
    if not rows:
        print("(no results)")
        return 0
    table_rows = []
    for r in rows:
        table_rows.append((r["id"], r["submitted"], r["track"], r["primary_cat"], f"{r['rel']:.0f}", r["title"]))
    print(format_table(["id", "date", "track", "primary_cat", "rel", "title"], table_rows,
                       max_widths={5: args.width}))
    if args.snippet:
        print("\n[snippets]")
        for r in rows[: min(5, len(rows))]:
            print(f"- {r['id']} [{r['rel']:.0f}]: {r['abstract'][:280]}...")
    return 0


# ---------------------------------------------------------------------------
# Rule-based scoring & three-pool routing
# ---------------------------------------------------------------------------

# (group key, Chinese display label, cap points, [(compiled regex, weight, label), ...])
def _rx(pattern: str):
    return re.compile(pattern, re.IGNORECASE)


SCORE_GROUPS: list[tuple[str, str, int, list[tuple[re.Pattern, int, str]]]] = [
    ("fin", "金融实证/因子/组合", 26, [
        (_rx(r"asset pric"), 6, "asset pricing"),
        (_rx(r"cross[-\s]section"), 6, "cross-section"),
        (_rx(r"factor model|factor (?:zoo|investing|premia|pricing|return|exposure|loading|momentum|construction|timing|selection)|risk factor|multi[-\s]?factor"), 6, "factor"),
        (_rx(r"anomal(?:y|ies)"), 5, "anomaly"),
        (_rx(r"portfolio"), 5, "portfolio"),
        (_rx(r"expected returns?|return predictability|predict(?:ing|ive|ability)? (?:stock |asset |cross[-\s]section |excess )?returns?|excess returns?|stock return"), 5, "return predictability"),
        (_rx(r"stock (?:market|prices?|liquidity|trading|performance|selection|valuation)|equity market"), 5, "stock market"),
        (_rx(r"equity premium|mutual fund|hedge fund|index fund|exchange[-\s]traded|smart beta|robo[-\s]advising"), 4, "funds"),
        (_rx(r"\balpha\b|abnormal return|excess performance|active return"), 4, "alpha"),
        (_rx(r"volatility|variance risk|idiosyncratic risk|tail risk|downside risk|systemic risk|credit risk|liquidity risk"), 4, "risk"),
        (_rx(r"\boptions?\b|derivative|futures|term structure|yield curve|implied volatility"), 4, "derivatives"),
        (_rx(r"market microstructure|limit order|order flow|bid[-\s]ask|high[-\s]frequency trading"), 4, "microstructure"),
        (_rx(r"trading strateg|backtest|investment strateg|asset allocation|portfolio choice|portfolio optimization"), 4, "strategy"),
        (_rx(r"liquidity|illiquidity|turnover|trading volume"), 3, "liquidity"),
        (_rx(r"bank|banking|credit|default risk|financial stability|monetary policy|macroeconomic"), 3, "banking/macro"),
        (_rx(r"corporate finance|dividend|earnings|valuation|\bipo\b|merger|buyback|capital structure"), 3, "corporate finance"),
        (_rx(r"cryptocurrenc|bitcoin|defi"), 2, "crypto"),
        (_rx(r"commodity|oil price|gold|exchange rate|currency"), 2, "commodity/fx"),
        (_rx(r"housing|real estate|mortgage"), 2, "real estate"),
    ]),
    ("quant", "量化方法/随机模型", 10, [
        (_rx(r"stochastic (?:volatility|differential|process|control|discount|optimization)|brownian|jump[-\s]diffusion|l[eé]vy|diffusion process|ornstein"), 4, "stochastic"),
        (_rx(r"garch|arch model|realized volatility|stochastic volatility"), 4, "garch/realized vol"),
        (_rx(r"time series|panel data|state[-\s]space|kalman|hidden markov|cointegrat"), 3, "time series"),
        (_rx(r"econometric|causal inference|instrumental variable|difference[-\s]in[-\s]differences|regression discontinuity"), 3, "causal/econometrics"),
        (_rx(r"forecast(?:ing|ability|s)?|nowcast"), 3, "forecasting"),
        (_rx(r"copula|extreme value|tail dependen"), 3, "copula/tail"),
        (_rx(r"game theor|equilibrium|mechanism design|contract theor"), 2, "game theory"),
        (_rx(r"monte carlo|finite difference|partial differential|\bpde\b"), 2, "numerics"),
    ]),
    ("signal", "信号处理/去噪/分解", 10, [
        (_rx(r"signal processing|denois|de[-\s]noising|noise reduction|filtering|smoothing"), 4, "denoising/filtering"),
        (_rx(r"wavelet|fourier|spectral|hilbert|time[-\s]frequency|frequency domain"), 4, "spectral"),
        (_rx(r"principal component|\bpca\b|singular value|matrix decomposition|tensor decomposition"), 3, "PCA/decomposition"),
        (_rx(r"kalman|particle filter|state estimation|hidden state"), 3, "state estimation"),
        (_rx(r"change[-\s]?point|structural break|regime (?:shift|switch|change)|detrend"), 3, "change-point/regime"),
        (_rx(r"\bsignal\b|\bsignals\b|measurement error|reconstruct"), 2, "signal"),
        (_rx(r"moving average|trend (?:extraction|filter)"), 2, "trend filter"),
    ]),
    ("entropy", "熵/复杂度/相变", 10, [
        (_rx(r"entropy|information theory|mutual information|kullback|kl divergence"), 5, "entropy/info"),
        (_rx(r"phase transition|critical phenomena|criticality|self[-\s]organized|avalanche|percolation"), 5, "phase transition"),
        (_rx(r"complexity|complex systems?|\bchaos\b|chaotic|nonlinear dynamics"), 4, "complexity/chaos"),
        (_rx(r"multifractal|fractal|power[-\s]law|scaling law|long memory|long[-\s]range"), 4, "multifractal/scaling"),
        (_rx(r"hurst|persistence|mean reversion|ergodic|non[-\s]?stationar"), 3, "persistence/Hurst"),
        (_rx(r"tipping point|early warning|regime|collapse|instability|bifurcation|extreme event"), 3, "tipping/instability"),
    ]),
    ("network", "网络/关联/溢出", 10, [
        (_rx(r"\bnetworks?\b|\bgraphs?\b"), 4, "network/graph"),
        (_rx(r"centrality|community detection|clustering coefficient|topolog"), 4, "topology/centrality"),
        (_rx(r"contagion|spillover|connectedness|propagation|information flow|lead[-\s]lag|cross[-\s]market"), 4, "spillover/contagion"),
        (_rx(r"systemic risk|interbank|financial network|cascading|default cascade|too interconnected"), 4, "systemic risk"),
        (_rx(r"\bnode\b|\bedge\b|degree distribution|adjacency|homophily|assortativ"), 2, "graph structure"),
        (_rx(r"social network|social media|collective behavior|herding|\bherd\b"), 3, "collective behavior"),
    ]),
    ("survival", "生存分析/风险率", 8, [
        (_rx(r"survival analysis|survival model|cox(?: proportional)?|hazard (?:rate|function|model)|frailty"), 5, "survival/hazard"),
        (_rx(r"censor(?:ing|ed)|competing risk|failure time|time[-\s]to[-\s]event|duration (?:model|analysis)|event history"), 5, "censoring/duration"),
        (_rx(r"default prediction|bankruptcy|delist|mortality|survival rate"), 3, "default/delist"),
        (_rx(r"renewal process|waiting time|hazard|durability|longevity"), 2, "renewal/waiting"),
    ]),
    ("ml", "机器学习/深度学习", 10, [
        (_rx(r"machine learning|deep learning|neural network|artificial intelligence"), 4, "ML/DL"),
        (_rx(r"transformer|attention mechanism|self[-\s]attention|large language model|\bllms?\b|foundation model|pre[-\s]train"), 4, "transformer/LLM"),
        (_rx(r"reinforcement learning|representation learning|contrastive learning|self[-\s]supervised|meta[-\s]learning"), 4, "representation/RL"),
        (_rx(r"gradient boosting|random forest|xgboost|lightgbm|support vector|\blasso\b|\bridge\b|elastic net|autoencoder|variational inference"), 3, "classical ML"),
        (_rx(r"graph neural|\bgnn\b|message passing|diffusion model|generative model"), 3, "graph/generative"),
        (_rx(r"generalization bound|double descent|overparameteriz|neural tangent"), 2, "learning theory"),
    ]),
    ("evolve", "组合/进化/搜索", 8, [
        (_rx(r"evolutionary|genetic algorithm|genetic programming|symbolic regression|\bmutation\b|mutation operator|\bcrossover\b|fitness"), 5, "evolutionary"),
        (_rx(r"ensemble|hybrid model|fused|model averaging|stacking|mixture of experts|mixture[-\s]of[-\s]experts"), 3, "ensemble/hybrid"),
        (_rx(r"bayesian optimization|hyperparameter|neural architecture search|\bswarm\b|ant colony|simulated annealing"), 3, "optimization search"),
        (_rx(r"metaheuristic|multi[-\s]objective|pareto|novelty search"), 3, "metaheuristic"),
    ]),
    ("china", "A股/中国市场", 6, [
        (_rx(r"\bchina\b|chinese|a[-\s]shares?|shanghai|shenzhen|hong kong|hang seng|mainland"), 5, "China/A-share"),
        (_rx(r"retail investor|emerging market|stock connect|northbound|policy uncertainty|state[-\s]owned|lunar"), 3, "China market structure"),
        (_rx(r"limit[-\s]up|limit[-\s]down|price limit|trading halt|suspension"), 3, "price limits"),
    ]),
]

GROUP_LABELS = {g[0]: g[1] for g in SCORE_GROUPS}
TRACK_PRIOR = {"quant": 12, "cross_domain": 8, "ml_stat": 5}


def score_paper(paper: dict) -> dict:
    """Rule-layer coarse score (0-100) + explainable hits + pool routing."""
    title = paper.get("title") or ""
    abstract = paper.get("abstract") or ""
    categories = paper.get("categories") or ""
    primary_cat = paper.get("primary_cat") or (categories.split()[0] if categories.split() else "")
    track = paper.get("track") or classify_track(categories) or "ml_stat"
    text = f"{title} {abstract}"

    pts: dict[str, int] = {}
    matched: dict[str, list[str]] = {}
    for key, label, cap, patterns in SCORE_GROUPS:
        s = 0
        ms: list[str] = []
        for pat, w, lab in patterns:
            if pat.search(text):
                s += w
                if lab not in ms:
                    ms.append(lab)
        pts[key] = min(cap, s)
        matched[key] = ms

    prior = TRACK_PRIOR.get(track, 5)
    fin_bridge = 5 if (pts["fin"] >= 14 and track != "quant") else 0
    raw_score = 5 + prior + sum(pts.values()) + fin_bridge
    score = round(min(100.0, float(raw_score)), 1)

    cats = categories.split()
    is_qfin = any(c.startswith("q-fin.") for c in cats)
    if is_qfin or pts["fin"] >= 14:
        pool = "reproduce"
    else:
        transfer_pts = pts["signal"] + pts["entropy"] + pts["network"] + pts["survival"]
        ml_pts = pts["ml"] + pts["evolve"]
        is_cross = any(_is_cross_cat(c) for c in cats)
        is_ml = any(_is_ml_cat(c) for c in cats)
        if transfer_pts >= 6 and (is_cross or transfer_pts >= ml_pts):
            pool = "transfer"
        elif ml_pts >= 4 or is_ml:
            pool = "evolve"
        elif transfer_pts >= 3 or is_cross:
            pool = "transfer"
        else:
            pool = "evolve"

    reasons = [f"赛道先验 +{prior}: {track} ({primary_cat})"]
    for key, label, cap, _ in SCORE_GROUPS:
        if pts[key] > 0:
            reasons.append(f"{label} +{pts[key]}: {', '.join(matched[key][:5])}")
    if fin_bridge:
        reasons.append(f"金融实证交叉 +{fin_bridge}")
    return {"score": score, "pool": pool, "reasons": reasons, "points": pts}


SCORED_COLUMNS = ["id", "title", "track", "primary_cat", "submitted", "categories", "score", "pool", "hits"]


def _scored_empty():
    pl = _pl()
    return pl.DataFrame(schema={
        "id": pl.String, "title": pl.String, "track": pl.String, "primary_cat": pl.String,
        "submitted": pl.Datetime("us"), "categories": pl.String, "score": pl.Float64,
        "pool": pl.String, "hits": pl.List(pl.String),
    })


def select_balanced(ranked: list[dict], top_n: int, min_per_pool: int = 4) -> list[dict]:
    """Top-N overall, but guarantee each pool has at least min_per_pool cards."""
    selected = list(ranked[:top_n])
    avail = {p: sum(1 for r in ranked if r["pool"] == p) for p in POOLS}
    for pool in POOLS:
        target = min(min_per_pool, avail[pool])
        while sum(1 for r in selected if r["pool"] == pool) < target:
            extras = [r for r in ranked if r["pool"] == pool and r not in selected]
            if not extras:
                break
            counts = {p: sum(1 for r in selected if r["pool"] == p) for p in POOLS}
            removable = [p for p in POOLS if counts[p] > min(min_per_pool, avail[p])]
            if not removable:
                break
            rp = max(removable, key=lambda p: counts[p])
            victim = min([r for r in selected if r["pool"] == rp], key=lambda r: (r["score"], r["id"]))
            selected.remove(victim)
            selected.append(extras[0])
    selected.sort(key=lambda r: (-r["score"], r["id"]))
    return selected


def run_scoring(home: Path | str | None, top_n: int = 24, source_file: Path | str | None = None,
                date_str: str | None = None, min_per_pool: int = 4, verbose: bool = True) -> dict:
    paths = get_paths(home)
    ensure_dirs(paths)
    src = Path(source_file) if source_file else paths["papers"]
    if not src.exists():
        raise FileNotFoundError(f"papers parquet not found: {src} (run `sync` first)")
    df = read_papers(src)
    date_str = date_str or dt.date.today().isoformat()
    scored_rows: list[dict] = []
    paper_by_id: dict[str, dict] = {}
    for row in df.iter_rows(named=True):
        res = score_paper(row)
        scored_rows.append({
            "id": row["id"], "title": row["title"], "track": row["track"],
            "primary_cat": row["primary_cat"], "submitted": row["submitted"],
            "categories": row["categories"], "score": float(res["score"]),
            "pool": res["pool"], "hits": res["reasons"],
        })
        paper_by_id[row["id"]] = row
    pl = _pl()
    scored = pl.DataFrame(scored_rows, schema=_scored_empty().schema) if scored_rows else _scored_empty()
    scored = scored.sort(["score", "submitted"], descending=[True, True])
    tmp = paths["scored"].with_name(paths["scored"].name + ".tmp")
    scored.write_parquet(tmp, compression="zstd")
    os.replace(tmp, paths["scored"])

    ranked = scored.to_dicts()
    cards_selected = select_balanced(ranked, top_n, min_per_pool=min_per_pool)
    cards = []
    for r in cards_selected:
        pp = paper_by_id.get(r["id"], {})
        authors = [a.strip() for a in (pp.get("authors") or "").split(";") if a.strip()]
        cards.append({
            "paper_id": r["id"],
            "title": r["title"],
            "track": r["track"],
            "pool": r["pool"],
            "score": r["score"],
            "primary_cat": r["primary_cat"],
            "categories": r["categories"],
            "submitted": r["submitted"].strftime("%Y-%m-%d") if r["submitted"] else "",
            "authors_short": ", ".join(authors[:3]) + (" et al." if len(authors) > 3 else ""),
            "reasons": r["hits"][:7],
            "url": arxiv_url(r["id"]),
            "abstract_excerpt": (pp.get("abstract") or "")[:500],
            "doi": pp.get("doi") or "",
            "source": pp.get("source") or "",
        })
    cards_path = paths["cards"] / f"{date_str}_candidates.jsonl"
    cards_text = "\n".join(json.dumps(c, ensure_ascii=False) for c in cards) + ("\n" if cards else "")
    atomic_write_text(cards_path, cards_text)
    pool_counts: dict[str, int] = {}
    for r in scored_rows:
        pool_counts[r["pool"]] = pool_counts.get(r["pool"], 0) + 1
    if verbose:
        print(f"[score] papers={len(scored_rows)} scored_parquet={paths['scored']} cards={len(cards)} -> {cards_path}")
        print(f"[score] pools={pool_counts} top_score={ranked[0]['score'] if ranked else 0}")
    return {
        "scored": scored, "ranked": ranked, "cards": cards, "cards_path": cards_path,
        "paper_by_id": paper_by_id, "pool_counts": pool_counts, "date": date_str,
    }


def cmd_score(args) -> int:
    paths = get_paths(args.home)
    try:
        res = run_scoring(args.home, top_n=args.top, source_file=args.file, date_str=args.date)
    except FileNotFoundError as e:
        print(f"[score] {e}")
        return 2
    print(format_table(["#", "id", "pool", "score", "track", "primary_cat", "title"],
                       [(i + 1, c["paper_id"], c["pool"], c["score"], c["track"], c["primary_cat"], c["title"])
                        for i, c in enumerate(res["cards"][: args.show])],
                       max_widths={6: 70}))
    print(f"[score] cards written: {res['cards_path']}")
    return 0


# ---------------------------------------------------------------------------
# Factor idea templates (grounded into real papers at digest time)
# ---------------------------------------------------------------------------

FACTOR_TEMPLATES: list[dict[str, Any]] = [
    {
        "id": "uncertainty_ivol",
        "name": "特质波动/不确定性折价（Volatility Risk Discount）",
        "match": r"idiosyncratic volatility|volatility|variance risk|risk premium|expected return|uncertainty|tail risk|jump risk|implied volatility|stochastic volatility|rough volatility",
        "require": r"idiosyncratic|stock returns?|equity returns?|cross[-\s]section|asset pricing|expected returns?|return predict",
        "exclude": r"molecul|protein|epidemic|drug|reddit|NO2|quantum|portfolio optimization|graph attention|option|hedging|volatility swap|field theory|mean[-\s]field|insider|Kyle",
        "weight": 5,
        "logic": "论文把隐含波动率曲面建模为由少数风险因子驱动的随机场（波动率风险具有低维结构）。AlphaLab 暂无期权数据，因此迁移为用复权股价日线收益构造已实现波动与特质波动（对市场收益回归取残差）：高特质不确定性要求更高风险补偿（或低波异象使其被高估），行业内做多低波动、低配高波动。",
        "hypothesis": "剔除市场beta后的20日特质波动越高、或5日/60日波动率比越高，未来20日行业内收益越低，多低波动空高波动在剔除涨跌停后有效。",
        "formula": "r = close_adj.pct_change(); mkt_r = 全市场流通市值加权收益; beta_20 = rolling_cov(r, mkt_r, 20) / rolling_var(mkt_r, 20); resid = r - beta_20 * mkt_r; ivol_20 = rolling_std(resid, 20); rvol_20 = rolling_std(r, 20); vol_ratio = rolling_std(r, 5) / rolling_std(r, 60); score = zscore(-ivol_20 | industry) + 0.3 * zscore(-rvol_20 | industry) - 0.3 * zscore(vol_ratio | industry); 行业内多前20%、空后20%，每20日调仓，剔除ST/停牌/上市<120日",
        "fields": ["close_adj", "circ_mv", "turnover_rate", "industry"],
        "params": {"vol_window": 20, "long_window": 60, "rebalance_days": 20, "industry_neutral": True, "winsorize_pct": 0.01},
        "risk": "短期反转与低波异象高度相关，若未中性化市值/行业会被小盘低波主导；财报季波动跳升时因子回撤；涨跌停与停牌造成不可交易，需剔除一字板；论文原场景是期权曲面，迁移到股票已实现波动属于代理变量，有效性需样本外确认。",
        "fallback": True,
    },
    {
        "id": "entropy_complexity",
        "name": "熵压缩与复杂度预警（Entropy Compression / TDA Early Warning）",
        "match": r"entropy|multifractal|fractal|hurst|long memory|criticality|phase transition|power[-\s]law|topological data analysis|early warning|tipping point|bifurcation|complexity|instabilit|self[-\s]organized|avalanche",
        "require": r"entropy|multifractal|fractal|hurst|long memory|criticality|phase transition|power[-\s]law|topological data analysis|early warning|tipping point|bifurcation|\bchaos\b|complexity",
        "exclude": r"quantum|molecul|protein|epidemic|reddit|NO2|drug",
        "weight": 5,
        "logic": "论文用拓扑数据分析（TDA）、小波与对数周期幂律（LPPLS）检测金融市场不稳定性早期预警信号，说明收益序列的复杂度/熵结构变化领先于剧烈波动。A 股落地为个股收益符号与成交量分布的滚动熵：熵异常压缩（分布过度同质/拥挤）后常伴随即时反转或波动放大；同时可用行业平均熵作为组合降仓风控信号。",
        "hypothesis": "过去20日收益符号熵与成交量分布熵相对于60日基准显著压缩的股票，未来20日行业内收益反转（多熵压缩组、空熵扩张组）；行业熵处于历史低位时因子多空波动放大。",
        "formula": "r = close_adj.pct_change(); p_up = rolling_mean(r > 0, 20); H_ret = -p_up*log(p_up) - (1-p_up)*log(1-p_up); V = volume / rolling_mean(volume, 60); 将 V 在20日窗口按10个分位分箱，p_k 为各箱占比, H_vol = -sum(p_k*log(p_k)); H66_ret = rolling_mean(r > 0, 60); 以60日基准熵 H_base = -H66_ret*log(H66_ret) - (1-H66_ret)*log(1-H66_ret); comp = zscore((H_base - H_ret) | industry) + 0.5 * zscore((mean(H_vol) - H_vol) | industry); score = comp; 行业内多前20%熵压缩、空后20%，每20日调仓",
        "fields": ["close_adj", "volume", "turnover_rate", "circ_mv", "industry"],
        "params": {"short_window": 20, "base_window": 60, "volume_bins": 10, "rebalance_days": 20, "industry_neutral": True, "min_history_days": 120},
        "risk": "窗口长度与分箱数敏感，换手率可能偏高；A股单边趋势/政策行情中熵压缩可能持续而不反转；行业熵与市场波动高度相关，需避免把 market timing 误当截面 alpha；熵估计在停牌/涨跌停截断样本上有偏。",
        "fallback": True,
    },
    {
        "id": "network_spillover",
        "name": "行业关联网络与尾部溢出因子（Network Spillover）",
        "match": r"spillover|contagion|connectedness|network|graph|centrality|topolog|systemic risk|information flow|lead[-\s]lag|tail[-\s]risk|asymmetric",
        "require": r"spillover|contagion|connectedness|cross[-\s]market|lead[-\s]lag|risk propagation|systemic risk|interconnected",
        "exclude": r"molecul|protein|epidemic|drug|reddit|NO2|quantum|social network",
        "weight": 5,
        "logic": "论文用向量自回归连通性（connectedness）度量六个股票市场之间的收益与尾部溢出，发现用平方/立方/四次绝对收益度量时溢出显著更强，并区分风险输出方与吸收方。迁移到 A 股：在行业内用日收益相关与收益平方（波动）相关构建 peer 网络，度高（与同业同涨同跌、尾部联动强）且领先滞后为正的股票风险更集中，未来收益更低；低关联组享有分散化溢价。",
        "hypothesis": "行业内滚动60日收益关联度与收益平方关联度合成网络中心度越高、对行业收益的领先项为正的股票，未来20日收益越低；多低关联组、空高关联组在行业中性后有效。",
        "formula": "r = close_adj.pct_change(); C_ij = rolling_corr(r_i, r_j, 60); C2_ij = rolling_corr(r_i**2, r_j**2, 60); link_ij = max(C_ij, 0) + 0.5 * max(C2_ij, 0)，j 取同行业流通市值前8只（剔除自身）; degree_i = mean_j(link_ij); lag_i = rolling_corr(r_i, lag(industry_ret, 1), 20); relvol_i = rolling_std(r_i, 60) / rolling_std(industry_ret, 60); score = -zscore(degree_i | industry) - 0.5 * zscore(lag_i | industry) + 0.3 * zscore(-relvol_i | industry); 行业内多前20%、空后20%，20日调仓",
        "fields": ["close_adj", "volume", "circ_mv", "total_mv", "turnover_rate", "industry"],
        "params": {"corr_window": 60, "lead_window": 20, "rebalance_days": 20, "max_peers_per_industry": 8, "tail_weight": 0.5},
        "risk": "行业分类口径变化会改变同业集合；牛市中高beta/高关联股票可能领涨；peer 网络必须只用截至t日的数据滚动计算，避免前视；4次收益相关对极端值敏感，需先做缩尾/rank变换。",
        "fallback": True,
    },
    {
        "id": "survival_duration",
        "name": "生存分析动量衰减/持有期择时（Survival-Hazard Holding Period）",
        "match": r"survival|hazard|censor(?:ing|ed)|competing risk|duration|failure time|delist|default prediction|bankruptcy|renewal|waiting time|risk set",
        "require": r"survival analysis|survival model|cox(?: proportional)?|hazard (?:rate|function|model)|censor(?:ing|ed)|competing risk|failure time|time[-\s]to[-\s]event|duration (?:model|analysis)|delist|default prediction|bankruptcy",
        "exclude": r"quantum|molecul|protein|epidemic|reddit|NO2|drug|renewal process|random matrix",
        "weight": 4,
        "logic": "论文用生存分析/风险率建模事件发生时间（违约、退市、状态切换）。迁移到 A 股：把“放量上涨状态已持续天数”视为生存时间，用历史滚动离散风险率估计动量衰减速度，对高风险（状态即将结束）股票提前调出组合，动态决定持有期。",
        "hypothesis": "过去放量上涨状态已持续越久、离散风险率越高的股票，未来20日动量越弱；对高hazard股票缩短持有期至5日可改善多空收益。",
        "formula": "ret20 = close_adj / delay(close_adj, 20) - 1; state = (ret20 > 0) & (volume > rolling_mean(volume, 20)); run_len = 连续state为真天数; 在历史250日样本中估计 hazard_20 = P(未来5日内state结束 | run_len>=10)（按run_len分桶）; score_state = zscore(ret20 | industry); score = np.where(run_len >= 10, score_state - hazard_20 * run_len / 5.0, score_state); 多头按score排序并缩短高hazard组持有期至5日",
        "fields": ["close_adj", "volume", "turnover_rate", "circ_mv", "industry"],
        "params": {"formation_window": 20, "hazard_lookback_days": 250, "max_hold_days": 20, "hazard_threshold": 0.6, "rebalance_days": 5},
        "risk": "A股涨停连板/停牌复牌会扭曲持续期定义；hazard必须用滚动历史窗口估计，否则有前视偏差；本质是动量与反转的混合，牛熊切换时参数漂移；退市/ST状态需单独截尾处理。",
        "fallback": False,
    },
    {
        "id": "liquidity_turnover",
        "name": "异常换手与Amihud非流动性（Liquidity Premium）",
        "match": r"\bturnover\b|illiquidity|amihud|trading volume|order flow|transaction cost|bid[-\s]ask spread|liquidity|volume",
        "require": r"\bturnover\b|illiquidity|amihud|trading volume|bid[-\s]ask spread",
        "exclude": r"hydrodynamic|epidemic|molecul|protein|drug|reddit|NO2|quantum",
        "weight": 4,
        "logic": "论文关注流动性/换手率/订单流与资产定价。A 股散户占比高，异常放量换手常伴随注意力驱动的高估，随后回落；Amihud非流动性则提供流动性溢价。两者合成“高异常换手+低非流动性→高估”的截面打分。",
        "hypothesis": "20日异常换手率（换手/60日均值）越高、Amihud非流动性越低的股票，未来20日收益越低（流动性/注意力溢价反转）。",
        "formula": "amount_proxy = volume * close_adj; ret = close_adj.pct_change(); turn_abn = turnover_rate / rolling_mean(turnover_rate, 60); amihud_20 = rolling_mean(abs(ret) / (amount_proxy + 1e-9), 20); score = -zscore(turn_abn | industry) + 0.5 * zscore(amihud_20 | industry) - 0.3 * zscore(log(circ_mv)); 行业内多前20%、空后20%，20日调仓，剔除ST/停牌/上市<120日",
        "fields": ["close_adj", "volume", "turnover_rate", "circ_mv", "total_mv", "industry"],
        "params": {"window": 20, "base_window": 60, "rebalance_days": 20, "exclude_limit_up": True, "min_list_days": 120},
        "risk": "A股成交量单位（手/股）需统一，复权因子变化会造成amount代理失真；小盘股涨跌停无法成交；异常换手也可能由真实利好驱动，需行业/市值中性化并做双边成本敏感性测试。",
        "fallback": False,
    },
    {
        "id": "denoise_momentum",
        "name": "去噪趋势/小波动量（Denoised Momentum）",
        "match": r"denois|de[-\s]noising|wavelet|filter(?:ing)?|spectral|fourier|principal component|\bpca\b|signal processing|smoothing|trend|momentum|reversal",
        "require": r"momentum|reversal|trend following|price series|technical analysis",
        "exclude": r"quantum|molecul|protein|epidemic|reddit|NO2|drug|option pricing|volatility surface|language[-\s]model|bitcoin|cryptocurrenc|hydrodynamic",
        "weight": 4,
        "logic": "论文讨论从带噪价格序列中提取信号（滤波、小波、谱方法、主成分去噪等）。经济逻辑：日收益包含大量微观结构噪声，平滑/去噪后计算斜率可降低反转噪声、提升动量稳定性并降低换手。",
        "hypothesis": "对过去60日复权收益做小波/移动平均去噪后，去噪价格序列20日斜率最高的股票未来20日跑赢；去噪动量换手率低于原始月度动量。",
        "formula": "logp = log(close_adj); r = logp.diff(); r_hat = rolling_mean(r, 3) 或 5层Haar小波软阈值去噪后重构; P_hat = cumsum(r_hat); slope_20 = rolling_ols_slope(P_hat, 20); resid = P_hat - (a + slope_20 * t); tstat = slope_20 / rolling_std(resid, 20); score = zscore(tstat | industry); 行业内多前20%、空后20%，20日调仓，跳过最近2日",
        "fields": ["close_adj", "volume", "circ_mv", "industry", "turnover_rate"],
        "params": {"denoise_window": 3, "momentum_window": 20, "rebalance_days": 20, "skip_recent_days": 2},
        "risk": "平滑/去噪天然引入滞后，在急跌时退出慢；与经典20日动量相关性高，增量alpha有限；需中性化行业与市值并控制换手成本（双边0.15%+冲击）。",
        "fallback": False,
    },
    {
        "id": "sentiment_attention",
        "name": "新闻/文本情绪与关注度冲击（News Attention Shock）",
        "match": r"\bnews\b|headline|sentiment|textual|conference call|disclosure|attention|earnings releases?|media coverage|social media|continuation|reversal|drift",
        "require": r"\bnews\b|headline|sentiment|textual|conference call|disclosure|investor attention|earnings releases?|social media|media coverage",
        "exclude": r"language[-\s]model representations?|molecul|protein|epidemic|reddit|NO2|drug|option pric|implied volatility|bond[-\s]market news",
        "weight": 4,
        "logic": "论文用新闻文本嵌入（现成嵌入与可解释经济属性嵌入）预测短期收益：新闻驱动的延续与短期反转并存，且在小型公司中延续更持久；文本惊喜还能预测财报后漂移。A 股缺乏文本字段时，用异常换手率/成交量作为关注度代理、近5日收益方向作为情绪代理：高关注度同向冲击后短期延续、随后反转，并按市值分层。",
        "hypothesis": "过去5日异常换手率与收益同向放大的股票（关注度冲击）未来5–10日延续、20日部分反转；小市值组延续更强，大市值组反转更快；多空组合在剔除涨跌停后有效。",
        "formula": "ret = close_adj.pct_change(); attn = turnover_rate / rolling_mean(turnover_rate, 60); shock_5 = rolling_mean(attn, 5); tone_5 = sign(rolling_sum(ret, 5)); raw = shock_5 * tone_5; score_short = zscore(raw | industry) (持有5日); score_long = -zscore(raw | industry) (持有20日); 按 log(circ_mv) 三分层：小/中市值组用 score_short 多前10%空后10%，大市值组用 score_long；单边换手>50%/月时提高成本假设",
        "fields": ["close_adj", "volume", "turnover_rate", "circ_mv", "total_mv", "industry"],
        "params": {"shock_window": 5, "base_window": 60, "hold_short": 5, "hold_long": 20, "size_groups": 3, "exclude_limit_up_down": True},
        "risk": "量价代理无法区分利好/利空新闻与惊喜度；财报、重组与停牌会污染关注度冲击；小市值组流动性差、冲击成本高；短期策略换手高，对交易成本极敏感；论文的文本效应不能直接等同于量价效应。",
        "fallback": False,
    },
    {
        "id": "ml_factor_combo",
        "name": "可解释机器学习因子合成（Interpretable ML Factor Combo）",
        "match": r"machine learning|deep learning|neural|transformer|gradient[-\s]boost\w*|random forest|xgboost|tree-based|supervised|ridge|lasso|factor|alpha|ensemble|cross[-\s]section|stock return|stock-return|portfolio|interpretab",
        "require": r"machine learning|deep learning|neural|transformer|gradient[-\s]boost\w*|random forest|xgboost|tree-based|supervised|ridge|lasso|representation learning",
        "exclude": r"bitcoin|cryptocurrenc|molecul|protein|drug|epidemic|reddit|NO2|quantum|weather",
        "weight": 4,
        "logic": "论文提出可解释因子模型（预测与解释共享同一计算路径，用语言锚点与最优传输把概念组合为因子并给出个股暴露），说明因子合成的关键是金融含义稳定与可归因。落地到 AlphaLab：不堆深度网络，先用现有量价字段构造低维特征，以带时间序列交叉验证（purged walk-forward）的 Ridge/浅层树模型合成因子，并用特征分组检查归因稳定性。",
        "hypothesis": "以换手、动量、波动、市值、流动性等8–12个量价特征训练Ridge/浅层GBDT合成的因子，在严格purged滚动样本外RankIC显著高于等权线性合成，且行业/市值中性后多空有效，OOS RankIC > 0.02 且换手可覆盖成本。",
        "formula": "特征 X = [ret_5, ret_20, ret_60, turnover_20/60, amihud_20, ivol_20, log(circ_mv), log(total_mv), vol_ratio_5, range_20, industry_onehot]; 标签 y = 未来20日行业中性收益; 以每250日滚动重训Ridge/浅层GBDT，训练集末尾留20日purge; f_hat = 预测值截面zscore; score = 0.5*zscore(f_hat|industry) + 0.5*zscore(-ivol_20|industry); 多前10%空后10%，每20日调仓",
        "fields": ["close_adj", "volume", "turnover_rate", "total_mv", "circ_mv", "industry"],
        "params": {"label_horizon": 20, "train_window_days": 750, "retrain_every_days": 250, "model": "ridge", "purge_days": 20, "industry_neutral": True},
        "risk": "过拟合与数据泄漏是最大风险（特征/标签必须按交易时点对齐，训练集与测试集间留20日purge）；A股风格切换导致模型快速失效；需把每次实验的OOS IC、换手、回撤写回 experiments.jsonl，失败标记rejected；论文使用文本锚点，迁移到纯量价特征会损失部分信息。",
        "fallback": True,
    },
    {
        "id": "peer_similarity",
        "name": "相似公司/类比定价因子（Peer-Similarity Analogy）",
        "match": r"similar (?:bonds?|firms?|stocks?|peers?|companies)|nearest neighbor|k[-\s]?nearest|analog|peer group|comparables?|twin",
        "require": r"similar (?:bonds?|firms?|stocks?|peers?|companies)|nearest neighbor|analog|peer group|comparables?",
        "exclude": r"molecul|protein|drug|epidemic|reddit|NO2|quantum|language[-\s]model representations?",
        "weight": 8,
        "logic": "论文发现按模型识别的“相似债券”构建组合优于按模型估值选债，且相似标的数量越多换手率越低——相似资产之间的信息传导与相对定价比绝对预测更稳健。迁移到 A 股：用可观测的规模、换手、波动、动量与行业特征在截面上找 k 个最相似公司，以“相似公司组合的近期收益/估值差”作为个股信号，捕捉同侪信息扩散与均值回复，同时用相似度加权降低换手。",
        "hypothesis": "以规模/换手/波动/动量/行业构造特征向量并找 k=20 个同侪，同侪过去20日收益（剔除行业均值）能正向预测个股未来20日收益；同侪相似度加权组合的RankIC高于纯行业动量且换手更低。",
        "formula": "feat_i = [zscore(log(circ_mv)), zscore(turnover_rate_20), zscore(ivol_20), zscore(ret_20), zscore(ret_60), industry_onehot]; 对每只股票在行业内按余弦相似度取 top-k=20 同侪（剔除自身，只用t日及以前特征）; peer_ret_i = sum_j w_ij * ret20_j / sum_j w_ij，w_ij = max(cos_sim_ij, 0)^2; peer_resid_i = peer_ret_i - industry_ret20; score = zscore(peer_resid_i); 多前20%、空后20%，20日调仓，用 w_ij 平滑换仓",
        "fields": ["close_adj", "volume", "turnover_rate", "circ_mv", "total_mv", "industry"],
        "params": {"k_peers": 20, "feature_window": 20, "rebalance_days": 20, "similarity": "cosine", "weight_power": 2, "min_industry_size": 15},
        "risk": "同侪选择若使用未来信息（如用全样本标准化/行业分类变更加未来财务数据）会严重高估；同侪收益本质是行业/风格动量的非线性版本，需对行业与市值中性化；小行业同侪不足时回退到全市场；A股壳股/题材联动会使相似度失真。",
        "fallback": False,
    },
]

FIELD_WHITELIST = ["close_adj", "volume", "total_mv", "circ_mv", "turnover_rate", "industry"]


def _paper_matches_template(tpl: dict, title: str, full_text: str) -> int:
    """Count keyword hits after template require/exclude gates (0 = rejected)."""
    if tpl.get("require") and not re.search(tpl["require"], full_text, flags=re.IGNORECASE):
        return 0
    if tpl.get("exclude") and re.search(tpl["exclude"], full_text, flags=re.IGNORECASE):
        return 0
    return len(re.findall(tpl["match"], full_text, flags=re.IGNORECASE))


def choose_factor_ideas(scored_rows: list[dict], paper_by_id: dict[str, dict], n_ideas: int = 5,
                        min_ideas: int = 3, max_ideas: int = 5) -> list[dict]:
    """Pick factor templates best supported by real fetched papers.

    Each template is matched against real titles/abstracts (require/exclude
    gates + keyword hit count); the best-scoring paper becomes the source.
    Ensures 3-5 ideas by falling back to generic templates on top papers.
    """
    n_ideas = max(min_ideas, min(max_ideas, n_ideas))
    candidates = [r for r in scored_rows if r["pool"] in ("reproduce", "transfer")]
    candidates.sort(key=lambda r: (-r["score"], r["id"]))
    texts: dict[str, str] = {}
    titles: dict[str, str] = {}
    for r in candidates:
        pp = paper_by_id.get(r["id"], {})
        titles[r["id"]] = pp.get("title", "")
        texts[r["id"]] = f"{pp.get('title', '')} {pp.get('abstract', '')}"
    used_papers: set[str] = set()
    proposals: list[dict] = []

    def best_paper_for(tpl: dict, min_matches: int = 1):
        best = None
        for r in candidates:
            if r["id"] in used_papers:
                continue
            m = _paper_matches_template(tpl, titles[r["id"]], texts[r["id"]])
            if m < min_matches:
                continue
            title_bonus = 4 if re.search(tpl["match"], titles[r["id"]], flags=re.IGNORECASE) else 0
            val = r["score"] + tpl["weight"] * min(m, 6) + title_bonus
            if best is None or val > best[0]:
                best = (val, r, m)
        return best

    # Pass 1: strongest template-paper matches (each template/paper once)
    remaining = list(FACTOR_TEMPLATES)
    while len(proposals) < n_ideas:
        best_choice = None
        for tpl in remaining:
            hit = best_paper_for(tpl, min_matches=1)
            if hit and (best_choice is None or hit[0] > best_choice[0]):
                best_choice = (hit[0], tpl, hit[1], hit[2])
        if not best_choice:
            break
        _, tpl, r, m = best_choice
        used_papers.add(r["id"])
        remaining.remove(tpl)
        proposals.append({"template": tpl, "paper": r, "matches": m})

    # Pass 2: if fewer than n_ideas, attach fallback templates to top unused papers
    if len(proposals) < n_ideas:
        for tpl in FACTOR_TEMPLATES:
            if len(proposals) >= n_ideas:
                break
            if not tpl.get("fallback") or any(p["template"]["id"] == tpl["id"] for p in proposals):
                continue
            for r in candidates:
                if r["id"] in used_papers:
                    continue
                used_papers.add(r["id"])
                proposals.append({"template": tpl, "paper": r, "matches": 0})
                break

    # Pass 3: absolute fallback with relaxed matching on any top paper
    if len(proposals) < min_ideas:
        for tpl in FACTOR_TEMPLATES:
            if len(proposals) >= min_ideas:
                break
            if any(p["template"]["id"] == tpl["id"] for p in proposals):
                continue
            for r in candidates:
                if r["id"] not in used_papers:
                    used_papers.add(r["id"])
                    proposals.append({"template": tpl, "paper": r, "matches": 0})
                    break

    proposals.sort(key=lambda p: (-p["paper"]["score"], p["paper"]["id"]))
    return proposals


def make_lineage_record(proposal: dict, date_str: str, created_at: str) -> dict:
    tpl = proposal["template"]
    paper = proposal["paper"]
    exp_id = f"exp_{date_str.replace('-', '')}_{tpl['id']}_{paper['id']}"
    return {
        "exp_id": exp_id,
        "paper_id": paper["id"],
        "pool": paper["pool"],
        "hypothesis": tpl["hypothesis"],
        "formula_sketch": tpl["formula"],
        "data_fields": [f for f in tpl["fields"] if f in FIELD_WHITELIST],
        "params": dict(tpl["params"]),
        "status": "proposed",
        "ic_mean": None,
        "rank_ic": None,
        "icir": None,
        "turnover": None,
        "oos_used": False,
        "failure_reason": None,
        "created_at": created_at,
    }


def append_lineage(path: Path, records: list[dict]) -> tuple[int, int]:
    """Append new exp_id records to experiments.jsonl; skip existing exp_id."""
    path.parent.mkdir(parents=True, exist_ok=True)
    existing_ids: set[str] = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                existing_ids.add(json.loads(line).get("exp_id", ""))
            except Exception:
                continue
    added = 0
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        for rec in records:
            if rec["exp_id"] in existing_ids:
                continue
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            existing_ids.add(rec["exp_id"])
            added += 1
    return added, len(records) - added


# ---------------------------------------------------------------------------
# Digest
# ---------------------------------------------------------------------------

def _md_escape(s: str) -> str:
    return (s or "").replace("|", "\\|").replace("\n", " ").strip()


def _truncate(s: str, n: int) -> str:
    s = clean_text(s)
    return s if len(s) <= n else s[: n - 1].rstrip() + "…"


def build_digest(home: Path | str | None, date_str: str | None = None, top_read: int = 13,
                 n_ideas: int = 5, top_cards: int = 24, verbose: bool = True) -> dict:
    paths = get_paths(home)
    date_str = date_str or dt.date.today().isoformat()
    res = run_scoring(home, top_n=top_cards, date_str=date_str, verbose=verbose)
    scored = res["scored"]
    ranked = res["ranked"]
    paper_by_id = res["paper_by_id"]
    df_papers = read_papers(paths["papers"])
    total = df_papers.height
    if total == 0:
        raise RuntimeError("papers.parquet is empty; run `sync` first")

    # stats
    valid_dates = df_papers.filter(_pl().col("submitted").is_not_null())["submitted"]
    min_date = valid_dates.min().strftime("%Y-%m-%d") if valid_dates.len() else "-"
    max_date = valid_dates.max().strftime("%Y-%m-%d") if valid_dates.len() else "-"
    track_counts: dict[str, int] = {}
    for r in ranked:
        track_counts[r["track"]] = track_counts.get(r["track"], 0) + 1
    pool_counts = res["pool_counts"]
    cat_counts: dict[str, int] = {}
    for r in ranked:
        cat_counts[r["primary_cat"]] = cat_counts.get(r["primary_cat"], 0) + 1
    top_cats = sorted(cat_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:8]

    n_rep = max(1, (top_read + 1) // 2 + 1)  # e.g. 13 -> 7 reproduce, 6 transfer
    rep = [r for r in ranked if r["pool"] == "reproduce"][:n_rep]
    tra = [r for r in ranked if r["pool"] == "transfer"][: max(0, top_read - len(rep))]
    if len(rep) + len(tra) < top_read:
        # top up from whichever pool still has items
        chosen_ids = {r["id"] for r in rep + tra}
        for pool in ("reproduce", "transfer", "evolve"):
            for r in ranked:
                if len(rep) + len(tra) >= top_read:
                    break
                if r["pool"] == pool and r["id"] not in chosen_ids:
                    rep.append(r) if pool == "reproduce" else tra.append(r)
                    chosen_ids.add(r["id"])
    evolve_top = [r for r in ranked if r["pool"] == "evolve"][:5]

    ideas = choose_factor_ideas(ranked, paper_by_id, n_ideas=n_ideas)
    created_at = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    lineage_records = [make_lineage_record(p, date_str, created_at) for p in ideas]
    added, skipped = append_lineage(paths["experiments"], lineage_records)

    exp_by_paper = {rec["paper_id"]: rec for rec in lineage_records}
    size_papers = paths["papers"].stat().st_size if paths["papers"].exists() else 0
    lines: list[str] = []
    A = lines.append
    A(f"# AlphaLab Scholar 科研日报 · {date_str}")
    A("")
    A(f"> 数据源：arXiv API 真实同步（`<SCHOLAR_HOME>/parquet\\papers.parquet`，{human_size(size_papers)}）｜ 论文 {total} 篇 ｜ 提交日期 {min_date} ~ {max_date} ｜ 生成时间 {created_at}")
    A("> 方法：`score` 规则层粗筛（关键词+结构信号，0–100 分）→ 三池分流（reproduce 复现 / transfer 迁移 / evolve 进化）→ 卡片与灵感均为规则可复现产物；尚未经过 LLM 精筛或样本外回测。")
    A("")
    A("## 1. 今日统计")
    A("")
    A(f"- 论文总数：**{total}**；三池分布：" + "，".join(f"`{p}` {pool_counts.get(p, 0)} 篇" for p in POOLS))
    A(f"- Parquet 体积：{human_size(size_papers)}；候选卡 Top {len(res['cards'])} 已写入 `cards/{date_str}_candidates.jsonl`")
    A("")
    A("| 赛道 | 论文数 | 占比 |")
    A("|---|---:|---:|")
    for tr in ("quant", "ml_stat", "cross_domain"):
        n = track_counts.get(tr, 0)
        A(f"| {tr} | {n} | {100.0 * n / max(1, total):.1f}% |")
    A("")
    A("**主分类 Top 8**：" + "、".join(f"`{c}`×{n}" for c, n in top_cats))
    A("")
    A("## 2. 值得读的论文摘要（Top " + str(len(rep) + len(tra)) + "）")
    A("")

    def render_paper(idx: int, r: dict) -> None:
        pp = paper_by_id.get(r["id"], {})
        authors = [a.strip() for a in (pp.get("authors") or "").split(";") if a.strip()]
        author_s = ", ".join(authors[:3]) + (" et al." if len(authors) > 3 else "")
        A(f"### {idx}. {_md_escape(r['title'])}")
        A("")
        A(f"- **arXiv**: [{r['id']}]({arxiv_url(r['id'])}) ｜ **赛道**: `{r['track']}` ｜ **主分类**: `{r['primary_cat']}` ｜ **池子**: `{r['pool']}` ｜ **粗筛分**: {r['score']} ｜ **提交**: {r['submitted'].strftime('%Y-%m-%d') if r['submitted'] else '-'}")
        A(f"- **作者**: {_md_escape(author_s) or '-'}")
        A(f"- **命中原因**: {'；'.join(_md_escape(h) for h in r['hits'][:5])}")
        A(f"- **摘要**: {_md_escape(_truncate(pp.get('abstract') or '', 900))}")
        A("")

    idx = 1
    A(f"### 2.1 reproduce 复现池（{len(rep)} 篇）")
    A("")
    if not rep:
        A("_本日无 reproduce 池论文。_")
        A("")
    for r in rep:
        render_paper(idx, r)
        idx += 1
    A(f"### 2.2 transfer 迁移池（{len(tra)} 篇）")
    A("")
    if not tra:
        A("_本日无 transfer 池论文。_")
        A("")
    for r in tra:
        render_paper(idx, r)
        idx += 1
    if evolve_top:
        A(f"### 2.3 evolve 进化池速览（Top {len(evolve_top)}，仅列标题，完整卡片见 candidates.jsonl）")
        A("")
        for r in evolve_top:
            A(f"- `{r['id']}`（{r['score']} 分，{r['primary_cat']}）{_md_escape(_truncate(r['title'], 110))}")
        A("")

    A(f"## 3. 可在 A 股验证的因子灵感（{len(ideas)} 个）")
    A("")
    A("> 每个灵感均绑定一篇本轮真实拉取的论文（paper_id 可点击回溯），并对应一条 `lineage/experiments.jsonl` 中 `status=\"proposed\"`、`oos_used=false` 的实验记录；在样本外验证前禁止计入实盘。")
    A("")
    for i, prop in enumerate(ideas, start=1):
        tpl = prop["template"]
        paper = prop["paper"]
        pp = paper_by_id.get(paper["id"], {})
        rec = exp_by_paper[paper["id"]]
        fields_str = "、".join(f"`{f}`" for f in rec["data_fields"])
        A(f"### 灵感 {i}：{tpl['name']}")
        A("")
        A(f"- **来源论文**：[{paper['id']}]({arxiv_url(paper['id'])}) — {_md_escape(paper['title'])}（`{paper['pool']}` 池，{paper['score']} 分，{paper['primary_cat']}）")
        A(f"- **经济/数学逻辑**：{tpl['logic']}")
        A(f"- **可检验假设**：{tpl['hypothesis']}")
        A(f"- **公式骨架**：`{tpl['formula']}`")
        A(f"- **AlphaLab 字段**：{fields_str}（仅使用现有日线/市值/行业字段，不新增数据源）")
        A(f"- **默认参数**：`{json.dumps(tpl['params'], ensure_ascii=False)}`")
        A(f"- **最易失效点 / 风控**：{tpl['risk']}")
        A(f"- **血统记录**：`{rec['exp_id']}`（status=proposed, oos_used=false，已写入 `lineage/experiments.jsonl`）")
        A("")
    A("## 4. 下一步")
    A("")
    A("- 对 `reproduce` 池 Top 卡片补做样本外分层回测，把 `experiments.jsonl` 的 `ic_mean/rank_ic/icir/turnover/status` 回填；`oos_used=true` 后不得再作为样本外证据。")
    A("- 用 LLM 对 Top 卡片做精筛（扩展入口见 `README.md`），并将人工/LLM 复核结论回写卡片；规则分只负责召回，不负责最终判断。")
    A("")

    digest_path = paths["digests"] / f"daily_{date_str}.md"
    atomic_write_text(digest_path, "\n".join(lines))
    summary = {
        "date": date_str, "digest_path": str(digest_path), "papers": total,
        "track_counts": track_counts, "pool_counts": pool_counts,
        "top_ids": [r["id"] for r in rep + tra], "ideas": [p["template"]["name"] for p in ideas],
        "lineage_added": added, "lineage_skipped": skipped,
        "experiments_path": str(paths["experiments"]), "cards_path": str(res["cards_path"]),
    }
    if verbose:
        print(f"[digest] papers={total} pools={pool_counts} top_read={len(rep) + len(tra)} ideas={len(ideas)}")
        print(f"[digest] cards={res['cards_path']}")
        print(f"[digest] lineage: +{added} new, {skipped} skipped -> {paths['experiments']}")
        print(f"[digest] digest -> {digest_path}")
    return summary


def cmd_digest(args) -> int:
    try:
        summary = build_digest(args.home, date_str=args.date, top_read=args.top_read, n_ideas=args.ideas, top_cards=args.top)
    except (FileNotFoundError, RuntimeError) as e:
        print(f"[digest] {e}")
        return 2
    print(f"[digest] date={summary['date']} papers={summary['papers']} top_read={len(summary['top_ids'])} ideas={len(summary['ideas'])}")
    print(f"[digest] open: {summary['digest_path']}")
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="scholar.py",
        description="AlphaLab Scholar — arXiv 文献驱动因子发现 MVP (sync / import-snapshot / stats / search / score / digest / env)",
    )
    parser.add_argument("--home", default=None, help="数据根目录（默认 $ALPHALAB_SCHOLAR_HOME 或 ~/AlphaLab/scholar）")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("env", help="环境/磁盘/依赖/Kaggle/代理端口自检")
    p.add_argument("--probe", action="store_true", help="额外做一次 arXiv 连通性探测")
    p.add_argument("--proxy", default="auto", help="auto | none | URL")
    p.set_defaults(func=cmd_env)

    p = sub.add_parser("sync", help="从 arXiv API 增量同步最近 N 天论文")
    p.add_argument("--days", type=int, default=14, help="回溯天数（默认 14）")
    p.add_argument("--max-quant", type=int, default=150, help="quant 赛道最多拉取篇数")
    p.add_argument("--max-ml", type=int, default=130, help="ml_stat 赛道最多拉取篇数")
    p.add_argument("--max-cross", type=int, default=130, help="cross_domain 赛道最多拉取篇数")
    p.add_argument("--proxy", default="auto", help="auto（先试 127.0.0.1:7890 再直连）| none | URL")
    p.set_defaults(func=cmd_sync)

    p = sub.add_parser("import-snapshot", help="流式导入 Kaggle arxiv-metadata-oai-snapshot")
    p.add_argument("--input", default=None, help="输入 .json/.jsonl/.gz/.zip；默认在 raw/ 下查找 arxiv-metadata-oai-snapshot.*")
    p.add_argument("--out", default=None, help="输出 Parquet（默认 parquet/snapshot.parquet）")
    p.add_argument("--batch-size", type=int, default=20000, help="每批写入行数（默认 20000）")
    p.add_argument("--limit", type=int, default=None, help="最多读取行数（冒烟测试用）")
    p.add_argument("--keep-other", action="store_true", help="保留三大赛道之外的论文（track=other）")
    p.add_argument("--merge-into-papers", action="store_true", help="导入后合并进 papers.parquet（按 id 去重）")
    p.set_defaults(func=cmd_import_snapshot)

    p = sub.add_parser("stats", help="按赛道/主分类/日期统计")
    p.add_argument("--file", default=None, help="Parquet 路径（默认 parquet/papers.parquet）")
    p.add_argument("--dates", type=int, default=30, help="显示最近多少个日期的统计")
    p.add_argument("--top-cats", type=int, default=15)
    p.add_argument("--save", action="store_true", help="同时保存 index/stats_latest.json")
    p.set_defaults(func=cmd_stats)

    p = sub.add_parser("search", help="关键词 + 赛道/分类 + 日期检索 Parquet")
    p.add_argument("query", nargs="?", default="", help="关键词（空格=AND，引号=短语）")
    p.add_argument("--track", choices=["quant", "ml_stat", "cross_domain"], default=None)
    p.add_argument("--cat", default=None, help="分类，如 q-fin.ST 或 q-fin.*")
    p.add_argument("--start", default=None, help="起始日期 YYYY-MM-DD")
    p.add_argument("--end", default=None, help="结束日期 YYYY-MM-DD")
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--json", action="store_true", help="输出 JSON")
    p.add_argument("--snippet", action="store_true", help="额外打印前几条摘要片段")
    p.add_argument("--file", default=None, help="指定单个 Parquet（默认 papers.parquet）")
    p.add_argument("--include-snapshot", action="store_true", help="同时搜索 parquet/snapshot.parquet")
    p.add_argument("--width", type=int, default=90, help="表格中标题最大宽度")
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("score", help="规则层粗筛打分 + 三池划分 + Top 候选卡")
    p.add_argument("--top", type=int, default=24, help="候选卡数量（20–30）")
    p.add_argument("--show", type=int, default=12, help="终端显示前 N 条")
    p.add_argument("--date", default=None, help="卡片日期（默认今天）")
    p.add_argument("--file", default=None, help="源 Parquet（默认 papers.parquet）")
    p.set_defaults(func=cmd_score)

    p = sub.add_parser("digest", help="生成科研日报 + 因子灵感 + 写入实验血统表")
    p.add_argument("--date", default=None, help="日报日期（默认今天）")
    p.add_argument("--top-read", type=int, default=13, help="日报精读论文数（10–15）")
    p.add_argument("--ideas", type=int, default=5, help="因子灵感个数（3–5）")
    p.add_argument("--top", type=int, default=24, help="候选卡数量（20–30）")
    p.set_defaults(func=cmd_digest)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())

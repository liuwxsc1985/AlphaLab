#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fetch Open Source Asset Pricing (OSAP) metadata + monthly predictor portfolio returns.

Outputs (under <home>, default $ALPHALAB_SCHOLAR_HOME or ~/AlphaLab/scholar):
  - parquet/osap_catalog.parquet   one row per signal in SignalDoc.csv (331 signals)
  - parquet/osap_returns.parquet   long monthly portfolio returns from HF release
                                   (signalname, port, date, ret, signallag, Nlong, Nshort)
  - raw/osap/SignalDoc.csv         official signal dictionary
  - raw/osap/SignalDoc-Browser.html official browser page (embeds CodeLink per signal)
  - raw/osap/github_tree.json      GitHub repo tree (metadata only; no clone)
  - raw/osap/signals_scripts.csv   index of Signals/**/*.{do,R,py}
  - raw/osap/osap_returns_status.json / osap_validation.json

The script probes direct vs local proxy (default http://127.0.0.1:7890) first and
uses the faster reachable route. It never bypasses login/CAPTCHA. If the official
returns file cannot be fetched (or is >300 MB), catalog still succeeds and
`--returns-file` imports a manually downloaded PredictorPortsFull.{csv,parquet,zip}.

Usage:
  python fetch_osap.py
  python fetch_osap.py --refresh
  python fetch_osap.py --returns-file <path-to-PredictorPortsFull.csv>
  python fetch_osap.py --validate-only
  python fetch_osap.py --help
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import polars as pl
import duckdb

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except Exception:
        pass

DEFAULT_HOME = Path(os.environ.get("ALPHALAB_SCHOLAR_HOME", str(Path.home() / "AlphaLab" / "scholar")))
DEFAULT_PROXY = "http://127.0.0.1:7890"
USER_AGENT = "AlphaLab-Scholar/0.1 (OSAP catalog + monthly returns; local research)"
GITHUB_REPO = "OpenSourceAP/CrossSection"
GITHUB_BRANCH = "master"
GITHUB_API = f"https://api.github.com/repos/{GITHUB_REPO}"
GITHUB_RAW = f"https://raw.githubusercontent.com/{GITHUB_REPO}/{GITHUB_BRANCH}/"
GITHUB_BLOB = f"https://github.com/{GITHUB_REPO}/blob/{GITHUB_BRANCH}/"
HF_RESOLVE = "https://huggingface.co/datasets/OpenSourceAP/CrossSection/resolve/main/"
RETURNS_REMOTE_URL = (
    HF_RESOLVE + "Portfolios/Full%20Sets%20OP/PredictorPortsFull.parquet"
)
MAX_RETURNS_BYTES = 300 * 1024 * 1024  # task cap: do not pull >300 MB
MAX_HARD_BYTES = 500 * 1024 * 1024     # hard cap for any single data file
SCRIPT_EXTS = {".do": "stata", ".r": "R", ".py": "python"}


# ---------------------------------------------------------------------------
# HTTP / proxy probing
# ---------------------------------------------------------------------------

def build_opener(proxy_url: str | None) -> urllib.request.OpenerDirector:
    # Explicit ProxyHandler({}) disables HTTP(S)_PROXY env vars in direct mode.
    handlers = [urllib.request.ProxyHandler(
        {"http": proxy_url, "https": proxy_url} if proxy_url else {}
    )]
    return urllib.request.build_opener(*handlers)


def probe_network(proxy_url: str, timeout: float = 15.0) -> dict[str, Any]:
    """Probe direct vs proxy on a tiny ranged GET of SignalDoc.csv; pick fastest OK."""
    print("[probe] testing direct vs proxy ...", flush=True)
    url = GITHUB_RAW + "SignalDoc.csv"
    results: dict[str, dict[str, Any]] = {}
    for name, px in (("direct", None), ("proxy", proxy_url)):
        opener = build_opener(px)
        t0 = time.perf_counter()
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": USER_AGENT, "Range": "bytes=0-4095"}
            )
            with opener.open(req, timeout=timeout) as resp:
                body = resp.read(4096)
                status = resp.status
            results[name] = {
                "ok": bool(body),
                "status": status,
                "bytes": len(body),
                "elapsed_s": round(time.perf_counter() - t0, 3),
            }
            print(
                f"[probe] {name:6s} OK   {results[name]['elapsed_s']:.3f}s "
                f"status={status} bytes={len(body)}",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001
            results[name] = {
                "ok": False,
                "elapsed_s": round(time.perf_counter() - t0, 3),
                "error": f"{type(exc).__name__}: {str(exc)[:180]}",
            }
            print(
                f"[probe] {name:6s} FAIL {results[name]['elapsed_s']:.3f}s "
                f"{results[name]['error']}",
                flush=True,
            )
        time.sleep(0.2)
    ok_modes = [m for m in ("direct", "proxy") if results[m].get("ok")]
    if not ok_modes:
        raise RuntimeError(f"both direct and proxy failed: {results}")
    chosen = min(ok_modes, key=lambda m: results[m]["elapsed_s"])
    print(f"[probe] chosen={chosen} ({results[chosen]['elapsed_s']:.3f}s)", flush=True)
    return {"results": results, "chosen": chosen, "proxy_url": proxy_url}


def http_get(
    opener: urllib.request.OpenerDirector,
    url: str,
    timeout: float = 90.0,
    headers: dict[str, str] | None = None,
) -> bytes:
    hdrs = {"User-Agent": USER_AGENT}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, headers=hdrs)
    with opener.open(req, timeout=timeout) as resp:
        return resp.read()


def download_to_file(
    opener: urllib.request.OpenerDirector,
    url: str,
    dest: Path,
    max_bytes: int,
    timeout: float = 120.0,
) -> dict[str, Any]:
    hdrs = {"User-Agent": USER_AGENT, "Accept": "application/octet-stream"}
    req = urllib.request.Request(url, headers=hdrs)
    t0 = time.perf_counter()
    with opener.open(req, timeout=timeout) as resp:
        cl_header = resp.headers.get("Content-Length")
        content_length = int(cl_header) if cl_header and cl_header.isdigit() else None
        if content_length is not None and content_length > max_bytes:
            return {
                "ok": False,
                "blocked": True,
                "reason": f"Content-Length {content_length} exceeds cap {max_bytes}",
                "status": getattr(resp, "status", None),
                "url": resp.geturl(),
                "content_length": content_length,
            }
        dest.parent.mkdir(parents=True, exist_ok=True)
        total = 0
        with dest.open("wb") as fh:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    fh.close()
                    try:
                        dest.unlink()
                    except OSError:
                        pass
                    return {
                        "ok": False,
                        "blocked": True,
                        "reason": f"stream exceeded cap {max_bytes}",
                        "status": getattr(resp, "status", None),
                        "url": resp.geturl(),
                        "content_length": content_length,
                    }
                fh.write(chunk)
        return {
            "ok": True,
            "bytes": total,
            "content_length": content_length,
            "status": getattr(resp, "status", None),
            "final_url": resp.geturl(),
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }


# ---------------------------------------------------------------------------
# Metadata helpers
# ---------------------------------------------------------------------------

def _to_float(v: Any) -> float | None:
    if v is None:
        return None
    s = str(v).strip()
    if not s or s.lower() in {"na", "nan", "none", "null", "."}:
        return None
    s = s.replace(",", "")
    try:
        return float(s)
    except ValueError:
        return None


def _to_int(v: Any) -> int | None:
    f = _to_float(v)
    if f is None:
        return None
    return int(round(f))


def _clean_str(v: Any) -> str | None:
    if v is None:
        return None
    s = str(v).strip()
    return s if s else None


def first_author(authors: str | None) -> tuple[str | None, str | None]:
    """Extract first author surname and lowercase match token from OSAP Authors."""
    if not authors:
        return None, None
    s = authors.strip()
    first = re.split(r"\s+and\s+|,|&|;|\bet\s+al\.?", s, maxsplit=1, flags=re.I)[0].strip()
    if not first:
        return None, None
    # Use the first whitespace/hyphen token to tolerate 'Novy-Marx' -> 'novy'
    token = re.split(r"[\s\-]+", first)[0].strip().lower()
    return first, token or None


def extract_browser_signals(html_text: str) -> dict[str, dict[str, Any]]:
    m = re.search(r"const\s+signalsData\s*=\s*(\[.*?\]);", html_text, re.S)
    if not m:
        return {}
    try:
        data = json.loads(m.group(1))
    except json.JSONDecodeError:
        return {}
    out: dict[str, dict[str, Any]] = {}
    for row in data:
        name = row.get("signalname")
        if name and name not in out:
            out[name] = row
    return out


def build_script_index(tree: list[dict[str, Any]]) -> pl.DataFrame:
    rows: list[dict[str, Any]] = []
    for e in tree:
        if e.get("type") != "blob":
            continue
        path = e.get("path", "")
        if not path.startswith("Signals/"):
            continue
        suffix = Path(path).suffix.lower()
        if suffix not in SCRIPT_EXTS:
            continue
        rel = path[len("Signals/"):]
        parent = str(Path(rel).parent).replace("\\", "/")
        rows.append({
            "path": path,
            "filename": Path(path).name,
            "stem": Path(path).stem,
            "language": SCRIPT_EXTS[suffix],
            "subdir": parent if parent != "." else "",
            "size_bytes": e.get("size"),
            "git_sha": e.get("sha"),
            "raw_url": GITHUB_RAW + urllib.parse.quote(path, safe="/"),
            "github_url": GITHUB_BLOB + urllib.parse.quote(path, safe="/"),
        })
    df = pl.DataFrame(rows) if rows else pl.DataFrame(
        schema={
            "path": pl.String, "filename": pl.String, "stem": pl.String,
            "language": pl.String, "subdir": pl.String, "size_bytes": pl.Int64,
            "git_sha": pl.String, "raw_url": pl.String, "github_url": pl.String,
        }
    )
    return df.sort(["subdir", "path"])


# ---------------------------------------------------------------------------
# Returns file handling
# ---------------------------------------------------------------------------

def _read_table_bytes(data: bytes, suffix: str) -> pl.DataFrame:
    if suffix == ".parquet":
        return pl.read_parquet(io.BytesIO(data))
    # infer_schema=False keeps port codes like "01" as text (no leading-zero loss).
    return pl.read_csv(
        io.BytesIO(data), infer_schema=False, encoding="utf8-lossy"
    )


def read_returns_source(path: Path) -> pl.DataFrame:
    """Load PredictorPortsFull from parquet/csv/zip without external deps."""
    suffix = path.suffix.lower()
    if suffix in {".parquet", ".csv"}:
        if suffix == ".parquet":
            return pl.read_parquet(path)
        return pl.read_csv(path, infer_schema=False, encoding="utf8-lossy")
    if suffix == ".zip":
        with zipfile.ZipFile(path) as zf:
            names = [
                n for n in zf.namelist()
                if not n.endswith("/") and Path(n).suffix.lower() in {".csv", ".parquet"}
            ]
            # prefer full predictor portfolio files
            names.sort(key=lambda n: (0 if "predictorportsfull" in n.lower() else 1, len(n)))
            if not names:
                raise ValueError(f"no csv/parquet member in zip: {path}")
            member = names[0]
            print(f"[returns] reading zip member: {member}", flush=True)
            return _read_table_bytes(zf.read(member), Path(member).suffix.lower())
    raise ValueError(f"unsupported returns file type: {path.suffix} (use .csv/.parquet/.zip)")


def normalize_returns(df: pl.DataFrame) -> pl.DataFrame:
    """Coerce source table to the OSAP long schema while retaining optional columns."""
    aliases = {
        "signalname": ["signalname", "signal_name", "signal", "acronym", "predictor"],
        "port": ["port", "portf", "portfolio", "quantile", "decile"],
        "date": ["date", "month", "ym", "yyyymm", "retdate"],
        "ret": ["ret", "return", "returns", "ret_mean", "value"],
        "signallag": ["signallag", "signal_lag"],
        "nlong": ["nlong", "n_long", "nlongport"],
        "nshort": ["nshort", "n_short", "nshortport"],
    }
    lower_map = {c.lower().strip(): c for c in df.columns}
    rename: dict[str, str] = {}
    for target, names in aliases.items():
        for n in names:
            src = lower_map.get(n)
            if src is not None:
                rename[src] = target
                break
    if "signalname" not in rename.values() or "ret" not in rename.values() \
            or "date" not in rename.values() or "port" not in rename.values():
        raise ValueError(
            "returns source missing required columns (signalname/port/date/ret); "
            f"found={df.columns}"
        )
    df = df.rename(rename)
    # keep first occurrence if duplicate aliases mapped onto same name
    df = df.select([c for i, c in enumerate(df.columns) if c not in df.columns[:i]])

    df = df.with_columns([
        pl.col("signalname").cast(pl.String).str.strip_chars().alias("signalname"),
        pl.col("port").cast(pl.String).str.strip_chars().alias("port"),
    ])

    date_col = pl.col("date")
    if df.schema["date"] == pl.Date:
        date_expr = date_col
    elif df.schema["date"] in (pl.Datetime, pl.Datetime("us"), pl.Datetime("ms"), pl.Datetime("ns")):
        date_expr = date_col.dt.date()
    elif df.schema["date"].is_numeric():
        # accept YYYYMMDD or YYYYMM integers
        iv = date_col.cast(pl.Int64)
        s = iv.cast(pl.String)
        date_expr = (
            pl.when(iv < 100000000)
            .then(s + "01")
            .otherwise(s)
            .str.strptime(pl.Date, "%Y%m%d", strict=False)
        )
    else:
        ds = date_col.cast(pl.String).str.strip_chars()
        date_expr = pl.coalesce([
            ds.str.slice(0, 10).str.strptime(pl.Date, "%Y-%m-%d", strict=False),
            ds.str.slice(0, 10).str.strptime(pl.Date, "%Y/%m/%d", strict=False),
            ds.str.strptime(pl.Date, "%Y%m%d", strict=False),
            ds.str.strptime(pl.Date, "%Y-%m", strict=False),
        ])

    df = df.with_columns([
        date_expr.alias("date"),
        pl.col("ret").cast(pl.Float64, strict=False).alias("ret"),
    ])
    if "signallag" in df.columns:
        df = df.with_columns(pl.col("signallag").cast(pl.Float64, strict=False))
    else:
        df = df.with_columns(pl.lit(None, dtype=pl.Float64).alias("signallag"))
    if "nlong" in df.columns:
        df = df.with_columns(pl.col("nlong").cast(pl.Int64, strict=False))
    else:
        df = df.with_columns(pl.lit(None, dtype=pl.Int64).alias("nlong"))
    if "nshort" in df.columns:
        df = df.with_columns(pl.col("nshort").cast(pl.Int64, strict=False))
    else:
        df = df.with_columns(pl.lit(None, dtype=pl.Int64).alias("nshort"))

    df = df.select([
        "signalname", "port", "date", "ret", "signallag", "nlong", "nshort"
    ])
    df = df.filter(
        pl.col("signalname").is_not_null()
        & pl.col("port").is_not_null()
        & pl.col("date").is_not_null()
    )
    # deterministic: unique on (signalname, port, date)
    before = df.height
    df = df.unique(subset=["signalname", "port", "date"], keep="first", maintain_order=True)
    dropped = before - df.height
    if dropped:
        print(f"[returns] dropped {dropped} duplicate key rows", flush=True)
    return df.sort(["signalname", "port", "date"])


def write_returns_parquet(df: pl.DataFrame, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".parquet.tmp")
    df.write_parquet(tmp, compression="zstd")
    os.replace(tmp, target)


def import_returns_file(src: Path, target: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    raw = read_returns_source(src)
    print(f"[returns] loaded {raw.height} rows x {raw.width} cols from {src.name}", flush=True)
    norm = normalize_returns(raw)
    write_returns_parquet(norm, target)
    return {
        "ok": True,
        "source": str(src),
        "mode": "offline_file",
        "rows": norm.height,
        "signals": norm["signalname"].n_unique(),
        "date_min": str(norm["date"].min()),
        "date_max": str(norm["date"].max()),
        "ports": sorted(norm["port"].unique().to_list()),
        "bytes": target.stat().st_size,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Build catalog
# ---------------------------------------------------------------------------

def build_catalog(
    signdoc_path: Path,
    browser_html_path: Path | None,
    script_index: pl.DataFrame,
    returns_path: Path | None,
) -> pl.DataFrame:
    with signdoc_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        raw_rows = list(reader)
    raw_cols = reader.fieldnames or []
    print(f"[catalog] parsed SignalDoc.csv: {len(raw_rows)} rows, {len(raw_cols)} cols", flush=True)

    browser: dict[str, dict[str, Any]] = {}
    if browser_html_path and browser_html_path.exists():
        browser = extract_browser_signals(
            browser_html_path.read_text(encoding="utf-8", errors="replace")
        )
        print(f"[catalog] parsed browser CodeLinks for {len(browser)} signals", flush=True)

    index_paths = set(script_index["path"].to_list()) if script_index.height else set()
    # fallback lookup by filename stem (case-insensitive) under Predictors
    py_stems: dict[str, str] = {}
    for p in sorted(index_paths):
        if p.startswith("Signals/pyCode/Predictors/") and p.endswith(".py"):
            py_stems.setdefault(Path(p).stem.lower(), p)

    returns_stats: dict[str, tuple[int, str | None, str | None]] = {}
    if returns_path and returns_path.exists():
        con = duckdb.connect()
        try:
            q = con.execute(f"""
                SELECT signalname, count(*)::BIGINT AS n,
                       min(date)::VARCHAR AS dmin, max(date)::VARCHAR AS dmax
                FROM read_parquet('{returns_path.as_posix()}')
                GROUP BY 1
            """).fetchall()
            returns_stats = {r[0]: (int(r[1]), r[2], r[3]) for r in q}
        finally:
            con.close()

    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for r in raw_rows:
        acronym = _clean_str(r.get("Acronym"))
        if not acronym or acronym in seen:
            continue
        seen.add(acronym)
        b = browser.get(acronym, {})
        code_url = _clean_str(b.get("CodeLink"))
        code_path: str | None = None
        if code_url:
            marker = f"/blob/{GITHUB_BRANCH}/"
            if marker in code_url:
                code_path = urllib.parse.unquote(code_url.split(marker, 1)[1])
        if not code_path:
            # fallback: exact stem match in indexed Predictors/*.py
            code_path = py_stems.get(acronym.lower())
            if code_path:
                code_url = GITHUB_BLOB + urllib.parse.quote(code_path, safe="/")
        code_file = Path(code_path).name if code_path else None
        repo_has_code = bool(code_path and code_path in index_paths)

        rec: dict[str, Any] = {
            "acronym": acronym,
            "long_name": _clean_str(r.get("LongDescription")),
            "authors": _clean_str(r.get("Authors")),
            "year": _to_int(r.get("Year")),
            "journal": _clean_str(r.get("Journal")),
            "cat_signal": _clean_str(r.get("Cat.Signal")),
            "cat_form": _clean_str(r.get("Cat.Form")),
            "cat_data": _clean_str(r.get("Cat.Data")),
            "cat_economic": _clean_str(r.get("Cat.Economic")),
            "acronym2": _clean_str(r.get("Acronym2")),
            "sign": _to_float(r.get("Sign")),
            "return": _to_float(r.get("Return")),
            "t_stat": _to_float(r.get("T-Stat")),
            "stock_weight": _clean_str(r.get("Stock Weight")),
            "ls_quantile": _to_float(r.get("LS Quantile")),
            "quantile_filter": _to_float(r.get("Quantile Filter")),
            "portfolio_period": _to_float(r.get("Portfolio Period")),
            "start_month": _to_float(r.get("Start Month")),
            "filter": _clean_str(r.get("Filter")),
            "sample_start_year": _to_int(r.get("SampleStartYear")),
            "sample_end_year": _to_int(r.get("SampleEndYear")),
            "predictability_op": _clean_str(r.get("Predictability in OP")),
            "signal_rep_quality": _clean_str(r.get("Signal Rep Quality")),
            "evidence_summary": _clean_str(r.get("Evidence Summary")),
            "key_table_op": _clean_str(r.get("Key Table in OP")),
            "test_in_op": _clean_str(r.get("Test in OP")),
            "notes": _clean_str(r.get("Notes")),
            "detailed_definition": _clean_str(r.get("Detailed Definition")),
            "gscholar_cites_202509": _to_int(r.get("GScholarCites202509")),
            "code_url": code_url,
            "code_path": code_path,
            "code_file": code_file,
            "has_code": bool(code_path),
            "code_in_script_index": repo_has_code,
            "has_returns": acronym in returns_stats,
            "returns_rows": returns_stats.get(acronym, (None, None, None))[0],
            "returns_start": returns_stats.get(acronym, (None, None, None))[1],
            "returns_end": returns_stats.get(acronym, (None, None, None))[2],
            "source": "OpenSourceAP/CrossSection SignalDoc.csv (master) + SignalDoc-Browser.html CodeLink",
        }
        fa, fa_norm = first_author(rec["authors"])
        rec["first_author"] = fa
        rec["first_author_norm"] = fa_norm
        rec["paper_ref"] = (
            f"{rec['authors']} ({rec['year']}, {rec['journal']})"
            if rec["authors"] and rec["year"] and rec["journal"] else None
        )
        rows.append(rec)

    schema_overrides = {
        "acronym": pl.String, "long_name": pl.String, "authors": pl.String,
        "year": pl.Int64, "journal": pl.String, "cat_signal": pl.String,
        "cat_form": pl.String, "cat_data": pl.String, "cat_economic": pl.String,
        "acronym2": pl.String, "sign": pl.Float64, "return": pl.Float64,
        "t_stat": pl.Float64, "stock_weight": pl.String, "ls_quantile": pl.Float64,
        "quantile_filter": pl.Float64, "portfolio_period": pl.Float64,
        "start_month": pl.Float64, "filter": pl.String,
        "sample_start_year": pl.Int64, "sample_end_year": pl.Int64,
        "predictability_op": pl.String, "signal_rep_quality": pl.String,
        "evidence_summary": pl.String, "key_table_op": pl.String,
        "test_in_op": pl.String, "notes": pl.String,
        "detailed_definition": pl.String, "gscholar_cites_202509": pl.Int64,
        "code_url": pl.String, "code_path": pl.String, "code_file": pl.String,
        "has_code": pl.Boolean, "code_in_script_index": pl.Boolean,
        "has_returns": pl.Boolean, "returns_rows": pl.Int64,
        "returns_start": pl.String, "returns_end": pl.String,
        "source": pl.String, "first_author": pl.String,
        "first_author_norm": pl.String, "paper_ref": pl.String,
    }
    df = pl.DataFrame(rows, schema_overrides=schema_overrides)
    return df.sort(["acronym"])


# ---------------------------------------------------------------------------
# Validation (DuckDB) + top_finance link test
# ---------------------------------------------------------------------------

def _safe_duckdb_path(p: Path) -> str:
    return p.as_posix().replace("'", "''")


def validate_outputs(home: Path) -> dict[str, Any]:
    parquet_dir = home / "parquet"
    catalog_path = parquet_dir / "osap_catalog.parquet"
    returns_path = parquet_dir / "osap_returns.parquet"
    top_finance_path = parquet_dir / "top_finance.parquet"
    result: dict[str, Any] = {"home": str(home)}
    t_all = time.perf_counter()

    if not catalog_path.exists():
        raise FileNotFoundError(catalog_path)
    con = duckdb.connect()
    try:
        t0 = time.perf_counter()
        cp = _safe_duckdb_path(catalog_path)
        total = con.execute(f"SELECT count(*) FROM read_parquet('{cp}')").fetchone()[0]
        signal_dist = con.execute(
            f"SELECT cat_signal, count(*) c FROM read_parquet('{cp}') GROUP BY 1 ORDER BY c DESC"
        ).fetchall()
        journals_top5 = con.execute(
            f"SELECT journal, count(*) c FROM read_parquet('{cp}') GROUP BY 1 ORDER BY c DESC, 1 LIMIT 5"
        ).fetchall()
        year_range = con.execute(
            f"SELECT min(year), max(year) FROM read_parquet('{cp}')"
        ).fetchone()
        cat_data = con.execute(
            f"SELECT coalesce(cat_data,'(null)') cat_data, count(*) c FROM read_parquet('{cp}') "
            "GROUP BY 1 ORDER BY c DESC, 1"
        ).fetchall()
        cat_data_pred = con.execute(
            f"SELECT coalesce(cat_data,'(null)') cat_data, count(*) c FROM read_parquet('{cp}') "
            "WHERE cat_signal='Predictor' GROUP BY 1 ORDER BY c DESC, 1"
        ).fetchall()
        cat_form = con.execute(
            f"SELECT coalesce(cat_form,'(null)') cat_form, count(*) c FROM read_parquet('{cp}') "
            "GROUP BY 1 ORDER BY c DESC"
        ).fetchall()
        code_stats = con.execute(
            f"SELECT count(*) FILTER (WHERE has_code), count(*) FILTER (WHERE code_in_script_index), "
            f"count(*) FILTER (WHERE has_returns) FROM read_parquet('{cp}')"
        ).fetchone()
        cat_time = time.perf_counter() - t0

        def pct(n: int) -> float:
            return round(100.0 * n / total, 1) if total else 0.0

        def bucket(rows: list[tuple[Any, int]]) -> dict[str, int]:
            out = {"price_only": 0, "accounting": 0, "other_alt": 0}
            for k, c in rows:
                if k in ("Price", "Trading"):
                    out["price_only"] += int(c)
                elif k == "Accounting":
                    out["accounting"] += int(c)
                else:
                    out["other_alt"] += int(c)
            return out

        data_counts = {str(k): int(c) for k, c in cat_data}
        pred_counts = {str(k): int(c) for k, c in cat_data_pred}
        pred_total = sum(pred_counts.values())
        b_all = bucket(cat_data)
        b_pred = bucket(cat_data_pred)

        catalog_summary = {
            "path": str(catalog_path),
            "bytes": catalog_path.stat().st_size,
            "rows": int(total),
            "signal_distribution": {str(k): int(c) for k, c in signal_dist},
            "journal_top5": [{"journal": k, "count": int(c)} for k, c in journals_top5],
            "year_min": int(year_range[0]) if year_range and year_range[0] is not None else None,
            "year_max": int(year_range[1]) if year_range and year_range[1] is not None else None,
            "cat_form": {str(k): int(c) for k, c in cat_form},
            "cat_data": data_counts,
            "cat_data_predictors": pred_counts,
            "pooled_all": {
                "price_plus_trading": b_all["price_only"],
                "price_plus_trading_pct": pct(b_all["price_only"]),
                "accounting": b_all["accounting"],
                "accounting_pct": pct(b_all["accounting"]),
                "other_alt": b_all["other_alt"],
                "other_alt_pct": pct(b_all["other_alt"]),
            },
            "pooled_predictors": {
                "total": pred_total,
                "price_plus_trading": b_pred["price_only"],
                "price_plus_trading_pct": round(100.0 * b_pred["price_only"] / pred_total, 1) if pred_total else 0.0,
                "accounting": b_pred["accounting"],
                "accounting_pct": round(100.0 * b_pred["accounting"] / pred_total, 1) if pred_total else 0.0,
                "other_alt": b_pred["other_alt"],
                "other_alt_pct": round(100.0 * b_pred["other_alt"] / pred_total, 1) if pred_total else 0.0,
            },
            "signals_with_code_url": int(code_stats[0]),
            "signals_code_in_script_index": int(code_stats[1]),
            "signals_with_returns": int(code_stats[2]),
            "duckdb_catalog_s": round(cat_time, 3),
        }
        result["catalog"] = catalog_summary

        if returns_path.exists():
            t0 = time.perf_counter()
            rp = _safe_duckdb_path(returns_path)
            r_rows = con.execute(f"SELECT count(*) FROM read_parquet('{rp}')").fetchone()[0]
            r_sig = con.execute(f"SELECT count(DISTINCT signalname) FROM read_parquet('{rp}')").fetchone()[0]
            r_range = con.execute(
                f"SELECT min(date)::VARCHAR, max(date)::VARCHAR FROM read_parquet('{rp}')"
            ).fetchone()
            r_ports = con.execute(
                f"SELECT port, count(*) c FROM read_parquet('{rp}') GROUP BY 1 ORDER BY 1"
            ).fetchall()
            r_nulls = con.execute(
                f"SELECT count(*) FILTER (WHERE ret IS NULL), "
                f"count(*) FILTER (WHERE signallag IS NULL), "
                f"count(*) FILTER (WHERE date IS NULL), "
                f"count(*) FILTER (WHERE signalname NOT IN (SELECT acronym FROM read_parquet('{cp}'))) "
                f"FROM read_parquet('{rp}')"
            ).fetchone()
            r_dup = con.execute(
                f"SELECT count(*) FROM (SELECT signalname, port, date FROM read_parquet('{rp}') "
                "GROUP BY 1,2,3 HAVING count(*)>1)"
            ).fetchone()[0]
            r_time = time.perf_counter() - t0
            result["returns"] = {
                "path": str(returns_path),
                "bytes": returns_path.stat().st_size,
                "rows": int(r_rows),
                "signals": int(r_sig),
                "date_min": r_range[0],
                "date_max": r_range[1],
                "ports": {str(p): int(c) for p, c in r_ports},
                "ret_nulls": int(r_nulls[0]),
                "signallag_nulls": int(r_nulls[1]),
                "date_nulls": int(r_nulls[2]),
                "rows_signal_not_in_catalog": int(r_nulls[3]),
                "duplicate_keys": int(r_dup),
                "duckdb_returns_s": round(r_time, 3),
            }
        else:
            result["returns"] = None

        # Link test against top_finance.parquet (JF/JFE/RFS)
        if top_finance_path.exists():
            t0 = time.perf_counter()
            tp = _safe_duckdb_path(top_finance_path)
            tf_cols = con.execute(f"DESCRIBE SELECT * FROM read_parquet('{tp}')").fetchall()
            tf_col_names = {r[0] for r in tf_cols}
            if {"title", "authors", "pub_year", "journal"} <= tf_col_names:
                broad_rows = con.execute(f"""
                    SELECT c.acronym, c.cat_signal, c.journal, c.year, c.authors,
                           c.long_name, count(t.id) AS n_papers
                    FROM read_parquet('{cp}') c
                    JOIN read_parquet('{tp}') t
                      ON t.journal = c.journal
                     AND t.pub_year = c.year
                     AND lower(t.authors) LIKE '%' || c.first_author_norm || '%'
                    WHERE c.journal IN ('JF','JFE','RFS')
                    GROUP BY 1,2,3,4,5,6
                    ORDER BY 1
                """).fetchall()
                broad_signals = len(broad_rows)
                broad_pred = sum(1 for r in broad_rows if r[1] == "Predictor")
                broad_papers = con.execute(f"""
                    SELECT count(DISTINCT t.id)
                    FROM read_parquet('{tp}') t
                    WHERE EXISTS (
                        SELECT 1 FROM read_parquet('{cp}') c
                        WHERE c.journal = t.journal AND c.year = t.pub_year
                          AND lower(t.authors) LIKE '%' || c.first_author_norm || '%'
                    )
                """).fetchone()[0]

                # Tightened check: require a meaningful title keyword overlap
                stop = {
                    "the", "and", "for", "with", "from", "that", "this", "are", "was",
                    "were", "using", "evidence", "new", "does", "not", "into", "have",
                    "has", "its", "their", "our", "you", "but", "all", "can", "may",
                }

                def toks(s: Any) -> set[str]:
                    return {
                        w for w in re.findall(r"[a-z]+", str(s or "").lower())
                        if len(w) >= 3 and w not in stop
                    }

                broad_map: dict[str, dict[str, Any]] = {}
                for r in broad_rows:
                    broad_map.setdefault(r[0], {
                        "acronym": r[0], "cat_signal": r[1], "journal": r[2],
                        "year": r[3], "authors": r[4], "long_name": r[5],
                    })
                strict_hits: list[dict[str, Any]] = []
                for acr, meta_row in broad_map.items():
                    cands = con.execute(f"""
                        SELECT t.id, t.title, t.authors, t.pub_year, t.journal
                        FROM read_parquet('{tp}') t
                        WHERE t.journal = ? AND t.pub_year = ?
                          AND lower(t.authors) LIKE '%' || ? || '%'
                    """, [meta_row["journal"], meta_row["year"],
                          meta_row["authors"] and first_author(meta_row["authors"])[1] or ""]).fetchall()
                    if not cands:
                        continue
                    # recompute token from stored authors via first_author
                    fa_tok = first_author(meta_row["authors"])[1] or ""
                    dt = toks(meta_row["long_name"])
                    if not dt or not fa_tok:
                        continue
                    best = None
                    for cid, title, tauth, pyear, pjournal in cands:
                        if fa_tok not in str(tauth or "").lower():
                            continue
                        pt = toks(title)
                        ov = dt & pt
                        if ov and (best is None or len(ov) > len(best[1])):
                            best = (cid, ov, title)
                    if best is not None:
                        ov = best[1]
                        if len(ov) >= 1 and (len(dt) <= 2 or len(ov) / len(dt) >= 0.5):
                            hit = dict(meta_row)
                            hit.update({
                                "matched_paper_id": best[0],
                                "matched_title": best[2],
                                "overlap_terms": sorted(ov),
                            })
                            strict_hits.append(hit)
                strict_hits.sort(key=lambda x: (0 if x["cat_signal"] == "Predictor" else 1, x["acronym"]))
                samples = strict_hits[:3]
                link_time = time.perf_counter() - t0
                result["top_finance_link"] = {
                    "top_finance_rows": con.execute(
                        f"SELECT count(*) FROM read_parquet('{tp}')"
                    ).fetchone()[0],
                    "broad_author_year_journal": {
                        "matched_signals": broad_signals,
                        "matched_predictors": broad_pred,
                        "matched_papers": int(broad_papers),
                    },
                    "strict_author_year_journal_plus_title_keywords": {
                        "matched_signals": len(strict_hits),
                        "matched_predictors": sum(
                            1 for h in strict_hits if h["cat_signal"] == "Predictor"
                        ),
                        "samples": samples,
                    },
                    "duckdb_link_s": round(link_time, 3),
                }
            else:
                result["top_finance_link"] = {"error": f"unexpected columns: {sorted(tf_col_names)}"}
        else:
            result["top_finance_link"] = {"error": "top_finance.parquet not found"}
    finally:
        con.close()

    result["duckdb_total_s"] = round(time.perf_counter() - t_all, 3)
    return result


def print_validation(summary: dict[str, Any]) -> None:
    c = summary.get("catalog") or {}
    r = summary.get("returns")
    lk = summary.get("top_finance_link") or {}
    print("\n================ OSAP VALIDATION ================", flush=True)
    if c:
        print(f"catalog: rows={c['rows']} bytes={c['bytes']:,} signals={c['signal_distribution']}")
        print(f"catalog: years={c['year_min']}..{c['year_max']} top5_journals={c['journal_top5']}")
        print(f"catalog: cat_data={c['cat_data']}")
        print(f"catalog: cat_data_predictors={c['cat_data_predictors']}")
        print(f"catalog: pooled_all={c['pooled_all']}")
        print(f"catalog: pooled_predictors={c['pooled_predictors']}")
        print(
            f"catalog: has_code_url={c['signals_with_code_url']} "
            f"code_in_index={c['signals_code_in_script_index']} "
            f"has_returns={c['signals_with_returns']} "
            f"duckdb={c['duckdb_catalog_s']}s"
        )
    if r:
        print(
            f"returns: rows={r['rows']:,} signals={r['signals']} dates={r['date_min']}..{r['date_max']} "
            f"bytes={r['bytes']:,} ports={r['ports']}"
        )
        print(
            f"returns: ret_nulls={r['ret_nulls']} dups={r['duplicate_keys']} "
            f"not_in_catalog={r['rows_signal_not_in_catalog']} duckdb={r['duckdb_returns_s']}s"
        )
    else:
        print("returns: not present (catalog only)")
    if lk:
        if "error" in lk:
            print(f"top_finance_link: {lk['error']}")
        else:
            print(f"top_finance_link: top_finance_rows={lk['top_finance_rows']}")
            print(f"top_finance_link: broad={lk['broad_author_year_journal']}")
            strict = lk["strict_author_year_journal_plus_title_keywords"]
            print(
                f"top_finance_link: strict={strict['matched_signals']} "
                f"(predictors={strict['matched_predictors']})"
            )
            for s in strict["samples"]:
                print(
                    f"  sample: {s['acronym']} [{s['journal']} {s['year']}] "
                    f"{s['authors']} | {s['long_name']} -> {s['matched_title']}"
                )
    print(f"duckdb_total_s={summary.get('duckdb_total_s')}s")
    print("=================================================", flush=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Fetch OSAP factor catalog and lightweight monthly portfolio returns."
    )
    ap.add_argument("--home", type=Path, default=DEFAULT_HOME,
                    help=f"scholar home (default: {DEFAULT_HOME})")
    ap.add_argument("--proxy", default="auto",
                    help="'auto' (probe direct vs proxy), 'direct', or proxy URL like http://127.0.0.1:7890")
    ap.add_argument("--refresh", action="store_true",
                    help="re-download metadata/returns even if cached")
    ap.add_argument("--refresh-network", action="store_true",
                    help="re-probe direct vs proxy even if cached")
    ap.add_argument("--skip-returns", action="store_true",
                    help="skip download/import of monthly returns (catalog only)")
    ap.add_argument("--returns-file", type=Path, default=None,
                    help="offline import of PredictorPortsFull .csv/.parquet/.zip to osap_returns.parquet")
    ap.add_argument("--validate-only", action="store_true",
                    help="only run DuckDB validation on existing parquet outputs")
    ap.add_argument("--no-validate", action="store_true", help="skip DuckDB validation")
    args = ap.parse_args(argv)

    home: Path = args.home.expanduser()
    raw_dir = home / "raw" / "osap"
    parquet_dir = home / "parquet"
    catalog_path = parquet_dir / "osap_catalog.parquet"
    returns_path = parquet_dir / "osap_returns.parquet"
    raw_dir.mkdir(parents=True, exist_ok=True)
    parquet_dir.mkdir(parents=True, exist_ok=True)

    if args.validate_only:
        summary = validate_outputs(home)
        print_validation(summary)
        (raw_dir / "osap_validation.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return 0

    probe_cache = raw_dir / "network_probe.json"
    if args.proxy == "auto":
        if probe_cache.exists() and not args.refresh_network:
            probe = json.loads(probe_cache.read_text(encoding="utf-8"))
            print(f"[probe] reused cached probe: chosen={probe.get('chosen')}", flush=True)
        else:
            probe = probe_network(DEFAULT_PROXY)
            probe_cache.write_text(json.dumps(probe, ensure_ascii=False, indent=2), encoding="utf-8")
        proxy_url = probe.get("proxy_url", DEFAULT_PROXY)
        chosen = probe.get("chosen")
        opener = build_opener(proxy_url if chosen == "proxy" else None)
    elif args.proxy == "direct":
        probe = {"chosen": "direct", "proxy_url": DEFAULT_PROXY, "forced": True}
        proxy_url = DEFAULT_PROXY
        opener = build_opener(None)
        print("[probe] forced direct", flush=True)
    else:
        proxy_url = args.proxy
        probe = {"chosen": "proxy", "proxy_url": proxy_url, "forced": True}
        opener = build_opener(proxy_url)
        print(f"[probe] forced proxy {proxy_url}", flush=True)

    signdoc_path = raw_dir / "SignalDoc.csv"
    browser_path = raw_dir / "SignalDoc-Browser.html"
    tree_path = raw_dir / "github_tree.json"
    scripts_path = raw_dir / "signals_scripts.csv"
    metadata_path = raw_dir / "osap_metadata.json"

    # 1) Metadata: SignalDoc.csv (required)
    if args.refresh or not signdoc_path.exists():
        print("[fetch] downloading SignalDoc.csv ...", flush=True)
        t0 = time.perf_counter()
        data = http_get(opener, GITHUB_RAW + "SignalDoc.csv", timeout=90)
        tmp = signdoc_path.with_suffix(".csv.tmp")
        tmp.write_bytes(data)
        os.replace(tmp, signdoc_path)
        print(f"[fetch] SignalDoc.csv {len(data)} bytes in {time.perf_counter()-t0:.2f}s", flush=True)
    else:
        print(f"[fetch] cached {signdoc_path} ({signdoc_path.stat().st_size} bytes)", flush=True)

    # 2) Official browser page for per-signal CodeLink (best-effort)
    if args.refresh or not browser_path.exists():
        try:
            print("[fetch] downloading SignalDoc-Browser.html ...", flush=True)
            data = http_get(opener, GITHUB_RAW + "SignalDoc-Browser.html", timeout=90)
            browser_path.write_bytes(data)
            print(f"[fetch] SignalDoc-Browser.html {len(data)} bytes", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[fetch] browser page failed (optional): {type(exc).__name__}: {exc}", flush=True)

    # 3) GitHub repo tree (metadata-only script index)
    if args.refresh or not tree_path.exists() or not scripts_path.exists():
        print("[fetch] downloading GitHub repo tree ...", flush=True)
        try:
            tree_bytes = http_get(
                opener,
                GITHUB_API + f"/git/trees/{GITHUB_BRANCH}?recursive=1",
                timeout=90,
                headers={"Accept": "application/vnd.github+json"},
            )
            tree_json = json.loads(tree_bytes.decode("utf-8"))
            tree_path.write_text(
                json.dumps(tree_json, ensure_ascii=False, indent=1), encoding="utf-8"
            )
            print(
                f"[fetch] repo tree entries={len(tree_json.get('tree', []))} "
                f"truncated={tree_json.get('truncated')}",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001
            if tree_path.exists():
                print(f"[fetch] tree refresh failed, using cache: {exc}", flush=True)
                tree_json = json.loads(tree_path.read_text(encoding="utf-8"))
            else:
                print(f"[fetch] WARNING tree failed, no script index: {exc}", flush=True)
                tree_json = {"tree": []}
    else:
        tree_json = json.loads(tree_path.read_text(encoding="utf-8"))
        print(f"[fetch] cached {tree_path}", flush=True)

    tree = tree_json.get("tree", [])
    script_index = build_script_index(tree)
    script_index.write_csv(scripts_path)
    n_do = int((script_index["language"] == "stata").sum()) if script_index.height else 0
    n_py = int((script_index["language"] == "python").sum()) if script_index.height else 0
    n_r = int((script_index["language"] == "R").sum()) if script_index.height else 0
    print(
        f"[fetch] Signals script index: {script_index.height} files "
        f"(py={n_py}, do={n_do}, R={n_r}) -> {scripts_path}",
        flush=True,
    )

    # best-effort commit info for provenance
    meta: dict[str, Any] = {
        "repo": GITHUB_REPO,
        "branch": GITHUB_BRANCH,
        "signaldoc_url": GITHUB_RAW + "SignalDoc.csv",
        "browser_url": GITHUB_RAW + "SignalDoc-Browser.html",
        "returns_remote_url": RETURNS_REMOTE_URL,
        "probe": probe,
        "fetched_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    try:
        c_bytes = http_get(
            opener, GITHUB_API + f"/commits/{GITHUB_BRANCH}", timeout=30,
            headers={"Accept": "application/vnd.github+json"},
        )
        c_json = json.loads(c_bytes.decode("utf-8"))
        meta["commit_sha"] = c_json.get("sha")
        meta["commit_date"] = (c_json.get("commit", {}).get("committer", {}) or {}).get("date")
    except Exception as exc:  # noqa: BLE001
        print(f"[fetch] commit info skipped: {type(exc).__name__}", flush=True)

    # 4) Monthly returns
    status_path = raw_dir / "osap_returns_status.json"
    status: dict[str, Any] = {}
    if args.returns_file is not None:
        src = args.returns_file.expanduser()
        if not src.exists():
            print(f"[returns] ERROR --returns-file not found: {src}", flush=True)
            return 2
        try:
            status = import_returns_file(src, returns_path)
            status["source_url"] = RETURNS_REMOTE_URL
            status["notes"] = "imported from user-supplied offline file"
            print(
                f"[returns] wrote {returns_path} rows={status['rows']:,} "
                f"signals={status['signals']} dates={status['date_min']}..{status['date_max']} "
                f"bytes={status['bytes']:,} in {status['elapsed_s']}s",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001
            status = {"ok": False, "mode": "offline_file", "source": str(src),
                      "error": f"{type(exc).__name__}: {exc}"}
            print(f"[returns] import failed: {status['error']}", flush=True)
        status_path.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
    elif args.skip_returns:
        print("[returns] skipped (--skip-returns)", flush=True)
        if returns_path.exists():
            status = {"ok": True, "mode": "existing", "path": str(returns_path),
                      "bytes": returns_path.stat().st_size, "skipped_download": True}
    elif returns_path.exists() and not args.refresh:
        print(f"[returns] cached {returns_path} ({returns_path.stat().st_size:,} bytes)", flush=True)
        if status_path.exists():
            status = json.loads(status_path.read_text(encoding="utf-8"))
        else:
            status = {"ok": True, "mode": "existing", "path": str(returns_path)}
    else:
        print("[returns] downloading official PredictorPortsFull.parquet from Hugging Face ...", flush=True)
        part_path = raw_dir / ".PredictorPortsFull.parquet.part"
        try:
            dl = download_to_file(opener, RETURNS_REMOTE_URL, part_path, MAX_RETURNS_BYTES)
            print(f"[returns] download result: {dl}", flush=True)
            if dl.get("ok"):
                raw = pl.read_parquet(part_path)
                print(f"[returns] raw shape={raw.height}x{raw.width} schema={dict(raw.schema)}", flush=True)
                norm = normalize_returns(raw)
                write_returns_parquet(norm, returns_path)
                status = {
                    "ok": True,
                    "mode": "network",
                    "source_url": RETURNS_REMOTE_URL,
                    "final_url": dl.get("final_url"),
                    "downloaded_bytes": dl.get("bytes"),
                    "raw_rows": raw.height,
                    "rows": norm.height,
                    "signals": norm["signalname"].n_unique(),
                    "date_min": str(norm["date"].min()),
                    "date_max": str(norm["date"].max()),
                    "ports": sorted(norm["port"].unique().to_list()),
                    "bytes": returns_path.stat().st_size,
                    "elapsed_s": dl.get("elapsed_s"),
                    "columns": list(norm.schema.keys()),
                }
                print(
                    f"[returns] wrote {returns_path} rows={status['rows']:,} "
                    f"signals={status['signals']} dates={status['date_min']}..{status['date_max']} "
                    f"bytes={status['bytes']:,}",
                    flush=True,
                )
            else:
                status = {
                    "ok": False,
                    "mode": "network",
                    "blocked": bool(dl.get("blocked")),
                    "reason": dl.get("reason") or dl.get("error"),
                    "source_url": RETURNS_REMOTE_URL,
                    "manual_command": (
                        "python etl/scholar/fetch_osap.py "
                        "--returns-file <path-to-PredictorPortsFull.csv-or-parquet-or-zip>"
                    ),
                    "manual_placement_path": str(raw_dir / "PredictorPortsFull.parquet"),
                }
                print(f"[returns] not imported: {status['reason']}", flush=True)
        except Exception as exc:  # noqa: BLE001
            status = {
                "ok": False,
                "mode": "network",
                "reason": f"{type(exc).__name__}: {exc}",
                "source_url": RETURNS_REMOTE_URL,
                "manual_command": (
                    "python etl/scholar/fetch_osap.py "
                    "--returns-file <path-to-PredictorPortsFull.csv-or-parquet-or-zip>"
                ),
                "manual_placement_path": str(raw_dir / "PredictorPortsFull.parquet"),
            }
            print(f"[returns] download failed: {status['reason']}", flush=True)
        finally:
            if part_path.exists():
                try:
                    part_path.unlink()
                except OSError:
                    pass
        status_path.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")

    # 5) Build catalog (after returns so per-signal coverage can be attached)
    t0 = time.perf_counter()
    catalog = build_catalog(
        signdoc_path, browser_path if browser_path.exists() else None,
        script_index, returns_path,
    )
    tmp_cat = catalog_path.with_suffix(".parquet.tmp")
    catalog.write_parquet(tmp_cat, compression="zstd")
    os.replace(tmp_cat, catalog_path)
    meta["catalog_rows"] = catalog.height
    meta["catalog_bytes"] = catalog_path.stat().st_size
    meta["returns_status"] = status
    metadata_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[catalog] wrote {catalog_path}: rows={catalog.height}, "
        f"bytes={catalog_path.stat().st_size:,}, elapsed={time.perf_counter()-t0:.2f}s",
        flush=True,
    )

    # 6) Validation
    if not args.no_validate:
        summary = validate_outputs(home)
        print_validation(summary)
        (raw_dir / "osap_validation.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

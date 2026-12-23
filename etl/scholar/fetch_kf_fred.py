#!/usr/bin/env python
"""Fetch Kenneth French Data Library factor benchmarks and FRED macro panel.

Outputs:
  <SCHOLAR_HOME>/raw\\kf_fred\\                (raw zips / CSVs, manifests, validation)
  <SCHOLAR_HOME>/parquet\\kf_factors.parquet  (long table)
  <SCHOLAR_HOME>/parquet\\fred_macro.parquet  (long table)

Usage:
  .venv\\Scripts\\python.exe tools\\scholar\\fetch_kf_fred.py [--force] [--skip-validate]
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from datetime import date, datetime
from pathlib import Path

import polars as pl

OUT_ROOT = Path(os.environ.get("ALPHALAB_SCHOLAR_HOME", str(Path.home() / "AlphaLab" / "scholar")))
RAW_DIR = OUT_ROOT / "raw" / "kf_fred"
KF_RAW_DIR = RAW_DIR / "kf"
FRED_RAW_DIR = RAW_DIR / "fred"
PARQUET_DIR = OUT_ROOT / "parquet"
KF_PARQUET = PARQUET_DIR / "kf_factors.parquet"
FRED_PARQUET = PARQUET_DIR / "fred_macro.parquet"
OSAP_PARQUET = PARQUET_DIR / "osap_returns.parquet"

PROXY = "http://127.0.0.1:7890"
USER_AGENT = "curl/8.4.0"
KF_BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp"
KF_LIBRARY = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html"
FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
FRED_PROBE = FRED_CSV.format(sid="DGS10")

KF_FILES = [
    # dataset, freq, zip filename, decimals/unit
    ("F-F_Research_Data_Factors", "monthly", "F-F_Research_Data_Factors_CSV.zip", "percent_per_month"),
    ("F-F_Research_Data_Factors", "daily", "F-F_Research_Data_Factors_daily_CSV.zip", "percent_per_day"),
    ("F-F_Research_Data_5_Factors_2x3", "monthly", "F-F_Research_Data_5_Factors_2x3_CSV.zip", "percent_per_month"),
    ("F-F_Research_Data_5_Factors_2x3", "daily", "F-F_Research_Data_5_Factors_2x3_daily_CSV.zip", "percent_per_day"),
    ("F-F_Momentum_Factor", "monthly", "F-F_Momentum_Factor_CSV.zip", "percent_per_month"),
    ("F-F_Momentum_Factor", "daily", "F-F_Momentum_Factor_daily_CSV.zip", "percent_per_day"),
    ("10_Industry_Portfolios", "monthly", "10_Industry_Portfolios_CSV.zip", "percent_per_month"),
    ("49_Industry_Portfolios", "monthly", "49_Industry_Portfolios_CSV.zip", "percent_per_month"),
]

FRED_SERIES = [
    # category, series_id
    ("rates_curve", "FEDFUNDS"),
    ("rates_curve", "EFFR"),
    ("rates_curve", "DGS2"),
    ("rates_curve", "DGS10"),
    ("rates_curve", "DGS30"),
    ("rates_curve", "T10Y2Y"),
    ("rates_curve", "T10Y3M"),
    ("rates_curve", "TB3MS"),
    ("credit_financial_conditions", "BAMLH0A0HYM2"),
    ("credit_financial_conditions", "BAMLC0A0CM"),
    ("credit_financial_conditions", "BAA10Y"),
    ("credit_financial_conditions", "NFCI"),
    ("credit_financial_conditions", "STLFSI4"),
    ("volatility_risk_appetite", "VIXCLS"),
    ("volatility_risk_appetite", "VXNCLS"),
    ("volatility_risk_appetite", "SP500"),
    ("inflation_money_liquidity", "CPIAUCSL"),
    ("inflation_money_liquidity", "CPILFESL"),
    ("inflation_money_liquidity", "PCEPI"),
    ("inflation_money_liquidity", "T5YIE"),
    ("inflation_money_liquidity", "T10YIE"),
    ("inflation_money_liquidity", "M2SL"),
    ("inflation_money_liquidity", "WALCL"),
    ("inflation_money_liquidity", "RRPONTSYD"),
    ("inflation_money_liquidity", "WTREGEN"),
    ("growth_employment_dollar_commodities", "UNRATE"),
    ("growth_employment_dollar_commodities", "PAYEMS"),
    ("growth_employment_dollar_commodities", "INDPRO"),
    ("growth_employment_dollar_commodities", "DTWEXBGS"),
    ("growth_employment_dollar_commodities", "DCOILWTICO"),
    ("growth_employment_dollar_commodities", "GOLDAMGBD228NLBM"),
]

MISSING_MARKERS = {-99.99, -999.0, -999.99}


# --------------------------------------------------------------------------- #
# Network helpers
# --------------------------------------------------------------------------- #
def build_opener(route: str):
    proxy = PROXY if route == "proxy" else None
    handler = urllib.request.ProxyHandler({"http": proxy, "https": proxy} if proxy else {})
    return urllib.request.build_opener(handler)


def http_get(url: str, route: str, timeout: float = 60.0, max_bytes: int | None = None):
    req = urllib.request.Request(
        url,
        headers={"User-Agent": USER_AGENT, "Accept": "*/*", "Connection": "close"},
    )
    with build_opener(route).open(req, timeout=timeout) as resp:
        if max_bytes is not None:
            data = resp.read(max_bytes)
        else:
            data = resp.read()
        return resp.status, data


def probe_route(url: str, route: str, timeout: float = 20.0) -> dict:
    t0 = time.perf_counter()
    try:
        status, data = http_get(url, route, timeout=timeout, max_bytes=4096)
        return {
            "route": route,
            "ok": status == 200 and len(data) > 0,
            "status": status,
            "bytes_read": len(data),
            "seconds": round(time.perf_counter() - t0, 3),
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "route": route,
            "ok": False,
            "status": getattr(exc, "code", None),
            "bytes_read": 0,
            "seconds": round(time.perf_counter() - t0, 3),
            "error": f"{type(exc).__name__}: {exc}",
        }


def probe_network() -> dict:
    probe = {"timestamp": datetime.now().isoformat(timespec="seconds"), "services": {}}
    for service, url in (("kenneth_french", KF_LIBRARY), ("fred", FRED_PROBE)):
        results = [probe_route(url, "direct"), probe_route(url, "proxy")]
        ok = [r for r in results if r["ok"]]
        ok.sort(key=lambda r: r["seconds"])
        probe["services"][service] = {
            "url": url,
            "attempts": results,
            "selected": ok[0]["route"] if ok else None,
            "fallback_order": [r["route"] for r in sorted(results, key=lambda r: (not r["ok"], r["seconds"]))],
        }
    return probe


def curl_download(url: str, dest: Path, route: str, timeout: int = 120) -> None:
    curl = shutil.which("curl") or shutil.which("curl.exe")
    if not curl:
        raise RuntimeError("curl.exe not found")
    tmp = dest.with_suffix(dest.suffix + ".part")
    cmd = [curl, "-sS", "-L", "-A", USER_AGENT, "-m", str(timeout), "-o", str(tmp), "-w", "%{http_code}"]
    if route == "proxy":
        cmd[1:1] = ["-x", PROXY]
    cmd.append(url)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    code = (proc.stdout or "").strip()
    if proc.returncode != 0 or code != "200" or not tmp.exists() or tmp.stat().st_size == 0:
        if tmp.exists():
            tmp.unlink()
        raise RuntimeError(f"curl failed rc={proc.returncode} http={code} err={proc.stderr.strip()[:200]}")
    tmp.replace(dest)


def download_file(url: str, dest: Path, routes: list[str], force: bool = False, timeout: float = 120.0) -> dict:
    """Download with caching; try preferred route first, then fallback, then curl."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 100 and not force:
        return {"url": url, "path": str(dest), "bytes": dest.stat().st_size, "cached": True, "route": "cache"}
    errors = []
    for route in routes:
        try:
            status, data = http_get(url, route, timeout=timeout)
            if status != 200 or not data:
                raise RuntimeError(f"bad status={status} bytes={len(data)}")
            tmp = dest.with_suffix(dest.suffix + ".part")
            tmp.write_bytes(data)
            tmp.replace(dest)
            return {"url": url, "path": str(dest), "bytes": len(data), "cached": False, "route": route}
        except urllib.error.HTTPError as exc:
            errors.append(f"{route}: HTTP {exc.code}")
            if exc.code == 404:
                raise
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{route}: {type(exc).__name__}: {exc}")
    for route in routes:
        try:
            curl_download(url, dest, route, timeout=int(timeout))
            return {"url": url, "path": str(dest), "bytes": dest.stat().st_size, "cached": False, "route": f"curl-{route}"}
        except Exception as exc:  # noqa: BLE001
            errors.append(f"curl-{route}: {exc}")
    raise RuntimeError("download failed; " + " | ".join(errors[-4:]))


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #
def _parse_value(raw: str) -> float | None:
    raw = raw.strip()
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError:
        return None
    if value in MISSING_MARKERS:
        return None
    return value


def parse_kf_block(text: str) -> tuple[list[str], list[tuple[date, list[float | None]]]]:
    """Parse the FIRST data block (the monthly/daily return block) of a KF CSV."""
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    header_idx = None
    header: list[str] = []
    for i, line in enumerate(lines):
        if line.startswith(",") and any(ch.isalpha() for ch in line):
            header_idx = i
            header = [c.strip() for c in line.split(",")][1:]
            break
    if header_idx is None:
        raise ValueError("no header line starting with ',' found")
    if not header:
        raise ValueError("empty header")

    out: list[tuple[date, list[float | None]]] = []
    date_re = re.compile(r"^\s*(\d{6}|\d{8})\s*,")
    for line in lines[header_idx + 1:]:
        if not line.strip():
            break  # blank line terminates first block (annual/footnotes follow)
        m = date_re.match(line)
        if not m:
            break
        token = m.group(1)
        if len(token) == 6:
            dt = date(int(token[0:4]), int(token[4:6]), 1)
        else:
            dt = date(int(token[0:4]), int(token[4:6]), int(token[6:8]))
        parts = line.split(",")
        vals: list[float | None] = []
        for j in range(len(header)):
            raw = parts[j + 1] if j + 1 < len(parts) else ""
            vals.append(_parse_value(raw))
        out.append((dt, vals))
    if not out:
        raise ValueError("no data rows parsed")
    return header, out


def load_kf_dataset(zip_path: Path, dataset: str, freq: str, unit: str, source: str) -> tuple[pl.DataFrame, dict]:
    with zipfile.ZipFile(zip_path) as zf:
        csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not csv_names:
            raise ValueError(f"no CSV in {zip_path}")
        raw = zf.read(csv_names[0])
    text = raw.decode("latin-1", errors="replace")
    header, block = parse_kf_block(text)
    records = []
    null_markers = 0
    for dt, vals in block:
        for factor, val in zip(header, vals):
            if val is None:
                null_markers += 1
            records.append(
                {
                    "dataset": dataset,
                    "freq": freq,
                    "date": dt,
                    "factor": factor,
                    "value": val,
                    "unit": unit,
                    "source": source,
                }
            )
    df = pl.DataFrame(
        records,
        schema={
            "dataset": pl.Utf8,
            "freq": pl.Utf8,
            "date": pl.Date,
            "factor": pl.Utf8,
            "value": pl.Float64,
            "unit": pl.Utf8,
            "source": pl.Utf8,
        },
        orient="row",
    )
    meta = {
        "dataset": dataset,
        "freq": freq,
        "zip": zip_path.name,
        "csv_member": csv_names[0],
        "factor_names": header,
        "n_factors": len(header),
        "n_dates": len(block),
        "n_rows": df.height,
        "n_valid": df["value"].drop_nulls().len(),
        "n_null": df["value"].null_count(),
        "first_date": str(block[0][0]),
        "last_date": str(block[-1][0]),
    }
    return df, meta


def parse_fred_csv(raw: bytes, series_id: str):
    text = raw.decode("utf-8-sig", errors="replace")
    reader = csv.reader(io.StringIO(text))
    rows = list(reader)
    if not rows:
        raise ValueError("empty CSV")
    header = [c.strip() for c in rows[0]]
    if len(header) < 2:
        raise ValueError(f"unexpected header: {header[:3]}")
    date_idx, val_idx = 0, 1
    for i, name in enumerate(header):
        if series_id.lower() == name.lower():
            val_idx = i
        if name.lower() in ("observation_date", "date"):
            date_idx = i
    out = []
    skipped = 0
    for r in rows[1:]:
        if len(r) <= max(date_idx, val_idx):
            skipped += 1
            continue
        d = r[date_idx].strip()
        if not d:
            skipped += 1
            continue
        try:
            dt = date.fromisoformat(d[:10])
        except ValueError:
            skipped += 1
            continue
        v = r[val_idx].strip()
        if v in ("", ".", "NA", "N/A", "nan"):
            val = None
        else:
            try:
                val = float(v)
            except ValueError:
                val = None
        out.append((dt, val))
    if not out:
        raise ValueError("no observations parsed")
    return out, skipped, header


def write_parquet(df: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.write_parquet(tmp, compression="zstd", statistics=True)
    tmp.replace(path)


def json_default(obj):
    if isinstance(obj, (date, datetime)):
        return obj.isoformat()
    if isinstance(obj, float) and (obj != obj):
        return None
    return str(obj)


# --------------------------------------------------------------------------- #
# Validation (DuckDB)
# --------------------------------------------------------------------------- #
def validate_outputs(kf_meta: list[dict], fred_manifest: list[dict]) -> dict:
    import duckdb

    t0 = time.perf_counter()
    con = duckdb.connect()
    con.execute("SET threads TO 4")

    kf_path = str(KF_PARQUET).replace("'", "''")
    fred_path = str(FRED_PARQUET).replace("'", "''")
    osap_path = str(OSAP_PARQUET).replace("'", "''")

    kf_overall = con.execute(
        f"""SELECT count(*) AS rows,
                   count(DISTINCT dataset) AS datasets,
                   count(DISTINCT freq) AS freqs,
                   count(DISTINCT factor) AS factors,
                   min(date) AS min_date, max(date) AS max_date,
                   count(DISTINCT date) AS distinct_dates,
                   sum(CASE WHEN value IS NULL THEN 1 ELSE 0 END) AS null_values,
                   sum(CASE WHEN value IS NOT NULL THEN 1 ELSE 0 END) AS valid_values
            FROM read_parquet('{kf_path}')"""
    ).fetchone()

    kf_by_ds = con.execute(
        f"""SELECT dataset, freq, count(*) AS rows,
                   count(DISTINCT factor) AS factors,
                   count(DISTINCT date) AS dates,
                   min(date) AS min_date, max(date) AS max_date,
                   sum(CASE WHEN value IS NOT NULL THEN 1 ELSE 0 END) AS valid_values,
                   sum(CASE WHEN value IS NULL THEN 1 ELSE 0 END) AS null_values,
                   max(CASE WHEN value IS NOT NULL THEN date END) AS latest_valid_date,
                   min(value) AS min_value, max(value) AS max_value
            FROM read_parquet('{kf_path}')
            GROUP BY dataset, freq ORDER BY dataset, freq"""
    ).fetchall()
    kf_cols = [d[0] for d in con.description]
    kf_by_ds_list = [dict(zip(kf_cols, r)) for r in kf_by_ds]

    fred_overall = con.execute(
        f"""SELECT count(*) AS rows,
                   count(DISTINCT series_id) AS series,
                   count(DISTINCT category) AS categories,
                   min(date) AS min_date, max(date) AS max_date,
                   max(CASE WHEN value IS NOT NULL THEN date END) AS latest_valid_date,
                   sum(CASE WHEN value IS NULL THEN 1 ELSE 0 END) AS null_values,
                   sum(CASE WHEN value IS NOT NULL THEN 1 ELSE 0 END) AS valid_values
            FROM read_parquet('{fred_path}')"""
    ).fetchone()

    fred_by_series = con.execute(
        f"""SELECT series_id, category, count(*) AS rows,
                   count(DISTINCT date) AS dates,
                   min(date) AS min_date, max(date) AS max_date,
                   sum(CASE WHEN value IS NOT NULL THEN 1 ELSE 0 END) AS valid_values,
                   sum(CASE WHEN value IS NULL THEN 1 ELSE 0 END) AS null_values,
                   max(CASE WHEN value IS NOT NULL THEN date END) AS latest_valid_date,
                   arg_max(value, date) FILTER (WHERE value IS NOT NULL) AS latest_value,
                   min(value) AS min_value, max(value) AS max_value
            FROM read_parquet('{fred_path}')
            GROUP BY series_id, category ORDER BY category, series_id"""
    ).fetchall()
    fred_cols = [d[0] for d in con.description]
    fred_by_series_list = [dict(zip(fred_cols, r)) for r in fred_by_series]

    # Cross-check with OSAP returns (monthly alignment by calendar month)
    t_cross = time.perf_counter()
    cross_sql = f"""
    WITH osap AS (
        SELECT CAST(date_trunc('month', date) AS DATE) AS month,
               avg(ret) AS osap_avg_ret,
               median(ret) AS osap_med_ret,
               count(*) AS osap_obs
        FROM read_parquet('{osap_path}')
        GROUP BY 1
    ),
    ff3 AS (
        SELECT CAST(date_trunc('month', date) AS DATE) AS month,
               max(CASE WHEN factor = 'Mkt-RF' THEN value END) AS mkt_rf,
               max(CASE WHEN factor = 'SMB' THEN value END) AS smb,
               max(CASE WHEN factor = 'HML' THEN value END) AS hml
        FROM read_parquet('{kf_path}')
        WHERE freq = 'monthly' AND dataset = 'F-F_Research_Data_Factors'
        GROUP BY 1
    ),
    mom AS (
        SELECT CAST(date_trunc('month', date) AS DATE) AS month,
               max(CASE WHEN factor = 'Mom' THEN value END) AS mom
        FROM read_parquet('{kf_path}')
        WHERE freq = 'monthly' AND dataset = 'F-F_Momentum_Factor'
        GROUP BY 1
    )
    SELECT count(*) AS overlap_months,
           min(o.month) AS first_month, max(o.month) AS last_month,
           sum(o.osap_obs) AS osap_rows_in_overlap,
           corr(o.osap_avg_ret, f.mkt_rf) AS corr_osap_avg_mkt_rf,
           corr(o.osap_avg_ret, f.smb) AS corr_osap_avg_smb,
           corr(o.osap_avg_ret, f.hml) AS corr_osap_avg_hml,
           corr(o.osap_avg_ret, m.mom) AS corr_osap_avg_mom,
           corr(o.osap_med_ret, m.mom) AS corr_osap_median_mom
    FROM osap o
    JOIN ff3 f USING (month)
    LEFT JOIN mom m USING (month)
    """
    cross_row = con.execute(cross_sql).fetchone()
    cross_cols = [d[0] for d in con.description]
    cross = dict(zip(cross_cols, cross_row))

    # row-level coverage of OSAP dates within KF monthly range
    osap_span = con.execute(
        f"""SELECT count(*) AS osap_rows, count(DISTINCT CAST(date_trunc('month', date) AS DATE)) AS osap_months,
                   min(date) AS min_date, max(date) AS max_date
            FROM read_parquet('{osap_path}')"""
    ).fetchone()
    osap_cols = [d[0] for d in con.description]
    osap_span_dict = dict(zip(osap_cols, osap_span))
    cross["osap_overall"] = osap_span_dict
    cross["seconds"] = round(time.perf_counter() - t_cross, 3)

    con.close()
    validation_seconds = round(time.perf_counter() - t0, 3)

    validation = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "duckdb_seconds": validation_seconds,
        "duckdb_crosscheck_seconds": cross["seconds"],
        "kf_factors": {
            "path": str(KF_PARQUET),
            "bytes": KF_PARQUET.stat().st_size,
            "overall": {
                "rows": kf_overall[0],
                "datasets": kf_overall[1],
                "freqs": kf_overall[2],
                "factors": kf_overall[3],
                "min_date": kf_overall[4],
                "max_date": kf_overall[5],
                "distinct_dates": kf_overall[6],
                "null_values": kf_overall[7],
                "valid_values": kf_overall[8],
            },
            "by_dataset_freq": kf_by_ds_list,
            "sources": kf_meta,
        },
        "fred_macro": {
            "path": str(FRED_PARQUET),
            "bytes": FRED_PARQUET.stat().st_size,
            "overall": {
                "rows": fred_overall[0],
                "series": fred_overall[1],
                "categories": fred_overall[2],
                "min_date": fred_overall[3],
                "max_date": fred_overall[4],
                "latest_valid_date": fred_overall[5],
                "null_values": fred_overall[6],
                "valid_values": fred_overall[7],
            },
            "by_series": fred_by_series_list,
            "fetch_manifest": fred_manifest,
        },
        "osap_crosscheck": cross,
    }
    return validation


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="ignore raw cache and redownload")
    parser.add_argument("--skip-validate", action="store_true")
    args = parser.parse_args()

    for d in (RAW_DIR, KF_RAW_DIR, FRED_RAW_DIR, PARQUET_DIR):
        d.mkdir(parents=True, exist_ok=True)

    t_all = time.perf_counter()

    # 1) Network probe
    probe = probe_network()
    (RAW_DIR / "network_probe.json").write_text(json.dumps(probe, indent=2, ensure_ascii=False), encoding="utf-8")
    kf_routes = probe["services"]["kenneth_french"]["fallback_order"]
    fred_routes = probe["services"]["fred"]["fallback_order"]
    print("network probe kf:", [(a["route"], a["ok"], a["seconds"]) for a in probe["services"]["kenneth_french"]["attempts"]])
    print("network probe fred:", [(a["route"], a["ok"], a["seconds"]) for a in probe["services"]["fred"]["attempts"]])

    # 2) Kenneth French downloads + parsing
    kf_frames = []
    kf_meta = []
    for dataset, freq, fname, unit in KF_FILES:
        url = f"{KF_BASE}/{fname}"
        dest = KF_RAW_DIR / fname
        dl = download_file(url, dest, kf_routes, force=args.force)
        df, meta = load_kf_dataset(dest, dataset, freq, unit, url)
        meta["download"] = {k: v for k, v in dl.items() if k != "path"}
        kf_frames.append(df)
        kf_meta.append(meta)
        print(f"KF {dataset} [{freq}] dates={meta['n_dates']} factors={meta['n_factors']} rows={meta['n_rows']} valid={meta['n_valid']} range={meta['first_date']}..{meta['last_date']} route={dl['route']}")

    kf_all = pl.concat(kf_frames, how="vertical").sort(["dataset", "freq", "date", "factor"])
    write_parquet(kf_all, KF_PARQUET)
    print(f"wrote {KF_PARQUET} rows={kf_all.height} bytes={KF_PARQUET.stat().st_size}")

    # 3) FRED downloads + parsing
    fred_records = []
    fred_manifest = []
    for category, sid in FRED_SERIES:
        url = FRED_CSV.format(sid=sid)
        dest = FRED_RAW_DIR / f"{sid}.csv"
        entry = {"series_id": sid, "category": category, "url": url, "status": "ok",
                 "rows": 0, "valid_values": 0, "null_values": 0,
                 "min_date": None, "max_date": None, "latest_valid_date": None}
        try:
            dl = download_file(url, dest, fred_routes, force=args.force, timeout=90.0)
            raw = dest.read_bytes()
            if raw.lstrip()[:1] == b"<":
                raise ValueError("HTML response instead of CSV")
            obs, skipped, header = parse_fred_csv(raw, sid)
            valid_dates = [d for d, v in obs if v is not None]
            entry.update(
                {
                    "rows": len(obs),
                    "valid_values": len(valid_dates),
                    "null_values": len(obs) - len(valid_dates),
                    "min_date": str(obs[0][0]),
                    "max_date": str(obs[-1][0]),
                    "latest_valid_date": str(max(valid_dates)) if valid_dates else None,
                    "skipped_lines": skipped,
                    "header": header,
                    "route": dl["route"],
                }
            )
            for dt, val in obs:
                fred_records.append(
                    {
                        "series_id": sid,
                        "category": category,
                        "date": dt,
                        "value": val,
                        "source": url,
                    }
                )
            print(f"FRED {sid:20s} rows={entry['rows']:6d} valid={entry['valid_values']:6d} range={entry['min_date']}..{entry['max_date']} latest={entry['latest_valid_date']} route={dl['route']}")
        except urllib.error.HTTPError as exc:
            entry.update({"status": "failed_http", "http_code": exc.code, "error": f"HTTP {exc.code}"})
            print(f"FRED {sid:20s} FAILED HTTP {exc.code}")
        except Exception as exc:  # noqa: BLE001
            entry.update({"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
            print(f"FRED {sid:20s} FAILED {type(exc).__name__}: {exc}")
        fred_manifest.append(entry)

    (RAW_DIR / "fred_fetch_manifest.json").write_text(
        json.dumps(fred_manifest, indent=2, ensure_ascii=False, default=json_default), encoding="utf-8"
    )

    if not fred_records:
        raise RuntimeError("no FRED series fetched")

    fred_all = pl.DataFrame(
        fred_records,
        schema={
            "series_id": pl.Utf8,
            "category": pl.Utf8,
            "date": pl.Date,
            "value": pl.Float64,
            "source": pl.Utf8,
        },
        orient="row",
    ).sort(["category", "series_id", "date"])
    write_parquet(fred_all, FRED_PARQUET)
    print(f"wrote {FRED_PARQUET} rows={fred_all.height} series={fred_all['series_id'].n_unique()} bytes={FRED_PARQUET.stat().st_size}")

    fetch_seconds = round(time.perf_counter() - t_all, 3)

    # 4) Validation
    if args.skip_validate:
        print(f"fetch_seconds={fetch_seconds} validation skipped")
        return 0

    validation = validate_outputs(kf_meta, fred_manifest)
    validation["fetch_seconds"] = fetch_seconds
    (RAW_DIR / "validation.json").write_text(
        json.dumps(validation, indent=2, ensure_ascii=False, default=json_default), encoding="utf-8"
    )

    print("\n=== DUCKDB VALIDATION ===")
    kf_o = validation["kf_factors"]["overall"]
    print(f"kf rows={kf_o['rows']} datasets={kf_o['datasets']} factors={kf_o['factors']} range={kf_o['min_date']}..{kf_o['max_date']} valid={kf_o['valid_values']} null={kf_o['null_values']} bytes={validation['kf_factors']['bytes']}")
    for r in validation["kf_factors"]["by_dataset_freq"]:
        print(f"  {r['dataset']:32s} {r['freq']:7s} rows={r['rows']:6d} factors={r['factors']:2d} dates={r['dates']:5d} range={r['min_date']}..{r['max_date']} valid={r['valid_values']:6d} null={r['null_values']:5d} latest_valid={r['latest_valid_date']} min={r['min_value']} max={r['max_value']}")
    fr_o = validation["fred_macro"]["overall"]
    ok_ids = [m["series_id"] for m in fred_manifest if m["status"] == "ok"]
    bad_ids = [(m["series_id"], m.get("http_code"), m.get("error")) for m in fred_manifest if m["status"] != "ok"]
    print(f"fred rows={fr_o['rows']} series={fr_o['series']} ok={len(ok_ids)} failed={len(bad_ids)} range={fr_o['min_date']}..{fr_o['max_date']} latest_valid={fr_o['latest_valid_date']} valid={fr_o['valid_values']} null={fr_o['null_values']} bytes={validation['fred_macro']['bytes']}")
    print(f"fred failed/disabled: {bad_ids}")
    for r in validation["fred_macro"]["by_series"]:
        print(f"  {r['series_id']:20s} {r['category']:38s} rows={r['rows']:6d} valid={r['valid_values']:6d} range={r['min_date']}..{r['max_date']} latest={r['latest_valid_date']} last={r['latest_value']}")
    cx = validation["osap_crosscheck"]
    print(f"crosscheck overlap_months={cx['overlap_months']} range={cx['first_month']}..{cx['last_month']} osap_rows={cx['osap_rows_in_overlap']} osap_overall={cx['osap_overall']}")
    print(f"crosscheck corr osap_avg~MktRF={cx['corr_osap_avg_mkt_rf']:.4f} SMB={cx['corr_osap_avg_smb']:.4f} HML={cx['corr_osap_avg_hml']:.4f} Mom={cx['corr_osap_avg_mom']:.4f} osap_median~Mom={cx['corr_osap_median_mom']:.4f}")
    print(f"fetch_seconds={fetch_seconds} duckdb_seconds={validation['duckdb_seconds']} crosscheck_seconds={validation['duckdb_crosscheck_seconds']} total_seconds={round(time.perf_counter() - t_all, 3)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

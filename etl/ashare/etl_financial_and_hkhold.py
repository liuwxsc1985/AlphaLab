#!/usr/bin/env python3
"""Read-only ETL for Tushare financial statements, HK-hold, index_daily and macro.

Inputs are never modified. Outputs under <data_root>/:
  - financial/{income,balancesheet,cashflow,fina_indicator}.parquet (Zstd)
  - extra/hk_hold.parquet (Zstd, strict SH/SZ A-share only)
  - reference/tushare_index_daily/*.parquet (verbatim copies, isolated)
  - reference/macro/*.parquet (verbatim copies, isolated)
and a health report at <results_dir>/reports/financial_hkhold_health_report.md.
"""

from __future__ import annotations

import datetime as dt
import gc
import re
import shutil
import time
from pathlib import Path
from typing import Any

import polars as pl

from alphalab.config import check_disk_guard, load_research_config

FIN_SOURCES: dict[str, str] = {
    "income": "income",
    "balancesheet": "balancesheet",
    "cashflow": "cashflow",
    "fina_indicator": "fina_indicator",
}

FIN_STRING_COLS: dict[str, set[str]] = {
    "income": {
        "ts_code", "ann_date", "f_ann_date", "end_date",
        "report_type", "comp_type", "end_type", "update_flag",
    },
    "balancesheet": {
        "ts_code", "ann_date", "f_ann_date", "end_date",
        "report_type", "comp_type", "end_type", "update_flag",
    },
    "cashflow": {
        "ts_code", "ann_date", "f_ann_date", "end_date",
        "report_type", "comp_type", "end_type", "update_flag",
    },
    "fina_indicator": {"ts_code", "ann_date", "end_date"},
}

STATEMENT_TABLES = {"income", "balancesheet", "cashflow"}
HK_HOLD_DEFAULT_DIR = "hk_hold"
INDEX_DAILY_DEFAULT_DIR = "index_daily"
MACRO_DEFAULT_DIR = "macro"

# SH60xxxx / SH688xxx / SH689xxx / SZ00xxxx / SZ30xxxx only.
A_SHARE_REGEX = r"^(?:60\d{4}|688\d{3}|689\d{3})\.SH$|^(?:00\d{4}|30\d{4})\.SZ$"
HK_5DIGIT_REGEX = r"^\d{5}\.HK$"


def ts_code_to_symbol(ts_code: str) -> str:
    """Convert Tushare ts_code (600519.SH) to AlphaLab symbol (SH600519)."""
    code = str(ts_code).strip()
    parts = code.split(".")
    if len(parts) != 2 or not parts[0] or not parts[1]:
        return code
    return f"{parts[1].upper()}{parts[0]}"


def symbol_expr(col_name: str = "ts_code") -> pl.Expr:
    """Vectorized Tushare ts_code -> symbol expression (SH600519 / SZ000001 / BJ430017)."""
    c = pl.col(col_name).cast(pl.String)
    return (c.str.slice(-2).str.to_uppercase() + c.str.slice(0, 6)).alias("symbol")


def is_a_share_ts_code(ts_code: str) -> bool:
    return re.match(A_SHARE_REGEX, str(ts_code).strip()) is not None


def a_share_mask() -> pl.Expr:
    code = pl.col("ts_code").cast(pl.String)
    return (
        code.str.contains(r"^(?:60\d{4}|688\d{3}|689\d{3})\.SH$")
        | code.str.contains(r"^(?:00\d{4}|30\d{4})\.SZ$")
    ).fill_null(False)


def filter_hk_hold_a_share(df: pl.DataFrame) -> pl.DataFrame:
    """Keep only strict SH/SZ A-share rows; drop HK, BJ, ETF, B-share and invalid rows."""
    return df.filter(a_share_mask())


def dedupe_exact(df: pl.DataFrame) -> pl.DataFrame:
    """Remove only fully identical rows; distinct correction/version rows are preserved."""
    return df.unique(maintain_order=True)


def filter_report_type_one(df: pl.DataFrame) -> pl.DataFrame:
    if "report_type" not in df.columns:
        return df
    return df.filter(pl.col("report_type").cast(pl.String) == "1")


def _parse_date(name: str) -> pl.Expr:
    return pl.col(name).cast(pl.String).str.to_date("%Y%m%d", strict=True).alias(name)


def clean_financial_frame(df: pl.DataFrame, *, statement_meta: bool = True) -> pl.DataFrame:
    """Apply report-type filter (statement tables), exact dedupe, symbol/date/PIT normalization.

    Exact duplicate rows are dropped; rows differing in any field (including ann_date,
    f_ann_date or update_flag) are all retained as separate versions.
    """
    work = filter_report_type_one(df) if statement_meta else df
    work = dedupe_exact(work)

    exprs: list[pl.Expr] = []
    if "ann_date" in work.columns:
        exprs.append(_parse_date("ann_date"))
    if "f_ann_date" in work.columns:
        exprs.append(_parse_date("f_ann_date"))
    else:
        exprs.append(pl.lit(None, dtype=pl.Date).alias("f_ann_date"))
    if "end_date" in work.columns:
        exprs.append(_parse_date("end_date"))
    if "update_flag" in work.columns:
        exprs.append(pl.col("update_flag").cast(pl.String).alias("update_flag"))
    else:
        exprs.append(pl.lit(None, dtype=pl.String).alias("update_flag"))
    work = work.with_columns(exprs)
    work = work.with_columns(
        [
            symbol_expr("ts_code"),
            pl.coalesce([pl.col("f_ann_date"), pl.col("ann_date")]).alias("effective_ann_date"),
        ]
    ).drop("ts_code")

    head = ["symbol", "ann_date", "f_ann_date", "end_date", "effective_ann_date"]
    for meta_col in ("report_type", "comp_type", "end_type"):
        if meta_col in work.columns:
            head.append(meta_col)
    head.append("update_flag")
    handled = set(head) | {"symbol"}
    value_cols = [c for c in work.columns if c not in handled]
    return work.select(head + value_cols)


def resolve_source_dir(ts_root: Path, cfg: dict[str, Any], key: str, default_name: str) -> Path:
    raw = Path(cfg.get("sources", {}).get(key, default_name))
    return raw if raw.is_absolute() else ts_root / raw


def read_parquet_dir(path: Path, string_cols: set[str]) -> tuple[pl.DataFrame, dict[str, int]]:
    files = sorted(path.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files under {path}")
    columns: list[str] | None = None
    frames: list[pl.DataFrame] = []
    empty_files = 0
    for f in files:
        df = pl.read_parquet(f)
        if df.height == 0:
            empty_files += 1
            continue
        if columns is None:
            columns = list(df.columns)
        target = {c: (pl.String if c in string_cols else pl.Float64) for c in columns}
        exprs: list[pl.Expr] = []
        schema = df.schema
        for c, dtype in target.items():
            if c not in schema:
                exprs.append(pl.lit(None, dtype=dtype).alias(c))
            elif schema[c] != dtype:
                exprs.append(pl.col(c).cast(dtype))
            else:
                exprs.append(pl.col(c))
        frames.append(df.select(exprs))
    if not frames:
        raise RuntimeError(f"All parquet files under {path} are empty")
    merged = pl.concat(frames, how="vertical")
    del frames
    return merged, {
        "files": len(files),
        "nonempty_files": len(files) - empty_files,
        "empty_files": empty_files,
    }


def value_counts_dict(df: pl.DataFrame, col: str, top_n: int | None = None) -> dict[str, int]:
    if col not in df.columns:
        return {}
    vc = (
        df[col]
        .cast(pl.String)
        .fill_null("<NULL>")
        .value_counts()
        .sort(["count", col], descending=[True, False])
    )
    if top_n is not None:
        vc = vc.head(top_n)
    return {str(r[col]): int(r["count"]) for r in vc.iter_rows(named=True)}


def coverage(df: pl.DataFrame, col: str) -> float:
    if df.height == 0 or col not in df.columns:
        return 0.0
    s = df[col]
    good = s.is_not_null()
    if s.dtype == pl.String:
        good = good & (s.cast(pl.String) != "")
    return float(good.sum()) / df.height


def date_range(df: pl.DataFrame, col: str) -> tuple[str | None, str | None]:
    if df.height == 0 or col not in df.columns:
        return (None, None)
    s = df[col].drop_nulls()
    if s.len() == 0:
        return (None, None)
    lo, hi = s.min(), s.max()
    return (lo.isoformat() if hasattr(lo, "isoformat") else str(lo), hi.isoformat() if hasattr(hi, "isoformat") else str(hi))


def compute_version_stats(df: pl.DataFrame) -> dict[str, int]:
    if df.height == 0:
        return {
            "end_date_groups": 0,
            "multi_version_groups": 0,
            "multi_version_rows": 0,
            "ann_date_variant_groups": 0,
            "f_ann_date_variant_groups": 0,
            "update_flag_variant_groups": 0,
            "same_ann_date_multi_groups": 0,
        }
    agg_exprs: list[pl.Expr] = [pl.len().alias("n_rows"), pl.col("ann_date").n_unique().alias("n_ann")]
    if "f_ann_date" in df.columns:
        agg_exprs.append(pl.col("f_ann_date").n_unique().alias("n_fann"))
    if "update_flag" in df.columns:
        agg_exprs.append(pl.col("update_flag").n_unique().alias("n_upd"))
    g = df.group_by(["symbol", "end_date"]).agg(agg_exprs)
    multi = g.filter(pl.col("n_rows") > 1)
    out = {
        "end_date_groups": int(g.height),
        "multi_version_groups": int(multi.height),
        "multi_version_rows": int(multi["n_rows"].sum()) if multi.height else 0,
        "ann_date_variant_groups": int(g.filter(pl.col("n_ann") > 1).height),
        "f_ann_date_variant_groups": int(g.filter(pl.col("n_fann") > 1).height) if "n_fann" in g.columns else 0,
        "update_flag_variant_groups": int(g.filter(pl.col("n_upd") > 1).height) if "n_upd" in g.columns else 0,
    }
    same_ann = df.group_by(["symbol", "end_date", "ann_date"]).agg(pl.len().alias("n_rows"))
    out["same_ann_date_multi_groups"] = int(same_ann.filter(pl.col("n_rows") > 1).height)
    return out


def build_hk_hold(
    src_dir: Path,
    out_path: Path,
) -> dict[str, Any]:
    files = sorted(src_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files under {src_dir}")
    raw = pl.concat([pl.read_parquet(f) for f in files], how="vertical_relaxed")
    raw_rows = int(raw.height)
    raw_codes = int(raw["ts_code"].n_unique())
    raw_date = date_range(raw, "trade_date")

    code = pl.col("ts_code").cast(pl.String)
    hk_mask = code.str.contains(HK_5DIGIT_REGEX).fill_null(False)
    bj_mask = code.str.ends_with(".BJ").fill_null(False)
    a_mask = a_share_mask()
    a_pre = raw.filter(a_mask)
    hk_pre = raw.filter(hk_mask)
    bj_pre = raw.filter(bj_mask)
    other_pre = raw.filter(~a_mask & ~hk_mask & ~bj_mask)

    a_dedup = dedupe_exact(a_pre)
    duplicates_removed = int(a_pre.height - a_dedup.height)
    out = (
        a_dedup.with_columns(
            [
                _parse_date("trade_date").alias("date"),
                symbol_expr("ts_code"),
            ]
        )
        .select(["date", "symbol", "ts_code", "name", "vol", "ratio", "exchange"])
        .sort(["symbol", "date"])
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(out_path, compression="zstd")

    return {
        "files": len(files),
        "raw_rows": raw_rows,
        "raw_unique_codes": raw_codes,
        "raw_date_range": raw_date,
        "a_rows_pre_dedup": int(a_pre.height),
        "a_unique_codes_pre_dedup": int(a_pre["ts_code"].n_unique()),
        "hk_rows_removed": int(hk_pre.height),
        "hk_unique_codes_removed": int(hk_pre["ts_code"].n_unique()),
        "bj_rows_removed": int(bj_pre.height),
        "other_invalid_rows_removed": int(other_pre.height),
        "other_invalid_unique_codes_removed": int(other_pre["ts_code"].n_unique()),
        "other_invalid_examples": sorted(other_pre["ts_code"].unique().to_list())[:5],
        "exact_duplicates_removed": duplicates_removed,
        "retained_rows": int(out.height),
        "retained_unique_symbols": int(out["symbol"].n_unique()) if out.height else 0,
        "retained_date_range": (out["date"].min().isoformat() if out.height else None, out["date"].max().isoformat() if out.height else None),
        "size_bytes": out_path.stat().st_size,
        "columns": out.columns,
    }


def copy_reference_source(
    src_dir: Path,
    dst_dir: Path,
    *,
    require_ts_code: bool,
) -> dict[str, Any]:
    files = sorted(src_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files under {src_dir}")
    columns_ref: list[str] | None = None
    rows = 0
    date_lo: str | None = None
    date_hi: str | None = None
    ts_codes: set[str] = set()
    for f in files:
        df = pl.read_parquet(f)
        if columns_ref is None:
            columns_ref = list(df.columns)
        elif list(df.columns) != columns_ref:
            raise ValueError(f"Inconsistent schema in {f}: {df.columns} != {columns_ref}")
        if "trade_date" not in df.columns:
            raise ValueError(f"Missing trade_date in {f}")
        if df.height:
            td = df["trade_date"].cast(pl.String)
            if td.str.contains(r"^\d{8}$").fill_null(False).sum() != df.height:
                raise ValueError(f"Malformed trade_date in {f}")
            lo, hi = td.min(), td.max()
            date_lo = lo if date_lo is None or lo < date_lo else date_lo
            date_hi = hi if date_hi is None or hi > date_hi else date_hi
        if require_ts_code:
            if "ts_code" not in df.columns:
                raise ValueError(f"Missing ts_code in {f}")
            bad = ~df["ts_code"].cast(pl.String).str.contains(r"^\d{6}\.(SH|SZ)$").fill_null(False)
            if bad.sum() > 0:
                raise ValueError(f"Malformed ts_code in {f}")
            ts_codes.update(df["ts_code"].drop_nulls().unique().to_list())
        rows += int(df.height)
    dst_dir.mkdir(parents=True, exist_ok=True)
    total_bytes = 0
    for f in files:
        target = dst_dir / f.name
        if target.resolve() != f.resolve():
            shutil.copy2(f, target)
        total_bytes += target.stat().st_size
    return {
        "files": len(files),
        "rows": rows,
        "date_range": (date_lo, date_hi),
        "columns": columns_ref or [],
        "ts_codes": sorted(ts_codes),
        "size_bytes": total_bytes,
    }


def _fmt_pct(v: float | None) -> str:
    return "N/A" if v is None else f"{v * 100:.2f}%"


def _fmt_bytes(n: int) -> str:
    if n >= 1024**3:
        return f"{n / 1024**3:.2f} GB"
    if n >= 1024**2:
        return f"{n / 1024**2:.2f} MB"
    return f"{n / 1024:.1f} KB"


def build_report(
    *,
    cfg: dict[str, Any],
    disk_start: dict[str, float],
    disk_final: dict[str, float],
    ts_root: Path,
    data_root: Path,
    fin_stats: dict[str, dict[str, Any]],
    hk_stats: dict[str, Any],
    index_stats: dict[str, Any],
    macro_stats: dict[str, Any],
    elapsed: float,
) -> str:
    lines: list[str] = [
        "# Financial / HK-Hold / Reference ETL Health Report",
        "",
        f"- Generated: {dt.datetime.now().isoformat(timespec='seconds')}",
        f"- Source root: `{ts_root}`",
        f"- Data root: `{data_root}`",
        f"- Elapsed: {elapsed:.1f}s",
        f"- Disk guard (start): `{disk_start}`",
        f"- Disk guard (final): `{disk_final}`",
        "",
        "## 1. Financial statements (PIT-safe, exact dedupe only)",
        "",
        "| Table | Raw rows | Output rows | Cols | Size | report_type filter | Exact dups removed | ann_date range | end_date range |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for name, s in fin_stats.items():
        lines.append(
            f"| {name} | {s['raw_rows']:,} | {s['output_rows']:,} | {s['columns']} | {_fmt_bytes(s['size_bytes'])} | "
            f"{s['report_type_filtered_rows']:,} | {s['exact_duplicates_removed']:,} | "
            f"{s['ann_date_range'][0]}..{s['ann_date_range'][1]} | {s['end_date_range'][0]}..{s['end_date_range'][1]} |"
        )
    lines += ["", "### Per-table details", ""]
    for name, s in fin_stats.items():
        lines += [
            f"#### `{name}.parquet`",
            f"- Source files: {s['files']} (nonempty {s['nonempty_files']}, empty {s['empty_files']})",
            f"- Rows: raw {s['raw_rows']:,} -> after report_type filter {s['after_report_type_rows']:,} -> after exact dedupe {s['output_rows']:,}",
            f"- Columns: {s['columns']}; output: `{s['out_path']}`; size {_fmt_bytes(s['size_bytes'])}",
            f"- `report_type` distribution (raw): {s['report_type_dist']}",
        ]
        if s.get("comp_type_dist"):
            lines.append(f"- `comp_type` distribution (raw): {s['comp_type_dist']}")
        lines += [
            f"- Date ranges: ann_date {s['ann_date_range'][0]}..{s['ann_date_range'][1]}, "
            f"f_ann_date {s['f_ann_date_range'][0]}..{s['f_ann_date_range'][1]}, "
            f"end_date {s['end_date_range'][0]}..{s['end_date_range'][1]}, "
            f"effective_ann_date {s['effective_ann_date_range'][0]}..{s['effective_ann_date_range'][1]}",
            f"- Coverage: ann_date {_fmt_pct(s['coverage']['ann_date'])}, "
            f"f_ann_date {_fmt_pct(s['coverage']['f_ann_date'])} "
            f"({'source column present' if s['source_has_f_ann_date'] else 'source column absent'} ), "
            f"update_flag {_fmt_pct(s['coverage']['update_flag'])} "
            f"({'source column present' if s['source_has_update_flag'] else 'source column absent'})",
            f"- Version groups by `(symbol, end_date)`: {s['version']['end_date_groups']:,} groups; "
            f"multi-row/version groups {s['version']['multi_version_groups']:,} "
            f"(rows {s['version']['multi_version_rows']:,}); "
            f"ann_date-variant {s['version']['ann_date_variant_groups']:,}; "
            f"f_ann_date-variant {s['version']['f_ann_date_variant_groups']:,}; "
            f"update_flag-variant {s['version']['update_flag_variant_groups']:,}; "
            f"same ann_date multi-row groups {s['version']['same_ann_date_multi_groups']:,}",
        ]
        if name == "fina_indicator":
            lines.append(
                "- PIT caveat: source `fina_indicator` has no `f_ann_date` or `update_flag`; "
                "`effective_ann_date` therefore equals `ann_date`. Distinct payloads sharing the same "
                "(symbol, end_date, ann_date) cannot be ordered by publication version and are retained as-is."
            )
        else:
            lines.append(
                "- PIT rule: `effective_ann_date = coalesce(f_ann_date, ann_date)`; all rows differing in "
                "ann_date/f_ann_date/update_flag or payload are retained. Downstream consumers must resolve "
                "multiple versions per effective_ann_date explicitly (no silent final-value overwrite)."
            )
        lines.append("")

    lines += [
        "## 2. HK-hold (strict SH/SZ A-share filter)",
        "",
        f"- Source: `{HK_HOLD_DEFAULT_DIR}`, files {hk_stats['files']}",
        f"- Raw rows {hk_stats['raw_rows']:,} (unique ts_code {hk_stats['raw_unique_codes']:,}), "
        f"date range {hk_stats['raw_date_range'][0]}..{hk_stats['raw_date_range'][1]}",
        f"- SH/SZ A-share rows before dedupe {hk_stats['a_rows_pre_dedup']:,} "
        f"(unique ts_code {hk_stats['a_unique_codes_pre_dedup']:,})",
        f"- Exact duplicate rows removed {hk_stats['exact_duplicates_removed']:,}",
        f"- Removed HK 5-digit rows {hk_stats['hk_rows_removed']:,} "
        f"(unique HK codes {hk_stats['hk_unique_codes_removed']:,})",
        f"- Removed BJ rows {hk_stats['bj_rows_removed']:,}; other invalid rows "
        f"{hk_stats['other_invalid_rows_removed']:,} "
        f"(unique codes {hk_stats['other_invalid_unique_codes_removed']:,}; examples {hk_stats['other_invalid_examples']})",
        f"- Retained rows {hk_stats['retained_rows']:,} (unique symbols {hk_stats['retained_unique_symbols']:,}), "
        f"date range {hk_stats['retained_date_range'][0]}..{hk_stats['retained_date_range'][1]}",
        f"- Output: `{data_root / 'extra' / 'hk_hold.parquet'}`; columns {hk_stats['columns']}; "
        f"size {_fmt_bytes(hk_stats['size_bytes'])}",
        "",
        "## 3. Reference copies (isolated, verbatim Parquet files)",
        "",
        f"- `reference/tushare_index_daily/`: {index_stats['files']} files, {index_stats['rows']:,} rows, "
        f"date range {index_stats['date_range'][0]}..{index_stats['date_range'][1]}, "
        f"ts_codes {index_stats['ts_codes']}, columns {index_stats['columns']}, size {_fmt_bytes(index_stats['size_bytes'])}",
        f"- `reference/macro/`: {macro_stats['files']} files, {macro_stats['rows']:,} rows, "
        f"date range {macro_stats['date_range'][0]}..{macro_stats['date_range'][1]}, "
        f"columns {macro_stats['columns']}, size {_fmt_bytes(macro_stats['size_bytes'])}",
        "- Existing `reference/index_daily.parquet`, `reference/security.parquet`, `reference/calendar.parquet`, "
        "`reference/market_status/` and all existing `market/`, `extra/2009-2026.parquet` files were not modified.",
        "",
        "## 4. Disk space",
        "",
        f"- Final data drive free: {disk_final.get('d_free_gb', disk_final.get('data_free_gb')):.2f} GB",
        f"- Final system/C free: {disk_final.get('c_free_gb', disk_final.get('system_free_gb'))}",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    t0 = time.perf_counter()
    cfg = load_research_config()
    disk_start = check_disk_guard(cfg, require_write_gb=3.0)
    ts_root = Path(cfg["sources"]["tushare_cache"])
    data_root = Path(cfg["paths"]["data_root"])
    results_dir = Path(cfg["paths"]["results_dir"])
    fin_dir = data_root / "financial"
    fin_dir.mkdir(parents=True, exist_ok=True)
    (data_root / "extra").mkdir(parents=True, exist_ok=True)

    print(f"ETL start | ts_root={ts_root} | data_root={data_root} | disk={disk_start}")
    fin_stats: dict[str, dict[str, Any]] = {}
    for table, default_dir in FIN_SOURCES.items():
        src = resolve_source_dir(ts_root, cfg, f"{table}_dir", default_dir)
        string_cols = FIN_STRING_COLS[table]
        is_statement = table in STATEMENT_TABLES
        print(f"[financial] reading {table}: {src}")
        raw, read_stats = read_parquet_dir(src, string_cols)
        raw_rows = int(raw.height)
        report_dist = value_counts_dict(raw, "report_type") if is_statement else {}
        comp_dist = value_counts_dict(raw, "comp_type") if is_statement else {}
        after_report = int(filter_report_type_one(raw).height) if is_statement else raw_rows
        prepared = clean_financial_frame(raw, statement_meta=is_statement)
        out_path = fin_dir / f"{table}.parquet"
        prepared.write_parquet(out_path, compression="zstd")
        version_stats = compute_version_stats(prepared)
        stats: dict[str, Any] = {
            "files": read_stats["files"],
            "nonempty_files": read_stats["nonempty_files"],
            "empty_files": read_stats["empty_files"],
            "raw_rows": raw_rows,
            "after_report_type_rows": after_report,
            "report_type_filtered_rows": raw_rows - after_report,
            "exact_duplicates_removed": after_report - int(prepared.height),
            "output_rows": int(prepared.height),
            "columns": prepared.width,
            "size_bytes": out_path.stat().st_size,
            "out_path": str(out_path),
            "report_type_dist": report_dist,
            "comp_type_dist": comp_dist,
            "ann_date_range": date_range(prepared, "ann_date"),
            "f_ann_date_range": date_range(prepared, "f_ann_date"),
            "end_date_range": date_range(prepared, "end_date"),
            "effective_ann_date_range": date_range(prepared, "effective_ann_date"),
            "source_has_f_ann_date": "f_ann_date" in string_cols,
            "source_has_update_flag": "update_flag" in string_cols,
            "coverage": {
                "ann_date": coverage(prepared, "ann_date"),
                "f_ann_date": coverage(prepared, "f_ann_date"),
                "update_flag": coverage(prepared, "update_flag"),
            },
            "version": version_stats,
        }
        fin_stats[table] = stats
        print(
            f"[financial] {table}: raw={raw_rows:,} out={prepared.height:,} "
            f"dups={stats['exact_duplicates_removed']:,} size={_fmt_bytes(stats['size_bytes'])}"
        )
        del raw, prepared
        gc.collect()

    hk_src = resolve_source_dir(ts_root, cfg, "hk_hold_dir", HK_HOLD_DEFAULT_DIR)
    print(f"[hk_hold] reading {hk_src}")
    hk_stats = build_hk_hold(hk_src, data_root / "extra" / "hk_hold.parquet")
    print(
        f"[hk_hold] raw={hk_stats['raw_rows']:,} retained={hk_stats['retained_rows']:,} "
        f"hk_removed={hk_stats['hk_rows_removed']:,} other_removed={hk_stats['other_invalid_rows_removed']:,}"
    )

    idx_src = resolve_source_dir(ts_root, cfg, "index_daily_dir", INDEX_DAILY_DEFAULT_DIR)
    macro_src = resolve_source_dir(ts_root, cfg, "macro_dir", MACRO_DEFAULT_DIR)
    print(f"[reference] copying {idx_src} and {macro_src}")
    index_stats = copy_reference_source(
        idx_src,
        data_root / "reference" / "tushare_index_daily",
        require_ts_code=True,
    )
    macro_stats = copy_reference_source(
        macro_src,
        data_root / "reference" / "macro",
        require_ts_code=False,
    )

    disk_final = check_disk_guard(cfg, require_write_gb=0.0)
    elapsed = time.perf_counter() - t0
    report_text = build_report(
        cfg=cfg,
        disk_start=disk_start,
        disk_final=disk_final,
        ts_root=ts_root,
        data_root=data_root,
        fin_stats=fin_stats,
        hk_stats=hk_stats,
        index_stats=index_stats,
        macro_stats=macro_stats,
        elapsed=elapsed,
    )
    report_path = results_dir / "reports" / "financial_hkhold_health_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_text, encoding="utf-8")
    print(f"ETL DONE in {elapsed:.1f}s | report={report_path} | disk_final={disk_final}")


if __name__ == "__main__":
    main()

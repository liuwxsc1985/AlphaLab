"""DuckDB Out-of-Core PIT Financial Materializer (effective_ann_date < trade_date).

Reads raw PIT financial Parquet tables (fina_indicator, balancesheet, cashflow, income) and
aligns them strictly onto daily trading dates via DuckDB native ASOF JOIN without loading
multi-year panels into Python RAM.

Outputs compact float32 yearly Parquet files under <data_root>/pit_daily/YYYY.parquet (Zstd).
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

from alphalab.config import check_disk_guard, load_research_config

# Core PIT columns materialized into pit_daily/YYYY.parquet
PIT_TABLES: dict[str, list[str]] = {
    "fina_indicator": [
        "roe_dt", "roa", "ocf_to_debt", "ocf_to_shortdebt",
        "debt_to_assets", "grossprofit_margin", "dt_netprofit_yoy", "profit_dedt",
    ],
    "balancesheet": [
        "total_assets", "goodwill", "accounts_receiv", "notes_receiv",
        "total_hldr_eqy_exc_min_int",
    ],
    "cashflow": [
        "n_cashflow_act",
    ],
    "income": [
        "n_income_attr_p",
    ],
}


def _import_duckdb() -> Any:
    import duckdb
    return duckdb


def _rss_mb() -> float:
    try:
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)
    except Exception:
        return float("nan")


def build_pit_daily_store(
    cfg: dict[str, Any] | None = None,
    *,
    start_year: int = 2009,
    end_year: int = 2026,
    memory_limit: str = "2GB",
    threads: int = 4,
) -> dict[str, Any]:
    """Materialize strict PIT-aligned daily financial Parquet files via DuckDB ASOF JOIN."""
    t0 = time.perf_counter()
    cfg = cfg or load_research_config()
    check_disk_guard(cfg, require_write_gb=1.0)

    data_root = Path(cfg["paths"]["data_root"])
    fin_dir = data_root / "financial"
    mkt_dir = data_root / "market"
    out_dir = data_root / "pit_daily"
    out_dir.mkdir(parents=True, exist_ok=True)

    duckdb = _import_duckdb()
    con = duckdb.connect(":memory:")
    con.execute(f"SET memory_limit='{memory_limit}';")
    con.execute(f"SET threads={threads};")

    # Build deduplicated PIT views (latest end_date wins when multiple reports publish on same effective_ann_date)
    for tbl, cols in PIT_TABLES.items():
        fp = (fin_dir / f"{tbl}.parquet").as_posix()
        col_casts = ", ".join([f"CAST({c} AS FLOAT) AS {c}" for c in cols])
        con.execute(
            f"""
            CREATE TEMP TABLE pit_{tbl} AS
            SELECT symbol, CAST(effective_ann_date AS DATE) AS ann_date, {col_casts}
            FROM (
                SELECT
                    symbol,
                    effective_ann_date,
                    end_date,
                    {', '.join(cols)},
                    ROW_NUMBER() OVER (
                        PARTITION BY symbol, effective_ann_date
                        ORDER BY end_date DESC
                    ) AS rn
                FROM read_parquet('{fp}')
                WHERE effective_ann_date IS NOT NULL
            )
            WHERE rn = 1
            ORDER BY symbol, ann_date;
            """
        )

    total_rows = 0
    total_mb = 0.0
    total_violations = 0

    for y in range(start_year, end_year + 1):
        mp = mkt_dir / f"{y}.parquet"
        if not mp.exists():
            continue
        mp_posix = mp.as_posix()
        out_fp = out_dir / f"{y}.parquet"
        out_posix = out_fp.as_posix()

        # Build strict ASOF JOIN query: m.date > t.ann_date (strict inequality guarantees ZERO lookahead!)
        select_parts = ["m.date", "m.symbol"]
        join_parts = []
        viol_checks = []
        for idx, (tbl, cols) in enumerate(PIT_TABLES.items()):
            alias = f"t{idx}"
            for c in cols:
                select_parts.append(f"{alias}.{c}")
            join_parts.append(
                f"ASOF LEFT JOIN pit_{tbl} AS {alias} "
                f"ON m.symbol = {alias}.symbol AND m.date > {alias}.ann_date"
            )
            viol_checks.append(f"({alias}.ann_date IS NOT NULL AND {alias}.ann_date >= m.date)")

        # Verify zero PIT violations on this year
        v_cnt = con.execute(
            f"""
            SELECT COUNT(*)
            FROM (SELECT CAST(date AS DATE) AS date, symbol FROM read_parquet('{mp_posix}')) AS m
            {' '.join(join_parts)}
            WHERE {' OR '.join(viol_checks)}
            """
        ).fetchone()[0]
        total_violations += int(v_cnt)
        if v_cnt != 0:
            raise RuntimeError(f"PIT violation in year {y}: {v_cnt} rows have ann_date >= trade_date!")

        # Write compact Zstd float32 Parquet directly from DuckDB (out-of-core)
        con.execute(
            f"""
            COPY (
                SELECT {', '.join(select_parts)}
                FROM (
                    SELECT CAST(date AS DATE) AS date, symbol
                    FROM read_parquet('{mp_posix}')
                ) AS m
                {' '.join(join_parts)}
                ORDER BY m.date, m.symbol
            ) TO '{out_posix}' (FORMAT PARQUET, COMPRESSION ZSTD);
            """
        )
        n_rows = con.execute(f"SELECT COUNT(*) FROM read_parquet('{out_posix}')").fetchone()[0]
        mb = out_fp.stat().st_size / (1024.0 * 1024.0)
        total_rows += int(n_rows)
        total_mb += mb

    con.close()
    elapsed = time.perf_counter() - t0
    print(
        f"[DUCKDB PIT-BUILD] Done in {elapsed:.1f}s | years={start_year}..{end_year} | "
        f"rows={total_rows:,} | size={total_mb:.1f} MB | pit_violations={total_violations} | RSS={_rss_mb():.0f} MB"
    )
    return {
        "elapsed_s": round(elapsed, 2),
        "total_rows": total_rows,
        "total_mb": round(total_mb, 2),
        "pit_violations": total_violations,
        "out_dir": str(out_dir),
    }

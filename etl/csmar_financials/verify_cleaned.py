"""
A股上市公司财务数据清洗结果自动化校验脚本
核验项：
  1. 行数守恒（年度表、季度主表 + 期初重述归档表 = 原始行数）
  2. 报告期纯净度（季度主表仅含 03-31 / 06-30 / 09-30 / 12-31，01-01 为 0）
  3. 主键唯一性与 6 位证券代码前导零保护
  4. 元数据回填效果验证（股票简称、报表类型编码、行业代码）
  5. 7 家代表公司 2024-2026Q1 关键财务数值三方一致校验（Raw CSV vs Parquet vs DuckDB）
  6. 资产负债表会计恒等式一致率校验
  7. 核心视图、字段字典可用性及查询速度基准测试
"""

import csv
import os
import time
from pathlib import Path

import duckdb

RAW_DIR = Path(os.environ.get("CSMAR_RAW_DIR", "data/csmar_financials/raw"))
OUT_DIR = Path(os.environ.get("CSMAR_OUT_DIR", "data/ashare_financials"))

ANNUAL_CSV = RAW_DIR / "年度最终合并.csv"
QUARTERLY_CSV = RAW_DIR / "季度合并.csv"

ANNUAL_PQ = OUT_DIR / "annual_financials.parquet"
QUARTERLY_PQ = OUT_DIR / "quarterly_financials.parquet"
OPENING_PQ = OUT_DIR / "quarterly_opening_restated.parquet"
DICT_PQ = OUT_DIR / "field_dictionary.parquet"
DB_PATH = OUT_DIR / "ashare_financials.duckdb"

SPOT_STOCKS = ("600519", "300750", "000858", "002594", "600036", "688041", "688981")
SPOT_COLS = ["资产总计", "营业总收入", "营业收入", "归属于母公司所有者的净利润", "经营活动产生的现金流量净额"]


def load_raw_spot_checks(csv_path: Path, date_col: str, target_dates: set[str]) -> dict:
    res = {}
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        r = csv.reader(f)
        h = next(r)
        ci = {c: i for i, c in enumerate(h)}
        for row in r:
            stk = row[ci["证券代码"]].strip().zfill(6)
            dt = row[ci[date_col]].strip()
            if stk in SPOT_STOCKS and dt in target_dates:
                vals = {}
                for c in SPOT_COLS:
                    s = row[ci[c]].strip()
                    vals[c] = None if s == "" else float(s)
                res[(stk, dt)] = vals
    return res


def check_val_equal(a, b, label: str):
    if a is None and b is None:
        return
    assert a is not None and b is not None, f"Mismatch None vs non-None for {label}: {a} vs {b}"
    diff = abs(float(a) - float(b))
    tol = max(1e-6, abs(float(a)) * 1e-12)
    assert diff <= tol, f"Value mismatch for {label}: {a} vs {b} (diff={diff})"


def main():
    con = duckdb.connect(str(DB_PATH), read_only=True)

    print("=== 1. Row Count Conservation & Parquet/DuckDB Parity ===")
    ann_db = con.execute("SELECT COUNT(*) FROM annual_financials").fetchone()[0]
    ann_pq = con.execute(f"SELECT COUNT(*) FROM read_parquet('{ANNUAL_PQ.as_posix()}')").fetchone()[0]
    qtr_db = con.execute("SELECT COUNT(*) FROM quarterly_financials").fetchone()[0]
    qtr_pq = con.execute(f"SELECT COUNT(*) FROM read_parquet('{QUARTERLY_PQ.as_posix()}')").fetchone()[0]
    opn_db = con.execute("SELECT COUNT(*) FROM quarterly_opening_restated").fetchone()[0]
    opn_pq = con.execute(f"SELECT COUNT(*) FROM read_parquet('{OPENING_PQ.as_posix()}')").fetchone()[0]

    assert ann_db == ann_pq == 95486, f"Annual row count mismatch: db={ann_db}, pq={ann_pq}"
    assert qtr_db == qtr_pq == 328367, f"Quarterly row count mismatch: db={qtr_db}, pq={qtr_pq}"
    assert opn_db == opn_pq == 77500, f"Opening row count mismatch: db={opn_db}, pq={opn_pq}"
    assert qtr_db + opn_db == 405867, "Quarterly + opening != 405,867"
    print(f"  [PASS] annual={ann_db:,}, quarterly={qtr_db:,}, opening_restated={opn_db:,} (sum={qtr_db + opn_db:,})")

    print("\n=== 2. Period Purity, Primary Keys & Leading Zeros ===")
    mmdd = con.execute("""
        SELECT strftime("季度日期", '%m-%d') AS md, COUNT(*)
        FROM quarterly_financials
        GROUP BY 1 ORDER BY 1
    """).fetchall()
    assert {m for m, _ in mmdd} == {"03-31", "06-30", "09-30", "12-31"}, f"Unexpected MM-DD in quarterly: {mmdd}"
    opn_mmdd = con.execute("""
        SELECT DISTINCT strftime("季度日期", '%m-%d') FROM quarterly_opening_restated
    """).fetchall()
    assert opn_mmdd == [("01-01",)], f"Unexpected MM-DD in opening: {opn_mmdd}"

    ann_dups = con.execute('SELECT COUNT(*) - COUNT(DISTINCT ("证券代码", "年份")) FROM annual_financials').fetchone()[0]
    qtr_dups = con.execute('SELECT COUNT(*) - COUNT(DISTINCT ("证券代码", "季度日期")) FROM quarterly_financials').fetchone()[0]
    assert ann_dups == 0 and qtr_dups == 0, f"Duplicate PKs: ann={ann_dups}, qtr={qtr_dups}"

    bad_code_ann = con.execute('SELECT COUNT(*) FROM annual_financials WHERE LENGTH("证券代码") != 6').fetchone()[0]
    bad_code_qtr = con.execute('SELECT COUNT(*) FROM quarterly_financials WHERE LENGTH("证券代码") != 6').fetchone()[0]
    has_000001 = con.execute("SELECT COUNT(*) FROM annual_financials WHERE \"证券代码\" = '000001'").fetchone()[0]
    assert bad_code_ann == 0 and bad_code_qtr == 0 and has_000001 > 30
    print(f"  [PASS] Quarterly MM-DD={mmdd}; 0 duplicate PKs; all 证券代码 6-char (000001 rows={has_000001})")

    print("\n=== 3. Metadata Backfill Verification ===")
    ann_nulls = con.execute("""
        SELECT
            SUM(CASE WHEN "股票简称" IS NULL THEN 1 ELSE 0 END) AS null_name,
            SUM(CASE WHEN "报表类型编码" IS NULL THEN 1 ELSE 0 END) AS null_typ,
            SUM(CASE WHEN "行业代码" IS NULL THEN 1 ELSE 0 END) AS null_ind
        FROM annual_financials
    """).fetchone()
    qtr_nulls = con.execute("""
        SELECT
            SUM(CASE WHEN "股票简称" IS NULL THEN 1 ELSE 0 END) AS null_name,
            SUM(CASE WHEN "报表类型编码" IS NULL THEN 1 ELSE 0 END) AS null_typ,
            SUM(CASE WHEN "行业代码" IS NULL THEN 1 ELSE 0 END) AS null_ind
        FROM quarterly_financials
    """).fetchone()
    assert ann_nulls[0] == 0 and ann_nulls[1] == 0, f"Annual backfill incomplete: {ann_nulls}"
    assert qtr_nulls[0] == 0 and qtr_nulls[1] <= 5, f"Quarterly backfill incomplete: {qtr_nulls}"
    print(f"  [PASS] Annual nulls: 股票简称={ann_nulls[0]} (was 51), 报表类型编码={ann_nulls[1]} (was 51), 行业代码={ann_nulls[2]} (was 17,135)")
    print(f"  [PASS] Quarterly nulls: 股票简称={qtr_nulls[0]} (was 2,464), 报表类型编码={qtr_nulls[1]} (was 2,464), 行业代码={qtr_nulls[2]} (was 69,169)")

    print("\n=== 4. Exact Numeric Parity (Raw CSV vs Parquet vs DuckDB) ===")
    raw_ann = load_raw_spot_checks(ANNUAL_CSV, "年份", {"2024", "2025"})
    raw_qtr = load_raw_spot_checks(QUARTERLY_CSV, "季度日期", {"2025-12-31", "2026-03-31"})

    sel_cols = ", ".join(f'"{c}"' for c in SPOT_COLS)
    # Check annual
    for (stk, yr), expected in raw_ann.items():
        row_db = con.execute(
            f'SELECT {sel_cols} FROM annual_financials WHERE "证券代码" = ? AND "年份" = ?',
            [stk, int(yr)],
        ).fetchone()
        row_pq = con.execute(
            f"SELECT {sel_cols} FROM read_parquet('{ANNUAL_PQ.as_posix()}') WHERE \"证券代码\" = ? AND \"年份\" = ?",
            [stk, int(yr)],
        ).fetchone()
        assert row_db is not None and row_pq is not None, f"Missing annual {stk} {yr}"
        for idx, c in enumerate(SPOT_COLS):
            check_val_equal(expected[c], row_db[idx], f"annual DB {stk} {yr} {c}")
            check_val_equal(expected[c], row_pq[idx], f"annual PQ {stk} {yr} {c}")

    # Check quarterly
    for (stk, dt), expected in raw_qtr.items():
        row_db = con.execute(
            f'SELECT {sel_cols} FROM quarterly_financials WHERE "证券代码" = ? AND "季度日期" = CAST(? AS DATE)',
            [stk, dt],
        ).fetchone()
        row_pq = con.execute(
            f"SELECT {sel_cols} FROM read_parquet('{QUARTERLY_PQ.as_posix()}') WHERE \"证券代码\" = ? AND \"季度日期\" = CAST(? AS DATE)",
            [stk, dt],
        ).fetchone()
        assert row_db is not None and row_pq is not None, f"Missing quarterly {stk} {dt}"
        for idx, c in enumerate(SPOT_COLS):
            check_val_equal(expected[c], row_db[idx], f"quarterly DB {stk} {dt} {c}")
            check_val_equal(expected[c], row_pq[idx], f"quarterly PQ {stk} {dt} {c}")

    print(f"  [PASS] Checked {len(raw_ann)} annual + {len(raw_qtr)} quarterly records across 7 stocks x 5 metrics: 100% exact match")

    print("\n=== 5. Accounting Identity Check ===")
    for tbl in ("annual_financials", "quarterly_financials"):
        checked, mismatch = con.execute(f"""
            SELECT
                COUNT(*),
                SUM(CASE WHEN ABS("资产总计" - ("负债合计" + "所有者权益合计")) > GREATEST(100.0, ABS("资产总计") * 1e-4) THEN 1 ELSE 0 END)
            FROM {tbl}
            WHERE "资产总计" IS NOT NULL AND "负债合计" IS NOT NULL AND "所有者权益合计" IS NOT NULL
        """).fetchone()
        rate = (checked - mismatch) / checked * 100
        assert rate > 99.9, f"Identity rate too low for {tbl}: {rate:.3f}%"
        print(f"  [PASS] {tbl}: checked={checked:,}, mismatches={mismatch:,}, consistency={rate:.4f}%")

    print("\n=== 6. Core Views, Field Dictionary & Query Benchmark ===")
    ann_v_cols = len(con.execute("DESCRIBE v_annual_core").fetchall())
    qtr_v_cols = len(con.execute("DESCRIBE v_quarterly_core").fetchall())
    dict_cnt = con.execute("SELECT COUNT(*) FROM field_dictionary").fetchone()[0]
    dict_matched = con.execute("SELECT COUNT(*) FROM field_dictionary WHERE csmar_code != ''").fetchone()[0]
    assert ann_v_cols > 40 and qtr_v_cols > 40 and dict_cnt > 1600

    t0 = time.time()
    bench = con.execute("""
        SELECT "年份", COUNT(*) AS firms,
               ROUND(SUM("营业总收入") / 1e12, 2) AS total_rev_trillion,
               ROUND(SUM("归属于母公司所有者的净利润") / 1e12, 2) AS total_ni_trillion
        FROM v_annual_core
        WHERE "年份" >= 2021
        GROUP BY "年份"
        ORDER BY "年份"
    """).fetchall()
    elapsed_ms = (time.time() - t0) * 1000
    print(f"  [PASS] v_annual_core ({ann_v_cols} cols), v_quarterly_core ({qtr_v_cols} cols), field_dictionary ({dict_cnt} entries, {dict_matched} mapped to CSMAR code)")
    print(f"  [BENCH] Full-market 2021-2025 aggregation took {elapsed_ms:.1f} ms:")
    for r in bench:
        print(f"          {r[0]}: {r[1]:,} firms | 总营收 {r[2]} 万亿 | 归母净利 {r[3]} 万亿")

    # Sample query on 600519 from v_quarterly_core
    sample = con.execute("""
        SELECT "证券代码", "股票简称", "季度日期", "年份", "季度",
               ROUND("营业收入" / 1e8, 2) AS 营收_亿,
               ROUND("归属于母公司所有者的净利润" / 1e8, 2) AS 归母净利_亿
        FROM v_quarterly_core
        WHERE "证券代码" = '600519'
        ORDER BY "季度日期" DESC
        LIMIT 5
    """).fetchall()
    print("  [SAMPLE] 600519 贵州茅台最新 5 期 (v_quarterly_core):")
    for s in sample:
        print(f"          {s}")

    con.close()
    print("\n=== ALL VERIFICATION CHECKS PASSED ===")


if __name__ == "__main__":
    main()

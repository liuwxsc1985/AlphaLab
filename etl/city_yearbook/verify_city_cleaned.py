"""
中国城市统计年鉴数据（2000-2024 地级市面板）清洗结果自动化校验脚本

核验项：
  1. 行列数守恒与 Parquet / DuckDB 完全一致（7,425×211、city_dim 297、dictionary 205）
  2. 主键 (城市代码, 年份) 零重复、6 位代码规范、年份 2000–2024 平衡面板
  3. 北上深杭蓉 5 城 × 2000/2015/2023/2024 × 7 项核心指标 原 Excel / Parquet / DuckDB 一致
  4. 线性插值表绝不篡改原始非空观测，仅在 NULL 处补值，且不对停更指标做区间外推
  5. GDP = 一产 + 二产 + 三产 与三产比重恒等式一致率复核（99.985%）
  6. v_city_core / v_city_2024_active / indicator_dictionary 可用性及 2024 GDP Top 10

运行：
    python etl/city_yearbook/verify_city_cleaned.py
    （环境变量 CITY_YEARBOOK_RAW_DIR / CITY_YEARBOOK_OUT_DIR / CITY_YEARBOOK_XLSX 见 clean_city_pipeline.py）
"""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import duckdb
import openpyxl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clean_city_pipeline import (  # noqa: E402
    CORE_INDICATORS,
    DB_PATH,
    DICT_CSV,
    DICT_PQ,
    DIM_COLS,
    DIM_PQ,
    DROP_COLS,
    LINEAR_PQ,
    OUT_DIR,
    RAW_PQ,
    XLSX_PATH,
    qident,
)

EXPECTED_ROWS = 7425
EXPECTED_COLS = 211
EXPECTED_CITIES = 297
EXPECTED_INDICATORS = 205
EXPECTED_FILLED_CELLS = 23636
EXPECTED_REPAIRED_CELLS = 1

SPOT_CITIES = ("北京市", "上海市", "深圳市", "杭州市", "成都市")
SPOT_YEARS = (2000, 2015, 2023, 2024)
SPOT_METRICS = [
    "地区生产总值(万元)",
    "地方财政一般预算内收入(万元)",
    "社会消费品零售总额(万元)",
    "年末金融机构存款余额(万元)",
    "年末金融机构各项贷款余额(万元)",
    "常住人口(万人)",
    "户籍人口(万人)",
]

POP_COLS = ["户籍人口(万人)", "常住人口(万人)"]
IDENTITY_COLS = [
    "地区生产总值(万元)",
    "第一产业增加值(万元)",
    "第二产业增加值(万元)",
    "第三产业增加值(万元)",
    "第一产业增加值占GDP比重(%)",
    "第二产业增加值占GDP比重(%)",
    "第三产业增加值占GDP比重(%)",
]


def q1(con, sql: str, params=None):
    return con.execute(sql, params or []).fetchone()[0]


def check_parquet_duckdb_parity(con, table: str, pq_path: Path):
    p = pq_path.as_posix()
    db_rows = q1(con, f"SELECT COUNT(*) FROM {table}")
    pq_rows = q1(con, f"SELECT COUNT(*) FROM read_parquet('{p}')")
    assert db_rows == pq_rows, f"{table}: row count db={db_rows} pq={pq_rows}"
    db_cols = con.execute(f"DESCRIBE {table}").fetchall()
    pq_cols = con.execute(f"DESCRIBE SELECT * FROM read_parquet('{p}')").fetchall()
    assert len(db_cols) == len(pq_cols), f"{table}: col count db={len(db_cols)} pq={len(pq_cols)}"
    assert all(a[0] == b[0] and a[1] == b[1] for a, b in zip(db_cols, pq_cols)), (
        f"{table}: schema differs between DuckDB and Parquet"
    )
    diff = q1(
        con,
        f"""
        SELECT COUNT(*) FROM (
            (SELECT * FROM {table} EXCEPT SELECT * FROM read_parquet('{p}'))
            UNION ALL
            (SELECT * FROM read_parquet('{p}') EXCEPT SELECT * FROM {table})
        )
        """,
    )
    assert diff == 0, f"{table}: {diff} rows differ between DuckDB and Parquet"
    return db_rows, len(db_cols), db_cols


def load_excel_spots(xlsx_path: Path):
    """Stream 原始数据 only and collect the 20 city-year rows for spot checks."""
    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
    try:
        ws = wb["原始数据"]
        it = ws.iter_rows(values_only=True)
        header = list(next(it))
        ci = {h: i for i, h in enumerate(header) if h is not None}
        i_year, i_city = ci["年份"], ci["城市"]
        metric_idx = {c: ci[c] for c in SPOT_METRICS}
        records = {}
        for row in it:
            if row is None or row[i_year] is None or row[i_city] is None:
                continue
            yr = int(row[i_year])
            city = str(row[i_city]).strip()
            if city in SPOT_CITIES and yr in SPOT_YEARS:
                vals = {}
                for c, idx in metric_idx.items():
                    v = row[idx]
                    if v is None or (isinstance(v, str) and v.strip() == ""):
                        vals[c] = None
                    elif isinstance(v, (int, float)):
                        vals[c] = float(v)
                    else:
                        raise AssertionError(f"Unexpected non-numeric Excel value {v!r} at {city} {yr} {c}")
                records[(city, yr)] = vals
        assert len(records) == len(SPOT_CITIES) * len(SPOT_YEARS), f"Excel spot rows={len(records)}"
        return records
    finally:
        wb.close()


def assert_value_equal(a, b, label: str):
    if a is None and b is None:
        return
    assert a is not None and b is not None, f"NULL mismatch for {label}: {a!r} vs {b!r}"
    diff = abs(float(a) - float(b))
    assert diff < 1e-9, f"Value mismatch for {label}: {a} vs {b} (diff={diff})"


def main():
    t_all = time.time()
    print(f"Output directory: {OUT_DIR}")

    # Preconditions: all deliverables exist
    for p in (RAW_PQ, LINEAR_PQ, DIM_PQ, DICT_PQ, DICT_CSV, DB_PATH):
        assert p.exists(), f"Missing output file: {p}"

    con = duckdb.connect(str(DB_PATH), read_only=True)

    # ------------------------------------------------------------------
    print("\n=== 1. Row/Column Conservation, Schema & Parquet/DuckDB Parity ===")
    raw_rows, raw_cols_n, raw_schema = check_parquet_duckdb_parity(con, "city_panel_raw", RAW_PQ)
    lin_rows, lin_cols_n, lin_schema = check_parquet_duckdb_parity(con, "city_panel_linear", LINEAR_PQ)
    dim_rows, dim_cols_n, _ = check_parquet_duckdb_parity(con, "city_dim", DIM_PQ)
    dict_rows, dict_cols_n, _ = check_parquet_duckdb_parity(con, "indicator_dictionary", DICT_PQ)

    assert (raw_rows, raw_cols_n) == (EXPECTED_ROWS, EXPECTED_COLS), f"raw shape={raw_rows}x{raw_cols_n}"
    assert (lin_rows, lin_cols_n) == (EXPECTED_ROWS, EXPECTED_COLS), f"linear shape={lin_rows}x{lin_cols_n}"
    assert (dim_rows, dim_cols_n) == (EXPECTED_CITIES, 6), f"city_dim shape={dim_rows}x{dim_cols_n}"
    assert dict_rows == EXPECTED_INDICATORS, f"dictionary rows={dict_rows}"
    assert dict_cols_n == 17, f"dictionary cols={dict_cols_n}"

    # Trailing annotation column / all-empty columns are completely gone
    schema_names = [r[0] for r in raw_schema]
    for bad in DROP_COLS:
        assert bad not in schema_names, f"Dropped column still present: {bad}"
        assert bad not in [r[0] for r in lin_schema], f"Dropped column still present in linear: {bad}"
    assert "Unnamed: 214" not in schema_names
    assert len(schema_names) == len(set(schema_names))

    # Strict schema types: 年份 INTEGER, dims VARCHAR, 205 indicators DOUBLE
    typemap = {r[0]: r[1] for r in raw_schema}
    assert typemap["年份"] == "INTEGER", typemap["年份"]
    for c in ("省份", "城市", "省份代码", "城市代码", "胡焕庸线"):
        assert typemap[c] == "VARCHAR", f"{c}: {typemap[c]}"
        assert typemap[c] == {r[0]: r[1] for r in lin_schema}[c]
    assert [r[0] for r in raw_schema] == DIM_COLS + [r[0] for r in raw_schema[len(DIM_COLS):]]
    for row in raw_schema[6:]:
        assert row[1] == "DOUBLE", f"Indicator {row[0]} is {row[1]}, expected DOUBLE"
    for row in lin_schema[6:]:
        assert row[1] == "DOUBLE", f"Linear indicator {row[0]} is {row[1]}, expected DOUBLE"
    assert len(raw_schema) - 6 == EXPECTED_INDICATORS

    # Parquet files use ZSTD compression
    for pq_path in (RAW_PQ, LINEAR_PQ, DIM_PQ, DICT_PQ):
        comps = [r[0] for r in con.execute(
            f"SELECT DISTINCT compression FROM parquet_metadata('{pq_path.as_posix()}')"
        ).fetchall()]
        assert comps == ["ZSTD"], f"{pq_path.name}: compression={comps}"

    print(
        f"  [PASS] city_panel_raw={raw_rows:,}x{raw_cols_n}, city_panel_linear={lin_rows:,}x{lin_cols_n}, "
        f"city_dim={dim_rows}x{dim_cols_n}, indicator_dictionary={dict_rows}x{dict_cols_n}"
    )
    print("  [PASS] Parquet/DuckDB schema & full-table EXCEPT diff = 0; all Parquet files ZSTD compressed")
    print("  [PASS] trailing annotation column 'Unnamed: 214' and 3 all-empty columns removed; 205 indicators all DOUBLE")

    # ------------------------------------------------------------------
    print("\n=== 2. Primary Keys, 6-Digit Codes, Panel Balance & Sort Order ===")
    for tbl in ("city_panel_raw", "city_panel_linear"):
        dups = q1(con, f'SELECT COUNT(*) - COUNT(DISTINCT ("城市代码", "年份")) FROM {tbl}')
        assert dups == 0, f"{tbl}: duplicate PK count={dups}"
        bad_len = q1(
            con,
            f"""SELECT COUNT(*) FROM {tbl}
                WHERE LENGTH("城市代码") != 6 OR LENGTH("省份代码") != 6
                   OR NOT regexp_matches("城市代码", '^\\d{{6}}$')
                   OR NOT regexp_matches("省份代码", '^\\d{{6}}$')""",
        )
        assert bad_len == 0, f"{tbl}: bad 6-digit code rows={bad_len}"
        yr_stats = con.execute(
            f'SELECT MIN("年份"), MAX("年份"), COUNT(DISTINCT "年份") FROM {tbl}'
        ).fetchone()
        assert yr_stats == (2000, 2024, 25), f"{tbl}: year range={yr_stats}"
        per_year = con.execute(
            f'SELECT "年份", COUNT(*) FROM {tbl} GROUP BY 1 ORDER BY 1'
        ).fetchall()
        assert len(per_year) == 25 and all(n == EXPECTED_CITIES for _, n in per_year), (
            f"{tbl}: unbalanced panel {per_year[:3]}"
        )
        # Sort order ("城市代码", "年份") ascending in Parquet file order
        keys = con.execute(
            f"""SELECT "城市代码", "年份" FROM read_parquet('{RAW_PQ.as_posix()}')"""
        ).fetchall() if tbl == "city_panel_raw" else con.execute(
            f"""SELECT "城市代码", "年份" FROM read_parquet('{LINEAR_PQ.as_posix()}')"""
        ).fetchall()
        assert keys == sorted(keys), f"{tbl}: not sorted by (城市代码, 年份)"
        # one-to-one city code <-> city name, code <-> province
        bad_map = q1(
            con,
            f"""SELECT COUNT(*) FROM (
                    SELECT "城市代码" FROM {tbl} GROUP BY 1 HAVING COUNT(DISTINCT "城市") > 1 OR COUNT(DISTINCT "省份代码") > 1 OR COUNT(DISTINCT "胡焕庸线") > 1
                    UNION ALL
                    SELECT "城市" FROM {tbl} GROUP BY 1 HAVING COUNT(DISTINCT "城市代码") > 1
                )""",
        )
        assert bad_map == 0, f"{tbl}: inconsistent city mapping count={bad_map}"

    # city_dim checks
    assert q1(con, 'SELECT COUNT(*) - COUNT(DISTINCT "城市代码") FROM city_dim') == 0
    dim_except = q1(
        con,
        """
        SELECT COUNT(*) FROM (
            (SELECT "城市代码","城市","省份代码","省份","胡焕庸线" FROM city_dim
             EXCEPT
             SELECT DISTINCT "城市代码","城市","省份代码","省份","胡焕庸线" FROM city_panel_raw)
            UNION ALL
            (SELECT DISTINCT "城市代码","城市","省份代码","省份","胡焕庸线" FROM city_panel_raw
             EXCEPT
             SELECT "城市代码","城市","省份代码","省份","胡焕庸线" FROM city_dim)
        )
        """,
    )
    assert dim_except == 0, f"city_dim differs from panel distinct cities: {dim_except}"
    muni = con.execute(
        'SELECT "城市代码", "城市" FROM city_dim WHERE "是否直辖市" = \'是\' ORDER BY "城市代码"'
    ).fetchall()
    assert muni == [("110000", "北京市"), ("120000", "天津市"), ("310000", "上海市"), ("500000", "重庆市")], muni
    prov_n = q1(con, 'SELECT COUNT(DISTINCT "省份代码") FROM city_panel_raw')
    line_counts = dict(con.execute(
        'SELECT "胡焕庸线", COUNT(DISTINCT "城市代码") FROM city_panel_raw GROUP BY 1'
    ).fetchall())
    assert prov_n == 31 and line_counts == {"东南侧": 267, "西北侧": 30}, (prov_n, line_counts)

    print("  [PASS] 0 duplicate PKs; all 省份代码/城市代码 are 6-digit VARCHAR; 25 years x 297 cities balanced")
    print("  [PASS] sorted by (城市代码, 年份); city_dim=297 unique cities, 31 provinces, 4 municipalities, 胡焕庸线 267/30")

    # ------------------------------------------------------------------
    print("\n=== 3. Exact Numeric Parity: Raw Excel vs Parquet vs DuckDB (5 cities x 4 years x 7 metrics) ===")
    excel_spots = load_excel_spots(XLSX_PATH)
    sel = ", ".join(qident(c) for c in SPOT_METRICS)
    checked_cells = 0
    nonnull_cells = 0
    for (city, yr), expected in sorted(excel_spots.items()):
        row_db = con.execute(
            f'SELECT {sel} FROM city_panel_raw WHERE "城市" = ? AND "年份" = ?', [city, yr]
        ).fetchone()
        row_pq = con.execute(
            f"SELECT {sel} FROM read_parquet('{RAW_PQ.as_posix()}') WHERE \"城市\" = ? AND \"年份\" = ?",
            [city, yr],
        ).fetchone()
        assert row_db is not None and row_pq is not None, f"Missing spot row {city} {yr}"
        row_lin = con.execute(
            f'SELECT {sel} FROM city_panel_linear WHERE "城市" = ? AND "年份" = ?', [city, yr]
        ).fetchone()
        assert row_lin is not None
        for idx, c in enumerate(SPOT_METRICS):
            assert_value_equal(expected[c], row_pq[idx], f"PQ {city} {yr} {c}")
            assert_value_equal(expected[c], row_db[idx], f"DB {city} {yr} {c}")
            # Linear must equal raw wherever raw is non-null
            if expected[c] is not None:
                assert_value_equal(expected[c], row_lin[idx], f"Linear {city} {yr} {c}")
                nonnull_cells += 1
            checked_cells += 1
    print(
        f"  [PASS] {len(excel_spots)} city-year rows, {checked_cells} values checked "
        f"({nonnull_cells} non-null + NULL parity): Excel == Parquet == DuckDB, max error < 1e-9"
    )

    # ------------------------------------------------------------------
    print("\n=== 4. Linear Interpolation Non-Destructiveness & No Extrapolation ===")
    indicator_cols = [r[0] for r in raw_schema[6:]]
    tamper_terms = []
    filled_terms = []
    for c in indicator_cols:
        qc = qident(c)
        tamper_terms.append(
            f"SUM(CASE WHEN r.{qc} IS NOT NULL AND (l.{qc} IS NULL OR ABS(r.{qc} - l.{qc}) > 1e-12) THEN 1 ELSE 0 END)"
        )
        filled_terms.append(f"SUM(CASE WHEN r.{qc} IS NULL AND l.{qc} IS NOT NULL THEN 1 ELSE 0 END)")
    tamper_sql = " + ".join(tamper_terms)
    filled_sql = " + ".join(filled_terms)
    joined = 'city_panel_raw r JOIN city_panel_linear l USING ("城市代码", "年份")'
    tampered = q1(con, f"SELECT {tamper_sql} FROM {joined}")
    filled = q1(con, f"SELECT {filled_sql} FROM {joined}")
    assert tampered == 0, f"Linear tampered with {tampered} raw non-null cells"
    assert filled == EXPECTED_FILLED_CELLS, f"Filled cells={filled}, expected {EXPECTED_FILLED_CELLS}"

    # Dimensions identical
    dim_diff = q1(
        con,
        """
        SELECT COUNT(*) FROM (
            (SELECT "年份","省份","城市","省份代码","城市代码","胡焕庸线" FROM city_panel_raw
             EXCEPT
             SELECT "年份","省份","城市","省份代码","城市代码","胡焕庸线" FROM city_panel_linear)
            UNION ALL
            (SELECT "年份","省份","城市","省份代码","城市代码","胡焕庸线" FROM city_panel_linear
             EXCEPT
             SELECT "年份","省份","城市","省份代码","城市代码","胡焕庸线" FROM city_panel_raw)
        )
        """,
    )
    assert dim_diff == 0, f"raw/linear dimension rows differ: {dim_diff}"

    # Discontinued indicators must have zero linear values in 2020-2024 (no trailing extrapolation)
    discontinued = [r[0] for r in con.execute(
        'SELECT indicator_name FROM indicator_dictionary WHERE status = \'discontinued_pre2020\' ORDER BY col_order'
    ).fetchall()]
    assert len(discontinued) == 107
    extrap_terms = [
        f"SUM(CASE WHEN \"年份\" >= 2020 AND {qident(c)} IS NOT NULL THEN 1 ELSE 0 END)"
        for c in discontinued
    ]
    extrap = q1(con, "SELECT " + " + ".join(extrap_terms) + " FROM city_panel_linear")
    assert extrap == 0, f"Linear extrapolated {extrap} values into 2020-2024 for discontinued indicators"

    # The single source-sheet discrepancy was repaired in favor of raw observation
    jx_raw = q1(con, 'SELECT "铁路货物运量(万吨)" FROM city_panel_raw WHERE "城市"=\'嘉兴市\' AND "年份"=2008')
    jx_lin = q1(con, 'SELECT "铁路货物运量(万吨)" FROM city_panel_linear WHERE "城市"=\'嘉兴市\' AND "年份"=2008')
    assert jx_raw == 29.0 and jx_lin == 29.0, (jx_raw, jx_lin)

    print(f"  [PASS] 0 raw observations altered; {filled:,} NULL cells filled with interpolated values")
    print("  [PASS] Dimension columns identical raw vs linear; 107 discontinued indicators have 0 values in 2020-2024")
    print("  [PASS] 2008 嘉兴市 铁路货物运量 kept raw value 29.0 (source 线性插值 sheet had 28.0)")

    # ------------------------------------------------------------------
    print("\n=== 5. GDP Accounting Identity Check (GDP = 一产 + 二产 + 三产; 三产比重之和 = 100%) ===")
    s1, s2, s3 = [qident(c) for c in IDENTITY_COLS[1:4]]
    w1, w2, w3 = [qident(c) for c in IDENTITY_COLS[4:7]]
    gdp = qident(IDENTITY_COLS[0])
    checked, passed, outliers = con.execute(
        f"""
        WITH x AS (
            SELECT "年份", "城市",
                   {gdp} AS gdp,
                   ({s1} + {s2} + {s3}) AS s,
                   ({w1} + {w2} + {w3}) AS sh
            FROM city_panel_raw
            WHERE {gdp} IS NOT NULL AND {s1} IS NOT NULL AND {s2} IS NOT NULL AND {s3} IS NOT NULL
              AND {w1} IS NOT NULL AND {w2} IS NOT NULL AND {w3} IS NOT NULL
        )
        SELECT
            COUNT(*),
            SUM(CASE WHEN ABS(gdp - s) <= 0.05 * ABS(gdp) AND ABS(sh - 100.0) <= 5.0 THEN 1 ELSE 0 END),
            LIST({{\'year\': "年份", \'city\': "城市", \'gdp_diff_pct\': ROUND(ABS(gdp - s) / ABS(gdp) * 100, 3), \'share_dev\': ROUND(ABS(sh - 100), 2)}})
                FILTER (WHERE ABS(gdp - s) > 0.05 * ABS(gdp) OR ABS(sh - 100.0) > 5.0)
        FROM x
        """
    ).fetchone()
    rate = passed / checked * 100
    assert checked == 6869, f"Identity checked rows={checked}"
    assert passed == 6868 and abs(rate - 99.9854) < 1e-3, f"Identity pass={passed}/{checked} rate={rate}"
    assert len(outliers) == 1 and outliers[0]["year"] == 2000 and outliers[0]["city"] == "伊春市", outliers
    print(
        f"  [PASS] checked={checked:,}, matched={passed:,}, consistency={rate:.3f}% "
        f"(tolerance: GDP diff <=5% rel. & share sum within 5pp)"
    )
    print(f"  [NOTE] lone outlier (原书口径尾差): {outliers[0]}")

    # ------------------------------------------------------------------
    print("\n=== 6. Views, Indicator Dictionary, Coverage & 2024 GDP Top 10 ===")
    # 6.1 Dictionary lifecycle & quality notes
    status_counts = dict(con.execute(
        "SELECT status, COUNT(*) FROM indicator_dictionary GROUP BY 1"
    ).fetchall())
    assert status_counts == {"active_2024": 71, "recent_partial": 27, "discontinued_pre2020": 107}, status_counts
    assert q1(con, "SELECT COUNT(*) FROM indicator_dictionary WHERE unit = '' OR unit IS NULL") == 0
    assert q1(con, "SELECT COUNT(*) FROM indicator_dictionary WHERE quality_note IS NULL") == 0
    bad_meta = q1(
        con,
        """SELECT COUNT(*) FROM indicator_dictionary
           WHERE first_year < 2000 OR last_year > 2024 OR first_year > last_year
              OR years_with_data < 1 OR rate_raw_all <= 0 OR rate_raw_all > 1
              OR rate_raw_2015_2024 < 0 OR rate_raw_2015_2024 > 1
              OR count_raw_2024 < 0 OR count_raw_2024 > 297
              OR rate_linear_all < 0 OR rate_linear_all > 1
              OR rate_linear_all + 1e-9 < rate_raw_all""",
    )
    assert bad_meta == 0, f"Invalid dictionary metadata rows={bad_meta}"

    note_expectations = {
        "第三产业增加值(万元)": ["2017", "4个直辖市"],
        "第三产业增加值占GDP比重(%)": ["2017", "4个直辖市"],
        "户籍人口(万人)": ["混拼", "常住人口"],
        "常住人口(万人)": ["混拼", "户籍人口"],
        "专利授权数(件)": ["样本扩围", "2017"],
        "发明专利授权数(件)": ["样本扩围", "2017"],
        "民用航空货邮运量(吨)": ["样本", "机场"],
    }
    for ind, keywords in note_expectations.items():
        note = q1(con, "SELECT quality_note FROM indicator_dictionary WHERE indicator_name = ?", [ind])
        for kw in keywords:
            assert kw in note, f"quality_note for {ind} missing '{kw}': {note}"
    disc_note_ok = q1(
        con,
        """SELECT COUNT(*) FROM indicator_dictionary
           WHERE status = 'discontinued_pre2020' AND quality_note NOT LIKE '%ARIMA%'""",
    )
    assert disc_note_ok == 0

    # 6.2 Dictionary CSV (UTF-8-SIG) parity with DuckDB
    raw_bytes = DICT_CSV.read_bytes()
    assert raw_bytes[:3] == b"\xef\xbb\xbf", "indicator_dictionary.csv missing UTF-8 BOM"
    with open(DICT_CSV, "r", encoding="utf-8-sig", newline="") as f:
        rows_csv = list(csv.DictReader(f))
    assert len(rows_csv) == EXPECTED_INDICATORS
    csv_keys = [(int(r["col_order"]), r["indicator_name"], r["status"],
                 int(r["first_year"]), int(r["last_year"]), int(r["count_raw_2024"])) for r in rows_csv]
    db_keys = con.execute(
        "SELECT col_order, indicator_name, status, first_year, last_year, count_raw_2024 "
        "FROM indicator_dictionary ORDER BY col_order"
    ).fetchall()
    assert csv_keys == [tuple(x) for x in db_keys], "Dictionary CSV differs from DuckDB table"

    # 6.3 Views schema & query benchmark
    core_desc = con.execute("DESCRIBE v_city_core").fetchall()
    active_desc = con.execute("DESCRIBE v_city_2024_active").fetchall()
    core_names = [r[0] for r in core_desc]
    active_names = [r[0] for r in active_desc]
    assert core_names == DIM_COLS + CORE_INDICATORS, "v_city_core columns mismatch"
    assert len(core_names) == 42 and len(active_names) == 77, (len(core_names), len(active_names))
    expected_active = [r[0] for r in con.execute(
        "SELECT indicator_name FROM indicator_dictionary WHERE status = 'active_2024' ORDER BY col_order"
    ).fetchall()]
    assert active_names == DIM_COLS + expected_active, "v_city_2024_active columns mismatch"
    assert q1(con, "SELECT COUNT(*) FROM v_city_core") == EXPECTED_ROWS
    assert q1(con, "SELECT COUNT(*) FROM v_city_2024_active") == EXPECTED_ROWS

    # Every active_2024 indicator must actually have >0 2024 observations in the view
    nonnull_2024_terms = [
        f"COUNT({qident(c)})" for c in expected_active
    ]
    cnts = con.execute(
        f"SELECT {', '.join(nonnull_2024_terms)} FROM v_city_2024_active WHERE \"年份\" = 2024"
    ).fetchone()
    assert all(v > 0 for v in cnts), "Some active_2024 indicator has 0 values in 2024"

    t0 = time.time()
    bench = con.execute(
        """
        SELECT "年份", COUNT(*) AS cities,
               ROUND(SUM("地区生产总值(万元)") / 1e4, 0) AS gdp_yi_total
        FROM v_city_core
        WHERE "年份" >= 2020
        GROUP BY "年份" ORDER BY "年份"
        """
    ).fetchall()
    elapsed_ms = (time.time() - t0) * 1000
    assert len(bench) == 5 and all(r[1] == EXPECTED_CITIES for r in bench)

    print(
        f"  [PASS] indicator_dictionary: 205 rows, status active_2024={status_counts['active_2024']}, "
        f"recent_partial={status_counts['recent_partial']}, discontinued_pre2020={status_counts['discontinued_pre2020']}; "
        "CSV UTF-8-SIG parity OK"
    )
    print(
        f"  [PASS] v_city_core ({len(core_names)} cols = 6 dims + 36 core), "
        f"v_city_2024_active ({len(active_names)} cols = 6 dims + 71 active_2024)"
    )
    print(f"  [BENCH] v_city_core 2020-2024 aggregation took {elapsed_ms:.1f} ms:")
    for yr, ncity, total_yi in bench:
        print(f"          {yr}: {ncity} cities | GDP合计约 {total_yi:,.0f} 亿元")

    top10 = con.execute(
        """
        SELECT "城市代码", "城市", "省份",
               ROUND("地区生产总值(万元)" / 1e4, 2) AS gdp_yi,
               ROUND("人均地区生产总值(元)", 0) AS pgdp_yuan
        FROM v_city_2024_active
        WHERE "年份" = 2024
        ORDER BY "地区生产总值(万元)" DESC
        LIMIT 10
        """
    ).fetchall()
    assert len(top10) == 10 and top10[0][1] == "上海市" and top10[1][1] == "北京市"
    print("  [SAMPLE] 2024 年 GDP Top 10 城市（v_city_2024_active）:")
    for i, (code, city, prov, gdp_yi, pgdp) in enumerate(top10, start=1):
        print(f"          {i:2d}. {city:<5} ({code}, {prov}) GDP {gdp_yi:>9,.2f} 亿元 | 人均 GDP {pgdp:>9,.0f} 元")

    con.close()
    print(f"\n=== ALL VERIFICATION CHECKS PASSED in {time.time() - t_all:.1f}s ===")


if __name__ == "__main__":
    main()

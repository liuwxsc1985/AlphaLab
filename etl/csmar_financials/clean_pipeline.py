"""
A股上市公司财务数据（1990-2026.3.31）清洗与 Parquet / DuckDB 构建脚本

输入（只读，不修改原文件）：
    <CSMAR_RAW_DIR>/年度最终合并.csv
    <CSMAR_RAW_DIR>/季度合并.csv
    <CSMAR_RAW_DIR>/字段说明.txt
    <CSMAR_RAW_DIR>/原始数据/

输出（<CSMAR_OUT_DIR>/，默认相对路径 data/ashare_financials/）：
    - annual_financials.parquet            年度清洗主表（1990-2025，ZSTD 压缩）
    - quarterly_financials.parquet         季度清洗主表（1990-12-31~2026-03-31，剔除 01-01 期初行）
    - quarterly_opening_restated.parquet   季度 01-01 期初/重述行归档表（无损备份）
    - field_dictionary.parquet / .csv      清洗后全量字段字典（含 CSMAR 代码、来源表、非空率）
    - ashare_financials.duckdb             DuckDB 单文件分析库（含 4 张表 + 2 个核心视图）

输入/输出目录可通过环境变量 CSMAR_RAW_DIR、CSMAR_OUT_DIR 指定（默认 data/csmar_financials/raw、data/ashare_financials）。
"""

import csv
import os
import re
import time
import zipfile
from pathlib import Path

import duckdb

RAW_DIR = Path(os.environ.get("CSMAR_RAW_DIR", "data/csmar_financials/raw"))
OUT_DIR = Path(os.environ.get("CSMAR_OUT_DIR", "data/ashare_financials"))

ANNUAL_CSV = RAW_DIR / "年度最终合并.csv"
QUARTERLY_CSV = RAW_DIR / "季度合并.csv"

ANNUAL_PARQUET = OUT_DIR / "annual_financials.parquet"
QUARTERLY_PARQUET = OUT_DIR / "quarterly_financials.parquet"
OPENING_PARQUET = OUT_DIR / "quarterly_opening_restated.parquet"
DICT_PARQUET = OUT_DIR / "field_dictionary.parquet"
DICT_CSV = OUT_DIR / "field_dictionary.csv"
DB_PATH = OUT_DIR / "ashare_financials.duckdb"


def qstr(s: str) -> str:
    """Escape a DuckDB SQL string literal with single quotes."""
    return "'" + s.replace("'", "''") + "'"


def sql_str_list(items: list[str]) -> str:
    return "[" + ", ".join(qstr(x) for x in items) + "]"


def qident(name: str) -> str:
    """Escape a DuckDB SQL identifier with double quotes."""
    return '"' + name.replace('"', '""') + '"'


def read_csv_header(csv_path: Path) -> list[str]:
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        header = next(csv.reader(f))
    assert len(header) == len(set(header)), f"Duplicate column names in {csv_path}"
    return header


def order_coalesce_candidates(cols: list[str], preferred_first: list[str]) -> list[str]:
    """Order columns for COALESCE: primary first, then core statement tables, then ratio tables."""
    priority_prefixes = [
        "资产负债表_",
        "现金流量表直接法_",
        "现金流量表间接法_",
        "盈利能力_",
        "每股指标_",
        "比率结构_",
        "发展能力_",
        "经营能力_",
        "现金流分析_",
        "披露财务指标_",
        "相对价值指标_",
        "股利分配_",
        "风险水平_",
        "上市公司财务指标数据表年_",
        "财务指标_",
    ]

    def sort_key(c: str):
        if c in preferred_first:
            return (0, preferred_first.index(c), c)
        for idx, pref in enumerate(priority_prefixes):
            if c.startswith(pref):
                return (1, idx, c)
        return (2, 0, c)

    return sorted(cols, key=sort_key)


def build_clean_select_sql(header: list[str], mode: str) -> tuple[str, list[str], dict]:
    """
    Build DuckDB SELECT SQL for annual or quarterly table.
    Returns (select_sql, dropped_redundant_cols, metadata_summary).
    """
    assert mode in ("annual", "quarterly")

    # Identify redundant metadata columns to coalesce into single canonical columns
    name_cols = [c for c in header if c in ("股票简称", "证券简称") or c.endswith("_股票简称") or c.endswith("_证券简称")]
    typ_cols = [c for c in header if c in ("报表类型编码", "报表类型") or c.endswith("_报表类型编码") or c.endswith("_报表类型")]
    src_cols = [c for c in header if c == "公告来源" or c.endswith("_公告来源")]
    ind_code_cols = [c for c in header if c == "行业代码" or c.endswith("_行业代码")]
    ind_name_cols = [c for c in header if c == "行业名称" or c.endswith("_行业名称")]
    ind_code1_cols = [c for c in header if c == "行业代码1" or c.endswith("_行业代码1")]
    ind_name1_cols = [c for c in header if c == "行业名称1" or c.endswith("_行业名称1")]

    # Statement-specific restatement columns (KEPT separately, NOT dropped!)
    restatement_flag_cols = [c for c in header if c == "是否发生差错更正" or c.endswith("_是否发生差错更正")]
    restatement_date_cols = [c for c in header if c == "差错更正披露日期" or c.endswith("_差错更正披露日期")]

    coalesced_groups = [
        ("股票简称", order_coalesce_candidates(name_cols, ["股票简称", "证券简称"])),
        ("报表类型编码", order_coalesce_candidates(typ_cols, ["报表类型编码", "报表类型"])),
        ("公告来源", order_coalesce_candidates(src_cols, ["公告来源"])),
        ("行业代码", order_coalesce_candidates(ind_code_cols, ["行业代码"])),
        ("行业名称", order_coalesce_candidates(ind_name_cols, ["行业名称"])),
        ("行业代码1", order_coalesce_candidates(ind_code1_cols, ["行业代码1"])),
        ("行业名称1", order_coalesce_candidates(ind_name1_cols, ["行业名称1"])),
    ]

    handled = {"证券代码"}
    if mode == "annual":
        handled.add("年份")
    else:
        handled.add("季度日期")

    dropped_redundant = []
    for canonical, group in coalesced_groups:
        handled.update(group)
        dropped_redundant.extend([c for c in group if c != canonical])

    exprs = []

    # 1. Primary keys & derived date helper columns
    exprs.append(f'LPAD(TRIM("证券代码"), 6, \'0\') AS "证券代码"')
    if mode == "annual":
        exprs.append('CAST(TRIM("年份") AS INTEGER) AS "年份"')
        exprs.append('MAKE_DATE(CAST(TRIM("年份") AS INTEGER), 12, 31) AS "报告期"')
    else:
        exprs.append('CAST(TRIM("季度日期") AS DATE) AS "季度日期"')
        exprs.append('YEAR(CAST(TRIM("季度日期") AS DATE)) AS "年份"')
        exprs.append('QUARTER(CAST(TRIM("季度日期") AS DATE)) AS "季度"')

    # 2. Coalesced canonical metadata columns
    for canonical, group in coalesced_groups:
        coalesce_args = ", ".join(f"NULLIF(TRIM({qident(c)}), '')" for c in group)
        exprs.append(f"COALESCE({coalesce_args}) AS {qident(canonical)}")

    # 3. Remaining columns in original order
    for c in header:
        if c in handled:
            continue
        qi = qident(c)
        if c == "年报公布日期":
            exprs.append(f"TRY_CAST(NULLIF(TRIM({qi}), '') AS DATE) AS {qi}")
        elif c in restatement_flag_cols:
            exprs.append(f"CAST(NULLIF(TRIM({qi}), '') AS TINYINT) AS {qi}")
        elif c in restatement_date_cols:
            exprs.append(f"NULLIF(TRIM({qi}), '') AS {qi}")
        else:
            # Strict numeric cast: fails loudly if any unexpected dirty string appears
            exprs.append(f"CAST(NULLIF(TRIM({qi}), '') AS DOUBLE) AS {qi}")

    select_sql = "SELECT\n    " + ",\n    ".join(exprs)
    summary = {
        "raw_cols": len(header),
        "dropped_redundant": len(dropped_redundant),
        "output_cols": len(exprs),
        "coalesced_groups": {k: len(v) for k, v in coalesced_groups},
    }
    return select_sql, dropped_redundant, summary


def parse_des_text(text: str, source_name: str, lookup: dict[str, dict]):
    """Parse CSMAR [DES][xlsx].txt or 字段说明.txt lines of format: Code [ChineseName] - Description."""
    pattern = re.compile(r"^([A-Za-z0-9_]+)\s*\[([^\]]+)\]\s*-\s*(.*)$")
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        m = pattern.match(line)
        if not m:
            continue
        code, cn_name, desc = m.group(1).strip(), m.group(2).strip(), m.group(3).strip()
        # Keep first specific source entry (prefer raw DES files over combined 字段说明.txt)
        if cn_name not in lookup or lookup[cn_name]["source_file"] == "字段说明.txt":
            lookup[cn_name] = {
                "csmar_code": code,
                "source_file": source_name,
                "description": desc,
            }


def build_csmar_lookup() -> dict[str, dict]:
    lookup: dict[str, dict] = {}
    # 1. Read raw [DES][xlsx].txt files in 原始数据/*
    raw_sub = RAW_DIR / "原始数据"
    if raw_sub.exists():
        for root, _, files in os.walk(raw_sub):
            folder_name = Path(root).name
            # Clean trailing timestamp & vip suffix like 资产负债表092648951(仅供vip使用) -> 资产负债表
            clean_folder = re.sub(r"\d{6,}\(仅供vip使用\)$", "", folder_name).strip()
            for fn in files:
                p = Path(root) / fn
                if fn.endswith("[DES][xlsx].txt"):
                    try:
                        txt = p.read_text(encoding="utf-8-sig", errors="replace")
                    except Exception:
                        txt = p.read_text(encoding="gb18030", errors="replace")
                    parse_des_text(txt, clean_folder or fn, lookup)
                elif fn.endswith(".zip") and not fn.startswith("empirical-"):
                    clean_zip = re.sub(r"\d{6,}\(仅供vip使用\)\.zip$", "", fn).strip()
                    try:
                        with zipfile.ZipFile(p) as zf:
                            for zi in zf.namelist():
                                if zi.endswith("[DES][xlsx].txt"):
                                    raw_bytes = zf.read(zi)
                                    try:
                                        txt = raw_bytes.decode("utf-8-sig")
                                    except UnicodeDecodeError:
                                        txt = raw_bytes.decode("gb18030", errors="replace")
                                    parse_des_text(txt, clean_zip or zi, lookup)
                    except Exception:
                        pass

    # 2. Fallback to 字段说明.txt
    des_main = RAW_DIR / "字段说明.txt"
    if des_main.exists():
        try:
            txt = des_main.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError:
            txt = des_main.read_text(encoding="gb18030", errors="replace")
        parse_des_text(txt, "字段说明.txt", lookup)

    return lookup


def build_field_dictionary(con: duckdb.DuckDBPyConnection, lookup: dict[str, dict]):
    """Compute column-level stats from annual_financials & quarterly_financials and save field_dictionary."""
    derived_notes = {
        "报告期": ("DERIVED", "清洗衍生", "由年份生成的标准年末日期（YYYY-12-31），便于与季度表关联"),
        "年份": ("DERIVED", "清洗衍生", "会计年度（整数 YYYY）"),
        "季度": ("DERIVED", "清洗衍生", "会计季度（整数 1=Q1, 2=Q2, 3=Q3, 4=Q4）"),
        "季度日期": ("Accper", "国泰安标准字段", "会计报表统计截止日期（仅保留 03-31/06-30/09-30/12-31）"),
        "证券代码": ("Stkcd", "国泰安标准字段", "6位A股证券代码（严格保留前导零）"),
        "股票简称": ("ShortName", "多表回填合并", "证券简称（已通过各子表同名列 COALESCE 回填缺失）"),
        "报表类型编码": ("Typrep", "多表回填合并", "报表类型编码（A=合并报表，已通过各子表回填缺失）"),
    }

    rows = []
    for tbl in ("annual_financials", "quarterly_financials"):
        total_rows = con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
        schema = con.execute(f"DESCRIBE {tbl}").fetchall()
        # Batch COUNT(col) in a single table scan (blazingly fast in DuckDB!)
        count_exprs = ", ".join(f"COUNT({qident(col_name)})" for col_name, *_ in schema)
        non_null_counts = con.execute(f"SELECT {count_exprs} FROM {tbl}").fetchone()

        for idx, (col_info, nn) in enumerate(zip(schema, non_null_counts), start=1):
            col_name = col_info[0]
            col_type = col_info[1]
            # Lookup metadata: try exact name, then strip prefix like 现金流量表间接法_净利润 -> 净利润
            prefix = ""
            base_name = col_name
            if "_" in col_name:
                prefix, base_name = col_name.split("_", 1)

            if col_name in derived_notes:
                csmar_code, src, desc = derived_notes[col_name]
            elif col_name in lookup:
                info = lookup[col_name]
                csmar_code, src, desc = info["csmar_code"], info["source_file"], info["description"]
            elif base_name in lookup:
                info = lookup[base_name]
                csmar_code = info["csmar_code"]
                src = prefix or info["source_file"]
                desc = info["description"]
            else:
                csmar_code, src, desc = "", prefix or "国泰安合并表", ""

            rows.append((
                tbl,
                idx,
                col_name,
                col_type,
                int(nn),
                int(total_rows),
                round(nn / total_rows, 6) if total_rows else 0.0,
                csmar_code,
                src,
                desc,
            ))

    con.execute("DROP TABLE IF EXISTS field_dictionary")
    con.execute("""
        CREATE TABLE field_dictionary (
            table_name VARCHAR,
            col_order INTEGER,
            column_name VARCHAR,
            data_type VARCHAR,
            non_null_count BIGINT,
            total_rows BIGINT,
            non_null_rate DOUBLE,
            csmar_code VARCHAR,
            source_table VARCHAR,
            description VARCHAR
        )
    """)
    con.executemany(
        "INSERT INTO field_dictionary VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        rows,
    )
    con.execute(
        f"COPY field_dictionary TO '{DICT_PARQUET.as_posix()}' (FORMAT PARQUET, COMPRESSION 'ZSTD')"
    )
    # Write UTF-8 with BOM CSV so Excel opens Chinese cleanly
    with open(DICT_CSV, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "table_name", "col_order", "column_name", "data_type",
            "non_null_count", "total_rows", "non_null_rate",
            "csmar_code", "source_table", "description",
        ])
        w.writerows(rows)


def create_core_views(con: duckdb.DuckDBPyConnection):
    """Create convenient core views (~40 most-used financial metrics) in DuckDB."""
    common_metrics = [
        "股票简称", "报表类型编码", "行业代码", "行业名称",
        "资产总计", "流动资产合计", "货币资金", "应收账款净额", "存货净额", "固定资产净额",
        "负债合计", "流动负债合计", "所有者权益合计", "归属于母公司所有者权益合计",
        "营业总收入", "营业收入", "营业总成本", "营业成本", "研发费用", "营业利润", "利润总额",
        "净利润", "归属于母公司所有者的净利润", "归属于上市公司股东的扣除非经常性损益的净利润",
        "经营活动产生的现金流量净额", "投资活动产生的现金流量净额", "筹资活动产生的现金流量净额",
        "流动比率", "速动比率", "资产负债率",
        "加权平均净资产收益率", "净资产收益率（ROE）A", "总资产净利润率(ROA)A",
        "营业毛利率", "营业净利率", "基本每股收益",
        "市盈率（PE）TTM", "市净率（PB）", "托宾Q值A",
    ]

    annual_cols = ["证券代码", "年份", "报告期", "年报公布日期"] + common_metrics + ["员工数目"]
    quarterly_cols = ["证券代码", "季度日期", "年份", "季度"] + common_metrics

    # Verify all columns exist before creating views
    ann_schema = {r[0] for r in con.execute("DESCRIBE annual_financials").fetchall()}
    qtr_schema = {r[0] for r in con.execute("DESCRIBE quarterly_financials").fetchall()}

    missing_ann = [c for c in annual_cols if c not in ann_schema]
    missing_qtr = [c for c in quarterly_cols if c not in qtr_schema]
    assert not missing_ann, f"Missing columns in annual_financials: {missing_ann}"
    assert not missing_qtr, f"Missing columns in quarterly_financials: {missing_qtr}"

    ann_sel = ", ".join(qident(c) for c in annual_cols)
    qtr_sel = ", ".join(qident(c) for c in quarterly_cols)

    con.execute(f"CREATE OR REPLACE VIEW v_annual_core AS SELECT {ann_sel} FROM annual_financials")
    con.execute(f"CREATE OR REPLACE VIEW v_quarterly_core AS SELECT {qtr_sel} FROM quarterly_financials")


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Remove previous DB if re-running to avoid stale state / bloat
    if DB_PATH.exists():
        DB_PATH.unlink()
    wal_path = Path(str(DB_PATH) + ".wal")
    if wal_path.exists():
        wal_path.unlink()

    con = duckdb.connect(str(DB_PATH))
    con.execute("PRAGMA threads=8")

    # --- 1. Annual Table ---
    print("[1/5] Cleaning 年度最终合并.csv -> annual_financials ...")
    t1 = time.time()
    h_ann = read_csv_header(ANNUAL_CSV)
    ann_select, ann_dropped, ann_meta = build_clean_select_sql(h_ann, "annual")
    print(f"      Raw cols={ann_meta['raw_cols']}, dropped redundant meta={ann_meta['dropped_redundant']}, output cols={ann_meta['output_cols']} (incl. derived 报告期)")

    con.execute(f"""
        CREATE TABLE annual_financials AS
        {ann_select}
        FROM read_csv(
            '{ANNUAL_CSV.as_posix()}',
            header=false,
            skip=1,
            all_varchar=true,
            delim=',',
            quote='"',
            escape='"',
            names={sql_str_list(h_ann)}
        )
        ORDER BY "证券代码", "年份"
    """)
    ann_rows = con.execute("SELECT COUNT(*) FROM annual_financials").fetchone()[0]
    con.execute(f"""
        COPY annual_financials TO '{ANNUAL_PARQUET.as_posix()}'
        (FORMAT PARQUET, COMPRESSION 'ZSTD', ROW_GROUP_SIZE 100000)
    """)
    print(f"      Done: {ann_rows:,} rows in {time.time() - t1:.1f}s -> {ANNUAL_PARQUET.stat().st_size / 1024 / 1024:.1f} MB")

    # --- 2. Quarterly Table (split standard quarters vs 01-01 opening/restated rows) ---
    print("[2/5] Cleaning 季度合并.csv -> quarterly_financials + quarterly_opening_restated ...")
    t2 = time.time()
    h_qtr = read_csv_header(QUARTERLY_CSV)
    qtr_select, qtr_dropped, qtr_meta = build_clean_select_sql(h_qtr, "quarterly")
    print(f"      Raw cols={qtr_meta['raw_cols']}, dropped redundant meta={qtr_meta['dropped_redundant']}, output cols={qtr_meta['output_cols']} (incl. derived 年份/季度)")

    con.execute(f"""
        CREATE TEMP TABLE _qtr_all AS
        {qtr_select}
        FROM read_csv(
            '{QUARTERLY_CSV.as_posix()}',
            header=false,
            skip=1,
            all_varchar=true,
            delim=',',
            quote='"',
            escape='"',
            names={sql_str_list(h_qtr)}
        )
    """)

    con.execute("""
        CREATE TABLE quarterly_financials AS
        SELECT * FROM _qtr_all
        WHERE strftime("季度日期", '%m-%d') IN ('03-31', '06-30', '09-30', '12-31')
        ORDER BY "证券代码", "季度日期"
    """)
    con.execute("""
        CREATE TABLE quarterly_opening_restated AS
        SELECT * FROM _qtr_all
        WHERE strftime("季度日期", '%m-%d') = '01-01'
        ORDER BY "证券代码", "季度日期"
    """)
    con.execute("DROP TABLE _qtr_all")

    qtr_rows = con.execute("SELECT COUNT(*) FROM quarterly_financials").fetchone()[0]
    open_rows = con.execute("SELECT COUNT(*) FROM quarterly_opening_restated").fetchone()[0]

    con.execute(f"""
        COPY quarterly_financials TO '{QUARTERLY_PARQUET.as_posix()}'
        (FORMAT PARQUET, COMPRESSION 'ZSTD', ROW_GROUP_SIZE 100000)
    """)
    con.execute(f"""
        COPY quarterly_opening_restated TO '{OPENING_PARQUET.as_posix()}'
        (FORMAT PARQUET, COMPRESSION 'ZSTD', ROW_GROUP_SIZE 100000)
    """)
    print(
        f"      Done: quarterly={qtr_rows:,} rows ({QUARTERLY_PARQUET.stat().st_size / 1024 / 1024:.1f} MB), "
        f"opening_restated={open_rows:,} rows ({OPENING_PARQUET.stat().st_size / 1024 / 1024:.1f} MB) in {time.time() - t2:.1f}s"
    )

    # --- 3. Field Dictionary ---
    print("[3/5] Building field_dictionary ...")
    t3 = time.time()
    lookup = build_csmar_lookup()
    build_field_dictionary(con, lookup)
    dict_rows = con.execute("SELECT COUNT(*) FROM field_dictionary").fetchone()[0]
    print(f"      Done: {dict_rows:,} field entries (lookup size={len(lookup):,}) in {time.time() - t3:.1f}s")

    # --- 4. Core Views ---
    print("[4/5] Creating core views (v_annual_core, v_quarterly_core) ...")
    create_core_views(con)

    # --- 5. Checkpoint & Summary ---
    print("[5/5] Checkpointing DuckDB database ...")
    con.execute("CHECKPOINT")
    con.close()

    total_parquet_mb = sum(
        p.stat().st_size for p in [ANNUAL_PARQUET, QUARTERLY_PARQUET, OPENING_PARQUET, DICT_PARQUET]
    ) / 1024 / 1024
    db_mb = DB_PATH.stat().st_size / 1024 / 1024
    print(f"\n=== ALL DONE in {time.time() - t0:.1f}s ===")
    print(f"Output directory: {OUT_DIR}")
    print(f"  annual_financials.parquet          : {ANNUAL_PARQUET.stat().st_size / 1024 / 1024:7.1f} MB")
    print(f"  quarterly_financials.parquet       : {QUARTERLY_PARQUET.stat().st_size / 1024 / 1024:7.1f} MB")
    print(f"  quarterly_opening_restated.parquet : {OPENING_PARQUET.stat().st_size / 1024 / 1024:7.1f} MB")
    print(f"  field_dictionary.parquet / .csv    : {DICT_PARQUET.stat().st_size / 1024:7.1f} KB")
    print(f"  Total Parquet                      : {total_parquet_mb:7.1f} MB")
    print(f"  ashare_financials.duckdb           : {db_mb:7.1f} MB")


if __name__ == "__main__":
    main()

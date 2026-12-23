"""
中国城市统计年鉴数据（2000-2024 地级市面板）清洗与 Parquet / DuckDB 构建脚本

输入（只读，绝不修改原始文件）：
    <CITY_YEARBOOK_RAW_DIR>/中国城市数据面板数据（2000-2024年）.xlsx
    仅读取「原始数据」与「线性插值」两个 sheet；跳过「ARIMA填补(慎用)」。

输出（<CITY_YEARBOOK_OUT_DIR>/，默认相对路径 data/china_city_yearbook/）：
    - city_panel_raw.parquet          原始观测面板（7,425 行 × 211 列：6 维 + 205 指标，ZSTD）
    - city_panel_linear.parquet       线性插值面板（同结构；严格不篡改原始非空观测）
    - city_dim.parquet                297 个地级市行政区划维表
    - indicator_dictionary.parquet    205 个有效指标字典（含覆盖率、生命周期、口径预警）
    - indicator_dictionary.csv        同上，UTF-8-SIG（Excel 直接打开无乱码）
    - china_city_yearbook.duckdb     DuckDB 分析库（4 张表 + v_city_core / v_city_2024_active）

运行：
    python etl/city_yearbook/clean_city_pipeline.py
    输入/输出目录可通过环境变量 CITY_YEARBOOK_RAW_DIR、CITY_YEARBOOK_OUT_DIR 指定
    （默认 data/china_city_yearbook/raw、data/china_city_yearbook）。
    末列脏标注单元格默认整列剥离；如需校验其文本，可设 CITY_YEARBOOK_WATERMARK。
"""

from __future__ import annotations

import re
import os
import time
from pathlib import Path

import duckdb
import numpy as np
import openpyxl
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

RAW_DIR = Path(os.environ.get("CITY_YEARBOOK_RAW_DIR", "data/china_city_yearbook/raw"))
XLSX_PATH = Path(os.environ.get("CITY_YEARBOOK_XLSX", str(RAW_DIR / "中国城市数据面板数据（2000-2024年）.xlsx")))
OUT_DIR = Path(os.environ.get("CITY_YEARBOOK_OUT_DIR", "data/china_city_yearbook"))

RAW_PQ = OUT_DIR / "city_panel_raw.parquet"
LINEAR_PQ = OUT_DIR / "city_panel_linear.parquet"
DIM_PQ = OUT_DIR / "city_dim.parquet"
DICT_PQ = OUT_DIR / "indicator_dictionary.parquet"
DICT_CSV = OUT_DIR / "indicator_dictionary.csv"
DB_PATH = OUT_DIR / "china_city_yearbook.duckdb"

SHEET_RAW = "原始数据"
SHEET_LINEAR = "线性插值"
SHEET_ARIMA = "ARIMA填补(慎用)"  # 明确跳过，绝不读取

DIM_COLS = ["年份", "省份", "城市", "省份代码", "城市代码", "胡焕庸线"]
DROP_COLS = [
    "Unnamed: 214",                 # trailing unnamed column: stray non-numeric annotation cell in one row
    "工商税收(万元)",               # 100% 全空
    "城乡居民生活用电量(万千瓦时)",  # 100% 全空
    "居民人均生活用电量(千瓦小时)",  # 100% 全空
]

MUNICIPALITY_CODES = {"110000", "120000", "310000", "500000"}
EXPECTED_ROWS = 7425
EXPECTED_CITIES = 297
EXPECTED_INDICATORS = 205
EXPECTED_COLS = 211

# v_city_core 精选 36 个核心指标（6 维 + 36 指标 = 42 列）
CORE_INDICATORS = [
    # GDP 与产业结构（9）
    "地区生产总值(万元)",
    "第一产业增加值(万元)",
    "第二产业增加值(万元)",
    "第三产业增加值(万元)",
    "第一产业增加值占GDP比重(%)",
    "第二产业增加值占GDP比重(%)",
    "第三产业增加值占GDP比重(%)",
    "人均地区生产总值(元)",
    "地区生产总值增长率(%)",
    # 人口与城镇化（3）
    "户籍人口(万人)",
    "常住人口(万人)",
    "常住人口城镇化率(%)",
    # 财政 / 教育 / 科学（4）
    "地方财政一般预算内收入(万元)",
    "地方财政一般预算内支出(万元)",
    "科学支出(万元)",
    "教育支出(万元)",
    # 消费与金融（3）
    "社会消费品零售总额(万元)",
    "年末金融机构各项贷款余额(万元)",
    "年末金融机构存款余额(万元)",
    # 工业（2）
    "规模以上工业企业利润总额(万元)",
    "规模以上工业营业收入(万元)",
    # 对外贸易（2）
    "货物进口额(万元)",
    "货物出口额(万元)",
    # 创新（2）
    "专利授权数(件)",
    "发明专利授权数(件)",
    # 用电（2）
    "全年用电量(万千瓦时)",
    "工业用电(万千瓦时)",
    # 环境（4）
    "细颗粒物(PM2.5)年平均浓度(微克/立方米)",
    "工业二氧化硫排放量(吨)",
    "生活垃圾无害化处理率(%)",
    "污水处理厂集中处理率(%)",
    # 医疗（2）
    "医院、卫生院床位数(张)",
    "执业(助理)医师数(人)",
    # 社会保障（3）
    "城镇职工基本养老保险参保人数(人)",
    "职工基本医疗保险参保人数(人)",
    "失业保险参保人数(人)",
]
assert len(CORE_INDICATORS) == 36

SIX_2017_FOUR_CITY = {
    "第一产业增加值(万元)",
    "第二产业增加值(万元)",
    "第三产业增加值(万元)",
    "第一产业增加值占GDP比重(%)",
    "第二产业增加值占GDP比重(%)",
    "第三产业增加值占GDP比重(%)",
}

POP_NOTES = {
    "户籍人口(万人)": "口径预警：2020/2023/2024年无值（2021–2022年有值）；与常住人口年份交替，严禁直接混拼为连续人口序列",
    "常住人口(万人)": "口径预警：仅2020/2023/2024年有值（2021–2022年无值）；与户籍人口年份交替，严禁直接混拼为连续人口序列",
    "城镇户籍人口(万人)": "口径预警：仅2021–2022年有值（2023–2024年无值）",
    "城镇常住人口(万人)": "口径预警：仅2020年有值（2021–2024年无值）",
    "常住人口城镇化率(%)": "口径预警：仅2023–2024年有值（2023年起新增口径）",
}

PATENT_COLS = {"专利申请数(件)", "专利授权数(件)", "发明专利授权数(件)"}
AVIATION_COLS = {"民用航空客运量(人)", "民用航空货邮运量(吨)"}


def qident(name: str) -> str:
    """Escape a DuckDB SQL identifier with double quotes."""
    return '"' + name.replace('"', '""') + '"'


def read_sheet(wb, sheet_name: str) -> pd.DataFrame:
    """Stream one worksheet into a DataFrame, dropping fully blank rows."""
    ws = wb[sheet_name]
    it = ws.iter_rows(values_only=True)
    header_raw = list(next(it))
    header = [
        f"Unnamed: {i}" if (h is None or str(h).strip() == "") else str(h).strip()
        for i, h in enumerate(header_raw)
    ]
    assert len(header) == len(set(header)), f"Duplicate column names in sheet {sheet_name}"

    rows = []
    ncol = len(header)
    for row in it:
        if len(row) < ncol:
            row = tuple(row) + (None,) * (ncol - len(row))
        if all(v is None or (isinstance(v, str) and v.strip() == "") for v in row):
            continue
        rows.append(tuple(row[:ncol]))
    return pd.DataFrame(rows, columns=header)


def normalize_code(v, col: str) -> str:
    """Normalize province/city code to zero-padded 6-digit string."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        raise ValueError(f"Null code in column {col}")
    if isinstance(v, bool):
        raise ValueError(f"Boolean code in column {col}: {v!r}")
    if isinstance(v, (int, np.integer)):
        s = str(int(v))
    elif isinstance(v, (float, np.floating)):
        if not float(v).is_integer():
            raise ValueError(f"Non-integral code in column {col}: {v!r}")
        s = str(int(v))
    else:
        s = str(v).strip()
        if s.endswith(".0") and s[:-2].isdigit():
            s = s[:-2]
    if not s.isdigit():
        raise ValueError(f"Non-numeric code in column {col}: {v!r}")
    s = s.zfill(6)
    if len(s) != 6:
        raise ValueError(f"Code length != 6 in column {col}: {v!r}")
    return s


def clean_text(series: pd.Series, col: str) -> pd.Series:
    out = []
    for v in series:
        if v is None or (isinstance(v, float) and np.isnan(v)) or pd.isna(v):
            raise ValueError(f"Null text in column {col}")
        s = str(v).strip()
        if not s:
            raise ValueError(f"Blank text in column {col}")
        out.append(s)
    return pd.Series(out, index=series.index, dtype="object")


def strict_double(series: pd.Series, col: str, sheet_name: str) -> pd.Series:
    """Strictly convert an indicator column to float64; raise on dirty non-numeric data."""
    s = series.copy()
    if s.dtype == object:
        is_blank_str = s.map(lambda v: isinstance(v, str) and v.strip() == "")
        s = s.mask(is_blank_str, None)
        is_bool = s.map(lambda v: isinstance(v, bool))
        if is_bool.any():
            raise ValueError(f"Boolean value in indicator {col} ({sheet_name})")
        is_str = s.map(lambda v: isinstance(v, str))
        if is_str.any():
            parsed = pd.to_numeric(s[is_str], errors="coerce")
            bad = s[is_str][parsed.isna()]
            if len(bad) > 0:
                raise ValueError(
                    f"Non-numeric string in indicator {col} ({sheet_name}): {bad.iloc[0]!r}"
                )
    out = pd.to_numeric(s, errors="raise").astype("float64")
    if np.isinf(out.to_numpy()).any():
        raise ValueError(f"Infinite value in indicator {col} ({sheet_name})")
    return out


def clean_panel(df: pd.DataFrame, sheet_name: str) -> tuple[pd.DataFrame, list[str]]:
    """Clean one raw sheet into typed panel (without sorting yet)."""
    assert len(df) == EXPECTED_ROWS, f"{sheet_name}: expected {EXPECTED_ROWS} rows, got {len(df)}"
    for c in DROP_COLS:
        assert c in df.columns, f"{sheet_name}: missing expected dropped column {c}"

    # Validate dropped columns before dropping.
    # The trailing unnamed column carries one stray annotation cell; optional env
    # CITY_YEARBOOK_WATERMARK can pin the expected normalized text for stricter checks.
    wm = df["Unnamed: 214"]
    wm_vals = wm.dropna().astype(str).str.replace(" ", "", regex=False).tolist()
    assert wm.notna().sum() == 1, (
        f"{sheet_name}: expected exactly one stray annotation cell, got {wm.dropna().tolist()}"
    )
    expected_wm = os.environ.get("CITY_YEARBOOK_WATERMARK", "").strip()
    if expected_wm:
        assert wm_vals == [expected_wm], (
            f"{sheet_name}: unexpected trailing annotation cell content: {wm.dropna().tolist()}"
        )
    for c in DROP_COLS[1:]:
        assert df[c].notna().sum() == 0, f"{sheet_name}: expected fully-empty column {c}"

    df = df.drop(columns=DROP_COLS).copy()
    indicator_cols = [c for c in df.columns if c not in DIM_COLS]
    assert len(df.columns) == EXPECTED_COLS, f"{sheet_name}: expected {EXPECTED_COLS} cols, got {len(df.columns)}"
    assert len(indicator_cols) == EXPECTED_INDICATORS, (
        f"{sheet_name}: expected {EXPECTED_INDICATORS} indicators, got {len(indicator_cols)}"
    )

    # Dimensions
    yr_num = pd.to_numeric(df["年份"], errors="raise")
    if not (yr_num == yr_num.round()).all():
        raise ValueError(f"{sheet_name}: non-integer 年份")
    years = yr_num.astype("int32")
    assert years.between(2000, 2024).all(), f"{sheet_name}: 年份 outside 2000-2024"
    assert sorted(years.unique().tolist()) == list(range(2000, 2025)), f"{sheet_name}: year coverage incomplete"

    dims = pd.DataFrame(index=df.index)
    dims["年份"] = years
    dims["省份"] = clean_text(df["省份"], "省份")
    dims["城市"] = clean_text(df["城市"], "城市")
    dims["省份代码"] = pd.Series(
        [normalize_code(v, "省份代码") for v in df["省份代码"]], index=df.index, dtype="object"
    )
    dims["城市代码"] = pd.Series(
        [normalize_code(v, "城市代码") for v in df["城市代码"]], index=df.index, dtype="object"
    )
    dims["胡焕庸线"] = clean_text(df["胡焕庸线"], "胡焕庸线")
    assert set(dims["胡焕庸线"].unique()) <= {"东南侧", "西北侧"}, f"{sheet_name}: unexpected 胡焕庸线"

    indicator_data = {c: strict_double(df[c], c, sheet_name) for c in indicator_cols}
    out = pd.concat([dims, pd.DataFrame(indicator_data, index=df.index)], axis=1)

    # Key integrity checks
    assert not out.duplicated(subset=["城市代码", "年份"]).any(), f"{sheet_name}: duplicate (城市代码, 年份)"
    assert out["城市代码"].nunique() == EXPECTED_CITIES, f"{sheet_name}: city count != {EXPECTED_CITIES}"
    assert out["省份代码"].nunique() == 31, f"{sheet_name}: province count != 31"
    assert (out["省份代码"].str.len() == 6).all() and (out["城市代码"].str.len() == 6).all()
    assert (out["省份代码"].str.match(r"^\d{6}$")).all() and (out["城市代码"].str.match(r"^\d{6}$")).all()

    # One-to-one mappings
    assert out.groupby("城市代码")["城市"].nunique().max() == 1, f"{sheet_name}: city code maps to multiple names"
    assert out.groupby("城市")["城市代码"].nunique().max() == 1, f"{sheet_name}: city name maps to multiple codes"
    assert out.groupby("城市代码")["省份代码"].nunique().max() == 1, f"{sheet_name}: city maps to multiple provinces"
    assert out.groupby("城市代码")["胡焕庸线"].nunique().max() == 1, f"{sheet_name}: line varies by city"
    assert out.groupby("省份代码")["省份"].nunique().max() == 1, f"{sheet_name}: province code maps to multiple names"
    assert out.groupby("年份").size().eq(EXPECTED_CITIES).all(), f"{sheet_name}: unbalanced panel"

    return out, indicator_cols


def build_city_dim(raw: pd.DataFrame) -> pd.DataFrame:
    dim = (
        raw[["城市代码", "城市", "省份代码", "省份", "胡焕庸线"]]
        .drop_duplicates()
        .sort_values("城市代码")
        .reset_index(drop=True)
    )
    assert len(dim) == EXPECTED_CITIES, f"city_dim expected {EXPECTED_CITIES}, got {len(dim)}"
    assert dim["城市代码"].is_unique
    dim["是否直辖市"] = np.where(dim["城市代码"].isin(MUNICIPALITY_CODES), "是", "否")
    assert (dim.loc[dim["是否直辖市"] == "是", "城市"].tolist()) == ["北京市", "天津市", "上海市", "重庆市"]
    return dim[["城市代码", "城市", "省份代码", "省份", "胡焕庸线", "是否直辖市"]]


def parse_indicator_name(name: str) -> tuple[str, str]:
    """Split '指标名(单位)' into (metric_base, unit) using the trailing parentheses."""
    m = re.match(r"^(.*)\(([^()]*)\)\s*$", name)
    if not m:
        return name, ""
    return m.group(1).strip(), m.group(2).strip()


def build_quality_note(
    name: str,
    first_year: int,
    last_year: int,
    years_with_data: int,
    count_2024: int,
    rate_2024: float,
    status: str,
    year_counts: dict[int, int],
    rate_raw_all: float,
    rate_linear_all: float,
) -> str:
    notes: list[str] = []

    # 1) Explicit empirical-pitfall warnings
    if name in SIX_2017_FOUR_CITY:
        notes.append(
            "口径预警：2017年该指标仅京津沪渝4个直辖市有值（4/297），非单位错误"
            "（因2018年鉴仅公布市辖区口径）；2017年截面或跨期比较须剔除/慎用"
        )
    if name == "地区生产总值(万元)":
        notes.append("2017年样本异常：仅251/297城有值（46城缺失，与当年三产口径调整相关）")
    if name == "地区生产总值增长率(%)":
        notes.append("2017年样本异常：仅3城有值")
    if name in POP_NOTES:
        notes.append(POP_NOTES[name])
    if name in PATENT_COLS:
        notes.append(
            "样本扩围预警：2014–2016年仅8个城市有值（2014年前无数据），2017年起扩至283–291城；"
            "跨期比较须控制样本口径或固定样本"
        )
    if name in AVIATION_COLS:
        notes.append(
            "样本口径预警：仅约100–160个有机场城市有值，2013–2014年样本收缩至约60城（2015年后恢复）；"
            "不代表全样本"
        )

    # 2) Lifecycle / status
    if status == "discontinued_pre2020":
        notes.append(
            f"2020–2024年零真实观测（末值年份{last_year}，共{years_with_data}年有值）；"
            "ARIMA表存在外推至2024年的填补值，严禁当作真实观测用于近期回归"
        )
    elif status == "recent_partial":
        notes.append(
            f"2024年无观测（末值年份{last_year}，共{years_with_data}年有值）；"
            "线性插值不做区间外推，近两年研究慎用"
        )
    else:  # active_2024
        if years_with_data <= 4 or first_year >= 2020:
            notes.append(
                f"短序列预警：仅{first_year}–{last_year}年共{years_with_data}年有值，"
                "不宜做长面板/滞后项"
            )
        if count_2024 < EXPECTED_CITIES:
            notes.append(f"2024年覆盖{count_2024}/{EXPECTED_CITIES}城（{rate_2024:.1%}）")

    # 3) Whole-year internal gaps (within first~last year)
    if name not in POP_NOTES and first_year < last_year:
        missing_years = [y for y in range(first_year, last_year + 1) if year_counts.get(y, 0) == 0]
        if missing_years:
            notes.append(
                "年份缺口：" + "、".join(str(y) for y in missing_years)
                + "年整年无观测（线性插值仅补内部缺口，长缺口解释需谨慎）"
            )

    # 4) Large interpolation lift
    if rate_linear_all - rate_raw_all >= 0.08:
        notes.append(
            f"线性插值后全期覆盖率由{rate_raw_all:.1%}升至{rate_linear_all:.1%}，"
            "填补值依赖前后年份插值，稳健性检验建议使用原始表"
        )

    return "；".join(notes)


def build_dictionary(raw: pd.DataFrame, linear: pd.DataFrame, indicator_cols: list[str]) -> pd.DataFrame:
    years = raw["年份"].to_numpy(dtype=int)
    n_total = len(raw)
    mask_last10 = years >= 2015
    n_last10 = int(mask_last10.sum())
    mask_2024 = years == 2024

    records = []
    for order, name in enumerate(indicator_cols, start=1):
        r = raw[name].to_numpy(dtype=float)
        l = linear[name].to_numpy(dtype=float)
        r_nn = ~np.isnan(r)
        l_nn = ~np.isnan(l)
        r_years = sorted(set(years[r_nn].tolist()))
        assert r_years, f"Indicator {name} has no raw observations"
        first_year, last_year = int(r_years[0]), int(r_years[-1])
        years_with_data = len(r_years)
        year_counts = {int(y): int(c) for y, c in zip(*np.unique(years[r_nn], return_counts=True))}

        count_raw_all = int(r_nn.sum())
        rate_raw_all = count_raw_all / n_total
        rate_raw_2015_2024 = int(r_nn[mask_last10].sum()) / n_last10
        count_raw_2024 = int(r_nn[mask_2024].sum())
        rate_raw_2024 = count_raw_2024 / int(mask_2024.sum())
        rate_linear_all = int(l_nn.sum()) / n_total
        rate_linear_2015_2024 = int(l_nn[mask_last10].sum()) / n_last10
        count_linear_2024 = int(l_nn[mask_2024].sum())

        if count_raw_2024 > 0:
            status = "active_2024"
        elif last_year >= 2020:
            status = "recent_partial"
        else:
            status = "discontinued_pre2020"

        base, unit = parse_indicator_name(name)
        note = build_quality_note(
            name=name,
            first_year=first_year,
            last_year=last_year,
            years_with_data=years_with_data,
            count_2024=count_raw_2024,
            rate_2024=rate_raw_2024,
            status=status,
            year_counts=year_counts,
            rate_raw_all=rate_raw_all,
            rate_linear_all=rate_linear_all,
        )

        records.append(
            {
                "col_order": order,
                "indicator_name": name,
                "metric_base": base,
                "unit": unit,
                "first_year": first_year,
                "last_year": last_year,
                "years_with_data": years_with_data,
                "non_null_raw_all": count_raw_all,
                "rate_raw_all": round(rate_raw_all, 6),
                "rate_raw_2015_2024": round(rate_raw_2015_2024, 6),
                "count_raw_2024": count_raw_2024,
                "rate_raw_2024": round(rate_raw_2024, 6),
                "rate_linear_all": round(rate_linear_all, 6),
                "rate_linear_2015_2024": round(rate_linear_2015_2024, 6),
                "count_linear_2024": count_linear_2024,
                "status": status,
                "quality_note": note,
            }
        )

    df = pd.DataFrame(records)
    df["col_order"] = df["col_order"].astype("int32")
    df["first_year"] = df["first_year"].astype("int32")
    df["last_year"] = df["last_year"].astype("int32")
    df["years_with_data"] = df["years_with_data"].astype("int32")
    df["non_null_raw_all"] = df["non_null_raw_all"].astype("int64")
    df["count_raw_2024"] = df["count_raw_2024"].astype("int64")
    df["count_linear_2024"] = df["count_linear_2024"].astype("int64")
    for c in [
        "rate_raw_all",
        "rate_raw_2015_2024",
        "rate_raw_2024",
        "rate_linear_all",
        "rate_linear_2015_2024",
    ]:
        df[c] = df[c].astype("float64")
    assert len(df) == EXPECTED_INDICATORS
    assert df["indicator_name"].is_unique
    return df


def write_parquet(df: pd.DataFrame, path: Path):
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(table, path, compression="ZSTD", row_group_size=100000)


def create_views(con: duckdb.DuckDBPyConnection, indicator_cols: list[str], dict_df: pd.DataFrame):
    missing_core = [c for c in CORE_INDICATORS if c not in indicator_cols]
    assert not missing_core, f"Missing core indicators: {missing_core}"
    core_sel = ", ".join(qident(c) for c in DIM_COLS + CORE_INDICATORS)
    con.execute(f"CREATE OR REPLACE VIEW v_city_core AS SELECT {core_sel} FROM city_panel_raw")

    active_cols = dict_df.loc[dict_df["status"] == "active_2024"].sort_values("col_order")["indicator_name"].tolist()
    assert len(active_cols) == 71, f"Expected 71 active_2024 indicators, got {len(active_cols)}"
    active_sel = ", ".join(qident(c) for c in DIM_COLS + active_cols)
    con.execute(f"CREATE OR REPLACE VIEW v_city_2024_active AS SELECT {active_sel} FROM city_panel_raw")
    return len(DIM_COLS + CORE_INDICATORS), len(DIM_COLS + active_cols)


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Input : {XLSX_PATH}")
    print(f"Output: {OUT_DIR}")

    # --- 0. Remove stale DB to avoid leftover state on rerun ---
    for p in (DB_PATH, Path(str(DB_PATH) + ".wal")):
        if p.exists():
            p.unlink()

    # --- 1. Read Excel (only 原始数据 & 线性插值; ARIMA sheet never accessed) ---
    print("\n[1/6] Reading Excel sheets 原始数据 / 线性插值 (skipping ARIMA填补(慎用)) ...")
    t1 = time.time()
    wb = openpyxl.load_workbook(XLSX_PATH, read_only=True, data_only=True)
    try:
        assert SHEET_RAW in wb.sheetnames and SHEET_LINEAR in wb.sheetnames
        raw_in = read_sheet(wb, SHEET_RAW)
        lin_in = read_sheet(wb, SHEET_LINEAR)
        assert SHEET_ARIMA in wb.sheetnames  # present in source, intentionally not loaded
    finally:
        wb.close()
    print(f"      Loaded raw={raw_in.shape}, linear={lin_in.shape} in {time.time() - t1:.1f}s")

    # --- 2. Clean & standardize ---
    print("[2/6] Cleaning schema, codes, types and validating integrity ...")
    t2 = time.time()
    raw, indicator_cols = clean_panel(raw_in, SHEET_RAW)
    lin_src, lin_ind_cols = clean_panel(lin_in, SHEET_LINEAR)
    assert lin_ind_cols == indicator_cols, "Indicator columns differ between raw and linear sheets"

    raw = raw.sort_values(["城市代码", "年份"]).reset_index(drop=True)
    lin_src = lin_src.sort_values(["城市代码", "年份"]).reset_index(drop=True)

    # Keys & dimension attributes must align row-for-row
    assert raw["城市代码"].equals(lin_src["城市代码"]) and raw["年份"].equals(lin_src["年份"])
    for c in ["省份", "城市", "省份代码", "胡焕庸线"]:
        assert raw[c].equals(lin_src[c]), f"Dimension column {c} differs between raw and linear sheets"

    # Enforce non-destructive linear table: raw observations always win
    linear = raw.copy()
    repaired = []
    filled_cells = 0
    for c in indicator_cols:
        r = raw[c].to_numpy(dtype=float)
        l = lin_src[c].to_numpy(dtype=float)
        r_nn = ~np.isnan(r)
        l_nn = ~np.isnan(l)
        bad = r_nn & (~l_nn | (np.abs(np.where(l_nn, r - l, 0.0)) > 1e-12))
        if bad.any():
            idx = np.flatnonzero(bad)
            for i in idx:
                repaired.append(
                    {
                        "城市代码": raw.at[i, "城市代码"],
                        "城市": raw.at[i, "城市"],
                        "年份": int(raw.at[i, "年份"]),
                        "indicator": c,
                        "raw_value": float(r[i]),
                        "linear_sheet_value": None if np.isnan(l[i]) else float(l[i]),
                    }
                )
        filled_cells += int((~r_nn & l_nn).sum())
        linear[c] = np.where(r_nn, r, l).astype("float64")

    # Validate final linear invariants
    for c in indicator_cols:
        r = raw[c].to_numpy(dtype=float)
        l = linear[c].to_numpy(dtype=float)
        r_nn = ~np.isnan(r)
        assert not np.isnan(l[r_nn]).any(), f"Linear nulled raw value in {c}"
        assert np.allclose(l[r_nn], r[r_nn], rtol=0, atol=0), f"Linear altered raw value in {c}"
        src_nn = ~np.isnan(lin_src[c].to_numpy(dtype=float))
        assert not np.isnan(l[~r_nn & src_nn]).any(), f"Linear lost filled value in {c}"
        assert np.isnan(l[~r_nn & ~src_nn]).all(), f"Linear invented value in {c}"

    print(f"      Cleaned panel: {raw.shape[0]:,} rows × {raw.shape[1]} cols ({len(indicator_cols)} indicators)")
    print(f"      Linear sheet fills where raw is NULL: {filled_cells:,} cells")
    print(f"      Repaired non-destructive overrides (raw wins): {len(repaired)} cell(s)")
    for item in repaired:
        print(f"        - {item['年份']} {item['城市']} [{item['indicator']}]: raw={item['raw_value']} vs linear_sheet={item['linear_sheet_value']} -> kept raw")
    print(f"      Done in {time.time() - t2:.1f}s")

    # --- 3. City dimension & indicator dictionary ---
    print("[3/6] Building city_dim and indicator_dictionary ...")
    t3 = time.time()
    city_dim = build_city_dim(raw)
    dictionary = build_dictionary(raw, linear, indicator_cols)
    status_counts = dictionary["status"].value_counts().to_dict()
    print(f"      city_dim: {len(city_dim)} cities (municipalities={int((city_dim['是否直辖市'] == '是').sum())})")
    print(
        f"      indicator_dictionary: {len(dictionary)} indicators | "
        f"active_2024={status_counts.get('active_2024', 0)}, "
        f"recent_partial={status_counts.get('recent_partial', 0)}, "
        f"discontinued_pre2020={status_counts.get('discontinued_pre2020', 0)}"
    )
    print(f"      Done in {time.time() - t3:.1f}s")

    # --- 4. Write Parquet files ---
    print("[4/6] Writing Parquet files (ZSTD) ...")
    t4 = time.time()
    write_parquet(raw, RAW_PQ)
    write_parquet(linear, LINEAR_PQ)
    write_parquet(city_dim, DIM_PQ)
    write_parquet(dictionary, DICT_PQ)
    dictionary.to_csv(DICT_CSV, index=False, encoding="utf-8-sig")
    print(f"      Done in {time.time() - t4:.1f}s")

    # --- 5. Build DuckDB database ---
    print("[5/6] Building DuckDB database & views ...")
    t5 = time.time()
    con = duckdb.connect(str(DB_PATH))
    con.execute("PRAGMA threads=8")
    con.execute(
        f"CREATE TABLE city_panel_raw AS SELECT * FROM read_parquet('{RAW_PQ.as_posix()}') ORDER BY \"城市代码\", \"年份\""
    )
    con.execute(
        f"CREATE TABLE city_panel_linear AS SELECT * FROM read_parquet('{LINEAR_PQ.as_posix()}') ORDER BY \"城市代码\", \"年份\""
    )
    con.execute(
        f"CREATE TABLE city_dim AS SELECT * FROM read_parquet('{DIM_PQ.as_posix()}') ORDER BY \"城市代码\""
    )
    con.execute(
        f"CREATE TABLE indicator_dictionary AS SELECT * FROM read_parquet('{DICT_PQ.as_posix()}') ORDER BY col_order"
    )
    core_cols, active_cols = create_views(con, indicator_cols, dictionary)
    con.execute("CHECKPOINT")
    con.close()
    print(f"      Tables: city_panel_raw, city_panel_linear, city_dim, indicator_dictionary")
    print(f"      Views : v_city_core ({core_cols} cols), v_city_2024_active ({active_cols} cols)")
    print(f"      Done in {time.time() - t5:.1f}s")

    # --- 6. Summary ---
    print("[6/6] Summary")
    for p in (RAW_PQ, LINEAR_PQ, DIM_PQ, DICT_PQ, DICT_CSV, DB_PATH):
        size = p.stat().st_size
        unit = "MB" if size >= 1024 * 1024 else "KB"
        val = size / (1024 * 1024) if unit == "MB" else size / 1024
        print(f"      {p.name:<32} {val:8.2f} {unit}")
    print(f"\n=== PIPELINE COMPLETED in {time.time() - t0:.1f}s ===")


if __name__ == "__main__":
    main()

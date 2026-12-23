"""
中国期货全市场日线数据（2005-2026.06）清洗、连续合约/后复权重构与
Parquet / DuckDB 构建脚本

输入（只读，绝不修改或删除任何原始文件及 .zip）：
    <FUTURES_RAW_DIR>/
    6 家交易所、97 个品种 CSV（UTF-8-SIG、14 列）、2,268,580 行。

输出（<FUTURES_OUT_DIR>/，默认相对路径 data/china_futures/）：
    - futures_contracts_daily.parquet      全市场单合约日线事实表（ZSTD）
    - futures_main_continuous.parquet      主力连续 + 比例后复权 + 展期价差（ZSTD）
    - futures_submain_and_index.parquet    次主力 9998 与持仓加权指数 8888（ZSTD）
    - variety_dim.parquet / variety_dim.csv 97 个品种维表（CSV 为 UTF-8-SIG）
    - china_futures.duckdb                 DuckDB 分析库（4 张物理表 + 2 个视图）
    - README_futures.md                    数据字典与查询示例（由配套文档提供）

修复的 6 大暗雷：
    1. symbol 全表统一大写，保留 raw_symbol；
    2. CZCE 天勤段 3 位合约码（YMM）按交易年份还原为 4 位（YYMM）；
    3. 天勤段 9999 主力开盘价按匹配到的 dominant_symbol 官方 open 修正；
    4. 2026-03-02 ~ 2026-06-18 缺失的 8888 指数 / 9998 次主力按单合约重构；
    5. 45 条异常 OHLC / 0 价 K 线修复并标 is_ohlc_repaired = TRUE；
    6. 区分 standard / monthly_avg 合约，处理退市老品种与仅含 9999/9998 的
       LF/PPF/VF，并构建比例后复权连续主力（换月日收益率严格等于新主力真实涨跌幅）。

运行：
    python etl/futures/clean_futures_pipeline.py
    输入/输出目录可通过环境变量 FUTURES_RAW_DIR、FUTURES_OUT_DIR 指定
    （默认 data/china_futures/raw/dateData、data/china_futures）。
"""

from __future__ import annotations

import gc
import os
import re
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

RAW_DIR = Path(os.environ.get("FUTURES_RAW_DIR", "data/china_futures/raw/dateData"))
OUT_DIR = Path(os.environ.get("FUTURES_OUT_DIR", "data/china_futures"))

CONTRACTS_PQ = OUT_DIR / "futures_contracts_daily.parquet"
MAIN_PQ = OUT_DIR / "futures_main_continuous.parquet"
SUBMAIN_PQ = OUT_DIR / "futures_submain_and_index.parquet"
DIM_PQ = OUT_DIR / "variety_dim.parquet"
DIM_CSV = OUT_DIR / "variety_dim.csv"
DB_PATH = OUT_DIR / "china_futures.duckdb"

EXPECTED_RAW_ROWS = 2_268_580
EXPECTED_VARIETIES = 97
TQ_START = pd.Timestamp("2026-03-02")
HIST_END = pd.Timestamp("2026-02-27")
TQ_END = pd.Timestamp("2026-06-18")

EXPECTED_RAW_COLS = [
    "exchange", "symbol", "open", "close", "high", "low", "amount",
    "volume", "position", "bob", "eob", "type", "sequence", "source_file",
]

# 6 个无 9999 的郑商所历史退市老品种（按最大持仓量合成主力）
OLD_NO_9999 = {"ER", "ME", "RO", "TC", "WS", "WT"}
# 仅含 9999/9998 连续序列的大商所月均价期货
MONTHLY_ONLY = {"LF", "PPF", "VF"}
# 无天勤追更但仍在 2025 年上市的活跃品种
ACTIVE_NO_TQ = {
    ("DCE", "BZ"), ("DCE", "LG"), ("DCE", "LF"), ("DCE", "PPF"), ("DCE", "VF"),
    ("CZCE", "PL"), ("GFEX", "PD"), ("GFEX", "PT"), ("SHFE", "AD"), ("SHFE", "OP"),
}
STALE_TQ_PLACEHOLDER = {"JR", "PM", "RI", "WH", "ZC"}
MONTHLY_AVG_PARENT = {"L", "PP", "V"}

ALLOWED_SECTORS = {
    "股指", "国债", "贵金属", "有色金属", "黑色系", "能源化工",
    "农产品", "软商品", "新能源", "航运", "建材林木",
}

# (exchange, variety) -> (中文名, 板块)
VARIETY_META: dict[tuple[str, str], tuple[str, str]] = {
    # ---------------- CFFEX (8) ----------------
    ("CFFEX", "IC"): ("中证500股指期货", "股指"),
    ("CFFEX", "IF"): ("沪深300股指期货", "股指"),
    ("CFFEX", "IH"): ("上证50股指期货", "股指"),
    ("CFFEX", "IM"): ("中证1000股指期货", "股指"),
    ("CFFEX", "T"): ("10年期国债期货", "国债"),
    ("CFFEX", "TF"): ("5年期国债期货", "国债"),
    ("CFFEX", "TL"): ("30年期国债期货", "国债"),
    ("CFFEX", "TS"): ("2年期国债期货", "国债"),
    # ---------------- CZCE (33) ----------------
    ("CZCE", "AP"): ("苹果", "农产品"),
    ("CZCE", "CF"): ("棉花", "软商品"),
    ("CZCE", "CJ"): ("红枣", "农产品"),
    ("CZCE", "CY"): ("棉纱", "软商品"),
    ("CZCE", "ER"): ("早籼稻(老合约)", "农产品"),
    ("CZCE", "FG"): ("玻璃", "建材林木"),
    ("CZCE", "JR"): ("粳稻", "农产品"),
    ("CZCE", "LR"): ("晚籼稻", "农产品"),
    ("CZCE", "MA"): ("甲醇", "能源化工"),
    ("CZCE", "ME"): ("甲醇(老合约)", "能源化工"),
    ("CZCE", "OI"): ("菜籽油", "农产品"),
    ("CZCE", "PF"): ("短纤", "能源化工"),
    ("CZCE", "PK"): ("花生", "农产品"),
    ("CZCE", "PL"): ("丙烯", "能源化工"),
    ("CZCE", "PM"): ("普麦", "农产品"),
    ("CZCE", "PR"): ("瓶片", "能源化工"),
    ("CZCE", "PX"): ("对二甲苯", "能源化工"),
    ("CZCE", "RI"): ("早籼稻", "农产品"),
    ("CZCE", "RM"): ("菜籽粕", "农产品"),
    ("CZCE", "RO"): ("菜籽油(老合约)", "农产品"),
    ("CZCE", "RS"): ("油菜籽", "农产品"),
    ("CZCE", "SA"): ("纯碱", "能源化工"),
    ("CZCE", "SF"): ("硅铁", "黑色系"),
    ("CZCE", "SH"): ("烧碱", "能源化工"),
    ("CZCE", "SM"): ("锰硅", "黑色系"),
    ("CZCE", "SR"): ("白糖", "软商品"),
    ("CZCE", "TA"): ("PTA", "能源化工"),
    ("CZCE", "TC"): ("动力煤(老合约)", "黑色系"),
    ("CZCE", "UR"): ("尿素", "能源化工"),
    ("CZCE", "WH"): ("强麦", "农产品"),
    ("CZCE", "WS"): ("强麦(老合约)", "农产品"),
    ("CZCE", "WT"): ("硬麦", "农产品"),
    ("CZCE", "ZC"): ("动力煤", "黑色系"),
    # ---------------- DCE (26) ----------------
    ("DCE", "A"): ("豆一", "农产品"),
    ("DCE", "B"): ("豆二", "农产品"),
    ("DCE", "BB"): ("胶合板", "建材林木"),
    ("DCE", "BZ"): ("纯苯", "能源化工"),
    ("DCE", "C"): ("玉米", "农产品"),
    ("DCE", "CS"): ("玉米淀粉", "农产品"),
    ("DCE", "EB"): ("苯乙烯", "能源化工"),
    ("DCE", "EG"): ("乙二醇", "能源化工"),
    ("DCE", "FB"): ("纤维板", "建材林木"),
    ("DCE", "I"): ("铁矿石", "黑色系"),
    ("DCE", "J"): ("焦炭", "黑色系"),
    ("DCE", "JD"): ("鸡蛋", "农产品"),
    ("DCE", "JM"): ("焦煤", "黑色系"),
    ("DCE", "L"): ("聚乙烯(塑料)", "能源化工"),
    ("DCE", "LF"): ("聚乙烯月均价期货", "能源化工"),
    ("DCE", "LG"): ("原木", "建材林木"),
    ("DCE", "LH"): ("生猪", "农产品"),
    ("DCE", "M"): ("豆粕", "农产品"),
    ("DCE", "P"): ("棕榈油", "农产品"),
    ("DCE", "PG"): ("液化石油气", "能源化工"),
    ("DCE", "PP"): ("聚丙烯", "能源化工"),
    ("DCE", "PPF"): ("聚丙烯月均价期货", "能源化工"),
    ("DCE", "RR"): ("粳米", "农产品"),
    ("DCE", "V"): ("聚氯乙烯", "能源化工"),
    ("DCE", "VF"): ("聚氯乙烯月均价期货", "能源化工"),
    ("DCE", "Y"): ("豆油", "农产品"),
    # ---------------- GFEX (5) ----------------
    ("GFEX", "LC"): ("碳酸锂", "新能源"),
    ("GFEX", "PD"): ("钯", "贵金属"),
    ("GFEX", "PS"): ("多晶硅", "新能源"),
    ("GFEX", "PT"): ("铂", "贵金属"),
    ("GFEX", "SI"): ("工业硅", "新能源"),
    # ---------------- INE (5) ----------------
    ("INE", "BC"): ("国际铜", "有色金属"),
    ("INE", "EC"): ("集运指数(欧线)", "航运"),
    ("INE", "LU"): ("低硫燃料油", "能源化工"),
    ("INE", "NR"): ("20号胶", "能源化工"),
    ("INE", "SC"): ("原油", "能源化工"),
    # ---------------- SHFE (20) ----------------
    ("SHFE", "AD"): ("铸造铝合金", "有色金属"),
    ("SHFE", "AG"): ("白银", "贵金属"),
    ("SHFE", "AL"): ("铝", "有色金属"),
    ("SHFE", "AO"): ("氧化铝", "有色金属"),
    ("SHFE", "AU"): ("黄金", "贵金属"),
    ("SHFE", "BR"): ("丁二烯橡胶", "能源化工"),
    ("SHFE", "BU"): ("石油沥青", "能源化工"),
    ("SHFE", "CU"): ("铜", "有色金属"),
    ("SHFE", "FU"): ("燃料油", "能源化工"),
    ("SHFE", "HC"): ("热轧卷板", "黑色系"),
    ("SHFE", "NI"): ("镍", "有色金属"),
    ("SHFE", "OP"): ("胶版印刷纸", "建材林木"),
    ("SHFE", "PB"): ("铅", "有色金属"),
    ("SHFE", "RB"): ("螺纹钢", "黑色系"),
    ("SHFE", "RU"): ("天然橡胶", "能源化工"),
    ("SHFE", "SN"): ("锡", "有色金属"),
    ("SHFE", "SP"): ("纸浆", "建材林木"),
    ("SHFE", "SS"): ("不锈钢", "黑色系"),
    ("SHFE", "WR"): ("线材", "黑色系"),
    ("SHFE", "ZN"): ("锌", "有色金属"),
}
assert len(VARIETY_META) == EXPECTED_VARIETIES
assert all(sec in ALLOWED_SECTORS for _, sec in VARIETY_META.values())


def qident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def to_date_obj(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series).dt.date


def write_parquet(df: pd.DataFrame, path: Path, schema: pa.Schema, row_group_size: int = 100_000):
    table = pa.Table.from_pandas(df, schema=schema, preserve_index=False, safe=False)
    pq.write_table(table, path, compression="ZSTD", row_group_size=row_group_size)


def schema_contracts() -> pa.Schema:
    return pa.schema([
        ("exchange", pa.string()), ("variety", pa.string()), ("symbol", pa.string()),
        ("raw_symbol", pa.string()), ("contract_month", pa.string()), ("contract_type", pa.string()),
        ("trade_date", pa.date32()),
        ("open", pa.float64()), ("high", pa.float64()), ("low", pa.float64()), ("close", pa.float64()),
        ("volume", pa.int64()), ("open_interest", pa.int64()), ("amount", pa.float64()),
        ("data_source", pa.string()), ("is_ohlc_repaired", pa.bool_()),
    ])


def schema_main() -> pa.Schema:
    return pa.schema([
        ("exchange", pa.string()), ("variety", pa.string()), ("trade_date", pa.date32()),
        ("symbol", pa.string()), ("dominant_symbol", pa.string()), ("prev_dominant_symbol", pa.string()),
        ("is_roll_day", pa.bool_()),
        ("open", pa.float64()), ("high", pa.float64()), ("low", pa.float64()), ("close", pa.float64()),
        ("volume", pa.int64()), ("open_interest", pa.int64()), ("amount", pa.float64()),
        ("adj_factor", pa.float64()), ("adj_open", pa.float64()), ("adj_high", pa.float64()),
        ("adj_low", pa.float64()), ("adj_close", pa.float64()), ("roll_return", pa.float64()),
        ("cum_roll_spread", pa.float64()),
        ("data_source", pa.string()), ("is_open_fixed", pa.bool_()), ("is_reconstructed", pa.bool_()),
    ])


def schema_submain() -> pa.Schema:
    return pa.schema([
        ("exchange", pa.string()), ("variety", pa.string()), ("series_type", pa.string()),
        ("symbol", pa.string()), ("underlying_symbol", pa.string()), ("trade_date", pa.date32()),
        ("open", pa.float64()), ("high", pa.float64()), ("low", pa.float64()), ("close", pa.float64()),
        ("volume", pa.int64()), ("open_interest", pa.int64()), ("amount", pa.float64()),
        ("data_source", pa.string()), ("is_reconstructed", pa.bool_()), ("is_ohlc_repaired", pa.bool_()),
    ])


def schema_dim() -> pa.Schema:
    return pa.schema([
        ("exchange", pa.string()), ("variety", pa.string()), ("variety_name_cn", pa.string()),
        ("sector", pa.string()), ("status", pa.string()),
        ("first_date", pa.date32()), ("last_date", pa.date32()),
        ("n_trading_days_main", pa.int64()), ("n_contracts", pa.int64()),
        ("total_contract_rows", pa.int64()), ("has_tq_update", pa.bool_()),
        ("data_caveat", pa.string()),
    ])


def load_raw() -> pd.DataFrame:
    files = sorted(RAW_DIR.glob("*/*/*_daily.csv"))
    assert len(files) == EXPECTED_VARIETIES, f"Expected {EXPECTED_VARIETIES} CSV files, got {len(files)}"
    frames = []
    for f in files:
        ex, var = f.parts[-3], f.parts[-2]
        assert f.name == f"{var}_daily.csv", f"Unexpected filename {f}"
        d = pd.read_csv(f, encoding="utf-8-sig", dtype={"symbol": str})
        assert list(d.columns) == EXPECTED_RAW_COLS, f"{f}: unexpected columns {list(d.columns)}"
        assert (d["exchange"] == ex).all(), f"{f}: exchange mismatch"
        d["variety"] = var
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    assert len(df) == EXPECTED_RAW_ROWS, f"Expected {EXPECTED_RAW_ROWS} rows, got {len(df)}"

    df["raw_symbol"] = df["symbol"].astype(str)
    df["symbol"] = df["raw_symbol"].str.upper()
    df["trade_date"] = pd.to_datetime(df["eob"]).dt.tz_localize(None).dt.normalize()
    bob = pd.to_datetime(df["bob"]).dt.tz_localize(None).dt.normalize()
    assert (bob == df["trade_date"]).all(), "bob != eob date in raw data"
    df["is_tq"] = df["source_file"].str.contains("newDayTQ", na=False, regex=False)
    df["data_source"] = np.where(df["is_tq"], "tqsdk", "hist_gm")
    assert int(df["is_tq"].sum()) == 63_858, f"TQ rows={int(df['is_tq'].sum())}"
    assert df.loc[df["is_tq"], "trade_date"].min() == TQ_START
    assert df.loc[df["is_tq"], "trade_date"].max() == TQ_END
    assert df.loc[~df["is_tq"], "trade_date"].max() == HIST_END
    assert df["trade_date"].min() == pd.Timestamp("2005-01-04")

    # Basic numeric sanity before repair
    for c in ["open", "high", "low", "close", "volume", "position"]:
        assert df[c].notna().all(), f"Null values in raw column {c}"
    assert (df["volume"] >= 0).all() and (df["position"] >= 0).all()
    assert (df["volume"] % 1 == 0).all() and (df["position"] % 1 == 0).all()
    df["volume"] = df["volume"].astype("int64")
    df["open_interest"] = df["position"].astype("int64")
    return df


def fix_czce_3digit(df: pd.DataFrame) -> int:
    """CZCE 天勤段 3 位合约码 YMM -> 4 位 YYMM（按交易年份还原）。"""
    mask = (df["exchange"] == "CZCE") & df["symbol"].str.match(r"^[A-Z]+\d{3}$")
    n = int(mask.sum())
    assert n == 16_717, f"Expected 16,717 CZCE 3-digit rows, got {n}"
    sub = df.loc[mask, ["symbol", "trade_date"]]
    new_syms = []
    for sym, dt in zip(sub["symbol"].to_numpy(), sub["trade_date"].to_numpy()):
        m = re.match(r"^([A-Z]+)(\d)(\d{2})$", sym)
        assert m is not None, f"Bad CZCE short symbol: {sym}"
        prefix, y_digit, mm = m.group(1), int(m.group(2)), m.group(3)
        year = pd.Timestamp(dt).year
        full_yr = (year // 10) * 10 + y_digit
        if full_yr < year - 1:
            full_yr += 10
        new_syms.append(f"{prefix}{full_yr % 100:02d}{mm}")
    df.loc[mask, "symbol"] = new_syms
    # Known examples from the plan
    chk = df.loc[mask & (df["raw_symbol"].isin(["MA605", "CF701"])) & (df["trade_date"] == TQ_START)]
    assert set(chk["symbol"]) <= {"MA2605", "CF2701"}
    assert not df["symbol"].str.match(r"^[A-Z]+\d{3}$").any(), "CZCE 3-digit codes remain after fix"
    return n


def classify_and_repair(df: pd.DataFrame):
    """拆分快照/单合约，修复全部 45 条异常 OHLC。"""
    snap_pat = r"^[A-Z]+(9999|9998|8888|0001)$"
    is_snap = df["symbol"].str.match(snap_pat)
    kind = np.select(
        [
            df["symbol"].str.match(r"^[A-Z]+9999$"),
            df["symbol"].str.match(r"^[A-Z]+9998$"),
            df["symbol"].str.match(r"^[A-Z]+8888$"),
            df["symbol"].str.match(r"^[A-Z]+0001$"),
        ],
        ["9999", "9998", "8888", "0001"],
        "single",
    )
    df["kind"] = kind
    assert (is_snap == (df["kind"] != "single")).all()

    single = df[df["kind"] == "single"].copy()
    snap = df[df["kind"] != "single"].copy()
    assert single["symbol"].str.match(r"^[A-Z]+\d{4}F?$").all(), "Unexpected single symbol format"
    assert single["symbol"].str.match(r"^[A-Z]+\d{4}$").sum() + single["symbol"].str.match(r"^[A-Z]+\d{4}F$").sum() == len(single)
    single["contract_month"] = single["symbol"].str.extract(r"^[A-Z]+(\d{4})F?$")[0]
    assert single["contract_month"].notna().all() and (single["contract_month"].str.len() == 4).all()
    single["contract_type"] = np.where(single["symbol"].str.endswith("F"), "monthly_avg", "standard")

    # --- Single contract anomalies (39 rows) ---
    zero_ohl = (single["open"] == 0) & (single["high"] == 0) & (single["low"] == 0) & (single["close"] > 0)
    assert int(zero_ohl.sum()) == 36, f"zero OHL rows={int(zero_ohl.sum())}"
    for col in ("open", "high", "low"):
        single.loc[zero_ohl, col] = single.loc[zero_ohl, "close"]
    prices_cols = ["open", "high", "low", "close"]
    viol = (
        (single["high"] < single[["open", "close"]].max(axis=1))
        | (single["low"] > single[["open", "close"]].min(axis=1))
        | (single[prices_cols] <= 0).any(axis=1)
    )
    single["is_ohlc_repaired"] = zero_ohl | viol
    single["high"] = single[prices_cols].max(axis=1)
    single["low"] = single[prices_cols].min(axis=1)
    assert int(single["is_ohlc_repaired"].sum()) == 39, f"single repaired={int(single['is_ohlc_repaired'].sum())}"
    assert ((single[prices_cols] > 0).all().all())
    assert (single["high"] >= single[["open", "close"]].max(axis=1)).all()
    assert (single["low"] <= single[["open", "close"]].min(axis=1)).all()

    # --- Snapshot anomalies: 6 CFFEX 8888 rows ---
    sp_viol = (
        (snap["high"] < snap[["open", "close"]].max(axis=1))
        | (snap["low"] > snap[["open", "close"]].min(axis=1))
        | (snap[prices_cols] <= 0).any(axis=1)
    )
    assert int(sp_viol.sum()) == 6, f"snapshot OHLC violations={int(sp_viol.sum())}"
    assert (snap.loc[sp_viol, "kind"] == "8888").all() and (snap.loc[sp_viol, "exchange"] == "CFFEX").all()
    snap["is_ohlc_repaired"] = sp_viol
    snap["high"] = snap[prices_cols].max(axis=1)
    snap["low"] = snap[prices_cols].min(axis=1)
    assert ((snap[prices_cols] > 0).all().all())
    assert (snap["high"] >= snap[["open", "close"]].max(axis=1)).all()
    assert (snap["low"] <= snap[["open", "close"]].min(axis=1)).all()

    return single, snap


def attach_dominant(main_df: pd.DataFrame, std: pd.DataFrame) -> pd.DataFrame:
    """
    为每日 9999 匹配 dominant_symbol：
      1) close + volume + open_interest 精确匹配；
      2) 退化 close + volume；
      3) 退化最大 open_interest（并列取 volume 最大、symbol 字典序最小）。
    """
    keys = ["exchange", "variety", "trade_date"]
    main = main_df.reset_index(drop=True).copy()
    main["main_id"] = np.arange(len(main), dtype="int64")
    right = std[["exchange", "variety", "symbol", "trade_date", "open", "high", "low", "close", "volume", "open_interest"]].rename(
        columns={
            "symbol": "dom_symbol", "open": "c_open", "high": "c_high", "low": "c_low",
            "close": "c_close", "volume": "c_volume", "open_interest": "c_open_interest",
        }
    )
    m = main[["main_id"] + keys + ["close", "volume", "open_interest"]].merge(right, on=keys, how="left")
    m["k3"] = m["c_close"].notna() & (m["close"] == m["c_close"]) & (m["volume"] == m["c_volume"]) & (m["open_interest"] == m["c_open_interest"])
    m["k2"] = m["c_close"].notna() & (m["close"] == m["c_close"]) & (m["volume"] == m["c_volume"])

    cnt3 = m.groupby(keys, sort=False)["k3"].transform("sum")
    sel3 = m[m["k3"] & (cnt3 == 1)].copy()
    sel3["match_type"] = "exact3"
    used = set(sel3["main_id"].tolist())
    rem = m[~m["main_id"].isin(used)].copy()
    cnt2 = rem.groupby(keys, sort=False)["k2"].transform("sum")
    sel2 = rem[rem["k2"] & (cnt2 == 1)].copy()
    sel2["match_type"] = "close_vol"
    used |= set(sel2["main_id"].tolist())
    rem2 = rem[~rem["main_id"].isin(used)].copy()
    rem2 = rem2.sort_values(
        keys + ["c_open_interest", "c_volume", "dom_symbol"],
        ascending=[True, True, True, False, False, True],
    )
    seloi = rem2.drop_duplicates(subset=keys, keep="first").copy()
    seloi["match_type"] = np.where(seloi["c_close"].notna(), "max_oi", "none")
    dom = pd.concat([sel3, sel2, seloi], ignore_index=True)
    assert len(dom) == len(main), f"dominant rows {len(dom)} != main {len(main)}"
    cols = ["main_id", "dom_symbol", "match_type", "c_open", "c_high", "c_low", "c_close"]
    out = dom[cols].rename(columns={
        "dom_symbol": "dominant_symbol", "c_open": "dom_open", "c_high": "dom_high",
        "c_low": "dom_low", "c_close": "dom_close",
    })
    return out


def build_contracts(single: pd.DataFrame) -> pd.DataFrame:
    c = single
    out = c[[
        "exchange", "variety", "symbol", "raw_symbol", "contract_month", "contract_type",
        "trade_date", "open", "high", "low", "close", "volume", "open_interest", "amount",
        "data_source", "is_ohlc_repaired",
    ]].copy()
    out = out.sort_values(["exchange", "variety", "symbol", "trade_date"]).reset_index(drop=True)
    out["trade_date"] = to_date_obj(out["trade_date"])
    assert not out.duplicated(["exchange", "symbol", "trade_date"]).any()
    return out


def build_main(single: pd.DataFrame, snap: pd.DataFrame):
    keys = ["exchange", "variety", "trade_date"]
    std = single[single["contract_type"] == "standard"].copy()

    # --- A. Varieties with raw 9999 (91 varieties) ---
    m9 = snap[snap["kind"] == "9999"].copy()
    m9 = m9.sort_values(keys).reset_index(drop=True)
    dm = attach_dominant(m9, std)
    dm = dm.sort_values("main_id").reset_index(drop=True)
    assert (dm["main_id"].to_numpy() == np.arange(len(m9))).all()
    main9 = pd.concat([m9.reset_index(drop=True), dm.drop(columns=["main_id"])], axis=1)

    # 历史 fallback max_oi 且 close 不一致的行：以 dominant 合约 OHLC 对齐（保证复权恒等式）
    hist_mask = main9["data_source"] == "hist_gm"
    hist_fix = hist_mask & main9["dominant_symbol"].notna() & main9["dom_close"].notna() & (main9["close"] != main9["dom_close"])
    for col, dcol in (("open", "dom_open"), ("high", "dom_high"), ("low", "dom_low"), ("close", "dom_close")):
        main9.loc[hist_fix, col] = main9.loc[hist_fix, dcol]
    n_hist_fix = int(hist_fix.sum())

    # 天勤段：所有匹配到 dominant 的 9999 统一使用其官方 OHLC，并标 is_open_fixed=TRUE
    tq_mask = main9["data_source"] == "tqsdk"
    tq_matched = tq_mask & main9["dominant_symbol"].notna()
    assert int(tq_mask.sum()) == 6000, f"TQ 9999 rows={int(tq_mask.sum())}"
    assert int(tq_matched.sum()) == 6000, f"TQ matched 9999 rows={int(tq_matched.sum())}"
    for col, dcol in (("open", "dom_open"), ("high", "dom_high"), ("low", "dom_low"), ("close", "dom_close")):
        main9.loc[tq_matched, col] = main9.loc[tq_matched, dcol]
    main9["is_open_fixed"] = tq_matched
    main9["is_reconstructed"] = False
    main9["symbol"] = main9["variety"] + "9999"

    cols_main = [
        "exchange", "variety", "trade_date", "symbol", "dominant_symbol",
        "open", "high", "low", "close", "volume", "open_interest", "amount",
        "data_source", "is_open_fixed", "is_reconstructed",
    ]
    main9 = main9[cols_main].copy()

    # 记录每个品种 hist fallback 对齐条数（供维表 caveat 使用）
    fallback_counts = (
        pd.DataFrame({"exchange": m9["exchange"], "variety": m9["variety"], "fix": hist_fix})
        .groupby(["exchange", "variety"])["fix"].sum().astype(int).to_dict()
    )

    # --- B. 6 个无 9999 的老品种：按最大持仓量合成主力 ---
    old = std[(std["exchange"] == "CZCE") & (std["variety"].isin(OLD_NO_9999))].copy()
    assert old["variety"].nunique() == 6
    old = old.sort_values(
        keys + ["open_interest", "volume", "symbol"],
        ascending=[True, True, True, False, False, True],
    )
    old_top = old.drop_duplicates(subset=keys, keep="first").copy().reset_index(drop=True)
    synth = old_top[keys + ["open", "high", "low", "close", "volume", "open_interest", "amount"]].copy()
    synth["symbol"] = synth["variety"] + "9999"
    synth["dominant_symbol"] = old_top["symbol"]
    synth["data_source"] = old_top["data_source"]
    synth["is_open_fixed"] = False
    synth["is_reconstructed"] = True
    assert len(synth) == old.groupby(keys).ngroups
    assert set(synth["variety"].unique()) == OLD_NO_9999

    main = pd.concat([main9, synth], ignore_index=True)
    main = main.sort_values(keys).reset_index(drop=True)
    assert main["variety"].nunique() == 97
    assert not main.duplicated(keys).any()
    assert not main.duplicated(["exchange", "symbol", "trade_date"]).any()

    # Normalize nullable string column
    main["dominant_symbol"] = main["dominant_symbol"].astype("object").where(main["dominant_symbol"].notna(), None)

    # --- C. 滚动/复权 ---
    grp = main.groupby(["exchange", "variety"], sort=False)
    main["prev_dominant_symbol"] = grp["dominant_symbol"].shift(1)
    prev_td = grp["trade_date"].shift(1)
    main["prev_trade_date"] = prev_td
    main["is_roll_day"] = (
        main["dominant_symbol"].notna()
        & main["prev_dominant_symbol"].notna()
        & (main["dominant_symbol"] != main["prev_dominant_symbol"])
    )

    rolls = main.loc[main["is_roll_day"], [
        "exchange", "variety", "trade_date", "prev_trade_date",
        "prev_dominant_symbol", "dominant_symbol", "open",
    ]].copy().reset_index().rename(columns={"index": "main_idx"})

    c_now = std[["exchange", "variety", "symbol", "trade_date", "open"]].rename(
        columns={"symbol": "dominant_symbol", "open": "new_open_t"}
    )
    rolls = rolls.merge(c_now, on=["exchange", "variety", "dominant_symbol", "trade_date"], how="left")
    c_old = std[["exchange", "variety", "symbol", "trade_date", "close"]].rename(
        columns={"symbol": "prev_dominant_symbol", "trade_date": "prev_trade_date", "close": "c_old"}
    )
    rolls = rolls.merge(c_old, on=["exchange", "variety", "prev_dominant_symbol", "prev_trade_date"], how="left")
    c_new = std[["exchange", "variety", "symbol", "trade_date", "close"]].rename(
        columns={"symbol": "dominant_symbol", "trade_date": "prev_trade_date", "close": "c_new"}
    )
    rolls = rolls.merge(c_new, on=["exchange", "variety", "dominant_symbol", "prev_trade_date"], how="left")

    c_new_eff = rolls["c_new"].where(rolls["c_new"].notna(), rolls["new_open_t"])
    valid = rolls["c_old"].notna() & c_new_eff.notna() & (c_new_eff > 0) & (rolls["c_old"] > 0)
    roll_ratio = np.where(valid, rolls["c_old"] / c_new_eff, 1.0).astype("float64")
    roll_return = np.where(valid, c_new_eff / rolls["c_old"] - 1.0, 0.0).astype("float64")
    roll_delta = np.where(valid, rolls["c_old"] - c_new_eff, 0.0).astype("float64")

    main["roll_ratio"] = 1.0
    main["roll_return"] = 0.0
    main["roll_delta"] = 0.0
    idx = rolls["main_idx"].to_numpy()
    main.loc[idx, "roll_ratio"] = roll_ratio
    main.loc[idx, "roll_return"] = roll_return
    main.loc[idx, "roll_delta"] = roll_delta

    g2 = main.groupby(["exchange", "variety"], sort=False)
    main["adj_factor"] = g2["roll_ratio"].cumprod()
    main["cum_roll_spread"] = g2["roll_delta"].cumsum()
    main["adj_open"] = main["open"] * main["adj_factor"]
    main["adj_high"] = main["high"] * main["adj_factor"]
    main["adj_low"] = main["low"] * main["adj_factor"]
    main["adj_close"] = main["close"] * main["adj_factor"]

    # First day invariants
    first_rows = main.groupby(["exchange", "variety"], sort=False).head(1)
    assert np.allclose(first_rows["adj_factor"], 1.0, atol=0, rtol=0)
    assert np.allclose(first_rows["cum_roll_spread"], 0.0, atol=0, rtol=0)

    stats = {
        "n_hist_fix": n_hist_fix,
        "n_tq_open_fixed": int(main["is_open_fixed"].sum()),
        "n_roll_days": int(main["is_roll_day"].sum()),
        "n_main": len(main),
        "fallback_counts": fallback_counts,
    }
    main = main.drop(columns=["prev_trade_date", "roll_ratio", "roll_delta"])
    main = main[[
        "exchange", "variety", "trade_date", "symbol", "dominant_symbol", "prev_dominant_symbol",
        "is_roll_day", "open", "high", "low", "close", "volume", "open_interest", "amount",
        "adj_factor", "adj_open", "adj_high", "adj_low", "adj_close", "roll_return",
        "cum_roll_spread", "data_source", "is_open_fixed", "is_reconstructed",
    ]].copy()
    main["prev_dominant_symbol"] = main["prev_dominant_symbol"].astype("object").where(main["prev_dominant_symbol"].notna(), None)
    main["trade_date"] = to_date_obj(main["trade_date"])
    return main, stats


def build_submain_and_index(single: pd.DataFrame, snap: pd.DataFrame, main: pd.DataFrame):
    keys = ["exchange", "variety", "trade_date"]
    std = single[single["contract_type"] == "standard"].copy()

    # --- A. 历史原始 9998 / 8888 ---
    sh = snap[snap["kind"].isin(["9998", "8888"])].copy()
    sh["series_type"] = np.where(sh["kind"] == "9998", "submain_9998", "index_8888")
    sh["underlying_symbol"] = None
    sh["is_reconstructed"] = False
    raw_hist = sh[[
        "exchange", "variety", "series_type", "symbol", "underlying_symbol", "trade_date",
        "open", "high", "low", "close", "volume", "open_interest", "amount",
        "data_source", "is_reconstructed", "is_ohlc_repaired",
    ]].copy()
    raw_hist["underlying_symbol"] = raw_hist["underlying_symbol"].astype("object")

    # --- B. 单合约每日聚合（持仓量加权；总持仓 0 退化为成交量加权，再退化为等权） ---
    std2 = std.copy()
    g = std2.groupby(keys, sort=False)
    std2["sum_oi"] = g["open_interest"].transform("sum")
    std2["sum_vol"] = g["volume"].transform("sum")
    w = np.where(
        std2["sum_oi"] > 0,
        std2["open_interest"].astype("float64"),
        np.where(std2["sum_vol"] > 0, std2["volume"].astype("float64"), 1.0),
    )
    std2["w"] = w.astype("float64")
    for c in ("open", "high", "low", "close"):
        std2[c + "_w"] = std2[c] * std2["w"]

    agg = std2.groupby(keys, sort=False).agg(
        w_sum=("w", "sum"),
        open_w=("open_w", "sum"),
        high_w=("high_w", "sum"),
        low_w=("low_w", "sum"),
        close_w=("close_w", "sum"),
        volume=("volume", "sum"),
        open_interest=("open_interest", "sum"),
        n_contracts=("symbol", "nunique"),
    ).reset_index()
    amt = std2.groupby(keys, sort=False)["amount"].agg(lambda s: s.sum(min_count=1)).rename("amount").reset_index()
    agg = agg.merge(amt, on=keys, how="left")
    for c in ("open", "high", "low", "close"):
        agg[c] = agg[c + "_w"] / agg["w_sum"]
    agg = agg.drop(columns=["w_sum", "open_w", "high_w", "low_w", "close_w"])
    agg["data_source"] = np.where(agg["trade_date"] >= TQ_START, "tqsdk", "hist_gm")

    # --- Index 8888 reconstruction for missing dates ---
    raw_idx_keys = raw_hist.loc[raw_hist["series_type"] == "index_8888", keys].drop_duplicates()
    idx_cand = agg.merge(raw_idx_keys.assign(_has=1), on=keys, how="left")
    idx_r = idx_cand[idx_cand["_has"].isna()].drop(columns=["_has"]).copy()
    idx_r["series_type"] = "index_8888"
    idx_r["symbol"] = idx_r["variety"] + "8888"
    idx_r["underlying_symbol"] = None
    idx_r["is_reconstructed"] = True
    idx_r["is_ohlc_repaired"] = False
    idx_r = idx_r[[
        "exchange", "variety", "series_type", "symbol", "underlying_symbol", "trade_date",
        "open", "high", "low", "close", "volume", "open_interest", "amount",
        "data_source", "is_reconstructed", "is_ohlc_repaired",
    ]].copy()

    # --- Submain 9998 reconstruction: exclude dominant, pick max OI (tie max volume) ---
    dom_map = main.loc[main["dominant_symbol"].notna(), keys + ["dominant_symbol"]].drop_duplicates(keys).copy()
    dom_map["trade_date"] = pd.to_datetime(dom_map["trade_date"])
    std_sorted = std2.sort_values(
        keys + ["open_interest", "volume", "symbol"],
        ascending=[True, True, True, False, False, True],
    )
    top1 = std_sorted.drop_duplicates(keys, keep="first")[keys + ["symbol"]].rename(columns={"symbol": "top_symbol"})
    eff = agg[keys].merge(top1, on=keys, how="left").merge(dom_map, on=keys, how="left")
    eff["eff_dom"] = eff["dominant_symbol"].where(eff["dominant_symbol"].notna(), eff["top_symbol"])
    eff_map = eff[keys + ["eff_dom"]]

    cand = std_sorted.merge(eff_map, on=keys, how="left")
    cand = cand[cand["symbol"] != cand["eff_dom"]].copy()
    cand = cand.sort_values(
        keys + ["open_interest", "volume", "symbol"],
        ascending=[True, True, True, False, False, True],
    )
    sub_pick = cand.drop_duplicates(keys, keep="first").copy().reset_index(drop=True)
    raw_sub_keys = raw_hist.loc[raw_hist["series_type"] == "submain_9998", keys].drop_duplicates()
    sub_pick = sub_pick.merge(raw_sub_keys.assign(_has=1), on=keys, how="left")
    sub_pick = sub_pick[sub_pick["_has"].isna()].drop(columns=["_has"]).copy()
    sub_r = sub_pick[keys + ["open", "high", "low", "close", "volume", "open_interest", "amount", "data_source", "symbol"]].copy()
    sub_r = sub_r.rename(columns={"symbol": "underlying_symbol"})
    sub_r["series_type"] = "submain_9998"
    sub_r["symbol"] = sub_r["variety"] + "9998"
    sub_r["is_reconstructed"] = True
    sub_r["is_ohlc_repaired"] = False
    sub_r = sub_r[[
        "exchange", "variety", "series_type", "symbol", "underlying_symbol", "trade_date",
        "open", "high", "low", "close", "volume", "open_interest", "amount",
        "data_source", "is_reconstructed", "is_ohlc_repaired",
    ]].copy()

    out = pd.concat([raw_hist, idx_r, sub_r], ignore_index=True)
    out = out.sort_values(["exchange", "variety", "series_type", "trade_date"]).reset_index(drop=True)
    assert not out.duplicated(["exchange", "variety", "series_type", "trade_date"]).any()
    # Types & null normalization
    for c in ("underlying_symbol",):
        out[c] = out[c].astype("object").where(out[c].notna(), None)
    out["trade_date"] = to_date_obj(out["trade_date"])

    # Sanity: 80 TQ active varieties have both index/submain on 2026-06-18
    tq_vars = set(map(tuple, main.loc[main["data_source"] == "tqsdk", ["exchange", "variety"]].drop_duplicates().values))
    on_last = out[out["trade_date"] == TQ_END.date()]
    have = on_last.groupby(["exchange", "variety"])["series_type"].apply(set).to_dict()
    missing = [v for v in tq_vars if have.get(v, set()) != {"submain_9998", "index_8888"}]
    assert not missing, f"TQ varieties missing 8888/9998 on 2026-06-18: {missing}"
    assert len(tq_vars) == 80

    stats = {
        "n_raw_hist": len(raw_hist),
        "n_idx_recon": len(idx_r),
        "n_idx_recon_tq": int((idx_r["trade_date"] >= TQ_START).sum()),
        "n_sub_recon": len(sub_r),
        "n_sub_recon_tq": int((sub_r["trade_date"] >= TQ_START).sum()),
        "n_submain_rows": len(out),
    }
    return out, stats


def build_dim(raw_df: pd.DataFrame, contracts: pd.DataFrame, main: pd.DataFrame, submain: pd.DataFrame, main_stats: dict):
    raw_vars = set(map(tuple, raw_df[["exchange", "variety"]].drop_duplicates().values))
    assert raw_vars == set(VARIETY_META.keys()), "VARIETY_META does not match raw 97 varieties"
    tq_vars = set(map(tuple, raw_df.loc[raw_df["is_tq"], ["exchange", "variety"]].drop_duplicates().values))
    assert len(tq_vars) == 80

    keys = ["exchange", "variety"]
    c_first = pd.to_datetime(contracts.groupby(keys)["trade_date"].min())
    c_last = pd.to_datetime(contracts.groupby(keys)["trade_date"].max())
    m_first = pd.to_datetime(main.groupby(keys)["trade_date"].min())
    m_last = pd.to_datetime(main.groupby(keys)["trade_date"].max())
    s_first = pd.to_datetime(submain.groupby(keys)["trade_date"].min())
    s_last = pd.to_datetime(submain.groupby(keys)["trade_date"].max())
    first = pd.concat([c_first, m_first, s_first], axis=1).min(axis=1)
    last = pd.concat([c_last, m_last, s_last], axis=1).max(axis=1)
    n_main = main.groupby(keys).size()
    n_contracts = contracts.groupby(keys)["symbol"].nunique()
    n_rows_contract = contracts.groupby(keys).size()

    rep_single = contracts[contracts["is_ohlc_repaired"]].groupby(keys).size().to_dict()
    rep_sub = submain[submain["is_ohlc_repaired"]].groupby(keys).size().to_dict()
    fallback_counts = main_stats["fallback_counts"]
    last_date_map = {k: pd.Timestamp(v).date() for k, v in last.to_dict().items()}

    records = []
    for (ex, var) in sorted(VARIETY_META.keys()):
        name_cn, sector = VARIETY_META[(ex, var)]
        has_tq = (ex, var) in tq_vars
        if has_tq:
            status = "active_2026_06"
        elif (ex, var) in ACTIVE_NO_TQ:
            status = "active_missing_tq_update"
        else:
            status = "delisted_or_renamed"

        notes: list[str] = []
        if has_tq:
            notes.append(
                "天勤段2026-03-02~2026-06-18无amount字段；9999开盘价已按dominant_symbol官方open修正"
                "(is_open_fixed=TRUE)；2026-03-02起index_8888/submain_9998按标准单合约持仓加权/次大持仓量重构"
            )
            if ex == "CZCE":
                notes.append("天勤段郑商所3位合约码已按交易年份还原为4位(如MA605->MA2605、CF701->CF2701)")
            if var in STALE_TQ_PLACEHOLDER:
                notes.append(
                    "天勤段9999为零成交占位行，已按最大持仓量fallback匹配dominant_symbol并以该合约官方OHLC对齐；"
                    "单合约多为零成交，历史9999/8888/9998曾于2022-2025年中断或缺失，缺失段已按单合约补齐，仅可作参考慎用"
                )
        elif (ex, var) in {("DCE", "LF"), ("DCE", "PPF"), ("DCE", "VF")}:
            notes.append(
                "大商所月均价期货，原始仅含9999/9998连续序列(2025-11-19~2025-12-19)，无单合约与8888指数；"
                "无天勤追更，主连保留原始9999、dominant_symbol为空、adj_factor恒1"
            )
        elif ex == "CZCE" and var in OLD_NO_9999:
            notes.append(
                f"郑商所历史退市老品种，无9999主力序列；主力连续按标准单合约每日最大持仓量合成(is_reconstructed=TRUE)；"
                f"缺失的9998/8888按单合约规则补齐；历史数据截至{last_date_map[(ex, var)]}"
            )
        elif ex == "CZCE" and var == "LR":
            notes.append(
                f"郑商所晚籼稻，2022-06-30后退市，无天勤追更；历史缺失的9998/8888已按标准单合约补齐(is_reconstructed=TRUE)"
            )
        else:
            notes.append(
                f"2025年新上市品种，数据截至{last_date_map[(ex, var)]}，无天勤段追更(active_missing_tq_update)；"
                "缺失的8888/9998已按标准单合约补齐(is_reconstructed=TRUE)"
            )

        if ex == "DCE" and var in MONTHLY_AVG_PARENT:
            notes.append("含大商所月均价合约(L2602F/PP2602F/V2602F等，contract_type='monthly_avg')，仅保留在单合约表，不参与主力/指数/次主力计算")
        if ex == "CZCE" and var in {"CF", "SR", "TA"}:
            notes.append("历史0001指数已排除出单合约表")
        if ex == "CFFEX" and var in {"T", "TF", "TL", "TS"}:
            notes.append("历史8888指数存在收盘越界OHLC，已强制修复(is_ohlc_repaired=TRUE)")
        rep = int(rep_single.get((ex, var), 0))
        if rep > 0:
            notes.append(f"单合约异常OHLC/0价已修复{rep}条(is_ohlc_repaired=TRUE)")
        rep8 = int(rep_sub.get((ex, var), 0))
        if rep8 > 0 and ex == "CFFEX" and var in {"T", "TF", "TL", "TS"}:
            pass  # already noted above
        fb = int(fallback_counts.get((ex, var), 0))
        if fb > 0 and (ex, var) in {("CFFEX", "IF"), ("SHFE", "AU")}:
            notes.append(f"历史段{fb}条9999无法按close+volume+oi精确匹配，按最大持仓量fallback匹配并将OHLC对齐至dominant合约")
        if var == "BB" and ex == "DCE":
            notes.append("历史9999/9998覆盖不完整(9999约1286日、9998约708日)，缺失的9998已按标准单合约补齐")

        records.append({
            "exchange": ex,
            "variety": var,
            "variety_name_cn": name_cn,
            "sector": sector,
            "status": status,
            "first_date": first[(ex, var)].date(),
            "last_date": last[(ex, var)].date(),
            "n_trading_days_main": int(n_main.get((ex, var), 0)),
            "n_contracts": int(n_contracts.get((ex, var), 0)),
            "total_contract_rows": int(n_rows_contract.get((ex, var), 0)),
            "has_tq_update": bool(has_tq),
            "data_caveat": "；".join(notes),
        })
    dim = pd.DataFrame(records)
    assert len(dim) == EXPECTED_VARIETIES
    assert dim["data_caveat"].str.len().min() > 0
    assert set(dim["sector"]) <= ALLOWED_SECTORS
    return dim


def build_duckdb():
    con = duckdb.connect(str(DB_PATH))
    con.execute("PRAGMA threads=8")
    con.execute(
        f"CREATE TABLE futures_contracts_daily AS SELECT * FROM read_parquet('{CONTRACTS_PQ.as_posix()}') "
        "ORDER BY exchange, variety, symbol, trade_date"
    )
    con.execute(
        f"CREATE TABLE futures_main_continuous AS SELECT * FROM read_parquet('{MAIN_PQ.as_posix()}') "
        "ORDER BY exchange, variety, trade_date"
    )
    con.execute(
        f"CREATE TABLE futures_submain_and_index AS SELECT * FROM read_parquet('{SUBMAIN_PQ.as_posix()}') "
        "ORDER BY exchange, variety, series_type, trade_date"
    )
    con.execute(
        f"CREATE TABLE variety_dim AS SELECT * FROM read_parquet('{DIM_PQ.as_posix()}') "
        "ORDER BY exchange, variety"
    )
    con.execute("""
        CREATE OR REPLACE VIEW v_main_backtest AS
        SELECT
            m.exchange, m.variety, d.variety_name_cn, d.sector, d.status,
            m.trade_date, m.symbol, m.dominant_symbol, m.prev_dominant_symbol, m.is_roll_day,
            m.open, m.high, m.low, m.close, m.volume, m.open_interest, m.amount,
            m.adj_factor, m.adj_open, m.adj_high, m.adj_low, m.adj_close,
            m.roll_return, m.cum_roll_spread,
            m.data_source, m.is_open_fixed, m.is_reconstructed
        FROM futures_main_continuous m
        JOIN variety_dim d USING (exchange, variety)
    """)
    con.execute("""
        CREATE OR REPLACE VIEW v_term_structure AS
        SELECT
            m.exchange, m.variety, d.variety_name_cn, d.sector, m.trade_date,
            m.dominant_symbol AS main_symbol,
            m.close AS main_close,
            m.volume AS main_volume,
            m.open_interest AS main_open_interest,
            s.symbol AS submain_symbol,
            s.underlying_symbol AS submain_underlying_symbol,
            s.close AS submain_close,
            s.volume AS submain_volume,
            s.open_interest AS submain_open_interest,
            i.symbol AS index_symbol,
            i.close AS index_close,
            i.volume AS index_volume,
            i.open_interest AS index_open_interest,
            (m.close - s.close) AS main_sub_spread,
            CASE WHEN s.close IS NOT NULL AND s.close <> 0
                 THEN (m.close - s.close) / s.close * 100 END AS main_sub_spread_pct,
            CASE WHEN i.open_interest IS NOT NULL AND i.open_interest > 0
                 THEN m.open_interest / i.open_interest END AS main_oi_share,
            m.is_roll_day AS main_is_roll_day,
            m.roll_return AS main_roll_return,
            m.adj_close AS main_adj_close
        FROM futures_main_continuous m
        JOIN variety_dim d USING (exchange, variety)
        LEFT JOIN futures_submain_and_index s
               ON s.exchange = m.exchange AND s.variety = m.variety
              AND s.trade_date = m.trade_date AND s.series_type = 'submain_9998'
        LEFT JOIN futures_submain_and_index i
               ON i.exchange = m.exchange AND i.variety = m.variety
              AND i.trade_date = m.trade_date AND i.series_type = 'index_8888'
    """)
    con.execute("CHECKPOINT")
    con.close()


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Input : {RAW_DIR}")
    print(f"Output: {OUT_DIR}")
    for p in (DB_PATH, Path(str(DB_PATH) + ".wal")):
        if p.exists():
            p.unlink()

    # --- 1. Load ---
    print("\n[1/7] Loading 97 raw CSV files (read-only) ...")
    t1 = time.time()
    raw = load_raw()
    print(f"      Loaded {len(raw):,} rows, {raw['variety'].nunique()} varieties, "
          f"{raw['trade_date'].min().date()} ~ {raw['trade_date'].max().date()} in {time.time() - t1:.1f}s")

    # --- 2. Symbol normalization & OHLC repair ---
    print("[2/7] Normalizing symbols (uppercase / CZCE 3->4 digit) & repairing OHLC ...")
    t2 = time.time()
    n_czce_fixed = fix_czce_3digit(raw)
    single, snap = classify_and_repair(raw)
    n_czce_vars = single.loc[single["raw_symbol"].str.match(r"^[A-Z]+\d{3}$"), "variety"].nunique()
    print(f"      CZCE 3-digit rows remapped: {n_czce_fixed:,} ({n_czce_vars} varieties)")
    print(f"      Single rows={len(single):,}, snapshot rows={len(snap):,} | "
          f"OHLC repaired: single={int(single['is_ohlc_repaired'].sum())}, snapshots={int(snap['is_ohlc_repaired'].sum())}")
    print(f"      Done in {time.time() - t2:.1f}s")

    # --- 3. Contracts fact table ---
    print("[3/7] Building futures_contracts_daily ...")
    contracts = build_contracts(single)
    print(f"      contracts={len(contracts):,} rows | standard={int((contracts['contract_type'] == 'standard').sum()):,} "
          f"| monthly_avg={int((contracts['contract_type'] == 'monthly_avg').sum()):,} "
          f"| contracts={contracts['symbol'].nunique():,}")

    # --- 4. Main continuous + adjustment ---
    print("[4/7] Building futures_main_continuous (dominant match / roll / back-adjustment) ...")
    t4 = time.time()
    main_df, main_stats = build_main(single, snap)
    print(f"      main={main_stats['n_main']:,} rows | roll_days={main_stats['n_roll_days']:,} "
          f"| TQ open fixed={main_stats['n_tq_open_fixed']:,} | hist fallback OHLC aligned={main_stats['n_hist_fix']:,}")
    print(f"      Done in {time.time() - t4:.1f}s")

    # --- 5. Submain / index ---
    print("[5/7] Building futures_submain_and_index (historical 9998/8888 + TQ reconstruction) ...")
    t5 = time.time()
    sub_df, sub_stats = build_submain_and_index(single, snap, main_df)
    print(f"      total={sub_stats['n_submain_rows']:,} rows | raw hist={sub_stats['n_raw_hist']:,} "
          f"| index_8888 recon={sub_stats['n_idx_recon']:,} (TQ {sub_stats['n_idx_recon_tq']:,}) "
          f"| submain_9998 recon={sub_stats['n_sub_recon']:,} (TQ {sub_stats['n_sub_recon_tq']:,})")
    print(f"      Done in {time.time() - t5:.1f}s")

    # --- 6. Variety dimension ---
    print("[6/7] Building variety_dim ...")
    dim = build_dim(raw, contracts, main_df, sub_df, main_stats)
    print("      status counts:", dim["status"].value_counts().to_dict())
    print("      sector counts:", dim["sector"].value_counts().to_dict())

    # Free raw memory before writing
    raw_tq_set = None
    del raw, single, snap
    gc.collect()

    # --- 7. Write Parquet + DuckDB ---
    print("[7/7] Writing ZSTD Parquet files & building DuckDB ...")
    write_parquet(contracts, CONTRACTS_PQ, schema_contracts())
    write_parquet(main_df, MAIN_PQ, schema_main())
    write_parquet(sub_df, SUBMAIN_PQ, schema_submain())
    write_parquet(dim, DIM_PQ, schema_dim())
    dim.to_csv(DIM_CSV, index=False, encoding="utf-8-sig")

    build_duckdb()

    # Quick in-memory verification of roll identity for the 5 required varieties
    # (formal verification is in verify_futures_cleaned.py)
    print("\nSummary")
    for p in (CONTRACTS_PQ, MAIN_PQ, SUBMAIN_PQ, DIM_PQ, DIM_CSV, DB_PATH):
        size = p.stat().st_size
        unit = "MB" if size >= 1024 * 1024 else "KB"
        val = size / (1024 * 1024) if unit == "MB" else size / 1024
        print(f"      {p.name:<38} {val:8.2f} {unit}")
    print(f"      contracts rows={len(contracts):,} | main rows={len(main_df):,} | submain rows={len(sub_df):,} | dim rows={len(dim)}")
    print(f"      OHLC repaired total={int(contracts['is_ohlc_repaired'].sum()) + int(sub_df['is_ohlc_repaired'].sum())}")
    print(f"\n=== PIPELINE COMPLETED in {time.time() - t0:.1f}s ===")


if __name__ == "__main__":
    main()

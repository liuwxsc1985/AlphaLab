"""
中国期货全市场日线数据（2005-2026.06）自动化验收脚本
依据 china_futures_plan.md 第 4 节 7 项硬性验收标准执行独立校验。
"""
import time
import os
from pathlib import Path
import duckdb
import pandas as pd
import numpy as np

OUT_DIR = Path(os.environ.get("FUTURES_OUT_DIR", "data/china_futures"))
RAW_DIR = Path(os.environ.get("FUTURES_RAW_DIR", "data/china_futures/raw/dateData"))
DB_PATH = OUT_DIR / "china_futures.duckdb"

con = duckdb.connect(str(DB_PATH), read_only=True)

print("=== [1/7] 表结构、Parquet/DuckDB 一致性与 97 品种覆盖 ===")
tables = [
    ("futures_contracts_daily", OUT_DIR / "futures_contracts_daily.parquet"),
    ("futures_main_continuous", OUT_DIR / "futures_main_continuous.parquet"),
    ("futures_submain_and_index", OUT_DIR / "futures_submain_and_index.parquet"),
    ("variety_dim", OUT_DIR / "variety_dim.parquet"),
]
counts = {}
for tname, pq_path in tables:
    assert pq_path.exists(), f"Missing parquet: {pq_path}"
    n_db = con.execute(f"SELECT COUNT(*) FROM {tname}").fetchone()[0]
    n_pq = con.execute(f"SELECT COUNT(*) FROM read_parquet('{pq_path.as_posix()}')").fetchone()[0]
    assert n_db == n_pq, f"{tname}: db={n_db} != pq={n_pq}"
    cols = [r[0] for r in con.execute(f"DESCRIBE {tname}").fetchall()]
    counts[tname] = n_db
    print(f"  OK {tname}: {n_db:,} rows, {len(cols)} cols ({pq_path.stat().st_size/1048576:.2f} MB)")

assert counts["variety_dim"] == 97, f"Expected 97 varieties, got {counts['variety_dim']}"
dim_csv = pd.read_csv(OUT_DIR / "variety_dim.csv", encoding="utf-8-sig")
assert len(dim_csv) == 97, f"variety_dim.csv rows={len(dim_csv)}"
# Check all 97 varieties present in main_continuous
n_main_vars = con.execute("SELECT COUNT(DISTINCT exchange || '/' || variety) FROM futures_main_continuous").fetchone()[0]
assert n_main_vars == 97, f"Expected 97 varieties in main_continuous, got {n_main_vars}"
print(f"  OK 97 varieties fully represented in variety_dim & futures_main_continuous.")

print("\n=== [2/7] 主键零重复、100% 大写、CZCE 4 位码无缝衔接 ===")
pk_checks = [
    ("futures_contracts_daily", "exchange, symbol, trade_date"),
    ("futures_main_continuous", "exchange, variety, trade_date"),
    ("futures_submain_and_index", "exchange, variety, series_type, trade_date"),
    ("variety_dim", "exchange, variety"),
]
for tname, pk in pk_checks:
    dups = con.execute(f"SELECT COUNT(*) FROM (SELECT {pk} FROM {tname} GROUP BY {pk} HAVING COUNT(*) > 1)").fetchone()[0]
    assert dups == 0, f"{tname} has {dups} duplicate PKs!"
    print(f"  OK {tname} PK ({pk}): 0 duplicates")

for tname in ["futures_contracts_daily", "futures_main_continuous", "futures_submain_and_index"]:
    lower_cnt = con.execute(f"SELECT COUNT(*) FROM {tname} WHERE symbol != UPPER(symbol)").fetchone()[0]
    assert lower_cnt == 0, f"{tname} has {lower_cnt} lowercase symbols!"
print("  OK 100% uppercase symbol across all 3 market tables")

czce_3d = con.execute("""
    SELECT COUNT(*) FROM futures_contracts_daily
    WHERE exchange = 'CZCE' AND regexp_matches(symbol, '^[A-Z]+\\d{3}$')
""").fetchone()[0]
assert czce_3d == 0, f"Found {czce_3d} 3-digit CZCE symbols!"

# Check seamless splice across 2026-02-27 -> 2026-03-02 on CZCE MA2605, FG2605, CF2605 and SHFE RB2605, GFEX LC2605
for ex, sym in [("CZCE", "MA2605"), ("CZCE", "FG2605"), ("CZCE", "CF2605"), ("SHFE", "RB2605"), ("GFEX", "LC2605")]:
    rows = con.execute("""
        SELECT trade_date, data_source, close FROM futures_contracts_daily
        WHERE exchange = ? AND symbol = ? AND trade_date IN (DATE '2026-02-27', DATE '2026-03-02')
        ORDER BY trade_date
    """, [ex, sym]).fetchall()
    assert len(rows) == 2 and rows[0][1] == "hist_gm" and rows[1][1] == "tqsdk", f"Splice broken for {ex}/{sym}: {rows}"
print("  OK CZCE 3-digit=0, and MA2605/FG2605/CF2605/RB2605/LC2605 seamlessly bridge 2026-02-27 -> 2026-03-02")

print("\n=== [3/7] OHLC 严格合规（0 违规、0 负值/零价） ===")
for tname in ["futures_contracts_daily", "futures_main_continuous", "futures_submain_and_index"]:
    bad = con.execute(f"""
        SELECT COUNT(*) FROM {tname}
        WHERE open IS NULL OR high IS NULL OR low IS NULL OR close IS NULL
           OR open <= 0 OR high <= 0 OR low <= 0 OR close <= 0
           OR high < GREATEST(open, close)
           OR low > LEAST(open, close)
           OR high < low
           OR volume < 0 OR open_interest < 0
    """).fetchone()[0]
    assert bad == 0, f"{tname} has {bad} OHLC/volume/OI violations!"
    print(f"  OK {tname}: 0 OHLC/price/vol/OI violations")

repaired_c = con.execute("SELECT COUNT(*) FROM futures_contracts_daily WHERE is_ohlc_repaired").fetchone()[0]
repaired_s = con.execute("SELECT COUNT(*) FROM futures_submain_and_index WHERE is_ohlc_repaired").fetchone()[0]
print(f"  Repaired OHLC rows tracked: contracts={repaired_c}, submain_and_index={repaired_s}")

print("\n=== [4/7] 天勤段 9999 开盘价修复验证 ===")
tq_mismatch = con.execute("""
    SELECT COUNT(*)
    FROM futures_main_continuous m
    JOIN futures_contracts_daily c
      ON m.exchange = c.exchange
     AND m.dominant_symbol = c.symbol
     AND m.trade_date = c.trade_date
    WHERE m.data_source = 'tqsdk'
      AND (ABS(m.open - c.open) > 1e-9
        OR ABS(m.high - c.high) > 1e-9
        OR ABS(m.low - c.low) > 1e-9
        OR ABS(m.close - c.close) > 1e-9)
""").fetchone()[0]
tq_total = con.execute("SELECT COUNT(*) FROM futures_main_continuous WHERE data_source = 'tqsdk'").fetchone()[0]
tq_matched = con.execute("SELECT COUNT(*) FROM futures_main_continuous WHERE data_source = 'tqsdk' AND dominant_symbol IS NOT NULL").fetchone()[0]
tq_fixed = con.execute("SELECT COUNT(*) FROM futures_main_continuous WHERE data_source = 'tqsdk' AND is_open_fixed").fetchone()[0]
assert tq_mismatch == 0, f"TqSdk main OHLC mismatch count={tq_mismatch}"
print(f"  OK TqSdk main rows={tq_total:,}, matched={tq_matched:,}, open_fixed={tq_fixed:,}, OHLC mismatches=0")

print("\n=== [5/7] 8888 与 9998 补齐连续性 & 持仓加权公式精度验证 ===")
cnt_8888_end = con.execute("SELECT COUNT(DISTINCT exchange || '/' || variety) FROM futures_submain_and_index WHERE series_type = 'index_8888' AND trade_date = DATE '2026-06-18'").fetchone()[0]
cnt_9998_end = con.execute("SELECT COUNT(DISTINCT exchange || '/' || variety) FROM futures_submain_and_index WHERE series_type = 'submain_9998' AND trade_date = DATE '2026-06-18'").fetchone()[0]
print(f"  2026-06-18 varieties covered: index_8888={cnt_8888_end}, submain_9998={cnt_9998_end}")
assert cnt_8888_end >= 75 and cnt_9998_end >= 75, f"Insufficient 2026-06-18 coverage: 8888={cnt_8888_end}, 9998={cnt_9998_end}"

for ex, var in [("SHFE", "RB"), ("DCE", "I"), ("CZCE", "MA")]:
    actual_8888 = con.execute("""
        SELECT close FROM futures_submain_and_index
        WHERE exchange = ? AND variety = ? AND series_type = 'index_8888' AND trade_date = DATE '2026-02-27'
    """, [ex, var]).fetchone()[0]
    recalc_8888 = con.execute("""
        SELECT SUM(close * open_interest) / SUM(open_interest)
        FROM futures_contracts_daily
        WHERE exchange = ? AND variety = ? AND contract_type = 'standard' AND trade_date = DATE '2026-02-27' AND open_interest > 0
    """, [ex, var]).fetchone()[0]
    diff = abs(actual_8888 - recalc_8888)
    assert diff < 0.01, f"{ex}/{var} 8888 diff={diff}"
    print(f"  OK {ex}/{var} 2026-02-27 8888 actual={actual_8888:.4f} vs OI-weighted={recalc_8888:.4f} (diff={diff:.6f})")

print("\n=== [6/7] 后复权换月无跳空数学验证 ===")
roll_check_vars = [("SHFE", "RB"), ("SHFE", "AU"), ("CFFEX", "IF"), ("GFEX", "LC"), ("CZCE", "MA")]
for ex, var in roll_check_vars:
    df_roll = con.execute("""
        WITH m AS (
            SELECT
                trade_date,
                dominant_symbol,
                is_roll_day,
                adj_close,
                LAG(adj_close) OVER (ORDER BY trade_date) AS prev_adj_close,
                LAG(trade_date) OVER (ORDER BY trade_date) AS prev_trade_date
            FROM futures_main_continuous
            WHERE exchange = ? AND variety = ?
        )
        SELECT
            m.trade_date,
            m.dominant_symbol,
            m.adj_close / m.prev_adj_close - 1.0 AS adj_ret,
            c_cur.close / c_prev.close - 1.0 AS true_new_ret
        FROM m
        JOIN futures_contracts_daily c_cur
          ON c_cur.exchange = ? AND c_cur.symbol = m.dominant_symbol AND c_cur.trade_date = m.trade_date
        JOIN futures_contracts_daily c_prev
          ON c_prev.exchange = ? AND c_prev.symbol = m.dominant_symbol AND c_prev.trade_date = m.prev_trade_date
        WHERE m.is_roll_day = TRUE
    """, [ex, var, ex, ex]).fetchdf()
    assert len(df_roll) > 0, f"No roll days found for {ex}/{var}"
    max_err = (df_roll["adj_ret"] - df_roll["true_new_ret"]).abs().max()
    assert max_err < 1e-9, f"{ex}/{var} roll return max_err={max_err}"
    print(f"  OK {ex}/{var}: {len(df_roll)} roll days verified, max return error = {max_err:.2e}")

print("\n=== [7/7] 实盘价格抽检 & 视图查询性能基准 ===")
spot_checks = [
    ("futures_main_continuous", "CZCE", "MA9999", "2026-03-02", 2365.0),
    ("futures_main_continuous", "GFEX", "LC9999", "2026-06-18", 160500.0),
    ("futures_contracts_daily", "CFFEX", "IF2606", "2026-06-18", 4960.6),
    ("futures_contracts_daily", "CFFEX", "IF2609", "2026-06-18", 4862.8),
]
for tbl, ex, sym, dt, expected in spot_checks:
    val = con.execute(f"SELECT close FROM {tbl} WHERE exchange = ? AND symbol = ? AND trade_date = DATE '{dt}'", [ex, sym]).fetchone()
    assert val is not None and abs(val[0] - expected) < 1e-6, f"Spot check failed: {ex}/{sym}@{dt} got {val} expected {expected}"
    print(f"  OK {ex}/{sym} @ {dt}: close={val[0]}")

t0 = time.perf_counter()
n_v1 = con.execute("SELECT COUNT(*) FROM v_main_backtest").fetchone()[0]
t1 = (time.perf_counter() - t0) * 1000
t0 = time.perf_counter()
n_v2 = con.execute("SELECT COUNT(*) FROM v_term_structure").fetchone()[0]
t2 = (time.perf_counter() - t0) * 1000
print(f"  OK v_main_backtest: {n_v1:,} rows ({t1:.1f} ms)")
print(f"  OK v_term_structure: {n_v2:,} rows ({t2:.1f} ms)")

print("\n--- 2026-06-18 全市场主力持仓量 Top 10 ---")
top10 = con.execute("""
    SELECT exchange, variety, variety_name_cn, sector, dominant_symbol, close, volume, open_interest,
           ROUND(main_sub_spread_pct, 2) AS spread_pct
    FROM (
        SELECT b.exchange, b.variety, b.variety_name_cn, b.sector, b.dominant_symbol,
               b.close, b.volume, b.open_interest, t.main_sub_spread_pct
        FROM v_main_backtest b
        LEFT JOIN v_term_structure t
          ON b.exchange = t.exchange AND b.variety = t.variety AND b.trade_date = t.trade_date
        WHERE b.trade_date = DATE '2026-06-18'
    )
    ORDER BY open_interest DESC
    LIMIT 10
""").fetchdf()
print(top10.to_string(index=False))

print("\nALL 7 VERIFICATION SUITES PASSED!")

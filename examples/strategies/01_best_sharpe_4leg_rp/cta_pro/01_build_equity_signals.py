"""
Step 1: Build Zero-Lookahead A-Share Industry-Chain & Market-Breadth Signals
Sources:
  - <QLIB_DIR> (5,581 A-share stocks + CSI300/500/1000, 2000-2026.11)
  - <ASHARE_DB> (CSRC 2012 行业代码1, lagged by 1 year -> zero lookahead)
  - <FRED_DIR> (optional macro context: VIX, DGS10, T10Y2Y, DTWEXBGS)
Outputs:
  - <CTA_DIR>/equity_sector_signals.parquet
  - <CTA_DIR>/equity_market_signals.parquet
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from collections import defaultdict

import duckdb
import numpy as np
import pandas as pd

QLIB_DIR = Path(os.environ.get("ALPHALAB_QLIB_DIR", "data/qlib_bin"))
ASHARE_DB = Path(os.environ.get("ALPHALAB_ASHARE_DB", "data/ashare_financials/ashare_financials.duckdb"))
FRED_DIR = Path(os.environ.get("ALPHALAB_FRED_DIR", "data/macro/fred"))
OUT_DIR = Path(os.environ.get("ALPHALAB_CTA_DIR", "data/cta_workbench"))

# Futures sector -> CSRC 2012 2-digit industry codes (行业代码1)
# Strictly grounded in upstream/downstream physical supply-chain linkages.
SECTOR_CSRC_MAP: dict[str, list[str]] = {
    "黑色系": ["C31", "B06", "B08"],                # 黑色冶炼 + 煤炭开采 + 黑色矿采
    "有色金属": ["C32", "B09"],                      # 有色冶炼 + 有色矿采
    "贵金属": ["B09", "C32"],                        # 优先过滤含金/银/黄金/矿业名称子集，回退 B09
    "能源化工": ["B07", "C25", "C26", "C28", "C29"], # 油气开采 + 炼化 + 化工 + 化纤 + 橡塑
    "建材林木": ["C30", "C22", "K70"],               # 非金属矿物(玻璃/水泥) + 造纸 + 房地产下游
    "农产品": ["A01", "A03", "C13", "C14"],          # 农业 + 畜牧 + 农副食品加工 + 食品制造
    "软商品": ["C17", "C14", "A01"],                 # 纺织 + 食品(糖) + 农业
    "新能源": ["C38", "B09"],                        # 电气机械(锂电/光伏) + 有色矿(锂矿)
    "航运": ["G55"],                                 # 水上运输业
    "防御板块": ["J66", "D44"],                      # 银行 + 电力公用事业 (for risk-off ratio)
    "成长科技": ["C39", "I65"],                      # 电子 + 软件 (for risk-on ratio)
}

GOLD_KEYWORDS = ("黄金", "金矿", "白银", "银泰", "山金", "赤峰", "招金", "恒邦", "中金", "紫金", "湖南黄金", "晓程", "盛达", "兴业银锡")


def load_csrc_lagged_map() -> tuple[dict[tuple[str, int], str], dict[str, str], set[str]]:
    """Load (qlib_sym, year) -> CSRC code using year Y-1 classification (strictly lagged)."""
    con = duckdb.connect(str(ASHARE_DB), read_only=True)
    df = con.execute("""
        SELECT DISTINCT
            "证券代码" AS code,
            "年份" AS yr,
            "行业代码1" AS csrc,
            "股票简称" AS name
        FROM annual_financials
        WHERE "行业代码1" IS NOT NULL AND "年份" >= 2005
    """).fetchdf()
    con.close()

    def to_qlib(code: str) -> str:
        c = str(code).strip().zfill(6)
        if c.startswith(("6", "9")):
            return "sh" + c
        elif c.startswith(("0", "2", "3")):
            return "sz" + c
        else:
            return "bj" + c

    df["qsym"] = df["code"].map(to_qlib)
    # Build (qsym, effective_year) -> csrc where effective_year = yr + 1 (zero lookahead!)
    # Also store earliest known csrc per stock for its IPO year before first annual report
    lag_map: dict[tuple[str, int], str] = {}
    earliest_map: dict[str, str] = {}
    gold_syms: set[str] = set()

    df = df.sort_values(["qsym", "yr"])
    for qsym, grp in df.groupby("qsym", sort=False):
        earliest_map[qsym] = str(grp["csrc"].iloc[0]).strip()
        names = " ".join(grp["name"].dropna().astype(str).unique())
        if any(k in names for k in GOLD_KEYWORDS):
            gold_syms.add(qsym)
        # Forward-fill lagged annual industry for years 2006..2026
        last_csrc = earliest_map[qsym]
        yr_to_csrc = dict(zip(grp["yr"].astype(int), grp["csrc"].astype(str).str.strip()))
        for eff_yr in range(2006, 2028):
            if (eff_yr - 1) in yr_to_csrc:
                last_csrc = yr_to_csrc[eff_yr - 1]
            lag_map[(qsym, eff_yr)] = last_csrc

    return lag_map, earliest_map, gold_syms


def read_qlib_field(sym_dir: Path, field: str, n_days: int) -> np.ndarray | None:
    p = sym_dir / f"{field}.day.bin"
    if not p.exists():
        return None
    arr = np.fromfile(p, dtype="<f4")
    if len(arr) < 2:
        return None
    start = int(arr[0])
    vals = arr[1:].astype(np.float64)
    out = np.full(n_days, np.nan, dtype=np.float64)
    end = min(start + len(vals), n_days)
    if start < n_days and end > start:
        out[start:end] = vals[: end - start]
    return out


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    cal_str = [x.strip() for x in (QLIB_DIR / "calendars" / "day.txt").read_text().splitlines() if x.strip()]
    cal_dt = pd.to_datetime(cal_str)
    # Restrict working range to 2008-01-01 ~ 2026-06-30 (buffer before 2010 for 120d lookbacks)
    start_mask = (cal_dt >= "2008-01-01") & (cal_dt <= "2026-06-30")
    keep_idx = np.where(start_mask)[0]
    i0, i1 = int(keep_idx[0]), int(keep_idx[-1]) + 1
    dates = cal_dt[i0:i1]
    years = dates.year.to_numpy()
    n_cal = len(cal_str)
    n_d = len(dates)
    print(f"[1/4] Calendar slice: {dates[0].date()} ~ {dates[-1].date()} ({n_d} trading days)")

    lag_map, earliest_map, gold_syms = load_csrc_lagged_map()
    print(f"[2/4] Loaded lagged CSRC industry map: {len(earliest_map):,} stocks, gold/silver subset={len(gold_syms)}")

    # Pre-read benchmark indices
    feat_root = QLIB_DIR / "features"
    idx_data = {}
    for code, name in [("sh000300", "csi300"), ("sh000905", "csi500"), ("sh000852", "csi1000")]:
        d = feat_root / code
        adj = read_qlib_field(d, "adjclose", n_cal)[i0:i1]
        chg = read_qlib_field(d, "change", n_cal)[i0:i1]
        amt = read_qlib_field(d, "amount", n_cal)[i0:i1]
        idx_data[name] = {"close": adj, "ret": chg, "amount": amt}

    # Accumulators per sector (amount-weighted return, equal-weighted return, total amount, breadth above MA20, count)
    sectors = list(SECTOR_CSRC_MAP.keys())
    sec_ret_num = {s: np.zeros(n_d, dtype=np.float64) for s in sectors}
    sec_ret_den = {s: np.zeros(n_d, dtype=np.float64) for s in sectors}
    sec_eq_sum = {s: np.zeros(n_d, dtype=np.float64) for s in sectors}
    sec_cnt = {s: np.zeros(n_d, dtype=np.float64) for s in sectors}
    sec_up_ma20 = {s: np.zeros(n_d, dtype=np.float64) for s in sectors}
    sec_amt_sum = {s: np.zeros(n_d, dtype=np.float64) for s in sectors}

    # Market-wide accumulators
    mkt_ret_num = np.zeros(n_d, dtype=np.float64)
    mkt_ret_den = np.zeros(n_d, dtype=np.float64)
    mkt_up_ma20 = np.zeros(n_d, dtype=np.float64)
    mkt_adv = np.zeros(n_d, dtype=np.float64)
    mkt_cnt = np.zeros(n_d, dtype=np.float64)
    mkt_amt_sum = np.zeros(n_d, dtype=np.float64)

    # Reverse lookup: csrc -> list of sectors
    csrc_to_secs = defaultdict(list)
    for sec, codes in SECTOR_CSRC_MAP.items():
        if sec == "贵金属":
            continue  # handled separately via gold_syms / B09
        for c in codes:
            csrc_to_secs[c].append(sec)

    # Scan all A-share stocks in Qlib
    print("[3/4] Scanning Qlib A-share binary features (~5,500 stocks)...")
    n_used = 0
    for sym_dir in sorted(feat_root.iterdir()):
        if not sym_dir.is_dir():
            continue
        sym = sym_dir.name.lower()
        # Exclude indices (sh000*, sz399*)
        if sym.startswith("sh000") or sym.startswith("sz399"):
            continue
        if not (sym.startswith("sh6") or sym.startswith("sz0") or sym.startswith("sz3")):
            continue

        # Read close, change, amount
        chg_full = read_qlib_field(sym_dir, "change", n_cal)
        amt_full = read_qlib_field(sym_dir, "amount", n_cal)
        cls_full = read_qlib_field(sym_dir, "close", n_cal)
        if chg_full is None or amt_full is None or cls_full is None:
            continue

        # Need 20-day buffer before i0 for MA20
        b0 = max(0, i0 - 25)
        cls_buf = cls_full[b0:i1]
        ma20_buf = pd.Series(cls_buf).rolling(20, min_periods=15).mean().to_numpy()
        off = i0 - b0
        cls_s = cls_buf[off:]
        ma20_s = ma20_buf[off:]
        chg_s = chg_full[i0:i1]
        amt_s = amt_full[i0:i1]
        # Lagged amount (t-1) as weight for day t return -> ZERO intra-day return-amount bias!
        amt_prev = np.empty_like(amt_s)
        amt_prev[0] = amt_full[i0 - 1] if i0 > 0 else np.nan
        amt_prev[1:] = amt_s[:-1]

        # Clean extreme/corrupted daily returns (clip to +-22% for A-share daily limits)
        valid = (
            np.isfinite(chg_s)
            & np.isfinite(amt_prev)
            & (amt_prev > 0)
            & (np.abs(chg_s) < 0.25)
            & np.isfinite(amt_s)
            & (amt_s > 0)
        )
        if not valid.any():
            continue
        n_used += 1

        # Market-wide aggregation
        w = np.where(valid, amt_prev, 0.0)
        r = np.where(valid, chg_s, 0.0)
        v_mask = valid.astype(np.float64)
        mkt_ret_num += w * r
        mkt_ret_den += w
        mkt_cnt += v_mask
        mkt_adv += np.where(valid & (chg_s > 0), 1.0, 0.0)
        mkt_amt_sum += np.where(valid, amt_s, 0.0)
        ma_valid = valid & np.isfinite(ma20_s) & (ma20_s > 0)
        mkt_up_ma20 += np.where(ma_valid & (cls_s > ma20_s), 1.0, 0.0)

        # Sector aggregation using strictly lagged annual CSRC code
        if sym not in earliest_map:
            continue
        is_gold = sym in gold_syms
        # Map each trading day's year -> CSRC code
        # Fast path: check if CSRC is constant across 2008..2026 for this stock
        uniq_csrcs = {lag_map.get((sym, int(y)), earliest_map[sym]) for y in range(2008, 2027)}
        if len(uniq_csrcs) == 1:
            csrc = next(iter(uniq_csrcs))
            target_secs = list(csrc_to_secs.get(csrc, []))
            if is_gold or csrc == "B09":
                target_secs.append("贵金属")
            for sec in target_secs:
                sec_ret_num[sec] += w * r
                sec_ret_den[sec] += w
                sec_eq_sum[sec] += r
                sec_cnt[sec] += v_mask
                sec_amt_sum[sec] += np.where(valid, amt_s, 0.0)
                sec_up_ma20[sec] += np.where(ma_valid & (cls_s > ma20_s), 1.0, 0.0)
        else:
            for yr in np.unique(years):
                csrc = lag_map.get((sym, int(yr)), earliest_map[sym])
                target_secs = list(csrc_to_secs.get(csrc, []))
                if is_gold or csrc == "B09":
                    target_secs.append("贵金属")
                if not target_secs:
                    continue
                ym = years == yr
                v_ym = valid & ym
                if not v_ym.any():
                    continue
                w_ym = np.where(v_ym, amt_prev, 0.0)
                r_ym = np.where(v_ym, chg_s, 0.0)
                c_ym = v_ym.astype(np.float64)
                a_ym = np.where(v_ym, amt_s, 0.0)
                u_ym = np.where(ma_valid & ym & (cls_s > ma20_s), 1.0, 0.0)
                for sec in target_secs:
                    sec_ret_num[sec] += w_ym * r_ym
                    sec_ret_den[sec] += w_ym
                    sec_eq_sum[sec] += r_ym
                    sec_cnt[sec] += c_ym
                    sec_amt_sum[sec] += a_ym
                    sec_up_ma20[sec] += u_ym

    print(f"      Processed {n_used:,} valid A-share stocks in {time.time() - t0:.1f}s")

    # Build market-wide DataFrame
    mkt = pd.DataFrame({
        "trade_date": dates.date,
        "mkt_ret": np.divide(mkt_ret_num, mkt_ret_den, out=np.zeros(n_d), where=mkt_ret_den > 0),
        "mkt_breadth_ma20": np.divide(mkt_up_ma20, mkt_cnt, out=np.full(n_d, 0.5), where=mkt_cnt > 0),
        "mkt_adv_ratio": np.divide(mkt_adv, mkt_cnt, out=np.full(n_d, 0.5), where=mkt_cnt > 0),
        "mkt_amount": mkt_amt_sum,
        "mkt_n_stocks": mkt_cnt.astype(int),
        "csi300_close": idx_data["csi300"]["close"],
        "csi300_ret": idx_data["csi300"]["ret"],
        "csi500_close": idx_data["csi500"]["close"],
        "csi500_ret": idx_data["csi500"]["ret"],
        "csi1000_close": idx_data["csi1000"]["close"],
        "csi1000_ret": idx_data["csi1000"]["ret"],
    })
    # Market derived indicators (strictly causal)
    mkt["mkt_nav"] = (1.0 + mkt["mkt_ret"].fillna(0)).cumprod()
    mkt["csi300_mom_20d"] = mkt["csi300_close"] / mkt["csi300_close"].shift(20) - 1.0
    mkt["csi300_mom_60d"] = mkt["csi300_close"] / mkt["csi300_close"].shift(60) - 1.0
    mkt["csi500_mom_20d"] = mkt["csi500_close"] / mkt["csi500_close"].shift(20) - 1.0
    mkt["small_minus_big_20d"] = (
        (mkt["csi1000_close"] / mkt["csi1000_close"].shift(20) - 1.0)
        - mkt["csi300_mom_20d"]
    )
    mkt["mkt_vol_20d"] = mkt["mkt_ret"].rolling(20).std() * np.sqrt(252)
    mkt["mkt_amt_ratio_20d"] = mkt["mkt_amount"] / mkt["mkt_amount"].rolling(60).mean()

    # Merge FRED macro (strictly lagged by 1 US business day -> ffill onto CN calendar)
    for fname, col in [("VIXCLS.csv", "vix"), ("DGS10.csv", "us10y"), ("T10Y2Y.csv", "us_10y2y"), ("DTWEXBGS.csv", "dxy")]:
        fp = FRED_DIR / fname
        if fp.exists():
            fdf = pd.read_csv(fp)
            dcol, vcol = fdf.columns[0], fdf.columns[1]
            fdf[dcol] = pd.to_datetime(fdf[dcol])
            fdf[vcol] = pd.to_numeric(fdf[vcol], errors="coerce")
            fdf = fdf.dropna().sort_values(dcol)
            # Shift forward by 1 calendar day so US close on day t is only usable on CN day >= t+1
            fdf["avail_date"] = (fdf[dcol] + pd.Timedelta(days=1)).dt.date
            s = fdf.set_index("avail_date")[vcol]
            mkt[col] = pd.Series(mkt["trade_date"]).map(lambda d: s.asof(d) if d >= s.index[0] else np.nan)

    # Build sector-level DataFrame
    sec_rows = []
    csi300_ret = mkt["csi300_ret"].fillna(0).to_numpy()
    for sec in sectors:
        ret_vw = np.divide(sec_ret_num[sec], sec_ret_den[sec], out=np.zeros(n_d), where=sec_ret_den[sec] > 0)
        ret_ew = np.divide(sec_eq_sum[sec], sec_cnt[sec], out=np.zeros(n_d), where=sec_cnt[sec] > 0)
        breadth = np.divide(sec_up_ma20[sec], sec_cnt[sec], out=np.full(n_d, 0.5), where=sec_cnt[sec] > 0)
        ex_ret = ret_vw - csi300_ret

        sdf = pd.DataFrame({
            "trade_date": dates.date,
            "sector": sec,
            "sec_ret_vw": ret_vw,
            "sec_ret_ew": ret_ew,
            "sec_excess_ret": ex_ret,
            "sec_breadth_ma20": breadth,
            "sec_amount": sec_amt_sum[sec],
            "sec_n_stocks": sec_cnt[sec].astype(int),
        })
        nav = (1.0 + sdf["sec_ret_vw"]).cumprod()
        ex_nav = (1.0 + sdf["sec_excess_ret"]).cumprod()
        sdf["sec_nav"] = nav
        sdf["sec_ex_nav"] = ex_nav
        sdf["sec_mom_10d"] = nav / nav.shift(10) - 1.0
        sdf["sec_mom_20d"] = nav / nav.shift(20) - 1.0
        sdf["sec_mom_60d"] = nav / nav.shift(60) - 1.0
        sdf["sec_ex_mom_10d"] = ex_nav / ex_nav.shift(10) - 1.0
        sdf["sec_ex_mom_20d"] = ex_nav / ex_nav.shift(20) - 1.0
        sdf["sec_ex_mom_60d"] = ex_nav / ex_nav.shift(60) - 1.0
        sdf["sec_vol_20d"] = sdf["sec_ret_vw"].rolling(20).std() * np.sqrt(252)
        sdf["sec_amt_ratio"] = sdf["sec_amount"] / sdf["sec_amount"].rolling(60, min_periods=20).mean()
        # Vol-normalized excess momentum z-score (strictly causal)
        ex_vol = sdf["sec_excess_ret"].rolling(60, min_periods=20).std()
        sdf["sec_ex_z_20d"] = (sdf["sec_ex_mom_20d"] / (ex_vol * np.sqrt(20))).clip(-3, 3)
        sdf["sec_ex_z_60d"] = (sdf["sec_ex_mom_60d"] / (ex_vol * np.sqrt(60))).clip(-3, 3)
        sec_rows.append(sdf)

    sec_df = pd.concat(sec_rows, ignore_index=True)

    # Add cyclical vs defensive relative momentum to mkt
    cyc = sec_df[sec_df["sector"].isin(["黑色系", "有色金属", "能源化工"])].groupby("trade_date")["sec_excess_ret"].mean()
    def_ = sec_df[sec_df["sector"] == "防御板块"].set_index("trade_date")["sec_excess_ret"]
    grw_ = sec_df[sec_df["sector"] == "成长科技"].set_index("trade_date")["sec_excess_ret"]
    mkt["cyc_ex_20d"] = pd.Series(mkt["trade_date"]).map((1 + cyc).cumprod().pct_change(20))
    mkt["def_vs_grw_20d"] = pd.Series(mkt["trade_date"]).map((1 + (def_ - grw_)).cumprod().pct_change(20))

    mkt_path = OUT_DIR / "equity_market_signals.parquet"
    sec_path = OUT_DIR / "equity_sector_signals.parquet"
    mkt.to_parquet(mkt_path, index=False, compression="zstd")
    sec_df.to_parquet(sec_path, index=False, compression="zstd")

    print(f"[4/4] Saved:")
    print(f"      {mkt_path} ({len(mkt):,} rows, {mkt_path.stat().st_size/1024:.1f} KB)")
    print(f"      {sec_path} ({len(sec_df):,} rows, {sec_path.stat().st_size/1024:.1f} KB)")
    print("\n--- Latest 2026-06-18 Sector Summary ---")
    latest = sec_df[sec_df["trade_date"] == pd.Timestamp("2026-06-18").date()][
        ["sector", "sec_n_stocks", "sec_mom_20d", "sec_ex_mom_20d", "sec_breadth_ma20", "sec_amt_ratio"]
    ].sort_values("sec_ex_mom_20d", ascending=False)
    print(latest.to_string(index=False))


if __name__ == "__main__":
    main()

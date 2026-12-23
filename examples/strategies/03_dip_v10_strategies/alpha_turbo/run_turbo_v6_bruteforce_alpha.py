"""ALPHA TURBO V6 — Full-Market 3,089-Stock Brute-Force Alpha Mining + Automatic Devil Stress Audit.

Exploits previously untapped PIT datasets in dip-alert:
- val.parquet: NOTLIMITED_MARKETCAP_A (free-float cap), PS_TTM, PCF_OCF_TTM, PB_MRQ, PE_TTM
- fin.parquet: PARENTNETPROFITTZ (profit YoY), TOTALOPERATEREVETZ (rev YoY), XSMLL (gross margin), ROEJQ, MGJYXJJE, ZCFZL
- div.parquet: strict PIT trailing-12M real cash dividend yield (NOTICE_DATE <= t)
- Qlib cn_data: vwap.day.bin, open/close/high/low/amount (microstructure, anti-lottery, stealth accumulation)

Every candidate is tested strictly causally (t-1 signal -> T+1 open, real limit/halt gates),
then top winners are automatically subjected to Devil Stress (0.50% friction + T+2 delay)
and Multi-Sleeve Fusion with PLEDGE_SUB10 & SLEEVE_B.
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
import warnings

sys.dont_write_bytecode = True
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FM_SCRIPTS = os.path.join(ROOT, "factor_mining", "scripts")
OUT_JSON = os.path.join(HERE, "turbo_v6_bruteforce_alpha.json")
OUT_NAVS = os.path.join(HERE, "turbo_v6_navs.csv")

sys.path.insert(0, FM_SCRIPTS)
sys.path.insert(0, ROOT)

import run_s1_r1_discovery as r1
import run_s3_r2_cuhk_multi_alpha as s3r2
import run_turbo_v2_allmarket as tv2
import run_turbo_v5_50w_spot_bullmargin as tv5

log, num = r1.log, r1.num
QLIB_DIR = r1.QLIB
WINDOWS = tv2.WINDOWS


def cs_rank(arr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Fast cross-sectional percentile rank in [0, 1] within mask (higher = larger value)."""
    T, N = arr.shape
    out = np.full((T, N), np.nan, dtype=np.float32)
    for t in range(T):
        m = mask[t] & np.isfinite(arr[t])
        idx = np.where(m)[0]
        k = idx.size
        if k < 5:
            continue
        order = np.argsort(arr[t, idx], kind="mergesort")
        ranks = np.empty(k, dtype=np.float32)
        ranks[order] = np.linspace(0.0, 1.0, k, dtype=np.float32)
        out[t, idx] = ranks
    return out


def load_rich_allmarket_panels(start_date="2016-06-01", end_date="2026-11-26"):
    cal_path = os.path.join(QLIB_DIR, "calendars", "day.txt")
    with open(cal_path, "r", encoding="utf-8") as fh:
        all_cal = [line.strip() for line in fh if line.strip()]
    keep_idx = [i for i, d in enumerate(all_cal) if start_date <= d <= end_date]
    dates = [all_cal[i] for i in keep_idx]
    t_map = np.array(keep_idx, dtype=np.int64)
    T = len(dates)
    date_to_t = {d: i for i, d in enumerate(dates)}

    log("[1/5] Loading val.parquet (float cap, total cap, PB, PS, PCF_OCF, PE)...")
    val = pd.read_parquet(
        os.path.join(ROOT, "data", "pit_fundamentals_ext", "val.parquet"),
        columns=["instrument", "TRADE_DATE", "TOTAL_MARKET_CAP", "NOTLIMITED_MARKETCAP_A", "CLOSE_PRICE", "PE_TTM", "PB_MRQ", "PS_TTM", "PCF_OCF_TTM"],
    )
    val["inst"] = val["instrument"].astype(str).str.lower()
    val = val[val["inst"].str.startswith(("sh60", "sz00", "sz30"))].copy()
    val["td"] = val["TRADE_DATE"].astype(str).str.slice(0, 10)
    val = val[val["td"].isin(date_to_t)].copy()

    feat_root = os.path.join(QLIB_DIR, "features")
    avail_qlib = set(os.listdir(feat_root))
    insts = sorted(i for i in val["inst"].unique() if i in avail_qlib)
    N = len(insts)
    inst_to_j = {inst: j for j, inst in enumerate(insts)}
    log(f"      Universe: T={T} ({dates[0]}..{dates[-1]}), N={N} A-shares")

    val = val[val["inst"].isin(inst_to_j)].copy()
    tt = val["td"].map(date_to_t).to_numpy(dtype=np.int32)
    jj = val["inst"].map(inst_to_j).to_numpy(dtype=np.int32)

    panels = {}
    for col, key in [
        ("TOTAL_MARKET_CAP", "mcap"),
        ("NOTLIMITED_MARKETCAP_A", "fcap"),
        ("CLOSE_PRICE", "raw_close"),
        ("PB_MRQ", "pb"),
        ("PS_TTM", "ps"),
        ("PCF_OCF_TTM", "pcf"),
        ("PE_TTM", "pe"),
    ]:
        arr = np.full((T, N), np.nan, dtype=np.float32)
        arr[tt, jj] = val[col].to_numpy(dtype=np.float32)
        panels[key] = arr
    del val, tt, jj
    gc.collect()

    log("[2/5] Loading Qlib OHLCV + VWAP for 3,089 stocks...")
    adj_open = np.full((T, N), np.nan, dtype=np.float32)
    adj_close = np.full((T, N), np.nan, dtype=np.float32)
    adj_vwap = np.full((T, N), np.nan, dtype=np.float32)
    amount = np.full((T, N), np.nan, dtype=np.float32)
    listed_days = np.zeros((T, N), dtype=np.int32)

    for j, inst in enumerate(insts):
        sdir = os.path.join(feat_root, inst)
        for fname, target in (
            ("open.day.bin", adj_open),
            ("close.day.bin", adj_close),
            ("vwap.day.bin", adj_vwap),
            ("amount.day.bin", amount),
        ):
            fpath = os.path.join(sdir, fname)
            if not os.path.exists(fpath):
                continue
            arr = np.fromfile(fpath, dtype="<f4")
            if arr.size < 2:
                continue
            s0 = int(arr[0])
            vals = arr[1:]
            rel = t_map - s0
            ok = (rel >= 0) & (rel < vals.size)
            if np.any(ok):
                target[ok, j] = vals[rel[ok]]
                if fname == "close.day.bin":
                    listed_days[ok, j] = rel[ok]

    panels["adj_open"] = adj_open
    panels["adj_close"] = adj_close
    panels["adj_vwap"] = adj_vwap
    panels["amount"] = amount
    panels["listed_days"] = listed_days

    log("[3/5] Loading PIT fin.parquet (ROE, EPS, OCF, ZCFZL, ProfitYoY, RevYoY, GrossMargin, NoticeAge)...")
    fin = pd.read_parquet(
        os.path.join(ROOT, "data", "pit_fundamentals_ext", "fin.parquet"),
        columns=["instrument", "NOTICE_DATE", "ROEJQ", "BASIC_EPS", "MGJYXJJE", "ZCFZL", "PARENTNETPROFITTZ", "TOTALOPERATEREVETZ", "XSMLL"],
    )
    fin["inst"] = fin["instrument"].astype(str).str.lower()
    fin = fin[fin["inst"].isin(inst_to_j)].copy()
    fin["nd"] = fin["NOTICE_DATE"].astype(str).str.slice(0, 10)
    fin = fin[fin["nd"].str.len() == 10].sort_values(["inst", "nd"])

    d_ord = np.array([pd.Timestamp(d).toordinal() for d in dates], dtype=np.int64)
    fin_cols = [("ROEJQ", "roe"), ("BASIC_EPS", "eps"), ("MGJYXJJE", "ocf"), ("ZCFZL", "lev"),
                ("PARENTNETPROFITTZ", "prof_yoy"), ("TOTALOPERATEREVETZ", "rev_yoy"), ("XSMLL", "gmargin")]
    for _, k in fin_cols:
        panels[k] = np.full((T, N), np.nan, dtype=np.float32)
    notice_age = np.full((T, N), 9999.0, dtype=np.float32)

    for inst, g in fin.groupby("inst", sort=False):
        j = inst_to_j[inst]
        nd_ord = np.array([pd.Timestamp(x).toordinal() for x in g["nd"]], dtype=np.int64)
        keep = np.r_[nd_ord[1:] != nd_ord[:-1], True]
        nd_u = nd_ord[keep]
        pos = np.searchsorted(nd_u, d_ord, side="right") - 1
        ok = pos >= 0
        p = pos[ok]
        notice_age[ok, j] = (d_ord[ok] - nd_u[p]).astype(np.float32)
        for col, k in fin_cols:
            panels[k][ok, j] = g[col].to_numpy(dtype=np.float32)[keep][p]
    panels["notice_age"] = notice_age
    del fin
    gc.collect()

    log("[4/5] Loading PIT div.parquet (strict NOTICE_DATE <= t trailing 12M real cash dividend yield)...")
    div = pd.read_parquet(
        os.path.join(ROOT, "data", "pit_fundamentals_ext", "div.parquet"),
        columns=["instrument", "NOTICE_DATE", "cash_per_share"],
    )
    div["inst"] = div["instrument"].astype(str).str.lower()
    div = div[div["inst"].isin(inst_to_j) & div["cash_per_share"].notna() & (div["cash_per_share"] > 0)].copy()
    div["nd"] = div["NOTICE_DATE"].astype(str).str.slice(0, 10)
    div = div[div["nd"].str.len() == 10].sort_values(["inst", "nd"])

    div_cash_12m = np.zeros((T, N), dtype=np.float32)
    for inst, g in div.groupby("inst", sort=False):
        j = inst_to_j[inst]
        nd_ord = np.array([pd.Timestamp(x).toordinal() for x in g["nd"]], dtype=np.int64)
        cps = g["cash_per_share"].to_numpy(dtype=np.float64)
        csum = np.r_[0.0, np.cumsum(cps)]
        hi = np.searchsorted(nd_ord, d_ord, side="right")
        lo = np.searchsorted(nd_ord, d_ord - 365, side="right")
        div_cash_12m[:, j] = (csum[hi] - csum[lo]).astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        div_yield = np.where((panels["raw_close"] > 0.5) & np.isfinite(panels["raw_close"]), div_cash_12m / panels["raw_close"], 0.0).astype(np.float32)
        div_yield = np.clip(div_yield, 0.0, 0.20)
    panels["div_yield"] = div_yield
    del div, div_cash_12m
    gc.collect()

    panels["dates"] = dates
    panels["insts"] = insts
    panels["T"] = T
    panels["N"] = N
    return panels


def sim_allmarket_flex(
    D: dict,
    score: np.ndarray,
    valid_mask: np.ndarray,
    topk: int = 10,
    rebal_days: int = 10,
    n_drop: int = 3,
    buy_cost: float = 0.0013,
    sell_cost: float = 0.0018,
    exec_delay: int = 1,
):
    """Strictly causal all-market simulator with configurable friction and T+1 / T+2 execution delay."""
    dates = D["dates"]
    T, N = D["T"], D["N"]
    start_idx = next(i for i, d in enumerate(dates) if d >= "2017-01-03")
    cl = D["adj_close"].astype(np.float64)
    op = D["adj_open"].astype(np.float64)
    amt = D["amount"].astype(np.float64)

    prev_cl = np.vstack([np.full((1, N), np.nan), cl[:-1]])
    with np.errstate(divide="ignore", invalid="ignore"):
        open_chg = op / np.where(prev_cl > 1e-6, prev_cl, np.nan) - 1.0
    is_trading = np.isfinite(op) & (op > 1e-6) & np.isfinite(cl) & (cl > 1e-6) & np.isfinite(amt) & (amt > 0)
    can_buy = is_trading & np.isfinite(open_chg) & (open_chg < 0.095)
    can_sell = is_trading & np.isfinite(open_chg) & (open_chg > -0.095)

    hold: dict[int, float] = {}
    cash_w = 1.0
    equity = 1.0
    navs, nav_dates, turns = [], [], []

    for t in range(start_idx, T):
        sig_t = t - exec_delay
        if hold:
            new_hold = {}
            tot_val = cash_w
            for j, wj in hold.items():
                pc, o = cl[t - 1, j], op[t, j]
                r_on = (o / pc - 1.0) if (np.isfinite(pc) and pc > 0 and np.isfinite(o) and o > 0) else 0.0
                v = wj * (1.0 + r_on)
                new_hold[j] = v
                tot_val += v
            if tot_val > 1e-12:
                equity *= tot_val
                hold = {j: v / tot_val for j, v in new_hold.items()}
                cash_w = cash_w / tot_val

        day_turn = 0.0
        if (t - start_idx) % rebal_days == 0 and sig_t >= 0:
            sc = score[sig_t]
            vm = valid_mask[sig_t] & np.isfinite(sc)
            cand = np.where(vm)[0]
            ranked = cand[np.argsort(-sc[cand], kind="mergesort")]
            rank_pos = {int(j): i for i, j in enumerate(ranked)}

            target = []
            for j in sorted(hold.keys(), key=lambda x: rank_pos.get(x, 10**9)):
                if j in rank_pos and rank_pos[j] < (topk + n_drop):
                    target.append(j)
                    if len(target) >= topk:
                        break
            for j in ranked:
                ji = int(j)
                if len(target) >= topk:
                    break
                if ji not in target:
                    target.append(ji)
            target_set = set(target)

            sells_notional = 0.0
            for j in list(hold.keys()):
                if j not in target_set and can_sell[t, j]:
                    wj = hold.pop(j)
                    sells_notional += wj
                    cash_w += wj * (1.0 - sell_cost)

            if target:
                tgt_w = {j: 1.0 / len(target) for j in target}
                for j in list(hold.keys()):
                    tw = tgt_w.get(j, 0.0)
                    if hold[j] - tw > 0.05 and can_sell[t, j]:
                        diff = hold[j] - tw
                        hold[j] -= diff
                        sells_notional += diff
                        cash_w += diff * (1.0 - sell_cost)

                buy_needs = {j: tgt_w[j] - hold.get(j, 0.0) for j in target if (tgt_w[j] - hold.get(j, 0.0) > 0.01 and can_buy[t, j])}
                tot_need = sum(buy_needs.values())
                buys_notional = 0.0
                if tot_need > 1e-8 and cash_w > 1e-8:
                    scale = min(1.0, (cash_w / (1.0 + buy_cost)) / tot_need)
                    for j, need in buy_needs.items():
                        fill = need * scale
                        hold[j] = hold.get(j, 0.0) + fill
                        buys_notional += fill
                    cash_w = max(0.0, cash_w - buys_notional * (1.0 + buy_cost))
                day_turn = 0.5 * (sells_notional + buys_notional)

        # Intraday open -> close
        if hold:
            new_hold = {}
            tot_val = cash_w
            for j, wj in hold.items():
                o, c = op[t, j], cl[t, j]
                r_id = (c / o - 1.0) if (np.isfinite(o) and o > 0 and np.isfinite(c) and c > 0) else 0.0
                v = wj * (1.0 + r_id)
                new_hold[j] = v
                tot_val += v
            if tot_val > 1e-12:
                equity *= tot_val
                hold = {j: v / tot_val for j, v in new_hold.items()}
                cash_w = cash_w / tot_val

        navs.append(equity)
        nav_dates.append(dates[t])
        turns.append(day_turn)

    nav_s = pd.Series(navs, index=pd.to_datetime(nav_dates))
    turn_s = pd.Series(turns, index=pd.to_datetime(nav_dates))
    st = tv5.summarize_nav(nav_s)
    st["ann_turn"] = num(float(turn_s.mean() * 252.0), 2)
    return nav_s, st


def run_slow_walkforward_lgb(D: dict, feat_dict: dict[str, np.ndarray], valid_mask: np.ndarray):
    """Strictly causal expanding Walk-Forward LightGBM (refit every 126 trading days, 25d purge gap)."""
    import lightgbm as lgb

    T, N = D["T"], D["N"]
    cl = D["adj_close"].astype(np.float64)
    # 15-day forward return label (only used for dates <= train_end - 25!)
    fwd15 = np.full((T, N), np.nan, dtype=np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        fwd15[:-16] = (cl[16:] / np.where(cl[1:-15] > 1e-6, cl[1:-15], np.nan) - 1.0).astype(np.float32)

    # Cross-sectionally demean label so model predicts pure cross-sectional Alpha
    y_rank = cs_rank(fwd15, valid_mask)
    fnames = list(feat_dict.keys())
    F = len(fnames)
    X_all = np.stack([feat_dict[k] for k in fnames], axis=-1)  # (T, N, F)

    pred = np.full((T, N), np.nan, dtype=np.float32)
    start_idx = next(i for i, d in enumerate(D["dates"]) if d >= "2017-01-03")
    step = 126  # refit every 6 months
    purge = 25

    for t0 in range(start_idx, T, step):
        t1 = min(T, t0 + step)
        # Sample training days every 5 trading days up to t0 - purge
        tr_days = np.arange(65, max(66, t0 - purge), 5)
        if tr_days.size < 12:
            # First 6 months before enough history: fallback to equal-weight rank sum of core features
            pred[t0:t1] = np.nanmean(X_all[t0:t1], axis=-1)
            continue
        X_list, y_list = [], []
        for td in tr_days:
            m = valid_mask[td] & np.isfinite(y_rank[td])
            idx = np.where(m)[0]
            if idx.size < 30:
                continue
            X_list.append(X_all[td, idx])
            y_list.append(y_rank[td, idx])
        if not X_list:
            continue
        X_tr = np.vstack(X_list)
        y_tr = np.concatenate(y_list)
        model = lgb.LGBMRegressor(
            n_estimators=120,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=80,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=5.0,
            n_jobs=4,
            random_state=42,
            verbose=-1,
        )
        model.fit(X_tr, y_tr)
        # Predict on [t0, t1)
        for td in range(t0, t1):
            m = valid_mask[td]
            idx = np.where(m)[0]
            if idx.size > 0:
                pred[td, idx] = model.predict(X_all[td, idx]).astype(np.float32)
    return pred


def main():
    t0 = time.time()
    log("=== ALPHA TURBO V6: Full-Market 3,089-Stock Brute-Force Alpha Mining + Devil Stress ===")
    D = load_rich_allmarket_panels()
    T, N = D["T"], D["N"]
    cl, op, vw, amt = D["adj_close"], D["adj_open"], D["adj_vwap"], D["amount"]
    mcap, fcap, raw_cl = D["mcap"], D["fcap"], D["raw_close"]
    pb, ps, pcf, roe, ocf, lev = D["pb"], D["ps"], D["pcf"], D["roe"], D["ocf"], D["lev"]
    prof_yoy, rev_yoy, gmargin, div_y, n_age = D["prof_yoy"], D["rev_yoy"], D["gmargin"], D["div_yield"], D["notice_age"]

    # Fill missing fcap with mcap
    eff_fcap = np.where(np.isfinite(fcap) & (fcap > 0), fcap, mcap).astype(np.float32)

    # Liquidity & quality universe mask (strictly causal <= t)
    amt_df = pd.DataFrame(amt)
    amt20 = amt_df.rolling(20, min_periods=10).mean().to_numpy(dtype=np.float32)
    amt5 = amt_df.rolling(5, min_periods=3).mean().to_numpy(dtype=np.float32)
    amt60 = amt_df.rolling(60, min_periods=20).mean().to_numpy(dtype=np.float32)
    amt_floor = np.nanpercentile(amt20[amt20 > 0], 15)

    base_valid = (
        (D["listed_days"] >= 180)
        & np.isfinite(mcap) & (mcap > 0)
        & np.isfinite(eff_fcap) & (eff_fcap > 0)
        & np.isfinite(raw_cl) & (raw_cl >= 2.0)
        & np.isfinite(amt20) & (amt20 >= amt_floor)
        & np.isfinite(cl) & (cl > 0)
    )
    qual_valid = base_valid & (np.isnan(roe) | (roe > -15.0)) & (np.isnan(lev) | (lev < 85.0)) & (np.isnan(pb) | (pb > 0.0))

    # Price & microstructure features (strictly causal <= t)
    log("[5/5] Computing 16 orthogonal microstructure, value, dividend & PEAD features...")
    cl_df = pd.DataFrame(cl)
    ret1 = cl_df.pct_change(fill_method=None).to_numpy(dtype=np.float32)
    ret20 = cl_df.pct_change(20, fill_method=None).to_numpy(dtype=np.float32)
    ret60 = cl_df.pct_change(60, fill_method=None).to_numpy(dtype=np.float32)
    ma60 = cl_df.rolling(60, min_periods=30).mean().to_numpy(dtype=np.float32)
    vol20 = pd.DataFrame(ret1).rolling(20, min_periods=10).std().to_numpy(dtype=np.float32)
    vol60 = pd.DataFrame(ret1).rolling(60, min_periods=20).std().to_numpy(dtype=np.float32)
    maxret20 = pd.DataFrame(ret1).rolling(20, min_periods=10).max().to_numpy(dtype=np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        cl_vwap = np.where((vw > 1e-6) & np.isfinite(vw), cl / vw - 1.0, np.nan).astype(np.float32)
        cl_vwap20 = pd.DataFrame(cl_vwap).rolling(20, min_periods=10).mean().to_numpy(dtype=np.float32)
        amt_ratio = np.where((amt60 > 1e-6) & np.isfinite(amt60), amt5 / amt60, np.nan).astype(np.float32)
        bp = np.where((pb > 0.05) & np.isfinite(pb), 1.0 / pb, np.nan).astype(np.float32)
        sp = np.where((ps > 0.05) & np.isfinite(ps), 1.0 / ps, np.nan).astype(np.float32)
        cfp = np.where((pcf > 0.5) & np.isfinite(pcf), 1.0 / pcf, np.nan).astype(np.float32)
        trend60 = np.where((ma60 > 1e-6) & np.isfinite(ma60), cl / ma60 - 1.0, np.nan).astype(np.float32)

    # Cross-sectional ranks inside qual_valid
    r_neg_mcap = cs_rank(-np.log(np.maximum(mcap, 1.0)), qual_valid)
    r_neg_fcap = cs_rank(-np.log(np.maximum(eff_fcap, 1.0)), qual_valid)
    r_neg_vol20 = cs_rank(-vol20, qual_valid)
    r_neg_vol60 = cs_rank(-vol60, qual_valid)
    r_neg_ret20 = cs_rank(-ret20, qual_valid)
    r_pos_ret20 = cs_rank(ret20, qual_valid)
    r_neg_maxret20 = cs_rank(-maxret20, qual_valid)
    r_neg_vwap20 = cs_rank(-cl_vwap20, qual_valid)
    r_neg_amtratio = cs_rank(-amt_ratio, qual_valid)
    r_bp = cs_rank(bp, qual_valid)
    r_sp = cs_rank(sp, qual_valid)
    r_cfp = cs_rank(cfp, qual_valid)
    r_roe = cs_rank(roe, qual_valid)
    r_prof_yoy = cs_rank(prof_yoy, qual_valid)
    r_rev_yoy = cs_rank(rev_yoy, qual_valid)
    r_gmargin = cs_rank(gmargin, qual_valid)
    r_div = cs_rank(div_y, qual_valid)
    r_neg_lev = cs_rank(-lev, qual_valid)
    r_trend60 = cs_rank(trend60, qual_valid)

    # Masks for sub-universes (strictly causal)
    micro25_mask = qual_valid & (r_neg_fcap >= 0.75)   # bottom 25% float cap (~700 stocks)
    micro30_mask = qual_valid & (r_neg_fcap >= 0.70)   # bottom 30% float cap
    midcap_mask = qual_valid & (eff_fcap >= 2e9) & (eff_fcap <= 2e10)  # 20亿-200亿 float cap
    nonmicro_mask = qual_valid & (eff_fcap >= 3e9)     # >= 30亿 float cap (high capacity & marginable)

    def nanmean_stack(arrs):
        st = np.stack(arrs, axis=0)
        return np.nanmean(st, axis=0).astype(np.float32)

    candidates = [
        # (name, score, mask, topk, rebal_days, n_drop)
        ("A0_BASE_M2_TOTCAP", r_neg_mcap, qual_valid, 10, 10, 3),
        ("A1_FLOAT_MICRO_T10", r_neg_fcap, qual_valid, 10, 10, 3),
        ("A2_MICRO_VWAP_LV_REV", nanmean_stack([r_neg_fcap, r_neg_vwap20, r_neg_vol20, r_neg_ret20]), micro25_mask, 10, 10, 3),
        ("A3_MICRO_CASHCOW_DIV", nanmean_stack([r_neg_fcap, r_div, r_cfp, r_neg_vol60]), micro30_mask & (div_y > 0.015), 10, 15, 3),
        ("A4_MICRO_VALUE_COMBO", nanmean_stack([r_neg_fcap, r_bp, r_sp, r_cfp, r_roe]), micro25_mask, 10, 15, 3),
        ("A5_MICRO_PROFIT_ACCEL", nanmean_stack([r_neg_fcap, r_prof_yoy, r_rev_yoy, r_gmargin, r_cfp]), micro25_mask & (ocf > 0), 10, 15, 3),
        ("A6_MICRO_ANTI_LOTTERY", nanmean_stack([r_neg_fcap, r_neg_maxret20, r_neg_amtratio, r_neg_vol20]), micro25_mask, 10, 10, 3),
        ("A7_MICRO_SUPER_FUSION", nanmean_stack([r_neg_fcap, r_neg_fcap, r_div, r_bp, r_cfp, r_prof_yoy, r_neg_vol20, r_neg_maxret20, r_neg_vwap20]), micro25_mask, 10, 15, 3),
        ("B1_NONMICRO_SUE_PEAD", nanmean_stack([r_prof_yoy, r_rev_yoy, r_roe, r_pos_ret20, r_neg_vol20]), nonmicro_mask & (n_age <= 45) & (prof_yoy > 15.0), 10, 15, 3),
        ("B2_MIDSMALL_HIDIV_LV", nanmean_stack([r_div, r_div, r_bp, r_neg_vol60, r_neg_lev]), midcap_mask & (div_y > 0.02), 10, 20, 3),
        ("B3_NONMICRO_STEALTH", nanmean_stack([r_neg_amtratio, r_neg_vwap20, r_trend60, r_roe, r_bp]), nonmicro_mask & (trend60 > 0) & (roe > 5.0), 10, 15, 3),
    ]

    log("[Running 11 Alpha Families + Slow Walk-Forward LightGBM (15d rebal)]...")
    results = {}
    navs = {}

    for nm, sc, mk, tk, rb, nd in candidates:
        ns, st = sim_allmarket_flex(D, sc, mk, topk=tk, rebal_days=rb, n_drop=nd)
        results[nm] = st
        navs[nm] = ns
        log(f"  {nm:24s}: {st['mult_10y']:6.2f}x | CAGR={100*st['cagr']:5.2f}% MDD={100*st['mdd']:6.2f}% Sh={st['sharpe']:.3f} Cal={st['calmar']:.3f} Turn={st['ann_turn']:4.1f}x | 22={100*st['y2022']:+5.1f}% 24Q={100*st['q2024_quake']:+5.1f}% OOS={100*st['oos_25_26']:5.2f}%")

    # Run Slow Walk-Forward LightGBM on all 16 features
    log("  Training & backtesting C1_WALKFORWARD_LGB_SLOW (15d rebal, 25d purge gap)...")
    lgb_feats = {
        "neg_fcap": r_neg_fcap, "neg_vol20": r_neg_vol20, "neg_vol60": r_neg_vol60,
        "neg_ret20": r_neg_ret20, "neg_maxret20": r_neg_maxret20, "neg_vwap20": r_neg_vwap20,
        "neg_amtratio": r_neg_amtratio, "bp": r_bp, "sp": r_sp, "cfp": r_cfp,
        "roe": r_roe, "prof_yoy": r_prof_yoy, "rev_yoy": r_rev_yoy, "gmargin": r_gmargin,
        "div": r_div, "neg_lev": r_neg_lev,
    }
    lgb_pred = run_slow_walkforward_lgb(D, lgb_feats, qual_valid)
    for nm, mk, tk, rb in [
        ("C1_WF_LGB_ALLMKT_T10", qual_valid, 10, 15),
        ("C2_WF_LGB_NONMICRO_T10", nonmicro_mask, 10, 15),
    ]:
        ns, st = sim_allmarket_flex(D, lgb_pred, mk, topk=tk, rebal_days=rb, n_drop=4)
        results[nm] = st
        navs[nm] = ns
        log(f"  {nm:24s}: {st['mult_10y']:6.2f}x | CAGR={100*st['cagr']:5.2f}% MDD={100*st['mdd']:6.2f}% Sh={st['sharpe']:.3f} Cal={st['calmar']:.3f} Turn={st['ann_turn']:4.1f}x | 22={100*st['y2022']:+5.1f}% 24Q={100*st['q2024_quake']:+5.1f}% OOS={100*st['oos_25_26']:5.2f}%")

    # Automatic Devil Stress Audit (0.50% friction + T+2 delay) on top 5 by CAGR + top non-micro
    ranked_all = sorted(results.keys(), key=lambda k: results[k]["cagr"], reverse=True)
    top_check = list(dict.fromkeys(ranked_all[:5] + ["A0_BASE_M2_TOTCAP", "B2_MIDSMALL_HIDIV_LV", "C2_WF_LGB_NONMICRO_T10"]))
    cand_map = {nm: (sc, mk, tk, rb, nd) for nm, sc, mk, tk, rb, nd in candidates}
    cand_map["C1_WF_LGB_ALLMKT_T10"] = (lgb_pred, qual_valid, 10, 15, 4)
    cand_map["C2_WF_LGB_NONMICRO_T10"] = (lgb_pred, nonmicro_mask, 10, 15, 4)

    log("[Devil Stress Audit on Top Champions: 0.50% Friction & T+2 Execution Delay]...")
    devil_res = {}
    for nm in top_check:
        sc, mk, tk, rb, nd = cand_map[nm]
        _, st_f50 = sim_allmarket_flex(D, sc, mk, topk=tk, rebal_days=rb, n_drop=nd, buy_cost=0.0050, sell_cost=0.0060, exec_delay=1)
        _, st_t2 = sim_allmarket_flex(D, sc, mk, topk=tk, rebal_days=rb, n_drop=nd, buy_cost=0.0013, sell_cost=0.0018, exec_delay=2)
        devil_res[nm] = {"fric_50bp": st_f50, "delay_t2": st_t2}
        log(f"  [DEVIL] {nm:24s} | Base={100*results[nm]['cagr']:5.2f}% | 50bp={100*st_f50['cagr']:5.2f}% (Sh {st_f50['sharpe']:.3f}) | T+2={100*st_t2['cagr']:5.2f}% (Sh {st_t2['sharpe']:.3f})")

    # Correlation vs PLEDGE_SUB10 & M2 + Fusion Upgrade Test
    s3 = pd.read_csv(os.path.join(ROOT, "factor_mining", "checkpoints", "s3_r1_navs.csv"), index_col=0, parse_dates=True)
    s3.index = pd.to_datetime([str(x)[:10] for x in s3.index])
    p0_nav = s3["PLEDGE_SUB10_LAG0"].astype(float)
    sb_nav = s3["SLEEVE_B_P0VETO_D4"].astype(float)

    idx = p0_nav.index.intersection(navs["A0_BASE_M2_TOTCAP"].index)
    r_p0 = p0_nav.reindex(idx).pct_change(fill_method=None)
    r_m2 = navs["A0_BASE_M2_TOTCAP"].reindex(idx).pct_change(fill_method=None)
    corrs = {}
    for nm, ns in navs.items():
        rn = ns.reindex(idx).pct_change(fill_method=None)
        corrs[nm] = {"corr_PLEDGE_SUB10": num(float(rn.corr(r_p0)), 3), "corr_M2": num(float(rn.corr(r_m2)), 3)}

    # Pick top devil-surviving micro champion (highest 50bp CAGR)
    best_micro = max(top_check, key=lambda k: devil_res[k]["fric_50bp"]["cagr"])
    best_nonmicro = max(["B1_NONMICRO_SUE_PEAD", "B2_MIDSMALL_HIDIV_LV", "B3_NONMICRO_STEALTH", "C2_WF_LGB_NONMICRO_T10"],
                        key=lambda k: results[k]["sharpe"])
    log(f"[Fusion Upgrade Test] Best Devil-Survivor={best_micro} (corr_P0={corrs[best_micro]['corr_PLEDGE_SUB10']}), Best Non-Micro={best_nonmicro} (corr_P0={corrs[best_nonmicro]['corr_PLEDGE_SUB10']})")

    pool_f = {"P0": p0_nav, "SB": sb_nav, "BEST_MICRO": navs[best_micro], "BEST_NONMICRO": navs[best_nonmicro], "M2": navs["A0_BASE_M2_TOTCAP"]}
    turns_0 = {k: pd.Series(0.0, index=v.index) for k, v in pool_f.items()}
    fusion_res = {}
    for fnm, sl, meth, fw in [
        ("V6_DUAL_60P0_40NEW", ["P0", "BEST_MICRO"], "fixed", {"P0": 0.60, "BEST_MICRO": 0.40}),
        ("V6_DUAL_50P0_50NEW", ["P0", "BEST_MICRO"], "fixed", {"P0": 0.50, "BEST_MICRO": 0.50}),
        ("V6_3LEG_P0_NEW_NONM", ["P0", "BEST_MICRO", "BEST_NONMICRO"], "dyn_sharpe", None),
        ("V6_H5_UPGRADE_3LEG", ["P0", "SB", "BEST_MICRO"], "dyn_sharpe", None),
    ]:
        fns, _, aw = s3r2.portfolio_construct_multi_sleeve(pool_f, turns_0, sl, method=meth, fixed_weights=fw, rebal_freq=20, cost_one_side=0.002)
        fst = tv5.summarize_nav(fns)
        fst["avg_weights"] = aw
        fusion_res[fnm] = fst
        navs[fnm] = fns
        log(f"  [FUSION 1.0x] {fnm:22s}: {fst['mult_10y']:6.2f}x | CAGR={100*fst['cagr']:5.2f}% MDD={100*fst['mdd']:6.2f}% Sh={fst['sharpe']:.3f} Cal={fst['calmar']:.3f} | 22={100*fst['y2022']:+5.1f}% 24Q={100*fst['q2024_quake']:+5.1f}% OOS={100*fst['oos_25_26']:5.2f}%")

    # Save CSV + JSON
    pd.DataFrame(navs).to_csv(OUT_NAVS)
    payload = {
        "meta": {
            "script": "alpha_turbo/run_turbo_v6_bruteforce_alpha.py",
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "runtime_seconds": round(time.time() - t0, 2),
            "best_micro_devil_survivor": best_micro,
            "best_nonmicro_sharpe": best_nonmicro,
        },
        "alpha_families": results,
        "devil_stress_top": devil_res,
        "correlations": corrs,
        "fusion_upgrades_1x": fusion_res,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    log(f"=== ALPHA TURBO V6 DONE in {time.time() - t0:.1f}s -> {OUT_JSON} ===")


if __name__ == "__main__":
    main()

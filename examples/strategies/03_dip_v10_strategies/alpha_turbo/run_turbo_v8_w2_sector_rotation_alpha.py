"""ALPHA TURBO V8-W2 — Low-Correlation Mid/Large-Cap & Cross-Asset Orthogonal High-Return Alpha Mining.

Strict zero-lookahead (t-1 signal -> T+1 open execution, 2017-01-03 ~ 2026-11-26) search for
high-capacity / marginable (Total Market Cap >= 50亿 RMB or ETF-level) orthogonal Alpha legs
(daily return corr < 0.60 vs PLEDGE_SUB10 and T13_TOTCAP_NOOH_T8_10D):

- M1: Cross-asset / ETF risk-adjusted momentum rotation (Top2/Top3, 20d/60d/120d, 0.10% one-side cost)
- M2: 52-week high momentum (George-Hwang: Close/High250 + ROE>0 + low 20d vol, mcap>=50亿, Top10, 15d/20d)
- M3: Mid/Large-cap deep cash-flow value + mild reversal (1/PB + 1/PCF_OCF + DivYield + ROE + low vol + 20d rev, Top10, 20d)
- M4: High earnings growth + trend confirmation (ProfitYoY + RevYoY + Close>MA60 + low vol, mcap>=50亿, Top10, 15d)

Automatic Devil Stress (0.50% friction & T+2 delay), correlation matrix vs PLEDGE_SUB10 & T13,
and 3-leg 1.0x spot fusion benchmark vs PLEDGE_SUB10 + T13.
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
V13_SCRIPTS = os.path.join(ROOT, "v13_research", "scripts")
OUT_JSON = os.path.join(HERE, "turbo_v8_w2_sector_rotation_alpha.json")

sys.path.insert(0, FM_SCRIPTS)
sys.path.insert(0, V13_SCRIPTS)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

import run_s1_r1_discovery as r1
import run_s3_r2_cuhk_multi_alpha as s3r2
import run_turbo_v5_50w_spot_bullmargin as tv5
import run_turbo_v6_bruteforce_alpha as tv6
import v13_core

log, num = r1.log, r1.num

START_DATE = "2017-01-03"
END_DATE = "2026-11-26"
MCAP_50B = 5.0e9
MCAP_100B = 1.0e10

ETF_LABELS = {
    "513500": "SPX",
    "513100": "NDX",
    "518880": "GOLD",
    "512400": "METAL",
    "159985": "SOY",
    "511260": "B10Y",
    "511010": "B5Y",
    "510880": "DIV",
    "512890": "DIV_LV",
    "510300": "HS300",
    "510500": "ZZ500",
    "159915": "CYB",
    "513050": "KWEB",
}


def _load_etf_open_close(u: v13_core.Universe):
    """Load full-history ETF open & close panels aligned to u.close_full index, plus V8."""
    idx_full = u.close_full.index
    close_df = pd.DataFrame(index=idx_full, dtype=float)
    open_df = pd.DataFrame(index=idx_full, dtype=float)

    for code, lbl in ETF_LABELS.items():
        close_df[lbl] = u.close_full[code].astype(float)
        sub = u.sources["etf"][code]
        p = os.path.join(ROOT, "data", sub, f"{code}.csv")
        df = pd.read_csv(p)
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date").sort_index()
        df = df[~df.index.duplicated(keep="last")]
        op_s = df["open"].astype(float).reindex(idx_full)
        # Fallback to close if open is missing/non-positive on a trading day
        bad = (~np.isfinite(op_s)) | (op_s <= 0)
        op_s[bad] = close_df[lbl][bad]
        open_df[lbl] = op_s

    # Add V8 from v13_core (strictly daily close NAV; open = prev close so overnight=0, intraday=daily ret)
    v8_nav = u.v8_spliced_nav.reindex(idx_full)
    close_df["V8"] = v8_nav
    open_df["V8"] = v8_nav.shift(1)
    first_v8 = v8_nav.first_valid_index()
    if first_v8 is not None:
        open_df.loc[first_v8, "V8"] = v8_nav.loc[first_v8]

    return open_df, close_df


def sim_etf_momentum(
    open_df: pd.DataFrame,
    close_df: pd.DataFrame,
    pool_cols: list[str],
    lookback: int | str = 60,
    topk: int = 2,
    rebal_days: int = 20,
    cost_one_side: float = 0.0010,
    exec_delay: int = 1,
    abs_mom_filter: bool = False,
    safe_asset: str = "B5Y",
    inv_vol_weight: bool = False,
):
    """Strictly causal ETF / cross-asset risk-adjusted momentum rotation.

    Signal is computed strictly at t - exec_delay close; execution occurs at t open
    (overnight return on old weights, rebalance at open with one-sided cost, intraday return on new weights).
    """
    dates = close_df.index
    start_idx = int(np.searchsorted(dates.values, np.datetime64(START_DATE)))
    end_idx = int(np.searchsorted(dates.values, np.datetime64(END_DATE), side="right"))

    cols = list(dict.fromkeys(pool_cols + ([safe_asset] if abs_mom_filter and safe_asset in close_df.columns else [])))
    cl = close_df[cols].to_numpy(dtype=np.float64)
    op = open_df[cols].to_numpy(dtype=np.float64)
    col_to_j = {c: i for i, c in enumerate(cols)}
    pool_idx = [col_to_j[c] for c in pool_cols]
    safe_j = col_to_j.get(safe_asset, None)

    cl_sub = close_df[cols]
    ret1 = cl_sub.pct_change(fill_method=None)

    def _ram(L: int) -> np.ndarray:
        rL = cl_sub.pct_change(L, fill_method=None)
        vL = ret1.rolling(L, min_periods=max(10, L // 2)).std() * np.sqrt(252.0)
        ann_r = (1.0 + rL).clip(lower=1e-6) ** (252.0 / L) - 1.0
        sc = ann_r / (vL.clip(lower=0.03))
        return sc.to_numpy(dtype=np.float64)

    if lookback == "BLEND":
        sc20, sc60, sc120 = _ram(20), _ram(60), _ram(120)
        # Cross-sectional rank blend within pool at each date
        T_all, M = sc60.shape
        score = np.full((T_all, M), np.nan, dtype=np.float64)
        raw_mom = cl_sub.pct_change(60, fill_method=None).to_numpy(dtype=np.float64)
        for t in range(T_all):
            vals = []
            for arr in (sc20[t], sc60[t], sc120[t]):
                v = np.full(M, np.nan)
                ok = np.array([j for j in pool_idx if np.isfinite(arr[j])], dtype=int)
                if ok.size >= 2:
                    order = np.argsort(arr[ok])
                    rk = np.empty(ok.size)
                    rk[order] = np.linspace(0.0, 1.0, ok.size)
                    v[ok] = rk
                vals.append(v)
            score[t] = np.nanmean(np.vstack(vals), axis=0)
    else:
        L = int(lookback)
        score = _ram(L)
        raw_mom = cl_sub.pct_change(L, fill_method=None).to_numpy(dtype=np.float64)

    vol20 = (ret1.rolling(20, min_periods=10).std() * np.sqrt(252.0)).to_numpy(dtype=np.float64)

    hold: dict[int, float] = {}
    cash_w = 1.0
    equity = 1.0
    navs, nav_dates, turns = [], [], []

    for t in range(start_idx, end_idx):
        sig_t = t - exec_delay
        # 1. Overnight prev_close -> open on existing holdings
        if hold:
            new_hold = {}
            tot_val = cash_w * (1.0 + 0.02 / 252.0)
            for j, wj in hold.items():
                pc, o = cl[t - 1, j], op[t, j]
                r_on = (o / pc - 1.0) if (np.isfinite(pc) and pc > 0 and np.isfinite(o) and o > 0) else 0.0
                v = wj * (1.0 + r_on)
                new_hold[j] = v
                tot_val += v
            if tot_val > 1e-12:
                equity *= tot_val
                hold = {j: v / tot_val for j, v in new_hold.items()}
                cash_w = (cash_w * (1.0 + 0.02 / 252.0)) / tot_val
        else:
            equity *= (1.0 + 0.02 / 252.0)

        # 2. Rebalance at open[t] using strictly causal sig_t
        day_turn = 0.0
        if (t - start_idx) % rebal_days == 0 and sig_t >= 0:
            cands = [
                j for j in pool_idx
                if np.isfinite(score[sig_t, j]) and np.isfinite(op[t, j]) and op[t, j] > 0 and np.isfinite(cl[t, j]) and cl[t, j] > 0
            ]
            cands.sort(key=lambda j: score[sig_t, j], reverse=True)
            chosen = cands[:topk]

            tgt_w: dict[int, float] = {}
            if chosen:
                if inv_vol_weight:
                    ivs = {j: 1.0 / max(0.05, vol20[sig_t, j] if np.isfinite(vol20[sig_t, j]) else 0.15) for j in chosen}
                    s_iv = sum(ivs.values())
                    raw_w = {j: ivs[j] / s_iv for j in chosen}
                else:
                    raw_w = {j: 1.0 / len(chosen) for j in chosen}

                for j, wj in raw_w.items():
                    if abs_mom_filter and np.isfinite(raw_mom[sig_t, j]) and raw_mom[sig_t, j] <= 0.0:
                        if safe_j is not None and np.isfinite(op[t, safe_j]) and op[t, safe_j] > 0:
                            tgt_w[safe_j] = tgt_w.get(safe_j, 0.0) + wj
                        # else stays in cash
                    else:
                        tgt_w[j] = tgt_w.get(j, 0.0) + wj

            all_j = set(hold.keys()) | set(tgt_w.keys())
            turn_one_side = 0.5 * sum(abs(tgt_w.get(j, 0.0) - hold.get(j, 0.0)) for j in all_j)
            cost_paid = sum(abs(tgt_w.get(j, 0.0) - hold.get(j, 0.0)) for j in all_j) * cost_one_side
            equity *= max(1e-6, 1.0 - cost_paid)
            hold = {j: w for j, w in tgt_w.items() if w > 1e-9}
            cash_w = max(0.0, 1.0 - sum(hold.values()))
            day_turn = turn_one_side

        # 3. Intraday open -> close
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
    st = tv5.summarize_nav(nav_s)
    st["ann_turn"] = num(float(np.mean(turns) * 252.0), 2)
    return nav_s, st


def calc_corrs(nav_s: pd.Series, p0_nav: pd.Series, t13_nav: pd.Series) -> dict:
    idx = nav_s.index.intersection(p0_nav.index).intersection(t13_nav.index)
    r_x = nav_s.reindex(idx).pct_change(fill_method=None).dropna()
    r_p0 = p0_nav.reindex(r_x.index).pct_change(fill_method=None).dropna()
    r_t13 = t13_nav.reindex(r_x.index).pct_change(fill_method=None).dropna()
    common = r_x.index.intersection(r_p0.index).intersection(r_t13.index)
    c_p0 = float(r_x.reindex(common).corr(r_p0.reindex(common)))
    c_t13 = float(r_x.reindex(common).corr(r_t13.reindex(common)))
    return {
        "corr_p0": num(c_p0, 4),
        "corr_t13": num(c_t13, 4),
        "max_corr": num(max(c_p0, c_t13), 4),
        "ortho_pass": bool(max(c_p0, c_t13) < 0.60),
    }


def main():
    t0 = time.time()
    log("=== ALPHA TURBO V8-W2: Orthogonal High-Capacity Alpha Mining (M1/M2/M3/M4) ===")

    # Load benchmark NAVs: PLEDGE_SUB10 & T13_TOTCAP_NOOH_T8_10D
    s3 = pd.read_csv(os.path.join(ROOT, "factor_mining", "checkpoints", "s3_r1_navs.csv"), index_col=0, parse_dates=True)
    s3.index = pd.to_datetime([str(x)[:10] for x in s3.index])
    p0_nav = s3["PLEDGE_SUB10_LAG0"].astype(float).loc[START_DATE:END_DATE]

    v7 = pd.read_csv(os.path.join(HERE, "turbo_v7_navs.csv"), index_col=0, parse_dates=True)
    v7.index = pd.to_datetime([str(x)[:10] for x in v7.index])
    t13_nav = v7["T13_TOTCAP_NOOH_T8_10D"].astype(float).loc[START_DATE:END_DATE]

    p0_st = tv5.summarize_nav(p0_nav)
    t13_st = tv5.summarize_nav(t13_nav)
    p0_t13_corr = float(p0_nav.pct_change(fill_method=None).dropna().corr(t13_nav.pct_change(fill_method=None).dropna()))
    log(f"  [BENCH] PLEDGE_SUB10: {p0_st['mult_10y']:.2f}x CAGR={100*p0_st['cagr']:.2f}% MDD={100*p0_st['mdd']:.2f}% Sh={p0_st['sharpe']:.3f} Cal={p0_st['calmar']:.3f}")
    log(f"  [BENCH] T13_TOTCAP  : {t13_st['mult_10y']:.2f}x CAGR={100*t13_st['cagr']:.2f}% MDD={100*t13_st['mdd']:.2f}% Sh={t13_st['sharpe']:.3f} Cal={t13_st['calmar']:.3f} | corr(P0,T13)={p0_t13_corr:.3f}")

    all_results = {}
    all_navs = {}
    m1_configs = {}

    # ------------------------------------------------------------------
    # M1: Cross-asset / ETF Risk-Adjusted Momentum Rotation
    # ------------------------------------------------------------------
    log("[M1] Loading v13_core.load_universe() ETF pool + V8...")
    u = v13_core.load_universe()
    etf_open, etf_close = _load_etf_open_close(u)

    pool_core_etf = ["SPX", "NDX", "GOLD", "METAL", "SOY", "B10Y", "B5Y", "DIV"]
    pool_wide_etf = ["SPX", "NDX", "GOLD", "METAL", "SOY", "B10Y", "B5Y", "DIV", "DIV_LV", "HS300", "ZZ500", "CYB", "KWEB"]
    pool_core_v8 = ["SPX", "NDX", "GOLD", "METAL", "SOY", "B10Y", "B5Y", "DIV", "V8"]

    m1_specs = [
        # Core pure ETF (100% ETF-level)
        ("M1_ETF_CORE_T2_20D", pool_core_etf, 20, 2, 20, False, False),
        ("M1_ETF_CORE_T2_60D", pool_core_etf, 60, 2, 20, False, False),
        ("M1_ETF_CORE_T2_120D", pool_core_etf, 120, 2, 20, False, False),
        ("M1_ETF_CORE_T3_60D", pool_core_etf, 60, 3, 20, False, False),
        ("M1_ETF_CORE_T3_120D", pool_core_etf, 120, 3, 20, False, False),
        ("M1_ETF_CORE_T2_BLEND", pool_core_etf, "BLEND", 2, 20, False, False),
        ("M1_ETF_CORE_T2_60D_ABSF", pool_core_etf, 60, 2, 20, True, False),
        ("M1_ETF_CORE_T3_60D_IV", pool_core_etf, 60, 3, 20, True, True),
        # Wide pure ETF (adds HS300/ZZ500/CYB/KWEB/DIV_LV)
        ("M1_ETF_WIDE_T2_20D", pool_wide_etf, 20, 2, 20, False, False),
        ("M1_ETF_WIDE_T2_60D", pool_wide_etf, 60, 2, 20, False, False),
        ("M1_ETF_WIDE_T2_120D", pool_wide_etf, 120, 2, 20, False, False),
        ("M1_ETF_WIDE_T3_60D", pool_wide_etf, 60, 3, 20, False, False),
        ("M1_ETF_WIDE_T2_BLEND_ABSF", pool_wide_etf, "BLEND", 2, 20, True, False),
        # Core ETF + V8
        ("M1_ETFV8_T2_20D", pool_core_v8, 20, 2, 20, False, False),
        ("M1_ETFV8_T2_60D", pool_core_v8, 60, 2, 20, False, False),
        ("M1_ETFV8_T2_120D", pool_core_v8, 120, 2, 20, False, False),
        ("M1_ETFV8_T3_60D", pool_core_v8, 60, 3, 20, False, False),
        ("M1_ETFV8_T3_120D", pool_core_v8, 120, 3, 20, False, False),
        ("M1_ETFV8_T2_BLEND_ABSF", pool_core_v8, "BLEND", 2, 20, True, False),
    ]

    for nm, pool_c, lb, tk, rb, absf, ivw in m1_specs:
        ns, st = sim_etf_momentum(
            etf_open, etf_close, pool_c, lookback=lb, topk=tk, rebal_days=rb,
            cost_one_side=0.0010, exec_delay=1, abs_mom_filter=absf, inv_vol_weight=ivw,
        )
        cr = calc_corrs(ns, p0_nav, t13_nav)
        st.update(cr)
        st["family"] = "M1"
        all_results[nm] = st
        all_navs[nm] = ns
        m1_configs[nm] = (pool_c, lb, tk, rb, absf, ivw)
        log(f"  {nm:26s}: {st['mult_10y']:5.2f}x | CAGR={100*st['cagr']:5.2f}% MDD={100*st['mdd']:6.2f}% Sh={st['sharpe']:.3f} Cal={st['calmar']:.3f} | cP0={st['corr_p0']:.3f} cT13={st['corr_t13']:.3f} OOS={100*st['oos_25_26']:5.2f}%")

    # ------------------------------------------------------------------
    # M2 / M3 / M4: All-market Mid/Large-Cap (mcap >= 50亿 RMB) Alpha Legs
    # ------------------------------------------------------------------
    log("[M2-M4] Loading all-market PIT panels (start_date=2015-09-01 for full High250 warmup)...")
    D = tv6.load_rich_allmarket_panels(start_date="2015-09-01", end_date=END_DATE)
    cl, amt = D["adj_close"], D["amount"]
    mcap, raw_cl = D["mcap"], D["raw_close"]
    pb, pcf, roe, ocf, lev = D["pb"], D["pcf"], D["roe"], D["ocf"], D["lev"]
    prof_yoy, rev_yoy, div_y = D["prof_yoy"], D["rev_yoy"], D["div_yield"]

    amt20 = pd.DataFrame(amt).rolling(20, min_periods=10).mean().to_numpy(dtype=np.float32)
    amt_floor = np.nanpercentile(amt20[amt20 > 0], 15)

    base_valid = (
        (D["listed_days"] >= 180)
        & np.isfinite(mcap) & (mcap >= MCAP_50B)
        & np.isfinite(raw_cl) & (raw_cl >= 2.0)
        & np.isfinite(amt20) & (amt20 >= amt_floor)
        & np.isfinite(cl) & (cl > 0)
    )
    qual_50 = (
        base_valid
        & (np.isnan(roe) | (roe > -15.0))
        & (np.isnan(lev) | (lev < 85.0))
        & (np.isnan(pb) | (pb > 0.0))
    )
    qual_100 = qual_50 & (mcap >= MCAP_100B)

    cl_df = pd.DataFrame(cl)
    ret1 = cl_df.pct_change(fill_method=None).to_numpy(dtype=np.float32)
    ret20 = cl_df.pct_change(20, fill_method=None).to_numpy(dtype=np.float32)
    vol20 = pd.DataFrame(ret1).rolling(20, min_periods=10).std().to_numpy(dtype=np.float32)
    high250 = cl_df.rolling(250, min_periods=120).max().to_numpy(dtype=np.float32)
    ma60 = cl_df.rolling(60, min_periods=40).mean().to_numpy(dtype=np.float32)

    with np.errstate(divide="ignore", invalid="ignore"):
        gh52w = np.where((high250 > 0) & np.isfinite(high250), cl / high250, np.nan).astype(np.float32)
        bp = np.where((pb > 0.05) & np.isfinite(pb), 1.0 / pb, np.nan).astype(np.float32)
        cfp = np.where((pcf > 0.5) & np.isfinite(pcf), 1.0 / pcf, np.nan).astype(np.float32)

    # Cross-sectional ranks strictly inside mcap >= 50亿 qual_50 pool
    r_gh52w = tv6.cs_rank(gh52w, qual_50)
    r_bp = tv6.cs_rank(bp, qual_50)
    r_cfp = tv6.cs_rank(cfp, qual_50)
    r_div = tv6.cs_rank(div_y, qual_50)
    r_roe = tv6.cs_rank(roe, qual_50)
    r_prof = tv6.cs_rank(prof_yoy, qual_50)
    r_rev = tv6.cs_rank(rev_yoy, qual_50)
    r_neg_vol20 = tv6.cs_rank(-vol20, qual_50)
    r_neg_ret20 = tv6.cs_rank(-ret20, qual_50)

    def nm_avg(arrs):
        return np.nanmean(np.stack(arrs, axis=0), axis=0).astype(np.float32)

    pos_roe_50 = qual_50 & np.isfinite(roe) & (roe > 0.0)
    pos_roe_100 = qual_100 & np.isfinite(roe) & (roe > 0.0)
    trend_ma60_50 = qual_50 & np.isfinite(ma60) & (cl > ma60)
    trend_ma60_100 = qual_100 & np.isfinite(ma60) & (cl > ma60)
    trend_qual_50 = trend_ma60_50 & np.isfinite(roe) & (roe > 0.0) & np.isfinite(ocf) & (ocf > 0.0) & np.isfinite(prof_yoy) & (prof_yoy > 0.0)

    stock_specs = [
        # M2: 52-week High Momentum (George-Hwang)
        ("M2_GH52W_T10_15D", 0.50 * r_gh52w + 0.25 * r_roe + 0.25 * r_neg_vol20, pos_roe_50, 10, 15, 3, "M2"),
        ("M2_GH52W_T10_20D", 0.50 * r_gh52w + 0.25 * r_roe + 0.25 * r_neg_vol20, pos_roe_50, 10, 20, 3, "M2"),
        ("M2_GH52W_PURE_T10_20D", 0.65 * r_gh52w + 0.35 * r_neg_vol20, pos_roe_50, 10, 20, 3, "M2"),
        ("M2_GH52W_M100_T10_20D", 0.50 * r_gh52w + 0.25 * r_roe + 0.25 * r_neg_vol20, pos_roe_100, 10, 20, 3, "M2"),
        # M3: Mid/Large-Cap Deep Cash-Flow Value + Mild Reversal
        ("M3_DEEPVAL_REV_T10_20D", nm_avg([r_bp, r_cfp, r_div, r_roe, r_neg_vol20, r_neg_ret20]), qual_50, 10, 20, 3, "M3"),
        ("M3_DEEPVAL_REV_T10_15D", nm_avg([r_bp, r_cfp, r_div, r_roe, r_neg_vol20, r_neg_ret20]), qual_50, 10, 15, 3, "M3"),
        ("M3_DEEPVAL_CFDIV_T10_20D", 0.25 * r_cfp + 0.25 * r_div + 0.15 * r_bp + 0.15 * r_roe + 0.10 * r_neg_vol20 + 0.10 * r_neg_ret20, qual_50, 10, 20, 3, "M3"),
        ("M3_DEEPVAL_M100_T10_20D", nm_avg([r_bp, r_cfp, r_div, r_roe, r_neg_vol20, r_neg_ret20]), qual_100, 10, 20, 3, "M3"),
        # M4: High Earnings Growth + Trend Confirmation Momentum
        ("M4_GROWTH_TREND_T10_15D", nm_avg([r_prof, r_rev, r_neg_vol20]), trend_ma60_50, 10, 15, 3, "M4"),
        ("M4_GROWTH_TREND_T10_20D", nm_avg([r_prof, r_rev, r_neg_vol20]), trend_ma60_50, 10, 20, 3, "M4"),
        ("M4_GROWTH_QUAL_T10_15D", 0.35 * r_prof + 0.25 * r_rev + 0.20 * r_roe + 0.20 * r_neg_vol20, trend_qual_50, 10, 15, 3, "M4"),
        ("M4_GROWTH_M100_T10_15D", nm_avg([r_prof, r_rev, r_neg_vol20]), trend_ma60_100, 10, 15, 3, "M4"),
    ]

    stock_configs = {}
    log("[Running M2/M3/M4 Mid/Large-Cap Alpha Matrix]...")
    for nm, sc, mk, tk, rb, nd, fam in stock_specs:
        ns, st = tv6.sim_allmarket_flex(D, sc, mk, topk=tk, rebal_days=rb, n_drop=nd)
        cr = calc_corrs(ns, p0_nav, t13_nav)
        st.update(cr)
        st["family"] = fam
        all_results[nm] = st
        all_navs[nm] = ns
        stock_configs[nm] = (sc, mk, tk, rb, nd)
        log(f"  {nm:26s}: {st['mult_10y']:5.2f}x | CAGR={100*st['cagr']:5.2f}% MDD={100*st['mdd']:6.2f}% Sh={st['sharpe']:.3f} Cal={st['calmar']:.3f} | cP0={st['corr_p0']:.3f} cT13={st['corr_t13']:.3f} OOS={100*st['oos_25_26']:5.2f}%")

    # ------------------------------------------------------------------
    # Select Winners per Family & Orthogonal Champions (max_corr < 0.60)
    # ------------------------------------------------------------------
    winners = []
    # Best pure ETF M1 (ortho)
    m1_pure = [k for k in m1_configs if k.startswith("M1_ETF_") and all_results[k]["ortho_pass"]]
    if m1_pure:
        winners.append(max(m1_pure, key=lambda k: all_results[k]["sharpe"]))
        best_cagr_pure = max(m1_pure, key=lambda k: all_results[k]["cagr"])
        if best_cagr_pure not in winners:
            winners.append(best_cagr_pure)
    # Best ETF+V8 M1 (ortho)
    m1_v8 = [k for k in m1_configs if k.startswith("M1_ETFV8_") and all_results[k]["ortho_pass"]]
    if m1_v8:
        winners.append(max(m1_v8, key=lambda k: all_results[k]["sharpe"]))

    # Best from M2, M3, M4 (preferring ortho_pass, else best sharpe in family)
    for fam in ("M2", "M3", "M4"):
        fam_keys = [k for k, v in all_results.items() if v["family"] == fam]
        ortho_fam = [k for k in fam_keys if all_results[k]["ortho_pass"]]
        pick_pool = ortho_fam if ortho_fam else fam_keys
        best_k = max(pick_pool, key=lambda k: all_results[k]["sharpe"])
        if best_k not in winners:
            winners.append(best_k)

    # ------------------------------------------------------------------
    # Automatic Devil Stress (0.50% friction & T+2 delay) on Winners
    # ------------------------------------------------------------------
    log(f"[Devil Stress Audit: 0.50% Friction & T+2 Delay on {len(winners)} Winning Legs]...")
    devil_res = {}
    for nm in winners:
        if nm in m1_configs:
            pool_c, lb, tk, rb, absf, ivw = m1_configs[nm]
            _, st50 = sim_etf_momentum(
                etf_open, etf_close, pool_c, lookback=lb, topk=tk, rebal_days=rb,
                cost_one_side=0.0050, exec_delay=1, abs_mom_filter=absf, inv_vol_weight=ivw,
            )
            _, stt2 = sim_etf_momentum(
                etf_open, etf_close, pool_c, lookback=lb, topk=tk, rebal_days=rb,
                cost_one_side=0.0010, exec_delay=2, abs_mom_filter=absf, inv_vol_weight=ivw,
            )
        else:
            sc, mk, tk, rb, nd = stock_configs[nm]
            _, st50 = tv6.sim_allmarket_flex(D, sc, mk, topk=tk, rebal_days=rb, n_drop=nd, buy_cost=0.0050, sell_cost=0.0060, exec_delay=1)
            _, stt2 = tv6.sim_allmarket_flex(D, sc, mk, topk=tk, rebal_days=rb, n_drop=nd, buy_cost=0.0013, sell_cost=0.0018, exec_delay=2)
        devil_res[nm] = {"fric_50bp": st50, "delay_t2": stt2}
        log(f"  [DEVIL] {nm:26s} | Base={100*all_results[nm]['cagr']:5.2f}% (Sh {all_results[nm]['sharpe']:.3f}) | 50bp={100*st50['cagr']:5.2f}% (Sh {st50['sharpe']:.3f}) | T+2={100*stt2['cagr']:5.2f}% (Sh {stt2['sharpe']:.3f})")

    # ------------------------------------------------------------------
    # 3-Leg Portfolio Fusion (1.0x Spot): PLEDGE_SUB10 + T13 + Winning Leg
    # ------------------------------------------------------------------
    log("[3-Leg 1.0x Spot Fusion Benchmark vs PLEDGE_SUB10 + T13]...")
    pool_navs = {"P0": p0_nav, "T13": t13_nav}
    for nm in winners:
        pool_navs[nm] = all_navs[nm]
    t0s = {k: pd.Series(0.0, index=v.index) for k, v in pool_navs.items()}

    fusion_res = {}
    # 2-leg baselines
    for bnm, fw in [
        ("BASE_2LEG_60P0_40T13", {"P0": 0.60, "T13": 0.40}),
        ("BASE_2LEG_50P0_50T13", {"P0": 0.50, "T13": 0.50}),
        ("BASE_2LEG_DYNSHARPE", None),
    ]:
        meth = "fixed" if fw is not None else "dyn_sharpe"
        fns, _, aw = s3r2.portfolio_construct_multi_sleeve(pool_navs, t0s, ["P0", "T13"], method=meth, fixed_weights=fw, rebal_freq=20, cost_one_side=0.002)
        fst = tv5.summarize_nav(fns)
        fst["avg_weights"] = aw
        fusion_res[bnm] = fst
        log(f"  [BASE] {bnm:28s}: {fst['mult_10y']:5.2f}x | CAGR={100*fst['cagr']:5.2f}% MDD={100*fst['mdd']:6.2f}% Sh={fst['sharpe']:.3f} Cal={fst['calmar']:.3f} | 22={100*fst['y2022']:+5.1f}% 24Q={100*fst['q2024_quake']:+5.1f}% OOS={100*fst['oos_25_26']:5.2f}%")

    # 3-leg tests for each winner
    for nm in winners:
        for tag, meth, fw in [
            (f"F3_{nm}_45P0_35T13_20W", "fixed", {"P0": 0.45, "T13": 0.35, nm: 0.20}),
            (f"F3_{nm}_40P0_30T13_30W", "fixed", {"P0": 0.40, "T13": 0.30, nm: 0.30}),
            (f"F3_{nm}_35P0_45T13_20W", "fixed", {"P0": 0.35, "T13": 0.45, nm: 0.20}),
            (f"F3_{nm}_DYNSHARPE", "dyn_sharpe", None),
        ]:
            fns, _, aw = s3r2.portfolio_construct_multi_sleeve(pool_navs, t0s, ["P0", "T13", nm], method=meth, fixed_weights=fw, rebal_freq=20, cost_one_side=0.002)
            fst = tv5.summarize_nav(fns)
            fst["avg_weights"] = aw
            fst["leg_added"] = nm
            fusion_res[tag] = fst
            log(f"  [3LEG] {tag:44s}: {fst['mult_10y']:5.2f}x | CAGR={100*fst['cagr']:5.2f}% MDD={100*fst['mdd']:6.2f}% Sh={fst['sharpe']:.3f} Cal={fst['calmar']:.3f} | 22={100*fst['y2022']:+5.1f}% 24Q={100*fst['q2024_quake']:+5.1f}% OOS={100*fst['oos_25_26']:5.2f}%")

    # Best 3-leg by Sharpe and by Calmar
    f3_keys = [k for k in fusion_res if k.startswith("F3_")]
    best_f3_sh = max(f3_keys, key=lambda k: fusion_res[k]["sharpe"])
    best_f3_cal = max(f3_keys, key=lambda k: fusion_res[k]["calmar"])
    best_f3_mult = max(f3_keys, key=lambda k: fusion_res[k]["mult_10y"])

    payload = {
        "meta": {
            "script": "alpha_turbo/run_turbo_v8_w2_sector_rotation_alpha.py",
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "runtime_seconds": round(time.time() - t0, 2),
            "date_range": f"{START_DATE}..{END_DATE}",
            "winners": winners,
            "best_3leg_sharpe": best_f3_sh,
            "best_3leg_calmar": best_f3_cal,
            "best_3leg_mult10y": best_f3_mult,
        },
        "benchmarks": {
            "PLEDGE_SUB10_LAG0": p0_st,
            "T13_TOTCAP_NOOH_T8_10D": t13_st,
            "corr_p0_t13": num(p0_t13_corr, 4),
        },
        "candidates": all_results,
        "devil_stress": devil_res,
        "fusion_3leg_spot": fusion_res,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    log(f"=== ALPHA TURBO V8-W2 DONE in {time.time() - t0:.1f}s -> {OUT_JSON} ===")


if __name__ == "__main__":
    main()

"""ALPHA TURBO V5 — 50万超小资金实盘审计：纯现货(100股整手) + 牛市起步动态两融(仅融资可融大盘/ETF腿).

Strictly zero-lookahead:
- All signals & bull-market triggers computed at t-1, executed at T+1 open.
- Real 500k CNY 100-share integer-lot simulation on M2 micro-cap (min 5 CNY comm, 0.03% buy, 0.13% sell, 0.15% one-side slippage).
- Real A-share margin constraint: borrowed cash ONLY buys marginable collateral legs (PLEDGE_SUB10 / V13.1), NEVER non-marginable micro-cap M2.
- 5.0% annual margin interest charged ONLY on days with active debt; 0.20% one-side switching cost on margin on/off transitions.
- Real maintenance margin ratio (MR = Assets / Debt) monitored daily (forced liq at MR < 1.30).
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
OUT_JSON = os.path.join(HERE, "turbo_v5_50w_spot_bullmargin.json")

sys.path.insert(0, FM_SCRIPTS)
sys.path.insert(0, ROOT)

import run_s1_r1_discovery as r1
import run_s3_r2_cuhk_multi_alpha as s3r2
import run_turbo_v2_allmarket as tv2
import run_r4_stress_and_practical as r4
import run_s2_r4b_v13_macro as r4b
import v13_core as vc

log, num = r1.log, r1.num
QLIB_DIR = r1.QLIB
WINDOWS = tv2.WINDOWS


def load_qlib_index_close(inst: str, dates: list[str]) -> pd.Series:
    cal_path = os.path.join(QLIB_DIR, "calendars", "day.txt")
    with open(cal_path, "r", encoding="utf-8") as fh:
        all_cal = [line.strip() for line in fh if line.strip()]
    date_to_pos = {d: i for i, d in enumerate(all_cal)}
    fpath = os.path.join(QLIB_DIR, "features", inst, "close.day.bin")
    arr = np.fromfile(fpath, dtype="<f4")
    s0 = int(arr[0])
    vals = arr[1:]
    out = []
    for d in dates:
        p = date_to_pos.get(d, -1)
        rel = p - s0
        if 0 <= rel < vals.size:
            out.append(float(vals[rel]))
        else:
            out.append(np.nan)
    return pd.Series(out, index=pd.to_datetime(dates), dtype=float).ffill()


def sim_m2_integer_lot(
    D: dict,
    qual_valid: np.ndarray,
    capital: float = 500000.0,
    topk: int = 10,
    rebal_days: int = 10,
    n_drop: int = 3,
    buy_rate: float = 0.0003,
    sell_rate: float = 0.0013,
    slippage: float = 0.0015,
    min_comm: float = 5.0,
):
    """Exact 100-share integer-lot simulator for M2_PURE_MICRO on real unadjusted open prices."""
    dates = D["dates"]
    T, N = D["T"], D["N"]
    adj_open = D["adj_open"].astype(np.float64)
    adj_close = D["adj_close"].astype(np.float64)
    raw_close = D["raw_close"].astype(np.float64)
    amount = D["amount"].astype(np.float64)
    mcap = D["mcap"].astype(np.float64)
    insts = D["insts"]

    # Estimate unadjusted open cleanly from raw_close * (adj_open / adj_close)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio_oc = np.where((adj_close > 1e-6) & np.isfinite(adj_close), adj_open / adj_close, 1.0)
        raw_open = raw_close * ratio_oc
    raw_open = np.where(np.isfinite(raw_open) & (raw_open > 0), raw_open, raw_close)

    is_chinext = np.array([s.startswith("sz30") for s in insts], dtype=bool)
    d_arr = np.array(dates)
    start_idx = int(np.searchsorted(d_arr, "2017-01-03"))

    prev_close = np.vstack([np.full((1, N), np.nan), adj_close[:-1]])
    with np.errstate(divide="ignore", invalid="ignore"):
        open_ret = adj_open / np.where(prev_close > 1e-6, prev_close, np.nan) - 1.0

    cash = float(capital)
    holdings = {}  # j -> adj_units
    nav_vals = []
    nav_dates = []
    turn_vals = []
    cash_ratios = []
    unfilled_buys = 0
    total_buy_attempts = 0
    total_comm = 0.0

    for t in range(start_idx, T):
        sig_t = t - 1
        d_str = dates[t]
        lim = np.where(is_chinext & (d_str >= "2020-08-24"), 0.195, 0.095)
        day_traded = 0.0

        def can_buy(j):
            op = adj_open[t, j]
            r = open_ret[t, j]
            am = amount[t, j]
            return np.isfinite(op) and op > 0 and np.isfinite(am) and am > 0 and np.isfinite(r) and (r < lim[j])

        def can_sell(j):
            op = adj_open[t, j]
            r = open_ret[t, j]
            am = amount[t, j]
            return np.isfinite(op) and op > 0 and np.isfinite(am) and am > 0 and np.isfinite(r) and (r > -lim[j])

        if (t - start_idx) % rebal_days == 0:
            valid = qual_valid[sig_t] & np.isfinite(mcap[sig_t]) & (mcap[sig_t] > 0)
            cand = np.where(valid)[0]
            ranked = cand[np.argsort(mcap[sig_t, cand], kind="mergesort")]
            rank_pos = {int(j): i for i, j in enumerate(ranked)}

            keep = []
            for j in sorted(holdings.keys(), key=lambda x: rank_pos.get(x, 10**9)):
                if j in rank_pos and rank_pos[j] < (topk + n_drop):
                    keep.append(j)
                    if len(keep) >= topk:
                        break
            for j in ranked:
                ji = int(j)
                if len(keep) >= topk:
                    break
                if ji not in keep:
                    keep.append(ji)
            target_set = set(keep)

            # Sell positions leaving target_set
            for j in list(holdings.keys()):
                if j not in target_set and can_sell(j):
                    adj_op = float(adj_open[t, j])
                    units = holdings.pop(j)
                    gross = units * adj_op * (1.0 - slippage)
                    comm = max(min_comm, gross * sell_rate)
                    cash += max(0.0, gross - comm)
                    day_traded += gross
                    total_comm += comm

            # Also trim overweight positions (> 1.5x equal weight) to keep balanced
            eq_open = cash + sum(u * float(adj_open[t, j]) for j, u in holdings.items() if np.isfinite(adj_open[t, j]) and adj_open[t, j] > 0)
            target_val = eq_open / max(1, len(keep))
            for j in list(holdings.keys()):
                if j in target_set and can_sell(j):
                    adj_op = float(adj_open[t, j])
                    cur_v = holdings[j] * adj_op
                    if cur_v > target_val * 1.45:
                        trim_v = cur_v - target_val
                        px_raw = float(raw_open[t, j])
                        if np.isfinite(px_raw) and px_raw > 0:
                            trim_lots = int(np.floor(trim_v / (px_raw * 100.0)))
                            if trim_lots > 0:
                                trim_sh = trim_lots * 100
                                trim_units = min(holdings[j], (trim_sh * px_raw) / adj_op)
                                holdings[j] -= trim_units
                                gross = trim_units * adj_op * (1.0 - slippage)
                                comm = max(min_comm, gross * sell_rate)
                                cash += max(0.0, gross - comm)
                                day_traded += gross
                                total_comm += comm

            # Buy missing slots strictly in 100-share integer lots
            to_buy = [j for j in keep if j not in holdings]
            if to_buy and cash > 500.0:
                per_slot = cash / len(to_buy)
                for j in to_buy:
                    total_buy_attempts += 1
                    if not can_buy(j):
                        unfilled_buys += 1
                        continue
                    px_raw = float(raw_open[t, j])
                    adj_op = float(adj_open[t, j])
                    if not (np.isfinite(px_raw) and px_raw > 0 and np.isfinite(adj_op) and adj_op > 0):
                        unfilled_buys += 1
                        continue
                    eff_raw = px_raw * (1.0 + slippage)
                    lots = int(np.floor((per_slot - min_comm) / (eff_raw * 100.0 * (1.0 + buy_rate))))
                    if lots <= 0:
                        unfilled_buys += 1
                        continue
                    sh = lots * 100
                    gross = sh * eff_raw
                    comm = max(min_comm, gross * buy_rate)
                    cost = gross + comm
                    if cost <= cash:
                        cash -= cost
                        units = (sh * px_raw) / adj_op
                        holdings[j] = holdings.get(j, 0.0) + units
                        day_traded += gross
                        total_comm += comm
                    else:
                        unfilled_buys += 1

        eq = cash
        for j, units in holdings.items():
            px = float(adj_close[t, j])
            if not (np.isfinite(px) and px > 0):
                px = float(prev_close[t, j]) if np.isfinite(prev_close[t, j]) else 0.0
            eq += units * px
        nav_vals.append(eq / capital)
        nav_dates.append(d_str)
        turn_vals.append(day_traded / max(eq, 1.0))
        cash_ratios.append(cash / max(eq, 1.0))

    nav_s = pd.Series(nav_vals, index=pd.to_datetime(nav_dates))
    turn_s = pd.Series(turn_vals, index=pd.to_datetime(nav_dates))
    return nav_s, turn_s, {
        "unfilled_buy_rate": num(unfilled_buys / max(1, total_buy_attempts), 4),
        "avg_cash_drag": num(float(np.mean(cash_ratios)), 4),
        "total_comm_pct_init": num(total_comm / capital, 4),
    }


def sim_regime_margin_account(
    spot_nav: pd.Series,
    marginable_nav: pd.Series,
    bull_signal: pd.Series,
    bull_lev: float = 1.5,
    borrow_rate: float = 0.05,
    switch_cost: float = 0.0020,
    liq_mr: float = 1.30,
    shield_mr: float = 1.50,
):
    """Strictly causal spot-normally + bull-start margin simulator.

    Real A-share constraint:
    - Equity (1.0x) stays invested in `spot_nav`.
    - Borrowed funds ((bull_lev - 1.0) * equity) ONLY invest in `marginable_nav` (PLEDGE_SUB10 or V13.1),
      NEVER in non-marginable micro-cap M2!
    - Signal bull_signal[t-1] determines whether day t carries margin debt.
    """
    idx = spot_nav.index.intersection(marginable_nav.index).intersection(bull_signal.index)
    r_spot = spot_nav.reindex(idx).pct_change(fill_method=None).fillna(0.0).to_numpy(dtype=float)
    r_marg = marginable_nav.reindex(idx).pct_change(fill_method=None).fillna(0.0).to_numpy(dtype=float)
    sig = bull_signal.reindex(idx).fillna(False).to_numpy(dtype=bool)

    n = len(idx)
    eq = 1.0
    spot_asset = 1.0
    marg_asset = 0.0
    debt = 0.0
    nav = np.ones(n, dtype=float)
    min_mr = 999.0
    liq_cnt = 0
    shield_cnt = 0
    margin_days = 0
    total_interest = 0.0
    switches = 0
    daily_rate = borrow_rate / 252.0

    for t in range(1, n):
        spot_asset *= (1.0 + r_spot[t])
        marg_asset *= (1.0 + r_marg[t])
        if debt > 0.0:
            interest = debt * daily_rate
            debt += interest
            total_interest += interest
            margin_days += 1

        total_assets = spot_asset + marg_asset
        eq = total_assets - debt

        if debt > 1e-9:
            mr = total_assets / debt
            if mr < min_mr:
                min_mr = mr
            if mr < liq_mr or eq <= 0.0:
                liq_cnt += 1
                eq = max(eq, 1e-6)
                cost = debt * switch_cost
                eq = max(eq - cost, 1e-6)
                spot_asset, marg_asset, debt = eq, 0.0, 0.0
            elif mr < shield_mr:
                shield_cnt += 1
                repay = min(debt, marg_asset * 0.5)
                cost = repay * switch_cost
                marg_asset -= repay
                debt -= repay
                eq = max(spot_asset + marg_asset - debt - cost, 1e-6)
                spot_asset = max(spot_asset - cost, 0.0)

        # Causal end-of-day regime switch based on sig[t] (effective for day t+1)
        want_margin = bool(sig[t]) and (bull_lev > 1.0)
        has_margin = debt > 1e-9

        if want_margin and not has_margin:
            target_debt = (bull_lev - 1.0) * eq
            cost = target_debt * switch_cost
            eq = max(eq - cost, 1e-6)
            spot_asset = eq
            marg_asset = target_debt
            debt = target_debt
            switches += 1
        elif (not want_margin) and has_margin:
            cost = marg_asset * switch_cost
            eq = max(spot_asset + marg_asset - debt - cost, 1e-6)
            spot_asset = eq
            marg_asset = 0.0
            debt = 0.0
            switches += 1
        elif want_margin and has_margin and (t % 20 == 0):
            target_debt = (bull_lev - 1.0) * eq
            delta = target_debt - debt
            cost = abs(delta) * switch_cost
            eq = max(eq - cost, 1e-6)
            spot_asset = eq
            marg_asset = target_debt
            debt = target_debt

        nav[t] = eq

    nav_s = pd.Series(nav, index=idx)
    turn_s = pd.Series(0.0, index=idx)
    ms = {w: r1.metrics(nav_s, turn_s, *rng) for w, rng in WINDOWS.items()}
    y22 = nav_s[nav_s.index.year == 2022]
    r22 = float(y22.iloc[-1] / y22.iloc[0] - 1.0) if len(y22) >= 2 else np.nan
    q24 = nav_s.loc["2024-01-02":"2024-02-29"]
    r24q = float(q24.iloc[-1] / q24.iloc[0] - 1.0) if len(q24) >= 2 else np.nan
    return nav_s, {
        "mult_10y": num(float(nav_s.iloc[-1] / nav_s.iloc[0]), 2),
        "cagr": num(ms["full_17_26"]["cagr"], 4),
        "mdd": num(ms["full_17_26"]["max_drawdown"], 4),
        "sharpe": num(ms["full_17_26"]["sharpe"], 3),
        "calmar": num(ms["full_17_26"]["calmar"], 3),
        "y2022": num(r22, 4),
        "q2024_quake": num(r24q, 4),
        "oos_25_26": num(ms["oos_25_26"]["cagr"], 4),
        "min_mr": num(min_mr if min_mr < 900 else 99.0, 2),
        "liq_cnt": liq_cnt,
        "shield_cnt": shield_cnt,
        "margin_on_pct": num(margin_days / max(1, n - 1), 3),
        "switches": switches,
        "total_interest_mult": num(total_interest, 3),
    }


def build_bull_triggers(dates: list[str]) -> dict[str, pd.Series]:
    hs300 = load_qlib_index_close("sh000300", dates)
    zz500 = load_qlib_index_close("sh000905", dates)

    # Trigger A: HS300 Right-Side Bull Trend with 3% hysteresis (Close > MA60 & MA20 > MA60)
    ma20_300 = hs300.rolling(20, min_periods=20).mean()
    ma60_300 = hs300.rolling(60, min_periods=60).mean()
    trig_a = np.zeros(len(hs300), dtype=bool)
    on = False
    for i in range(60, len(hs300)):
        c, m20, m60 = hs300.iloc[i], ma20_300.iloc[i], ma60_300.iloc[i]
        if not on:
            if c > m60 and m20 > m60:
                on = True
        else:
            if c < m60 * 0.97 or m20 < m60 * 0.98:
                on = False
        trig_a[i] = on

    # Trigger B: Bull-Start Low-Vol Momentum (HS300 > MA60 & Mom20 > 0 & AnnVol20 < 30%)
    mom20 = hs300.pct_change(20, fill_method=None)
    vol20 = hs300.pct_change(fill_method=None).rolling(20).std() * np.sqrt(252.0)
    trig_b = (hs300 > ma60_300) & (mom20 > 0.0) & (vol20 < 0.30)

    # Trigger C: Dual-Index Resonance (HS300 or ZZ500 in MA20 > MA60 & Close > MA60 bull trend)
    ma20_500 = zz500.rolling(20, min_periods=20).mean()
    ma60_500 = zz500.rolling(60, min_periods=60).mean()
    trig_c = np.zeros(len(hs300), dtype=bool)
    on = False
    for i in range(60, len(hs300)):
        b300 = (hs300.iloc[i] > ma60_300.iloc[i]) and (ma20_300.iloc[i] > ma60_300.iloc[i])
        b500 = (zz500.iloc[i] > ma60_500.iloc[i]) and (ma20_500.iloc[i] > ma60_500.iloc[i])
        off300 = (hs300.iloc[i] < ma60_300.iloc[i] * 0.97)
        off500 = (zz500.iloc[i] < ma60_500.iloc[i] * 0.97)
        if not on:
            if b300 or b500:
                on = True
        else:
            if off300 and off500:
                on = False
        trig_c[i] = on

    return {
        "TRIG_A_HS300_TREND": pd.Series(trig_a, index=hs300.index),
        "TRIG_B_BULL_LOWVOL": trig_b.fillna(False),
        "TRIG_C_300_OR_500": pd.Series(trig_c, index=hs300.index),
    }


def summarize_nav(nav_s: pd.Series) -> dict:
    turn_s = pd.Series(0.0, index=nav_s.index)
    ms = {w: r1.metrics(nav_s, turn_s, *rng) for w, rng in WINDOWS.items()}
    y22 = nav_s[nav_s.index.year == 2022]
    r22 = float(y22.iloc[-1] / y22.iloc[0] - 1.0) if len(y22) >= 2 else np.nan
    q24 = nav_s.loc["2024-01-02":"2024-02-29"]
    r24q = float(q24.iloc[-1] / q24.iloc[0] - 1.0) if len(q24) >= 2 else np.nan
    return {
        "mult_10y": num(float(nav_s.iloc[-1] / nav_s.iloc[0]), 2),
        "cagr": num(ms["full_17_26"]["cagr"], 4),
        "mdd": num(ms["full_17_26"]["max_drawdown"], 4),
        "sharpe": num(ms["full_17_26"]["sharpe"], 3),
        "calmar": num(ms["full_17_26"]["calmar"], 3),
        "y2022": num(r22, 4),
        "q2024_quake": num(r24q, 4),
        "oos_25_26": num(ms["oos_25_26"]["cagr"], 4),
    }


def run_v13_wrap(stock_nav: pd.Series, sb_base: dict) -> pd.Series:
    idx = sb_base["ret"].index
    r_stk = stock_nav.reindex(idx).ffill().pct_change(fill_method=None).fillna(0.0)
    ret_new = sb_base["ret"].copy()
    ret_new["V8"] = r_stk
    _, port_rets = r4b.eval_variant("WRAP", sb_base["target"], ret_new, sb_base["rebal"], sb_base["deadband"], sb_base["code"])
    nav = pd.Series((1.0 + port_rets).cumprod(), index=idx)
    nav = nav.loc["2017-01-03":]
    return nav / nav.iloc[0]


def main():
    t0 = time.time()
    log("=== ALPHA TURBO V5: 50万超小资金 (纯现货100股整手 + 牛市起步动态两融) ===")

    # 1. Load full A-share panel & exact tv2 qual_valid mask
    D = tv2.load_all_a_panels()
    cl, amt = D["adj_close"], D["amount"]
    mcap, raw_cl = D["mcap"], D["raw_close"]
    roe, lev, pb = D["roe"], D["lev"], D["pb_mrq"]

    amt20 = pd.DataFrame(amt).rolling(20, min_periods=10).mean().to_numpy(dtype=np.float32)
    amt_floor = np.nanpercentile(amt20[amt20 > 0], 15)
    base_valid = (
        (D["listed_days"] >= 180)
        & np.isfinite(mcap) & (mcap > 0)
        & np.isfinite(raw_cl) & (raw_cl >= 2.0)
        & np.isfinite(amt20) & (amt20 >= amt_floor)
        & np.isfinite(cl) & (cl > 0)
    )
    qual_valid = base_valid & (np.isnan(roe) | (roe > -15.0)) & (np.isnan(lev) | (lev < 85.0)) & (np.isnan(pb) | (pb > 0.0))

    log("[Part 1] Running exact 100-share integer-lot M2 simulations (real unadjusted open, min 5 CNY comm, 0.15% slip)...")
    m2_lot_res = {}
    m2_lot_navs = {}
    for label, cap, tk in [
        ("M2_50W_T10", 500000.0, 10),
        ("M2_50W_T8", 500000.0, 8),
        ("M2_25W_T8", 250000.0, 8),
        ("M2_15W_T6", 150000.0, 6),
    ]:
        ns, ts, diag = sim_m2_integer_lot(D, qual_valid, capital=cap, topk=tk, rebal_days=10, n_drop=3)
        m2_lot_navs[label] = ns
        st = summarize_nav(ns)
        st.update(diag)
        m2_lot_res[label] = st
        log(f"  {label:14s}: {st['mult_10y']:5.2f}x | CAGR={100*st['cagr']:5.2f}% MDD={100*st['mdd']:6.2f}% Sh={st['sharpe']:.3f} | Unfill={100*diag['unfilled_buy_rate']:.1f}% CashDrag={100*diag['avg_cash_drag']:.1f}% OOS={100*st['oos_25_26']:.2f}%")

    dates_all = D["dates"]
    del D, amt20, base_valid, qual_valid
    gc.collect()

    # 2. Load S3R1 exact NAVs + V13_Bal_Hyst framework
    s3 = pd.read_csv(os.path.join(ROOT, "factor_mining", "checkpoints", "s3_r1_navs.csv"), index_col=0, parse_dates=True)
    s3.index = pd.to_datetime([str(x)[:10] for x in s3.index])
    p0_nav = s3["PLEDGE_SUB10_LAG0"].astype(float)
    sb_nav = s3["SLEEVE_B_P0VETO_D4"].astype(float)
    v8_nav = s3["V8_S5_Combo"].astype(float)

    u_v13 = vc.load_universe()
    sb_base = r4.build_strategies(u_v13)[0]["V13_Bal_Hyst"]
    v13_1_nav = run_v13_wrap(p0_nav, sb_base)

    # 3. Build 50万 Spot-Only (1.0x) Portfolios using REAL integer-lot M2 NAVs
    log("[Part 2] Building 50万 Spot-Only (1.0x) Portfolios...")
    nav_pool = {
        "P0": p0_nav,
        "SB": sb_nav,
        "V8": v8_nav,
        "M2_25W_T8": m2_lot_navs["M2_25W_T8"],
        "M2_15W_T6": m2_lot_navs["M2_15W_T6"],
    }
    turns_0 = {k: pd.Series(0.0, index=v.index) for k, v in nav_pool.items()}

    spot_navs = {"V13.1_SPOT": v13_1_nav, "M2_50W_T10_SPOT": m2_lot_navs["M2_50W_T10"]}
    spot_specs = [
        ("DUAL_50V8_50M2_50W", ["V8", "M2_25W_T8"], "fixed", {"V8": 0.50, "M2_25W_T8": 0.50}),
        ("DUAL_60P0_40M2_50W", ["P0", "M2_25W_T8"], "fixed", {"P0": 0.60, "M2_25W_T8": 0.40}),
        ("DUAL_50P0_50M2_50W", ["P0", "M2_25W_T8"], "fixed", {"P0": 0.50, "M2_25W_T8": 0.50}),
        ("H5_CLEAN_50W_SPOT", ["P0", "SB", "M2_15W_T6"], "dyn_sharpe", None),
    ]
    for nm, sl, meth, fw in spot_specs:
        ns, _, _ = s3r2.portfolio_construct_multi_sleeve(nav_pool, turns_0, sl, method=meth, fixed_weights=fw, rebal_freq=20, cost_one_side=0.002)
        spot_navs[nm] = ns

    spot_navs["V13_H5CLEAN_50W_SPOT"] = run_v13_wrap(spot_navs["H5_CLEAN_50W_SPOT"], sb_base)
    spot_navs["V13_DUAL6040_50W_SPOT"] = run_v13_wrap(spot_navs["DUAL_60P0_40M2_50W"], sb_base)

    spot_res = {}
    for nm, ns in spot_navs.items():
        st = summarize_nav(ns)
        spot_res[nm] = st
        log(f"  [SPOT 1.0x] {nm:24s}: {st['mult_10y']:5.2f}x | CAGR={100*st['cagr']:5.2f}% MDD={100*st['mdd']:6.2f}% Sh={st['sharpe']:.3f} Cal={st['calmar']:.3f} | 2022={100*st['y2022']:+5.1f}% 24Q={100*st['q2024_quake']:+5.1f}% OOS={100*st['oos_25_26']:5.2f}%")

    # 4. Bull-Start Dynamic Margin (Spot normally, margin ONLY on marginable leg when bull trigger fires)
    log("[Part 3] Running Bull-Start Dynamic Margin (5.0% annual interest ONLY when active, borrowed cash ONLY in marginable leg)...")
    triggers = build_bull_triggers(dates_all)
    margin_res = {}

    margin_configs = [
        ("V13.1", spot_navs["V13.1_SPOT"], v13_1_nav),
        ("V13_H5CLEAN_50W", spot_navs["V13_H5CLEAN_50W_SPOT"], v13_1_nav),
        ("DUAL_60P0_40M2_50W", spot_navs["DUAL_60P0_40M2_50W"], p0_nav),
        ("H5_CLEAN_50W", spot_navs["H5_CLEAN_50W_SPOT"], p0_nav),
    ]

    for bname, base_ns, marg_ns in margin_configs:
        for tname, tsig in triggers.items():
            for lv in (1.5, 2.0):
                key = f"{bname}__{tname}__{lv:.1f}x"
                _, st = sim_regime_margin_account(base_ns, marg_ns, tsig, bull_lev=lv, borrow_rate=0.05)
                margin_res[key] = st
                if tname in ("TRIG_A_HS300_TREND", "TRIG_C_300_OR_500"):
                    log(f"  [BULL {lv:.1f}x] {bname:18s} + {tname:18s}: {st['mult_10y']:5.2f}x | CAGR={100*st['cagr']:5.2f}% MDD={100*st['mdd']:6.2f}% Sh={st['sharpe']:.3f} | On={100*st['margin_on_pct']:4.1f}% Sw={st['switches']:2d} MinMR={st['min_mr']:.2f} Liq={st['liq_cnt']} OOS={100*st['oos_25_26']:5.2f}%")

    payload = {
        "meta": {
            "script": "alpha_turbo/run_turbo_v5_50w_spot_bullmargin.py",
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "runtime_seconds": round(time.time() - t0, 2),
        },
        "m2_integer_lot_50w": m2_lot_res,
        "spot_50w_1x": spot_res,
        "bull_start_margin": margin_res,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    log(f"=== ALPHA TURBO V5 DONE in {time.time() - t0:.1f}s -> {OUT_JSON} ===")


if __name__ == "__main__":
    main()

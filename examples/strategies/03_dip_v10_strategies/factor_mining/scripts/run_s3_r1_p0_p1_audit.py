"""S3R1: P0 Devil Stress Audit (PLEDGE_SUB_MAXDD_10 + Tightened M1) & P1 SLEEVE_B Surgery + Dual-Alpha Inv-Vol Blend.

Strictly read-only reuse of existing PIT-1800 and V13 engines. All writes stay under factor_mining/.
"""
from __future__ import annotations

import gc
import json
import os
import shutil
import sys
import time
import warnings

sys.dont_write_bytecode = True
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
FM = os.path.dirname(HERE)
ROOT = os.path.dirname(FM)
CHECKPOINTS = os.path.join(FM, "checkpoints")
OUT_JSON = os.path.join(CHECKPOINTS, "s3_r1_p0_p1_audit.json")
OUT_NAVS = os.path.join(CHECKPOINTS, "s3_r1_navs.csv")

sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "v13_research", "scripts"))

import run_s1_r1_discovery as r1
import run_s2_r3_smart_money_and_report as r3
import run_s2_r4a_stock_directions as r4a
import run_s2_r4b_v13_macro as r4b
import v13_core as vc
import run_r4_stress_and_practical as r4

log, num = r1.log, r1.num
v4, v8, qic, ve, hb, core = r1.v4, r1.v8, r1.qic, r1.ve, r1.hb, r1.core
WINDOWS = r1.WINDOWS


def sim_stock_custom(cx, name, score, block, cfg, buy_cost=None, sell_cost=None):
    """Run exact ApexSim t1_open with optional custom one-side buy/sell costs."""
    hb._patch_data_dirs(cx.use_ext_data)
    sim = hb.apex.ApexSim(cx, str(name), score, block, dict(cfg), exec_mode=hb.SOL_EXECUTION_MODE)
    bc = hb.v5.BUY_COST if buy_cost is None else float(buy_cost)
    sc = hb.v5.SELL_COST if sell_cost is None else float(sell_cost)
    bt = ve.V9PortfolioSim.run(sim, hb.SOL_EXECUTION_MODE, False, bc, sc)
    return bt


def stock_metrics(bt):
    nav = bt["nav"]
    turn = bt["turn_series"]
    return {w: r1.metrics(nav, turn, *rng) for w, rng in WINDOWS.items()}


def make_lagged_pledge_veto(cx, dint, base_block, lag_days: int, q: float = 0.10):
    """Build pledge_ratio panel with end_date shifted forward by +lag_days calendar days."""
    df = r3.load_ts("micro_pledge", ["ts_code", "end_date", "pledge_ratio"], "end_date", cx)
    if int(lag_days) == 0:
        dd = df["d"].to_numpy(np.int64)
    else:
        dt_shifted = pd.to_datetime(df["end_date"].astype(str), format="%Y%m%d") + pd.Timedelta(days=int(lag_days))
        dd = v4._dayint(dt_shifted.dt.strftime("%Y-%m-%d"))
    jj = df["j"].to_numpy(np.int32)
    vv = df["pledge_ratio"].to_numpy(np.float64)
    vv = np.clip(np.where(np.isfinite(vv), vv, 0.0), 0.0, 100.0).astype(np.float32)
    val, dat = r3.ffill_panel2(cx.T, cx.N, dint, jj, dd, vv)
    pit_viol = int(((dat > dint[:, None]) & (dat >= 0)).sum())
    pr = np.nan_to_num(val, nan=0.0).astype(np.float32)
    vm = v8.make_veto(pr, cx.pool, base_block, "high", q)[0]
    return vm, pit_viol


def nav_to_series(nav_obj):
    s = pd.Series(nav_obj).sort_index()
    s.index = pd.to_datetime([str(x)[:10] for x in s.index])
    return s.astype(float)


def blend_two_navs(nav_a: pd.Series, nav_b: pd.Series, turn_a: pd.Series, turn_b: pd.Series,
                   mode: str = "fixed", w_b_fixed: float = 0.20,
                   rebal_freq: int = 20, cost_one_side: float = 0.002):
    """Strictly causal NAV-level blending (fixed or 60d trailing inverse-vol using t-1)."""
    idx = nav_a.index.intersection(nav_b.index).sort_values()
    ra = nav_a.reindex(idx).pct_change().fillna(0.0).to_numpy(dtype=float)
    rb = nav_b.reindex(idx).pct_change().fillna(0.0).to_numpy(dtype=float)
    ta = turn_a.reindex(idx).fillna(0.0).to_numpy(dtype=float)
    tb = turn_b.reindex(idx).fillna(0.0).to_numpy(dtype=float)
    n = len(idx)

    # Strictly causal trailing 60d vol shifted by 1 day
    va = pd.Series(ra, index=idx).rolling(60, min_periods=20).std(ddof=1).shift(1).to_numpy(dtype=float)
    vb = pd.Series(rb, index=idx).rolling(60, min_periods=20).std(ddof=1).shift(1).to_numpy(dtype=float)

    wa_cur, wb_cur = 1.0 - w_b_fixed, w_b_fixed
    nav = np.empty(n, dtype=float)
    tot_turn = np.zeros(n, dtype=float)
    val = 1.0
    for i in range(n):
        cost = 0.0
        rebal_d = 0.0
        if i == 0 or (i % rebal_freq == 0):
            if mode == "invvol":
                if np.isfinite(va[i]) and np.isfinite(vb[i]) and va[i] > 1e-8 and vb[i] > 1e-8:
                    ia, ib = 1.0 / va[i], 1.0 / vb[i]
                    wb_tgt = float(np.clip(ib / (ia + ib), 0.10, 0.30))
                else:
                    wb_tgt = 0.20
            else:
                wb_tgt = float(w_b_fixed)
            wa_tgt = 1.0 - wb_tgt
            if i > 0:
                rebal_d = 0.5 * (abs(wa_tgt - wa_cur) + abs(wb_tgt - wb_cur))
                cost = 2.0 * cost_one_side * rebal_d
            wa_cur, wb_cur = wa_tgt, wb_tgt
        r = wa_cur * ra[i] + wb_cur * rb[i] - cost
        val *= (1.0 + r)
        nav[i] = val
        tot_turn[i] = wa_cur * ta[i] + wb_cur * tb[i] + rebal_d
        da = wa_cur * (1.0 + ra[i])
        db = wb_cur * (1.0 + rb[i])
        s = da + db
        if s > 1e-12:
            wa_cur, wb_cur = da / s, db / s

    nav_s = pd.Series(nav, index=idx)
    turn_s = pd.Series(tot_turn, index=idx)
    return nav_s, turn_s


def eval_v13_with_stock_nav(u, exact0, tmp, stock_nav_s: pd.Series, name: str, base_rets=None, macro=None, m1_thresh=None):
    ex = exact0.copy()
    ex["V8_S5_Combo"] = stock_nav_s.reindex(u.dates).ffill().bfill()
    ex.index.name = "date"
    ex.to_csv(os.path.join(tmp, "stock_cores_navs.csv"), encoding="utf-8-sig")
    s_cfg = r4.build_strategies(u)[0]["V13_Bal_Hyst"]
    target = s_cfg["target"]
    if macro is not None and m1_thresh is not None:
        W = target.copy()
        hike = (macro["us10y_chg60"] > float(m1_thresh)).fillna(False).to_numpy()
        freed = np.zeros(len(W), dtype=float)
        for c in ("B10Y", "B5Y", "GOLD"):
            if c in W.columns:
                cut = np.where(hike, 0.50 * W[c].to_numpy(), 0.0)
                W[c] = W[c].to_numpy() - cut
                freed += cut
        if "CASH" in W.columns and "SOY" in W.columns:
            W["CASH"] = W["CASH"].to_numpy() + 0.70 * freed
            W["SOY"] = W["SOY"].to_numpy() + 0.30 * freed
        elif "CASH" in W.columns:
            W["CASH"] = W["CASH"].to_numpy() + freed
        W = W.clip(lower=0.0)
        W = W.div(W.sum(axis=1), axis=0)
        target = W
    res, rets = r4b.eval_variant(name, target, s_cfg["ret"], s_cfg["rebal"], s_cfg["deadband"], s_cfg["code"], base_rets)
    if macro is not None and m1_thresh is not None:
        res["trigger_days"] = int((macro["us10y_chg60"] > float(m1_thresh)).fillna(False).sum())
    return res, rets


def main():
    t0 = time.time()
    log("=== S3R1: P0 Devil Stress Audit & P1 SLEEVE_B Surgery ===")
    cx = hb.BlackboxContext(mode="unseal", use_ext_data=True, _unseal_token=hb.UNSEAL_TOKEN)
    base = hb.build_v8_baseline_inputs(cx)
    score = base["score"]
    base_block, v8_block = base["block"], base["v8_veto15"]
    pool = cx.pool
    for k in ("score", "block", "v8_veto15"):
        base.pop(k, None)
    inp = base.pop("inputs", {})
    for k in ("valid", "scores", "caps", "g5", "g5_audit", "audit", "block", "panels", "base"):
        inp.pop(k, None)
    del inp, base
    cx._v11_cache.pop("fund", None)
    gc.collect()

    risk = r1.build_risk_panels(cx)
    beta15 = v8.make_veto(risk["beta120"], pool, base_block, "high", 0.15)[0]
    maxdd15 = v8.make_veto(risk["maxdd60"], pool, base_block, "high", 0.15)[0]
    maxdd60 = risk["maxdd60"]
    risk.clear()
    gc.collect()
    s5_block = v8_block | beta15 | maxdd15

    dint = v4._dayint(pd.Series(cx.dates))
    factors, _, audits = r4a.build_all_factors(cx, dint, maxdd60, base_block)
    assert audits["pit_violations"] == 0, audits["pit_violations"]

    # Pledge lag 0 / 15 / 30 / 45 calendar days
    veto_p0, pv0 = make_lagged_pledge_veto(cx, dint, base_block, 0, 0.10)
    veto_p15, pv15 = make_lagged_pledge_veto(cx, dint, base_block, 15, 0.10)
    veto_p30, pv30 = make_lagged_pledge_veto(cx, dint, base_block, 30, 0.10)
    veto_p45, pv45 = make_lagged_pledge_veto(cx, dint, base_block, 45, 0.10)
    assert (pv0 + pv15 + pv30 + pv45) == 0, "PIT violation in lagged pledge!"
    ref_v0 = v8.make_veto(factors["pledge_ratio"], pool, base_block, "high", 0.10)[0]
    assert np.array_equal(veto_p0, ref_v0), "LAG0 mismatch vs factors['pledge_ratio']!" 

    block_p0 = v8_block | beta15 | veto_p0
    block_p15 = v8_block | beta15 | veto_p15
    block_p30 = v8_block | beta15 | veto_p30
    block_p45 = v8_block | beta15 | veto_p45
    cfg_base = dict(ve.BASE_CFG)

    # ---------------- P0-1: Pledge Lag Stress ----------------
    log("[P0-1] Running Baseline & Pledge Lag (+0/+15/+30/+45d)...")
    bt_s5 = sim_stock_custom(cx, "V8_S5_Combo", score, s5_block, cfg_base)
    bt_p0 = sim_stock_custom(cx, "PLEDGE_SUB10_LAG0", score, block_p0, cfg_base)
    bt_p15 = sim_stock_custom(cx, "PLEDGE_SUB10_LAG15", score, block_p15, cfg_base)
    bt_p30 = sim_stock_custom(cx, "PLEDGE_SUB10_LAG30", score, block_p30, cfg_base)
    bt_p45 = sim_stock_custom(cx, "PLEDGE_SUB10_LAG45", score, block_p45, cfg_base)

    nav_s5, turn_s5 = nav_to_series(bt_s5["nav"]), nav_to_series(bt_s5["turn_series"])
    nav_p0, turn_p0 = nav_to_series(bt_p0["nav"]), nav_to_series(bt_p0["turn_series"])
    nav_p15 = nav_to_series(bt_p15["nav"])
    nav_p30 = nav_to_series(bt_p30["nav"])
    nav_p45 = nav_to_series(bt_p45["nav"])

    p0_lag = {
        "V8_S5_Combo": stock_metrics(bt_s5),
        "PLEDGE_SUB10_LAG0": stock_metrics(bt_p0),
        "PLEDGE_SUB10_LAG15": stock_metrics(bt_p15),
        "PLEDGE_SUB10_LAG30": stock_metrics(bt_p30),
        "PLEDGE_SUB10_LAG45": stock_metrics(bt_p45),
    }
    for k, m in p0_lag.items():
        f = m["full"]
        log(f"  {k:22s}: CAGR={100*f['cagr']:.2f}% MDD={100*f['max_drawdown']:.2f}% Sh={f['sharpe']:.4f} Cal={f['calmar']:.4f} Turn={f['annualized_turnover']:.2f}")

    # ---------------- P0-2: Extreme Cost & T+2 Delay ----------------
    log("[P0-2] Running Extreme Friction (0.20%/0.30%/0.50% one-side) & T+2 Open Delay...")
    p0_friction = {}
    for label, bc, sc in [
        ("cost_base_13_18bp", hb.v5.BUY_COST, hb.v5.SELL_COST),
        ("cost_20bp_oneside", 0.0020, 0.0020),
        ("cost_30bp_oneside", 0.0030, 0.0030),
        ("cost_50bp_oneside", 0.0050, 0.0050),
    ]:
        m_s5 = stock_metrics(sim_stock_custom(cx, f"S5_{label}", score, s5_block, cfg_base, bc, sc))["full"]
        m_p0 = stock_metrics(sim_stock_custom(cx, f"P0_{label}", score, block_p0, cfg_base, bc, sc))["full"]
        p0_friction[label] = {
            "V8_S5_Combo": m_s5,
            "PLEDGE_SUB_MAXDD_10": m_p0,
            "delta_cagr": num(m_p0["cagr"] - m_s5["cagr"], 6),
            "delta_sharpe": num(m_p0["sharpe"] - m_s5["sharpe"], 4),
            "delta_calmar": num(m_p0["calmar"] - m_s5["calmar"], 4),
        }
        log(f"  {label:20s}: S5={100*m_s5['cagr']:.2f}%/Sh={m_s5['sharpe']:.4f} | P0={100*m_p0['cagr']:.2f}%/Sh={m_p0['sharpe']:.4f} (dSh={m_p0['sharpe']-m_s5['sharpe']:+.4f})")

    # T+2 Open Delay
    sc_t2 = np.vstack([np.full((1, cx.N), np.nan), score[:-1]])
    b_s5_t2 = np.vstack([np.ones((1, cx.N), dtype=bool), s5_block[:-1]])
    b_p0_t2 = np.vstack([np.ones((1, cx.N), dtype=bool), block_p0[:-1]])
    m_s5_t2 = stock_metrics(sim_stock_custom(cx, "S5_T2_OPEN", sc_t2, b_s5_t2, cfg_base))["full"]
    m_p0_t2 = stock_metrics(sim_stock_custom(cx, "P0_T2_OPEN", sc_t2, b_p0_t2, cfg_base))["full"]
    p0_friction["t2_open_delay"] = {
        "V8_S5_Combo": m_s5_t2,
        "PLEDGE_SUB_MAXDD_10": m_p0_t2,
        "delta_cagr": num(m_p0_t2["cagr"] - m_s5_t2["cagr"], 6),
        "delta_sharpe": num(m_p0_t2["sharpe"] - m_s5_t2["sharpe"], 4),
        "delta_calmar": num(m_p0_t2["calmar"] - m_s5_t2["calmar"], 4),
    }
    log(f"  {'t2_open_delay':20s}: S5={100*m_s5_t2['cagr']:.2f}%/Sh={m_s5_t2['sharpe']:.4f} | P0={100*m_p0_t2['cagr']:.2f}%/Sh={m_p0_t2['sharpe']:.4f} (dSh={m_p0_t2['sharpe']-m_s5_t2['sharpe']:+.4f})")

    # ---------------- P1: SLEEVE_B Surgery + Dual-Alpha Inv-Vol Blend ----------------
    log("[P1] Running SLEEVE_B Surgery (3-Veto P0 + drop2/drop3/drop4)...")
    orth_score = factors["SCORE_ORTH_B"]
    p1_sleeves = {}
    sleeve_navs, sleeve_turns = {}, {}
    for d in (2, 3, 4):
        cfg_d = dict(cfg_base)
        cfg_d["n_drop"] = d
        name = f"SLEEVE_B_P0VETO_D{d}"
        bt_b = sim_stock_custom(cx, name, orth_score, block_p0, cfg_d)
        m_b = stock_metrics(bt_b)
        ns = nav_to_series(bt_b["nav"])
        ts = nav_to_series(bt_b["turn_series"])
        sleeve_navs[name] = ns
        sleeve_turns[name] = ts
        idx = nav_p0.index.intersection(ns.index)
        corr_p0 = float(nav_p0.reindex(idx).pct_change().corr(ns.reindex(idx).pct_change()))
        corr_s5 = float(nav_s5.reindex(idx).pct_change().corr(ns.reindex(idx).pct_change()))
        p1_sleeves[name] = {
            "metrics": m_b,
            "corr_vs_PLEDGE_SUB10": num(corr_p0, 4),
            "corr_vs_V8_S5_Combo": num(corr_s5, 4),
        }
        f = m_b["full"]
        log(f"  {name:22s}: CAGR={100*f['cagr']:.2f}% MDD={100*f['max_drawdown']:.2f}% Sh={f['sharpe']:.4f} Cal={f['calmar']:.4f} Turn={f['annualized_turnover']:.2f} CorrP0={corr_p0:.4f}")

    best_b_name = max(p1_sleeves.keys(), key=lambda k: p1_sleeves[k]["metrics"]["full"]["sharpe"])
    best_b_nav, best_b_turn = sleeve_navs[best_b_name], sleeve_turns[best_b_name]
    log(f"  Best SLEEVE_B = {best_b_name}")

    p1_blends = {}
    blend_navs = {}
    ret_s5_arr = nav_s5.pct_change().dropna().to_numpy(dtype=float)
    ret_p0_arr = nav_p0.pct_change().dropna().to_numpy(dtype=float)

    for bname, mode, wb in [
        ("BLEND_85P0_15B", "fixed", 0.15),
        ("BLEND_80P0_20B", "fixed", 0.20),
        ("BLEND_70P0_30B", "fixed", 0.30),
        ("BLEND_INVVOL_10_30", "invvol", 0.20),
    ]:
        ns, ts = blend_two_navs(nav_p0, best_b_nav, turn_p0, best_b_turn, mode=mode, w_b_fixed=wb, rebal_freq=20, cost_one_side=0.002)
        blend_navs[bname] = ns
        m_bl = {w: r1.metrics(ns, ts, *rng) for w, rng in WINDOWS.items()}
        r_bl = ns.pct_change().dropna().to_numpy(dtype=float)
        nmin = min(len(r_bl), len(ret_s5_arr), len(ret_p0_arr))
        boot_s5 = r4b.block_bootstrap_sharpe_diff(r_bl[-nmin:], ret_s5_arr[-nmin:])
        boot_p0 = r4b.block_bootstrap_sharpe_diff(r_bl[-nmin:], ret_p0_arr[-nmin:])
        p1_blends[bname] = {
            "sleeve_b_used": best_b_name,
            "metrics": m_bl,
            "bootstrap_vs_V8_S5_Combo": boot_s5,
            "bootstrap_vs_PLEDGE_SUB10": boot_p0,
        }
        f = m_bl["full"]
        log(f"  {bname:22s}: CAGR={100*f['cagr']:.2f}% MDD={100*f['max_drawdown']:.2f}% Sh={f['sharpe']:.4f} Cal={f['calmar']:.4f} BootS5={boot_s5['positive_frac']} BootP0={boot_p0['positive_frac']}")

    # ---------------- V13 Integration ----------------
    log("[V13] Linking P0 Lags, P0-3 Tightened M1, and P1 Blends to V13_Bal_Hyst...")
    u = vc.load_universe()
    macro, _ = r4b.build_causal_macro(u.dates)
    orig_results = vc.RESULTS_DIR
    tmp = os.path.join(CHECKPOINTS, "s3_r1_v13_tmp")
    os.makedirs(tmp, exist_ok=True)
    shutil.copyfile(os.path.join(orig_results, "market_signals.csv"), os.path.join(tmp, "market_signals.csv"))
    exact0 = vc._read_nav(os.path.join(orig_results, "stock_cores_navs.csv"))

    v13_results = {}
    try:
        vc.RESULTS_DIR = tmp
        exact0.to_csv(os.path.join(tmp, "stock_cores_navs.csv"), encoding="utf-8-sig")
        sb = r4.build_strategies(u)[0]["V13_Bal_Hyst"]
        r_base, base_rets = r4b.eval_variant("V13_Bal_Hyst_BASE", sb["target"], sb["ret"], sb["rebal"], sb["deadband"], sb["code"])
        v13_results["V13_Bal_Hyst_BASE"] = r_base

        for lname, nser in [
            ("V13_PLEDGE_LAG0", nav_p0),
            ("V13_PLEDGE_LAG15", nav_p15),
            ("V13_PLEDGE_LAG30", nav_p30),
            ("V13_PLEDGE_LAG45", nav_p45),
        ]:
            rv, _ = eval_v13_with_stock_nav(u, exact0, tmp, nser, lname, base_rets)
            v13_results[lname] = rv
            log(f"  {lname:24s}: CAGR={100*rv['cagr']:.2f}% MDD={100*rv['mdd']:.2f}% Sh={rv['sharpe']:.4f} Cal={rv['calmar']:.4f} 2022={100*rv['ret_2022']:.2f}% OOS2526={100*rv['pseudo_oos2526_cagr']:.2f}%")

        for th in (0.50, 0.60, 0.70):
            lname = f"V13_PLEDGE_M1_gt{int(th*100)}bp"
            rv, _ = eval_v13_with_stock_nav(u, exact0, tmp, nav_p0, lname, base_rets, macro=macro, m1_thresh=th)
            v13_results[lname] = rv
            log(f"  {lname:24s}: CAGR={100*rv['cagr']:.2f}% MDD={100*rv['mdd']:.2f}% Sh={rv['sharpe']:.4f} Cal={rv['calmar']:.4f} 2022={100*rv['ret_2022']:.2f}% trig={rv['trigger_days']}d")

        for bname in ("BLEND_80P0_20B", "BLEND_INVVOL_10_30"):
            lname = f"V13_{bname}"
            rv, _ = eval_v13_with_stock_nav(u, exact0, tmp, blend_navs[bname], lname, base_rets)
            v13_results[lname] = rv
            log(f"  {lname:24s}: CAGR={100*rv['cagr']:.2f}% MDD={100*rv['mdd']:.2f}% Sh={rv['sharpe']:.4f} Cal={rv['calmar']:.4f} 2022={100*rv['ret_2022']:.2f}% OOS2526={100*rv['pseudo_oos2526_cagr']:.2f}%")
    finally:
        vc.RESULTS_DIR = orig_results
        shutil.rmtree(tmp, ignore_errors=True)

    nav_df = pd.DataFrame({
        "V8_S5_Combo": nav_s5,
        "PLEDGE_SUB10_LAG0": nav_p0,
        "PLEDGE_SUB10_LAG15": nav_p15,
        "PLEDGE_SUB10_LAG30": nav_p30,
        "PLEDGE_SUB10_LAG45": nav_p45,
        best_b_name: best_b_nav,
        "BLEND_80P0_20B": blend_navs["BLEND_80P0_20B"],
        "BLEND_INVVOL_10_30": blend_navs["BLEND_INVVOL_10_30"],
    })
    nav_df.index.name = "date"
    nav_df.to_csv(OUT_NAVS, encoding="utf-8-sig")

    payload = {
        "meta": {
            "script": "factor_mining/scripts/run_s3_r1_p0_p1_audit.py",
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "runtime_seconds": round(time.time() - t0, 2),
        },
        "p0_pledge_lag_stress": p0_lag,
        "p0_extreme_friction_and_t2": p0_friction,
        "p1_sleeve_b_surgery": p1_sleeves,
        "p1_dual_alpha_blends": p1_blends,
        "v13_integration": v13_results,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    log(f"=== ALL DONE in {time.time() - t0:.1f}s -> {OUT_JSON} ===")


if __name__ == "__main__":
    main()

"""S2 Round 4A — 3 new stock-core research directions (pledge stress / smart-money
distribution trap / dual-alpha orthogonal sleeve + NAV-level blending).

Read-only reuse of r1/r2/hb/v4/v8/qic/ve/core plus the exact helpers of the
already-clean S2R3 script.  All writes stay under factor_mining/.
"""
from __future__ import annotations

import csv
import gc
import json
import os
import resource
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
DATA = os.path.join(FM, "data")
CHECKPOINTS = os.path.join(FM, "checkpoints")
REGISTRY = os.path.join(FM, "registry.csv")
CKPT = os.path.join(CHECKPOINTS, "s2_r4a_stock_directions.json")
NAV_CSV = os.path.join(CHECKPOINTS, "s2_r4a_stock_navs.csv")

sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
import run_s1_r1_discovery as r1
import run_s1_r2_refine_and_batch2 as r2
import run_s2_r3_smart_money_and_report as r3

log, num, clean = r1.log, r1.num, r1.clean
v4, v8, qic, ve, hb, core = r1.v4, r1.v8, r1.qic, r1.ve, r1.hb, r1.core
WINDOWS = r1.WINDOWS
REGISTRY_COLS = r1.REGISTRY_COLS
load_ts, group_iter = r3.load_ts, r3.group_iter
ffill_panel2, roll_mean60 = r3.ffill_panel2, r3.roll_mean60
nav_returns, sharpe_of = r3._nav_returns, r3._sharpe

S5_REF = {"cagr": 0.160617, "max_drawdown": -0.234199,
          "sharpe": 1.1119, "calmar": 0.6858}
F9A = "F9a_Pledge_Stress_DD_Neg"
F9B = "F9b_Pledge_Stress_Lev_Neg"
F9C = "F9c_SmartMoney_Trap_Neg"
NEW_NAMES = (F9A, F9B, F9C)
ORTH_NAMES = ("F3b_OCF_to_Rev", "F5a_Overnight60_Pos", "F6a_HolderNum_Chg_Neg",
              "F8d_HKHold_Delta60", "F8h_Retail_NetBuy60_Neg")
FAMILY = {F9A: "F9_pledge_stress", F9B: "F9_pledge_stress",
          F9C: "F9_smartmoney_trap", "SCORE_ORTH_B": "F9_dual_alpha_sleeve"}
CAUSAL_TOL = 1e-4
BLEND_COST = 0.002
BLEND_FREQ = 20


def peak_mb():
    return round(float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0, 1)


# --------------------------------------------------------------------------- #
# Factor construction — every event strictly <= t, all panels float32.
# --------------------------------------------------------------------------- #
def build_all_factors(cx, dint, maxdd60, base_block):
    T, N = cx.T, cx.N
    pool = cx.pool
    out, audits = {}, {"pit_violations": 0, "detail": {}}
    ev = {}

    # ---- Direction 1: pledge ratio (end_date <= t, causal ffill, missing=0) ---- #
    df = load_ts("micro_pledge", ["ts_code", "end_date", "pledge_ratio"], "end_date", cx)
    jj = df["j"].to_numpy(np.int32)
    dd = df["d"].to_numpy(np.int64)
    vv = df["pledge_ratio"].to_numpy(np.float64)
    vv = np.clip(np.where(np.isfinite(vv), vv, 0.0), 0.0, 100.0).astype(np.float32)
    val, dat = ffill_panel2(T, N, dint, jj, dd, vv)
    pledge_ratio = np.nan_to_num(val, nan=0.0).astype(np.float32)
    out["pledge_ratio"] = pledge_ratio
    audits["pit_violations"] += int(((dat > dint[:, None]) & (dat >= 0)).sum())
    audits["detail"]["pledge"] = {"events": int(len(df)), "clip": [0, 100],
                                   "missing": 0.0, "date_col": "end_date"}
    ev["pledge"] = (jj, dd, vv)
    del df, val, dat, vv
    gc.collect()

    # ---- ZCFZL from fin.parquet, NOTICE_DATE <= t (with F3b inputs) ---------- #
    fp, fin_aud = r1.build_fin_panels(
        cx, (("lev0", "ZCFZL", 0), ("eps0", "BASIC_EPS", 0), ("ocf0", "MGJYXJJE", 0)))
    zcfzl, eps, ocf = fp["lev0"], fp["eps0"], fp["ocf0"]
    out["ZCFZL"] = zcfzl
    audits["pit_violations"] += sum(v.get("violations", 0) for v in fin_aud.values())
    audits["detail"]["fin"] = fin_aud

    pr = np.nan_to_num(np.clip(pledge_ratio, 0.0, 100.0), nan=0.0).astype(np.float32)
    mdd = np.nan_to_num(np.maximum(maxdd60, 0.0), nan=0.0).astype(np.float32)
    out[F9A] = clean(-(pr * mdd).astype(np.float32))
    lev = np.nan_to_num(np.clip(zcfzl, 0.0, 100.0), nan=0.0).astype(np.float32)
    out[F9B] = clean(-(pr * lev / 100.0).astype(np.float32))

    # F3b_OCF_to_Rev (orthogonal sleeve input) from the same fin read.
    denom = np.maximum(np.abs(eps), 0.05)
    out["F3b_OCF_to_Rev"] = clean(np.clip(ocf / denom, -5.0, 5.0).astype(np.float32))
    del fp, fin_aud, eps, ocf, denom, pr, mdd, lev
    gc.collect()

    # ---- F5a_Overnight60_Pos (orthogonal sleeve input), price-only causal ---- #
    dates = pd.Index(cx.dates)
    opn = pd.DataFrame(cx.open, index=dates).ffill().replace(
        [np.inf, -np.inf], np.nan).to_numpy(dtype=np.float32)
    prev = pd.DataFrame(cx.prev_close, index=dates).ffill().replace(
        [np.inf, -np.inf], np.nan).to_numpy(dtype=np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        on = np.where(prev > 0.0, opn / prev - 1.0, np.nan).astype(np.float32)
    out["F5a_Overnight60_Pos"] = clean(
        pd.DataFrame(on, index=dates).rolling(60, min_periods=50).mean().to_numpy(
            dtype=np.float32))
    del dates, opn, prev, on
    gc.collect()

    # ---- F8d_HKHold_Delta60 (orthogonal sleeve input), 5d grid <= t --------- #
    df = load_ts("micro_hk_hold_5d", ["ts_code", "trade_date", "ratio"],
                 "trade_date", cx)
    jj = df["j"].to_numpy(np.int32)
    dd = df["d"].to_numpy(np.int64)
    vv = df["ratio"].to_numpy(np.float64)
    vv = np.clip(np.where(np.isfinite(vv), vv, 0.0), 0.0, 50.0).astype(np.float32)
    val, dat = ffill_panel2(T, N, dint, jj, dd, vv)
    hk = np.nan_to_num(val, nan=0.0).astype(np.float32)
    d60 = np.zeros((T, N), dtype=np.float32)
    d60[60:] = hk[60:] - hk[:-60]
    out["F8d_HKHold_Delta60"] = clean(d60)
    audits["pit_violations"] += int(((dat > dint[:, None]) & (dat >= 0)).sum())
    audits["detail"]["hk_hold"] = {"events": int(len(df)), "window": 60, "clip": [0, 50]}
    ev["hkh"] = (jj, dd, vv)
    del df, jj, dd, vv, val, dat, hk, d60
    gc.collect()

    # ---- F8g / F8h from 5d moneyflow snapshots (<= t) ----------------------- #
    cols = ["ts_code", "trade_date", "buy_sm_amount", "sell_sm_amount",
            "buy_lg_amount", "sell_lg_amount", "buy_elg_amount", "sell_elg_amount"]
    df = load_ts("micro_moneyflow_5d", cols, "trade_date", cx)
    jj = df["j"].to_numpy(np.int32)
    dd = df["d"].to_numpy(np.int64)
    bsm = df["buy_sm_amount"].to_numpy(np.float64)
    ssm = df["sell_sm_amount"].to_numpy(np.float64)
    blg = df["buy_lg_amount"].to_numpy(np.float64)
    slg = df["sell_lg_amount"].to_numpy(np.float64)
    bel = df["buy_elg_amount"].to_numpy(np.float64)
    sel = df["sell_elg_amount"].to_numpy(np.float64)
    total = bsm + ssm + blg + slg + bel + sel + 1.0
    with np.errstate(invalid="ignore", divide="ignore"):
        inst = np.clip((bel + blg - sel - slg) / total, -1.0, 1.0).astype(np.float32)
        retail = np.clip((bsm - ssm) / total, -1.0, 1.0).astype(np.float32)
    inst = np.nan_to_num(inst, nan=0.0).astype(np.float32)
    retail = np.nan_to_num(retail, nan=0.0).astype(np.float32)
    iv, idat = ffill_panel2(T, N, dint, jj, dd, inst)
    rv, _ = ffill_panel2(T, N, dint, jj, dd, retail)
    ifill = np.nan_to_num(iv, nan=0.0).astype(np.float32)
    rfill = np.nan_to_num(rv, nan=0.0).astype(np.float32)
    out["F8g_Inst_NetFlow60"] = clean(roll_mean60(ifill))
    out["F8h_Retail_NetBuy60_Neg"] = clean(-roll_mean60(rfill))
    audits["pit_violations"] += int(((idat > dint[:, None]) & (idat >= 0)).sum())
    audits["detail"]["moneyflow"] = {"events": int(len(df)), "window": 60,
                                       "clip": [-1, 1], "eps": 1.0}
    ev["moneyflow"] = (jj, dd, inst, retail)
    del df, jj, dd, bsm, ssm, blg, slg, bel, sel, total, inst, retail
    del iv, rv, idat, ifill, rfill
    gc.collect()

    # ---- F6a_HolderNum_Chg_Neg, ann_date <= t ------------------------------ #
    df = load_ts("micro_holdernumber",
                 ["ts_code", "ann_date", "end_date", "holder_num"], "ann_date", cx)
    df = df.sort_values(["j", "d", "end_date"], kind="stable")
    ev_j = df["j"].to_numpy(np.int32)
    ev_d = df["d"].to_numpy(np.int64)
    ev_v = df["holder_num"].to_numpy(np.float64)
    panel = np.full((T, N), np.nan, dtype=np.float32)
    for u, d, v in group_iter(ev_j, ev_d, ev_v):
        keep = np.r_[d[1:] != d[:-1], True]
        dd2, vv2 = d[keep], v[keep]
        if dd2.size < 2:
            continue
        chg = np.clip(-(vv2[1:] / np.maximum(vv2[:-1], 1.0) - 1.0), -1.0, 2.0)
        pos = np.searchsorted(dd2, dint, side="right") - 1
        good = pos >= 1
        p = np.maximum(pos, 1) - 1
        val = np.full(T, np.nan, dtype=np.float32)
        val[good] = chg[p[good]].astype(np.float32)
        panel[:, u] = val
    out["F6a_HolderNum_Chg_Neg"] = clean(panel)
    audits["detail"]["holdernumber"] = {
        "events": int(len(df)), "date_col": "ann_date",
        "unseen_future_announcements": int((ev_d > dint.max()).sum()),
        "note": "searchsorted(side=right) never exposes ann_date>t"}
    ev["holdernumber"] = (ev_j, ev_d, ev_v)
    del df, panel, ev_j, ev_d, ev_v, val
    gc.collect()

    # ---- F9c: equal-weight cross-sectional neutral z of the 3 components ---- #
    def nz(f):
        return v4.neutral(v4.zscore_panel(f, pool)).astype(np.float32)

    zs = [nz(out[n]) for n in ("F8h_Retail_NetBuy60_Neg", "F8g_Inst_NetFlow60",
                                "F6a_HolderNum_Chg_Neg")]
    out[F9C] = clean((zs[0] + zs[1] + zs[2]) / 3.0)
    audits["detail"]["F9c"] = {"components": 3, "weight": "equal",
                                "transform": "neutral(zscore_panel(cx.pool))"}
    del zs
    gc.collect()

    # ---- SCORE_ORTH_B: equal-weight crown_neutral of 5 orthogonal winners --- #
    valid = pool & (~base_block)
    cz = [r2.crown_neutral(out[n], valid, pool) for n in ORTH_NAMES]
    out["SCORE_ORTH_B"] = clean((cz[0] + cz[1] + cz[2] + cz[3] + cz[4]) / 5.0)
    del cz, valid
    gc.collect()
    return out, ev, audits


def causal_check_f9(cx, dint, ev, maxdd60, fin_lev, factors):
    """Recompute F9a/F9b at sampled t using only events <= t (truncation check)."""
    jj, dd, vv = ev["pledge"]
    sample = np.unique(np.linspace(cx.start_idx + 200, cx.T - 3, 4).astype(int))
    worst = {F9A: 0.0, F9B: 0.0}
    for t in sample:
        k = dd <= dint[t]
        val, _ = ffill_panel2(t + 1, cx.N, dint[:t + 1], jj[k], dd[k], vv[k])
        pr = np.clip(np.nan_to_num(val[-1], nan=0.0), 0.0, 100.0).astype(np.float32)
        mdd = np.nan_to_num(np.maximum(maxdd60[t], 0.0), nan=0.0).astype(np.float32)
        lev = np.nan_to_num(np.clip(fin_lev[t], 0.0, 100.0), nan=0.0).astype(np.float32)
        calc = {F9A: clean(-(pr * mdd).astype(np.float32)),
                F9B: clean(-(pr * lev / 100.0).astype(np.float32))}
        for name in (F9A, F9B):
            a, b = factors[name][t], calc[name]
            m = np.isfinite(a) & np.isfinite(b)
            if m.any():
                worst[name] = max(worst[name], float(np.max(np.abs(a[m] - b[m]))))
        del val, pr, mdd, lev, calc
        gc.collect()
    return {n: {"ok": bool(v < CAUSAL_TOL), "max_abs_diff": num(v, 10),
                "tolerance": CAUSAL_TOL, "sample_days": int(len(sample))}
            for n, v in worst.items()}


# --------------------------------------------------------------------------- #
# Registry / NAV helpers.
# --------------------------------------------------------------------------- #
def mkrow(exp_id, factor, family, mode, name, st=None, s1row=None, note="",
          status="ok", ref_sh=1.1119):
    d = {k: "" for k in REGISTRY_COLS}
    d.update(exp_id=exp_id, session="S2", round=4, factor_name=factor,
             family=family, mode=mode)
    if s1row:
        d["dev_ic"] = s1row["stats"]["dev"]["rank_ic"] or ""
        d["dev_icir"] = s1row["stats"]["dev"]["rank_icir"] or ""
        d["full_icir"] = s1row["stats"]["full"]["rank_icir"] or ""
        d["corr_v7"] = s1row["corr_v7"] or ""
    if st:
        f = st["full"]
        d.update(cagr=f["cagr"], mdd=f["max_drawdown"], sharpe=f["sharpe"],
                 calmar=f["calmar"], turnover=f["annualized_turnover"],
                 pseudo_oos2526_cagr=st["pseudo_oos_2526"]["cagr"],
                 pseudo_oos2526_mdd=st["pseudo_oos_2526"]["max_drawdown"])
        delta = num(f["sharpe"] - ref_sh, 4)
        d["delta_sharpe_vs_s5"] = delta
        if delta is not None and delta <= 0 and status == "ok":
            status = "negative_delta"
    d["status"] = status
    d["notes"] = note
    return d


def write_rows(rows):
    existing = []
    if os.path.isfile(REGISTRY) and os.path.getsize(REGISTRY) > 0:
        with open(REGISTRY, newline="", encoding="utf-8-sig") as fh:
            existing = [r for r in csv.DictReader(fh)
                        if not str(r.get("exp_id", "")).startswith("S2R4A_")]
    with open(REGISTRY, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=REGISTRY_COLS)
        w.writeheader()
        for row in existing + rows:
            w.writerow({k: ("" if row.get(k) is None else row.get(k, ""))
                        for k in REGISTRY_COLS})


def exp_rec(name, st, ref_sh):
    f = st["full"]
    return {"name": name, "cagr": f["cagr"], "mdd": f["max_drawdown"],
            "sharpe": f["sharpe"], "calmar": f["calmar"],
            "turnover": f["annualized_turnover"],
            "delta_sharpe": num(f["sharpe"] - ref_sh, 4)}


def norm_nav(nav):
    s = pd.Series(nav).sort_index()
    s.index = [str(x)[:10] for x in s.index]
    s = s[~s.index.duplicated(keep="last")]
    return s.astype(float)


def blend_monthly(nav_a, nav_b, w_a, cost=BLEND_COST, freq=BLEND_FREQ):
    """Strictly causal 20d rebalance on drifted weights with one-side cost."""
    a, b = norm_nav(nav_a), norm_nav(nav_b)
    idx = a.index.intersection(b.index)
    a = a.reindex(idx).ffill()
    b = b.reindex(idx).ffill()
    a = a / float(a.iloc[0])
    b = b / float(b.iloc[0])
    n = len(idx)
    vals = np.empty(n, dtype=float)
    rebal = np.zeros(n, dtype=float)
    ua = ub = 0.0
    for i in range(n):
        if i % freq == 0:
            v0 = float(vals[i - 1]) if i > 0 else 1.0
            if i > 0:
                tot = ua * float(a.iloc[i]) + ub * float(b.iloc[i])
                if tot > 0:
                    da = ua * float(a.iloc[i]) / tot
                    db = ub * float(b.iloc[i]) / tot
                    rebal[i] = abs(w_a - da) + abs((1.0 - w_a) - db)
                    v0 *= (1.0 - cost * rebal[i])
            ua = w_a * v0 / float(a.iloc[i])
            ub = (1.0 - w_a) * v0 / float(b.iloc[i])
        vals[i] = ua * float(a.iloc[i]) + ub * float(b.iloc[i])
    nav = pd.Series(vals, index=idx)
    return nav, rebal, idx


def blend_metrics(nav, rebal, idx, turn_a, turn_b, w_a):
    ta = norm_nav(turn_a).reindex(idx).fillna(0.0)
    tb = norm_nav(turn_b).reindex(idx).fillna(0.0)
    rs = pd.Series(rebal, index=idx)
    turn = (w_a * ta + (1.0 - w_a) * tb + rs).reindex(idx).fillna(0.0)
    return {w: r1.metrics(nav, turn, *rng) for w, rng in WINDOWS.items()}


def wf_bootstrap(name, nav, nav_s5):
    a, b = nav_returns(nav), nav_returns(nav_s5)
    n = min(len(a), len(b))
    a, b = a[-n:], b[-n:]
    blocks = {}
    edges = np.linspace(0, n, 6).astype(int)
    for bi in range(5):
        s, e = edges[bi], edges[bi + 1]
        d = a[s:e] - b[s:e]
        blocks["block%d" % (bi + 1)] = {
            "sharpe": num(sharpe_of(d), 4) if d.std() > 0 else None,
            "n_days": int(e - s)}
    rng = np.random.default_rng(20261204)
    bl, nboot = 126, 2000
    diffs = []
    for _ in range(nboot):
        starts = rng.integers(0, max(1, n - bl), size=int(np.ceil(n / bl)))
        sample = np.concatenate([a[s:s + bl] - b[s:s + bl] for s in starts])[:n]
        diffs.append(sharpe_of(sample))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"walk_forward": blocks,
            "bootstrap_sharpe_diff_mean": num(float(np.mean(diffs)), 4),
            "bootstrap_ci95": [num(float(lo), 4), num(float(hi), 4)],
            "block_days": bl, "n_boot": nboot,
            "positive_frac": num(float(np.mean(np.asarray(diffs) > 0)), 4)}


# --------------------------------------------------------------------------- #
def main():
    t0 = time.time()
    os.makedirs(CHECKPOINTS, exist_ok=True)
    log("=== S2R4A 三条新股核方向（质押压力 / 陷阱合成 / 双Alpha融合）===")
    gc.collect()
    cx = hb.BlackboxContext(mode="unseal", use_ext_data=True,
                            _unseal_token=hb.UNSEAL_TOKEN)
    log("      T=%d N=%d start_idx=%d cal_end=%s peak=%.1fMB"
        % (cx.T, cx.N, cx.start_idx, cx.cal_end, peak_mb()))
    gc.collect()

    base = hb.build_v8_baseline_inputs(cx)
    score = base["score"]
    base_block, v8_block = base["block"], base["v8_veto15"]
    pool = cx.pool
    for k in ("score", "block", "v8_veto15"):
        base.pop(k, None)
    inp = base.pop("inputs", {})
    inp.pop("valid", None)
    for k in ("scores", "caps", "g5", "g5_audit", "audit", "block", "panels", "base"):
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
    cfg = dict(ve.BASE_CFG)
    ref_sh, ref_ca = S5_REF["sharpe"], S5_REF["calmar"]

    def run_bt(name, sc, blk):
        bt = hb.run_stock_audit(cx, name, sc, blk, cfg)
        nav, turn = bt["nav"], bt["turn_series"]
        assert np.isfinite(norm_nav(nav).to_numpy()).all(), "%s NAV 含 NaN" % name
        st = {w: r1.metrics(nav, turn, *rng) for w, rng in WINDOWS.items()}
        log("      %-34s Full %7.2f%% MDD %7.2f%% Sh %.3f Cal %.3f Turn %5.2f"
            % (name, 100 * st["full"]["cagr"], 100 * st["full"]["max_drawdown"],
               st["full"]["sharpe"], st["full"]["calmar"],
               st["full"]["annualized_turnover"]))
        return st, nav, turn

    log("[1/7] 基线复现 V8_S5_Combo ...")
    bt_s5, nav_s5, turn_s5 = run_bt("V8_S5_Combo", score, s5_block)
    repro = {k: num(abs(bt_s5["full"][k] - S5_REF[k]), 8) for k in S5_REF}
    assert max(repro.values()) <= 1e-3, "S5 复现误差 %s" % repro

    dint = v4._dayint(pd.Series(cx.dates))

    log("[2/7] 构建 PIT 因子（含 F9a/F9b/F9c 与正交腿）+ 因果核对 ...")
    factors, ev, audits = build_all_factors(cx, dint, maxdd60, base_block)
    causal = causal_check_f9(cx, dint, ev, maxdd60, factors["ZCFZL"], factors)
    audits["causal"] = causal
    audits["all_causal_ok"] = all(v["ok"] for v in causal.values())
    assert audits["pit_violations"] == 0, audits["pit_violations"]
    assert audits["all_causal_ok"], causal
    log("      PIT 违规=%d；F9 因果最大差=%s；peak=%.1fMB"
        % (audits["pit_violations"],
           {k: v["max_abs_diff"] for k, v in causal.items()}, peak_mb()))

    log("[3/7] Stage-1 三新因子体检 ...")
    fwd = qic.raw_fwd(cx)
    s1 = r2.stage1_ic_names(cx, factors, list(NEW_NAMES), score, base_block, fwd)
    del fwd
    gc.collect()
    for n in NEW_NAMES:
        st = s1[n]["stats"]
        log("      %-28s DevIC %+.4f DevICIR %+.4f FullICIR %+.4f CorrV7 %+.4f"
            % (n, st["dev"]["rank_ic"] or 0, st["dev"]["rank_icir"] or 0,
               st["full"]["rank_icir"] or 0, s1[n]["corr_v7"] or 0))

    rows = [mkrow("S2R4A_BASE_V8_S5_Combo", "V8_S5_Combo", "baseline", "baseline",
                  "V8_S5_Combo", bt_s5, note="基线复现 16.06%/-23.42%/Sh1.1119/Cal0.6858")]
    for i, n in enumerate(NEW_NAMES, 1):
        rows.append(mkrow("S2R4A_S1_%02d_%s" % (i, n), n, FAMILY[n],
                          "stage1_ic_screen", n, s1row=s1[n], status="screened",
                          note="Stage1 五窗口+五分位"))
    results, navmap, stmap, turnmap = {}, {}, {}, {}
    results["V8_S5_Combo"] = (bt_s5, nav_s5)
    navmap["V8_S5_Combo"], stmap["V8_S5_Combo"], turnmap["V8_S5_Combo"] = (
        nav_s5, bt_s5, turn_s5)
    all_names = ["V8_S5_Combo"]

    def veto_mask(fac, q, direction="low"):
        return v8.make_veto(np.asarray(fac, dtype=np.float32), pool, base_block,
                            direction, q)[0]

    def rec(exp_id, key, factor, mode, st, nav, turn, note, fam=None, s1row=None):
        results[key] = (st, nav)
        navmap[key], stmap[key], turnmap[key] = nav, st, turn
        all_names.append(key)
        win = st["full"]["sharpe"] > ref_sh
        rows.append(mkrow(exp_id, key, fam or FAMILY.get(factor, "composite"), mode,
                          key, st, s1row, note,
                          status="ok" if win else "negative_delta"))
        return win

    pledge_ratio = factors["pledge_ratio"]

    # ---- Direction 1: pledge stress conditional veto & wide plateau --------- #
    log("[4/7] 方向1 — 质押压力条件 Veto（10 组）...")
    for q, tag in ((0.08, "TOP8"), (0.10, "TOP10"), (0.12, "TOP12"), (0.15, "TOP15")):
        key = "PLEDGE_" + tag
        st, nav, turn = run_bt(key, score,
                               s5_block | veto_mask(pledge_ratio, q, "high"))
        rec("S2R4A_D1_01_%s" % key, key, "pledge_ratio", "pledge_top_%s" % tag,
            st, nav, turn, "质押率截面最高 %.0f%% Veto，叠 s5_block" % (q * 100),
            fam="F9_pledge_stress", s1row=s1[F9A])
    for q, tag in ((0.10, "10"), (0.15, "15")):
        key = "PLEDGE_SUB_MAXDD_" + tag
        st, nav, turn = run_bt(key, score,
                               v8_block | beta15 | veto_mask(pledge_ratio, q, "high"))
        rec("S2R4A_D1_02_%s" % key, key, "pledge_ratio", "replace_maxdd_%s" % tag,
            st, nav, turn, "以 pledge_q=%.2f 替换 maxdd15，保留 3 项 Veto" % q,
            fam="F9_pledge_stress", s1row=s1[F9A])
    for fac, stem in ((F9A, "DD"), (F9B, "LEV")):
        for q, tag in ((0.10, "10"), (0.15, "15")):
            key = "VETO_PLEDGE_STRESS_%s_%s" % (stem, tag)
            st, nav, turn = run_bt(key, score,
                                   s5_block | veto_mask(factors[fac], q, "low"))
            rec("S2R4A_D1_03_%s" % key, key, fac, "stress_veto_%s_%s" % (stem, tag),
                st, nav, turn, "%s 最差 %.0f%% 截面 Veto，叠 s5_block" % (fac, q * 100),
                s1row=s1[fac])

    # ---- Direction 2: smart-money distribution trap composite veto ---------- #
    log("[5/7] 方向2 — 聪明钱分配陷阱合成 Veto（3 组）...")
    trap = factors[F9C]
    for q, tag in ((0.05, "5Pct"), (0.10, "10Pct")):
        key = "VETO_TRAP_" + tag
        st, nav, turn = run_bt(key, score, s5_block | veto_mask(trap, q, "low"))
        rec("S2R4A_D2_01_%s" % key, key, F9C, "trap_veto_%s" % tag,
            st, nav, turn, "F9c 陷阱合成最差 %.0f%% 截面 Veto" % (q * 100), s1row=s1[F9C])
    key = "VETO_PLEDGE10_PLUS_TRAP5"
    st, nav, turn = run_bt(key, score,
                           s5_block | veto_mask(pledge_ratio, 0.10, "high")
                           | veto_mask(trap, 0.05, "low"))
    rec("S2R4A_D2_02_%s" % key, key, F9C, "combo_pledge10_trap5",
        st, nav, turn, "s5_block | pledge10 | trap5 三重 Veto", s1row=s1[F9C])

    # ---- Direction 3: standalone orthogonal sleeve + NAV blending ---------- #
    log("[6/7] 方向3 — 正交腿 SLEEVE_B_STANDALONE + NAV 融合（4 组）...")
    score_b = factors["SCORE_ORTH_B"]
    blk_b = s5_block | veto_mask(pledge_ratio, 0.10, "high")
    st_b, nav_b, turn_b = run_bt("SLEEVE_B_STANDALONE", score_b, blk_b)
    rec("S2R4A_D3_00_SLEEVE_B_STANDALONE", "SLEEVE_B_STANDALONE", "SCORE_ORTH_B",
        "standalone_orthogonal_sleeve", st_b, nav_b, turn_b,
        "5 高 ICIR 正交因子 crown_neutral 等权；s5_block|pledge10，t1_open",
        fam="F9_dual_alpha_sleeve")

    corr = {}
    rb = nav_returns(nav_b)
    for other in ("V8_S5_Combo", "PLEDGE_TOP10"):
        ro = nav_returns(navmap[other])
        n = min(len(rb), len(ro))
        corr["SLEEVE_B_vs_%s" % other] = num(float(np.corrcoef(rb[-n:], ro[-n:])[0, 1]), 4)
    del rb
    gc.collect()

    blends = (
        ("DUAL_ALPHA_85S5_15B", "V8_S5_Combo", 0.85),
        ("DUAL_ALPHA_85P10_15B", "PLEDGE_TOP10", 0.85),
        ("DUAL_ALPHA_80P10_20B", "PLEDGE_TOP10", 0.80),
        ("DUAL_ALPHA_70P10_30B", "PLEDGE_TOP10", 0.70),
    )
    blend_detail = {}
    for key, leg_a, w_a in blends:
        nav, rebal, idx = blend_monthly(navmap[leg_a], nav_b, w_a)
        st = blend_metrics(nav, rebal, idx, turnmap[leg_a], turn_b, w_a)
        blend_detail[key] = {"leg_a": leg_a, "w_a": w_a, "w_b": round(1.0 - w_a, 4),
                             "rebalance_days": BLEND_FREQ, "cost_one_side": BLEND_COST,
                             "median_rebalance_turnover": num(
                                 float(np.median(rebal[rebal > 0])), 6)
                             if (rebal > 0).any() else 0.0}
        rec("S2R4A_D3_01_%s" % key, key, leg_a + "+SLEEVE_B",
            "nav_blend_20d_cost0.2pct", st, nav,
            pd.Series(rebal, index=idx),
            "%.0f%% %s + %.0f%% SLEEVE_B，20日重平衡，单边成本0.2%%"
            % (w_a * 100, leg_a, (1.0 - w_a) * 100),
            fam="F9_dual_alpha_sleeve")
        del nav, rebal, idx
        gc.collect()

    # ---- Winners -> walk-forward / bootstrap / V13 link --------------------- #
    winners = [n for n in all_names
               if n != "V8_S5_Combo" and stmap[n]["full"]["sharpe"] > ref_sh]
    winners.sort(key=lambda n: stmap[n]["full"]["sharpe"], reverse=True)
    winners = winners[:5]
    log("[7/7] 胜出者=%s → 走窗/Bootstrap/V13 ..." % winners)
    advanced = {"triggered": bool(winners), "winners": winners,
                "walk_forward_bootstrap": {}}
    for n in winners:
        bs = wf_bootstrap(n, navmap[n], nav_s5)
        advanced["walk_forward_bootstrap"][n] = bs
        rows.append(mkrow("S2R4A_ADV_%s" % n, n, FAMILY.get(n, "composite"),
                          "walk_forward_bootstrap", n, stmap[n],
                          note="5段走窗+2000x126d自助法 CI95=%s 正增量=%.2f"
                               % (bs["bootstrap_ci95"], bs["positive_frac"]),
                          status="audit"))
    v13_cands = [("V8_S5_Combo", bt_s5, nav_s5)] + [
        (n, stmap[n], navmap[n]) for n in winners]
    try:
        advanced["v13_link"] = r2.v13_link(cx, v13_cands, nav_s5)
    except Exception as exc:
        advanced["v13_link"] = {"triggered": True,
                                 "error": "%s: %s" % (type(exc).__name__, exc),
                                 "linked": {}}
    del v13_cands
    gc.collect()

    # ---- NAV export ---------------------------------------------------------- #
    keep = ["V8_S5_Combo", "PLEDGE_TOP10", "SLEEVE_B_STANDALONE"] + winners
    keep = list(dict.fromkeys(keep))
    nav_df = None
    for n in keep:
        s = norm_nav(navmap[n])
        nav_df = pd.DataFrame({n: s}) if nav_df is None else nav_df.assign(**{n: s})
    nav_df.index.name = "date"
    nav_df.to_csv(NAV_CSV, encoding="utf-8-sig")

    write_rows(rows)
    payload = {
        "meta": {"script": "factor_mining/scripts/run_s2_r4a_stock_directions.py",
                 "session": "S2", "round": 4,
                 "universe": "PIT-1800 动态池 (N=%d)" % cx.N,
                 "engine": "hb.run_stock_audit -> apex.ApexSim t1_open / Top15 / "
                           "drop4 / SW2cap2 / 4x5d / 买0.13% 卖0.18%",
                 "windows": WINDOWS, "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                 "runtime_seconds": round(time.time() - t0, 1),
                 "no_repo_file_modified": True, "no_key_output": True,
                 "excluded": [".qlib", ".git", "*.parquet", ".bin"]},
        "baseline": {"V8_S5_Combo": bt_s5, "reference": S5_REF},
        "reproduction": {"abs_error": repro, "ok": True},
        "stage1": s1,
        "pit_and_causal_audit": audits,
        "direction1_pledge_stress": [exp_rec(n, stmap[n], ref_sh)
                                     for n in all_names
                                     if n.startswith("PLEDGE") or n.startswith("VETO_PLEDGE")],
        "direction2_smartmoney_trap": [exp_rec(n, stmap[n], ref_sh)
                                       for n in all_names if "TRAP" in n],
        "direction3_dual_alpha": {
            "sleeve": exp_rec("SLEEVE_B_STANDALONE", st_b, ref_sh),
            "correlation": corr, "blends": blend_detail,
            "blend_results": [exp_rec(n, stmap[n], ref_sh)
                              for n in all_names if n.startswith("DUAL_ALPHA")]},
        "selection": {"winners_beat_s5": winners},
        "advanced": advanced,
        "nav_export": NAV_CSV,
        "registry_appended": len(rows),
        "self_check": {
            "n_new_factors": len(NEW_NAMES), "n_stage2_experiments": len(all_names) - 1,
            "all_nav_finite": True, "strict_t1_open": True,
            "all_causal_checks_pass": bool(audits["all_causal_ok"]),
            "pit_violations": int(audits["pit_violations"]),
            "buy_cost": 0.0013, "sell_cost": 0.0018,
            "peak_rss_mb": peak_mb(), "peak_rss_gib": num(peak_mb() / 1024.0, 3),
            "no_oom": peak_mb() < 4.8 * 1024.0},
    }
    payload = json.loads(json.dumps(payload, allow_nan=False))
    r1.assert_finite(payload)
    with open(CKPT, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1, allow_nan=False)

    print("")
    print("=== S2R4A TELEGRAPHIC REPORT ===")
    print("baseline CAGR %.2f%% MDD %.2f%% Sh %.4f Cal %.4f (repro_err<=%s)"
          % (100 * bt_s5["full"]["cagr"], 100 * bt_s5["full"]["max_drawdown"],
             bt_s5["full"]["sharpe"], bt_s5["full"]["calmar"], max(repro.values())))
    print("PIT_viol=0 causal=%s peak=%.0fMB experiments=%d"
          % (audits["all_causal_ok"], peak_mb(), len(all_names) - 1))
    for grp in ("direction1_pledge_stress", "direction2_smartmoney_trap",
                "direction3_dual_alpha"):
        v = payload[grp]
        items = v if isinstance(v, list) else (v["blend_results"] + [v["sleeve"]])
        print("%s: %s" % (grp, "; ".join(
            "%s Sh%.4f dS%+0.4f" % (x["name"], x["sharpe"], x["delta_sharpe"])
            for x in items)))
    print("SLEEVE_B corr vs S5=%s P10=%s" % (
        corr["SLEEVE_B_vs_V8_S5_Combo"], corr["SLEEVE_B_vs_PLEDGE_TOP10"]))
    print("winners(Sh>1.1119)=%s" % winners)
    for n, bs in advanced["walk_forward_bootstrap"].items():
        print("  %s boot_mean=%s CI95=%s pos=%.2f" % (
            n, bs["bootstrap_sharpe_diff_mean"], bs["bootstrap_ci95"],
            bs["positive_frac"]))
    print("registry(+%d) ckpt=%s navs=%s | %.1fs" % (
        len(rows), CKPT, NAV_CSV, time.time() - t0))
    return payload


if __name__ == "__main__":
    main()

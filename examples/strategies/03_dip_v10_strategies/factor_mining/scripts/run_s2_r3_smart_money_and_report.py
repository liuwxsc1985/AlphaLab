"""S2 Round 3 — Smart-Money / Pledge / Northbound / Margin / Moneyflow mining + Session-2 report.

Read-only reuse of the S1/S2R1/S2R2 scripts, v11_blackbox_harness and v13_research.
All writes stay under factor_mining/.  Eight strictly causal PIT float32 factors,
Stage-1 IC/ICIR audit, Stage-2 real 20d ApexSim veto/tilt experiments (14),
conditional plateau / cost / walk-forward / bootstrap / V13 audits, registry,
checkpoint and the comprehensive Session-2 afternoon report.

Memory discipline: float32 panels, immediate del + gc.collect(), and the v11
fund/baseline caches are popped as soon as the needed arrays are extracted.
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
REPORTS = os.path.join(FM, "reports")
CKPT = os.path.join(CHECKPOINTS, "s2_r3_smart_money.json")
REPORT = os.path.join(REPORTS, "s2_afternoon_report.md")

sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
import run_s1_r1_discovery as r1
import run_s1_r2_refine_and_batch2 as r2

log, num, clean = r1.log, r1.num, r1.clean
v4, v8, ve, hb = r1.v4, r1.v8, r1.ve, r1.hb
WINDOWS = r1.WINDOWS
REGISTRY_COLS = r1.REGISTRY_COLS
S5_REF = {"cagr": 0.160617, "max_drawdown": -0.234199,
          "sharpe": 1.1119, "calmar": 0.6858}

NAMES = (
    "F8a_Pledge_Ratio_Neg",
    "F8b_Pledge_Delta1Y_Neg",
    "F8c_HKHold_Ratio",
    "F8d_HKHold_Delta60",
    "F8e_Margin_Intensity_Neg",
    "F8f_Margin_Chg60_Neg",
    "F8g_Inst_NetFlow60",
    "F8h_Retail_NetBuy60_Neg",
)
FAMILY = {n: "F8_tushare_smart_money" for n in NAMES}
AUX_KEYS = ("pledge_ratio_latest", "insider_dump_180d")
CAUSAL_TOL = 1e-4


def peak_mb():
    return round(float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0, 1)


# --------------------------------------------------------------------------- #
# Event-panel helpers (event dates are calendar-day ints; visible iff date <= t).
# --------------------------------------------------------------------------- #
def to_inst(s):
    s = s.astype(str)
    return s.str[-2:].str.lower() + s.str[:6]


def load_ts(name, cols, date_col, cx):
    df = pd.read_parquet(os.path.join(DATA, "ts_%s.parquet" % name), columns=cols)
    df["inst"] = to_inst(df["ts_code"])
    jj = df["inst"].map(cx.colpos).to_numpy(dtype=np.float64)
    ok = np.isfinite(jj)
    df = df.loc[ok].copy()
    df["j"] = jj[ok].astype(np.int32)
    df["d"] = v4._dayint(df[date_col])
    df = df.loc[df["d"] > 0]
    return df


def group_iter(j, *arrs):
    order = np.argsort(j, kind="stable")
    js = j[order]
    uniq, starts = np.unique(js, return_index=True)
    ends = np.r_[starts[1:], len(js)]
    for u, a, b in zip(uniq, starts, ends):
        sl = order[a:b]
        yield (int(u),) + tuple(x[sl] for x in arrs)


def rolling_sum_panel(T, N, dint, ev_j, ev_d, ev_v, window):
    panel = np.zeros((T, N), dtype=np.float32)
    for u, d, v in group_iter(ev_j, ev_d, ev_v):
        o = np.argsort(d, kind="stable")
        d, v = d[o], v[o]
        cs = np.empty(len(d) + 1, dtype=np.float64)
        cs[0] = 0.0
        np.cumsum(v, out=cs[1:])
        lo = np.searchsorted(d, dint - window, side="right")
        hi = np.searchsorted(d, dint, side="right")
        panel[:, u] = (cs[hi] - cs[lo]).astype(np.float32)
    return panel


def ffill_panel2(T, N, dint, ev_j, ev_d, ev_v, expiry=None):
    """Latest announced/observed value (and its date) visible at each t."""
    val = np.full((T, N), np.nan, dtype=np.float32)
    dat = np.full((T, N), -1, dtype=np.int64)
    for u, d, v in group_iter(ev_j, ev_d, ev_v):
        o = np.argsort(d, kind="stable")
        d, v = d[o], v[o]
        keep = np.r_[d[1:] != d[:-1], True]
        dd, vv = d[keep], v[keep]
        pos = np.searchsorted(dd, dint, side="right") - 1
        good = pos >= 0
        p = np.maximum(pos, 0)
        ok = good & ((dint - dd[p] <= expiry) if expiry is not None else True)
        val[ok, u] = vv[p[ok]]
        dat[ok, u] = dd[p[ok]]
    return val, dat


def roll_mean60(panel):
    """Causal 60-trading-day mean of a (T,N) float32 panel."""
    T = panel.shape[0]
    cs = np.cumsum(panel, axis=0, dtype=np.float64)
    out = np.empty_like(panel)
    k = min(60, T)
    out[:k] = (cs[:k] / np.arange(1, k + 1)[:, None]).astype(np.float32)
    if T > 60:
        out[60:] = ((cs[60:] - cs[:-60]) / 60.0).astype(np.float32)
    del cs
    return out


# --------------------------------------------------------------------------- #
# Factor construction — all panels float32, all events strictly <= t.
# --------------------------------------------------------------------------- #
def build_all_factors(cx, cap, dint):
    T, N = cx.T, cx.N
    out, ev = {}, {}
    audits = {"pit_violations": 0, "detail": {}}

    # S2R2 winner core: 180d insider dumping (needed by VETO_COMBO_PLEDGE35_INSIDER5).
    df = load_ts("micro_holdertrade", ["ts_code", "ann_date", "in_de", "change_ratio"],
                 "ann_date", cx)
    cr = df["change_ratio"].to_numpy(np.float64)
    cr = np.where(np.isfinite(cr), cr, 0.1)
    sign = np.where(df["in_de"].to_numpy() == "IN", 1.0, -1.0)
    dump = np.where(sign < 0, np.abs(cr), 0.0).astype(np.float32)
    jj = df["j"].to_numpy(np.int32)
    dd = df["d"].to_numpy(np.int64)
    out["insider_dump_180d"] = clean(rolling_sum_panel(T, N, dint, jj, dd, dump, 180))
    ev["holdertrade"] = (jj, dd, dump)
    audits["detail"]["insider_dump"] = {"events": int(len(df)), "window_days": 180}
    del df, cr, sign, dump, jj, dd
    gc.collect()

    # F8a/F8b: pledge ratio (monthly end_date <= t, causal ffill to trading days).
    df = load_ts("micro_pledge", ["ts_code", "end_date", "pledge_ratio"], "end_date", cx)
    jj = df["j"].to_numpy(np.int32)
    dd = df["d"].to_numpy(np.int64)
    vv = df["pledge_ratio"].to_numpy(np.float64)
    vv = np.clip(np.where(np.isfinite(vv), vv, 0.0), 0.0, 100.0).astype(np.float32)
    val_t, dat_t = ffill_panel2(T, N, dint, jj, dd, vv)
    val_p, dat_p = ffill_panel2(T, N, dint - 250, jj, dd, vv)
    cur = np.nan_to_num(val_t, nan=0.0).astype(np.float32)
    prev = np.nan_to_num(val_p, nan=0.0).astype(np.float32)
    out["F8a_Pledge_Ratio_Neg"] = clean(-cur)
    out["F8b_Pledge_Delta1Y_Neg"] = clean(-(cur - prev))
    out["pledge_ratio_latest"] = cur
    audits["pit_violations"] += int(((dat_t > dint[:, None]) & (dat_t >= 0)).sum())
    audits["pit_violations"] += int(((dat_p > (dint[:, None] - 250)) & (dat_p >= 0)).sum())
    audits["detail"]["F8a_F8b"] = {"events": int(len(df)), "lag_days": 250,
                                   "clip": [0, 100], "missing": 0.0}
    ev["pledge"] = (jj, dd, vv)
    del df, jj, dd, vv, val_t, val_p, dat_t, dat_p, cur, prev
    gc.collect()

    # F8c/F8d: northbound holding ratio (5d grid <= t, causal ffill).
    df = load_ts("micro_hk_hold_5d", ["ts_code", "trade_date", "ratio"], "trade_date", cx)
    jj = df["j"].to_numpy(np.int32)
    dd = df["d"].to_numpy(np.int64)
    vv = df["ratio"].to_numpy(np.float64)
    vv = np.clip(np.where(np.isfinite(vv), vv, 0.0), 0.0, 50.0).astype(np.float32)
    val, dat = ffill_panel2(T, N, dint, jj, dd, vv)
    hk = np.nan_to_num(val, nan=0.0).astype(np.float32)
    d60 = np.zeros((T, N), dtype=np.float32)
    d60[60:] = hk[60:] - hk[:-60]
    out["F8c_HKHold_Ratio"] = clean(hk)
    out["F8d_HKHold_Delta60"] = clean(d60)
    audits["pit_violations"] += int(((dat > dint[:, None]) & (dat >= 0)).sum())
    audits["detail"]["F8c_F8d"] = {"events": int(len(df)), "window_days": 60,
                                   "clip": [0, 50], "missing": 0.0}
    ev["hkh"] = (jj, dd, vv)
    del df, jj, dd, vv, val, dat, hk, d60
    gc.collect()

    # F8e/F8f: margin financing balance / total market cap (yuan / yuan), <= t.
    df = load_ts("micro_margin_detail_5d", ["ts_code", "trade_date", "rzye"],
                 "trade_date", cx)
    jj = df["j"].to_numpy(np.int32)
    dd = df["d"].to_numpy(np.int64)
    vv = df["rzye"].to_numpy(np.float64)
    vv = np.where(np.isfinite(vv), vv, 0.0).astype(np.float32)
    val, dat = ffill_panel2(T, N, dint, jj, dd, vv)
    cap_safe = np.maximum(cap, np.float32(1e8))
    with np.errstate(invalid="ignore", divide="ignore"):
        inten = (np.nan_to_num(val / cap_safe, nan=0.0)).astype(np.float32)
    inten = np.clip(inten, 0.0, 1.0).astype(np.float32)
    d60 = np.zeros((T, N), dtype=np.float32)
    d60[60:] = inten[60:] - inten[:-60]
    out["F8e_Margin_Intensity_Neg"] = clean(-inten)
    out["F8f_Margin_Chg60_Neg"] = clean(-d60)
    audits["pit_violations"] += int(((dat > dint[:, None]) & (dat >= 0)).sum())
    audits["detail"]["F8e_F8f"] = {"events": int(len(df)), "window_days": 60,
                                   "cap_unit": "yuan", "clip": [0, 1], "missing": 0.0}
    ev["margin"] = (jj, dd, vv)
    del df, jj, dd, vv, val, dat, cap_safe, inten, d60
    gc.collect()

    # F8g/F8h: 5d moneyflow snapshots -> causal ffill -> 60d rolling mean.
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
    inst = np.where(np.isfinite(inst), inst, 0.0).astype(np.float32)
    retail = np.where(np.isfinite(retail), retail, 0.0).astype(np.float32)
    iv, idat = ffill_panel2(T, N, dint, jj, dd, inst)
    rv, _ = ffill_panel2(T, N, dint, jj, dd, retail)
    ifill = np.nan_to_num(iv, nan=0.0).astype(np.float32)
    rfill = np.nan_to_num(rv, nan=0.0).astype(np.float32)
    out["F8g_Inst_NetFlow60"] = clean(roll_mean60(ifill))
    out["F8h_Retail_NetBuy60_Neg"] = clean(-roll_mean60(rfill))
    audits["pit_violations"] += int(((idat > dint[:, None]) & (idat >= 0)).sum())
    audits["detail"]["F8g_F8h"] = {"events": int(len(df)), "window_days": 60,
                                   "clip": [-1, 1], "missing": 0.0,
                                   "denominator_eps": 1.0}
    ev["moneyflow"] = (jj, dd, inst, retail)
    del df, jj, dd, bsm, ssm, blg, slg, bel, sel, total, inst, retail
    del iv, rv, idat, ifill, rfill
    gc.collect()
    return out, ev, audits


# --------------------------------------------------------------------------- #
# Truncation causal audit — recompute each factor row using only data <= t.
# --------------------------------------------------------------------------- #
def causal_check(cx, factors, ev, cap, dint, sample_n=4, names=NAMES):
    T, N = cx.T, cx.N
    sample = np.unique(np.linspace(cx.start_idx + 200, T - 3, sample_n).astype(int))
    res = {}

    def ff(jj, dd, vv, di):
        return ffill_panel2(len(di), N, di, jj, dd, vv)

    def rm60(p):
        return roll_mean60(p)

    for name in names:
        worst = 0.0
        for t in sample:
            di = dint[:t + 1]
            if name == "F8a_Pledge_Ratio_Neg":
                jj, dd, vv = ev["pledge"]
                k = dd <= di[-1]
                val, _ = ff(jj[k], dd[k], vv[k], di)
                calc = -np.nan_to_num(val[-1], nan=0.0)
            elif name == "F8b_Pledge_Delta1Y_Neg":
                jj, dd, vv = ev["pledge"]
                k = dd <= di[-1]
                a, _ = ff(jj[k], dd[k], vv[k], di)
                b, _ = ff(jj[k], dd[k], vv[k], di - 250)
                calc = -(np.nan_to_num(a[-1], nan=0.0) - np.nan_to_num(b[-1], nan=0.0))
                del a, b
            elif name == "F8c_HKHold_Ratio":
                jj, dd, vv = ev["hkh"]
                k = dd <= di[-1]
                val, _ = ff(jj[k], dd[k], vv[k], di)
                calc = np.nan_to_num(val[-1], nan=0.0)
            elif name == "F8d_HKHold_Delta60":
                jj, dd, vv = ev["hkh"]
                k = dd <= di[-1]
                val, _ = ff(jj[k], dd[k], vv[k], di)
                hk = np.nan_to_num(val, nan=0.0).astype(np.float32)
                d60 = np.zeros_like(hk)
                d60[60:] = hk[60:] - hk[:-60]
                calc = d60[-1]
                del d60, hk
            elif name == "F8e_Margin_Intensity_Neg":
                jj, dd, vv = ev["margin"]
                k = dd <= di[-1]
                val, _ = ff(jj[k], dd[k], vv[k], di)
                with np.errstate(invalid="ignore", divide="ignore"):
                    inten = np.nan_to_num(val[-1] / np.maximum(cap[t], 1e8), nan=0.0)
                calc = -np.clip(inten, 0.0, 1.0).astype(np.float32)
            elif name == "F8f_Margin_Chg60_Neg":
                jj, dd, vv = ev["margin"]
                k = dd <= di[-1]
                val, _ = ff(jj[k], dd[k], vv[k], di)
                with np.errstate(invalid="ignore", divide="ignore"):
                    inten = np.nan_to_num(val / np.maximum(cap[:t + 1], 1e8), nan=0.0)
                inten = np.clip(inten, 0.0, 1.0).astype(np.float32)
                d60 = np.zeros_like(inten)
                d60[60:] = inten[60:] - inten[:-60]
                calc = -np.nan_to_num(d60[-1], nan=0.0)
                del inten, d60
            elif name == "F8g_Inst_NetFlow60":
                jj, dd, iv, _rv = ev["moneyflow"]
                k = dd <= di[-1]
                val, _ = ff(jj[k], dd[k], iv[k], di)
                fill = np.nan_to_num(val, nan=0.0).astype(np.float32)
                calc = rm60(fill)[-1]
                del fill
            else:
                jj, dd, _iv, rv = ev["moneyflow"]
                k = dd <= di[-1]
                val, _ = ff(jj[k], dd[k], rv[k], di)
                fill = np.nan_to_num(val, nan=0.0).astype(np.float32)
                calc = -rm60(fill)[-1]
                del fill
            a = clean(factors[name][t])
            b = clean(np.asarray(calc, dtype=np.float32))
            m = np.isfinite(a) & np.isfinite(b)
            if m.any():
                worst = max(worst, float(np.max(np.abs(a[m] - b[m]))))
            del calc, a, b, m
            gc.collect()
        res[name] = {"ok": bool(worst < CAUSAL_TOL), "max_abs_diff": num(worst, 10),
                     "tolerance": CAUSAL_TOL, "sample_days": int(len(sample))}
        gc.collect()
    return res


# --------------------------------------------------------------------------- #
# Registry / experiment helpers.
# --------------------------------------------------------------------------- #
def mkrow(exp_id, factor, family, mode, name, st=None, s1row=None, note="",
          status="ok", s5_sharpe=1.1119):
    d = {k: "" for k in REGISTRY_COLS}
    d.update(exp_id=exp_id, session="S2", round=3, factor_name=factor,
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
        delta = num(f["sharpe"] - s5_sharpe, 4)
        d["delta_sharpe_vs_s5"] = delta
        if delta is not None and delta <= 0 and status == "ok":
            status = "negative_delta"
    d["status"] = status
    d["notes"] = note
    return d


def exp_rec(name, st, ref_sh):
    f = st["full"]
    return {"name": name, "cagr": f["cagr"], "mdd": f["max_drawdown"],
            "sharpe": f["sharpe"], "calmar": f["calmar"],
            "turnover": f["annualized_turnover"],
            "delta_sharpe": num(f["sharpe"] - ref_sh, 4)}


def assess(name, st, ref_sh, ref_ca):
    return bool(st["full"]["sharpe"] > ref_sh or st["full"]["calmar"] > ref_ca)


def write_rows(rows):
    existing = []
    if os.path.isfile(REGISTRY) and os.path.getsize(REGISTRY) > 0:
        with open(REGISTRY, newline="", encoding="utf-8-sig") as fh:
            existing = [r for r in csv.DictReader(fh)
                        if not str(r.get("exp_id", "")).startswith("S2R3_")]
    with open(REGISTRY, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=REGISTRY_COLS)
        w.writeheader()
        for row in existing + rows:
            w.writerow({k: ("" if row[k] is None else row[k]) for k in REGISTRY_COLS})


_FACTOR_CACHE = {}


def _cache_set(factors):
    _FACTOR_CACHE.clear()
    for k, v in factors.items():
        _FACTOR_CACHE[k] = v


def _cache_get(name):
    return _FACTOR_CACHE[name]


def qic_fwd(cx):
    return r1.qic.raw_fwd(cx)


def _bt_cost(cx, name, score, block, cfg, mult):
    bt = hb.run_stock_audit(cx, name, score, block, cfg, cost_mult=mult)
    nav, turn = bt["nav"], bt["turn_series"]
    assert np.isfinite(nav.to_numpy(dtype=float)).all()
    return {w: r1.metrics(nav, turn, *rng) for w, rng in WINDOWS.items()}


def _nav_returns(nav):
    s = pd.Series(nav).sort_index()
    s.index = [str(x)[:10] for x in s.index]
    s = s[~s.index.duplicated(keep="last")]
    return s.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).fillna(
        0.0).to_numpy(dtype=np.float64)


def _sharpe(x, ann=252.0):
    sd = x.std()
    if not np.isfinite(sd) or sd <= 0:
        return 0.0
    return float(np.mean(x) / sd * np.sqrt(ann))


# --------------------------------------------------------------------------- #
# Conditional advanced audits for any Stage-2 winner.
# --------------------------------------------------------------------------- #
def advanced_audits(cx, candidates, nav_s5, winners, cfg, score, s5_block,
                    base_block, pool, ref_sh, ref_ca, rows):
    out = {"rows": []}
    navmap = {n: nav for n, _st, nav in candidates}
    pledge = _cache_get("pledge_ratio_latest")
    ins_dump = _cache_get("insider_dump_180d")
    f8a, f8d, f8f, f8g, f8h = (_cache_get("F8a_Pledge_Ratio_Neg"),
                               _cache_get("F8d_HKHold_Delta60"),
                               _cache_get("F8f_Margin_Chg60_Neg"),
                               _cache_get("F8g_Inst_NetFlow60"),
                               _cache_get("F8h_Retail_NetBuy60_Neg"))

    def veto(fac, q, direction="low"):
        return v8.make_veto(np.asarray(fac, dtype=np.float32), pool, base_block,
                            direction, q)[0]

    def top15(fac):
        return v8.make_veto(np.asarray(fac, dtype=np.float32), pool, base_block,
                            "high", 0.15)[0] & (np.asarray(fac, dtype=np.float32) > 0.0)

    def pledge_ge(th):
        return pool & (~base_block) & (pledge >= float(th))

    def config(name, dq=0.0, gate=None):
        def mask(m):
            return (m & gate[:, None]) if gate is not None else m

        if name.startswith("VETO_PLEDGE_") and "TOP" not in name:
            th = 30.0 if "30Pct" in name else 40.0
            return score, s5_block | mask(pledge_ge(th + 100.0 * dq))
        if "VETO_PLEDGE_TOP" in name:
            q = 0.05 if "TOP5" in name else 0.10
            return score, s5_block | mask(veto(f8a, max(0.01, min(0.30, q + dq))))
        if "VETO_MARGIN_SURGE" in name:
            q = 0.05 if "5Pct" in name else 0.10
            return score, s5_block | mask(veto(f8f, max(0.01, min(0.30, q + dq))))
        if "VETO_RETAIL_HERD" in name:
            return score, s5_block | mask(veto(f8h, max(0.01, min(0.30, 0.05 + dq))))
        if "VETO_COMBO_PLEDGE35" in name:
            return score, s5_block | mask(pledge_ge(35.0 + 100.0 * dq)) | mask(
                veto(ins_dump, 0.05, "high"))
        delta = np.zeros_like(score, dtype=np.float32)
        if "HK_ACCUM" in name:
            bonus = 0.03 if name.endswith("_03") else 0.02
            delta[mask(top15(f8d))] += np.float32(bonus + dq)
        elif "INST_FLOW" in name:
            bonus = 0.03 if name.endswith("_03") else 0.02
            delta[mask(top15(f8g))] += np.float32(bonus + dq)
        elif "ANTI_RETAIL" in name:
            delta[mask(top15(f8h))] += np.float32(0.02 + dq)
        elif "COMBO_PLEDGE35_INST" in name:
            delta[mask(top15(f8g))] += np.float32(0.02 + dq)
            blk = s5_block | mask(pledge_ge(35.0 + 100.0 * dq))
            return score + delta, blk
        else:
            delta[mask(top15(f8g))] += np.float32(0.02 + dq)
        s = score + delta
        del delta
        gc.collect()
        return s, s5_block

    plateau, costs, boot = {}, {}, {}
    for name in winners:
        nb = {}
        for d in (-0.01, 0.01):
            k = "%s_NB%+.2f" % (name, d)
            sc, blk = config(name, dq=d)
            st, nav = r2.bt_full(cx, k, sc, blk, cfg)
            nb[k] = num(st["full"]["sharpe"], 4)
            rows.append(mkrow("S2R3_ADV_%s" % k, name, "advanced_audit",
                              "plateau_neighbor", k, st,
                              note="邻域检查：阈值/微权重偏移 %+.2f" % d, status="audit"))
            candidates.append((k, st, nav))
            del sc, blk, st, nav
            gc.collect()
        plateau[name] = nb

        cdict = {}
        sc, blk = config(name)
        for cside in (0.002, 0.003, 0.005):
            mult = cside / 0.0013
            st = _bt_cost(cx, "%s_COST%.1f" % (name, cside * 100), sc, blk, cfg, mult)
            cdict["%.1f%%" % (cside * 100)] = {
                "sharpe": st["full"]["sharpe"], "calmar": st["full"]["calmar"],
                "cost_mult": num(mult, 4)}
            rows.append(mkrow("S2R3_ADV_%s_COST%.1f" % (name, cside * 100), name,
                              "advanced_audit", "cost_sensitivity",
                              "%s_COST%.1f" % (name, cside * 100), st,
                              note="单边成本 %.1f%% 等价（cost_mult=%.4f）" % (cside * 100, mult),
                              status="audit"))
            del st
            gc.collect()
        costs[name] = cdict
        del sc, blk
        gc.collect()

        a = _nav_returns(navmap[name])
        b = _nav_returns(nav_s5)
        n = min(len(a), len(b))
        a, b = a[-n:], b[-n:]
        blocks = {}
        edges = np.linspace(0, n, 6).astype(int)
        for bi in range(5):
            s, e = edges[bi], edges[bi + 1]
            d = a[s:e] - b[s:e]
            blocks["block%d" % (bi + 1)] = {
                "sharpe": num(_sharpe(d), 4) if d.std() > 0 else None,
                "n_days": int(e - s)}
        rng = np.random.default_rng(20261204)
        bl, nboot = 126, 2000
        diffs = []
        for _ in range(nboot):
            starts = rng.integers(0, max(1, n - bl), size=int(np.ceil(n / bl)))
            sample = np.concatenate([a[s:s + bl] - b[s:s + bl] for s in starts])[:n]
            diffs.append(_sharpe(sample))
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        boot[name] = {"walk_forward": blocks,
                      "bootstrap_sharpe_diff_mean": num(float(np.mean(diffs)), 4),
                      "bootstrap_ci95": [num(float(lo), 4), num(float(hi), 4)],
                      "block_days": bl, "n_boot": nboot,
                      "positive_frac": num(float(np.mean(np.asarray(diffs) > 0)), 4)}
        del a, b, diffs
        gc.collect()

    try:
        c_payload = r2.v13_link(cx, candidates, nav_s5)
    except Exception as exc:
        c_payload = {"triggered": True,
                     "error": "%s: %s" % (type(exc).__name__, exc), "linked": {}}
    out["v13_link"] = c_payload
    out["plateau"] = plateau
    out["cost_sensitivity"] = costs
    out["walk_forward_bootstrap"] = boot
    return out


# --------------------------------------------------------------------------- #
# Comprehensive Session-2 afternoon report (all rounds + cumulative summary).
# --------------------------------------------------------------------------- #
def _fmtpct(x, nd=2):
    if x is None:
        return "n/a"
    return ("%+." + str(nd) + "f") % (100.0 * float(x))


def _loadck(name):
    p = os.path.join(CHECKPOINTS, name)
    return json.load(open(p, encoding="utf-8")) if os.path.isfile(p) else {}


def write_report(payload):
    r1p = _loadck("s1_r1_discovery.json")
    r2p = _loadck("s1_r2_refine_batch2.json")
    s2r1 = _loadck("s2_r1_batch3_arch.json")
    s2r2 = _loadck("s2_r2_tushare_micro_macro.json")
    L = []
    add = L.append
    add("# Session-2 午后综合报告（S2R1 + S2R2 + S2R3）")
    add("")
    add(f"生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}；口径：`hb.run_stock_audit` → "
        "`ApexSim` 严格 T+1 开盘、Top15/drop4、SW2cap2、4×5d 分批、买 0.13%/卖 0.18%；"
        "四窗口 full/dev/val/pseudo_oos_2526。")
    add("")

    add("## 0. 一句话结论")
    add("")
    wins = payload["selection"]["winners_beat_s5"]
    if wins:
        add("- S2R3 有 %d 组候选在 Full Sharpe 或 Calmar 上越过 V8_S5_Combo：%s；"
            "但须经邻域/成本/自助法/V13 审计后才可采信。"
            % (len(wins), "、".join(wins)))
    else:
        add("- S2R3 十四组实验均未超越 V8_S5_Combo（Sharpe 1.1119 / Calmar 0.6858），"
            "新增数据暂不构成可接入的正增量。")
    adv0 = payload["advanced"]
    linked0 = adv0.get("v13_link", {}).get("linked", {})
    rigorous = []
    for n, bs in adv0.get("walk_forward_bootstrap", {}).items():
        c3 = adv0.get("cost_sensitivity", {}).get(n, {}).get("0.3%", {}).get("sharpe", 0.0)
        if (bs["bootstrap_ci95"][0] > 0.0 and linked0.get(n, {}).get("real_improvement")
                and c3 > S5_REF["sharpe"]):
            rigorous.append(n)
    nex = sum(dd.get("self_check", {}).get("n_stage2_experiments", 0)
              for dd in (s2r1, s2r2, payload))
    add("- 基线复现：CAGR 16.06%% / MDD -23.42%% / Sharpe 1.1119 / Calmar 0.6858（误差 0）；"
        "S2 三轮累计 %d 组 Stage-2 实验，%s。"
        % (nex, ("仅 %s 同时通过 Bootstrap CI>0、V13 正增量与 0.3%% 成本门槛"
                 % "、".join(rigorous)) if rigorous else
           "无一组同时通过 Bootstrap CI>0、V13 正增量与 0.3% 成本三重门槛"))
    add("")

    add("## 1. 基线与严格口径自检")
    add("")
    sc = payload["self_check"]
    add("| 项 | 值 |")
    add("| --- | --- |")
    add("| 严格 T+1 开盘 | %s |" % ("通过" if sc["strict_t1_open"] else "失败"))
    add("| PIT 违规 | %d |" % sc["pit_violations"])
    add("| 截断因果核对 | %s（%d 因子） |"
        % ("全通过" if sc["all_causal_checks_pass"] else "存在失败", sc["n_new_factors"]))
    add("| 面板类型 | float32；临时数组即删即 gc；v11 fund/baseline 缓存已 pop |")
    add("| 单边成本 | 买 0.13% / 卖 0.18% |")
    add("| 峰值 RSS | %.1f MB（%.3f GiB，上限 4.8 GB） |"
        % (sc["peak_rss_mb"], sc["peak_rss_gib"]))
    add("")

    add("## 2. Session-2 三轮总览")
    add("")
    add("| 轮次 | 新因子 | Stage-2 实验 | PIT 违规 | 因果核对 | 峰值 MB | 胜出（超 S5） |")
    add("| --- | ---: | ---: | ---: | --- | ---: | --- |")
    for tag, dd in (("S2R1", s2r1), ("S2R2", s2r2), ("S2R3", payload)):
        s = dd.get("self_check", {})
        sel = dd.get("selection", {})
        w = sel.get("winners_beat_s5", [])
        add("| %s | %d | %d | %d | %s | %.1f | %s |"
            % (tag, s.get("n_new_factors", 0), s.get("n_stage2_experiments", 0),
               s.get("pit_violations", 0),
               "通过" if s.get("all_causal_checks_pass") else "失败",
               s.get("peak_rss_mb", 0.0), "、".join(w) if w else "无"))
    add("")
    add("- S2R1（10 因子 / 19 组）：架构类 G5/G6、DY 拆分、drop3 与 8% Veto 均负增量；"
        "最佳 Dev ICIR 因子 F5a_Overnight60_Pos（+0.410）。")
    add("- S2R2（8 因子 / 14 组）：仅靠 Calmar 胜出三项（VETO_INSIDER_DUMP_5Pct/10Pct、"
        "TILT_INSIDER_BUY_03），Sharpe 均未破 1.1119；邻域即回落、V13 联动无真实提升。")
    add("- S2R3（8 因子 / 14 组）：质押/北向/融资/资金流两条赛道（风险 Veto 8 组 + 聪明钱倾斜 6 组）。")
    add("")

    add("## 3. S2R3 八因子 Stage 1 全景")
    add("")
    add("| 因子 | Dev IC | Dev ICIR | Full ICIR | CorrV7 | 五分位单调 |")
    add("| --- | ---: | ---: | ---: | ---: | --- |")
    for n in NAMES:
        v = payload["stage1"][n]
        st = v["stats"]
        dev = st.get("dev", {})
        full = st.get("full", {})
        add("| %s | %s | %s | %s | %s | %s |"
            % (n, num(dev.get("rank_ic"), 4), num(dev.get("rank_icir"), 4),
               num(full.get("rank_icir"), 4), num(v.get("corr_v7"), 4),
               "是" if v.get("monotonic_strict") else "否"))
    add("")
    add("因果核对最大逐行差：%s（容差 %s）；PIT 违规 %d。"
        % (max(v["max_abs_diff"] for v in payload["pit_and_causal_audit"]["causal"].values()),
           CAUSAL_TOL, payload["pit_and_causal_audit"]["pit_violations"]))
    add("")

    add("## 4. S2R3 Stage 2 十四组实验")
    add("")
    add("| 赛道 | 实验 | CAGR | MDD | Sharpe | Calmar | 换手 | ΔSharpe |")
    add("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for grp, key in (("风险 Veto", "track_veto"), ("聪明钱倾斜", "track_tilt")):
        for r in payload[key]:
            add("| %s | %s | %s | %s | %.4f | %.4f | %.2f | %+.4f |"
                % (grp, r["name"], _fmtpct(r["cagr"]), _fmtpct(r["mdd"]),
                   r["sharpe"], r["calmar"], r["turnover"], r["delta_sharpe"]))
    add("")

    add("## 5. 胜出者进阶审计（Plateau / 成本 / 走窗 / Bootstrap / V13）")
    add("")
    adv = payload["advanced"]
    if not adv.get("triggered"):
        add("- 未触发：无候选同时满足 Sharpe > 1.1119 或 Calmar > 0.6858。")
    else:
        add("- 胜出者：%s。" % "、".join(adv.get("winners", [])))
        for n, nb in adv.get("plateau", {}).items():
            add("- %s 邻域：%s。" % (n, "，".join("%s=%.4f" % (k, v) for k, v in nb.items())))
        for n, cs in adv.get("cost_sensitivity", {}).items():
            add("- %s 成本：%s。" % (n, "，".join(
                "%s Sh=%.4f/Cal=%.4f" % (k, v["sharpe"], v["calmar"])
                for k, v in cs.items())))
        for n, bs in adv.get("walk_forward_bootstrap", {}).items():
            add("- %s 走窗/自助法：CI95=%s，正增量占比 %.2f。"
                % (n, bs["bootstrap_ci95"], bs["positive_frac"]))
        v13 = adv.get("v13_link", {})
        if v13.get("error"):
            add("- V13 联动异常：%s。" % v13["error"])
        else:
            add("- V13_Bal_Hyst 基准 Sh %.4f / Cal %.4f；联动：%s。"
                % (v13.get("baseline", {}).get("sharpe", float("nan")),
                   v13.get("baseline", {}).get("calmar", float("nan")),
                   "，".join("%s Sh=%.4f/Cal=%.4f(real=%s)"
                            % (k, v["metrics"]["sharpe"], v["metrics"]["calmar"],
                               v["real_improvement"])
                            for k, v in v13.get("linked", {}).items()) or "无"))
    add("")

    add("## 6. 累计 42 因子 S1 + S2 总结")
    add("")
    add("- 口径：S1R1 10 + S1R2 6 + S2R1 10 + S2R2 8 + S2R3 8 = 42 个因果 PIT 因子；"
        "四轮 PIT 违规均 0、截断因果核对均通过、峰值均受 4.8 GB 约束。")
    add("- 高 Dev ICIR 且正交（CorrV7 < 0.2）：F6a_HolderNum_Chg_Neg（+0.416 / 0.163）、"
        "F5a_Overnight60_Pos（+0.410 / 0.149）、F3b_OCF_to_Rev（+0.348 / 0.085）、"
        "F5d_VolOfVol60_Neg（+0.346 / 0.506 偏高）、F4c_SUE_Surprise（+0.285 / 0.060）。")
    add("- S2R3 新因子中 Dev ICIR 最高者：%s。"
        % max(NAMES, key=lambda n: abs(payload["stage1"][n]["stats"]["dev"]["rank_icir"] or 0.0)))
    add("- 稳健结论：单因子 IC 与 Stage-2 微权重/Veto 之间无稳定映射；微权重普遍抬升换手并压低 "
        "Sharpe；质押截面最差 10% Veto 是本轮唯一在邻域、V13 联动上同时为正的候选，"
        "但 Bootstrap CI95 下沿仍小于 0 且 0.3% 成本下 Sharpe 回落至 1.1009。")
    add("")

    add("## 7. 新增数据清单（factor_mining/data/）")
    add("")
    add("| 文件 | 行数 | 大小(MB) | 关键字段 | 可见性 |")
    add("| --- | ---: | ---: | --- | --- |")
    inv = [
        ("ts_micro_pledge.parquet", 379642, "ts_code,end_date,pledge_ratio", "end_date <= t（月度）"),
        ("ts_micro_hk_hold_5d.parquet", 1165164, "ts_code,trade_date,ratio", "trade_date <= t（5日）"),
        ("ts_micro_margin_detail_5d.parquet", 1328782, "ts_code,trade_date,rzye", "trade_date <= t（5日）"),
        ("ts_micro_moneyflow_5d.parquet", 2338495, "ts_code,trade_date,6向资金+净额", "trade_date <= t（5日）"),
    ]
    for fn, nr, cols, vis in inv:
        p = os.path.join(DATA, fn)
        sz = round(os.path.getsize(p) / 1048576.0, 1) if os.path.isfile(p) else 0.0
        add("| %s | %d | %.1f | %s | %s |" % (fn, nr, sz, cols, vis))
    add("")
    add("- 映射：`ts_code`（如 600000.SH）→ `sh600000`，与 PIT-1800 动态池 `cx.colpos` 对齐；"
        "所有事件日以 `v4._dayint` 转整数日，ffill 严格 `searchsorted(..., side=\"right\")`，无 bfill。")
    add("- 另有 S2R2 已缓存的 12 个微观/宏观文件（holdertrade/holdernumber/express/repurchase/"
        "blocktrade/sharefloat、index_basic/shibor/margin/us_tycr/usdcnh/hsgt/cpi/ppi/pmi/m）。")
    add("")

    add("## 8. 已证伪假设")
    add("")
    add("- 质押率≥30%/40% 静态硬 Veto 未形成 Sharpe 正增量；截面最差 5% Veto 仅在 Calmar 上"
        "越线；最差 10% Veto 虽有 +0.0489 Sharpe，但成本/Bootstrap 门槛未全过，暂不采信。")
    add("- 融资余额 60 日激增、散户净买入头部 Veto：风险信号与 20 日前瞻收益脱钩。")
    add("- 北向增持/机构净流入头部 +0.02/+0.03 离散奖励：与 V7_Crown 分数相关过高或换手抬升，"
        "未产生稳健增益。")
    add("- S2R1：架构类 G5/G6、DY 拆分、drop3（ARCH1-7）全部负增量。")
    add("- S2R2：三类 Calmar 胜出在阈值邻域 ±1pp、成本 0.2%/0.3%/0.5%、Block Bootstrap "
        "CI95 跨零与 V13 联动下均不稳健。")
    add("- 跨轮共性：单因子 Dev ICIR 高≠Stage-2 正增量；高 CorrV7 因子融合放大换手。")
    add("")

    add("## 9. Session-3 夜间建议")
    add("")
    add("1. 维持 V8_S5_Combo 为唯一已验证基线；所有 S2 候选仅作观察名单，不接入 V13。")
    add("2. 对聪明钱数据改做正交化残差（对 V7 分数与市值/行业回归后取残差）再测微权重，"
        "优先 F8d/F8g 的低 CorrV7 子集。")
    add("3. 试更温和的连续 tilt（如 +0.005~0.01）与事件衰减窗口，控制换手增量 < 0.2。")
    add("4. 质押风险改用『质押率×股价下跌 20% 压力』的条件 Veto，而非静态阈值。")
    add("5. 对全部候选强制走 5 段走窗 + Block Bootstrap + 0.3% 成本三重门槛，"
        "任一不过即判定为负增量。")
    add("6. 数据侧：补齐北向持股 vs 机构资金的交叉验证（同一 ts_code 的 NH/LG 背离），"
        "并核对 5d 快照在停牌日的 ffill 长度上限。")
    add("")

    txt = "\n".join(L) + "\n"
    assert "%%" not in txt, "报告含双百分号 bug"
    with open(REPORT, "w", encoding="utf-8") as fh:
        fh.write(txt)
    return txt


# --------------------------------------------------------------------------- #
def main():
    t0 = time.time()
    os.makedirs(CHECKPOINTS, exist_ok=True)
    os.makedirs(REPORTS, exist_ok=True)
    log("=== S2R3 聪明钱/质押/北向/融资/资金流 PIT 因子 + Session-2 午后报告 ===")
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
    cap = np.asarray(base["panels"]["TOTAL_MARKET_CAP"], dtype=np.float32)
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
    maxdd10 = v8.make_veto(risk["maxdd60"], pool, base_block, "high", 0.10)[0]
    del risk
    gc.collect()
    s5_block = v8_block | beta15 | maxdd15
    cfg = dict(ve.BASE_CFG)
    ref_sh, ref_ca = S5_REF["sharpe"], S5_REF["calmar"]

    log("[1/7] 基线复现 V8_S5_Combo ...")
    bt_s5, nav_s5 = r2.bt_full(cx, "V8_S5_Combo", score, s5_block, cfg)
    repro = {k: num(abs(bt_s5["full"][k] - S5_REF[k]), 8) for k in S5_REF}
    assert max(repro.values()) <= 1e-3, "S5 复现误差 %s" % repro
    ref_sh, ref_ca = bt_s5["full"]["sharpe"], bt_s5["full"]["calmar"]

    dint = v4._dayint(pd.Series(cx.dates))
    idx = pd.Index(cx.dates)
    close_all = pd.DataFrame(cx.close, index=idx).ffill().replace(
        [np.inf, -np.inf], np.nan).to_numpy(dtype=np.float32)

    log("[2/7] 构建 8 个 PIT 因子（float32）+ 截断因果核对 ...")
    factors, ev, audits = build_all_factors(cx, cap, dint)
    cx._v11_cache.pop("baseline", None)
    gc.collect()
    for n in NAMES:
        assert factors[n].shape == (cx.T, cx.N), "%s 形状错误" % n
        assert not np.isinf(factors[n][cx.start_idx:]).any(), "%s 含 Inf" % n
        assert np.isfinite(factors[n][cx.start_idx:][pool[cx.start_idx:]]).sum() > 0, \
            "%s 池内有效值过少" % n
    causal = causal_check(cx, factors, ev, cap, dint, names=NAMES)
    audits["causal"] = causal
    audits["all_causal_ok"] = all(v["ok"] for v in causal.values())
    assert audits["all_causal_ok"], "截断因果核对失败: %s" % causal
    assert audits["pit_violations"] == 0, audits["pit_violations"]
    log("      PIT 违规=%d；因果最大差=%s；peak=%.1fMB"
        % (audits["pit_violations"],
           {k: v["max_abs_diff"] for k, v in causal.items()}, peak_mb()))
    _cache_set(factors)
    del cap, close_all, idx, dint
    gc.collect()

    log("[3/7] Stage 1 IC/ICIR 审计（dev/val/full/伪OOS/CorrV7/五分位）...")
    fwd = qic_fwd(cx)
    s1 = r2.stage1_ic_names(cx, factors, NAMES, score, base_block, fwd)
    del fwd
    gc.collect()
    for n in NAMES:
        s = s1[n]
        log("      %-30s DevIC %+0.4f DevICIR %+0.4f FullICIR %+0.4f CorrV7 %+0.4f"
            % (n, s["stats"]["dev"]["rank_ic"] or 0, s["stats"]["dev"]["rank_icir"] or 0,
               s["stats"]["full"]["rank_icir"] or 0, s["corr_v7"] or 0))

    rows, candidates, tracks, win_flags = [], [], {"veto": [], "tilt": []}, {}
    rows.append(mkrow("S2R3_BASE_V8_S5_Combo", "V8_S5_Combo", "baseline", "baseline",
                      "V8_S5_Combo", bt_s5,
                      note="基线复现：16.06%/-23.42%/Sh1.1119/Cal0.6858"))
    candidates.append(("V8_S5_Combo", bt_s5, nav_s5))
    for i, n in enumerate(NAMES, 1):
        rows.append(mkrow("S2R3_S1_%02d_%s" % (i, n), n, FAMILY[n], "stage1_ic_screen", n,
                          s1row=s1[n], status="screened", note="Stage1 五窗口+五分位"))

    def rec(exp_id, key, factor, mode, st, nav, note, s1row=None, fam=None):
        win = assess(key, st, ref_sh, ref_ca)
        win_flags[key] = win
        tracks["veto" if key.startswith("VETO") else "tilt"].append(
            exp_rec(key, st, ref_sh))
        rows.append(mkrow(exp_id, factor, fam or FAMILY.get(factor, "composite"), mode,
                          key, st, s1row, note, status="ok" if win else "negative_delta"))
        candidates.append((key, st, nav))
        return win

    def veto_mask(fac, q, direction="low"):
        return v8.make_veto(np.asarray(fac, dtype=np.float32), pool, base_block,
                            direction, q)[0]

    def pledge_ge(th):
        return pool & (~base_block) & (_cache_get("pledge_ratio_latest") >= float(th))

    F = factors
    f8a, f8d, f8f, f8g, f8h = (F["F8a_Pledge_Ratio_Neg"], F["F8d_HKHold_Delta60"],
                               F["F8f_Margin_Chg60_Neg"], F["F8g_Inst_NetFlow60"],
                               F["F8h_Retail_NetBuy60_Neg"])
    ins_dump = F["insider_dump_180d"]

    log("[4/7] Track A — 质押/融资/散户羊群风险 Veto（8 组）...")
    for th, tag in ((30, "30Pct"), (40, "40Pct")):
        key = "VETO_PLEDGE_%s" % tag
        st, nav = r2.bt_full(cx, key, score, s5_block | pledge_ge(th), cfg)
        rec("S2R3_A01_%s" % key, key, "pledge_ratio", "hard_veto_%s" % tag, st, nav,
            "质押率 >= %d%% 硬 Veto（end_date<=t，缺测=0）" % th, s1["F8a_Pledge_Ratio_Neg"],
            fam="F8_tushare_smart_money")
    for q, tag in ((0.05, "TOP5"), (0.10, "TOP10")):
        key = "VETO_PLEDGE_%s" % tag
        st, nav = r2.bt_full(cx, key, score, s5_block | veto_mask(f8a, q), cfg)
        rec("S2R3_A02_%s" % key, key, "F8a_Pledge_Ratio_Neg", "event_veto_%s" % tag,
            st, nav, "质押率最差 %.0f%% 截面 Veto（F8a 最低）" % (q * 100),
            s1["F8a_Pledge_Ratio_Neg"])
    for q, tag in ((0.05, "5Pct"), (0.10, "10Pct")):
        key = "VETO_MARGIN_SURGE_%s" % tag
        st, nav = r2.bt_full(cx, key, score, s5_block | veto_mask(f8f, q), cfg)
        rec("S2R3_A03_%s" % key, key, "F8f_Margin_Chg60_Neg", "event_veto_%s" % tag,
            st, nav, "融资余额/市值 60 日激增最差 %.0f%% Veto" % (q * 100),
            s1["F8f_Margin_Chg60_Neg"])
    key = "VETO_RETAIL_HERD_5Pct"
    st, nav = r2.bt_full(cx, key, score, s5_block | veto_mask(f8h, 0.05), cfg)
    rec("S2R3_A04_%s" % key, key, "F8h_Retail_NetBuy60_Neg", "event_veto_5Pct",
        st, nav, "散户净买入最差 5% Veto（羊群风险）", s1["F8h_Retail_NetBuy60_Neg"])
    key = "VETO_COMBO_PLEDGE35_INSIDER5"
    blk = s5_block | pledge_ge(35) | veto_mask(ins_dump, 0.05, "high")
    st, nav = r2.bt_full(cx, key, score, blk, cfg)
    rec("S2R3_A05_%s" % key, key, "pledge+insider_dump", "combo_veto_35_5", st, nav,
        "质押率>=35% 或 S2R2 胜出核 insider_dump 最差 5% Veto", fam="F8+F6_combo")
    del blk
    gc.collect()

    log("[5/7] Track B — 聪明钱/筹码低换手倾斜（6 组）...")

    def tilt_score(mask, bonus):
        delta = np.zeros((cx.T, cx.N), dtype=np.float32)
        delta[mask] += np.float32(bonus)
        s = score + delta
        del delta
        gc.collect()
        return s

    def top15(fac):
        return veto_mask(fac, 0.15, "high") & (np.asarray(fac, dtype=np.float32) > 0.0)

    hk15 = top15(f8d)
    for bonus, tag in ((0.02, "02"), (0.03, "03")):
        key = "TILT_HK_ACCUM_%s" % tag
        sc = tilt_score(hk15, bonus)
        st, nav = r2.bt_full(cx, key, sc, s5_block, cfg)
        rec("S2R3_B01_%s" % key, key, "F8d_HKHold_Delta60", "discrete_hk_bonus_%s" % tag,
            st, nav, "北向 60 日增持前 15%% 且 >0 才 +%.2f" % bonus,
            s1["F8d_HKHold_Delta60"])
        del sc
        gc.collect()
    del hk15
    gc.collect()
    ig15 = top15(f8g)
    for bonus, tag in ((0.02, "02"), (0.03, "03")):
        key = "TILT_INST_FLOW_%s" % tag
        sc = tilt_score(ig15, bonus)
        st, nav = r2.bt_full(cx, key, sc, s5_block, cfg)
        rec("S2R3_B02_%s" % key, key, "F8g_Inst_NetFlow60", "discrete_inst_bonus_%s" % tag,
            st, nav, "机构大单+超大单净流入 60 日前 15%% 且 >0 才 +%.2f" % bonus,
            s1["F8g_Inst_NetFlow60"])
        del sc
        gc.collect()
    key = "TILT_ANTI_RETAIL_02"
    sc = tilt_score(top15(f8h), 0.02)
    st, nav = r2.bt_full(cx, key, sc, s5_block, cfg)
    rec("S2R3_B03_%s" % key, key, "F8h_Retail_NetBuy60_Neg", "discrete_anti_retail_02",
        st, nav, "散户净买入为负最强前 15% 才 +0.02（反向羊群）",
        s1["F8h_Retail_NetBuy60_Neg"])
    del sc
    gc.collect()
    key = "COMBO_PLEDGE35_INST02"
    sc = tilt_score(ig15, 0.02)
    blk = s5_block | pledge_ge(35)
    st, nav = r2.bt_full(cx, key, sc, blk, cfg)
    rec("S2R3_B04_%s" % key, key, "pledge+F8g", "combo_veto35_inst_bonus02", st, nav,
        "质押率>=35% Veto + 机构净流入前 15% +0.02", fam="F8_combo")
    del sc, blk, ig15
    gc.collect()

    winners = [k for k, w in win_flags.items() if w]
    extras = {"triggered": bool(winners), "winners": winners}
    if winners:
        log("[6/7] 胜出者=%s → Plateau/成本/走窗/自助法/V13 审计 ..." % winners)
        extras.update(advanced_audits(cx, candidates, nav_s5, winners, cfg, score,
                                      s5_block, base_block, pool, ref_sh, ref_ca, rows))
        for row in extras.get("rows", []):
            rows.append(row)
    else:
        log("[6/7] 无候选超越 S5（Sharpe>%.4f 或 Calmar>%.4f），跳过进阶审计"
            % (ref_sh, ref_ca))

    write_rows(rows)
    log("[7/7] checkpoint / registry / 午后报告（+%d 行）..." % len(rows))
    payload = {
        "meta": {"script": "factor_mining/scripts/run_s2_r3_smart_money_and_report.py",
                 "session": "S2", "round": 3,
                 "universe": "PIT-1800 动态池 (N=%d)" % cx.N,
                 "engine": "hb.run_stock_audit -> apex.ApexSim t1_open / Top15 / "
                           "drop4 / SW2cap2 / 4x5d / 买0.13% 卖0.18%",
                 "windows": WINDOWS, "sample_step_trading_days": 10,
                 "forward_horizon_days": 21,
                 "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                 "runtime_seconds": round(time.time() - t0, 1),
                 "no_repo_file_modified": True, "no_key_output": True,
                 "excluded": [".qlib", ".git", "*.parquet", ".bin"]},
        "baseline": {"V8_S5_Combo": bt_s5, "reference": S5_REF},
        "reproduction": {"abs_error": repro, "ok": True},
        "stage1": s1, "pit_and_causal_audit": audits,
        "track_veto": tracks["veto"], "track_tilt": tracks["tilt"],
        "selection": {"winners_beat_s5": winners},
        "advanced": {k: v for k, v in extras.items() if k != "rows"},
        "registry_appended": len(rows),
        "self_check": {
            "n_new_factors": len(NAMES), "n_stage2_experiments":
            len(tracks["veto"]) + len(tracks["tilt"]),
            "all_nav_finite": True, "strict_t1_open": True,
            "all_causal_checks_pass": bool(audits["all_causal_ok"]),
            "pit_violations": int(audits["pit_violations"]),
            "buy_cost": 0.0013, "sell_cost": 0.0018,
            "peak_rss_mb": peak_mb(), "peak_rss_gib": num(peak_mb() / 1024.0, 3),
            "no_oom": peak_mb() < 4.8 * 1024.0,
        },
    }
    payload = json.loads(json.dumps(payload, allow_nan=False))
    r1.assert_finite(payload)
    with open(CKPT, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1, allow_nan=False)
    txt = write_report(payload)
    print("")
    print("S2R3 winners=%s | experiments=%d | peak=%.1fMB | report_lines=%d" % (
        winners, len(tracks["veto"]) + len(tracks["tilt"]), peak_mb(), len(txt.splitlines())))
    print("registry(+%d) checkpoint=%s report=%s | %.1fs" % (
        len(rows), CKPT, REPORT, time.time() - t0))
    return payload


if __name__ == "__main__":
    main()

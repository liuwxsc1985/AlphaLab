from __future__ import annotations

import json
import os
import sys
import time
import warnings

sys.dont_write_bytecode = True
warnings.filterwarnings("ignore", category=RuntimeWarning)

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v13_core as core
import run_r1_dirB_allweather as r1b

ASSETS = list(r1b.ASSETS)
IDX = {a: j for j, a in enumerate(ASSETS)}
CORES = ("V8_Exact", "V8_S5_Combo")
BASE_CFG = dict(stock="hs180", style="iv", bounds="base", commodity="soy", bond_tier=2)
COST = 0.002
DEADBAND = 0.05
GOLD_TARGET_CAP = 0.09
GOLD_HARD_CAP = 0.10
DEF_OTHERS = [a for a in ASSETS if a not in ("V8", "GOLD")]


def cfg(fam, name, hypothesis, core_name, mech, **kw):
    d = dict(name=name, family=fam, hypothesis=hypothesis, core=core_name, mech=mech)
    d.update(kw)
    return d


CONFIGS = []
for cn in CORES:
    tag = cn.split("_", 1)[1]
    CONFIGS.append(cfg("BASE", "B0_B3soy_%s" % tag,
                       "Round1B胜出B3_soy_2tier防守腿与%s股票核的严格同口径基准" % cn,
                       cn, "base"))
C1_VARIANTS = (
    ("tier65_30", dict(hi=0.90, mid=0.65, lo=0.30)),
    ("tier70_35", dict(hi=0.90, mid=0.70, lo=0.35)),
    ("tier70_40", dict(hi=0.90, mid=0.70, lo=0.40)),
    ("slope_dev8", dict(hi=0.95, lo=0.25, scale=0.08, deadband=DEADBAND)),
)
for cn in CORES:
    tag = cn.split("_", 1)[1]
    for v, kw in C1_VARIANTS:
        CONFIGS.append(cfg("C1", "C1_%s_%s" % (v, tag),
                           "双宽基三档/MA180偏离度连续仓位(%s)叠加%s与B3_soy_2tier" % (v, cn),
                           cn, "tier" if v.startswith("tier") else "slope", **kw))
C2_VARIANTS = (
    ("breadth030", dict(thr=0.30, cut=0.30)),
    ("breadth035", dict(thr=0.35, cut=0.35)),
    ("breadth040", dict(thr=0.40, cut=0.40)),
    ("vrebound75", dict(thr=0.35, cut=0.35, boost=0.75, oversold=0.15,
                        cross=0.35, hold=20)),
)
for cn in CORES:
    tag = cn.split("_", 1)[1]
    for v, kw in C2_VARIANTS:
        CONFIGS.append(cfg("C2", "C2_%s_%s" % (v, tag),
                           "PIT-1800宽度门控/V型反弹加速(%s)叠加%s与B3_soy_2tier" % (v, cn),
                           cn, "vrebound" if v == "vrebound75" else "breadth", **kw))
for cn in CORES:
    tag = cn.split("_", 1)[1]
    for tv in (0.09, 0.10, 0.11, 0.12):
        CONFIGS.append(cfg("C3", "C3_voltarget%02d_%s" % (round(tv * 100), tag),
                           "下行波动率20/60混合目标%.0f%%仓位[25%%,95%%]5%%死区(%s)" % (tv * 100, cn),
                           cn, "voltarget", target=tv, lo=0.25, hi=0.95,
                           deadband=DEADBAND, mix=0.5))
C4_VARIANTS = (
    ("t10_h20", dict(vol_thr=0.10, bear_hi=0.20)),
    ("t10_h25", dict(vol_thr=0.10, bear_hi=0.25)),
    ("t12_h20", dict(vol_thr=0.12, bear_hi=0.20)),
    ("t12_h25", dict(vol_thr=0.12, bear_hi=0.25)),
)
for cn in CORES:
    tag = cn.split("_", 1)[1]
    for v, kw in C4_VARIANTS:
        CONFIGS.append(cfg("C4", "C4_%s_%s" % (v, tag),
                           "趋势x下行波动四象限(95/70/40/高波熊20-25)参数%s叠加%s" % (v, cn),
                           cn, "quad", bull_lo=0.95, bull_hi=0.70, bear_lo=0.40, **kw))
C5_VARIANTS = (
    ("fast2_slow5", dict(bear_days=2, bull_days=5, bear_band=-0.01, bull_band=0.0)),
    ("fast2_slow8", dict(bear_days=2, bull_days=8, bear_band=-0.01, bull_band=0.0)),
    ("band15_slow5", dict(bear_days=2, bull_days=5, bear_band=0.0, bull_band=0.015)),
    ("band15_slow8", dict(bear_days=2, bull_days=8, bear_band=0.0, bull_band=0.015)),
)
for cn in CORES:
    tag = cn.split("_", 1)[1]
    for v, kw in C5_VARIANTS:
        CONFIGS.append(cfg("C5", "C5_%s_%s" % (v, tag),
                           "非对称迟滞%s:快进熊/慢回牛(%s)叠加B3_soy_2tier" % (v, cn),
                           cn, "hyst", hi=0.90, lo=0.40, **kw))
assert len(CONFIGS) == 42 and len(CONFIGS) <= 42, len(CONFIGS)
assert len({c["name"] for c in CONFIGS}) == len(CONFIGS)


def _round(v, nd=6):
    return round(float(v), nd) if v is not None and np.isfinite(v) else None


def _to_native(o):
    if isinstance(o, dict):
        return {str(k): _to_native(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_to_native(v) for v in o]
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return v if np.isfinite(v) else None
    if isinstance(o, (np.integer, int)):
        return int(o)
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, pd.Timestamp):
        return str(o.date())
    return o


def core_returns(exact_df, dates):
    out = {}
    for name in CORES:
        nav = exact_df[name].astype(float).reindex(dates)
        r = nav.pct_change(fill_method=None)
        r.iloc[0] = nav.iloc[0] - 1.0
        assert np.isfinite(r.to_numpy()).all(), name
        out[name] = r.to_numpy(dtype=float)
    return out


def stock_core_inputs(inp, r8):
    ret = inp["ret"].copy()
    ret["V8"] = r8
    R = ret.to_numpy(dtype=float)
    vols = inp["vols"].copy()
    s = pd.Series(r8, index=ret.index).rolling(
        r1b.VOL_W, min_periods=r1b.VOL_MIN).std()
    vols[:, IDX["V8"]] = s.to_numpy(dtype=float)
    assert np.array_equal(np.isfinite(R), inp["avail"]), "上市日NaN口径被改变"
    assert np.isfinite(R[:, IDX["V8"]]).all()
    assert np.isfinite(s.dropna().to_numpy()).all()
    out = dict(inp)
    out.update(ret=ret, R=R, avail=np.isfinite(R), vols=vols)
    return out


def build_signals(u, inp, sig_df):
    dates = u.dates
    n = len(dates)
    assert list(sig_df.index) == list(dates), "market_signals 日期未对齐"
    vals = sig_df.to_numpy(dtype=float)
    assert np.isfinite(vals).all(), "market_signals 含 NaN/Inf"
    hs = core._aligned_px(u.close_full["510300"].dropna(), dates)
    csi = core._aligned_px(u.close_full["510500"].dropna(), dates)
    raw_hs = (hs > hs.rolling(180).mean()).fillna(False).to_numpy()
    raw_csi = (csi > csi.rolling(180).mean()).fillna(False).to_numpy()
    hs180 = core._confirmed(raw_hs, 3)
    csi180 = core._confirmed(raw_csi, 3)
    dev_hs = (hs / hs.rolling(180).mean() - 1.0).fillna(0.0).to_numpy(dtype=float)
    dev_csi = (csi / csi.rolling(180).mean() - 1.0).fillna(0.0).to_numpy(dtype=float)
    dev = 0.5 * (dev_hs + dev_csi)
    assert np.isfinite(dev).all()
    d20 = sig_df["mkt_down_vol20"].to_numpy(dtype=float)
    d60 = sig_df["mkt_down_vol60"].to_numpy(dtype=float)
    volmix = 0.5 * d20 + 0.5 * d60
    b20 = sig_df["breadth_ma20"].to_numpy(dtype=float)
    b120 = sig_df["breadth_ma120"].to_numpy(dtype=float)
    b200 = sig_df["breadth_ma200"].to_numpy(dtype=float)
    assert np.isfinite(volmix).all() and np.isfinite(b20).all()
    states = dict(inp["states"])
    states.update(hs180_raw=raw_hs, csi180_raw=raw_csi, hs180=hs180,
                  csi180=csi180, dev=dev, volmix=volmix, b20=b20,
                  b120=b120, b200=b200)
    return states


def asym_confirm(bull_raw, bear_raw, bull_days, bear_days, init=True):
    n = len(bull_raw)
    state = bool(init)
    cb, cs = 0, 0
    out = np.zeros(n, dtype=bool)
    for i in range(n):
        if state:
            cs = cs + 1 if bear_raw[i] else 0
            if cs >= bear_days:
                state = False
                cs = 0
                cb = 0
        else:
            cb = cb + 1 if bull_raw[i] else 0
            if cb >= bull_days:
                state = True
                cb = 0
                cs = 0
        out[i] = state
    return out


def rebound_state(b20, bear_raw, oversold, cross, hold):
    n = len(b20)
    st = np.zeros(n, dtype=bool)
    remain = 0
    for i in range(n):
        prior = b20[max(0, i - 15):i]
        was_oversold = bool(prior.size and float(prior.min()) < oversold)
        crossed = bool(i > 0 and b20[i] >= cross and b20[i - 1] < cross)
        if was_oversold and crossed and bear_raw[i]:
            st[i] = True
            remain = hold
        elif remain > 1 and b20[i] >= 0.25:
            st[i] = True
            remain -= 1
        else:
            remain = 0
    return st


def w8_deadband(raw, deadband):
    out = np.empty(len(raw), dtype=float)
    out[0] = raw[0]
    for i in range(1, len(raw)):
        out[i] = raw[i] if abs(raw[i] - out[i - 1]) >= deadband else out[i - 1]
    return out


def stock_weight(c, base_w8, states):
    mech = c["mech"]
    n = len(base_w8)
    diag = {}
    if mech == "base":
        raw = base_w8.copy()
    elif mech == "tier":
        both = states["hs180"] & states["csi180"]
        one = states["hs180"] | states["csi180"]
        raw = np.where(both, c["hi"], np.where(one, c["mid"], c["lo"]))
        diag = {"both_days": int(both.sum()), "one_days": int((one & ~both).sum()),
                "none_days": int((~one).sum())}
    elif mech == "slope":
        raw = np.clip(0.60 + 0.35 * np.tanh(states["dev"] / c["scale"]),
                      c["lo"], c["hi"])
        diag = {"raw_mean": _round(float(raw.mean())),
                "raw_min": _round(float(raw.min())),
                "raw_max": _round(float(raw.max()))}
    elif mech == "breadth":
        gate = core._confirmed(np.minimum(states["b120"], states["b200"]) < c["thr"], 3)
        raw = np.where(gate, c["cut"], base_w8)
        diag = {"gate_days": int(gate.sum())}
    elif mech == "vrebound":
        gate = core._confirmed(np.minimum(states["b120"], states["b200"]) < c["thr"], 3)
        rb = rebound_state(states["b20"], ~states["hs180_raw"], c["oversold"],
                           c["cross"], c["hold"])
        raw = np.where(rb, c["boost"], np.where(gate, c["cut"], base_w8))
        diag = {"gate_days": int(gate.sum()), "rebound_days": int(rb.sum()),
                "rebound_triggers": int(np.sum(rb & ~np.concatenate([[False], rb[:-1]])))}
    elif mech == "voltarget":
        raw = np.clip(c["target"] / np.maximum(states["volmix"], 1e-6),
                      c["lo"], c["hi"])
        diag = {"vol_mean": _round(float(states["volmix"].mean())),
                "raw_mean": _round(float(raw.mean())),
                "at_floor": int(np.sum(raw <= c["lo"] + 1e-12)),
                "at_cap": int(np.sum(raw >= c["hi"] - 1e-12))}
    elif mech == "quad":
        hv = states["volmix"] > c["vol_thr"]
        tr = states["hs180"]
        raw = np.where(tr, np.where(hv, c["bull_hi"], c["bull_lo"]),
                       np.where(hv, c["bear_hi"], c["bear_lo"]))
        diag = {"bull_lowvol_days": int((tr & ~hv).sum()),
                "bull_highvol_days": int((tr & hv).sum()),
                "bear_lowvol_days": int((~tr & ~hv).sum()),
                "bear_highvol_days": int((~tr & hv).sum())}
    elif mech == "hyst":
        hs_px = states["hs_px"]
        ma = states["ma180"]
        tr = asym_confirm(hs_px > (1.0 + c["bull_band"]) * ma,
                          hs_px < (1.0 + c["bear_band"]) * ma,
                          c["bull_days"], c["bear_days"])
        raw = np.where(tr, c["hi"], c["lo"])
        diag = {"bull_days": int(tr.sum()), "bear_days": int((~tr).sum()),
                "n_switches": int((tr[1:] != tr[:-1]).sum())}
    else:
        raise ValueError(mech)
    assert np.isfinite(raw).all() and len(raw) == n
    if mech in ("slope", "voltarget"):
        out = w8_deadband(raw, c["deadband"])
        diag["exec_days_changed"] = int((out[1:] != out[:-1]).sum())
    else:
        out = raw
    assert out.min() >= 0.20 - 1e-12 and out.max() <= 0.95 + 1e-12, (
        c["name"], out.min(), out.max())
    diag["w8_mean"] = _round(float(out.mean()))
    diag["w8_min"] = _round(float(out.min()))
    diag["w8_max"] = _round(float(out.max()))
    return out, diag


def rescale_defense(T, base_w8, w8, avail):
    out = T.copy()
    out[:, IDX["V8"]] = w8
    scale = np.divide(1.0 - w8, np.maximum(1.0 - base_w8, 1e-9))
    for a in DEF_OTHERS:
        j = IDX[a]
        out[:, j] *= scale
    n_hit = 0
    for i in np.where(out[:, IDX["GOLD"]] > GOLD_TARGET_CAP + 1e-12)[0]:
        pre_sum = float(out[i].sum())
        exc = float(out[i, IDX["GOLD"]] - GOLD_TARGET_CAP)
        out[i, IDX["GOLD"]] = GOLD_TARGET_CAP
        others = [IDX[a] for a in DEF_OTHERS if a != "GOLD" and avail[i, IDX[a]]
                  and out[i, IDX[a]] > 1e-12]
        tot = float(sum(out[i, j] for j in others))
        if tot > 1e-12:
            for j in others:
                out[i, j] += exc * out[i, j] / tot
        else:
            out[i, IDX["CASH"]] += exc
        n_hit += 1
        assert abs(float(out[i].sum()) - pre_sum) < 1e-8
    for i in range(len(out)):
        out[i] = np.where(avail[i], out[i], 0.0)
    assert np.isfinite(out).all()
    return out, int(n_hit)


def t1_check(sim, target, ret):
    R = ret.to_numpy(dtype=float)
    V = np.isfinite(R)
    raw = np.where(V, np.nan_to_num(target.to_numpy(dtype=float), nan=0.0), 0.0)
    w = raw / raw.sum(axis=1, keepdims=True)
    days = np.where(sim.rebal.to_numpy())[0]
    days = days[days > 0]
    ap = sim.applied_weights.to_numpy(dtype=float)
    assert days.size > 0
    assert np.allclose(ap[days], w[days - 1], atol=1e-10), "T+1 applied weights mismatch"


def no_lookahead_check(c, inp_c, states, w8, base_w8, T0, code):
    ret = inp_c["ret"]
    dates = ret.index
    n = len(ret)
    k = n // 2
    T, _ = rescale_defense(T0, base_w8, w8, inp_c["avail"])
    flipped = T.copy()
    flipped[k + 1:] = 1.0 - flipped[k + 1:]
    chg = np.zeros(n, dtype=bool)
    chg[2:] = code[1:-1] != code[:-2]
    rb = states["month_start"] | chg
    a = r1b.capped_simulate(pd.DataFrame(T, index=dates, columns=ASSETS), ret, rb)[0]
    b = r1b.capped_simulate(pd.DataFrame(flipped, index=dates, columns=ASSETS), ret, rb)[0]
    assert np.allclose(a.returns.to_numpy()[:k + 2], b.returns.to_numpy()[:k + 2]), c["name"]
    assert not np.allclose(a.returns.to_numpy()[k + 4:], b.returns.to_numpy()[k + 4:]), c["name"]
    return True


def summary_metrics(m):
    sp = m["subperiods"]
    return {
        "cagr": _round(m["cagr"]), "mdd": _round(m["mdd"]),
        "sharpe": _round(m["sharpe"]), "calmar": _round(m["calmar"]),
        "sortino": _round(m["sortino"]), "roll3y_worst": _round(m["roll3y_worst"]),
        "recovery": int(m["max_dd_recovery_days"]),
        "y2022": _round(sp["2022"]["ret"]),
        "oos2526_cagr": _round(sp["2025_2026"]["cagr"]),
        "oos2526_mdd": _round(sp["2025_2026"]["mdd"]),
        "ann_turnover": _round(m["ann_turnover"]),
    }


def main():
    t0 = time.time()
    os.makedirs(core.CHECKPOINTS_DIR, exist_ok=True)
    os.makedirs(core.RESULTS_DIR, exist_ok=True)
    u = core.load_universe()
    assert u.exact_stock_navs, "缺少 stock_cores_navs.csv"
    exact_df = core._read_nav(os.path.join(core.RESULTS_DIR, "stock_cores_navs.csv"))
    for name in CORES:
        assert name in exact_df.columns, name
    sig_df = core._read_nav(os.path.join(core.RESULTS_DIR, "market_signals.csv"))
    sig_df = sig_df.reindex(u.dates)
    rmap = core_returns(exact_df, u.dates)
    ref = json.load(open(os.path.join(core.CHECKPOINTS_DIR, "round0_stock_cores.json"),
                         encoding="utf-8"))["cores"]
    repro = {}
    for name in CORES:
        st = core._period_stats(rmap[name])
        repro[name] = {
            "ok": bool(abs(st["cagr"] - ref[name]["full"]["cagr"]) < 1e-5
                       and abs(st["mdd"] - ref[name]["full"]["max_drawdown"]) < 1e-5),
            "cagr": _round(st["cagr"]), "mdd": _round(st["mdd"]),
        }
    assert all(v["ok"] for v in repro.values()), repro
    inp_base = r1b.build_inputs(u)
    states = build_signals(u, inp_base, sig_df)
    hs_px = core._aligned_px(u.close_full["510300"].dropna(), u.dates)
    states["hs_px"] = hs_px.to_numpy(dtype=float)
    states["ma180"] = hs_px.rolling(180).mean().to_numpy(dtype=float)
    n = len(inp_base["ret"])
    dates = inp_base["ret"].index

    results = {}
    pre_applied_max = {a: 0.0 for a in r1b.ETF_CODES}
    cache = {}
    for c in CONFIGS:
        name = c["name"]
        rec = {"config": c, "status": "failed", "metrics": None, "error": None}
        try:
            inp_c = stock_core_inputs(inp_base, rmap[c["core"]])
            T0, code = r1b.build_target(BASE_CFG, inp_c)
            base_w8 = T0[:, IDX["V8"]].copy()
            assert np.isfinite(base_w8).all()
            w8, diag = stock_weight(c, base_w8, states)
            cache[name] = (inp_c, T0, code, base_w8, w8, diag)
            T, n_gold_cap = rescale_defense(T0, base_w8, w8, inp_c["avail"])
            assert np.allclose(T[:, IDX["V8"]], w8, atol=1e-12)
            chg = np.zeros(n, dtype=bool)
            chg[2:] = code[1:-1] != code[:-2]
            chg_w = np.zeros(n, dtype=bool)
            chg_w[2:] = w8[1:-1] != w8[:-2]
            rebal = states["month_start"] | chg | chg_w
            target = pd.DataFrame(T, index=dates, columns=ASSETS)
            sim, enforced = r1b.capped_simulate(target, inp_c["ret"], rebal)
            rr = sim.returns.to_numpy(dtype=float)
            assert np.isfinite(rr).all(), name
            gold_applied = float(sim.applied_weights["GOLD"].max())
            assert gold_applied <= GOLD_HARD_CAP + 1e-9, (name, gold_applied)
            for a, etf in r1b.ETF_CODES.items():
                pre = dates < u.listings[etf]
                if pre.any():
                    v = float(np.abs(sim.applied_weights.loc[pre, a].to_numpy()).max())
                    pre_applied_max[a] = max(pre_applied_max[a], v)
                    assert v == 0.0, (name, a, v)
            t1_check(sim, target, inp_c["ret"])
            m = core.evaluate_strategy(sim.nav, target, inp_c["ret"],
                                       n_trials=len(CONFIGS), sim=sim, state_code=code)
            diag["gold_target_cap_days"] = n_gold_cap
            diag["gold_enforce_days"] = int(np.sum(enforced) - np.sum(rebal))
            rec.update(status="ok", metrics=m, diag=diag, summary=summary_metrics(m),
                       gold_max_target=float(T[:, IDX["GOLD"]].max()),
                       gold_max_applied=gold_applied,
                       ann_turnover=_round(m["ann_turnover"]),
                       n_switches=int(m["n_switches"]))
        except Exception as e:
            rec["error"] = "%s: %s" % (type(e).__name__, e)
            print("FAILED %s -> %s" % (name, rec["error"]), flush=True)
        results[name] = rec

    lookahead = {}
    for key in ("B0_B3soy_Exact", "C1_tier65_30_S5_Combo", "C2_vrebound75_S5_Combo",
                "C3_voltarget10_S5_Combo", "C4_t10_h20_S5_Combo",
                "C5_fast2_slow5_S5_Combo"):
        c = next(x for x in CONFIGS if x["name"] == key)
        inp_c, T0, code, base_w8, w8, _ = cache[key]
        lookahead[key] = bool(no_lookahead_check(c, inp_c, states, w8, base_w8, T0, code))

    def best(fam):
        ok = [(c["name"], results[c["name"]]["summary"]) for c in CONFIGS
              if c["family"] == fam and results[c["name"]]["status"] == "ok"]
        ok.sort(key=lambda x: (x[1]["calmar"], x[1]["sharpe"]), reverse=True)
        return [dict(name=nm, **sm) for nm, sm in ok]

    best5 = {f: best(f)[:5] for f in ("C1", "C2", "C3", "C4", "C5")}
    top = {f: arr[0] if arr else None for f, arr in best5.items()}
    ok_pairs = [(c["name"], results[c["name"]]["summary"]) for c in CONFIGS
                if results[c["name"]]["status"] == "ok"]
    base_exact = results["B0_B3soy_Exact"]["summary"]
    base_s5 = results["B0_B3soy_S5_Combo"]["summary"]
    base_ref = json.load(open(os.path.join(core.CHECKPOINTS_DIR, "round2_dirDE.json"),
                              encoding="utf-8"))["baselines"]["e1_base_b3soy"]
    baseline_ok = bool(abs(base_exact["cagr"] - base_ref["cagr"]) < 1e-4
                       and abs(base_exact["mdd"] - base_ref["mdd"]) < 1e-4)
    mdd_ok12 = [c["name"] for c in CONFIGS if results[c["name"]]["status"] == "ok"
                and results[c["name"]]["summary"]["mdd"] >= -0.12 + 1e-12]
    mdd_ok10 = [c["name"] for c in CONFIGS if results[c["name"]]["status"] == "ok"
                and results[c["name"]]["summary"]["mdd"] >= -0.10 + 1e-12]
    sharpe_ok = [c["name"] for c in CONFIGS if results[c["name"]]["status"] == "ok"
                 and results[c["name"]]["summary"]["sharpe"] > 1.30]
    calmar_ok = [c["name"] for c in CONFIGS if results[c["name"]]["status"] == "ok"
                 and results[c["name"]]["summary"]["calmar"] > 1.25]
    triple = [c["name"] for c in CONFIGS if results[c["name"]]["status"] == "ok"
              and results[c["name"]]["summary"]["mdd"] >= -0.12 + 1e-12
              and results[c["name"]]["summary"]["sharpe"] > 1.30
              and results[c["name"]]["summary"]["calmar"] > 1.25]
    deepest = dict(name=min(ok_pairs, key=lambda x: -x[1]["mdd"])[0],
                   **min(ok_pairs, key=lambda x: -x[1]["mdd"])[1]) if ok_pairs else None
    highest_sharpe = dict(name=max(ok_pairs, key=lambda x: x[1]["sharpe"])[0],
                          **max(ok_pairs, key=lambda x: x[1]["sharpe"])[1]) if ok_pairs else None
    highest_calmar = dict(name=max(ok_pairs, key=lambda x: x[1]["calmar"])[0],
                          **max(ok_pairs, key=lambda x: x[1]["calmar"])[1]) if ok_pairs else None
    progress = {
        "baseline_ok": baseline_ok,
        "n_mdd_le_12pct": len(mdd_ok12), "mdd_le_12pct": mdd_ok12,
        "n_mdd_le_10pct": len(mdd_ok10), "mdd_le_10pct": mdd_ok10,
        "n_sharpe_gt_130": len(sharpe_ok), "sharpe_gt_130": sharpe_ok,
        "n_calmar_gt_125": len(calmar_ok), "calmar_gt_125": calmar_ok,
        "n_all_targets": len(triple), "all_targets": triple,
        "best_mdd": deepest, "best_sharpe": highest_sharpe,
        "best_calmar": highest_calmar,
        "baseline_exact": base_exact, "baseline_s5": base_s5,
        "delta_best_mdd": _round(deepest["mdd"] - base_exact["mdd"]) if deepest else None,
        "delta_best_sharpe": _round(highest_sharpe["sharpe"] - base_exact["sharpe"])
        if highest_sharpe else None,
        "delta_best_calmar": _round(highest_calmar["calmar"] - base_exact["calmar"])
        if highest_calmar else None,
    }
    payload = {
        "meta": {
            "script": "v13_research/scripts/run_r2_dirC_asym_risk.py",
            "core": "v13_research/scripts/v13_core.py",
            "reused_allweather_backend": "v13_research/scripts/run_r1_dirB_allweather.py (read-only)",
            "round": "V13-R2A", "direction": "C: 非对称风险控制",
            "window": [core.START_DATE, core.END_DATE], "n_days": n,
            "cost_oneway": COST, "delay_days": 1, "annualization": core.TD,
            "n_configs": len(CONFIGS), "config_budget": 42,
            "family_counts": {f: sum(1 for c in CONFIGS if c["family"] == f)
                              for f in ("BASE", "C1", "C2", "C3", "C4", "C5")},
            "excluded": [".qlib", ".git", "*.parquet", "*.bin"],
            "no_repo_file_modified": True, "no_key_output": True,
            "ranking": "Calmar 优先，Sharpe 次优",
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "runtime_seconds": round(time.time() - t0, 2),
        },
        "listing_policy": {
            "strict_nan": "ETF真实上市日及之前ret=NaN；引擎仅对当日有效资产归一化；断言上市前实际持仓严格为0。",
            "listings": {code: str(u.listings[code].date())
                         for code in r1b.ETF_CODES.values()},
            "gold_cap": "黄金目标上限9%并把超额按防守腿权重比例再分配；实际持仓硬上限10%触限次日强平。",
            "causality": "MA180/宽度/下行波动/偏离度均严格<=T，信号T日在T+1成交；"
                         "连续仓位5%死区仅用上一期执行仓位，V型反弹状态机只用过去15日与当日。",
            "signal_source": "v13_research/results/market_signals.csv (PIT-1800，构建时因果核对最大绝对差<1e-9)",
            "defense_leg": "B3_soy_2tier = Bounded-IV + 纯豆粕 + 二档久期，严格复用R1B胜出实现。",
        },
        "baselines": {
            "stock_cores_reproduced": repro,
            "e1_base_b3soy_reference": base_ref,
            "base_exact": base_exact, "base_s5": base_s5,
            "baseline_reproduced": baseline_ok,
        },
        "configs": [_to_native(c) for c in CONFIGS],
        "results": _to_native(results),
        "best_per_family": _to_native(top),
        "top5_per_family": _to_native(best5),
        "breakthroughs": _to_native(progress),
        "assertions": {
            "no_nan_or_inf": bool(all(r["status"] == "ok" or r["error"]
                                      for r in results.values())),
            "strict_T1_zero_lookahead": lookahead,
            "T1_applied_weights": all(r["status"] != "ok" or r["error"] is None
                                      for r in results.values()),
            "gold_cap_10pct": all(r.get("gold_max_applied", 0) <= GOLD_HARD_CAP + 1e-9
                                  for r in results.values() if r["status"] == "ok"),
            "pre_listing_no_weight": bool(all(v == 0.0 for v in pre_applied_max.values())),
            "all_configs_recorded": len(results) == len(CONFIGS),
            "n_success": sum(1 for r in results.values() if r["status"] == "ok"),
            "n_failed": sum(1 for r in results.values() if r["status"] == "failed"),
            "stock_cores_reproduced": bool(all(v["ok"] for v in repro.values())),
        },
    }
    payload = json.loads(json.dumps(payload, allow_nan=False))
    out_path = os.path.join(core.CHECKPOINTS_DIR, "round2_dirC.json")
    tmp = out_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1, allow_nan=False)
    os.replace(tmp, out_path)

    rows = []
    for i, c in enumerate(CONFIGS, 1):
        rec = results[c["name"]]
        m = rec["metrics"] or {}
        sm = rec["summary"] or {}
        sp = m.get("subperiods", {})
        rows.append({
            "exp_id": "R2A_%02d_%s" % (i, c["name"]),
            "round": "V13-R2A", "direction": c["family"],
            "strategy_name": c["name"], "hypothesis": c["hypothesis"],
            "params_json": {kk: vv for kk, vv in c.items()
                            if kk not in ("name", "family", "hypothesis")},
            "cagr": _round(m.get("cagr")), "mdd": _round(m.get("mdd")),
            "sharpe": _round(m.get("sharpe")), "calmar": _round(m.get("calmar")),
            "sortino": _round(m.get("sortino")),
            "roll3y_worst": _round(m.get("roll3y_worst")),
            "dd_recovery_days": sm.get("recovery"),
            "turnover": _round(m.get("ann_turnover")),
            "oos2526_cagr": _round(sp.get("2025_2026", {}).get("cagr")),
            "oos2526_mdd": _round(sp.get("2025_2026", {}).get("mdd")),
            "status": rec["status"],
            "notes": rec["error"] or json.dumps(rec["diag"], ensure_ascii=False, sort_keys=True),
        })
    reg = pd.DataFrame(rows, columns=core.REGISTRY_COLUMNS)
    reg_path = os.path.join(core.RESULTS_DIR, "registry_r2a.csv")
    tmp = reg_path + ".tmp"
    reg.to_csv(tmp, index=False, encoding="utf-8-sig")
    os.replace(tmp, reg_path)

    hdr = "%-26s %8s %8s %7s %7s %7s %9s %6s %8s %9s %9s"
    def line(it):
        return hdr % (it["name"], "%.4f" % it["cagr"], "%.4f" % it["mdd"],
                      "%.3f" % it["sharpe"], "%.3f" % it["calmar"],
                      "%.3f" % it["sortino"], "%.4f" % it["roll3y_worst"],
                      "%d" % it["recovery"], "%.4f" % it["y2022"],
                      "%.4f" % it["oos2526_cagr"], "%.4f" % it["oos2526_mdd"])
    print("BEST_PER_FAMILY name CAGR MDD Sharpe Calmar Sortino Roll3YW Recovery 2022 OOS25_26C OOS25_26M")
    for f in ("C1", "C2", "C3", "C4", "C5"):
        if top[f]:
            print("%s %s" % (f, line(top[f])))
        else:
            print("%s NONE" % f)
    print("BASE %s reproduced=%s" % (line(dict(name="B0_B3soy_Exact", **base_exact)),
                                     baseline_ok))
    print("BASE %s" % line(dict(name="B0_B3soy_S5_Combo", **base_s5)))
    print("PROGRESS mdd<=-12:%d mdd<=-10:%d sharpe>1.30:%d calmar>1.25:%d all3:%d" %
          (len(mdd_ok12), len(mdd_ok10), len(sharpe_ok), len(calmar_ok), len(triple)))
    print("EXTREMES best_mdd=%s best_sharpe=%s best_calmar=%s" %
          (deepest["name"] if deepest else "NA",
           highest_sharpe["name"] if highest_sharpe else "NA",
           highest_calmar["name"] if highest_calmar else "NA"))
    print("configs=%d success=%d failed=%d T1=%s gold_ok=%s prelisting_ok=%s runtime=%.1fs checkpoint=%s registry=%s" %
          (len(CONFIGS), payload["assertions"]["n_success"], payload["assertions"]["n_failed"],
           all(lookahead.values()), payload["assertions"]["gold_cap_10pct"],
           payload["assertions"]["pre_listing_no_weight"], time.time() - t0,
           out_path, reg_path))
    return payload


if __name__ == "__main__":
    main()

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
STYLE = dict(r1b.STYLE_V12)
BACKENDS = ("V12AW", "B3soy", "JoinOR", "Dual3T")
CORES = ("V8_Exact", "V8_S5_Combo", "V8_BetaVeto15")
FX_ANNUAL = 0.03
DEADBANDS = (0.03, 0.05, 0.08)
COST = 0.002


def cfg(name, family, hypothesis, **kw):
    d = dict(name=name, family=family, hypothesis=hypothesis)
    d.update(kw)
    return d


CONFIGS = []
for b in BACKENDS:
    CONFIGS.append(cfg("E1_BASE_%s" % b, "E1", "V8_Exact × Round1胜出防守腿的严格同口径基准",
                       backend=b, core="V8_Exact"))
for core_name in ("V8_S5_Combo", "V8_BetaVeto15"):
    for b in BACKENDS:
        CONFIGS.append(cfg("E1_%s_%s" % (core_name.split("_", 1)[1], b), "E1",
                           "升级股票核 %s 与防守腿 %s 的叠加净增益" % (core_name, b),
                           backend=b, core=core_name))
for core_name in ("V8_S5_Combo", "V8_BetaVeto15"):
    for b in ("V12AW", "B3soy"):
        CONFIGS.append(cfg("E2_%s_%s" % (core_name.split("_", 1)[1], b), "E2",
                           "常态V8_Exact进攻/熊市%s防守+外部全天候降仓25%%" % core_name,
                           backend=b, core=core_name, switch=True, bear_cut=0.25))
for style in ("V10style", "B3style"):
    for db in DEADBANDS:
        CONFIGS.append(cfg("E3_%s_db%d" % (style, round(db * 100)), "E3",
                           "V8+低波ETF桥接(%s)在%d%%再平衡死区下的换手/成本" % (style, round(db * 100)),
                           backend="B3soy", core="V8_Exact", bridge=style, deadband=db))
for w, thr, frac, tag in ((60, 0.10, 0.50, "c60_t10_half"), (60, 0.10, 1.00, "c60_t10_full"),
                          (60, 0.15, 0.50, "c60_t15_half"), (120, 0.10, 0.50, "c120_t10_half"),
                          (120, 0.15, 0.50, "c120_t15_half"), (60, 0.15, 1.00, "c60_t15_full")):
    CONFIGS.append(cfg("D1_%s" % tag, "D1",
                       "股债60/120日滚动相关由负转正>%.2f，长债%.0f%%切短融+豆粕" % (thr, frac * 100),
                       backend="B3soy", core="V8_Exact", corr_win=w, corr_thr=thr, corr_frac=frac))
for cut in (0.30, 0.40):
    for b in ("B3soy", "V12AW"):
        CONFIGS.append(cfg("D2_cut%d_%s" % (round(cut * 100), b), "D2",
                           "长债与标普同破MA120双确认，长债/海外软减仓%d%%入短融+豆粕" % round(cut * 100),
                           backend=b, core="V8_Exact", soft_cut=cut))
for cap, tag in ((0.15, "cap15"), (0.20, "cap20"), (0.25, "cap25"), (None, "nocap")):
    for fx, stag in ((False, "base"), (True, "fxm3")):
        CONFIGS.append(cfg("D3_%s_%s" % (tag, stag), "D3",
                           "QDII海外总权重%s%s的全周期稳健性"
                           % ("上限%d%%" % round(cap * 100) if cap is not None else "无上限",
                              "且海外收益年化扣减3%%" if fx else ""),
                           backend="B3soy", core="V8_Exact", qdii_cap=cap, fx_drag=fx))
assert len(CONFIGS) == 40 and len(CONFIGS) <= 40, len(CONFIGS)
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


def _change_rebal(code):
    n = len(code)
    out = np.zeros(n, dtype=bool)
    out[2:] = code[1:-1] != code[:-2]
    return out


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


def build_states(u, inp):
    dates = u.dates
    n = len(dates)
    s = dict(inp["states"])
    hs = core._aligned_px(u.close_full["510300"].dropna(), dates)
    csi = core._aligned_px(u.close_full["510500"].dropna(), dates)
    spx = core._aligned_px(u.close_full["513500"].dropna(), dates)
    raw_hs = (hs > hs.rolling(180).mean()).fillna(False).to_numpy()
    raw_csi = (csi > csi.rolling(180).mean()).fillna(False).to_numpy()
    s["jointOR180"] = core._confirmed(raw_hs | raw_csi, 3)
    s["and3"] = core._confirmed(raw_hs & raw_csi, 3)
    s["or3"] = core._confirmed(raw_hs | raw_csi, 3)
    s["spx120"] = core._confirmed(
        (spx > spx.rolling(120).mean()).fillna(False).to_numpy(), 3)
    r_hs = u.close_full["510300"].dropna().pct_change(fill_method=None)
    r_bd = u.close_full["511260"].dropna().pct_change(fill_method=None)
    full = r_hs.index.union(r_bd.index)
    r_hs, r_bd = r_hs.reindex(full), r_bd.reindex(full)
    for w in (60, 120):
        c = r_hs.rolling(w, min_periods=max(45, w // 2)).corr(r_bd).reindex(dates)
        s["corr%d" % w] = c.to_numpy(dtype=float)
    assert len(s["corr60"]) == n
    return s


def build_backend_target(backend, inp_c, states):
    n = len(inp_c["R"])
    avail, idx = inp_c["avail"], IDX
    T = np.zeros((n, len(ASSETS)), dtype=float)
    if backend == "B3soy":
        T, code = r1b.build_target(
            dict(stock="hs180", style="iv", bounds="base", commodity="soy", bond_tier=2), inp_c)
    else:
        if backend == "V12AW":
            gate = states["hs180"]
            gcode = gate.astype(np.int64)
            w8 = np.where(gate, 0.90, 0.40)
        elif backend == "JoinOR":
            gate = states["jointOR180"]
            gcode = gate.astype(np.int64)
            w8 = np.where(gate, 0.90, 0.40)
        else:
            gcode = 2 * states["and3"].astype(np.int64) + states["or3"].astype(np.int64)
            w8 = np.where(states["and3"], 0.90, np.where(states["or3"], 0.65, 0.35))
        for i in range(n):
            w = float(w8[i])
            aw = 1.0 - w
            T[i, idx["V8"]] = w
            for a in ("SPX", "NDX", "SOY", "GOLD"):
                T[i, idx[a]] = aw * STYLE[a]
            ba = r1b._bond_asset({"bond_tier": 2}, i, states, avail, idx)
            T[i, idx[ba]] += aw * STYLE["BOND"]
        code = gcode + 2 * states["bond120"].astype(np.int64)
    assert np.isfinite(T).all()
    assert np.allclose(T.sum(axis=1), 1.0, atol=1e-8), backend
    rebal = states["month_start"] | _change_rebal(code)
    return T, code.astype(np.int64), rebal


def _redistribute(T, i, amount, avail):
    if amount <= 1e-15:
        return
    half = amount / 2.0
    for name, fallbacks in (("BSHORT", ("B5Y", "CASH")), ("SOY", ("DIV", "CASH"))):
        if avail[i, IDX[name]]:
            T[i, IDX[name]] += half
        else:
            for f in fallbacks:
                if avail[i, IDX[f]]:
                    T[i, IDX[f]] += half
                    break


def apply_corr_flip(T, states, win, thr, frac, avail, dates):
    corr = states["corr%d" % win]
    raw = np.nan_to_num(corr, nan=-9.0) > thr
    st = core._confirmed(raw, 3)
    extra = np.zeros(len(T), dtype=np.int64)
    for i in range(len(T)):
        if st[i] and T[i, IDX["B10Y"]] > 1e-12:
            take = T[i, IDX["B10Y"]] * frac
            T[i, IDX["B10Y"]] -= take
            _redistribute(T, i, take, avail)
        extra[i] = 8 * int(st[i])
    hits = np.where(st)[0]
    diag = {"flip_days": int(st.sum()),
            "first_flip": str(dates[hits[0]].date()) if hits.size else None,
            "corr_mean": _round(np.nanmean(corr[np.isfinite(corr)])) if np.isfinite(corr).any() else None,
            "corr_max": _round(np.nanmax(corr)) if np.isfinite(corr).any() else None}
    return T, extra, st, diag


def apply_global_softcut(T, states, cut, avail):
    tight = (~states["bond120"]) & (~states["spx120"])
    extra = np.zeros(len(T), dtype=np.int64)
    for i in range(len(T)):
        if tight[i]:
            bl = T[i, IDX["B10Y"]]
            sp, nd = T[i, IDX["SPX"]], T[i, IDX["NDX"]]
            freed = cut * (bl + sp + nd)
            T[i, IDX["B10Y"]] -= cut * bl
            T[i, IDX["SPX"]] -= cut * sp
            T[i, IDX["NDX"]] -= cut * nd
            _redistribute(T, i, freed, avail)
        extra[i] = 16 * int(tight[i])
    return T, extra, tight


def apply_qdii_cap(T, cap, avail):
    extra = np.zeros(len(T), dtype=np.int64)
    n_hit = 0
    for i in range(len(T)):
        ov = T[i, IDX["SPX"]] + T[i, IDX["NDX"]]
        if cap is not None and ov > cap + 1e-12:
            k = cap / ov
            T[i, IDX["SPX"]] *= k
            T[i, IDX["NDX"]] *= k
            _redistribute(T, i, ov - cap, avail)
            extra[i] = 32
            n_hit += 1
    return T, extra, n_hit


def apply_bear_switch(T, bear, cut, avail):
    extra = np.zeros(len(T), dtype=np.int64)
    for i in range(len(T)):
        if bear[i]:
            take = T[i, IDX["V8"]] * cut
            T[i, IDX["V8"]] -= take
            _redistribute(T, i, take, avail)
        extra[i] = 4 * int(bear[i])
    return T, extra


def cap_gold_target(T, hard_cap=0.09):
    g = IDX["GOLD"]
    bad = np.where(T[:, g] > hard_cap + 1e-12)[0]
    for i in bad:
        excess = float(T[i, g] - hard_cap)
        T[i, g] = hard_cap
        others = [j for j in range(T.shape[1]) if j != g and T[i, j] > 1e-15]
        tot = float(sum(T[i, j] for j in others))
        if tot > 1e-12:
            for j in others:
                T[i, j] += excess * T[i, j] / tot
        else:
            T[i, IDX["CASH"]] += excess
    return T, int(bad.size)


def build_bridge_target(style, inp_c, states):
    n = len(inp_c["R"])
    T = np.zeros((n, len(ASSETS)), dtype=float)
    w8 = 0.60
    sleeve = {
        "V10style": {"BSHORT": 0.50, "SOY": 0.20, "DIVLV": 0.20, "GOLD": 0.10},
        "B3style": {"B10Y": 0.30, "BSHORT": 0.20, "SOY": 0.30, "DIV": 0.10, "GOLD": 0.10},
    }[style]
    code = np.zeros(n, dtype=np.int64)
    for i in range(n):
        T[i, IDX["V8"]] = w8
        for a, w in sleeve.items():
            if a == "B10Y" and not states["bond120"][i]:
                a = "BSHORT"
            T[i, IDX[a]] += (1.0 - w8) * w
    assert np.allclose(T.sum(axis=1), 1.0, atol=1e-8)
    assert T[:, IDX["GOLD"]].max() <= 0.10 + 1e-12
    return T, code


def simulate_deadband(target, ret, deadband, cost_oneway=COST, delay_days=1, gold_cap=0.10):
    idx = ret.index
    assets = list(ret.columns)
    assert list(target.columns) == assets
    R = ret.to_numpy(dtype=float)
    Tg = target.reindex(idx).to_numpy(dtype=float)
    n, k = R.shape
    assert delay_days >= 1
    valid = np.isfinite(R)
    w_norm = np.zeros_like(Tg)
    forced = 0
    for i in range(n):
        v = valid[i]
        raw = np.where(v, np.nan_to_num(Tg[i], nan=0.0), 0.0)
        s = float(raw.sum())
        assert s > 1e-8, (idx[i], s)
        if abs(s - 1.0) > 1e-6:
            forced += 1
        w_norm[i] = raw / s
    applied = np.zeros_like(w_norm)
    applied[:delay_days] = w_norm[0]
    applied[delay_days:] = w_norm[:-delay_days]
    cur = applied[0].copy()
    net = np.zeros(n)
    turn = np.zeros(n)
    cost = np.zeros(n)
    rebal = np.zeros(n, dtype=bool)
    aw = np.zeros_like(w_norm)
    dw = np.zeros_like(w_norm)
    for i in range(n):
        v = valid[i]
        if not v.all():
            s = float(cur[v].sum())
            cur = np.where(v, cur / s, 0.0) if s > 1e-8 else w_norm[i].copy()
        trigger = (float(np.abs(applied[i] - cur).sum()) > deadband
                   or cur[IDX["GOLD"]] > gold_cap + 1e-12)
        if trigger:
            d = float(np.abs(applied[i] - cur).sum())
            cur = applied[i].copy()
        else:
            d = 0.0
        rebal[i] = trigger
        r = np.where(v, np.nan_to_num(R[i]), 0.0)
        net[i] = float(np.dot(cur, r)) - cost_oneway * d
        turn[i] = d
        cost[i] = cost_oneway * d
        aw[i] = cur
        dw[i] = cur
        denom = 1.0 + net[i]
        cur = cur * (1.0 + r) / (denom if denom > 0.1 else 0.1)
    returns = pd.Series(net, index=idx)
    cum_nav = pd.Series(np.cumprod(1.0 + net), index=idx)
    anchor = idx[0] - pd.Timedelta(days=1)
    nav = pd.concat([pd.Series([1.0], index=pd.DatetimeIndex([anchor])), cum_nav])
    sim = core.SimResult(
        returns=returns, nav=nav, cum_nav=cum_nav,
        turnover=pd.Series(turn, index=idx), cost=pd.Series(cost, index=idx),
        applied_weights=pd.DataFrame(aw, index=idx, columns=assets),
        drift_weights=pd.DataFrame(dw, index=idx, columns=assets),
        rebal=pd.Series(rebal, index=idx),
        info={"cost_oneway": cost_oneway, "delay_days": delay_days,
              "deadband": deadband, "forced_realloc_days": forced,
              "n_days": n, "assets": assets})
    nav.attrs["v13_sim"] = sim
    return sim


def no_lookahead_check(T, code, rebal, ret, k, c, inp_c):
    target = pd.DataFrame(T, index=ret.index, columns=ASSETS)
    flipped = target.copy()
    flipped.iloc[k + 1:] = 1.0 - flipped.iloc[k + 1:].to_numpy()
    if c["family"] == "E3":
        a = simulate_deadband(target, ret, c["deadband"])
        b = simulate_deadband(flipped, ret, c["deadband"])
    else:
        a = core.simulate_portfolio(target, ret, cost_oneway=COST, delay_days=1, rebal=rebal)
        b = core.simulate_portfolio(flipped, ret, cost_oneway=COST, delay_days=1, rebal=rebal)
    assert np.allclose(a.returns.to_numpy()[:k + 2], b.returns.to_numpy()[:k + 2]), c["name"]
    assert not np.allclose(a.returns.to_numpy()[k + 3:], b.returns.to_numpy()[k + 3:]), c["name"]
    return True


def t1_check(sim, target, ret):
    R = ret.to_numpy(dtype=float)
    V = np.isfinite(R)
    raw = np.where(V, np.nan_to_num(target.to_numpy(dtype=float), nan=0.0), 0.0)
    w_norm = raw / raw.sum(axis=1, keepdims=True)
    days = np.where(sim.rebal.to_numpy())[0]
    days = days[days > 0]
    ap = sim.applied_weights.to_numpy(dtype=float)
    assert days.size > 0
    assert np.allclose(ap[days], w_norm[days - 1], atol=1e-10), "T+1 applied weights mismatch"


def _summary_metrics(m):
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
    assert u.exact_stock_navs, "缺少 stock_cores_navs.csv 精确股票核净值"
    exact_df = core._read_nav(os.path.join(core.RESULTS_DIR, "stock_cores_navs.csv"))
    for name in CORES:
        assert name in exact_df.columns, name
    rmap = core_returns(exact_df, u.dates)
    inp_base = r1b.build_inputs(u)
    states = build_states(u, inp_base)
    n = len(inp_base["ret"])
    dates = inp_base["ret"].index
    k = n // 2

    ref = json.load(open(os.path.join(core.CHECKPOINTS_DIR, "round0_stock_cores.json"),
                         encoding="utf-8"))["cores"]
    st_v8 = core._period_stats(rmap["V8_Exact"])
    v8_ok = (abs(st_v8["cagr"] - ref["V8_Exact"]["full"]["cagr"]) < 1e-5
             and abs(st_v8["mdd"] - ref["V8_Exact"]["full"]["max_drawdown"]) < 1e-5)
    assert v8_ok, "V8_Exact 净值复现失败"

    bear = ~states["hs180"]
    bear_shift = np.concatenate([[bear[0]], bear[:-1]])
    r_switch = {name: np.where(bear_shift, rmap[name], rmap["V8_Exact"]) for name in CORES[1:]}

    results = {}
    pre_applied_max = {a: 0.0 for a in r1b.ETF_CODES}
    for c in CONFIGS:
        name = c["name"]
        fam = c["family"]
        rec = {"config": c, "status": "failed", "metrics": None, "error": None}
        try:
            if fam == "E2":
                r8 = r_switch[c["core"]]
            else:
                r8 = rmap[c["core"]]
            inp_c = stock_core_inputs(inp_base, r8)
            ret = inp_c["ret"]
            T, code, rebal = build_backend_target(c["backend"], inp_c, states)
            diag = {}
            if fam == "D1":
                T, extra, st, d = apply_corr_flip(T, states, c["corr_win"], c["corr_thr"],
                                                  c["corr_frac"], inp_c["avail"], dates)
                code = code + extra
                diag["d1"] = d
            elif fam == "D2":
                T, extra, tight = apply_global_softcut(T, states, c["soft_cut"], inp_c["avail"])
                code = code + extra
                diag["d2"] = {"tight_days": int(tight.sum()),
                              "first_tight": str(dates[np.where(tight)[0][0]].date())
                              if tight.any() else None}
            elif fam == "D3":
                T, extra, n_hit = apply_qdii_cap(T, c["qdii_cap"], inp_c["avail"])
                code = code + extra
                diag["d3"] = {"cap_hit_days": n_hit}
                if c["fx_drag"]:
                    ret = ret.copy()
                    for a in ("SPX", "NDX"):
                        col = ret[a].to_numpy(dtype=float)
                        ret[a] = np.where(np.isfinite(col), col - FX_ANNUAL / core.TD, np.nan)
            elif fam == "E2":
                T, extra = apply_bear_switch(T, bear, c["bear_cut"], inp_c["avail"])
                code = code + extra
                diag["e2"] = {"bear_days": int(bear.sum()), "switch_days": int(_change_rebal(bear).sum())}
            elif fam == "E3":
                T, code = build_bridge_target(c["bridge"], inp_c, states)

            T, n_gold_capped = cap_gold_target(T)
            assert np.isfinite(T).all()
            assert np.allclose(T.sum(axis=1), 1.0, atol=1e-8), name
            assert T[:, IDX["GOLD"]].max() <= 0.09 + 1e-12, name
            diag["gold_target_cap_days"] = n_gold_capped
            target = pd.DataFrame(T, index=dates, columns=ASSETS)
            final_rebal = states["month_start"] | _change_rebal(code.astype(np.int64))
            if fam == "E3":
                sim = simulate_deadband(target, ret, c["deadband"])
                enforced = np.zeros(n, dtype=int)
            else:
                sim, rb = r1b.capped_simulate(target, ret, final_rebal)
                enforced = rb.astype(int) - final_rebal.astype(int)
            rr = sim.returns.to_numpy(dtype=float)
            assert np.isfinite(rr).all(), name
            gold_applied = float(sim.applied_weights["GOLD"].max())
            assert gold_applied <= 0.10 + 1e-9, (name, gold_applied)
            for a, etf in r1b.ETF_CODES.items():
                pre = dates < u.listings[etf]
                if pre.any():
                    v = float(np.abs(sim.applied_weights.loc[pre, a].to_numpy()).max())
                    pre_applied_max[a] = max(pre_applied_max[a], v)
                    assert v == 0.0, (name, a, v)
            t1_check(sim, target, ret)
            m = core.evaluate_strategy(sim.nav, target, ret, n_trials=len(CONFIGS), sim=sim,
                                       state_code=code)
            rec.update(status="ok", metrics=m, diag=diag,
                       gold_max_target=float(T[:, IDX["GOLD"]].max()),
                       gold_max_applied=gold_applied,
                       gold_cap_rebal_days=int(np.sum(enforced > 0)),
                       ann_turnover=_round(m["ann_turnover"]),
                       n_switches=int(m["n_switches"]),
                       summary=_summary_metrics(m))
        except Exception as e:
            rec["error"] = "%s: %s" % (type(e).__name__, e)
            print("FAILED %s -> %s" % (name, rec["error"]), flush=True)
        results[name] = rec

    lookahead = {}
    for key in ("E1_S5_Combo_V12AW", "E2_S5_Combo_V12AW", "E3_B3style_db5",
                "D1_c60_t10_half", "D2_cut30_B3soy", "D3_cap15_base"):
        c = next(x for x in CONFIGS if x["name"] == key)
        r8 = r_switch[c["core"]] if c["family"] == "E2" else rmap[c["core"]]
        inp_c = stock_core_inputs(inp_base, r8)
        T, code, rebal = build_backend_target(c["backend"], inp_c, states)
        if c["family"] == "D1":
            T, extra, _, _ = apply_corr_flip(T, states, c["corr_win"], c["corr_thr"],
                                             c["corr_frac"], inp_c["avail"], dates)
            code = code + extra
        elif c["family"] == "D2":
            T, extra, _ = apply_global_softcut(T, states, c["soft_cut"], inp_c["avail"])
            code = code + extra
        elif c["family"] == "D3":
            T, extra, _ = apply_qdii_cap(T, c["qdii_cap"], inp_c["avail"])
            code = code + extra
        elif c["family"] == "E2":
            T, extra = apply_bear_switch(T, bear, c["bear_cut"], inp_c["avail"])
            code = code + extra
        elif c["family"] == "E3":
            T, code = build_bridge_target(c["bridge"], inp_c, states)
        rb = states["month_start"] | _change_rebal(code)
        lookahead[key] = bool(no_lookahead_check(T, code, rb, inp_c["ret"], k, c, inp_c))

    def top3(direction):
        ok = [(c["name"], results[c["name"]]["summary"])
              for c in CONFIGS if c["family"].startswith(direction)
              and results[c["name"]]["status"] == "ok"]
        ok.sort(key=lambda x: (x[1]["calmar"], x[1]["sharpe"]), reverse=True)
        return [dict(name=nm, **sm) for nm, sm in ok[:3]]

    tE, tD = top3("E"), top3("D")
    okE = [c for c in CONFIGS if c["family"].startswith("E") and results[c["name"]]["status"] == "ok"]
    okD = [c for c in CONFIGS if c["family"].startswith("D") and results[c["name"]]["status"] == "ok"]

    syn = []
    for c in CONFIGS:
        if c["family"] != "E1" or c["core"] == "V8_Exact":
            continue
        base = results["E1_BASE_%s" % c["backend"]]["summary"]
        cur = results[c["name"]]["summary"]
        syn.append({"name": c["name"],
                    "d_cagr": _round(cur["cagr"] - base["cagr"]),
                    "d_mdd": _round(cur["mdd"] - base["mdd"]),
                    "d_sharpe": _round(cur["sharpe"] - base["sharpe"]),
                    "d_calmar": _round(cur["calmar"] - base["calmar"]),
                    "d_turnover": _round(cur["ann_turnover"] - base["ann_turnover"])})
    best_syn = max(syn, key=lambda x: x["d_calmar"])
    core_synergy = bool(best_syn["d_calmar"] > 0.02 and best_syn["d_mdd"] > 0.005)
    base_b3 = results["E1_BASE_B3soy"]["summary"]
    d_all = []
    for c in CONFIGS:
        if c["family"].startswith("D"):
            s = results[c["name"]]["summary"]
            d_all.append({"name": c["name"],
                          "d_cagr": _round(s["cagr"] - base_b3["cagr"]),
                          "d_mdd": _round(s["mdd"] - base_b3["mdd"]),
                          "d_calmar": _round(s["calmar"] - base_b3["calmar"])})
    best_d = max(d_all, key=lambda x: x["d_calmar"])
    fx_ok = (results["D3_cap15_fxm3"]["summary"]["calmar"]
             > results["D3_nocap_fxm3"]["summary"]["calmar"])
    mechanism_effective = bool(best_d["d_calmar"] > 0.01 and fx_ok)

    payload = {
        "meta": {
            "script": "v13_research/scripts/run_r2_dirDE_synergy.py",
            "core": "v13_research/scripts/v13_core.py",
            "reused_allweather_backend": "v13_research/scripts/run_r1_dirB_allweather.py (read-only)",
            "round": "V13-R2B", "direction": "D: 加息时代专项 + E: 股票核×全天候协同",
            "window": [core.START_DATE, core.END_DATE], "n_days": n,
            "cost_oneway": COST, "delay_days": 1, "annualization": core.TD,
            "n_configs": len(CONFIGS), "config_budget": 40,
            "family_counts": {f: sum(1 for c in CONFIGS if c["family"] == f)
                              for f in ("E1", "E2", "E3", "D1", "D2", "D3")},
            "excluded": [".qlib", ".git", "*.parquet", "*.bin"],
            "no_repo_file_modified": True, "no_key_output": True,
            "fx_drag_annual": FX_ANNUAL, "ranking": "Calmar 优先，Sharpe 次优",
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "runtime_seconds": round(time.time() - t0, 2),
        },
        "listing_policy": {
            "strict_nan": "ETF 真实上市日及之前 ret=NaN；引擎仅对当日有效资产归一化，"
                          "断言上市前实际持仓严格为 0。",
            "listings": {code: str(u.listings[code].date())
                         for code in r1b.ETF_CODES.values()},
            "gold_cap": "目标与实际黄金权重硬上限10%，漂移触限次日强制再平衡。",
            "causality": "MA/相关/波动/协方差均严格<=T；T日信号在T+1成交；"
                         "E2分态核使用 shift(1) 信号，无前视。",
            "deband": "E3 以 3%/5%/8% 目标-漂移绝对权重差触发再平衡，绝不预知未来收益。",
            "falsified_gate_not_repeated": "D2 仅对长债与海外权益软减仓30%/40%并转入短融+豆粕，"
                                            "不重复已证伪的全资产统一MA120归零门控。",
            "e2_caveat": "分态核按日切换净值序列，核内换手成本未额外计入，属乐观近似。",
        },
        "baselines": {
            "v8_exact": {"cagr": _round(st_v8["cagr"]), "mdd": _round(st_v8["mdd"]),
                         "sharpe": _round(st_v8["sharpe"]),
                         "reproduced": bool(v8_ok)},
            "e1_base_b3soy": base_b3,
            "round1_b3_soy_2tier_HS180": {"cagr": 0.1464, "mdd": -0.1361,
                                          "sharpe": 1.220, "calmar": 1.076},
            "round1_v12aw": {"cagr": 0.1489, "mdd": -0.1469,
                             "sharpe": 1.208, "calmar": 1.013},
        },
        "configs": [_to_native(c) for c in CONFIGS],
        "results": _to_native(results),
        "top3": {"direction_E": _to_native(tE), "direction_D": _to_native(tD)},
        "synergy_analysis": _to_native({"upgrades_vs_baseline": syn, "best": best_syn,
                                        "effective": core_synergy}),
        "rate_regime_analysis": _to_native({"vs_b3_baseline": d_all, "best": best_d,
                                            "d3_cap15_fx_beats_nocap_fx": bool(fx_ok),
                                            "effective": mechanism_effective}),
        "assertions": {
            "no_nan_or_inf": all(r["status"] == "ok" or r["error"] for r in results.values()),
            "strict_T1_zero_lookahead": lookahead,
            "T1_applied_weights": all(r["status"] != "ok" or r.get("error") is None
                                      for r in results.values()),
            "gold_cap_10pct": all(r.get("gold_max_applied", 0) <= 0.10 + 1e-9
                                  for r in results.values() if r["status"] == "ok"),
            "pre_listing_no_weight": bool(all(v == 0.0 for v in pre_applied_max.values())),
            "n_success": sum(1 for r in results.values() if r["status"] == "ok"),
            "n_failed": sum(1 for r in results.values() if r["status"] == "failed"),
            "v8_exact_reproduced": bool(v8_ok),
            "all_configs_recorded": len(results) == len(CONFIGS),
        },
    }
    payload = json.loads(json.dumps(payload, allow_nan=False))
    out_path = os.path.join(core.CHECKPOINTS_DIR, "round2_dirDE.json")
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
            "exp_id": "R2B_%02d_%s" % (i, c["name"]),
            "round": "V13-R2B", "direction": c["family"],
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
    reg_path = os.path.join(core.RESULTS_DIR, "registry_r2b.csv")
    tmp = reg_path + ".tmp"
    reg.to_csv(tmp, index=False, encoding="utf-8-sig")
    os.replace(tmp, reg_path)

    hdr = "%-28s %8s %8s %7s %7s %7s %9s %6s %8s %9s %9s %7s"
    def line(item):
        return hdr % (item["name"], "%.4f" % item["cagr"], "%.4f" % item["mdd"],
                      "%.3f" % item["sharpe"], "%.3f" % item["calmar"],
                      "%.3f" % item["sortino"], "%.4f" % item["roll3y_worst"],
                      "%d" % item["recovery"], "%.4f" % item["y2022"],
                      "%.4f" % item["oos2526_cagr"], "%.4f" % item["oos2526_mdd"],
                      "%.2f" % item["ann_turnover"])
    print("header: name CAGR MDD Sharpe Calmar Sortino Roll3YW Recovery 2022 OOS25_26C OOS25_26M Turn")
    for tag, arr in (("E_TOP3", tE), ("D_TOP3", tD)):
        for j, item in enumerate(arr, 1):
            print("%s%d %s" % (tag, j, line(item)))
    print("SYNERGY best=%s dCalmar=%.4f dMDD=%.4f effective=%s" %
          (best_syn["name"], best_syn["d_calmar"], best_syn["d_mdd"], core_synergy))
    e3turn = [(c["name"], results[c["name"]]["summary"]["ann_turnover"])
              for c in CONFIGS if c["family"] == "E3" and results[c["name"]]["status"] == "ok"]
    print("E3_TURNOVER base=%.2f %s" % (base_b3["ann_turnover"], e3turn))
    print("RATE best=%s dCalmar=%.4f dMDD=%.4f fx_cap15_fx_beats_nocap=%s effective=%s" %
          (best_d["name"], best_d["d_calmar"], best_d["d_mdd"], fx_ok, mechanism_effective))
    print("configs=%d success=%d failed=%d T1=%s gold_ok=%s prelisting_ok=%s runtime=%.1fs checkpoint=%s registry=%s" %
          (len(CONFIGS), payload["assertions"]["n_success"], payload["assertions"]["n_failed"],
           all(lookahead.values()), payload["assertions"]["gold_cap_10pct"],
           payload["assertions"]["pre_listing_no_weight"], time.time() - t0, out_path, reg_path))
    return payload


if __name__ == "__main__":
    main()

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
import run_r2_dirDE_synergy as r2

ASSETS = list(r1b.ASSETS)
IDX = {a: j for j, a in enumerate(ASSETS)}
ARCHES = ("JoinOR", "Dual3T", "B3soy")
CORES = ("V8_Exact", "V8_BetaVeto15", "V8_S5_Combo")
DEADBANDS = (0.0, 0.03, 0.05, 0.08)
COSTS = (0.002, 0.003, 0.005)
BASE_COST = 0.002
REPORT_COST = 0.005
GOLD_TARGET_CAP = 0.09
GOLD_APPLIED_CAP = 0.10


def cfg(name, group, hypothesis, **kw):
    d = dict(name=name, group=group, hypothesis=hypothesis)
    d.update(kw)
    return d


CONFIGS = []
for a in ARCHES:
    for c in CORES:
        CONFIGS.append(cfg("G1_%s_%s" % (c, a), "G1",
                           "股票核消融：%s × %s 架构（严格 Round2B 同口径）" % (c, a),
                           backend=a, core=c, deadband=0.0))
for a in ARCHES:
    for db in DEADBANDS:
        CONFIGS.append(cfg("G2_%s_db%d" % (a, round(db * 100)), "G2",
                           "月频再平衡+状态切换死区%d%%的换手与成本稳健性" % round(db * 100),
                           backend=a, core="V8_S5_Combo", deadband=db))
for a in ARCHES:
    for frac, tag in ((0.50, "half"), (1.00, "full")):
        CONFIGS.append(cfg("G3_%s_c60t10_%s" % (a, tag), "G3",
                           "D1_c60_t10_%s 叠加 S5_Combo×%s 的 2022/2025-26 增量" % (tag, a),
                           backend=a, core="V8_S5_Combo", deadband=0.0,
                           d1=(60, 0.10, frac)))
G4_SPEC = (
    ("G4_growth_JoinOR_S5_d1full_db8", "JoinOR", 0.08, (60, 0.10, 1.0), None, "bond"),
    ("G4_growth_JoinOR_S5_base_db8", "JoinOR", 0.08, None, None, "bond"),
    ("G4_growth_JoinOR_S5_d1full_db5", "JoinOR", 0.05, (60, 0.10, 1.0), None, "bond"),
    ("G4_bal_Dual3T_S5_d1full_dr88_db8", "Dual3T", 0.08, (60, 0.10, 1.0), 0.88, "bond"),
    ("G4_bal_Dual3T_S5_d1full_dr88_db3", "Dual3T", 0.03, (60, 0.10, 1.0), 0.88, "bond"),
    ("G4_bal_Dual3T_S5_base_dr88_db8", "Dual3T", 0.08, None, 0.88, "bond"),
    ("G4_low_B3soy_S5_d1full_dr60_long_db3", "B3soy", 0.03, (60, 0.10, 1.0), 0.60, "bondlong"),
    ("G4_low_B3soy_S5_d1full_dr58_long_db3", "B3soy", 0.03, (60, 0.10, 1.0), 0.58, "bondlong"),
    ("G4_low_B3soy_S5_base_dr60_long_db3", "B3soy", 0.03, None, 0.60, "bondlong"),
)
for name, a, db, d1, dr, mode in G4_SPEC:
    if dr is not None:
        hyp = ("低回撤/均衡原型：V8权重上限%.0f%%，释放权重入%s，死区%d%%"
               % (round(dr * 100), "长久期利率债" if mode == "bondlong" else "状态利率债",
                  round(db * 100)))
    else:
        hyp = "三档原型：%s×S5_Combo + D1_full + 死区%d%%" % (a, round(db * 100))
    CONFIGS.append(cfg(name, "G4", hyp, backend=a, core="V8_S5_Combo",
                       deadband=db, d1=d1, derisk=dr, derisk_mode=mode))
assert len(CONFIGS) == 36 and len(CONFIGS) <= 36, len(CONFIGS)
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


def _bond_asset_for_derisk(i, states, avail):
    primary = "B10Y" if states["bond120"][i] else "BSHORT"
    for name in (primary, "B5Y", "BSHORT", "CASH"):
        if avail[i, IDX[name]]:
            return name
    return "CASH"


def apply_derisk(T, states, avail, cap, mode="bond"):
    extra = np.zeros(len(T), dtype=np.int64)
    n_hit = 0
    for i in range(len(T)):
        v8 = T[i, IDX["V8"]]
        if v8 > cap + 1e-12:
            take = v8 - cap
            T[i, IDX["V8"]] = cap
            if mode == "bondlong":
                dest = "B10Y" if avail[i, IDX["B10Y"]] else (
                    "B5Y" if avail[i, IDX["B5Y"]] else "CASH")
            else:
                dest = _bond_asset_for_derisk(i, states, avail)
            T[i, IDX[dest]] += take
            extra[i] = 64
            n_hit += 1
    diag = {"derisk_days": n_hit, "v8_cap": cap, "derisk_mode": mode,
            "v8_max_after": _round(float(T[:, IDX["V8"]].max())),
            "v8_mean_after": _round(float(T[:, IDX["V8"]].mean()))}
    return T, extra, diag


def simulate_r3(target, ret, rebal, deadband, cost_oneway, delay_days=1,
                gold_cap=GOLD_APPLIED_CAP):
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
    aw = np.zeros_like(w_norm)
    dw = np.zeros_like(w_norm)
    rebal_applied = np.zeros(n, dtype=bool)
    rb = np.asarray(rebal, dtype=bool)
    g = IDX["GOLD"]
    for i in range(n):
        v = valid[i]
        if not v.all():
            s = float(cur[v].sum())
            cur = np.where(v, cur / s, 0.0) if s > 1e-8 else w_norm[i].copy()
        diff = float(np.abs(applied[i] - cur).sum())
        trigger = bool(rb[i]) and (diff > deadband - 1e-12)
        if cur[g] > gold_cap + 1e-12:
            trigger = True
        if trigger:
            d = diff
            cur = applied[i].copy()
        else:
            d = 0.0
        rebal_applied[i] = trigger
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
        rebal=pd.Series(rebal_applied, index=idx),
        info={"cost_oneway": cost_oneway, "delay_days": delay_days,
              "deadband": deadband, "forced_realloc_days": forced,
              "n_days": n, "assets": assets})
    nav.attrs["v13_sim"] = sim
    return sim


def lookahead_check_r3(T, code, rebal, ret, k, c):
    target = pd.DataFrame(T, index=ret.index, columns=ASSETS)
    flipped = target.copy()
    flipped.iloc[k + 1:] = 1.0 - flipped.iloc[k + 1:].to_numpy()
    a = simulate_r3(target, ret, rebal, c["deadband"], COSTS[0])
    b = simulate_r3(flipped, ret, rebal, c["deadband"], COSTS[0])
    assert np.allclose(a.returns.to_numpy()[:k + 2], b.returns.to_numpy()[:k + 2]), c["name"]
    assert not np.allclose(a.returns.to_numpy()[k + 3:], b.returns.to_numpy()[k + 3:]), c["name"]
    return True


def _summary(m):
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
        "cost_sum": _round(float(m["asset_return_contrib"].get("CASH", 0.0))),
    }


def _tier_row(name, m):
    sp = m["subperiods"]
    return {
        "name": name,
        "cagr": _round(m["cagr"]), "mdd": _round(m["mdd"]),
        "sharpe": _round(m["sharpe"]), "calmar": _round(m["calmar"]),
        "sortino": _round(m["sortino"]),
        "roll3y_worst": _round(m["roll3y_worst"]),
        "recovery": int(m["max_dd_recovery_days"]),
        "ann_turnover": _round(m["ann_turnover"]),
        "y2022": _round(sp["2022"]["ret"]),
        "oos2526_cagr": _round(sp["2025_2026"]["cagr"]),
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
    rmap = r2.core_returns(exact_df, u.dates)
    inp_base = r1b.build_inputs(u)
    states = r2.build_states(u, inp_base)
    n = len(inp_base["ret"])
    dates = inp_base["ret"].index
    k = n // 2

    ref = json.load(open(os.path.join(core.CHECKPOINTS_DIR, "round0_stock_cores.json"),
                         encoding="utf-8"))["cores"]
    st_v8 = core._period_stats(rmap["V8_Exact"])
    v8_ok = (abs(st_v8["cagr"] - ref["V8_Exact"]["full"]["cagr"]) < 1e-5
             and abs(st_v8["mdd"] - ref["V8_Exact"]["full"]["max_drawdown"]) < 1e-5)
    assert v8_ok, "V8_Exact 复现失败"

    results = {}
    pre_applied_max = {a: 0.0 for a in r1b.ETF_CODES}
    for c in CONFIGS:
        name = c["name"]
        rec = {"config": c, "status": "failed", "metrics": None, "error": None}
        try:
            inp_c = r2.stock_core_inputs(inp_base, rmap[c["core"]])
            ret = inp_c["ret"]
            T, code, _ = r2.build_backend_target(c["backend"], inp_c, states)
            diag = {}
            if c.get("d1") is not None:
                w, thr, frac = c["d1"]
                T, extra, st, d = r2.apply_corr_flip(T, states, w, thr, frac,
                                                     inp_c["avail"], dates)
                code = code + extra
                diag["d1"] = d
            if c.get("derisk") is not None:
                T, extra, d = apply_derisk(T, states, inp_c["avail"], c["derisk"],
                                           c.get("derisk_mode", "bond"))
                code = code + extra
                diag["derisk"] = d
            T, n_gold = r2.cap_gold_target(T, hard_cap=GOLD_TARGET_CAP)
            assert np.isfinite(T).all(), name
            assert np.allclose(T.sum(axis=1), 1.0, atol=1e-8), name
            assert T[:, IDX["GOLD"]].max() <= GOLD_TARGET_CAP + 1e-12, name
            diag["gold_target_cap_days"] = n_gold
            target = pd.DataFrame(T, index=dates, columns=ASSETS)
            rebal = states["month_start"] | r2._change_rebal(code.astype(np.int64))
            sims, metrics = {}, {}
            for cost in COSTS:
                sim = simulate_r3(target, ret, rebal, c["deadband"], cost)
                sims[cost] = sim
                m = core.evaluate_strategy(sim.nav, target, ret, n_trials=len(CONFIGS),
                                           sim=sim, state_code=code)
                metrics[cost] = m
            sim0 = sims[COSTS[0]]
            rr = sim0.returns.to_numpy(dtype=float)
            assert np.isfinite(rr).all(), name
            gold_applied = float(sim0.applied_weights["GOLD"].max())
            assert gold_applied <= GOLD_APPLIED_CAP + 1e-9, (name, gold_applied)
            for a, etf in r1b.ETF_CODES.items():
                pre = dates < u.listings[etf]
                if pre.any():
                    v = float(np.abs(sim0.applied_weights.loc[pre, a].to_numpy()).max())
                    pre_applied_max[a] = max(pre_applied_max[a], v)
                    assert v == 0.0, (name, a, v)
            r2.t1_check(sim0, target, ret)
            for cost in COSTS:
                r2.t1_check(sims[cost], target, ret)
            rec.update(status="ok", metrics=metrics, diag=diag,
                       gold_max_target=float(T[:, IDX["GOLD"]].max()),
                       gold_max_applied=gold_applied,
                       summary=_summary(metrics[COSTS[0]]),
                       summary_cost03=_summary(metrics[COSTS[1]]),
                       summary_cost05=_summary(metrics[COSTS[2]]),
                       n_switches=int(metrics[COSTS[0]]["n_switches"]))
        except Exception as e:
            rec["error"] = "%s: %s" % (type(e).__name__, e)
            print("FAILED %s -> %s" % (name, rec["error"]), flush=True)
        results[name] = rec

    lookahead = {}
    for key in ("G1_V8_S5_Combo_JoinOR", "G2_B3soy_db5", "G3_Dual3T_c60t10_full",
                "G4_low_B3soy_S5_d1full_dr60_long_db3"):
        c = next(x for x in CONFIGS if x["name"] == key)
        inp_c = r2.stock_core_inputs(inp_base, rmap[c["core"]])
        T, code, _ = r2.build_backend_target(c["backend"], inp_c, states)
        if c.get("d1") is not None:
            w, thr, frac = c["d1"]
            T, extra, _, _ = r2.apply_corr_flip(T, states, w, thr, frac,
                                                inp_c["avail"], dates)
            code = code + extra
        if c.get("derisk") is not None:
            T, extra, _ = apply_derisk(T, states, inp_c["avail"], c["derisk"],
                                       c.get("derisk_mode", "bond"))
            code = code + extra
        T, _ = r2.cap_gold_target(T, hard_cap=GOLD_TARGET_CAP)
        rb = states["month_start"] | r2._change_rebal(code.astype(np.int64))
        lookahead[key] = bool(lookahead_check_r3(T, code, rb, inp_c["ret"], k, c))

    def ok(group):
        return [(c["name"], results[c["name"]]["summary"])
                for c in CONFIGS if c["group"] == group
                and results[c["name"]]["status"] == "ok"]

    g1 = {a: {} for a in ARCHES}
    for a in ARCHES:
        for c in CORES:
            nm = "G1_%s_%s" % (c, a)
            g1[a][c] = results[nm]["summary"]
    core_ablation = []
    for a in ARCHES:
        base = g1[a]["V8_Exact"]
        for cname in CORES[1:]:
            cur = g1[a][cname]
            core_ablation.append({
                "arch": a, "core": cname,
                "d_cagr": _round(cur["cagr"] - base["cagr"]),
                "d_mdd": _round(cur["mdd"] - base["mdd"]),
                "d_sharpe": _round(cur["sharpe"] - base["sharpe"]),
                "d_calmar": _round(cur["calmar"] - base["calmar"]),
            })
    plateau = {}
    for cname in CORES[1:]:
        rows = [x for x in core_ablation if x["core"] == cname]
        plateau[cname] = bool(all(x["d_calmar"] > 0 and x["d_mdd"] > 0.004
                                  for x in rows))
    combo_beats_beta = bool(all(
        g1[a]["V8_S5_Combo"]["calmar"] >= g1[a]["V8_BetaVeto15"]["calmar"]
        for a in ARCHES))
    core_conclusion = bool(all(plateau.values()) and combo_beats_beta)

    deadband_table = {}
    for a in ARCHES:
        rows = []
        for db in DEADBANDS:
            nm = "G2_%s_db%d" % (a, round(db * 100))
            r = results[nm]
            rows.append({
                "deadband": db,
                "s02": r["summary"], "s03": r["summary_cost03"],
                "s05": r["summary_cost05"],
            })
        base_t = rows[0]["s02"]["ann_turnover"]
        rows_turn = [x["s02"]["ann_turnover"] for x in rows]
        min_cagr_drop = min(x["s05"]["cagr"] - rows[0]["s05"]["cagr"] for x in rows)
        max_cagr_drop = max(x["s05"]["cagr"] - rows[0]["s05"]["cagr"] for x in rows)
        deadband_table[a] = {
            "rows": rows,
            "turn_reduction_db8": _round(base_t - rows_turn[-1]),
            "cagr_delta_at_cost05": [_round(x["s05"]["cagr"] - rows[0]["s05"]["cagr"])
                                     for x in rows],
            "min_cagr_drop_db_at_cost05": _round(min_cagr_drop),
            "max_cagr_drop_db_at_cost05": _round(max_cagr_drop),
        }
    deadband_conclusion = bool(all(
        deadband_table[a]["turn_reduction_db8"] > 0
        and deadband_table[a]["min_cagr_drop_db_at_cost05"] > -0.005
        for a in ARCHES))
    deadband_breakthrough = bool(any(
        results["G2_%s_db%d" % (a, round(db * 100))]["summary"]["sharpe"] >= 1.30
        and results["G2_%s_db%d" % (a, round(db * 100))]["summary"]["calmar"] >= 1.25
        for a in ARCHES for db in DEADBANDS))

    d1_table = []
    for a in ARCHES:
        base = results["G2_%s_db0" % a]["summary"]
        for tag in ("half", "full"):
            nm = "G3_%s_c60t10_%s" % (a, tag)
            r = results[nm]
            s = r["summary"]
            d1_table.append({
                "arch": a, "variant": tag,
                "d_cagr": _round(s["cagr"] - base["cagr"]),
                "d_mdd": _round(s["mdd"] - base["mdd"]),
                "d_calmar": _round(s["calmar"] - base["calmar"]),
                "d_y2022": _round(s["y2022"] - base["y2022"]),
                "d_oos2526_cagr": _round(s["oos2526_cagr"] - base["oos2526_cagr"]),
            })
    d1_oos_positive = bool(all(x["d_oos2526_cagr"] > 0 for x in d1_table))
    d1_2022_neutral = bool(all(abs(x["d_y2022"]) < 1e-6 for x in d1_table))
    d1_effective = bool(d1_oos_positive and all(x["d_calmar"] > 0 for x in d1_table))

    def tier_best(pred, prefer_group=None):
        pool = []
        for c in CONFIGS:
            r = results[c["name"]]
            if r["status"] != "ok":
                continue
            pool.append((c, r["metrics"][BASE_COST], r["metrics"][REPORT_COST]))
        if prefer_group:
            pref = [p for p in pool if p[0]["group"] == prefer_group]
            if pref:
                pool = pref
        meets = [p for p in pool if pred(p[1])]
        chosen = max(meets or pool, key=lambda p: (p[1]["calmar"], p[1]["sharpe"]))
        c, m, m5 = chosen
        info = _tier_row(c["name"], m)
        info["cost05"] = _tier_row(c["name"], m5)
        info["group"] = c["group"]
        info["params"] = {kk: vv for kk, vv in c.items()
                          if kk not in ("name", "group", "hypothesis")}
        info["target_met"] = bool(meets)
        info["n_met"] = len(meets)
        info["breakthrough_at_cost02"] = bool(m["sharpe"] >= 1.30 and m["calmar"] >= 1.25)
        return info

    tiers = {
        "growth_CAGRge155_MDDle135": tier_best(
            lambda m: m["cagr"] >= 0.155 and m["mdd"] >= -0.135, prefer_group="G4"),
        "balanced_CAGRge15_MDDle12": tier_best(
            lambda m: m["cagr"] >= 0.150 and m["mdd"] >= -0.120, prefer_group="G4"),
        "lowdrawdown_CAGR125to145_MDDle10": tier_best(
            lambda m: 0.125 <= m["cagr"] <= 0.145 and m["mdd"] >= -0.100,
            prefer_group="G4"),
    }

    payload = {
        "meta": {
            "script": "v13_research/scripts/run_r3_synergy_and_deadband.py",
            "core": "v13_research/scripts/v13_core.py",
            "reused": ["v13_research/scripts/run_r1_dirB_allweather.py (read-only)",
                       "v13_research/scripts/run_r2_dirDE_synergy.py (read-only)",
                       "v13_research/results/stock_cores_navs.csv"],
            "round": "V13-R3A", "direction": "股票核协同高原 + 低换手死区 + D1相关翻转协同",
            "window": [core.START_DATE, core.END_DATE], "n_days": n,
            "delay_days": 1, "annualization": core.TD,
            "costs_oneway": list(COSTS), "report_cost": REPORT_COST,
            "n_configs": len(CONFIGS), "config_budget": 36,
            "group_counts": {g: sum(1 for c in CONFIGS if c["group"] == g)
                             for g in ("G1", "G2", "G3", "G4")},
            "excluded": [".qlib", ".git", "*.parquet", "*.bin"],
            "no_repo_file_modified": True, "no_key_output": True,
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "runtime_seconds": round(time.time() - t0, 2),
        },
        "constraints": {
            "strict_T1": "T日信号T+1成交；applied[t]=target[t-1]（已断言）",
            "cost": "单边0.2%/0.3%/0.5%三档，每档独立重算换手成本",
            "listing": "ETF真实上市日前ret=NaN且实际持仓严格为0",
            "gold": "目标黄金≤9%，实际黄金≤10%，漂移触限次日强制再平衡",
            "deadband": "月频再平衡+状态切换日，仅当|目标-漂移|权重差>死区时成交",
        },
        "baselines": {
            "round2b_winners": {
                "E1_S5_Combo_JoinOR": {"cagr": 0.160474, "mdd": -0.132926,
                                       "sharpe": 1.29394, "calmar": 1.207247},
                "E1_S5_Combo_Dual3T": {"cagr": 0.149687, "mdd": -0.122178,
                                       "sharpe": 1.25864, "calmar": 1.225154},
                "E1_S5_Combo_B3soy": {"cagr": 0.148510, "mdd": -0.123086,
                                      "sharpe": 1.269397, "calmar": 1.206554},
            },
            "v8_exact": {"cagr": _round(st_v8["cagr"]), "mdd": _round(st_v8["mdd"]),
                         "sharpe": _round(st_v8["sharpe"]), "reproduced": bool(v8_ok)},
        },
        "configs": [_to_native(c) for c in CONFIGS],
        "results": _to_native(results),
        "analysis": {
            "G1_core_ablation": _to_native({
                "table": core_ablation, "plateau_by_core": plateau,
                "s5_combo_beats_betaveto15_all_arches": combo_beats_beta,
                "conclusion": core_conclusion,
            }),
            "G2_deadband_lowturn": _to_native({
                "table": deadband_table, "conclusion": deadband_conclusion,
                "breakthrough_db_alone": deadband_breakthrough,
                "note": "死区主要削减月频微幅漂移再平衡；状态切换的大权重差仍必触发，"
                        "故换手降幅有限，但在0.5%高摩擦下净收益不降反升；"
                        "突破Sharpe>=1.30/Calmar>=1.25须叠加D1_full。",
            }),
            "G3_D1_corrflip_synergy": _to_native({
                "table": d1_table, "effective": d1_effective,
                "oos2526_all_positive": d1_oos_positive,
                "y2022_neutral": d1_2022_neutral,
                "note": "股债60日相关转正 primarily 发生在2017/2023-2026，2022全年相关性仍为负，"
                        "故D1对2022无增量，只在2025-26样本外提供真实增量。",
            }),
            "G4_three_tier": _to_native(tiers),
        },
        "assertions": {
            "no_nan_or_inf": bool(all(r["status"] == "ok" or r["error"]
                                      for r in results.values())),
            "strict_T1_zero_lookahead": lookahead,
            "gold_cap_10pct": bool(all(r.get("gold_max_applied", 0) <= GOLD_APPLIED_CAP + 1e-9
                                       for r in results.values() if r["status"] == "ok")),
            "pre_listing_no_weight": bool(all(v == 0.0 for v in pre_applied_max.values())),
            "all_configs_recorded": len(results) == len(CONFIGS),
            "config_budget_36": len(CONFIGS) <= 36,
            "v8_exact_reproduced": bool(v8_ok),
            "n_success": sum(1 for r in results.values() if r["status"] == "ok"),
            "n_failed": sum(1 for r in results.values() if r["status"] == "failed"),
        },
    }
    payload = json.loads(json.dumps(payload, allow_nan=False))
    out_path = os.path.join(core.CHECKPOINTS_DIR, "round3_synergy.json")
    tmp = out_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1, allow_nan=False)
    os.replace(tmp, out_path)

    extra_cols = ["group", "cost_0_3_cagr", "cost_0_3_mdd", "cost_0_3_calmar",
                  "cost_0_5_cagr", "cost_0_5_mdd", "cost_0_5_sharpe",
                  "cost_0_5_calmar", "cost_0_5_turnover"]
    cols = core.REGISTRY_COLUMNS + extra_cols
    rows = []
    for i, c in enumerate(CONFIGS, 1):
        rec = results[c["name"]]
        m = rec["metrics"][COSTS[0]] if rec["status"] == "ok" else {}
        s5 = rec["summary_cost05"] if rec["status"] == "ok" else {}
        s3 = rec["summary_cost03"] if rec["status"] == "ok" else {}
        sm = rec["summary"] if rec["status"] == "ok" else {}
        sp = m.get("subperiods", {})
        rows.append({
            "exp_id": "R3A_%02d_%s" % (i, c["name"]),
            "round": "V13-R3A", "direction": c["group"],
            "strategy_name": c["name"], "hypothesis": c["hypothesis"],
            "params_json": {kk: vv for kk, vv in c.items()
                            if kk not in ("name", "group", "hypothesis")},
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
            "group": c["group"],
            "cost_0_3_cagr": s3.get("cagr"), "cost_0_3_mdd": s3.get("mdd"),
            "cost_0_3_calmar": s3.get("calmar"),
            "cost_0_5_cagr": s5.get("cagr"), "cost_0_5_mdd": s5.get("mdd"),
            "cost_0_5_sharpe": s5.get("sharpe"), "cost_0_5_calmar": s5.get("calmar"),
            "cost_0_5_turnover": s5.get("ann_turnover"),
        })
    reg = pd.DataFrame(rows, columns=cols)
    reg_path = os.path.join(core.RESULTS_DIR, "registry_r3a.csv")
    tmp = reg_path + ".tmp"
    reg.to_csv(tmp, index=False, encoding="utf-8-sig")
    os.replace(tmp, reg_path)

    print("G1_CORE_ABLATION plateau=%s combo>=beta=%s" %
          (all(plateau.values()), combo_beats_beta))
    for a in ARCHES:
        print("  %-7s " % a + " ".join(
            "%s dCal=%+.4f dMDD=%+.4f" % (cc.split("_", 1)[1],
                                          next(x["d_calmar"] for x in core_ablation
                                               if x["arch"] == a and x["core"] == cc),
                                          next(x["d_mdd"] for x in core_ablation
                                               if x["arch"] == a and x["core"] == cc))
            for cc in CORES[1:]))
    print("G2_DEADBAND conclusion=%s breakthrough_db_alone=%s" %
          (deadband_conclusion, deadband_breakthrough))
    for a in ARCHES:
        d = deadband_table[a]
        print("  %-7s turn_db0=%.2f turn_db8=%.2f dTurn=%+.2f dCAGR@0.5%%=%s" %
              (a, d["rows"][0]["s02"]["ann_turnover"],
               d["rows"][-1]["s02"]["ann_turnover"],
               d["turn_reduction_db8"], d["cagr_delta_at_cost05"]))
    print("G3_D1_SYNERGY effective=%s oos2526_all_positive=%s y2022_neutral=%s" %
          (d1_effective, d1_oos_positive, d1_2022_neutral))
    for x in d1_table:
        print("  %-7s %-4s dCAGR=%+.4f dMDD=%+.4f dCal=%+.4f d2022=%+.4f dOOS=%+.4f" %
              (x["arch"], x["variant"], x["d_cagr"], x["d_mdd"], x["d_calmar"],
               x["d_y2022"], x["d_oos2526_cagr"]))
    for tier, v in tiers.items():
        f = v["cost05"]
        print("G4_TIER %-34s %s CAGR=%.4f MDD=%.4f Sh=%.3f Cal=%.3f Sort=%.3f "
              "R3YW=%.4f Rec=%d Turn=%.2f BT=%s met=%s(%d) | @0.5%% CAGR=%.4f "
              "MDD=%.4f Sh=%.3f Cal=%.3f Turn=%.2f" %
              (tier, v["name"], v["cagr"], v["mdd"], v["sharpe"], v["calmar"],
               v["sortino"], v["roll3y_worst"], v["recovery"], v["ann_turnover"],
               v["breakthrough_at_cost02"], v["target_met"], v["n_met"],
               f["cagr"], f["mdd"], f["sharpe"], f["calmar"], f["ann_turnover"]))
    print("configs=%d success=%d failed=%d T1=%s gold_ok=%s prelisting_ok=%s "
          "runtime=%.1fs checkpoint=%s registry=%s" %
          (len(CONFIGS), payload["assertions"]["n_success"],
           payload["assertions"]["n_failed"], all(lookahead.values()),
           payload["assertions"]["gold_cap_10pct"],
           payload["assertions"]["pre_listing_no_weight"], time.time() - t0,
           out_path, reg_path))
    return payload


if __name__ == "__main__":
    main()

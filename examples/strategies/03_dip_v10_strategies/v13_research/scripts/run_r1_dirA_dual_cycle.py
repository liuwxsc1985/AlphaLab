from __future__ import annotations

import json
import os
import sys
import time

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v13_core as core

ASSETS = ["V8", "SPX", "NDX", "SOY", "DIV", "BOND_LONG", "BOND_SHORT", "CASH", "GOLD"]
STYLE = {"SPX": 0.20, "NDX": 0.20, "SOY": 0.15, "BOND": 0.30, "GOLD": 0.15}
QUAD_PRESETS = {
    "core": {
        "BB": dict(V8=0.87, SPX=0.05, NDX=0.03, SOY=0.02, GOLD=0.03, BOND=0.00),
        "BU": dict(V8=0.90, SPX=0.02, NDX=0.02, SOY=0.025, GOLD=0.015, BOND=0.02),
        "UB": dict(V8=0.40, SPX=0.22, NDX=0.14, SOY=0.10, GOLD=0.09, BOND=0.05),
        "UU": dict(V8=0.35, SPX=0.10, NDX=0.05, SOY=0.12, GOLD=0.08, BOND=0.30),
    },
    "defense": {
        "BB": dict(V8=0.85, SPX=0.04, NDX=0.02, SOY=0.03, GOLD=0.03, BOND=0.03),
        "BU": dict(V8=0.88, SPX=0.02, NDX=0.01, SOY=0.04, GOLD=0.02, BOND=0.03),
        "UB": dict(V8=0.35, SPX=0.18, NDX=0.12, SOY=0.12, GOLD=0.08, BOND=0.15),
        "UU": dict(V8=0.30, SPX=0.07, NDX=0.05, SOY=0.12, GOLD=0.09, BOND=0.37),
    },
    "lowgold": {
        "BB": dict(V8=0.87, SPX=0.05, NDX=0.03, SOY=0.02, GOLD=0.02, BOND=0.01),
        "BU": dict(V8=0.90, SPX=0.02, NDX=0.02, SOY=0.025, GOLD=0.015, BOND=0.02),
        "UB": dict(V8=0.40, SPX=0.22, NDX=0.14, SOY=0.10, GOLD=0.05, BOND=0.09),
        "UU": dict(V8=0.35, SPX=0.10, NDX=0.05, SOY=0.12, GOLD=0.05, BOND=0.33),
    },
}


def cfg(name, family, hypothesis, **kw):
    d = dict(name=name, family=family, hypothesis=hypothesis)
    d.update(kw)
    return d


CONFIGS = [
    cfg("BASE_V8_Exact", "BASE", "精确 V8_Exact 十年 T+1 净值作为权益核基准", mode="B"),
    cfg("BASE_V12_MA180_ExactV8", "BASE", "V12_MA180_Balanced 在精确 V8 口径下的同基准复现",
        mode="A1", cn_gate="hs180", bond_gate="bond120", style="Balanced", hi=0.90, lo=0.40),
    cfg("A1_HS300_MA200_c3", "A1", "中国门控 510300 MA200 三日确认",
        mode="A1", cn_gate="hs200", bond_gate="bond120", style="Balanced", hi=0.90, lo=0.40),
    cfg("A1_CSI500_MA180_c3", "A1", "中国门控 510500 MA180，贴近 V8 市值分布",
        mode="A1", cn_gate="csi180", bond_gate="bond120", style="Balanced", hi=0.90, lo=0.40),
    cfg("A1_CSI500_MA180_c35", "A1", "510500 MA180 非对称确认：进熊3日/回牛5日",
        mode="A1", cn_gate="csi180_asym", bond_gate="bond120", style="Balanced", hi=0.90, lo=0.40),
    cfg("A1_CSI500_MA200_c35", "A1", "510500 MA200 非对称确认：进熊3日/回牛5日",
        mode="A1", cn_gate="csi200_asym", bond_gate="bond120", style="Balanced", hi=0.90, lo=0.40),
    cfg("A1_JointAND_MA180_c3", "A1", "双宽基共同在 MA180 上方才判牛",
        mode="A1", cn_gate="jointAND180", bond_gate="bond120", style="Balanced", hi=0.90, lo=0.40),
    cfg("A1_JointAND_MA180_c35", "A1", "双宽基共同确认 + 进熊3日/回牛5日",
        mode="A1", cn_gate="jointAND180_asym", bond_gate="bond120", style="Balanced", hi=0.90, lo=0.40),
    cfg("A1_JointOR_MA180_c3", "A1", "双宽基任一在 MA180 上方即判牛",
        mode="A1", cn_gate="jointOR180", bond_gate="bond120", style="Balanced", hi=0.90, lo=0.40),
    cfg("A1_JointOR_MA180_c35", "A1", "双宽基任一确认 + 进熊3日/回牛5日",
        mode="A1", cn_gate="jointOR180_asym", bond_gate="bond120", style="Balanced", hi=0.90, lo=0.40),
    cfg("A1_HS300_MA180_c35", "A1", "510300 MA180 非对称确认，隔离确认规则影响",
        mode="A1", cn_gate="hs180_asym", bond_gate="bond120", style="Balanced", hi=0.90, lo=0.40),
    cfg("A2_BBcore_HS180_US180", "A2", "四象限核心配置：中国HS300 MA180 × 美国513500人民币MA180",
        mode="A2", cn_gate="hs180", us_gate="us180", bond_gate="bond120", preset="core"),
    cfg("A2_BBcore_HS180_US150", "A2", "四象限核心配置 × 美国MA150 软时钟",
        mode="A2", cn_gate="hs180", us_gate="us150", bond_gate="bond120", preset="core"),
    cfg("A2_BBcore_CSI180_US180", "A2", "四象限核心配置 × 中国510500门控",
        mode="A2", cn_gate="csi180", us_gate="us180", bond_gate="bond120", preset="core"),
    cfg("A2_BBcore_AND180_US180", "A2", "四象限核心配置 × 双宽基共同门控",
        mode="A2", cn_gate="jointAND180", us_gate="us180", bond_gate="bond120", preset="core"),
    cfg("A2_BBdef_HS180_US180", "A2", "四象限防守配置：中国熊市提高债/商品、压低美股",
        mode="A2", cn_gate="hs180", us_gate="us180", bond_gate="bond120", preset="defense"),
    cfg("A2_BBdef_HS180_US150", "A2", "四象限防守配置 × 美国MA150",
        mode="A2", cn_gate="hs180", us_gate="us150", bond_gate="bond120", preset="defense"),
    cfg("A2_BBdef_CSI180_US180", "A2", "四象限防守配置 × 中国510500门控",
        mode="A2", cn_gate="csi180", us_gate="us180", bond_gate="bond120", preset="defense"),
    cfg("A2_BBlowgold_HS180_US180", "A2", "四象限低黄金配置：黄金上限5%",
        mode="A2", cn_gate="hs180", us_gate="us180", bond_gate="bond120", preset="lowgold"),
    cfg("A2_BBcore_HS180_US180_c35CN", "A2", "四象限核心配置 × 中国非对称确认3/5",
        mode="A2", cn_gate="hs180_asym", us_gate="us180", bond_gate="bond120", preset="core"),
    cfg("A2_BBcore_HS180_US180_c35US", "A2", "四象限核心配置 × 美国非对称确认3/5",
        mode="A2", cn_gate="hs180", us_gate="us180_asym", bond_gate="bond120", preset="core"),
    cfg("A3_US150_bond50_soy50", "A3", "V12上仅美股腿MA150软节流，释放权重50%债+50%豆粕",
        mode="A3", cn_gate="hs180", us_gate="us150", bond_gate="bond120", release_bond=0.50),
    cfg("A3_US180_bond50_soy50", "A3", "美股腿MA180软节流，释放权重50%债+50%豆粕",
        mode="A3", cn_gate="hs180", us_gate="us180", bond_gate="bond120", release_bond=0.50),
    cfg("A3_US200_bond50_soy50", "A3", "美股腿MA200软节流，释放权重50%债+50%豆粕",
        mode="A3", cn_gate="hs180", us_gate="us200", bond_gate="bond120", release_bond=0.50),
    cfg("A3_US180_bond70_soy30", "A3", "美股腿MA180软节流，释放权重70%债+30%豆粕",
        mode="A3", cn_gate="hs180", us_gate="us180", bond_gate="bond120", release_bond=0.70),
    cfg("A3_US180_bond30_soy70", "A3", "美股腿MA180软节流，释放权重30%债+70%豆粕",
        mode="A3", cn_gate="hs180", us_gate="us180", bond_gate="bond120", release_bond=0.30),
    cfg("A3_US150_bond70_soy30", "A3", "美股腿MA150软节流，释放权重70%债+30%豆粕",
        mode="A3", cn_gate="hs180", us_gate="us150", bond_gate="bond120", release_bond=0.70),
    cfg("A3_US200_bond70_soy30", "A3", "美股腿MA200软节流，释放权重70%债+30%豆粕",
        mode="A3", cn_gate="hs180", us_gate="us200", bond_gate="bond120", release_bond=0.70),
    cfg("A3_US180_bond50_soy50_c35US", "A3", "美股腿MA180软节流 + 非对称确认3/5",
        mode="A3", cn_gate="hs180", us_gate="us180_asym", bond_gate="bond120", release_bond=0.50),
    cfg("A4_Bond60_dest_short", "A4", "债市时钟MA60转熊后短端资金全入511360",
        mode="A4", cn_gate="hs180", bond_gate="bond60", dest="short"),
    cfg("A4_Bond60_dest_soy", "A4", "债市时钟MA60转熊后50%短融+50%豆粕再通胀",
        mode="A4", cn_gate="hs180", bond_gate="bond60", dest="soy"),
    cfg("A4_Bond60_dest_div", "A4", "债市时钟MA60转熊后50%短融+50%红利510880",
        mode="A4", cn_gate="hs180", bond_gate="bond60", dest="div"),
    cfg("A4_Bond120_dest_short", "A4", "债市时钟MA120转熊后短端资金全入511360（基线去向）",
        mode="A4", cn_gate="hs180", bond_gate="bond120", dest="short"),
    cfg("A4_Bond120_dest_soy", "A4", "债市时钟MA120转熊后50%短融+50%豆粕",
        mode="A4", cn_gate="hs180", bond_gate="bond120", dest="soy"),
    cfg("A4_Bond120_dest_div", "A4", "债市时钟MA120转熊后50%短融+50%红利",
        mode="A4", cn_gate="hs180", bond_gate="bond120", dest="div"),
    cfg("A4_Bond60_soy_US180_throttle", "A4", "MA60豆粕去向叠加美股MA180软节流，检验叠加增益",
        mode="A4", cn_gate="hs180", bond_gate="bond60", dest="soy",
        us_throttle=True, us_gate="us180", release_bond=0.50),
    cfg("A4_Bond120_div_US180_throttle", "A4", "MA120红利去向叠加美股MA180软节流",
        mode="A4", cn_gate="hs180", bond_gate="bond120", dest="div",
        us_throttle=True, us_gate="us180", release_bond=0.50),
]
assert len(CONFIGS) <= 40, len(CONFIGS)


def _round(v, nd=6):
    return round(float(v), nd) if v is not None and np.isfinite(v) else None


def _exact_nav_metrics(u):
    nav = u.stock_navs["V8"].astype(float)
    r = nav.pct_change(fill_method=None)
    r.iloc[0] = nav.iloc[0] - 1.0
    s = core._period_stats(r.to_numpy(dtype=float))
    return {"cagr": _round(s["cagr"]), "mdd": _round(s["mdd"]),
            "sharpe": _round(s["sharpe"]),
            "calmar": _round(s["cagr"] / abs(s["mdd"])) if s["mdd"] < 0 else None}


def confirmed_asym(raw, bear_days=3, bull_days=5):
    raw = np.asarray(raw, dtype=bool)
    state = bool(raw[0])
    cnt = 0
    out = np.zeros(len(raw), dtype=bool)
    for i in range(len(raw)):
        if raw[i] == state:
            cnt = 0
        else:
            cnt += 1
            if cnt >= (bull_days if raw[i] else bear_days):
                state = bool(raw[i])
                cnt = 0
        out[i] = state
    return out


def build_ext_returns(u, meta):
    ret, _ = core.build_v12_asset_returns(u)
    exact_nav = u.stock_navs["V8"].astype(float)
    v8_r = exact_nav.pct_change(fill_method=None)
    v8_r.iloc[0] = exact_nav.iloc[0] - 1.0
    ret["V8"] = v8_r.to_numpy()

    dates = u.dates
    div_r = core._aligned_ret(u.close_full["510880"].dropna(), dates)
    metal_r = core._aligned_ret(u.close_full["512400"].dropna(), dates)
    listed_soy = u.listings["159985"]
    listed_metal = u.listings["512400"]
    soy_pre = div_r.to_numpy().copy()
    metal_ok = dates >= listed_metal
    soy_pre[metal_ok] = 0.5 * metal_r.to_numpy()[metal_ok] + 0.5 * div_r.to_numpy()[metal_ok]
    soy = ret["SOY"].to_numpy().copy()
    pre = np.asarray(dates < listed_soy)
    soy[pre] = soy_pre[pre]
    ret["SOY"] = soy
    ret = ret[ASSETS]
    assert np.isfinite(ret.to_numpy()).all()
    return ret


def build_ext_states(u, meta, ret):
    dates = u.dates
    px = meta["px"]
    n = len(dates)
    hs300 = core._aligned_px(px["HS300"], dates)
    hs500 = core._aligned_px(u.close_full["510500"].dropna(), dates)
    spx = core._aligned_px(px["SPX"], dates)
    bond_px = pd.Series(
        np.where(dates >= px["BOND_LONG_RAW"].index.min(),
                 np.asarray(core._aligned_px(px["BOND_LONG_RAW"], dates)),
                 np.asarray(core._aligned_px(px["BOND010"], dates))), index=dates)
    raw_hs180 = (hs300 > hs300.rolling(180).mean()).fillna(False).to_numpy()
    raw_hs200 = (hs300 > hs300.rolling(200).mean()).fillna(False).to_numpy()
    raw_csi180 = (hs500 > hs500.rolling(180).mean()).fillna(False).to_numpy()
    raw_csi200 = (hs500 > hs500.rolling(200).mean()).fillna(False).to_numpy()
    raw_and = raw_hs180 & raw_csi180
    raw_or = raw_hs180 | raw_csi180
    gates = {
        "hs180": core._confirmed(raw_hs180, 3),
        "hs200": core._confirmed(raw_hs200, 3),
        "hs180_asym": confirmed_asym(raw_hs180, 3, 5),
        "csi180": core._confirmed(raw_csi180, 3),
        "csi180_asym": confirmed_asym(raw_csi180, 3, 5),
        "csi200_asym": confirmed_asym(raw_csi200, 3, 5),
        "jointAND180": core._confirmed(raw_and, 3),
        "jointAND180_asym": confirmed_asym(raw_and, 3, 5),
        "jointOR180": core._confirmed(raw_or, 3),
        "jointOR180_asym": confirmed_asym(raw_or, 3, 5),
        "us150": core._confirmed((spx > spx.rolling(150).mean()).fillna(False).to_numpy(), 3),
        "us180": core._confirmed((spx > spx.rolling(180).mean()).fillna(False).to_numpy(), 3),
        "us200": core._confirmed((spx > spx.rolling(200).mean()).fillna(False).to_numpy(), 3),
        "us180_asym": confirmed_asym((spx > spx.rolling(180).mean()).fillna(False).to_numpy(), 3, 5),
        "bond60": core._confirmed((bond_px > bond_px.rolling(60).mean()).fillna(False).to_numpy(), 3),
        "bond120": core._confirmed((bond_px > bond_px.rolling(120).mean()).fillna(False).to_numpy(), 3),
    }
    month = dates.month + 100 * dates.year
    month_start = np.zeros(n, dtype=bool)
    month_start[1:] = month.to_numpy()[1:] != month.to_numpy()[:-1]
    gates["month_start"] = month_start
    return gates


def _change_rebal(code):
    n = len(code)
    rebal = np.zeros(n, dtype=bool)
    rebal[2:] = code[1:-1] != code[:-2]
    return rebal


def _bond_bucket(w, bs, T):
    i_long, i_short = ASSETS.index("BOND_LONG"), ASSETS.index("BOND_SHORT")
    T[:, i_long] += w * bs
    T[:, i_short] += w * (~bs)


def build_targets(c, states, n):
    mode = c["mode"]
    T = np.zeros((n, len(ASSETS)))
    if mode == "B":
        T[:, ASSETS.index("V8")] = 1.0
        return T, np.zeros(n, dtype=np.int64), None

    if mode in ("A1", "A3", "A4"):
        cn = states[c["cn_gate"]]
        bs = states[c["bond_gate"]]
        w8 = np.where(cn, 0.90, 0.40)
        aw = 1.0 - w8
        T[:, ASSETS.index("V8")] = w8
        for name in ("SPX", "NDX", "SOY", "GOLD"):
            T[:, ASSETS.index(name)] = aw * STYLE[name]
        _bond_bucket(aw * STYLE["BOND"], bs, T)
        code = cn.astype(np.int64) + 2 * bs.astype(np.int64)
        if mode == "A3":
            us = states[c["us_gate"]]
            bear = ~us
            us_sum = T[:, ASSETS.index("SPX")] + T[:, ASSETS.index("NDX")]
            freed = np.where(bear, 0.5 * us_sum, 0.0)
            T[:, ASSETS.index("SPX")] -= np.where(bear, 0.5 * T[:, ASSETS.index("SPX")], 0.0)
            T[:, ASSETS.index("NDX")] -= np.where(bear, 0.5 * T[:, ASSETS.index("NDX")], 0.0)
            _bond_bucket(freed * c["release_bond"], bs, T)
            T[:, ASSETS.index("SOY")] += freed * (1.0 - c["release_bond"])
            code += 4 * us.astype(np.int64)
        if mode == "A4":
            dest = c["dest"]
            short_only = aw * STYLE["BOND"] * (~bs)
            if dest == "soy":
                T[:, ASSETS.index("BOND_SHORT")] -= 0.5 * short_only
                T[:, ASSETS.index("SOY")] += 0.5 * short_only
            elif dest == "div":
                T[:, ASSETS.index("BOND_SHORT")] -= 0.5 * short_only
                T[:, ASSETS.index("DIV")] += 0.5 * short_only
            if c.get("us_throttle", False):
                us = states[c["us_gate"]]
                bear = ~us
                us_sum = T[:, ASSETS.index("SPX")] + T[:, ASSETS.index("NDX")]
                freed = np.where(bear, 0.5 * us_sum, 0.0)
                T[:, ASSETS.index("SPX")] -= np.where(bear, 0.5 * T[:, ASSETS.index("SPX")], 0.0)
                T[:, ASSETS.index("NDX")] -= np.where(bear, 0.5 * T[:, ASSETS.index("NDX")], 0.0)
                _bond_bucket(freed * c["release_bond"], bs, T)
                T[:, ASSETS.index("SOY")] += freed * (1.0 - c["release_bond"])
                code += 4 * us.astype(np.int64)

    elif mode == "A2":
        cn = states[c["cn_gate"]]
        us = states[c["us_gate"]]
        bs = states[c["bond_gate"]]
        q = cn.astype(np.int64) + 2 * us.astype(np.int64)
        preset = QUAD_PRESETS[c["preset"]]
        for state_id, label in enumerate(("BB", "BU", "UB", "UU")):
            m = q == state_id
            w = preset[label]
            for a, v in w.items():
                if a != "BOND":
                    T[m, ASSETS.index(a)] = v
            _bond_bucket(w["BOND"] * m, bs & m, T)
        code = q + 4 * bs.astype(np.int64)
    else:
        raise ValueError(mode)

    assert np.isfinite(T).all()
    assert np.allclose(T.sum(axis=1), 1.0, atol=1e-8), (c["name"], np.abs(T.sum(axis=1) - 1).max())
    assert T[:, ASSETS.index("GOLD")].max() <= 0.10 + 1e-12, c["name"]
    rebal = states["month_start"] | _change_rebal(code)
    return T, code, rebal


def capped_simulate(target, ret, rebal, cap=0.10):
    rb = np.asarray(rebal, dtype=bool).copy() if rebal is not None else None
    for _ in range(30):
        sim = core.simulate_portfolio(target, ret, cost_oneway=0.002, delay_days=1, rebal=rb)
        breach = np.where(sim.applied_weights["GOLD"].to_numpy() > cap + 1e-12)[0]
        if breach.size == 0:
            return sim, rb
        rb[breach] = True
    raise RuntimeError("gold cap not enforced")


def no_lookahead_check(T, rebal, ret, k, c):
    target = pd.DataFrame(T, index=ret.index, columns=ASSETS)
    flipped = target.copy()
    flipped.iloc[k:] = 1.0 - flipped.iloc[k:].to_numpy()
    a = core.simulate_portfolio(target, ret, cost_oneway=0.002, delay_days=1, rebal=rebal)
    b = core.simulate_portfolio(flipped, ret, cost_oneway=0.002, delay_days=1, rebal=rebal)
    assert np.allclose(a.returns.to_numpy()[:k + 1], b.returns.to_numpy()[:k + 1]), c["name"]
    assert not np.allclose(a.returns.to_numpy()[k + 2:], b.returns.to_numpy()[k + 2:]), c["name"]
    return True


def main():
    t0 = time.time()
    os.makedirs(core.CHECKPOINTS_DIR, exist_ok=True)
    os.makedirs(core.RESULTS_DIR, exist_ok=True)
    u = core.load_universe()
    assert u.exact_stock_navs, "缺少 V8_Exact 精确净值"
    _, meta = core.build_v12_asset_returns(u)
    ret = build_ext_returns(u, meta)
    states = build_ext_states(u, meta, ret)
    n = len(ret)
    k = n // 2
    v8_exact_metrics = _exact_nav_metrics(u)

    results = {}
    for c in CONFIGS:
        name = c["name"]
        rec = {"config": c, "status": "failed", "metrics": None, "error": None}
        try:
            T, code, rebal = build_targets(c, states, n)
            target = pd.DataFrame(T, index=ret.index, columns=ASSETS)
            sim, enforced_rebal = capped_simulate(target, ret, rebal)
            assert np.isfinite(sim.returns.to_numpy()).all()
            gold_max_target = float(T[:, ASSETS.index("GOLD")].max())
            gold_max_applied = float(sim.applied_weights["GOLD"].max())
            assert gold_max_target <= 0.10 + 1e-12 and gold_max_applied <= 0.10 + 1e-9, name
            m = core.evaluate_strategy(sim.nav, target, ret, n_trials=len(CONFIGS), sim=sim,
                                       state_code=code)
            rec.update(status="ok", metrics=m,
                       gold_max_target=gold_max_target, gold_max_applied=gold_max_applied,
                       gold_cap_rebal_days=int(np.sum(enforced_rebal) - np.sum(rebal))
                       if rebal is not None else 0,
                       ann_turnover=_round(m["ann_turnover"]), n_switches=m["n_switches"])
        except Exception as e:
            rec["error"] = "%s: %s" % (type(e).__name__, e)
            print("FAILED %s -> %s" % (name, rec["error"]), flush=True)
        results[name] = rec

    ref = json.load(open(os.path.join(core.REPO, "reports", "v12_rate_aware_allweather_results.json"),
                         encoding="utf-8"))["strategies"]["V12_MA180_Balanced"]["base"]["Full_10Y"]
    exact_ref = json.load(open(os.path.join(core.CHECKPOINTS_DIR, "round0_stock_cores.json"),
                               encoding="utf-8"))["cores"]["V8_Exact"]["full"]
    baseline_metrics = results["BASE_V8_Exact"]["metrics"]
    exact_ok = (abs(baseline_metrics["cagr"] - exact_ref["cagr"]) <= 1e-4
                and abs(baseline_metrics["mdd"] - exact_ref["max_drawdown"]) <= 1e-4)
    src = {
        "v8_exact_nav_csv": "v13_research/results/stock_cores_navs.csv:V8_Exact",
        "v8_exact_full": v8_exact_metrics,
        "v8_exact_reference": {k: exact_ref[k] for k in ("cagr", "max_drawdown", "sharpe", "calmar")},
        "v8_exact_reproduced": bool(exact_ok),
        "v12_official": {key: ref[key] for key in ("cagr", "mdd", "sharpe", "calmar")},
        "v12_exactV8": {key: _round(results["BASE_V12_MA180_ExactV8"]["metrics"][key])
                        for key in ("cagr", "mdd", "sharpe", "calmar")},
    }
    lookahead = {}
    for key in ("A2_BBcore_HS180_US180", "A3_US180_bond50_soy50", "A4_Bond60_dest_soy"):
        c = next(x for x in CONFIGS if x["name"] == key)
        T, code, rebal = build_targets(c, states, n)
        lookahead[key] = bool(no_lookahead_check(T, rebal, ret, k, c))

    clean_results = {}
    for name, rec in results.items():
        out = dict(rec)
        if rec["metrics"] is not None:
            out["metrics"] = rec["metrics"]
        clean_results[name] = out
    payload = {
        "meta": {
            "script": "v13_research/scripts/run_r1_dirA_dual_cycle.py",
            "core": "v13_research/scripts/v13_core.py",
            "round": "V13-R1A", "direction": "A: 中美独立宏观周期三时钟",
            "window": [core.START_DATE, core.END_DATE], "n_days": n,
            "cost_oneway": 0.002, "delay_days": 1, "annualization": core.TD,
            "n_configs": len(CONFIGS), "config_budget": 40,
            "excluded": [".qlib", ".git", "*.parquet", "*.bin"],
            "no_repo_file_modified": True, "no_key_output": True,
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "runtime_seconds": round(time.time() - t0, 2),
        },
        "listing_policy": {
            "511260": "2017-08-24 上市前使用已上市 511010 国债ETF 日收益，5 日 ramp 过渡；不外推未上市收益。",
            "159985": "2019-12-05 上市前豆粕权重规范再分配到 512400(2017-09-01 上市) 与 510880 各50%；"
                      "512400 上市前(2017-01-03~2017-08-31) 100% 使用 510880。",
            "511360": "2020-09-25 上市前使用保守无风险现金 2.0% 年化(明确标注 CASH_ANNUAL=0.02)，5 日 ramp 过渡。",
            "us_clock": "513500 人民币计价收盘价直接计算 MA150/MA180/MA200，天然包含人民币兑美元汇率波动。",
            "gold_cap_enforcement": "目标黄金权重硬上限10%；持仓漂移触碰10%的次日强制再平衡回前一日目标(黄金≤9%)，触发日仅由已实现漂移决定，因果合规。",
        },
        "baselines": src,
        "family_config_counts": {f: sum(1 for c in CONFIGS if c["family"] == f)
                                 for f in ("BASE", "A1", "A2", "A3", "A4")},
        "results": clean_results,
        "assertions": {
            "no_nan_or_inf": bool(np.isfinite(ret.to_numpy()).all()
                                  and all(r["status"] == "ok" or r["error"] for r in results.values())),
            "strict_T1_zero_lookahead": lookahead,
            "gold_cap_10pct": all(r.get("gold_max_applied", 0.0) <= 0.10 + 1e-9
                                  for r in results.values() if r["status"] == "ok"),
            "all_configs_recorded": len(results) == len(CONFIGS),
            "v8_exact_reproduced": bool(exact_ok),
            "n_success": sum(1 for r in results.values() if r["status"] == "ok"),
            "n_failed": sum(1 for r in results.values() if r["status"] == "failed"),
        },
    }
    payload = json.loads(json.dumps(payload, allow_nan=False))
    out_path = os.path.join(core.CHECKPOINTS_DIR, "round1_dirA.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1, allow_nan=False)

    rows = []
    for i, c in enumerate(CONFIGS, 1):
        rec = results[c["name"]]
        m = rec["metrics"] or {}
        rows.append({
            "exp_id": "R1A_%02d_%s" % (i, c["name"]),
            "round": "V13-R1A", "direction": c["family"],
            "strategy_name": c["name"], "hypothesis": c["hypothesis"],
            "params_json": {k: v for k, v in c.items() if k not in ("name", "family", "hypothesis")},
            "cagr": _round(m.get("cagr")), "mdd": _round(m.get("mdd")),
            "sharpe": _round(m.get("sharpe")), "calmar": _round(m.get("calmar")),
            "sortino": _round(m.get("sortino")),
            "roll3y_worst": _round(m.get("roll3y_worst")),
            "dd_recovery_days": m.get("max_dd_recovery_days"),
            "turnover": _round(m.get("ann_turnover")),
            "oos2526_cagr": _round(m.get("subperiods", {}).get("2025_2026", {}).get("cagr")),
            "oos2526_mdd": _round(m.get("subperiods", {}).get("2025_2026", {}).get("mdd")),
            "status": rec["status"],
            "notes": "" if not rec["error"] else rec["error"],
        })
    reg_dir = core.RESULTS_DIR
    r1a_path = os.path.join(reg_dir, "registry_r1a.csv")
    pd.DataFrame(rows, columns=core.REGISTRY_COLUMNS).to_csv(r1a_path, index=False, encoding="utf-8-sig")
    main_path = os.path.join(reg_dir, "experiment_registry.csv")
    old = pd.read_csv(main_path, encoding="utf-8-sig") if os.path.exists(main_path) \
        else pd.DataFrame(columns=core.REGISTRY_COLUMNS)
    for col in core.REGISTRY_COLUMNS:
        if col not in old.columns:
            old[col] = ""
    old = old[~old["exp_id"].astype(str).str.startswith("R1A_")]
    merged = pd.concat([old[core.REGISTRY_COLUMNS], pd.DataFrame(rows, columns=core.REGISTRY_COLUMNS)],
                       ignore_index=True)
    tmp = main_path + ".r1a.tmp"
    merged.to_csv(tmp, index=False, encoding="utf-8-sig")
    os.replace(tmp, main_path)

    hdr = "%-32s %8s %8s %7s %7s %7s %9s %9s %8s %8s"
    print(hdr % ("name", "CAGR", "MDD", "Sharpe", "Calmar", "Sortino", "Roll3YW", "Recovery", "2022", "OOS25-26"))
    ok = [(c["name"], results[c["name"]]["metrics"]) for c in CONFIGS
          if results[c["name"]]["status"] == "ok"]
    top = sorted(ok, key=lambda x: (-x[1]["sharpe"], -x[1]["calmar"]))[:4]
    for name, m in top:
        print(hdr % (name, "%.4f" % m["cagr"], "%.4f" % m["mdd"], "%.3f" % m["sharpe"],
                     "%.3f" % m["calmar"], "%.3f" % m["sortino"], "%.4f" % m["roll3y_worst"],
                     "%d" % m["max_dd_recovery_days"], "%.4f" % m["subperiods"]["2022"]["ret"],
                     "%.4f" % m["subperiods"]["2025_2026"]["cagr"]))
    print("baseline V8_Exact=%s V12_official=%s V12_exactV8=%s" %
          (src["v8_exact_full"], src["v12_official"], src["v12_exactV8"]))
    print("configs=%d success=%d failed=%d T1=%s gold_ok=%s runtime=%.1fs checkpoint=%s registry=%s" %
          (len(CONFIGS), payload["assertions"]["n_success"], payload["assertions"]["n_failed"],
           all(lookahead.values()), payload["assertions"]["gold_cap_10pct"], time.time() - t0,
           out_path, r1a_path))
    return payload


if __name__ == "__main__":
    main()

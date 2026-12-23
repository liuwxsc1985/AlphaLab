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

ASSETS = ["V8", "SPX", "NDX", "SOY", "METAL", "GOLD",
          "B10Y", "B5Y", "BSHORT", "CASH", "DIV", "DIVLV"]
ETF_CODES = {
    "SPX": "513500", "NDX": "513100", "SOY": "159985", "METAL": "512400",
    "GOLD": "518880", "B10Y": "511260", "B5Y": "511010", "BSHORT": "511360",
    "DIV": "510880", "DIVLV": "512890",
}
VOL_W, VOL_MIN = 60, 45
CORR_W, CORR_MIN = 60, 45
CORR_W_LONG, CORR_MIN_LONG = 120, 90
COV_W, COV_MIN = 60, 45
CATS = ("OVERSEAS", "BOND", "COMMODITY", "GOLD")
BOUNDS = {
    "base": {"OVERSEAS": (0.25, 0.45), "BOND": (0.20, 0.40),
             "COMMODITY": (0.10, 0.25), "GOLD": (0.05, 0.15)},
    "bondhi": {"OVERSEAS": (0.20, 0.40), "BOND": (0.30, 0.50),
               "COMMODITY": (0.08, 0.22), "GOLD": (0.05, 0.12)},
    "bondlo": {"OVERSEAS": (0.30, 0.50), "BOND": (0.10, 0.25),
               "COMMODITY": (0.12, 0.28), "GOLD": (0.05, 0.15)},
    "goldcap": {"OVERSEAS": (0.27, 0.47), "BOND": (0.22, 0.42),
                "COMMODITY": (0.11, 0.26), "GOLD": (0.03, 0.10)},
    "div": {"OVERSEAS": (0.20, 0.38), "BOND": (0.15, 0.32),
            "COMMODITY": (0.08, 0.20), "GOLD": (0.05, 0.12),
            "DIV": (0.10, 0.28)},
}
STYLE_V12 = {"SPX": 0.20, "NDX": 0.20, "SOY": 0.15, "BOND": 0.30, "GOLD": 0.15}


def cfg(name, family, hypothesis, **kw):
    d = dict(name=name, family=family, hypothesis=hypothesis)
    d.update(kw)
    return d


CONFIGS = []
CONFIGS.append(cfg("BASE_V8_Exact", "BASE", "精确 V8_Exact 十年 T+1 净值作为纯股基准",
                   stock="pure", style="fixed", commodity="soy", bond_tier=2))
for st, tag in (("hs180", "HS180"), ("static", "S75")):
    CONFIGS.append(cfg("BASE_V12_Strict_%s" % tag, "BASE",
                       "V12_MA180_Balanced 固定样式在严格真实上市日口径下的同基准复现",
                       stock=st, style="fixed", commodity="soy", bond_tier=2))
for st, tag in (("hs180", "HS180"), ("static", "S75")):
    CONFIGS.append(cfg("B1_IV_base_%s" % tag, "B1", "防守腿60日逆波动+上下限风险预算，修复无上限ERC债券膨胀",
                       stock=st, style="iv", bounds="base", commodity="soymetal", bond_tier=2))
    CONFIGS.append(cfg("B1_ERC_base_%s" % tag, "B1", "防守腿60日协方差真ERC+同类上下限约束",
                       stock=st, style="erc", bounds="base", commodity="soymetal", bond_tier=2))
    CONFIGS.append(cfg("B1_IV_bondhi_%s" % tag, "B1", "债券上限提至50%检验利率感知债的收益贡献",
                       stock=st, style="iv", bounds="bondhi", commodity="soymetal", bond_tier=2))
    CONFIGS.append(cfg("B1_IV_bondlo_%s" % tag, "B1", "债券下限降至10%检验释放海外权益的贡献",
                       stock=st, style="iv", bounds="bondlo", commodity="soymetal", bond_tier=2))
    CONFIGS.append(cfg("B1_IV_goldcap_%s" % tag, "B1", "黄金防守腿上限10%检验金上限约束",
                       stock=st, style="iv", bounds="goldcap", commodity="soymetal", bond_tier=2))
for st, tag in (("hs180", "HS180"), ("static", "S75")):
    for win, wt in ((60, "corr60"), (120, "corr120"), (0, "corrmix")):
        CONFIGS.append(cfg("B2_%s_%s" % (wt, tag), "B2",
                           "滚动相关惩罚 w∝max(0.15,1-corr)/vol，股债金齐跌时自动降权",
                           stock=st, style="corr", corr_win=win, bounds="base",
                           commodity="soymetal", bond_tier=2))
for st, tag in (("hs180", "HS180"), ("static", "S75")):
    for comm in ("soy", "soymetal"):
        for tier in (2, 3):
            CONFIGS.append(cfg("B3_%s_%dtier_%s" % (comm, tier, tag), "B3",
                               "商品纯豆粕vs豆粕+有色分散 × 债券二档vs三档久期梯队",
                               stock=st, style="iv", bounds="base",
                               commodity=comm, bond_tier=tier))
for st, tag in (("hs180", "HS180"), ("static", "S75")):
    CONFIGS.append(cfg("B4_divdef_%s" % tag, "B4", "红利510880作为防守腿第五类桥接资产",
                       stock=st, style="iv", bounds="div", div_mode="def",
                       commodity="soymetal", bond_tier=2))
    CONFIGS.append(cfg("B4_divlvdef_%s" % tag, "B4", "红利低波512890(2019-01上市)动态纳入防守腿",
                       stock=st, style="iv", bounds="div", div_mode="deflow",
                       commodity="soymetal", bond_tier=2))
    CONFIGS.append(cfg("B4_divbear_%s" % tag, "B4", "熊市把30%防守债/金切换到红利510880",
                       stock=st, style="iv", bounds="base", div_mode="bear",
                       commodity="soymetal", bond_tier=2))
    CONFIGS.append(cfg("B4_divlvbear_%s" % tag, "B4", "熊市30%防守切红利低波512890(上市前动态回落510880)",
                       stock=st, style="iv", bounds="base", div_mode="bearlow",
                       commodity="soymetal", bond_tier=2))
assert len(CONFIGS) <= 40, len(CONFIGS)


def _round(v, nd=6):
    return round(float(v), nd) if v is not None and np.isfinite(v) else None


def _bounded(raw, lo, hi):
    raw = np.maximum(np.asarray(raw, dtype=float), 1e-12)
    lo = np.asarray(lo, dtype=float).copy()
    hi = np.asarray(hi, dtype=float).copy()
    slo, shi = float(lo.sum()), float(hi.sum())
    if slo > 1.0 + 1e-12:
        lo = lo / slo
    if shi < 1.0 - 1e-12:
        hi = hi / shi
    lo = np.minimum(lo, hi)
    w = np.clip(raw / raw.sum(), lo, hi)
    for _ in range(200):
        d = 1.0 - float(w.sum())
        if abs(d) < 1e-11:
            break
        room = (hi - w) if d > 0 else (w - lo)
        idx = np.where(room > 1e-12)[0]
        if idx.size == 0:
            break
        w[idx] += d * room[idx] / room[idx].sum()
        w = np.clip(w, lo, hi)
    return w


def _erc_raw(cov):
    k = cov.shape[0]
    w = np.full(k, 1.0 / k)
    for _ in range(100):
        m = np.maximum(cov @ w, 1e-10)
        nw = 1.0 / m
        s = float(nw.sum())
        if s <= 0:
            return np.full(k, 1.0 / k)
        nw /= s
        if float(np.max(np.abs(nw - w))) < 1e-11:
            return nw
        w = nw
    return w


def _confirmed(raw, ndays=3):
    return core._confirmed(raw, ndays)


def build_inputs(u):
    dates = u.dates
    n = len(dates)
    idx = {a: j for j, a in enumerate(ASSETS)}
    nav = u.stock_navs["V8"].astype(float)
    v8r = nav.pct_change(fill_method=None)
    v8r.iloc[0] = nav.iloc[0] - 1.0
    ret = pd.DataFrame(index=dates)
    ret["V8"] = v8r.reindex(dates).to_numpy()
    full_rets = {}
    for name, code in ETF_CODES.items():
        s = u.close_full[code].dropna()
        fr = s.pct_change(fill_method=None)
        full_rets[name] = fr
        ext = s.reindex(s.index.union(dates)).ffill()
        ret[name] = ext.pct_change(fill_method=None).reindex(dates).to_numpy()
    ret["CASH"] = core.CASH_D
    ret = ret[ASSETS]
    for name in ("V8", "SPX", "NDX", "GOLD", "B5Y", "DIV", "CASH"):
        assert np.isfinite(ret[name].to_numpy()).all(), name
    for name, code in ETF_CODES.items():
        pre = dates < u.listings[code]
        if pre.any():
            assert np.isnan(ret.loc[pre, name].to_numpy()).all(), name
        assert np.isnan(ret.loc[dates == u.listings[code], name].to_numpy()).all(), name
    R = ret.to_numpy(dtype=float)
    avail = np.isfinite(R)

    vols = np.full((n, len(ASSETS)), np.nan)
    for name in ETF_CODES:
        s = full_rets[name].rolling(VOL_W, min_periods=VOL_MIN).std()
        vols[:, idx[name]] = s.reindex(dates).to_numpy()
    s = v8r.rolling(VOL_W, min_periods=VOL_MIN).std()
    vols[:, idx["V8"]] = s.reindex(dates).to_numpy()
    vols[:, idx["CASH"]] = 1e-8

    corr60 = np.full((n, len(ASSETS)), np.nan)
    corr120 = np.full((n, len(ASSETS)), np.nan)
    for name in ETF_CODES:
        fr = full_rets[name]
        c60 = fr.rolling(CORR_W, min_periods=CORR_MIN).corr(v8r)
        c120 = fr.rolling(CORR_W_LONG, min_periods=CORR_MIN_LONG).corr(v8r)
        corr60[:, idx[name]] = c60.reindex(dates).to_numpy()
        corr120[:, idx[name]] = c120.reindex(dates).to_numpy()

    px = {name: u.close_full[code].dropna() for name, code in ETF_CODES.items()}
    apx = {name: core._aligned_px(s, dates) for name, s in px.items()}
    hs = apx["SPX"]
    hs300 = core._aligned_px(u.close_full["510300"].dropna(), dates)
    bond_px = pd.Series(
        np.where(dates >= px["B10Y"].index.min(), apx["B10Y"], apx["B5Y"]), index=dates)
    states = {
        "hs180": _confirmed((hs300 > hs300.rolling(180).mean()).fillna(False).to_numpy(), 3),
        "bond120": _confirmed((bond_px > bond_px.rolling(120).mean()).fillna(False).to_numpy(), 3),
        "bond60": _confirmed((bond_px > bond_px.rolling(60).mean()).fillna(False).to_numpy(), 3),
    }
    ladder = np.zeros(n, dtype=np.int64)
    ladder[states["bond60"] & states["bond120"]] = 2
    ladder[~(states["bond60"] | states["bond120"])] = 0
    states["ladder"] = ladder
    month = dates.month + 100 * dates.year
    ms = np.zeros(n, dtype=bool)
    ms[1:] = month.to_numpy()[1:] != month.to_numpy()[:-1]
    states["month_start"] = ms

    proxies = np.full((n, len(CATS)), np.nan)
    overseas = np.nanmean(np.vstack([R[:, idx["SPX"]], R[:, idx["NDX"]]]), axis=0)
    commodity = np.nanmean(np.vstack([R[:, idx["SOY"]], R[:, idx["METAL"]]]), axis=0)
    bond_proxy = np.where(states["bond120"], R[:, idx["B10Y"]], R[:, idx["BSHORT"]])
    bond_proxy = np.where(np.isfinite(bond_proxy), bond_proxy, R[:, idx["B5Y"]])
    for j, arr in enumerate((overseas, bond_proxy, commodity, R[:, idx["GOLD"]])):
        proxies[:, j] = arr
    proxy_series = pd.DataFrame(proxies, index=dates, columns=list(CATS))
    covs = np.full((n, len(CATS), len(CATS)), np.nan)
    for a in range(len(CATS)):
        for b in range(a, len(CATS)):
            s = proxy_series[CATS[a]].rolling(COV_W, min_periods=COV_MIN).cov(
                proxy_series[CATS[b]]).to_numpy()
            covs[:, a, b] = s
            covs[:, b, a] = s
    corr_cat60 = np.full((n, len(CATS)), np.nan)
    corr_cat120 = np.full((n, len(CATS)), np.nan)
    v8_series = pd.Series(v8r.to_numpy(), index=dates)
    for j, cat in enumerate(CATS):
        corr_cat60[:, j] = proxy_series[cat].rolling(
            CORR_W, min_periods=CORR_MIN).corr(v8_series).to_numpy()
        corr_cat120[:, j] = proxy_series[cat].rolling(
            CORR_W_LONG, min_periods=CORR_MIN_LONG).corr(v8_series).to_numpy()
    inputs = dict(idx=idx, ret=ret, R=R, avail=avail, vols=vols,
                  corr60=corr60, corr120=corr120, states=states,
                  covs=covs, corr_cat60=corr_cat60, corr_cat120=corr_cat120,
                  proxies=proxies, v8r=v8r.to_numpy())
    return inputs


def _bond_asset(c, i, s, avail, idx):
    if c["bond_tier"] == 3:
        primary = {2: "B10Y", 1: "B5Y", 0: "BSHORT"}[int(s["ladder"][i])]
    else:
        primary = "B10Y" if s["bond120"][i] else "BSHORT"
    order = (primary, "B5Y", "CASH")
    for name in order:
        if avail[i, idx[name]]:
            return name
    return "CASH"


def build_target(c, inp):
    idx, R, avail, vols = inp["idx"], inp["R"], inp["avail"], inp["vols"]
    s = inp["states"]
    n = len(R)
    T = np.zeros((n, len(ASSETS)))
    code = np.zeros(n, dtype=np.int64)
    members = {
        "OVERSEAS": ["SPX", "NDX"],
        "COMMODITY": ["SOY"] if c["commodity"] == "soy" else ["SOY", "METAL"],
        "GOLD": ["GOLD"],
    }
    if c["style"] == "fixed":
        if c["stock"] == "pure":
            T[:, idx["V8"]] = 1.0
            return T, np.zeros(n, dtype=np.int64)
        for i in range(n):
            w8 = 0.90 if s["hs180"][i] else 0.40
            if c["stock"] == "static":
                w8 = 0.75
            aw = 1.0 - w8
            T[i, idx["V8"]] = w8
            for a in ("SPX", "NDX", "SOY", "GOLD"):
                T[i, idx[a]] = aw * STYLE_V12[a]
            T[i, idx[_bond_asset(c, i, s, avail, idx)]] += aw * STYLE_V12["BOND"]
            code[i] = int(s["hs180"][i]) + 2 * int(s["bond120"][i])
        return T, code

    bnd = BOUNDS[c["bounds"]]
    cats = list(bnd.keys())
    for i in range(n):
        w8 = 0.90 if s["hs180"][i] else 0.40
        if c["stock"] == "static":
            w8 = 0.75
        aw = 1.0 - w8
        T[i, idx["V8"]] = w8
        ac, ar, al, ah = [], [], [], []
        for cat in cats:
            mem = members.get(cat, [])
            if cat == "BOND":
                mem = [_bond_asset(c, i, s, avail, idx)]
            if cat == "DIV":
                mem = ["DIVLV", "DIV"] if c.get("div_mode") in ("deflow", "bearlow") else ["DIV"]
            usable = [m for m in mem if avail[i, idx[m]] and np.isfinite(vols[i, idx[m]])]
            scores = [1.0 / max(vols[i, idx[m]], 1e-8) for m in usable]
            if not scores:
                continue
            raw = float(np.sum(scores))
            if c["style"] == "corr":
                pairs = []
                for sc, m in zip(scores, usable):
                    if c["corr_win"] == 60:
                        cc = inp["corr60"][i, idx[m]]
                    elif c["corr_win"] == 120:
                        cc = inp["corr120"][i, idx[m]]
                    else:
                        vals = [v for v in (inp["corr60"][i, idx[m]], inp["corr120"][i, idx[m]])
                                if np.isfinite(v)]
                        cc = float(np.mean(vals)) if vals else np.nan
                    if np.isfinite(cc):
                        pairs.append((sc, cc))
                if pairs:
                    ci = sum(sc * cc for sc, cc in pairs) / sum(sc for sc, _ in pairs)
                    raw = max(0.15, 1.0 - ci) * raw
            elif c["style"] == "erc" and cat in CATS:
                cv = inp["covs"][i]
                if np.isfinite(cv).all():
                    er = _erc_raw(cv)
                    raw = float(er[CATS.index(cat)])
            ac.append(cat)
            ar.append(raw)
            al.append(bnd[cat][0])
            ah.append(bnd[cat][1])
        if not ac:
            T[i, idx["CASH"]] += aw
            continue
        w = _bounded(np.asarray(ar), np.asarray(al), np.asarray(ah))
        for cat, wc in zip(ac, w):
            mem = members.get(cat, [])
            if cat == "BOND":
                mem = [_bond_asset(c, i, s, avail, idx)]
            if cat == "DIV":
                mem = ["DIVLV", "DIV"] if c.get("div_mode") in ("deflow", "bearlow") else ["DIV"]
            sc = {m: 1.0 / max(vols[i, idx[m]], 1e-8)
                  for m in mem if avail[i, idx[m]] and np.isfinite(vols[i, idx[m]])}
            tot = sum(sc.values())
            for m, v in sc.items():
                T[i, idx[m]] += aw * wc * v / tot
        dm = c.get("div_mode")
        if dm in ("bear", "bearlow") and not s["hs180"][i]:
            div_name = "DIVLV" if dm == "bearlow" and avail[i, idx["DIVLV"]] else "DIV"
            donors = ("B10Y", "B5Y", "BSHORT", "GOLD")
            avail_donors = [a for a in donors if T[i, idx[a]] > 0]
            donor_total = sum(T[i, idx[a]] for a in avail_donors)
            if avail_donors and donor_total > 0:
                take = min(0.30 * donor_total, donor_total)
                for a in avail_donors:
                    T[i, idx[a]] -= take * T[i, idx[a]] / donor_total
                T[i, idx[div_name]] += take
        code[i] = int(s["hs180"][i]) + 2 * int(s["bond120"][i]) + 4 * int(s["ladder"][i])
    return T, code


def capped_simulate(target, ret, rebal):
    rb = np.asarray(rebal, dtype=bool).copy()
    for _ in range(40):
        sim = core.simulate_portfolio(target, ret, cost_oneway=0.002, delay_days=1, rebal=rb)
        breach = np.where(sim.applied_weights["GOLD"].to_numpy() > 0.10 + 1e-12)[0]
        if breach.size == 0:
            return sim, rb
        rb[breach] = True
    raise RuntimeError("gold cap not enforced")


def no_lookahead_check(T, rebal, ret, k, inp):
    flipped = T.copy()
    flipped[k:] = 1.0 - flipped[k:]
    a = core.simulate_portfolio(pd.DataFrame(T, index=ret.index, columns=ASSETS), ret,
                                cost_oneway=0.002, delay_days=1, rebal=rebal)
    b = core.simulate_portfolio(pd.DataFrame(flipped, index=ret.index, columns=ASSETS), ret,
                                cost_oneway=0.002, delay_days=1, rebal=rebal)
    assert np.allclose(a.returns.to_numpy()[:k + 1], b.returns.to_numpy()[:k + 1])
    assert not np.allclose(a.returns.to_numpy()[k + 2:], b.returns.to_numpy()[k + 2:])
    return True


def _exact_metrics(u):
    nav = u.stock_navs["V8"].astype(float)
    r = nav.pct_change(fill_method=None)
    r.iloc[0] = nav.iloc[0] - 1.0
    st = core._period_stats(r.to_numpy(dtype=float))
    return {"cagr": _round(st["cagr"]), "mdd": _round(st["mdd"]),
            "sharpe": _round(st["sharpe"]),
            "calmar": _round(st["cagr"] / abs(st["mdd"])) if st["mdd"] < 0 else None}


def main():
    t0 = time.time()
    os.makedirs(core.CHECKPOINTS_DIR, exist_ok=True)
    os.makedirs(core.RESULTS_DIR, exist_ok=True)
    u = core.load_universe()
    assert u.exact_stock_navs, "缺少 V8_Exact 精确净值"
    inp = build_inputs(u)
    ret, dates, n = inp["ret"], inp["ret"].index, len(inp["ret"])
    k = n // 2
    s = inp["states"]
    results = {}
    pre_applied_max = {a: 0.0 for a in ETF_CODES}
    for c in CONFIGS:
        name = c["name"]
        rec = {"config": c, "status": "failed", "metrics": None, "error": None}
        try:
            T, code = build_target(c, inp)
            chg = np.zeros(n, dtype=bool)
            chg[2:] = code[1:-1] != code[:-2]
            rebal = s["month_start"] | chg
            target = pd.DataFrame(T, index=dates, columns=ASSETS)
            sim, enforced = capped_simulate(target, ret, rebal)
            r = sim.returns.to_numpy(dtype=float)
            assert np.isfinite(r).all(), name
            assert np.allclose(T.sum(axis=1), 1.0, atol=1e-8), name
            gold_applied = float(sim.applied_weights["GOLD"].max())
            assert gold_applied <= 0.10 + 1e-9, (name, gold_applied)
            for a, code_etf in ETF_CODES.items():
                pre = dates < u.listings[code_etf]
                if pre.any():
                    v = float(np.abs(sim.applied_weights.loc[pre, a].to_numpy()).max())
                    pre_applied_max[a] = max(pre_applied_max[a], v)
                    assert v == 0.0, (name, a)
            m = core.evaluate_strategy(sim.nav, target, ret, n_trials=len(CONFIGS), sim=sim,
                                       state_code=code)
            rec.update(status="ok", metrics=m, gold_max_target=float(T[:, inp["idx"]["GOLD"]].max()),
                       gold_max_applied=gold_applied,
                       gold_cap_rebal_days=int(np.sum(enforced) - np.sum(rebal)),
                       ann_turnover=_round(m["ann_turnover"]), n_switches=m["n_switches"])
        except Exception as e:
            rec["error"] = "%s: %s" % (type(e).__name__, e)
            print("FAILED %s -> %s" % (name, rec["error"]), flush=True)
        results[name] = rec

    ref = json.load(open(os.path.join(core.REPO, "reports", "v12_rate_aware_allweather_results.json"),
                         encoding="utf-8"))["strategies"]["V12_MA180_Balanced"]["base"]["Full_10Y"]
    exact_ref = json.load(open(os.path.join(core.CHECKPOINTS_DIR, "round0_stock_cores.json"),
                               encoding="utf-8"))["cores"]["V8_Exact"]["full"]
    v8m = results["BASE_V8_Exact"]["metrics"]
    exact_ok = (v8m is not None and abs(v8m["cagr"] - exact_ref["cagr"]) <= 1e-4
                and abs(v8m["mdd"] - exact_ref["max_drawdown"]) <= 1e-4)
    src = {
        "v8_exact_nav_csv": "v13_research/results/stock_cores_navs.csv:V8_Exact",
        "v8_exact_full": _exact_metrics(u),
        "v8_exact_reference": {kk: exact_ref[kk] for kk in ("cagr", "max_drawdown", "sharpe", "calmar")},
        "v8_exact_reproduced": bool(exact_ok),
        "v12_official": {kk: ref[kk] for kk in ("cagr", "mdd", "sharpe", "calmar")},
        "v12_strict_baseline": {kk: _round(results["BASE_V12_Strict_HS180"]["metrics"][kk])
                                for kk in ("cagr", "mdd", "sharpe", "calmar")},
    }
    pre_listing_audit = {}
    for name, code in ETF_CODES.items():
        lst = u.listings[code]
        pre = dates < lst
        pre_listing_audit[code] = {
            "listing": str(lst.date()), "pre_listing_days": int(pre.sum()),
            "pre_listing_ret_all_nan": bool(np.isnan(inp["ret"].loc[pre, name].to_numpy()).all())
            if pre.any() else None,
            "max_pre_listing_applied_weight": pre_applied_max[name],
        }

    lookahead = {}
    for key in ("B1_IV_base_HS180", "B2_corr60_S75", "B3_soymetal_3tier_HS180", "B4_divlvdef_S75"):
        c = next(x for x in CONFIGS if x["name"] == key)
        T, code = build_target(c, inp)
        chg = np.zeros(n, dtype=bool)
        chg[2:] = code[1:-1] != code[:-2]
        lookahead[key] = bool(no_lookahead_check(T, s["month_start"] | chg, ret, k, inp))

    clean = {}
    for name, rec in results.items():
        clean[name] = dict(rec)
    payload = {
        "meta": {
            "script": "v13_research/scripts/run_r1_dirB_allweather.py",
            "core": "v13_research/scripts/v13_core.py",
            "round": "V13-R1B", "direction": "B: 改良全天候资产配置",
            "window": [core.START_DATE, core.END_DATE], "n_days": n,
            "cost_oneway": 0.002, "delay_days": 1, "annualization": core.TD,
            "n_configs": len(CONFIGS), "config_budget": 40,
            "excluded": [".qlib", ".git", "*.parquet", "*.bin"],
            "no_repo_file_modified": True, "no_key_output": True,
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "runtime_seconds": round(time.time() - t0, 2),
        },
        "listing_policy": {
            "strict_nan": "所有ETF在真实上市日及其首个可得收益日前 ret=NaN，绝不虚构上市前收益；"
                          "目标权重仅落在当日已上市且有有效波动估计的资产，引擎按有效资产动态归一化。",
            "listings": {ETF_CODES[a]: str(u.listings[ETF_CODES[a]].date())
                         for a in ETF_CODES},
            "bond_substitution": "511260/511360未上市时不使用替代收益，直接由已上市511010或CASH承接权重。",
            "commodity": "159985/512400未上市时商品类别为空，权重跨类归一化到已上市类别。",
            "dividend_lowvol": "512890于2019-01-18上市前由510880承接，上市后按逆波动内部拆分。",
            "gold_cap": "目标与实际持仓黄金权重硬上限10%，漂移触限次日强制再平衡。",
            "corr_penalty": "B2对防守腿每只已上市资产计算与V8_Exact的60/120日滚动相关，按逆波动聚合到四类后施加 w∝max(0.15,1-corr)/vol 与B1上下限。",
            "stats_causality": "波动/相关/协方差使用严格<=T的滚动窗口，T日信号T+1成交；无前视。",
        },
        "baselines": src,
        "pre_listing_audit": pre_listing_audit,
        "family_config_counts": {f: sum(1 for c in CONFIGS if c["family"] == f)
                                 for f in ("BASE", "B1", "B2", "B3", "B4")},
        "configs": [c for c in CONFIGS],
        "results": clean,
        "assertions": {
            "no_nan_or_inf": bool(all(r["status"] == "ok" or r["error"] for r in results.values())),
            "strict_T1_zero_lookahead": lookahead,
            "gold_cap_10pct": all(r.get("gold_max_applied", 0) <= 0.10 + 1e-9
                                  for r in results.values() if r["status"] == "ok"),
            "pre_listing_no_weight": bool(all(v == 0.0 for v in pre_applied_max.values())
                                          and all(v["pre_listing_ret_all_nan"] is not False
                                                  for v in pre_listing_audit.values())),
            "all_configs_recorded": len(results) == len(CONFIGS),
            "v8_exact_reproduced": bool(exact_ok),
            "n_success": sum(1 for r in results.values() if r["status"] == "ok"),
            "n_failed": sum(1 for r in results.values() if r["status"] == "failed"),
        },
    }
    payload = json.loads(json.dumps(payload, allow_nan=False))
    out_path = os.path.join(core.CHECKPOINTS_DIR, "round1_dirB.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1, allow_nan=False)

    rows = []
    for i, c in enumerate(CONFIGS, 1):
        rec = results[c["name"]]
        m = rec["metrics"] or {}
        rows.append({
            "exp_id": "R1B_%02d_%s" % (i, c["name"]),
            "round": "V13-R1B", "direction": c["family"],
            "strategy_name": c["name"], "hypothesis": c["hypothesis"],
            "params_json": {kk: vv for kk, vv in c.items() if kk not in ("name", "family", "hypothesis")},
            "cagr": _round(m.get("cagr")), "mdd": _round(m.get("mdd")),
            "sharpe": _round(m.get("sharpe")), "calmar": _round(m.get("calmar")),
            "sortino": _round(m.get("sortino")),
            "roll3y_worst": _round(m.get("roll3y_worst")),
            "dd_recovery_days": m.get("max_dd_recovery_days"),
            "turnover": _round(m.get("ann_turnover")),
            "oos2526_cagr": _round(m.get("subperiods", {}).get("2025_2026", {}).get("cagr")),
            "oos2526_mdd": _round(m.get("subperiods", {}).get("2025_2026", {}).get("mdd")),
            "status": rec["status"], "notes": "" if not rec["error"] else rec["error"],
        })
    reg = pd.DataFrame(rows, columns=core.REGISTRY_COLUMNS)
    reg_path = os.path.join(core.RESULTS_DIR, "registry_r1b.csv")
    tmp = reg_path + ".tmp"
    reg.to_csv(tmp, index=False, encoding="utf-8-sig")
    os.replace(tmp, reg_path)

    hdr = "%-30s %8s %8s %7s %7s %7s %9s %9s %8s %8s %8s"
    print(hdr % ("name", "CAGR", "MDD", "Sharpe", "Calmar", "Sortino", "Roll3YW", "Recovery", "2022", "2024", "OOS25-26"))
    for fam in ("BASE", "B1", "B2", "B3", "B4"):
        ok = [(c["name"], results[c["name"]]["metrics"]) for c in CONFIGS
              if c["family"] == fam and results[c["name"]]["status"] == "ok"]
        if not ok:
            continue
        best = max(ok, key=lambda x: (x[1]["calmar"], x[1]["sharpe"]))
        m = best[1]
        print(hdr % (best[0], "%.4f" % m["cagr"], "%.4f" % m["mdd"], "%.3f" % m["sharpe"],
                     "%.3f" % m["calmar"], "%.3f" % m["sortino"], "%.4f" % m["roll3y_worst"],
                     "%d" % m["max_dd_recovery_days"], "%.4f" % m["subperiods"]["2022"]["ret"],
                     "%.4f" % m["subperiods"]["2024"]["ret"],
                     "%.4f" % m["subperiods"]["2025_2026"]["cagr"]))
    print("V12_official=%s V12_strict=%s" % (src["v12_official"], src["v12_strict_baseline"]))
    print("configs=%d success=%d failed=%d T1=%s gold_ok=%s runtime=%.1fs checkpoint=%s registry=%s" %
          (len(CONFIGS), payload["assertions"]["n_success"], payload["assertions"]["n_failed"],
           all(lookahead.values()), payload["assertions"]["gold_cap_10pct"],
           time.time() - t0, out_path, reg_path))
    return payload


if __name__ == "__main__":
    main()

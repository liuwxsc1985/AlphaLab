#!/usr/bin/env python3
"""V13 Round 4B — 14维宏观压力测试 + 实盘可执行性审计 + 2010-2016代理股灾压测。

只读复用 v13_core / 既有 R0-R3 模块与数据；仅新增本脚本与 round4_stress_practical.json。
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
import warnings

sys.dont_write_bytecode = True
warnings.filterwarnings("ignore", category=RuntimeWarning)

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)

import v13_core as core
import run_r1_dirA_dual_cycle as r1a
import run_r1_dirB_allweather as r1b
import run_r2_dirC_asym_risk as r2c
import run_r2_dirDE_synergy as r2
import run_r3_synergy_and_deadband as r3

TD = core.TD
CHECKPOINT = os.path.join(core.CHECKPOINTS_DIR, "round4_stress_practical.json")
QDII = ("SPX", "NDX")
BASE_COST = 0.002
GOLD_CAP = 0.10
NAMES = (
    "V8_Exact", "V12_MA180_exactV8", "V13_Growth_JoinOR", "V13_Bal_Hyst",
    "V13_Bal_Dual3T", "V13_LowDD_Guard", "V13_Static_75_25_S5",
    "V12_MA180_Balanced",
)
SPEC = {
    "V8_Exact": "纯股核 V8_Exact（stock_cores_navs.csv），12资产口径/r1b",
    "V12_MA180_exactV8": "r1A BASE_V12_MA180_ExactV8：mode A1 + hs180 + bond120, 9资产代理口径",
    "V13_Growth_JoinOR": "r3 G4_growth_JoinOR_S5_d1full_db8：JoinOR+D1_full+死区8%",
    "V13_Bal_Hyst": "r2C C5_band15_slow5_S5_Combo：非对称迟滞快进熊慢回牛+B3soy",
    "V13_Bal_Dual3T": "r3 G4_bal_Dual3T_S5_d1full_dr88_db8：Dual3T+D1_full+V8≤88%+死区8%",
    "V13_LowDD_Guard": "r3 G4_low_B3soy_S5_d1full_dr58_long_db3：V8≤58%+长久期债+死区3%（豆粕类别≤25%）",
    "V13_Static_75_25_S5": "r1B stock=static/style=fixed + V8_S5_Combo：恒定75/25，AW固定样式",
    "V12_MA180_Balanced": "官方参考口径 r0 baseline：mode A/N=180/hi=0.9/lo=0.4，9资产代理",
}

HIST = (
    ("h1_2018_bear", "2018-01-02", "2018-12-28", "2018 A股熊市"),
    ("h2_2020_covid_v", "2020-01-20", "2020-07-31", "2020 疫情冲击与V型反转"),
    ("h3_2021_2022_bear", "2021-02-18", "2022-10-31", "2021-2022 A股熊市"),
    ("h4_2022_hike_dual", "2022-01-04", "2022-12-30", "2022 全球加息股债双杀"),
    ("h5_2024_slump_sep", "2024-01-02", "2024-12-31", "2024 A股低迷与9月快反"),
    ("h6_2025_2026_recent", "2025-01-02", "2026-11-26", "2025-2026 最近期市场"),
)

COMPITORS = {
    "f1_longbond_minus2pp": {
        "kind": "annual_drag", "desc": "长债年化收益下降2pp（低利率平坦化）",
        "transmission": "B10Y/BOND_LONG每日-2%/252；短融不拖累；信号与目标权重冻结",
        "drag": {"B10Y": 0.02},
    },
    "f2_gold_minus5pp": {
        "kind": "annual_drag", "desc": "黄金年化收益下降5pp（去金牛红利）",
        "transmission": "GOLD每日-5%/252；黄金≤10%上限仍硬约束",
        "drag": {"GOLD": 0.05},
    },
    "f3_us_equity_minus5pp": {
        "kind": "annual_drag", "desc": "海外股票513500/513100年化收益下降5pp（去美股估值扩张红利）",
        "transmission": "SPX与NDX每日均-5%/252",
        "drag": {"SPX": 0.05, "NDX": 0.05},
    },
    "f4_rmb_appreciation": {
        "kind": "annual_drag", "desc": "人民币持续升值：QDII美股年化-4%汇率拖累+人民币计价黄金-2%",
        "transmission": "SPX/NDX每日-4%/252；GOLD每日-2%/252；A股与债券不受汇率拖累",
        "drag": {"SPX": 0.04, "NDX": 0.04, "GOLD": 0.02},
    },
    "f5_cn_rate_shock": {
        "kind": "episode", "desc": "中国+100bp/+200bp利率冲击（20日/40日事件窗）",
        "transmission": "+100bp: 10Y 20日-8%、5Y-4%、股票-3%，短融保持+2.5%年化；"
                        "+200bp: 10Y 40日-15%、5Y-8%、股票-6%，短融保持+2.5%年化",
        "anchor": {"100bp": "2018-04-16", "200bp": "2022-03-07"},
        "horizon": {"100bp": 20, "200bp": 40},
        "shocks": {
            "100bp": {"B10Y": -0.08, "B5Y": -0.04, "V8": -0.03, "DIV": -0.03},
            "200bp": {"B10Y": -0.15, "B5Y": -0.08, "V8": -0.06, "DIV": -0.06},
        },
        "short_floor": {"100bp": 0.025 / 252, "200bp": 0.025 / 252},
    },
    "f6_us_rate_shock": {
        "kind": "episode", "desc": "海外+100bp/+200bp利率冲击（20日/40日事件窗）",
        "transmission": "+100bp: 美股-12%+黄金-6%+长债-5%；+200bp: 美股-20%+黄金-10%+长债-8%",
        "anchor": {"100bp": "2022-03-07", "200bp": "2022-03-07"},
        "horizon": {"100bp": 20, "200bp": 40},
        "shocks": {
            "100bp": {"SPX": -0.12, "NDX": -0.12, "GOLD": -0.06, "B10Y": -0.05},
            "200bp": {"SPX": -0.20, "NDX": -0.20, "GOLD": -0.10, "B10Y": -0.08},
        },
    },
    "f7_corr_spike_selloff": {
        "kind": "episode", "desc": "股债金相关性同时飙升与同步下跌（30日）",
        "transmission": "V8-15%、美股-12%、黄金-10%、长债-6%、豆粕-3%、短融30日+0.15%",
        "anchor": "2020-02-20", "horizon": 30,
        "shocks": {"V8": -0.15, "SPX": -0.12, "NDX": -0.12, "GOLD": -0.10,
                   "B10Y": -0.06, "SOY": -0.03, "BSHORT": 0.0015},
    },
    "f8_trading_friction": {
        "kind": "friction", "desc": "交易成本0.3%/0.5%+执行延迟T+2+QDII买入溢价0.5%",
        "transmission": "单边成本0.003/0.005；applied[t]=target[t-2]；海外ETF增仓部分额外+0.5%损耗",
    },
}

FORWARD_IDS = tuple(COMPITORS.keys())


def _r(x, nd=8):
    v = float(x)
    return round(v, nd) if np.isfinite(v) else None


def _stats(returns):
    r = np.asarray(returns, dtype=float)
    if r.size == 0:
        return {"cagr": 0.0, "total_return": 0.0, "mdd": 0.0, "sharpe": 0.0, "calmar": 0.0}
    cum = np.cumprod(1.0 + r)
    years = r.size / TD
    cagr = float(cum[-1] ** (1.0 / years) - 1.0)
    mdd = float((cum / np.maximum.accumulate(cum) - 1.0).min())
    sd = float(np.std(r, ddof=1)) if r.size > 1 else 0.0
    shp = float(np.mean(r) / sd * math.sqrt(TD)) if sd > 0 else 0.0
    cal = float(cagr / abs(mdd)) if mdd < -1e-12 else 0.0
    return {"cagr": _r(cagr), "total_return": _r(cum[-1] - 1.0),
            "mdd": _r(mdd), "sharpe": _r(shp), "calmar": _r(cal)}


def _alias(a, columns):
    if a in columns:
        return a
    if a == "B10Y" and "BOND_LONG" in columns:
        return "BOND_LONG"
    if a == "BSHORT" and "BOND_SHORT" in columns:
        return "BOND_SHORT"
    return None


def simulate(target, ret, rebal, deadband=0.0, cost=BASE_COST, delay=1,
             gold_cap=GOLD_CAP, qdii_premium=0.0):
    """统一执行内核：严格T+N、上市日NaN零持仓、黄金硬上限、可选QDII溢价损耗。"""
    idx = ret.index
    assets = list(ret.columns)
    assert list(target.columns) == assets, (list(target.columns), assets)
    n, k = len(idx), len(assets)
    assert delay >= 1 and n >= delay
    R = ret.to_numpy(dtype=float)
    Tg = target.to_numpy(dtype=float)
    valid = np.isfinite(R)
    w_norm = np.zeros_like(Tg)
    for i in range(n):
        v = valid[i]
        raw = np.where(v, np.nan_to_num(Tg[i], nan=0.0), 0.0)
        s = float(raw.sum())
        assert s > 1e-8, (idx[i], s)
        w_norm[i] = raw / s
    applied = np.zeros_like(w_norm)
    applied[:delay] = w_norm[0]
    applied[delay:] = w_norm[:-delay]
    rb0 = np.asarray(rebal, dtype=bool).copy()
    assert rb0.size == n
    qidx = [assets.index(a) for a in QDII if a in assets]
    gj = assets.index("GOLD") if "GOLD" in assets else None

    def run_once(rb):
        cur = applied[0].copy()
        net = np.zeros(n)
        turn = np.zeros(n)
        cost_arr = np.zeros(n)
        prem_arr = np.zeros(n)
        aw = np.zeros_like(w_norm)
        for i in range(n):
            v = valid[i]
            if not v.all():
                s = float(cur[v].sum())
                cur = np.where(v, cur / s, 0.0) if s > 1e-8 else w_norm[i].copy()
            diff = float(np.abs(applied[i] - cur).sum())
            trigger = bool(rb[i]) and diff > deadband - 1e-12
            if gj is not None and cur[gj] > gold_cap + 1e-12:
                trigger = True
            if trigger:
                d = diff
                premium = qdii_premium * float(sum(
                    max(0.0, applied[i, j] - cur[j]) for j in qidx)) if qidx else 0.0
                cur = applied[i].copy()
            else:
                d = 0.0
                premium = 0.0
            r = np.where(v, np.nan_to_num(R[i]), 0.0)
            net[i] = float(np.dot(cur, r)) - cost * d - premium
            turn[i] = d
            cost_arr[i] = cost * d
            prem_arr[i] = premium
            aw[i] = cur
            den = 1.0 + net[i]
            cur = cur * (1.0 + r) / (den if den > 0.1 else 0.1)
        return net, turn, cost_arr, prem_arr, aw

    rb = rb0.copy()
    for _ in range(40):
        net, turn, cost_arr, prem_arr, aw = run_once(rb)
        if gj is None:
            break
        breach = np.where(aw[:, gj] > gold_cap + 1e-12)[0]
        if breach.size == 0:
            break
        rb[breach] = True
    else:
        raise RuntimeError("gold cap 未收敛")

    returns = pd.Series(net, index=idx)
    nav = pd.Series(np.cumprod(1.0 + net), index=idx)
    nav = pd.concat([pd.Series([1.0], index=pd.DatetimeIndex([idx[0] - pd.Timedelta(days=1)])), nav])
    sim = core.SimResult(
        returns=returns, nav=nav, cum_nav=nav.iloc[1:],
        turnover=pd.Series(turn, index=idx),
        cost=pd.Series(cost_arr + prem_arr, index=idx),
        applied_weights=pd.DataFrame(aw, index=idx, columns=assets),
        drift_weights=pd.DataFrame(aw, index=idx, columns=assets),
        rebal=pd.Series(rb, index=idx),
        info={"cost_oneway": cost, "delay_days": delay, "deadband": deadband,
              "qdii_premium": qdii_premium, "qdii_premium_cost_sum": _r(float(prem_arr.sum())),
              "n_days": n, "assets": assets},
    )
    nav.attrs["v13_sim"] = sim
    return sim


def build_strategies(u):
    assert u.exact_stock_navs, "缺少 v13_research/results/stock_cores_navs.csv"
    exact = core._read_nav(os.path.join(core.RESULTS_DIR, "stock_cores_navs.csv"))
    rmap = r2.core_returns(exact, u.dates)
    inp_base = r1b.build_inputs(u)
    states = r2.build_states(u, inp_base)
    dates = u.dates

    sig = core._read_nav(os.path.join(core.RESULTS_DIR, "market_signals.csv")).reindex(dates)
    states_c = r2c.build_signals(u, inp_base, sig)
    hs_px = core._aligned_px(u.close_full["510300"].dropna(), dates)
    states_c["hs_px"] = hs_px.to_numpy(dtype=float)
    states_c["ma180"] = hs_px.rolling(180).mean().to_numpy(dtype=float)

    ret9, meta9 = core.build_v12_asset_returns(u)
    ret_ext = r1a.build_ext_returns(u, meta9)
    st_ext = r1a.build_ext_states(u, meta9, ret_ext)
    st_v12 = core.build_v12_states(meta9)

    inp_s5 = r2.stock_core_inputs(inp_base, rmap["V8_S5_Combo"])
    out = {}

    def add(name, T, ret, rebal, deadband, code, family):
        T = np.asarray(T, dtype=float)
        s = T.sum(axis=1)
        finite = np.isfinite(T).all()
        assert finite and s.min() > 1e-8 and s.max() < 2.0, (name, s.min(), s.max())
        target = pd.DataFrame(T, index=ret.index, columns=list(ret.columns))
        out[name] = dict(name=name, target=target, ret=ret.copy(),
                         rebal=np.asarray(rebal, dtype=bool).copy(),
                         deadband=float(deadband), code=np.asarray(code, dtype=np.int64),
                         family=family, spec=SPEC[name])

    T, code = r1b.build_target(dict(stock="pure", style="fixed", commodity="soy",
                                    bond_tier=2), inp_base)
    add("V8_Exact", T, inp_base["ret"], states["month_start"], 0.0, code, "r1b_12")

    cfg9 = dict(mode="A1", cn_gate="hs180", bond_gate="bond120",
                style="Balanced", hi=0.90, lo=0.40)
    T9, code9, rb9 = r1a.build_targets(cfg9, st_ext, len(ret_ext))
    add("V12_MA180_exactV8", T9, ret_ext, rb9, 0.0, code9, "r1a_9")

    configs_r3 = {
        "V13_Growth_JoinOR": dict(backend="JoinOR", core="V8_S5_Combo",
                                  deadband=0.08, d1=(60, 0.10, 1.0), derisk=None,
                                  derisk_mode="bond"),
        "V13_Bal_Dual3T": dict(backend="Dual3T", core="V8_S5_Combo",
                               deadband=0.08, d1=(60, 0.10, 1.0), derisk=0.88,
                               derisk_mode="bond"),
        "V13_LowDD_Guard": dict(backend="B3soy", core="V8_S5_Combo",
                                deadband=0.03, d1=(60, 0.10, 1.0), derisk=0.58,
                                derisk_mode="bondlong"),
    }
    for name, c in configs_r3.items():
        T, code, _ = r2.build_backend_target(c["backend"], inp_s5, states)
        if c["d1"] is not None:
            w, thr, frac = c["d1"]
            T, extra, _, _ = r2.apply_corr_flip(T, states, w, thr, frac,
                                                 inp_s5["avail"], dates)
            code = code + extra
        if c["derisk"] is not None:
            T, extra, _ = r3.apply_derisk(T, states, inp_s5["avail"], c["derisk"],
                                          c.get("derisk_mode", "bond"))
            code = code + extra
        T, n_gold = r2.cap_gold_target(T, hard_cap=0.09)
        rb = states["month_start"] | r2._change_rebal(code.astype(np.int64))
        add(name, T, inp_s5["ret"], rb, c["deadband"], code, "r3_12")

    c5 = dict(name="C5_band15_slow5_S5_Combo", mech="hyst", hi=0.90, lo=0.40,
              bear_days=2, bull_days=5, bear_band=0.0, bull_band=0.015)
    T0, code0 = r1b.build_target(r2c.BASE_CFG, inp_s5)
    base_w8 = T0[:, r2c.IDX["V8"]].copy()
    w8, _ = r2c.stock_weight(c5, base_w8, states_c)
    T, _ = r2c.rescale_defense(T0, base_w8, w8, inp_s5["avail"])
    chg = np.zeros(len(dates), dtype=bool)
    chg[2:] = (w8[1:-1] != w8[:-2]) | (code0[1:-1] != code0[:-2])
    rb = states_c["month_start"] | chg
    add("V13_Bal_Hyst", T, inp_s5["ret"], rb, 0.0, w8, "r2c_12")

    T, code = r1b.build_target(dict(stock="static", style="fixed", commodity="soy",
                                    bond_tier=2), inp_s5)
    chg = np.zeros(len(dates), dtype=bool)
    chg[2:] = code[1:-1] != code[:-2]
    add("V13_Static_75_25_S5", T, inp_s5["ret"], inp_s5["states"]["month_start"] | chg,
        0.0, code, "r1b_12")

    cfgv12 = dict(name="V12_MA180_Balanced", mode="A", N=180, hi=0.90, lo=0.40,
                  style="Balanced", static_bond=False)
    Tv, codev, rbv = core.build_v12_targets(cfgv12, meta9, st_v12)
    add("V12_MA180_Balanced", Tv, ret9, rbv, 0.0, codev, "r0_9")

    assert set(out) == set(NAMES)
    return out, u, rmap, inp_base, states, states_c


def shocked_ret(base_ret, scenario, variant=None, anchor_override=None):
    kind = scenario["kind"]
    out = base_ret.copy()
    if kind == "annual_drag":
        for a, pp in scenario["drag"].items():
            name = _alias(a, out.columns)
            if name is None:
                continue
            col = out[name].to_numpy(dtype=float).copy()
            m = np.isfinite(col)
            col[m] = np.maximum(col[m] - float(pp) / TD, -0.95)
            out[name] = col
        return out, {}
    if kind == "episode":
        if variant is not None:
            anchor = scenario["anchor"][variant]
            horizon = int(scenario["horizon"][variant])
            shocks = scenario["shocks"][variant]
            short_floor = scenario.get("short_floor", {}).get(variant)
        else:
            anchor = scenario["anchor"]
            horizon = int(scenario["horizon"])
            shocks = scenario["shocks"]
            short_floor = scenario.get("short_floor")
        if anchor_override is not None:
            anchor = anchor_override
        pos = int(np.searchsorted(out.index.values, np.datetime64(anchor), side="left"))
        pos = min(pos, len(out) - 1)
        end = min(len(out), pos + horizon)
        window = out.index[pos:end]
        applied = {}
        for a, total in shocks.items():
            name = _alias(a, out.columns)
            if name is None:
                continue
            daily = (1.0 + float(total)) ** (1.0 / max(1, len(window))) - 1.0
            col = out[name].to_numpy(dtype=float).copy()
            seg = col[pos:end].copy()
            ok = np.isfinite(seg)
            seg[ok] += daily
            col[pos:end] = seg
            out[name] = col
            applied[name] = {"overlay_total_return": _r(total), "overlay_daily": _r(daily),
                             "n_days": int(ok.sum())}
        if short_floor is not None:
            for a in ("BSHORT", "BOND_SHORT"):
                if a in out.columns:
                    col = out[a].to_numpy(dtype=float).copy()
                    seg = col[pos:end].copy()
                    ok = np.isfinite(seg)
                    seg[ok] = np.maximum(seg[ok], float(short_floor))
                    col[pos:end] = seg
                    out[a] = col
                    applied[a] = {"short_daily_floor": _r(float(short_floor)),
                                  "n_days": int(ok.sum())}
        return out, {"anchor": str(window[0].date()), "end": str(window[-1].date()),
                     "overlay": "冲击叠加在真实收益之上，不抹去历史波动", "applied": applied}
    return out, {}


def contribution(s, sim):
    m = core.evaluate_strategy(sim.nav, s["target"], s["ret"], n_trials=1, sim=sim,
                               state_code=None)
    return {"asset_return_contrib": {k: _r(v) for k, v in m["asset_return_contrib"].items()},
            "asset_risk_contrib": {k: _r(v) for k, v in m["asset_risk_contrib"].items()},
            "ann_turnover": _r(m["ann_turnover"]),
            "ann_vol": _r(m["ann_vol"]),
            "sortino": _r(m["sortino"]),
            "roll3y_worst": _r(m["roll3y_worst"]),
            "max_dd_recovery_days": int(m["max_dd_recovery_days"])}


def run_stress(strategies, u):
    base_sims, base_stats, contribs = {}, {}, {}
    for name in NAMES:
        s = strategies[name]
        sim = simulate(s["target"], s["ret"], s["rebal"], s["deadband"])
        base_sims[name] = sim
        rr = sim.returns.to_numpy(dtype=float)
        assert np.isfinite(rr).all(), name
        base_stats[name] = _stats(rr)
        contribs[name] = contribution(s, sim)
        gj = "GOLD" if "GOLD" in s["ret"].columns else None
        if gj is not None:
            assert float(sim.applied_weights[gj].max()) <= GOLD_CAP + 1e-9, name
        for a, etf in r1b.ETF_CODES.items():
            if a in s["ret"].columns and bool(s["ret"][a].isna().any()):
                pre = s["ret"][a].isna()
                if pre.any():
                    vmax = float(np.abs(sim.applied_weights.loc[pre, a].to_numpy()).max())
                    assert vmax == 0.0, (name, a, vmax)

    hist = {}
    for hid, a, b, desc in HIST:
        hist[hid] = {"description": desc, "window": [a, b], "results": {}}
        for name in NAMES:
            rr = base_sims[name].returns.loc[a:b].to_numpy(dtype=float)
            hist[hid]["results"][name] = _stats(rr)

    fwd = {}
    for sid in FORWARD_IDS:
        spec = COMPITORS[sid]
        variants = ("100bp", "200bp") if sid in ("f5_cn_rate_shock", "f6_us_rate_shock") else (None,)
        fwd[sid] = {"description": spec["desc"], "transmission": spec["transmission"],
                    "results": {}}
        for variant in variants:
            key = variant or "base"
            if spec["kind"] == "friction":
                for tag, cost, delay, prem in (
                    ("cost_0.3pct_T1", 0.003, 1, 0.0),
                    ("cost_0.5pct_T1", 0.005, 1, 0.0),
                    ("cost_0.2pct_T2", 0.002, 2, 0.0),
                    ("premium_0.5pct_T1", 0.002, 1, 0.005),
                    ("combined_0.3pct_T2_premium", 0.003, 2, 0.005),
                    ("combined_0.5pct_T2_premium", 0.005, 2, 0.005),
                ):
                    fwd[sid]["results"][tag] = {}
                    for name in NAMES:
                        s = strategies[name]
                        sim = simulate(s["target"], s["ret"], s["rebal"], s["deadband"],
                                       cost=cost, delay=delay, qdii_premium=prem)
                        st = _stats(sim.returns.to_numpy(dtype=float))
                        st["qdii_premium_cost_sum"] = sim.info["qdii_premium_cost_sum"]
                        fwd[sid]["results"][tag][name] = st
                continue
            res = {}
            for j, name in enumerate(NAMES):
                s = strategies[name]
                sr, diag = shocked_ret(s["ret"], spec, variant)
                if j == 0:
                    fwd[sid]["shock_detail_" + key] = diag
                assert np.array_equal(np.isfinite(sr.to_numpy()),
                                      np.isfinite(s["ret"].to_numpy()))
                sim = simulate(s["target"], sr, s["rebal"], s["deadband"])
                st = _stats(sim.returns.to_numpy(dtype=float))
                if "anchor" in diag:
                    a, b = diag["anchor"], diag["end"]
                    st["event_window"] = _stats(sim.returns.loc[a:b].to_numpy(dtype=float))
                    st["event_window"]["window"] = [a, b]
                    st["base_event_window"] = _stats(
                        base_sims[name].returns.loc[a:b].to_numpy(dtype=float))
                res[name] = st
            if variant is None:
                fwd[sid]["results"] = res
            else:
                fwd[sid]["results"][variant] = res

    return base_sims, base_stats, contribs, hist, fwd


def practical_audit(strategies, base_sims, u):
    dates = u.dates
    prices = {a: float(u.close_full[c].reindex(dates).median())
              for a, c in r1b.ETF_CODES.items()}
    tickets = {a: p * 100.0 for a, p in prices.items()}
    capitals = {"capital_30k_no_min5": 30000.0, "capital_150k": 150000.0,
                "capital_200k_plus": 200000.0}
    per_strategy = {}
    for name in NAMES:
        s = strategies[name]
        sim = base_sims[name]
        aw = sim.applied_weights
        per_strategy[name] = {}
        for cap_name, cap in capitals.items():
            rows = {}
            for a, ticket in tickets.items():
                if a not in aw.columns:
                    continue
                w = aw[a].to_numpy(dtype=float)
                min_w = ticket / cap
                active = w > 1e-4
                ok = (w * cap >= ticket - 1e-9) | (~active)
                rows[a] = {"median_price": _r(prices[a], 4), "lot_ticket": _r(ticket, 2),
                           "min_weight_for_1_lot": _r(min_w, 6),
                           "mean_applied_weight": _r(float(w.mean()), 6),
                           "max_applied_weight": _r(float(w.max()), 6),
                           "whole_lot_feasible_days": _r(float(ok.mean()), 6),
                           "active_days": int(active.sum())}
            worst = min((v["whole_lot_feasible_days"] for v in rows.values()),
                        default=1.0)
            per_strategy[name][cap_name] = {
                "min_1_lot_weight": {a: _r(t / cap, 6) for a, t in tickets.items()},
                "assets": rows,
                "worst_asset_whole_lot_feasible_days": _r(worst, 6),
                "feasible": bool(worst >= 0.95),
            }
    limits = {}
    for a, code in r1b.ETF_CODES.items():
        px = u.close_full[code].reindex(dates)
        r = px.pct_change(fill_method=None)
        finite = r.dropna().to_numpy(dtype=float)
        limits[a] = {"limit_move_days_abs_ge_9.5pct": int(np.sum(np.abs(finite) >= 0.095)),
                     "max_abs_daily_move": _r(float(np.max(np.abs(finite)))),
                     "gap_days_abs_gt_5pct": int(np.sum(np.abs(finite) > 0.05))}
    return {
        "lot_rule": "所有ETF/个股最小交易单位100股（份）；3万档按免五佣金，15万/20万+按0.2%单边基准成本",
        "capital_tiers": capitals,
        "etf_lot_tickets": {a: _r(v, 2) for a, v in tickets.items()},
        "per_strategy": per_strategy,
        "limit_and_gap_audit": limits,
        "operational_rules": {
            "停牌_涨跌停缓冲": "停牌/一字涨跌停日不追价，信号顺延至下一可成交日；下单价较前收盘±2%设限，单标的单日成交≤日均成交额20%；黄金触及10%上限次日强制降权。",
            "QDII交易日错位": "513500/513100跟随美股，遇A股休市或美股休市时避免按陈旧净值成交；以T日IOPV与美元指数/纳指期货开盘缺口校验，海外腿目标权重按T+1执行。",
            "QDII溢价监控": "盘中实时溢价>1%暂停买入，>1.5%改场外QDII或次日限价；收盘溢价>0.5%计入成本（情景8按每次买入额外0.5%损耗审计）。",
        },
    }


def _qlib_close(code):
    base = os.path.expanduser("~/.qlib/qlib_data/cn_data")
    cal = [x.strip() for x in open(os.path.join(base, "calendars", "day.txt"),
                                   encoding="utf-8") if x.strip()]
    arr = np.fromfile(os.path.join(base, "features", code, "close.day.bin"), dtype="<f4")
    assert arr.size >= 3 and float(arr[0]) == 1200.0
    vals = arr[2:]
    dates = cal[-vals.size:]
    return pd.Series(vals.astype(float), index=pd.DatetimeIndex(dates)).sort_index()


def proxy_stress_2010_2016(base_stats):
    nav = core._read_nav(os.path.join(ROOT, "reports", "stress_2010_2016_navs.csv"))
    v8 = nav["V8_AccrualsVeto15"].astype(float)
    v8r = v8.pct_change(fill_method=None)
    hs = _qlib_close("sh000300")
    csi = _qlib_close("sh000905")
    common = v8r.index.intersection(hs.index).intersection(csi.index)
    common = common[(common >= "2010-01-04") & (common <= "2016-12-30")]
    assert len(common) > 1600, len(common)
    v8r = v8r.reindex(common).to_numpy(dtype=float)
    hs_px = hs.reindex(common).to_numpy(dtype=float)
    csi_px = csi.reindex(common).to_numpy(dtype=float)
    assert np.isfinite(v8r).all() and np.isfinite(hs_px).all() and np.isfinite(csi_px).all()
    n = len(common)

    def gate(px):
        s = pd.Series(px)
        raw = (s > s.rolling(180).mean()).fillna(False).to_numpy(dtype=bool)
        return core._confirmed(raw, 3)

    g_hs, g_csi = gate(hs_px), gate(csi_px)
    joint_or, joint_and = g_hs | g_csi, g_hs & g_csi
    hs_s = pd.Series(hs_px)
    tr = r2c.asym_confirm((hs_s > 1.015 * hs_s.rolling(180).mean()).fillna(False).to_numpy(),
                          (hs_s < hs_s.rolling(180).mean()).fillna(False).to_numpy(),
                          5, 2)
    rules = {
        "V13_Growth_JoinOR": (np.where(joint_or, 0.90, 0.40), joint_or.astype(np.int64), None),
        "V13_Bal_Hyst": (np.where(tr, 0.90, 0.40), tr.astype(np.int64), None),
        "V13_Bal_Dual3T": (np.where(joint_and, 0.90, np.where(joint_or, 0.65, 0.35)),
                           (2 * joint_and.astype(np.int64) + joint_or.astype(np.int64)), 0.88),
        "V13_LowDD_Guard": (np.where(g_hs, 0.90, 0.40), g_hs.astype(np.int64), 0.58),
    }
    month = common.month + 100 * common.year
    ms = np.zeros(n, dtype=bool)
    ms[1:] = month.to_numpy()[1:] != month.to_numpy()[:-1]
    ret = pd.DataFrame({"V8": v8r, "BSHORT": np.full(n, 0.025 / TD)}, index=common)
    windows = {"full_2010_2016": ("2010-01-04", "2016-12-30"),
               "crash_2015_2016": ("2015-06-12", "2016-12-30")}
    out = {}
    for name, (w8raw, code, cap) in rules.items():
        w8 = np.minimum(w8raw, cap) if cap is not None else w8raw.copy()
        target = pd.DataFrame({"V8": w8, "BSHORT": 1.0 - w8}, index=common)
        w8_change = np.zeros(n, dtype=bool)
        w8_change[2:] = w8[1:-1] != w8[:-2]
        rb = ms | r2._change_rebal(code.astype(np.int64)) | w8_change
        sim = simulate(target, ret, rb, cost=BASE_COST, delay=1, gold_cap=None)
        rr = sim.returns
        out[name] = {
            "proxy_spec": {
                "v8": "reports/stress_2010_2016_navs.csv:V8_AccrualsVeto15（冻结，零调参）",
                "gates": "sh000300/sh000905 close（只读 qlib close.day.bin）MA180 + 3日确认",
                "defense": "全部防守腿=2.5%年化短债代理；D1股债相关翻转在代理中不可用（无2010-2016债券指数），按中性处理",
                "v8_cap": cap,
            },
            "windows": {wn: _stats(rr.loc[a:b].to_numpy(dtype=float))
                        for wn, (a, b) in windows.items()},
            "mean_v8_weight": _r(float(w8.mean()), 6),
            "n_days": int(n),
        }
    out["V8_proxy_baseline"] = {
        "proxy_spec": "纯股V8代理净值（与上述V8同源）",
        "windows": {wn: _stats(v8r[(common >= a) & (common <= b)])
                    for wn, (a, b) in windows.items()},
        "n_days": int(n),
    }
    for name in rules:
        out[name]["real_etf_2017_2026_comparison"] = {
            "real_cagr": base_stats[name]["cagr"],
            "real_mdd": base_stats[name]["mdd"],
            "proxy_full_cagr": out[name]["windows"]["full_2010_2016"]["cagr"],
            "proxy_full_mdd": out[name]["windows"]["full_2010_2016"]["mdd"],
            "isolation_note": "代理窗(2010-2016)与真实ETF窗(2017-2026)严格隔离；代理防守腿为2.5%短债，不等同于真实ETF净值，不可直接合并。",
        }
    return {"isolation": "PROXY 2010-2016 vs REAL ETF 2017-2026：严格隔离，无混合回测",
            "data_sources": ["reports/stress_2010_2016_navs.csv（V8_AccrualsVeto15）",
                             "~/.qlib/qlib_data/cn_data/features/sh000300/close.day.bin（只读）",
                             "~/.qlib/qlib_data/cn_data/features/sh000905/close.day.bin（只读）"],
            "cost": BASE_COST, "delay_days": 1, "results": out}


def _asset_transmission(spec, variant, ref_ret):
    shocked, diag = shocked_ret(ref_ret, spec, variant)
    bad, detail = [], []
    if spec["kind"] == "annual_drag":
        for a, pp in spec["drag"].items():
            name = _alias(a, ref_ret.columns)
            if name is None:
                continue
            delta = shocked[name].to_numpy(dtype=float) - ref_ret[name].to_numpy(dtype=float)
            valid = np.isfinite(delta)
            target_daily = -float(pp) / TD
            err = float(np.max(np.abs(delta[valid] - target_daily)))
            detail.append({"asset": name, "expected_daily_delta": _r(target_daily, 10),
                           "max_abs_error": _r(err, 12), "n_days": int(valid.sum())})
            if err > 1e-12:
                bad.append((name, "drag_not_applied", err))
    elif spec["kind"] == "episode":
        a, b = diag["anchor"], diag["end"]
        for asset, want in diag["applied"].items():
            wa, wb = a, b
            probed = False
            base_seg = ref_ret.loc[wa:wb, asset].to_numpy(dtype=float)
            shock_seg = shocked.loc[wa:wb, asset].to_numpy(dtype=float)
            ok = np.isfinite(base_seg) & np.isfinite(shock_seg)
            if not ok.any():
                values = ref_ret[asset].to_numpy(dtype=float)
                start = int(np.searchsorted(ref_ret.index.values, np.datetime64(a),
                                            side="left"))
                future = np.flatnonzero(np.isfinite(values[start:]))
                if future.size == 0:
                    detail.append({"asset": asset, "not_applicable_no_listed_data": True})
                    continue
                probe_anchor = str(ref_ret.index[start + int(future[0])].date())
                probe_shocked, probe_diag = shocked_ret(
                    ref_ret, spec, variant, anchor_override=probe_anchor)
                if asset not in probe_diag["applied"]:
                    detail.append({"asset": asset, "not_applicable_no_listed_data": True})
                    continue
                wa, wb = probe_diag["anchor"], probe_diag["end"]
                want = probe_diag["applied"][asset]
                probed = True
                base_seg = ref_ret.loc[wa:wb, asset].to_numpy(dtype=float)
                shock_seg = probe_shocked.loc[wa:wb, asset].to_numpy(dtype=float)
                ok = np.isfinite(base_seg) & np.isfinite(shock_seg)
                if not ok.any():
                    detail.append({"asset": asset, "not_applicable_no_listed_data": True})
                    continue
            base_cum = float(np.prod(1.0 + base_seg[ok]))
            sh_cum = float(np.prod(1.0 + shock_seg[ok]))
            realized = sh_cum / base_cum - 1.0
            if "overlay_total_return" in want and int(want.get("n_days", 0)) > 0:
                daily = (1.0 + float(want["overlay_total_return"])) ** (
                    1.0 / int(want["n_days"])) - 1.0
                expected = float(np.prod(
                    (1.0 + base_seg[ok] + daily) / (1.0 + base_seg[ok])) - 1.0)
                if abs(realized - expected) > 1e-9:
                    bad.append((asset, "overlay_transmission_mismatch", realized, expected))
                if float(want["overlay_total_return"]) < 0 and sh_cum > base_cum + 1e-10:
                    bad.append((asset, "negative_shock_not_transmitted", sh_cum, base_cum))
            if "short_daily_floor" in want:
                if float(np.min(shock_seg[ok])) < float(want["short_daily_floor"]) - 5e-8:
                    bad.append((asset, "short_floor_violated"))
            entry = {"asset": asset, "base_window_return": _r(base_cum - 1.0),
                     "shocked_window_return": _r(sh_cum - 1.0),
                     "relative_overlay": _r(realized), "n_days": int(ok.sum())}
            if probed:
                entry.update({"pre_listing_probe": True,
                              "nominal_window": [a, b],
                              "validation_window": [wa, wb]})
            detail.append(entry)
    else:
        detail.append({"note": "摩擦情景按执行内核重算，见 T2 与 premium 成本"})
    return {"ok": not bad, "violations": bad, "assets": detail}


def validate(strategies, base_sims, base_stats, hist, fwd, proxy):
    checks = {}
    for name in NAMES:
        s = strategies[name]
        sim = base_sims[name]
        k = len(sim.returns) // 2
        flipped = s["target"].copy()
        flipped.iloc[k + 1:] = 1.0 - flipped.iloc[k + 1:].to_numpy()
        a = simulate(s["target"], s["ret"], s["rebal"], s["deadband"], gold_cap=1.0)
        b = simulate(flipped, s["ret"], s["rebal"], s["deadband"], gold_cap=1.0)
        checks["T1_" + name] = bool(np.allclose(a.returns.to_numpy()[:k + 2],
                                                b.returns.to_numpy()[:k + 2]))
        c = simulate(s["target"], s["ret"], s["rebal"], s["deadband"],
                     cost=0.005, delay=2, qdii_premium=0.005, gold_cap=1.0)
        d = simulate(flipped, s["ret"], s["rebal"], s["deadband"],
                     cost=0.005, delay=2, qdii_premium=0.005, gold_cap=1.0)
        checks["T2_" + name] = bool(np.allclose(c.returns.to_numpy()[:k + 3],
                                                d.returns.to_numpy()[:k + 3]))
    transmission = {}
    for sid, spec in COMPITORS.items():
        bad, asset_checks = [], {}
        for family, ref in (("12", strategies["V8_Exact"]["ret"]),
                            ("9", strategies["V12_MA180_Balanced"]["ret"])):
            variants = ("100bp", "200bp") if sid in ("f5_cn_rate_shock", "f6_us_rate_shock") \
                else (None,)
            for v in variants:
                chk = _asset_transmission(spec, v, ref)
                asset_checks[family + "_" + (v or "base")] = chk
                if not chk["ok"]:
                    bad.append((family, v, chk["violations"]))
        if spec["kind"] == "friction":
            for tag, res in fwd[sid]["results"].items():
                if tag == "cost_0.2pct_T2":
                    continue
                for name in NAMES:
                    if res[name]["cagr"] > base_stats[name]["cagr"] + 1e-9:
                        bad.append((tag, name, "cagr_above_base"))
            prem = {n: fwd[sid]["results"]["combined_0.5pct_T2_premium"][n][
                "qdii_premium_cost_sum"] for n in NAMES}
            checks["qdii_premium_charged"] = bool(any(p > 0 for p in prem.values()))
            checks["qdii_premium_by_strategy"] = prem
        else:
            variants = ("100bp", "200bp") if sid in ("f5_cn_rate_shock", "f6_us_rate_shock") \
                else (None,)
            for v in variants:
                blk = fwd[sid]["results"] if v is None else fwd[sid]["results"][v]
                for name in NAMES:
                    if blk[name]["cagr"] > base_stats[name]["cagr"] + 1e-9:
                        bad.append((v, name, "cagr_above_base"))
                    if "event_window" in blk[name]:
                        ew, bw = blk[name]["event_window"], blk[name]["base_event_window"]
                        if ew["total_return"] > bw["total_return"] + 1e-9:
                            bad.append((v, name, "event_not_worse", ew["total_return"],
                                        bw["total_return"]))
        transmission[sid] = {"ok": not bad, "violations": bad, "asset_level": asset_checks}
    checks["all_finite"] = True
    checks["n_stress_tests"] = int(len(HIST) + len(FORWARD_IDS))
    checks["n_strategies"] = int(len(NAMES))
    return {"checks": checks, "transmission": transmission,
            "base_cagr": {n: base_stats[n]["cagr"] for n in NAMES}}


def clean(obj):
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        if not np.isfinite(v):
            raise ValueError("NaN/Inf 不允许写入 checkpoint")
        return v
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, pd.Timestamp):
        return str(obj.date())
    return obj


def main():
    t0 = time.time()
    os.makedirs(core.CHECKPOINTS_DIR, exist_ok=True)
    strategies, u, rmap, inp_base, states, states_c = build_strategies(core.load_universe())
    base_sims, base_stats, contribs, hist, fwd = run_stress(strategies, u)
    practical = practical_audit(strategies, base_sims, u)
    proxy = proxy_stress_2010_2016(base_stats)
    val = validate(strategies, base_sims, base_stats, hist, fwd, proxy)
    for k, v in val["checks"].items():
        if k.startswith(("T1_", "T2_")):
            assert v, k
    for sid, v in val["transmission"].items():
        assert v["ok"], (sid, v["violations"])
    assert val["checks"]["qdii_premium_charged"]

    payload = {
        "meta": {
            "script": "v13_research/scripts/run_r4_stress_and_practical.py",
            "core": "v13_research/scripts/v13_core.py",
            "round": "V13-R4B",
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "runtime_seconds": _r(time.time() - t0, 3),
            "window": [core.START_DATE, core.END_DATE], "n_days": int(len(u.dates)),
            "annualization": TD, "cost_oneway_base": BASE_COST, "delay_days_base": 1,
            "gold_target_cap": 0.09, "gold_applied_cap": GOLD_CAP,
            "strategies": list(NAMES), "n_stress_tests": len(HIST) + len(FORWARD_IDS),
            "excluded": [".qlib(仅只读sh000300/sh000905收盘价)", ".git", "*.parquet", "*.bin(仅只读qlib close)"],
            "no_existing_repo_file_modified": True, "no_key_output": True,
        },
        "constraints": {
            "strict_T1": "applied[t]=target[t-1]；flipped目标前置段收益逐日一致（已断言）",
            "cost": "基准单边0.2%；情景8为0.3%/0.5%并独立重算换手成本+QDII溢价",
            "listing": "ETF真实上市日前收益NaN且实际持仓严格为0（已断言）",
            "gold": "目标≤9%，实际≤10%，漂移触限次日强制再平衡（已断言）",
            "signal_freeze": "所有前瞻冲击只改资产收益，不改目标权重/状态信号（避免事后前视）",
        },
        "strategy_specs": {n: SPEC[n] for n in NAMES},
        "base_metrics": {n: dict(stats=base_stats[n], **contribs[n]) for n in NAMES},
        "stress_tests": {
            "historical_extremes": hist,
            "forward_shocks": fwd,
        },
        "practicality_audit": practical,
        "proxy_stress_2010_2016": proxy,
        "validation": val,
    }
    payload = clean(payload)
    with open(CHECKPOINT, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, allow_nan=False)
    print("[done] %.2fs -> %s" % (time.time() - t0, CHECKPOINT))
    for name in NAMES:
        st = base_stats[name]
        print("  %-24s CAGR %+.6f MDD %+.6f Sharpe %.6f" %
              (name, st["cagr"], st["mdd"], st["sharpe"]))
    for hid, _a, _b, desc in HIST:
        vals = [(n, hist[hid]["results"][n]) for n in NAMES]
        worst = min(vals, key=lambda x: x[1]["total_return"])
        print("  %-22s %-16s worst_total %+.4f" % (hid, worst[0], worst[1]["total_return"]))


def load_u():
    return core.load_universe()


if __name__ == "__main__":
    main()

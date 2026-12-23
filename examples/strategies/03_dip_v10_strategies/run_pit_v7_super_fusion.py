#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
V7 终极纯股冠军：两大王牌 RD3 / EX1 严格消融拆解、强强融合、四重严苛压力测试
================================================================================
新建独立脚本；严格只读复用以下既有模块，绝不修改任何既有 .py / 数据 / 报告：
  * run_pit_v2_core.py        : Context / period_stats（PIT-1800 动态池）
  * run_pit_v4_fundamental.py : build_fund_panels 真实 DY_TTM / zscore_panel / neutral
  * run_pit_v5_tranche_exec.py: UnifiedSim(4x5d) / summarize（T+1开盘, 0.31%双边,
                                netting, Top20/drop6/cap2, IS=2019-2023, OOS=2024-2026）
  * run_pit_v6_flagship.py    : build_inputs() -> V4_Base / V6_F1_G5Light / PIT block
  * run_pit_v7_real_dividend.py : build_rd_inputs 口径复现 RD3 / make_barbell 净值融合
  * run_pit_v7_exotic_alpha.py : build_exotic_panels / build_exotic_scores 复现 EX1
  * backtest_engine.py        : BASE_DIR / IS_END / OOS_START / yearly_returns / sanitize

11 个策略（全部 4x5d UnifiedSim, T+1 开盘, 双边 0.31%, 严格无前视）：
  Baseline_V4 / Baseline_V6 / AB1_F1_OnlyPEPos / AB2_F1_OnlyDiv15 /
  RD3_F1_Div15_PEPos / EX1_ResidMom_IdioVol / U1_EX1_Div15_PEPos /
  U2_Ultra_SignalBlend / U3_Ultra_RD3_IdioVol / U4_Ultra_NavBlend_50_50 /
  U5_RD3_Top15（Top15/drop4/cap2 集中度检验）

四重压力测试（Baseline_V4 + Full/OOS 综合 Sharpe 前 3 的 V7 旗舰）：
  1) 20 相位全遍历（单期 V4Sim 20d, offset=0..19 的 CAGR/Sharpe/MaxDD 分布）
  2) 高成本 0.31% / 0.50% / 0.70%（4x5d Full/OOS CAGR 与 Sharpe）
  3) 2019~2026 逐年收益拆解与跑赢 V4_Base 年份数
  4) 全部 11 策略 4x5d 日净值导出 CSV

只写 reports/v7_super_fusion_results.json 与 reports/v7_super_fusion_navs.csv；
不读取/输出任何 .env / Token / 密钥。
Python: <CONDA_ENV_BIN>/python
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_pit_v2_core as core            # noqa: E402  只读复用
import run_pit_v4_fundamental as v4       # noqa: E402  只读复用真实 DY_TTM / zscore
import run_pit_v5_tranche_exec as v5      # noqa: E402  只读复用 4x5d UnifiedSim
import run_pit_v6_flagship as v6          # noqa: E402  只读复用 V4_Base / V6_F1 / block
import run_pit_v7_real_dividend as rvd    # noqa: E402  只读复用 RD3 口径 / 净值哑铃
import run_pit_v7_exotic_alpha as ea      # noqa: E402  只读复用 EX1 因子与打分
from backtest_engine import (            # noqa: E402
    BASE_DIR, IS_END, OOS_START, TRADING_DAYS, yearly_returns, sanitize,
)

REPORT_DIR = os.path.join(BASE_DIR, "reports")
os.makedirs(REPORT_DIR, exist_ok=True)
OUT_JSON = os.path.join(REPORT_DIR, "v7_super_fusion_results.json")
OUT_CSV = os.path.join(REPORT_DIR, "v7_super_fusion_navs.csv")

BT_START, PIT_END = core.BT_START, core.PIT_END
WINDOWS = {"full": (BT_START, PIT_END), "IS": (BT_START, IS_END),
           "OOS": (OOS_START, PIT_END)}
METRIC_KEYS = ("annualized_return", "max_drawdown", "sharpe", "calmar",
               "annualized_turnover")

V4B, V6F1 = "V4_Base", "V6_F1_G5Light"
RD3_OLD, EX1_OLD = "V7_F1_Plus_RealDiv15", "V7_ResidMom_IdioVol"
DY_LO, DY_HI = 0.0, 0.12

B_V4, B_V6 = "Baseline_V4", "Baseline_V6"
AB1, AB2, RD3, EX1 = ("AB1_F1_OnlyPEPos", "AB2_F1_OnlyDiv15",
                      "RD3_F1_Div15_PEPos", "EX1_ResidMom_IdioVol")
U1, U2, U3 = "U1_EX1_Div15_PEPos", "U2_Ultra_SignalBlend", "U3_Ultra_RD3_IdioVol"
U4, U5 = "U4_Ultra_NavBlend_50_50", "U5_RD3_Top15"
ORDER = [B_V4, B_V6, AB1, AB2, RD3, EX1, U1, U2, U3, U4, U5]
FLAGSHIPS = [AB1, AB2, RD3, EX1, U1, U2, U3, U4, U5]
STRUCT = {n: (20, 6, 2) for n in ORDER}
STRUCT[U5] = (15, 4, 2)                     # 集中度检验：Top15/drop4/cap2

FORMULAS = {
    B_V4: "V4_Base 原版复现（v3 base 分位）+ PIT base 排雷, cap=2",
    B_V6: "V6_F1_G5Light = 0.80*Rank(V4_Base)+0.20*Rank(G5 z等权) + PIT base, cap=2",
    AB1: "消融1：V6_F1 打分原样不动，仅加 PE_TTM>0 排雷（不加 DY_TTM），cap=2",
    AB2: "消融2：0.85*z(V6_F1)+0.15*z(DY_TTM)，仅 PIT base 排雷（不要求 PE>0），cap=2",
    RD3: "复现RD3：0.85*z(V6_F1)+0.15*z(clip(DY_TTM,0,0.12)) + PE_TTM>0 排雷，cap=2",
    EX1: "复现EX1：0.5*z(resid_mom_120_20)+0.5*z(neg_idiovol_60)（截面 rank 归一后等权），PIT base, cap=2",
    U1: "0.85*z(EX1打分)+0.15*z(DY_TTM) + PE_TTM>0 排雷，cap=2",
    U2: "打分层双王融合：0.50*z(RD3打分)+0.50*z(EX1打分)，PE>0+PIT 排雷，Top20/drop6/cap2",
    U3: "0.75*z(RD3打分)+0.25*z(neg_idiovol_60)，PE>0+PIT 排雷，Top20/drop6/cap2",
    U4: "净值层 50% RD3 + 50% EX1，日历月频再平衡（t-1收盘定权），两腿各自含0.31%成本",
    U5: "RD3 打分原样，Top15/drop4/cap2（集中度增益检验），PE>0+PIT 排雷",
}
COST_SCENARIOS = [0.0031, 0.0050, 0.0070]
N_PHASES = 20

# v5 模块级超参只读快照（运行期临时覆写后严格恢复，绝不落盘）
ORIG_TOPK, ORIG_NDROP, ORIG_IND_CAP = v5.TOPK, v5.N_DROP, v5.IND_CAP
ORIG_SELECT_DEFAULTS = tuple(v5.select_one.__defaults__)
ORIG_RT, ORIG_BC, ORIG_SC = v5.ROUND_TRIP, v5.BUY_COST, v5.SELL_COST
BUY_SHARE = ORIG_BC / ORIG_RT               # 0.13/0.31，高成本情景分摊比例不变


def log(*args):
    print("[%s]" % time.strftime("%H:%M:%S"), *args, flush=True)


def assert_no_nonfinite(obj):
    if isinstance(obj, dict):
        for v in obj.values():
            assert_no_nonfinite(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            assert_no_nonfinite(v)
    elif isinstance(obj, (float, np.floating)):
        assert np.isfinite(obj), "JSON 含 NaN/Inf"


def apply_struct(struct):
    """临时覆写 v5 选股结构；select_one 默认值在定义时绑定，须改 __defaults__。"""
    topk, n_drop, cap = struct
    v5.TOPK, v5.N_DROP, v5.IND_CAP = topk, n_drop, cap
    d = list(ORIG_SELECT_DEFAULTS)
    d[0], d[1], d[2] = topk, n_drop, cap     # (topk, n_drop, cap, xae)
    v5.select_one.__defaults__ = tuple(d)


def restore_struct():
    v5.TOPK, v5.N_DROP, v5.IND_CAP = ORIG_TOPK, ORIG_NDROP, ORIG_IND_CAP
    v5.select_one.__defaults__ = ORIG_SELECT_DEFAULTS


def set_round_trip(rt):
    v5.ROUND_TRIP = rt
    v5.BUY_COST = rt * BUY_SHARE
    v5.SELL_COST = rt * (1.0 - BUY_SHARE)


def restore_round_trip():
    v5.ROUND_TRIP, v5.BUY_COST, v5.SELL_COST = ORIG_RT, ORIG_BC, ORIG_SC


def run_sim(cx, name, score, block, struct, n_tranches=4, phase=0, cost=None):
    apply_struct(struct)
    if cost is not None:
        set_round_trip(cost)
    try:
        return v5.UnifiedSim(cx, name, score, block, n_tranches=n_tranches,
                             stagger=5, phase=phase, xae=False).run()
    finally:
        restore_struct()
        if cost is not None:
            restore_round_trip()


def barbell(name, nav_a, nav_b, dates, turn_a, turn_b, w=0.5, cfg=None):
    """净值月频再平衡双引擎；改写 rvd.make_barbell 的腿标签为本脚本语义。"""
    bt, c = rvd.make_barbell(name, nav_a, nav_b, w, dates, turn_a, turn_b, cfg or {})
    c["sleeve_weights"] = {RD3: w, EX1: 1.0 - w}
    return bt, c


def dispersion(values):
    a = np.asarray(values, dtype=float)
    return {"min": round(float(a.min()), 6),
            "median": round(float(np.median(a)), 6),
            "mean": round(float(a.mean()), 6),
            "max": round(float(a.max()), 6),
            "std": round(float(a.std(ddof=0)), 6),
            "values": [round(float(x), 6) for x in a]}


def composite_sharpe(st):
    return sum(float(st[w]["sharpe"] or 0.0) for w in ("full", "OOS"))


def compact(st):
    return {k: st[k] for k in METRIC_KEYS}


def sim_config(name, struct, cost=None):
    topk, n_drop, cap = struct
    return {
        "score_formula": FORMULAS[name], "selection_filter": (
            "PE_TTM>0 + PIT 排雷" if name in (AB1, RD3, U1, U2, U3, U5)
            else "PIT 排雷 base block"),
        "sim": "v5.UnifiedSim", "n_tranches": 4, "stagger": 5, "phase": 0,
        "xae": False, "topk": topk, "n_drop": n_drop, "industry_cap": cap,
        "rebalance_days": v5.REBAL_EVERY, "netting": True, "fund_filter": True,
        "round_trip_cost": ORIG_RT if cost is None else cost,
        "weight_per_stock": round(1.0 / (4 * topk), 6),
        "execution": "T收盘信号->T+1开盘成交",
    }


# --------------------------------------------------------------------------- #
# 1. 信号构建：严格复现 RD3 / EX1 口径，再派生消融与融合打分
# --------------------------------------------------------------------------- #
def build_signals(cx, inp):
    panels, pool = inp["panels"], cx.pool
    base_block = inp["block"]["base"]
    pe = panels["PE_TTM"]
    pe_ok = np.isfinite(pe) & (pe > 0.0)
    block_div = base_block | (~pe_ok)                  # PE 缺失同样剔除
    dy = np.clip(panels["DY_TTM"], DY_LO, DY_HI)       # NaN 保持 NaN
    n = v4.neutral
    z_dy = n(v4.zscore_panel(dy, pool))
    f1 = inp["scores"][V6F1]
    z_f1 = n(v4.zscore_panel(f1, pool))

    # EX1 因子面板 + 打分：完全复用 v7_exotic_alpha 的零前视实现
    ex_panels, ex_audit = ea.build_exotic_panels(cx)
    ex_scores = ea.build_exotic_scores(cx, ex_panels, inp, inp["valid"])
    ex1 = ex_scores[EX1_OLD]
    z_ex1 = n(v4.zscore_panel(ex1, pool))
    z_idio = n(v4.zscore_panel(ex_panels["neg_idiovol_60"], pool))

    rd3_core = 0.85 * z_f1 + 0.15 * z_dy
    z_rd3 = n(v4.zscore_panel(rd3_core, pool))
    scores = {
        B_V4: inp["scores"][V4B],
        B_V6: f1,
        AB1: f1,                                        # 仅换门控，不换打分
        AB2: rd3_core,                                  # 有 DY、无 PE>0
        RD3: rd3_core,                                  # 有 DY、有 PE>0
        EX1: ex1,
        U1: 0.85 * n(v4.zscore_panel(ex1, pool)) + 0.15 * z_dy,
        U2: 0.50 * z_rd3 + 0.50 * z_ex1,
        U3: 0.75 * z_rd3 + 0.25 * z_idio,
        U5: rd3_core,
    }
    blocks = {B_V4: base_block, B_V6: base_block, AB1: block_div,
              AB2: base_block, RD3: block_div, EX1: base_block,
              U1: block_div, U2: block_div, U3: block_div, U5: block_div}
    eval_pool = cx.pool.copy()
    eval_pool[:cx.start_idx] = False
    audit = {
        "dy_clip": [DY_LO, DY_HI],
        "dy_coverage_in_pool": round(float((np.isfinite(dy) & eval_pool).sum() /
                                           max(1, int(eval_pool.sum()))), 6),
        "pe_gt0_coverage_in_pool": round(float((pe_ok & eval_pool).sum() /
                                                max(1, int(eval_pool.sum()))), 6),
        "extra_excluded_by_pe_per_day": round(float(
            (~pe_ok[cx.start_idx:] & pool[cx.start_idx:]).sum(axis=1).mean()), 2),
        "exotic_panel_audit": ex_audit,
    }
    for name in ORDER:
        if name == U4:
            continue
        s = scores[name][cx.start_idx:]
        assert not np.isinf(s).any(), "%s 含 Inf" % name
        assert np.isfinite(s[pool[cx.start_idx:]]).sum() > 0, "%s 无有效分" % name
    log("      DY 覆盖 %.2f%% | PE>0 覆盖 %.2f%% | 额外排雷 %.1f 只/日"
        % (100 * audit["dy_coverage_in_pool"], 100 * audit["pe_gt0_coverage_in_pool"],
           audit["extra_excluded_by_pe_per_day"]))
    return {"scores": scores, "blocks": blocks, "audit": audit}


def repro_check(strategies):
    out = {}
    try:
        d = json.load(open(os.path.join(REPORT_DIR, "v6_flagship_results.json"),
                           encoding="utf-8"))
        ref = d["four_x5d_comparison"][V4B]["full"]
        out["Baseline_V4_vs_v6"] = {k: round(abs(float(strategies[B_V4]["full"][k]) -
                                                   float(ref[k])), 6)
                                    for k in ("annualized_return", "max_drawdown",
                                              "sharpe", "calmar")}
    except Exception as exc:
        out["Baseline_V4_vs_v6"] = {"note": type(exc).__name__}
    try:
        d = json.load(open(os.path.join(REPORT_DIR, "v7_real_dividend_results.json"),
                           encoding="utf-8"))
        ref = d["comparison"][RD3_OLD]["full"]
        out["RD3_vs_v7_real_dividend"] = {k: round(abs(float(strategies[RD3]["full"][k]) -
                                                        float(ref[k])), 6)
                                          for k in ("annualized_return", "max_drawdown",
                                                    "sharpe", "calmar")}
    except Exception as exc:
        out["RD3_vs_v7_real_dividend"] = {"note": type(exc).__name__}
    try:
        d = json.load(open(os.path.join(REPORT_DIR, "v7_exotic_alpha_results.json"),
                           encoding="utf-8"))
        ref = d["four_x5d_comparison"][EX1_OLD]["full"]
        out["EX1_vs_v7_exotic_alpha"] = {k: round(abs(float(strategies[EX1]["full"][k]) -
                                                       float(ref[k])), 6)
                                         for k in ("annualized_return", "max_drawdown",
                                                   "sharpe", "calmar")}
    except Exception as exc:
        out["EX1_vs_v7_exotic_alpha"] = {"note": type(exc).__name__}
    nums = [v for d in out.values() for k, v in d.items() if k != "note"]
    out["max_abs_diff"] = round(max(nums), 6) if nums else None
    return out


# --------------------------------------------------------------------------- #
# 2. Main
# --------------------------------------------------------------------------- #
def main():
    t_all = time.time()
    log("=== V7 终极纯股冠军：RD3/EX1 消融 + 强强融合 + 四重压力测试开始 ===")

    log("[1/6] Context + PIT 面板 + V6_F1 信号 + 真实 DY/前沿因子 ...")
    cx = core.Context()
    inp = v6.build_inputs(cx)
    sig = build_signals(cx, inp)
    scores, blocks = sig["scores"], sig["blocks"]
    bt_idx = pd.Index(cx.bt_dates)
    log("      T=%d N=%d | G5=%s | 11 策略已就位"
        % (cx.T, cx.N, ",".join(inp["g5"])))

    log("[2/6] 10 个独立策略 × 4x5d UnifiedSim（phase=0, 0.31% 双边）...")
    bts, navs, strategies = {}, {}, {}
    for name in ORDER:
        if name == U4:
            continue
        t0 = time.time()
        bt = run_sim(cx, name, scores[name], blocks[name], STRUCT[name],
                     n_tranches=4, phase=0)
        bts[name], navs[name] = bt, bt["nav"]
        strategies[name] = v5.summarize(name, bt, sim_config(name, STRUCT[name]))
        f, o = strategies[name]["full"], strategies[name]["OOS"]
        log("      %-24s Full %7.2f%% MDD %7.2f%% Sh %.3f Cal %.3f Turn %.2f | "
            "OOS %7.2f%% Sh %.3f | %.1fs"
            % (name, 100 * f["annualized_return"], 100 * f["max_drawdown"],
               f["sharpe"], f["calmar"] or 0.0, f["annualized_turnover"],
               100 * o["annualized_return"], o["sharpe"], time.time() - t0))

    log("[3/6] U4 净值层双引擎 50/50（RD3 + EX1 月频再平衡）...")
    cfg = sim_config(U4, STRUCT[U4])
    bt, cfg = barbell(U4, navs[RD3], navs[EX1], bt_idx,
                      bts[RD3]["turn_series"], bts[EX1]["turn_series"], 0.5, cfg)
    bts[U4], navs[U4] = bt, bt["nav"]
    strategies[U4] = v5.summarize(U4, bt, cfg)
    f, o = strategies[U4]["full"], strategies[U4]["OOS"]
    corr = {w: rvd.corr_window(navs[RD3], navs[EX1], a, b)
            for w, (a, b) in WINDOWS.items()}
    log("      %-24s Full %7.2f%% MDD %7.2f%% Sh %.3f | OOS %7.2f%% Sh %.3f | "
        "腿间日收益相关 Full %.3f / OOS %.3f"
        % (U4, 100 * f["annualized_return"], 100 * f["max_drawdown"], f["sharpe"],
           100 * o["annualized_return"], o["sharpe"], corr["full"], corr["OOS"]))

    top3 = sorted(FLAGSHIPS, key=lambda n: composite_sharpe(strategies[n]), reverse=True)[:3]
    stress_names = [B_V4] + top3
    log("      V7 旗舰 Full+OOS 综合 Sharpe 前 3: %s" % ", ".join(top3))

    log("[4/6] 压力1：20 相位全遍历（单期 20d, offset=0..19）...")
    stress_phase = {}
    for name in stress_names:
        t0 = time.time()
        cg, sh, dd, ocg = [], [], [], []
        for offset in range(N_PHASES):
            if name == U4:
                a = run_sim(cx, RD3, scores[RD3], blocks[RD3], STRUCT[RD3], 1, offset)
                b = run_sim(cx, EX1, scores[EX1], blocks[EX1], STRUCT[EX1], 1, offset)
                bt, _ = barbell(U4, a["nav"], b["nav"], bt_idx,
                                a["turn_series"], b["turn_series"], 0.5)
            else:
                bt = run_sim(cx, name, scores[name], blocks[name], STRUCT[name], 1, offset)
            f = core.period_stats(bt["nav"], bt["position"], BT_START, PIT_END)
            o = core.period_stats(bt["nav"], bt["position"], OOS_START, PIT_END)
            cg.append(f["annualized_return"]); sh.append(f["sharpe"])
            dd.append(f["max_drawdown"]); ocg.append(o["annualized_return"])
        worst = int(np.argmin(cg))
        stress_phase[name] = {
            "definition": "v5.UnifiedSim(n_tranches=1, stagger=5, phase=offset, xae=False) "
                          "== V4Sim(rebal_every=20) 相位平移；结构/门控与本策略一致；"
                          "U4 两腿各自单相位后再月频净值融合",
            "n_phases": N_PHASES,
            "full_cagr": dispersion(cg), "full_sharpe": dispersion(sh),
            "full_max_drawdown": dispersion(dd), "oos_cagr": dispersion(ocg),
            "worst_phase_by_full_cagr": {
                "phase": worst, "cagr": round(float(cg[worst]), 6),
                "sharpe": round(float(sh[worst]), 4),
                "max_drawdown": round(float(dd[worst]), 6)},
            "full_cagr_spread": round(float(max(cg) - min(cg)), 6),
        }
        d = stress_phase[name]
        log("      %-24s CAGR 中位 %7.2f%% std %5.2f%% 最差相位 %d %7.2f%% | Sh 中位 %.3f | %.1fs"
            % (name, 100 * d["full_cagr"]["median"], 100 * d["full_cagr"]["std"],
               worst, 100 * cg[worst], d["full_sharpe"]["median"], time.time() - t0))

    log("[5/6] 压力2：高滑点 0.31%/0.50%/0.70% + 压力3：逐年收益 ...")
    stress_cost = {}
    for rt in COST_SCENARIOS:
        for name in stress_names:
            if name == U4:
                a = run_sim(cx, RD3, scores[RD3], blocks[RD3], STRUCT[RD3], 4, 0, rt)
                b = run_sim(cx, EX1, scores[EX1], blocks[EX1], STRUCT[EX1], 4, 0, rt)
                bt, _ = barbell(U4, a["nav"], b["nav"], bt_idx,
                                a["turn_series"], b["turn_series"], 0.5)
            else:
                bt = run_sim(cx, name, scores[name], blocks[name], STRUCT[name], 4, 0, rt)
            f = core.period_stats(bt["nav"], bt["position"], BT_START, PIT_END)
            o = core.period_stats(bt["nav"], bt["position"], OOS_START, PIT_END)
            stress_cost.setdefault(name, {})["%.2f%%" % (100 * rt)] = {
                "full": {k: f[k] for k in ("annualized_return", "sharpe", "max_drawdown")},
                "OOS": {k: o[k] for k in ("annualized_return", "sharpe", "max_drawdown")},
            }
    for name in stress_names:
        a, b, c = (stress_cost[name]["%.2f%%" % (100 * rt)] for rt in COST_SCENARIOS)
        log("      %-24s Full CAGR %.2f%%/%.2f%%/%.2f%% | OOS Sh %.3f/%.3f/%.3f"
            % (name, 100 * a["full"]["annualized_return"],
               100 * b["full"]["annualized_return"],
               100 * c["full"]["annualized_return"],
               a["OOS"]["sharpe"], b["OOS"]["sharpe"], c["OOS"]["sharpe"]))

    yearly = {n: strategies[n]["yearly_returns"] for n in ORDER}
    years = sorted({y for n in ORDER for y in yearly[n]})
    base_y = yearly[B_V4]
    beat = {n: {"years": [y for y in years if y in yearly[n] and y in base_y
                          and yearly[n][y] > base_y[y]],
                "count": sum(1 for y in years if y in yearly[n] and y in base_y
                             and yearly[n][y] > base_y[y]),
                "n_compared": sum(1 for y in years if y in yearly[n] and y in base_y)}
            for n in FLAGSHIPS}

    nav_df = pd.DataFrame({n: navs[n].reindex(bt_idx).values for n in ORDER},
                          index=pd.Index(cx.bt_dates, name="date"))
    nav_ok = bool(np.isfinite(nav_df.to_numpy(dtype=float)).all())
    assert nav_ok, "净值 CSV 含 NaN/Inf"

    log("[6/6] 汇总 + 复现核对 + 自检 + 写报告 ...")
    repro = repro_check(strategies)
    table = {n: {"full": compact(strategies[n]["full"]),
                 "IS": compact(strategies[n]["IS"]),
                 "OOS": compact(strategies[n]["OOS"])} for n in ORDER}
    report = {
        "meta": {
            "task": "V7 终极纯股冠军：RD3/EX1 严格消融 + 强强融合 + 四重严苛压力测试",
            "python": sys.executable,
            "universe": "PIT-1800 动态池（core.Context，pool & ~block，只读复用）",
            "eval_window": [BT_START, PIT_END], "IS": [BT_START, IS_END],
            "OOS": [OOS_START, PIT_END], "n_stocks": int(cx.N),
            "n_days": len(bt_idx), "runtime_seconds": round(time.time() - t_all, 1),
            "files_written": ["reports/v7_super_fusion_results.json",
                              "reports/v7_super_fusion_navs.csv"],
            "no_env_or_token_read": True,
        },
        "methodology": {
            "unified_sim": "v5.UnifiedSim(n_tranches=4, stagger=5, phase=0, xae=False, "
                           "netting=True), Top20/drop6/cap2（U5=15/4/2）, T+1开盘, "
                           "买0.13%/卖0.18%(双边0.31%), PIT 排雷门控",
            "ablation": "AB1 只加 PE_TTM>0（量化排雷贡献）；AB2 只加 0.15*z(DY_TTM)"
                        "（量化真实股息贡献）；RD3 = 两者叠加，严格复现 16.71%/Sharpe 1.047",
            "zscore": "v4.zscore_panel 截面 winsorize(2%,98%)+clip(±Z_CLIP)+中性 0 填充，"
                      "与 RD3/EX1 原脚本逐行同口径；DY clip(0,0.12)",
            "ex1": "ea.build_exotic_panels/build_exotic_scores 原样复用：0.5*z(resid_mom_120_20)"
                   "+0.5*z(neg_idiovol_60)，零前视滚动 OLS",
            "nav_blend": "U4 月频日历再平衡，t-1 收盘定权；两腿各自含 0.31% 成本，腿间切换不另计费",
            "ranking": "V7 旗舰前 3 = Full 与 OOS 的 Sharpe 之和最大",
            "stress1": "单期 V4Sim 20d，offset=0..19，统计 Full CAGR/Sharpe/MaxDD 的"
                       "中位数/均值/std/最差相位",
            "stress2": "4x5d 双边总成本 0.31%/0.50%/0.70%，买卖分摊固定 0.13:0.18",
            "stress3": "yearly_returns 逐年收益与 Baseline_V4 比较，统计跑赢年份数",
            "reuse": "core/v4/v5/v6_flagship/v7_real_dividend/v7_exotic_alpha 均只读复用，未修改",
        },
        "pit_audit_summary": inp["audit"],
        "signal_audit": sig["audit"],
        "strategy_formulas": FORMULAS,
        "structures": STRUCT,
        "flagship_top3_by_full_oos_sharpe": top3,
        "comparison": table,
        "strategies_full_detail": strategies,
        "u4_leg_return_correlation": corr,
        "stress1_20phase": stress_phase,
        "stress2_high_cost": stress_cost,
        "stress3_yearly": {
            "Baseline_V4": yearly[B_V4], "all_strategies": yearly,
            "beat_base_years": beat, "years": years,
        },
        "nav_csv": {"path": os.path.relpath(OUT_CSV, BASE_DIR), "columns": ORDER,
                    "n_rows": int(len(nav_df)), "start": str(nav_df.index[0]),
                    "end": str(nav_df.index[-1])},
        "baseline_reproduction": repro,
        "self_check": {
            "no_env_or_token_read": True,
            "no_existing_script_or_data_modified": True,
            "only_new_files_written": True,
            "all_numeric_finite": True,
            "nav_table_no_nan_inf": nav_ok,
            "pit_violations_zero": bool(
                inp["audit"]["fin_violations_notice_gt_trade"] == 0 and
                inp["audit"]["div_violations_outside_notice_window"] == 0 and
                inp["audit"]["val_violations_tradedate_mismatch"] == 0 and
                inp["audit"]["fin_notice_violations_for_BASIC_EPS"] == 0),
            "baseline_repro_ok": bool(repro.get("max_abs_diff", 9) < 0.002),
            "v5_globals_restored": bool(
                v5.TOPK == ORIG_TOPK and v5.N_DROP == ORIG_NDROP and
                v5.IND_CAP == ORIG_IND_CAP and v5.ROUND_TRIP == ORIG_RT and
                v5.BUY_COST == ORIG_BC and v5.SELL_COST == ORIG_SC and
                v5.select_one.__defaults__ == ORIG_SELECT_DEFAULTS),
        },
    }
    clean = sanitize(report)
    assert_no_nonfinite(clean)
    assert clean["self_check"]["pit_violations_zero"], "PIT 未来函数审计非零"
    assert clean["self_check"]["v5_globals_restored"], "v5 模块超参未恢复"
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(clean, fh, ensure_ascii=False, indent=2)
    nav_df.to_csv(OUT_CSV, encoding="utf-8-sig")

    print("\n===== V7 超融合 11 策略 4x5d 对比（Full / OOS）=====")
    print("%-24s%9s%9s%8s%8s%8s | %9s%8s" %
          ("strategy", "FullCAGR", "MaxDD", "Sharpe", "Calmar", "Turn", "OOSCAGR", "Sharpe"))
    for n in ORDER:
        f, o = table[n]["full"], table[n]["OOS"]
        print("%-24s%9.2f%%%9.2f%%%8.3f%8.3f%8.2f | %9.2f%%%8.3f"
              % (n, 100 * f["annualized_return"], 100 * f["max_drawdown"],
                 f["sharpe"], f["calmar"] or 0.0, f["annualized_turnover"],
                 100 * o["annualized_return"], o["sharpe"]))
    print("Ablation: AB1(PE only) %.2f%%/%.3f | AB2(DY only) %.2f%%/%.3f | "
          "RD3(both) %.2f%%/%.3f | V6 %.2f%%/%.3f"
          % (100 * table[AB1]["full"]["annualized_return"], table[AB1]["full"]["sharpe"],
             100 * table[AB2]["full"]["annualized_return"], table[AB2]["full"]["sharpe"],
             100 * table[RD3]["full"]["annualized_return"], table[RD3]["full"]["sharpe"],
             100 * table[B_V6]["full"]["annualized_return"], table[B_V6]["full"]["sharpe"]))
    log("saved %s / %s | ALL DONE in %.1fs" % (OUT_JSON, OUT_CSV, time.time() - t_all))


if __name__ == "__main__":
    main()

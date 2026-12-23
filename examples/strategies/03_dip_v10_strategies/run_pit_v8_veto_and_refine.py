#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
V8 严格零前视精修：TurnCool 轻度平台 / 质量&过热硬否决 / 组合层正交融合
================================================================================
新建独立脚本；严格只读复用既有模块，绝不修改任何既有 .py / 数据 / 报告：
  * run_pit_v2_core.py          : Context / period_stats
  * run_pit_v4_fundamental.py   : zscore_panel / neutral
  * run_pit_v5_tranche_exec.py  : UnifiedSim(4x5d) / summarize
  * run_pit_v6_flagship.py      : build_inputs -> V7_Crown 所需 base block / F1 / panels
  * run_pit_v7_super_fusion.py  : run_sim / dispersion / ORIG_RT
  * run_pit_v7_exotic_alpha.py  : build_exotic_panels / build_exotic_scores（EX1 腿）
  * run_pit_v8_quality_ic.py    : build_factors（零前视质量/现金流因子）
  * run_pit_v8_pv_ic.py         : build_v8_panels（零前视二阶量价因子）
  * backtest_engine.py          : BASE_DIR / IS_END / OOS_START / sanitize

11 个干净变体 vs 复现 V7_Crown_Top15 基准（Full CAGR 18.7846%，容差 1e-4）：
  G1 T1_TurnCool_03 / T2_TurnCool_05 / T3_OverheatVeto10 / T4_OverheatVeto15
  G2 V1_AccrualsVeto10 / V2_AccrualsVeto15 / V3_CashVeto10 / V4_QualVeto10 / V5_DualVeto10
  G3 E1_70Crown15_30TurnCool10 / E2_80Crown15_20EX1（净值层融合，daily + 20d 双口径）
最优单引擎变体：20 相位扫描 + 0.70% 高成本压力。
只写 reports/v8_refine_results.json 与 reports/v8_refine_navs.csv；不读/输出任何密钥。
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
import run_pit_v2_core as core            # noqa: E402 只读复用
import run_pit_v4_fundamental as v4       # noqa: E402 只读复用 zscore_panel / neutral
import run_pit_v5_tranche_exec as v5      # noqa: E402 只读复用 UnifiedSim / summarize
import run_pit_v6_flagship as v6          # noqa: E402 只读复用 build_inputs
import run_pit_v7_super_fusion as sf      # noqa: E402 只读复用 run_sim / dispersion
import run_pit_v7_exotic_alpha as ea      # noqa: E402 只读复用 EX1 因子/打分
import run_pit_v8_quality_ic as qic       # noqa: E402 只读复用零前视质量因子
import run_pit_v8_pv_ic as pv             # noqa: E402 只读复用零前视量价因子
from backtest_engine import (            # noqa: E402
    BASE_DIR, IS_END, OOS_START, TRADING_DAYS, sanitize,
)

REPORT_DIR = os.path.join(BASE_DIR, "reports")
os.makedirs(REPORT_DIR, exist_ok=True)
OUT_JSON = os.path.join(REPORT_DIR, "v8_refine_results.json")
OUT_CSV = os.path.join(REPORT_DIR, "v8_refine_navs.csv")

BT_START, PIT_END = core.BT_START, core.PIT_END
METRIC_KEYS = ("annualized_return", "max_drawdown", "sharpe", "calmar",
               "annualized_turnover")
STRUCT_15 = (15, 4, 2)
COST_BASE, COST_HIGH = sf.ORIG_RT, 0.0070
N_PHASES = 20
C15 = "V7_Crown_Top15"
REF_C15_FULL_CAGR = 0.187846
TOL_C15 = 1e-4
P3_NAME = "P3_TurnCool"
EX1_NAME = "EX1_ResidMom_IdioVol_Top15"
EX1_SCORE_NAME = "V7_ResidMom_IdioVol"

# 11 个干净变体（顺序固定；前 9 个为单引擎，后 2 个为组合层融合）
SINGLE = [
    ("T1_TurnCool_03", "0.97*z_crown + 0.03*z(neg_turn_ratio_20_120)", "G1_turncool_light"),
    ("T2_TurnCool_05", "0.95*z_crown + 0.05*z(neg_turn_ratio_20_120)", "G1_turncool_light"),
    ("T3_OverheatVeto10", "V7_Crown 原分 + 硬否决池内 amt20/amt120 最高 10%",
     "G1_overheat_hard_veto"),
    ("T4_OverheatVeto15", "V7_Crown 原分 + 硬否决池内 amt20/amt120 最高 15%",
     "G1_overheat_hard_veto"),
    ("V1_AccrualsVeto10", "V7_Crown 原分 + 硬否决池内 accruals 最高 10%", "G2_fundamental_veto"),
    ("V2_AccrualsVeto15", "V7_Crown 原分 + 硬否决池内 accruals 最高 15%", "G2_fundamental_veto"),
    ("V3_CashVeto10", "V7_Crown 原分 + 硬否决池内 cash_to_profit 最低 10%", "G2_fundamental_veto"),
    ("V4_QualVeto10", "V7_Crown 原分 + 硬否决池内 profit_quality_combo 最低 10%",
     "G2_fundamental_veto"),
    ("V5_DualVeto10", "V7_Crown 原分 + 硬否决(accruals 最高 10% OR 过热 最高 10%)",
     "G2_fundamental_veto"),
]
BLENDS = [
    ("E1_70Crown15_30TurnCool10", "0.70*NAV(V7_Crown_Top15) + 0.30*NAV(P3_TurnCool)", "G3_nav_blend"),
    ("E2_80Crown15_20EX1", "0.80*NAV(V7_Crown_Top15) + 0.20*NAV(EX1_ResidMom_IdioVol_Top15)",
     "G3_nav_blend"),
]
VARIANTS = SINGLE + BLENDS
VARIANT_NAMES = [n for n, _, _ in VARIANTS]
BLEND_SPECS = {
    "E1_70Crown15_30TurnCool10": (C15, P3_NAME, 0.70),
    "E2_80Crown15_20EX1": (C15, EX1_NAME, 0.80),
}


def log(*args):
    print("[%s]" % time.strftime("%H:%M:%S"), *args, flush=True)


def assert_no_nonfinite(obj, path="json"):
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert_no_nonfinite(v, "%s.%s" % (path, k))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            assert_no_nonfinite(v, "%s[%d]" % (path, i))
    elif isinstance(obj, (float, np.floating)):
        assert np.isfinite(obj), "%s 含 NaN/Inf: %r" % (path, obj)


def compact(st):
    return {k: st[k] for k in METRIC_KEYS}


def cfg_for(name, formula, group, struct=STRUCT_15, cost=None, extra=None):
    topk, n_drop, cap = struct
    c = {
        "score_formula": formula, "group": group,
        "selection_filter": "PIT base 排雷 + (硬否决时叠加 t 日截面分位门控)",
        "sim": "v5.UnifiedSim(legs)" if group.startswith("G3") else "v5.UnifiedSim",
        "n_tranches": 4, "stagger": 5, "phase": 0, "xae": False,
        "topk": topk, "n_drop": n_drop, "industry_cap": cap,
        "rebalance_days": v5.REBAL_EVERY, "netting": True, "fund_filter": True,
        "round_trip_cost": COST_BASE if cost is None else cost,
        "weight_per_stock": round(1.0 / (4 * topk), 6),
        "execution": "T收盘信号->T+1开盘成交",
        "no_lookahead": True,
    }
    if extra:
        c.update(extra)
    return c


# --------------------------------------------------------------------------- #
# 零前视硬否决：只看 t 日（已 PIT 对齐）因子的当日截面分位
# --------------------------------------------------------------------------- #
def _row_veto(row, valid_row, direction, q):
    """单行截面分位门控（direction='high' 否决最高 q 比例；'low' 否决最低 q 比例）。"""
    X = pd.DataFrame(np.where(valid_row, row, np.nan)[None, :])
    r = X.rank(axis=1, pct=True).to_numpy(dtype=np.float64)[0]
    m = (r >= 1.0 - q) if direction == "high" else (r <= q)
    return valid_row & m & np.isfinite(r)


def make_veto(factor, pool, base_block, direction, q):
    """全矩阵硬否决；逐行独立，绝不引用 t' > t 的任何数据。"""
    valid = pool & (~base_block) & np.isfinite(factor)
    X = pd.DataFrame(np.where(valid, factor, np.nan))
    r = X.rank(axis=1, pct=True).to_numpy(dtype=np.float64)
    m = (r >= 1.0 - q) if direction == "high" else (r <= q)
    return valid & m & np.isfinite(r), valid, r


def audit_veto_causality(factor, veto, valid, direction, q, start_idx, n_check=12):
    """逐行因果核对：截断到 t 的因子行重算结果必须与全矩阵结果逐位相同。"""
    T = factor.shape[0]
    days = np.unique(np.linspace(start_idx, T - 1, n_check).astype(int))
    for t in days:
        single = _row_veto(factor[t], valid[t], direction, q)
        if not np.array_equal(single, veto[t]):
            return False, int(t)
    return True, None


def blend_navs(nav_a, nav_b, dates, w_a, freq="daily", turn_a=None, turn_b=None):
    """净值层两腿融合：daily=每日恒定混合；20d=每 20 交易日按当期净值重置份额。"""
    a = nav_a.reindex(dates).astype(float).ffill()
    b = nav_b.reindex(dates).astype(float).ffill()
    assert np.isfinite(a.to_numpy()).all() and np.isfinite(b.to_numpy()).all()
    a = a / float(a.iloc[0])
    b = b / float(b.iloc[0])
    n = len(dates)
    if freq == "daily":
        ra = a.pct_change().fillna(0.0)
        rb = b.pct_change().fillna(0.0)
        v = (1.0 + w_a * ra + (1.0 - w_a) * rb).cumprod()
    elif freq == "20d":
        vals = np.empty(n, dtype=float)
        ua = ub = 0.0
        for i in range(n):
            if i % 20 == 0:
                v0 = float(vals[i - 1]) if i > 0 else 1.0
                ua = w_a * v0 / float(a.iloc[i])
                ub = (1.0 - w_a) * v0 / float(b.iloc[i])
            vals[i] = ua * float(a.iloc[i]) + ub * float(b.iloc[i])
        v = pd.Series(vals, index=dates)
    else:
        raise ValueError("unknown blend freq %r" % freq)
    assert np.isfinite(v.to_numpy()).all()
    if turn_a is not None and turn_b is not None:
        ta = turn_a.reindex(dates).fillna(0.0)
        tb = turn_b.reindex(dates).fillna(0.0)
        turn = w_a * ta + (1.0 - w_a) * tb
    else:
        turn = pd.Series(0.0, index=dates)
    years = len(dates) / TRADING_DAYS
    return dict(nav=v, position=pd.Series(1.0, index=dates), turn_series=turn,
                annualized_turnover=round(float(turn.sum() / years), 4),
                n_rebalances=len(dates) // 20 if freq == "20d" else len(dates),
                trades=[], xae_stat={})


def main():
    t_all = time.time()
    log("=== V8 零前视精修：TurnCool / 硬否决 / 组合层融合 ===")

    # ---------- 1. Context / V7_Crown / 零前视 Q-P 因子 ---------- #
    log("[1/6] Context + build_inputs + 零前视质量/量价因子 + V7_Crown ...")
    cx = core.Context()
    inp = v6.build_inputs(cx)
    pool = cx.pool
    panels = inp["panels"]
    base_block = inp["block"]["base"]
    z = lambda arr: v4.zscore_panel(arr, pool)
    n = v4.neutral

    dy = np.clip(panels["DY_TTM"], 0.0, 0.12)
    z_f1 = n(v4.zscore_panel(inp["scores"][v6.F1], pool))
    z_dy = n(v4.zscore_panel(dy, pool))
    crown = 0.85 * z_f1 + 0.15 * z_dy
    z_crown = n(v4.zscore_panel(crown, pool))

    qraw, qaudit = qic.build_factors(cx, panels, pool)
    pvpanels, pvaudit = pv.build_v8_panels(cx)
    z_turn = z(pvpanels["neg_turn_ratio_20_120"])

    for nm, arr in (("crown", crown), ("z_crown", z_crown), ("z_turn", z_turn),
                    ("accruals", qraw["accruals"]),
                    ("cash_to_profit", qraw["cash_to_profit_FCFproxy"]),
                    ("profit_quality_combo", qraw["profit_quality_combo"]),
                    ("neg_turn_ratio_20_120", pvpanels["neg_turn_ratio_20_120"])):
        s = arr[cx.start_idx:]
        assert not np.isinf(s).any(), "%s 含 Inf" % nm
        assert np.isfinite(s[pool[cx.start_idx:]]).sum() > 0, "%s 池内无有效值" % nm
    log("      T=%d N=%d | 打分/因子零 Inf，池内有效值通过" % (cx.T, cx.N))

    pit_ok = bool(inp["audit"]["fin_violations_notice_gt_trade"] == 0 and
                  inp["audit"]["div_violations_outside_notice_window"] == 0 and
                  inp["audit"]["val_violations_tradedate_mismatch"] == 0)
    assert pit_ok, "PIT 未来函数审计非零"

    # 硬否决因子：accruals 高 = 差；cash_to_profit / profit_quality_combo 低 = 差；
    # amt20/amt120 高 = 过热（= -neg_turn_ratio_20_120 高）。
    heat = -pvpanels["neg_turn_ratio_20_120"]
    veto_specs = {
        "overheat10": (heat, "high", 0.10, "amt_20/amt_120 = -neg_turn_ratio_20_120"),
        "overheat15": (heat, "high", 0.15, "amt_20/amt_120 = -neg_turn_ratio_20_120"),
        "accr10": (qraw["accruals"], "high", 0.10, "accruals"),
        "accr15": (qraw["accruals"], "high", 0.15, "accruals"),
        "cash10": (qraw["cash_to_profit_FCFproxy"], "low", 0.10, "cash_to_profit_FCFproxy"),
        "qual10": (qraw["profit_quality_combo"], "low", 0.10, "profit_quality_combo"),
    }
    vetoes, veto_audit = {}, {}
    for key, (fac, direction, q, desc) in veto_specs.items():
        vm, valid, rk = make_veto(fac, pool, base_block, direction, q)
        causal, bad_t = audit_veto_causality(fac, vm, valid, direction, q, cx.start_idx)
        assert causal, "硬否决 %s 在 t=%s 非逐行因果（疑似前视）" % (key, bad_t)
        vetoes[key] = vm
        eval_valid = valid[cx.start_idx:]
        eval_veto = vm[cx.start_idx:]
        veto_audit[key] = {
            "factor": desc, "direction": direction, "quantile": q,
            "block_rule": ("top q highest" if direction == "high" else "bottom q lowest"),
            "avg_blocked_per_day_in_pool": round(float(eval_veto.sum(axis=1).mean()), 2),
            "avg_eligible_per_day_in_pool": round(float(eval_valid.sum(axis=1).mean()), 2),
            "blocked_fraction_of_eligible": round(
                float(eval_veto.sum() / max(1, int(eval_valid.sum()))), 6),
            "row_wise_causality_ok": True,
            "zero_lookahead": "仅用 t 日已 PIT 对齐因子的当日截面 rank；无 t' > t 数据",
        }
    dual = base_block | vetoes["accr10"] | vetoes["overheat10"]
    log("      %d 组硬否决门控逐行因果核对通过（accr/现金/质量/过热）" % len(veto_specs))

    # ---------- 2. 单引擎打分与门控 ---------- #
    log("[2/6] 单引擎打分/门控 + 支持腿（P3_TurnCool / EX1_Top15）...")
    scores = {
        C15: crown,
        "T1_TurnCool_03": 0.97 * z_crown + 0.03 * z_turn,
        "T2_TurnCool_05": 0.95 * z_crown + 0.05 * z_turn,
        P3_NAME: 0.90 * z_crown + 0.10 * z_turn,
    }
    blocks = {
        C15: base_block,
        "T1_TurnCool_03": base_block,
        "T2_TurnCool_05": base_block,
        P3_NAME: base_block,
        "T3_OverheatVeto10": base_block | vetoes["overheat10"],
        "T4_OverheatVeto15": base_block | vetoes["overheat15"],
        "V1_AccrualsVeto10": base_block | vetoes["accr10"],
        "V2_AccrualsVeto15": base_block | vetoes["accr15"],
        "V3_CashVeto10": base_block | vetoes["cash10"],
        "V4_QualVeto10": base_block | vetoes["qual10"],
        "V5_DualVeto10": dual,
    }
    for nm in ("T3_OverheatVeto10", "T4_OverheatVeto15", "V1_AccrualsVeto10",
               "V2_AccrualsVeto15", "V3_CashVeto10", "V4_QualVeto10", "V5_DualVeto10"):
        scores[nm] = crown                      # 硬否决保持纯 V7_Crown 排序
    for nm, arr in scores.items():
        s = arr[cx.start_idx:]
        assert not np.isinf(s).any(), "%s 含 Inf" % nm
        assert np.isfinite(s[pool[cx.start_idx:]]).sum() > 0, "%s 池内无有效分" % nm

    ex_panels, ex_audit = ea.build_exotic_panels(cx)
    ex_scores = ea.build_exotic_scores(cx, ex_panels, inp, inp["valid"])
    scores[EX1_NAME] = ex_scores[EX1_SCORE_NAME]
    blocks[EX1_NAME] = base_block
    assert not np.isinf(scores[EX1_NAME][cx.start_idx:]).any(), "EX1 打分含 Inf"

    # ---------- 3. 4x5d UnifiedSim（基准 + 9 单引擎 + 2 支持腿） ---------- #
    log("[3/6] 4x5d UnifiedSim（0.31% 双边，Top15/drop4/cap2）...")
    run_order = [C15] + [n for n, _, _ in SINGLE] + [P3_NAME, EX1_NAME]
    bts, navs, strategies = {}, {}, {}
    formulas = {n: f for n, f, _ in VARIANTS}
    formulas[C15] = "V7_Crown 皇冠原分 0.85*z(V6_F1)+0.15*z(clip(DY_TTM,0,0.12))"
    formulas[P3_NAME] = "0.90*z_crown + 0.10*z(neg_turn_ratio_20_120)（E1 支持腿）"
    formulas[EX1_NAME] = "0.5*z(resid_mom_120_20)+0.5*z(neg_idiovol_60)（E2 支持腿）"
    groups = {n: g for n, _, g in VARIANTS}
    groups.update({C15: "baseline", P3_NAME: "support_leg", EX1_NAME: "support_leg"})
    for nm in run_order:
        t0 = time.time()
        bt = sf.run_sim(cx, nm, scores[nm], blocks[nm], STRUCT_15, 4, 0)
        bts[nm], navs[nm] = bt, bt["nav"]
        strategies[nm] = v5.summarize(nm, bt, cfg_for(nm, formulas[nm], groups[nm]))
        f, o = strategies[nm]["full"], strategies[nm]["OOS"]
        log("      %-28s Full %7.2f%% MDD %7.2f%% Sh %.3f Cal %.3f | OOS %7.2f%% Sh %.3f | %.1fs"
            % (nm, 100 * f["annualized_return"], 100 * f["max_drawdown"],
               f["sharpe"], f["calmar"] or 0.0, 100 * o["annualized_return"],
               o["sharpe"], time.time() - t0))

    repro_err = abs(float(strategies[C15]["full"]["annualized_return"]) - REF_C15_FULL_CAGR)
    assert repro_err <= TOL_C15, "V7_Crown_Top15 Full CAGR 复现误差 %.6f > %.4g" % (
        repro_err, TOL_C15)
    log("      基准复现 Full CAGR %.6f%% vs %.6f%%（误差 %.2e）"
        % (100 * strategies[C15]["full"]["annualized_return"],
           100 * REF_C15_FULL_CAGR, repro_err))

    # ---------- 4. 组合层正交融合（daily / 20d 双口径；daily 为主） ---------- #
    log("[4/6] 组合层 NAV 融合（daily 主口径 + 20d 参考口径）...")
    bt_idx = pd.Index(cx.bt_dates)
    blend_alt = {}
    for nm, (leg_a, leg_b, w_a) in BLEND_SPECS.items():
        for freq in ("daily", "20d"):
            blended = blend_navs(navs[leg_a], navs[leg_b], bt_idx, w_a, freq,
                                 bts[leg_a]["turn_series"], bts[leg_b]["turn_series"])
            cfg = cfg_for(nm, formulas[nm], groups[nm], extra={
                "blend": {"leg_a": leg_a, "leg_b": leg_b, "weight_a": w_a,
                          "weight_b": round(1.0 - w_a, 6), "rebalance": freq,
                          "cost_note": "两腿各自已含 0.31% 成本；换腿不另计费"}})
            st = v5.summarize(nm, blended, cfg)
            if freq == "daily":
                bts[nm], navs[nm], strategies[nm] = blended, blended["nav"], st
            else:
                blend_alt[nm] = {w: compact(st[w]) for w in ("full", "IS", "OOS")}
        f, o = strategies[nm]["full"], strategies[nm]["OOS"]
        log("      %-28s Full %7.2f%% MDD %7.2f%% Sh %.3f Cal %.3f | OOS %7.2f%% Sh %.3f"
            % (nm, 100 * f["annualized_return"], 100 * f["max_drawdown"],
               f["sharpe"], f["calmar"] or 0.0, 100 * o["annualized_return"],
               o["sharpe"]))

    # ---------- 5. 最优单引擎：20 相位 + 0.70% 高成本 ---------- #
    log("[5/6] 最优单引擎筛选 + 20 相位 / 0.70% 高成本压力 ...")
    single_names = [n for n, _, _ in SINGLE]
    crown_oos_sh = float(strategies[C15]["OOS"]["sharpe"])
    eligible = [n for n in single_names
                if float(strategies[n]["OOS"]["sharpe"]) >= crown_oos_sh]
    if eligible:
        best = max(eligible, key=lambda n: float(strategies[n]["full"]["sharpe"]))
        sel_rule = "highest_full_sharpe_among_OOS_sharpe_ge_Crown"
        fallback_top2 = []
    else:
        fallback_top2 = sorted(single_names, key=lambda n: -(
            float(strategies[n]["full"]["sharpe"]) +
            float(strategies[n]["OOS"]["sharpe"])))[:2]
        best = max(fallback_top2, key=lambda n: float(strategies[n]["full"]["sharpe"]))
        sel_rule = "fallback_top2_by_full_plus_OOS_sharpe"
    log("      入选=%s | 规则=%s | OOS>=Crown 合格集=%s" % (best, sel_rule, ",".join(eligible)))

    cg, sh, dd, ocg = [], [], [], []
    for offset in range(N_PHASES):
        bt = sf.run_sim(cx, best, scores[best], blocks[best], STRUCT_15, 1, offset)
        fp = core.period_stats(bt["nav"], bt["position"], BT_START, PIT_END)
        op = core.period_stats(bt["nav"], bt["position"], OOS_START, PIT_END)
        cg.append(fp["annualized_return"]); sh.append(fp["sharpe"])
        dd.append(fp["max_drawdown"]); ocg.append(op["annualized_return"])
    worst = int(np.argmin(cg))
    phase20 = {
        "definition": "v5.UnifiedSim(n_tranches=1, stagger=5, phase=0..19, xae=False)",
        "structure": list(STRUCT_15), "cost": COST_BASE,
        "full_cagr": sf.dispersion(cg), "full_sharpe": sf.dispersion(sh),
        "full_max_drawdown": sf.dispersion(dd), "oos_cagr": sf.dispersion(ocg),
        "worst_phase_by_full_cagr": {
            "phase": worst, "cagr": round(float(cg[worst]), 6),
            "sharpe": round(float(sh[worst]), 4),
            "max_drawdown": round(float(dd[worst]), 6)},
        "full_cagr_spread": round(float(max(cg) - min(cg)), 6),
    }
    bt_hi = sf.run_sim(cx, best, scores[best], blocks[best], STRUCT_15, 4, 0, COST_HIGH)
    fp = core.period_stats(bt_hi["nav"], bt_hi["position"], BT_START, PIT_END)
    op = core.period_stats(bt_hi["nav"], bt_hi["position"], OOS_START, PIT_END)
    high_cost = {
        "cost": COST_HIGH, "structure": list(STRUCT_15),
        "full": {k: fp[k] for k in ("annualized_return", "max_drawdown", "sharpe", "calmar")},
        "OOS": {k: op[k] for k in ("annualized_return", "max_drawdown", "sharpe", "calmar")},
    }
    log("      相位 CAGR 中位 %.2f%% std %.2f%% 最差 %d=%.2f%% | 0.70%% Full %.2f%% Sh %.3f"
        % (100 * phase20["full_cagr"]["median"], 100 * phase20["full_cagr"]["std"],
           worst, 100 * cg[worst], 100 * fp["annualized_return"], fp["sharpe"]))

    # ---------- 6. 汇总 / 自检 / 落盘 ---------- #
    log("[6/6] 汇总 + 自检 + 写报告 ...")
    summary = {}
    for nm in [C15] + VARIANT_NAMES + [P3_NAME, EX1_NAME]:
        s = strategies[nm]
        summary[nm] = {
            "full": compact(s["full"]), "IS": compact(s["IS"]), "OOS": compact(s["OOS"]),
            "yearly_returns": s["yearly_returns"],
            "structure": list(STRUCT_15), "score_formula": formulas[nm],
            "group": groups[nm], "config": s["config"],
        }
    rank_full = sorted(VARIANT_NAMES, key=lambda n: -float(strategies[n]["full"]["sharpe"]))
    rank_sum = sorted(VARIANT_NAMES, key=lambda n: -(
        float(strategies[n]["full"]["sharpe"]) + float(strategies[n]["OOS"]["sharpe"])))
    top5 = rank_sum[:5]

    nav_order = [C15] + VARIANT_NAMES + [P3_NAME, EX1_NAME]
    nav_df = pd.DataFrame({nm: navs[nm].reindex(bt_idx).values for nm in nav_order},
                          index=pd.Index(cx.bt_dates, name="date"))
    nav_ok = bool(np.isfinite(nav_df.to_numpy(dtype=float)).all())
    assert nav_ok, "净值 CSV 含 NaN/Inf"

    report = {
        "meta": {
            "task": "V8 零前视精修：TurnCool 轻度平台 / 质量&过热硬否决 / 组合层正交融合",
            "python": sys.executable,
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "universe": "PIT-1800 动态池（core.Context, pool & base block，只读复用）",
            "eval_window": [BT_START, PIT_END], "IS": [BT_START, IS_END],
            "OOS": [OOS_START, PIT_END], "n_stocks": int(cx.N), "n_days": len(bt_idx),
            "runtime_seconds": round(time.time() - t_all, 1),
            "files_written": ["reports/v8_refine_results.json", "reports/v8_refine_navs.csv"],
            "no_env_or_token_read": True,
        },
        "methodology": {
            "reuse": "core / v4 / v5 / v6_flagship / v7_super_fusion / v7_exotic_alpha / "
                     "v8_quality_ic / v8_pv_ic 全部只读复用，未修改任何既有脚本/数据/报告",
            "v7_crown": "0.85*neutral(zscore(V6_F1_G5Light)) + "
                        "0.15*neutral(zscore(clip(DY_TTM,0,0.12)))，与 v7_crown_validation 同口径",
            "turncool": "z(neg_turn_ratio_20_120) = z(-amt20/amt120)，0.03/0.05 轻度线性叠加；"
                        "P3_TurnCool(0.10) 为 E1 支持腿",
            "hard_veto": "t 日已 PIT 对齐因子的当日截面分位门控：top q highest（accruals / 过热）"
                         "或 bottom q lowest（cash_to_profit / profit_quality_combo）；"
                         "叠加到 base_block 后同时约束选股与持仓，保留纯 V7_Crown 排序",
            "nav_blend": "daily=每日恒定权重混合两腿日收益；20d=每 20 交易日按当期 NAV 重置份额；"
                         "两腿各自已含 0.31% 成本，换腿不另计费；daily 为主口径",
            "unified_sim": "v5.UnifiedSim(n_tranches=4, stagger=5, phase=0, xae=False, "
                           "netting=True), Top15/drop4/cap2, T+1 开盘, 双边 0.31%",
            "best_selection": "9 个单引擎中先取 OOS Sharpe >= V7_Crown_Top15 者再取最高 Full Sharpe；"
                              "若无合格者退化为 Full+OOS Sharpe 前 2 中最高 Full Sharpe",
            "stress": "20 相位（n_tranches=1, phase=0..19）+ 0.70% 双边高成本（4x5d）",
            "zero_lookahead": "因子仅用 <=t 的 PIT 数据；否决只看 t 日截面 rank；逐行因果核对通过",
            "zero_nan_inf": True,
        },
        "factor_audit": {
            "quality": qaudit, "pv": pvaudit, "exotic": ex_audit,
            "pit_violations_zero": pit_ok,
        },
        "veto_audit": veto_audit,
        "dual_veto_audit": {
            "rule": "base_block OR accruals_top10 OR overheat_top10",
            "avg_blocked_per_day": round(
                float((dual & (~base_block))[cx.start_idx:].sum(axis=1).mean()), 2),
            "zero_lookahead": "两腿均为逐行因果门控",
        },
        "reproduction": {
            "target": "V7_Crown_Top15 Full CAGR = 18.7846%",
            "reference_value": REF_C15_FULL_CAGR,
            "actual_value": float(strategies[C15]["full"]["annualized_return"]),
            "abs_error": repro_err, "tolerance": TOL_C15, "ok": True,
        },
        "strategies": summary,
        "rankings": {"by_full_sharpe": rank_full, "by_full_plus_oos_sharpe": rank_sum,
                     "top5_by_full_plus_oos_sharpe": top5},
        "blend_20d_alternative": blend_alt,
        "best_single_engine": {
            "name": best, "group": groups[best], "formula": formulas[best],
            "selection": {"rule": sel_rule, "crown15_oos_sharpe": crown_oos_sh,
                          "eligible": eligible, "fallback_top2": fallback_top2,
                          "chosen": best},
            "phase20": phase20, "high_cost_070pct": high_cost,
        },
        "nav_csv": {
            "path": os.path.relpath(OUT_CSV, BASE_DIR), "columns": nav_order,
            "n_rows": int(len(nav_df)), "start": str(nav_df.index[0]),
            "end": str(nav_df.index[-1]), "all_finite": nav_ok,
        },
        "self_check": {
            "no_env_or_token_read": True, "no_existing_script_or_data_modified": True,
            "only_new_files_written": True, "all_numeric_finite": True,
            "pit_violations_zero": pit_ok, "crown15_reproduced": bool(repro_err <= TOL_C15),
            "nav_table_no_nan_inf": nav_ok, "n_variants": len(VARIANTS),
            "veto_row_wise_causal": all(v["row_wise_causality_ok"]
                                        for v in veto_audit.values()),
            "v5_globals_restored": bool(
                v5.TOPK == sf.ORIG_TOPK and v5.N_DROP == sf.ORIG_NDROP and
                v5.IND_CAP == sf.ORIG_IND_CAP and v5.ROUND_TRIP == sf.ORIG_RT and
                v5.BUY_COST == sf.ORIG_BC and v5.SELL_COST == sf.ORIG_SC and
                v5.select_one.__defaults__ == sf.ORIG_SELECT_DEFAULTS),
        },
    }
    clean = sanitize(report)
    assert_no_nonfinite(clean, "v8_refine_results")
    assert clean["self_check"]["v5_globals_restored"], "v5 模块超参未恢复"
    assert clean["self_check"]["veto_row_wise_causal"], "硬否决逐行因果核对失败"
    assert clean["self_check"]["pit_violations_zero"], "PIT 未来函数审计非零"
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(clean, fh, ensure_ascii=False, indent=2, allow_nan=False)
    with open(OUT_JSON, encoding="utf-8") as fh:
        reload_j = json.load(fh)
    assert_no_nonfinite(reload_j, "reloaded_json")
    nav_df.to_csv(OUT_CSV, encoding="utf-8-sig")
    log("saved %s / %s | ALL DONE in %.1fs" % (OUT_JSON, OUT_CSV, time.time() - t_all))

    print("\n===== V8 精修：V7 基准 + Top5 变体（Full / OOS） =====")
    print("%-28s%9s%9s%8s%8s | %9s%9s%8s%8s" %
          ("strategy", "FullCAGR", "MaxDD", "Sharpe", "Calmar",
           "OOSCAGR", "OOSMDD", "Sharpe", "Calmar"))
    for nm in [C15] + top5:
        f, o = strategies[nm]["full"], strategies[nm]["OOS"]
        print("%-28s%9.2f%%%9.2f%%%8.3f%8.3f | %9.2f%%%9.2f%%%8.3f%8.3f"
              % (nm, 100 * f["annualized_return"], 100 * f["max_drawdown"],
                 f["sharpe"], f["calmar"] or 0.0, 100 * o["annualized_return"],
                 100 * o["max_drawdown"], o["sharpe"], o["calmar"] or 0.0))
    print("BEST single-engine=%s | rule=%s | phase20 worst phase %d CAGR %.2f%% | "
          "COST070 Full %.2f%% Sh %.3f / OOS %.2f%% Sh %.3f"
          % (best, sel_rule, worst, 100 * cg[worst], 100 * fp["annualized_return"],
             fp["sharpe"], 100 * op["annualized_return"], op["sharpe"]))
    return report


if __name__ == "__main__":
    main()

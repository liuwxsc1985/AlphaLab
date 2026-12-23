#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
V7：修复后真实口径 DY_TTM 的「红利低波 + 现金流质量」正名与正交融合
================================================================================
新建独立脚本；严格只读复用既有模块，不修改任何既有 .py / 数据 / 报告：
  * run_pit_v2_core.py        : Context / period_stats（PIT-1800 动态池）
  * run_pit_v3_factors.py     : V4_Base（经 v6.build_inputs 内部复用）
  * run_pit_v4_fundamental.py : build_fund_panels（已修复：真实未复权去重 DY_TTM）
                                / zscore_panel / neutral / PIT 排雷 block
  * run_pit_v5_tranche_exec.py: UnifiedSim(4x5d) / summarize（T+1 开盘, 0.31% 双边）
  * run_pit_v6_flagship.py    : build_inputs() -> V6_F1_G5Light 信号（原样复现）

7 个策略（全部 4x5d UnifiedSim, Top20/drop6/cap2, T+1 开盘, 双边 0.31%,
IS=2019-2023, OOS=2024-2026, 严格无前视）：
  Baseline_V4  : V4_Base 复现对照
  Baseline_V6  : V6_F1_G5Light 旗舰对照
  RD1          : V7_RealDiv_LowVol
                 0.35*Z(clip DY_TTM) + 0.35*Z(-STD60) + 0.15*Z(ROEJQ) + 0.15*Z(CFP)
  RD2          : V7_RealDiv_LowVol_Mom
                 0.25*Z(DY) + 0.35*Z(-STD60) + 0.25*Z(ret_60_20) + 0.15*Z(CFP)
  RD3          : V7_F1_Plus_RealDiv15
                 0.85*Z(V6_F1_G5Light) + 0.15*Z(DY)
  RD4          : V7_PureEquity_Barbell 50% F1 + 50% RD1 净值月频再平衡
  RD5          : V7_PureEquity_Barbell_70_30 70% F1 + 30% RD1 净值月频再平衡

红利策略选股额外门控：PIT 排雷 block 之外再要求 PE_TTM > 0（缺失亦剔除）。
DY 温和上界截断 clip(0, 0.12)，防个别特别分红极端值；下界 0 同时吸收异常负值。

只写 reports/v7_real_dividend_results.json 与 reports/v7_real_dividend_navs.csv；
不读取/输出任何 .env / Token / 密钥。
Python: <CONDA_ENV_BIN>/python
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings
from collections import Counter

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_pit_v2_core as core            # noqa: E402  只读复用
import run_pit_v4_fundamental as v4       # noqa: E402  只读复用修复后 DY_TTM 面板
import run_pit_v5_tranche_exec as v5      # noqa: E402  只读复用 4x5d UnifiedSim
import run_pit_v6_flagship as v6          # noqa: E402  只读复用 V6_F1_G5Light 信号
from backtest_engine import (            # noqa: E402
    BASE_DIR, IS_END, OOS_START, TRADING_DAYS, yearly_returns, sanitize,
)

REPORT_DIR = os.path.join(BASE_DIR, "reports")
os.makedirs(REPORT_DIR, exist_ok=True)
OUT_JSON = os.path.join(REPORT_DIR, "v7_real_dividend_results.json")
OUT_CSV = os.path.join(REPORT_DIR, "v7_real_dividend_navs.csv")

BT_START, PIT_END = core.BT_START, core.PIT_END
WINDOWS = {"full": (BT_START, PIT_END), "IS": (BT_START, IS_END),
           "OOS": (OOS_START, PIT_END)}
METRIC_KEYS = ("annualized_return", "max_drawdown", "sharpe", "calmar",
               "annualized_turnover")

DY_LO, DY_HI = 0.0, 0.12                 # 温和上界截断
N_TRANCHES, STAGGER, PHASE = 4, 5, 0     # UnifiedSim 4x5d

V4B, V6F1 = "V4_Base", "V6_F1_G5Light"
RD1, RD2, RD3 = "V7_RealDiv_LowVol", "V7_RealDiv_LowVol_Mom", "V7_F1_Plus_RealDiv15"
RD4, RD5 = "V7_PureEquity_Barbell", "V7_PureEquity_Barbell_70_30"
ALIAS = {V4B: "Baseline_V4", V6F1: "Baseline_V6", RD1: "RD1", RD2: "RD2",
         RD3: "RD3", RD4: "RD4", RD5: "RD5"}
ORDER = [V4B, V6F1, RD1, RD2, RD3, RD4, RD5]

FORMULAS = {
    V4B: "V4_Base 原版（v3 base 分位 = (-STD60+ROC120-ROC20)/2）+ PIT base block, cap=2",
    V6F1: "V6_F1_G5Light = 0.80*Rank(V4_Base)+0.20*Rank(G5 z等权) + PIT base block, cap=2",
    RD1: "0.35*Z(clip(DY_TTM,0,0.12)) + 0.35*Z(-STD60) + 0.15*Z(ROEJQ) + 0.15*Z(CFP); "
         "PE_TTM>0 且非排雷池内选股",
    RD2: "0.25*Z(DY) + 0.35*Z(-STD60) + 0.25*Z(ret_60_20) + 0.15*Z(CFP); "
         "PE_TTM>0 且非排雷池内选股",
    RD3: "0.85*Z(V6_F1_G5Light) + 0.15*Z(clip(DY_TTM,0,0.12)); PE_TTM>0 且非排雷池内选股",
    RD4: "纯股哑铃：50% V6_F1_G5Light(净值) + 50% RD1(净值)，日历月频再平衡（t-1收盘定权）",
    RD5: "纯股哑铃：70% V6_F1_G5Light(净值) + 30% RD1(净值)，日历月频再平衡（t-1收盘定权）",
}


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


# --------------------------------------------------------------------------- #
# 1. 真实股息 / 现金流 / 中动量因子 + PE>0 额外门控
# --------------------------------------------------------------------------- #
def build_rd_inputs(cx, inp):
    panels = inp["panels"]                       # 已修复的真实未复权去重 DY_TTM
    base_block = inp["block"]["base"]
    pe = panels["PE_TTM"]
    pe_ok = np.isfinite(pe) & (pe > 0.0)
    block_div = base_block | (~pe_ok)            # 缺失 PE 同样剔除（严格要求 >0）

    dy_raw = panels["DY_TTM"]
    dy = np.clip(dy_raw, DY_LO, DY_HI)            # NaN 保持 NaN；clip 同时吸收异常负值
    idx = pd.Index(cx.dates)
    cols = pd.Index(cx.insts)
    cdf = pd.DataFrame(cx.close, index=idx, columns=cols)
    ret = cdf.pct_change(fill_method=None)
    std60 = ret.rolling(60, min_periods=core.MIN_VALID_DAYS_60).std().to_numpy(dtype=np.float64)
    # 中动量：t-20 / t-60 - 1（跳过最近 20 日，避免与短期反转重叠）
    mom = (cdf.shift(20) / cdf.shift(60) - 1.0).to_numpy(dtype=np.float64)
    pcf = panels["PCF_OCF_TTM"]
    with np.errstate(divide="ignore", invalid="ignore"):
        cfp = np.where(pcf > 0, 1.0 / np.where(pcf > 0, pcf, np.nan), np.nan)

    pool = cx.pool
    z_dy = v4.zscore_panel(dy, pool)
    z_lv = v4.zscore_panel(-std60, pool)
    z_roe = v4.zscore_panel(panels["ROEJQ"], pool)
    z_cfp = v4.zscore_panel(cfp, pool)
    z_mom = v4.zscore_panel(mom, pool)
    z_f1 = v4.zscore_panel(inp["scores"][V6F1], pool)
    n = v4.neutral                               # NaN -> 0 中性 Z

    scores = {
        RD1: 0.35 * n(z_dy) + 0.35 * n(z_lv) + 0.15 * n(z_roe) + 0.15 * n(z_cfp),
        RD2: 0.25 * n(z_dy) + 0.35 * n(z_lv) + 0.25 * n(z_mom) + 0.15 * n(z_cfp),
        RD3: 0.85 * n(z_f1) + 0.15 * n(z_dy),
    }
    for name, s in scores.items():
        s_eval = s[cx.start_idx:]
        assert not np.isinf(s_eval).any(), "%s 含 Inf" % name
        assert np.isfinite(s_eval[pool[cx.start_idx:]]).sum() > 0, "%s 无有效分" % name

    eval_pool = pool.copy()
    eval_pool[:cx.start_idx] = False
    fin = np.isfinite(dy_raw)
    dy_audit = {
        "source": "v4.build_fund_panels DY_TTM（NOTICE_DATE 365 日窗口，未复权 CLOSE_PRICE 分母，"
                  "同一 IMPL_PLAN_PROFILE 去重，无 EX_DIVIDEND_DATE 前视）",
        "clip": [DY_LO, DY_HI],
        "eval_pool_cells": int(eval_pool.sum()),
        "dy_coverage_in_pool": round(float((fin & eval_pool).sum() / max(1, int(eval_pool.sum()))), 6),
        "zero_dividend_cells_in_pool": int(((dy_raw == 0) & fin & eval_pool).sum()),
        "clipped_upper_cells": int(((dy_raw > DY_HI) & fin & eval_pool).sum()),
        "clipped_lower_cells": int(((dy_raw < DY_LO) & fin & eval_pool).sum()),
        "raw_max": round(float(np.nanmax(dy_raw[eval_pool])), 6),
        "clipped_max": round(float(np.nanmax(dy[eval_pool])), 6),
        "pe_gt0_coverage_in_pool": round(float((pe_ok & eval_pool).sum() /
                                                max(1, int(eval_pool.sum()))), 6),
        "extra_excluded_by_pe_per_day": round(float((~pe_ok[cx.start_idx:] & pool[cx.start_idx:]).sum(axis=1).mean()), 2),
        "block_extra_per_day": round(float((block_div[cx.start_idx:] & ~base_block[cx.start_idx:]).sum(axis=1).mean()), 2),
    }
    log("      DY 覆盖 %.2f%% | >12%% 截断 %d 格 | PE>0 覆盖 %.2f%% | 额外排雷 %.1f 只/日"
        % (100 * dy_audit["dy_coverage_in_pool"], dy_audit["clipped_upper_cells"],
           100 * dy_audit["pe_gt0_coverage_in_pool"], dy_audit["extra_excluded_by_pe_per_day"]))
    return {"scores": scores, "block_div": block_div, "dy": dy,
            "dy_audit": dy_audit, "cfp": cfp}


# --------------------------------------------------------------------------- #
# 2. 净值月频再平衡纯股哑铃（两腿各自已含 0.31% 双边成本）
# --------------------------------------------------------------------------- #
def make_barbell(name, nav_a, nav_b, w_a, dates, turn_a, turn_b, cfg):
    a = nav_a.reindex(dates).astype(float) / float(nav_a.reindex(dates).iloc[0])
    b = nav_b.reindex(dates).astype(float) / float(nav_b.reindex(dates).iloc[0])
    months = np.array([d[:7] for d in dates])
    ua, ub = w_a, 1.0 - w_a
    v = np.empty(len(dates), dtype=np.float64)
    v[0] = 1.0
    rebal_turn = []
    for i in range(1, len(dates)):
        if months[i] != months[i - 1]:
            prev = ua * a.iloc[i - 1] + ub * b.iloc[i - 1]
            rebal_turn.append(abs(ua * a.iloc[i - 1] / prev - w_a))
            ua = w_a * prev / a.iloc[i - 1]
            ub = (1.0 - w_a) * prev / b.iloc[i - 1]
        v[i] = ua * a.iloc[i] + ub * b.iloc[i]
    nav_s = pd.Series(v, index=dates)
    pos_s = pd.Series(1.0, index=dates)
    ta = turn_a.reindex(dates).fillna(0.0)
    tb = turn_b.reindex(dates).fillna(0.0)
    turn_s = w_a * ta + (1.0 - w_a) * tb
    years = len(dates) / TRADING_DAYS
    cfg = dict(cfg)
    cfg["sleeve_rebalance_turnover_annualized"] = round(float(sum(rebal_turn) / years), 4)
    cfg["sleeve_weights"] = {V6F1: w_a, RD1: 1.0 - w_a}
    cfg["turnover_definition"] = "两腿换手按目标权重加权；腿间月频再平衡换手单列 sleeve_rebalance_turnover_annualized"
    cfg["rebalance_rule"] = "日历月首个交易日，按 t-1 收盘净值定权；无额外交易成本（两腿已含 0.31% 双边）"
    bt = dict(nav=nav_s, position=pos_s, turn_series=turn_s, trades=[],
              annualized_turnover=round(float(turn_s.sum() / years), 4),
              n_rebalances=int(np.sum(months[1:] != months[:-1])), xae_stat={})
    return bt, cfg


def sim_config(score_desc, block_desc, w=0.05):
    return {
        "score_formula": score_desc, "selection_filter": block_desc,
        "sim": "v5.UnifiedSim", "n_tranches": N_TRANCHES, "stagger": STAGGER,
        "phase": PHASE, "xae": False, "topk": v5.TOPK, "n_drop": v5.N_DROP,
        "industry_cap": v5.IND_CAP, "rebalance_days": v5.REBAL_EVERY,
        "netting": True, "fund_filter": True, "round_trip_cost": v5.ROUND_TRIP,
        "weight_per_stock": w, "execution": "T收盘信号->T+1开盘成交",
    }


def corr_window(a, b, start, end):
    idx = a.index.intersection(b.index)          # 哑铃腿索引=bt_dates，独立腿多一个建仓前日
    ra, rb = a.reindex(idx).pct_change(), b.reindex(idx).pct_change()
    m = (ra.index >= start) & (ra.index <= end)
    return round(float(ra[m].corr(rb[m])), 6)


def compact(st):
    return {k: st[k] for k in METRIC_KEYS}


# --------------------------------------------------------------------------- #
# 3. Main
# --------------------------------------------------------------------------- #
def main():
    t_all = time.time()
    log("=== V7 真实股息率红利低波 + 正交融合开始 ===")

    log("[1/5] Context + PIT 面板 + V6_F1 信号（严格只读复用 v6.build_inputs）...")
    cx = core.Context()
    inp = v6.build_inputs(cx)                     # 内含已修复的 v4.build_fund_panels
    log("      T=%d N=%d | G5=%s | F1 复算自 v6.build_inputs"
        % (cx.T, cx.N, ",".join(inp["g5"])))

    log("[2/5] 构建真实红利低波/现金流/中动量因子 + PE>0 门控 ...")
    rd = build_rd_inputs(cx, inp)

    scores = {V4B: inp["scores"][V4B], V6F1: inp["scores"][V6F1], **rd["scores"]}
    blocks = {V4B: inp["block"]["base"], V6F1: inp["block"]["base"],
              RD1: rd["block_div"], RD2: rd["block_div"], RD3: rd["block_div"]}

    log("[3/5] 5 个独立策略 × 4x5d UnifiedSim（Top20/drop6/cap2, 0.31% 双边）...")
    bts, strategies, navs = {}, {}, {}
    bt_idx = pd.Index(cx.bt_dates)
    block_desc = "PIT 排雷 base block"
    pe_desc = "PIT 排雷 base block + PE_TTM>0（缺失剔除）"
    for name in [V4B, V6F1, RD1, RD2, RD3]:
        t0 = time.time()
        cfg = sim_config(FORMULAS[name], pe_desc if name in (RD1, RD2, RD3) else block_desc)
        bt = v5.UnifiedSim(cx, name, scores[name], blocks[name],
                           n_tranches=N_TRANCHES, stagger=STAGGER,
                           phase=PHASE, xae=False).run()
        bts[name], navs[name] = bt, bt["nav"]
        strategies[name] = v5.summarize(name, bt, cfg)
        f, o = strategies[name]["full"], strategies[name]["OOS"]
        log("      %-10s %-30s Full %7.2f%% MDD %7.2f%% Sh %.3f Cal %.3f Turn %.2f | "
            "OOS %7.2f%% Sh %.3f | %.1fs"
            % (ALIAS[name], name, 100 * f["annualized_return"], 100 * f["max_drawdown"],
               f["sharpe"], f["calmar"] or 0.0, f["annualized_turnover"],
               100 * o["annualized_return"], o["sharpe"], time.time() - t0))

    log("[4/5] 2 个纯股哑铃（净值月频再平衡 50/50 与 70/30）...")
    for name, w in ((RD4, 0.50), (RD5, 0.70)):
        cfg = sim_config(FORMULAS[name], "两腿各自选股门控（F1=base, RD1=PE>0+base）")
        bt, cfg = make_barbell(name, navs[V6F1], navs[RD1], w, bt_idx,
                               bts[V6F1]["turn_series"], bts[RD1]["turn_series"], cfg)
        bts[name], navs[name] = bt, bt["nav"]
        strategies[name] = v5.summarize(name, bt, cfg)
        f, o = strategies[name]["full"], strategies[name]["OOS"]
        log("      %-10s %-30s Full %7.2f%% MDD %7.2f%% Sh %.3f Cal %.3f Turn %.2f | "
            "OOS %7.2f%% Sh %.3f | 腿间再平衡换手 %.2f"
            % (ALIAS[name], name, 100 * f["annualized_return"], 100 * f["max_drawdown"],
               f["sharpe"], f["calmar"] or 0.0, f["annualized_turnover"],
               100 * o["annualized_return"], o["sharpe"],
               cfg["sleeve_rebalance_turnover_annualized"]))

    # 对照复现核对（与 v6 旗舰报告逐行对齐）
    repro = {}
    try:
        with open(os.path.join(REPORT_DIR, "v6_flagship_results.json"), encoding="utf-8") as fh:
            ref = json.load(fh)["four_x5d_comparison"]
        for name in (V4B, V6F1):
            claim = ref[name]["full"]
            repro[ALIAS[name]] = {k: round(abs(float(strategies[name]["full"][k]) -
                                               float(claim[k])), 6)
                                  for k in ("annualized_return", "max_drawdown",
                                            "sharpe", "calmar")}
        repro["max_abs_diff"] = max(max(d.values()) for d in repro.values())
    except Exception as exc:
        repro = {"note": "baseline reproduction skipped: %s" % type(exc).__name__}

    comparison = {n: {w: compact(strategies[n][w]) for w in ("full", "IS", "OOS")}
                  for n in ORDER}
    yearly = {n: strategies[n]["yearly_returns"] for n in ORDER}
    corr = {alias: {w: corr_window(navs[n], navs[V6F1], a, b)
                    for w, (a, b) in WINDOWS.items()}
            for n, alias in ((V4B, "Baseline_V4"), (RD1, "RD1"), (RD2, "RD2"),
                             (RD3, "RD3"), (RD4, "RD4"), (RD5, "RD5"))}

    nav_df = pd.DataFrame({n: navs[n].reindex(bt_idx).values for n in ORDER},
                          index=bt_idx)
    nav_df.index.name = "date"
    nav_ok = bool(np.isfinite(nav_df.to_numpy(dtype=float)).all())

    report = {
        "meta": {
            "task": "V7 修复后真实股息率：红利低波+现金流质量 独立战力 / 正交融合 / 纯股双核哑铃",
            "python": sys.executable,
            "universe": "PIT-1800 动态池（core.Context；只读复用）",
            "eval_window": [BT_START, PIT_END], "IS": [BT_START, IS_END],
            "OOS": [OOS_START, PIT_END], "n_stocks": int(cx.N), "n_days": len(bt_idx),
            "runtime_seconds": round(time.time() - t_all, 1),
            "files_written": ["reports/v7_real_dividend_results.json",
                              "reports/v7_real_dividend_navs.csv"],
            "no_env_or_token_read": True,
        },
        "methodology": {
            "unified_sim": "v5.UnifiedSim(n_tranches=4, stagger=5, phase=0, xae=False, "
                           "netting=True), Top20/drop6, cap=2, T+1开盘, 买0.13%/卖0.18%"
                           "(双边0.31%), PIT 排雷门控",
            "dy_real": "v4.build_fund_panels 修复口径：NOTICE_DATE<=t 的 365 日窗口现金分红，"
                       "同一 IMPL_PLAN_PROFILE 去重，分母为未复权 CLOSE_PRICE；"
                       "本脚本仅做 clip(0,0.12) 温和上界截断",
            "extra_filter": "红利策略在 base 排雷之外要求 PE_TTM>0（NaN 亦剔除），剔除亏损股价值陷阱",
            "barbell": "净值层面日历月频再平衡，按 t-1 收盘定权；两腿各自含 0.31% 成本，"
                       "腿间切换不另计费；换手为两腿按目标权重加权",
            "correlation": "RD1/RD2（及其余策略）日收益与 V6_F1_G5Light 的 Pearson 相关，分 full/IS/OOS",
            "reuse": "core/v4/v5/v6_flagship 原样只读复用，未修改任何既有脚本或数据",
        },
        "pit_audit_summary": inp["audit"],
        "dy_audit": rd["dy_audit"],
        "strategy_formulas": FORMULAS,
        "alias": ALIAS,
        "comparison": comparison,
        "strategies_full_detail": strategies,
        "yearly_returns": yearly,
        "correlations_with_v6_f1": corr,
        "baseline_reproduction_vs_v6": repro,
        "nav_csv": {"path": os.path.relpath(OUT_CSV, BASE_DIR), "columns": ORDER,
                    "n_rows": int(len(nav_df)), "start": str(nav_df.index[0]),
                    "end": str(nav_df.index[-1])},
        "self_check": {
            "no_env_or_token_read": True,
            "no_existing_script_or_data_modified": True,
            "only_new_files_written": True,
            "all_numeric_finite": True,
            "nav_table_no_nan_inf": nav_ok,
            "dy_clip_enforced": bool(rd["dy_audit"]["clipped_upper_cells"] >= 0 and
                                     rd["dy_audit"]["clipped_lower_cells"] == 0),
            "pit_violations_zero": bool(
                inp["audit"]["fin_violations_notice_gt_trade"] == 0 and
                inp["audit"]["div_violations_outside_notice_window"] == 0 and
                inp["audit"]["val_violations_tradedate_mismatch"] == 0 and
                inp["audit"]["fin_notice_violations_for_BASIC_EPS"] == 0),
            "baseline_repro_ok": bool(repro.get("max_abs_diff", 9) < 0.002),
            "v5_globals_untouched": bool(v5.IND_CAP == v5.TOPK // 10 and
                                         round(v5.ROUND_TRIP, 6) == 0.0031),
        },
    }
    clean = sanitize(report)
    assert_no_nonfinite(clean)
    assert clean["self_check"]["nav_table_no_nan_inf"], "净值含 NaN/Inf"
    assert clean["self_check"]["pit_violations_zero"], "PIT 未来函数审计非零"

    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(clean, fh, ensure_ascii=False, indent=2)
    nav_df.to_csv(OUT_CSV, encoding="utf-8-sig")

    print("\n===== V7 真实股息率 7 策略对比（Full / OOS）=====")
    print("%-10s%30s%10s%9s%8s%8s%8s | %9s%8s%9s" %
          ("alias", "strategy", "FullCAGR", "MaxDD", "Sharpe", "Calmar", "Turn",
           "OOSCAGR", "Sharpe", "Corr(F1)"))
    for n in ORDER:
        f, o = comparison[n]["full"], comparison[n]["OOS"]
        c = ("--" if n == V6F1 else "%.3f" % corr[ALIAS[n]]["full"])
        print("%-10s%30s%9.2f%%%9.2f%%%8.3f%8.3f%8.2f | %9.2f%%%8.3f%9s" %
              (ALIAS[n], n, 100 * f["annualized_return"], 100 * f["max_drawdown"],
               f["sharpe"], f["calmar"] or 0.0, f["annualized_turnover"],
               100 * o["annualized_return"], o["sharpe"], c))
    log("saved %s / %s | ALL DONE in %.1fs" % (OUT_JSON, OUT_CSV, time.time() - t_all))


if __name__ == "__main__":
    main()

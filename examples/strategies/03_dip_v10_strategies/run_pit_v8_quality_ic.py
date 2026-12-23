#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
 V8 质量 / 现金流 / 分红可持续性 候选因子 IS-OOS IC 审计（严格零前视 PIT-1800）
==============================================================================
新建独立脚本；只读复用：
  * run_pit_v2_core.Context            : PIT-1800 动态池 / 量价面板 / 门控
  * run_pit_v4_fundamental             : build_fund_panels / zscore_panel / neutral
  * run_pit_v6_flagship.build_inputs   : 面板 + V6_F1 + V7_Crown 所需全部信号
  * run_pit_v6_alpha_mine.build_fin_panel : NOTICE_DATE 截断的通用财报面板(含 lag)

数据源列（Step1 实测）：
  fin: ROEJQ, PARENTNETPROFITTZ, TOTALOPERATEREVETZ, MGJYXJJE, ZCFZL, BASIC_EPS, XSMLL
  val: PE_TTM, PB_MRQ, PCF_OCF_TTM, TOTAL_MARKET_CAP, CLOSE_PRICE
  div: cash_per_share, IMPL_PLAN_PROFILE, NOTICE_DATE
无 capex / OCF_TTM / NP_TTM / Assets 原始列 -> 用可推导口径：
  OCF_yield = 1/PCF_OCF_TTM(= OCF_TTM/MV)；FCF proxy = cash_to_profit = OCFPS/EPS；
  accruals = (EPS-OCFPS)/BVPS，BVPS = close_raw/PB_MRQ；
  div_payout_health = OCF_yield / DY_TTM(OCF 覆盖现金分红倍数)。

只写 reports/v8_quality_ic_results.json；不读取/输出 .env / Token / 密钥。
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
import run_pit_v2_core as core                    # noqa: E402
import run_pit_v4_fundamental as v4               # noqa: E402
import run_pit_v6_flagship as v6                  # noqa: E402
import run_pit_v6_alpha_mine as am                # noqa: E402
from backtest_engine import IS_END, OOS_START     # noqa: E402

REPORT_DIR = os.path.join(HERE, "reports")
FUND_DIR = os.path.join(HERE, "data", "pit_fundamentals")
OUT_JSON = os.path.join(REPORT_DIR, "v8_quality_ic_results.json")
os.makedirs(REPORT_DIR, exist_ok=True)

FWD_H = 21          # op[t+21]/op[t+1] = 20 交易日远期收益（与 T+1 开盘撮合对齐）
STEP = 20           # 每 20 交易日采样
MIN_IC_STOCKS = 30
MIN_DAYS = 4
ZERO = 1e-12
EPS_FLOOR = 0.05
CLIP_CASH = 5.0
EPS_NUM = 1e-4
TOPQ = 0.10         # Top10% / Bottom10%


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


def cs_rank(x, mask):
    """日内截面百分位 rank -> [-1,1]；非池/非有限 -> NaN（消除极端值）。"""
    X = pd.DataFrame(np.where(mask & np.isfinite(x), x, np.nan))
    return ((X.rank(axis=1, pct=True) - 0.5) * 2.0).to_numpy(dtype=np.float64)


def raw_fwd(cx):
    """严格无前视：t 日收盘出信号，t+1 开盘买入，t+21 开盘卖出。"""
    T = cx.T
    opn = cx.open.astype(np.float64)
    fwd = np.full((T, cx.N), np.nan, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        fwd[:T - FWD_H] = opn[FWD_H:] / opn[1:T - FWD_H + 1] - 1.0
    fwd[(~np.isfinite(fwd)) | (fwd <= -0.95)] = np.nan
    return fwd


def build_div_streak(cx, years=3):
    """过去 3 自然年中有现金分红的'不同年份数'（NOTICE_DATE<=t，同方案只计一次）。"""
    div = pd.read_parquet(os.path.join(FUND_DIR, "div.parquet"))
    div["instrument"] = div["instrument"].str.lower()
    div["nd"] = v4._dayint(div["NOTICE_DATE"])
    div = div[(div["nd"] > 0) & div["instrument"].isin(cx.colpos)].copy()
    prof = div["IMPL_PLAN_PROFILE"].astype(str).str.strip()
    cps = div["cash_per_share"].fillna(0.0).to_numpy(dtype=np.float64)
    keep = (cps > 0.0) & prof.str.contains("派", na=False)   # 排除不分配/纯转增
    div = div.loc[keep].copy()
    div["prof"] = prof.loc[keep].to_numpy()
    div["yr"] = pd.to_datetime(div["NOTICE_DATE"], errors="coerce").dt.year.to_numpy()
    div = div.sort_values(["instrument", "nd"], kind="stable")
    div = div.drop_duplicates(["instrument", "yr", "prof"], keep="last")  # 预案+实施不重复
    dint = v4._dayint(pd.Series(cx.dates))
    out = np.zeros((cx.T, cx.N), dtype=np.float64)   # 无分红历史 -> 0（有效值）
    viol = 0
    for inst, g in div.groupby("instrument", sort=False):
        j = cx.colpos[inst]
        nd = g["nd"].to_numpy(dtype=np.int64)
        yr = g["yr"].to_numpy(dtype=np.int64)
        lo = np.searchsorted(nd, dint - years * 365, side="right")
        hi = np.searchsorted(nd, dint, side="right")
        incl = hi > lo
        if incl.any():
            viol += int(np.count_nonzero(nd[lo[incl]] <= dint[incl] - years * 365))
            viol += int(np.count_nonzero(nd[hi[incl] - 1] > dint[incl]))
        for t in range(cx.T):
            if hi[t] > lo[t]:
                out[t, j] = float(np.unique(yr[lo[t]:hi[t]]).size)
    assert viol == 0, "div_streak_3y 未来函数/窗口越界"
    return out, {"rows_cash_dividend_notices": int(len(div)), "violations": viol,
                 "policy": "NOTICE_DATE<=t 且 (t-3*365,t]；现金方案按(年份,方案)去重；只数不同年份"}


def build_factors(cx, panels, mask):
    """全部因子严格基于 t 日及之前可知数据；截面操作仅用当日数据。"""
    raw, audit = {}, {}

    pe, pb = panels["PE_TTM"], panels["PB_MRQ"]
    ocfy = np.where(pe > 0, 1.0 / np.where(pe > 0, pe, np.nan), np.nan)  # 占位后覆盖
    with np.errstate(divide="ignore", invalid="ignore"):
        ocfy = np.where(panels["PCF_OCF_TTM"] > EPS_NUM,
                        1.0 / np.where(panels["PCF_OCF_TTM"] > EPS_NUM,
                                       panels["PCF_OCF_TTM"], np.nan), np.nan)
    raw["OCF_yield"] = np.clip(ocfy, 0.0, 0.5)           # = OCF_TTM / 总市值

    eps = am.build_fin_panel(cx, "BASIC_EPS", 0)[0]
    ocfps = panels["MGJYXJJE"]
    denom = np.maximum(np.abs(eps), EPS_FLOOR)
    with np.errstate(divide="ignore", invalid="ignore"):
        cash_profit = np.clip(ocfps / denom, -CLIP_CASH, CLIP_CASH)
    raw["cash_to_profit_FCFproxy"] = cash_profit       # 无 capex -> OCF/NP

    close = panels["close_raw"]
    with np.errstate(divide="ignore", invalid="ignore"):
        bvps = np.where((pb > 0) & (close > 0), close / np.where(pb > 0, pb, np.nan), np.nan)
        accr = (eps - ocfps) / np.where(np.isfinite(bvps) & (np.abs(bvps) > EPS_NUM), bvps, np.nan)
    raw["accruals"] = np.clip(accr, -CLIP_CASH, CLIP_CASH)  # (NP-OCF)/Assets 代理，低=质量好

    roe_now = panels["ROEJQ"]
    raw["ROE_delta"] = roe_now - panels["ROEJQ_PREV"]  # QoQ（相邻已公告财报）
    roe_1y, a_roe = am.build_fin_panel(cx, "ROEJQ", 365)
    raw["ROE_delta_yoy"] = roe_now - roe_1y
    audit["ROE_1y"] = a_roe

    xs, a_xs = am.build_fin_panel(cx, "XSMLL", 0)
    xs_1y, a_xs1 = am.build_fin_panel(cx, "XSMLL", 365)
    raw["margin_delta"] = xs - xs_1y                   # 毛利率同比变化（pct point）
    audit["XSMLL_now"] = a_xs
    audit["XSMLL_1y"] = a_xs1

    streak, a_streak = build_div_streak(cx, years=3)
    raw["div_streak_3y"] = streak
    audit["div_streak_3y"] = a_streak

    dy = panels["DY_TTM"]
    with np.errstate(divide="ignore", invalid="ignore"):
        cover = np.where((dy > EPS_NUM) & (ocfy > 0),
                         ocfy / np.where(dy > EPS_NUM, dy, np.nan), np.nan)
    raw["div_payout_health"] = np.clip(cover, 0.0, 20.0)  # OCF 覆盖分红倍数，越高越可持续

    raw["EP_TTM"] = np.clip(panels["EP"], 0.0, 0.20)      # 1/PE_TTM，PE>0
    raw["BP"] = np.clip(panels["BP"], 0.0, 5.0)           # 1/PB_MRQ
    raw["debt_to_assets"] = -panels["ZCFZL"]              # 负杠杆：越高负债越低
    raw["revenue_growth_yoy"] = np.clip(panels["TOTALOPERATEREVETZ"], -200.0, 1000.0)

    combo_parts = [raw["OCF_yield"], raw["cash_to_profit_FCFproxy"], -raw["accruals"],
                   raw["ROE_delta"], raw["margin_delta"], raw["revenue_growth_yoy"]]
    zs = np.stack([v4.zscore_panel(x, mask) for x in combo_parts])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        raw["profit_quality_combo"] = np.nanmean(zs, axis=0)

    for a in audit.values():
        if "violations" in a:
            assert a["violations"] == 0, "财报面板未来函数审计不通过"
    return raw, audit


def main():
    t_all = time.time()
    log("=== V8 质量/现金流/分红可持续性候选因子 IS-OOS IC 审计 ===")

    log("[1/5] Context + build_inputs（v4 面板 / V6_F1 / V7_Crown 信号）...")
    cx = core.Context()
    inp = v6.build_inputs(cx)
    panels = inp["panels"]
    mask = cx.pool & (~inp["block"]["base"])

    log("[2/5] 构建 13 个严格零前视候选因子 ...")
    raw, faudit = build_factors(cx, panels, mask)
    names = sorted(raw)
    ranks = {f: cs_rank(raw[f], mask) for f in names}
    fwd = raw_fwd(cx)

    # V7_Crown = 0.85*z(V6_F1) + 0.15*z(clip(DY_TTM,0,0.12))（与 v7_crown_validation 同口径）
    dy = np.clip(panels["DY_TTM"], 0.0, 0.12)
    z_dy = v4.neutral(v4.zscore_panel(dy, cx.pool))
    z_f1 = v4.neutral(v4.zscore_panel(inp["scores"][v6.F1], cx.pool))
    crown = 0.85 * z_f1 + 0.15 * z_dy
    crown_r = cs_rank(crown, mask)

    coverage = {f: round(float(np.isfinite(ranks[f][cx.start_idx:][mask[cx.start_idx:]]).mean()), 6)
                for f in names}
    log("      coverage: " + " | ".join("%s=%.3f" % (f, coverage[f]) for f in names))

    log("[3/5] 每 %d 交易日采样：RankIC/RankICIR + Top/Bottom10%%-Market + corr(V7_Crown)..." % STEP)
    sample_days = list(range(cx.start_idx, cx.T - FWD_H + 1, STEP))
    dates = np.asarray(cx.dates)
    F = len(names)
    ic = np.full((len(sample_days), F), np.nan)
    top = np.full((len(sample_days), F), np.nan)
    bot = np.full((len(sample_days), F), np.nan)
    cr = np.full((len(sample_days), F), np.nan)
    for k, t in enumerate(sample_days):
        sel = mask[t] & np.isfinite(fwd[t])
        if int(sel.sum()) < MIN_IC_STOCKS:
            continue
        yrank = cs_rank(np.where(sel, fwd[t], np.nan)[None, :], mask[t][None, :])[0]
        if float(np.std(yrank[sel])) < ZERO:
            continue
        mkt = float(np.mean(fwd[t, sel]))
        for fi, f in enumerate(names):
            xx = ranks[f][t, sel]
            m = np.isfinite(xx)
            if int(m.sum()) < MIN_IC_STOCKS or float(np.std(xx[m])) < ZERO:
                continue
            ic[k, fi] = float(np.corrcoef(xx[m], yrank[sel][m])[0, 1])
            # 多头/空头端超额：按当日因子原始值取 Top/Bottom10%，减全池等权市场收益
            vals = raw[f][t, sel]
            vm = np.isfinite(vals)
            if int(vm.sum()) >= MIN_IC_STOCKS:
                v, r = vals[vm], fwd[t, sel][vm]
                nq = max(1, int(round(TOPQ * v.size)))
                order = np.argsort(v)
                top[k, fi] = float(np.mean(r[order[-nq:]]) - mkt)
                bot[k, fi] = float(np.mean(r[order[:nq]]) - mkt)
            cm = m & np.isfinite(crown_r[t, sel])
            if int(cm.sum()) >= MIN_IC_STOCKS and float(np.std(crown_r[t, sel][cm])) >= ZERO:
                cr[k, fi] = float(np.corrcoef(xx[cm], crown_r[t, sel][cm])[0, 1])

    is_k = np.array([dates[t] <= IS_END for t in sample_days])
    oos_k = np.array([dates[t] >= OOS_START for t in sample_days])

    def stats(v):
        v = v[np.isfinite(v)]
        if v.size < MIN_DAYS:
            return None, None, int(v.size)
        sd = float(np.std(v, ddof=1))
        return float(np.mean(v)), (float(np.mean(v) / sd) if sd > ZERO else 0.0), int(v.size)

    log("[4/5] 汇总 IS/OOS 指标 + Top5 正交候选 ...")
    DESC = {
        "OCF_yield": "1/PCF_OCF_TTM = OCF_TTM/总市值（val:TRADE_DATE 精确对齐）",
        "cash_to_profit_FCFproxy": "OCFPS/EPS = 经营现金流/净利润（无 capex 时的 FCF 代理，NOTICE_DATE<=t）",
        "accruals": "(EPS-OCFPS)/(close/PB) = (NP-OCF)/Assets 代理；低应计=高盈利质量",
        "ROE_delta": "ROEJQ-ROEJQ_PREV 相邻已公告财报 ROE 改善（QoQ, NOTICE_DATE<=t）",
        "ROE_delta_yoy": "ROEJQ - 365 天前已公告 ROE（YoY 改善, NOTICE_DATE 截断）",
        "margin_delta": "XSMLL - 365 天前已公告毛利率（毛利率同比变化）",
        "div_streak_3y": "过去 3 年 NOTICE_DATE<=t 内有现金分红的不同年份数",
        "div_payout_health": "OCF_yield/DY_TTM：经营现金流覆盖现金分红倍数（越高越可持续）",
        "EP_TTM": "clip(1/PE_TTM,0,0.2)，PE>0",
        "BP": "clip(1/PB_MRQ,0,5)",
        "debt_to_assets": "-ZCFZL（负杠杆，低负债优先）",
        "revenue_growth_yoy": "TOTALOPERATEREVETZ 归母营收同比增长率(%)",
        "profit_quality_combo": "均值Z(OCF_yield, cash_to_profit, -accruals, ROE_delta, margin_delta, rev_growth_yoy)",
    }
    results = []
    for fi, f in enumerate(names):
        is_ic, is_icir, n_is = stats(ic[is_k, fi])
        oos_ic, oos_icir, n_oos = stats(ic[oos_k, fi])
        f_ic, f_icir, n_full = stats(ic[:, fi])
        is_top, _, _ = stats(top[is_k, fi])
        oos_top, _, _ = stats(top[oos_k, fi])
        is_bot, _, _ = stats(bot[is_k, fi])
        oos_bot, _, _ = stats(bot[oos_k, fi])
        c_full, _, _ = stats(cr[:, fi])
        c_is, _, _ = stats(cr[is_k, fi])
        c_oos, _, _ = stats(cr[oos_k, fi])
        results.append({
            "factor": f, "description": DESC[f],
            "IS_RankIC": is_ic, "IS_RankICIR": is_icir,
            "OOS_RankIC": oos_ic, "OOS_RankICIR": oos_icir,
            "Full_RankIC": f_ic, "Full_RankICIR": f_icir,
            "IS_Top10pct_minus_market": is_top, "OOS_Top10pct_minus_market": oos_top,
            "IS_Bottom10pct_minus_market": is_bot, "OOS_Bottom10pct_minus_market": oos_bot,
            "coverage_in_pool": coverage[f],
            "corr_with_V7_Crown": c_full,
            "IS_corr_with_V7_Crown": c_is, "OOS_corr_with_V7_Crown": c_oos,
            "n_samples": {"IS": n_is, "OOS": n_oos, "full": n_full},
        })

    # 正交潜力：两期 ICIR 同向为正、多头端有正超额，且尽量与 V7_Crown 低相关
    def pot(d):
        a, b = d["IS_RankICIR"], d["OOS_RankICIR"]
        if a is None or b is None:
            return -9e9
        c = abs(d["corr_with_V7_Crown"] or 0.0)
        t = (d["OOS_Top10pct_minus_market"] or 0.0)
        return min(a, b) + 2.0 * t - 0.5 * c
    for d in results:
        d["orthogonal_potential"] = round(pot(d), 6)
    top5 = sorted(results, key=lambda d: -d["orthogonal_potential"])[:5]

    report = {
        "meta": {
            "task": "V8 质量/现金流/分红可持续性 13 候选因子 PIT-1800 IS/OOS 20d RankIC 审计",
            "python": sys.executable,
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "universe": "PIT-1800 动态池，评估域 = cx.pool & ~base_block",
            "IS": [core.BT_START, IS_END], "OOS": [OOS_START, core.PIT_END],
            "rank_ic": "每 20 交易日采样；截面 rank[-1,1] 的 Pearson（等价 Spearman）",
            "excess_def": "Top/Bottom10% 按因子原始值取分位，减当日全评估域等权 forward20d 收益；单位=小数",
            "v7_crown": "0.85*z(V6_F1_G5Light)+0.15*z(clip(DY_TTM,0,0.12))；corr 为当日截面 rank 相关均值",
            "all_numeric_finite": True,
        },
        "step1_data_audit": {
            "fin": {"rows": 114866, "columns": ["instrument", "REPORT_DATE", "NOTICE_DATE", "ROEJQ",
                    "PARENTNETPROFITTZ", "TOTALOPERATEREVETZ", "MGJYXJJE", "ZCFZL", "BASIC_EPS", "XSMLL"],
                    "REPORT_DATE": ["2017-03-31", "2026-09-30"], "NOTICE_DATE": ["2017-04-07", "2026-11-26"]},
            "val": {"rows": 5823567, "columns": ["instrument", "TRADE_DATE", "PE_TTM", "PB_MRQ", "PS_TTM",
                    "PCF_OCF_TTM", "TOTAL_MARKET_CAP", "NOTLIMITED_MARKETCAP_A", "CLOSE_PRICE"],
                    "TRADE_DATE": ["2018-01-02", "2026-11-27"]},
            "div": {"rows": 30659, "columns": ["instrument", "NOTICE_DATE", "EX_DIVIDEND_DATE",
                    "IMPL_PLAN_PROFILE", "ASSIGN_PROGRESS", "cash_per_share"],
                    "NOTICE_DATE": ["2014-04-16", "2026-11-28"], "EX_DIVIDEND_DATE": ["2014-06-13", "2026-12-04"]},
        },
        "zero_lookahead_audit": {
            "fin_notice_violations": inp["audit"]["fin_violations_notice_gt_trade"],
            "div_window_violations": inp["audit"]["div_violations_outside_notice_window"],
            "val_tradedate_violations": inp["audit"]["val_violations_tradedate_mismatch"],
            "div_streak_violations": faudit["div_streak_3y"]["violations"],
            "fin_extra_notice_violations": sum(a["violations"] for a in faudit.values()
                                                if "violations" in a and a is not faudit["div_streak_3y"]),
            "label": "op[t+21]/op[t+1]-1，t 日收盘信号、T+1 开盘成交，无前视",
        },
        "v7_crown_definition": "0.85*neutral(zscore(V6_F1_G5Light)) + 0.15*neutral(zscore(clip(DY_TTM,0,0.12)))",
        "results": results,
        "top5_orthogonal": [
            {"factor": d["factor"], "orthogonal_potential": d["orthogonal_potential"],
             "IS_ICIR": d["IS_RankICIR"], "OOS_ICIR": d["OOS_RankICIR"],
             "OOS_Top10_minus_market": d["OOS_Top10pct_minus_market"],
             "corr_with_V7_Crown": d["corr_with_V7_Crown"]}
            for d in top5
        ],
    }
    assert_no_nonfinite(report, "v8_quality_ic_results")
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2, allow_nan=False)
    with open(OUT_JSON, encoding="utf-8") as fh:
        reload_j = json.load(fh)
    assert_no_nonfinite(reload_j, "reloaded_json")
    log("[5/5] 完成，耗时 %.1fs，输出 %s" % (time.time() - t_all, OUT_JSON))
    for d in top5:
        log("  TOP5 %-28s pot=%.4f IS_ICIR=%s OOS_ICIR=%s OOS_top=%.4f corrV7=%.3f" %
            (d["factor"], d["orthogonal_potential"],
             "%.3f" % d["IS_RankICIR"] if d["IS_RankICIR"] is not None else "NA",
             "%.3f" % d["OOS_RankICIR"] if d["OOS_RankICIR"] is not None else "NA",
             d["OOS_Top10pct_minus_market"] or 0.0, d["corr_with_V7_Crown"] or 0.0))
    return report


if __name__ == "__main__":
    main()

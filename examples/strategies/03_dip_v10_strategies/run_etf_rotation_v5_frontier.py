#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
V5 懒人全天候 / 核心卫星 ETF 策略族前沿 (run_etf_rotation_v5_frontier.py)

任务: 突破 ETF_V3_CorrPen_VolTarget (Full CAGR ~6.05% 低波天花板), 在同一 15 只 ETF 池 /
往返 0.12% 成本 / T+1 开盘撮合 / IS(2019-2023)+OOS(2024-2026) 下, 严格无前视地测试
1 个基线 + 4 个 V5 策略 (月频 ~20 交易日调仓, 总仓位 100% 无杠杆), 导出全部日净值供 V7
母基金使用。

严格约束:
  * 只新建本脚本 + reports/v7_etf_v5_results.json + reports/v7_etf_v5_navs.csv;
    不修改任何既有脚本/数据/结果; ETF 数据只读本地 15 个 CSV 缓存, 不联网抓取。
  * 复用 base 的日历/T+1 引擎/指标, v2 的 60/120 趋势信号, v3 的扩容池/相关惩罚/
    暖机合格规则, v4 的 V3 基线精确复现与工具函数。所有 V3 参数沿用其 IS 网格选定值
    (gamma=1.0, cap=0.50, target=6%); E5_4 的 trend-down 乘子仅用 IS CAGR 网格选定,
    OOS 完全不参与任何选择/调参。
  * 零未来函数: 复合动量/逆波动率/MA120 全部在完整历史(含 2019 前暖机)上滚动计算,
    只用到 T 日收盘数据, 由 base.backtest 于 T+1 开盘成交; 新 ETF 满 120 个有效交易日
    才入池, 之前权重恒为 0。
  * 无杠杆: 所有 V5 目标权重 >=0 且 sum=1.0 (Baseline 因波动目标降仓可能 sum<1, 仍<=1)。

策略:
  Baseline ETF_V3_CorrPen_VolTarget  : V3 原样精确复现 (对照)
  E5_1     ETF_V5_CoreSatellite_50_50: 50% 国债+黄金逆波动率压舱石 + 50% 权益复合动量
                                       Top2 等权 (跌破 MA120 的槽位切国债 ETF)
  E5_2     ETF_V5_CoreSatellite_30_70: 进取版 30/70, 目标 CAGR 10%+ 且 MaxDD > -10%
  E5_3     ETF_V5_DualMom_InvVol_Top4: 剔除复合动量<=0 后 Top4 按 60 日逆波动率配权,
                                       单券上限 0.35, 余仓配国债 ETF
  E5_4     ETF_V5_Global_AllWeather_Tilt: 四大类每类选 60/120 复合动量最优 1 只, 类间逆
                                       波动率配权, 权益+黄金按 close>MA120 上浮至最高 70%
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import run_etf_rotation as base
import run_etf_rotation_v2 as v2
import run_etf_rotation_v3 as v3
import run_etf_rotation_v4_allweather as v4

BASE = Path(__file__).resolve().parent
REPORT_DIR = BASE / "reports"
OUT_JSON = REPORT_DIR / "v7_etf_v5_results.json"
OUT_NAV = REPORT_DIR / "v7_etf_v5_navs.csv"
V3_JSON = REPORT_DIR / "etf_v3_results.json"

START, END, IS_END, OOS_START = base.START, base.END, base.IS_END, base.OOS_START
ALL_CODES = list(v3.ALL_CODES)                  # 15 只 ETF
MIN_VALID_DAYS = v3.MIN_VALID_DAYS
BOND_PRIMARY = "511010"                         # 国债 ETF: 全程合格, 满仓承接
GOLD = "518880"                                 # 黄金 ETF
CORE_CODES = [BOND_PRIMARY, GOLD]               # 压舱石: 国债 + 黄金
MOM_S, MOM_L = 60, 120                           # 复合动量窗口
MA_LONG = v2.MA_LONG                            # 120
VOL_WINDOW = v3.RP_WINDOW                        # 60
MOM_W_S, MOM_W_L = 0.5, 0.5                     # 复合动量 = 0.5*ret60 + 0.5*ret120

ASSET_GROUPS = dict(v4.ASSET_GROUPS)            # 四大类 (仅用既有 15 只池)
RISK_GROUPS = ["A股权益", "海外权益", "商品黄金"]
BOND_GROUP = "债券避险"
EQUITY_CODES = ASSET_GROUPS["A股权益"] + ASSET_GROUPS["海外权益"]
CORE_W1, SAT_W1 = 0.50, 0.50                    # E5_1 压舱石 / 卫星仓位
CORE_W2, SAT_W2 = 0.30, 0.70                    # E5_2 压舱石 / 卫星仓位
TOPK = 4
SINGLE_CAP = 0.35                               # E5_3 单券上限
UP_MULT = 2.0                                   # E5_4 趋势向上乘子 (确保强趋势时触达 70% 上限)
DOWN_GRID = [0.10, 0.25, 0.40, 0.60]            # E5_4 趋势向下乘子候选 (仅用 IS CAGR 选定)
DOWN_MULT = DOWN_GRID[-1]                        # 默认; main() 中会被 IS 网格结果覆盖
RISK_CAP = 0.70                                 # E5_4 权益+黄金总权重上限

STRATS = [
    "ETF_V3_CorrPen_VolTarget",
    "ETF_V5_CoreSatellite_50_50",
    "ETF_V5_CoreSatellite_30_70",
    "ETF_V5_DualMom_InvVol_Top4",
    "ETF_V5_Global_AllWeather_Tilt",
]
V5_STRATS = STRATS[1:]


# -----------------------------------------------------------------------------
# 工具
# -----------------------------------------------------------------------------
def normalize_full(w):
    """截断负权并归一到 sum=1.0; 空仓则全配国债 ETF。"""
    w = {c: max(float(v), 0.0) for c, v in w.items() if float(v) > 0.0}
    tot = sum(w.values())
    if tot <= 1e-12:
        return {BOND_PRIMARY: 1.0}
    return {c: v / tot for c, v in w.items()}


def invvol_weight(codes, vol_row, cap=None, leftover_to_bond=True):
    """按 60 日年化波动率倒数配权; 可选单券上限, 触顶余量转国债 ETF。"""
    inv = {}
    for c in codes:
        v = float(vol_row.get(c, np.nan))
        if np.isfinite(v) and v > 1e-6:
            inv[c] = 1.0 / v
    if not inv:
        return {BOND_PRIMARY: 1.0}
    tot = sum(inv.values())
    w = {c: v / tot for c, v in inv.items()}
    if cap is not None:
        capped, leftover = {}, 0.0
        for c, v in w.items():
            if v > cap:
                capped[c] = cap
                leftover += v - cap
            else:
                capped[c] = v
        if leftover > 1e-12:
            if leftover_to_bond:
                capped[BOND_PRIMARY] = capped.get(BOND_PRIMARY, 0.0) + leftover
            else:
                free = [c for c, v in capped.items() if v < cap - 1e-12]
                ft = sum(capped[c] for c in free)
                for c in free:
                    capped[c] += leftover * capped[c] / ft if ft > 1e-12 else 0.0
        w = capped
    return normalize_full(w)


def signal_frames(close_all, dates):
    """在完整历史 (含 2019 前暖机) 上滚动计算所有信号; 仅用截至当日收盘数据。"""
    px = v4.full_history_px(close_all, dates)
    lr = np.log(px).diff()
    ret_s = px / px.shift(MOM_S) - 1.0
    ret_l = px / px.shift(MOM_L) - 1.0
    comp = MOM_W_S * ret_s + MOM_W_L * ret_l
    vol60 = lr.rolling(VOL_WINDOW).std(ddof=1) * np.sqrt(252.0)
    ma120 = px.rolling(MA_LONG).mean()
    return {"px": px, "comp": comp, "vol60": vol60, "ma120": ma120}


def trend_up(px_row, ma_row, c):
    p, m = float(px_row.get(c, np.nan)), float(ma_row.get(c, np.nan))
    return bool(np.isfinite(p) and np.isfinite(m) and p > m)


# -----------------------------------------------------------------------------
# E5_1 / E5_2: 核心卫星 (50/50, 30/70)
# -----------------------------------------------------------------------------
def build_core_satellite(i, d, elig, sig, core_w, sat_w):
    elig_row = elig.loc[d]
    px_row, ma_row = sig["px"].loc[d], sig["ma120"].loc[d]
    vol_row, mom_row = sig["vol60"].loc[d], sig["comp"].loc[d]

    core = invvol_weight([c for c in CORE_CODES if bool(elig_row.get(c, False))], vol_row)

    cand = [c for c in EQUITY_CODES
            if bool(elig_row.get(c, False)) and np.isfinite(float(mom_row.get(c, np.nan)))]
    sat = {}
    if not cand:
        sat = {BOND_PRIMARY: 1.0}
    else:
        top = sorted(cand, key=lambda c: float(mom_row[c]), reverse=True)[:2]
        slot_w = 1.0 / len(top)
        for c in top:
            dest = c if trend_up(px_row, ma_row, c) else BOND_PRIMARY
            sat[dest] = sat.get(dest, 0.0) + slot_w

    w = {}
    for c, v in core.items():
        w[c] = w.get(c, 0.0) + core_w * v
    for c, v in sat.items():
        w[c] = w.get(c, 0.0) + sat_w * v
    return normalize_full(w)


# -----------------------------------------------------------------------------
# E5_3: 双动量 Top4 + 逆波动率 + 单券上限 0.35
# -----------------------------------------------------------------------------
def build_dualmom_top4(i, d, elig, sig):
    elig_row = elig.loc[d]
    vol_row, mom_row = sig["vol60"].loc[d], sig["comp"].loc[d]
    cand = [c for c in ALL_CODES
            if bool(elig_row.get(c, False)) and np.isfinite(float(mom_row.get(c, np.nan)))
            and float(mom_row[c]) > 0.0]
    if not cand:
        return {BOND_PRIMARY: 1.0}
    top = sorted(cand, key=lambda c: float(mom_row[c]), reverse=True)[:TOPK]
    inv = {}
    for c in top:
        v = float(vol_row.get(c, np.nan))
        inv[c] = 1.0 / v if np.isfinite(v) and v > 1e-6 else 0.0
    tot = sum(inv.values())
    w = {}
    if tot > 1e-12:
        for c in top:
            w[c] = min(inv[c] / tot, SINGLE_CAP)
    w[BOND_PRIMARY] = w.get(BOND_PRIMARY, 0.0) + max(0.0, 1.0 - sum(w.values()))
    return normalize_full(w)


# -----------------------------------------------------------------------------
# E5_4: 跨资产全球全天候 + 趋势上浮至 70%
# -----------------------------------------------------------------------------
def allweather_select_v5(i, d, elig, sig):
    """月末: 每大类选 60/120 复合动量最优的合格 ETF 1 只 + 其 60 日年化波动。"""
    elig_row = elig.loc[d]
    mom_row, vol_row = sig["comp"].loc[d], sig["vol60"].loc[d]
    sel = {}
    for grp, codes in ASSET_GROUPS.items():
        cand = [c for c in codes if bool(elig_row.get(c, False))
                and np.isfinite(float(mom_row.get(c, np.nan)))]
        if not cand:
            if grp == BOND_GROUP:
                sel[grp] = {"code": BOND_PRIMARY, "mom": 0.0, "vol": 0.01}
            continue
        best = max(cand, key=lambda c: float(mom_row[c]))
        v = float(vol_row.get(best, np.nan))
        vol = v if np.isfinite(v) and v > 1e-6 else 0.20
        sel[grp] = {"code": best, "mom": float(mom_row[best]), "vol": vol}
    return sel


def build_allweather_tilt(d, sel, sig, down_mult=DOWN_MULT, up_mult=UP_MULT,
                          risk_cap=RISK_CAP):
    if len(sel) < 2:
        return {BOND_PRIMARY: 1.0}
    px_row, ma_row = sig["px"].loc[d], sig["ma120"].loc[d]
    inv = {g: 1.0 / float(v["vol"]) for g, v in sel.items()}
    tot = sum(inv.values())
    base_w = {g: inv[g] / tot for g in sel}

    raw = {}
    for g, info in sel.items():
        if g == BOND_GROUP:
            continue
        c = info["code"]
        mult = up_mult if trend_up(px_row, ma_row, c) else down_mult
        raw[g] = base_w[g] * mult
    risk_sum = sum(raw.values())
    if risk_sum > risk_cap:
        scale = risk_cap / risk_sum
        raw = {g: v * scale for g, v in raw.items()}
        risk_sum = risk_cap

    w = {sel[g]["code"]: v for g, v in raw.items()}
    bond_code = sel.get(BOND_GROUP, {}).get("code", BOND_PRIMARY)
    w[bond_code] = w.get(bond_code, 0.0) + max(0.0, 1.0 - risk_sum)
    return normalize_full(w)


def build_all_targets(dates, close_all, elig, sig):
    """一次扫描生成 5 条策略的月末目标权重字典。"""
    me = v4.month_end_idx(dates)
    out = {nm: {d: None for d in dates} for nm in V5_STRATS}
    selections = {}
    for i in me:
        d = dates[i]
        selections[d] = allweather_select_v5(i, d, elig, sig)
        out["ETF_V5_CoreSatellite_50_50"][d] = build_core_satellite(i, d, elig, sig, CORE_W1, SAT_W1)
        out["ETF_V5_CoreSatellite_30_70"][d] = build_core_satellite(i, d, elig, sig, CORE_W2, SAT_W2)
        out["ETF_V5_DualMom_InvVol_Top4"][d] = build_dualmom_top4(i, d, elig, sig)
        out["ETF_V5_Global_AllWeather_Tilt"][d] = build_allweather_tilt(d, selections[d], sig)
    return out, selections


# -----------------------------------------------------------------------------
# main
# -----------------------------------------------------------------------------
def main():
    t0 = time.time()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    close_all, open_all = v4.load_all_etf_data()   # 只读本地 15 个 CSV, 不联网

    stock_df = pd.read_csv(base.STOCK_NAV_CSV, encoding="utf-8-sig",
                           parse_dates=["date"]).set_index("date").sort_index()
    dates = stock_df.loc[START:END].index
    dates = dates[dates <= pd.Timestamp(END)]
    elig, first_elig = v3.build_eligibility(close_all, dates)
    print(f"[cal] dates={len(dates)} {dates[0].date()}->{dates[-1].date()} pool={len(ALL_CODES)}")

    # ---- Baseline: V3 精确复现 (沿用 v4 的逐行复现器) -------------------------
    bl = v4.reproduce_v3_baseline(dates, close_all, open_all, elig)
    close_filled, open_filled = bl["close_filled"], bl["open_filled"]
    gamma, cap, vt = bl["gamma"], bl["cap"], bl["vol_target"]
    print(f"[baseline] gamma={gamma} cap={cap} vol_target={vt:.0%}")

    ref = json.load(open(V3_JSON, encoding="utf-8"))["metrics"]
    windows = {"FULL": (START, END), "IS": (START, IS_END), "OOS": (OOS_START, END)}
    diffs = {}
    for wname, (a, b) in windows.items():
        m = base.calc_metrics(bl["nav"], a, b)
        for k in ("cagr", "max_drawdown", "sharpe", "calmar"):
            x, y = ref[wname]["ETF_V3_CorrPen_VolTarget"][k], m[k]
            d = 0.0 if x == y else (float("inf") if x is None or y is None else abs(float(x) - float(y)))
            diffs[f"{wname}.{k}"] = round(d, 8)
    if max(diffs.values()) > 1e-6:
        raise ValueError(f"baseline mismatch vs etf_v3_results.json: {diffs}")
    print(f"[verify] baseline vs v3: MATCH (max_diff={max(diffs.values())})")

    # ---- V5 目标权重 ----------------------------------------------------------
    sig = signal_frames(close_all, dates)
    targets5, selections = build_all_targets(dates, close_all, elig, sig)

    # E5_4 的 trend-down 乘子仅用 IS(2019-2023) CAGR 网格选定, OOS 不参与
    down_grid, aw_by = [], {}
    for dn in DOWN_GRID:
        tg = {d: (build_allweather_tilt(d, selections[d], sig, down_mult=dn)
                  if d in selections else None) for d in dates}
        nv, _, _ = base.backtest(tg, close_filled, open_filled, dates)
        ism = base.calc_metrics(nv, START, IS_END)
        down_grid.append({"down_mult": dn, "IS_cagr": round(ism["cagr"], 4),
                          "IS_sharpe": round(ism["sharpe"], 4)})
        aw_by[dn] = tg
    down_mult = max(down_grid, key=lambda x: x["IS_cagr"])["down_mult"]
    targets5["ETF_V5_Global_AllWeather_Tilt"] = aw_by[down_mult]
    print(f"[grid] E5_4 down_mult={down_mult:.2f} selected by IS CAGR; "
          f"grid={down_grid}")

    targets = {"ETF_V3_CorrPen_VolTarget": bl["targets"]}
    targets.update(targets5)
    for nm in STRATS:
        v4.check_targets(nm, targets[nm], dates)   # >=0 且 sum<=1 (无杠杆)

    navs, ws, tos = {}, {}, {}
    for nm in STRATS:
        navs[nm], ws[nm], tos[nm] = base.backtest(
            targets[nm], close_filled, open_filled, dates)

    # ---- 零未来函数: 合格日前权重必须为 0 -------------------------------------
    violations = []
    for nm in STRATS:
        for c in ALL_CODES:
            mask = ~elig[c].values
            if mask.any() and float(np.max(np.abs(ws[nm][c].values[mask]))) > 1e-9:
                violations.append(f"{nm}:{c}")
    if violations:
        raise ValueError(f"look-ahead violations: {violations[:10]}")
    lookahead = {"checked": True, "violations": [], "min_valid_days": MIN_VALID_DAYS,
                 "execution": "T close signal -> T+1 open trade",
                 "first_eligible_day": first_elig}

    # ---- 指标 / 年度收益 / 换手 ------------------------------------------------
    metrics = {}
    for wname, (a, b) in windows.items():
        metrics[wname] = {}
        for nm in STRATS:
            m = dict(base.calc_metrics(navs[nm], a, b))
            m["ann_turnover"] = v4.ann_turnover(tos[nm], a, b)
            metrics[wname][nm] = m
    annuals = {nm: base.annual_returns(navs[nm]) for nm in STRATS}

    # ---- 最佳中高收益 ETF 策略: 约束 MaxDD > -10%, 取 OOS CAGR 最高 ----------
    def eligible_best(nm, period):
        m = metrics[period][nm]
        return m["max_drawdown"] > -0.10

    qualified = [nm for nm in V5_STRATS
                 if eligible_best(nm, "FULL") and eligible_best(nm, "OOS")]
    if qualified:
        winner = max(qualified, key=lambda n: metrics["OOS"][n]["cagr"])
        win_rule = "V5中 FULL与OOS MaxDD > -10% 者取 OOS CAGR 最高"
    else:
        winner = max(V5_STRATS, key=lambda n: (
            metrics["OOS"][n]["calmar"] is not None and metrics["OOS"][n]["calmar"] or -1e9))
        win_rule = "无满足 MaxDD 约束者, 取 OOS Calmar 最高"
    best_by = {
        "full_cagr": max(V5_STRATS, key=lambda n: metrics["FULL"][n]["cagr"]),
        "oos_cagr": max(V5_STRATS, key=lambda n: metrics["OOS"][n]["cagr"]),
        "full_calmar": max(V5_STRATS, key=lambda n: (
            metrics["FULL"][n]["calmar"] is not None and metrics["FULL"][n]["calmar"] or -1e9)),
        "oos_calmar": max(V5_STRATS, key=lambda n: (
            metrics["OOS"][n]["calmar"] is not None and metrics["OOS"][n]["calmar"] or -1e9)),
    }

    result = {
        "meta": {
            "plan": "V5 core-satellite / all-weather-tilt efficient frontier "
                    "(run_etf_rotation_v5_frontier.py)",
            "backtest_start": START, "backtest_end": END,
            "IS": f"{START}~{IS_END}", "OOS": f"{OOS_START}~{END}",
            "trading_days": int(len(dates)),
            "calendar_source": str(base.STOCK_NAV_CSV.relative_to(BASE)),
            "execution": "T close signal -> T+1 open trade; no lookahead (inherits base engine)",
            "cost": {"buy": base.COST_SIDE, "sell": base.COST_SIDE,
                     "round_trip": 2 * base.COST_SIDE, "note": "往返0.12%, 单边0.06%含滑点"},
            "rebalance": "month-end (~20 trading days) for all 5 strategies",
            "leverage": "none: V5 targets >=0 and sum=1.0; baseline sum<=1.0 (vol-target cash)",
            "ann_turnover_definition": "sum(abs(weight changes)) * 252 / n_days (one-way)",
            "data_source": "data/etf_daily/*.csv (read-only local cache, 15 ETFs, no network)",
            "params": {
                "gamma_selected_by_IS": gamma, "cap_selected_by_IS": cap,
                "v3_vol_target_selected_by_IS": vt,
                "composite_momentum": f"{MOM_W_S}*ret{MOM_S} + {MOM_W_L}*ret{MOM_L}",
                "trend_line": f"MA{MA_LONG}", "vol_window": VOL_WINDOW,
                "satellite_topk": 2, "dualmom_topk": TOPK, "single_cap": SINGLE_CAP,
                "core_satellite_weights": {"E5_1": [CORE_W1, SAT_W1], "E5_2": [CORE_W2, SAT_W2]},
                "allweather_tilt": {"up_mult": UP_MULT,
                                    "down_mult_selected_by_IS": down_mult,
                                    "down_mult_grid": down_grid,
                                    "risk_total_cap": RISK_CAP},
                "gamma_cap_grid_IS_sharpe": bl["grid"],
                "vol_target_grid_IS_sharpe": bl["vt_grid"],
                "selection_note": "V3 参数沿用其 IS(2019-2023) Sharpe 网格; E5_4 的 down_mult "
                                  "仅用 IS(2019-2023) CAGR 网格选定; 其余 V5 参数为固定设计常量, "
                                  "OOS 不参与任何选择/调参",
            },
            "asset_groups": ASSET_GROUPS,
            "overseas_note": "池中无日本 ETF, 海外美日类以美股(513100/513500)+中概互联(513050)代理",
            "strategies": {
                "ETF_V3_CorrPen_VolTarget": "Baseline: V3 相关惩罚RP+趋势+单券上限+6%波动目标 (精确复现)",
                "ETF_V5_CoreSatellite_50_50": "E5_1: 50% 国债+黄金逆波动率压舱石 + 50% 权益60/120复合动量Top2等权(破MA120切国债)",
                "ETF_V5_CoreSatellite_30_70": "E5_2: 进取版 30/70, 同 E5_1 结构, 目标 CAGR 10%+ 且 MaxDD > -10%",
                "ETF_V5_DualMom_InvVol_Top4": "E5_3: 剔除复合动量<=0后Top4按60日逆波动率配权, 单券上限0.35, 余仓配国债",
                "ETF_V5_Global_AllWeather_Tilt": "E5_4: 四大类各选复合动量最优1只, 类间逆波动率配权, 权益+黄金按close>MA120上浮至最高70%",
            },
        },
        "baseline_verification": {"checked": True, "match": True,
                                  "max_abs_diff": max(diffs.values()), "details": diffs,
                                  "reference": str(V3_JSON.relative_to(BASE))},
        "lookahead_check": lookahead,
        "best_by": best_by,
        "winner": {"strategy": winner, "rule": win_rule,
                   "full": metrics["FULL"][winner], "oos": metrics["OOS"][winner]},
        "metrics": metrics,
        "annual_returns": annuals,
    }
    bad = base.finite_check(result)
    if bad:
        raise ValueError(f"NaN/Inf in results: {bad[:10]}")
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    out = pd.DataFrame({nm: navs[nm] for nm in STRATS})
    out.index.name = "date"
    out.to_csv(OUT_NAV, encoding="utf-8-sig")
    if out.isna().any().any() or not np.isfinite(out.values).all():
        raise ValueError("NaN/Inf in NAV output")

    hdr = f"{'strategy':<32}{'period':<6}{'CAGR':>9}{'MaxDD':>10}{'Sharpe':>9}{'Calmar':>9}{'Turn':>8}"
    print("\n" + hdr + "\n" + "-" * len(hdr))
    for wname in ("FULL", "IS", "OOS"):
        for nm in STRATS:
            m = metrics[wname][nm]
            cm = "-" if m["calmar"] is None else f"{m['calmar']:.3f}"
            print(f"{nm:<32}{wname:<6}{m['cagr']*100:>8.2f}%{m['max_drawdown']*100:>9.2f}%"
                  f"{m['sharpe']:>9.3f}{cm:>9}{m['ann_turnover']:>8.2f}")
        print("-" * len(hdr))
    print(f"[winner] {winner} ({win_rule})")
    print(f"[done] {OUT_JSON.relative_to(BASE)} / {OUT_NAV.relative_to(BASE)} "
          f"elapsed={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

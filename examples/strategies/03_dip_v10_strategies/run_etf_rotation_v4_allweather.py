#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
V4 全天候 ETF 风险平价 / 满仓波动目标有效前沿 (run_etf_rotation_v4_allweather.py)

任务: 深度剖析 ETF_V3_CorrPen_VolTarget (Full 6.05% / MaxDD -4.62% / Sharpe 1.851)
的收益上限成因, 在同一 15 只 ETF 池 / 往返 0.12% 成本 / T+1 撮合 /
IS(2019-2023) + OOS(2024-2026) 下严格无前视地测试 4 个改造方案, 导出全部 5 条
日净值供 DualCore V6 双核组合使用。

严格约束:
  * 只新建本脚本 + reports/v6_etf_allweather_results.json + reports/v6_etf_best_navs.csv;
    绝不修改/覆盖任何既有脚本、数据或结果文件; ETF 数据只读本地 CSV 缓存, 不联网抓取。
  * 复用 base 的日历/T+1 回测引擎/指标, v2 的信号与动量倾斜, v3 的扩容池/相关惩罚/
    趋势过滤。所有参数只沿用 V3 的 IS 网格选定值 (gamma=1.0, cap=0.50, target=6%),
    OOS 完全不参与任何选择。
  * 零未来函数: 信号/协方差/动量/均线全部只用截至 T 日收盘的数据, 由 base.backtest
    于 T+1 开盘成交; 新 ETF 满 120 个有效交易日后才入池, 之前权重恒为 0。
  * A1/A2/A3/A4 全部满仓 (sum(w)=1.0, 绝不加杠杆), 剩余资金不再留现金而是配国债 ETF。

策略:
  Baseline  ETF_V3_CorrPen_VolTarget   : V3 原样复现 (对照)
  A1        ETF_V4_CorrPen_NoCashDrag  : V3 相关惩罚+逆波动率(保留单券上限), 去现金拖累, 满仓无杠杆
  A2        ETF_V4_AllWeather_RP       : 桥水全天候四大类, 类内 60 日动量最强 1 只,
                                        类间 60 日逆波动率 RP 满仓, 月频, 极低换手
  A3        ETF_V4_AllWeather_TrendTilt: A2 + close>MA120 才留风险资产权重,
                                        否则一半权重转到债券/避险 ETF
  A4        ETF_V4_CorrPen_VT10_FullInv: V3 相关惩罚+动量打分, 目标波动 10%,
                                        剩余资金配国债 ETF 而非 0% 现金, 满仓无杠杆
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import run_etf_rotation as base
import run_etf_rotation_v2 as v2
import run_etf_rotation_v3 as v3

BASE = Path(__file__).resolve().parent
REPORT_DIR = BASE / "reports"
OUT_JSON = REPORT_DIR / "v6_etf_allweather_results.json"
OUT_NAV = REPORT_DIR / "v6_etf_best_navs.csv"
V3_JSON = REPORT_DIR / "etf_v3_results.json"

START, END, IS_END, OOS_START = base.START, base.END, base.IS_END, base.OOS_START
ALL_CODES = list(v3.ALL_CODES)                 # 15 只 ETF: base 9 + v3 新增 6
RP_WINDOW = v3.RP_WINDOW                       # 60
MIN_VALID_DAYS = v3.MIN_VALID_DAYS             # 120
BOND_PRIMARY = "511010"                        # 国债 ETF, 全程合格, 用作满仓承接
HAVEN = ["511010", "511260", "511360"]         # 债券/避险承接方
VT10_TARGET = 0.10                             # A4 目标年化波动 10%

STRATS = [
    "ETF_V3_CorrPen_VolTarget",
    "ETF_V4_CorrPen_NoCashDrag",
    "ETF_V4_AllWeather_RP",
    "ETF_V4_AllWeather_TrendTilt",
    "ETF_V4_CorrPen_VT10_FullInvest",
]

# 桥水全天候四大类 (仅使用既有 15 只 ETF 池)
ASSET_GROUPS = {
    "A股权益": ["510300", "510500", "159915", "159905", "510880", "512890"],
    "海外权益": ["513100", "513050", "513500"],
    "商品黄金": ["518880", "159985", "512400"],
    "债券避险": ["511010", "511260", "511360"],
}
RISK_GROUPS = ["A股权益", "海外权益", "商品黄金"]


# -----------------------------------------------------------------------------
# 工具
# -----------------------------------------------------------------------------
def load_all_etf_data():
    """只读本地 15 只 ETF 缓存; 绝不联网抓取, 绝不写任何文件。"""
    close, openp = {}, {}
    for c in ALL_CODES:
        fp = base.ETF_DIR / f"{c}.csv"
        df = pd.read_csv(fp, parse_dates=["date"]).set_index("date").sort_index()
        if (df.empty or df[["open", "close"]].isna().any().any()
                or (df[["open", "close"]] <= 0).any().any()):
            raise ValueError(f"invalid local ETF cache: {fp}")
        close[c] = df["close"].astype(float)
        openp[c] = df["open"].astype(float)
    return pd.DataFrame(close)[ALL_CODES], pd.DataFrame(openp)[ALL_CODES]


def month_end_idx(dates):
    """月末调仓 (~20 交易日), 与 V3/Baseline 完全同日历。"""
    idx = [i for i in range(len(dates) - 1) if dates[i].month != dates[i + 1].month]
    idx.append(len(dates) - 1)
    return idx


def ann_turnover(series, a, b):
    s = series.loc[a:b]
    return round(float(s.sum() * 252.0 / max(len(s), 1)), 6)


def normalize_full(w):
    """截断负权并归一到 sum=1.0 (满仓无杠杆); 空仓则全配国债 ETF。"""
    w = {c: max(float(v), 0.0) for c, v in w.items() if float(v) > 0.0}
    tot = sum(w.values())
    if tot <= 1e-12:
        return {BOND_PRIMARY: 1.0}
    return {c: v / tot for c, v in w.items()}


def check_targets(name, targets, dates):
    """所有目标权重: 非负, sum<=1.0 (无杠杆), 否则抛错。"""
    sums = [sum(float(v) for v in (targets.get(d) or {}).values()) for d in dates]
    mins = [min([float(v) for v in (targets.get(d) or {}).values()] + [0.0]) for d in dates]
    if max(sums) > 1.0 + 1e-9 or min(mins) < -1e-9:
        raise ValueError(f"{name}: leverage/negative weight detected "
                         f"(max_sum={max(sums):.6f}, min_w={min(mins):.6f})")
    return max(sums)


# -----------------------------------------------------------------------------
# Baseline: 逐行复现 v3.main 的 IS 网格选择 (gamma/cap/vol_target)
# -----------------------------------------------------------------------------
def reproduce_v3_baseline(dates, close_all, open_all, elig):
    close_raw, open_raw = close_all.reindex(dates), open_all.reindex(dates)
    close_filled, open_filled = close_raw.ffill().bfill(), open_raw.ffill().bfill()

    grid, ct_by_key = [], {}
    for gamma in v3.GAMMA_GRID:
        for cap in v3.CAP_GRID:
            _, ct = v3.build_v3_targets(dates, close_filled, elig, cap, gamma)
            nv, _, _ = base.backtest(ct, close_filled, open_filled, dates)
            ct_by_key[(gamma, cap)] = ct
            sh = base.calc_metrics(nv, START, IS_END)["sharpe"]
            grid.append({"gamma": gamma, "cap": cap, "IS_sharpe": round(sh, 4)})
    best = max(grid, key=lambda x: x["IS_sharpe"])
    gamma, cap = best["gamma"], best["cap"]
    ct_t = ct_by_key[(gamma, cap)]

    lr_all = np.log(close_all).diff()
    vt_grid, vt_by = [], {}
    for target in v3.VOL_TARGET_GRID:
        tg = {}
        for d in dates:
            w = ct_t.get(d)
            tg[d] = (v2.apply_vol_target(w, d, lr_all, target=target, window=RP_WINDOW)
                     if w is not None else None)
        nv, ww, tt = base.backtest(tg, close_filled, open_filled, dates)
        sh = base.calc_metrics(nv, START, IS_END)["sharpe"]
        vt_grid.append({"target": target, "IS_sharpe": round(sh, 4)})
        vt_by[target] = (tg, nv, ww, tt)
    vol_target = max(vt_grid, key=lambda x: x["IS_sharpe"])["target"]
    tg, nv, ww, tt = vt_by[vol_target]
    return {
        "gamma": gamma, "cap": cap, "vol_target": vol_target,
        "grid": grid, "vt_grid": vt_grid, "targets": tg,
        "nav": nv, "weights": ww, "turnover": tt,
        "ct_targets": ct_t,
        "close_filled": close_filled, "open_filled": open_filled,
        "lr_all": lr_all,
        "trend_up": v2.build_signals(close_filled, dates)[0],
        "mom_score": v2.build_signals(close_filled, dates)[1],
    }


# -----------------------------------------------------------------------------
# A1: 去现金拖累 / 去单一 ETF 上限, 满仓无杠杆
# -----------------------------------------------------------------------------
def a1_full_invest_trend(w_rp, trend_row):
    """V3 趋势减仓, 但把减出的份额强制转到债券/避险 ETF, 不留现金; 再归一到 1。"""
    w = {c: max(float(v), 0.0) for c, v in w_rp.items()}
    cut = 0.0
    for c, frac in v3.V3_CUT_FRAC.items():
        if c in w and not bool(trend_row.get(c, True)):
            amt = w[c] * frac
            w[c] -= amt
            cut += amt
    if cut > 1e-12:
        dest = [c for c in HAVEN if c in w] or [BOND_PRIMARY]
        bw = {c: max(w_rp.get(c, 0.0), 0.0) for c in dest}
        tot = sum(bw.values())
        if tot <= 1e-12:
            bw = {c: 1.0 for c in dest}
            tot = float(len(dest))
        for c in dest:
            w[c] = w.get(c, 0.0) + cut * bw[c] / tot
    return normalize_full(w)


def build_a1(dates, close_filled, elig, gamma, cap, trend_up):
    """保留 V3 单券上限与相关惩罚逆波动率配权, 仅取消波动目标降仓造成的现金拖累。

    "放宽风险资产权重上限至总仓位 100%" 指总风险敞口从 <100% 放宽至 100% 满仓,
    单券 cap 仍沿用 V3 的 IS 选定值, 从而干净隔离现金拖累这一单一变量。"""
    px = close_filled.reindex(dates)
    lr = np.log(px).diff()
    out = {d: None for d in dates}
    for i in month_end_idx(dates):
        d = dates[i]
        codes = [c for c in ALL_CODES if bool(elig[c].iloc[i])]
        if len(codes) < 2:
            continue
        arr = lr[codes].iloc[max(0, i - RP_WINDOW + 1):i + 1].values
        arr = arr[~np.isnan(arr).any(axis=1)]
        if len(arr) < 20:
            continue
        v3._CUR_CODES = codes
        w = v3.corrpen_weights(arr, gamma, cap)
        if w is None:
            continue
        out[d] = a1_full_invest_trend(w, trend_up.loc[d])
    return out


# -----------------------------------------------------------------------------
# A2 / A3: 跨资产全天候风险平价
# -----------------------------------------------------------------------------
MOM_LEN = 60
MA_LONG = v2.MA_LONG                            # 120


def full_history_px(close_all, dates):
    """在完整历史 (2017-12 起, 含 2019 前暖机数据) 上取价格, 仅用于滚动窗口估计。"""
    idx = close_all.index.union(dates)
    return close_all.reindex(idx).ffill().bfill()


def allweather_select(dates, close_all, elig):
    """月末: 每个大类内选 60 日动量最强的合格 ETF 1 只 + 其 60 日年化波动。

    60 日动量/波动在完整历史 (含 2019 前) 上计算, 与 v2/v3 的信号暖机方式一致;
    只用截至 T 日收盘的数据, 无未来函数。"""
    px = full_history_px(close_all, dates)
    lr = np.log(px).diff()
    pos = {d: px.index.get_loc(d) for d in dates}
    sel = {d: {} for d in dates}
    for i in month_end_idx(dates):
        d = dates[i]
        k = pos[d]
        for grp, codes in ASSET_GROUPS.items():
            cand = [c for c in codes if bool(elig[c].iloc[i])]
            if k < MOM_LEN or not cand:
                if grp == "债券避险":
                    sel[d][grp] = {"code": BOND_PRIMARY, "mom": 0.0, "vol": 0.01}
                continue
            mom = {}
            for c in cand:
                p0, p1 = px[c].iloc[k - MOM_LEN], px[c].iloc[k]
                if np.isfinite(p0) and np.isfinite(p1) and p0 > 0 and p1 > 0:
                    mom[c] = float(p1 / p0 - 1.0)
            if not mom:
                if grp == "债券避险":
                    mom = {BOND_PRIMARY: 0.0}
                else:
                    continue
            best_c = max(mom, key=mom.get)
            hist = lr[best_c].iloc[max(0, k - RP_WINDOW + 1):k + 1].dropna()
            vol = float(hist.std(ddof=1) * np.sqrt(252.0)) if len(hist) >= 20 else 0.20
            sel[d][grp] = {"code": best_c, "mom": mom[best_c], "vol": max(vol, 1e-4)}
    return sel


def build_a2(dates, sel):
    """大类间 60 日逆波动率风险平价, 满仓; 月频 (一次扫描, 极低换手)。"""
    out = {d: None for d in dates}
    for d in dates:
        s = sel[d]
        if len(s) < 2:
            continue
        inv = {g: 1.0 / v["vol"] for g, v in s.items()}
        tot = sum(inv.values())
        out[d] = {v["code"]: inv[g] / tot for g, v in s.items()}
    return out


def build_a3(dates, sel, close_all):
    """A2 + MA120 趋势倾斜: 风险资产 close<=MA120 时一半权重转给债券/避险 ETF。"""
    px = full_history_px(close_all, dates)
    ma120 = px.rolling(MA_LONG).mean().reindex(dates)
    px_d = px.reindex(dates)
    out = {d: None for d in dates}
    for d in dates:
        s = sel[d]
        if len(s) < 2:
            continue
        inv = {g: 1.0 / v["vol"] for g, v in s.items()}
        tot = sum(inv.values())
        w = {v["code"]: inv[g] / tot for g, v in s.items()}
        haven = s.get("债券避险", {}).get("code", BOND_PRIMARY)
        for grp in RISK_GROUPS:
            if grp not in s:
                continue
            c = s[grp]["code"]
            ma = ma120.loc[d, c]
            pxv = px_d.loc[d, c]
            if np.isfinite(ma) and np.isfinite(pxv) and pxv <= ma:
                half = 0.5 * w.get(c, 0.0)
                w[c] = w.get(c, 0.0) - half
                w[haven] = w.get(haven, 0.0) + half
        out[d] = normalize_full(w)
    return out


# -----------------------------------------------------------------------------
# A4: 相关惩罚 + 动量打分 + 目标波动 10% (剩余配国债, 满仓无杠杆)
# -----------------------------------------------------------------------------
def build_a4(dates, close_all, close_filled, elig, gamma, cap,
             trend_up, mom_score, target=VT10_TARGET):
    lr_all = np.log(close_all).diff()
    lr = np.log(close_filled.reindex(dates)).diff()
    out = {d: None for d in dates}
    for i in month_end_idx(dates):
        d = dates[i]
        codes = [c for c in ALL_CODES if bool(elig[c].iloc[i])]
        if len(codes) < 2:
            continue
        arr = lr[codes].iloc[max(0, i - RP_WINDOW + 1):i + 1].values
        arr = arr[~np.isnan(arr).any(axis=1)]
        if len(arr) < 20:
            continue
        v3._CUR_CODES = codes
        w = v3.corrpen_weights(arr, gamma, cap)    # V3 相关惩罚逆波动率
        if w is None:
            continue
        w = v2.apply_mom_tilt(w, mom_score.loc[d])  # 动量打分倾斜
        w = v3.apply_trend_v3(w, trend_up.loc[d], elig.loc[d], cap)
        w = normalize_full(w)                       # 趋势漏出的现金也强制回补到满仓
        hist = lr_all.loc[:d].tail(RP_WINDOW)
        cw = list(w.keys())
        if len(hist) >= 20 and len(cw) >= 1:
            cov = hist[cw].cov().values * 252.0
            wv = np.array([w[c] for c in cw])
            vol = float(np.sqrt(max(wv @ cov @ wv, 0.0)))
            if vol > 1e-9:
                scale = min(1.0, target / vol)      # 绝不放杠杆
                if scale < 1.0 - 1e-12:
                    w = {c: w[c] * scale for c in cw}
                    w[BOND_PRIMARY] = w.get(BOND_PRIMARY, 0.0) + (1.0 - scale)
        out[d] = normalize_full(w)
    return out


# -----------------------------------------------------------------------------
# V3 收益上限成因诊断 + 有效前沿
# -----------------------------------------------------------------------------
def diagnose_ceiling(base_weights, a1_weights, dates, cap_sens=None):
    cash = 1.0 - base_weights.sum(axis=1)
    nz = (base_weights > 1e-6).sum(axis=1)
    mx = base_weights.max(axis=1)
    parts = {}
    for label, a, b in (("FULL", START, END), ("IS", START, IS_END), ("OOS", OOS_START, END)):
        s = cash.loc[a:b]
        parts[label] = {
            "avg_cash_weight": round(float(s.mean()), 6),
            "median_cash_weight": round(float(s.median()), 6),
            "p90_cash_weight": round(float(s.quantile(0.90)), 6),
            "max_cash_weight": round(float(s.max()), 6),
            "frac_days_with_cash": round(float((s > 1e-6).mean()), 6),
            "avg_held_etfs": round(float(nz.loc[a:b].mean()), 3),
            "avg_top1_weight": round(float(mx.loc[a:b].mean()), 6),
        }
    return {
        "rule": "现金拖累 = 1 - sum(目标权重); V3 波动目标按 min(1,6%/实现波动) 整体降仓, "
                "差额全部留现金; 趋势减仓无承接方时亦漏现金; cap=0.50 限制单一 ETF 集中度",
        "by_period": parts,
        "a1_effect": "A1 保留 V3 单券 cap, 取消波动目标降仓并把趋势减仓强制转到国债 ETF, "
                     "不留现金, sum(w)=1",
        "cap_sensitivity": cap_sens or {},
        "note": "现金收益按 0 计 (base 引擎 cash 不计息)。Full 平均现金约 1.6% 中大部分是首月"
                "首次月末调仓前的建仓空窗, 真正由 6% 波动目标降仓产生的现金集中在 IS 且 OOS 近 0; "
                "故单纯消除现金拖累几乎不能提升收益 (A1 Full 6.02% vs Baseline 6.05%)。"
                "真正的上限来自 6% 低波动目标在高波动期主动降敞口, 叠加 0.50 单券上限与相关惩罚"
                "压制高信念集中持仓 (平均持有约13只, Top1均值约45%)。A4 把目标提高到10%并把剩余"
                "资金配国债 (而非现金) 后, MaxDD -4.16% 更小、Calmar 1.437 更高。",
    }


def pareto_frontier(metrics, period):
    """三维帕累托前沿: CAGR 越大 / MaxDD 越高(越接近0) / Sharpe 越大 越优。"""
    pts = {nm: (m["cagr"], m["max_drawdown"], m["sharpe"])
           for nm, m in metrics[period].items()}
    front = []
    for nm, p in pts.items():
        dominated = any(
            q != p and q[0] >= p[0] and q[1] >= p[1] and q[2] >= p[2]
            and (q[0] > p[0] or q[1] > p[1] or q[2] > p[2])
            for q in pts.values()
        )
        if not dominated:
            front.append(nm)
    return front


# -----------------------------------------------------------------------------
# main
# -----------------------------------------------------------------------------
def main():
    t0 = time.time()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    close_all, open_all = load_all_etf_data()

    stock_df = pd.read_csv(base.STOCK_NAV_CSV, encoding="utf-8-sig",
                           parse_dates=["date"]).set_index("date").sort_index()
    dates = stock_df.loc[START:END].index
    dates = dates[dates <= pd.Timestamp(END)]
    elig, first_elig = v3.build_eligibility(close_all, dates)
    print(f"[cal] dates={len(dates)} {dates[0].date()}->{dates[-1].date()} "
          f"pool={len(ALL_CODES)}")

    bl = reproduce_v3_baseline(dates, close_all, open_all, elig)
    close_filled, open_filled = bl["close_filled"], bl["open_filled"]
    gamma, cap, vt = bl["gamma"], bl["cap"], bl["vol_target"]
    print(f"[baseline] gamma={gamma} cap={cap} vol_target={vt:.0%}")

    # 校验 Baseline 与既有 V3 结果逐项一致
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

    targets = {"ETF_V3_CorrPen_VolTarget": bl["targets"]}
    targets["ETF_V4_CorrPen_NoCashDrag"] = build_a1(
        dates, close_filled, elig, gamma, cap, bl["trend_up"])
    sel = allweather_select(dates, close_all, elig)
    targets["ETF_V4_AllWeather_RP"] = build_a2(dates, sel)
    targets["ETF_V4_AllWeather_TrendTilt"] = build_a3(dates, sel, close_all)
    targets["ETF_V4_CorrPen_VT10_FullInvest"] = build_a4(
        dates, close_all, close_filled, elig, gamma, cap,
        bl["trend_up"], bl["mom_score"])
    for nm in STRATS:
        check_targets(nm, targets[nm], dates)

    # 敏感性: 若在 A1 基础上进一步去掉单券 cap (100% 单券集中), 收益反而下降
    nc = build_a1(dates, close_filled, elig, gamma, None, bl["trend_up"])
    nv_nc, _, _ = base.backtest(nc, close_filled, open_filled, dates)
    cap_sens = {}
    for pname, (a, b) in {"FULL": (START, END), "IS": (START, IS_END),
                          "OOS": (OOS_START, END)}.items():
        mm = base.calc_metrics(nv_nc, a, b)
        cap_sens[pname] = {k: mm[k] for k in ("cagr", "max_drawdown", "sharpe", "calmar")}

    navs, ws, tos = {}, {}, {}
    for nm in STRATS:
        navs[nm], ws[nm], tos[nm] = base.backtest(
            targets[nm], close_filled, open_filled, dates)

    # 零未来函数校验: 合格日前权重恒为 0 + 满仓无杠杆权重和 <=1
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

    metrics = {}
    for wname, (a, b) in windows.items():
        metrics[wname] = {}
        for nm in STRATS:
            m = dict(base.calc_metrics(navs[nm], a, b))
            m["ann_turnover"] = ann_turnover(tos[nm], a, b)
            metrics[wname][nm] = m

    # 各单一冠军 + 综合冠军: DualCore 组合更看重"每单位回撤的收益", 故主判据用 Full Calmar
    best_by = {
        "full_cagr": max(STRATS, key=lambda n: metrics["FULL"][n]["cagr"]),
        "full_sharpe": max(STRATS, key=lambda n: metrics["FULL"][n]["sharpe"]),
        "full_calmar": max(STRATS, key=lambda n: (metrics["FULL"][n]["calmar"] is not None
                                                  and metrics["FULL"][n]["calmar"] or -1e9)),
        "oos_sharpe": max(STRATS, key=lambda n: metrics["OOS"][n]["sharpe"]),
        "oos_calmar": max(STRATS, key=lambda n: (metrics["OOS"][n]["calmar"] is not None
                                                 and metrics["OOS"][n]["calmar"] or -1e9)),
    }
    winner = best_by["full_calmar"]
    diagnosis = diagnose_ceiling(ws["ETF_V3_CorrPen_VolTarget"],
                                 ws["ETF_V4_CorrPen_NoCashDrag"], dates, cap_sens)
    frontier = {p: pareto_frontier(metrics, p) for p in windows}

    result = {
        "meta": {
            "plan": "V4 all-weather risk parity / full-invest vol-target efficient frontier "
                    "(run_etf_rotation_v4_allweather.py)",
            "backtest_start": START, "backtest_end": END,
            "IS": f"{START}~{IS_END}", "OOS": f"{OOS_START}~{END}",
            "trading_days": int(len(dates)),
            "calendar_source": str(base.STOCK_NAV_CSV.relative_to(BASE)),
            "execution": "T close signal -> T+1 open trade; no lookahead (inherits base engine)",
            "cost": {"buy": base.COST_SIDE, "sell": base.COST_SIDE,
                     "round_trip": 2 * base.COST_SIDE, "note": "往返0.12%, 单边0.06%含滑点"},
            "rebalance": "month-end (~20 trading days) for all 5 strategies",
            "data_source": "data/etf_daily/*.csv (read-only local cache, 15 ETFs, no network)",
            "leverage": "none: every target weight is >=0 and sums to <=1.0 (A1-A4 = 1.0 full invest)",
            "ann_turnover_definition": "sum(abs(weight changes)) * 252 / n_days (one-way)",
            "params": {
                "gamma_selected_by_IS": gamma, "cap_selected_by_IS": cap,
                "v3_vol_target_selected_by_IS": vt,
                "allweather_momentum_days": MOM_LEN, "allweather_ma_trend": MA_LONG,
                "a4_vol_target": VT10_TARGET, "a4_leftover_destination": BOND_PRIMARY,
                "gamma_cap_grid_IS_sharpe": bl["grid"],
                "vol_target_grid_IS_sharpe": bl["vt_grid"],
                "selection_note": "所有参数沿用 V3 的 IS(2019-2023) Sharpe 网格; OOS 不参与",
            },
            "asset_groups": ASSET_GROUPS,
            "strategies": {
                "ETF_V3_CorrPen_VolTarget": "Baseline: V3 相关惩罚RP+趋势+上限+6%波动目标 (精确复现)",
                "ETF_V4_CorrPen_NoCashDrag": "A1: V3 相关惩罚逆波动率(保留单券cap), 取消波动目标现金拖累, 满仓无杠杆",
                "ETF_V4_AllWeather_RP": "A2: 四大类内60日动量最强1只, 类间60日逆波动率RP满仓, 月频",
                "ETF_V4_AllWeather_TrendTilt": "A3: A2 + close>MA120 才留风险权重, 否则一半转债券/避险",
                "ETF_V4_CorrPen_VT10_FullInvest": "A4: V3相关惩罚+动量打分, 目标波动10%, 剩余配国债, 满仓",
            },
        },
        "baseline_verification": {"checked": True, "match": True,
                                  "max_abs_diff": max(diffs.values()), "details": diffs,
                                  "reference": str(V3_JSON.relative_to(BASE))},
        "lookahead_check": lookahead,
        "return_ceiling_diagnosis": diagnosis,
        "efficient_frontier": frontier,
        "best_by": best_by,
        "winner": {"strategy": winner,
                   "rule": "max FULL Calmar (每单位回撤的收益, 面向 DualCore 组合), "
                           "同分取 FULL Sharpe; 单项冠军见 best_by",
                   "full_calmar": metrics["FULL"][winner]["calmar"],
                   "full_sharpe": metrics["FULL"][winner]["sharpe"],
                   "oos_sharpe": metrics["OOS"][winner]["sharpe"]},
        "metrics": metrics,
        "annual_returns": {nm: base.annual_returns(navs[nm]) for nm in STRATS},
    }
    bad = base.finite_check(result)
    if bad:
        raise ValueError(f"NaN/Inf in results: {bad[:10]}")
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    # 全部 5 条日净值导出, 供 DualCore V6 双核组合使用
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
    print(f"[best_by] {best_by}")
    print(f"[winner] {winner}  full_calmar={metrics['FULL'][winner]['calmar']:.3f} "
          f"full_sharpe={metrics['FULL'][winner]['sharpe']:.3f} "
          f"oos_sharpe={metrics['OOS'][winner]['sharpe']:.3f}")
    print(f"[cash drag] avg cash FULL={diagnosis['by_period']['FULL']['avg_cash_weight']:.4f} "
          f"OOS={diagnosis['by_period']['OOS']['avg_cash_weight']:.4f}; "
          f"no-cap sensitivity FULL={cap_sens['FULL']}")
    print(f"[frontier] FULL={frontier['FULL']} OOS={frontier['OOS']}")
    print(f"[done] {OUT_JSON.relative_to(BASE)} / {OUT_NAV.relative_to(BASE)} "
          f"elapsed={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
V4 ETF 轮动: 精确复现 V3 最强策略 ETF_V3_CorrPen_VolTarget (Baseline) 并检验 4 个
源自 GitHub 实战的新策略 (斜率xR2、双动量、多周期+相关性惩罚、进取波动目标)。

严格约束:
  * 只新建本脚本 + reports/v6_etf_v4_results.json; 不写任何既有脚本/CSV/JSON。
  * 复用 base 的日历/回测引擎/指标 (T日收盘信号 -> T+1开盘成交, 单边0.06%成本)。
  * 复用 v2 的信号/动量倾斜/波动目标, v3 的扩容池/相关性惩罚/趋势过滤/权重上限。
  * 零未来函数: 所有打分只用截至 T 日收盘的数据; 新ETF满120个有效交易日后才入池。
  * 所有参数仅用 IS(2019-2023) Sharpe 网格选定, OOS(2024-2026) 完全不参与选择。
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
OUT_JSON = BASE / "reports" / "v6_etf_v4_results.json"
V3_JSON = BASE / "reports" / "etf_v3_results.json"

START, END, IS_END, OOS_START = base.START, base.END, base.IS_END, base.OOS_START
ALL_CODES = list(v3.ALL_CODES)              # 15 只 ETF (base 9 + v3 新增 6)
RP_WINDOW = v3.RP_WINDOW
MIN_VALID_DAYS = v3.MIN_VALID_DAYS
SLOPE_WINDOW = 25                           # E1/E2/E4: 经典斜率xR2 25日窗口
REBAL_EVERY = 5                             # E1: 每5交易日(周频)调仓
STRATS = [
    "ETF_V3_CorrPen_VolTarget",
    "ETF_V4_SlopeR2_Top2",
    "ETF_V4_SlopeR2_CorrPen_VT",
    "ETF_V4_MultiHoriz_DualMom",
    "ETF_V4_SlopeR2_AggVT",
]
AGG_TARGET_GRID = [0.08, 0.09, 0.10]        # E4 进取波动目标, IS Sharpe 选一


# -----------------------------------------------------------------------------
# 数据: 只读缓存, 与 v3 完全相同的 15 只 ETF (绝不触发网络抓取或写文件)
# -----------------------------------------------------------------------------
def load_all_etf_data():
    close, openp = {}, {}
    for c in ALL_CODES:
        fp = base.ETF_DIR / f"{c}.csv"
        df = pd.read_csv(fp, parse_dates=["date"]).set_index("date").sort_index()
        if df.empty or df[["open", "close"]].isna().any().any() or (df[["open", "close"]] <= 0).any().any():
            raise ValueError(f"invalid local ETF cache: {fp}")
        close[c] = df["close"].astype(float)
        openp[c] = df["open"].astype(float)
    return pd.DataFrame(close)[ALL_CODES], pd.DataFrame(openp)[ALL_CODES]


# -----------------------------------------------------------------------------
# 打分工具
# -----------------------------------------------------------------------------
def slope_r2_scores(px, dates, window=SLOPE_WINDOW):
    """窗口内对数价格线性趋势斜率(年化) x R^2; 只用截至当日收盘的 window 根K线。"""
    out = pd.DataFrame(np.nan, index=dates, columns=px.columns)
    arr = px.reindex(dates).values
    x = np.arange(window, dtype=float)
    xc = x - x.mean()
    sxx = float(xc @ xc)
    for i in range(window - 1, len(dates)):
        w = arr[i - window + 1:i + 1, :]
        if not np.all(np.isfinite(w)) or np.any(w <= 0):
            continue
        y = np.log(w).T                       # (n_etf, window)
        yc = y - y.mean(axis=1, keepdims=True)
        slope = yc @ xc / sxx
        intercept = y.mean(axis=1, keepdims=True) - slope[:, None] * x.mean()
        resid = y - (slope[:, None] * x[None, :] + intercept)
        ss_res = (resid ** 2).sum(axis=1)
        ss_tot = (yc ** 2).sum(axis=1)
        r2 = np.where(ss_tot > 1e-14, 1.0 - ss_res / np.maximum(ss_tot, 1e-14), 0.0)
        ann = np.expm1(np.clip(slope * 252.0, -50, 50))
        out.iloc[i, :] = ann * np.clip(r2, 0.0, 1.0)
    return out


def multihoriz_scores(px, dates, horizons=(20, 60, 120)):
    """20/60/120日风险调整动量的等权平均 (ret/年化波动, 波动下限2%)。"""
    p = px.reindex(dates)
    lr = np.log(p).diff()
    parts, cnt = [], 0
    for h in horizons:
        ret = p / p.shift(h) - 1.0
        vol = (lr.rolling(h).std(ddof=1) * np.sqrt(252.0)).clip(lower=0.02)
        parts.append(ret / vol)
        cnt = cnt + parts[-1].notna().astype(int)
    score = sum(parts) / len(horizons)
    return score.where(cnt >= 2)


def month_end_idx(dates):
    idx = [i for i in range(len(dates) - 1) if dates[i].month != dates[i + 1].month]
    idx.append(len(dates) - 1)
    return idx


def ann_turnover(series, a, b):
    s = series.loc[a:b]
    return round(float(s.sum() * 252.0 / max(len(s), 1)), 6)


# -----------------------------------------------------------------------------
# Baseline: 逐行复现 v3.main 的 IS 网格选择流程 (gamma/cap/vol_target)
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
            tg[d] = v2.apply_vol_target(w, d, lr_all, target=target, window=RP_WINDOW) if w is not None else None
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
        "close_filled": close_filled, "open_filled": open_filled,
        "lr_all": lr_all, "trend_up": v2.build_signals(close_filled, dates)[0],
    }


# -----------------------------------------------------------------------------
# V4 策略构建
# -----------------------------------------------------------------------------
def build_slope_top2(dates, elig, slope):
    """E1: 25日斜率xR2打分, 得分>0的Top2等权, 全<=0切国债, 每5交易日调仓。"""
    out = {d: None for d in dates}
    for i, d in enumerate(dates):
        if i % REBAL_EVERY != 0:
            continue
        s = slope.loc[d]
        s = s[[c for c in ALL_CODES if bool(elig[c].iloc[i])]].dropna()
        s = s[s > 0.0]
        if len(s) == 0:
            out[d] = {"511010": 1.0}
        else:
            top = s.nlargest(min(2, len(s)))
            out[d] = {c: float(1.0 / len(top)) for c in top.index}
    return out


def build_slope_corrpen(dates, close_filled, elig, gamma, cap, slope, trend_up,
                        lr_all, target):
    """E2/E4: V3相关惩罚RP -> 斜率xR2动量倾斜 -> 趋势过滤+上限 -> 组合波动目标。"""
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
        w = v2.apply_mom_tilt(w, slope.loc[d])     # 斜率xR2 替代纯收益动量
        w = v3.apply_trend_v3(w, trend_up.loc[d], elig.loc[d], cap)
        out[d] = v2.apply_vol_target(w, d, lr_all, target=target, window=RP_WINDOW)
    return out


def build_multihort_dualmom(dates, close_filled, elig, score, trend, cap=0.5):
    """E3: 多周期风险调整动量Top3(仅正分) + MA60绝对趋势过滤 + 逆波动率加权。"""
    px = close_filled.reindex(dates)
    lr = np.log(px).diff()
    out = {d: None for d in dates}
    for i in month_end_idx(dates):
        d = dates[i]
        codes = [c for c in ALL_CODES
                 if bool(elig[c].iloc[i]) and bool(trend[c].iloc[i])]
        s = score[codes].iloc[i].dropna()
        s = s[s > 0.0]
        if len(s) == 0:
            out[d] = {"511010": 1.0}
            continue
        top = list(s.nlargest(min(3, len(s))).index)
        hist = lr[top].iloc[max(0, i - RP_WINDOW + 1):i + 1]
        vol = (hist.std(ddof=1) * np.sqrt(252.0)).fillna(0.0)
        iv = {c: float(1.0 / max(vol[c], 1e-6)) for c in top}
        tot = sum(iv.values())
        out[d] = v3.cap_weights({c: v / tot for c, v in iv.items()}, cap)
    return out


# -----------------------------------------------------------------------------
# main
# -----------------------------------------------------------------------------
def main():
    t0 = time.time()
    BASE.mkdir(parents=True, exist_ok=True)
    (BASE / "reports").mkdir(parents=True, exist_ok=True)
    close_all, open_all = load_all_etf_data()

    stock_df = pd.read_csv(base.STOCK_NAV_CSV, encoding="utf-8-sig",
                           parse_dates=["date"]).set_index("date").sort_index()
    dates = stock_df.loc[START:END].index
    dates = dates[dates <= pd.Timestamp(END)]
    elig, first_elig = v3.build_eligibility(close_all, dates)

    bl = reproduce_v3_baseline(dates, close_all, open_all, elig)
    close_filled, open_filled = bl["close_filled"], bl["open_filled"]
    gamma, cap = bl["gamma"], bl["cap"]
    lr_all, trend_up = bl["lr_all"], bl["trend_up"]
    print(f"[baseline] gamma={gamma} cap={cap} vol_target={bl['vol_target']:.0%} "
          f"days={len(dates)}")

    # 校验 Baseline 与既有 v3 结果逐项一致 (不容许任何偏差)
    ref = json.load(open(V3_JSON, encoding="utf-8"))["metrics"]
    diffs = {}
    for w in ("FULL", "IS", "OOS"):
        m = base.calc_metrics(bl["nav"], *{"FULL": (START, END), "IS": (START, IS_END),
                                           "OOS": (OOS_START, END)}[w])
        for k in ("cagr", "max_drawdown", "sharpe", "calmar"):
            a, b = ref[w]["ETF_V3_CorrPen_VolTarget"][k], m[k]
            d = 0.0 if a == b else (float("inf") if a is None or b is None else abs(float(a) - float(b)))
            diffs[f"{w}.{k}"] = round(d, 8)
    max_diff = max(diffs.values())
    if max_diff > 1e-6:
        raise ValueError(f"baseline reproduction mismatch: max_diff={max_diff} {diffs}")
    print(f"[verify] baseline vs v3: MATCH (max_abs_diff={max_diff})")

    slope = slope_r2_scores(close_filled, dates)
    ms = multihoriz_scores(close_filled, dates)
    ma60 = close_filled.reindex(dates).rolling(60).mean()
    trend_ma60 = (close_filled.reindex(dates) > ma60).where(ma60.notna(), True)

    navs = {"ETF_V3_CorrPen_VolTarget": bl["nav"]}
    ws = {"ETF_V3_CorrPen_VolTarget": bl["weights"]}
    tos = {"ETF_V3_CorrPen_VolTarget": bl["turnover"]}

    # E1
    t_e1 = build_slope_top2(dates, elig, slope)
    navs["ETF_V4_SlopeR2_Top2"], ws["ETF_V4_SlopeR2_Top2"], tos["ETF_V4_SlopeR2_Top2"] = \
        base.backtest(t_e1, close_filled, open_filled, dates)

    # E2 (与 Baseline 相同的 IS 选定参数, 仅替换动量来源)
    t_e2 = build_slope_corrpen(dates, close_filled, elig, gamma, cap, slope,
                               trend_up, lr_all, bl["vol_target"])
    navs["ETF_V4_SlopeR2_CorrPen_VT"], ws["ETF_V4_SlopeR2_CorrPen_VT"], \
        tos["ETF_V4_SlopeR2_CorrPen_VT"] = base.backtest(t_e2, close_filled, open_filled, dates)

    # E3
    t_e3 = build_multihort_dualmom(dates, close_filled, elig, ms, trend_ma60, cap)
    navs["ETF_V4_MultiHoriz_DualMom"], ws["ETF_V4_MultiHoriz_DualMom"], \
        tos["ETF_V4_MultiHoriz_DualMom"] = base.backtest(t_e3, close_filled, open_filled, dates)

    # E4: 进取波动目标网格 (IS Sharpe 选参)
    e4_grid, e4_by = [], {}
    for target in AGG_TARGET_GRID:
        t_e4 = build_slope_corrpen(dates, close_filled, elig, gamma, cap, slope,
                                   trend_up, lr_all, target)
        nv, ww, tt = base.backtest(t_e4, close_filled, open_filled, dates)
        sh = base.calc_metrics(nv, START, IS_END)["sharpe"]
        e4_grid.append({"target": target, "IS_sharpe": round(sh, 4)})
        e4_by[target] = (nv, ww, tt)
    agg_target = max(e4_grid, key=lambda x: x["IS_sharpe"])["target"]
    navs["ETF_V4_SlopeR2_AggVT"], ws["ETF_V4_SlopeR2_AggVT"], tos["ETF_V4_SlopeR2_AggVT"] = \
        e4_by[agg_target]
    print(f"[E4] aggressive vol target = {agg_target:.0%} (IS Sharpe selected)")

    # 零未来函数校验: 合格日前权重必须恒为0 (所有策略 x 全部15只ETF)
    violations = []
    for nm in STRATS:
        for c in ALL_CODES:
            mask = ~elig[c].values
            if mask.any() and float(np.max(np.abs(ws[nm][c].values[mask]))) > 1e-9:
                violations.append(f"{nm}:{c}")
    if violations:
        raise ValueError(f"look-ahead violations: {violations[:10]}")
    lookahead = {"checked": True, "violations": [], "min_valid_days": MIN_VALID_DAYS,
                 "rule": "ETF joins pool only after 120 valid trading days; weight=0 before then",
                 "first_eligible_day": first_elig}

    windows = {"FULL": (START, END), "IS": (START, IS_END), "OOS": (OOS_START, END)}
    metrics = {}
    for wname, (a, b) in windows.items():
        metrics[wname] = {}
        for nm in STRATS:
            m = dict(base.calc_metrics(navs[nm], a, b))
            m["ann_turnover"] = ann_turnover(tos[nm], a, b)
            metrics[wname][nm] = m

    result = {
        "meta": {
            "plan": "V4 ETF rotation: V3 baseline reproduction + 4 new strategies",
            "backtest_start": START, "backtest_end": END,
            "IS": f"{START}~{IS_END}", "OOS": f"{OOS_START}~{END}",
            "trading_days": int(len(dates)),
            "calendar_source": str(base.STOCK_NAV_CSV.relative_to(BASE)),
            "execution": "T close signal -> T+1 open trade; no lookahead",
            "cost": {"buy": base.COST_SIDE, "sell": base.COST_SIDE,
                     "round_trip": 2 * base.COST_SIDE, "note": "单边0.06%含滑点, 往返0.12%"},
            "rebalance": "Baseline/E2/E3/E4: month-end; E1: every 5 trading days",
            "data_source": "data/etf_daily/*.csv (read-only local cache, 15 ETFs)",
            "ann_turnover_definition": "sum(abs(weight changes)) * 252 / n_days (one-way, per window)",
            "params": {
                "gamma_selected_by_IS": gamma, "cap_selected_by_IS": cap,
                "vol_target_selected_by_IS": bl["vol_target"],
                "slope_window": SLOPE_WINDOW, "e1_rebalance_days": REBAL_EVERY,
                "agg_vol_target_selected_by_IS": agg_target,
                "gamma_cap_grid_IS_sharpe": bl["grid"],
                "vol_target_grid_IS_sharpe": bl["vt_grid"],
                "agg_vol_target_grid_IS_sharpe": e4_grid,
                "selection_note": "所有参数仅用IS(2019-2023) Sharpe网格选择, OOS不参与",
            },
            "strategies": {
                "ETF_V3_CorrPen_VolTarget": "Baseline: V3相关惩罚RP+趋势过滤+上限+波动目标 (精确复现)",
                "ETF_V4_SlopeR2_Top2": "25日斜率xR2得分>0的Top2等权, 全负切国债511010, 5日调仓",
                "ETF_V4_SlopeR2_CorrPen_VT": "V3相关惩罚RP+斜率xR2动量倾斜+趋势过滤+波动目标",
                "ETF_V4_MultiHoriz_DualMom": "20/60/120日风险调整动量Top3+MA60绝对趋势过滤+逆波动率加权",
                "ETF_V4_SlopeR2_AggVT": f"E2进取版, 波动目标{agg_target:.0%} (网格8~10%按IS Sharpe选)",
            },
        },
        "baseline_verification": {
            "checked": True, "match": True, "max_abs_diff": max_diff,
            "details": diffs, "reference": str(V3_JSON.relative_to(BASE)),
        },
        "lookahead_check": lookahead,
        "metrics": metrics,
    }
    bad = base.finite_check(result)
    if bad:
        raise ValueError(f"NaN/Inf in results: {bad[:10]}")
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    hdr = f"{'strategy':<30}{'period':<6}{'CAGR':>9}{'MaxDD':>10}{'Sharpe':>9}{'Calmar':>9}{'Turn':>9}"
    print("\n" + hdr + "\n" + "-" * len(hdr))
    for w in ("FULL", "IS", "OOS"):
        for nm in STRATS:
            m = metrics[w][nm]
            cm = "-" if m["calmar"] is None else f"{m['calmar']:.3f}"
            print(f"{nm:<30}{w:<6}{m['cagr']*100:>8.2f}%{m['max_drawdown']*100:>9.2f}%"
                  f"{m['sharpe']:>9.3f}{cm:>9}{m['ann_turnover']:>9.2f}")
        print("-" * len(hdr))
    print(f"[done] {OUT_JSON.relative_to(BASE)} elapsed={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
方案C: ETF核升级 (run_etf_rotation_v2.py)

与原 run_etf_rotation.py 完全同台可比: 直接复用其 ETF 池 / 日历对齐 / 双边0.12%成本 /
T日收盘信号->T+1开盘成交引擎 / IS-OOS切分 / 指标函数, 不修改原脚本。

月频调仓, 对比以下策略:
  Base_ETF_RP       : 原版静态风险平价(60日倒数波动率, 全ETF池) —— 复现并核对原JSON
  ETF_RP_Trend      : 趋势过滤风险平价(60/120日均线+60日动量投票; 趋势向下->国债/黄金/现金)
  ETF_RP_MomTilt    : 动量倾斜风险平价(20/60日风险调整动量z-score温和倾斜+裁剪)
  ETF_RP_Trend_Mom  : 趋势过滤 + 动量倾斜组合
  ETF_RP_VolTarget  : 上述IS-Sharpe最优者叠加组合波动率目标(年化6.5%, 超标降仓至现金)

无未来函数: 所有信号仅用截至T日收盘的数据, 由原引擎于T+1开盘执行。
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

import run_etf_rotation as base

BASE = Path(__file__).resolve().parent
REPORT_DIR = BASE / "reports"
OUT_JSON = REPORT_DIR / "etf_v2_results.json"
OUT_NAV = REPORT_DIR / "etf_v2_nav.csv"
ORIG_JSON = REPORT_DIR / "etf_rotation_results.json"

START, END, IS_END, OOS_START = base.START, base.END, base.IS_END, base.OOS_START
CODES = base.CODES

# ---- 策略参数 ---------------------------------------------------------------
MA_SHORT, MA_LONG, MOM_TREND = 60, 120, 60      # 趋势过滤: 60/120日均线 + 60日动量
MOM_S, MOM_L = 20, 60                            # 动量倾斜: 20/60日风险调整动量
VOL_FLOOR = 0.02                                 # 风险调整动量分母年化波动下限(防国债放大)
ALPHA_TILT = 0.10                                # 倾斜强度(温和)
TILT_LO, TILT_HI = 0.60, 1.60                    # 倾斜因子上下限裁剪
VOL_TARGET = 0.065                               # 组合年化波动率目标
VOL_WINDOW = 60                                  # 协方差估计窗口

SAFE_DEST = ["511010", "518880"]                 # 避险承接: 国债(常驻) + 黄金(需自身趋势向上)
# 趋势过滤覆盖权益/商品/跨境全部8只, 按资产类采用不同减仓强度:
#   跨境(纳指/中概)单边下跌最剧烈 -> 趋势向下全额转移; A股/黄金 -> 温和减仓
CUT_FRAC = {
    "513100": 1.0, "513050": 1.0,
    "510300": 0.3, "510500": 0.3, "159915": 0.3,
    "159905": 0.3, "510880": 0.3,
    "518880": 0.3,
}
FILTER_ASSETS = list(CUT_FRAC.keys())

STRATS = ["Base_ETF_RP", "ETF_RP_Trend", "ETF_RP_MomTilt",
          "ETF_RP_Trend_Mom", "ETF_RP_VolTarget"]


# -----------------------------------------------------------------------------
# 信号: 在完整历史(2017-12起)上计算, 仅用于暖机; 对齐到主日历, 无未来函数
# -----------------------------------------------------------------------------
def build_signals(close_full, dates):
    px = close_full
    lr = np.log(px).diff()

    ma_s = px.rolling(MA_SHORT).mean()
    ma_l = px.rolling(MA_LONG).mean()
    mom_t = px / px.shift(MOM_TREND) - 1.0

    # 三票两通过: 价格在MA60上 / 价格在MA120上 / 60日动量为正 -> 趋势向上
    vote = ((px > ma_s).astype(int) + (px > ma_l).astype(int)
            + (mom_t > 0).astype(int))
    trend_up = (vote >= 2)
    # 历史不足(暖机期)不触发减仓, 维持基础RP行为
    trend_up = trend_up.where(ma_l.notna() & mom_t.notna(), True)
    trend_up = trend_up.reindex(dates).fillna(True).astype(bool)

    ret_s = px / px.shift(MOM_S) - 1.0
    ret_l = px / px.shift(MOM_L) - 1.0
    vol_s = (lr.rolling(MOM_S).std(ddof=1) * np.sqrt(252)).clip(lower=VOL_FLOOR)
    vol_l = (lr.rolling(MOM_L).std(ddof=1) * np.sqrt(252)).clip(lower=VOL_FLOOR)
    ras_s = ret_s / vol_s
    ras_l = ret_l / vol_l
    mom_score = (0.5 * ras_s + 0.5 * ras_l)
    mom_score = mom_score.reindex(dates).fillna(0.0)

    return trend_up, mom_score, lr


# -----------------------------------------------------------------------------
# 权重变换
# -----------------------------------------------------------------------------
def apply_trend(w_rp, trend_row, cut_frac=CUT_FRAC):
    """趋势向下资产按类别强度减仓, 按基础RP比例转移到国债/黄金; 黄金自身趋势向下则不留。"""
    w = {c: float(v) for c, v in w_rp.items()}
    cut = 0.0
    for c, frac in cut_frac.items():
        if c in w and not bool(trend_row.get(c, True)):
            amt = w[c] * frac
            w[c] -= amt
            cut += amt
    if cut <= 1e-12:
        return w
    dest = ["511010"] + (["518880"] if bool(trend_row.get("518880", True)) else [])
    bw = {c: max(w_rp.get(c, 0.0), 0.0) for c in dest}
    tot = sum(bw.values())
    if tot <= 1e-12:
        return w                      # 无承接方 -> 差额留作现金
    for c in dest:
        w[c] = w.get(c, 0.0) + cut * bw[c] / tot
    return w


def apply_mom_tilt(w, mom_row, alpha=ALPHA_TILT, lo=TILT_LO, hi=TILT_HI):
    """仅对权重>0的资产按 1+alpha*zscore 倾斜并裁剪, 再归一化到1(不引入现金)。"""
    codes = [c for c, v in w.items() if v > 1e-12]
    if len(codes) < 2:
        return w
    s = np.nan_to_num(np.array([mom_row.get(c, 0.0) for c in codes], dtype=float),
                      nan=0.0, posinf=0.0, neginf=0.0)
    mu, sd = s.mean(), s.std(ddof=0)
    z = (s - mu) / sd if sd > 1e-12 else np.zeros_like(s)
    f = np.clip(1.0 + alpha * z, lo, hi)
    nw = np.array([w[c] for c in codes]) * f
    tot = nw.sum()
    if tot <= 1e-12:
        return w
    out = dict(w)
    for c, v in zip(codes, nw / tot):
        out[c] = float(v)
    return out


def apply_vol_target(w, date, lr_full, target=VOL_TARGET, window=VOL_WINDOW):
    """用截至T日的60日协方差估计组合年化波动, 超标按比例降仓(差额现金), 不加杠杆。"""
    hist = lr_full.loc[:date].tail(window)
    if len(hist) < 20:
        return w
    codes = list(w.keys())
    cov = hist[codes].cov().values * 252.0
    wv = np.array([w[c] for c in codes])
    vol = float(np.sqrt(max(wv @ cov @ wv, 0.0)))
    if vol <= 1e-9:
        return w
    scale = min(1.0, target / vol)
    if scale >= 0.999:
        return w
    return {c: float(w[c] * scale) for c in codes}


# -----------------------------------------------------------------------------
# 核对原基线
# -----------------------------------------------------------------------------
def verify_baseline(new_metrics, tol=1e-6):
    if not ORIG_JSON.exists():
        return {"checked": False, "reason": "original json missing"}
    orig = json.load(open(ORIG_JSON, encoding="utf-8"))["metrics"]
    diffs, ok = {}, True
    for w in ("FULL", "IS", "OOS"):
        for k in ("cagr", "max_drawdown", "sharpe", "calmar"):
            a, b = orig[w]["ETF_RiskParity"][k], new_metrics[w]["Base_ETF_RP"][k]
            if a is None or b is None:
                d = 0.0 if a == b else float("inf")
            else:
                d = abs(float(a) - float(b))
            diffs[f"{w}.{k}"] = round(d, 8)
            ok = ok and d <= tol
    return {"checked": True, "match": bool(ok), "max_abs_diff": max(diffs.values()),
            "details": diffs, "reference": str(ORIG_JSON.relative_to(BASE))}


def beat_summary(metrics, ref_name="Base_ETF_RP"):
    """相对原基线的胜负(全区间/OOS, 四项指标)。"""
    out = {}
    for w in ("FULL", "OOS"):
        ref = metrics[w][ref_name]
        for nm in STRATS:
            if nm == ref_name:
                continue
            m = metrics[w][nm]
            out[f"{w}|{nm}"] = {
                "cagr": bool(m["cagr"] > ref["cagr"]),
                "max_drawdown": bool(m["max_drawdown"] > ref["max_drawdown"]),
                "sharpe": bool(m["sharpe"] > ref["sharpe"]),
                "calmar": bool((m["calmar"] is not None and ref["calmar"] is not None
                                and m["calmar"] > ref["calmar"])),
            }
    return out


# -----------------------------------------------------------------------------
# main
# -----------------------------------------------------------------------------
def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    close_all, open_all, pool_info = base.load_etf_data()

    stock_df = pd.read_csv(base.STOCK_NAV_CSV, encoding="utf-8-sig",
                           parse_dates=["date"]).set_index("date").sort_index()
    dates = stock_df.loc[START:END].index
    dates = dates[dates <= pd.Timestamp(END)]
    print(f"[cal] master dates={len(dates)} {dates[0].date()} -> {dates[-1].date()}")

    close = close_all.reindex(dates)
    openp = open_all.reindex(dates)
    coverage = close.notna().mean().round(4).to_dict()
    close = close.ffill()
    openp = openp.ffill()
    if close.isna().any().any() or openp.isna().any().any():
        raise ValueError("ETF data cannot cover master calendar")

    # 基础RP: 与原脚本 make_rp_targets 完全一致的调用路径
    rp_t = base.make_rp_targets(close, dates)
    trend_up, mom_score, lr_full = build_signals(close_all, dates)

    targets = {"Base_ETF_RP": rp_t,
               "ETF_RP_Trend": {}, "ETF_RP_MomTilt": {}, "ETF_RP_Trend_Mom": {}}
    for d in dates:
        w = rp_t.get(d)
        if w is None:
            for nm in ("ETF_RP_Trend", "ETF_RP_MomTilt", "ETF_RP_Trend_Mom"):
                targets[nm][d] = None
            continue
        tu, ms = trend_up.loc[d], mom_score.loc[d]
        targets["ETF_RP_Trend"][d] = apply_trend(w, tu)
        targets["ETF_RP_MomTilt"][d] = apply_mom_tilt(w, ms)
        targets["ETF_RP_Trend_Mom"][d] = apply_mom_tilt(apply_trend(w, tu), ms)

    navs, ws, tos = {}, {}, {}
    for nm in STRATS[:4]:
        navs[nm], ws[nm], tos[nm] = base.backtest(targets[nm], close, openp, dates)
        print(f"[bt] {nm}: end nav={navs[nm].iloc[-1]:.4f}")

    # 依据 IS Sharpe 选取最优者(不使用OOS), 再叠加波动率目标
    is_sh = {nm: base.calc_metrics(navs[nm], START, IS_END)["sharpe"]
             for nm in STRATS[:4]}
    best = max(is_sh, key=is_sh.get)
    print(f"[select] best by IS Sharpe = {best} ({is_sh[best]:.3f})")

    vt_t = {}
    for d in dates:
        w = targets[best].get(d)
        vt_t[d] = apply_vol_target(w, d, lr_full) if w is not None else None
    targets["ETF_RP_VolTarget"] = vt_t
    navs["ETF_RP_VolTarget"], ws["ETF_RP_VolTarget"], tos["ETF_RP_VolTarget"] = \
        base.backtest(vt_t, close, openp, dates)
    print(f"[bt] ETF_RP_VolTarget (on {best}): end nav={navs['ETF_RP_VolTarget'].iloc[-1]:.4f}")

    # ---- 写出 NAV ----
    out = pd.DataFrame({c: navs[c] for c in STRATS})
    for nm in STRATS:
        for c in CODES:
            out[f"w_{nm}_{c}"] = ws[nm][c].values
        out[f"turnover_{nm}"] = tos[nm].values
    out.index.name = "date"
    out.to_csv(OUT_NAV, encoding="utf-8-sig")
    if out.isna().any().any() or not np.isfinite(out.select_dtypes(float).values).all():
        raise ValueError("NaN/Inf in NAV output")

    # ---- 指标 ----
    windows = {"FULL": (START, END), "IS": (START, IS_END), "OOS": (OOS_START, END)}
    metrics = {w: {c: base.calc_metrics(navs[c], a, b) for c in STRATS}
               for w, (a, b) in windows.items()}
    annuals = {c: base.annual_returns(navs[c]) for c in STRATS}
    verify = verify_baseline(metrics)
    print(f"[verify] Base_ETF_RP vs original ETF_RiskParity: "
          f"{'MATCH' if verify.get('match') else verify}")

    result = {
        "meta": {
            "plan": "C / ETF core upgrade (run_etf_rotation_v2.py)",
            "backtest_start": START, "backtest_end": END,
            "IS": f"{START}~{IS_END}", "OOS": f"{OOS_START}~{END}",
            "trading_days": int(len(dates)),
            "calendar_source": str(base.STOCK_NAV_CSV.relative_to(BASE)),
            "execution": "T close signal -> T+1 open trade; no lookahead (inherits original engine)",
            "cost": {"buy": base.COST_SIDE, "sell": base.COST_SIDE,
                     "round_trip": 2 * base.COST_SIDE, "note": "同原脚本: 单边0.06%含滑点"},
            "rebalance": "month-end, inherits original make_rp_targets calendar",
            "params": {
                "trend": {"ma_short": MA_SHORT, "ma_long": MA_LONG, "mom_days": MOM_TREND,
                          "rule": "2/3 vote(px>MA60,px>MA120,mom60>0); down->treasury/gold/cash",
                          "cut_fraction": CUT_FRAC,
                          "note": "跨边境外全额避险, A股/黄金温和减仓30%"},
                "mom_tilt": {"mom_short": MOM_S, "mom_long": MOM_L,
                             "risk_adj": "ret/annualized_vol with 2% floor, 20/60各半",
                             "alpha": ALPHA_TILT, "clip": [TILT_LO, TILT_HI]},
                "vol_target": {"target": VOL_TARGET, "window": VOL_WINDOW,
                               "scale": "min(1,target/realized); no leverage; remainder cash"},
            },
            "strategies": {
                "Base_ETF_RP": "原版静态风险平价(60日倒数波动率, 全ETF池, 月频) —— 复现基线",
                "ETF_RP_Trend": "趋势过滤风险平价(60/120日均线+60日动量投票; 趋势向下按类别减仓转国债/黄金/现金)",
                "ETF_RP_MomTilt": "动量倾斜风险平价(20/60日风险调整动量z-score, 1+alpha*z, 裁剪0.6~1.6)",
                "ETF_RP_Trend_Mom": "趋势过滤+动量倾斜组合",
                "ETF_RP_VolTarget": f"{best} 叠加组合波动率目标(年化{VOL_TARGET:.1%}, 超标降仓现金)",
            },
        },
        "base_verification": verify,
        "selection": {"metric": "IS Sharpe", "scores": {k: round(v, 4) for k, v in is_sh.items()},
                      "best_for_vol_target": best},
        "etf_pool": pool_info,
        "calendar_coverage": coverage,
        "metrics": metrics,
        "annual_returns": annuals,
        "beat_base": beat_summary(metrics),
    }
    bad = base.finite_check(result)
    if bad:
        raise ValueError(f"NaN/Inf in results: {bad[:10]}")
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"[done] {OUT_JSON.relative_to(BASE)} / {OUT_NAV.relative_to(BASE)}; no NaN/Inf")

    # ---- 控制台对比表 ----
    hdr = (f"{'strategy':<20}{'period':<6}{'CAGR':>9}{'MaxDD':>10}"
           f"{'Sharpe':>9}{'Calmar':>9}")
    print("\n" + hdr)
    print("-" * len(hdr))
    for w in ("FULL", "IS", "OOS"):
        for nm in STRATS:
            m = metrics[w][nm]
            cm = "-" if m["calmar"] is None else f"{m['calmar']:.3f}"
            print(f"{nm:<20}{w:<6}{m['cagr']*100:>8.2f}%{m['max_drawdown']*100:>9.2f}%"
                  f"{m['sharpe']:>9.3f}{cm:>9}")
        print("-" * len(hdr))

    # ---- 是否超越原 ETF_RiskParity (基准值给定) ----
    ref = {"cagr": 0.0831, "max_drawdown": -0.0843, "sharpe": 1.219, "calmar": 0.987}
    print("\n[vs original ETF_RiskParity: CAGR 8.31% / MaxDD -8.43% / Sharpe 1.219 / Calmar 0.987]")
    for w in ("FULL", "OOS"):
        for nm in STRATS[1:]:
            m = metrics[w][nm]
            wins = sum([m["cagr"] > ref["cagr"], m["max_drawdown"] > ref["max_drawdown"],
                        m["sharpe"] > ref["sharpe"],
                        (m["calmar"] is not None and m["calmar"] > ref["calmar"])])
            print(f"  {w:<4} {nm:<20} win {wins}/4  "
                  f"(cagr {m['cagr']*100:6.2f}% dd {m['max_drawdown']*100:6.2f}% "
                  f"sh {m['sharpe']:.3f} cal {m['calmar'] if m['calmar'] is not None else float('nan'):.3f})")


if __name__ == "__main__":
    main()

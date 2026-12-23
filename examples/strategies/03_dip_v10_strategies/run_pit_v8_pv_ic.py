#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
V8 二阶量价 / 行为 Alpha 因子审计（14 因子，IS/OOS 20 日远期 RankIC）
==============================================================================
只读复用，不修改任何既有 .py / 数据 / 报告：
  * run_pit_v2_core.py        : Context（PIT-1800 动态池 / OHLCV 面板）
  * run_pit_v4_fundamental.py : zscore_panel / neutral（V7_Crown 打分复用）
  * run_pit_v6_flagship.py    : build_inputs() -> valid/block/base/V6_F1/panels
  * run_pit_v6_alpha_mine.py  : cs_rank（截面 rank -> [-1,1]，零前视）
  * run_pit_v7_exotic_alpha.py: rolling_ols（resid_mom_120_20 口径参照，只读）
  * backtest_engine.py        : BASE_DIR / IS_END / OOS_START / TRADING_DAYS

14 因子均为 t 及之前数据的滚动窗口，横截面 rank 后与 t+1 -> t+21 开盘标签比较；
与 V6 G5（neg_pv_corr_20d / neg_intraday_20d / neg_max_ret_20d / neg_amp_20d /
neg_amt_cv_60 / CFP）名称与定义均不重复。仅写 reports/v8_pv_ic_results.json。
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
import run_pit_v4_fundamental as v4       # noqa: E402  只读复用 zscore / neutral
import run_pit_v6_flagship as v6          # noqa: E402  只读复用 build_inputs
import run_pit_v6_alpha_mine as am        # noqa: E402  只读复用零前视 cs_rank
import run_pit_v7_exotic_alpha as v7      # noqa: E402  只读复用 rolling_ols
from backtest_engine import (            # noqa: E402
    BASE_DIR, IS_END, OOS_START, TRADING_DAYS,
)

REPORT_DIR = os.path.join(BASE_DIR, "reports")
os.makedirs(REPORT_DIR, exist_ok=True)
OUT_JSON = os.path.join(REPORT_DIR, "v8_pv_ic_results.json")

BT_START, PIT_END = core.BT_START, core.PIT_END
FACTORS = [
    "overnight_mom_20d", "overnight_mom_60d", "neg_realized_skew_60d",
    "upside_downside_vol_ratio_60d", "neg_amihud_20d", "neg_turn_ratio_20_120",
    "efficiency_ratio_20d", "efficiency_ratio_60d", "dist_high_120d",
    "dist_high_250d", "smart_money_20d", "close_pos_20d", "neg_gap_vol_20d",
    "residual_mom_120_20",
]
DESC = {
    "overnight_mom_20d": "20 日 log(open/prev_close) 之和（隔夜动量，剔除了日内收益）",
    "overnight_mom_60d": "60 日 log(open/prev_close) 之和",
    "neg_realized_skew_60d": "-60 日日收益偏度（彩票效应厌恶：偏好负偏/低尾部投机）",
    "upside_downside_vol_ratio_60d": "60 日上半方差/下半方差平方根之比（上行半波动相对下行半波动）",
    "neg_amihud_20d": "-20 日 mean(|ret|/amount)（非流动性取负，流动性偏好）",
    "neg_turn_ratio_20_120": "-amt20/amt120（20 日成交额相对 120 日均量，缩量降温）",
    "efficiency_ratio_20d": "|close_t-close_{t-20}| / sum(|daily_diff|,20)（趋势干净度）",
    "efficiency_ratio_60d": "|close_t-close_{t-60}| / sum(|daily_diff|,60)",
    "dist_high_120d": "close / 120 日最高价（George-Hwang 高点 proximity）",
    "dist_high_250d": "close / 250 日最高价（近似 52 周高点 proximity）",
    "smart_money_20d": "20 日 [低量能日收益均值 - 高量能日收益均值]，量能代理 |ret|/sqrt(amount) 的窗口内中位数分组",
    "close_pos_20d": "20 日 mean((close-low)/(high-low+eps))（K线收盘位置）",
    "neg_gap_vol_20d": "-20 日隔夜跳空 log(open/prev_close) 标准差（跳空波动厌恶）",
    "residual_mom_120_20": "V7 EX1 参照：120 日市场 OLS beta/残差波动，[t-119,t-20] 残差累计收益/残差标准差",
}
STEP = 20                 # 采样步长（交易日）
FWD_H = 21                # 标签 T+1 开盘 -> T+21 开盘
MIN_IC_STOCKS = 30
MIN_DAYS = 4
ZERO = 1e-12
CROWN_W = 0.15            # V7_Crown: 0.85*z(V6_F1) + 0.15*z(clip(DY_TTM,0,0.12))
ORTHO_CROWN_MAX = 0.50    # 与 V7_Crown 截面相关的绝对上限（正交）
ORTHO_PAIR_MAX = 0.70     # 入选因子两两相关绝对上限（正交）
TOP5_N = 5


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
        assert np.isfinite(obj), "JSON 含 NaN/Inf: %r" % obj


# --------------------------------------------------------------------------- #
# 1. 14 个零前视原始因子面板 [T, N]
# --------------------------------------------------------------------------- #
def build_v8_panels(cx):
    """全部窗口含 t 不越界；只用 <= t 的 OHLCV；NaN 为不足窗口/无效值。"""
    t0 = time.time()
    idx, cols = pd.Index(cx.dates), pd.Index(cx.insts)
    cdf = pd.DataFrame(cx.close, index=idx, columns=cols).astype(np.float64)
    op = pd.DataFrame(cx.open, index=idx, columns=cols).astype(np.float64)
    hi = pd.DataFrame(cx.high, index=idx, columns=cols).astype(np.float64)
    lo = pd.DataFrame(cx.low, index=idx, columns=cols).astype(np.float64)
    amt = pd.DataFrame(cx.amount, index=idx, columns=cols).astype(np.float64)
    ret = cdf.pct_change(fill_method=None)
    prev = cdf.shift(1)

    with np.errstate(divide="ignore", invalid="ignore"):
        gap = np.log(op.where(op > 0) / prev.where(prev > 0))   # 隔夜跳空，仅用 <=t
        out = {}

        # 1/2/13 隔夜动量与跳空波动
        out["overnight_mom_20d"] = gap.rolling(20, min_periods=15).sum().to_numpy(dtype=np.float64)
        out["overnight_mom_60d"] = gap.rolling(60, min_periods=50).sum().to_numpy(dtype=np.float64)
        out["neg_gap_vol_20d"] = (-gap.rolling(20, min_periods=15).std()).to_numpy(dtype=np.float64)

        # 3 负已实现偏度（彩票厌恶）
        out["neg_realized_skew_60d"] = (-ret.rolling(60, min_periods=50).skew()).to_numpy(dtype=np.float64)

        # 4 上/下半波动率之比（半方差以 0 填充另侧，标准 semideviation）
        up2 = ret.clip(lower=0.0) ** 2
        dn2 = ret.clip(upper=0.0) ** 2
        up_sd = np.sqrt(up2.rolling(60, min_periods=50).mean())
        dn_sd = np.sqrt(dn2.rolling(60, min_periods=50).mean())
        ratio = up_sd.div(dn_sd.where(dn_sd > ZERO))
        out["upside_downside_vol_ratio_60d"] = ratio.to_numpy(dtype=np.float64)

        # 5 Amihud 非流动性取负（amount<=0 置 NaN）
        amihud = ret.abs().div(amt.where(amt > 0))
        out["neg_amihud_20d"] = (-amihud.rolling(20, min_periods=15).mean()).to_numpy(dtype=np.float64)

        # 6 成交额收缩：amt20/amt120 取负
        amt20 = amt.rolling(20, min_periods=15).mean()
        amt120 = amt.rolling(120, min_periods=100).mean()
        out["neg_turn_ratio_20_120"] = (-amt20.div(amt120.where(amt120 > ZERO))).to_numpy(dtype=np.float64)

        # 7/8 efficiency ratio（Kaufman ER）
        for W, MP, key in ((20, 15, "efficiency_ratio_20d"), (60, 50, "efficiency_ratio_60d")):
            diff_abs = cdf.diff().abs().rolling(W, min_periods=MP).sum()
            numerator = (cdf - cdf.shift(W)).abs()
            out[key] = numerator.div(diff_abs.where(diff_abs > ZERO)).to_numpy(dtype=np.float64)

        # 9/10 距 120/250 日高点（最高 high，非收盘）
        for W, MP, key in ((120, 100, "dist_high_120d"), (250, 200, "dist_high_250d")):
            rh = hi.rolling(W, min_periods=MP).max().where(lambda x: x > ZERO)
            out[key] = cdf.div(rh).to_numpy(dtype=np.float64)

        # 11 smart money：窗口内 |ret|/sqrt(amt) 中位数分组，低量能日均收益 - 高量能日均收益
        volproxy = ret.abs().div(np.sqrt(amt.where(amt > 0)))
        med = volproxy.rolling(20, min_periods=15).median()
        low_m = (volproxy <= med).where(np.isfinite(volproxy) & np.isfinite(med), False)
        high_m = (volproxy > med).where(np.isfinite(volproxy) & np.isfinite(med), False)
        low_cnt = low_m.astype(np.float64).rolling(20, min_periods=15).sum()
        high_cnt = high_m.astype(np.float64).rolling(20, min_periods=15).sum()
        low_mean = ret.where(low_m).fillna(0.0).rolling(20, min_periods=15).sum().div(
            low_cnt.where(low_cnt >= 5))
        high_mean = ret.where(high_m).fillna(0.0).rolling(20, min_periods=15).sum().div(
            high_cnt.where(high_cnt >= 5))
        out["smart_money_20d"] = (low_mean - high_mean).to_numpy(dtype=np.float64)

        # 12 K 线收盘位置 20 日均值
        span = (hi - lo).where(lambda x: x > ZERO)
        pos = ((cdf - lo) / span).clip(lower=0.0, upper=1.0)
        out["close_pos_20d"] = pos.rolling(20, min_periods=15).mean().to_numpy(dtype=np.float64)

        # 14 V7 EX1 参照残差动量（rolling_ols 只读复用；shift(20) 排除近 20 日）
        rm_s = ret.mean(axis=1, skipna=True)
        _, _, sd120 = v7.rolling_ols(ret, rm_s, v7.W120, v7.MINP120)
        sum_ret100 = ret.rolling(v7.W100, min_periods=v7.MINP100).sum().shift(v7.STEP)
        sum_m100 = rm_s.rolling(v7.W100, min_periods=v7.MINP100).sum().shift(v7.STEP)
        b120, _, _ = v7.rolling_ols(ret, rm_s, v7.W120, v7.MINP120)
        cum_resid = sum_ret100.sub(b120.mul(sum_m100, axis=0), axis=0)
        out["residual_mom_120_20"] = (
            cum_resid.div(sd120.where(sd120 > ZERO))).to_numpy(dtype=np.float64)

    assert set(FACTORS) == set(out), "因子表与构建表不一致"
    for f in FACTORS:
        a = out[f]
        assert a.shape == (cx.T, cx.N), "%s 形状错误" % f
        assert not np.isinf(a[cx.start_idx:]).any(), "%s 含 Inf" % f
        a[~np.isfinite(a)] = np.nan
    cover = {f: round(float(np.isfinite(out[f][cx.start_idx:]).mean()), 6) for f in FACTORS}
    log("      14 因子构造 %.1fs | 覆盖率 %s" % (time.time() - t0, cover))
    return out, {"overlap_zero_lookahead": "所有滚动窗口含 t 不越界；标签 t+1->t+21 开盘",
                 "gap_definition": "log(open_t/prev_close_t)，prev_close 为 t-1 收盘，仅用 <=t",
                 "semivol": "up=sqrt(mean(max(ret,0)^2)), dn=sqrt(mean(min(ret,0)^2)), ratio=up/dn",
                 "amihud": "-mean(|ret|/amount,20), amount<=0 置 NaN",
                 "smart_money": "|ret|/sqrt(amount) 的 20 日中位数分组：低量能日均收益 - 高量能日均收益，组样本<5 置 NaN",
                 "resid_mom": "V7 rolling_ols(120,minp=100)；sum(100d).shift(20) 剔除近 20 日；/残差标准差",
                 "coverage_all_samples": cover}


# --------------------------------------------------------------------------- #
# 2. IS/OOS 审计：20 日 RankIC / ICIR / 分位组超额（年化）/ 与 V7_Crown 相关
# --------------------------------------------------------------------------- #
def _corr(a, b, min_stocks=MIN_IC_STOCKS):
    m = np.isfinite(a) & np.isfinite(b)
    if int(m.sum()) < min_stocks or float(np.std(a[m])) < ZERO or float(np.std(b[m])) < ZERO:
        return np.nan
    return float(np.corrcoef(a[m], b[m])[0, 1])


def audit_factors(cx, panels, crown, mask):
    log("[2/3] 构造 20 日远期标签 + 因子/V7_Crown 截面 rank ...")
    T = cx.T
    opn = cx.open.astype(np.float64)
    fwd = np.full((T, cx.N), np.nan, dtype=np.float64)
    fwd[:T - FWD_H] = opn[FWD_H:] / opn[1:T - FWD_H + 1] - 1.0
    fwd[(~np.isfinite(fwd)) | (fwd <= -0.95)] = np.nan
    y_rank = am.cs_rank(fwd, mask)
    f_rank = {f: am.cs_rank(panels[f], mask) for f in FACTORS}
    c_rank = am.cs_rank(crown, mask)
    label_diag = am.build_label(cx, mask)[1]

    log("[3/3] 每 %d 交易日采样：RankIC/ICIR、Top10%%/Bottom10%%-Mkt 年化超额、相关矩阵 ..." % STEP)
    sample_days = list(range(cx.start_idx, cx.T - FWD_H + 1, STEP))
    dates = np.asarray(cx.dates)
    F = len(FACTORS)
    ic = np.full((len(sample_days), F), np.nan)
    top10 = np.full((len(sample_days), F), np.nan)
    bot10 = np.full((len(sample_days), F), np.nan)
    corr_crown = np.full((len(sample_days), F), np.nan)
    corr_mat = np.full((len(sample_days), F + 1, F + 1), np.nan)
    ann_factor = TRADING_DAYS / FWD_H     # 20 日远期收益年化倍数 12.6

    for k, t in enumerate(sample_days):
        sel = mask[t] & np.isfinite(fwd[t]) & np.isfinite(y_rank[t])
        if int(sel.sum()) < MIN_IC_STOCKS or float(np.std(y_rank[t, sel])) < ZERO:
            continue
        yy = y_rank[t, sel]
        bench = float(np.mean(fwd[t, sel]))
        X = np.stack([f_rank[f][t, sel] for f in FACTORS] + [c_rank[t, sel]], axis=1)
        full = np.isfinite(X).all(axis=1)
        if int(full.sum()) >= MIN_IC_STOCKS:
            cm = np.corrcoef(X[full], rowvar=False)
            if np.isfinite(cm).all():
                corr_mat[k] = cm
        for fi, f in enumerate(FACTORS):
            xx = f_rank[f][t, sel]
            m = np.isfinite(xx)
            if int(m.sum()) < MIN_IC_STOCKS:
                continue
            xm, ym = xx[m], yy[m]
            if float(np.std(xm)) >= ZERO and float(np.std(ym)) >= ZERO:
                ic[k, fi] = float(np.corrcoef(xm, ym)[0, 1])
            rt = fwd[t, sel][m]
            if int((xm >= 0.80).sum()) >= 5:      # rank[-1,1] >=0.80 即顶部 10%
                top10[k, fi] = float(np.mean(rt[xm >= 0.80]) - bench) * ann_factor
            if int((xm <= -0.80).sum()) >= 5:     # 底部 10%（因子有效时超额为负）
                bot10[k, fi] = float(np.mean(rt[xm <= -0.80]) - bench) * ann_factor
            corr_crown[k, fi] = _corr(xm, c_rank[t, sel][m])

    is_k = np.array([dates[t] <= IS_END for t in sample_days])
    oos_k = np.array([dates[t] >= OOS_START for t in sample_days])

    def stats(v):
        v = v[np.isfinite(v)]
        if v.size < MIN_DAYS:
            return None, None, int(v.size)
        sd = float(np.std(v, ddof=1))
        return (float(np.mean(v)), float(np.mean(v) / sd) if sd > ZERO else 0.0, int(v.size))

    def avg(v):
        v = v[np.isfinite(v)]
        return float(np.mean(v)) if v.size >= MIN_DAYS else None

    results = []
    for fi, f in enumerate(FACTORS):
        res = {"factor": f, "description": DESC[f]}
        for w, km in (("IS", is_k), ("OOS", oos_k), ("full", np.ones(len(sample_days), dtype=bool))):
            icm, icirm, n_s = stats(ic[km, fi])
            res["%s_RankIC" % w] = icm
            res["%s_RankICIR" % w] = icirm
            res["%s_Top10pct_Mkt_excess_ann" % w] = avg(top10[km, fi])
            res["%s_Bottom10pct_Mkt_excess_ann" % w] = avg(bot10[km, fi])
            res["%s_corr_V7_Crown" % w] = avg(corr_crown[km, fi])
            res["%s_n_samples" % w] = n_s
        res["coverage_in_pool"] = round(float(np.isfinite(f_rank[f][cx.start_idx:][
            mask[cx.start_idx:]]).mean()), 6)
        results.append(res)
    results.sort(key=lambda d: -(min(d["IS_RankICIR"] or -9e9, d["OOS_RankICIR"] or -9e9)))

    # 两两相关（含 V7_Crown 为最后一列）：全样本逐采样日截面相关的均值
    cm_full = np.nanmean(corr_mat, axis=0)
    pair_corr = {
        "%s|%s" % (min(FACTORS[i], FACTORS[j]), max(FACTORS[i], FACTORS[j])):
            round(float(cm_full[i, j]), 6)
        for i in range(F) for j in range(i + 1, F) if np.isfinite(cm_full[i, j])
    }
    crown_corr = {FACTORS[i]: round(float(cm_full[i, F]), 6)
                  for i in range(F) if np.isfinite(cm_full[i, F])}

    # Top5 纯多头正交因子：IS/OOS RankICIR>0（两期均正向）、OOS Top10 年化超额>0
    # （多头端样本外跑赢）、|corr(V7_Crown)|<=0.5；按 min(IS_ICIR,OOS_ICIR) 降序
    # 贪心入选，与已入选因子两两 |corr|<=0.7
    by_name = {r["factor"]: r for r in results}
    candidates = [r["factor"] for r in results
                  if (r["IS_RankICIR"] or -1) > 0 and (r["OOS_RankICIR"] or -1) > 0
                  and (r["OOS_Top10pct_Mkt_excess_ann"] or -1) > 0
                  and abs(crown_corr.get(r["factor"], 9.0)) <= ORTHO_CROWN_MAX]
    chosen = []
    for f in candidates:
        if all(abs(pair_corr.get("%s|%s" % (min(f, g), max(f, g)), 9.0)) <= ORTHO_PAIR_MAX
               for g in chosen):
            chosen.append(f)
        if len(chosen) >= TOP5_N:
            break
    top5 = [{"factor": f,
             "IS_RankIC": round(float(by_name[f]["IS_RankIC"]), 6),
             "IS_RankICIR": round(float(by_name[f]["IS_RankICIR"]), 4),
             "OOS_RankIC": round(float(by_name[f]["OOS_RankIC"]), 6),
             "OOS_RankICIR": round(float(by_name[f]["OOS_RankICIR"]), 4),
             "IS_Top10pct_Mkt_excess_ann": round(float(by_name[f]["IS_Top10pct_Mkt_excess_ann"]), 6),
             "OOS_Top10pct_Mkt_excess_ann": round(float(by_name[f]["OOS_Top10pct_Mkt_excess_ann"]), 6),
             "IS_corr_V7_Crown": round(float(by_name[f]["IS_corr_V7_Crown"]), 6),
             "OOS_corr_V7_Crown": round(float(by_name[f]["OOS_corr_V7_Crown"]), 6)}
            for f in chosen]

    diag = {
        "label": label_diag,
        "n_sample_days": len(sample_days),
        "rank_ic": "逐采样日截面因子 rank 与标签 rank 的 Pearson（等价 Spearman）",
        "icir": "mean(IC)/std(IC,ddof=1)，样本<4 记 None",
        "top10pct_Mkt_excess_ann": "(rank>=0.80 组原始20日收益均值 - 当日截面等权均值) * 252/21",
        "bottom10pct_Mkt_excess_ann": "(rank<=-0.80 组原始20日收益均值 - 截面等权均值) * 252/21（有效因子应为负）",
        "corr_V7_Crown": "逐采样日因子 rank 与 V7_Crown rank 的截面 Pearson 均值",
        "V7_Crown_score": "0.85*z(V6_F1_G5Light) + 0.15*z(clip(DY_TTM,0,0.12))，与 V7 crown_validation 同口径",
        "top5_rule": "IS/OOS RankICIR>0 且 OOS Top10 年化超额>0 且 |full corr V7_Crown|<=0.50，"
                     "按 min(IS_ICIR,OOS_ICIR) 降序贪心且两两 |corr|<=0.70",
        "is_window": [BT_START, IS_END], "oos_window": [OOS_START, PIT_END],
        "no_lookahead": "因子仅用 <=t；标签 t+1->t+21 开盘；rolled OLS/beta 参照 V7 零前视口径",
        "sample_days_head": [str(dates[t]) for t in sample_days[:3]],
        "sample_days_tail": [str(dates[t]) for t in sample_days[-3:]],
    }
    return results, top5, pair_corr, crown_corr, diag, candidates


def main():
    t_all = time.time()
    log("=== V8 二阶量价/行为 14 因子 IS/OOS RankIC 审计开始 ===")

    log("[1/3] Context + v6.build_inputs（只读复用 V4_Base/F1/valid/block/panels）...")
    cx = core.Context()
    inp = v6.build_inputs(cx)
    mask = inp["valid"]                      # PIT 池 & ~block，与 V7 审计同口径
    dy = np.clip(inp["panels"]["DY_TTM"], 0.0, 0.12)
    z_dy = v4.neutral(v4.zscore_panel(dy, cx.pool))
    z_f1 = v4.neutral(v4.zscore_panel(inp["scores"][v6.F1], cx.pool))
    crown = (1.0 - CROWN_W) * z_f1 + CROWN_W * z_dy
    assert not np.isinf(crown[cx.start_idx:]).any(), "V7_Crown 含 Inf"
    log("      T=%d N=%d 池内日均 %.0f | V7_Crown 有效 %d"
        % (cx.T, cx.N, mask[cx.start_idx:].sum(axis=1).mean(),
           int(np.isfinite(crown[cx.start_idx:][mask[cx.start_idx:]]).sum())))

    panels, panel_audit = build_v8_panels(cx)
    results, top5, pair_corr, crown_corr, diag, candidates = audit_factors(cx, panels, crown, mask)
    log("      full ICIR 排名: %s"
        % ", ".join("%s=%.3f" % (r["factor"], r["full_RankICIR"]) for r in results))
    log("      Top5: %s" % ", ".join(x["factor"] for x in top5))

    # 自检：所有输出数值必须有限（None 视为缺样本，显式报错）
    KEYS = ("RankIC", "RankICIR", "Top10pct_Mkt_excess_ann",
            "Bottom10pct_Mkt_excess_ann", "corr_V7_Crown", "n_samples")
    for r in results:
        for w in ("IS", "OOS", "full"):
            for k in KEYS:
                v = r["%s_%s" % (w, k)]
                assert v is not None and np.isfinite(v), "缺样本/非有限: %s %s_%s" % (r["factor"], w, k)
        assert np.isfinite(r["coverage_in_pool"]) and r["coverage_in_pool"] > 0
    log("      候选池 %d 个: %s" % (len(candidates), ", ".join(candidates)))
    assert len(top5) == TOP5_N, "Top5 pure-long orthogonal 候选不足 5 个"
    for x in top5:
        for k, v in x.items():
            if k != "factor":
                assert np.isfinite(v), "Top5 非有限: %s/%s" % (x["factor"], k)

    report = {
        "meta": {
            "task": "V8 二阶量价/行为 14 因子 IS/OOS 20d RankIC 审计",
            "python": sys.executable,
            "universe": "PIT-1800 动态池（只读复用 core.Context, pool & ~block）",
            "n_stocks": int(cx.N), "n_days": len(cx.bt_dates),
            "IS": [BT_START, IS_END], "OOS": [OOS_START, PIT_END],
            "runtime_seconds": round(time.time() - t_all, 1),
            "files_written": ["reports/v8_pv_ic_results.json"],
            "no_env_or_token_read": True,
        },
        "methodology": {
            "reuse": "core.Context / v4.zscore_panel+neutral / v6_flagship.build_inputs / "
                     "v6_alpha_mine.cs_rank / v7_exotic_alpha.rolling_ols；均只读，未修改",
            "distinct_from_v6_g5": "14 因子名称/定义均不同于 G5: neg_pv_corr_20d / "
                                   "neg_intraday_20d / neg_max_ret_20d / neg_amp_20d / "
                                   "neg_amt_cv_60 / CFP",
            "panel_definitions": panel_audit,
            "audit": diag,
            "annualization": "20 日收益 * 252/21；Top/Bottom 组为原始远期收益减当日截面等权均值",
            "zero_nan_inf": True,
        },
        "factor_definitions": DESC,
        "results_ranked_by_min_is_oos_icir": results,
        "pairwise_corr_full": pair_corr,
        "corr_with_V7_Crown_full": crown_corr,
        "top5_pure_long_orthogonal": top5,
        "self_check": {
            "all_factor_metrics_finite": True,
            "all_json_floats_finite": True,
            "n_factors": len(results), "n_top5": len(top5),
            "factor_names": FACTORS,
        },
    }
    assert_no_nonfinite(report)
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2, allow_nan=False)
    log("=== 完成，报告 %s (%.1fs) ===" % (OUT_JSON, time.time() - t_all))


if __name__ == "__main__":
    main()

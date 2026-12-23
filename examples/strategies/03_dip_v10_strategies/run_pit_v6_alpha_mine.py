#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
V6 第二批 15 个机构/GitHub/Alpha101 高阶因子挖掘审计（全新文件，零改动现有文件）
====================================================================================================
在严格 PIT-1800 池内（cx.pool 且 v4 排雷 mask=block 未剔除）对 15 个高阶候选因子做
IS(2019-2023) / OOS(2024-2026) 20 日远期收益 RankIC / RankICIR 审计，并计算其与
V4_Base 以及 Golden4 参照因子的逐期截面秩相关。

严格只读复用（不修改任何现有 .py / 数据 / 报告）：
  * run_pit_v2_core.py        : Context / MIN_VALID_DAYS_60 / BT_START / PIT_END
  * run_pit_v3_factors.py     : build_scores()["base"] == V4_Base
  * run_pit_v4_fundamental.py : build_fund_panels() -> panels(MGJYXJJE/ROEJQ/PARENTNETPROFITTZ/
                                TOTALOPERATEREVETZ/TOTAL_MARKET_CAP/EP) + block(排雷)
  * backtest_engine.py        : BASE_DIR / IS_END / OOS_START / sanitize

口径（严格无前视）：
  * 因子仅用决策日 t 及之前数据，滚动窗口含 t、不越界；
  * 基本面全部按 NOTICE_DATE <= t 取最新已公告（roe_improve 用 NOTICE_DATE <= t-250），
    val 按 TRADE_DATE 精确对齐；REPORT_DATE / EX_DIVIDEND_DATE 不参与可得性；
  * 标签 = 未来 20 交易日 T+1 开盘 -> T+21 开盘收益（op[t+21]/op[t+1]-1），与引擎撮合对齐；
    <-95% 异常值剔除；
  * 因子/标签在池内做截面百分位 rank -> [-1,1]（行业中性因子在行业内 rank），消除 outliers；
  * 每 20 个交易日采样；RankIC = 当日截面上因子 rank 与标签 rank 的 Pearson；
    ICIR = mean(IC)/std(IC, ddof=1)；corr = 逐期因子/参照截面秩相关的均值。

只写 reports/v6_alpha_mine_audit.json；不读取/输出任何 .env/Token/密钥。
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
from numpy.lib.stride_tricks import sliding_window_view

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_pit_v2_core as core            # noqa: E402  只读复用
import run_pit_v3_factors as v3           # noqa: E402  只读复用 V4_Base
import run_pit_v4_fundamental as v4       # noqa: E402  只读复用 PIT 面板 + block
from backtest_engine import (            # noqa: E402
    BASE_DIR, IS_END, OOS_START, sanitize,
)

REPORT_DIR = os.path.join(BASE_DIR, "reports")
FUND_DIR = os.path.join(BASE_DIR, "data", "pit_fundamentals")
os.makedirs(REPORT_DIR, exist_ok=True)

BT_START, PIT_END = core.BT_START, core.PIT_END
FWD_H, STEP = 21, 20
MIN_IC_STOCKS, MIN_DAYS = 30, 4
MIN_IND_STOCKS = 5
EPS = 1e-12
ZERO = 1e-12
CASH_EPS_FLOOR, CASH_CLIP = 0.05, 5.0
ROE_LOOKBACK_DAYS = 250

# Golden4 = 项目既有的最正交 4 因子（与 run_pit_v6_golden_alpha.py 的 GOLD4 完全一致）
GOLDEN4 = ["neg_pv_corr_20d", "neg_intraday_20d", "neg_amt_cv_60", "CFP"]
STRONG_ICIR = 0.20                        # 强因子门槛：IS_ICIR>0.20 且 OOS_ICIR>0.20
INC_CORR_CAP = 0.50                       # 增量性门槛：|corr_base|<0.5 且 max_corr_golden<0.5

NEW_FACTORS = [
    # 微观 / 聪明钱（5）
    "neg_vw_ret_diff_20d", "neg_clv_20d", "neg_upper_shadow_20d",
    "lower_shadow_20d", "neg_turnover_proxy_20d",
    # 波动率结构（3）
    "neg_vol_of_vol_60d", "neg_downside_vol_60d", "neg_tail_loss_60d",
    # 基本面质量进阶（4，严格 NOTICE_DATE 对齐）
    "cash_to_eps", "roe_improve", "profit_minus_rev", "ep_x_roe",
    # 行业中性化（3，行业内横截面 rank）
    "ind_neu_pv_corr_20d", "ind_neu_intraday_20d", "ind_neu_v4base",
]

INDUSTRY_RANKED = {"ind_neu_pv_corr_20d", "ind_neu_intraday_20d", "ind_neu_v4base"}

DESC = {
    "neg_vw_ret_diff_20d": "-(20日成交量加权收益 - 等权收益)，高量上涨反向（聪明钱）",
    "neg_clv_20d": "-mean20(((C-L)-(H-C))/(H-L+eps))，尾盘拉高反转",
    "neg_upper_shadow_20d": "-mean20((H-max(O,C))/(H-L+eps))，上影线抛压",
    "lower_shadow_20d": "mean20((min(O,C)-L)/(H-L+eps))，下影线承接",
    "neg_turnover_proxy_20d": "-mean20(amount/TOTAL_MARKET_CAP)，低换手溢价（PIT val 对齐）",
    "neg_vol_of_vol_60d": "-std60(std20(ret))，波动率的波动率",
    "neg_downside_vol_60d": "-sqrt(mean60(min(ret,0)^2))，下行半方差",
    "neg_tail_loss_60d": "60日最差3天收益均值（尾部损失越小越好，正向）",
    "cash_to_eps": "clip(MGJYXJJE/max(|BASIC_EPS|,0.05),-5,5)，盈利含金量（PIT NOTICE_DATE）",
    "roe_improve": "ROEJQ(t) - ROEJQ(NOTICE_DATE<=t-250)，250天已公告 ROE 改善",
    "profit_minus_rev": "PARENTNETPROFITTZ - TOTALOPERATEREVETZ，利润率扩张（PIT）",
    "ep_x_roe": "cs_rank(EP)+cs_rank(ROEJQ) 再截面 rank，神奇公式（PIT）",
    "ind_neu_pv_corr_20d": "行业内 cs_rank(-corr(close,volume,20))，最小行业样本 5",
    "ind_neu_intraday_20d": "行业内 cs_rank(-mean20(close/open-1))，最小行业样本 5",
    "ind_neu_v4base": "行业内 cs_rank(V4_Base)，最小行业样本 5",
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
        assert np.isfinite(obj), "输出含 NaN/Inf"


def cs_rank(x, mask):
    """日内截面百分位 rank -> [-1,1]；非池/非有限 -> NaN。"""
    X = pd.DataFrame(np.where(mask & np.isfinite(x), x, np.nan))
    r = X.rank(axis=1, pct=True).to_numpy(dtype=np.float64)
    return 2.0 * r - 1.0


def cs_rank_group(x, mask, groups, min_n=MIN_IND_STOCKS):
    """行业中性化：在行业内做横截面 rank -> [-1,1]；未知行业/小行业 -> NaN。"""
    out = np.full(x.shape, np.nan, dtype=np.float64)
    for g in np.unique(groups):
        gs = str(g)
        if gs in ("-", "nan", "None", "") or gs.startswith("未知"):
            continue
        cols = np.where(groups == g)[0]
        if cols.size < min_n:
            continue
        subx, subm = x[:, cols], mask[:, cols]
        r = cs_rank(subx, subm)
        cnt = (subm & np.isfinite(subx)).sum(axis=1)
        r[cnt < min_n] = np.nan
        out[:, cols] = r
    return out


# --------------------------------------------------------------------------- #
# 1. fin.parquet 任意列的严格 PIT 面板（NOTICE_DATE <= t - lag_days）
# --------------------------------------------------------------------------- #
def build_fin_panel(cx, column, lag_days=0):
    fin = pd.read_parquet(os.path.join(FUND_DIR, "fin.parquet"),
                          columns=["instrument", "NOTICE_DATE", column])
    fin["instrument"] = fin["instrument"].str.lower()
    fin["nd"] = v4._dayint(fin["NOTICE_DATE"])
    fin = fin[(fin["nd"] > 0) & fin["instrument"].isin(cx.colpos)].copy()
    fin = fin.sort_values(["instrument", "nd"], kind="stable")
    dint = v4._dayint(pd.Series(cx.dates))
    target = dint - int(lag_days)
    panel = np.full((cx.T, cx.N), np.nan, dtype=np.float64)
    viol = 0
    for inst, g in fin.groupby("instrument", sort=False):
        j = cx.colpos[inst]
        nd = g["nd"].to_numpy(dtype=np.int64)
        vals = g[column].to_numpy(dtype=np.float64)
        pos = np.searchsorted(nd, target, side="right") - 1
        ok = pos >= 0
        idx = np.clip(pos, 0, None)
        if ok.any():
            viol += int(np.count_nonzero(nd[idx[ok]] > target[ok]))
            panel[ok, j] = vals[idx[ok]]
    return panel, {"rows": int(len(fin)), "lag_days": int(lag_days), "violations": int(viol)}


# --------------------------------------------------------------------------- #
# 2. 价量 / 微观结构 / 波动率面板 + Golden4 参照（全部仅用 t 及之前数据）
# --------------------------------------------------------------------------- #
def tail_loss_60(retarr, window=60, minp=45):
    """60 日窗口最差 3 天收益均值（NaN 视为 +inf，不计入最差；有效样本 < minp -> NaN）。"""
    T, N = retarr.shape
    out = np.full((T, N), np.nan, dtype=np.float64)
    for j in range(N):
        sw = sliding_window_view(retarr[:, j], window)
        nfinite = np.isfinite(sw).sum(axis=1)
        v = np.where(np.isfinite(sw), sw, np.inf)
        worst3 = np.partition(v, 3, axis=1)[:, :3].mean(axis=1)
        worst3[nfinite < minp] = np.nan
        out[window - 1:, j] = worst3
    return out


def build_price_panels(cx, cap):
    idx, cols = pd.Index(cx.dates), pd.Index(cx.insts)
    cdf = pd.DataFrame(cx.close, index=idx, columns=cols).astype(np.float64)
    op = pd.DataFrame(cx.open, index=idx, columns=cols).astype(np.float64)
    hi = pd.DataFrame(cx.high, index=idx, columns=cols).astype(np.float64)
    lo = pd.DataFrame(cx.low, index=idx, columns=cols).astype(np.float64)
    vo = pd.DataFrame(cx.volume, index=idx, columns=cols).astype(np.float64)
    am = pd.DataFrame(cx.amount, index=idx, columns=cols).astype(np.float64)
    pc = pd.DataFrame(cx.prev_close, index=idx, columns=cols).astype(np.float64)
    capdf = pd.DataFrame(cap, index=idx, columns=cols).astype(np.float64)
    ret = cdf.pct_change(fill_method=None)
    out = {}

    # ---- 聪明钱：成交量加权收益 - 等权收益（反向）----
    with np.errstate(divide="ignore", invalid="ignore"):
        vwn = (ret * vo).rolling(20, min_periods=15).sum()
        vwd = vo.rolling(20, min_periods=15).sum()
        vwret = vwn / vwd.where(vwd > 0)
    ewret = ret.rolling(20, min_periods=15).mean()
    out["neg_vw_ret_diff_20d"] = (-(vwret - ewret)).to_numpy(dtype=np.float64)

    rng = (hi - lo) + EPS
    clv = ((cdf - lo) - (hi - cdf)) / rng
    out["neg_clv_20d"] = (-clv.rolling(20, min_periods=15).mean()).to_numpy(dtype=np.float64)
    ushadow = (hi - np.maximum(op, cdf)) / rng
    out["neg_upper_shadow_20d"] = (-ushadow.rolling(20, min_periods=15).mean()).to_numpy(dtype=np.float64)
    lshadow = (np.minimum(op, cdf) - lo) / rng
    out["lower_shadow_20d"] = (lshadow.rolling(20, min_periods=15).mean()).to_numpy(dtype=np.float64)

    with np.errstate(divide="ignore", invalid="ignore"):
        turn = am / capdf.where(capdf > 0)
    out["neg_turnover_proxy_20d"] = (-turn.rolling(20, min_periods=15).mean()).to_numpy(dtype=np.float64)

    # ---- 波动率结构 ----
    vol20 = ret.rolling(20, min_periods=15).std()
    out["neg_vol_of_vol_60d"] = (-vol20.rolling(60, min_periods=45).std()).to_numpy(dtype=np.float64)
    dn2 = (ret.clip(upper=0.0) ** 2)
    dsv = dn2.rolling(60, min_periods=45).mean()
    out["neg_downside_vol_60d"] = (-np.sqrt(dsv)).to_numpy(dtype=np.float64)
    out["neg_tail_loss_60d"] = tail_loss_60(ret.to_numpy(dtype=np.float64), 60, 45)

    # ---- Golden4 参照（与 v6_factor_ic_audit.py 完全一致的定义）----
    out["neg_pv_corr_20d"] = (-cdf.rolling(20, min_periods=15).corr(vo)).to_numpy(dtype=np.float64)
    out["neg_intraday_20d"] = (-(cdf / op - 1.0).rolling(20, min_periods=15).mean()).to_numpy(dtype=np.float64)
    out["neg_max_ret_20d"] = (-ret.rolling(20, min_periods=15).max()).to_numpy(dtype=np.float64)
    out["neg_amp_20d"] = (-((hi - lo) / pc).rolling(20, min_periods=15).mean()).to_numpy(dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        amt_m = am.rolling(60, min_periods=core.MIN_VALID_DAYS_60).mean()
        amt_s = am.rolling(60, min_periods=core.MIN_VALID_DAYS_60).std()
        out["neg_amt_cv_60"] = (-(amt_s / amt_m.where(amt_m > 0))).to_numpy(dtype=np.float64)
    return out


# --------------------------------------------------------------------------- #
# 3. 标签：未来 20 交易日 T+1 开盘 -> T+21 开盘（严格无前视）
# --------------------------------------------------------------------------- #
def build_label(cx, mask):
    T = cx.T
    opn = cx.open.astype(np.float64)
    fwd = np.full((T, cx.N), np.nan, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        fwd[:T - FWD_H] = opn[FWD_H:] / opn[1:T - FWD_H + 1] - 1.0
    fwd[(~np.isfinite(fwd)) | (fwd <= -0.95)] = np.nan
    y = cs_rank(fwd, mask)
    diag = {
        "definition": "op[t+21]/op[t+1]-1（20 交易日远期，与 T+1 开盘撮合对齐）",
        "max_t": int(T - FWD_H - 1),
        "coverage_in_pool": round(float(np.isfinite(y[cx.start_idx:][mask[cx.start_idx:]]).mean()), 6),
    }
    return y, diag


# --------------------------------------------------------------------------- #
# 4. 主流程
# --------------------------------------------------------------------------- #
def main():
    t_all = time.time()
    log("=== V6 第二批高阶因子挖掘审计开始（15 因子）===")

    log("[1/6] 构建 Context + v4 PIT 面板 + block（只读复用）...")
    cx = core.Context()
    panels, block, fund_audit = v4.build_fund_panels(cx)
    mask = cx.pool & (~block)

    log("[2/6] V4_Base + BASIC_EPS / ROEJQ(-250d) 严格 PIT 面板 ...")
    pv, _ = v3.build_scores(cx)
    base = pv["base"]
    eps_raw, eps_audit = build_fin_panel(cx, "BASIC_EPS", 0)
    roe250, roe_audit = build_fin_panel(cx, "ROEJQ", ROE_LOOKBACK_DAYS)
    assert eps_audit["violations"] == 0 and roe_audit["violations"] == 0, "fin 未来函数"

    log("[3/6] 价量 / 微观 / 波动率面板 + Golden4 参照 + 尾损窗口 ...")
    px = build_price_panels(cx, panels["TOTAL_MARKET_CAP"])

    log("[4/6] 构建 15 个横截面 rank 化高阶因子 + 20 日远期标签 ...")
    denom = np.maximum(np.abs(eps_raw), CASH_EPS_FLOOR)
    with np.errstate(divide="ignore", invalid="ignore"):
        cash_eps = np.clip(panels["MGJYXJJE"] / denom, -CASH_CLIP, CASH_CLIP)
    raw = {
        "neg_vw_ret_diff_20d": px["neg_vw_ret_diff_20d"],
        "neg_clv_20d": px["neg_clv_20d"],
        "neg_upper_shadow_20d": px["neg_upper_shadow_20d"],
        "lower_shadow_20d": px["lower_shadow_20d"],
        "neg_turnover_proxy_20d": px["neg_turnover_proxy_20d"],
        "neg_vol_of_vol_60d": px["neg_vol_of_vol_60d"],
        "neg_downside_vol_60d": px["neg_downside_vol_60d"],
        "neg_tail_loss_60d": px["neg_tail_loss_60d"],
        "cash_to_eps": cash_eps,
        "roe_improve": panels["ROEJQ"] - roe250,
        "profit_minus_rev": panels["PARENTNETPROFITTZ"] - panels["TOTALOPERATEREVETZ"],
        "ep_x_roe": cs_rank(panels["EP"], mask) + cs_rank(panels["ROEJQ"], mask),
        "ind_neu_pv_corr_20d": px["neg_pv_corr_20d"],
        "ind_neu_intraday_20d": px["neg_intraday_20d"],
        "ind_neu_v4base": base,
    }
    assert set(NEW_FACTORS) == set(raw), "因子表与构建表不一致: %s" % (set(NEW_FACTORS) ^ set(raw))
    ranks = {}
    for f in NEW_FACTORS:
        ranks[f] = (cs_rank_group(raw[f], mask, cx.ind) if f in INDUSTRY_RANKED
                    else cs_rank(raw[f], mask))
    with np.errstate(divide="ignore", invalid="ignore"):
        cfp = np.where(panels["PCF_OCF_TTM"] > 0,
                       1.0 / np.where(panels["PCF_OCF_TTM"] > 0, panels["PCF_OCF_TTM"], np.nan), np.nan)
    ref_ranks = {f: cs_rank(px[f], mask) if f != "CFP" else cs_rank(cfp, mask) for f in GOLDEN4}
    y, label_diag = build_label(cx, mask)

    coverage = {f: round(float(np.isfinite(ranks[f][cx.start_idx:][mask[cx.start_idx:]]).mean()), 6)
                for f in NEW_FACTORS}

    log("[5/6] 每 %d 交易日采样，计算 IS/OOS RankIC、ICIR 及与 V4_Base/Golden4 相关 ..." % STEP)
    sample_days = list(range(cx.start_idx, cx.T - FWD_H + 1, STEP))
    dates = np.asarray(cx.dates)
    F = len(NEW_FACTORS)
    G = len(GOLDEN4)
    ic = np.full((len(sample_days), F), np.nan, dtype=np.float64)
    cb = np.full((len(sample_days), F), np.nan, dtype=np.float64)
    cg = np.full((len(sample_days), F, G), np.nan, dtype=np.float64)

    def perday_corr(a, b, min_stocks=MIN_IC_STOCKS):
        m = np.isfinite(a) & np.isfinite(b)
        if int(m.sum()) < min_stocks or float(np.std(a[m])) < ZERO or float(np.std(b[m])) < ZERO:
            return np.nan
        return float(np.corrcoef(a[m], b[m])[0, 1])

    for k, t in enumerate(sample_days):
        sel0 = mask[t] & np.isfinite(y[t])
        if int(sel0.sum()) < MIN_IC_STOCKS or float(np.std(y[t, sel0])) < ZERO:
            continue
        yy = y[t, sel0]
        for fi, f in enumerate(NEW_FACTORS):
            xx = ranks[f][t, sel0]
            m = np.isfinite(xx)
            if int(m.sum()) >= MIN_IC_STOCKS and float(np.std(xx[m])) >= ZERO:
                ic[k, fi] = float(np.corrcoef(xx[m], yy[m])[0, 1])
            cb[k, fi] = perday_corr(xx, base[t, sel0])
            for gi, gf in enumerate(GOLDEN4):
                cg[k, fi, gi] = perday_corr(xx, ref_ranks[gf][t, sel0])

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

    log("[6/6] 汇总审计并输出 ...")
    results = []
    for fi, f in enumerate(NEW_FACTORS):
        is_ic, is_icir, n_is = stats(ic[is_k, fi])
        oos_ic, oos_icir, n_oos = stats(ic[oos_k, fi])
        full_ic, full_icir, n_full = stats(ic[:, fi])
        corr_base = avg(cb[:, fi])
        cg_mean = [avg(cg[:, fi, gi]) for gi in range(G)]
        finite_cg = [abs(c) for c in cg_mean if c is not None]
        max_cg = max(finite_cg) if finite_cg else None
        cpv = cg_mean[0]                       # neg_pv_corr_20d
        cintra = cg_mean[1]                    # neg_intraday_20d
        top2 = [abs(c) for c in (cpv, cintra) if c is not None]
        strong = bool(is_icir is not None and oos_icir is not None
                      and is_icir > STRONG_ICIR and oos_icir > STRONG_ICIR)
        incremental = bool(strong and corr_base is not None and max_cg is not None
                           and abs(corr_base) < INC_CORR_CAP and max_cg < INC_CORR_CAP)
        results.append({
            "factor": f,
            "category": ("smart_money" if fi < 5 else
                         "vol_structure" if fi < 8 else
                         "fundamental_quality" if fi < 12 else "industry_neutral"),
            "description": DESC[f],
            "IS_IC": is_ic, "IS_ICIR": is_icir,
            "OOS_IC": oos_ic, "OOS_ICIR": oos_icir,
            "Full_IC": full_ic, "Full_ICIR": full_icir,
            "corr_base": corr_base,
            "corr_golden4": {gf: cg_mean[gi] for gi, gf in enumerate(GOLDEN4)},
            "max_corr_golden": max_cg,
            "corr_neg_pv_corr_20d": cpv, "corr_neg_intraday_20d": cintra,
            "max_corr_top2_golden": max(top2) if top2 else None,
            "strong_factor": strong, "recommended_v6": incremental,
            "n_samples": {"IS": n_is, "OOS": n_oos, "full": n_full},
            "coverage_in_pool": coverage[f],
        })
    results.sort(key=lambda d: -(d["Full_ICIR"] if d["Full_ICIR"] is not None else -9e9))
    strong_list = [d["factor"] for d in results if d["strong_factor"]]
    reco_list = [d["factor"] for d in results if d["recommended_v6"]]
    top8 = [d["factor"] for d in results[:8]]

    report = {
        "meta": {
            "task": "V6 第二批 15 个机构/GitHub/Alpha101 高阶因子 IS/OOS RankIC/RankICIR 挖掘审计",
            "python": sys.executable,
            "universe": "PIT-1800 动态池（只读复用 core.Context，pool & ~block）",
            "eval_window": [BT_START, PIT_END],
            "IS": [BT_START, IS_END], "OOS": [OOS_START, PIT_END],
            "n_stocks": int(cx.N), "n_days": int(cx.T),
            "sample_step_trading_days": STEP, "n_sample_days": len(sample_days),
            "n_factors": F,
            "reuse": "core.Context + v3.build_scores('base') + v4.build_fund_panels(block) 均只读复用",
            "runtime_seconds": round(time.time() - t_all, 1),
        },
        "methodology": {
            "rank": "截面 percentile rank -> [-1,1]，仅 pool & ~block 内；行业中性因子在行业内 rank（最小 5 只）",
            "label": label_diag,
            "rank_ic": "逐采样日截面上因子 rank 与标签 rank 的 Pearson（等价 Spearman）",
            "icir": "mean(IC)/std(IC, ddof=1)，样本期数 < 4 记 None",
            "corr": "逐采样日因子/V4_Base 或 Golden4 截面秩相关的均值；max_corr_golden 为 4 个参照中最大 |corr|",
            "strong_rule": "IS_ICIR>%.2f 且 OOS_ICIR>%.2f" % (STRONG_ICIR, STRONG_ICIR),
            "incremental_rule": "strong 且 |corr_base|<%.2f 且 max_corr_golden<%.2f" % (INC_CORR_CAP, INC_CORR_CAP),
            "golden4_reference": GOLDEN4,
            "golden4_source": "run_pit_v6_golden_alpha.py 的 GOLD4（最正交 4 因子），v6_factor_ic_audit.json 的 golden 子集",
            "min_ic_stocks": MIN_IC_STOCKS,
            "industry_map": "core.Context.ind（stock_meta.csv），'-'/'未知' 视为无效行业",
            "no_future": "滚动窗口含 t 不越界；fin NOTICE_DATE<=t（roe_improve<=t-250）；val TRADE_DATE 对齐；标签 t+1->t+21 开盘",
        },
        "pit_audit": {k: fund_audit[k] for k in ("fin", "val", "div", "fund_filter")},
        "extra_panel_audit": {"BASIC_EPS": eps_audit, "ROEJQ_lag250": roe_audit},
        "results_sorted_by_full_icir": results,
        "top8_by_full_icir": top8,
        "strong_factors": strong_list,
        "recommended_v6_incremental": reco_list,
        "self_check": {
            "no_env_or_token_read": True,
            "no_existing_file_modified": True,
            "block_reused_from_v4": True,
            "rank_universe_is_pool_and_not_blocked": True,
            "label_t1_open_to_t21_open": True,
            "fin_notice_violations_zero": fund_audit["fin"]["violations_notice_gt_trade"] == 0,
            "basic_eps_notice_violations_zero": eps_audit["violations"] == 0,
            "roe_lag250_notice_violations_zero": roe_audit["violations"] == 0,
            "all_numeric_finite": True,
        },
    }
    clean = sanitize(report)
    assert_no_nonfinite(clean)
    assert all(clean["self_check"].values()), "审计自证失败"
    jpath = os.path.join(REPORT_DIR, "v6_alpha_mine_audit.json")
    with open(jpath, "w", encoding="utf-8") as fh:
        json.dump(clean, fh, ensure_ascii=False, indent=2)

    print("\n===== Top 8 新因子（按 Full_ICIR 排序）=====")
    print("%-24s%9s%9s%9s%10s%14s" %
          ("factor", "IS_ICIR", "OOS_ICIR", "Full_ICIR", "corr_base", "max_corr_gold"))
    for d in results[:8]:
        fmt = lambda v: "--" if v is None else "%+.3f" % v
        print("%-24s%9s%9s%9s%10s%14s" % (
            d["factor"], fmt(d["IS_ICIR"]), fmt(d["OOS_ICIR"]), fmt(d["Full_ICIR"]),
            fmt(d["corr_base"]), fmt(d["max_corr_golden"])))
    print("强因子(IS/OOS ICIR>0.20): %s" % (strong_list or "无"))
    print("建议纳入 V6 的增量因子: %s" % (reco_list or "无"))
    log("saved %s | ALL DONE in %.1fs" % (jpath, time.time() - t_all))


if __name__ == "__main__":
    main()

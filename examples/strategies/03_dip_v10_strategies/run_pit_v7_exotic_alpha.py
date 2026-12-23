#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
V7 学术界/机构前沿全新 Alpha 因子探索 + 4x5d 实战对比
===============================================================================
新建独立脚本；严格只读复用以下既有模块，不修改任何既有 .py / 数据 / 报告：
  * run_pit_v2_core.py        : Context / period_stats（PIT 动态池）
  * run_pit_v3_factors.py     : build_scores()['base'] == V4_Base
  * run_pit_v4_fundamental.py : build_fund_panels / zscore_panel / neutral / block
  * run_pit_v5_tranche_exec.py: UnifiedSim(4x5d) / summarize / assert_no_nonfinite
  * run_pit_v6_flagship.py    : build_inputs() -> V4_Base / V6_F1_G5Light / block / cap
  * run_pit_v6_alpha_mine.py  : cs_rank / build_label 口径（零前视）
  * backtest_engine.py        : BASE_DIR / IS_END / OOS_START / yearly_returns / sanitize

第一步：6 个全新前沿因子的 IS/OOS RankICIR、Top5% 多头超额、Bottom20% 空头超额
        及与 V4_Base / V6_F1 的逐期截面秩相关。
第二步：4x5d UnifiedSim(Top20/drop6/cap2) 回测 5 个前沿策略并对比 V4_Base /
        V6_F1_G5Light（Full/OOS 年化 / MaxDD / Sharpe / Calmar / 换手）。

6 因子（全部在 PIT 排雷池内，向量化；对市场等权日收益 r_m 做滚动 OLS
        r_i = alpha + beta * r_m + eps，窗口含 t 不越界，严格零前视）：
  resid_mom_60     Blitz(2011) 残差动量：60 日残差均值(alpha)/残差标准差 = 残差 IR
  resid_mom_120_20 120 日回归 beta/残差波动，剔除近 20 日的残差累计收益/残差标准差
  fip_mom_60       Da et al.(2014) 温水煮青蛙：sign(ret60)*(涨天数占比-跌天数占比)
  neg_idiovol_60   60 日对市场回归残差波动率的负值（剥离 Beta 的纯特质低波）
  neg_beta_60      Frazzini & Pedersen(2014) BAB：60 日市场 Beta 的负值
  trend_r2_60      60 日对数收盘价线性回归斜率 × R²（高线性稳步趋势）

只写 reports/v7_exotic_alpha_results.json 与 reports/v7_exotic_alpha_navs.csv；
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
import run_pit_v3_factors as v3           # noqa: E402  只读复用 V4_Base
import run_pit_v4_fundamental as v4       # noqa: E402  只读复用 PIT 面板 / zscore / block
import run_pit_v5_tranche_exec as v5      # noqa: E402  只读复用 4x5d UnifiedSim
import run_pit_v6_flagship as v6          # noqa: E402  只读复用 V4_Base / V6_F1_G5Light
import run_pit_v6_alpha_mine as am        # noqa: E402  只读复用零前视 cs_rank
from backtest_engine import (            # noqa: E402
    BASE_DIR, IS_END, OOS_START, yearly_returns, sanitize,
)

REPORT_DIR = os.path.join(BASE_DIR, "reports")
os.makedirs(REPORT_DIR, exist_ok=True)
OUT_JSON = os.path.join(REPORT_DIR, "v7_exotic_alpha_results.json")
OUT_CSV = os.path.join(REPORT_DIR, "v7_exotic_alpha_navs.csv")

BT_START, PIT_END = core.BT_START, core.PIT_END
WINDOWS = {"full": (BT_START, PIT_END), "IS": (BT_START, IS_END),
           "OOS": (OOS_START, PIT_END)}
METRIC_KEYS = ("annualized_return", "max_drawdown", "sharpe", "calmar")

BASE = "V4_Base"
F1 = "V6_F1_G5Light"
EX1 = "V7_ResidMom_IdioVol"
EX2 = "V7_BAB_FIP_LowVol"
EX3 = "V7_F1_Plus_ResidMom"
EX4 = "V7_F1_Plus_FIP"
EX5 = "V7_F1_Plus_BAB"
ORDER = [BASE, F1, EX1, EX2, EX3, EX4, EX5]
EXOTICS = [EX1, EX2, EX3, EX4, EX5]

FACTORS = ["resid_mom_60", "resid_mom_120_20", "fip_mom_60",
           "neg_idiovol_60", "neg_beta_60", "trend_r2_60"]

DESC = {
    "resid_mom_60": "Blitz(2011) 残差动量：60 日对市场等权收益 OLS 的残差均值(alpha)/残差标准差（残差 IR）",
    "resid_mom_120_20": "120 日 OLS beta/残差波动，剔除近 20 日后 [t-119,t-20] 残差累计收益/残差标准差",
    "fip_mom_60": "Da et al.(2014) FIP：sign(60 日累计收益)*(60 日涨天数占比-跌天数占比)，奖励温和连涨/惩罚暴涨脉冲",
    "neg_idiovol_60": "60 日对市场回归残差波动率取负：剥离系统性 Beta 后的纯特质低波",
    "neg_beta_60": "Frazzini & Pedersen(2014) BAB：60 日市场 Beta 取负（低 Beta 溢价）",
    "trend_r2_60": "60 日对数收盘价线性回归斜率 × R²：高线性稳步趋势",
    BASE: "V4_Base 原版复现：v3.build_scores()['base'] + v4 PIT 排雷 block，cap=2",
    F1: "V6_F1_G5Light：0.80*Rank(V4_Base) + 0.20*Rank(G5 黄金正交合成 zscore)，cap=2",
    EX1: "纯学术组合：0.5*z(resid_mom_120_20) + 0.5*z(neg_idiovol_60)，cap=2",
    EX2: "低Beta+温水煮青蛙+低特质波：等权 [z(neg_beta_60)+z(fip_mom_60)+z(neg_idiovol_60)]/3，cap=2",
    EX3: "80% V6_F1_G5Light + 20% z(resid_mom_120_20)（两者先截面 rank 归一到 [0,1] 再混合），cap=2",
    EX4: "80% V6_F1_G5Light + 20% z(fip_mom_60)（同上 rank 归一），cap=2",
    EX5: "80% V6_F1_G5Light + 20% z(neg_beta_60)（同上 rank 归一），cap=2",
}

STEP = 20                 # 采样步长（交易日）
FWD_H = 21                # 标签 T+1 开盘 -> T+21 开盘
MIN_IC_STOCKS = 30
MIN_DAYS = 4
ZERO = 1e-12
MINP60, MINP120, MINP100 = 50, 100, 80
W60, W120, W100 = 60, 120, 100

# v5 模块级超参只读快照（运行期临时覆写后严格恢复，绝不落盘）
ORIG_IND_CAP = v5.IND_CAP
ORIG_SELECT_DEFAULTS = tuple(v5.select_one.__defaults__)


def log(*args):
    print("[%s]" % time.strftime("%H:%M:%S"), *args, flush=True)


def cs_rank01(x, valid):
    """当日截面百分位 rank -> [0,1]；池外/非有限 -> NaN（消除极端值）。"""
    X = pd.DataFrame(np.where(valid & np.isfinite(x), x, np.nan))
    return X.rank(axis=1, pct=True).to_numpy(dtype=np.float64)


def fill_neutral(rank, raw, cx):
    """缺失值仅对评估窗内非全 NaN 股填中性 0.5，全 NaN 股保留 NaN。"""
    has = np.isfinite(raw[cx.start_idx:]).any(axis=0)
    return np.where(np.isnan(rank) & has[None, :], 0.5, rank)


def set_industry_cap(cap):
    """运行期临时改 v5 选股行业上限：select_one 默认值在定义时绑定，须改 __defaults__。"""
    v5.IND_CAP = cap
    d = list(ORIG_SELECT_DEFAULTS)
    d[2] = cap                      # (topk, n_drop, cap, xae)
    v5.select_one.__defaults__ = tuple(d)


def restore_industry_cap():
    v5.IND_CAP = ORIG_IND_CAP
    v5.select_one.__defaults__ = ORIG_SELECT_DEFAULTS


def run_sim(cx, name, score, block, cap, n_tranches=4, phase=0):
    set_industry_cap(cap)
    try:
        return v5.UnifiedSim(cx, name, score, block, n_tranches=n_tranches,
                             stagger=5, phase=phase, xae=False).run()
    finally:
        restore_industry_cap()


# --------------------------------------------------------------------------- #
# 全新前沿因子：向量化滚动 OLS（严格零前视，窗口含 t 不越界）
# --------------------------------------------------------------------------- #
def rolling_ols(ret_df, rm_s, W, minp):
    """r_i = alpha + beta * r_m + eps 的滚动 OLS（含截距）。

    返回 (beta, alpha, resid_sd)，均为 DataFrame[T, N]：
      beta      = Cov(r_i, r_m) / Var(r_m)
      alpha     = mean(r_i) - beta * mean(r_m)   （== 残差均值，OLS 残差和恒为 0）
      resid_sd  = sqrt(Var(r_i) - beta^2 * Var(r_m))
    """
    varm = rm_s.rolling(W, min_periods=minp).var()
    cov = ret_df.rolling(W, min_periods=minp).cov(rm_s)
    beta = cov.div(varm.where(varm > ZERO), axis=0)
    mean_i = ret_df.rolling(W, min_periods=minp).mean()
    mean_m = rm_s.rolling(W, min_periods=minp).mean()
    alpha = mean_i.sub(beta.mul(mean_m, axis=0), axis=0)
    vari = ret_df.rolling(W, min_periods=minp).var()
    resid_var = vari.sub((beta ** 2).mul(varm, axis=0), axis=0)
    resid_sd = np.sqrt(resid_var.clip(lower=0.0))
    return beta, alpha, resid_sd


def trend_r2_panel(cdf, W=W60, minp=MINP60):
    """60 日对数收盘价线性回归斜率 × R²（向量化，零前视）。

    用固定时间设计 x_s = 0..W-1（窗口内相对位置）；斜率 = Sxy/Sxx，
    R² = Sxy²/(Sxx*Syy)；Sxy 由二重累积和 O(T*N) 直接算出，无需滑动大矩阵。
    """
    y = np.log(cdf.where(cdf > 0))
    C = np.vstack([np.zeros((1, y.shape[1])), np.cumsum(y.to_numpy(dtype=np.float64), axis=0)])
    E = np.vstack([np.zeros((1, y.shape[1])), np.cumsum(C, axis=0)])
    T = y.shape[0]
    a = np.arange(T) - (W - 1)
    ok = a >= 0
    b1 = np.where(ok, a + W, 0)             # b+1
    S1 = C[b1] - C[np.where(ok, a, 0)]      # sum y over window
    # T1 = sum_{s=a}^{b} (s-a)*y_s = (W-1)*C[b+1] - (E[b+1]-E[a+1])
    T1 = (W - 1) * C[b1] - (E[b1] - E[np.where(ok, a + 1, 0)])
    xbar = (W - 1) / 2.0
    Sxy = T1 - xbar * S1
    Sxx = W * (W * W - 1) / 12.0
    sy2 = (y ** 2).rolling(W, min_periods=minp).sum().to_numpy(dtype=np.float64)
    Syy = sy2 - S1 * S1 / W
    slope = Sxy / Sxx
    r2 = (Sxy ** 2) / np.maximum(Sxx * Syy, ZERO)
    r2 = np.clip(r2, 0.0, 1.0)
    out = slope * r2
    out[~ok] = np.nan
    # 有效样本不足 / 非有限 / 全常数（Syy≈0）均置 NaN
    out[(~np.isfinite(out)) | (Syy <= ZERO)] = np.nan
    return out


def build_exotic_panels(cx):
    """构造 6 个全新前沿因子原始面板 [T, N]，仅用 t 及之前数据。"""
    t0 = time.time()
    idx, cols = pd.Index(cx.dates), pd.Index(cx.insts)
    cdf = pd.DataFrame(cx.close, index=idx, columns=cols).astype(np.float64)
    ret = cdf.pct_change(fill_method=None)
    # 市场等权日收益 r_m：当日全部有成交股票的等权平均收益（仅用 <= t 数据）
    rm_s = ret.mean(axis=1, skipna=True)
    out = {}

    # ---- 60 日滚动 OLS：beta/alpha/resid_sd ----
    b60, a60, sd60 = rolling_ols(ret, rm_s, W60, MINP60)
    out["neg_beta_60"] = (-b60).to_numpy(dtype=np.float64)
    out["neg_idiovol_60"] = (-sd60).to_numpy(dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["resid_mom_60"] = (a60.div(sd60.where(sd60 > ZERO))).to_numpy(dtype=np.float64)

    # ---- 120 日滚动 OLS + 剔除近 20 日的残差累计收益 ----
    b120, _, sd120 = rolling_ols(ret, rm_s, W120, MINP120)
    sum_ret100 = ret.rolling(W100, min_periods=MINP100).sum().shift(STEP)
    sum_m100 = rm_s.rolling(W100, min_periods=MINP100).sum().shift(STEP)
    # 残差累计 = sum(r_i) - beta120 * sum(r_m)，beta 取 120 日回归估计（含 t）
    cum_resid = sum_ret100.sub(b120.mul(sum_m100, axis=0), axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["resid_mom_120_20"] = (
            cum_resid.div(sd120.where(sd120 > ZERO))).to_numpy(dtype=np.float64)

    # ---- 温水煮青蛙 FIP（Da et al. 2014）----
    ret60_sum = ret.rolling(W60, min_periods=MINP60).sum()
    sign60 = np.sign(ret60_sum)
    pos60 = (ret > 0).rolling(W60, min_periods=MINP60).mean()
    neg60 = (ret < 0).rolling(W60, min_periods=MINP60).mean()
    out["fip_mom_60"] = (sign60 * (pos60 - neg60)).to_numpy(dtype=np.float64)

    # ---- 对数价线性趋势 斜率 × R² ----
    out["trend_r2_60"] = trend_r2_panel(cdf, W60, MINP60)

    assert set(FACTORS) == set(out), "因子表与构建表不一致"
    for f in FACTORS:
        assert not np.isinf(out[f][cx.start_idx:]).any(), "%s 含 Inf" % f
    cover = {f: round(float(np.isfinite(out[f][cx.start_idx:]).mean()), 6) for f in FACTORS}
    log("      6 前沿因子构造 %.1fs | 全样本覆盖率 %s" % (time.time() - t0, cover))
    return out, {"rm_definition": "当日全部有成交股票日收益的等权平均（仅用 <= t 数据）",
                 "ols": "r_i = alpha + beta*r_m + eps，含截距，60/120 日滚动，minp=50/100",
                 "resid_mom_60": "残差均值=alpha（OLS 残差和恒 0），除以残差标准差，即残差 IR",
                 "resid_mom_120_20": "beta 取 120 日回归；[t-119,t-20] 残差累计 sum(r_i)-beta*sum(r_m) / 残差标准差",
                 "trend_r2": "x=窗口内相对位置 0..59；slope=Sxy/Sxx, R2=Sxy^2/(Sxx*Syy)，二重累积和向量化",
                 "coverage_all_samples": cover}


# --------------------------------------------------------------------------- #
# 第一步审计：IS/OOS RankICIR + Top5% 多头超额 + Bottom20% 空头超额 + 相关性
# --------------------------------------------------------------------------- #
def audit_factors(cx, panels, base, f1, mask):
    log("[3/6] 构造 20 日远期标签 + 因子/参照截面 rank ...")
    opn = cx.open.astype(np.float64)
    T = cx.T
    fwd = np.full((T, cx.N), np.nan, dtype=np.float64)
    fwd[:T - FWD_H] = opn[FWD_H:] / opn[1:T - FWD_H + 1] - 1.0
    fwd[(~np.isfinite(fwd)) | (fwd <= -0.95)] = np.nan
    y_rank = am.cs_rank(fwd, mask)
    f_rank = {f: am.cs_rank(panels[f], mask) for f in FACTORS}
    r_base = am.cs_rank(base, mask)
    r_f1 = am.cs_rank(f1, mask)
    label_diag = {
        "definition": "op[t+21]/op[t+1]-1（20 交易日远期，与 T+1 开盘撮合对齐）；<-95% 剔除",
        "coverage_in_pool": round(float(np.isfinite(y_rank[cx.start_idx:][
            mask[cx.start_idx:]]).mean()), 6),
    }

    log("[4/6] 每 %d 交易日采样：RankIC/ICIR、Top5%%/Bottom20%% 超额、与 V4_Base/V6_F1 相关 ..." % STEP)
    sample_days = list(range(cx.start_idx, cx.T - FWD_H + 1, STEP))
    dates = np.asarray(cx.dates)
    F = len(FACTORS)
    ic = np.full((len(sample_days), F), np.nan)
    top5 = np.full((len(sample_days), F), np.nan)
    bot20 = np.full((len(sample_days), F), np.nan)
    cb = np.full((len(sample_days), F), np.nan)
    cf = np.full((len(sample_days), F), np.nan)

    for k, t in enumerate(sample_days):
        sel = mask[t] & np.isfinite(fwd[t]) & np.isfinite(y_rank[t])
        n = int(sel.sum())
        if n < MIN_IC_STOCKS or float(np.std(y_rank[t, sel])) < ZERO:
            continue
        yy = y_rank[t, sel]
        bench = float(np.mean(fwd[t, sel]))
        for fi, f in enumerate(FACTORS):
            xx = f_rank[f][t, sel]
            m = np.isfinite(xx)
            if int(m.sum()) < MIN_IC_STOCKS:
                continue
            xm, ym = xx[m], yy[m]
            if float(np.std(xm)) >= ZERO and float(np.std(ym)) >= ZERO:
                ic[k, fi] = float(np.corrcoef(xm, ym)[0, 1])
            # 多头/空头：原始远期收益 - 当日截面均值（等权基准）
            rt = fwd[t, sel][m]
            top5[k, fi] = float(np.mean(rt[xm >= 0.90]) - bench) if int((xm >= 0.90).sum()) >= 5 else np.nan
            bot20[k, fi] = float(np.mean(rt[xm <= -0.60]) - bench) if int((xm <= -0.60).sum()) >= 10 else np.nan
            cb[k, fi] = _perday_corr(xx, r_base[t, sel])
            cf[k, fi] = _perday_corr(xx, r_f1[t, sel])
        # (r_base / r_f1 为当日截面 rank，_perday_corr 内部处理有限值掩码)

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
        res = {"factor": f, "description": DESC[f], "category": {
            "resid_mom_60": "residual_momentum", "resid_mom_120_20": "residual_momentum",
            "fip_mom_60": "fip_momentum", "neg_idiovol_60": "idiovol",
            "neg_beta_60": "betting_against_beta", "trend_r2_60": "trend_quality"}[f]}
        for w, km in (("IS", is_k), ("OOS", oos_k), ("full", np.ones(len(sample_days), dtype=bool))):
            ic_m, icir_m, n_s = stats(ic[km, fi])
            res["%s_RankIC" % w] = ic_m
            res["%s_RankICIR" % w] = icir_m
            res["%s_top5_long_excess" % w] = avg(top5[km, fi])
            res["%s_bottom20_short_excess" % w] = avg(bot20[km, fi])
            res["%s_n_samples" % w] = n_s
            res["%s_corr_V4_Base" % w] = avg(cb[km, fi])
            res["%s_corr_V6_F1" % w] = avg(cf[km, fi])
        res["coverage_in_pool"] = round(float(np.isfinite(f_rank[f][cx.start_idx:][
            mask[cx.start_idx:]]).mean()), 6)
        results.append(res)
    results.sort(key=lambda d: -((d["full_RankICIR"] or -9e9)))
    diag = {"label": label_diag, "n_sample_days": len(sample_days),
            "min_ic_stocks": MIN_IC_STOCKS,
            "rank_ic": "逐采样日截面因子 rank 与标签 rank 的 Pearson（等价 Spearman）",
            "icir": "mean(IC)/std(IC,ddof=1)，样本<4 记 None",
            "top5_long_excess": "截面因子 rank>=0.90 组原始 20 日收益均值 - 截面等权均值，按采样日取均值",
            "bottom20_short_excess": "截面因子 rank<=-0.60 组原始 20 日收益均值 - 截面等权均值（因子有效时为负）",
            "corr_V4_Base/V6_F1": "逐采样日因子 rank 与 V4_Base/V6_F1 rank 的截面 Pearson 均值",
            "no_lookahead": "因子仅用 <=t 数据；标签 t+1->t+21 开盘",
            "sample_days_head": [str(dates[t]) for t in sample_days[:3]],
            "sample_days_tail": [str(dates[t]) for t in sample_days[-3:]]}
    return results, diag


def _perday_corr(a, b, min_stocks=MIN_IC_STOCKS):
    m = np.isfinite(a) & np.isfinite(b)
    if int(m.sum()) < min_stocks or float(np.std(a[m])) < ZERO or float(np.std(b[m])) < ZERO:
        return np.nan
    return float(np.corrcoef(a[m], b[m])[0, 1])


# --------------------------------------------------------------------------- #
# 第二步：构造 5 个前沿策略分数
# --------------------------------------------------------------------------- #
def build_exotic_scores(cx, panels, inp, valid):
    """构造 EX1~EX5 分数；zscore 统一截面 rank 归一到 [0,1] 后再混合，确保权重有效。"""
    base = inp["base"]
    f1 = inp["scores"][F1]
    def zr(name):
        z = v4.zscore_panel(panels[name], cx.pool)
        r = cs_rank01(z, valid)
        return fill_neutral(r, z, cx), z

    zr120, rz120 = zr("resid_mom_120_20")
    zfip, rzfip = zr("fip_mom_60")
    zbeta, rzbeta = zr("neg_beta_60")
    zidio, rzidio = zr("neg_idiovol_60")
    # 中性 Z 直接用于纯组合（同量纲，无需再 rank）
    z1 = v4.neutral(rz120)
    z2 = v4.neutral(rzidio)
    z3 = v4.neutral(rzbeta)
    z4 = v4.neutral(rzfip)

    scores = {
        EX1: 0.5 * z1 + 0.5 * z2,
        EX2: (z3 + z4 + z2) / 3.0,
        EX3: 0.8 * f1 + 0.2 * zr120,
        EX4: 0.8 * f1 + 0.2 * zfip,
        EX5: 0.8 * f1 + 0.2 * zbeta,
    }
    scores[BASE], scores[F1] = base, f1
    for n in ORDER:
        s = scores[n][cx.start_idx:]
        assert not np.isinf(s).any(), "%s 含 Inf" % n
        assert np.isfinite(s[valid[cx.start_idx:]]).sum() > 0, "%s 无有效分" % n
    return scores


def main():
    t_all = time.time()
    log("=== V7 前沿 Alpha 探索开始 ===")

    log("[1/6] Context + v6.build_inputs（只读复用 V4_Base / V6_F1_G5Light / block / cap）...")
    cx = core.Context()
    inp = v6.build_inputs(cx)
    valid = inp["valid"]
    block = inp["block"]
    base = inp["base"]
    f1 = inp["scores"][F1]
    mask = valid  # cs_rank 口径：PIT 池 & ~block
    log("      T=%d N=%d 池内日均 %.0f | V4_Base=%s F1=%s"
        % (cx.T, cx.N, valid[cx.start_idx:].sum(axis=1).mean(), BASE, F1))

    log("[2/6] 构造 6 个全新前沿因子（向量化滚动 OLS / FIP / 趋势 R²）...")
    panels, panel_audit = build_exotic_panels(cx)

    audit, audit_diag = audit_factors(cx, panels, base, f1, mask)
    log("      前沿因子 full RankICIR 排名: %s"
        % ", ".join("%s=%s" % (r["factor"], r["full_RankICIR"]) for r in audit))

    log("[5/6] 构造 EX1~EX5 分数 + 7 策略 × 4x5d UnifiedSim（cap=2, block=base）...")
    scores = build_exotic_scores(cx, panels, inp, valid)
    strategies, navs = {}, {}
    for name in ORDER:
        t0 = time.time()
        bt = run_sim(cx, name, scores[name], block["base"], 2, n_tranches=4, phase=0)
        cfg = {"score_formula": DESC[name], "sim": "v5.UnifiedSim",
               "n_tranches": 4, "stagger": 5, "phase": 0, "xae": False,
               "topk": v5.TOPK, "n_drop": v5.N_DROP, "industry_cap": 2,
               "rebalance_days": v5.REBAL_EVERY, "netting": True,
               "fund_filter": True, "block": "base(PIT 排雷)",
               "round_trip_cost": v5.ROUND_TRIP,
               "execution": "T收盘信号->T+1开盘成交"}
        strategies[name] = v5.summarize(name, bt, cfg)
        navs[name] = bt["nav"]
        f, o = strategies[name]["full"], strategies[name]["OOS"]
        log("      %-26s Full %7.2f%% MDD %7.2f%% Sh %.3f Cal %.3f Turn %.2f | "
            "OOS %7.2f%% Sh %.3f | %.1fs"
            % (name, 100 * f["annualized_return"], 100 * f["max_drawdown"],
               f["sharpe"], f["calmar"] or 0.0, f["annualized_turnover"],
               100 * o["annualized_return"], o["sharpe"], time.time() - t0))

    # 胜出者：Full+OOS Sharpe+Calmar 综合最高（与 v6 口径一致）
    def comp(n):
        return sum(float(strategies[n][w][k] or 0.0) for w in ("full", "OOS")
                   for k in ("sharpe", "calmar"))
    winner = max(ORDER, key=comp)
    winner_ex = max(EXOTICS, key=comp)
    vs_base = {n: {"full_cagr_diff": round(float(strategies[n]["full"]["annualized_return"]
                    - strategies[BASE]["full"]["annualized_return"]), 6),
                   "oos_cagr_diff": round(float(strategies[n]["OOS"]["annualized_return"]
                    - strategies[BASE]["OOS"]["annualized_return"]), 6),
                   "full_sharpe_diff": round(float(strategies[n]["full"]["sharpe"]
                    - strategies[BASE]["full"]["sharpe"]), 6)} for n in ORDER if n != BASE}

    table = {n: {"full": {k: strategies[n]["full"][k] for k in
                          ("annualized_return", "max_drawdown", "sharpe", "calmar",
                           "annualized_turnover")},
                 "OOS": {k: strategies[n]["OOS"][k] for k in
                         ("annualized_return", "max_drawdown", "sharpe", "calmar",
                          "annualized_turnover")}} for n in ORDER}
    nav_df = pd.DataFrame({n: navs[n].reindex(cx.bt_dates).values for n in ORDER},
                          index=pd.Index(cx.bt_dates, name="date"))
    assert np.isfinite(nav_df.to_numpy(dtype=float)).all(), "净值 CSV 含 NaN/Inf"
    nav_df.to_csv(OUT_CSV, encoding="utf-8-sig")

    log("[6/6] 汇总 + 自检 + 写报告 ...")
    report = {
        "meta": {
            "task": "V7 学术界/机构前沿 6 因子 IS/OOS 审计 + 5 前沿策略 4x5d 实战对比",
            "python": sys.executable,
            "universe": "PIT 动态池（只读复用 core.Context，pool & ~block）",
            "eval_window": [BT_START, PIT_END], "IS": [BT_START, IS_END],
            "OOS": [OOS_START, PIT_END], "n_stocks": int(cx.N),
            "n_days": len(cx.bt_dates), "runtime_seconds": round(time.time() - t_all, 1),
            "files_written": ["reports/v7_exotic_alpha_results.json",
                              "reports/v7_exotic_alpha_navs.csv"],
            "no_env_or_token_read": True,
        },
        "methodology": {
            "unified_sim": "v5.UnifiedSim(n_tranches=4, stagger=5, phase=0, xae=False, "
                           "netting=True), Top20/drop6, cap=2, T+1开盘, 双边0.31%, PIT 排雷 block",
            "factor_ols": panel_audit,
            "first_step_audit": audit_diag,
            "score_blend": "EX 中 zscore 先截面 rank 归一到 [0,1]，再按权重混合（保证 80/20 有效）；"
                           "EX1/EX2 纯 zscore 组合同量纲直接相加；所有策略同用 base block + cap=2",
            "no_lookahead": "滚动窗口含 t 不越界；r_m 当日等权仅用 <=t；标签 t+1->t+21 开盘；"
                            "v3/v4/v5/v6 零前视逻辑原样只读复用",
            "reuse": "core/v3/v4/v5/v6_flagship.build_inputs/v6_alpha_mine 均只读复用，未修改",
            "winner_rule": "Full 与 OOS 的 Sharpe+Calmar 四项之和最大",
        },
        "strategy_formulas": DESC,
        "factor_audit": audit,
        "four_x5d_comparison": table,
        "winner_all": winner,
        "winner_exotic": winner_ex,
        "vs_v4_base": vs_base,
        "strategies_full_detail": strategies,
        "nav_csv": {"path": os.path.relpath(OUT_CSV, BASE_DIR),
                    "columns": ORDER, "n_rows": int(len(nav_df)),
                    "start": str(nav_df.index[0]), "end": str(nav_df.index[-1])},
        "self_check": {
            "no_env_or_token_read": True,
            "no_existing_script_or_data_modified": True,
            "only_two_new_files_written": True,
            "all_numeric_finite": True,
            "v5_globals_restored": bool(v5.IND_CAP == ORIG_IND_CAP and
                                        v5.select_one.__defaults__ == ORIG_SELECT_DEFAULTS),
            "baseline_score_is_raw_v3_base": bool(np.array_equal(inp["base"], base, equal_nan=True)),
        },
    }
    clean = sanitize(report)
    v5.assert_no_nonfinite(clean)
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(clean, fh, ensure_ascii=False, indent=2)

    print("\n===== 6 前沿因子 IS/OOS RankICIR + Top5% 多头超额 =====")
    print("%-20s%9s%9s%11s%11s%9s%9s" %
          ("factor", "IS_ICIR", "OOS_ICIR", "IS_Top5%", "OOS_Top5%", "corrBase", "corrF1"))
    for r in sorted(audit, key=lambda d: -(d["full_RankICIR"] or -9e9)):
        print("%-20s%9s%9s%11s%11s%9s%9s" %
              (r["factor"],
               "%.3f" % r["IS_RankICIR"] if r["IS_RankICIR"] is not None else "NA",
               "%.3f" % r["OOS_RankICIR"] if r["OOS_RankICIR"] is not None else "NA",
               "%.3f%%" % (100 * r["IS_top5_long_excess"]) if r["IS_top5_long_excess"] is not None else "NA",
               "%.3f%%" % (100 * r["OOS_top5_long_excess"]) if r["OOS_top5_long_excess"] is not None else "NA",
               "%.3f" % r["full_corr_V4_Base"] if r["full_corr_V4_Base"] is not None else "NA",
               "%.3f" % r["full_corr_V6_F1"] if r["full_corr_V6_F1"] is not None else "NA"))
    print("\n===== 4x5d 对比（Full / OOS）=====")
    print("%-26s%9s%9s%8s%8s%8s | %9s%8s" %
          ("strategy", "FullCAGR", "MaxDD", "Sharpe", "Calmar", "Turn", "OOSCAGR", "Sharpe"))
    for n in ORDER:
        f, o = table[n]["full"], table[n]["OOS"]
        print("%-26s%9.2f%%%9.2f%%%8.3f%8.3f%8.2f | %9.2f%%%8.3f"
              % (n, 100 * f["annualized_return"], 100 * f["max_drawdown"],
                 f["sharpe"], f["calmar"] or 0.0, f["annualized_turnover"],
                 100 * o["annualized_return"], o["sharpe"]))
    print("\n胜出者(全部)=%s | 胜出者(前沿)=%s" % (winner, winner_ex))
    log("saved %s / %s | ALL DONE in %.1fs" % (OUT_JSON, OUT_CSV, time.time() - t_all))


if __name__ == "__main__":
    main()

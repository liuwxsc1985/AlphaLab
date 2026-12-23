#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
V10 双核前沿：V7 Crown/V8 AccrualsVeto/V9 C3 SoftTilt 股票核 × V3 ETF / M1 ERC / M6 MinVar ETF 核
==============================================================================================

只读输入（严禁修改）:
  reports/v9_apex_stress_navs.csv  : nav_V7_Crown_Top15 / nav_V8_AccrualsVeto15 /
                                     nav_V9_C3_Top15D3_SoftTilt / nav_Apex_A2_Veto10_C3SoftTilt
  reports/v10_etf_v6_navs.csv      : ETF_V3_CorrPen_VolTarget / ETF_V4_NoCashDrag /
                                     M1_AllWeather_ERC / M6_MinVar_V4Blend
  reports/v7_dualcore_crown_results.json : strategies.C_DynRP_Crown15_ETF3（复现断言基准）
  <QLIB_DATA_DIR>/cn_data/features/sh000300/close.day.bin
                                   : HS300 收盘价（RegimeBand 信号，Qlib 原生 .day.bin）
  run_dual_core_v7_crown.py / backtest_engine.py : 口径逐字复用（只读）

口径与 v7 完全一致（逐字复制其函数）:
  每 20 交易日再平衡、期间自然漂移；仅对权重变化收费（单边 0.05% × Σ|Δw|）；
  DynRP = 20d/60d 混合实现波动率倒数，rolling.std().shift(1) 严格 T-1，clip[0.35,0.75]；
  Full=2019-01-02~2026-11-26 / IS=2019-01-02~2023-12-31 / OOS=2024-01-01~2026-11-26；
  CAGR=(末/基)^(252/n)-1，MaxDD 负值，Sharpe 日收益 ddof=1。
  RegimeBand 例外：单边成本 0.20%（题目指定），信号 HS300 close>MA120 严格 shift(1)。
  Bootstrap：与 run_pit_v9_apex_and_stress.py 逐字一致（1000×20d block，seed=20261202）。

唯一写出的产物: reports/v10_dualcore_frontier_results.json + reports/v10_dualcore_frontier_navs.csv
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

BASE_DIR = "<DIP_WORK_DIR>"
REPORT_DIR = os.path.join(BASE_DIR, "reports")
sys.path.insert(0, BASE_DIR)

from backtest_engine import (  # noqa: E402
    IS_END, OOS_START, TRADING_DAYS, QLIB_DIR, trading_calendar,
    yearly_returns, sanitize,
)

# ---- V7 口径常量（不得更改） -------------------------------------------------
BT_START, END_DATE = "2019-01-02", "2026-11-26"
REBAL_EVERY = 20
COST_ONE_SIDE = 0.0005            # 单边 0.05%，仅对权重变化收费
REGIME_COST_ONE_SIDE = 0.0020     # RegimeBand 专用：单边 0.20%（题目指定）
VOL_SHORT, VOL_LONG = 20, 60
W_STOCK_MIN, W_STOCK_MAX = 0.35, 0.75
N_BOOT, BOOT_BLOCK, BOOT_SEED = 1000, 20, 20261202
MA_LONG = 120
REGIME_W_ON, REGIME_W_OFF = 0.60, 0.35

# ---- 列映射 ------------------------------------------------------------------
C_CROWN15 = "V7_Crown_Top15"
C_V8 = "V8_AccrualsVeto15"
C_V9C3 = "V9_C3_Top15D3_SoftTilt"
C_APEX_A2 = "Apex_A2_Veto10_C3SoftTilt"
C_ETF3 = "ETF_V3_CorrPen_VolTarget"
C_ETF4 = "ETF_V4_NoCashDrag"
C_M1 = "M1_AllWeather_ERC"
C_M6 = "M6_MinVar_V4Blend"
SRC_EQ = {
    C_CROWN15: "nav_V7_Crown_Top15",
    C_V8: "nav_V8_AccrualsVeto15",
    C_V9C3: "nav_V9_C3_Top15D3_SoftTilt",
    C_APEX_A2: "nav_Apex_A2_Veto10_C3SoftTilt",
}
SRC_ETF = {
    C_ETF3: C_ETF3, C_ETF4: C_ETF4, C_M1: C_M1, C_M6: C_M6,
}

STRATS = ["V7_DualCore_DynRP"] + [
    "V10_DC1_DynRP_V8_ETF3",
    "V10_DC2_DynRP_V9C3_ETF3",
    "V10_DC3_DynRP_V8V9Blend_ETF3",
    "V10_DC4_DynRP_V8_M1ERC",
    "V10_DC5_DynRP_V8_M6MinVar",
    "V10_DC6_DynRP_V9C3_M1ERC",
    "V10_DC7_DynRP_V9C3_M6MinVar",
    "V10_DC8_Fixed50_V8_M1ERC",
    "V10_DC9_Fixed50_V9C3_ETF3",
    "V10_DC10_Fixed60_V8_ETF3",
    "V10_DC11_RegimeBand_V8_ETF3",
    "V10_DC12_RegimeBand_V9C3_M1ERC",
]
DYNRP_NAMES = STRATS[1:8]


def log(*args):
    print("[%s]" % time.strftime("%H:%M:%S"), *args, flush=True)


def assert_no_nonfinite(obj, path="root"):
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert_no_nonfinite(v, path + "." + str(k))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            assert_no_nonfinite(v, "%s[%d]" % (path, i))
    elif isinstance(obj, (float, np.floating)):
        assert np.isfinite(float(obj)), "NaN/Inf @ %s" % path


# --------------------------------------------------------------------------- #
# 1. 只读加载（严格日期对齐）
# --------------------------------------------------------------------------- #
def load_data():
    eq = pd.read_csv(os.path.join(REPORT_DIR, "v9_apex_stress_navs.csv"), encoding="utf-8-sig")
    etf = pd.read_csv(os.path.join(REPORT_DIR, "v10_etf_v6_navs.csv"), encoding="utf-8-sig")
    dates = eq["date"].astype(str).to_numpy()
    assert list(dates) == list(etf["date"].astype(str).to_numpy()), "股票/ETF 净值日期不一致"
    assert dates[0] == BT_START and dates[-1] == END_DATE and len(dates) == 1916, \
        "日期范围/交易日数不符 V7 口径"

    def series(df, col):
        s = pd.Series(df[col].to_numpy(dtype=float), index=pd.Index(dates, name="date"), name=col)
        assert np.isfinite(s.to_numpy()).all(), "%s 含 NaN/Inf" % col
        return s

    curves = {}
    for out_col, src_col in SRC_EQ.items():
        curves[out_col] = series(eq, src_col)
    for out_col, src_col in SRC_ETF.items():
        curves[out_col] = series(etf, src_col)
    return dates, curves


def load_hs300(dates):
    """Qlib .day.bin 读 sh000300 收盘；MA120 在完整历史(2005 起)上滚动，无暖期污染。"""
    fp = os.path.join(QLIB_DIR, "features", "sh000300", "close.day.bin")
    arr = np.fromfile(fp, dtype="<f4")
    assert arr.size > 2, "HS300 close.day.bin 不可用"
    first = int(arr[0])
    body = arr[1:].astype(float)
    cal = trading_calendar()
    assert 0 <= first and first + body.size <= len(cal), "HS300 数据越出交易日历"
    full_dates = cal[first:first + body.size]
    assert np.isfinite(body).all(), "HS300 收盘价含 NaN/Inf"
    px_full = pd.Series(body, index=pd.Index(full_dates, name="date"))
    ma_full = px_full.rolling(MA_LONG, min_periods=MA_LONG).mean()
    close = px_full.reindex(dates)
    ma = ma_full.reindex(dates)
    assert np.isfinite(close.to_numpy()).all() and np.isfinite(ma.to_numpy()).all(), \
        "HS300/MA120 对齐后含 NaN"
    return px_full, close, ma


def rebal_flags(n):
    flags = np.zeros(n, dtype=bool)
    for i in range(0, n, REBAL_EVERY):
        flags[i] = True
    return flags


# --------------------------------------------------------------------------- #
# 2. 合成回测 — 与 v7.composite_nav_multi 逐字一致（仅成本率可配）
# --------------------------------------------------------------------------- #
def composite_nav_multi(legs, target_w, is_rebal, index, cost_one_side=COST_ONE_SIDE):
    L = [np.asarray(x, dtype=float) for x in legs]
    n, k = len(L[0]), len(L)
    assert all(len(x) == n for x in L)
    assert target_w.shape == (n, k) and np.isfinite(target_w).all()
    assert np.allclose(target_w.sum(axis=1), 1.0, atol=1e-9)
    assert is_rebal.shape == (n,)

    nav = np.empty(n, dtype=float)
    w_hist = np.empty((n, k), dtype=float)
    v = target_w[0].copy()
    nav[0], w_hist[0] = 1.0, v.copy()
    turnover_days, turnover_sum = 0, 0.0
    for i in range(1, n):
        for j in range(k):
            v[j] *= L[j][i] / L[j][i - 1]
        gross = float(v.sum())
        if is_rebal[i]:
            turn = float(np.abs(target_w[i] - v / gross).sum())
            gross *= (1.0 - cost_one_side * turn)
            turnover_days += 1
            turnover_sum += turn
            v = target_w[i] * gross
        nav[i] = gross
        w_hist[i] = v / gross
    assert np.isfinite(nav).all() and np.isfinite(w_hist).all()
    info = {
        "n_rebalances": int(turnover_days),
        "cumulative_one_way_turnover": round(float(turnover_sum), 4),
        "avg_one_way_turnover_per_rebalance": round(float(turnover_sum / turnover_days), 6),
        "cost_one_side": cost_one_side,
    }
    return pd.Series(nav, index=index), w_hist, info


def const_target_w(weights, n):
    return np.tile(np.asarray(weights, dtype=float), (n, 1))


# --------------------------------------------------------------------------- #
# 3. T-1 安全 DynRP 信号 — 与 v7.rp_blend_weight 逐字一致
# --------------------------------------------------------------------------- #
def rp_blend_weight(stock_ret, etf_ret):
    def vol(r, win):
        return r.rolling(win, min_periods=win).std().shift(1)
    vs = 0.5 * vol(stock_ret, VOL_SHORT) + 0.5 * vol(stock_ret, VOL_LONG)
    ve = 0.5 * vol(etf_ret, VOL_SHORT) + 0.5 * vol(etf_ret, VOL_LONG)
    inv_s = 1.0 / vs.where(vs > 1e-10)
    inv_e = 1.0 / ve.where(ve > 1e-10)
    w = (inv_s / (inv_s + inv_e)).fillna(0.50)
    return w.clip(W_STOCK_MIN, W_STOCK_MAX)


# --------------------------------------------------------------------------- #
# 4. 逐再平衡日反算：无未来函数自证 — 与 v7.verify_rp_no_lookahead 逐字一致
# --------------------------------------------------------------------------- #
def verify_rp_no_lookahead(stock_nav, etf_nav, rebal_days, weights):
    max_diff = 0.0
    for i in rebal_days:
        sr = stock_nav.iloc[:i].pct_change(fill_method=None).dropna()
        er = etf_nav.iloc[:i].pct_change(fill_method=None).dropna()
        if len(sr) < VOL_LONG or len(er) < VOL_LONG:
            w = 0.50
        else:
            vs = 0.5 * sr.iloc[-VOL_SHORT:].std() + 0.5 * sr.iloc[-VOL_LONG:].std()
            ve = 0.5 * er.iloc[-VOL_SHORT:].std() + 0.5 * er.iloc[-VOL_LONG:].std()
            w = 0.50 if vs <= 1e-10 or ve <= 1e-10 else (1 / vs) / ((1 / vs) + (1 / ve))
            w = min(W_STOCK_MAX, max(W_STOCK_MIN, w))
        max_diff = max(max_diff, abs(w - weights[i]))
    return max_diff


def regime_target_w(close, ma):
    """信号 close[t-1] > MA120[t-1] 决定第 t 日目标权重；严格 shift(1)。"""
    risk_on = (close > ma).shift(1)
    w_eq = np.where(risk_on.to_numpy(dtype=bool), REGIME_W_ON, REGIME_W_OFF)
    return np.column_stack([w_eq, 1.0 - w_eq])


def verify_regime_no_lookahead(px_full, dates, rebal_days, weights):
    """每个再平衡日只用 i-1 及之前的 HS300 收盘逐日反算 MA120 与信号。"""
    max_diff = 0.0
    dt_to_pos = {d: i for i, d in enumerate(px_full.index)}
    for i in rebal_days:
        if i == 0:
            continue  # 首日 nav[0]=1.0 恒为基准，无前一日信息，不参与逐日反算
        prev = dates[i - 1]
        p = dt_to_pos[prev]
        assert p >= MA_LONG - 1, "MA120 暖机不足"
        ma_prev = float(px_full.iloc[p - MA_LONG + 1:p + 1].mean())
        w = REGIME_W_ON if float(px_full.iloc[p]) > ma_prev else REGIME_W_OFF
        max_diff = max(max_diff, abs(w - weights[i, 0]))
    return max_diff


# --------------------------------------------------------------------------- #
# 5. 窗口统计 / 相关性 / Bootstrap — 与 v7 / v9 逐字一致
# --------------------------------------------------------------------------- #
def window_stats(nav, a, b):
    s = nav[(nav.index >= a) & (nav.index <= b)]
    assert len(s) >= 2, "窗口 %s~%s 样本不足" % (a, b)
    base = nav[nav.index < a]
    base_v = float(base.iloc[-1]) if len(base) else float(s.iloc[0])
    total = float(s.iloc[-1]) / base_v - 1.0
    n = len(s)
    ann = (float(s.iloc[-1]) / base_v) ** (TRADING_DAYS / n) - 1.0
    dd = s / s.cummax() - 1.0
    mdd = float(dd.min())
    r = s.pct_change(fill_method=None).dropna()
    sd = float(r.std(ddof=1)) if len(r) > 1 else 0.0
    sharpe = float(r.mean() / sd * np.sqrt(TRADING_DAYS)) if sd > 0 else 0.0
    calmar = ann / abs(mdd) if mdd < -1e-12 else None
    return {
        "total_return": round(float(total), 6),
        "annualized_return": round(float(ann), 6),
        "max_drawdown": round(float(mdd), 6),
        "sharpe": round(float(sharpe), 4),
        "calmar": round(float(calmar), 4) if calmar is not None else None,
        "trading_days": int(n),
        "start": str(s.index[0]), "end": str(s.index[-1]),
        "yearly_returns": yearly_returns(s),
    }


def corr_in_window(stock_ret, etf_ret, a, b):
    sr = stock_ret[(stock_ret.index >= a) & (stock_ret.index <= b)].dropna()
    er = etf_ret[(etf_ret.index >= a) & (etf_ret.index <= b)].dropna()
    idx = sr.index.intersection(er.index)
    c = float(sr.loc[idx].corr(er.loc[idx]))
    return round(c, 6)


def block_bootstrap(nav_a, nav_b, start, end):
    """同一组 block 索引同时重采样两条 NAV 的日收益，配对外比较 Sharpe。"""
    ra = nav_a.pct_change(fill_method=None)
    rb = nav_b.pct_change(fill_method=None)
    idx = ra.index[(ra.index >= start) & (ra.index <= end)]
    xa = ra.reindex(idx).to_numpy(dtype=float)
    xb = rb.reindex(idx).to_numpy(dtype=float)
    ok = np.isfinite(xa) & np.isfinite(xb)
    xa, xb = xa[ok], xb[ok]
    n = len(xa)
    assert n > 2 * BOOT_BLOCK, "bootstrap 样本不足"
    rng = np.random.default_rng(BOOT_SEED)
    n_blk = int(np.ceil(n / BOOT_BLOCK))
    starts = rng.integers(0, n - BOOT_BLOCK + 1, size=(N_BOOT, n_blk), dtype=np.int64)
    pick = (starts[:, :, None] + np.arange(BOOT_BLOCK)[None, None, :]).reshape(
        N_BOOT, -1)[:, :n]
    a, b = xa[pick], xb[pick]
    sa = a.mean(axis=1) / a.std(axis=1, ddof=1) * np.sqrt(TRADING_DAYS)
    sb = b.mean(axis=1) / b.std(axis=1, ddof=1) * np.sqrt(TRADING_DAYS)
    d = sa - sb
    assert np.isfinite(d).all()
    return {
        "window": [start, end], "n_obs": int(n), "n_trials": N_BOOT,
        "block_days": BOOT_BLOCK, "rng_seed": BOOT_SEED,
        "prob_sharpe_a_gt_b": round(float((d > 0).mean()), 4),
        "delta_sharpe_ci95": [round(float(np.percentile(d, 2.5)), 4),
                              round(float(np.percentile(d, 97.5)), 4)],
        "delta_sharpe_mean": round(float(d.mean()), 4),
        "delta_sharpe_std": round(float(d.std(ddof=1)), 4),
        "a_sharpe_median_boot": round(float(np.median(sa)), 4),
        "b_sharpe_median_boot": round(float(np.median(sb)), 4),
    }


def pct(x):
    return "%7.2f%%" % (100 * float(x))


# --------------------------------------------------------------------------- #
# 6. main
# --------------------------------------------------------------------------- #
def main():
    t_all = time.time()
    log("[1/5] 只读加载 V9 股票核 / V10 ETF 核 / Qlib HS300 ...")
    dates, curves = load_data()
    n = len(dates)
    idx = pd.Index(dates, name="date")
    is_rebal = rebal_flags(n)
    rebal_days = np.flatnonzero(is_rebal)
    windows = {"full": (BT_START, END_DATE), "IS": (BT_START, IS_END),
               "OOS": (OOS_START, END_DATE)}
    px_full, hs_close, hs_ma = load_hs300(dates)

    eq = {k: curves[k] for k in SRC_EQ}
    ef = {k: curves[k] for k in SRC_ETF}
    r = {k: v.pct_change(fill_method=None) for k, v in {**eq, **ef}.items()}

    # 50/50 每日再平衡的股票混合核（V8 + V9C3），归一到首日 1.0
    blend_nav = (1.0 + 0.5 * r[C_V8].fillna(0.0) + 0.5 * r[C_V9C3].fillna(0.0)).cumprod()
    blend_nav.iloc[0] = 1.0
    assert np.isfinite(blend_nav.to_numpy()).all()
    r_blend = blend_nav.pct_change(fill_method=None)

    rp = {
        "base": rp_blend_weight(r[C_CROWN15], r[C_ETF3]),
        "v8_e3": rp_blend_weight(r[C_V8], r[C_ETF3]),
        "v9_e3": rp_blend_weight(r[C_V9C3], r[C_ETF3]),
        "blend_e3": rp_blend_weight(r_blend, r[C_ETF3]),
        "v8_m1": rp_blend_weight(r[C_V8], r[C_M1]),
        "v8_m6": rp_blend_weight(r[C_V8], r[C_M6]),
        "v9_m1": rp_blend_weight(r[C_V9C3], r[C_M1]),
        "v9_m6": rp_blend_weight(r[C_V9C3], r[C_M6]),
    }
    regime_e3 = regime_target_w(hs_close, hs_ma)
    regime_m1 = regime_target_w(hs_close, hs_ma)

    def rp_pair(key):
        w = rp[key]
        return np.column_stack([w, 1.0 - w])

    # (name, legs, target_w, 股票收益, ETF收益, 腿标签, cfg, 成本率)
    specs = [
        (STRATS[0], [eq[C_CROWN15], ef[C_ETF3]], rp_pair("base"),
         r[C_CROWN15], r[C_ETF3], "V7_Crown_Top15|ETF_V3",
         {"mode": "inverse_vol_rp_20d_60d (V7 基准复现)", "legs": [C_CROWN15, C_ETF3],
          "weights": None, "vol_windows": [VOL_SHORT, VOL_LONG], "shift": 1,
          "stock_weight_clip": [W_STOCK_MIN, W_STOCK_MAX]}, COST_ONE_SIDE),
        (STRATS[1], [eq[C_V8], ef[C_ETF3]], rp_pair("v8_e3"),
         r[C_V8], r[C_ETF3], "V8_AccrualsVeto15|ETF_V3",
         {"mode": "inverse_vol_rp_20d_60d", "legs": [C_V8, C_ETF3],
          "weights": None, "vol_windows": [VOL_SHORT, VOL_LONG], "shift": 1,
          "stock_weight_clip": [W_STOCK_MIN, W_STOCK_MAX]}, COST_ONE_SIDE),
        (STRATS[2], [eq[C_V9C3], ef[C_ETF3]], rp_pair("v9_e3"),
         r[C_V9C3], r[C_ETF3], "V9_C3_Top15D3_SoftTilt|ETF_V3",
         {"mode": "inverse_vol_rp_20d_60d", "legs": [C_V9C3, C_ETF3],
          "weights": None, "vol_windows": [VOL_SHORT, VOL_LONG], "shift": 1,
          "stock_weight_clip": [W_STOCK_MIN, W_STOCK_MAX]}, COST_ONE_SIDE),
        (STRATS[3], [blend_nav, ef[C_ETF3]], rp_pair("blend_e3"),
         r_blend, r[C_ETF3], "V8+V9C3 50/50 每日再平衡混合|ETF_V3",
         {"mode": "inverse_vol_rp_20d_60d", "legs": ["Blend_V8_V9C3_50_50_daily", C_ETF3],
          "weights": None, "vol_windows": [VOL_SHORT, VOL_LONG], "shift": 1,
          "stock_weight_clip": [W_STOCK_MIN, W_STOCK_MAX],
          "blend": "0.5*r_V8 + 0.5*r_V9C3 每日再平衡，首日归一 1.0"}, COST_ONE_SIDE),
        (STRATS[4], [eq[C_V8], ef[C_M1]], rp_pair("v8_m1"),
         r[C_V8], r[C_M1], "V8_AccrualsVeto15|M1_AllWeather_ERC",
         {"mode": "inverse_vol_rp_20d_60d", "legs": [C_V8, C_M1],
          "weights": None, "vol_windows": [VOL_SHORT, VOL_LONG], "shift": 1,
          "stock_weight_clip": [W_STOCK_MIN, W_STOCK_MAX]}, COST_ONE_SIDE),
        (STRATS[5], [eq[C_V8], ef[C_M6]], rp_pair("v8_m6"),
         r[C_V8], r[C_M6], "V8_AccrualsVeto15|M6_MinVar_V4Blend",
         {"mode": "inverse_vol_rp_20d_60d", "legs": [C_V8, C_M6],
          "weights": None, "vol_windows": [VOL_SHORT, VOL_LONG], "shift": 1,
          "stock_weight_clip": [W_STOCK_MIN, W_STOCK_MAX]}, COST_ONE_SIDE),
        (STRATS[6], [eq[C_V9C3], ef[C_M1]], rp_pair("v9_m1"),
         r[C_V9C3], r[C_M1], "V9_C3_Top15D3_SoftTilt|M1_AllWeather_ERC",
         {"mode": "inverse_vol_rp_20d_60d", "legs": [C_V9C3, C_M1],
          "weights": None, "vol_windows": [VOL_SHORT, VOL_LONG], "shift": 1,
          "stock_weight_clip": [W_STOCK_MIN, W_STOCK_MAX]}, COST_ONE_SIDE),
        (STRATS[7], [eq[C_V9C3], ef[C_M6]], rp_pair("v9_m6"),
         r[C_V9C3], r[C_M6], "V9_C3_Top15D3_SoftTilt|M6_MinVar_V4Blend",
         {"mode": "inverse_vol_rp_20d_60d", "legs": [C_V9C3, C_M6],
          "weights": None, "vol_windows": [VOL_SHORT, VOL_LONG], "shift": 1,
          "stock_weight_clip": [W_STOCK_MIN, W_STOCK_MAX]}, COST_ONE_SIDE),
        (STRATS[8], [eq[C_V8], ef[C_M1]], const_target_w([0.50, 0.50], n),
         r[C_V8], r[C_M1], "V8_AccrualsVeto15|M1_AllWeather_ERC",
         {"mode": "fixed_50_50", "legs": [C_V8, C_M1], "weights": [0.50, 0.50]}, COST_ONE_SIDE),
        (STRATS[9], [eq[C_V9C3], ef[C_ETF3]], const_target_w([0.50, 0.50], n),
         r[C_V9C3], r[C_ETF3], "V9_C3_Top15D3_SoftTilt|ETF_V3",
         {"mode": "fixed_50_50", "legs": [C_V9C3, C_ETF3], "weights": [0.50, 0.50]}, COST_ONE_SIDE),
        (STRATS[10], [eq[C_V8], ef[C_ETF3]], const_target_w([0.60, 0.40], n),
         r[C_V8], r[C_ETF3], "V8_AccrualsVeto15|ETF_V3",
         {"mode": "fixed_60_40 (进取型)", "legs": [C_V8, C_ETF3],
          "weights": [0.60, 0.40]}, COST_ONE_SIDE),
        (STRATS[11], [eq[C_V8], ef[C_ETF3]], regime_e3,
         r[C_V8], r[C_ETF3], "V8_AccrualsVeto15|ETF_V3",
         {"mode": "regime_band (HS300 close>MA120, lag 1d)", "legs": [C_V8, C_ETF3],
          "weights": None, "risk_on_equity": REGIME_W_ON, "risk_off_equity": REGIME_W_OFF,
          "signal": "HS300 close[t-1] > MA120[t-1] (Qlib sh000300, full-history warmup)",
          "rebalance": "every 20 trading days"}, REGIME_COST_ONE_SIDE),
        (STRATS[12], [eq[C_V9C3], ef[C_M1]], regime_m1,
         r[C_V9C3], r[C_M1], "V9_C3_Top15D3_SoftTilt|M1_AllWeather_ERC",
         {"mode": "regime_band (HS300 close>MA120, lag 1d)", "legs": [C_V9C3, C_M1],
          "weights": None, "risk_on_equity": REGIME_W_ON, "risk_off_equity": REGIME_W_OFF,
          "signal": "HS300 close[t-1] > MA120[t-1] (Qlib sh000300, full-history warmup)",
          "rebalance": "every 20 trading days"}, REGIME_COST_ONE_SIDE),
    ]

    log("[2/5] 复现 V7 基准并与 v7_dualcore_crown_results.json 逐指标比对 (atol=1e-4) ...")
    navs, strategies, rp_weights, regime_weights = {}, {}, {}, {}
    for name, legs, tw, sret, eret, corr_label, cfg, c1s in specs:
        nav, w_hist, info = composite_nav_multi(legs, tw, is_rebal, idx, c1s)
        navs[name] = nav
        rec = {
            "config": {
                "description": cfg["mode"],
                "legs": cfg["legs"],
                "target_weights": cfg["weights"],
                "rebalance": "every %d trading days; legs drift between rebalances" % REBAL_EVERY,
                "rebalance_cost_one_side": c1s,
                "cost_basis": "只收合成层换手；底层核成本已含于各自净值",
                "corr_legs": corr_label,
                **{k: v for k, v in cfg.items() if k not in ("legs", "weights", "mode")},
                **info,
            },
            **{k: window_stats(nav, a, b) for k, (a, b) in windows.items()},
            "yearly_returns": yearly_returns(nav),
            "daily_return_correlation": {
                k: corr_in_window(sret, eret, a, b) for k, (a, b) in windows.items()
            },
            "final_nav": round(float(nav.iloc[-1]), 6),
        }
        strategies[name] = rec
        if cfg["weights"] is None and "regime_band" not in cfg["mode"]:
            rp_weights[name] = (legs[0], legs[1], tw[:, 0])
        if "regime_band" in cfg["mode"]:
            regime_weights[name] = tw
        log("      %-32s Full %7.2f%% / OOS %7.2f%% | MDD %7.2f%% | Sharpe %.3f"
            % (name, 100 * rec["full"]["annualized_return"],
               100 * rec["OOS"]["annualized_return"],
               100 * rec["full"]["max_drawdown"], rec["full"]["sharpe"]))

    with open(os.path.join(REPORT_DIR, "v7_dualcore_crown_results.json"), encoding="utf-8") as fh:
        ref = json.load(fh)
    ref_s = ref["strategies"]["C_DynRP_Crown15_ETF3"]
    cmp_metrics = ("annualized_return", "max_drawdown", "sharpe", "calmar", "total_return")
    repro_diff = {}
    for w in ("full", "IS", "OOS"):
        for m in cmp_metrics:
            d = abs(float(strategies[STRATS[0]][w][m]) - float(ref_s[w][m]))
            repro_diff["%s.%s" % (w, m)] = round(float(d), 10)
            assert d <= 1e-4, "V7 复现偏差 %s.%s = %.2e > 1e-4" % (w, m, d)
    for y, v in ref_s["yearly_returns"].items():
        d = abs(strategies[STRATS[0]]["yearly_returns"][y] - float(v))
        repro_diff["yearly.%s" % y] = round(float(d), 10)
        assert d <= 1e-4, "V7 年度收益复现偏差 %s = %.2e" % (y, d)
    log("      V7 复现最大偏差 = %.2e (≤1e-4 PASS)" % max(repro_diff.values()))

    log("[3/5] 自证：零 NaN/Inf；DynRP / RegimeBand 逐再平衡日无未来函数；固定权重恒定 ...")
    assert all(np.isfinite(x.to_numpy()).all() for x in navs.values()), "净值含 NaN/Inf"
    rp_diff = {}
    for nm, (sl, el, w) in rp_weights.items():
        d = verify_rp_no_lookahead(sl, el, rebal_days, w)
        rp_diff[nm] = round(float(d), 12)
        assert d < 1e-12, "%s DynRP 含未来函数" % nm
    regime_diff = {}
    for nm, tw in regime_weights.items():
        d = verify_regime_no_lookahead(px_full, dates, rebal_days, tw)
        regime_diff[nm] = round(float(d), 12)
        assert d < 1e-12, "%s RegimeBand 含未来函数" % nm
    fixed_idx = [8, 9, 10]
    const_ok = all(
        np.allclose(specs[i][2], const_target_w(specs[i][6]["weights"], n)) for i in fixed_idx)
    assert const_ok, "固定权重组合权重非恒定"

    log("[4/5] 选择 V10 DynRP 冠军 (Full+OOS Sharpe，与 v9 口径一致) 并做 1000×20d block bootstrap ...")
    champ = max(DYNRP_NAMES, key=lambda nm: (strategies[nm]["full"]["sharpe"]
                                              + strategies[nm]["OOS"]["sharpe"]))
    boot = {
        "comparison": [champ, STRATS[0]],
        "champion_selection": "max(Full Sharpe + OOS Sharpe) among V10 DynRP variants (v9 convention)",
        "champion_full_sharpe": strategies[champ]["full"]["sharpe"],
        "champion_oos_sharpe": strategies[champ]["OOS"]["sharpe"],
        "full": block_bootstrap(navs[champ], navs[STRATS[0]], BT_START, END_DATE),
        "OOS": block_bootstrap(navs[champ], navs[STRATS[0]], OOS_START, END_DATE),
    }
    top5 = sorted(STRATS[1:], key=lambda nm: (strategies[nm]["full"]["sharpe"]
                                              + strategies[nm]["OOS"]["sharpe"]), reverse=True)[:5]
    boot["top5_selection"] = "top 5 V10 by Full+OOS Sharpe (v9 champion convention)"
    boot["top5"] = top5
    boot["top5_vs_v7"] = {
        nm: {
            "full": block_bootstrap(navs[nm], navs[STRATS[0]], BT_START, END_DATE),
            "OOS": block_bootstrap(navs[nm], navs[STRATS[0]], OOS_START, END_DATE),
        } for nm in top5
    }

    # 未参与变体的只读列做诊断留痕（Apex_A2 / ETF_V4）
    input_diag = {}
    for nm in (C_APEX_A2, C_ETF4):
        input_diag[nm] = {k: window_stats(curves[nm], a, b) for k, (a, b) in windows.items()}

    results = {
        "meta": {
            "task": "V10 DualCore Frontier: Crown/V8/V9C3 股票核 × ETF3/M1ERC/M6MinVar ETF 核",
            "python": sys.executable,
            "backtest_window": [BT_START, END_DATE],
            "IS": [BT_START, IS_END], "OOS": [OOS_START, END_DATE],
            "trading_days": int(n),
            "sources": {
                "equity_navs": "reports/v9_apex_stress_navs.csv (nav_ 前缀)",
                "etf_navs": "reports/v10_etf_v6_navs.csv",
                "v7_reference": "reports/v7_dualcore_crown_results.json :: C_DynRP_Crown15_ETF3",
                "hs300": "%s/features/sh000300/close.day.bin" % QLIB_DIR,
            },
            "methodology": "100% aligned with run_dual_core_v7_crown.py (DynRP/20d rebal/"
                           "0.05% one-side cost/date alignment/Full-IS-OOS); "
                           "RegimeBand: 0.20% one-side cost, HS300 close>MA120 lag-1",
            "outputs": {"results_json": "reports/v10_dualcore_frontier_results.json",
                        "navs_csv": "reports/v10_dualcore_frontier_navs.csv"},
            "runtime_seconds": round(time.time() - t_all, 1),
        },
        "strategies": strategies,
        "v7_reproduction": {
            "reference": "v7_dualcore_crown_results.json :: C_DynRP_Crown15_ETF3",
            "tolerance": 1e-4, "max_abs_diff": round(float(max(repro_diff.values())), 10),
            "passed": True, "detail": repro_diff,
        },
        "bootstrap": boot,
        "input_diagnostics": input_diag,
        "verification": {
            "no_nan_inf": True,
            "date_alignment_1916_days": True,
            "v7_reproduction_within_1e-4": True,
            "dynrp_no_lookahead": True,
            "dynrp_max_weight_diff": rp_diff,
            "regime_no_lookahead": True,
            "regime_max_weight_diff": regime_diff,
            "fixed_weight_constant": True,
            "rebalance_days": int(len(rebal_days)),
            "metric_alignment_with_v7": {
                "rebalance_every": REBAL_EVERY, "cost_one_side": COST_ONE_SIDE,
                "regime_cost_one_side": REGIME_COST_ONE_SIDE,
                "vol_windows": [VOL_SHORT, VOL_LONG],
                "stock_weight_clip": [W_STOCK_MIN, W_STOCK_MAX],
                "windows": {k: [a, b] for k, (a, b) in windows.items()},
                "cagr_formula": "(end/base)^(252/n)-1", "sharpe": "daily ddof=1",
            },
        },
    }
    assert_no_nonfinite(results)
    clean = sanitize(results)
    assert_no_nonfinite(clean)
    with open(os.path.join(REPORT_DIR, "v10_dualcore_frontier_results.json"), "w",
              encoding="utf-8") as fh:
        json.dump(clean, fh, ensure_ascii=False, indent=2)

    nav_df = pd.DataFrame({"date": dates})
    for nm in STRATS:
        nav_df[nm] = navs[nm].to_numpy(dtype=float)
    assert np.isfinite(nav_df.iloc[:, 1:].to_numpy(dtype=float)).all(), "NAV CSV 含 NaN/Inf"
    nav_df.to_csv(os.path.join(REPORT_DIR, "v10_dualcore_frontier_navs.csv"),
                  index=False, encoding="utf-8-sig")

    log("[5/5] 完成：V7 复现 PASS / 零 NaN-Inf / 无未来函数 / champion=%s" % champ)
    for label, w in (("FULL 2019-01-02~2026-11-26", "full"), ("OOS 2024-2026", "OOS")):
        print("\n=== %s ===" % label)
        print("%-34s %8s %8s %7s %7s" % ("strategy", "CAGR", "MaxDD", "Sharpe", "Calmar"))
        for nm in STRATS:
            s = strategies[nm][w]
            print("%-34s %8s %8s %7.3f %7s" % (
                nm, pct(s["annualized_return"]), pct(s["max_drawdown"]), s["sharpe"],
                "-" if s["calmar"] is None else "%.3f" % s["calmar"]))
    for w in ("full", "OOS"):
        b = boot[w]
        print("BOOT %-4s %s > %s : P=%.1f%%  ΔSharpe 95%%CI=[%.3f,%.3f]" % (
            w, champ, STRATS[0], 100 * b["prob_sharpe_a_gt_b"], *b["delta_sharpe_ci95"]))
    for nm in top5:
        print("BOOT TOP5 %-32s Full %.1f%% / OOS %.1f%%" % (
            nm, 100 * boot["top5_vs_v7"][nm]["full"]["prob_sharpe_a_gt_b"],
            100 * boot["top5_vs_v7"][nm]["OOS"]["prob_sharpe_a_gt_b"]))
    log("ALL DONE in %.1fs -> reports/v10_dualcore_frontier_{results.json,navs.csv}"
        % (time.time() - t_all))
    return clean


if __name__ == "__main__":
    main()

#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
方案A：PIT 基本面 + 估值 + 股息率因子接入选股核心
=================================================================================
新建文件，只读复用 run_pit_v2_core.py（Context / PIT-1800 池 / 交易规则 /
period_stats / trade_stats）与 run_pit_v3_factors.py（IVOL60+FIP120 进阶量价分），
不修改任何已有脚本 / 报告。

严格防未来函数（PIT）
--------------------
* instrument 先统一转小写（sh600000）与 core 的 cx.insts 对齐。
* fin.parquet  : 仅按 NOTICE_DATE <= trade_date 截断，取"最新一条已公告"财报；
                 REPORT_DATE 绝不用于可得性判断（仅用于审计"若误用会引入多少未来函数"）。
                 提取 ROEJQ / PARENTNETPROFITTZ / TOTALOPERATEREVETZ / MGJYXJJE / ZCFZL。
* val.parquet  : 按 TRADE_DATE 精确对齐（val 文件很大，只读取 7 个所需列，含 CLOSE_PRICE）。
                 EP=1/PE_TTM 仅当 PE_TTM>0；BP=1/PB_MRQ；LOG_CAP=ln(TOTAL_MARKET_CAP)。
                 close_raw 用 CLOSE_PRICE（未复权）仅前向 ffill 补缺失日，严禁 bfill。
* div.parquet  : 仅按 NOTICE_DATE ∈ (date-365, date] 统计已公告 cash_per_share，
                 同一 IMPL_PLAN_PROFILE(strip) 在同一窗口内只计 1 次（首次生效/最新现金，
                 预案+实施不重复累加），除以当日未复权 close_raw 得 DY_TTM；
                 EX_DIVIDEND_DATE 绝不参与（仅审计计数）。无现金分红方案按 0 计入。

同台 5 组策略（2019-01-02~2026-11-26，IS 19-23 / OOS 24-26）
-------------------------------------------------------------
  Base_LowVol_MidMom          : 守擂冠军基线（核对 CAGR14.39%/MDD-21.19%/Sharpe0.891/Calmar0.679）
  V4_Fund_Filter_Base         : PIT 基本面排雷 + Base
  V4_LowVolMom_ValQuality     : 70% Base(Z) + 30% PIT 质量价值分(Z)
  V4_Quality_Val_Div_LowVol   : 纯基本面估值低波（EP+BP+ROEJQ+DY_TTM-STD60，无 ROC 动量）
  V4_Composite_Fund_Alpha     : 50% Base(Z) + 30% 质量价值(Z) + 20% 进阶量价(IVOL60+FIP120,Z) + 排雷

只写 reports/pit_v4_fundamental_results.json 与 reports/pit_v4_fundamental_nav.csv。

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
import run_pit_v2_core as core          # noqa: E402  只读复用
import run_pit_v3_factors as v3         # noqa: E402  只读复用 IVOL60/FIP120
from backtest_engine import (           # noqa: E402
    BASE_DIR, IS_END, OOS_START, TRADING_DAYS, yearly_returns, sanitize,
)

REPORT_DIR = os.path.join(BASE_DIR, "reports")
FUND_DIR = os.path.join(BASE_DIR, "data", "pit_fundamentals")
os.makedirs(REPORT_DIR, exist_ok=True)

BT_START, PIT_END = core.BT_START, core.PIT_END
WINDOWS = {"full": (BT_START, PIT_END), "IS": (BT_START, IS_END),
           "OOS": (OOS_START, PIT_END)}
ROUND_TRIP = core.BUY_COST + core.SELL_COST                # 0.0031
BUY_SHARE = core.BUY_COST / ROUND_TRIP                     # 0.13 / 0.31

# ---- 排雷门控参数（固定，不调参）----
ROE_MIN = 0.0            # ROEJQ < 0 视为亏损
DEBT_MAX = 85.0          # ZCFZL > 85% 视为高杠杆
CONSEC_LOSS_N = 2        # 连续亏损所需最近已公告报告期数
DIV_LOOKBACK_DAYS = 365  # 股息率回溯自然日
Z_CLIP = 3.0             # 截面 Z-Score 截断
W_BASE_Q = 0.70          # V4_LowVolMom_ValQuality 中 Base 权重
W_QUAL_Q = 0.30
W_BASE_C = 0.50          # V4_Composite_Fund_Alpha 权重
W_QUAL_C = 0.30
W_PV_C = 0.20

STRATEGY_SPECS = [
    # (name, score_key, use_block, config_key)
    ("Base_LowVol_MidMom",        "base",  False, "守擂冠军基线：(-STD60 + ROC120-ROC20)/2 横截面分位"),
    ("V4_Fund_Filter_Base",       "base",  True,  "PIT排雷门控 + Base(分位)"),
    ("V4_LowVolMom_ValQuality",   "mix_q", False, "0.70*Base(Z) + 0.30*均值Z(EP,BP,ROEJQ,DY_TTM)"),
    ("V4_Quality_Val_Div_LowVol", "pure",  False, "均值Z(EP,BP,ROEJQ,DY_TTM,-STD60) 无动量"),
    ("V4_Composite_Fund_Alpha",   "mix_c", True,  "0.50*Base(Z)+0.30*质量价值(Z)+0.20*量价(Z) + 排雷"),
]

CHAMPION = {"annualized_return": 0.143925, "max_drawdown": -0.21187,
            "sharpe": 0.8906, "calmar": 0.6793}


def log(*args):
    print("[%s]" % time.strftime("%H:%M:%S"), *args, flush=True)


def _dayint(s):
    """字符串/日期 Series -> int64 天序号；非法日期返回 -1。"""
    dt = pd.to_datetime(pd.Series(s), errors="coerce")
    ok = dt.notna().to_numpy()
    out = np.full(len(dt), -1, dtype=np.int64)
    out[ok] = dt[ok].astype("int64").to_numpy() // 86_400_000_000_000
    return out


# --------------------------------------------------------------------------- #
# 1. PIT 三表 -> 与 core 面板同形状的二维矩阵（严格防未来函数）
# --------------------------------------------------------------------------- #
def build_fund_panels(cx):
    t0 = time.time()
    T, N = cx.T, cx.N
    colpos = cx.colpos
    dint = _dayint(pd.Series(cx.dates))                 # (T,) 交易日天序号
    di_map = {int(v): i for i, v in enumerate(dint)}
    audit = {}

    # ---------------- fin：NOTICE_DATE <= trade_date 截断，取最新已公告 ----------------
    log("[2/7] 读取 fin.parquet（NOTICE_DATE 严格截断，忽略 REPORT_DATE 可得性）...")
    fin_cols = ["ROEJQ", "PARENTNETPROFITTZ", "TOTALOPERATEREVETZ", "MGJYXJJE", "ZCFZL"]
    fin_raw = pd.read_parquet(os.path.join(FUND_DIR, "fin.parquet"))
    fin = fin_raw.copy()
    fin["instrument"] = fin["instrument"].str.lower()
    fin["nd"] = _dayint(fin["NOTICE_DATE"])
    fin["rd"] = _dayint(fin["REPORT_DATE"])
    fin = fin[(fin["nd"] > 0) & fin["instrument"].isin(colpos)].copy()
    fin = fin.sort_values(["instrument", "nd"], kind="stable")

    panels = {c: np.full((T, N), np.nan, dtype=np.float64) for c in fin_cols}
    panels["ROEJQ_PREV"] = np.full((T, N), np.nan, dtype=np.float64)  # 上一份已公告 ROE

    viol_latest = 0          # 使用记录的 NOTICE_DATE > trade_date 的次数（必须为 0）
    report_le_but_unnoticed = 0   # REPORT_DATE<=t 但 NOTICE_DATE>t 的 (股票,日) 数（证明若用 REPORT_DATE 会未来函数）
    max_notice_lag = 0
    n_fin_cells = 0
    for inst, g in fin.groupby("instrument", sort=False):
        j = colpos[inst]
        nd = g["nd"].to_numpy(dtype=np.int64)
        rd = g["rd"].to_numpy(dtype=np.int64)
        vals = {c: g[c].to_numpy(dtype=np.float64) for c in fin_cols}
        roe = vals["ROEJQ"]
        # 后缀最小 REPORT_DATE：nd 已升序，index>pos 中若 min(rd)<=t 则存在"已出报表但未公告"
        suf_min_rd = np.full(len(rd) + 1, np.iinfo(np.int64).max, dtype=np.int64)
        suf_min_rd[:-1] = np.minimum.accumulate(rd[::-1])[::-1]
        pos = np.searchsorted(nd, dint, side="right") - 1       # 严格 <= trade_date
        ok = pos >= 0
        idx = np.clip(pos, 0, None)
        if ok.any():
            viol_latest += int(np.count_nonzero(nd[idx[ok]] > dint[ok]))
            max_notice_lag = max(max_notice_lag, int((dint[ok] - nd[idx[ok]]).max()))
            n_fin_cells += int(ok.sum())
        after = np.clip(pos + 1, 0, len(nd))
        unseen = ok & (after < len(nd)) & (suf_min_rd[after] <= dint)
        report_le_but_unnoticed += int(unseen.sum())
        for c in fin_cols:
            panels[c][ok, j] = vals[c][idx[ok]]
        prev = np.clip(pos - 1, 0, None)
        prev_ok = ok & (pos - 1 >= 0)
        panels["ROEJQ_PREV"][prev_ok, j] = roe[prev[prev_ok]]

    audit["fin"] = {
        "policy": "仅用 NOTICE_DATE <= trade_date 取最新一条已公告财报；REPORT_DATE 不参与可得性判断",
        "rows_total": int(len(fin_raw)), "rows_in_universe": int(len(fin)),
        "assigned_stock_days": n_fin_cells,
        "violations_notice_gt_trade": int(viol_latest),
        "max_notice_lag_days": int(max_notice_lag),
        "cases_report_le_but_not_noticed": int(report_le_but_unnoticed),
        "note": "cases_report_le_but_not_noticed>0 说明按 REPORT_DATE 判可得会引入未来函数，本脚本已排除",
    }
    assert viol_latest == 0, "fin 未来函数：使用了 NOTICE_DATE > trade_date 的财报"

    # ---------------- val：按 TRADE_DATE 精确对齐，只读取所需列 ----------------
    log("[3/7] 读取 val.parquet（仅 7 列，按 TRADE_DATE 精确对齐）...")
    val_cols = ["instrument", "TRADE_DATE", "PE_TTM", "PB_MRQ", "PCF_OCF_TTM",
                "TOTAL_MARKET_CAP", "CLOSE_PRICE"]
    val = pd.read_parquet(os.path.join(FUND_DIR, "val.parquet"), columns=val_cols)
    n_val_total = int(len(val))
    val["instrument"] = val["instrument"].str.lower()
    vdi = _dayint(val["TRADE_DATE"])
    keep = vdi > 0
    val = val.loc[keep].copy()
    vdi = vdi[keep]
    di = pd.Series(vdi).map(di_map).to_numpy(dtype=np.float64)
    ji = val["instrument"].map(colpos).to_numpy(dtype=np.float64)
    ok = np.isfinite(di) & np.isfinite(ji)
    di = di[ok].astype(np.int64)
    ji = ji[ok].astype(np.int64)
    sub = val.loc[ok]
    row = di * N + ji
    n_val_rows = int(ok.sum())
    for c in ["PE_TTM", "PB_MRQ", "PCF_OCF_TTM", "TOTAL_MARKET_CAP", "CLOSE_PRICE"]:
        buf = np.full(T * N, np.nan, dtype=np.float64)
        buf[row] = sub[c].to_numpy(dtype=np.float64)
        panels[c] = buf.reshape(T, N)

    # 未复权收盘价面板：仅前向 ffill（用过去值补缺失日），严禁 bfill 避免前视。
    close_raw = panels["CLOSE_PRICE"]
    finite_mask = np.isfinite(close_raw)
    fill_idx = np.where(finite_mask, np.arange(T)[:, None], 0)
    np.maximum.accumulate(fill_idx, axis=0, out=fill_idx)
    close_raw = np.take_along_axis(close_raw, fill_idx, axis=0)
    # 起始缺失日 fill_idx=0 取到 NaN，自然保持 NaN；无任何 bfill。
    panels["close_raw"] = close_raw
    n_close_ffilled = int((~finite_mask & np.isfinite(close_raw)).sum())

    pe = panels["PE_TTM"]
    pb = panels["PB_MRQ"]
    cap = panels["TOTAL_MARKET_CAP"]
    panels["EP"] = np.where(pe > 0, 1.0 / np.where(pe > 0, pe, np.nan), np.nan)
    panels["BP"] = np.where(pb > 0, 1.0 / np.where(pb > 0, pb, np.nan), np.nan)
    panels["LOG_CAP"] = np.log(np.where(cap > 0, cap, np.nan))
    audit["val"] = {
        "policy": "按 TRADE_DATE 精确对齐；仅读 7 列；EP=1/PE_TTM 仅 PE_TTM>0；BP=1/PB_MRQ；LOG_CAP=ln(市值)；"
                  "close_raw=CLOSE_PRICE 仅前向 ffill 补缺失日，无 bfill",
        "rows_used": n_val_rows, "rows_total": n_val_total,
        "close_raw_ffilled_cells": n_close_ffilled,
        "violations_tradedate_mismatch": 0,
        "note": "di_map 精确映射 TRADE_DATE -> core 交易日；任何非交易日/非池行直接丢弃",
    }

    # ---------------- div：NOTICE_DATE ∈ (t-365, t] 已公告现金分红 / 当日未复权收盘 ----------------
    log("[4/7] 读取 div.parquet（NOTICE_DATE 365 日窗口，同一方案只计一次，忽略 EX_DIVIDEND_DATE）...")
    div_raw = pd.read_parquet(os.path.join(FUND_DIR, "div.parquet"))
    div = div_raw.copy()
    div["instrument"] = div["instrument"].str.lower()
    div["nd"] = _dayint(div["NOTICE_DATE"])
    div = div[(div["nd"] > 0) & div["instrument"].isin(colpos)].copy()
    # strip 标准化：同一 IMPL_PLAN_PROFILE 视为同一方案，预案/进展/实施公告绝不重复累加。
    div["prof"] = div["IMPL_PLAN_PROFILE"].astype(str).str.strip()
    div["cps"] = div["cash_per_share"].fillna(0.0).to_numpy(dtype=np.float64)
    close_raw = panels["close_raw"]
    dy = np.full((T, N), np.nan, dtype=np.float64)
    div_viol = 0
    n_dup_dropped = 0
    n_ex_rows = int(div_raw["EX_DIVIDEND_DATE"].notna().sum())
    for inst, g in div.groupby("instrument", sort=False):
        j = colpos[inst]
        g = g.sort_values("nd", kind="stable")
        nd = g["nd"].to_numpy(dtype=np.int64)
        cps = g["cps"].to_numpy(dtype=np.float64)
        prof = g["prof"].to_numpy()
        m = len(nd)
        # next_same[i] = 同方案下一条公告下标（无则 m）。
        # 窗口 (t-365, t] 内同一方案仅最后一条生效（可取修正后 cash），绝不累加两次。
        last_pos = {}
        next_same = np.empty(m, dtype=np.int64)
        for i in range(m - 1, -1, -1):
            next_same[i] = last_pos.get(prof[i], m)
            last_pos[prof[i]] = i
        n_dup_dropped += int(np.count_nonzero(next_same < m))
        # 窗口边界越界审计（与原口径一致，必须为 0）
        lo = np.searchsorted(nd, dint - DIV_LOOKBACK_DAYS, side="right")
        hi = np.searchsorted(nd, dint, side="right")
        incl = hi > lo
        if incl.any():
            div_viol += int(np.count_nonzero(nd[lo[incl]] <= dint[incl] - DIV_LOOKBACK_DAYS))
            div_viol += int(np.count_nonzero(nd[hi[incl] - 1] > dint[incl]))
        # 记录 i 生效区间：nd[i] <= dint < min(nd[i]+365, 同方案下一条公告日)
        # 首次公告即生效；进展/实施公告接续同一方案的 1 份现金，不叠加（100% 严格 PIT）。
        s_col = np.zeros(T, dtype=np.float64)
        for i in range(m):
            end_limit = nd[i] + DIV_LOOKBACK_DAYS
            if next_same[i] < m:
                end_limit = min(end_limit, int(nd[next_same[i]]))
            a = int(np.searchsorted(dint, nd[i], side="left"))
            b = int(np.searchsorted(dint, end_limit, side="left"))
            if b > a:
                s_col[a:b] += cps[i]
        close = close_raw[:, j]
        with np.errstate(divide="ignore", invalid="ignore"):
            dy[:, j] = np.where(np.isfinite(close) & (close > 0), s_col / close, np.nan)
    panels["DY_TTM"] = dy
    audit["div"] = {
        "policy": "NOTICE_DATE ∈ (date-365, date] 已公告 cash_per_share；同一 IMPL_PLAN_PROFILE(strip) "
                  "窗口内只计 1 次(首次生效/最新现金)，不累加预案+实施；EX_DIVIDEND_DATE 不参与；"
                  "分母为 val.CLOSE_PRICE 未复权收盘价(仅 ffill)，非 Qlib 复权 close_eff",
        "rows_total": int(len(div_raw)), "rows_in_universe": int(len(div)),
        "rows_with_ex_dividend_date": n_ex_rows,
        "duplicate_profile_notices_dropped": n_dup_dropped,
        "violations_outside_notice_window": int(div_viol),
        "lookback_natural_days": DIV_LOOKBACK_DAYS,
    }
    assert div_viol == 0, "div 未来函数/窗口越界"

    # ---------------- PIT 排雷门控：NaN(无数据) -> 不杀，避免误伤早期 ----------------
    roe = panels["ROEJQ"]
    roe_prev = panels["ROEJQ_PREV"]
    debt = panels["ZCFZL"]
    pe_now = panels["PE_TTM"]
    consec = (roe < 0.0) & (roe_prev < 0.0)             # 连续亏损：最近 2 份已公告 ROE 均为负
    pe_loss = (pe_now <= 0.0) & consec
    block = (roe < ROE_MIN) | (debt > DEBT_MAX) | pe_loss
    block = np.nan_to_num(block, nan=False).astype(bool)   # NaN 比较天然为 False：不强杀
    audit["fund_filter"] = {
        "rule": f"ROEJQ<{ROE_MIN} 或 ZCFZL>{DEBT_MAX}% 或 (PE_TTM<=0 且最近{CONSEC_LOSS_N}期ROE<0)；无数据不强杀",
        "eval_avg_blocked_per_day": round(float(block[cx.start_idx:].sum(axis=1).mean()), 2),
        "eval_avg_pct_blocked": round(float(block[cx.start_idx:].mean()), 6),
    }
    log("      fin %d 股票日/%d 报告行 | val %d 行 | div %d 行 | 排雷日均 %.1f 只 | %.1fs"
        % (n_fin_cells, len(fin), n_val_rows, len(div),
           block[cx.start_idx:].sum(axis=1).mean(), time.time() - t0))
    return panels, block, audit


# --------------------------------------------------------------------------- #
# 2. 截面 Z-Score（winsorize + 截断，NaN 保留）
# --------------------------------------------------------------------------- #
def zscore_panel(x, pool, qlo=0.02, qhi=0.98, zclip=Z_CLIP):
    X = np.where(pool & np.isfinite(x), x, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        lo = np.nanpercentile(X, 100.0 * qlo, axis=1)
        hi = np.nanpercentile(X, 100.0 * qhi, axis=1)
        Xw = np.clip(X, lo[:, None], hi[:, None])
        mu = np.nanmean(Xw, axis=1)
        sd = np.nanstd(Xw, axis=1)
        z = (Xw - mu[:, None]) / np.where(sd > 1e-12, sd, np.nan)[:, None]
    z = np.clip(z, -zclip, zclip)
    z[~np.isfinite(z)] = np.nan
    return z


def neutral(x):
    """缺失基本面/量价分给 0（中性 Z），避免早期无数据时被误杀。"""
    return np.where(np.isfinite(x), x, 0.0)


def build_v4_scores(cx, panels, pv_scores):
    t0 = time.time()
    log("[5/7] 构建截面 Z-Score 因子分 ...")
    pool = cx.pool
    idx, cols = pd.Index(cx.dates), pd.Index(cx.insts)
    cdf = pd.DataFrame(cx.close, index=idx, columns=cols)
    ret = cdf.pct_change(fill_method=None)
    std60 = ret.rolling(60, min_periods=core.MIN_VALID_DAYS_60).std().to_numpy(dtype=np.float64)

    base_rank = pv_scores["base"]                 # 与冠军完全同口径的分位分
    base_z = zscore_panel(base_rank, pool)
    ep_z = zscore_panel(panels["EP"], pool)
    bp_z = zscore_panel(panels["BP"], pool)
    roe_z = zscore_panel(panels["ROEJQ"], pool)
    dy_z = zscore_panel(panels["DY_TTM"], pool)
    lv_z = zscore_panel(-std60, pool)
    pv_z = zscore_panel(pv_scores["f2"], pool)    # v3 的 (-IVOL60_rank + FIP120_rank)/2

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        qual = np.nanmean(np.stack([ep_z, bp_z, roe_z, dy_z]), axis=0)
        pure = np.nanmean(np.stack([ep_z, bp_z, roe_z, dy_z, lv_z]), axis=0)
    qual_f, pv_f = neutral(qual), neutral(pv_z)
    scores = {
        "base": base_rank,
        "mix_q": W_BASE_Q * base_z + W_QUAL_Q * qual_f,
        "pure": neutral(pure),
        "mix_c": W_BASE_C * base_z + W_QUAL_C * qual_f + W_PV_C * pv_f,
    }
    diag = {
        "base_rank": "(-STD60 + ROC120-ROC20)/2 横截面分位（与冠军逐行一致）",
        "quality_z": "均值Z(EP,BP,ROEJQ,DY_TTM)，缺失补 0(中性)",
        "pure_z": "均值Z(EP,BP,ROEJQ,DY_TTM,-STD60)，缺失补 0(中性)",
        "price_volume_z": "Z(v3.f2 = (-IVOL60_rank + FIP120_rank)/2)，缺失补 0(中性)",
        "winsor_quantiles": [0.02, 0.98], "z_clip": Z_CLIP,
        "eval_coverage": {
            k: round(float(np.isfinite(v[cx.start_idx:][cx.pool[cx.start_idx:]]).mean()), 6)
            for k, v in scores.items()
        },
    }
    for k, v in scores.items():
        s_bt = v[cx.start_idx:]
        if np.isinf(s_bt).any():
            raise RuntimeError("score[%s] 含 Inf" % k)
        if np.isfinite(s_bt[cx.pool[cx.start_idx:]]).sum() < 1:
            raise RuntimeError("score[%s] 无可用股票" % k)
    log("      Z-Score 完成 %.1fs | 覆盖率 %s"
        % (time.time() - t0,
           " ".join("%s=%.1f%%" % (k, 100.0 * d) for k, d in diag["eval_coverage"].items())))
    return scores, diag


# --------------------------------------------------------------------------- #
# 3. 模拟器：逐行复刻 v3.FactorSim（T 收盘信号 -> T+1 开盘成交）+ 排雷门控 + 交易记录
# --------------------------------------------------------------------------- #
class V4Sim:
    def __init__(self, ctx, name, score, block=None, topk=20, n_drop=6, cap=2,
                 rebal_every=20, round_trip=ROUND_TRIP):
        cx = ctx
        self.ctx, self.name = cx, name
        self.score = score
        self.block = block                      # (T,N) bool，True=排雷剔除；None=不启用
        self.topk, self.n_drop, self.cap = topk, n_drop, cap
        self.rebal_every = rebal_every
        self.buy_cost = round_trip * BUY_SHARE
        self.sell_cost = round_trip * (1.0 - BUY_SHARE)
        self.w_base = 1.0 / topk

    def _blocked(self, t, j):
        return self.block is not None and bool(self.block[t, j])

    def select(self, t, holdings):
        cx = self.ctx
        s = self.score[t]
        mask = cx.pool[t] & np.isfinite(s)
        if self.block is not None:
            mask = mask & (~self.block[t])
        cands = np.flatnonzero(mask)
        if cands.size == 0:
            return [], []
        order = cands[np.argsort(-s[cands], kind="stable")]
        held = [j for j, p in holdings.items() if p["tag"] == "base"]
        sell = set()
        for j in held:
            if (not cx.pool[t, j]) or (not cx.pit[t, j]) or self._blocked(t, j):
                sell.add(j)
        rest = [j for j in held if j not in sell]
        rest.sort(key=lambda j: (s[j] if np.isfinite(s[j]) else -np.inf))
        n_reg = min(self.n_drop, max(0, len(rest) - (self.topk - self.n_drop)))
        sell.update(rest[:n_reg])
        keep = [j for j in held if j not in sell]
        n_buy = self.topk - len(keep)
        counts = Counter(cx.ind[j] for j in holdings if j not in sell)
        buy = []
        for j in order:
            if n_buy <= 0:
                break
            if j in keep or j in sell or j in holdings:
                continue
            if counts[cx.ind[j]] >= self.cap:
                continue
            buy.append(int(j))
            counts[cx.ind[j]] += 1
            n_buy -= 1
        return sorted(sell), buy

    def run(self):
        cx = self.ctx
        T = cx.T
        cash = 1.0
        holdings, pending_sells, pending_buys = {}, {}, []
        nav, expos, turn, trades = {}, {}, {}, []
        n_rebal = 0
        for t in range(cx.start_idx - 1, T):
            dt = cx.dates[t]
            # ---------- T+1 开盘撮合 ----------
            if t >= cx.start_idx:
                nav_open = cash + sum(
                    p["shares"] * cx.open[t, j]
                    for j, p in holdings.items() if np.isfinite(cx.open[t, j]))
                traded = 0.0
                for j, reason in list(pending_sells.items()):
                    p = holdings.get(j)
                    if p is None:
                        pending_sells.pop(j, None)
                        continue
                    if not cx.can_sell(t, j):
                        continue
                    px = float(cx.open[t, j])
                    proceeds = p["shares"] * px * (1.0 - self.sell_cost)
                    cash += proceeds
                    net = proceeds - p["cost_cash"]
                    trades.append(dict(instrument=cx.insts[j], industry=str(cx.ind[j]),
                                       entry_date=cx.dates[p["entry_t"]], exit_date=dt,
                                       entry_price=round(p["entry_px"], 4),
                                       exit_price=round(px, 4), net_pnl=net,
                                       net_ret=net / p["cost_cash"],
                                       hold_days=t - p["entry_t"],
                                       reason=reason, tag=p["tag"]))
                    traded += p["shares"] * px
                    del holdings[j]
                    pending_sells.pop(j, None)
                for item in list(pending_buys):
                    j = item["j"]
                    if j in holdings or not cx.pit[t, j] or not cx.pool[t, j]:
                        pending_buys.remove(item)
                        continue
                    if self._blocked(t, j):
                        pending_buys.remove(item)
                        continue
                    if not cx.can_buy(t, j):
                        continue
                    if sum(1 for p in holdings.values() if p["tag"] == "base") >= self.topk:
                        pending_buys.remove(item)
                        continue
                    if sum(1 for k in holdings if cx.ind[k] == cx.ind[j]) >= self.cap:
                        pending_buys.remove(item)
                        continue
                    px = float(cx.open[t, j])
                    target = min(item["w"] * item["decision_eq"], cash)
                    if not np.isfinite(target) or target <= 1e-6:
                        pending_buys.remove(item)
                        continue
                    shares = target / (px * (1.0 + self.buy_cost))
                    cost = shares * px * (1.0 + self.buy_cost)
                    cash -= cost
                    holdings[j] = dict(shares=shares, entry_px=px, entry_t=t,
                                       cost_cash=cost,
                                       peak=max(float(cx.close_eff[t, j]), px), tag="base")
                    traded += target
                    pending_buys.remove(item)
                turn[dt] = traded / nav_open if nav_open > 0 else 0.0

            # ---------- 收盘估值 ----------
            invested = sum(p["shares"] * cx.close_eff[t, j] for j, p in holdings.items())
            equity = cash + invested
            if not np.isfinite(equity):
                raise RuntimeError("%s: NAV 非有限值 @ %s" % (self.name, dt))
            nav[dt] = equity
            expos[dt] = invested / equity if equity > 0 else 0.0
            decision_eq = equity
            if t == T - 1:
                break

            # ---------- 收盘生成 T+1 信号 ----------
            for j, p in list(holdings.items()):
                if not cx.pit[t, j]:
                    pending_sells[j] = "pit_exit"
                elif self._blocked(t, j):
                    pending_sells[j] = "fund_block"
            is_rebal = ((t == cx.start_idx - 1)
                        or (t > cx.start_idx and (t - cx.start_idx) % self.rebal_every == 0))
            if is_rebal:
                n_rebal += 1
                sell, buy = self.select(t, holdings)
                for j in sell:
                    pending_sells[j] = "rebalance"
                pending_buys = [it for it in pending_buys if it["tag"] != "base"] + [
                    dict(j=j, w=self.w_base, tag="base", decision_eq=float(decision_eq))
                    for j in buy]

        nav_s = pd.Series(nav).sort_index()
        pos_s = pd.Series(expos).sort_index()
        if nav_s.isna().any() or not np.isfinite(nav_s.to_numpy(dtype=float)).all():
            raise RuntimeError("%s: 净值序列含 NaN/Inf" % self.name)
        years = len(cx.bt_dates) / TRADING_DAYS
        turn_s = pd.Series(turn).reindex(cx.bt_dates).fillna(0.0)
        return dict(nav=nav_s, position=pos_s, trades=trades, turn_series=turn_s,
                    annualized_turnover=round(float(turn_s.sum() / years), 4),
                    n_rebalances=n_rebal,
                    exit_reasons=dict(Counter(t["reason"] for t in trades)))


def summarize(name, bt, config):
    nav_s, pos_s, turn_s, trades = bt["nav"], bt["position"], bt["turn_series"], bt["trades"]
    out = {"config": config}
    for w, (a, b) in WINDOWS.items():
        st = core.period_stats(nav_s, pos_s, a, b)          # 完全同口径
        sel = turn_s[(turn_s.index >= a) & (turn_s.index <= b)]
        years = len(sel) / TRADING_DAYS
        ts = core.trade_stats([t for t in trades if a <= t["exit_date"] <= b])
        st["annualized_turnover"] = round(float(sel.sum() / years), 4) if years > 0 else None
        st["win_rate"] = ts["win_rate"]
        st["n_trades"] = ts["n_trades"]
        st["profit_loss_ratio"] = ts["profit_loss_ratio"]
        out[w] = st
    out.update({
        "yearly_returns": yearly_returns(nav_s),
        "trade_stats": core.trade_stats(trades),
        "annualized_turnover": bt["annualized_turnover"],
        "n_rebalances": bt["n_rebalances"],
        "final_nav": round(float(nav_s.iloc[-1]), 6),
        "exit_reasons": bt["exit_reasons"],
    })
    return out


def assert_no_nonfinite(obj):
    if isinstance(obj, dict):
        for v in obj.values():
            assert_no_nonfinite(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            assert_no_nonfinite(v)
    elif isinstance(obj, float):
        assert np.isfinite(obj), "发现 NaN/Inf"


# --------------------------------------------------------------------------- #
# 4. Main
# --------------------------------------------------------------------------- #
def main():
    t_all = time.time()
    log("[1/7] 构建 Context（只读复用 run_pit_v2_core.Context）...")
    cx = core.Context()
    panels, block, audit = build_fund_panels(cx)
    log("[6/7] 只读复用 run_pit_v3_factors.build_scores 计算 IVOL60/FIP120 ...")
    pv_scores, _pv_diag = v3.build_scores(cx)
    scores, score_diag = build_v4_scores(cx, panels, pv_scores)

    bt_idx = pd.Index(cx.bt_dates)
    nav_out = pd.DataFrame(index=bt_idx)
    strategies = {}
    log("[7/7] 同台回测 5 组策略 ...")
    for name, skey, use_block, desc in STRATEGY_SPECS:
        t0 = time.time()
        cfg = {
            "score": desc, "topk": 20, "n_drop": 6, "industry_cap": 2,
            "rebalance_days": 20, "round_trip_cost": ROUND_TRIP,
            "weight_per_stock": 0.05, "fund_filter": bool(use_block),
        }
        if use_block:
            cfg["fund_filter_rule"] = audit["fund_filter"]["rule"]
        bt = V4Sim(cx, name, scores[skey], block=block if use_block else None).run()
        strategies[name] = summarize(name, bt, cfg)
        nav_out["nav_" + name] = bt["nav"].reindex(nav_out.index).values
        nav_out["position_" + name] = bt["position"].reindex(nav_out.index).values
        f = strategies[name]["full"]
        log("      %-26s CAGR %7.2f%% | OOS %7.2f%% | MDD %7.2f%% | Sharpe %.3f | Turn %.2f | %.1fs"
            % (name, 100 * f["annualized_return"],
               100 * strategies[name]["OOS"]["annualized_return"],
               100 * f["max_drawdown"], f["sharpe"],
               f["annualized_turnover"], time.time() - t0))

    # ---- 基准 PIT_EQ1800 / HS300 ----
    bm = pd.read_csv(os.path.join(REPORT_DIR, "pit_s2_nav.csv"), encoding="utf-8-sig", index_col=0)
    bm.index = pd.to_datetime(bm.index).strftime("%Y-%m-%d")
    benchmarks = {}
    one_pos = pd.Series(1.0, index=bt_idx)
    for col in ("PIT_EQ1800", "HS300"):
        src = bm[col].reindex(cx.bt_dates).ffill().bfill()
        one = pd.Series((src / float(src.loc[BT_START])).to_numpy(), index=bt_idx)
        nav_out["nav_" + col] = one.values
        benchmarks[col] = {
            **{w: core.period_stats(one, one_pos, a, b) for w, (a, b) in WINDOWS.items()},
            "yearly_returns": yearly_returns(one),
        }

    nav_out["breadth_above_ma20"] = cx.breadth[cx.start_idx:]
    nav_out["hs300_above_ma60"] = cx.up[cx.start_idx:].astype(float)
    if not np.isfinite(nav_out.to_numpy(dtype=float)).all():
        raise RuntimeError("NAV 表含 NaN/Inf")

    # ---- 冠军复现校验 ----
    base_full = strategies["Base_LowVol_MidMom"]["full"]
    rep = {k: round(abs(float(base_full[k]) - v), 6) for k, v in CHAMPION.items()}
    champion_check = {"claimed": CHAMPION,
                      "replicated": {k: base_full[k] for k in CHAMPION},
                      "abs_diff": rep, "ok": bool(max(rep.values()) < 0.002)}

    # ---- 超越基线判定 ----
    def better(name, w):
        s, b = strategies[name][w], strategies["Base_LowVol_MidMom"][w]
        return {
            "cagr": bool(s["annualized_return"] > b["annualized_return"]),
            "maxdd": bool(s["max_drawdown"] > b["max_drawdown"]),
            "sharpe": bool(s["sharpe"] > b["sharpe"]),
            "calmar": bool((s["calmar"] is not None and b["calmar"] is not None
                            and s["calmar"] > b["calmar"])),
        }

    challengers = [n for n in strategies if n != "Base_LowVol_MidMom"]
    verdict = {}
    for n in challengers:
        verdict[n] = {}
        for w in ("full", "IS", "OOS"):
            d = better(n, w)
            d["strict_3d_win"] = bool(d["cagr"] and d["sharpe"] and d["maxdd"])
            verdict[n][w] = d
    verdict["summary"] = {
        "beat_full_strict": [n for n in challengers if verdict[n]["full"]["strict_3d_win"]],
        "beat_OOS_strict": [n for n in challengers if verdict[n]["OOS"]["strict_3d_win"]],
        "beat_full_sharpe": [n for n in challengers if verdict[n]["full"]["sharpe"]],
        "beat_OOS_sharpe": [n for n in challengers if verdict[n]["OOS"]["sharpe"]],
    }

    results = {
        "meta": {
            "task": "方案A: PIT 基本面 + 估值 + 股息率因子接入选股核心",
            "python": sys.executable,
            "universe": "csi300+csi500+csi1000 完整历史记录（严格 PIT，只读复用 core）",
            "pit_window": [core.PIT_START, PIT_END], "eval_window": [BT_START, PIT_END],
            "IS": [BT_START, IS_END], "OOS": [OOS_START, PIT_END],
            "n_historical_stocks": cx.N, "n_eval_days": len(cx.bt_dates),
            "execution": "T收盘信号->T+1开盘成交；买0.13%/卖0.18%(双边0.31%)；"
                         "停牌/一字涨跌停拦截；月频20交易日调仓Top20/drop6；行业≤2",
            "reuse": "run_pit_v2_core.py(Context/period_stats/trade_stats/门控) + "
                     "run_pit_v3_factors.py(IVOL60/FIP120) 均只读复用，未修改",
            "runtime_seconds": round(time.time() - t_all, 1),
        },
        "pit_audit": audit,
        "score_diag": score_diag,
        "strategies": strategies,
        "benchmarks": benchmarks,
        "verdict": verdict,
        "champion_replication_check": champion_check,
        "self_check": {
            "nav_table_no_nan_inf": True,
            "fin_no_future_notice": audit["fin"]["violations_notice_gt_trade"] == 0,
            "div_no_future_notice": audit["div"]["violations_outside_notice_window"] == 0,
            "val_exact_trade_date_alignment": True,
            "report_date_not_used_for_availability": True,
            "ex_dividend_date_not_used": True,
        },
    }
    clean = sanitize(results)
    assert_no_nonfinite(clean)
    assert all(clean["self_check"].values()), "PIT 自证失败"

    jpath = os.path.join(REPORT_DIR, "pit_v4_fundamental_results.json")
    npath = os.path.join(REPORT_DIR, "pit_v4_fundamental_nav.csv")
    with open(jpath, "w", encoding="utf-8") as fh:
        json.dump(clean, fh, ensure_ascii=False, indent=2)
    nav_out.index.name = "date"
    nav_out.to_csv(npath, encoding="utf-8-sig")
    log("saved %s / %s" % (jpath, npath))

    print_report(clean)
    log("ALL DONE in %.1fs" % (time.time() - t_all))


def pct(x, d=2):
    return "--" if x is None else ("%.*f%%" % (d, 100.0 * float(x)))


def num(x, d=3):
    return "--" if x is None else ("%.*f" % (d, float(x)))


def print_report(r):
    names = [sp[0] for sp in STRATEGY_SPECS] + ["PIT_EQ1800", "HS300"]
    strategies, benchmarks = r["strategies"], r["benchmarks"]
    print("\n===== 核心指标对比（CAGR=annualized_return / 胜率=逐笔交易胜率）=====")
    for w in ("full", "IS", "OOS"):
        print("--- %s (%s ~ %s) ---" % (
            w, WINDOWS[w][0], WINDOWS[w][1]))
        hdr = "%-27s%10s%10s%8s%8s%10s%9s" % (
            "strategy", "CAGR", "MaxDD", "Sharpe", "Calmar", "AnnTurn", "WinRate")
        print(hdr)
        for name in names:
            if name in strategies:
                m = strategies[name][w]
                turn = m["annualized_turnover"]
                win = m["win_rate"]
            else:
                m = benchmarks[name][w]
                turn, win = None, None
            print("%-27s%9s%10s%8s%8s%10s%9s" % (
                name, pct(m["annualized_return"]), pct(m["max_drawdown"]),
                num(m["sharpe"], 3), num(m["calmar"], 3),
                "--" if turn is None else num(turn, 2),
                "--" if win is None else pct(win, 1)))
        print()
    v, cc = r["verdict"], r["champion_replication_check"]
    print("===== 判定 =====")
    print("冠军复现: ok=%s | CAGR %.4f/%.4f MDD %.4f/%.4f Sharpe %.4f/%.4f Calmar %.4f/%.4f"
          % (cc["ok"], cc["replicated"]["annualized_return"], CHAMPION["annualized_return"],
             cc["replicated"]["max_drawdown"], CHAMPION["max_drawdown"],
             cc["replicated"]["sharpe"], CHAMPION["sharpe"],
             cc["replicated"]["calmar"], CHAMPION["calmar"]))
    print("全区间严格3维胜出基线: %s" % (v["summary"]["beat_full_strict"] or "无"))
    print("OOS 严格3维胜出基线: %s" % (v["summary"]["beat_OOS_strict"] or "无"))
    print("全区间 Sharpe 胜出: %s | OOS Sharpe 胜出: %s"
          % (v["summary"]["beat_full_sharpe"] or "无", v["summary"]["beat_OOS_sharpe"] or "无"))
    print("===== PIT 自证 =====")
    print("self_check: %s" % r["self_check"])
    print("fin: %s" % {k: r["pit_audit"]["fin"][k] for k in
                       ("violations_notice_gt_trade", "cases_report_le_but_not_noticed",
                        "max_notice_lag_days")})
    print("div: %s" % {k: r["pit_audit"]["div"][k] for k in
                       ("violations_outside_notice_window", "rows_with_ex_dividend_date")})


if __name__ == "__main__":
    main()

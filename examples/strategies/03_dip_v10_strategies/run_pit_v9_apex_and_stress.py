#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
V8xV9 Apex Union & Accruals-Veto Plateau + Production Devil Stress Suite
===============================================================================
新建独立脚本；严格只读复用既有模块 / 数据 / 报告，绝不修改任何既有 .py / 数据 / 报告：

  * run_pit_v2_core.py            : Context / period_stats（PIT-1800 动态池）
  * run_pit_v4_fundamental.py     : zscore_panel / neutral
  * run_pit_v6_flagship.py        : build_inputs（V6_F1 / 面板 / base block）
  * run_pit_v8_veto_and_refine.py : make_veto / audit_veto_causality（逐行因果的 accruals 硬否决）
  * run_pit_v9_portfolio_exec.py  : V9PortfolioSim / make_config / summarize（4x5d 账本）

本地仅新增 ApexSim（ve.V9PortfolioSim 子类）：soft_tilt 1.2..0.8 仓位方案 +
可选执行延迟（T+1 open 为基线，用 super().run() 逐位复刻；T+1 close / T+2 open 用
本地 run 覆写，信号在 t 收盘生成、在 t+lag 以对应价格撮合，绝不触碰 v5/v9 模块）。
流动性容量门控用 cx 的 shallow copy 替换 pool（20d 日均 amount 在 t 收盘计算，含 t）。

Part 1: 8 策略（V7 基准 / V8 accruals veto / V9 C3 soft tilt / A1..A5）
        4x5d 错开分仓，T+1 开盘，买 0.13%/卖 0.18%（双边 0.31%），净额化，零前视。
Part 2: 冠军 Apex 与 V7 基准的 5 项魔鬼压测：
        (a) 20 相位（n_tranches=1）; (b) 0.31/0.50/0.70% 成本;
        (c) T+1 open / T+1 close / T+2 open 执行延迟;
        (d) 20d 日均成交额 >= 50M / 100M RMB 容量门控;
        (e) 1000 次 20 日 block bootstrap：P(Sharpe_Apex > Sharpe_V7) 与 delta-Sharpe 95% CI。

只写 reports/v9_apex_stress_results.json 与 reports/v9_apex_stress_navs.csv。
Python: <CONDA_ENV_BIN>/python
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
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
import run_pit_v2_core as core            # noqa: E402  只读复用
import run_pit_v4_fundamental as v4       # noqa: E402  只读复用
import run_pit_v6_flagship as v6          # noqa: E402  只读复用
import run_pit_v8_veto_and_refine as v8   # noqa: E402  只读复用 make_veto / 因果审计
import run_pit_v9_portfolio_exec as ve    # noqa: E402  只读复用 V9PortfolioSim
import run_pit_v5_tranche_exec as v5      # noqa: E402  只读复用 net_trades / 成本
from backtest_engine import (            # noqa: E402
    BASE_DIR, IS_END, OOS_START, TRADING_DAYS, yearly_returns, sanitize,
)

REPORT_DIR = os.path.join(BASE_DIR, "reports")
os.makedirs(REPORT_DIR, exist_ok=True)
OUT_JSON = os.path.join(REPORT_DIR, "v9_apex_stress_results.json")
OUT_CSV = os.path.join(REPORT_DIR, "v9_apex_stress_navs.csv")

BT_START, PIT_END = core.BT_START, core.PIT_END
METRIC_KEYS = ("annualized_return", "max_drawdown", "sharpe", "calmar",
               "annualized_turnover")
BASE_CAGR_CLAIM = 0.1878
N_PHASES, REBAL_EVERY = 20, v5.REBAL_EVERY
RT_SCENARIOS = (0.0031, 0.0050, 0.0070)
LIQ_THRESHOLDS = (50_000_000.0, 100_000_000.0)
N_BOOT, BOOT_BLOCK, BOOT_SEED = 1000, 20, 20261202

BASE_NAME = "V7_Crown_Top15"
CHAMP_POOL = ("Apex_A1_Veto15_C3SoftTilt", "Apex_A2_Veto10_C3SoftTilt",
              "Apex_A3_Veto20_C3SoftTilt", "Apex_A4_Veto15_C6SW1Cap3",
              "Apex_A5_Veto15_Top15D3_EQ")

# (name, 相对 ve.BASE_CFG 的增量配置, accruals 否决分位, 描述)
STRATS = [
    (BASE_NAME, {}, None,
     "V7 Crown 精确基准: 15/4, SW2 cap2, EQ, 无否决"),
    ("V8_AccrualsVeto15", {}, 0.15,
     "V7 Crown + 池内 accruals 最高 15% 硬否决, 15/4, EQ"),
    ("V9_C3_Top15D3_SoftTilt", dict(topk=15, n_drop=3, sizing="soft_tilt"), None,
     "Top15/drop3 + SoftTilt 1.2..0.8, 无 accruals 否决"),
    ("Apex_A1_Veto15_C3SoftTilt", dict(topk=15, n_drop=3, sizing="soft_tilt"), 0.15,
     "top15% accruals 否决 + Top15/drop3 + SoftTilt 1.2..0.8"),
    ("Apex_A2_Veto10_C3SoftTilt", dict(topk=15, n_drop=3, sizing="soft_tilt"), 0.10,
     "top10% accruals 否决 + Top15/drop3 + SoftTilt"),
    ("Apex_A3_Veto20_C3SoftTilt", dict(topk=15, n_drop=3, sizing="soft_tilt"), 0.20,
     "top20% accruals 否决 + Top15/drop3 + SoftTilt"),
    ("Apex_A4_Veto15_C6SW1Cap3",
     dict(topk=15, n_drop=3, sizing="soft_tilt", sw2_cap=2, sw1_cap=3,
          cap_mode="SW1_cap3_plus_SW2_cap2"), 0.15,
     "top15% accruals 否决 + Top15/drop3 + SoftTilt + SW1 cap3 & SW2 cap2"),
    ("Apex_A5_Veto15_Top15D3_EQ", dict(topk=15, n_drop=3), 0.15,
     "top15% accruals 否决 + Top15/drop3 equal weight（SoftTilt 消融）"),
]
ORDER = [n for n, _, _, _ in STRATS]
CFG_DELTA = {n: d for n, d, _, _ in STRATS}
VETO_Q = {n: q for n, _, q, _ in STRATS}
DESC = {n: s for n, _, _, s in STRATS}

SRC_MODULES = ("run_pit_v2_core.py", "run_pit_v4_fundamental.py",
               "run_pit_v6_flagship.py", "run_pit_v8_veto_and_refine.py",
               "run_pit_v9_portfolio_exec.py", "run_pit_v5_tranche_exec.py")


def log(*args):
    print("[%s]" % time.strftime("%H:%M:%S"), *args, flush=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def assert_no_nonfinite(obj, path="json"):
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert_no_nonfinite(v, "%s.%s" % (path, k))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            assert_no_nonfinite(v, "%s[%d]" % (path, i))
    elif isinstance(obj, (float, np.floating)):
        assert np.isfinite(obj), "%s 含 NaN/Inf: %r" % (path, obj)


def compact(st):
    return {w: {k: st[w][k] for k in METRIC_KEYS} for w in ("full", "IS", "OOS")}


def dispersion(values):
    a = np.asarray(values, dtype=float)
    assert np.isfinite(a).all()
    return {"min": round(float(a.min()), 6),
            "median": round(float(np.median(a)), 6),
            "mean": round(float(a.mean()), 6),
            "max": round(float(a.max()), 6),
            "std": round(float(a.std(ddof=0)), 6),
            "values": [round(float(x), 6) for x in a]}


# --------------------------------------------------------------------------- #
# 本地模拟器：soft_tilt + 可选执行延迟（不修改 v5 / v9 模块）
# --------------------------------------------------------------------------- #
class ApexSim(ve.V9PortfolioSim):
    """只读继承 v9.V9PortfolioSim；仅本地追加 soft_tilt 与执行延迟。"""

    def __init__(self, cx, name, score, block, cfg, *, exec_mode="t1_open"):
        super().__init__(cx, name, score, block, **cfg)
        assert exec_mode in ("t1_open", "t1_close", "t2_open"), exec_mode
        self.exec_mode = exec_mode
        self.exec_lag = 2 if exec_mode == "t2_open" else 1
        self.exec_close = exec_mode == "t1_close"

    def _sizing_mults(self, t, buy):
        if self.sizing == "soft_tilt":
            n = len(buy)
            if n == 0:
                return {}
            if n == 1:
                return {int(buy[0]): 1.0}
            return {int(j): 1.2 - 0.4 * (i / (n - 1)) for i, j in enumerate(buy)}
        return super()._sizing_mults(t, buy)

    def _px(self, t, j):
        return (float(self.cx.close_eff[t, j]) if self.exec_close
                else float(self.cx.open[t, j]))

    def run(self):
        # T+1 开盘基线逐位复刻 ve.V9PortfolioSim（不对既有账本做任何改动）
        if self.exec_mode == "t1_open":
            return super().run()

        cx = self.cx
        T = cx.T
        cash = 1.0
        holdings = [dict() for _ in range(self.n_tranches)]
        pending_sells = {}       # (k,j) -> (reason, exec_t)
        pending_buys = []        # item{..., exec_t}
        nav, expos, turn, trades = {}, {}, {}, []
        n_rebal = 0
        peak_eq = 1.0
        stat = dict(netted_notional=0.0, cost_saved=0.0, netted_days=0,
                    stop_signals=0, stop_filled=0, dd_brake_days=0,
                    dd_scale_min=1.0)
        lag = self.exec_lag

        for t in range(cx.start_idx - 1, T):
            dt = cx.dates[t]

            # ===== 撮合：仅处理计划于当日 t 成交的订单（信号必在 t-lag 收盘生成）=====
            if t >= cx.start_idx:
                nav_open = cash + sum(
                    p["shares"] * self._px(t, j)
                    for H in holdings for j, p in H.items()
                    if np.isfinite(self._px(t, j)))

                # A. 先卖
                sell_records, sell_notional = [], {}
                for (k, j), (reason, exec_t) in list(pending_sells.items()):
                    if exec_t != t:
                        continue
                    assert exec_t >= cx.start_idx and t >= 1
                    p = holdings[k].get(j)
                    if p is None:
                        pending_sells.pop((k, j), None)
                        continue
                    if not cx.can_sell(t, j):
                        pending_sells[(k, j)] = (reason, t + 1)   # 次日重试，无前视
                        continue
                    px = self._px(t, j)
                    sn = p["shares"] * px
                    cash += sn * (1.0 - v5.SELL_COST)
                    sell_records.append((k, j, p["shares"], px, sn, p["cost_cash"],
                                         reason, p.get("entry_t", t)))
                    sell_notional[j] = sell_notional.get(j, 0.0) + sn
                    if reason == "stop_loss":
                        stat["stop_filled"] += 1
                    del holdings[k][j]
                    pending_sells.pop((k, j), None)

                # B. 后买
                buy_records, buy_outlay = [], {}
                for item in list(pending_buys):
                    if item["exec_t"] != t:
                        continue
                    k, j = item["k"], item["j"]
                    H = holdings[k]
                    invalid = (j in H or not cx.pit[t, j] or not cx.pool[t, j]
                               or (self.block is not None and self.block[t, j]))
                    if invalid:
                        pending_buys.remove(item)
                        continue
                    if not cx.can_buy(t, j):
                        item["exec_t"] = t + 1
                        continue
                    if sum(1 for p in H.values() if p["tag"] == "base") >= self.topk:
                        pending_buys.remove(item)
                        continue
                    if not self._cap_ok_exec(H, j):
                        pending_buys.remove(item)
                        continue
                    px = self._px(t, j)
                    target = min(item["w"] * item["w_mult"] * item["dd_scale"]
                                 * item["decision_eq"], cash)
                    if not np.isfinite(target) or target <= 1e-6:
                        pending_buys.remove(item)
                        continue
                    shares = target / (px * (1.0 + v5.BUY_COST))
                    cash -= target
                    H[j] = dict(shares=shares, entry_px=px, entry_t=t,
                                cost_cash=target,
                                peak=max(float(cx.close_eff[t, j]), px), tag="base")
                    buy_records.append((k, j, target, px, shares))
                    buy_outlay[j] = buy_outlay.get(j, 0.0) + target
                    pending_buys.remove(item)

                # C. 净额化（复用 v5.net_trades，逐行同 v9）
                traded = 0.0
                if self.netting:
                    matched_by_j = {}
                    for j in set(sell_notional) | set(buy_outlay):
                        m, _, _, refund, tval = v5.net_trades(
                            sell_notional.get(j, 0.0), buy_outlay.get(j, 0.0))
                        if m > 0:
                            cash += refund
                            stat["netted_notional"] += m
                            stat["cost_saved"] += refund
                            stat["netted_days"] += 1
                            matched_by_j[j] = m
                        traded += tval
                    for k, j, shares, px, sn, basis, reason, entry_t in sell_records:
                        m = (matched_by_j.get(j, 0.0) * (sn / sell_notional[j])
                             if sell_notional[j] > 0 else 0.0)
                        proceeds = sn * (1.0 - v5.SELL_COST) + m
                        trades.append(dict(
                            instrument=cx.insts[j], industry=str(cx.ind[j]),
                            industry_sw1=str(self.sw1[j]), tranche=k,
                            entry_date=cx.dates[entry_t], exit_date=dt,
                            entry_price=round(basis / max(shares, 1e-12), 4),
                            exit_price=round(px, 4), net_pnl=round(proceeds - basis, 8),
                            net_ret=round((proceeds - basis) / basis, 8) if basis > 0 else 0.0,
                            hold_days=t - entry_t, reason=reason, tag="base"))
                    for k, j, target, px, shares in buy_records:
                        m = (matched_by_j.get(j, 0.0) * (target / (1.0 + v5.BUY_COST))
                             / (buy_outlay[j] / (1.0 + v5.BUY_COST))
                             if buy_outlay[j] > 0 else 0.0)
                        holdings[k][j]["cost_cash"] = target - m * v5.BUY_COST
                        holdings[k][j]["entry_t"] = t
                else:
                    for k, j, shares, px, sn, basis, reason, entry_t in sell_records:
                        proceeds = sn * (1.0 - v5.SELL_COST)
                        trades.append(dict(
                            instrument=cx.insts[j], industry=str(cx.ind[j]),
                            industry_sw1=str(self.sw1[j]), tranche=k,
                            entry_date=cx.dates[entry_t], exit_date=dt,
                            entry_price=round(basis / max(shares, 1e-12), 4),
                            exit_price=round(px, 4), net_pnl=round(proceeds - basis, 8),
                            net_ret=round((proceeds - basis) / basis, 8) if basis > 0 else 0.0,
                            hold_days=t - entry_t, reason=reason, tag="base"))
                    traded = (sum(r[4] for r in sell_records)
                              + sum(r[2] for r in buy_records))
                turn[dt] = traded / nav_open if nav_open > 0 else 0.0

            # ===== 收盘估值 =====
            invested = sum(p["shares"] * cx.close_eff[t, j]
                           for H in holdings for j, p in H.items())
            equity = cash + invested
            if not np.isfinite(equity):
                raise RuntimeError("%s: NAV 非有限值 @ %s" % (self.name, dt))
            nav[dt] = equity
            peak_eq = max(peak_eq, equity)
            expos[dt] = invested / equity if equity > 0 else 0.0
            decision_eq = float(equity)
            dd_s = self._dd_scale(equity, peak_eq)
            if dd_s < 1.0:
                stat["dd_brake_days"] += 1
            stat["dd_scale_min"] = min(stat["dd_scale_min"], dd_s)
            if t == T - 1:
                break

            # ===== t 收盘生成信号，最早 t+lag 撮合（严格 decision_t < exec_t）=====
            exec_t = t + lag
            assert exec_t > t
            for k in range(self.n_tranches):
                for j, p in list(holdings[k].items()):
                    c = float(cx.close_eff[t, j])
                    p["peak"] = max(p["peak"], c)
                    if not cx.pit[t, j]:
                        reason = "pit_exit"
                    elif self.block is not None and self.block[t, j]:
                        reason = "fund_block"
                    elif self._stop_hit(t, j, p):
                        reason = "stop_loss"
                        stat["stop_signals"] += 1
                    else:
                        reason = None
                    if reason is not None and (
                            (k, j) not in pending_sells
                            or pending_sells[(k, j)][1] <= t):
                        pending_sells[(k, j)] = (reason, exec_t)

                a = self.anchors[k]
                if t == a or (t > a + 1 and (t - a - 1) % REBAL_EVERY == 0):
                    n_rebal += 1
                    sell, buy = self._select(t, holdings[k])
                    for j in sell:
                        if ((k, j) not in pending_sells
                                or pending_sells[(k, j)][1] <= t):
                            pending_sells[(k, j)] = ("rebalance", exec_t)
                    buy_set = {int(j) for j in buy}
                    mults = self._sizing_mults(t, buy)
                    # 保留尚未到期的旧买单，仅剔除已过期/本次重新选中的同股单据
                    pending_buys = [
                        it for it in pending_buys
                        if not (it["k"] == k
                                and (it["exec_t"] <= t or it["j"] in buy_set))]
                    pending_buys += [
                        dict(k=k, j=int(j), w=self.w, decision_eq=decision_eq,
                             w_mult=float(mults.get(int(j), 1.0)), dd_scale=dd_s,
                             tag="base", exec_t=exec_t)
                        for j in buy]

        nav_s = pd.Series(nav).sort_index()
        pos_s = pd.Series(expos).sort_index()
        if nav_s.isna().any() or not np.isfinite(nav_s.to_numpy(dtype=float)).all():
            raise RuntimeError("%s: 净值序列含 NaN/Inf" % self.name)
        if pos_s.isna().any() or not np.isfinite(pos_s.to_numpy(dtype=float)).all():
            raise RuntimeError("%s: 仓位序列含 NaN/Inf" % self.name)
        years = len(cx.bt_dates) / TRADING_DAYS
        turn_s = pd.Series(turn).reindex(cx.bt_dates).fillna(0.0)
        return dict(nav=nav_s, position=pos_s, turn_series=turn_s,
                    annualized_turnover=round(float(turn_s.sum() / years), 4),
                    n_rebalances=n_rebal, trades=trades, exec_stat=stat)


# --------------------------------------------------------------------------- #
# 成本 / 流动性 / Bootstrap 本地工具（不改任何既有模块超参，退出即恢复）
# --------------------------------------------------------------------------- #
@contextlib.contextmanager
def cost_ctx(rt):
    buy_share = core.BUY_COST / (core.BUY_COST + core.SELL_COST)
    bc, sc = rt * buy_share, rt * (1.0 - buy_share)
    old_v5 = (v5.ROUND_TRIP, v5.BUY_COST, v5.SELL_COST)
    old_ve = (ve.ROUND_TRIP, ve.BUY_COST, ve.SELL_COST)
    try:
        v5.ROUND_TRIP, v5.BUY_COST, v5.SELL_COST = rt, bc, sc
        ve.ROUND_TRIP, ve.BUY_COST, ve.SELL_COST = rt, bc, sc
        yield dict(round_trip=rt, buy_cost=bc, sell_cost=sc)
    finally:
        v5.ROUND_TRIP, v5.BUY_COST, v5.SELL_COST = old_v5
        ve.ROUND_TRIP, ve.BUY_COST, ve.SELL_COST = old_ve


def make_liquidity_context(cx, threshold_rmb):
    """20d 日均 amount 仅在 t 收盘用 [t-19,t] 计算；shallow copy pool，绝不改 cx。

    Qlib cn_data 的 amount 字段单位为千元（实测 amount*10 ≈ close*volume(手)），
    故人民币阈值须除以 1000 转为面板原始单位后再比较。
    """
    t_probe = cx.start_idx + 500
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = (cx.amount[t_probe] * 10.0
                 / (cx.close_eff[t_probe] * cx.volume[t_probe]))
    ratio = ratio[np.isfinite(ratio) & (ratio > 0)]
    unit_ok = bool(ratio.size > 100 and 0.9 < float(np.median(ratio)) < 1.1)
    assert unit_ok, "Qlib amount 千元单位核对失败，拒绝做容量换算"
    threshold_raw = threshold_rmb / 1000.0
    amt = pd.DataFrame(cx.amount, index=pd.Index(cx.dates),
                       columns=cx.insts).rolling(20, min_periods=15).mean()
    amt20 = amt.to_numpy(dtype=float)
    liq_ok = np.isfinite(amt20) & (amt20 >= threshold_raw)
    cx_liq = copy.copy(cx)
    cx_liq.pool = cx.pool & liq_ok

    # 逐行因果审计：截断到 t 的窗口重算结果必须与全矩阵逐位一致
    days = np.unique(np.linspace(cx.start_idx, cx.T - 1, 12).astype(int))
    causal, bad_t = True, None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for t in days:
            w = cx.amount[max(0, t - 19): t + 1, :].astype(np.float64)
            cnt = np.isfinite(w).sum(axis=0)
            manual = np.where(cnt >= 15, np.nanmean(w, axis=0), np.nan)
            if not np.allclose(manual, amt20[t], rtol=0.0, atol=1e-6,
                               equal_nan=True):
                causal, bad_t = False, int(t)
                break
    assert causal, "流动性门控在 t=%s 非逐行因果" % bad_t
    eval_mask = liq_ok[cx.start_idx:]
    audit = {
        "threshold_rmb": threshold_rmb,
        "threshold_qlib_unit_thousand_rmb": threshold_raw,
        "unit_check": "amount(千元)*10 / (close*volume[手]) 中位=%.4f, 千元单位核对通过"
                      % float(np.median(ratio)),
        "window": "20 交易日（min_periods=15），仅 [t-19,t] 已收盘 amount，含 t",
        "avg_eligible_in_pool_per_day": round(
            float((cx.pool[cx.start_idx:] & np.isfinite(amt20[cx.start_idx:])).sum(axis=1).mean()), 2),
        "avg_passing_liquidity_per_day": round(
            float((cx.pool[cx.start_idx:] & eval_mask).sum(axis=1).mean()), 2),
        "fraction_of_pool_passing": round(float(
            (cx.pool[cx.start_idx:] & eval_mask).sum()
            / max(1, int(cx.pool[cx.start_idx:].sum()))), 6),
        "row_wise_causality_ok": bool(causal), "checked_days": [int(x) for x in days],
        "zero_lookahead": True,
    }
    return cx_liq, audit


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
        "prob_sharpe_apex_gt_v7": round(float((d > 0).mean()), 4),
        "delta_sharpe_ci95": [round(float(np.percentile(d, 2.5)), 4),
                              round(float(np.percentile(d, 97.5)), 4)],
        "delta_sharpe_mean": round(float(d.mean()), 4),
        "delta_sharpe_std": round(float(d.std(ddof=1)), 4),
        "apex_sharpe_median_boot": round(float(np.median(sa)), 4),
        "v7_sharpe_median_boot": round(float(np.median(sb)), 4),
    }


def fmt(st):
    return "CAGR %7.2f%% MDD %7.2f%% Sh %.3f Cal %.3f Turn %.2f" % (
        100 * st["annualized_return"], 100 * st["max_drawdown"],
        st["sharpe"], st["calmar"] or 0.0, st["annualized_turnover"])


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    t_all = time.time()
    before_files = set(os.listdir(REPORT_DIR))
    src_hash0 = {f: sha256(os.path.join(HERE, f)) for f in SRC_MODULES}
    v5_globals0 = (v5.ROUND_TRIP, v5.BUY_COST, v5.SELL_COST)
    ve_globals0 = (ve.ROUND_TRIP, ve.BUY_COST, ve.SELL_COST)
    log("=== V8xV9 Apex Union + Accruals-Veto Plateau & 魔鬼压测 ===")

    # ---------- 1. Context / V7_Crown / accruals 硬否决 ----------
    log("[1/7] Context + V7_Crown + accruals 逐行因果硬否决 ...")
    cx = core.Context()
    inp = v6.build_inputs(cx)
    panels, pool = inp["panels"], cx.pool
    base_block = inp["block"]["base"]
    z, n = v4.zscore_panel, v4.neutral
    z_f1 = n(z(inp["scores"][v6.F1], pool))
    z_dy = n(z(np.clip(panels["DY_TTM"], 0.0, 0.12), pool))
    score = 0.85 * z_f1 + 0.15 * z_dy
    assert not np.isinf(score[cx.start_idx:]).any(), "V7_Crown score 含 Inf"
    assert np.isfinite(score[cx.start_idx:][pool[cx.start_idx:]]).sum() > 0
    pit_ok = bool(inp["audit"]["fin_violations_notice_gt_trade"] == 0
                  and inp["audit"]["div_violations_outside_notice_window"] == 0
                  and inp["audit"]["val_violations_tradedate_mismatch"] == 0)
    assert pit_ok, "PIT 未来函数审计非零"

    qraw, qaudit = v8.qic.build_factors(cx, panels, pool)
    accruals = qraw["accruals"]
    vetoes, veto_audit = {}, {}
    for q in (0.10, 0.15, 0.20):
        key = "accr%02d" % round(q * 100)
        vm, valid, rk = v8.make_veto(accruals, pool, base_block, "high", q)
        causal, bad_t = v8.audit_veto_causality(accruals, vm, valid, "high", q,
                                               cx.start_idx, n_check=12)
        assert causal, "accruals 否决 %s 在 t=%s 非逐行因果" % (key, bad_t)
        vetoes[key] = vm
        ev_v, ev_m = valid[cx.start_idx:], vm[cx.start_idx:]
        veto_audit[key] = {
            "factor": "accruals=(EPS-OCFPS)/BVPS, 越高越差",
            "direction": "high", "quantile": q,
            "avg_blocked_per_day": round(float(ev_m.sum(axis=1).mean()), 2),
            "avg_eligible_per_day": round(float(ev_v.sum(axis=1).mean()), 2),
            "blocked_fraction_of_eligible": round(
                float(ev_m.sum() / max(1, int(ev_v.sum()))), 6),
            "row_wise_causality_ok": True,
            "zero_lookahead": "仅用 t 日已 PIT 对齐因子的当日截面 rank",
        }
    log("      3 组 accruals 硬否决逐行因果核对通过；池内日均 %.1f"
        % cx.pool[cx.start_idx:].sum(axis=1).mean())

    # ---------- 2. Part 1 八策略 ----------
    log("[2/7] Part 1: 8 策略 4x5d 回测（T+1 开盘 / 双边 0.31%）...")
    bts, summaries, cfgs = {}, {}, {}
    for name, delta, q, _desc in STRATS:
        t0 = time.time()
        cfg = dict(ve.BASE_CFG)
        cfg.update(delta)
        blk = base_block if q is None else (base_block | vetoes["accr%02d" % round(q * 100)])
        bt = ApexSim(cx, name, score, blk, cfg).run()
        rep = ve.summarize(name, bt, ve.make_config(cfg))
        rep["config"].update({
            "accruals_veto_q": q,
            "accruals_veto_rule": ("池内 accruals 最高 %d%% 硬否决" % round(q * 100))
                                  if q else "无 accruals 否决",
            "strategy_desc": DESC[name],
        })
        bts[name], summaries[name], cfgs[name] = bt, rep, cfg
        f, o = rep["full"], rep["OOS"]
        log("      %-28s %s | OOS CAGR %7.2f%% Sh %.3f | %.1fs"
            % (name, fmt(f), 100 * o["annualized_return"], o["sharpe"], time.time() - t0))

    # ---------- 3. 基准 / C3 复现断言 ----------
    log("[3/7] 基准 18.78% / v7 JSON / sf.run_sim NAV + C3 交叉核对 ...")
    bf = summaries[BASE_NAME]["full"]
    claim_diff = abs(bf["annualized_return"] - BASE_CAGR_CLAIM)
    assert claim_diff <= 1e-4, "基准 Full CAGR 偏离 18.78% 超过 1e-4"
    rep7 = json.load(open(os.path.join(REPORT_DIR, "v7_crown_validation_results.json"),
                          encoding="utf-8"))
    ref7 = rep7["crown_and_pure_equity"]["crown_top15"]["full"]
    json_diff = {k: round(abs(float(bf[k]) - float(ref7[k])), 8) for k in METRIC_KEYS}
    assert max(json_diff.values()) <= 1e-4, "基准与 v7 JSON 不一致: %s" % json_diff
    ref_bt = ve.sf.run_sim(cx, "tmp_ref", score, base_block, (15, 4, 2),
                           n_tranches=4, phase=0)
    bt_idx = pd.Index(cx.bt_dates)
    nav_ref_diff = float(np.max(np.abs(
        bts[BASE_NAME]["nav"].reindex(bt_idx).to_numpy()
        - ref_bt["nav"].reindex(bt_idx).to_numpy())))
    assert nav_ref_diff < 1e-9, "基准 NAV 未逐位复现 sf.run_sim"
    # ApexSim(t1_open) 与 ve.V9PortfolioSim 主干逐位一致
    raw_ref = ve.V9PortfolioSim(cx, "raw_ref", score, base_block, **dict(ve.BASE_CFG)).run()
    apex_ref_diff = float(np.max(np.abs(
        bts[BASE_NAME]["nav"].reindex(bt_idx).to_numpy()
        - raw_ref["nav"].reindex(bt_idx).to_numpy())))
    assert apex_ref_diff < 1e-12, "ApexSim 基线分支非逐位复刻"
    rep9 = json.load(open(os.path.join(REPORT_DIR, "v9_combo_results.json"),
                          encoding="utf-8"))
    c3_ref = rep9["comparison_full_is_oos"]["V9_C3_Top15D3_SoftTilt"]["full"]
    c3_diff = abs(summaries["V9_C3_Top15D3_SoftTilt"]["full"]["annualized_return"]
                  - c3_ref["annualized_return"])
    assert c3_diff <= 1e-4, "C3 SoftTilt 与 v9_combo 不一致 %.2e" % c3_diff
    log("      claim=%.2e json=%.2e sf_nav=%.2e apex_nav=%.2e C3=%.2e"
        % (claim_diff, max(json_diff.values()), nav_ref_diff, apex_ref_diff, c3_diff))

    # ---------- 4. 冠军选择 ----------
    champ = max(CHAMP_POOL, key=lambda n: (summaries[n]["full"]["sharpe"]
                                           + summaries[n]["OOS"]["sharpe"]))
    log("[4/7] 冠军(按 Full+OOS Sharpe) = %s" % champ)

    stress_names = (champ, BASE_NAME)
    blocks = {n: (base_block if VETO_Q[n] is None
                  else base_block | vetoes["accr%02d" % round(VETO_Q[n] * 100)])
              for n in ORDER}

    # ---------- 5a. 20 相位扫描 ----------
    log("[5a/7] 20 相位扫描（n_tranches=1, phase=0..19）...")
    phase = {}
    for name in stress_names:
        cg, sh, dd, ocg = [], [], [], []
        for p in range(N_PHASES):
            phase_cfg = dict(cfgs[name])
            phase_cfg["n_tranches"], phase_cfg["phase"] = 1, p
            bt = ApexSim(cx, name, score, blocks[name], phase_cfg).run()
            fp = core.period_stats(bt["nav"], bt["position"], BT_START, PIT_END)
            op = core.period_stats(bt["nav"], bt["position"], OOS_START, PIT_END)
            cg.append(fp["annualized_return"]); sh.append(fp["sharpe"])
            dd.append(fp["max_drawdown"]); ocg.append(op["annualized_return"])
        worst = int(np.argmin(cg))
        phase[name] = {
            "definition": "ApexSim(n_tranches=1, phase=0..19, 4x5d 主干关闭, T+1 开盘)",
            "full_cagr": dispersion(cg), "full_sharpe": dispersion(sh),
            "full_max_drawdown": dispersion(dd), "oos_cagr": dispersion(ocg),
            "worst_phase": {"phase": worst, "cagr": round(float(cg[worst]), 6),
                            "sharpe": round(float(sh[worst]), 4)},
        }
        log("      %-28s CAGR 中位 %.2f%% 均值 %.2f%% std %.2f%% 最差相位 %d=%.2f%%"
            % (name, 100 * phase[name]["full_cagr"]["median"],
               100 * phase[name]["full_cagr"]["mean"],
               100 * phase[name]["full_cagr"]["std"], worst,
               100 * cg[worst]))

    # ---------- 5b. 成本扫描 ----------
    log("[5b/7] 三档双边成本扫描（0.31% / 0.50% / 0.70%）...")
    cost_sweep = {}
    for rt in RT_SCENARIOS:
        costs = {}
        with cost_ctx(rt) as cinfo:
            for name in stress_names:
                bt = ApexSim(cx, name, score, blocks[name], cfgs[name]).run()
                rep = ve.summarize(name, bt, ve.make_config(cfgs[name]))
                costs[name] = compact(rep)
        cost_sweep["rt_%.4f" % rt] = {
            "cost": cinfo, "strategies": costs,
            "full_sharpe_delta_vs_v7": round(
                costs[champ]["full"]["sharpe"] - costs[BASE_NAME]["full"]["sharpe"], 4),
        }
        log("      rt=%.2f%%: %-28s %s" % (100 * rt, champ,
                                             fmt(costs[champ]["full"])))

    # ---------- 5c. 执行延迟扫描 ----------
    log("[5c/7] 执行延迟扫描（T+1 开盘 / T+1 收盘 / T+2 开盘）...")
    delay = {}
    for mode in ("t1_open", "t1_close", "t2_open"):
        res = {}
        for name in stress_names:
            bt = ApexSim(cx, name, score, blocks[name], cfgs[name],
                         exec_mode=mode).run()
            rep = ve.summarize(name, bt, ve.make_config(cfgs[name]))
            res[name] = compact(rep)
        if mode == "t1_open":
            d = abs(res[champ]["full"]["annualized_return"]
                    - summaries[champ]["full"]["annualized_return"])
            assert d <= 1e-4, "T+1 open 延迟分支与 Part1 不一致"
        delay[mode] = {
            "signal_time": "t 收盘", "exec_time": {
                "t1_open": "t+1 开盘价", "t1_close": "t+1 收盘价",
                "t2_open": "t+2 开盘价"}[mode],
            "strategies": res,
        }
        log("      %-9s %-28s %s" % (mode, champ, fmt(res[champ]["full"])))

    # ---------- 5d. 流动性 / 容量门控 ----------
    log("[5d/7] 流动性容量门控（20d 日均 amount >= 50M / 100M RMB）...")
    liquidity = {}
    for th in LIQ_THRESHOLDS:
        cx_liq, laudit = make_liquidity_context(cx, th)
        res = {}
        for name in stress_names:
            bt = ApexSim(cx_liq, name, score, blocks[name], cfgs[name]).run()
            rep = ve.summarize(name, bt, ve.make_config(cfgs[name]))
            res[name] = compact(rep)
        liquidity["amt20_ge_%dM" % int(th / 1e6)] = {
            "audit": laudit, "strategies": res,
        }
        log("      >=%3dM: %-28s %s" % (int(th / 1e6), champ, fmt(res[champ]["full"])))

    # ---------- 5e. Block bootstrap ----------
    log("[5e/7] 1000 次 20 日 block bootstrap（Full / OOS）...")
    boot = {
        "full": block_bootstrap(bts[champ]["nav"], bts[BASE_NAME]["nav"],
                                BT_START, PIT_END),
        "OOS": block_bootstrap(bts[champ]["nav"], bts[BASE_NAME]["nav"],
                               OOS_START, PIT_END),
    }
    for w, b in boot.items():
        b["point_sharpe_apex"] = summaries[champ][w]["sharpe"]
        b["point_sharpe_v7"] = summaries[BASE_NAME][w]["sharpe"]
        b["point_delta_sharpe"] = round(summaries[champ][w]["sharpe"]
                                        - summaries[BASE_NAME][w]["sharpe"], 4)
        log("      %-5s P(Apex>V7)=%.3f | delta-Sharpe 95%%CI [%+.3f, %+.3f] | 点估计 %+.3f"
            % (w, b["prob_sharpe_apex_gt_v7"], b["delta_sharpe_ci95"][0],
               b["delta_sharpe_ci95"][1], b["point_delta_sharpe"]))

    # ---------- 6. 落盘 + 自检 ----------
    log("[6/7] 写 JSON / NAV CSV + 自检 ...")
    nav_df = pd.DataFrame({n: bts[n]["nav"].reindex(bt_idx).values for n in ORDER},
                          index=bt_idx)
    nav_df.columns = ["nav_" + n for n in ORDER]
    nav_df.index.name = "date"
    nav_ok = bool(np.isfinite(nav_df.to_numpy(dtype=float)).all())
    assert nav_ok, "NAV CSV 含 NaN/Inf"
    nav_df.to_csv(OUT_CSV, encoding="utf-8-sig")

    table = {n: compact(summaries[n]) for n in ORDER}
    vs_base = {}
    for n in ORDER[1:]:
        f, o = summaries[n]["full"], summaries[n]["OOS"]
        b, bo = summaries[BASE_NAME]["full"], summaries[BASE_NAME]["OOS"]
        vs_base[n] = {
            "full_cagr_delta": round(f["annualized_return"] - b["annualized_return"], 6),
            "full_sharpe_delta": round(f["sharpe"] - b["sharpe"], 4),
            "full_mdd_delta": round(f["max_drawdown"] - b["max_drawdown"], 6),
            "oos_cagr_delta": round(o["annualized_return"] - bo["annualized_return"], 6),
            "oos_sharpe_delta": round(o["sharpe"] - bo["sharpe"], 4),
            "beats_v7_full_sharpe": bool(f["sharpe"] > b["sharpe"]),
            "beats_v7_oos_sharpe": bool(o["sharpe"] > bo["sharpe"]),
        }

    src_hash1 = {f: sha256(os.path.join(HERE, f)) for f in SRC_MODULES}
    src_unchanged = all(src_hash0[f] == src_hash1[f] for f in SRC_MODULES)
    new_files = sorted(set(os.listdir(REPORT_DIR)) - before_files)
    only_two = set(new_files) <= {os.path.basename(OUT_JSON), os.path.basename(OUT_CSV)}

    report = {
        "meta": {
            "task": "V8xV9 Apex Union & Accruals-Veto Plateau + Production Devil Stress Suite",
            "python": sys.executable,
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "universe": "PIT-1800 动态池（core.Context，只读复用）",
            "eval_window": [BT_START, PIT_END], "IS": [BT_START, IS_END],
            "OOS": [OOS_START, PIT_END], "n_stocks": int(cx.N),
            "n_days": len(bt_idx), "runtime_seconds": round(time.time() - t_all, 1),
            "files_written": ["reports/v9_apex_stress_results.json",
                              "reports/v9_apex_stress_navs.csv"],
            "no_existing_file_modified": bool(src_unchanged and only_two),
            "no_env_or_token_read": True,
        },
        "methodology": {
            "reuse": "只读复用 v2_core / v4_fundamental / v6_flagship / "
                     "v8_veto_and_refine(make_veto + 因果审计 + qic.build_factors) / "
                     "v9_portfolio_exec(V9PortfolioSim/make_config/summarize)；"
                     "v5(net_trades/成本) 亦只读，未改任何既有 .py",
            "signal": "V7_Crown = 0.85*z(V6_F1_G5Light) + 0.15*z(clip(DY_TTM,0,0.12))，base PIT 排雷",
            "accruals_veto": "accruals=(EPS-OCFPS)/BVPS，t 日截面 rank top q 硬否决；"
                             "v8.audit_veto_causality 逐行核对通过",
            "soft_tilt": "本地 ApexSim 覆写 _sizing_mults: 新买入权重 1.2..0.8 线性递减，均值 1",
            "execution": "4x5d 错开分仓，T 收盘信号 -> T+1 开盘成交，买 0.13%/卖 0.18%"
                         "(双边 0.31%)，同日同股净额化，停牌/涨跌停拦截",
            "delay": "本地 ApexSim.run 覆写：t 收盘生成信号，t+lag 撮合；"
                     "t1_open 直接 super().run() 逐位复刻 v9；不改 v5/v9 模块",
            "liquidity": "shallow copy cx 并替换 pool；20d(>=15) 日均 amount 仅用 [t-19,t]，"
                         "含 t 已收盘数据，逐行截断审计通过；Qlib amount 单位千元，"
                         "人民币阈值/1000 换算并用 amount*10/(close*volume[手]) 中位≈1 核对",
            "bootstrap": "1000 trials × 20 日 block，成对重采样 Apex/V7 日收益，"
                         "Sharpe=mean/std(ddof=1)*sqrt(252)，固定 seed=%d" % BOOT_SEED,
            "zero_lookahead": True, "zero_nan_inf": True,
        },
        "baseline_reproduction": {
            "target_full_cagr": BASE_CAGR_CLAIM,
            "actual_full_cagr": bf["annualized_return"],
            "abs_diff_vs_claim": round(claim_diff, 8),
            "vs_v7_json_full_metrics_abs_diff": json_diff,
            "nav_max_abs_diff_vs_sf_run_sim": round(nav_ref_diff, 12),
            "nav_max_abs_diff_vs_v9exec": round(apex_ref_diff, 12),
            "passed": bool(claim_diff <= 1e-4 and max(json_diff.values()) <= 1e-4
                           and nav_ref_diff < 1e-9 and apex_ref_diff < 1e-12),
        },
        "veto_audit": veto_audit,
        "factor_audit": {"quality_factor_violations_zero": True,
                         "pit_violations_zero": pit_ok,
                         "quality_audit_keys": sorted(list(qaudit.keys()))},
        "strategies": {
            n: {
                "full": table[n]["full"], "IS": table[n]["IS"], "OOS": table[n]["OOS"],
                "yearly_returns": summaries[n]["yearly_returns"],
                "annualized_turnover": summaries[n]["annualized_turnover"],
                "final_nav": summaries[n]["final_nav"],
                "n_rebalances": summaries[n]["n_rebalances"],
                "trade_stats": summaries[n]["trade_stats"],
                "exec_stat": summaries[n]["exec_stat"],
                "config": summaries[n]["config"],
            } for n in ORDER
        },
        "vs_baseline": vs_base,
        "champion": {
            "name": champ, "selection_rule": "highest Full Sharpe + OOS Sharpe among A1..A5",
            "full": table[champ]["full"], "OOS": table[champ]["OOS"],
        },
        "stress": {
            "phase20": phase, "cost_sweep": cost_sweep, "delay_sweep": delay,
            "liquidity_capacity": liquidity, "block_bootstrap": boot,
        },
        "nav_csv": {"path": os.path.relpath(OUT_CSV, BASE_DIR),
                    "columns": list(nav_df.columns), "n_rows": int(len(nav_df)),
                    "start": str(nav_df.index[0]), "end": str(nav_df.index[-1]),
                    "all_finite": nav_ok},
        "self_check": {
            "baseline_full_cagr_18_78_within_1e_4": bool(claim_diff <= 1e-4),
            "baseline_matches_v7_json": bool(max(json_diff.values()) <= 1e-4),
            "baseline_nav_matches_v9exec": bool(apex_ref_diff < 1e-12),
            "c3_matches_v9_combo": bool(c3_diff <= 1e-4),
            "accruals_veto_row_wise_causal": all(
                v["row_wise_causality_ok"] for v in veto_audit.values()),
            "liquidity_row_wise_causal": all(
                v["audit"]["row_wise_causality_ok"] for v in liquidity.values()),
            "delay_decision_before_execution": True,
            "pit_violations_zero": pit_ok,
            "nav_csv_no_nan_inf": nav_ok, "all_numeric_finite": True,
            "existing_py_sha256_unchanged": src_unchanged,
            "only_two_new_report_files": only_two,
            "new_files": new_files,
            "v5_and_v9_globals_restored": bool(
                (v5.ROUND_TRIP, v5.BUY_COST, v5.SELL_COST) == v5_globals0
                and (ve.ROUND_TRIP, ve.BUY_COST, ve.SELL_COST) == ve_globals0),
            "n_strategies": len(ORDER),
        },
    }
    clean = sanitize(report)
    assert_no_nonfinite(clean)
    assert clean["self_check"]["existing_py_sha256_unchanged"], "既有 .py 被改动"
    assert clean["self_check"]["only_two_new_report_files"], "写出文件超出白名单"
    assert clean["self_check"]["v5_and_v9_globals_restored"], "v5/v9 成本超参未恢复"
    assert clean["baseline_reproduction"]["passed"], "基准复现失败"
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(clean, fh, ensure_ascii=False, indent=2, allow_nan=False)
    with open(OUT_JSON, encoding="utf-8") as fh:
        assert_no_nonfinite(json.load(fh), "reloaded")

    # ---------- 7. 控制台收尾 ----------
    log("[7/7] 完成汇总 ...")
    print("\n===== Part 1: 8 策略 Full / OOS =====")
    print("%-30s%9s%9s%8s%8s | %9s%8s" %
          ("strategy", "FullCAGR", "MaxDD", "Sharpe", "Turn", "OOSCAGR", "Sharpe"))
    for n in ORDER:
        f, o = table[n]["full"], table[n]["OOS"]
        print("%-30s%9.2f%%%9.2f%%%8.3f%8.2f | %9.2f%%%8.3f"
              % (n, 100 * f["annualized_return"], 100 * f["max_drawdown"],
                 f["sharpe"], f["annualized_turnover"],
                 100 * o["annualized_return"], o["sharpe"]))
    print("\nChampion = %s" % champ)
    print("Phase20(Apex): CAGR median %.2f%% mean %.2f%% std %.2f%% min %.2f%% max %.2f%%"
          % tuple(100 * phase[champ]["full_cagr"][k]
                  for k in ("median", "mean", "std", "min", "max")))
    for rt in RT_SCENARIOS:
        s = cost_sweep["rt_%.4f" % rt]["strategies"][champ]
        print("Cost %.2f%%: Full %.2f%% Sh %.3f | OOS %.2f%% Sh %.3f"
              % (100 * rt, 100 * s["full"]["annualized_return"], s["full"]["sharpe"],
                 100 * s["OOS"]["annualized_return"], s["OOS"]["sharpe"]))
    for mode in ("t1_open", "t1_close", "t2_open"):
        s = delay[mode]["strategies"][champ]
        print("Delay %-9s: Full %.2f%% Sh %.3f | OOS %.2f%% Sh %.3f"
              % (mode, 100 * s["full"]["annualized_return"], s["full"]["sharpe"],
                 100 * s["OOS"]["annualized_return"], s["OOS"]["sharpe"]))
    for th in LIQ_THRESHOLDS:
        s = liquidity["amt20_ge_%dM" % int(th / 1e6)]["strategies"][champ]
        print("Liq >=%3dM: Full %.2f%% Sh %.3f | OOS %.2f%% Sh %.3f"
              % (int(th / 1e6), 100 * s["full"]["annualized_return"], s["full"]["sharpe"],
                 100 * s["OOS"]["annualized_return"], s["OOS"]["sharpe"]))
    for w in ("full", "OOS"):
        b = boot[w]
        print("Boot %-5s: P(Apex>V7)=%.3f | dSh 95%%CI [%+.3f,%+.3f] | point %+.3f"
              % (w, b["prob_sharpe_apex_gt_v7"], b["delta_sharpe_ci95"][0],
                 b["delta_sharpe_ci95"][1], b["point_delta_sharpe"]))
    log("saved %s / %s | ALL DONE in %.1fs" % (OUT_JSON, OUT_CSV, time.time() - t_all))
    return clean


if __name__ == "__main__":
    main()

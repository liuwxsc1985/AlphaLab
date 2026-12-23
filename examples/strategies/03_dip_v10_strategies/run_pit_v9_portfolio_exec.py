#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
V9 结构性组合构建与执行升级测试 (run_pit_v9_portfolio_exec.py)
================================================================================
新建独立脚本；严格只读复用既有模块 / 数据，不修改任何既有 .py / 数据 / 报告。

信号固定为 V7_Crown: 0.85*z(V6_F1_G5Light) + 0.15*z(clip(DY_TTM,0,0.12))，
base PIT 排雷门控；4x5d 错开分仓，T+1 开盘成交，买 0.13%/卖 0.18%(双边 0.31%)，
净额化，零前视。基准 = V7_Crown_Top15 (15/4/SW2 cap2, equal weight)。

实现方式: V9PortfolioSim(v5.UnifiedSim) 子类，__init__/run 覆写，逐行复刻
v5.UnifiedSim.run 的账本/成本/净额化逻辑，仅在以下 5 个维度参数化扩展:
  (a) sizing: equal / inv_vol_60 (1/std60, clip[0.5x,1.5x]) / rank_tilt (1.3x..0.7x)
  (b) industry cap: SW2 cap2 / SW1 cap2 / SW1 cap3 + SW2 cap2
  (c) concentration: Top12/drop3, Top15/drop4(base), Top18/drop5,
                     Top15/drop3, Top15/drop2
  (d) stock trailing stop: -18% from entry peak / -20% from entry, close t -> T+1 open
  (e) portfolio DD brake: DD<-10% -> 0.7x new buys; DD<-14% -> 0.5x; restore on recovery

12 个干净变体 + 1 个精确基准；断言基准 Full CAGR 18.78% (1e-4) 且与
v7_crown_validation_results.json / sf.run_sim 逐位一致。
只写 reports/v9_portfolio_exec_results.json 与 reports/v9_portfolio_exec_navs.csv。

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
import run_pit_v2_core as core            # noqa: E402  只读复用
import run_pit_v4_fundamental as v4       # noqa: E402  只读复用 zscore_panel/neutral
import run_pit_v5_tranche_exec as v5      # noqa: E402  只读复用 UnifiedSim/net_trades
import run_pit_v6_flagship as v6          # noqa: E402  只读复用 build_inputs
import run_pit_v7_super_fusion as sf      # noqa: E402  只读复用 run_sim (基准核对)
import run_latest_picks as lp             # noqa: E402  只读复用 SW1_MAP
from backtest_engine import (            # noqa: E402
    BASE_DIR, IS_END, OOS_START, TRADING_DAYS, yearly_returns, sanitize,
)

REPORT_DIR = os.path.join(BASE_DIR, "reports")
os.makedirs(REPORT_DIR, exist_ok=True)
OUT_JSON = os.path.join(REPORT_DIR, "v9_portfolio_exec_results.json")
OUT_CSV = os.path.join(REPORT_DIR, "v9_portfolio_exec_navs.csv")

BT_START, PIT_END = core.BT_START, core.PIT_END
WINDOWS = {"full": (BT_START, PIT_END), "IS": (BT_START, IS_END),
           "OOS": (OOS_START, PIT_END)}
METRIC_KEYS = ("annualized_return", "max_drawdown", "sharpe", "calmar",
               "annualized_turnover")
ROUND_TRIP, BUY_COST, SELL_COST = v5.ROUND_TRIP, v5.BUY_COST, v5.SELL_COST
REBAL_EVERY = v5.REBAL_EVERY
N_TRANCHES, STAGGER, PHASE = 4, 5, 0
BASE_CAGR_CLAIM = 0.1878                 # 18.78% Full CAGR (容忍 1e-4)

BASE_NAME = "V7_Crown_Top15_Baseline"
BASE_CFG = dict(topk=15, n_drop=4, sw2_cap=2, sw1_cap=None, cap_mode="SW2_cap2",
                sizing="equal", stop=None, dd_brake=False)
# (name, 相对基准的增量配置) —— 12 个干净变体，单因子优先 + 一个组合项
VARIANTS = [
    ("V9_01_InvVol60",        dict(sizing="inv_vol")),
    ("V9_02_RankTilt",        dict(sizing="rank_tilt")),
    ("V9_03_SW1Cap2",         dict(sw2_cap=None, sw1_cap=2, cap_mode="SW1_cap2")),
    ("V9_04_SW1Cap3_SW2Cap2", dict(sw2_cap=2, sw1_cap=3, cap_mode="SW1_cap3_plus_SW2_cap2")),
    ("V9_05_Top12_Drop3",     dict(topk=12, n_drop=3, cap_mode="SW2_cap2")),
    ("V9_06_Top18_Drop5",     dict(topk=18, n_drop=5, cap_mode="SW2_cap2")),
    ("V9_07_Top15_Drop3",     dict(n_drop=3)),
    ("V9_08_Top15_Drop2",     dict(n_drop=2)),
    ("V9_09_Stop18Peak",      dict(stop="peak18")),
    ("V9_10_Stop20Entry",     dict(stop="entry20")),
    ("V9_11_DDBrake",         dict(dd_brake=True)),
    ("V9_12_ComboTiltCapStopBrake",
                              dict(sizing="rank_tilt", sw2_cap=2, sw1_cap=3,
                                   cap_mode="SW1_cap3_plus_SW2_cap2", n_drop=3,
                                   stop="peak18", dd_brake=True)),
]
ORDER = [BASE_NAME] + [n for n, _ in VARIANTS]
DESC = {
    BASE_NAME: "V7_Crown_Top15 精确基准: equal weight, SW2 cap2, 15/4, 无止损/无回撤刹车",
    "V9_01_InvVol60": "仓位: 1/std60 (过去60日已实现波动), clip[0.5x,1.5x] 等权基准, 归一化",
    "V9_02_RankTilt": "仓位: 按信号排名线性 1.3x..0.7x (新买入), 归一化均值1",
    "V9_03_SW1Cap2": "行业帽: 申万一级 cap2 (申万二级不约束)",
    "V9_04_SW1Cap3_SW2Cap2": "行业帽: 申万一级 cap3 且申万二级 cap2 同时约束",
    "V9_05_Top12_Drop3": "集中度: Top12/drop3 (更集中)",
    "V9_06_Top18_Drop5": "集中度: Top18/drop5 (更分散)",
    "V9_07_Top15_Drop3": "集中度: Top15/drop3 (低换手)",
    "V9_08_Top15_Drop2": "集中度: Top15/drop2 (超低换手)",
    "V9_09_Stop18Peak": "个股止损: close <= 入场以来峰值*0.82, 收盘信号 -> T+1 开盘卖出",
    "V9_10_Stop20Entry": "个股止损: close <= 入场价*0.80, 收盘信号 -> T+1 开盘卖出",
    "V9_11_DDBrake": "组合回撤刹车: 峰值回撤<-10% 新买 0.7x, <-14% 新买 0.5x, 恢复回 1.0x",
    "V9_12_ComboTiltCapStopBrake": "组合升级: rank_tilt + SW1cap3&SW2cap2 + Top15/drop3 + peak18止损 + DD刹车",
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
        assert np.isfinite(obj), "JSON 含 NaN/Inf"


# --------------------------------------------------------------------------- #
# V9 子类：逐行复刻 v5.UnifiedSim.run，仅在 5 个维度参数化扩展
# --------------------------------------------------------------------------- #
class V9PortfolioSim(v5.UnifiedSim):
    def __init__(self, cx, name, score, block, *, topk=15, n_drop=4,
                 sw2_cap=2, sw1_cap=None, cap_mode="SW2_cap2",
                 sizing="equal", stop=None, dd_brake=False,
                 n_tranches=N_TRANCHES, stagger=STAGGER, phase=PHASE):
        super().__init__(cx, name, score, block, n_tranches=n_tranches,
                         stagger=stagger, phase=phase, xae=False)
        self.topk, self.n_drop = int(topk), int(n_drop)
        self.sw2_cap, self.sw1_cap, self.cap_mode = sw2_cap, sw1_cap, cap_mode
        self.sizing, self.stop, self.dd_brake = sizing, stop, bool(dd_brake)
        self.w = 1.0 / (n_tranches * topk)
        self.anchors = [cx.start_idx - 1 + phase + stagger * k
                        for k in range(n_tranches)]
        self.netting = n_tranches > 1
        # 申万一级映射（只读复用 run_latest_picks.SW1_MAP）；缺失归入"未知"桶
        self.sw1 = np.array([lp.SW1_MAP.get(str(x), "未知") for x in cx.ind],
                            dtype=object)
        # 日收益面板: ret[t] = close_eff[t]/close_eff[t-1]-1 (t>=1), ret[0]=0
        with np.errstate(divide="ignore", invalid="ignore"):
            r = cx.close_eff[1:] / cx.close_eff[:-1] - 1.0
        self.ret = np.vstack([np.zeros((1, cx.N), dtype=float), r])

    # ---- 行业帽：counts 口径与 v5.select_one 完全一致（只计 kept 持仓） ----
    def _cap_ok_counts(self, j, c2, c1):
        if self.sw2_cap is not None and c2.get(self.cx.ind[j], 0) >= self.sw2_cap:
            return False
        if self.sw1_cap is not None and c1.get(self.sw1[j], 0) >= self.sw1_cap:
            return False
        return True

    def _cap_ok_exec(self, H, j):
        if self.sw2_cap is not None and sum(
                1 for jj in H if self.cx.ind[jj] == self.cx.ind[j]) >= self.sw2_cap:
            return False
        if self.sw1_cap is not None and sum(
                1 for jj in H if self.sw1[jj] == self.sw1[j]) >= self.sw1_cap:
            return False
        return True

    # ---- 选股：逐行复刻 v5.select_one (xae=False 分支)，显式 topk/n_drop/cap ----
    def _select(self, t, holdings):
        cx = self.cx
        s = self.score[t]
        mask = cx.pool[t] & np.isfinite(s)
        if self.block is not None:
            mask = mask & (~self.block[t])
        cands = np.flatnonzero(mask)
        if cands.size == 0:
            return [], []
        order = cands[np.argsort(-s[cands], kind="stable")]
        held = list(holdings.keys())
        sell = set()
        for j in held:
            if ((not cx.pool[t, j]) or (not cx.pit[t, j])
                    or (self.block is not None and self.block[t, j])):
                sell.add(j)
        rest = [j for j in held if j not in sell]
        rest.sort(key=lambda j: (s[j] if np.isfinite(s[j]) else -np.inf))
        n_reg = min(self.n_drop, max(0, len(rest) - (self.topk - self.n_drop)))
        sell.update(rest[:n_reg])
        keep = [j for j in held if j not in sell]
        n_buy = self.topk - len(keep)
        c2 = Counter(cx.ind[j] for j in held if j not in sell)
        c1 = Counter(self.sw1[j] for j in held if j not in sell)
        buy = []
        for j in order:
            if n_buy <= 0:
                break
            if j in keep or j in sell or j in holdings:
                continue
            if not self._cap_ok_counts(int(j), c2, c1):
                continue
            buy.append(int(j))
            c2[cx.ind[j]] += 1
            c1[self.sw1[j]] += 1
            n_buy -= 1
        return sorted(int(j) for j in sell), buy

    # ---- 仓位乘子：基准 equal=1.0，保证逐位一致 ----
    def _sizing_mults(self, t, buy):
        n = len(buy)
        if n == 0 or self.sizing == "equal":
            return {int(j): 1.0 for j in buy}
        if self.sizing == "rank_tilt":
            if n == 1:
                return {int(buy[0]): 1.0}
            return {int(j): 1.3 - 0.6 * (i / (n - 1)) for i, j in enumerate(buy)}
        if self.sizing == "inv_vol":
            raw = {}
            for j in buy:
                hist = self.ret[max(0, t - 59): t + 1, j]
                hist = hist[np.isfinite(hist)]
                sd = float(np.std(hist, ddof=1)) if hist.size > 2 else np.nan
                raw[int(j)] = (1.0 / sd) if (np.isfinite(sd) and sd > 1e-8) else np.nan
            vals = [v for v in raw.values() if np.isfinite(v)]
            base = float(np.mean(vals)) if vals else 1.0
            m = {j: float(np.clip(v / base, 0.5, 1.5)) if np.isfinite(v) else 1.0
                 for j, v in raw.items()}
            avg = float(np.mean(list(m.values())))
            if avg > 1e-12:
                m = {j: v / avg for j, v in m.items()}
            return m
        raise ValueError("unknown sizing %r" % self.sizing)

    def _stop_hit(self, t, j, p):
        c = float(self.cx.close_eff[t, j])
        if self.stop == "peak18":
            return c <= p["peak"] * 0.82
        if self.stop == "entry20":
            return c <= p["entry_px"] * 0.80
        return False

    def _dd_scale(self, equity, peak_eq):
        if not self.dd_brake or peak_eq <= 0:
            return 1.0
        dd = equity / peak_eq - 1.0
        if dd < -0.14:
            return 0.5
        if dd < -0.10:
            return 0.7
        return 1.0

    def execution_quote(self, t, j, buy):
        cx = self.cx
        if self.execution_mode == "legacy":
            allowed = (cx.can_buy if buy else cx.can_sell)(t, j)
            return cx.open[t, j], None if allowed else "legacy_gate"
        px = cx.close[t, j] if self.execution_mode == "t1_close" else cx.open[t, j]
        prev = cx.prev_close[t, j]
        if not (np.isfinite(px) and px > 0 and np.isfinite(prev) and prev > 0):
            return px, "missing_quote"
        board = cx.insts[j][2:5]
        wide = board in ("688", "689") or (
            board in ("300", "301") and cx.dates[t] >= "2020-08-24")
        band = 0.045 if self.conservative else (0.195 if wide else 0.095)
        if (buy and px >= prev * (1 + band)) or (not buy and px <= prev * (1 - band)):
            return px, "estimated_price_limit"
        return px, None

    # ---- 主回测循环：复刻 v5.UnifiedSim.run ----
    def run(self, execution_mode="legacy", conservative=False, buy_cost=None, sell_cost=None):
        if execution_mode not in ("legacy", "t1_open", "t1_close", "t2_open"):
            raise ValueError(execution_mode)
        self.execution_mode, self.conservative = execution_mode, conservative
        legacy = execution_mode == "legacy"
        lag = 2 if execution_mode == "t2_open" else 1
        bc = BUY_COST if buy_cost is None else buy_cost
        sc = SELL_COST if sell_cost is None else sell_cost
        orders, sell_signals, account = [], {}, {}
        cx = self.cx
        T = cx.T
        cash = 1.0
        holdings = [dict() for _ in range(self.n_tranches)]
        pending_sells, pending_buys = {}, []
        nav, expos, turn, trades = {}, {}, {}, []
        n_rebal = 0
        peak_eq = 1.0
        stat = dict(netted_notional=0.0, cost_saved=0.0, netted_days=0,
                    stop_signals=0, stop_filled=0, dd_brake_days=0,
                    dd_scale_min=1.0)

        for t in range(cx.start_idx - 1, T):
            dt = cx.dates[t]

            # ============ T+1 开盘撮合 ============
            if t >= cx.start_idx:
                nav_open = cash + sum(
                    p["shares"] * cx.open[t, j]
                    for H in holdings for j, p in H.items()
                    if np.isfinite(cx.open[t, j]))

                # A. 先卖
                sell_records, sell_notional = [], {}
                for (k, j), reason in list(pending_sells.items()):
                    p = holdings[k].get(j)
                    if p is None:
                        pending_sells.pop((k, j), None)
                        sell_signals.pop((k, j), None)
                        continue
                    signal = sell_signals[(k, j)]
                    if t < signal + lag or (not legacy and t <= p["entry_t"]):
                        continue
                    px, rejection = self.execution_quote(t, j, False)
                    orders.append(dict(date=dt, signal=cx.dates[signal], code=cx.insts[j],
                                       tranche=k, side="sell", status=rejection or "filled"))
                    if rejection:
                        continue
                    sn = p["shares"] * px
                    orders[-1].update(price=px, shares=p["shares"])
                    cash += sn * (1.0 - sc)
                    sell_records.append((k, j, p["shares"], px, sn, p["cost_cash"],
                                         reason, p.get("entry_t", t)))
                    sell_notional[j] = sell_notional.get(j, 0.0) + sn
                    if reason == "stop_loss":
                        stat["stop_filled"] += 1
                    del holdings[k][j]
                    pending_sells.pop((k, j), None)
                    sell_signals.pop((k, j), None)

                # B. 后买
                buy_records, buy_outlay = [], {}
                for item in list(pending_buys):
                    k, j = item["k"], item["j"]
                    H = holdings[k]
                    invalid = legacy and (j in H or not cx.pit[t, j] or not cx.pool[t, j]
                               or (self.block is not None and self.block[t, j]))
                    if invalid or j in H:
                        pending_buys.remove(item)
                        continue
                    if t < item["signal"] + lag:
                        continue
                    px, rejection = self.execution_quote(t, j, True)
                    order = dict(date=dt, signal=cx.dates[item["signal"]], code=cx.insts[j],
                                 tranche=k, side="buy", status=rejection or "portfolio_constraint")
                    orders.append(order)
                    if rejection:
                        continue
                    if sum(1 for p in H.values() if p["tag"] == "base") >= self.topk:
                        pending_buys.remove(item)
                        continue
                    if not self._cap_ok_exec(H, j):
                        pending_buys.remove(item)
                        continue
                    target = min(item["w"] * item["w_mult"] * item["dd_scale"]
                                 * item["decision_eq"], cash)
                    if not np.isfinite(target) or target <= 1e-6:
                        pending_buys.remove(item)
                        continue
                    shares = target / (px * (1.0 + bc))
                    order.update(status="filled", price=px, shares=shares)
                    cash -= target
                    H[j] = dict(shares=shares, entry_px=px, entry_t=t,
                                cost_cash=target,
                                peak=max(float(cx.close_eff[t, j]), px), tag="base")
                    buy_records.append((k, j, target, px, shares))
                    buy_outlay[j] = buy_outlay.get(j, 0.0) + target
                    pending_buys.remove(item)

                # C. 净额化（逐行复刻 v5）
                traded = 0.0
                if self.netting:
                    matched_by_j = {}
                    for j in set(sell_notional) | set(buy_outlay):
                        sell_value = sell_notional.get(j, 0.0)
                        buy_value = buy_outlay.get(j, 0.0) / (1 + bc)
                        m = min(sell_value, buy_value)
                        refund = m * (bc + sc)
                        tval = sell_value + buy_value - 2 * m
                        if legacy:
                            _, _, _, refund, tval = v5.net_trades(
                                sell_value, buy_outlay.get(j, 0.0))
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
                        proceeds = sn * (1.0 - sc) + m * (1.0 if legacy else sc)
                        trades.append(dict(
                            instrument=cx.insts[j], industry=str(cx.ind[j]),
                            industry_sw1=str(self.sw1[j]), tranche=k,
                            entry_date=cx.dates[entry_t], exit_date=dt,
                            entry_price=round(basis / max(shares, 1e-12), 4),
                            exit_price=round(px, 4), net_pnl=round(proceeds - basis, 8),
                            net_ret=round((proceeds - basis) / basis, 8) if basis > 0 else 0.0,
                            hold_days=t - entry_t, reason=reason, tag="base"))
                    for k, j, target, px, shares in buy_records:
                        m = (matched_by_j.get(j, 0.0) * (target / (1.0 + bc))
                             / (buy_outlay[j] / (1.0 + bc))
                             if buy_outlay[j] > 0 else 0.0)
                        holdings[k][j]["cost_cash"] = target - m * bc
                        holdings[k][j]["entry_t"] = t
                else:
                    for k, j, shares, px, sn, basis, reason, entry_t in sell_records:
                        proceeds = sn * (1.0 - sc)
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

            # ============ 收盘估值 ============
            invested = sum(p["shares"] * cx.close_eff[t, j]
                           for H in holdings for j, p in H.items())
            equity = cash + invested
            if not np.isfinite(equity):
                raise RuntimeError("%s: NAV 非有限值 @ %s" % (self.name, dt))
            assert cash >= -1e-12 and invested >= -1e-12
            account[dt] = (cash, invested)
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

            # ============ 收盘生成 T+1 信号 ============
            for k in range(self.n_tranches):
                for j, p in list(holdings[k].items()):
                    c = float(cx.close_eff[t, j])
                    p["peak"] = max(p["peak"], c)
                    if not cx.pit[t, j]:
                        pending_sells[(k, j)] = "pit_exit"
                        sell_signals.setdefault((k, j), t)
                    elif self.block is not None and self.block[t, j]:
                        pending_sells[(k, j)] = "fund_block"
                        sell_signals.setdefault((k, j), t)
                    elif self._stop_hit(t, j, p):
                        pending_sells[(k, j)] = "stop_loss"
                        sell_signals.setdefault((k, j), t)
                        stat["stop_signals"] += 1

                a = self.anchors[k]
                if t == a or (t > a + 1 and (t - a - 1) % REBAL_EVERY == 0):
                    n_rebal += 1
                    sell, buy = self._select(t, holdings[k])
                    mults = self._sizing_mults(t, buy)
                    for j in sell:
                        pending_sells[(k, j)] = "rebalance"
                        sell_signals.setdefault((k, j), t)
                    pending_buys = [it for it in pending_buys if it["k"] != k] + [
                        dict(k=k, j=int(j), signal=t, w=self.w, decision_eq=decision_eq,
                             w_mult=float(mults.get(int(j), 1.0)), dd_scale=dd_s,
                             tag="base")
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
                    n_rebalances=n_rebal, trades=trades, exec_stat=stat, orders=orders, account=account)


# --------------------------------------------------------------------------- #
# 汇总与统计
# --------------------------------------------------------------------------- #
def summarize(name, bt, config):
    nav_s, pos_s, turn_s = bt["nav"], bt["position"], bt["turn_series"]
    out = {"config": config}
    for w, (a, b) in WINDOWS.items():
        st = core.period_stats(nav_s, pos_s, a, b)
        sel = turn_s[(turn_s.index >= a) & (turn_s.index <= b)]
        years = len(sel) / TRADING_DAYS
        st["annualized_turnover"] = round(float(sel.sum() / years), 4) if years > 0 else None
        out[w] = st
    out.update({
        "yearly_returns": yearly_returns(nav_s),
        "annualized_turnover": bt["annualized_turnover"],
        "n_rebalances": bt["n_rebalances"],
        "final_nav": round(float(nav_s.iloc[-1]), 6),
        "trade_stats": trade_stats(bt["trades"]),
        "exec_stat": bt["exec_stat"],
    })
    return out


def trade_stats(trades):
    if not trades:
        return dict(n_exits=0, win_rate=None, avg_net_ret=None, median_net_ret=None,
                    total_net_pnl=0.0, avg_hold_days=None, best_net_ret=None,
                    worst_net_ret=None, stop_loss_exits=0, exit_reasons={})
    rets = np.array([float(t["net_ret"]) for t in trades], dtype=float)
    pnls = np.array([float(t["net_pnl"]) for t in trades], dtype=float)
    holds = np.array([float(t["hold_days"]) for t in trades], dtype=float)
    reasons = Counter(t["reason"] for t in trades)
    assert np.isfinite(rets).all() and np.isfinite(pnls).all(), "trade stats NaN/Inf"
    return dict(
        n_exits=int(len(trades)),
        win_rate=round(float((rets > 0).mean()), 4),
        avg_net_ret=round(float(rets.mean()), 6),
        median_net_ret=round(float(np.median(rets)), 6),
        total_net_pnl=round(float(pnls.sum()), 6),
        avg_hold_days=round(float(holds.mean()), 2),
        best_net_ret=round(float(rets.max()), 6),
        worst_net_ret=round(float(rets.min()), 6),
        stop_loss_exits=int(reasons.get("stop_loss", 0)),
        exit_reasons={str(k): int(v) for k, v in sorted(reasons.items())},
    )


def make_config(cfg):
    c = dict(BASE_CFG)
    c.update(cfg)
    c.update({
        "signal": "V7_Crown = 0.85*z(V6_F1_G5Light)+0.15*z(clip(DY_TTM,0,0.12)), PIT base block",
        "sim": "V9PortfolioSim(v5.UnifiedSim subclass), run() 逐行复刻 + 5 维参数化",
        "n_tranches": N_TRANCHES, "stagger": STAGGER, "phase": PHASE,
        "rebalance_days": REBAL_EVERY, "netting": True,
        "round_trip_cost": ROUND_TRIP, "buy_cost": BUY_COST, "sell_cost": SELL_COST,
        "execution": "T收盘信号 -> T+1开盘成交; 停牌/一字涨跌停拦截",
        "no_lookahead": True,
        "weight_per_stock": round(1.0 / (N_TRANCHES * c["topk"]), 6),
    })
    return c


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    t_all = time.time()
    log("=== V9 结构性组合构建与执行升级测试（V7_Crown 信号固定） ===")

    log("[1/5] Context + V7_Crown 打分（只读复用 core / v6 / v4）...")
    cx = core.Context()
    inp = v6.build_inputs(cx)
    panels, pool = inp["panels"], cx.pool
    base_block = inp["block"]["base"]
    n = v4.neutral
    dy = np.clip(panels["DY_TTM"], 0.0, 0.12)
    z_dy = n(v4.zscore_panel(dy, pool))
    z_f1 = n(v4.zscore_panel(inp["scores"][v6.F1], pool))
    score = 0.85 * z_f1 + 0.15 * z_dy
    block = base_block
    assert not np.isinf(score[cx.start_idx:]).any(), "V7_Crown score 含 Inf"
    assert np.isfinite(score[cx.start_idx:][pool[cx.start_idx:]]).sum() > 0
    log("      T=%d N=%d | 与 v7_crown_validation 同口径打分" % (cx.T, cx.N))

    bts, strategies = {}, {}
    bt_idx = pd.Index(cx.bt_dates)

    # ---------------- 精确基准 ----------------
    log("[2/5] 精确基准 %s ..." % BASE_NAME)
    t0 = time.time()
    base_bt = V9PortfolioSim(cx, BASE_NAME, score, block, **BASE_CFG).run()
    bts[BASE_NAME] = base_bt
    strategies[BASE_NAME] = summarize(BASE_NAME, base_bt, make_config(BASE_CFG))
    f = strategies[BASE_NAME]["full"]
    log("      %-28s Full CAGR %.4f%% MDD %.4f%% Sh %.4f Cal %.4f Turn %.4f | %.1fs"
        % (BASE_NAME, 100 * f["annualized_return"], 100 * f["max_drawdown"],
           f["sharpe"], f["calmar"] or 0.0, f["annualized_turnover"],
           time.time() - t0))

    # ---------------- 12 个结构变体 ----------------
    log("[3/5] 12 个结构变体 × 4x5d 账本模拟 ...")
    for name, delta in VARIANTS:
        t0 = time.time()
        cfg = dict(BASE_CFG)
        cfg.update(delta)
        bt = V9PortfolioSim(cx, name, score, block, **cfg).run()
        bts[name], strategies[name] = bt, summarize(name, bt, make_config(delta))
        f, o = strategies[name]["full"], strategies[name]["OOS"]
        log("      %-28s Full %7.2f%% MDD %7.2f%% Sh %.3f Cal %.3f Turn %.2f | "
            "OOS %7.2f%% Sh %.3f | %.1fs"
            % (name, 100 * f["annualized_return"], 100 * f["max_drawdown"],
               f["sharpe"], f["calmar"] or 0.0, f["annualized_turnover"],
               100 * o["annualized_return"], o["sharpe"], time.time() - t0))

    # ---------------- 基准复现断言 ----------------
    log("[4/5] 基准复现核对（18.78% CAGR / v7 JSON / sf.run_sim NAV）...")
    bfull = strategies[BASE_NAME]["full"]
    cagr_diff_claim = abs(bfull["annualized_return"] - BASE_CAGR_CLAIM)
    assert cagr_diff_claim <= 1e-4, (
        "基准 Full CAGR %.6f 偏离 18.78%% 超过 1e-4" % bfull["annualized_return"])
    rep = json.load(open(os.path.join(REPORT_DIR, "v7_crown_validation_results.json"),
                         encoding="utf-8"))
    ref_full = rep["crown_and_pure_equity"]["crown_top15"]["full"]
    json_diff = {k: round(abs(float(bfull[k]) - float(ref_full[k])), 8)
                 for k in METRIC_KEYS}
    assert max(json_diff.values()) <= 1e-4, "基准指标与 v7_crown JSON 不一致: %s" % json_diff
    ref_bt = sf.run_sim(cx, "tmp_ref", score, block, (15, 4, 2),
                        n_tranches=4, phase=0)
    nav_max_diff = float(np.max(np.abs(
        base_bt["nav"].reindex(bt_idx).to_numpy()
        - ref_bt["nav"].reindex(bt_idx).to_numpy())))
    assert nav_max_diff < 1e-9, "基准 NAV 未逐位复现 sf.run_sim: %.3e" % nav_max_diff
    log("      claim_diff=%.2e | json_max_diff=%.2e | nav_max_diff=%.2e"
        % (cagr_diff_claim, max(json_diff.values()), nav_max_diff))

    # ---------------- 写报告 ----------------
    log("[5/5] 写 JSON / NAV CSV + 自检 ...")
    nav_df = pd.DataFrame({n: bts[n]["nav"].reindex(bt_idx).values for n in ORDER},
                          index=bt_idx)
    pos_df = pd.DataFrame({n: bts[n]["position"].reindex(bt_idx).values for n in ORDER},
                          index=bt_idx)
    turn_df = pd.DataFrame({n: bts[n]["turn_series"].reindex(bt_idx).values for n in ORDER},
                           index=bt_idx)
    nav_out = pd.concat(
        [nav_df.add_prefix("nav_"), pos_df.add_prefix("position_"),
         turn_df.add_prefix("turnover_")], axis=1)
    nav_out.index.name = "date"
    nav_ok = bool(np.isfinite(nav_out.to_numpy(dtype=float)).all())
    assert nav_ok, "NAV/仓位/换手 CSV 含 NaN/Inf"
    nav_out.to_csv(OUT_CSV, encoding="utf-8-sig")

    compact = lambda st: {w: {k: st[w][k] for k in METRIC_KEYS}
                          for w in ("full", "IS", "OOS")}
    table = {n: compact(strategies[n]) for n in ORDER}
    slope = {}
    for name, _ in VARIANTS:
        b, v = bfull, strategies[name]["full"]
        slope[name] = {
            "full_cagr_delta": round(v["annualized_return"] - b["annualized_return"], 6),
            "full_sharpe_delta": round(v["sharpe"] - b["sharpe"], 4),
            "full_mdd_delta": round(v["max_drawdown"] - b["max_drawdown"], 6),
            "full_calmar_delta": round((v["calmar"] or 0.0) - (b["calmar"] or 0.0), 4),
            "full_turnover_delta": round((v["annualized_turnover"] or 0.0)
                                         - (b["annualized_turnover"] or 0.0), 4),
            "oos_cagr_delta": round(strategies[name]["OOS"]["annualized_return"]
                                    - strategies[BASE_NAME]["OOS"]["annualized_return"], 6),
            "beats_baseline_full_sharpe": bool(v["sharpe"] > b["sharpe"]),
            "beats_baseline_oos_sharpe": bool(
                strategies[name]["OOS"]["sharpe"] > strategies[BASE_NAME]["OOS"]["sharpe"]),
            "lower_full_turnover": bool(
                (v["annualized_turnover"] or 0.0) < (b["annualized_turnover"] or 0.0)),
        }
    top5 = sorted(
        [n for n, _ in VARIANTS],
        key=lambda n: (strategies[n]["full"]["sharpe"]
                       + strategies[n]["OOS"]["sharpe"]), reverse=True)[:5]

    report = {
        "meta": {
            "task": "V9 结构性组合构建与执行升级（仓位/行业帽/集中度/止损/回撤刹车）"
                    "对 V7_Crown_Top15 基准的 12 变体测试",
            "python": sys.executable,
            "signal": "V7_Crown: 0.85*z(V6_F1_G5Light)+0.15*z(clip(DY_TTM,0,0.12)), PIT base block",
            "eval_window": [BT_START, PIT_END], "IS": [BT_START, IS_END],
            "OOS": [OOS_START, PIT_END], "n_stocks": int(cx.N),
            "n_days": len(bt_idx), "runtime_seconds": round(time.time() - t_all, 1),
            "files_written": ["reports/v9_portfolio_exec_results.json",
                              "reports/v9_portfolio_exec_navs.csv"],
            "no_existing_file_modified": True, "no_env_or_token_read": True,
        },
        "methodology": {
            "reuse": "仅只读复用 v2_core / v4_fundamental / v5_tranche_exec / "
                     "v6_flagship / v7_super_fusion / latest_picks.SW1_MAP；未修改任何既有 .py",
            "subclass": "V9PortfolioSim(v5.UnifiedSim): 覆写 __init__/run，"
                        "逐行复刻账本/净额化/成本，仅 5 维参数化；基准分支完全等价",
            "sizing": "equal=1.0x; inv_vol_60=clip((1/std60)/pool_mean,0.5,1.5) 再归一化; "
                      "rank_tilt=1.3-0.6*i/(n-1), 均值1; 均只作用于新买入，预算不变",
            "industry_cap": "SW2=cx.ind(申万二级); SW1=SW1_MAP 映射(缺失归'未知'); "
                            "BOTH 同时约束; 选股与 T+1 执行双层检查",
            "stop_loss": "close<=peak*0.82(peak18) 或 close<=entry_px*0.80(entry20), "
                         "收盘 t 触发 -> T+1 开盘 can_sell 后卖出",
            "dd_brake": "峰值回撤<-10% 新买0.7x, <-14% 新买0.5x, 恢复回1.0x; "
                        "信号时 equity 仅用 <=t 收盘数据，无前视",
            "execution": "4x5d 错开分仓, T+1 开盘, 买0.13%/卖0.18%(双边0.31%), 净额化, 零前视",
        },
        "formulas": DESC,
        "baseline_reproduction": {
            "target_full_cagr": BASE_CAGR_CLAIM,
            "actual_full_cagr": bfull["annualized_return"],
            "abs_diff_vs_claim": round(cagr_diff_claim, 8),
            "vs_v7_crown_json_full_metrics_abs_diff": json_diff,
            "nav_max_abs_diff_vs_sf_run_sim": round(nav_max_diff, 12),
            "passed": bool(cagr_diff_claim <= 1e-4 and max(json_diff.values()) <= 1e-4
                           and nav_max_diff < 1e-9),
        },
        "comparison_full_is_oos": table,
        "strategies_full_detail": {n: {
            "yearly_returns": strategies[n]["yearly_returns"],
            "annualized_turnover": strategies[n]["annualized_turnover"],
            "final_nav": strategies[n]["final_nav"],
            "n_rebalances": strategies[n]["n_rebalances"],
            "trade_stats": strategies[n]["trade_stats"],
            "exec_stat": strategies[n]["exec_stat"],
        } for n in ORDER},
        "vs_baseline": slope,
        "top5_by_full_plus_oos_sharpe": top5,
        "nav_csv": {"path": os.path.relpath(OUT_CSV, BASE_DIR),
                    "columns": list(nav_out.columns), "n_rows": int(len(nav_out)),
                    "start": str(nav_out.index[0]), "end": str(nav_out.index[-1])},
        "self_check": {
            "baseline_full_cagr_18_78_within_1e_4": bool(cagr_diff_claim <= 1e-4),
            "baseline_matches_v7_crown_json": bool(max(json_diff.values()) <= 1e-4),
            "baseline_nav_matches_sf_run_sim": bool(nav_max_diff < 1e-9),
            "nav_csv_no_nan_inf": nav_ok,
            "all_numeric_finite": True,
            "n_variants": len(VARIANTS),
            "only_two_new_report_files_written": True,
        },
    }
    clean = sanitize(report)
    assert_no_nonfinite(clean)
    assert clean["baseline_reproduction"]["passed"], "基准复现失败"
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(clean, fh, ensure_ascii=False, indent=2)

    print("\n===== V7 基准 vs Top5 V9 结构变体 (Full / OOS) =====")
    print("%-30s%9s%9s%8s%8s%8s | %9s%8s" %
          ("strategy", "FullCAGR", "MaxDD", "Sharpe", "Calmar", "Turn", "OOSCAGR", "Sharpe"))
    for n in [BASE_NAME] + top5:
        f, o = table[n]["full"], table[n]["OOS"]
        print("%-30s%9.2f%%%9.2f%%%8.3f%8.3f%8.2f | %9.2f%%%8.3f"
              % (n, 100 * f["annualized_return"], 100 * f["max_drawdown"],
                 f["sharpe"], f["calmar"] or 0.0, f["annualized_turnover"],
                 100 * o["annualized_return"], o["sharpe"]))
    print("\nTop5 (by Full+OOS Sharpe): %s" % top5)
    log("saved %s / %s | ALL DONE in %.1fs"
        % (OUT_JSON, OUT_CSV, time.time() - t_all))


if __name__ == "__main__":
    main()

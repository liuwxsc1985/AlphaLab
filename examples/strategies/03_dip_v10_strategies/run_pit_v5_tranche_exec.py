#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
PIT-1800 V5: 4x5d 分仓滚动调仓 (Scheme 09) + XAE 执行优化 (Scheme 20)
================================================================================
新建独立脚本；只读复用 run_pit_v2_core / run_pit_v3_factors / run_pit_v4_fundamental，
不修改任何已有 .py 文件 / 报告。标的为纯股票冠军 V4_Fund_Filter_Base
(= PIT 排雷门控 + Base 分位分, 20 交易日单期调仓 Top20/drop6, 行业<=2, 双边 0.31%)。

三项工作
--------
(1) 复现 V4_Fund_Filter_Base 单期 20d 调仓；并在 20 个单期起始相位 (delta=0..19)
    上计算 Full CAGR / Sharpe 的 min/median/max/std，量化 "timing luck"。
(2) V5_Tranche_4x5d：4 个等权子组合 (各 25% 资金)，彼此错开 5 个交易日，
    各自每 20d 调仓。全部子组合在同一 cash/share 账本上撮合：同一天
    不同子组合对同一只股票的买/卖先净额化，净额部分不重复计成本；
    只有实际净买卖的股份按 0.13% 买 / 0.18% 卖 (双边 0.31%) 收费。
(3) V5_Tranche_4x5d_XAE：在 (2) 之上加两条执行优化规则：
    (a) T+1 开盘目标买不可成交 (涨停/停牌/掉出门控) -> 从信号时排名 21+ 的
        备选池 substitutes，仍不可成交则挂单，最多再重试 TTL=2 天；
    (b) 迟滞 / 最小 delta 过滤：持仓若仍在 Top-25 内，或其权重相对目标 5%
        偏离 < 1.5%，则保留不卖，削减冗余微换手。

输出：reports/pit_v5_tranche_exec_results.json 与 reports/pit_v5_tranche_exec_nav.csv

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
import run_pit_v2_core as core           # noqa: E402  只读复用
import run_pit_v3_factors as v3          # noqa: E402  只读复用
import run_pit_v4_fundamental as v4      # noqa: E402  只读复用
from backtest_engine import (            # noqa: E402
    BASE_DIR, IS_END, OOS_START, TRADING_DAYS, yearly_returns, sanitize,
)

REPORT_DIR = os.path.join(BASE_DIR, "reports")
os.makedirs(REPORT_DIR, exist_ok=True)

BT_START, PIT_END = core.BT_START, core.PIT_END
WINDOWS = {"full": (BT_START, PIT_END), "IS": (BT_START, IS_END),
           "OOS": (OOS_START, PIT_END)}

ROUND_TRIP = core.BUY_COST + core.SELL_COST          # 0.0031
BUY_SHARE = core.BUY_COST / ROUND_TRIP               # 0.13 / 0.31
BUY_COST = ROUND_TRIP * BUY_SHARE                    # 0.0013
SELL_COST = ROUND_TRIP * (1.0 - BUY_SHARE)           # 0.0018

TOPK, N_DROP, IND_CAP, REBAL_EVERY = 20, 6, 2, 20
N_TRANCHES, TRANCHE_STAGGER = 4, 5

# ---- XAE (Scheme 20) 固定超参，不调参 ----
XAE_TTL = 2                 # T+1 失败后最多再重试 2 天 (T+2, T+3)
XAE_RESERVE_N = 40          # 信号时预存排名 21+ 的备选 (rank 21..60)
XAE_HYST_TOP = 25           # 迟滞带：仍在 Top-25 内则保留
XAE_MIN_DELTA = 0.015       # 最小 delta：|当前权重 - 5%| < 1.5% 则不动

STRATS = {
    "single": "V4_Fund_Filter_Base",
    "tranche": "V5_Tranche_4x5d",
    "xae": "V5_Tranche_4x5d_XAE",
}
ORDER = [STRATS["single"], STRATS["tranche"], STRATS["xae"]]


def log(*args):
    print("[%s]" % time.strftime("%H:%M:%S"), *args, flush=True)


# --------------------------------------------------------------------------- #
# 1. 净额化工具（同一 cash/share 账本上，同一天同股买卖对冲，避免重复计成本）
# --------------------------------------------------------------------------- #
def net_trades(sell_notional, buy_outlay):
    """净额化一只股票当天的卖/买。

    sell_notional : 卖出价格名义额 = shares * open  (V4 口径，未扣卖成本)
    buy_outlay    : 买入现金支出 = target (已含买成本；V4 口径)
    返回 (matched, ext_sell, ext_buy_outlay, cash_refund, traded)
      matched         : 内部Transfer的价格名义额 (不收费)
      cash_refund     : 因净额化而返还的双向成本 = matched * 0.31%
      traded          : 计入换手率的净成交额 (不再双计)
    """
    buy_price = buy_outlay / (1.0 + BUY_COST)
    matched = min(sell_notional, buy_price)
    ext_sell = sell_notional - matched
    ext_buy_outlay = buy_outlay - matched * (1.0 + BUY_COST)
    cash_refund = matched * ROUND_TRIP
    return matched, ext_sell, ext_buy_outlay, cash_refund, ext_sell + ext_buy_outlay


def netting_self_test():
    """纯函数自证：净额部分零成本/零双计，非净额部分仍按 0.31% 收费。"""
    a = net_trades(100.0, 100.0 * (1.0 + BUY_COST))
    b = net_trades(100.0, 60.0 * (1.0 + BUY_COST))
    c = net_trades(0.0, 100.0 * (1.0 + BUY_COST))
    ok = (abs(a[0] - 100.0) < 1e-9 and abs(a[1]) < 1e-9 and abs(a[2]) < 1e-9
          and abs(a[3] - 0.31) < 1e-9 and abs(a[4]) < 1e-9
          and abs(b[0] - 60.0) < 1e-9 and abs(b[1] - 40.0) < 1e-9
          and abs(b[4] - 40.0) < 1e-9
          and abs(c[0]) < 1e-9 and abs(c[4] - 100.0 * (1.0 + BUY_COST)) < 1e-9)
    return bool(ok), {"full_net": a, "partial_net": b, "buy_only": c}


# --------------------------------------------------------------------------- #
# 2. 选股（逐行复刻 v4.V4Sim.select；XAE 分支加迟滞/最小delta + 备选池）
# --------------------------------------------------------------------------- #
def select_one(cx, score, block, t, holdings, eq_k, topk=TOPK, n_drop=N_DROP,
               cap=IND_CAP, xae=False):
    """返回 (sorted_sell, buy_list, reserve_list)。holdings = {j: pos} (单一子组合)。"""
    s = score[t]
    mask = cx.pool[t] & np.isfinite(s)
    if block is not None:
        mask = mask & (~block[t])
    cands = np.flatnonzero(mask)
    if cands.size == 0:
        return [], [], []
    order = cands[np.argsort(-s[cands], kind="stable")]
    rank = {int(j): i + 1 for i, j in enumerate(order)}

    held = list(holdings.keys())
    sell = set()
    for j in held:
        if (not cx.pool[t, j]) or (not cx.pit[t, j]) or (block is not None and block[t, j]):
            sell.add(j)
    rest = [j for j in held if j not in sell]
    rest.sort(key=lambda j: (s[j] if np.isfinite(s[j]) else -np.inf))

    if xae:
        # (b) 迟滞 / 最小 delta 过滤：Top-25 内 或 权重偏离目标 < 1.5% -> 保留
        keep_extra = set()
        target_w = 1.0 / topk
        for j in rest:
            w_now = (holdings[j]["shares"] * cx.close_eff[t, j] / eq_k) if eq_k > 0 else 0.0
            if rank.get(int(j), 10 ** 9) <= XAE_HYST_TOP or abs(w_now - target_w) < XAE_MIN_DELTA:
                keep_extra.add(j)
        sell.update(set(rest) - keep_extra)
        n_reg = None
    else:
        n_reg = min(n_drop, max(0, len(rest) - (topk - n_drop)))
        sell.update(rest[:n_reg])

    keep = [j for j in held if j not in sell]
    n_buy = topk - len(keep)
    counts = Counter(cx.ind[j] for j in held if j not in sell)
    buy = []
    for j in order:
        if n_buy <= 0:
            break
        if j in keep or j in sell or j in holdings:
            continue
        if counts[cx.ind[j]] >= cap:
            continue
        buy.append(int(j))
        counts[cx.ind[j]] += 1
        n_buy -= 1
    # (a) 备选：排名 21+ 且未被本组合占满行业的合规股票，供开盘 substitute
    reserve = []
    if xae:
        for j in order:
            jj = int(j)
            if jj in keep or jj in sell or jj in buy or jj in holdings:
                continue
            if rank[jj] <= topk:
                continue
            if counts[cx.ind[jj]] >= cap:
                continue
            reserve.append(jj)
            if len(reserve) >= XAE_RESERVE_N:
                break
    return sorted(int(j) for j in sell), buy, reserve


# --------------------------------------------------------------------------- #
# 3. 统一账本模拟器：单期 / 4x5d 分仓 / 分仓+XAE
# --------------------------------------------------------------------------- #
class UnifiedSim:
    def __init__(self, cx, name, score, block, n_tranches=1, stagger=5,
                 phase=0, xae=False):
        cx = self.cx = cx
        self.name, self.score, self.block = name, score, block
        self.n_tranches, self.stagger, self.phase, self.xae = n_tranches, stagger, phase, xae
        self.topk, self.cap = TOPK, IND_CAP
        self.w = 1.0 / (n_tranches * TOPK)
        self.netting = n_tranches > 1                  # 单期严格复刻 V4，不做净额化
        # 每个子组合的调仓锚点：tranche0 = start_idx-1+phase，k 顺延 5k 天
        self.anchors = [cx.start_idx - 1 + phase + stagger * k for k in range(n_tranches)]

    def _blocked(self, t, j):
        return self.block is not None and bool(self.block[t, j])

    def _eligible_buy(self, t, k, j, tranche_holdings):
        cx = self.cx
        if j in tranche_holdings or not cx.pit[t, j] or not cx.pool[t, j]:
            return False
        if self._blocked(t, j):
            return False
        if sum(1 for jj in tranche_holdings if cx.ind[jj] == cx.ind[j]) >= self.cap:
            return False
        return True

    def _find_substitute(self, t, k, item, tranche_holdings):
        """(a) 从信号时 rank 21+ 备选中挑当日可成交者替代目标买单。"""
        cx = self.cx
        for j in item.get("reserve", []):
            if not self._eligible_buy(t, k, j, tranche_holdings):
                continue
            if not cx.can_buy(t, j):
                continue
            item["j"] = j
            item["substituted"] += 1
            return True
        return False

    def run(self):
        cx = self.cx
        T = cx.T
        cash = 1.0
        holdings = [dict() for _ in range(self.n_tranches)]   # per-tranche {j: pos}
        pending_sells = {}                                    # (k,j) -> reason
        pending_buys = []                                     # list of items
        nav, expos, turn, trades = {}, {}, {}, []
        n_rebal = 0
        stat = dict(substituted=0, queued_days=0, ttl_dropped=0,
                    netted_notional=0.0, cost_saved=0.0,
                    buy_attempts=0, buy_fail_canbuy=0, buy_fail_invalid=0,
                    substitute_calls=0, netted_days=0)

        for t in range(cx.start_idx - 1, T):
            dt = cx.dates[t]

            # ================= T+1 开盘撮合 =================
            if t >= cx.start_idx:
                nav_open = cash + sum(
                    p["shares"] * cx.open[t, j]
                    for H in holdings for j, p in H.items()
                    if np.isfinite(cx.open[t, j]))

                # ---------- A. 先卖（V4 顺序：先卖后买） ----------
                sell_records = []       # (k, j, shares, px, price_notional, cost_cash, reason, entry_t)
                sell_notional = {}      # j -> price notional
                for (k, j), reason in list(pending_sells.items()):
                    p = holdings[k].get(j)
                    if p is None:
                        pending_sells.pop((k, j), None)
                        continue
                    if not cx.can_sell(t, j):
                        continue                              # 跌停/停牌 -> 次日重试
                    px = float(cx.open[t, j])
                    sn = p["shares"] * px
                    cash += sn * (1.0 - SELL_COST)            # 先按全额收费，净额化后返还
                    sell_records.append((k, j, p["shares"], px, sn, p["cost_cash"], reason,
                                         p.get("entry_t", t)))
                    sell_notional[j] = sell_notional.get(j, 0.0) + sn
                    del holdings[k][j]
                    pending_sells.pop((k, j), None)

                # ---------- B. 后买 ----------
                buy_records = []        # (k, j, target, px, shares)
                buy_outlay = {}         # j -> cash outlay
                for item in list(pending_buys):
                    k, j = item["k"], item["j"]
                    H = holdings[k]
                    stat["buy_attempts"] += 1
                    # 目标失效检查
                    invalid = (j in H or not cx.pit[t, j] or not cx.pool[t, j]
                               or self._blocked(t, j))
                    if invalid and self.xae:
                        stat["buy_fail_invalid"] += 1
                        stat["substitute_calls"] += 1
                        if self._find_substitute(t, k, item, H):
                            stat["substituted"] += 1
                            j = item["j"]
                            invalid = False
                        else:
                            item["ttl"] -= 1
                            stat["queued_days"] += 1
                            if item["ttl"] < 0:
                                stat["ttl_dropped"] += 1
                                pending_buys.remove(item)
                            continue
                    elif invalid:
                        pending_buys.remove(item)
                        continue
                    if not cx.can_buy(t, j):
                        stat["buy_fail_canbuy"] += 1
                        if self.xae:
                            stat["substitute_calls"] += 1
                            if self._find_substitute(t, k, item, H):
                                stat["substituted"] += 1
                                j = item["j"]
                            else:
                                item["ttl"] -= 1
                                stat["queued_days"] += 1
                                if item["ttl"] < 0:
                                    stat["ttl_dropped"] += 1
                                    pending_buys.remove(item)
                            continue
                        continue                              # 非 XAE：次日重试
                    if sum(1 for p in H.values() if p["tag"] == "base") >= self.topk:
                        pending_buys.remove(item)
                        continue
                    if sum(1 for jj in H if cx.ind[jj] == cx.ind[j]) >= self.cap:
                        pending_buys.remove(item)
                        continue
                    px = float(cx.open[t, j])
                    target = min(item["w"] * item["decision_eq"], cash)
                    if not np.isfinite(target) or target <= 1e-6:
                        pending_buys.remove(item)
                        continue
                    shares = target / (px * (1.0 + BUY_COST))
                    cash -= target
                    H[j] = dict(shares=shares, entry_px=px, entry_t=t,
                                cost_cash=target, peak=max(float(cx.close_eff[t, j]), px),
                                tag="base")
                    buy_records.append((k, j, target, px, shares))
                    buy_outlay[j] = buy_outlay.get(j, 0.0) + target
                    pending_buys.remove(item)

                # ---------- C. 净额化：同股当天买卖对冲，返还双方成本 ----------
                traded = 0.0
                if self.netting:
                    matched_by_j = {}
                    for j in set(sell_notional) | set(buy_outlay):
                        m, _, _, refund, tval = net_trades(sell_notional.get(j, 0.0),
                                                           buy_outlay.get(j, 0.0))
                        if m > 0:
                            cash += refund
                            stat["netted_notional"] += m
                            stat["cost_saved"] += refund
                            stat["netted_days"] += 1
                            matched_by_j[j] = m
                        traded += tval
                    # 按名义额比例把 matched 分摊到每笔卖/买，修正单笔 P&L / 成本基础
                    for k, j, shares, px, sn, basis, reason, entry_t in sell_records:
                        m = matched_by_j.get(j, 0.0) * (sn / sell_notional[j]) if sell_notional[j] > 0 else 0.0
                        proceeds = sn * (1.0 - SELL_COST) + m
                        trades.append(dict(instrument=cx.insts[j], industry=str(cx.ind[j]),
                                           tranche=k, entry_date=cx.dates[entry_t],
                                           exit_date=dt, entry_price=round(basis / max(shares, 1e-12), 4),
                                           exit_price=round(px, 4), net_pnl=proceeds - basis,
                                           net_ret=(proceeds - basis) / basis if basis > 0 else 0.0,
                                           hold_days=t - entry_t, reason=reason, tag="base"))
                    for k, j, target, px, shares in buy_records:
                        m = matched_by_j.get(j, 0.0) * (target / (1.0 + BUY_COST)) / (
                            buy_outlay[j] / (1.0 + BUY_COST)) if buy_outlay[j] > 0 else 0.0
                        holdings[k][j]["cost_cash"] = target - m * BUY_COST
                        holdings[k][j]["entry_t"] = t
                else:
                    for k, j, shares, px, sn, basis, reason, entry_t in sell_records:
                        proceeds = sn * (1.0 - SELL_COST)
                        trades.append(dict(instrument=cx.insts[j], industry=str(cx.ind[j]),
                                           tranche=k, entry_date=cx.dates[entry_t], exit_date=dt,
                                           entry_price=round(basis / max(shares, 1e-12), 4),
                                           exit_price=round(px, 4), net_pnl=proceeds - basis,
                                           net_ret=(proceeds - basis) / basis if basis > 0 else 0.0,
                                           hold_days=t - entry_t, reason=reason, tag="base"))
                    traded = sum(r[4] for r in sell_records) + sum(r[2] for r in buy_records)

                turn[dt] = traded / nav_open if nav_open > 0 else 0.0

            # ================= 收盘估值 =================
            invested = sum(p["shares"] * cx.close_eff[t, j]
                           for H in holdings for j, p in H.items())
            equity = cash + invested
            if not np.isfinite(equity):
                raise RuntimeError("%s: NAV 非有限值 @ %s" % (self.name, dt))
            nav[dt] = equity
            expos[dt] = invested / equity if equity > 0 else 0.0
            decision_eq = float(equity)
            if t == T - 1:
                break

            # ================= 收盘生成 T+1 信号 =================
            for k in range(self.n_tranches):
                for j, p in list(holdings[k].items()):
                    c = float(cx.close_eff[t, j])
                    p["peak"] = max(p["peak"], c)
                    if not cx.pit[t, j]:
                        pending_sells[(k, j)] = "pit_exit"
                    elif self._blocked(t, j):
                        pending_sells[(k, j)] = "fund_block"

                a = self.anchors[k]
                # V4 精确口径：首建在 anchor(=start_idx-1+...)，其后为 anchor+21+20m
                # 即 (t - a - 1) % 20 == 0 且 t > a；k/相位仅整体平移该网格。
                if t == a or (t > a + 1 and (t - a - 1) % REBAL_EVERY == 0):
                    n_rebal += 1
                    eq_k = decision_eq / self.n_tranches
                    sell, buy, reserve = select_one(
                        cx, self.score, self.block, t, holdings[k], eq_k, xae=self.xae)
                    for j in sell:
                        pending_sells[(k, j)] = "rebalance"
                    pending_buys = [it for it in pending_buys if it["k"] != k] + [
                        dict(k=k, j=int(j), w=self.w, tag="base",
                             decision_eq=decision_eq, ttl=XAE_TTL if self.xae else None,
                             substituted=0, reserve=reserve if self.xae else [])
                        for j in buy]

        nav_s = pd.Series(nav).sort_index()
        pos_s = pd.Series(expos).sort_index()
        if nav_s.isna().any() or not np.isfinite(nav_s.to_numpy(dtype=float)).all():
            raise RuntimeError("%s: 净值序列含 NaN/Inf" % self.name)
        years = len(cx.bt_dates) / TRADING_DAYS
        turn_s = pd.Series(turn).reindex(cx.bt_dates).fillna(0.0)
        return dict(nav=nav_s, position=pos_s, turn_series=turn_s,
                    annualized_turnover=round(float(turn_s.sum() / years), 4),
                    n_rebalances=n_rebal, trades=trades, xae_stat=stat)


# --------------------------------------------------------------------------- #
# 4. 汇总 / 相位离散度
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
        "xae_stat": bt["xae_stat"],
    })
    return out


def dispersion(values):
    a = np.asarray(values, dtype=float)
    return {"min": round(float(a.min()), 6),
            "median": round(float(np.median(a)), 6),
            "max": round(float(a.max()), 6),
            "std": round(float(a.std(ddof=0)), 6),
            "values": [round(float(x), 6) for x in a]}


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
# 5. Main
# --------------------------------------------------------------------------- #
def main():
    t_all = time.time()
    log("[1/7] 构建 Context（只读复用 run_pit_v2_core.Context）...")
    cx = core.Context()

    log("[2/7] 构建 PIT 基本面排雷门控（只读复用 run_pit_v4_fundamental）...")
    panels, block, fund_audit = v4.build_fund_panels(cx)
    log("[3/7] 计算 Base 分位分（只读复用 run_pit_v3_factors.build_scores）...")
    pv_scores, _pvd = v3.build_scores(cx)
    score = pv_scores["base"]                 # == v4 scores["base"]，逐行一致

    n_rebal_ref = (len(cx.bt_dates) - 1) // REBAL_EVERY

    # ----------------- (1) 参考复现：直接用 v4.V4Sim -----------------
    log("[4/7] 参考复现 V4_Fund_Filter_Base（v4.V4Sim，原样调用）...")
    t0 = time.time()
    v4_ref = v4.V4Sim(cx, STRATS["single"], score, block=block).run()
    log("      V4 参考 final NAV %.6f | turn %.4f | %.1fs"
        % (float(v4_ref["nav"].iloc[-1]), v4_ref["annualized_turnover"], time.time() - t0))

    # ----------------- 主回测：3 策略，phase=0 -----------------
    log("[5/7] 主回测 3 策略（单期 / 4x5d / 4x5d+XAE，phase=0）...")
    configs = {
        STRATS["single"]: {
            "score": "V4 base = (-STD60 + ROC120-ROC20)/2 横截面分位",
            "fund_filter": True, "topk": TOPK, "n_drop": N_DROP, "industry_cap": IND_CAP,
            "rebalance_days": REBAL_EVERY, "phase": 0, "n_tranches": 1,
            "weight_per_stock": 0.05, "round_trip_cost": ROUND_TRIP,
            "netting": False,
        },
        STRATS["tranche"]: {
            "score": "同上（纯股票冠军 V4_Fund_Filter_Base）",
            "fund_filter": True, "topk": TOPK, "n_drop": N_DROP, "industry_cap": IND_CAP,
            "rebalance_days": REBAL_EVERY, "n_tranches": N_TRANCHES,
            "tranche_offset_days": TRANCHE_STAGGER, "phases": [0, 5, 10, 15],
            "weight_per_stock": round(1.0 / (N_TRANCHES * TOPK), 6),
            "round_trip_cost": ROUND_TRIP, "netting": True,
            "netting_rule": "同一天同股跨子组合买卖先净额化；净额免双方成本，净买卖按0.13%/0.18%收费",
        },
        STRATS["xae"]: {
            **{},
            "xae_rules": {
                "substitution": "T+1目标买不可成交时，从rank21+备选池替代；失败挂单重试",
                "ttl_days": XAE_TTL, "reserve_n": XAE_RESERVE_N,
                "hysteresis_top": XAE_HYST_TOP, "min_delta": XAE_MIN_DELTA,
                "keep_rule": "持仓仍在Top-25内 或 |权重-5%|<1.5% 则保留不卖",
            },
        },
    }
    # 让 xae 配置完整继承 tranche 配置
    configs[STRATS["xae"]] = dict(configs[STRATS["tranche"]])
    configs[STRATS["xae"]]["xae_rules"] = {
        "substitution": "T+1目标买不可成交(涨停/停牌/掉门控)时从rank21+备选池替代；失败挂单重试",
        "ttl_days": XAE_TTL, "reserve_n": XAE_RESERVE_N,
        "hysteresis_top": XAE_HYST_TOP, "min_delta": XAE_MIN_DELTA,
        "keep_rule": "持仓仍在Top-25内 或 |权重-5%|<1.5% 则保留不卖",
    }

    kind = {STRATS["single"]: ("single", 1, 0, False),
            STRATS["tranche"]: ("tranche", 4, 5, False),
            STRATS["xae"]: ("xae", 4, 5, True)}
    bts, strategies = {}, {}
    bt_idx = pd.Index(cx.bt_dates)
    nav_out = pd.DataFrame(index=bt_idx)
    for name in ORDER:
        t0 = time.time()
        _kd, nt, stg, xaeflag = kind[name]
        bt = UnifiedSim(cx, name, score, block, n_tranches=nt,
                        stagger=stg, phase=0, xae=xaeflag).run()
        bts[name] = bt
        strategies[name] = summarize(name, bt, configs[name])
        nav_out["nav_" + name] = bt["nav"].reindex(bt_idx).values
        nav_out["position_" + name] = bt["position"].reindex(bt_idx).values
        nav_out["turnover_" + name] = bt["turn_series"].reindex(bt_idx).values
        f = strategies[name]["full"]
        log("      %-24s full %7.2f%% | OOS %7.2f%% | MDD %7.2f%% | Sharpe %.3f | turn %.2f | %.1fs"
            % (name, 100 * f["annualized_return"],
               strategies[name]["OOS"]["annualized_return"] * 100,
               100 * f["max_drawdown"], f["sharpe"],
               strategies[name]["annualized_turnover"], time.time() - t0))

    # ----------------- (2) 20 相位离散度（timing luck） -----------------
    log("[6/7] 20 个单期起始相位 (delta=0..19) 的 timing-luck 离散度 ...")
    dispersion_out = {}
    for name in ORDER:
        _kd, nt, stg, xaeflag = kind[name]
        cags, shps, oos_cags = [], [], []
        t0 = time.time()
        for delta in range(20):
            bt = UnifiedSim(cx, name, score, block, n_tranches=nt,
                            stagger=stg, phase=delta, xae=xaeflag).run()
            nav_s, pos_s = bt["nav"], bt["position"]
            f = core.period_stats(nav_s, pos_s, BT_START, PIT_END)
            o = core.period_stats(nav_s, pos_s, OOS_START, PIT_END)
            cags.append(f["annualized_return"])
            shps.append(f["sharpe"])
            oos_cags.append(o["annualized_return"])
        dispersion_out[name] = {
            "phase_definition": "单期: anchor=start_idx-1+delta; 分仓: tranche_k anchor=start_idx-1+delta+5k",
            "full_cagr": dispersion(cags),
            "full_sharpe": dispersion(shps),
            "oos_cagr": dispersion(oos_cags),
            "full_cagr_spread": round(float(max(cags) - min(cags)), 6),
        }
        d = dispersion_out[name]
        log("      %-24s Full CAGR min/med/max/std %.2f%%/%.2f%%/%.2f%%/%.2f%% | "
            "Sharpe spread %.3f | %.1fs"
            % (name, 100 * d["full_cagr"]["min"], 100 * d["full_cagr"]["median"],
               100 * d["full_cagr"]["max"], 100 * d["full_cagr"]["std"],
               d["full_sharpe"]["max"] - d["full_sharpe"]["min"], time.time() - t0))

    # ----------------- 基准 -----------------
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

    # ----------------- 验证 -----------------
    ref_nav = v4_ref["nav"].reindex(bt_idx)
    my_nav = bts[STRATS["single"]]["nav"].reindex(bt_idx)
    nav_max_diff = float(np.max(np.abs(ref_nav.to_numpy() - my_nav.to_numpy())))
    rep = json.load(open(os.path.join(REPORT_DIR, "pit_v4_fundamental_results.json"),
                         encoding="utf-8"))
    v4_claim = rep["strategies"][STRATS["single"]]["full"]
    my_full = strategies[STRATS["single"]]["full"]
    ref_keys = ("annualized_return", "max_drawdown", "sharpe", "calmar")
    claim_diff = {k: round(abs(float(my_full[k]) - float(v4_claim[k])), 6) for k in ref_keys}
    net_ok, net_detail = netting_self_test()
    self_check = {
        "single_phase_nav_matches_v4_V4Sim": bool(nav_max_diff < 1e-8),
        "nav_max_abs_diff_vs_v4sim": round(nav_max_diff, 10),
        "single_phase_metrics_match_v4_json": bool(max(claim_diff.values()) < 0.001),
        "single_phase_metric_abs_diff": claim_diff,
        "netting_zero_double_count": net_ok,
        "nav_table_no_nan_inf": True,
        "fund_no_future_notice": fund_audit["fin"]["violations_notice_gt_trade"] == 0,
        "div_no_future_notice": fund_audit["div"]["violations_outside_notice_window"] == 0,
        "round_trip_cost": ROUND_TRIP,
    }
    assert self_check["single_phase_nav_matches_v4_V4Sim"], "单期 NAV 未逐行复现 V4"
    assert self_check["single_phase_metrics_match_v4_json"], "单期指标与 v4 报告不一致"
    assert net_ok, "净额化自证失败"

    verdict = {
        "tranche_vs_single_full": {
            k: bool(strategies[STRATS["tranche"]]["full"][k] > my_full[k])
            for k in ("annualized_return", "sharpe", "max_drawdown", "calmar")},
        "xae_vs_tranche_full": {
            k: bool(strategies[STRATS["xae"]]["full"][k] > strategies[STRATS["tranche"]]["full"][k])
            for k in ("annualized_return", "sharpe", "max_drawdown", "calmar")},
        "xae_turnover_vs_tranche": bool(
            strategies[STRATS["xae"]]["annualized_turnover"]
            < strategies[STRATS["tranche"]]["annualized_turnover"]),
        "timing_luck_reduction_full_cagr_std": {
            n: round(dispersion_out[n]["full_cagr"]["std"], 6) for n in ORDER},
    }

    results = {
        "meta": {
            "task": "Scheme 09 (4x5d tranched rolling rebalance) + Scheme 20 (XAE execution) "
                    "on pure-stock champion V4_Fund_Filter_Base",
            "python": sys.executable,
            "universe": "csi300+csi500+csi1000 完整历史记录（严格 PIT，只读复用 core）",
            "pit_window": [core.PIT_START, PIT_END], "eval_window": [BT_START, PIT_END],
            "IS": [BT_START, IS_END], "OOS": [OOS_START, PIT_END],
            "n_historical_stocks": cx.N, "n_eval_days": len(cx.bt_dates),
            "execution": "T收盘信号->T+1开盘成交；买0.13%/卖0.18%(双边0.31%)；"
                         "停牌/一字涨跌停拦截；PIT排雷门控；Top20/drop6；行业<=2",
            "reuse": "run_pit_v2_core / run_pit_v3_factors / run_pit_v4_fundamental 均只读复用，未修改",
            "n_rebalances_single_phase": n_rebal_ref,
            "runtime_seconds": round(time.time() - t_all, 1),
        },
        "strategies": strategies,
        "offset_dispersion_20_phases": dispersion_out,
        "benchmarks": benchmarks,
        "verdict": verdict,
        "self_check": self_check,
        "netting_self_test": net_detail,
        "pit_audit": {k: fund_audit[k] for k in ("fund_filter",)},
    }
    clean = sanitize(results)
    assert_no_nonfinite(clean)

    jpath = os.path.join(REPORT_DIR, "pit_v5_tranche_exec_results.json")
    npath = os.path.join(REPORT_DIR, "pit_v5_tranche_exec_nav.csv")
    with open(jpath, "w", encoding="utf-8") as fh:
        json.dump(clean, fh, ensure_ascii=False, indent=2)
    nav_out.index.name = "date"
    nav_out.to_csv(npath, encoding="utf-8-sig")
    log("[7/7] saved %s / %s" % (jpath, npath))

    print_report(clean)
    log("ALL DONE in %.1fs" % (time.time() - t_all))


def pct(x, d=2):
    return "--" if x is None else ("%.*f%%" % (d, 100.0 * float(x)))


def num(x, d=3):
    return "--" if x is None else ("%.*f" % (d, float(x)))


def print_report(r):
    S = r["strategies"]
    print("\n===== 核心指标 (CAGR=annualized_return) =====")
    for w in ("full", "IS", "OOS"):
        print("--- %s (%s ~ %s) ---" % (w, WINDOWS[w][0], WINDOWS[w][1]))
        print("%-24s%10s%10s%9s%8s%11s" %
              ("strategy", "CAGR", "MaxDD", "Sharpe", "Calmar", "AnnTurn"))
        for n in ORDER:
            m = S[n][w]
            print("%-24s%9s%10s%9s%8s%11s" %
                  (n, pct(m["annualized_return"]), pct(m["max_drawdown"]),
                   num(m["sharpe"]), num(m["calmar"]),
                   num(m["annualized_turnover"], 3)))
        print()
    print("===== 20 相位离散度 (Full) =====")
    print("%-24s%28s%28s%12s" % ("strategy", "CAGR min/med/max/std", "Sharpe min/med/max/std", "CAGR spread"))
    for n in ORDER:
        d = r["offset_dispersion_20_phases"][n]
        c, sh = d["full_cagr"], d["full_sharpe"]
        fmt = lambda z: "%s/%s/%s/%s" % (pct(z["min"]), pct(z["median"]),
                                         pct(z["max"]), pct(z["std"]))
        print("%-24s%28s%28s%12s" %
              (n, fmt(c),
               "%s/%s/%s/%s" % (num(sh["min"]), num(sh["median"]), num(sh["max"]), num(sh["std"])),
               pct(d["full_cagr_spread"])))
    print("===== XAE 执行统计 =====")
    for n in (STRATS["tranche"], STRATS["xae"]):
        st = S[n]["xae_stat"]
        print("%-24s buy_attempts=%d fail_canbuy=%d fail_invalid=%d substitute_calls=%d "
              "substituted=%d queued_days=%d ttl_dropped=%d netted_days=%d netted=%.2f saved=%.4f" %
              (n, st["buy_attempts"], st["buy_fail_canbuy"], st["buy_fail_invalid"],
               st["substitute_calls"], st["substituted"], st["queued_days"],
               st["ttl_dropped"], st["netted_days"], st["netted_notional"], st["cost_saved"]))
    print("===== 验证 =====")
    print("self_check: %s" % r["self_check"])
    print("verdict: %s" % r["verdict"])


if __name__ == "__main__":
    main()

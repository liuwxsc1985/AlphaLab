#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
PIT-1800 V2 前半部分同台回测（只读复用现有脚本 / 数据）：

  V2_Classic_NoTiming / V2_Classic_MA60 / V2_Pullback / V2_Dual_Classic
  对比基准：PIT_EQ1800 / HS300（来自 reports/pit_s2_nav.csv）

严格 PIT-1800 动态池
--------------------
* 从 qlib instruments/{csi300,csi500,csi1000}.txt 的完整历史区间记录构建
  [交易日 x 股票] 日频布尔掩码；预热 2018-01-01 ~ 2026-11-26，
  正式评估 2019-01-02 ~ 2026-11-26，IS 2019~2023 / OOS 2024~2026。

四道量价排雷门控（每日仅在当日 PIT 在池股内计算）
------------------------------------------------
  1) 剔除停牌 / 一字板 / 近 60 日有效交易日 < 50 天；
  2) 剔除 20 日均成交额处于当日池后 30% 的低流动性股；
  3) 剔除近 20 日日收益率标准差处于池内最高 10% 的极端波动妖股；
  4) 组合层同行业最多持仓 2 支（data/stock_meta.csv，未知行业独立桶不误伤）。

交易规则：T 日收盘信号 -> T+1 开盘成交；停牌 / 一字涨跌停过滤；
买 0.13% / 卖 0.18%（双边 0.31%）。

只写 reports/pit_v2_core_results.json 和 reports/pit_v2_core_nav.csv，
不修改任何已有脚本 / 报告，不触碰 run_pit_v2_lgbm20d.py。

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
from backtest_engine import (  # noqa: E402
    BASE_DIR, IS_END, OOS_START, TRADING_DAYS,
    trading_calendar, yearly_returns, sanitize, wilder_rsi,
)

QLIB_DIR = "<QLIB_DATA_DIR>/cn_data"
INSTR_DIR = os.path.join(QLIB_DIR, "instruments")
REPORT_DIR = os.path.join(BASE_DIR, "reports")
os.makedirs(REPORT_DIR, exist_ok=True)

PIT_START = "2018-01-01"
PIT_END = "2026-11-26"
BT_START = "2019-01-02"
INDEX_FILES = ("csi300", "csi500", "csi1000")
INDEX_INST = "sh000300"

BUY_COST = 0.0013
SELL_COST = 0.0018

TOPK = 20
N_DROP = 6
W_BASE = 0.05
W_PULL = 0.10
MAX_PULL = 10
W_SAT = 0.05
MAX_SAT = 8
SAT_CAP = 0.40
REBAL_EVERY = 20
MAX_PER_INDUSTRY = 2

MIN_VALID_DAYS_60 = 50
LIQ_BOTTOM_Q = 0.30
VOL_TOP_Q = 0.90
VOLRATIO_MAX = 1.5
PB_MOM_Q = 0.50
PB_DD_LO, PB_DD_HI = -0.25, -0.10
PB_RSI_MAX = 38.0
PB_STOP = -0.08
PB_TRAIL_TRIGGER = 0.10
PB_TRAIL_GIVE = 0.05
PB_MAX_HOLD = 20
BREADTH_MAX = 0.20


def log(*args):
    print("[%s]" % time.strftime("%H:%M:%S"), *args, flush=True)


# --------------------------------------------------------------------------- #
# 1. PIT universe / data loading (read-only templates from run_pit_s3.py)
# --------------------------------------------------------------------------- #
def read_index_records():
    recs = []
    for name in INDEX_FILES:
        with open(os.path.join(INSTR_DIR, f"{name}.txt"), encoding="utf-8") as fh:
            for line in fh:
                p = line.strip().split()
                if len(p) >= 3:
                    recs.append((p[0], name, p[1], p[2]))
    return recs


def build_pit_masks(recs, dates):
    relevant = [r for r in recs if r[2] <= PIT_END and r[3] >= PIT_START]
    syms = sorted({r[0] for r in relevant})
    pit = pd.DataFrame(False, index=dates, columns=syms, dtype=bool)
    for sym, _name, s, e in relevant:
        lo, hi = max(s, dates[0]), min(e, dates[-1])
        if lo <= hi:
            pit.loc[lo:hi, sym] = True
    return syms, pit.to_numpy(dtype=bool), pit.sum(axis=1).to_numpy(), len(relevant)


def load_bin_panel(insts, dates, fields):
    cal = trading_calendar()
    cal_index = {d: i for i, d in enumerate(cal)}
    date_abs = np.array([cal_index[d] for d in dates], dtype=int)
    T, N = len(dates), len(insts)
    buf = {f: np.full((T, N), np.nan, dtype=np.float32) for f in fields}
    for j, inst in enumerate(insts):
        fp = os.path.join(QLIB_DIR, "features", inst)
        if not os.path.isdir(fp):
            continue
        for f in fields:
            path = os.path.join(fp, f"{f}.day.bin")
            if not os.path.exists(path):
                continue
            arr = np.fromfile(path, dtype="<f4")
            if arr.size < 2:
                continue
            first, body = int(arr[0]), arr[1:]
            pos = date_abs - first
            ok = (pos >= 0) & (pos < body.size)
            buf[f][ok, j] = body[pos[ok]]
    return buf


def load_index_close(dates):
    arr = np.fromfile(os.path.join(QLIB_DIR, "features", INDEX_INST,
                                   "close.day.bin"), dtype="<f4")
    first, body = int(arr[0]), arr[1:]
    cal = trading_calendar()
    cal_index = {d: i for i, d in enumerate(cal)}
    pos = np.array([cal_index[d] for d in dates], dtype=int) - first
    out = np.full(len(dates), np.nan)
    ok = (pos >= 0) & (pos < body.size)
    out[ok] = body[pos[ok]]
    return pd.Series(out, index=dates)


def build_industry_codes(insts):
    meta = pd.read_csv(os.path.join(BASE_DIR, "data", "stock_meta.csv"),
                       dtype=str, encoding="utf-8-sig").set_index("code")
    out, unknown = [], 0
    for j, inst in enumerate(insts):
        ind = meta["industry"].get(inst[2:], None)
        if not isinstance(ind, str) or ind in ("", "nan", "None"):
            ind = f"未知_{j}"
            unknown += 1
        out.append(ind)
    return np.array(out, dtype=object), unknown


def period_stats(nav, pos, start, end):
    """与 run_pit_s3.period_stats 完全同口径，便于横向对比。"""
    s = nav[(nav.index >= start) & (nav.index <= end)]
    if s.empty:
        return {}
    base = nav[nav.index < start]
    base_v = float(base.iloc[-1]) if len(base) else float(s.iloc[0])
    total = float(s.iloc[-1]) / base_v - 1.0
    n = len(s)
    ann = (float(s.iloc[-1]) / base_v) ** (TRADING_DAYS / n) - 1.0 if n > 1 else 0.0
    dd = s / s.cummax() - 1.0
    mdd = float(dd.min())
    r = s.pct_change().dropna()
    sd = float(r.std())
    sharpe = float(r.mean() / sd * np.sqrt(TRADING_DAYS)) if sd > 0 else 0.0
    calmar = ann / abs(mdd) if mdd < 0 else np.nan
    p = pos[(pos.index >= start) & (pos.index <= end)]
    return {
        "total_return": round(total, 6),
        "annualized_return": round(ann, 6),
        "max_drawdown": round(mdd, 6),
        "sharpe": round(sharpe, 4),
        "calmar": round(calmar, 4) if np.isfinite(calmar) else None,
        "avg_position": round(float(p.mean()), 4) if len(p) else None,
        "trading_days": n,
        "start": str(s.index[0]), "end": str(s.index[-1]),
    }


def trade_stats(trades):
    if not trades:
        return dict(n_trades=0, win_rate=0.0, profit_loss_ratio=0.0,
                    avg_net_ret=0.0, avg_hold_days=0.0)
    rets = [t["net_ret"] for t in trades]
    wins = [r for r in rets if r > 0]
    losses = [r for r in rets if r <= 0]
    aw = float(np.mean(wins)) if wins else 0.0
    al = float(abs(np.mean(losses))) if losses else 0.0
    return dict(n_trades=len(trades),
                win_rate=round(len(wins) / len(trades), 6),
                profit_loss_ratio=round(aw / al, 4) if al > 0 else None,
                avg_win=round(aw, 6), avg_loss=round(-al, 6),
                avg_net_ret=round(float(np.mean(rets)), 6),
                avg_hold_days=round(float(np.mean([t["hold_days"] for t in trades])), 2))


# --------------------------------------------------------------------------- #
# 2. Context: panels, gates, factors, pullback candidates, breadth, regimes
# --------------------------------------------------------------------------- #
class Context:
    def __init__(self):
        t_all = time.time()
        log("[1/6] 构建 PIT-1800 动态池 ...")
        cal = trading_calendar()
        self.dates = [d for d in cal if PIT_START <= d <= PIT_END]
        recs = read_index_records()
        syms, pit, inpool, n_recs = build_pit_masks(recs, self.dates)
        self.insts = [s.lower() for s in syms]
        self.T, self.N = len(self.dates), len(self.insts)
        self.pit = pit
        self.colpos = {v: j for j, v in enumerate(self.insts)}
        self.start_idx = next(i for i, d in enumerate(self.dates) if d >= BT_START)
        self.bt_dates = self.dates[self.start_idx:]
        self.ind, self.unknown_n = build_industry_codes(self.insts)
        self.limit_up = np.array([
            1.195 if self.insts[j][2:5] in ("300", "301", "688", "689") else 1.095
            for j in range(self.N)])
        self.limit_dn = np.array([
            0.805 if self.insts[j][2:5] in ("300", "301", "688", "689") else 0.905
            for j in range(self.N)])
        log("      %d 只历史股票 / %d 条记录 / %d 日 | 日均在池 %.1f (min %d max %d)"
            % (len(syms), n_recs, self.T, inpool.mean(), inpool.min(), inpool.max()))

        log("[2/6] 读取 Qlib .day.bin 面板 (OHLCV+amount) ...")
        t0 = time.time()
        px = load_bin_panel(self.insts, self.dates,
                            ["open", "high", "low", "close", "volume", "amount"])
        self.open = px["open"]
        self.high = px["high"]
        self.low = px["low"]
        self.close = px["close"]
        self.volume = px["volume"]
        self.amount = px["amount"]
        cdf = pd.DataFrame(self.close, index=self.dates, columns=self.insts)
        self.close_eff = cdf.ffill().bfill().to_numpy(dtype=np.float64)
        self.prev_close = np.vstack([np.full((1, self.N), np.nan), self.close_eff[:-1]])
        log("      panels %.1fs | %s" % (time.time() - t0, (self.T, self.N)))

        log("[3/6] 计算门控 / 因子 / 回调信号 / 宽度 ...")
        t0 = time.time()
        idx = pd.Index(self.dates)
        cols = pd.Index(self.insts)
        op = pd.DataFrame(self.open, index=idx, columns=cols)
        hi = pd.DataFrame(self.high, index=idx, columns=cols)
        lo = pd.DataFrame(self.low, index=idx, columns=cols)
        vo = pd.DataFrame(self.volume, index=idx, columns=cols)
        am = pd.DataFrame(self.amount, index=idx, columns=cols)
        pit_df = pd.DataFrame(self.pit, index=idx, columns=cols)

        ret = cdf.pct_change(fill_method=None)
        valid_raw = cdf.notna() & (vo > 0)
        valid60 = valid_raw.rolling(60, min_periods=MIN_VALID_DAYS_60).sum() >= MIN_VALID_DAYS_60
        one_board = hi <= lo * (1.0 + 1e-6)          # 一字板 / 停牌无波动
        gate1 = pit_df & valid_raw & valid60 & (~one_board)

        amt20 = am.rolling(20, min_periods=15).mean()
        std20 = ret.rolling(20, min_periods=15).std()
        std60 = ret.rolling(60, min_periods=50).std()
        amt_rank = amt20.where(gate1).rank(axis=1, pct=True)
        std_rank = std20.where(gate1).rank(axis=1, pct=True)
        gate2 = amt_rank >= LIQ_BOTTOM_Q
        gate3 = std_rank <= VOL_TOP_Q
        self.pool = (gate1 & gate2 & gate3).to_numpy(dtype=bool)
        log("      门控后日均候选 %.1f (min %d max %d)"
            % (self.pool[self.start_idx:].sum(axis=1).mean(),
               self.pool[self.start_idx:].sum(axis=1).min(),
               self.pool[self.start_idx:].sum(axis=1).max()))

        roc20 = cdf / cdf.shift(20) - 1.0
        roc120 = cdf / cdf.shift(120) - 1.0
        volma20 = vo.rolling(20, min_periods=15).mean()
        volratio = vo / volma20
        pool_df = pd.DataFrame(self.pool, index=idx, columns=cols)
        rk_vol = (-std60).where(pool_df).rank(axis=1, pct=True)
        rk_mom = (roc120 - roc20).where(pool_df).rank(axis=1, pct=True)
        rk_rev = (-roc20).where(pool_df & (volratio <= VOLRATIO_MAX)).rank(
            axis=1, pct=True, na_option="bottom")
        score = ((rk_vol + rk_mom + rk_rev) / 3.0).where(pool_df)
        self.score = score.to_numpy(dtype=np.float64)

        ma5 = cdf.rolling(5, min_periods=5).mean()
        ma20 = cdf.rolling(20, min_periods=20).mean()
        rsi14 = wilder_rsi(cdf, 14)
        max20 = cdf.rolling(20, min_periods=20).max()
        dd20 = cdf / max20 - 1.0
        shadow = (np.minimum(op, cdf) - lo) / (hi - lo).replace(0.0, np.nan)
        stabilize = ((cdf > ma5)
                     | ((cdf > op) & (vo > 1.5 * volma20))
                     | (shadow >= 0.45))
        rk_pbmom = roc120.where(pool_df).rank(axis=1, pct=True)
        pb = (pool_df & (rk_pbmom >= PB_MOM_Q)
              & (dd20 >= PB_DD_LO) & (dd20 <= PB_DD_HI)
              & (rsi14 <= PB_RSI_MAX) & stabilize)
        self.pb = pb.to_numpy(dtype=bool)
        log("      回调候选日均 %.1f (min %d max %d)"
            % (self.pb[self.start_idx:].sum(axis=1).mean(),
               self.pb[self.start_idx:].sum(axis=1).min(),
               self.pb[self.start_idx:].sum(axis=1).max()))

        breadth = ((cdf > ma20) & pit_df & valid_raw).sum(axis=1) / pit_df.sum(axis=1).replace(0, np.nan)
        self.breadth = breadth.to_numpy(dtype=float)
        armed = np.zeros(self.T, dtype=bool)
        trig = False
        for t in range(2, self.T):
            b0, b1, b2 = self.breadth[t], self.breadth[t - 1], self.breadth[t - 2]
            if (np.isfinite(b0) and b0 < BREADTH_MAX and b1 > b2 and b0 > b1):
                trig = True
            if np.isfinite(b0) and b0 >= BREADTH_MAX:
                trig = False
            armed[t] = trig
        self.armed = armed
        log("      宽度<20%%天数 %d | 卫星开启日 %d (占评估期 %.1f%%)"
            % (int(np.nansum(self.breadth[self.start_idx:] < BREADTH_MAX)),
               int(armed[self.start_idx:].sum()),
               100.0 * armed[self.start_idx:].mean()))

        idx_close = load_index_close(self.dates).ffill().bfill()
        ma60 = idx_close.rolling(60, min_periods=60).mean()
        self.up = ((idx_close > ma60) & np.isfinite(ma60)).to_numpy(dtype=bool)
        self.idx_close = idx_close.to_numpy(dtype=float)
        log("       HS300>MA60 天数 %.1f%% | 未知行业 %d | 指标计算 %.1fs"
            % (100.0 * self.up[self.start_idx:].mean(), self.unknown_n, time.time() - t0))
        log("      上下文构建完成 %.1fs" % (time.time() - t_all))

    def can_buy(self, t, j):
        v = self.volume[t, j]
        op = self.open[t, j]
        pc = self.prev_close[t, j]
        hi, lo = self.high[t, j], self.low[t, j]
        if not (np.isfinite(v) and v > 0 and np.isfinite(op) and op > 0):
            return False
        if not (np.isfinite(pc) and pc > 0):
            return False
        if not (np.isfinite(hi) and np.isfinite(lo) and hi > lo):
            return False                                   # 一字板 / 无有效价格区间
        if op >= pc * self.limit_up[j]:
            return False                                   # 涨停开盘
        return True

    def can_sell(self, t, j):
        v = self.volume[t, j]
        op = self.open[t, j]
        pc = self.prev_close[t, j]
        hi, lo = self.high[t, j], self.low[t, j]
        if not (np.isfinite(v) and v > 0 and np.isfinite(op) and op > 0):
            return False
        if not (np.isfinite(pc) and pc > 0):
            return False
        if not (np.isfinite(hi) and np.isfinite(lo) and hi > lo):
            return False
        if op <= pc * self.limit_dn[j]:
            return False                                   # 跌停开盘
        return True


# --------------------------------------------------------------------------- #
# 3. Event-driven simulation (T close signal -> T+1 open execution)
# --------------------------------------------------------------------------- #
class Sim:
    def __init__(self, ctx, name, mode):
        self.ctx = ctx
        self.name = name
        self.mode = mode                 # classic / classic_ma60 / pullback / dual
        self.timing = mode in ("classic_ma60", "dual")

    # ---------- 经典月频 Top20/drop6 选股（四道门控已体现在 pool/score） ----------
    def select_classic(self, t, holdings, force_full=False):
        cx = self.ctx
        s = cx.score[t]
        pool = cx.pool[t]
        cands = np.flatnonzero(pool & np.isfinite(s))
        if cands.size == 0:
            return [], []
        order = cands[np.argsort(-s[cands], kind="stable")]
        base_held = [j for j, p in holdings.items() if p["tag"] == "base"]
        sell = set()
        for j in base_held:
            if (not pool[j]) or (not cx.pit[t, j]):
                sell.add(j)                              # 掉出 PIT / 门控 -> 强制卖出
        rest = [j for j in base_held if j not in sell]
        if force_full:
            sell.update(rest)
        else:
            rest.sort(key=lambda j: (s[j] if np.isfinite(s[j]) else -np.inf))
            n_reg = min(N_DROP, max(0, len(rest) - (TOPK - N_DROP)))
            sell.update(rest[:n_reg])                    # 最多 drop 6
        keep = [j for j in base_held if j not in sell]
        n_buy = TOPK - len(keep)
        counts = Counter(cx.ind[j] for j in holdings if j not in sell)
        buy = []
        for j in order:
            if n_buy <= 0:
                break
            if j in keep or j in sell or j in holdings:
                continue
            if counts[cx.ind[j]] >= MAX_PER_INDUSTRY:
                continue
            buy.append(int(j))
            counts[cx.ind[j]] += 1
            n_buy -= 1
        return sorted(sell), buy

    # ---------- 回调抄底选股 ----------
    def select_pullback(self, t, holdings, pending_buys, max_pos, w, nav_est, cap=None, tag="pull"):
        cx = self.ctx
        cands = np.flatnonzero(cx.pb[t] & np.isfinite(cx.score[t]))
        if cands.size == 0:
            return
        order = cands[np.argsort(-cx.score[t][cands], kind="stable")]
        cur = [j for j, p in holdings.items() if p["tag"] == tag]
        pend = [it for it in pending_buys if it["tag"] == tag]
        slots = max_pos - len(cur) - len(pend)
        if cap is not None:
            cur_val = sum(p["shares"] * cx.close_eff[t, j]
                          for j, p in holdings.items() if p["tag"] == tag)
            slots = min(slots, int(np.floor((cap * nav_est - cur_val) / (w * nav_est) + 1e-9)))
        if slots <= 0:
            return
        counts = Counter(cx.ind[j] for j in holdings)
        counts.update(cx.ind[it["j"]] for it in pending_buys)
        held_pend = set(holdings) | {it["j"] for it in pending_buys}
        for j in order:
            if slots <= 0:
                break
            if j in held_pend or counts[cx.ind[j]] >= MAX_PER_INDUSTRY:
                continue
            pending_buys.append(dict(j=int(j), w=w, tag=tag, decision_eq=float(nav_est)))
            counts[cx.ind[j]] += 1
            slots -= 1

    def run(self):
        cx = self.ctx
        T = cx.T
        cash = 1.0
        holdings = {}
        pending_sells = {}
        pending_buys = []
        nav, expos, turn = {}, {}, {}
        trades = []
        for t in range(cx.start_idx - 1, T):
            dt = cx.dates[t]
            # ---------------- T+1 开盘撮合 ----------------
            if t >= cx.start_idx:
                nav_open = cash + sum(
                    p["shares"] * cx.open[t, j]
                    for j, p in holdings.items() if np.isfinite(cx.open[t, j]))
                traded = 0.0
                # 先卖
                for j, reason in list(pending_sells.items()):
                    p = holdings.get(j)
                    if p is None:
                        pending_sells.pop(j, None)
                        continue
                    if not cx.can_sell(t, j):
                        continue                             # 顺延至下一可成交日
                    px = float(cx.open[t, j])
                    proceeds = p["shares"] * px * (1.0 - SELL_COST)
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
                # 后买
                for item in list(pending_buys):
                    j = item["j"]
                    if j in holdings:
                        pending_buys.remove(item)
                        continue
                    if not cx.pit[t, j]:
                        pending_buys.remove(item)
                        continue
                    if item["tag"] == "base" and not cx.pool[t, j]:
                        pending_buys.remove(item)
                        continue
                    if not cx.can_buy(t, j):
                        continue                             # 涨停/停牌 -> 次日重试
                    if sum(1 for p in holdings.values() if p["tag"] == item["tag"]) >= (
                            TOPK if item["tag"] == "base" else
                            (MAX_SAT if item["tag"] == "sat" else MAX_PULL)):
                        pending_buys.remove(item)
                        continue
                    if sum(1 for k in holdings if cx.ind[k] == cx.ind[j]) >= MAX_PER_INDUSTRY:
                        pending_buys.remove(item)
                        continue
                    px = float(cx.open[t, j])
                    target = min(item["w"] * item["decision_eq"], cash)
                    if item["tag"] == "sat":
                        sat_val = sum(p["shares"] * cx.close_eff[t, k]
                                      for k, p in holdings.items() if p["tag"] == "sat")
                        target = min(target, SAT_CAP * nav_open - sat_val)
                    if not np.isfinite(target) or target <= 1e-6:
                        pending_buys.remove(item)
                        continue
                    shares = target / (px * (1.0 + BUY_COST))
                    cost = shares * px * (1.0 + BUY_COST)
                    cash -= cost
                    holdings[j] = dict(
                        shares=shares, entry_px=px, entry_t=t, cost_cash=cost,
                        peak=max(float(cx.close_eff[t, j]), px), tag=item["tag"])
                    traded += target
                    pending_buys.remove(item)
                turn[dt] = traded / nav_open if nav_open > 0 else 0.0

            # ---------------- 收盘估值 ----------------
            invested = sum(p["shares"] * cx.close_eff[t, j] for j, p in holdings.items())
            equity = cash + invested
            if not np.isfinite(equity):
                raise RuntimeError(f"{self.name}: NAV 非有限值 @ {dt}")
            nav[dt] = equity
            expos[dt] = invested / equity if equity > 0 else 0.0
            decision_eq = equity
            if t == T - 1:
                break

            # ---------------- 收盘生成 T+1 信号 ----------------
            # 出场检查（所有持仓）
            for j, p in list(holdings.items()):
                c = float(cx.close_eff[t, j])
                p["peak"] = max(p["peak"], c)
                reason = None
                if not cx.pit[t, j]:
                    reason = "pit_exit"
                elif p["tag"] in ("pull", "sat"):
                    if c <= p["entry_px"] * (1.0 + PB_STOP):
                        reason = "stop_loss"
                    elif (p["peak"] >= p["entry_px"] * (1.0 + PB_TRAIL_TRIGGER)
                          and c <= p["peak"] * (1.0 - PB_TRAIL_GIVE)):
                        reason = "trailing_tp"
                    elif t - p["entry_t"] >= PB_MAX_HOLD:
                        reason = "time_exit"
                if reason:
                    pending_sells[j] = reason

            up_now = bool(cx.up[t])
            up_prev = bool(cx.up[t - 1]) if t > 0 else up_now
            force_full = False
            if self.timing:
                if not up_now:                              # 跌破 MA60 -> 次日开盘清底仓
                    for j, p in holdings.items():
                        if p["tag"] == "base":
                            pending_sells[j] = "ma60_stop"
                elif up_now and not up_prev:                # 上穿 MA60 -> 次日开盘重建
                    force_full = True

            # 经典底仓（月频）
            if self.mode in ("classic", "classic_ma60", "dual"):
                base_ok = up_now if self.mode != "classic" else True
                is_rebal = ((t == cx.start_idx - 1)
                            or (t > cx.start_idx and (t - cx.start_idx) % REBAL_EVERY == 0))
                if self.timing and up_now and not up_prev:
                    is_rebal = True
                if base_ok and is_rebal:
                    sell, buy = self.select_classic(t, holdings, force_full=force_full)
                    for j in sell:
                        pending_sells[j] = "rebalance"
                    pending_buys = [it for it in pending_buys if it["tag"] != "base"] + [
                        dict(j=j, w=W_BASE, tag="base", decision_eq=float(decision_eq))
                        for j in buy]
                elif not base_ok:
                    pending_buys = [it for it in pending_buys if it["tag"] != "base"]

            # 回调卫星 / 独立 Pullback
            if self.mode in ("pullback", "dual"):
                if self.mode == "pullback":
                    allowed = True
                    max_pos, w, cap, tag = MAX_PULL, W_PULL, None, "pull"
                else:
                    allowed = bool(cx.armed[t])
                    max_pos, w, cap, tag = MAX_SAT, W_SAT, SAT_CAP, "sat"
                if allowed:
                    self.select_pullback(t, holdings, pending_buys, max_pos, w,
                                         decision_eq, cap=cap, tag=tag)

        nav_s = pd.Series(nav).sort_index()
        pos_s = pd.Series(expos).sort_index()
        if nav_s.isna().any() or not np.isfinite(nav_s.to_numpy(dtype=float)).all():
            raise RuntimeError(f"{self.name}: 净值序列含 NaN/Inf")
        bt_dates = cx.bt_dates
        years = len(bt_dates) / TRADING_DAYS
        turn_s = pd.Series(turn).reindex(bt_dates).fillna(0.0)
        return dict(name=self.name, nav=nav_s, position=pos_s, trades=trades,
                    annualized_turnover=round(float(turn_s.sum() / years), 4),
                    n_rebalances=int(max((len(bt_dates) - 1) // REBAL_EVERY, 1)),
                    exit_reasons=dict(Counter(t["reason"] for t in trades)))


# --------------------------------------------------------------------------- #
# 4. Main
# --------------------------------------------------------------------------- #
def main():
    t_all = time.time()
    cx = Context()
    bt_idx = pd.Index(cx.bt_dates)
    windows = {"full": (BT_START, PIT_END), "IS": (BT_START, IS_END),
               "OOS": (OOS_START, PIT_END)}

    log("[4/6] 同台回测 4 组策略 ...")
    specs = [
        ("V2_Classic_NoTiming", "classic"),
        ("V2_Classic_MA60", "classic_ma60"),
        ("V2_Pullback", "pullback"),
        ("V2_Dual_Classic", "dual"),
    ]
    nav_out = pd.DataFrame(index=bt_idx)
    strategies = {}
    for name, mode in specs:
        t0 = time.time()
        bt = Sim(cx, name, mode).run()
        nav_s, pos_s = bt["nav"], bt["position"]
        strategies[name] = {
            "config": {
                "mode": mode, "topk": TOPK, "n_drop": N_DROP, "weight": W_BASE,
                "rebalance_days": REBAL_EVERY, "industry_cap": MAX_PER_INDUSTRY,
                "ma60_timing": mode in ("classic_ma60", "dual"),
                "pullback": dict(max_pos=MAX_PULL, weight=W_PULL,
                                 stop=PB_STOP, trail_trigger=PB_TRAIL_TRIGGER,
                                 trail_give=PB_TRAIL_GIVE, max_hold=PB_MAX_HOLD),
                "satellite": dict(max_pos=MAX_SAT, weight=W_SAT, cap=SAT_CAP,
                                  breadth_max=BREADTH_MAX),
            },
            **{w: period_stats(nav_s, pos_s, a, b) for w, (a, b) in windows.items()},
            "yearly_returns": yearly_returns(nav_s),
            "trade_stats": trade_stats(bt["trades"]),
            "annualized_turnover": bt["annualized_turnover"],
            "exit_reasons": bt["exit_reasons"],
            "costs": {"buy": BUY_COST, "sell": SELL_COST, "round_trip": BUY_COST + SELL_COST},
        }
        nav_out["nav_" + name] = nav_s.reindex(nav_out.index).values
        nav_out["position_" + name] = pos_s.reindex(nav_out.index).values
        log("      %-22s final NAV %.4f | avg pos %.3f | trades %d | %.1fs"
            % (name, float(nav_s.iloc[-1]), float(pos_s.mean()),
               len(bt["trades"]), time.time() - t0))

    log("[5/6] 基准 PIT_EQ1800 / HS300 ...")
    bench_path = os.path.join(REPORT_DIR, "pit_s2_nav.csv")
    bm = pd.read_csv(bench_path, encoding="utf-8-sig", index_col=0)
    bm.index = pd.to_datetime(bm.index).strftime("%Y-%m-%d")
    for col in ("PIT_EQ1800", "HS300"):
        src = bm[col].reindex(cx.bt_dates).ffill().bfill()
        base = float(src.loc[BT_START])
        nav_out["nav_" + col] = (src / base).to_numpy()
    benchmarks = {}
    for col in ("PIT_EQ1800", "HS300"):
        one = pd.Series(nav_out["nav_" + col].to_numpy(), index=bt_idx)
        one_pos = pd.Series(1.0, index=bt_idx)
        benchmarks[col] = {
            **{w: period_stats(one, one_pos, a, b) for w, (a, b) in windows.items()},
            "yearly_returns": yearly_returns(one),
        }
    nav_out["breadth_above_ma20"] = cx.breadth[cx.start_idx:]
    nav_out["hs300_above_ma60"] = cx.up[cx.start_idx:].astype(float)
    nav_out["satellite_allowed"] = cx.armed[cx.start_idx:].astype(float)

    if not np.isfinite(nav_out.to_numpy(dtype=float)).all():
        raise RuntimeError("NAV 表含 NaN/Inf")

    log("[6/6] 写出报告 ...")
    results = {
        "meta": {
            "task": "PIT-1800 V2 core: classic multifactor / pullback / dual engine",
            "python": sys.executable,
            "universe": "csi300.txt + csi500.txt + csi1000.txt 完整历史记录 (严格 PIT)",
            "pit_window": [PIT_START, PIT_END],
            "eval_window": [BT_START, PIT_END],
            "IS": [BT_START, IS_END], "OOS": [OOS_START, PIT_END],
            "n_historical_stocks": cx.N,
            "avg_inpool_per_day": round(float(cx.pit.mean()), 2),
            "eval_avg_inpool_per_day": round(float(cx.pit[cx.start_idx:].mean()), 2),
            "unknown_industry_stocks": cx.unknown_n,
            "avg_gated_candidates_per_day": round(
                float(cx.pool[cx.start_idx:].sum(axis=1).mean()), 2),
            "avg_pullback_candidates_per_day": round(
                float(cx.pb[cx.start_idx:].sum(axis=1).mean()), 2),
            "gates": {
                "g1": "剔除停牌/一字板/近60日有效交易日<50",
                "g2": f"剔除20日均成交额处于当日池后 {int(LIQ_BOTTOM_Q*100)}%",
                "g3": f"剔除近20日日收益率标准差处于池内最高 {int((1-VOL_TOP_Q)*100)}%",
                "g4": f"同行业最多持仓 {MAX_PER_INDUSTRY} 支（未知行业独立桶）",
            },
            "factors": "等权横截面分位: 低波动(-STD60) + 稳健中期动量(ROC120-ROC20) "
                       f"+ 适度短期反转(-ROC20 且量比<={VOLRATIO_MAX})",
            "execution": "T 日收盘信号 -> T+1 开盘成交；停牌/一字涨跌停过滤；"
                         "经典月频(20交易日) Top20/drop6；单票5%",
            "costs": {"buy": BUY_COST, "sell": SELL_COST, "round_trip": BUY_COST + SELL_COST},
            "benchmarks": {"PIT_EQ1800": "reports/pit_s2_nav.csv",
                           "HS300": "reports/pit_s2_nav.csv (sh000300)"},
            "breadth_lt20pct_days": int(np.nansum(cx.breadth[cx.start_idx:] < BREADTH_MAX)),
            "satellite_allowed_days": int(cx.armed[cx.start_idx:].sum()),
            "runtime_seconds": round(time.time() - t_all, 1),
        },
        "strategies": strategies,
        "benchmarks": benchmarks,
    }
    res_path = os.path.join(REPORT_DIR, "pit_v2_core_results.json")
    nav_path = os.path.join(REPORT_DIR, "pit_v2_core_nav.csv")
    with open(res_path, "w", encoding="utf-8") as fh:
        json.dump(sanitize(results), fh, ensure_ascii=False, indent=2)
    nav_out.index.name = "date"
    nav_out.to_csv(nav_path, encoding="utf-8-sig")
    log("      saved %s / %s" % (res_path, nav_path))

    # ------------------------- 精炼控制台报告 ------------------------- #
    cols = ["V2_Classic_NoTiming", "V2_Classic_MA60", "V2_Pullback",
            "V2_Dual_Classic", "PIT_EQ1800", "HS300"]
    print("\n===== 核心指标 (full / IS / OOS) =====")
    hdr = "%-6s%-22s%10s%10s%9s%8s%8s%9s%12s" % (
        "win", "strategy", "total_ret", "ann_ret", "maxdd", "sharpe", "calmar",
        "avg_pos", "ann_turn")
    print(hdr)
    for w in ("full", "IS", "OOS"):
        for name in cols:
            if name in strategies:
                m = strategies[name][w]
                extra = strategies[name]["annualized_turnover"]
            else:
                m = benchmarks[name][w]
                extra = None
            print("%-6s%-22s%9.2f%%%9.2f%%%8.2f%%%8.2f%8s%9s%12s" % (
                w, name, 100 * m["total_return"], 100 * m["annualized_return"],
                100 * m["max_drawdown"], m["sharpe"],
                "--" if m["calmar"] is None else "%.2f" % m["calmar"],
                "--" if m["avg_position"] is None else "%.3f" % m["avg_position"],
                "--" if extra is None else "%.2f" % extra))
        print()
    print("===== 分年度收益 =====")
    yr_map = {}
    for name in cols:
        yr_map[name] = (strategies[name]["yearly_returns"] if name in strategies
                        else benchmarks[name]["yearly_returns"])
    years = sorted({y for v in yr_map.values() for y in v})
    print("%-6s" % "year" + "".join("%21s" % n for n in cols))
    for y in years:
        print("%-6s" % y + "".join(
            ("%20.2f%%" % (100 * yr_map[n][y])) if y in yr_map[n] else "%21s" % "--"
            for n in cols))
    print("\n===== 交易统计 =====")
    for name in cols[:4]:
        ts = strategies[name]["trade_stats"]
        print("%-22s n=%4d win=%.2f%% PL=%.2f avg_ret=%.3f%% hold=%.1fd" % (
            name, ts["n_trades"], 100 * ts["win_rate"],
            ts["profit_loss_ratio"] if ts["profit_loss_ratio"] is not None else float("nan"),
            100 * ts["avg_net_ret"], ts["avg_hold_days"]))
    log("ALL DONE in %.1fs" % (time.time() - t_all))


if __name__ == "__main__":
    main()

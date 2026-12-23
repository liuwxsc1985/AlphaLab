#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
统一 A 股组合回测引擎 (Worker A)。

设计要点
--------
* 数据：直接读取 Qlib .day.bin (float32)，前复权口径 close/open/high/low；
  日历对齐为 [日期 x 标的] 面板。标的池 data/universe_500.csv (500 支，全行业大小盘)。
* 事件驱动：T 日收盘生成信号 -> T+1 日开盘撮合。
  - T+1 停牌 (volume<=0 或 NaN) / 一字涨停 (open>=prev_close*1.095 且 high==low，
    科创/创业板 1.195) 无法买入，直接跳过。
  - 一字跌停 / 停牌无法卖出则顺延至下一可成交日。
* 成本：买 0.13% (佣金 0.03% + 滑点 0.10%)，卖 0.18% (佣金 0.03% + 印花税 0.05%
  + 滑点 0.10%)，双边 0.31%。
* 组合：最多 10 支，单票目标 10% NAV，同行业最多 2 支。
* 基准：500 支等权每日再平衡 (EQ500) + 沪深300 (sh000300，features 中存在；
  若不存在则退化为 large 180 支等权并在元数据中注明)。
* 所有指标在 全区间 / IS(2019~2023) / OOS(2024~2026) 三个窗口上计算。

本文件不含任何具体策略逻辑，策略通过 StrategySpec 注入，供 run_s1_s2.py 使用。
"""
from __future__ import annotations

import os
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import pandas as pd

QLIB_DIR = "<QLIB_DATA_DIR>/cn_data"
BASE_DIR = "<DIP_WORK_DIR>"
UNIVERSE = os.path.join(BASE_DIR, "data", "universe_500.csv")

LOAD_START = "2016-01-01"        # 600 日 RSRS 预热从 2016 开始，2019 起评估
EVAL_START = "2019-01-01"
IS_END = "2023-12-31"
OOS_START = "2024-01-01"
END_DATE = "2026-11-26"

FIELDS = ["open", "high", "low", "close", "adjclose", "factor", "volume", "amount", "change"]
BUY_COST = 0.0013                # 佣金 0.03% + 滑点 0.10%
SELL_COST = 0.0018               # 佣金 0.03% + 印花税 0.05% + 滑点 0.10%
MAX_POSITIONS = 10
TARGET_WEIGHT = 0.10
MAX_PER_INDUSTRY = 2
TRADING_DAYS = 252
RSRS_N, RSRS_M, RSRS_THRESHOLD = 18, 600, -0.7
INDEX_INST = "sh000300"


# --------------------------------------------------------------------------- #
# 数据面板
# --------------------------------------------------------------------------- #
def trading_calendar() -> list[str]:
    with open(os.path.join(QLIB_DIR, "calendars", "day.txt"), encoding="utf-8") as fh:
        return [ln.strip() for ln in fh if ln.strip()]


def load_universe() -> pd.DataFrame:
    df = pd.read_csv(UNIVERSE, dtype={"instrument": str, "code": str}, encoding="utf-8-sig")
    return df.reset_index(drop=True)


@dataclass
class Panel:
    dates: list[str]
    instruments: list[str]
    data: dict[str, np.ndarray]          # field -> (T, N) float32

    @property
    def T(self) -> int:
        return len(self.dates)

    @property
    def N(self) -> int:
        return len(self.instruments)

    @property
    def panel(self):
        """兼容 dip_engine 的 q.panel.data 访问方式。"""
        return self

    def frame(self, name: str) -> pd.DataFrame:
        return pd.DataFrame(self.data[name], index=self.dates, columns=self.instruments)


def load_panel(start: str = LOAD_START, end: str = END_DATE,
               extra_instruments: list[str] | None = None) -> Panel:
    """从 Qlib .day.bin 加载 (T, N) 面板；额外标的（如指数）追加在末尾。"""
    cal = trading_calendar()
    dates = [d for d in cal if start <= d <= end]
    if not dates:
        raise ValueError(f"日历区间 {start}~{end} 无交易日")
    uni = load_universe()
    instruments = uni["instrument"].tolist() + (extra_instruments or [])
    cal_index = {d: i for i, d in enumerate(cal)}
    date_abs = np.array([cal_index[d] for d in dates], dtype=int)
    T, N = len(dates), len(instruments)
    buf = {f: np.full((T, N), np.nan, dtype=np.float32) for f in FIELDS}
    for j, inst in enumerate(instruments):
        fp = os.path.join(QLIB_DIR, "features", inst.lower())
        for f in FIELDS:
            path = os.path.join(fp, f"{f}.day.bin")
            if not os.path.exists(path):
                continue
            arr = np.fromfile(path, dtype="<f4")
            if arr.size < 2:
                continue
            first = int(arr[0])
            body = arr[1:]
            pos = date_abs - first
            ok = (pos >= 0) & (pos < body.size)
            buf[f][ok, j] = body[pos[ok]]
    return Panel(dates, instruments, buf)


# --------------------------------------------------------------------------- #
# 技术指标工具
# --------------------------------------------------------------------------- #
def wilder_rsi(close: pd.DataFrame, n: int = 2) -> pd.DataFrame:
    """Connors 常用 Wilder RSI（alpha = 1/n）。"""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    ag = gain.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    al = loss.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    rs = ag / al.replace(0.0, np.nan)
    rsi = 100.0 - 100.0 / (1.0 + rs)
    rsi = rsi.mask((ag == 0) & (al == 0), 50.0)
    rsi = rsi.mask(ag == 0, 0.0)
    rsi = rsi.mask(al == 0, 100.0)
    return rsi


def compute_rsrs(high: pd.Series, low: pd.Series, n: int = RSRS_N,
                 m: int = RSRS_M, right_skew: bool = True) -> pd.Series:
    """光大金工 RSRS：N 日 high~low OLS 斜率 -> M 日标准分 * R² * slope 符号。

    right_skew=True 时用过去 M 日斜率的**中位数**做中心（右偏修正），
    否则用均值；std 用 ddof=0。min_periods=m 保证无未来函数、无预热泄漏。
    """
    x = low.rolling(n, min_periods=n)
    cov = x.cov(high)
    var = x.var(ddof=0)
    slope = cov / var.replace(0.0, np.nan)
    corr = x.corr(high)
    r2 = corr.pow(2)
    win = slope.rolling(m, min_periods=m)
    center = win.median() if right_skew else win.mean()
    scale = win.std(ddof=0)
    z = (slope - center) / scale.replace(0.0, np.nan)
    return z * r2 * np.sign(slope)


def is_chi_next_or_star(code: str) -> bool:
    """创业板(300/301) / 科创板(688/689) 涨跌幅 20%。"""
    c = str(code)
    return c.startswith(("300", "301", "688", "689"))


# --------------------------------------------------------------------------- #
# 成交与持仓状态
# --------------------------------------------------------------------------- #
@dataclass
class Candidate:
    j: int
    score: float
    meta: dict = field(default_factory=dict)


@dataclass
class Position:
    j: int
    shares: float
    entry_price: float                 # T+1 开盘成交价（已含成本口径的名义价）
    entry_t: int
    cost_cash: float                   # 买入实际现金支出
    peak_close: float
    meta: dict = field(default_factory=dict)


@dataclass
class Trade:
    instrument: str
    industry: str
    entry_date: str
    exit_date: str
    entry_price: float
    exit_price: float
    net_pnl: float
    net_ret: float
    hold_days: int
    reason: str


# --------------------------------------------------------------------------- #
# 策略接口
# --------------------------------------------------------------------------- #
class StrategySpec:
    """策略只需实现 close 时刻的决策，撮合/风控/统计由引擎统一处理。"""

    name: str = "base"

    def candidates(self, t: int, holdings: dict[int, Position],
                   equity: float) -> list[Candidate]:
        raise NotImplementedError

    def should_exit(self, pos: Position, t: int, close_now: float,
                    ma5_now: float) -> str | None:
        raise NotImplementedError

    def max_positions(self, decision_t: int) -> int:
        return MAX_POSITIONS

    def on_fill(self, t: int, pos: Position) -> None:
        pass


# --------------------------------------------------------------------------- #
# 引擎
# --------------------------------------------------------------------------- #
class BacktestEngine:
    def __init__(self, panel: Panel, uni: pd.DataFrame | None = None,
                 n_tradable: int | None = None):
        self.panel = panel
        self.T, self.N = panel.T, panel.N
        d = panel.data
        self.uni = uni if uni is not None else load_universe()
        self.n_tradable = n_tradable if n_tradable is not None else len(self.uni)
        self.codes = self.uni["code"].astype(str).tolist()
        self.industries = self.uni["industry"].fillna("未知").astype(str).tolist()
        self.instruments = panel.instruments

        # 原始价格（用于成交可行性判断）；ffill 价格（用于估值，避免停牌造成 NaN）
        self.open = d["open"]
        self.high = d["high"]
        self.low = d["low"]
        self.close = d["close"]
        self.volume = d["volume"]
        eff = pd.DataFrame(self.close, index=panel.dates, columns=self.instruments).ffill().bfill()
        self.close_eff = eff.to_numpy(dtype=np.float64)
        prev = eff.shift(1).to_numpy(dtype=np.float64)
        self.prev_close = prev
        self.ma5 = eff.rolling(5, min_periods=5).mean().to_numpy(dtype=np.float64)
        self.ma20 = eff.rolling(20, min_periods=20).mean().to_numpy(dtype=np.float64)

        self.limit_up = np.array([1.195 if is_chi_next_or_star(c) else 1.095 for c in self.codes]
                                 + [1.10] * (self.N - len(self.codes)))
        self.limit_dn = np.array([0.805 if is_chi_next_or_star(c) else 0.905 for c in self.codes]
                                 + [0.90] * (self.N - len(self.codes)))

        # 评估起点前一交易日作为信号日，保证第一笔交易在 EVAL_START 当日开盘成交
        self.start_idx = next((i for i, x in enumerate(panel.dates) if x >= EVAL_START), None)
        if self.start_idx is None:
            raise ValueError("评估区间无交易日")
        if self.start_idx < 1:
            raise ValueError("评估起点需至少一个预热交易日")

    # ---------------- 成交可行性 ----------------
    def _can_buy(self, t: int, j: int) -> bool:
        v = self.volume[t, j]
        op = self.open[t, j]
        pc = self.prev_close[t, j] if t > 0 else np.nan
        hi, lo = self.high[t, j], self.low[t, j]
        if not (np.isfinite(v) and v > 0) or not np.isfinite(op) or op <= 0:
            return False
        if not np.isfinite(pc) or pc <= 0:
            return False
        if (hi == lo) and (op >= pc * self.limit_up[j]):   # 一字涨停
            return False
        return True

    def _can_sell(self, t: int, j: int) -> bool:
        v = self.volume[t, j]
        op = self.open[t, j]
        pc = self.prev_close[t, j] if t > 0 else np.nan
        hi, lo = self.high[t, j], self.low[t, j]
        if not (np.isfinite(v) and v > 0) or not np.isfinite(op) or op <= 0:
            return False
        if not np.isfinite(pc) or pc <= 0:
            return False
        if (hi == lo) and (op <= pc * self.limit_dn[j]):   # 一字跌停
            return False
        return True

    # ---------------- 主循环 ----------------
    def run(self, spec: StrategySpec) -> dict:
        holdings: dict[int, Position] = {}
        pending_buys: list[Candidate] = []
        pending_sells: list[tuple[int, str]] = []
        cash = 1.0
        nav: dict[str, float] = {}
        exposure: dict[str, float] = {}
        trades: list[Trade] = []
        exit_reasons: Counter = Counter()
        decision_equity = 1.0
        skipped_buy = Counter()

        for t in range(self.start_idx - 1, self.T):
            dt = self.panel.dates[t]

            # ---- T+1 开盘撮合（先卖后买）----
            if t >= self.start_idx:
                for j, reason in pending_sells:
                    pos = holdings.get(j)
                    if pos is None or not self._can_sell(t, j):
                        continue                    # 停牌/一字跌停 -> 顺延
                    price = float(self.open[t, j])
                    proceeds = pos.shares * price * (1.0 - SELL_COST)
                    cash += proceeds
                    net = proceeds - pos.cost_cash
                    trades.append(Trade(
                        instrument=self.instruments[j], industry=self.industries[j],
                        entry_date=self.panel.dates[pos.entry_t], exit_date=dt,
                        entry_price=pos.entry_price, exit_price=price,
                        net_pnl=net, net_ret=net / pos.cost_cash,
                        hold_days=t - pos.entry_t, reason=reason,
                    ))
                    exit_reasons[reason] += 1
                    del holdings[j]
                pending_sells = []

                for cand in pending_buys:
                    j = cand.j
                    if j in holdings:
                        skipped_buy["already_held"] += 1
                        continue
                    # 决策日(t-1)收盘确定的持仓上限/行业约束，撮合时用最新持仓状态复核
                    cap = spec.max_positions(t - 1)
                    if len(holdings) >= cap:
                        skipped_buy["slot_limit"] += 1
                        continue
                    ind = self.industries[j]
                    if sum(1 for p in holdings.values() if self.industries[p.j] == ind) >= MAX_PER_INDUSTRY:
                        skipped_buy["industry_limit"] += 1
                        continue
                    if not self._can_buy(t, j):
                        skipped_buy["limit_or_suspended"] += 1
                        continue
                    price = float(self.open[t, j])
                    outlay = TARGET_WEIGHT * decision_equity
                    if cash < outlay:
                        skipped_buy["cash"] += 1
                        continue
                    shares = outlay / (price * (1.0 + BUY_COST))
                    cost = shares * price * (1.0 + BUY_COST)
                    cash -= cost
                    cp = float(self.close_eff[t, j])
                    pos = Position(j=j, shares=shares, entry_price=price, entry_t=t,
                                   cost_cash=cost, peak_close=max(cp, price),
                                   meta=dict(cand.meta))
                    holdings[j] = pos
                    spec.on_fill(t, pos)
                pending_buys = []

            # ---- 收盘估值 ----
            equity = cash + sum(p.shares * self.close_eff[t, p.j] for p in holdings.values())
            if not np.isfinite(equity):
                raise RuntimeError(f"NAV 出现非有限值: {dt}")
            if t >= self.start_idx - 1:      # 评估前一日作为净值基准日 (=1.0)
                nav[dt] = float(equity)
                exposure[dt] = (sum(p.shares * self.close_eff[t, p.j] for p in holdings.values())
                                / equity) if equity > 0 else 0.0
            decision_equity = equity

            # ---- 收盘生成 T+1 订单 ----
            if t == self.T - 1:
                # 末日强制平仓（按收盘价计成本），保证无悬空持仓
                for j, pos in list(holdings.items()):
                    price = float(self.close_eff[t, j])
                    proceeds = pos.shares * price * (1.0 - SELL_COST)
                    cash += proceeds
                    net = proceeds - pos.cost_cash
                    trades.append(Trade(
                        instrument=self.instruments[j], industry=self.industries[j],
                        entry_date=self.panel.dates[pos.entry_t], exit_date=dt,
                        entry_price=pos.entry_price, exit_price=price,
                        net_pnl=net, net_ret=net / pos.cost_cash,
                        hold_days=t - pos.entry_t, reason="end_of_data",
                    ))
                    exit_reasons["end_of_data"] += 1
                    del holdings[j]
                nav[dt] = float(cash)
                continue

            pending_buys = []
            for j, pos in holdings.items():
                c = float(self.close_eff[t, j])
                pos.peak_close = max(pos.peak_close, c)   # 最高浮盈跟踪（收盘口径）
                if j in [x[0] for x in pending_sells]:
                    continue
                ma5 = float(self.ma5[t, j])
                reason = spec.should_exit(pos, t, c, ma5)
                if reason:
                    pending_sells.append((j, reason))
            if spec.candidates is not None:
                pending_buys = spec.candidates(t, holdings, decision_equity)

            # 避免当日卖出且当日又计划买入同一标的（排序阶段去重，撮合阶段再复核）
            sell_js = {j for j, _ in pending_sells}
            pending_buys = [c for c in pending_buys if c.j not in sell_js]

        nav_s = pd.Series(nav, dtype=float)
        if nav_s.isna().any() or not np.isfinite(nav_s).all():
            raise RuntimeError("净值序列包含 NaN/Inf")
        return dict(name=spec.name, nav=nav_s,
                    exposure=pd.Series(exposure, dtype=float), trades=trades,
                    exit_reasons=dict(exit_reasons),
                    skipped_buy=dict(skipped_buy))


# --------------------------------------------------------------------------- #
# 基准
# --------------------------------------------------------------------------- #
def benchmark_nav(panel: Panel, n_tradable: int, start_idx: int,
                  fallback_large: int | None = None) -> tuple[pd.Series, pd.Series, dict]:
    """EQ500 等权每日再平衡 + HS300；返回 (eq_nav, hs_nav, meta)。"""
    c = pd.DataFrame(panel.data["close"], index=panel.dates, columns=panel.instruments)
    ret = c.iloc[:, :n_tradable].pct_change(fill_method=None)
    eq_ret = ret.mean(axis=1, skipna=True).fillna(0.0).clip(-0.5, 0.5)
    eq = (1.0 + eq_ret).cumprod()
    base = eq.iloc[start_idx - 1]
    eq_nav = eq / base
    eq_nav.iloc[:start_idx - 1] = 1.0

    has_index = INDEX_INST in panel.instruments
    meta = {}
    if has_index:
        hs = c[INDEX_INST].pct_change(fill_method=None).fillna(0.0)
        hs_nav = (1.0 + hs).cumprod()
        hs_nav = hs_nav / hs_nav.iloc[start_idx - 1]
        hs_nav.iloc[:start_idx - 1] = 1.0
        meta["hs300_source"] = "sh000300 (features 中存在，price index 前复权口径)"
    else:
        k = fallback_large or min(180, n_tradable)
        hs = c.iloc[:, :k].pct_change(fill_method=None).mean(axis=1, skipna=True).fillna(0.0)
        hs_nav = (1.0 + hs).cumprod()
        hs_nav = hs_nav / hs_nav.iloc[start_idx - 1]
        hs_nav.iloc[:start_idx - 1] = 1.0
        meta["hs300_source"] = f"sh000300 不存在，使用 large {k} 支等权代替"
    return eq_nav.loc[panel.dates[start_idx - 1]:], hs_nav.loc[panel.dates[start_idx - 1]:], meta


# --------------------------------------------------------------------------- #
# 绩效统计
# --------------------------------------------------------------------------- #
def perf_stats(nav: pd.Series, start: str | None = None,
               end: str | None = None) -> dict:
    s = nav.copy()
    if start is not None:
        s = s[s.index >= start]
        # 保留窗口前最后一个净值作为收益计算基准（不在统计样本内）
    if end is not None:
        s = s[s.index <= end]
    if len(s) < 2:
        return dict(n_days=0)
    r = s.pct_change(fill_method=None).iloc[1:]
    r = r[np.isfinite(r)]
    n = len(r)
    total = float(s.iloc[-1] / s.iloc[0] - 1.0)
    years = n / TRADING_DAYS
    cagr = float((s.iloc[-1] / s.iloc[0]) ** (1.0 / years) - 1.0) if years > 0 else 0.0
    curve = s.to_numpy(dtype=float)
    dd = curve / np.maximum.accumulate(curve) - 1.0
    maxdd = float(abs(dd.min()))
    sd = float(r.std(ddof=1)) if n > 1 else 0.0
    sharpe = float(r.mean() / sd * np.sqrt(TRADING_DAYS)) if sd > 0 else 0.0
    calmar = float(cagr / maxdd) if maxdd > 0 else 0.0
    return dict(n_days=int(n), years=round(years, 2),
                total_return=round(total, 6), cagr=round(cagr, 6),
                maxdd=round(maxdd, 6), sharpe=round(sharpe, 4),
                calmar=round(calmar, 4))


def trade_stats(trades: list[Trade]) -> dict:
    if not trades:
        return dict(n_trades=0, win_rate=0.0, profit_loss_ratio=0.0,
                    avg_hold_days=0.0, avg_net_ret=0.0)
    wins = [t.net_ret for t in trades if t.net_ret > 0]
    losses = [t.net_ret for t in trades if t.net_ret <= 0]
    aw = float(np.mean(wins)) if wins else 0.0
    al = float(abs(np.mean(losses))) if losses else 0.0
    return dict(n_trades=len(trades),
                win_rate=round(len(wins) / len(trades), 6),
                profit_loss_ratio=round(aw / al, 4) if al > 0 else 0.0,
                avg_win=round(aw, 6), avg_loss=round(-al, 6),
                avg_hold_days=round(float(np.mean([t.hold_days for t in trades])), 2),
                avg_net_ret=round(float(np.mean([t.net_ret for t in trades])), 6))


def yearly_returns(nav: pd.Series) -> dict:
    r = nav.pct_change(fill_method=None).iloc[1:]
    out = {}
    for y, g in r.groupby(r.index.str[:4]):
        out[y] = round(float((1.0 + g).prod() - 1.0), 6)
    return out


def avg_exposure(nav: pd.Series, exposures: pd.Series) -> float:
    x = exposures.reindex(nav.index).fillna(0.0)
    return round(float(x.mean()), 6) if len(x) else 0.0


def sanitize(obj):
    """递归把 numpy 标量转 Python，NaN/Inf 转 None，保证 JSON 干净。"""
    if isinstance(obj, dict):
        return {str(k): sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if np.isfinite(v) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj

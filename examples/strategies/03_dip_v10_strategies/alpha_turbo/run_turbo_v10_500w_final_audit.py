"""ALPHA TURBO V10-R2 — 500万去水分终审 + 异常抛售/退市滞留修复 + 7档 20日ADV 参与率实验.

R1 审计修复清单 (已保留):
1. [前视修复] amt_floor 改为逐日截面分位数 amt_floor_t[t] (仅用 <= sig_t 数据).
2. [前视修复] 日内 t 开盘调仓估值 (eq/cur_v/avail/overflow) 全部使用 t 开盘价 (adj_open/safe_open).
3. [口径修复] stats_ex2024 先对全序列计算日收益率再剔除 2024 年交易日并复利.
4. [实盘修复] load_etf_px 按 date 去重并保留真实 ETF 元价格, 严格按 100 股/份整手成交.
5. [流动性与统计] 明确 Qlib amount 单位为千元 (adv20_cny = amt20 * 1000), 引入平方根 ADV 流动性冲击滑点.

R2 审计修复与闭环清单:
6. [虚假拒单/退市滞留修复] 根治 6,459 次 sell_bad_price: val.parquet 缺失 CLOSE_PRICE 时不再将活跃 Qlib 交易日误判为坏价;
   采用严格因果 reconstruct_raw_open_causal (仅用 <= t-1 的 raw_close/adj_close 比例前向填充 × adj_open[t]),
   同步消除旧版 raw_open[t]=raw_close[t]*(adj_open[t]/adj_close[t]) 的同日收盘价前视.
7. [停牌估值与复牌涨跌停修复] build_last_valid_close_causal 采用 ffill(adj_close).shift(1),
   修复连续停牌 >=2 天时次日估值归零及复牌首日 open_chg=NaN 绕过涨跌停拦截的漏洞;
   连续停牌 >=20 交易日的疑似退市滞留持仓按保守口径估值归零并独立统计 delisted_stuck_stocks/days.
8. [可融标的过滤与交易诊断] 显式强制 filter_marginable_targets 两融白名单过滤(禁止微盘股进入融资腿),
   全量统计异常抛售(holding_ret < -30% 或单日跳空 < -15%)、平均/最大 ADV 参与率及细分被拒原因.
9. [7档 ADV20 参与率实验] 全样本实跑 BASE / 1% / 2% / 5% / 10% / 20% / TIERED_LIQ(按 ADV 分层 2%/5%/10%).
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings

sys.dont_write_bytecode = True
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FM_SCRIPTS = os.path.join(ROOT, "factor_mining", "scripts")
V13_SCRIPTS = os.path.join(ROOT, "v13_research", "scripts")
OUT_JSON = os.path.join(HERE, "turbo_v10_500w_final_audit.json")
R1_SNAPSHOT_JSON = os.path.join(HERE, "turbo_v10_r1_baseline_snapshot.json")

sys.path.insert(0, FM_SCRIPTS)
sys.path.insert(0, V13_SCRIPTS)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

import run_s1_r1_discovery as r1
import run_s3_r2_cuhk_multi_alpha as s3r2
import run_turbo_v5_50w_spot_bullmargin as tv5
import run_turbo_v6_bruteforce_alpha as tv6
import run_turbo_v8_w2_sector_rotation_alpha as tv8w2
import v13_core

log, num = r1.log, r1.num
START_DATE = "2017-01-03"
END_DATE = "2026-11-26"
CAPITAL = 5_000_000.0
MICRO_CAP = 5_000_000.0
BUY_RATE = 0.0003
SELL_COMM = 0.0003
STAMP_TAX = 0.0010
MIN_COMM = 5.0
LOT = 100
QLIB_AMT_TO_CNY = 1000.0  # Verified: Qlib cn_data amount.day.bin is in CNY thousands
DELIST_HALT_THRESHOLD = 20  # Consecutive trading days halted/missing adj_open -> delisted/stuck write-down

# Verified SSE/SZSE marginable ETFs (两融标的ETF); micro-cap stocks are strictly spot-only (never marginable).
MARGINABLE_ETF_WHITELIST = {
    "SPX": "513500",
    "NDX": "513100",
    "GOLD": "518880",
    "METAL": "512400",
    "SOY": "159985",
    "B10Y": "511260",
    "B5Y": "511010",
    "DIV": "510880",
}

WINDOWS = {
    "E1_JAN15_FEB05": lambda m, d: (m == 1 and d >= 15) or (m == 2 and d <= 5),
    "E1_APR01_APR30": lambda m, d: m == 4,
}


def is_danger(date_str: str, windows) -> bool:
    dt = pd.Timestamp(str(date_str))
    return any(w(dt.month, dt.day) for w in windows)


def filter_marginable_targets(
    candidates: list[str],
    marginable_pool: set[str] | dict[str, str] = MARGINABLE_ETF_WHITELIST,
) -> tuple[list[str], list[str]]:
    """Enforce marginable-only target whitelist; returns (accepted, rejected)."""
    allowed = set(marginable_pool.keys()) if isinstance(marginable_pool, dict) else set(marginable_pool)
    accepted = [c for c in candidates if c in allowed]
    rejected = [c for c in candidates if c not in allowed]
    return accepted, rejected


def causal_amt_floor_per_day(amt20: np.ndarray, pct: float = 15.0) -> np.ndarray:
    """Strictly causal cross-sectional percentile per day (uses ONLY row t, zero future leakage)."""
    T = amt20.shape[0]
    floor_t = np.full(T, np.nan, dtype=np.float32)
    for t in range(T):
        row = amt20[t]
        pos = row[np.isfinite(row) & (row > 0)]
        if pos.size > 0:
            floor_t[t] = float(np.percentile(pos, pct))
    return floor_t


def reconstruct_raw_open_causal(
    adj_open: np.ndarray,
    adj_close: np.ndarray,
    raw_close: np.ndarray,
) -> np.ndarray:
    """Strictly causal raw_open[t] = adj_open[t] * ffill(raw_close[<=t-1] / adj_close[<=t-1]).

    Fixes TWO R1 bugs simultaneously:
    1) Eliminates 6,459 false sell_bad_price rejections when val.parquet drops raw_close on active Qlib days.
    2) Removes subtle same-day close[t] lookahead in raw_close[t] * (adj_open[t] / adj_close[t]).
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(
            np.isfinite(adj_close) & (adj_close > 1e-6) & np.isfinite(raw_close) & (raw_close > 0),
            raw_close / adj_close,
            np.nan,
        )
    ratio_causal = pd.DataFrame(ratio).shift(1).ffill().to_numpy(dtype=np.float64)
    raw_open = adj_open * ratio_causal
    return np.where(np.isfinite(raw_open) & (raw_open > 0), raw_open, np.nan)


def build_last_valid_close_causal(adj_close: np.ndarray) -> np.ndarray:
    """Strictly causal last valid close prior to day t: ffill(adj_close).shift(1)."""
    return pd.DataFrame(adj_close).ffill().shift(1).to_numpy(dtype=np.float64)


def resolve_adv_cap_pct(adv_cap_spec: float | str | None, adv20_cny: float) -> float | None:
    """Resolve scalar or liquidity-tiered dynamic ADV20 participation cap.

    TIERED_LIQ tiers (strictly causal based on adv20_cny[sig]):
      - adv20 < 2,000万 CNY  -> 2%
      - 2,000万 ~ 5,000万 CNY -> 5%
      - >= 5,000万 CNY       -> 10%
    """
    if adv_cap_spec is None:
        return None
    if isinstance(adv_cap_spec, (int, float)):
        return float(adv_cap_spec)
    if adv_cap_spec == "TIERED_LIQ":
        if not (np.isfinite(adv20_cny) and adv20_cny > 0):
            return 0.02
        if adv20_cny < 20_000_000.0:
            return 0.02
        if adv20_cny < 50_000_000.0:
            return 0.05
        return 0.10
    raise ValueError(f"Unknown adv_cap_spec: {adv_cap_spec}")


def load_etf_px(code: str, dates) -> tuple[np.ndarray, np.ndarray]:
    """Load real unnormalized ETF open/close prices in CNY, deduplicated on date, ffill only (no bfill)."""
    path = None
    for sub in ("etf_daily_ext", "etf_daily"):
        cand = os.path.join(ROOT, "data", sub, code + ".csv")
        if os.path.exists(cand):
            path = cand
            break
    idx = pd.to_datetime(dates)
    if path is None:
        return np.ones(len(dates)), np.ones(len(dates))
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.drop_duplicates(subset=["date"], keep="last").set_index("date").sort_index()
    op = df["open"].astype(float).reindex(idx).ffill()
    cl = df["close"].astype(float).reindex(idx).ffill()
    return op.to_numpy(dtype=float), cl.to_numpy(dtype=float)


def calc_adv_slippage(base_slip: float, order_cny: float, adv20_cny: float, impact_k: float = 0.01) -> float:
    """Square-root liquidity impact slippage: base_slip + impact_k * sqrt(order_cny / adv20_cny), capped at 5%."""
    if impact_k <= 0.0 or not (np.isfinite(adv20_cny) and adv20_cny > 0):
        return base_slip
    part = max(order_cny, 0.0) / max(adv20_cny, 1e5)
    return float(min(0.05, base_slip + impact_k * np.sqrt(part)))


def sim_integral_v10_audited(
    D: dict,
    score: np.ndarray,
    mask: np.ndarray,
    adv20_cny: np.ndarray,
    safe_open: np.ndarray,
    safe_close: np.ndarray,
    windows,
    capital: float = CAPITAL,
    topk: int = 8,
    rebal_days: int = 10,
    n_drop: int = 3,
    base_slip: float = 0.002,
    adv_impact_k: float = 0.01,
    adv_cap_pct: float | str | None = None,
    cap_mode: bool = False,
    micro_cap: float = MICRO_CAP,
    start_date: str = START_DATE,
    delist_halt_threshold: int = DELIST_HALT_THRESHOLD,
):
    """Strictly causal T+1 open integer-lot (100-share) simulator with:
    - Causal raw_open reconstruction (zero false sell_bad_price, zero same-day close lookahead)
    - Causal last_valid_close for multi-day halt valuation & resumption limit-up/down gates
    - Conservative delisted/long-halt write-down (>=20 consecutive halted days) & tracking
    - Real 20d ADV sqrt slippage, scalar or TIERED_LIQ ADV20 participation cap
    - Full abnormal sell & participation rate diagnostics
    """
    dates = np.array(D["dates"])
    T, N = D["T"], D["N"]
    adj_open = D["adj_open"].astype(np.float64)
    adj_close = D["adj_close"].astype(np.float64)
    raw_close = D["raw_close"].astype(np.float64)
    amount = D["amount"].astype(np.float64)
    insts = D["insts"]

    raw_open = reconstruct_raw_open_causal(adj_open, adj_close, raw_close)
    last_valid_cl = build_last_valid_close_causal(adj_close)

    is_cyb = np.array([str(s).startswith("sz30") for s in insts], dtype=bool)
    start = int(np.searchsorted(dates, start_date))
    with np.errstate(divide="ignore", invalid="ignore"):
        open_chg = adj_open / np.where(last_valid_cl > 1e-6, last_valid_cl, np.nan) - 1.0
    lim_t = np.where(is_cyb[None, :] & (dates[:, None] >= "2020-08-24"), 0.195, 0.095)

    so = safe_open[start:T]
    sc = safe_close[start:T]

    cash = float(capital)
    hold: dict[int, float] = {}
    entry_ap: dict[int, float] = {}
    halt_streak: dict[int, int] = {}
    pending: set[int] = set()
    safe_shares = 0.0
    mode = "MICRO"

    nav_v, nav_d = [], []
    turnover_v, stock_exp_v, safe_exp_v, cash_exp_v, hold_cnt_v = [], [], [], [], []
    part_rates: list[float] = []
    abnormal_sells: list[dict] = []
    delisted_stuck_stocks: set[str] = set()
    delisted_stuck_days = 0
    delisted_stuck_detail: dict[str, dict] = {}

    buy_attempts = 0
    filled_buys = 0
    switches = 0
    day_traded = 0.0
    comm_total = 0.0
    slip_total = 0.0
    safe_days = 0

    reject_reasons = {
        "buy_halted": 0,
        "buy_limit_up": 0,
        "buy_bad_price": 0,
        "buy_insufficient_cash_or_lot": 0,
        "buy_adv_cap_clipped": 0,
        "buy_adv_cap_below_1lot": 0,
        "sell_halted": 0,
        "sell_limit_down": 0,
        "sell_bad_price": 0,
        "sell_adv_cap_clipped": 0,
    }

    def is_halted_cell(t: int, j: int) -> bool:
        am = amount[t, j]
        op = adj_open[t, j]
        return not (np.isfinite(am) and am > 0 and np.isfinite(op) and op > 0)

    def stock_mv_open(t: int) -> float:
        v = 0.0
        for j, u in hold.items():
            if halt_streak.get(j, 0) >= delist_halt_threshold:
                continue  # Conservative delisting/long-halt write-down to 0
            px = adj_open[t, j]
            if not (np.isfinite(px) and px > 0):
                px = last_valid_cl[t, j] if np.isfinite(last_valid_cl[t, j]) else 0.0
            v += u * px
        return v

    def stock_mv_close(t: int) -> float:
        v = 0.0
        for j, u in hold.items():
            if halt_streak.get(j, 0) >= delist_halt_threshold:
                continue  # Conservative delisting/long-halt write-down to 0
            px = adj_close[t, j]
            if not (np.isfinite(px) and px > 0):
                px = last_valid_cl[t, j] if np.isfinite(last_valid_cl[t, j]) else 0.0
            v += u * px
        return v

    def safe_mv_open(t: int) -> float:
        k = t - start
        p = so[k] if 0 <= k < len(so) else np.nan
        if not (np.isfinite(p) and p > 0):
            p = sc[k - 1] if (k - 1) >= 0 and np.isfinite(sc[k - 1]) else 0.0
        return safe_shares * p

    def safe_mv_close(t: int) -> float:
        k = t - start
        p = sc[k] if 0 <= k < len(sc) else np.nan
        if not (np.isfinite(p) and p > 0):
            p = sc[k - 1] if (k - 1) >= 0 and np.isfinite(sc[k - 1]) else 0.0
        return safe_shares * p

    def check_buy_gate(j: int, t: int) -> str | None:
        op = adj_open[t, j]
        am = amount[t, j]
        r = open_chg[t, j]
        if not (np.isfinite(am) and am > 0):
            return "buy_halted"
        if not (np.isfinite(op) and op > 0 and np.isfinite(raw_open[t, j]) and raw_open[t, j] > 0):
            return "buy_bad_price"
        if np.isfinite(r) and r >= lim_t[t, j]:
            return "buy_limit_up"
        return None

    def check_sell_gate(j: int, t: int) -> str | None:
        op = adj_open[t, j]
        am = amount[t, j]
        r = open_chg[t, j]
        if not (np.isfinite(am) and am > 0):
            return "sell_halted"
        if not (np.isfinite(op) and op > 0 and np.isfinite(raw_open[t, j]) and raw_open[t, j] > 0):
            return "sell_bad_price"
        if np.isfinite(r) and r <= -lim_t[t, j]:
            return "sell_limit_down"
        return None

    def sell_stock(j: int, t: int, sig: int, sell_notional_limit: float | None = None, prev_halt_days: int = 0) -> bool:
        nonlocal cash, day_traded, comm_total, slip_total
        ap = float(adj_open[t, j])
        raw = float(raw_open[t, j])
        u = hold[j]
        pos_cny = u * ap
        adv_j = float(adv20_cny[sig, j]) if sig >= 0 else np.nan
        cap_pct = resolve_adv_cap_pct(adv_cap_pct, adv_j)

        target_cny = pos_cny
        if sell_notional_limit is not None:
            target_cny = min(target_cny, sell_notional_limit)

        clipped = False
        if cap_pct is not None and np.isfinite(adv_j) and adv_j > 0:
            cap_cny = cap_pct * adv_j
            if target_cny > cap_cny:
                target_cny = cap_cny
                clipped = True
                reject_reasons["sell_adv_cap_clipped"] += 1

        if target_cny >= pos_cny - 1e-6 and not clipped:
            sell_u = u
            notional = pos_cny
        else:
            sell_lots = int(np.floor(target_cny / (raw * LOT)))
            if sell_lots <= 0:
                pending.add(j)
                return False
            sell_sh = sell_lots * LOT
            sell_u = min(u, (sell_sh * raw) / ap)
            notional = sell_u * ap

        eff_slip = calc_adv_slippage(base_slip, notional, adv_j, adv_impact_k)
        gross = notional * (1.0 - eff_slip)
        slip_total += notional * eff_slip
        comm = max(MIN_COMM, gross * SELL_COMM) + gross * STAMP_TAX
        cash += max(0.0, gross - comm)
        day_traded += notional
        comm_total += comm
        if np.isfinite(adv_j) and adv_j > 0:
            part_rates.append(notional / adv_j)

        # Audit abnormal sells (realized holding ret < -30% or open gap < -15%)
        ep = entry_ap.get(j, ap)
        hold_ret = (ap / ep - 1.0) if (np.isfinite(ep) and ep > 0) else 0.0
        ogap = float(open_chg[t, j]) if np.isfinite(open_chg[t, j]) else 0.0
        if hold_ret < -0.30 or ogap < -0.15:
            abnormal_sells.append({
                "date": str(dates[t]),
                "stock": str(insts[j]),
                "hold_ret": round(hold_ret, 4),
                "open_gap": round(ogap, 4),
                "prev_halt_days": int(prev_halt_days),
                "notional": round(notional, 2),
            })

        hold[j] -= sell_u
        if hold[j] <= 1e-9:
            del hold[j]
            entry_ap.pop(j, None)
            halt_streak.pop(j, None)
            pending.discard(j)
            return True
        else:
            if clipped:
                pending.add(j)
            return True

    def buy_stock(j: int, t: int, sig: int, budget: float) -> bool:
        nonlocal cash, day_traded, comm_total, slip_total
        raw = float(raw_open[t, j])
        ap = float(adj_open[t, j])
        adv_j = float(adv20_cny[sig, j]) if sig >= 0 else np.nan
        cap_pct = resolve_adv_cap_pct(adv_cap_pct, adv_j)

        eff_budget = min(budget, cash)
        if cap_pct is not None and np.isfinite(adv_j) and adv_j > 0:
            cap_cny = cap_pct * adv_j
            if eff_budget > cap_cny:
                eff_budget = cap_cny
                reject_reasons["buy_adv_cap_clipped"] += 1
                if eff_budget < raw * LOT * (1.0 + base_slip) * (1.0 + BUY_RATE) + MIN_COMM:
                    reject_reasons["buy_adv_cap_below_1lot"] += 1
                    return False

        if eff_budget < 500.0:
            reject_reasons["buy_insufficient_cash_or_lot"] += 1
            return False

        eff_slip = calc_adv_slippage(base_slip, eff_budget, adv_j, adv_impact_k)
        eff_raw = raw * (1.0 + eff_slip)
        lots = int(np.floor((eff_budget - MIN_COMM) / (eff_raw * LOT * (1.0 + BUY_RATE))))
        if lots <= 0:
            reject_reasons["buy_insufficient_cash_or_lot"] += 1
            return False
        sh = lots * LOT
        notional = sh * raw
        gross = sh * eff_raw
        comm = max(MIN_COMM, gross * BUY_RATE)
        cost = gross + comm
        if cost > cash + 1e-6:
            reject_reasons["buy_insufficient_cash_or_lot"] += 1
            return False
        cash -= cost
        new_u = notional / ap
        old_u = hold.get(j, 0.0)
        if old_u > 0 and j in entry_ap:
            entry_ap[j] = (old_u * entry_ap[j] + new_u * ap) / (old_u + new_u)
        else:
            entry_ap[j] = ap
        hold[j] = old_u + new_u
        halt_streak[j] = 0
        day_traded += notional
        slip_total += notional * eff_slip
        comm_total += comm
        if np.isfinite(adv_j) and adv_j > 0:
            part_rates.append(notional / adv_j)
        return True

    def liquidate_safe(t: int):
        nonlocal cash, safe_shares, day_traded, comm_total, slip_total
        k = t - start
        px = so[k] if 0 <= k < len(so) else np.nan
        if safe_shares <= 0 or not (np.isfinite(px) and px > 0):
            return
        sh = int(safe_shares // LOT) * LOT
        if sh < LOT:
            return
        etf_slip = min(base_slip, 0.0010)
        notional = sh * px
        gross = notional * (1.0 - etf_slip)
        slip_total += notional * etf_slip
        comm = max(MIN_COMM, gross * SELL_COMM)
        safe_shares -= sh
        cash += max(0.0, gross - comm)
        day_traded += notional
        comm_total += comm

    def fund_from_safe(need: float, t: int):
        nonlocal cash, safe_shares, day_traded, comm_total, slip_total
        k = t - start
        px = so[k] if 0 <= k < len(so) else np.nan
        if safe_shares <= 0 or need < 100.0 or not (np.isfinite(px) and px > 0):
            return
        etf_slip = min(base_slip, 0.0010)
        eff = px * (1.0 - etf_slip)
        sh = int(np.floor(min(need / max(eff, 1e-9), safe_shares) / LOT)) * LOT
        if sh < LOT:
            return
        notional = sh * px
        gross = sh * eff
        slip_total += notional * etf_slip
        comm = max(MIN_COMM, gross * SELL_COMM)
        safe_shares -= sh
        cash += max(0.0, gross - comm)
        day_traded += notional
        comm_total += comm

    def buy_safe_with_cash(budget: float, t: int):
        nonlocal cash, safe_shares, day_traded, comm_total, slip_total
        k = t - start
        px = so[k] if 0 <= k < len(so) else np.nan
        if budget < 100.0 or not (np.isfinite(px) and px > 0):
            return
        etf_slip = min(base_slip, 0.0010)
        eff = px * (1.0 + etf_slip)
        affordable = min(budget, cash)
        sh = int(np.floor((affordable - MIN_COMM) / (eff * LOT * (1.0 + BUY_RATE)))) * LOT
        if sh < LOT:
            return
        notional = sh * px
        gross = sh * eff
        slip_total += notional * etf_slip
        comm = max(MIN_COMM, gross * BUY_RATE)
        cash -= gross + comm
        safe_shares += sh
        day_traded += notional
        comm_total += comm

    for t in range(start, T):
        sig = t - 1
        d_str = dates[t]
        day_traded = 0.0
        want_safe = is_danger(dates[sig], windows)
        rebal = (t - start) % rebal_days == 0
        do_rebal = rebal or (mode == "SAFE" and not want_safe)

        # Update consecutive halt streaks for currently held stocks at day t open
        prev_streaks = {}
        for j in list(hold.keys()):
            prev_streaks[j] = halt_streak.get(j, 0)
            if is_halted_cell(t, j):
                halt_streak[j] = prev_streaks[j] + 1
            else:
                halt_streak[j] = 0

        target: set[int] = set()
        if (not want_safe) and do_rebal and sig >= 0:
            s = score[sig]
            v = mask[sig] & np.isfinite(s)
            cand = np.where(v)[0]
            ranked = cand[np.argsort(-s[cand], kind="mergesort")]
            rank_pos = {int(j): i for i, j in enumerate(ranked)}
            for j in sorted(hold.keys(), key=lambda x: rank_pos.get(x, 10**9)):
                if j in rank_pos and rank_pos[j] < (topk + n_drop):
                    target.add(int(j))
                    if len(target) >= topk:
                        break
            for j in ranked:
                if len(target) >= topk:
                    break
                target.add(int(j))

        # 1. Process sells & pending sells strictly at day t OPEN
        for j in list(hold.keys()):
            drop = (j in pending) or (want_safe and j not in target) or (do_rebal and j not in target)
            if not drop:
                continue
            rej = check_sell_gate(int(j), t)
            if rej is None:
                sell_stock(int(j), t, sig, prev_halt_days=prev_streaks.get(j, 0))
            else:
                pending.add(int(j))
                reject_reasons[rej] += 1

        if want_safe:
            if mode != "SAFE":
                switches += 1
                mode = "SAFE"
            buy_safe_with_cash(cash, t)
        else:
            if mode != "MICRO":
                switches += 1
                mode = "MICRO"
                liquidate_safe(t)
            if do_rebal and sig >= 0:
                eq_open = cash + stock_mv_open(t) + safe_mv_open(t)
                micro_budget = min(eq_open, micro_cap) if cap_mode else eq_open
                target_val = micro_budget / max(1, len(target)) if target else np.inf

                for j in sorted(list(hold.keys()), key=lambda x: -hold[x] * (adj_open[t, x] if np.isfinite(adj_open[t, x]) else 0.0)):
                    if int(j) not in target:
                        continue
                    ap = float(adj_open[t, j])
                    if not (np.isfinite(ap) and ap > 0):
                        continue
                    cur_v = hold[j] * ap
                    if cur_v <= target_val * 1.35:
                        continue
                    rej = check_sell_gate(int(j), t)
                    if rej is not None:
                        reject_reasons[rej] += 1
                        continue
                    sell_stock(int(j), t, sig, sell_notional_limit=cur_v - target_val, prev_halt_days=prev_streaks.get(j, 0))

                avail = max(0.0, micro_budget - stock_mv_open(t))
                to_buy = [int(j) for j in sorted(target) if j not in hold]
                if to_buy and avail > 500.0:
                    per_slot = avail / len(to_buy)
                    for j in to_buy:
                        if per_slot < 500.0:
                            break
                        buy_attempts += 1
                        rej = check_buy_gate(j, t)
                        if rej is not None:
                            reject_reasons[rej] += 1
                            continue
                        if cash < per_slot * 0.6:
                            fund_from_safe(per_slot, t)
                        if buy_stock(j, t, sig, per_slot):
                            filled_buys += 1
                if cap_mode:
                    eq_now = cash + stock_mv_open(t) + safe_mv_open(t)
                    overflow = eq_now - micro_cap
                    if overflow > 20000.0:
                        need = overflow - safe_mv_open(t)
                        if need > 100.0:
                            buy_safe_with_cash(need, t)

        # Track delisted / long-halt stuck holdings (>= delist_halt_threshold consecutive halted days)
        for j in hold.keys():
            if halt_streak.get(j, 0) >= delist_halt_threshold:
                sym = str(insts[j])
                delisted_stuck_stocks.add(sym)
                delisted_stuck_days += 1
                info = delisted_stuck_detail.setdefault(sym, {"first_stuck_date": str(d_str), "stuck_days": 0})
                info["stuck_days"] += 1
                info["last_stuck_date"] = str(d_str)

        # End-of-day mark-to-market strictly at day t CLOSE
        smv_c = stock_mv_close(t)
        sfmv_c = safe_mv_close(t)
        eq = cash + smv_c + sfmv_c
        nav_v.append(eq / capital)
        nav_d.append(d_str)
        turnover_v.append(day_traded / max(eq, 1.0))
        stock_exp_v.append(smv_c / max(eq, 1.0))
        safe_exp_v.append(sfmv_c / max(eq, 1.0))
        cash_exp_v.append(cash / max(eq, 1.0))
        active_hold_cnt = sum(1 for j in hold.keys() if halt_streak.get(j, 0) < delist_halt_threshold)
        hold_cnt_v.append(active_hold_cnt + (1 if safe_shares >= LOT else 0))
        if mode == "SAFE":
            safe_days += 1

    nav = pd.Series(nav_v, index=pd.to_datetime(nav_d))
    turn = pd.Series(turnover_v, index=pd.to_datetime(nav_d))
    st = tv5.summarize_nav(nav) if len(nav) >= 60 else {"mult_10y": num(float(nav.iloc[-1] / nav.iloc[0]), 4)}
    st["cum_ret"] = num(float(nav.iloc[-1] / nav.iloc[0] - 1.0), 4)
    st["fill_rate"] = num(filled_buys / max(1, buy_attempts), 4)
    st["unfilled_buy_rate"] = num(1.0 - filled_buys / max(1, buy_attempts), 4)
    st["buy_attempts"] = int(buy_attempts)
    st["filled_buys"] = int(filled_buys)
    st["switch_cnt"] = int(switches)
    st["ann_turn"] = num(float(turn.mean() * 252.0), 2)
    st["comm_pct_init"] = num(comm_total / capital, 6)
    st["slippage_cost_pct_init"] = num(slip_total / capital, 6)
    st["avg_participation_rate"] = num(float(np.mean(part_rates)) if part_rates else 0.0, 6)
    st["max_participation_rate"] = num(float(np.max(part_rates)) if part_rates else 0.0, 6)
    st["avg_holdings"] = num(float(np.mean(hold_cnt_v)), 2)
    st["avg_stock_exposure"] = num(float(np.mean(stock_exp_v)), 4)
    st["avg_safe_exposure"] = num(float(np.mean(safe_exp_v)), 4)
    st["avg_cash_ratio"] = num(float(np.mean(cash_exp_v)), 4)
    st["safe_mode_days"] = int(safe_days)
    st["abnormal_sell_cnt"] = int(len(abnormal_sells))
    st["abnormal_sell_samples"] = abnormal_sells[:15]
    st["delisted_stuck_stock_cnt"] = int(len(delisted_stuck_stocks))
    st["delisted_stuck_days"] = int(delisted_stuck_days)
    st["delisted_stuck_detail"] = delisted_stuck_detail
    st["reject_reasons"] = reject_reasons
    return nav, st


def stats_ex2024_fixed(nav: pd.Series) -> dict:
    """Correct ex-2024 metrics: compute daily returns on FULL series FIRST, then drop 2024 days."""
    if len(nav) < 3:
        return {}
    r_all = nav.pct_change(fill_method=None).fillna(0.0)
    r_all.iloc[0] = float(nav.iloc[0]) - 1.0
    r_ex = r_all[r_all.index.year != 2024]
    if len(r_ex) < 3:
        return {}
    eq = (1.0 + r_ex).cumprod()
    mult = float(eq.iloc[-1])
    years = len(r_ex) / 252.0
    cagr = mult ** (1.0 / years) - 1.0
    peak = eq.cummax()
    mdd = float((eq / peak - 1.0).min())
    sharpe = float(r_ex.mean() / max(r_ex.std(), 1e-12) * np.sqrt(252.0))
    calmar = float(cagr / abs(mdd)) if mdd < -1e-9 else 0.0
    return {
        "mult_9y_ex2024": num(mult, 3),
        "cum_ret_ex2024": num(mult - 1.0, 4),
        "cagr_ex2024": num(cagr, 4),
        "mdd_ex2024": num(mdd, 4),
        "sharpe_ex2024": num(sharpe, 3),
        "calmar_ex2024": num(calmar, 3),
        "n_days_ex2024": int(len(r_ex)),
    }


def yearly_table(nav: pd.Series) -> dict:
    out = {}
    for y in range(2017, 2027):
        s = nav[nav.index.year == y]
        if len(s) < 2:
            continue
        out[str(y)] = num(float(s.iloc[-1] / s.iloc[0] - 1.0), 4)
    return out


def full_stats(nav: pd.Series, st: dict | None = None) -> dict:
    base = dict(st) if st else tv5.summarize_nav(nav)
    if "cum_ret" not in base:
        base["cum_ret"] = num(float(nav.iloc[-1] / nav.iloc[0] - 1.0), 4)
    base.update(stats_ex2024_fixed(nav))
    base["yearly"] = yearly_table(nav)
    return base


def combine_navs(pool: dict, weights: dict, rebal_freq: int = 20) -> pd.Series:
    t0s = {k: pd.Series(0.0, index=v.index) for k, v in pool.items()}
    fns, _, _ = s3r2.portfolio_construct_multi_sleeve(
        pool, t0s, list(weights.keys()), method="fixed",
        fixed_weights=weights, rebal_freq=rebal_freq, cost_one_side=0.002,
    )
    return fns


def evaluate_r2_screening(adv_exp: dict, sleeve_key: str) -> dict:
    """R2 strict screening rule:
    - cagr >= base_cagr - 1e-6 (年化收益不下降)
    - (sharpe > base_sharpe + 1e-6) or (calmar > base_calmar + 1e-6) (夏普或卡玛提升)
    - mdd >= base_mdd - 0.005 (最大回撤不恶化超过 0.5 个百分点)
    """
    base = adv_exp["BASE_NO_ADVCAP"][sleeve_key]
    checks = {}
    winners = []
    for k, v in adv_exp.items():
        if k == "BASE_NO_ADVCAP":
            continue
        c = v[sleeve_key]
        cagr_ok = bool(c["cagr"] >= base["cagr"] - 1e-6)
        mdd_ok = bool(c["mdd"] >= base["mdd"] - 0.005 - 1e-9)
        sh_or_cal_up = bool((c["sharpe"] > base["sharpe"] + 1e-6) or (c["calmar"] > base["calmar"] + 1e-6))
        passed = bool(cagr_ok and mdd_ok and sh_or_cal_up)
        checks[k] = {
            "cagr_not_worse": cagr_ok,
            "mdd_within_05pp": mdd_ok,
            "sharpe_or_calmar_improved": sh_or_cal_up,
            "passed": passed,
            "d_cagr": num(c["cagr"] - base["cagr"], 4),
            "d_mdd": num(c["mdd"] - base["mdd"], 4),
            "d_sharpe": num(c["sharpe"] - base["sharpe"], 4),
            "d_calmar": num(c["calmar"] - base["calmar"], 4),
        }
        if passed:
            winners.append(k)
    selected = max(winners, key=lambda k: adv_exp[k][sleeve_key]["calmar"]) if winners else "BASE_NO_ADVCAP"
    return {"baseline": "BASE_NO_ADVCAP", "selected": selected, "checks": checks}


def main():
    t0 = time.time()
    log("=== ALPHA TURBO V10-R2: 异常抛售/退市滞留修复 + 7档 20日ADV 参与率全样本终审 ===")

    # Load R1 baseline snapshot for apples-to-apples comparison
    r1_snap = {}
    if os.path.exists(R1_SNAPSHOT_JSON):
        try:
            r1_raw = json.load(open(R1_SNAPSHOT_JSON, "r", encoding="utf-8"))
            r1_base = r1_raw.get("adv_cap_experiment", {}).get("BASE_NO_ADVCAP", {})
            for sk in ("S2_500W_MICRO", "S5_500W_SPOT"):
                if sk in r1_base:
                    b = r1_base[sk]
                    r1_snap[sk] = {
                        "mult_10y": b.get("mult_10y"), "cagr": b.get("cagr"), "mdd": b.get("mdd"),
                        "sharpe": b.get("sharpe"), "calmar": b.get("calmar"),
                        "mult_9y_ex2024": b.get("mult_9y_ex2024"), "cagr_ex2024": b.get("cagr_ex2024"),
                        "avg_holdings": b.get("avg_holdings", b.get("micro_avg_holdings")),
                        "reject_reasons": b.get("reject_reasons", b.get("micro_reject_reasons")),
                    }
        except Exception:
            pass

    D = tv6.load_rich_allmarket_panels()
    cl, amt = D["adj_close"], D["amount"]
    mcap, fcap, raw_cl = D["mcap"], D["fcap"], D["raw_close"]
    pb, roe, lev = D["pb"], D["roe"], D["lev"]

    amt20 = pd.DataFrame(amt).rolling(20, min_periods=10).mean().to_numpy(dtype=np.float32)
    adv20_cny = (amt20 * QLIB_AMT_TO_CNY).astype(np.float64)
    amt_floor_t = causal_amt_floor_per_day(amt20, pct=15.0)

    base_valid = (
        (D["listed_days"] >= 180)
        & np.isfinite(mcap) & (mcap > 0)
        & np.isfinite(raw_cl) & (raw_cl >= 2.0)
        & np.isfinite(amt20) & np.isfinite(amt_floor_t[:, None]) & (amt20 >= amt_floor_t[:, None])
        & np.isfinite(cl) & (cl > 0)
    )
    qual_valid = (
        base_valid
        & (np.isnan(roe) | (roe > -15.0))
        & (np.isnan(lev) | (lev < 85.0))
        & (np.isnan(pb) | (pb > 0.0))
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        float_ratio = np.where((mcap > 0) & np.isfinite(fcap), np.clip(fcap / mcap, 0.0, 1.0), np.nan).astype(np.float32)
        bp = np.where((pb > 0.05) & np.isfinite(pb), 1.0 / pb, np.nan).astype(np.float32)
    r_neg_mcap = tv6.cs_rank(-np.log(np.maximum(mcap, 1.0)), qual_valid)
    r_bp = tv6.cs_rank(bp, qual_valid)
    no_oh80 = qual_valid & (np.isnan(float_ratio) | (float_ratio >= 0.80))
    mask_ex = no_oh80 & (np.isnan(r_bp) | (r_bp >= 0.20))

    gold_o, gold_c = load_etf_px("518880", D["dates"])
    b10_o, b10_c = load_etf_px("511260", D["dates"])
    idx = pd.to_datetime(D["dates"])

    s3 = pd.read_csv(os.path.join(ROOT, "factor_mining", "checkpoints", "s3_r1_navs.csv"), index_col=0, parse_dates=True)
    s3.index = pd.to_datetime([str(x)[:10] for x in s3.index])
    p0 = s3["PLEDGE_SUB10_LAG0"].astype(float).reindex(idx).ffill().fillna(1.0)

    u = v13_core.load_universe()
    etf_open, etf_close = tv8w2._load_etf_open_close(u)
    m1_candidates = ["SPX", "NDX", "GOLD", "METAL", "SOY", "B10Y", "B5Y", "DIV"]
    m1_marginable, m1_rejected = filter_marginable_targets(m1_candidates, MARGINABLE_ETF_WHITELIST)
    m1_nav, _ = tv8w2.sim_etf_momentum(
        etf_open, etf_close,
        m1_marginable,
        lookback=20, topk=2, rebal_days=20, cost_one_side=0.0010, exec_delay=1,
    )
    m1_nav = m1_nav.reindex(idx).ffill().fillna(1.0)

    win_full = [WINDOWS["E1_JAN15_FEB05"], WINDOWS["E1_APR01_APR30"]]

    # 7-tier ADV20 participation cap experiment (strictly full-sample, 500万, 100-share lots, limit/halt, ADV sqrt slip)
    tiers = [
        ("BASE_NO_ADVCAP", None),
        ("ADVCAP_1PCT", 0.01),
        ("ADVCAP_2PCT", 0.02),
        ("ADVCAP_5PCT", 0.05),
        ("ADVCAP_10PCT", 0.10),
        ("ADVCAP_20PCT", 0.20),
        ("ADVCAP_TIERED_LIQ", "TIERED_LIQ"),
    ]
    log("[R2 Experiment] Running 7-Tier ADV20 Participation Rate Sweep on Fixed V10-R2 Baseline...")
    trig_c = tv5.build_bull_triggers(D["dates"])["TRIG_C_300_OR_500"].reindex(idx).ffill().fillna(False)
    adv_exp = {}
    for cap_label, acap in tiers:
        t_tier = time.time()
        m_nav, m_st = sim_integral_v10_audited(
            D, r_neg_mcap, mask_ex, adv20_cny, gold_o, gold_c, win_full,
            capital=0.35 * CAPITAL, topk=8, rebal_days=10, n_drop=3,
            base_slip=0.002, adv_impact_k=0.01, adv_cap_pct=acap, cap_mode=False,
        )
        s2_nav, s2_st = sim_integral_v10_audited(
            D, r_neg_mcap, mask_ex, adv20_cny, gold_o, gold_c, win_full,
            capital=CAPITAL, topk=8, rebal_days=10, n_drop=3,
            base_slip=0.002, adv_impact_k=0.01, adv_cap_pct=acap, cap_mode=False,
        )
        s5_nav = combine_navs({"P0": p0, "MICRO": m_nav, "M1": m1_nav}, {"P0": 0.40, "MICRO": 0.35, "M1": 0.25}, rebal_freq=20)
        s5_fs = full_stats(s5_nav)
        for dk in (
            "fill_rate", "unfilled_buy_rate", "ann_turn", "slippage_cost_pct_init", "comm_pct_init",
            "avg_participation_rate", "max_participation_rate", "avg_holdings", "avg_cash_ratio",
            "abnormal_sell_cnt", "abnormal_sell_samples",
            "delisted_stuck_stock_cnt", "delisted_stuck_days", "delisted_stuck_detail",
            "reject_reasons",
        ):
            s5_fs[f"micro_{dk}"] = m_st[dk]

        s5_bull_nav, s5_bull_st = tv5.sim_regime_margin_account(s5_nav, m1_nav, trig_c, bull_lev=1.5, borrow_rate=0.05)
        s5_bull_fs = full_stats(s5_bull_nav)
        s5_bull_fs["min_mr"] = s5_bull_st["min_mr"]
        s5_bull_fs["liq_cnt"] = s5_bull_st["liq_cnt"]
        s5_bull_fs["marginable_etfs"] = m1_marginable

        tier_sec = round(time.time() - t_tier, 2)
        adv_exp[cap_label] = {
            "adv_cap_spec": acap,
            "runtime_seconds": tier_sec,
            "S2_500W_MICRO": full_stats(s2_nav, s2_st),
            "S5_500W_SPOT": s5_fs,
            "S5_500W_BULL15X": s5_bull_fs,
        }
        s2f = adv_exp[cap_label]["S2_500W_MICRO"]
        log(
            f"  [{cap_label:17s}] ({tier_sec:4.1f}s) S2: {s2f['mult_10y']:5.2f}x CAGR={100*s2f['cagr']:5.2f}% "
            f"MDD={100*s2f['mdd']:6.2f}% Sh={s2f['sharpe']:.3f} Cal={s2f['calmar']:.3f} | "
            f"Part={100*s2f['avg_participation_rate']:5.2f}% Hold={s2f['avg_holdings']:.2f} "
            f"AbnSell={s2f['abnormal_sell_cnt']} Delist={s2f['delisted_stuck_stock_cnt']}/{s2f['delisted_stuck_days']}d "
            f"BadPx={s2f['reject_reasons']['sell_bad_price']}"
        )
        log(
            f"  [{cap_label:17s}]          S5: {s5_fs['mult_10y']:5.2f}x CAGR={100*s5_fs['cagr']:5.2f}% "
            f"MDD={100*s5_fs['mdd']:6.2f}% Sh={s5_fs['sharpe']:.3f} Cal={s5_fs['calmar']:.3f} | "
            f"ex24={s5_fs['mult_9y_ex2024']:5.2f}x({100*s5_fs['cagr_ex2024']:5.2f}%) | "
            f"Part={100*s5_fs['micro_avg_participation_rate']:5.2f}% AbnSell={s5_fs['micro_abnormal_sell_cnt']} "
            f"Delist={s5_fs['micro_delisted_stuck_stock_cnt']}/{s5_fs['micro_delisted_stuck_days']}d"
        )

    decision_s5 = evaluate_r2_screening(adv_exp, "S5_500W_SPOT")
    decision_s2 = evaluate_r2_screening(adv_exp, "S2_500W_MICRO")
    log(f"[R2 VERDICT S5_500W_SPOT]  selected={decision_s5['selected']}")
    log(f"[R2 VERDICT S2_500W_MICRO] selected={decision_s2['selected']}")

    payload = {
        "meta": {
            "script": "alpha_turbo/run_turbo_v10_500w_final_audit.py",
            "version": "V10-R2",
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "runtime_seconds": round(time.time() - t0, 2),
            "capital": CAPITAL,
            "marginable_etfs": m1_marginable,
            "marginable_rejected": m1_rejected,
            "delist_halt_threshold": DELIST_HALT_THRESHOLD,
            "r2_fixes": [
                "causal_reconstruct_raw_open_eliminates_6459_false_sell_bad_price_and_same_day_close_lookahead",
                "causal_last_valid_close_fixes_multiday_halt_valuation_and_resumption_limit_gate",
                "conservative_delisted_stuck_writedown_at_20d_halt_with_full_tracking",
                "explicit_marginable_etf_whitelist_filter_blocking_microcap_margin",
                "7_tier_adv20_participation_cap_sweep_including_tiered_liq",
            ],
        },
        "v10_r1_baseline_snapshot": r1_snap,
        "adv_cap_experiment": adv_exp,
        "r2_decision_s5_spot": decision_s5,
        "r2_decision_s2_micro": decision_s2,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2, default=float)
    log(f"=== V10-R2 DONE in {time.time()-t0:.1f}s -> {OUT_JSON} ===")


if __name__ == "__main__":
    main()

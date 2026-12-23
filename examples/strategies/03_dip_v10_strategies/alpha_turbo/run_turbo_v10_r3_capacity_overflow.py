"""ALPHA TURBO V10-R3 — 微盘容量硬上限 + 溢出 ETF (黄金/国债) 配置实测.

承接 V10-R2 审计基线 (turbo_v10_500w_final_audit.json):
- S2_500W_MICRO 固定 ADVCAP_10PCT
- S5_500W_SPOT  固定 ADVCAP_5PCT

实验矩阵 (6 档):
1. CAP_NONE                  (无硬上限, 复现 R2 选定档位)
2. CAP_500W_GOLD             (微盘上限 500万, 溢出 100% -> GOLD 518880)
3. CAP_500W_TBOND            (微盘上限 500万, 溢出 100% -> B10Y 511260)
4. CAP_500W_GOLD_TBOND_6040  (微盘上限 500万, 溢出 60% GOLD + 40% B10Y)
5. CAP_1500W_GOLD            (微盘上限 1500万, 溢出 100% -> GOLD 518880)
6. CAP_1500W_GOLD_TBOND_6040 (微盘上限 1500万, 溢出 60% GOLD + 40% B10Y)

核心约束:
- 严格继承 R1/R2: 100股整数手、涨跌停、停牌/退市估值(>=20d 停牌归零)、因果 raw_open 重建、20日ADV参与率、平方根ADV滑点、佣金/印花税、剔2024日收益切片口径。
- 溢出 ETF 仅允许仓库已核查且在两融白名单内的黄金/国债 ETF; 映射缺失记录并跳过, 不臆造代码。
- 溢出 ETF 买入/卖出严格执行 100 份整数手 + ETF 停牌(volume<=0/NaN)与涨跌停(±9.5%)拦截, 现金绝不为负, 总资产严格守恒。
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
R2_JSON = os.path.join(HERE, "turbo_v10_500w_final_audit.json")
OUT_JSON = os.path.join(HERE, "turbo_v10_r3_capacity_overflow.json")

sys.path.insert(0, FM_SCRIPTS)
sys.path.insert(0, V13_SCRIPTS)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

import run_s1_r1_discovery as r1
import run_turbo_v5_50w_spot_bullmargin as tv5
import run_turbo_v6_bruteforce_alpha as tv6
import run_turbo_v8_w2_sector_rotation_alpha as tv8w2
import run_turbo_v10_500w_final_audit as v10
import v13_core

log, num = r1.log, r1.num
START_DATE = v10.START_DATE
END_DATE = v10.END_DATE
CAPITAL = v10.CAPITAL
BUY_RATE = v10.BUY_RATE
SELL_COMM = v10.SELL_COMM
STAMP_TAX = v10.STAMP_TAX
MIN_COMM = v10.MIN_COMM
LOT = v10.LOT
QLIB_AMT_TO_CNY = v10.QLIB_AMT_TO_CNY
DELIST_HALT_THRESHOLD = v10.DELIST_HALT_THRESHOLD
ETF_LIM = 0.095

# Verified repo & marginable-whitelist Gold / Treasury ETFs only
OVERFLOW_ETF_WHITELIST = {
    "GOLD": "518880",
    "B10Y": "511260",
}


def load_etf_ohlcv(code: str, dates) -> dict | None:
    """Load real unnormalized ETF open/close/volume in CNY, deduplicated on date, NO bfill (strictly causal)."""
    path = None
    for sub in ("etf_daily_ext", "etf_daily"):
        cand = os.path.join(ROOT, "data", sub, f"{code}.csv")
        if os.path.exists(cand):
            path = cand
            break
    if path is None:
        return None
    idx = pd.to_datetime(dates)
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.drop_duplicates(subset=["date"], keep="last").set_index("date").sort_index()
    op = df["open"].astype(float).reindex(idx)
    cl = df["close"].astype(float).reindex(idx)
    if "volume" in df.columns:
        vol = df["volume"].astype(float).reindex(idx).fillna(0.0)
    else:
        vol = pd.Series(np.where(op.notna() & (op > 0), 1.0, 0.0), index=idx)
    # Causal last valid close prior to day t (NO bfill!)
    last_cl = cl.ffill().shift(1)
    return {
        "code": code,
        "path": path,
        "open": op.to_numpy(dtype=np.float64),
        "close": cl.to_numpy(dtype=np.float64),
        "last_close": last_cl.to_numpy(dtype=np.float64),
        "volume": vol.to_numpy(dtype=np.float64),
    }


def resolve_overflow_etf_weights(
    raw_weights: dict[str, float] | None,
    etf_data_pool: dict[str, dict | None],
    whitelist: dict[str, str] = OVERFLOW_ETF_WHITELIST,
) -> tuple[dict[str, float], list[str]]:
    """Filter overflow ETF weights against verified marginable whitelist & loaded repo files.

    Never fabricates codes; skips missing or non-whitelisted entries and records skipped names.
    """
    if not raw_weights:
        return {}, []
    valid = {}
    skipped = []
    for k, w in raw_weights.items():
        if w <= 0:
            continue
        if k not in whitelist or k not in etf_data_pool or etf_data_pool[k] is None:
            skipped.append(k)
            continue
        valid[k] = float(w)
    tot = sum(valid.values())
    if tot > 0:
        valid = {k: v / tot for k, v in valid.items()}
    return valid, skipped


def sim_v10_r3_capacity_overflow(
    D: dict,
    score: np.ndarray,
    mask: np.ndarray,
    adv20_cny: np.ndarray,
    safe_open: np.ndarray,
    safe_close: np.ndarray,
    windows,
    overflow_etf_pool: dict[str, dict | None] | None = None,
    overflow_weights: dict[str, float] | None = None,
    micro_cap: float | None = None,
    capital: float = CAPITAL,
    topk: int = 8,
    rebal_days: int = 10,
    n_drop: int = 3,
    base_slip: float = 0.002,
    adv_impact_k: float = 0.01,
    adv_cap_pct: float | str | None = None,
    start_date: str = START_DATE,
    delist_halt_threshold: int = DELIST_HALT_THRESHOLD,
    min_overflow_trade: float = 1000.0,
):
    """Strictly causal V10-R3 simulator with micro-cap hard capacity cap + overflow ETF sleeve."""
    dates = np.array(D["dates"])
    T, N = D["T"], D["N"]
    adj_open = D["adj_open"].astype(np.float64)
    adj_close = D["adj_close"].astype(np.float64)
    raw_close = D["raw_close"].astype(np.float64)
    amount = D["amount"].astype(np.float64)
    insts = D["insts"]

    raw_open = v10.reconstruct_raw_open_causal(adj_open, adj_close, raw_close)
    last_valid_cl = v10.build_last_valid_close_causal(adj_close)

    is_cyb = np.array([str(s).startswith("sz30") for s in insts], dtype=bool)
    start = int(np.searchsorted(dates, start_date))
    with np.errstate(divide="ignore", invalid="ignore"):
        open_chg = adj_open / np.where(last_valid_cl > 1e-6, last_valid_cl, np.nan) - 1.0
    lim_t = np.where(is_cyb[None, :] & (dates[:, None] >= "2020-08-24"), 0.195, 0.095)

    so = safe_open[start:T]
    sc = safe_close[start:T]

    etf_pool = overflow_etf_pool or {}
    norm_ov_weights, skipped_ov_etfs = resolve_overflow_etf_weights(overflow_weights, etf_pool)
    cap_active = (micro_cap is not None) and (micro_cap > 0) and (len(norm_ov_weights) > 0)

    cash = float(capital)
    hold: dict[int, float] = {}
    entry_ap: dict[int, float] = {}
    halt_streak: dict[int, int] = {}
    pending: set[int] = set()
    safe_shares = 0.0
    overflow_shares: dict[str, float] = {k: 0.0 for k in norm_ov_weights}
    mode = "MICRO"

    nav_v, nav_d = [], []
    turnover_v, stock_exp_v, safe_exp_v, ov_exp_v, cash_exp_v, hold_cnt_v = [], [], [], [], [], []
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
    overflow_cnt = 0
    overflow_buy_cny = 0.0
    overflow_sell_cny = 0.0
    min_cash_seen = float(capital)
    max_cap_excess_cny = 0.0
    max_conservation_err = 0.0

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
        "etf_buy_halted": 0,
        "etf_buy_limit_up": 0,
        "etf_sell_halted": 0,
        "etf_sell_limit_down": 0,
    }

    def is_halted_cell(t: int, j: int) -> bool:
        am = amount[t, j]
        op = adj_open[t, j]
        return not (np.isfinite(am) and am > 0 and np.isfinite(op) and op > 0)

    def stock_mv_open(t: int) -> float:
        v = 0.0
        for j, u in hold.items():
            if halt_streak.get(j, 0) >= delist_halt_threshold:
                continue
            px = adj_open[t, j]
            if not (np.isfinite(px) and px > 0):
                px = last_valid_cl[t, j] if np.isfinite(last_valid_cl[t, j]) else 0.0
            v += u * px
        return v

    def stock_mv_close(t: int) -> float:
        v = 0.0
        for j, u in hold.items():
            if halt_streak.get(j, 0) >= delist_halt_threshold:
                continue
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

    def overflow_mv_open(t: int) -> float:
        v = 0.0
        for ek, sh in overflow_shares.items():
            if sh <= 0:
                continue
            ed = etf_pool[ek]
            p = ed["open"][t]
            if not (np.isfinite(p) and p > 0):
                p = ed["last_close"][t] if np.isfinite(ed["last_close"][t]) else 0.0
            v += sh * p
        return v

    def overflow_mv_close(t: int) -> float:
        v = 0.0
        for ek, sh in overflow_shares.items():
            if sh <= 0:
                continue
            ed = etf_pool[ek]
            p = ed["close"][t]
            if not (np.isfinite(p) and p > 0):
                p = ed["last_close"][t] if np.isfinite(ed["last_close"][t]) else 0.0
            v += sh * p
        return v

    def check_etf_buy_gate(ek: str, t: int) -> str | None:
        ed = etf_pool[ek]
        op = ed["open"][t]
        vol = ed["volume"][t]
        lcl = ed["last_close"][t]
        if not (np.isfinite(op) and op > 0 and np.isfinite(vol) and vol > 0):
            return "etf_buy_halted"
        if np.isfinite(lcl) and lcl > 1e-6:
            if (op / lcl - 1.0) >= ETF_LIM:
                return "etf_buy_limit_up"
        return None

    def check_etf_sell_gate(ek: str, t: int) -> str | None:
        ed = etf_pool[ek]
        op = ed["open"][t]
        vol = ed["volume"][t]
        lcl = ed["last_close"][t]
        if not (np.isfinite(op) and op > 0 and np.isfinite(vol) and vol > 0):
            return "etf_sell_halted"
        if np.isfinite(lcl) and lcl > 1e-6:
            if (op / lcl - 1.0) <= -ETF_LIM:
                return "etf_sell_limit_down"
        return None

    def buy_overflow_etf(ek: str, budget: float, t: int) -> float:
        nonlocal cash, day_traded, comm_total, slip_total, overflow_cnt, overflow_buy_cny, max_conservation_err
        affordable = min(budget, cash)
        if affordable < min_overflow_trade:
            return 0.0
        rej = check_etf_buy_gate(ek, t)
        if rej is not None:
            reject_reasons[rej] += 1
            return 0.0
        px = float(etf_pool[ek]["open"][t])
        etf_slip = min(base_slip, 0.0010)
        eff = px * (1.0 + etf_slip)
        sh = int(np.floor((affordable - MIN_COMM) / (eff * LOT * (1.0 + BUY_RATE)))) * LOT
        if sh < LOT:
            return 0.0
        notional = sh * px
        gross = sh * eff
        slip_cny = notional * etf_slip
        comm = max(MIN_COMM, gross * BUY_RATE)
        cost = gross + comm
        if cost > cash + 1e-9:
            return 0.0
        eq_before = cash + overflow_shares[ek] * px
        cash -= cost
        overflow_shares[ek] += sh
        eq_after = cash + overflow_shares[ek] * px
        # Strict conservation check: eq_after == eq_before - (slip_cny + comm)
        err = abs((eq_before - eq_after) - (slip_cny + comm))
        if err > max_conservation_err:
            max_conservation_err = err
        day_traded += notional
        slip_total += slip_cny
        comm_total += comm
        overflow_cnt += 1
        overflow_buy_cny += notional
        return notional

    def fund_from_overflow_etfs(need: float, t: int) -> float:
        nonlocal cash, day_traded, comm_total, slip_total, overflow_sell_cny, max_conservation_err
        if need < min_overflow_trade:
            return 0.0
        ov_mv = overflow_mv_open(t)
        if ov_mv <= 0:
            return 0.0
        raised = 0.0
        etf_slip = min(base_slip, 0.0010)
        for ek in sorted(overflow_shares.keys()):
            sh_held = overflow_shares[ek]
            if sh_held < LOT:
                continue
            rej = check_etf_sell_gate(ek, t)
            if rej is not None:
                reject_reasons[rej] += 1
                continue
            px = float(etf_pool[ek]["open"][t])
            mv_k = sh_held * px
            want_k = need * (mv_k / ov_mv)
            eff = px * (1.0 - etf_slip)
            sh = int(np.floor(min(want_k / max(eff, 1e-9), sh_held) / LOT)) * LOT
            if sh < LOT:
                continue
            notional = sh * px
            gross = sh * eff
            slip_cny = notional * etf_slip
            comm = max(MIN_COMM, gross * SELL_COMM)
            eq_before = cash + overflow_shares[ek] * px
            overflow_shares[ek] -= sh
            proceeds = max(0.0, gross - comm)
            cash += proceeds
            eq_after = cash + overflow_shares[ek] * px
            err = abs((eq_before - eq_after) - (slip_cny + comm))
            if err > max_conservation_err:
                max_conservation_err = err
            day_traded += notional
            slip_total += slip_cny
            comm_total += comm
            overflow_sell_cny += notional
            raised += proceeds
        return raised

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
        cap_pct = v10.resolve_adv_cap_pct(adv_cap_pct, adv_j)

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
                if sell_notional_limit is None:
                    pending.add(j)
                return False
            sell_sh = sell_lots * LOT
            sell_u = min(u, (sell_sh * raw) / ap)
            notional = sell_u * ap

        eff_slip = v10.calc_adv_slippage(base_slip, notional, adv_j, adv_impact_k)
        gross = notional * (1.0 - eff_slip)
        slip_total += notional * eff_slip
        comm = max(MIN_COMM, gross * SELL_COMM) + gross * STAMP_TAX
        cash += max(0.0, gross - comm)
        day_traded += notional
        comm_total += comm
        if np.isfinite(adv_j) and adv_j > 0:
            part_rates.append(notional / adv_j)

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
            if clipped and sell_notional_limit is None:
                pending.add(j)
            return True

    def buy_stock(j: int, t: int, sig: int, budget: float) -> bool:
        nonlocal cash, day_traded, comm_total, slip_total
        raw = float(raw_open[t, j])
        ap = float(adj_open[t, j])
        adv_j = float(adv20_cny[sig, j]) if sig >= 0 else np.nan
        cap_pct = v10.resolve_adv_cap_pct(adv_cap_pct, adv_j)

        eff_budget = min(budget, cash)
        if cap_active:
            rem_cap = max(0.0, float(micro_cap) - stock_mv_open(t))
            eff_budget = min(eff_budget, rem_cap)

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

        eff_slip = v10.calc_adv_slippage(base_slip, eff_budget, adv_j, adv_impact_k)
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
        if gross + comm > cash + 1e-6:
            return
        cash -= gross + comm
        safe_shares += sh
        day_traded += notional
        comm_total += comm

    for t in range(start, T):
        sig = t - 1
        d_str = dates[t]
        day_traded = 0.0
        want_safe = v10.is_danger(dates[sig], windows)
        rebal = (t - start) % rebal_days == 0
        do_rebal = rebal or (mode == "SAFE" and not want_safe)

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
                eq_open = cash + stock_mv_open(t) + safe_mv_open(t) + overflow_mv_open(t)
                micro_budget = min(eq_open, float(micro_cap)) if cap_active else eq_open
                target_val = micro_budget / max(1, len(target)) if target else np.inf

                # Trim overweight holdings; if cap_active & total stock_mv > micro_cap, enforce strict cap trim
                trim_blocked = False
                for j in sorted(list(hold.keys()), key=lambda x: -hold[x] * (adj_open[t, x] if np.isfinite(adj_open[t, x]) else 0.0)):
                    if int(j) not in target:
                        continue
                    ap = float(adj_open[t, j])
                    if not (np.isfinite(ap) and ap > 0):
                        continue
                    cur_v = hold[j] * ap
                    over_cap_now = cap_active and (stock_mv_open(t) > float(micro_cap) + 1e-6)
                    if (not over_cap_now) and (cur_v <= target_val * 1.35):
                        continue
                    if cur_v <= target_val + 1e-6:
                        continue
                    rej = check_sell_gate(int(j), t)
                    if rej is not None:
                        reject_reasons[rej] += 1
                        trim_blocked = True
                        continue
                    sell_stock(int(j), t, sig, sell_notional_limit=cur_v - target_val, prev_halt_days=prev_streaks.get(j, 0))

                # Buy new target micro-cap stocks within micro_budget
                avail = max(0.0, micro_budget - stock_mv_open(t))
                to_buy = [int(j) for j in sorted(target) if j not in hold]
                if to_buy and avail > 500.0:
                    if cap_active and cash < avail and overflow_mv_open(t) > min_overflow_trade:
                        fund_from_overflow_etfs(avail - cash, t)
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

                # Enforce overflow ETF allocation when equity exceeds micro_cap
                if cap_active:
                    smv_after = stock_mv_open(t)
                    if (not trim_blocked) and (smv_after - float(micro_cap) > max_cap_excess_cny):
                        max_cap_excess_cny = smv_after - float(micro_cap)
                    eq_now = cash + smv_after + safe_mv_open(t) + overflow_mv_open(t)
                    overflow_target = max(0.0, eq_now - float(micro_cap))
                    if overflow_target > min_overflow_trade and cash > min_overflow_trade:
                        # Compute per-ETF deficit against overflow_target * weight
                        deficits = {}
                        for ek, w in norm_ov_weights.items():
                            ed = etf_pool[ek]
                            px = ed["open"][t]
                            if not (np.isfinite(px) and px > 0):
                                px = ed["last_close"][t] if np.isfinite(ed["last_close"][t]) else 0.0
                            cur_k = overflow_shares[ek] * px
                            def_k = max(0.0, overflow_target * w - cur_k)
                            if def_k > 0:
                                deficits[ek] = def_k
                        tot_def = sum(deficits.values())
                        if tot_def > min_overflow_trade:
                            spend_pool = min(cash, tot_def)
                            for ek in sorted(deficits.keys()):
                                alloc_k = spend_pool * (deficits[ek] / tot_def)
                                buy_overflow_etf(ek, alloc_k, t)

        if cash < min_cash_seen:
            min_cash_seen = cash

        # Track delisted / long-halt stuck holdings
        for j in hold.keys():
            if halt_streak.get(j, 0) >= delist_halt_threshold:
                sym = str(insts[j])
                delisted_stuck_stocks.add(sym)
                delisted_stuck_days += 1
                info = delisted_stuck_detail.setdefault(sym, {"first_stuck_date": str(d_str), "stuck_days": 0})
                info["stuck_days"] += 1
                info["last_stuck_date"] = str(d_str)

        smv_c = stock_mv_close(t)
        sfmv_c = safe_mv_close(t)
        ovmv_c = overflow_mv_close(t)
        eq = cash + smv_c + sfmv_c + ovmv_c
        nav_v.append(eq / capital)
        nav_d.append(d_str)
        turnover_v.append(day_traded / max(eq, 1.0))
        stock_exp_v.append(smv_c / max(eq, 1.0))
        safe_exp_v.append(sfmv_c / max(eq, 1.0))
        ov_exp_v.append(ovmv_c / max(eq, 1.0))
        cash_exp_v.append(cash / max(eq, 1.0))
        active_hold_cnt = sum(1 for j in hold.keys() if halt_streak.get(j, 0) < delist_halt_threshold)
        etf_cnt = (1 if safe_shares >= LOT else 0) + sum(1 for sh in overflow_shares.values() if sh >= LOT)
        hold_cnt_v.append(active_hold_cnt + etf_cnt)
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
    st["avg_overflow_etf_ratio"] = num(float(np.mean(ov_exp_v)), 4)
    st["final_overflow_etf_ratio"] = num(float(ov_exp_v[-1]) if ov_exp_v else 0.0, 4)
    st["avg_total_etf_ratio"] = num(float(np.mean(np.array(safe_exp_v) + np.array(ov_exp_v))), 4)
    st["avg_cash_ratio"] = num(float(np.mean(cash_exp_v)), 4)
    st["safe_mode_days"] = int(safe_days)
    st["overflow_cnt"] = int(overflow_cnt)
    st["overflow_buy_cny"] = round(float(overflow_buy_cny), 2)
    st["overflow_sell_cny"] = round(float(overflow_sell_cny), 2)
    st["skipped_overflow_etfs"] = skipped_ov_etfs
    st["min_cash_seen"] = round(float(min_cash_seen), 4)
    st["max_cap_excess_cny"] = round(float(max_cap_excess_cny), 2)
    st["max_conservation_err"] = float(max_conservation_err)
    st["abnormal_sell_cnt"] = int(len(abnormal_sells))
    st["abnormal_sell_samples"] = abnormal_sells[:10]
    st["delisted_stuck_stock_cnt"] = int(len(delisted_stuck_stocks))
    st["delisted_stuck_days"] = int(delisted_stuck_days)
    st["delisted_stuck_detail"] = delisted_stuck_detail
    st["reject_reasons"] = reject_reasons
    return nav, st


def evaluate_r3_screening(exp_map: dict, sleeve_key: str) -> dict:
    """R3 screening rule relative to CAP_NONE (R2 selected tier):
    - Rule A: MDD not worse by >1pp (mdd >= base_mdd - 0.01) AND (Sharpe > base_Sharpe OR Calmar > base_Calmar)
    - Rule B: MDD improved >=2pp (mdd >= base_mdd + 0.02) AND CAGR drop <=1pp (cagr >= base_cagr - 0.01)
    Select best composite (highest Calmar among passing tiers); else retain CAP_NONE.
    """
    base = exp_map["CAP_NONE"][sleeve_key]
    checks = {}
    winners = []
    for k, v in exp_map.items():
        if k == "CAP_NONE":
            continue
        c = v[sleeve_key]
        d_cagr = c["cagr"] - base["cagr"]
        d_mdd = c["mdd"] - base["mdd"]
        d_sh = c["sharpe"] - base["sharpe"]
        d_cal = c["calmar"] - base["calmar"]
        rule_a = bool((d_mdd >= -0.01 - 1e-9) and ((d_sh > 1e-6) or (d_cal > 1e-6)))
        rule_b = bool((d_mdd >= 0.02 - 1e-9) and (d_cagr >= -0.01 - 1e-9))
        passed = bool(rule_a or rule_b)
        checks[k] = {
            "rule_a_mdd_1pp_and_sh_or_cal_up": rule_a,
            "rule_b_mdd_2pp_improve_and_cagr_1pp": rule_b,
            "passed": passed,
            "d_cagr": num(d_cagr, 4),
            "d_mdd": num(d_mdd, 4),
            "d_sharpe": num(d_sh, 4),
            "d_calmar": num(d_cal, 4),
        }
        if passed:
            winners.append(k)
    selected = max(winners, key=lambda k: (exp_map[k][sleeve_key]["calmar"], exp_map[k][sleeve_key]["sharpe"])) if winners else "CAP_NONE"
    return {"baseline": "CAP_NONE", "selected": selected, "checks": checks}


def main():
    t0 = time.time()
    log("=== ALPHA TURBO V10-R3: 微盘容量硬上限 + 溢出 ETF (黄金/国债) 配置全样本实测 ===")

    # Load R2 baseline reference
    r2_ref = {}
    if os.path.exists(R2_JSON):
        r2_raw = json.load(open(R2_JSON, "r", encoding="utf-8"))
        r2_ref = {
            "S5_500W_SPOT_ADVCAP_5PCT": r2_raw["adv_cap_experiment"]["ADVCAP_5PCT"]["S5_500W_SPOT"],
            "S2_500W_MICRO_ADVCAP_10PCT": r2_raw["adv_cap_experiment"]["ADVCAP_10PCT"]["S2_500W_MICRO"],
        }

    D = tv6.load_rich_allmarket_panels()
    cl, amt = D["adj_close"], D["amount"]
    mcap, fcap, raw_cl = D["mcap"], D["fcap"], D["raw_close"]
    pb, roe, lev = D["pb"], D["roe"], D["lev"]

    amt20 = pd.DataFrame(amt).rolling(20, min_periods=10).mean().to_numpy(dtype=np.float32)
    adv20_cny = (amt20 * QLIB_AMT_TO_CNY).astype(np.float64)
    amt_floor_t = v10.causal_amt_floor_per_day(amt20, pct=15.0)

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
    mask_ex = qual_valid & (np.isnan(float_ratio) | (float_ratio >= 0.80)) & (np.isnan(r_bp) | (r_bp >= 0.20))

    gold_o, gold_c = v10.load_etf_px("518880", D["dates"])
    ov_etf_pool = {k: load_etf_ohlcv(code, D["dates"]) for k, code in OVERFLOW_ETF_WHITELIST.items()}
    idx = pd.to_datetime(D["dates"])

    s3 = pd.read_csv(os.path.join(ROOT, "factor_mining", "checkpoints", "s3_r1_navs.csv"), index_col=0, parse_dates=True)
    s3.index = pd.to_datetime([str(x)[:10] for x in s3.index])
    p0 = s3["PLEDGE_SUB10_LAG0"].astype(float).reindex(idx).ffill().fillna(1.0)

    u = v13_core.load_universe()
    etf_open, etf_close = tv8w2._load_etf_open_close(u)
    m1_marginable, _ = v10.filter_marginable_targets(
        ["SPX", "NDX", "GOLD", "METAL", "SOY", "B10Y", "B5Y", "DIV"], v10.MARGINABLE_ETF_WHITELIST
    )
    m1_nav, _ = tv8w2.sim_etf_momentum(
        etf_open, etf_close, m1_marginable,
        lookback=20, topk=2, rebal_days=20, cost_one_side=0.0010, exec_delay=1,
    )
    m1_nav = m1_nav.reindex(idx).ffill().fillna(1.0)
    trig_c = tv5.build_bull_triggers(D["dates"])["TRIG_C_300_OR_500"].reindex(idx).ffill().fillna(False)
    win_full = [v10.WINDOWS["E1_JAN15_FEB05"], v10.WINDOWS["E1_APR01_APR30"]]

    matrix = [
        ("CAP_NONE", None, None),
        ("CAP_500W_GOLD", 5_000_000.0, {"GOLD": 1.0}),
        ("CAP_500W_TBOND", 5_000_000.0, {"B10Y": 1.0}),
        ("CAP_500W_GOLD_TBOND_6040", 5_000_000.0, {"GOLD": 0.60, "B10Y": 0.40}),
        ("CAP_1500W_GOLD", 15_000_000.0, {"GOLD": 1.0}),
        ("CAP_1500W_GOLD_TBOND_6040", 15_000_000.0, {"GOLD": 0.60, "B10Y": 0.40}),
    ]

    results = {}
    for tag, mcap_lim, ov_w in matrix:
        t_cfg = time.time()
        # S2_500W_MICRO fixed at ADVCAP_10PCT
        s2_nav, s2_st = sim_v10_r3_capacity_overflow(
            D, r_neg_mcap, mask_ex, adv20_cny, gold_o, gold_c, win_full,
            overflow_etf_pool=ov_etf_pool, overflow_weights=ov_w, micro_cap=mcap_lim,
            capital=CAPITAL, topk=8, rebal_days=10, n_drop=3,
            base_slip=0.002, adv_impact_k=0.01, adv_cap_pct=0.10,
        )
        # S5_500W_SPOT micro leg (35% of 500万 = 175万) fixed at ADVCAP_5PCT
        m_nav, m_st = sim_v10_r3_capacity_overflow(
            D, r_neg_mcap, mask_ex, adv20_cny, gold_o, gold_c, win_full,
            overflow_etf_pool=ov_etf_pool, overflow_weights=ov_w, micro_cap=mcap_lim,
            capital=0.35 * CAPITAL, topk=8, rebal_days=10, n_drop=3,
            base_slip=0.002, adv_impact_k=0.01, adv_cap_pct=0.05,
        )
        s5_nav = v10.combine_navs({"P0": p0, "MICRO": m_nav, "M1": m1_nav}, {"P0": 0.40, "MICRO": 0.35, "M1": 0.25}, rebal_freq=20)
        s5_fs = v10.full_stats(s5_nav)
        for dk in (
            "fill_rate", "ann_turn", "slippage_cost_pct_init", "comm_pct_init",
            "avg_participation_rate", "max_participation_rate", "avg_holdings", "avg_cash_ratio",
            "avg_overflow_etf_ratio", "final_overflow_etf_ratio", "avg_total_etf_ratio",
            "overflow_cnt", "overflow_buy_cny", "overflow_sell_cny",
            "abnormal_sell_cnt", "delisted_stuck_stock_cnt", "delisted_stuck_days",
            "min_cash_seen", "max_cap_excess_cny", "max_conservation_err", "reject_reasons",
        ):
            s5_fs[f"micro_{dk}"] = m_st[dk]

        s5_bull_nav, s5_bull_st = tv5.sim_regime_margin_account(s5_nav, m1_nav, trig_c, bull_lev=1.5, borrow_rate=0.05)
        s5_bull_fs = v10.full_stats(s5_bull_nav)
        s5_bull_fs["min_mr"] = s5_bull_st["min_mr"]
        s5_bull_fs["liq_cnt"] = s5_bull_st["liq_cnt"]
        s5_fs["bull15x_mult_10y"] = s5_bull_fs["mult_10y"]
        s5_fs["bull15x_cagr"] = s5_bull_fs["cagr"]
        s5_fs["bull15x_mdd"] = s5_bull_fs["mdd"]
        s5_fs["bull15x_min_mr"] = s5_bull_st["min_mr"]
        s5_fs["bull15x_liq_cnt"] = s5_bull_st["liq_cnt"]

        rt_sec = round(time.time() - t_cfg, 2)
        s2_fs = v10.full_stats(s2_nav, s2_st)
        results[tag] = {
            "micro_cap": mcap_lim,
            "overflow_weights": ov_w,
            "runtime_seconds": rt_sec,
            "S2_500W_MICRO": s2_fs,
            "S5_500W_SPOT": s5_fs,
            "S5_500W_BULL15X": s5_bull_fs,
        }
        log(
            f"  [{tag:25s}] ({rt_sec:4.1f}s) S2(10%): {s2_fs['mult_10y']:5.2f}x CAGR={100*s2_fs['cagr']:5.2f}% "
            f"MDD={100*s2_fs['mdd']:6.2f}% Sh={s2_fs['sharpe']:.3f} Cal={s2_fs['calmar']:.3f} | "
            f"Ov={s2_fs['overflow_cnt']}/{s2_fs['overflow_buy_cny']/1e4:.0f}w ETF={100*s2_fs['avg_overflow_etf_ratio']:4.1f}% "
            f"Clip={s2_fs['reject_reasons']['buy_adv_cap_clipped']}/{s2_fs['reject_reasons']['sell_adv_cap_clipped']}"
        )
        log(
            f"  [{tag:25s}]          S5( 5%): {s5_fs['mult_10y']:5.2f}x CAGR={100*s5_fs['cagr']:5.2f}% "
            f"MDD={100*s5_fs['mdd']:6.2f}% Sh={s5_fs['sharpe']:.3f} Cal={s5_fs['calmar']:.3f} | "
            f"ex24={s5_fs['mult_9y_ex2024']:5.2f}x Ov={s5_fs['micro_overflow_cnt']}/{s5_fs['micro_overflow_buy_cny']/1e4:.0f}w "
            f"ETF={100*s5_fs['micro_avg_overflow_etf_ratio']:4.1f}% Bull={s5_bull_fs['mult_10y']:5.2f}x(liq={s5_bull_st['liq_cnt']})"
        )

    dec_s5 = evaluate_r3_screening(results, "S5_500W_SPOT")
    dec_s2 = evaluate_r3_screening(results, "S2_500W_MICRO")
    log(f"[R3 VERDICT S5_500W_SPOT]  selected={dec_s5['selected']}")
    log(f"[R3 VERDICT S2_500W_MICRO] selected={dec_s2['selected']}")

    payload = {
        "meta": {
            "script": "alpha_turbo/run_turbo_v10_r3_capacity_overflow.py",
            "version": "V10-R3",
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "runtime_seconds": round(time.time() - t0, 2),
            "capital": CAPITAL,
            "s2_adv_cap": 0.10,
            "s5_adv_cap": 0.05,
            "overflow_etf_whitelist": OVERFLOW_ETF_WHITELIST,
            "etf_files_loaded": {k: (v["path"] if v else None) for k, v in ov_etf_pool.items()},
        },
        "r2_baseline_ref": {
            "S5_500W_SPOT_ADVCAP_5PCT": {
                k: r2_ref["S5_500W_SPOT_ADVCAP_5PCT"].get(k)
                for k in ("mult_10y", "cagr", "mdd", "sharpe", "calmar", "mult_9y_ex2024", "cagr_ex2024")
            } if "S5_500W_SPOT_ADVCAP_5PCT" in r2_ref else {},
            "S2_500W_MICRO_ADVCAP_10PCT": {
                k: r2_ref["S2_500W_MICRO_ADVCAP_10PCT"].get(k)
                for k in ("mult_10y", "cagr", "mdd", "sharpe", "calmar", "mult_9y_ex2024", "cagr_ex2024")
            } if "S2_500W_MICRO_ADVCAP_10PCT" in r2_ref else {},
        },
        "capacity_overflow_experiment": results,
        "r3_decision_s5_spot": dec_s5,
        "r3_decision_s2_micro": dec_s2,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2, default=float)
    log(f"=== V10-R3 DONE in {time.time()-t0:.1f}s -> {OUT_JSON} ===")


if __name__ == "__main__":
    main()

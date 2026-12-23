"""ALPHA TURBO V10-R5 — DYN_DD_GATE 参数稳健性网格 (33 组合) + 事后 V 型反转压力评估.

承接 V10-R4 (DYN_DD_GATE: off=-8%, on=-5%, delay=0):
- 参数网格:
  - dd_off_thresh in {-0.06, -0.08, -0.10, -0.12}
  - dd_on_thresh  in {-0.03, -0.05, -0.07} (严格要求 dd_on_thresh > dd_off_thresh)
  - switch_delay  in {0, 1, 2} 交易日 (连续满足 switch_delay+1 日触发切换, 严格因果 <= t-1)
  - 共 11 * 3 = 33 个有效组合, 在 S5_500W_SPOT (ADVCAP 5%) 与 S2_500W_MICRO (ADVCAP 10%) 全样本 2017-01-03~2026-11-26 实跑.
- 事后压力评估 (严禁用于构造信号):
  - 触发次数、平均/最大闸门持续天数、触发后 5/10/20 日 60/40 基准反弹与现金拖累、2026 踏空成本.
- 验收:
  - 仅当新组合双腿同时不劣于 R4 (CAGR/Sharpe/Calmar/剔2024 CAGR 不低于 R4, MDD 不恶化, S5 溢出 ETF 均/期末降幅仍 >=5pp/10pp)
    且至少一项风险调整指标严格提升, 并通过全部硬不变量时才替换; 否则保留 R4 DYN_DD_GATE.
"""
from __future__ import annotations

import argparse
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
R4_JSON = os.path.join(HERE, "turbo_v10_r4_dynamic_overflow.json")
OUT_JSON = os.path.join(HERE, "turbo_v10_r5_gate_robustness.json")

sys.path.insert(0, FM_SCRIPTS)
sys.path.insert(0, V13_SCRIPTS)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

import run_s1_r1_discovery as r1
import run_turbo_v5_50w_spot_bullmargin as tv5
import run_turbo_v6_bruteforce_alpha as tv6
import run_turbo_v8_w2_sector_rotation_alpha as tv8w2
import run_turbo_v10_500w_final_audit as v10
import run_turbo_v10_r3_capacity_overflow as r3
import run_turbo_v10_r4_dynamic_overflow as r4
import v13_core

log, num = r1.log, r1.num
START_DATE = v10.START_DATE
END_DATE = v10.END_DATE
CAPITAL = v10.CAPITAL
MICRO_CAP_1500W = r4.MICRO_CAP_1500W
BUY_RATE = v10.BUY_RATE
SELL_COMM = v10.SELL_COMM
STAMP_TAX = v10.STAMP_TAX
MIN_COMM = v10.MIN_COMM
LOT = v10.LOT
QLIB_AMT_TO_CNY = v10.QLIB_AMT_TO_CNY
DELIST_HALT_THRESHOLD = v10.DELIST_HALT_THRESHOLD
ETF_LIM = r3.ETF_LIM
B10Y_LISTING_DATE = r4.B10Y_LISTING_DATE

DD_OFF_GRID = (-0.06, -0.08, -0.10, -0.12)
DD_ON_GRID = (-0.03, -0.05, -0.07)
DELAY_GRID = (0, 1, 2)


def build_param_grid() -> list[dict]:
    """Build valid (dd_off, dd_on, switch_delay) grid with dd_on > dd_off (33 combos)."""
    grid = []
    for off in DD_OFF_GRID:
        for on in DD_ON_GRID:
            if on <= off + 1e-9:
                continue
            for delay in DELAY_GRID:
                tag = f"DD_OFF{int(round(-off*100)):02d}_ON{int(round(-on*100)):02d}_D{delay}"
                grid.append({
                    "tag": tag,
                    "dd_off_thresh": float(off),
                    "dd_on_thresh": float(on),
                    "switch_delay": int(delay),
                })
    return grid


def precompute_panel_cache(D: dict, overflow_etf_pool: dict[str, dict | None]) -> dict:
    """Precompute static causal arrays once across the 33-combo grid (zero lookahead)."""
    dates = np.array(D["dates"])
    adj_open = D["adj_open"].astype(np.float64)
    adj_close = D["adj_close"].astype(np.float64)
    raw_close = D["raw_close"].astype(np.float64)
    amount = D["amount"].astype(np.float64)
    insts = D["insts"]
    raw_open = v10.reconstruct_raw_open_causal(adj_open, adj_close, raw_close)
    last_valid_cl = v10.build_last_valid_close_causal(adj_close)
    is_cyb = np.array([str(s).startswith("sz30") for s in insts], dtype=bool)
    with np.errstate(divide="ignore", invalid="ignore"):
        open_chg = adj_open / np.where(last_valid_cl > 1e-6, last_valid_cl, np.nan) - 1.0
    lim_t = np.where(is_cyb[None, :] & (dates[:, None] >= "2020-08-24"), 0.195, 0.095)
    etf_signals = r4.precompute_etf_causal_signals(overflow_etf_pool)
    return {
        "dates": dates,
        "T": D["T"],
        "N": D["N"],
        "insts": insts,
        "adj_open": adj_open,
        "adj_close": adj_close,
        "raw_close": raw_close,
        "amount": amount,
        "raw_open": raw_open,
        "last_valid_cl": last_valid_cl,
        "open_chg": open_chg,
        "lim_t": lim_t,
        "etf_signals": etf_signals,
    }


def build_static_6040_benchmark_nav(dates: np.ndarray, overflow_etf_pool: dict[str, dict | None]) -> np.ndarray:
    """Post-hoc benchmark NAV (60% GOLD + 40% B10Y after 2017-08-24, 100% GOLD prior) for stress analysis ONLY."""
    T = len(dates)
    g_cl = pd.Series(overflow_etf_pool["GOLD"]["close"], dtype=np.float64)
    g_ret = g_cl.pct_change(fill_method=None).fillna(0.0).to_numpy(dtype=np.float64)
    b_ed = overflow_etf_pool.get("B10Y")
    if b_ed is not None:
        b_cl = pd.Series(b_ed["close"], dtype=np.float64)
        b_ret = b_cl.pct_change(fill_method=None).fillna(0.0).to_numpy(dtype=np.float64)
        b_ok = (dates >= B10Y_LISTING_DATE) & np.isfinite(b_ed["close"]) & (b_ed["close"] > 0)
    else:
        b_ret = np.zeros(T, dtype=np.float64)
        b_ok = np.zeros(T, dtype=bool)
    bench_ret = np.where(b_ok, 0.60 * g_ret + 0.40 * b_ret, g_ret)
    return np.cumprod(1.0 + bench_ret)


def compute_posthoc_stress(
    trigger_indices: list[int],
    gate_spells: list[int],
    bench_nav: np.ndarray,
    ret_2026_combo: float,
    ret_2026_r3_6040: float,
) -> dict:
    """Strictly post-hoc stress metrics (NEVER used as signals)."""
    T = len(bench_nav)
    rebounds = {5: [], 10: [], 20: []}
    for idx_t in trigger_indices:
        b0 = bench_nav[idx_t]
        if not (np.isfinite(b0) and b0 > 0):
            continue
        for h in (5, 10, 20):
            if idx_t + h < T and np.isfinite(bench_nav[idx_t + h]):
                rebounds[h].append(float(bench_nav[idx_t + h] / b0 - 1.0))

    out = {
        "trigger_cnt": int(len(trigger_indices)),
        "avg_gate_duration_days": num(float(np.mean(gate_spells)) if gate_spells else 0.0, 2),
        "max_gate_duration_days": int(max(gate_spells)) if gate_spells else 0,
        "whipsaw_cost_2026": num(float(ret_2026_r3_6040 - ret_2026_combo), 4),
    }
    for h in (5, 10, 20):
        arr = rebounds[h]
        # Cash returns 0% during gate-off -> cash_drag = bench_rebound (>0 means missed rebound; <0 means avoided drop)
        out[f"post_{h}d_bench_rebound"] = num(float(np.mean(arr)) if arr else 0.0, 4)
        out[f"post_{h}d_cash_drag"] = num(float(np.mean(arr)) if arr else 0.0, 4)
        pos = [x for x in arr if x > 0]
        out[f"post_{h}d_v_rebound_rate"] = num(float(len(pos) / len(arr)) if arr else 0.0, 4)
    return out


def sim_v10_r5_dd_gate(
    cache: dict,
    score: np.ndarray,
    mask: np.ndarray,
    adv20_cny: np.ndarray,
    safe_open: np.ndarray,
    safe_close: np.ndarray,
    windows,
    overflow_etf_pool: dict[str, dict | None],
    dd_off_thresh: float = -0.08,
    dd_on_thresh: float = -0.05,
    switch_delay: int = 0,
    micro_cap: float = MICRO_CAP_1500W,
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
    """Strictly causal V10-R5 DYN_DD_GATE simulator supporting switch_delay in {0, 1, 2}."""
    dates = cache["dates"]
    T, N = cache["T"], cache["N"]
    insts = cache["insts"]
    adj_open = cache["adj_open"]
    adj_close = cache["adj_close"]
    amount = cache["amount"]
    raw_open = cache["raw_open"]
    last_valid_cl = cache["last_valid_cl"]
    open_chg = cache["open_chg"]
    lim_t = cache["lim_t"]
    etf_signals = cache["etf_signals"]

    start = int(np.searchsorted(dates, start_date))
    so = safe_open[start:T]
    sc = safe_close[start:T]

    valid_etfs = [k for k in ("GOLD", "B10Y") if k in overflow_etf_pool and overflow_etf_pool[k] is not None]
    cap_active = (micro_cap is not None) and (micro_cap > 0) and (len(valid_etfs) > 0)

    cash = float(capital)
    hold: dict[int, float] = {}
    entry_ap: dict[int, float] = {}
    halt_streak: dict[int, int] = {}
    pending: set[int] = set()
    safe_shares = 0.0
    overflow_shares: dict[str, float] = {k: 0.0 for k in valid_etfs}
    mode = "MICRO"

    # Strictly causal DD hysteresis state with confirmation delay (<= t-1 only)
    peak_nav_prev = 1.0
    last_nav_close = 1.0
    dd_gate_off = False
    off_streak = 0
    on_streak = 0
    cur_spell_days = 0
    gate_spells: list[int] = []
    trigger_indices: list[int] = []
    dd_gate_off_days = 0

    nav_v, nav_d = [], []
    turnover_v, ov_exp_v, cash_exp_v = [], [], []
    part_rates: list[float] = []
    abnormal_sells_cnt = 0
    delisted_stuck_stocks: set[str] = set()
    delisted_stuck_days = 0

    buy_attempts = 0
    filled_buys = 0
    day_traded = 0.0
    comm_total = 0.0
    slip_total = 0.0
    overflow_buy_cnt = 0
    overflow_sell_cnt = 0
    gate_cash_switches = 0
    b10y_pre_listing_max_shares = 0.0
    min_cash_seen = float(capital)
    max_cap_excess_cny = 0.0
    max_conservation_err = 0.0

    reject_reasons = {
        "buy_halted": 0, "buy_limit_up": 0, "buy_bad_price": 0,
        "buy_insufficient_cash_or_lot": 0, "buy_adv_cap_clipped": 0, "buy_adv_cap_below_1lot": 0,
        "sell_halted": 0, "sell_limit_down": 0, "sell_bad_price": 0, "sell_adv_cap_clipped": 0,
        "etf_buy_halted": 0, "etf_buy_limit_up": 0, "etf_sell_halted": 0, "etf_sell_limit_down": 0,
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
            ed = overflow_etf_pool[ek]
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
            ed = overflow_etf_pool[ek]
            p = ed["close"][t]
            if not (np.isfinite(p) and p > 0):
                p = ed["last_close"][t] if np.isfinite(ed["last_close"][t]) else 0.0
            v += sh * p
        return v

    def check_etf_buy_gate(ek: str, t: int) -> str | None:
        if ek == "B10Y" and str(dates[t]) < B10Y_LISTING_DATE:
            return "etf_buy_halted"
        ed = overflow_etf_pool[ek]
        op, vol, lcl = ed["open"][t], ed["volume"][t], ed["last_close"][t]
        if not (np.isfinite(op) and op > 0 and np.isfinite(vol) and vol > 0):
            return "etf_buy_halted"
        if np.isfinite(lcl) and lcl > 1e-6 and (op / lcl - 1.0) >= ETF_LIM:
            return "etf_buy_limit_up"
        return None

    def check_etf_sell_gate(ek: str, t: int) -> str | None:
        ed = overflow_etf_pool[ek]
        op, vol, lcl = ed["open"][t], ed["volume"][t], ed["last_close"][t]
        if not (np.isfinite(op) and op > 0 and np.isfinite(vol) and vol > 0):
            return "etf_sell_halted"
        if np.isfinite(lcl) and lcl > 1e-6 and (op / lcl - 1.0) <= -ETF_LIM:
            return "etf_sell_limit_down"
        return None

    def buy_overflow_etf(ek: str, budget: float, t: int) -> float:
        nonlocal cash, day_traded, comm_total, slip_total, overflow_buy_cnt, max_conservation_err
        affordable = min(budget, cash)
        if affordable < min_overflow_trade:
            return 0.0
        rej = check_etf_buy_gate(ek, t)
        if rej is not None:
            reject_reasons[rej] += 1
            return 0.0
        px = float(overflow_etf_pool[ek]["open"][t])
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
        err = abs((eq_before - eq_after) - (slip_cny + comm))
        if err > max_conservation_err:
            max_conservation_err = err
        day_traded += notional
        slip_total += slip_cny
        comm_total += comm
        overflow_buy_cnt += 1
        return notional

    def sell_overflow_etf(ek: str, sell_cny_limit: float | None, t: int) -> float:
        nonlocal cash, day_traded, comm_total, slip_total, overflow_sell_cnt, max_conservation_err
        sh_held = overflow_shares[ek]
        if sh_held < LOT:
            return 0.0
        rej = check_etf_sell_gate(ek, t)
        if rej is not None:
            reject_reasons[rej] += 1
            return 0.0
        px = float(overflow_etf_pool[ek]["open"][t])
        etf_slip = min(base_slip, 0.0010)
        eff = px * (1.0 - etf_slip)
        sh = int(sh_held // LOT) * LOT if sell_cny_limit is None else int(np.floor(min(sell_cny_limit / max(px, 1e-9), sh_held) / LOT)) * LOT
        if sh < LOT:
            return 0.0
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
        overflow_sell_cnt += 1
        return proceeds

    def fund_from_overflow_etfs(need: float, t: int) -> float:
        if need < min_overflow_trade:
            return 0.0
        ov_mv = overflow_mv_open(t)
        if ov_mv <= 0:
            return 0.0
        raised = 0.0
        for ek in sorted(overflow_shares.keys()):
            if overflow_shares[ek] < LOT:
                continue
            px = float(overflow_etf_pool[ek]["open"][t])
            if not (np.isfinite(px) and px > 0):
                continue
            raised += sell_overflow_etf(ek, need * ((overflow_shares[ek] * px) / ov_mv), t)
        return raised

    def check_buy_gate(j: int, t: int) -> str | None:
        op, am, r = adj_open[t, j], amount[t, j], open_chg[t, j]
        if not (np.isfinite(am) and am > 0):
            return "buy_halted"
        if not (np.isfinite(op) and op > 0 and np.isfinite(raw_open[t, j]) and raw_open[t, j] > 0):
            return "buy_bad_price"
        if np.isfinite(r) and r >= lim_t[t, j]:
            return "buy_limit_up"
        return None

    def check_sell_gate(j: int, t: int) -> str | None:
        op, am, r = adj_open[t, j], amount[t, j], open_chg[t, j]
        if not (np.isfinite(am) and am > 0):
            return "sell_halted"
        if not (np.isfinite(op) and op > 0 and np.isfinite(raw_open[t, j]) and raw_open[t, j] > 0):
            return "sell_bad_price"
        if np.isfinite(r) and r <= -lim_t[t, j]:
            return "sell_limit_down"
        return None

    def sell_stock(j: int, t: int, sig: int, sell_notional_limit: float | None = None) -> bool:
        nonlocal cash, day_traded, comm_total, slip_total, abnormal_sells_cnt
        ap, raw = float(adj_open[t, j]), float(raw_open[t, j])
        u = hold[j]
        pos_cny = u * ap
        adv_j = float(adv20_cny[sig, j]) if sig >= 0 else np.nan
        cap_pct = v10.resolve_adv_cap_pct(adv_cap_pct, adv_j)

        target_cny = pos_cny if sell_notional_limit is None else min(pos_cny, sell_notional_limit)
        clipped = False
        if cap_pct is not None and np.isfinite(adv_j) and adv_j > 0:
            cap_cny = cap_pct * adv_j
            if target_cny > cap_cny:
                target_cny = cap_cny
                clipped = True
                reject_reasons["sell_adv_cap_clipped"] += 1

        if target_cny >= pos_cny - 1e-6 and not clipped:
            sell_u, notional = u, pos_cny
        else:
            sell_lots = int(np.floor(target_cny / (raw * LOT)))
            if sell_lots <= 0:
                if sell_notional_limit is None:
                    pending.add(j)
                return False
            sell_u = min(u, (sell_lots * LOT * raw) / ap)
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
            abnormal_sells_cnt += 1

        hold[j] -= sell_u
        if hold[j] <= 1e-9:
            del hold[j]
            entry_ap.pop(j, None)
            halt_streak.pop(j, None)
            pending.discard(j)
            return True
        if clipped and sell_notional_limit is None:
            pending.add(j)
        return True

    def buy_stock(j: int, t: int, sig: int, budget: float) -> bool:
        nonlocal cash, day_traded, comm_total, slip_total
        raw, ap = float(raw_open[t, j]), float(adj_open[t, j])
        adv_j = float(adv20_cny[sig, j]) if sig >= 0 else np.nan
        cap_pct = v10.resolve_adv_cap_pct(adv_cap_pct, adv_j)

        eff_budget = min(budget, cash)
        if cap_active:
            eff_budget = min(eff_budget, max(0.0, float(micro_cap) - stock_mv_open(t)))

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
        entry_ap[j] = ((old_u * entry_ap[j] + new_u * ap) / (old_u + new_u)) if (old_u > 0 and j in entry_ap) else ap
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

    req_days = int(switch_delay) + 1

    for t in range(start, T):
        sig = t - 1
        d_str = dates[t]
        day_traded = 0.0
        want_safe = v10.is_danger(dates[sig], windows)
        rebal = (t - start) % rebal_days == 0
        do_rebal = rebal or (mode == "SAFE" and not want_safe)

        # Strictly causal DD hysteresis with switch_delay confirmation
        cur_dd_prev = last_nav_close / max(peak_nav_prev, 1e-12) - 1.0
        if not dd_gate_off:
            if cur_dd_prev <= dd_off_thresh:
                off_streak += 1
            else:
                off_streak = 0
            if off_streak >= req_days:
                dd_gate_off = True
                off_streak = 0
                on_streak = 0
                cur_spell_days = 0
                trigger_indices.append(t)
        else:
            if cur_dd_prev >= dd_on_thresh:
                on_streak += 1
            else:
                on_streak = 0
            if on_streak >= req_days:
                dd_gate_off = False
                on_streak = 0
                off_streak = 0
                if cur_spell_days > 0:
                    gate_spells.append(cur_spell_days)
                cur_spell_days = 0

        if dd_gate_off:
            dd_gate_off_days += 1
            cur_spell_days += 1

        for j in list(hold.keys()):
            if is_halted_cell(t, j):
                halt_streak[j] = halt_streak.get(j, 0) + 1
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

        for j in list(hold.keys()):
            if not ((j in pending) or (want_safe and j not in target) or (do_rebal and j not in target)):
                continue
            rej = check_sell_gate(int(j), t)
            if rej is None:
                sell_stock(int(j), t, sig)
            else:
                pending.add(int(j))
                reject_reasons[rej] += 1

        if want_safe:
            if mode != "SAFE":
                mode = "SAFE"
            buy_safe_with_cash(cash, t)
        else:
            if mode != "MICRO":
                mode = "MICRO"
                liquidate_safe(t)
            if do_rebal and sig >= 0:
                eq_open = cash + stock_mv_open(t) + safe_mv_open(t) + overflow_mv_open(t)
                micro_budget = min(eq_open, float(micro_cap)) if cap_active else eq_open
                target_val = micro_budget / max(1, len(target)) if target else np.inf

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
                    sell_stock(int(j), t, sig, sell_notional_limit=cur_v - target_val)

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

                if cap_active:
                    smv_after = stock_mv_open(t)
                    if (not trim_blocked) and (smv_after - float(micro_cap) > max_cap_excess_cny):
                        max_cap_excess_cny = smv_after - float(micro_cap)
                    eq_now = cash + smv_after + safe_mv_open(t) + overflow_mv_open(t)
                    overflow_target = max(0.0, eq_now - float(micro_cap))

                    if overflow_target > min_overflow_trade or overflow_mv_open(t) > min_overflow_trade:
                        dyn_w = r4.compute_dynamic_overflow_weights(
                            "DYN_DD_GATE", sig, str(dates[sig]), etf_signals, dd_gate_off
                        )
                        if len(dyn_w) == 0 and overflow_mv_open(t) > min_overflow_trade:
                            gate_cash_switches += 1

                        for ek in sorted(overflow_shares.keys()):
                            sh_held = overflow_shares[ek]
                            if sh_held < LOT:
                                continue
                            ed = overflow_etf_pool[ek]
                            px = ed["open"][t]
                            if not (np.isfinite(px) and px > 0):
                                px = ed["last_close"][t] if np.isfinite(ed["last_close"][t]) else 0.0
                            cur_k = sh_held * px
                            tgt_k = overflow_target * dyn_w.get(ek, 0.0)
                            if tgt_k <= 1e-6:
                                sell_overflow_etf(ek, None, t)
                            elif cur_k - tgt_k > min_overflow_trade:
                                sell_overflow_etf(ek, cur_k - tgt_k, t)

                        if overflow_target > min_overflow_trade and cash > min_overflow_trade and len(dyn_w) > 0:
                            deficits = {}
                            for ek, w in dyn_w.items():
                                if ek not in overflow_shares:
                                    continue
                                ed = overflow_etf_pool[ek]
                                px = ed["open"][t]
                                if not (np.isfinite(px) and px > 0):
                                    px = ed["last_close"][t] if np.isfinite(ed["last_close"][t]) else 0.0
                                def_k = max(0.0, overflow_target * w - overflow_shares[ek] * px)
                                if def_k > min_overflow_trade:
                                    deficits[ek] = def_k
                            tot_def = sum(deficits.values())
                            if tot_def > min_overflow_trade:
                                spend_pool = min(cash, tot_def)
                                for ek in sorted(deficits.keys()):
                                    buy_overflow_etf(ek, spend_pool * (deficits[ek] / tot_def), t)

        if "B10Y" in overflow_shares and str(d_str) < B10Y_LISTING_DATE:
            if overflow_shares["B10Y"] > b10y_pre_listing_max_shares:
                b10y_pre_listing_max_shares = float(overflow_shares["B10Y"])
        if cash < min_cash_seen:
            min_cash_seen = cash

        for j in hold.keys():
            if halt_streak.get(j, 0) >= delist_halt_threshold:
                delisted_stuck_stocks.add(str(insts[j]))
                delisted_stuck_days += 1

        smv_c = stock_mv_close(t)
        sfmv_c = safe_mv_close(t)
        ovmv_c = overflow_mv_close(t)
        eq = cash + smv_c + sfmv_c + ovmv_c
        nav_cur = eq / capital
        last_nav_close = nav_cur
        if nav_cur > peak_nav_prev:
            peak_nav_prev = nav_cur

        nav_v.append(nav_cur)
        nav_d.append(d_str)
        turnover_v.append(day_traded / max(eq, 1.0))
        ov_exp_v.append(ovmv_c / max(eq, 1.0))
        cash_exp_v.append(cash / max(eq, 1.0))

    if cur_spell_days > 0:
        gate_spells.append(cur_spell_days)

    nav = pd.Series(nav_v, index=pd.to_datetime(nav_d))
    turn = pd.Series(turnover_v, index=pd.to_datetime(nav_d))
    st = tv5.summarize_nav(nav) if len(nav) >= 60 else {"mult_10y": num(float(nav.iloc[-1] / nav.iloc[0]), 4)}
    st["cum_ret"] = num(float(nav.iloc[-1] / nav.iloc[0] - 1.0), 4)
    st["ann_turn"] = num(float(turn.mean() * 252.0), 2)
    st["comm_pct_init"] = num(comm_total / capital, 6)
    st["slippage_cost_pct_init"] = num(slip_total / capital, 6)
    st["avg_participation_rate"] = num(float(np.mean(part_rates)) if part_rates else 0.0, 6)
    st["avg_overflow_etf_ratio"] = num(float(np.mean(ov_exp_v)), 4)
    st["final_overflow_etf_ratio"] = num(float(ov_exp_v[-1]) if ov_exp_v else 0.0, 4)
    st["avg_cash_ratio"] = num(float(np.mean(cash_exp_v)), 4)
    st["final_cash_ratio"] = num(float(cash_exp_v[-1]) if cash_exp_v else 0.0, 4)
    st["gate_cash_switches"] = int(gate_cash_switches)
    st["dd_gate_off_days"] = int(dd_gate_off_days)
    st["trigger_indices"] = trigger_indices
    st["gate_spells"] = gate_spells
    st["b10y_pre_listing_max_shares"] = float(b10y_pre_listing_max_shares)
    st["min_cash_seen"] = round(float(min_cash_seen), 4)
    st["max_cap_excess_cny"] = round(float(max_cap_excess_cny), 2)
    st["max_conservation_err"] = float(max_conservation_err)
    st["abnormal_sell_cnt"] = int(abnormal_sells_cnt)
    st["delisted_stuck_stock_cnt"] = int(len(delisted_stuck_stocks))
    st["delisted_stuck_days"] = int(delisted_stuck_days)
    st["reject_reasons"] = reject_reasons
    return nav, st


def check_hard_invariants(st: dict) -> bool:
    return bool(
        st["reject_reasons"]["sell_bad_price"] == 0
        and st["min_cash_seen"] >= 6.91 - 1e-9
        and st["max_cap_excess_cny"] == 0.0
        and st["b10y_pre_listing_max_shares"] == 0.0
        and st["max_conservation_err"] <= 1e-8
    )


def evaluate_r5_acceptance(
    grid_results: dict,
    r4_ref_tag: str,
    r3_gold_s5_avg_etf: float,
    r3_gold_s5_fin_etf: float,
) -> dict:
    """Strict R5 replacement rule relative to R4 DYN_DD_GATE (DD_OFF08_ON05_D0)."""
    base5 = grid_results[r4_ref_tag]["S5_500W_SPOT"]
    base2 = grid_results[r4_ref_tag]["S2_500W_MICRO"]

    winners = []
    checks = {}
    for tag, res in grid_results.items():
        if tag == r4_ref_tag:
            continue
        c5 = res["S5_500W_SPOT"]
        c2 = res["S2_500W_MICRO"]
        inv_ok = bool(res["invariants_ok"])

        s5_non_inferior = bool(
            c5["cagr"] >= base5["cagr"] - 1e-6
            and c5["sharpe"] >= base5["sharpe"] - 1e-6
            and c5["calmar"] >= base5["calmar"] - 1e-6
            and c5["cagr_ex2024"] >= base5["cagr_ex2024"] - 1e-6
            and c5["mdd"] >= base5["mdd"] - 1e-6
            and (r3_gold_s5_avg_etf - c5["micro_avg_overflow_etf_ratio"]) >= 0.05 - 1e-9
            and (r3_gold_s5_fin_etf - c5["micro_final_overflow_etf_ratio"]) >= 0.10 - 1e-9
        )
        s2_non_inferior = bool(
            c2["cagr"] >= base2["cagr"] - 1e-6
            and c2["sharpe"] >= base2["sharpe"] - 1e-6
            and c2["calmar"] >= base2["calmar"] - 1e-6
            and c2["cagr_ex2024"] >= base2["cagr_ex2024"] - 1e-6
            and c2["mdd"] >= base2["mdd"] - 1e-6
        )
        any_risk_adj_up = bool(
            c5["sharpe"] > base5["sharpe"] + 1e-6
            or c5["calmar"] > base5["calmar"] + 1e-6
            or c2["sharpe"] > base2["sharpe"] + 1e-6
            or c2["calmar"] > base2["calmar"] + 1e-6
        )
        passed = bool(inv_ok and s5_non_inferior and s2_non_inferior and any_risk_adj_up)
        checks[tag] = {
            "passed": passed,
            "inv_ok": inv_ok,
            "s5_non_inferior": s5_non_inferior,
            "s2_non_inferior": s2_non_inferior,
            "any_risk_adj_up": any_risk_adj_up,
            "d_s5_cagr": num(c5["cagr"] - base5["cagr"], 4),
            "d_s5_sh": num(c5["sharpe"] - base5["sharpe"], 4),
            "d_s5_cal": num(c5["calmar"] - base5["calmar"], 4),
            "d_s2_cagr": num(c2["cagr"] - base2["cagr"], 4),
            "d_s2_sh": num(c2["sharpe"] - base2["sharpe"], 4),
            "d_s2_cal": num(c2["calmar"] - base2["calmar"], 4),
        }
        if passed:
            winners.append(tag)

    selected = (
        max(winners, key=lambda k: (grid_results[k]["S5_500W_SPOT"]["sharpe"] + grid_results[k]["S2_500W_MICRO"]["sharpe"]))
        if winners
        else r4_ref_tag
    )
    decision = "REPLACE" if selected != r4_ref_tag else "KEEP_R4"
    return {
        "r4_baseline_tag": r4_ref_tag,
        "decision": decision,
        "selected": selected,
        "num_passing": len(winners),
        "passing_tags": winners,
        "checks": checks,
    }


def main():
    parser = argparse.ArgumentParser(description="ALPHA TURBO V10-R5 DYN_DD_GATE 33-combo grid robustness & stress audit")
    parser.add_argument("--full", action="store_true", help="Run full sample 2017-01-03..2026-11-26")
    parser.add_argument("--grid", action="store_true", help="Run full 33-combo parameter grid")
    parser.add_argument("--compare-r4", action="store_true", help="Compare against R4 JSON baseline")
    args = parser.parse_args()

    t0 = time.time()
    log(f"=== ALPHA TURBO V10-R5: DYN_DD_GATE 33组合参数稳健性网格 + 事后压力评估 (full={args.full}, grid={args.grid}, compare_r4={args.compare_r4}) ===")

    # Load R4 reference metrics
    r3_gold_s5_avg_etf, r3_gold_s5_fin_etf = 0.1260, 0.5177
    r3_6040_ret26_s5, r3_6040_ret26_s2 = 0.0472, -0.1689
    r4_ref_snapshot = {}
    if os.path.exists(R4_JSON):
        r4_raw = json.load(open(R4_JSON, "r", encoding="utf-8"))
        exp4 = r4_raw.get("dynamic_overflow_experiment", {})
        if "R3_CAP_1500W_GOLD" in exp4:
            r3_gold_s5_avg_etf = float(exp4["R3_CAP_1500W_GOLD"]["S5_500W_SPOT"]["micro_avg_overflow_etf_ratio"])
            r3_gold_s5_fin_etf = float(exp4["R3_CAP_1500W_GOLD"]["S5_500W_SPOT"]["micro_final_overflow_etf_ratio"])
        if "R3_CAP_1500W_GOLD_TBOND_6040" in exp4:
            r3_6040_ret26_s5 = float(exp4["R3_CAP_1500W_GOLD_TBOND_6040"]["S5_500W_SPOT"]["yearly"].get("2026", 0.0472))
            r3_6040_ret26_s2 = float(exp4["R3_CAP_1500W_GOLD_TBOND_6040"]["S2_500W_MICRO"]["yearly"].get("2026", -0.1689))
        if "DYN_DD_GATE" in exp4:
            r4_ref_snapshot = {
                "S5": {k: exp4["DYN_DD_GATE"]["S5_500W_SPOT"].get(k) for k in ("mult_10y", "cagr", "mdd", "sharpe", "calmar", "cagr_ex2024")},
                "S2": {k: exp4["DYN_DD_GATE"]["S2_500W_MICRO"].get(k) for k in ("mult_10y", "cagr", "mdd", "sharpe", "calmar", "cagr_ex2024")},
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
    ov_etf_pool = {k: r3.load_etf_ohlcv(code, D["dates"]) for k, code in r3.OVERFLOW_ETF_WHITELIST.items()}
    cache = precompute_panel_cache(D, ov_etf_pool)
    bench_nav_6040 = build_static_6040_benchmark_nav(cache["dates"], ov_etf_pool)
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
    win_full = [v10.WINDOWS["E1_JAN15_FEB05"], v10.WINDOWS["E1_APR01_APR30"]]

    grid = build_param_grid()
    log(f"[Grid] Running {len(grid)} valid (dd_off, dd_on, switch_delay) combinations on S5 + S2...")

    grid_results = {}
    invariants_all_pass = True
    for i, cfg in enumerate(grid, 1):
        tag = cfg["tag"]
        s2_nav, s2_st = sim_v10_r5_dd_gate(
            cache, r_neg_mcap, mask_ex, adv20_cny, gold_o, gold_c, win_full,
            overflow_etf_pool=ov_etf_pool,
            dd_off_thresh=cfg["dd_off_thresh"], dd_on_thresh=cfg["dd_on_thresh"], switch_delay=cfg["switch_delay"],
            micro_cap=MICRO_CAP_1500W, capital=CAPITAL, topk=8, rebal_days=10, n_drop=3,
            base_slip=0.002, adv_impact_k=0.01, adv_cap_pct=0.10,
        )
        m_nav, m_st = sim_v10_r5_dd_gate(
            cache, r_neg_mcap, mask_ex, adv20_cny, gold_o, gold_c, win_full,
            overflow_etf_pool=ov_etf_pool,
            dd_off_thresh=cfg["dd_off_thresh"], dd_on_thresh=cfg["dd_on_thresh"], switch_delay=cfg["switch_delay"],
            micro_cap=MICRO_CAP_1500W, capital=0.35 * CAPITAL, topk=8, rebal_days=10, n_drop=3,
            base_slip=0.002, adv_impact_k=0.01, adv_cap_pct=0.05,
        )
        s5_nav = v10.combine_navs({"P0": p0, "MICRO": m_nav, "M1": m1_nav}, {"P0": 0.40, "MICRO": 0.35, "M1": 0.25}, rebal_freq=20)
        s5_fs = v10.full_stats(s5_nav)
        s2_fs = v10.full_stats(s2_nav, {k: v for k, v in s2_st.items() if k not in ("trigger_indices", "gate_spells")})

        for dk in (
            "ann_turn", "slippage_cost_pct_init", "comm_pct_init", "avg_participation_rate",
            "avg_overflow_etf_ratio", "final_overflow_etf_ratio", "avg_cash_ratio", "final_cash_ratio",
            "gate_cash_switches", "dd_gate_off_days", "b10y_pre_listing_max_shares",
            "min_cash_seen", "max_cap_excess_cny", "max_conservation_err",
            "abnormal_sell_cnt", "delisted_stuck_stock_cnt", "delisted_stuck_days", "reject_reasons",
        ):
            s5_fs[f"micro_{dk}"] = m_st[dk]

        stress_s5 = compute_posthoc_stress(
            m_st["trigger_indices"], m_st["gate_spells"], bench_nav_6040,
            s5_fs["yearly"].get("2026", 0.0), r3_6040_ret26_s5,
        )
        stress_s2 = compute_posthoc_stress(
            s2_st["trigger_indices"], s2_st["gate_spells"], bench_nav_6040,
            s2_fs["yearly"].get("2026", 0.0), r3_6040_ret26_s2,
        )
        inv_ok = check_hard_invariants(m_st) and check_hard_invariants(s2_st)
        if not inv_ok:
            invariants_all_pass = False

        grid_results[tag] = {
            "params": cfg,
            "invariants_ok": inv_ok,
            "S5_500W_SPOT": s5_fs,
            "S2_500W_MICRO": s2_fs,
            "stress_s5": stress_s5,
            "stress_s2": stress_s2,
        }
        if i <= 3 or tag == "DD_OFF08_ON05_D0" or i == len(grid) or (i % 8 == 0):
            log(
                f"  [{i:2d}/{len(grid)}] {tag}: S5={s5_fs['mult_10y']:5.2f}x({100*s5_fs['cagr']:5.2f}% Sh={s5_fs['sharpe']:.3f} Cal={s5_fs['calmar']:.3f} ETF={100*s5_fs['micro_avg_overflow_etf_ratio']:4.1f}%/{100*s5_fs['micro_final_overflow_etf_ratio']:4.1f}%) | "
                f"S2={s2_fs['mult_10y']:5.2f}x({100*s2_fs['cagr']:5.2f}% Sh={s2_fs['sharpe']:.3f} Cal={s2_fs['calmar']:.3f}) | "
                f"Trig={stress_s5['trigger_cnt']} AvgDur={stress_s5['avg_gate_duration_days']}d Inv={inv_ok}"
            )

    r4_tag = "DD_OFF08_ON05_D0"
    verdict = evaluate_r5_acceptance(grid_results, r4_tag, r3_gold_s5_avg_etf, r3_gold_s5_fin_etf)

    # Compute robustness summary across all 33 combos
    s5_sh_list = [v["S5_500W_SPOT"]["sharpe"] for v in grid_results.values()]
    s2_sh_list = [v["S2_500W_MICRO"]["sharpe"] for v in grid_results.values()]
    beat_r3_both = sum(
        1 for v in grid_results.values()
        if (v["S5_500W_SPOT"]["sharpe"] > 1.516 and v["S2_500W_MICRO"]["sharpe"] > 1.133)
    )
    robustness_summary = {
        "n_combos": len(grid_results),
        "all_invariants_pass": invariants_all_pass,
        "beat_r3_gold_sharpe_both_legs": beat_r3_both,
        "s5_sharpe_min_med_max": [num(min(s5_sh_list), 3), num(float(np.median(s5_sh_list)), 3), num(max(s5_sh_list), 3)],
        "s2_sharpe_min_med_max": [num(min(s2_sh_list), 3), num(float(np.median(s2_sh_list)), 3), num(max(s2_sh_list), 3)],
    }
    log(f"[R5 VERDICT] decision={verdict['decision']} selected={verdict['selected']} passing={verdict['num_passing']}/{len(grid_results)} all_inv={invariants_all_pass} beat_r3_both={beat_r3_both}/{len(grid_results)}")

    payload = {
        "meta": {
            "script": "alpha_turbo/run_turbo_v10_r5_gate_robustness.py",
            "version": "V10-R5",
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "runtime_seconds": round(time.time() - t0, 2),
            "n_grid_combos": len(grid_results),
        },
        "r4_reference": r4_ref_snapshot,
        "robustness_summary": robustness_summary,
        "verdict": verdict,
        "grid_results": grid_results,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2, default=float)
    log(f"=== V10-R5 DONE in {time.time()-t0:.1f}s -> {OUT_JSON} ===")


if __name__ == "__main__":
    main()

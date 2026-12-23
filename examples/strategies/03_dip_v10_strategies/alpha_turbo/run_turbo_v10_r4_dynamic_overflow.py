"""ALPHA TURBO V10-R4 — 动态溢出 ETF/现金闸门实测 (承接 V10-R3 CAP_1500W_GOLD 基线).

实验对照与动态档位 (均在触及 1500万 硬上限后生效, 信号严格仅用 <= sig = t-1 数据):
- R3 对照:
  1. R3_CAP_1500W_GOLD             (1500万上限, 100% GOLD 518880)
  2. R3_CAP_1500W_GOLD_TBOND_6040  (1500万上限, 60% GOLD + 40% B10Y 511260)
- R4 动态档位:
  3. DYN_GOLD_TREND_20D            (GOLD 收盘 > MA20 -> 100% GOLD; 否则切 100% 现金)
  4. DYN_6040_VOL20                (20日波动率倒数加权 GOLD/B10Y, 趋势跌破 MA20 的腿切现金; 511260 上市日前禁用)
  5. DYN_DD_GATE                   (微盘+溢出组合回撤触及 -8% 切 100% 现金, 修复至 >= -5% 恢复 60/40 GOLD+B10Y)

验收标准 (相对 R3_CAP_1500W_GOLD):
- S5_500W_SPOT 与 S2_500W_MICRO 同时满足:
  (1) MDD 不恶化超 0.5pp (mdd >= base_mdd - 0.005)
  (2) Sharpe 或 Calmar 提升 >= 0.01
  (3) CAGR 下降 <= 0.2pp (cagr >= base_cagr - 0.002)
- 且 S5_500W_SPOT 同时满足:
  (4) 平均溢出 ETF 占比下降 >= 5pp (base_avg - avg >= 0.05)
  (5) 期末溢出 ETF 占比下降 >= 10pp (base_final - final >= 0.10)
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
R3_JSON = os.path.join(HERE, "turbo_v10_r3_capacity_overflow.json")
OUT_JSON = os.path.join(HERE, "turbo_v10_r4_dynamic_overflow.json")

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
import v13_core

log, num = r1.log, r1.num
START_DATE = v10.START_DATE
END_DATE = v10.END_DATE
CAPITAL = v10.CAPITAL
MICRO_CAP_1500W = 15_000_000.0
BUY_RATE = v10.BUY_RATE
SELL_COMM = v10.SELL_COMM
STAMP_TAX = v10.STAMP_TAX
MIN_COMM = v10.MIN_COMM
LOT = v10.LOT
QLIB_AMT_TO_CNY = v10.QLIB_AMT_TO_CNY
DELIST_HALT_THRESHOLD = v10.DELIST_HALT_THRESHOLD
ETF_LIM = r3.ETF_LIM
B10Y_LISTING_DATE = "2017-08-24"


def precompute_etf_causal_signals(etf_pool: dict[str, dict | None]) -> dict[str, dict[str, np.ndarray]]:
    """Precompute strictly causal MA20 and 20d realized volatility on ETF close series (indexed at sig = t-1)."""
    sig_map: dict[str, dict[str, np.ndarray]] = {}
    for ek, ed in etf_pool.items():
        if ed is None:
            continue
        cl = pd.Series(ed["close"], dtype=np.float64)
        ma20 = cl.rolling(20, min_periods=20).mean().to_numpy(dtype=np.float64)
        ret = cl.pct_change(fill_method=None)
        vol20 = ret.rolling(20, min_periods=20).std().to_numpy(dtype=np.float64)
        sig_map[ek] = {
            "close": ed["close"],
            "ma20": ma20,
            "vol20": vol20,
        }
    return sig_map


def compute_dynamic_overflow_weights(
    mode: str,
    sig: int,
    date_sig: str,
    etf_signals: dict[str, dict[str, np.ndarray]],
    dd_gate_off: bool,
) -> dict[str, float]:
    """Return target overflow weights summing to <= 1.0 (remainder is CASH). Uses ONLY <= sig data."""
    b10y_ok = (
        ("B10Y" in etf_signals)
        and (str(date_sig) >= B10Y_LISTING_DATE)
        and np.isfinite(etf_signals["B10Y"]["close"][sig])
        and (etf_signals["B10Y"]["close"][sig] > 0)
    )
    gold_ok = (
        ("GOLD" in etf_signals)
        and np.isfinite(etf_signals["GOLD"]["close"][sig])
        and (etf_signals["GOLD"]["close"][sig] > 0)
    )

    if mode == "STATIC_GOLD":
        return {"GOLD": 1.0} if gold_ok else {}

    if mode == "STATIC_6040":
        if gold_ok and b10y_ok:
            return {"GOLD": 0.60, "B10Y": 0.40}
        if gold_ok:
            return {"GOLD": 1.0}
        return {}

    if mode == "DYN_GOLD_TREND_20D":
        if not gold_ok:
            return {}
        g_cl = etf_signals["GOLD"]["close"][sig]
        g_ma = etf_signals["GOLD"]["ma20"][sig]
        if np.isfinite(g_ma) and g_cl > g_ma:
            return {"GOLD": 1.0}
        return {}  # Trend down -> 100% Cash

    if mode == "DYN_6040_VOL20":
        # Inverse 20d volatility weighting on GOLD & B10Y (60/40 risk budget),
        # with trend gate: any sleeve below its 20d MA shifts its weight to CASH.
        g_v = etf_signals["GOLD"]["vol20"][sig] if gold_ok else np.nan
        g_cl = etf_signals["GOLD"]["close"][sig] if gold_ok else np.nan
        g_ma = etf_signals["GOLD"]["ma20"][sig] if gold_ok else np.nan
        g_up = bool(gold_ok and np.isfinite(g_ma) and g_cl > g_ma)

        b_v = etf_signals["B10Y"]["vol20"][sig] if b10y_ok else np.nan
        b_cl = etf_signals["B10Y"]["close"][sig] if b10y_ok else np.nan
        b_ma = etf_signals["B10Y"]["ma20"][sig] if b10y_ok else np.nan
        b_up = bool(b10y_ok and np.isfinite(b_ma) and b_cl > b_ma)

        if gold_ok and b10y_ok and np.isfinite(g_v) and g_v > 1e-8 and np.isfinite(b_v) and b_v > 1e-8:
            inv_g = 0.60 / g_v
            inv_b = 0.40 / b_v
            tot = inv_g + inv_b
            wg = inv_g / tot
            wb = inv_b / tot
            out = {}
            if g_up:
                out["GOLD"] = float(wg)
            if b_up:
                out["B10Y"] = float(wb)
            return out
        # Pre-listing of B10Y (strictly disabled, no bfill): GOLD only if uptrend, else cash
        if g_up:
            return {"GOLD": 0.60}
        return {}

    if mode == "DYN_DD_GATE":
        if dd_gate_off:
            return {}  # Drawdown <= -8% until recovery >= -5% -> 100% Cash
        if gold_ok and b10y_ok:
            return {"GOLD": 0.60, "B10Y": 0.40}
        if gold_ok:
            return {"GOLD": 1.0}
        return {}

    raise ValueError(f"Unknown dynamic overflow mode: {mode}")


def sim_v10_r4_dynamic_overflow(
    D: dict,
    score: np.ndarray,
    mask: np.ndarray,
    adv20_cny: np.ndarray,
    safe_open: np.ndarray,
    safe_close: np.ndarray,
    windows,
    overflow_etf_pool: dict[str, dict | None],
    overflow_mode: str = "STATIC_GOLD",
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
    dd_off_thresh: float = -0.08,
    dd_on_thresh: float = -0.05,
):
    """Strictly causal V10-R4 simulator with 1500万 micro-cap hard cap + dynamic overflow ETF/Cash gate."""
    dates = np.array(D["dates"])
    T, N = D["T"], D["N"]
    adj_open = D["adj_open"].astype(np.float64)
    adj_close = D["adj_close"].astype(np.float64)
    raw_close = D["raw_close"].astype(np.float64)
    amount = D["amount"].astype(np.float64)
    insts = D["insts"]

    raw_open = v10.reconstruct_raw_open_causal(adj_open, adj_close, raw_close)
    last_valid_cl = v10.build_last_valid_close_causal(adj_close)
    etf_signals = precompute_etf_causal_signals(overflow_etf_pool)

    is_cyb = np.array([str(s).startswith("sz30") for s in insts], dtype=bool)
    start = int(np.searchsorted(dates, start_date))
    with np.errstate(divide="ignore", invalid="ignore"):
        open_chg = adj_open / np.where(last_valid_cl > 1e-6, last_valid_cl, np.nan) - 1.0
    lim_t = np.where(is_cyb[None, :] & (dates[:, None] >= "2020-08-24"), 0.195, 0.095)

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

    # Strictly causal drawdown state (updated only at day t-1 close)
    peak_nav_prev = 1.0
    last_nav_close = 1.0
    dd_gate_off = False
    dd_gate_off_days = 0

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
    overflow_buy_cnt = 0
    overflow_sell_cnt = 0
    overflow_buy_cny = 0.0
    overflow_sell_cny = 0.0
    gate_cash_switches = 0
    b10y_pre_listing_max_shares = 0.0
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
        op = ed["open"][t]
        vol = ed["volume"][t]
        lcl = ed["last_close"][t]
        if not (np.isfinite(op) and op > 0 and np.isfinite(vol) and vol > 0):
            return "etf_buy_halted"
        if np.isfinite(lcl) and lcl > 1e-6 and (op / lcl - 1.0) >= ETF_LIM:
            return "etf_buy_limit_up"
        return None

    def check_etf_sell_gate(ek: str, t: int) -> str | None:
        ed = overflow_etf_pool[ek]
        op = ed["open"][t]
        vol = ed["volume"][t]
        lcl = ed["last_close"][t]
        if not (np.isfinite(op) and op > 0 and np.isfinite(vol) and vol > 0):
            return "etf_sell_halted"
        if np.isfinite(lcl) and lcl > 1e-6 and (op / lcl - 1.0) <= -ETF_LIM:
            return "etf_sell_limit_down"
        return None

    def buy_overflow_etf(ek: str, budget: float, t: int) -> float:
        nonlocal cash, day_traded, comm_total, slip_total, overflow_buy_cnt, overflow_buy_cny, max_conservation_err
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
        overflow_buy_cny += notional
        return notional

    def sell_overflow_etf(ek: str, sell_cny_limit: float | None, t: int) -> float:
        nonlocal cash, day_traded, comm_total, slip_total, overflow_sell_cnt, overflow_sell_cny, max_conservation_err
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
        if sell_cny_limit is None:
            sh = int(sh_held // LOT) * LOT
        else:
            sh = int(np.floor(min(sell_cny_limit / max(px, 1e-9), sh_held) / LOT)) * LOT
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
        overflow_sell_cny += notional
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
            want_k = need * ((overflow_shares[ek] * px) / ov_mv)
            raised += sell_overflow_etf(ek, want_k, t)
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

        # Update strictly causal drawdown gate state using day t-1 close NAV
        cur_dd_prev = last_nav_close / max(peak_nav_prev, 1e-12) - 1.0
        if not dd_gate_off and cur_dd_prev <= dd_off_thresh:
            dd_gate_off = True
        elif dd_gate_off and cur_dd_prev >= dd_on_thresh:
            dd_gate_off = False
        if dd_gate_off:
            dd_gate_off_days += 1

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

                # Dynamic Overflow ETF / Cash Gate (ONLY active when equity exceeds micro_cap)
                if cap_active:
                    smv_after = stock_mv_open(t)
                    if (not trim_blocked) and (smv_after - float(micro_cap) > max_cap_excess_cny):
                        max_cap_excess_cny = smv_after - float(micro_cap)
                    eq_now = cash + smv_after + safe_mv_open(t) + overflow_mv_open(t)
                    overflow_target = max(0.0, eq_now - float(micro_cap))

                    if overflow_target > min_overflow_trade or overflow_mv_open(t) > min_overflow_trade:
                        dyn_w = compute_dynamic_overflow_weights(
                            overflow_mode, sig, str(dates[sig]), etf_signals, dd_gate_off
                        )
                        if len(dyn_w) == 0 and overflow_mv_open(t) > min_overflow_trade:
                            gate_cash_switches += 1

                        # Step A: Sell overweight / gated-off overflow ETFs first (to raise cash)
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

                        # Step B: Buy underweight overflow ETFs using available cash (remainder stays Cash)
                        if overflow_target > min_overflow_trade and cash > min_overflow_trade and len(dyn_w) > 0:
                            deficits = {}
                            for ek, w in dyn_w.items():
                                if ek not in overflow_shares:
                                    continue
                                ed = overflow_etf_pool[ek]
                                px = ed["open"][t]
                                if not (np.isfinite(px) and px > 0):
                                    px = ed["last_close"][t] if np.isfinite(ed["last_close"][t]) else 0.0
                                cur_k = overflow_shares[ek] * px
                                def_k = max(0.0, overflow_target * w - cur_k)
                                if def_k > min_overflow_trade:
                                    deficits[ek] = def_k
                            tot_def = sum(deficits.values())
                            if tot_def > min_overflow_trade:
                                spend_pool = min(cash, tot_def)
                                for ek in sorted(deficits.keys()):
                                    alloc_k = spend_pool * (deficits[ek] / tot_def)
                                    buy_overflow_etf(ek, alloc_k, t)

        if "B10Y" in overflow_shares and str(d_str) < B10Y_LISTING_DATE:
            if overflow_shares["B10Y"] > b10y_pre_listing_max_shares:
                b10y_pre_listing_max_shares = float(overflow_shares["B10Y"])

        if cash < min_cash_seen:
            min_cash_seen = cash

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
        nav_cur = eq / capital
        last_nav_close = nav_cur
        if nav_cur > peak_nav_prev:
            peak_nav_prev = nav_cur

        nav_v.append(nav_cur)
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
    st["avg_cash_ratio"] = num(float(np.mean(cash_exp_v)), 4)
    st["final_cash_ratio"] = num(float(cash_exp_v[-1]) if cash_exp_v else 0.0, 4)
    st["overflow_buy_cnt"] = int(overflow_buy_cnt)
    st["overflow_sell_cnt"] = int(overflow_sell_cnt)
    st["overflow_buy_cny"] = round(float(overflow_buy_cny), 2)
    st["overflow_sell_cny"] = round(float(overflow_sell_cny), 2)
    st["gate_cash_switches"] = int(gate_cash_switches)
    st["dd_gate_off_days"] = int(dd_gate_off_days)
    st["b10y_pre_listing_max_shares"] = float(b10y_pre_listing_max_shares)
    st["min_cash_seen"] = round(float(min_cash_seen), 4)
    st["max_cap_excess_cny"] = round(float(max_cap_excess_cny), 2)
    st["max_conservation_err"] = float(max_conservation_err)
    st["abnormal_sell_cnt"] = int(len(abnormal_sells))
    st["delisted_stuck_stock_cnt"] = int(len(delisted_stuck_stocks))
    st["delisted_stuck_days"] = int(delisted_stuck_days)
    st["reject_reasons"] = reject_reasons
    return nav, st


def evaluate_r4_acceptance(results: dict) -> dict:
    """Strict R4 acceptance rule vs R3_CAP_1500W_GOLD:
    BOTH S5_500W_SPOT and S2_500W_MICRO must satisfy:
      - MDD not worse by >0.5pp (d_mdd >= -0.005)
      - Sharpe or Calmar improved >= 0.01
      - CAGR drop <= 0.2pp (d_cagr >= -0.002)
    AND S5_500W_SPOT must satisfy:
      - micro_avg_overflow_etf_ratio reduced >= 5pp
      - micro_final_overflow_etf_ratio reduced >= 10pp
    """
    b5 = results["R3_CAP_1500W_GOLD"]["S5_500W_SPOT"]
    b2 = results["R3_CAP_1500W_GOLD"]["S2_500W_MICRO"]
    checks = {}
    winners = []

    for tag in ("DYN_GOLD_TREND_20D", "DYN_6040_VOL20", "DYN_DD_GATE"):
        c5 = results[tag]["S5_500W_SPOT"]
        c2 = results[tag]["S2_500W_MICRO"]

        s5_mdd_ok = bool((c5["mdd"] - b5["mdd"]) >= -0.005 - 1e-9)
        s5_sh_cal_ok = bool(((c5["sharpe"] - b5["sharpe"]) >= 0.01 - 1e-9) or ((c5["calmar"] - b5["calmar"]) >= 0.01 - 1e-9))
        s5_cagr_ok = bool((c5["cagr"] - b5["cagr"]) >= -0.002 - 1e-9)
        s5_avg_etf_drop = b5["micro_avg_overflow_etf_ratio"] - c5["micro_avg_overflow_etf_ratio"]
        s5_fin_etf_drop = b5["micro_final_overflow_etf_ratio"] - c5["micro_final_overflow_etf_ratio"]
        s5_etf_ok = bool((s5_avg_etf_drop >= 0.05 - 1e-9) and (s5_fin_etf_drop >= 0.10 - 1e-9))

        s2_mdd_ok = bool((c2["mdd"] - b2["mdd"]) >= -0.005 - 1e-9)
        s2_sh_cal_ok = bool(((c2["sharpe"] - b2["sharpe"]) >= 0.01 - 1e-9) or ((c2["calmar"] - b2["calmar"]) >= 0.01 - 1e-9))
        s2_cagr_ok = bool((c2["cagr"] - b2["cagr"]) >= -0.002 - 1e-9)

        passed = bool(s5_mdd_ok and s5_sh_cal_ok and s5_cagr_ok and s5_etf_ok and s2_mdd_ok and s2_sh_cal_ok and s2_cagr_ok)
        checks[tag] = {
            "passed": passed,
            "s5": {
                "mdd_ok": s5_mdd_ok, "sh_or_cal_up_001": s5_sh_cal_ok, "cagr_drop_le_02pp": s5_cagr_ok,
                "etf_drop_ok": s5_etf_ok,
                "d_cagr": num(c5["cagr"] - b5["cagr"], 4),
                "d_mdd": num(c5["mdd"] - b5["mdd"], 4),
                "d_sharpe": num(c5["sharpe"] - b5["sharpe"], 4),
                "d_calmar": num(c5["calmar"] - b5["calmar"], 4),
                "avg_etf_drop": num(s5_avg_etf_drop, 4),
                "final_etf_drop": num(s5_fin_etf_drop, 4),
            },
            "s2": {
                "mdd_ok": s2_mdd_ok, "sh_or_cal_up_001": s2_sh_cal_ok, "cagr_drop_le_02pp": s2_cagr_ok,
                "d_cagr": num(c2["cagr"] - b2["cagr"], 4),
                "d_mdd": num(c2["mdd"] - b2["mdd"], 4),
                "d_sharpe": num(c2["sharpe"] - b2["sharpe"], 4),
                "d_calmar": num(c2["calmar"] - b2["calmar"], 4),
            },
        }
        if passed:
            winners.append(tag)

    if winners:
        selected = max(winners, key=lambda k: (results[k]["S5_500W_SPOT"]["sharpe"], results[k]["S5_500W_SPOT"]["calmar"]))
    else:
        selected = "R3_CAP_1500W_GOLD"

    # Identify best runner-up among dynamic tiers by S5 Sharpe + Calmar
    runner_up = max(
        ("DYN_GOLD_TREND_20D", "DYN_6040_VOL20", "DYN_DD_GATE"),
        key=lambda k: (results[k]["S5_500W_SPOT"]["sharpe"] + results[k]["S5_500W_SPOT"]["calmar"]),
    )
    return {"baseline": "R3_CAP_1500W_GOLD", "selected": selected, "runner_up": runner_up, "checks": checks}


def main():
    parser = argparse.ArgumentParser(description="ALPHA TURBO V10-R4 dynamic overflow ETF/cash gate experiment")
    parser.add_argument("--full", action="store_true", help="Run full sample 2017-01-03..2026-11-26")
    parser.add_argument("--compare-r3", action="store_true", help="Compare against R3 JSON baseline")
    args = parser.parse_args()

    t0 = time.time()
    log(f"=== ALPHA TURBO V10-R4: 动态溢出 ETF/现金闸门全样本实测 (full={args.full}, compare_r3={args.compare_r3}) ===")

    r3_ref = {}
    if args.compare_r3 and os.path.exists(R3_JSON):
        r3_raw = json.load(open(R3_JSON, "r", encoding="utf-8"))
        for rk in ("CAP_1500W_GOLD", "CAP_1500W_GOLD_TBOND_6040"):
            if rk in r3_raw.get("capacity_overflow_experiment", {}):
                r3_ref[rk] = {
                    "S5_500W_SPOT": {
                        k: r3_raw["capacity_overflow_experiment"][rk]["S5_500W_SPOT"].get(k)
                        for k in ("mult_10y", "cagr", "mdd", "sharpe", "calmar", "micro_avg_overflow_etf_ratio", "micro_final_overflow_etf_ratio")
                    },
                    "S2_500W_MICRO": {
                        k: r3_raw["capacity_overflow_experiment"][rk]["S2_500W_MICRO"].get(k)
                        for k in ("mult_10y", "cagr", "mdd", "sharpe", "calmar", "avg_overflow_etf_ratio", "final_overflow_etf_ratio")
                    },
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

    configs = [
        ("R3_CAP_1500W_GOLD", "STATIC_GOLD"),
        ("R3_CAP_1500W_GOLD_TBOND_6040", "STATIC_6040"),
        ("DYN_GOLD_TREND_20D", "DYN_GOLD_TREND_20D"),
        ("DYN_6040_VOL20", "DYN_6040_VOL20"),
        ("DYN_DD_GATE", "DYN_DD_GATE"),
    ]

    results = {}
    for tag, ov_mode in configs:
        t_cfg = time.time()
        s2_nav, s2_st = sim_v10_r4_dynamic_overflow(
            D, r_neg_mcap, mask_ex, adv20_cny, gold_o, gold_c, win_full,
            overflow_etf_pool=ov_etf_pool, overflow_mode=ov_mode, micro_cap=MICRO_CAP_1500W,
            capital=CAPITAL, topk=8, rebal_days=10, n_drop=3,
            base_slip=0.002, adv_impact_k=0.01, adv_cap_pct=0.10,
        )
        m_nav, m_st = sim_v10_r4_dynamic_overflow(
            D, r_neg_mcap, mask_ex, adv20_cny, gold_o, gold_c, win_full,
            overflow_etf_pool=ov_etf_pool, overflow_mode=ov_mode, micro_cap=MICRO_CAP_1500W,
            capital=0.35 * CAPITAL, topk=8, rebal_days=10, n_drop=3,
            base_slip=0.002, adv_impact_k=0.01, adv_cap_pct=0.05,
        )
        s5_nav = v10.combine_navs({"P0": p0, "MICRO": m_nav, "M1": m1_nav}, {"P0": 0.40, "MICRO": 0.35, "M1": 0.25}, rebal_freq=20)
        s5_fs = v10.full_stats(s5_nav)
        for dk in (
            "fill_rate", "ann_turn", "slippage_cost_pct_init", "comm_pct_init",
            "avg_participation_rate", "max_participation_rate", "avg_holdings",
            "avg_overflow_etf_ratio", "final_overflow_etf_ratio", "avg_cash_ratio", "final_cash_ratio",
            "overflow_buy_cnt", "overflow_sell_cnt", "overflow_buy_cny", "overflow_sell_cny",
            "gate_cash_switches", "dd_gate_off_days", "b10y_pre_listing_max_shares",
            "abnormal_sell_cnt", "delisted_stuck_stock_cnt", "delisted_stuck_days",
            "min_cash_seen", "max_cap_excess_cny", "max_conservation_err", "reject_reasons",
        ):
            s5_fs[f"micro_{dk}"] = m_st[dk]

        s5_bull_nav, s5_bull_st = tv5.sim_regime_margin_account(s5_nav, m1_nav, trig_c, bull_lev=1.5, borrow_rate=0.05)
        s5_bull_fs = v10.full_stats(s5_bull_nav)
        s5_bull_fs["min_mr"] = s5_bull_st["min_mr"]
        s5_bull_fs["liq_cnt"] = s5_bull_st["liq_cnt"]

        rt_sec = round(time.time() - t_cfg, 2)
        s2_fs = v10.full_stats(s2_nav, s2_st)
        results[tag] = {
            "overflow_mode": ov_mode,
            "runtime_seconds": rt_sec,
            "S2_500W_MICRO": s2_fs,
            "S5_500W_SPOT": s5_fs,
            "S5_500W_BULL15X": s5_bull_fs,
        }
        log(
            f"  [{tag:28s}] ({rt_sec:4.1f}s) S2(10%): {s2_fs['mult_10y']:5.2f}x CAGR={100*s2_fs['cagr']:5.2f}% "
            f"MDD={100*s2_fs['mdd']:6.2f}% Sh={s2_fs['sharpe']:.3f} Cal={s2_fs['calmar']:.3f} | "
            f"ETF={100*s2_fs['avg_overflow_etf_ratio']:4.1f}%/{100*s2_fs['final_overflow_etf_ratio']:4.1f}% Cash={100*s2_fs['avg_cash_ratio']:4.1f}%"
        )
        log(
            f"  [{tag:28s}]          S5( 5%): {s5_fs['mult_10y']:5.2f}x CAGR={100*s5_fs['cagr']:5.2f}% "
            f"MDD={100*s5_fs['mdd']:6.2f}% Sh={s5_fs['sharpe']:.3f} Cal={s5_fs['calmar']:.3f} | "
            f"ex24={s5_fs['mult_9y_ex2024']:5.2f}x ETF={100*s5_fs['micro_avg_overflow_etf_ratio']:4.1f}%/{100*s5_fs['micro_final_overflow_etf_ratio']:4.1f}% "
            f"Cash={100*s5_fs['micro_avg_cash_ratio']:4.1f}%"
        )

    verdict = evaluate_r4_acceptance(results)
    log(f"[R4 VERDICT] selected={verdict['selected']} runner_up={verdict['runner_up']}")

    payload = {
        "meta": {
            "script": "alpha_turbo/run_turbo_v10_r4_dynamic_overflow.py",
            "version": "V10-R4",
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "runtime_seconds": round(time.time() - t0, 2),
            "capital": CAPITAL,
            "micro_cap": MICRO_CAP_1500W,
            "s2_adv_cap": 0.10,
            "s5_adv_cap": 0.05,
            "b10y_listing_date": B10Y_LISTING_DATE,
        },
        "r3_reference": r3_ref,
        "dynamic_overflow_experiment": results,
        "r4_verdict": verdict,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2, default=float)
    log(f"=== V10-R4 DONE in {time.time()-t0:.1f}s -> {OUT_JSON} ===")


if __name__ == "__main__":
    main()

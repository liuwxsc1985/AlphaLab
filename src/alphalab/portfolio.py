"""A-share long-only portfolio simulator with strict T+1, lot size, limit prices, suspension, and regime costs.

Key anti-leakage guarantees:
- Execution in mode="open" accepts ONLY open prices and limit prices (NO high/low/close/vwap/volume!).
- Limit-up/down checks run in integer cents to eliminate float32 boundary bugs.
- Unsellable holdings remain locked and continue absorbing return; cash is NOT released early.
- Delisted holdings are settled at last valid price * delist_haircut (losses never vanish).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class CostSchedule:
    commission_rate: float
    min_commission_cny: float
    stamp_duty_rules: tuple[tuple[int, float], ...]   # (effective_yyyymmdd, sell_rate) sorted asc
    transfer_fee_rules: tuple[tuple[int, float], ...] # (effective_yyyymmdd, bilateral_rate) sorted asc
    slippage_bps: float

    @classmethod
    def from_config(cls, cfg: dict[str, Any], *, slippage_bps: float | None = None) -> "CostSchedule":
        def to_int(ds: str) -> int:
            return int(ds.replace("-", ""))

        sd = tuple(sorted((to_int(r["effective_from"]), float(r["sell_rate"])) for r in cfg["stamp_duty"]["rules"]))
        tf = tuple(sorted((to_int(r["effective_from"]), float(r["rate"])) for r in cfg["transfer_fee"]["rules"]))
        slip = float(cfg["slippage"]["base_bps"] if slippage_bps is None else slippage_bps)
        return cls(
            commission_rate=float(cfg["commission"]["rate"]),
            min_commission_cny=float(cfg["commission"]["min_fee_cny"]),
            stamp_duty_rules=sd,
            transfer_fee_rules=tf,
            slippage_bps=slip,
        )

    def _lookup(self, rules: tuple[tuple[int, float], ...], date_int: int) -> float:
        rate = rules[0][1]
        for eff, r in rules:
            if date_int >= eff:
                rate = r
            else:
                break
        return rate

    def buy_cost(self, notional: float, date_int: int) -> float:
        if notional <= 0.0:
            return 0.0
        comm = max(notional * self.commission_rate, self.min_commission_cny)
        transfer = notional * self._lookup(self.transfer_fee_rules, date_int)
        slip = notional * (self.slippage_bps / 10000.0)
        return comm + transfer + slip

    def sell_cost(self, notional: float, date_int: int) -> float:
        if notional <= 0.0:
            return 0.0
        comm = max(notional * self.commission_rate, self.min_commission_cny)
        stamp = notional * self._lookup(self.stamp_duty_rules, date_int)
        transfer = notional * self._lookup(self.transfer_fee_rules, date_int)
        slip = notional * (self.slippage_bps / 10000.0)
        return comm + stamp + transfer + slip


def _to_cents_2d(arr: np.ndarray) -> np.ndarray:
    out = np.full(arr.shape, -1, dtype=np.int64)
    ok = np.isfinite(arr) & (arr > 0)
    out[ok] = np.floor(arr[ok].astype(np.float64) * 100.0 + 0.5).astype(np.int64)
    return out


def compute_portfolio_metrics(
    nav: np.ndarray,
    bench_ret: np.ndarray,
    turnover: np.ndarray,
    total_cost: float,
    gross_excess_total: float | None = None,
) -> dict[str, float]:
    """Compute annual return, Sharpe, MDD, IR, monthly win rate, worst month, etc."""
    nav = np.asarray(nav, dtype=np.float64)
    n = len(nav)
    if n < 2:
        return {}
    rets = np.zeros(n, dtype=np.float64)
    rets[1:] = nav[1:] / nav[:-1] - 1.0
    b = np.nan_to_num(bench_ret[:n], nan=0.0)
    ex = rets - b
    ann_factor = 252.0
    years = max(n / ann_factor, 1e-6)
    tot_ret = float(nav[-1] / nav[0] - 1.0)
    ann_ret = float((nav[-1] / nav[0]) ** (1.0 / years) - 1.0) if nav[-1] > 0 else -1.0
    ex_ann = float(np.mean(ex[1:]) * ann_factor)
    vol = float(np.std(rets[1:], ddof=1) * math.sqrt(ann_factor)) if n > 2 else float("nan")
    ex_vol = float(np.std(ex[1:], ddof=1) * math.sqrt(ann_factor)) if n > 2 else float("nan")
    sharpe = float((np.mean(rets[1:]) * ann_factor) / vol) if (vol and math.isfinite(vol) and vol > 0) else float("nan")
    ir = float(ex_ann / ex_vol) if (ex_vol and math.isfinite(ex_vol) and ex_vol > 0) else float("nan")

    peaks = np.maximum.accumulate(nav)
    dd = nav / peaks - 1.0
    mdd = float(np.min(dd))

    # Approximate 21-day non-overlapping monthly excess stats
    m_ex = []
    for i in range(1, n, 21):
        j = min(n, i + 21)
        m_ex.append(float(np.sum(ex[i:j])))
    m_win = float(np.mean([v > 0 for v in m_ex])) if m_ex else float("nan")
    worst_m = float(np.min(m_ex)) if m_ex else float("nan")

    avg_to = float(np.mean(turnover[1:])) if n > 1 else 0.0
    cost_drag = float(total_cost / gross_excess_total) if (gross_excess_total and gross_excess_total > 0) else float("nan")
    return {
        "total_return": tot_ret,
        "ann_return": ann_ret,
        "ann_excess": ex_ann,
        "ann_vol": vol,
        "sharpe": sharpe,
        "info_ratio": ir,
        "max_drawdown": mdd,
        "avg_daily_turnover": avg_to,
        "monthly_win_rate": m_win,
        "worst_month_excess": worst_m,
        "total_cost_cny": float(total_cost),
        "cost_to_gross_excess": cost_drag,
    }


def simulate_long_only(
    *,
    dates: np.ndarray,
    date_ints: np.ndarray,
    signal: np.ndarray,              # (T, N) score at close of day T (higher = better)
    universe_mask: np.ndarray,       # (T, N) bool at close of day T
    exec_open_adj: np.ndarray,       # (T, N) float32 execution open adj price
    exec_open_raw: np.ndarray,       # (T, N) float32 execution open raw price
    up_limit: np.ndarray,            # (T, N) float32
    down_limit: np.ndarray,          # (T, N) float32
    is_suspended: np.ndarray,        # (T, N) bool
    factor: np.ndarray | None = None,# (T, N) float32 adjustment factor (for exact ex-div lot scaling)
    limit_anomaly: np.ndarray | None = None,
    cost_schedule: CostSchedule,
    exec_mode: str = "open",
    # Optional VWAP-only fields (strictly ignored when exec_mode == "open"!)
    exec_vwap_adj: np.ndarray | None = None,
    exec_vwap_raw: np.ndarray | None = None,
    raw_high: np.ndarray | None = None,
    raw_low: np.ndarray | None = None,
    vwap_extra_bps: float = 5.0,
    initial_cash: float = 1_000_000.0,
    top_n: int = 50,
    buffer_out_rank: int | None = None,
    lot_size: int = 100,
    rebalance_every: int = 1,
    delist_haircut: float = 1.0,
    st_stress_buy_pct: float | None = None,  # e.g., 0.049 blocks Main-board buys if open/prev-close-1 >= 4.9%
    prev_close_raw: np.ndarray | None = None,
    boards: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run daily causal backtest. Signal at close of day t trades at day t+1 open (or vwap)."""
    T, N = signal.shape
    if exec_mode not in ("open", "vwap"):
        raise ValueError(f"Unsupported exec_mode: {exec_mode}")

    if exec_mode == "open":
        px_adj = exec_open_adj
        px_raw = exec_open_raw
        eff_cost = cost_schedule
    else:
        if exec_vwap_adj is None or exec_vwap_raw is None or raw_high is None or raw_low is None:
            raise ValueError("exec_mode='vwap' requires exec_vwap_adj, exec_vwap_raw, raw_high, raw_low")
        px_adj = exec_vwap_adj
        px_raw = exec_vwap_raw
        eff_cost = CostSchedule(
            commission_rate=cost_schedule.commission_rate,
            min_commission_cny=cost_schedule.min_commission_cny,
            stamp_duty_rules=cost_schedule.stamp_duty_rules,
            transfer_fee_rules=cost_schedule.transfer_fee_rules,
            slippage_bps=cost_schedule.slippage_bps + vwap_extra_bps,
        )

    px_raw_cents = _to_cents_2d(px_raw)
    up_cents = _to_cents_2d(up_limit)
    dn_cents = _to_cents_2d(down_limit)
    if exec_mode == "vwap":
        hi_cents = _to_cents_2d(raw_high)
        lo_cents = _to_cents_2d(raw_low)
    else:
        hi_cents = None
        lo_cents = None

    if factor is None:
        factor = np.ones((T, N), dtype=np.float32)

    # Precompute last valid day index per stock for delisting settlement
    valid_px = np.isfinite(px_adj) & (px_adj > 0) & (~is_suspended)
    last_valid_t = np.full(N, -1, dtype=np.int32)
    for j in range(N):
        nz = np.where(valid_px[:, j])[0]
        if nz.size > 0:
            last_valid_t[j] = int(nz[-1])

    # State: positions tracked as adjusted share units (qty_adj) so dividends/splits preserve value smoothly.
    # For execution/lot-size/min-fee checks, raw_shares = qty_adj * factor[t, j].
    qty_adj = np.zeros(N, dtype=np.float64)
    locked_adj = np.zeros(N, dtype=np.float64)
    last_known_px_adj = np.zeros(N, dtype=np.float64)

    cash = float(initial_cash)
    nav = np.full(T, initial_cash, dtype=np.float64)
    bench_ret = np.full(T, np.nan, dtype=np.float64)
    turnover = np.zeros(T, dtype=np.float64)
    daily_cost = np.zeros(T, dtype=np.float64)
    n_held = np.zeros(T, dtype=np.int32)
    unfill_buy = np.zeros(T, dtype=np.int32)
    unfill_sell = np.zeros(T, dtype=np.int32)
    cash_ratio = np.ones(T, dtype=np.float64)

    total_cost_cny = 0.0
    total_buy_orders = 0
    total_sell_orders = 0
    total_unfill_buy = 0
    total_unfill_sell = 0
    current_holdings: set[int] = set()
    target_set: set[int] = set()
    last_universe_t: np.ndarray | None = None
    last_rebal_t = -rebalance_every

    is_main = (boards == "MAIN_SH") | (boards == "MAIN_SZ") if boards is not None else np.zeros(N, dtype=bool)

    for t in range(T):
        # Update last known adj price strictly from day t execution price (open in open mode!)
        ok_t = valid_px[t]
        last_known_px_adj[ok_t] = px_adj[t, ok_t].astype(np.float64)

        # Unlock T+1 shares bought before today
        locked_adj[:] = 0.0

        # Compute benchmark equal-weight return for day t (using previous day universe & open->open)
        if t > 0 and last_universe_t is not None and last_universe_t.any():
            p_prev = px_adj[t - 1, last_universe_t].astype(np.float64)
            p_cur = px_adj[t, last_universe_t].astype(np.float64)
            ok_b = np.isfinite(p_prev) & (p_prev > 0) & np.isfinite(p_cur)
            if ok_b.any():
                bench_ret[t] = float(np.mean(p_cur[ok_b] / p_prev[ok_b] - 1.0))

        # Check delisting liquidation on stocks whose last valid day is t (only if before final day)
        # Note: strictly liquidate AT their last valid price * haircut so losses don't vanish
        # Mark-to-market before trades (at open of day t)
        held_idx = np.where(qty_adj > 1e-12)[0]
        mtm_val = float(np.sum(qty_adj[held_idx] * last_known_px_adj[held_idx])) if held_idx.size else 0.0
        equity_pre = cash + mtm_val

        # Determine target portfolio using signal at close of t-1 (strictly causal!)
        do_trade = False
        if t > 0 and (t - last_rebal_t >= rebalance_every):
            do_trade = True
            last_rebal_t = t
            sig_prev = signal[t - 1]
            uni_prev = universe_mask[t - 1]
            elig = uni_prev & np.isfinite(sig_prev)
            elig_idx = np.where(elig)[0]
            if elig_idx.size > 0:
                order = elig_idx[np.argsort(-sig_prev[elig_idx], kind="mergesort")]
                top_enter = set(int(j) for j in order[:top_n])
                if buffer_out_rank is not None and buffer_out_rank > top_n and current_holdings:
                    keep_band = set(int(j) for j in order[:buffer_out_rank])
                    kept = {j for j in current_holdings if j in keep_band}
                    new_target = set(kept)
                    for j in order:
                        if len(new_target) >= top_n:
                            break
                        new_target.add(int(j))
                    target_set = new_target
                else:
                    target_set = top_enter
            else:
                target_set = set()

        traded_notional = 0.0
        day_cost = 0.0
        d_int = int(date_ints[t])

        if do_trade:
            desired_w = (1.0 / len(target_set)) if len(target_set) > 0 else 0.0
            target_val = equity_pre * desired_w

            # 1) Sells first (free cash)
            to_sell = sorted(current_holdings | {j for j in target_set if qty_adj[j] > 1e-12})
            for j in to_sell:
                cur_qty = qty_adj[j]
                if cur_qty <= 1e-12:
                    continue
                is_exit = j not in target_set
                cur_val = cur_qty * last_known_px_adj[j]
                if not is_exit:
                    # Only trim if materially overweight (> 25% over target weight)
                    if cur_val <= target_val * 1.25:
                        continue
                    sell_val_tgt = cur_val - target_val
                else:
                    sell_val_tgt = cur_val

                # Tradability check at day t
                if not valid_px[t, j] or px_raw_cents[t, j] <= 0:
                    total_sell_orders += 1
                    total_unfill_sell += 1
                    unfill_sell[t] += 1
                    continue
                if limit_anomaly is not None and limit_anomaly[t, j]:
                    total_sell_orders += 1
                    total_unfill_sell += 1
                    unfill_sell[t] += 1
                    continue
                # Limit-down blocks sell
                if dn_cents[t, j] > 0:
                    if exec_mode == "open" and px_raw_cents[t, j] <= dn_cents[t, j]:
                        total_sell_orders += 1
                        total_unfill_sell += 1
                        unfill_sell[t] += 1
                        continue
                    if exec_mode == "vwap" and hi_cents is not None and hi_cents[t, j] <= dn_cents[t, j]:
                        total_sell_orders += 1
                        total_unfill_sell += 1
                        unfill_sell[t] += 1
                        continue

                avail_qty = max(0.0, cur_qty - locked_adj[j])
                if avail_qty <= 1e-12:
                    continue
                fac_tj = float(factor[t, j]) if (np.isfinite(factor[t, j]) and factor[t, j] > 0) else 1.0
                px_a = float(px_adj[t, j])
                px_r = float(px_raw[t, j])
                if is_exit:
                    sell_qty_adj = avail_qty
                    notional = sell_qty_adj * px_a
                else:
                    raw_lots = int(math.floor((sell_val_tgt / px_r) / lot_size))
                    if raw_lots <= 0:
                        continue
                    sell_qty_adj = min(avail_qty, (raw_lots * lot_size) / fac_tj)
                    notional = sell_qty_adj * px_a

                if notional <= 0.0:
                    continue
                total_sell_orders += 1
                fee = eff_cost.sell_cost(notional, d_int)
                cash += notional - fee
                qty_adj[j] = max(0.0, qty_adj[j] - sell_qty_adj)
                if qty_adj[j] < 1e-10:
                    qty_adj[j] = 0.0
                    current_holdings.discard(j)
                traded_notional += notional
                day_cost += fee

            # 2) Buys (respect cash, lot_size, limit-up, suspension, T+1 lock)
            to_buy = sorted(target_set)
            buy_budget = max(0.0, cash)
            deficits: list[tuple[int, float]] = []
            for j in to_buy:
                cur_val = qty_adj[j] * last_known_px_adj[j]
                need = target_val - cur_val
                if need > max(500.0, target_val * 0.15):
                    deficits.append((j, need))
            total_need = sum(n_ for _, n_ in deficits)
            scale = min(1.0, buy_budget / total_need) if total_need > 0 else 0.0

            for j, need in deficits:
                if not valid_px[t, j] or px_raw_cents[t, j] <= 0:
                    total_buy_orders += 1
                    total_unfill_buy += 1
                    unfill_buy[t] += 1
                    continue
                if limit_anomaly is not None and limit_anomaly[t, j]:
                    total_buy_orders += 1
                    total_unfill_buy += 1
                    unfill_buy[t] += 1
                    continue
                # Limit-up blocks buy
                if up_cents[t, j] > 0:
                    if exec_mode == "open" and px_raw_cents[t, j] >= up_cents[t, j]:
                        total_buy_orders += 1
                        total_unfill_buy += 1
                        unfill_buy[t] += 1
                        continue
                    if exec_mode == "vwap" and lo_cents is not None and lo_cents[t, j] >= up_cents[t, j]:
                        total_buy_orders += 1
                        total_unfill_buy += 1
                        unfill_buy[t] += 1
                        continue
                # Optional ST stress rule: Main board open >= +4.9% blocked
                if st_stress_buy_pct is not None and prev_close_raw is not None and is_main[j]:
                    pc = float(prev_close_raw[t, j])
                    pr = float(px_raw[t, j])
                    if math.isfinite(pc) and pc > 0 and (pr / pc - 1.0) >= st_stress_buy_pct:
                        total_buy_orders += 1
                        total_unfill_buy += 1
                        unfill_buy[t] += 1
                        continue

                alloc = need * scale
                px_r = float(px_raw[t, j])
                px_a = float(px_adj[t, j])
                fac_tj = float(factor[t, j]) if (np.isfinite(factor[t, j]) and factor[t, j] > 0) else 1.0
                if not (math.isfinite(px_r) and px_r > 0 and math.isfinite(px_a) and px_a > 0):
                    continue
                raw_shares = int(math.floor((alloc / px_r) / lot_size)) * lot_size
                if raw_shares < lot_size:
                    continue
                buy_qty_adj = raw_shares / fac_tj
                notional = buy_qty_adj * px_a
                total_buy_orders += 1
                fee = eff_cost.buy_cost(notional, d_int)
                if notional + fee > cash:
                    raw_shares = int(math.floor(((cash - eff_cost.min_commission_cny) / (px_r * (1.0 + eff_cost.slippage_bps / 10000.0 + eff_cost.commission_rate + 0.0001))) / lot_size)) * lot_size
                    if raw_shares < lot_size:
                        continue
                    buy_qty_adj = raw_shares / fac_tj
                    notional = buy_qty_adj * px_a
                    fee = eff_cost.buy_cost(notional, d_int)
                    if notional + fee > cash:
                        continue

                cash -= notional + fee
                qty_adj[j] += buy_qty_adj
                locked_adj[j] += buy_qty_adj
                current_holdings.add(j)
                traded_notional += notional
                day_cost += fee

        # Delisting settlement for held stocks reaching final valid trading day before end of backtest
        if delist_haircut < 1.0 and t < T - 1:
            for j in list(current_holdings):
                if last_valid_t[j] == t and qty_adj[j] > 1e-12:
                    notional = qty_adj[j] * last_known_px_adj[j] * delist_haircut
                    fee = eff_cost.sell_cost(notional, d_int)
                    cash += max(0.0, notional - fee)
                    qty_adj[j] = 0.0
                    locked_adj[j] = 0.0
                    current_holdings.discard(j)
                    day_cost += fee

        # End-of-step valuation
        held_idx = np.where(qty_adj > 1e-12)[0]
        mtm_post = float(np.sum(qty_adj[held_idx] * last_known_px_adj[held_idx])) if held_idx.size else 0.0
        nav[t] = cash + mtm_post
        daily_cost[t] = day_cost
        total_cost_cny += day_cost
        turnover[t] = (traded_notional / equity_pre) if equity_pre > 0 else 0.0
        n_held[t] = int(held_idx.size)
        cash_ratio[t] = (cash / nav[t]) if nav[t] > 0 else 1.0
        last_universe_t = universe_mask[t]

    metrics = compute_portfolio_metrics(nav, bench_ret, turnover, total_cost_cny)
    metrics["unfill_buy_rate"] = float(total_unfill_buy / max(total_buy_orders, 1))
    metrics["unfill_sell_rate"] = float(total_unfill_sell / max(total_sell_orders, 1))
    metrics["buy_orders"] = float(total_buy_orders)
    metrics["sell_orders"] = float(total_sell_orders)

    return {
        "dates": dates,
        "nav": nav,
        "bench_ret": bench_ret,
        "turnover": turnover,
        "daily_cost": daily_cost,
        "n_held": n_held,
        "unfill_buy": unfill_buy,
        "unfill_sell": unfill_sell,
        "cash_ratio": cash_ratio,
        "metrics": metrics,
        "final_holdings_count": int(np.sum(qty_adj > 1e-12)),
    }

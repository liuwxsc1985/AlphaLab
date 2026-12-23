"""Numba @njit accelerated staggered multi-tranche A-share portfolio simulator.

Replaces Python dict/loop overhead with flat contiguous NumPy arrays compiled to native machine code.
Enforces identical anti-leakage rules:
  - Strict T+1 open execution (signal at t-1 close)
  - Integer-cent limit-up / limit-down blocking
  - Suspension lock (unsellable positions remain held and absorb return)
  - Historical tiered A-share stamp duty (2023-08-28) & transfer fee (2022-04-29)
  - Optional SW1 industry cap (max `sw1_cap` stocks per industry per tranche)
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np

try:
    from numba import njit
    HAS_NUMBA = True
except Exception:
    HAS_NUMBA = False

    def njit(*args, **kwargs):  # type: ignore
        def _wrap(fn):
            return fn
        return _wrap


@njit(cache=True, nogil=True)
def _to_cents_scalar(x: float) -> int:
    if not np.isfinite(x) or x <= 0.0:
        return -1
    return int(math.floor(x * 100.0 + 0.5))


@njit(cache=True, nogil=True)
def _stamp_duty_scalar(date_int: int) -> float:
    return 0.0005 if date_int >= 20230828 else 0.0010


@njit(cache=True, nogil=True)
def _transfer_fee_scalar(date_int: int) -> float:
    return 0.00001 if date_int >= 20220429 else 0.00002


@njit(cache=True, nogil=True)
def simulate_staggered_numba(
    date_ints: np.ndarray,      # (T,) int32
    open_adj: np.ndarray,       # (T, N) float32
    open_raw: np.ndarray,       # (T, N) float32
    up_limit: np.ndarray,       # (T, N) float32
    down_limit: np.ndarray,     # (T, N) float32
    is_suspended: np.ndarray,   # (T, N) bool
    scores: np.ndarray,         # (T, N) float32
    eligible: np.ndarray,       # (T, N) bool
    ind_codes: np.ndarray,      # (N,) int32 (0..n_inds-1)
    n_inds: int,
    start_idx: int,
    end_idx: int,
    k: int,
    sw1_cap: int,               # <= 0 disables industry cap
    n_tranches: int,
    step_days: int,
    phase_offset: int,
    slippage_bps: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compiled core loop returning (daily_ret[T_len], nav[T_len])."""
    N = open_adj.shape[1]
    T_len = end_idx - start_idx

    # Flat contiguous state: tranche weights (n_tranches, N) + cash + nav
    tr_w = np.zeros((n_tranches, N), dtype=np.float64)
    tr_cash = np.ones(n_tranches, dtype=np.float64)
    tr_nav = np.full(n_tranches, 1.0 / n_tranches, dtype=np.float64)
    prev_open = np.full(N, np.nan, dtype=np.float64)

    nav = np.ones(T_len, dtype=np.float64)
    ret = np.zeros(T_len, dtype=np.float64)

    # Pre-allocated scratch buffers (zero heap allocations inside daily loop)
    elig_idx = np.empty(N, dtype=np.int32)
    elig_sc = np.empty(N, dtype=np.float64)
    in_target = np.zeros(N, dtype=np.bool_)
    target_buf = np.empty(k, dtype=np.int32)
    buyable_buf = np.empty(k, dtype=np.int32)
    ind_cnt = np.zeros(max(n_inds, 1), dtype=np.int32)

    rebal_cnt = 0

    for s_i in range(T_len):
        t = start_idx + s_i

        # 1. Mark-to-market at today's open (t) from yesterday's open (t-1)
        if s_i > 0:
            tot_prev = 0.0
            for m in range(n_tranches):
                tot_prev += tr_nav[m]

            cur_tot = 0.0
            for m in range(n_tranches):
                gross = tr_cash[m]
                for j in range(N):
                    w = tr_w[m, j]
                    if w > 0.0:
                        p0 = prev_open[j]
                        if (not is_suspended[t, j]) and np.isfinite(open_adj[t, j]) and open_adj[t, j] > 0.0:
                            p1 = float(open_adj[t, j])
                        else:
                            p1 = p0
                        if np.isfinite(p0) and p0 > 0.0 and np.isfinite(p1):
                            val = w * (p1 / p0)
                        else:
                            val = w
                        tr_w[m, j] = val
                        gross += val
                if gross > 0.0:
                    inv_g = 1.0 / gross
                    for j in range(N):
                        if tr_w[m, j] > 0.0:
                            tr_w[m, j] *= inv_g
                    tr_cash[m] *= inv_g
                    tr_nav[m] *= gross
                else:
                    for j in range(N):
                        tr_w[m, j] = 0.0
                    tr_cash[m] = 1.0
                    tr_nav[m] = 0.0
                cur_tot += tr_nav[m]

            nav[s_i] = cur_tot
            ret[s_i] = (cur_tot / tot_prev - 1.0) if tot_prev > 0.0 else 0.0

        # Update last valid open price
        for j in range(N):
            if (not is_suspended[t, j]) and np.isfinite(open_adj[t, j]) and open_adj[t, j] > 0.0:
                prev_open[j] = float(open_adj[t, j])

        # 2. Scheduled tranche rebalance at T+1 open (signal at t-1 close)
        if t > 0 and ((t - phase_offset) % step_days == 0):
            m = rebal_cnt % n_tranches
            rebal_cnt += 1
            sig_t = t - 1

            # Gather eligible finite scores
            n_el = 0
            for j in range(N):
                if eligible[sig_t, j] and np.isfinite(scores[sig_t, j]):
                    elig_idx[n_el] = j
                    elig_sc[n_el] = -float(scores[sig_t, j])  # negate for descending argsort
                    n_el += 1

            # Sort descending (mergesort preserves deterministic tie-breaking by symbol index)
            n_tgt = 0
            if n_el > 0:
                order = np.argsort(elig_sc[:n_el], kind="mergesort")
                for ic in range(max(n_inds, 1)):
                    ind_cnt[ic] = 0
                for p in range(n_el):
                    j = elig_idx[order[p]]
                    if sw1_cap > 0:
                        ic = ind_codes[j]
                        if ic >= 0 and ind_cnt[ic] >= sw1_cap:
                            continue
                        if ic >= 0:
                            ind_cnt[ic] += 1
                    target_buf[n_tgt] = j
                    n_tgt += 1
                    if n_tgt >= k:
                        break

            # Mark target membership
            for j in range(N):
                in_target[j] = False
            for p in range(n_tgt):
                in_target[target_buf[p]] = True

            dint = int(date_ints[t])
            buy_rate = 0.00025 + _transfer_fee_scalar(dint) + slippage_bps / 10000.0
            sell_rate = 0.00025 + _stamp_duty_scalar(dint) + _transfer_fee_scalar(dint) + slippage_bps / 10000.0

            cash = tr_cash[m]

            # Sell holdings not in target_set
            for j in range(N):
                w = tr_w[m, j]
                if w > 0.0 and (not in_target[j]):
                    can_sell = True
                    if is_suspended[t, j] or (not np.isfinite(open_adj[t, j])) or open_adj[t, j] <= 0.0:
                        can_sell = False
                    else:
                        oc = _to_cents_scalar(float(open_raw[t, j]))
                        dc = _to_cents_scalar(float(down_limit[t, j]))
                        if dc > 0 and oc <= dc:
                            can_sell = False
                    if can_sell:
                        tr_w[m, j] = 0.0
                        cash += w * (1.0 - sell_rate)

            # Buy missing targets equally with available cash
            if cash > 1e-6 and n_tgt > 0:
                n_buy = 0
                for p in range(n_tgt):
                    j = target_buf[p]
                    if tr_w[m, j] <= 0.0:
                        can_buy = True
                        if is_suspended[t, j] or (not np.isfinite(open_adj[t, j])) or open_adj[t, j] <= 0.0:
                            can_buy = False
                        else:
                            oc = _to_cents_scalar(float(open_raw[t, j]))
                            uc = _to_cents_scalar(float(up_limit[t, j]))
                            if uc > 0 and oc >= uc:
                                can_buy = False
                        if can_buy:
                            buyable_buf[n_buy] = j
                            n_buy += 1
                if n_buy > 0:
                    alloc = cash / n_buy
                    net_w = alloc / (1.0 + buy_rate)
                    for p in range(n_buy):
                        tr_w[m, buyable_buf[p]] = net_w
                    cash = 0.0

            # Renormalize tranche after transaction costs
            tot_tr = cash
            for j in range(N):
                tot_tr += tr_w[m, j]
            if tot_tr > 0.0:
                inv_t = 1.0 / tot_tr
                for j in range(N):
                    if tr_w[m, j] > 0.0:
                        tr_w[m, j] *= inv_t
                tr_cash[m] = max(0.0, cash * inv_t)
                tr_nav[m] *= tot_tr

            new_tot = 0.0
            for mm in range(n_tranches):
                new_tot += tr_nav[mm]
            if s_i > 0 and nav[s_i - 1] > 0.0:
                ret[s_i] = new_tot / nav[s_i - 1] - 1.0
            nav[s_i] = new_tot

    return ret, nav


@njit(cache=True, nogil=True)
def simulate_staggered_numba_full(
    date_ints: np.ndarray,      # (T,) int32
    open_adj: np.ndarray,       # (T, N) float32
    open_raw: np.ndarray,       # (T, N) float32
    up_limit: np.ndarray,       # (T, N) float32
    down_limit: np.ndarray,     # (T, N) float32
    is_suspended: np.ndarray,   # (T, N) bool
    scores: np.ndarray,         # (T, N) float32
    eligible: np.ndarray,       # (T, N) bool
    ind_codes: np.ndarray,      # (N,) int32
    n_inds: int,
    start_idx: int,
    end_idx: int,
    k: int,
    sw1_cap: int,               # <= 0 disables industry cap
    n_tranches: int,
    step_days: int,
    phase_offset: int,
    slippage_bps: float,
    hold_buf: int = 0,          # <= k disables buffer; > k keeps tranche holdings inside top hold_buf
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Full compiled simulator returning (daily_ret, nav, daily_oneway_to, holdings_packed[T_len, k])."""
    N = open_adj.shape[1]
    T_len = end_idx - start_idx

    tr_w = np.zeros((n_tranches, N), dtype=np.float64)
    tr_cash = np.ones(n_tranches, dtype=np.float64)
    tr_nav = np.full(n_tranches, 1.0 / n_tranches, dtype=np.float64)
    prev_open = np.full(N, np.nan, dtype=np.float64)

    nav = np.ones(T_len, dtype=np.float64)
    ret = np.zeros(T_len, dtype=np.float64)
    daily_to = np.zeros(T_len, dtype=np.float64)
    holdings_packed = np.full((T_len, k), -1, dtype=np.int32)

    elig_idx = np.empty(N, dtype=np.int32)
    elig_sc = np.empty(N, dtype=np.float64)
    in_target = np.zeros(N, dtype=np.bool_)
    target_buf = np.empty(k, dtype=np.int32)
    buyable_buf = np.empty(k, dtype=np.int32)
    ind_cnt = np.zeros(max(n_inds, 1), dtype=np.int32)
    agg_w = np.zeros(N, dtype=np.float64)
    nz_idx = np.empty(N, dtype=np.int32)
    nz_val = np.empty(N, dtype=np.float64)

    rebal_cnt = 0

    for s_i in range(T_len):
        t = start_idx + s_i

        # 1. Mark-to-market open-to-open
        if s_i > 0:
            tot_prev = 0.0
            for m in range(n_tranches):
                tot_prev += tr_nav[m]
            cur_tot = 0.0
            for m in range(n_tranches):
                gross = tr_cash[m]
                for j in range(N):
                    w = tr_w[m, j]
                    if w > 0.0:
                        p0 = prev_open[j]
                        if (not is_suspended[t, j]) and np.isfinite(open_adj[t, j]) and open_adj[t, j] > 0.0:
                            p1 = float(open_adj[t, j])
                        else:
                            p1 = p0
                        if np.isfinite(p0) and p0 > 0.0 and np.isfinite(p1):
                            val = w * (p1 / p0)
                        else:
                            val = w
                        tr_w[m, j] = val
                        gross += val
                if gross > 0.0:
                    inv_g = 1.0 / gross
                    for j in range(N):
                        if tr_w[m, j] > 0.0:
                            tr_w[m, j] *= inv_g
                    tr_cash[m] *= inv_g
                    tr_nav[m] *= gross
                else:
                    for j in range(N):
                        tr_w[m, j] = 0.0
                    tr_cash[m] = 1.0
                    tr_nav[m] = 0.0
                cur_tot += tr_nav[m]
            nav[s_i] = cur_tot
            if tot_prev > 0.0:
                ret[s_i] = cur_tot / tot_prev - 1.0

        for j in range(N):
            if (not is_suspended[t, j]) and np.isfinite(open_adj[t, j]) and open_adj[t, j] > 0.0:
                prev_open[j] = float(open_adj[t, j])

        # 2. Scheduled rebalance for tranche m
        if t > 0 and ((t - phase_offset) % step_days == 0):
            m = rebal_cnt % n_tranches
            rebal_cnt += 1
            sig_t = t - 1

            n_el = 0
            for j in range(N):
                if eligible[sig_t, j] and np.isfinite(scores[sig_t, j]):
                    elig_idx[n_el] = j
                    elig_sc[n_el] = -float(scores[sig_t, j])
                    n_el += 1

            n_tgt = 0
            if n_el > 0:
                order = np.argsort(elig_sc[:n_el], kind="mergesort")
                for ic in range(max(n_inds, 1)):
                    ind_cnt[ic] = 0

                if hold_buf > k:
                    lim = hold_buf if hold_buf < n_el else n_el
                    for p in range(lim):
                        j = elig_idx[order[p]]
                        if tr_w[m, j] > 0.0:
                            if sw1_cap > 0:
                                ic = ind_codes[j]
                                if ic >= 0 and ind_cnt[ic] >= sw1_cap:
                                    continue
                                if ic >= 0:
                                    ind_cnt[ic] += 1
                            target_buf[n_tgt] = j
                            in_target[j] = True
                            n_tgt += 1
                            if n_tgt >= k:
                                break

                if n_tgt < k:
                    for p in range(n_el):
                        j = elig_idx[order[p]]
                        if in_target[j]:
                            continue
                        if sw1_cap > 0:
                            ic = ind_codes[j]
                            if ic >= 0 and ind_cnt[ic] >= sw1_cap:
                                continue
                            if ic >= 0:
                                ind_cnt[ic] += 1
                        target_buf[n_tgt] = j
                        in_target[j] = True
                        n_tgt += 1
                        if n_tgt >= k:
                            break

            dint = int(date_ints[t])
            buy_rate = 0.00025 + _transfer_fee_scalar(dint) + slippage_bps / 10000.0
            sell_rate = 0.00025 + _stamp_duty_scalar(dint) + _transfer_fee_scalar(dint) + slippage_bps / 10000.0

            tot_nav_before = 0.0
            for mm in range(n_tranches):
                tot_nav_before += tr_nav[mm]
            tr_nav_before = tr_nav[m]

            cash = tr_cash[m]
            sold_frac = 0.0
            for j in range(N):
                w = tr_w[m, j]
                if w > 0.0 and (not in_target[j]):
                    can_sell = True
                    if is_suspended[t, j] or (not np.isfinite(open_adj[t, j])) or open_adj[t, j] <= 0.0:
                        can_sell = False
                    else:
                        oc = _to_cents_scalar(float(open_raw[t, j]))
                        dc = _to_cents_scalar(float(down_limit[t, j]))
                        if dc > 0 and oc <= dc:
                            can_sell = False
                    if can_sell:
                        tr_w[m, j] = 0.0
                        cash += w * (1.0 - sell_rate)
                        sold_frac += w

            if cash > 1e-6 and n_tgt > 0:
                n_buy = 0
                for p in range(n_tgt):
                    j = target_buf[p]
                    if tr_w[m, j] <= 0.0:
                        can_buy = True
                        if is_suspended[t, j] or (not np.isfinite(open_adj[t, j])) or open_adj[t, j] <= 0.0:
                            can_buy = False
                        else:
                            oc = _to_cents_scalar(float(open_raw[t, j]))
                            uc = _to_cents_scalar(float(up_limit[t, j]))
                            if uc > 0 and oc >= uc:
                                can_buy = False
                        if can_buy:
                            buyable_buf[n_buy] = j
                            n_buy += 1
                if n_buy > 0:
                    alloc = cash / float(n_buy)
                    net_w = alloc / (1.0 + buy_rate)
                    for p in range(n_buy):
                        tr_w[m, buyable_buf[p]] = net_w
                    cash = 0.0

            for p in range(n_tgt):
                in_target[target_buf[p]] = False

            tot_tr = cash
            for j in range(N):
                tot_tr += tr_w[m, j]
            if tot_tr > 0.0:
                inv_t = 1.0 / tot_tr
                for j in range(N):
                    if tr_w[m, j] > 0.0:
                        tr_w[m, j] *= inv_t
                tr_cash[m] = max(0.0, cash * inv_t)
                tr_nav[m] *= tot_tr

            if tot_nav_before > 0.0:
                daily_to[s_i] += (sold_frac * tr_nav_before) / tot_nav_before

            new_tot = 0.0
            for mm in range(n_tranches):
                new_tot += tr_nav[mm]
            if s_i > 0 and nav[s_i - 1] > 0.0:
                ret[s_i] = new_tot / nav[s_i - 1] - 1.0
            nav[s_i] = new_tot

        # 3. Record top-k aggregated holdings snapshot for D3 overlap / portfolio hash
        n_nz = 0
        for j in range(N):
            wsum = 0.0
            for mm in range(n_tranches):
                w = tr_w[mm, j]
                if w > 0.0:
                    wsum += w * tr_nav[mm]
            if wsum > 0.0:
                agg_w[j] = wsum
                nz_idx[n_nz] = j
                nz_val[n_nz] = -wsum
                n_nz += 1
        if n_nz > 0:
            ord_h = np.argsort(nz_val[:n_nz], kind="mergesort")
            lim_h = k if n_nz >= k else n_nz
            for p in range(lim_h):
                holdings_packed[s_i, p] = nz_idx[ord_h[p]]
            for p in range(n_nz):
                agg_w[nz_idx[p]] = 0.0

    return ret, nav, daily_to, holdings_packed

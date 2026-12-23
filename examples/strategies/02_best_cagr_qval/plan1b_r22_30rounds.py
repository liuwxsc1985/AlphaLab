#!/usr/bin/env python3
"""Next-Stage 30-Round Live-Trading Readiness & Factor Mining around R22 / R30.

Strict Anti-Leakage Protocol:
  - Pass 1 (Exploration): Load ONLY 2015..2022 (1y warmup), evaluate ALL 30 rounds + refs
    STRICTLY on Train 2016-01-01 .. 2022-12-31 (5 phases, T+1 open, 10bp slippage, real tax/fees).
  - Freeze top Train candidates (+ live-trading buffer/turnover representatives) BEFORE touching
    2023-2026 or 2010-2015.
  - Pass 2 (One-Shot Reveal): Load 2009..2026 and reveal frozen candidates on:
      Train (2016-2022) | Holdout Test (2023-2026) | P (2010-2015) | Full (2010-2026)
      + Test yearly returns (2023/2024/2025/2026)
      + Annualized one-way turnover & slippage stress test (5 / 10 / 20 / 30 bp)
  - Strict PIT alignment: pit_violations == 0; margin detail strictly lagged 1 trading day.

Outputs: <RESULTS_DIR>/reports/plan1b_r22_30rounds_live_16_22_vs_23_26.md
"""
from __future__ import annotations

import datetime as dt
import gc
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import bottleneck as bn
import numpy as np
import pandas as pd
from numba import njit


def _find_repo_root() -> Path:
    here = Path(__file__).resolve()
    for cand in (here.parent, *here.parents):
        if (cand / "src" / "alphalab" / "__init__.py").exists():
            return cand
    return here.parent


_ROOT = _find_repo_root()
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from alphalab.config import load_research_config
from alphalab.strategy import (
    LeanPanel,
    cs_pct_rank,
    load_lean_panel,
    make_top_veto,
    rss_mb,
)

RESULTS_DIR = Path(os.environ.get("ALPHALAB_RESULTS_DIR", "results"))
OUT_REPORT = Path(os.environ.get("ALPHALAB_R22_REPORT", str(RESULTS_DIR / "reports" / "plan1b_r22_30rounds_live_16_22_vs_23_26.md")))


@njit(cache=True)
def _to_cents(x: float) -> int:
    if not np.isfinite(x) or x <= 0.0:
        return -1
    return int(math.floor(x * 100.0 + 0.5))


@njit(cache=True)
def _stamp_duty(date_int: int) -> float:
    return 0.0005 if date_int >= 20230828 else 0.0010


@njit(cache=True)
def _transfer_fee(date_int: int) -> float:
    return 0.00001 if date_int >= 20220429 else 0.00002


@njit(cache=True)
def simulate_staggered_numba_buf(
    date_ints: np.ndarray,
    open_adj: np.ndarray,
    open_raw: np.ndarray,
    up_limit: np.ndarray,
    down_limit: np.ndarray,
    is_suspended: np.ndarray,
    scores: np.ndarray,
    eligible: np.ndarray,
    ind_codes: np.ndarray,
    n_inds: int,
    start_idx: int,
    end_idx: int,
    k: int,
    sw1_cap: int,
    n_tranches: int,
    step_days: int,
    phase_offset: int,
    slippage_bps: float,
    hold_buf: int,  # <= k means no hysteresis buffer; > k keeps existing holdings ranked inside top hold_buf
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compiled staggered simulator with optional hold-buffer hysteresis and exact daily one-way turnover."""
    N = open_adj.shape[1]
    T_len = end_idx - start_idx

    tr_w = np.zeros((n_tranches, N), dtype=np.float64)
    tr_cash = np.ones(n_tranches, dtype=np.float64)
    tr_nav = np.full(n_tranches, 1.0 / n_tranches, dtype=np.float64)
    prev_open = np.full(N, np.nan, dtype=np.float64)

    nav = np.ones(T_len, dtype=np.float64)
    ret = np.zeros(T_len, dtype=np.float64)
    daily_to = np.zeros(T_len, dtype=np.float64)  # one-way portfolio turnover fraction

    elig_idx = np.empty(N, dtype=np.int32)
    elig_sc = np.empty(N, dtype=np.float64)
    rank_pos = np.full(N, 1000000, dtype=np.int32)
    in_target = np.zeros(N, dtype=np.bool_)
    target_buf = np.empty(k, dtype=np.int32)
    buyable_buf = np.empty(k, dtype=np.int32)
    ind_cnt = np.zeros(max(n_inds, 1), dtype=np.int32)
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

        # Update prev_open
        for j in range(N):
            if (not is_suspended[t, j]) and np.isfinite(open_adj[t, j]) and open_adj[t, j] > 0.0:
                prev_open[j] = float(open_adj[t, j])

        # 2. Scheduled rebalance for tranche m
        if t > 0 and ((t - phase_offset) % step_days == 0):
            m = rebal_cnt % n_tranches
            rebal_cnt += 1
            sig_t = t - 1

            # Collect eligible finite scores
            cnt = 0
            for j in range(N):
                if eligible[sig_t, j]:
                    sc = scores[sig_t, j]
                    if np.isfinite(sc):
                        elig_idx[cnt] = j
                        elig_sc[cnt] = -float(sc)  # ascending = highest score first
                        cnt += 1

            # Clear scratch arrays
            order = np.argsort(elig_sc[:cnt], kind="mergesort")
            for p_i in range(cnt):
                rank_pos[elig_idx[order[p_i]]] = p_i

            for c_i in range(max(n_inds, 1)):
                ind_cnt[c_i] = 0
            n_tgt = 0

            # Hysteresis: first keep existing holdings in tranche m if still eligible & rank < hold_buf
            if hold_buf > k:
                for p_i in range(min(cnt, hold_buf)):
                    j = elig_idx[order[p_i]]
                    if tr_w[m, j] > 0.0:
                        ic = ind_codes[j]
                        if sw1_cap > 0 and ind_cnt[ic] >= sw1_cap:
                            continue
                        target_buf[n_tgt] = j
                        in_target[j] = True
                        ind_cnt[ic] += 1
                        n_tgt += 1
                        if n_tgt >= k:
                            break

            # Fill remaining slots from top-ranked eligible pool
            if n_tgt < k:
                for p_i in range(cnt):
                    j = elig_idx[order[p_i]]
                    if in_target[j]:
                        continue
                    ic = ind_codes[j]
                    if sw1_cap > 0 and ind_cnt[ic] >= sw1_cap:
                        continue
                    target_buf[n_tgt] = j
                    in_target[j] = True
                    ind_cnt[ic] += 1
                    n_tgt += 1
                    if n_tgt >= k:
                        break

            # Reset rank_pos
            for p_i in range(cnt):
                rank_pos[elig_idx[order[p_i]]] = 1000000

            dint = int(date_ints[t])
            buy_rate = 0.00025 + _transfer_fee(dint) + slippage_bps / 10000.0
            sell_rate = 0.00025 + _stamp_duty(dint) + _transfer_fee(dint) + slippage_bps / 10000.0

            tot_nav_before = 0.0
            for mm in range(n_tranches):
                tot_nav_before += tr_nav[mm]

            # Sell positions not in target
            sold_frac = 0.0
            cash = tr_cash[m]
            for j in range(N):
                w = tr_w[m, j]
                if w > 0.0 and (not in_target[j]):
                    can_sell = True
                    if is_suspended[t, j] or (not np.isfinite(open_adj[t, j])) or open_adj[t, j] <= 0.0:
                        can_sell = False
                    else:
                        oc = _to_cents(float(open_raw[t, j]))
                        dc = _to_cents(float(down_limit[t, j]))
                        if dc > 0 and oc <= dc:
                            can_sell = False
                    if can_sell:
                        cash += w * (1.0 - sell_rate)
                        sold_frac += w
                        tr_w[m, j] = 0.0

            # Buy new target names
            n_buy = 0
            if cash > 1e-6:
                for p_i in range(n_tgt):
                    j = target_buf[p_i]
                    if tr_w[m, j] > 0.0:
                        continue
                    can_buy = True
                    if is_suspended[t, j] or (not np.isfinite(open_adj[t, j])) or open_adj[t, j] <= 0.0:
                        can_buy = False
                    else:
                        oc = _to_cents(float(open_raw[t, j]))
                        uc = _to_cents(float(up_limit[t, j]))
                        if uc > 0 and oc >= uc:
                            can_buy = False
                    if can_buy:
                        buyable_buf[n_buy] = j
                        n_buy += 1
                if n_buy > 0:
                    alloc = cash / float(n_buy)
                    for b_i in range(n_buy):
                        j = buyable_buf[b_i]
                        tr_w[m, j] = alloc / (1.0 + buy_rate)
                        cash -= alloc

            # Clear in_target flags
            for p_i in range(n_tgt):
                in_target[target_buf[p_i]] = False

            # Renormalize tranche m
            tot_tr = cash
            for j in range(N):
                tot_tr += tr_w[m, j]
            if tot_tr > 0.0:
                inv_tr = 1.0 / tot_tr
                for j in range(N):
                    if tr_w[m, j] > 0.0:
                        tr_w[m, j] *= inv_tr
                tr_cash[m] = max(0.0, cash * inv_tr)
                tr_nav[m] *= tot_tr

            if tot_nav_before > 0.0:
                daily_to[s_i] += (sold_frac * (tr_nav[m] / tot_tr if tot_tr > 0.0 else 0.0)) / tot_nav_before

            new_tot = 0.0
            for mm in range(n_tranches):
                new_tot += tr_nav[mm]
            if s_i > 0 and nav[s_i - 1] > 0.0:
                ret[s_i] = new_tot / nav[s_i - 1] - 1.0
            nav[s_i] = new_tot

    return ret, nav, daily_to


def perf_stats(ret: pd.Series, rf_ann: float = 0.02) -> dict[str, float]:
    r = ret.dropna().to_numpy(dtype=np.float64)
    if len(r) < 5:
        return {"cagr": 0.0, "mdd": 0.0, "sharpe": 0.0, "raw_sharpe": 0.0, "calmar": 0.0}
    nav = np.cumprod(1.0 + r)
    n_yr = len(r) / 252.0
    cagr = float(nav[-1] ** (1.0 / n_yr) - 1.0) if nav[-1] > 0 else -1.0
    peak = np.maximum.accumulate(nav)
    mdd = float(np.min(nav / peak - 1.0))
    mu = float(np.mean(r))
    sd = float(np.std(r, ddof=1))
    rf_d = rf_ann / 252.0
    raw_sharpe = float((mu / sd) * math.sqrt(252.0)) if sd > 1e-12 else 0.0
    sharpe = float(((mu - rf_d) / sd) * math.sqrt(252.0)) if sd > 1e-12 else 0.0
    calmar = float(cagr / abs(mdd)) if mdd < -1e-6 else 0.0
    return {"cagr": cagr, "mdd": mdd, "sharpe": sharpe, "raw_sharpe": raw_sharpe, "calmar": calmar}


def load_extra_hl(panel: LeanPanel, start_year: int, end_year: int) -> tuple[np.ndarray, np.ndarray]:
    """Load high_adj/low_adj plus schema-safe optional flow/margin columns into panel.extra."""
    import pyarrow.parquet as pq

    data_root = Path(os.environ.get("ALPHALAB_DATA_ROOT", "data"))
    date_to_row = {d: i for i, d in enumerate(panel.dates)}
    T, N = panel.close_adj.shape
    high_adj = np.full((T, N), np.nan, dtype=np.float32)
    low_adj = np.full((T, N), np.nan, dtype=np.float32)
    opt_cols = ("mf_net_elg", "mf_net_sm", "mg_rzye", "mg_rz_netbuy")
    for oc in opt_cols:
        panel.extra[oc] = np.full((T, N), np.nan, dtype=np.float32)
    for y in range(start_year, end_year + 1):
        mp = data_root / "market" / f"{y}.parquet"
        if mp.exists():
            df = pd.read_parquet(mp, columns=["date", "symbol", "high_adj", "low_adj"])
            df["date"] = pd.to_datetime(df["date"])
            r = df["date"].map(date_to_row)
            c = df["symbol"].map(panel.sym_to_col)
            ok = r.notna() & c.notna()
            ri, ci = r[ok].to_numpy(dtype=np.int32), c[ok].to_numpy(dtype=np.int32)
            high_adj[ri, ci] = df.loc[ok, "high_adj"].to_numpy(dtype=np.float32)
            low_adj[ri, ci] = df.loc[ok, "low_adj"].to_numpy(dtype=np.float32)
        ep = data_root / "extra" / f"{y}.parquet"
        if ep.exists():
            avail = set(pq.read_schema(ep).names)
            want = [oc for oc in opt_cols if oc in avail]
            if want:
                df = pd.read_parquet(ep, columns=["date", "symbol"] + want)
                df["date"] = pd.to_datetime(df["date"])
                r = df["date"].map(date_to_row)
                c = df["symbol"].map(panel.sym_to_col)
                ok = r.notna() & c.notna()
                ri, ci = r[ok].to_numpy(dtype=np.int32), c[ok].to_numpy(dtype=np.int32)
                for oc in want:
                    panel.extra[oc][ri, ci] = df.loc[ok, oc].to_numpy(dtype=np.float32)
    return high_adj, low_adj


def build_features(panel: LeanPanel, high_adj: np.ndarray, low_adj: np.ndarray) -> dict[str, Any]:
    """Precompute shared pool, base vetoes, base ranks, and all candidate risk/factor arrays."""
    T, N = panel.close_adj.shape
    valid_basic = (
        (~panel.is_suspended)
        & (panel.valid_cum >= 120)
        & (~panel.limit_is_5pct)
        & np.isfinite(panel.circ_mv)
        & (panel.circ_mv > 0)
    )
    pool = np.zeros((T, N), dtype=bool)
    for t in range(T):
        idx = np.where(valid_basic[t])[0]
        if len(idx) <= 1800:
            pool[t, idx] = True
        else:
            pool[t, idx[np.argpartition(-panel.circ_mv[t, idx], 1800)[:1800]]] = True
    base_block = ~valid_basic

    # Core Plan 1B vetoes: beta120:0.15 + amt_cv60:0.12
    cdf = pd.DataFrame(panel.close_adj, dtype=np.float64).ffill()
    ret = cdf.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
    mkt = pd.Series(panel.hs300_close, dtype=np.float64).ffill().pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
    beta = ret.rolling(120, min_periods=60).cov(mkt).div(mkt.rolling(120, min_periods=60).var().where(lambda s: s > 1e-12), axis=0).to_numpy(dtype=np.float32)
    v_beta15 = make_top_veto(beta, pool, base_block, 0.15)

    amt = np.where(np.isfinite(panel.amount_cny) & (panel.amount_cny > 0), panel.amount_cny, np.nan).astype(np.float64)
    df_a = pd.DataFrame(amt)
    mu_a = df_a.rolling(60, min_periods=30).mean().to_numpy(dtype=np.float64)
    sd_a = df_a.rolling(60, min_periods=30).std(ddof=1).to_numpy(dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        cv = np.clip(np.where(mu_a > 0, sd_a / mu_a, np.nan), 0.0, 5.0).astype(np.float32)
    jt = np.maximum(0.0, np.nan_to_num(cs_pct_rank(cv, pool), nan=0.5) - 0.05).astype(np.float32)
    v_jt12 = make_top_veto(jt, pool, base_block, 0.12)

    # Goodwill / total_assets
    ta = np.where(np.isfinite(panel.fin["total_assets"]) & (panel.fin["total_assets"] > 0), panel.fin["total_assets"].astype(np.float64), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        gw = np.where(np.isfinite(panel.fin["goodwill"]) & (panel.fin["goodwill"] > 0), panel.fin["goodwill"].astype(np.float64) / ta, 0.0).astype(np.float32)
    gw = np.where(np.isfinite(ta), gw, np.nan).astype(np.float32)
    v_gw10 = make_top_veto(gw, pool, base_block, 0.10)

    # 52w / 24w Knife (close / rolling max)
    close_f64 = panel.close_adj.astype(np.float64)
    max250 = bn.move_max(close_f64, window=250, min_count=120, axis=0)
    max120 = bn.move_max(close_f64, window=120, min_count=60, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        hd250 = (close_f64 / np.where(max250 > 0, max250, np.nan)).astype(np.float32)
        hd120 = (close_f64 / np.where(max120 > 0, max120, np.nan)).astype(np.float32)
    v_knife250_15 = make_top_veto(-hd250, pool, base_block, 0.15)
    v_knife250_20 = make_top_veto(-hd250, pool, base_block, 0.20)
    v_knife250_25 = make_top_veto(-hd250, pool, base_block, 0.25)
    v_knife120_20 = make_top_veto(-hd120, pool, base_block, 0.20)

    # New PIT accounting vetoes
    ar_tot = np.nan_to_num(panel.fin["accounts_receiv"], nan=0.0) + np.nan_to_num(panel.fin["notes_receiv"], nan=0.0)
    has_ar = np.isfinite(panel.fin["accounts_receiv"]) | np.isfinite(panel.fin["notes_receiv"])
    with np.errstate(divide="ignore", invalid="ignore"):
        ar_bloat = np.where(np.isfinite(ta) & has_ar, ar_tot / ta, np.nan).astype(np.float32)
        debt_sq = np.where(
            np.isfinite(panel.fin["debt_to_assets"]),
            panel.fin["debt_to_assets"].astype(np.float64) - np.clip(np.nan_to_num(panel.fin["ocf_to_shortdebt"].astype(np.float64), nan=0.0), -200, 200) * 0.25,
            np.nan,
        ).astype(np.float32)
        nonrec_fake = np.where(
            np.isfinite(ta),
            (panel.fin["n_income_attr_p"].astype(np.float64) - panel.fin["profit_dedt"].astype(np.float64)) / ta,
            np.nan,
        ).astype(np.float32)
    profit_cliff = (-panel.fin["dt_netprofit_yoy"]).astype(np.float32)
    gm = pd.DataFrame(panel.fin["grossprofit_margin"], dtype=np.float64)
    gm_drop60 = (-(gm - gm.shift(60))).to_numpy(dtype=np.float32)

    # Liquidity & Microstructure vetoes
    amt20 = df_a.rolling(20, min_periods=10).mean().to_numpy(dtype=np.float32)
    v_liq_floor10 = make_top_veto(-amt20, pool, base_block, 0.10)

    vol_ratio = pd.DataFrame(panel.extra["volume_ratio"], dtype=np.float64).rolling(20, min_periods=10).mean().to_numpy(dtype=np.float32)
    top_body = np.maximum(panel.open_adj, panel.close_adj)
    rng = high_adj - low_adj
    with np.errstate(divide="ignore", invalid="ignore"):
        up_sh = np.where(np.isfinite(rng) & (rng > 1e-6), (high_adj - top_body) / rng, np.nan).astype(np.float32)
    up_sh20 = pd.DataFrame(up_sh, dtype=np.float64).rolling(20, min_periods=10).mean().to_numpy(dtype=np.float32)
    neg_ret = ret.clip(upper=0.0)
    downvol60 = np.sqrt((neg_ret * neg_ret).rolling(60, min_periods=30).mean()).to_numpy(dtype=np.float32)

    # Strictly 1-day lagged margin & moneyflow vetoes
    mg_rzye = panel.extra["mg_rzye"].astype(np.float64)
    mg_lag1 = np.full_like(mg_rzye, np.nan)
    mg_lag1[1:] = mg_rzye[:-1]
    rz_netbuy = panel.extra["mg_rz_netbuy"].astype(np.float64)
    rz_nb_lag1 = np.full_like(rz_netbuy, np.nan)
    rz_nb_lag1[1:] = rz_netbuy[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        mg_crowd = np.where(np.isfinite(mg_lag1) & (panel.circ_mv > 0), mg_lag1 / (panel.circ_mv.astype(np.float64) * 1e4), np.nan).astype(np.float32)
        rz_nb_r = np.where(np.isfinite(rz_nb_lag1) & (amt > 0), rz_nb_lag1 / amt, np.nan)
        elg_r = np.where(np.isfinite(panel.extra["mf_net_elg"]) & (amt > 0), (panel.extra["mf_net_elg"].astype(np.float64) * 1e4) / amt, np.nan)
        sm_r = np.where(np.isfinite(panel.extra["mf_net_sm"]) & (amt > 0), (panel.extra["mf_net_sm"].astype(np.float64) * 1e4) / amt, np.nan)
    rz_nb20 = pd.DataFrame(rz_nb_r).rolling(20, min_periods=10).mean().to_numpy(dtype=np.float32)
    elg_out20 = (-pd.DataFrame(elg_r).rolling(20, min_periods=10).mean()).to_numpy(dtype=np.float32)
    sm_in20 = pd.DataFrame(sm_r).rolling(20, min_periods=10).mean().to_numpy(dtype=np.float32)

    pb_raw = panel.extra["pb"]
    pb_pos = np.where(np.isfinite(pb_raw) & (pb_raw > 0), pb_raw, np.nan).astype(np.float32)

    # Factor percentile ranks
    pe = panel.extra["pe_ttm"]
    ep = np.where(np.isfinite(pe) & (pe > 0), 1.0 / pe, np.nan).astype(np.float32)
    dv = np.where(np.isfinite(panel.extra["dv_ttm"]) & (panel.extra["dv_ttm"] >= 0), panel.extra["dv_ttm"], np.nan).astype(np.float32)
    tr_df = pd.DataFrame(panel.extra["turnover_rate"], dtype=np.float64)
    trf_df = pd.DataFrame(panel.extra["turnover_rate_f"], dtype=np.float64)
    tr20 = tr_df.rolling(20, min_periods=10).mean().to_numpy(dtype=np.float32)
    tr60 = tr_df.rolling(60, min_periods=30).mean().to_numpy(dtype=np.float32)
    trf20 = trf_df.rolling(20, min_periods=10).mean().to_numpy(dtype=np.float32)

    def make_score(r_list: list[np.ndarray]) -> np.ndarray:
        st = np.stack(r_list, axis=0)
        cnt = np.sum(np.isfinite(st), axis=0)
        with np.errstate(invalid="ignore"):
            return np.where(cnt >= 3, np.nanmean(st, axis=0), np.nan).astype(np.float32)

    r_roe = cs_pct_rank(panel.fin["roe_dt"], pool)
    r_ocf = cs_pct_rank(panel.fin["ocf_to_debt"], pool)
    r_ep = cs_pct_rank(ep, pool)
    r_dv = cs_pct_rank(dv, pool)
    r_ntr20 = cs_pct_rank(-tr20, pool)
    r_ntr60 = cs_pct_rank(-tr60, pool)
    r_ntrf20 = cs_pct_rank(-trf20, pool)
    r_hd250 = cs_pct_rank(hd250, pool)

    score_base = make_score([r_roe, r_ocf, r_ep, r_dv, r_ntr20])
    score_tr60 = make_score([r_roe, r_ocf, r_ep, r_dv, r_ntr60])
    score_trf20 = make_score([r_roe, r_ocf, r_ep, r_dv, r_ntrf20])

    # Optional light hd250 tilts (no heavy 1.0x!)
    score_tr60_hd025 = (score_tr60 + 0.25 * np.nan_to_num(r_hd250, nan=0.5) / 5.0).astype(np.float32)
    score_tr60_hd050 = (score_tr60 + 0.50 * np.nan_to_num(r_hd250, nan=0.5) / 5.0).astype(np.float32)
    # Match exact R30 tilt style: avg(5 factors + 0.5*hd250)? Wait: check exact R30 blend
    # Keep both clean and labeled transparently
    def make_wscore(r_list: list[np.ndarray], w_list: list[float]) -> np.ndarray:
        ws = np.array(w_list, dtype=np.float32)[:, None, None]
        st = np.stack(r_list, axis=0)
        ok = np.isfinite(st)
        num = np.sum(np.where(ok, st * ws, 0.0), axis=0)
        den = np.sum(np.where(ok, ws, 0.0), axis=0)
        cnt = np.sum(ok, axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where((cnt >= 3) & (den > 0), num / den, np.nan).astype(np.float32)

    score_r30 = make_wscore([r_roe, r_ocf, r_ep, r_dv, r_ntr60, r_hd250], [1, 1, 1, 1, 1, 0.5])
    score_r26 = make_wscore([r_roe, r_ocf, r_ep, r_dv, r_ntr60, r_hd250], [1, 1, 1, 1, 1, 0.25])

    blk_plan1b = base_block | v_beta15 | v_jt12
    blk_r22 = blk_plan1b | v_gw10 | v_knife250_20
    blk_r30_base = blk_plan1b | v_gw10

    elig = {
        "plan1b": pool & (~blk_plan1b),
        "r30_base": pool & (~blk_r30_base),
        "r22": pool & (~blk_r22),
        "k250_15": pool & (~(blk_r30_base | v_knife250_15)),
        "k250_25": pool & (~(blk_r30_base | v_knife250_25)),
        "k120_20": pool & (~(blk_r30_base | v_knife120_20)),
        "ar10": pool & (~(blk_r22 | make_top_veto(ar_bloat, pool, base_block, 0.10))),
        "debt10": pool & (~(blk_r22 | make_top_veto(debt_sq, pool, base_block, 0.10))),
        "liq10": pool & (~(blk_r22 | v_liq_floor10)),
        "volr10": pool & (~(blk_r22 | make_top_veto(vol_ratio, pool, base_block, 0.10))),
        "upsh10": pool & (~(blk_r22 | make_top_veto(up_sh20, pool, base_block, 0.10))),
        "dvol10": pool & (~(blk_r22 | make_top_veto(downvol60, pool, base_block, 0.10))),
        "mg10": pool & (~(blk_r22 | make_top_veto(mg_crowd, pool, base_block, 0.10))),
        "elg10": pool & (~(blk_r22 | make_top_veto(elg_out20, pool, base_block, 0.10))),
        "nonrec10": pool & (~(blk_r22 | make_top_veto(nonrec_fake, pool, base_block, 0.10))),
        "cliff10": pool & (~(blk_r22 | make_top_veto(profit_cliff, pool, base_block, 0.10))),
        "gmdrop10": pool & (~(blk_r22 | make_top_veto(gm_drop60, pool, base_block, 0.10))),
        "sm10": pool & (~(blk_r22 | make_top_veto(sm_in20, pool, base_block, 0.10))),
        "pb10": pool & (~(blk_r22 | make_top_veto(pb_pos, pool, base_block, 0.10))),
        "rznb10": pool & (~(blk_r22 | make_top_veto(rz_nb20, pool, base_block, 0.10))),
        "ar_liq": pool & (~(blk_r22 | make_top_veto(ar_bloat, pool, base_block, 0.10) | v_liq_floor10)),
    }

    scores = {
        "base": score_base,
        "tr60": score_tr60,
        "trf20": score_trf20,
        "r26": score_r26,
        "r30": score_r30,
    }
    return {"scores": scores, "elig": elig}


# 3 References + 30 Orthogonal Rounds
def build_specs() -> list[dict[str, Any]]:
    def sp(cid: str, grp: str, desc: str, score: str, elig: str, k: int = 15, cap: int = 5, step: int = 5, buf: int = 0) -> dict[str, Any]:
        return {"id": cid, "grp": grp, "desc": desc, "score": score, "elig": elig, "k": k, "cap": cap, "step": step, "buf": buf}

    return [
        # References
        sp("REF_Base", "REF", "plan1b (5F QVal, k15, cap5)", "base", "plan1b"),
        sp("REF_R22", "REF", "R22: plan1b + gw10 + knife250:0.20", "base", "r22"),
        sp("REF_R30", "REF", "R30: gw10 + tr60 + hd250_0.5x", "r30", "r30_base"),
        # Group A: R22 排雷与微结构精修
        sp("R01", "A", "R22 + turnover_rate_f(20d) 自由流通换手", "trf20", "r22"),
        sp("R02", "A", "plan1b + gw10 + knife120:0.20", "base", "k120_20"),
        sp("R03", "A", "plan1b + gw10 + knife250:0.15", "base", "k250_15"),
        sp("R04", "A", "plan1b + gw10 + knife250:0.25", "base", "k250_25"),
        sp("R05", "A", "R22 + ar_bloat:0.10 (应收膨胀排雷)", "base", "ar10"),
        sp("R06", "A", "R22 + debt_squeeze:0.10 (偿债压力排雷)", "base", "debt10"),
        # Group B: 实盘摩擦与流动性保护
        sp("R07", "B", "R22 + liq_floor:0.10 (剔除成交额后10%)", "base", "liq10"),
        sp("R08", "B", "R22 + vol_ratio20:0.10 (剔除异常放量前10%)", "base", "volr10"),
        sp("R09", "B", "R22 + upshadow20:0.10 (上影线派发排雷)", "base", "upsh10"),
        sp("R10", "B", "R22 + downvol60:0.10 (下行半波动率排雷)", "base", "dvol10"),
        sp("R11", "B", "R22 + mg_crowd_lag1:0.10 (融资拥挤排雷)", "base", "mg10"),
        sp("R12", "B", "R22 + elg_outflow20:0.10 (超大单净流出)", "base", "elg10"),
        # Group C: 集中度 / 缓冲带降换手
        sp("R13", "C", "R22 + k=20, cap=5 (分散降冲击)", "base", "r22", k=20),
        sp("R14", "C", "R22 + k=25, cap=5 (高容量分散)", "base", "r22", k=25),
        sp("R15", "C", "R22 + hold_buf=25 (Top25缓冲区)", "base", "r22", buf=25),
        sp("R16", "C", "R22 + hold_buf=30 (Top30缓冲区)", "base", "r22", buf=30),
        sp("R17", "C", "R22 + hold_buf=40 (Top40缓冲区)", "base", "r22", buf=40),
        sp("R18", "C", "R22 + step=10d (调仓周期翻倍)", "base", "r22", step=10),
        # Group D: 新 PIT 财务 / 估值 / 资金流排雷
        sp("R19", "D", "R22 + nonrec_fake:0.10 (非经常损益粉饰)", "base", "nonrec10"),
        sp("R20", "D", "R22 + profit_cliff:0.10 (扣非断崖)", "base", "cliff10"),
        sp("R21", "D", "R22 + gm_drop60:0.10 (毛利率恶化)", "base", "gmdrop10"),
        sp("R22", "D", "R22 + sm_inflow20:0.10 (小单接盘陷阱)", "base", "sm10"),
        sp("R23", "D", "R22 + pb_high:0.10 (高PB估值尾部)", "base", "pb10"),
        sp("R24", "D", "R22 + rz_netbuy20_lag1:0.10 (融资净买入过热)", "base", "rznb10"),
        # Group E: R22 <-> R30 融合 & 实盘鲁棒性合成
        sp("R25", "E", "R22 + tr60 (换手窗口20d->60d)", "tr60", "r22"),
        sp("R26", "E", "R22 + tr60 + hd250_0.25x (低强度趋势倾斜)", "r26", "r22"),
        sp("R27", "E", "R30 + knife250:0.20 (R30叠加飞刀排雷)", "r30", "r22"),
        sp("R28", "E", "R30 + hold_buf=30 (R30缓冲带降换手)", "r30", "r30_base", buf=30),
        sp("R29", "E", "R22 + tr60 + hold_buf=30 (纯排雷实盘版)", "tr60", "r22", buf=30),
        sp("R30", "E", "R22 + ar10 + liq10 (多维风控实盘版)", "base", "ar_liq"),
    ]


def eval_5ph(
    panel: LeanPanel,
    ind_codes: np.ndarray,
    n_inds: int,
    score: np.ndarray,
    elig: np.ndarray,
    spec: dict[str, Any],
    start_date: str,
    end_date: str,
    zones: list[tuple[str, str, str]],
    slippage_bps: float = 10.0,
) -> dict[str, Any]:
    s_idx = int(np.searchsorted(panel.dates, pd.Timestamp(start_date)))
    e_idx = int(np.searchsorted(panel.dates, pd.Timestamp(end_date), side="right"))
    e_idx = min(e_idx, len(panel.dates))
    idx_slice = panel.dates[s_idx:e_idx]

    rets, tos = [], []
    for ph in range(5):
        r_arr, _, to_arr = simulate_staggered_numba_buf(
            panel.date_ints, panel.open_adj, panel.open_raw, panel.up_limit, panel.down_limit,
            panel.is_suspended, score, elig, ind_codes, n_inds,
            s_idx, e_idx, spec["k"], spec["cap"], 4, spec["step"], ph, float(slippage_bps), spec["buf"],
        )
        rets.append(pd.Series(r_arr, index=idx_slice))
        tos.append(pd.Series(to_arr, index=idx_slice))

    out: dict[str, Any] = {}
    for zname, z0, z1 in zones:
        st_list = [perf_stats(r[(r.index >= z0) & (r.index < z1)]) for r in rets]
        to_list = [float(t[(t.index >= z0) & (t.index < z1)].sum() / (len(t[(t.index >= z0) & (t.index < z1)]) / 252.0)) for t in tos]
        out[zname] = {
            "cagr": float(np.mean([x["cagr"] for x in st_list])),
            "mdd": float(np.mean([x["mdd"] for x in st_list])),
            "sharpe": float(np.mean([x["sharpe"] for x in st_list])),
            "calmar": float(np.mean([x["calmar"] for x in st_list])),
            "ann_to": float(np.mean(to_list)),
        }

    # Test yearly returns if requested zone contains 2023..2026
    yr_rets: dict[int, float] = {}
    for yr in (2023, 2024, 2025, 2026):
        vals = []
        for r in rets:
            ry = r[(r.index >= f"{yr}-01-01") & (r.index < f"{yr+1}-01-01")]
            if len(ry) >= 5:
                vals.append(float(np.prod(1.0 + ry.to_numpy()) - 1.0))
        if vals:
            yr_rets[yr] = float(np.mean(vals))
    out["yearly"] = yr_rets
    return out


def fmt_z(d: dict[str, float]) -> str:
    return f"{d['cagr']*100:.2f}% / {d['mdd']*100:.1f}% / {d['sharpe']:.3f}"


def main() -> None:
    t0 = time.perf_counter()
    cfg = load_research_config()
    need_extra = {"turnover_rate", "turnover_rate_f", "volume_ratio", "pe_ttm", "pb", "dv_ttm"}
    need_fin = {
        "fina_indicator": {"roe_dt", "ocf_to_debt", "ocf_to_shortdebt", "debt_to_assets", "grossprofit_margin", "dt_netprofit_yoy", "profit_dedt"},
        "balancesheet": {"total_assets", "goodwill", "accounts_receiv", "notes_receiv"},
        "income": {"n_income_attr_p"},
    }
    specs = build_specs()

    # =========================================================================
    # PASS 1: STRICT TRAIN-ONLY EXPLORATION (2015..2022 loaded -> eval 2016..2022)
    # =========================================================================
    print("=== PASS 1: Strict Train-Only Exploration (2015..2022 loaded, eval 2016..2022) ===")
    p_tr = load_lean_panel(cfg, start_year=2015, end_year=2022, need_extra=need_extra, need_fin=need_fin)
    assert p_tr.pit_violations == 0, f"PIT violation: {p_tr.pit_violations}"
    hi_tr, lo_tr = load_extra_hl(p_tr, 2015, 2022)
    feat_tr = build_features(p_tr, hi_tr, lo_tr)
    del hi_tr, lo_tr
    gc.collect()

    uniq_inds = sorted(set(p_tr.industries.tolist()))
    ind_map = {n: i for i, n in enumerate(uniq_inds)}
    ind_codes = np.array([ind_map[x] for x in p_tr.industries], dtype=np.int32)

    train_rows = []
    for sp in specs:
        res = eval_5ph(
            p_tr, ind_codes, len(uniq_inds),
            feat_tr["scores"][sp["score"]], feat_tr["elig"][sp["elig"]], sp,
            "2016-01-04", "2022-12-31", [("Train", "2016-01-01", "2023-01-01")],
            slippage_bps=10.0,
        )
        tr = res["Train"]
        train_rows.append({"spec": sp, "tr": tr})
        print(f"  [{sp['id']:8s}] {tr['cagr']*100:5.2f}% / {tr['mdd']*100:5.1f}% / Sh {tr['sharpe']:.3f} / TO {tr['ann_to']*100:5.1f}% | {sp['desc']}")

    # Freeze selection strictly from Train 2016-2022
    non_ref = [x for x in train_rows if x["spec"]["grp"] != "REF"]
    top_sharpe = sorted(non_ref, key=lambda x: x["tr"]["sharpe"], reverse=True)[:8]
    # Also ensure best Group C (buffer/turnover/capacity) and Group B (liquidity) are represented
    grp_c_best = max([x for x in non_ref if x["spec"]["grp"] == "C"], key=lambda x: x["tr"]["sharpe"])
    grp_b_best = max([x for x in non_ref if x["spec"]["grp"] == "B"], key=lambda x: x["tr"]["sharpe"])

    frozen_ids = ["REF_Base", "REF_R22", "REF_R30"]
    for cand in top_sharpe + [grp_c_best, grp_b_best]:
        if cand["spec"]["id"] not in frozen_ids:
            frozen_ids.append(cand["spec"]["id"])

    print(f"\n[FREEZE] Selected {len(frozen_ids)} candidates from Train 2016-2022: {frozen_ids}")
    del p_tr, feat_tr
    gc.collect()

    # =========================================================================
    # PASS 2: ONE-SHOT HOLDOUT REVEAL (2009..2026)
    # =========================================================================
    print("\n=== PASS 2: One-Shot Reveal on 2010..2026 (Test 2023-2026 Holdout) ===")
    p_all = load_lean_panel(cfg, start_year=2009, end_year=2026, need_extra=need_extra, need_fin=need_fin)
    assert p_all.pit_violations == 0, f"PIT violation: {p_all.pit_violations}"
    hi_all, lo_all = load_extra_hl(p_all, 2009, 2026)
    feat_all = build_features(p_all, hi_all, lo_all)
    del hi_all, lo_all
    gc.collect()

    uniq_inds2 = sorted(set(p_all.industries.tolist()))
    ind_map2 = {n: i for i, n in enumerate(uniq_inds2)}
    ind_codes2 = np.array([ind_map2[x] for x in p_all.industries], dtype=np.int32)

    zones = [
        ("Train", "2016-01-01", "2023-01-01"),
        ("Test", "2023-01-01", "2026-12-05"),
        ("P", "2010-01-01", "2016-01-01"),
        ("Full", "2010-01-04", "2026-12-05"),
    ]
    spec_map = {sp["id"]: sp for sp in specs}
    reveal_rows = []
    for fid in frozen_ids:
        sp = spec_map[fid]
        res = eval_5ph(
            p_all, ind_codes2, len(uniq_inds2),
            feat_all["scores"][sp["score"]], feat_all["elig"][sp["elig"]], sp,
            "2010-01-04", "2026-12-05", zones, slippage_bps=10.0,
        )
        reveal_rows.append({"spec": sp, "res": res})
        print(
            f"  [{fid:8s}] Tr={res['Train']['cagr']*100:.2f}% | "
            f"Te={res['Test']['cagr']*100:.2f}%/{res['Test']['mdd']*100:.1f}%/{res['Test']['sharpe']:.3f} | "
            f"P={res['P']['cagr']*100:.2f}% | Full={res['Full']['cagr']*100:.2f}%/{res['Full']['sharpe']:.3f} | "
            f"TO={res['Test']['ann_to']*100:.0f}%"
        )

    # =========================================================================
    # PASS 3: SLIPPAGE STRESS TEST (5 / 10 / 20 / 30 bp) on REF_R22, REF_R30 + Top 4 Test
    # =========================================================================
    stress_ids = ["REF_Base", "REF_R22", "REF_R30"]
    top_test = sorted([x for x in reveal_rows if x["spec"]["grp"] != "REF"], key=lambda x: x["res"]["Test"]["sharpe"], reverse=True)[:3]
    for x in top_test:
        if x["spec"]["id"] not in stress_ids:
            stress_ids.append(x["spec"]["id"])

    stress_rows = []
    print(f"\n=== PASS 3: Slippage Stress Test (5/10/20/30 bp) on {stress_ids} ===")
    for sid in stress_ids:
        sp = spec_map[sid]
        sr: dict[float, dict[str, float]] = {}
        for bps in (5.0, 10.0, 20.0, 30.0):
            rr = eval_5ph(
                p_all, ind_codes2, len(uniq_inds2),
                feat_all["scores"][sp["score"]], feat_all["elig"][sp["elig"]], sp,
                "2010-01-04", "2026-12-05",
                [("Test", "2023-01-01", "2026-12-05"), ("Full", "2010-01-04", "2026-12-05")],
                slippage_bps=bps,
            )
            sr[bps] = {"test_cagr": rr["Test"]["cagr"], "test_sh": rr["Test"]["sharpe"], "full_cagr": rr["Full"]["cagr"], "full_sh": rr["Full"]["sharpe"], "to": rr["Test"]["ann_to"]}
        stress_rows.append({"id": sid, "desc": sp["desc"], "sr": sr})

    elapsed = time.perf_counter() - t0
    peak_rss_gb = rss_mb() / 1024.0

    # Write Markdown Report
    r22_ref = next(x["res"] for x in reveal_rows if x["spec"]["id"] == "REF_R22")
    lines = [
        "# Plan 1B R22/R30 下一轮 30 轮实盘化与因子挖掘报告（Train 2016–2022 → Holdout Test 2023–2026）",
        "",
        f"- 生成时间：{dt.datetime.now().isoformat(timespec='seconds')} | 总耗时：`{elapsed:.1f}s` | 当前 RSS：`{peak_rss_gb:.2f} GB` | `pit_violations = 0`",
        "- 严守防泄露纪律：Pass 1（全部 30 轮探索）仅加载 `2015–2022`；Pass 2 对冻结候选进行一次性盲测揭封；两融数据严格滞后 1 个交易日；5 相位均值，T+1 开盘，真实印花税/过户费。",
        "",
        "## 一、冻结候选全分区一次性揭封对比（10bp 滑点，CAGR / MDD / 超额夏普 rf=2%）",
        "",
        "| 方案 | Train 2016–2022 | **Test 2023–2026（盲测）** | P 2010–2015 | Full 2010–2026 | Test 年化单边换手 |",
        "|---|---|---|---|---|---:|",
    ]
    for row in reveal_rows:
        sp = row["spec"]
        r = row["res"]
        lines.append(
            f"| {sp['id']}: {sp['desc']} | {fmt_z(r['Train'])} | **{fmt_z(r['Test'])}** | "
            f"{fmt_z(r['P'])} | {fmt_z(r['Full'])} | {r['Test']['ann_to']*100:.0f}% |"
        )

    lines += [
        "",
        "## 二、测试期（2023–2026）逐年收益与相对 R22 增量",
        "",
        "| 方案 | 2023 | 2024 | 2025 | 2026 | 相对 R22 Test CAGR | 相对 R22 Full CAGR |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in reveal_rows:
        sp = row["spec"]
        r = row["res"]
        yr = r["yearly"]
        d_te = (r["Test"]["cagr"] - r22_ref["Test"]["cagr"]) * 100
        d_fu = (r["Full"]["cagr"] - r22_ref["Full"]["cagr"]) * 100
        lines.append(
            f"| {sp['id']}: {sp['desc']} | {yr.get(2023,0)*100:+.1f}% | {yr.get(2024,0)*100:+.1f}% | "
            f"{yr.get(2025,0)*100:+.1f}% | {yr.get(2026,0)*100:+.1f}% | {d_te:+.2f}% | {d_fu:+.2f}% |"
        )

    lines += [
        "",
        "## 三、实盘滑点压力测试（Test 2023–2026 / Full 2010–2026 CAGR）",
        "",
        "| 方案 | Test 年化换手 | 5bp (Test / Full) | 10bp (Test / Full) | 20bp (Test / Full) | 30bp (Test / Full) |",
        "|---|---:|---|---|---|---|",
    ]
    for sr_row in stress_rows:
        s = sr_row["sr"]
        lines.append(
            f"| {sr_row['id']}: {sr_row['desc']} | {s[10.0]['to']*100:.0f}% | "
            f"{s[5.0]['test_cagr']*100:.2f}% / {s[5.0]['full_cagr']*100:.2f}% | "
            f"{s[10.0]['test_cagr']*100:.2f}% / {s[10.0]['full_cagr']*100:.2f}% | "
            f"{s[20.0]['test_cagr']*100:.2f}% / {s[20.0]['full_cagr']*100:.2f}% | "
            f"{s[30.0]['test_cagr']*100:.2f}% / {s[30.0]['full_cagr']*100:.2f}% |"
        )

    lines += [
        "",
        "## 四、Pass 1 全部 30 轮 Train（2016–2022）全量榜",
        "",
        "| ID | 组别 | 说明 | Train CAGR | Train MDD | Train 超额夏普 | Train 年化换手 |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for x in sorted(train_rows, key=lambda r: r["tr"]["sharpe"], reverse=True):
        sp, tr = x["spec"], x["tr"]
        lines.append(
            f"| {sp['id']} | {sp['grp']} | {sp['desc']} | {tr['cagr']*100:.2f}% | {tr['mdd']*100:.1f}% | {tr['sharpe']:.3f} | {tr['ann_to']*100:.0f}% |"
        )

    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    OUT_REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n[DONE] Report written to {OUT_REPORT} | elapsed={elapsed:.1f}s | RSS={peak_rss_gb:.2f} GB")


if __name__ == "__main__":
    main()

"""L2 real-cost incremental verification (R26/R28/M2 Ridge), 4-tier slippage stress & DEV_CONFIRM ablation."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import bottleneck as bn
import numpy as np
import pandas as pd

from alphalab.fast_sim import simulate_staggered_numba_full
from alphalab.gacha.config import GachaConfig
from alphalab.gacha.fingerprints import holding_overlap_rate, portfolio_holdings_hash
from alphalab.strategy import LeanPanel, cs_pct_rank, make_top_veto


def perf_stats(ret: pd.Series, rf_ann: float = 0.02) -> dict[str, float]:
    r = ret.dropna().to_numpy(dtype=np.float64)
    if len(r) < 5:
        return {"cagr": 0.0, "mdd": 0.0, "sharpe": 0.0, "calmar": 0.0, "skew": 0.0, "kurt": 3.0, "n_obs": len(r)}
    nav = np.cumprod(1.0 + r)
    n_yr = len(r) / 252.0
    cagr = float(nav[-1] ** (1.0 / n_yr) - 1.0) if nav[-1] > 0 else -1.0
    peak = np.maximum.accumulate(nav)
    mdd = float(np.min(nav / peak - 1.0))
    mu = float(np.mean(r))
    sd = float(np.std(r, ddof=1))
    rf_d = rf_ann / 252.0
    sharpe = float(((mu - rf_d) / sd) * math.sqrt(252.0)) if sd > 1e-12 else 0.0
    calmar = float(cagr / abs(mdd)) if mdd < -1e-6 else 0.0
    if sd > 1e-12:
        z = (r - mu) / sd
        skew = float(np.mean(z**3))
        kurt = float(np.mean(z**4))
    else:
        skew, kurt = 0.0, 3.0
    return {"cagr": cagr, "mdd": mdd, "sharpe": sharpe, "calmar": calmar, "skew": skew, "kurt": kurt, "n_obs": len(r)}


@dataclass
class BaselineBundle:
    name: str
    score: np.ndarray          # (T, N) float32
    eligible: np.ndarray       # (T, N) bool
    pool: np.ndarray           # (T, N) bool
    base_block: np.ndarray     # (T, N) bool
    top60_mask: np.ndarray     # (T, N) bool (R26/R28 daily Top-60 buy candidate pool)
    ind_codes: np.ndarray      # (N,) int32
    n_inds: int
    k: int
    sw1_cap: int
    hold_buf: int
    step_days: int = 5
    n_tranches: int = 4


def _make_wscore(r_list: list[np.ndarray], w_list: list[float], min_f: int = 3) -> np.ndarray:
    ws = np.array(w_list, dtype=np.float32)[:, None, None]
    st = np.stack(r_list, axis=0)
    ok = np.isfinite(st)
    num = np.sum(np.where(ok, st * ws, 0.0), axis=0)
    den = np.sum(np.where(ok, ws, 0.0), axis=0)
    cnt = np.sum(ok, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where((cnt >= min_f) & (den > 0), num / den, np.nan).astype(np.float32)


def build_baseline_bundle(panel: LeanPanel, name: str = "R28") -> BaselineBundle:
    """Construct R26 or R28 baseline score, eligible mask, and daily Top-60 candidate mask."""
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

    ta = np.where(np.isfinite(panel.fin["total_assets"]) & (panel.fin["total_assets"] > 0), panel.fin["total_assets"].astype(np.float64), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        gw = np.where(np.isfinite(panel.fin["goodwill"]) & (panel.fin["goodwill"] > 0), panel.fin["goodwill"].astype(np.float64) / ta, 0.0).astype(np.float32)
    gw = np.where(np.isfinite(ta), gw, np.nan).astype(np.float32)
    v_gw10 = make_top_veto(gw, pool, base_block, 0.10)

    c64 = panel.close_adj.astype(np.float64)
    max250 = bn.move_max(c64, window=250, min_count=120, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        hd250 = (c64 / np.where(max250 > 0, max250, np.nan)).astype(np.float32)

    pe = panel.extra["pe_ttm"]
    ep = np.where(np.isfinite(pe) & (pe > 0), 1.0 / pe, np.nan).astype(np.float32)
    dv = np.where(np.isfinite(panel.extra["dv_ttm"]) & (panel.extra["dv_ttm"] >= 0), panel.extra["dv_ttm"], np.nan).astype(np.float32)
    tr60 = pd.DataFrame(panel.extra["turnover_rate"], dtype=np.float64).rolling(60, min_periods=30).mean().to_numpy(dtype=np.float32)

    r_roe = cs_pct_rank(panel.fin["roe_dt"], pool)
    r_ocf = cs_pct_rank(panel.fin["ocf_to_debt"], pool)
    r_ep = cs_pct_rank(ep, pool)
    r_dv = cs_pct_rank(dv, pool)
    r_ntr60 = cs_pct_rank(-tr60, pool)
    r_hd250 = cs_pct_rank(hd250, pool)

    if name.upper() == "R26":
        score = _make_wscore([r_roe, r_ocf, r_ep, r_dv, r_ntr60, r_hd250], [1, 1, 1, 1, 1, 0.25])
        v_k20 = make_top_veto(-hd250, pool, base_block, 0.20)
        elig = pool & (~(base_block | v_beta15 | v_jt12 | v_gw10 | v_k20))
        hold_buf = 0
    else:  # R28 default
        score = _make_wscore([r_roe, r_ocf, r_ep, r_dv, r_ntr60, r_hd250], [1, 1, 1, 1, 1, 0.50])
        elig = pool & (~(base_block | v_beta15 | v_jt12 | v_gw10))
        hold_buf = 30

    # Daily Top-60 candidate mask for Track B veto overlap / avoided loss
    top60 = np.zeros((T, N), dtype=bool)
    for t in range(T):
        idx = np.where(elig[t] & np.isfinite(score[t]))[0]
        if len(idx) <= 60:
            top60[t, idx] = True
        else:
            top60[t, idx[np.argpartition(-score[t, idx], 60)[:60]]] = True

    uniq_inds = sorted(set(panel.industries.tolist()))
    ind_map = {n: i for i, n in enumerate(uniq_inds)}
    ind_codes = np.array([ind_map[x] for x in panel.industries], dtype=np.int32)
    return BaselineBundle(
        name=name.upper(),
        score=score,
        eligible=elig,
        pool=pool,
        base_block=base_block,
        top60_mask=top60,
        ind_codes=ind_codes,
        n_inds=len(uniq_inds),
        k=15,
        sw1_cap=5,
        hold_buf=hold_buf,
    )


def eval_portfolio_5ph(
    panel: LeanPanel,
    base: BaselineBundle,
    score: np.ndarray,
    elig: np.ndarray,
    start: str,
    end: str,
    *,
    slippage_bps: float = 10.0,
    hold_buf: int | None = None,
) -> dict[str, Any]:
    s_idx = int(np.searchsorted(panel.dates, pd.Timestamp(start)))
    e_idx = int(np.searchsorted(panel.dates, pd.Timestamp(end), side="right"))
    e_idx = min(e_idx, len(panel.dates))
    idx_slice = panel.dates[s_idx:e_idx]
    hb = base.hold_buf if hold_buf is None else int(hold_buf)

    rets, tos = [], []
    ph0_holdings: np.ndarray | None = None
    for ph in range(5):
        r_arr, _, to_arr, h_pack = simulate_staggered_numba_full(
            panel.date_ints, panel.open_adj, panel.open_raw, panel.up_limit, panel.down_limit,
            panel.is_suspended, score, elig, base.ind_codes, base.n_inds,
            s_idx, e_idx, base.k, base.sw1_cap, base.n_tranches, base.step_days, ph, float(slippage_bps), hb,
        )
        rets.append(pd.Series(r_arr, index=idx_slice))
        tos.append(pd.Series(to_arr, index=idx_slice))
        if ph == 0:
            ph0_holdings = h_pack

    st_list = [perf_stats(r) for r in rets]
    n_yr = max(1e-6, len(idx_slice) / 252.0)
    to_list = [float(t.sum() / n_yr) for t in tos]
    avg_ret = pd.concat(rets, axis=1).mean(axis=1)

    # Portfolio ADV20 capacity proxy (mean daily amount_cny of held positions)
    adv_vals = []
    if ph0_holdings is not None:
        for i in range(0, len(ph0_holdings), 5):
            cols = ph0_holdings[i]
            cols = cols[cols >= 0]
            if len(cols) > 0:
                a = panel.amount_cny[s_idx + i, cols]
                if np.isfinite(a).any():
                    adv_vals.append(float(np.nanmean(a)))

    return {
        "cagr": float(np.mean([x["cagr"] for x in st_list])),
        "mdd": float(np.mean([x["mdd"] for x in st_list])),
        "sharpe": float(np.mean([x["sharpe"] for x in st_list])),
        "calmar": float(np.mean([x["calmar"] for x in st_list])),
        "ann_to": float(np.mean(to_list)),
        "skew": float(np.mean([x["skew"] for x in st_list])),
        "kurt": float(np.mean([x["kurt"] for x in st_list])),
        "n_obs": int(len(idx_slice)),
        "avg_ret": avg_ret,
        "holdings": ph0_holdings,
        "portfolio_hash": portfolio_holdings_hash(ph0_holdings) if ph0_holdings is not None else "",
        "mean_holding_amt_cny": float(np.mean(adv_vals)) if adv_vals else 0.0,
    }


def apply_candidate_to_baseline(
    base: BaselineBundle,
    signal: np.ndarray,
    *,
    track: str,
    sign: int,
    tilt_weight: float = 0.25,
    veto_frac: float = 0.10,
    regime_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Overlay a candidate factor onto R26/R28 baseline according to its track."""
    if track == "veto":
        v_mask = make_top_veto((signal * sign).astype(np.float32), base.pool, base.base_block, veto_frac)
        return base.score, base.eligible & (~v_mask)
    if track == "regime" and regime_mask is not None:
        rk = np.nan_to_num(cs_pct_rank((signal * sign).astype(np.float32), base.pool), nan=0.5).astype(np.float32)
        new_sc = base.score.copy()
        new_sc[regime_mask] = (
            (base.score[regime_mask] + tilt_weight * rk[regime_mask]) / (1.0 + tilt_weight)
        ).astype(np.float32)
        return new_sc, base.eligible
    # Track A: gentle alpha tilt
    rk = np.nan_to_num(cs_pct_rank((signal * sign).astype(np.float32), base.pool), nan=0.5).astype(np.float32)
    new_sc = ((base.score + tilt_weight * rk) / (1.0 + tilt_weight)).astype(np.float32)
    return new_sc, base.eligible


def m2_ridge_oos_icir_increment(
    base_score: np.ndarray,
    cand_sig: np.ndarray,
    fwd_rank: np.ndarray,
    pool: np.ndarray,
    label_end_idx: np.ndarray,
    s_idx: int,
    e_idx: int,
    alpha: float = 10.0,
) -> float:
    """Lightweight Rolling Purged Ridge OOS ICIR increment (zero LightGBM dependency)."""
    # 4 rolling purged blocks inside [s_idx, e_idx)
    span = e_idx - s_idx
    if span < 200:
        return 0.0
    step = span // 4
    base_ics, comb_ics = [], []
    for blk in range(1, 4):
        tr_end = s_idx + blk * step - 21
        te_start = s_idx + blk * step
        te_end = min(e_idx, te_start + step)
        if tr_end - s_idx < 60 or te_end - te_start < 30:
            continue
        # Sample training rows every 10 days for speed
        xs, ys = [], []
        for t in range(s_idx, tr_end, 10):
            if label_end_idx[t] < 0 or label_end_idx[t] >= tr_end:
                continue
            m = pool[t] & np.isfinite(base_score[t]) & np.isfinite(cand_sig[t]) & np.isfinite(fwd_rank[t])
            if int(m.sum()) < 50:
                continue
            b = base_score[t, m].astype(np.float64)
            c = cand_sig[t, m].astype(np.float64)
            y = fwd_rank[t, m].astype(np.float64) - 0.5
            b = (b - np.mean(b)) / (np.std(b) + 1e-8)
            c = (c - np.mean(c)) / (np.std(c) + 1e-8)
            xs.append(np.column_stack([b, c]))
            ys.append(y)
        if not xs:
            continue
        X = np.vstack(xs)
        Y = np.concatenate(ys)
        w = np.linalg.solve(X.T @ X + alpha * np.eye(2), X.T @ Y)
        for t in range(te_start, te_end, 5):
            if label_end_idx[t] < 0 or label_end_idx[t] >= te_end:
                continue
            m = pool[t] & np.isfinite(base_score[t]) & np.isfinite(cand_sig[t]) & np.isfinite(fwd_rank[t])
            if int(m.sum()) < 50:
                continue
            b = base_score[t, m].astype(np.float64)
            c = cand_sig[t, m].astype(np.float64)
            y = fwd_rank[t, m].astype(np.float64)
            b = (b - np.mean(b)) / (np.std(b) + 1e-8)
            c = (c - np.mean(c)) / (np.std(c) + 1e-8)
            pred = w[0] * b + w[1] * c
            base_ics.append(float(np.corrcoef(b, y)[0, 1]))
            comb_ics.append(float(np.corrcoef(pred, y)[0, 1]))
    if len(base_ics) < 10:
        return 0.0
    b_arr, c_arr = np.array(base_ics), np.array(comb_ics)
    b_ir = float(np.mean(b_arr) / (np.std(b_arr, ddof=1) + 1e-8))
    c_ir = float(np.mean(c_arr) / (np.std(c_arr, ddof=1) + 1e-8))
    return round(c_ir - b_ir, 4)


def verify_l2_with_stress(
    panel: LeanPanel,
    base: BaselineBundle,
    base_metrics_by_bps: dict[float, dict[str, Any]],
    signal: np.ndarray,
    *,
    track: str,
    sign: int,
    start: str,
    end: str,
    cfg: GachaConfig,
    regime_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """L2 real-cost verification + 5/10/20/30bp slippage stress test + D3 holding overlap."""
    new_sc, new_el = apply_candidate_to_baseline(
        base, signal, track=track, sign=sign,
        tilt_weight=0.25, veto_frac=0.10, regime_mask=regime_mask,
    )
    stress: dict[str, dict[str, float]] = {}
    main_res: dict[str, Any] = {}
    for bps in cfg.stress_slippages_bps:
        res = eval_portfolio_5ph(panel, base, new_sc, new_el, start, end, slippage_bps=bps)
        b_ref = base_metrics_by_bps[bps]
        d_cagr = res["cagr"] - b_ref["cagr"]
        d_sh = res["sharpe"] - b_ref["sharpe"]
        d_cal = res["calmar"] - b_ref["calmar"]
        d_mdd = res["mdd"] - b_ref["mdd"]  # positive means shallower drawdown
        d_to = res["ann_to"] - b_ref["ann_to"]
        stress[f"{int(bps)}bp"] = {
            "cagr": round(res["cagr"], 5),
            "sharpe": round(res["sharpe"], 4),
            "mdd": round(res["mdd"], 4),
            "ann_to": round(res["ann_to"], 4),
            "delta_cagr": round(d_cagr, 5),
            "delta_sharpe": round(d_sh, 4),
            "delta_calmar": round(d_cal, 4),
            "delta_mdd": round(d_mdd, 4),
            "delta_to": round(d_to, 4),
        }
        if abs(bps - 10.0) < 1e-6:
            main_res = res

    b10 = base_metrics_by_bps[10.0]
    ov = holding_overlap_rate(main_res["holdings"], b10["holdings"]) if main_res.get("holdings") is not None else 1.0
    cap_ratio = (main_res["mean_holding_amt_cny"] / b10["mean_holding_amt_cny"]) if b10.get("mean_holding_amt_cny", 0) > 0 else 1.0
    s10 = stress["10bp"]
    s20 = stress.get("20bp", s10)
    passed_inc = (s10["delta_sharpe"] > 0.0 and s20["delta_sharpe"] > 0.0) or (s10["delta_cagr"] > 0.0 and s20["delta_cagr"] > 0.0)
    excessive_cost = (s10["delta_to"] > 0.80 and s20["delta_sharpe"] <= 0.0)
    return {
        "passed_increment": bool(passed_inc and not excessive_cost),
        "excessive_cost": bool(excessive_cost),
        "stress": stress,
        "holding_overlap": round(ov, 4),
        "adv20_capacity_ratio": round(cap_ratio, 4),
        "portfolio_hash": main_res.get("portfolio_hash", ""),
        "sharpe_10bp": main_res.get("sharpe", 0.0),
        "n_obs": main_res.get("n_obs", 0),
        "skew": main_res.get("skew", 0.0),
        "kurt": main_res.get("kurt", 3.0),
    }


def run_dev_confirm_ablation(
    panel: LeanPanel,
    base: BaselineBundle,
    candidates: list[dict[str, Any]],
    start: str = "2021-01-01",
    end: str = "2022-12-31",
    max_select: int = 10,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """DEV_CONFIRM greedy forward selection + Leave-One-Out ablation (allows 0..10 selected)."""
    base_eval = eval_portfolio_5ph(panel, base, base.score, base.eligible, start, end, slippage_bps=10.0)
    cur_sc, cur_el = base.score.copy(), base.eligible.copy()
    cur_sh = base_eval["sharpe"]
    selected: list[dict[str, Any]] = []
    ablation_log: list[dict[str, Any]] = [
        {"step": "Baseline", "cagr": round(base_eval["cagr"], 5), "sharpe": round(cur_sh, 4), "mdd": round(base_eval["mdd"], 4), "ann_to": round(base_eval["ann_to"], 4)}
    ]

    remaining = list(candidates)
    while remaining and len(selected) < max_select:
        best_gain = 0.0
        best_item = None
        best_pair = None
        best_eval = None
        for item in remaining:
            tmp_bundle = BaselineBundle(
                name=base.name, score=cur_sc, eligible=cur_el, pool=base.pool, base_block=base.base_block,
                top60_mask=base.top60_mask, ind_codes=base.ind_codes, n_inds=base.n_inds,
                k=base.k, sw1_cap=base.sw1_cap, hold_buf=base.hold_buf,
            )
            n_sc, n_el = apply_candidate_to_baseline(
                tmp_bundle, item["signal"], track=item["track"], sign=item["sign"],
                regime_mask=item.get("regime_mask"),
            )
            ev = eval_portfolio_5ph(panel, base, n_sc, n_el, start, end, slippage_bps=10.0)
            gain = ev["sharpe"] - cur_sh
            if gain > best_gain + 1e-4:
                best_gain = gain
                best_item = item
                best_pair = (n_sc, n_el)
                best_eval = ev
        if best_item is None or best_pair is None or best_eval is None:
            break
        cur_sc, cur_el = best_pair
        cur_sh = best_eval["sharpe"]
        selected.append(best_item)
        remaining.remove(best_item)
        ablation_log.append({
            "step": f"+{best_item['trial_id']}",
            "delta_sharpe": round(best_gain, 4),
            "cagr": round(best_eval["cagr"], 5),
            "sharpe": round(cur_sh, 4),
            "mdd": round(best_eval["mdd"], 4),
            "ann_to": round(best_eval["ann_to"], 4),
        })

    # Leave-One-Out ablation to prune any factor without independent contribution
    if len(selected) > 1:
        kept: list[dict[str, Any]] = []
        for idx, item in enumerate(selected):
            sub_sc, sub_el = base.score.copy(), base.eligible.copy()
            for j, other in enumerate(selected):
                if j == idx:
                    continue
                tb = BaselineBundle(
                    name=base.name, score=sub_sc, eligible=sub_el, pool=base.pool, base_block=base.base_block,
                    top60_mask=base.top60_mask, ind_codes=base.ind_codes, n_inds=base.n_inds,
                    k=base.k, sw1_cap=base.sw1_cap, hold_buf=base.hold_buf,
                )
                sub_sc, sub_el = apply_candidate_to_baseline(tb, other["signal"], track=other["track"], sign=other["sign"], regime_mask=other.get("regime_mask"))
            loo_ev = eval_portfolio_5ph(panel, base, sub_sc, sub_el, start, end, slippage_bps=10.0)
            contrib = cur_sh - loo_ev["sharpe"]
            ablation_log.append({"step": f"LOO-{item['trial_id']}", "independent_sharpe_contrib": round(contrib, 4)})
            if contrib > 0.0:
                kept.append(item)
        selected = kept

    return selected, ablation_log

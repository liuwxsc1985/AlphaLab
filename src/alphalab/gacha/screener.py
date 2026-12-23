"""L0 metadata/leakage audit, Numba nogil=True L1-A/B/C three-track screening, decay curve & local continuous plateau."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

try:
    from numba import njit
    HAS_NUMBA = True
except Exception:
    HAS_NUMBA = False

    def njit(*args, **kwargs):  # type: ignore
        def _wrap(fn):
            return fn
        return _wrap

from alphalab.gacha.config import GachaConfig
from alphalab.gacha.executor import PrecomputedContext
from alphalab.gacha.statistics import newey_west_t_continuous


def _slice_indices(dates: pd.DatetimeIndex, start: str, end: str) -> tuple[int, int]:
    s = int(np.searchsorted(dates, pd.Timestamp(start)))
    e = int(np.searchsorted(dates, pd.Timestamp(end), side="right"))
    return s, min(e, len(dates))


@njit(cache=True, nogil=True)
def _daily_rank_ic_numba(
    signal: np.ndarray,
    fwd_rank: np.ndarray,
    pool_mask: np.ndarray,
    label_end_idx: np.ndarray,
    s_idx: int,
    e_idx: int,
    use_filter: bool,
    day_filter: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compiled nogil=True continuous daily cross-sectional RankIC with strict label-maturity purge."""
    T = e_idx - s_idx
    N = signal.shape[1]
    ics = np.full(T, np.nan, dtype=np.float64)
    covs = np.full(T, np.nan, dtype=np.float64)
    fv_buf = np.empty(N, dtype=np.float64)
    rr_buf = np.empty(N, dtype=np.float64)
    fr_buf = np.empty(N, dtype=np.float64)

    for k in range(T):
        t = s_idx + k
        if use_filter and (not day_filter[t]):
            continue
        if label_end_idx[t] < 0 or label_end_idx[t] >= e_idx:
            continue
        n_base = 0
        cnt = 0
        for j in range(N):
            if pool_mask[t, j] and np.isfinite(fwd_rank[t, j]):
                n_base += 1
                sv = signal[t, j]
                if np.isfinite(sv):
                    fv_buf[cnt] = float(sv)
                    rr_buf[cnt] = float(fwd_rank[t, j])
                    cnt += 1
        if n_base < 50:
            continue
        covs[k] = float(cnt) / float(n_base)
        if cnt < 50:
            continue

        order = np.argsort(fv_buf[:cnt])
        inv_denom = 1.0 / float(cnt - 1)
        for p in range(cnt):
            fr_buf[order[p]] = float(p) * inv_denom

        mu_f = 0.0
        mu_r = 0.0
        for i in range(cnt):
            mu_f += fr_buf[i]
            mu_r += rr_buf[i]
        mu_f /= float(cnt)
        mu_r /= float(cnt)

        num = 0.0
        df2 = 0.0
        dr2 = 0.0
        for i in range(cnt):
            a = fr_buf[i] - mu_f
            b = rr_buf[i] - mu_r
            num += a * b
            df2 += a * a
            dr2 += b * b
        den = math.sqrt(df2 * dr2)
        if den > 1e-12:
            ics[k] = num / den
    return ics, covs


@njit(cache=True, nogil=True)
def _veto_daily_stats_numba(
    signal: np.ndarray,
    fwd20: np.ndarray,
    pool_mask: np.ndarray,
    top60_mask: np.ndarray,
    label_end_idx: np.ndarray,
    s_idx: int,
    e_idx: int,
    sgn: float,
    tail_frac: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compiled nogil=True Track B daily tail landmine & baseline Top-60 avoided-loss evaluator."""
    T = e_idx - s_idx
    N = signal.shape[1]
    t05 = np.full(T, np.nan, dtype=np.float64)
    t10 = np.full(T, np.nan, dtype=np.float64)
    t20 = np.full(T, np.nan, dtype=np.float64)
    cr_tail = np.full(T, np.nan, dtype=np.float64)
    cr_mkt = np.full(T, np.nan, dtype=np.float64)
    es_arr = np.full(T, np.nan, dtype=np.float64)
    ov_arr = np.full(T, np.nan, dtype=np.float64)
    av_arr = np.full(T, np.nan, dtype=np.float64)
    cov_arr = np.full(T, np.nan, dtype=np.float64)

    fv = np.empty(N, dtype=np.float64)
    rv = np.empty(N, dtype=np.float64)
    is_b60 = np.empty(N, dtype=np.bool_)
    t10_r = np.empty(N, dtype=np.float64)

    for k in range(T):
        t = s_idx + k
        if label_end_idx[t] < 0 or label_end_idx[t] >= e_idx:
            continue
        n_b = 0
        cnt = 0
        for j in range(N):
            if pool_mask[t, j] and np.isfinite(fwd20[t, j]):
                n_b += 1
                sv = signal[t, j]
                if np.isfinite(sv):
                    fv[cnt] = float(sv) * sgn
                    rv[cnt] = float(fwd20[t, j])
                    is_b60[cnt] = top60_mask[t, j]
                    cnt += 1
        if n_b < 50:
            continue
        cov_arr[k] = float(cnt) / float(n_b)
        if cnt < 50:
            continue

        order = np.argsort(fv[:cnt])
        mkt_sum = 0.0
        mkt_cr = 0
        for i in range(cnt):
            r_val = rv[i]
            mkt_sum += r_val
            if r_val <= -0.15:
                mkt_cr += 1
        mkt_mu = mkt_sum / float(cnt)

        i05 = int(cnt * 0.95)
        i10 = int(cnt * (1.0 - tail_frac))
        i20 = int(cnt * 0.80)
        if i10 >= cnt - 5:
            continue
        thr10 = fv[order[i10]]

        s05 = 0.0
        for p in range(i05, cnt):
            s05 += rv[order[p]]
        t05[k] = s05 / float(max(1, cnt - i05)) - mkt_mu

        s10 = 0.0
        n10 = 0
        cr10 = 0
        for p in range(i10, cnt):
            r_val = rv[order[p]]
            s10 += r_val
            t10_r[n10] = r_val
            n10 += 1
            if r_val <= -0.15:
                cr10 += 1
        t10[k] = s10 / float(n10) - mkt_mu
        cr_tail[k] = float(cr10) / float(n10)
        cr_mkt[k] = float(mkt_cr) / float(cnt)

        # Tail ES (worst 20% inside tail10)
        ord_t10 = np.argsort(t10_r[:n10])
        wk = max(1, n10 // 5)
        es_s = 0.0
        for p in range(wk):
            es_s += t10_r[ord_t10[p]]
        es_arr[k] = es_s / float(wk)

        s20 = 0.0
        for p in range(i20, cnt):
            s20 += rv[order[p]]
        t20[k] = s20 / float(max(1, cnt - i20)) - mkt_mu

        # Baseline Top-60 hit & avoided loss
        nb60 = 0
        nhit = 0
        sum_hit = 0.0
        sum_keep = 0.0
        for i in range(cnt):
            if is_b60[i]:
                nb60 += 1
                if fv[i] >= thr10:
                    nhit += 1
                    sum_hit += rv[i]
                else:
                    sum_keep += rv[i]
        if nb60 >= 5:
            ov_arr[k] = float(nhit) / float(nb60)
            if nhit > 0 and nhit < nb60:
                av_arr[k] = (sum_keep / float(nb60 - nhit)) - (sum_hit / float(nhit))
            else:
                av_arr[k] = 0.0
        else:
            av_arr[k] = 0.0

    return t05, t10, t20, cr_tail, cr_mkt, es_arr, ov_arr, av_arr, cov_arr


def _daily_rank_ic_continuous(
    signal: np.ndarray,
    fwd_rank: np.ndarray,
    pool_mask: np.ndarray,
    label_end_idx: np.ndarray,
    s_idx: int,
    e_idx: int,
    day_filter: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute continuous daily cross-sectional RankIC with strict label-maturity purge."""
    use_f = day_filter is not None
    df_arr = day_filter if day_filter is not None else np.ones(signal.shape[0], dtype=np.bool_)
    ics, covs = _daily_rank_ic_numba(signal, fwd_rank, pool_mask, label_end_idx, s_idx, e_idx, use_f, df_arr)
    cov_mean = float(np.nanmean(covs)) if np.isfinite(covs).any() else 0.0
    return ics, covs, cov_mean


def _signal_rank_autocorr(signal: np.ndarray, pool_mask: np.ndarray, s_idx: int, e_idx: int, stride: int = 5) -> float:
    """Diagnostic lag-1 rank autocorrelation (soft metric, NOT hard gate)."""
    corrs = []
    for t in range(s_idx + 1, e_idx, stride):
        m = pool_mask[t] & pool_mask[t - 1] & np.isfinite(signal[t]) & np.isfinite(signal[t - 1])
        if int(m.sum()) < 50:
            continue
        a = signal[t - 1, m].astype(np.float64)
        b = signal[t, m].astype(np.float64)
        a -= np.mean(a)
        b -= np.mean(b)
        den = math.sqrt(float(np.dot(a, a) * np.dot(b, b)))
        if den > 1e-12:
            corrs.append(float(np.dot(a, b) / den))
    return float(np.mean(corrs)) if corrs else 0.0


def _quantile_monotonicity(signal: np.ndarray, fwd_ret: np.ndarray, pool_mask: np.ndarray, label_end_idx: np.ndarray, s_idx: int, e_idx: int, sign: float) -> tuple[float, float]:
    """Compute Q5-Q1 mean return and Spearman monotonicity across 5 quintiles."""
    q_rets = [[] for _ in range(5)]
    for t in range(s_idx, e_idx, 5):
        if label_end_idx[t] < 0 or label_end_idx[t] >= e_idx:
            continue
        m = pool_mask[t] & np.isfinite(signal[t]) & np.isfinite(fwd_ret[t])
        cnt = int(m.sum())
        if cnt < 50:
            continue
        fv = signal[t, m].astype(np.float64) * sign
        rv = fwd_ret[t, m].astype(np.float64)
        order = np.argsort(fv, kind="mergesort")
        q = cnt // 5
        for qi in range(5):
            lo = qi * q
            hi = (qi + 1) * q if qi < 4 else cnt
            q_rets[qi].append(float(np.mean(rv[order[lo:hi]])))
    means = [float(np.mean(x)) if x else 0.0 for x in q_rets]
    if not any(q_rets):
        return 0.0, 0.0
    ranks = np.argsort(np.argsort(means)).astype(np.float64)
    idx = np.arange(5, dtype=np.float64)
    r0 = ranks - 2.0
    i0 = idx - 2.0
    den = math.sqrt(float(np.dot(r0, r0) * np.dot(i0, i0)))
    mono = float(np.dot(r0, i0) / den) if den > 1e-12 else 0.0
    return means[4] - means[0], mono


def screen_alpha_track(
    signal: np.ndarray,
    ctx: PrecomputedContext,
    start: str,
    end: str,
    cfg: GachaConfig,
) -> dict[str, Any]:
    """L1-A: primary 20d continuous NW(lag=20) + 1/5/10/20/60d decay curve + half-life."""
    s_idx, e_idx = _slice_indices(ctx.dates, start, end)
    ph = cfg.primary_horizon
    ics, _, cov = _daily_rank_ic_continuous(signal, ctx.fwd_ranks[ph], ctx.pool_mask, ctx.label_end_idx[ph], s_idx, e_idx)
    nw_t, p_val = newey_west_t_continuous(ics, lags=ph)
    ic_mean = float(np.nanmean(ics)) if np.isfinite(ics).any() else 0.0
    ic_std = float(np.nanstd(ics, ddof=1)) if np.isfinite(ics).sum() > 2 else 0.0
    sign = 1.0 if ic_mean >= 0.0 else -1.0

    s_ic = pd.Series(ics, index=ctx.dates[s_idx:e_idx]).dropna()
    yr_means = s_ic.groupby(s_ic.index.year).mean() if len(s_ic) > 0 else pd.Series(dtype=float)
    same_yr = float(np.mean(np.sign(yr_means) == np.sign(ic_mean))) if len(yr_means) > 0 and ic_mean != 0 else 0.0

    mid = (s_idx + e_idx) // 2
    ic_h1 = float(np.nanmean(ics[: mid - s_idx])) if np.isfinite(ics[: mid - s_idx]).any() else 0.0
    ic_h2 = float(np.nanmean(ics[mid - s_idx :])) if np.isfinite(ics[mid - s_idx :]).any() else 0.0

    q5_q1, mono = _quantile_monotonicity(signal, ctx.fwd_rets[ph], ctx.pool_mask, ctx.label_end_idx[ph], s_idx, e_idx, sign)
    autocorr = _signal_rank_autocorr(signal, ctx.pool_mask, s_idx, e_idx)
    half_life = float(-math.log(2.0) / math.log(max(min(autocorr, 0.999), 0.01))) if 0.01 < autocorr < 0.999 else (0.0 if autocorr <= 0.01 else 999.0)

    decay: dict[str, dict[str, float]] = {}
    for h in cfg.diag_horizons:
        if h not in ctx.fwd_ranks:
            continue
        if h == ph:
            decay[str(h)] = {"ic": round(ic_mean, 5), "nw_t": round(nw_t, 3)}
        else:
            h_ics, _, _ = _daily_rank_ic_continuous(signal, ctx.fwd_ranks[h], ctx.pool_mask, ctx.label_end_idx[h], s_idx, e_idx)
            ht, _ = newey_west_t_continuous(h_ics, lags=max(1, h))
            hm = float(np.nanmean(h_ics)) if np.isfinite(h_ics).any() else 0.0
            decay[str(h)] = {"ic": round(hm, 5), "nw_t": round(ht, 3)}

    passed = (cov >= cfg.min_coverage) and (abs(nw_t) >= cfg.l1_alpha_min_abs_t) and (same_yr >= cfg.l1_alpha_min_same_yr)
    return {
        "track": "alpha",
        "passed_l1": bool(passed),
        "coverage": round(cov, 4),
        "sign": int(sign),
        "ic_20d": round(ic_mean, 5),
        "ic_ir_20d": round(ic_mean / ic_std, 4) if ic_std > 1e-12 else 0.0,
        "nw_t": round(nw_t, 3),
        "p_val": round(p_val, 6),
        "same_yr": round(same_yr, 4),
        "q5_q1_20d": round(q5_q1, 5),
        "mono": round(mono, 4),
        "autocorr_1d": round(autocorr, 4),
        "half_life_d": round(half_life, 2),
        "half1_score": ic_h1 * sign,
        "half2_score": ic_h2 * sign,
        "primary_score": abs(nw_t),
        "daily_series": ics * sign,
        "decay": decay,
    }


def screen_veto_track(
    signal: np.ndarray,
    ctx: PrecomputedContext,
    baseline_top60_mask: np.ndarray,
    start: str,
    end: str,
    cfg: GachaConfig,
    tail_frac: float = 0.10,
) -> dict[str, Any]:
    """L1-B: Numba nogil=True tail landmine screening (no full-CS IC requirement)."""
    s_idx, e_idx = _slice_indices(ctx.dates, start, end)
    ph = cfg.primary_horizon
    fwd20 = ctx.fwd_rets[ph]
    e20 = ctx.label_end_idx[ph]

    best_res: dict[str, Any] | None = None
    for sgn in (1.0, -1.0):
        t05, t10, t20, cr_tail, cr_mkt, es_arr, ov_arr, av_arr, cov_arr = _veto_daily_stats_numba(
            signal, fwd20, ctx.pool_mask, baseline_top60_mask, e20, s_idx, e_idx, float(sgn), float(tail_frac),
        )
        ok = np.isfinite(t10)
        if int(ok.sum()) < 30:
            continue
        t10_v = t10[ok]
        t_ex = float(np.mean(t10_v))
        av_v = av_arr[np.isfinite(av_arr)]
        avoided_mean = float(np.mean(av_v)) if len(av_v) > 0 else 0.0
        nw_t, p_val = newey_west_t_continuous(-t10_v, lags=ph)
        mid = len(t10_v) // 2
        h1 = -float(np.mean(t10_v[:mid])) if mid > 5 else 0.0
        h2 = -float(np.mean(t10_v[mid:])) if mid > 5 else 0.0
        cov = float(np.nanmean(cov_arr)) if np.isfinite(cov_arr).any() else 0.0
        ov_m = float(np.nanmean(ov_arr)) if np.isfinite(ov_arr).any() else 0.0
        cand = {
            "track": "veto",
            "sign": int(sgn),
            "coverage": round(cov, 4),
            "tail_05_excess": round(float(np.nanmean(t05)), 5),
            "tail_10_excess": round(t_ex, 5),
            "tail_20_excess": round(float(np.nanmean(t20)), 5),
            "crash_prob_tail": round(float(np.nanmean(cr_tail)), 4),
            "crash_prob_mkt": round(float(np.nanmean(cr_mkt)), 4),
            "tail_es": round(float(np.nanmean(es_arr)), 5),
            "veto_overlap": round(ov_m, 4),
            "veto_hit_avoided_loss": round(avoided_mean, 5),
            "nw_t": round(nw_t, 3),
            "p_val": round(p_val, 6),
            "half1_score": h1,
            "half2_score": h2,
            "primary_score": float(-t_ex * 100.0 + avoided_mean * 100.0),
            "daily_series": -t10_v,
            "passed_l1": bool(
                cov >= cfg.min_coverage
                and ((-t_ex) >= cfg.l1_veto_min_avoided_loss or avoided_mean >= cfg.l1_veto_min_avoided_loss)
                and nw_t >= cfg.l1_veto_min_nw_t
            ),
        }
        if best_res is None or cand["primary_score"] > best_res["primary_score"]:
            best_res = cand

    if best_res is None:
        return {"track": "veto", "passed_l1": False, "coverage": 0.0, "sign": 1, "nw_t": 0.0, "p_val": 1.0, "primary_score": 0.0, "half1_score": 0.0, "half2_score": 0.0, "daily_series": np.zeros(0)}
    return best_res


def screen_regime_track(
    signal: np.ndarray,
    ctx: PrecomputedContext,
    start: str,
    end: str,
    cfg: GachaConfig,
) -> dict[str, Any]:
    """L1-C: causal t-1 market-regime conditional screening (no full-CS IC requirement)."""
    s_idx, e_idx = _slice_indices(ctx.dates, start, end)
    ph = cfg.primary_horizon
    best: dict[str, Any] | None = None
    for rname, rmask in ctx.regimes.items():
        ics, _, cov = _daily_rank_ic_continuous(signal, ctx.fwd_ranks[ph], ctx.pool_mask, ctx.label_end_idx[ph], s_idx, e_idx, day_filter=rmask)
        valid_ic = ics[np.isfinite(ics)]
        if len(valid_ic) < 40:
            continue
        nw_t, p_val = newey_west_t_continuous(valid_ic, lags=min(ph, len(valid_ic) // 5))
        mu = float(np.mean(valid_ic))
        sign = 1.0 if mu >= 0 else -1.0
        mid = len(valid_ic) // 2
        res = {
            "track": "regime",
            "regime": rname,
            "sign": int(sign),
            "coverage": round(cov, 4),
            "cond_ic_20d": round(mu, 5),
            "nw_t": round(nw_t, 3),
            "p_val": round(p_val, 6),
            "n_regime_days": int(len(valid_ic)),
            "half1_score": float(np.mean(valid_ic[:mid]) * sign),
            "half2_score": float(np.mean(valid_ic[mid:]) * sign),
            "primary_score": abs(nw_t),
            "daily_series": valid_ic * sign,
            "passed_l1": bool(cov >= cfg.min_coverage and abs(nw_t) >= cfg.l1_regime_min_abs_t),
        }
        if best is None or res["primary_score"] > best["primary_score"]:
            best = res
    if best is None:
        return {"track": "regime", "regime": "none", "passed_l1": False, "coverage": 0.0, "sign": 1, "nw_t": 0.0, "p_val": 1.0, "primary_score": 0.0, "half1_score": 0.0, "half2_score": 0.0, "daily_series": np.zeros(0)}
    return best


def score_local_plateau(grid_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Local continuous 1D/2D parameter plateau scoring & centroid grid point selection.

    S_plateau = 0.30 * S_dir + 0.30 * S_neighbor + 0.25 * S_cross_period + 0.15 * S_peak_retention
    """
    if not grid_results:
        return {"passed": False, "plateau_score": 0.0, "rep_idx": 0}
    if len(grid_results) == 1:
        r0 = grid_results[0]
        h1, h2 = float(r0.get("half1_score", 0.0)), float(r0.get("half2_score", 0.0))
        s_cp = 1.0 if (h1 > 0 and h2 > 0) else (0.5 if (h1 > 0 or h2 > 0) else 0.0)
        sc = 0.30 * 1.0 + 0.30 * 1.0 + 0.25 * s_cp + 0.15 * 1.0
        return {
            "passed": bool(sc >= 0.50),
            "plateau_score": round(sc, 4),
            "s_dir": 1.0,
            "s_neighbor": 1.0,
            "s_cross_period": round(s_cp, 4),
            "s_peak_retention": 1.0,
            "rep_idx": 0,
            "neighborhood_size": 1,
        }

    coord_to_idx = {tuple(r["grid_coord"]): i for i, r in enumerate(grid_results)}
    peak_score = max(float(r.get("primary_score", 0.0)) for r in grid_results)
    if peak_score <= 1e-9:
        return {"passed": False, "plateau_score": 0.0, "rep_idx": 0, "neighborhood_size": 0}

    best_center_info: dict[str, Any] | None = None
    for i, r in enumerate(grid_results):
        coord = tuple(r["grid_coord"])
        center_sc = float(r.get("primary_score", 0.0))
        center_sgn = int(r.get("sign", 1))
        if center_sc <= 0:
            continue

        nb_indices = []
        for oc, oi in coord_to_idx.items():
            if len(oc) == len(coord) and all(abs(oc[d] - coord[d]) <= 1 for d in range(len(coord))):
                nb_indices.append(oi)

        nb_scores = [float(grid_results[j].get("primary_score", 0.0)) for j in nb_indices]
        nb_signs = [int(grid_results[j].get("sign", 1)) for j in nb_indices]
        s_dir = float(np.mean([1.0 if s == center_sgn else 0.0 for s in nb_signs]))
        s_neighbor = float(min(1.0, max(0.0, np.mean(nb_scores) / max(center_sc, 1e-9))))
        cross_ok = [
            1.0 if (float(grid_results[j].get("half1_score", 0.0)) > 0 and float(grid_results[j].get("half2_score", 0.0)) > 0) else 0.0
            for j in nb_indices
        ]
        s_cross = float(np.mean(cross_ok))
        s_peak = float(min(1.0, max(0.0, center_sc / peak_score)))
        score = 0.30 * s_dir + 0.30 * s_neighbor + 0.25 * s_cross + 0.15 * s_peak

        valid_nbs = [j for j in nb_indices if float(grid_results[j].get("primary_score", 0.0)) > 0 and int(grid_results[j].get("sign", 1)) == center_sgn]
        if valid_nbs:
            mean_c = np.mean([grid_results[j]["grid_coord"] for j in valid_nbs], axis=0)
            rep_idx = min(valid_nbs, key=lambda j: float(np.sum((np.array(grid_results[j]["grid_coord"]) - mean_c) ** 2)))
        else:
            rep_idx = i

        info = {
            "passed": bool(score >= 0.50),
            "plateau_score": round(score, 4),
            "s_dir": round(s_dir, 4),
            "s_neighbor": round(s_neighbor, 4),
            "s_cross_period": round(s_cross, 4),
            "s_peak_retention": round(s_peak, 4),
            "rep_idx": int(rep_idx),
            "neighborhood_size": len(nb_indices),
        }
        if best_center_info is None or info["plateau_score"] > best_center_info["plateau_score"]:
            best_center_info = info

    return best_center_info or {"passed": False, "plateau_score": 0.0, "rep_idx": 0, "neighborhood_size": 0}

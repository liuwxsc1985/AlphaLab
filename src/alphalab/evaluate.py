"""Factor evaluation: IC, RankIC, Newey-West t, BH-FDR, quantiles, decay, and clustering."""

from __future__ import annotations

import math
from typing import Any

import bottleneck as bn
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform


def newey_west_t(series: np.ndarray, max_lag: int | None = None) -> tuple[float, float, float]:
    """Return (mean, nw_se, nw_t) for a 1D daily IC/return series using Bartlett kernel."""
    x = np.asarray(series, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 5:
        return (float(np.mean(x)) if n else float("nan"), float("nan"), float("nan"))
    mu = float(np.mean(x))
    e = x - mu
    lag = int(max_lag) if max_lag is not None else max(1, int(math.floor(4.0 * (n / 100.0) ** (2.0 / 9.0))))
    lag = min(lag, n - 1)
    gamma0 = float(np.dot(e, e) / n)
    var = gamma0
    for k in range(1, lag + 1):
        wk = 1.0 - k / (lag + 1.0)
        gammak = float(np.dot(e[k:], e[:-k]) / n)
        var += 2.0 * wk * gammak
    if var <= 0.0 or not math.isfinite(var):
        return (mu, 0.0, float("nan"))
    se = math.sqrt(var / n)
    return (mu, se, mu / se)


def bh_fdr(p_values: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR adjusted q-values."""
    p = np.asarray(p_values, dtype=np.float64)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    m = int(ok.sum())
    if m == 0:
        return q
    pv = np.clip(p[ok], 0.0, 1.0)
    order = np.argsort(pv)
    ranked = pv[order]
    adj = np.empty(m, dtype=np.float64)
    running_min = 1.0
    for i in range(m - 1, -1, -1):
        val = ranked[i] * m / (i + 1)
        running_min = min(running_min, val)
        adj[i] = running_min
    out = np.empty(m, dtype=np.float64)
    out[order] = np.clip(adj, 0.0, 1.0)
    q[ok] = out
    return q


def _row_pearson(x: np.ndarray, y: np.ndarray, mask: np.ndarray, min_stocks: int = 30) -> np.ndarray:
    """Vectorized daily cross-sectional Pearson correlation."""
    valid = mask & np.isfinite(x) & np.isfinite(y)
    cnt = np.sum(valid, axis=1)
    xv = np.where(valid, x, 0.0).astype(np.float64)
    yv = np.where(valid, y, 0.0).astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        mx = np.sum(xv, axis=1, keepdims=True) / cnt[:, None]
        my = np.sum(yv, axis=1, keepdims=True) / cnt[:, None]
        dx = np.where(valid, xv - mx, 0.0)
        dy = np.where(valid, yv - my, 0.0)
        sxx = np.sum(dx * dx, axis=1)
        syy = np.sum(dy * dy, axis=1)
        sxy = np.sum(dx * dy, axis=1)
        denom = np.sqrt(sxx * syy)
        ic = np.where((cnt >= min_stocks) & (denom > 0), sxy / denom, np.nan)
    return ic


def daily_ic_series(
    factor: np.ndarray,
    label: np.ndarray,
    mask: np.ndarray,
    *,
    min_stocks: int = 30,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return daily (pearson_ic, rank_ic, coverage_ratio)."""
    valid = mask & np.isfinite(factor) & np.isfinite(label)
    f_masked = np.where(valid, factor, np.nan)
    y_masked = np.where(valid, label, np.nan)

    ic = _row_pearson(f_masked, y_masked, valid, min_stocks=min_stocks)
    rf = bn.nanrankdata(f_masked.astype(np.float64), axis=1)
    ry = bn.nanrankdata(y_masked.astype(np.float64), axis=1)
    rank_ic = _row_pearson(rf, ry, valid, min_stocks=min_stocks)

    u_cnt = np.sum(mask, axis=1)
    v_cnt = np.sum(valid, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        cov = np.where(u_cnt > 0, v_cnt / u_cnt, np.nan)
    return ic, rank_ic, cov


def daily_quantile_returns(
    factor: np.ndarray,
    label: np.ndarray,
    mask: np.ndarray,
    *,
    n_groups: int = 10,
    min_stocks: int = 50,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (group_rets (T, G), bench_ret (T,)) using factor ranks at close of day T."""
    valid = mask & np.isfinite(factor) & np.isfinite(label)
    f_masked = np.where(valid, factor, np.nan).astype(np.float64)
    y_masked = np.where(valid, label, np.nan).astype(np.float64)

    T = factor.shape[0]
    g_rets = np.full((T, n_groups), np.nan, dtype=np.float64)
    b_rets = np.full(T, np.nan, dtype=np.float64)

    ranks = bn.nanrankdata(f_masked, axis=1)
    cnts = np.sum(valid, axis=1)
    for t in range(T):
        c = int(cnts[t])
        if c < min_stocks:
            continue
        yt = y_masked[t]
        rt = ranks[t]
        v = valid[t]
        b_rets[t] = float(np.mean(yt[v]))
        pct = (rt[v] - 0.5) / c
        g_idx = np.clip((pct * n_groups).astype(np.int32), 0, n_groups - 1)
        yv = yt[v]
        sums = np.bincount(g_idx, weights=yv, minlength=n_groups)
        g_cnt = np.bincount(g_idx, minlength=n_groups)
        with np.errstate(divide="ignore", invalid="ignore"):
            g_rets[t] = np.where(g_cnt > 0, sums / g_cnt, np.nan)
    return g_rets, b_rets


def summarize_ic(
    ic: np.ndarray,
    rank_ic: np.ndarray,
    cov: np.ndarray,
    dates: np.ndarray,
    *,
    nw_lag: int | None = None,
) -> dict[str, Any]:
    from scipy.stats import norm

    ric_ok = rank_ic[np.isfinite(rank_ic)]
    ic_ok = ic[np.isfinite(ic)]
    mean_ic, _, nwt_ic = newey_west_t(ic, max_lag=nw_lag)
    mean_ric, se_ric, nwt_ric = newey_west_t(rank_ic, max_lag=nw_lag)
    std_ric = float(np.std(ric_ok, ddof=1)) if len(ric_ok) >= 2 else float("nan")
    icir_daily = mean_ric / std_ric if (std_ric and math.isfinite(std_ric) and std_ric > 0) else float("nan")
    icir_ann = icir_daily * math.sqrt(252.0) if math.isfinite(icir_daily) else float("nan")
    pos_ratio = float(np.mean(ric_ok > 0)) if len(ric_ok) else float("nan")
    p_val = float(2.0 * (1.0 - norm.cdf(abs(nwt_ric)))) if math.isfinite(nwt_ric) else float("nan")

    # Yearly RankIC breakdown
    years = dates.astype("datetime64[Y]").astype(int) + 1970
    yearly: dict[int, float] = {}
    for y in np.unique(years):
        ry = rank_ic[years == y]
        ry = ry[np.isfinite(ry)]
        if len(ry) >= 20:
            yearly[int(y)] = float(np.mean(ry))
    sign = 1.0 if (math.isfinite(mean_ric) and mean_ric >= 0) else -1.0
    same_sign_ratio = (
        float(np.mean([1.0 if v * sign > 0 else 0.0 for v in yearly.values()])) if yearly else float("nan")
    )

    return {
        "n_days": int(len(ric_ok)),
        "coverage": float(np.nanmean(cov)) if np.isfinite(cov).any() else float("nan"),
        "ic_mean": mean_ic,
        "ic_nw_t": nwt_ic,
        "rank_ic_mean": mean_ric,
        "rank_ic_std": std_ric,
        "rank_ic_nw_se": se_ric,
        "rank_ic_nw_t": nwt_ric,
        "rank_ic_p": p_val,
        "icir_daily": icir_daily,
        "icir_ann": icir_ann,
        "pos_ratio": pos_ratio,
        "same_sign_year_ratio": same_sign_ratio,
        "yearly_rank_ic": yearly,
    }


def quantile_monotonicity(group_means: np.ndarray) -> float:
    """Spearman correlation between group index 0..G-1 and mean returns."""
    from scipy.stats import spearmanr

    g = np.asarray(group_means, dtype=np.float64)
    if np.sum(np.isfinite(g)) < 3:
        return float("nan")
    idx = np.arange(len(g), dtype=np.float64)[np.isfinite(g)]
    vals = g[np.isfinite(g)]
    rho, _ = spearmanr(idx, vals)
    return float(rho)


def cluster_factors_by_corr(
    corr_matrix: np.ndarray,
    scores: np.ndarray,
    threshold: float = 0.70,
) -> tuple[np.ndarray, list[int]]:
    """Agglomerative clustering on |corr| > threshold; keep highest |score| representative per cluster.

    Returns:
      cluster_ids: (K,) int cluster assignment (1-indexed)
      representatives: list of kept factor indices
    """
    K = corr_matrix.shape[0]
    if K == 0:
        return np.empty(0, dtype=np.int32), []
    if K == 1:
        return np.array([1], dtype=np.int32), [0]
    c = np.clip(np.abs(np.nan_to_num(corr_matrix, nan=0.0)), 0.0, 1.0)
    np.fill_diagonal(c, 1.0)
    dist = 1.0 - c
    dist = 0.5 * (dist + dist.T)
    np.fill_diagonal(dist, 0.0)
    condensed = squareform(dist, checks=False)
    Z = linkage(condensed, method="average")
    cluster_ids = fcluster(Z, t=1.0 - threshold, criterion="distance")
    reps: list[int] = []
    for cid in np.unique(cluster_ids):
        members = np.where(cluster_ids == cid)[0]
        best = members[int(np.argmax(np.abs(np.nan_to_num(scores[members], nan=0.0))))]
        reps.append(int(best))
    return cluster_ids.astype(np.int32), sorted(reps)

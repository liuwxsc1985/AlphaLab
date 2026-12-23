"""Baseline composite models: M1 (equal-weight rank) and M2 (rolling purged Ridge)."""

from __future__ import annotations

import datetime as dt
from typing import Any

import numpy as np

from alphalab.neutralize import cs_rank_pct, cs_zscore


def build_m1_equal_rank(
    factors: list[np.ndarray],
    mask: np.ndarray,
    *,
    directions: list[int] | None = None,
) -> np.ndarray:
    """M1: Equal-weight average of cross-sectional rank percentiles (strictly day-T, zero fitting)."""
    if not factors:
        raise ValueError("factors list must be non-empty")
    dirs = directions if directions is not None else [1] * len(factors)
    T, N = mask.shape
    sum_r = np.zeros((T, N), dtype=np.float64)
    cnt_r = np.zeros((T, N), dtype=np.int16)
    for fm, d in zip(factors, dirs):
        r = cs_rank_pct(fm * float(d), mask)
        ok = np.isfinite(r)
        sum_r[ok] += r[ok]
        cnt_r[ok] += 1
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(cnt_r > 0, sum_r / cnt_r, np.nan)
    return out.astype(np.float32)


def build_m2_rolling_ridge(
    factors: list[np.ndarray],
    mask: np.ndarray,
    y_target: np.ndarray,
    label_end_idx: np.ndarray,
    dates: np.ndarray,
    *,
    train_years: int = 4,
    step_months: int = 3,
    predict_start: str = "2020-01-01",
    predict_end: str = "2026-12-05",
    alpha: float = 1e4,
    nonneg: bool = False,
    min_train_days: int = 120,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """M2: Causal rolling Ridge regression with strict label-maturity purging.

    Fits weights strictly on train window [t0, t_pred_start) where label_end_idx < t_pred_start,
    using daily cross-sectional standardized features and cross-sectional standardized target.
    Returns (predicted_score (T, N), fold_logs).
    """
    K = len(factors)
    T, N = mask.shape
    Z = [cs_zscore(fm, mask, winsorize=True, n_mad=5.0) for fm in factors]
    # Also standardize target strictly per day inside training (never touched during predict!)
    yz = cs_zscore(y_target, mask, winsorize=True, n_mad=5.0)

    pred = np.full((T, N), np.nan, dtype=np.float32)
    fold_logs: list[dict[str, Any]] = []

    cur = dt.date.fromisoformat(predict_start)
    end_lim = dt.date.fromisoformat(predict_end)

    # Precompute daily normal-equation summaries (X'X, X'y) to make rolling Ridge blazing fast (<1s!)
    xtx_daily = np.zeros((T, K, K), dtype=np.float64)
    xty_daily = np.zeros((T, K), dtype=np.float64)
    valid_day = np.zeros(T, dtype=bool)
    for t in range(T):
        v = mask[t] & np.isfinite(yz[t])
        for k in range(K):
            v &= np.isfinite(Z[k][t])
        if int(v.sum()) < 50:
            continue
        Xt = np.column_stack([Z[k][t, v].astype(np.float64) for k in range(K)])
        yt = yz[t, v].astype(np.float64)
        # Equal-weight every trading day (normalize by stock count)
        n_obs = float(len(yt))
        xtx_daily[t] = (Xt.T @ Xt) / n_obs
        xty_daily[t] = (Xt.T @ yt) / n_obs
        valid_day[t] = True

    while cur < end_lim:
        nm = cur.month + step_months
        ny = cur.year + (nm - 1) // 12
        nm = ((nm - 1) % 12) + 1
        nxt = min(dt.date(ny, nm, 1), end_lim)
        t_start = dt.date(cur.year - train_years, cur.month, cur.day)

        i_tr0 = int(np.searchsorted(dates, np.datetime64(t_start, "D"), side="left"))
        i_pr0 = int(np.searchsorted(dates, np.datetime64(cur, "D"), side="left"))
        i_pr1 = int(np.searchsorted(dates, np.datetime64(nxt, "D"), side="left"))
        if i_pr1 <= i_pr0:
            cur = nxt
            continue

        # Strict purge: only include train days t whose label_end_idx[t] < i_pr0!
        tr_idx = np.arange(i_tr0, i_pr0)
        tr_ok = tr_idx[valid_day[tr_idx] & (label_end_idx[tr_idx] >= 0) & (label_end_idx[tr_idx] < i_pr0)]
        if tr_ok.size < min_train_days:
            cur = nxt
            continue

        A = np.sum(xtx_daily[tr_ok], axis=0) + (alpha / 1000.0) * np.eye(K)
        b = np.sum(xty_daily[tr_ok], axis=0)
        w = np.linalg.solve(A, b)
        if nonneg:
            w = np.maximum(w, 0.0)
            s = float(np.sum(np.abs(w)))
            if s > 0:
                w = w / s
        else:
            s = float(np.sum(np.abs(w)))
            if s > 0:
                w = w / s

        # Predict strictly using Z[k][t] for t in [i_pr0, i_pr1)
        for t in range(i_pr0, i_pr1):
            num = np.zeros(N, dtype=np.float64)
            wsum = np.zeros(N, dtype=np.float64)
            for k in range(K):
                zk = Z[k][t]
                ok = np.isfinite(zk) & mask[t]
                num[ok] += w[k] * zk[ok]
                wsum[ok] += abs(w[k])
            with np.errstate(divide="ignore", invalid="ignore"):
                pred[t] = np.where(wsum > 0, num / wsum, np.nan).astype(np.float32)

        fold_logs.append(
            {
                "train_start": str(t_start),
                "predict_start": str(cur),
                "predict_end": str(nxt),
                "n_train_days": int(tr_ok.size),
                "weights": [round(float(v), 4) for v in w],
            }
        )
        cur = nxt

    return pred, fold_logs

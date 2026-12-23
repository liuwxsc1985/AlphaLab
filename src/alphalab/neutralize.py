"""Cross-sectional winsorization, standardization, and OLS neutralization (strictly per date T)."""

from __future__ import annotations

import numpy as np


def cs_winsorize_mad(x: np.ndarray, mask: np.ndarray, n_mad: float = 5.0) -> np.ndarray:
    """Strictly same-day cross-sectional MAD winsorization."""
    T, N = x.shape
    out = np.full((T, N), np.nan, dtype=np.float32)
    for t in range(T):
        v = mask[t] & np.isfinite(x[t])
        if int(v.sum()) < 10:
            continue
        vals = x[t, v].astype(np.float64)
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med)))
        if mad > 0:
            scale = 1.4826 * mad * n_mad
            vals = np.clip(vals, med - scale, med + scale)
        out[t, v] = vals.astype(np.float32)
    return out


def cs_zscore(x: np.ndarray, mask: np.ndarray, winsorize: bool = True, n_mad: float = 5.0) -> np.ndarray:
    """Strictly same-day cross-sectional MAD winsorize + z-score."""
    base = cs_winsorize_mad(x, mask, n_mad=n_mad) if winsorize else np.where(mask, x, np.nan).astype(np.float32)
    T, N = base.shape
    out = np.full((T, N), np.nan, dtype=np.float32)
    for t in range(T):
        v = mask[t] & np.isfinite(base[t])
        if int(v.sum()) < 10:
            continue
        vals = base[t, v].astype(np.float64)
        mu = float(np.mean(vals))
        sd = float(np.std(vals, ddof=1))
        if sd > 1e-12:
            out[t, v] = ((vals - mu) / sd).astype(np.float32)
    return out


def cs_rank_pct(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Strictly same-day percentile rank centered in [-0.5, 0.5] (NaN preserved)."""
    import bottleneck as bn

    arr = np.where(mask & np.isfinite(x), x, np.nan).astype(np.float64)
    r = bn.nanrankdata(arr, axis=1)
    cnt = np.sum(np.isfinite(arr), axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = r / cnt - 0.5
    return np.where(cnt >= 10, out, np.nan).astype(np.float32)


def neutralize_cs(
    factor: np.ndarray,
    mask: np.ndarray,
    *,
    controls: list[np.ndarray] | None = None,
    industry_codes: np.ndarray | None = None,
    standardize_out: bool = True,
    min_obs: int = 50,
    ridge: float = 1e-6,
) -> np.ndarray:
    """Daily cross-sectional OLS residualization of `factor` on `controls` and optional `industry_codes`.

    Note: strictly uses day-T cross-section only (zero lookahead). If `industry_codes` comes from
    static stock_basic.industry, callers MUST label the output as non-PIT industry neutralization.
    """
    T, N = factor.shape
    ctrls = controls or []
    K = len(ctrls)
    out = np.full((T, N), np.nan, dtype=np.float32)

    # Pre-encode static industry dummies (drop unused codes per day)
    has_ind = industry_codes is not None
    ind_int = None
    if has_ind:
        ind_int = np.asarray(industry_codes, dtype=np.int32)

    f_clean = cs_winsorize_mad(factor, mask, n_mad=5.0)
    ctrl_clean = [cs_zscore(c, mask, winsorize=True, n_mad=5.0) for c in ctrls]

    for t in range(T):
        v = mask[t] & np.isfinite(f_clean[t])
        for c in ctrl_clean:
            v &= np.isfinite(c[t])
        idx = np.where(v)[0]
        m = idx.size
        if m < max(min_obs, K + 10):
            continue

        y = f_clean[t, idx].astype(np.float64)
        # Subtract industry means first (Frisch-Waugh-Lovell) for speed & exactness!
        if has_ind and ind_int is not None:
            g = ind_int[idx]
            valid_g = g >= 0
            if int(valid_g.sum()) < min_obs:
                continue
            idx = idx[valid_g]
            y = y[valid_g]
            g = g[valid_g]
            m = idx.size
            uniq_g, inv_g = np.unique(g, return_inverse=True)
            G = len(uniq_g)
            cnt_g = np.bincount(inv_g, minlength=G).astype(np.float64)
            # Only demean industries with >= 2 obs; singletons drop residual to 0 (safe)
            y_mean_g = np.bincount(inv_g, weights=y, minlength=G) / np.maximum(cnt_g, 1.0)
            y_d = y - y_mean_g[inv_g]
            if K > 0:
                X_d = np.empty((m, K), dtype=np.float64)
                for k_i, c in enumerate(ctrl_clean):
                    xk = c[t, idx].astype(np.float64)
                    xk_mg = np.bincount(inv_g, weights=xk, minlength=G) / np.maximum(cnt_g, 1.0)
                    X_d[:, k_i] = xk - xk_mg[inv_g]
                A = X_d.T @ X_d + ridge * np.eye(K)
                b = X_d.T @ y_d
                beta = np.linalg.solve(A, b)
                res = y_d - X_d @ beta
            else:
                res = y_d
            # Zero out singleton industries to avoid noise
            res[cnt_g[inv_g] < 2] = np.nan
        else:
            if K > 0:
                X = np.ones((m, K + 1), dtype=np.float64)
                for k_i, c in enumerate(ctrl_clean):
                    X[:, k_i + 1] = c[t, idx].astype(np.float64)
                reg = ridge * np.eye(K + 1)
                reg[0, 0] = 0.0
                beta = np.linalg.solve(X.T @ X + reg, X.T @ y)
                res = y - X @ beta
            else:
                res = y - float(np.mean(y))

        if standardize_out:
            ok_r = np.isfinite(res)
            if int(ok_r.sum()) >= 10:
                sd = float(np.std(res[ok_r], ddof=1))
                mu = float(np.mean(res[ok_r]))
                if sd > 1e-12:
                    res[ok_r] = (res[ok_r] - mu) / sd
                else:
                    res[ok_r] = np.nan
        out[t, idx] = res.astype(np.float32)
    return out

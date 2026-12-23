"""V13.4-Lite (Bal & LowDD) Standalone Reference Implementation for AlphaLab Verification.

Self-contained, zero-lookahead Python module implementing:
  1. Stock-Core Veto Layers:
       - Beta15  : 120d rolling market beta top-15% exclusion
       - JT12    : Joint tail-risk veto max(rank(pledge_ratio), rank(amount_cv_60) - 0.05) top-12% exclusion
       - SW1_Cap : Soft industry cap (max 5 stocks / 33.3% per SW1 industry in 15-stock portfolio)
  2. Outer Dynamic Risk Engine (V13.4-Lite):
       - CVAR(45, vt=0.14, k=2, floor=0.50) tail-loss volatility scaling
       - Exp250(w=40, q70..q90, cap=0.60) + DB015 deadband macro bond-spread equity cap
       - 100% released equity weight routed to B10Y (respecting GOLD <= 10% hard cap)
  3. Built-in Strict Causal Truncation Self-Test (verifies max abs weight diff == 0.0).

All signals are strictly T-close causal and executed at T+1 open (delay=1), 20bp one-way base cost.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# =============================================================================
# 1. STOCK-CORE VETO & SELECTION HELPERS (Beta15 + JT12 + SW1_Cap_5)
# =============================================================================

def cs_pct_rank(panel: np.ndarray, pool_mask: np.ndarray) -> np.ndarray:
    """Cross-sectional percentile rank in [0, 1] strictly within pool_mask."""
    T, N = panel.shape
    out = np.full((T, N), np.nan, dtype=np.float32)
    for t in range(T):
        m = pool_mask[t] & np.isfinite(panel[t])
        cnt = int(m.sum())
        if cnt < 2:
            continue
        vals = panel[t, m]
        order = np.argsort(vals, kind="mergesort")
        ranks = np.empty(cnt, dtype=np.float64)
        ranks[order] = np.linspace(0.0, 1.0, cnt)
        out[t, m] = ranks.astype(np.float32)
    return out


def make_top_veto(
    factor: np.ndarray,
    pool_mask: np.ndarray,
    base_block: np.ndarray,
    frac: float,
) -> np.ndarray:
    """Exclude top `frac` (e.g. 0.15 or 0.12) highest-risk stocks among eligible pool."""
    T, N = factor.shape
    veto = np.zeros((T, N), dtype=bool)
    for t in range(T):
        elig = pool_mask[t] & (~base_block[t]) & np.isfinite(factor[t])
        if elig.sum() < 20:
            continue
        thr = np.nanpercentile(factor[t, elig], 100.0 * (1.0 - frac))
        veto[t, elig] = factor[t, elig] >= thr
    return veto


def compute_beta120(close: np.ndarray, index_close: np.ndarray, window: int = 120) -> np.ndarray:
    """120-day rolling market beta: Cov(r_i, r_m) / Var(r_m), strictly causal."""
    cdf = pd.DataFrame(close, dtype=np.float64).ffill()
    ret = cdf.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
    mkt = pd.Series(index_close, dtype=np.float64).ffill().pct_change(fill_method=None)
    mkt = mkt.replace([np.inf, -np.inf], np.nan)
    min_p = max(60, window // 2)
    cov = ret.rolling(window, min_periods=min_p).cov(mkt)
    var = mkt.rolling(window, min_periods=min_p).var()
    beta = cov.div(var.where(var > 1e-12), axis=0)
    return beta.to_numpy(dtype=np.float32)


def compute_amount_cv60(amount: np.ndarray, window: int = 60) -> np.ndarray:
    """60-day turnover/amount coefficient of variation: std(ddof=1) / mean, clipped [0, 5]."""
    amt = np.where(np.isfinite(amount) & (amount > 0), amount, np.nan).astype(np.float64)
    df = pd.DataFrame(amt)
    min_p = max(15, window // 2)
    mu = df.rolling(window, min_periods=min_p).mean().to_numpy(dtype=np.float64)
    sd = df.rolling(window, min_periods=min_p).std(ddof=1).to_numpy(dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        cv = np.clip(np.where(mu > 0, sd / mu, np.nan), 0.0, 5.0)
    return cv.astype(np.float32)


def build_v134_stock_block_mask(
    v8_block: np.ndarray,
    base_block: np.ndarray,
    pool_mask: np.ndarray,
    close: np.ndarray,
    amount: np.ndarray,
    index_close: np.ndarray,
    pledge_ratio_pit: np.ndarray,
) -> np.ndarray:
    """Build combined boolean block mask: v8_block | Beta15 | JT12.

    Parameters
    ----------
    v8_block : (T, N) bool
        Existing V8_S5_Combo block mask (base_block | v8_veto15).
    base_block : (T, N) bool
        Basic tradability / ST / fundamental mine block mask.
    pool_mask : (T, N) bool
        PIT-1800 dynamic constituent membership mask.
    close, amount : (T, N) float
        Daily close and traded amount panels.
    index_close : (T,) float
        Market benchmark index close series (e.g., CSI 300).
    pledge_ratio_pit : (T, N) float
        Point-in-time aligned share-pledge ratio (strictly by announcement/end_date, zero lookahead).
    """
    beta120 = compute_beta120(close, index_close, window=120)
    veto_beta15 = make_top_veto(beta120, pool_mask, base_block, frac=0.15)

    amt_cv60 = compute_amount_cv60(amount, window=60)
    rk_amt = np.nan_to_num(cs_pct_rank(amt_cv60, pool_mask), nan=0.5).astype(np.float32)
    rk_pr = np.nan_to_num(cs_pct_rank(pledge_ratio_pit, pool_mask), nan=0.0).astype(np.float32)
    jt_fac = np.maximum(rk_pr, rk_amt - 0.05).astype(np.float32)
    veto_jt12 = make_top_veto(jt_fac, pool_mask, base_block, frac=0.12)

    return v8_block | veto_beta15 | veto_jt12


def select_top_k_with_sw1_cap(
    scores_t: np.ndarray,
    eligible_t: np.ndarray,
    sw1_industry: np.ndarray,
    k: int = 15,
    sw1_cap: int = 5,
) -> list[int]:
    """Select top-K stocks on date t enforcing max `sw1_cap` (5 / 33.3%) per SW1 industry."""
    idx = np.where(eligible_t & np.isfinite(scores_t))[0]
    order = idx[np.argsort(-scores_t[idx], kind="mergesort")]
    chosen: list[int] = []
    ind_cnt: dict[str, int] = {}
    for j in order:
        ind = str(sw1_industry[j])
        if ind_cnt.get(ind, 0) >= sw1_cap:
            continue
        chosen.append(int(j))
        ind_cnt[ind] = ind_cnt.get(ind, 0) + 1
        if len(chosen) >= k:
            break
    return chosen


# =============================================================================
# 2. OUTER DYNAMIC RISK ENGINE (V13.4-Lite: CVAR(45, 0.14) + Exp250 + DB015)
# =============================================================================

def rolling_cum_ret(ret: pd.Series, window: int = 40) -> pd.Series:
    """Rolling cumulative compounded return over `window` trading days."""
    min_p = max(window // 2, 10)
    return (1.0 + ret.fillna(0.0)).rolling(window, min_periods=min_p).apply(np.prod, raw=True) - 1.0


def rolling_cvar_vol(eq_ret: pd.Series, window: int = 45, k: int = 2) -> pd.Series:
    """Strictly causal tail-loss volatility proxy: mean of worst `k` daily losses over `window` days."""
    arr = eq_ret.to_numpy(dtype=np.float64)
    out = np.full(len(arr), np.nan)
    start = max(10, window // 2) - 1
    for i in range(start, len(arr)):
        win = arr[max(0, i - window + 1) : i + 1]
        worst = np.sort(win)[: min(k, len(win))]
        out[i] = float(-np.mean(np.minimum(worst, 0.0)))
    return pd.Series(out * np.sqrt(252.0) / 1.96, index=eq_ret.index)


def apply_deadband(raw_series: pd.Series, deadband: float = 0.15) -> pd.Series:
    """Stateful absolute-change deadband filter to suppress minor turnover noise."""
    if deadband <= 0.0:
        return raw_series
    arr = raw_series.to_numpy(dtype=np.float64)
    out = np.empty_like(arr)
    cur = arr[0]
    for i in range(len(arr)):
        if i == 0 or abs(arr[i] - cur) >= deadband:
            cur = arr[i]
        out[i] = cur
    return pd.Series(out, index=raw_series.index)


def compute_v134_lite_scale(
    ret_df: pd.DataFrame,
    eq_col: str = "V8",
    bond_long_col: str = "B10Y",
    bond_short_col: str = "BSHORT",
    w_cvar: int = 45,
    vt: float = 0.14,
    k_tail: int = 2,
    floor: float = 0.50,
    w_spread: int = 40,
    exp_min_periods: int = 250,
    q_lo: float = 0.70,
    q_hi: float = 0.90,
    cap_floor: float = 0.60,
    deadband: float = 0.15,
) -> pd.Series:
    """Compute daily V13.4-Lite equity scale factor sc_lite(t) in [floor, 1.0].

    Strictly causal: all inputs use data <= t, and bond spread is lagged by 1 day (.shift(1)).
    Designed to be applied to T-day target weights and executed at T+1 open (delay=1).
    """
    eq_ret = ret_df[eq_col].fillna(0.0)

    # Component 1: Simplified CVAR tail-loss volatility scaling (BADVOL_GATE removed)
    cvar_v = rolling_cvar_vol(eq_ret, window=w_cvar, k=k_tail)
    s_cvar = (vt / cvar_v.replace(0.0, np.nan)).clip(floor, 1.0).fillna(1.0)

    # Component 2: Expanding-quantile bond-spread macro cap + deadband
    ok_bond = ret_df[bond_long_col].notna()
    sp_l1 = (
        rolling_cum_ret(ret_df[bond_long_col], w_spread)
        - rolling_cum_ret(ret_df[bond_short_col], w_spread)
    ).shift(1)
    lo = sp_l1.expanding(min_periods=exp_min_periods).quantile(q_lo)
    hi = sp_l1.expanding(min_periods=exp_min_periods).quantile(q_hi)
    xr = ((sp_l1 - lo) / (hi - lo).clip(lower=0.004)).clip(0.0, 1.0).fillna(0.0)
    xr = xr.where(ok_bond & lo.notna(), 0.0)

    cap_raw = (1.0 - (1.0 - cap_floor) * xr).reindex(eq_ret.index).fillna(1.0)
    cap_db = apply_deadband(cap_raw, deadband=deadband)

    return pd.Series(np.minimum(s_cvar.to_numpy(), cap_db.to_numpy()), index=eq_ret.index)


def apply_v134_lite_overlay(
    base_target_weights: pd.DataFrame,
    ret_df: pd.DataFrame,
    eq_col: str = "V8",
    park_col: str = "B10Y",
    **kwargs,
) -> pd.DataFrame:
    """Apply V13.4-Lite equity scale to V13_Bal_Hyst or V13_LowDD_Guard target weights.

    100% of released equity weight is routed to `park_col` (B10Y).
    """
    sc = compute_v134_lite_scale(ret_df, eq_col=eq_col, bond_long_col=park_col, **kwargs)
    t = base_target_weights.copy()
    sc_al = sc.reindex(t.index).fillna(1.0).clip(0.0, 1.0)
    freed = t[eq_col] * (1.0 - sc_al)
    t[eq_col] = t[eq_col] * sc_al
    t[park_col] = t[park_col] + freed
    return t


# =============================================================================
# 3. BUILT-IN ZERO-LOOKAHEAD CAUSAL TRUNCATION SELF-TEST
# =============================================================================

def _self_test_zero_lookahead() -> None:
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2017-01-03", periods=1000)
    ret_df = pd.DataFrame(
        {
            "V8": rng.normal(0.0005, 0.012, size=len(dates)),
            "B10Y": rng.normal(0.0002, 0.0025, size=len(dates)),
            "BSHORT": rng.normal(0.00008, 0.0003, size=len(dates)),
        },
        index=dates,
    )
    sc_full = compute_v134_lite_scale(ret_df)
    for cut in (400, 750):
        sc_trunc = compute_v134_lite_scale(ret_df.iloc[:cut])
        max_diff = float((sc_trunc - sc_full.iloc[:cut]).abs().max())
        assert max_diff == 0.0, f"Lookahead detected at cut={cut}: {max_diff}"
    print(f"[PASS] V13.4-Lite causal truncation self-test passed (max_diff = 0.0, mean_scale = {sc_full.mean():.4f})")


if __name__ == "__main__":
    _self_test_zero_lookahead()

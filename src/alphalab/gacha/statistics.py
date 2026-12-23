"""Statistical confirmation gate: continuous NW(lag=20), block bootstrap, BY-FDR, DSR, placebo breaker."""
from __future__ import annotations

import math
from typing import Any

import numpy as np


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    """Acklam-style inverse standard normal CDF approximation (accurate to ~1e-9)."""
    p = min(max(float(p), 1e-12), 1.0 - 1e-12)
    a = [-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00]
    b = [-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
         3.754408661907416e00]
    plow, phigh = 0.02425, 1.0 - 0.02425
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    if p <= phigh:
        q = p - 0.5
        r = q * q
        return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)


def newey_west_t_continuous(series: np.ndarray, lags: int = 20) -> tuple[float, float]:
    """Newey-West HAC t-stat and two-sided p-value on a continuous daily series.

    Uses Bartlett kernel with `lags` (default 20 for overlapping 20-day forward labels).
    """
    arr = np.asarray(series, dtype=np.float64)
    ok = np.isfinite(arr)
    x = arr[ok]
    n = len(x)
    if n < max(30, lags + 5):
        return 0.0, 1.0
    mu = float(np.mean(x))
    xc = x - mu
    g0 = float(np.dot(xc, xc) / n)
    var = g0
    L = min(int(lags), n // 4)
    for k in range(1, L + 1):
        w = 1.0 - k / (L + 1.0)
        gk = float(np.dot(xc[k:], xc[:-k]) / n)
        var += 2.0 * w * gk
    if var <= 1e-18:
        return 0.0, 1.0
    t_val = float(mu / math.sqrt(var / n))
    p_val = float(2.0 * (1.0 - _norm_cdf(abs(t_val))))
    return t_val, p_val


def block_bootstrap_pvalue(
    series: np.ndarray,
    *,
    block_len: int = 20,
    n_boot: int = 500,
    seed: int = 42,
) -> float:
    """Moving Block Bootstrap (b=20) two-sided empirical p-value for H0: mean == 0."""
    x = np.asarray(series, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < max(30, block_len + 5):
        return 1.0
    obs = abs(float(np.mean(x)))
    xc = x - float(np.mean(x))
    max_start = n - block_len + 1
    n_blocks = (n + block_len - 1) // block_len
    rng = np.random.default_rng(seed)

    # Pre-slice overlapping blocks for vectorized sampling
    starts = rng.integers(0, max_start, size=(n_boot, n_blocks))
    offsets = np.arange(block_len)[None, None, :]
    idx = (starts[:, :, None] + offsets).reshape(n_boot, -1)[:, :n]
    boot_means = np.abs(np.mean(xc[idx], axis=1))
    return float((np.sum(boot_means >= obs) + 1.0) / (n_boot + 1.0))


def bh_fdr(p_values: np.ndarray | list[float], q: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Benjamini-Hochberg FDR control."""
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    if m == 0:
        return np.zeros(0, dtype=bool), np.zeros(0, dtype=np.float64)
    order = np.argsort(p)
    ranks = np.arange(1, m + 1, dtype=np.float64)
    adj_sorted = np.minimum.accumulate((p[order] * m / ranks)[::-1])[::-1]
    adj_sorted = np.clip(adj_sorted, 0.0, 1.0)
    adj = np.empty(m, dtype=np.float64)
    adj[order] = adj_sorted
    return adj <= q, adj


def by_fdr(p_values: np.ndarray | list[float], q: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Benjamini-Yekutieli FDR control under arbitrary dependence across correlated factors."""
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    if m == 0:
        return np.zeros(0, dtype=bool), np.zeros(0, dtype=np.float64)
    c_m = float(np.sum(1.0 / np.arange(1, m + 1, dtype=np.float64)))
    order = np.argsort(p)
    ranks = np.arange(1, m + 1, dtype=np.float64)
    adj_sorted = np.minimum.accumulate((p[order] * m * c_m / ranks)[::-1])[::-1]
    adj_sorted = np.clip(adj_sorted, 0.0, 1.0)
    adj = np.empty(m, dtype=np.float64)
    adj[order] = adj_sorted
    return adj <= q, adj


def deflated_sharpe_ratio(
    sr_ann: float,
    n_obs: int,
    n_trials: int,
    *,
    skew: float = 0.0,
    kurt: float = 3.0,
) -> float:
    """Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio probability in [0, 1]."""
    if n_obs < 10 or not math.isfinite(sr_ann):
        return 0.0
    sr_d = sr_ann / math.sqrt(252.0)
    m = max(1, int(n_trials))
    if m == 1:
        sr0_d = 0.0
    else:
        euler_gamma = 0.5772156649
        z1 = _norm_ppf(1.0 - 1.0 / m)
        z2 = _norm_ppf(1.0 - 1.0 / (m * math.e))
        # Expected maximum daily SR under null (std of daily SR ~ 1/sqrt(n_obs))
        sr0_d = ((1.0 - euler_gamma) * z1 + euler_gamma * z2) / math.sqrt(float(n_obs))
    denom_inner = max(1e-8, 1.0 - skew * sr_d + ((kurt - 1.0) / 4.0) * (sr_d * sr_d))
    z_stat = (sr_d - sr0_d) * math.sqrt(float(n_obs - 1)) / math.sqrt(denom_inner)
    return float(_norm_cdf(z_stat))


def aggregate_family_pvalues(p_values: list[float], method: str = "simes") -> float:
    """Aggregate parameter-grid p-values within one template family into a single family p-value."""
    ps = sorted(min(max(float(p), 1e-12), 1.0) for p in p_values if math.isfinite(p))
    m = len(ps)
    if m == 0:
        return 1.0
    if method == "cauchy":
        t_stat = sum(math.tan((0.5 - p) * math.pi) for p in ps) / m
        return float(min(max(0.5 - math.atan(t_stat) / math.pi, 0.0), 1.0))
    # Simes (default)
    return float(min(min(m * ps[i] / (i + 1) for i in range(m)), 1.0))


def check_placebo_circuit_breaker(
    n_placebo_total: int,
    n_placebo_passed: int,
    *,
    threshold: float = 0.02,
    min_samples: int = 20,
    step_multiplier: float = 1.15,
) -> dict[str, Any]:
    """Monitor placebo L2 pass rate; trip circuit breaker if false-positive rate > threshold."""
    rate = (n_placebo_passed / n_placebo_total) if n_placebo_total > 0 else 0.0
    tripped = (n_placebo_total >= min_samples) and (rate > threshold)
    return {
        "n_placebo_total": int(n_placebo_total),
        "n_placebo_passed": int(n_placebo_passed),
        "placebo_pass_rate": round(rate, 4),
        "threshold": float(threshold),
        "tripped": bool(tripped),
        "tighten_multiplier": float(step_multiplier) if tripped else 1.0,
    }


PURE_NOISE_PLACEBO_KINDS: tuple[str, ...] = (
    "pure_noise_ar1",
    "pure_noise_block_shift",
    "pure_noise_ind_shuffle",
)


class PlaceboCircuitBreaker:
    """Cooldown-guarded, capped, 3-track proportional circuit breaker driven ONLY by pure-noise placebos.

    `random_ast` placebos combine real market fields (e.g. $turnover, $ep_ttm) and can produce genuine
    accidental alpha hits; they are tracked separately as a diagnostic baseline and do NOT trip the breaker.
    """

    def __init__(self, gcfg: Any) -> None:
        self.base_alpha_t: float = float(gcfg.l1_alpha_min_abs_t)
        self.base_veto_avoided: float = float(gcfg.l1_veto_min_avoided_loss)
        self.base_veto_nw_t: float = float(getattr(gcfg, "l1_veto_min_nw_t", 1.5))
        self.base_regime_t: float = float(gcfg.l1_regime_min_abs_t)

        self.threshold: float = float(gcfg.placebo_max_l2_rate)
        self.min_samples: int = int(getattr(gcfg, "placebo_breaker_min_samples", 20))
        self.cooldown: int = int(getattr(gcfg, "placebo_breaker_cooldown", 20))
        self.step_mult: float = float(getattr(gcfg, "placebo_breaker_step_mult", 1.15))
        self.max_mult: float = float(getattr(gcfg, "placebo_breaker_max_mult", 1.75))

        self.noise_total: int = 0
        self.noise_passed: int = 0
        self.random_ast_total: int = 0
        self.random_ast_passed: int = 0

        self.trigger_count: int = 0
        self.last_trigger_noise_total: int = 0
        self.current_mult: float = 1.0

    @property
    def noise_rate(self) -> float:
        return (self.noise_passed / self.noise_total) if self.noise_total > 0 else 0.0

    @property
    def random_ast_rate(self) -> float:
        return (self.random_ast_passed / self.random_ast_total) if self.random_ast_total > 0 else 0.0

    def record(self, placebo_kind: str, passed_l2: bool) -> None:
        if placebo_kind in PURE_NOISE_PLACEBO_KINDS:
            self.noise_total += 1
            if passed_l2:
                self.noise_passed += 1
        else:
            self.random_ast_total += 1
            if passed_l2:
                self.random_ast_passed += 1

    def maybe_tighten(self, gcfg: Any) -> dict[str, Any]:
        """Apply proportional 3-track tightening iff pure-noise pass rate exceeds threshold & cooldown elapsed."""
        rate = self.noise_rate
        over_threshold = (self.noise_total >= self.min_samples) and (rate > self.threshold)
        cooldown_ready = (self.trigger_count == 0) or ((self.noise_total - self.last_trigger_noise_total) >= self.cooldown)
        under_cap = self.current_mult < (self.max_mult - 1e-9)

        applied = False
        if over_threshold and cooldown_ready and under_cap:
            self.trigger_count += 1
            self.last_trigger_noise_total = self.noise_total
            self.current_mult = min(self.step_mult ** self.trigger_count, self.max_mult)
            gcfg.l1_alpha_min_abs_t = round(self.base_alpha_t * self.current_mult, 4)
            gcfg.l1_veto_min_avoided_loss = round(self.base_veto_avoided * self.current_mult, 6)
            if hasattr(gcfg, "l1_veto_min_nw_t"):
                gcfg.l1_veto_min_nw_t = round(self.base_veto_nw_t * self.current_mult, 4)
            gcfg.l1_regime_min_abs_t = round(self.base_regime_t * self.current_mult, 4)
            applied = True

        return {
            "tripped": bool(over_threshold),
            "applied": bool(applied),
            "current_mult": round(self.current_mult, 4),
            "trigger_count": self.trigger_count,
            "noise_total": self.noise_total,
            "noise_passed": self.noise_passed,
            "noise_rate": round(rate, 4),
            "random_ast_total": self.random_ast_total,
            "random_ast_passed": self.random_ast_passed,
            "random_ast_rate": round(self.random_ast_rate, 4),
        }

    def summary(self) -> dict[str, Any]:
        return {
            "noise_total": self.noise_total,
            "noise_passed": self.noise_passed,
            "noise_rate": round(self.noise_rate, 4),
            "random_ast_total": self.random_ast_total,
            "random_ast_passed": self.random_ast_passed,
            "random_ast_rate": round(self.random_ast_rate, 4),
            "trigger_count": self.trigger_count,
            "current_mult": round(self.current_mult, 4),
        }

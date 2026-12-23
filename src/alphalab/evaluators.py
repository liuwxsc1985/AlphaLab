"""Pluggable factor / feature evaluators for multi-domain AlphaLab workflows.

Provides a unified `FactorEvaluator` protocol and `EvalResult` container so
expression screening and mining can target different problem types:
  - `PanelRankICEvaluator`: multi-period (T, N) panel ranking (equities, futures, etc.)
  - `CrossSectionEvaluator`: single-slice (N,) cross-sectional Spearman/Pearson/ratio IC
  - `WMAPEMarginalEvaluator`: exact WMAPE evaluation for scale-weighted regression tasks
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np
from scipy.stats import spearmanr

from alphalab.evaluate import daily_ic_series, daily_quantile_returns, quantile_monotonicity, summarize_ic
from alphalab.expr import ExprError
from alphalab.panel import GenericPanel


def wmape(y_true: np.ndarray, y_pred: np.ndarray, *, clip_nonneg: bool = True) -> float:
    """Weighted Mean Absolute Percentage Error: sum(|y - y_hat|) / sum(|y|)."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if clip_nonneg:
        yp = np.maximum(yp, 0.0)
    ok = np.isfinite(yt) & np.isfinite(yp)
    if not ok.any():
        return float("nan")
    denom = float(np.sum(np.abs(yt[ok])))
    if denom <= 0.0:
        return float("nan")
    return float(np.sum(np.abs(yt[ok] - yp[ok])) / denom)


def dual_wmape(
    y_in: np.ndarray,
    pred_in: np.ndarray,
    y_out: np.ndarray,
    pred_out: np.ndarray,
    *,
    w_in: float = 0.5,
) -> tuple[float, float, float]:
    """Return (wmape_in, wmape_out, weighted_total_wmape)."""
    wi = wmape(y_in, pred_in)
    wo = wmape(y_out, pred_out)
    return wi, wo, w_in * wi + (1.0 - w_in) * wo


@dataclass
class EvalResult:
    """Standardized evaluation result returned by all FactorEvaluator implementations."""

    name: str
    expr: str
    passed: bool
    primary_metric: float
    coverage: float
    metrics: dict[str, Any] = field(default_factory=dict)
    reason: str = ""
    elapsed_ms: float = 0.0


@runtime_checkable
class FactorEvaluator(Protocol):
    """Protocol for pluggable expression / feature evaluators."""

    metric_name: str
    higher_is_better: bool

    def evaluate(
        self,
        factor: np.ndarray,
        *,
        name: str = "",
        expr: str = "",
    ) -> EvalResult: ...


class PanelRankICEvaluator:
    """Multi-period (T, N) panel evaluator using RankIC, Newey-West t, and monotonicity."""

    metric_name = "abs_rank_ic_nw_t"
    higher_is_better = True

    def __init__(
        self,
        label: np.ndarray,
        dates: np.ndarray,
        mask: np.ndarray | None = None,
        *,
        min_coverage: float = 0.70,
        min_abs_nwt: float = 2.0,
        min_same_year: float = 0.50,
        min_abs_mono: float = 0.40,
        min_entities: int = 30,
        n_groups: int = 10,
        nw_lag: int | None = None,
    ) -> None:
        self.label = np.asarray(label, dtype=np.float64)
        self.dates = np.asarray(dates)
        self.mask = np.ones(self.label.shape, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
        self.min_coverage = min_coverage
        self.min_abs_nwt = min_abs_nwt
        self.min_same_year = min_same_year
        self.min_abs_mono = min_abs_mono
        self.min_entities = min_entities
        self.n_groups = n_groups
        self.nw_lag = nw_lag

    def evaluate(self, factor: np.ndarray, *, name: str = "", expr: str = "") -> EvalResult:
        t0 = time.perf_counter()
        arr = np.asarray(factor, dtype=np.float64)
        if arr.shape != self.label.shape:
            return EvalResult(
                name=name,
                expr=expr,
                passed=False,
                primary_metric=float("nan"),
                coverage=0.0,
                reason=f"shape_mismatch:{arr.shape}!={self.label.shape}",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        ic, ric, cov = daily_ic_series(arr, self.label, self.mask, min_stocks=self.min_entities)
        summary = summarize_ic(ic, ric, cov, self.dates, nw_lag=self.nw_lag)
        g_rets, _ = daily_quantile_returns(
            arr, self.label, self.mask, n_groups=self.n_groups, min_stocks=max(self.min_entities, self.n_groups * 2)
        )
        g_means = np.nanmean(g_rets, axis=0)
        mono = quantile_monotonicity(g_means)
        summary["monotonicity"] = mono

        cov_val = float(summary.get("coverage", 0.0) or 0.0)
        nwt = float(summary.get("rank_ic_nw_t", float("nan")))
        same_yr = float(summary.get("same_sign_year_ratio", float("nan")))

        reasons: list[str] = []
        if not math.isfinite(cov_val) or cov_val < self.min_coverage:
            reasons.append(f"low_coverage:{cov_val:.3f}")
        if not math.isfinite(nwt) or abs(nwt) < self.min_abs_nwt:
            reasons.append(f"low_nwt:{nwt:.2f}")
        if math.isfinite(same_yr) and same_yr < self.min_same_year:
            reasons.append(f"low_same_year:{same_yr:.2f}")
        if math.isfinite(mono) and abs(mono) < self.min_abs_mono:
            reasons.append(f"low_mono:{mono:.2f}")

        primary = abs(nwt) if math.isfinite(nwt) else float("nan")
        return EvalResult(
            name=name,
            expr=expr,
            passed=len(reasons) == 0,
            primary_metric=primary,
            coverage=cov_val if math.isfinite(cov_val) else 0.0,
            metrics=summary,
            reason=";".join(reasons),
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )


class CrossSectionEvaluator:
    """Single cross-section (N,) evaluator for tabular/marketing/enterprise tasks.

    Evaluates a candidate (N,) feature vector against one or more target arrays
    (and optional scale-free log-ratio targets `log1p(y) - log1p(base)`),
    strictly restricted to `train_mask`.
    """

    metric_name = "abs_primary_rank_ic"
    higher_is_better = True

    def __init__(
        self,
        targets: Mapping[str, np.ndarray],
        *,
        primary_target: str | None = None,
        train_mask: np.ndarray | None = None,
        base_scales: Mapping[str, np.ndarray] | None = None,
        min_coverage: float = 0.50,
        min_abs_rank_ic: float = 0.02,
        min_samples: int = 50,
    ) -> None:
        if not targets:
            raise ValueError("CrossSectionEvaluator requires at least one target")
        self.targets = {k: np.asarray(v, dtype=np.float64) for k, v in targets.items()}
        n = len(next(iter(self.targets.values())))
        for k, v in self.targets.items():
            if v.ndim != 1 or len(v) != n:
                raise ValueError(f"Target {k!r} must be 1D of length {n}, got {v.shape}")
        self.primary_target = primary_target or next(iter(self.targets.keys()))
        if self.primary_target not in self.targets:
            raise ValueError(f"primary_target {self.primary_target!r} not in targets")
        self.train_mask = np.ones(n, dtype=bool) if train_mask is None else np.asarray(train_mask, dtype=bool)
        self.ratio_targets: dict[str, np.ndarray] = {}
        if base_scales:
            for k, scale in base_scales.items():
                if k in self.targets:
                    s = np.maximum(np.asarray(scale, dtype=np.float64), 0.0)
                    y = np.maximum(self.targets[k], 0.0)
                    self.ratio_targets[k] = np.log1p(y) - np.log1p(s)
        self.min_coverage = min_coverage
        self.min_abs_rank_ic = min_abs_rank_ic
        self.min_samples = min_samples

    def evaluate(self, factor: np.ndarray, *, name: str = "", expr: str = "") -> EvalResult:
        t0 = time.perf_counter()
        vec = np.asarray(factor, dtype=np.float64)
        if vec.ndim == 2:
            vec = vec[-1, :]
        n = len(self.train_mask)
        if vec.shape != (n,):
            return EvalResult(
                name=name,
                expr=expr,
                passed=False,
                primary_metric=float("nan"),
                coverage=0.0,
                reason=f"shape_mismatch:{vec.shape}!=({n},)",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        v_tr = vec[self.train_mask]
        finite_v = np.isfinite(v_tr)
        cov = float(finite_v.mean()) if len(v_tr) else 0.0
        metrics: dict[str, Any] = {"coverage": cov, "n_train": int(len(v_tr))}

        for k, y_full in self.targets.items():
            y_tr = y_full[self.train_mask]
            ok = finite_v & np.isfinite(y_tr)
            if int(ok.sum()) >= self.min_samples and np.nanstd(v_tr[ok]) > 0:
                ric = float(spearmanr(v_tr[ok], y_tr[ok]).statistic)
            else:
                ric = float("nan")
            metrics[f"rank_ic_{k}"] = ric

        for k, r_full in self.ratio_targets.items():
            r_tr = r_full[self.train_mask]
            ok = finite_v & np.isfinite(r_tr)
            if int(ok.sum()) >= self.min_samples and np.nanstd(v_tr[ok]) > 0:
                ric = float(spearmanr(v_tr[ok], r_tr[ok]).statistic)
            else:
                ric = float("nan")
            metrics[f"ratio_rank_ic_{k}"] = ric

        # Prefer ratio_rank_ic if base_scales were provided for primary_target
        primary_key = (
            f"ratio_rank_ic_{self.primary_target}"
            if self.primary_target in self.ratio_targets
            else f"rank_ic_{self.primary_target}"
        )
        primary_ic = float(metrics.get(primary_key, float("nan")))
        primary = abs(primary_ic) if math.isfinite(primary_ic) else float("nan")

        reasons: list[str] = []
        if cov < self.min_coverage:
            reasons.append(f"low_coverage:{cov:.3f}")
        if not math.isfinite(primary) or primary < self.min_abs_rank_ic:
            reasons.append(f"low_ic:{primary_ic:.4f}")

        return EvalResult(
            name=name,
            expr=expr,
            passed=len(reasons) == 0,
            primary_metric=primary,
            coverage=cov,
            metrics=metrics,
            reason=";".join(reasons),
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )


class WMAPEMarginalEvaluator:
    """Evaluates a candidate prediction vector against ground truth via exact WMAPE.

    Can either score a direct prediction (`y_hat`) or score a scale-multiplier
    factor (`pred = base_scale * factor`) against a reference baseline WMAPE.
    """

    metric_name = "wmape"
    higher_is_better = False

    def __init__(
        self,
        y_true: np.ndarray,
        *,
        train_mask: np.ndarray | None = None,
        base_scale: np.ndarray | None = None,
        baseline_wmape: float | None = None,
        min_improvement: float = 0.0,
    ) -> None:
        self.y_true = np.asarray(y_true, dtype=np.float64)
        self.train_mask = (
            np.ones(len(self.y_true), dtype=bool)
            if train_mask is None
            else np.asarray(train_mask, dtype=bool)
        )
        self.base_scale = None if base_scale is None else np.asarray(base_scale, dtype=np.float64)
        self.baseline_wmape = baseline_wmape
        self.min_improvement = min_improvement

    def evaluate(self, factor: np.ndarray, *, name: str = "", expr: str = "") -> EvalResult:
        t0 = time.perf_counter()
        vec = np.asarray(factor, dtype=np.float64)
        if vec.ndim == 2:
            vec = vec[-1, :]
        if vec.shape != self.y_true.shape:
            return EvalResult(
                name=name,
                expr=expr,
                passed=False,
                primary_metric=float("nan"),
                coverage=0.0,
                reason=f"shape_mismatch:{vec.shape}!={self.y_true.shape}",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        pred = vec * self.base_scale if self.base_scale is not None else vec
        yt = self.y_true[self.train_mask]
        yp = pred[self.train_mask]
        ok = np.isfinite(yt) & np.isfinite(yp)
        cov = float(ok.mean()) if len(yt) else 0.0
        score = wmape(yt, yp)

        delta = (self.baseline_wmape - score) if (self.baseline_wmape is not None and math.isfinite(score)) else None
        passed = math.isfinite(score) and (delta is None or delta >= self.min_improvement)
        reason = "" if passed else (f"no_wmape_gain:{delta:.5f}" if delta is not None else "non_finite_wmape")
        return EvalResult(
            name=name,
            expr=expr,
            passed=passed,
            primary_metric=score,
            coverage=cov,
            metrics={"wmape": score, "baseline_wmape": self.baseline_wmape, "wmape_gain": delta},
            reason=reason,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )


def evaluate_expressions(
    panel: GenericPanel,
    expressions: Mapping[str, str] | Iterable[tuple[str, str]],
    evaluator: FactorEvaluator,
    *,
    t: int | None = None,
    compat: bool = False,
) -> list[EvalResult]:
    """Compile, evaluate, and score a batch of expressions on a GenericPanel."""
    items = expressions.items() if isinstance(expressions, Mapping) else expressions
    results: list[EvalResult] = []
    for name, expr in items:
        t0 = time.perf_counter()
        try:
            ce = panel.compile(expr)
            val = panel.evaluate_at(ce, t=t, compat=compat) if t is not None else panel.evaluate(ce, compat=compat)
            res = evaluator.evaluate(val, name=name, expr=expr)
            res.metrics.setdefault("lookback", ce.lookback)
            res.metrics.setdefault("price_level_warning", ce.price_level_warning)
            res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
            results.append(res)
        except ExprError as exc:
            results.append(
                EvalResult(
                    name=name,
                    expr=expr,
                    passed=False,
                    primary_metric=float("nan"),
                    coverage=0.0,
                    reason=f"{exc.status}:{exc}",
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                )
            )
    return results

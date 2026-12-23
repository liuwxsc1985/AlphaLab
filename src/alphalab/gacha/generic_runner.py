"""Domain-agnostic Gacha V2 evolutionary factor factory over GenericPanel + FactorEvaluator.

Reuses AlphaLab Gacha's core machinery without any A-share coupling:
  - Parameterized template grid expansion (`ParamTemplate`, `expand_template_grid`)
  - Multi-level deduplication (D0 expression hash, D1 AST template/family hash,
    D2 signal SimHash + cosine similarity filter)
  - 2D MAP-Elites diversity archive (`MAPElitesPool`) + `UCB1Scheduler`
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from alphalab.evaluators import EvalResult, FactorEvaluator
from alphalab.expr import ExprError
from alphalab.gacha.fingerprints import (
    cross_section_simhash,
    expression_hash,
    signal_cosine_similarity,
    signal_simhash,
    template_and_family_hash,
)
from alphalab.gacha.islands import MAPElitesPool, UCB1Scheduler
from alphalab.gacha.templates import (
    ExpandedCandidate,
    ParamTemplate,
    expand_template_grid,
    infer_horizon_bucket,
)
from alphalab.panel import GenericPanel


@dataclass
class GenericGachaResult:
    """Summary of a GenericGachaEngine draw / batch run."""

    n_templates: int
    n_expanded: int
    n_dedup_d0: int
    n_dedup_d1: int
    n_dedup_d2: int
    n_errors: int
    n_evaluated: int
    n_passed: int
    n_elites: int
    coverage: dict[str, Any]
    island_rewards: dict[str, float]
    elites: list[dict[str, Any]]
    elapsed_s: float


class GenericGachaEngine:
    """Domain-agnostic evolutionary Gacha engine for any GenericPanel + FactorEvaluator."""

    def __init__(
        self,
        panel: GenericPanel,
        evaluator: FactorEvaluator,
        *,
        islands: tuple[str, ...],
        tracks: tuple[str, ...] = ("primary",),
        horizon_buckets: tuple[str, ...] = ("short", "mid", "long"),
        t: int | None = -1,
        dedup_mask: np.ndarray | None = None,
        max_per_cell: int = 4,
        max_d2_cosine: float = 0.90,
        max_candidates_per_template: int = 16,
        dedup_d1_family: bool = False,
        max_lookback: int | None = None,
    ) -> None:
        self.panel = panel
        self.evaluator = evaluator
        self.islands = tuple(islands)
        self.tracks = tuple(tracks)
        self.horizon_buckets = tuple(horizon_buckets)
        self.t = t
        self.dedup_mask = (
            np.ones(panel.N, dtype=bool)
            if (dedup_mask is None and t is not None)
            else (panel.valid_mask if dedup_mask is None else np.asarray(dedup_mask, dtype=bool))
        )
        self.max_d2_cosine = max_d2_cosine
        self.max_candidates_per_template = max_candidates_per_template
        self.dedup_d1_family = dedup_d1_family
        self.max_lookback = max_lookback if max_lookback is not None else panel.T

        self.pool = MAPElitesPool(
            max_per_cell=max_per_cell,
            islands=self.islands,
            tracks=self.tracks,
            horizon_buckets=self.horizon_buckets,
        )
        self.scheduler = UCB1Scheduler(islands=self.islands, warmup_rounds=len(self.islands))

        # Deduplication state
        self._seen_d0: set[str] = set()
        self._seen_d1_family: set[str] = set()
        self._accepted_vecs: list[tuple[str, np.ndarray]] = []
        self._feature_cache: dict[str, np.ndarray] = {}
        self._trial_counter: int = 0
        self.failures: list[dict[str, Any]] = []

    def _score_for_pool(self, res: EvalResult) -> float:
        m = float(res.primary_metric)
        if not math.isfinite(m):
            return -1e9
        return m if self.evaluator.higher_is_better else -m

    def _compute_d2(self, arr: np.ndarray) -> tuple[str, np.ndarray]:
        if arr.ndim == 1:
            return cross_section_simhash(arr, self.dedup_mask)
        T = arr.shape[0]
        sample_rows = np.linspace(max(0, T // 4), T - 1, min(12, T), dtype=np.int32)
        return signal_simhash(arr, self.dedup_mask, sample_rows)

    def run_templates(
        self,
        templates: Iterable[ParamTemplate],
        *,
        name_prefix: str = "gacha",
    ) -> GenericGachaResult:
        """Expand templates, apply L0/D0/D1/D2 filters, evaluate, and populate MAP-Elites."""
        t0 = time.perf_counter()
        tpl_list = list(templates)
        n_expanded = 0
        n_dedup_d0 = 0
        n_dedup_d1 = 0
        n_dedup_d2 = 0
        n_errors = 0
        n_evaluated = 0
        n_passed = 0

        for tpl in tpl_list:
            cands: list[ExpandedCandidate] = expand_template_grid(
                tpl, max_candidates=self.max_candidates_per_template
            )
            n_expanded += len(cands)
            for cand in cands:
                self._trial_counter += 1
                trial_id = f"{name_prefix}_{self._trial_counter:04d}"

                # D0: exact normalized expression dedup
                d0 = expression_hash(cand.expr)
                if d0 in self._seen_d0:
                    n_dedup_d0 += 1
                    continue
                self._seen_d0.add(d0)

                # L0: compile & lookback guard against panel schema
                try:
                    ce = self.panel.compile(cand.expr)
                except ExprError as exc:
                    n_errors += 1
                    self.failures.append({"expr": cand.expr, "status": exc.status, "reason": str(exc)})
                    continue

                if ce.lookback > self.max_lookback:
                    n_errors += 1
                    self.failures.append({
                        "expr": cand.expr,
                        "status": "lookback_exceeded",
                        "reason": f"lookback={ce.lookback}>{self.max_lookback}",
                    })
                    continue

                # D1: algebraic AST template / family hash
                th, fh = template_and_family_hash(cand.expr, allowed_fields=self.panel.allowed_fields)
                if self.dedup_d1_family and fh in self._seen_d1_family:
                    n_dedup_d1 += 1
                    continue

                # Evaluate on GenericPanel
                val = (
                    self.panel.evaluate_at(ce, t=self.t)
                    if self.t is not None
                    else self.panel.evaluate(ce)
                )
                n_evaluated += 1
                res = self.evaluator.evaluate(val, name=trial_id, expr=cand.expr)

                island = cand.island if cand.island in self.islands else self.islands[0]
                track = cand.track if cand.track in self.tracks else self.tracks[0]
                hb = infer_horizon_bucket(ce.lookback)
                if hb not in self.horizon_buckets:
                    hb = self.horizon_buckets[0]

                if not res.passed:
                    self.scheduler.record(island, 0.0)
                    self.failures.append({"expr": cand.expr, "status": "eval_failed", "reason": res.reason})
                    continue

                # D2: signal SimHash & cosine similarity dedup against accepted elites
                sim_hex, sub_vec = self._compute_d2(val)
                max_cos = 0.0
                for _, prev_vec in self._accepted_vecs:
                    c_sim = abs(signal_cosine_similarity(sub_vec, prev_vec))
                    if c_sim > max_cos:
                        max_cos = c_sim
                if max_cos >= self.max_d2_cosine:
                    n_dedup_d2 += 1
                    self.failures.append({
                        "expr": cand.expr,
                        "status": "dedup_d2",
                        "reason": f"max_cos={max_cos:.3f}>={self.max_d2_cosine}",
                    })
                    continue

                n_passed += 1
                self._seen_d1_family.add(fh)
                self._accepted_vecs.append((trial_id, sub_vec))
                self._feature_cache[trial_id] = val

                score = self._score_for_pool(res)
                entry = {
                    "trial_id": trial_id,
                    "island": island,
                    "track": track,
                    "horizon_bucket": hb,
                    "expr": cand.expr,
                    "template_expr": cand.template_expr,
                    "hypothesis": cand.hypothesis,
                    "expression_hash": d0,
                    "template_hash": th,
                    "family_hash": fh,
                    "simhash": sim_hex,
                    "max_d2_cos": round(max_cos, 4),
                    "lookback": ce.lookback,
                    "score": score,
                    "primary_metric": res.primary_metric,
                    "coverage": res.coverage,
                    "metrics": res.metrics,
                }
                inserted = self.pool.try_insert(entry)
                self.scheduler.record(island, max(0.0, score) if inserted else 0.0)

        elites = self.pool.all_elites()
        return GenericGachaResult(
            n_templates=len(tpl_list),
            n_expanded=n_expanded,
            n_dedup_d0=n_dedup_d0,
            n_dedup_d1=n_dedup_d1,
            n_dedup_d2=n_dedup_d2,
            n_errors=n_errors,
            n_evaluated=n_evaluated,
            n_passed=n_passed,
            n_elites=len(elites),
            coverage=self.pool.coverage_summary(),
            island_rewards={k: round(v, 4) for k, v in self.scheduler.rewards.items()},
            elites=elites,
            elapsed_s=round(time.perf_counter() - t0, 2),
        )

    def elite_features(self) -> dict[str, np.ndarray]:
        """Return {trial_id: feature_array} for all current elites in the MAP-Elites pool."""
        return {
            e["trial_id"]: self._feature_cache[e["trial_id"]]
            for e in self.pool.all_elites()
            if e["trial_id"] in self._feature_cache
        }

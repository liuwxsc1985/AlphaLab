#!/usr/bin/env python3
"""Standalone synthetic-data Gacha V2 demo (zero data files, zero network, zero API key).

Builds a tiny (T=260 days x N=40 assets) synthetic panel with one planted
cross-sectional signal plus pure-noise fields, then runs:

  1. GenericGachaEngine (template grid -> L0 compile -> D0/D1/D2 dedup ->
     CrossSectionEvaluator -> 2D MAP-Elites pool),
  2. Full-panel daily RankIC confirmation of the best elite expression
     (Newey-West HAC t-stat + moving-block bootstrap p-value),
  3. Pure-noise placebo control using the real PlaceboFactory and the
     PlaceboCircuitBreaker (must NOT trip on pure noise).

Run:
    python examples/gacha_demo/demo_synthetic_gacha.py
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from alphalab.evaluate import daily_ic_series
from alphalab.evaluators import CrossSectionEvaluator
from alphalab.gacha import GenericGachaEngine
from alphalab.gacha.config import GachaConfig
from alphalab.gacha.statistics import (
    PURE_NOISE_PLACEBO_KINDS,
    PlaceboCircuitBreaker,
    block_bootstrap_pvalue,
    newey_west_t_continuous,
)
from alphalab.gacha.templates import ParamTemplate, PlaceboFactory
from alphalab.panel import GenericPanel


def build_synthetic_panel(seed: int = 20261223) -> tuple[GenericPanel, np.ndarray, dict]:
    """Return (panel, forward_returns (T,N), info dict) with one planted signal."""
    T, N = 260, 40
    rng = np.random.default_rng(seed)

    dates = np.datetime64("2025-01-02") + np.arange(T, dtype="timedelta64[D]")
    entities = np.array([f"SYN_{i:02d}" for i in range(N)])

    # Time-varying latent predictive state (AR(1), cross-sectionally standardized each day).
    # The observable signal is a noisy readout of the same latent state; forward returns
    # depend on the latent state plus idiosyncratic noise.
    rho = 0.85
    eps = rng.standard_normal((T, N))
    latent = np.empty((T, N), dtype=np.float64)
    latent[0] = eps[0]
    for t in range(1, T):
        latent[t] = rho * latent[t - 1] + np.sqrt(1.0 - rho * rho) * eps[t]
    latent = (latent - latent.mean(axis=1, keepdims=True)) / latent.std(axis=1, keepdims=True)

    # Observable field 1: noisy daily observation of the planted signal.
    signal = (latent + 0.35 * rng.standard_normal((T, N))).astype(np.float32)
    # Observable field 2: pure noise (negative control).
    noise = rng.standard_normal((T, N)).astype(np.float32)

    # Synthetic forward return cross-section: planted relation + idiosyncratic noise.
    fwd_ret = (0.018 * latent + 0.012 * rng.standard_normal((T, N))).astype(np.float64)

    panel = GenericPanel(
        time_index=dates,
        entities=entities,
        fields={"signal": signal, "noise": noise},
        meta={
            "domain": "synthetic_cross_section",
            "field_descriptions": {
                "$signal": "Noisy daily observation of latent asset quality (planted signal)",
                "$noise": "Pure i.i.d. noise negative-control field",
            },
        },
    )
    info = {"T": T, "N": N, "seed": seed}
    return panel, fwd_ret, info


def main() -> None:
    t0 = time.perf_counter()
    panel, fwd_ret, info = build_synthetic_panel()
    T, N = panel.shape

    print("=" * 72)
    print("AlphaLab Gacha V2 - synthetic demo (zero data, zero API key, offline)")
    print("=" * 72)
    print(f"Synthetic panel: T={T} days x N={N} assets | seed={info['seed']}")
    print("Planted signal: field $signal (noisy quality) -> forward returns; $noise is pure noise")

    # ---- 1. Single-cross-section evaluation at the last day (t=-1) ----
    y_last = fwd_ret[-1]
    evaluator = CrossSectionEvaluator(
        targets={"fwd_ret": y_last},
        primary_target="fwd_ret",
        train_mask=np.ones(N, dtype=bool),
        min_coverage=0.90,
        min_abs_rank_ic=0.35,
        min_samples=24,
    )

    templates = [
        ParamTemplate(
            "TS_MEAN($signal, {W1})",
            {"W1": [5, 10, 20, 60]},
            island="trend",
            track="alpha",
            hypothesis="Persistent quality observed through a noisy daily signal",
        ),
        ParamTemplate(
            "RANK($signal) - RANK($noise)",
            {},
            island="cross",
            track="alpha",
            hypothesis="Cross-sectional rank spread between planted signal and noise",
        ),
        ParamTemplate(
            "TS_ZSCORE($signal, {W1})",
            {"W1": [10, 20]},
            island="stability",
            track="alpha",
            hypothesis="Time-series normalization of the planted signal",
        ),
        ParamTemplate(
            "TS_MEAN($noise, {W1})",
            {"W1": [10, 20]},
            island="noise",
            track="alpha",
            hypothesis="Pure-noise negative control (should be rejected)",
        ),
        ParamTemplate(
            "TS_STD($noise, {W1})",
            {"W1": [10, 20]},
            island="noise",
            track="alpha",
            hypothesis="Pure-noise volatility negative control (should be rejected)",
        ),
        ParamTemplate(
            "DELAY($signal, -1)",
            {},
            island="noise",
            track="alpha",
            hypothesis="Look-ahead negative control (must be rejected at L0)",
        ),
    ]

    engine = GenericGachaEngine(
        panel=panel,
        evaluator=evaluator,
        islands=("trend", "cross", "stability", "noise"),
        tracks=("alpha",),
        horizon_buckets=("short", "mid", "long"),
        t=-1,
        dedup_mask=np.ones(N, dtype=bool),
        max_per_cell=2,
        max_d2_cosine=0.95,
    )
    res = engine.run_templates(templates, name_prefix="demo")

    print("\n[1] GenericGachaEngine summary")
    print(f"  templates={res.n_templates}  expanded={res.n_expanded}  evaluated={res.n_evaluated}")
    print(f"  passed={res.n_passed}  elites={res.n_elites}")
    print(
        f"  dedup: D0={res.n_dedup_d0}  D1={res.n_dedup_d1}  D2={res.n_dedup_d2}  "
        f"L0/L1 errors_or_rejects={res.n_errors}"
    )
    print(
        "  coverage: filled_cells={filled_cells}/{total_cells} ({coverage_pct:.1f}%)  "
        "island_rewards={rewards}".format(
            filled_cells=res.coverage.get("filled_cells", 0),
            total_cells=res.coverage.get("total_cells", 0),
            coverage_pct=100.0 * float(res.coverage.get("coverage_pct", 0.0)),
            rewards={k: round(v, 3) for k, v in res.island_rewards.items()},
        )
    )
    print(f"  engine elapsed: {res.elapsed_s:.2f}s")

    elites = sorted(res.elites, key=lambda e: e.get("score", float("-inf")), reverse=True)
    if elites:
        print("\n  Top elites (evaluated on last-day cross-section, |RankIC| >= 0.35):")
        for rank, e in enumerate(elites[:5], 1):
            print(
                f"    {rank}. {e['expr']:<32} | score={e['score']:.3f} "
                f"| island={e['island']:<9} | bucket={e['horizon_bucket']:<5} "
                f"| lookback={e['lookback']}"
            )
    else:
        raise RuntimeError("No elite found - synthetic planted signal did not pass evaluator thresholds")

    # ---- 2. Full-panel confirmation of the best elite (truth vs noise) ----
    best = elites[0]
    best_expr = best["expr"]
    factor_full = panel.evaluate(best_expr).astype(np.float64)
    all_mask = np.ones((T, N), dtype=bool)
    _, rank_ic_true, _ = daily_ic_series(factor_full, fwd_ret, all_mask, min_stocks=30)
    ric_true = rank_ic_true[np.isfinite(rank_ic_true)]
    mean_true = float(np.mean(ric_true))
    nwt_true, p_nwt_true = newey_west_t_continuous(ric_true, lags=20)
    boot_p_true = block_bootstrap_pvalue(ric_true, block_len=20, n_boot=500, seed=42)
    print(f"\n[2] Full-panel confirmation of best elite: {best_expr}")
    print(
        f"  daily RankIC mean={mean_true:+.4f}  NW-t(lag=20)={nwt_true:+.2f}  "
        f"NW p={p_nwt_true:.3g}  block-bootstrap p={boot_p_true:.4f}  days={len(ric_true)}"
    )

    # ---- 3. Pure-noise placebo control + circuit breaker ----
    rng = np.random.default_rng(7)
    ind_codes = (np.arange(N, dtype=np.int32) % 5)
    pool_mask = np.ones((T, N), dtype=bool)
    s_idx, e_idx = 20, T
    gcfg = GachaConfig()
    breaker = PlaceboCircuitBreaker(gcfg)
    print("\n[3] Pure-noise placebo control (PlaceboFactory + circuit breaker)")
    for kind in PURE_NOISE_PLACEBO_KINDS:
        placebo_sig = PlaceboFactory.make_pure_noise_signal(
            kind, fwd_ret, pool_mask, ind_codes, s_idx, e_idx, rng=rng
        )
        _, rank_ic_pl, _ = daily_ic_series(placebo_sig, fwd_ret, pool_mask, min_stocks=30)
        rp = rank_ic_pl[np.isfinite(rank_ic_pl)]
        mean_p = float(np.mean(rp))
        t_p, p_p = newey_west_t_continuous(rp, lags=20)
        passed_l2 = bool(abs(t_p) >= 2.0)  # pretend L2 threshold: |NW-t| >= 2
        breaker.record(kind, passed_l2)
        print(
            f"  {kind:<26} mean RankIC={mean_p:+.4f}  NW-t={t_p:+.2f}  p={p_p:.3g}  "
            f"passed={passed_l2}"
        )
    breaker_state = breaker.maybe_tighten(gcfg)
    print(
        f"  placebo breaker: tripped={breaker_state['tripped']}  applied={breaker_state['applied']}  "
        f"noise_samples={breaker_state['noise_total']}  noise_passed={breaker_state['noise_passed']}  "
        f"multiplier={breaker_state['current_mult']}"
    )

    elapsed = time.perf_counter() - t0
    print("\n" + "=" * 72)
    print(
        f"DONE in {elapsed:.2f}s | elites={len(elites)} | best_metric={best['primary_metric']:.3f} "
        f"| true_NW_t={nwt_true:+.2f} | true_boot_p={boot_p_true:.4f}"
    )
    print("Note: synthetic data only; for demo/testing, not investment advice.")
    print("=" * 72)


if __name__ == "__main__":
    main()

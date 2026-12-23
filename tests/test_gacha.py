"""Unit tests for AlphaLab Gacha V2 (availability, fingerprints, DAG CSE, plateau, statistics, store, fast_sim)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from alphalab.fast_sim import simulate_staggered_numba_full
from alphalab.gacha.availability import apply_availability_guards, audit_expression_fields, build_data_audit_manifest
from alphalab.gacha.config import GACHA_SPLITS, GachaConfig, ProvenanceState, TrialStatus
from alphalab.gacha.executor import DAGExecutor
from alphalab.gacha.fingerprints import (
    expression_hash,
    holding_overlap_rate,
    portfolio_holdings_hash,
    signal_cosine_similarity,
    signal_simhash,
    template_and_family_hash,
)
from alphalab.gacha.islands import MAPElitesPool, UCB1Scheduler
from alphalab.gacha.screener import score_local_plateau
from alphalab.gacha.statistics import (
    PURE_NOISE_PLACEBO_KINDS,
    PlaceboCircuitBreaker,
    aggregate_family_pvalues,
    bh_fdr,
    block_bootstrap_pvalue,
    by_fdr,
    check_placebo_circuit_breaker,
    deflated_sharpe_ratio,
    newey_west_t_continuous,
)
from alphalab.gacha.store import GachaStore
from alphalab.gacha.templates import ParamTemplate, PlaceboFactory, expand_template_grid


def test_availability_auto_lag_and_hk_discontinued() -> None:
    arr = np.arange(10, dtype=np.float32).reshape(5, 2)
    guarded, lagged = apply_availability_guards({"$mg_rz_ratio": arr, "$close": arr})
    assert "$mg_rz_ratio" in lagged
    assert np.all(np.isnan(guarded["$mg_rz_ratio"][0]))
    assert np.allclose(guarded["$mg_rz_ratio"][1:], arr[:-1])
    # Calling again with already_lagged prevents double lag
    guarded2, lagged2 = apply_availability_guards(guarded, already_lagged=lagged)
    assert np.allclose(guarded2["$mg_rz_ratio"][1:], arr[:-1])
    assert lagged2 == lagged

    ok, status, _ = audit_expression_fields({"$hk_ratio"}, allow_research_only=False)
    assert (not ok) and status == TrialStatus.EXECUTION_INELIGIBLE.value
    manifest = build_data_audit_manifest(start_year=2015, end_year=2022, pit_violations=0, lagged_fields=lagged)
    assert manifest["pit_violations"] == 0
    assert "$hk_ratio" in manifest["excluded_live_fields"]


def test_fingerprints_d0_d1_d2_d3() -> None:
    assert expression_hash(" ( TS_MEAN($return, 20) ) ") == expression_hash("TS_MEAN($return,20)")

    # D1 equivalence: TS_SUM(x, 20) / 20 == TS_MEAN(x, 20), RANK(x*2) == RANK(x)
    th1, fh1 = template_and_family_hash("TS_SUM($return, 20) / 20")
    th2, fh2 = template_and_family_hash("TS_MEAN($return, 60)")
    assert th1 == th2 and fh1 == fh2

    # Threshold constants MUST NOT be collapsed
    th_a, _ = template_and_family_hash("($return > 0.02) ? 1 : 0")
    th_b, _ = template_and_family_hash("($return > 0.05) ? 1 : 0")
    assert th_a != th_b

    # D2 SimHash & cosine
    rng = np.random.default_rng(7)
    sig = rng.standard_normal((40, 30)).astype(np.float32)
    pool = np.ones((40, 30), dtype=bool)
    rows = np.array([10, 20, 30], dtype=np.int32)
    h1, v1 = signal_simhash(sig, pool, rows)
    h2, v2 = signal_simhash(sig * 2.0 + 1.0, pool, rows)
    assert h1 == h2
    assert signal_cosine_similarity(v1, v2) > 0.999

    # D3 portfolio hash & overlap
    hp1 = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32)
    hp2 = np.array([[2, 1, 0], [3, 4, 6]], dtype=np.int32)
    assert portfolio_holdings_hash(hp1) != portfolio_holdings_hash(hp2)
    assert abs(holding_overlap_rate(hp1, hp2) - (1.0 + 2.0 / 3.0) / 2.0) < 1e-6


def test_dag_executor_cse_cache() -> None:
    rng = np.random.default_rng(1)
    fields = {
        "$return": rng.standard_normal((60, 20)).astype(np.float32) * 0.02,
        "$turnover": np.abs(rng.standard_normal((60, 20)).astype(np.float32)) + 1.0,
    }
    dag = DAGExecutor(fields, cache_max_bytes=64 * 1024 * 1024)
    a, _ = dag.evaluate("TS_MEAN($return, 10) + TS_STD($turnover, 10)")
    hits_1 = dag.cache.hits
    b, _ = dag.evaluate("TS_MEAN($return, 10) - TS_STD($turnover, 10)")
    assert dag.cache.hits > hits_1
    assert a.shape == b.shape == (60, 20)


def test_templates_and_placebos() -> None:
    tpl = ParamTemplate("TS_MEAN($return, {W1}) / (TS_STD($return, {W2}) + 1e-6)", {"W1": [5, 10], "W2": [20, 60]})
    exp = expand_template_grid(tpl)
    assert len(exp) == 4
    assert exp[0].grid_shape == (2, 2)
    assert {c.grid_coord for c in exp} == {(0, 0), (0, 1), (1, 0), (1, 1)}

    rng = np.random.default_rng(42)
    ar1 = PlaceboFactory.make_ar1_synthetic((100, 10), rho=0.92, rng=rng)
    assert ar1.shape == (100, 10)
    shuf = PlaceboFactory.make_industry_shuffle(ar1, np.array(["A"] * 5 + ["B"] * 5), rng=rng)
    assert shuf.shape == ar1.shape
    expr = PlaceboFactory.make_random_ast_expr(["$return", "$turnover", "$ep_ttm", "$bp"], rng=rng)
    assert isinstance(expr, str) and len(expr) > 5


def test_local_plateau_and_statistics() -> None:
    grid = [
        {"grid_coord": (0,), "primary_score": 2.5, "sign": 1, "half1_score": 0.02, "half2_score": 0.02},
        {"grid_coord": (1,), "primary_score": 3.0, "sign": 1, "half1_score": 0.03, "half2_score": 0.025},
        {"grid_coord": (2,), "primary_score": 2.7, "sign": 1, "half1_score": 0.025, "half2_score": 0.02},
    ]
    plt_res = score_local_plateau(grid)
    assert plt_res["passed"] and plt_res["rep_idx"] == 1

    rng = np.random.default_rng(9)
    sig_pos = rng.normal(0.05, 0.10, size=300)
    t_val, p_val = newey_west_t_continuous(sig_pos, lags=20)
    assert t_val > 4.0 and p_val < 0.01
    bp = block_bootstrap_pvalue(sig_pos, block_len=20, n_boot=200, seed=9)
    assert bp < 0.05

    rej_by, q_by = by_fdr([0.001, 0.002, 0.5, 0.8], q=0.05)
    rej_bh, q_bh = bh_fdr([0.001, 0.002, 0.5, 0.8], q=0.05)
    assert rej_by[0] and (q_by[0] >= q_bh[0])
    assert deflated_sharpe_ratio(2.0, n_obs=1000, n_trials=50) > 0.90
    assert aggregate_family_pvalues([0.01, 0.2, 0.5]) <= 0.03
    brk = check_placebo_circuit_breaker(50, 3, threshold=0.02)
    assert brk["tripped"] and brk["tighten_multiplier"] > 1.0


def test_store_wal_and_vault_hash_chain(tmp_path: Path) -> None:
    db = tmp_path / "registry.sqlite"
    jsonl = tmp_path / "vault_audit.jsonl"
    st = GachaStore(db, jsonl)
    st.log_run(run_id="r1", git_sha="abc", config={}, data_audit={"pit_violations": 0})
    rec1 = st.append_vault_audit(
        dataset_id="HIST_OOS_23_26", date_range="2023-01-01..2026-12-04",
        provenance_state=ProvenanceState.EXPOSED.value, freeze_id="f1", git_sha="abc", metrics={"cagr": 0.25},
    )
    rec2 = st.append_vault_audit(
        dataset_id="HIST_REGIME_P", date_range="2010-01-01..2015-12-31",
        provenance_state=ProvenanceState.EXPOSED.value, freeze_id="f1", git_sha="abc", metrics={"cagr": 0.14},
    )
    assert rec2["prev_sha256"] == rec1["entry_sha256"]
    ok, _ = st.verify_vault_chain()
    assert ok

    # Tamper with jsonl -> verify must fail
    raw_lines = jsonl.read_text(encoding="utf-8").splitlines()
    tampered = json.loads(raw_lines[0])
    tampered["metrics_exposed"]["cagr"] = 0.99
    raw_lines[0] = json.dumps(tampered)
    jsonl.write_text("\n".join(raw_lines) + "\n", encoding="utf-8")
    ok2, _ = st.verify_vault_chain()
    assert not ok2
    st.close()


def test_fast_sim_full_hold_buf_reduces_turnover() -> None:
    T, N = 80, 30
    rng = np.random.default_rng(11)
    date_ints = np.array([20240101 + i for i in range(T)], dtype=np.int32)
    rets = rng.normal(0.0005, 0.015, size=(T, N))
    open_adj = (10.0 * np.cumprod(1.0 + rets, axis=0)).astype(np.float32)
    open_raw = open_adj.copy()
    up_limit = (open_raw * 1.10).astype(np.float32)
    down_limit = (open_raw * 0.90).astype(np.float32)
    is_susp = np.zeros((T, N), dtype=bool)
    scores = rng.standard_normal((T, N)).astype(np.float32)
    elig = np.ones((T, N), dtype=bool)
    ind_codes = np.arange(N, dtype=np.int32) % 5

    _, _, to0, h0 = simulate_staggered_numba_full(
        date_ints, open_adj, open_raw, up_limit, down_limit, is_susp, scores, elig,
        ind_codes, 5, 0, T, 5, 2, 4, 5, 0, 10.0, 0,
    )
    _, _, to_buf, h_buf = simulate_staggered_numba_full(
        date_ints, open_adj, open_raw, up_limit, down_limit, is_susp, scores, elig,
        ind_codes, 5, 0, T, 5, 2, 4, 5, 0, 10.0, 15,
    )
    assert h0.shape == (T, 5) and h_buf.shape == (T, 5)
    assert to_buf.sum() < to0.sum()


def test_map_elites_and_ucb1() -> None:
    pool = MAPElitesPool(max_per_cell=2)
    assert pool.try_insert({"trial_id": "t1", "expression_hash": "e1", "expr": "a", "island": "val_div", "track": "alpha", "horizon_bucket": "mid", "score": 1.0})
    assert pool.coverage_summary()["filled_cells"] == 1
    sched = UCB1Scheduler(warmup_rounds=2, min_floor=0.10)
    w = sched.next_weights()
    assert abs(sum(w.values()) - 1.0) < 1e-6
    assert all(v >= 0.10 - 1e-9 for v in w.values())


def test_placebo_circuit_breaker_cooldown_cap_and_3track() -> None:
    gcfg = GachaConfig()
    base_a, base_va, base_vt, base_r = (
        gcfg.l1_alpha_min_abs_t,
        gcfg.l1_veto_min_avoided_loss,
        gcfg.l1_veto_min_nw_t,
        gcfg.l1_regime_min_abs_t,
    )
    brk = PlaceboCircuitBreaker(gcfg)

    # 1. random_ast hits MUST NOT trip the breaker even at 100% pass rate
    for _ in range(30):
        brk.record("random_ast", True)
    st = brk.maybe_tighten(gcfg)
    assert not st["applied"] and brk.trigger_count == 0 and brk.random_ast_passed == 30
    assert gcfg.l1_alpha_min_abs_t == base_a

    # 2. Pure noise hits >= 20 samples & > 2% -> triggers ONCE and tightens ALL 3 tracks
    for i in range(20):
        brk.record("pure_noise_ar1", i < 2)
    st1 = brk.maybe_tighten(gcfg)
    assert st1["applied"] and brk.trigger_count == 1
    assert abs(brk.current_mult - 1.15) < 1e-6
    assert abs(gcfg.l1_alpha_min_abs_t - round(base_a * 1.15, 4)) < 1e-6
    assert abs(gcfg.l1_veto_min_avoided_loss - round(base_va * 1.15, 6)) < 1e-8
    assert abs(gcfg.l1_veto_min_nw_t - round(base_vt * 1.15, 4)) < 1e-6
    assert abs(gcfg.l1_regime_min_abs_t - round(base_r * 1.15, 4)) < 1e-6

    # 3. Cooldown prevents immediate re-triggering before 20 new pure-noise placebos
    for _ in range(10):
        brk.record("pure_noise_block_shift", True)
        assert not brk.maybe_tighten(gcfg)["applied"]
    assert brk.trigger_count == 1

    # 4. Repeated triggers after cooldowns are strictly capped at placebo_breaker_max_mult (1.75x)
    for _ in range(10):
        for _ in range(20):
            brk.record("pure_noise_ind_shuffle", True)
        brk.maybe_tighten(gcfg)
    assert abs(brk.current_mult - gcfg.placebo_breaker_max_mult) < 1e-6
    assert abs(gcfg.l1_alpha_min_abs_t - round(base_a * gcfg.placebo_breaker_max_mult, 4)) < 1e-6


def test_pure_noise_signal_factory_coverage_and_isolation() -> None:
    rng = np.random.default_rng(123)
    T, N = 120, 40
    ref_score = rng.standard_normal((T, N)).astype(np.float32)
    ref_score[:10, :10] = np.nan
    pool_mask = np.ones((T, N), dtype=bool)
    pool_mask[:, :5] = False  # unlisted / ineligible stocks
    ind_codes = np.arange(N, dtype=np.int32) % 4

    for kind in PURE_NOISE_PLACEBO_KINDS:
        sig = PlaceboFactory.make_pure_noise_signal(kind, ref_score, pool_mask, ind_codes, 20, 100, rng=rng)
        assert sig.shape == (T, N) and sig.dtype == np.float32
        assert np.all(np.isnan(sig[20:100, :5]))
        assert np.all(np.isfinite(sig[20:100, 5:]))

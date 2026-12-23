"""End-to-end Gacha V2 runner: gacha-selftest (6 benchmarks), gacha-run, gacha-status, gacha-freeze, gacha-reveal."""
from __future__ import annotations

import datetime as dt
import gc
import json
import math
import os
import random
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from alphalab.config import REPO_ROOT, check_memory_guard, load_research_config
from alphalab.expr import ExprError, LookaheadError, compile_expr
from alphalab.gacha.availability import (
    apply_availability_guards,
    audit_expression_fields,
    build_data_audit_manifest,
    list_live_eligible_fields,
)
from alphalab.gacha.config import (
    GACHA_SPLITS,
    GachaConfig,
    ProvenanceState,
    TelemetryStats,
    TrialStatus,
)
from alphalab.gacha.executor import DAGExecutor, PrecomputedContext, build_precomputed_context
from alphalab.gacha.fingerprints import (
    expression_hash,
    signal_cosine_similarity,
    signal_simhash,
    template_and_family_hash,
)
from alphalab.gacha.hypotheses import diagnose_baseline_defects
from alphalab.gacha.islands import (
    MAPElitesPool,
    SEED_TEMPLATES,
    UCB1Scheduler,
    build_gacha_prompt,
    parse_llm_templates,
)
from alphalab.gacha.screener import (
    score_local_plateau,
    screen_alpha_track,
    screen_regime_track,
    screen_veto_track,
)
from alphalab.gacha.statistics import (
    PURE_NOISE_PLACEBO_KINDS,
    PlaceboCircuitBreaker,
    aggregate_family_pvalues,
    bh_fdr,
    block_bootstrap_pvalue,
    by_fdr,
    check_placebo_circuit_breaker,
    deflated_sharpe_ratio,
)
from alphalab.gacha.store import GachaStore
from alphalab.gacha.templates import (
    ExpandedCandidate,
    ParamTemplate,
    PlaceboFactory,
    expand_template_grid,
    infer_horizon_bucket,
)
from alphalab.gacha.verifier import (
    BaselineBundle,
    apply_candidate_to_baseline,
    build_baseline_bundle,
    eval_portfolio_5ph,
    m2_ridge_oos_icir_increment,
    run_dev_confirm_ablation,
    verify_l2_with_stress,
)
from alphalab.registry import get_git_sha
from alphalab.strategy import LeanPanel, load_lean_panel, rss_mb


def _load_gacha_panel_and_fields(
    cfg: dict[str, Any],
    *,
    start_year: int,
    end_year: int,
    include_v2: bool = True,
) -> tuple[LeanPanel, dict[str, np.ndarray], set[str]]:
    """Load lean panel (strictly bounded by start_year..end_year) & build guarded expr fields."""
    import pyarrow.parquet as pq

    need_extra = {"turnover_rate", "volume_ratio", "pe_ttm", "pb", "ps_ttm", "dv_ttm"}
    need_fin = {
        "fina_indicator": {
            "roe_dt", "roa", "ocf_to_debt", "ocf_to_shortdebt",
            "debt_to_assets", "grossprofit_margin", "dt_netprofit_yoy",
        },
        "balancesheet": {"total_assets", "goodwill"},
        "cashflow": {"n_cashflow_act"},
        "income": {"n_income_attr_p"},
    }
    panel = load_lean_panel(cfg, start_year=start_year, end_year=end_year, need_extra=need_extra, need_fin=need_fin)
    if panel.pit_violations != 0:
        raise RuntimeError(f"PIT violation detected: pit_violations={panel.pit_violations}")

    # Load high/low + schema-safe moneyflow & margin columns
    data_root = Path(cfg["paths"]["data_root"])
    date_to_row = {d: i for i, d in enumerate(panel.dates)}
    T, N = panel.close_adj.shape
    high_adj = np.full((T, N), np.nan, dtype=np.float32)
    low_adj = np.full((T, N), np.nan, dtype=np.float32)
    opt_cols = ("mf_net_big", "mf_net_elg", "mf_net_sm", "mf_gross_amt2", "mg_rzye", "mg_rz_netbuy")
    opt_mats = {c: np.full((T, N), np.nan, dtype=np.float32) for c in opt_cols}

    for y in range(start_year, end_year + 1):
        mp = data_root / "market" / f"{y}.parquet"
        if mp.exists():
            df = pd.read_parquet(mp, columns=["date", "symbol", "high_adj", "low_adj"])
            df["date"] = pd.to_datetime(df["date"])
            r = df["date"].map(date_to_row)
            c = df["symbol"].map(panel.sym_to_col)
            ok = r.notna() & c.notna()
            ri, ci = r[ok].to_numpy(dtype=np.int32), c[ok].to_numpy(dtype=np.int32)
            high_adj[ri, ci] = df.loc[ok, "high_adj"].to_numpy(dtype=np.float32)
            low_adj[ri, ci] = df.loc[ok, "low_adj"].to_numpy(dtype=np.float32)
        if include_v2:
            ep = data_root / "extra" / f"{y}.parquet"
            if ep.exists():
                avail = set(pq.read_schema(ep).names)
                want = [oc for oc in opt_cols if oc in avail]
                if want:
                    df = pd.read_parquet(ep, columns=["date", "symbol"] + want)
                    df["date"] = pd.to_datetime(df["date"])
                    r = df["date"].map(date_to_row)
                    c = df["symbol"].map(panel.sym_to_col)
                    ok = r.notna() & c.notna()
                    ri, ci = r[ok].to_numpy(dtype=np.int32), c[ok].to_numpy(dtype=np.int32)
                    for oc in want:
                        opt_mats[oc][ri, ci] = df.loc[ok, oc].to_numpy(dtype=np.float32)

    ret = np.full((T, N), np.nan, dtype=np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        prev_c = panel.close_adj[:-1]
        cur_c = panel.close_adj[1:]
        ret[1:] = np.where(np.isfinite(prev_c) & (prev_c > 0) & np.isfinite(cur_c), cur_c / prev_c - 1.0, np.nan).astype(np.float32)
        vwap = np.where(np.isfinite(panel.close_adj), (panel.open_adj + high_adj + low_adj + panel.close_adj) * 0.25, np.nan).astype(np.float32)
        vol = np.where(np.isfinite(panel.amount_cny) & np.isfinite(panel.close_raw) & (panel.close_raw > 0), panel.amount_cny / panel.close_raw, np.nan).astype(np.float32)

    fields: dict[str, np.ndarray] = {
        "$open": panel.open_adj,
        "$high": high_adj,
        "$low": low_adj,
        "$close": panel.close_adj,
        "$vwap": vwap,
        "$volume": vol,
        "$amount": (panel.amount_cny / 1000.0).astype(np.float32),
        "$return": ret,
    }
    if include_v2:
        cmv_cny = np.where(np.isfinite(panel.circ_mv) & (panel.circ_mv > 0), panel.circ_mv.astype(np.float64) * 1e4, np.nan)
        amt_cny = np.where(np.isfinite(panel.amount_cny) & (panel.amount_cny > 0), panel.amount_cny.astype(np.float64), np.nan)
        mf_denom = np.where(np.isfinite(opt_mats["mf_gross_amt2"]) & (opt_mats["mf_gross_amt2"] > 0), opt_mats["mf_gross_amt2"].astype(np.float64), np.nan)
        ta = np.where(np.isfinite(panel.fin["total_assets"]) & (panel.fin["total_assets"] > 0), panel.fin["total_assets"].astype(np.float64), np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            fields.update({
                "$ep_ttm": np.where(np.isfinite(panel.extra["pe_ttm"]) & (panel.extra["pe_ttm"] > 0), 1.0 / panel.extra["pe_ttm"], np.nan).astype(np.float32),
                "$bp": np.where(np.isfinite(panel.extra["pb"]) & (panel.extra["pb"] > 0), 1.0 / panel.extra["pb"], np.nan).astype(np.float32),
                "$sp_ttm": np.where(np.isfinite(panel.extra["ps_ttm"]) & (panel.extra["ps_ttm"] > 0), 1.0 / panel.extra["ps_ttm"], np.nan).astype(np.float32),
                "$dv_ttm": np.where(np.isfinite(panel.extra["dv_ttm"]) & (panel.extra["dv_ttm"] >= 0), panel.extra["dv_ttm"], np.nan).astype(np.float32),
                "$turnover": panel.extra["turnover_rate"].astype(np.float32),
                "$volume_ratio": panel.extra["volume_ratio"].astype(np.float32),
                "$circ_mv": panel.circ_mv.astype(np.float32),
                "$roe_dt": panel.fin["roe_dt"],
                "$roa": panel.fin["roa"],
                "$ocf_to_debt": panel.fin["ocf_to_debt"],
                "$ocf_to_shortdebt": panel.fin["ocf_to_shortdebt"],
                "$debt_to_assets": panel.fin["debt_to_assets"],
                "$gpm": panel.fin["grossprofit_margin"],
                "$profit_yoy": panel.fin["dt_netprofit_yoy"],
                "$ocf_to_mv": (panel.fin["n_cashflow_act"].astype(np.float64) / cmv_cny).astype(np.float32),
                "$accruals": ((panel.fin["n_income_attr_p"].astype(np.float64) - panel.fin["n_cashflow_act"].astype(np.float64)) / ta).astype(np.float32),
                "$goodwill_ratio": (np.nan_to_num(panel.fin["goodwill"].astype(np.float64), nan=0.0) / ta).astype(np.float32),
                "$mf_big_ratio": (opt_mats["mf_net_big"].astype(np.float64) / mf_denom).astype(np.float32),
                "$mf_elg_ratio": (opt_mats["mf_net_elg"].astype(np.float64) / mf_denom).astype(np.float32),
                "$mf_sm_ratio": (opt_mats["mf_net_sm"].astype(np.float64) / mf_denom).astype(np.float32),
                "$mg_rz_ratio": (opt_mats["mg_rzye"].astype(np.float64) / cmv_cny).astype(np.float32),
                "$mg_rz_net_ratio": (opt_mats["mg_rz_netbuy"].astype(np.float64) / amt_cny).astype(np.float32),
            })

    # Enforce availability guards (auto_lag=1 on margin fields, deduplicated)
    fields, lagged_fields = apply_availability_guards(fields, already_lagged=set())
    return panel, fields, lagged_fields


def _call_llm_for_templates(
    prompt: str,
    *,
    backend: str,
    model: str,
    timeout: int = 180,
    base_url: str | None = None,
    api_key: str | None = None,
) -> str:
    """Reuse miner.py OpenAI-compatible HTTP backend.

    Standard env vars `OPENAI_BASE_URL` / `OPENAI_API_KEY` are honored (as are
    `ALPHALAB_LLM_BASE_URL` / `ALPHALAB_LLM_API_KEY` and explicit arguments).
    The local OpenCode CLI is only invoked for `backend="opencode"` and is
    never required at import time.
    """
    from alphalab.miner import generate_via_openai, generate_via_opencode

    if backend == "openai":
        resolved_base_url = (
            base_url
            or os.environ.get("ALPHALAB_LLM_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL", "")
        )
        resolved_api_key = (
            api_key
            or os.environ.get("ALPHALAB_LLM_API_KEY")
            or os.environ.get("OPENAI_API_KEY", "")
        )
        if not resolved_base_url or not resolved_api_key:
            raise RuntimeError(
                "openai backend requires base_url/api_key or "
                "OPENAI_BASE_URL/OPENAI_API_KEY (or ALPHALAB_LLM_BASE_URL/ALPHALAB_LLM_API_KEY)"
            )
        _, raw = generate_via_openai(
            prompt,
            base_url=resolved_base_url,
            api_key=resolved_api_key,
            model=model,
            timeout_s=timeout,
        )
        return raw
    _, raw = generate_via_opencode(prompt, model=model, timeout_s=timeout)
    return raw


def run_gacha_selftest(cfg_dict: dict[str, Any] | None = None) -> dict[str, Any]:
    """Built-in 6-benchmark regression gate verifying anti-leakage, 3-track routing, D1/D2/DAG & placebo control."""
    t0 = time.perf_counter()
    cfg_dict = cfg_dict or load_research_config()
    gcfg = GachaConfig()
    print("=== AlphaLab Gacha V2 Self-Test (6 Benchmarks on DEV_SEARCH 2016-2020) ===")

    panel, fields, lagged = _load_gacha_panel_and_fields(cfg_dict, start_year=2015, end_year=2022, include_v2=True)
    base = build_baseline_bundle(panel, name="R26")
    ctx = build_precomputed_context(panel.dates, panel.open_adj, panel.hs300_close, base.pool, gcfg.diag_horizons)
    dag = DAGExecutor(fields, cache_max_bytes=int(gcfg.cache_max_gb * 1024**3))
    dev_s, dev_e = GACHA_SPLITS["DEV_SEARCH"].start, GACHA_SPLITS["DEV_SEARCH"].end or "2020-12-31"
    base_by_bps = {bps: eval_portfolio_5ph(panel, base, base.score, base.eligible, dev_s, dev_e, slippage_bps=bps) for bps in gcfg.stress_slippages_bps}

    checks: dict[str, dict[str, Any]] = {}

    # 1. Benchmark 1: F41_rev_5d -> high IC + high turnover/cost drag in L2
    expr_rev5 = "-(($close - DELAY($close, 5)) / DELAY($close, 5))"
    sig_rev5, _ = dag.evaluate(expr_rev5)
    a_rev5 = screen_alpha_track(sig_rev5, ctx, dev_s, dev_e, gcfg)
    l2_rev5 = verify_l2_with_stress(panel, base, base_by_bps, sig_rev5, track="alpha", sign=a_rev5["sign"], start=dev_s, end=dev_e, cfg=gcfg)
    b1_ok = (abs(a_rev5["nw_t"]) >= 3.0) and (l2_rev5["stress"]["10bp"]["delta_to"] > 0.30)
    checks["B1_rev5_high_ic_high_cost"] = {
        "passed": b1_ok,
        "nw_t": a_rev5["nw_t"],
        "delta_to_10bp": l2_rev5["stress"]["10bp"]["delta_to"],
        "delta_sharpe_10bp": l2_rev5["stress"]["10bp"]["delta_sharpe"],
    }

    # 2. Benchmark 2: sm_inflow20 -> Track B veto value detected
    expr_sm20 = "TS_MEAN($mf_sm_ratio, 20)"
    sig_sm20, _ = dag.evaluate(expr_sm20)
    v_sm20 = screen_veto_track(sig_sm20, ctx, base.top60_mask, dev_s, dev_e, gcfg)
    l2_sm20 = verify_l2_with_stress(panel, base, base_by_bps, sig_sm20, track="veto", sign=v_sm20["sign"], start=dev_s, end=dev_e, cfg=gcfg)
    b2_ok = (v_sm20["tail_10_excess"] < 0.0) and (v_sm20["nw_t"] >= 1.5)
    checks["B2_sm_inflow20_track_b_veto"] = {
        "passed": b2_ok,
        "tail_10_excess": v_sm20["tail_10_excess"],
        "veto_hit_avoided_loss": v_sm20["veto_hit_avoided_loss"],
        "nw_t": v_sm20["nw_t"],
        "delta_sharpe_10bp": l2_sm20["stress"]["10bp"]["delta_sharpe"],
    }

    # 3. Benchmark 3: F60_ntr60 -> D2 signal redundancy detection (|rho| >= 0.95)
    sig_tr60, _ = dag.evaluate("-TS_MEAN($turnover, 60)")
    sig_tr60_dup, _ = dag.evaluate("-TS_SUM($turnover, 60) / 60")
    h1, v1 = signal_simhash(sig_tr60, base.pool, ctx.sample_rows_d2)
    h2, v2 = signal_simhash(sig_tr60_dup, base.pool, ctx.sample_rows_d2)
    rho = abs(signal_cosine_similarity(v1, v2))
    checks["B3_ntr60_d2_redundancy"] = {"passed": rho >= 0.95, "cosine_rho": round(rho, 4), "simhash_eq": h1 == h2}

    # 4. Benchmark 4: Placebo controls -> false-positive rate controlled
    rng = np.random.default_rng(1234)
    p_sigs = [
        PlaceboFactory.make_ar1_synthetic(sig_tr60.shape, rho=0.92, rng=rng),
        PlaceboFactory.make_time_block_shift(sig_tr60, block_len=20, rng=rng),
        PlaceboFactory.make_industry_shuffle(sig_tr60, panel.industries, rng=rng),
    ]
    p_passed_l2 = 0
    for ps in p_sigs:
        pa = screen_alpha_track(ps, ctx, dev_s, dev_e, gcfg)
        if pa["passed_l1"]:
            pl2 = verify_l2_with_stress(panel, base, base_by_bps, ps, track="alpha", sign=pa["sign"], start=dev_s, end=dev_e, cfg=gcfg)
            if pl2["passed_increment"] and block_bootstrap_pvalue(pa["daily_series"], n_boot=200) < 0.05:
                p_passed_l2 += 1
    checks["B4_placebo_fp_controlled"] = {"passed": p_passed_l2 == 0, "n_placebo": len(p_sigs), "n_passed_l2": p_passed_l2}

    # 5. Benchmark 5: Lookahead / hk_ratio / auto-lag interception
    lookahead_blocked = False
    try:
        compile_expr("DELAY($close, -1)")
    except LookaheadError:
        lookahead_blocked = True
    hk_ok, hk_status, _ = audit_expression_fields({"$hk_ratio"}, allow_research_only=False)
    b5_ok = lookahead_blocked and (not hk_ok) and (hk_status == "EXECUTION_INELIGIBLE") and ("$mg_rz_ratio" in lagged)
    checks["B5_leakage_and_availability_guard"] = {
        "passed": b5_ok,
        "lookahead_blocked": lookahead_blocked,
        "hk_status": hk_status,
        "margin_auto_lagged": "$mg_rz_ratio" in lagged,
    }

    # 6. Benchmark 6: Equivalent expression D1 family_hash + DAG CSE cache hit
    _, fh_a = template_and_family_hash("TS_SUM($return, 20) / 20")
    _, fh_b = template_and_family_hash("TS_MEAN($return, 20)")
    hits_before = dag.cache.hits
    dag.evaluate("TS_MEAN($mf_sm_ratio, 20) + 0.01")
    hits_after = dag.cache.hits
    b6_ok = (fh_a == fh_b) and (hits_after > hits_before)
    checks["B6_d1_equivalence_and_dag_cache"] = {
        "passed": b6_ok,
        "family_hash_eq": fh_a == fh_b,
        "dag_cache_hits_delta": hits_after - hits_before,
        "dag_hit_rate": round(dag.cache.hit_rate, 4),
    }

    all_passed = all(v["passed"] for v in checks.values())
    elapsed = time.perf_counter() - t0
    for k, v in checks.items():
        tag = "PASS" if v["passed"] else "FAIL"
        print(f"  [{tag}] {k}: {json.dumps(v, ensure_ascii=False)}")
    print(f"[SELFTEST] all_passed={all_passed} | elapsed={elapsed:.1f}s | RSS={rss_mb():.0f} MB")
    return {"all_passed": all_passed, "elapsed_s": round(elapsed, 2), "checks": checks}


def run_gacha_loop(
    *,
    rounds: int = 10,
    batch_templates: int = 4,
    backend: str = "seed",
    model: str = "opencode-go/deepseek-v4.1-flash",
    baseline_name: str = "R28",
    include_v2: bool = True,
    ablation_arms: bool = False,
    target_draws: int = 0,
    run_id: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    timeout: int = 180,
) -> dict[str, Any]:
    """Run Gacha V2 closed-loop mining strictly on DEV_SEARCH (2016-2020), physical load cap 2015..2022."""
    t_all = time.perf_counter()
    cfg_dict = load_research_config()
    gcfg = GachaConfig(baseline_name=baseline_name, include_v2=include_v2)
    run_id = run_id or f"gacha_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    results_dir = Path(cfg_dict["paths"]["results_dir"])
    store = GachaStore(results_dir / "registry.sqlite")
    git_sha = get_git_sha(REPO_ROOT)

    # Physical isolation: ONLY load 2015..2022
    panel, fields, lagged = _load_gacha_panel_and_fields(
        cfg_dict, start_year=gcfg.dev_load_start_year, end_year=gcfg.dev_load_end_year, include_v2=include_v2,
    )
    audit_manifest = build_data_audit_manifest(
        start_year=gcfg.dev_load_start_year, end_year=gcfg.dev_load_end_year,
        pit_violations=panel.pit_violations, lagged_fields=lagged,
    )
    telemetry = TelemetryStats()
    store.log_run(run_id=run_id, git_sha=git_sha, config=gcfg.to_dict(), data_audit=audit_manifest, status="running")

    base = build_baseline_bundle(panel, name=baseline_name)
    ctx = build_precomputed_context(panel.dates, panel.open_adj, panel.hs300_close, base.pool, gcfg.diag_horizons)
    dag = DAGExecutor(fields, cache_max_bytes=int(gcfg.cache_max_gb * 1024**3))
    dev_s, dev_e = GACHA_SPLITS["DEV_SEARCH"].start, GACHA_SPLITS["DEV_SEARCH"].end or "2020-12-31"
    s_idx = int(np.searchsorted(panel.dates, pd.Timestamp(dev_s)))
    e_idx = min(int(np.searchsorted(panel.dates, pd.Timestamp(dev_e), side="right")), len(panel.dates))
    base_by_bps = {bps: eval_portfolio_5ph(panel, base, base.score, base.eligible, dev_s, dev_e, slippage_bps=bps) for bps in gcfg.stress_slippages_bps}

    defect_tasks = diagnose_baseline_defects(panel, base, ctx, dev_s, dev_e)
    pool_elites = MAPElitesPool(max_per_cell=gcfg.elites_per_cell)
    scheduler = UCB1Scheduler(warmup_rounds=gcfg.ucb_warmup_rounds, min_floor=gcfg.ucb_min_island_floor)
    known_expr_hashes = store.get_known_expression_hashes()
    elite_sig_vecs: list[tuple[str, np.ndarray]] = []
    recent_failures: list[dict[str, Any]] = []
    rng = random.Random(20261222)
    np_rng = np.random.default_rng(20261222)

    all_family_pvals: list[float] = []
    l2_family_records: list[dict[str, Any]] = []
    breaker = PlaceboCircuitBreaker(gcfg)
    arms = ("cold", "mutate", "cross", "repair") if ablation_arms else (None,)
    live_fields = list_live_eligible_fields(include_v2=include_v2)

    for r_idx in range(1, rounds + 1):
        arm = arms[(r_idx - 1) % len(arms)]
        island = scheduler.sample_island(rng)
        gen_op = scheduler.sample_gen_op(rng, ablation_arm=arm)
        track = "veto" if island == "veto_mine" else rng.choices(["alpha", "veto", "regime"], weights=[0.45, 0.40, 0.15], k=1)[0]
        defect = defect_tasks[(r_idx - 1) % len(defect_tasks)] if (gen_op in ("repair", "cold") and defect_tasks) else None

        t_llm = time.perf_counter()
        if backend == "seed":
            tpls = [SEED_TEMPLATES[(r_idx - 1 + j) % len(SEED_TEMPLATES)] for j in range(batch_templates)]
        else:
            prompt = build_gacha_prompt(
                island=island, track=track, gen_op=gen_op, batch_size=batch_templates,
                elites=pool_elites.all_elites(), recent_failures=recent_failures,
                defect_task=defect, include_v2=include_v2,
            )
            try:
                raw = _call_llm_for_templates(prompt, backend=backend, model=model, timeout=timeout, base_url=base_url, api_key=api_key)
                tpls = parse_llm_templates(raw, island, track, gen_op)
            except Exception as exc:
                print(f"[ROUND {r_idx}] LLM error ({exc}), falling back to seed templates")
                tpls = [SEED_TEMPLATES[(r_idx - 1) % len(SEED_TEMPLATES)]]
        n_llm_parsed = len(tpls)
        telemetry.llm_seconds += time.perf_counter() - t_llm
        telemetry.llm_templates += n_llm_parsed
        print(f"[ROUND {r_idx}/{rounds}] model={model} island={island} track={track} op={gen_op} | llm_parsed={n_llm_parsed}/{batch_templates} ({time.perf_counter()-t_llm:.1f}s)")

        # Inject 10% placebo control templates (75% pure-noise for circuit breaker, 25% random_ast diagnostic)
        n_placebo = max(1, int(round(len(tpls) * gcfg.placebo_ratio)))
        for p_i in range(n_placebo):
            if (r_idx + p_i) % 4 == 0:
                p_expr = PlaceboFactory.make_random_ast_expr(live_fields, rng=np_rng)
                tpls.append(ParamTemplate(p_expr, {}, island, track, "placebo_random_ast", gen_op="placebo:random_ast"))
            else:
                p_kind = PURE_NOISE_PLACEBO_KINDS[(r_idx + p_i) % len(PURE_NOISE_PLACEBO_KINDS)]
                tpls.append(ParamTemplate(f"[{p_kind}]", {}, island, track, p_kind, gen_op=f"placebo:{p_kind}"))

        round_elites_added = 0
        round_expanded_real = 0
        for tpl in tpls:
            is_placebo = tpl.gen_op.startswith("placebo")
            placebo_kind = tpl.gen_op.split(":", 1)[1] if ":" in tpl.gen_op else ("random_ast" if is_placebo else "")
            expanded = expand_template_grid(tpl, max_candidates=16)
            if not is_placebo:
                round_expanded_real += len(expanded)
            t_l0 = time.perf_counter()
            valid_cands: list[tuple[ExpandedCandidate, str, str, str, Any, np.ndarray]] = []
            trial_rows, metric_rows = [], []

            if placebo_kind in PURE_NOISE_PLACEBO_KINDS:
                cand = expanded[0]
                telemetry.l0_candidates += 1
                eh = expression_hash(f"{placebo_kind}_{uuid.uuid4().hex[:10]}")
                sig = PlaceboFactory.make_pure_noise_signal(
                    placebo_kind, base.score, base.pool, base.ind_codes, s_idx, e_idx, rng=np_rng,
                )
                valid_cands.append((cand, eh, eh, eh, None, sig))
            else:
                for cand in expanded:
                    telemetry.l0_candidates += 1
                    eh = expression_hash(cand.expr)
                    if eh in known_expr_hashes and not is_placebo:
                        trial_rows.append({
                            "trial_id": f"{run_id}_{uuid.uuid4().hex[:8]}", "run_id": run_id, "round_idx": r_idx,
                            "template_hash": eh, "family_hash": eh, "expression_hash": eh,
                            "expr": cand.expr, "track": cand.track, "island": cand.island,
                            "horizon_bucket": "mid", "is_placebo": is_placebo,
                            "status": TrialStatus.DUPLICATE.value, "reason": "D0 expression hash duplicate",
                        })
                        continue
                    known_expr_hashes.add(eh)
                    try:
                        ce = compile_expr(cand.expr)
                    except ExprError as exc:
                        status = TrialStatus.PIT_VIOLATION if isinstance(exc, LookaheadError) else TrialStatus.INVALID_EXPRESSION
                        trial_rows.append({
                            "trial_id": f"{run_id}_{uuid.uuid4().hex[:8]}", "run_id": run_id, "round_idx": r_idx,
                            "template_hash": eh, "family_hash": eh, "expression_hash": eh,
                            "expr": cand.expr, "track": cand.track, "island": cand.island,
                            "horizon_bucket": "mid", "is_placebo": is_placebo,
                            "status": status.value, "reason": str(exc),
                        })
                        continue

                    ok_avail, st_avail, msg_avail = audit_expression_fields(set(ce.fields_used), allow_research_only=gcfg.allow_research_only_fields)
                    if not ok_avail:
                        trial_rows.append({
                            "trial_id": f"{run_id}_{uuid.uuid4().hex[:8]}", "run_id": run_id, "round_idx": r_idx,
                            "template_hash": eh, "family_hash": eh, "expression_hash": eh,
                            "expr": cand.expr, "track": cand.track, "island": cand.island,
                            "horizon_bucket": infer_horizon_bucket(ce.lookback), "is_placebo": is_placebo,
                            "status": st_avail, "reason": msg_avail,
                        })
                        continue

                    th, fh = template_and_family_hash(cand.expr)
                    sig, _ = dag.evaluate(cand.expr)
                    valid_cands.append((cand, eh, th, fh, ce, sig))
            telemetry.l0_seconds += time.perf_counter() - t_l0

            if not valid_cands:
                store.log_trials_batch(trial_rows)
                continue

            # L1 immediate 3-track screening
            t_l1 = time.perf_counter()
            grid_res: list[dict[str, Any]] = []
            for cand, eh, th, fh, ce, sig in valid_cands:
                telemetry.l1_candidates += 1
                if cand.track == "veto":
                    sc = screen_veto_track(sig, ctx, base.top60_mask, dev_s, dev_e, gcfg)
                elif cand.track == "regime":
                    sc = screen_regime_track(sig, ctx, dev_s, dev_e, gcfg)
                else:
                    sc = screen_alpha_track(sig, ctx, dev_s, dev_e, gcfg)
                sc["grid_coord"] = cand.grid_coord
                grid_res.append(sc)
            telemetry.l1_seconds += time.perf_counter() - t_l1

            # Local continuous parameter plateau + centroid selection
            plt_info = score_local_plateau(grid_res)
            rep_idx = int(plt_info.get("rep_idx", 0))
            rep_cand, rep_eh, rep_th, rep_fh, rep_ce, rep_sig = valid_cands[rep_idx]
            rep_sc = grid_res[rep_idx]
            hb = infer_horizon_bucket(rep_ce.lookback) if rep_ce is not None else "mid"
            trial_id = f"{run_id}_{uuid.uuid4().hex[:8]}"

            store.upsert_templates([{
                "template_hash": rep_th, "family_hash": rep_fh, "island": rep_cand.island,
                "track": rep_cand.track, "template_expr": rep_cand.template_expr,
                "param_grid": tpl.param_grid, "parent_hash": tpl.parent_hash, "gen_op": tpl.gen_op,
            }])

            # Check L1 & plateau gates
            if rep_sc["coverage"] < gcfg.min_coverage:
                status = TrialStatus.LOW_COVERAGE
                reason = f"coverage={rep_sc['coverage']:.2f}"
            elif not rep_sc["passed_l1"]:
                status = TrialStatus.WEAK_VETO if rep_cand.track == "veto" else TrialStatus.WEAK_ALPHA
                reason = f"nw_t={rep_sc.get('nw_t', 0):.2f}"
            elif not plt_info["passed"]:
                status = TrialStatus.UNSTABLE_PARAMETERS
                reason = f"plateau={plt_info['plateau_score']:.2f}"
            else:
                # D2 signal redundancy check
                sh, svec = signal_simhash(rep_sig, base.pool, ctx.sample_rows_d2)
                max_rho = max((abs(signal_cosine_similarity(svec, ev)) for _, ev in elite_sig_vecs), default=0.0)
                if max_rho >= gcfg.signal_redundant_rho and not is_placebo:
                    status = TrialStatus.REDUNDANT_SIGNAL
                    reason = f"D2 cosine={max_rho:.3f}"
                else:
                    # L2 real-cost incremental verification + 4-tier stress + statistical confirmation
                    t_l2 = time.perf_counter()
                    telemetry.l2_candidates += 1
                    rmask = ctx.regimes.get(rep_sc.get("regime", "")) if rep_cand.track == "regime" else None
                    l2 = verify_l2_with_stress(
                        panel, base, base_by_bps, rep_sig,
                        track=rep_cand.track, sign=int(rep_sc["sign"]),
                        start=dev_s, end=dev_e, cfg=gcfg, regime_mask=rmask,
                    )
                    m2_inc = m2_ridge_oos_icir_increment(base.score, rep_sig * int(rep_sc["sign"]), ctx.fwd_ranks[20], base.pool, ctx.label_end_idx[20], s_idx, e_idx) if rep_cand.track == "alpha" else 0.0
                    telemetry.l2_seconds += time.perf_counter() - t_l2

                    fam_p = aggregate_family_pvalues([float(x.get("p_val", 1.0)) for x in grid_res])
                    boot_p = block_bootstrap_pvalue(rep_sc.get("daily_series", np.zeros(0)), block_len=gcfg.bootstrap_block_len, n_boot=gcfg.bootstrap_n_boot)
                    all_family_pvals.append(max(fam_p, boot_p))
                    n_trials_cum = max(1, len(all_family_pvals))
                    dsr = deflated_sharpe_ratio(l2["sharpe_10bp"], l2["n_obs"], n_trials_cum, skew=l2["skew"], kurt=l2["kurt"])

                    if l2["excessive_cost"]:
                        status = TrialStatus.EXCESSIVE_COST
                        reason = f"delta_to={l2['stress']['10bp']['delta_to']:+.2f}"
                    elif not l2["passed_increment"]:
                        status = TrialStatus.NEGATIVE_INCREMENT
                        reason = f"dSh10={l2['stress']['10bp']['delta_sharpe']:+.3f}, dSh20={l2['stress']['20bp']['delta_sharpe']:+.3f}"
                    else:
                        status = TrialStatus.ELITE
                        reason = f"dSh10={l2['stress']['10bp']['delta_sharpe']:+.3f}, DSR={dsr:.2f}, m2_icir={m2_inc:+.3f}"
                        if not is_placebo:
                            telemetry.valid_factors += 1
                            round_elites_added += 1
                            elite_sig_vecs.append((trial_id, svec))
                            pool_elites.try_insert({
                                "trial_id": trial_id, "expression_hash": rep_eh, "expr": rep_cand.expr,
                                "island": rep_cand.island, "track": rep_cand.track, "horizon_bucket": hb,
                                "score": float(l2["stress"]["10bp"]["delta_sharpe"] + 0.5 * plt_info["plateau_score"]),
                                "behavior": {"holding_overlap": l2["holding_overlap"], "adv20_cap_ratio": l2["adv20_capacity_ratio"], "delta_to": l2["stress"]["10bp"]["delta_to"]},
                            })

                    metric_rows.append({
                        "trial_id": trial_id, "primary_h": gcfg.primary_horizon,
                        "decay": rep_sc.get("decay", {}),
                        "track_metrics": {k: v for k, v in rep_sc.items() if k != "daily_series"},
                        "plateau": plt_info,
                        "stress": l2["stress"],
                        "stats": {"family_p": fam_p, "boot_p": boot_p, "dsr": round(dsr, 4), "m2_ridge_icir_inc": m2_inc, "holding_overlap": l2["holding_overlap"]},
                    })

            if is_placebo:
                breaker.record(placebo_kind, status == TrialStatus.ELITE)
            elif status != TrialStatus.ELITE:
                recent_failures.append({"status": status.value, "expr": rep_cand.expr, "reason": reason})
                recent_failures = recent_failures[-20:]

            trial_rows.append({
                "trial_id": trial_id, "run_id": run_id, "round_idx": r_idx,
                "template_hash": rep_th, "family_hash": rep_fh, "expression_hash": rep_eh,
                "signal_hash": "", "portfolio_hash": "",
                "expr": rep_cand.expr, "track": rep_cand.track, "island": rep_cand.island,
                "horizon_bucket": hb, "is_placebo": is_placebo,
                "status": status.value, "reason": reason,
            })
            store.log_trials_batch(trial_rows)
            store.log_metrics_batch(metric_rows)

        scheduler.record(island, float(round_elites_added))
        dag.cache.shrink_if_memory_pressure(cfg_dict)
        telemetry.peak_rss_gb = max(telemetry.peak_rss_gb, rss_mb() / 1024.0)
        telemetry.cse_cache_hits = dag.cache.hits
        telemetry.cse_cache_misses = dag.cache.misses
        total_placebo_seen = breaker.noise_total + breaker.random_ast_total
        cum_real_draws = telemetry.l0_candidates - total_placebo_seen
        print(
            f"  -> round_done: expanded={round_expanded_real} elites_added={round_elites_added} "
            f"| cum_draws={cum_real_draws}" + (f"/{target_draws}" if target_draws > 0 else "")
            + f" | total_elites={telemetry.valid_factors} | noise_placebo={breaker.noise_passed}/{breaker.noise_total} "
            + f"| rand_ast={breaker.random_ast_passed}/{breaker.random_ast_total} | mult={breaker.current_mult:.2f}x | CSE_hit={dag.cache.hit_rate:.1%} | RSS={rss_mb():.0f} MB"
        )

        b_state = breaker.maybe_tighten(gcfg)
        if b_state["applied"]:
            print(
                f"[CIRCUIT BREAKER #{b_state['trigger_count']}] Pure-noise L2 rate "
                f"{b_state['noise_passed']}/{b_state['noise_total']} ({b_state['noise_rate']:.2%}) > {gcfg.placebo_max_l2_rate:.0%}; "
                f"3-track mult={b_state['current_mult']:.2f}x "
                f"(alpha_t={gcfg.l1_alpha_min_abs_t:.2f}, veto_t={gcfg.l1_veto_min_nw_t:.2f}, regime_t={gcfg.l1_regime_min_abs_t:.2f})"
            )

        if target_draws > 0 and cum_real_draws >= target_draws:
            print(f"[TARGET REACHED] cum_draws={cum_real_draws} >= target_draws={target_draws}, stopping early at round {r_idx}.")
            break

    store.upsert_elites(pool_elites.to_db_rows())
    store.log_run(run_id=run_id, git_sha=git_sha, config=gcfg.to_dict(), data_audit=audit_manifest, telemetry=telemetry.to_dict(), status="completed")

    # Write concise Markdown report
    rep_path = results_dir / "reports" / f"{run_id}_gacha_report.md"
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    cov_sum = pool_elites.coverage_summary()
    lines = [
        f"# AlphaLab Gacha V2 运行报告（`{run_id}`）",
        "",
        f"- 时间：{dt.datetime.now().isoformat(timespec='seconds')} | 基线：`{baseline_name}` | 耗时：`{time.perf_counter()-t_all:.1f}s` | 峰值 RSS：`{telemetry.peak_rss_gb:.2f} GB` | `pit_violations = 0`",
        f"- 物理隔离区间：仅加载 `2015–2022`，探索严格限定于 `DEV_SEARCH (2016–2020)`；`DEV_CONFIRM (2021–2022)` 留待 `gacha-freeze`。",
        f"- 吞吐遥测：`L0={telemetry.l0_cand_per_s:.1f} cand/s` | `L1={telemetry.l1_cand_per_s:.1f} cand/s` | `L2={telemetry.l2_cand_per_hr:.0f} cand/hr` | `CSE Hit={telemetry.cse_cache_hit_rate:.1%}`",
        f"- 精英池覆盖：`{cov_sum['filled_cells']}/{cov_sum['total_cells']}` (`{cov_sum['coverage_pct']:.1%}`) | 本次有效精英：`{telemetry.valid_factors}` | 纯噪声安慰剂：`{breaker.noise_passed}/{breaker.noise_total}` (`{breaker.noise_rate:.2%}`) | `random_ast` 对照：`{breaker.random_ast_passed}/{breaker.random_ast_total}` (`{breaker.random_ast_rate:.2%}`) | 熔断倍率：`{breaker.current_mult:.2f}x` (`{breaker.trigger_count}` 次)",
        "",
        "## 精英池 Top 10",
        "",
        "| 岛屿 | 轨道 | 周期 | Score | 表达式 |",
        "|---|---|---|---:|---|",
    ]
    for e in pool_elites.all_elites()[:10]:
        lines.append(f"| {e['island']} | {e['track']} | {e['horizon_bucket']} | {e['score']:+.4f} | `{e['expr']}` |")
    rep_path.write_text("\n".join(lines), encoding="utf-8")
    store.close()
    print(f"[GACHA RUN DONE] {run_id} | elites={telemetry.valid_factors} | report -> {rep_path}")
    return {"run_id": run_id, "telemetry": telemetry.to_dict(), "elites": telemetry.valid_factors, "report": str(rep_path)}


def show_gacha_status() -> dict[str, Any]:
    cfg_dict = load_research_config()
    store = GachaStore(Path(cfg_dict["paths"]["results_dir"]) / "registry.sqlite")
    stats = store.get_cumulative_trial_stats()
    chain_ok, chain_msg = store.verify_vault_chain()
    store.close()
    out = {**stats, "vault_chain_ok": chain_ok, "vault_chain_msg": chain_msg}
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return out


def run_gacha_freeze(*, name: str, baseline_name: str = "R28", max_select: int = 10) -> dict[str, Any]:
    """Run DEV_CONFIRM (2021-2022) greedy forward selection + LOO ablation and freeze snapshot (0..10 allowed)."""
    cfg_dict = load_research_config()
    store = GachaStore(Path(cfg_dict["paths"]["results_dir"]) / "registry.sqlite")
    elites = store.get_elites()
    panel, fields, _ = _load_gacha_panel_and_fields(cfg_dict, start_year=2015, end_year=2022, include_v2=True)
    base = build_baseline_bundle(panel, name=baseline_name)
    ctx = build_precomputed_context(panel.dates, panel.open_adj, panel.hs300_close, base.pool, (20,))
    dag = DAGExecutor(fields)

    cands = []
    for e in elites[:30]:
        try:
            sig, _ = dag.evaluate(e["expr"])
            tm = json.loads(e["track_metrics_json"] or "{}")
            cands.append({
                "trial_id": e["trial_id"],
                "expr": e["expr"],
                "track": e["track"],
                "island": e["island"],
                "sign": int(tm.get("sign", 1)),
                "regime": tm.get("regime"),
                "regime_mask": ctx.regimes.get(tm.get("regime", "")) if e["track"] == "regime" else None,
                "signal": sig,
            })
        except Exception:
            continue

    dc = GACHA_SPLITS["DEV_CONFIRM"]
    selected, ablation = run_dev_confirm_ablation(panel, base, cands, start=dc.start, end=dc.end or "2022-12-31", max_select=max_select)
    sel_meta = [{"trial_id": x["trial_id"], "expr": x["expr"], "track": x["track"], "island": x["island"], "sign": x["sign"], "regime": x["regime"]} for x in selected]
    snapshot = {"baseline": baseline_name, "hold_buf": base.hold_buf, "k": base.k, "sw1_cap": base.sw1_cap, "factors": sel_meta}
    store.save_freeze(
        freeze_id=name, git_sha=get_git_sha(REPO_ROOT), baseline_name=baseline_name,
        selected_trials=sel_meta, ablation=ablation, snapshot=snapshot,
        notes=f"DEV_CONFIRM ({dc.start}..{dc.end}) greedy+LOO freeze; n_selected={len(sel_meta)}",
    )
    store.close()
    print(f"[FREEZE DONE] freeze_id={name} | baseline={baseline_name} | selected={len(sel_meta)}")
    return {"freeze_id": name, "selected": sel_meta, "ablation": ablation}


def run_gacha_reveal(*, freeze_id: str, dataset: str) -> dict[str, Any]:
    """Explicit manual historical reveal with mandatory tamper-evident vault hash-chain audit."""
    ds_key = dataset.upper()
    if ds_key not in ("HIST_OOS_23_26", "HIST_REGIME_P"):
        raise ValueError(f"dataset must be hist_oos_23_26 or hist_regime_p, got: {dataset}")
    sp = GACHA_SPLITS[ds_key]

    cfg_dict = load_research_config()
    store = GachaStore(Path(cfg_dict["paths"]["results_dir"]) / "registry.sqlite")
    ok, msg = store.verify_vault_chain()
    if not ok:
        store.close()
        raise RuntimeError(f"Vault audit chain corrupted: {msg}")
    frz = store.get_freeze(freeze_id)
    if frz is None:
        store.close()
        raise KeyError(f"Freeze not found: {freeze_id}")

    panel, fields, _ = _load_gacha_panel_and_fields(cfg_dict, start_year=2009, end_year=2026, include_v2=True)
    base = build_baseline_bundle(panel, name=frz["baseline_name"])
    ctx = build_precomputed_context(panel.dates, panel.open_adj, panel.hs300_close, base.pool, (20,))
    dag = DAGExecutor(fields)

    cur_sc, cur_el = base.score.copy(), base.eligible.copy()
    for f in frz["selected_trials"]:
        sig, _ = dag.evaluate(f["expr"])
        tb = BaselineBundle(
            name=base.name, score=cur_sc, eligible=cur_el, pool=base.pool, base_block=base.base_block,
            top60_mask=base.top60_mask, ind_codes=base.ind_codes, n_inds=base.n_inds,
            k=base.k, sw1_cap=base.sw1_cap, hold_buf=base.hold_buf,
        )
        rmask = ctx.regimes.get(f.get("regime", "")) if f["track"] == "regime" else None
        cur_sc, cur_el = apply_candidate_to_baseline(tb, sig, track=f["track"], sign=int(f["sign"]), regime_mask=rmask)

    b_ev = eval_portfolio_5ph(panel, base, base.score, base.eligible, sp.start, sp.end or "2026-12-04", slippage_bps=10.0)
    f_ev = eval_portfolio_5ph(panel, base, cur_sc, cur_el, sp.start, sp.end or "2026-12-04", slippage_bps=10.0)
    metrics = {
        "baseline_cagr": round(b_ev["cagr"], 5), "baseline_mdd": round(b_ev["mdd"], 4), "baseline_sharpe": round(b_ev["sharpe"], 4),
        "frozen_cagr": round(f_ev["cagr"], 5), "frozen_mdd": round(f_ev["mdd"], 4), "frozen_sharpe": round(f_ev["sharpe"], 4),
        "frozen_ann_to": round(f_ev["ann_to"], 4),
        "delta_cagr": round(f_ev["cagr"] - b_ev["cagr"], 5),
        "delta_sharpe": round(f_ev["sharpe"] - b_ev["sharpe"], 4),
    }
    rec = store.append_vault_audit(
        dataset_id=ds_key,
        date_range=f"{sp.start}..{sp.end}",
        provenance_state=sp.provenance.value,
        freeze_id=freeze_id,
        git_sha=get_git_sha(REPO_ROOT),
        metrics=metrics,
        used_for_selection=False,
    )
    store.close()
    print(f"[REVEAL {ds_key} ({sp.provenance.value})] freeze={freeze_id} | {json.dumps(metrics, ensure_ascii=False)} | sha={rec['entry_sha256'][:12]}")
    return {"dataset": ds_key, "provenance": sp.provenance.value, "metrics": metrics, "audit_sha": rec["entry_sha256"]}

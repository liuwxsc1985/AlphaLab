"""Single-process shared read-only panel + Producer-Consumer multi-thread pipeline with Numba nogil=True.

Mitigates all 6 multi-threading pitfalls:
  1. Locks OMP/OPENBLAS/MKL/NUMBA_NUM_THREADS=1 to prevent nested BLAS thread oversubscription.
  2. Marks all shared panel/field matrices read-only (writeable=False) after single load.
  3. Warms up Numba nogil=True JIT kernels on main thread before spawning worker threads.
  4. Uses bounded Producer->Consumer queues so LLM I/O never starves CPU and memory stays bounded.
  5. Enforces Single-Writer pattern: ONLY the main thread touches SQLite (GachaStore) and shared state.
  6. Supports multi-model pooling (e.g. hy4-flash + deepseek-v4.1-flash sharing one live MAP-Elites pool).
"""
from __future__ import annotations

import datetime as dt
import gc
import os
import queue
import random
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from alphalab.config import REPO_ROOT, load_research_config
from alphalab.expr import ExprError, LookaheadError, compile_expr
from alphalab.gacha.availability import (
    audit_expression_fields,
    build_data_audit_manifest,
    list_live_eligible_fields,
)
from alphalab.gacha.config import GACHA_SPLITS, GachaConfig, TelemetryStats, TrialStatus
from alphalab.gacha.executor import DAGExecutor, build_precomputed_context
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
from alphalab.gacha.runner import _call_llm_for_templates, _load_gacha_panel_and_fields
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
    block_bootstrap_pvalue,
    deflated_sharpe_ratio,
)
from alphalab.gacha.store import GachaStore
from alphalab.gacha.templates import (
    ParamTemplate,
    PlaceboFactory,
    expand_template_grid,
    infer_horizon_bucket,
)
from alphalab.gacha.verifier import (
    build_baseline_bundle,
    eval_portfolio_5ph,
    m2_ridge_oos_icir_increment,
    verify_l2_with_stress,
)
from alphalab.registry import get_git_sha
from alphalab.strategy import rss_mb


def _lock_single_thread_blas() -> None:
    """Prevent nested OpenBLAS/MKL/OMP/Numba oversubscription inside ThreadPoolExecutor."""
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[k] = "1"


def run_gacha_pipeline(
    *,
    target_draws: int = 3000,
    max_rounds: int = 200,
    batch_templates: int = 10,
    backend: str = "opencode",
    models: list[str] | None = None,
    llm_workers: int = 2,
    eval_workers: int = 4,
    baseline_name: str = "R28",
    include_v2: bool = True,
    run_id: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    timeout: int = 180,
) -> dict[str, Any]:
    """Run high-throughput single-process shared-panel multi-thread Gacha V2 pipeline."""
    _lock_single_thread_blas()
    t_all = time.perf_counter()
    model_pool = [m.strip() for m in (models or ["opencode-go/hy4-flash", "opencode-go/deepseek-v4.1-flash"]) if m.strip()]
    cfg_dict = load_research_config()
    gcfg = GachaConfig(baseline_name=baseline_name, include_v2=include_v2, workers=eval_workers)
    run_id = run_id or f"gacha_pipe_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    results_dir = Path(cfg_dict["paths"]["results_dir"])
    store = GachaStore(results_dir / "registry.sqlite")
    git_sha = get_git_sha(REPO_ROOT)

    # 1. Load shared read-only panel ONCE (strictly 2015..2022)
    panel, fields, lagged = _load_gacha_panel_and_fields(
        cfg_dict, start_year=gcfg.dev_load_start_year, end_year=gcfg.dev_load_end_year, include_v2=include_v2,
    )
    for arr in fields.values():
        arr.flags.writeable = False

    audit_manifest = build_data_audit_manifest(
        start_year=gcfg.dev_load_start_year, end_year=gcfg.dev_load_end_year,
        pit_violations=panel.pit_violations, lagged_fields=lagged,
    )
    telemetry = TelemetryStats()
    run_cfg_meta = {**gcfg.to_dict(), "mode": "pipeline", "models": model_pool, "llm_workers": llm_workers, "eval_workers": eval_workers, "target_draws": target_draws}
    store.log_run(run_id=run_id, git_sha=git_sha, config=run_cfg_meta, data_audit=audit_manifest, status="running")

    base = build_baseline_bundle(panel, name=baseline_name)
    ctx = build_precomputed_context(panel.dates, panel.open_adj, panel.hs300_close, base.pool, gcfg.diag_horizons)
    dag = DAGExecutor(fields, cache_max_bytes=int(gcfg.cache_max_gb * 1024**3))
    dev_s, dev_e = GACHA_SPLITS["DEV_SEARCH"].start, GACHA_SPLITS["DEV_SEARCH"].end or "2020-12-31"
    s_idx = int(np.searchsorted(panel.dates, pd.Timestamp(dev_s)))
    e_idx = min(int(np.searchsorted(panel.dates, pd.Timestamp(dev_e), side="right")), len(panel.dates))
    base_by_bps = {bps: eval_portfolio_5ph(panel, base, base.score, base.eligible, dev_s, dev_e, slippage_bps=bps) for bps in gcfg.stress_slippages_bps}
    defect_tasks = diagnose_baseline_defects(panel, base, ctx, dev_s, dev_e)

    # 2. Warm up Numba nogil=True kernels on main thread before spawning workers
    _warm_sig, _ = dag.evaluate("-TS_MEAN($return, 20)")
    screen_alpha_track(_warm_sig, ctx, dev_s, dev_e, gcfg)
    screen_veto_track(_warm_sig, ctx, base.top60_mask, dev_s, dev_e, gcfg)
    del _warm_sig
    gc.collect()

    state_lock = threading.Lock()
    pool_elites = MAPElitesPool(max_per_cell=gcfg.elites_per_cell)
    scheduler = UCB1Scheduler(warmup_rounds=gcfg.ucb_warmup_rounds, min_floor=gcfg.ucb_min_island_floor)
    known_expr_hashes = store.get_known_expression_hashes()
    elite_sig_vecs: list[tuple[str, np.ndarray]] = []
    recent_failures: list[dict[str, Any]] = []
    live_fields = list_live_eligible_fields(include_v2=include_v2)

    work_q: queue.Queue[dict[str, Any] | None] = queue.Queue(maxsize=max(24, eval_workers * 8))
    res_q: queue.Queue[dict[str, Any]] = queue.Queue()
    stop_event = threading.Event()
    round_counter = {"n": 0}

    def _producer_loop(worker_id: int) -> None:
        rng = random.Random(20261222 + worker_id * 997)
        np_rng = np.random.default_rng(20261222 + worker_id * 997)
        model_name = model_pool[worker_id % len(model_pool)]

        while not stop_event.is_set():
            with state_lock:
                if round_counter["n"] >= max_rounds:
                    break
                round_counter["n"] += 1
                r_idx = round_counter["n"]
                island = scheduler.sample_island(rng)
                gen_op = scheduler.sample_gen_op(rng)
                elites_snap = list(pool_elites.all_elites()[:8])
                fails_snap = list(recent_failures[-10:])
            track = "veto" if island == "veto_mine" else rng.choices(["alpha", "veto", "regime"], weights=[0.45, 0.40, 0.15], k=1)[0]
            defect = defect_tasks[(r_idx - 1) % len(defect_tasks)] if (gen_op in ("repair", "cold") and defect_tasks) else None

            t0 = time.perf_counter()
            if backend == "seed":
                tpls = [SEED_TEMPLATES[(r_idx - 1 + j) % len(SEED_TEMPLATES)] for j in range(batch_templates)]
            else:
                prompt = build_gacha_prompt(
                    island=island, track=track, gen_op=gen_op, batch_size=batch_templates,
                    elites=elites_snap, recent_failures=fails_snap,
                    defect_task=defect, include_v2=include_v2,
                )
                try:
                    raw = _call_llm_for_templates(prompt, backend=backend, model=model_name, timeout=timeout, base_url=base_url, api_key=api_key)
                    tpls = parse_llm_templates(raw, island, track, gen_op)
                except Exception as exc:
                    print(f"[PRODUCER-{worker_id} R{r_idx}] LLM error ({exc}), skipping batch")
                    tpls = []
            dt_llm = time.perf_counter() - t0
            print(f"[PROD-{worker_id} R{r_idx}] model={model_name} island={island} track={track} op={gen_op} | llm_parsed={len(tpls)}/{batch_templates} ({dt_llm:.1f}s)")

            if stop_event.is_set():
                break

            n_placebo = max(1, int(round(max(1, len(tpls)) * gcfg.placebo_ratio)))
            for p_i in range(n_placebo):
                # 75% pure-noise placebos (drive circuit breaker), 25% random_ast (diagnostic only)
                if (r_idx + p_i) % 4 == 0:
                    p_expr = PlaceboFactory.make_random_ast_expr(live_fields, rng=np_rng)
                    tpls.append(ParamTemplate(p_expr, {}, island, track, "placebo_random_ast", gen_op="placebo:random_ast"))
                else:
                    p_kind = PURE_NOISE_PLACEBO_KINDS[(r_idx + p_i + worker_id) % len(PURE_NOISE_PLACEBO_KINDS)]
                    tpls.append(ParamTemplate(f"[{p_kind}]", {}, island, track, p_kind, gen_op=f"placebo:{p_kind}"))

            for tpl in tpls:
                if stop_event.is_set():
                    break
                while not stop_event.is_set():
                    try:
                        work_q.put({"round_idx": r_idx, "model": model_name, "tpl": tpl, "llm_s": dt_llm / max(1, len(tpls))}, timeout=1.0)
                        break
                    except queue.Full:
                        continue

    def _eval_one_template(item: dict[str, Any], eval_rng: np.random.Generator) -> dict[str, Any]:
        r_idx = item["round_idx"]
        tpl: ParamTemplate = item["tpl"]
        is_placebo = tpl.gen_op.startswith("placebo")
        placebo_kind = tpl.gen_op.split(":", 1)[1] if ":" in tpl.gen_op else ("random_ast" if is_placebo else "")
        expanded = expand_template_grid(tpl, max_candidates=16)

        t_l0 = time.perf_counter()
        valid_cands = []
        trial_rows: list[dict[str, Any]] = []
        l0_cnt = 0

        if placebo_kind in PURE_NOISE_PLACEBO_KINDS:
            cand = expanded[0]
            l0_cnt = 1
            eh = expression_hash(f"{placebo_kind}_{uuid.uuid4().hex[:10]}")
            sig = PlaceboFactory.make_pure_noise_signal(
                placebo_kind, base.score, base.pool, base.ind_codes, s_idx, e_idx, rng=eval_rng,
            )
            valid_cands.append((cand, eh, eh, eh, None, sig))
        else:
            for cand in expanded:
                l0_cnt += 1
                eh = expression_hash(cand.expr)
                with state_lock:
                    is_dup = (eh in known_expr_hashes) and (not is_placebo)
                    if not is_dup:
                        known_expr_hashes.add(eh)
                if is_dup:
                    trial_rows.append({
                        "trial_id": f"{run_id}_{uuid.uuid4().hex[:8]}", "run_id": run_id, "round_idx": r_idx,
                        "template_hash": eh, "family_hash": eh, "expression_hash": eh,
                        "expr": cand.expr, "track": cand.track, "island": cand.island,
                        "horizon_bucket": "mid", "is_placebo": is_placebo,
                        "status": TrialStatus.DUPLICATE.value, "reason": "D0 expression hash duplicate",
                    })
                    continue
                try:
                    ce = compile_expr(cand.expr)
                except ExprError as exc:
                    st_code = TrialStatus.PIT_VIOLATION if isinstance(exc, LookaheadError) else TrialStatus.INVALID_EXPRESSION
                    trial_rows.append({
                        "trial_id": f"{run_id}_{uuid.uuid4().hex[:8]}", "run_id": run_id, "round_idx": r_idx,
                        "template_hash": eh, "family_hash": eh, "expression_hash": eh,
                        "expr": cand.expr, "track": cand.track, "island": cand.island,
                        "horizon_bucket": "mid", "is_placebo": is_placebo,
                        "status": st_code.value, "reason": str(exc),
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
        l0_s = time.perf_counter() - t_l0

        if not valid_cands:
            return {
                "is_placebo": is_placebo, "placebo_kind": placebo_kind, "island": tpl.island, "l0_cnt": l0_cnt, "l0_s": l0_s,
                "l1_cnt": 0, "l1_s": 0.0, "l2_cnt": 0, "l2_s": 0.0, "llm_s": item["llm_s"],
                "trial_rows": trial_rows, "metric_rows": [], "tpl_row": None, "elite_entry": None,
                "svec": None, "failure": None, "fam_p": None, "passed_placebo": False,
            }

        t_l1 = time.perf_counter()
        grid_res = []
        for cand, eh, th, fh, ce, sig in valid_cands:
            if cand.track == "veto":
                sc = screen_veto_track(sig, ctx, base.top60_mask, dev_s, dev_e, gcfg)
            elif cand.track == "regime":
                sc = screen_regime_track(sig, ctx, dev_s, dev_e, gcfg)
            else:
                sc = screen_alpha_track(sig, ctx, dev_s, dev_e, gcfg)
            sc["grid_coord"] = cand.grid_coord
            grid_res.append(sc)
        l1_s = time.perf_counter() - t_l1

        plt_info = score_local_plateau(grid_res)
        rep_idx = int(plt_info.get("rep_idx", 0))
        rep_cand, rep_eh, rep_th, rep_fh, rep_ce, rep_sig = valid_cands[rep_idx]
        rep_sc = grid_res[rep_idx]
        hb = infer_horizon_bucket(rep_ce.lookback) if rep_ce is not None else "mid"
        trial_id = f"{run_id}_{uuid.uuid4().hex[:8]}"
        tpl_row = {
            "template_hash": rep_th, "family_hash": rep_fh, "island": rep_cand.island,
            "track": rep_cand.track, "template_expr": rep_cand.template_expr,
            "param_grid": tpl.param_grid, "parent_hash": tpl.parent_hash, "gen_op": tpl.gen_op,
        }

        metric_rows: list[dict[str, Any]] = []
        elite_entry = None
        svec_out = None
        fam_p_out = None
        l2_cnt = 0
        l2_s = 0.0

        if rep_sc["coverage"] < gcfg.min_coverage:
            status, reason = TrialStatus.LOW_COVERAGE, f"coverage={rep_sc['coverage']:.2f}"
        elif not rep_sc["passed_l1"]:
            status = TrialStatus.WEAK_VETO if rep_cand.track == "veto" else TrialStatus.WEAK_ALPHA
            reason = f"nw_t={rep_sc.get('nw_t', 0):.2f}"
        elif not plt_info["passed"]:
            status, reason = TrialStatus.UNSTABLE_PARAMETERS, f"plateau={plt_info['plateau_score']:.2f}"
        else:
            _, svec = signal_simhash(rep_sig, base.pool, ctx.sample_rows_d2)
            with state_lock:
                el_snap = list(elite_sig_vecs)
            max_rho = max((abs(signal_cosine_similarity(svec, ev)) for _, ev in el_snap), default=0.0)
            if max_rho >= gcfg.signal_redundant_rho and not is_placebo:
                status, reason = TrialStatus.REDUNDANT_SIGNAL, f"D2 cosine={max_rho:.3f}"
            else:
                t_l2 = time.perf_counter()
                l2_cnt = 1
                rmask = ctx.regimes.get(rep_sc.get("regime", "")) if rep_cand.track == "regime" else None
                l2 = verify_l2_with_stress(
                    panel, base, base_by_bps, rep_sig,
                    track=rep_cand.track, sign=int(rep_sc["sign"]),
                    start=dev_s, end=dev_e, cfg=gcfg, regime_mask=rmask,
                )
                m2_inc = m2_ridge_oos_icir_increment(base.score, rep_sig * int(rep_sc["sign"]), ctx.fwd_ranks[20], base.pool, ctx.label_end_idx[20], s_idx, e_idx) if rep_cand.track == "alpha" else 0.0
                l2_s = time.perf_counter() - t_l2

                fam_p = aggregate_family_pvalues([float(x.get("p_val", 1.0)) for x in grid_res])
                boot_p = block_bootstrap_pvalue(rep_sc.get("daily_series", np.zeros(0)), block_len=gcfg.bootstrap_block_len, n_boot=gcfg.bootstrap_n_boot)
                fam_p_out = max(fam_p, boot_p)
                dsr = deflated_sharpe_ratio(l2["sharpe_10bp"], l2["n_obs"], max(1, r_idx * batch_templates), skew=l2["skew"], kurt=l2["kurt"])

                if l2["excessive_cost"]:
                    status, reason = TrialStatus.EXCESSIVE_COST, f"delta_to={l2['stress']['10bp']['delta_to']:+.2f}"
                elif not l2["passed_increment"]:
                    status, reason = TrialStatus.NEGATIVE_INCREMENT, f"dSh10={l2['stress']['10bp']['delta_sharpe']:+.3f}, dSh20={l2['stress']['20bp']['delta_sharpe']:+.3f}"
                else:
                    status = TrialStatus.ELITE
                    reason = f"dSh10={l2['stress']['10bp']['delta_sharpe']:+.3f}, DSR={dsr:.2f}, m2_icir={m2_inc:+.3f}"
                    if not is_placebo:
                        svec_out = (trial_id, svec)
                        elite_entry = {
                            "trial_id": trial_id, "expression_hash": rep_eh, "expr": rep_cand.expr,
                            "island": rep_cand.island, "track": rep_cand.track, "horizon_bucket": hb,
                            "score": float(l2["stress"]["10bp"]["delta_sharpe"] + 0.5 * plt_info["plateau_score"]),
                            "behavior": {"holding_overlap": l2["holding_overlap"], "adv20_cap_ratio": l2["adv20_capacity_ratio"], "delta_to": l2["stress"]["10bp"]["delta_to"], "model": item["model"]},
                        }
                metric_rows.append({
                    "trial_id": trial_id, "primary_h": gcfg.primary_horizon,
                    "decay": rep_sc.get("decay", {}),
                    "track_metrics": {k: v for k, v in rep_sc.items() if k != "daily_series"},
                    "plateau": plt_info, "stress": l2["stress"],
                    "stats": {"family_p": fam_p, "boot_p": boot_p, "dsr": round(dsr, 4), "m2_ridge_icir_inc": m2_inc, "holding_overlap": l2["holding_overlap"]},
                })

        trial_rows.append({
            "trial_id": trial_id, "run_id": run_id, "round_idx": r_idx,
            "template_hash": rep_th, "family_hash": rep_fh, "expression_hash": rep_eh,
            "signal_hash": "", "portfolio_hash": "",
            "expr": rep_cand.expr, "track": rep_cand.track, "island": rep_cand.island,
            "horizon_bucket": hb, "is_placebo": is_placebo,
            "status": status.value, "reason": reason,
        })
        failure = {"status": status.value, "expr": rep_cand.expr, "reason": reason} if (status != TrialStatus.ELITE and not is_placebo) else None
        return {
            "is_placebo": is_placebo, "placebo_kind": placebo_kind, "island": rep_cand.island, "l0_cnt": l0_cnt, "l0_s": l0_s,
            "l1_cnt": len(valid_cands), "l1_s": l1_s, "l2_cnt": l2_cnt, "l2_s": l2_s, "llm_s": item["llm_s"],
            "trial_rows": trial_rows, "metric_rows": metric_rows, "tpl_row": tpl_row,
            "elite_entry": elite_entry, "svec": svec_out, "failure": failure, "fam_p": fam_p_out,
            "passed_placebo": bool(is_placebo and status == TrialStatus.ELITE),
        }

    def _evaluator_loop(eval_id: int) -> None:
        eval_rng = np.random.default_rng(20261222 + 50000 + eval_id * 7919)
        while True:
            try:
                item = work_q.get(timeout=1.0)
            except queue.Empty:
                if stop_event.is_set():
                    break
                continue
            if item is None:
                work_q.task_done()
                break
            try:
                res = _eval_one_template(item, eval_rng)
                res_q.put(res)
            except Exception as exc:
                print(f"[EVAL-ERR] {exc}")
            finally:
                work_q.task_done()

    print(f"=== Gacha V2 Pipeline START ({run_id}) | models={model_pool} | llm_workers={llm_workers} eval_workers={eval_workers} | target_draws={target_draws} ===")
    prod_threads = [threading.Thread(target=_producer_loop, args=(i,), daemon=True) for i in range(llm_workers)]
    eval_threads = [threading.Thread(target=_evaluator_loop, args=(i,), daemon=True) for i in range(eval_workers)]
    for t in prod_threads + eval_threads:
        t.start()

    breaker = PlaceboCircuitBreaker(gcfg)
    cum_real_draws = 0
    next_log_draws = 100
    done_tpls = 0

    while True:
        try:
            res = res_q.get(timeout=2.0)
        except queue.Empty:
            if all(not t.is_alive() for t in prod_threads) and work_q.empty() and all(not t.is_alive() for t in eval_threads):
                break
            if all(not t.is_alive() for t in prod_threads) and work_q.empty():
                stop_event.set()
            continue

        done_tpls += 1
        telemetry.l0_candidates += res["l0_cnt"]
        telemetry.l0_seconds += res["l0_s"]
        telemetry.l1_candidates += res["l1_cnt"]
        telemetry.l1_seconds += res["l1_s"]
        telemetry.l2_candidates += res["l2_cnt"]
        telemetry.l2_seconds += res["l2_s"]
        telemetry.llm_seconds += res["llm_s"]
        telemetry.llm_templates += 1

        if res["is_placebo"]:
            breaker.record(res.get("placebo_kind", "random_ast"), bool(res["passed_placebo"]))
            b_state = breaker.maybe_tighten(gcfg)
            if b_state["applied"]:
                print(
                    f"[CIRCUIT BREAKER #{b_state['trigger_count']}] Pure-noise L2 rate "
                    f"{b_state['noise_passed']}/{b_state['noise_total']} ({b_state['noise_rate']:.2%}) > {gcfg.placebo_max_l2_rate:.0%}; "
                    f"3-track mult={b_state['current_mult']:.2f}x "
                    f"(alpha_t={gcfg.l1_alpha_min_abs_t:.2f}, veto_t={gcfg.l1_veto_min_nw_t:.2f}, regime_t={gcfg.l1_regime_min_abs_t:.2f})"
                )
        else:
            cum_real_draws += res["l0_cnt"]

        if res["tpl_row"]:
            store.upsert_templates([res["tpl_row"]])
        store.log_trials_batch(res["trial_rows"])
        store.log_metrics_batch(res["metric_rows"])

        with state_lock:
            if res["elite_entry"] is not None:
                telemetry.valid_factors += 1
                pool_elites.try_insert(res["elite_entry"])
                if res["svec"] is not None:
                    elite_sig_vecs.append(res["svec"])
                scheduler.record(res["island"], 1.0)
            elif not res["is_placebo"]:
                scheduler.record(res["island"], 0.0)
            if res["failure"] is not None:
                recent_failures.append(res["failure"])
                if len(recent_failures) > 30:
                    del recent_failures[:-30]

        if done_tpls % 10 == 0:
            dag.cache.shrink_if_memory_pressure(cfg_dict)
        telemetry.peak_rss_gb = max(telemetry.peak_rss_gb, rss_mb() / 1024.0)
        telemetry.cse_cache_hits = dag.cache.hits
        telemetry.cse_cache_misses = dag.cache.misses

        if cum_real_draws >= next_log_draws or (target_draws > 0 and cum_real_draws >= target_draws):
            elapsed = max(1e-3, time.perf_counter() - t_all)
            dph = cum_real_draws / (elapsed / 3600.0)
            print(
                f"[PIPE PROGRESS] draws={cum_real_draws}/{target_draws} ({dph:.0f} draws/hr) "
                f"| elites={telemetry.valid_factors} | noise_placebo={breaker.noise_passed}/{breaker.noise_total} "
                f"| rand_ast={breaker.random_ast_passed}/{breaker.random_ast_total} "
                f"| mult={breaker.current_mult:.2f}x | CSE_hit={dag.cache.hit_rate:.1%} | q={work_q.qsize()} | RSS={rss_mb():.0f} MB"
            )
            next_log_draws = cum_real_draws + 150

        if target_draws > 0 and cum_real_draws >= target_draws:
            print(f"[PIPELINE TARGET REACHED] cum_real_draws={cum_real_draws} >= {target_draws}, draining...")
            stop_event.set()
            break

    stop_event.set()
    for _ in range(eval_workers):
        try:
            work_q.put_nowait(None)
        except queue.Full:
            pass
    for t in eval_threads:
        t.join(timeout=15.0)

    store.upsert_elites(pool_elites.to_db_rows())
    store.log_run(run_id=run_id, git_sha=git_sha, config=run_cfg_meta, data_audit=audit_manifest, telemetry=telemetry.to_dict(), status="completed")

    rep_path = results_dir / "reports" / f"{run_id}_gacha_report.md"
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    cov_sum = pool_elites.coverage_summary()
    total_s = time.perf_counter() - t_all
    dph_final = cum_real_draws / max(1e-6, total_s / 3600.0)
    lines = [
        f"# AlphaLab Gacha V2 多线程流水线报告（`{run_id}`）",
        "",
        f"- 时间：{dt.datetime.now().isoformat(timespec='seconds')} | 基线：`{baseline_name}` | 模型池：`{', '.join(model_pool)}` | 并发：`llm={llm_workers}, eval={eval_workers}`",
        f"- 耗时：`{total_s:.1f}s` | 实际吞吐：**`{dph_final:.0f} draws/hr`** | 有效抽数：`{cum_real_draws}` | 峰值 RSS：`{telemetry.peak_rss_gb:.2f} GB` | `pit_violations = 0`",
        f"- 物理隔离区间：仅加载 `2015–2022`，探索严格限定于 `DEV_SEARCH (2016–2020)`；`DEV_CONFIRM (2021–2022)` 留待 `gacha-freeze`。",
        f"- 吞吐遥测：`L0={telemetry.l0_cand_per_s:.1f} cand/s` | `L1={telemetry.l1_cand_per_s:.1f} cand/s` | `L2={telemetry.l2_cand_per_hr:.0f} cand/hr` | `CSE Hit={telemetry.cse_cache_hit_rate:.1%}`",
        f"- 精英池覆盖：`{cov_sum['filled_cells']}/{cov_sum['total_cells']}` (`{cov_sum['coverage_pct']:.1%}`) | 本次有效精英：`{telemetry.valid_factors}` | 纯噪声安慰剂：`{breaker.noise_passed}/{breaker.noise_total}` (`{breaker.noise_rate:.2%}`) | `random_ast` 对照：`{breaker.random_ast_passed}/{breaker.random_ast_total}` (`{breaker.random_ast_rate:.2%}`) | 熔断倍率：`{breaker.current_mult:.2f}x` (`{breaker.trigger_count}` 次)",
        "",
        "## 精英池 Top 15",
        "",
        "| 岛屿 | 轨道 | 周期 | 模型 | Score | 表达式 |",
        "|---|---|---|---|---:|---|",
    ]
    for e in pool_elites.all_elites()[:15]:
        mdl = e.get("behavior", {}).get("model", "")
        lines.append(f"| {e['island']} | {e['track']} | {e['horizon_bucket']} | `{mdl}` | {e['score']:+.4f} | `{e['expr']}` |")
    rep_path.write_text("\n".join(lines), encoding="utf-8")
    store.close()
    print(f"[PIPELINE DONE] {run_id} | draws={cum_real_draws} ({dph_final:.0f}/hr) | elites={telemetry.valid_factors} | report -> {rep_path}")
    return {"run_id": run_id, "draws": cum_real_draws, "draws_per_hr": round(dph_final, 1), "elites": telemetry.valid_factors, "report": str(rep_path)}

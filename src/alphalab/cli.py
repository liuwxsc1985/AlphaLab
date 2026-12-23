"""AlphaLab CLI entry point."""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from alphalab.config import (
    REPO_ROOT,
    check_disk_guard,
    configure_runtime_env,
    load_costs_config,
    load_research_config,
)


def _clean_float(v: Any) -> float:
    try:
        fv = float(v)
        return fv if math.isfinite(fv) else float("nan")
    except Exception:
        return float("nan")


def _fmt(v: Any, digits: int = 4, pct: bool = False) -> str:
    fv = _clean_float(v)
    if not math.isfinite(fv):
        return "—"
    return f"{fv * 100:.{digits}f}%" if pct else f"{fv:.{digits}f}"


def _eval_portfolio_slice(
    panel: Any,
    sig: np.ndarray,
    uni: np.ndarray,
    sl_slice: slice,
    cost_sched: CostSchedule,
    cfg: dict[str, Any],
    *,
    buffer_out_rank: int | None = None,
    rebalance_every: int = 1,
    st_stress_buy_pct: float | None = None,
    delist_haircut: float = 1.0,
) -> dict[str, Any]:
    from alphalab.portfolio import simulate_long_only
    p_cfg = cfg["portfolio"]
    return simulate_long_only(
        dates=panel.dates[sl_slice],
        date_ints=panel.date_ints[sl_slice],
        signal=sig[sl_slice],
        universe_mask=uni[sl_slice],
        exec_open_adj=panel.fields["$open"][sl_slice],
        exec_open_raw=panel.raw_open[sl_slice],
        up_limit=panel.up_limit[sl_slice],
        down_limit=panel.down_limit[sl_slice],
        is_suspended=panel.is_suspended[sl_slice],
        factor=panel.fields["factor"][sl_slice],
        limit_anomaly=panel.limit_anomaly[sl_slice],
        cost_schedule=cost_sched,
        exec_mode="open",
        initial_cash=float(p_cfg["initial_cash"]),
        top_n=int(p_cfg["top_n"]),
        buffer_out_rank=buffer_out_rank,
        lot_size=int(p_cfg["lot_size"]),
        rebalance_every=rebalance_every,
        delist_haircut=delist_haircut,
        st_stress_buy_pct=st_stress_buy_pct,
        boards=panel.boards,
    )


_WORKER_CTX: dict[str, Any] = {}


def _should_use_fork_pool() -> bool:
    """Use fork Pool on POSIX; Windows has no fork, so use threads sharing _WORKER_CTX."""
    return sys.platform != "win32" and "fork" in mp.get_all_start_methods()


def _eval_m_worker(rec: dict[str, Any]) -> tuple[dict[str, Any], list[tuple[str, str, str, int, str, dict[str, Any]]]]:
    """Compute M-zone metrics for one factor in a forked worker (CoW shares MarketPanel)."""
    ctx = _WORKER_CTX
    panel = ctx["panel"]
    uni_u1 = ctx["uni_u1"]
    uni_u2 = ctx["uni_u2"]
    labels = ctx["labels"]
    horizons = ctx["horizons"]
    m_slice = ctx["m_slice"]
    sl_m_end = ctx["sl_m_end"]
    run_id = ctx["run_id"]

    from alphalab.evaluate import daily_ic_series, daily_quantile_returns, quantile_monotonicity, summarize_ic
    from alphalab.expr import compile_expr, evaluate_expr
    fid = rec["id"]
    ce = compile_expr(rec["expr"])
    f_mat = evaluate_expr(ce, panel.fields, compat=False)

    ic_m_by_h: dict[int, dict[str, Any]] = {}
    reg_metrics: list[tuple[str, str, str, int, str, dict[str, Any]]] = []
    for h in horizons:
        yh, end_idx = labels[h]
        purged_t = (end_idx[m_slice] >= 0) & (end_idx[m_slice] < sl_m_end)
        mask_mh = uni_u1[m_slice] & purged_t[:, None]
        ic_s, ric_s, cov_s = daily_ic_series(f_mat[m_slice], yh[m_slice], mask_mh)
        stats = summarize_ic(ic_s, ric_s, cov_s, panel.dates[m_slice])
        ic_m_by_h[h] = stats
        reg_metrics.append((run_id, fid, "M", h, "U1", {k: v for k, v in stats.items() if k != "yearly_rank_ic"}))

    y1, end1 = labels[1]
    purged_m1 = (end1[m_slice] >= 0) & (end1[m_slice] < sl_m_end)
    ic_u2, ric_u2, cov_u2 = daily_ic_series(f_mat[m_slice], y1[m_slice], uni_u2[m_slice] & purged_m1[:, None])
    stats_u2 = summarize_ic(ic_u2, ric_u2, cov_u2, panel.dates[m_slice])
    reg_metrics.append((run_id, fid, "M", 1, "U2", {k: v for k, v in stats_u2.items() if k != "yearly_rank_ic"}))

    s1 = ic_m_by_h[1]
    sign = 1 if (math.isfinite(s1["rank_ic_mean"]) and s1["rank_ic_mean"] >= 0) else -1
    f_dir = f_mat * sign

    g_rets, b_rets = daily_quantile_returns(f_dir[m_slice], y1[m_slice], uni_u1[m_slice] & purged_m1[:, None], n_groups=10)
    if np.isfinite(g_rets).any():
        with np.errstate(invalid="ignore"):
            g_means = np.nanmean(g_rets, axis=0)
        mono = quantile_monotonicity(g_means)
        ex_g1 = g_rets[:, -1] - b_rets
        top_ex_gross_h1 = float(np.nanmean(ex_g1) * 252.0) if np.isfinite(ex_g1).any() else float("nan")
    else:
        mono = float("nan")
        top_ex_gross_h1 = float("nan")

    y5, end5 = labels[5]
    purged_m5 = (end5[m_slice] >= 0) & (end5[m_slice] < sl_m_end)
    g5, b5 = daily_quantile_returns(f_dir[m_slice], y5[m_slice], uni_u1[m_slice] & purged_m5[:, None], n_groups=10)
    ex_g5 = g5[:, -1] - b5
    top_ex_gross_h5 = float(np.nanmean(ex_g5) * (252.0 / 5.0)) if np.isfinite(ex_g5).any() else float("nan")

    row = {
        "id": fid,
        "name": rec["name"],
        "expr": rec["expr"],
        "lookback": rec["lookback"],
        "price_level_warning": rec["price_level_warning"],
        "sign": sign,
        "m_cov": s1["coverage"],
        "m_ic_h1": s1["ic_mean"],
        "m_ric_h1": s1["rank_ic_mean"],
        "m_nwt_h1": s1["rank_ic_nw_t"],
        "m_p_h1": s1["rank_ic_p"],
        "m_icir_ann_h1": s1["icir_ann"],
        "m_pos_ratio_h1": s1["pos_ratio"],
        "m_same_yr_h1": s1["same_sign_year_ratio"],
        "m_ric_h5": ic_m_by_h[5]["rank_ic_mean"],
        "m_nwt_h5": ic_m_by_h[5]["rank_ic_nw_t"],
        "m_ric_h20": ic_m_by_h[20]["rank_ic_mean"],
        "m_nwt_h20": ic_m_by_h[20]["rank_ic_nw_t"],
        "m_ric_u2_h1": stats_u2["rank_ic_mean"],
        "m_nwt_u2_h1": stats_u2["rank_ic_nw_t"],
        "m_mono_h1": mono,
        "m_top10_ex_gross_h1": top_ex_gross_h1,
        "m_top10_ex_gross_h5": top_ex_gross_h5,
    }
    return row, reg_metrics


def run_factor_audit(args: argparse.Namespace) -> None:
    """Run V0.1 full 219-factor audit: M-select -> freeze -> one-shot P-reveal (split 2010-13 / 2014-15)."""
    import polars as pl
    from alphalab.data import build_universe_mask, load_market_panel, make_forward_labels
    from alphalab.evaluate import bh_fdr, cluster_factors_by_corr, daily_ic_series, daily_quantile_returns, quantile_monotonicity, summarize_ic
    from alphalab.expr import compile_expr, evaluate_expr
    from alphalab.portfolio import CostSchedule
    from alphalab.registry import Registry, get_git_sha
    from alphalab.split import resolve_slice
    t0 = time.perf_counter()
    cfg = load_research_config()
    cost_cfg = load_costs_config()
    configure_runtime_env(cfg)
    disk = check_disk_guard(cfg, require_write_gb=0.5)

    factors_path = Path(cfg["paths"]["factors_dir"]) / "imported" / "quantaalpha_219.json"
    if not factors_path.exists():
        raise FileNotFoundError(f"Imported factors missing: {factors_path}. Run tools/import_factors.py first.")
    f_payload = json.loads(factors_path.read_text(encoding="utf-8"))
    all_recs = f_payload["factors"]
    ok_recs = [r for r in all_recs if r["status"] == "ok"]
    if args.limit:
        ok_recs = ok_recs[: args.limit]

    run_id = args.run_id or f"v01_audit_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    results_dir = Path(cfg["paths"]["results_dir"])
    run_dir = results_dir / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    report_path = results_dir / "reports" / f"{run_id}_219_audit.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    reg = Registry(results_dir / "registry.sqlite")
    git_sha = get_git_sha(REPO_ROOT)

    reg.upsert_factors(all_recs)
    print(f"[{run_id}] Loading MarketPanel ({cfg['data']['load_start']}..{cfg['data']['load_end']})...")
    panel = load_market_panel(cfg)
    print(f"  panel shape={panel.shape}, disk={disk}")

    # Build strictly causal universes
    u_cfg = cfg["universe"]
    uni_u1 = build_universe_mask(
        panel,
        mode="U1",
        min_list_days=int(u_cfg["min_list_days"]),
        min_amount_pct=float(u_cfg["min_amount_pct_u1"]),
    )
    uni_u2 = build_universe_mask(
        panel,
        mode="U2",
        min_list_days=int(u_cfg["min_list_days"]),
        u2_top_n=int(u_cfg["u2_top_n"]),
    )

    # Resolve splits (strict left-closed right-open, label-maturity purged)
    sp = cfg["splits"]
    sl_m = resolve_slice(panel, "M", sp["m_start"], sp["m_end"])
    sl_p = resolve_slice(panel, "P", sp["p_start"], sp["p_end"])
    sl_p1 = resolve_slice(panel, "P_early", sp["p_early_start"], sp["p_early_end"])
    sl_p2 = resolve_slice(panel, "P_late", sp["p_late_start"], sp["p_late_end"])
    m_slice = slice(sl_m.start_idx, sl_m.end_idx)
    p_slice = slice(sl_p.start_idx, sl_p.end_idx)
    p1_slice = slice(sl_p1.start_idx, sl_p1.end_idx)
    p2_slice = slice(sl_p2.start_idx, sl_p2.end_idx)

    horizons = [int(h) for h in cfg["screening"]["horizons"]]
    labels: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for h in horizons:
        yh, _, end_idx = make_forward_labels(panel, horizon=h)
        labels[h] = (yh, end_idx)

    cost_base = CostSchedule.from_config(cost_cfg, slippage_bps=float(cost_cfg["slippage"]["base_bps"]))
    cost_stress10 = CostSchedule.from_config(cost_cfg, slippage_bps=10.0)
    cost_stress20 = CostSchedule.from_config(cost_cfg, slippage_bps=20.0)
    top_n = int(cfg["portfolio"]["top_n"])
    buf_out = int(cfg["portfolio"]["buffer_out_rank"])

    # --- Phase 1: Evaluate ALL ok factors strictly in M zone (U1 & U2, H=1/5/20) ---
    workers = max(1, int(getattr(args, "workers", 1)))
    print(f"Phase 1: Evaluating {len(ok_recs)} factors in M zone ({sp['m_start']}..{sp['m_end']}) with workers={workers}...")
    m_rows: list[dict[str, Any]] = []
    compiled_map: dict[str, Any] = {r["id"]: compile_expr(r["expr"]) for r in ok_recs}
    reg_metrics: list[tuple[str, str, str, int, str, dict[str, Any]]] = []

    _WORKER_CTX.clear()
    _WORKER_CTX.update(
        {
            "panel": panel,
            "uni_u1": uni_u1,
            "uni_u2": uni_u2,
            "labels": labels,
            "horizons": horizons,
            "m_slice": m_slice,
            "sl_m_end": sl_m.end_idx,
            "run_id": run_id,
        }
    )

    if workers > 1 and len(ok_recs) > 1:
        n_workers = min(workers, len(ok_recs))
        if _should_use_fork_pool():
            ctx = mp.get_context("fork")
            with ctx.Pool(processes=n_workers) as pool:
                for idx, (row, rm) in enumerate(pool.imap_unordered(_eval_m_worker, ok_recs, chunksize=1)):
                    m_rows.append(row)
                    reg_metrics.extend(rm)
                    if (idx + 1) % 20 == 0 or (idx + 1) == len(ok_recs):
                        print(f"  M-zone evaluated {idx+1}/{len(ok_recs)} ({time.perf_counter()-t0:.1f}s)", flush=True)
        else:
            with cf.ThreadPoolExecutor(max_workers=n_workers) as pool:
                futures = [pool.submit(_eval_m_worker, rec) for rec in ok_recs]
                for idx, fut in enumerate(cf.as_completed(futures)):
                    row, rm = fut.result()
                    m_rows.append(row)
                    reg_metrics.extend(rm)
                    if (idx + 1) % 20 == 0 or (idx + 1) == len(ok_recs):
                        print(f"  M-zone evaluated {idx+1}/{len(ok_recs)} ({time.perf_counter()-t0:.1f}s)", flush=True)
    else:
        for idx, rec in enumerate(ok_recs):
            row, rm = _eval_m_worker(rec)
            m_rows.append(row)
            reg_metrics.extend(rm)
            if (idx + 1) % 25 == 0 or (idx + 1) == len(ok_recs):
                print(f"  M-zone evaluated {idx+1}/{len(ok_recs)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # BH-FDR across all tested factors in M (H=1)
    pvals = np.array([r["m_p_h1"] for r in m_rows], dtype=np.float64)
    qvals = bh_fdr(pvals)
    for r, q in zip(m_rows, qvals):
        r["m_fdr_q_h1"] = float(q)
    # Checkpoint Phase 1 results immediately (never lose M-zone scan work)
    pl.DataFrame(m_rows).write_parquet(run_dir / "m_zone_factors.parquet", compression="zstd")

    # Pre-registered M-zone IC/consistency candidate filter (before portfolio simulation!)
    sc = cfg["screening"]
    min_t = float(sc["min_abs_nwt"])
    max_q = float(sc["max_fdr_q"])
    min_yr = float(sc["min_same_sign_year_ratio"])
    clust_thr = float(sc["cluster_corr_threshold"])

    # Candidate gate: |NW-t| >= 3, FDR q < 0.05, same-sign year >= 60%, and gross top excess > 0
    ic_cands = [
        r for r in m_rows
        if math.isfinite(r["m_nwt_h1"])
        and abs(r["m_nwt_h1"]) >= min_t
        and math.isfinite(r["m_fdr_q_h1"])
        and r["m_fdr_q_h1"] < max_q
        and math.isfinite(r["m_same_yr_h1"])
        and r["m_same_yr_h1"] >= min_yr
        and math.isfinite(r["m_top10_ex_gross_h1"])
        and r["m_top10_ex_gross_h1"] > 0
    ]
    print(f"  M-zone IC/FDR/consistency gate passed: {len(ic_cands)} / {len(m_rows)}")

    # Compute M-zone long-only net portfolio excess (base 5bp + buffered & H=5 weekly对照) ONLY for IC candidates
    # (keeps runtime fast & faithful to screening rule!)
    cand_net_pass: list[dict[str, Any]] = []
    cand_vecs_for_cluster: list[np.ndarray] = []
    for i, r in enumerate(ic_cands):
        fid = r["id"]
        f_dir = evaluate_expr(compiled_map[fid], panel.fields, compat=False) * r["sign"]
        bt_h1 = _eval_portfolio_slice(panel, f_dir, uni_u1, m_slice, cost_base, cfg, buffer_out_rank=None, rebalance_every=1)
        bt_buf = _eval_portfolio_slice(panel, f_dir, uni_u1, m_slice, cost_base, cfg, buffer_out_rank=buf_out, rebalance_every=1)
        bt_w = _eval_portfolio_slice(panel, f_dir, uni_u1, m_slice, cost_base, cfg, buffer_out_rank=buf_out, rebalance_every=5)
        r["m_bt_h1_ann_ex"] = bt_h1["metrics"]["ann_excess"]
        r["m_bt_h1_to"] = bt_h1["metrics"]["avg_daily_turnover"]
        r["m_bt_buf_ann_ex"] = bt_buf["metrics"]["ann_excess"]
        r["m_bt_buf_to"] = bt_buf["metrics"]["avg_daily_turnover"]
        r["m_bt_w5_ann_ex"] = bt_w["metrics"]["ann_excess"]
        r["m_bt_w5_to"] = bt_w["metrics"]["avg_daily_turnover"]
        r["m_bt_buf_unfill_b"] = bt_buf["metrics"]["unfill_buy_rate"]
        r["m_bt_buf_unfill_s"] = bt_buf["metrics"]["unfill_sell_rate"]
        # Pass net rule if ANY of pure H=1 OR buffered OR weekly-rebalanced beats benchmark net of 1x cost
        r["m_net_pass_h1"] = bool(math.isfinite(r["m_bt_h1_ann_ex"]) and r["m_bt_h1_ann_ex"] > 0)
        r["m_net_pass_buf_or_w5"] = bool(
            (math.isfinite(r["m_bt_buf_ann_ex"]) and r["m_bt_buf_ann_ex"] > 0)
            or (math.isfinite(r["m_bt_w5_ann_ex"]) and r["m_bt_w5_ann_ex"] > 0)
        )
        if r["m_net_pass_h1"] or r["m_net_pass_buf_or_w5"]:
            cand_net_pass.append(r)
            # Sample every 5th day in M for fast factor-value correlation clustering (no huge matrix)
            sample_m = f_dir[m_slice][::5]
            cand_vecs_for_cluster.append(np.nan_to_num(sample_m.ravel(), nan=0.0).astype(np.float32))
        del f_dir
        if (i + 1) % 20 == 0 or (i + 1) == len(ic_cands):
            print(f"  M-zone net portfolio checked {i+1}/{len(ic_cands)} ({time.perf_counter()-t0:.1f}s)")

    print(f"  M-zone net-excess pass (H=1 or buf/W5): {len(cand_net_pass)} / {len(ic_cands)}")

    # Cluster surviving M candidates by factor correlation |rho| > 0.70 (using sampled cross-sectional values!)
    # If >100 candidates, compute correlation on RankIC daily series? Even better: compute exact corr of standardized daily RankIC + sampled factor matrix
    # Using daily RankIC series correlation for initial safety? No, spec says factor corr |rho|>0.7. We'll use sampled (every 10th day, <=250 cols) float64 corr!
    reps_ids: list[str] = []
    directions: dict[str, int] = {}
    if cand_net_pass:
        K = len(cand_net_pass)
        # Re-use daily RankIC vectors in M? Better: compute exact factor-return-free daily-sampled cross-sectional rank corr
        step_t = max(1, (sl_m.end_idx - sl_m.start_idx) // 60)
        step_n = max(1, panel.N // 250)
        X_sub = []
        for r in cand_net_pass:
            fm = evaluate_expr(compiled_map[r["id"]], panel.fields, compat=False) * r["sign"]
            sub = fm[m_slice][::step_t, ::step_n].ravel().astype(np.float64)
            sub = np.where(np.isfinite(sub), sub, np.nan)
            mu = np.nanmean(sub)
            sd = np.nanstd(sub)
            sub = np.nan_to_num((sub - mu) / sd if (sd and sd > 0) else np.zeros_like(sub), nan=0.0)
            X_sub.append(sub)
            del fm
        Xm = np.vstack(X_sub)
        corr_mat = np.corrcoef(Xm)
        scores = np.array([r["m_nwt_h1"] for r in cand_net_pass], dtype=np.float64)
        cids, rep_idxs = cluster_factors_by_corr(corr_mat, scores, threshold=clust_thr)
        for r, cid in zip(cand_net_pass, cids):
            r["m_cluster_id"] = int(cid)
        for ri in rep_idxs:
            rr = cand_net_pass[ri]
            reps_ids.append(rr["id"])
            directions[rr["id"]] = int(rr["sign"])

    # --- Phase 2: FREEZE selection & rules BEFORE touching P zone ---
    freeze_id = f"{run_id}_freeze"
    freeze_rules = {
        "min_abs_nwt": min_t,
        "max_fdr_q": max_q,
        "min_same_sign_year_ratio": min_yr,
        "cluster_corr_threshold": clust_thr,
        "m_range": [sp["m_start"], sp["m_end"]],
        "p_range": [sp["p_start"], sp["p_end"]],
        "universe": "U1_relative_liq_p20",
        "net_gate": "H=1 or buffered(50/75) or W5 > 0 at 5bp/side",
    }
    reg.save_freeze(freeze_id, dt.datetime.now().isoformat(timespec="seconds"), git_sha, freeze_rules, reps_ids, directions)
    print(f"Phase 2: FROZEN {len(reps_ids)} cluster-representative factors (freeze_id={freeze_id}).")

    # --- Phase 3: ONE-SHOT reveal of P zone (split P_early 2010-2013 and P_late 2014-2015!) ---
    print(f"Phase 3: One-shot P-zone reveal ({sp['p_start']}..{sp['p_end']}) for {len(reps_ids)} frozen factors...")
    row_by_id = {r["id"]: r for r in m_rows}
    p_min_t = float(sc["p_min_nwt"])
    p_results: list[dict[str, Any]] = []
    survivors_ic: list[dict[str, Any]] = []

    for fid in reps_ids:
        r = row_by_id[fid]
        d_sign = directions[fid]
        f_dir = evaluate_expr(compiled_map[fid], panel.fields, compat=False) * d_sign

        # P full, P_early (2010-2013), P_late (2014-2015) — strictly label_end_idx < split_end
        p_stats_map = {}
        for s_name, s_obj, s_sl in [("P", sl_p, p_slice), ("P_early", sl_p1, p1_slice), ("P_late", sl_p2, p2_slice)]:
            y1, end1 = labels[1]
            purged = (end1[s_sl] >= 0) & (end1[s_sl] < s_obj.end_idx)
            ic_s, ric_s, cov_s = daily_ic_series(f_dir[s_sl], y1[s_sl], uni_u1[s_sl] & purged[:, None])
            st = summarize_ic(ic_s, ric_s, cov_s, panel.dates[s_sl])
            p_stats_map[s_name] = st
            reg_metrics.append((run_id, fid, s_name, 1, "U1", {k: v for k, v in st.items() if k != "yearly_rank_ic"}))

        # U2 in P
        y1, end1 = labels[1]
        purged_p = (end1[p_slice] >= 0) & (end1[p_slice] < sl_p.end_idx)
        ic_pu2, ric_pu2, cov_pu2 = daily_ic_series(f_dir[p_slice], y1[p_slice], uni_u2[p_slice] & purged_p[:, None])
        st_pu2 = summarize_ic(ic_pu2, ric_pu2, cov_pu2, panel.dates[p_slice])

        # Portfolio in P (base 5bp buffered, W5, and 10bp stress)
        bt_p_buf = _eval_portfolio_slice(panel, f_dir, uni_u1, p_slice, cost_base, cfg, buffer_out_rank=buf_out, rebalance_every=1)
        bt_p_w5 = _eval_portfolio_slice(panel, f_dir, uni_u1, p_slice, cost_base, cfg, buffer_out_rank=buf_out, rebalance_every=5)
        bt_p_s10 = _eval_portfolio_slice(panel, f_dir, uni_u1, p_slice, cost_stress10, cfg, buffer_out_rank=buf_out, rebalance_every=5)

        st_p = p_stats_map["P"]
        st_p1 = p_stats_map["P_early"]
        st_p2 = p_stats_map["P_late"]
        ic_survived = bool(
            math.isfinite(st_p["rank_ic_mean"])
            and st_p["rank_ic_mean"] > 0  # f_dir is already signed positive in M!
            and math.isfinite(st_p["rank_ic_nw_t"])
            and st_p["rank_ic_nw_t"] >= p_min_t
        )
        net_survived = bool(
            (math.isfinite(bt_p_buf["metrics"]["ann_excess"]) and bt_p_buf["metrics"]["ann_excess"] > 0)
            or (math.isfinite(bt_p_w5["metrics"]["ann_excess"]) and bt_p_w5["metrics"]["ann_excess"] > 0)
        )
        res = {
            "id": fid,
            "name": r["name"],
            "expr": r["expr"],
            "sign": d_sign,
            "cluster_id": r.get("m_cluster_id"),
            "price_level_warning": r["price_level_warning"],
            "m_ric_h1": r["m_ric_h1"] * d_sign,
            "m_nwt_h1": r["m_nwt_h1"] * d_sign,
            "m_bt_buf_ann_ex": r.get("m_bt_buf_ann_ex", float("nan")),
            "m_bt_w5_ann_ex": r.get("m_bt_w5_ann_ex", float("nan")),
            "p_ric_h1": st_p["rank_ic_mean"],
            "p_nwt_h1": st_p["rank_ic_nw_t"],
            "p1_ric_h1": st_p1["rank_ic_mean"],
            "p1_nwt_h1": st_p1["rank_ic_nw_t"],
            "p2_ric_h1": st_p2["rank_ic_mean"],
            "p2_nwt_h1": st_p2["rank_ic_nw_t"],
            "p_u2_ric_h1": st_pu2["rank_ic_mean"],
            "p_u2_nwt_h1": st_pu2["rank_ic_nw_t"],
            "p_bt_buf_ann_ex": bt_p_buf["metrics"]["ann_excess"],
            "p_bt_w5_ann_ex": bt_p_w5["metrics"]["ann_excess"],
            "p_bt_w5_s10_ann_ex": bt_p_s10["metrics"]["ann_excess"],
            "p_bt_w5_to": bt_p_w5["metrics"]["avg_daily_turnover"],
            "ic_survived": ic_survived,
            "net_survived": net_survived,
            "full_survived": ic_survived and net_survived,
        }
        p_results.append(res)
        if ic_survived:
            survivors_ic.append(res)
        del f_dir

    # Persist summaries & Parquet
    reg.log_metrics_batch(reg_metrics)
    pl.DataFrame(m_rows).write_parquet(run_dir / "m_zone_factors.parquet", compression="zstd")
    if p_results:
        pl.DataFrame(p_results).write_parquet(run_dir / "p_zone_reveal.parquet", compression="zstd")

    elapsed = time.perf_counter() - t0
    reg.log_run(
        run_id,
        dt.datetime.now().isoformat(timespec="seconds"),
        git_sha,
        "V0.1_audit",
        {"n_factors": len(ok_recs), "n_frozen": len(reps_ids), "rules": freeze_rules},
        duration_s=elapsed,
        notes="V0.1 full audit with real vendor stk_limit and P_early/P_late split",
    )
    reg.close()

    # Write Markdown Report
    n_full_surv = sum(1 for x in p_results if x["full_survived"])
    n_ic_surv = sum(1 for x in p_results if x["ic_survived"])
    top_m = sorted(m_rows, key=lambda x: abs(x["m_nwt_h1"]) if math.isfinite(x["m_nwt_h1"]) else 0.0, reverse=True)[:20]

    lines = [
        f"# 219 因子体检报告（`{run_id}`）",
        "",
        f"- 运行时间：{dt.datetime.now().isoformat(timespec='seconds')} | 耗时：{elapsed:.1f}s | git sha：`{git_sha}`",
        f"- 行情底座：`{cfg['paths']['data_root']}`（**已融合 Tushare `stk_limit` 真实涨跌停与 `daily_basic` 股本/市值**）",
        f"- 可交易性说明：本报告已使用供应商真实 `stk_limit` 涨跌停价（含主板 5% 档），**但完整历史 ST 标签仍未单独补齐，实盘级可交易性结论暂标注“暂定”**。",
        f"- 样本切分：预热 `{sp['warmup_start']}~{sp['warmup_end']}` | M 区（挖掘污染/筛选）`{sp['m_start']}~{sp['m_end']}` | P 区（前样本盲区）`{sp['p_start']}~{sp['p_end']}`（分列 `P_early 2010–2013` / `P_late 2014–2015`）",
        f"- 股票池：`U1`（沪深非 BJ，上市≥120 交易日，20 日均成交额剔除截面后 20% 相对流动性分位）；对照 `U2`（成交额前 1,000）",
        "",
        "## 1. 漏斗统计",
        "",
        f"- 原始导入：{f_payload['total']} 条（去重 {f_payload['unique_exprs']} 条）",
        f"- 状态分布：`{f_payload['status_counts']}`",
        f"- 价格绝对水平告警：{f_payload['price_level_warnings']} 条",
        f"- 本次评估可运行因子：{len(ok_recs)} 条",
        f"- M 区过 `|NW-t|≥{min_t}` & `FDR q<{max_q}` & `同号年份≥{min_yr:.0%}` & `毛超额>0`：{len(ic_cands)} 条",
        f"- M 区扣费后净超额>0（H=1裸跑 或 50/75缓冲 或 W5周调）：{len(cand_net_pass)} 条",
        f"- 相关性聚类（`|ρ|>{clust_thr}`）后冻结代表因子：**{len(reps_ids)} 条**",
        f"- 一次性揭封 P 区：IC 存活（同号且 `NW-t≥{p_min_t}`）= **{n_ic_surv}** 条；IC + 扣费净超额双存活 = **{n_full_surv}** 条",
        "",
        "## 2. 冻结代表因子：P 区一次性揭封结果（含 2010–2013 vs 2014–2015 分列）",
        "",
        "| ID | 名称 | 方向 | M RankIC(NW-t) | P RankIC(NW-t) | P_early 10–13 | P_late 14–15 | P U2 RankIC | M W5净超额 | P 缓冲净超额 | P W5净超额 | P W5(10bp) | 结论 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for x in sorted(p_results, key=lambda r: r["p_nwt_h1"] if math.isfinite(r["p_nwt_h1"]) else -999, reverse=True):
        tag = "✅ 双存活" if x["full_survived"] else ("🟡 仅IC存活" if x["ic_survived"] else "❌ 未过P")
        warn = "⚠" if x["price_level_warning"] else ""
        lines.append(
            f"| `{x['id'][:8]}` | {x['name'][:26]}{warn} | {'+' if x['sign']>0 else '-'} "
            f"| {_fmt(x['m_ric_h1'])} ({_fmt(x['m_nwt_h1'],1)}) "
            f"| {_fmt(x['p_ric_h1'])} ({_fmt(x['p_nwt_h1'],1)}) "
            f"| {_fmt(x['p1_ric_h1'])} ({_fmt(x['p1_nwt_h1'],1)}) "
            f"| {_fmt(x['p2_ric_h1'])} ({_fmt(x['p2_nwt_h1'],1)}) "
            f"| {_fmt(x['p_u2_ric_h1'])} "
            f"| {_fmt(x['m_bt_w5_ann_ex'],1,True)} "
            f"| {_fmt(x['p_bt_buf_ann_ex'],1,True)} "
            f"| {_fmt(x['p_bt_w5_ann_ex'],1,True)} "
            f"| {_fmt(x['p_bt_w5_s10_ann_ex'],1,True)} "
            f"| {tag} |"
        )
    if not p_results:
        lines.append("| — | （无冻结因子） | — | — | — | — | — | — | — | — | — | — | — |")

    lines.extend(
        [
            "",
            "## 3. M 区 Top 20 因子（按 `|NW-t|` 排序，含 H=1/5/20 衰减与 U2 对照）",
            "",
            "| ID | 名称 | 覆盖率 | H=1 RankIC(t) | FDR q | 同号年份 | H=5 RankIC | H=20 RankIC | U2 RankIC | 单调性 | 毛超额(H=1) | W5净超额 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in top_m:
        warn = "⚠" if r["price_level_warning"] else ""
        lines.append(
            f"| `{r['id'][:8]}` | {r['name'][:26]}{warn} | {_fmt(r['m_cov'],1,True)} "
            f"| {_fmt(r['m_ric_h1'])} ({_fmt(r['m_nwt_h1'],1)}) | {_fmt(r['m_fdr_q_h1'],4)} | {_fmt(r['m_same_yr_h1'],0,True)} "
            f"| {_fmt(r['m_ric_h5'])} | {_fmt(r['m_ric_h20'])} | {_fmt(r['m_ric_u2_h1'])} "
            f"| {_fmt(r['m_mono_h1'],2)} | {_fmt(r['m_top10_ex_gross_h1'],1,True)} | {_fmt(r.get('m_bt_w5_ann_ex'),1,True)} |"
        )

    lines.extend(
        [
            "",
            "## 4. 局限性与提醒",
            "",
            "- **体制差异（Regime Shift）**：`P_early (2010–2013)` 为熊市震荡、散户主导，`P_late (2014–2015)` 为杠杆牛与股灾千股跌停潮（且关联研究面板包含 2014–2015）。因此 P 区未存活不等于因子在当代无效，但在 P 区存活是极强的跨体制稳健证据。",
            "- **交易撮合局限**：日线开盘价未必等于集合竞价可成交价；`U1` 全 A 实盘冲击滑点可能高于基准 5bp/边，请重点关注 `W5(10bp)` 列。",
            "- **ST 与退市**：`stk_limit` 已覆盖真实主板 5% 档，但尚未接入逐日历史 ST 名单；最终组合判决需在 V0.2 补齐后复核。",
            "",
        ]
    )
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"DONE in {elapsed:.1f}s | report -> {report_path}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="alphalab")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_audit = sub.add_parser("audit-219", help="Run V0.1 219-factor audit (M-select -> freeze -> P-reveal)")
    p_audit.add_argument("--run-id", default=None)
    p_audit.add_argument("--limit", type=int, default=None, help="Limit number of factors (smoke test)")
    p_audit.add_argument("--workers", type=int, default=6, help="Forked workers for Phase 1 M-zone scan")

    p_disk = sub.add_parser("disk", help="Check disk guardrails")

    p_run = sub.add_parser("run", help="Run declarative strategy backtest from a TOML spec")
    p_run.add_argument("spec", help="Path to strategy TOML (e.g. configs/strategies/plan1b.toml)")

    p_paper = sub.add_parser("paper", help="Run low-memory paper-trading tracker from a TOML spec")
    p_paper.add_argument("spec", help="Path to strategy TOML (e.g. configs/strategies/plan1b.toml)")
    p_paper.add_argument("--start", default=None, help="Override paper start date YYYY-MM-DD")
    p_paper.add_argument("--cash", type=float, default=None, help="Override initial cash in CNY")
    p_paper.add_argument("--etf-csv", default=None, help="Optional daily ETF returns CSV")

    p_pit = sub.add_parser("pit-build", help="Materialize strict PIT daily financial Parquets via DuckDB ASOF JOIN")
    p_pit.add_argument("--start-year", type=int, default=2009)
    p_pit.add_argument("--end-year", type=int, default=2026)
    p_pit.add_argument("--memory-limit", default="2GB")

    def _add_mine_common_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--split", default="t_search", help="Search split: t_search (2016-2023, default) or m")
        p.add_argument("--start", default=None, help="Optional custom search start YYYY-MM-DD")
        p.add_argument("--end", default=None, help="Optional custom search end YYYY-MM-DD")
        p.add_argument("--horizon", type=int, default=5, help="Primary forward return horizon in trading days (default 5)")
        p.add_argument("--min-nwt", type=float, default=2.5, help="Minimum |NW-t| threshold (default 2.5)")
        p.add_argument("--max-corr", type=float, default=0.70, help="Maximum |corr| with accepted factors (default 0.70)")
        p.add_argument("--workers", type=int, default=4, help="ThreadPool workers sharing read-only panel (default 4)")
        p.add_argument("--v2", action="store_true", help="Attach V2 PIT financial, valuation, moneyflow, margin & northbound fields")

    p_mine = sub.add_parser("mine", help="Run autonomous V1 factor mining loop (OpenCode Go or OpenAI-compatible)")
    _add_mine_common_args(p_mine)
    p_mine.add_argument("--backend", choices=["opencode", "openai"], default="opencode")
    p_mine.add_argument("--model", default="opencode-go/ds41f-1214", help="Model ID (default opencode-go/ds41f-1214)")
    p_mine.add_argument("--rounds", type=int, default=5, help="Number of mining rounds (default 5)")
    p_mine.add_argument("--batch", type=int, default=6, help="Candidate factors requested per round (default 6)")
    p_mine.add_argument("--focus", default="", help="Optional thematic research focus for this run")
    p_mine.add_argument("--timeout", type=int, default=180, help="Per-round LLM call timeout in seconds")
    p_mine.add_argument("--base-url", default=None, help="OpenAI-compatible base URL (for --backend openai)")
    p_mine.add_argument("--api-key", default=None, help="OpenAI-compatible API key (for --backend openai)")
    p_mine.add_argument("--run-id", default=None)

    p_mctx = sub.add_parser("mine-context", help="Export compact mining brief for Gemini / collaborative generation")
    _add_mine_common_args(p_mctx)
    p_mctx.add_argument("--batch", type=int, default=6)
    p_mctx.add_argument("--focus", default="")
    p_mctx.add_argument("--out", default=None, help="Optional file path to write the brief")

    p_meval = sub.add_parser("mine-eval", help="Evaluate a JSON batch of candidate factors through L0/L1/L2 gates")
    p_meval.add_argument("candidates", help="Path to JSON file containing candidate factors")
    _add_mine_common_args(p_meval)
    p_meval.add_argument("--source", default="gemini", help="Source label recorded in registry (default gemini)")
    p_meval.add_argument("--out-json", default=None, help="Optional path to save structured evaluation JSON")
    p_meval.add_argument("--run-id", default=None)

    p_web = sub.add_parser("web", help="Launch AlphaLab lightweight local web management console")
    p_web.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1)")
    p_web.add_argument("--port", type=int, default=8080, help="Bind port (default 8080)")
    p_web.add_argument("--open", action="store_true", dest="open_browser", help="Open browser automatically")

    sub.add_parser(
        "mcp",
        help="Run the zero-dependency AlphaLab MCP stdio server (Codex CLI / WorkBuddy / OpenCode / Cursor / Windsurf / Gemini CLI)",
    )

    # Gacha V2 factor factory subcommands
    sub.add_parser("gacha-selftest", help="Run Gacha V2 6-benchmark regression gate")

    p_grun = sub.add_parser("gacha-run", help="Run Gacha V2 closed-loop factor factory (strictly 2015..2022)")
    p_grun.add_argument("--rounds", type=int, default=10, help="Maximum number of mining rounds (default 10)")
    p_grun.add_argument("--batch", type=int, default=4, help="Templates per round (default 4)")
    p_grun.add_argument("--target-draws", type=int, default=0, help="Stop once non-placebo expanded draws reach target (0=no cap)")
    p_grun.add_argument("--workers", type=int, default=4, help="CPU evaluator threads (default 4)")
    p_grun.add_argument("--llm-workers", type=int, default=2, help="LLM producer threads in pipeline mode (default 2)")
    p_grun.add_argument("--pipeline", action="store_true", help="Use single-process shared-panel multi-thread pipeline")
    p_grun.add_argument("--backend", choices=["seed", "opencode", "openai"], default="opencode")
    p_grun.add_argument("--model", default="opencode-go/deepseek-v4.1-flash")
    p_grun.add_argument("--models", default=None, help="Comma-separated multi-model pool for pipeline mode")
    p_grun.add_argument("--baseline", choices=["R26", "R28"], default="R28")
    p_grun.add_argument("--v2", action="store_true", help="Enable V2 PIT/valuation/flow/margin fields")
    p_grun.add_argument("--ablation-arms", action="store_true", help="Cycle 4 equal-budget ablation arms")
    p_grun.add_argument("--run-id", default=None)
    p_grun.add_argument("--base-url", default=None)
    p_grun.add_argument("--api-key", default=None)
    p_grun.add_argument("--timeout", type=int, default=180)

    sub.add_parser("gacha-status", help="Show Gacha V2 cumulative trials, placebo rate, elites & vault chain status")

    p_gfrz = sub.add_parser("gacha-freeze", help="Run DEV_CONFIRM forward selection + LOO ablation and freeze snapshot")
    p_gfrz.add_argument("--name", required=True, help="Freeze snapshot ID")
    p_gfrz.add_argument("--baseline", choices=["R26", "R28"], default="R28")
    p_gfrz.add_argument("--max-select", type=int, default=10)

    p_grev = sub.add_parser("gacha-reveal", help="Explicitly reveal frozen snapshot on historical OOS with hash-chain audit")
    p_grev.add_argument("--freeze-id", required=True)
    p_grev.add_argument("--dataset", choices=["hist_oos_23_26", "hist_regime_p"], required=True)

    args = parser.parse_args()
    if args.cmd == "audit-219":
        run_factor_audit(args)
    elif args.cmd == "disk":
        print(json.dumps(check_disk_guard(), indent=2))
    elif args.cmd == "run":
        from alphalab.strategy import run_strategy_backtest
        run_strategy_backtest(Path(args.spec))
    elif args.cmd == "paper":
        from alphalab.strategy import run_strategy_paper
        run_strategy_paper(Path(args.spec), start_date=args.start, initial_cash=args.cash, etf_csv=args.etf_csv)
    elif args.cmd == "pit-build":
        from alphalab.pit_store import build_pit_daily_store
        build_pit_daily_store(start_year=args.start_year, end_year=args.end_year, memory_limit=args.memory_limit)
    elif args.cmd == "mine":
        from alphalab.miner import run_mine_loop_cmd
        run_mine_loop_cmd(args)
    elif args.cmd == "mine-context":
        from alphalab.miner import run_mine_context_cmd
        run_mine_context_cmd(args)
    elif args.cmd == "mine-eval":
        from alphalab.miner import run_mine_eval_cmd
        run_mine_eval_cmd(args)
    elif args.cmd == "web":
        from alphalab.web import run_web_server
        run_web_server(host=args.host, port=args.port, open_browser=args.open_browser)
    elif args.cmd == "mcp":
        from alphalab.mcp_server import main as mcp_main
        mcp_main()
    elif args.cmd == "gacha-selftest":
        from alphalab.gacha.runner import run_gacha_selftest
        res = run_gacha_selftest()
        sys.exit(0 if res["all_passed"] else 1)
    elif args.cmd == "gacha-run":
        if args.pipeline or args.models:
            from alphalab.gacha.pipeline import run_gacha_pipeline
            mdl_list = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else [args.model]
            run_gacha_pipeline(
                target_draws=int(args.target_draws) if int(args.target_draws) > 0 else int(args.rounds) * int(args.batch) * 4,
                max_rounds=int(args.rounds),
                batch_templates=int(args.batch),
                backend=args.backend,
                models=mdl_list,
                llm_workers=int(args.llm_workers),
                eval_workers=int(args.workers),
                baseline_name=args.baseline,
                include_v2=bool(args.v2),
                run_id=args.run_id,
                base_url=args.base_url,
                api_key=args.api_key,
                timeout=args.timeout,
            )
        else:
            from alphalab.gacha.runner import run_gacha_loop
            run_gacha_loop(
                rounds=args.rounds, batch_templates=args.batch, backend=args.backend, model=args.model,
                baseline_name=args.baseline, include_v2=bool(args.v2), ablation_arms=bool(args.ablation_arms),
                target_draws=int(args.target_draws),
                run_id=args.run_id, base_url=args.base_url, api_key=args.api_key, timeout=args.timeout,
            )
    elif args.cmd == "gacha-status":
        from alphalab.gacha.runner import show_gacha_status
        show_gacha_status()
    elif args.cmd == "gacha-freeze":
        from alphalab.gacha.runner import run_gacha_freeze
        run_gacha_freeze(name=args.name, baseline_name=args.baseline, max_select=args.max_select)
    elif args.cmd == "gacha-reveal":
        from alphalab.gacha.runner import run_gacha_reveal
        run_gacha_reveal(freeze_id=args.freeze_id, dataset=args.dataset)


if __name__ == "__main__":
    main()

"""Automatic R26/R28 DEV_SEARCH loss attribution & structured ResearchTask generation."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from alphalab.gacha.executor import PrecomputedContext
from alphalab.gacha.verifier import BaselineBundle, eval_portfolio_5ph
from alphalab.strategy import LeanPanel


def diagnose_baseline_defects(
    panel: LeanPanel,
    base: BaselineBundle,
    ctx: PrecomputedContext,
    start: str = "2016-01-01",
    end: str = "2020-12-31",
) -> list[dict[str, Any]]:
    """Scan R26/R28 DEV_SEARCH returns & holdings to generate structured defect-driven ResearchTasks."""
    ev = eval_portfolio_5ph(panel, base, base.score, base.eligible, start, end, slippage_bps=10.0)
    avg_ret: pd.Series = ev["avg_ret"]
    holdings: np.ndarray = ev["holdings"]
    s_idx = int(np.searchsorted(panel.dates, pd.Timestamp(start)))
    e_idx = min(int(np.searchsorted(panel.dates, pd.Timestamp(end), side="right")), len(panel.dates))

    # 1. Post-entry 20d crash rate (>15% drop among held stocks)
    fwd20 = ctx.fwd_rets[20]
    crash_hits, total_holds = 0, 0
    for i in range(0, len(holdings), 5):
        t = s_idx + i
        if t >= len(panel.dates) or ctx.label_end_idx[20][t] < 0 or ctx.label_end_idx[20][t] >= e_idx:
            continue
        cols = holdings[i]
        cols = cols[cols >= 0]
        if len(cols) == 0:
            continue
        r20 = fwd20[t, cols]
        ok = np.isfinite(r20)
        total_holds += int(ok.sum())
        crash_hits += int(np.sum(r20[ok] <= -0.15))
    crash_rate = (crash_hits / total_holds) if total_holds > 0 else 0.0

    # 2. Earnings-season (Apr / Aug / Oct) average daily return vs non-earnings months
    m_idx = avg_ret.index.month
    earn_ret = float(avg_ret[m_idx.isin([4, 8, 10])].mean() * 252.0) if len(avg_ret) > 0 else 0.0
    other_ret = float(avg_ret[~m_idx.isin([4, 8, 10])].mean() * 252.0) if len(avg_ret) > 0 else 0.0

    # 3. Choppy & drawdown regime performance
    chop_mask = ctx.regimes["choppy"][s_idx:e_idx]
    dd_mask = ctx.regimes["drawdown"][s_idx:e_idx]
    chop_ann = float(avg_ret.to_numpy()[chop_mask].mean() * 252.0) if chop_mask.any() else 0.0
    dd_ann = float(avg_ret.to_numpy()[dd_mask].mean() * 252.0) if dd_mask.any() else 0.0

    tasks: list[dict[str, Any]] = [
        {
            "task_id": f"defect_{base.name.lower()}_tail_crash",
            "baseline": base.name,
            "population": "baseline_buy_candidates",
            "target_track": "veto",
            "island": "veto_mine",
            "objective": f"Reduce 20d post-entry crash rate (<= -15%, currently {crash_rate:.1%}) without inflating turnover.",
            "constraints": ["pit_strict", "auto_lag_margin_1d", "no_hk_ratio", "delta_turnover <= +30%"],
            "allowed_families": ["flow_chip", "pit_fin", "pv_micro", "mgn_crowd"],
            "evidence": {"crash_rate_20d": round(crash_rate, 4), "baseline_mdd": round(ev["mdd"], 4)},
        },
        {
            "task_id": f"defect_{base.name.lower()}_earnings_season",
            "baseline": base.name,
            "population": "baseline_buy_candidates",
            "target_track": "veto",
            "island": "pit_fin",
            "objective": f"Mitigate Apr/Aug/Oct earnings-season landmines (ann {earn_ret:+.1%} vs non-earnings {other_ret:+.1%}).",
            "constraints": ["pit_strict", "effective_ann_date < trade_date"],
            "allowed_families": ["pit_fin", "val_div"],
            "evidence": {"earnings_ann_ret": round(earn_ret, 4), "other_ann_ret": round(other_ret, 4)},
        },
        {
            "task_id": f"defect_{base.name.lower()}_choppy_regime",
            "baseline": base.name,
            "population": "baseline_buy_candidates",
            "target_track": "regime",
            "island": "pv_micro",
            "objective": f"Improve risk-adjusted return in choppy/drawdown regimes (choppy {chop_ann:+.1%}, drawdown {dd_ann:+.1%}).",
            "constraints": ["causal_t_minus_1_regime", "low_turnover"],
            "allowed_families": ["pv_micro", "val_div", "flow_chip"],
            "evidence": {"choppy_ann_ret": round(chop_ann, 4), "drawdown_ann_ret": round(dd_ann, 4), "ann_to": round(ev["ann_to"], 4)},
        },
    ]
    return tasks

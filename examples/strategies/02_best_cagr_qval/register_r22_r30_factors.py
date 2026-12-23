#!/usr/bin/env python3
"""Register verified effective factors and strategy combos from the R22/R30 30-round studies."""
from __future__ import annotations

import datetime as dt
import os
import sys
from pathlib import Path


def _find_repo_root() -> Path:
    here = Path(__file__).resolve()
    for cand in (here.parent, *here.parents):
        if (cand / "src" / "alphalab" / "__init__.py").exists():
            return cand
    return here.parent


_ROOT = _find_repo_root()
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from alphalab.registry import Registry, get_git_sha


def main() -> None:
    results_dir = Path(os.environ.get("ALPHALAB_RESULTS_DIR", "results"))
    db_path = Path(os.environ.get("ALPHALAB_REGISTRY_DB", str(results_dir / "registry.sqlite")))
    reg = Registry(db_path)
    now = dt.datetime.now().isoformat(timespec="seconds")
    sha = get_git_sha(_ROOT)
    run_id = "plan1b_r22_r30_30rounds_20261221"

    reg.log_run(
        run_id=run_id,
        created_at=now,
        git_sha=sha,
        stage="r22_r30_30rounds_verified",
        params={
            "train": "2016-2022",
            "test_holdout": "2023-2026",
            "p_zone": "2010-2015",
            "phases": 5,
            "slippage_bps": 10.0,
            "pit_violations": 0,
        },
        duration_s=161.7,
        notes="Verified effective factors & combos from plan1b R22/R30 30-round live-trading readiness study.",
    )

    items = [
        {
            "id": "veto_goodwill_ta",
            "name": "goodwill_ta_veto",
            "expr": "$goodwill_ratio",
            "source": "plan1b_r22_r30_verified",
            "status": "selected",
            "reason": "PIT商誉占总资产排雷(top10%)，R22/R26/R28核心风控组件",
            "lookback": 1,
            "ops": ["DIV"],
            "semantic_version": "v2.0-pit-verified",
            "hypothesis": "剔除商誉/总资产前10%标的，规避并购商誉减值地雷",
            "round_idx": 2,
            "primary_h": 20,
        },
        {
            "id": "veto_knife250",
            "name": "knife250_veto",
            "expr": "-($close / TS_MAX($close, 250))",
            "source": "plan1b_r22_r30_verified",
            "status": "selected",
            "reason": "52周回撤飞刀尾部排雷(0.15/0.20/0.25稳健高原)",
            "lookback": 250,
            "ops": ["TS_MAX", "DIV", "NEG"],
            "semantic_version": "v2.0-pit-verified",
            "hypothesis": "剔除距250日高点跌幅最深20%~25%标的，避免价值陷阱接飞刀",
            "round_idx": 4,
            "primary_h": 20,
        },
        {
            "id": "veto_knife120",
            "name": "knife120_veto",
            "expr": "-($close / TS_MAX($close, 120))",
            "source": "plan1b_r22_r30_verified",
            "status": "selected",
            "reason": "24周(半年)回撤飞刀尾部排雷，Train期夏普较R22+0.008",
            "lookback": 120,
            "ops": ["TS_MAX", "DIV", "NEG"],
            "semantic_version": "v2.0-pit-verified",
            "hypothesis": "半年度维度剔除跌势飞刀标的，与52周飞刀排雷互补",
            "round_idx": 2,
            "primary_h": 20,
        },
        {
            "id": "veto_sm_inflow20",
            "name": "sm_inflow20_veto",
            "expr": "TS_MEAN($mf_sm / ($amount + 1e-8), 20)",
            "source": "plan1b_r22_r30_verified",
            "status": "selected",
            "reason": "20日小单净流入占比排雷(散户接盘陷阱)，Test +0.25%",
            "lookback": 20,
            "ops": ["TS_MEAN", "DIV"],
            "semantic_version": "v2.0-pit-verified",
            "hypothesis": "剔除近20日散户小单净买入占比前10%标的，回避主力派发散户接盘股",
            "round_idx": 22,
            "primary_h": 20,
        },
        {
            "id": "tilt_hd250_52w",
            "name": "hd250_52w_high_ratio",
            "expr": "$close / TS_MAX($close, 250)",
            "source": "plan1b_r22_r30_verified",
            "status": "selected",
            "reason": "52周高点距离比(0.25x低强度倾斜为盲测冠军，0.5x为全周期冠军)",
            "lookback": 250,
            "ops": ["TS_MAX", "DIV"],
            "semantic_version": "v2.0-pit-verified",
            "hypothesis": "以0.25x~0.50x低权重叠加52周高点距离比，保留2024 V反弹性同时过滤阴跌价值陷阱",
            "round_idx": 26,
            "primary_h": 20,
        },
        {
            "id": "neg_turnover_60d",
            "name": "neg_turnover_60d",
            "expr": "-TS_MEAN($turnover, 60)",
            "source": "plan1b_r22_r30_verified",
            "status": "selected",
            "reason": "60日低换手因子替代20日窗口，降换手并提升平滑度",
            "lookback": 60,
            "ops": ["TS_MEAN", "NEG"],
            "semantic_version": "v2.0-pit-verified",
            "hypothesis": "将低换手窗口从20日拉长至60日，过滤短期脉冲换手噪声并压低组合换手",
            "round_idx": 25,
            "primary_h": 20,
        },
        {
            "id": "combo_r26_qval_hd025",
            "name": "plan1b_r26_holdout_champion",
            "expr": "QVAL($roe_dt,$ocf_to_debt,$ep_ttm,$dv_ttm,-TS_MEAN($turnover,60)) + 0.25*RANK($close/TS_MAX($close,250)) | VETO(beta120:0.15,amt_cv60:0.12,goodwill:0.10,knife250:0.20)",
            "source": "plan1b_r22_r30_verified",
            "status": "selected",
            "reason": "盲测总冠军: Test 25.56%/-15.1%/1.345, Full 14.02%/0.694, 30bp滑点仍24.02%",
            "lookback": 250,
            "ops": ["RANK", "TS_MAX", "TS_MEAN"],
            "semantic_version": "v2.0-pit-verified",
            "hypothesis": "R22排雷底座+tr60+0.25x轻度hd250趋势倾斜，兼顾2023防守与2024 V反",
            "round_idx": 26,
            "primary_h": 20,
        },
        {
            "id": "combo_r28_qval_hd050_buf30",
            "name": "plan1b_r28_live_champion",
            "expr": "QVAL($roe_dt,$ocf_to_debt,$ep_ttm,$dv_ttm,-TS_MEAN($turnover,60)) + 0.50*RANK($close/TS_MAX($close,250)) | VETO(beta120:0.15,amt_cv60:0.12,goodwill:0.10) | HOLD_BUF(30)",
            "source": "plan1b_r22_r30_verified",
            "status": "selected",
            "reason": "全周期与实盘降换手冠军: Full 15.48%/-37.8%/0.752, Test 24.69%, TO仅191%",
            "lookback": 250,
            "ops": ["RANK", "TS_MAX", "TS_MEAN"],
            "semantic_version": "v2.0-pit-verified",
            "hypothesis": "R30底座叠加Top30持仓缓冲带，换手腰斩至191%并显著提升17年全周期CAGR",
            "round_idx": 28,
            "primary_h": 20,
        },
    ]

    reg.upsert_factors(items)
    for it in items:
        reg.log_mining_attempt(
            {
                "run_id": run_id,
                "round_idx": it["round_idx"],
                "factor_id": it["id"],
                "name": it["name"],
                "hypothesis": it["hypothesis"],
                "expr": it["expr"],
                "source": it["source"],
                "status": it["status"],
                "reason": it["reason"],
                "primary_h": it["primary_h"],
                "rank_ic": None,
                "nw_t": None,
                "same_yr": None,
                "mono": None,
                "max_corr": None,
                "corr_with": "",
                "created_at": now,
            }
        )

    print("Registered:", len(items))
    print("Statuses:", [tuple(x) for x in reg.conn.execute("SELECT status, COUNT(*) FROM factors GROUP BY status").fetchall()])
    print("mining_log count:", reg.conn.execute("SELECT COUNT(*) FROM mining_log").fetchone()[0])
    print("accepted preview:", [r["name"] for r in reg.get_accepted_mined_factors(20)])
    reg.close()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Verify the Purified Multi-Asset Champion Roadmap:
Drop F2E (negative OOS alpha) & drop equal-weight 219-PV dilution;
Combine the verified winners:
  1. AL_PIT_QVal (+ Beta15 + JT12(amt)) [with & without V13.4-Lite outer scaling]
  2. CTA_Pro_Final (and CTA_Comm_Only) from <CTA_DIR>
  3. B10Y (CFFEX T/TF) + AU_Gold (<= 10% cap)
"""
from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path

_tmp_libs = Path(os.environ.get("TEMP", "")) / "py38_libs"
if _tmp_libs.exists() and str(_tmp_libs) not in sys.path:
    sys.path.insert(0, str(_tmp_libs))

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import numpy as np
import pandas as pd

import v13_4_lite_ref as ref
import validate_v13_4_lite as base_val
import validate_v13_4_lite_scorecard as sc_val
import explore_multi_library_roadmap as exp_mod

DATA_ROOT = Path(os.environ.get("ALPHALAB_DATA_ROOT", "data"))
CTA_DIR = Path(os.environ.get("ALPHALAB_CTA_DIR", str(DATA_ROOT / "cta_workbench")))
CTA_NAV_PATH = Path(os.environ.get("ALPHALAB_CTA_NAV", str(CTA_DIR / "cta_pro_daily_nav.parquet")))
FUTURES_PATH = Path(os.environ.get("ALPHALAB_FUTURES_PATH", str(DATA_ROOT / "china_futures" / "futures_main_continuous.parquet")))
RESULTS_DIR = Path(os.environ.get("ALPHALAB_RESULTS_DIR", "results"))
OUT_MD = Path(os.environ.get("ALPHALAB_CHAMPION_REPORT", str(RESULTS_DIR / "reports" / "champion_combo_roadmap.md")))


def main() -> None:
    t0 = time.perf_counter()
    panel = base_val.load_panel(2009, 2026)
    bonds = base_val.load_bond_proxies(panel["dates"])
    dates = panel["dates"]
    T, N = panel["close_adj"].shape
    sym_to_col = panel["sym_to_col"]

    # Gold AU
    fut_au = pd.read_parquet(FUTURES_PATH, columns=["exchange", "variety", "trade_date", "adj_close"])
    fut_au = fut_au[(fut_au["exchange"] == "SHFE") & (fut_au["variety"] == "AU")].copy()
    fut_au["trade_date"] = pd.to_datetime(fut_au["trade_date"])
    au_ret = fut_au.set_index("trade_date")["adj_close"].sort_index().pct_change(fill_method=None).reindex(dates)

    # PIT financials (strict effective_ann_date < trade_date)
    fi_mats, _ = sc_val.align_pit_table(
        DATA_ROOT / "financial" / "fina_indicator.parquet",
        ["roe_dt", "ocf_to_debt"],
        dates, sym_to_col,
    )
    ep = np.where(np.isfinite(panel["pe_ttm"]) & (panel["pe_ttm"] > 0), 1.0 / panel["pe_ttm"], np.nan).astype(np.float32)
    dv = np.where(np.isfinite(panel["dv_ttm"]) & (panel["dv_ttm"] >= 0), panel["dv_ttm"], np.nan).astype(np.float32)
    tr20 = pd.DataFrame(panel["turnover_rate"], dtype=np.float64).rolling(20, min_periods=10).mean().to_numpy(dtype=np.float32)

    valid_basic = (~panel["is_suspended"]) & (panel["valid_cum"] >= 120) & (~panel["limit_is_5pct"]) & np.isfinite(panel["circ_mv"]) & (panel["circ_mv"] > 0)
    pool_1800 = np.zeros((T, N), dtype=bool)
    for t in range(T):
        idx = np.where(valid_basic[t])[0]
        if len(idx) <= 1800:
            pool_1800[t, idx] = True
        else:
            top = idx[np.argpartition(-panel["circ_mv"][t, idx], 1800)[:1800]]
            pool_1800[t, top] = True
    base_block = ~valid_basic

    nan_pledge = np.full((T, N), np.nan, dtype=np.float32)
    block_v134 = ref.build_v134_stock_block_mask(
        base_block, base_block, pool_1800,
        panel["close_adj"], panel["amount_cny"], panel["hs300_close"], nan_pledge,
    )
    elig_v134 = pool_1800 & (~block_v134)

    rks = [ref.cs_pct_rank(m, pool_1800) for m in [fi_mats["roe_dt"], fi_mats["ocf_to_debt"], ep, dv, -tr20]]
    st = np.stack(rks, axis=0)
    cnt = np.sum(np.isfinite(st), axis=0)
    with np.errstate(invalid="ignore"):
        score_qval = np.where(cnt >= 3, np.nanmean(st, axis=0), np.nan).astype(np.float32)

    # 5-phase mean strict microstructure simulation (2010-2026.06)
    rets = []
    for ph in range(5):
        rets.append(
            base_val.simulate_staggered_core(
                panel, score_qval, elig_v134,
                start_date="2010-01-04", end_date="2026-06-19", k=15, sw1_cap=None,
                phase=ph, slippage_bps=5.0, use_microstructure=True,
            )["ret"]
        )
    r_qval = pd.concat(rets, axis=1).mean(axis=1)

    cta_nav = pd.read_parquet(CTA_NAV_PATH)
    cta_nav.index = pd.to_datetime(cta_nav.index)
    cta_ret = cta_nav.pct_change(fill_method=None)

    common = r_qval.index.intersection(cta_ret.index)
    m = pd.DataFrame(index=common)
    m["QVal"] = r_qval.reindex(common)
    m["CTA_Pro"] = cta_ret["V4_CTA_Pro_Final"].reindex(common)
    m["CTA_Comm"] = cta_ret["V4_Comm_Only_Pro"].reindex(common)
    m["B10Y"] = bonds["B10Y"].reindex(common)
    m["BSHORT"] = bonds["BSHORT"].reindex(common)
    m["AU_Gold"] = au_ret.reindex(common)

    m["QVal_Lite"] = base_val.simulate_outer_overlay(
        m["QVal"], m["B10Y"], m["BSHORT"], base_eq_weight=1.0, park_mode="B10Y", delay=1, cost_one_way=0.0020, use_overlay=True
    )[0]

    m14 = m.loc["2014-01-01":].copy()
    corr14 = m14[["QVal", "CTA_Pro", "CTA_Comm", "B10Y", "AU_Gold"]].corr()

    ports = {
        "单腿 A: 纯股票核 AL_PIT_QVal": m14["QVal"],
        "单腿 B: 纯 CTA_Pro_Final": m14["CTA_Pro"],
        "单腿 C: 50/50 股债 + V13.4-Lite": base_val.simulate_outer_overlay(
            m14["QVal"], m14["B10Y"], m14["BSHORT"], base_eq_weight=0.50, park_mode="B10Y", use_overlay=True
        )[0],
        "冠军路线 1 (双核等权): 50% QVal_Lite + 50% CTA_Pro": exp_mod.fixed_weight_portfolio(
            m14, {"QVal_Lite": 0.50, "CTA_Pro": 0.50}
        ),
        "冠军路线 2 (均衡三腿): 40% QVal_Lite + 40% CTA_Pro + 20% B10Y": exp_mod.fixed_weight_portfolio(
            m14, {"QVal_Lite": 0.40, "CTA_Pro": 0.40, "B10Y": 0.20}
        ),
        "冠军路线 3 (全天候含金<=10%): 35% QVal_Lite + 35% CTA_Pro + 20% B10Y + 10% Gold": exp_mod.fixed_weight_portfolio(
            m14, {"QVal_Lite": 0.35, "CTA_Pro": 0.35, "B10Y": 0.20, "AU_Gold": 0.10}
        ),
        "冠军路线 4 (纯商品CTA+含金): 35% QVal_Lite + 35% CTA_Comm + 20% B10Y + 10% Gold": exp_mod.fixed_weight_portfolio(
            m14, {"QVal_Lite": 0.35, "CTA_Comm": 0.35, "B10Y": 0.20, "AU_Gold": 0.10}
        ),
        "冠军路线 5 (去长债反债牛): 45% QVal_Lite + 45% CTA_Pro + 10% Gold": exp_mod.fixed_weight_portfolio(
            m14, {"QVal_Lite": 0.45, "CTA_Pro": 0.45, "AU_Gold": 0.10}
        ),
    }
    rp_r, rp_w = exp_mod.rolling_inv_vol_portfolio(
        m14, ["QVal_Lite", "CTA_Pro", "B10Y", "AU_Gold"], vol_window=120, rebal_every=20, cost_one_way=0.0010
    )
    ports["冠军路线 6 (滚动120日 Risk Parity: 股+CTA+债+金)"] = rp_r

    lines = [
        "# 提纯冠军组合实测报告（AL_PIT_QVal × CTA_Pro × B10Y × Gold）",
        "",
        f"- 耗时：{time.perf_counter()-t0:.1f}s | 剔除负优化的 219 价量等权稀释与 F2E 负 Alpha 腿",
        f"- 相关性（2014–2026.06）：`QVal vs CTA_Pro = {corr14.loc['QVal', 'CTA_Pro']:+.2f}`、`QVal vs B10Y = {corr14.loc['QVal', 'B10Y']:+.2f}`、`CTA_Pro vs B10Y = {corr14.loc['CTA_Pro', 'B10Y']:+.2f}`、`QVal vs Gold = {corr14.loc['QVal', 'AU_Gold']:+.2f}`",
        "",
        "## 一、全周期 / M 区 / OOS 实测对比",
        "| 组合方案 | 14-26.06 (CAGR/MDD/Sh/Cal) | 17-26.06 (CAGR/MDD/Sh/Cal) | OOS 22-26.06 (CAGR/MDD/Sh/Cal) |",
        "|---|---|---|---|",
    ]
    for k, s in ports.items():
        s14 = base_val.perf_stats(s)
        s17 = base_val.perf_stats(s.loc["2017-01-01":])
        s22 = base_val.perf_stats(s.loc["2022-01-01":])
        def f4(d):
            return f"{d['cagr']*100:.2f}% / {d['mdd']*100:.1f}% / **{d['sharpe']:.2f}** / {d['calmar']:.2f}"
        lines.append(f"| {k} | {f4(s14)} | {f4(s17)} | {f4(s22)} |")

    lines += [
        "",
        "### Risk Parity 平均权重",
        "- " + ", ".join([f"`{c}`: {rp_w[c].mean()*100:.1f}%" for c in rp_w.columns]),
        "",
        "## 二、关键年份逐年收益/回撤（含 2015 股灾、2017 债熊、2018 熊市、2022 震荡、2024–2026）",
        "| 年份 | 50/50 股债 Lite | 路线1 (50股+50CTA) | 路线3 (35股+35CTA+20债+10金) | 路线6 (4腿 Risk Parity) |",
        "|---:|---|---|---|---|",
    ]
    klist = [
        "单腿 C: 50/50 股债 + V13.4-Lite",
        "冠军路线 1 (双核等权): 50% QVal_Lite + 50% CTA_Pro",
        "冠军路线 3 (全天候含金<=10%): 35% QVal_Lite + 35% CTA_Pro + 20% B10Y + 10% Gold",
        "冠军路线 6 (滚动120日 Risk Parity: 股+CTA+债+金)",
    ]
    for y in [2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026]:
        cells = []
        for kp in klist:
            sy = ports[kp][ports[kp].index.year == y]
            r = sy.to_numpy(dtype=np.float64)
            nav = np.cumprod(1.0 + r)
            tot = nav[-1] - 1.0
            mdd = float(np.min(nav / np.maximum.accumulate(nav) - 1.0))
            cells.append(f"{tot*100:+.1f}% / {mdd*100:.1f}%")
        lines.append(f"| {y} | " + " | ".join(cells) + " |")

    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[DONE] Saved {OUT_MD}")


if __name__ == "__main__":
    main()

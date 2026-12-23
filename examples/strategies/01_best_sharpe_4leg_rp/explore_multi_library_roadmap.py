#!/usr/bin/env python3
"""Cross-Library Portfolio Exploration & Optimization Roadmap.

Combines all 3 local strategy & factor libraries under a unified, strictly causal evaluation
(2010-01-04 to 2026-06-18, split into IS 2010-2021 / OOS 2022-2026.06 & M 2017-2026.06):
  1. AlphaLab: 219-factor survivors (R2_60D, PVE_60D) + newly added PIT financials + hk_hold + V13.4-Lite
  2. CTA Workbench: V4_CTA_Pro_Final & V4_Comm_Only_Pro (<CTA_DIR>)
  3. F2E Workbench: E3_Futures_QualLeaders, E3b_Futures_Qual_Macro, E4_Hedged_IF, E5_Hedged_IC
  4. China Futures Bond/Gold proxies: B10Y (T/TF), AU (Gold)

Outputs <RESULTS_DIR>/reports/multi_library_roadmap.md.
"""
from __future__ import annotations

import datetime as dt
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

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

DATA_ROOT = Path(os.environ.get("ALPHALAB_DATA_ROOT", "data"))
CTA_DIR = Path(os.environ.get("ALPHALAB_CTA_DIR", str(DATA_ROOT / "cta_workbench")))
F2E_DIR = Path(os.environ.get("ALPHALAB_F2E_DIR", str(DATA_ROOT / "f2e_workbench")))
CTA_NAV_PATH = Path(os.environ.get("ALPHALAB_CTA_NAV", str(CTA_DIR / "cta_pro_daily_nav.parquet")))
F2E_NAV_PATH = Path(os.environ.get("ALPHALAB_F2E_NAV", str(F2E_DIR / "f2e_daily_nav.parquet")))
FUTURES_PATH = Path(os.environ.get("ALPHALAB_FUTURES_PATH", str(DATA_ROOT / "china_futures" / "futures_main_continuous.parquet")))
RESULTS_DIR = Path(os.environ.get("ALPHALAB_RESULTS_DIR", "results"))
OUT_REPORT = Path(os.environ.get("ALPHALAB_MULTI_LIB_REPORT", str(RESULTS_DIR / "reports" / "multi_library_roadmap.md")))


def compute_r2_60d(close_adj: np.ndarray, window: int = 60) -> np.ndarray:
    """Exact AlphaLab 219-factor survivor R2_60D: -ZSCORE(1 - corr(ret, cs_mean(ret), 60)^2).
    Higher = higher R^2 with market (lower idiosyncratic variance share), matching sign=-1 in V0.1/V0.2.
    """
    ret = pd.DataFrame(close_adj, dtype=np.float64).pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
    mkt = ret.mean(axis=1)
    corr = ret.rolling(window, min_periods=30).corr(mkt)
    r2 = (corr * corr).to_numpy(dtype=np.float32)
    return r2


def compute_pve_60d(close_adj: np.ndarray, amount_cny: np.ndarray, window: int = 60) -> np.ndarray:
    """AlphaLab 219-factor survivor PVE_60D_dlogV proxy: -Cov(ret, delta(log(amt)), 60) / (Var(delta(log(amt)), 60) + 1e-8)."""
    ret = pd.DataFrame(close_adj, dtype=np.float64).pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
    amt = np.where(np.isfinite(amount_cny) & (amount_cny > 0), amount_cny, np.nan)
    dlogv = pd.DataFrame(np.log(amt), dtype=np.float64).diff(1)
    # Vectorized rolling cov/var via rolling means
    min_p = 30
    ex = ret.rolling(window, min_periods=min_p).mean()
    ey = dlogv.rolling(window, min_periods=min_p).mean()
    exy = (ret * dlogv).rolling(window, min_periods=min_p).mean()
    ey2 = (dlogv * dlogv).rolling(window, min_periods=min_p).mean()
    cov = exy - ex * ey
    var = (ey2 - ey * ey).clip(lower=0.0)
    pve = -(cov / (var + 1e-8))
    return pve.to_numpy(dtype=np.float32)


def stats_dict(ret: pd.Series) -> dict[str, float]:
    return base_val.perf_stats(ret)


def rolling_inv_vol_portfolio(
    ret_df: pd.DataFrame,
    cols: list[str],
    *,
    vol_window: int = 120,
    rebal_every: int = 20,
    cost_one_way: float = 0.0010,
) -> tuple[pd.Series, pd.DataFrame]:
    """Strictly causal rolling inverse-volatility Risk Parity portfolio (rebalanced every `rebal_every` days)."""
    sub = ret_df[cols].copy()
    vol = sub.rolling(vol_window, min_periods=40).std(ddof=1) * math.sqrt(252.0)
    inv_v = 1.0 / vol.clip(lower=0.02)
    raw_w = inv_v.div(inv_v.sum(axis=1), axis=0).fillna(1.0 / len(cols))

    # Rebalance on schedule and execute T+1 (strictly causal)
    w_arr = np.zeros_like(raw_w.to_numpy(dtype=np.float64))
    cur = np.full(len(cols), 1.0 / len(cols), dtype=np.float64)
    raw_np = raw_w.to_numpy(dtype=np.float64)
    for i in range(len(sub)):
        if i > 0 and (i % rebal_every == 0):
            cand = raw_np[i - 1]
            if np.isfinite(cand).all() and cand.sum() > 0:
                cur = cand / cand.sum()
        w_arr[i] = cur
    w_df = pd.DataFrame(w_arr, index=sub.index, columns=cols)
    dw = w_df.diff().abs().sum(axis=1).fillna(0.0)
    port_r = (w_df * sub.fillna(0.0)).sum(axis=1) - dw * cost_one_way
    return port_r, w_df


def fixed_weight_portfolio(
    ret_df: pd.DataFrame,
    weights: dict[str, float],
    *,
    rebal_every: int = 20,
    cost_one_way: float = 0.0010,
) -> pd.Series:
    cols = list(weights.keys())
    w_target = np.array([weights[c] for c in cols], dtype=np.float64)
    w_target = w_target / w_target.sum()
    r_mat = ret_df[cols].fillna(0.0).to_numpy(dtype=np.float64)
    T = len(r_mat)
    w_cur = w_target.copy()
    port_r = np.zeros(T, dtype=np.float64)
    for i in range(T):
        # Return before rebalance
        gross_r = float(np.dot(w_cur, r_mat[i]))
        # Drift weights
        w_drifted = w_cur * (1.0 + r_mat[i])
        s = w_drifted.sum()
        w_cur = w_drifted / s if s > 0 else w_target.copy()
        cost = 0.0
        if i > 0 and (i % rebal_every == 0):
            to = float(np.sum(np.abs(w_target - w_cur)))
            cost = to * cost_one_way
            w_cur = w_target.copy()
        port_r[i] = gross_r - cost
    return pd.Series(port_r, index=ret_df.index)


def main() -> None:
    t0 = time.perf_counter()
    print("=== Multi-Library Combination & Optimization Roadmap Exploration ===")

    # 1. Load AlphaLab panel + newly added PIT financials + hk_hold + bond/gold futures
    panel = base_val.load_panel(2009, 2026)
    bonds = base_val.load_bond_proxies(panel["dates"])
    dates = panel["dates"]
    T, N = panel["close_adj"].shape
    sym_to_col = panel["sym_to_col"]

    # Gold futures AU proxy
    fut_au = pd.read_parquet(FUTURES_PATH, columns=["exchange", "variety", "trade_date", "adj_close"])
    fut_au = fut_au[(fut_au["exchange"] == "SHFE") & (fut_au["variety"] == "AU")].copy()
    fut_au["trade_date"] = pd.to_datetime(fut_au["trade_date"])
    au_ret = fut_au.set_index("trade_date")["adj_close"].sort_index().pct_change(fill_method=None).reindex(dates)

    # Load PIT financials + hk_hold
    fi_mats, _ = sc_val.align_pit_table(
        DATA_ROOT / "financial" / "fina_indicator.parquet",
        ["roe_dt", "ocf_to_debt"],
        dates, sym_to_col,
    )
    hk_d20 = sc_val.load_hk_hold_delta20(dates, sym_to_col)

    # PIT-1800 universe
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

    # V13.4-Lite inner vetoes (Beta15 + JT12(amt))
    nan_pledge = np.full((T, N), np.nan, dtype=np.float32)
    block_v134 = ref.build_v134_stock_block_mask(
        base_block, base_block, pool_1800,
        panel["close_adj"], panel["amount_cny"], panel["hs300_close"], nan_pledge,
    )
    elig_v134 = pool_1800 & (~block_v134)

    # 2. Build 3 AlphaLab Stock Cores:
    # (A) AL_PV_219: 219-factor survivors R2_60D + PVE_60D
    print("[ALPHALAB] Computing 219-factor survivors (R2_60D, PVE_60D) & V0.3 Fusion core...")
    r2_60 = compute_r2_60d(panel["close_adj"], window=60)
    pve_60 = compute_pve_60d(panel["close_adj"], panel["amount_cny"], window=60)
    ep = np.where(np.isfinite(panel["pe_ttm"]) & (panel["pe_ttm"] > 0), 1.0 / panel["pe_ttm"], np.nan).astype(np.float32)
    dv = np.where(np.isfinite(panel["dv_ttm"]) & (panel["dv_ttm"] >= 0), panel["dv_ttm"], np.nan).astype(np.float32)
    tr20 = pd.DataFrame(panel["turnover_rate"], dtype=np.float64).rolling(20, min_periods=10).mean().to_numpy(dtype=np.float32)

    def combine_ranks(mats: list[np.ndarray], min_valid: int = 2) -> np.ndarray:
        rks = [ref.cs_pct_rank(m, pool_1800) for m in mats]
        st = np.stack(rks, axis=0)
        cnt = np.sum(np.isfinite(st), axis=0)
        with np.errstate(invalid="ignore"):
            return np.where(cnt >= min_valid, np.nanmean(st, axis=0), np.nan).astype(np.float32)

    score_pv219 = combine_ranks([r2_60, pve_60], min_valid=2)
    score_qval = combine_ranks([fi_mats["roe_dt"], fi_mats["ocf_to_debt"], ep, dv, -tr20], min_valid=3)
    # Route A Fusion: 219-survivors (R2_60D + PVE_60D) + PIT Quality/Value (ROE + OCF + EP + DV) + HK_Hold + Low Turnover
    score_v03_fusion = combine_ranks([r2_60, pve_60, fi_mats["roe_dt"], fi_mats["ocf_to_debt"], ep, dv, -tr20, hk_d20], min_valid=4)

    def sim_5ph_avg(smat, emat, sw1_cap=None):
        rets = []
        for ph in range(5):
            r = base_val.simulate_staggered_core(
                panel, smat, emat,
                start_date="2010-01-04", end_date="2026-06-19", k=15, sw1_cap=sw1_cap,
                phase=ph, slippage_bps=5.0, use_microstructure=True,
            )["ret"]
            rets.append(r)
        return pd.concat(rets, axis=1).mean(axis=1)

    print("[SIM] Simulating AlphaLab stock cores (2010-2026.06, 5-phase mean, strict microstructure)...")
    r_al_pv219 = sim_5ph_avg(score_pv219, elig_v134, sw1_cap=None)
    r_al_qval = sim_5ph_avg(score_qval, elig_v134, sw1_cap=None)
    r_al_v03 = sim_5ph_avg(score_v03_fusion, elig_v134, sw1_cap=None)

    # 3. Load CTA Pro & F2E daily returns aligned to same calendar
    cta_nav = pd.read_parquet(CTA_NAV_PATH)
    cta_nav.index = pd.to_datetime(cta_nav.index)
    cta_ret = cta_nav.pct_change(fill_method=None)

    f2e_nav = pd.read_parquet(F2E_NAV_PATH)
    f2e_nav.index = pd.to_datetime(f2e_nav.index)
    f2e_ret = f2e_nav.pct_change(fill_method=None)

    common_idx = r_al_v03.index.intersection(cta_ret.index).intersection(f2e_ret.index)
    master = pd.DataFrame(index=common_idx)
    master["HS300"] = pd.Series(panel["hs300_close"], index=dates).pct_change(fill_method=None).reindex(common_idx)
    master["AL_PV_219"] = r_al_pv219.reindex(common_idx)
    master["AL_PIT_QVal"] = r_al_qval.reindex(common_idx)
    master["AL_V03_Fusion"] = r_al_v03.reindex(common_idx)
    master["CTA_Pro_Final"] = cta_ret["V4_CTA_Pro_Final"].reindex(common_idx)
    master["CTA_Comm_Only"] = cta_ret["V4_Comm_Only_Pro"].reindex(common_idx)
    master["F2E_E3_Qual"] = f2e_ret["E3_Futures_QualLeaders"].reindex(common_idx)
    master["F2E_E3b_Macro"] = f2e_ret["E3b_Futures_Qual_Macro"].reindex(common_idx)
    master["F2E_E4_HedgedIF"] = f2e_ret["E4_Hedged_IF"].reindex(common_idx)
    master["F2E_E5_HedgedIC"] = f2e_ret["E5_Hedged_IC"].reindex(common_idx)
    master["B10Y"] = bonds["B10Y"].reindex(common_idx)
    master["BSHORT"] = bonds["BSHORT"].reindex(common_idx)
    master["AU_Gold"] = au_ret.reindex(common_idx)

    # Also build V13.4-Lite risk-controlled sleeve for AL_V03_Fusion (100% eq -> B10Y when scaled down)
    al_v03_lite, _, _ = base_val.simulate_outer_overlay(
        master["AL_V03_Fusion"], master["B10Y"], master["BSHORT"],
        base_eq_weight=1.0, park_mode="B10Y", delay=1, cost_one_way=0.0020, use_overlay=True,
    )
    master["AL_V03_Lite"] = al_v03_lite.reindex(common_idx)

    # 4. Single-strategy landscape across Full (2010-2026.06), IS (2010-2021), OOS (2022-2026.06), and 2017-2026.06
    legs = [
        "HS300", "AL_PV_219", "AL_PIT_QVal", "AL_V03_Fusion", "AL_V03_Lite",
        "CTA_Pro_Final", "CTA_Comm_Only", "F2E_E3_Qual", "F2E_E3b_Macro", "F2E_E4_HedgedIF", "F2E_E5_HedgedIC",
        "B10Y", "AU_Gold",
    ]

    # 5. Correlation matrix (Full 2014-2026.06 & Crash-Day conditional corr where HS300 < -1.5%)
    corr_cols = ["HS300", "AL_V03_Fusion", "CTA_Pro_Final", "CTA_Comm_Only", "F2E_E3b_Macro", "F2E_E4_HedgedIF", "B10Y", "AU_Gold"]
    sub_corr = master.loc["2014-01-01":, corr_cols].dropna()
    corr_full = sub_corr.corr()
    crash_days = sub_corr[sub_corr["HS300"] < -0.015]
    # On crash days, compute mean daily return of each leg (much more informative than corr alone!)
    crash_mean_bp = crash_days.mean() * 10000.0

    # 6. Portfolio Combination Routes (Strictly Causal, evaluated on 2014-2026.06, 2017-2026.06, and OOS 2022-2026.06)
    # Note: B10Y futures starts 2013-09-09, so 2014-01-01..2026-06-18 is the clean common multi-asset window
    m14 = master.loc["2014-01-01":].copy()

    portfolios: dict[str, pd.Series] = {}
    portfolios["Base0: 纯股票核 AL_V03_Fusion"] = m14["AL_V03_Fusion"]
    portfolios["Base1: 50/50 股债 + V13.4-Lite"] = base_val.simulate_outer_overlay(
        m14["AL_V03_Fusion"], m14["B10Y"], m14["BSHORT"], base_eq_weight=0.50, park_mode="B10Y", use_overlay=True
    )[0]
    portfolios["Route B (权益双引擎): 60% AL_V03 + 40% F2E_E3b"] = fixed_weight_portfolio(
        m14, {"AL_V03_Fusion": 0.60, "F2E_E3b_Macro": 0.40}
    )
    portfolios["Route C1 (股+CTA+债 固定): 40% AL_V03_Lite + 35% CTA_Pro + 25% B10Y"] = fixed_weight_portfolio(
        m14, {"AL_V03_Lite": 0.40, "CTA_Pro_Final": 0.35, "B10Y": 0.25}
    )
    portfolios["Route C2 (股+纯商品CTA+债): 40% AL_V03_Lite + 35% CTA_Comm + 25% B10Y"] = fixed_weight_portfolio(
        m14, {"AL_V03_Lite": 0.40, "CTA_Comm_Only": 0.35, "B10Y": 0.25}
    )
    portfolios["Route D1 (三库大一统 固定): 35% AL_V03_Lite + 30% CTA_Pro + 20% F2E_E4_IF + 15% B10Y"] = fixed_weight_portfolio(
        m14, {"AL_V03_Lite": 0.35, "CTA_Pro_Final": 0.30, "F2E_E4_HedgedIF": 0.20, "B10Y": 0.15}
    )
    portfolios["Route D2 (三库大一统 全天候含金): 30% AL_V03_Lite + 30% CTA_Pro + 15% F2E_E4_IF + 15% B10Y + 10% Gold"] = fixed_weight_portfolio(
        m14, {"AL_V03_Lite": 0.30, "CTA_Pro_Final": 0.30, "F2E_E4_HedgedIF": 0.15, "B10Y": 0.15, "AU_Gold": 0.10}
    )
    rp_r, rp_w = rolling_inv_vol_portfolio(
        m14, ["AL_V03_Lite", "CTA_Pro_Final", "F2E_E4_HedgedIF", "B10Y"], vol_window=120, rebal_every=20, cost_one_way=0.0010
    )
    portfolios["Route D3 (三库滚动120日 Risk Parity)"] = rp_r
    rp_no_bond, _ = rolling_inv_vol_portfolio(
        m14, ["AL_V03_Lite", "CTA_Pro_Final", "F2E_E4_HedgedIF", "AU_Gold"], vol_window=120, rebal_every=20, cost_one_way=0.0010
    )
    portfolios["Route D4 (去长债反债牛 Risk Parity: 股+CTA+F2E_IF+金)"] = rp_no_bond

    # 7. Stress Years Comparison (2015, 2017, 2018, 2022, 2024, 2025, 2026)
    stress_years = [2015, 2017, 2018, 2022, 2024, 2025, 2026]
    key_ports = [
        "Base1: 50/50 股债 + V13.4-Lite",
        "Route C1 (股+CTA+债 固定): 40% AL_V03_Lite + 35% CTA_Pro + 25% B10Y",
        "Route D1 (三库大一统 固定): 35% AL_V03_Lite + 30% CTA_Pro + 20% F2E_E4_IF + 15% B10Y",
        "Route D3 (三库滚动120日 Risk Parity)",
    ]

    # Build Markdown report
    lines = [
        "# 三库联合探索与组合优化路线报告（AlphaLab × CTA Pro × F2E）",
        "",
        f"- 运行时间：{dt.datetime.now().isoformat(timespec='seconds')} | 耗时：{time.perf_counter()-t0:.1f}s",
        "- 统一样本区间：`2010-01-04 ~ 2026-06-18`（多资产含国债期货共窗 `2014-01-01 ~ 2026-06-18`，OOS 验真窗 `2022-01-01 ~ 2026-06-18`）",
        "- 因果与成本纪律：AlphaLab 股票核全部走严格 T+1 开盘、涨跌停拦截、停牌锁仓、真实分段税费 + 5bp 滑点（5 相位均值）；组合层月频（20 日）再平衡单边扣费 10bp；Risk Parity 严格滞后执行。",
        "",
        "## 一、三库单策略全景体检（含 Route A 股票核内融合检验）",
        "| 策略/腿 | 全周期 10-26.06 (CAGR/MDD/Sh) | IS 10-21 (CAGR/MDD/Sh) | M区 17-26.06 (CAGR/MDD/Sh) | OOS 22-26.06 (CAGR/MDD/Sh) |",
        "|---|---|---|---|---|",
    ]
    for c in legs:
        s_all = stats_dict(master[c])
        s_is = stats_dict(master.loc[:"2021-12-31", c])
        s_m = stats_dict(master.loc["2017-01-01":, c])
        s_oos = stats_dict(master.loc["2022-01-01":, c])
        def f3(d):
            if not math.isfinite(d["sharpe"]):
                return "—"
            return f"{d['cagr']*100:.2f}% / {d['mdd']*100:.1f}% / {d['sharpe']:.2f}"
        lines.append(f"| `{c}` | {f3(s_all)} | {f3(s_is)} | {f3(s_m)} | {f3(s_oos)} |")

    lines += [
        "",
        "## 二、相关性矩阵与 A 股暴跌日（`HS300 < -1.5%`，共 " + str(len(crash_days)) + " 天）条件表现",
        "| 腿 | vs HS300 | vs AL_V03 | vs CTA_Pro | vs CTA_Comm | vs F2E_E3b | vs F2E_E4_IF | vs B10Y | 暴跌日均收益(bp) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for c in corr_cols:
        lines.append(
            f"| `{c}` | {corr_full.loc[c, 'HS300']:+.2f} | {corr_full.loc[c, 'AL_V03_Fusion']:+.2f} | "
            f"{corr_full.loc[c, 'CTA_Pro_Final']:+.2f} | {corr_full.loc[c, 'CTA_Comm_Only']:+.2f} | "
            f"{corr_full.loc[c, 'F2E_E3b_Macro']:+.2f} | {corr_full.loc[c, 'F2E_E4_HedgedIF']:+.2f} | "
            f"{corr_full.loc[c, 'B10Y']:+.2f} | **{crash_mean_bp[c]:+.1f}** |"
        )

    lines += [
        "",
        "## 三、四条组合优化路线实测对比（2014–2026.06 全窗 / 2017–2026.06 / 2022–2026.06 OOS）",
        "| 组合路线 | 14-26.06 (CAGR/MDD/Sh/Cal) | 17-26.06 (CAGR/MDD/Sh/Cal) | OOS 22-26.06 (CAGR/MDD/Sh/Cal) |",
        "|---|---|---|---|",
    ]
    for pname, ps in portfolios.items():
        s14 = stats_dict(ps)
        s17 = stats_dict(ps.loc["2017-01-01":])
        s22 = stats_dict(ps.loc["2022-01-01":])
        def f4(d):
            return f"{d['cagr']*100:.2f}% / {d['mdd']*100:.1f}% / **{d['sharpe']:.2f}** / {d['calmar']:.2f}"
        lines.append(f"| {pname} | {f4(s14)} | {f4(s17)} | {f4(s22)} |")

    lines += [
        "",
        "### Route D3 滚动 120 日 Risk Parity 平均权重",
        "- " + ", ".join([f"`{c}`: {rp_w[c].mean()*100:.1f}%" for c in rp_w.columns]),
        "",
        "## 四、关键极端年份压力对比（2015股灾 / 2017债熊 / 2018熊市 / 2022震荡 / 2024微盘 / 2025-26 OOS）",
        "| 年份 | Base1 (50/50 Lite) | Route C1 (股+CTA+债) | Route D1 (三库固定) | Route D3 (三库RP) |",
        "|---:|---|---|---|---|",
    ]
    for y in stress_years:
        row_cells = []
        for kp in key_ports:
            s = portfolios[kp]
            sy = s[s.index.year == y]
            if len(sy) < 10:
                row_cells.append("—")
            else:
                r = sy.to_numpy(dtype=np.float64)
                nav = np.cumprod(1.0 + r)
                tot = nav[-1] - 1.0
                mdd = float(np.min(nav / np.maximum.accumulate(nav) - 1.0))
                row_cells.append(f"{tot*100:+.1f}% / {mdd*100:.1f}%")
        lines.append(f"| {y} | " + " | ".join(row_cells) + " |")

    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    OUT_REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[DONE] Multi-library roadmap written to {OUT_REPORT}")


if __name__ == "__main__":
    main()

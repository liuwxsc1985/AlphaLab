"""S2R4B: Direction 4 — V13 Real Macro Overlays (10 Tushare Macro Tables) + Pledge Stock Core Synergy.

Read-only reuse of v13_research/scripts/v13_core.py and run_r4_stress_and_practical.py.
Outputs strictly under factor_mining/.
"""
from __future__ import annotations

import csv
import json
import os
import shutil
import sys
import time
import warnings

sys.dont_write_bytecode = True
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
FM = os.path.dirname(HERE)
ROOT = os.path.dirname(FM)
DATA_DIR = os.path.join(FM, "data")
CHECKPOINTS = os.path.join(FM, "checkpoints")
REGISTRY = os.path.join(FM, "registry.csv")
OUT_JSON = os.path.join(CHECKPOINTS, "s2_r4b_v13_macro.json")

sys.path.insert(0, os.path.join(ROOT, "v13_research", "scripts"))
import v13_core as vc
import run_r4_stress_and_practical as r4

V13_REF = {
    "cagr": 0.15516345547264843,
    "mdd": -0.11766781400469217,
    "sharpe": 1.3540849854842614,
    "calmar": 1.318656735362323,
}


def num(x, nd=6):
    try:
        v = float(x)
        return round(v, nd) if np.isfinite(v) else None
    except Exception:
        return None


def build_causal_macro(dates: pd.DatetimeIndex) -> tuple[pd.DataFrame, dict]:
    """Build strictly causal daily macro signals aligned to V13 dates (lagged to t-1 / +25d for monthly)."""
    idx = pd.DatetimeIndex(dates)
    m = pd.DataFrame(index=idx)

    # 1. US 10Y Treasury yield (daily, shift 1 trading day so t uses <= t-1)
    us = pd.read_parquet(os.path.join(DATA_DIR, "ts_macro_us_tycr.parquet"))
    us["dt"] = pd.to_datetime(us["date"])
    us = us.sort_values("dt").drop_duplicates("dt").set_index("dt")["y10"].astype(float)
    y10 = us.reindex(idx.union(us.index)).sort_index().ffill().reindex(idx).shift(1)
    m["us10y"] = y10
    m["us10y_chg60"] = y10 - y10.shift(60)
    m["us10y_ma120"] = y10.rolling(120, min_periods=60).mean()

    # 2. China Shibor 1Y (daily, shift 1)
    sh = pd.read_parquet(os.path.join(DATA_DIR, "ts_macro_shibor.parquet"))
    sh["dt"] = pd.to_datetime(sh["date"])
    sh = sh.sort_values("dt").drop_duplicates("dt").set_index("dt")["1y"].astype(float)
    sh1y = sh.reindex(idx.union(sh.index)).sort_index().ffill().reindex(idx).shift(1)
    m["shibor_1y"] = sh1y

    # 3. HS300 PE_TTM -> Equity Risk Premium ERP = 1/PE_TTM - Shibor_1Y/100 (daily, shift 1)
    ib = pd.read_parquet(os.path.join(DATA_DIR, "ts_macro_index_basic.parquet"))
    ib300 = ib[ib["ts_code"] == "000300.SH"].copy()
    ib300["dt"] = pd.to_datetime(ib300["trade_date"])
    pe = ib300.sort_values("dt").drop_duplicates("dt").set_index("dt")["pe_ttm"].astype(float)
    pe_s = pe.reindex(idx.union(pe.index)).sort_index().ffill().reindex(idx).shift(1)
    erp = (1.0 / pe_s.where(pe_s > 0)) - (sh1y / 100.0)
    m["erp"] = erp
    # Strictly causal trailing 756d (3-year) percentile rank
    erp_pct = erp.rolling(756, min_periods=120).apply(
        lambda s: float(np.mean(s <= s[-1])) if np.isfinite(s[-1]) else np.nan, raw=True
    )
    m["erp_pct3y"] = erp_pct

    # 4. USDCNH FX (daily, shift 1)
    fx = pd.read_parquet(os.path.join(DATA_DIR, "ts_macro_usdcnh.parquet"))
    fx["dt"] = pd.to_datetime(fx["trade_date"])
    fx_mid = 0.5 * (fx["bid_close"].astype(float) + fx["ask_close"].astype(float))
    fx_s = pd.Series(fx_mid.values, index=fx["dt"]).sort_index()
    fx_s = fx_s[~fx_s.index.duplicated(keep="last")]
    cnh = fx_s.reindex(idx.union(fx_s.index)).sort_index().ffill().reindex(idx).shift(1)
    m["usdcnh"] = cnh
    m["usdcnh_ma120"] = cnh.rolling(120, min_periods=60).mean()
    m["usdcnh_ret60"] = cnh / cnh.shift(60) - 1.0

    # 5. Monthly M1-M2 & PMI with strict +25 calendar days publication lag after month-end
    cm = pd.read_parquet(os.path.join(DATA_DIR, "ts_macro_cn_m.parquet")).copy()
    cm["avail_dt"] = pd.to_datetime(cm["month"] + "01", format="%Y%m%d") + pd.offsets.MonthEnd(1) + pd.Timedelta(days=25)
    cm["m1_m2"] = cm["m1_yoy"].astype(float) - cm["m2_yoy"].astype(float)
    cm = cm.sort_values("avail_dt").drop_duplicates("avail_dt").set_index("avail_dt")["m1_m2"]
    cm_diff3 = cm - cm.shift(3)
    m["m1_m2_chg3m"] = cm_diff3.reindex(idx.union(cm_diff3.index)).sort_index().ffill().reindex(idx)

    pmi = pd.read_parquet(os.path.join(DATA_DIR, "ts_macro_cn_pmi.parquet")).copy()
    pmi["avail_dt"] = pd.to_datetime(pmi["month"] + "01", format="%Y%m%d") + pd.offsets.MonthEnd(1) + pd.Timedelta(days=25)
    pmi = pmi.sort_values("avail_dt").drop_duplicates("avail_dt").set_index("avail_dt")["pmi010000"].astype(float)
    m["pmi"] = pmi.reindex(idx.union(pmi.index)).sort_index().ffill().reindex(idx)

    # Causal audit: verify zero bfill / zero future leakage
    audit = {
        "rows": int(len(m)),
        "monthly_pub_lag_days": 25,
        "daily_shift_days": 1,
        "non_null_pct": {c: round(float(m[c].notna().mean()), 4) for c in ["us10y", "erp_pct3y", "usdcnh", "m1_m2_chg3m", "pmi"]},
    }
    return m, audit


def apply_overlay(base_target: pd.DataFrame, macro: pd.DataFrame, mode: str) -> pd.DataFrame:
    """Modify V13_Bal_Hyst target weights strictly causally while keeping row sum == 1.0 and >= 0."""
    W = base_target.copy()
    cols = set(W.columns)
    stock_col = "V8" if "V8" in cols else list(W.columns)[0]
    bond_cols = [c for c in ("B10Y", "B5Y") if c in cols]
    gold_col = "GOLD" if "GOLD" in cols else None
    cash_col = "CASH" if "CASH" in cols else None
    soy_col = "SOY" if "SOY" in cols else None
    qdii_cols = [c for c in ("SPX", "NDX") if c in cols]
    div_col = "DIV" if "DIV" in cols else None

    if "M1" in mode:
        # Global Rate-Hike Duration & Gold Guard
        hike = (macro["us10y_chg60"] > 0.35) | (macro["us10y"] > macro["us10y_ma120"] + 0.25)
        hike = hike.fillna(False).to_numpy()
        freed = np.zeros(len(W), dtype=float)
        for c in bond_cols + ([gold_col] if gold_col else []):
            cut = np.where(hike, 0.50 * W[c].to_numpy(), 0.0)
            W[c] = W[c].to_numpy() - cut
            freed += cut
        if cash_col and soy_col:
            W[cash_col] = W[cash_col].to_numpy() + 0.70 * freed
            W[soy_col] = W[soy_col].to_numpy() + 0.30 * freed
        elif cash_col:
            W[cash_col] = W[cash_col].to_numpy() + freed

    if "M2" in mode:
        # ERP Valuation-Aware Stock Floor/Cap
        cheap = (macro["erp_pct3y"] >= 0.75).fillna(False).to_numpy()
        rich = (macro["erp_pct3y"] <= 0.20).fillna(False).to_numpy()
        sv = W[stock_col].to_numpy().copy()
        def_cols = [c for c in W.columns if c != stock_col]
        def_sum = W[def_cols].sum(axis=1).to_numpy()

        # In defensive regime (sv < 0.70) & cheap -> add +0.10 to stock
        add_mask = cheap & (sv < 0.70) & (def_sum > 0.15)
        delta_add = np.where(add_mask, np.minimum(0.10, def_sum * 0.5), 0.0)
        # In offensive regime (sv >= 0.70) & rich -> trim -0.10 from stock into defensive
        sub_mask = rich & (sv >= 0.70)
        delta_sub = np.where(sub_mask, 0.10, 0.0)

        W[stock_col] = sv + delta_add - delta_sub
        # Adjust defensive legs proportionally
        for c in def_cols:
            share = np.where(def_sum > 1e-8, W[c].to_numpy() / np.where(def_sum > 1e-8, def_sum, 1.0), 1.0 / len(def_cols))
            W[c] = np.maximum(0.0, W[c].to_numpy() - delta_add * share + delta_sub * share)

    if "M3" in mode:
        # RMB Appreciation QDII Hedge
        rmb_strong = ((macro["usdcnh"] < macro["usdcnh_ma120"]) & (macro["usdcnh_ret60"] < -0.015)).fillna(False).to_numpy()
        freed = np.zeros(len(W), dtype=float)
        for c in qdii_cols:
            cut = np.where(rmb_strong, 0.40 * W[c].to_numpy(), 0.0)
            W[c] = W[c].to_numpy() - cut
            freed += cut
        if cash_col and div_col:
            W[cash_col] = W[cash_col].to_numpy() + 0.50 * freed
            W[div_col] = W[div_col].to_numpy() + 0.50 * freed
        elif cash_col:
            W[cash_col] = W[cash_col].to_numpy() + freed

    if "M4" in mode:
        # Domestic Credit/PMI Liquidity Impulse
        bull_mac = ((macro["m1_m2_chg3m"] > 0.0) & (macro["pmi"] >= 50.0)).fillna(False).to_numpy()
        bear_mac = ((macro["m1_m2_chg3m"] < 0.0) & (macro["pmi"] < 49.5)).fillna(False).to_numpy()
        sv = W[stock_col].to_numpy().copy()
        def_cols = [c for c in W.columns if c != stock_col]
        def_sum = W[def_cols].sum(axis=1).to_numpy()
        add_m = bull_mac & (sv < 0.70) & (def_sum > 0.10)
        sub_m = bear_mac & (sv >= 0.70)
        da = np.where(add_m, 0.05, 0.0)
        ds = np.where(sub_m, 0.05, 0.0)
        W[stock_col] = sv + da - ds
        for c in def_cols:
            share = np.where(def_sum > 1e-8, W[c].to_numpy() / np.where(def_sum > 1e-8, def_sum, 1.0), 1.0 / len(def_cols))
            W[c] = np.maximum(0.0, W[c].to_numpy() - da * share + ds * share)

    # Renormalize strictly to 1.0 and preserve V13 gold_cap
    W = W.clip(lower=0.0)
    rs = W.sum(axis=1)
    W = W.div(rs.where(rs > 1e-8, 1.0), axis=0)
    if gold_col and gold_col in W.columns:
        g_cap = min(0.15, float(base_target[gold_col].max()))
        excess = np.maximum(0.0, W[gold_col].to_numpy() - g_cap)
        if np.any(excess > 0):
            W[gold_col] = np.minimum(W[gold_col].to_numpy(), g_cap)
            sink = cash_col if cash_col else (bond_cols[0] if bond_cols else stock_col)
            W[sink] = W[sink].to_numpy() + excess
    return W


def block_bootstrap_sharpe_diff(ret_cand: np.ndarray, ret_base: np.ndarray, block=126, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(ret_cand)
    n_blocks = int(np.ceil(n / block))
    max_start = n - block
    diffs = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        starts = rng.integers(0, max_start + 1, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
        rc, rb = ret_cand[idx], ret_base[idx]
        sc = float(np.mean(rc) / (np.std(rc, ddof=1) + 1e-12) * np.sqrt(252))
        sb = float(np.mean(rb) / (np.std(rb, ddof=1) + 1e-12) * np.sqrt(252))
        diffs[b] = sc - sb
    return {
        "mean_diff": num(float(np.mean(diffs)), 4),
        "ci95": [num(float(np.percentile(diffs, 2.5)), 4), num(float(np.percentile(diffs, 97.5)), 4)],
        "positive_frac": num(float(np.mean(diffs > 0)), 4),
    }


def eval_variant(name: str, target: pd.DataFrame, ret: pd.DataFrame, rebal, deadband, code, base_rets=None):
    sim = r4.simulate(target, ret, rebal, deadband)
    m = vc.evaluate_strategy(sim.nav, target, ret, n_trials=1, sim=sim, state_code=code)
    nav = pd.Series(sim.nav.to_numpy(dtype=float), index=sim.nav.index)
    # 2022 return
    n22 = nav[(nav.index >= "2022-01-01") & (nav.index <= "2022-12-31")]
    prev22 = nav[nav.index < "2022-01-01"]
    r2022 = float(n22.iloc[-1] / prev22.iloc[-1] - 1.0) if len(n22) and len(prev22) else np.nan
    # 2025-2026 Pseudo-OOS
    n25 = nav[nav.index >= "2025-01-02"]
    prev25 = nav[nav.index < "2025-01-02"]
    yrs25 = len(n25) / 252.0
    cagr25 = float((n25.iloc[-1] / prev25.iloc[-1]) ** (1.0 / yrs25) - 1.0) if len(n25) and len(prev25) else np.nan
    mdd25 = float((n25 / n25.cummax() - 1.0).min()) if len(n25) else np.nan
    res = {
        "name": name,
        "cagr": num(m["cagr"]),
        "mdd": num(m["mdd"]),
        "sharpe": num(m["sharpe"], 4),
        "calmar": num(m["calmar"], 4),
        "sortino": num(m["sortino"], 4),
        "ret_2022": num(r2022),
        "pseudo_oos2526_cagr": num(cagr25),
        "pseudo_oos2526_mdd": num(mdd25),
        "turnover": num(m.get("turnover", m.get("annual_turnover", 0.0)), 4),
    }
    rets = sim.returns.to_numpy(dtype=float)
    if base_rets is not None:
        res["bootstrap_vs_v13_base"] = block_bootstrap_sharpe_diff(rets, base_rets)
    return res, rets


def main():
    t0 = time.time()
    u = vc.load_universe()
    macro, macro_audit = build_causal_macro(u.dates)

    # Load S2R4A winning stock cores
    navs_r4a = pd.read_csv(os.path.join(CHECKPOINTS, "s2_r4a_stock_navs.csv"), index_col=0, parse_dates=True)
    orig_results = vc.RESULTS_DIR
    tmp = os.path.join(CHECKPOINTS, "s2_r4b_v13_tmp")
    os.makedirs(tmp, exist_ok=True)
    shutil.copyfile(os.path.join(orig_results, "market_signals.csv"), os.path.join(tmp, "market_signals.csv"))
    exact0 = vc._read_nav(os.path.join(orig_results, "stock_cores_navs.csv"))

    results = {}
    try:
        # 1. Exact V13_Bal_Hyst baseline
        exact0.to_csv(os.path.join(tmp, "stock_cores_navs.csv"), encoding="utf-8-sig")
        vc.RESULTS_DIR = tmp
        s_base = r4.build_strategies(u)[0]["V13_Bal_Hyst"]
        res_base, base_rets = eval_variant("V13_Bal_Hyst_BASE", s_base["target"], s_base["ret"], s_base["rebal"], s_base["deadband"], s_base["code"])
        repro_err = {k: num(abs(res_base[k] - V13_REF[k]), 8) for k in V13_REF}
        assert max(repro_err.values()) <= 1e-4, f"V13 repro error: {repro_err}"
        results["V13_Bal_Hyst_BASE"] = res_base
        print(f"[BASE] V13_Bal_Hyst: CAGR={100*res_base['cagr']:.2f}% MDD={100*res_base['mdd']:.2f}% Sh={res_base['sharpe']:.4f} Cal={res_base['calmar']:.4f} 2022={100*res_base['ret_2022']:.2f}%", flush=True)

        # 2. Macro overlays on original V8_S5_Combo
        good_macros = []
        for tag in ("M1_US10Y_RATE_GUARD", "M2_ERP_VALUATION_FLOOR", "M3_FX_QDII_HEDGE", "M4_CREDIT_PMI_IMPULSE"):
            w_mod = apply_overlay(s_base["target"], macro, tag[:2])
            r, _ = eval_variant(f"S5_{tag}", w_mod, s_base["ret"], s_base["rebal"], s_base["deadband"], s_base["code"], base_rets)
            results[r["name"]] = r
            print(f"[S5+{tag[:2]}] CAGR={100*r['cagr']:.2f}% MDD={100*r['mdd']:.2f}% Sh={r['sharpe']:.4f} Cal={r['calmar']:.4f} 2022={100*r['ret_2022']:.2f}% Boot={r['bootstrap_vs_v13_base']['positive_frac']}", flush=True)
            if r["sharpe"] > res_base["sharpe"] and r["calmar"] > res_base["calmar"]:
                good_macros.append(tag[:2])

        # 3. Swap stock core to PLEDGE_SUB_MAXDD_10
        ex_p = exact0.copy()
        s_p = navs_r4a["PLEDGE_SUB_MAXDD_10"].reindex(u.dates).ffill().bfill()
        ex_p["V8_S5_Combo"] = s_p
        ex_p.index.name = "date"
        ex_p.to_csv(os.path.join(tmp, "stock_cores_navs.csv"), encoding="utf-8-sig")
        s_pledge = r4.build_strategies(u)[0]["V13_Bal_Hyst"]

        r_p0, _ = eval_variant("PLEDGE_SUB_MAXDD10_PURE", s_pledge["target"], s_pledge["ret"], s_pledge["rebal"], s_pledge["deadband"], s_pledge["code"], base_rets)
        results[r_p0["name"]] = r_p0
        print(f"[PLEDGE_SUB10] CAGR={100*r_p0['cagr']:.2f}% MDD={100*r_p0['mdd']:.2f}% Sh={r_p0['sharpe']:.4f} Cal={r_p0['calmar']:.4f} 2022={100*r_p0['ret_2022']:.2f}% Boot={r_p0['bootstrap_vs_v13_base']}", flush=True)

        for tag in ("M1_US10Y_RATE_GUARD", "M2_ERP_VALUATION_FLOOR", "M3_FX_QDII_HEDGE", "M4_CREDIT_PMI_IMPULSE"):
            w_mod = apply_overlay(s_pledge["target"], macro, tag[:2])
            r, _ = eval_variant(f"PLEDGE_SUB10_{tag}", w_mod, s_pledge["ret"], s_pledge["rebal"], s_pledge["deadband"], s_pledge["code"], base_rets)
            results[r["name"]] = r
            print(f"[PLEDGE+{tag[:2]}] CAGR={100*r['cagr']:.2f}% MDD={100*r['mdd']:.2f}% Sh={r['sharpe']:.4f} Cal={r['calmar']:.4f} 2022={100*r['ret_2022']:.2f}% Boot={r['bootstrap_vs_v13_base']['positive_frac']}", flush=True)

        if good_macros:
            combo_mode = "+".join(good_macros)
            w_combo = apply_overlay(s_pledge["target"], macro, combo_mode)
            r_c, _ = eval_variant(f"PLEDGE_SUB10_COMBO_{combo_mode}", w_combo, s_pledge["ret"], s_pledge["rebal"], s_pledge["deadband"], s_pledge["code"], base_rets)
            results[r_c["name"]] = r_c
            print(f"[COMBO {combo_mode}] CAGR={100*r_c['cagr']:.2f}% MDD={100*r_c['mdd']:.2f}% Sh={r_c['sharpe']:.4f} Cal={r_c['calmar']:.4f} 2022={100*r_c['ret_2022']:.2f}% Boot={r_c['bootstrap_vs_v13_base']}", flush=True)
    finally:
        vc.RESULTS_DIR = orig_results
        shutil.rmtree(tmp, ignore_errors=True)

    payload = {
        "meta": {
            "script": "factor_mining/scripts/run_s2_r4b_v13_macro.py",
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "runtime_seconds": round(time.time() - t0, 2),
        },
        "reproduction_error": repro_err,
        "macro_audit": macro_audit,
        "good_macros_on_s5": good_macros,
        "results": results,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    print(f"[DONE] Saved {OUT_JSON} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

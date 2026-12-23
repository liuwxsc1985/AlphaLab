"""
Step 6: Live Signal Panel & Latest Target Portfolio Monitor (strictly causal, T+1 open execution)
Rebuilds the exact Step-4/5 engine state from latest available data and exports:
  - cta_pro_live_signals.json  (macro regime, sleeve exposure, target weights, signals)
  - cta_pro_live_positions.csv (long-format latest target positions)
Prints a daily monitoring panel.

Note: targets are generated at the close of the last available data date and are
executed at the NEXT trading day's open (T+1). If data is stale, refresh source data first.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

WORK_DIR = Path(os.environ.get("ALPHALAB_CTA_DIR", "data/cta_workbench"))
OUT_JSON = WORK_DIR / "cta_pro_live_signals.json"
OUT_CSV = WORK_DIR / "cta_pro_live_positions.csv"


def load_engine():
    spec = importlib.util.spec_from_file_location("cta04", Path(__file__).resolve().parent / "04_cta_pro_ablation.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def latest_target(raw_w: pd.DataFrame, d: dict, deadband: float, vol_cap: float = 3.0):
    ret_oo = d["ret_oo"].fillna(0.0)
    port_r_raw = (raw_w.shift(1).fillna(0.0) * ret_oo).sum(axis=1)
    vol_causal = (port_r_raw.rolling(60, min_periods=20).std() * np.sqrt(252)).shift(1)
    scale = (0.10 / vol_causal).clip(0.35, vol_cap).fillna(1.0)
    w_scaled = raw_w.mul(scale, axis=0)
    w_buf = cta_apply_deadband(w_scaled, deadband)
    w_t = w_buf.iloc[-1].astype(float)
    w_prev = w_buf.iloc[-2].astype(float)
    return {
        "w_target": w_t,
        "w_prev": w_prev,
        "scale": float(scale.iloc[-1]),
        "est_vol_60d": float(vol_causal.iloc[-1]) if np.isfinite(vol_causal.iloc[-1]) else None,
        "deadband": deadband,
    }


def cta_apply_deadband(w_df, deadband):
    # local copy to avoid relying on module-level global during import
    arr = w_df.to_numpy(dtype=np.float64, copy=True)
    out = np.zeros_like(arr)
    out[0] = arr[0]
    for t in range(1, arr.shape[0]):
        prev, targ = out[t - 1], arr[t]
        exit_m = targ == 0.0
        denom = np.maximum(np.abs(targ), np.abs(prev))
        trade_m = exit_m | (denom == 0.0) | (np.abs(targ - prev) >= deadband * denom)
        out[t] = np.where(trade_m, targ, prev)
    return pd.DataFrame(out, index=w_df.index, columns=w_df.columns)


def main():
    t0 = time.time()
    global cta
    cta = load_engine()
    d = cta.load_all_data()
    sigs = cta.compute_all_signals(d)
    vmeta = d["vmeta"]
    cal = d["cal"]
    as_of = cal[-1]

    wc_v0 = cta.build_sleeve_weights(sigs["comm_v0"], d, cta.COMMODITY_SECTORS, False)
    wb_v0 = cta.build_sleeve_weights(sigs["bond_v0"], d, cta.BOND_SECTORS, False)
    wi_v0 = cta.build_sleeve_weights(sigs["idx_v0"], d, cta.INDEX_SECTORS, False)
    w_v0 = 0.55 * wc_v0 + 0.25 * wb_v0 + 0.20 * wi_v0

    wc_eq = cta.build_sleeve_weights(sigs["comm_v2"], d, cta.COMMODITY_SECTORS, True)
    wb_eq = cta.build_sleeve_weights(sigs["bond_v2"], d, cta.BOND_SECTORS, True)
    wi_eq = cta.build_sleeve_weights(sigs["idx_v3"], d, cta.INDEX_SECTORS, True)
    w_v4 = 0.55 * wc_eq + 0.28 * wb_eq + 0.17 * wi_eq
    w_v3eq = 0.55 * wc_eq + 0.25 * wb_eq + 0.20 * wi_eq

    specs = [
        ("V4_CTA_Pro_Final", "V4 预注册终极版 (等波风险平价 55/28/17, 缓冲20%)", w_v4, 0.20),
        ("V3_SleeveEq", "V3 等波诊断版 (55/25/20, 缓冲15%)", w_v3eq, 0.15),
        ("V0_S6b_Baseline", "V0 原版 S6b 基线", w_v0, 0.15),
    ]

    # Latest combined signal per variety (V4/V3_SleeveEq use comm_v2, bond_v2, idx_v3)
    latest_sig = pd.Series(index=d["varieties"], dtype=float)
    for v in d["varieties"]:
        sec = vmeta.loc[v, "sector"]
        if sec in cta.COMMODITY_SECTORS:
            latest_sig[v] = float(sigs["comm_v2"][v].iloc[-1]) if v in sigs["comm_v2"].columns else 0.0
        elif sec in cta.BOND_SECTORS:
            latest_sig[v] = float(sigs["bond_v2"][v].iloc[-1]) if v in sigs["bond_v2"].columns else 0.0
        elif sec in cta.INDEX_SECTORS:
            latest_sig[v] = float(sigs["idx_v3"][v].iloc[-1]) if v in sigs["idx_v3"].columns else 0.0

    def sleeve_exposure(w: pd.Series) -> dict:
        out = {}
        groups = [("Commodities", cta.COMMODITY_SECTORS), ("Bonds", cta.BOND_SECTORS), ("Index", cta.INDEX_SECTORS)]
        for gname, gset in groups:
            vs = [v for v in w.index if vmeta.loc[v, "sector"] in gset]
            net = float(w[vs].sum())
            gross = float(w[vs].abs().sum())
            out[gname] = {"net_pct": round(net * 100, 2), "gross_pct": round(gross * 100, 2)}
        out["Total"] = {"net_pct": round(float(w.sum()) * 100, 2), "gross_pct": round(float(w.abs().sum()) * 100, 2)}
        return out

    def tc_cost_estimate(w_diff: pd.Series, tc_bps: float = 4.0) -> float:
        cost = 0.0
        for v, dv in w_diff.items():
            sec = vmeta.loc[v, "sector"]
            bps = tc_bps * (0.25 if sec in cta.BOND_SECTORS else 1.0)
            cost += abs(float(dv)) * bps / 1e4
        return cost * 100.0  # percent of NAV

    strategies_out = {}
    all_rows = []
    for sid, label, raw_w, db in specs:
        lt = latest_target(raw_w, d, db)
        w = lt["w_target"]
        diff = w - lt["w_prev"]
        positions = []
        for v, wv in w.items():
            if abs(wv) < 1e-6:
                continue
            positions.append({
                "variety": v,
                "name_cn": str(vmeta.loc[v, "name_cn"]),
                "sector": str(vmeta.loc[v, "sector"]),
                "direction": "LONG" if wv > 0 else "SHORT",
                "weight_pct": round(float(wv * 100.0), 2),
                "signal": round(float(latest_sig.get(v, 0.0)), 3),
                "ann_vol_pct": round(float(d["ann_vol"][v].iloc[-1]) * 100.0, 1),
                "eligible": bool(d["eligible"][v].iloc[-1]),
            })
            all_rows.append({
                "strategy": sid, "as_of": as_of.strftime("%Y-%m-%d"),
                **positions[-1],
            })
        positions.sort(key=lambda x: -abs(x["weight_pct"]))
        strategies_out[sid] = {
            "label": label,
            "deadband": db,
            "vol_scale": round(float(lt["scale"]), 3),
            "est_port_vol_60d_pct": round(float(lt["est_vol_60d"]) * 100.0, 2) if lt["est_vol_60d"] else None,
            "turnover_to_execute_x": round(float(diff.abs().sum()), 3),
            "est_tc_pct": round(float(tc_cost_estimate(diff)), 3),
            "sleeve_exposures": sleeve_exposure(w),
            "positions": positions,
        }

    # Macro / regime dashboard
    fred = d["fred"]
    eq = d["eq_mkt"]
    vix = float(fred["vix"].iloc[-1])
    vix_ma20 = float(fred["vix"].rolling(20, min_periods=10).mean().iloc[-1])
    us10y = float(fred["us10y"].iloc[-1])
    us10y_chg60 = float((fred["us10y"] - fred["us10y"].shift(60)).iloc[-1])
    us2y = float(fred["us2y"].iloc[-1])
    us10y2y = float(fred["us_10y2y"].iloc[-1])
    dxy = float(fred["dxy"].iloc[-1])
    dxy_chg60 = float((fred["dxy"] / fred["dxy"].shift(60) - 1.0).iloc[-1] * 100.0)
    macro = {
        "as_of_data_date": as_of.strftime("%Y-%m-%d"),
        "vix": round(vix, 2),
        "vix_ma20": round(vix_ma20, 2),
        "vix_stress": round(float(sigs["vix_stress"].iloc[-1]), 3),
        "us10y": round(us10y, 2),
        "us2y": round(us2y, 2),
        "us_10y2y": round(us10y2y, 2),
        "us10y_chg60": round(us10y_chg60, 3),
        "dxy": round(dxy, 2),
        "dxy_chg60_pct": round(dxy_chg60, 2),
        "gold_macro_tailwind": round(float(sigs["gold_macro"].iloc[-1]), 3),
        "risk_off": round(float(sigs["risk_off"].iloc[-1]), 3),
        "mkt_breadth_ma20": round(float(eq["mkt_breadth_ma20"].iloc[-1]), 3),
        "csi300_mom_60d": round(float(eq["csi300_mom_60d"].iloc[-1]) * 100.0, 2),
        "cyc_ex_20d": round(float(eq["cyc_ex_20d"].iloc[-1]) * 100.0, 2),
        "csi300_close": round(float(eq["csi300_close"].iloc[-1]), 2),
    }
    basis_ann = {}
    for v in ["IF", "IH", "IC", "IM"]:
        if v in d["index_basis"].columns:
            b = float(d["index_basis"][v].iloc[-1])
            if np.isfinite(b):
                basis_ann[v] = round(b * 6.0 * 100.0, 2)  # positive = futures discount (annualized %)
    # Commodity carry extremes
    comm_vs = [v for v in d["varieties"] if vmeta.loc[v, "sector"] in cta.COMMODITY_SECTORS and bool(d["eligible"][v].iloc[-1])]
    carry = d["spread_pct"].iloc[-1][comm_vs].dropna().sort_values(ascending=False)
    carry_top = [{"variety": v, "name_cn": str(vmeta.loc[v, "name_cn"]), "spread_pct": round(float(x), 2)}
                 for v, x in carry.head(5).items()]
    carry_bot = [{"variety": v, "name_cn": str(vmeta.loc[v, "name_cn"]), "spread_pct": round(float(x), 2)}
                 for v, x in carry.tail(5).items()]

    today = pd.Timestamp.today().normalize()
    payload = {
        "meta": {
            "as_of": as_of.strftime("%Y-%m-%d"),
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "data_stale_days": int((today - as_of).days),
            "execution": "Signal at close -> execute at next trading day open (T+1)",
            "target_vol_pct": 10.0,
            "cost_assumption": "4bps comm/index, 1bp bond one-way + 3bps roll",
            "disclaimer": "Research signal panel for monitoring; not investment advice. Refresh source data before live execution.",
        },
        "macro": macro,
        "index_basis_ann_pct": basis_ann,
        "commodity_carry_top5": carry_top,
        "commodity_carry_bottom5": carry_bot,
        "strategies": strategies_out,
    }
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    pd.DataFrame(all_rows).to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    print("=== LIVE SIGNAL PANEL ===")
    print(f"As of {payload['meta']['as_of']} close (data stale {payload['meta']['data_stale_days']}d vs today) | T+1 next open execution")
    print("Macro:", json.dumps(macro, ensure_ascii=False))
    print("Index basis ann% (+=discount):", basis_ann)
    for sid, info in strategies_out.items():
        print(f"\n[{sid}] {info['label']} | vol_scale={info['vol_scale']}x | gross={info['sleeve_exposures']['Total']['gross_pct']}% | net={info['sleeve_exposures']['Total']['net_pct']}% | turnover={info['turnover_to_execute_x']}x | est_cost={info['est_tc_pct']}%")
        print("  sleeves:", json.dumps(info["sleeve_exposures"], ensure_ascii=False))
        top = info["positions"][:12]
        print(pd.DataFrame(top)[["variety", "name_cn", "sector", "direction", "weight_pct", "signal"]].to_string(index=False))
    print(f"\nSaved {OUT_JSON} & {OUT_CSV} in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

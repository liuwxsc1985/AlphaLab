"""
Step 5: CTA Pro Stress, Regime, Tail & Attribution Test Suite
Runs on top of the Step-4 modular ablation engine (V0 -> V4) with zero lookahead:
  - Full / IS / OOS extended statistics (t-stat, Newey-West, VaR/CVaR, skew/kurt)
  - Named stress windows (equity crash, bond selloff, commodity shock, policy rally)
  - Drawdown episodes (top 5) & rolling 12M Sharpe
  - Cost sensitivity extended to V3_True10Vol / V4_NoSleeveEq
  - Diagnostic variants to separate V4's equalization vs weight/deadband effects:
      * V0_True10Vol / V3_True10Vol : remove the 3.0x vol-scale cap so realized vol ~10%
      * V3_SleeveEq                 : equalized sleeves only (55/25/20, db 15%)
      * V4_NoSleeveEq               : weights/deadband only (55/28/17, db 20%)

Writes: <CTA_DIR>/cta_pro_stress_results.json
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

WORK_DIR = Path(os.environ.get("ALPHALAB_CTA_DIR", "data/cta_workbench"))
OUT_JSON = WORK_DIR / "cta_pro_stress_results.json"


def load_engine():
    spec = importlib.util.spec_from_file_location("cta04", Path(__file__).resolve().parent / "04_cta_pro_ablation.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _pct(x):
    return round(float(x) * 100.0, 2)


def _safe_sharpe(r: pd.Series) -> float | None:
    if len(r) < 10:
        return None
    sd = float(r.std())
    if sd <= 0 or not np.isfinite(sd):
        return None
    return round(float(r.mean() / sd * np.sqrt(252.0)), 3)


def _safe_mdd(r: pd.Series) -> float | None:
    if len(r) < 2:
        return None
    nav = (1.0 + r).cumprod()
    return round(float((nav / nav.cummax() - 1.0).min()) * 100.0, 2)


def _window_return(r: pd.Series, start: str, end: str) -> pd.Series:
    return r.loc[start:end]


def drawdown_episodes(r: pd.Series, top_n: int = 5) -> list[dict]:
    nav = (1.0 + r).cumprod()
    peak = nav.cummax()
    dd = nav / peak - 1.0
    episodes = []
    in_dd = False
    peak_dt = None
    trough_dt = None
    trough_val = 0.0
    for dt, val in dd.items():
        if val == 0.0:
            if in_dd:
                rec_dt = dt
                episodes.append({
                    "peak": peak_dt.strftime("%Y-%m-%d"),
                    "trough": trough_dt.strftime("%Y-%m-%d"),
                    "recovery": rec_dt.strftime("%Y-%m-%d"),
                    "depth_pct": round(trough_val * 100.0, 2),
                    "to_trough_days": int((trough_dt - peak_dt).days),
                    "recovery_days": int((rec_dt - trough_dt).days),
                    "total_days": int((rec_dt - peak_dt).days),
                    "recovered": True,
                })
                in_dd = False
                peak_dt = None
                trough_dt = None
                trough_val = 0.0
            continue
        if not in_dd:
            in_dd = True
            # peak date is last date before entering dd (previous index)
            pos = dd.index.get_loc(dt)
            peak_dt = dd.index[pos - 1] if pos > 0 else dt
            trough_dt = dt
            trough_val = float(val)
        elif val < trough_val:
            trough_val = float(val)
            trough_dt = dt
    if in_dd:
        episodes.append({
            "peak": peak_dt.strftime("%Y-%m-%d"),
            "trough": trough_dt.strftime("%Y-%m-%d"),
            "recovery": None,
            "depth_pct": round(trough_val * 100.0, 2),
            "to_trough_days": int((trough_dt - peak_dt).days),
            "recovery_days": None,
            "total_days": int((dd.index[-1] - peak_dt).days),
            "recovered": False,
        })
    episodes.sort(key=lambda x: x["depth_pct"])
    return episodes[:top_n]


def extended_metrics(r: pd.Series, to: pd.Series, cost: pd.Series, gross_exp: pd.Series, csi_r: pd.Series, base: dict) -> dict:
    out = dict(base)
    n = len(r)
    if n < 20:
        return out
    mu, sd = float(r.mean()), float(r.std(ddof=1))
    out["t_stat"] = round(mu / (sd / np.sqrt(n)), 2) if sd > 0 else None
    x = (r - mu).to_numpy(dtype=float)
    gamma0 = float(np.mean(x * x))
    lrv = gamma0
    for lag in range(1, 6):
        g = float(np.mean(x[lag:] * x[:-lag]))
        lrv += 2.0 * (1.0 - lag / 6.0) * g
    out["nw_tstat_lag5"] = round(mu / np.sqrt(max(lrv, 1e-18) / n), 2)
    q05 = float(r.quantile(0.05))
    out["var95_daily"] = round(q05 * 100.0, 3)
    out["cvar95_daily"] = round(float(r[r <= q05].mean()) * 100.0, 3)
    out["skew"] = round(float(r.skew()), 2)
    out["excess_kurt"] = round(float(r.kurtosis()), 2)
    out["pct_pos_days"] = round(float((r > 0).mean()) * 100.0, 1)
    out["worst_day"] = round(float(r.min()) * 100.0, 2)
    out["best_day"] = round(float(r.max()) * 100.0, 2)
    m = (1.0 + r).resample("ME").prod() - 1.0
    out["worst_month"] = round(float(m.min()) * 100.0, 2)
    out["best_month"] = round(float(m.max()) * 100.0, 2)
    out["monthly_std"] = round(float(m.std()) * 100.0, 2)
    out["gross_exp_avg"] = round(float(gross_exp.mean()), 2)
    out["gross_exp_max"] = round(float(gross_exp.max()), 2)
    out["gross_exp_pct95"] = round(float(gross_exp.quantile(0.95)), 2)
    out["recovery_days_max"] = max(
        [e["recovery_days"] for e in drawdown_episodes(r, 10) if e["recovery_days"] is not None] or [None]
    )
    return out


STRESS_WINDOWS = [
    # id, name, start, end, category
    ("2010_correction", "2010 地产调控/欧债冲击", "2010-04-16", "2010-07-16", "equity_crash"),
    ("2011_bear", "2011 紧缩/美债降级熊市", "2011-07-25", "2011-12-30", "equity_crash"),
    ("2013_cash_crunch", "2013 钱荒", "2013-06-03", "2013-07-08", "equity_crash"),
    ("2015_crash", "2015 股灾去杠杆", "2015-06-12", "2015-09-30", "equity_crash"),
    ("2016_circuit", "2016 熔断/贬值冲击", "2016-01-04", "2016-02-29", "equity_crash"),
    ("2016_bond_selloff", "2016Q4 债市去杠杆", "2016-11-01", "2016-12-31", "bond_selloff"),
    ("2018_derisk", "2018 去杠杆/贸易战", "2018-01-24", "2018-12-28", "equity_crash"),
    ("2020_covid", "2020 新冠冲击", "2020-01-20", "2020-03-31", "equity_crash"),
    ("2020_bond_bear", "2020H2 债市调整", "2020-05-01", "2020-11-30", "bond_selloff"),
    ("2021_coal_crash", "2021 煤炭期货崩盘", "2021-10-19", "2021-11-30", "commodity_shock"),
    ("2022_rate_shock", "2022 加息/权益熊市 (OOS)", "2022-01-01", "2022-04-26", "equity_crash"),
    ("2022_bond_selloff", "2022Q4 理财赎回债灾 (OOS)", "2022-11-01", "2022-12-31", "bond_selloff"),
    ("2023_deflation", "2023 通缩/外资流出 (OOS)", "2023-08-01", "2023-12-29", "equity_crash"),
    ("2024_smallcap", "2024 小微盘流动性危机 (OOS)", "2024-01-01", "2024-02-07", "equity_crash"),
    ("2024_summer_bear", "2024 夏季阴跌 (OOS)", "2024-05-20", "2024-09-13", "equity_crash"),
    ("2025_style_rotation", "2025 初 债调/风格切换 (OOS)", "2025-01-01", "2025-02-28", "mixed"),
    ("2025_tariff_shock", "2025-04 关税冲击 (OOS)", "2025-04-01", "2025-04-30", "equity_crash"),
    ("2026q1_pullback", "2026Q1 股指调整 (OOS)", "2026-03-01", "2026-03-31", "equity_crash"),
    ("2014_lever_bull", "2014 蓝筹杠杆牛 (上行冲击)", "2014-07-01", "2014-12-31", "policy_rally"),
    ("2019_spring_rally", "2019 春季躁动 (上行冲击)", "2019-01-01", "2019-04-30", "policy_rally"),
    ("2024_policy_rally", "2024 9·24 政策急涨 (OOS, 上行冲击)", "2024-09-24", "2024-10-08", "policy_rally"),
    ("2025_summer_bull", "2025 夏季科技牛 (OOS, 上行冲击)", "2025-07-01", "2025-08-31", "policy_rally"),
]


def main():
    t0 = time.time()
    cta = load_engine()
    print("[1/5] Rebuilding V0-V4 + diagnostic variants...")
    d = cta.load_all_data()
    sigs = cta.compute_all_signals(d)
    csi_r = d["eq_mkt"]["csi300_ret"].loc[cta.START_DATE:cta.END_DATE].fillna(0.0)
    vmeta = d["vmeta"]

    wc_v0 = cta.build_sleeve_weights(sigs["comm_v0"], d, cta.COMMODITY_SECTORS, False)
    wb_v0 = cta.build_sleeve_weights(sigs["bond_v0"], d, cta.BOND_SECTORS, False)
    wi_v0 = cta.build_sleeve_weights(sigs["idx_v0"], d, cta.INDEX_SECTORS, False)
    wc_v1 = cta.build_sleeve_weights(sigs["comm_v1"], d, cta.COMMODITY_SECTORS, False)
    wc_v2 = cta.build_sleeve_weights(sigs["comm_v2"], d, cta.COMMODITY_SECTORS, False)
    wb_v2 = cta.build_sleeve_weights(sigs["bond_v2"], d, cta.BOND_SECTORS, False)
    wi_v2 = cta.build_sleeve_weights(sigs["idx_v2"], d, cta.INDEX_SECTORS, False)
    wi_v3 = cta.build_sleeve_weights(sigs["idx_v3"], d, cta.INDEX_SECTORS, False)
    wc_v4 = cta.build_sleeve_weights(sigs["comm_v2"], d, cta.COMMODITY_SECTORS, True)
    wb_v4 = cta.build_sleeve_weights(sigs["bond_v2"], d, cta.BOND_SECTORS, True)
    wi_v4 = cta.build_sleeve_weights(sigs["idx_v3"], d, cta.INDEX_SECTORS, True)

    w_v0 = 0.55 * wc_v0 + 0.25 * wb_v0 + 0.20 * wi_v0
    w_v1 = 0.55 * wc_v1 + 0.25 * wb_v0 + 0.20 * wi_v0
    w_v2 = 0.55 * wc_v2 + 0.25 * wb_v2 + 0.20 * wi_v2
    w_v3 = 0.55 * wc_v2 + 0.25 * wb_v2 + 0.20 * wi_v3
    w_v4 = 0.55 * wc_v4 + 0.28 * wb_v4 + 0.17 * wi_v4
    # Diagnostic variants
    wc_eq = cta.build_sleeve_weights(sigs["comm_v2"], d, cta.COMMODITY_SECTORS, True)
    wb_eq = cta.build_sleeve_weights(sigs["bond_v2"], d, cta.BOND_SECTORS, True)
    wi_eq = cta.build_sleeve_weights(sigs["idx_v3"], d, cta.INDEX_SECTORS, True)
    w_v3_eq = 0.55 * wc_eq + 0.25 * wb_eq + 0.20 * wi_eq
    w_v4_noeq = 0.55 * wc_v2 + 0.28 * wb_v2 + 0.17 * wi_v3

    strat_specs = [
        ("V0_S6b_Baseline", "V0 原版 S6b 基线", w_v0, 0.15, 3.0),
        ("V1_Comm_Upgrade", "V1 +商品升级(CarryPro+突破+OI共振)", w_v1, 0.15, 3.0),
        ("V2_Plus_FRED_Macro", "V2 +FRED宏观(美债/美元/VIX风控)", w_v2, 0.15, 3.0),
        ("V3_Plus_Asym_Basis", "V3 +股指非对称贴水收割", w_v3, 0.15, 3.0),
        ("V4_CTA_Pro_Final", "V4 终极版(三引擎等波风平+20%缓冲)", w_v4, 0.20, 3.0),
        ("V4_Comm_Only_Pro", "对照: 仅商品端 Pro (无股债)", wc_v2, 0.20, 3.0),
        ("V0_True10Vol", "诊断: V0 解除波动上限(真实10%波)", w_v0, 0.15, 10.0),
        ("V3_True10Vol", "诊断: V3 解除波动上限(真实10%波)", w_v3, 0.15, 10.0),
        ("V3_SleeveEq", "诊断: V3 + 三引擎等波(55/25/20,15%)", w_v3_eq, 0.15, 3.0),
        ("V4_NoSleeveEq", "诊断: V4 去掉等波(55/28/17,20%)", w_v4_noeq, 0.20, 3.0),
    ]

    bts = {}
    results = {}
    daily_ret = {}
    daily_gross = {}
    print("[2/5] Running backtests & extended metrics...")
    for sid, label, w_mat, db, vcap in strat_specs:
        bt = cta.run_backtest(w_mat, d, tc_bps=cta.DEFAULT_TC_BPS, roll_bps=cta.DEFAULT_ROLL_BPS,
                              deadband=db, vol_cap=vcap)
        bts[sid] = bt
        r, to, cost, ge = bt["net_ret"], bt["turnover"], bt["cost"], bt["gross_exposure"]
        daily_ret[sid] = r
        daily_gross[sid] = ge
        m_full = cta.calc_metrics(r, to, cost, csi_r)
        m_is = cta.calc_metrics(r.loc[:cta.IS_END], to.loc[:cta.IS_END], cost.loc[:cta.IS_END], csi_r)
        m_oos = cta.calc_metrics(r.loc[cta.OOS_START:], to.loc[cta.OOS_START:], cost.loc[cta.OOS_START:], csi_r)
        results[sid] = {
            "label": label,
            "full": extended_metrics(r, to, cost, ge, csi_r, m_full),
            "is": extended_metrics(r.loc[:cta.IS_END], to.loc[:cta.IS_END], cost.loc[:cta.IS_END],
                                   ge.loc[:cta.IS_END], csi_r, m_is),
            "oos": extended_metrics(r.loc[cta.OOS_START:], to.loc[cta.OOS_START:], cost.loc[cta.OOS_START:],
                                    ge.loc[cta.OOS_START:], csi_r, m_oos),
            "yearly": {str(y): round(float(((1.0 + g).prod() - 1.0) * 100.0), 2)
                       for y, g in r.groupby(r.index.year)},
            "dd_episodes": drawdown_episodes(r, 5),
            "sleeve_attr": bt["sleeve_attr"],
        }
    # CSI300
    z = pd.Series(0.0, index=csi_r.index)
    results["CSI300"] = {
        "label": "沪深300 现货基准",
        "full": extended_metrics(csi_r, z, z, z, csi_r, cta.calc_metrics(csi_r, z, z, csi_r)),
        "is": extended_metrics(csi_r.loc[:cta.IS_END], z.loc[:cta.IS_END], z.loc[:cta.IS_END],
                               z.loc[:cta.IS_END], csi_r, cta.calc_metrics(csi_r.loc[:cta.IS_END], z.loc[:cta.IS_END], z.loc[:cta.IS_END], csi_r)),
        "oos": extended_metrics(csi_r.loc[cta.OOS_START:], z.loc[cta.OOS_START:], z.loc[cta.OOS_START:],
                                z.loc[cta.OOS_START:], csi_r, cta.calc_metrics(csi_r.loc[cta.OOS_START:], z.loc[cta.OOS_START:], z.loc[cta.OOS_START:], csi_r)),
        "yearly": {str(y): round(float(((1.0 + g).prod() - 1.0) * 100.0), 2)
                   for y, g in csi_r.groupby(csi_r.index.year)},
        "dd_episodes": drawdown_episodes(csi_r, 5),
        "sleeve_attr": {},
    }

    # Monthly matrix (net returns)
    monthly = {}
    for sid in ["V0_S6b_Baseline", "V3_Plus_Asym_Basis", "V3_SleeveEq", "V3_True10Vol", "V4_CTA_Pro_Final", "CSI300"]:
        rr = daily_ret[sid] if sid in daily_ret else csi_r
        mm = (1.0 + rr).resample("ME").prod() - 1.0
        monthly[sid] = {dt.strftime("%Y-%m"): round(float(v) * 100.0, 2) for dt, v in mm.items()}

    # Rolling 12M Sharpe (weekly)
    roll_dates = None
    rolling = {}
    for sid in ["V0_S6b_Baseline", "V3_Plus_Asym_Basis", "V3_SleeveEq", "V3_True10Vol", "V4_CTA_Pro_Final", "CSI300"]:
        rr = daily_ret[sid] if sid in daily_ret else csi_r
        mu = rr.rolling(252, min_periods=120).mean() * 252.0
        sd = rr.rolling(252, min_periods=120).std() * np.sqrt(252.0)
        rs = (mu / sd).replace([np.inf, -np.inf], np.nan)
        rs_w = rs.resample("W-FRI").last().dropna()
        if roll_dates is None:
            roll_dates = [dt.strftime("%Y-%m-%d") for dt in rs_w.index]
        rolling[sid] = [round(float(v), 3) for v in rs_w.values]
    rolling["dates"] = roll_dates

    print("[3/5] Stress windows...")
    stress_rows = []
    key_sids = ["V0_S6b_Baseline", "V1_Comm_Upgrade", "V2_Plus_FRED_Macro", "V3_Plus_Asym_Basis",
                "V3_SleeveEq", "V4_CTA_Pro_Final", "V3_True10Vol", "V4_NoSleeveEq", "CSI300"]
    for wid, wname, ws, we, cat in STRESS_WINDOWS:
        cw = csi_r.loc[ws:we]
        if len(cw) < 2:
            continue
        row = {
            "id": wid, "name": wname, "start": str(cw.index[0].date()), "end": str(cw.index[-1].date()),
            "category": cat, "days": int(len(cw)),
            "CSI300_ret": _pct((1.0 + cw).prod() - 1.0),
            "CSI300_mdd": _safe_mdd(cw),
            "strategies": {},
        }
        for sid in key_sids:
            rr = daily_ret[sid] if sid in daily_ret else csi_r
            w = rr.loc[ws:we]
            row["strategies"][sid] = {
                "ret": _pct((1.0 + w).prod() - 1.0),
                "mdd": _safe_mdd(w),
                "sharpe": _safe_sharpe(w),
            }
        stress_rows.append(row)

    # Aggregate stress stats by category
    stress_summary = {}
    for sid in key_sids:
        def agg(cats):
            vals = [w["strategies"][sid]["ret"] for w in stress_rows if w["category"] in cats]
            if not vals:
                return None
            return {
                "n_windows": len(vals),
                "avg_ret": round(float(np.mean(vals)), 2),
                "median_ret": round(float(np.median(vals)), 2),
                "hit_rate_pct": round(float(np.mean([v > 0 for v in vals]) * 100.0), 1),
                "worst_ret": round(float(np.min(vals)), 2),
                "best_ret": round(float(np.max(vals)), 2),
            }
        stress_summary[sid] = {
            "down_stress": agg({"equity_crash", "bond_selloff", "commodity_shock", "mixed"}),
            "equity_crash": agg({"equity_crash"}),
            "rally_shock": agg({"policy_rally"}),
        }

    print("[4/5] Cost sensitivity extended...")
    cost_sens = []
    for sid, label, w_mat, db, vcap in strat_specs:
        if sid not in ("V0_S6b_Baseline", "V3_Plus_Asym_Basis", "V3_SleeveEq", "V3_True10Vol", "V4_CTA_Pro_Final", "V4_NoSleeveEq"):
            continue
        for tc in (0.0, 4.0, 8.0, 12.0):
            bt = cta.run_backtest(w_mat, d, tc_bps=tc,
                                  roll_bps=cta.DEFAULT_ROLL_BPS if tc > 0 else 0.0,
                                  deadband=db, vol_cap=vcap)
            r = bt["net_ret"]
            mf = cta.calc_metrics(r, bt["turnover"], bt["cost"], csi_r)
            mi = cta.calc_metrics(r.loc[:cta.IS_END], bt["turnover"].loc[:cta.IS_END], bt["cost"].loc[:cta.IS_END], csi_r)
            mo = cta.calc_metrics(r.loc[cta.OOS_START:], bt["turnover"].loc[cta.OOS_START:], bt["cost"].loc[cta.OOS_START:], csi_r)
            cost_sens.append({
                "strategy": sid, "tc_bps": tc,
                "full_cagr": mf["cagr"], "full_sharpe": mf["sharpe"], "full_mdd": mf["max_dd"],
                "is_sharpe": mi["sharpe"],
                "oos_cagr": mo["cagr"], "oos_sharpe": mo["sharpe"], "oos_mdd": mo["max_dd"],
                "ann_cost_pct": mf["ann_cost_pct"],
            })

    print("[5/5] Saving stress results...")
    # Weekly macro regime history for report
    fred = d["fred"]
    regime_w = pd.DataFrame(index=d["cal"])
    regime_w["vix"] = fred["vix"]
    regime_w["vix_stress"] = sigs["vix_stress"]
    regime_w["us10y"] = fred["us10y"]
    regime_w["us10y_chg60"] = fred["us10y"] - fred["us10y"].shift(60)
    regime_w["dxy"] = fred["dxy"]
    regime_w["dxy_chg60_pct"] = (fred["dxy"] / fred["dxy"].shift(60) - 1.0) * 100.0
    regime_w["gold_macro_tailwind"] = sigs["gold_macro"]
    regime_w["risk_off"] = sigs["risk_off"]
    regime_w = regime_w.loc[cta.START_DATE:cta.END_DATE].resample("W-FRI").last().dropna(how="all")

    # Weekly NAV & drawdown for all variants (for report charts)
    all_ret = dict(daily_ret)
    all_ret["CSI300"] = csi_r
    nav_all = pd.DataFrame({sid: (1.0 + rr.reindex(csi_r.index).fillna(0.0)).cumprod()
                            for sid, rr in all_ret.items()}, index=csi_r.index)
    dd_all = nav_all / nav_all.cummax() - 1.0
    nav_w = nav_all.resample("W-FRI").last().dropna(how="all")
    dd_w = (dd_all * 100.0).resample("W-FRI").min().dropna(how="all")

    payload = {
        "meta": {
            "start_date": cta.START_DATE, "is_end": cta.IS_END, "oos_start": cta.OOS_START,
            "end_date": cta.END_DATE, "target_vol_pct": cta.TARGET_VOL * 100.0,
            "tc_bps": cta.DEFAULT_TC_BPS, "bond_tc_bps": cta.DEFAULT_TC_BPS * cta.BOND_TC_RATIO,
            "roll_bps": cta.DEFAULT_ROLL_BPS,
            "fred_lag": "VIX/US10Y/T10Y2Y +2d, DTWEXBGS +7d",
            "stress_note": "Named windows are ex-post labels for stress diagnostics only, NOT used for tuning.",
        },
        "strategies": results,
        "monthly": monthly,
        "rolling": rolling,
        "stress_windows": stress_rows,
        "stress_summary": stress_summary,
        "cost_sensitivity": cost_sens,
        "regime_weekly": {
            "dates": [dt.strftime("%Y-%m-%d") for dt in regime_w.index],
            "vix": [round(float(x), 2) for x in regime_w["vix"]],
            "vix_stress": [round(float(x), 3) for x in regime_w["vix_stress"]],
            "us10y": [round(float(x), 2) for x in regime_w["us10y"]],
            "us10y_chg60": [round(float(x), 3) for x in regime_w["us10y_chg60"]],
            "dxy": [round(float(x), 2) for x in regime_w["dxy"]],
            "dxy_chg60_pct": [round(float(x), 2) for x in regime_w["dxy_chg60_pct"]],
            "gold_macro": [round(float(x), 3) for x in regime_w["gold_macro_tailwind"]],
            "risk_off": [round(float(x), 3) for x in regime_w["risk_off"]],
        },
        "latest_regime": {
            "as_of": str(d["cal"][-1].date()),
            "vix": round(float(fred["vix"].iloc[-1]), 2),
            "vix_stress": round(float(sigs["vix_stress"].iloc[-1]), 3),
            "us10y": round(float(fred["us10y"].iloc[-1]), 2),
            "us10y_chg60": round(float(regime_w["us10y_chg60"].iloc[-1]), 2),
            "dxy": round(float(fred["dxy"].iloc[-1]), 2),
            "dxy_chg60_pct": round(float(regime_w["dxy_chg60_pct"].iloc[-1]), 2),
            "gold_macro": round(float(sigs["gold_macro"].iloc[-1]), 3),
            "risk_off": round(float(sigs["risk_off"].iloc[-1]), 3),
        },
        "weekly_dates": [dt.strftime("%Y-%m-%d") for dt in nav_w.index],
        "weekly_nav": {c: [round(float(x), 4) for x in nav_w[c]] for c in nav_w.columns},
        "weekly_dd": {c: [round(float(x), 2) for x in dd_w[c]] for c in dd_w.columns},
    }
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")

    print("\n=== EXTENDED FULL-SAMPLE STATS ===")
    cols = ["full_cagr", "full_vol", "full_sharpe", "full_mdd", "full_t", "full_nw_t", "full_cvar95", "gross_avg", "gross_max"]
    rows = []
    for sid in key_sids + ["V0_True10Vol"]:
        if sid not in results:
            continue
        f = results[sid]["full"]
        rows.append({
            "Strategy": sid, "CAGR%": f["cagr"], "Vol%": f["ann_vol"], "Sharpe": f["sharpe"],
            "MDD%": f["max_dd"], "t": f.get("t_stat"), "NW_t": f.get("nw_tstat_lag5"),
            "CVaR95%": f.get("cvar95_daily"), "Skew": f.get("skew"), "Kurt": f.get("excess_kurt"),
            "GrossAvg": f.get("gross_exp_avg"), "GrossMax": f.get("gross_exp_max"),
            "IS_Shp": results[sid]["is"]["sharpe"], "OOS_Shp": results[sid]["oos"]["sharpe"],
            "OOS_MDD%": results[sid]["oos"]["max_dd"], "OOS_Ret%": results[sid]["oos"]["cagr"],
        })
    print(pd.DataFrame(rows).to_string(index=False))

    print("\n=== STRESS WINDOW RETURNS (%) ===")
    rows = []
    for w in stress_rows:
        row = {"Window": w["id"], "Days": w["days"], "CSI300": w["CSI300_ret"]}
        for sid in ["V0_S6b_Baseline", "V3_Plus_Asym_Basis", "V3_SleeveEq", "V4_CTA_Pro_Final"]:
            row[sid] = w["strategies"][sid]["ret"]
        rows.append(row)
    print(pd.DataFrame(rows).to_string(index=False))

    print("\n=== STRESS SUMMARY ===")
    for sid in ["V0_S6b_Baseline", "V3_Plus_Asym_Basis", "V3_SleeveEq", "V3_True10Vol", "V4_CTA_Pro_Final", "CSI300"]:
        print(sid, json.dumps(stress_summary[sid], ensure_ascii=False))

    print(f"\nSaved {OUT_JSON} in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

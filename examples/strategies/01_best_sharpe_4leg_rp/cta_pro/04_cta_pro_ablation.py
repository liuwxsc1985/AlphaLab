"""
Step 4: Institutional CTA Pro Modular Ablation Study (V0 -> V1 -> V2 -> V3 -> V4)
Zero-Lookahead Strict Scientific Validation:
  - Full: 2010-01-04 ~ 2026-06-18
  - IS:   2010-01-04 ~ 2021-12-31
  - OOS:  2022-01-01 ~ 2026-06-18 (blind validation, no OOS tuning)
  - Execution: T+1 adj_open -> adj_open, 4 bps comm/index, 1 bp bonds, 3 bps roll
  - FRED lag: +2 calendar days for DGS10/T10Y2Y/VIXCLS; +7 calendar days for DTWEXBGS (weekly H.10 release)
  - IH index basis term excluded (SSE50 spot not available in Qlib; trades on trend+breadth only)

Ablation Ladder:
  V0_S6b_Baseline     : Round-1 S6b (55% S3 Comm + 25% Bond Seesaw + 20% Index Basis/Breadth)
  V1_Comm_Upgrade     : + Commodity Alpha Upgrade (Drop noisy XSMOM, strong Carry + Donchian Breakout + OI-Trend Resonance)
  V2_Plus_FRED_Macro  : + FRED Global Macro (US10Y/DXY -> AU/AG/CU/SC; VIX Risk-Off -> Bonds/AU/Index)
  V3_Plus_Asym_Basis  : + Asymmetric Discount-Aware Index Futures (don't fight IC/IM -10%/yr discount on weak shorts)
  V4_CTA_Pro_Final    : + True Independent Sleeve Vol-Equalized Risk Parity (55/28/17) + 20% Deadband + Portfolio Vol Target
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

pd.set_option("future.no_silent_downcasting", True)

FUT_DB = Path(os.environ.get("ALPHALAB_FUTURES_DB", "data/china_futures/china_futures.duckdb"))
WORK_DIR = Path(os.environ.get("ALPHALAB_CTA_DIR", "data/cta_workbench"))
FRED_DIR = Path(os.environ.get("ALPHALAB_FRED_DIR", "data/macro/fred"))
EQ_MKT_PQ = WORK_DIR / "equity_market_signals.parquet"

START_DATE = "2010-01-04"
IS_END = "2021-12-31"
OOS_START = "2022-01-01"
END_DATE = "2026-06-18"

TARGET_VOL = 0.10
DEFAULT_TC_BPS = 4.0
BOND_TC_RATIO = 0.25
DEFAULT_ROLL_BPS = 3.0

COMMODITY_SECTORS = {"黑色系", "有色金属", "贵金属", "能源化工", "建材林木", "农产品", "软商品", "新能源", "航运"}
BOND_SECTORS = {"国债"}
INDEX_SECTORS = {"股指"}
INDEX_SPOT_COL = {"IF": "csi300_close", "IC": "csi500_close", "IM": "csi1000_close"}


def load_fred_strict(cal: pd.DatetimeIndex) -> pd.DataFrame:
    """Load FRED macro series with strict publication-lag shifts (+2d daily, +7d weekly DTWEXBGS)."""
    specs = [
        ("DGS10.csv", "us10y", 2),
        ("DGS2.csv", "us2y", 2),
        ("T10Y2Y.csv", "us_10y2y", 2),
        ("VIXCLS.csv", "vix", 2),
        ("DTWEXBGS.csv", "dxy", 7),
    ]
    out = pd.DataFrame(index=cal)
    for fname, col, lag_days in specs:
        p = FRED_DIR / fname
        df = pd.read_csv(p)
        dcol, vcol = df.columns[0], df.columns[1]
        df[dcol] = pd.to_datetime(df[dcol], errors="coerce")
        df[vcol] = pd.to_numeric(df[vcol], errors="coerce")
        df = df.dropna(subset=[dcol, vcol]).sort_values(dcol)
        df["avail_dt"] = df[dcol] + pd.Timedelta(days=lag_days)
        s = df.set_index("avail_dt")[vcol]
        # Reindex via searchsorted (strictly <= cal date)
        s_idx = s.index.asi8
        c_idx = cal.asi8
        pos = np.searchsorted(s_idx, c_idx, side="right") - 1
        vals = np.where(pos >= 0, s.to_numpy()[np.maximum(pos, 0)], np.nan)
        out[col] = vals
    return out


def load_all_data():
    con = duckdb.connect(str(FUT_DB), read_only=True)
    fut = con.execute("""
        SELECT
            m.trade_date, m.exchange, m.variety, d.variety_name_cn, d.sector,
            m.open, m.high, m.low, m.close,
            m.adj_open, m.adj_high, m.adj_low, m.adj_close,
            m.volume, m.open_interest, m.is_roll_day,
            t.main_sub_spread_pct, t.main_oi_share
        FROM futures_main_continuous m
        JOIN variety_dim d USING (exchange, variety)
        LEFT JOIN v_term_structure t
          ON m.exchange = t.exchange AND m.variety = t.variety AND m.trade_date = t.trade_date
        WHERE m.trade_date >= DATE '2009-01-01' AND m.trade_date <= DATE '2026-06-18'
        ORDER BY m.variety, m.trade_date
    """).fetchdf()
    con.close()

    fut["trade_date"] = pd.to_datetime(fut["trade_date"])
    cal = pd.DatetimeIndex(sorted(fut["trade_date"].unique()))
    vmeta = fut.groupby("variety").agg(
        exchange=("exchange", "first"),
        name_cn=("variety_name_cn", "first"),
        sector=("sector", "first"),
    )
    varieties = sorted(vmeta.index.tolist())

    def piv(col):
        return fut.pivot(index="trade_date", columns="variety", values=col).reindex(index=cal, columns=varieties)

    adj_open = piv("adj_open").astype(float)
    adj_high = piv("adj_high").astype(float)
    adj_low = piv("adj_low").astype(float)
    adj_close = piv("adj_close").astype(float)
    raw_close = piv("close").astype(float)
    vol = piv("volume").astype(float)
    oi = piv("open_interest").astype(float)
    is_roll = piv("is_roll_day").fillna(False).infer_objects(copy=False).astype(bool)
    spread_pct = piv("main_sub_spread_pct").astype(float)

    ret_cc = adj_close.pct_change(fill_method=None)
    ret_oo = (adj_open.shift(-1) / adj_open - 1.0).fillna(adj_close / adj_open - 1.0).clip(-0.25, 0.25)

    vol_20 = ret_cc.ewm(span=20, min_periods=15).std() * np.sqrt(252)
    vol_60 = ret_cc.ewm(span=60, min_periods=30).std() * np.sqrt(252)
    ann_vol = 0.5 * vol_20 + 0.5 * vol_60
    for v in varieties:
        sec = vmeta.loc[v, "sector"]
        floor_v = 0.018 if sec in BOND_SECTORS else (0.10 if sec in INDEX_SECTORS else 0.08)
        ann_vol[v] = ann_vol[v].clip(lower=floor_v)

    med_oi = oi.rolling(20, min_periods=15).median()
    med_vol = vol.rolling(20, min_periods=15).median()
    obs_cnt = adj_close.notna().cumsum()
    eligible = (obs_cnt >= 60) & (med_oi >= 15_000) & (med_vol >= 10_000) & ann_vol.notna()
    for v in varieties:
        if vmeta.loc[v, "exchange"] == "CFFEX":
            eligible[v] = (obs_cnt[v] >= 40) & (med_oi[v] >= 8_000) & (med_vol[v] >= 5_000) & ann_vol[v].notna()

    eq_mkt = pd.read_parquet(EQ_MKT_PQ)
    eq_mkt["trade_date"] = pd.to_datetime(eq_mkt["trade_date"])
    eq_mkt = eq_mkt.set_index("trade_date").reindex(cal).ffill()

    fred = load_fred_strict(cal)

    index_basis = pd.DataFrame(index=cal, columns=varieties, dtype=float)
    for v, scol in INDEX_SPOT_COL.items():
        if v in varieties and scol in eq_mkt.columns:
            spot = eq_mkt[scol]
            index_basis[v] = (spot - raw_close[v]) / spot

    return {
        "cal": cal, "vmeta": vmeta, "varieties": varieties,
        "adj_open": adj_open, "adj_high": adj_high, "adj_low": adj_low, "adj_close": adj_close,
        "raw_close": raw_close, "ret_cc": ret_cc, "ret_oo": ret_oo, "ann_vol": ann_vol,
        "oi": oi, "vol": vol, "eligible": eligible, "is_roll": is_roll, "spread_pct": spread_pct,
        "eq_mkt": eq_mkt, "fred": fred, "index_basis": index_basis,
    }


def compute_all_signals(d: dict) -> dict:
    cal, varieties, vmeta = d["cal"], d["varieties"], d["vmeta"]
    adj_c, adj_h, adj_l = d["adj_close"], d["adj_high"], d["adj_low"]
    ann_vol, oi, elig, spread = d["ann_vol"], d["oi"], d["eligible"], d["spread_pct"]
    eq_mkt, fred, basis = d["eq_mkt"], d["fred"], d["index_basis"]

    comm_vars = [v for v in varieties if vmeta.loc[v, "sector"] in COMMODITY_SECTORS]
    bond_vars = [v for v in varieties if vmeta.loc[v, "sector"] in BOND_SECTORS]
    idx_vars = [v for v in varieties if vmeta.loc[v, "sector"] in INDEX_SECTORS]

    # --- Base TSMOM (20/60/120d) ---
    ts_parts = {}
    for h in (10, 20, 60, 120):
        r_h = adj_c / adj_c.shift(h) - 1.0
        vol_h = ann_vol * np.sqrt(h / 252.0)
        ts_parts[h] = np.tanh((r_h / vol_h).clip(-3.0, 3.0) / 1.2)
    sig_tsmom_v0 = (0.30 * ts_parts[20] + 0.40 * ts_parts[60] + 0.30 * ts_parts[120]).ewm(span=3).mean()

    # --- V0 Commodity signal (exact Round-1 S3) ---
    carry_raw = spread[comm_vars].where(elig[comm_vars])
    carry_rk = ((carry_raw.rank(axis=1, pct=True) - 0.5) * 2.0).ewm(span=5).mean()
    r60_vol = ((adj_c[comm_vars] / adj_c[comm_vars].shift(60) - 1.0) / ann_vol[comm_vars]).where(elig[comm_vars])
    xsmom_rk = ((r60_vol.rank(axis=1, pct=True) - 0.5) * 2.0).ewm(span=5).mean()
    sig_comm_v0 = pd.DataFrame(0.0, index=cal, columns=varieties)
    sig_comm_v0[comm_vars] = 0.55 * sig_tsmom_v0[comm_vars] + 0.45 * (0.60 * carry_rk.fillna(0.0) + 0.40 * xsmom_rk.fillna(0.0))

    # --- V1 Commodity Upgrade ---
    # 1) Multi-horizon Trend (10/20/60/120d) + Donchian Channel Breakout (20d & 55d)
    tsmom_multi = (0.15 * ts_parts[10] + 0.25 * ts_parts[20] + 0.35 * ts_parts[60] + 0.25 * ts_parts[120])
    don_parts = []
    for h in (20, 55):
        hh = adj_h[comm_vars].rolling(h, min_periods=max(10, h // 2)).max()
        ll = adj_l[comm_vars].rolling(h, min_periods=max(10, h // 2)).min()
        rng = (hh - ll).replace(0, np.nan)
        pos = ((adj_c[comm_vars] - ll) / rng - 0.5) * 2.0  # in [-1, 1]
        don_parts.append(pos.clip(-1.0, 1.0))
    sig_don = (0.45 * don_parts[0] + 0.55 * don_parts[1]).ewm(span=3).mean()
    trend_breakout = 0.60 * tsmom_multi[comm_vars] + 0.40 * sig_don

    # 2) Open-Interest Capital Confirmation (OI Resonance)
    # Expanding OI confirms fresh trend conviction; collapsing OI warns of short-covering fakeout
    oi_ratio = np.log(oi[comm_vars].rolling(5, min_periods=3).mean() / oi[comm_vars].rolling(40, min_periods=15).mean())
    oi_z = np.tanh((oi_ratio / 0.25).clip(-2.5, 2.5)).fillna(0.0)
    oi_mult = np.where(oi_z > 0.20, 1.18, np.where(oi_z < -0.25, 0.78, 1.0))
    trend_oi_confirmed = (trend_breakout * oi_mult).clip(-1.2, 1.2)

    # 3) Upgraded Term-Structure Carry (Cross-Sectional Rank + Absolute Backwardation/Contango Conviction)
    carry_ts = np.tanh((carry_raw.rolling(5, min_periods=3).mean() / 4.0).clip(-3.0, 3.0)).fillna(0.0)
    carry_pro = 0.60 * carry_rk.fillna(0.0) + 0.40 * carry_ts

    # Combine V1 Commodity: 52% Trend/Breakout+OI + 48% Carry Pro (dropped noisy XSMOM!)
    sig_comm_v1 = pd.DataFrame(0.0, index=cal, columns=varieties)
    sig_comm_v1[comm_vars] = (0.52 * trend_oi_confirmed + 0.48 * carry_pro).ewm(span=3).mean().clip(-1.2, 1.2)

    # --- V0 Bond & Index signals ---
    risk_off = (
        -0.45 * np.tanh((eq_mkt["csi300_mom_60d"] * 6.0).fillna(0.0))
        - 0.35 * ((eq_mkt["mkt_breadth_ma20"] - 0.50) * 2.5).clip(-1.0, 1.0).fillna(0.0)
        - 0.20 * np.tanh((eq_mkt["cyc_ex_20d"] * 8.0).fillna(0.0))
    ).ewm(span=5).mean()
    sig_bond_v0 = pd.DataFrame(0.0, index=cal, columns=varieties)
    for v in bond_vars:
        sig_bond_v0[v] = (0.65 * sig_tsmom_v0[v] + 0.35 * risk_off).clip(-1.0, 1.0)

    mkt_br = ((eq_mkt["mkt_breadth_ma20"] - 0.45) * 2.5).clip(-1.0, 1.0).fillna(0.0)
    sig_index_v0 = pd.DataFrame(0.0, index=cal, columns=varieties)
    for v in idx_vars:
        b_sig = np.tanh((basis[v].fillna(0.0) * 40.0)).ewm(span=5).mean()
        b_gated = np.where(sig_tsmom_v0[v] < -0.35, np.minimum(b_sig, 0.0), b_sig)
        sig_index_v0[v] = (0.55 * sig_tsmom_v0[v] + 0.25 * mkt_br + 0.20 * b_gated).clip(-1.0, 1.0)

    # --- V2 FRED Global Macro Conditioning (strictly lagged +2d / +7d) ---
    d_us10y_60 = fred["us10y"] - fred["us10y"].shift(60)
    d_dxy_60 = fred["dxy"] / fred["dxy"].shift(60) - 1.0
    # Falling US10Y & falling DXY = bullish tailwind for gold/silver/copper/crude
    gold_macro_tailwind = (
        -0.55 * np.tanh((d_us10y_60 / 0.50).fillna(0.0))
        - 0.45 * np.tanh((d_dxy_60 / 0.03).fillna(0.0))
    ).ewm(span=5).mean()

    # Global VIX stress regime: VIX > 24 AND above its 20d MA
    vix_ma20 = fred["vix"].rolling(20, min_periods=10).mean()
    vix_stress = ((fred["vix"] > 24.0) & (fred["vix"] > vix_ma20)).astype(float).ewm(span=3).mean()

    sig_comm_v2 = sig_comm_v1.copy()
    for v in ["AU", "AG"]:
        if v in sig_comm_v2.columns:
            sig_comm_v2[v] = (0.80 * sig_comm_v1[v] + 0.20 * gold_macro_tailwind + 0.15 * vix_stress).clip(-1.2, 1.2)
    for v in ["CU", "AL", "SC"]:
        if v in sig_comm_v2.columns:
            sig_comm_v2[v] = (0.90 * sig_comm_v1[v] + 0.10 * gold_macro_tailwind).clip(-1.2, 1.2)

    sig_bond_v2 = sig_bond_v0.copy()
    for v in bond_vars:
        # Global VIX stress + falling US10Y boosts China safe-haven treasury duration
        us_rate_bull = -np.tanh((d_us10y_60 / 0.60).fillna(0.0))
        sig_bond_v2[v] = (0.82 * sig_bond_v0[v] + 0.18 * (0.60 * vix_stress + 0.40 * us_rate_bull)).clip(-1.0, 1.0)

    sig_index_v2 = sig_index_v0.copy()
    for v in idx_vars:
        # Cut long equity index exposure during acute global VIX stress
        s_v = sig_index_v0[v]
        sig_index_v2[v] = np.where((s_v > 0) & (vix_stress > 0.5), s_v * 0.60, s_v)

    # --- V3 Asymmetric Discount-Aware Index Futures ---
    sig_index_v3 = pd.DataFrame(0.0, index=cal, columns=varieties)
    for v in idx_vars:
        # Annualized discount proxy (main contract ~2 months to expiry -> *6)
        disc_ann = (basis[v].fillna(0.0) * 6.0).clip(-0.15, 0.25).ewm(span=5).mean()
        carry_long_boost = np.tanh((disc_ann / 0.08).clip(0.0, 3.0))  # >=0 when futures at discount!
        # Base trend + breadth + carry harvest
        raw_s = 0.50 * sig_tsmom_v0[v] + 0.25 * mkt_br + 0.25 * carry_long_boost
        # Asymmetric discount guard: when futures are at >2% annualized discount,
        # dampen shorts by 0.45x UNLESS confirmed bear breakdown (tsmom < -0.45 & breadth < 0.35)
        confirmed_crash = (sig_tsmom_v0[v] < -0.45) & (eq_mkt["mkt_breadth_ma20"].fillna(0.5) < 0.35)
        short_damp = np.where((raw_s < 0) & (disc_ann > 0.02) & (~confirmed_crash), 0.45, 1.0)
        adj_s = raw_s * short_damp
        # Apply VIX shield to longs
        adj_s = np.where((adj_s > 0) & (vix_stress > 0.5), adj_s * 0.60, adj_s)
        sig_index_v3[v] = pd.Series(adj_s, index=cal).clip(-1.0, 1.0)

    return {
        "comm_v0": sig_comm_v0, "bond_v0": sig_bond_v0, "idx_v0": sig_index_v0,
        "comm_v1": sig_comm_v1,
        "comm_v2": sig_comm_v2, "bond_v2": sig_bond_v2, "idx_v2": sig_index_v2,
        "idx_v3": sig_index_v3,
        "vix_stress": vix_stress, "gold_macro": gold_macro_tailwind, "risk_off": risk_off,
    }


def build_sleeve_weights(signal: pd.DataFrame, d: dict, allowed_sectors: set[str], equalize_sleeve_vol: bool = False) -> pd.DataFrame:
    elig, vol, vmeta, cal, varieties = d["eligible"], d["ann_vol"], d["vmeta"], d["cal"], d["varieties"]
    active_vars = [v for v in varieties if vmeta.loc[v, "sector"] in allowed_sectors]
    el = elig[active_vars].copy()
    sig = signal[active_vars].fillna(0.0).where(el, 0.0)
    vl = vol[active_vars]

    sec_to_vars: dict[str, list[str]] = {}
    for v in active_vars:
        sec_to_vars.setdefault(vmeta.loc[v, "sector"], []).append(v)

    raw_w = pd.DataFrame(0.0, index=cal, columns=varieties)
    sec_active = {s: (el[sv].sum(axis=1) > 0).astype(float) for s, sv in sec_to_vars.items()}
    n_secs = sum(sec_active.values()).replace(0, np.nan)
    div_mult = np.sqrt(n_secs)

    for sec, sv in sec_to_vars.items():
        cnt = el[sv].sum(axis=1).replace(0, np.nan)
        per_var_risk = ((div_mult / n_secs) / cnt).fillna(0.0)
        cap = 3.50 if sec in BOND_SECTORS else (0.90 if sec in INDEX_SECTORS else 0.50)
        for v in sv:
            w_v = (sig[v] * per_var_risk * (TARGET_VOL / vl[v])).fillna(0.0).clip(-cap, cap)
            raw_w[v] = w_v.where(el[v], 0.0)

    if equalize_sleeve_vol:
        # Strictly causal 60d sleeve vol equalization (lagged 1 full day!)
        ret_oo = d["ret_oo"].fillna(0.0)
        sl_ret = (raw_w.shift(1).fillna(0.0) * ret_oo).sum(axis=1)
        sl_vol = (sl_ret.rolling(60, min_periods=20).std() * np.sqrt(252)).shift(1)
        sl_scale = (TARGET_VOL / sl_vol).clip(0.40, 2.50).fillna(1.0)
        raw_w = raw_w.mul(sl_scale, axis=0)
        # Re-enforce individual caps after sleeve scaling
        for v in active_vars:
            sec = vmeta.loc[v, "sector"]
            cap = 4.00 if sec in BOND_SECTORS else (1.10 if sec in INDEX_SECTORS else 0.60)
            raw_w[v] = raw_w[v].clip(-cap, cap)

    return raw_w


def apply_deadband(w_df: pd.DataFrame, deadband: float) -> pd.DataFrame:
    if deadband <= 0:
        return w_df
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


def run_backtest(raw_w: pd.DataFrame, d: dict, tc_bps: float = DEFAULT_TC_BPS, roll_bps: float = DEFAULT_ROLL_BPS, deadband: float = 0.15, vol_cap: float = 3.00, vol_floor: float = 0.35) -> dict:
    ret_oo, is_roll, vmeta, cal = d["ret_oo"].fillna(0.0), d["is_roll"], d["vmeta"], d["cal"]

    # Causal 60d portfolio vol target (strictly lagged 1 day!)
    port_r_raw = (raw_w.shift(1).fillna(0.0) * ret_oo).sum(axis=1)
    vol_causal = (port_r_raw.rolling(60, min_periods=20).std() * np.sqrt(252)).shift(1)
    scale = (TARGET_VOL / vol_causal).clip(vol_floor, vol_cap).fillna(1.0)
    w_scaled = raw_w.mul(scale, axis=0)
    w_buf = apply_deadband(w_scaled, deadband)

    w_exec = w_buf.shift(1).fillna(0.0)
    gross_exp = w_exec.abs().sum(axis=1)
    to_mat = (w_exec - w_exec.shift(1).fillna(0.0)).abs()
    daily_to = to_mat.sum(axis=1)

    tc_vec = np.array([(tc_bps * BOND_TC_RATIO if vmeta.loc[v, "sector"] in BOND_SECTORS else tc_bps) / 1e4 for v in w_exec.columns])
    roll_vec = np.array([(roll_bps * BOND_TC_RATIO if vmeta.loc[v, "sector"] in BOND_SECTORS else roll_bps) / 1e4 for v in w_exec.columns])

    daily_tc = pd.Series(to_mat.to_numpy() @ tc_vec, index=cal)
    daily_rc = pd.Series(np.where(is_roll.to_numpy(), np.abs(w_exec.to_numpy()), 0.0) @ roll_vec, index=cal)

    gross_r = (w_exec * ret_oo).sum(axis=1)
    net_r = gross_r - daily_tc - daily_rc

    mask = (cal >= START_DATE) & (cal <= END_DATE)
    w_eval = w_exec.loc[mask]
    r_oo_eval = ret_oo.loc[mask]

    # Sleeve attribution (Commodities vs Bonds vs Index)
    sleeve_attr = {}
    for sname, sset in [("商品 Commodities", COMMODITY_SECTORS), ("国债 Bonds", BOND_SECTORS), ("股指 Index", INDEX_SECTORS)]:
        sv = [v for v in vmeta.index if vmeta.loc[v, "sector"] in sset]
        sr = (w_eval[sv] * r_oo_eval[sv]).sum(axis=1)
        sleeve_attr[sname] = {
            "full_cum": round(float(sr.sum() * 100), 2),
            "is_cum": round(float(sr.loc[:IS_END].sum() * 100), 2),
            "oos_cum": round(float(sr.loc[OOS_START:].sum() * 100), 2),
        }

    return {
        "net_ret": net_r.loc[mask],
        "gross_ret": gross_r.loc[mask],
        "turnover": daily_to.loc[mask],
        "cost": (daily_tc + daily_rc).loc[mask],
        "gross_exposure": gross_exp.loc[mask],
        "w_latest": w_buf.iloc[-1],
        "sleeve_attr": sleeve_attr,
    }


def calc_metrics(r: pd.Series, to: pd.Series, cost: pd.Series, csi_r: pd.Series) -> dict:
    n = len(r)
    nav = (1.0 + r).cumprod()
    yrs = n / 252.0
    cagr = float(nav.iloc[-1] ** (1.0 / yrs) - 1.0) if nav.iloc[-1] > 0 else -1.0
    vol = float(r.std() * np.sqrt(252))
    sharpe = float((r.mean() * 252) / vol) if vol > 0 else 0.0
    down = r[r < 0].std() * np.sqrt(252)
    sortino = float((r.mean() * 252) / down) if down > 0 else 0.0
    mdd = float((nav / nav.cummax() - 1.0).min())
    calmar = float(cagr / abs(mdd)) if mdd < 0 else 0.0
    m_ret = (1.0 + r).resample("ME").prod() - 1.0
    win_m = float((m_ret > 0).mean())
    csi_a = csi_r.reindex(r.index).fillna(0.0)
    corr_csi = float(r.corr(csi_a))
    csi_m = (1.0 + csi_a).resample("ME").prod() - 1.0
    crisis_m = float(m_ret.reindex(csi_m[csi_m < -0.03].index).mean())
    return {
        "total_ret": round(float((nav.iloc[-1] - 1.0) * 100), 2),
        "cagr": round(cagr * 100, 2),
        "ann_vol": round(vol * 100, 2),
        "sharpe": round(sharpe, 3),
        "sortino": round(sortino, 3),
        "max_dd": round(mdd * 100, 2),
        "calmar": round(calmar, 3),
        "win_month": round(win_m * 100, 1),
        "ann_turnover": round(float(to.mean() * 252), 2),
        "ann_cost_pct": round(float(cost.mean() * 252 * 100), 2),
        "corr_csi300": round(corr_csi, 3),
        "crisis_month_avg": round(crisis_m * 100, 2),
    }


def main():
    t0 = time.time()
    print("[1/4] Loading Futures DuckDB + Equity Macro + Strictly Lagged FRED Macro...")
    d = load_all_data()
    sigs = compute_all_signals(d)
    csi_r = d["eq_mkt"]["csi300_ret"].loc[START_DATE:END_DATE].fillna(0.0)

    print("[2/4] Building V0 -> V4 Modular Ablation Ladder...")
    # Raw sleeve weights (without sleeve vol equalization for V0..V3 to match V0 apples-to-apples)
    wc_v0 = build_sleeve_weights(sigs["comm_v0"], d, COMMODITY_SECTORS, False)
    wb_v0 = build_sleeve_weights(sigs["bond_v0"], d, BOND_SECTORS, False)
    wi_v0 = build_sleeve_weights(sigs["idx_v0"], d, INDEX_SECTORS, False)

    wc_v1 = build_sleeve_weights(sigs["comm_v1"], d, COMMODITY_SECTORS, False)
    wc_v2 = build_sleeve_weights(sigs["comm_v2"], d, COMMODITY_SECTORS, False)
    wb_v2 = build_sleeve_weights(sigs["bond_v2"], d, BOND_SECTORS, False)
    wi_v2 = build_sleeve_weights(sigs["idx_v2"], d, INDEX_SECTORS, False)
    wi_v3 = build_sleeve_weights(sigs["idx_v3"], d, INDEX_SECTORS, False)

    # Equalized sleeve weights for V4 Pro Final
    wc_v4 = build_sleeve_weights(sigs["comm_v2"], d, COMMODITY_SECTORS, True)
    wb_v4 = build_sleeve_weights(sigs["bond_v2"], d, BOND_SECTORS, True)
    wi_v4 = build_sleeve_weights(sigs["idx_v3"], d, INDEX_SECTORS, True)

    w_v0 = 0.55 * wc_v0 + 0.25 * wb_v0 + 0.20 * wi_v0
    w_v1 = 0.55 * wc_v1 + 0.25 * wb_v0 + 0.20 * wi_v0
    w_v2 = 0.55 * wc_v2 + 0.25 * wb_v2 + 0.20 * wi_v2
    w_v3 = 0.55 * wc_v2 + 0.25 * wb_v2 + 0.20 * wi_v3
    w_v4 = 0.55 * wc_v4 + 0.28 * wb_v4 + 0.17 * wi_v4
    # Standalone Commodity Pro sleeve (for direct comparison against V0 S3)
    w_comm_pro = wc_v2

    strats = [
        ("V0_S6b_Baseline", "V0 原版 S6b 基线", w_v0, 0.15),
        ("V1_Comm_Upgrade", "V1 +商品升级(CarryPro+突破+OI共振)", w_v1, 0.15),
        ("V2_Plus_FRED_Macro", "V2 +FRED宏观(美债/美元/VIX风控)", w_v2, 0.15),
        ("V3_Plus_Asym_Basis", "V3 +股指非对称贴水收割", w_v3, 0.15),
        ("V4_CTA_Pro_Final", "V4 终极版(三引擎等波风平+20%缓冲)", w_v4, 0.20),
        ("V4_Comm_Only_Pro", "对照: 仅商品端 Pro (无股债)", w_comm_pro, 0.20),
    ]

    results = {}
    nav_df = pd.DataFrame(index=csi_r.index)
    dd_df = pd.DataFrame(index=csi_r.index)

    # CSI300 benchmark
    csi_nav = (1.0 + csi_r).cumprod()
    nav_df["CSI300"] = csi_nav
    dd_df["CSI300"] = csi_nav / csi_nav.cummax() - 1.0
    z_s = pd.Series(0.0, index=csi_r.index)
    results["CSI300"] = {
        "label": "沪深300 现货基准",
        "full": calc_metrics(csi_r, z_s, z_s, csi_r),
        "is": calc_metrics(csi_r.loc[:IS_END], z_s.loc[:IS_END], z_s.loc[:IS_END], csi_r),
        "oos": calc_metrics(csi_r.loc[OOS_START:], z_s.loc[OOS_START:], z_s.loc[OOS_START:], csi_r),
        "yearly": {str(y): round(float(((1 + g).prod() - 1) * 100), 2) for y, g in csi_r.groupby(csi_r.index.year)},
        "sleeve_attr": {},
    }

    latest_v4_positions = []
    for sid, label, w_mat, db in strats:
        bt = run_backtest(w_mat, d, tc_bps=DEFAULT_TC_BPS, roll_bps=DEFAULT_ROLL_BPS, deadband=db)
        r, to, cost = bt["net_ret"], bt["turnover"], bt["cost"]
        nav = (1.0 + r).cumprod()
        nav_df[sid] = nav
        dd_df[sid] = nav / nav.cummax() - 1.0
        results[sid] = {
            "label": label,
            "full": calc_metrics(r, to, cost, csi_r),
            "is": calc_metrics(r.loc[:IS_END], to.loc[:IS_END], cost.loc[:IS_END], csi_r),
            "oos": calc_metrics(r.loc[OOS_START:], to.loc[OOS_START:], cost.loc[OOS_START:], csi_r),
            "yearly": {str(y): round(float(((1 + g).prod() - 1) * 100), 2) for y, g in r.groupby(r.index.year)},
            "sleeve_attr": bt["sleeve_attr"],
        }
        if sid == "V4_CTA_Pro_Final":
            wl = bt["w_latest"]
            vmeta = d["vmeta"]
            for v, wv in wl.items():
                if abs(wv) >= 0.01:
                    latest_v4_positions.append({
                        "variety": v,
                        "name_cn": str(vmeta.loc[v, "name_cn"]),
                        "sector": str(vmeta.loc[v, "sector"]),
                        "weight_pct": round(float(wv * 100), 2),
                        "direction": "LONG" if wv > 0 else "SHORT",
                    })
            latest_v4_positions.sort(key=lambda x: -abs(x["weight_pct"]))

    print("\n=== V0 -> V4 ABLATION LADDER (10% Target Vol, 4bps Comm/Idx + 1bp Bond + 3bps Roll) ===")
    rows = []
    for sid, info in results.items():
        f, i_s, oos = info["full"], info["is"], info["oos"]
        rows.append({
            "Strategy": sid,
            "Full_CAGR%": f["cagr"],
            "Vol%": f["ann_vol"],
            "Full_Shp": f["sharpe"],
            "Full_MDD%": f["max_dd"],
            "Calmar": f["calmar"],
            "IS_Shp": i_s["sharpe"],
            "OOS_CAGR%": oos["cagr"],
            "OOS_Shp": oos["sharpe"],
            "OOS_MDD%": oos["max_dd"],
            "Cost%": f["ann_cost_pct"],
            "CorrCSI": f["corr_csi300"],
            "CrisisMo%": f["crisis_month_avg"],
        })
    print(pd.DataFrame(rows).to_string(index=False))

    print("\n[3/4] Cost Sensitivity & Stress Regimes for V0 vs V4...")
    cost_sens = []
    for sid, w_mat, db in [("V0_S6b_Baseline", w_v0, 0.15), ("V4_CTA_Pro_Final", w_v4, 0.20)]:
        for tc in (0.0, 4.0, 8.0, 12.0):
            bt = run_backtest(w_mat, d, tc_bps=tc, roll_bps=DEFAULT_ROLL_BPS if tc > 0 else 0.0, deadband=db)
            r = bt["net_ret"]
            mf = calc_metrics(r, bt["turnover"], bt["cost"], csi_r)
            mo = calc_metrics(r.loc[OOS_START:], bt["turnover"].loc[OOS_START:], bt["cost"].loc[OOS_START:], csi_r)
            cost_sens.append({
                "strategy": sid, "tc_bps": tc,
                "full_cagr": mf["cagr"], "full_sharpe": mf["sharpe"],
                "oos_cagr": mo["cagr"], "oos_sharpe": mo["sharpe"],
                "ann_cost_pct": mf["ann_cost_pct"],
            })
    print(pd.DataFrame(cost_sens).to_string(index=False))

    # Print V4 sleeve attribution & top 12 latest positions (2026-06-18)
    print("\n--- V4 Sleeve Attribution (Cumulative Uncompounded %) ---")
    print(json.dumps(results["V4_CTA_Pro_Final"]["sleeve_attr"], ensure_ascii=False, indent=2))
    print("\n--- V4 Latest Target Positions (2026-06-18, Top 12 by |Weight|) ---")
    print(pd.DataFrame(latest_v4_positions[:12]).to_string(index=False))

    print("\n[4/4] Saving cta_pro_results.json ...")
    nav_w = nav_df.resample("W-FRI").last().dropna(how="all")
    dd_w = (dd_df * 100.0).resample("W-FRI").min().dropna(how="all")

    payload = {
        "meta": {
            "start_date": START_DATE, "is_end": IS_END, "oos_start": OOS_START, "end_date": END_DATE,
            "target_vol_pct": TARGET_VOL * 100, "tc_bps": DEFAULT_TC_BPS, "bond_tc_bps": DEFAULT_TC_BPS * BOND_TC_RATIO,
            "roll_bps": DEFAULT_ROLL_BPS, "fred_lag": "VIX/US10Y +2d, DXY +7d",
        },
        "strategies": results,
        "cost_sensitivity": cost_sens,
        "latest_positions": latest_v4_positions[:20],
        "weekly_dates": [dt.strftime("%Y-%m-%d") for dt in nav_w.index],
        "weekly_nav": {c: [round(float(x), 4) for x in nav_w[c]] for c in nav_w.columns},
        "weekly_dd": {c: [round(float(x), 2) for x in dd_w[c]] for c in dd_w.columns},
    }
    (WORK_DIR / "cta_pro_results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    nav_df.to_parquet(WORK_DIR / "cta_pro_daily_nav.parquet", compression="zstd")
    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

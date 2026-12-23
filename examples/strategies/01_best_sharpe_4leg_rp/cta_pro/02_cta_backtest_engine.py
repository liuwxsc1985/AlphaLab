"""
Step 2: Strict Institutional Equity-Linked CTA Backtest Engine & Ablation Study
Period:
  - Full: 2010-01-04 ~ 2026-06-18 (~16.5 years)
  - In-Sample (IS):  2010-01-04 ~ 2021-12-31 (12 years)
  - Out-of-Sample (OOS): 2022-01-01 ~ 2026-06-18 (4.5 years)

Execution Rules (Zero Lookahead, Identical Across All Strategies):
  - Signals & weights computed strictly from data <= close(t).
  - Executed at open(t+1), realizing exact adjusted open-to-open return:
    r_oo(t+1) = adj_open(t+2) / adj_open(t+1) - 1.
  - Transaction cost + slippage:
      * Commodities & Stock Index: 4 bps one-way (8 bps round-trip)
      * Treasury Futures (T/TF/TL/TS): 1 bp one-way (exchange fee ~0.03 bps + 1 tick ~0.5 bps)
      * Explicit contract roll cost: 3 bps (1 bp bonds) on roll days while holding position.
  - Uniform institutional rebalance buffer (15% no-trade deadband) across all strategies.
  - Dynamic liquidity filter: trailing 20d median OI >= 15k & vol >= 10k (CFFEX: 8k OI / 5k vol) & >=60d history.
  - Sector-balanced inverse-volatility risk parity, scaled to 10% target annual vol
    using strictly causal 60d trailing realized portfolio volatility (lagged 1 day).
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

pd.set_option("future.no_silent_downcasting", True)

FUT_DB = Path(os.environ.get("ALPHALAB_FUTURES_DB", "data/china_futures/china_futures.duckdb"))
WORK_DIR = Path(os.environ.get("ALPHALAB_CTA_DIR", "data/cta_workbench"))
EQ_SEC_PQ = WORK_DIR / "equity_sector_signals.parquet"
EQ_MKT_PQ = WORK_DIR / "equity_market_signals.parquet"

START_DATE = "2010-01-04"
IS_END = "2021-12-31"
OOS_START = "2022-01-01"
END_DATE = "2026-06-18"

TARGET_VOL = 0.10
DEFAULT_TC_BPS = 4.0       # commodities & index one-way fee + slippage
BOND_TC_RATIO = 0.25       # treasury futures = 1 bp at 4 bps base
DEFAULT_ROLL_BPS = 3.0     # explicit contract roll cost
REBAL_DEADBAND = 0.15      # ignore tiny daily weight jitters < 15% of current/target

COMMODITY_SECTORS = {"黑色系", "有色金属", "贵金属", "能源化工", "建材林木", "农产品", "软商品", "新能源", "航运"}
BOND_SECTORS = {"国债"}
INDEX_SECTORS = {"股指"}

INDEX_SPOT_COL = {
    "IF": "csi300_close",
    "IC": "csi500_close",
    "IM": "csi1000_close",
    "IH": "csi300_close",
}


def load_data():
    con = duckdb.connect(str(FUT_DB), read_only=True)
    fut = con.execute("""
        SELECT
            m.trade_date,
            m.exchange,
            m.variety,
            d.variety_name_cn,
            d.sector,
            m.open,
            m.close,
            m.adj_open,
            m.adj_close,
            m.volume,
            m.open_interest,
            m.is_roll_day,
            m.roll_return,
            t.main_sub_spread_pct
        FROM futures_main_continuous m
        JOIN variety_dim d USING (exchange, variety)
        LEFT JOIN v_term_structure t
          ON m.exchange = t.exchange AND m.variety = t.variety AND m.trade_date = t.trade_date
        WHERE m.trade_date >= DATE '2009-01-01' AND m.trade_date <= DATE '2026-06-18'
        ORDER BY m.variety, m.trade_date
    """).fetchdf()
    con.close()

    fut["trade_date"] = pd.to_datetime(fut["trade_date"])
    eq_sec = pd.read_parquet(EQ_SEC_PQ)
    eq_sec["trade_date"] = pd.to_datetime(eq_sec["trade_date"])
    eq_mkt = pd.read_parquet(EQ_MKT_PQ)
    eq_mkt["trade_date"] = pd.to_datetime(eq_mkt["trade_date"])
    return fut, eq_sec, eq_mkt


def prepare_panels(fut: pd.DataFrame, eq_sec: pd.DataFrame, eq_mkt: pd.DataFrame):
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
    adj_close = piv("adj_close").astype(float)
    raw_close = piv("close").astype(float)
    vol = piv("volume").astype(float)
    oi = piv("open_interest").astype(float)
    is_roll = piv("is_roll_day").fillna(False).infer_objects(copy=False).astype(bool)
    spread_pct = piv("main_sub_spread_pct").astype(float)

    ret_cc = adj_close.pct_change(fill_method=None)
    ret_oo = (adj_open.shift(-1) / adj_open - 1.0).fillna(adj_close / adj_open - 1.0)
    ret_oo = ret_oo.clip(-0.25, 0.25)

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

    eq_mkt_i = eq_mkt.set_index("trade_date").reindex(cal).ffill()

    sec_pivs = {}
    for col in ["sec_mom_10d", "sec_mom_20d", "sec_mom_60d", "sec_ex_mom_20d", "sec_ex_mom_60d",
                "sec_ex_z_20d", "sec_ex_z_60d", "sec_breadth_ma20", "sec_amt_ratio"]:
        p = eq_sec.pivot(index="trade_date", columns="sector", values=col).reindex(cal).ffill()
        vdf = pd.DataFrame(index=cal, columns=varieties, dtype=float)
        for v in varieties:
            sec = vmeta.loc[v, "sector"]
            if sec in p.columns:
                vdf[v] = p[sec]
        sec_pivs[col] = vdf

    index_basis = pd.DataFrame(index=cal, columns=varieties, dtype=float)
    for v, scol in INDEX_SPOT_COL.items():
        if v in varieties and scol in eq_mkt_i.columns:
            spot = eq_mkt_i[scol]
            index_basis[v] = (spot - raw_close[v]) / spot

    return {
        "cal": cal,
        "vmeta": vmeta,
        "varieties": varieties,
        "adj_open": adj_open,
        "adj_close": adj_close,
        "raw_close": raw_close,
        "ret_cc": ret_cc,
        "ret_oo": ret_oo,
        "ann_vol": ann_vol,
        "eligible": eligible,
        "is_roll": is_roll,
        "spread_pct": spread_pct,
        "eq_mkt": eq_mkt_i,
        "eq_sec": sec_pivs,
        "index_basis": index_basis,
    }


def compute_signals(data: dict):
    adj_close = data["adj_close"]
    ann_vol = data["ann_vol"]
    eligible = data["eligible"]
    spread_pct = data["spread_pct"]
    vmeta = data["vmeta"]
    eq_sec = data["eq_sec"]
    eq_mkt = data["eq_mkt"]
    index_basis = data["index_basis"]
    cal = data["cal"]
    varieties = data["varieties"]

    # 1. Pure Futures TSMOM (20/60/120d vol-scaled trend, smoothed 3d)
    tsmom_parts = []
    for h in (20, 60, 120):
        r_h = adj_close / adj_close.shift(h) - 1.0
        vol_h = ann_vol * np.sqrt(h / 252.0)
        z_h = (r_h / vol_h).clip(-3.0, 3.0)
        tsmom_parts.append(np.tanh(z_h / 1.2))
    sig_tsmom = (0.30 * tsmom_parts[0] + 0.40 * tsmom_parts[1] + 0.30 * tsmom_parts[2]).ewm(span=3).mean()

    # 2. Pure Futures Term Structure Carry & XSMOM (Commodities)
    comm_vars = [v for v in varieties if vmeta.loc[v, "sector"] in COMMODITY_SECTORS]
    carry_raw = spread_pct[comm_vars].where(eligible[comm_vars])
    carry_rank = carry_raw.rank(axis=1, pct=True)
    sig_carry_comm = ((carry_rank - 0.5) * 2.0).ewm(span=5).mean()

    r60_vol = ((adj_close[comm_vars] / adj_close[comm_vars].shift(60) - 1.0) / ann_vol[comm_vars]).where(eligible[comm_vars])
    xsmom_rank = r60_vol.rank(axis=1, pct=True)
    sig_xsmom_comm = ((xsmom_rank - 0.5) * 2.0).ewm(span=5).mean()

    sig_carry_xsmom = pd.DataFrame(0.0, index=cal, columns=varieties)
    sig_carry_xsmom[comm_vars] = 0.60 * sig_carry_comm.fillna(0.0) + 0.40 * sig_xsmom_comm.fillna(0.0)

    # 3. Pure Commodity Blend (S3)
    sig_comm_blend = pd.DataFrame(0.0, index=cal, columns=varieties)
    sig_comm_blend[comm_vars] = 0.55 * sig_tsmom[comm_vars] + 0.45 * sig_carry_xsmom[comm_vars]

    # 4. A-Share Industry-Chain Signal (ZERO futures prices used)
    ex_z = 0.55 * eq_sec["sec_ex_z_20d"] + 0.45 * eq_sec["sec_ex_z_60d"]
    abs_m = np.tanh((eq_sec["sec_mom_20d"] * 6.0 + eq_sec["sec_mom_60d"] * 3.5) / 2.0)
    br_sig = ((eq_sec["sec_breadth_ma20"] - 0.50) * 2.5).clip(-1.0, 1.0)
    amt_boost = eq_sec["sec_amt_ratio"].clip(0.7, 1.5)
    eq_raw_comm = (0.45 * np.tanh(ex_z / 1.2) + 0.30 * abs_m + 0.25 * br_sig) * (0.85 + 0.15 * amt_boost)
    sig_eq_chain = eq_raw_comm.clip(-1.0, 1.0).ewm(span=3).mean()

    # 5. Equity-Enhanced Commodity CTA (S5 - same fixed textbook rule, no OOS peeking!)
    s3_c = sig_comm_blend[comm_vars]
    eq_c = sig_eq_chain[comm_vars].fillna(0.0)
    agree = np.sign(s3_c) * eq_c
    res_scale = np.where(agree > 0.25, 1.15, np.where(agree < -0.25, 0.60, 1.0))
    sig_comm_eq_enh = pd.DataFrame(0.0, index=cal, columns=varieties)
    sig_comm_eq_enh[comm_vars] = ((0.70 * s3_c + 0.30 * eq_c) * res_scale).clip(-1.2, 1.2)

    # 6. Financial Futures: Pure vs Equity-Macro Enhanced
    bond_vars = [v for v in varieties if vmeta.loc[v, "sector"] in BOND_SECTORS]
    idx_vars = [v for v in varieties if vmeta.loc[v, "sector"] in INDEX_SECTORS]

    sig_bond_pure = pd.DataFrame(0.0, index=cal, columns=varieties)
    sig_index_pure = pd.DataFrame(0.0, index=cal, columns=varieties)
    for v in bond_vars:
        sig_bond_pure[v] = sig_tsmom[v]
    for v in idx_vars:
        sig_index_pure[v] = sig_tsmom[v]

    # Equity-Macro Enhanced Bonds (65% Bond TSMOM + 35% A-Share Risk-Off Seesaw)
    risk_off = (
        -0.45 * np.tanh((eq_mkt["csi300_mom_60d"] * 6.0).fillna(0.0))
        - 0.35 * ((eq_mkt["mkt_breadth_ma20"] - 0.50) * 2.5).clip(-1.0, 1.0).fillna(0.0)
        - 0.20 * np.tanh((eq_mkt["cyc_ex_20d"] * 8.0).fillna(0.0))
    ).ewm(span=5).mean()
    sig_bond_eq = pd.DataFrame(0.0, index=cal, columns=varieties)
    for v in bond_vars:
        sig_bond_eq[v] = (0.65 * sig_tsmom[v] + 0.35 * risk_off).clip(-1.0, 1.0)

    # Equity-Macro Enhanced Index (55% Index TSMOM + 25% Market Breadth + 20% Real Spot-Futures Basis Carry)
    mkt_br = ((eq_mkt["mkt_breadth_ma20"] - 0.45) * 2.5).clip(-1.0, 1.0).fillna(0.0)
    sig_index_eq = pd.DataFrame(0.0, index=cal, columns=varieties)
    for v in idx_vars:
        b_sig = np.tanh((index_basis[v].fillna(0.0) * 40.0)).ewm(span=5).mean()
        b_gated = np.where(sig_tsmom[v] < -0.35, np.minimum(b_sig, 0.0), b_sig)
        sig_index_eq[v] = (0.55 * sig_tsmom[v] + 0.25 * mkt_br + 0.20 * b_gated).clip(-1.0, 1.0)

    return {
        "tsmom": sig_tsmom,
        "carry_xsmom": sig_carry_xsmom,
        "comm_blend": sig_comm_blend,
        "eq_chain": sig_eq_chain,
        "comm_eq_enh": sig_comm_eq_enh,
        "bond_pure": sig_bond_pure,
        "index_pure": sig_index_pure,
        "bond_eq": sig_bond_eq,
        "index_eq": sig_index_eq,
        "carry_raw": carry_raw,
        "r60_vol": r60_vol,
    }


def build_weights_sector_rp(signal: pd.DataFrame, data: dict, allowed_sectors: set[str]) -> pd.DataFrame:
    """
    Sector-balanced inverse-volatility weights scaled by diversification multiplier sqrt(N_sectors)
    so raw unscaled sleeve vol sits right near TARGET_VOL (10%) before causal vol targeting.
    """
    eligible = data["eligible"]
    ann_vol = data["ann_vol"]
    vmeta = data["vmeta"]
    cal = data["cal"]
    varieties = data["varieties"]

    active_vars = [v for v in varieties if vmeta.loc[v, "sector"] in allowed_sectors]
    elig = eligible[active_vars].copy()
    sig = signal[active_vars].fillna(0.0).where(elig, 0.0)
    vol = ann_vol[active_vars]

    sec_to_vars: dict[str, list[str]] = {}
    for v in active_vars:
        sec_to_vars.setdefault(vmeta.loc[v, "sector"], []).append(v)

    raw_w = pd.DataFrame(0.0, index=cal, columns=varieties)
    sec_active_flags = {sec: (elig[svars].sum(axis=1) > 0).astype(float) for sec, svars in sec_to_vars.items()}
    n_active_secs = sum(sec_active_flags.values()).replace(0, np.nan)
    # Diversification multiplier (~sqrt(N_sectors)) so raw sleeve vol lands near ~10%
    div_mult = np.sqrt(n_active_secs)

    for sec, svars in sec_to_vars.items():
        cnt = elig[svars].sum(axis=1).replace(0, np.nan)
        per_var_risk = ((div_mult / n_active_secs) / cnt).fillna(0.0)
        for v in svars:
            cap = 3.00 if sec in BOND_SECTORS else (0.80 if sec in INDEX_SECTORS else 0.50)
            w_v = (sig[v] * per_var_risk * (TARGET_VOL / vol[v])).fillna(0.0).clip(-cap, cap)
            raw_w[v] = w_v.where(elig[v], 0.0)

    return raw_w


def apply_deadband(w_df: pd.DataFrame, deadband: float = REBAL_DEADBAND) -> pd.DataFrame:
    """Apply uniform institutional no-trade deadband strictly causally along time."""
    if deadband <= 0:
        return w_df
    arr = w_df.to_numpy(dtype=np.float64, copy=True)
    out = np.zeros_like(arr)
    out[0] = arr[0]
    for t in range(1, arr.shape[0]):
        prev = out[t - 1]
        targ = arr[t]
        # Force exact 0 when target exits eligibility (targ == 0)
        exit_mask = targ == 0.0
        denom = np.maximum(np.abs(targ), np.abs(prev))
        diff = np.abs(targ - prev)
        trade_mask = exit_mask | (denom == 0.0) | (diff >= deadband * denom)
        out[t] = np.where(trade_mask, targ, prev)
    return pd.DataFrame(out, index=w_df.index, columns=w_df.columns)


def run_backtest(
    raw_w: pd.DataFrame,
    data: dict,
    tc_bps: float = DEFAULT_TC_BPS,
    roll_bps: float = DEFAULT_ROLL_BPS,
    target_vol: float = TARGET_VOL,
) -> dict:
    ret_oo = data["ret_oo"].fillna(0.0)
    is_roll = data["is_roll"]
    vmeta = data["vmeta"]
    cal = data["cal"]

    # Step 1: Unscaled portfolio return at T+1 open using raw_w(t)
    w_exec_raw = raw_w.shift(1).fillna(0.0)
    port_ret_raw = (w_exec_raw * ret_oo).sum(axis=1)

    # Step 2: Strictly causal 60d vol targeting (lagged 1 full day -> ZERO lookahead!)
    realized_vol = port_ret_raw.rolling(60, min_periods=20).std() * np.sqrt(252)
    vol_causal = realized_vol.shift(1)
    scale = (target_vol / vol_causal).clip(0.35, 3.00).fillna(1.0)
    w_scaled = raw_w.mul(scale, axis=0)

    # Step 3: Uniform no-trade deadband to eliminate tiny daily micro-rebalances
    w_buffered = apply_deadband(w_scaled, REBAL_DEADBAND)

    # Step 4: Strict T+1 open execution & asset-class-realistic costs
    w_exec = w_buffered.shift(1).fillna(0.0)
    w_prev = w_exec.shift(1).fillna(0.0)
    turnover_mat = (w_exec - w_prev).abs()
    daily_turnover = turnover_mat.sum(axis=1)

    # Asset-class cost vector (Treasury futures = 0.25x commodity bps -> 1 bp at 4 bps base)
    tc_vec = np.array([
        (tc_bps * BOND_TC_RATIO if vmeta.loc[v, "sector"] in BOND_SECTORS else tc_bps) / 1e4
        for v in w_exec.columns
    ], dtype=np.float64)
    roll_vec = np.array([
        (roll_bps * BOND_TC_RATIO if vmeta.loc[v, "sector"] in BOND_SECTORS else roll_bps) / 1e4
        for v in w_exec.columns
    ], dtype=np.float64)

    daily_tc_cost = pd.Series(turnover_mat.to_numpy() @ tc_vec, index=cal)
    roll_mat = np.where(is_roll.to_numpy(), np.abs(w_exec.to_numpy()), 0.0)
    daily_roll_cost = pd.Series(roll_mat @ roll_vec, index=cal)

    gross_ret = (w_exec * ret_oo).sum(axis=1)
    net_ret = gross_ret - daily_tc_cost - daily_roll_cost

    mask = (cal >= START_DATE) & (cal <= END_DATE)
    net_r = net_ret.loc[mask]
    gross_r = gross_ret.loc[mask]
    to_s = daily_turnover.loc[mask]
    tc_s = (daily_tc_cost + daily_roll_cost).loc[mask]
    w_eval = w_exec.loc[mask]
    ret_oo_eval = ret_oo.loc[mask]

    sec_pnl = {}
    for sec in sorted(vmeta["sector"].unique()):
        sv = [v for v in vmeta.index if vmeta.loc[v, "sector"] == sec]
        sec_r = (w_eval[sv] * ret_oo_eval[sv]).sum(axis=1)
        sec_pnl[sec] = {
            "full_cum": float(sec_r.sum()),
            "is_cum": float(sec_r.loc[:IS_END].sum()),
            "oos_cum": float(sec_r.loc[OOS_START:].sum()),
            "avg_gross_exp": float(w_eval[sv].abs().sum(axis=1).mean()),
        }

    return {
        "net_ret": net_r,
        "gross_ret": gross_r,
        "turnover": to_s,
        "cost": tc_s,
        "gross_exposure": w_eval.abs().sum(axis=1),
        "sector_attr": sec_pnl,
    }


def calc_metrics(r: pd.Series, to: pd.Series, cost: pd.Series, csi_r: pd.Series) -> dict:
    n = len(r)
    if n < 20:
        return {}
    nav = (1.0 + r).cumprod()
    tot_ret = float(nav.iloc[-1] - 1.0)
    years = n / 252.0
    cagr = float((nav.iloc[-1]) ** (1.0 / years) - 1.0) if nav.iloc[-1] > 0 else -1.0
    ann_vol = float(r.std() * np.sqrt(252))
    sharpe = float((r.mean() * 252) / ann_vol) if ann_vol > 0 else 0.0
    downside = r[r < 0].std() * np.sqrt(252)
    sortino = float((r.mean() * 252) / downside) if downside > 0 else 0.0
    dd = nav / nav.cummax() - 1.0
    max_dd = float(dd.min())
    calmar = float(cagr / abs(max_dd)) if max_dd < 0 else 0.0

    m_ret = (1.0 + r).resample("ME").prod() - 1.0
    win_m = float((m_ret > 0).mean())

    csi_a = csi_r.reindex(r.index).fillna(0.0)
    corr_csi = float(r.corr(csi_a))
    csi_m = (1.0 + csi_a).resample("ME").prod() - 1.0
    crisis_months = csi_m[csi_m < -0.03].index
    crisis_alpha_m = float(m_ret.reindex(crisis_months).mean()) if len(crisis_months) > 0 else 0.0

    return {
        "total_ret": round(tot_ret * 100, 2),
        "cagr": round(cagr * 100, 2),
        "ann_vol": round(ann_vol * 100, 2),
        "sharpe": round(sharpe, 3),
        "sortino": round(sortino, 3),
        "max_dd": round(max_dd * 100, 2),
        "calmar": round(calmar, 3),
        "win_month": round(win_m * 100, 1),
        "ann_turnover": round(float(to.mean() * 252), 2),
        "ann_cost_pct": round(float(cost.mean() * 252 * 100), 2),
        "corr_csi300": round(corr_csi, 3),
        "crisis_month_avg": round(crisis_alpha_m * 100, 2),
    }


def compute_factor_ic(data: dict, sigs: dict) -> list[dict]:
    vmeta = data["vmeta"]
    comm_vars = [v for v in data["varieties"] if vmeta.loc[v, "sector"] in COMMODITY_SECTORS]
    elig = data["eligible"][comm_vars]
    adj_open = data["adj_open"][comm_vars]

    fwd_5 = (adj_open.shift(-6) / adj_open.shift(-1) - 1.0)
    fwd_20 = (adj_open.shift(-21) / adj_open.shift(-1) - 1.0)

    factors = {
        "期货 TSMOM (20/60/120d)": sigs["tsmom"][comm_vars],
        "期货期限结构 Carry (Back/Contango)": sigs["carry_raw"][comm_vars],
        "期货截面动量 XSMOM (60d)": sigs["r60_vol"][comm_vars],
        "A股产业链超额动量 (vs CSI300)": data["eq_sec"]["sec_ex_z_20d"][comm_vars],
        "A股产业链趋势+广度综合": sigs["eq_chain"][comm_vars],
        "股期共振综合信号 (S5)": sigs["comm_eq_enh"][comm_vars],
    }

    rows = []
    for fname, fdf in factors.items():
        for period_name, p0, p1 in [("Full (2010-2026)", START_DATE, END_DATE),
                                    ("IS (2010-2021)", START_DATE, IS_END),
                                    ("OOS (2022-2026)", OOS_START, END_DATE)]:
            sub_idx = fdf.loc[p0:p1].index[::5]
            ic5_list, ic20_list = [], []
            for dt in sub_idx:
                m = elig.loc[dt]
                x = fdf.loc[dt][m].dropna()
                y5 = fwd_5.loc[dt].reindex(x.index).dropna()
                common5 = x.index.intersection(y5.index)
                if len(common5) >= 12:
                    ic5_list.append(x.loc[common5].corr(y5.loc[common5], method="spearman"))
                y20 = fwd_20.loc[dt].reindex(x.index).dropna()
                common20 = x.index.intersection(y20.index)
                if len(common20) >= 12:
                    ic20_list.append(x.loc[common20].corr(y20.loc[common20], method="spearman"))
            ic5 = pd.Series(ic5_list).dropna()
            ic20 = pd.Series(ic20_list).dropna()
            rows.append({
                "factor": fname,
                "period": period_name,
                "ic_5d": round(float(ic5.mean()), 4) if len(ic5) else 0.0,
                "icir_5d": round(float(ic5.mean() / ic5.std() * np.sqrt(52)), 2) if len(ic5) and ic5.std() > 0 else 0.0,
                "ic_20d": round(float(ic20.mean()), 4) if len(ic20) else 0.0,
                "icir_20d": round(float(ic20.mean() / ic20.std() * np.sqrt(12)), 2) if len(ic20) and ic20.std() > 0 else 0.0,
            })
    return rows


def main():
    t0 = time.time()
    print("[1/5] Loading futures DuckDB + A-share equity signals...")
    fut, eq_sec, eq_mkt = load_data()
    data = prepare_panels(fut, eq_sec, eq_mkt)

    elig_eval = data["eligible"].loc[START_DATE:END_DATE]
    print(f"      Calendar: {START_DATE} ~ {END_DATE} ({len(elig_eval)} trading days)")
    print(f"      Dynamic eligible varieties/day: min={int(elig_eval.sum(axis=1).min())}, "
          f"median={int(elig_eval.sum(axis=1).median())}, max={int(elig_eval.sum(axis=1).max())}")

    print("[2/5] Computing signals (strictly causal <= t)...")
    sigs = compute_signals(data)
    csi_r = data["eq_mkt"]["csi300_ret"].loc[START_DATE:END_DATE].fillna(0.0)

    print("[3/5] Running 7 ablation strategies (true 10% target vol, T+1 open, 15% deadband)...")
    w_s1 = build_weights_sector_rp(sigs["tsmom"], data, COMMODITY_SECTORS)
    w_s2 = build_weights_sector_rp(sigs["carry_xsmom"], data, COMMODITY_SECTORS)
    w_s3 = build_weights_sector_rp(sigs["comm_blend"], data, COMMODITY_SECTORS)
    w_s4 = build_weights_sector_rp(sigs["eq_chain"], data, COMMODITY_SECTORS)
    w_s5 = build_weights_sector_rp(sigs["comm_eq_enh"], data, COMMODITY_SECTORS)

    # Multi-asset ablation: Pure Futures All-Asset vs A-Share Macro-Enhanced All-Asset
    # Sleeve risk budget: 55% Commodities + 25% Treasury + 20% Stock Index
    w_bond_pure = build_weights_sector_rp(sigs["bond_pure"], data, BOND_SECTORS)
    w_idx_pure = build_weights_sector_rp(sigs["index_pure"], data, INDEX_SECTORS)
    w_s6a = 0.55 * w_s3 + 0.25 * w_bond_pure + 0.20 * w_idx_pure

    w_bond_eq = build_weights_sector_rp(sigs["bond_eq"], data, BOND_SECTORS)
    w_idx_eq = build_weights_sector_rp(sigs["index_eq"], data, INDEX_SECTORS)
    # Use proven S3 pure-futures on commodities + A-share Macro Seesaw on Bonds + A-share Spot Basis/Breadth on Index
    w_s6b = 0.55 * w_s3 + 0.25 * w_bond_eq + 0.20 * w_idx_eq

    strat_map = [
        ("S1_Comm_TSMOM", "S1 纯商品趋势 TSMOM", w_s1),
        ("S2_Comm_Carry_XSMOM", "S2 纯商品期限+截面动量", w_s2),
        ("S3_Comm_Pure_Blend", "S3 纯商品综合基线", w_s3),
        ("S4_Comm_EquityChain", "S4 纯A股产业链驱动商品", w_s4),
        ("S5_Comm_EquityEnhanced", "S5 股期共振商品 CTA", w_s5),
        ("S6a_AllAsset_Pure", "S6a 纯期货全资产基线", w_s6a),
        ("S6b_AllAsset_EqMacro", "S6b 股期债宏观联动 CTA", w_s6b),
    ]

    results = {}
    nav_df = pd.DataFrame(index=csi_r.index)
    dd_df = pd.DataFrame(index=csi_r.index)
    ret_df = pd.DataFrame(index=csi_r.index)

    csi_nav = (1.0 + csi_r).cumprod()
    nav_df["CSI300"] = csi_nav
    dd_df["CSI300"] = csi_nav / csi_nav.cummax() - 1.0
    ret_df["CSI300"] = csi_r
    zero_s = pd.Series(0.0, index=csi_r.index)
    results["CSI300"] = {
        "label": "沪深300 现货基准",
        "full": calc_metrics(csi_r, zero_s, zero_s, csi_r),
        "is": calc_metrics(csi_r.loc[:IS_END], zero_s.loc[:IS_END], zero_s.loc[:IS_END], csi_r),
        "oos": calc_metrics(csi_r.loc[OOS_START:], zero_s.loc[OOS_START:], zero_s.loc[OOS_START:], csi_r),
        "yearly": {str(y): round(float(((1 + g).prod() - 1) * 100), 2) for y, g in csi_r.groupby(csi_r.index.year)},
        "sector_attr": {},
    }

    for sid, label, w_mat in strat_map:
        bt = run_backtest(w_mat, data, tc_bps=DEFAULT_TC_BPS, roll_bps=DEFAULT_ROLL_BPS)
        r = bt["net_ret"]
        to = bt["turnover"]
        cost = bt["cost"]
        nav = (1.0 + r).cumprod()
        nav_df[sid] = nav
        dd_df[sid] = nav / nav.cummax() - 1.0
        ret_df[sid] = r
        results[sid] = {
            "label": label,
            "full": calc_metrics(r, to, cost, csi_r),
            "is": calc_metrics(r.loc[:IS_END], to.loc[:IS_END], cost.loc[:IS_END], csi_r),
            "oos": calc_metrics(r.loc[OOS_START:], to.loc[OOS_START:], cost.loc[OOS_START:], csi_r),
            "yearly": {str(y): round(float(((1 + g).prod() - 1) * 100), 2) for y, g in r.groupby(r.index.year)},
            "sector_attr": bt["sector_attr"],
        }

    print("\n=== FULL (2010-2026.06) vs IS (2010-2021) vs OOS (2022-2026.06) ===")
    summary_rows = []
    for sid, info in results.items():
        f, i_s, oos = info["full"], info["is"], info["oos"]
        summary_rows.append({
            "Strategy": sid,
            "Full_CAGR%": f["cagr"],
            "Vol%": f["ann_vol"],
            "Full_Shp": f["sharpe"],
            "Full_MDD%": f["max_dd"],
            "IS_Shp": i_s["sharpe"],
            "OOS_CAGR%": oos["cagr"],
            "OOS_Shp": oos["sharpe"],
            "OOS_MDD%": oos["max_dd"],
            "Calmar": f["calmar"],
            "Cost%": f["ann_cost_pct"],
            "CorrCSI": f["corr_csi300"],
            "CrisisMo%": f["crisis_month_avg"],
        })
    print(pd.DataFrame(summary_rows).to_string(index=False))

    print("\n[4/5] Running Transaction Cost Sensitivity (0 / 4 / 8 / 12 bps commodity base)...")
    cost_sens = []
    for sid, w_mat in [("S3_Comm_Pure_Blend", w_s3), ("S6a_AllAsset_Pure", w_s6a), ("S6b_AllAsset_EqMacro", w_s6b)]:
        for tc in (0.0, 4.0, 8.0, 12.0):
            bt = run_backtest(w_mat, data, tc_bps=tc, roll_bps=DEFAULT_ROLL_BPS if tc > 0 else 0.0)
            r = bt["net_ret"]
            mf = calc_metrics(r, bt["turnover"], bt["cost"], csi_r)
            mo = calc_metrics(r.loc[OOS_START:], bt["turnover"].loc[OOS_START:], bt["cost"].loc[OOS_START:], csi_r)
            cost_sens.append({
                "strategy": sid,
                "tc_bps": tc,
                "full_cagr": mf["cagr"],
                "full_sharpe": mf["sharpe"],
                "oos_cagr": mo["cagr"],
                "oos_sharpe": mo["sharpe"],
                "ann_cost_pct": mf["ann_cost_pct"],
            })
    print(pd.DataFrame(cost_sens).to_string(index=False))

    print("\n[5/5] Computing Factor Rank IC...")
    ic_rows = compute_factor_ic(data, sigs)

    nav_w = nav_df.resample("W-FRI").last().dropna(how="all")
    dd_w = (dd_df * 100.0).resample("W-FRI").min().dropna(how="all")

    payload = {
        "meta": {
            "start_date": START_DATE,
            "is_end": IS_END,
            "oos_start": OOS_START,
            "end_date": END_DATE,
            "target_vol_pct": TARGET_VOL * 100,
            "tc_bps_oneway": DEFAULT_TC_BPS,
            "bond_tc_bps": DEFAULT_TC_BPS * BOND_TC_RATIO,
            "roll_bps": DEFAULT_ROLL_BPS,
            "deadband_pct": int(REBAL_DEADBAND * 100),
            "eligible_min": int(elig_eval.sum(axis=1).min()),
            "eligible_median": int(elig_eval.sum(axis=1).median()),
            "eligible_max": int(elig_eval.sum(axis=1).max()),
        },
        "strategies": results,
        "cost_sensitivity": cost_sens,
        "factor_ic": ic_rows,
        "weekly_dates": [d.strftime("%Y-%m-%d") for d in nav_w.index],
        "weekly_nav": {c: [round(float(x), 4) for x in nav_w[c]] for c in nav_w.columns},
        "weekly_dd": {c: [round(float(x), 2) for x in dd_w[c]] for c in dd_w.columns},
    }

    res_json = WORK_DIR / "backtest_results.json"
    res_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    nav_df.to_parquet(WORK_DIR / "daily_nav.parquet", compression="zstd")
    ret_df.to_parquet(WORK_DIR / "daily_returns.parquet", compression="zstd")
    print(f"\nSaved results to {res_json} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

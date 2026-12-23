from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(ROOT)
RESULTS_DIR = os.path.join(ROOT, "results")
CHECKPOINTS_DIR = os.path.join(ROOT, "checkpoints")
START_DATE = "2017-01-03"
END_DATE = "2026-11-26"
TD = 252
SQRT_TD = math.sqrt(TD)
CASH_ANNUAL = 0.02
CASH_D = CASH_ANNUAL / TD
BOOT_N = 1000
BOOT_BLOCK = 20
BOOT_SEED = 20261203

CODES = [
    "159905", "159915", "159985", "510300", "510500", "510880", "511010",
    "511260", "511360", "512400", "512890", "513050", "513100", "513500", "518880",
]

REGISTRY_COLUMNS = [
    "exp_id", "round", "direction", "strategy_name", "hypothesis", "params_json",
    "cagr", "mdd", "sharpe", "calmar", "sortino", "roll3y_worst", "dd_recovery_days",
    "turnover", "oos2526_cagr", "oos2526_mdd", "status", "notes",
]


@dataclass
class Universe:
    dates: pd.DatetimeIndex
    close: pd.DataFrame
    close_full: pd.DataFrame
    ret: pd.DataFrame
    available: pd.DataFrame
    listings: dict
    sources: dict
    v8_spliced_nav: pd.Series
    v8_spliced_ret: pd.Series
    stock_navs: pd.DataFrame
    stock_ret: pd.DataFrame
    exact_stock_navs: bool


@dataclass
class SimResult:
    returns: pd.Series
    nav: pd.Series
    cum_nav: pd.Series
    turnover: pd.Series
    cost: pd.Series
    applied_weights: pd.DataFrame
    drift_weights: pd.DataFrame
    rebal: pd.Series
    info: dict


def _read_nav(path):
    df = pd.read_csv(path, encoding="utf-8-sig")
    c = "date" if "date" in df.columns else df.columns[0]
    df[c] = pd.to_datetime(df[c])
    return df.set_index(c).sort_index()


def _load_close_series(code):
    for sub in ("etf_daily_ext", "etf_daily"):
        p = os.path.join(REPO, "data", sub, code + ".csv")
        if os.path.exists(p):
            df = pd.read_csv(p)
            df["date"] = pd.to_datetime(df["date"])
            s = df.set_index("date").sort_index()["close"].astype(float)
            s = s[~s.index.duplicated(keep="last")]
            return s, sub
    raise FileNotFoundError(code)


def load_universe():
    frames, src = {}, {}
    for code in CODES:
        s, sub = _load_close_series(code)
        frames[code], src[code] = s, sub
    close_all = pd.DataFrame(frames).sort_index()
    dates = close_all.loc[START_DATE:END_DATE].index
    close = close_all.reindex(dates)
    ret = close.pct_change(fill_method=None)
    listings = {c: close_all[c].first_valid_index() for c in CODES}
    available = close.notna()

    dev = _read_nav(os.path.join(REPO, "reports", "v11_baseline_dev_navs.csv"))
    apex = _read_nav(os.path.join(REPO, "reports", "v9_apex_stress_navs.csv"))
    frontier = _read_nav(os.path.join(REPO, "reports", "v10_dualcore_frontier_navs.csv"))
    r_dev = dev["V8_AccrualsVeto15"].astype(float).pct_change(fill_method=None).loc[START_DATE:"2024-12-31"]
    r_oos = apex["nav_V8_AccrualsVeto15"].astype(float).pct_change(fill_method=None).loc["2025-01-02":END_DATE]
    stock_r = pd.concat([r_dev, r_oos]).reindex(dates)
    assert len(stock_r) == len(dates) and not stock_r.isna().any()

    exact_path = os.path.join(RESULTS_DIR, "stock_cores_navs.csv")
    exact_stock_navs = False
    stock_navs = pd.DataFrame(index=dates)
    stock_navs["V8"] = np.cumprod(1.0 + stock_r.to_numpy())
    stock_navs["V9"] = apex["nav_V9_C3_Top15D3_SoftTilt"].astype(float).reindex(dates)
    stock_navs["V10"] = frontier["V10_DC4_DynRP_V8_M1ERC"].astype(float).reindex(dates)
    if os.path.exists(exact_path):
        exact = _read_nav(exact_path)
        found = {}
        for tag in ("V8", "V9", "V10"):
            cols = [c for c in exact.columns if tag in str(c)]
            if cols:
                found[tag] = exact[cols[0]].astype(float)
        if found:
            for tag, s in found.items():
                stock_navs[tag] = s.reindex(dates)
            exact_stock_navs = True

    v8_spliced_nav = stock_navs["V8"].copy()
    v8_spliced_ret = stock_r.copy()
    stock_ret = stock_navs.pct_change(fill_method=None)

    return Universe(
        dates=dates, close=close, close_full=close_all, ret=ret, available=available, listings=listings,
        sources={"etf": src, "v8_spliced": "v11_baseline_dev_navs.csv + v9_apex_stress_navs.csv",
                 "v9": "v9_apex_stress_navs.csv", "v10": "v10_dualcore_frontier_navs.csv",
                 "exact_stock_navs": exact_path if exact_stock_navs else None},
        v8_spliced_nav=v8_spliced_nav, v8_spliced_ret=v8_spliced_ret,
        stock_navs=stock_navs, stock_ret=stock_ret, exact_stock_navs=exact_stock_navs,
    )


def _aligned_px(p, dates):
    return p.reindex(p.index.union(dates)).ffill().reindex(dates)


def _aligned_ret(p, dates, fallback=CASH_D):
    r = p.pct_change(fill_method=None)
    return r.reindex(r.index.union(dates)).ffill().reindex(dates).fillna(fallback)


def _blended(actual_px, proxy_r, dates, ramp=5, fallback=CASH_D):
    n = len(dates)
    a = _aligned_ret(actual_px, dates, fallback)
    p = np.asarray(proxy_r, dtype=float)
    pos = int(np.searchsorted(dates.values, np.datetime64(actual_px.index.min())))
    w = np.zeros(n)
    lo, hi = max(0, pos - ramp), min(n - 1, pos + ramp)
    if hi > lo:
        w[lo:hi + 1] = np.linspace(0.0, 1.0, hi - lo + 1)
        w[hi:] = 1.0
    return w * np.asarray(a) + (1.0 - w) * p


def build_v12_asset_returns(universe=None):
    u = universe if universe is not None else load_universe()
    dates = u.dates
    n = len(dates)
    mapping = {
        "SPX": "513500", "NDX": "513100", "SOY_RAW": "159985", "DIV": "510880",
        "BOND_LONG_RAW": "511260", "BOND010": "511010", "BOND_SHORT_RAW": "511360",
        "HS300": "510300", "GOLD": "518880",
    }
    px = {k: u.close_full[v].dropna() for k, v in mapping.items()}
    bond010_r = _aligned_ret(px["BOND010"], dates)
    bond_long_r = _blended(px["BOND_LONG_RAW"], bond010_r, dates)
    bond_short_r = _blended(px["BOND_SHORT_RAW"], np.full(n, CASH_D), dates)
    soy_r = _blended(px["SOY_RAW"], _aligned_ret(px["DIV"], dates), dates)
    ret = pd.DataFrame(index=dates)
    ret["V8"] = u.v8_spliced_ret.to_numpy()
    ret["SPX"] = _aligned_ret(px["SPX"], dates)
    ret["NDX"] = _aligned_ret(px["NDX"], dates)
    ret["SOY"] = soy_r
    ret["DIV"] = _aligned_ret(px["DIV"], dates)
    ret["BOND_LONG"] = bond_long_r
    ret["BOND_SHORT"] = bond_short_r
    ret["CASH"] = np.full(n, CASH_D)
    ret["GOLD"] = _aligned_ret(px["GOLD"], dates)
    assert np.isfinite(ret.to_numpy()).all()
    meta = {"px": px, "dates": dates, "mapping": mapping}
    return ret, meta


def _confirmed(raw, ndays):
    raw = np.asarray(raw, dtype=bool)
    state = bool(raw[0])
    cnt = 0
    out = np.zeros(len(raw), dtype=bool)
    for i in range(len(raw)):
        if raw[i] == state:
            cnt = 0
        else:
            cnt += 1
            if cnt >= ndays:
                state = bool(raw[i])
                cnt = 0
        out[i] = state
    return out


def build_v12_states(ret_meta):
    dates = ret_meta["dates"]
    px = ret_meta["px"]
    n = len(dates)
    bond_px = pd.Series(
        np.where(dates >= px["BOND_LONG_RAW"].index.min(),
                 np.asarray(_aligned_px(px["BOND_LONG_RAW"], dates)),
                 np.asarray(_aligned_px(px["BOND010"], dates))), index=dates)
    bond_state = _confirmed((bond_px > bond_px.rolling(120).mean()).fillna(False).to_numpy(), 3)
    hs300 = _aligned_px(px["HS300"], dates)
    hs_state = {
        nd: _confirmed((hs300 > hs300.rolling(nd).mean()).fillna(False).to_numpy(), 3)
        for nd in (180, 200)
    }
    month = dates.month + 100 * dates.year
    month_start = np.zeros(n, dtype=bool)
    month_start[1:] = month.to_numpy()[1:] != month.to_numpy()[:-1]
    return {"bond_state": bond_state, "hs_state": hs_state, "month_start": month_start}


def build_v12_targets(cfg, ret_meta, states):
    dates = ret_meta["dates"]
    px = ret_meta["px"]
    n = len(dates)
    cols = ["V8", "SPX", "NDX", "SOY", "DIV", "BOND_LONG", "BOND_SHORT", "CASH", "GOLD"]
    acol = {a: i for i, a in enumerate(cols)}
    styles = {
        "Balanced": {"SPX": 0.20, "NDX": 0.20, "SOY": 0.15, "BOND": 0.30, "GOLD": 0.15},
    }
    T = np.zeros((n, len(cols)))
    if cfg["mode"] == "B":
        T[:, acol["V8"]] = 1.0
        return T, np.zeros(n, dtype=np.int64), np.zeros(n, dtype=bool)
    if cfg["mode"] == "A":
        w = np.where(states["hs_state"][cfg["N"]], cfg["hi"], cfg["lo"])
        code = states["hs_state"][cfg["N"]].astype(np.int64)
    else:
        w = np.full(n, cfg["ws"])
        code = np.zeros(n, dtype=np.int64)
    aw = 1.0 - w
    T[:, acol["V8"]] = w
    b = styles[cfg["style"]]
    for name in ("SPX", "NDX", "SOY", "GOLD"):
        T[:, acol[name]] = aw * b[name]
    bd = aw * b["BOND"]
    T[:, acol["BOND_LONG"]] = bd * states["bond_state"]
    T[:, acol["BOND_SHORT"]] += bd * (~states["bond_state"])
    if not cfg["static_bond"]:
        code = code + 2 * states["bond_state"].astype(np.int64)
    rebal = states["month_start"].copy()
    f = np.zeros(n, dtype=bool)
    f[2:] = code[1:-1] != code[:-2]
    rebal |= f
    assert np.allclose(T.sum(axis=1), 1.0, atol=1e-8)
    assert np.isfinite(T).all()
    return T, code, rebal


def simulate_portfolio(target_weights_df, ret_df, cost_oneway=0.002, delay_days=1, rebal=None):
    idx = ret_df.index
    target = pd.DataFrame(target_weights_df).reindex(idx).astype(float)
    assets = list(ret_df.columns)
    assert list(target.columns) == assets, (list(target.columns), assets)
    R = ret_df.to_numpy(dtype=float)
    n, k = R.shape
    assert delay_days >= 1
    Tg = target.to_numpy(dtype=float)
    valid = np.isfinite(R)
    w_norm = np.zeros_like(Tg)
    forced = 0
    for i in range(n):
        v = valid[i]
        raw = np.where(v, np.nan_to_num(Tg[i], nan=0.0), 0.0)
        s = float(raw.sum())
        assert s > 1e-8, ("invalid target weight sum", idx[i], s)
        if abs(s - 1.0) > 1e-6:
            forced += 1
        w_norm[i] = raw / s
        assert abs(float(w_norm[i].sum()) - 1.0) < 1e-8
    applied = np.zeros_like(w_norm)
    applied[:delay_days] = w_norm[0]
    applied[delay_days:] = w_norm[:-delay_days]

    if rebal is None:
        do_rebal = np.ones(n, dtype=bool)
        do_rebal[0] = False
    else:
        do_rebal = np.asarray(rebal, dtype=bool).copy()
        assert len(do_rebal) == n

    cur = applied[0].copy()
    net = np.zeros(n)
    turn = np.zeros(n)
    cost = np.zeros(n)
    aw = np.zeros_like(w_norm)
    dw = np.zeros_like(w_norm)
    for i in range(n):
        v = valid[i]
        if not v.all():
            s = float(cur[v].sum())
            if s > 1e-8:
                cur = np.where(v, cur / s, 0.0)
            else:
                cur = w_norm[i].copy()
        if do_rebal[i]:
            d = float(np.abs(applied[i] - cur).sum())
            cur = applied[i].copy()
        else:
            d = 0.0
        r = np.where(v, np.nan_to_num(R[i]), 0.0)
        net[i] = float(np.dot(cur, r)) - cost_oneway * d
        turn[i] = d
        cost[i] = cost_oneway * d
        aw[i] = cur
        dw[i] = cur
        denom = 1.0 + net[i]
        cur = cur * (1.0 + r) / (denom if denom > 0.1 else 0.1)
    returns = pd.Series(net, index=idx)
    cum_nav = pd.Series(np.cumprod(1.0 + net), index=idx)
    anchor = idx[0] - pd.Timedelta(days=1)
    nav = pd.concat([pd.Series([1.0], index=pd.DatetimeIndex([anchor])), cum_nav])
    result = SimResult(
        returns=returns, nav=nav, cum_nav=cum_nav,
        turnover=pd.Series(turn, index=idx), cost=pd.Series(cost, index=idx),
        applied_weights=pd.DataFrame(aw, index=idx, columns=assets),
        drift_weights=pd.DataFrame(dw, index=idx, columns=assets),
        rebal=pd.Series(do_rebal, index=idx),
        info={"cost_oneway": cost_oneway, "delay_days": delay_days,
              "forced_realloc_days": forced, "n_days": n, "assets": assets},
    )
    nav.attrs["v13_sim"] = result
    return result


def _period_stats(returns):
    r = np.asarray(returns, dtype=float)
    if len(r) == 0:
        return {"cagr": 0.0, "mdd": 0.0, "ret": 0.0, "sharpe": 0.0}
    cum = np.cumprod(1.0 + r)
    years = len(r) / TD
    cagr = float(cum[-1] ** (1.0 / years) - 1.0) if years > 0 else 0.0
    mdd = float((cum / np.maximum.accumulate(cum) - 1.0).min())
    sd = float(np.std(r, ddof=1)) if len(r) > 1 else 0.0
    sharpe = float(np.mean(r) / sd * SQRT_TD) if sd > 0 else 0.0
    return {"cagr": cagr, "mdd": mdd, "ret": float(cum[-1] - 1.0), "sharpe": sharpe}


def _dd_episodes(cum):
    peak = np.maximum.accumulate(cum)
    dd = cum / peak - 1.0
    under = dd < -1e-12
    episodes = []
    i = 0
    n = len(cum)
    while i < n:
        if not under[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and under[j + 1]:
            j += 1
        seg = dd[i:j + 1]
        trough_rel = int(np.argmin(seg))
        trough = i + trough_rel
        rec = j + 1
        while rec < n and cum[rec] < peak[i]:
            rec += 1
        episodes.append({
            "start": i, "trough": trough, "end": j,
            "depth": float(seg.min()),
            "duration": int(j - i + 1),
            "recovery": int(rec - trough) if rec < n else None,
            "unrecovered": bool(rec >= n),
        })
        i = j + 1
    return episodes


def _rolling_worst(returns, window):
    r = np.asarray(returns, dtype=float)
    if len(r) < window:
        return None, None
    lg = np.log1p(r)
    cl = np.concatenate([[0.0], np.cumsum(lg)])
    vals = np.exp(cl[window:] - cl[:-window]) - 1.0
    return float(vals.min()), float((vals > 0).mean())


def _dsr(returns, n_trials):
    r = np.asarray(returns, dtype=float)
    n = len(r)
    sd = float(np.std(r, ddof=1))
    if n < 3 or sd <= 0:
        return 0.0
    sr = float(np.mean(r) / sd * SQRT_TD)
    g3 = float(stats.skew(r, bias=True))
    g4 = float(stats.kurtosis(r, fisher=False, bias=True))
    denom = math.sqrt(max(1.0 - sr * g3 + (g4 - 1.0) / 4.0 * sr * sr, 1e-12) / (n - 1))
    if n_trials <= 1:
        sr0 = 0.0
    else:
        z1 = float(stats.norm.ppf(1.0 - 1.0 / n_trials))
        z2 = float(stats.norm.ppf(1.0 - 1.0 / (n_trials * math.e)))
        sr0 = denom * ((1.0 - g3) * z1 + g3 * z2)
    return float(stats.norm.cdf((sr - sr0) / denom))


def _bootstrap_ci(returns):
    rng = np.random.default_rng(BOOT_SEED)
    r = np.asarray(returns, dtype=float)
    n = len(r)
    n_blk = int(math.ceil(n / BOOT_BLOCK))
    starts = rng.integers(0, max(1, n - BOOT_BLOCK + 1), size=(BOOT_N, n_blk))
    off = np.arange(BOOT_BLOCK)[None, None, :]
    samples = r[(starts[:, :, None] + off).reshape(BOOT_N, -1)][:, :n]
    cagr = np.exp(np.log1p(samples).sum(axis=1) * TD / n) - 1.0
    cum = np.cumprod(1.0 + samples, axis=1)
    mdd = (cum / np.maximum.accumulate(cum, axis=1) - 1.0).min(axis=1)
    return {
        "bootstrap_cagr_ci95": [float(np.percentile(cagr, 2.5)), float(np.percentile(cagr, 97.5))],
        "bootstrap_mdd_ci95": [float(np.percentile(mdd, 2.5)), float(np.percentile(mdd, 97.5))],
    }


def evaluate_strategy(nav_series, weights_df, ret_df, n_trials=1, sim=None, state_code=None):
    if sim is None and isinstance(nav_series, pd.Series) and "v13_sim" in nav_series.attrs:
        sim = nav_series.attrs["v13_sim"]
    if sim is not None:
        returns = sim.returns
        turnover = sim.turnover
        aw = sim.applied_weights
    else:
        nav = pd.Series(nav_series).astype(float).sort_index()
        returns = nav.pct_change(fill_method=None).dropna()
        w = pd.DataFrame(weights_df).reindex(returns.index).astype(float).fillna(0.0)
        s = w.sum(axis=1).replace(0.0, np.nan)
        w = w.div(s, axis=0).fillna(0.0)
        aw = w.shift(1).fillna(w.iloc[0])
        turnover = aw.diff().abs().sum(axis=1)
        turnover.iloc[0] = 0.0
    r = returns.to_numpy(dtype=float)
    n = len(r)
    assert n > 0 and np.isfinite(r).all()
    idx = returns.index
    stats_all = _period_stats(r)
    cum = np.cumprod(1.0 + r)
    sd = float(np.std(r, ddof=1)) if n > 1 else 0.0
    downside = math.sqrt(float(np.mean(np.minimum(r, 0.0) ** 2))) if n > 0 else 0.0
    sortino = float(np.mean(r) / downside * SQRT_TD) if downside > 0 else 0.0
    eps = _dd_episodes(cum)
    deepest = min(eps, key=lambda e: e["depth"]) if eps else None
    max_duration = max((e["duration"] for e in eps), default=0)
    recovery = deepest["recovery"] if deepest else None
    unrecovered = deepest["unrecovered"] if deepest else True
    if recovery is None:
        recovery = n - deepest["trough"] if deepest else 0
    roll1_worst, _ = _rolling_worst(r, TD)
    roll3_worst, roll3_pos = _rolling_worst(r, 3 * TD)
    ann_turnover = float(turnover.mean() * TD)
    if state_code is not None:
        code = np.asarray(state_code)
        nsw = int((code[1:] != code[:-1]).sum())
    else:
        target = pd.DataFrame(weights_df).reindex(idx).astype(float).fillna(0.0)
        nsw = int((target.to_numpy()[1:] != target.to_numpy()[:-1]).any(axis=1).sum())

    valid_ret = ret_df.reindex(idx)
    W = aw.reindex(idx).to_numpy(dtype=float)
    Rv = valid_ret.to_numpy(dtype=float)
    mask = np.isfinite(Rv).all(axis=1)
    contrib = (W * np.nan_to_num(Rv)).sum(axis=0)
    if mask.sum() > 2 and W[mask].sum() > 0:
        cov = np.cov(Rv[mask], rowvar=False)
        cov = np.atleast_2d(cov)
        wm = W[mask].mean(axis=0)
        den = float(wm @ cov @ wm)
        risk = wm * (cov @ wm) / den if abs(den) > 1e-14 else np.zeros_like(wm)
    else:
        risk = np.zeros(W.shape[1])
    asset_return_contrib = {c: float(contrib[j]) for j, c in enumerate(valid_ret.columns)}
    asset_risk_contrib = {c: float(risk[j]) for j, c in enumerate(valid_ret.columns)}

    subperiods = {}
    periods = {
        "2017_2020": ("2017-01-01", "2020-12-31"),
        "2021_2022": ("2021-01-01", "2022-12-31"),
        "2023_2024": ("2023-01-01", "2024-12-31"),
        "2025_2026": ("2025-01-01", "2026-12-31"),
        "2017": ("2017-01-01", "2017-12-31"),
        "2018": ("2018-01-01", "2018-12-31"),
        "2020": ("2020-01-01", "2020-12-31"),
        "2022": ("2022-01-01", "2022-12-31"),
        "2024": ("2024-01-01", "2024-12-31"),
        "2026": ("2026-01-01", "2026-12-31"),
    }
    for name, (a, b) in periods.items():
        m = np.asarray((idx >= a) & (idx <= b), dtype=bool)
        subperiods[name] = _period_stats(r[m])

    out = {
        "cagr": stats_all["cagr"],
        "mdd": stats_all["mdd"],
        "sharpe": float(np.mean(r) / sd * SQRT_TD) if sd > 0 else 0.0,
        "calmar": float(stats_all["cagr"] / abs(stats_all["mdd"])) if stats_all["mdd"] < 0 else 0.0,
        "sortino": sortino,
        "ann_vol": sd * SQRT_TD,
        "worst_year": min((v["ret"] for k, v in subperiods.items() if len(k) == 4), default=None),
        "roll1y_worst": roll1_worst,
        "roll3y_worst": roll3_worst,
        "roll3y_pos_prob": roll3_pos,
        "max_dd_duration_days": max_duration,
        "max_dd_recovery_days": int(recovery),
        "dd_unrecovered": bool(unrecovered),
        "ann_turnover": ann_turnover,
        "n_switches": nsw,
        "asset_return_contrib": asset_return_contrib,
        "asset_risk_contrib": asset_risk_contrib,
        "subperiods": subperiods,
        "dsr": _dsr(r, n_trials),
        "n_trials": int(n_trials),
        "n_days": n,
    }
    out.update(_bootstrap_ci(r))
    for k, v in out.items():
        if isinstance(v, float):
            assert np.isfinite(v), (k, v)
    return out


def reset_registry():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    pd.DataFrame(columns=REGISTRY_COLUMNS).to_csv(
        os.path.join(RESULTS_DIR, "experiment_registry.csv"), index=False, encoding="utf-8-sig")


def append_registry(row_dict):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, "experiment_registry.csv")
    if os.path.exists(path):
        df = pd.read_csv(path, encoding="utf-8-sig")
        for c in REGISTRY_COLUMNS:
            if c not in df.columns:
                df[c] = ""
        df = df[REGISTRY_COLUMNS]
    else:
        df = pd.DataFrame(columns=REGISTRY_COLUMNS)
    row = {c: row_dict.get(c, "") for c in REGISTRY_COLUMNS}
    if isinstance(row.get("params_json"), (dict, list)):
        row["params_json"] = json.dumps(row["params_json"], ensure_ascii=False, sort_keys=True)
    new = pd.DataFrame([row], columns=REGISTRY_COLUMNS)
    df = new if df.empty else pd.concat([df, new], ignore_index=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return path

"""S3R2: CUHK Multi-Alpha Fusion (VWAP + Dividend + Reversion + Momentum + Independent Portfolio Construction)
evaluated on top of dip-alert's latest S3R1 champion (PLEDGE_SUB_MAXDD_10 + SLEEVE_B + V13_Bal_Hyst).

Strictly zero-lookahead (PIT-1800 T+1 open, causal t-1 portfolio construction, 0.20% one-side sleeve rebalance cost).
All outputs stay under factor_mining/.
"""
from __future__ import annotations

import gc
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
CHECKPOINTS = os.path.join(FM, "checkpoints")
REPORTS = os.path.join(FM, "reports")
OUT_JSON = os.path.join(CHECKPOINTS, "s3_r2_cuhk_multi_alpha.json")
OUT_NAVS = os.path.join(CHECKPOINTS, "s3_r2_cuhk_navs.csv")

sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "v13_research", "scripts"))

import run_s1_r1_discovery as r1
import run_s2_r4b_v13_macro as r4b
import run_s3_r1_p0_p1_audit as s3r1
import v13_core as vc
import run_r4_stress_and_practical as r4

log, num = r1.log, r1.num
v4, v8, ve, hb, core = r1.v4, r1.v8, r1.ve, r1.hb, r1.core
WINDOWS = r1.WINDOWS
QLIB_DIR = r1.QLIB


def load_qlib_panel(cx, field: str) -> np.ndarray:
    """Load a (T, N) float32 panel directly from Qlib .day.bin aligned to cx.dates & cx.insts."""
    cal_path = os.path.join(QLIB_DIR, "calendars", "day.txt")
    with open(cal_path, "r", encoding="utf-8") as fh:
        cal_dates = [line.strip() for line in fh if line.strip()]
    cal_map = {d: i for i, d in enumerate(cal_dates)}
    t_idx = np.array([cal_map.get(str(d)[:10], -1) for d in cx.dates], dtype=np.int64)
    valid_t = t_idx >= 0

    panel = np.full((cx.T, cx.N), np.nan, dtype=np.float32)
    feat_root = os.path.join(QLIB_DIR, "features")
    for j, inst in enumerate(cx.insts):
        fpath = os.path.join(feat_root, inst.lower(), f"{field}.day.bin")
        if not os.path.exists(fpath):
            continue
        arr = np.fromfile(fpath, dtype="<f4")
        if arr.size < 2:
            continue
        start_idx = int(arr[0])
        vals = arr[1:]
        rel = t_idx - start_idx
        ok = valid_t & (rel >= 0) & (rel < vals.size)
        if np.any(ok):
            panel[ok, j] = vals[rel[ok]]
    return panel


def cs_rank_pct(arr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Cross-sectional percentile rank in [0, 1] strictly within mask (row-wise)."""
    T, N = arr.shape
    out = np.full((T, N), np.nan, dtype=np.float32)
    for t in range(T):
        m = mask[t] & np.isfinite(arr[t])
        cnt = int(m.sum())
        if cnt < 10:
            continue
        vals = arr[t, m]
        order = np.argsort(vals, kind="mergesort")
        ranks = np.empty(cnt, dtype=np.float32)
        ranks[order] = (np.arange(cnt, dtype=np.float32) + 0.5) / float(cnt)
        out[t, m] = ranks
    return out


def rolling_mean_causal(arr: np.ndarray, win: int) -> np.ndarray:
    """Strictly causal rolling mean ignoring NaNs (uses [t-win+1 .. t])."""
    df = pd.DataFrame(arr)
    return df.rolling(win, min_periods=max(3, win // 2)).mean().to_numpy(dtype=np.float32)


def rolling_std_causal(arr: np.ndarray, win: int) -> np.ndarray:
    df = pd.DataFrame(arr)
    return df.rolling(win, min_periods=max(5, win // 2)).std(ddof=1).to_numpy(dtype=np.float32)


def compute_rank_ic(factor: np.ndarray, fwd_ret: np.ndarray, mask: np.ndarray, dates: list[str], start: str, end: str):
    """Mean daily Spearman RankIC and ICIR in [start, end]."""
    ics = []
    for t, d in enumerate(dates):
        ds = str(d)[:10]
        if ds < start or ds > end:
            continue
        m = mask[t] & np.isfinite(factor[t]) & np.isfinite(fwd_ret[t])
        if m.sum() < 30:
            continue
        x = pd.Series(factor[t, m]).rank().to_numpy(dtype=np.float64)
        y = pd.Series(fwd_ret[t, m]).rank().to_numpy(dtype=np.float64)
        sx, sy = x.std(), y.std()
        if sx > 1e-12 and sy > 1e-12:
            ics.append(float(np.corrcoef(x, y)[0, 1]))
    if not ics:
        return {"mean_ic": None, "icir": None, "n_days": 0}
    arr = np.array(ics, dtype=np.float64)
    mean_ic = float(arr.mean())
    icir = float(mean_ic / (arr.std(ddof=1) + 1e-12))
    return {"mean_ic": num(mean_ic, 5), "icir": num(icir, 4), "n_days": int(len(arr))}


def solve_erc_weights(cov: np.ndarray, min_w: np.ndarray | None = None, max_w: np.ndarray | None = None, n_iter: int = 120) -> np.ndarray:
    """Equal Risk Contribution weights via cyclical/multiplicative risk-budget updates on shrunk covariance."""
    k = cov.shape[0]
    if k == 1:
        return np.array([1.0], dtype=float)
    # Shrink toward diagonal for numerical stability
    diag = np.diag(np.diag(cov))
    C = 0.70 * cov + 0.30 * diag
    C = C + np.eye(k) * 1e-8
    vol = np.sqrt(np.maximum(np.diag(C), 1e-12))
    w = (1.0 / vol)
    w = w / w.sum()
    target_rb = np.ones(k, dtype=float) / k
    for _ in range(n_iter):
        cw = C @ w
        port_var = float(w @ cw)
        if port_var <= 1e-15:
            break
        rc = w * cw / port_var
        ratio = np.sqrt(np.clip(target_rb / np.maximum(rc, 1e-12), 0.25, 4.0))
        w = w * ratio
        if min_w is not None:
            w = np.maximum(w, min_w)
        if max_w is not None:
            w = np.minimum(w, max_w)
        w = w / w.sum()
    return w


def portfolio_construct_multi_sleeve(
    navs_dict: dict[str, pd.Series],
    turns_dict: dict[str, pd.Series],
    sleeve_names: list[str],
    method: str = "erc",
    core_name: str | None = None,
    core_floor: float = 0.0,
    fixed_weights: dict[str, float] | None = None,
    rebal_freq: int = 20,
    cost_one_side: float = 0.002,
    vol_win: int = 60,
    sharpe_win: int = 120,
):
    """Independent Portfolio Construction System (strictly causal t-1 signals, drift-tracked, costed)."""
    idx = navs_dict[sleeve_names[0]].index
    for s in sleeve_names[1:]:
        idx = idx.intersection(navs_dict[s].index)
    idx = idx.sort_values()

    K = len(sleeve_names)
    R = np.column_stack([navs_dict[s].reindex(idx).pct_change().fillna(0.0).to_numpy(dtype=float) for s in sleeve_names])
    T_mat = np.column_stack([turns_dict[s].reindex(idx).fillna(0.0).to_numpy(dtype=float) for s in sleeve_names])
    n = len(idx)

    # Pre-allocate
    w_cur = np.ones(K, dtype=float) / K
    if fixed_weights is not None:
        w_cur = np.array([float(fixed_weights[s]) for s in sleeve_names], dtype=float)
        w_cur = w_cur / w_cur.sum()
    elif core_name is not None and core_floor > 0.0:
        ci = sleeve_names.index(core_name)
        w_cur = np.full(K, (1.0 - core_floor) / max(1, K - 1), dtype=float)
        w_cur[ci] = core_floor

    nav = np.empty(n, dtype=float)
    tot_turn = np.zeros(n, dtype=float)
    w_hist = np.zeros((n, K), dtype=float)
    val = 1.0

    for i in range(n):
        cost = 0.0
        rebal_d = 0.0
        if i == 0 or (i % rebal_freq == 0):
            if method == "fixed" and fixed_weights is not None:
                w_tgt = np.array([float(fixed_weights[s]) for s in sleeve_names], dtype=float)
                w_tgt = w_tgt / w_tgt.sum()
            elif method == "ew":
                w_tgt = np.ones(K, dtype=float) / K
            else:
                # Strictly causal window: [max(0, i-vol_win) .. i-1], never includes day i!
                if i < 25:
                    w_tgt = w_cur.copy()
                else:
                    hist_v = R[max(0, i - vol_win):i, :]
                    vols = np.std(hist_v, axis=0, ddof=1)
                    vols = np.where(np.isfinite(vols) & (vols > 1e-8), vols, np.nanmedian(vols[vols > 1e-8]))

                    if core_name is not None and core_floor > 0.0:
                        ci = sleeve_names.index(core_name)
                        sat_idx = [j for j in range(K) if j != ci]
                        sat_rem = 1.0 - core_floor
                        if method == "invvol_floor":
                            iv = 1.0 / vols[sat_idx]
                            w_sat = sat_rem * (iv / iv.sum())
                        elif method == "erc_floor":
                            cov_sat = np.cov(hist_v[:, sat_idx], rowvar=False, ddof=1)
                            if np.ndim(cov_sat) == 0:
                                w_sat = np.array([sat_rem])
                            else:
                                w_sat = sat_rem * solve_erc_weights(cov_sat)
                        elif method == "dyn_sharpe_floor":
                            hist_s = R[max(0, i - sharpe_win):i, :][:, sat_idx]
                            mu_s = np.mean(hist_s, axis=0)
                            sd_s = np.std(hist_s, axis=0, ddof=1) + 1e-8
                            sh_s = np.clip((mu_s / sd_s) * np.sqrt(252.0), -1.0, 3.0)
                            # Combine ERC base with causal Sharpe tilt (mild temperature to avoid chasing)
                            cov_sat = np.cov(hist_v[:, sat_idx], rowvar=False, ddof=1)
                            w_erc = solve_erc_weights(cov_sat) if np.ndim(cov_sat) > 0 else np.array([1.0])
                            tilt = np.exp(0.35 * sh_s)
                            w_raw = w_erc * tilt
                            w_raw = w_raw / w_raw.sum()
                            # Floor 5% / Cap 45% within satellite slice
                            w_raw = np.clip(w_raw, 0.05, 0.45)
                            w_sat = sat_rem * (w_raw / w_raw.sum())
                        else:
                            w_sat = np.full(len(sat_idx), sat_rem / len(sat_idx))
                        w_tgt = np.zeros(K, dtype=float)
                        w_tgt[ci] = core_floor
                        for pos, j in enumerate(sat_idx):
                            w_tgt[j] = w_sat[pos]
                    else:
                        if method == "invvol":
                            iv = 1.0 / vols
                            w_tgt = iv / iv.sum()
                        elif method == "erc":
                            cov = np.cov(hist_v, rowvar=False, ddof=1)
                            w_tgt = solve_erc_weights(cov)
                        elif method == "dyn_sharpe":
                            hist_s = R[max(0, i - sharpe_win):i, :]
                            mu_s = np.mean(hist_s, axis=0)
                            sd_s = np.std(hist_s, axis=0, ddof=1) + 1e-8
                            sh_s = np.clip((mu_s / sd_s) * np.sqrt(252.0), -1.0, 3.0)
                            cov = np.cov(hist_v, rowvar=False, ddof=1)
                            w_erc = solve_erc_weights(cov)
                            tilt = np.exp(0.35 * sh_s)
                            w_raw = w_erc * tilt
                            w_raw = np.clip(w_raw / w_raw.sum(), 0.10, 0.45)
                            w_tgt = w_raw / w_raw.sum()
                        else:
                            w_tgt = np.ones(K, dtype=float) / K

            if i > 0:
                rebal_d = 0.5 * float(np.sum(np.abs(w_tgt - w_cur)))
                cost = 2.0 * cost_one_side * rebal_d
            w_cur = w_tgt.copy()

        w_hist[i] = w_cur
        r_day = float(np.dot(w_cur, R[i])) - cost
        val *= (1.0 + r_day)
        nav[i] = val
        tot_turn[i] = float(np.dot(w_cur, T_mat[i])) + rebal_d

        # Drift weights
        drifted = w_cur * (1.0 + R[i])
        s_dr = float(drifted.sum())
        if s_dr > 1e-12:
            w_cur = drifted / s_dr

    nav_s = pd.Series(nav, index=idx)
    turn_s = pd.Series(tot_turn, index=idx)
    avg_w = {s: num(float(w_hist[:, j].mean()), 4) for j, s in enumerate(sleeve_names)}
    return nav_s, turn_s, avg_w


def main():
    t0 = time.time()
    log("=== S3R2: CUHK Multi-Alpha Fusion (4-Alpha + Independent Portfolio Construction) ===")

    # 1. Load S3R1 exact reference NAVs (PLEDGE_SUB10_LAG0, SLEEVE_B_P0VETO_D4, V8_S5_Combo)
    s3_navs_df = pd.read_csv(os.path.join(CHECKPOINTS, "s3_r1_navs.csv"), index_col=0, parse_dates=True)
    s3_navs_df.index = pd.to_datetime([str(x)[:10] for x in s3_navs_df.index])
    nav_s5_ref = s3_navs_df["V8_S5_Combo"].astype(float)
    nav_p0_ref = s3_navs_df["PLEDGE_SUB10_LAG0"].astype(float)
    nav_sb_ref = s3_navs_df["SLEEVE_B_P0VETO_D4"].astype(float)
    # Approximate daily turn series from S3R1 audit JSON annualized turnover for portfolio reporting
    with open(os.path.join(CHECKPOINTS, "s3_r1_p0_p1_audit.json"), "r", encoding="utf-8") as fh:
        s3_json = json.load(fh)
    p0_ann_turn = float(s3_json["p0_pledge_lag_stress"]["PLEDGE_SUB10_LAG0"]["full"]["annualized_turnover"])
    sb_ann_turn = float(s3_json["p1_sleeve_b_surgery"]["SLEEVE_B_P0VETO_D4"]["metrics"]["full"]["annualized_turnover"])
    turn_p0_ref = pd.Series(p0_ann_turn / 252.0, index=nav_p0_ref.index)
    turn_sb_ref = pd.Series(sb_ann_turn / 252.0, index=nav_sb_ref.index)

    # 2. Build PIT-1800 context & baseline inputs
    cx = hb.BlackboxContext(mode="unseal", use_ext_data=True, _unseal_token=hb.UNSEAL_TOKEN)
    base = hb.build_v8_baseline_inputs(cx)
    base_block, v8_block = base["block"], base["v8_veto15"]
    panels = base["inputs"]["panels"]
    dy_ttm = np.array(panels["DY_TTM"], dtype=np.float32)
    roejq = np.array(panels["ROEJQ"], dtype=np.float32)
    div_audit = base["inputs"]["audit"].get("div", {"violations_outside_notice_window": 0})
    assert div_audit.get("violations_outside_notice_window", 0) == 0, div_audit

    pool = cx.pool
    for k in list(base.keys()):
        if k not in ("score",):
            base.pop(k, None)
    del base
    cx._v11_cache.pop("fund", None)
    gc.collect()

    risk = r1.build_risk_panels(cx)
    beta15 = v8.make_veto(risk["beta120"], pool, base_block, "high", 0.15)[0]
    maxdd15 = v8.make_veto(risk["maxdd60"], pool, base_block, "high", 0.15)[0]
    risk.clear()
    gc.collect()
    s5_block = v8_block | beta15 | maxdd15
    valid_mask = pool & (~s5_block)

    # 3. Load Qlib VWAP panel directly & construct CUHK 4-Alpha scores (strictly causal <= t)
    log("[Phase 1] Loading Qlib VWAP & building 4 independent CUHK Alpha panels...")
    vwap = load_qlib_panel(cx, "vwap")
    close = cx.close.astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        vwap_dev = np.where((vwap > 1e-6) & np.isfinite(vwap) & np.isfinite(close), (close / vwap) - 1.0, np.nan).astype(np.float32)
    med_abs_dev = float(np.nanmedian(np.abs(vwap_dev[valid_mask])))
    log(f"  VWAP sanity check: median(|close/vwap - 1|) = {med_abs_dev:.5f} (finite={np.isfinite(vwap_dev[valid_mask]).mean():.3f})")
    assert med_abs_dev < 0.05, f"VWAP scale mismatch: {med_abs_dev}"

    # Daily returns & rolling vol
    ret1 = np.full_like(close, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        ret1[1:] = close[1:] / np.where(close[:-1] > 1e-6, close[:-1], np.nan) - 1.0
    vol20 = rolling_std_causal(ret1, 20)
    vol60 = rolling_std_causal(ret1, 60)

    def lag_ret(k1: int, k0: int = 0) -> np.ndarray:
        """Return from t-k1 to t-k0 (strictly causal <= t)."""
        out = np.full_like(close, np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            num_p = close if k0 == 0 else np.vstack([np.full((k0, cx.N), np.nan, dtype=np.float32), close[:-k0]])
            den_p = np.vstack([np.full((k1, cx.N), np.nan, dtype=np.float32), close[:-k1]])
            out = num_p / np.where(den_p > 1e-6, den_p, np.nan) - 1.0
        return out.astype(np.float32)

    ret10 = lag_ret(10, 0)
    ret20 = lag_ret(20, 0)
    ret120_skip20 = lag_ret(120, 20)

    # Alpha 1: VWAP (low close-vs-VWAP chase premium over 5d & 20d)
    vwap_dev5 = rolling_mean_causal(vwap_dev, 5)
    vwap_dev20 = rolling_mean_causal(vwap_dev, 20)
    score_vwap = 0.50 * cs_rank_pct(-vwap_dev5, valid_mask) + 0.50 * cs_rank_pct(-vwap_dev20, valid_mask)

    # Alpha 2: Dividend (strictly PIT DY_TTM + ROE quality guard)
    score_div = 0.70 * cs_rank_pct(dy_ttm, valid_mask) + 0.30 * cs_rank_pct(roejq, valid_mask)

    # Alpha 3: Reversion (volatility-adjusted short-term reversal 10d + 20d)
    with np.errstate(divide="ignore", invalid="ignore"):
        rev10 = -ret10 / (vol20 + 1e-4)
        rev20 = -ret20 / (vol20 + 1e-4)
    score_rev = 0.50 * cs_rank_pct(rev10, valid_mask) + 0.50 * cs_rank_pct(rev20, valid_mask)

    # Alpha 4: Momentum (risk-adjusted 120d skip-20d momentum)
    with np.errstate(divide="ignore", invalid="ignore"):
        mom_raw = ret120_skip20 / (vol60 + 1e-4)
    score_mom = cs_rank_pct(mom_raw, valid_mask)

    # Compute forward 20d return for RankIC audit
    fwd20 = np.full_like(close, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        fwd20[:-20] = close[20:] / np.where(close[:-20] > 1e-6, close[:-20], np.nan) - 1.0

    alpha_scores = {
        "ALPHA_VWAP": score_vwap,
        "ALPHA_DIV": score_div,
        "ALPHA_REV": score_rev,
        "ALPHA_MOM": score_mom,
    }

    # 4. Run each of the 4 CUHK Alpha sleeves independently in ApexSim (exact S5 3-Veto)
    log("[Phase 2] Running 4 independent CUHK Alpha sleeves (PIT-1800 T+1 open, Top15, drop4, SW2cap2)...")
    cfg_base = dict(ve.BASE_CFG)
    sleeve_results = {}
    sleeve_navs = {
        "PLEDGE_SUB10": nav_p0_ref,
        "SLEEVE_B": nav_sb_ref,
    }
    sleeve_turns = {
        "PLEDGE_SUB10": turn_p0_ref,
        "SLEEVE_B": turn_sb_ref,
    }

    for aname, ascore in alpha_scores.items():
        ic_dev = compute_rank_ic(ascore, fwd20, valid_mask, cx.dates, *WINDOWS["dev"])
        ic_val = compute_rank_ic(ascore, fwd20, valid_mask, cx.dates, *WINDOWS["val"])
        ic_oos = compute_rank_ic(ascore, fwd20, valid_mask, cx.dates, *WINDOWS["pseudo_oos_2526"])
        bt = s3r1.sim_stock_custom(cx, aname, ascore, s5_block, cfg_base)
        ms = s3r1.stock_metrics(bt)
        ns = s3r1.nav_to_series(bt["nav"])
        ts = s3r1.nav_to_series(bt["turn_series"])
        sleeve_navs[aname] = ns
        sleeve_turns[aname] = ts

        idx = nav_p0_ref.index.intersection(ns.index)
        corr_p0 = float(nav_p0_ref.reindex(idx).pct_change().corr(ns.reindex(idx).pct_change()))
        corr_sb = float(nav_sb_ref.reindex(idx).pct_change().corr(ns.reindex(idx).pct_change()))
        sleeve_results[aname] = {
            "rank_ic": {"dev": ic_dev, "val": ic_val, "pseudo_oos_2526": ic_oos},
            "metrics": ms,
            "corr_vs_PLEDGE_SUB10": num(corr_p0, 4),
            "corr_vs_SLEEVE_B": num(corr_sb, 4),
        }
        f = ms["full"]
        log(f"  {aname:12s}: CAGR={100*f['cagr']:.2f}% MDD={100*f['max_drawdown']:.2f}% Sh={f['sharpe']:.4f} Cal={f['calmar']:.4f} Turn={f['annualized_turnover']:.2f} CorrP0={corr_p0:.4f} IC(dev/oos)={ic_dev['mean_ic']}/{ic_oos['mean_ic']}")

    # Daily return correlation matrix across all 6 sleeves
    all_names = ["PLEDGE_SUB10", "SLEEVE_B", "ALPHA_VWAP", "ALPHA_DIV", "ALPHA_REV", "ALPHA_MOM"]
    common_idx = nav_p0_ref.index
    for nm in all_names:
        common_idx = common_idx.intersection(sleeve_navs[nm].index)
    ret_df = pd.DataFrame({nm: sleeve_navs[nm].reindex(common_idx).pct_change() for nm in all_names}).dropna()
    corr_matrix = {r: {c: num(float(ret_df[r].corr(ret_df[c])), 4) for c in all_names} for r in all_names}
    log("  Correlation vs PLEDGE_SUB10: " + ", ".join(f"{nm}={corr_matrix['PLEDGE_SUB10'][nm]}" for nm in all_names[1:]))

    # 5. Phase 3: Independent Portfolio Construction System (strictly causal t-1, 20d rebal, 0.2% cost)
    log("[Phase 3] Testing Independent Portfolio Construction architectures...")
    cuhk4 = ["ALPHA_VWAP", "ALPHA_DIV", "ALPHA_REV", "ALPHA_MOM"]
    low_corr3 = ["ALPHA_VWAP", "ALPHA_DIV", "ALPHA_MOM"]

    pc_configs = [
        # Pure CUHK-4 standalone
        ("CUHK4_EW", cuhk4, "ew", None, 0.0, None),
        ("CUHK4_InvVol", cuhk4, "invvol", None, 0.0, None),
        ("CUHK4_ERC", cuhk4, "erc", None, 0.0, None),
        ("CUHK4_DynSharpe", cuhk4, "dyn_sharpe", None, 0.0, None),
        # PLEDGE_SUB10 + CUHK-4 sleeves (Independent PC)
        ("P0_80_CUHK4_ERC_20", ["PLEDGE_SUB10"] + cuhk4, "erc_floor", "PLEDGE_SUB10", 0.80, None),
        ("P0_70_CUHK4_ERC_30", ["PLEDGE_SUB10"] + cuhk4, "erc_floor", "PLEDGE_SUB10", 0.70, None),
        ("P0_75_CUHK4_DYN_25", ["PLEDGE_SUB10"] + cuhk4, "dyn_sharpe_floor", "PLEDGE_SUB10", 0.75, None),
        # PLEDGE_SUB10 + Low-Corr 3 (VWAP + Dividend + Momentum, skipping Reversion)
        ("P0_80_VDM_ERC_20", ["PLEDGE_SUB10"] + low_corr3, "erc_floor", "PLEDGE_SUB10", 0.80, None),
        ("P0_70_VDM_ERC_30", ["PLEDGE_SUB10"] + low_corr3, "erc_floor", "PLEDGE_SUB10", 0.70, None),
        # Full 6-Sleeve Multi-Alpha Fusion (PLEDGE_SUB10 + SLEEVE_B + CUHK-4)
        ("FUSION6_ERC_F70", all_names, "erc_floor", "PLEDGE_SUB10", 0.70, None),
        ("FUSION6_ERC_F60", all_names, "erc_floor", "PLEDGE_SUB10", 0.60, None),
        ("FUSION6_INVVOL_F70", all_names, "invvol_floor", "PLEDGE_SUB10", 0.70, None),
        ("FUSION6_DYN_F70", all_names, "dyn_sharpe_floor", "PLEDGE_SUB10", 0.70, None),
        ("FUSION6_DYN_F60", all_names, "dyn_sharpe_floor", "PLEDGE_SUB10", 0.60, None),
        # 5-Sleeve (PLEDGE_SUB10 + SLEEVE_B + VWAP + Dividend + Momentum)
        ("FUSION5_VDM_ERC_F70", ["PLEDGE_SUB10", "SLEEVE_B"] + low_corr3, "erc_floor", "PLEDGE_SUB10", 0.70, None),
        ("FUSION5_VDM_DYN_F70", ["PLEDGE_SUB10", "SLEEVE_B"] + low_corr3, "dyn_sharpe_floor", "PLEDGE_SUB10", 0.70, None),
    ]

    ret_s5_arr = nav_s5_ref.pct_change().dropna().to_numpy(dtype=float)
    ret_p0_arr = nav_p0_ref.pct_change().dropna().to_numpy(dtype=float)

    pc_results = {}
    pc_navs = {}
    for name, slist, method, core_nm, cfloor, fw in pc_configs:
        ns, ts, avg_w = portfolio_construct_multi_sleeve(
            sleeve_navs, sleeve_turns, slist,
            method=method, core_name=core_nm, core_floor=cfloor, fixed_weights=fw,
            rebal_freq=20, cost_one_side=0.002,
        )
        pc_navs[name] = ns
        ms = {w: r1.metrics(ns, ts, *rng) for w, rng in WINDOWS.items()}
        r_bl = ns.pct_change().dropna().to_numpy(dtype=float)
        nmin = min(len(r_bl), len(ret_s5_arr), len(ret_p0_arr))
        boot_s5 = r4b.block_bootstrap_sharpe_diff(r_bl[-nmin:], ret_s5_arr[-nmin:])
        boot_p0 = r4b.block_bootstrap_sharpe_diff(r_bl[-nmin:], ret_p0_arr[-nmin:])
        pc_results[name] = {
            "sleeves": slist,
            "method": method,
            "core_floor": cfloor,
            "avg_weights": avg_w,
            "metrics": ms,
            "bootstrap_vs_V8_S5_Combo": boot_s5,
            "bootstrap_vs_PLEDGE_SUB10": boot_p0,
        }
        f = ms["full"]
        oos = ms["pseudo_oos_2526"]
        log(f"  {name:22s}: CAGR={100*f['cagr']:.2f}% MDD={100*f['max_drawdown']:.2f}% Sh={f['sharpe']:.4f} Cal={f['calmar']:.4f} OOS={100*oos['cagr']:.2f}% BootP0={boot_p0['positive_frac']}")

    # 6. Phase 4: V13 All-Weather Linkage (V13_Bal_Hyst)
    log("[Phase 4] Linking top Multi-Alpha Fusion candidates to V13_Bal_Hyst...")
    u = vc.load_universe()
    orig_results = vc.RESULTS_DIR
    tmp = os.path.join(CHECKPOINTS, "s3_r2_v13_tmp")
    os.makedirs(tmp, exist_ok=True)
    shutil.copyfile(os.path.join(orig_results, "market_signals.csv"), os.path.join(tmp, "market_signals.csv"))
    exact0 = vc._read_nav(os.path.join(orig_results, "stock_cores_navs.csv"))

    # Select top candidates by stock Sharpe & Calmar + key references
    ranked_by_sh = sorted(
        [k for k in pc_results if not k.startswith("CUHK4_")],
        key=lambda k: pc_results[k]["metrics"]["full"]["sharpe"],
        reverse=True,
    )
    ranked_by_cal = sorted(
        [k for k in pc_results if not k.startswith("CUHK4_")],
        key=lambda k: pc_results[k]["metrics"]["full"]["calmar"],
        reverse=True,
    )
    v13_pick = []
    for k in ["CUHK4_ERC"] + ranked_by_sh[:4] + ranked_by_cal[:3]:
        if k not in v13_pick:
            v13_pick.append(k)

    v13_results = {}
    try:
        vc.RESULTS_DIR = tmp
        exact0.to_csv(os.path.join(tmp, "stock_cores_navs.csv"), encoding="utf-8-sig")
        sb = r4.build_strategies(u)[0]["V13_Bal_Hyst"]
        r_base, base_rets = r4b.eval_variant("V13_Bal_Hyst_BASE", sb["target"], sb["ret"], sb["rebal"], sb["deadband"], sb["code"])
        v13_results["V13_Bal_Hyst_BASE"] = r_base

        # Exact S3R1 references
        for ref_name, ref_nav in [
            ("V13_PLEDGE_LAG0", nav_p0_ref),
            ("V13_BLEND_80P0_20B", s3_navs_df["BLEND_80P0_20B"].astype(float)),
        ]:
            rv, _ = s3r1.eval_v13_with_stock_nav(u, exact0, tmp, ref_nav, ref_name, base_rets)
            v13_results[ref_name] = rv
            log(f"  [REF] {ref_name:24s}: CAGR={100*rv['cagr']:.2f}% MDD={100*rv['mdd']:.2f}% Sh={rv['sharpe']:.4f} Cal={rv['calmar']:.4f} 2022={100*rv['ret_2022']:.2f}% OOS={100*rv['pseudo_oos2526_cagr']:.2f}%")

        for pname in v13_pick:
            lname = f"V13_{pname}"
            rv, _ = s3r1.eval_v13_with_stock_nav(u, exact0, tmp, pc_navs[pname], lname, base_rets)
            v13_results[lname] = rv
            log(f"  [NEW] {lname:24s}: CAGR={100*rv['cagr']:.2f}% MDD={100*rv['mdd']:.2f}% Sh={rv['sharpe']:.4f} Cal={rv['calmar']:.4f} 2022={100*rv['ret_2022']:.2f}% OOS={100*rv['pseudo_oos2526_cagr']:.2f}%")
    finally:
        vc.RESULTS_DIR = orig_results
        shutil.rmtree(tmp, ignore_errors=True)

    # Save NAVs & JSON
    nav_out = {
        "V8_S5_Combo": nav_s5_ref,
        "PLEDGE_SUB10": nav_p0_ref,
        "SLEEVE_B": nav_sb_ref,
    }
    for aname in alpha_scores:
        nav_out[aname] = sleeve_navs[aname]
    for pname in v13_pick:
        nav_out[pname] = pc_navs[pname]
    nav_df = pd.DataFrame(nav_out)
    nav_df.index.name = "date"
    nav_df.to_csv(OUT_NAVS, encoding="utf-8-sig")

    payload = {
        "meta": {
            "script": "factor_mining/scripts/run_s3_r2_cuhk_multi_alpha.py",
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "runtime_seconds": round(time.time() - t0, 2),
            "vwap_median_abs_dev": num(med_abs_dev, 6),
            "div_pit_violations": int(div_audit["violations_outside_notice_window"]),
        },
        "cuhk_4_sleeves": sleeve_results,
        "daily_return_corr_matrix": corr_matrix,
        "portfolio_construction": pc_results,
        "v13_integration": v13_results,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    log(f"=== S3R2 DONE in {time.time() - t0:.1f}s -> {OUT_JSON} ===")


if __name__ == "__main__":
    main()

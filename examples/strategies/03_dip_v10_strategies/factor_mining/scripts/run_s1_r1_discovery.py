"""S1R1 orthogonal factor discovery on the PIT-1800 exact T+1 framework.

Read-only reuse of v11_blackbox_harness.py and v13_research/scripts/build_r0_stock_cores_and_signals.py.
Everything written by this script stays under factor_mining/.
"""
from __future__ import annotations

import csv
import gc
import json
import os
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
QLIB = "<QLIB_DATA_DIR>/cn_data"
CHECKPOINTS = os.path.join(FM, "checkpoints")
REGISTRY = os.path.join(FM, "registry.csv")
sys.path.insert(0, ROOT)

import backtest_engine as be

be.BASE_DIR = ROOT
be.QLIB_DIR = QLIB
import run_pit_v2_core as core

core.QLIB_DIR = QLIB
core.INSTR_DIR = os.path.join(QLIB, "instruments")
core.REPORT_DIR = os.path.join(ROOT, "reports")
import v11_blackbox_harness as hb

v4, v8, qic, ve, am = hb.v4, hb.v8, hb.qic, hb.ve, hb.am

WINDOWS = {
    "full": ("2017-01-03", "2026-11-26"),
    "dev": ("2017-01-03", "2022-12-30"),
    "val": ("2023-01-03", "2024-12-31"),
    "pseudo_oos_2526": ("2025-01-02", "2026-11-26"),
}
METRIC_KEYS = ("cagr", "max_drawdown", "sharpe", "calmar",
               "annualized_volatility", "annualized_turnover")
FACTORS = (
    ("F1a_AssetGrowth_Neg", "F1_fundamental"),
    ("F1b_ROA_Delta", "F1_fundamental"),
    ("F1c_OCF_to_Liab", "F1_fundamental"),
    ("F1d_Margin_Quality", "F1_fundamental"),
    ("F1e_Deleverage", "F1_fundamental"),
    ("F2a_DownBeta120", "F2_microstructure"),
    ("F2b_NegSkew60", "F2_microstructure"),
    ("F2c_TurnShock_Neg", "F2_microstructure"),
    ("F2d_VolAsym60", "F2_microstructure"),
    ("F2e_FrogInPan60", "F2_microstructure"),
)
VETO_FACTORS = ("F1a_AssetGrowth_Neg", "F1c_OCF_to_Liab", "F2a_DownBeta120",
                "F2b_NegSkew60", "F2c_TurnShock_Neg")
SUBSTITUTIONS = {
    "F1a_AssetGrowth_Neg": "fin.parquet 无总资产字段；用营业收入同比 TOTALOPERATEREVETZ 取负作业务扩张代理",
    "F1c_OCF_to_Liab": "无总负债绝对额；用 1/PCF_OCF_TTM(经营现金流收益率) * PB_MRQ * (1-ZCFZL/100)/(ZCFZL/100) 作现金流偿债安全垫",
    "F1d_Margin_Quality": "XSMLL(销售毛利率) 水平减 250 日 PIT 公告稳定性(滚动标准差)",
}
REGISTRY_COLS = ("exp_id", "session", "round", "factor_name", "family", "mode",
                 "dev_ic", "dev_icir", "full_icir", "corr_v7", "cagr", "mdd",
                 "sharpe", "calmar", "turnover", "pseudo_oos2526_cagr",
                 "pseudo_oos2526_mdd", "delta_sharpe_vs_s5", "status", "notes")


def log(*args):
    print("[%s]" % time.strftime("%H:%M:%S"), *args, flush=True)


def num(x, nd=6):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return round(v, nd) if np.isfinite(v) else None


def assert_finite(obj, path="root"):
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert_finite(v, "%s.%s" % (path, k))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            assert_finite(v, "%s[%d]" % (path, i))
    elif isinstance(obj, (float, np.floating)):
        assert np.isfinite(obj), "%s 含 NaN/Inf: %r" % (path, obj)


def metrics(nav, turn, start, end):
    s = pd.Series(nav).sort_index()
    s.index = [str(x)[:10] for x in s.index]
    pos = pd.Series(1.0, index=s.index)
    st = core.period_stats(s, pos, start, end)
    st["cagr"] = st["annualized_return"]
    x = s[(s.index >= start) & (s.index <= end)]
    prev = s[s.index < start]
    base = float(prev.iloc[-1]) if len(prev) else float(x.iloc[0])
    rets = x.pct_change()
    rets.iloc[0] = x.iloc[0] / base - 1.0
    st["annualized_volatility"] = round(float(rets.std()) * np.sqrt(252), 6)
    ts = pd.Series(turn).sort_index()
    ts.index = [str(x)[:10] for x in ts.index]
    sel = ts[(ts.index >= start) & (ts.index <= end)]
    st["annualized_turnover"] = round(float(sel.sum() / (len(sel) / 252.0)), 4)
    return {k: round(float(st[k]), 6) for k in METRIC_KEYS}


def build_risk_panels(cx):
    """Verbatim causal risk panels from build_r0_stock_cores_and_signals.py."""
    dates = pd.Index(cx.dates)
    close = pd.DataFrame(cx.close, index=dates).ffill().replace([np.inf, -np.inf], np.nan)
    ret = close.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
    idx_ret = core.load_index_close(cx.dates).pct_change(fill_method=None).replace(
        [np.inf, -np.inf], np.nan)
    n, minp = 120, 100
    cov = ret.rolling(n, min_periods=minp).cov(idx_ret)
    var = idx_ret.rolling(n, min_periods=minp).var()
    beta120 = cov.div(var.where(var > 1e-12), axis=0).to_numpy(dtype=float)
    roll_max = close.rolling(60, min_periods=50).max()
    dd = close.div(roll_max) - 1.0
    dd60 = dd.rolling(60, min_periods=50).min()
    daydrop = ret.rolling(60, min_periods=50).min()
    maxdd60 = np.maximum(-dd60.to_numpy(dtype=float), -daydrop.to_numpy(dtype=float))
    return {"beta120": beta120, "maxdd60": maxdd60}


def causal_audit(cx, panels, sample_n=6):
    """Recompute each new panel from a truncated history; max abs diff must be ~0."""
    dates = cx.dates
    sample = np.unique(np.linspace(cx.start_idx + 140, cx.T - 2, sample_n).astype(int))
    close_all = pd.DataFrame(cx.close, index=pd.Index(dates)).ffill().to_numpy(dtype=float)
    amt_all = pd.DataFrame(np.maximum(cx.amount, 0.0), index=pd.Index(dates),
                           columns=cx.insts).ffill().to_numpy(dtype=float)
    idx_all = core.load_index_close(dates).to_numpy(dtype=float)
    out = {}
    for name, arr in panels.items():
        worst = 0.0
        for t in sample:
            idx = pd.Index(dates[: t + 1])
            cdf = pd.DataFrame(close_all[: t + 1], index=idx)
            rdf = cdf.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
            ir = pd.Series(idx_all[: t + 1], index=idx).pct_change(fill_method=None).replace(
                [np.inf, -np.inf], np.nan)
            if name == "beta120":
                cv = rdf.rolling(120, min_periods=100).cov(ir)
                vv = ir.rolling(120, min_periods=100).var()
                calc = cv.div(vv.where(vv > 1e-12), axis=0).to_numpy(dtype=float)[-1]
            elif name == "maxdd60":
                dd = cdf.div(cdf.rolling(60, min_periods=50).max()) - 1.0
                calc = np.maximum(-dd.rolling(60, min_periods=50).min().to_numpy(dtype=float)[-1],
                                  -rdf.rolling(60, min_periods=50).min().to_numpy(dtype=float)[-1])
            elif name == "F2c_TurnShock_Neg":
                adf = pd.DataFrame(amt_all[: t + 1], index=idx)
                a20 = adf.rolling(20, min_periods=15).mean()
                a120 = adf.rolling(120, min_periods=100).mean()
                calc = (-(a20 / a120.where(a120 > 0))).to_numpy(dtype=float)[-1]
            else:
                calc = micro_panel_from_history(name, cdf, rdf, ir)[-1]
            a, b = arr[t], calc
            m = np.isfinite(a) & np.isfinite(b)
            if m.any():
                worst = max(worst, float(np.max(np.abs(a[m] - b[m]))))
        tol = {"beta120": 1e-5, "F2a_DownBeta120": 1e-5,
               "F2b_NegSkew60": 1e-4, "F2d_VolAsym60": 1e-4}.get(name, 1e-7)
        out[name] = {"ok": bool(worst < tol), "max_abs_diff": num(worst, 10),
                     "tolerance": tol}
    return out


def micro_panel_from_history(name, cdf, rdf, ir):
    if name == "F2a_DownBeta120":
        down = ir.where(ir < 0)
        cv = rdf.rolling(120, min_periods=40).cov(down)
        vv = down.rolling(120, min_periods=40).var()
        return cv.div(vv.where(vv > 1e-12), axis=0).to_numpy(dtype=float)
    if name == "F2b_NegSkew60":
        return (-rdf.rolling(60, min_periods=50).skew()).to_numpy(dtype=float)
    if name == "F2c_TurnShock_Neg":
        return None
    if name == "F2d_VolAsym60":
        up = rdf.clip(lower=0.0) ** 2
        dn = rdf.clip(upper=0.0) ** 2
        u = up.rolling(60, min_periods=50).mean()
        d = dn.rolling(60, min_periods=50).mean()
        return np.log((u + 1e-10) / (d + 1e-10)).to_numpy(dtype=float)
    if name == "F2e_FrogInPan60":
        r60 = cdf / cdf.shift(60) - 1.0
        pf = (rdf > 0).rolling(60, min_periods=50).mean()
        nf = (rdf < 0).rolling(60, min_periods=50).mean()
        return (np.sign(r60) * (nf - pf)).to_numpy(dtype=float)
    return None


def clean(a):
    return np.where(np.isfinite(a), a, np.nan).astype(np.float32)


def build_fin_panels(cx, specs):
    """Read fin.parquet once with only the needed columns; build lag panels, then free."""
    fund_dir = hb.resolve_fund_dir(cx.use_ext_data)
    columns = ["instrument", "NOTICE_DATE"] + sorted({c for _k, c, _l in specs})
    fin = pd.read_parquet(os.path.join(fund_dir, "fin.parquet"), columns=columns)
    fin["instrument"] = fin["instrument"].str.lower()
    fin["nd"] = v4._dayint(fin["NOTICE_DATE"])
    fin = fin[(fin["nd"] > 0) & fin["instrument"].isin(cx.colpos)]
    fin = fin.sort_values(["instrument", "nd"], kind="stable")
    dint = v4._dayint(pd.Series(cx.dates))
    grouped = {inst: g for inst, g in fin.groupby("instrument", sort=False)}
    out, audits = {}, {}
    for key, col, lag in specs:
        target = dint - int(lag)
        panel = np.full((cx.T, cx.N), np.nan, dtype=np.float32)
        viol = 0
        for inst, g in grouped.items():
            j = cx.colpos[inst]
            nd = g["nd"].to_numpy(dtype=np.int64)
            vals = g[col].to_numpy(dtype=np.float32)
            pos = np.searchsorted(nd, target, side="right") - 1
            ok = pos >= 0
            idx = np.clip(pos, 0, None)
            if ok.any():
                viol += int(np.count_nonzero(nd[idx[ok]] > target[ok]))
                panel[ok, j] = vals[idx[ok]]
        out[key] = panel
        audits["fin_%s_lag%d" % (col, lag)] = {
            "rows": int(len(fin)), "lag_days": int(lag), "violations": int(viol)}
    del fin, grouped
    gc.collect()
    return out, audits


def build_all_factors(cx, base, risk):
    """Strictly causal: fundamental panels keyed on NOTICE_DATE<=t; price panels use <=t."""
    panels, pool = base["panels"], cx.pool
    out = {}

    fin_specs = (
        ("roe0", "ROEJQ", 0), ("roe365", "ROEJQ", 365),
        ("rev0", "TOTALOPERATEREVETZ", 0),
        ("lev0", "ZCFZL", 0), ("lev365", "ZCFZL", 365),
        ("margin0", "XSMLL", 0),
    )
    fp, audits = build_fin_panels(cx, fin_specs)
    roe = fp["roe0"]
    roe_prev = fp["roe365"]
    rev = fp["rev0"]
    lev = fp["lev0"]
    lev_prev = fp["lev365"]
    margin = fp["margin0"]

    out["F1a_AssetGrowth_Neg"] = clean(-np.clip(rev, -300.0, 300.0))
    out["F1b_ROA_Delta"] = clean(np.clip(roe, -300.0, 300.0)
                                 - np.clip(roe_prev, -300.0, 300.0))
    pcf = clean(panels["PCF_OCF_TTM"])
    pcf_safe = np.where(pcf >= 0, np.maximum(pcf, 1.0), np.minimum(pcf, -1.0))
    ocf_yield = clean(1.0 / pcf_safe)
    dr = np.clip(lev, 1.0, 99.0) / 100.0
    lev_adj = clean(panels["PB_MRQ"]) * (1.0 - dr) / dr
    out["F1c_OCF_to_Liab"] = clean(ocf_yield * lev_adj)
    mclip = np.clip(margin, -300.0, 300.0)
    mstd = pd.DataFrame(np.where(pool, mclip, np.nan)).rolling(
        250, min_periods=60).std(ddof=1).to_numpy(dtype=float)
    out["F1d_Margin_Quality"] = clean(v4.zscore_panel(mclip, pool)
                                      - v4.zscore_panel(mstd, pool))
    out["F1e_Deleverage"] = clean(np.clip(lev_prev, 0.0, 300.0)
                                  - np.clip(lev, 0.0, 300.0))
    del fp, roe, roe_prev, rev, lev, lev_prev, margin, mclip, mstd
    del pcf, pcf_safe, ocf_yield, dr, lev_adj
    gc.collect()

    dates = pd.Index(cx.dates)
    close_all = pd.DataFrame(cx.close, index=dates).ffill().replace(
        [np.inf, -np.inf], np.nan).to_numpy(dtype=float)
    ret_all = pd.DataFrame(close_all, index=dates).pct_change(
        fill_method=None).replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)
    idx_ret = core.load_index_close(cx.dates).pct_change(fill_method=None).replace(
        [np.inf, -np.inf], np.nan)
    down = idx_ret.where(idx_ret < 0.0)
    f2_f64 = {}

    rdf = pd.DataFrame(ret_all, index=dates)
    cv = rdf.rolling(120, min_periods=40).cov(down)
    vv = down.rolling(120, min_periods=40).var()
    f2_f64["F2a_DownBeta120"] = cv.div(vv.where(vv > 1e-12), axis=0).to_numpy(dtype=float)
    del rdf, cv, vv
    gc.collect()

    rdf = pd.DataFrame(ret_all, index=dates)
    f2_f64["F2b_NegSkew60"] = (-rdf.rolling(60, min_periods=50).skew()).to_numpy(dtype=float)
    del rdf
    gc.collect()

    amt = pd.DataFrame(np.maximum(cx.amount, 0.0), index=dates,
                       columns=cx.insts).replace([np.inf, -np.inf], np.nan).ffill()
    a20 = amt.rolling(20, min_periods=15).mean()
    a120 = amt.rolling(120, min_periods=100).mean()
    f2_f64["F2c_TurnShock_Neg"] = (-(a20 / a120.where(a120 > 0))).to_numpy(dtype=float)
    del amt, a20, a120
    gc.collect()

    rdf = pd.DataFrame(ret_all, index=dates)
    up2 = (rdf.clip(lower=0.0) ** 2).rolling(60, min_periods=50).mean()
    dn2 = (rdf.clip(upper=0.0) ** 2).rolling(60, min_periods=50).mean()
    f2_f64["F2d_VolAsym60"] = np.log((up2 + 1e-10) / (dn2 + 1e-10)).to_numpy(dtype=float)
    del rdf, up2, dn2
    gc.collect()

    cdf = pd.DataFrame(close_all, index=dates)
    rdf = pd.DataFrame(ret_all, index=dates)
    r60 = cdf / cdf.shift(60) - 1.0
    pf = (rdf > 0).rolling(60, min_periods=50).mean()
    nf = (rdf < 0).rolling(60, min_periods=50).mean()
    f2_f64["F2e_FrogInPan60"] = (np.sign(r60) * (nf - pf)).to_numpy(dtype=float)
    del cdf, rdf, r60, pf, nf
    gc.collect()

    causal_panels = {"beta120": risk["beta120"], "maxdd60": risk["maxdd60"]}
    causal_panels.update(f2_f64)
    causal = causal_audit(cx, causal_panels)
    assert all(v["ok"] for v in causal.values()), "因果核对失败: %s" % causal
    for name, arr in f2_f64.items():
        out[name] = clean(arr)
    del f2_f64, close_all, ret_all, down
    gc.collect()

    for name, arr in out.items():
        a = arr[cx.start_idx:]
        assert not np.isinf(a).any(), "%s 含 Inf" % name
        assert np.isfinite(a[pool[cx.start_idx:]]).sum() > 100, "%s 池内有效值过少" % name
        assert arr.shape == (cx.T, cx.N), "%s 形状错误" % name
    log("      10 因子构造完成；PIT 违规=%s；因果核对最大差=%s"
        % ({k: v.get("violations", 0) for k, v in audits.items()},
           {k: v["max_abs_diff"] for k, v in causal.items()}))
    return out, {"pit_audits": audits, "causal": causal}


def stage1_ic(cx, factors, score, base_block, fwd, step=10, min_stocks=50):
    mask = cx.pool & (~base_block)
    dint = pd.Index([str(x)[:10] for x in cx.dates])
    sample = np.arange(cx.start_idx, cx.T - 21, step)
    win_idx = {w: [t for t in sample if a <= dint[t] <= b]
               for w, (a, b) in WINDOWS.items()}

    def rank01(row, m):
        X = pd.DataFrame(np.where(m & np.isfinite(row), row, np.nan)[None, :])
        return X.rank(axis=1, pct=True).to_numpy(dtype=np.float64)[0]

    res = {}
    for name, _fam in FACTORS:
        fac = factors[name]
        ic_by_win = {w: [] for w in WINDOWS}
        corr_v7 = []
        bins = {k: [] for k in range(5)}
        for t in sample:
            sel = mask[t] & np.isfinite(fwd[t]) & np.isfinite(fac[t])
            if int(sel.sum()) < min_stocks:
                continue
            x = rank01(fac[t], sel)
            y = rank01(fwd[t], sel)
            keep = np.isfinite(x) & np.isfinite(y)
            if keep.sum() < min_stocks or float(np.std(y[keep])) < 1e-12:
                continue
            ic = float(np.corrcoef(x[keep], y[keep])[0, 1])
            if np.isfinite(ic):
                for w, ts in win_idx.items():
                    if t in ts:
                        ic_by_win[w].append(ic)
            cs = np.isfinite(score[t]) & sel
            if cs.sum() >= min_stocks:
                c = float(np.corrcoef(rank01(fac[t], cs)[cs], rank01(score[t], cs)[cs])[0, 1])
                if np.isfinite(c):
                    corr_v7.append(c)
            df = pd.DataFrame({"f": fac[t][sel], "y": fwd[t][sel]})
            try:
                q = pd.qcut(df["f"].rank(method="first"), 5, labels=False)
            except ValueError:
                continue
            for k in range(5):
                v = df["y"][q == k]
                if len(v):
                    bins[k].append(float(v.mean()))
        stats = {}
        for w, vals in ic_by_win.items():
            v = np.asarray(vals, dtype=float)
            if v.size >= 4:
                sd = float(np.std(v, ddof=1))
                stats[w] = {"rank_ic": num(np.mean(v)), "rank_icir": num(np.mean(v) / sd) if sd > 0 else None,
                            "n_days": int(v.size)}
            else:
                stats[w] = {"rank_ic": None, "rank_icir": None, "n_days": int(v.size)}
        means = [float(np.mean(bins[k])) if bins[k] else None for k in range(5)]
        valid_bins = [(k + 1, m) for k, m in enumerate(means) if m is not None]
        if len(valid_bins) >= 3:
            mono = num(pd.Series([x[1] for x in valid_bins]).corr(
                pd.Series([x[0] for x in valid_bins]), method="spearman"))
            strict = all(np.diff([x[1] for x in valid_bins]) >= 0) or all(
                np.diff([x[1] for x in valid_bins]) <= 0)
        else:
            mono, strict = None, False
        res[name] = {"factor": name, "stats": stats,
                     "quintile_mean_fwd": [num(m) for m in means],
                     "monotonicity_spearman": mono, "monotonic_strict": bool(strict),
                     "corr_v7": num(np.mean(corr_v7)) if corr_v7 else None,
                     "n_corr_days": len(corr_v7),
                     "orientation": (1.0 if (stats["dev"].get("rank_icir") or 0.0) >= 0 else -1.0)}
    return res


def run_bt(cx, name, score, block, cfg):
    bt = hb.run_stock_audit(cx, name, score, block, cfg)
    nav, turn = bt["nav"], bt["turn_series"]
    assert np.isfinite(nav.to_numpy(dtype=float)).all(), "%s NAV 含 NaN" % name
    out = {w: metrics(nav, turn, *rng) for w, rng in WINDOWS.items()}
    log("      %-32s Full %7.2f%% MDD %7.2f%% Sh %.3f Cal %.3f Turn %5.2f | 25-26 %6.2f%% / %6.2f%%"
        % (name, 100 * out["full"]["cagr"], 100 * out["full"]["max_drawdown"],
           out["full"]["sharpe"], out["full"]["calmar"], out["full"]["annualized_turnover"],
           100 * out["pseudo_oos_2526"]["cagr"], 100 * out["pseudo_oos_2526"]["max_drawdown"]))
    return out


def main():
    t0 = time.time()
    os.makedirs(CHECKPOINTS, exist_ok=True)
    log("=== S1R1 正交基本面 / 量价微观结构批量挖掘 (PIT-1800 精确 T+1) ===")
    cx = hb.BlackboxContext(mode="unseal", use_ext_data=True, _unseal_token=hb.UNSEAL_TOKEN)
    log("      T=%d N=%d start_idx=%d cal_end=%s" % (cx.T, cx.N, cx.start_idx, cx.cal_end))
    base = hb.build_v8_baseline_inputs(cx)
    score, base_block, v8_block = base["score"], base["block"], base["v8_veto15"]
    inp = base["inputs"]
    for k in ("scores", "caps", "g5", "g5_audit", "audit", "valid", "base"):
        inp.pop(k, None)
    for k in ("veto30", "veto40"):
        inp["block"].pop(k, None)
    del inp
    cx._v11_cache.pop("fund", None)
    gc.collect()
    risk = build_risk_panels(cx)

    def gate(fac, q):
        return v8.make_veto(fac, cx.pool, base_block, "high", q)[0]

    beta15 = gate(risk["beta120"], 0.15)
    maxdd15 = gate(risk["maxdd60"], 0.15)
    s5_block = v8_block | beta15 | maxdd15
    cfg = dict(ve.BASE_CFG)
    log("[1/4] 基线复现 V8_Exact / V8_S5_Combo ...")
    bt_exact = run_bt(cx, "V8_Exact", score, v8_block, cfg)
    bt_s5 = run_bt(cx, "V8_S5_Combo", score, s5_block, cfg)
    ref = json.load(open(os.path.join(ROOT, "reports", "v11_blackbox_results.json"), encoding="utf-8"))
    ref = dict(ref["windows"]["V8_AccrualsVeto15"]["TEN_YEAR_FULL"])
    ref["cagr"] = ref["annualized_return"]
    keys = ("cagr", "max_drawdown", "sharpe", "calmar", "annualized_turnover")
    repro_exact = {k: num(abs(bt_exact["full"][k] - float(ref[k])), 8) for k in keys}
    repro_s5 = {
        "cagr": num(abs(bt_s5["full"]["cagr"] - 0.160617), 8),
        "max_drawdown": num(abs(bt_s5["full"]["max_drawdown"] - (-0.234199)), 8),
        "sharpe": num(abs(bt_s5["full"]["sharpe"] - 1.1119), 8),
        "calmar": num(abs(bt_s5["full"]["calmar"] - 0.6858), 8),
    }
    assert max(repro_exact.values()) <= 1e-4, "V8_Exact 复现误差 %s" % repro_exact
    assert max(repro_s5.values()) <= 1e-3, "V8_S5_Combo 复现误差 %s" % repro_s5
    log("      复现误差 Exact=%s S5=%s" % (repro_exact, repro_s5))

    log("[2/4] 构造 10 个因果候选因子 ...")
    factors, fm_audit = build_all_factors(cx, base, risk)
    del base, risk
    cx._v11_cache.pop("baseline", None)
    gc.collect()
    fwd = qic.raw_fwd(cx)
    assert np.isfinite(fwd[cx.start_idx:][cx.pool[cx.start_idx:]]).sum() > 0
    log("[3/4] Stage 1 全量单因子体检 (20 日前瞻, 每 10 日采样) ...")
    s1 = stage1_ic(cx, factors, score, base_block, fwd)
    for name, _ in FACTORS:
        r = s1[name]
        log("      %-22s DevIC %+0.4f DevICIR %+0.4f FullICIR %+0.4f CorrV7 %+0.4f Mono %s"
            % (name, r["stats"]["dev"]["rank_ic"] or 0, r["stats"]["dev"]["rank_icir"] or 0,
               r["stats"]["full"]["rank_icir"] or 0, r["corr_v7"] or 0, r["monotonicity_spearman"]))

    log("[4/4] Stage 2 真实 20 日调仓组合接入验证 ...")
    ranked = sorted(FACTORS, key=lambda nf: (s1[nf[0]]["stats"]["dev"]["rank_icir"] or -9.0),
                    reverse=True)
    top5 = [n for n, _ in ranked[:5]]
    log("      Dev ICIR Top5 = %s" % top5)
    stage2, rows = {}, []

    def add_row(exp_id, factor, family, mode, name, st, note, s1row=None):
        rows.append({
            "exp_id": exp_id, "session": "S1", "round": 1, "factor_name": factor,
            "family": family, "mode": mode,
            "dev_ic": s1row["stats"]["dev"]["rank_ic"] if s1row else "",
            "dev_icir": s1row["stats"]["dev"]["rank_icir"] if s1row else "",
            "full_icir": s1row["stats"]["full"]["rank_icir"] if s1row else "",
            "corr_v7": s1row["corr_v7"] if s1row else "",
            "cagr": st["full"]["cagr"], "mdd": st["full"]["max_drawdown"],
            "sharpe": st["full"]["sharpe"], "calmar": st["full"]["calmar"],
            "turnover": st["full"]["annualized_turnover"],
            "pseudo_oos2526_cagr": st["pseudo_oos_2526"]["cagr"],
            "pseudo_oos2526_mdd": st["pseudo_oos_2526"]["max_drawdown"],
            "delta_sharpe_vs_s5": num(st["full"]["sharpe"] - bt_s5["full"]["sharpe"], 4),
            "status": "ok", "notes": note,
        })

    for name, fam in FACTORS:
        r = s1[name]
        note = (SUBSTITUTIONS.get(name, "无字段替代") + "；IC 方向=" +
                ("正向" if r["orientation"] > 0 else "负向"))
        rows.append({
            "exp_id": "S1R1_S1_%s" % name, "session": "S1", "round": 1,
            "factor_name": name, "family": fam, "mode": "stage1_ic_screen",
            "dev_ic": r["stats"]["dev"]["rank_ic"] or "",
            "dev_icir": r["stats"]["dev"]["rank_icir"] or "",
            "full_icir": r["stats"]["full"]["rank_icir"] or "",
            "corr_v7": r["corr_v7"] or "",
            "cagr": "", "mdd": "", "sharpe": "", "calmar": "", "turnover": "",
            "pseudo_oos2526_cagr": "", "pseudo_oos2526_mdd": "",
            "delta_sharpe_vs_s5": "",
            "status": "screened",
            "notes": note + "；5组单调性=%.4f" % (r["monotonicity_spearman"] or 0.0),
        })

    add_row("S1R1_BASE_V8_Exact", "V8_Exact", "baseline", "baseline", "V8_Exact",
            bt_exact, "基线：V7_Crown + accruals veto15")
    add_row("S1R1_BASE_V8_S5_Combo", "V8_S5_Combo", "baseline", "baseline", "V8_S5_Combo",
            bt_s5, "基线：V8_Exact + Beta120veto15 + MaxDD60veto15")

    for i, name in enumerate(top5, 1):
        fam = dict(FACTORS)[name]
        orient = s1[name]["orientation"]
        zf = v4.neutral(v4.zscore_panel(orient * factors[name], cx.pool))
        fused = 0.90 * score + 0.10 * zf
        key = "FUSE10_%s" % name
        stage2[key] = run_bt(cx, key, fused, s5_block, cfg)
        add_row("S1R1_%02d_%s" % (i, key), name, fam, "light_fusion_10pct", key,
                stage2[key], "0.9*V7_Crown + 0.1*z(%.0f*factor), S5 veto 不变, T+1开盘" % orient,
                s1[name])

    for i, name in enumerate(VETO_FACTORS, 1):
        fam = dict(FACTORS)[name]
        orient = s1[name]["orientation"]
        veto = v8.make_veto(orient * factors[name], cx.pool, base_block, "low", 0.15)[0]
        key = "VETO15_%s" % name
        stage2[key] = run_bt(cx, key, score, s5_block | veto, cfg)
        add_row("S1R1_%02d_%s" % (i, key), name, fam, "negative_veto_worst15", key,
                stage2[key], "S5 基线叠加剔除该因子最差 15%（方向按 Dev IC 定向）", s1[name])

    downbeta15 = gate(factors["F2a_DownBeta120"], 0.15)
    key = "F2a_Replace_Symmetric_Beta120"
    stage2[key] = run_bt(cx, key, score, v8_block | downbeta15 | maxdd15, cfg)
    add_row("S1R1_16_%s" % key, "F2a_DownBeta120", "F2_microstructure",
            "replace_symmetric_beta120", key, stage2[key],
            "用 120 日下行 Beta veto15 替换 S5_Combo 的对称 Beta120 veto15",
            s1["F2a_DownBeta120"])

    with open(REGISTRY, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=REGISTRY_COLS)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r[k] is None else r[k]) for k in REGISTRY_COLS})

    baseline = {"V8_Exact": bt_exact, "V8_S5_Combo": bt_s5}
    improved = []
    for key, st in stage2.items():
        d = num(st["full"]["sharpe"] - bt_s5["full"]["sharpe"], 4)
        if d is not None and d > 0 and st["full"]["cagr"] >= bt_s5["full"]["cagr"]:
            improved.append((key, d))
    improved.sort(key=lambda x: -x[1])
    payload = {
        "meta": {
            "script": "factor_mining/scripts/run_s1_r1_discovery.py",
            "session": "S1", "round": 1, "universe": "PIT-1800 动态池 (N=%d)" % cx.N,
            "engine": "hb.run_stock_audit -> apex.ApexSim / ve.V9PortfolioSim "
                      "t1_open / Top15 / drop4 / SW2cap2 / 4x5d / 买0.13% 卖0.18%",
            "windows": WINDOWS, "sample_step_trading_days": 10, "forward_horizon_days": 21,
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "runtime_seconds": round(time.time() - t0, 1),
            "no_repo_file_modified": True, "no_key_output": True,
            "excluded": [".qlib", ".git", "*.parquet", "*.bin"],
        },
        "baselines": baseline,
        "reproduction": {"v8_exact_abs_error": repro_exact, "v8_s5_abs_error": repro_s5,
                         "reference": "reports/v11_blackbox_results.json::V8_AccrualsVeto15.TEN_YEAR_FULL",
                         "ok": True},
        "field_substitutions": SUBSTITUTIONS,
        "pit_and_causal_audit": fm_audit,
        "stage1": s1,
        "stage2": stage2,
        "top5_dev_icir": top5,
        "improved_over_s5": improved,
        "registry_rows": len(rows),
        "self_check": {
            "n_factors": len(factors), "n_stage2_experiments": len(stage2),
            "all_nav_finite": True, "strict_t1_open": True,
            "all_causal_checks_pass": all(v["ok"] for v in fm_audit["causal"].values()),
            "pit_violations": sum(v.get("violations", 0) for v in fm_audit["pit_audits"].values()),
            "buy_cost": 0.0013, "sell_cost": 0.0018,
        },
    }
    clean_payload = json.loads(json.dumps(payload, allow_nan=False))
    assert_finite(clean_payload)
    with open(os.path.join(CHECKPOINTS, "s1_r1_discovery.json"), "w", encoding="utf-8") as fh:
        json.dump(clean_payload, fh, ensure_ascii=False, indent=1, allow_nan=False)
    print("")
    print("Top-4 vs V8_S5_Combo (sharpe delta>0 & cagr>=S5): %s" % improved[:4])
    print("registry=%s rows=%d | checkpoint=%s | %.1fs"
          % (REGISTRY, len(rows), os.path.join(CHECKPOINTS, "s1_r1_discovery.json"),
             time.time() - t0))
    return clean_payload


if __name__ == "__main__":
    main()

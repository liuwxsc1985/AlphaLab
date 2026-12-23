#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
V6 跨资产宏观 ETF 策略族 (run_etf_rotation_v6_macro.py)

复用 run_etf_rotation_v5_frontier.py 的 15 只 ETF 池 / T+1 开盘撮合 / 往返 0.12%
成本 / IS(2019-2023)+OOS(2024-2026) 指标框架, 精确复现两条基线
(ETF_V3_CorrPen_VolTarget, ETF_V4_NoCashDrag), 并测试 6 个零前视多资产新范式。

严格约束: 只读本地 15 只 ETF CSV; 信号只用 T 日及以前的收盘数据, 由 base.backtest
于 T+1 开盘成交; 新 ETF 满 120 个有效交易日才入池; 所有目标权重非负且 sum<=1。
仅新建 reports/v10_etf_v6_results.json 与 reports/v10_etf_v6_navs.csv。
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import run_etf_rotation as base
import run_etf_rotation_v2 as v2
import run_etf_rotation_v3 as v3
import run_etf_rotation_v4_allweather as v4
import run_etf_rotation_v5_frontier as v5

BASE = Path(__file__).resolve().parent
REPORT_DIR = BASE / "reports"
OUT_JSON = REPORT_DIR / "v10_etf_v6_results.json"
OUT_NAV = REPORT_DIR / "v10_etf_v6_navs.csv"
V3_JSON = REPORT_DIR / "etf_v3_results.json"
V4_JSON = REPORT_DIR / "v6_etf_allweather_results.json"

START, END, IS_END, OOS_START = base.START, base.END, base.IS_END, base.OOS_START
ALL_CODES = list(v3.ALL_CODES)
MIN_VALID_DAYS = v3.MIN_VALID_DAYS
BOND_PRIMARY = "511010"
GOLD = "518880"
MOM_WINDOW = v3.RP_WINDOW          # 60

# V6 设计常量 (全部为固定设计参数, OOS 不参与任何选择/调参)
SHRINK = 0.20                       # 60d 协方差收缩强度 (向对角方差矩阵)
VOL_FLOOR = 0.01                    # 逆波动率分母下限, 防债券权重爆炸
DEADBAND = 0.05                     # 5% 权重漂移死区
REBAL_20 = 20                       # M1/M2 每 20 交易日调仓
ERC_UP, ERC_DOWN = 1.25, 0.65       # M2 趋势倾斜乘子
M5_TOPK, M5_CAP, M5_VOL_TARGET = 4, 0.35, 0.045
M6_BLEND = 0.50
HIGH_COST_SIDE = 0.0015             # 0.30% 往返 => 单边 0.15%

BASELINES = ["ETF_V3_CorrPen_VolTarget", "ETF_V4_NoCashDrag"]
V6_STRATS = [
    "M1_AllWeather_ERC",
    "M2_ERC_TrendTilt",
    "M3_MacroQuad_Mom",
    "M4_V4_Deadband_MultiMom",
    "M5_DualMom_VolCap45",
    "M6_MinVar_V4Blend",
]
STRATS = BASELINES + V6_STRATS

AW_GROUPS = dict(v4.ASSET_GROUPS)
QUAD_GROUPS = {
    "A股权益": list(AW_GROUPS["A股权益"]),
    "海外权益": list(AW_GROUPS["海外权益"]),
    "黄金": [GOLD],
    "债券": list(AW_GROUPS["债券避险"]),
}

STRATEGY_DESC = {
    "ETF_V3_CorrPen_VolTarget": "Baseline: V3 相关惩罚RP+趋势+单券上限+6%波动目标 (精确复现)",
    "ETF_V4_NoCashDrag": "Baseline: V4 A1 相关惩罚逆波动率(保留cap)+趋势减仓转债, 去现金拖累 (精确复现)",
    "M1_AllWeather_ERC": "M1: 四大类代表ETF, 60d收缩协方差迭代ERC, 20日调仓+5%权重死区",
    "M2_ERC_TrendTilt": "M2: ERC基准, 各类close>MA120则x1.25否则x0.65后归一, 20日调仓",
    "M3_MacroQuad_Mom": "M3: A股权益/海外权益/黄金/债券四组, 类间逆波动率, 类内60d动量最优, 负动量转债",
    "M4_V4_Deadband_MultiMom": "M4: V4_NoCashDrag + 20/60/120日风险调整动量倾斜 + 5%权重死区",
    "M5_DualMom_VolCap45": "M5: 双动量Top4逆波动率(cap0.35), 4.5%目标波动, 超额配国债而非现金",
    "M6_MinVar_V4Blend": "M6: 50% 60d收缩协方差long-only最小方差 + 50% V4_NoCashDrag",
}


# -----------------------------------------------------------------------------
# 数值工具 (全部只用 T 日及以前数据)
# -----------------------------------------------------------------------------
def shrunk_cov(arr, shrink=SHRINK):
    """60d 样本协方差向对角方差矩阵收缩 (年化), 保证对称正定。"""
    arr = np.asarray(arr, dtype=float)
    t, n = arr.shape
    if n == 1:
        v = float(np.var(arr[:, 0], ddof=1)) * 252.0 if t > 1 else 1e-4
        return np.array([[max(v, 1e-8)]])
    cov = np.cov(arr, rowvar=False) * 252.0
    cov = np.nan_to_num(cov, nan=0.0, posinf=0.0, neginf=0.0)
    cov = (cov + cov.T) / 2.0
    out = (1.0 - shrink) * cov + shrink * np.diag(np.diag(cov))
    return (out + out.T) / 2.0 + np.eye(n) * 1e-8


def erc_weights(cov):
    """迭代等风险贡献: w_i <- 1/(Sigma w)_i, 阻尼平均至收敛。"""
    n = cov.shape[0]
    if n == 1:
        return np.array([1.0])
    w = np.full(n, 1.0 / n)
    for _ in range(2000):
        mrc = np.maximum(cov @ w, 1e-12)
        nw = 1.0 / mrc
        nw /= nw.sum()
        nw = 0.5 * w + 0.5 * nw
        if np.max(np.abs(nw - w)) < 1e-12:
            w = nw
            break
        w = nw
    w = np.maximum(w, 0.0)
    return w / w.sum()


def minvar_weights(cov):
    """Long-only 最小方差 (active-set KKT 解)。"""
    n = cov.shape[0]
    if n == 1:
        return np.array([1.0])
    active = list(range(n))
    for _ in range(n):
        if not active:
            break
        sub = cov[np.ix_(active, active)] + np.eye(len(active)) * 1e-10
        try:
            z = np.linalg.solve(sub, np.ones(len(active)))
        except np.linalg.LinAlgError:
            break
        den = float(z.sum())
        if not np.isfinite(den) or abs(den) < 1e-12:
            break
        w = z / den
        if np.all(w >= -1e-12):
            out = np.zeros(n)
            out[active] = np.maximum(w, 0.0)
            tot = out.sum()
            return out / tot if tot > 1e-12 else np.full(n, 1.0 / n)
        active.pop(int(np.argmin(w)))
    out = np.zeros(n)
    if active:
        out[active] = 1.0 / len(active)
    tot = out.sum()
    return out / tot if tot > 1e-12 else np.full(n, 1.0 / n)


def window_returns(lr, codes, d, win=60):
    arr = lr[codes].loc[:d].tail(win).values
    return arr[~np.isnan(arr).any(axis=1)]


def rebal_idx_20(dates):
    idx = list(range(0, len(dates), REBAL_20))
    if idx[-1] != len(dates) - 1:
        idx.append(len(dates) - 1)
    return idx


def trend_up(px_row, ma_row, c):
    p, m = float(px_row.get(c, np.nan)), float(ma_row.get(c, np.nan))
    return bool(np.isfinite(p) and np.isfinite(m) and p > m)


def apply_deadband(raw_targets, close_filled, open_filled, dates,
                   deadband=DEADBAND, max_iter=8):
    """5% 权重漂移死区: 若 T 日收盘实际权重与待执行目标偏差 < deadband, 则跳过该次调仓。

    是否调仓在 T 日收盘即可判定 (用 T 日实际持仓权重), 于 T+1 开盘执行或不执行, 无前视。"""
    cand = dict(raw_targets)
    for _ in range(max_iter):
        _, ww, _ = base.backtest(cand, close_filled, open_filled, dates)
        final, changed = {}, False
        for d in dates:
            tgt = raw_targets.get(d)
            if tgt is None:
                final[d] = None
                continue
            cur = ww.loc[d]
            drift = max(abs(float(cur.get(c, 0.0)) - float(tgt.get(c, 0.0)))
                        for c in set(cur.index) | set(tgt.keys()))
            if drift < deadband:
                final[d] = None
                if cand.get(d) is not None:
                    changed = True
            else:
                final[d] = tgt
                if cand.get(d) is None:
                    changed = True
        cand = final
        if not changed:
            break
    return cand


# -----------------------------------------------------------------------------
# 六条 V6 策略的目标权重构造
# -----------------------------------------------------------------------------
def select_reps(d, elig, sig, groups):
    """每类选复合动量最优的合格 ETF 作为类代表; 债券类固定 511010。"""
    elig_row, mom_row = elig.loc[d], sig["comp"].loc[d]
    reps = {}
    for grp, codes in groups.items():
        cand = [c for c in codes if bool(elig_row.get(c, False))
                and np.isfinite(float(mom_row.get(c, np.nan)))]
        if grp in ("债券避险", "债券"):
            c = BOND_PRIMARY if bool(elig_row.get(BOND_PRIMARY, False)) else (cand[0] if cand else None)
        else:
            c = max(cand, key=lambda x: float(mom_row[x])) if cand else None
        if c is not None:
            reps[grp] = c
    return reps


def build_erc_targets(dates, elig, sig, tilt=False, deadband=False,
                      close_filled=None, open_filled=None):
    raw = {d: None for d in dates}
    for i in rebal_idx_20(dates):
        d = dates[i]
        reps = select_reps(d, elig, sig, AW_GROUPS)
        if len(reps) < 2:
            continue
        codes = list(reps.values())
        arr = window_returns(sig["lr"], codes, d, MOM_WINDOW)
        if len(arr) < 20:
            continue
        w = erc_weights(shrunk_cov(arr))
        wv = {c: float(w[j]) for j, c in enumerate(codes)}
        if tilt:
            px_row, ma_row = sig["px"].loc[d], sig["ma120"].loc[d]
            for c in codes:
                wv[c] *= ERC_UP if trend_up(px_row, ma_row, c) else ERC_DOWN
        raw[d] = v4.normalize_full(wv)
    if deadband:
        raw = apply_deadband(raw, close_filled, open_filled, dates)
    return raw


def build_quad_targets(dates, elig, sig):
    """四组: 类间逆波动率, 类内 60d 动量最优; 负动量组全额转国债 ETF。"""
    raw = {d: None for d in dates}
    for i in v4.month_end_idx(dates):
        d = dates[i]
        elig_row = elig.loc[d]
        px_row, vol_row = sig["px"].loc[d], sig["vol60"].loc[d]
        mom60 = (px_row / sig["px"].shift(MOM_WINDOW).loc[d] - 1.0)
        inv, dest = {}, {}
        for grp, codes in QUAD_GROUPS.items():
            cand = [c for c in codes if bool(elig_row.get(c, False))
                    and np.isfinite(float(mom60.get(c, np.nan)))]
            if grp == "债券":
                c = BOND_PRIMARY if bool(elig_row.get(BOND_PRIMARY, False)) else (cand[0] if cand else None)
            else:
                c = max(cand, key=lambda x: float(mom60[x])) if cand else None
            if c is None:
                continue
            vv = float(vol_row.get(c, np.nan))
            vol = vv if np.isfinite(vv) and vv > VOL_FLOOR else VOL_FLOOR
            inv[grp] = 1.0 / vol
            dest[grp] = (BOND_PRIMARY if (grp != "债券" and float(mom60[c]) <= 0.0) else c)
        if len(inv) < 2:
            continue
        tot = sum(inv.values())
        w = {}
        for grp in inv:
            w[dest[grp]] = w.get(dest[grp], 0.0) + inv[grp] / tot
        raw[d] = v4.normalize_full(w)
    return raw


def multi_mom_scores(sig, dates):
    """20/60/120 日风险调整动量等权混合 (暖期在完整历史上计算)。"""
    px, lr = sig["px"], sig["lr"]
    parts = []
    for h in (20, 60, 120):
        ret = px / px.shift(h) - 1.0
        vol = (lr.rolling(h).std(ddof=1) * np.sqrt(252.0)).clip(lower=0.02)
        parts.append(ret / vol)
    score = (parts[0] + parts[1] + parts[2]) / 3.0
    return score.reindex(dates).fillna(0.0)


def build_m4_targets(dates, elig, sig, gamma, cap, close_filled,
                     open_filled, trend_up):
    score = multi_mom_scores(sig, dates)
    raw = {d: None for d in dates}
    for i in v4.month_end_idx(dates):
        d = dates[i]
        codes = [c for c in ALL_CODES if bool(elig[c].iloc[i])]
        if len(codes) < 2:
            continue
        arr = window_returns(sig["lr"], codes, d, MOM_WINDOW)
        if len(arr) < 20:
            continue
        v3._CUR_CODES = codes
        w = v3.corrpen_weights(arr, gamma, cap)
        if w is None:
            continue
        w = v4.a1_full_invest_trend(w, trend_up.loc[d])
        w = v2.apply_mom_tilt(w, score.loc[d], alpha=0.10)
        raw[d] = v4.normalize_full(w)
    return apply_deadband(raw, close_filled, open_filled, dates)


def build_m5_targets(dates, elig, sig):
    raw = {d: None for d in dates}
    for i in v4.month_end_idx(dates):
        d = dates[i]
        elig_row, mom_row, vol_row = elig.loc[d], sig["comp"].loc[d], sig["vol60"].loc[d]
        cand = [c for c in ALL_CODES if bool(elig_row.get(c, False))
                and np.isfinite(float(mom_row.get(c, np.nan))) and float(mom_row[c]) > 0.0]
        if not cand:
            w = {BOND_PRIMARY: 1.0}
        else:
            top = sorted(cand, key=lambda c: float(mom_row[c]), reverse=True)[:M5_TOPK]
            inv = {}
            for c in top:
                vv = float(vol_row.get(c, np.nan))
                inv[c] = 1.0 / vv if np.isfinite(vv) and vv > 1e-6 else 0.0
            tot = sum(inv.values())
            w = {}
            if tot > 1e-12:
                for c in top:
                    w[c] = min(inv[c] / tot, M5_CAP)
            w[BOND_PRIMARY] = w.get(BOND_PRIMARY, 0.0) + max(0.0, 1.0 - sum(w.values()))
            w = v4.normalize_full(w)
        arr = window_returns(sig["lr"], list(w.keys()), d, MOM_WINDOW)
        if len(arr) >= 20:
            cov = shrunk_cov(arr)
            wv = np.array([w[c] for c in w.keys()])
            vol = float(np.sqrt(max(wv @ cov @ wv, 0.0)))
            if vol > M5_VOL_TARGET:
                scale = M5_VOL_TARGET / vol
                w = {c: float(w[c] * scale) for c in w.keys()}
                w[BOND_PRIMARY] = w.get(BOND_PRIMARY, 0.0) + (1.0 - scale)
        raw[d] = v4.normalize_full(w)
    return raw


def build_m6_targets(dates, elig, sig, a1_targets):
    raw = {d: None for d in dates}
    for d in dates:
        a1 = a1_targets.get(d)
        if a1 is None:
            continue
        codes = list(a1.keys())
        arr = window_returns(sig["lr"], codes, d, MOM_WINDOW)
        if len(arr) >= 20:
            wmv = minvar_weights(shrunk_cov(arr))
            wm = {c: float(wmv[j]) for j, c in enumerate(codes)}
        else:
            wm = dict(a1)
        w = {c: M6_BLEND * wm.get(c, 0.0) + (1.0 - M6_BLEND) * a1.get(c, 0.0)
             for c in set(wm) | set(a1)}
        raw[d] = v4.normalize_full(w)
    return raw


# -----------------------------------------------------------------------------
# main
# -----------------------------------------------------------------------------
def main():
    t0 = time.time()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    close_all, open_all = v4.load_all_etf_data()

    stock_df = pd.read_csv(base.STOCK_NAV_CSV, encoding="utf-8-sig",
                           parse_dates=["date"]).set_index("date").sort_index()
    dates = stock_df.loc[START:END].index
    dates = dates[dates <= pd.Timestamp(END)]
    elig, first_elig = v3.build_eligibility(close_all, dates)
    print(f"[cal] dates={len(dates)} {dates[0].date()}->{dates[-1].date()} pool={len(ALL_CODES)}")

    # 基线精确复现
    bl = v4.reproduce_v3_baseline(dates, close_all, open_all, elig)
    close_filled, open_filled = bl["close_filled"], bl["open_filled"]
    gamma, cap = bl["gamma"], bl["cap"]
    print(f"[baseline] gamma={gamma} cap={cap} vol_target={bl['vol_target']:.0%}")

    a1_targets = v4.build_a1(dates, close_filled, elig, gamma, cap, bl["trend_up"])
    targets = {BASELINES[0]: bl["targets"], BASELINES[1]: a1_targets}

    # 信号: 复用 v5 的完整历史暖机信号, 附加对数收益序列
    sig = v5.signal_frames(close_all, dates)
    sig["lr"] = np.log(sig["px"]).diff()

    targets["M1_AllWeather_ERC"] = build_erc_targets(
        dates, elig, sig, deadband=True,
        close_filled=close_filled, open_filled=open_filled)
    targets["M2_ERC_TrendTilt"] = build_erc_targets(dates, elig, sig, tilt=True)
    targets["M3_MacroQuad_Mom"] = build_quad_targets(dates, elig, sig)
    targets["M4_V4_Deadband_MultiMom"] = build_m4_targets(
        dates, elig, sig, gamma, cap, close_filled, open_filled, bl["trend_up"])
    targets["M5_DualMom_VolCap45"] = build_m5_targets(dates, elig, sig)
    targets["M6_MinVar_V4Blend"] = build_m6_targets(dates, elig, sig, a1_targets)
    for nm in STRATS:
        v4.check_targets(nm, targets[nm], dates)

    navs, ws, tos = {}, {}, {}
    for nm in STRATS:
        navs[nm], ws[nm], tos[nm] = base.backtest(targets[nm], close_filled, open_filled, dates)

    # 基线精确匹配校验 (FULL/IS/OOS x 6 指标)
    windows = {"FULL": (START, END), "IS": (START, IS_END), "OOS": (OOS_START, END)}
    KEYS = ("cagr", "max_drawdown", "sharpe", "calmar", "total_return", "n_days")
    ref3 = json.load(open(V3_JSON, encoding="utf-8"))["metrics"]
    ref4 = json.load(open(V4_JSON, encoding="utf-8"))["metrics"]
    all_diffs = {}
    for nm, ref, refkey in ((BASELINES[0], ref3, BASELINES[0]),
                            (BASELINES[1], ref4, "ETF_V4_CorrPen_NoCashDrag")):
        diffs = {}
        for wname, (a, b) in windows.items():
            m = base.calc_metrics(navs[nm], a, b)
            for k in KEYS:
                x, y = ref[wname][refkey][k], m[k]
                diffs[f"{wname}.{k}"] = (0.0 if x == y else
                    (float("inf") if x is None or y is None else abs(float(x) - float(y))))
        all_diffs[nm] = {k: round(v, 8) for k, v in diffs.items()}
    max_diff = max(v for d in all_diffs.values() for v in d.values())
    if max_diff > 1e-6:
        raise ValueError(f"baseline mismatch: {all_diffs}")
    print(f"[verify] both baselines MATCH (max_abs_diff={max_diff})")

    # 零前视校验: 合格日之前权重恒为 0
    violations = []
    for nm in STRATS:
        for c in ALL_CODES:
            mask = ~elig[c].values
            if mask.any() and float(np.max(np.abs(ws[nm][c].values[mask]))) > 1e-9:
                violations.append(f"{nm}:{c}")
    if violations:
        raise ValueError(f"look-ahead violations: {violations[:10]}")

    # FULL/IS/OOS 指标 + 年度收益 + 换手
    metrics = {}
    for wname, (a, b) in windows.items():
        metrics[wname] = {}
        for nm in STRATS:
            m = dict(base.calc_metrics(navs[nm], a, b))
            m["ann_turnover"] = v4.ann_turnover(tos[nm], a, b)
            metrics[wname][nm] = m
    annuals = {nm: base.annual_returns(navs[nm]) for nm in STRATS}
    corr = pd.DataFrame({nm: navs[nm].pct_change().fillna(0.0) for nm in STRATS}).corr()
    corr_dict = {a: {b: round(float(corr.loc[a, b]), 6) for b in STRATS} for a in STRATS}

    # Top2 按 IS Calmar 选取 (只用样本内, OOS 完全不参与选择), 并做 0.30% 高成本压力测试
    def is_rank(nm):
        m = metrics["IS"][nm]
        return (m["calmar"] if m["calmar"] is not None else -1e9, m["sharpe"])

    top = sorted(V6_STRATS, key=is_rank, reverse=True)
    top2 = top[:2]
    orig_cost = base.COST_SIDE
    stress = {}
    try:
        base.COST_SIDE = HIGH_COST_SIDE
        for nm in top2:
            nv, _, _ = base.backtest(targets[nm], close_filled, open_filled, dates)
            stress[nm] = {w: dict(base.calc_metrics(nv, a, b)) for w, (a, b) in windows.items()}
    finally:
        base.COST_SIDE = orig_cost

    result = {
        "meta": {
            "plan": "V6 macro multi-asset ETF paradigms (run_etf_rotation_v6_macro.py)",
            "backtest_start": START, "backtest_end": END,
            "IS": f"{START}~{IS_END}", "OOS": f"{OOS_START}~{END}",
            "trading_days": int(len(dates)),
            "calendar_source": str(base.STOCK_NAV_CSV.relative_to(BASE)),
            "execution": "T close signal -> T+1 open trade; no lookahead (inherits base engine)",
            "cost": {"buy": base.COST_SIDE, "sell": base.COST_SIDE,
                     "round_trip": 2 * base.COST_SIDE,
                     "note": "往返0.12%, 单边0.06%含滑点; 高成本压力测试往返0.30%"},
            "rebalance": "M1/M2: every 20 trading days (+M1 5% deadband); M3-M6: month-end (~20d)",
            "leverage": "none: all V6 targets >=0 and sum=1.0; V3 baseline sum<=1.0 (vol-target cash)",
            "ann_turnover_definition": "sum(abs(weight changes)) * 252 / n_days (one-way)",
            "data_source": "data/etf_daily/*.csv (read-only local cache, 15 ETFs, no network)",
            "params": {
                "gamma_selected_by_IS": gamma, "cap_selected_by_IS": cap,
                "v3_vol_target_selected_by_IS": bl["vol_target"],
                "shrinkage_to_diagonal": SHRINK, "vol_floor": VOL_FLOOR,
                "deadband": DEADBAND, "erc_tilt": [ERC_UP, ERC_DOWN],
                "m5": {"topk": M5_TOPK, "single_cap": M5_CAP, "vol_target": M5_VOL_TARGET,
                       "excess_to": BOND_PRIMARY},
                "m6_blend": M6_BLEND,
                "selection_note": "V6 全部为固定设计常量; Top2 仅按 IS(2019-2023) Calmar 选取, "
                                  "OOS 不参与任何选择/调参",
            },
            "asset_groups": AW_GROUPS,
            "quad_groups": QUAD_GROUPS,
            "strategies": STRATEGY_DESC,
        },
        "baseline_verification": {"checked": True, "match": True,
                                  "max_abs_diff": max_diff, "details": all_diffs,
                                  "references": [str(V3_JSON.relative_to(BASE)),
                                                 str(V4_JSON.relative_to(BASE))]},
        "lookahead_check": {"checked": True, "violations": [], "min_valid_days": MIN_VALID_DAYS,
                            "execution": "T close signal -> T+1 open trade",
                            "first_eligible_day": first_elig},
        "selection": {"top_order_IS_calmar": top, "top2_for_stress": top2,
                      "rule": "V6 策略按 IS(2019-2023) Calmar 降序; 前2名做高成本压力测试"},
        "high_cost_stress": {"round_trip_cost": 2 * HIGH_COST_SIDE,
                             "single_side_cost": HIGH_COST_SIDE,
                             "metrics": stress},
        "metrics": metrics,
        "annual_returns": annuals,
        "corr_matrix": corr_dict,
    }
    bad = base.finite_check(result)
    if bad:
        raise ValueError(f"NaN/Inf in results: {bad[:10]}")

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    out = pd.DataFrame({nm: navs[nm] for nm in STRATS})
    out.index.name = "date"
    out.to_csv(OUT_NAV, encoding="utf-8-sig")
    if out.isna().any().any() or not np.isfinite(out.values).all():
        raise ValueError("NaN/Inf in NAV output")

    hdr = f"{'strategy':<30}{'period':<6}{'CAGR':>9}{'MaxDD':>10}{'Sharpe':>9}{'Calmar':>9}{'Turn':>8}"
    print("\n" + hdr + "\n" + "-" * len(hdr))
    for wname in ("FULL", "IS", "OOS"):
        for nm in STRATS:
            m = metrics[wname][nm]
            cm = "-" if m["calmar"] is None else f"{m['calmar']:.3f}"
            print(f"{nm:<30}{wname:<6}{m['cagr']*100:>8.2f}%{m['max_drawdown']*100:>9.2f}%"
                  f"{m['sharpe']:>9.3f}{cm:>9}{m['ann_turnover']:>8.2f}")
        print("-" * len(hdr))
    print(f"[top3_IS_calmar] {top[:3]}  [stress0.30%] {top2}")
    print(f"[done] {OUT_JSON.relative_to(BASE)} / {OUT_NAV.relative_to(BASE)} "
          f"elapsed={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

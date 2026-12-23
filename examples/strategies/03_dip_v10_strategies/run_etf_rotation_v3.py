#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
方案14: ETF池扩容 + 相关度惩罚风险平价 (run_etf_rotation_v3.py)

独立新脚本, 不修改任何既有 .py 文件。复用 run_etf_rotation (base) 的日历/回测引擎/
指标函数, 并复用 run_etf_rotation_v2 (v2) 的信号与避险/波动目标函数以保证基准同台可比。

数据: 与 base/v2 一致 —— 全部 ETF 来自 data/etf_daily/*.csv (东方财富 kline fqt=1
前复权缓存); qlib cn_data/features 只有股票, 无 ETF。本脚本新增 6 只长历史低相关 ETF,
首次运行时抓取并写入新的 CSV 缓存 (只新建文件, 不改动旧文件)。

零未来函数:
  * 某 ETF 自其首个有效交易日起累计满 MIN_VALID_DAYS=120 个有效交易日后才进入可选池;
    未满暖机期的 ETF 在任何目标权重中恒为 0 (脚本末尾显式校验)。
  * 所有信号/协方差只用截至 T 日收盘的数据, 由 base.backtest 于 T+1 开盘成交。

策略:
  Base_ETF_RP               : v2 原版 9 ETF 池 60日倒数波动率 RP (基准复现)
  ETF_RP_VolTarget          : v2 的 IS-Sharpe 最优者 + 年化6.5%波动目标 (基准复现)
  ETF_V3_Expanded_RP        : 扩容池(合格ETF) 60日倒数波动率 RP + 单一ETF权重上限
  ETF_V3_CorrPen_Trend      : 相关度惩罚 RP + 趋势过滤 + 权重上限
  ETF_V3_CorrPen_VolTarget  : 相关度惩罚 RP + 趋势过滤 + 权重上限 + 组合波动目标

相关度惩罚: w_i ∝ 1/(sigma_i * (1 + gamma*max(0, avg_corr_i))), avg_corr_i 为与其余
合格 ETF 在 60 日窗口内的平均相关系数; gamma/cap/target 仅用 IS(2019-2023) Sharpe
网格选定, OOS(2024-2026) 完全不参与选择。
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests

import run_etf_rotation as base
import run_etf_rotation_v2 as v2

BASE = Path(__file__).resolve().parent
REPORT_DIR = BASE / "reports"
OUT_JSON = REPORT_DIR / "etf_v3_results.json"
OUT_NAV = REPORT_DIR / "etf_v3_nav.csv"
V2_JSON = REPORT_DIR / "etf_v2_results.json"

START, END, IS_END, OOS_START = base.START, base.END, base.IS_END, base.OOS_START
BASE_CODES = list(base.CODES)

# (代码, 名称, 市场 1=SH 0=SZ, 角色)
NEW_ETF = [
    ("511260", "十年国债ETF(国泰)",     1, "利率债/避险"),
    ("511360", "短融ETF(海富通)",       1, "短债/避险"),
    ("512890", "红利低波ETF(华泰柏瑞)", 1, "红利低波/低波权益"),
    ("513500", "标普500ETF(博时)",      1, "海外宽基-美股"),
    ("159985", "豆粕ETF(华夏)",         0, "商品-农产品"),
    ("512400", "有色金属ETF(南方)",     1, "商品-有色"),
]
ALL_CODES = BASE_CODES + [c for c, _, _, _ in NEW_ETF]

RP_WINDOW = 60                       # 波动/相关估计窗口
MIN_VALID_DAYS = 120                 # 新ETF暖机: 满120个有效交易日才入池
GAMMA_GRID = [0.5, 1.0]
CAP_GRID = [0.45, 0.50]
VOL_TARGET_GRID = [0.06, 0.07]

# 趋势向下时的减仓强度: 跨境全额, 商品/A股温和, 债券(511010/511260/511360)不减(避险承接)
V3_CUT_FRAC = {
    "513100": 1.0, "513050": 1.0, "513500": 1.0,
    "510300": 0.3, "510500": 0.3, "159915": 0.3,
    "159905": 0.3, "510880": 0.3,
    "518880": 0.3, "159985": 0.3, "512400": 0.3,
    "512890": 0.2,
}
SAFE_DEST = ["511010", "511260", "511360"]  # 黄金 518880 仅在自身趋势向上时加入

STRATS = ["Base_ETF_RP", "ETF_RP_VolTarget", "ETF_V3_Expanded_RP",
          "ETF_V3_CorrPen_Trend", "ETF_V3_CorrPen_VolTarget"]


# -----------------------------------------------------------------------------
# 数据
# -----------------------------------------------------------------------------
def load_expanded_etf_data():
    """base 9只 + 新增6只; 新增只写新CSV缓存, 不修改既有文件。"""
    close_all, open_all, info = base.load_etf_data()
    base.ETF_DIR.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0 (X11; Linux x86_64)"})
    for code, name, market, role in NEW_ETF:
        fp = base.ETF_DIR / f"{code}.csv"
        if fp.exists():
            df = pd.read_csv(fp, parse_dates=["date"]).set_index("date").sort_index()
            src = f"local cache {fp.relative_to(BASE)} (orig: Eastmoney fqt=1)"
            if df.empty or df.index[-1] < pd.Timestamp("2026-11-20"):
                df, _ = base.fetch_eastmoney(code, market, session)
                df.to_csv(fp)
                src = f"eastmoney(refetch-stale) -> {fp.relative_to(BASE)}"
        else:
            df, _ = base.fetch_eastmoney(code, market, session)
            df.to_csv(fp)
            src = f"eastmoney kline fqt=1 -> {fp.relative_to(BASE)}"
        if (df[["open", "close"]] <= 0).any().any() or df[["open", "close"]].isna().any().any():
            raise ValueError(f"invalid price data for new ETF {code}")
        close_all[code] = df["close"].astype(float)
        open_all[code] = df["open"].astype(float)
        info.append({
            "code": code, "name": name, "role": role,
            "secid": f"{market}.{code}",
            "data_start": str(df.index[0].date()),
            "data_end": str(df.index[-1].date()),
            "n_rows": int(len(df)),
            "source": src,
            "listed_before_2019": bool(df.index[0] <= pd.Timestamp(START)),
            "warmup_valid_days": MIN_VALID_DAYS,
        })
    close_all = close_all[ALL_CODES]
    open_all = open_all[ALL_CODES]
    return close_all, open_all, info


def build_eligibility(close_all, dates):
    """按每只ETF完整历史累计有效交易日, 满 MIN_VALID_DAYS 天才合格。

    在完整历史(2017-12起)上计数, 使回测起点前已长期上市的ETF自第一日即可用;
    晚上市ETF则按其自身第120个有效交易日才入池。返回 (eligible, 首合格日)。"""
    valid_full = close_all.notna() & (close_all > 0)
    cum_full = valid_full.cumsum()
    elig = (cum_full.reindex(dates) >= MIN_VALID_DAYS).fillna(False)
    first_elig = {}
    for c in ALL_CODES:
        idx = elig.index[elig[c]]
        first_elig[c] = str(idx[0].date()) if len(idx) else None
    return elig, first_elig


# -----------------------------------------------------------------------------
# 权重工具
# -----------------------------------------------------------------------------
def cap_weights(w, cap):
    """迭代注水式单一标的上限; 超出部分按比例分给未触顶标的。"""
    w = {c: max(float(v), 0.0) for c, v in w.items()}
    tot = sum(w.values())
    if cap is None or tot <= 1e-12:
        return w
    w = {c: v / tot for c, v in w.items()}
    for _ in range(60):
        over = [c for c, v in w.items() if v > cap + 1e-12]
        if not over:
            break
        excess = sum(w[c] - cap for c in over)
        for c in over:
            w[c] = cap
        free = [c for c, v in w.items() if v < cap - 1e-12]
        ftot = sum(w[c] for c in free)
        if ftot <= 1e-12:
            break
        for c in free:
            w[c] += excess * w[c] / ftot
    return w


def corrpen_weights(arr, gamma, cap):
    """相关度惩罚风险平价。arr = 窗口内对数收益 (T x n, 已去除NaN行)。"""
    n = arr.shape[1]
    if len(arr) < 20 or n < 1:
        return None
    vol = arr.std(axis=0, ddof=1) * np.sqrt(252.0)
    vol = np.maximum(vol, 1e-6)
    if n > 1 and gamma > 0:
        corr = np.corrcoef(arr, rowvar=False)
        corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
        np.fill_diagonal(corr, 0.0)               # 只统计与其他ETF的相关
        avg = corr.sum(axis=1) / (n - 1)
        pen = 1.0 + gamma * np.maximum(avg, 0.0)
    else:
        pen = np.ones(n)
    raw = 1.0 / (vol * np.maximum(pen, 1e-6))
    if not np.all(np.isfinite(raw)) or raw.sum() <= 0:
        return None
    return cap_weights({c: float(v) for c, v in zip(_CUR_CODES, raw / raw.sum())}, cap)


# 由 build_v3_targets 在每个调仓日临时设置, 避免重复传参
_CUR_CODES = []


def apply_trend_v3(w_rp, trend_row, elig_row, cap):
    """趋势向下按类别减仓, 转移到避险债/黄金; 再施加权重上限。"""
    w = {c: max(float(v), 0.0) for c, v in w_rp.items() if elig_row.get(c, False)}
    cut = 0.0
    for c, frac in V3_CUT_FRAC.items():
        if c in w and not bool(trend_row.get(c, True)):
            amt = w[c] * frac
            w[c] -= amt
            cut += amt
    if cut <= 1e-12:
        return cap_weights(w, cap)
    dest = [c for c in SAFE_DEST if c in w]
    if bool(trend_row.get("518880", True)) and "518880" in w:
        dest.append("518880")
    bw = {c: max(w_rp.get(c, 0.0), 0.0) for c in dest}
    tot = sum(bw.values())
    if tot > 1e-12:
        for c in dest:
            w[c] = w.get(c, 0.0) + cut * bw[c] / tot
    return cap_weights(w, cap)


def month_end_idx(dates):
    idx = [i for i in range(len(dates) - 1) if dates[i].month != dates[i + 1].month]
    idx.append(len(dates) - 1)
    return idx


def build_v3_targets(dates, close_filled, elig, cap, gamma):
    """一次扫描生成: 扩容RP / CorrPen+Trend (各gamma-cap组合)。"""
    global _CUR_CODES
    px = close_filled.reindex(dates)
    lr = np.log(px).diff()
    trend_up, _, _ = v2.build_signals(close_filled, dates)
    me = month_end_idx(dates)
    out_exp, out_ct = {}, {}
    for i in dates:
        out_exp[i], out_ct[i] = None, None
    for i in me:
        d = dates[i]
        codes = [c for c in ALL_CODES if bool(elig[c].iloc[i])]
        if len(codes) < 2:
            continue
        hist = lr[codes].iloc[max(0, i - RP_WINDOW + 1):i + 1]
        arr = hist.values
        arr = arr[~np.isnan(arr).any(axis=1)]
        if len(arr) < 20:
            continue
        _CUR_CODES = codes
        for cp in CAP_GRID:
            w_exp = corrpen_weights(arr, 0.0, cp)        # 纯倒数波动率 + 上限
            out_exp.setdefault(cp, {})[d] = w_exp
        w_ct = corrpen_weights(arr, gamma, cap)
        if w_ct is not None:
            out_ct[d] = apply_trend_v3(w_ct, trend_up.loc[d], elig.loc[d], cap)
    return out_exp, out_ct


# -----------------------------------------------------------------------------
# 基准 (v2 复现)
# -----------------------------------------------------------------------------
def build_v2_targets(dates, close_base_full, close_base_filled, rp_t):
    trend_up, mom_score, lr_base = v2.build_signals(close_base_full, dates)
    t_trend, t_mom, t_tm = {}, {}, {}
    for d in dates:
        w = rp_t.get(d)
        if w is None:
            t_trend[d] = t_mom[d] = t_tm[d] = None
            continue
        tu, ms = trend_up.loc[d], mom_score.loc[d]
        t_trend[d] = v2.apply_trend(w, tu)
        t_mom[d] = v2.apply_mom_tilt(w, ms)
        t_tm[d] = v2.apply_mom_tilt(v2.apply_trend(w, tu), ms)
    return {"ETF_RP_Trend": t_trend, "ETF_RP_MomTilt": t_mom,
            "ETF_RP_Trend_Mom": t_tm}, lr_base


def verify_v2_baseline(metrics):
    if not V2_JSON.exists():
        return {"checked": False, "reason": "etf_v2_results.json missing"}
    ref = json.load(open(V2_JSON, encoding="utf-8"))["metrics"]
    diffs, ok = {}, True
    for w in ("FULL", "IS", "OOS"):
        for k in ("cagr", "max_drawdown", "sharpe", "calmar"):
            a, b = ref[w]["Base_ETF_RP"][k], metrics[w]["Base_ETF_RP"][k]
            d = 0.0 if a == b else (float("inf") if a is None or b is None else abs(float(a) - float(b)))
            diffs[f"{w}.{k}"] = round(d, 8)
            ok = ok and d <= 1e-6
    return {"checked": True, "match": bool(ok), "max_abs_diff": max(diffs.values()),
            "details": diffs, "reference": str(V2_JSON.relative_to(BASE))}


# -----------------------------------------------------------------------------
# main
# -----------------------------------------------------------------------------
def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    close_all, open_all, pool_info = load_expanded_etf_data()

    stock_df = pd.read_csv(base.STOCK_NAV_CSV, encoding="utf-8-sig",
                           parse_dates=["date"]).set_index("date").sort_index()
    dates = stock_df.loc[START:END].index
    dates = dates[dates <= pd.Timestamp(END)]
    print(f"[cal] master dates={len(dates)} {dates[0].date()} -> {dates[-1].date()}")

    close_raw = close_all.reindex(dates)
    open_raw = open_all.reindex(dates)
    coverage = close_raw.notna().mean().round(4).to_dict()
    # 未上市段用首值回填仅为满足引擎有限性; 这些标的在合格前权重恒为0 (末尾校验)
    close_filled = close_raw.ffill().bfill()
    open_filled = open_raw.ffill().bfill()
    if close_filled.isna().any().any() or open_filled.isna().any().any():
        raise ValueError("ETF data cannot cover master calendar")
    elig, first_elig = build_eligibility(close_all, dates)
    for c in NEW_ETF:
        code = c[0]
        print(f"[elig] {code}: first eligible = {first_elig[code]} "
              f"(coverage={coverage[code]:.3f})")

    # ---- v2 基准: Base_ETF_RP / ETF_RP_VolTarget -----------------------------
    rp_t = base.make_rp_targets(close_filled[BASE_CODES], dates)
    v2_targets, lr_base = build_v2_targets(
        dates, close_all[BASE_CODES], close_filled[BASE_CODES], rp_t)

    navs, ws, tos = {}, {}, {}
    navs["Base_ETF_RP"], ws["Base_ETF_RP"], tos["Base_ETF_RP"] = \
        base.backtest(rp_t, close_filled, open_filled, dates)
    cand_navs = {"Base_ETF_RP": navs["Base_ETF_RP"]}
    for nm, tg in v2_targets.items():
        nv, _, _ = base.backtest(tg, close_filled, open_filled, dates)
        cand_navs[nm] = nv
    is_sh = {nm: base.calc_metrics(nv, START, IS_END)["sharpe"]
             for nm, nv in cand_navs.items()}
    best_v2 = max(is_sh, key=is_sh.get)
    vt_t = {}
    for d in dates:
        w = (rp_t.get(d) if best_v2 == "Base_ETF_RP" else v2_targets[best_v2].get(d))
        vt_t[d] = v2.apply_vol_target(w, d, lr_base) if w is not None else None
    navs["ETF_RP_VolTarget"], ws["ETF_RP_VolTarget"], tos["ETF_RP_VolTarget"] = \
        base.backtest(vt_t, close_filled, open_filled, dates)
    print(f"[v2] best by IS Sharpe = {best_v2} ({is_sh[best_v2]:.3f}); "
          f"end nav={navs['ETF_RP_VolTarget'].iloc[-1]:.4f}")

    # ---- V3: gamma/cap 用 IS Sharpe 网格选定 ---------------------------------
    grid = []
    ct_targets_by_key, ct_nav_by_key = {}, {}
    exp_targets_by_cap, exp_nav_by_cap = {}, {}
    for gamma in GAMMA_GRID:
        for cap in CAP_GRID:
            exp_by_cap, ct_t = build_v3_targets(dates, close_filled, elig, cap, gamma)
            for cp in CAP_GRID:
                if cp not in exp_targets_by_cap:
                    exp_targets_by_cap[cp] = exp_by_cap[cp]
                    nv, _, _ = base.backtest(exp_by_cap[cp], close_filled, open_filled, dates)
                    exp_nav_by_cap[cp] = nv
            nv_ct, _, _ = base.backtest(ct_t, close_filled, open_filled, dates)
            ct_targets_by_key[(gamma, cap)] = ct_t
            ct_nav_by_key[(gamma, cap)] = nv_ct
            sh = base.calc_metrics(nv_ct, START, IS_END)["sharpe"]
            grid.append({"gamma": gamma, "cap": cap, "IS_sharpe": round(sh, 4)})
            print(f"[grid] gamma={gamma} cap={cap}: IS Sharpe={sh:.3f}")
    best_key = max(grid, key=lambda x: x["IS_sharpe"])
    gamma, cap = best_key["gamma"], best_key["cap"]
    ct_t = ct_targets_by_key[(gamma, cap)]
    navs["ETF_V3_CorrPen_Trend"], ws["ETF_V3_CorrPen_Trend"], tos["ETF_V3_CorrPen_Trend"] = \
        base.backtest(ct_t, close_filled, open_filled, dates)
    navs["ETF_V3_Expanded_RP"], ws["ETF_V3_Expanded_RP"], tos["ETF_V3_Expanded_RP"] = \
        base.backtest(exp_targets_by_cap[cap], close_filled, open_filled, dates)

    # ---- V3: target 用 IS Sharpe 网格选定 ------------------------------------
    lr_all = np.log(close_all).diff()          # 完整历史 (含新增ETF) 用于协方差
    vt_grid, vt_by_target = [], {}
    for target in VOL_TARGET_GRID:
        tg = {}
        for d in dates:
            w = ct_t.get(d)
            tg[d] = v2.apply_vol_target(w, d, lr_all, target=target, window=RP_WINDOW) \
                    if w is not None else None
        nv, ww, tt = base.backtest(tg, close_filled, open_filled, dates)
        sh = base.calc_metrics(nv, START, IS_END)["sharpe"]
        vt_grid.append({"target": target, "IS_sharpe": round(sh, 4)})
        vt_by_target[target] = (tg, nv, ww, tt)
        print(f"[grid] vol_target={target:.0%}: IS Sharpe={sh:.3f}")
    best_target = max(vt_grid, key=lambda x: x["IS_sharpe"])["target"]
    _, navs["ETF_V3_CorrPen_VolTarget"], ws["ETF_V3_CorrPen_VolTarget"], \
        tos["ETF_V3_CorrPen_VolTarget"] = vt_by_target[best_target]

    # ---- 写出 NAV (逐日权重 + 换手) ------------------------------------------
    out = pd.DataFrame({c: navs[c] for c in STRATS})
    for nm in STRATS:
        for c in ALL_CODES:
            out[f"w_{nm}_{c}"] = ws[nm][c].values
        out[f"turnover_{nm}"] = tos[nm].values
    out.index.name = "date"
    out.to_csv(OUT_NAV, encoding="utf-8-sig")
    if out.isna().any().any() or not np.isfinite(out.select_dtypes(float).values).all():
        raise ValueError("NaN/Inf in NAV output")

    # ---- 指标 / 年度收益 / 平均权重 ------------------------------------------
    windows = {"FULL": (START, END), "IS": (START, IS_END), "OOS": (OOS_START, END)}
    metrics = {w: {c: base.calc_metrics(navs[c], a, b) for c in STRATS}
               for w, (a, b) in windows.items()}
    annuals = {c: base.annual_returns(navs[c]) for c in STRATS}
    avg_weights = {
        nm: {p: {c: round(float(ws[nm].loc[a:b][c].mean()), 6) for c in ALL_CODES}
             for p, (a, b) in windows.items()}
        for nm in STRATS
    }
    verify = verify_v2_baseline(metrics)
    print(f"[verify] Base_ETF_RP vs v2: {'MATCH' if verify.get('match') else verify}")

    # ---- 零未来函数校验: 合格前权重必须为0 -----------------------------------
    violations = []
    for nm in STRATS:
        for c in ALL_CODES:
            mask = ~elig[c].values
            if mask.any() and float(np.max(np.abs(ws[nm][c].values[mask]))) > 1e-9:
                violations.append(f"{nm}:{c}")
    lookahead = {"checked": True, "violations": violations,
                 "rule": f"ETF joins pool only after {MIN_VALID_DAYS} valid trading days; "
                         "weight must be 0 before first eligible day",
                 "first_eligible_day": first_elig}
    if violations:
        raise ValueError(f"look-ahead violations: {violations[:10]}")
    print(f"[verify] lookahead: 0 violations across {len(STRATS)} x {len(ALL_CODES)} series")

    result = {
        "meta": {
            "plan": "14 / ETF pool expansion + correlation-penalized risk parity (run_etf_rotation_v3.py)",
            "backtest_start": START, "backtest_end": END,
            "IS": f"{START}~{IS_END}", "OOS": f"{OOS_START}~{END}",
            "trading_days": int(len(dates)),
            "calendar_source": str(base.STOCK_NAV_CSV.relative_to(BASE)),
            "execution": "T close signal -> T+1 open trade; no lookahead (inherits base engine)",
            "cost": {"buy": base.COST_SIDE, "sell": base.COST_SIDE,
                     "round_trip": 2 * base.COST_SIDE, "note": "同base/v2: 单边0.06%含滑点"},
            "rebalance": "month-end, inherits base make_rp_targets calendar",
            "data_source": "data/etf_daily/*.csv (Eastmoney kline fqt=1); qlib cn_data has stocks only, no ETFs",
            "params": {
                "rp_window": RP_WINDOW, "min_valid_days": MIN_VALID_DAYS,
                "corr_penalty": "w_i ∝ 1/(sigma_i*(1+gamma*max(0,avg_corr_i)))",
                "gamma_selected": gamma, "cap_selected": cap,
                "vol_target_selected": best_target,
                "vol_target_window": RP_WINDOW,
                "gamma_cap_grid_IS_sharpe": grid,
                "vol_target_grid_IS_sharpe": vt_grid,
                "selection_note": "所有参数仅用IS(2019-2023) Sharpe网格选择, OOS不参与",
                "trend": {"ma_short": v2.MA_SHORT, "ma_long": v2.MA_LONG,
                          "mom_days": v2.MOM_TREND,
                          "rule": "2/3 vote(px>MA60,px>MA120,mom60>0); down->bond/gold/cash",
                          "cut_fraction": V3_CUT_FRAC, "safe_dest": SAFE_DEST},
            },
            "strategies": {
                "Base_ETF_RP": "v2原版9ETF池60日倒数波动率RP (基准复现)",
                "ETF_RP_VolTarget": f"v2的IS-Sharpe最优者({best_v2})叠加年化6.5%波动目标 (基准复现)",
                "ETF_V3_Expanded_RP": f"扩容合格池60日倒数波动率RP + 单一ETF上限{cap}",
                "ETF_V3_CorrPen_Trend": f"相关度惩罚RP(gamma={gamma}) + 趋势过滤 + 上限{cap}",
                "ETF_V3_CorrPen_VolTarget": f"上者 + 组合波动目标{best_target:.0%}(60日协方差, 不加杠杆)",
            },
        },
        "base_verification_v2": verify,
        "lookahead_check": lookahead,
        "etf_pool": pool_info,
        "calendar_coverage": coverage,
        "metrics": metrics,
        "annual_returns": annuals,
        "avg_weights": avg_weights,
    }
    bad = base.finite_check(result)
    if bad:
        raise ValueError(f"NaN/Inf in results: {bad[:10]}")
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"[done] {OUT_JSON.relative_to(BASE)} / {OUT_NAV.relative_to(BASE)}; no NaN/Inf")

    hdr = f"{'strategy':<26}{'period':<6}{'CAGR':>9}{'MaxDD':>10}{'Sharpe':>9}{'Calmar':>9}"
    print("\n" + hdr)
    print("-" * len(hdr))
    for w in ("FULL", "IS", "OOS"):
        for nm in STRATS:
            m = metrics[w][nm]
            cm = "-" if m["calmar"] is None else f"{m['calmar']:.3f}"
            print(f"{nm:<26}{w:<6}{m['cagr']*100:>8.2f}%{m['max_drawdown']*100:>9.2f}%"
                  f"{m['sharpe']:>9.3f}{cm:>9}")
        print("-" * len(hdr))
    print(f"\n[selected] gamma={gamma} cap={cap} vol_target={best_target:.0%}")
    print("[avg weights FULL (top 5 per strat)]")
    for nm in STRATS:
        top = sorted(avg_weights[nm]["FULL"].items(), key=lambda x: -x[1])[:5]
        print(f"  {nm:<26} " + " ".join(f"{c}:{v:.3f}" for c, v in top))


if __name__ == "__main__":
    main()

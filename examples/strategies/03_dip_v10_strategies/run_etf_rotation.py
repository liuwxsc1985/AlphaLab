#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Worker 2 / 方向2: 跨资产低波 ETF 动量轮动 + 股债金全天候组合

严格规则:
  * T 日收盘打分 -> T+1 开盘成交 (无未来函数)
  * ETF 双边成本 0.12%: 买 0.06%/卖 0.06% (含滑点, ETF 免印花税)
  * 回测区间 2019-01-02 ~ 2026-11-26; IS=2019-2023, OOS=2024-2026
  * 只读 reports/pit_v2_core_nav.csv 的 V2_Classic_NoTiming 作为股票冠军
"""

import os
import json
import time
import urllib3
from pathlib import Path

import numpy as np
import pandas as pd
import requests

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "data"
ETF_DIR = DATA_DIR / "etf_daily"
REPORT_DIR = BASE / "reports"
STOCK_NAV_CSV = REPORT_DIR / "pit_v2_core_nav.csv"
OUT_JSON = REPORT_DIR / "etf_rotation_results.json"
OUT_NAV = REPORT_DIR / "etf_rotation_nav.csv"

START = "2019-01-02"
END = "2026-11-26"
IS_END = "2023-12-31"
OOS_START = "2024-01-01"

COST_SIDE = 0.0006          # 单边 0.06% (含滑点)
MOM_WINDOW = 20
VOL_WINDOW = 20
RP_WINDOW = 60
REBAL_EVERY = 10
BOND_ETF = "511010"         # 国债ETF: 负动量避险

# (代码, 名称, 市场 1=SH 0=SZ, 角色)
ETF_POOL = [
    ("510300", "沪深300ETF(华泰柏瑞)", 1, "A股宽基-大盘"),
    ("510500", "中证500ETF(南方)",     1, "A股宽基-中盘"),
    ("159915", "创业板ETF(易方达)",    0, "A股宽基-成长"),
    ("159905", "深红利ETF(工银瑞信)",  0, "红利/低波因子代理"),
    ("510880", "红利ETF(华泰柏瑞)",    1, "红利/低波因子代理"),
    ("518880", "黄金ETF(华安)",        1, "黄金/商品"),
    ("511010", "国债ETF(国泰)",        1, "利率债/避险"),
    ("513100", "纳指ETF(国泰)",        1, "海外科技"),
    ("513050", "中概互联ETF(易方达)",  1, "海外中国互联网"),
]
CODES = [x[0] for x in ETF_POOL]
# 因上市日晚于 2019-01-02 而被排除的候选 (实测东方财富 fqt=1 首日)
EXCLUDED_ETF = [
    {"code": "512890", "name": "红利低波ETF(华泰柏瑞)", "first_trade_day": "2019-01-18",
     "reason": "上市晚于回测起点, 违反 2019-01-02 前已上市约束; 改用 159905/510880 红利低波因子代理"},
    {"code": "513180", "name": "恒生科技ETF(华夏)", "first_trade_day": "2021-05-24",
     "reason": "2021年才上市, 不满足全区间回测要求"},
    {"code": "515080", "name": "中证红利ETF(招商)", "first_trade_day": "2019-11-01",
     "reason": "上市晚于回测起点"},
]

EM_URL = "https://push2his.eastmoney.com/api/qt/stock/kline/get"
EM_UT = "fa5fd1943c7b386f172d6893dbfba10b"
EM_FIELDS1 = "f1,f2,f3,f4,f5,f6"
EM_FIELDS2 = "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61"


# ----------------------------------------------------------------------------
# 1. 数据: 本地优先, 缺失则用 requests 从东方财富拉前复权日线并缓存
# ----------------------------------------------------------------------------
def fetch_eastmoney(code, market, session, retries=3):
    params = {
        "secid": f"{market}.{code}",
        "ut": EM_UT,
        "fields1": EM_FIELDS1,
        "fields2": EM_FIELDS2,
        "klt": "101",          # 日线
        "fqt": "1",            # 前复权
        "beg": "20171201",
        "end": END.replace("-", ""),
        "lmt": "100000",
        "smpl": "0",
    }
    last_err = None
    for k in range(retries):
        try:
            r = session.get(EM_URL, params=params, timeout=25, verify=False)
            r.raise_for_status()
            js = r.json()
            data = js.get("data")
            if not data or not data.get("klines"):
                raise ValueError(f"empty klines for {code}: {str(js)[:200]}")
            rows = []
            for line in data["klines"]:
                p = line.split(",")
                rows.append((p[0], float(p[1]), float(p[2]), float(p[3]),
                             float(p[4]), float(p[5])))
            df = pd.DataFrame(rows, columns=["date", "open", "close",
                                             "high", "low", "volume"])
            df["date"] = pd.to_datetime(df["date"])
            df = df.drop_duplicates("date").set_index("date").sort_index()
            return df, data.get("name", code)
        except Exception as e:
            last_err = e
            if k < retries - 1:
                time.sleep(1.0)
    raise RuntimeError(f"fetch {code} failed: {last_err}")


def load_etf_data():
    ETF_DIR.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0 (X11; Linux x86_64)"})
    close, openp, info = {}, {}, []
    for code, name, market, role in ETF_POOL:
        fp = ETF_DIR / f"{code}.csv"
        source = "cache"
        if fp.exists():
            df = pd.read_csv(fp, parse_dates=["date"]).set_index("date").sort_index()
            if df.empty or df.index[-1] < pd.Timestamp("2026-11-20"):
                source = "eastmoney(refetch-stale)"
                df, em_name = fetch_eastmoney(code, market, session)
                df.to_csv(fp)
        else:
            source = "eastmoney"
            df, em_name = fetch_eastmoney(code, market, session)
            df.to_csv(fp)
        if (df[["open", "close"]] <= 0).any().any() or df[["open", "close"]].isna().any().any():
            raise ValueError(f"invalid price data for {code}")
        close[code] = df["close"].astype(float)
        openp[code] = df["open"].astype(float)
        info.append({
            "code": code, "name": name, "role": role,
            "secid": f"{market}.{code}",
            "data_start": str(df.index[0].date()),
            "data_end": str(df.index[-1].date()),
            "n_rows": int(len(df)),
            "source": f"Eastmoney kline fqt=1 -> {fp.relative_to(BASE)}" if source != "cache"
                      else f"local cache {fp.relative_to(BASE)} (orig: Eastmoney fqt=1)",
            "listed_before_2019": bool(df.index[0] <= pd.Timestamp(START)),
        })
    return pd.DataFrame(close), pd.DataFrame(openp), info


# ----------------------------------------------------------------------------
# 2. 打分
# ----------------------------------------------------------------------------
def mom_r2_scores(close, dates):
    """过去20日对数价格线性回归年化斜率 * R^2 (聚宽/ezquant经典斜率动量)。"""
    out = pd.DataFrame(np.nan, index=dates, columns=close.columns)
    arr = close.reindex(dates).values
    x = np.arange(MOM_WINDOW, dtype=float)
    for i in range(MOM_WINDOW - 1, len(dates)):
        w = arr[i - MOM_WINDOW + 1:i + 1, :]
        if not np.all(np.isfinite(w)):
            continue
        y = np.log(w).T  # (n_etf, window)
        if not np.all(np.isfinite(y)):
            continue
        yc = y - y.mean(axis=1, keepdims=True)
        sxx = np.sum((x - x.mean()) ** 2)
        slope = yc @ (x - x.mean()) / sxx
        intercept = y.mean(axis=1) - slope * x.mean()
        resid = y - (slope[:, None] * x[None, :] + intercept[:, None])
        ss_res = np.sum(resid ** 2, axis=1)
        ss_tot = np.sum(yc ** 2, axis=1)
        r2 = np.where(ss_tot > 1e-14, 1.0 - ss_res / np.maximum(ss_tot, 1e-14), 0.0)
        ann = np.expm1(np.clip(slope * 252.0, -50, 50))
        out.iloc[i, :] = ann * np.clip(r2, 0.0, 1.0)
    return out


def lowvol_mom_scores(close, dates):
    """20日收益 / 20日波动率(年化) = 夏普式动量。"""
    out = pd.DataFrame(np.nan, index=dates, columns=close.columns)
    px = close.reindex(dates)
    for i in range(MOM_WINDOW, len(dates)):
        p20 = px.iloc[i - MOM_WINDOW:i + 1].values
        if not np.all(np.isfinite(p20)) or np.any(p20 <= 0):
            continue
        ret20 = p20[-1] / p20[0] - 1.0
        lr = np.diff(np.log(p20), axis=0)
        vol = lr.std(axis=0, ddof=1) * np.sqrt(252.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            sc = np.where(vol > 1e-10, ret20 / vol, np.nan)
        out.iloc[i, :] = sc
    return out


def make_rotation_targets(scores, dates, topk=2, every=REBAL_EVERY,
                          fallback=BOND_ETF, rank_period=False):
    """T日收盘产生的目标权重; 只在调仓日给出 dict, 其余为 None。"""
    targets = {}
    rebal_idx = set(range(0, len(dates), every))
    month_ends = set()
    if rank_period:
        for i, d in enumerate(dates[:-1]):
            if d.month != dates[i + 1].month:
                rebal_idx.add(i)
        rebal_idx.add(len(dates) - 1)
    for i, d in enumerate(dates):
        if i not in rebal_idx:
            targets[d] = None
            continue
        s = scores.iloc[i].dropna()
        if len(s) < topk:
            targets[d] = None
            continue
        top = s.nlargest(topk)
        if (top.values < 0).all():
            targets[d] = {fallback: 1.0}
        else:
            w = np.repeat(1.0 / topk, len(top))
            targets[d] = dict(zip(top.index, w))
    return targets


def make_rp_targets(close, dates, window=RP_WINDOW):
    """月频风险平价: 近60日波动率倒数配权 (全ETF池)。"""
    px = close.reindex(dates)
    rets = np.log(px).diff()
    targets = {}
    month_end_idx = [i for i in range(len(dates) - 1)
                     if dates[i].month != dates[i + 1].month]
    month_end_idx.append(len(dates) - 1)
    for i in month_end_idx:
        hist = rets.iloc[max(0, i - window + 1):i + 1]
        if len(hist) < 20:
            targets[dates[i]] = None
            continue
        vol = hist.std(ddof=1) * np.sqrt(252.0)
        inv = 1.0 / vol.where(vol > 1e-10)
        if inv.sum() <= 0 or not np.all(np.isfinite(inv.dropna())):
            targets[dates[i]] = None
            continue
        w = (inv / inv.sum()).dropna()
        targets[dates[i]] = {c: float(v) for c, v in w.items()}
    for d in dates:
        targets.setdefault(d, None)
    return targets


# ----------------------------------------------------------------------------
# 3. 回测引擎: T日收盘信号 -> T+1开盘成交
# ----------------------------------------------------------------------------
def backtest(targets, close, openp, dates):
    op = openp.reindex(dates).values
    cl = close.reindex(dates).values
    codes = list(close.columns)
    n, m = len(dates), len(codes)
    if not (np.all(np.isfinite(op)) and np.all(np.isfinite(cl))):
        raise ValueError("non-finite open/close in backtest calendar")
    cash = 1.0
    shares = np.zeros(m)
    nav = np.zeros(n)
    weights = np.zeros((n, m))
    turnover = np.zeros(n)
    for i in range(n):
        if i > 0:
            t = targets.get(dates[i - 1])
            if t is not None:
                nav_open = cash + float(shares @ op[i])
                targ_val = np.zeros(m)
                for c, w in t.items():
                    targ_val[codes.index(c)] = float(w) * nav_open
                delta = targ_val - shares * op[i]
                for j in range(m):
                    if abs(delta[j]) > 1e-12:
                        shares[j] = targ_val[j] / op[i][j]
                        cash -= delta[j] + abs(delta[j]) * COST_SIDE
                turnover[i] = np.abs(delta).sum() / max(nav_open, 1e-12)
        nav_close = cash + float(shares @ cl[i])
        if not np.isfinite(nav_close) or nav_close <= 0:
            raise ValueError(f"invalid NAV at {dates[i]}")
        nav[i] = nav_close
        weights[i] = shares * cl[i] / nav_close
    return (pd.Series(nav, index=dates),
            pd.DataFrame(weights, index=dates, columns=codes),
            pd.Series(turnover, index=dates))


def blend_monthly(stock_nav, etf_nav, dates):
    """50% 股票冠军 + 50% ETF策略, 月度再平衡 (期间自然漂移)。"""
    s = stock_nav.reindex(dates).ffill().astype(float)
    e = etf_nav.reindex(dates).ffill().astype(float)
    if s.isna().any() or e.isna().any():
        raise ValueError("NaN in blend legs")
    rs = s.pct_change().fillna(0.0).clip(-0.5, 0.5)
    re = e.pct_change().fillna(0.0).clip(-0.5, 0.5)
    a = b = 0.5
    out = np.zeros(len(dates))
    for i, d in enumerate(dates):
        a *= (1.0 + rs.iloc[i])
        b *= (1.0 + re.iloc[i])
        out[i] = a + b
        if i == len(dates) - 1 or d.month != dates[i + 1].month:
            a = b = out[i] / 2.0
    return pd.Series(out, index=dates)


# ----------------------------------------------------------------------------
# 4. 指标
# ----------------------------------------------------------------------------
def calc_metrics(nav, start=None, end=None):
    s = nav.loc[start:end].astype(float)
    if len(s) < 2:
        raise ValueError("too few observations")
    base = s.iloc[0]
    s = s / base
    r = s.pct_change().dropna()
    years = len(s) / 252.0
    total = float(s.iloc[-1] - 1.0)
    cagr = float(s.iloc[-1] ** (1.0 / years) - 1.0)
    dd = float((s / s.cummax() - 1.0).min())
    sd = float(r.std(ddof=1))
    sharpe = float(r.mean() / sd * np.sqrt(252.0)) if sd > 1e-12 else 0.0
    calmar = float(cagr / abs(dd)) if dd < -1e-12 else float("nan")
    return {
        "total_return": round(total, 6),
        "cagr": round(cagr, 6),
        "max_drawdown": round(dd, 6),
        "sharpe": round(sharpe, 4),
        "calmar": round(calmar, 4) if np.isfinite(calmar) else None,
        "n_days": int(len(s)),
    }


def annual_returns(nav):
    s = nav.astype(float) / nav.iloc[0]
    out = {}
    for year, g in s.groupby(s.index.year):
        base = s.loc[s.index < g.index[0]]
        prev = float(base.iloc[-1]) if len(base) else 1.0
        out[str(year)] = round(float(g.iloc[-1] / prev - 1.0), 6)
    return out


def finite_check(obj, path="root"):
    bad = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            bad += finite_check(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            bad += finite_check(v, f"{path}[{i}]")
    elif isinstance(obj, float):
        if not np.isfinite(obj):
            bad.append(path)
    return bad


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    close_all, open_all, pool_info = load_etf_data()

    # 以股票报告的 A 股交易日历为主日历, ETF 数据对齐
    stock_df = pd.read_csv(STOCK_NAV_CSV, encoding="utf-8-sig", parse_dates=["date"])
    stock_df = stock_df.set_index("date").sort_index()
    dates = stock_df.loc[START:END].index
    dates = dates[dates <= pd.Timestamp(END)]
    print(f"[cal] master dates={len(dates)} {dates[0].date()} -> {dates[-1].date()}")
    close = close_all.reindex(dates)
    openp = open_all.reindex(dates)
    coverage = close.notna().mean().round(4).to_dict()
    close = close.ffill()
    openp = openp.ffill()
    if close.isna().any().any() or openp.isna().any().any():
        raise ValueError("ETF data cannot cover master calendar")

    # --- 打分 ---
    s_mom = mom_r2_scores(close, dates)
    s_lv = lowvol_mom_scores(close, dates)
    t_mom = make_rotation_targets(s_mom, dates)
    t_lv = make_rotation_targets(s_lv, dates)
    t_rp = make_rp_targets(close, dates)

    navs, ws = {}, {}
    for nm, tg in [("ETF_Mom20_Top2", t_mom),
                   ("ETF_LowVolMom_Top2", t_lv),
                   ("ETF_RiskParity", t_rp)]:
        navs[nm], ws[nm], _ = backtest(tg, close, openp, dates)
        print(f"[bt] {nm}: end nav={navs[nm].iloc[-1]:.4f}")

    # --- 股票冠军 & HS300 基准 ---
    stock_champ = stock_df["nav_V2_Classic_NoTiming"].reindex(dates).ffill().astype(float)
    hs300 = stock_df["nav_HS300"].reindex(dates).ffill().astype(float)
    navs["StockChampion_V2"] = stock_champ / stock_champ.iloc[0]
    navs["HS300"] = hs300 / hs300.iloc[0]

    # --- 依据 IS Sharpe 选取最优 ETF 轮动策略 (避免用 OOS 挑选) ---
    is_sharpe = {k: calc_metrics(navs[k], START, IS_END)["sharpe"]
                 for k in ["ETF_Mom20_Top2", "ETF_LowVolMom_Top2", "ETF_RiskParity"]}
    best_etf = max(is_sharpe, key=is_sharpe.get)
    navs["AllWeather_Blend"] = blend_monthly(stock_champ, navs[best_etf], dates)
    print(f"[blend] best ETF by IS Sharpe = {best_etf} ({is_sharpe[best_etf]:.3f})")

    # --- 写出 NAV ---
    nav_cols = ["ETF_Mom20_Top2", "ETF_LowVolMom_Top2", "ETF_RiskParity",
                "AllWeather_Blend", "StockChampion_V2", "HS300"]
    out = pd.DataFrame({c: navs[c] for c in nav_cols})
    for strat, w in ws.items():
        for c in CODES:
            out[f"w_{strat}_{c}"] = w[c].values
    out.index.name = "date"
    out.to_csv(OUT_NAV, encoding="utf-8-sig")
    if out.isna().any().any() or not np.isfinite(out.select_dtypes(float).values).all():
        raise ValueError("NaN/Inf in NAV output")

    # --- 指标 & 年度收益 ---
    windows = {"FULL": (START, END), "IS": (START, IS_END), "OOS": (OOS_START, END)}
    metrics = {w: {c: calc_metrics(navs[c], a, b) for c in nav_cols}
               for w, (a, b) in windows.items()}
    annuals = {c: annual_returns(navs[c]) for c in nav_cols}

    result = {
        "meta": {
            "worker": "Worker2 / direction2",
            "backtest_start": START, "backtest_end": END,
            "IS": f"{START}~{IS_END}", "OOS": f"{OOS_START}~{END}",
            "trading_days": int(len(dates)),
            "calendar_source": str(STOCK_NAV_CSV.relative_to(BASE)),
            "execution": "T close score -> T+1 open trade; no lookahead",
            "cost": {"buy": COST_SIDE, "sell": COST_SIDE, "round_trip": 2 * COST_SIDE,
                     "note": "ETF免印花税; 0.06%/边含滑点; 按成交金额计费"},
            "strategies": {
                "ETF_Mom20_Top2": "20日年化对数回归斜率*R^2, 每10交易日调仓, Top2等权; Top2动量均负则100%国债ETF(511010)",
                "ETF_LowVolMom_Top2": "20日收益/20日年化波动率(夏普动量), 每10交易日调仓, Top2等权; Top2均负则100%国债ETF",
                "ETF_RiskParity": "全ETF池近60日波动率倒数配权, 月频再平衡(全天候静态风险平价)",
                "AllWeather_Blend": f"50% 股票冠军(nav_V2_Classic_NoTiming) + 50% {best_etf}(按IS Sharpe事前选定), 月度再平衡",
                "StockChampion_V2": "股票策略基准 (读 reports/pit_v2_core_nav.csv)",
                "HS300": "沪深300基准 (同上文件 nav_HS300)",
            },
        },
        "etf_pool": pool_info,
        "excluded_etf": EXCLUDED_ETF,
        "data_note": "qlib cn_data/features 下无ETF数据; 全部ETF经东方财富 push2his kline (fqt=1 前复权) 拉取并缓存到 data/etf_daily/*.csv; 红利低波因子以 159905 深红利ETF + 510880 上证红利ETF 代理 (512890 实际2019-01-18才上市); 159915/513100 各有1天停牌, 用前值填充并在 calendar_coverage 中披露",
        "calendar_coverage": coverage,
        "is_sharpe_etf_selection": {k: round(v, 4) for k, v in is_sharpe.items()},
        "selected_etf_for_blend": best_etf,
        "metrics": metrics,
        "annual_returns": annuals,
    }
    bad = finite_check(result)
    if bad:
        raise ValueError(f"NaN/Inf in results: {bad[:10]}")
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"[done] {OUT_JSON} / {OUT_NAV}; no NaN/Inf")

    # --- 精简控制台表 ---
    hdr = f"{'strategy':<22}{'period':<6}{'total':>10}{'cagr':>9}{'maxdd':>10}{'sharpe':>8}{'calmar':>8}"
    print(hdr)
    print("-" * len(hdr))
    for w in ["FULL", "IS", "OOS"]:
        for c in nav_cols:
            m = metrics[w][c]
            cm = "-" if m["calmar"] is None else f"{m['calmar']:.2f}"
            print(f"{c:<22}{w:<6}{m['total_return']*100:>9.2f}%{m['cagr']*100:>8.2f}%"
                  f"{m['max_drawdown']*100:>9.2f}%{m['sharpe']:>8.2f}{cm:>8}")


if __name__ == "__main__":
    main()

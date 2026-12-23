#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
PIT-1800 方向1：券商金工 4 大进阶低频量价因子同台回测（只读复用 V2 core/stress）
==================================================================================

在严格 PIT-1800（2019-01-02 ~ 2026-11-26，IS 2019-2023 / OOS 2024-2026）上，
用 4 个经典券商金工日频进阶因子挑战当前冠军 LowVol+MidMom
（年化 14.39% / MaxDD -21.19% / Sharpe 0.89 = V2 stress 的 2 因子消融组合）。

4 个因子（全部仅用本地 OHLCV+Amount 与 SH000300，向量化计算）
------------------------------------------------------------
  1) IVOL60       : 近60日个股日收益对 SH000300 日收益滚动 OLS 残差标准差（越低越好→取负）
  2) FIP120       : Frog-in-the-Pan 路径平滑动量 = 近120日累计收益(扣近20日)
                    × 期间上涨天数占比 × 收益路径平滑度 |Σr|/Σ|r|
  3) STR60        : 近60日 log(volume) 标准差（越低越好）+ 5日/60日均量比 < 2.0
                    （剔除散户爆炒彩票股）
  4) ON_INTRA20   : 近20日累计日内收益(close/open-1) − 累计隔夜收益(open/prev_close-1)

同台 6 组策略（+2 基准）
------------------------
  Base_LowVol_MidMom / V3_IVOL_FIP / V3_IVOL_FIP_STR / V3_All4 /
  V3_All4_Top30(Top30/drop9,行业≤3) / V3_All4_Tranched(offset 0 & 10 各 50% 资金)
  基准：PIT_EQ1800 / HS300（reports/pit_s2_nav.csv）

口径与 core 完全一致：四道排雷门控、T 日收盘信号->T+1 开盘成交、停牌/一字涨跌停过滤、
双边成本 0.31%（买 0.13% 卖 0.18%）、月频 20 日调仓 Top20/drop6（Top30 对照为 drop9）。
只写 reports/pit_v3_factors_results.json 与 reports/pit_v3_factors_nav.csv，
不修改任何已有文件，不触碰其他 Worker 的脚本。

Python: <CONDA_ENV_BIN>/python
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings
from collections import Counter

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_pit_v2_core as core  # noqa: E402  (只读复用，不写回)
from backtest_engine import (  # noqa: E402
    BASE_DIR, IS_END, OOS_START, TRADING_DAYS, yearly_returns, sanitize,
)

REPORT_DIR = os.path.join(BASE_DIR, "reports")
os.makedirs(REPORT_DIR, exist_ok=True)

BT_START, PIT_END = core.BT_START, core.PIT_END
WINDOWS = {"full": (BT_START, PIT_END), "IS": (BT_START, IS_END),
           "OOS": (OOS_START, PIT_END)}

ROUND_TRIP = core.BUY_COST + core.SELL_COST          # 0.0031
BUY_SHARE = core.BUY_COST / ROUND_TRIP               # 0.13 / 0.31

# 因子超参（全部固定，不调参）
IVOL_WIN = 60
IVOL_MIN = core.MIN_VALID_DAYS_60   # 50，与 core 的 std60 / 门控口径一致
FIP_WIN, FIP_SKIP, FIP_MIN = 120, 20, 80
STR_WIN, STR_MIN, HOT_RATIO = 60, 50, 2.0
ON_WIN, ON_MIN = 20, 15

STRATEGY_SPECS = [
    # (name, score_key, topk, n_drop, cap, offset)
    ("Base_LowVol_MidMom", "base",   20,  6, 2,  0),
    ("V3_IVOL_FIP",        "f2",     20,  6, 2,  0),
    ("V3_IVOL_FIP_STR",    "f3",     20,  6, 2,  0),
    ("V3_All4",            "f4",     20,  6, 2,  0),
    ("V3_All4_Top30",      "f4",     30,  9, 3,  0),
    ("V3_All4_Tranched",   "f4",     20,  6, 2, None),  # None = 双梯队 offset 0/10
]


def log(*args):
    print("[%s]" % time.strftime("%H:%M:%S"), *args, flush=True)


# --------------------------------------------------------------------------- #
# 1. 向量化构建 4 个进阶因子 + 2 因子基准分位（逐行复刻 core 的横截面 rank 口径）
# --------------------------------------------------------------------------- #
def build_scores(cx):
    t0 = time.time()
    log("[2/5] 向量化计算 IVOL60 / FIP120 / STR60 / ON_INTRA20 ...")
    T, N = cx.T, cx.N
    idx, cols = pd.Index(cx.dates), pd.Index(cx.insts)

    cdf = pd.DataFrame(cx.close, index=idx, columns=cols)      # 原始 close，未上市为 NaN
    op = pd.DataFrame(cx.open, index=idx, columns=cols)
    vo = pd.DataFrame(cx.volume, index=idx, columns=cols)
    pool_df = pd.DataFrame(cx.pool, index=idx, columns=cols)
    ret = cdf.pct_change(fill_method=None)                      # 与 core 同口径

    # ---------- 基准：LowVol + MidMom（-STD60 + ROC120-ROC20）----------
    std60 = ret.rolling(IVOL_WIN, min_periods=IVOL_MIN).std()
    roc120 = cdf / cdf.shift(120) - 1.0
    roc20 = cdf / cdf.shift(20) - 1.0
    rk_vol = (-std60).where(pool_df).rank(axis=1, pct=True).to_numpy(dtype=np.float64)
    rk_mom = (roc120 - roc20).where(pool_df).rank(axis=1, pct=True).to_numpy(dtype=np.float64)
    del std60, roc120, roc20

    # ---------- 因子1：IVOL60（60日个股收益对 HS300 滚动 OLS 残差波动）----------
    idx_close = core.load_index_close(cx.dates).ffill().bfill()
    x = idx_close.pct_change(fill_method=None)
    x.iloc[0] = 0.0
    xv = x.to_numpy(dtype=np.float64)
    mask = ret.notna()                                          # x 已全有限
    y = ret
    xm = pd.DataFrame(np.broadcast_to(xv[:, None], (T, N)),
                      index=idx, columns=cols).where(mask)
    n = mask.astype(np.float64).rolling(IVOL_WIN, min_periods=IVOL_MIN).sum()
    sy = y.rolling(IVOL_WIN, min_periods=IVOL_MIN).sum()
    sx = xm.rolling(IVOL_WIN, min_periods=IVOL_MIN).sum()
    sxy = (y * xm).rolling(IVOL_WIN, min_periods=IVOL_MIN).sum()
    syy = (y * y).rolling(IVOL_WIN, min_periods=IVOL_MIN).sum()
    sxx = (xm * xm).rolling(IVOL_WIN, min_periods=IVOL_MIN).sum()
    del xm, x, idx_close

    with np.errstate(divide="ignore", invalid="ignore"):
        sxx_c = sxx - sx * sx / n
        sxy_c = sxy - sx * sy / n
        syy_c = syy - sy * sy / n
        beta = sxy_c.where(sxx_c > 1e-12) / sxx_c.where(sxx_c > 1e-12)
        resid_var = (syy_c - sxy_c * beta) / (n - 2.0)
    ivol = np.sqrt(resid_var.clip(lower=0.0))
    ivol = ivol.where(np.isfinite(ivol))
    rk_ivol = (-ivol).where(pool_df).rank(axis=1, pct=True).to_numpy(dtype=np.float64)
    del sxx, sx, sxy, syy, sy, n, sxx_c, sxy_c, syy_c, beta, resid_var, ivol

    # ---------- 因子2：FIP120（Frog-in-the-Pan 路径平滑动量）----------
    # 段 = t-119 ~ t-20（120日窗口扣最近20日）；上涨占比 × 平滑度 |Σr|/Σ|r|
    seg = FIP_WIN - FIP_SKIP
    up = (ret > 0).astype(np.float64).where(ret.notna())
    valid_cnt = ret.notna().astype(np.float64).rolling(
        seg, min_periods=FIP_MIN).sum().shift(FIP_SKIP)
    up_cnt = up.rolling(seg, min_periods=FIP_MIN).sum().shift(FIP_SKIP)
    abs_sum = ret.abs().rolling(seg, min_periods=FIP_MIN).sum().shift(FIP_SKIP)
    cum = cdf.shift(FIP_SKIP) / cdf.shift(FIP_WIN) - 1.0
    up_frac = (up_cnt / valid_cnt).where(valid_cnt > 0)
    smooth = (cum.abs() / (abs_sum + 1e-8)).clip(upper=1.0)
    fip = cum * up_frac * smooth
    rk_fip = fip.where(pool_df).rank(axis=1, pct=True).to_numpy(dtype=np.float64)
    del up, valid_cnt, up_cnt, abs_sum, cum, up_frac, smooth, fip, ret

    # ---------- 因子3：STR60（量稳 + 量比不过热）----------
    logvol = np.log(vo.where(vo > 0))
    lv_std = logvol.rolling(STR_WIN, min_periods=STR_MIN).std()
    vma5 = vo.rolling(5, min_periods=5).mean()
    vma60 = vo.rolling(STR_WIN, min_periods=STR_MIN).mean()
    hot = (vma5 / vma60) > HOT_RATIO                             # 5日/60日均量比过热
    str_raw = -lv_std                                            # 越低越好
    str_mask = pool_df & (~hot) & np.isfinite(str_raw)
    rk_str = str_raw.where(str_mask).rank(axis=1, pct=True).to_numpy(dtype=np.float64)
    del logvol, lv_std, vma5, vma60, hot, str_raw, str_mask, vo

    # ---------- 因子4：ON_INTRA20（日内承接 − 隔夜透支）----------
    intra = cdf / op - 1.0
    overnight = op / cdf.shift(1) - 1.0
    intra20 = intra.rolling(ON_WIN, min_periods=ON_MIN).sum()
    on20 = overnight.rolling(ON_WIN, min_periods=ON_MIN).sum()
    onintra = intra20 - on20
    rk_onintra = onintra.where(pool_df).rank(axis=1, pct=True).to_numpy(dtype=np.float64)
    del intra, overnight, intra20, on20, onintra, cdf, op, pool_df

    # ---------- 组合得分 ----------
    scores = {
        "base": (rk_vol + rk_mom) / 2.0,
        "f2": (rk_ivol + rk_fip) / 2.0,
        "f3": (rk_ivol + rk_fip + rk_str) / 3.0,
        "f4": (rk_ivol + rk_fip + rk_str + rk_onintra) / 4.0,
    }
    ranks = {"rk_vol": rk_vol, "rk_mom": rk_mom, "rk_ivol": rk_ivol,
             "rk_fip": rk_fip, "rk_str": rk_str, "rk_onintra": rk_onintra}

    diag = {}
    pool_t = cx.pool[cx.start_idx:]
    for key, s in scores.items():
        s_bt = s[cx.start_idx:]
        finite_in_pool = np.isfinite(s_bt[pool_t])
        daily_finite = np.isfinite(s_bt).sum(axis=1)
        diag[key] = {
            "finite_fraction_in_pool": round(float(finite_in_pool.mean()), 6),
            "daily_finite_min": int(daily_finite.min()),
            "daily_finite_max": int(daily_finite.max()),
        }
        # 与 core 同口径：pool 内因子窗口不足者得 NaN，选股时由 isfinite 自然剔除；
        # 只禁止 Inf 与"某日可选股票不足 Top20"两种情况。
        if np.isinf(s_bt).any():
            raise RuntimeError("score[%s] 含 Inf" % key)
        if daily_finite.min() < 25:
            raise RuntimeError("score[%s] 存在可选股票不足 25 的交易日" % key)
    diag["avg_rank_coverage_in_pool"] = {
        k: round(float(np.isfinite(v[cx.start_idx:][pool_t]).mean()), 6)
        for k, v in ranks.items()
    }
    log("      4因子+基准分位完成 %.1fs | pool内score覆盖率 %s"
        % (time.time() - t0,
           " ".join("%s=%.1f%%" % (k, 100 * d["finite_fraction_in_pool"])
                    for k, d in diag.items() if isinstance(d, dict)
                    and "finite_fraction_in_pool" in d)))
    return scores, diag


# --------------------------------------------------------------------------- #
# 2. 参数化 classic 模拟器（逐行复刻 run_pit_v2_stress.StressSim，扩展错峰首建）
# --------------------------------------------------------------------------- #
class FactorSim:
    def __init__(self, ctx, name, score, topk=20, n_drop=6, cap=2,
                 rebal_every=20, offset=0, round_trip=ROUND_TRIP):
        cx = ctx
        self.ctx, self.name = cx, name
        self.score = score
        self.topk, self.n_drop, self.cap = topk, n_drop, cap
        self.rebal_every = rebal_every
        self.buy_cost = round_trip * BUY_SHARE
        self.sell_cost = round_trip * (1.0 - BUY_SHARE)
        self.w_base = 1.0 / topk
        # offset=0 完全复刻 core/StressSim：首建信号日 start_idx-1，其后
        #   (t - start_idx) % 20 == 0；offset>0 时首建与调仓整体推迟 offset 天，
        #   实现双梯队真错峰。
        self.offset = offset
        self.first_signal = cx.start_idx - 1 + offset

    def select(self, t, holdings):
        cx = self.ctx
        s = self.score[t]
        cands = np.flatnonzero(cx.pool[t] & np.isfinite(s))
        if cands.size == 0:
            return [], []
        order = cands[np.argsort(-s[cands], kind="stable")]
        held = [j for j, p in holdings.items() if p["tag"] == "base"]
        sell = set()
        for j in held:
            if (not cx.pool[t, j]) or (not cx.pit[t, j]):
                sell.add(j)
        rest = [j for j in held if j not in sell]
        rest.sort(key=lambda j: (s[j] if np.isfinite(s[j]) else -np.inf))
        n_reg = min(self.n_drop, max(0, len(rest) - (self.topk - self.n_drop)))
        sell.update(rest[:n_reg])
        keep = [j for j in held if j not in sell]
        n_buy = self.topk - len(keep)
        counts = Counter(cx.ind[j] for j in holdings if j not in sell)
        buy = []
        for j in order:
            if n_buy <= 0:
                break
            if j in keep or j in sell or j in holdings:
                continue
            if counts[cx.ind[j]] >= self.cap:
                continue
            buy.append(int(j))
            counts[cx.ind[j]] += 1
            n_buy -= 1
        return sorted(sell), buy

    def run(self):
        cx = self.ctx
        T = cx.T
        cash = 1.0
        holdings, pending_sells, pending_buys = {}, {}, []
        nav, expos, turn = {}, {}, {}
        n_rebal = 0
        for t in range(cx.start_idx - 1, T):
            dt = cx.dates[t]
            # ---------------- T+1 开盘撮合 ----------------
            if t >= cx.start_idx:
                nav_open = cash + sum(
                    p["shares"] * cx.open[t, j]
                    for j, p in holdings.items() if np.isfinite(cx.open[t, j]))
                traded = 0.0
                for j, reason in list(pending_sells.items()):
                    p = holdings.get(j)
                    if p is None:
                        pending_sells.pop(j, None)
                        continue
                    if not cx.can_sell(t, j):
                        continue
                    px = float(cx.open[t, j])
                    cash += p["shares"] * px * (1.0 - self.sell_cost)
                    traded += p["shares"] * px
                    del holdings[j]
                    pending_sells.pop(j, None)
                for item in list(pending_buys):
                    j = item["j"]
                    if j in holdings or not cx.pit[t, j] or not cx.pool[t, j]:
                        pending_buys.remove(item)
                        continue
                    if not cx.can_buy(t, j):
                        continue
                    if sum(1 for p in holdings.values() if p["tag"] == "base") >= self.topk:
                        pending_buys.remove(item)
                        continue
                    if sum(1 for k in holdings if cx.ind[k] == cx.ind[j]) >= self.cap:
                        pending_buys.remove(item)
                        continue
                    px = float(cx.open[t, j])
                    target = min(item["w"] * item["decision_eq"], cash)
                    if not np.isfinite(target) or target <= 1e-6:
                        pending_buys.remove(item)
                        continue
                    shares = target / (px * (1.0 + self.buy_cost))
                    cost = shares * px * (1.0 + self.buy_cost)
                    cash -= cost
                    holdings[j] = dict(
                        shares=shares, entry_px=px, entry_t=t, cost_cash=cost,
                        peak=max(float(cx.close_eff[t, j]), px), tag="base")
                    traded += target
                    pending_buys.remove(item)
                turn[dt] = traded / nav_open if nav_open > 0 else 0.0

            # ---------------- 收盘估值 ----------------
            invested = sum(p["shares"] * cx.close_eff[t, j] for j, p in holdings.items())
            equity = cash + invested
            if not np.isfinite(equity):
                raise RuntimeError("%s: NAV 非有限值 @ %s" % (self.name, dt))
            nav[dt] = equity
            expos[dt] = invested / equity if equity > 0 else 0.0
            decision_eq = equity
            if t == T - 1:
                break

            # ---------------- 收盘生成 T+1 信号 ----------------
            for j, p in list(holdings.items()):
                if not cx.pit[t, j]:
                    pending_sells[j] = "pit_exit"

            if self.offset == 0:
                # 与 core.Sim / StressSim 逐行一致
                is_rebal = ((t == cx.start_idx - 1)
                            or (t > cx.start_idx
                                and (t - cx.start_idx) % self.rebal_every == 0))
            else:
                is_rebal = ((t == self.first_signal)
                            or (t > self.first_signal
                                and (t - self.first_signal) % self.rebal_every == 0))
            if is_rebal:
                n_rebal += 1
                sell, buy = self.select(t, holdings)
                for j in sell:
                    pending_sells[j] = "rebalance"
                pending_buys = [it for it in pending_buys if it["tag"] != "base"] + [
                    dict(j=j, w=self.w_base, tag="base", decision_eq=float(decision_eq))
                    for j in buy]

        nav_s = pd.Series(nav).sort_index()
        pos_s = pd.Series(expos).sort_index()
        if nav_s.isna().any() or not np.isfinite(nav_s.to_numpy(dtype=float)).all():
            raise RuntimeError("%s: 净值序列含 NaN/Inf" % self.name)
        years = len(cx.bt_dates) / TRADING_DAYS
        turn_s = pd.Series(turn).reindex(cx.bt_dates).fillna(0.0)
        return dict(nav=nav_s, position=pos_s,
                    annualized_turnover=round(float(turn_s.sum() / years), 4),
                    n_rebalances=n_rebal)


def summarize(name, bt, cx, config):
    nav_s, pos_s = bt["nav"], bt["position"]
    out = {
        "config": config,
        **{w: core.period_stats(nav_s, pos_s, a, b) for w, (a, b) in WINDOWS.items()},
        "yearly_returns": yearly_returns(nav_s),
        "annualized_turnover": bt["annualized_turnover"],
        "n_rebalances": bt["n_rebalances"],
        "final_nav": round(float(nav_s.iloc[-1]), 6),
    }
    log("      %-24s full %7.2f%% / OOS %7.2f%% | MDD %7.2f%% | Sharpe %.3f | turn %.2f"
        % (name, 100 * out["full"]["annualized_return"],
           100 * out["OOS"]["annualized_return"],
           100 * out["full"]["max_drawdown"], out["full"]["sharpe"],
           out["annualized_turnover"]))
    return out


# --------------------------------------------------------------------------- #
# 3. Main
# --------------------------------------------------------------------------- #
def main():
    t_all = time.time()
    log("[1/5] 构建 Context（只读复用 run_pit_v2_core.Context）...")
    cx = core.Context()

    scores, factor_diag = build_scores(cx)
    bt_idx = pd.Index(cx.bt_dates)
    nav_out = pd.DataFrame(index=bt_idx)
    strategies = {}

    log("[3/5] 同台回测 6 组策略 ...")
    for name, skey, topk, n_drop, cap, offset in STRATEGY_SPECS:
        t0 = time.time()
        sc = scores[skey]
        config = {
            "score": {"base": "(-STD60 + ROC120-ROC20)/2",
                      "f2": "(-IVOL60_rank + FIP120_rank)/2",
                      "f3": "(-IVOL60 + FIP120 + STR60)/3",
                      "f4": "(-IVOL60 + FIP120 + STR60 + ON_INTRA20)/4"}[skey],
            "topk": topk, "n_drop": n_drop, "industry_cap": cap,
            "rebalance_days": 20,
            "round_trip_cost": ROUND_TRIP, "weight_per_stock": round(1.0 / topk, 6),
        }
        if offset is None:
            # 双梯队：offset=0 与 offset=10 各 50% 资金，净值/仓位/换手按资金加权合并
            legs = []
            for off in (0, 10):
                sim = FactorSim(cx, name + "_off%d" % off, sc, topk, n_drop, cap,
                                rebal_every=20, offset=off)
                legs.append(sim.run())
            combined = {
                "nav": 0.5 * (legs[0]["nav"] + legs[1]["nav"]),
                "position": 0.5 * (legs[0]["position"] + legs[1]["position"]),
                "annualized_turnover": round(
                    0.5 * (legs[0]["annualized_turnover"] + legs[1]["annualized_turnover"]), 4),
                "n_rebalances": legs[0]["n_rebalances"] + legs[1]["n_rebalances"],
            }
            config["tranche"] = {"offsets": [0, 10], "weight_per_leg": 0.5}
            bt = combined
        else:
            config["rebalance_offset"] = offset
            bt = FactorSim(cx, name, sc, topk, n_drop, cap,
                           rebal_every=20, offset=offset).run()

        strategies[name] = summarize(name, bt, cx, config)
        nav_out["nav_" + name] = bt["nav"].reindex(nav_out.index).values
        nav_out["position_" + name] = bt["position"].reindex(nav_out.index).values
        log("      (%s %.1fs)" % (name, time.time() - t0))

    log("[4/5] 基准 PIT_EQ1800 / HS300 ...")
    bm = pd.read_csv(os.path.join(REPORT_DIR, "pit_s2_nav.csv"),
                     encoding="utf-8-sig", index_col=0)
    bm.index = pd.to_datetime(bm.index).strftime("%Y-%m-%d")
    benchmarks = {}
    one_pos = pd.Series(1.0, index=bt_idx)
    for col in ("PIT_EQ1800", "HS300"):
        src = bm[col].reindex(cx.bt_dates).ffill().bfill()
        base_v = float(src.loc[BT_START])
        one = pd.Series((src / base_v).to_numpy(), index=bt_idx)
        nav_out["nav_" + col] = one.values
        benchmarks[col] = {
            **{w: core.period_stats(one, one_pos, a, b) for w, (a, b) in WINDOWS.items()},
            "yearly_returns": yearly_returns(one),
        }

    if not np.isfinite(nav_out.to_numpy(dtype=float)).all():
        raise RuntimeError("NAV 表含 NaN/Inf")

    # ---------------- 冠军复现校验 ---------------- #
    champ = {"annualized_return": 0.1439, "max_drawdown": -0.2119, "sharpe": 0.89}
    base_full = strategies["Base_LowVol_MidMom"]["full"]
    rep = {k: round(abs(float(base_full[k]) - v), 6) for k, v in champ.items()}
    champion_check = {"claimed": champ, "replicated": {
        k: base_full[k] for k in champ}, "abs_diff": rep,
        "ok": bool(max(rep.values()) < 0.001)}

    # ---------------- 挑战判定 ---------------- #
    def win(name, w):
        s, b = strategies[name][w], strategies["Base_LowVol_MidMom"][w]
        return (s["annualized_return"] > b["annualized_return"]
                and s["sharpe"] > b["sharpe"]
                and s["max_drawdown"] > b["max_drawdown"])

    challengers = [n for n in strategies if n != "Base_LowVol_MidMom"]
    verdict = {
        "champion": "Base_LowVol_MidMom",
        "champion_replication_check": champion_check,
        "strict_3d_win": {
            n: {w: bool(win(n, w)) for w in ("full", "IS", "OOS")} for n in challengers},
        "beats_champion_full": [n for n in challengers if win(n, "full")],
        "beats_champion_OOS": [n for n in challengers if win(n, "OOS")],
    }
    verdict["conclusion"] = (
        "全区间三维(年化/Sharpe/MaxDD)打败冠军: %s" %
        (", ".join(verdict["beats_champion_full"]) if verdict["beats_champion_full"] else "无")
    )

    log("[5/5] 写出报告 ...")
    results = {
        "meta": {
            "task": "PIT-1800 direction-1: 4 advanced broker quant price-volume factors",
            "python": sys.executable,
            "universe": "csi300+csi500+csi1000 完整历史记录 (严格 PIT)",
            "pit_window": [core.PIT_START, PIT_END],
            "eval_window": [BT_START, PIT_END], "IS": [BT_START, IS_END],
            "OOS": [OOS_START, PIT_END],
            "n_historical_stocks": cx.N,
            "gates": {
                "g1": "剔除停牌/一字板/近60日有效交易日<50",
                "g2": "剔除20日均成交额处于当日池后30%",
                "g3": "剔除近20日日收益率标准差处于池内最高10%",
                "g4": "同行业最多持仓2支(Top30为3支)，未知行业独立桶",
                "hot_volume": "STR60 中 5日/60日均量比>2.0 不参与该因子排名",
            },
            "execution": "T 日收盘信号 -> T+1 开盘成交；停牌/一字涨跌停过滤；"
                         "四道门控；月频20日 Top20/drop6（Top30/drop9）；单行业≤2(≤3)",
            "costs": {"buy": core.BUY_COST, "sell": core.SELL_COST,
                      "round_trip": ROUND_TRIP},
            "factor_params": {"IVOL60": [IVOL_WIN, IVOL_MIN],
                              "FIP120": [FIP_WIN, FIP_SKIP, FIP_MIN],
                              "STR60": [STR_WIN, STR_MIN, HOT_RATIO],
                              "ON_INTRA20": [ON_WIN, ON_MIN]},
            "benchmarks": "reports/pit_s2_nav.csv (PIT_EQ1800 / sh000300)",
            "reuse": "只读复用 run_pit_v2_core.py（Context/period_stats/面板），"
                     "模拟器逐行复刻 run_pit_v2_stress.py 的 classic 分支",
            "runtime_seconds": round(time.time() - t_all, 1),
        },
        "factor_diagnostics": factor_diag,
        "strategies": strategies,
        "benchmarks": benchmarks,
        "verdict": verdict,
    }
    clean = sanitize(results)
    assert_no_nonfinite(clean)

    jpath = os.path.join(REPORT_DIR, "pit_v3_factors_results.json")
    npath = os.path.join(REPORT_DIR, "pit_v3_factors_nav.csv")
    with open(jpath, "w", encoding="utf-8") as fh:
        json.dump(clean, fh, ensure_ascii=False, indent=2)
    nav_out.index.name = "date"
    nav_out.to_csv(npath, encoding="utf-8-sig")
    log("saved %s / %s" % (jpath, npath))

    print_report(clean)
    log("ALL DONE in %.1fs" % (time.time() - t_all))


def assert_no_nonfinite(obj):
    if isinstance(obj, dict):
        for v in obj.values():
            assert_no_nonfinite(v)
    elif isinstance(obj, list):
        for v in obj:
            assert_no_nonfinite(v)
    elif isinstance(obj, float):
        assert np.isfinite(obj), "发现 NaN/Inf"


def pct(x, d=2):
    return "--" if x is None else ("%.*f%%" % (d, 100 * float(x)))


def num(x, d=3):
    return "--" if x is None else ("%.*f" % (d, float(x)))


def print_report(r):
    names = [sp[0] for sp in STRATEGY_SPECS] + ["PIT_EQ1800", "HS300"]
    strategies, benchmarks = r["strategies"], r["benchmarks"]
    print("\n===== 核心指标 (full / IS / OOS) =====")
    hdr = "%-5s%-24s%10s%10s%9s%8s%8s%10s" % (
        "win", "strategy", "total_ret", "ann_ret", "maxdd", "sharpe", "calmar", "ann_turn")
    print(hdr)
    for w in ("full", "IS", "OOS"):
        for name in names:
            if name in strategies:
                m = strategies[name][w]
                turn = strategies[name]["annualized_turnover"]
            else:
                m = benchmarks[name][w]
                turn = None
            print("%-5s%-24s%9s%9s%8s%8s%8s%10s" % (
                w, name, pct(m["total_return"]), pct(m["annualized_return"]),
                pct(m["max_drawdown"]), num(m["sharpe"], 3),
                num(m["calmar"], 3), "--" if turn is None else num(turn, 2)))
        print()
    print("===== 分年度收益 =====")
    yr = {n: (strategies[n]["yearly_returns"] if n in strategies
              else benchmarks[n]["yearly_returns"]) for n in names}
    years = sorted({y for v in yr.values() for y in v})
    print("%-6s" % "year" + "".join("%18s" % n for n in names))
    for y in years:
        print("%-6s" % y + "".join(
            ("%17.2f%%" % (100 * yr[n][y])) if y in yr[n] else "%18s" % "--"
            for n in names))
    v = r["verdict"]
    print("\n===== 判定 =====")
    print("冠军复现: %s" % v["champion_replication_check"])
    print("打败冠军(full, 三维严格): %s" % (v["beats_champion_full"] or "无"))
    print("打败冠军(OOS, 三维严格): %s" % (v["beats_champion_OOS"] or "无"))


if __name__ == "__main__":
    main()

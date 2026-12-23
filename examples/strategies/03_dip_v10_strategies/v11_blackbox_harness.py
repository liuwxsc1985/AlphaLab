#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
V11 物理隔离黑盒评估框架 (v11_blackbox_harness.py)
================================================================================
唯一目的：在开发期（dev）从物理上截断一切数据到 2024-12-31，使得调参/选股/因子
挖掘绝无可能看到 2025/2026；只有在 run_v11_unseal_blackbox.py 用显式 token 开盒时，
才允许把日历、Qlib 价格/成交量/PIT 掩码、PIT 基本面/估值/分红面板以及后续挂载的
正交面板加载到 2026-11-26。

严格只读复用既有脚本，不修改 run_pit_v2_core.py 或任何 V4-V10 旧脚本/数据/报告：
  * run_pit_v2_core.py            : Context / period_stats / trading_calendar
  * run_pit_v4_fundamental.py     : build_fund_panels / zscore_panel / neutral
  * run_pit_v5_tranche_exec.py    : BUY_COST / SELL_COST / REBAL_EVERY
  * run_pit_v6_flagship.py        : build_inputs (V6_F1 / 面板 / base block)
  * run_pit_v6_alpha_mine.py      : build_fin_panel (NOTICE_DATE 截断)
  * run_pit_v8_quality_ic.py      : build_factors (accruals 等零前视质量因子)
  * run_pit_v8_veto_and_refine.py : make_veto (accruals 硬否决)
  * run_pit_v9_portfolio_exec.py  : V9PortfolioSim (Sol 审计撮合)
  * run_pit_v9_apex_and_stress.py : ApexSim (soft_tilt 兼容子类)
  * run_execution_audit.py        : replay_etf (ETF 审计撮合)
  * run_dual_core_v10_frontier.py : rp_blend_weight / composite_nav_multi / rebal_flags
  * run_etf_rotation_v4.py        : load_all_etf_data (本地 ETF 缓存)

Python: <CONDA_ENV_BIN>/python
"""
from __future__ import annotations

import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import run_pit_v2_core as core            # noqa: E402  只读复用
import run_pit_v4_fundamental as v4       # noqa: E402  只读复用
import run_pit_v5_tranche_exec as v5      # noqa: E402  只读复用
import run_pit_v6_flagship as v6          # noqa: E402  只读复用
import run_pit_v6_alpha_mine as am        # noqa: E402  只读复用
import run_pit_v8_quality_ic as qic       # noqa: E402  只读复用
import run_pit_v8_veto_and_refine as v8   # noqa: E402  只读复用
import run_pit_v9_portfolio_exec as ve    # noqa: E402  只读复用
import run_pit_v9_apex_and_stress as apex  # noqa: E402  只读复用
import run_execution_audit as ea          # noqa: E402  只读复用
import run_dual_core_v10_frontier as dual  # noqa: E402  只读复用
import run_etf_rotation as etfbase        # noqa: E402  只读复用 ETF_DIR
import run_etf_rotation_v4 as etf4        # noqa: E402  只读复用 ETF 缓存
from backtest_engine import BASE_DIR, TRADING_DAYS  # noqa: E402

# --------------------------------------------------------------------------- #
# 时间常量（唯一权威定义）
# --------------------------------------------------------------------------- #
WARMUP_START = '2016-01-01'
DEV_START = '2017-01-03'
DEV_END = '2024-12-31'
DEV_EARLY = ('2017-01-03', '2020-12-31')
DEV_LATE = ('2021-01-04', '2024-12-31')
BLACKBOX_START = '2025-01-02'
BLACKBOX_END = '2026-11-26'
UNSEAL_TOKEN = 'I_ACKNOWLEDGE_SINGLE_UNSEAL'

DEV_YEARS = tuple(range(2017, 2025))
BLACKBOX_YEARS = tuple(range(2017, 2027))
SOL_EXECUTION_MODE = 't1_open'

DATA_ROOT = os.path.join(BASE_DIR, 'data')
FUND_DIR_BASE = os.path.join(DATA_ROOT, 'pit_fundamentals')
FUND_DIR_EXT = os.path.join(DATA_ROOT, 'pit_fundamentals_ext')
ETF_DIR_BASE = os.path.join(DATA_ROOT, 'etf_daily')
ETF_DIR_EXT = os.path.join(DATA_ROOT, 'etf_daily_ext')


def resolve_fund_dir(use_ext_data=True):
    """扩展基本面目录完整则优先，否则回退标准目录（兼容单测/最小环境）。"""
    need = ('fin.parquet', 'val.parquet', 'div.parquet')
    if use_ext_data and all(
            os.path.isfile(os.path.join(FUND_DIR_EXT, f))
            and os.path.getsize(os.path.join(FUND_DIR_EXT, f)) > 0
            for f in need):
        return FUND_DIR_EXT
    return FUND_DIR_BASE


def resolve_etf_dir(use_ext_data=True):
    """扩展 ETF 目录含全部 15 只标的才启用，防止读到填充中的半成品。"""
    codes = getattr(etf4, 'ALL_CODES', ())
    if use_ext_data and codes and all(
            os.path.isfile(os.path.join(ETF_DIR_EXT, c + '.csv'))
            and os.path.getsize(os.path.join(ETF_DIR_EXT, c + '.csv')) > 0
            for c in codes):
        return ETF_DIR_EXT
    return ETF_DIR_BASE


def _patch_data_dirs(use_ext_data=True):
    """把扩展/标准数据目录注入所有只读复用模块（不写任何文件）。"""
    fund_dir = resolve_fund_dir(use_ext_data)
    for mod in (v4, am, qic):
        if hasattr(mod, 'FUND_DIR'):
            mod.FUND_DIR = fund_dir
    etfbase.ETF_DIR = __import__('pathlib').Path(resolve_etf_dir(use_ext_data))
    return fund_dir, str(etfbase.ETF_DIR)


# --------------------------------------------------------------------------- #
# BlackboxContext：物理隔离的核心
# --------------------------------------------------------------------------- #
class BlackboxContext(core.Context):
    """core.Context 的物理隔离子类。

    dev（默认）：所有日历/面板被硬截断到 <= 2024-12-31，初始化末尾强制断言。
    unseal：仅在 _unseal_token == 'I_ACKNOWLEDGE_SINGLE_UNSEAL' 时加载到 2026-11-26。
    """

    _PANEL_2D = ('open', 'high', 'low', 'close', 'volume', 'amount', 'close_eff',
                 'prev_close', 'pit', 'pool')
    _PANEL_1D = ('score', 'pb', 'breadth', 'armed', 'up', 'idx_close')
    _STOCK_1D = ('ind', 'limit_up', 'limit_dn')  # 股票维度，绝不可按日期截断

    def __init__(self, mode='dev', use_ext_data=True, _unseal_token=None):
        if mode not in ('dev', 'unseal'):
            raise ValueError("mode 必须是 'dev' 或 'unseal'，收到 %r" % (mode,))
        if mode == 'unseal' and _unseal_token != UNSEAL_TOKEN:
            raise PermissionError(
                "unseal 模式需要 _unseal_token='%s'；这是不可逆的单次开盒验收"
                % UNSEAL_TOKEN)
        self.mode = mode
        self.use_ext_data = bool(use_ext_data)
        self.end_date = DEV_END if mode == 'dev' else BLACKBOX_END
        self.data_dirs = _patch_data_dirs(self.use_ext_data)
        self.extra_panels = {}
        self._v11_cache = {}

        # 临时改写 core 的时间边界，让父类原始实现自己完成物理截断；
        # 父类构造完成后恢复，避免污染任何旧脚本的模块常量。
        orig = (core.PIT_START, core.BT_START, core.PIT_END)
        core.PIT_START = WARMUP_START
        core.BT_START = DEV_START
        core.PIT_END = self.end_date
        try:
            super().__init__()
        finally:
            core.PIT_START, core.BT_START, core.PIT_END = orig

        # 二次硬截断（防御性）：即便上游返回了超界数据，也会被物理切掉。
        k = int(sum(1 for d in self.dates if d <= self.end_date))
        self._hard_truncate(k)
        self.dates = list(self.dates[:k])
        self.T = len(self.dates)
        self.start_idx = next((i for i, d in enumerate(self.dates) if d >= DEV_START), 0)
        self.bt_dates = self.dates[self.start_idx:]
        self.cal_end = self.dates[-1]

        if mode == 'dev':
            assert self.dates[-1] <= DEV_END, (
                "V11 dev 隔离失败：日历末日 %s > %s" % (self.dates[-1], DEV_END))
        else:
            assert self.dates[-1] <= BLACKBOX_END, "unseal 日历越界"

    def _hard_truncate(self, k):
        for attr in self._PANEL_2D:
            arr = getattr(self, attr, None)
            if isinstance(arr, np.ndarray) and arr.ndim == 2 and arr.shape[0] > k:
                setattr(self, attr, np.ascontiguousarray(arr[:k]))
        for attr in self._PANEL_1D:
            arr = getattr(self, attr, None)
            if isinstance(arr, np.ndarray) and arr.ndim == 1 and arr.shape[0] > k:
                setattr(self, attr, np.ascontiguousarray(arr[:k]))

    def attach_panel(self, name, panel):
        """挂载正交面板；dev 下物理截断到隔离边界，不接受任何 2025/2026 行。"""
        arr = np.asarray(panel)
        if arr.ndim < 1:
            raise ValueError("panel %r 必须是至少一维数组" % name)
        if arr.shape[0] > self.T:
            # 超界行（如 2025/2026）在这里被硬切掉，物理上不进入上下文
            arr = np.ascontiguousarray(arr[:self.T])
        if arr.shape[0] != self.T:
            raise ValueError("panel %r 行数 %d 与隔离日历长度 %d 不符"
                             % (name, arr.shape[0], self.T))
        self.extra_panels[str(name)] = arr
        return arr

    def fund_panels(self):
        """PIT 基本面/估值/分红面板（来自隔离目录，且行与截断日历对齐）。"""
        if 'fund' not in self._v11_cache:
            _patch_data_dirs(self.use_ext_data)
            panels, block, audit = v4.build_fund_panels(self)
            for key, value in tuple(panels.items()):
                if isinstance(value, np.ndarray) and value.shape[0] > self.T:
                    panels[key] = value[:self.T]
            if isinstance(block, np.ndarray) and block.shape[0] > self.T:
                block = block[:self.T]
            self._v11_cache['fund'] = (panels, block, audit)
        return self._v11_cache['fund']

    def isolation_report(self):
        return {
            'mode': self.mode, 'end_date': self.end_date, 'cal_end': self.cal_end,
            'n_days': self.T, 'n_stocks': self.N,
            'fund_dir': self.data_dirs[0], 'etf_dir': self.data_dirs[1],
            'extra_panels': sorted(self.extra_panels),
        }


# --------------------------------------------------------------------------- #
# V6/V7/V8 因子与打分：统一构建入口（2017-2024 / 2019-2026 均可一键跑通）
# --------------------------------------------------------------------------- #
def build_v8_baseline_inputs(cx):
    """V7_Crown 信号 + base block + accruals 因子，带上下文级缓存。"""
    if not isinstance(cx, BlackboxContext):
        raise TypeError("build_v8_baseline_inputs 需要 BlackboxContext")
    if 'baseline' in cx._v11_cache:
        return cx._v11_cache['baseline']
    _patch_data_dirs(cx.use_ext_data)
    inp = v6.build_inputs(cx)
    panels, pool = inp['panels'], cx.pool
    z, neutral = v4.zscore_panel, v4.neutral
    dy = np.clip(panels['DY_TTM'], 0.0, 0.12)
    score = 0.85 * neutral(z(inp['scores'][v6.F1], pool)) + \
        0.15 * neutral(z(dy, pool))
    block = inp['block']['base']
    accruals = qic.build_factors(cx, panels, pool)[0]['accruals']
    if not np.isinf(score[cx.start_idx:]).any():
        pass
    else:
        raise RuntimeError('V7_Crown score 含 Inf')
    out = {
        'inputs': inp, 'panels': panels, 'pool': pool, 'score': score,
        'block': block, 'accruals': accruals,
        'v8_veto15': block | v8.make_veto(accruals, pool, block, 'high', 0.15)[0],
        'v8_veto10': block | v8.make_veto(accruals, pool, block, 'high', 0.10)[0],
    }
    cx._v11_cache['baseline'] = out
    return out


def accruals_veto(cx, base=None, quantile=0.15):
    base = base or build_v8_baseline_inputs(cx)
    return base['block'] | v8.make_veto(
        base['accruals'], cx.pool, base['block'], 'high', float(quantile))[0]


# --------------------------------------------------------------------------- #
# 审计撮合接口（强制 Sol 审计版 T+1 开盘）
# --------------------------------------------------------------------------- #
def run_stock_audit(cx, name, score, block, cfg,
                    execution_mode=SOL_EXECUTION_MODE, conservative=False,
                    cost_mult=1.0):
    """股票回测：底层 V9PortfolioSim/ApexSim，强制 execution_mode='t1_open'。"""
    if execution_mode != SOL_EXECUTION_MODE:
        raise ValueError("V11 Sol 审计版强制 execution_mode='t1_open'，收到 %r"
                         % (execution_mode,))
    if not (np.isfinite(cost_mult) and cost_mult > 0):
        raise ValueError("cost_mult 必须为正有限数")
    _patch_data_dirs(cx.use_ext_data)
    sim = apex.ApexSim(cx, str(name), score, block, dict(cfg),
                       exec_mode=SOL_EXECUTION_MODE)
    bt = ve.V9PortfolioSim.run(sim, SOL_EXECUTION_MODE, bool(conservative),
                               v5.BUY_COST * float(cost_mult),
                               v5.SELL_COST * float(cost_mult))
    return bt


def run_etf_audit(cx, name, targets, cost=0.0006, ledger=None):
    """ETF 回测：复用 run_execution_audit.replay_etf，价格数据硬截断到边界。"""
    _patch_data_dirs(cx.use_ext_data)
    close_all, open_all = etf4.load_all_etf_data()
    end = cx.end_date
    close = close_all.loc[close_all.index <= end]
    opening = open_all.loc[open_all.index <= end]
    dates = pd.DatetimeIndex([d for d in cx.dates if d <= end])
    norm = {}
    for day, target in targets.items():
        ts = pd.Timestamp(day)
        if ts <= pd.Timestamp(end):
            norm[ts] = target
    ledger = [] if ledger is None else ledger
    nav, weights, turn = ea.replay_etf(norm, close, opening, dates,
                                       float(cost), ledger)
    return {'name': str(name), 'nav': nav, 'turn': turn, 'weights': weights,
            'orders': list(ledger)}


def run_dualcore_audit(cx, name, stock_nav, etf_nav,
                       cost_one_side=dual.COST_ONE_SIDE):
    """双核合成：复用 V10 DynRP（rp_blend_weight + composite_nav_multi）。"""
    end = cx.end_date

    def _norm(nav):
        s = pd.Series(nav).sort_index()
        s.index = [str(x)[:10] for x in s.index]
        return s[~s.index.duplicated(keep='last')]

    a_all, b_all = _norm(stock_nav), _norm(etf_nav)
    idx = pd.Index([d for d in a_all.index
                    if d <= end and d in set(b_all.index)])
    if len(idx) < 2:
        raise ValueError("双核合成可用交易日不足 2 天")
    a = a_all.reindex(idx).ffill().astype(float)
    b = b_all.reindex(idx).ffill().astype(float)
    sr = a.pct_change(fill_method=None)
    er = b.pct_change(fill_method=None)
    w = dual.rp_blend_weight(sr, er).reindex(idx).fillna(0.50)
    target = np.column_stack([w.to_numpy(dtype=float),
                              1.0 - w.to_numpy(dtype=float)])
    flags = dual.rebal_flags(len(idx))
    nav, actual, info = dual.composite_nav_multi([a, b], target, flags, idx,
                                                 cost_one_side)
    prev = actual[:-1] * np.column_stack([
        (1.0 + sr.iloc[1:].fillna(0.0)).to_numpy(dtype=float),
        (1.0 + er.iloc[1:].fillna(0.0)).to_numpy(dtype=float)])
    prev /= prev.sum(axis=1, keepdims=True)
    traded = np.abs(target[1:] - prev).sum(axis=1) * flags[1:]
    turn = pd.Series(np.r_[0.0, traded], index=idx)
    return {'name': str(name), 'nav': nav, 'turn': turn, 'weight': w,
            'info': info, 'stock_leg': a, 'etf_leg': b}


# --------------------------------------------------------------------------- #
# 指标：dev 模式物理上不输出任何 2025/2026 字段
# --------------------------------------------------------------------------- #
def window_metrics(nav, turn=None, mode='dev'):
    if mode not in ('dev', 'unseal'):
        raise ValueError("mode 必须是 'dev' 或 'unseal'")
    s = pd.Series(nav).sort_index()
    s.index = [str(x)[:10] for x in s.index]
    end = DEV_END if mode == 'dev' else BLACKBOX_END
    s = s[s.index <= end]
    if s.empty:
        raise ValueError("净值序列在隔离边界内为空")
    pos = pd.Series(1.0, index=s.index)
    if turn is None:
        turn_s = pd.Series(0.0, index=s.index)
    else:
        turn_s = pd.Series(turn).sort_index()
        turn_s.index = [str(x)[:10] for x in turn_s.index]
        turn_s = turn_s.reindex(s.index).fillna(0.0)

    def _stats(a, b):
        st = core.period_stats(s, pos, a, b)
        sel = turn_s[(turn_s.index >= a) & (turn_s.index <= b)]
        years = len(sel) / TRADING_DAYS
        st['annualized_turnover'] = round(float(sel.sum() / years), 4) if years > 0 else None
        return st

    out = {
        'DEV_FULL': _stats(DEV_START, DEV_END),
        'DEV_EARLY': _stats(*DEV_EARLY),
        'DEV_LATE': _stats(*DEV_LATE),
    }
    years = DEV_YEARS if mode == 'dev' else BLACKBOX_YEARS
    out['yearly'] = {str(y): _stats('%04d-01-01' % y, '%04d-12-31' % y)
                     for y in years}
    if mode == 'unseal':
        out['TEN_YEAR_FULL'] = _stats(DEV_START, BLACKBOX_END)
        out['BLACKBOX'] = _stats(BLACKBOX_START, BLACKBOX_END)
    if mode == 'dev':
        flat = dict(out)
        flat.pop('yearly', None)
        for key, value in out['yearly'].items():
            flat['yearly_' + key] = value
        bad = [k for k in flat if '2025' in str(k) or '2026' in str(k)]
        if bad or any(str(v.get('start', '')).startswith(('2025', '2026'))
                      or str(v.get('end', '')).startswith(('2025', '2026'))
                      for v in flat.values() if isinstance(v, dict)):
            raise AssertionError("dev 模式泄露了黑盒字段: %s" % bad)
    return out


__all__ = [
    'WARMUP_START', 'DEV_START', 'DEV_END', 'DEV_EARLY', 'DEV_LATE',
    'BLACKBOX_START', 'BLACKBOX_END', 'UNSEAL_TOKEN', 'SOL_EXECUTION_MODE',
    'BlackboxContext', 'build_v8_baseline_inputs', 'accruals_veto',
    'run_stock_audit', 'run_etf_audit', 'run_dualcore_audit', 'window_metrics',
]

"""AST -> shared DAG CSE evaluator with bounded LRU cache & precomputed context."""
from __future__ import annotations

import gc
import math
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import bottleneck as bn
import numpy as np
import pandas as pd

from alphalab.config import check_memory_guard
from alphalab.expr import BinOp, Call, Field, Num, Ternary, UnaryOp, compile_expr
from alphalab.ops import OPS_CLEAN, OPS_COMPAT
from alphalab.strategy import cs_pct_rank


class BoundedLRUCache:
    """Thread-safe memory-bounded LRU cache for float32 matrices with memory-guard eviction."""

    def __init__(self, max_bytes: int = int(1.5 * 1024**3), soft_rss_gb: float = 6.0):
        self.max_bytes = max(16 * 1024 * 1024, int(max_bytes))
        self.soft_rss_gb = float(soft_rss_gb)
        self._lock = threading.RLock()
        self._store: OrderedDict[str, np.ndarray] = OrderedDict()
        self._cur_bytes: int = 0
        self.hits: int = 0
        self.misses: int = 0

    def get(self, key: str) -> np.ndarray | None:
        with self._lock:
            arr = self._store.get(key)
            if arr is None:
                self.misses += 1
                return None
            self.hits += 1
            self._store.move_to_end(key)
            return arr

    def put(self, key: str, arr: np.ndarray) -> None:
        nbytes = int(arr.nbytes)
        if nbytes > self.max_bytes:
            return
        with self._lock:
            if key in self._store:
                self._cur_bytes -= int(self._store[key].nbytes)
                self._store.move_to_end(key)
            self._store[key] = arr
            self._cur_bytes += nbytes
            while self._cur_bytes > self.max_bytes and len(self._store) > 1:
                _, evicted = self._store.popitem(last=False)
                self._cur_bytes -= int(evicted.nbytes)

    def shrink_if_memory_pressure(self, cfg: dict[str, Any] | None = None) -> bool:
        try:
            state = check_memory_guard(cfg) if cfg else {"rss_gb": 0.0, "status": "ok"}
            if state.get("status") != "ok" or float(state.get("rss_gb", 0.0)) >= self.soft_rss_gb:
                with self._lock:
                    target = self.max_bytes // 2
                    while self._cur_bytes > target and self._store:
                        _, evicted = self._store.popitem(last=False)
                        self._cur_bytes -= int(evicted.nbytes)
                gc.collect()
                return True
        except Exception:
            pass
        return False

    def clear(self) -> None:
        with self._lock:
            self._store.clear()
            self._cur_bytes = 0
        gc.collect()

    @property
    def hit_rate(self) -> float:
        with self._lock:
            tot = self.hits + self.misses
            return self.hits / tot if tot > 0 else 0.0


def _node_key(node: Any) -> str:
    if isinstance(node, Num):
        return f"N:{int(node.value)}" if node.is_int else f"N:{node.value:.8g}"
    if isinstance(node, Field):
        return f"F:{node.name}"
    if isinstance(node, UnaryOp):
        return f"U:{node.op}({_node_key(node.operand)})"
    if isinstance(node, BinOp):
        lk, rk = _node_key(node.left), _node_key(node.right)
        if node.op in ("+", "*"):
            lk, rk = sorted((lk, rk))
        return f"B:{node.op}({lk},{rk})"
    if isinstance(node, Ternary):
        return f"T:({_node_key(node.cond)}?{_node_key(node.true_expr)}:{_node_key(node.false_expr)})"
    if isinstance(node, Call):
        return f"C:{node.name}({','.join(_node_key(a) for a in node.args)})"
    return repr(node)


class DAGExecutor:
    """Evaluates compiled ASTs with shared subexpression caching across a batch of templates."""

    def __init__(
        self,
        fields: dict[str, np.ndarray],
        *,
        cache_max_bytes: int = int(1.5 * 1024**3),
        compat: bool = False,
    ):
        self.fields = fields
        self.compat = compat
        self.ops = OPS_COMPAT if compat else OPS_CLEAN
        self.cache = BoundedLRUCache(max_bytes=cache_max_bytes)

    def _eval_node(self, node: Any) -> Any:
        if isinstance(node, Num):
            return int(node.value) if node.is_int else float(node.value)
        if isinstance(node, Field):
            return self.fields[node.name]

        key = _node_key(node)
        cached = self.cache.get(key)
        if cached is not None:
            return cached

        if isinstance(node, UnaryOp):
            v = self._eval_node(node.operand)
            if node.op == "+":
                res = v
            elif node.op == "-":
                res = -v
            elif node.op == "!":
                res = (~np.asarray(v, dtype=bool)).astype(np.float32)
            else:
                raise ValueError(f"Unknown unary op: {node.op}")
        elif isinstance(node, BinOp):
            lv = self._eval_node(node.left)
            rv = self._eval_node(node.right)
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                if node.op == "+":
                    res = lv + rv
                elif node.op == "-":
                    res = lv - rv
                elif node.op == "*":
                    res = lv * rv
                elif node.op == "/":
                    res = np.where(np.abs(rv) > 1e-12, lv / rv, np.nan)
                elif node.op == "<":
                    res = (lv < rv).astype(np.float32)
                elif node.op == "<=":
                    res = (lv <= rv).astype(np.float32)
                elif node.op == ">":
                    res = (lv > rv).astype(np.float32)
                elif node.op == ">=":
                    res = (lv >= rv).astype(np.float32)
                elif node.op == "==":
                    res = (lv == rv).astype(np.float32)
                elif node.op == "!=":
                    res = (lv != rv).astype(np.float32)
                elif node.op in ("&&", "&"):
                    res = ((lv != 0) & (rv != 0)).astype(np.float32)
                elif node.op in ("||", "|"):
                    res = ((lv != 0) | (rv != 0)).astype(np.float32)
                else:
                    raise ValueError(f"Unknown binary op: {node.op}")
        elif isinstance(node, Ternary):
            cv = self._eval_node(node.cond)
            tv = self._eval_node(node.true_expr)
            fv = self._eval_node(node.false_expr)
            res = np.where(np.asarray(cv) != 0, tv, fv)
        elif isinstance(node, Call):
            fn = self.ops[node.name]
            args = [self._eval_node(a) for a in node.args]
            res = fn(*args)
        else:
            raise ValueError(f"Unsupported AST node: {type(node)}")

        if isinstance(res, np.ndarray):
            arr = np.asarray(res, dtype=np.float32)
            arr = np.where(np.isfinite(arr), arr, np.nan).astype(np.float32)
            self.cache.put(key, arr)
            return arr
        return res

    def evaluate(self, expr: str) -> tuple[np.ndarray, Any]:
        ce = compile_expr(expr)
        out = self._eval_node(ce.ast)
        if not isinstance(out, np.ndarray):
            ref = next(iter(self.fields.values()))
            out = np.full(ref.shape, float(out), dtype=np.float32)
        return out, ce

    def evaluate_batch(self, exprs: list[str]) -> dict[str, np.ndarray]:
        return {e: self.evaluate(e)[0] for e in exprs}


@dataclass
class PrecomputedContext:
    dates: pd.DatetimeIndex
    pool_mask: np.ndarray
    fwd_rets: dict[int, np.ndarray]        # h -> (T, N) float32 strictly T+1 -> T+1+h open
    fwd_ranks: dict[int, np.ndarray]       # h -> (T, N) float32 cross-sectional pct rank
    label_end_idx: dict[int, np.ndarray]   # h -> (T,) int32 maturity index
    regimes: dict[str, np.ndarray]         # regime_name -> (T,) bool strictly causal t-1
    sample_rows_d2: np.ndarray             # fixed sample row indices for D2 SimHash


def build_precomputed_context(
    dates: pd.DatetimeIndex,
    open_adj: np.ndarray,
    hs300_close: np.ndarray,
    pool_mask: np.ndarray,
    horizons: tuple[int, ...] = (1, 5, 10, 20, 60),
) -> PrecomputedContext:
    """Precompute multi-horizon open-to-open labels, ranks, maturity indices, and causal t-1 regimes."""
    T, N = open_adj.shape
    o64 = open_adj.astype(np.float64)
    fwd_rets: dict[int, np.ndarray] = {}
    fwd_ranks: dict[int, np.ndarray] = {}
    label_end_idx: dict[int, np.ndarray] = {}

    for h in horizons:
        r_mat = np.full((T, N), np.nan, dtype=np.float32)
        e_idx = np.full(T, -1, dtype=np.int32)
        if T > h + 1:
            p0 = o64[1 : T - h]
            p1 = o64[1 + h : T]
            with np.errstate(divide="ignore", invalid="ignore"):
                ret = np.where((p0 > 0) & np.isfinite(p0) & np.isfinite(p1), p1 / p0 - 1.0, np.nan)
            r_mat[: T - h - 1] = ret.astype(np.float32)
            e_idx[: T - h - 1] = np.arange(1 + h, T, dtype=np.int32)
        fwd_rets[h] = r_mat
        fwd_ranks[h] = cs_pct_rank(r_mat, pool_mask)
        label_end_idx[h] = e_idx

    # Strictly causal t-1 market regimes derived from HS300
    mkt = pd.Series(hs300_close, dtype=np.float64).ffill()
    mkt_ret = mkt.pct_change(fill_method=None)
    vol20 = mkt_ret.rolling(20, min_periods=10).std(ddof=1) * math.sqrt(252.0)
    vol_med = vol20.rolling(250, min_periods=60).median()
    peak120 = mkt.rolling(120, min_periods=40).max()
    dd120 = mkt / peak120 - 1.0
    ma60 = mkt.rolling(60, min_periods=30).mean()
    # Shift by 1 so regime at day t uses only information up to t-1 close
    high_vol = (vol20 > vol_med * 1.15).shift(1, fill_value=False).to_numpy(dtype=bool)
    drawdown = (dd120 < -0.10).shift(1, fill_value=False).to_numpy(dtype=bool)
    trend_up = ((mkt > ma60) & (dd120 >= -0.08)).shift(1, fill_value=False).to_numpy(dtype=bool)
    choppy = ((~trend_up) & (~drawdown)).astype(bool)

    regimes = {
        "high_vol": high_vol,
        "drawdown": drawdown,
        "trend_up": trend_up,
        "choppy": choppy,
    }
    step = max(1, T // 30)
    sample_rows = np.arange(min(250, T // 5), T, step, dtype=np.int32)[:24]
    return PrecomputedContext(
        dates=dates,
        pool_mask=pool_mask,
        fwd_rets=fwd_rets,
        fwd_ranks=fwd_ranks,
        label_end_idx=label_end_idx,
        regimes=regimes,
        sample_rows_d2=sample_rows,
    )

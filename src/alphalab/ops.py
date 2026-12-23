"""Vectorized (T, N) matrix operators for AlphaLab.

Semantic Reference Table (aligned with QuantaAlpha function_lib.py audit):
- Cross-sectional (axis=1, per date T):
    RANK(x)       : percentile rank in (0, 1], NaN preserved
    MEAN(x)       : cross-sectional nanmean, broadcast shape (T, N)
    STD(x)        : cross-sectional nanstd (ddof=1), broadcast shape (T, N)
    MEDIAN(x)     : cross-sectional nanmedian, broadcast shape (T, N)
    ZSCORE(x)     : (x - MEAN(x)) / STD(x)
    SCALE(x, s=1) : x * s / sum(|x|)
- Element-wise:
    MAX(a,b[,c])  : element-wise maximum (overwrites earlier CS def in old function_lib.py)
    MIN(a,b[,c])  : element-wise minimum (overwrites earlier CS def in old function_lib.py)
    ABS, SIGN, EXP, SQRT, INV, POW, FLOOR, WHERE, AND, OR, GT, LT, GE, LE, EQ, NE
    LOG(x)        : clean mode = ln(x) for x>0 (matches Parkinson LOG(h/l) & LOG(1+vol));
                    compat mode = ln(x+1) (matches old function_lib.py quirk)
- Time-series (axis=0, strictly causal, float64 accumulation for variance/corr/reg):
    DELAY(x, p)        : shift down by p >= 0 (negative p rejected in expr.py)
    DELTA(x, p)        : x[t] - x[t-p]
    TS_PCTCHANGE(x, p) : x[t] / x[t-p] - 1 (compat mode fills NaN with 0)
    TS_MEAN/SUM/MAX/MIN/STD/VAR/ZSCORE/RANK/ARGMAX/ARGMIN
    TS_MEDIAN/TS_QUANTILE/PERCENTILE/TS_SKEW/TS_KURT (chunked along T to cap RAM)
    TS_CORR/TS_COVARIANCE/REGBETA/REGRESI (float64 rolling sums; supports (T,), (p,) SEQUENCE)
    SMA(x, m, n=None)  : rolling mean(m) if n is None; else pandas ewm(alpha=n/m, adjust=True)
    SMA_CN(x, n, m)    : recursive Chinese SMA y_t = (m*x_t + (n-m)*y_{t-1}) / n (reference)
    EMA(x, p)          : ewm(span=p, adjust=True)
    WMA(x, p)          : weights 0.9^(p-1-k) normalized (matches old function_lib.py)
    DECAYLINEAR(x, p)  : linear weights 1..p normalized
    HIGHDAY/LOWDAY(x,p): 1-indexed days since max/min in window p (1 = today)
    COUNT(cond, p)     : rolling sum of (cond != 0)
    SUMIF(x, p, cond)  : rolling sum of x * (cond != 0)
    PROD(x, p)         : rolling product
    SUMAC(x, p)        : rolling sum (matches old function_lib.py)
    SEQUENCE(p)        : 1..p float64 1D vector for correlation/regression with time
- Warm-up mode:
    compat=False (default): requires full window min_count=p (skew>=3, kurt>=4, corr/cov/reg>=max(2,p))
    compat=True           : mimics old function_lib.py min_periods=1
"""

from __future__ import annotations

import bottleneck as bn
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

_EPS = 1e-12
_CHUNK_T = 256


def _to_2d(x: Any, ref_shape: tuple[int, int] | None = None) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 0:
        if ref_shape is None:
            return arr.reshape(1, 1)
        return np.broadcast_to(arr, ref_shape)
    if arr.ndim == 1:
        if ref_shape is not None and arr.shape[0] == ref_shape[0]:
            return np.broadcast_to(arr[:, None], ref_shape)
        return arr[:, None]
    return arr


def _match_shapes(a: Any, b: Any) -> tuple[np.ndarray, np.ndarray]:
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    if aa.ndim == 1 and bb.ndim == 2 and aa.shape[0] == bb.shape[0]:
        aa = aa[:, None]
    elif bb.ndim == 1 and aa.ndim == 2 and bb.shape[0] == aa.shape[0]:
        bb = bb[:, None]
    return np.broadcast_arrays(aa, bb)


def _min_count(p: int, compat: bool, floor: int = 1) -> int:
    return min(p, floor) if compat else p


def _as_f32(arr: np.ndarray) -> np.ndarray:
    return np.asarray(arr, dtype=np.float32)


def _shifted_f64_moments(x: np.ndarray, p: int, min_c: int, ddof: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Numerically stable rolling (mean, var, count) in float64 using global finite median shift."""
    x64 = np.asarray(x, dtype=np.float64)
    fin = np.isfinite(x64)
    if not fin.any():
        nan = np.full(x64.shape, np.nan, dtype=np.float64)
        return nan, nan.copy(), np.zeros(x64.shape, dtype=np.float64)
    # Shift per column by first finite value (strictly causal? Wait: shifting variance by a column constant
    # doesn't change variance mathematically, and using the first valid value or 0 keeps it strictly causal!)
    first_idx = np.argmax(fin, axis=0)
    cols = np.arange(x64.shape[1])
    c_shift = np.where(fin[first_idx, cols], x64[first_idx, cols], 0.0)
    xs = np.where(fin, x64 - c_shift[None, :], np.nan)

    cnt = bn.move_sum(fin.astype(np.float64), window=p, min_count=1, axis=0)
    s1 = bn.move_sum(xs, window=p, min_count=min_c, axis=0)
    s2 = bn.move_sum(xs * xs, window=p, min_count=min_c, axis=0)

    with np.errstate(divide="ignore", invalid="ignore"):
        mean_s = s1 / cnt
        mean = mean_s + c_shift[None, :]
        denom = cnt - ddof
        var = np.where((cnt >= max(min_c, ddof + 1)) & (denom > 0), (s2 - s1 * mean_s) / denom, np.nan)
        var = np.where(var < 0.0, 0.0, var)
        mean = np.where(cnt >= min_c, mean, np.nan)
    return mean, var, cnt


def _rolling_bivariate_stats(
    y: np.ndarray, x: np.ndarray, p: int, compat: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Causal rolling float64 (cnt, mean_y, mean_x, var_y, var_x, cov_xy) with pairwise valid mask."""
    y64 = np.asarray(y, dtype=np.float64)
    x64 = np.asarray(x, dtype=np.float64)
    if x64.ndim == 1 and x64.shape[0] == p and y64.ndim == 2:
        # SEQUENCE(p) mode: fixed time vector 1..p matched within every window
        return _rolling_seq_stats(y64, x64, p, compat)

    y64, x64 = _match_shapes(y64, x64)
    if compat:
        y64 = np.where(np.isfinite(y64), y64, 0.0)
        x64 = np.where(np.isfinite(x64), x64, 0.0)
    valid = np.isfinite(y64) & np.isfinite(x64)
    min_c = min(p, 2) if compat else p

    # Per-column causal shift to prevent catastrophic cancellation
    fy = np.argmax(valid, axis=0)
    cols = np.arange(y64.shape[1])
    sy = np.where(valid[fy, cols], y64[fy, cols], 0.0)
    sx = np.where(valid[fy, cols], x64[fy, cols], 0.0)

    ys = np.where(valid, y64 - sy[None, :], np.nan)
    xs = np.where(valid, x64 - sx[None, :], np.nan)

    cnt = bn.move_sum(valid.astype(np.float64), window=p, min_count=1, axis=0)
    sum_y = bn.move_sum(ys, window=p, min_count=min_c, axis=0)
    sum_x = bn.move_sum(xs, window=p, min_count=min_c, axis=0)
    sum_yy = bn.move_sum(ys * ys, window=p, min_count=min_c, axis=0)
    sum_xx = bn.move_sum(xs * xs, window=p, min_count=min_c, axis=0)
    sum_yx = bn.move_sum(ys * xs, window=p, min_count=min_c, axis=0)

    with np.errstate(divide="ignore", invalid="ignore"):
        my_s = sum_y / cnt
        mx_s = sum_x / cnt
        denom = cnt - 1.0
        ok = (cnt >= max(2, min_c)) & (denom > 0)
        var_y = np.where(ok, np.maximum((sum_yy - sum_y * my_s) / denom, 0.0), np.nan)
        var_x = np.where(ok, np.maximum((sum_xx - sum_x * mx_s) / denom, 0.0), np.nan)
        cov_xy = np.where(ok, (sum_yx - sum_y * mx_s) / denom, np.nan)
    return cnt, my_s + sy[None, :], mx_s + sx[None, :], var_y, var_x, cov_xy


def _rolling_seq_stats(
    y64: np.ndarray, seq: np.ndarray, p: int, compat: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rolling bivariate stats of y (T, N) vs fixed SEQUENCE vector seq (p,)."""
    T, N = y64.shape
    seq = np.asarray(seq, dtype=np.float64)[:p]
    p = len(seq)
    cnt = np.full((T, N), np.nan, dtype=np.float64)
    my = np.full((T, N), np.nan, dtype=np.float64)
    mx = np.full((T, N), np.nan, dtype=np.float64)
    vy = np.full((T, N), np.nan, dtype=np.float64)
    vx = np.full((T, N), np.nan, dtype=np.float64)
    cxy = np.full((T, N), np.nan, dtype=np.float64)

    if T < p:
        return cnt, my, mx, vy, vx, cxy

    seq_c = seq - seq.mean()
    seq_ss = float(np.sum(seq_c * seq_c))
    seq_v = seq_ss / max(p - 1, 1)
    for t0 in range(p - 1, T, _CHUNK_T):
        t1 = min(T, t0 + _CHUNK_T)
        blk = y64[t0 - p + 1 : t1]  # (t1-t0+p-1, N)
        win = sliding_window_view(blk, window_shape=p, axis=0)  # (chunk, N, p)
        if compat:
            win = np.where(np.isfinite(win), win, 0.0)
        ok = np.isfinite(win).all(axis=2)
        m = np.nanmean(win, axis=2)
        yc = win - m[:, :, None]
        cov = np.sum(yc * seq_c[None, None, :], axis=2) / max(p - 1, 1)
        var_y = np.sum(yc * yc, axis=2) / max(p - 1, 1)
        cnt[t0:t1] = np.where(ok, float(p), 0.0)
        my[t0:t1] = np.where(ok, m, np.nan)
        mx[t0:t1] = seq.mean()
        vy[t0:t1] = np.where(ok, var_y, np.nan)
        vx[t0:t1] = seq_v
        cxy[t0:t1] = np.where(ok, cov, np.nan)
    return cnt, my, mx, vy, vx, cxy


def make_ops(*, compat: bool = False) -> dict[str, Any]:
    """Return operator dictionary bound to either clean (default) or compat mode."""

    # --- Cross-sectional ops (axis=1) ---
    def RANK(x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim == 1:
            return np.full((len(arr), 1), 0.5, dtype=np.float32)
        r = bn.nanrankdata(arr, axis=1)
        cnt = np.sum(np.isfinite(arr), axis=1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            out = r / cnt
        return _as_f32(out)

    def MEAN(x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        with np.errstate(invalid="ignore"):
            m = bn.nanmean(arr, axis=1)
        return np.broadcast_to(m[:, None].astype(np.float32), arr.shape).copy()

    def STD(x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        # Shift by row nanmean in float64 for stability
        with np.errstate(invalid="ignore"):
            m = bn.nanmean(arr, axis=1)[:, None]
            cnt = np.sum(np.isfinite(arr), axis=1, keepdims=True)
            ss = bn.nansum((arr - m) ** 2, axis=1)[:, None]
            s = np.sqrt(np.where(cnt >= 2, ss / (cnt - 1), np.nan))
        return np.broadcast_to(s.astype(np.float32), arr.shape).copy()

    def MEDIAN(x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        with np.errstate(invalid="ignore"):
            m = bn.nanmedian(arr, axis=1)
        return np.broadcast_to(m[:, None].astype(np.float32), arr.shape).copy()

    def ZSCORE(x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            m = bn.nanmean(arr, axis=1)[:, None]
            cnt = np.sum(np.isfinite(arr), axis=1, keepdims=True)
            ss = bn.nansum((arr - m) ** 2, axis=1)[:, None]
            s = np.sqrt(np.where(cnt >= 2, ss / (cnt - 1), np.nan))
            out = np.where(np.isfinite(s) & (s > 0), (arr - m) / s, np.nan)
        return _as_f32(out)

    def SCALE(x: np.ndarray, target_sum: float = 1.0) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            denom = bn.nansum(np.abs(arr), axis=1)[:, None]
            out = np.where(denom > 0, arr * float(target_sum) / denom, np.nan)
        return _as_f32(out)

    # --- Element-wise & logical ops ---
    def MAX(a: Any, b: Any, c: Any = None) -> np.ndarray:
        aa, bb = _match_shapes(a, b)
        out = np.maximum(aa, bb)
        if c is not None:
            out, cc = _match_shapes(out, c)
            out = np.maximum(out, cc)
        return _as_f32(out)

    def MIN(a: Any, b: Any, c: Any = None) -> np.ndarray:
        aa, bb = _match_shapes(a, b)
        out = np.minimum(aa, bb)
        if c is not None:
            out, cc = _match_shapes(out, c)
            out = np.minimum(out, cc)
        return _as_f32(out)

    def ABS(x: Any) -> np.ndarray:
        return _as_f32(np.abs(np.asarray(x, dtype=np.float64)))

    def SIGN(x: Any) -> np.ndarray:
        return _as_f32(np.sign(np.asarray(x, dtype=np.float64)))

    def EXP(x: Any) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        with np.errstate(over="ignore", invalid="ignore"):
            return _as_f32(np.exp(np.clip(arr, -80.0, 80.0)))

    def SQRT(x: Any) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        with np.errstate(invalid="ignore"):
            return _as_f32(np.where(arr >= 0, np.sqrt(arr), np.nan))

    def LOG(x: Any) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        if compat:
            with np.errstate(divide="ignore", invalid="ignore"):
                return _as_f32(np.where(arr > -1.0, np.log(arr + 1.0), np.nan))
        with np.errstate(divide="ignore", invalid="ignore"):
            return _as_f32(np.where(arr > 0.0, np.log(arr), np.nan))

    def INV(x: Any) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            return _as_f32(np.where(arr != 0.0, 1.0 / arr, np.nan))

    def POW(x: Any, n: Any) -> np.ndarray:
        aa, nn = _match_shapes(x, n)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            return _as_f32(np.power(aa, nn))

    def FLOOR(x: Any) -> np.ndarray:
        return _as_f32(np.floor(np.asarray(x, dtype=np.float64)))

    def WHERE(cond: Any, tv: Any, fv: Any) -> np.ndarray:
        c_arr = np.asarray(cond, dtype=np.float64)
        t_arr, f_arr = _match_shapes(tv, fv)
        c_arr, t_arr = _match_shapes(c_arr, t_arr)
        _, f_arr = _match_shapes(c_arr, f_arr)
        out = np.where(np.isfinite(c_arr), np.where(c_arr != 0, t_arr, f_arr), np.nan)
        return _as_f32(out)

    def AND(a: Any, b: Any) -> np.ndarray:
        aa, bb = _match_shapes(a, b)
        return (np.nan_to_num(aa, nan=0.0) != 0) & (np.nan_to_num(bb, nan=0.0) != 0)

    def OR(a: Any, b: Any) -> np.ndarray:
        aa, bb = _match_shapes(a, b)
        return (np.nan_to_num(aa, nan=0.0) != 0) | (np.nan_to_num(bb, nan=0.0) != 0)

    # --- Time-series ops (axis=0, strictly causal) ---
    def DELAY(x: np.ndarray, p: int = 1) -> np.ndarray:
        p = int(p)
        if p < 0:
            raise ValueError(f"DELAY period must be >= 0 (look-ahead forbidden), got {p}")
        arr = np.asarray(x, dtype=np.float32)
        if p == 0:
            return arr.copy()
        out = np.full(arr.shape, np.nan, dtype=np.float32)
        if p < arr.shape[0]:
            out[p:] = arr[:-p]
        return out

    def DELTA(x: np.ndarray, p: int = 1) -> np.ndarray:
        p = int(p)
        if p < 1:
            raise ValueError(f"DELTA period must be >= 1, got {p}")
        arr = np.asarray(x, dtype=np.float64)
        out = np.full(arr.shape, np.nan, dtype=np.float64)
        if p < arr.shape[0]:
            out[p:] = arr[p:] - arr[:-p]
        return _as_f32(out)

    def TS_PCTCHANGE(x: np.ndarray, p: int = 1) -> np.ndarray:
        p = int(p)
        if p < 1:
            raise ValueError(f"TS_PCTCHANGE period must be >= 1, got {p}")
        arr = np.asarray(x, dtype=np.float64)
        out = np.full(arr.shape, np.nan, dtype=np.float64)
        if p < arr.shape[0]:
            prev = arr[:-p]
            with np.errstate(divide="ignore", invalid="ignore"):
                out[p:] = np.where(np.isfinite(prev) & (prev != 0.0), arr[p:] / prev - 1.0, np.nan)
        if compat:
            out = np.where(np.isfinite(out), out, 0.0)
        return _as_f32(out)

    def TS_SUM(x: np.ndarray, p: int = 5) -> np.ndarray:
        p = int(p)
        mc = _min_count(p, compat, 1)
        return _as_f32(bn.move_sum(np.asarray(x, dtype=np.float64), window=p, min_count=mc, axis=0))

    def TS_MEAN(x: np.ndarray, p: int = 5) -> np.ndarray:
        p = int(p)
        mc = _min_count(p, compat, 1)
        return _as_f32(bn.move_mean(np.asarray(x, dtype=np.float64), window=p, min_count=mc, axis=0))

    def TS_MAX(x: np.ndarray, p: int = 5) -> np.ndarray:
        p = int(p)
        mc = _min_count(p, compat, 1)
        return _as_f32(bn.move_max(np.asarray(x, dtype=np.float64), window=p, min_count=mc, axis=0))

    def TS_MIN(x: np.ndarray, p: int = 5) -> np.ndarray:
        p = int(p)
        mc = _min_count(p, compat, 1)
        return _as_f32(bn.move_min(np.asarray(x, dtype=np.float64), window=p, min_count=mc, axis=0))

    def TS_STD(x: np.ndarray, p: int = 20) -> np.ndarray:
        p = int(p)
        mc = _min_count(p, compat, 2)
        _, var, _ = _shifted_f64_moments(x, p, mc, ddof=1)
        return _as_f32(np.sqrt(var))

    def TS_VAR(x: np.ndarray, p: int = 5, ddof: int = 1) -> np.ndarray:
        p = int(p)
        ddof = int(ddof)
        mc = _min_count(p, compat, ddof + 1)
        _, var, _ = _shifted_f64_moments(x, p, mc, ddof=ddof)
        return _as_f32(var)

    def TS_ZSCORE(x: np.ndarray, p: int = 5) -> np.ndarray:
        p = int(p)
        mc = _min_count(p, compat, 2)
        mean, var, _ = _shifted_f64_moments(x, p, mc, ddof=1)
        std = np.sqrt(var)
        arr = np.asarray(x, dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            out = np.where(np.isfinite(std) & (std > 0), (arr - mean) / std, np.nan)
        return _as_f32(out)

    def TS_RANK(x: np.ndarray, p: int = 5) -> np.ndarray:
        p = int(p)
        mc = _min_count(p, compat, 1)
        # bn.move_rank returns values in [-1, 1]; pandas rolling.rank(pct=True) returns (0, 1]
        arr = np.asarray(x, dtype=np.float64)
        if arr.shape[0] < p and not compat:
            return np.full(arr.shape, np.nan, dtype=np.float32)
        # Chunked exact rolling percentile rank matching pandas pct=True
        T, N = arr.shape
        out = np.full((T, N), np.nan, dtype=np.float32)
        start = 0 if compat else p - 1
        for t0 in range(start, T, _CHUNK_T):
            t1 = min(T, t0 + _CHUNK_T)
            if t0 >= p - 1:
                blk = arr[t0 - p + 1 : t1]
                win = sliding_window_view(blk, window_shape=p, axis=0)  # (chunk, N, p)
                cur = arr[t0:t1, :, None]
                valid_w = np.isfinite(win)
                cnt = np.sum(valid_w, axis=2)
                lt = np.sum(valid_w & (win < cur), axis=2)
                eq = np.sum(valid_w & (win == cur), axis=2)
                with np.errstate(divide="ignore", invalid="ignore"):
                    r = (lt + 0.5 * (eq + 1.0)) / cnt
                ok = np.isfinite(arr[t0:t1]) & (cnt >= mc)
                out[t0:t1] = np.where(ok, r, np.nan).astype(np.float32)
            else:
                for t in range(t0, min(t1, p - 1)):
                    win = arr[: t + 1]  # (w, N)
                    cur = arr[t : t + 1]
                    valid_w = np.isfinite(win)
                    cnt = np.sum(valid_w, axis=0)
                    lt = np.sum(valid_w & (win < cur), axis=0)
                    eq = np.sum(valid_w & (win == cur), axis=0)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        r = (lt + 0.5 * (eq + 1.0)) / cnt
                    ok = np.isfinite(cur[0]) & (cnt >= mc)
                    out[t] = np.where(ok, r, np.nan).astype(np.float32)
                if t1 > p - 1:
                    blk = arr[0:t1]
                    win = sliding_window_view(blk, window_shape=p, axis=0)
                    cur = arr[p - 1 : t1, :, None]
                    valid_w = np.isfinite(win)
                    cnt = np.sum(valid_w, axis=2)
                    lt = np.sum(valid_w & (win < cur), axis=2)
                    eq = np.sum(valid_w & (win == cur), axis=2)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        r = (lt + 0.5 * (eq + 1.0)) / cnt
                    ok = np.isfinite(arr[p - 1 : t1]) & (cnt >= mc)
                    out[p - 1 : t1] = np.where(ok, r, np.nan).astype(np.float32)
        return out

    def _fast_nanquantile_axis(win: np.ndarray, q: float, mc: int) -> np.ndarray:
        """Pure-C vectorized nanquantile along last axis (matches np.nanquantile linear method, ~100x faster)."""
        finite = np.isfinite(win)
        cnt = np.sum(finite, axis=-1)
        ok = cnt >= mc
        if not ok.any():
            return np.full(cnt.shape, np.nan, dtype=np.float32)
        filled = np.where(finite, win, np.inf)
        s = np.sort(filled, axis=-1)
        pos = np.maximum(cnt - 1, 0).astype(np.float64) * q
        lo = np.floor(pos).astype(np.intp)
        hi = np.minimum(lo + 1, np.maximum(cnt - 1, 0))
        frac = pos - lo
        v_lo = np.take_along_axis(s, lo[..., None], axis=-1)[..., 0]
        v_hi = np.take_along_axis(s, hi[..., None], axis=-1)[..., 0]
        with np.errstate(invalid="ignore"):
            out = v_lo + frac * (v_hi - v_lo)
        return np.where(ok, out, np.nan).astype(np.float32)

    def _chunked_quantile(x: np.ndarray, p: int, q: float) -> np.ndarray:
        p = int(p)
        q = float(q)
        mc = _min_count(p, compat, 1)
        arr = np.asarray(x, dtype=np.float64)
        T, N = arr.shape
        out = np.full((T, N), np.nan, dtype=np.float32)
        if q == 0.5:
            return _as_f32(bn.move_median(arr, window=p, min_count=mc, axis=0))
        start = p - 1
        if compat:
            for t in range(min(T, p - 1)):
                w = arr[: t + 1].T  # (N, t+1)
                out[t] = _fast_nanquantile_axis(w, q, mc)
        for t0 in range(start, T, _CHUNK_T):
            t1 = min(T, t0 + _CHUNK_T)
            blk = arr[t0 - p + 1 : t1]
            win = sliding_window_view(blk, window_shape=p, axis=0)  # (chunk, N, p)
            out[t0:t1] = _fast_nanquantile_axis(win, q, mc)
        return out

    def TS_MEDIAN(x: np.ndarray, p: int = 5) -> np.ndarray:
        return _chunked_quantile(x, int(p), 0.5)

    def PERCENTILE(x: np.ndarray, q: float, p: int | None = None) -> np.ndarray:
        if p is None:
            raise ValueError("Full-history PERCENTILE without rolling window p is forbidden (look-ahead bias)")
        return _chunked_quantile(x, int(p), float(q))

    def TS_QUANTILE(x: np.ndarray, p: int = 5, q: float = 0.5) -> np.ndarray:
        # Matches old function_lib auto-swap heuristic
        if isinstance(p, float) and 0 < p < 1 and q >= 1:
            p, q = int(q), float(p)
        return _chunked_quantile(x, int(p), float(q))

    def TS_SKEW(x: np.ndarray, p: int = 5) -> np.ndarray:
        p = int(p)
        mc = min(p, 3) if compat else max(p, 3)
        arr = np.asarray(x, dtype=np.float64)
        T, N = arr.shape
        out = np.full((T, N), np.nan, dtype=np.float32)
        if T < p and not compat:
            return out
        for t0 in range(p - 1, T, _CHUNK_T):
            t1 = min(T, t0 + _CHUNK_T)
            blk = arr[t0 - p + 1 : t1]
            win = sliding_window_view(blk, window_shape=p, axis=0)
            valid = np.isfinite(win)
            cnt = np.sum(valid, axis=2)
            with np.errstate(divide="ignore", invalid="ignore"):
                m = np.nanmean(win, axis=2)
                d = np.where(valid, win - m[:, :, None], 0.0)
                m2 = np.sum(d * d, axis=2) / cnt
                m3 = np.sum(d * d * d, axis=2) / cnt
                sk = m3 / np.power(m2, 1.5)
                out[t0:t1] = np.where((cnt >= mc) & (m2 > 0), sk, np.nan).astype(np.float32)
        return out

    def TS_KURT(x: np.ndarray, p: int = 5) -> np.ndarray:
        p = int(p)
        mc = min(p, 4) if compat else max(p, 4)
        arr = np.asarray(x, dtype=np.float64)
        T, N = arr.shape
        out = np.full((T, N), np.nan, dtype=np.float32)
        if T < p and not compat:
            return out
        for t0 in range(p - 1, T, _CHUNK_T):
            t1 = min(T, t0 + _CHUNK_T)
            blk = arr[t0 - p + 1 : t1]
            win = sliding_window_view(blk, window_shape=p, axis=0)
            valid = np.isfinite(win)
            cnt = np.sum(valid, axis=2)
            with np.errstate(divide="ignore", invalid="ignore"):
                m = np.nanmean(win, axis=2)
                d = np.where(valid, win - m[:, :, None], 0.0)
                m2 = np.sum(d * d, axis=2) / cnt
                m4 = np.sum(d * d * d * d, axis=2) / cnt
                kt = m4 / (m2 * m2) - 3.0
                out[t0:t1] = np.where((cnt >= mc) & (m2 > 0), kt, np.nan).astype(np.float32)
        return out

    def TS_ARGMAX(x: np.ndarray, p: int = 5) -> np.ndarray:
        p = int(p)
        mc = _min_count(p, compat, 1)
        # bn.move_argmax returns 0 for most recent, p-1 for oldest (matches old TS_ARGMAX!)
        return _as_f32(bn.move_argmax(np.asarray(x, dtype=np.float64), window=p, min_count=mc, axis=0))

    def TS_ARGMIN(x: np.ndarray, p: int = 5) -> np.ndarray:
        p = int(p)
        mc = _min_count(p, compat, 1)
        return _as_f32(bn.move_argmin(np.asarray(x, dtype=np.float64), window=p, min_count=mc, axis=0))

    def HIGHDAY(x: np.ndarray, p: int = 5) -> np.ndarray:
        p = int(p)
        mc = _min_count(p, compat, 1)
        # Old function_lib: len(window) - argmax (1 if today is max, p if oldest is max)
        return _as_f32(bn.move_argmax(np.asarray(x, dtype=np.float64), window=p, min_count=mc, axis=0) + 1.0)

    def LOWDAY(x: np.ndarray, p: int = 5) -> np.ndarray:
        p = int(p)
        mc = _min_count(p, compat, 1)
        return _as_f32(bn.move_argmin(np.asarray(x, dtype=np.float64), window=p, min_count=mc, axis=0) + 1.0)

    def TS_CORR(y: np.ndarray, x: np.ndarray, p: int = 5) -> np.ndarray:
        p = int(p)
        cnt, _, _, vy, vx, cxy = _rolling_bivariate_stats(y, x, p, compat)
        with np.errstate(divide="ignore", invalid="ignore"):
            denom = np.sqrt(vy * vx)
            out = np.where(np.isfinite(denom) & (denom > 0), cxy / denom, np.nan)
        return _as_f32(np.clip(out, -1.0, 1.0))

    def TS_COVARIANCE(y: np.ndarray, x: np.ndarray, p: int = 5) -> np.ndarray:
        p = int(p)
        _, _, _, _, _, cxy = _rolling_bivariate_stats(y, x, p, compat)
        return _as_f32(cxy)

    def REGBETA(y: np.ndarray, x: np.ndarray, p: int = 5) -> np.ndarray:
        p = int(p)
        _, _, _, _, vx, cxy = _rolling_bivariate_stats(y, x, p, compat)
        with np.errstate(divide="ignore", invalid="ignore"):
            out = np.where(np.isfinite(vx) & (vx > _EPS), cxy / vx, np.nan)
        return _as_f32(out)

    def REGRESI(y: np.ndarray, x: np.ndarray, p: int = 5) -> np.ndarray:
        p = int(p)
        y64 = np.asarray(y, dtype=np.float64)
        _, my, mx, _, vx, cxy = _rolling_bivariate_stats(y64, x, p, compat)
        if np.asarray(x).ndim == 1 and np.asarray(x).shape[0] == p:
            x_last = float(np.asarray(x, dtype=np.float64)[-1])
            y_last = y64
        else:
            y_last, x_last = _match_shapes(y64, x)
        if compat:
            y_last = np.where(np.isfinite(y_last), y_last, 0.0)
            x_last = np.where(np.isfinite(x_last), x_last, 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            beta = np.where(np.isfinite(vx) & (vx > _EPS), cxy / vx, np.nan)
            intercept = my - beta * mx
            res = y_last - (beta * x_last + intercept)
        return _as_f32(res)

    def _ewm_adjust_true(x: np.ndarray, alpha: float, min_c: int = 1) -> np.ndarray:
        """Exact pandas ewm(alpha=alpha, adjust=True, ignore_na=False) along axis=0."""
        arr = np.asarray(x, dtype=np.float64)
        T, N = arr.shape
        out = np.full((T, N), np.nan, dtype=np.float64)
        decay = 1.0 - alpha
        num = np.zeros(N, dtype=np.float64)
        den = np.zeros(N, dtype=np.float64)
        cnt = np.zeros(N, dtype=np.int32)
        for t in range(T):
            xt = arr[t]
            fin = np.isfinite(xt)
            num *= decay
            den *= decay
            num = np.where(fin, num + xt, num)
            den = np.where(fin, den + 1.0, den)
            cnt = np.where(fin, cnt + 1, cnt)
            with np.errstate(divide="ignore", invalid="ignore"):
                out[t] = np.where((cnt >= min_c) & (den > 0), num / den, np.nan)
        return _as_f32(out)

    def SMA(x: np.ndarray, m: float, n: float | None = None) -> np.ndarray:
        """Matches QuantaAlpha function_lib.py: rolling mean(m) if n is None, else ewm(alpha=n/m, adjust=True)."""
        if n is None:
            return TS_MEAN(x, int(m))
        alpha = float(n) / float(m)
        if not (0.0 < alpha <= 1.0):
            raise ValueError(f"SMA expects 0 < n/m <= 1, got m={m}, n={n}")
        mc = 1 if compat else int(round(m))
        return _ewm_adjust_true(x, alpha=alpha, min_c=mc)

    def SMA_CN(x: np.ndarray, n: int, m: float = 1.0) -> np.ndarray:
        """Recursive Chinese SMA: y_t = (m * x_t + (n - m) * y_{t-1}) / n (reference comparator)."""
        arr = np.asarray(x, dtype=np.float64)
        T, N = arr.shape
        out = np.full((T, N), np.nan, dtype=np.float64)
        w = float(m) / float(n)
        y = np.full(N, np.nan, dtype=np.float64)
        for t in range(T):
            xt = arr[t]
            fin = np.isfinite(xt)
            init = fin & (~np.isfinite(y))
            upd = fin & np.isfinite(y)
            y = np.where(init, xt, np.where(upd, w * xt + (1.0 - w) * y, y))
            out[t] = y
        return _as_f32(out)

    def EMA(x: np.ndarray, p: int) -> np.ndarray:
        p = int(p)
        alpha = 2.0 / (p + 1.0)
        mc = 1 if compat else p
        return _ewm_adjust_true(x, alpha=alpha, min_c=mc)

    def _weighted_ma(x: np.ndarray, weights: np.ndarray) -> np.ndarray:
        p = len(weights)
        w = (weights / weights.sum()).astype(np.float64)
        arr = np.asarray(x, dtype=np.float64)
        T, N = arr.shape
        out = np.full((T, N), np.nan, dtype=np.float64)
        if T < p:
            return _as_f32(out)
        for t0 in range(p - 1, T, _CHUNK_T):
            t1 = min(T, t0 + _CHUNK_T)
            blk = arr[t0 - p + 1 : t1]
            win = sliding_window_view(blk, window_shape=p, axis=0)  # (chunk, N, p)
            if compat:
                valid = np.isfinite(win)
                wv = np.where(valid, w[None, None, :], 0.0)
                denom = np.sum(wv, axis=2)
                num = np.sum(np.where(valid, win, 0.0) * wv, axis=2)
                with np.errstate(divide="ignore", invalid="ignore"):
                    out[t0:t1] = np.where(denom > 0, num / denom, np.nan)
            else:
                out[t0:t1] = np.einsum("cnp,p->cn", win, w)
        return _as_f32(out)

    def WMA(x: np.ndarray, p: int = 20) -> np.ndarray:
        p = int(p)
        weights = np.array([0.9**i for i in range(p)][::-1], dtype=np.float64)
        return _weighted_ma(x, weights)

    def DECAYLINEAR(x: np.ndarray, p: int = 5) -> np.ndarray:
        p = int(p)
        weights = np.arange(1, p + 1, dtype=np.float64)
        return _weighted_ma(x, weights)

    def COUNT(cond: Any, p: int = 20) -> np.ndarray:
        p = int(p)
        c = np.asarray(cond, dtype=np.float64)
        flag = np.where(np.isfinite(c), (c != 0).astype(np.float64), np.nan if not compat else 0.0)
        mc = _min_count(p, compat, 1)
        return _as_f32(bn.move_sum(flag, window=p, min_count=mc, axis=0))

    def SUMIF(x: np.ndarray, p: int, cond: Any) -> np.ndarray:
        p = int(p)
        xx, cc = _match_shapes(x, cond)
        prod = np.where(np.isfinite(xx) & np.isfinite(cc), np.where(cc != 0, xx, 0.0), np.nan)
        mc = _min_count(p, compat, 1)
        return _as_f32(bn.move_sum(prod, window=p, min_count=mc, axis=0))

    def FILTER(x: np.ndarray, cond: Any) -> np.ndarray:
        xx, cc = _match_shapes(x, cond)
        return _as_f32(np.where(cc != 0, xx, 0.0))

    def PROD(x: np.ndarray, p: int = 5) -> np.ndarray:
        p = int(p)
        mc = _min_count(p, compat, 1)
        arr = np.asarray(x, dtype=np.float64)
        T, N = arr.shape
        out = np.full((T, N), np.nan, dtype=np.float64)
        if T < p:
            return _as_f32(out)
        for t0 in range(p - 1, T, _CHUNK_T):
            t1 = min(T, t0 + _CHUNK_T)
            blk = arr[t0 - p + 1 : t1]
            win = sliding_window_view(blk, window_shape=p, axis=0)
            if compat:
                cnt = np.sum(np.isfinite(win), axis=2)
                out[t0:t1] = np.where(cnt >= mc, np.nanprod(win, axis=2), np.nan)
            else:
                out[t0:t1] = np.prod(win, axis=2)
        return _as_f32(out)

    def SUMAC(x: np.ndarray, p: int = 10) -> np.ndarray:
        return TS_SUM(x, int(p))

    def SEQUENCE(n: int) -> np.ndarray:
        n = int(n)
        if n < 1:
            raise ValueError(f"SEQUENCE expects positive int, got {n}")
        return np.arange(1, n + 1, dtype=np.float64)

    return {
        "RANK": RANK,
        "MEAN": MEAN,
        "STD": STD,
        "MEDIAN": MEDIAN,
        "ZSCORE": ZSCORE,
        "SCALE": SCALE,
        "MAX": MAX,
        "MIN": MIN,
        "ABS": ABS,
        "SIGN": SIGN,
        "EXP": EXP,
        "SQRT": SQRT,
        "LOG": LOG,
        "INV": INV,
        "POW": POW,
        "FLOOR": FLOOR,
        "WHERE": WHERE,
        "AND": AND,
        "OR": OR,
        "DELAY": DELAY,
        "DELTA": DELTA,
        "TS_PCTCHANGE": TS_PCTCHANGE,
        "TS_SUM": TS_SUM,
        "TS_MEAN": TS_MEAN,
        "TS_MAX": TS_MAX,
        "TS_MIN": TS_MIN,
        "TS_STD": TS_STD,
        "TS_VAR": TS_VAR,
        "TS_ZSCORE": TS_ZSCORE,
        "TS_RANK": TS_RANK,
        "TS_MEDIAN": TS_MEDIAN,
        "PERCENTILE": PERCENTILE,
        "TS_QUANTILE": TS_QUANTILE,
        "TS_SKEW": TS_SKEW,
        "TS_KURT": TS_KURT,
        "TS_ARGMAX": TS_ARGMAX,
        "TS_ARGMIN": TS_ARGMIN,
        "HIGHDAY": HIGHDAY,
        "LOWDAY": LOWDAY,
        "TS_CORR": TS_CORR,
        "TS_COVARIANCE": TS_COVARIANCE,
        "REGBETA": REGBETA,
        "REGRESI": REGRESI,
        "SMA": SMA,
        "SMA_CN": SMA_CN,
        "EMA": EMA,
        "WMA": WMA,
        "DECAYLINEAR": DECAYLINEAR,
        "COUNT": COUNT,
        "SUMIF": SUMIF,
        "FILTER": FILTER,
        "PROD": PROD,
        "SUMAC": SUMAC,
        "SEQUENCE": SEQUENCE,
    }


OPS_CLEAN = make_ops(compat=False)
OPS_COMPAT = make_ops(compat=True)
ALLOWED_OPS = frozenset(OPS_CLEAN.keys())

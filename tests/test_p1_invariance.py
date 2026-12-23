"""P1 invariance, regime cost schedule, operator differential tests, and 213-expr smoke test."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from alphalab.config import load_costs_config, load_research_config
from alphalab.expr import compile_expr, evaluate_expr
from alphalab.ops import OPS_CLEAN, OPS_COMPAT
from alphalab.portfolio import CostSchedule


def _synth_data(T: int = 100, N: int = 12, seed: int = 7) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0003, 0.02, (T, N)).astype(np.float32)
    close = (15.0 * np.cumprod(1.0 + rets, axis=0)).astype(np.float32)
    op = (close * (1.0 + rng.normal(0, 0.004, (T, N)))).astype(np.float32)
    hi = (np.maximum(op, close) * (1.0 + np.abs(rng.normal(0, 0.01, (T, N))))).astype(np.float32)
    lo = (np.minimum(op, close) * (1.0 - np.abs(rng.normal(0, 0.01, (T, N))))).astype(np.float32)
    vol = rng.uniform(1e4, 5e5, (T, N)).astype(np.float32)
    amt = vol * close * 0.1
    vwap = (hi + lo + close) / 3.0
    ret = np.full((T, N), np.nan, dtype=np.float32)
    ret[1:] = close[1:] / close[:-1] - 1.0
    return {
        "$open": op,
        "$high": hi,
        "$low": lo,
        "$close": close,
        "$vwap": vwap,
        "$volume": vol,
        "$amount": amt,
        "$return": ret,
    }


def test_p1_stock_permutation_and_independence():
    data = _synth_data(80, 10, seed=11)
    perm = np.array([7, 2, 9, 0, 4, 8, 1, 5, 3, 6])
    data_perm = {k: v[:, perm].copy() for k, v in data.items()}
    for ex in ["RANK(-TS_SUM($return, 5))", "ZSCORE(TS_CORR($close, $volume, 10))", "REGBETA($return, DELTA($volume, 1), 10)"]:
        r1 = evaluate_expr(ex, data)
        r2 = evaluate_expr(ex, data_perm)
        np.testing.assert_allclose(r1[:, perm], r2, rtol=1e-5, atol=1e-6, equal_nan=True)

    # Modifying stock 1 must not affect stock 0 for pure time-series expr
    data_b = {k: v.copy() for k, v in data.items()}
    for k in data_b:
        data_b[k][:, 1] *= 100.0
    ts1 = evaluate_expr("TS_ZSCORE($close / $open - 1, 10)", data)
    ts2 = evaluate_expr("TS_ZSCORE($close / $open - 1, 10)", data_b)
    np.testing.assert_array_equal(ts1[:, 0], ts2[:, 0])


def test_p1_regime_cost_schedule():
    cfg = load_costs_config()
    cs = CostSchedule.from_config(cfg, slippage_bps=5.0)
    n = 1_000_000.0
    # Before 2022-04-29: transfer=0.00002, stamp=0.001
    sell_old = cs.sell_cost(n, 20220428)
    assert abs(sell_old - (250 + 1000 + 20 + 500)) < 1e-6
    # Between 2022-04-29 and 2023-08-27: transfer=0.00001, stamp=0.001
    sell_mid = cs.sell_cost(n, 20230827)
    assert abs(sell_mid - (250 + 1000 + 10 + 500)) < 1e-6
    # On/after 2023-08-28: transfer=0.00001, stamp=0.0005
    sell_new = cs.sell_cost(n, 20230828)
    assert abs(sell_new - (250 + 500 + 10 + 500)) < 1e-6
    # Round-trip new rate at 5bp slippage/side: ~20.2bp
    rt_bps = (cs.buy_cost(n, 20240102) + cs.sell_cost(n, 20240102)) / n * 10000.0
    assert abs(rt_bps - 20.2) < 1e-6


def test_p1_operator_semantics_diff():
    rng = np.random.default_rng(0)
    x = rng.normal(0.0, 1.0, (40, 5)).astype(np.float32)
    y = rng.normal(0.0, 1.0, (40, 5)).astype(np.float32)

    # LOG clean vs compat (old function_lib quirk: log(x+1))
    pos = np.abs(x) + 0.5
    np.testing.assert_allclose(OPS_CLEAN["LOG"](pos), np.log(pos), rtol=1e-5)
    np.testing.assert_allclose(OPS_COMPAT["LOG"](pos), np.log(pos + 1.0), rtol=1e-5)

    # HIGHDAY: 1 if today is max, p if oldest is max
    seq = np.array([[1.0], [3.0], [2.0], [5.0], [4.0]], dtype=np.float32)
    hd = OPS_CLEAN["HIGHDAY"](seq, 3)
    assert hd[2, 0] == 2.0  # window [1,3,2], max=3 was 1 day ago => 2
    assert hd[3, 0] == 1.0  # window [3,2,5], max=5 today => 1
    assert hd[4, 0] == 2.0  # window [2,5,4], max=5 was 1 day ago => 2

    # SMA(x, m, n): ewm(alpha=n/m, adjust=True) matches explicit formula
    s_comp = OPS_COMPAT["SMA"](x, 3, 1)
    # Check manual ewm for col 0 at t=5
    alpha = 1.0 / 3.0
    w = np.array([(1 - alpha) ** (5 - k) for k in range(6)])
    exp_val = float(np.sum(w * x[:6, 0]) / np.sum(w))
    np.testing.assert_allclose(s_comp[5, 0], exp_val, rtol=1e-5)

    # TS_CORR & REGBETA exactness vs numpy
    c = OPS_CLEAN["TS_CORR"](y, x, 10)
    b = OPS_CLEAN["REGBETA"](y, x, 10)
    r = OPS_CLEAN["REGRESI"](y, x, 10)
    yw, xw = y[20:30, 0].astype(np.float64), x[20:30, 0].astype(np.float64)
    np.testing.assert_allclose(c[29, 0], np.corrcoef(yw, xw)[0, 1], rtol=1e-5)
    slope, intercept = np.polyfit(xw, yw, 1)
    np.testing.assert_allclose(b[29, 0], slope, rtol=1e-5)
    np.testing.assert_allclose(r[29, 0], yw[-1] - (slope * xw[-1] + intercept), rtol=1e-5)

    # SEQUENCE(5) regression slope matches linear trend exactly
    t_series = np.arange(1, 21, dtype=np.float32)[:, None] * 2.5 + 3.0
    seq5 = OPS_CLEAN["SEQUENCE"](5)
    assert np.allclose(OPS_CLEAN["REGBETA"](t_series, seq5, 5)[4:], 2.5, rtol=1e-5)

    # TS_QUANTILE vectorized nanquantile matches np.nanquantile exactly with NaNs
    xn = x.copy()
    xn[3:6, 0] = np.nan
    xn[15, 2] = np.nan
    got_q = OPS_CLEAN["TS_QUANTILE"](xn, 10, 0.9)
    exp_q = np.full_like(got_q, np.nan)
    for t in range(9, xn.shape[0]):
        w = xn[t - 9 : t + 1]
        for j in range(xn.shape[1]):
            if np.isfinite(w[:, j]).all():
                exp_q[t, j] = np.quantile(w[:, j], 0.9)
    np.testing.assert_allclose(got_q, exp_q, rtol=1e-5, atol=1e-6, equal_nan=True)
    got_qc = OPS_COMPAT["TS_QUANTILE"](xn, 10, 0.9)
    for t in range(xn.shape[0]):
        w = xn[max(0, t - 9) : t + 1]
        for j in range(xn.shape[1]):
            fin = w[np.isfinite(w[:, j]), j]
            if fin.size:
                np.testing.assert_allclose(got_qc[t, j], np.quantile(fin, 0.9), rtol=1e-5, atol=1e-6)
            else:
                assert np.isnan(got_qc[t, j])


def test_p1_all_213_imported_factors_execute_cleanly():
    cfg = load_research_config()
    fpath = Path(cfg["paths"]["factors_dir"]) / "imported" / "quantaalpha_219.json"
    if not fpath.exists():
        pytest.skip("quantaalpha_219.json not imported yet")
    payload = json.loads(fpath.read_text(encoding="utf-8"))
    ok = [r for r in payload["factors"] if r["status"] == "ok"]
    data = _synth_data(T=100, N=12, seed=99)
    failures = []
    for r in ok:
        try:
            ce = compile_expr(r["expr"])
            out = evaluate_expr(ce, data, compat=False)
            assert out.shape == (100, 12)
        except Exception as e:
            failures.append((r["id"], r["name"], str(e), r["expr"]))
    assert not failures, f"Failed expressions ({len(failures)}): {failures[:5]}"

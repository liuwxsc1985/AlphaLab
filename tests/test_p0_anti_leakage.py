"""P0 anti-leakage, execution, and statistical sanity tests (照妖镜)."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pytest

from alphalab.data import MarketPanel, make_forward_labels
from alphalab.evaluate import daily_ic_series, newey_west_t
from alphalab.expr import (
    ExprSyntaxError,
    LookaheadError,
    UnsupportedFieldError,
    UnsupportedOpError,
    compile_expr,
    evaluate_expr,
)
from alphalab.portfolio import CostSchedule, simulate_long_only
from alphalab.split import make_predict_batch, make_train_batch, resolve_slice


def _make_synth_fields(T: int = 80, N: int = 12, seed: int = 42) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0005, 0.02, size=(T, N)).astype(np.float32)
    close = (10.0 * np.cumprod(1.0 + rets, axis=0)).astype(np.float32)
    op = (close * (1.0 + rng.normal(0, 0.005, (T, N)))).astype(np.float32)
    hi = (np.maximum(op, close) * (1.0 + np.abs(rng.normal(0, 0.01, (T, N))))).astype(np.float32)
    lo = (np.minimum(op, close) * (1.0 - np.abs(rng.normal(0, 0.01, (T, N))))).astype(np.float32)
    vol = rng.uniform(1e4, 1e6, size=(T, N)).astype(np.float32)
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
        "factor": np.ones((T, N), dtype=np.float32),
    }


def _zero_cost() -> CostSchedule:
    return CostSchedule(
        commission_rate=0.0,
        min_commission_cny=0.0,
        stamp_duty_rules=((20000101, 0.0),),
        transfer_fee_rules=((20000101, 0.0),),
        slippage_bps=0.0,
    )


def _std_cost() -> CostSchedule:
    return CostSchedule(
        commission_rate=0.00025,
        min_commission_cny=5.0,
        stamp_duty_rules=((20000101, 0.001), (20230828, 0.0005)),
        transfer_fee_rules=((20000101, 0.00002), (20220429, 0.00001)),
        slippage_bps=5.0,
    )


def _make_panel(T: int = 80, N: int = 12, seed: int = 42) -> MarketPanel:
    fields = _make_synth_fields(T, N, seed)
    start = dt.date(2020, 1, 2)
    dates = np.array([start + dt.timedelta(days=i) for i in range(T)], dtype="datetime64[D]")
    dints = np.array([int(str(d).replace("-", "")) for d in dates], dtype=np.int32)
    years = np.array([int(str(d)[:4]) for d in dates], dtype=np.int16)
    syms = np.array([f"SH600{i:03d}" for i in range(N)])
    boards = np.array(["MAIN_SH"] * N)
    return MarketPanel(
        dates=dates,
        date_ints=dints,
        years=years,
        symbols=syms,
        boards=boards,
        list_dates=np.array([dt.date(2015, 1, 1)] * N, dtype="datetime64[D]"),
        fields=fields,
        raw_open=fields["$open"].copy(),
        raw_high=fields["$high"].copy(),
        raw_low=fields["$low"].copy(),
        raw_close=fields["$close"].copy(),
        raw_vwap=fields["$vwap"].copy(),
        up_limit=(fields["$open"] * 1.10).astype(np.float32),
        down_limit=(fields["$open"] * 0.90).astype(np.float32),
        limit_source=np.ones((T, N), dtype=np.int8),
        limit_is_5pct=np.zeros((T, N), dtype=bool),
        limit_anomaly=np.zeros((T, N), dtype=bool),
        is_suspended=np.zeros((T, N), dtype=bool),
        amount_cny=fields["$amount"].astype(np.float64) * 1000.0,
        total_mv=np.ones((T, N), dtype=np.float64) * 1e6,
        circ_mv=np.ones((T, N), dtype=np.float64) * 1e6,
        valid_days_cum=np.full((T, N), 500, dtype=np.int32),
        adv20=np.ones((T, N), dtype=np.float64) * 1e8,
    )


def test_p0_1_future_perturbation_invariant():
    """P0 #1: Modifying data after T0 leaves factors <= T0 bitwise identical."""
    data = _make_synth_fields(T=80, N=10, seed=1)
    T0 = 45
    exprs = [
        "RANK(-TS_SUM($return, 5))",
        "ZSCORE(TS_CORR($close, $volume, 10))",
        "REGBETA($return, TS_PCTCHANGE($volume, 1), 10)",
        "RANK(SMA(TS_CORR($volume, $return, 10), 3, 1))",
        "ZSCORE((TS_STD($return, 10) > TS_MEDIAN(TS_STD($return, 10), 10)) ? (-TS_CORR($volume, $return, 10)) : TS_MEAN($return, 5))",
    ]
    data_mod = {k: v.copy() for k, v in data.items()}
    rng = np.random.default_rng(999)
    for k, v in data_mod.items():
        if k != "factor":
            v[T0 + 1 :] = v[T0 + 1 :] * 10.0
            perm = rng.permutation(v.shape[0] - (T0 + 1)) + (T0 + 1)
            v[T0 + 1 :] = v[perm]

    for ex in exprs:
        a = evaluate_expr(ex, data)
        b = evaluate_expr(ex, data_mod)
        np.testing.assert_array_equal(a[: T0 + 1], b[: T0 + 1], err_msg=f"Leakage in {ex}")


def test_p0_2_truncation_invariance():
    """P0 #2: Truncating history to <= T0 matches full-series computation at <= T0."""
    data = _make_synth_fields(T=80, N=10, seed=2)
    T0 = 50
    data_trunc = {k: v[: T0 + 1].copy() for k, v in data.items()}
    for ex in [
        "RANK(-TS_MEAN($return, 10))",
        "TS_ZSCORE($close, 15)",
        "TS_QUANTILE($return, 15, 0.8)",
        "HIGHDAY($high, 10)",
        "DECAYLINEAR($close / $open - 1, 10)",
    ]:
        full = evaluate_expr(ex, data)[: T0 + 1]
        tr = evaluate_expr(ex, data_trunc)
        np.testing.assert_allclose(full, tr, rtol=1e-5, atol=1e-6, equal_nan=True, err_msg=ex)


def test_p0_3_forbidden_syntax_and_slices():
    """P0 #3: Negative lag, unknown op/field, invalid slices raise immediately."""
    with pytest.raises(LookaheadError):
        compile_expr("RANK(TS_CORR($return, DELAY($volume, -1), 20))")
    with pytest.raises(LookaheadError):
        compile_expr("PERCENTILE($return, 0.5)")
    with pytest.raises(UnsupportedOpError):
        compile_expr("FOOBAR($close, 5)")
    with pytest.raises(UnsupportedFieldError):
        compile_expr("RANK($secret_future_price)")
    with pytest.raises(ExprSyntaxError):
        compile_expr("os.system('ls')")

    panel = _make_panel(T=30, N=4)
    with pytest.raises(ValueError):
        resolve_slice(panel, "bad", ["2020-01-02"], "2020-01-10")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        resolve_slice(panel, "rev", "2020-01-20", "2020-01-10")
    with pytest.raises(ValueError):
        resolve_slice(panel, "empty", "2025-01-01", "2025-02-01")


def test_p0_4_label_maturity_purging_and_batch_isolation():
    """P0 #4: 5-day labels crossing split boundary are purged; PredictBatch has no y."""
    panel = _make_panel(T=60, N=6)
    y5, _, end5 = make_forward_labels(panel, horizon=5)
    uni = np.ones((60, 6), dtype=bool)
    X = panel.fields["$return"]
    tr = make_train_batch(panel, X, y5, end5, uni, str(panel.dates[0]), str(panel.dates[30]), "train")
    # Every kept row must have label_end_idx < 30; horizon=5 => last 6 rows purged!
    assert tr.mask[-6:].sum() == 0
    assert tr.mask[:-6].all()

    pb = make_predict_batch(panel, X, uni, str(panel.dates[30]), str(panel.dates[50]), "pred")
    assert not hasattr(pb, "y")

    # Mutating day 30 prices does not alter purged train y values!
    panel2 = _make_panel(T=60, N=6)
    panel2.fields["$open"][30:] *= 5.0
    y5_m, _, end5_m = make_forward_labels(panel2, horizon=5)
    tr2 = make_train_batch(panel2, panel2.fields["$return"], y5_m, end5_m, uni, str(panel2.dates[0]), str(panel2.dates[30]), "train")
    np.testing.assert_array_equal(tr.y[tr.mask], tr2.y[tr2.mask])


def test_p0_5_open_exec_ignores_hlcv():
    """P0 #5: exec_mode='open' physically cannot read high/low/close/vwap."""
    panel = _make_panel(T=20, N=5, seed=5)
    sig = np.tile(np.arange(5, dtype=np.float32), (20, 1))
    uni = np.ones((20, 5), dtype=bool)
    res = simulate_long_only(
        dates=panel.dates,
        date_ints=panel.date_ints,
        signal=sig,
        universe_mask=uni,
        exec_open_adj=panel.fields["$open"],
        exec_open_raw=panel.raw_open,
        up_limit=panel.up_limit,
        down_limit=panel.down_limit,
        is_suspended=panel.is_suspended,
        factor=panel.fields["factor"],
        cost_schedule=_std_cost(),
        exec_mode="open",
        top_n=2,
    )
    # Function signature doesn't even receive HLCV in open mode; confirm deterministic result
    assert np.isfinite(res["nav"]).all()


def test_p0_6_and_7_limits_cents_boundary():
    """P0 #6 & #7: Limit-up blocks buy (incl. float32 cents edge); limit-down blocks sell."""
    T, N = 6, 3
    dates = np.array([dt.date(2024, 1, 2) + dt.timedelta(days=i) for i in range(T)], dtype="datetime64[D]")
    dints = np.array([int(str(d).replace("-", "")) for d in dates], dtype=np.int32)
    op = np.full((T, N), 10.00, dtype=np.float32)
    up = np.full((T, N), 11.00, dtype=np.float32)
    dn = np.full((T, N), 9.00, dtype=np.float32)
    susp = np.zeros((T, N), dtype=bool)
    uni = np.ones((T, N), dtype=bool)

    # Stock 0: limit-up at day 1 open (exact float32 boundary), cannot buy
    op[1, 0] = np.float32(10.99999)
    # Stock 1: normal buy at day 1 open, then limit-down at day 2 open, cannot sell!
    op[2, 1] = 9.00
    # Stock 2: normal
    sig = np.zeros((T, N), dtype=np.float32)
    sig[0, 0] = 10.0  # try to buy stock 0 (blocked!)
    sig[0, 1] = 9.0   # buy stock 1
    sig[1, :] = [0.0, 0.0, 10.0]  # day 2: try to exit stock 1 (limit-down blocked!)

    res = simulate_long_only(
        dates=dates,
        date_ints=dints,
        signal=sig,
        universe_mask=uni,
        exec_open_adj=op,
        exec_open_raw=op,
        up_limit=up,
        down_limit=dn,
        is_suspended=susp,
        cost_schedule=_zero_cost(),
        exec_mode="open",
        top_n=2,
        initial_cash=100_000.0,
    )
    assert res["unfill_buy"][1] >= 1, "Limit-up buy should be blocked even with float32 10.99999"
    assert res["unfill_sell"][2] >= 1, "Limit-down sell should be blocked and stay held"
    # Day 2 NAV must reflect stock 1's drop from 10 to 9 (approx -5% on half portfolio)
    assert res["nav"][2] < 96_000.0


def test_p0_8_and_9_suspension_lock_and_t1():
    """P0 #8 & #9: Suspended position stays locked & absorbs resume gap; T+1 honored."""
    T, N = 8, 2
    dates = np.array([dt.date(2024, 1, 2) + dt.timedelta(days=i) for i in range(T)], dtype="datetime64[D]")
    dints = np.array([int(str(d).replace("-", "")) for d in dates], dtype=np.int32)
    op = np.full((T, N), 10.0, dtype=np.float32)
    op[2:7, 0] = np.nan
    op[7, 0] = 8.0  # -20% resume gap!
    susp = np.zeros((T, N), dtype=bool)
    susp[2:7, 0] = True
    sig = np.zeros((T, N), dtype=np.float32)
    sig[0, 0] = 10.0  # buy stock 0 on day 1
    sig[1:, 1] = 10.0 # try to rotate to stock 1 starting day 2 (stock 0 suspended!)
    res = simulate_long_only(
        dates=dates,
        date_ints=dints,
        signal=sig,
        universe_mask=np.ones((T, N), dtype=bool),
        exec_open_adj=op,
        exec_open_raw=op,
        up_limit=np.full((T, N), 20.0, dtype=np.float32),
        down_limit=np.full((T, N), 1.0, dtype=np.float32),
        is_suspended=susp,
        cost_schedule=_zero_cost(),
        top_n=1,
        initial_cash=100_000.0,
    )
    assert res["unfill_sell"][2:7].sum() == 5
    # On day 7 stock 0 resumes at 8.0 (-20%) and exits
    assert abs(res["nav"][7] - 80_000.0) < 100.0


def test_p0_10_random_factor_nwt_distribution():
    """P0 #10: 200 seeds of pure random factor yield NW-t ≈ N(0, 1)."""
    rng = np.random.default_rng(12345)
    T, N = 120, 80
    y = rng.normal(0.0, 0.02, size=(T, N)).astype(np.float32)
    mask = np.ones((T, N), dtype=bool)
    ts = []
    for _ in range(200):
        f = rng.normal(0.0, 1.0, size=(T, N)).astype(np.float32)
        _, ric, _ = daily_ic_series(f, y, mask, min_stocks=30)
        _, _, nwt = newey_west_t(ric)
        ts.append(nwt)
    ts_arr = np.array(ts)
    assert abs(np.mean(ts_arr)) < 0.25
    assert 0.75 < np.std(ts_arr) < 1.30
    fp_rate = float(np.mean(np.abs(ts_arr) > 1.96))
    assert 0.01 <= fp_rate <= 0.12


def test_p0_11_no_trade_zero_cost():
    """P0 #11: Holding constant target with zero signal changes incurs zero turnover/cost after entry."""
    panel = _make_panel(T=15, N=3, seed=7)
    sig = np.tile(np.array([3.0, 2.0, 1.0], dtype=np.float32), (15, 1))
    res = simulate_long_only(
        dates=panel.dates,
        date_ints=panel.date_ints,
        signal=sig,
        universe_mask=np.ones((15, 3), dtype=bool),
        exec_open_adj=panel.fields["$open"],
        exec_open_raw=panel.raw_open,
        up_limit=panel.up_limit,
        down_limit=panel.down_limit,
        is_suspended=panel.is_suspended,
        cost_schedule=_std_cost(),
        top_n=1,
    )
    assert res["daily_cost"][2:].sum() == 0.0
    assert res["turnover"][2:].sum() == 0.0


def test_p0_12_exdiv_split_preserves_value():
    """P0 #12: 2-for-1 stock split (raw price halves, factor doubles, adj price flat) preserves NAV."""
    T, N = 6, 1
    dates = np.array([dt.date(2024, 5, 1) + dt.timedelta(days=i) for i in range(T)], dtype="datetime64[D]")
    dints = np.array([int(str(d).replace("-", "")) for d in dates], dtype=np.int32)
    adj_p = np.full((T, N), 20.0, dtype=np.float32)
    fac = np.full((T, N), 1.0, dtype=np.float32)
    fac[3:] = 2.0
    raw_p = (adj_p / fac).astype(np.float32)
    res = simulate_long_only(
        dates=dates,
        date_ints=dints,
        signal=np.ones((T, N), dtype=np.float32),
        universe_mask=np.ones((T, N), dtype=bool),
        exec_open_adj=adj_p,
        exec_open_raw=raw_p,
        up_limit=(raw_p * 1.1).astype(np.float32),
        down_limit=(raw_p * 0.9).astype(np.float32),
        is_suspended=np.zeros((T, N), dtype=bool),
        factor=fac,
        cost_schedule=_zero_cost(),
        top_n=1,
        initial_cash=100_000.0,
    )
    np.testing.assert_allclose(res["nav"], 100_000.0, atol=1e-3)


def test_p0_13_delisting_loss_does_not_vanish():
    """P0 #13: Delisted stock settles at last valid price * haircut, not magically back to entry cost."""
    T, N = 6, 1
    dates = np.array([dt.date(2024, 1, 2) + dt.timedelta(days=i) for i in range(T)], dtype="datetime64[D]")
    dints = np.array([int(str(d).replace("-", "")) for d in dates], dtype=np.int32)
    op = np.array([[10.0], [10.0], [6.0], [4.0], [np.nan], [np.nan]], dtype=np.float32)
    susp = np.isnan(op)
    res = simulate_long_only(
        dates=dates,
        date_ints=dints,
        signal=np.ones((T, N), dtype=np.float32),
        universe_mask=np.ones((T, N), dtype=bool),
        exec_open_adj=op,
        exec_open_raw=op,
        up_limit=np.full((T, N), 20.0, dtype=np.float32),
        down_limit=np.full((T, N), 0.1, dtype=np.float32),
        is_suspended=susp,
        cost_schedule=_zero_cost(),
        top_n=1,
        initial_cash=100_000.0,
        delist_haircut=0.5,
    )
    assert res["nav"][-1] < 25_000.0  # bought at 10, last valid 4 * 0.5 = 2 -> ~20k!


def test_extra_where_nan_and_constant_ts_std():
    """WHERE preserves NaN condition; TS_STD/TS_ZSCORE handle constant high-price series cleanly."""
    data = {
        "$close": np.full((30, 3), 1500.0, dtype=np.float32),
        "$open": np.full((30, 3), 1500.0, dtype=np.float32),
        "$high": np.full((30, 3), 1500.0, dtype=np.float32),
        "$low": np.full((30, 3), 1500.0, dtype=np.float32),
        "$vwap": np.full((30, 3), 1500.0, dtype=np.float32),
        "$volume": np.full((30, 3), 100.0, dtype=np.float32),
        "$amount": np.full((30, 3), 15000.0, dtype=np.float32),
        "$return": np.full((30, 3), np.nan, dtype=np.float32),
    }
    std = evaluate_expr("TS_STD($close, 10)", data)
    assert np.all(std[9:] == 0.0)
    z = evaluate_expr("TS_ZSCORE($close, 10)", data)
    assert np.isnan(z).all()
    w = evaluate_expr("($return > 0) ? 1 : -1", data)
    assert np.isnan(w).all(), "WHERE must propagate NaN condition instead of picking true branch!"

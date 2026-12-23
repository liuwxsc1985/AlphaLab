"""Tests for cross-sectional neutralization, M1 rank composite, and purged rolling M2 Ridge."""

from __future__ import annotations

import datetime as dt

import numpy as np

from alphalab.models import build_m1_equal_rank, build_m2_rolling_ridge
from alphalab.neutralize import neutralize_cs


def test_neutralize_removes_size_and_industry_exposure():
    rng = np.random.default_rng(7)
    T, N = 10, 120
    size = rng.normal(0, 1, (T, N)).astype(np.float32)
    ind = np.arange(N) % 6
    ind_eff = np.linspace(-1.0, 1.0, 6)[ind][None, :]
    pure_alpha = rng.normal(0, 0.5, (T, N)).astype(np.float32)
    factor = (2.0 * size + ind_eff + pure_alpha).astype(np.float32)
    mask = np.ones((T, N), dtype=bool)

    res = neutralize_cs(factor, mask, controls=[size], industry_codes=ind, standardize_out=True)
    for t in range(T):
        corr = np.corrcoef(res[t], size[t])[0, 1]
        assert abs(corr) < 1e-4, f"residual still correlated with size: {corr}"
        for g in range(6):
            assert abs(np.mean(res[t, ind == g])) < 1e-4


def test_m2_rolling_ridge_purges_boundary_labels():
    rng = np.random.default_rng(11)
    T, N = 900, 80
    start = dt.date(2016, 1, 1)
    dates = np.array([start + dt.timedelta(days=i * 2) for i in range(T)], dtype="datetime64[D]")
    mask = np.ones((T, N), dtype=bool)
    f1 = rng.normal(0, 1, (T, N)).astype(np.float32)
    f2 = rng.normal(0, 1, (T, N)).astype(np.float32)
    y = (0.01 * f1 - 0.005 * f2 + rng.normal(0, 0.02, (T, N))).astype(np.float32)
    end_idx = np.arange(T, dtype=np.int32) + 5
    end_idx[-5:] = -1

    pred1, logs1 = build_m2_rolling_ridge(
        [f1, f2], mask, y, end_idx, dates,
        train_years=2, step_months=6, predict_start="2018-06-01", predict_end="2019-06-01",
    )
    assert len(logs1) >= 2
    # Weights should put positive weight on f1 and negative on f2
    w0 = logs1[0]["weights"]
    assert w0[0] > 0.3 and w0[1] < -0.1

    # Perturbing y right at/after predict_start must NOT alter weights or predictions of fold 0!
    i0 = int(np.searchsorted(dates, np.datetime64("2018-06-01", "D"), side="left"))
    y_mod = y.copy()
    y_mod[i0 - 4 :] *= -100.0  # these rows have label_end_idx >= i0 -> purged!
    _, logs2 = build_m2_rolling_ridge(
        [f1, f2], mask, y_mod, end_idx, dates,
        train_years=2, step_months=6, predict_start="2018-06-01", predict_end="2019-06-01",
    )
    assert logs1[0]["weights"] == logs2[0]["weights"]

    # M1 sanity
    m1 = build_m1_equal_rank([f1, f2], mask, directions=[1, -1])
    assert m1.shape == (T, N)
    assert np.isfinite(m1).all()

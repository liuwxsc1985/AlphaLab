"""Structural split isolation and label-maturity purging (zero silent fallback)."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import numpy as np

from alphalab.data import MarketPanel


@dataclass(frozen=True)
class BatchSlice:
    name: str
    start_idx: int
    end_idx: int
    start_date: np.datetime64
    end_date: np.datetime64


@dataclass
class TrainBatch:
    name: str
    dates: np.ndarray
    X: np.ndarray          # (T_s, N) or (T_s, N, F)
    y: np.ndarray          # (T_s, N)
    mask: np.ndarray       # (T_s, N) bool (universe & purged)


@dataclass
class ValidBatch:
    name: str
    dates: np.ndarray
    X: np.ndarray
    y: np.ndarray
    mask: np.ndarray


@dataclass
class PredictBatch:
    name: str
    dates: np.ndarray
    X: np.ndarray
    mask: np.ndarray
    # Intentionally NO y attribute!


def _validate_bounds(start: str | dt.date, end: str | dt.date) -> tuple[np.datetime64, np.datetime64]:
    if not isinstance(start, (str, dt.date)) or not isinstance(end, (str, dt.date)):
        raise ValueError(f"Split bounds must be str or date, got {type(start).__name__}, {type(end).__name__}")
    s = np.datetime64(start, "D")
    e = np.datetime64(end, "D")
    if s >= e:
        raise ValueError(f"Invalid split range [{start}, {end}): start must be < end")
    return s, e


def resolve_slice(panel: MarketPanel, name: str, start: str | dt.date, end: str | dt.date) -> BatchSlice:
    s_dt, e_dt = _validate_bounds(start, end)
    i0 = int(np.searchsorted(panel.dates, s_dt, side="left"))
    i1 = int(np.searchsorted(panel.dates, e_dt, side="left"))
    if i1 <= i0:
        raise ValueError(f"Split {name!r} [{start}, {end}) is empty within {panel.dates[0]}..{panel.dates[-1]}")
    return BatchSlice(name=name, start_idx=i0, end_idx=i1, start_date=panel.dates[i0], end_date=panel.dates[i1 - 1])


def purge_mask_for_boundary(
    label_end_idx: np.ndarray,
    split_end_idx: int,
    base_mask: np.ndarray,
) -> np.ndarray:
    """Keep only rows whose label_end_idx is strictly < split_end_idx (prevents boundary leakage)."""
    valid_t = (label_end_idx >= 0) & (label_end_idx < split_end_idx)
    return base_mask & valid_t[:, None]


def make_train_batch(
    panel: MarketPanel,
    X: np.ndarray,
    y: np.ndarray,
    label_end_idx: np.ndarray,
    universe_mask: np.ndarray,
    start: str | dt.date,
    end: str | dt.date,
    name: str = "train",
) -> TrainBatch:
    sl = resolve_slice(panel, name, start, end)
    idx = slice(sl.start_idx, sl.end_idx)
    purged = purge_mask_for_boundary(label_end_idx[idx], sl.end_idx, universe_mask[idx])
    return TrainBatch(
        name=name,
        dates=panel.dates[idx],
        X=X[idx],
        y=y[idx],
        mask=purged,
    )


def make_valid_batch(
    panel: MarketPanel,
    X: np.ndarray,
    y: np.ndarray,
    label_end_idx: np.ndarray,
    universe_mask: np.ndarray,
    start: str | dt.date,
    end: str | dt.date,
    name: str = "valid",
) -> ValidBatch:
    sl = resolve_slice(panel, name, start, end)
    idx = slice(sl.start_idx, sl.end_idx)
    purged = purge_mask_for_boundary(label_end_idx[idx], sl.end_idx, universe_mask[idx])
    return ValidBatch(
        name=name,
        dates=panel.dates[idx],
        X=X[idx],
        y=y[idx],
        mask=purged,
    )


def make_predict_batch(
    panel: MarketPanel,
    X: np.ndarray,
    universe_mask: np.ndarray,
    start: str | dt.date,
    end: str | dt.date,
    name: str = "predict",
) -> PredictBatch:
    sl = resolve_slice(panel, name, start, end)
    idx = slice(sl.start_idx, sl.end_idx)
    return PredictBatch(
        name=name,
        dates=panel.dates[idx],
        X=X[idx],
        mask=universe_mask[idx],
    )


def make_rolling_folds(
    panel: MarketPanel,
    train_years: int = 5,
    valid_years: int = 1,
    step_months: int = 3,
    first_valid_start: str = "2016-01-01",
    last_end: str = "2026-12-05",
) -> list[tuple[BatchSlice, BatchSlice]]:
    """Generate non-overlapping causal rolling (train, valid) slices."""
    folds: list[tuple[BatchSlice, BatchSlice]] = []
    cur = dt.date.fromisoformat(first_valid_start)
    end_lim = dt.date.fromisoformat(last_end)
    while True:
        v_end = dt.date(cur.year + valid_years, cur.month, cur.day)
        if v_end > end_lim:
            break
        t_start = dt.date(cur.year - train_years, cur.month, cur.day)
        t_sl = resolve_slice(panel, f"train_{cur}", t_start, cur)
        v_sl = resolve_slice(panel, f"valid_{cur}", cur, v_end)
        folds.append((t_sl, v_sl))
        nm = cur.month + step_months
        ny = cur.year + (nm - 1) // 12
        nm = ((nm - 1) % 12) + 1
        cur = dt.date(ny, nm, 1)
    return folds

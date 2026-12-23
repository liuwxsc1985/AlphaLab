"""Unit tests for Step 2: DuckDB PIT anti-leakage materialization & Numba vs Python simulator parity."""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from alphalab.config import REPO_ROOT, load_toml
from alphalab.fast_sim import HAS_NUMBA
from alphalab.pit_store import PIT_TABLES, build_pit_daily_store
from alphalab.strategy import LeanPanel, simulate_staggered_core


def _make_synthetic_pit_workspace(tmp_path: Path) -> dict:
    """Create minimal synthetic market + 4 financial Parquet tables to verify strict PIT ASOF JOIN."""
    data_root = tmp_path / "data"
    (data_root / "market").mkdir(parents=True)
    (data_root / "financial").mkdir(parents=True)

    # 10 trading days in 2024 for 2 symbols
    dates = pd.bdate_range("2024-04-25", periods=10)
    mkt_rows = []
    for d in dates:
        for sym in ("SH600000", "SZ000001"):
            mkt_rows.append({"date": d.date(), "symbol": sym})
    pd.DataFrame(mkt_rows).to_parquet(data_root / "market" / "2024.parquet", index=False)

    # Financial announcements:
    # - SH600000 publishes 2023Q4 on 2024-04-29 (must NOT appear on 2024-04-29; first visible on 2024-04-30!)
    # - SH600000 also publishes TWO reports on same effective_ann_date 2024-05-02 (2023Q4 & 2024Q1 -> latest end_date 2024-03-31 must win!)
    # - SZ000001 publishes on 2024-05-08 (future relative to earlier dates -> must be NaN before 2024-05-09!)
    for tbl, cols in PIT_TABLES.items():
        rows = []
        # Row 1: SH600000 2023-12-31 announced 2024-04-29 -> value 10.0
        r1 = {"symbol": "SH600000", "effective_ann_date": dt.date(2024, 4, 29), "end_date": dt.date(2023, 12, 31)}
        for c in cols:
            r1[c] = 10.0
        rows.append(r1)

        # Row 2a & 2b: same effective_ann_date 2024-05-02, different end_date -> 2024-03-31 (value 25.0) must beat 2023-12-31 (value 11.0)
        r2a = {"symbol": "SH600000", "effective_ann_date": dt.date(2024, 5, 2), "end_date": dt.date(2023, 12, 31)}
        r2b = {"symbol": "SH600000", "effective_ann_date": dt.date(2024, 5, 2), "end_date": dt.date(2024, 3, 31)}
        for c in cols:
            r2a[c] = 11.0
            r2b[c] = 25.0
        rows.extend([r2a, r2b])

        # Row 3: SZ000001 announced 2024-05-08 -> value 99.0
        r3 = {"symbol": "SZ000001", "effective_ann_date": dt.date(2024, 5, 8), "end_date": dt.date(2024, 3, 31)}
        for c in cols:
            r3[c] = 99.0
        rows.append(r3)

        pd.DataFrame(rows).to_parquet(data_root / "financial" / f"{tbl}.parquet", index=False)

    return {
        "paths": {"data_root": str(data_root)},
        "disk_guard": {"min_free_gb_d": 0.0, "warn_free_gb_d": 0.0, "min_free_gb_c": 0.0},
    }


def test_duckdb_pit_build_strict_no_lookahead(tmp_path: Path) -> None:
    """Verify DuckDB ASOF JOIN enforces effective_ann_date < trade_date and latest end_date precedence."""
    cfg = _make_synthetic_pit_workspace(tmp_path)
    summary = build_pit_daily_store(cfg, start_year=2024, end_year=2024, memory_limit="512MB", threads=2)
    assert summary["pit_violations"] == 0

    out_fp = Path(cfg["paths"]["data_root"]) / "pit_daily" / "2024.parquet"
    assert out_fp.exists()
    df = pd.read_parquet(out_fp)
    df["date"] = pd.to_datetime(df["date"])

    sh = df[df["symbol"] == "SH600000"].set_index("date").sort_index()
    sz = df[df["symbol"] == "SZ000001"].set_index("date").sort_index()

    # On announcement day 2024-04-29, value MUST still be NaN (strict inequality!)
    assert pd.isna(sh.loc["2024-04-29", "roe_dt"])
    # Next trading day 2024-04-30, value becomes 10.0
    assert sh.loc["2024-04-30", "roe_dt"] == pytest.approx(10.0)
    # On 2024-05-02 (same-day publication of 25.0), still 10.0; on 2024-05-03 becomes 25.0 (latest end_date wins!)
    assert sh.loc["2024-05-02", "roe_dt"] == pytest.approx(10.0)
    assert sh.loc["2024-05-03", "roe_dt"] == pytest.approx(25.0)
    assert sh.loc["2024-05-03", "total_assets"] == pytest.approx(25.0)
    assert sh.loc["2024-05-03", "n_cashflow_act"] == pytest.approx(25.0)
    assert sh.loc["2024-05-03", "n_income_attr_p"] == pytest.approx(25.0)

    # SZ000001 announced 2024-05-08 -> NaN through 2024-05-08
    assert pd.isna(sz.loc["2024-05-08", "roe_dt"])


def _make_synthetic_panel(seed: int = 7) -> tuple[LeanPanel, np.ndarray, np.ndarray]:
    """Synthetic (T=420, N=30) panel crossing 2022-04-29 transfer-fee & 2023-08-28 stamp-duty regimes."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-03-01", periods=420)
    T, N = len(dates), 30
    date_ints = (dates.year * 10000 + dates.month * 100 + dates.day).to_numpy(dtype=np.int32)
    symbols = np.array([f"SH600{i:03d}" for i in range(N)], dtype=str)
    names = np.array([f"Stock{i}" for i in range(N)], dtype=str)
    # Assign 6 industries so SW1_Cap=5 is actively binding
    industries = np.array([f"IND_{i % 6}" for i in range(N)], dtype=str)

    rets = rng.normal(0.0005, 0.025, size=(T, N))
    open_raw = (10.0 * np.cumprod(1.0 + rets, axis=0)).astype(np.float32)
    open_adj = open_raw.copy()
    close_raw = (open_raw * (1.0 + rng.normal(0.0, 0.01, size=(T, N)))).astype(np.float32)
    close_adj = close_raw.copy()

    prev_c = np.vstack([open_raw[:1], close_raw[:-1]])
    up_limit = np.round(prev_c * 1.10, 2).astype(np.float32)
    down_limit = np.round(prev_c * 0.90, 2).astype(np.float32)

    # Inject suspensions, limit-ups (unbuyable), and limit-downs (unsellable)
    is_suspended = rng.random((T, N)) < 0.04
    open_adj[is_suspended] = np.nan
    open_raw[is_suspended] = np.nan

    lim_up_mask = (~is_suspended) & (rng.random((T, N)) < 0.03)
    open_raw[lim_up_mask] = up_limit[lim_up_mask]
    open_adj[lim_up_mask] = up_limit[lim_up_mask]

    lim_dn_mask = (~is_suspended) & (~lim_up_mask) & (rng.random((T, N)) < 0.03)
    open_raw[lim_dn_mask] = down_limit[lim_dn_mask]
    open_adj[lim_dn_mask] = down_limit[lim_dn_mask]

    panel = LeanPanel(
        dates=dates,
        date_ints=date_ints,
        symbols=symbols,
        names=names,
        industries=industries,
        sym_to_col={s: i for i, s in enumerate(symbols)},
        open_adj=open_adj,
        close_adj=close_adj,
        open_raw=open_raw,
        close_raw=close_raw,
        amount_cny=np.full((T, N), 5e7, dtype=np.float32),
        is_suspended=is_suspended,
        up_limit=up_limit,
        down_limit=down_limit,
        limit_is_5pct=np.zeros((T, N), dtype=bool),
        circ_mv=np.full((T, N), 1e6, dtype=np.float32),
        valid_cum=np.full((T, N), 200, dtype=np.int16),
        hs300_close=np.linspace(4000.0, 4200.0, T),
        extra={},
        fin={},
        pit_violations=0,
    )
    scores = rng.normal(0.0, 1.0, size=(T, N)).astype(np.float32)
    scores[rng.random((T, N)) < 0.05] = np.nan
    eligible = (~is_suspended) & (rng.random((T, N)) > 0.10)
    return panel, scores, eligible


@pytest.mark.parametrize("sw1_cap", [None, 3, 5])
def test_numba_vs_python_staggered_parity(sw1_cap: int | None) -> None:
    """Verify Numba @njit simulator matches pure-Python reference to < 1e-12 across all regimes."""
    assert HAS_NUMBA, "Numba must be installed in project .venv to verify JIT parity"
    panel, scores, eligible = _make_synthetic_panel(seed=42)

    res_py = simulate_staggered_core(
        panel, scores, eligible,
        start_idx=5, end_idx=len(panel.dates),
        k=12, sw1_cap=sw1_cap, n_tranches=4, step_days=5,
        phase_offset=7, slippage_bps=10.0, use_numba=False,
    )
    res_nb = simulate_staggered_core(
        panel, scores, eligible,
        start_idx=5, end_idx=len(panel.dates),
        k=12, sw1_cap=sw1_cap, n_tranches=4, step_days=5,
        phase_offset=7, slippage_bps=10.0, use_numba=True,
    )

    max_ret_diff = float((res_py["ret"] - res_nb["ret"]).abs().max())
    max_nav_diff = float((res_py["nav"] - res_nb["nav"]).abs().max())
    assert max_ret_diff < 1e-12, f"ret mismatch (sw1_cap={sw1_cap}): {max_ret_diff}"
    assert max_nav_diff < 1e-12, f"nav mismatch (sw1_cap={sw1_cap}): {max_nav_diff}"


def test_plan1b_strategy_toml_loads() -> None:
    spec = load_toml(REPO_ROOT / "configs" / "strategies" / "plan1b.toml")
    assert spec["name"] == "plan1b"
    assert spec["stock_core"]["sw1_cap"] == 5
    assert len(spec["etf_sleeve"]) == 5

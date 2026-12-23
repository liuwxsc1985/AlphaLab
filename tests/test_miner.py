"""Unit tests for lightweight V1 factor miner (L0/L1/L2 gates, JSON parsing, OpenCode CLI wrapper)."""

from __future__ import annotations

from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from alphalab.data import MarketPanel
from alphalab.miner import (
    FactorMiner,
    MineConfig,
    build_mining_context,
    canonical_expr_id,
    extract_json_candidates,
    generate_via_opencode,
)
from alphalab.registry import Registry


def _make_synthetic_panel(T: int = 360, N: int = 80, seed: int = 42) -> MarketPanel:
    """Build a synthetic panel where short-term reversal (-$return) has strong predictable alpha."""
    rng = np.random.default_rng(seed)
    dates = np.array(
        [np.datetime64("2018-01-02", "D") + np.timedelta64(i, "D") for i in range(T)],
        dtype="datetime64[D]",
    )
    date_ints = np.array([int(str(d).replace("-", "")) for d in dates], dtype=np.int32)
    years = (dates.astype("datetime64[Y]").astype(int) + 1970).astype(np.int16)
    symbols = np.array([f"{i:06d}.SZ" for i in range(N)])
    boards = np.array(["MAIN"] * N)
    list_dates = np.full(N, np.datetime64("2010-01-01", "D"), dtype="datetime64[D]")

    # Construct mean-reverting log-price process so -TS_MEAN($return, 5) predicts forward open-to-open return
    log_p = np.zeros((T, N), dtype=np.float64)
    shock = rng.normal(0.0, 0.025, size=(T, N))
    for t in range(1, T):
        # Strong negative autocorrelation in returns
        prev_r = log_p[t - 1] - (log_p[t - 2] if t >= 2 else 0.0)
        log_p[t] = log_p[t - 1] - 0.35 * prev_r + shock[t]

    close = (10.0 * np.exp(log_p)).astype(np.float32)
    open_ = (close * (1.0 + rng.normal(0.0, 0.002, size=(T, N)))).astype(np.float32)
    high = np.maximum(open_, close) * 1.01
    low = np.minimum(open_, close) * 0.99
    vwap = ((open_ + close) * 0.5).astype(np.float32)
    vol = rng.uniform(1e5, 5e6, size=(T, N)).astype(np.float32)
    amt = (vol * close).astype(np.float64)
    ret = np.full((T, N), np.nan, dtype=np.float32)
    ret[1:] = (close[1:] / close[:-1] - 1.0).astype(np.float32)
    factor = np.ones((T, N), dtype=np.float32)

    fields = {
        "$open": open_,
        "$high": high.astype(np.float32),
        "$low": low.astype(np.float32),
        "$close": close,
        "$vwap": vwap,
        "$volume": vol,
        "$amount": (amt / 1000.0).astype(np.float32),
        "$return": ret,
        "factor": factor,
    }
    return MarketPanel(
        dates=dates,
        date_ints=date_ints,
        years=years,
        symbols=symbols,
        boards=boards,
        list_dates=list_dates,
        fields=fields,
        raw_open=open_,
        raw_high=high.astype(np.float32),
        raw_low=low.astype(np.float32),
        raw_close=close,
        raw_vwap=vwap,
        up_limit=close * 1.1,
        down_limit=close * 0.9,
        limit_source=np.ones((T, N), dtype=np.int8),
        limit_is_5pct=np.zeros((T, N), dtype=bool),
        limit_anomaly=np.zeros((T, N), dtype=bool),
        is_suspended=np.zeros((T, N), dtype=bool),
        amount_cny=amt,
        total_mv=np.full((T, N), 1e6, dtype=np.float64),
        circ_mv=np.full((T, N), 1e6, dtype=np.float64),
        valid_days_cum=np.full((T, N), 300, dtype=np.int32),
        adv20=amt,
    )


def test_extract_json_candidates_variants() -> None:
    raw_fenced = """Here are the candidates:
```json
[
  {"name": "rev5", "hypothesis": "short term reversal", "expr": "-TS_MEAN($return, 5)"},
  {"name": "vol_ratio", "hypothesis": "volume shock", "expr": "$volume / TS_MEAN($volume, 20)"}
]
```
"""
    cands = extract_json_candidates(raw_fenced)
    assert len(cands) == 2
    assert cands[0]["name"] == "rev5"
    assert cands[0]["expr"] == "-TS_MEAN($return, 5)"

    wrapped = '{"candidates": [{"name": "x", "expr": "RANK($return)"}]}'
    cands2 = extract_json_candidates(wrapped)
    assert len(cands2) == 1
    assert cands2[0]["expr"] == "RANK($return)"


def test_canonical_expr_id_ignores_whitespace() -> None:
    assert canonical_expr_id(" -TS_MEAN( $return , 5 ) ") == canonical_expr_id("-TS_MEAN($return,5)")


def test_miner_l0_l1_l2_gates(tmp_path: Path) -> None:
    panel = _make_synthetic_panel(T=360, N=80)
    cfg = {
        "universe": {
            "min_list_days": 120,
            "min_amount_pct_u1": 0.10,
            "min_amount_cny_fixed": 0.0,
            "u2_top_n": 50,
            "exclude_st": False,
        }
    }
    mine_cfg = MineConfig(
        split_name="T_search",
        start_date="2018-02-01",
        end_date="2018-12-20",
        primary_horizon=1,
        aux_horizons=(5,),
        min_coverage=0.75,
        min_nwt=2.0,
        min_same_year=0.50,
        min_mono=0.50,
        max_corr=0.70,
        corr_stride=2,
    )
    reg = Registry(tmp_path / "registry.db")
    try:
        miner = FactorMiner(panel, cfg, mine_cfg, reg)

        # 1) L0 reject: raw price level in CS op
        r_lvl = miner.evaluate_one({"name": "bad_lvl", "expr": "RANK($close)"}, run_id="r1", source="test")
        assert r_lvl["status"] == "mined_rejected"
        assert "price_level_warning" in r_lvl["reason"]

        # 2) L0 reject: syntax error
        r_syn = miner.evaluate_one({"name": "bad_syn", "expr": "TS_MEAN($return,"}, run_id="r1", source="test")
        assert r_syn["status"] == "mined_rejected"
        assert "l0_" in r_syn["reason"]

        # 3) Planted alpha passes L0 + L1 + L2
        r_ok = miner.evaluate_one(
            {"name": "rev1", "hypothesis": "mean reversion", "expr": "-$return"},
            run_id="r1",
            source="test",
        )
        assert r_ok["status"] == "mined_candidate", f"Expected pass, got: {r_ok}"
        assert r_ok["nw_t"] is not None and abs(r_ok["nw_t"]) >= 2.0

        # 4) Exact duplicate rejected
        r_dup = miner.evaluate_one({"name": "rev1_dup", "expr": " - $return "}, run_id="r1", source="test")
        assert r_dup["status"] == "mined_rejected"
        assert r_dup["reason"] == "duplicate_expr"

        # 5) Collinear clone rejected at L2
        r_col = miner.evaluate_one(
            {"name": "rev1_rank", "expr": "RANK(-$return)"},
            run_id="r1",
            source="test",
        )
        assert r_col["status"] == "mined_rejected"
        assert "high_corr" in r_col["reason"]

        # 6) Context builder reflects accepted + rejected memory
        ctx = build_mining_context(reg, mine_cfg, batch_size=4)
        assert "rev1" in ctx
        assert "high_corr" in ctx
    finally:
        reg.close()


def test_generate_via_opencode_mock() -> None:
    fake_stdout = '\x1b[32m[{"name": "f1", "hypothesis": "test", "expr": "-TS_MEAN($return, 5)"}]\x1b[0m'
    fake_proc = mock.Mock(returncode=0, stdout=fake_stdout, stderr="")
    with mock.patch("alphalab.miner.subprocess.run", return_value=fake_proc) as m_run:
        cands, raw = generate_via_opencode("hello prompt", model="opencode-go/ds41f-1214")
        assert len(cands) == 1
        assert cands[0]["name"] == "f1"
        assert "\x1b[" not in raw
        called_cmd = m_run.call_args[0][0]
        assert called_cmd[:6] == ["opencode", "run", "-m", "opencode-go/ds41f-1214", "--archived", "--file"]


def test_miner_parallel_batch_and_load_bounds(tmp_path: Path) -> None:
    from alphalab.miner import panel_load_bounds

    mc = MineConfig(start_date="2016-01-01", end_date="2024-01-01", primary_horizon=5)
    ls, le = panel_load_bounds(mc)
    assert ls < "2015-01-01"
    assert le > "2024-02-01"

    panel = _make_synthetic_panel(T=360, N=80)
    cfg = {
        "universe": {
            "min_list_days": 120,
            "min_amount_pct_u1": 0.10,
            "min_amount_cny_fixed": 0.0,
            "u2_top_n": 50,
            "exclude_st": False,
        },
        "compute": {"mem_soft_gb": 6.0, "mem_hard_gb": 18.0},
    }
    mine_cfg = MineConfig(
        split_name="T_search",
        start_date="2018-02-01",
        end_date="2018-12-20",
        primary_horizon=1,
        aux_horizons=(5,),
        min_coverage=0.75,
        min_nwt=2.0,
        min_same_year=0.50,
        min_mono=0.50,
        max_corr=0.70,
        corr_stride=2,
    )
    reg = Registry(tmp_path / "registry.db")
    try:
        miner = FactorMiner(panel, cfg, mine_cfg, reg)
        batch = [
            {"name": "rev1", "expr": "-$return"},
            {"name": "rev1_dup", "expr": " -$return "},
            {"name": "rev1_rank", "expr": "RANK(-$return)"},
        ]
        res = miner.evaluate_batch(batch, run_id="r_par", source="test", workers=3)
        assert [r["status"] for r in res] == ["mined_candidate", "mined_rejected", "mined_rejected"]
        assert res[1]["reason"] == "duplicate_expr"
        assert "high_corr" in res[2]["reason"]
    finally:
        reg.close()


def test_v2_fields_compile_and_prompt(tmp_path: Path) -> None:
    from alphalab.expr import compile_expr

    ce = compile_expr("RANK($ocf_to_mv) - RANK($accruals) + TS_MEAN($mf_big_ratio, 10) + DELTA($hk_ratio, 20)")
    assert {"$ocf_to_mv", "$accruals", "$mf_big_ratio", "$hk_ratio"} <= ce.fields_used
    assert ce.lookback == 20

    mc = MineConfig(include_v2=True)
    reg = Registry(tmp_path / "registry.db")
    try:
        ctx = build_mining_context(reg, mc, batch_size=4)
        assert "$roe_dt" in ctx
        assert "$mf_big_ratio" in ctx
        assert "$hk_ratio" in ctx
    finally:
        reg.close()

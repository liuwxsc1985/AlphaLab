"""Unit tests for GenericPanel, pluggable Evaluators, and expr.py field parameterization."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from alphalab import (
    CrossSectionEvaluator,
    FactorEvaluator,
    GenericPanel,
    PanelRankICEvaluator,
    WMAPEMarginalEvaluator,
    dual_wmape,
    evaluate_expressions,
    wmape,
)
from alphalab.expr import LookaheadError, UnsupportedFieldError, compile_expr, evaluate_expr


def _make_cashflow_panel(T: int = 30, N: int = 80, seed: int = 7) -> GenericPanel:
    rng = np.random.default_rng(seed)
    dates = np.arange(np.datetime64("2025-03-01"), np.datetime64("2025-03-01") + np.timedelta64(T, "D"))
    entities = np.array([f"ENT_{i:04d}" for i in range(N)])
    base = rng.lognormal(mean=10.0, sigma=0.8, size=(1, N)).astype(np.float32)
    inflow = (base * rng.uniform(0.5, 1.5, size=(T, N))).astype(np.float32)
    outflow = (base * rng.uniform(0.4, 1.4, size=(T, N))).astype(np.float32)
    crbal = (base * 2.0 + np.cumsum(inflow - outflow, axis=0) * 0.1).astype(np.float32)
    return GenericPanel(
        time_index=dates,
        entities=entities,
        fields={"inflow": inflow, "$outflow": outflow, "$crbal": crbal},
        meta={"domain": "enterprise_cashflow", "field_descriptions": {"$inflow": "Daily inflow"}},
    )


def test_expr_allowed_fields_backward_compat_and_custom():
    # Default stock whitelist still accepts $close and rejects custom fields
    ce_stock = compile_expr("TS_MEAN($close, 5)")
    assert ce_stock.fields_used == frozenset({"$close"})
    with pytest.raises(UnsupportedFieldError):
        compile_expr("TS_MEAN($inflow, 5)")

    # Custom allowed_fields accepts domain fields and rejects undeclared fields
    ce_custom = compile_expr("TS_MEAN($inflow, 5)", allowed_fields={"$inflow"})
    assert ce_custom.fields_used == frozenset({"$inflow"})
    assert ce_custom.lookback == 5
    with pytest.raises(UnsupportedFieldError):
        compile_expr("TS_MEAN($close, 5)", allowed_fields={"$inflow"})

    # Anti-lookahead still strictly enforced on custom fields
    with pytest.raises(LookaheadError):
        compile_expr("DELAY($inflow, -1)", allowed_fields={"$inflow"})

    arr = np.ones((10, 4), dtype=np.float32) * 3.0
    out = evaluate_expr("TS_SUM($inflow, 3)", {"$inflow": arr}, allowed_fields={"$inflow"})
    assert out.shape == (10, 4)
    assert np.isclose(out[-1, 0], 9.0)


def test_generic_panel_eval_roundtrip_and_builders(tmp_path):
    panel = _make_cashflow_panel(T=25, N=50)
    assert panel.shape == (25, 50)
    assert "$inflow" in panel.allowed_fields
    assert "$outflow" in panel.allowed_fields

    vec = panel.evaluate_at("DECAYLINEAR($inflow, 10) / (TS_MEAN($outflow, 10) + 1)", t=-1)
    assert vec.shape == (50,)
    assert np.isfinite(vec).all()

    batch = panel.evaluate_batch(
        [("f1", "TS_SUM($inflow, 5)"), ("f2", "TS_CORR($inflow, $outflow, 10)")],
        t=-1,
    )
    assert set(batch.keys()) == {"f1", "f2"}
    assert batch["f1"].shape == (50,)

    # Save & reload npz round-trip
    npz_path = panel.save_npz(tmp_path / "panel.npz")
    reloaded = GenericPanel.load_npz(npz_path)
    assert reloaded.shape == panel.shape
    assert reloaded.allowed_fields == panel.allowed_fields
    assert reloaded.meta["domain"] == "enterprise_cashflow"
    np.testing.assert_allclose(reloaded.fields["$inflow"], panel.fields["$inflow"])

    # from_long_arrays builder
    ti = np.array([0, 1, 2, 2])
    ei = np.array([0, 1, 0, 2])
    vals = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float32)
    lp = GenericPanel.from_long_arrays(
        time_index=np.array([20250101, 20250102, 20250103]),
        entities=np.array(["A", "B", "C"]),
        field_coords={"inflow": (ti, ei, vals)},
    )
    assert lp.fields["$inflow"][2, 2] == 40.0
    assert lp.fields["$inflow"][0, 1] == 0.0
    assert "$inflow" in lp.describe_fields()

    # from_market_panel duck-typed adapter
    fake_mp = SimpleNamespace(
        dates=panel.time_index,
        symbols=panel.entities,
        fields={"$close": panel.fields["$inflow"], "$volume": panel.fields["$outflow"], "factor": np.ones((25, 50))},
        meta={"source": "unit_test"},
    )
    gp = GenericPanel.from_market_panel(fake_mp)
    assert gp.allowed_fields == frozenset({"$close", "$volume"})
    assert "$close" in gp.level_fields


def test_cross_section_evaluator_train_mask_isolation():
    panel = _make_cashflow_panel(T=30, N=200, seed=11)
    train_mask = np.zeros(200, dtype=bool)
    train_mask[:150] = True

    base_scale = panel.evaluate_at("TS_SUM($inflow, 15)", t=-1).astype(np.float64)
    rng = np.random.default_rng(11)
    # Construct target where ratio correlates strongly with recent momentum on train,
    # and deliberately corrupt test rows with NaN / extreme values to verify isolation.
    mom = panel.evaluate_at("TS_MEAN($inflow, 5) / (TS_MEAN($inflow, 20) + 1)", t=-1).astype(np.float64)
    y_in = np.maximum(base_scale * (1.0 + 0.5 * (mom - 1.0) + rng.normal(0, 0.05, size=200)), 1.0)
    y_in[~train_mask] = np.nan

    ev = CrossSectionEvaluator(
        targets={"inflow": y_in},
        primary_target="inflow",
        train_mask=train_mask,
        base_scales={"inflow": base_scale},
        min_coverage=0.9,
        min_abs_rank_ic=0.10,
    )
    assert isinstance(ev, FactorEvaluator)

    results = evaluate_expressions(
        panel,
        [
            ("good_mom", "TS_MEAN($inflow, 5) / (TS_MEAN($inflow, 20) + 1)"),
            ("bad_field", "TS_MEAN($nonexistent, 5)"),
        ],
        ev,
        t=-1,
    )
    assert results[0].passed is True
    assert results[0].primary_metric > 0.3
    assert results[0].metrics["ratio_rank_ic_inflow"] > 0.3
    assert results[1].passed is False
    assert "unsupported_field" in results[1].reason


def test_wmape_and_panel_rank_ic_evaluators():
    yt = np.array([100.0, 200.0, 300.0, 400.0])
    yp = np.array([110.0, 180.0, 300.0, 370.0])
    # |10| + |20| + |0| + |30| = 60; sum(yt) = 1000 -> 0.06
    assert math.isclose(wmape(yt, yp), 0.06, rel_tol=1e-9)
    wi, wo, tot = dual_wmape(yt, yp, yt, yt)
    assert math.isclose(wi, 0.06) and math.isclose(wo, 0.0) and math.isclose(tot, 0.03)

    ev_w = WMAPEMarginalEvaluator(y_true=yt, baseline_wmape=0.10, min_improvement=0.02)
    res_w = ev_w.evaluate(yp, name="cand_pred")
    assert res_w.passed is True
    assert math.isclose(res_w.metrics["wmape_gain"], 0.04, rel_tol=1e-9)

    # PanelRankICEvaluator on synthetic (T=80, N=60) signal
    rng = np.random.default_rng(42)
    T, N = 80, 60
    dates = np.arange(np.datetime64("2024-01-01"), np.datetime64("2024-01-01") + np.timedelta64(T, "D"))
    sig = rng.normal(0, 1, size=(T, N))
    lbl = 0.25 * sig + rng.normal(0, 1, size=(T, N))
    ev_p = PanelRankICEvaluator(
        label=lbl,
        dates=dates,
        min_coverage=0.9,
        min_abs_nwt=3.0,
        min_same_year=0.5,
        min_abs_mono=0.5,
        min_entities=30,
        n_groups=5,
    )
    res_p = ev_p.evaluate(sig, name="strong_sig")
    assert res_p.passed is True
    assert res_p.primary_metric > 5.0


def test_generic_gacha_engine_end_to_end():
    from alphalab.gacha import GenericGachaEngine
    from alphalab.gacha.templates import ParamTemplate

    panel = _make_cashflow_panel(T=30, N=180, seed=21)
    train_mask = np.zeros(180, dtype=bool)
    train_mask[:140] = True
    base_scale = panel.evaluate_at("TS_SUM($inflow, 15)", t=-1).astype(np.float64)
    mom = panel.evaluate_at("TS_MEAN($inflow, 5) / (TS_MEAN($inflow, 20) + 1)", t=-1).astype(np.float64)
    rng = np.random.default_rng(21)
    y_in = np.maximum(base_scale * (1.0 + 0.6 * (mom - 1.0) + rng.normal(0, 0.05, size=180)), 1.0)
    y_in[~train_mask] = np.nan

    ev = CrossSectionEvaluator(
        targets={"inflow": y_in},
        primary_target="inflow",
        train_mask=train_mask,
        base_scales={"inflow": base_scale},
        min_coverage=0.9,
        min_abs_rank_ic=0.05,
    )
    engine = GenericGachaEngine(
        panel=panel,
        evaluator=ev,
        islands=("trend", "stability"),
        tracks=("inflow",),
        t=-1,
        dedup_mask=train_mask,
        max_per_cell=2,
        max_d2_cosine=0.95,
    )
    templates = [
        ParamTemplate("TS_MEAN($inflow, {W1}) / (TS_MEAN($inflow, 20) + 1)", {"W1": [3, 5, 10]}, "trend", "inflow"),
        ParamTemplate("TS_MEAN($inflow, 5) / (TS_MEAN($inflow, 20) + 1)", {}, "trend", "inflow"),
        ParamTemplate("DELAY($inflow, -1)", {}, "stability", "inflow"),
    ]
    res = engine.run_templates(templates)
    assert res.n_expanded == 5
    assert res.n_dedup_d0 >= 1
    assert res.n_errors == 1
    assert res.n_elites >= 1
    feats = engine.elite_features()
    assert len(feats) == res.n_elites
    for v in feats.values():
        assert v.shape == (180,)

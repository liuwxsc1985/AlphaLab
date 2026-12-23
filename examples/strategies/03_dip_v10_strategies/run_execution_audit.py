"""Reprice frozen strategy candidates and export a separate execution audit."""
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import run_dual_core_v10_frontier as dual
import run_etf_rotation_v6_macro as etf
import run_pit_v9_apex_and_stress as stocks

REPORTS = Path(__file__).resolve().parent / "reports"
OUT = REPORTS / "execution_audit"
WINDOWS = {
    "full": ("2019-01-02", "2026-11-26"),
    "IS": ("2019-01-02", "2023-12-31"),
    "historical_validation": ("2024-01-01", "2026-11-26"),
}


def replay_etf(targets, close, opening, dates, cost, ledger=None):
    """Keep stale closes for marks. Only an observed execution quote can fill."""
    marks = close.reindex(dates).ffill()
    opening = opening.reindex(dates)
    cash = 1.0
    shares = pd.Series(0.0, index=close.columns)
    nav, weights, turnover = [], [], []
    target = None
    for i, day in enumerate(dates):
        trades = 0.0
        signal = dates[i - 1] if i else None
        if signal is not None and targets.get(signal) is not None:
            target = pd.Series(targets[signal], dtype=float).reindex(shares.index, fill_value=0)
            target_signal = signal
        if target is not None:
            quotes = opening.loc[day]
            valid = quotes.gt(0) & np.isfinite(quotes)
            previous = marks.iloc[i - 1]
            value = shares * quotes.where(valid, previous)
            equity = cash + value.sum()
            delta = target * equity - value.fillna(0.0)
            if ledger is not None:
                for code in delta.index[~valid & delta.abs().gt(1e-12)]:
                    ledger.append(dict(date=day, signal=target_signal, code=code,
                                       status="missing_quote", side="buy" if delta[code] > 0 else "sell"))
            sell = delta.clip(upper=0).where(valid, 0.0)
            cash -= sell.sum() * (1 - cost)
            buy = delta.clip(lower=0).where(valid, 0.0)
            required = buy.sum() * (1 + cost)
            if required:
                buy *= min(1.0, cash / required)
            cash -= buy.sum() * (1 + cost)
            filled = sell + buy
            shares += (filled / quotes.where(valid)).fillna(0)
            trades = float(filled.abs().sum() / equity)
            if ledger is not None:
                for code, value in filled[filled.abs().gt(1e-12)].items():
                    ledger.append(dict(date=day, signal=target_signal, code=code, status="filled",
                                       side="buy" if value > 0 else "sell", price=quotes[code],
                                       shares=abs(value) / quotes[code], fee=abs(value) * cost))
            if not (~valid & delta.abs().gt(1e-12)).any():
                target = None
        invested = shares * marks.loc[day]
        equity = cash + invested.sum()
        assert cash >= -1e-12 and shares.min() >= -1e-12 and equity > 0
        nav.append(equity)
        weights.append(invested.fillna(0.0) / equity)
        turnover.append(trades)
    return (pd.Series(nav, index=dates), pd.DataFrame(weights, index=dates),
            pd.Series(turnover, index=dates))


def stock_runs(curves, turns, orders):
    cx = stocks.core.Context()
    inputs = stocks.v6.build_inputs(cx)
    panels, pool = inputs["panels"], cx.pool
    block = inputs["block"]["base"]
    z, neutral = stocks.v4.zscore_panel, stocks.v4.neutral
    score = 0.85 * neutral(z(inputs["scores"][stocks.v6.F1], pool))
    score += 0.15 * neutral(z(np.clip(panels["DY_TTM"], 0, 0.12), pool))
    accruals = stocks.v8.qic.build_factors(cx, panels, pool)[0]["accruals"]
    for name, delta, quantile, _ in stocks.STRATS[:5]:
        if name == stocks.CHAMP_POOL[0]:
            continue
        veto = block if quantile is None else block | stocks.v8.make_veto(
            accruals, pool, block, "high", quantile)[0]
        sim = stocks.ApexSim(cx, name, score, veto, dict(stocks.ve.BASE_CFG, **delta))
        for scenario, mode, conservative, multiplier in (
            ("corrected", "t1_open", False, 1),
            ("conservative", "t1_open", True, 1),
            ("cost_050", "t1_open", False, 0.005 / 0.0031),
            ("cost_070", "t1_open", False, 0.007 / 0.0031),
            ("t1_close", "t1_close", False, 1),
            ("t2_open", "t2_open", False, 1),
        ):
            bt = stocks.ve.V9PortfolioSim.run(sim, mode, conservative,
                                                0.0013 * multiplier, 0.0018 * multiplier)
            curves[scenario, name] = bt["nav"].reindex(cx.bt_dates)
            turns[scenario, name] = bt["turn_series"]
            orders.extend(dict(strategy=name, scenario=scenario, **order) for order in bt["orders"])
            if scenario == "corrected":
                pd.DataFrame(bt["trades"]).to_csv(OUT / f"{name}_trades.csv", index=False)
    return pd.DatetimeIndex(cx.bt_dates)


def etf_runs(dates, curves, turns, orders):
    close, opening = etf.v4.load_all_etf_data()
    elig, _ = etf.v3.build_eligibility(close, dates)
    baseline = etf.v4.reproduce_v3_baseline(dates, close, opening, elig)
    sig = etf.v5.signal_frames(close, dates)
    sig["lr"] = np.log(sig["px"]).diff()
    for scenario, cost in (("corrected", 0.0006), ("conservative", 0.0006),
                           ("cost_050", 0.0015), ("cost_070", 0.0015)):
        def simulate(targets, _close, _open, calendar):
            return replay_etf(targets, close, opening, calendar, cost)

        with patch.object(etf.base, "backtest", simulate):
            m1 = etf.build_erc_targets(dates, elig, sig, deadband=True,
                                       close_filled=close, open_filled=opening)
        for name, targets in (("ETF_V3_CorrPen_VolTarget", baseline["targets"]),
                              ("M1_AllWeather_ERC", m1)):
            ledger = []
            nav, _, turn = replay_etf(targets, close, opening, dates, cost, ledger)
            nav.index = turn.index = dates.strftime("%Y-%m-%d")
            curves[scenario, name], turns[scenario, name] = nav, turn
            orders.extend(dict(strategy=name, scenario=scenario, **order) for order in ledger)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    curves, turns, orders = {}, {}, []
    dates = stock_runs(curves, turns, orders)
    etf_runs(dates, curves, turns, orders)
    for scenario in ("corrected", "conservative", "cost_050", "cost_070"):
        for name, equity, fund in (
            (dual.STRATS[0], stocks.BASE_NAME, "ETF_V3_CorrPen_VolTarget"),
            (dual.STRATS[4], "V8_AccrualsVeto15", "M1_AllWeather_ERC"),
        ):
            legs = [curves[scenario, equity], curves[scenario, fund]]
            weight = dual.rp_blend_weight(*(leg.pct_change() for leg in legs))
            target = np.column_stack([weight, 1 - weight])
            nav, actual, _ = dual.composite_nav_multi(
                legs, target, dual.rebal_flags(len(weight)), weight.index)
            curves[scenario, name] = nav
            previous = actual[:-1] * np.column_stack([leg.pct_change().iloc[1:] + 1 for leg in legs])
            previous /= previous.sum(axis=1, keepdims=True)
            traded = np.abs(target[1:] - previous).sum(axis=1) * dual.rebal_flags(len(weight))[1:]
            turns[scenario, name] = pd.Series(np.r_[0, traded], index=weight.index)
    for file in ("v9_apex_stress_navs.csv", "v10_etf_v6_navs.csv", "v10_dualcore_frontier_navs.csv"):
        old = pd.read_csv(REPORTS / file, index_col="date")
        for column in old:
            name = column.removeprefix("nav_")
            if ("corrected", name) in curves:
                curves["legacy", name] = old[column]
    rows, yearly = [], []
    for (scenario, name), nav in curves.items():
        for window, (start, end) in WINDOWS.items():
            stats = dual.window_stats(nav, start, end)
            stats.pop("yearly_returns")
            turn = turns.get((scenario, name))
            if turn is not None:
                stats["one_way_turnover"] = turn.loc[start:end].sum() * 126 / len(nav.loc[start:end])
            rows.append(dict(scenario=scenario, strategy=name, window=window, **stats))
        daily = nav.pct_change().fillna(0)
        for year, group in daily.groupby(daily.index.str[:4]):
            yearly.append(dict(scenario=scenario, strategy=name, year=year,
                               return_net=(1 + group).prod() - 1))
    metrics = pd.DataFrame(rows)
    fields = ["total_return", "annualized_return", "max_drawdown", "sharpe"]
    old = metrics[metrics.scenario.eq("legacy")].set_index(["strategy", "window"])
    for field in fields:
        metrics["delta_" + field] = [
            value - old.at[(name, window), field] for value, name, window in
            zip(metrics[field], metrics.strategy, metrics.window)]
    metrics.to_csv(OUT / "metrics.csv", index=False)
    pd.DataFrame(yearly).to_csv(OUT / "yearly_returns.csv", index=False)
    pd.DataFrame({f"{case}__{name}": nav for (case, name), nav in curves.items()}).to_csv(OUT / "nav.csv")
    ledger = pd.DataFrame(orders)
    ledger.to_csv(OUT / "orders.csv", index=False)
    ledger.groupby(["scenario", "strategy", "status"]).size().rename("attempts").to_csv(OUT / "coverage.csv")
    (OUT / "assumptions.json").write_text(json.dumps({
        "windows": WINDOWS, "stock_fees": [0.0013, 0.0018], "etf_fee": 0.0006,
        "stress_etf_fee": 0.0015, "dual_fee": dual.COST_ONE_SIDE,
        "stock_limit_proxy": "Adjusted execution price versus prior adjusted close, 9.5/19.5%; conservative 4.5%",
        "etf": "observed opening prices; no intraday queue or price-limit metadata",
        "dual": "sleeve NAV transfers", "historical_validation": "previously used for model selection",
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()

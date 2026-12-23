"""Market data loader, alignment to (T, N) matrices, universe masks, and forward labels."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import bottleneck as bn
import numpy as np
import polars as pl

from alphalab.config import load_research_config


@dataclass
class MarketPanel:
    dates: np.ndarray            # (T,) datetime64[D]
    date_ints: np.ndarray        # (T,) int32 YYYYMMDD
    years: np.ndarray            # (T,) int16
    symbols: np.ndarray          # (N,) str
    boards: np.ndarray           # (N,) str
    list_dates: np.ndarray       # (N,) datetime64[D]
    fields: dict[str, np.ndarray]  # '$open', '$high', '$low', '$close', '$vwap', '$volume', '$amount', '$return', 'factor'
    raw_open: np.ndarray         # (T, N) float32
    raw_high: np.ndarray         # (T, N) float32
    raw_low: np.ndarray          # (T, N) float32
    raw_close: np.ndarray        # (T, N) float32
    raw_vwap: np.ndarray         # (T, N) float32
    up_limit: np.ndarray         # (T, N) float32
    down_limit: np.ndarray       # (T, N) float32
    limit_source: np.ndarray     # (T, N) int8 (0=none, 1=vendor, 2=derived)
    limit_is_5pct: np.ndarray    # (T, N) bool
    limit_anomaly: np.ndarray    # (T, N) bool
    is_suspended: np.ndarray     # (T, N) bool
    amount_cny: np.ndarray       # (T, N) float64
    total_mv: np.ndarray         # (T, N) float64 (10k CNY from Tushare daily_basic)
    circ_mv: np.ndarray          # (T, N) float64
    valid_days_cum: np.ndarray   # (T, N) int32 cumulative trading days since first appearance
    adv20: np.ndarray            # (T, N) float64 trailing 20d avg amount_cny
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def shape(self) -> tuple[int, int]:
        return (len(self.dates), len(self.symbols))

    @property
    def T(self) -> int:
        return len(self.dates)

    @property
    def N(self) -> int:
        return len(self.symbols)

    def date_to_idx(self, d: str | dt.date) -> int:
        target = np.datetime64(d, "D")
        return int(np.searchsorted(self.dates, target, side="left"))

    def slice_dates(self, start: str | dt.date, end: str | dt.date) -> slice:
        """Left-closed right-open [start, end) slice; strictly raises on invalid/empty."""
        if not isinstance(start, (str, dt.date)) or not isinstance(end, (str, dt.date)):
            raise ValueError(f"slice_dates requires str or date bounds, got {type(start)}, {type(end)}")
        s_dt = np.datetime64(start, "D")
        e_dt = np.datetime64(end, "D")
        if s_dt >= e_dt:
            raise ValueError(f"Invalid date range [{start}, {end}): start must be < end")
        i0 = int(np.searchsorted(self.dates, s_dt, side="left"))
        i1 = int(np.searchsorted(self.dates, e_dt, side="left"))
        if i1 <= i0:
            raise ValueError(f"Empty date slice for [{start}, {end}) within {self.dates[0]}..{self.dates[-1]}")
        return slice(i0, i1)


def to_cents(arr: np.ndarray) -> np.ndarray:
    """Convert CNY float price array to int64 cents (-1 where NaN/non-positive)."""
    out = np.full(arr.shape, -1, dtype=np.int64)
    ok = np.isfinite(arr) & (arr > 0)
    out[ok] = np.floor(arr[ok].astype(np.float64) * 100.0 + 0.5).astype(np.int64)
    return out


def compute_adv(amount_cny: np.ndarray, is_suspended: np.ndarray, window: int = 20) -> np.ndarray:
    """Strictly causal trailing mean of amount_cny over non-suspended days inside calendar window."""
    amt = np.where(is_suspended | (~np.isfinite(amount_cny)), np.nan, amount_cny).astype(np.float64)
    # Require at least half window valid or min_count=10 for stable liquidity measure
    min_cnt = min(window, max(1, window // 2))
    return bn.move_mean(amt, window=window, min_count=min_cnt, axis=0)


def load_market_panel(
    cfg: dict[str, Any] | None = None,
    *,
    start: str | None = None,
    end: str | None = None,
    exclude_boards: list[str] | None = None,
) -> MarketPanel:
    """Load yearly Parquet files into an aligned MarketPanel."""
    cfg = cfg or load_research_config()
    data_root = Path(cfg["paths"]["data_root"])
    market_dir = data_root / "market"
    ref_dir = data_root / "reference"
    status_dir = ref_dir / "market_status"

    load_start = start or cfg["data"]["load_start"]
    load_end = end or cfg["data"]["load_end"]
    s_date = dt.date.fromisoformat(load_start)
    e_date = dt.date.fromisoformat(load_end)
    excl = set(exclude_boards if exclude_boards is not None else cfg["data"].get("exclude_boards", ["BJ"]))
    excl.add("INDEX")

    sec_df = pl.read_parquet(ref_dir / "security.parquet").filter(~pl.col("board").is_in(list(excl))).sort("symbol")
    cal_df = pl.read_parquet(ref_dir / "calendar.parquet").filter(
        (pl.col("date") >= s_date) & (pl.col("date") <= e_date)
    ).sort("date")

    dates_np = cal_df["date"].to_numpy().astype("datetime64[D]")
    years_np = cal_df["year"].to_numpy().astype(np.int16)
    date_ints = (
        cal_df["date"].dt.year().cast(pl.Int32) * 10000
        + cal_df["date"].dt.month().cast(pl.Int32) * 100
        + cal_df["date"].dt.day().cast(pl.Int32)
    ).to_numpy()

    symbols_np = sec_df["symbol"].to_numpy().astype(str)
    boards_np = sec_df["board"].to_numpy().astype(str)
    list_dates_np = sec_df["list_date"].to_numpy().astype("datetime64[D]")

    T = len(dates_np)
    N = len(symbols_np)
    sym_to_col = {s: i for i, s in enumerate(symbols_np)}
    date_to_row = {int(d): i for i, d in enumerate(cal_df["date"].cast(pl.Int32).to_numpy())}

    def alloc_f32() -> np.ndarray:
        return np.full((T, N), np.nan, dtype=np.float32)

    def alloc_f64() -> np.ndarray:
        return np.full((T, N), np.nan, dtype=np.float64)

    open_adj = alloc_f32()
    high_adj = alloc_f32()
    low_adj = alloc_f32()
    close_adj = alloc_f32()
    vwap_adj = alloc_f32()
    volume_adj = alloc_f32()
    factor = alloc_f32()
    raw_open = alloc_f32()
    raw_high = alloc_f32()
    raw_low = alloc_f32()
    raw_close = alloc_f32()
    raw_vwap = alloc_f32()
    amount_cny = alloc_f64()
    is_suspended = np.ones((T, N), dtype=bool)

    up_limit = alloc_f32()
    down_limit = alloc_f32()
    limit_source = np.zeros((T, N), dtype=np.int8)
    limit_is_5pct = np.zeros((T, N), dtype=bool)
    limit_anomaly = np.zeros((T, N), dtype=bool)
    total_mv = alloc_f64()
    circ_mv = alloc_f64()

    y_min, y_max = s_date.year, e_date.year
    sym_map_df = pl.DataFrame({"symbol": symbols_np, "col_idx": np.arange(N, dtype=np.int32)})
    date_map_df = pl.DataFrame({"date": cal_df["date"], "row_idx": np.arange(T, dtype=np.int32)})

    for y in range(y_min, y_max + 1):
        mp = market_dir / f"{y}.parquet"
        if not mp.exists():
            continue
        df = (
            pl.read_parquet(mp)
            .filter((pl.col("date") >= s_date) & (pl.col("date") <= e_date))
            .join(sym_map_df, on="symbol", how="inner")
            .join(date_map_df, on="date", how="inner")
        )
        if df.height == 0:
            continue
        r = df["row_idx"].to_numpy()
        c = df["col_idx"].to_numpy()

        open_adj[r, c] = df["open_adj"].to_numpy()
        high_adj[r, c] = df["high_adj"].to_numpy()
        low_adj[r, c] = df["low_adj"].to_numpy()
        close_adj[r, c] = df["close_adj"].to_numpy()
        vwap_adj[r, c] = df["vwap_adj"].to_numpy()
        fac_vals = df["factor"].to_numpy()
        factor[r, c] = fac_vals
        raw_open[r, c] = df["open_raw"].to_numpy()
        raw_high[r, c] = df["high_raw"].to_numpy()
        raw_low[r, c] = df["low_raw"].to_numpy()
        raw_close[r, c] = df["close_raw"].to_numpy()
        raw_vwap[r, c] = df["vwap_raw"].to_numpy()
        amt_vals = df["amount_cny"].to_numpy()
        amount_cny[r, c] = amt_vals
        # Recover qlib normalized volume = volume_shares / (100 * factor) so 219 expressions keep exact semantics
        vol_sh = df["volume_shares"].to_numpy().astype(np.float64)
        susp = df["is_suspended"].to_numpy()
        is_suspended[r, c] = susp
        with np.errstate(divide="ignore", invalid="ignore"):
            v_qlib = np.where((~susp) & np.isfinite(fac_vals) & (fac_vals > 0), vol_sh / (100.0 * fac_vals.astype(np.float64)), np.nan)
        volume_adj[r, c] = v_qlib.astype(np.float32)

        sp = status_dir / f"{y}.parquet"
        if sp.exists():
            sdf = (
                pl.read_parquet(
                    sp,
                    columns=[
                        "date",
                        "symbol",
                        "up_limit",
                        "down_limit",
                        "limit_source",
                        "limit_is_5pct",
                        "limit_anomaly",
                        "total_mv",
                        "circ_mv",
                    ],
                )
                .filter((pl.col("date") >= s_date) & (pl.col("date") <= e_date))
                .join(sym_map_df, on="symbol", how="inner")
                .join(date_map_df, on="date", how="inner")
            )
            if sdf.height > 0:
                sr = sdf["row_idx"].to_numpy()
                sc = sdf["col_idx"].to_numpy()
                up_limit[sr, sc] = sdf["up_limit"].to_numpy()
                down_limit[sr, sc] = sdf["down_limit"].to_numpy()
                ls = sdf["limit_source"].to_numpy()
                ls_code = np.zeros(len(ls), dtype=np.int8)
                ls_code[ls == "vendor"] = 1
                ls_code[ls == "derived"] = 2
                limit_source[sr, sc] = ls_code
                limit_is_5pct[sr, sc] = sdf["limit_is_5pct"].to_numpy()
                limit_anomaly[sr, sc] = sdf["limit_anomaly"].to_numpy()
                total_mv[sr, sc] = sdf["total_mv"].to_numpy()
                circ_mv[sr, sc] = sdf["circ_mv"].to_numpy()

    # $return = adj_close[t] / adj_close[t-1] - 1 (matches QuantaAlpha custom_factor_calculator.py)
    ret = alloc_f32()
    with np.errstate(divide="ignore", invalid="ignore"):
        prev_c = close_adj[:-1]
        cur_c = close_adj[1:]
        r_vals = np.where(np.isfinite(prev_c) & (prev_c > 0) & np.isfinite(cur_c), cur_c / prev_c - 1.0, np.nan)
    ret[1:] = r_vals.astype(np.float32)

    # Also compute true valid trading days since first appearance (strictly causal)
    # Note: for stocks listed before load_start, add approx elapsed pre-load trading days via list_date
    valid_flag = (~is_suspended) & np.isfinite(close_adj)
    valid_days_cum = np.cumsum(valid_flag, axis=0, dtype=np.int32)
    # Stocks listed well before load_start already satisfy min_list_days=120
    pre_listed = list_dates_np < (dates_np[0] - np.timedelta64(240, "D"))
    valid_days_cum[:, pre_listed] += 250

    adv20 = compute_adv(amount_cny, is_suspended, window=int(cfg["universe"]["amount_window"]))

    fields = {
        "$open": open_adj,
        "$high": high_adj,
        "$low": low_adj,
        "$close": close_adj,
        "$vwap": vwap_adj,
        "$volume": volume_adj,
        "$amount": (amount_cny / 1000.0).astype(np.float32),
        "$return": ret,
        "factor": factor,
    }

    return MarketPanel(
        dates=dates_np,
        date_ints=date_ints,
        years=years_np,
        symbols=symbols_np,
        boards=boards_np,
        list_dates=list_dates_np,
        fields=fields,
        raw_open=raw_open,
        raw_high=raw_high,
        raw_low=raw_low,
        raw_close=raw_close,
        raw_vwap=raw_vwap,
        up_limit=up_limit,
        down_limit=down_limit,
        limit_source=limit_source,
        limit_is_5pct=limit_is_5pct,
        limit_anomaly=limit_anomaly,
        is_suspended=is_suspended,
        amount_cny=amount_cny,
        total_mv=total_mv,
        circ_mv=circ_mv,
        valid_days_cum=valid_days_cum,
        adv20=adv20,
        meta={"load_start": load_start, "load_end": load_end, "exclude_boards": sorted(excl)},
    )


def build_universe_mask(
    panel: MarketPanel,
    *,
    mode: str = "U1",
    min_list_days: int = 120,
    min_amount_pct: float = 0.20,
    min_amount_cny: float = 20_000_000.0,
    u2_top_n: int = 1000,
    exclude_st_proxy: bool = False,
) -> np.ndarray:
    """Strictly causal universe mask at close of day T.

    Never uses T+1 suspension, limit-up/down, or future return!
    Modes:
      - 'U1': relative liquidity (drop bottom min_amount_pct of adv20 cross-sectionally each day)
      - 'U1_fixed20m': absolute adv20 >= min_amount_cny
      - 'U2': top u2_top_n stocks inside U1 by adv20
    """
    is_ash = (panel.boards != "BJ") & (panel.boards != "INDEX")
    base = (
        is_ash[None, :]
        & (~panel.is_suspended)
        & np.isfinite(panel.fields["$close"])
        & (panel.valid_days_cum >= min_list_days)
        & np.isfinite(panel.adv20)
        & (panel.adv20 > 0)
    )
    if exclude_st_proxy:
        base &= ~panel.limit_is_5pct

    if mode == "U1_fixed20m":
        return base & (panel.adv20 >= min_amount_cny)

    # Cross-sectional relative liquidity threshold per day T (strictly same-day info)
    T, N = panel.shape
    u1 = np.zeros((T, N), dtype=bool)
    for t in range(T):
        b = base[t]
        cnt = int(b.sum())
        if cnt == 0:
            continue
        vals = panel.adv20[t, b]
        if mode == "U1":
            thresh = float(np.quantile(vals, min_amount_pct))
            u1[t, b] = vals >= thresh
        elif mode == "U2":
            k = min(u2_top_n, cnt)
            if k == cnt:
                u1[t, b] = True
            else:
                # Partition to find k-th largest
                thresh = float(np.partition(vals, cnt - k)[cnt - k])
                u1[t, b] = vals >= thresh
        else:
            raise ValueError(f"Unknown universe mode: {mode}")
    return u1


def make_forward_labels(panel: MarketPanel, horizon: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute y_t^(H) = open_adj[t+1+H] / open_adj[t+1] - 1.

    Returns:
      y: (T, N) float32 forward return
      entry_idx: (T,) int32 index of entry day (t+1, clipped at T-1 with invalid marked -1)
      label_end_idx: (T,) int32 index of exit day (t+1+H, -1 if out of bounds)
    """
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    open_adj = panel.fields["$open"]
    T, N = open_adj.shape
    y = np.full((T, N), np.nan, dtype=np.float32)
    entry_idx = np.full(T, -1, dtype=np.int32)
    label_end_idx = np.full(T, -1, dtype=np.int32)

    valid_t = max(0, T - 1 - horizon)
    if valid_t > 0:
        p_in = open_adj[1 : 1 + valid_t]
        p_out = open_adj[1 + horizon : 1 + horizon + valid_t]
        with np.errstate(divide="ignore", invalid="ignore"):
            ret = np.where(np.isfinite(p_in) & (p_in > 0) & np.isfinite(p_out), p_out / p_in - 1.0, np.nan)
        y[:valid_t] = ret.astype(np.float32)
        entry_idx[:valid_t] = np.arange(1, 1 + valid_t, dtype=np.int32)
        label_end_idx[:valid_t] = np.arange(1 + horizon, 1 + horizon + valid_t, dtype=np.int32)
    return y, entry_idx, label_end_idx


def attach_v2_fields(panel: MarketPanel, cfg: dict[str, Any] | None = None) -> list[str]:
    """Attach V2 strict-PIT financial, valuation, moneyflow, margin & northbound fields to panel.fields in place.

    Only reads years covered by `panel.years` so memory stays bounded.
    Returns list of newly attached field names.
    """
    cfg = cfg or load_research_config()
    data_root = Path(cfg["paths"]["data_root"])
    extra_dir = data_root / "extra"
    pit_dir = data_root / "pit_daily"

    T, N = panel.shape
    years = sorted(set(int(y) for y in np.unique(panel.years)))
    date_to_row = {int(d): i for i, d in enumerate(panel.date_ints)}
    sym_to_col = {str(s): j for j, s in enumerate(panel.symbols)}

    def _alloc() -> np.ndarray:
        return np.full((T, N), np.nan, dtype=np.float32)

    def _scatter_df(df: pl.DataFrame, col_targets: dict[str, np.ndarray]) -> None:
        if df.is_empty():
            return
        d_ints = (
            df["date"].dt.year().cast(pl.Int32) * 10000
            + df["date"].dt.month().cast(pl.Int32) * 100
            + df["date"].dt.day().cast(pl.Int32)
        ).to_numpy()
        syms = df["symbol"].to_list()
        rows = np.fromiter((date_to_row.get(int(d), -1) for d in d_ints), dtype=np.int32, count=len(d_ints))
        cols = np.fromiter((sym_to_col.get(str(s), -1) for s in syms), dtype=np.int32, count=len(syms))
        ok = (rows >= 0) & (cols >= 0)
        if not np.any(ok):
            return
        r_ok = rows[ok]
        c_ok = cols[ok]
        for col_name, arr in col_targets.items():
            if col_name in df.columns:
                vals = df[col_name].cast(pl.Float32, strict=False).to_numpy()
                arr[r_ok, c_ok] = vals[ok]

    # 1. Extra daily_basic + moneyflow + margin
    extra_cols = [
        "pe_ttm", "pb", "ps_ttm", "dv_ttm", "turnover_rate", "volume_ratio",
        "mf_net_big", "mf_net_elg", "mf_net_sm", "mf_gross_amt2",
        "mg_rzye", "mg_rz_netbuy",
    ]
    extra_raw = {c: _alloc() for c in extra_cols}
    for y in years:
        fp = extra_dir / f"{y}.parquet"
        if not fp.exists():
            continue
        schema_names = set(pl.read_parquet_schema(fp).keys())
        read_cols = ["date", "symbol"] + [c for c in extra_cols if c in schema_names]
        _scatter_df(pl.read_parquet(fp, columns=read_cols), extra_raw)

    # 2. Strict PIT financials (pit_daily/YYYY.parquet, guaranteed ann_date < trade_date)
    pit_cols = [
        "roe_dt", "roa", "ocf_to_debt", "ocf_to_shortdebt",
        "debt_to_assets", "grossprofit_margin", "dt_netprofit_yoy",
        "total_assets", "goodwill", "n_cashflow_act", "n_income_attr_p",
    ]
    pit_raw = {c: _alloc() for c in pit_cols}
    for y in years:
        fp = pit_dir / f"{y}.parquet"
        if not fp.exists():
            continue
        schema_names = set(pl.read_parquet_schema(fp).keys())
        read_cols = ["date", "symbol"] + [c for c in pit_cols if c in schema_names]
        _scatter_df(pl.read_parquet(fp, columns=read_cols), pit_raw)

    # 3. Northbound hk_hold.parquet (strictly causal forward-fill up to 65 trading days)
    hk_ratio = _alloc()
    hk_fp = extra_dir / "hk_hold.parquet"
    if hk_fp.exists():
        s_dt = dt.date.fromisoformat(str(panel.dates[0]))
        e_dt = dt.date.fromisoformat(str(panel.dates[-1]))
        hk_df = pl.read_parquet(hk_fp, columns=["date", "symbol", "ratio"]).filter(
            (pl.col("date") >= s_dt) & (pl.col("date") <= e_dt)
        )
        _scatter_df(hk_df, {"ratio": hk_ratio})
        # Strictly causal forward fill (limit 65 trading days for post-Aug-2024 quarterly disclosures)
        last_val = np.full(N, np.nan, dtype=np.float32)
        age = np.full(N, 9999, dtype=np.int32)
        for t in range(T):
            row = hk_ratio[t]
            fin = np.isfinite(row)
            last_val[fin] = row[fin]
            age[fin] = 0
            miss = (~fin) & np.isfinite(last_val) & (age < 65)
            row[miss] = last_val[miss]
            age[~fin] += 1

    # Derive clean scale-free V2 ratio fields
    mv_cny = np.where(np.isfinite(panel.total_mv) & (panel.total_mv > 0), panel.total_mv * 10000.0, np.nan)
    cmv_cny = np.where(np.isfinite(panel.circ_mv) & (panel.circ_mv > 0), panel.circ_mv * 10000.0, np.nan)
    amt_cny = np.where(np.isfinite(panel.amount_cny) & (panel.amount_cny > 0), panel.amount_cny, np.nan)
    mf_denom = np.where(np.isfinite(extra_raw["mf_gross_amt2"]) & (extra_raw["mf_gross_amt2"] > 0), extra_raw["mf_gross_amt2"], np.nan)
    ta = np.where(np.isfinite(pit_raw["total_assets"]) & (pit_raw["total_assets"] > 0), pit_raw["total_assets"], np.nan)

    with np.errstate(divide="ignore", invalid="ignore"):
        v2_map: dict[str, np.ndarray] = {
            "$ep_ttm": np.where(np.isfinite(extra_raw["pe_ttm"]) & (extra_raw["pe_ttm"] > 0), 1.0 / extra_raw["pe_ttm"], np.nan).astype(np.float32),
            "$bp": np.where(np.isfinite(extra_raw["pb"]) & (extra_raw["pb"] > 0), 1.0 / extra_raw["pb"], np.nan).astype(np.float32),
            "$sp_ttm": np.where(np.isfinite(extra_raw["ps_ttm"]) & (extra_raw["ps_ttm"] > 0), 1.0 / extra_raw["ps_ttm"], np.nan).astype(np.float32),
            "$dv_ttm": np.where(np.isfinite(extra_raw["dv_ttm"]) & (extra_raw["dv_ttm"] >= 0), extra_raw["dv_ttm"], np.nan).astype(np.float32),
            "$turnover": extra_raw["turnover_rate"].astype(np.float32),
            "$volume_ratio": extra_raw["volume_ratio"].astype(np.float32),
            "$circ_mv": panel.circ_mv.astype(np.float32),
            "$roe_dt": pit_raw["roe_dt"],
            "$roa": pit_raw["roa"],
            "$ocf_to_debt": pit_raw["ocf_to_debt"],
            "$ocf_to_shortdebt": pit_raw["ocf_to_shortdebt"],
            "$debt_to_assets": pit_raw["debt_to_assets"],
            "$gpm": pit_raw["grossprofit_margin"],
            "$profit_yoy": pit_raw["dt_netprofit_yoy"],
            "$ocf_to_mv": (pit_raw["n_cashflow_act"] / mv_cny).astype(np.float32),
            "$accruals": ((pit_raw["n_income_attr_p"] - pit_raw["n_cashflow_act"]) / ta).astype(np.float32),
            "$goodwill_ratio": (pit_raw["goodwill"] / ta).astype(np.float32),
            "$mf_big_ratio": (extra_raw["mf_net_big"] / mf_denom).astype(np.float32),
            "$mf_elg_ratio": (extra_raw["mf_net_elg"] / mf_denom).astype(np.float32),
            "$mf_sm_ratio": (extra_raw["mf_net_sm"] / mf_denom).astype(np.float32),
            "$mg_rz_ratio": (extra_raw["mg_rzye"] / cmv_cny).astype(np.float32),
            "$mg_rz_net_ratio": (extra_raw["mg_rz_netbuy"] / amt_cny).astype(np.float32),
            "$hk_ratio": hk_ratio,
        }

    # Availability guard: margin detail is published after the close, so the two
    # margin ratio fields must be lagged by one trading day before any signal sees
    # them. apply_availability_guards never double-lags (already_lagged defaults empty).
    from alphalab.gacha.availability import apply_availability_guards

    panel.fields.update(v2_map)
    guarded, lagged_fields = apply_availability_guards(panel.fields)
    panel.fields.update(guarded)
    gacha_meta = panel.meta.setdefault("gacha", {})
    gacha_meta["lagged_fields"] = sorted(lagged_fields)
    gacha_meta["margin_leak_guard"] = "auto_lag=1d" if lagged_fields else "no_lag_needed"
    return sorted(v2_map.keys())

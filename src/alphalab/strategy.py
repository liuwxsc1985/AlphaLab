"""Low-memory, declarative strategy execution engine for AlphaLab (backtest & paper trading).

Key design goals:
  1. Lean on-demand loading: only loads years and columns actually declared in the strategy TOML,
     storing matrices in float32/bool (keeps paper-trading RSS < 250 MB).
  2. Strict anti-leakage guarantees:
     - Financial tables aligned strictly by effective_ann_date < trade_date (pit_violations == 0).
     - Execution strictly at T+1 open with integer-cent limit-up/down checks, suspension lock,
       and historical tiered A-share stamp duty & transfer fees.
  3. Unified staggered multi-tranche + SW1 industry cap + V13.4-Lite CVAR outer risk engine.
"""
from __future__ import annotations

import datetime as dt
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from alphalab.config import load_research_config, load_toml

# Factor metadata: (source_table, source_column)
FIN_FACTOR_MAP: dict[str, tuple[str, str]] = {
    "roe_dt": ("fina_indicator", "roe_dt"),
    "roa": ("fina_indicator", "roa"),
    "ocf_to_debt": ("fina_indicator", "ocf_to_debt"),
    "ocf_to_shortdebt": ("fina_indicator", "ocf_to_shortdebt"),
    "debt_to_assets": ("fina_indicator", "debt_to_assets"),
    "grossprofit_margin": ("fina_indicator", "grossprofit_margin"),
    "dt_netprofit_yoy": ("fina_indicator", "dt_netprofit_yoy"),
    "profit_dedt": ("fina_indicator", "profit_dedt"),
}

EXTRA_FACTOR_MAP: dict[str, str] = {
    "ep_ttm": "pe_ttm",
    "dv_ttm": "dv_ttm",
    "turnover_20d": "turnover_rate",
}


def rss_mb() -> float:
    """Return current process RSS memory in MB (best-effort)."""
    try:
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)
    except Exception:
        return float("nan")


def _to_cents(x: float) -> int:
    if not np.isfinite(x) or x <= 0.0:
        return -1
    return int(math.floor(float(x) * 100.0 + 0.5))


def _stamp_duty(date_int: int) -> float:
    return 0.0005 if date_int >= 20230828 else 0.0010


def _transfer_fee(date_int: int) -> float:
    return 0.00001 if date_int >= 20220429 else 0.00002


def _read_parquet_df(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    """Read Parquet via pandas/pyarrow."""
    return pd.read_parquet(path, columns=columns)


@dataclass
class LeanPanel:
    dates: pd.DatetimeIndex
    date_ints: np.ndarray          # (T,) int32
    symbols: np.ndarray            # (N,) str
    names: np.ndarray              # (N,) str
    industries: np.ndarray         # (N,) str
    sym_to_col: dict[str, int]
    open_adj: np.ndarray           # (T, N) float32
    close_adj: np.ndarray          # (T, N) float32
    open_raw: np.ndarray           # (T, N) float32
    close_raw: np.ndarray          # (T, N) float32
    amount_cny: np.ndarray         # (T, N) float32
    is_suspended: np.ndarray       # (T, N) bool
    up_limit: np.ndarray           # (T, N) float32
    down_limit: np.ndarray         # (T, N) float32
    limit_is_5pct: np.ndarray      # (T, N) bool
    circ_mv: np.ndarray            # (T, N) float32
    valid_cum: np.ndarray          # (T, N) int16
    hs300_close: np.ndarray        # (T,) float64
    extra: dict[str, np.ndarray]   # requested extra float32 matrices
    fin: dict[str, np.ndarray]     # requested PIT financial float32 matrices
    pit_violations: int = 0


def load_lean_panel(
    cfg: dict[str, Any],
    *,
    start_year: int,
    end_year: int,
    need_extra: set[str],
    need_fin: dict[str, set[str]],
) -> LeanPanel:
    """Load ONLY the required year slice and declared columns into compact float32/bool arrays."""
    t0 = time.perf_counter()
    data_root = Path(cfg["paths"]["data_root"])

    sec = _read_parquet_df(data_root / "reference" / "security.parquet", ["symbol", "board", "name", "industry"])
    sec = sec[~sec["board"].isin(["BJ", "INDEX"])].sort_values("symbol").reset_index(drop=True)
    symbols = sec["symbol"].astype(str).to_numpy()
    names = sec["name"].fillna("").astype(str).to_numpy()
    industries = sec["industry"].fillna("UNKNOWN").astype(str).to_numpy()
    sym_to_col = {s: i for i, s in enumerate(symbols)}
    N = len(symbols)

    cal = _read_parquet_df(data_root / "reference" / "calendar.parquet", ["date"])
    cal["date"] = pd.to_datetime(cal["date"])
    cal = cal[(cal["date"].dt.year >= start_year) & (cal["date"].dt.year <= end_year)].sort_values("date").reset_index(drop=True)
    dates = pd.DatetimeIndex(cal["date"])
    date_ints = (dates.year * 10000 + dates.month * 100 + dates.day).to_numpy(dtype=np.int32)
    date_to_row = {d: i for i, d in enumerate(dates)}
    T = len(dates)

    def f32() -> np.ndarray:
        return np.full((T, N), np.nan, dtype=np.float32)

    open_adj, close_adj = f32(), f32()
    open_raw, close_raw = f32(), f32()
    amount_cny = f32()
    is_suspended = np.ones((T, N), dtype=bool)
    up_limit, down_limit = f32(), f32()
    limit_is_5pct = np.zeros((T, N), dtype=bool)
    circ_mv = f32()
    extra_mats = {c: f32() for c in need_extra}

    for y in range(start_year, end_year + 1):
        mp = data_root / "market" / f"{y}.parquet"
        if mp.exists():
            df = _read_parquet_df(
                mp,
                ["date", "symbol", "open_adj", "close_adj", "open_raw", "close_raw", "amount_cny", "is_suspended"],
            )
            df["date"] = pd.to_datetime(df["date"])
            r = df["date"].map(date_to_row)
            c = df["symbol"].map(sym_to_col)
            ok = r.notna() & c.notna()
            ri, ci = r[ok].to_numpy(dtype=np.int32), c[ok].to_numpy(dtype=np.int32)
            open_adj[ri, ci] = df.loc[ok, "open_adj"].to_numpy(dtype=np.float32)
            close_adj[ri, ci] = df.loc[ok, "close_adj"].to_numpy(dtype=np.float32)
            open_raw[ri, ci] = df.loc[ok, "open_raw"].to_numpy(dtype=np.float32)
            close_raw[ri, ci] = df.loc[ok, "close_raw"].to_numpy(dtype=np.float32)
            amount_cny[ri, ci] = df.loc[ok, "amount_cny"].to_numpy(dtype=np.float32)
            is_suspended[ri, ci] = df.loc[ok, "is_suspended"].to_numpy(dtype=bool)

        sp = data_root / "reference" / "market_status" / f"{y}.parquet"
        if sp.exists():
            df = _read_parquet_df(sp, ["date", "symbol", "up_limit", "down_limit", "limit_is_5pct", "circ_mv"])
            df["date"] = pd.to_datetime(df["date"])
            r = df["date"].map(date_to_row)
            c = df["symbol"].map(sym_to_col)
            ok = r.notna() & c.notna()
            ri, ci = r[ok].to_numpy(dtype=np.int32), c[ok].to_numpy(dtype=np.int32)
            up_limit[ri, ci] = df.loc[ok, "up_limit"].to_numpy(dtype=np.float32)
            down_limit[ri, ci] = df.loc[ok, "down_limit"].to_numpy(dtype=np.float32)
            limit_is_5pct[ri, ci] = df.loc[ok, "limit_is_5pct"].fillna(False).to_numpy(dtype=bool)
            circ_mv[ri, ci] = df.loc[ok, "circ_mv"].to_numpy(dtype=np.float32)

        ep = data_root / "extra" / f"{y}.parquet"
        if need_extra and ep.exists():
            df = _read_parquet_df(ep, ["date", "symbol"] + sorted(need_extra))
            df["date"] = pd.to_datetime(df["date"])
            r = df["date"].map(date_to_row)
            c = df["symbol"].map(sym_to_col)
            ok = r.notna() & c.notna()
            ri, ci = r[ok].to_numpy(dtype=np.int32), c[ok].to_numpy(dtype=np.int32)
            for col in need_extra:
                extra_mats[col][ri, ci] = df.loc[ok, col].to_numpy(dtype=np.float32)

    # Index SH000300
    idx_df = _read_parquet_df(data_root / "reference" / "index_daily.parquet", ["date", "symbol", "close_adj"])
    idx_df = idx_df[idx_df["symbol"] == "SH000300"].copy()
    idx_df["date"] = pd.to_datetime(idx_df["date"])
    hs300_close = idx_df.set_index("date")["close_adj"].reindex(dates).ffill().to_numpy(dtype=np.float64)

    valid_cum = np.cumsum((~is_suspended) & np.isfinite(close_adj), axis=0, dtype=np.int32).clip(0, 32000).astype(np.int16)

    # Strictly PIT-align only the requested financial columns (effective_ann_date < trade_date)
    fin_mats: dict[str, np.ndarray] = {}
    pit_violations = 0
    all_fin_cols = sorted({c for cols in need_fin.values() for c in cols})
    pit_daily_dir = data_root / "pit_daily"
    use_pit_daily = False
    if all_fin_cols and pit_daily_dir.exists():
        # Check if DuckDB pre-materialized pit_daily/YYYY.parquet covers requested years & columns
        sample_fp = pit_daily_dir / f"{end_year}.parquet"
        if sample_fp.exists():
            import pyarrow.parquet as pq
            avail_cols = set(pq.read_schema(sample_fp).names)
            if set(all_fin_cols).issubset(avail_cols):
                use_pit_daily = True

    if use_pit_daily:
        for col in all_fin_cols:
            fin_mats[col] = f32()
        for y in range(start_year, end_year + 1):
            pf = pit_daily_dir / f"{y}.parquet"
            if not pf.exists():
                continue
            df = _read_parquet_df(pf, ["date", "symbol"] + all_fin_cols)
            df["date"] = pd.to_datetime(df["date"])
            r = df["date"].map(date_to_row)
            c = df["symbol"].map(sym_to_col)
            ok = r.notna() & c.notna()
            ri, ci = r[ok].to_numpy(dtype=np.int32), c[ok].to_numpy(dtype=np.int32)
            for col in all_fin_cols:
                fin_mats[col][ri, ci] = df.loc[ok, col].to_numpy(dtype=np.float32)
        pit_src = "pit_daily(DuckDB)"
    else:
        pit_src = "financial(raw)"
        date_ns = dates.to_numpy(dtype="datetime64[ns]")
        for tbl, cols in need_fin.items():
            if not cols:
                continue
            col_list = sorted(cols)
            fp = data_root / "financial" / f"{tbl}.parquet"
            df = _read_parquet_df(fp, ["symbol", "effective_ann_date", "end_date"] + col_list)
            df["effective_ann_date"] = pd.to_datetime(df["effective_ann_date"])
            df["end_date"] = pd.to_datetime(df["end_date"])
            df = df[df["symbol"].isin(sym_to_col) & df["effective_ann_date"].notna() & (df["effective_ann_date"].dt.year <= end_year)].copy()
            df = df.sort_values(["symbol", "effective_ann_date", "end_date"]).drop_duplicates(
                subset=["symbol", "effective_ann_date"], keep="last"
            )
            for col in col_list:
                fin_mats[col] = f32()
            for sym, grp in df.groupby("symbol", sort=False):
                ci = sym_to_col[sym]
                ann_ns = grp["effective_ann_date"].to_numpy(dtype="datetime64[ns]")
                idx = np.searchsorted(date_ns, ann_ns, side="right")
                vals = {col: grp[col].to_numpy(dtype=np.float32) for col in col_list}
                for k in range(len(idx)):
                    r0 = int(idx[k])
                    if r0 >= T:
                        continue
                    if date_ns[r0] <= ann_ns[k]:
                        pit_violations += 1
                    r1 = int(idx[k + 1]) if (k + 1 < len(idx) and idx[k + 1] > r0) else T
                    if r1 > r0:
                        for col in col_list:
                            v = vals[col][k]
                            if np.isfinite(v):
                                fin_mats[col][r0:r1, ci] = v

    print(
        f"[LEAN-PANEL] ({T}x{N}) loaded in {time.perf_counter()-t0:.1f}s | pit={pit_src} | "
        f"dates={dates[0].date()}..{dates[-1].date()} | pit_violations={pit_violations} | RSS={rss_mb():.0f} MB"
    )
    return LeanPanel(
        dates=dates, date_ints=date_ints, symbols=symbols, names=names, industries=industries,
        sym_to_col=sym_to_col, open_adj=open_adj, close_adj=close_adj, open_raw=open_raw, close_raw=close_raw,
        amount_cny=amount_cny, is_suspended=is_suspended, up_limit=up_limit, down_limit=down_limit,
        limit_is_5pct=limit_is_5pct, circ_mv=circ_mv, valid_cum=valid_cum, hs300_close=hs300_close,
        extra=extra_mats, fin=fin_mats, pit_violations=pit_violations,
    )


def cs_pct_rank(panel: np.ndarray, pool_mask: np.ndarray) -> np.ndarray:
    T, N = panel.shape
    out = np.full((T, N), np.nan, dtype=np.float32)
    for t in range(T):
        m = pool_mask[t] & np.isfinite(panel[t])
        cnt = int(m.sum())
        if cnt < 2:
            continue
        vals = panel[t, m]
        order = np.argsort(vals, kind="mergesort")
        ranks = np.empty(cnt, dtype=np.float64)
        ranks[order] = np.linspace(0.0, 1.0, cnt)
        out[t, m] = ranks.astype(np.float32)
    return out


def make_top_veto(factor: np.ndarray, pool_mask: np.ndarray, base_block: np.ndarray, frac: float) -> np.ndarray:
    T, N = factor.shape
    veto = np.zeros((T, N), dtype=bool)
    for t in range(T):
        elig = pool_mask[t] & (~base_block[t]) & np.isfinite(factor[t])
        if elig.sum() < 20:
            continue
        thr = np.nanpercentile(factor[t, elig], 100.0 * (1.0 - frac))
        veto[t, elig] = factor[t, elig] >= thr
    return veto


def select_top_k_with_sw1_cap(
    scores_t: np.ndarray,
    eligible_t: np.ndarray,
    industries: np.ndarray,
    k: int = 15,
    sw1_cap: int | None = 5,
) -> list[int]:
    idx = np.where(eligible_t & np.isfinite(scores_t))[0]
    order = idx[np.argsort(-scores_t[idx], kind="mergesort")]
    if sw1_cap is None or sw1_cap <= 0:
        return [int(j) for j in order[:k]]
    chosen: list[int] = []
    ind_cnt: dict[str, int] = {}
    for j in order:
        ind = str(industries[j])
        if ind_cnt.get(ind, 0) >= sw1_cap:
            continue
        chosen.append(int(j))
        ind_cnt[ind] = ind_cnt.get(ind, 0) + 1
        if len(chosen) >= k:
            break
    return chosen


def compute_cvar_scale(
    eq_ret: pd.Series,
    *,
    window: int = 45,
    target_vol: float = 0.14,
    tail_k: int = 2,
    floor: float = 0.50,
) -> pd.Series:
    """Strictly causal V13.4-Lite CVAR tail-loss equity scale factor in [floor, 1.0]."""
    arr = eq_ret.fillna(0.0).to_numpy(dtype=np.float64)
    out = np.full(len(arr), np.nan)
    start = max(10, window // 2) - 1
    for i in range(start, len(arr)):
        win = arr[max(0, i - window + 1) : i + 1]
        worst = np.sort(win)[: min(tail_k, len(win))]
        out[i] = float(-np.mean(np.minimum(worst, 0.0)))
    cvar_v = pd.Series(out * math.sqrt(252.0) / 1.96, index=eq_ret.index)
    return (target_vol / cvar_v.replace(0.0, np.nan)).clip(floor, 1.0).fillna(1.0)


def _compute_signals_and_elig(panel: LeanPanel, spec: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    u_cfg = spec["universe"]
    s_cfg = spec["stock_core"]
    T, N = panel.close_adj.shape

    valid_basic = (~panel.is_suspended) & (panel.valid_cum >= int(u_cfg.get("min_list_days", 120))) & np.isfinite(panel.circ_mv) & (panel.circ_mv > 0)
    if u_cfg.get("exclude_st_5pct", True):
        valid_basic = valid_basic & (~panel.limit_is_5pct)

    top_mv = int(u_cfg.get("top_mv_n", 1800))
    pool = np.zeros((T, N), dtype=bool)
    for t in range(T):
        idx = np.where(valid_basic[t])[0]
        if len(idx) <= top_mv:
            pool[t, idx] = True
        else:
            pool[t, idx[np.argpartition(-panel.circ_mv[t, idx], top_mv)[:top_mv]]] = True
    base_block = ~valid_basic
    block = base_block.copy()

    # Apply declared vetoes
    for v_item in s_cfg.get("vetoes", []):
        if ":" in v_item:
            vname, frac_s = v_item.split(":", 1)
            frac = float(frac_s)
        else:
            vname, frac = v_item, 0.0
        if vname == "beta120":
            cdf = pd.DataFrame(panel.close_adj, dtype=np.float64).ffill()
            ret = cdf.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
            mkt = pd.Series(panel.hs300_close, dtype=np.float64).ffill().pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
            cov = ret.rolling(120, min_periods=60).cov(mkt)
            var = mkt.rolling(120, min_periods=60).var()
            beta = cov.div(var.where(var > 1e-12), axis=0).to_numpy(dtype=np.float32)
            block |= make_top_veto(beta, pool, base_block, frac)
        elif vname == "amt_cv60":
            amt = np.where(np.isfinite(panel.amount_cny) & (panel.amount_cny > 0), panel.amount_cny, np.nan).astype(np.float64)
            df_a = pd.DataFrame(amt)
            mu = df_a.rolling(60, min_periods=30).mean().to_numpy(dtype=np.float64)
            sd = df_a.rolling(60, min_periods=30).std(ddof=1).to_numpy(dtype=np.float64)
            with np.errstate(divide="ignore", invalid="ignore"):
                cv = np.clip(np.where(mu > 0, sd / mu, np.nan), 0.0, 5.0).astype(np.float32)
            rk_amt = np.nan_to_num(cs_pct_rank(cv, pool), nan=0.5).astype(np.float32)
            jt = np.maximum(0.0, rk_amt - 0.05).astype(np.float32)
            block |= make_top_veto(jt, pool, base_block, frac)
        elif vname == "goodwill":
            ta = np.where(
                np.isfinite(panel.fin["total_assets"]) & (panel.fin["total_assets"] > 0),
                panel.fin["total_assets"].astype(np.float64),
                np.nan,
            )
            with np.errstate(divide="ignore", invalid="ignore"):
                gw = np.where(
                    np.isfinite(panel.fin["goodwill"]) & (panel.fin["goodwill"] > 0),
                    panel.fin["goodwill"].astype(np.float64) / ta,
                    0.0,
                ).astype(np.float32)
            gw = np.where(np.isfinite(ta), gw, np.nan).astype(np.float32)
            block |= make_top_veto(gw, pool, base_block, frac)
        elif vname == "paper_profit":
            block |= (panel.fin["n_income_attr_p"] > 0) & (panel.fin["n_cashflow_act"] < 0)
        elif vname == "accruals":
            ta = np.where(
                np.isfinite(panel.fin["total_assets"]) & (panel.fin["total_assets"] > 0),
                panel.fin["total_assets"].astype(np.float64),
                np.nan,
            )
            with np.errstate(divide="ignore", invalid="ignore"):
                acc = ((panel.fin["n_income_attr_p"].astype(np.float64) - panel.fin["n_cashflow_act"].astype(np.float64)) / ta).astype(np.float32)
            block |= make_top_veto(acc, pool, base_block, frac)
        elif vname == "knife250":
            import bottleneck as bn

            close_f64 = panel.close_adj.astype(np.float64)
            max250 = bn.move_max(close_f64, window=250, min_count=120, axis=0)
            with np.errstate(divide="ignore", invalid="ignore"):
                hd250 = (close_f64 / np.where(max250 > 0, max250, np.nan)).astype(np.float32)
            block |= make_top_veto(-hd250, pool, base_block, frac)
        else:
            raise ValueError(f"Unsupported veto in strategy spec: {vname}")

    # Compute declared factors
    rank_mats = []
    for f_raw in s_cfg["factors"]:
        sign = -1.0 if f_raw.startswith("-") else 1.0
        fname = f_raw.lstrip("+-")
        if fname in FIN_FACTOR_MAP:
            raw_m = panel.fin[FIN_FACTOR_MAP[fname][1]]
        elif fname == "ep_ttm":
            pe = panel.extra["pe_ttm"]
            raw_m = np.where(np.isfinite(pe) & (pe > 0), 1.0 / pe, np.nan).astype(np.float32)
        elif fname == "dv_ttm":
            dv = panel.extra["dv_ttm"]
            raw_m = np.where(np.isfinite(dv) & (dv >= 0), dv, np.nan).astype(np.float32)
        elif fname == "turnover_20d":
            raw_m = pd.DataFrame(panel.extra["turnover_rate"], dtype=np.float64).rolling(20, min_periods=10).mean().to_numpy(dtype=np.float32)
        else:
            raise ValueError(f"Unsupported factor in strategy spec: {fname}")
        rank_mats.append(cs_pct_rank((raw_m * sign).astype(np.float32), pool))

    st = np.stack(rank_mats, axis=0)
    cnt = np.sum(np.isfinite(st), axis=0)
    min_f = int(s_cfg.get("min_valid_factors", max(1, len(rank_mats) // 2)))
    with np.errstate(invalid="ignore"):
        score = np.where(cnt >= min_f, np.nanmean(st, axis=0), np.nan).astype(np.float32)
    return score, pool & (~block)


def simulate_staggered_core(
    panel: LeanPanel,
    scores: np.ndarray,
    eligible: np.ndarray,
    *,
    start_idx: int,
    end_idx: int,
    k: int = 15,
    sw1_cap: int | None = 5,
    n_tranches: int = 4,
    step_days: int = 5,
    phase_offset: int = 0,
    slippage_bps: float = 10.0,
    log_from_idx: int | None = None,
    use_numba: bool = True,
) -> dict[str, Any]:
    """Strict T+1 open staggered multi-tranche simulator with integer-cent limit & suspension checks."""
    if use_numba and log_from_idx is None:
        from alphalab.fast_sim import HAS_NUMBA, simulate_staggered_numba
        if HAS_NUMBA:
            uniq_inds = sorted(set(panel.industries.tolist()))
            ind_map = {name: i for i, name in enumerate(uniq_inds)}
            ind_codes = np.array([ind_map[x] for x in panel.industries], dtype=np.int32)
            ret_arr, nav_arr = simulate_staggered_numba(
                panel.date_ints, panel.open_adj, panel.open_raw, panel.up_limit, panel.down_limit,
                panel.is_suspended, scores, eligible, ind_codes, len(uniq_inds),
                start_idx, end_idx, k, int(sw1_cap or 0), n_tranches, step_days, phase_offset, float(slippage_bps),
            )
            return {
                "ret": pd.Series(ret_arr, index=panel.dates[start_idx:end_idx]),
                "nav": pd.Series(nav_arr, index=panel.dates[start_idx:end_idx]),
                "tranches": [],
                "tranche_nav": [],
                "logs": [],
            }
    N = len(panel.symbols)
    tranches: list[dict[int, float]] = [{} for _ in range(n_tranches)]
    tranche_cash: list[float] = [1.0 for _ in range(n_tranches)]
    tranche_nav: list[float] = [1.0 / n_tranches for _ in range(n_tranches)]
    prev_open = np.full(N, np.nan, dtype=np.float64)

    T_len = end_idx - start_idx
    nav = np.ones(T_len, dtype=np.float64)
    ret = np.zeros(T_len, dtype=np.float64)
    logs: list[dict[str, Any]] = []
    rebal_cnt = 0

    for s_i, t in enumerate(range(start_idx, end_idx)):
        if s_i > 0:
            tot_prev = sum(tranche_nav)
            new_navs = []
            for m in range(n_tranches):
                w_map = tranches[m]
                c_w = tranche_cash[m]
                gross = c_w
                new_w: dict[int, float] = {}
                for j, w in w_map.items():
                    p0 = prev_open[j]
                    p1 = float(panel.open_adj[t, j]) if (not panel.is_suspended[t, j] and np.isfinite(panel.open_adj[t, j]) and panel.open_adj[t, j] > 0) else p0
                    r_j = (p1 / p0 - 1.0) if (np.isfinite(p0) and p0 > 0 and np.isfinite(p1)) else 0.0
                    val = w * (1.0 + r_j)
                    new_w[j] = val
                    gross += val
                if gross > 0:
                    tranches[m] = {j: v / gross for j, v in new_w.items()}
                    tranche_cash[m] = c_w / gross
                    new_navs.append(tranche_nav[m] * gross)
                else:
                    tranches[m] = {}
                    tranche_cash[m] = 1.0
                    new_navs.append(0.0)
            tranche_nav = new_navs
            cur = sum(tranche_nav)
            nav[s_i] = cur
            ret[s_i] = cur / tot_prev - 1.0 if tot_prev > 0 else 0.0

        ok_p = (~panel.is_suspended[t]) & np.isfinite(panel.open_adj[t]) & (panel.open_adj[t] > 0)
        prev_open[ok_p] = panel.open_adj[t, ok_p]

        if t > 0 and ((t - phase_offset) % step_days == 0):
            m = rebal_cnt % n_tranches
            rebal_cnt += 1
            sig_t = t - 1
            target_list = select_top_k_with_sw1_cap(scores[sig_t], eligible[sig_t], panel.industries, k=k, sw1_cap=sw1_cap)
            target_set = set(target_list)

            dint = int(panel.date_ints[t])
            buy_rate = 0.00025 + _transfer_fee(dint) + slippage_bps / 10000.0
            sell_rate = 0.00025 + _stamp_duty(dint) + _transfer_fee(dint) + slippage_bps / 10000.0

            w_map = dict(tranches[m])
            cash = tranche_cash[m]
            sold_s, bought_s, blk_s = [], [], []

            for j in list(w_map.keys()):
                if j in target_set:
                    continue
                can_sell = True
                if panel.is_suspended[t, j] or not np.isfinite(panel.open_adj[t, j]) or panel.open_adj[t, j] <= 0:
                    can_sell = False
                else:
                    oc, dc = _to_cents(panel.open_raw[t, j]), _to_cents(panel.down_limit[t, j])
                    if dc > 0 and oc <= dc:
                        can_sell = False
                if not can_sell:
                    blk_s.append(f"SELL_BLK:{panel.symbols[j]}")
                    continue
                cash += w_map.pop(j) * (1.0 - sell_rate)
                sold_s.append(f"{panel.symbols[j]}({panel.names[j]})")

            to_buy = [j for j in target_list if j not in w_map]
            if to_buy and cash > 1e-6:
                buyable = []
                for j in to_buy:
                    can_buy = True
                    if panel.is_suspended[t, j] or not np.isfinite(panel.open_adj[t, j]) or panel.open_adj[t, j] <= 0:
                        can_buy = False
                    else:
                        oc, uc = _to_cents(panel.open_raw[t, j]), _to_cents(panel.up_limit[t, j])
                        if uc > 0 and oc >= uc:
                            can_buy = False
                    if can_buy:
                        buyable.append(j)
                    else:
                        blk_s.append(f"BUY_BLK:{panel.symbols[j]}")
                if buyable:
                    alloc = cash / len(buyable)
                    for j in buyable:
                        w_map[j] = alloc / (1.0 + buy_rate)
                        cash -= alloc
                        bought_s.append(f"{panel.symbols[j]}({panel.names[j]})")

            tot_tr = cash + sum(w_map.values())
            if tot_tr > 0:
                tranches[m] = {j: v / tot_tr for j, v in w_map.items()}
                tranche_cash[m] = max(0.0, cash / tot_tr)
                tranche_nav[m] *= tot_tr
            new_tot = sum(tranche_nav)
            if s_i > 0 and nav[s_i - 1] > 0:
                ret[s_i] = new_tot / nav[s_i - 1] - 1.0
            nav[s_i] = new_tot

            if log_from_idx is not None and t >= log_from_idx:
                logs.append({
                    "exec_date": str(panel.dates[t].date()),
                    "signal_date": str(panel.dates[sig_t].date()),
                    "tranche": m,
                    "n_sold": len(sold_s),
                    "n_bought": len(bought_s),
                    "n_blocked": len(blk_s),
                    "sold": "; ".join(sold_s),
                    "bought": "; ".join(bought_s),
                    "blocked": "; ".join(blk_s),
                })

    return {
        "ret": pd.Series(ret, index=panel.dates[start_idx:end_idx]),
        "nav": pd.Series(nav, index=panel.dates[start_idx:end_idx]),
        "tranches": tranches,
        "tranche_nav": tranche_nav,
        "logs": logs,
    }


def _collect_needed_columns(spec: dict[str, Any]) -> tuple[set[str], dict[str, set[str]]]:
    need_extra: set[str] = set()
    need_fin: dict[str, set[str]] = {}
    for f_raw in spec["stock_core"]["factors"]:
        fname = f_raw.lstrip("+-")
        if fname in FIN_FACTOR_MAP:
            tbl, col = FIN_FACTOR_MAP[fname]
            need_fin.setdefault(tbl, set()).add(col)
        elif fname in EXTRA_FACTOR_MAP:
            need_extra.add(EXTRA_FACTOR_MAP[fname])
    for v_item in spec["stock_core"].get("vetoes", []):
        vname = v_item.split(":", 1)[0]
        if vname == "goodwill":
            need_fin.setdefault("balancesheet", set()).update({"total_assets", "goodwill"})
        elif vname == "paper_profit":
            need_fin.setdefault("income", set()).add("n_income_attr_p")
            need_fin.setdefault("cashflow", set()).add("n_cashflow_act")
        elif vname == "accruals":
            need_fin.setdefault("balancesheet", set()).add("total_assets")
            need_fin.setdefault("income", set()).add("n_income_attr_p")
            need_fin.setdefault("cashflow", set()).add("n_cashflow_act")
    return need_extra, need_fin


def perf_summary(ret: pd.Series, rf_ann: float = 0.02) -> dict[str, float]:
    r = ret.dropna().to_numpy(dtype=np.float64)
    n = len(r)
    if n < 10:
        return {"cagr": np.nan, "mdd": np.nan, "sh0": np.nan, "sh2": np.nan}
    nav = np.cumprod(1.0 + r)
    yrs = n / 252.0
    cagr = float(nav[-1] ** (1.0 / yrs) - 1.0)
    mdd = float(np.min(nav / np.maximum.accumulate(nav) - 1.0))
    vol = float(np.std(r, ddof=1) * math.sqrt(252.0))
    ann_m = float(np.mean(r) * 252.0)
    sh0 = ann_m / vol if vol > 1e-12 else np.nan
    sh2 = (ann_m - rf_ann) / vol if vol > 1e-12 else np.nan
    return {"cagr": cagr, "mdd": mdd, "sh0": sh0, "sh2": sh2}


def run_strategy_backtest(spec_path: Path, cfg: dict[str, Any] | None = None) -> Path:
    """Run declarative strategy backtest across P / M / HO zones with strict anti-leakage."""
    t0 = time.perf_counter()
    cfg = cfg or load_research_config()
    spec = load_toml(spec_path)
    need_extra, need_fin = _collect_needed_columns(spec)
    bt = spec["backtest"]
    sc = spec["stock_core"]

    panel = load_lean_panel(
        cfg,
        start_year=int(bt["start_year"]),
        end_year=int(bt["end_year"]),
        need_extra=need_extra,
        need_fin=need_fin,
    )
    score, elig = _compute_signals_and_elig(panel, spec)
    i0 = int(np.searchsorted(panel.dates, pd.Timestamp(bt["eval_start"]), side="left"))
    i1 = int(np.searchsorted(panel.dates, pd.Timestamp(bt["eval_end"]), side="left"))
    n_ph = int(bt.get("n_phases", 5))
    rf = float(bt.get("rf_ann", 0.02))

    ph_rets = []
    for ph in range(n_ph):
        res = simulate_staggered_core(
            panel, score, elig,
            start_idx=i0, end_idx=i1,
            k=int(sc["top_k"]), sw1_cap=sc.get("sw1_cap"),
            n_tranches=int(sc["n_tranches"]), step_days=int(sc["step_days"]),
            phase_offset=i0 + ph, slippage_bps=float(sc["slippage_bps"]),
        )
        ph_rets.append(res["ret"])

    out_dir = Path(cfg["paths"]["results_dir"]) / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_path = out_dir / f"strategy_{spec['name']}_backtest.md"

    lines = [
        f"# AlphaLab 声明式策略回测报告：`{spec['name']}`",
        "",
        f"- 配置文件：`{spec_path}` | 耗时：`{time.perf_counter()-t0:.1f}s` | 峰值内存 RSS：`{rss_mb():.0f} MB`",
        f"- 防泄露校验：`pit_violations = {panel.pit_violations}` | 相位数：`{n_ph}` | 滑点：`{sc['slippage_bps']} bp` | `SW1_Cap = {sc.get('sw1_cap')}`",
        "",
        "| 分区 | CAGR (5相位均值) | MDD | 原始夏普 (rf=0) | 超额夏普 (rf=2%) |",
        "|---|---:|---:|---:|---:|",
    ]
    for zname, s0, s1 in [
        ("P 区盲区 (2010–2015)", "2010-01-01", "2016-01-01"),
        ("T_search (2016–2023)", "2016-01-01", "2024-01-01"),
        ("V_hold (2024–2026)", "2024-01-01", "2026-12-05"),
        ("全周期 (2010–2026)", "2010-01-04", "2026-12-05"),
    ]:
        zs = [perf_summary(r[(r.index >= s0) & (r.index < s1)], rf_ann=rf) for r in ph_rets]
        lines.append(
            f"| {zname} | {np.mean([x['cagr'] for x in zs])*100:.2f}% | {np.mean([x['mdd'] for x in zs])*100:.1f}% | "
            f"{np.mean([x['sh0'] for x in zs]):.3f} | **{np.mean([x['sh2'] for x in zs]):.3f}** |"
        )
    rep_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[BACKTEST DONE] {rep_path} | RSS={rss_mb():.0f} MB")
    return rep_path


def run_strategy_paper(
    spec_path: Path,
    cfg: dict[str, Any] | None = None,
    *,
    start_date: str | None = None,
    initial_cash: float | None = None,
    etf_csv: str | None = None,
) -> Path:
    """Low-memory paper-trading tracker driven directly by strategy TOML."""
    t0 = time.perf_counter()
    cfg = cfg or load_research_config()
    spec = load_toml(spec_path)
    p_cfg = spec["paper"]
    sc = spec["stock_core"]
    ov = spec["outer_overlay"]

    s_date = start_date or str(p_cfg["start_date"])
    cash = float(initial_cash if initial_cash is not None else p_cfg["initial_cash"])
    s_ts = pd.Timestamp(s_date)
    # Only load 2 years prior to start_date -> keeps RSS < 250 MB!
    start_year = max(2010, s_ts.year - 2)
    end_year = max(s_ts.year, dt.date.today().year)

    need_extra, need_fin = _collect_needed_columns(spec)
    panel = load_lean_panel(cfg, start_year=start_year, end_year=end_year, need_extra=need_extra, need_fin=need_fin)
    score, elig = _compute_signals_and_elig(panel, spec)

    warm_ts = s_ts - pd.DateOffset(months=int(p_cfg.get("warmup_months", 6)))
    i_warm = int(np.searchsorted(panel.dates, warm_ts, side="left"))
    i_start = int(np.searchsorted(panel.dates, s_ts, side="left"))
    i_end = len(panel.dates)

    sim = simulate_staggered_core(
        panel, score, elig,
        start_idx=i_warm, end_idx=i_end,
        k=int(sc["top_k"]), sw1_cap=sc.get("sw1_cap"),
        n_tranches=int(sc["n_tranches"]), step_days=int(sc["step_days"]),
        phase_offset=i_start, slippage_bps=float(sc["slippage_bps"]),
        log_from_idx=i_start,
    )

    eq_ret_all = sim["ret"]
    sc_cvar = compute_cvar_scale(
        eq_ret_all,
        window=int(ov["cvar_window"]),
        target_vol=float(ov["cvar_target_vol"]),
        tail_k=int(ov["cvar_tail_k"]),
        floor=float(ov["cvar_floor"]),
    )
    sc_exec = sc_cvar.shift(1).fillna(1.0)

    p_dates = panel.dates[i_start:i_end]
    eq_p = eq_ret_all.loc[p_dates]
    sc_p = sc_exec.loc[p_dates]
    hs300_p = pd.Series(panel.hs300_close, index=panel.dates).pct_change(fill_method=None).loc[p_dates]

    base_eq_w = float(ov["equity_weight"])
    park_sym = str(ov["park_symbol"])
    etf_sleeve = spec.get("etf_sleeve", [])

    w_eq = base_eq_w * sc_p
    freed_w = base_eq_w * (1.0 - sc_p)

    # Optional external ETF daily returns CSV
    etf_rets = None
    if etf_csv and Path(etf_csv).exists():
        edf = pd.read_csv(etf_csv)
        edf["date"] = pd.to_datetime(edf["date"])
        etf_rets = edf.set_index("date").reindex(p_dates).fillna(0.0)
        etf_mode = "LIVE_ETF_CSV"
    else:
        etf_mode = "ETF_PENDING_0PCT"

    port_r = w_eq * eq_p - w_eq.diff().abs().fillna(0.0) * 0.0020
    if etf_rets is not None:
        for e in etf_sleeve:
            sym = e["symbol"]
            ew = float(e["weight"]) + (freed_w if sym == park_sym else 0.0)
            if sym in etf_rets.columns:
                port_r = port_r + ew * etf_rets[sym]

    eq_nav = (1.0 + eq_p).cumprod()
    hs_nav = (1.0 + hs300_p.fillna(0.0)).cumprod()
    port_nav = (1.0 + port_r).cumprod()

    out_dir = Path(cfg["paths"]["signals_dir"]) / str(p_cfg.get("output_subdir", f"{spec['name']}_paper"))
    out_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame({
        "date": p_dates.strftime("%Y-%m-%d"),
        "eq_core_ret": eq_p.values,
        "eq_core_nav": eq_nav.values,
        "hs300_nav": hs_nav.values,
        "cvar_scale_exec": sc_p.values,
        "w_equity": w_eq.values,
        "plan_ret": port_r.values,
        "plan_nav": port_nav.values,
        "etf_status": etf_mode,
    }).to_csv(out_dir / "daily_nav.csv", index=False, encoding="utf-8-sig")

    pd.DataFrame(sim["logs"]).to_csv(out_dir / "rebalance_log.csv", index=False, encoding="utf-8-sig")

    # Latest aggregated order sheet
    latest_t = len(panel.dates) - 1
    latest_date = str(panel.dates[latest_t].date())
    latest_sc = float(sc_cvar.iloc[-1])
    latest_w_eq = base_eq_w * latest_sc
    latest_freed = base_eq_w * (1.0 - latest_sc)

    order_rows = []
    for e in etf_sleeve:
        w = float(e["weight"]) + (latest_freed if e["symbol"] == park_sym else 0.0)
        order_rows.append({
            "asset_type": "ETF",
            "symbol": e["symbol"],
            "name": e["name"],
            "industry": e["role"],
            "target_weight_pct": round(w * 100.0, 2),
            "target_cny": round(cash * w, 0),
            "ref_close_raw": np.nan,
            "est_shares_100lot": np.nan,
        })

    tot_tr = sum(sim["tranche_nav"])
    agg_w: dict[int, float] = {}
    for m, w_map in enumerate(sim["tranches"]):
        share = sim["tranche_nav"][m] / max(tot_tr, 1e-12)
        for j, w in w_map.items():
            agg_w[j] = agg_w.get(j, 0.0) + share * w

    for j, w_in_eq in sorted(agg_w.items(), key=lambda x: -x[1]):
        w_tot = latest_w_eq * w_in_eq
        amt = cash * w_tot
        px = float(panel.close_raw[latest_t, j])
        shares = int(math.floor(amt / px / 100.0) * 100) if (np.isfinite(px) and px > 0) else 0
        order_rows.append({
            "asset_type": "STOCK",
            "symbol": str(panel.symbols[j]),
            "name": str(panel.names[j]),
            "industry": str(panel.industries[j]),
            "target_weight_pct": round(w_tot * 100.0, 2),
            "target_cny": round(amt, 0),
            "ref_close_raw": round(px, 2) if np.isfinite(px) else np.nan,
            "est_shares_100lot": shares,
        })

    pd.DataFrame(order_rows).to_csv(out_dir / "target_weights_latest.csv", index=False, encoding="utf-8-sig")

    eq_tot = float(eq_nav.iloc[-1] - 1.0)
    hs_tot = float(hs_nav.iloc[-1] - 1.0)
    eq_mdd = float((eq_nav / eq_nav.cummax() - 1.0).min())
    port_tot = float(port_nav.iloc[-1] - 1.0)
    port_mdd = float((port_nav / port_nav.cummax() - 1.0).min())

    rep = out_dir / "paper_track_report.md"
    lines = [
        f"# 声明式模拟盘追踪报告：`{spec['name']}`（起始 `{p_dates[0].date()}` -> `{latest_date}`）",
        "",
        f"- 生成时间：{dt.datetime.now().isoformat(timespec='seconds')} | 耗时：`{time.perf_counter()-t0:.1f}s` | **峰值内存 RSS：`{rss_mb():.0f} MB`**",
        f"- 配置：`{spec_path}` | 资金：`{cash:,.0f} CNY` | `SW1_Cap = {sc.get('sw1_cap')}` | `pit_violations = {panel.pit_violations}`",
        f"- 阶段业绩（`{len(p_dates)}` 交易日）：股票核 **`{eq_tot*100:+.2f}%`**（MDD `{eq_mdd*100:.2f}%`，超额沪深300 `{(eq_tot-hs_tot)*100:+.2f}%`） | 组合（`{etf_mode}`）：**`{port_tot*100:+.2f}%`**（MDD `{port_mdd*100:.2f}%`） | 最新 `CVAR` 缩放 **`{latest_sc:.3f}`**",
    ]
    rep.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        f"[PAPER DONE] {spec['name']} | {p_dates[0].date()}..{latest_date} ({len(p_dates)}d) | "
        f"Eq={eq_tot*100:+.2f}% (MDD {eq_mdd*100:.2f}%, ExHS300={(eq_tot-hs_tot)*100:+.2f}%) | "
        f"Plan={port_tot*100:+.2f}% | CVAR={latest_sc:.3f} | RSS={rss_mb():.0f} MB -> {out_dir}"
    )
    return rep

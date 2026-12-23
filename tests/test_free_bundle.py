"""Offline tests for the zero-cost full A-share data bundle (BaoStock + AKShare + adapter)."""

from __future__ import annotations

import datetime as dt
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
ETL_DIR = REPO_ROOT / "etl"
FETCHER = ETL_DIR / "fetch_free_data.py"


def _run(script: Path, *args: str, timeout: int = 90) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    env.pop("ALPHALAB_DATA_ROOT", None)
    env.pop("ALPHALAB_SCHOLAR_HOME", None)
    return subprocess.run(
        [sys.executable, str(script), *args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        timeout=timeout,
    )


def _date_str(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series).dt.strftime("%Y-%m-%d")


def _row(df: pd.DataFrame, symbol: str, day: str) -> pd.Series:
    sym_col = "instrument" if "instrument" in df.columns else "symbol"
    day_col = "TRADE_DATE" if "TRADE_DATE" in df.columns else "date"
    sym_val = symbol.lower() if sym_col == "instrument" and "TRADE_DATE" in df.columns else symbol
    day_val = day if df[day_col].dtype == object else pd.Timestamp(day).date()
    mask = (df[sym_col] == sym_val) & (pd.to_datetime(df[day_col]).dt.strftime("%Y-%m-%d") == day)
    if not mask.any() and df[day_col].dtype == object:
        mask = (df[sym_col] == sym_val) & (df[day_col].astype(str) == day)
    out = df.loc[mask]
    assert len(out) >= 1, f"missing row for {symbol} {day}"
    return out.iloc[0]


def test_new_scripts_self_test_and_dry_run_offline(tmp_path: Path) -> None:
    data_root = tmp_path / "no_such_data"
    for name in ("fetch_baostock_daily.py", "fetch_akshare_etf_pledge.py", "build_free_bundle.py"):
        script = ETL_DIR / name
        st = _run(script, "--self-test")
        assert st.returncode == 0, f"{name} --self-test failed:\n{st.stdout}\n{st.stderr}"
        assert "self-test OK" in st.stdout, f"{name}: {st.stdout}\n{st.stderr}"

        dr = _run(script, "--dry-run", "--data-root", str(data_root))
        assert dr.returncode == 0, f"{name} --dry-run failed:\n{dr.stdout}\n{dr.stderr}"
        assert "[dry-run]" in dr.stdout and "dry-run" in dr.stdout.lower(), dr.stdout
        assert not data_root.exists(), f"{name} --dry-run must not create data_root"


def test_free_full_preset_order_and_real_scripts(tmp_path: Path) -> None:
    home = tmp_path / "scholar_home"
    proc = _run(FETCHER, "--preset", "free_full", "--dry-run", "--home", str(home))
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout
    expected = ["qlib", "akshare_financials", "baostock_daily", "akshare_etf_pledge", "build_free_bundle"]
    assert "datasets: " + ", ".join(expected) in out, out
    assert not home.exists(), "--dry-run must not create scholar home"
    cmds = [line.strip()[2:].strip() for line in out.splitlines() if line.strip().startswith("$ python ")]
    scripts = [REPO_ROOT / cmd.split()[1] for cmd in cmds]
    for script in scripts:
        assert script.is_file(), f"missing script referenced by dry-run: {script}"
    names = [s.name for s in scripts]
    assert names == [
        "fetch_qlib_data.py",
        "fetch_akshare_financials.py",
        "fetch_baostock_daily.py",
        "fetch_akshare_etf_pledge.py",
        "build_free_bundle.py",
    ], names

    # Dependency ordering also holds for arbitrary --only input order.
    sys.path.insert(0, str(ETL_DIR))
    import fetch_free_data  # noqa: E402

    ordered = fetch_free_data._order_datasets(
        ["build_free_bundle", "akshare_etf_pledge", "baostock_daily", "akshare_financials", "qlib"]
    )
    assert ordered == expected
    assert fetch_free_data.PRESETS["default"] == ["qlib", "akshare_financials"]
    assert fetch_free_data.PRESETS["free_full"] == expected
    for key in ("baostock_daily", "akshare_etf_pledge", "build_free_bundle"):
        assert key in fetch_free_data.DATASETS
        assert (REPO_ROOT / fetch_free_data.DATASETS[key]["script"]).is_file()

    only = _run(
        FETCHER,
        "--only",
        "build_free_bundle,baostock_daily,akshare_etf_pledge,qlib,akshare_financials",
        "--dry-run",
        "--home",
        str(home),
    )
    assert only.returncode == 0, only.stderr
    only_names = [
        (REPO_ROOT / line.strip()[2:].strip().split()[1]).name
        for line in only.stdout.splitlines()
        if line.strip().startswith("$ python ")
    ]
    assert only_names == [
        "fetch_qlib_data.py",
        "fetch_akshare_financials.py",
        "fetch_baostock_daily.py",
        "fetch_akshare_etf_pledge.py",
        "build_free_bundle.py",
    ]

    # Default remains the lightweight two-item preset.
    default = _run(FETCHER, "--dry-run", "--home", str(home))
    assert default.returncode == 0, default.stderr
    assert "datasets: qlib, akshare_financials" in default.stdout

    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "baostock>=0.8.8" in pyproject


def _build_synthetic_fixture(root: Path) -> None:
    dates = [
        dt.date(2024, 4, 18),
        dt.date(2024, 4, 19),
        dt.date(2024, 4, 20),
        dt.date(2024, 4, 21),
        dt.date(2024, 4, 22),
    ]
    symbols = {
        "SH600000": ("MAIN_SH", True),
        "SZ000001": ("MAIN_SZ", False),
        "SH688001": ("STAR", False),
    }
    market_rows = []
    for sym in symbols:
        for d in dates:
            market_rows.append(
                {
                    "date": d,
                    "symbol": sym,
                    "open_adj": 10.0,
                    "high_adj": 10.0,
                    "low_adj": 10.0,
                    "close_adj": 10.0,
                    "vwap_adj": 10.0,
                    "factor": 1.0,
                    "open_raw": 10.0,
                    "high_raw": 10.0,
                    "low_raw": 10.0,
                    "close_raw": 10.0,
                    "vwap_raw": 10.0,
                    "prev_close_raw": 10.0,
                    "ref_price": 10.0,
                    "amount_cny": 1_000_000.0,
                    "volume_shares": 100_000,
                    "is_suspended": False,
                    "is_zero_volume": False,
                }
            )
    (root / "market").mkdir(parents=True)
    pd.DataFrame(market_rows).to_parquet(root / "market" / "2024.parquet", index=False)

    (root / "reference").mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "symbol": sym,
                "board": board,
                "name": sym,
                "list_date": dt.date(2000, 1, 1),
            }
            for sym, (board, _st) in symbols.items()
        ]
    ).to_parquet(root / "reference" / "security.parquet", index=False)

    daily_dir = root / "raw" / "baostock" / "daily"
    daily_dir.mkdir(parents=True)
    for sym, (_board, is_st) in symbols.items():
        pd.DataFrame(
            {
                "date": dates,
                "symbol": sym,
                "is_st": is_st,
                "turn": 1.25,
                "pe_ttm": 12.5,
                "pb_mrq": 1.1,
                "ps_ttm": 2.2,
                "pcf_ncf_ttm": 8.8,
                "preclose": 10.0,
            }
        ).to_parquet(daily_dir / f"{sym}.parquet", index=False)

    shares_dir = root / "raw" / "baostock" / "shares"
    shares_dir.mkdir(parents=True)
    shares = {"SH600000": 100_000_000.0, "SZ000001": 50_000_000.0, "SH688001": 200_000_000.0}
    for sym, total_share in shares.items():
        pd.DataFrame(
            {
                "date": [dt.date(2024, 4, 17)],
                "total_share": [total_share],
                "liqa_share": [total_share * 0.8],
            }
        ).to_parquet(shares_dir / f"{sym}.parquet", index=False)

    fin_dir = root / "financial_ak"
    fin_dir.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "symbol": "SZ000001",
                "end_date": dt.date(2023, 12, 31),
                "ann_date": dt.date(2024, 4, 18),
                "effective_ann_date": dt.date(2024, 4, 18),
                "净资产收益率": 10.0,
                "销售毛利率": 25.0,
                "净利润-同比增长": 5.0,
                "每股收益": 0.8,
                "每股净资产": 4.0,
                "每股经营现金流量": 1.0,
                "ann_date_source": "yjbb_em",
            },
            {
                "symbol": "SZ000001",
                "end_date": dt.date(2024, 3, 31),
                "ann_date": dt.date(2024, 4, 20),
                "effective_ann_date": dt.date(2024, 4, 20),
                "净资产收益率": 15.0,
                "销售毛利率": 30.0,
                "净利润-同比增长": 20.0,
                "每股收益": 1.0,
                "每股净资产": 5.0,
                "每股经营现金流量": 1.2,
                "ann_date_source": "yjbb_em",
            },
        ]
    ).to_parquet(fin_dir / "yjbb.parquet", index=False)
    pd.DataFrame(
        [
            {
                "symbol": "SZ000001",
                "end_date": dt.date(2024, 3, 31),
                "ann_date": dt.date(2024, 4, 20),
                "effective_ann_date": dt.date(2024, 4, 20),
                "资产-总资产": 1.0e9,
                "资产-应收账款": 1.5e8,
                "股东权益合计": 4.0e8,
                "资产负债率": 60.0,
                "负债-总负债": 6.0e8,
                "公告日期": dt.date(2024, 4, 20),
            }
        ]
    ).to_parquet(fin_dir / "balancesheet.parquet", index=False)
    pd.DataFrame(
        [
            {
                "symbol": "SZ000001",
                "end_date": dt.date(2024, 3, 31),
                "effective_ann_date": dt.date(2024, 4, 20),
                "净利润": 5.0e7,
                "营业总收入": 2.0e8,
                "公告日期": dt.date(2024, 4, 20),
            }
        ]
    ).to_parquet(fin_dir / "income.parquet", index=False)
    pd.DataFrame(
        [
            {
                "symbol": "SZ000001",
                "end_date": dt.date(2024, 3, 31),
                "effective_ann_date": dt.date(2024, 4, 20),
                "经营现金流-现金流量净额": 4.0e7,
                "公告日期": dt.date(2024, 4, 20),
            }
        ]
    ).to_parquet(fin_dir / "cashflow.parquet", index=False)

    pledge_dir = root / "pledge_raw"
    pledge_dir.mkdir(parents=True)
    pd.DataFrame(
        {
            "symbol": ["SZ000001"],
            "name": ["平安银行"],
            "snapshot_date": [dt.date(2024, 4, 19)],
            "industry": ["银行"],
            "pledge_ratio": [35.5],
            "pledge_shares": [1_200_000.0],
            "pledge_mv": [1.0e7],
            "pledge_count": [4.0],
            "unrestricted_pledge_shares": [1_000_000.0],
            "restricted_pledge_shares": [200_000.0],
        }
    ).to_parquet(pledge_dir / "2024-04-19.parquet", index=False)

    etf_dir = root / "etf_daily"
    etf_dir.mkdir(parents=True)
    pd.DataFrame(
        {
            "date": [dt.date(2024, 4, 18), dt.date(2024, 4, 19)],
            "open": [3.5, 3.6],
            "close": [3.55, 3.65],
            "high": [3.6, 3.7],
            "low": [3.45, 3.55],
            "volume": [100_000.0, 120_000.0],
            "amount": [355_000.0, 438_000.0],
            "pct_chg": [0.5, 1.0],
            "turnover": [0.2, 0.3],
        }
    ).to_parquet(etf_dir / "510300.parquet", index=False)


def test_build_free_bundle_end_to_end_causality_and_limits(tmp_path: Path) -> None:
    root = tmp_path / "data"
    out = tmp_path / "out"
    _build_synthetic_fixture(root)

    # Dry-run lists plan without creating output.
    dr = _run(ETL_DIR / "build_free_bundle.py", "--data-root", str(root), "--out-root", str(out), "--dry-run")
    assert dr.returncode == 0, dr.stderr
    assert "[dry-run]" in dr.stdout and not out.exists()

    proc = _run(ETL_DIR / "build_free_bundle.py", "--data-root", str(root), "--out-root", str(out))
    assert proc.returncode == 0, f"build failed:\n{proc.stdout}\n{proc.stderr}"

    # 1) ST-aware rounded limits (±5% / ±10% / ±20%).
    status = pd.read_parquet(out / "reference" / "market_status" / "2024.parquet")
    assert "is_st" in status.columns
    st_row = _row(status, "SH600000", "2024-04-19")
    assert bool(st_row["is_st"]) is True
    assert float(st_row["ref_price"]) == 10.0
    assert float(st_row["up_limit"]) == 10.50 and float(st_row["down_limit"]) == 9.50
    assert st_row["limit_source"] == "derived_with_st"
    assert bool(st_row["limit_is_5pct"]) is True
    assert abs(float(st_row["limit_pct"]) - 0.05) < 1e-12

    norm_row = _row(status, "SZ000001", "2024-04-19")
    assert bool(norm_row["is_st"]) is False
    assert float(norm_row["up_limit"]) == 11.00 and float(norm_row["down_limit"]) == 9.00
    assert norm_row["limit_source"] == "derived_with_st"
    assert bool(norm_row["limit_is_5pct"]) is False
    assert abs(float(norm_row["limit_pct"]) - 0.10) < 1e-12

    star_row = _row(status, "SH688001", "2024-04-19")
    assert float(star_row["up_limit"]) == 12.00 and float(star_row["down_limit"]) == 8.00
    assert abs(float(star_row["limit_pct"]) - 0.20) < 1e-12

    # 2) Strict PIT financials: effective_ann_date == 2024-04-20 is visible only from 2024-04-21.
    pit = pd.read_parquet(out / "pit_daily" / "2024.parquet")
    assert pd.isna(_row(pit, "SZ000001", "2024-04-18")["roe_dt"])
    assert float(_row(pit, "SZ000001", "2024-04-19")["roe_dt"]) == 10.0
    assert float(_row(pit, "SZ000001", "2024-04-20")["roe_dt"]) == 10.0  # strict <, not 15.0
    assert float(_row(pit, "SZ000001", "2024-04-21")["roe_dt"]) == 15.0
    assert float(_row(pit, "SZ000001", "2024-04-22")["roe_dt"]) == 15.0
    assert pd.isna(_row(pit, "SZ000001", "2024-04-20")["total_assets"])
    assert float(_row(pit, "SZ000001", "2024-04-21")["total_assets"]) == 1.0e9
    assert float(_row(pit, "SZ000001", "2024-04-21")["n_cashflow_act"]) == 4.0e7
    assert abs(float(_row(pit, "SZ000001", "2024-04-21")["ocf_to_debt"]) - (4.0e7 / 6.0e8 * 100.0)) < 1e-9

    # 3) Causal weekly -> daily pledge ffill (snapshot 2024-04-19 never visible on 2024-04-18).
    extra = pd.read_parquet(out / "extra" / "2024.parquet")
    assert pd.isna(_row(extra, "SZ000001", "2024-04-18")["pledge_ratio"])
    assert float(_row(extra, "SZ000001", "2024-04-19")["pledge_ratio"]) == 35.5
    assert float(_row(extra, "SZ000001", "2024-04-22")["pledge_ratio"]) == 35.5

    # 4) Exact causal market_cap = close_raw * total_share.
    for sym, share in (("SH600000", 100_000_000.0), ("SZ000001", 50_000_000.0)):
        er = _row(extra, sym, "2024-04-19")
        assert float(er["market_cap"]) == float(er["close_raw"]) * share
        assert float(er["total_share"]) == share
    assert float(_row(extra, "SZ000001", "2024-04-19")["close_raw"]) == 10.0

    # 5) dip_compat outputs.
    val = pd.read_parquet(out / "dip_compat" / "val.parquet")
    for col in (
        "instrument",
        "TRADE_DATE",
        "CLOSE_PRICE",
        "PE_TTM",
        "PB_MRQ",
        "PS_TTM",
        "PCF_OCF_TTM",
        "TOTAL_MARKET_CAP",
        "NOTLIMITED_MARKETCAP_A",
    ):
        assert col in val.columns, f"val.parquet missing {col}"
    vrow = _row(val, "SZ000001", "2024-04-19")
    assert vrow["instrument"] == "sz000001"
    assert vrow["TRADE_DATE"] == "2024-04-19"
    assert float(vrow["TOTAL_MARKET_CAP"]) == 10.0 * 50_000_000.0
    assert float(vrow["NOTLIMITED_MARKETCAP_A"]) == 10.0 * 40_000_000.0
    assert float(vrow["CLOSE_PRICE"]) == 10.0
    assert float(vrow["PE_TTM"]) == 12.5

    pledge_dip = pd.read_parquet(out / "dip_compat" / "pledge.parquet")
    for col in ("instrument", "TRADE_DATE", "SNAPSHOT_DATE", "PLEDGE_RATIO", "PLEDGE_SHARES", "PLEDGE_COUNT"):
        assert col in pledge_dip.columns, f"pledge.parquet missing {col}"
    assert pd.isna(_row(pledge_dip, "SZ000001", "2024-04-18")["PLEDGE_RATIO"])
    pr19 = _row(pledge_dip, "SZ000001", "2024-04-19")
    assert float(pr19["PLEDGE_RATIO"]) == 35.5 and str(pr19["SNAPSHOT_DATE"]) == "2024-04-19"
    assert float(_row(pledge_dip, "SZ000001", "2024-04-22")["PLEDGE_RATIO"]) == 35.5

    etf_csv = out / "dip_compat" / "etf_daily" / "510300.csv"
    assert etf_csv.is_file()
    etf = pd.read_csv(etf_csv)
    assert list(etf.columns)[:6] == ["date", "open", "close", "high", "low", "volume"]
    assert len(etf) == 2


def test_build_non_overwrite_guard_and_explicit_overwrite(tmp_path: Path) -> None:
    root = tmp_path / "data"
    out = tmp_path / "out"
    _build_synthetic_fixture(root)

    protected = out / "reference" / "market_status" / "2024.parquet"
    protected.parent.mkdir(parents=True)
    protected.write_bytes(b"PROTECTED-EXISTING-FILE")
    old_time = 1_600_000_000
    os.utime(protected, (old_time, old_time))
    before_bytes = protected.read_bytes()
    before_stat = protected.stat()

    proc = _run(ETL_DIR / "build_free_bundle.py", "--data-root", str(root), "--out-root", str(out))
    assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}"
    assert "跳过" in proc.stdout
    after_stat = protected.stat()
    assert protected.read_bytes() == before_bytes, "existing file bytes must not change without --overwrite"
    assert after_stat.st_mtime_ns == before_stat.st_mtime_ns, "existing file mtime must not change without --overwrite"
    # Other outputs are still produced.
    assert (out / "extra" / "2024.parquet").is_file()
    assert (out / "pit_daily" / "2024.parquet").is_file()
    assert (out / "dip_compat" / "val.parquet").is_file()

    # Existing dip_compat/val.parquet is also skipped per-file.
    out2 = tmp_path / "out2"
    protected_val = out2 / "dip_compat" / "val.parquet"
    protected_val.parent.mkdir(parents=True)
    protected_val.write_bytes(b"PROTECTED-VAL")
    os.utime(protected_val, (old_time, old_time))
    val_before = protected_val.stat()
    proc2 = _run(ETL_DIR / "build_free_bundle.py", "--data-root", str(root), "--out-root", str(out2))
    assert proc2.returncode == 0, f"{proc2.stdout}\n{proc2.stderr}"
    assert protected_val.read_bytes() == b"PROTECTED-VAL"
    assert protected_val.stat().st_mtime_ns == val_before.st_mtime_ns
    assert (out2 / "reference" / "market_status" / "2024.parquet").is_file()

    # Explicit --overwrite replaces the protected file with valid Parquet.
    proc3 = _run(ETL_DIR / "build_free_bundle.py", "--data-root", str(root), "--out-root", str(out), "--overwrite")
    assert proc3.returncode == 0, f"{proc3.stdout}\n{proc3.stderr}"
    overwritten = pd.read_parquet(protected)
    assert "up_limit" in overwritten.columns
    st_row = _row(overwritten, "SH600000", "2024-04-19")
    assert float(st_row["up_limit"]) == 10.50 and float(st_row["down_limit"]) == 9.50

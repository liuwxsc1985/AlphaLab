"""Tests for the AlphaLab lightweight local web management console."""

from __future__ import annotations

import http.client
import json
import sqlite3
import threading
from pathlib import Path

from alphalab.web.factor_descriptions import describe_factor_zh
from alphalab.web.server import create_server
from alphalab.web.service import AlphaLabWebService


def _make_fixture_env(tmp_path: Path) -> tuple[dict, Path]:
    repo = tmp_path / "repo"
    (repo / "configs" / "strategies").mkdir(parents=True)
    (repo / "configs" / "strategies" / "plan1b.toml").write_text(
        'name = "plan1b"\ndescription = "test"\n[stock_core]\ntop_k = 15\nsw1_cap = 5\n',
        encoding="utf-8",
    )

    data_root = tmp_path / "data"
    (data_root / "pit_daily").mkdir(parents=True)
    (data_root / "pit_daily" / "2025.parquet").write_bytes(b"PAR1")
    (data_root / "market").mkdir(parents=True)
    (data_root / "market" / "2025.parquet").write_bytes(b"PAR1")

    results_dir = tmp_path / "results"
    (results_dir / "reports").mkdir(parents=True)
    (results_dir / "reports" / "sample_report.md").write_text("# Sample Report\n\n- OK\n", encoding="utf-8")

    conn = sqlite3.connect(str(results_dir / "registry.db"))
    conn.executescript(
        """
        CREATE TABLE factors (
            factor_id TEXT PRIMARY KEY, name TEXT, expr TEXT NOT NULL, source TEXT,
            status TEXT NOT NULL, reason TEXT, lookback INTEGER, ops_json TEXT,
            price_level_warning INTEGER DEFAULT 0, semantic_version TEXT
        );
        CREATE TABLE mining_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL, round_idx INTEGER NOT NULL,
            factor_id TEXT NOT NULL, name TEXT, hypothesis TEXT, expr TEXT NOT NULL, source TEXT,
            status TEXT NOT NULL, reason TEXT, primary_h INTEGER, rank_ic REAL, nw_t REAL,
            same_yr REAL, mono REAL, max_corr REAL, corr_with TEXT, created_at TEXT NOT NULL
        );
        INSERT INTO factors VALUES (
            'm_01', 'vwap_close_dev_5d', '-TS_MEAN(($close - $vwap)/$vwap, 5)', 'gemini',
            'mined_candidate', 'passed_l0_l1_l2', 5, '[]', 0, 'v1'
        );
        INSERT INTO mining_log (
            run_id, round_idx, factor_id, name, hypothesis, expr, source, status, reason,
            primary_h, rank_ic, nw_t, same_yr, mono, max_corr, corr_with, created_at
        ) VALUES (
            'r1', 1, 'm_01', 'vwap_close_dev_5d', 'mean reversion', '-TS_MEAN(($close - $vwap)/$vwap, 5)',
            'gemini', 'mined_candidate', 'passed_l0_l1_l2', 5, 0.034, 8.02, 1.0, 0.78, 0.0, '', '2026-12-21T10:00:00'
        );
        """
    )
    conn.commit()
    conn.close()

    sig = tmp_path / "signals" / "plan1b_paper"
    sig.mkdir(parents=True)
    (sig / "daily_nav.csv").write_text(
        "date,eq_core_ret,eq_core_nav,hs300_nav,cvar_scale_exec,w_equity,plan_ret,plan_nav,etf_status\n"
        "2026-12-03,0.01,1.01,1.00,1.0,0.45,0.0045,1.0045,OK\n"
        "2026-12-04,0.015,1.025,0.997,1.0,0.45,0.0067,1.0116,OK\n",
        encoding="utf-8",
    )
    (sig / "target_weights_latest.csv").write_text(
        "asset_type,symbol,name,industry,target_weight_pct,target_cny,ref_close_raw,est_shares_100lot\n"
        "ETF,511260.SH,十年国债ETF,BOND_10Y,35.0,105000.0,,\n"
        "STOCK,SH601601,中国太保,保险,3.44,10326.0,33.03,300.0\n",
        encoding="utf-8",
    )
    (sig / "rebalance_log.csv").write_text(
        "exec_date,signal_date,tranche,n_sold,n_bought,n_blocked,sold,bought,blocked\n"
        "2026-12-04,2026-12-03,0,1,1,0,SH600000,SH601601,\n",
        encoding="utf-8",
    )

    cfg = {
        "paths": {
            "data_root": str(data_root),
            "factors_dir": str(tmp_path / "factors"),
            "results_dir": str(results_dir),
            "signals_dir": str(tmp_path / "signals"),
            "cache_dir": str(tmp_path / "cache"),
            "tmp_dir": str(tmp_path / "tmp"),
        },
        "disk_guard": {"min_free_gb_d": 0.0, "warn_free_gb_d": 0.0, "min_free_gb_c": 0.0},
        "data": {"load_end": "2026-12-04"},
        "compute": {"mem_soft_gb": 6.0, "mem_hard_gb": 18.0},
        "splits": {"p_start": "2010-01-01", "p_end": "2016-01-01"},
    }
    return cfg, repo


def _req(port: int, method: str, path: str, body: dict | None = None) -> tuple[int, bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        headers = {}
        payload = None
        if body is not None:
            payload = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        conn.request(method, path, body=payload, headers=headers)
        resp = conn.getresponse()
        return resp.status, resp.read()
    finally:
        conn.close()


def test_factor_chinese_descriptions() -> None:
    zh1 = describe_factor_zh("vwap_close_dev_5d", "-TS_MEAN(($close - $vwap)/$vwap, 5)")
    assert "成交均价" in zh1
    zh2 = describe_factor_zh("Signed_Volume_Imbalance_5D", "-TS_SUM(SIGN($return)*$volume, 5)")
    assert "5日" in zh2 and "成交量失衡" in zh2
    zh3 = describe_factor_zh("unknown_custom_x", "TS_CORR($close, $volume, 10)", custom_note="自定义中文说明")
    assert zh3 == "自定义中文说明"


def test_web_server_end_to_end(tmp_path: Path) -> None:
    cfg, repo = _make_fixture_env(tmp_path)
    svc = AlphaLabWebService(cfg=cfg, repo_root=repo)
    httpd = create_server(host="127.0.0.1", port=0, service=svc)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()

    try:
        code, raw_html = _req(port, "GET", "/")
        assert code == 200
        html = raw_html.decode("utf-8")
        assert "AlphaLab" in html and "中文因子介绍" in html

        code, raw_paper = _req(port, "GET", "/api/paper")
        assert code == 200
        paper = json.loads(raw_paper.decode("utf-8"))
        assert paper["summary"]["days"] == 2
        assert len(paper["holdings"]) == 2
        assert paper["industries"][0]["industry"] == "保险"

        code, raw_fac = _req(port, "GET", "/api/factors?registry=mined")
        assert code == 200
        fac = json.loads(raw_fac.decode("utf-8"))
        assert len(fac["factors"]) == 1
        assert "成交均价" in fac["factors"][0]["zh_desc"]

        code, _ = _req(port, "POST", "/api/factors/m_01/note", {"zh_desc": "手动标注的5日VWAP反转因子"})
        assert code == 200
        _, raw_fac2 = _req(port, "GET", "/api/factors?registry=mined")
        assert json.loads(raw_fac2.decode("utf-8"))["factors"][0]["zh_desc"] == "手动标注的5日VWAP反转因子"

        code, raw_reps = _req(port, "GET", "/api/reports")
        assert code == 200
        assert json.loads(raw_reps.decode("utf-8"))["reports"][0]["filename"] == "sample_report.md"

        code, raw_saved = _req(
            port,
            "POST",
            "/api/strategies/plan1b_copy.toml",
            {"content": 'name = "plan1b_copy"\n[stock_core]\ntop_k = 10\n'},
        )
        assert code == 200
        assert json.loads(raw_saved.decode("utf-8"))["filename"] == "plan1b_copy.toml"
    finally:
        httpd.shutdown()
        httpd.server_close()

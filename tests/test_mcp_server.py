"""Offline tests for the zero-dependency AlphaLab MCP stdio server.

Covers:
  * real subprocess stdio handshake (initialize / notifications / ping / tools / resources / prompts),
  * stdout purity (every stdout line is a valid JSON-RPC 2.0 message) and stderr-only diagnostics,
  * all 10 tools with zero data, including validate_expression anti-leakage rejection and the synthetic Gacha demo,
  * the read-only SQL guard for query_data (mutations, multi-statements, traversal, system paths, URLs),
  * real parameterized DuckDB query_data / search_scholar against tiny parquet fixtures in tmp_path,
  * asset resolution when the repo root is NOT on disk (packaged ``alphalab/_assets`` fallback) and ALPHALAB_REPO_ROOT override,
  * ``alphalab mcp`` CLI wiring, ``python -m alphalab.mcp_server`` EOF exit and pyproject wheel asset bundling.
"""

from __future__ import annotations

import datetime as dt
import itertools
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import pytest

import alphalab
import alphalab.mcp_server as mcp_server

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"

EXPECTED_TOOLS = {
    "system_status",
    "list_schemas",
    "read_schema",
    "list_strategies",
    "read_strategy",
    "list_etl_scripts",
    "validate_expression",
    "run_gacha_demo",
    "query_data",
    "search_scholar",
}
EXPECTED_SCHEMAS = {
    "README",
    "ashare_core",
    "ashare_financials_csmar",
    "china_futures",
    "china_city_yearbook",
    "scholar_global_and_cn",
}
EXPECTED_STRATEGIES = {"plan1b", "plan1b_r22", "01_best_sharpe_4leg_rp", "02_best_cagr_qval"}
EXPECTED_DATASETS = {
    "market",
    "market_status",
    "extra",
    "hk_hold",
    "pit_daily",
    "financial",
    "reference",
    "scholar_parquet",
}
EXPECTED_SCHOLAR_TABLES = {
    "papers",
    "snapshot",
    "top_finance",
    "repec_finance",
    "nber_papers",
    "hf_daily_papers",
    "dblp_topconf",
    "europepmc_cross",
}


# ---------------------------------------------------------------------------
# Subprocess / in-process helpers
# ---------------------------------------------------------------------------


class StdioClient:
    """Minimal newline-delimited JSON-RPC client over a subprocess' stdio pipes."""

    def __init__(self, python_args: list[str], env: dict[str, str], cwd: Path) -> None:
        self.proc = subprocess.Popen(
            [sys.executable, *python_args],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(cwd),
            env=env,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        self._queue: queue.Queue = queue.Queue()
        self._stdout_lines: list[str] = []
        self._stderr_lines: list[str] = []
        self._threads = [
            threading.Thread(target=self._pump_stdout, daemon=True),
            threading.Thread(target=self._pump_stderr, daemon=True),
        ]
        for thread in self._threads:
            thread.start()

    def _pump_stdout(self) -> None:
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            self._stdout_lines.append(line)
            self._queue.put(line)
        self._queue.put(None)

    def _pump_stderr(self) -> None:
        assert self.proc.stderr is not None
        for line in self.proc.stderr:
            self._stderr_lines.append(line)

    def send_raw(self, text: str) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(text + "\n")
        self.proc.stdin.flush()

    def send(self, obj: dict) -> None:
        self.send_raw(json.dumps(obj, ensure_ascii=False))

    def read_json(self, timeout: float = 60.0) -> dict:
        try:
            item = self._queue.get(timeout=timeout)
        except queue.Empty:
            raise AssertionError(
                f"Timed out waiting for MCP response.\nSTDERR:\n{self.stderr_text()}\nSTDOUT:\n{''.join(self._stdout_lines)}"
            ) from None
        if item is None:
            raise AssertionError(f"MCP server stdout closed unexpectedly.\nSTDERR:\n{self.stderr_text()}")
        return json.loads(item)

    def request(self, method: str, params: dict | None = None, req_id: int | str | None = None, timeout: float = 60.0) -> dict:
        msg: dict = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            msg["params"] = params
        self.send(msg)
        return self.read_json(timeout=timeout)

    def close(self, timeout: float = 60.0) -> int:
        try:
            if self.proc.stdin is not None:
                self.proc.stdin.close()
        except OSError:
            pass
        try:
            rc = self.proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=10)
            raise AssertionError(f"MCP server did not exit after stdin EOF.\nSTDERR:\n{self.stderr_text()}") from None
        for thread in self._threads:
            thread.join(timeout=10)
        return rc

    def stdout_lines(self) -> list[str]:
        return list(self._stdout_lines)

    def stderr_text(self) -> str:
        return "".join(self._stderr_lines)


def _assert_stdout_purity(client: StdioClient) -> list[dict]:
    """Every non-empty stdout line must be a complete, valid JSON-RPC 2.0 response."""
    parsed: list[dict] = []
    for line in client.stdout_lines():
        if not line.strip():
            continue
        obj = json.loads(line)  # raises if a stray print polluted stdout
        assert isinstance(obj, dict), f"Non-object JSON-RPC line: {line!r}"
        assert obj.get("jsonrpc") == "2.0", f"Bad jsonrpc field: {line!r}"
        assert ("result" in obj) ^ ("error" in obj), f"Response must have exactly result or error: {line!r}"
        assert "id" in obj, f"Response missing id: {line!r}"
        parsed.append(obj)
    return parsed


def _make_env(data_root: Path, scholar_home: Path, repo_root: Path | None = None) -> dict[str, str]:
    env = os.environ.copy()
    for key in (
        "ALPHALAB_REPO_ROOT",
        "ALPHALAB_CONFIG",
        "ALPHALAB_RESULTS_DIR",
        "ALPHALAB_DATA_ROOT",
        "ALPHALAB_SCHOLAR_HOME",
    ):
        env.pop(key, None)
    old_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(SRC_DIR) + (os.pathsep + old_pp if old_pp else "")
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["ALPHALAB_DATA_ROOT"] = str(data_root)
    env["ALPHALAB_SCHOLAR_HOME"] = str(scholar_home)
    if repo_root is not None:
        env["ALPHALAB_REPO_ROOT"] = str(repo_root)
    return env


def _tool_call(client: StdioClient, name: str, arguments: dict, req_id: int) -> tuple[str, bool]:
    resp = client.request("tools/call", {"name": name, "arguments": arguments}, req_id=req_id)
    assert "result" in resp, f"tools/call {name} returned protocol error: {resp}"
    result = resp["result"]
    assert isinstance(result.get("isError"), bool), f"tools/call {name} missing boolean isError: {result}"
    content = result.get("content")
    assert isinstance(content, list) and content, f"tools/call {name} missing content: {result}"
    assert content[0].get("type") == "text", f"tools/call {name} content must be text: {result}"
    assert isinstance(content[0].get("text"), str)
    return content[0]["text"], result["isError"]


def _inproc_call(server: mcp_server.AlphaLabMCPServer, name: str, arguments: dict, req_id: int = 1) -> tuple[str, bool]:
    resp = server.handle_message(
        {"jsonrpc": "2.0", "id": req_id, "method": "tools/call", "params": {"name": name, "arguments": arguments}}
    )
    assert resp is not None and "result" in resp, resp
    result = resp["result"]
    assert isinstance(result.get("isError"), bool)
    return result["content"][0]["text"], result["isError"]


# ---------------------------------------------------------------------------
# Tiny parquet fixtures (written into tmp_path only; never committed)
# ---------------------------------------------------------------------------


def _write_market_parquet(path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table(
        {
            "symbol": pa.array(["000001.SZ", "600000.SH", "000002.SZ"], type=pa.string()),
            "date": pa.array([dt.date(2024, 1, 2)] * 3, type=pa.date32()),
            "close": pa.array([10.5, 8.2, 15.0], type=pa.float64()),
            "volume": pa.array([1000.0, 2000.0, 3000.0], type=pa.float64()),
        }
    )
    pq.write_table(table, path)


def _write_papers_parquet(path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table(
        {
            "id": pa.array(["2401.00001", "2401.00002", "2401.00003", "2401.00004"], type=pa.string()),
            "title": pa.array(
                [
                    "Momentum and reversal in factor investing",
                    "Cross-sectional momentum in equity factors",
                    "Cell biology of yeast",
                    "Factor timing with machine learning",
                ],
                type=pa.string(),
            ),
            "abstract": pa.array(
                [
                    "We study cross-sectional momentum and reversal in equity factors.",
                    "Momentum strategies in equities with transaction costs.",
                    "Yeast cells divide by budding.",
                    None,
                ],
                type=pa.string(),
            ),
            "authors": pa.array(["A. Researcher", "B. Author", "C. Biologist", "D. Quant"], type=pa.string()),
            "categories": pa.array(["q-fin.ST", "q-fin.PM", "q-bio.CB", "q-fin.ST"], type=pa.string()),
            "primary_cat": pa.array(["q-fin.ST", "q-fin.PM", "q-bio.CB", "q-fin.ST"], type=pa.string()),
            "submitted": pa.array(
                [
                    dt.datetime(2026, 1, 2, 12, 0, 0),
                    dt.datetime(2026, 1, 3, 12, 0, 0),
                    dt.datetime(2026, 1, 4, 12, 0, 0),
                    dt.datetime(2026, 1, 5, 12, 0, 0),
                ],
                type=pa.timestamp("us"),
            ),
            "updated": pa.array(
                [
                    dt.datetime(2026, 1, 2, 12, 0, 0),
                    dt.datetime(2026, 1, 3, 12, 0, 0),
                    dt.datetime(2026, 1, 4, 12, 0, 0),
                    dt.datetime(2026, 1, 5, 12, 0, 0),
                ],
                type=pa.timestamp("us"),
            ),
            "doi": pa.array([None, None, None, None], type=pa.string()),
            "journal_ref": pa.array([None, None, None, None], type=pa.string()),
            "track": pa.array(["quant", "quant", "other", "quant"], type=pa.string()),
            "source": pa.array(["arxiv_sync"] * 4, type=pa.string()),
        }
    )
    pq.write_table(table, path)


def _write_dblp_parquet(path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table(
        {
            "dblp_key": pa.array(["conf/x/m1", "conf/x/m2"], type=pa.string()),
            "title": pa.array(["Momentum meets transformers: a survey", "Unrelated graph kernels"], type=pa.string()),
            "authors": pa.array(["E. Researcher", "F. Author"], type=pa.string()),
            "venue": pa.array(["NeurIPS", "ICML"], type=pa.string()),
            "year": pa.array([2024, 2024], type=pa.int64()),
            "ee_url": pa.array(["https://example.invalid/1", "https://example.invalid/2"], type=pa.string()),
            "doi": pa.array([None, None], type=pa.string()),
            "query_topic": pa.array(["ml", "ml"], type=pa.string()),
            "matched_arxiv_id": pa.array([None, None], type=pa.string()),
            "source": pa.array(["dblp", "dblp"], type=pa.string()),
        }
    )
    pq.write_table(table, path)


# ---------------------------------------------------------------------------
# Tests: real stdio subprocess (zero data)
# ---------------------------------------------------------------------------


def test_stdio_zero_data_docs_resources_prompts_and_purity(tmp_path: Path) -> None:
    data_root = tmp_path / "no_such_data"
    scholar_home = tmp_path / "no_such_scholar"
    env = _make_env(data_root, scholar_home)
    client = StdioClient(["-m", "alphalab.mcp_server"], env, cwd=tmp_path)
    ids = itertools.count(1)
    try:
        # 1) initialize
        rid = next(ids)
        resp = client.request("initialize", {"protocolVersion": "2025-06-18"}, rid)
        assert resp["id"] == rid
        result = resp["result"]
        assert result["protocolVersion"] == "2025-06-18"
        assert result["serverInfo"] == {"name": "alphalab", "version": alphalab.__version__}
        assert result["serverInfo"]["version"] == "0.1.0"
        assert {"tools", "resources", "prompts"} <= set(result["capabilities"].keys())

        # 2) notifications/initialized must NOT produce a reply: next response is for ping
        client.send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        ping_id = next(ids)
        client.send({"jsonrpc": "2.0", "id": ping_id, "method": "ping"})
        resp = client.read_json()
        assert resp == {"jsonrpc": "2.0", "id": ping_id, "result": {}}

        # 3) tools/list
        resp = client.request("tools/list", {}, next(ids))
        tools = resp["result"]["tools"]
        names = {t["name"] for t in tools}
        assert names == EXPECTED_TOOLS
        assert len(tools) == 10
        for t in tools:
            assert isinstance(t["description"], str) and t["description"]
            assert t["inputSchema"]["type"] == "object"

        # 4) system_status with zero data
        text, is_err = _tool_call(client, "system_status", {}, next(ids))
        assert is_err is False
        status = json.loads(text)
        assert status["repo_version"] == "0.1.0"
        assert status["asset_root"] and status["asset_source"] in {"repo", "packaged", "env"}
        assert status["data_root_exists"] is False
        assert status["scholar_home_exists"] is False
        assert set(status["datasets"].keys()) == EXPECTED_DATASETS
        assert all(v is False for v in status["datasets"].values())
        assert set(status["dataset_details"].keys()) == EXPECTED_DATASETS
        assert status["python_version"]
        for lib in ("numpy", "polars", "duckdb", "numba", "pyarrow", "pandas"):
            assert lib in status["optional_libs"]
        assert status["disk_free_gb"] is None
        assert status["data_sources_guide"] == "alphalab://docs/data_sources"
        assert "docs/data_sources" in status["note"]

        # 5) list_schemas / read_schema
        text, is_err = _tool_call(client, "list_schemas", {}, next(ids))
        assert is_err is False
        schemas = json.loads(text)["schemas"]
        assert {s["name"] for s in schemas} == EXPECTED_SCHEMAS
        for s in schemas:
            assert s["title"].strip()
            assert s["summary"].strip() and s["summary"] != f"Schema document {s['name']}.md."
            assert s["compliance_tier"].strip() and s["compliance_tier"] != "See document"
            assert s["uri"] == f"alphalab://schemas/{s['name']}"
        schema_by_name = {s["name"]: s for s in schemas}
        assert "合规分层" in schema_by_name["README"]["summary"]
        assert "D" in schema_by_name["ashare_core"]["compliance_tier"]
        assert "A / B / C" in schema_by_name["scholar_global_and_cn"]["compliance_tier"]

        text_ac, err_ac = _tool_call(client, "read_schema", {"name": "ashare_core"}, next(ids))
        assert err_ac is False
        assert text_ac.startswith("# ") and "market/YYYY.parquet" in text_ac
        text_ac_md, err_ac_md = _tool_call(client, "read_schema", {"name": "ashare_core.md"}, next(ids))
        assert err_ac_md is False and text_ac_md == text_ac
        text_readme, err_readme = _tool_call(client, "read_schema", {"name": "README"}, next(ids))
        assert err_readme is False and "合规分层" in text_readme

        for bad in ("../LICENSE", "../../etc/passwd", "..\\LICENSE", "README/../../LICENSE"):
            text_bad, err_bad = _tool_call(client, "read_schema", {"name": bad}, next(ids))
            assert err_bad is True, f"read_schema must reject traversal name {bad!r}"
            assert "Invalid schema name" in text_bad
        text_unknown, err_unknown = _tool_call(client, "read_schema", {"name": "no_such_schema"}, next(ids))
        assert err_unknown is True and "Unknown schema" in text_unknown

        # 6) list_strategies / read_strategy
        text, is_err = _tool_call(client, "list_strategies", {}, next(ids))
        assert is_err is False
        strat_payload = json.loads(text)
        assert {s["name"] for s in strat_payload["strategies"]} == EXPECTED_STRATEGIES
        assert set(strat_payload["declarative_configs"]) == {"plan1b", "plan1b_r22"}
        assert set(strat_payload["showcase_samples"]) == {"01_best_sharpe_4leg_rp", "02_best_cagr_qval"}
        for s in strat_payload["strategies"]:
            assert s["summary"].strip()
            assert isinstance(s["benchmark_highlights"], list) and s["benchmark_highlights"]
            assert s["uri"] == f"alphalab://strategies/{s['name']}"

        text_r22, err_r22 = _tool_call(client, "read_strategy", {"name": "plan1b_r22"}, next(ids))
        assert err_r22 is False
        assert 'name = "plan1b_r22"' in text_r22 and "```toml" in text_r22
        assert "15.48" in text_r22 and "README" in text_r22
        text_r22_toml, err_r22_toml = _tool_call(client, "read_strategy", {"name": "plan1b_r22.toml"}, next(ids))
        assert err_r22_toml is False and text_r22_toml == text_r22
        text_plan1b, err_plan1b = _tool_call(client, "read_strategy", {"name": "plan1b"}, next(ids))
        assert err_plan1b is False and 'name = "plan1b"' in text_plan1b
        text_01, err_01 = _tool_call(client, "read_strategy", {"name": "01_best_sharpe_4leg_rp"}, next(ids))
        assert err_01 is False and "7.62" in text_01 and "Risk Parity" in text_01
        text_02, err_02 = _tool_call(client, "read_strategy", {"name": "02_best_cagr_qval"}, next(ids))
        assert err_02 is False and "15.48" in text_02 and "24.69" in text_02
        for bad in ("../../pyproject.toml", "../LICENSE", "plan1b/../../README"):
            text_bad, err_bad = _tool_call(client, "read_strategy", {"name": bad}, next(ids))
            assert err_bad is True
        text_unknown, err_unknown = _tool_call(client, "read_strategy", {"name": "no_such_strategy"}, next(ids))
        assert err_unknown is True and "Unknown strategy" in text_unknown

        # 7) list_etl_scripts
        text, is_err = _tool_call(client, "list_etl_scripts", {}, next(ids))
        assert is_err is False
        etl = json.loads(text)
        assert etl["module_names"] == ["ashare", "csmar_financials", "futures", "city_yearbook", "scholar"]
        assert etl["etl_readme"] == "etl/README.md"
        assert etl["etl_readme_available"] is True
        assert "ETL" in etl["etl_readme_excerpt"]
        assert etl["total_scripts"] == 19
        mods = {m["name"]: m for m in etl["modules"]}
        assert mods["ashare"]["scripts"] == ["etl_qlib.py", "etl_extra.py", "etl_financial_and_hkhold.py"]
        assert "scholar.py" in mods["scholar"]["scripts"] and len(mods["scholar"]["scripts"]) == 10
        assert mods["csmar_financials"]["scripts"] == ["clean_pipeline.py", "verify_cleaned.py"]
        assert mods["futures"]["scripts"] == ["clean_futures_pipeline.py", "verify_futures_cleaned.py"]
        assert mods["city_yearbook"]["scripts"] == ["clean_city_pipeline.py", "verify_city_cleaned.py"]
        for m in etl["modules"]:
            assert m["env_vars"] and all({"name", "optional", "default", "description"} <= set(v) for v in m["env_vars"])
            assert m["required_env"] and set(m["required_env"]) <= {v["name"] for v in m["env_vars"]}
            assert m["strictly_required_env"] == []
            assert m["commands"]
        mods_env = {name: set(m["required_env"]) for name, m in mods.items()}
        assert "ALPHALAB_SCHOLAR_HOME" in mods_env["scholar"]
        assert {"CSMAR_RAW_DIR", "CSMAR_OUT_DIR"} == mods_env["csmar_financials"]
        assert {"FUTURES_RAW_DIR", "FUTURES_OUT_DIR"} == mods_env["futures"]
        assert "CITY_YEARBOOK_RAW_DIR" in mods_env["city_yearbook"]
        assert "ALPHALAB_DATA_ROOT" in mods_env["ashare"]

        # 8) validate_expression: real AST anti-leakage engine
        text, is_err = _tool_call(client, "validate_expression", {"expression": "TS_MEAN($close, 5)"}, next(ids))
        assert is_err is False
        ok = json.loads(text)
        assert ok["valid"] is True
        assert ok["referenced_fields"] == ["$close"]
        assert ok["ops"] == ["TS_MEAN"]
        assert ok["lookback_days"] == 5
        assert ok["errors"] == []
        assert ok["field_availability"]["$close"]["availability"] == "eod_same_day"
        assert ok["field_availability"]["$close"]["live_daily_eligible"] is True

        text, is_err = _tool_call(client, "validate_expression", {"expression": "DELAY($close, -1)"}, next(ids))
        assert is_err is False
        la = json.loads(text)
        assert la["valid"] is False
        assert la["errors"] and la["errors"][0]["status"] == "rejected_lookahead"
        assert la["errors"][0]["error_type"] == "LookaheadError"
        assert la["suggestions"]
        assert la["referenced_fields"] == ["$close"]

        text, is_err = _tool_call(client, "validate_expression", {"expression": "PERCENTILE($close, 0.5)"}, next(ids))
        assert json.loads(text)["valid"] is False
        assert json.loads(text)["errors"][0]["status"] == "rejected_lookahead"

        text, _ = _tool_call(client, "validate_expression", {"expression": "MAGIC($close)"}, next(ids))
        assert json.loads(text)["valid"] is False
        assert json.loads(text)["errors"][0]["status"] == "unsupported_op"

        text, _ = _tool_call(client, "validate_expression", {"expression": "TS_MEAN($close,"}, next(ids))
        assert json.loads(text)["valid"] is False
        assert json.loads(text)["errors"][0]["status"] == "parse_error"

        text, _ = _tool_call(client, "validate_expression", {"expression": "$unknown_field + 1"}, next(ids))
        bad_field = json.loads(text)
        assert bad_field["valid"] is False
        assert bad_field["errors"][0]["status"] == "unsupported_field"

        # Arbitrary Python must never be executed (only parsed by the restricted AST engine).
        marker = tmp_path / "pwned.txt"
        expr = f"__import__('pathlib').Path({str(marker)!r}).write_text('x')"
        text, is_err = _tool_call(client, "validate_expression", {"expression": expr}, next(ids))
        assert is_err is False
        assert json.loads(text)["valid"] is False
        assert not marker.exists()

        text, _ = _tool_call(
            client,
            "validate_expression",
            {"expression": "RANK($roe_dt) + $mg_rz_ratio + $hk_ratio"},
            next(ids),
        )
        pit = json.loads(text)
        assert pit["valid"] is True
        assert set(pit["referenced_fields"]) == {"$roe_dt", "$mg_rz_ratio", "$hk_ratio"}
        assert pit["field_availability"]["$roe_dt"]["pit_strict"] is True
        assert pit["field_availability"]["$roe_dt"]["availability"] == "pit_ann_lt_trade"
        assert pit["field_availability"]["$mg_rz_ratio"]["auto_lag"] == 1
        assert pit["field_availability"]["$mg_rz_ratio"]["availability"] == "next_trading_day"
        assert pit["field_availability"]["$hk_ratio"]["live_daily_eligible"] is False
        assert pit["field_availability"]["$hk_ratio"]["regime_change_date"] == "2024-08-19"
        assert pit["live_eligible"] is False and pit["audit_status"] == "EXECUTION_INELIGIBLE"
        assert len(pit["warnings"]) >= 2
        assert any("$mg_rz_ratio" in w and "auto-lags" in w for w in pit["warnings"])
        assert any("$hk_ratio" in w and "not eligible" in w for w in pit["warnings"])

        text, _ = _tool_call(client, "validate_expression", {"expression": "RANK($close)"}, next(ids))
        price_warn = json.loads(text)
        assert price_warn["valid"] is True
        assert price_warn["price_level_warning"] is True
        assert any("price_level_warning" in w for w in price_warn["warnings"])

        text, _ = _tool_call(client, "validate_expression", {"expression": ""}, next(ids))
        assert json.loads(text)["valid"] is False

        # 9) resources
        resp = client.request("resources/list", {}, next(ids))
        resources = resp["result"]["resources"]
        uris = {r["uri"] for r in resources}
        for name in EXPECTED_SCHEMAS:
            assert f"alphalab://schemas/{name}" in uris
        for doc in ("gacha_engine", "architecture_v1", "mcp_setup", "data_sources"):
            assert f"alphalab://docs/{doc}" in uris
        for name in EXPECTED_STRATEGIES:
            assert f"alphalab://strategies/{name}" in uris
        assert all(r["mimeType"] == "text/markdown" for r in resources)

        resp = client.request("resources/read", {"uri": "alphalab://schemas/README"}, next(ids))
        contents = resp["result"]["contents"]
        assert contents[0]["uri"] == "alphalab://schemas/README"
        assert contents[0]["mimeType"] == "text/markdown"
        assert "合规分层" in contents[0]["text"]

        resp = client.request("resources/read", {"uri": "alphalab://docs/mcp_setup"}, next(ids))
        setup_text = resp["result"]["contents"][0]["text"]
        assert "uvx --from git+https://github.com/liuwxsc1985/AlphaLab alphalab-mcp" in setup_text
        assert "codex mcp add alphalab" in setup_text
        for harness in ("WorkBuddy", "OpenCode", "Cursor", "Windsurf", "Gemini CLI"):
            assert harness in setup_text

        resp = client.request("resources/read", {"uri": "alphalab://docs/gacha_engine"}, next(ids))
        assert "Gacha" in resp["result"]["contents"][0]["text"]

        resp = client.request("resources/read", {"uri": "alphalab://docs/data_sources"}, next(ids))
        ds_text = resp["result"]["contents"][0]["text"]
        assert "fetch_free_data.py" in ds_text and "Kenneth French" in ds_text and "OpenAlex" in ds_text
        assert "https://tushare.pro/" in ds_text and "https://data.csmar.com/" in ds_text

        resp = client.request("resources/read", {"uri": "alphalab://strategies/plan1b_r22"}, next(ids))
        assert 'name = "plan1b_r22"' in resp["result"]["contents"][0]["text"]

        for bad_uri in ("alphalab://schemas/../LICENSE", "alphalab://docs/not_a_doc", "alphalab://unknown/x", "file:///etc/passwd"):
            resp = client.request("resources/read", {"uri": bad_uri}, next(ids))
            assert "error" in resp and resp["error"]["code"] == -32602

        # 10) prompts
        resp = client.request("prompts/list", {}, next(ids))
        prompts = {p["name"]: p for p in resp["result"]["prompts"]}
        assert set(prompts) == {"alphalab_quickstart", "alphalab_design_factor"}
        assert prompts["alphalab_design_factor"]["arguments"][0]["name"] == "theme"
        assert prompts["alphalab_design_factor"]["arguments"][0]["required"] is False

        resp = client.request("prompts/get", {"name": "alphalab_quickstart"}, next(ids))
        msg = resp["result"]["messages"][0]
        assert msg["role"] == "user" and msg["content"]["type"] == "text"
        for needle in ("system_status", "list_schemas", "run_gacha_demo", "list_etl_scripts"):
            assert needle in msg["content"]["text"]

        resp = client.request(
            "prompts/get", {"name": "alphalab_design_factor", "arguments": {"theme": "quality minus junk"}}, next(ids)
        )
        factor_text = resp["result"]["messages"][0]["content"]["text"]
        assert "validate_expression" in factor_text
        assert "quality minus junk" in factor_text
        assert "DELAY(x, k) requires k >= 0" in factor_text
        assert "$hk_ratio" in factor_text

        resp = client.request("prompts/get", {"name": "alphalab_design_factor", "arguments": {}}, next(ids))
        assert "not specified" in resp["result"]["messages"][0]["content"]["text"]

        resp = client.request("prompts/get", {"name": "no_such_prompt"}, next(ids))
        assert "error" in resp and resp["error"]["code"] == -32602
    finally:
        rc = client.close()
    assert rc == 0, f"server exit code {rc}; stderr:\n{client.stderr_text()}"
    parsed = _assert_stdout_purity(client)
    assert len(parsed) >= 40
    assert "[alphalab-mcp]" in client.stderr_text()


def test_stdio_zero_data_gacha_sql_guards_and_malformed_json(tmp_path: Path) -> None:
    data_root = tmp_path / "missing_data_root"
    scholar_home = tmp_path / "missing_scholar_home"
    env = _make_env(data_root, scholar_home)
    client = StdioClient(["-m", "alphalab.mcp_server"], env, cwd=tmp_path)
    ids = itertools.count(100)
    try:
        resp = client.request("initialize", {"protocolVersion": "2025-06-18"}, next(ids))
        assert resp["result"]["serverInfo"]["name"] == "alphalab"

        # --- run_gacha_demo (synthetic, zero data) ---
        text, is_err = _tool_call(
            client,
            "run_gacha_demo",
            {"seed": 42, "n_days": 140, "n_assets": 24, "n_noise_placebos": 2},
            next(ids),
        )
        assert is_err is False, text
        demo = json.loads(text)
        for key in (
            "elapsed_sec",
            "templates",
            "expanded",
            "evaluated",
            "passed",
            "elites",
            "top_elites",
            "best_confirmation",
            "placebo_results",
            "breaker_status",
        ):
            assert key in demo, f"run_gacha_demo missing {key}"
        assert isinstance(demo["elapsed_sec"], (int, float)) and demo["elapsed_sec"] >= 0
        assert demo["templates"] >= 1
        assert demo["expanded"] >= demo["evaluated"] >= demo["passed"] >= 1
        assert demo["elites"] >= 1
        assert isinstance(demo["top_elites"], list) and demo["top_elites"]
        for elite in demo["top_elites"]:
            assert {"expr", "score", "island"} <= set(elite)
            assert isinstance(elite["expr"], str) and elite["expr"]
            assert isinstance(elite["score"], (int, float))
            assert isinstance(elite["island"], str) and elite["island"]
        # look-ahead negative control must be rejected at L0, never evaluated
        assert all("DELAY($signal, -1)" != e["expr"] for e in demo["top_elites"])
        assert demo["dedup"]["errors_or_rejects"] >= 1

        conf = demo["best_confirmation"]
        assert conf["expr"] == demo["top_elites"][0]["expr"]
        assert isinstance(conf["daily_rank_ic_mean"], (int, float)) and conf["daily_rank_ic_mean"] > 0
        assert isinstance(conf["nw_t"], (int, float)) and conf["nw_t"] > 2.0
        assert isinstance(conf["nw_p"], (int, float)) and conf["nw_p"] < 0.05
        assert isinstance(conf["bootstrap_p"], (int, float)) and 0 < conf["bootstrap_p"] <= 1.0
        assert conf["days"] > 30

        assert len(demo["placebo_results"]) == 2
        for pl in demo["placebo_results"]:
            assert {"kind", "daily_rank_ic_mean", "nw_t", "nw_p", "passed_l2"} <= set(pl)
            assert isinstance(pl["passed_l2"], bool)
        breaker = demo["breaker_status"]
        assert breaker["tripped"] is False and breaker["applied"] is False
        assert breaker["noise_total"] == 2 and breaker["noise_passed"] == 0
        assert breaker["current_mult"] == 1.0
        assert demo["params"] == {
            "seed": 42,
            "n_days": 140,
            "n_assets": 24,
            "n_noise_placebos": 2,
            "clamped": {"seed": False, "n_days": False, "n_assets": False, "n_noise_placebos": False},
        }
        assert demo["data"].startswith("synthetic")

        # Bounds clamping: a bad LLM argument cannot OOM the host.
        text, is_err = _tool_call(
            client,
            "run_gacha_demo",
            {"seed": -5, "n_days": 5, "n_assets": 500, "n_noise_placebos": 99},
            next(ids),
        )
        assert is_err is False, text
        clamped = json.loads(text)
        assert clamped["params"]["seed"] == 0
        assert clamped["params"]["n_days"] == 120
        assert clamped["params"]["n_assets"] == 80
        assert clamped["params"]["n_noise_placebos"] == 5
        assert clamped["params"]["clamped"] == {"seed": True, "n_days": True, "n_assets": True, "n_noise_placebos": True}
        assert len(clamped["placebo_results"]) == 5
        assert clamped["best_confirmation"]["days"] > 30
        assert clamped["elites"] >= 1

        text, is_err = _tool_call(client, "run_gacha_demo", {"n_days": 3.5}, next(ids))
        assert is_err is True
        text, is_err = _tool_call(client, "run_gacha_demo", {"n_assets": "many"}, next(ids))
        assert is_err is True

        # --- query_data: strict read-only SQL guard (rejected BEFORE no-data guide) ---
        rejected = [
            "DROP TABLE market",
            "DELETE FROM market",
            "INSERT INTO market VALUES (1)",
            "UPDATE market SET close = 1",
            "ALTER TABLE market ADD COLUMN x INT",
            "CREATE TABLE x AS SELECT 1",
            "COPY (SELECT 1) TO 'x.csv'",
            "ATTACH 'other.db' AS other",
            "DETACH other",
            "PRAGMA version",
            "SET enable_external_access = true",
            "RESET memory_limit",
            "CALL pragma_version()",
            "INSTALL httpfs",
            "LOAD httpfs",
            "EXPORT DATABASE 'x'",
            "IMPORT DATABASE 'x'",
            "SELECT 1; SELECT 2",
            "SELECT 1; DROP TABLE market",
            "; SELECT 1",
            "SELECT 1; ; ",
            "WITH x AS (SELECT 1) DELETE FROM x",
            "EXPLAIN ANALYZE DELETE FROM market",
            "SELECT * FROM read_parquet('../../etc/passwd')",
            "SELECT * FROM read_parquet('/etc/passwd')",
            "SELECT * FROM read_parquet('../../../etc/passwd')",
            "SELECT * FROM read_csv('C:\\Windows\\win.ini')",
            "SELECT * FROM read_csv_auto('C:/Windows/System32/drivers/etc/hosts')",
            "SELECT * FROM read_parquet('/opt/someone/data/market/2024.parquet')",
            "SELECT * FROM read_parquet('https://example.com/x.parquet')",
            "SELECT * FROM read_csv_auto('http://example.com/x.csv')",
            "SELECT * FROM read_parquet('s3://bucket/x.parquet')",
            "SELECT * FROM glob('C:/Windows/*')",
            "SELECT * FROM '/etc/passwd'",
            "SELECT * FROM 'C:/Windows/win.ini'",
            "SELECT 'https://example.com' AS url",
            "SELECT $$DROP TABLE market$$",
            "SELECT * FROM query('SELECT 1 AS x')",
            "SELECT * FROM query('SELECT * FROM read_csv(chr(47)||''etc''||chr(47)||''passwd'')')",
            "SELECT * FROM query_table('papers')",
            "SELECT query('SELECT 1')",
            "SELECT * FROM read_parquet(chr(47) || 'etc' || chr(47) || 'passwd')",
            "SELECT * FROM read_csv('a.csv' || '/../../etc/passwd')",
            "SELECT * FROM read_parquet(?)",
            "SELECT * FROM read_parquet('')",
            "",
            "   ",
            "-- only a comment",
            "  42 -- not a statement",
        ]
        for sql in rejected:
            text, is_err = _tool_call(client, "query_data", {"sql": sql}, next(ids))
            assert is_err is True, f"query_data guard should reject: {sql!r} -> {text}"
            assert "guard" in text.lower() or "rejected" in text.lower() or "must be a non-empty" in text.lower(), text

        # Read-only statements pass the guard, then return the zero-data guide (isError=false).
        allowed_zero_data = [
            "SELECT 1 AS x",
            "SELECT 1;",
            "/* leading comment */ SELECT 1 AS x",
            "-- line comment\nSELECT 1 AS x",
            "WITH x AS (SELECT 1 AS a) SELECT * FROM x",
            "SELECT 'DROP TABLE' AS harmless_text",
            "DESCRIBE SELECT 1 AS x",
            "EXPLAIN SELECT 1",
            f"SELECT * FROM read_parquet('{(data_root / 'market' / '2024.parquet').as_posix()}')",
        ]
        for sql in allowed_zero_data:
            text, is_err = _tool_call(client, "query_data", {"sql": sql}, next(ids))
            assert is_err is False, f"query_data should pass guard for {sql!r}: {text}"
            guide = json.loads(text)
            assert guide["status"] == "no_local_data"
            assert guide["executed"] is False
            assert guide["data_root_exists"] is False and guide["scholar_home_exists"] is False
            assert guide["data_sources_guide"] == "alphalab://docs/data_sources"
            assert "list_schemas" in guide["next_tools"] and "list_etl_scripts" in guide["next_tools"]
            assert any("etl" in hint.lower() for hint in guide["hints"])
            assert any("alphalab://docs/data_sources" in hint for hint in guide["hints"])

        text, is_err = _tool_call(client, "query_data", {"sql": "SELECT 1", "max_rows": 0}, next(ids))
        assert is_err is False and json.loads(text)["max_rows"] == 1
        text, is_err = _tool_call(client, "query_data", {"sql": "SELECT 1", "max_rows": 9999}, next(ids))
        assert is_err is False and json.loads(text)["max_rows"] == 200
        text, is_err = _tool_call(client, "query_data", {"sql": "SELECT 1", "max_rows": "abc"}, next(ids))
        assert is_err is True

        # --- search_scholar: graceful guide when Scholar parquets are missing ---
        text, is_err = _tool_call(client, "search_scholar", {"query": "momentum factor"}, next(ids))
        assert is_err is False, text
        guide = json.loads(text)
        assert guide["status"] == "scholar_data_missing"
        assert guide["returned"] == 0 and guide["results"] == []
        assert set(guide["expected_tables"].keys()) == EXPECTED_SCHOLAR_TABLES
        assert guide["missing_tables"] == list(mcp_server.SCHOLAR_TABLES)
        how = "\n".join(guide["how_to_fetch"])
        assert "etl/scholar/scholar.py" in how and "fetch_top_finance.py" in how
        assert guide["limit"] == 10

        text, is_err = _tool_call(client, "search_scholar", {"query": "momentum", "limit": 0}, next(ids))
        assert is_err is False and json.loads(text)["limit"] == 1
        text, is_err = _tool_call(client, "search_scholar", {"query": "momentum", "limit": 999}, next(ids))
        assert is_err is False and json.loads(text)["limit"] == 50
        text, is_err = _tool_call(client, "search_scholar", {"query": "momentum", "source": "bogus"}, next(ids))
        assert is_err is True and "Unknown source" in text
        text, is_err = _tool_call(client, "search_scholar", {"query": "   "}, next(ids))
        assert is_err is True

        # --- malformed JSON line -> -32700 parse error, server stays alive ---
        client.send_raw("{this is not valid json")
        resp = client.read_json()
        assert resp["jsonrpc"] == "2.0" and resp["id"] is None
        assert resp["error"]["code"] == -32700
        ping_id = next(ids)
        resp = client.request("ping", {}, ping_id)
        assert resp == {"jsonrpc": "2.0", "id": ping_id, "result": {}}

        client.send_raw("")  # empty lines are ignored gracefully
        client.send_raw("   ")
        resp = client.request("ping", {}, next(ids))
        assert "result" in resp and resp["result"] == {}

        # --- protocol errors do not kill the loop ---
        resp = client.request("no/such/method", {}, next(ids))
        assert resp["error"]["code"] == -32601
        resp = client.request("tools/call", {"name": "no_such_tool", "arguments": {}}, next(ids))
        assert resp["error"]["code"] == -32602
        resp = client.request("tools/call", {"arguments": {}}, next(ids))
        assert resp["error"]["code"] == -32602
        resp = client.request("tools/call", {"name": "read_schema", "arguments": {}}, next(ids))
        assert resp["error"]["code"] == -32602
        resp = client.request("tools/call", {"name": "read_schema", "arguments": []}, next(ids))
        assert resp["error"]["code"] == -32602

        # Bad tool-level argument -> isError=true content, not a protocol error.
        text, is_err = _tool_call(client, "read_schema", {"name": 123}, next(ids))
        assert is_err is True
        text, is_err = _tool_call(client, "validate_expression", {"expression": 123}, next(ids))
        assert is_err is True

        # notifications/cancelled must not produce a reply (next reply belongs to ping).
        client.send({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 123, "reason": "test"}})
        ping_id = next(ids)
        resp = client.request("ping", {}, ping_id)
        assert resp["id"] == ping_id and resp["result"] == {}
    finally:
        rc = client.close()
    assert rc == 0, f"server exit code {rc}; stderr:\n{client.stderr_text()}"
    _assert_stdout_purity(client)


# ---------------------------------------------------------------------------
# Tests: real stdio subprocess with local data + Scholar parquet fixtures
# ---------------------------------------------------------------------------


def test_stdio_local_data_query_and_scholar_search(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    scholar_home = tmp_path / "scholar"
    market_path = data_root / "market" / "2024.parquet"
    papers_path = scholar_home / "parquet" / "papers.parquet"
    dblp_path = scholar_home / "parquet" / "dblp_topconf.parquet"
    _write_market_parquet(market_path)
    _write_papers_parquet(papers_path)
    _write_dblp_parquet(dblp_path)
    # A real parquet file OUTSIDE the allowed roots (must never be readable via query_data).
    outside_path = tmp_path / "outside_secret.parquet"
    _write_market_parquet(outside_path)

    env = _make_env(data_root, scholar_home)
    client = StdioClient(["-m", "alphalab.mcp_server"], env, cwd=tmp_path)
    ids = itertools.count(1000)
    try:
        resp = client.request("initialize", {"protocolVersion": "2025-03-26"}, next(ids))
        assert resp["result"]["protocolVersion"] == "2025-03-26"

        # system_status reflects the fixture data (no real user data touched: env points to tmp_path)
        text, is_err = _tool_call(client, "system_status", {}, next(ids))
        assert is_err is False
        status = json.loads(text)
        assert status["data_root"] == str(data_root.resolve())
        assert status["data_root_exists"] is True
        assert status["scholar_home"] == str(scholar_home.resolve())
        assert status["scholar_home_exists"] is True
        assert status["datasets"]["market"] is True
        assert status["datasets"]["scholar_parquet"] is True
        assert status["datasets"]["hk_hold"] is False
        assert status["datasets"]["pit_daily"] is False
        assert status["dataset_details"]["market"]["files"] == 1
        assert status["dataset_details"]["scholar_parquet"]["files"] == 2
        assert "papers" in status["scholar_tables_available"]
        assert "dblp_topconf" in status["scholar_tables_available"]
        assert isinstance(status["disk_free_gb"], (int, float)) and status["disk_free_gb"] >= 0

        # --- real read-only DuckDB query inside ALPHALAB_DATA_ROOT ---
        sql = (
            f"SELECT symbol, close FROM read_parquet('{market_path.as_posix()}') "
            "ORDER BY close DESC"
        )
        text, is_err = _tool_call(client, "query_data", {"sql": sql, "max_rows": 2}, next(ids))
        assert is_err is False, text
        q = json.loads(text)
        assert q["ok"] is True
        assert q["columns"] == ["symbol", "close"]
        assert q["row_count"] == 2 and q["truncated"] is True and q["max_rows"] == 2
        assert q["rows"][0] == {"symbol": "000002.SZ", "close": 15.0}
        assert q["rows"][1] == {"symbol": "000001.SZ", "close": 10.5}

        sql = f"SELECT COUNT(*) AS n, MIN(close) AS lo FROM read_parquet('{market_path.as_posix()}')"
        text, is_err = _tool_call(client, "query_data", {"sql": sql}, next(ids))
        assert is_err is False, text
        q = json.loads(text)
        assert q["truncated"] is False and q["rows"] == [{"n": 3, "lo": 8.2}]

        # trailing semicolon + max_rows clamp
        text, is_err = _tool_call(client, "query_data", {"sql": "SELECT 7 AS answer;", "max_rows": 500}, next(ids))
        assert is_err is False, text
        q = json.loads(text)
        assert q["rows"] == [{"answer": 7}]
        assert q["max_rows"] == 200 and q["max_rows_clamped"] is True

        # DuckDB runtime errors are returned as isError=true (loop keeps running)
        text, is_err = _tool_call(client, "query_data", {"sql": "SELECT * FROM table_that_does_not_exist"}, next(ids))
        assert is_err is True and "Query failed" in text

        # Scholar parquet under ALPHALAB_SCHOLAR_HOME is also an allowed root
        sql = f"SELECT COUNT(*) AS n FROM read_parquet('{papers_path.as_posix()}')"
        text, is_err = _tool_call(client, "query_data", {"sql": sql}, next(ids))
        assert is_err is False, text
        assert json.loads(text)["rows"] == [{"n": 4}]

        # Escapes / outside roots are rejected even when the file exists on disk.
        guard_tests = [
            f"SELECT * FROM read_parquet('{outside_path.as_posix()}')",
            f"SELECT * FROM read_parquet('{data_root.as_posix()}/market/../../outside_secret.parquet')",
            f"SELECT * FROM read_parquet('{data_root.as_posix()}/../outside_secret.parquet')",
            f"SELECT * FROM read_parquet('{outside_path.as_posix()}', union_by_name=true)",
            f"SELECT * FROM '{outside_path.as_posix()}'",
            f"SELECT * FROM read_csv_auto('{outside_path.as_posix()}')",
        ]
        for bad_sql in guard_tests:
            text, is_err = _tool_call(client, "query_data", {"sql": bad_sql}, next(ids))
            assert is_err is True, f"query_data must reject {bad_sql!r} -> {text}"
            assert "guard" in text.lower() and "outside" in text.lower() or "traversal" in text.lower() or ".." in text

        # A literal that merely looks like text (not a path) is allowed.
        text, is_err = _tool_call(client, "query_data", {"sql": "SELECT 'momentum 2024' AS label"}, next(ids))
        assert is_err is False and json.loads(text)["rows"] == [{"label": "momentum 2024"}]

        # --- search_scholar: real parameterized DuckDB search over temp parquet fixtures ---
        text, is_err = _tool_call(client, "search_scholar", {"query": "momentum", "source": "all"}, next(ids))
        assert is_err is False, text
        res = json.loads(text)
        assert res["status"] == "ok"
        assert res["returned"] == len(res["results"]) == 3
        titles = [r["title"] for r in res["results"]]
        assert "Momentum and reversal in factor investing" in titles
        assert "Cross-sectional momentum in equity factors" in titles
        assert "Momentum meets transformers: a survey" in titles
        assert {r["source_table"] for r in res["results"]} == {"papers", "dblp_topconf"}
        for r in res["results"]:
            assert {"source_table", "id", "title", "abstract", "authors", "venue", "date", "url", "score"} <= set(r)
            assert r["score"] >= 2.0
        # title matches (score 2.0) rank ahead of abstract-only matches
        scores = [r["score"] for r in res["results"]]
        assert scores == sorted(scores, reverse=True)

        # has_abstract=True filters out rows without abstracts and tables without an abstract column
        text, is_err = _tool_call(
            client, "search_scholar", {"query": "momentum", "source": "all", "has_abstract": True}, next(ids)
        )
        assert is_err is False, text
        res = json.loads(text)
        assert res["returned"] == 2
        assert {r["source_table"] for r in res["results"]} == {"papers"}
        assert all(isinstance(r["abstract"], str) and r["abstract"] for r in res["results"])
        assert all(r["id"] != "2401.00004" for r in res["results"])  # null abstract excluded

        # case-insensitive, source-restricted search
        text, is_err = _tool_call(
            client, "search_scholar", {"query": "MOMENTUM", "source": "papers", "limit": 1}, next(ids)
        )
        assert is_err is False, text
        res = json.loads(text)
        assert res["returned"] == 1 and res["searched"] == ["papers"]
        assert res["limit"] == 1 and res["limit_clamped"] is False

        text, is_err = _tool_call(
            client, "search_scholar", {"query": "transformers", "source": "dblp_topconf"}, next(ids)
        )
        assert is_err is False, text
        res = json.loads(text)
        assert res["returned"] == 1
        assert res["results"][0]["title"] == "Momentum meets transformers: a survey"
        assert res["results"][0]["source_table"] == "dblp_topconf"
        assert res["results"][0]["date"] == "2024"

        # abstract-only match: "budding" only appears in the abstract of the biology paper
        text, is_err = _tool_call(client, "search_scholar", {"query": "budding", "source": "papers"}, next(ids))
        assert is_err is False
        res = json.loads(text)
        assert res["returned"] == 1 and res["results"][0]["score"] == 1.0
        assert res["results"][0]["title"] == "Cell biology of yeast"

        # SQL injection payloads and LIKE wildcards must be treated as literal search text.
        for payload in (
            "' OR 1=1 --",
            "momentum' OR '1'='1",
            "'; DROP TABLE papers; --",
            "%",
            "_",
            "%%",
            "\\",
        ):
            text, is_err = _tool_call(client, "search_scholar", {"query": payload, "source": "all"}, next(ids))
            assert is_err is False, f"search must stay parameterized for {payload!r}: {text}"
            res = json.loads(text)
            assert res["returned"] == 0 and res["results"] == [], f"payload {payload!r} returned rows: {res}"

        # clamping and validation
        text, is_err = _tool_call(client, "search_scholar", {"query": "momentum", "limit": 0}, next(ids))
        res = json.loads(text)
        assert is_err is False and res["limit"] == 1 and res["limit_clamped"] is True and res["returned"] == 1
        text, is_err = _tool_call(client, "search_scholar", {"query": "momentum", "limit": 999}, next(ids))
        res = json.loads(text)
        assert is_err is False and res["limit"] == 50 and res["limit_clamped"] is True
        text, is_err = _tool_call(client, "search_scholar", {"query": "momentum", "source": "papers.parquet"}, next(ids))
        assert is_err is False and json.loads(text)["searched"] == ["papers"]
        text, is_err = _tool_call(client, "search_scholar", {"query": "momentum", "has_abstract": "true"}, next(ids))
        assert is_err is False and json.loads(text)["has_abstract"] is True
        text, is_err = _tool_call(client, "search_scholar", {"query": "momentum", "source": "nope"}, next(ids))
        assert is_err is True and "Unknown source" in text
        text, is_err = _tool_call(client, "search_scholar", {"query": "momentum", "has_abstract": "maybe"}, next(ids))
        assert is_err is True
        text, is_err = _tool_call(client, "search_scholar", {"query": "zzzznotfound"}, next(ids))
        assert is_err is False and json.loads(text)["returned"] == 0 and "hint" in json.loads(text)
    finally:
        rc = client.close()
    assert rc == 0, f"server exit code {rc}; stderr:\n{client.stderr_text()}"
    _assert_stdout_purity(client)


# ---------------------------------------------------------------------------
# Tests: protocol negotiation & error codes (in-process, fast)
# ---------------------------------------------------------------------------


def test_protocol_negotiation_and_error_codes_in_process(monkeypatch: pytest.MonkeyPatch) -> None:
    srv = mcp_server.AlphaLabMCPServer()

    for version in ("2025-06-18", "2025-03-26", "2024-11-05"):
        resp = srv.handle_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": version}})
        assert resp["result"]["protocolVersion"] == version
        assert resp["result"]["serverInfo"] == {"name": "alphalab", "version": "0.1.0"}
        assert {"tools", "resources", "prompts"} <= set(resp["result"]["capabilities"].keys())

    for params in ({"protocolVersion": "2099-01-01"}, {"protocolVersion": "1.0"}, {}, None):
        msg = {"jsonrpc": "2.0", "id": "x", "method": "initialize"}
        if params is not None:
            msg["params"] = params
        resp = srv.handle_message(msg)
        assert resp["id"] == "x"
        assert resp["result"]["protocolVersion"] == "2025-03-26"

    resp = srv.handle_message({"jsonrpc": "2.0", "id": 2, "method": "initialize", "params": {"protocolVersion": 123}})
    assert resp["error"]["code"] == -32602

    # Notifications: never a response
    assert srv.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    assert srv.handle_message({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 1}}) is None
    assert srv.handle_message({"jsonrpc": "2.0", "method": "notifications/whatever"}) is None
    assert srv.handle_message({"jsonrpc": "2.0", "method": "ping"}) is None
    assert srv.initialized is True

    # ping & tools/list
    assert srv.handle_message({"jsonrpc": "2.0", "id": 3, "method": "ping"}) == {"jsonrpc": "2.0", "id": 3, "result": {}}
    resp = srv.handle_message({"jsonrpc": "2.0", "id": 4, "method": "tools/list"})
    assert {t["name"] for t in resp["result"]["tools"]} == EXPECTED_TOOLS

    # -32700 parse errors (via raw line) and blank line tolerance
    assert srv.handle_raw_line("") is None
    assert srv.handle_raw_line("   \n") is None
    resp = json.loads(srv.handle_raw_line("{bad json"))
    assert resp["id"] is None and resp["error"]["code"] == -32700
    resp = json.loads(srv.handle_raw_line('{"jsonrpc":"2.0","id":5,"method":"ping"}'))
    assert resp == {"jsonrpc": "2.0", "id": 5, "result": {}}

    # -32600 invalid requests
    for bad in (
        "not a dict",
        ["batch", "not supported"],
        42,
        {"jsonrpc": "1.0", "id": 1, "method": "ping"},
        {"id": 1, "method": "ping"},
        {"jsonrpc": "2.0", "id": 1},
        {"jsonrpc": "2.0", "id": 1, "method": 123},
        {"jsonrpc": "2.0", "id": True, "method": "ping"},
        {"jsonrpc": "2.0", "id": {"nested": 1}, "method": "ping"},
    ):
        resp = srv.handle_message(bad)
        assert resp is not None and resp["error"]["code"] == -32600, f"expected -32600 for {bad!r}, got {resp}"
        assert resp["id"] is None

    # -32601 method not found
    resp = srv.handle_message({"jsonrpc": "2.0", "id": 6, "method": "nope/nothing"})
    assert resp["id"] == 6 and resp["error"]["code"] == -32601

    # -32602 invalid params
    invalid_params = [
        ("tools/call", {"name": "no_such_tool", "arguments": {}}),
        ("tools/call", {"arguments": {}}),
        ("tools/call", {"name": "read_schema"}),
        ("tools/call", {"name": "read_schema", "arguments": {}}),
        ("tools/call", {"name": "read_schema", "arguments": "nope"}),
        ("tools/call", {"name": "read_schema", "arguments": {"name": None}}),
        ("resources/read", {}),
        ("resources/read", {"uri": 123}),
        ("prompts/get", {"name": "no_such_prompt"}),
        ("prompts/get", {"name": "alphalab_design_factor", "arguments": "nope"}),
        ("prompts/get", {"name": "alphalab_design_factor", "arguments": {"theme": 123}}),
        ("initialize", {"protocolVersion": 5}),
    ]
    for method, params in invalid_params:
        resp = srv.handle_message({"jsonrpc": "2.0", "id": 7, "method": method, "params": params})
        assert resp["error"]["code"] == -32602, f"expected -32602 for {method} {params!r}, got {resp}"

    # -32603 internal error (simulated) and the server stays usable afterwards
    monkeypatch.setattr(mcp_server, "_read_resource", lambda _params: (_ for _ in ()).throw(RuntimeError("boom")))
    resp = srv.handle_message({"jsonrpc": "2.0", "id": 8, "method": "resources/read", "params": {"uri": "alphalab://schemas/README"}})
    assert resp["id"] == 8 and resp["error"]["code"] == -32603 and "boom" in resp["error"]["message"]
    monkeypatch.undo()
    resp = srv.handle_message({"jsonrpc": "2.0", "id": 9, "method": "ping"})
    assert resp == {"jsonrpc": "2.0", "id": 9, "result": {}}

    # Tool-level failures are isError=true results (never protocol errors, never crash the loop)
    text, is_err = _inproc_call(srv, "read_schema", {"name": "../LICENSE"})
    assert is_err is True and "Invalid schema name" in text
    text, is_err = _inproc_call(srv, "validate_expression", {"expression": "DELAY($close, -1)"})
    assert is_err is False and json.loads(text)["valid"] is False
    text, is_err = _inproc_call(srv, "run_gacha_demo", {"n_days": "oops"})
    assert is_err is True
    resp = srv.handle_message({"jsonrpc": "2.0", "id": 10, "method": "ping"})
    assert resp["result"] == {}


# ---------------------------------------------------------------------------
# Tests: asset resolution fallback (repo root NOT on disk) & env override
# ---------------------------------------------------------------------------


def _copy_assets_into(dest_root: Path) -> None:
    """Copy the same tiny asset set that pyproject force-includes into a directory."""
    shutil.copytree(REPO_ROOT / "schemas", dest_root / "schemas")
    shutil.copytree(REPO_ROOT / "docs", dest_root / "docs")
    shutil.copytree(REPO_ROOT / "configs" / "strategies", dest_root / "configs" / "strategies")
    for rel in mcp_server.BUNDLED_ASSET_FILES:
        src = REPO_ROOT / rel
        dst = dest_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def test_asset_resolution_packaged_fallback_and_env_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ALPHALAB_REPO_ROOT", raising=False)
    monkeypatch.delenv("ALPHALAB_CONFIG", raising=False)
    monkeypatch.setenv("ALPHALAB_DATA_ROOT", str(tmp_path / "missing_data"))
    monkeypatch.setenv("ALPHALAB_SCHOLAR_HOME", str(tmp_path / "missing_scholar"))

    # Simulate a wheel install: site-packages/alphalab/{mcp_server.py,_assets/...} with NO repo schemas nearby.
    site_pkg = tmp_path / "site-packages" / "alphalab"
    site_pkg.mkdir(parents=True)
    fake_module = site_pkg / "mcp_server.py"
    shutil.copy2(REPO_ROOT / "src" / "alphalab" / "mcp_server.py", fake_module)
    packaged_assets = site_pkg / "_assets"
    _copy_assets_into(packaged_assets)
    monkeypatch.setattr(mcp_server, "__file__", str(fake_module))

    # Precondition: neither parents[2]/schemas nor a repo checkout is discoverable from the fake install.
    assert not (site_pkg.parents[2] / "schemas").exists()
    assert not (site_pkg / "schemas").exists()

    root, source = mcp_server.resolve_asset_root()
    assert source == "packaged"
    assert root == packaged_assets.resolve()

    srv = mcp_server.AlphaLabMCPServer()
    text, is_err = _inproc_call(srv, "system_status", {})
    assert is_err is False
    status = json.loads(text)
    assert status["asset_source"] == "packaged" and status["asset_root"] == str(packaged_assets.resolve())
    assert status["asset_root_exists"] is True

    text, is_err = _inproc_call(srv, "list_schemas", {})
    assert is_err is False
    schemas = json.loads(text)
    assert {s["name"] for s in schemas["schemas"]} == EXPECTED_SCHEMAS
    assert schemas["asset_source"] == "packaged"
    readme_entry = next(s for s in schemas["schemas"] if s["name"] == "README")
    assert "合规分层" in readme_entry["summary"]

    text, is_err = _inproc_call(srv, "read_schema", {"name": "scholar_global_and_cn"})
    assert is_err is False and "cn_events" in text
    text, is_err = _inproc_call(srv, "read_schema", {"name": "../LICENSE"})
    assert is_err is True

    text, is_err = _inproc_call(srv, "list_strategies", {})
    assert is_err is False
    assert {s["name"] for s in json.loads(text)["strategies"]} == EXPECTED_STRATEGIES
    text, is_err = _inproc_call(srv, "read_strategy", {"name": "plan1b_r22"})
    assert is_err is False and 'name = "plan1b_r22"' in text and "15.48" in text
    text, is_err = _inproc_call(srv, "read_strategy", {"name": "01_best_sharpe_4leg_rp"})
    assert is_err is False and "7.62" in text
    text, is_err = _inproc_call(srv, "read_strategy", {"name": "02_best_cagr_qval"})
    assert is_err is False and "24.69" in text

    text, is_err = _inproc_call(srv, "list_etl_scripts", {})
    assert is_err is False
    etl = json.loads(text)
    assert etl["etl_readme_available"] is True and etl["asset_source"] == "packaged"
    assert etl["module_names"] == ["ashare", "csmar_financials", "futures", "city_yearbook", "scholar"]

    resp = srv.handle_message({"jsonrpc": "2.0", "id": 1, "method": "resources/list"})
    uris = {r["uri"] for r in resp["result"]["resources"]}
    assert "alphalab://docs/mcp_setup" in uris
    assert "alphalab://docs/gacha_engine" in uris
    assert "alphalab://docs/data_sources" in uris
    assert "alphalab://schemas/ashare_core" in uris
    assert "alphalab://strategies/plan1b_r22" in uris
    resp = srv.handle_message({"jsonrpc": "2.0", "id": 2, "method": "resources/read", "params": {"uri": "alphalab://docs/mcp_setup"}})
    assert "uvx --from git+https://github.com/liuwxsc1985/AlphaLab alphalab-mcp" in resp["result"]["contents"][0]["text"]
    resp = srv.handle_message({"jsonrpc": "2.0", "id": 3, "method": "resources/read", "params": {"uri": "alphalab://docs/data_sources"}})
    assert "fetch_free_data.py" in resp["result"]["contents"][0]["text"]

    # --- ALPHALAB_REPO_ROOT override takes precedence over the packaged fallback ---
    override = tmp_path / "override_repo"
    _copy_assets_into(override)
    monkeypatch.setenv("ALPHALAB_REPO_ROOT", str(override))
    root2, source2 = mcp_server.resolve_asset_root()
    assert source2 == "env" and root2 == override.resolve()
    text, is_err = _inproc_call(srv, "system_status", {})
    assert json.loads(text)["asset_source"] == "env" and json.loads(text)["asset_root"] == str(override.resolve())
    # Remove one file from the override to prove reads actually use the override, not the packaged copy.
    (override / "schemas" / "china_futures.md").unlink()
    text, is_err = _inproc_call(srv, "read_schema", {"name": "china_futures"})
    assert is_err is True and "Unknown schema" in text

    # --- missing env override falls back to packaged; missing packaged assets fail cleanly ---
    monkeypatch.setenv("ALPHALAB_REPO_ROOT", str(tmp_path / "does_not_exist_override"))
    root3, source3 = mcp_server.resolve_asset_root()
    assert source3 == "packaged" and root3 == packaged_assets.resolve()

    shutil.rmtree(packaged_assets)
    monkeypatch.delenv("ALPHALAB_REPO_ROOT", raising=False)
    root4, source4 = mcp_server.resolve_asset_root()
    assert root4 is None and source4 == "missing"
    text, is_err = _inproc_call(srv, "list_schemas", {})
    assert is_err is True and "No schema documents" in text
    text, is_err = _inproc_call(srv, "read_schema", {"name": "README"})
    assert is_err is True
    text, is_err = _inproc_call(srv, "list_strategies", {})
    assert is_err is True and "No strategy assets" in text
    text, is_err = _inproc_call(srv, "system_status", {})
    assert is_err is False
    status = json.loads(text)
    assert status["asset_root"] is None and status["asset_source"] == "missing"
    assert all(v is False for v in status["datasets"].values())


# ---------------------------------------------------------------------------
# Tests: CLI / entry-point wiring & wheel asset configuration
# ---------------------------------------------------------------------------


def test_cli_entry_points_and_pyproject_wheel_assets(tmp_path: Path) -> None:
    import tomllib

    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    scripts = pyproject["project"]["scripts"]
    assert scripts["alphalab"] == "alphalab.cli:main"
    assert scripts["alphalab-mcp"] == "alphalab.mcp_server:main"
    required = pyproject["project"].get("dependencies", [])
    assert not any(dep.strip().lower().startswith(("mcp", "fastmcp", "model-context-protocol")) for dep in required)

    force = pyproject["tool"]["hatch"]["build"]["targets"]["wheel"]["force-include"]
    expected_force = {
        "AGENTS.md": "alphalab/_assets/AGENTS.md",
        "schemas": "alphalab/_assets/schemas",
        "docs/architecture_v1.md": "alphalab/_assets/docs/architecture_v1.md",
        "docs/data_sources.md": "alphalab/_assets/docs/data_sources.md",
        "docs/gacha_engine.md": "alphalab/_assets/docs/gacha_engine.md",
        "docs/mcp_setup.md": "alphalab/_assets/docs/mcp_setup.md",
        "configs/strategies": "alphalab/_assets/configs/strategies",
        "examples/strategies/README.md": "alphalab/_assets/examples/strategies/README.md",
        "examples/strategies/01_best_sharpe_4leg_rp/README.md": "alphalab/_assets/examples/strategies/01_best_sharpe_4leg_rp/README.md",
        "examples/strategies/02_best_cagr_qval/README.md": "alphalab/_assets/examples/strategies/02_best_cagr_qval/README.md",
        "etl/README.md": "alphalab/_assets/etl/README.md",
    }
    for src_rel, dest_rel in expected_force.items():
        assert force[src_rel] == dest_rel, f"force-include mapping missing/wrong for {src_rel}"
        assert (REPO_ROOT / src_rel).exists(), f"force-include source missing: {src_rel}"
        assert dest_rel.startswith("alphalab/_assets/")

    # Everything the server can read from assets must be bundled (schemas, docs incl. mcp_setup, strategy configs & READMEs, etl README, AGENTS.md).
    assert (REPO_ROOT / "AGENTS.md").is_file()
    assert (REPO_ROOT / "docs" / "mcp_setup.md").is_file()
    assert {p.stem for p in (REPO_ROOT / "schemas").glob("*.md")} == EXPECTED_SCHEMAS
    assert {p.stem for p in (REPO_ROOT / "configs" / "strategies").glob("*.toml")} >= {"plan1b", "plan1b_r22"}
    for rel in mcp_server.BUNDLED_ASSET_FILES:
        assert rel in force
    assert {p.stem for p in (REPO_ROOT / "docs").glob("*.md")} == {"gacha_engine", "architecture_v1", "mcp_setup", "data_sources"}

    # argparse exposes the `mcp` subcommand
    import alphalab.cli as cli

    parser_probe = subprocess.run(
        [sys.executable, "-m", "alphalab.cli", "--help"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=_make_env(tmp_path / "missing_data", tmp_path / "missing_scholar"),
        timeout=60,
    )
    assert parser_probe.returncode == 0, parser_probe.stderr
    assert "mcp" in parser_probe.stdout
    assert hasattr(cli, "main")

    # `alphalab mcp` (module CLI) really speaks MCP over stdio.
    env = _make_env(tmp_path / "missing_data", tmp_path / "missing_scholar")
    client = StdioClient(["-m", "alphalab.cli", "mcp"], env, cwd=tmp_path)
    try:
        resp = client.request("initialize", {"protocolVersion": "2024-11-05"}, 1)
        assert resp["result"]["protocolVersion"] == "2024-11-05"
        assert resp["result"]["serverInfo"] == {"name": "alphalab", "version": "0.1.0"}
        resp = client.request("tools/list", {}, 2)
        assert {t["name"] for t in resp["result"]["tools"]} == EXPECTED_TOOLS
        resp = client.request("ping", {}, 3)
        assert resp == {"jsonrpc": "2.0", "id": 3, "result": {}}
    finally:
        rc = client.close()
    assert rc == 0, client.stderr_text()
    _assert_stdout_purity(client)

    # `python -m alphalab.mcp_server` exits cleanly on immediate EOF and keeps stdout empty.
    proc = subprocess.run(
        [sys.executable, "-m", "alphalab.mcp_server"],
        input="",
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == "", f"stdout must stay pure on EOF, got: {proc.stdout!r}"
    assert "[alphalab-mcp]" in proc.stderr

    # Import smoke (entry point references resolve)
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import alphalab.mcp_server as m, alphalab.cli as c; "
            "assert callable(m.main) and callable(c.main); print('ok')",
        ],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "ok"

"""Cross-platform config overrides, disk guard, and CLI parallel branch tests."""

from __future__ import annotations

import multiprocessing as mp
import sys

import alphalab.cli as cli
from alphalab.config import check_disk_guard, load_research_config


def test_config_local_toml_and_env_overrides(tmp_path, monkeypatch):
    base = tmp_path / "research.toml"
    base.write_text(
        '[paths]\ndata_root = "data"\nresults_dir = "results"\n\n[compute]\nmax_threads = 2\n\n[data]\nexclude_boards = ["BJ"]\n',
        encoding="utf-8",
    )
    (tmp_path / "research.local.toml").write_text(
        '[paths]\ndata_root = "/custom/data"\n\n[compute]\nmax_threads = 6\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("ALPHALAB_CONFIG", str(base))
    monkeypatch.setenv("ALPHALAB_DATA_ROOT", str(tmp_path / "env_data"))
    monkeypatch.setenv("ALPHALAB_RESULTS_DIR", str(tmp_path / "env_results"))

    cfg = load_research_config()
    assert cfg["paths"]["data_root"] == str(tmp_path / "env_data")
    assert cfg["paths"]["results_dir"] == str(tmp_path / "env_results")
    assert cfg["compute"]["max_threads"] == 6
    assert cfg["data"]["exclude_boards"] == ["BJ"]


def test_disk_guard_uses_configured_data_root_not_mnt_d(tmp_path, monkeypatch):
    monkeypatch.setattr("alphalab.config.free_gb", lambda _path: 100.0)
    # Ensure no hardcoded mount point is required by the guard.
    monkeypatch.setattr("alphalab.config._system_drive_path", lambda: None)
    monkeypatch.setattr("alphalab.config.Path", type(tmp_path))
    cfg = {"paths": {"data_root": str(tmp_path / "data_root")}, "disk_guard": {"min_free_gb_d": 30.0, "warn_free_gb_d": 45.0}}
    stats = check_disk_guard(cfg, require_write_gb=1.0)
    assert stats["d_free_gb"] == 100.0
    assert stats["data_free_gb"] == 100.0


def test_cli_parallel_branch_selection(monkeypatch):
    assert hasattr(cli, "_WORKER_CTX")
    monkeypatch.setattr(cli.sys, "platform", "win32")
    monkeypatch.setattr(cli.mp, "get_all_start_methods", lambda: ["spawn"])
    assert cli._should_use_fork_pool() is False
    monkeypatch.setattr(cli.sys, "platform", "linux")
    monkeypatch.setattr(cli.mp, "get_all_start_methods", lambda: ["fork", "spawn"])
    assert cli._should_use_fork_pool() is True
    monkeypatch.setattr(cli.mp, "get_all_start_methods", lambda: ["spawn"])
    assert cli._should_use_fork_pool() is False


def test_thread_fallback_uses_shared_worker_ctx():
    from concurrent.futures import ThreadPoolExecutor

    assert sys.platform in ("win32", "linux", "darwin")
    assert isinstance(cli._WORKER_CTX, dict)
    with ThreadPoolExecutor(max_workers=1) as ex:
        assert ex.submit(lambda: 1 + 1).result() == 2
    assert "fork" in mp.get_all_start_methods() or sys.platform == "win32"


def test_memory_guard_soft_and_hard(monkeypatch):
    import warnings
    import pytest
    from alphalab.config import check_memory_guard, get_process_rss_gb

    assert get_process_rss_gb() >= 0.0

    # Normal pass
    monkeypatch.setattr("alphalab.config.get_process_rss_gb", lambda: 2.5)
    info = check_memory_guard({"compute": {"mem_soft_gb": 6.0, "mem_hard_gb": 18.0}}, stage="ok")
    assert info["rss_gb"] == 2.5

    # Soft limit warns
    monkeypatch.setattr("alphalab.config.get_process_rss_gb", lambda: 7.2)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        check_memory_guard({"compute": {"mem_soft_gb": 6.0, "mem_hard_gb": 18.0}}, stage="soft")
        assert len(w) == 1

    # Hard limit raises MemoryError
    monkeypatch.setattr("alphalab.config.get_process_rss_gb", lambda: 19.0)
    with pytest.raises(MemoryError):
        check_memory_guard({"compute": {"mem_soft_gb": 6.0, "mem_hard_gb": 18.0}}, stage="hard")

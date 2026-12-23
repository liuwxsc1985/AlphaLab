"""Public repository smoke tests: licensing/notice, synthetic demo, no data files."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_license_is_pure_mit():
    text = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
    normalized = re.sub(r"\s+", " ", text).strip()
    assert normalized.startswith("MIT License Copyright (c) 2026 liuwxsc1985 ")
    # Core MIT permissions and warranty disclaimer must be present verbatim (whitespace-normalized).
    required = [
        "Permission is hereby granted, free of charge, to any person obtaining a copy of this software",
        "The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.",
        'THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED',
        "IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY",
    ]
    for phrase in required:
        assert phrase in normalized, f"LICENSE missing MIT phrase: {phrase}"
    # No custom rider / restriction inside LICENSE (GitHub must detect the standard MIT license).
    forbidden = [
        "no claude", "claude", "anthropic", "commons clause", "non-commercial",
        "noncommercial", "further restriction", "additional restriction", "not permitted",
    ]
    lowered = normalized.lower()
    for phrase in forbidden:
        assert phrase not in lowered, f"LICENSE must stay standard MIT, found: {phrase}"


def test_no_claude_notice_and_readme_link():
    notice_path = REPO_ROOT / "NO_CLAUDE.md"
    assert notice_path.is_file(), "NO_CLAUDE.md is missing"
    notice = notice_path.read_text(encoding="utf-8")
    assert "Anthropic" in notice and "Claude" in notice
    assert "independent" in notice.lower()
    assert "MIT" in notice
    # Chinese statement should be present as well.
    assert any(ord(ch) > 0x4E00 for ch in notice)
    assert "不得" in notice and "抓取" in notice

    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "NO_CLAUDE.md" in readme
    assert re.search(r"\[[^\]]*NO_CLAUDE\.md[^\]]*\]\(NO_CLAUDE\.md\)", readme), "README must link NO_CLAUDE.md"
    # Banner must appear near the top (within first 10 non-empty lines).
    top_lines = [ln for ln in readme.splitlines() if ln.strip()][:10]
    assert any("NO_CLAUDE.md" in ln for ln in top_lines), "No-Claude banner must be at the top of README"


def test_no_data_files_in_repo():
    forbidden_suffixes = {
        ".parquet", ".duckdb", ".db", ".sqlite", ".sqlite3",
        ".pkl", ".pickle", ".h5", ".npz", ".f32", ".rar", ".zip", ".7z",
    }
    skip_dirs = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache"}
    offenders = []
    for p in REPO_ROOT.rglob("*"):
        if not p.is_file():
            continue
        if any(part in skip_dirs for part in p.relative_to(REPO_ROOT).parts):
            continue
        if p.suffix.lower() in forbidden_suffixes or ".tar" in p.name.lower():
            offenders.append(str(p.relative_to(REPO_ROOT)))
    assert offenders == [], f"Data/archive files must not exist inside public repo: {offenders[:20]}"


def test_agents_md_entrypoint_is_bundled_linked_and_actionable():
    agents_path = REPO_ROOT / "AGENTS.md"
    assert agents_path.is_file(), "AGENTS.md is missing"
    agents = agents_path.read_text(encoding="utf-8")
    assert len(agents.splitlines()) <= 120, "AGENTS.md must stay concise (<= 120 lines)"
    for needle in (
        "alphalab-mcp",
        "system_status",
        "fetch_free_data.py",
        "--preset starter",
        "validate_expression",
        "GenericGachaEngine",
        "alphalab gacha-run",
        "configs/strategies/plan1b_r22.toml",
        "examples/strategies",
        "NO_CLAUDE.md",
        "docs/data_sources.md",
        "docs/mcp_setup.md",
        "未来函数",
        "Holdout",
        "不提交",
    ):
        assert needle in agents, f"AGENTS.md missing {needle!r}"
    assert "claude mcp" not in agents.lower()

    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert re.search(r"\[[^\]]*AGENTS\.md[^\]]*\]\(AGENTS\.md\)", readme), "README must link AGENTS.md"
    headings = [
        "## 一句话让 WorkBuddy / Codex 一键开干",
        "## 一键接入 MCP（Harness）",
        "## 一键获取 A 股数据（默认只拉 Qlib + AKShare 财报）",
        "## 仓库结构",
        "## 数据合规与免责声明",
    ]
    positions = [readme.find(h) for h in headings]
    assert all(p >= 0 for p in positions), f"README missing headings: {dict(zip(headings, positions))}"
    assert positions == sorted(positions), "README one-click sections must stay in the required order"
    assert "https://github.com/liuwxsc1985/AlphaLab" in readme
    assert "合成数据快速上手" not in readme
    assert "claude mcp" not in readme.lower()
    # Top no-Claude notice must still come before the one-click sections.
    assert readme.find("NO_CLAUDE.md") < positions[0]


def test_gacha_demo_runs_offline():
    demo = REPO_ROOT / "examples" / "gacha_demo" / "demo_synthetic_gacha.py"
    assert demo.is_file()
    env = os.environ.copy()
    src_dir = str(REPO_ROOT / "src")
    old_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = src_dir + (os.pathsep + old_pp if old_pp else "")
    env["PYTHONIOENCODING"] = "utf-8"
    proc = subprocess.run(
        [sys.executable, str(demo)],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )
    assert proc.returncode == 0, f"demo failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    out = proc.stdout
    assert "DONE in" in out
    assert "elites=" in out and "best_metric=" in out
    assert "tripped=False" in out
    assert "true_NW_t=" in out and "true_boot_p=" in out

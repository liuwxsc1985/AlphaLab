"""Offline tests for the beginner-friendly data-source guide and free fetcher."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
FETCHER = REPO_ROOT / "etl" / "fetch_free_data.py"
GUIDE = REPO_ROOT / "docs" / "data_sources.md"
README = REPO_ROOT / "README.md"

sys.path.insert(0, str(REPO_ROOT / "etl"))
import fetch_free_data  # noqa: E402


def _run_fetcher(*args: str, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    env.pop("OPENALEX_API_KEY", None)
    env.pop("S2_API_KEY", None)
    env.pop("ALPHALAB_SCHOLAR_REFERENCE", None)
    env.pop("ALPHALAB_SCHOLAR_HOME", None)
    return subprocess.run(
        [sys.executable, str(FETCHER), *args],
        cwd=str(cwd or REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        timeout=60,
    )


def _iter_displayed_commands(stdout: str) -> list[str]:
    return [line.strip()[2:].strip() for line in stdout.splitlines() if line.strip().startswith("$ python ")]


def _script_from_display_command(cmd: str) -> Path:
    parts = cmd.split()
    assert len(parts) >= 2 and parts[0] == "python", f"unexpected command: {cmd!r}"
    return REPO_ROOT / parts[1]


def test_list_prints_datasets_presets_and_outputs() -> None:
    proc = _run_fetcher("--list")
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout
    assert "OUTPUT (approx)" in out and "DESCRIPTION" in out
    for key in fetch_free_data.DATASET_ORDER:
        assert key in out, f"--list missing dataset key {key}"
    for preset in fetch_free_data.PRESET_ORDER:
        assert preset in out, f"--list missing preset {preset}"
    # Preset membership is shown in the table.
    assert "starter, macro, factors, all_free" in out.replace("\n", " ") or "kf_fred" in out
    assert "OpenAlex" in out and "Kenneth French" in out
    assert "docs/data_sources.md" in out


def test_starter_dry_run_makes_no_writes_and_points_to_real_scripts(tmp_path: Path) -> None:
    home = tmp_path / "scholar_home"
    proc = _run_fetcher("--preset", "starter", "--dry-run", "--home", str(home))
    assert proc.returncode == 0, proc.stderr
    assert not home.exists(), "--dry-run must not create the home directory or write files"
    out = proc.stdout
    assert "dry-run" in out.lower()
    assert f"ALPHALAB_SCHOLAR_HOME={home}" in out
    cmds = _iter_displayed_commands(out)
    assert len(cmds) == 4, out
    scripts = [_script_from_display_command(cmd) for cmd in cmds]
    for script in scripts:
        assert script.is_file(), f"command references missing script: {script}"
    # Dependency order: OSAP before KF/FRED cross-check.
    names = [s.name for s in scripts]
    assert names.index("fetch_osap.py") < names.index("fetch_kf_fred.py")
    # --home is forwarded to scripts that support it; env-only scripts stay env-driven.
    assert "--home" in cmds[names.index("fetch_osap.py")]
    assert "--home" not in cmds[names.index("fetch_kf_fred.py")]
    # cn_macro uses env only, so its dry-run command should not carry an invented --home flag.
    cn_macro_cmd = cmds[names.index("fetch_cn_macro.py")]
    assert "--home" not in cn_macro_cmd and "fetch_cn_macro.py" in cn_macro_cmd
    hf_cmd = cmds[names.index("fetch_hf_papers.py")]
    assert "--home" in hf_cmd
    # OSAP selected => KF/FRED validation is not skipped.
    assert "--skip-validate" not in cmds[names.index("fetch_kf_fred.py")]


def test_all_presets_dry_run_and_only_validation(tmp_path: Path) -> None:
    home = tmp_path / "home"
    for preset in fetch_free_data.PRESET_ORDER:
        proc = _run_fetcher("--preset", preset, "--dry-run", "--home", str(home))
        assert proc.returncode == 0, f"{preset}: {proc.stderr}"
        cmds = _iter_displayed_commands(proc.stdout)
        assert cmds, f"{preset} produced no commands"
        for cmd in cmds:
            script = _script_from_display_command(cmd)
            assert script.is_file(), f"{preset} references missing script: {script}"
        assert not home.exists()

    # Unknown key is rejected cleanly.
    bad = _run_fetcher("--only", "osap,not_a_source", "--dry-run", "--home", str(home))
    assert bad.returncode != 0 and "未知数据集" in bad.stderr

    # --only kf_fred without OSAP on disk => --skip-validate is added.
    only_kf = _run_fetcher("--only", "kf_fred", "--dry-run", "--home", str(home))
    assert only_kf.returncode == 0, only_kf.stderr
    kf_cmd = _iter_displayed_commands(only_kf.stdout)[0]
    assert "--skip-validate" in kf_cmd and "fetch_kf_fred.py" in kf_cmd

    # papers preset includes real scholar.py sync and the three paper fetchers.
    papers = _run_fetcher("--preset", "papers", "--dry-run", "--home", str(home))
    assert papers.returncode == 0, papers.stderr
    scripts = [_script_from_display_command(c).name for c in _iter_displayed_commands(papers.stdout)]
    assert scripts == ["scholar.py", "fetch_hf_papers.py", "fetch_nber_repec.py", "fetch_cross_bio_dblp.py"]
    assert " sync" in _iter_displayed_commands(papers.stdout)[0]


def test_cn_events_and_s2_plan_details(tmp_path: Path) -> None:
    home = tmp_path / "scholar_home"
    cn = _run_fetcher("--preset", "cn", "--dry-run", "--home", str(home))
    assert cn.returncode == 0, cn.stderr
    cn_cmds = _iter_displayed_commands(cn.stdout)
    assert any("fetch_cn_macro.py" in c for c in cn_cmds)
    # Reference security.parquet is absent in tmp home => fetch-only + build-only fallback.
    ev_cmds = [c for c in cn_cmds if "fetch_cn_events.py" in c]
    assert len(ev_cmds) == 2 and "--fetch-only" in ev_cmds[0] and "--build-only" in ev_cmds[1]

    # If the reference table exists, a single full command is planned.
    ref = home.parent / "data" / "reference" / "security.parquet"
    ref.parent.mkdir(parents=True)
    ref.write_bytes(b"placeholder")
    cn2 = _run_fetcher("--preset", "cn", "--dry-run", "--home", str(home))
    assert cn2.returncode == 0, cn2.stderr
    ev_cmds2 = [c for c in _iter_displayed_commands(cn2.stdout) if "fetch_cn_events.py" in c]
    assert len(ev_cmds2) == 1 and "--fetch-only" not in ev_cmds2[0] and "--build-only" not in ev_cmds2[0]

    s2 = _run_fetcher("--only", "s2_citations", "--dry-run", "--home", str(home))
    assert s2.returncode == 0, s2.stderr
    s2_cmd = _iter_displayed_commands(s2.stdout)[0]
    assert "fetch_s2_citations.py" in s2_cmd and "--from papers" in s2_cmd
    assert "papers.parquet" in s2_cmd and "s2_citations.parquet" in s2_cmd
    assert "S2_API_KEY" in s2.stdout

    top = _run_fetcher("--only", "top_finance", "--dry-run", "--home", str(home))
    assert top.returncode == 0, top.stderr
    assert "OPENALEX_API_KEY" in top.stdout and "fetch_top_finance.py" in _iter_displayed_commands(top.stdout)[0]


def test_default_pulls_only_qlib_and_akshare_financials(tmp_path: Path) -> None:
    proc = _run_fetcher("--dry-run", "--home", str(tmp_path / "scholar"))
    assert proc.returncode == 0, proc.stderr
    cmds = _iter_displayed_commands(proc.stdout)
    assert len(cmds) == 2, proc.stdout
    assert "fetch_qlib_data.py" in cmds[0]
    assert "fetch_akshare_financials.py" in cmds[1]
    assert "datasets: qlib, akshare_financials" in proc.stdout

    qlib_preset = _run_fetcher("--preset", "qlib", "--dry-run")
    assert qlib_preset.returncode == 0, qlib_preset.stderr
    assert len(_iter_displayed_commands(qlib_preset.stdout)) == 1
    assert "fetch_qlib_data.py" in _iter_displayed_commands(qlib_preset.stdout)[0]

    ak_preset = _run_fetcher("--preset", "akshare_financials", "--dry-run")
    assert ak_preset.returncode == 0, ak_preset.stderr
    assert len(_iter_displayed_commands(ak_preset.stdout)) == 1
    assert "fetch_akshare_financials.py" in _iter_displayed_commands(ak_preset.stdout)[0]

    # Standalone offline self-tests & dry-runs
    for script in ("fetch_qlib_data.py", "fetch_akshare_financials.py"):
        st = subprocess.run(
            [sys.executable, str(REPO_ROOT / "etl" / script), "--self-test"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30,
        )
        assert st.returncode == 0 and "self-test OK" in st.stdout, f"{script}: {st.stderr}"

    dr = subprocess.run(
        [sys.executable, str(REPO_ROOT / "etl" / "fetch_qlib_data.py"), "--dry-run", "--target-dir", str(tmp_path / "cn_data"), "--data-root", str(tmp_path / "data")],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30,
    )
    assert dr.returncode == 0 and "etl_qlib.py" in dr.stdout, dr.stderr

    ak_dr = subprocess.run(
        [sys.executable, str(REPO_ROOT / "etl" / "fetch_akshare_financials.py"), "--dry-run", "--start-year", "2023", "--end-year", "2024", "--data-root", str(tmp_path / "data")],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30,
    )
    assert ak_dr.returncode == 0 and "financial_ak" in ak_dr.stdout, ak_dr.stderr


def test_readme_and_guide_content() -> None:
    readme = README.read_text(encoding="utf-8")
    assert "合成数据快速上手" not in readme
    assert "## 一键获取 A 股数据（默认只拉 Qlib + AKShare 财报）" in readme
    assert "docs/data_sources.md" in readme
    assert "etl/fetch_free_data.py" in readme
    assert "fetch_qlib_data.py" in readme
    assert "fetch_akshare_financials.py" in readme
    # Duplicate dedicated mcp_server.py row was removed from the repo structure table.
    assert "| `src/alphalab/mcp_server.py` |" not in readme
    # No-Claude top notice must stay intact.
    assert "NO_CLAUDE.md" in "\n".join(readme.splitlines()[:8])

    assert GUIDE.is_file()
    guide = GUIDE.read_text(encoding="utf-8")
    for needle in (
        "## 1. 三分钟一键拉免费数据",
        "## 2. 免费数据源总表",
        "## 3. 需要免费注册 / API Key",
        "## 4. 商业 / 机构授权数据",
        "你有哪些数据",
        "etl/fetch_free_data.py",
        "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html",
        "https://fred.stlouisfed.org/",
        "https://www.openassetpricing.com/",
        "https://arxiv.org/",
        "https://huggingface.co/papers",
        "https://sparql.dblp.org/",
        "https://europepmc.org/",
        "https://www.nber.org/papers",
        "https://www.crossref.org/",
        "https://openalex.org/",
        "https://www.semanticscholar.org/product/api",
        "https://tushare.pro/",
        "https://www.kaggle.com/datasets/Cornell-University/arxiv",
        "https://data.csmar.com/",
        "SP500",
        "BAMLH0A0HYM2",
        "BAMLC0A0CM",
        "OPENALEX_API_KEY",
        "S2_API_KEY",
        "ALPHALAB_SCHOLAR_REFERENCE",
    ):
        assert needle in guide, f"docs/data_sources.md missing {needle!r}"
    assert "Claude" not in guide


def test_all_relative_markdown_links_resolve() -> None:
    link_re = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+['\"][^)]*['\"])?\)")
    skip_dirs = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache"}
    broken: list[str] = []
    checked = 0
    for md in sorted(REPO_ROOT.rglob("*.md")):
        rel_parts = md.relative_to(REPO_ROOT).parts
        if any(part in skip_dirs for part in rel_parts):
            continue
        text = md.read_text(encoding="utf-8", errors="replace")
        text = re.sub(r"```.*?```", "", text, flags=re.S)
        for match in link_re.finditer(text):
            target = match.group(1).strip()
            if target.startswith(("http://", "https://", "mailto:", "#", "alphalab://")):
                continue
            target = target.strip("<>").split("#", 1)[0].split("?", 1)[0]
            if not target:
                continue
            checked += 1
            dest = (md.parent / target)
            if not dest.exists():
                broken.append(f"{md.relative_to(REPO_ROOT)} -> {target}")
    assert checked > 0
    assert broken == [], "Broken relative Markdown links:\n" + "\n".join(broken)

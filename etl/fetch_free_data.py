#!/usr/bin/env python
"""One-click launcher for AlphaLab's free academic / macro data fetchers.

Pure Python standard library: this file contains no network code, no data files
and no extra dependencies. It only wraps the existing ``etl/scholar/*.py``
scripts with beginner-friendly presets, ``--list`` and ``--dry-run``.

Examples (run from the repository root)::

    python etl/fetch_free_data.py --list
    python etl/fetch_free_data.py --preset starter --dry-run
    python etl/fetch_free_data.py --preset starter
    python etl/fetch_free_data.py --only osap,kf_fred --home ./scholar
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SCHOLAR_DIR = REPO_ROOT / "etl" / "scholar"
DEFAULT_HOME_REL = Path("AlphaLab") / "scholar"

DATASET_ORDER: tuple[str, ...] = (
    "qlib",
    "akshare_financials",
    "baostock_daily",
    "akshare_etf_pledge",
    "build_free_bundle",
    "osap",
    "kf_fred",
    "cn_macro",
    "cn_events",
    "arxiv_recent",
    "hf_papers",
    "nber_repec",
    "cross_bio_dblp",
    "top_finance",
    "s2_citations",
)

DATASETS: dict[str, dict[str, str]] = {
    "qlib": {
        "script": "etl/fetch_qlib_data.py",
        "auth": "免 Key（Qlib 社区 GitHub Release）",
        "outputs": "~/.qlib/qlib_data/cn_data + <data_root>/{market,reference}/",
        "description": "默认拉取项：A 股日频 OHLCV + 复权因子（chenditc/investment_data），自动转成 AlphaLab Parquet。",
    },
    "akshare_financials": {
        "script": "etl/fetch_akshare_financials.py",
        "auth": "免 Key（需 pip install akshare）",
        "outputs": "<data_root>/financial_ak/{yjbb,balancesheet,income,cashflow}.parquet",
        "description": "默认拉取项：近 5 年 A 股季度三大表 + 业绩报表公告日（自动标注 real/statutory_fallback 防穿越）。",
    },
    "baostock_daily": {
        "script": "etl/fetch_baostock_daily.py",
        "auth": "免 Key（需 pip install baostock）",
        "outputs": "<data_root>/raw/baostock/{daily,shares}/<symbol>.parquet",
        "description": "BaoStock 日线 ST/换手/估值（turn,peTTM,pbMRQ,psTTM,isST）+ 季度股本 totalShare，断点续拉。",
    },
    "akshare_etf_pledge": {
        "script": "etl/fetch_akshare_etf_pledge.py",
        "auth": "免 Key（需 pip install akshare）",
        "outputs": "<data_root>/etf_daily/<code>.parquet + <data_root>/pledge_raw/YYYY-MM-DD.parquet",
        "description": "AKShare 核心 ETF 日线（fund_etf_hist_em）+ 每周股权质押比例快照，断点续拉。",
    },
    "build_free_bundle": {
        "script": "etl/build_free_bundle.py",
        "auth": "纯本地计算（无网络/无 Key）",
        "outputs": "<data_root>/{reference/market_status,extra,pit_daily}/YYYY.parquet + dip_compat/{val,pledge}.parquet",
        "description": "离线拼接免费全量 A 股：ST 涨跌停 ±5/10/20%、严格 PIT 财务、因果市值/质押与 DIP 兼容表。",
    },
    "osap": {
        "script": "etl/scholar/fetch_osap.py",
        "auth": "免 Key（公开学术数据）",
        "outputs": "parquet/osap_catalog.parquet (~331 行), parquet/osap_returns.parquet (~124 万行)",
        "description": "Open Source Asset Pricing 异象因子目录与月度组合收益（公开学术数据）。",
    },
    "kf_fred": {
        "script": "etl/scholar/fetch_kf_fred.py",
        "auth": "免 Key（公开 CSV）",
        "outputs": "parquet/kf_factors.parquet (~30.9 万行), parquet/fred_macro.parquet (~15.7 万行)",
        "description": "Kenneth French 因子/行业组合 + FRED 30 个宏观序列；SP500 等为第三方版权序列，注意条款。",
    },
    "cn_macro": {
        "script": "etl/scholar/fetch_cn_macro.py",
        "auth": "免 Key（公开接口/网页）",
        "outputs": "parquet/cn_macro.parquet (~5.8 万行 / 72 个序列)",
        "description": "中国宏观面板：东财公开数据、MOFCOM、财新 PMI、NIFD、World Bank、BIS（跳过 403 的 NBS 直连）。",
    },
    "cn_events": {
        "script": "etl/scholar/fetch_cn_events.py",
        "auth": "免 Key（公开网页接口）",
        "outputs": "parquet/cn_events.parquet + cn_evt_*.parquet (~20 万行 / 4 类事件)",
        "description": "A 股事件统一长表：业绩预告、回购、股东增减持、限售解禁（东方财富数据中心公开接口）。",
    },
    "arxiv_recent": {
        "script": "etl/scholar/scholar.py",
        "auth": "免 Key（arXiv 官方 API）",
        "outputs": "parquet/papers.parquet（近 14 天增量，单次最多约 410 篇）",
        "description": "arXiv 定量金融 / ML / 跨学科最新论文元数据（scholar.py sync 子命令）。",
    },
    "hf_papers": {
        "script": "etl/scholar/fetch_hf_papers.py",
        "auth": "免 Key（公开页面）",
        "outputs": "parquet/hf_daily_papers.parquet (~2,000 行 / 默认近 60 天)",
        "description": "Hugging Face Daily Papers 每日论文榜、代码仓库与 AI 摘要（Papers With Code 已并入 HF）。",
    },
    "nber_repec": {
        "script": "etl/scholar/fetch_nber_repec.py",
        "auth": "免 Key（NBER/Crossref）",
        "outputs": "parquet/nber_papers.parquet (~3.7 万行), parquet/repec_finance.parquet (~3.5 万行)",
        "description": "NBER 工作论文元数据 + RePEc/Crossref 金融经济期刊元数据（摘要可能截断/缺标题期次行）。",
    },
    "cross_bio_dblp": {
        "script": "etl/scholar/fetch_cross_bio_dblp.py",
        "auth": "免 Key（Europe PMC/DBLP）",
        "outputs": "parquet/europepmc_cross.parquet (~2,500 行), parquet/dblp_topconf.parquet (~1,650 行)",
        "description": "Europe PMC 跨学科主题文献（top-cited）+ bioRxiv 预印本 + DBLP 顶会论文元数据。",
    },
    "top_finance": {
        "script": "etl/scholar/fetch_top_finance.py",
        "auth": "可选 OPENALEX_API_KEY（无 Key 共享预算低，易 429/403）",
        "outputs": "parquet/top_finance.parquet (~3.9 万行 / 8 刊；无 Key 可能不完整)",
        "description": "OpenAlex 8 大金融/经济顶刊元数据 + 摘要；建议先免费申请 OpenAlex API Key 再抓全。",
    },
    "s2_citations": {
        "script": "etl/scholar/fetch_s2_citations.py",
        "auth": "可选 S2_API_KEY（无 Key 低频可跑，较慢）",
        "outputs": "parquet/s2_citations.parquet（按 papers.parquet 逐篇富化引用数）",
        "description": "Semantic Scholar 批量引用数/参考文献数富化；需先有 papers.parquet（先跑 arxiv_recent）。",
    },
}

# Preset membership is defined in task-friendly order; execution order is
# dependency-sorted by ``_order_datasets`` (OSAP before KF/FRED cross-check,
# arXiv sync before Semantic Scholar enrichment).
PRESET_ORDER: tuple[str, ...] = ("default", "free_full", "qlib", "akshare_financials", "starter", "macro", "factors", "papers", "cn", "all_free")
PRESETS: dict[str, list[str]] = {
    "default": ["qlib", "akshare_financials"],
    "free_full": [
        "qlib",
        "akshare_financials",
        "baostock_daily",
        "akshare_etf_pledge",
        "build_free_bundle",
    ],
    "qlib": ["qlib"],
    "akshare_financials": ["akshare_financials"],
    "starter": ["kf_fred", "osap", "cn_macro", "hf_papers"],
    "macro": ["kf_fred", "cn_macro"],
    "factors": ["osap", "kf_fred"],
    "papers": ["arxiv_recent", "hf_papers", "nber_repec", "cross_bio_dblp"],
    "cn": ["cn_macro", "cn_events"],
    "all_free": [
        "qlib",
        "akshare_financials",
        "osap",
        "kf_fred",
        "cn_macro",
        "cn_events",
        "arxiv_recent",
        "hf_papers",
        "nber_repec",
        "cross_bio_dblp",
        "top_finance",
        "s2_citations",
    ],
}
PRESET_HELP: dict[str, str] = {
    "default": "默认：只拉 Qlib A 股日频 + AKShare 近 5 年季度财报（免 Key，其他数据源一律不拉）",
    "free_full": "零成本全量 A 股：Qlib 日频 + AKShare 财报 + BaoStock ST/估值/股本 + AKShare ETF/质押 + 离线拼接（首次约 15-40 分钟，礼貌限速）",
    "qlib": "只拉 Qlib 社区 A 股日频行情（免 Key）",
    "akshare_financials": "只拉 AKShare 近 5 年季度三大表 + 公告日（免 Key，需 akshare）",
    "starter": "可选学术/宏观入门：osap + kf_fred + cn_macro + hf_papers（全部免 Key）",
    "macro": "宏观研究：kf_fred + cn_macro",
    "factors": "因子/异象研究：osap + kf_fred",
    "papers": "文献研究：arxiv_recent + hf_papers + nber_repec + cross_bio_dblp",
    "cn": "中国市场研究：cn_macro + cn_events",
    "all_free": "全部 12 个免 Key/尽力而为来源（含 qlib、akshare_financials、top_finance 与 s2_citations）",
}


# ---------------------------------------------------------------------------
# Small display helpers (CJK-aware table rendering)
# ---------------------------------------------------------------------------


def _ensure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except Exception:
            pass


def _char_width(ch: str) -> int:
    if unicodedata.combining(ch):
        return 0
    return 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1


def _display_width(text: str) -> int:
    return sum(_char_width(ch) for ch in text)


def _pad(text: str, width: int) -> str:
    return text + " " * max(0, width - _display_width(text))


def _wrap_display(text: str, width: int) -> list[str]:
    """Wrap text by display width, preferring spaces over mid-token ASCII breaks."""
    lines: list[str] = []
    for para in str(text).split("\n"):
        if not para:
            lines.append("")
            continue
        remaining = para
        while remaining and _display_width(remaining) > width:
            w = 0
            cut = 0
            for idx, ch in enumerate(remaining):
                cw = _char_width(ch)
                if w + cw > width:
                    break
                w += cw
                cut = idx + 1
            if cut <= 0:
                cut = 1
            seg = remaining[:cut]
            sp = seg.rfind(" ")
            if sp >= max(1, cut // 2):
                lines.append(remaining[:sp].rstrip())
                remaining = remaining[sp + 1 :].lstrip()
            else:
                lines.append(seg)
                remaining = remaining[cut:]
        if remaining:
            lines.append(remaining)
    return lines or [""]


def _render_table(headers: list[str], rows: list[list[str]], widths: list[int]) -> str:
    def emit(cells: list[list[str]]) -> list[str]:
        height = max(len(c) for c in cells)
        out: list[str] = []
        for i in range(height):
            parts = [_pad(c[i] if i < len(c) else "", widths[j]) for j, c in enumerate(cells)]
            out.append("| " + " | ".join(parts) + " |")
        return out

    sep = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
    lines = emit([_wrap_display(h, widths[i]) for i, h in enumerate(headers)])
    lines.append(sep)
    for row in rows:
        wrapped = [_wrap_display(cell, widths[i]) for i, cell in enumerate(row)]
        lines.extend(emit(wrapped))
    return "\n".join(lines)


def _format_command(cmd: list[str]) -> str:
    parts = ["python" if i == 0 else str(part) for i, part in enumerate(cmd)]
    rendered: list[str] = []
    for part in parts:
        if part and all(ch.isalnum() or ch in "_-./:=+\\" for ch in part):
            rendered.append(part)
        else:
            rendered.append('"' + part.replace('"', '\\"') + '"')
    return " ".join(rendered)


# ---------------------------------------------------------------------------
# Preset / home / reference handling
# ---------------------------------------------------------------------------


def _default_home() -> Path:
    env = os.environ.get("ALPHALAB_SCHOLAR_HOME")
    if env and env.strip():
        return Path(env.strip()).expanduser()
    return Path.home() / DEFAULT_HOME_REL


def _order_datasets(keys: list[str]) -> list[str]:
    ordered = list(dict.fromkeys(keys))

    def ensure_before(first: str, second: str) -> None:
        if first in ordered and second in ordered and ordered.index(first) > ordered.index(second):
            ordered.remove(first)
            ordered.insert(ordered.index(second), first)

    # fetch_kf_fred.py cross-checks osap_returns.parquet during validation.
    ensure_before("osap", "kf_fred")
    # s2_citations --from papers needs papers.parquet produced by arxiv_recent.
    ensure_before("arxiv_recent", "s2_citations")
    # build_free_bundle consumes every upstream free A-share feed, so it must run last.
    for upstream in ("qlib", "akshare_financials", "baostock_daily", "akshare_etf_pledge"):
        ensure_before(upstream, "build_free_bundle")
    return ordered


def _parse_only(raw: str) -> list[str]:
    keys = [part.strip() for part in raw.split(",") if part.strip()]
    if not keys:
        raise ValueError("--only 至少需要一个 key，例如 --only osap,kf_fred")
    unknown = [key for key in keys if key not in DATASETS]
    if unknown:
        raise ValueError(
            f"未知数据集 key: {', '.join(unknown)}；可选: {', '.join(DATASET_ORDER)}"
        )
    return _order_datasets(keys)


def _reference_path(home: Path) -> Path:
    env_ref = os.environ.get("ALPHALAB_SCHOLAR_REFERENCE")
    if env_ref and env_ref.strip():
        return Path(env_ref.strip()).expanduser()
    return home.parent / "data" / "reference" / "security.parquet"


def _build_plan(key: str, home: Path, selected: set[str]) -> dict[str, Any]:
    # Repo-relative path: subprocesses run with cwd=REPO_ROOT, so printed
    # dry-run commands are exact and contain no machine-specific absolute path.
    script = DATASETS[key]["script"]
    py = sys.executable
    notes: list[str] = []

    if key == "qlib":
        commands = [[py, str(script)]]
        notes.append(
            "默认拉取项：Qlib 社区 A 股日频行情（chenditc/investment_data）并转成 AlphaLab Parquet。"
        )
    elif key == "akshare_financials":
        commands = [[py, str(script)]]
        notes.append(
            "默认拉取项：AKShare 按季拉近 5 年 A 股三大表 + 业绩报表公告日（输出 <data_root>/financial_ak/，"
            "自动标注 real/statutory_fallback 防止未来函数；需 pip install akshare）。"
        )
    elif key == "baostock_daily":
        commands = [[py, str(script)]]
        notes.append(
            "BaoStock 日线 ST/换手/估值 + 季度股本（输出 <data_root>/raw/baostock/，按股票断点续拉；"
            "首次全市场较慢，约 15-40 分钟礼貌限速；需 pip install baostock 或 pip install -e '.[etl]'）。"
        )
    elif key == "akshare_etf_pledge":
        commands = [[py, str(script)]]
        notes.append(
            "AKShare 核心 ETF 日线（<data_root>/etf_daily/）+ 每周股权质押快照（<data_root>/pledge_raw/），"
            "已完成自动跳过；需 pip install akshare 或 pip install -e '.[etl]'。"
        )
    elif key == "build_free_bundle":
        commands = [[py, str(script)]]
        notes.append(
            "纯本地离线拼接（无网络）：生成 ST 涨跌停 ±5/10/20% 的 reference/market_status/、extra/、pit_daily/ "
            "与 dip_compat/{val,pledge}.parquet；既有文件默认逐文件跳过，显式 --overwrite 才覆盖。"
        )
    elif key == "osap":
        commands = [[py, str(script), "--home", str(home)]]
    elif key == "kf_fred":
        cmd = [py, str(script)]
        osap_returns = home / "parquet" / "osap_returns.parquet"
        if "osap" not in selected and not osap_returns.is_file():
            cmd.append("--skip-validate")
            notes.append(
                "未同时选择 osap 且本地没有 osap_returns.parquet，自动加 --skip-validate 跳过 OSAP 交叉校验。"
            )
        commands = [cmd]
    elif key == "cn_macro":
        commands = [[py, str(script)]]
    elif key == "cn_events":
        ref_path = _reference_path(home)
        if ref_path.is_file():
            commands = [[py, str(script), "--home", str(home)]]
        else:
            # fetch_cn_events.py validates against security.parquet; when the
            # reference table is absent we still fetch and build the tables and
            # skip only that optional validation stage.
            commands = [
                [py, str(script), "--home", str(home), "--fetch-only"],
                [py, str(script), "--home", str(home), "--build-only"],
            ]
            notes.append(
                "未找到参考表 security.parquet（默认 <home>/../data/reference/security.parquet）："
                "将拆成 --fetch-only + --build-only，跳过与参考表的 DuckDB 校验；"
                "可用 ALPHALAB_SCHOLAR_REFERENCE 指向你的 security.parquet 后重跑 --validate-only。"
            )
    elif key == "arxiv_recent":
        commands = [[py, str(script), "--home", str(home), "sync"]]
    elif key == "hf_papers":
        commands = [[py, str(script), "--home", str(home)]]
    elif key == "nber_repec":
        commands = [[py, str(script), "--home", str(home)]]
    elif key == "cross_bio_dblp":
        commands = [[py, str(script), "--home", str(home)]]
    elif key == "top_finance":
        commands = [[py, str(script), "--home", str(home)]]
        if not os.environ.get("OPENALEX_API_KEY"):
            notes.append(
                "未设置 OPENALEX_API_KEY：OpenAlex 无 Key 共享每日预算有限，可能 429/403 或数据不完整；建议先免费申请 API Key。"
            )
    elif key == "s2_citations":
        commands = [
            [
                py,
                str(script),
                "--from",
                "papers",
                "--papers",
                str(home / "parquet" / "papers.parquet"),
                "--out",
                str(home / "parquet" / "s2_citations.parquet"),
                "--raw-dir",
                str(home / "raw" / "s2"),
            ]
        ]
        if not os.environ.get("S2_API_KEY"):
            notes.append(
                "未设置 S2_API_KEY：Semantic Scholar 无 Key 共享池限速更严格（默认请求间隔 1.5 秒）；"
                "需先有 papers.parquet（先跑 --only arxiv_recent）。"
            )
    else:  # pragma: no cover - guarded by argparse/choices and _parse_only
        raise ValueError(f"unsupported dataset key: {key}")

    return {"key": key, "commands": commands, "notes": notes}


# ---------------------------------------------------------------------------
# Commands: --list, --dry-run, run + summary
# ---------------------------------------------------------------------------


def _print_list() -> None:
    headers = ["KEY", "PRESETS", "AUTH", "SCRIPT", "OUTPUT (approx)", "DESCRIPTION"]
    widths = [14, 34, 24, 36, 44, 44]
    rows: list[list[str]] = []
    for key in DATASET_ORDER:
        meta = DATASETS[key]
        memberships = [name for name in PRESET_ORDER if key in PRESETS[name]]
        rows.append(
            [
                key,
                ", ".join(memberships),
                meta["auth"],
                meta["script"],
                meta["outputs"],
                meta["description"],
            ]
        )
    print(_render_table(headers, rows, widths))
    print()
    print("Presets (execution order is dependency-sorted):")
    for name in PRESET_ORDER:
        keys = _order_datasets(PRESETS[name])
        print(f"  {name:<8} {PRESET_HELP[name]}")
        print(f"           -> {', '.join(keys)}")
    print()
    print("Examples:")
    print("  python etl/fetch_free_data.py --preset starter --dry-run")
    print("  python etl/fetch_free_data.py --preset starter")
    print("  python etl/fetch_free_data.py --preset free_full --dry-run")
    print("  python etl/fetch_free_data.py --preset free_full --continue-on-error")
    print("  python etl/fetch_free_data.py --only osap,kf_fred --home ./scholar")
    print("  python etl/fetch_free_data.py --preset all_free --continue-on-error")
    print()
    print("Guide: docs/data_sources.md (MCP resource: alphalab://docs/data_sources)")


def _print_dry_run(home: Path, plans: list[dict[str, Any]]) -> None:
    print("[dry-run] AlphaLab free data fetcher: nothing is downloaded or written.")
    print(f"home    : {home}")
    print(f"datasets: {', '.join(p['key'] for p in plans)}")
    print()
    for idx, plan in enumerate(plans, 1):
        key = plan["key"]
        print(f"[{idx}/{len(plans)}] {key} - {DATASETS[key]['description']}")
        for note in plan["notes"]:
            print(f"  note: {note}")
        for cmd in plan["commands"]:
            print(f"  $ {_format_command(cmd)}")
    print()
    print(f"env: ALPHALAB_SCHOLAR_HOME={home}")
    print("dry-run complete: remove --dry-run (and optionally add --continue-on-error) to execute.")


def _print_summary(results: list[dict[str, Any]]) -> None:
    headers = ["DATASET", "STATUS", "ELAPSED(s)", "NOTE"]
    widths = [16, 9, 11, 72]
    rows = [
        [
            r["key"],
            r["status"],
            f"{r['elapsed']:.1f}",
            r["note"],
        ]
        for r in results
    ]
    print()
    print("=== Summary ===")
    print(_render_table(headers, rows, widths))
    ok = sum(1 for r in results if r["status"] == "OK")
    failed = sum(1 for r in results if r["status"] == "FAILED")
    skipped = sum(1 for r in results if r["status"] == "SKIPPED")
    print(f"\n{ok}/{len(results)} datasets succeeded" + (f", {failed} failed, {skipped} skipped." if failed or skipped else "."))


def _run_plans(home: Path, plans: list[dict[str, Any]], continue_on_error: bool) -> int:
    env = os.environ.copy()
    env["ALPHALAB_SCHOLAR_HOME"] = str(home)
    results: list[dict[str, Any]] = []
    failed_any = False
    stop = False

    print("AlphaLab free data fetcher")
    print(f"home    : {home}")
    print(f"python  : {sys.executable}")
    print(f"datasets: {', '.join(p['key'] for p in plans)}")
    print()

    for idx, plan in enumerate(plans, 1):
        key = plan["key"]
        if stop:
            results.append({"key": key, "status": "SKIPPED", "elapsed": 0.0, "note": "skipped after earlier failure"})
            continue
        print(f"[{idx}/{len(plans)}] {key} - {DATASETS[key]['description']}", flush=True)
        for note in plan["notes"]:
            print(f"  note: {note}", flush=True)
        t0 = time.perf_counter()
        status = "OK"
        note = ""
        for cmd in plan["commands"]:
            print(f"  $ {_format_command(cmd)}", flush=True)
            try:
                proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env)
            except KeyboardInterrupt:
                print("\nInterrupted by user.", file=sys.stderr)
                return 130
            except OSError as exc:
                status = "FAILED"
                note = f"{type(exc).__name__}: {exc}"
                break
            if proc.returncode != 0:
                status = "FAILED"
                note = f"exit code {proc.returncode}"
                break
        elapsed = time.perf_counter() - t0
        if status == "FAILED":
            failed_any = True
            print(f"  -> FAILED ({note}, {elapsed:.1f}s)", flush=True)
            if not continue_on_error:
                stop = True
        else:
            print(f"  -> OK ({elapsed:.1f}s)", flush=True)
            if plan["notes"]:
                note = "note: " + " | ".join(plan["notes"])
        results.append({"key": key, "status": status, "elapsed": elapsed, "note": note})

    _print_summary(results)
    return 1 if failed_any else 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fetch_free_data.py",
        description=(
            "AlphaLab 免费数据一键拉取（纯标准库薄封装，实际调用 etl/scholar/*.py）。"
            "默认输出到 $ALPHALAB_SCHOLAR_HOME 或 ~/AlphaLab/scholar。"
        ),
        epilog=(
            "示例:\n"
            "  python etl/fetch_free_data.py --list\n"
            "  python etl/fetch_free_data.py --preset starter --dry-run\n"
            "  python etl/fetch_free_data.py --preset starter\n"
            "  python etl/fetch_free_data.py --preset free_full --dry-run\n"
            "  python etl/fetch_free_data.py --only osap,kf_fred --home ./scholar\n"
            "详细数据源入口与合规提醒见 docs/data_sources.md。"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--list", action="store_true", help="列出全部数据集、预设归属、Key 要求、脚本与近似输出表")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--preset", choices=PRESET_ORDER, help="按预设拉取一组数据源")
    group.add_argument("--only", metavar="KEY1,KEY2", help="只拉取指定 key（逗号分隔；--list 查看全部 key）")
    parser.add_argument(
        "--home",
        default=None,
        metavar="DIR",
        help="Scholar 数据根目录（默认: $ALPHALAB_SCHOLAR_HOME 或 ~/AlphaLab/scholar）",
    )
    parser.add_argument("--dry-run", action="store_true", help="只打印将执行的命令，不联网、不写文件")
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="某个来源失败/限流时继续其余来源；结尾打印汇总表，有失败则非零退出",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    _ensure_utf8_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list:
        _print_list()
        return 0

    if args.only is not None:
        try:
            keys = _parse_only(args.only)
        except ValueError as exc:
            parser.error(str(exc))
    elif args.preset is not None:
        keys = _order_datasets(PRESETS[args.preset])
    else:
        keys = _order_datasets(PRESETS["default"])

    home = Path(args.home).expanduser() if args.home else _default_home()
    selected = set(keys)
    plans = [_build_plan(key, home, selected) for key in keys]

    if args.dry_run:
        _print_dry_run(home, plans)
        return 0

    return _run_plans(home, plans, continue_on_error=bool(args.continue_on_error))


if __name__ == "__main__":
    raise SystemExit(main())

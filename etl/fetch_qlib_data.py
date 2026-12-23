#!/usr/bin/env python
"""One-click downloader & extractor for Qlib A-share daily binary data (cn_data).

Pure Python standard library (zero extra dependencies for download/extract).
By default fetches the Qlib community pre-packaged binary archive from
``chenditc/investment_data`` GitHub Releases (no API key, no registration):

    https://github.com/chenditc/investment_data/releases/latest/download/qlib_bin.tar.gz

After extraction it validates ``calendars/day.txt``, ``instruments/all.txt`` and
``features/``, and unless ``--skip-etl`` is passed it invokes
``etl/ashare/etl_qlib.py`` to build AlphaLab's yearly Parquet tables
(``market/``, ``reference/calendar.parquet``, ``reference/security.parquet``,
``reference/membership.parquet``, ``reference/market_status/``).

Examples::

    python etl/fetch_qlib_data.py --dry-run
    python etl/fetch_qlib_data.py --skip-etl
    python etl/fetch_qlib_data.py --target-dir ~/.qlib/qlib_data/cn_data --data-root ./data
    python etl/fetch_qlib_data.py --self-test
"""
from __future__ import annotations

import argparse
import io
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ETL_SCRIPT = REPO_ROOT / "etl" / "ashare" / "etl_qlib.py"
DEFAULT_QLIB_URL = (
    "https://github.com/chenditc/investment_data/releases/latest/download/qlib_bin.tar.gz"
)
DEFAULT_PROXY = "http://127.0.0.1:7890"
USER_AGENT = "AlphaLab-QlibFetcher/0.1 (public release downloader)"


def _ensure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except Exception:
            pass


def _default_target_dir() -> Path:
    env = os.environ.get("ALPHALAB_QLIB_BIN") or os.environ.get("ALPHALAB_QLIB_DIR")
    if env and env.strip():
        return Path(env.strip()).expanduser()
    return Path.home() / ".qlib" / "qlib_data" / "cn_data"


def _default_data_root() -> Path:
    env = os.environ.get("ALPHALAB_DATA_ROOT")
    if env and env.strip():
        return Path(env.strip()).expanduser()
    return REPO_ROOT / "data"


def _build_opener(proxy: str | None) -> urllib.request.OpenerDirector:
    if proxy:
        return urllib.request.build_opener(
            urllib.request.ProxyHandler({"http": proxy, "https": proxy})
        )
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _probe_and_download(url: str, dest: Path, proxy_mode: str, timeout: int) -> None:
    candidates: list[str | None]
    if proxy_mode == "none":
        candidates = [None]
    elif proxy_mode == "auto":
        candidates = [None, DEFAULT_PROXY]
    else:
        candidates = [proxy_mode]

    last_err: Exception | None = None
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")

    for proxy in candidates:
        label = proxy or "direct"
        print(f"Downloading Qlib cn_data via {label}: {url}", flush=True)
        opener = _build_opener(proxy)
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with opener.open(req, timeout=timeout) as resp:
                total = resp.headers.get("Content-Length")
                total_int = int(total) if total and total.isdigit() else 0
                downloaded = 0
                last_pct = -1
                last_report_t = time.monotonic()
                t_start = last_report_t
                with tmp_path.open("wb") as fh:
                    while True:
                        chunk = resp.read(512 * 1024)
                        if not chunk:
                            break
                        fh.write(chunk)
                        downloaded += len(chunk)
                        now = time.monotonic()
                        elapsed = max(now - t_start, 0.001)
                        speed_mbs = (downloaded / (1024 * 1024)) / elapsed
                        if total_int > 0:
                            pct = int(downloaded * 100 / total_int)
                            if pct >= last_pct + 5 or (now - last_report_t) >= 5.0 or pct == 100:
                                remain_mb = max((total_int - downloaded) / (1024 * 1024), 0.0)
                                eta_s = int(remain_mb / speed_mbs) if speed_mbs > 0.01 else 0
                                print(
                                    f"  [Qlib 下载] {downloaded / 1e6:.1f} / {total_int / 1e6:.1f} MB "
                                    f"({pct}%) | {speed_mbs:.2f} MB/s | 预计剩余 {eta_s}s",
                                    flush=True,
                                )
                                last_pct = pct
                                last_report_t = now
                        elif (now - last_report_t) >= 5.0:
                            print(
                                f"  [Qlib 下载] 已下载 {downloaded / 1e6:.1f} MB | {speed_mbs:.2f} MB/s",
                                flush=True,
                            )
                            last_report_t = now
                tmp_path.replace(dest)
                print(f"[Qlib 下载完成] {downloaded / 1e6:.1f} MB -> {dest}", flush=True)
                return
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            print(f"  route {label} failed: {exc}", file=sys.stderr, flush=True)

    raise RuntimeError(f"Failed to download Qlib archive from {url}: {last_err}")


def _detect_strip_prefix(members: list[tarfile.TarInfo]) -> str:
    """Detect a single wrapping top-level directory (e.g. ``qlib_bin/``)."""
    roots: set[str] = set()
    for m in members:
        parts = Path(m.name).parts
        if not parts or parts[0] in (".", ""):
            continue
        if len(parts) > 1 and parts[0] == ".":
            roots.add(parts[1])
        else:
            roots.add(parts[0])
    if len(roots) == 1:
        sole = next(iter(roots))
        if sole not in ("calendars", "instruments", "features"):
            return sole
    return ""


def safe_extract_qlib_tar(archive_path: Path, target_dir: Path) -> None:
    """Safely extract a Qlib tar(.gz) archive into ``target_dir`` (tar-slip guarded)."""
    target_dir.mkdir(parents=True, exist_ok=True)
    target_resolved = target_dir.resolve()

    with tarfile.open(archive_path, mode="r:*") as tf:
        members = tf.getmembers()
        strip_prefix = _detect_strip_prefix(members)
        extracted = 0
        for m in members:
            if m.issym() or m.islnk() or m.isdev():
                continue
            rel_parts = list(Path(m.name).parts)
            while rel_parts and rel_parts[0] == ".":
                rel_parts.pop(0)
            if strip_prefix and rel_parts and rel_parts[0] == strip_prefix:
                rel_parts.pop(0)
            if not rel_parts:
                continue
            if any(p == ".." for p in rel_parts):
                raise ValueError(f"Unsafe tar member path: {m.name}")
            out_path = (target_dir / Path(*rel_parts)).resolve()
            if target_resolved not in out_path.parents and out_path != target_resolved:
                raise ValueError(f"Tar path escape blocked: {m.name}")
            if m.isdir():
                out_path.mkdir(parents=True, exist_ok=True)
                continue
            if not m.isfile():
                continue
            out_path.parent.mkdir(parents=True, exist_ok=True)
            src = tf.extractfile(m)
            if src is None:
                continue
            with src, out_path.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            extracted += 1
            if extracted % 5000 == 0:
                print(f"  [Qlib 解压] 已解压 {extracted:,} 个文件...", flush=True)
    print(f"[Qlib 解压完成] 共 {extracted:,} 个文件 -> {target_dir}", flush=True)


def validate_qlib_dir(target_dir: Path) -> dict[str, int]:
    cal = target_dir / "calendars" / "day.txt"
    inst = target_dir / "instruments" / "all.txt"
    feat = target_dir / "features"
    missing = [str(p) for p in (cal, inst, feat) if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Qlib directory incomplete, missing: {', '.join(missing)}")
    n_days = sum(1 for ln in cal.read_text(encoding="utf-8").splitlines() if ln.strip())
    n_syms = sum(1 for ln in inst.read_text(encoding="utf-8").splitlines() if ln.strip())
    return {"days": n_days, "symbols": n_syms}


def _run_etl(target_dir: Path, data_root: Path) -> int:
    env = os.environ.copy()
    env["ALPHALAB_QLIB_BIN"] = str(target_dir)
    env["ALPHALAB_DATA_ROOT"] = str(data_root)
    src_dir = str(REPO_ROOT / "src")
    old_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = src_dir + (os.pathsep + old_pp if old_pp else "")
    cmd = [sys.executable, str(ETL_SCRIPT)]
    print(f"Running AlphaLab ETL: {' '.join(cmd)}", flush=True)
    print(f"  ALPHALAB_QLIB_BIN={target_dir}", flush=True)
    print(f"  ALPHALAB_DATA_ROOT={data_root}", flush=True)
    return subprocess.run(cmd, cwd=str(REPO_ROOT), env=env).returncode


def _self_test() -> int:
    """Offline sanity check: build a tiny wrapped tar.gz in temp dir and extract safely."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        archive = tmp_p / "qlib_bin.tar.gz"
        with tarfile.open(archive, "w:gz") as tf:
            payloads = {
                "qlib_bin/calendars/day.txt": b"2024-01-02\n2024-01-03\n",
                "qlib_bin/instruments/all.txt": b"SH600000\t2024-01-02\t2024-01-03\n",
                "qlib_bin/features/sh600000/close.day.bin": b"\x00" * 8,
            }
            for name, data in payloads.items():
                info = tarfile.TarInfo(name=name)
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
        out = tmp_p / "cn_data"
        safe_extract_qlib_tar(archive, out)
        stats = validate_qlib_dir(out)
        assert stats == {"days": 2, "symbols": 1}, stats
    print("self-test OK")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fetch_qlib_data.py",
        description=(
            "一键下载并解压 Qlib 社区 A 股日频二进制数据（chenditc/investment_data，"
            "免 Key 免注册），默认同时运行 etl/ashare/etl_qlib.py 生成 AlphaLab Parquet。"
        ),
    )
    parser.add_argument("--url", default=DEFAULT_QLIB_URL, help="Qlib tar.gz 下载地址")
    parser.add_argument(
        "--archive",
        default=None,
        metavar="FILE",
        help="使用已下载的本地 qlib_bin.tar.gz（跳过下载）",
    )
    parser.add_argument(
        "--target-dir",
        default=None,
        metavar="DIR",
        help="Qlib 解压目录（默认: $ALPHALAB_QLIB_BIN 或 ~/.qlib/qlib_data/cn_data）",
    )
    parser.add_argument(
        "--data-root",
        default=None,
        metavar="DIR",
        help="AlphaLab Parquet 输出根目录（默认: $ALPHALAB_DATA_ROOT 或 ./data）",
    )
    parser.add_argument(
        "--skip-etl",
        action="store_true",
        help="只下载并解压 Qlib 二进制数据，不运行 etl_qlib.py 转 Parquet",
    )
    parser.add_argument("--keep-archive", action="store_true", help="保留下载的 tar.gz 压缩包")
    parser.add_argument(
        "--proxy",
        default="auto",
        help="网络路由: auto（先直连再试 127.0.0.1:7890）| none | http://host:port",
    )
    parser.add_argument("--timeout", type=int, default=60, help="单次网络请求超时秒数")
    parser.add_argument("--dry-run", action="store_true", help="只打印执行计划，不联网、不写文件")
    parser.add_argument("--self-test", action="store_true", help="运行离线解压与校验自测")
    return parser


def main(argv: list[str] | None = None) -> int:
    _ensure_utf8_stdio()
    args = build_parser().parse_args(argv)
    if args.self_test:
        return _self_test()

    target_dir = Path(args.target_dir).expanduser() if args.target_dir else _default_target_dir()
    data_root = Path(args.data_root).expanduser() if args.data_root else _default_data_root()

    if args.dry_run:
        print("[dry-run] AlphaLab Qlib A-share daily data fetcher: nothing is downloaded or written.")
        if args.archive:
            print(f"archive   : {args.archive} (local)")
        else:
            print(f"url       : {args.url}")
        print(f"target_dir: {target_dir}")
        print(f"data_root : {data_root}")
        print(f"proxy     : {args.proxy}")
        print(f"run_etl   : {not args.skip_etl}")
        if not args.skip_etl:
            print(f"$ python etl/ashare/etl_qlib.py  (ALPHALAB_QLIB_BIN={target_dir}, ALPHALAB_DATA_ROOT={data_root})")
        return 0

    tmp_archive: Path | None = None
    if args.archive:
        archive_path = Path(args.archive).expanduser()
        if not archive_path.is_file():
            print(f"Archive not found: {archive_path}", file=sys.stderr)
            return 1
    else:
        archive_path = target_dir.parent / "qlib_bin.tar.gz"
        tmp_archive = archive_path
        _probe_and_download(args.url, archive_path, proxy_mode=args.proxy, timeout=args.timeout)

    try:
        safe_extract_qlib_tar(archive_path, target_dir)
    finally:
        if tmp_archive and not args.keep_archive and tmp_archive.exists():
            tmp_archive.unlink(missing_ok=True)

    stats = validate_qlib_dir(target_dir)
    print(f"Qlib cn_data ready: {stats['symbols']:,} symbols, {stats['days']:,} trading days -> {target_dir}")

    if args.skip_etl:
        return 0
    return _run_etl(target_dir, data_root)


if __name__ == "__main__":
    raise SystemExit(main())

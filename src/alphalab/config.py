"""Configuration loading and disk-space guardrails."""

from __future__ import annotations

import copy
import os
import shutil
import sys
try:
    import tomllib
except ImportError:  # Python < 3.11 fallback
    import tomli as tomllib  # type: ignore
import warnings
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESEARCH_CONFIG = REPO_ROOT / "configs" / "research.toml"
DEFAULT_COSTS_CONFIG = REPO_ROOT / "configs" / "costs.toml"


def load_toml(path: Path) -> dict[str, Any]:
    with path.open("rb") as f:
        return tomllib.load(f)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], val)
        else:
            out[key] = copy.deepcopy(val)
    return out


def _apply_env_overrides(cfg: dict[str, Any]) -> dict[str, Any]:
    paths = cfg.setdefault("paths", {})
    if data_root := os.environ.get("ALPHALAB_DATA_ROOT"):
        paths["data_root"] = data_root
    if results_dir := os.environ.get("ALPHALAB_RESULTS_DIR"):
        paths["results_dir"] = results_dir
    return cfg


def load_research_config(path: Path | None = None) -> dict[str, Any]:
    """Load research.toml, deep-merge sibling research.local.toml if present, then apply env overrides."""
    env_path = os.environ.get("ALPHALAB_CONFIG")
    base_path = Path(path) if path is not None else Path(env_path) if env_path else DEFAULT_RESEARCH_CONFIG
    cfg = load_toml(base_path)
    local_path = base_path.parent / "research.local.toml"
    if local_path.exists() and local_path.resolve() != base_path.resolve():
        cfg = _deep_merge(cfg, load_toml(local_path))
    return _apply_env_overrides(cfg)


def load_costs_config(path: Path | None = None) -> dict[str, Any]:
    return load_toml(path or DEFAULT_COSTS_CONFIG)


def free_gb(path: Path | str) -> float:
    p = Path(path)
    while not p.exists() and p != p.parent:
        p = p.parent
    usage = shutil.disk_usage(p)
    return usage.free / (1024**3)


def _system_drive_path() -> Path | None:
    if sys.platform == "win32":
        drive = os.environ.get("SystemDrive", "C:")
        if not drive.endswith(("\\", "/")):
            drive = drive + "\\"
        return Path(drive)
    c_path = Path("/mnt/c")
    return c_path if c_path.exists() else None


def check_disk_guard(cfg: dict[str, Any] | None = None, *, require_write_gb: float = 0.0) -> dict[str, float]:
    """Check free space on the data_root drive/anchor and the system drive; raise if below hard limit."""
    cfg = cfg or load_research_config()
    guard = cfg.get("disk_guard", {})
    min_data = float(guard.get("min_free_gb_d", guard.get("min_free_gb", 30.0)))
    warn_data = float(guard.get("warn_free_gb_d", guard.get("warn_free_gb", 45.0)))
    min_sys = float(guard.get("min_free_gb_c", guard.get("min_free_gb_system", 30.0)))

    stats: dict[str, float] = {}
    data_path = Path(cfg["paths"]["data_root"])
    anchor = data_path.anchor
    # On WSL a Windows-style drive path is not native; locate the nearest existing ancestor of data_path.
    data_free = free_gb(data_path if data_path.exists() else (anchor or data_path))
    stats["d_free_gb"] = round(data_free, 2)
    stats["data_free_gb"] = stats["d_free_gb"]
    if data_free < warn_data:
        warnings.warn(
            f"Data drive low free space ({data_path}): {data_free:.1f} GB (< {warn_data:.1f} GB)",
            stacklevel=2,
        )
    if data_free - require_write_gb < min_data:
        raise RuntimeError(
            f"Disk guard refused write: data drive ({data_path}) has {data_free:.1f} GB free, "
            f"need {require_write_gb:.1f} GB while keeping >= {min_data:.1f} GB"
        )

    sys_path = _system_drive_path()
    if sys_path is not None and sys_path.exists():
        sys_free = free_gb(sys_path)
        stats["c_free_gb"] = round(sys_free, 2)
        stats["system_free_gb"] = stats["c_free_gb"]
        if sys_free < min_sys:
            warnings.warn(
                f"System drive low free space ({sys_path}): {sys_free:.1f} GB (< {min_sys:.1f} GB)",
                stacklevel=2,
            )
    if sys.platform != "win32" and Path("/").exists():
        stats["wsl_root_free_gb"] = round(free_gb("/"), 2)
    return stats


def get_process_rss_gb() -> float:
    """Return current process resident set size (RSS) in GiB without external dependencies."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = _PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        get_proc = ctypes.windll.kernel32.GetCurrentProcess
        get_proc.restype = wintypes.HANDLE
        get_mem = ctypes.windll.psapi.GetProcessMemoryInfo
        get_mem.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        get_mem.restype = wintypes.BOOL
        hproc = get_proc()
        if get_mem(hproc, ctypes.byref(counters), counters.cb):
            return counters.WorkingSetSize / (1024**3)
        return 0.0

    proc_status = Path("/proc/self/status")
    if proc_status.exists():
        for line in proc_status.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                if len(parts) >= 2:
                    return int(parts[1]) / (1024**2)

    try:
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return (rss / (1024**3)) if sys.platform == "darwin" else (rss / (1024**2))
    except Exception:
        return 0.0


def check_memory_guard(cfg: dict[str, Any] | None = None, *, stage: str = "") -> dict[str, float]:
    """Enforce compute.mem_soft_gb (warn + gc) and compute.mem_hard_gb (raise MemoryError)."""
    import gc

    cfg = cfg or load_research_config()
    comp = cfg.get("compute", {})
    soft_gb = float(comp.get("mem_soft_gb", 6.0))
    hard_gb = float(comp.get("mem_hard_gb", 18.0))
    rss_gb = get_process_rss_gb()
    tag = f" [{stage}]" if stage else ""

    if rss_gb >= soft_gb:
        gc.collect()
        rss_gb = get_process_rss_gb()

    if rss_gb >= hard_gb:
        raise MemoryError(
            f"Memory guard refused to proceed{tag}: RSS {rss_gb:.2f} GB >= hard limit {hard_gb:.1f} GB"
        )
    if rss_gb >= soft_gb:
        warnings.warn(
            f"High memory usage{tag}: RSS {rss_gb:.2f} GB >= soft limit {soft_gb:.1f} GB",
            stacklevel=2,
        )
    return {
        "rss_gb": round(rss_gb, 3),
        "mem_soft_gb": soft_gb,
        "mem_hard_gb": hard_gb,
    }


def configure_runtime_env(cfg: dict[str, Any] | None = None) -> None:
    """Keep thread pools and temp dirs controlled."""
    cfg = cfg or load_research_config()
    threads = str(cfg.get("compute", {}).get("max_threads", 8))
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "POLARS_MAX_THREADS"):
        os.environ.setdefault(var, threads)

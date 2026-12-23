"""Lightweight SQLite-backed subprocess job runner with single-heavy-job mutex and SSE log streaming."""

from __future__ import annotations

import datetime as dt
import json
import os
import queue
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

HEAVY_JOB_KINDS = {"run", "paper", "mine", "mine-eval", "pit-build", "audit-219"}


def _now_iso() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def _get_proc_rss_mb(pid: int) -> float:
    try:
        import psutil

        proc = psutil.Process(pid)
        rss = proc.memory_info().rss
        for child in proc.children(recursive=True):
            try:
                rss += child.memory_info().rss
            except Exception:
                pass
        return round(rss / (1024**2), 1)
    except Exception:
        return 0.0


def _resolve_python_executable(repo_root: Path) -> str:
    """Prefer the project's .venv Python if executable; fallback to current sys.executable."""
    candidates = [
        repo_root / ".venv" / "Scripts" / "python.exe",
        repo_root / ".venv" / "bin" / "python",
    ]
    for cand in candidates:
        if cand.exists():
            return str(cand)
    return sys.executable


class JobManager:
    def __init__(self, db_path: Path, log_dir: Path, repo_root: Path):
        self.db_path = Path(db_path)
        self.log_dir = Path(log_dir)
        self.repo_root = Path(repo_root)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.Lock()
        self._active_heavy_job_id: str | None = None
        self._procs: dict[str, subprocess.Popen[str]] = {}
        self._subscribers: dict[str, list[queue.Queue[str | None]]] = {}

        self._init_db()
        self._mark_stale_running_jobs()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS web_jobs (
                    job_id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    title TEXT NOT NULL,
                    command_json TEXT NOT NULL,
                    params_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    pid INTEGER,
                    started_at TEXT NOT NULL,
                    finished_at TEXT,
                    duration_s REAL,
                    peak_rss_mb REAL DEFAULT 0.0,
                    exit_code INTEGER,
                    log_path TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS factor_notes (
                    factor_id TEXT PRIMARY KEY,
                    zh_desc TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )

    def _mark_stale_running_jobs(self) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE web_jobs SET status = 'interrupted', finished_at = ? WHERE status = 'running'",
                (_now_iso(),),
            )

    # --- Custom Chinese factor descriptions ---
    def get_factor_notes(self) -> dict[str, str]:
        with self._connect() as conn:
            rows = conn.execute("SELECT factor_id, zh_desc FROM factor_notes").fetchall()
            return {str(r["factor_id"]): str(r["zh_desc"]) for r in rows}

    def save_factor_note(self, factor_id: str, zh_desc: str) -> dict[str, str]:
        now = _now_iso()
        clean = zh_desc.strip()
        with self._connect() as conn:
            if not clean:
                conn.execute("DELETE FROM factor_notes WHERE factor_id = ?", (factor_id,))
            else:
                conn.execute(
                    "INSERT OR REPLACE INTO factor_notes (factor_id, zh_desc, updated_at) VALUES (?, ?, ?)",
                    (factor_id, clean, now),
                )
        return {"factor_id": factor_id, "zh_desc": clean, "updated_at": now}

    # --- Job queries ---
    def list_jobs(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM web_jobs ORDER BY started_at DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["command"] = json.loads(item.pop("command_json", "[]"))
            item["params"] = json.loads(item.pop("params_json", "{}"))
            out.append(item)
        return out

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM web_jobs WHERE job_id = ?", (job_id,)).fetchone()
        if row is None:
            return None
        item = dict(row)
        item["command"] = json.loads(item.pop("command_json", "[]"))
        item["params"] = json.loads(item.pop("params_json", "{}"))
        return item

    def get_active_heavy_job(self) -> dict[str, Any] | None:
        with self._lock:
            jid = self._active_heavy_job_id
        return self.get_job(jid) if jid else None

    def read_logs(self, job_id: str, tail: int = 300) -> str:
        job = self.get_job(job_id)
        if not job:
            return ""
        p = Path(job["log_path"])
        if not p.exists():
            return ""
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-tail:])

    # --- SSE subscription ---
    def subscribe(self, job_id: str) -> queue.Queue[str | None]:
        q: queue.Queue[str | None] = queue.Queue(maxsize=500)
        with self._lock:
            self._subscribers.setdefault(job_id, []).append(q)
        return q

    def unsubscribe(self, job_id: str, q: queue.Queue[str | None]) -> None:
        with self._lock:
            subs = self._subscribers.get(job_id, [])
            if q in subs:
                subs.remove(q)

    def _broadcast(self, job_id: str, line: str | None) -> None:
        with self._lock:
            subs = list(self._subscribers.get(job_id, []))
        for q in subs:
            try:
                q.put_nowait(line)
            except queue.Full:
                pass

    # --- Start / Cancel ---
    def start_cli_job(
        self,
        kind: str,
        title: str,
        cli_args: list[str],
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        is_heavy = kind in HEAVY_JOB_KINDS
        with self._lock:
            if is_heavy and self._active_heavy_job_id is not None:
                raise RuntimeError(
                    f"已有重算任务正在运行 ({self._active_heavy_job_id})，为保护内存，请等待其完成或先手动终止。"
                )
            job_id = f"{kind}_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
            if is_heavy:
                self._active_heavy_job_id = job_id

        py_exe = _resolve_python_executable(self.repo_root)
        cmd = [py_exe, "-u", "-m", "alphalab.cli", *cli_args]
        log_path = self.log_dir / f"{job_id}.log"
        started_at = _now_iso()

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO web_jobs (
                    job_id, kind, title, command_json, params_json,
                    status, pid, started_at, log_path
                ) VALUES (?, ?, ?, ?, ?, 'running', NULL, ?, ?)
                """,
                (
                    job_id,
                    kind,
                    title,
                    json.dumps(cmd, ensure_ascii=False),
                    json.dumps(params or {}, ensure_ascii=False),
                    started_at,
                    str(log_path),
                ),
            )

        t = threading.Thread(
            target=self._run_worker,
            args=(job_id, cmd, log_path, is_heavy),
            daemon=True,
        )
        t.start()
        return self.get_job(job_id) or {"job_id": job_id, "status": "running"}

    def _run_worker(self, job_id: str, cmd: list[str], log_path: Path, is_heavy: bool) -> None:
        t0 = time.perf_counter()
        peak_rss_mb = 0.0
        exit_code: int | None = None
        status = "failed"
        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"

        try:
            with log_path.open("w", encoding="utf-8", errors="replace") as lf:
                header = f"[{_now_iso()}] $ {' '.join(cmd)}\n"
                lf.write(header)
                lf.flush()
                self._broadcast(job_id, header.rstrip("\n"))

                proc = subprocess.Popen(
                    cmd,
                    cwd=str(self.repo_root),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                    env=env,
                )
                with self._lock:
                    self._procs[job_id] = proc
                with self._connect() as conn:
                    conn.execute("UPDATE web_jobs SET pid = ? WHERE job_id = ?", (proc.pid, job_id))

                last_poll = 0.0
                assert proc.stdout is not None
                for line in proc.stdout:
                    lf.write(line)
                    lf.flush()
                    self._broadcast(job_id, line.rstrip("\r\n"))
                    now = time.perf_counter()
                    if now - last_poll >= 1.0:
                        last_poll = now
                        rss = _get_proc_rss_mb(proc.pid)
                        if rss > peak_rss_mb:
                            peak_rss_mb = rss
                            with self._connect() as conn:
                                conn.execute(
                                    "UPDATE web_jobs SET peak_rss_mb = ? WHERE job_id = ?",
                                    (peak_rss_mb, job_id),
                                )

                exit_code = proc.wait()
                # Check if cancelled externally
                cur = self.get_job(job_id)
                if cur and cur.get("status") == "cancelled":
                    status = "cancelled"
                else:
                    status = "succeeded" if exit_code == 0 else "failed"
                footer = f"[{_now_iso()}] 任务结束 | status={status} | exit_code={exit_code} | peak_rss={peak_rss_mb:.1f} MB\n"
                lf.write(footer)
                lf.flush()
                self._broadcast(job_id, footer.rstrip("\n"))
        except Exception as exc:
            msg = f"[{_now_iso()}] 启动或执行异常: {exc}\n"
            with log_path.open("a", encoding="utf-8", errors="replace") as lf:
                lf.write(msg)
            self._broadcast(job_id, msg.rstrip("\n"))
            status = "failed"
        finally:
            duration = round(time.perf_counter() - t0, 2)
            with self._connect() as conn:
                conn.execute(
                    """
                    UPDATE web_jobs
                    SET status = ?, finished_at = ?, duration_s = ?, peak_rss_mb = ?, exit_code = ?
                    WHERE job_id = ?
                    """,
                    (status, _now_iso(), duration, peak_rss_mb, exit_code, job_id),
                )
            with self._lock:
                self._procs.pop(job_id, None)
                if is_heavy and self._active_heavy_job_id == job_id:
                    self._active_heavy_job_id = None
            self._broadcast(job_id, None)

    def cancel_job(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            proc = self._procs.get(job_id)
        if proc is None:
            raise KeyError(f"任务 {job_id} 未在运行中")
        with self._connect() as conn:
            conn.execute("UPDATE web_jobs SET status = 'cancelled' WHERE job_id = ?", (job_id,))
        try:
            proc.terminate()
        except Exception:
            pass
        return self.get_job(job_id) or {"job_id": job_id, "status": "cancelled"}

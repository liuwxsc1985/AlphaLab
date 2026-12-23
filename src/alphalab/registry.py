"""SQLite experiment registry (summaries only; daily series stored in Parquet per run)."""

from __future__ import annotations

import json
import sqlite3
import subprocess
from pathlib import Path
from typing import Any


def get_git_sha(repo_root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out
    except Exception:
        return "unknown"


class Registry:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                git_sha TEXT,
                stage TEXT,
                params_json TEXT,
                duration_s REAL,
                notes TEXT
            );
            CREATE TABLE IF NOT EXISTS factors (
                factor_id TEXT PRIMARY KEY,
                name TEXT,
                expr TEXT NOT NULL,
                source TEXT,
                status TEXT NOT NULL,
                reason TEXT,
                lookback INTEGER,
                ops_json TEXT,
                price_level_warning INTEGER DEFAULT 0,
                semantic_version TEXT
            );
            CREATE TABLE IF NOT EXISTS metrics (
                run_id TEXT NOT NULL,
                factor_id TEXT NOT NULL,
                split_name TEXT NOT NULL,
                horizon INTEGER NOT NULL,
                universe TEXT NOT NULL,
                metrics_json TEXT NOT NULL,
                PRIMARY KEY (run_id, factor_id, split_name, horizon, universe)
            );
            CREATE TABLE IF NOT EXISTS frozen_selection (
                freeze_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                git_sha TEXT,
                rules_json TEXT NOT NULL,
                selected_json TEXT NOT NULL,
                directions_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS mining_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                round_idx INTEGER NOT NULL,
                factor_id TEXT NOT NULL,
                name TEXT,
                hypothesis TEXT,
                expr TEXT NOT NULL,
                source TEXT,
                status TEXT NOT NULL,
                reason TEXT,
                primary_h INTEGER,
                rank_ic REAL,
                nw_t REAL,
                same_yr REAL,
                mono REAL,
                max_corr REAL,
                corr_with TEXT,
                created_at TEXT NOT NULL
            );
            """
        )
        self.conn.commit()

    def log_run(
        self,
        run_id: str,
        created_at: str,
        git_sha: str,
        stage: str,
        params: dict[str, Any],
        duration_s: float = 0.0,
        notes: str = "",
    ) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO runs VALUES (?, ?, ?, ?, ?, ?, ?)",
            (run_id, created_at, git_sha, stage, json.dumps(params, ensure_ascii=False), duration_s, notes),
        )
        self.conn.commit()

    def upsert_factors(self, rows: list[dict[str, Any]]) -> None:
        self.conn.executemany(
            "INSERT OR REPLACE INTO factors VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    r["id"],
                    r.get("name", ""),
                    r["expr"],
                    r.get("source", "quantaalpha"),
                    r["status"],
                    r.get("reason", ""),
                    r.get("lookback"),
                    json.dumps(r.get("ops", [])),
                    int(bool(r.get("price_level_warning", False))),
                    r.get("semantic_version", "v1.0-clean"),
                )
                for r in rows
            ],
        )
        self.conn.commit()

    def log_metrics_batch(self, rows: list[tuple[str, str, str, int, str, dict[str, Any]]]) -> None:
        self.conn.executemany(
            "INSERT OR REPLACE INTO metrics VALUES (?, ?, ?, ?, ?, ?)",
            [
                (run_id, fid, split, int(h), uni, json.dumps(m, ensure_ascii=False))
                for run_id, fid, split, h, uni, m in rows
            ],
        )
        self.conn.commit()

    def save_freeze(
        self,
        freeze_id: str,
        created_at: str,
        git_sha: str,
        rules: dict[str, Any],
        selected: list[str],
        directions: dict[str, int],
    ) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO frozen_selection VALUES (?, ?, ?, ?, ?, ?)",
            (
                freeze_id,
                created_at,
                git_sha,
                json.dumps(rules, ensure_ascii=False),
                json.dumps(selected, ensure_ascii=False),
                json.dumps(directions, ensure_ascii=False),
            ),
        )
        self.conn.commit()

    def log_mining_attempt(self, row: dict[str, Any]) -> None:
        self.conn.execute(
            """
            INSERT INTO mining_log (
                run_id, round_idx, factor_id, name, hypothesis, expr, source,
                status, reason, primary_h, rank_ic, nw_t, same_yr, mono,
                max_corr, corr_with, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                row["run_id"],
                int(row.get("round_idx", 0)),
                row["factor_id"],
                row.get("name", ""),
                row.get("hypothesis", ""),
                row["expr"],
                row.get("source", ""),
                row["status"],
                row.get("reason", ""),
                row.get("primary_h"),
                row.get("rank_ic"),
                row.get("nw_t"),
                row.get("same_yr"),
                row.get("mono"),
                row.get("max_corr"),
                row.get("corr_with", ""),
                row["created_at"],
            ),
        )
        self.conn.commit()

    def get_accepted_mined_factors(self, limit: int = 50) -> list[dict[str, Any]]:
        cur = self.conn.execute(
            """
            SELECT f.factor_id, f.name, f.expr, f.source, f.status,
                   m.rank_ic, m.nw_t, m.same_yr, m.mono, m.primary_h, m.hypothesis
            FROM factors f
            LEFT JOIN (
                SELECT factor_id, rank_ic, nw_t, same_yr, mono, primary_h, hypothesis, MAX(id)
                FROM mining_log
                GROUP BY factor_id
            ) m ON f.factor_id = m.factor_id
            WHERE f.status IN ('mined_candidate', 'selected', 'ok_frozen')
            ORDER BY ABS(COALESCE(m.nw_t, 0)) DESC
            LIMIT ?
            """,
            (int(limit),),
        )
        return [dict(r) for r in cur.fetchall()]

    def get_recent_mining_log(self, limit: int = 30, *, status: str | None = None) -> list[dict[str, Any]]:
        if status is not None:
            cur = self.conn.execute(
                "SELECT * FROM mining_log WHERE status = ? ORDER BY id DESC LIMIT ?",
                (status, int(limit)),
            )
        else:
            cur = self.conn.execute(
                "SELECT * FROM mining_log ORDER BY id DESC LIMIT ?",
                (int(limit),),
            )
        return [dict(r) for r in cur.fetchall()]

    def existing_factor_ids(self) -> set[str]:
        cur = self.conn.execute("SELECT factor_id FROM factors")
        return {str(r[0]) for r in cur.fetchall()}

    def close(self) -> None:
        self.conn.close()

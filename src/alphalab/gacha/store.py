"""SQLite WAL 9-table store + tamper-evident append-only vault_audit.jsonl hash chain."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any


GENESIS_HASH = "0" * 64


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


class GachaStore:
    """Unified registry.sqlite WAL store for Gacha V2 (9 tables + external hash-chain audit)."""

    def __init__(self, db_path: Path, vault_jsonl_path: Path | None = None):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.vault_jsonl_path = Path(vault_jsonl_path) if vault_jsonl_path else (self.db_path.parent / "vault_audit.jsonl")
        self.conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=NORMAL;")
        self.conn.execute("PRAGMA busy_timeout=10000;")
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS gacha_runs (
                run_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                git_sha TEXT,
                config_json TEXT NOT NULL,
                data_audit_json TEXT NOT NULL,
                telemetry_json TEXT,
                status TEXT NOT NULL,
                notes TEXT
            );
            CREATE TABLE IF NOT EXISTS gacha_hypotheses (
                hyp_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                island TEXT NOT NULL,
                track TEXT NOT NULL,
                source_type TEXT NOT NULL,
                defect_task_json TEXT,
                hypothesis TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS gacha_templates (
                template_hash TEXT PRIMARY KEY,
                family_hash TEXT NOT NULL,
                island TEXT NOT NULL,
                track TEXT NOT NULL,
                template_expr TEXT NOT NULL,
                param_grid_json TEXT,
                parent_hash TEXT,
                gen_op TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS gacha_trials (
                trial_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                round_idx INTEGER NOT NULL,
                template_hash TEXT NOT NULL,
                family_hash TEXT NOT NULL,
                expression_hash TEXT NOT NULL,
                signal_hash TEXT,
                portfolio_hash TEXT,
                expr TEXT NOT NULL,
                track TEXT NOT NULL,
                island TEXT NOT NULL,
                horizon_bucket TEXT NOT NULL,
                is_placebo INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL,
                reason TEXT,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_gacha_trials_expr_hash ON gacha_trials(expression_hash);
            CREATE INDEX IF NOT EXISTS idx_gacha_trials_status ON gacha_trials(status);
            CREATE INDEX IF NOT EXISTS idx_gacha_trials_placebo ON gacha_trials(is_placebo, status);

            CREATE TABLE IF NOT EXISTS gacha_metrics (
                trial_id TEXT PRIMARY KEY,
                primary_h INTEGER NOT NULL,
                decay_json TEXT,
                track_metrics_json TEXT,
                plateau_json TEXT,
                stress_json TEXT,
                stats_json TEXT,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS gacha_lineage (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                child_hash TEXT NOT NULL,
                parent_hash TEXT,
                gen_op TEXT NOT NULL,
                run_id TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS gacha_elites (
                cell_key TEXT PRIMARY KEY,
                island TEXT NOT NULL,
                track TEXT NOT NULL,
                horizon_bucket TEXT NOT NULL,
                slot_idx INTEGER NOT NULL,
                trial_id TEXT NOT NULL,
                expression_hash TEXT NOT NULL,
                score REAL NOT NULL,
                behavior_json TEXT,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS gacha_freezes (
                freeze_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                git_sha TEXT,
                baseline_name TEXT NOT NULL,
                selected_trials_json TEXT NOT NULL,
                ablation_json TEXT NOT NULL,
                snapshot_json TEXT NOT NULL,
                notes TEXT
            );
            CREATE TABLE IF NOT EXISTS vault_audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                prev_sha256 TEXT NOT NULL,
                entry_sha256 TEXT NOT NULL UNIQUE,
                dataset_id TEXT NOT NULL,
                date_range TEXT NOT NULL,
                provenance_state TEXT NOT NULL,
                freeze_id TEXT,
                git_sha TEXT,
                metrics_json TEXT,
                used_for_selection INTEGER NOT NULL DEFAULT 0
            );
            """
        )
        self.conn.commit()

    def log_run(
        self,
        *,
        run_id: str,
        git_sha: str,
        config: dict[str, Any],
        data_audit: dict[str, Any],
        telemetry: dict[str, Any] | None = None,
        status: str = "running",
        notes: str = "",
    ) -> None:
        now = dt.datetime.now().isoformat(timespec="seconds")
        with self.conn:
            self.conn.execute(
                """
                INSERT OR REPLACE INTO gacha_runs
                (run_id, created_at, git_sha, config_json, data_audit_json, telemetry_json, status, notes)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id, now, git_sha,
                    json.dumps(config, ensure_ascii=False),
                    json.dumps(data_audit, ensure_ascii=False),
                    json.dumps(telemetry or {}, ensure_ascii=False),
                    status, notes,
                ),
            )

    def log_hypotheses_batch(self, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        now = dt.datetime.now().isoformat(timespec="seconds")
        with self.conn:
            self.conn.executemany(
                """
                INSERT OR REPLACE INTO gacha_hypotheses
                (hyp_id, run_id, island, track, source_type, defect_task_json, hypothesis, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        r["hyp_id"], r["run_id"], r["island"], r["track"], r.get("source_type", "llm"),
                        json.dumps(r.get("defect_task"), ensure_ascii=False) if r.get("defect_task") else None,
                        r.get("hypothesis", ""), r.get("created_at", now),
                    )
                    for r in rows
                ],
            )

    def upsert_templates(self, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        now = dt.datetime.now().isoformat(timespec="seconds")
        with self.conn:
            self.conn.executemany(
                """
                INSERT OR IGNORE INTO gacha_templates
                (template_hash, family_hash, island, track, template_expr, param_grid_json, parent_hash, gen_op, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        r["template_hash"], r["family_hash"], r["island"], r["track"],
                        r["template_expr"], json.dumps(r.get("param_grid", {}), ensure_ascii=False),
                        r.get("parent_hash", ""), r.get("gen_op", "cold"), r.get("created_at", now),
                    )
                    for r in rows
                ],
            )

    def log_trials_batch(self, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        now = dt.datetime.now().isoformat(timespec="seconds")
        with self.conn:
            self.conn.executemany(
                """
                INSERT OR REPLACE INTO gacha_trials
                (trial_id, run_id, round_idx, template_hash, family_hash, expression_hash,
                 signal_hash, portfolio_hash, expr, track, island, horizon_bucket,
                 is_placebo, status, reason, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        r["trial_id"], r["run_id"], int(r.get("round_idx", 0)),
                        r["template_hash"], r["family_hash"], r["expression_hash"],
                        r.get("signal_hash", ""), r.get("portfolio_hash", ""),
                        r["expr"], r["track"], r["island"], r.get("horizon_bucket", "mid"),
                        int(bool(r.get("is_placebo", False))), str(r["status"]),
                        r.get("reason", ""), r.get("created_at", now),
                    )
                    for r in rows
                ],
            )

    def log_metrics_batch(self, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        now = dt.datetime.now().isoformat(timespec="seconds")
        with self.conn:
            self.conn.executemany(
                """
                INSERT OR REPLACE INTO gacha_metrics
                (trial_id, primary_h, decay_json, track_metrics_json, plateau_json, stress_json, stats_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        r["trial_id"], int(r.get("primary_h", 20)),
                        json.dumps(r.get("decay", {}), ensure_ascii=False),
                        json.dumps(r.get("track_metrics", {}), ensure_ascii=False),
                        json.dumps(r.get("plateau", {}), ensure_ascii=False),
                        json.dumps(r.get("stress", {}), ensure_ascii=False),
                        json.dumps(r.get("stats", {}), ensure_ascii=False),
                        r.get("updated_at", now),
                    )
                    for r in rows
                ],
            )

    def log_lineage_batch(self, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        now = dt.datetime.now().isoformat(timespec="seconds")
        with self.conn:
            self.conn.executemany(
                "INSERT INTO gacha_lineage (child_hash, parent_hash, gen_op, run_id, created_at) VALUES (?, ?, ?, ?, ?)",
                [(r["child_hash"], r.get("parent_hash", ""), r["gen_op"], r["run_id"], r.get("created_at", now)) for r in rows],
            )

    def upsert_elites(self, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        now = dt.datetime.now().isoformat(timespec="seconds")
        with self.conn:
            self.conn.executemany(
                """
                INSERT OR REPLACE INTO gacha_elites
                (cell_key, island, track, horizon_bucket, slot_idx, trial_id, expression_hash, score, behavior_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        r["cell_key"], r["island"], r["track"], r["horizon_bucket"],
                        int(r["slot_idx"]), r["trial_id"], r["expression_hash"], float(r["score"]),
                        json.dumps(r.get("behavior", {}), ensure_ascii=False), r.get("updated_at", now),
                    )
                    for r in rows
                ],
            )

    def save_freeze(
        self,
        *,
        freeze_id: str,
        git_sha: str,
        baseline_name: str,
        selected_trials: list[dict[str, Any]],
        ablation: list[dict[str, Any]],
        snapshot: dict[str, Any],
        notes: str = "",
    ) -> None:
        now = dt.datetime.now().isoformat(timespec="seconds")
        with self.conn:
            self.conn.execute(
                """
                INSERT OR REPLACE INTO gacha_freezes
                (freeze_id, created_at, git_sha, baseline_name, selected_trials_json, ablation_json, snapshot_json, notes)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    freeze_id, now, git_sha, baseline_name,
                    json.dumps(selected_trials, ensure_ascii=False),
                    json.dumps(ablation, ensure_ascii=False),
                    json.dumps(snapshot, ensure_ascii=False),
                    notes,
                ),
            )

    def get_freeze(self, freeze_id: str) -> dict[str, Any] | None:
        row = self.conn.execute("SELECT * FROM gacha_freezes WHERE freeze_id = ?", (freeze_id,)).fetchone()
        if row is None:
            return None
        d = dict(row)
        d["selected_trials"] = json.loads(d["selected_trials_json"])
        d["ablation"] = json.loads(d["ablation_json"])
        d["snapshot"] = json.loads(d["snapshot_json"])
        return d

    def get_known_expression_hashes(self) -> set[str]:
        cur = self.conn.execute("SELECT DISTINCT expression_hash FROM gacha_trials")
        return {str(r[0]) for r in cur.fetchall()}

    def get_known_hashes(self) -> dict[str, set[str]]:
        out: dict[str, set[str]] = {"template_hash": set(), "expression_hash": set(), "signal_hash": set(), "portfolio_hash": set()}
        for r in self.conn.execute("SELECT template_hash FROM gacha_templates"):
            if r[0]:
                out["template_hash"].add(str(r[0]))
        for r in self.conn.execute("SELECT expression_hash, signal_hash, portfolio_hash FROM gacha_trials"):
            for k in ("expression_hash", "signal_hash", "portfolio_hash"):
                if r[k]:
                    out[k].add(str(r[k]))
        return out

    def get_elites(self) -> list[dict[str, Any]]:
        cur = self.conn.execute(
            """
            SELECT e.*, t.expr, t.family_hash, t.template_hash, m.track_metrics_json, m.stats_json
            FROM gacha_elites e
            JOIN gacha_trials t ON e.trial_id = t.trial_id
            LEFT JOIN gacha_metrics m ON e.trial_id = m.trial_id
            ORDER BY e.score DESC
            """
        )
        return [dict(r) for r in cur.fetchall()]

    def get_placebo_pass_rate(self) -> float:
        row = self.conn.execute(
            "SELECT COUNT(*), SUM(CASE WHEN status IN ('ELITE','FROZEN') THEN 1 ELSE 0 END) FROM gacha_trials WHERE is_placebo = 1"
        ).fetchone()
        tot = int(row[0] or 0)
        return (int(row[1] or 0) / tot) if tot > 0 else 0.0

    def get_cumulative_trial_stats(self) -> dict[str, Any]:
        total = self.conn.execute("SELECT COUNT(*) FROM gacha_trials WHERE is_placebo = 0").fetchone()[0]
        n_families = self.conn.execute("SELECT COUNT(DISTINCT family_hash) FROM gacha_trials WHERE is_placebo = 0").fetchone()[0]
        by_status = {
            str(r[0]): int(r[1])
            for r in self.conn.execute("SELECT status, COUNT(*) FROM gacha_trials WHERE is_placebo = 0 GROUP BY status").fetchall()
        }
        p_tot = self.conn.execute("SELECT COUNT(*) FROM gacha_trials WHERE is_placebo = 1").fetchone()[0]
        p_pass = self.conn.execute(
            "SELECT COUNT(*) FROM gacha_trials WHERE is_placebo = 1 AND status IN ('ELITE', 'FROZEN')"
        ).fetchone()[0]
        elites_cnt = self.conn.execute("SELECT COUNT(*) FROM gacha_elites").fetchone()[0]
        freezes_cnt = self.conn.execute("SELECT COUNT(*) FROM gacha_freezes").fetchone()[0]
        vault_cnt = self.conn.execute("SELECT COUNT(*) FROM vault_audit_log").fetchone()[0]
        return {
            "total_trials": int(total),
            "unique_families": int(n_families),
            "by_status": by_status,
            "placebo_total": int(p_tot),
            "placebo_passed": int(p_pass),
            "placebo_pass_rate": (p_pass / p_tot) if p_tot > 0 else 0.0,
            "elites_count": int(elites_cnt),
            "freezes_count": int(freezes_cnt),
            "vault_reveals": int(vault_cnt),
        }

    def _last_vault_hash(self) -> str:
        row = self.conn.execute("SELECT entry_sha256 FROM vault_audit_log ORDER BY id DESC LIMIT 1").fetchone()
        return str(row[0]) if row else GENESIS_HASH

    def append_vault_audit(
        self,
        *,
        dataset_id: str,
        date_range: str,
        provenance_state: str,
        freeze_id: str,
        git_sha: str,
        metrics: dict[str, Any],
        used_for_selection: bool = False,
    ) -> dict[str, Any]:
        """Dual-write tamper-evident hash-chained audit entry to SQLite + vault_audit.jsonl."""
        ok, msg = self.verify_vault_chain()
        if not ok:
            raise RuntimeError(f"Vault audit chain integrity check failed before append: {msg}")

        prev_sha = self._last_vault_hash()
        now = dt.datetime.now().isoformat(timespec="seconds")
        payload = {
            "created_at": now,
            "prev_sha256": prev_sha,
            "dataset_id": dataset_id,
            "date_range": date_range,
            "provenance_state": provenance_state,
            "freeze_id": freeze_id,
            "git_sha": git_sha,
            "metrics_exposed": metrics,
            "used_for_selection": bool(used_for_selection),
        }
        entry_sha = hashlib.sha256((prev_sha + _canonical_json(payload)).encode("utf-8")).hexdigest()
        record = {**payload, "entry_sha256": entry_sha}

        with self.conn:
            self.conn.execute(
                """
                INSERT INTO vault_audit_log
                (created_at, prev_sha256, entry_sha256, dataset_id, date_range, provenance_state,
                 freeze_id, git_sha, metrics_json, used_for_selection)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now, prev_sha, entry_sha, dataset_id, date_range, provenance_state,
                    freeze_id, git_sha, json.dumps(metrics, ensure_ascii=False), int(bool(used_for_selection)),
                ),
            )

        self.vault_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        with self.vault_jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(_canonical_json(record) + "\n")
        return record

    def verify_vault_chain(self) -> tuple[bool, str]:
        """Verify continuity & consistency of vault_audit.jsonl and SQLite vault_audit_log."""
        db_rows = self.conn.execute(
            "SELECT prev_sha256, entry_sha256 FROM vault_audit_log ORDER BY id ASC"
        ).fetchall()
        jsonl_records: list[dict[str, Any]] = []
        if self.vault_jsonl_path.exists():
            for line_no, raw in enumerate(self.vault_jsonl_path.read_text(encoding="utf-8").splitlines(), 1):
                if not raw.strip():
                    continue
                try:
                    rec = json.loads(raw)
                except Exception as exc:
                    return False, f"Corrupted JSON at line {line_no}: {exc}"
                jsonl_records.append(rec)

        if len(db_rows) != len(jsonl_records):
            return False, f"Count mismatch: sqlite={len(db_rows)} vs jsonl={len(jsonl_records)}"

        expected_prev = GENESIS_HASH
        for idx, (db_r, jrec) in enumerate(zip(db_rows, jsonl_records)):
            if jrec.get("prev_sha256") != expected_prev or str(db_r[0]) != expected_prev:
                return False, f"Broken prev_sha256 at entry {idx}"
            payload = {k: v for k, v in jrec.items() if k != "entry_sha256"}
            recalc = hashlib.sha256((expected_prev + _canonical_json(payload)).encode("utf-8")).hexdigest()
            if recalc != jrec.get("entry_sha256") or recalc != str(db_r[1]):
                return False, f"Hash mismatch at entry {idx}"
            expected_prev = recalc
        return True, f"OK ({len(jsonl_records)} entries verified)"

    def close(self) -> None:
        self.conn.close()

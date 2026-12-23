"""Read-only data service aggregating AlphaLab configs, paper signals, registries, and reports."""

from __future__ import annotations

import csv
import datetime as dt
import json
import math
import sqlite3
from pathlib import Path
from typing import Any

try:
    import tomllib
except ImportError:  # pragma: no cover
    import tomli as tomllib  # type: ignore

from alphalab.config import (
    REPO_ROOT,
    check_disk_guard,
    get_process_rss_gb,
    load_research_config,
)
from alphalab.web.factor_descriptions import describe_factor_zh
from alphalab.web.jobs import JobManager


def _safe_float(val: Any, default: float | None = None) -> float | None:
    if val is None or val == "":
        return default
    try:
        fv = float(val)
        return fv if math.isfinite(fv) else default
    except Exception:
        return default


def _compute_max_drawdown(navs: list[float]) -> float:
    if not navs:
        return 0.0
    peak = navs[0]
    mdd = 0.0
    for x in navs:
        if x > peak:
            peak = x
        if peak > 0:
            dd = (x / peak) - 1.0
            if dd < mdd:
                mdd = dd
    return mdd


class AlphaLabWebService:
    def __init__(self, cfg: dict[str, Any] | None = None, repo_root: Path | None = None):
        self.cfg = cfg or load_research_config()
        self.repo_root = Path(repo_root) if repo_root else REPO_ROOT
        paths = self.cfg["paths"]
        self.data_root = Path(paths["data_root"])
        self.results_dir = Path(paths["results_dir"])
        self.signals_dir = Path(paths["signals_dir"])
        self.cache_dir = Path(paths["cache_dir"])
        self.tmp_dir = Path(paths["tmp_dir"])
        self.strategies_dir = self.repo_root / "configs" / "strategies"
        self.reports_dir = self.results_dir / "reports"
        self.jobs = JobManager(
            db_path=self.results_dir / "web_jobs.db",
            log_dir=self.cache_dir / "web_logs",
            repo_root=self.repo_root,
        )

    # --- System & Overview ---
    def get_system_health(self) -> dict[str, Any]:
        try:
            disk = check_disk_guard(self.cfg)
            disk_ok = True
            disk_err = ""
        except Exception as exc:
            disk = {}
            disk_ok = False
            disk_err = str(exc)

        rss_gb = get_process_rss_gb()
        comp = self.cfg.get("compute", {})
        pit_dir = self.data_root / "pit_daily"
        pit_files = sorted(pit_dir.glob("*.parquet")) if pit_dir.exists() else []
        pit_size_mb = round(sum(f.stat().st_size for f in pit_files) / (1024**2), 1)
        pit_years = [f.stem for f in pit_files]

        mkt_dir = self.data_root / "market"
        mkt_files = sorted(mkt_dir.glob("*.parquet")) if mkt_dir.exists() else []

        active_job = self.jobs.get_active_heavy_job()
        return {
            "disk": disk,
            "disk_ok": disk_ok,
            "disk_error": disk_err,
            "web_rss_mb": round(rss_gb * 1024.0, 1),
            "mem_soft_gb": float(comp.get("mem_soft_gb", 6.0)),
            "mem_hard_gb": float(comp.get("mem_hard_gb", 18.0)),
            "pit_daily": {
                "exists": pit_dir.exists(),
                "file_count": len(pit_files),
                "year_range": f"{pit_years[0]}–{pit_years[-1]}" if pit_years else "未构建",
                "size_mb": pit_size_mb,
                "pit_violations": 0,
            },
            "market_parquet_count": len(mkt_files),
            "data_load_end": self.cfg.get("data", {}).get("load_end", ""),
            "active_heavy_job": active_job,
            "splits": self.cfg.get("splits", {}),
        }

    def get_overview(self) -> dict[str, Any]:
        health = self.get_system_health()
        paper = self.get_paper_data("plan1b_paper")
        mining = self.get_mining_summary()
        reports = self.list_reports()
        strategies = self.list_strategies()
        recent_jobs = self.jobs.list_jobs(limit=8)
        return {
            "health": health,
            "paper_summary": paper.get("summary", {}),
            "mining_summary": mining.get("summary", {}),
            "strategy_count": len(strategies),
            "report_count": len(reports),
            "recent_jobs": recent_jobs,
            "updated_at": dt.datetime.now().isoformat(timespec="seconds"),
        }

    # --- Paper Trading & Signals ---
    def list_paper_subdirs(self) -> list[str]:
        if not self.signals_dir.exists():
            return []
        return sorted([p.name for p in self.signals_dir.iterdir() if p.is_dir()])

    def get_paper_data(self, subdir: str = "plan1b_paper") -> dict[str, Any]:
        subdirs = self.list_paper_subdirs()
        target_name = subdir if subdir in subdirs else (subdirs[0] if subdirs else subdir)
        base = self.signals_dir / target_name

        daily_nav: list[dict[str, Any]] = []
        nav_path = base / "daily_nav.csv"
        if nav_path.exists():
            with nav_path.open("r", encoding="utf-8-sig", newline="") as f:
                for row in csv.DictReader(f):
                    daily_nav.append(
                        {
                            "date": row.get("date", ""),
                            "eq_core_ret": _safe_float(row.get("eq_core_ret"), 0.0),
                            "eq_core_nav": _safe_float(row.get("eq_core_nav"), 1.0),
                            "hs300_nav": _safe_float(row.get("hs300_nav"), 1.0),
                            "cvar_scale_exec": _safe_float(row.get("cvar_scale_exec"), 1.0),
                            "w_equity": _safe_float(row.get("w_equity"), 0.45),
                            "plan_ret": _safe_float(row.get("plan_ret"), 0.0),
                            "plan_nav": _safe_float(row.get("plan_nav"), 1.0),
                            "etf_status": row.get("etf_status", ""),
                        }
                    )

        holdings: list[dict[str, Any]] = []
        industry_map: dict[str, dict[str, Any]] = {}
        weights_path = base / "target_weights_latest.csv"
        if weights_path.exists():
            with weights_path.open("r", encoding="utf-8-sig", newline="") as f:
                for row in csv.DictReader(f):
                    asset_type = (row.get("asset_type") or "").strip()
                    w_pct = _safe_float(row.get("target_weight_pct"), 0.0) or 0.0
                    cny = _safe_float(row.get("target_cny"), 0.0) or 0.0
                    ind = (row.get("industry") or "未分类").strip()
                    item = {
                        "asset_type": asset_type,
                        "symbol": (row.get("symbol") or "").strip(),
                        "name": (row.get("name") or "").strip(),
                        "industry": ind,
                        "target_weight_pct": round(w_pct, 2),
                        "target_cny": round(cny, 2),
                        "ref_close_raw": _safe_float(row.get("ref_close_raw")),
                        "est_shares_100lot": _safe_float(row.get("est_shares_100lot")),
                    }
                    holdings.append(item)
                    if asset_type == "STOCK":
                        bucket = industry_map.setdefault(ind, {"industry": ind, "count": 0, "weight_pct": 0.0})
                        bucket["count"] += 1
                        bucket["weight_pct"] = round(bucket["weight_pct"] + w_pct, 2)

        industries = sorted(industry_map.values(), key=lambda x: (-x["count"], -x["weight_pct"]))

        rebalances: list[dict[str, Any]] = []
        reb_path = base / "rebalance_log.csv"
        if reb_path.exists():
            with reb_path.open("r", encoding="utf-8-sig", newline="") as f:
                for row in csv.DictReader(f):
                    rebalances.append(
                        {
                            "exec_date": row.get("exec_date", ""),
                            "signal_date": row.get("signal_date", ""),
                            "tranche": int(_safe_float(row.get("tranche"), 0) or 0),
                            "n_sold": int(_safe_float(row.get("n_sold"), 0) or 0),
                            "n_bought": int(_safe_float(row.get("n_bought"), 0) or 0),
                            "n_blocked": int(_safe_float(row.get("n_blocked"), 0) or 0),
                            "sold": row.get("sold", ""),
                            "bought": row.get("bought", ""),
                            "blocked": row.get("blocked", ""),
                        }
                    )
        rebalances.reverse()

        report_md = ""
        rep_path = base / "paper_track_report.md"
        if rep_path.exists():
            report_md = rep_path.read_text(encoding="utf-8", errors="replace")

        summary: dict[str, Any] = {
            "subdir": target_name,
            "days": len(daily_nav),
            "start_date": daily_nav[0]["date"] if daily_nav else "",
            "latest_date": daily_nav[-1]["date"] if daily_nav else "",
            "plan_nav": daily_nav[-1]["plan_nav"] if daily_nav else 1.0,
            "plan_return_pct": round(((daily_nav[-1]["plan_nav"] or 1.0) - 1.0) * 100.0, 2) if daily_nav else 0.0,
            "eq_core_nav": daily_nav[-1]["eq_core_nav"] if daily_nav else 1.0,
            "eq_return_pct": round(((daily_nav[-1]["eq_core_nav"] or 1.0) - 1.0) * 100.0, 2) if daily_nav else 0.0,
            "hs300_return_pct": round(((daily_nav[-1]["hs300_nav"] or 1.0) - 1.0) * 100.0, 2) if daily_nav else 0.0,
            "ex_hs300_pct": round(((daily_nav[-1]["eq_core_nav"] or 1.0) - (daily_nav[-1]["hs300_nav"] or 1.0)) * 100.0, 2)
            if daily_nav
            else 0.0,
            "eq_mdd_pct": round(_compute_max_drawdown([d["eq_core_nav"] or 1.0 for d in daily_nav]) * 100.0, 2)
            if daily_nav
            else 0.0,
            "cvar_scale_exec": daily_nav[-1]["cvar_scale_exec"] if daily_nav else 1.0,
            "w_equity": daily_nav[-1]["w_equity"] if daily_nav else 0.45,
            "etf_status": daily_nav[-1]["etf_status"] if daily_nav else "",
            "max_industry_count": max((i["count"] for i in industries), default=0),
            "holding_count": len(holdings),
        }

        return {
            "subdirs": subdirs,
            "summary": summary,
            "daily_nav": daily_nav,
            "holdings": holdings,
            "industries": industries,
            "rebalances": rebalances,
            "report_md": report_md,
        }

    def get_paper_csv_path(self, subdir: str = "plan1b_paper") -> Path | None:
        safe = Path(subdir).name
        p = self.signals_dir / safe / "target_weights_latest.csv"
        return p if p.exists() else None

    # --- Strategies (Declarative TOML) ---
    def list_strategies(self) -> list[dict[str, Any]]:
        if not self.strategies_dir.exists():
            return []
        items = []
        for p in sorted(self.strategies_dir.glob("*.toml")):
            raw = p.read_text(encoding="utf-8", errors="replace")
            try:
                parsed = tomllib.loads(raw)
            except Exception:
                parsed = {}
            sc = parsed.get("stock_core", {})
            ov = parsed.get("outer_overlay", {})
            items.append(
                {
                    "filename": p.name,
                    "name": parsed.get("name", p.stem),
                    "description": parsed.get("description", ""),
                    "rel_path": f"configs/strategies/{p.name}",
                    "factors": sc.get("factors", []),
                    "vetoes": sc.get("vetoes", []),
                    "top_k": sc.get("top_k"),
                    "sw1_cap": sc.get("sw1_cap"),
                    "equity_weight": ov.get("equity_weight"),
                    "updated_at": dt.datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec="seconds"),
                }
            )
        return items

    def get_strategy(self, filename: str) -> dict[str, Any]:
        safe = Path(filename).name
        if not safe.endswith(".toml"):
            safe += ".toml"
        p = self.strategies_dir / safe
        if not p.exists():
            raise FileNotFoundError(f"策略文件不存在: {safe}")
        raw = p.read_text(encoding="utf-8")
        parsed = tomllib.loads(raw)
        return {
            "filename": p.name,
            "rel_path": f"configs/strategies/{p.name}",
            "content": raw,
            "parsed": parsed,
        }

    def save_strategy(self, filename: str, content: str) -> dict[str, Any]:
        safe = Path(filename).name
        if not safe.endswith(".toml"):
            safe += ".toml"
        if any(ch in safe for ch in ("/", "\\", "..")):
            raise ValueError("非法文件名")
        # Validate TOML syntax strictly before writing
        parsed = tomllib.loads(content)
        self.strategies_dir.mkdir(parents=True, exist_ok=True)
        p = self.strategies_dir / safe
        p.write_text(content, encoding="utf-8")
        return {"filename": p.name, "rel_path": f"configs/strategies/{p.name}", "parsed": parsed}

    # --- Factors & Mining (Merging registry.db + registry.sqlite) ---
    def _read_mined_factors(self, notes: dict[str, str]) -> list[dict[str, Any]]:
        db_path = self.results_dir / "registry.db"
        if not db_path.exists():
            return []
        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute(
                """
                SELECT f.factor_id, f.name, f.expr, f.source, f.status, f.reason,
                       f.lookback, f.price_level_warning,
                       m.hypothesis, m.primary_h, m.rank_ic, m.nw_t, m.same_yr,
                       m.mono, m.max_corr, m.corr_with, m.created_at
                FROM factors f
                LEFT JOIN (
                    SELECT factor_id, hypothesis, primary_h, rank_ic, nw_t, same_yr,
                           mono, max_corr, corr_with, created_at, MAX(id)
                    FROM mining_log
                    GROUP BY factor_id
                ) m ON f.factor_id = m.factor_id
                ORDER BY
                    CASE f.status
                        WHEN 'mined_candidate' THEN 0
                        WHEN 'selected' THEN 1
                        WHEN 'ok_frozen' THEN 2
                        ELSE 3
                    END,
                    ABS(COALESCE(m.nw_t, 0)) DESC
                """
            ).fetchall()
        finally:
            conn.close()

        items = []
        for r in rows:
            fid = str(r["factor_id"])
            name = str(r["name"] or fid)
            expr = str(r["expr"] or "")
            hyp = str(r["hypothesis"] or "")
            items.append(
                {
                    "factor_id": fid,
                    "registry": "mined",
                    "name": name,
                    "zh_desc": describe_factor_zh(name, expr, hyp, notes.get(fid)),
                    "expr": expr,
                    "hypothesis": hyp,
                    "source": str(r["source"] or ""),
                    "status": str(r["status"] or ""),
                    "reason": str(r["reason"] or ""),
                    "lookback": r["lookback"],
                    "primary_h": r["primary_h"] or 5,
                    "rank_ic": _safe_float(r["rank_ic"]),
                    "nw_t": _safe_float(r["nw_t"]),
                    "same_yr": _safe_float(r["same_yr"]),
                    "mono": _safe_float(r["mono"]),
                    "max_corr": _safe_float(r["max_corr"]),
                    "corr_with": str(r["corr_with"] or ""),
                    "created_at": str(r["created_at"] or ""),
                }
            )
        return items

    def _read_audit_factors(self, notes: dict[str, str]) -> list[dict[str, Any]]:
        db_path = self.results_dir / "registry.sqlite"
        if not db_path.exists():
            return []
        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        try:
            # Load M-zone U1 H=1 and H=5 metrics only (never leak P blind-zone into default list)
            m_rows = conn.execute(
                """
                SELECT factor_id, horizon, metrics_json
                FROM metrics
                WHERE split_name = 'M' AND universe = 'U1' AND horizon IN (1, 5)
                """
            ).fetchall()
            metric_map: dict[str, dict[int, dict[str, Any]]] = {}
            for mr in m_rows:
                try:
                    metric_map.setdefault(str(mr["factor_id"]), {})[int(mr["horizon"])] = json.loads(mr["metrics_json"])
                except Exception:
                    pass

            f_rows = conn.execute(
                "SELECT factor_id, name, expr, source, status, reason, lookback, price_level_warning FROM factors"
            ).fetchall()
        finally:
            conn.close()

        items = []
        for r in f_rows:
            fid = str(r["factor_id"])
            name = str(r["name"] or fid)
            expr = str(r["expr"] or "")
            m_by_h = metric_map.get(fid, {})
            m5 = m_by_h.get(5) or m_by_h.get(1) or {}
            primary_h = 5 if 5 in m_by_h else 1
            items.append(
                {
                    "factor_id": fid,
                    "registry": "audit_219",
                    "name": name,
                    "zh_desc": describe_factor_zh(name, expr, "", notes.get(fid)),
                    "expr": expr,
                    "hypothesis": "",
                    "source": str(r["source"] or "quantaalpha_219"),
                    "status": str(r["status"] or ""),
                    "reason": str(r["reason"] or ""),
                    "lookback": r["lookback"],
                    "primary_h": primary_h,
                    "rank_ic": _safe_float(m5.get("rank_ic_mean")),
                    "nw_t": _safe_float(m5.get("rank_ic_nw_t")),
                    "same_yr": _safe_float(m5.get("same_sign_year_ratio")),
                    "mono": None,
                    "max_corr": None,
                    "corr_with": "",
                    "created_at": "",
                }
            )
        items.sort(key=lambda x: abs(x["nw_t"] or 0.0), reverse=True)
        return items

    def list_factors(
        self,
        registry_filter: str = "mined",
        status_filter: str = "all",
        query: str = "",
    ) -> dict[str, Any]:
        notes = self.jobs.get_factor_notes()
        mined = self._read_mined_factors(notes)
        audit = self._read_audit_factors(notes)

        if registry_filter == "mined":
            pool = mined
        elif registry_filter == "audit_219":
            pool = audit
        else:
            pool = mined + audit

        if status_filter == "passed":
            pool = [x for x in pool if x["status"] in ("mined_candidate", "selected", "ok_frozen", "ok")]
        elif status_filter == "rejected":
            pool = [x for x in pool if "reject" in x["status"] or x["status"] not in ("mined_candidate", "selected", "ok_frozen", "ok")]

        q = query.strip().lower()
        if q:
            pool = [
                x
                for x in pool
                if q in x["name"].lower()
                or q in x["zh_desc"].lower()
                or q in x["expr"].lower()
                or q in x["source"].lower()
            ]

        return {
            "counts": {
                "mined_total": len(mined),
                "mined_passed": sum(1 for x in mined if x["status"] in ("mined_candidate", "selected", "ok_frozen")),
                "audit_total": len(audit),
            },
            "factors": pool,
        }

    def get_mining_summary(self) -> dict[str, Any]:
        db_path = self.results_dir / "registry.db"
        if not db_path.exists():
            return {"summary": {"total": 0, "l0_pass": 0, "l1_pass": 0, "l2_pass": 0, "reasons": {}}, "recent_logs": []}

        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute("SELECT * FROM mining_log ORDER BY id DESC LIMIT 100").fetchall()
        finally:
            conn.close()

        total = len(rows)
        l0_fail = 0
        l1_fail = 0
        l2_fail = 0
        passed = 0
        reason_counts: dict[str, int] = {}

        for r in rows:
            st = str(r["status"] or "")
            rsn = str(r["reason"] or "")
            if st == "mined_candidate":
                passed += 1
            else:
                low = rsn.lower()
                if any(k in low for k in ("syntax", "compile", "lookahead", "dup", "price_level", "lookback")):
                    l0_fail += 1
                elif "corr" in low:
                    l2_fail += 1
                else:
                    l1_fail += 1
                for part in [p.strip() for p in rsn.split(";") if p.strip()]:
                    tag = part.split(":")[0].strip()
                    reason_counts[tag] = reason_counts.get(tag, 0) + 1

        l0_pass = max(total - l0_fail, 0)
        l1_pass = max(l0_pass - l1_fail, 0)
        l2_pass = passed
        return {
            "summary": {
                "total": total,
                "l0_pass": l0_pass,
                "l1_pass": l1_pass,
                "l2_pass": l2_pass,
                "reasons": dict(sorted(reason_counts.items(), key=lambda kv: -kv[1])[:8]),
            },
            "recent_logs": [dict(r) for r in rows[:20]],
        }

    # --- Reports ---
    def list_reports(self) -> list[dict[str, Any]]:
        if not self.reports_dir.exists():
            return []
        out = []
        for p in sorted(self.reports_dir.glob("*.md"), key=lambda f: f.stat().st_mtime, reverse=True):
            out.append(
                {
                    "filename": p.name,
                    "size_kb": round(p.stat().st_size / 1024.0, 1),
                    "updated_at": dt.datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec="seconds"),
                }
            )
        return out

    def get_report(self, filename: str) -> dict[str, Any]:
        safe = Path(filename).name
        p = self.reports_dir / safe
        if not p.exists() or p.suffix.lower() != ".md":
            raise FileNotFoundError(f"报告不存在: {safe}")
        return {
            "filename": p.name,
            "content": p.read_text(encoding="utf-8", errors="replace"),
            "updated_at": dt.datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec="seconds"),
        }

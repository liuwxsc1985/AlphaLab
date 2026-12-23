"""2D MAP-Elites pool (6 islands x 3 tracks x 3 horizons), UCB1 scheduler & LLM prompt builder."""
from __future__ import annotations

from collections.abc import Collection
import json
import math
import random
from dataclasses import dataclass, field
from typing import Any

from alphalab.gacha.availability import describe_availability_for_prompt, list_live_eligible_fields
from alphalab.gacha.config import (
    DIRECTION_INITIAL_WEIGHTS,
    GEN_OPS_INITIAL_WEIGHTS,
    HORIZON_BUCKETS,
    ISLANDS,
    TRACKS,
)
from alphalab.gacha.templates import ParamTemplate
from alphalab.miner import OPERATOR_GUIDE, V2_FIELDS_GUIDE, extract_json_candidates


# Deterministic high-quality seed template bank for offline/selftest/cold-start
SEED_TEMPLATES: list[ParamTemplate] = [
    ParamTemplate("TS_MEAN($mf_sm_ratio, {W1})", {"W1": [10, 20, 40]}, "flow_chip", "veto", "散户小单持续净流入接盘排雷", gen_op="cold"),
    ParamTemplate("-TS_MEAN($turnover, {W1})", {"W1": [20, 60, 120]}, "pv_micro", "alpha", "中长期低换手筹码稳定因子", gen_op="cold"),
    ParamTemplate("TS_MEAN($mf_big_ratio - $mf_sm_ratio, {W1})", {"W1": [10, 20, 60]}, "flow_chip", "alpha", "主力与散户资金流分歧", gen_op="cold"),
    ParamTemplate("RANK($ep_ttm) + RANK($dv_ttm)", {}, "val_div", "alpha", "盈利收益率与股息率双价值复合", gen_op="cold"),
    ParamTemplate("TS_STD($return, {W1}) / (ABS(TS_MEAN($return, {W1})) + 0.005)", {"W1": [20, 60, 120]}, "pv_micro", "veto", "高波动低效率噪音股排雷", gen_op="cold"),
    ParamTemplate("DELTA($roe_dt, {W1})", {"W1": [60, 120, 250]}, "pit_fin", "alpha", "PIT扣非ROE边际改善加速度", gen_op="cold"),
    ParamTemplate("$accruals", {}, "pit_fin", "veto", "高应计利润盈利质量排雷", gen_op="cold"),
    ParamTemplate("TS_MEAN($mg_rz_net_ratio, {W1})", {"W1": [10, 20, 60]}, "mgn_crowd", "veto", "滞后1日融资净买入过热拥挤排雷", gen_op="cold"),
    ParamTemplate("-TS_STD($amount, {W1}) / (TS_MEAN($amount, {W1}) + 1e-6)", {"W1": [20, 60, 120]}, "pv_micro", "regime", "成交额稳定性在震荡市防御增强", gen_op="cold"),
    ParamTemplate("$close / TS_MAX($close, {W1})", {"W1": [120, 180, 250]}, "pv_micro", "alpha", "年度高点距离比低强度趋势确认", gen_op="cold"),
]


class MAPElitesPool:
    """2D diversity elite archive: islands x tracks x horizon buckets (Top-K per cell)."""

    def __init__(
        self,
        max_per_cell: int = 3,
        *,
        islands: tuple[str, ...] = ISLANDS,
        tracks: tuple[str, ...] = TRACKS,
        horizon_buckets: tuple[str, ...] = HORIZON_BUCKETS,
    ):
        self.max_per_cell = max_per_cell
        self.islands = tuple(islands)
        self.tracks = tuple(tracks)
        self.horizon_buckets = tuple(horizon_buckets)
        self.cells: dict[tuple[str, str, str], list[dict[str, Any]]] = {}

    def try_insert(self, entry: dict[str, Any]) -> bool:
        key = (entry["island"], entry["track"], entry["horizon_bucket"])
        bucket = self.cells.setdefault(key, [])
        # Replace if same expression_hash already exists
        bucket = [x for x in bucket if x["expression_hash"] != entry["expression_hash"]]
        bucket.append(entry)
        bucket.sort(key=lambda x: float(x["score"]), reverse=True)
        kept = bucket[: self.max_per_cell]
        self.cells[key] = kept
        return any(x["trial_id"] == entry["trial_id"] for x in kept)

    def all_elites(self) -> list[dict[str, Any]]:
        out = []
        for items in self.cells.values():
            out.extend(items)
        out.sort(key=lambda x: float(x["score"]), reverse=True)
        return out

    def coverage_summary(self) -> dict[str, Any]:
        total_cells = max(1, len(self.islands) * len(self.tracks) * len(self.horizon_buckets))
        filled = sum(1 for v in self.cells.values() if v)
        return {"filled_cells": filled, "total_cells": total_cells, "coverage_pct": round(filled / total_cells, 4)}

    def to_db_rows(self) -> list[dict[str, Any]]:
        rows = []
        for (isl, trk, hb), items in self.cells.items():
            for slot_idx, it in enumerate(items):
                rows.append({
                    "cell_key": f"{isl}|{trk}|{hb}|{slot_idx}",
                    "island": isl,
                    "track": trk,
                    "horizon_bucket": hb,
                    "slot_idx": slot_idx,
                    "trial_id": it["trial_id"],
                    "expression_hash": it["expression_hash"],
                    "score": float(it["score"]),
                    "behavior": it.get("behavior", {}),
                })
        return rows


class UCB1Scheduler:
    """Dynamic budget allocator across 6 islands with warmup & >=10% exploration floor."""

    def __init__(self, islands: tuple[str, ...] = ISLANDS, warmup_rounds: int = 6, min_floor: float = 0.10):
        self.islands = list(islands)
        self.warmup_rounds = warmup_rounds
        self.min_floor = min_floor
        self.pulls: dict[str, int] = {i: 0 for i in self.islands}
        self.rewards: dict[str, float] = {i: 0.0 for i in self.islands}
        self.round_idx: int = 0

    def record(self, island: str, reward: float) -> None:
        if island in self.pulls:
            self.pulls[island] += 1
            self.rewards[island] += float(reward)

    def next_weights(self) -> dict[str, float]:
        self.round_idx += 1
        n = len(self.islands)
        if self.round_idx <= self.warmup_rounds:
            return {i: 1.0 / n for i in self.islands}
        tot_pulls = max(1, sum(self.pulls.values()))
        scores = {}
        for i in self.islands:
            p = max(1, self.pulls[i])
            scores[i] = (self.rewards[i] / p) + math.sqrt(2.0 * math.log(tot_pulls + 1.0) / p)
        s_sum = sum(scores.values()) or 1.0
        rem = max(0.0, 1.0 - self.min_floor * n)
        return {i: self.min_floor + rem * (scores[i] / s_sum) for i in self.islands}

    def sample_island(self, rng: random.Random) -> str:
        w = self.next_weights()
        keys = list(w.keys())
        probs = [w[k] for k in keys]
        return rng.choices(keys, weights=probs, k=1)[0]

    def sample_gen_op(self, rng: random.Random, *, ablation_arm: str | None = None) -> str:
        if ablation_arm in ("cold", "mutate", "cross", "repair"):
            return ablation_arm
        keys = list(GEN_OPS_INITIAL_WEIGHTS.keys())
        probs = [GEN_OPS_INITIAL_WEIGHTS[k] for k in keys]
        return rng.choices(keys, weights=probs, k=1)[0]


def build_gacha_prompt(
    *,
    island: str,
    track: str,
    gen_op: str,
    batch_size: int,
    elites: list[dict[str, Any]],
    recent_failures: list[dict[str, Any]],
    defect_task: dict[str, Any] | None = None,
    include_v2: bool = True,
) -> str:
    """Build structured LLM prompt requesting parameterized templates (with {W1}/{W2} placeholders)."""
    v2_block = V2_FIELDS_GUIDE if include_v2 else ""
    op_guide = OPERATOR_GUIDE.format(v2_fields_block=v2_block, max_lookback=250, primary_h=20)
    avail_guide = describe_availability_for_prompt(include_v2=include_v2)

    elite_lines = [f"- [{e['island']}/{e['track']}] score={e['score']:.3f} expr=`{e['expr']}`" for e in elites[:6]]
    fail_lines = [f"- [{f.get('status')}] `{f.get('expr', '')}` ({f.get('reason', '')})" for f in recent_failures[:6]]
    defect_block = f"\nTarget Strategy Defect Task:\n{json.dumps(defect_task, ensure_ascii=False)}\n" if defect_task else ""

    return (
        f"You are an A-share quantitative factor architect for AlphaLab Gacha V2.\n"
        f"Generate {batch_size} PARAMETERIZED factor templates for:\n"
        f"  - Island: {island}\n  - Target Track: {track} (alpha=20d low-turnover ranking, veto=tail landmine filter, regime=causal market-state overlay)\n"
        f"  - Generation Operator: {gen_op}\n"
        f"{defect_block}\n"
        f"{avail_guide}\n\n"
        f"{op_guide}\n"
        f"Current Elites (mutate/crossover inspiration):\n" + ("\n".join(elite_lines) or "- (none yet)") + "\n\n"
        f"Recent Failures (avoid repeating these traps):\n" + ("\n".join(fail_lines) or "- (none yet)") + "\n\n"
        f"Output STRICT JSON array of {batch_size} objects with keys:\n"
        f'  {{"template_expr": "... using {{W1}} or {{W2}} integer window placeholders ...", '
        f'"param_grid": {{"W1": [10, 20, 60]}}, "island": "{island}", "track": "{track}", "hypothesis": "concise economic rationale"}}\n'
    )


def parse_llm_templates(
    raw_text: str,
    default_island: str,
    default_track: str,
    gen_op: str,
    *,
    valid_islands: Collection[str] = ISLANDS,
    valid_tracks: Collection[str] = TRACKS,
) -> list[ParamTemplate]:
    """Parse LLM JSON output into ParamTemplate objects (preserving template_expr & param_grid)."""
    import re

    text = (raw_text or "").strip()
    if not text:
        return []
    fenced = re.findall(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
    blobs = list(fenced) + [text]
    parsed: Any = None
    for blob in blobs:
        blob = blob.strip()
        try:
            parsed = json.loads(blob)
            break
        except Exception:
            pass
        for open_ch, close_ch in (("[", "]"), ("{", "}")):
            i0 = blob.find(open_ch)
            i1 = blob.rfind(close_ch)
            if i0 != -1 and i1 > i0:
                try:
                    parsed = json.loads(blob[i0 : i1 + 1])
                    break
                except Exception:
                    continue
        if parsed is not None:
            break

    if isinstance(parsed, dict):
        for key in ("templates", "candidates", "factors"):
            if key in parsed and isinstance(parsed[key], list):
                parsed = parsed[key]
                break
        else:
            if any(k in parsed for k in ("template_expr", "expr", "expression")):
                parsed = [parsed]
    if not isinstance(parsed, list):
        return []

    out: list[ParamTemplate] = []
    for c in parsed:
        if not isinstance(c, dict):
            continue
        texpr = str(c.get("template_expr") or c.get("expr") or c.get("expression") or "").strip()
        if not texpr:
            continue
        pgrid = c.get("param_grid") if isinstance(c.get("param_grid"), dict) else {}
        clean_grid: dict[str, list[int]] = {}
        for k, v in pgrid.items():
            if isinstance(v, list):
                vals = [int(x) for x in v if isinstance(x, (int, float)) and 1 <= int(x) <= 250]
                if vals:
                    clean_grid[str(k)] = vals
        isl = str(c.get("island") or default_island)
        if isl not in valid_islands:
            isl = default_island
        trk = str(c.get("track") or default_track)
        if trk not in valid_tracks:
            trk = default_track
        out.append(
            ParamTemplate(
                template_expr=texpr,
                param_grid=clean_grid,
                island=isl,
                track=trk,
                hypothesis=str(c.get("hypothesis") or c.get("rationale") or "")[:300],
                gen_op=gen_op,
            )
        )
    return out

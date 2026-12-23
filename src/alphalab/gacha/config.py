"""Gacha V2 global configuration, data splits, standard status codes, and telemetry."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class TrialStatus(str, Enum):
    DUPLICATE = "DUPLICATE"
    INVALID_EXPRESSION = "INVALID_EXPRESSION"
    PIT_VIOLATION = "PIT_VIOLATION"
    LOW_COVERAGE = "LOW_COVERAGE"
    WEAK_ALPHA = "WEAK_ALPHA"
    WEAK_VETO = "WEAK_VETO"
    UNSTABLE_PARAMETERS = "UNSTABLE_PARAMETERS"
    REDUNDANT_SIGNAL = "REDUNDANT_SIGNAL"
    NEGATIVE_INCREMENT = "NEGATIVE_INCREMENT"
    EXCESSIVE_COST = "EXCESSIVE_COST"
    EXECUTION_INELIGIBLE = "EXECUTION_INELIGIBLE"
    ELITE = "ELITE"
    FROZEN = "FROZEN"


class ProvenanceState(str, Enum):
    DEVELOPMENT = "DEVELOPMENT"
    DEVELOPMENT_RESTRICTED = "DEVELOPMENT_RESTRICTED"
    EXPOSED = "EXPOSED"
    VIRGIN = "VIRGIN"


@dataclass(frozen=True)
class SplitSpec:
    name: str
    start: str
    end: str | None
    role: str
    provenance: ProvenanceState
    allow_llm_feedback: bool


GACHA_SPLITS: dict[str, SplitSpec] = {
    "DEV_SEARCH": SplitSpec(
        name="DEV_SEARCH",
        start="2016-01-01",
        end="2020-12-31",
        role="因子发现、参数高原、缺陷归因、岛屿进化",
        provenance=ProvenanceState.DEVELOPMENT,
        allow_llm_feedback=True,
    ),
    "DEV_CONFIRM": SplitSpec(
        name="DEV_CONFIRM",
        start="2021-01-01",
        end="2022-12-31",
        role="内部前瞻确认、组合前向增量与消融",
        provenance=ProvenanceState.DEVELOPMENT_RESTRICTED,
        allow_llm_feedback=False,
    ),
    "HIST_REGIME_P": SplitSpec(
        name="HIST_REGIME_P",
        start="2010-01-01",
        end="2015-12-31",
        role="跨市场体制复核（熊市震荡 + 股灾）",
        provenance=ProvenanceState.EXPOSED,
        allow_llm_feedback=False,
    ),
    "HIST_OOS_23_26": SplitSpec(
        name="HIST_OOS_23_26",
        start="2023-01-01",
        end="2026-12-04",
        role="历史样本外复核（账本显式记入前130轮污染）",
        provenance=ProvenanceState.EXPOSED,
        allow_llm_feedback=False,
    ),
    "LIVE_FORWARD": SplitSpec(
        name="LIVE_FORWARD",
        start="2026-12-05",
        end=None,
        role="唯一真正处女前瞻验证",
        provenance=ProvenanceState.VIRGIN,
        allow_llm_feedback=False,
    ),
}

ISLANDS: tuple[str, ...] = ("val_div", "pit_fin", "pv_micro", "flow_chip", "mgn_crowd", "veto_mine")
TRACKS: tuple[str, ...] = ("alpha", "veto", "regime")
HORIZON_BUCKETS: tuple[str, ...] = ("short", "mid", "long")
DIAG_HORIZONS: tuple[int, ...] = (1, 5, 10, 20, 60)
PRIMARY_HORIZON: int = 20

GEN_OPS_INITIAL_WEIGHTS: dict[str, float] = {
    "cold": 0.30,
    "mutate": 0.30,
    "cross": 0.20,
    "repair": 0.10,
    "placebo": 0.10,
}

DIRECTION_INITIAL_WEIGHTS: dict[str, float] = {
    "veto_tail": 0.30,
    "low_to_alpha": 0.20,
    "defect_fix": 0.20,
    "regime_cond": 0.10,
    "fresh_explore": 0.10,
    "placebo": 0.10,
}


@dataclass
class GachaConfig:
    primary_horizon: int = PRIMARY_HORIZON
    diag_horizons: tuple[int, ...] = DIAG_HORIZONS
    dev_load_start_year: int = 2015
    dev_load_end_year: int = 2022
    min_coverage: float = 0.70
    max_lookback: int = 250
    cache_max_gb: float = 1.5
    signal_redundant_rho: float = 0.95
    l1_alpha_min_abs_t: float = 2.0
    l1_alpha_min_same_yr: float = 0.60
    l1_veto_min_avoided_loss: float = 0.001
    l1_veto_min_nw_t: float = 1.5
    l1_regime_min_abs_t: float = 1.8
    plateau_min_score: float = 0.50
    by_fdr_q: float = 0.05
    dsr_min: float = 0.90
    bootstrap_block_len: int = 20
    bootstrap_n_boot: int = 500
    placebo_ratio: float = 0.10
    placebo_max_l2_rate: float = 0.02
    placebo_breaker_min_samples: int = 20
    placebo_breaker_cooldown: int = 20
    placebo_breaker_step_mult: float = 1.15
    placebo_breaker_max_mult: float = 1.75
    stress_slippages_bps: tuple[float, ...] = (5.0, 10.0, 20.0, 30.0)
    baseline_name: str = "R28"
    elites_per_cell: int = 3
    ucb_warmup_rounds: int = 6
    ucb_min_island_floor: float = 0.10
    allow_research_only_fields: bool = False
    include_v2: bool = True
    workers: int = 4

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TelemetryStats:
    l0_candidates: int = 0
    l0_seconds: float = 0.0
    l1_candidates: int = 0
    l1_seconds: float = 0.0
    l2_candidates: int = 0
    l2_seconds: float = 0.0
    llm_templates: int = 0
    llm_seconds: float = 0.0
    valid_factors: int = 0
    llm_cost_usd: float = 0.0
    peak_rss_gb: float = 0.0
    cse_cache_hits: int = 0
    cse_cache_misses: int = 0

    @property
    def l0_cand_per_s(self) -> float:
        return self.l0_candidates / self.l0_seconds if self.l0_seconds > 1e-6 else 0.0

    @property
    def l1_cand_per_s(self) -> float:
        return self.l1_candidates / self.l1_seconds if self.l1_seconds > 1e-6 else 0.0

    @property
    def l2_cand_per_hr(self) -> float:
        return (self.l2_candidates / self.l2_seconds) * 3600.0 if self.l2_seconds > 1e-6 else 0.0

    @property
    def llm_tpl_per_min(self) -> float:
        return (self.llm_templates / self.llm_seconds) * 60.0 if self.llm_seconds > 1e-6 else 0.0

    @property
    def cse_cache_hit_rate(self) -> float:
        tot = self.cse_cache_hits + self.cse_cache_misses
        return self.cse_cache_hits / tot if tot > 0 else 0.0

    @property
    def cost_per_valid_factor(self) -> float:
        return self.llm_cost_usd / self.valid_factors if self.valid_factors > 0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.update({
            "l0_cand_per_s": round(self.l0_cand_per_s, 2),
            "l1_cand_per_s": round(self.l1_cand_per_s, 2),
            "l2_cand_per_hr": round(self.l2_cand_per_hr, 2),
            "llm_tpl_per_min": round(self.llm_tpl_per_min, 2),
            "cse_cache_hit_rate": round(self.cse_cache_hit_rate, 4),
            "cost_per_valid_factor": round(self.cost_per_valid_factor, 6),
        })
        return d

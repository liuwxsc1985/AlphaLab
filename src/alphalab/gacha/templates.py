"""Parameterized template grid expansion (1D/2D topology) & 4-type Placebo Control factory."""
from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np


_PLACEHOLDER_RE = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")

DEFAULT_PARAM_GRIDS: dict[str, list[int]] = {
    "W": [5, 10, 20, 60, 120],
    "W1": [5, 10, 20, 60],
    "W2": [20, 60, 120, 250],
    "WS": [5, 10, 20],
    "WM": [20, 60, 120],
    "WL": [60, 120, 250],
}


@dataclass
class ParamTemplate:
    template_expr: str
    param_grid: dict[str, list[int]] = field(default_factory=dict)
    island: str = "pv_micro"
    track: str = "alpha"
    hypothesis: str = ""
    parent_hash: str = ""
    gen_op: str = "cold"


@dataclass
class ExpandedCandidate:
    expr: str
    params: dict[str, int]
    grid_coord: tuple[int, ...]
    grid_shape: tuple[int, ...]
    template_expr: str
    island: str
    track: str
    hypothesis: str = ""
    parent_hash: str = ""
    gen_op: str = "cold"
    is_placebo: bool = False
    placebo_kind: str = ""


def infer_horizon_bucket(lookback: int) -> str:
    if lookback <= 20:
        return "short"
    if lookback <= 80:
        return "mid"
    return "long"


def expand_template_grid(tpl: ParamTemplate, max_candidates: int = 25) -> list[ExpandedCandidate]:
    """Expand {W1}/{W2} placeholders into concrete expressions while preserving 1D/2D grid coordinates."""
    placeholders = list(dict.fromkeys(_PLACEHOLDER_RE.findall(tpl.template_expr)))
    if not placeholders:
        return [
            ExpandedCandidate(
                expr=tpl.template_expr.strip(),
                params={},
                grid_coord=(0,),
                grid_shape=(1,),
                template_expr=tpl.template_expr.strip(),
                island=tpl.island,
                track=tpl.track,
                hypothesis=tpl.hypothesis,
                parent_hash=tpl.parent_hash,
                gen_op=tpl.gen_op,
            )
        ]

    # Limit to at most 2 active grid axes to keep 1D/2D neighborhood topology clean
    axes_vals: list[list[int]] = []
    for ph in placeholders:
        vals = tpl.param_grid.get(ph) or DEFAULT_PARAM_GRIDS.get(ph.upper(), [10, 20, 60])
        clean_vals = sorted({max(1, min(250, int(v))) for v in vals})
        if not clean_vals:
            clean_vals = [20]
        axes_vals.append(clean_vals)

    # Cap Cartesian product gracefully while preserving contiguous ordering
    while int(np.prod([len(a) for a in axes_vals])) > max_candidates:
        longest = max(range(len(axes_vals)), key=lambda i: len(axes_vals[i]))
        if len(axes_vals[longest]) <= 1:
            break
        axes_vals[longest] = axes_vals[longest][::2] if len(axes_vals[longest]) > 3 else axes_vals[longest][:-1]

    grid_shape = tuple(len(a) for a in axes_vals)
    out: list[ExpandedCandidate] = []
    for coord in itertools.product(*(range(n) for n in grid_shape)):
        params = {ph: axes_vals[i][coord[i]] for i, ph in enumerate(placeholders)}
        expr = tpl.template_expr
        for ph, val in params.items():
            expr = expr.replace(f"{{{ph}}}", str(val))
        out.append(
            ExpandedCandidate(
                expr=expr.strip(),
                params=params,
                grid_coord=coord,
                grid_shape=grid_shape,
                template_expr=tpl.template_expr.strip(),
                island=tpl.island,
                track=tpl.track,
                hypothesis=tpl.hypothesis,
                parent_hash=tpl.parent_hash,
                gen_op=tpl.gen_op,
            )
        )
    return out


class PlaceboFactory:
    """Four-type placebo control generator for false-positive circuit breaking."""

    @staticmethod
    def make_time_block_shift(
        signal: np.ndarray,
        block_len: int = 20,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        rng = rng or np.random.default_rng()
        T = signal.shape[0]
        if T <= block_len * 2:
            shift = int(rng.integers(1, max(2, T)))
            return np.roll(signal, shift, axis=0).astype(np.float32)
        n_blocks = (T + block_len - 1) // block_len
        blocks = [signal[i * block_len : min((i + 1) * block_len, T)] for i in range(n_blocks)]
        perm = rng.permutation(n_blocks)
        return np.concatenate([blocks[i] for i in perm], axis=0).astype(np.float32)

    @staticmethod
    def make_industry_shuffle(
        signal: np.ndarray,
        industries: np.ndarray,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        rng = rng or np.random.default_rng()
        out = signal.copy().astype(np.float32)
        uniq = np.unique(industries)
        ind_groups = [np.where(industries == u)[0] for u in uniq]
        for grp in ind_groups:
            if len(grp) < 2:
                continue
            perm = rng.permutation(grp)
            out[:, grp] = signal[:, perm]
        return out

    @staticmethod
    def make_ar1_synthetic(
        shape: tuple[int, int],
        rho: float = 0.92,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        rng = rng or np.random.default_rng()
        T, N = shape
        eps = rng.standard_normal((T, N), dtype=np.float32)
        scale = np.float32(np.sqrt(max(1e-6, 1.0 - rho * rho)))
        out = np.empty((T, N), dtype=np.float32)
        out[0] = eps[0]
        r32 = np.float32(rho)
        for t in range(1, T):
            out[t] = r32 * out[t - 1] + scale * eps[t]
        return out

    @staticmethod
    def make_pure_noise_signal(
        kind: str,
        ref_score: np.ndarray,
        pool_mask: np.ndarray,
        ind_codes: np.ndarray,
        s_idx: int,
        e_idx: int,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Synthesize a pure-noise (T, N) float32 signal matrix with realistic universe coverage."""
        rng = rng or np.random.default_rng()
        T, N = ref_score.shape
        if kind == "pure_noise_ar1":
            raw = PlaceboFactory.make_ar1_synthetic((T, N), rho=0.92, rng=rng)
            return np.where(pool_mask, raw, np.nan).astype(np.float32)

        # Permute 20d time blocks strictly within [s_idx, e_idx) to preserve coverage while breaking time alignment
        out = np.full((T, N), np.nan, dtype=np.float32)
        seg = ref_score[s_idx:e_idx]
        if seg.shape[0] > 0:
            shifted = PlaceboFactory.make_time_block_shift(seg, block_len=20, rng=rng)
            if kind == "pure_noise_ind_shuffle":
                shifted = PlaceboFactory.make_industry_shuffle(shifted, ind_codes, rng=rng)
            # Fill any missing entries inside active pool with cross-sectional noise so coverage matches real factors
            seg_pool = pool_mask[s_idx:e_idx]
            need_fill = seg_pool & (~np.isfinite(shifted))
            if np.any(need_fill):
                shifted = shifted.copy()
                shifted[need_fill] = rng.standard_normal(int(need_fill.sum()), dtype=np.float32)
            out[s_idx:e_idx] = np.where(seg_pool, shifted, np.nan).astype(np.float32)
        return out

    @staticmethod
    def make_random_ast_expr(
        fields: list[str],
        rng: np.random.Generator | None = None,
    ) -> str:
        rng = rng or np.random.default_rng()
        safe_fields = [f for f in fields if f not in ("$open", "$high", "$low", "$close", "$vwap", "$hk_ratio")]
        if len(safe_fields) < 2:
            safe_fields = ["$return", "$turnover", "$ep_ttm", "$bp"]
        f1, f2 = rng.choice(safe_fields, size=2, replace=False)
        w1 = int(rng.choice([5, 10, 20, 40, 60]))
        w2 = int(rng.choice([10, 20, 60, 120]))
        op_choice = int(rng.integers(0, 4))
        if op_choice == 0:
            return f"RANK(TS_MEAN({f1}, {w1})) - RANK(TS_STD({f2}, {w2}))"
        if op_choice == 1:
            return f"TS_ZSCORE({f1}, {w1}) * SIGN(DELTA({f2}, {w2}))"
        if op_choice == 2:
            return f"TS_CORR({f1}, {f2}, {w1})"
        return f"RANK(TS_MEAN({f1}, {w1}) / (TS_STD({f1}, {w2}) + 1e-6))"

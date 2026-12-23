"""Lightweight automated factor mining loop (V1).

Supports two complementary generation workflows sharing the exact same
L0/L1/L2 anti-leakage evaluation gates and SQLite registry:
  1. Autonomous loop via local OpenCode Go CLI (`--backend opencode`, default
     model `opencode-go/hy4-flash`) or any OpenAI-compatible HTTP endpoint
     (`--backend openai`).
  2. Collaborative / agent-driven mode (`mine-context` + `mine-eval`) so an
     interactive assistant (e.g. Gemini) can inspect the compact mining brief,
     propose structured hypotheses + expressions, and evaluate them in batches.
"""

from __future__ import annotations

import concurrent.futures as cf
import datetime as dt
import gc
import hashlib
import json
import math
import os
import re
import subprocess
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import bottleneck as bn
import numpy as np

from alphalab.config import REPO_ROOT, check_memory_guard, configure_runtime_env, load_research_config
from alphalab.data import MarketPanel, attach_v2_fields, build_universe_mask, load_market_panel, make_forward_labels
from alphalab.evaluate import daily_ic_series, daily_quantile_returns, quantile_monotonicity, summarize_ic
from alphalab.expr import ALLOWED_FIELDS, ExprError, compile_expr, evaluate_expr
from alphalab.registry import Registry, get_git_sha
from alphalab.split import purge_mask_for_boundary, resolve_slice


V2_FIELDS_GUIDE = """\
V2 Fundamental / Valuation / Moneyflow / Margin / Northbound fields (all strictly PIT / scale-free):
  Valuation & Turnover: $ep_ttm, $bp, $sp_ttm, $dv_ttm, $turnover, $volume_ratio, $circ_mv
  PIT Financials (ann_date < trade_date): $roe_dt, $roa, $ocf_to_debt, $ocf_to_shortdebt, $debt_to_assets, $gpm, $profit_yoy, $ocf_to_mv, $accruals, $goodwill_ratio
  Moneyflow / Margin / Northbound: $mf_big_ratio, $mf_elg_ratio, $mf_sm_ratio, $mg_rz_ratio, $mg_rz_net_ratio, $hk_ratio
"""

OPERATOR_GUIDE = """\
Allowed fields (price/volume):
  $open, $high, $low, $close, $vwap, $volume, $amount, $return
{v2_fields_block}
Allowed operators (case-sensitive UPPERCASE):
  Cross-sectional (CS): RANK(x), ZSCORE(x), MEAN(x), STD(x), MEDIAN(x), SCALE(x)
  Elementwise: ABS(x), SIGN(x), LOG(x), SQRT(x), EXP(x), INV(x), POW(x, p), FLOOR(x), MAX(a, b), MIN(a, b), WHERE(cond, a, b)
  Time-series (TS, window d is positive int):
    DELAY(x, d), DELTA(x, d), TS_PCTCHANGE(x, d),
    TS_MEAN(x, d), TS_SUM(x, d), TS_STD(x, d), TS_VAR(x, d),
    TS_MAX(x, d), TS_MIN(x, d), TS_MEDIAN(x, d), TS_ZSCORE(x, d), TS_RANK(x, d),
    TS_SKEW(x, d), TS_KURT(x, d), TS_ARGMAX(x, d), TS_ARGMIN(x, d),
    HIGHDAY(x, d), LOWDAY(x, d), COUNT(cond, d), SUMIF(x, d, cond),
    SMA(x, d), EMA(x, d), WMA(x, d), DECAYLINEAR(x, d),
    TS_CORR(x, y, d), TS_COVARIANCE(x, y, d), REGBETA(y, x, d), REGRESI(y, x, d)
  Arithmetic & comparison: +, -, *, /, <, <=, >, >=, ==, !=, &&, ||, !, cond ? a : b

Hard constraints:
  - NO raw price levels directly inside CS ops (e.g., avoid RANK($close)); use ratios, returns, or TS_ZSCORE/TS_RANK first.
  - All rolling windows must be positive integers; total lookback <= {max_lookback}.
  - Prefer economically interpretable, low-turnover alpha expressions suited for H={primary_h} trading-day horizon.
"""


@dataclass
class MineConfig:
    split_name: str = "T_search"
    start_date: str = "2016-01-01"
    end_date: str = "2024-01-01"
    primary_horizon: int = 5
    aux_horizons: tuple[int, ...] = (1, 20)
    universe_mode: str = "U1"
    min_coverage: float = 0.75
    min_nwt: float = 2.5
    min_same_year: float = 0.60
    min_mono: float = 0.50
    max_corr: float = 0.70
    max_lookback: int = 250
    allow_price_level: bool = False
    corr_stride: int = 5
    include_v2: bool = False
    extra_horizons: tuple[int, ...] = field(init=False)

    def __post_init__(self) -> None:
        hs = []
        for h in (self.primary_horizon, *self.aux_horizons):
            if int(h) not in hs:
                hs.append(int(h))
        self.extra_horizons = tuple(hs)


def canonical_expr(expr: str) -> str:
    return re.sub(r"\s+", "", expr.strip())


def canonical_expr_id(expr: str) -> str:
    digest = hashlib.sha1(canonical_expr(expr).encode("utf-8")).hexdigest()[:10]
    return f"m_{digest}"


def _clean_float(v: Any) -> float | None:
    try:
        fv = float(v)
        return fv if math.isfinite(fv) else None
    except Exception:
        return None


def _fmt_num(v: Any, digits: int = 4, pct: bool = False) -> str:
    fv = _clean_float(v)
    if fv is None:
        return "—"
    return f"{fv * 100:.{digits}f}%" if pct else f"{fv:.{digits}f}"


def extract_json_candidates(raw_text: str) -> list[dict[str, str]]:
    """Extract a list of candidate dicts ({name, hypothesis, expr}) from LLM output."""
    text = raw_text.strip()
    if not text:
        return []

    # Strip ```json ... ``` or ``` ... ``` fences if present
    fenced = re.findall(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
    blobs = list(fenced) + [text]

    parsed: Any = None
    for blob in blobs:
        blob = blob.strip()
        # Try direct JSON parse first
        try:
            parsed = json.loads(blob)
            break
        except Exception:
            pass
        # Fallback: locate outermost [...] or {...}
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
        if "candidates" in parsed and isinstance(parsed["candidates"], list):
            parsed = parsed["candidates"]
        elif "factors" in parsed and isinstance(parsed["factors"], list):
            parsed = parsed["factors"]
        elif "expr" in parsed:
            parsed = [parsed]

    if not isinstance(parsed, list):
        return []

    out: list[dict[str, str]] = []
    for idx, item in enumerate(parsed):
        if not isinstance(item, dict):
            continue
        expr = str(item.get("expr") or item.get("expression") or "").strip()
        if not expr:
            continue
        name = str(item.get("name") or f"cand_{idx + 1}").strip()[:64]
        hyp = str(item.get("hypothesis") or item.get("rationale") or "").strip()[:300]
        out.append({"name": name, "hypothesis": hyp, "expr": expr})
    return out


def build_mining_context(
    reg: Registry,
    mine_cfg: MineConfig,
    *,
    batch_size: int = 6,
    focus: str = "",
    max_accepted: int = 15,
    max_rejected: int = 15,
) -> str:
    """Build a compact, high-signal prompt / brief for OpenCode Go or Gemini."""
    accepted = reg.get_accepted_mined_factors(limit=max_accepted)
    rejected = reg.get_recent_mining_log(limit=max_rejected, status="mined_rejected")

    lines = [
        "You are an A-share quantitative alpha researcher generating candidate factor expressions for AlphaLab.",
        f"Search split: {mine_cfg.split_name} ({mine_cfg.start_date}..{mine_cfg.end_date}) | Universe: {mine_cfg.universe_mode} | Primary horizon: H={mine_cfg.primary_horizon}d",
        f"Gates: coverage>={mine_cfg.min_coverage:.0%}, |NW-t|>={mine_cfg.min_nwt:.2f}, same-sign years>={mine_cfg.min_same_year:.0%}, |monotonicity|>={mine_cfg.min_mono:.2f}, max |corr|<{mine_cfg.max_corr:.2f}.",
        "",
        OPERATOR_GUIDE.format(
            max_lookback=mine_cfg.max_lookback,
            primary_h=mine_cfg.primary_horizon,
            v2_fields_block=V2_FIELDS_GUIDE if mine_cfg.include_v2 else "",
        ).rstrip(),
        "",
    ]

    if focus.strip():
        lines.extend([f"Research focus for this round: {focus.strip()}", ""])

    lines.append(f"## Already Accepted Factors ({len(accepted)} shown; avoid high correlation with these)")
    if accepted:
        for r in accepted:
            lines.append(
                f"- `{r['factor_id']}` {r.get('name', '')}: `{r['expr']}` "
                f"(H={r.get('primary_h') or mine_cfg.primary_horizon} RankIC={_fmt_num(r.get('rank_ic'))}, "
                f"NW-t={_fmt_num(r.get('nw_t'), 2)}, mono={_fmt_num(r.get('mono'), 2)})"
            )
    else:
        lines.append("- (none yet — propose diverse orthogonal archetypes: momentum/reversal, volume-price divergence, liquidity shock, intraday range/skew, volatility structure)")

    lines.extend(["", f"## Recent Rejected Attempts ({len(rejected)} shown; learn from these failure reasons)"])
    if rejected:
        for r in rejected:
            lines.append(
                f"- `{r.get('name', '')}`: `{r['expr']}` -> REJECTED ({r.get('reason', '')}; "
                f"NW-t={_fmt_num(r.get('nw_t'), 2)}, corr={_fmt_num(r.get('max_corr'), 2)})"
            )
    else:
        lines.append("- (none yet)")

    lines.extend(
        [
            "",
            f"## Output Requirement",
            f"Propose EXACTLY {batch_size} diverse, economically grounded candidate factors that are orthogonal to existing accepted factors.",
            "Output ONLY a valid JSON array (no prose before or after), where each item has keys:",
            '  {"name": "short_snake_name", "hypothesis": "concise economic rationale", "expr": "VALID_ALPHALAB_EXPR"}',
        ]
    )
    return "\n".join(lines)


DEFAULT_OPENCODE_MODEL = os.environ.get("ALPHALAB_OPENCODE_MODEL", "opencode-go/ds41f-1214")
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def generate_via_opencode(
    prompt: str,
    *,
    model: str = DEFAULT_OPENCODE_MODEL,
    timeout_s: int = 180,
    opencode_bin: str = "opencode",
) -> tuple[list[dict[str, str]], str]:
    """Invoke local OpenCode CLI via --file temp prompt (Windows-safe, avoids CLI length/escaping limits)."""
    import tempfile

    with tempfile.TemporaryDirectory(prefix="alphalab_oc_") as td:
        prompt_path = Path(td) / "mining_prompt.txt"
        prompt_path.write_text(prompt, encoding="utf-8")
        short_msg = (
            "Read the attached mining_prompt.txt carefully and follow all constraints. "
            "Output ONLY a valid JSON array of candidate factor objects (no markdown prose)."
        )
        cmd = [opencode_bin, "run", "-m", model, "--archived", "--file", str(prompt_path), short_msg]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
        )
    raw = _ANSI_ESCAPE_RE.sub("", (proc.stdout or "")).strip()
    if proc.returncode != 0 and not raw:
        err = _ANSI_ESCAPE_RE.sub("", (proc.stderr or "")).strip()
        raise RuntimeError(f"opencode run failed (exit={proc.returncode}): {err[:400]}")
    return extract_json_candidates(raw), raw


def generate_via_openai(
    prompt: str,
    *,
    base_url: str,
    api_key: str,
    model: str,
    timeout_s: int = 120,
) -> tuple[list[dict[str, str]], str]:
    """Invoke any OpenAI-compatible /chat/completions endpoint using stdlib urllib."""
    url = base_url.rstrip("/") + "/chat/completions"
    payload = json.dumps(
        {
            "model": model,
            "temperature": 0.7,
            "messages": [
                {"role": "system", "content": "You output only valid JSON arrays of AlphaLab factor expressions."},
                {"role": "user", "content": prompt},
            ],
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    raw = data["choices"][0]["message"]["content"]
    return extract_json_candidates(raw), raw


def load_candidates_file(path: Path) -> list[dict[str, str]]:
    text = Path(path).read_text(encoding="utf-8")
    return extract_json_candidates(text)


def _rank_standardize_subsampled(mat: np.ndarray, mask: np.ndarray, stride: int = 5) -> np.ndarray:
    """Compute cross-sectional rank-standardized matrix on every `stride`-th day for fast correlation."""
    sub_m = mask[::stride]
    sub_f = np.where(sub_m & np.isfinite(mat[::stride]), mat[::stride], np.nan).astype(np.float64)
    ranks = bn.nanrankdata(sub_f, axis=1)
    valid = np.isfinite(ranks)
    cnt = np.sum(valid, axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        mu = np.nansum(ranks, axis=1, keepdims=True) / np.maximum(cnt, 1)
        xc = np.where(valid, ranks - mu, 0.0)
        norm = np.sqrt(np.sum(xc * xc, axis=1, keepdims=True))
        out = np.where((cnt >= 30) & (norm > 0), xc / norm, 0.0)
    return out.astype(np.float32)


def _mean_cross_sectional_corr(a_norm: np.ndarray, b_norm: np.ndarray) -> float:
    """Mean daily cross-sectional Spearman correlation between two unit-normed rank matrices."""
    dots = np.sum(a_norm * b_norm, axis=1, dtype=np.float64)
    a_ok = np.sum(a_norm * a_norm, axis=1) > 0.5
    b_ok = np.sum(b_norm * b_norm, axis=1) > 0.5
    ok = a_ok & b_ok
    if not np.any(ok):
        return 0.0
    return float(np.mean(dots[ok]))


class FactorMiner:
    """In-memory L0/L1/L2 factor evaluator & anti-leakage gatekeeper."""

    def __init__(
        self,
        panel: MarketPanel,
        cfg: dict[str, Any],
        mine_cfg: MineConfig,
        reg: Registry,
    ) -> None:
        self.panel = panel
        self.cfg = cfg
        self.mine_cfg = mine_cfg
        self.reg = reg

        # Resolve strictly isolated search split (never touches P or V_hold unless explicitly configured)
        sl = resolve_slice(panel, mine_cfg.split_name, mine_cfg.start_date, mine_cfg.end_date)
        self.search_slice = slice(sl.start_idx, sl.end_idx)
        self.search_end_idx = sl.end_idx
        self.search_dates = panel.dates[self.search_slice]

        u_cfg = cfg["universe"]
        full_uni = build_universe_mask(
            panel,
            mode=mine_cfg.universe_mode,
            min_list_days=int(u_cfg["min_list_days"]),
            min_amount_pct=float(u_cfg["min_amount_pct_u1"]),
            min_amount_cny=float(u_cfg["min_amount_cny_fixed"]),
            u2_top_n=int(u_cfg["u2_top_n"]),
            exclude_st_proxy=bool(u_cfg.get("exclude_st", False)),
        )
        self.search_uni = full_uni[self.search_slice]

        # Precompute forward labels and strictly purged masks per horizon
        self.labels: dict[int, np.ndarray] = {}
        self.purged_masks: dict[int, np.ndarray] = {}
        for h in mine_cfg.extra_horizons:
            yh, _, end_idx = make_forward_labels(panel, horizon=h)
            self.labels[h] = yh[self.search_slice]
            self.purged_masks[h] = purge_mask_for_boundary(
                end_idx[self.search_slice],
                self.search_end_idx,
                self.search_uni,
            )

        self.seen_ids: set[str] = reg.existing_factor_ids()
        self.accepted_cache: list[tuple[str, str, np.ndarray]] = []
        self._warm_accepted_cache()

    def _warm_accepted_cache(self) -> None:
        """Load already-accepted factors from registry.sqlite into correlation cache."""
        existing = self.reg.get_accepted_mined_factors(limit=200)
        for rec in existing:
            try:
                ce = compile_expr(rec["expr"])
                mat = evaluate_expr(ce, self.panel.fields, compat=False)[self.search_slice]
                normed = _rank_standardize_subsampled(mat, self.search_uni, stride=self.mine_cfg.corr_stride)
                self.accepted_cache.append((rec["factor_id"], rec.get("name", ""), normed))
            except Exception:
                continue

    def _max_corr_with_existing(self, normed: np.ndarray) -> tuple[float, str]:
        best_corr = 0.0
        best_ref = ""
        for fid, fname, other in self.accepted_cache:
            c = abs(_mean_cross_sectional_corr(normed, other))
            if c > best_corr:
                best_corr = c
                best_ref = f"{fid}({fname})" if fname else fid
        return best_corr, best_ref

    def _compute_candidate(self, cand: dict[str, str], *, skip_seen: bool = False) -> dict[str, Any]:
        """Thread-safe read-only L0 + L1 computation sharing self.panel without copying."""
        expr = cand["expr"].strip()
        name = cand.get("name", "").strip() or "unnamed"
        hyp = cand.get("hypothesis", "").strip()
        fid = canonical_expr_id(expr)
        mc = self.mine_cfg

        out: dict[str, Any] = {
            "factor_id": fid,
            "name": name,
            "hypothesis": hyp,
            "expr": expr,
            "l0_error": None,
            "ce": None,
            "stats": None,
            "cov": None,
            "ric": None,
            "nwt": None,
            "syr": None,
            "mono": None,
            "l1_failures": [],
            "normed": None,
            "aux_metrics": {},
        }

        if skip_seen and fid in self.seen_ids:
            out["l0_error"] = "duplicate_expr"
            return out

        try:
            ce = compile_expr(expr)
        except ExprError as exc:
            out["l0_error"] = f"l0_{exc.status}: {exc}"
            return out
        except Exception as exc:
            out["l0_error"] = f"l0_compile_error: {exc}"
            return out

        out["ce"] = ce
        if ce.lookback > mc.max_lookback:
            out["l0_error"] = f"l0_lookback_exceeded:{ce.lookback}>{mc.max_lookback}"
            return out
        if ce.price_level_warning and not mc.allow_price_level:
            out["l0_error"] = "l0_price_level_warning"
            return out

        try:
            full_mat = evaluate_expr(ce, self.panel.fields, compat=False)
            if not isinstance(full_mat, np.ndarray) or full_mat.shape != self.panel.shape:
                out["l0_error"] = f"l0_invalid_shape:{getattr(full_mat, 'shape', type(full_mat).__name__)}"
                return out
            mat = full_mat[self.search_slice]
        except Exception as exc:
            out["l0_error"] = f"l0_eval_error: {exc}"
            return out

        ph = mc.primary_horizon
        ic_s, ric_s, cov_s = daily_ic_series(mat, self.labels[ph], self.purged_masks[ph])
        stats = summarize_ic(ic_s, ric_s, cov_s, self.search_dates)
        g_rets, _ = daily_quantile_returns(mat, self.labels[ph], self.purged_masks[ph], n_groups=10)
        g_means = np.nanmean(g_rets, axis=0) if np.isfinite(g_rets).any() else np.full(10, np.nan)
        mono_f = _clean_float(quantile_monotonicity(g_means))

        cov = _clean_float(stats["coverage"])
        ric = _clean_float(stats["rank_ic_mean"])
        nwt = _clean_float(stats["rank_ic_nw_t"])
        syr = _clean_float(stats["same_sign_year_ratio"])

        failures: list[str] = []
        if cov is None or cov < mc.min_coverage:
            failures.append(f"low_cov:{_fmt_num(cov, 1, True)}<{mc.min_coverage:.0%}")
        if nwt is None or abs(nwt) < mc.min_nwt:
            failures.append(f"low_nwt:{_fmt_num(nwt, 2)}<{mc.min_nwt:.2f}")
        if syr is None or syr < mc.min_same_year:
            failures.append(f"low_same_yr:{_fmt_num(syr, 0, True)}<{mc.min_same_year:.0%}")
        if mono_f is None or abs(mono_f) < mc.min_mono:
            failures.append(f"low_mono:{_fmt_num(mono_f, 2)}<{mc.min_mono:.2f}")
        elif ric is not None and (ric * mono_f) < 0:
            failures.append(f"mono_sign_mismatch:ric={ric:.4f},mono={mono_f:.2f}")

        normed = _rank_standardize_subsampled(mat, self.search_uni, stride=mc.corr_stride)

        aux_metrics: dict[int, dict[str, Any]] = {}
        if not failures:
            for ah in mc.aux_horizons:
                if ah == ph:
                    continue
                aic, aric, acov = daily_ic_series(mat, self.labels[ah], self.purged_masks[ah])
                astats = summarize_ic(aic, aric, acov, self.search_dates)
                aux_metrics[ah] = {
                    "rank_ic": _clean_float(astats["rank_ic_mean"]),
                    "nw_t": _clean_float(astats["rank_ic_nw_t"]),
                }

        del full_mat, mat
        out.update(
            {
                "stats": stats,
                "cov": cov,
                "ric": ric,
                "nwt": nwt,
                "syr": syr,
                "mono": mono_f,
                "l1_failures": failures,
                "normed": normed,
                "aux_metrics": aux_metrics,
            }
        )
        return out

    def _commit_computed(
        self,
        comp: dict[str, Any],
        *,
        run_id: str,
        round_idx: int,
        source: str,
    ) -> dict[str, Any]:
        """Main-thread L2 correlation dedup + SQLite persistence (race-free)."""
        fid = comp["factor_id"]
        name = comp["name"]
        hyp = comp["hypothesis"]
        expr = comp["expr"]
        now_iso = dt.datetime.now().isoformat(timespec="seconds")
        mc = self.mine_cfg
        ph = mc.primary_horizon

        base_res: dict[str, Any] = {
            "run_id": run_id,
            "round_idx": round_idx,
            "factor_id": fid,
            "name": name,
            "hypothesis": hyp,
            "expr": expr,
            "source": source,
            "status": "mined_rejected",
            "reason": "",
            "primary_h": ph,
            "rank_ic": comp["ric"],
            "nw_t": comp["nwt"],
            "same_yr": comp["syr"],
            "mono": comp["mono"],
            "max_corr": None,
            "corr_with": "",
            "aux": {},
            "created_at": now_iso,
        }

        if fid in self.seen_ids:
            base_res["reason"] = "duplicate_expr"
            self.reg.log_mining_attempt(base_res)
            return base_res

        if comp["l0_error"]:
            base_res["reason"] = comp["l0_error"]
            self.reg.log_mining_attempt(base_res)
            return base_res

        failures = list(comp["l1_failures"])
        normed = comp["normed"]
        max_corr, corr_with = self._max_corr_with_existing(normed)
        base_res["max_corr"] = max_corr
        base_res["corr_with"] = corr_with
        if max_corr >= mc.max_corr:
            failures.append(f"high_corr:{max_corr:.2f}_with_{corr_with}")

        ce = comp["ce"]
        aux_metrics = comp["aux_metrics"] if not failures else {}
        if not failures:
            base_res["aux"] = aux_metrics
            base_res["status"] = "mined_candidate"
            base_res["reason"] = "passed_l0_l1_l2"
            self.accepted_cache.append((fid, name, normed))
        else:
            base_res["status"] = "mined_rejected"
            base_res["reason"] = "; ".join(failures)

        self.seen_ids.add(fid)

        self.reg.upsert_factors(
            [
                {
                    "id": fid,
                    "name": name,
                    "expr": expr,
                    "source": source,
                    "status": base_res["status"],
                    "reason": base_res["reason"],
                    "lookback": ce.lookback,
                    "ops": sorted(ce.ops_used),
                    "price_level_warning": ce.price_level_warning,
                    "semantic_version": "v1.0-clean",
                }
            ]
        )
        stats = comp["stats"]
        metric_rows = [
            (
                run_id,
                fid,
                mc.split_name,
                ph,
                mc.universe_mode,
                {
                    **{k: v for k, v in stats.items() if k != "yearly_rank_ic"},
                    "monotonicity": comp["mono"],
                    "max_corr": max_corr,
                    "corr_with": corr_with,
                },
            )
        ]
        for ah, am in aux_metrics.items():
            metric_rows.append((run_id, fid, mc.split_name, ah, mc.universe_mode, am))
        self.reg.log_metrics_batch(metric_rows)
        self.reg.log_mining_attempt(base_res)
        return base_res

    def evaluate_one(
        self,
        cand: dict[str, str],
        *,
        run_id: str,
        round_idx: int = 1,
        source: str = "opencode",
    ) -> dict[str, Any]:
        comp = self._compute_candidate(cand, skip_seen=True)
        return self._commit_computed(comp, run_id=run_id, round_idx=round_idx, source=source)

    def evaluate_batch(
        self,
        candidates: list[dict[str, str]],
        *,
        run_id: str,
        round_idx: int = 1,
        source: str = "opencode",
        workers: int = 4,
    ) -> list[dict[str, Any]]:
        """Evaluate a batch using ThreadPoolExecutor sharing read-only panel, then commit L2 sequentially."""
        n_workers = max(1, min(int(workers), len(candidates))) if candidates else 1
        if n_workers > 1:
            with cf.ThreadPoolExecutor(max_workers=n_workers) as pool:
                computed = list(pool.map(lambda c: self._compute_candidate(c, skip_seen=True), candidates))
        else:
            computed = [self._compute_candidate(c, skip_seen=True) for c in candidates]

        results = [
            self._commit_computed(comp, run_id=run_id, round_idx=round_idx, source=source)
            for comp in computed
        ]
        del computed
        gc.collect()
        check_memory_guard(self.cfg, stage=f"mine_round_{round_idx}")
        return results


def resolve_mine_config(
    cfg: dict[str, Any],
    *,
    split: str = "t_search",
    start: str | None = None,
    end: str | None = None,
    horizon: int = 5,
    min_nwt: float = 2.5,
    max_corr: float = 0.70,
    min_mono: float = 0.50,
    min_same_year: float = 0.60,
    universe: str = "U1",
) -> MineConfig:
    sp = cfg["splits"]
    key = split.lower()
    if start and end:
        s_name, s_start, s_end = split, start, end
    elif key == "t_search":
        # Strictly isolates BOTH P (2010-2015) and V_hold (2024-2026)
        s_name, s_start, s_end = "T_search", "2016-01-01", "2024-01-01"
    elif key == "m":
        s_name, s_start, s_end = "M", sp["m_start"], sp["m_end"]
    else:
        raise ValueError(f"Unknown split {split!r}; use 't_search', 'm', or pass --start and --end")
    return MineConfig(
        split_name=s_name,
        start_date=s_start,
        end_date=s_end,
        primary_horizon=int(horizon),
        universe_mode=universe,
        min_nwt=float(min_nwt),
        max_corr=float(max_corr),
        min_mono=float(min_mono),
        min_same_year=float(min_same_year),
    )


def panel_load_bounds(mine_cfg: MineConfig, *, warmup_days: int = 400, tail_days: int = 45) -> tuple[str, str]:
    """Return minimal [start, end] date bounds covering warmup + search split + forward horizon."""
    s_dt = dt.date.fromisoformat(mine_cfg.start_date) - dt.timedelta(days=max(warmup_days, mine_cfg.max_lookback + 150))
    e_dt = dt.date.fromisoformat(mine_cfg.end_date) + dt.timedelta(days=max(tail_days, max(mine_cfg.extra_horizons) * 2 + 10))
    return s_dt.isoformat(), e_dt.isoformat()


def format_results_markdown(
    results: list[dict[str, Any]],
    *,
    run_id: str,
    mine_cfg: MineConfig,
    source: str,
    elapsed_s: float,
) -> str:
    n_pass = sum(1 for r in results if r["status"] == "mined_candidate")
    lines = [
        f"# AlphaLab 自动因子挖掘报告 (`{run_id}`)",
        "",
        f"- 来源：`{source}` | 搜索区：`{mine_cfg.split_name}` (`{mine_cfg.start_date}..{mine_cfg.end_date}`) | 股票池：`{mine_cfg.universe_mode}` | 主周期：`H={mine_cfg.primary_horizon}`",
        f"- 本次评估：**{len(results)}** 条 | 通过 L0/L1/L2 闸门：**{n_pass}** 条 | 耗时：`{elapsed_s:.1f}s`",
        "",
        "| 轮次 | ID | 名称 | 状态 | RankIC | NW-t | 同号年份 | 单调性 | 最大|ρ| | 表达式 / 原因 |",
        "|---:|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in results:
        tag = "✅ 通过" if r["status"] == "mined_candidate" else "❌ 淘汰"
        detail = f"`{r['expr']}`" if r["status"] == "mined_candidate" else f"`{r['expr']}` — {r['reason']}"
        lines.append(
            f"| {r['round_idx']} | `{r['factor_id']}` | {r['name'][:24]} | {tag} "
            f"| {_fmt_num(r.get('rank_ic'))} | {_fmt_num(r.get('nw_t'), 2)} "
            f"| {_fmt_num(r.get('same_yr'), 0, True)} | {_fmt_num(r.get('mono'), 2)} "
            f"| {_fmt_num(r.get('max_corr'), 2)} | {detail} |"
        )
    return "\n".join(lines) + "\n"


def run_mine_context_cmd(args: Any) -> None:
    cfg = load_research_config()
    mine_cfg = resolve_mine_config(
        cfg,
        split=args.split,
        start=args.start,
        end=args.end,
        horizon=args.horizon,
        min_nwt=args.min_nwt,
        max_corr=args.max_corr,
    )
    mine_cfg.include_v2 = bool(getattr(args, "v2", False))
    reg = Registry(Path(cfg["paths"]["results_dir"]) / "registry.sqlite")
    try:
        ctx = build_mining_context(
            reg,
            mine_cfg,
            batch_size=args.batch,
            focus=args.focus or "",
        )
    finally:
        reg.close()

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(ctx, encoding="utf-8")
        print(f"[MINE-CONTEXT] Saved -> {out_p}")
    else:
        print(ctx)


def run_mine_eval_cmd(args: Any) -> None:
    t0 = time.perf_counter()
    cfg = load_research_config()
    configure_runtime_env(cfg)
    mine_cfg = resolve_mine_config(
        cfg,
        split=args.split,
        start=args.start,
        end=args.end,
        horizon=args.horizon,
        min_nwt=args.min_nwt,
        max_corr=args.max_corr,
    )
    candidates = load_candidates_file(Path(args.candidates))
    if not candidates:
        raise SystemExit(f"No valid candidates found in {args.candidates}")

    run_id = args.run_id or f"mine_eval_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    results_dir = Path(cfg["paths"]["results_dir"])
    reg = Registry(results_dir / "registry.sqlite")
    load_start, load_end = panel_load_bounds(mine_cfg)
    workers = max(1, int(getattr(args, "workers", 4)))
    use_v2 = bool(getattr(args, "v2", False))
    mine_cfg.include_v2 = use_v2
    try:
        panel = load_market_panel(cfg, start=load_start, end=load_end)
        if use_v2:
            v2_cols = attach_v2_fields(panel, cfg)
            print(f"[MINE-EVAL V2] Attached {len(v2_cols)} PIT/valuation/flow/northbound fields")
        check_memory_guard(cfg, stage="mine_eval_load")
        miner = FactorMiner(panel, cfg, mine_cfg, reg)
        results = miner.evaluate_batch(candidates, run_id=run_id, round_idx=1, source=args.source, workers=workers)
        elapsed = time.perf_counter() - t0
        reg.log_run(
            run_id=run_id,
            created_at=dt.datetime.now().isoformat(timespec="seconds"),
            git_sha=get_git_sha(REPO_ROOT),
            stage="mine_eval",
            params={"source": args.source, "split": mine_cfg.split_name, "horizon": mine_cfg.primary_horizon, "n": len(candidates)},
            duration_s=elapsed,
            notes=f"Collaborative batch eval from {args.candidates}",
        )
    finally:
        reg.close()

    report_md = format_results_markdown(results, run_id=run_id, mine_cfg=mine_cfg, source=args.source, elapsed_s=elapsed)
    rep_dir = results_dir / "reports"
    rep_dir.mkdir(parents=True, exist_ok=True)
    rep_path = rep_dir / f"{run_id}.md"
    rep_path.write_text(report_md, encoding="utf-8")
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    n_pass = sum(1 for r in results if r["status"] == "mined_candidate")
    print(f"[MINE-EVAL DONE] {n_pass}/{len(results)} passed in {elapsed:.1f}s | report -> {rep_path}")
    for r in results:
        mark = "PASS" if r["status"] == "mined_candidate" else "FAIL"
        print(
            f"  [{mark}] {r['factor_id']} {r['name']} | "
            f"RankIC={_fmt_num(r.get('rank_ic'))} NW-t={_fmt_num(r.get('nw_t'), 2)} "
            f"mono={_fmt_num(r.get('mono'), 2)} corr={_fmt_num(r.get('max_corr'), 2)} | {r['reason']}"
        )


def run_mine_loop_cmd(args: Any) -> None:
    t0 = time.perf_counter()
    cfg = load_research_config()
    configure_runtime_env(cfg)
    mine_cfg = resolve_mine_config(
        cfg,
        split=args.split,
        start=args.start,
        end=args.end,
        horizon=args.horizon,
        min_nwt=args.min_nwt,
        max_corr=args.max_corr,
    )
    run_id = args.run_id or f"mine_{args.backend}_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    results_dir = Path(cfg["paths"]["results_dir"])
    reg = Registry(results_dir / "registry.sqlite")
    all_results: list[dict[str, Any]] = []

    load_start, load_end = panel_load_bounds(mine_cfg)
    workers = max(1, int(getattr(args, "workers", 4)))
    use_v2 = bool(getattr(args, "v2", False))
    mine_cfg.include_v2 = use_v2
    try:
        panel = load_market_panel(cfg, start=load_start, end=load_end)
        if use_v2:
            v2_cols = attach_v2_fields(panel, cfg)
            print(f"[MINE V2] Attached {len(v2_cols)} PIT/valuation/flow/northbound fields")
        mem_info = check_memory_guard(cfg, stage="mine_loop_load")
        miner = FactorMiner(panel, cfg, mine_cfg, reg)
        print(
            f"[MINE START] run_id={run_id} | backend={args.backend} | model={args.model} | v2={use_v2} | "
            f"split={mine_cfg.split_name}({mine_cfg.start_date}..{mine_cfg.end_date}) | H={mine_cfg.primary_horizon} | "
            f"rounds={args.rounds} x batch={args.batch} | workers={workers} | RSS={mem_info['rss_gb']:.2f} GB"
        )

        for r_idx in range(1, args.rounds + 1):
            prompt = build_mining_context(
                reg,
                mine_cfg,
                batch_size=args.batch,
                focus=args.focus or "",
            )
            if args.backend == "opencode":
                cands, _raw = generate_via_opencode(prompt, model=args.model, timeout_s=args.timeout)
                source = f"opencode:{args.model}"
            elif args.backend == "openai":
                base_url = (
                    args.base_url
                    or os.environ.get("ALPHALAB_LLM_BASE_URL")
                    or os.environ.get("OPENAI_BASE_URL", "")
                )
                api_key = (
                    args.api_key
                    or os.environ.get("ALPHALAB_LLM_API_KEY")
                    or os.environ.get("OPENAI_API_KEY", "")
                )
                if not base_url or not api_key:
                    raise SystemExit(
                        "openai backend requires --base-url/--api-key or "
                        "OPENAI_BASE_URL/OPENAI_API_KEY (or ALPHALAB_LLM_BASE_URL/ALPHALAB_LLM_API_KEY)"
                    )
                cands, _raw = generate_via_openai(prompt, base_url=base_url, api_key=api_key, model=args.model, timeout_s=args.timeout)
                source = f"openai:{args.model}"
            else:
                raise SystemExit(f"Unsupported backend: {args.backend}")

            if not cands:
                print(f"  [Round {r_idx}/{args.rounds}] 0 candidates parsed from LLM output; skipping.")
                continue

            round_res = miner.evaluate_batch(cands, run_id=run_id, round_idx=r_idx, source=source, workers=workers)
            all_results.extend(round_res)
            n_ok = sum(1 for x in round_res if x["status"] == "mined_candidate")
            print(f"  [Round {r_idx}/{args.rounds}] {n_ok}/{len(round_res)} passed")
            for x in round_res:
                mark = "PASS" if x["status"] == "mined_candidate" else "FAIL"
                print(
                    f"    [{mark}] {x['factor_id']} {x['name']} | "
                    f"RankIC={_fmt_num(x.get('rank_ic'))} NW-t={_fmt_num(x.get('nw_t'), 2)} "
                    f"corr={_fmt_num(x.get('max_corr'), 2)} | {x['reason']}"
                )

        elapsed = time.perf_counter() - t0
        reg.log_run(
            run_id=run_id,
            created_at=dt.datetime.now().isoformat(timespec="seconds"),
            git_sha=get_git_sha(REPO_ROOT),
            stage="mine_loop",
            params={
                "backend": args.backend,
                "model": args.model,
                "rounds": args.rounds,
                "batch": args.batch,
                "split": mine_cfg.split_name,
                "horizon": mine_cfg.primary_horizon,
            },
            duration_s=elapsed,
            notes=f"Autonomous V1 mining ({args.backend})",
        )
    finally:
        reg.close()

    rep_dir = results_dir / "reports"
    rep_dir.mkdir(parents=True, exist_ok=True)
    rep_path = rep_dir / f"{run_id}.md"
    rep_path.write_text(
        format_results_markdown(
            all_results,
            run_id=run_id,
            mine_cfg=mine_cfg,
            source=f"{args.backend}:{args.model}",
            elapsed_s=elapsed,
        ),
        encoding="utf-8",
    )
    n_pass = sum(1 for r in all_results if r["status"] == "mined_candidate")
    print(f"[MINE DONE] {n_pass}/{len(all_results)} passed in {elapsed:.1f}s | report -> {rep_path}")

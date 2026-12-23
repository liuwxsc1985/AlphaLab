"""Declarative field availability metadata registry & anti-leakage guards."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class FieldAvailability:
    field: str
    source: str
    availability: str            # "eod_same_day" | "next_trading_day" | "pit_ann_lt_trade" | "daily_discontinued"
    auto_lag: int = 0
    regime_change_date: str | None = None
    live_daily_eligible: bool = True
    pit_strict: bool = False
    notes: str = ""


def _build_registry() -> dict[str, FieldAvailability]:
    reg: dict[str, FieldAvailability] = {}
    for f in ("$open", "$high", "$low", "$close", "$vwap", "$volume", "$amount", "$return"):
        reg[f] = FieldAvailability(f, "market", "eod_same_day", 0, None, True, False, "日频行情收盘后可得")
    for f in ("$ep_ttm", "$bp", "$sp_ttm", "$dv_ttm", "$turnover", "$volume_ratio", "$circ_mv"):
        reg[f] = FieldAvailability(f, "extra_daily_basic", "eod_same_day", 0, None, True, False, "日频估值与换手收盘后可得")
    for f in (
        "$roe_dt", "$roa", "$ocf_to_debt", "$ocf_to_shortdebt", "$debt_to_assets",
        "$gpm", "$profit_yoy", "$ocf_to_mv", "$accruals", "$goodwill_ratio",
    ):
        reg[f] = FieldAvailability(
            f, "pit_daily", "pit_ann_lt_trade", 0, None, True, True,
            "严格 PIT 对齐 (effective_ann_date < trade_date, pit_violations == 0)",
        )
    for f in ("$mf_big_ratio", "$mf_elg_ratio", "$mf_sm_ratio"):
        reg[f] = FieldAvailability(f, "extra_moneyflow", "eod_same_day", 0, None, True, False, "日频资金流收盘后可得")
    for f in ("$mg_rz_ratio", "$mg_rz_net_ratio"):
        reg[f] = FieldAvailability(
            f, "extra_margin", "next_trading_day", 1, None, True, False,
            "两融数据次日开盘前披露，加载层强制自动滞后 1 个交易日防泄露",
        )
    reg["$hk_ratio"] = FieldAvailability(
        "$hk_ratio", "extra_hk_hold", "daily_discontinued", 0, "2024-08-19", False, False,
        "2024-08-19 港交所停更北向日频数据改为季报，默认禁止进入实盘候选池",
    )
    return reg


FIELD_AVAILABILITY: dict[str, FieldAvailability] = _build_registry()


def apply_availability_guards(
    fields: dict[str, np.ndarray],
    *,
    already_lagged: set[str] | None = None,
) -> tuple[dict[str, np.ndarray], set[str]]:
    """Apply declarative auto_lag exactly once per field to prevent both leakage and double-lagging."""
    lagged_done: set[str] = set(already_lagged or ())
    out = dict(fields)
    for fname, meta in FIELD_AVAILABILITY.items():
        if fname not in out:
            continue
        if meta.auto_lag > 0 and fname not in lagged_done:
            arr = out[fname]
            shifted = np.full_like(arr, np.nan)
            if arr.shape[0] > meta.auto_lag:
                shifted[meta.auto_lag :] = arr[: -meta.auto_lag]
            out[fname] = shifted
            lagged_done.add(fname)
    return out, lagged_done


def audit_expression_fields(
    fields_used: set[str],
    *,
    allow_research_only: bool = False,
) -> tuple[bool, str, str]:
    """Check whether all referenced fields are permitted for live daily execution."""
    for f in sorted(fields_used):
        meta = FIELD_AVAILABILITY.get(f)
        if meta is None:
            return False, "INVALID_EXPRESSION", f"Unknown field in availability registry: {f}"
        if not meta.live_daily_eligible:
            msg = f"Field {f} regime changed on {meta.regime_change_date} (live_daily_eligible=False)"
            if not allow_research_only:
                return False, "EXECUTION_INELIGIBLE", msg
            return True, "EXECUTION_INELIGIBLE", f"[research_only] {msg}"
    return True, "OK", ""


def build_data_audit_manifest(
    start_year: int,
    end_year: int,
    pit_violations: int,
    lagged_fields: set[str],
    excluded_fields: list[str] | None = None,
) -> dict[str, Any]:
    """Build explicit data & assumption audit manifest stored in gacha_runs.data_audit_json."""
    return {
        "load_years": [int(start_year), int(end_year)],
        "pit_violations": int(pit_violations),
        "auto_lagged_fields": sorted(lagged_fields),
        "excluded_live_fields": sorted(
            excluded_fields
            if excluded_fields is not None
            else [k for k, v in FIELD_AVAILABILITY.items() if not v.live_daily_eligible]
        ),
        "assumptions": {
            "industry_classification": "static_sw1_snapshot_from_security_parquet",
            "st_proxy": "limit_is_5pct_from_vendor_stk_limit",
            "execution_price": "T+1_open_adj_with_integer_cent_limit_and_suspension_lock",
            "margin_availability": "next_trading_day_auto_lag_1_deduplicated",
        },
        "field_registry_count": len(FIELD_AVAILABILITY),
    }


def list_live_eligible_fields(*, include_v2: bool = True) -> list[str]:
    out = []
    for k, v in FIELD_AVAILABILITY.items():
        if not v.live_daily_eligible:
            continue
        if (not include_v2) and v.source != "market":
            continue
        out.append(k)
    return sorted(out)


def describe_availability_for_prompt(*, include_v2: bool = True) -> str:
    lines = ["Field availability guarantees (enforced by loader):"]
    lines.append("- All PIT financial fields strictly obey effective_ann_date < trade_date (pit_violations=0).")
    if include_v2:
        lines.append("- Margin fields ($mg_rz_ratio, $mg_rz_net_ratio) are ALREADY lagged by 1 trading day (next-morning disclosure); do NOT wrap them in extra DELAY(..., 1) for availability.")
        lines.append("- $hk_ratio is EXCLUDED from live daily pool due to 2024-08-19 HKEX daily disclosure termination.")
    return "\n".join(lines)

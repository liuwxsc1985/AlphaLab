"""Domain-agnostic (T, N) panel abstraction and expression evaluation bridge.

Decouples AlphaLab's AST expression engine (`expr.py`) and vectorized panel
operators (`ops.py`) from A-share specific `MarketPanel` metadata so any
(time, entity) panel dataset—equities, enterprise cashflows, retail stores,
or macroeconomic series—can reuse the exact same operator & mining stack.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from alphalab.expr import CompiledExpr, compile_expr, evaluate_expr

if TYPE_CHECKING:
    from alphalab.data import MarketPanel


def _normalize_field_name(name: str) -> str:
    s = name.strip()
    if not s:
        raise ValueError("Field name cannot be empty")
    return s if s.startswith("$") else f"${s}"


@dataclass
class GenericPanel:
    """Domain-agnostic 2D panel holding aligned (T, N) float32 field matrices.

    Attributes:
        time_index: 1D array of length T (ordered timestamps, dates, or step ints).
        entities: 1D array of length N (unique entity IDs).
        fields: Mapping from '$field_name' -> ndarray of shape (T, N), float32.
        mask: Optional (T, N) bool valid-universe mask. Defaults to all-True when None.
        level_fields: Optional set of raw level fields (triggers price_level_warning
            if wrapped directly in cross-sectional ops without normalization).
        meta: Arbitrary domain metadata (domain name, field descriptions, etc.).
    """

    time_index: np.ndarray
    entities: np.ndarray
    fields: dict[str, np.ndarray]
    mask: np.ndarray | None = None
    level_fields: frozenset[str] = frozenset()
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.time_index = np.asarray(self.time_index)
        self.entities = np.asarray(self.entities)
        if self.time_index.ndim != 1:
            raise ValueError(f"time_index must be 1D, got shape {self.time_index.shape}")
        if self.entities.ndim != 1:
            raise ValueError(f"entities must be 1D, got shape {self.entities.shape}")
        if not self.fields:
            raise ValueError("GenericPanel requires at least one field")

        expected = (len(self.time_index), len(self.entities))
        normalized: dict[str, np.ndarray] = {}
        for k, arr in self.fields.items():
            fk = _normalize_field_name(k)
            a = np.asarray(arr, dtype=np.float32)
            if a.shape != expected:
                raise ValueError(f"Field {fk!r} has shape {a.shape}, expected {expected}")
            normalized[fk] = a
        self.fields = normalized

        if self.mask is not None:
            m = np.asarray(self.mask, dtype=bool)
            if m.shape != expected:
                raise ValueError(f"mask has shape {m.shape}, expected {expected}")
            self.mask = m

        if self.level_fields:
            self.level_fields = frozenset(_normalize_field_name(f) for f in self.level_fields)

    @property
    def shape(self) -> tuple[int, int]:
        return (len(self.time_index), len(self.entities))

    @property
    def T(self) -> int:
        return len(self.time_index)

    @property
    def N(self) -> int:
        return len(self.entities)

    @property
    def allowed_fields(self) -> frozenset[str]:
        return frozenset(self.fields.keys())

    @property
    def valid_mask(self) -> np.ndarray:
        if self.mask is not None:
            return self.mask
        return np.ones(self.shape, dtype=bool)

    def add_field(self, name: str, values: np.ndarray) -> str:
        fk = _normalize_field_name(name)
        arr = np.asarray(values, dtype=np.float32)
        if arr.shape != self.shape:
            raise ValueError(f"Field {fk!r} has shape {arr.shape}, expected {self.shape}")
        self.fields[fk] = arr
        return fk

    def compile(self, expr: str) -> CompiledExpr:
        """Compile an expression strictly against this panel's field schema."""
        return compile_expr(
            expr,
            allowed_fields=self.allowed_fields,
            price_fields=self.level_fields,
        )

    def evaluate(self, expr: str | CompiledExpr, *, compat: bool = False) -> np.ndarray:
        """Evaluate an expression over the full (T, N) panel."""
        ce = expr if isinstance(expr, CompiledExpr) else self.compile(expr)
        return evaluate_expr(ce, self.fields, compat=compat)

    def evaluate_at(
        self,
        expr: str | CompiledExpr,
        t: int = -1,
        *,
        compat: bool = False,
    ) -> np.ndarray:
        """Evaluate an expression and return the strictly causal cross-section at index t."""
        mat = self.evaluate(expr, compat=compat)
        return mat[t, :].astype(np.float32, copy=True)

    def evaluate_batch(
        self,
        expressions: Mapping[str, str] | Iterable[tuple[str, str]],
        *,
        t: int | None = None,
        compat: bool = False,
    ) -> dict[str, np.ndarray]:
        """Evaluate a batch of named expressions.

        Args:
            expressions: dict or iterable of (feature_name, expr_str).
            t: If None, return (T, N) float32 matrices; if int (e.g. -1), return
                (N,) float32 cross-sectional vectors at time index t.
            compat: Pass through to `evaluate_expr`.
        """
        items = expressions.items() if isinstance(expressions, Mapping) else expressions
        out: dict[str, np.ndarray] = {}
        for name, expr in items:
            if t is None:
                out[name] = self.evaluate(expr, compat=compat)
            else:
                out[name] = self.evaluate_at(expr, t=t, compat=compat)
        return out

    def describe_fields(self) -> str:
        """Format a compact field guide suitable for LLM mining prompts."""
        descs: Mapping[str, str] = self.meta.get("field_descriptions", {})
        lines = [f"Panel shape: T={self.T}, N={self.N} | Fields ({len(self.fields)}):"]
        for f in sorted(self.fields.keys()):
            d = descs.get(f, descs.get(f.lstrip("$"), ""))
            lines.append(f"  {f}: {d}" if d else f"  {f}")
        return "\n".join(lines)

    @classmethod
    def from_market_panel(
        cls,
        mp: MarketPanel,
        *,
        mask: np.ndarray | None = None,
        include_extra_fields: bool = True,
    ) -> GenericPanel:
        """Zero-copy adapter wrapping an A-share MarketPanel as a GenericPanel."""
        from alphalab.expr import PRICE_FIELDS

        fields = {
            k: v for k, v in mp.fields.items()
            if k.startswith("$") and (include_extra_fields or k in PRICE_FIELDS or k in {"$volume", "$amount", "$return"})
        }
        return cls(
            time_index=mp.dates,
            entities=mp.symbols,
            fields=fields,
            mask=mask,
            level_fields=PRICE_FIELDS & frozenset(fields.keys()),
            meta={"domain": "a_share_equity", **mp.meta},
        )

    @classmethod
    def from_long_arrays(
        cls,
        time_index: np.ndarray,
        entities: np.ndarray,
        field_coords: Mapping[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
        *,
        fill_value: float = 0.0,
        mask: np.ndarray | None = None,
        level_fields: Iterable[str] = (),
        meta: dict[str, Any] | None = None,
    ) -> GenericPanel:
        """Construct a GenericPanel from coordinate tuples (t_idx, e_idx, values).

        Useful when ingesting sparse/aggregated daily tables from DuckDB or Polars.
        """
        t_arr = np.asarray(time_index)
        e_arr = np.asarray(entities)
        T, N = len(t_arr), len(e_arr)
        fields: dict[str, np.ndarray] = {}
        for raw_name, (ti, ei, vals) in field_coords.items():
            fk = _normalize_field_name(raw_name)
            mat = np.full((T, N), fill_value, dtype=np.float32)
            mat[np.asarray(ti, dtype=np.intp), np.asarray(ei, dtype=np.intp)] = np.asarray(vals, dtype=np.float32)
            fields[fk] = mat
        return cls(
            time_index=t_arr,
            entities=e_arr,
            fields=fields,
            mask=mask,
            level_fields=frozenset(level_fields),
            meta=dict(meta) if meta else {},
        )

    def save_npz(self, path: str | Path) -> Path:
        """Persist GenericPanel to a compressed .npz archive."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "__time_index__": self.time_index,
            "__entities__": self.entities,
            "__level_fields__": np.array(sorted(self.level_fields), dtype=object),
            "__meta_json__": np.array(json.dumps(self.meta, ensure_ascii=False, default=str)),
        }
        if self.mask is not None:
            payload["__mask__"] = self.mask
        for fk, arr in self.fields.items():
            payload[f"field::{fk}"] = arr
        np.savez_compressed(out_path, **payload)
        return out_path

    @classmethod
    def load_npz(cls, path: str | Path) -> GenericPanel:
        """Load a GenericPanel previously saved via `save_npz`."""
        with np.load(Path(path), allow_pickle=True) as data:
            time_index = data["__time_index__"]
            entities = data["__entities__"]
            level_fields = frozenset(str(x) for x in data["__level_fields__"].tolist())
            meta = json.loads(str(data["__meta_json__"].item()))
            mask = data["__mask__"] if "__mask__" in data.files else None
            fields = {
                k.removeprefix("field::"): data[k].astype(np.float32)
                for k in data.files
                if k.startswith("field::")
            }
        return cls(
            time_index=time_index,
            entities=entities,
            fields=fields,
            mask=mask,
            level_fields=level_fields,
            meta=meta,
        )

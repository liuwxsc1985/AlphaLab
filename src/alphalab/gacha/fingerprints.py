"""Four-level deduplication & 5 hashes (D0 expression, D1 template/family, D2 signal SimHash, D3 portfolio)."""
from __future__ import annotations

from collections.abc import Collection
import hashlib
import math
import re
from typing import Any

import numpy as np

from alphalab.expr import BinOp, Call, Field, Num, Ternary, TS_WINDOW_ARG_IDX, UnaryOp, compile_expr


_OUTER_MONO_WRAPS = frozenset({"RANK", "ZSCORE", "SCALE"})


def expression_hash(expr: str) -> str:
    """D0: exact normalized expression hash (whitespace & redundant outer parens stripped)."""
    s = re.sub(r"\s+", "", expr.strip())
    while s.startswith("(") and s.endswith(")"):
        depth = 0
        balanced = True
        for i, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and i < len(s) - 1:
                    balanced = False
                    break
        if balanced and depth == 0:
            s = s[1:-1]
        else:
            break
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:16]


def _is_positive_const(node: Any) -> bool:
    return isinstance(node, Num) and node.value > 0.0


def _canon_ast(node: Any, *, norm_windows: bool = True, strip_outer_mono: bool = False) -> str:
    """Algebraically normalized AST serializer.

    - Only window argument indices in TS_WINDOW_ARG_IDX are replaced with <W>.
    - Threshold constants (e.g. > 0.02) and signs are strictly preserved.
    - Commutative + / * children are sorted lexicographically.
    - TS_SUM(x, w) / w -> TS_MEAN(x, <W>).
    - RANK(x * c) for positive constant c -> RANK(x).
    """
    if strip_outer_mono:
        if isinstance(node, UnaryOp) and node.op in ("+", "-"):
            return _canon_ast(node.operand, norm_windows=norm_windows, strip_outer_mono=True)
        if isinstance(node, Call) and node.name in _OUTER_MONO_WRAPS and len(node.args) == 1:
            return _canon_ast(node.args[0], norm_windows=norm_windows, strip_outer_mono=True)

    if isinstance(node, Num):
        return str(int(node.value)) if node.is_int else f"{node.value:.6g}"
    if isinstance(node, Field):
        return node.name
    if isinstance(node, UnaryOp):
        if node.op == "+":
            return _canon_ast(node.operand, norm_windows=norm_windows)
        return f"({node.op}{_canon_ast(node.operand, norm_windows=norm_windows)})"
    if isinstance(node, BinOp):
        # Equivalence: TS_SUM(x, w) / w -> TS_MEAN(x, w)
        if (
            node.op == "/"
            and isinstance(node.left, Call)
            and node.left.name == "TS_SUM"
            and len(node.left.args) == 2
            and isinstance(node.left.args[1], Num)
            and isinstance(node.right, Num)
            and abs(node.left.args[1].value - node.right.value) < 1e-9
        ):
            inner = _canon_ast(node.left.args[0], norm_windows=norm_windows)
            w_str = "<W>" if norm_windows else _canon_ast(node.left.args[1], norm_windows=False)
            return f"TS_MEAN({inner},{w_str})"

        ls = _canon_ast(node.left, norm_windows=norm_windows)
        rs = _canon_ast(node.right, norm_windows=norm_windows)
        if node.op in ("+", "*", "==", "!=", "&&", "||"):
            a, b = sorted((ls, rs))
            return f"({a}{node.op}{b})"
        return f"({ls}{node.op}{rs})"
    if isinstance(node, Ternary):
        c = _canon_ast(node.cond, norm_windows=norm_windows)
        t = _canon_ast(node.true_expr, norm_windows=norm_windows)
        f = _canon_ast(node.false_expr, norm_windows=norm_windows)
        return f"({c}?{t}:{f})"
    if isinstance(node, Call):
        # Equivalence: RANK(x * c) or RANK(c * x) for c > 0 -> RANK(x)
        if node.name in ("RANK", "ZSCORE") and len(node.args) == 1 and isinstance(node.args[0], BinOp) and node.args[0].op == "*":
            bop = node.args[0]
            if _is_positive_const(bop.right):
                return f"{node.name}({_canon_ast(bop.left, norm_windows=norm_windows)})"
            if _is_positive_const(bop.left):
                return f"{node.name}({_canon_ast(bop.right, norm_windows=norm_windows)})"
        win_idxs = set(TS_WINDOW_ARG_IDX.get(node.name, ())) if norm_windows else set()
        arg_strs = []
        for idx, arg in enumerate(node.args):
            if idx in win_idxs and isinstance(arg, Num):
                arg_strs.append("<W>")
            else:
                arg_strs.append(_canon_ast(arg, norm_windows=norm_windows))
        return f"{node.name}({','.join(arg_strs)})"
    return repr(node)


def template_and_family_hash(
    expr: str,
    *,
    allowed_fields: Collection[str] | None = None,
) -> tuple[str, str]:
    """D1: return (template_hash, family_hash) from algebraically normalized AST."""
    ce = compile_expr(expr, allowed_fields=allowed_fields)
    t_str = _canon_ast(ce.ast, norm_windows=True, strip_outer_mono=False)
    f_str = _canon_ast(ce.ast, norm_windows=True, strip_outer_mono=True)
    th = hashlib.sha1(t_str.encode("utf-8")).hexdigest()[:16]
    fh = hashlib.sha1(f_str.encode("utf-8")).hexdigest()[:16]
    return th, fh


def cross_section_simhash(
    vec: np.ndarray,
    mask: np.ndarray,
    n_bits: int = 64,
    seed: int = 2026,
) -> tuple[str, np.ndarray]:
    """D2 for single cross-section (N,) vectors: rank vector + 64-bit SimHash digest."""
    v2 = np.asarray(vec, dtype=np.float32)[None, :]
    m2 = np.asarray(mask, dtype=bool)[None, :]
    return signal_simhash(v2, m2, np.array([0], dtype=np.int32), n_bits=n_bits, seed=seed)


def signal_simhash(
    signal: np.ndarray,
    pool_mask: np.ndarray,
    sample_rows: np.ndarray,
    n_bits: int = 64,
    seed: int = 2026,
) -> tuple[str, np.ndarray]:
    """D2: compute fixed-date cross-sectional rank vector + 64-bit SimHash hex digest."""
    vecs = []
    for t in sample_rows:
        if t < 0 or t >= signal.shape[0]:
            continue
        m = pool_mask[t] & np.isfinite(signal[t])
        cnt = int(m.sum())
        row = np.zeros(signal.shape[1], dtype=np.float32)
        if cnt >= 10:
            vals = signal[t, m].astype(np.float64)
            order = np.argsort(vals, kind="mergesort")
            ranks = np.empty(cnt, dtype=np.float32)
            ranks[order] = np.linspace(-1.0, 1.0, cnt, dtype=np.float32)
            row[m] = ranks
        vecs.append(row)
    if not vecs:
        return "0" * 16, np.zeros(1, dtype=np.float32)
    flat = np.concatenate(vecs).astype(np.float32)

    # Deterministic SimHash projection using fast block-strided random signs
    rng = np.random.default_rng(seed)
    proj_dim = min(len(flat), 2048)
    idx = rng.choice(len(flat), size=proj_dim, replace=False) if len(flat) > proj_dim else np.arange(len(flat))
    sub = flat[idx].astype(np.float64)
    planes = rng.standard_normal((n_bits, len(sub)))
    bits = (planes @ sub) >= 0.0
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return f"{val:016x}", sub.astype(np.float32)


def signal_cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    if vec_a.shape != vec_b.shape or vec_a.size == 0:
        return 0.0
    a = vec_a.astype(np.float64)
    b = vec_b.astype(np.float64)
    na = math.sqrt(float(np.dot(a, a)))
    nb = math.sqrt(float(np.dot(b, b)))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def portfolio_holdings_hash(holdings_packed: np.ndarray) -> str:
    """D3: hash of daily Top-K portfolio holding column indices."""
    arr = np.sort(holdings_packed.astype(np.int32), axis=1)
    return hashlib.sha1(arr.tobytes()).hexdigest()[:16]


def holding_overlap_rate(h_a: np.ndarray, h_b: np.ndarray) -> float:
    """Average daily Jaccard-like top-K overlap between two holdings_packed matrices."""
    T = min(h_a.shape[0], h_b.shape[0])
    if T == 0:
        return 0.0
    overlaps = []
    for t in range(T):
        sa = {int(x) for x in h_a[t] if x >= 0}
        sb = {int(x) for x in h_b[t] if x >= 0}
        if not sa or not sb:
            continue
        overlaps.append(len(sa & sb) / float(max(len(sa), len(sb))))
    return float(np.mean(overlaps)) if overlaps else 0.0

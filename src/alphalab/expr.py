"""Restricted expression parser, AST validator, lookback estimator, and evaluator.

Supports:
- Fields: $open, $high, $low, $close, $vwap, $volume, $amount, $return
- Arithmetic: +, -, *, /, unary +/-
- Comparisons: <, <=, >, >=, ==, !=
- Logical: &&, ||, &, |, !
- Ternary: cond ? true_expr : false_expr
- Whitelisted function calls only (no attribute access, subscript, lambda, or arbitrary names)
"""

from __future__ import annotations

import re
from collections.abc import Collection
from dataclasses import dataclass
from typing import Any

import numpy as np

from alphalab.ops import ALLOWED_OPS, OPS_CLEAN, OPS_COMPAT

V1_FIELDS = frozenset({"$open", "$high", "$low", "$close", "$vwap", "$volume", "$amount", "$return"})
V2_FIELDS = frozenset(
    {
        # Valuation & turnover
        "$ep_ttm", "$bp", "$sp_ttm", "$dv_ttm", "$turnover", "$volume_ratio", "$circ_mv",
        # Strict PIT financials (ann_date < trade_date)
        "$roe_dt", "$roa", "$ocf_to_debt", "$ocf_to_shortdebt", "$debt_to_assets",
        "$gpm", "$profit_yoy", "$ocf_to_mv", "$accruals", "$goodwill_ratio",
        # Moneyflow, margin financing & northbound (hk_hold)
        "$mf_big_ratio", "$mf_elg_ratio", "$mf_sm_ratio",
        "$mg_rz_ratio", "$mg_rz_net_ratio", "$hk_ratio",
    }
)
ALLOWED_FIELDS = V1_FIELDS | V2_FIELDS
PRICE_FIELDS = frozenset({"$open", "$high", "$low", "$close", "$vwap"})

# (window_arg_indices) for time-series ops (0-based, excluding implicit first series arg -> arg idx in call.args)
TS_WINDOW_ARG_IDX: dict[str, tuple[int, ...]] = {
    "DELAY": (1,),
    "DELTA": (1,),
    "TS_PCTCHANGE": (1,),
    "TS_SUM": (1,),
    "TS_MEAN": (1,),
    "TS_MAX": (1,),
    "TS_MIN": (1,),
    "TS_STD": (1,),
    "TS_VAR": (1,),
    "TS_ZSCORE": (1,),
    "TS_RANK": (1,),
    "TS_MEDIAN": (1,),
    "TS_SKEW": (1,),
    "TS_KURT": (1,),
    "TS_ARGMAX": (1,),
    "TS_ARGMIN": (1,),
    "HIGHDAY": (1,),
    "LOWDAY": (1,),
    "COUNT": (1,),
    "SUMIF": (1,),
    "PROD": (1,),
    "SUMAC": (1,),
    "WMA": (1,),
    "DECAYLINEAR": (1,),
    "EMA": (1,),
    "SMA": (1,),
    "SMA_CN": (1,),
    "TS_CORR": (2,),
    "TS_COVARIANCE": (2,),
    "REGBETA": (2,),
    "REGRESI": (2,),
    "PERCENTILE": (2,),
    "TS_QUANTILE": (1,),
    "SEQUENCE": (0,),
}


class ExprError(ValueError):
    status: str = "parse_error"


class ExprSyntaxError(ExprError):
    status = "parse_error"


class UnsupportedOpError(ExprError):
    status = "unsupported_op"


class UnsupportedFieldError(ExprError):
    status = "unsupported_field"


class LookaheadError(ExprError):
    status = "rejected_lookahead"


class SemanticAmbiguousError(ExprError):
    status = "semantic_ambiguous"


# --- AST nodes ---
@dataclass(frozen=True)
class Num:
    value: float
    is_int: bool


@dataclass(frozen=True)
class Field:
    name: str


@dataclass(frozen=True)
class UnaryOp:
    op: str
    operand: Any


@dataclass(frozen=True)
class BinOp:
    op: str
    left: Any
    right: Any


@dataclass(frozen=True)
class Ternary:
    cond: Any
    true_expr: Any
    false_expr: Any


@dataclass(frozen=True)
class Call:
    name: str
    args: tuple[Any, ...]


# --- Tokenizer ---
_TOKEN_SPEC = [
    ("WS", r"\s+"),
    ("NUM", r"(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?"),
    ("FIELD", r"\$[A-Za-z_][A-Za-z0-9_]*"),
    ("IDENT", r"[A-Za-z_][A-Za-z0-9_]*"),
    ("OP2", r"<=|>=|==|!=|&&|\|\|"),
    ("OP1", r"[+\-*/()?:,<>!&|]"),
    ("BAD", r"."),
]
_TOKEN_RE = re.compile("|".join(f"(?P<{k}>{v})" for k, v in _TOKEN_SPEC))


@dataclass(frozen=True)
class Token:
    kind: str
    text: str
    pos: int


def tokenize(expr: str) -> list[Token]:
    tokens: list[Token] = []
    for m in _TOKEN_RE.finditer(expr):
        kind = m.lastgroup or "BAD"
        text = m.group()
        if kind == "WS":
            continue
        if kind == "BAD":
            raise ExprSyntaxError(f"Unexpected character {text!r} at pos {m.start()} in: {expr}")
        tokens.append(Token(kind, text, m.start()))
    tokens.append(Token("EOF", "", len(expr)))
    return tokens


class _Parser:
    def __init__(
        self,
        tokens: list[Token],
        raw: str,
        allowed_fields: Collection[str] = ALLOWED_FIELDS,
    ):
        self.tokens = tokens
        self.raw = raw
        self.allowed_fields = allowed_fields
        self.pos = 0

    def peek(self) -> Token:
        return self.tokens[self.pos]

    def eat(self, expected: str | None = None) -> Token:
        tok = self.tokens[self.pos]
        if expected is not None and tok.text != expected:
            raise ExprSyntaxError(f"Expected {expected!r} at pos {tok.pos}, got {tok.text!r}")
        self.pos += 1
        return tok

    def parse(self) -> Any:
        node = self.parse_ternary()
        if self.peek().kind != "EOF":
            tok = self.peek()
            raise ExprSyntaxError(f"Unexpected trailing token {tok.text!r} at pos {tok.pos}")
        return node

    def parse_ternary(self) -> Any:
        cond = self.parse_or()
        if self.peek().text == "?":
            self.eat("?")
            tv = self.parse_ternary()
            self.eat(":")
            fv = self.parse_ternary()
            return Ternary(cond, tv, fv)
        return cond

    def parse_or(self) -> Any:
        node = self.parse_and()
        while self.peek().text in ("||", "|"):
            op = self.eat().text
            node = BinOp("||", node, self.parse_and())
        return node

    def parse_and(self) -> Any:
        node = self.parse_cmp()
        while self.peek().text in ("&&", "&"):
            op = self.eat().text
            node = BinOp("&&", node, self.parse_cmp())
        return node

    def parse_cmp(self) -> Any:
        node = self.parse_add()
        while self.peek().text in ("<", "<=", ">", ">=", "==", "!="):
            op = self.eat().text
            node = BinOp(op, node, self.parse_add())
        return node

    def parse_add(self) -> Any:
        node = self.parse_mul()
        while self.peek().text in ("+", "-"):
            op = self.eat().text
            node = BinOp(op, node, self.parse_mul())
        return node

    def parse_mul(self) -> Any:
        node = self.parse_unary()
        while self.peek().text in ("*", "/"):
            op = self.eat().text
            node = BinOp(op, node, self.parse_unary())
        return node

    def parse_unary(self) -> Any:
        if self.peek().text in ("+", "-", "!"):
            op = self.eat().text
            return UnaryOp(op, self.parse_unary())
        return self.parse_primary()

    def parse_primary(self) -> Any:
        tok = self.peek()
        if tok.kind == "NUM":
            self.eat()
            is_int = ("." not in tok.text) and ("e" not in tok.text.lower())
            return Num(float(tok.text), is_int=is_int)
        if tok.kind == "FIELD":
            self.eat()
            if tok.text not in self.allowed_fields:
                raise UnsupportedFieldError(f"Unsupported field {tok.text!r}")
            return Field(tok.text)
        if tok.kind == "IDENT":
            name = self.eat().text.upper()
            if self.peek().text != "(":
                raise ExprSyntaxError(f"Bare identifier {name!r} at pos {tok.pos} not allowed")
            if name not in ALLOWED_OPS:
                raise UnsupportedOpError(f"Unsupported operator {name!r}")
            self.eat("(")
            args: list[Any] = []
            if self.peek().text != ")":
                args.append(self.parse_ternary())
                while self.peek().text == ",":
                    self.eat(",")
                    args.append(self.parse_ternary())
            self.eat(")")
            return Call(name, tuple(args))
        if tok.text == "(":
            self.eat("(")
            node = self.parse_ternary()
            self.eat(")")
            return node
        raise ExprSyntaxError(f"Unexpected token {tok.text!r} at pos {tok.pos}")


def _extract_const_num(node: Any) -> float | None:
    if isinstance(node, Num):
        return node.value
    if isinstance(node, UnaryOp) and node.op == "-" and isinstance(node.operand, Num):
        return -node.operand.value
    if isinstance(node, UnaryOp) and node.op == "+" and isinstance(node.operand, Num):
        return node.operand.value
    return None


@dataclass(frozen=True)
class CompiledExpr:
    raw: str
    ast: Any
    lookback: int
    fields_used: frozenset[str]
    ops_used: frozenset[str]
    price_level_warning: bool


def _validate_and_analyze(
    node: Any,
    fields_used: set[str],
    ops_used: set[str],
    price_fields: Collection[str] = PRICE_FIELDS,
) -> tuple[int, bool]:
    """Return (lookback_days, has_raw_price_level)."""
    if isinstance(node, Num):
        return 0, False
    if isinstance(node, Field):
        fields_used.add(node.name)
        return 0, node.name in price_fields
    if isinstance(node, UnaryOp):
        return _validate_and_analyze(node.operand, fields_used, ops_used, price_fields)
    if isinstance(node, BinOp):
        lb1, p1 = _validate_and_analyze(node.left, fields_used, ops_used, price_fields)
        lb2, p2 = _validate_and_analyze(node.right, fields_used, ops_used, price_fields)
        # Division/subtraction of prices generally removes absolute level
        has_level = (p1 or p2) if node.op not in ("/", "-") else False
        return max(lb1, lb2), has_level
    if isinstance(node, Ternary):
        lb0, _ = _validate_and_analyze(node.cond, fields_used, ops_used, price_fields)
        lb1, p1 = _validate_and_analyze(node.true_expr, fields_used, ops_used, price_fields)
        lb2, p2 = _validate_and_analyze(node.false_expr, fields_used, ops_used, price_fields)
        return max(lb0, lb1, lb2), (p1 or p2)
    if isinstance(node, Call):
        ops_used.add(node.name)
        # Check window/lag args for strict anti-lookahead
        if node.name == "PERCENTILE" and len(node.args) < 3:
            raise LookaheadError("PERCENTILE(x, q, p) requires rolling window p to prevent full-sample lookahead")
        if node.name in TS_WINDOW_ARG_IDX:
            for idx in TS_WINDOW_ARG_IDX[node.name]:
                if idx >= len(node.args):
                    continue
                val = _extract_const_num(node.args[idx])
                if val is None:
                    # Allow TS_QUANTILE(x, q, p) swapped form if arg1 is float in (0,1)
                    if node.name == "TS_QUANTILE":
                        raise SemanticAmbiguousError(f"Non-constant parameter in {node.name}")
                    raise SemanticAmbiguousError(f"Non-constant window/lag arg {idx} in {node.name}")
                if node.name == "TS_QUANTILE" and 0.0 < val < 1.0 and len(node.args) >= 3:
                    val2 = _extract_const_num(node.args[2])
                    if val2 is None or val2 < 1 or int(val2) != val2:
                        raise LookaheadError(f"Invalid swapped window in TS_QUANTILE: {val2}")
                    val = val2
                if node.name == "DELAY":
                    if val < 0:
                        raise LookaheadError(f"Negative lag DELAY(..., {val}) forbidden!")
                    if int(val) != val:
                        raise SemanticAmbiguousError(f"Non-integer lag in DELAY: {val}")
                else:
                    if val < 1 or int(val) != val:
                        raise LookaheadError(f"Window/lag in {node.name} must be positive int, got {val}")

        # Recurse on args
        arg_lbs = []
        arg_lvls = []
        for a in node.args:
            lb, pl = _validate_and_analyze(a, fields_used, ops_used, price_fields)
            arg_lbs.append(lb)
            arg_lvls.append(pl)

        # Compute total lookback
        if node.name == "DELAY":
            lag = int(_extract_const_num(node.args[1]) if len(node.args) > 1 else 1)
            lb = arg_lbs[0] + lag
        elif node.name == "DELTA" or node.name == "TS_PCTCHANGE":
            lag = int(_extract_const_num(node.args[1]) if len(node.args) > 1 else 1)
            lb = arg_lbs[0] + lag
        elif node.name in ("TS_CORR", "TS_COVARIANCE", "REGBETA", "REGRESI"):
            w = int(_extract_const_num(node.args[2]) if len(node.args) > 2 else 5)
            lb = max(arg_lbs[0], arg_lbs[1]) + w
        elif node.name == "PERCENTILE":
            w = int(_extract_const_num(node.args[2]))
            lb = arg_lbs[0] + w
        elif node.name == "TS_QUANTILE":
            a1 = _extract_const_num(node.args[1]) if len(node.args) > 1 else 5
            a2 = _extract_const_num(node.args[2]) if len(node.args) > 2 else 0.5
            w = int(a2) if (a1 is not None and 0 < a1 < 1) else int(a1)
            lb = arg_lbs[0] + w
        elif node.name == "SUMIF":
            w = int(_extract_const_num(node.args[1]))
            lb = max(arg_lbs[0], arg_lbs[2]) + w
        elif node.name in TS_WINDOW_ARG_IDX and node.name != "SEQUENCE":
            idx = TS_WINDOW_ARG_IDX[node.name][0]
            w = int(_extract_const_num(node.args[idx]) if idx < len(node.args) else 5)
            lb = arg_lbs[0] + w
        else:
            lb = max(arg_lbs, default=0)

        # Price-level warning if CS op directly wraps raw price level
        has_level = any(arg_lvls) if node.name not in ("TS_ZSCORE", "TS_RANK", "TS_PCTCHANGE", "DELTA") else False
        return lb, has_level
    raise ExprSyntaxError(f"Unknown AST node: {node!r}")


def compile_expr(
    expr: str,
    *,
    allowed_fields: Collection[str] | None = None,
    price_fields: Collection[str] | None = None,
) -> CompiledExpr:
    cleaned = expr.strip()
    if not cleaned:
        raise ExprSyntaxError("Empty expression")
    tokens = tokenize(cleaned)
    fields_whitelist = ALLOWED_FIELDS if allowed_fields is None else frozenset(allowed_fields)
    level_fields = PRICE_FIELDS if price_fields is None else frozenset(price_fields)
    ast = _Parser(tokens, cleaned, allowed_fields=fields_whitelist).parse()
    fields_used: set[str] = set()
    ops_used: set[str] = set()
    lookback, has_lvl = _validate_and_analyze(ast, fields_used, ops_used, price_fields=level_fields)
    # Warn if expression contains CS operator directly on raw price level
    cs_ops = {"RANK", "ZSCORE", "MEAN", "STD", "MEDIAN"}
    price_warn = has_lvl and bool(ops_used & cs_ops)
    return CompiledExpr(
        raw=cleaned,
        ast=ast,
        lookback=lookback,
        fields_used=frozenset(fields_used),
        ops_used=frozenset(ops_used),
        price_level_warning=price_warn,
    )


def _eval_node(node: Any, data: dict[str, np.ndarray], ops: dict[str, Any]) -> Any:
    if isinstance(node, Num):
        return node.value
    if isinstance(node, Field):
        return data[node.name]
    if isinstance(node, UnaryOp):
        v = _eval_node(node.operand, data, ops)
        if node.op == "+":
            return v
        if node.op == "-":
            return -np.asarray(v, dtype=np.float32) if not isinstance(v, (int, float)) else -v
        if node.op == "!":
            arr = np.asarray(v, dtype=np.float64)
            return np.where(np.isfinite(arr), (arr == 0).astype(np.float32), np.nan)
    if isinstance(node, BinOp):
        lv = _eval_node(node.left, data, ops)
        rv = _eval_node(node.right, data, ops)
        op = node.op
        if op == "+":
            return _bcast_op(lv, rv, np.add)
        if op == "-":
            return _bcast_op(lv, rv, np.subtract)
        if op == "*":
            return _bcast_op(lv, rv, np.multiply)
        if op == "/":
            return _bcast_div(lv, rv)
        if op == "<":
            return _bcast_cmp(lv, rv, np.less)
        if op == "<=":
            return _bcast_cmp(lv, rv, np.less_equal)
        if op == ">":
            return _bcast_cmp(lv, rv, np.greater)
        if op == ">=":
            return _bcast_cmp(lv, rv, np.greater_equal)
        if op == "==":
            return _bcast_cmp(lv, rv, np.equal)
        if op == "!=":
            return _bcast_cmp(lv, rv, np.not_equal)
        if op == "&&":
            return ops["AND"](lv, rv).astype(np.float32)
        if op == "||":
            return ops["OR"](lv, rv).astype(np.float32)
    if isinstance(node, Ternary):
        cv = _eval_node(node.cond, data, ops)
        tv = _eval_node(node.true_expr, data, ops)
        fv = _eval_node(node.false_expr, data, ops)
        return ops["WHERE"](cv, tv, fv)
    if isinstance(node, Call):
        args = [_eval_node(a, data, ops) for a in node.args]
        return ops[node.name](*args)
    raise ExprSyntaxError(f"Cannot evaluate AST node: {node!r}")


def _bcast_op(a: Any, b: Any, fn: Any) -> Any:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return float(fn(a, b))
    aa = np.asarray(a, dtype=np.float32)
    bb = np.asarray(b, dtype=np.float32)
    if aa.ndim == 1 and bb.ndim == 2 and aa.shape[0] == bb.shape[0]:
        aa = aa[:, None]
    elif bb.ndim == 1 and aa.ndim == 2 and bb.shape[0] == aa.shape[0]:
        bb = bb[:, None]
    return fn(aa, bb).astype(np.float32)


def _bcast_div(a: Any, b: Any) -> Any:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return np.nan if b == 0 else float(a) / float(b)
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    if aa.ndim == 1 and bb.ndim == 2 and aa.shape[0] == bb.shape[0]:
        aa = aa[:, None]
    elif bb.ndim == 1 and aa.ndim == 2 and bb.shape[0] == aa.shape[0]:
        bb = bb[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(bb != 0.0, aa / bb, np.nan)
    return out.astype(np.float32)


def _bcast_cmp(a: Any, b: Any, fn: Any) -> np.ndarray:
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    if aa.ndim == 1 and bb.ndim == 2 and aa.shape[0] == bb.shape[0]:
        aa = aa[:, None]
    elif bb.ndim == 1 and aa.ndim == 2 and bb.shape[0] == aa.shape[0]:
        bb = bb[:, None]
    ok = np.isfinite(aa) & np.isfinite(bb)
    out = np.where(ok, fn(aa, bb).astype(np.float32), np.nan)
    return out.astype(np.float32)


def evaluate_expr(
    compiled: CompiledExpr | str,
    data: dict[str, np.ndarray],
    *,
    compat: bool = False,
    allowed_fields: Collection[str] | None = None,
) -> np.ndarray:
    """Evaluate a compiled expression over {field: ndarray(T, N)} and return float32 (T, N)."""
    ce = (
        compiled
        if isinstance(compiled, CompiledExpr)
        else compile_expr(compiled, allowed_fields=allowed_fields)
    )
    ops = OPS_COMPAT if compat else OPS_CLEAN
    out = _eval_node(ce.ast, data, ops)
    arr = np.asarray(out, dtype=np.float32)
    ref = next(iter(data.values()))
    if arr.shape != ref.shape:
        arr = np.broadcast_to(arr, ref.shape).copy()
    arr = np.where(np.isfinite(arr), arr, np.nan)
    return arr

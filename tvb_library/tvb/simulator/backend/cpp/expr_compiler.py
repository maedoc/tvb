# -*- coding: utf-8 -*-
#
#
# TheVirtualBrain-Scientific Package. This package holds all simulators, and
# analysers necessary to run brain-simulations. You can use it stand alone or
# in conjunction with TheVirtualBrain-Framework Package. See content of the
# documentation-folder for more details. See also http://www.thevirtualbrain.org
#
# (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free Software Foundation,
# either version 3 of the License, or (at your option) any later version.
# This program is distributed in the hope that it will be useful, but WITHOUT ANY
# WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
# PARTICULAR PURPOSE.  See the GNU General Public License for more details.
# You should have received a copy of the GNU General Public License along with this
# program.  If not, see <http://www.gnu.org/licenses/>.
#
#
#   CITATION:
# When using The Virtual Brain for scientific publications, please cite it as explained here:
# https://www.thevirtualbrain.org/tvb/zwei/neuroscience-publications
#
#

"""Compile custom Python ``state_variable_dfuns`` models into C++ ExprVm programs.

Replaces runtime ``g++`` / ``ctypes`` compilation with in-process AST
normalization and registration against ``_cpp.ir.register_custom_expr_model``.
"""

from __future__ import annotations

import ast
import difflib
import math
import operator
import re
import threading
import warnings
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from . import _cpp
from . import dfungen

_LOCK = threading.RLock()
_CACHE: Dict[str, Tuple[str, int]] = {}  # model_name -> (sig, model_id)

_ALLOWED_RECEIVERS = frozenset({
    "math", "np", "numpy", "nb", "numba", "scipy", "special",
})

_UNARY_FN_MAP = {
    "exp": "exp",
    "log": "log",
    "log10": "log10",
    "log1p": "log1p",
    "expm1": "expm1",
    "sqrt": "sqrt",
    "cbrt": "cbrt",
    "sin": "sin",
    "cos": "cos",
    "tan": "tan",
    "tanh": "tanh",
    "sinh": "sinh",
    "cosh": "cosh",
    "atan": "atan",
    "arctan": "atan",
    "asin": "asin",
    "arcsin": "asin",
    "acos": "acos",
    "arccos": "acos",
    "abs": "abs",
    "fabs": "abs",
    "floor": "floor",
    "ceil": "ceil",
    "sign": "sign",
    "erf": "erf",
    "erfc": "erfc",
    "isnan": "isnan",
    "isinf": "isinf",
    "isfinite": "isfinite",
    "logical_not": "logical_not",
}

_BINARY_FN_MAP = {
    "min": "min",
    "minimum": "min",
    "fmin": "min",
    "max": "max",
    "maximum": "max",
    "fmax": "max",
    "pow": "pow",
    "power": "pow",
    "fmod": "fmod",
    "atan2": "atan2",
    "arctan2": "atan2",
    "copysign": "copysign",
    "hypot": "hypot",
    "logical_and": "logical_and",
    "logical_or": "logical_or",
    "time_mod": "time_mod",
}

_TERNARY_FN_MAP = {
    "where": "where",
    "clip": "clip",
}

_BINOP_SYMBOLS = {
    ast.Add: "+",
    ast.Sub: "-",
    ast.Mult: "*",
    ast.Div: "/",
    ast.Pow: "**",
}

_CMP_SYMBOLS = {
    ast.Lt: "<",
    ast.LtE: "<=",
    ast.Gt: ">",
    ast.GtE: ">=",
    ast.Eq: "==",
    ast.NotEq: "!=",
}

_INDEXED_IDENT_RE = re.compile(r"^(c|lc)_(0|[1-9]\d*)$", re.ASCII)
_LOG2_E_INV = 0.6931471805599453


def _is_atomic_node(node: ast.AST) -> bool:
    return isinstance(node, (ast.Name, ast.Constant))


def _unwrap_call_name(node: ast.Call) -> str:
    """Extract and validate the function name of a Call AST node."""
    if node.keywords:
        raise ValueError("keyword arguments are not supported in dfun expressions")
    if any(isinstance(a, ast.Starred) for a in node.args):
        raise ValueError("starred arguments are not supported in dfun expressions")
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        cur = node.func.value
        parts = []
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if (
            isinstance(cur, ast.Name)
            and cur.id in _ALLOWED_RECEIVERS
            and all(p in _ALLOWED_RECEIVERS for p in parts)
        ):
            return node.func.attr
        raise ValueError(
            f"unsupported method call receiver for {node.func.attr!r}"
        )
    raise ValueError("unsupported callable expression in dfun")


def _parse_indexed_slot(name: str) -> Optional[Tuple[str, int]]:
    m = _INDEXED_IDENT_RE.match(name)
    if not m:
        return None
    return m.group(1), int(m.group(2))


MAX_AST_DEPTH = 128
MAX_TEMP_INTERMEDIATES = 4096
MAX_HELPER_CALLS = 1024


def _try_fold_const_complex(node: ast.AST, depth: int = 0) -> Optional[complex]:
    """Evaluate a constant-only numeric/complex AST subtree, or return None."""
    if depth > MAX_AST_DEPTH:
        return None
    if isinstance(node, ast.Constant):
        v = node.value
        if isinstance(v, bool) or not isinstance(v, (int, float, complex)):
            return None
        return complex(v)
    if isinstance(node, ast.Attribute) and node.attr in ("real", "imag"):
        inner = _try_fold_const_complex(node.value, depth + 1)
        if inner is None:
            return None
        return complex(inner.real if node.attr == "real" else inner.imag, 0.0)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        inner = _try_fold_const_complex(node.operand, depth + 1)
        if inner is None:
            return None
        return inner if isinstance(node.op, ast.UAdd) else -inner
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
        left = _try_fold_const_complex(node.left, depth + 1)
        right = _try_fold_const_complex(node.right, depth + 1)
        if left is None or right is None:
            return None
        try:
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            return left / right
        except (ZeroDivisionError, OverflowError) as exc:
            raise ValueError(f"invalid constant complex arithmetic in dfun: {exc}") from exc
    return None


class _ExprNormalizer(ast.NodeVisitor):
    """Translate Python/NumPy expression ASTs to canonical ExprVm strings."""

    def __init__(
        self,
        known_names: set,
        helpers: dict,
        temp_intermediates: list,
        counter_box: list,
        *,
        name_subst: Optional[dict] = None,
        const_inline: Optional[dict] = None,
        shadowed_consts: Optional[set] = None,
        active_helpers: Optional[set] = None,
        ast_depth: int = 0,
        helper_calls_box: Optional[list] = None,
        model_name: str = "",
        expr_key: str = "",
        coupling_terms: Tuple[str, ...] = (),
        cvar_indices: Tuple[int, ...] = (),
        base_name_subst: Optional[dict] = None,
        base_known: Optional[set] = None,
        base_const_inline: Optional[dict] = None,
        base_shadowed_consts: Optional[set] = None,
        reserved_names: Optional[set] = None,
    ):
        self.known_names = set(known_names)
        self.base_known = set(base_known) if base_known is not None else set(self.known_names)
        self.helpers = helpers
        self.temp_intermediates = temp_intermediates
        self.counter_box = counter_box
        self.name_subst = dict(name_subst) if name_subst else {}
        self.base_name_subst = (
            dict(base_name_subst) if base_name_subst is not None else dict(self.name_subst)
        )
        self.reserved_names = set(reserved_names) if reserved_names else set()
        self.const_inline = dict(const_inline) if const_inline else {}
        self.base_const_inline = (
            dict(base_const_inline) if base_const_inline is not None else dict(self.const_inline)
        )
        self.shadowed_consts = set(shadowed_consts) if shadowed_consts else set()
        self.base_shadowed_consts = (
            set(base_shadowed_consts) if base_shadowed_consts is not None else set(self.shadowed_consts)
        )
        self.active_helpers = set(active_helpers) if active_helpers else set()
        self.ast_depth = ast_depth
        self.helper_calls_box = (
            helper_calls_box if helper_calls_box is not None else [0]
        )
        self.model_name = str(model_name)
        self.expr_key = str(expr_key)
        self.coupling_terms = tuple(coupling_terms)
        self.cvar_indices = tuple(cvar_indices)
        self.used_cvar_slots: set = set()
        self.used_lc_slots: set = set()
        self.used_local_coupling = False

    def _context_prefix(self) -> str:
        if self.model_name and self.expr_key:
            return f"{self.model_name}.{self.expr_key}: "
        if self.model_name:
            return f"{self.model_name}: "
        if self.expr_key:
            return f"{self.expr_key}: "
        return ""

    def _format_unknown_name_error(self, name: str) -> str:
        prefix = self._context_prefix()
        candidates = sorted(
            self.known_names
            | set(self.const_inline)
            | set(self.name_subst)
            | {"pi", "e", "t", "local_coupling"}
        )
        if self.cvar_indices:
            candidates.extend(f"c_{i}" for i in range(len(self.cvar_indices)))
        matches = difflib.get_close_matches(name, candidates, n=3, cutoff=0.55)
        hint_parts = []
        if matches:
            hint_parts.append(f"Did you mean {', '.join(repr(m) for m in matches)}?")
        if name == "coupling":
            cpl_desc = ", ".join(repr(c) for c in self.coupling_terms) if self.coupling_terms else "'c_0'"
            hint_parts.append(f"Use coupling[0] or {cpl_desc} (indexed slots 'c_0', 'c_1', ...).")
        else:
            cpl_hint = []
            if self.coupling_terms:
                cpl_hint.extend(repr(c) for c in self.coupling_terms)
            n_slots = max(len(self.cvar_indices), len(self.coupling_terms), 1)
            cpl_hint.extend(repr(f"c_{i}") for i in range(n_slots))
            hint_parts.append(f"Available coupling: {', '.join(cpl_hint)}; time: 't'.")
        return f"{prefix}unknown identifier {name!r} in dfun expression. {' '.join(hint_parts)}"

    def visit(self, node):
        self.ast_depth += 1
        if self.ast_depth > MAX_AST_DEPTH:
            raise ValueError(
                f"dfun expression exceeds maximum AST nesting depth ({MAX_AST_DEPTH})"
            )
        try:
            return super().visit(node)
        finally:
            self.ast_depth -= 1

    def emit_temp(self, expr_str: str) -> str:
        if len(self.temp_intermediates) >= MAX_TEMP_INTERMEDIATES:
            raise ValueError(
                "dfun expression exceeds maximum expanded intermediate count "
                f"({MAX_TEMP_INTERMEDIATES})"
            )
        reserved = (
            self.known_names
            | self.reserved_names
            | set(self.helpers)
            | set(self.name_subst)
            | set(self.name_subst.values())
            | set(self.const_inline)
            | {k for k, _ in self.temp_intermediates}
            | {"pi", "e", "t"}
        )
        idx = self.counter_box[0]
        tmp = f"_tvb_tmp_{idx}"
        while tmp in reserved:
            idx += 1
            tmp = f"_tvb_tmp_{idx}"
        self.counter_box[0] = idx + 1
        self.temp_intermediates.append((tmp, expr_str))
        return tmp

    def normalize(self, expr: str) -> str:
        cleaned = str(expr).replace("_{m}", "_m").strip()
        if not cleaned:
            raise ValueError("empty dfun expression")
        tree = ast.parse(cleaned, mode="eval")
        return self.visit(tree.body)

    def generic_visit(self, node):
        raise ValueError(
            f"{self._context_prefix()}unsupported AST node {type(node).__name__} in dfun expression. "
            "Supported syntax: arithmetic (+, -, *, /, **, %, //), comparisons, boolean ops, "
            "ternary (a if cond else b), indexing (coupling[i], p[0]), and math/np/where/clip/time_mod calls."
        )

    def visit_Constant(self, node: ast.Constant) -> str:
        v = node.value
        if isinstance(v, bool):
            return "1.0" if v else "0.0"
        if isinstance(v, (int, float)):
            fv = float(v)
            if not math.isfinite(fv):
                raise ValueError(f"non-finite numeric constant {v!r} in dfun")
            return repr(0.0 if math.isclose(fv, 0.0, abs_tol=0.0) else fv)
        if isinstance(v, complex):
            raise ValueError(
                f"{self._context_prefix()}complex literal {v!r} is not supported in ExprVm dfun "
                "expressions; extract .real or .imag on constant complex expressions."
            )
        raise ValueError(f"unsupported constant {v!r} in dfun")

    def visit_Name(self, node: ast.Name) -> str:
        n = node.id
        if n in self.name_subst:
            val = self.name_subst[n]
            if val == "lc_0":
                self.used_lc_slots.add(0)
            return val
        if n in self.const_inline:
            return self.const_inline[n]
        if n == "local_coupling" and n not in self.known_names:
            self.used_local_coupling = True
            self.used_lc_slots.add(0)
            return "lc_0"
        if n in self.known_names or n in ("pi", "e", "t"):
            return n
        slot = _parse_indexed_slot(n)
        if slot is not None:
            kind, idx = slot
            if kind == "c":
                self.used_cvar_slots.add(idx)
            else:
                self.used_lc_slots.add(idx)
            return n
        raise ValueError(self._format_unknown_name_error(n))

    def visit_Attribute(self, node: ast.Attribute) -> str:
        base = node.value
        if isinstance(base, ast.Name) and base.id in ("math", "np", "numpy"):
            if node.attr == "pi":
                return repr(math.pi) if "pi" in self.shadowed_consts else "pi"
            if node.attr == "e":
                return repr(math.e) if "e" in self.shadowed_consts else "e"
        if node.attr in ("real", "imag"):
            cval = _try_fold_const_complex(base)
            if cval is not None:
                fr, fi = float(cval.real), float(cval.imag)
                if not (math.isfinite(fr) and math.isfinite(fi)):
                    raise ValueError(
                        f"{self._context_prefix()}non-finite complex constant {cval!r} in dfun"
                    )
                fv = fr if node.attr == "real" else fi
                return repr(0.0 if math.isclose(fv, 0.0, abs_tol=0.0) else fv)
            raise ValueError(
                f"{self._context_prefix()}non-constant complex attribute '.{node.attr}' is not "
                "supported in ExprVm dfun expressions; only constant complex literal "
                ".real/.imag folding is supported."
            )
        raise ValueError(f"{self._context_prefix()}unsupported attribute {ast.dump(node)} in dfun")

    def visit_Subscript(self, node: ast.Subscript) -> str:
        slc = node.slice
        if isinstance(slc, ast.Constant) and isinstance(slc.value, int) and not isinstance(slc.value, bool):
            idx = int(slc.value)
            if isinstance(node.value, ast.Name) and node.value.id in ("coupling", "local_coupling"):
                if idx < 0:
                    raise ValueError(
                        f"{self._context_prefix()}{node.value.id}[{idx}] requires a non-negative integer index"
                    )
                if node.value.id == "coupling" and node.value.id not in self.known_names:
                    self.used_cvar_slots.add(idx)
                    return f"c_{idx}"
                if node.value.id == "local_coupling" and node.value.id not in self.known_names:
                    self.used_local_coupling = True
                    self.used_lc_slots.add(idx)
                    return f"lc_{idx}"
            if idx == 0:
                return self.visit(node.value)
        raise ValueError(
            f"{self._context_prefix()}unsupported subscript {ast.dump(node.slice)}; "
            "use [0] for parameters or non-negative integer index for coupling[i]/local_coupling[i]"
        )

    def visit_UnaryOp(self, node: ast.UnaryOp) -> str:
        operand = self.visit(node.operand)
        if isinstance(node.op, ast.UAdd):
            return f"({operand})"
        if isinstance(node.op, ast.USub):
            return f"(-{operand})"
        if isinstance(node.op, ast.Not):
            return f"(not {operand})"
        if isinstance(node.op, ast.Invert):
            raise ValueError(
                f"{self._context_prefix()}unsupported bitwise unary operator Invert (~); "
                "use 'not' for boolean negation."
            )
        raise ValueError(
            f"{self._context_prefix()}unsupported unary operator {type(node.op).__name__}; "
            "use +, -, or not."
        )

    def _emit_mod(self, left_node: ast.AST, right_node: ast.AST) -> str:
        l_str = self.visit(left_node)
        r_str = self.visit(right_node)
        a_ref = l_str if _is_atomic_node(left_node) else self.emit_temp(l_str)
        b_ref = r_str if _is_atomic_node(right_node) else self.emit_temp(r_str)
        rem = self.emit_temp(f"fmod({a_ref}, {b_ref})")
        cond = f"(({rem} != 0.0) and (({rem} < 0.0) != ({b_ref} < 0.0)))"
        return f"where({cond}, ({rem} + {b_ref}), {rem})"

    def visit_BinOp(self, node: ast.BinOp) -> str:
        op_type = type(node.op)
        if op_type is ast.Mod:
            return self._emit_mod(node.left, node.right)
        l_str = self.visit(node.left)
        r_str = self.visit(node.right)
        if op_type is ast.FloorDiv:
            return f"floor(({l_str}) / ({r_str}))"
        if op_type in (ast.BitAnd, ast.BitOr):
            sym_b = "&" if op_type is ast.BitAnd else "|"
            op_kw = "and" if op_type is ast.BitAnd else "or"
            raise ValueError(
                f"{self._context_prefix()}unsupported bitwise operator {op_type.__name__} ({sym_b}); "
                f"use '{op_kw}' for boolean logic."
            )
        sym = _BINOP_SYMBOLS.get(op_type)
        if sym is None:
            raise ValueError(
                f"{self._context_prefix()}unsupported binary operator {op_type.__name__}; "
                "use +, -, *, /, **, %, or //."
            )
        return f"({l_str} {sym} {r_str})"

    def visit_BoolOp(self, node: ast.BoolOp) -> str:
        joiner = " and " if isinstance(node.op, ast.And) else " or "
        parts = [f"({self.visit(v)})" for v in node.values]
        return "(" + joiner.join(parts) + ")"

    def visit_Compare(self, node: ast.Compare) -> str:
        cur_node = node.left
        cur_str = self.visit(cur_node)
        clauses = []
        n_ops = len(node.ops)
        for idx, (op, comp) in enumerate(zip(node.ops, node.comparators)):
            sym = _CMP_SYMBOLS.get(type(op))
            if sym is None:
                raise ValueError(
                    f"{self._context_prefix()}unsupported comparison {type(op).__name__}; "
                    "use <, <=, >, >=, ==, or !=."
                )
            rhs_str = self.visit(comp)
            if idx < n_ops - 1 and not _is_atomic_node(comp):
                rhs_str = self.emit_temp(rhs_str)
            clauses.append(f"({cur_str} {sym} {rhs_str})")
            cur_str = rhs_str
        return clauses[0] if len(clauses) == 1 else "(" + " and ".join(clauses) + ")"

    def visit_IfExp(self, node: ast.IfExp) -> str:
        cond = self.visit(node.test)
        t_val = self.visit(node.body)
        f_val = self.visit(node.orelse)
        return f"where({cond}, {t_val}, {f_val})"

    def _inline_helper(self, fname: str, arg_nodes: list) -> str:
        if fname in self.active_helpers:
            raise ValueError(f"recursive dfun_helpers cycle detected at {fname!r}")
        if self.helper_calls_box[0] >= MAX_HELPER_CALLS:
            raise ValueError(
                f"dfun expression exceeds maximum helper call expansion ({MAX_HELPER_CALLS})"
            )
        self.helper_calls_box[0] += 1
        arg_names, body_expr = self.helpers[fname]
        if len(arg_nodes) != len(arg_names):
            raise ValueError(
                f"helper {fname}() expects {len(arg_names)} argument(s), "
                f"got {len(arg_nodes)}"
            )
        # Lexical scoping: build callee scope from base bindings plus callee args only.
        sub_map = dict(self.base_name_subst)
        for aname, anode in zip(arg_names, arg_nodes):
            val_s = self.visit(anode)
            sub_map[aname] = val_s if _is_atomic_node(anode) else self.emit_temp(val_s)
        arg_set = set(arg_names)
        sub_const = {k: v for k, v in self.base_const_inline.items() if k not in arg_set}
        sub_shadow = self.base_shadowed_consts | arg_set
        sub_known = self.base_known | arg_set
        sub_norm = _ExprNormalizer(
            sub_known,
            self.helpers,
            self.temp_intermediates,
            self.counter_box,
            name_subst=sub_map,
            const_inline=sub_const,
            shadowed_consts=sub_shadow,
            active_helpers=self.active_helpers | {fname},
            ast_depth=self.ast_depth,
            helper_calls_box=self.helper_calls_box,
            model_name=self.model_name,
            expr_key=f"{self.expr_key}->{fname}" if self.expr_key else fname,
            coupling_terms=self.coupling_terms,
            cvar_indices=self.cvar_indices,
            base_name_subst=self.base_name_subst,
            base_known=self.base_known,
            base_const_inline=self.base_const_inline,
            base_shadowed_consts=self.base_shadowed_consts,
            reserved_names=self.reserved_names,
        )
        res = sub_norm.normalize(body_expr)
        self.used_cvar_slots |= sub_norm.used_cvar_slots
        self.used_lc_slots |= sub_norm.used_lc_slots
        self.used_local_coupling = self.used_local_coupling or sub_norm.used_local_coupling
        return res

    def _normalize_special_unary(self, fname: str, arg_s: str, arg_node: ast.AST) -> str:
        if fname in ("float", "float32", "float64"):
            return f"({arg_s})"
        if fname == "exp2":
            return f"pow(2.0, {arg_s})"
        if fname == "log2":
            return f"(log({arg_s}) / {_LOG2_E_INV!r})"
        ref = arg_s if _is_atomic_node(arg_node) else self.emit_temp(arg_s)
        if fname == "square":
            return f"({ref} * {ref})"
        if fname in ("asinh", "arcsinh"):
            abs_ref = self.emit_temp(f"abs({ref})")
            mag = self.emit_temp(
                f"where({abs_ref} > 1e4, "
                f"log({abs_ref}) + 0.6931471805599453 + where({abs_ref} > 1e8, 0.0, 0.25 / ({abs_ref} * {abs_ref})), "
                f"log1p({abs_ref} + ({abs_ref} * {abs_ref}) / (1.0 + sqrt(1.0 + {abs_ref} * {abs_ref}))))"
            )
            return f"copysign({mag}, {ref})"
        if fname in ("acosh", "arccosh"):
            return (
                f"where({ref} > 1e4, "
                f"log({ref}) + 0.6931471805599453 - where({ref} > 1e8, 0.0, 0.25 / ({ref} * {ref})), "
                f"log({ref} + sqrt(({ref} - 1.0) * ({ref} + 1.0))))"
            )
        if fname in ("atanh", "arctanh"):
            return f"(0.5 * (log1p({ref}) - log1p(-({ref}))))"
        raise ValueError(f"unsupported function {fname!r}")

    def visit_Call(self, node: ast.Call) -> str:
        fname = _unwrap_call_name(node)
        if fname in self.helpers:
            return self._inline_helper(fname, list(node.args))
        args = [self.visit(a) for a in node.args]
        if fname == "time_mod":
            if len(args) == 1:
                return f"time_mod({args[0]}, 0.0)"
            if len(args) == 2:
                return f"time_mod({args[0]}, {args[1]})"
            raise ValueError(
                f"{self._context_prefix()}time_mod() expects 1 or 2 argument(s): "
                f"time_mod(period) or time_mod(period, phase), got {len(args)}. "
                "(Use time_mod instead of a synthetic clock ODE such as d(tau_ms)/dt = 1.0.)"
            )
        if fname in _UNARY_FN_MAP:
            _require_arity(fname, args, 1)
            return f"{_UNARY_FN_MAP[fname]}({args[0]})"
        if fname in _BINARY_FN_MAP:
            _require_arity(fname, args, 2)
            return f"{_BINARY_FN_MAP[fname]}({args[0]}, {args[1]})"
        if fname in _TERNARY_FN_MAP:
            _require_arity(fname, args, 3)
            return f"{_TERNARY_FN_MAP[fname]}({args[0]}, {args[1]}, {args[2]})"
        if fname in (
            "float", "float32", "float64", "exp2", "log2",
            "square", "asinh", "arcsinh", "acosh", "arccosh", "atanh", "arctanh",
        ):
            _require_arity(fname, args, 1)
            return self._normalize_special_unary(fname, args[0], node.args[0])
        raise ValueError(
            f"{self._context_prefix()}unsupported function {fname!r} in dfun expression. "
            "Supported builtins include exp, log, sqrt, sin, cos, tanh, abs, min, max, "
            "where, clip, erf, and time_mod(period[, phase])."
        )


def _require_arity(fname: str, args: list, expected: int) -> None:
    if len(args) != expected:
        raise ValueError(
            f"{fname}() expects {expected} argument(s), got {len(args)}"
        )


def _extract_and_validate_parm_names(model) -> List[str]:
    """Extract packed parameter names in canonical order and validate split consistency."""
    name = type(model).__name__
    raw_names = getattr(model, "parameter_names", None)
    has_split = (
        hasattr(model, "global_parameter_names")
        and hasattr(model, "spatial_parameter_names")
    )
    if has_split:
        combined = [str(p) for p in model.global_parameter_names] + [
            str(p) for p in model.spatial_parameter_names
        ]
        if raw_names is not None:
            parm_names = [str(p) for p in raw_names]
            if len(parm_names) != len(combined) or set(parm_names) != set(combined):
                raise ValueError(
                    f"{name}: parameter_names {parm_names} does not match "
                    f"global_parameter_names + spatial_parameter_names {combined}; "
                    "parameter packing would not match the kernel"
                )
            return parm_names
        return combined
    return [str(p) for p in (raw_names or ())]


def _validate_against_builtin(model, existing) -> None:
    """Validate parameter packing and dfun fingerprint against a built-in ModelInfo."""
    from . import _backend_models

    if existing.is_handwritten:
        return
    meta_view = {
        "n_parm": int(existing.n_parm),
        "parm_names": list(existing.parm_names),
        "signature": str(existing.kernel_def_fingerprint or existing.signature),
    }
    _backend_models.packing_parm_names(model, meta_view)
    _backend_models.check_dfun_signature(model, meta_view)


def _extract_coupling_meta(model, n_svar: int) -> Tuple[List[str], List[int], List[int]]:
    """Extract and validate coupling term names, cvar indices, and stvar indices."""
    name = type(model).__name__
    cvars = [str(c) for c in (getattr(model, "coupling_terms", None) or ())]
    cvar_raw = getattr(model, "cvar", None)
    cvar_indices = (
        [int(v) for v in np.asarray(cvar_raw).ravel()] if cvar_raw is not None else []
    )
    stvar_raw = getattr(model, "stvar", None)
    stvar_indices = (
        [int(v) for v in np.asarray(stvar_raw).ravel()]
        if stvar_raw is not None
        else list(cvar_indices)
    )
    for idx in cvar_indices:
        if idx < 0 or idx >= n_svar:
            raise ValueError(f"{name}: cvar index {idx} out of range [0, {n_svar})")
    for idx in stvar_indices:
        if idx < 0 or idx >= n_svar:
            raise ValueError(f"{name}: stvar index {idx} out of range [0, {n_svar})")
    if cvars and cvar_indices and len(cvars) != len(cvar_indices):
        warnings.warn(
            f"{name}: coupling_terms length ({len(cvars)}: {cvars}) does not match "
            f"cvar length ({len(cvar_indices)}: {cvar_indices}); extra/missing slots "
            "may cause wiring mismatches.",
            UserWarning,
            stacklevel=2,
        )
    return cvars, cvar_indices, stvar_indices


def _parse_helpers(model) -> dict:
    helpers = {}
    for hname, hargs, hexpr in (getattr(model, "dfun_helpers", None) or ()):
        arg_list = [a.strip() for a in str(hargs).split(",") if a.strip()]
        helpers[str(hname)] = (arg_list, str(hexpr))
    return helpers


def _partition_constants(
    constants_raw: dict, model_name: str, var_shadow: set, inter_names: set
) -> Tuple[Dict[str, float], Dict[str, str]]:
    """Split dfun_constants into C++ spec.constants and AST-inlined constants."""
    spec_consts: Dict[str, float] = {}
    const_inline: Dict[str, str] = {}
    for raw_k, raw_v in constants_raw.items():
        cname = str(raw_k)
        fc = dfungen._plain_scalar_const(raw_v, model_name)
        if not math.isfinite(fc):
            raise ValueError(f"{model_name}: constant {cname!r} must be finite")
        if cname in var_shadow or cname in inter_names:
            continue
        if cname in ("pi", "e"):
            const_inline[cname] = repr(fc)
        else:
            spec_consts[cname] = fc
    return spec_consts, const_inline


def _extract_bounds_lists(model, svar_names: List[str]) -> Tuple[List[float], List[float]]:
    bounds = getattr(model, "state_variable_boundaries", None) or {}
    blo, bhi = [], []
    for sv in svar_names:
        pair = bounds.get(sv)
        lo_v, hi_v = math.nan, math.nan
        if pair is not None and len(pair) >= 2:
            if pair[0] is not None and math.isfinite(float(pair[0])):
                lo_v = float(pair[0])
            if pair[1] is not None and math.isfinite(float(pair[1])):
                hi_v = float(pair[1])
        blo.append(lo_v)
        bhi.append(hi_v)
    return blo, bhi


def _build_local_coupling_sources(n_lc: int, stvar_indices: List[int]) -> list:
    if n_lc <= 0:
        return []
    src_sv = stvar_indices[0] if stvar_indices else 0
    return [
        _cpp.ir.CustomExprLocalSource(_cpp.ir.LocalSourceKind.StateVar, src_sv, -1)
        for _ in range(n_lc)
    ]


def _normalize_model_expressions(model, svar_names, parm_names, cvars):
    """Normalize intermediates and state_variable_dfuns into ExprVm strings."""
    name = type(model).__name__
    svd_raw = dict(getattr(model, "state_variable_dfuns", None) or {})
    missing_sv = [sv for sv in svar_names if sv not in svd_raw]
    if missing_sv:
        raise ValueError(
            f"{name}: state_variable_dfuns is missing state variable(s) {missing_sv}"
        )
    inter_raw = [
        (str(k), str(v)) for k, v in (getattr(model, "dfun_intermediates", None) or ())
    ]
    inter_names = {k for k, _ in inter_raw}
    var_shadow = set(svar_names) | set(parm_names) | set(cvars)
    constants_raw = dict(getattr(model, "dfun_constants", None) or {})
    spec_consts, const_inline = _partition_constants(
        constants_raw, name, var_shadow, inter_names
    )
    helpers = _parse_helpers(model)

    known = set(svar_names) | set(parm_names) | set(cvars) | set(spec_consts)
    shadowed = set(var_shadow) | set(constants_raw)
    name_subst: Dict[str, str] = {}
    out_inters: List[Tuple[str, str]] = []
    counter_box = [0]
    used_cvar_slots: set = set()
    used_lc_slots: set = set()

    cvar_raw = getattr(model, "cvar", None)
    cvar_idx_tuple = tuple(int(v) for v in np.asarray(cvar_raw).ravel()) if cvar_raw is not None else ()
    cterms_tuple = tuple(cvars)

    reserved_names = known | inter_names | set(helpers) | set(constants_raw) | {"pi", "e", "t"}
    svar_set = set(svar_names)
    parm_set = set(parm_names)
    seen_inters: set = set()
    for raw_iname, raw_iexpr in inter_raw:
        if raw_iname in var_shadow:
            if raw_iname in svar_set:
                kind = "state variable"
            elif raw_iname in parm_set:
                kind = "parameter"
            else:
                kind = "coupling term"
            raise ValueError(
                f"{name}: duplicate identifier {raw_iname!r} (intermediate collides with {kind})"
            )
        if raw_iname in seen_inters:
            raise ValueError(
                f"{name}: duplicate identifier {raw_iname!r} (intermediate)"
            )
        seen_inters.add(raw_iname)
        eff_iname = (
            f"_tvb_inter_{raw_iname}" if raw_iname in ("pi", "e") else raw_iname
        )
        norm = _ExprNormalizer(
            known, helpers, out_inters, counter_box,
            name_subst=name_subst, const_inline=const_inline, shadowed_consts=shadowed,
            model_name=name, expr_key=f"dfun_intermediates[{raw_iname!r}]",
            coupling_terms=cterms_tuple, cvar_indices=cvar_idx_tuple,
            reserved_names=reserved_names,
        )
        norm_iexpr = norm.normalize(raw_iexpr)
        used_cvar_slots |= norm.used_cvar_slots
        used_lc_slots |= norm.used_lc_slots
        out_inters.append((eff_iname, norm_iexpr))
        known.add(eff_iname)
        reserved_names.add(eff_iname)
        shadowed.add(raw_iname)
        if eff_iname != raw_iname:
            name_subst[raw_iname] = eff_iname

    dfun_exprs = []
    for sv in svar_names:
        norm = _ExprNormalizer(
            known, helpers, out_inters, counter_box,
            name_subst=name_subst, const_inline=const_inline, shadowed_consts=shadowed,
            model_name=name, expr_key=f"state_variable_dfuns[{sv!r}]",
            coupling_terms=cterms_tuple, cvar_indices=cvar_idx_tuple,
            reserved_names=reserved_names,
        )
        dfun_exprs.append(norm.normalize(svd_raw[sv]))
        used_cvar_slots |= norm.used_cvar_slots
        used_lc_slots |= norm.used_lc_slots

    return spec_consts, out_inters, dfun_exprs, used_cvar_slots, used_lc_slots


def _build_custom_expr_spec(model, svar_names, parm_names, cvars, cvar_indices, stvar_indices):
    """Build a ``_cpp.ir.CustomExprModelSpec`` from a configured TVB Model."""
    name = type(model).__name__
    spec_consts, out_inters, dfun_exprs, used_cvar, used_lc = _normalize_model_expressions(
        model, svar_names, parm_names, cvars
    )
    max_cvar_ref = (max(used_cvar) + 1) if used_cvar else 0
    n_cvar = max(len(cvar_indices), len(cvars), max_cvar_ref, 1)
    n_lc = (max(used_lc) + 1) if used_lc else 0
    lc_names = [f"lc_{i}" for i in range(n_lc)]
    lc_sources = _build_local_coupling_sources(n_lc, stvar_indices)

    default_params = [dfungen._extract_model_param_default(model, p) for p in parm_names]
    rlo, rhi = dfungen._extract_sv_ranges(model, svar_names)
    blo, bhi = _extract_bounds_lists(model, svar_names)
    nonint = set(getattr(model, "non_integrated_variables", None) or ())
    sv_mask = [0 if sv in nonint else 1 for sv in svar_names]
    raw_disc = getattr(model, "discrete_param_mask", None)
    if raw_disc is None:
        disc_mask = [0] * len(parm_names)
    else:
        disc_mask = [int(v) for v in raw_disc]
        if len(disc_mask) != len(parm_names):
            raise ValueError(
                f"{name}: discrete_param_mask length {len(disc_mask)} != {len(parm_names)} parameters"
            )

    return _cpp.ir.CustomExprModelSpec(
        name=name,
        svar_names=svar_names,
        dfun_exprs=dfun_exprs,
        parm_names=parm_names,
        cvar_names=cvars,
        cvar_indices=cvar_indices,
        stvar_indices=stvar_indices,
        n_cvar=n_cvar,
        lc_names=lc_names,
        n_lc_channels=n_lc,
        constants=spec_consts,
        intermediates=out_inters,
        default_params=default_params,
        sv_range_lo=rlo,
        sv_range_hi=rhi,
        sv_bound_lo=blo,
        sv_bound_hi=bhi,
        state_variable_mask=sv_mask,
        discrete_param_mask=disc_mask,
        local_coupling_sources=lc_sources,
        default_compensated_f32=bool(getattr(model, "default_compensated_f32", False)),
        n_modes=int(getattr(model, "number_of_modes", 1) or 1),
    )


def _f32_list_equal(a, b) -> bool:
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        xf = float(np.float32(x))
        yf = float(np.float32(y))
        if math.isnan(xf) and math.isnan(yf):
            continue
        if xf != yf:
            return False
    return True


def _observables_signature(model) -> tuple:
    obs_raw = getattr(model, "observables", None)
    if not obs_raw:
        return ()
    return tuple(sorted((str(k), str(v)) for k, v in dict(obs_raw).items()))


def _lookup_cached_expr_model(
    model_name: str,
    sig: str,
    cvar_indices: List[int],
    stvar_indices: List[int],
    *,
    sv_bound_lo: Optional[List[float]] = None,
    sv_bound_hi: Optional[List[float]] = None,
    state_variable_mask: Optional[List[int]] = None,
    discrete_param_mask: Optional[List[int]] = None,
    default_compensated_f32: Optional[bool] = None,
    n_modes: Optional[int] = None,
    observables_sig: Optional[tuple] = None,
):
    cached = _CACHE.get(model_name)
    if cached is None:
        return None
    cached_sig, cached_id = cached[0], cached[1]
    cached_obs_sig = cached[2] if len(cached) > 2 else None
    if cached_sig != sig:
        raise ValueError(
            f"{model_name}: a dfun kernel for this class name exists but was "
            f"generated from different equations (dfun fingerprint "
            f"{sig} != {cached_sig}); rename the class or clear cache"
        )
    if observables_sig is not None and cached_obs_sig is not None and cached_obs_sig != observables_sig:
        raise ValueError(f"{model_name}: observables changed for cached model")
    mi = _cpp.ir.find_model_by_id(cached_id)
    if mi is None:
        _CACHE.pop(model_name, None)
        return None
    if list(mi.cvar_indices) != cvar_indices or list(mi.stvar_indices) != stvar_indices:
        raise ValueError(f"{model_name}: coupling indices changed for cached model")
    if sv_bound_lo is not None and not _f32_list_equal(mi.sv_bound_lo, sv_bound_lo):
        raise ValueError(f"{model_name}: state_variable_boundaries (lo) changed for cached model")
    if sv_bound_hi is not None and not _f32_list_equal(mi.sv_bound_hi, sv_bound_hi):
        raise ValueError(f"{model_name}: state_variable_boundaries (hi) changed for cached model")
    if state_variable_mask is not None and [int(v) for v in mi.state_variable_mask] != [int(v) for v in state_variable_mask]:
        raise ValueError(f"{model_name}: non_integrated_variables/state_variable_mask changed for cached model")
    if discrete_param_mask is not None and [int(v) for v in mi.discrete_param_mask] != [int(v) for v in discrete_param_mask]:
        raise ValueError(f"{model_name}: discrete_param_mask changed for cached model")
    if default_compensated_f32 is not None and bool(mi.default_compensated_f32) != bool(default_compensated_f32):
        raise ValueError(f"{model_name}: default_compensated_f32 changed for cached model")
    if n_modes is not None and int(mi.n_modes) != int(n_modes):
        raise ValueError(f"{model_name}: number_of_modes changed for cached model")
    return mi


def ensure_custom_expr_model(model):
    """Ensure *model* is registered in C++ ``ModelRegistry`` and return ``ModelInfo``."""
    model_name = type(model).__name__
    if getattr(model, "dfun_mode", None) == "combined":
        raise NotImplementedError(f"CppBackend does not support {model_name}")

    existing_builtin = _cpp.ir.find_model_by_name(model_name)
    if existing_builtin is not None and existing_builtin.id < _cpp.ir.FIRST_DYNAMIC_CUSTOM_MODEL_ID:
        _validate_against_builtin(model, existing_builtin)
        return existing_builtin

    svd = getattr(model, "state_variable_dfuns", None)
    if not (isinstance(svd, dict) and svd):
        raise NotImplementedError(f"CppBackend does not support {model_name}")

    svar_names = [str(s) for s in model.state_variables]
    if not svar_names:
        raise ValueError(f"{model_name}: state_variables must be non-empty")
    parm_names = _extract_and_validate_parm_names(model)
    cvars, cvar_indices, stvar_indices = _extract_coupling_meta(model, len(svar_names))
    sig = dfungen.model_dfun_signature(model)

    blo, bhi = _extract_bounds_lists(model, svar_names)
    nonint = set(getattr(model, "non_integrated_variables", None) or ())
    sv_mask = [0 if sv in nonint else 1 for sv in svar_names]
    raw_disc = getattr(model, "discrete_param_mask", None)
    disc_mask = (
        [int(v) for v in raw_disc]
        if raw_disc is not None
        else [0] * len(parm_names)
    )
    comp_f32 = bool(getattr(model, "default_compensated_f32", False))
    n_modes = int(getattr(model, "number_of_modes", 1) or 1)
    obs_sig = _observables_signature(model)

    with _LOCK:
        mi = _lookup_cached_expr_model(
            model_name,
            sig,
            cvar_indices,
            stvar_indices,
            sv_bound_lo=blo,
            sv_bound_hi=bhi,
            state_variable_mask=sv_mask,
            discrete_param_mask=disc_mask,
            default_compensated_f32=comp_f32,
            n_modes=n_modes,
            observables_sig=obs_sig,
        )
        if mi is not None:
            return mi

        spec = _build_custom_expr_spec(
            model, svar_names, parm_names, cvars, cvar_indices, stvar_indices
        )
        try:
            mid = int(_cpp.ir.register_custom_expr_model(spec))
        except (ValueError, RuntimeError) as exc:
            raise ValueError(
                f"{model_name}: failed to register ExprVm model: {exc}"
            ) from exc
        _CACHE[model_name] = (sig, mid, obs_sig)
        mi = _cpp.ir.find_model_by_id(mid)
        if mi is None:
            raise RuntimeError(
                f"{model_name}: registered model id {mid} missing from ModelRegistry"
            )
        return mi


def clear_custom_expr_cache() -> None:
    """Clear all runtime-registered ExprVm models and the Python cache."""
    with _LOCK:
        _CACHE.clear()
        _cpp.ir.clear_custom_expr_models()


def has_custom_expr_model(name: str) -> bool:
    """Return True if *name* is registered as a runtime custom ExprVm model."""
    with _LOCK:
        cached = _CACHE.get(name)
        if cached is not None:
            if _cpp.ir.find_model_by_id(cached[1]) is not None:
                return True
            _CACHE.pop(name, None)
        mi = _cpp.ir.find_model_by_name(name)
        return mi is not None and mi.id >= _cpp.ir.FIRST_DYNAMIC_CUSTOM_MODEL_ID


def _np_erfc(x):
    try:
        from scipy.special import erfc as _sp_erfc
        return _sp_erfc(x)
    except Exception:
        return np.vectorize(math.erfc, otypes=[np.float64])(x)


def _np_erf(x):
    try:
        from scipy.special import erf as _sp_erf
        return _sp_erf(x)
    except Exception:
        return np.vectorize(math.erf, otypes=[np.float64])(x)


def _np_time_mod(per, onset=0.0, *, t_val: float = 0.0):
    per_arr = np.asarray(per, dtype=np.float64)
    onset_arr = np.asarray(onset, dtype=np.float64)
    safe_per = np.where(per_arr > 0.0, per_arr, 1.0)
    mod_val = (float(t_val) - onset_arr) % safe_per
    res = np.where(per_arr > 0.0, mod_val, 0.0)
    return float(res) if res.ndim == 0 else res


def _build_numpy_math_ns(t_val: float) -> Dict[str, object]:
    return {
        "exp": np.exp,
        "log": np.log,
        "log10": np.log10,
        "log1p": np.log1p,
        "expm1": np.expm1,
        "sqrt": np.sqrt,
        "cbrt": np.cbrt,
        "sin": np.sin,
        "cos": np.cos,
        "tan": np.tan,
        "tanh": np.tanh,
        "sinh": np.sinh,
        "cosh": np.cosh,
        "atan": np.arctan,
        "asin": np.arcsin,
        "acos": np.arccos,
        "abs": np.abs,
        "floor": np.floor,
        "ceil": np.ceil,
        "sign": np.sign,
        "erf": _np_erf,
        "erfc": _np_erfc,
        "isnan": np.isnan,
        "isinf": np.isinf,
        "isfinite": np.isfinite,
        "logical_not": np.logical_not,
        "min": np.minimum,
        "max": np.maximum,
        "pow": np.power,
        "fmod": np.fmod,
        "atan2": np.arctan2,
        "copysign": np.copysign,
        "hypot": np.hypot,
        "logical_and": np.logical_and,
        "logical_or": np.logical_or,
        "where": np.where,
        "clip": np.clip,
        "time_mod": lambda per, onset=0.0: _np_time_mod(per, onset, t_val=t_val),
    }


def _np_ieee_div(a, b):
    dt = np.complex128 if (np.iscomplexobj(a) or np.iscomplexobj(b)) else np.float64
    return np.true_divide(np.asanyarray(a, dtype=dt), np.asanyarray(b, dtype=dt))


_NUMPY_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: _np_ieee_div,
    ast.Pow: np.power,
}

_NUMPY_CMPOPS = {
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
}


def _eval_normalized_node(node: ast.AST, ns: dict, fns: dict):
    """Evaluate a canonicalized ExprVm AST node with vectorized NumPy semantics."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return ns[node.id]
    if isinstance(node, ast.UnaryOp):
        val = _eval_normalized_node(node.operand, ns, fns)
        if isinstance(node.op, ast.UAdd):
            return val
        if isinstance(node.op, ast.USub):
            return -val
        return np.logical_not(val)
    if isinstance(node, ast.BinOp):
        left = _eval_normalized_node(node.left, ns, fns)
        right = _eval_normalized_node(node.right, ns, fns)
        return _NUMPY_BINOPS[type(node.op)](left, right)
    if isinstance(node, ast.BoolOp):
        acc = _eval_normalized_node(node.values[0], ns, fns)
        comb = np.logical_and if isinstance(node.op, ast.And) else np.logical_or
        for v in node.values[1:]:
            acc = comb(acc, _eval_normalized_node(v, ns, fns))
        return acc
    if isinstance(node, ast.Compare):
        left = _eval_normalized_node(node.left, ns, fns)
        acc = None
        for op, comp in zip(node.ops, node.comparators):
            right = _eval_normalized_node(comp, ns, fns)
            cur = _NUMPY_CMPOPS[type(op)](left, right)
            acc = cur if acc is None else np.logical_and(acc, cur)
            left = right
        return acc
    if isinstance(node, ast.Call):
        fname = node.func.id
        args = [_eval_normalized_node(a, ns, fns) for a in node.args]
        return fns[fname](*args)
    raise ValueError(f"Unsupported normalized AST node: {type(node).__name__}")


def _populate_eval_namespace(
    model,
    spec_consts: dict,
    state_variables,
    coupling,
    local_coupling,
    t_ms: float,
    cvars: List[str],
    used_cvar_slots: set,
    used_lc_slots: set,
    parm_names: List[str],
) -> dict:
    ns: dict = {"pi": math.pi, "e": math.e, "t": float(t_ms)}
    for k, v in spec_consts.items():
        ns[k] = float(v)
    for pname in parm_names:
        if hasattr(model, pname):
            arr = np.asarray(getattr(model, pname))
            ns[pname] = arr.item() if arr.size == 1 else arr
    state_arr = np.asarray(state_variables, dtype=np.float64)
    for idx, sv in enumerate(getattr(model, "state_variables", ())):
        ns[str(sv)] = state_arr[idx]
    zero_template = np.zeros_like(state_arr[0], dtype=np.float64)
    _populate_coupling_ns(ns, coupling, cvars, used_cvar_slots, zero_template)
    _populate_local_coupling_ns(ns, local_coupling, used_lc_slots, zero_template)
    return ns


def _populate_coupling_ns(ns: dict, coupling, cvars: List[str], used_slots: set, zero_template: np.ndarray) -> None:
    if coupling is None or (np.ndim(coupling) == 0 and float(coupling) == 0.0):
        n_slots = max(len(cvars), (max(used_slots) + 1) if used_slots else 0, 1)
        for idx in range(n_slots):
            ns[f"c_{idx}"] = zero_template
            if idx < len(cvars):
                ns[cvars[idx]] = zero_template
        return
    c_arr = np.asarray(coupling, dtype=np.float64)
    if c_arr.ndim == 0:
        c_arr = c_arr.reshape(1)
    for idx in range(c_arr.shape[0]):
        ns[f"c_{idx}"] = c_arr[idx]
        if idx < len(cvars):
            ns[cvars[idx]] = c_arr[idx]
    for idx in used_slots:
        ns.setdefault(f"c_{idx}", zero_template)


def _populate_local_coupling_ns(ns: dict, local_coupling, used_lc_slots: set, zero_template: np.ndarray) -> None:
    if local_coupling is None:
        ns["lc_0"] = zero_template
        for idx in used_lc_slots:
            ns.setdefault(f"lc_{idx}", zero_template)
        return
    lc_arr = np.asarray(local_coupling, dtype=np.float64)
    if lc_arr.ndim == 0:
        ns["lc_0"] = lc_arr.item()
        for idx in used_lc_slots:
            ns.setdefault(f"lc_{idx}", lc_arr.item())
        return
    if lc_arr.ndim >= 2 and lc_arr.shape[0] >= 1:
        for idx in range(lc_arr.shape[0]):
            ns[f"lc_{idx}"] = lc_arr[idx]
    else:
        ns["lc_0"] = lc_arr
    for idx in used_lc_slots:
        ns.setdefault(f"lc_{idx}", zero_template)


def compile_python_dfun(model) -> Callable:
    """Synthesize a vectorized NumPy ``dfun`` callable from ``state_variable_dfuns``."""
    svar_names = [str(s) for s in model.state_variables]
    parm_names = _extract_and_validate_parm_names(model)
    cvars = [str(c) for c in (getattr(model, "coupling_terms", None) or ())]
    spec_consts, out_inters, dfun_exprs, used_cvar, used_lc = _normalize_model_expressions(
        model, svar_names, parm_names, cvars
    )
    inter_asts = [(name, ast.parse(expr, mode="eval").body) for name, expr in out_inters]
    dfun_asts = [ast.parse(expr, mode="eval").body for expr in dfun_exprs]
    # Prune dead intermediates so unused divide-by-zero intermediates match C++ ExprVm.
    inter_deps = {
        iname: {nd.id for nd in ast.walk(iast) if isinstance(nd, ast.Name)}
        for iname, iast in inter_asts
    }
    needed_inters: set = set()
    stack = [nd.id for dast in dfun_asts for nd in ast.walk(dast) if isinstance(nd, ast.Name)]
    while stack:
        sym = stack.pop()
        if sym in inter_deps and sym not in needed_inters:
            needed_inters.add(sym)
            stack.extend(inter_deps[sym])
    live_inter_asts = [(iname, iast) for iname, iast in inter_asts if iname in needed_inters]

    lc_spec = dfungen._LOCAL_COUPLING_SPEC.get(type(model).__name__) or {}
    lc_n_ch = int(lc_spec.get("n_channels", 0) or 0)
    eff_used_lc = set(used_lc) | set(range(lc_n_ch))
    lc_add_cvar = [
        (int(slot), ast.parse(str(expr), mode="eval").body)
        for slot, expr in (lc_spec.get("add_cvar") or {}).items()
    ]
    lc_add_param = [
        (str(pname), ast.parse(str(expr), mode="eval").body)
        for pname, expr in (lc_spec.get("add_param") or {}).items()
    ]
    lc_post_dx = [
        (svar_names.index(str(sv)), ast.parse(str(expr), mode="eval").body)
        for sv, expr in (lc_spec.get("post_add_dx") or {}).items()
        if str(sv) in svar_names
    ]

    def _synthesized_dfun(state_variables, coupling=None, local_coupling=0.0, t_ms=0.0):
        t_val = float(t_ms)
        fns = _build_numpy_math_ns(t_val)
        ns = _populate_eval_namespace(
            model, spec_consts, state_variables, coupling, local_coupling, t_val,
            cvars, used_cvar, eff_used_lc, parm_names,
        )
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            for slot, lc_ast in lc_add_cvar:
                delta_lc = _eval_normalized_node(lc_ast, ns, fns)
                cvar_name = cvars[slot] if slot < len(cvars) else None
                if cvar_name is not None:
                    ns[cvar_name] = ns[cvar_name] + delta_lc
                slot_name = f"c_{slot}"
                if slot_name in ns and slot_name != cvar_name:
                    ns[slot_name] = ns[slot_name] + delta_lc
            for pname, lc_ast in lc_add_param:
                if pname in ns:
                    ns[pname] = ns[pname] + _eval_normalized_node(lc_ast, ns, fns)
            for iname, iast in live_inter_asts:
                ns[iname] = _eval_normalized_node(iast, ns, fns)
            state_arr = np.asarray(state_variables, dtype=np.float64)
            out = np.empty_like(state_arr, dtype=np.float64)
            for idx, dast in enumerate(dfun_asts):
                out[idx] = np.real(_eval_normalized_node(dast, ns, fns))
            for idx, dx_ast in lc_post_dx:
                out[idx] = out[idx] + np.real(_eval_normalized_node(dx_ast, ns, fns))
        return out

    return _synthesized_dfun


def compute_model_observables(
    model,
    state: np.ndarray,
    coupling: Optional[np.ndarray] = None,
    *,
    local_coupling=0.0,
    t_ms: float = 0.0,
) -> Dict[str, np.ndarray]:
    """Evaluate declarative ``model.observables`` reusing ``_ExprNormalizer`` and ``dfun_intermediates``."""
    obs_spec = getattr(model, "observables", None)
    if not obs_spec:
        return {}
    model_name = type(model).__name__
    svar_names = [str(s) for s in getattr(model, "state_variables", ())]
    parm_names = [str(p) for p in (getattr(model, "parameter_names", None) or ())]
    cvars = [str(c) for c in (getattr(model, "coupling_terms", None) or ())]
    cvar_raw = getattr(model, "cvar", None)
    cvar_idx_tuple = tuple(int(v) for v in np.asarray(cvar_raw).ravel()) if cvar_raw is not None else ()
    inter_raw = [(str(k), str(v)) for k, v in (getattr(model, "dfun_intermediates", None) or ())]
    inter_names = {k for k, _ in inter_raw}
    var_shadow = set(svar_names) | set(parm_names) | set(cvars)
    constants_raw = dict(getattr(model, "dfun_constants", None) or {})
    spec_consts, const_inline = _partition_constants(constants_raw, model_name, var_shadow, inter_names)
    helpers = _parse_helpers(model)

    known = set(svar_names) | set(parm_names) | set(cvars) | set(spec_consts)
    shadowed = set(var_shadow) | set(constants_raw)
    name_subst: Dict[str, str] = {}
    out_inters: List[Tuple[str, str]] = []
    counter_box = [0]
    used_cvar_slots: set = set()
    used_lc_slots: set = set()
    for raw_iname, raw_iexpr in inter_raw:
        eff_iname = f"_tvb_inter_{raw_iname}" if raw_iname in ("pi", "e") else raw_iname
        norm = _ExprNormalizer(
            known, helpers, out_inters, counter_box,
            name_subst=name_subst, const_inline=const_inline, shadowed_consts=shadowed,
            model_name=model_name, expr_key=f"dfun_intermediates[{raw_iname!r}]",
            coupling_terms=tuple(cvars), cvar_indices=cvar_idx_tuple,
        )
        norm_iexpr = norm.normalize(raw_iexpr)
        used_cvar_slots |= norm.used_cvar_slots
        used_lc_slots |= norm.used_lc_slots
        out_inters.append((eff_iname, norm_iexpr))
        known.add(eff_iname)
        shadowed.add(raw_iname)
        if eff_iname != raw_iname:
            name_subst[raw_iname] = eff_iname

    obs_exprs: List[Tuple[str, str]] = []
    for raw_ok, raw_oexpr in dict(obs_spec).items():
        norm = _ExprNormalizer(
            known, helpers, out_inters, counter_box,
            name_subst=name_subst, const_inline=const_inline, shadowed_consts=shadowed,
            model_name=model_name, expr_key=f"observables[{raw_ok!r}]",
            coupling_terms=tuple(cvars), cvar_indices=cvar_idx_tuple,
        )
        obs_exprs.append((str(raw_ok), norm.normalize(str(raw_oexpr))))
        used_cvar_slots |= norm.used_cvar_slots
        used_lc_slots |= norm.used_lc_slots

    t_val = float(t_ms)
    fns = _build_numpy_math_ns(t_val)
    ns = _populate_eval_namespace(
        model, spec_consts, state, coupling, local_coupling, t_val,
        cvars, used_cvar_slots, used_lc_slots, parm_names,
    )
    for iname, iexpr in out_inters:
        ns[iname] = _eval_normalized_node(ast.parse(iexpr, mode="eval").body, ns, fns)
    return {
        oname: np.asarray(_eval_normalized_node(ast.parse(oexpr, mode="eval").body, ns, fns))
        for oname, oexpr in obs_exprs
    }


__all__ = [
    "ensure_custom_expr_model",
    "clear_custom_expr_cache",
    "has_custom_expr_model",
    "compile_python_dfun",
    "compute_model_observables",
]

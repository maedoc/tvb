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
# This program is free software: you can redistribute it and/or modify it under the
# terms of the GNU General Public License as published by the Free Software Foundation,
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

"""Declarative expression-based neural mass model base class and factory.

``ExprModel`` provides a single-source-of-truth alternative to writing
duplicate string equations (for C++ ``ExprVm``) and NumPy ``dfun()`` methods.
Subclasses only declare ``state_variable_dfuns`` (and optionally
``dfun_intermediates``, ``dfun_helpers``, ``dfun_constants``, ``observables``);
Python ``dfun()`` is synthesized automatically from the normalized expression
AST inherited from :class:`~tvb.simulator.models.base.Model`.
"""

from __future__ import annotations

import hashlib
import json
import re
import warnings
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np

from tvb.basic.neotraits.api import Final, List, NArray, Range

from .base import Model


def _build_param_trait(pname: str, spec: Any) -> NArray:
    """Convert a concise parameter specification into a NeoTraits ``NArray``."""
    if isinstance(spec, NArray):
        return spec
    if isinstance(spec, dict):
        default_val = np.atleast_1d(np.asarray(spec["default"], dtype=float))
        lo = spec.get("lo")
        hi = spec.get("hi")
        step = spec.get("step")
        label = spec.get("label", pname)
        doc = spec.get("doc", "")
        domain = Range(lo=float(lo), hi=float(hi), step=step) if lo is not None and hi is not None else None
        return NArray(label=label, default=default_val, domain=domain, doc=doc)
    if isinstance(spec, tuple):
        if len(spec) == 3:
            val, lo, hi = spec
            return NArray(
                label=pname,
                default=np.atleast_1d(np.asarray(val, dtype=float)),
                domain=Range(lo=float(lo), hi=float(hi)),
            )
        if len(spec) == 4:
            val, lo, hi, step = spec
            return NArray(
                label=pname,
                default=np.atleast_1d(np.asarray(val, dtype=float)),
                domain=Range(lo=float(lo), hi=float(hi), step=float(step)),
            )
        raise ValueError(
            f"Parameter {pname!r} tuple spec must have length 3 (default, lo, hi) "
            f"or 4 (default, lo, hi, step), got {len(spec)}"
        )
    return NArray(label=pname, default=np.atleast_1d(np.asarray(spec, dtype=float)))


def _normalize_sv_ranges(
    state_vars: Sequence[str],
    ranges: Optional[Mapping[str, Sequence[float]]],
) -> Dict[str, np.ndarray]:
    """Normalize ``state_variable_range`` entries to 2-element float64 arrays."""
    out: Dict[str, np.ndarray] = {}
    src = dict(ranges or {})
    for sv in state_vars:
        if sv in src:
            pair = src[sv]
            if len(pair) != 2:
                raise ValueError(f"Range for state variable {sv!r} must have 2 elements, got {pair!r}")
            out[sv] = np.array([float(pair[0]), float(pair[1])], dtype=np.float64)
        else:
            out[sv] = np.array([-1.0, 1.0], dtype=np.float64)
    return out


def _normalize_sv_boundaries(
    boundaries: Optional[Mapping[str, Sequence[Optional[float]]]],
) -> Optional[Dict[str, np.ndarray]]:
    """Normalize optional ``state_variable_boundaries`` mapping."""
    if not boundaries:
        return None
    out: Dict[str, np.ndarray] = {}
    for sv, pair in boundaries.items():
        if len(pair) != 2:
            raise ValueError(f"Boundary for state variable {sv!r} must have 2 elements, got {pair!r}")
        lo = None if pair[0] is None else float(pair[0])
        hi = None if pair[1] is None else float(pair[1])
        out[str(sv)] = np.array([lo, hi], dtype=object if (lo is None or hi is None) else np.float64)
    return out


def _hash_equation_spec(
    state_vars: Sequence[str],
    parm_names: Sequence[str],
    eq_map: Mapping[str, str],
    inter_list: Sequence[Tuple[str, str]],
    cvar_list: Sequence[int],
    coupling_terms_list: Sequence[str],
    constants_map: Mapping[str, float],
    helpers_list: Sequence[Tuple[str, str, str]],
    *,
    boundaries: Optional[Mapping[str, np.ndarray]] = None,
    observables: Optional[Mapping[str, str]] = None,
    stvar_list: Optional[Sequence[int]] = None,
    number_of_modes: int = 1,
    non_integrated_variables: Optional[Sequence[str]] = None,
    default_compensated_f32: bool = False,
) -> str:
    """Compute a short deterministic content hash for ``auto_hash_name=True``."""
    bounds_payload = (
        {
            str(k): [None if v is None else float(v) for v in pair]
            for k, pair in sorted(boundaries.items())
        }
        if boundaries is not None
        else None
    )
    payload = {
        "sv": list(state_vars),
        "p": list(parm_names),
        "eq": {k: eq_map[k] for k in state_vars},
        "inter": [[k, v] for k, v in inter_list],
        "cvar": list(cvar_list),
        "stvar": list(stvar_list) if stvar_list is not None else list(cvar_list),
        "cterms": list(coupling_terms_list),
        "consts": {str(k): float(v) for k, v in sorted(constants_map.items())},
        "helpers": [[str(a), str(b), str(c)] for a, b, c in helpers_list],
        "boundaries": bounds_payload,
        "obs": {str(k): str(v) for k, v in sorted((observables or {}).items())},
        "n_modes": int(number_of_modes),
        "non_int": (
            list(non_integrated_variables) if non_integrated_variables else None
        ),
        "comp_f32": bool(default_compensated_f32),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:10]


def _normalize_intermediates(
    intermediates: Optional[Union[Mapping[str, str], Sequence[Tuple[str, str]]]],
) -> Tuple[Tuple[str, str], ...]:
    if not intermediates:
        return ()
    if isinstance(intermediates, Mapping):
        return tuple((str(k), str(v)) for k, v in intermediates.items())
    return tuple((str(k), str(v)) for k, v in intermediates)


def _resolve_state_vars(
    name: str,
    state_vars: Optional[Sequence[str]],
    eq_map: Mapping[str, str],
) -> list:
    sv_list = [str(s) for s in (state_vars if state_vars is not None else list(eq_map.keys()))]
    if not sv_list:
        raise ValueError(f"{name}: state_vars must be non-empty")
    missing = [sv for sv in sv_list if sv not in eq_map]
    if missing:
        raise ValueError(f"{name}: equations missing state variable(s) {missing}")
    return sv_list


_IDENT_RE = re.compile(r"(?<!\.)\b([A-Za-z_]\w*)\b")
_CPL_SLOT_RE = re.compile(r"\bc_(\d+)\b|\bcoupling\[\s*(\d+)\s*\]")
_CPL_ALIAS_RE = re.compile(r"^c_\d+$")
_RESERVED_COUPLING_NAMES = frozenset({
    "t", "pi", "e", "local_coupling", "coupling",
    # ExprVm module receivers
    "math", "np", "numpy", "nb", "numba", "scipy", "special",
    # Unary builtins
    "exp", "log", "log10", "log1p", "expm1", "sqrt", "cbrt",
    "sin", "cos", "tan", "tanh", "sinh", "cosh",
    "atan", "arctan", "asin", "arcsin", "acos", "arccos",
    "abs", "fabs", "floor", "ceil", "sign", "erf", "erfc",
    "isnan", "isinf", "isfinite", "logical_not",
    # Binary builtins
    "min", "minimum", "fmin", "max", "maximum", "fmax",
    "pow", "power", "fmod", "atan2", "arctan2", "copysign", "hypot",
    "logical_and", "logical_or", "time_mod",
    # Ternary builtins
    "where", "clip",
})


def _validate_coupling_terms(
    name: str,
    cterms_tuple: Tuple[str, ...],
    sv_list: Sequence[str],
    parm_names: Sequence[str],
    inter_tuple: Sequence[Tuple[str, str]],
    constants_names: Sequence[str] = (),
    expressions: Sequence[str] = (),
) -> None:
    if not cterms_tuple:
        return
    if len(set(cterms_tuple)) != len(cterms_tuple):
        raise ValueError(f"{name}: duplicate names in coupling_terms={cterms_tuple!r}")
    inter_names = {k for k, _ in inter_tuple}
    forbidden = (
        set(sv_list)
        | set(parm_names)
        | inter_names
        | set(constants_names)
        | _RESERVED_COUPLING_NAMES
    )
    direct_slots: Set[str] = set()
    for expr in expressions:
        direct_slots |= _extract_coupling_slots(expr)
    for idx, term in enumerate(cterms_tuple):
        if not term.isidentifier():
            raise ValueError(f"{name}: coupling term {term!r} is not a valid Python identifier")
        if _CPL_ALIAS_RE.match(term):
            raise ValueError(
                f"{name}: coupling term {term!r} collides with direct coupling slot alias c_<i>"
            )
        if term in forbidden:
            raise ValueError(
                f"{name}: coupling term {term!r} collides with an existing state variable, "
                "parameter, intermediate, constant, built-in function, or reserved identifier"
            )
        slot = f"c_{idx}"
        if slot in direct_slots:
            raise ValueError(
                f"{name}: coupling term {term!r} maps to slot {slot!r}, which is already "
                "referenced directly in equations/intermediates/observables"
            )


def _rewrite_coupling_terms(expr: str, term_to_slot: Mapping[str, str]) -> str:
    """Replace whole-identifier coupling term names with canonical ``c_<i>`` slots."""
    if not term_to_slot:
        return expr
    pattern = re.compile(
        r"(?<!\.)\b(" + "|".join(re.escape(k) for k in term_to_slot) + r")\b"
    )
    return pattern.sub(lambda m: term_to_slot[m.group(1)], expr)


def _extract_coupling_slots(expr: str) -> Set[str]:
    slots: Set[str] = set()
    for m in _CPL_SLOT_RE.finditer(expr):
        idx = m.group(1) if m.group(1) is not None else m.group(2)
        slots.add(f"c_{int(idx)}")
    return slots


def _collect_expr_slots(expr: str, inter_slots: Mapping[str, Set[str]]) -> Set[str]:
    deps = _extract_coupling_slots(expr)
    for ident in _IDENT_RE.findall(expr):
        if ident in inter_slots:
            deps |= inter_slots[ident]
    return deps


def _build_coupling_summary(
    sv_list: Sequence[str],
    eq_map: Mapping[str, str],
    inter_tuple: Sequence[Tuple[str, str]],
    cterms_tuple: Tuple[str, ...],
) -> Dict[str, Dict[str, Any]]:
    """Build readable mapping showing which ``c_<i>`` slot enters which state equation(s)."""
    inter_slots: Dict[str, Set[str]] = {}
    for iname, iexpr in inter_tuple:
        inter_slots[iname] = _collect_expr_slots(iexpr, inter_slots)

    slot_to_svs: Dict[str, List[str]] = {}
    for sv in sv_list:
        deps = _collect_expr_slots(eq_map[sv], inter_slots)
        for slot in sorted(deps, key=lambda s: int(s.split("_")[1])):
            slot_to_svs.setdefault(slot, []).append(sv)

    all_slots = sorted(
        set(slot_to_svs) | {f"c_{i}" for i in range(len(cterms_tuple))},
        key=lambda s: int(s.split("_")[1]),
    )
    summary: Dict[str, Dict[str, Any]] = {}
    for slot in all_slots:
        idx = int(slot.split("_")[1])
        entry: Dict[str, Any] = {"enters": tuple(slot_to_svs.get(slot, ()))}
        if idx < len(cterms_tuple):
            entry["term"] = cterms_tuple[idx]
        summary[slot] = entry
    return summary


def _warn_unused_params(
    class_name: str,
    parm_names: Sequence[str],
    eq_map: Mapping[str, str],
    inter_tuple: Sequence[Tuple[str, str]],
    obs_dict: Mapping[str, str],
    helpers_tuple: Sequence[Tuple[str, str, str]],
) -> None:
    if not parm_names:
        return
    used: Set[str] = set()
    for expr in list(eq_map.values()) + [e for _, e in inter_tuple] + list(obs_dict.values()):
        used.update(_IDENT_RE.findall(expr))
    for _, hargs, hbody in helpers_tuple:
        formal = set(_IDENT_RE.findall(hargs))
        used.update(set(_IDENT_RE.findall(hbody)) - formal)
    unused = [p for p in parm_names if p not in used]
    if unused:
        warnings.warn(
            f"{class_name}: parameter(s) {unused} are declared in params but never "
            "referenced in equations, intermediates, observables, or helpers.",
            UserWarning,
            stacklevel=3,
        )


def _normalize_coupling_indices(
    cvar: Optional[Sequence[int]],
    n_svar: int,
) -> np.ndarray:
    arr = np.array([0], dtype=np.int32) if cvar is None else np.atleast_1d(np.asarray(cvar, dtype=np.int32))
    for idx in arr.ravel():
        if idx < 0 or idx >= n_svar:
            raise ValueError(f"cvar index {int(idx)} out of range [0, {n_svar})")
    return arr


class ExprModel(Model):
    """Base class for declarative ``ExprVm`` neural mass models.

    Subclasses define ``state_variable_dfuns`` (and optional
    ``dfun_intermediates``, ``dfun_helpers``, ``dfun_constants``,
    ``observables``, ``coupling_terms``). Python ``dfun()`` is synthesized
    automatically from the normalized expression AST so C++ ``ExprVm`` and
    NumPy share a single source of truth.
    """

    state_variable_dfuns = Final(default={})
    dfun_intermediates = Final(default=())
    dfun_helpers = Final(default=())
    dfun_constants = Final(default={})
    observables = Final(default={})
    coupling_terms: Tuple[str, ...] = ()
    default_compensated_f32: bool = False

    @classmethod
    def from_equations(
        cls,
        name: str,
        state_vars: Optional[Sequence[str]],
        params: Optional[Mapping[str, Any]],
        equations: Mapping[str, str],
        intermediates: Optional[Union[Mapping[str, str], Sequence[Tuple[str, str]]]] = None,
        cvar: Optional[Sequence[int]] = None,
        ranges: Optional[Mapping[str, Sequence[float]]] = None,
        voi: Optional[Sequence[str]] = None,
        observables: Optional[Mapping[str, str]] = None,
        auto_hash_name: bool = False,
        *,
        coupling_terms: Optional[Sequence[str]] = None,
        constants: Optional[Mapping[str, float]] = None,
        helpers: Optional[Sequence[Tuple[str, str, str]]] = None,
        boundaries: Optional[Mapping[str, Sequence[Optional[float]]]] = None,
        stvar: Optional[Sequence[int]] = None,
        non_integrated_variables: Optional[Sequence[str]] = None,
        default_compensated_f32: bool = False,
        number_of_modes: int = 1,
        units: Optional[Mapping[str, str]] = None,
        doc: Optional[str] = None,
    ) -> type:
        """Build a NeoTraits ``ExprModel`` subclass from declarative equations.

        The returned class is compatible with classic ``Simulator``,
        ``mosaic.Subnetwork``, C++ ``ExprVm``, ``FitProblem``, and
        ``bifurcation``.

        Parameters
        ----------
        name:
            Base class name (used as the ``ModelRegistry`` key unless
            ``auto_hash_name=True`` appends a short content hash).
        state_vars:
            Ordered sequence of state variable names. If ``None``, inferred
            from ``equations.keys()`` insertion order.
        params:
            Mapping from parameter name to scalar default, ``(default, lo, hi)``,
            ``(default, lo, hi, step)``, trait dict, or ``NArray`` trait.
        equations:
            Mapping ``{state_var: rhs_expr}``.
        intermediates:
            Optional ordered sequence or mapping of ``(name, expr)`` pairs.
        cvar:
            Coupling state variable indices (default ``[0]``).
        ranges:
            Optional mapping ``{state_var: (lo, hi)}`` (default ``(-1.0, 1.0)``).
        voi:
            Optional ``variables_of_interest`` tuple (default: all state vars).
        observables:
            Optional mapping ``{obs_name: expr}`` for post-hoc readouts.
        auto_hash_name:
            If ``True``, append a deterministic content hash suffix to ``name``
            to prevent ``ModelRegistry`` collisions for dynamic equation families.
        """
        eq_map = {str(k): str(v) for k, v in dict(equations).items()}
        sv_list = _resolve_state_vars(name, state_vars, eq_map)

        params_map = dict(params or {})
        parm_names = [str(p) for p in params_map.keys()]
        inter_tuple = _normalize_intermediates(intermediates)
        cvar_arr = _normalize_coupling_indices(cvar, len(sv_list))
        stvar_arr = (
            _normalize_coupling_indices(stvar, len(sv_list))
            if stvar is not None
            else cvar_arr.copy()
        )
        consts_dict = {str(k): float(v) for k, v in dict(constants or {}).items()}
        obs_raw = {str(k): str(v) for k, v in dict(observables or {}).items()}
        cterms_tuple = tuple(str(c) for c in (coupling_terms or ()))
        all_exprs = list(eq_map.values()) + [e for _, e in inter_tuple] + list(obs_raw.values())
        _validate_coupling_terms(
            name, cterms_tuple, sv_list, parm_names, inter_tuple,
            constants_names=tuple(consts_dict.keys()),
            expressions=all_exprs,
        )
        term_to_slot = {term: f"c_{idx}" for idx, term in enumerate(cterms_tuple)}
        if term_to_slot:
            eq_map = {k: _rewrite_coupling_terms(v, term_to_slot) for k, v in eq_map.items()}
            inter_tuple = tuple((k, _rewrite_coupling_terms(v, term_to_slot)) for k, v in inter_tuple)
        helpers_tuple = tuple((str(a), str(b), str(c)) for a, b, c in (helpers or ()))
        obs_dict = {k: _rewrite_coupling_terms(v, term_to_slot) for k, v in obs_raw.items()}
        sv_ranges = _normalize_sv_ranges(sv_list, ranges)
        sv_bounds = _normalize_sv_boundaries(boundaries)
        voi_tuple = tuple(str(v) for v in (voi if voi is not None else sv_list))

        class_name = str(name)
        if auto_hash_name:
            digest = _hash_equation_spec(
                sv_list, parm_names, eq_map, inter_tuple,
                cvar_arr.tolist(), cterms_tuple, consts_dict, helpers_tuple,
                boundaries=sv_bounds,
                observables=obs_dict,
                stvar_list=stvar_arr.tolist(),
                number_of_modes=number_of_modes,
                non_integrated_variables=(
                    tuple(str(v) for v in non_integrated_variables)
                    if non_integrated_variables
                    else None
                ),
                default_compensated_f32=default_compensated_f32,
            )
            class_name = f"{class_name}_{digest}"

        _warn_unused_params(class_name, parm_names, eq_map, inter_tuple, obs_dict, helpers_tuple)
        coupling_summary = _build_coupling_summary(sv_list, eq_map, inter_tuple, cterms_tuple)

        attrs: Dict[str, Any] = {
            "__doc__": doc or f"Declarative ExprModel '{class_name}'.",
            "__module__": cls.__module__,
            "state_variables": sv_list,
            "_nvar": len(sv_list),
            "number_of_modes": int(number_of_modes),
            "cvar": cvar_arr,
            "stvar": stvar_arr,
            "state_variable_range": Final(default=sv_ranges),
            "state_variable_boundaries": Final(default=sv_bounds) if sv_bounds is not None else None,
            "variables_of_interest": List(of=str, default=voi_tuple, choices=tuple(sv_list)),
            "parameter_names": List(of=str, default=parm_names),
            "state_variable_dfuns": Final(default={sv: eq_map[sv] for sv in sv_list}),
            "dfun_intermediates": Final(default=inter_tuple),
            "dfun_helpers": Final(default=helpers_tuple),
            "dfun_constants": Final(default=consts_dict),
            "observables": Final(default=obs_dict),
            "coupling_terms": cterms_tuple,
            "coupling_summary": coupling_summary,
            "default_compensated_f32": bool(default_compensated_f32),
            "non_integrated_variables": (
                tuple(str(v) for v in non_integrated_variables)
                if non_integrated_variables
                else None
            ),
            "state_variable_units": dict(units) if units else None,
        }
        for pname, spec in params_map.items():
            attrs[str(pname)] = _build_param_trait(str(pname), spec)

        model_cls = type(class_name, (cls,), attrs)
        model_cls.__qualname__ = class_name
        return model_cls


def compute_model_observables(
    model,
    state: np.ndarray,
    coupling: Optional[np.ndarray] = None,
    *,
    t_ms: float = 0.0,
) -> Dict[str, np.ndarray]:
    """Evaluate declarative ``model.observables`` reusing ``dfun_intermediates``."""
    from tvb.simulator.backend.cpp.expr_compiler import (
        compute_model_observables as _impl,
    )
    return _impl(model, state, coupling=coupling, t_ms=t_ms)


__all__ = ["ExprModel", "compute_model_observables"]

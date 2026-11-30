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

"""Symbolic Pseudospectral Stefanescu-Jirsa model factory and runtime base class.

:func:`create_pseudospectral_model` synthesizes concrete TVB :class:`Model`
subclasses with ``dfun_mode = "combined"`` from any expression-driven TVB base
model (i.e. a model declaring ``state_variable_dfuns``).

Design invariants:
1. All inherited and generated ``NArray``/``List``/``Final`` traits are freshly
   constructed (never reusing bound ``neotraits`` descriptors from ``base_cls``).
2. Quadrature arrays (``mode_weights``, ``SJ_W_MAT``, ``SJ_Z_*``) and backend
   hints (``inner_precision``, ``noise_correlation``) are plain class attributes,
   not declarative traits, so ``Model._spatialize_model_parameters`` never
   attempts to reshape them when ``n_nodes == M``.
3. Long-range coupling follows idempotent quadrature contraction inside ``dfun``
   (``sum_m w_m * coupling[..., m]``), so classic ``tvb.simulator.Simulator``,
   hybrid ``IntraProjection``, default ``InterProjection``, and broadcast stimuli
   all agree without modifying classic ``Simulator`` or multiplying input by ``M``.
"""

from __future__ import annotations

import ast
import math
from typing import Callable

import numpy as np

from tvb.basic.neotraits.api import Final, List, NArray, Range
from tvb.simulator.models.base import Model
from tvb.simulator.models.sj_quadrature import (
    DistParamSpec,
    LocalCouplingSpec,
    PseudospectralSJSpec,
    _cls_attr_default,
    build_lognormal_norm_intermediates,
    build_quadrature,
)

_MODE_SUFFIX_SENTINEL = "___sj_mode_m___"


# ---------------------------------------------------------------------------
# AST rewriting helpers (symbolic lowering + vectorized NumPy compilation)
# ---------------------------------------------------------------------------


def _parse_sj_expr(expr: str) -> ast.Expression:
    """Parse an expression that may contain TVB ``_{m}`` mode subscripts."""
    normalized = str(expr).replace("_{m}", _MODE_SUFFIX_SENTINEL).strip()
    return ast.parse(normalized, mode="eval")


def _unparse_sj_expr(tree: ast.AST) -> str:
    """Unparse an AST back to a TVB expression string preserving ``_{m}``."""
    return ast.unparse(tree).replace(_MODE_SUFFIX_SENTINEL, "_{m}")


class _IdentifierSubstitutor(ast.NodeTransformer):
    """Replace exact identifier names (bare or ``_{m}``-suffixed) in an AST."""

    def __init__(self, subst: dict[str, str]):
        self.subst = subst
        self.count = 0

    def visit_Name(self, node: ast.Name):
        ident = node.id
        if ident in self.subst:
            self.count += 1
            return ast.copy_location(
                ast.Name(id=self.subst[ident], ctx=node.ctx), node
            )
        if ident.endswith(_MODE_SUFFIX_SENTINEL):
            base = ident[: -len(_MODE_SUFFIX_SENTINEL)]
            if base in self.subst:
                self.count += 1
                return ast.copy_location(
                    ast.Name(id=self.subst[base], ctx=node.ctx), node
                )
        return node


def _substitute_identifiers(expr: str, subst: dict[str, str]) -> tuple[str, int]:
    """Return ``(rewritten_expr, n_replacements)`` using Python AST rewriting."""
    tree = _parse_sj_expr(expr)
    xf = _IdentifierSubstitutor(subst)
    new_tree = xf.visit(tree)
    ast.fix_missing_locations(new_tree)
    return _unparse_sj_expr(new_tree), xf.count


class _SafeLogRewriter(ast.NodeTransformer):
    """Rewrite ``log(x)`` / ``np.log(x)`` / ``math.log(x)`` calls to ``cph_safe_log(x)``."""

    def visit_Call(self, node: ast.Call):
        self.generic_visit(node)
        is_log = False
        if isinstance(node.func, ast.Name) and node.func.id == "log":
            is_log = True
        elif (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "log"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in ("math", "np", "numpy")
        ):
            is_log = True
        if is_log:
            node.func = ast.copy_location(
                ast.Name(id="cph_safe_log", ctx=ast.Load()), node.func
            )
        return node


def _rewrite_safe_log(expr: str) -> str:
    tree = _parse_sj_expr(expr)
    new_tree = _SafeLogRewriter().visit(tree)
    ast.fix_missing_locations(new_tree)
    return _unparse_sj_expr(new_tree)


class _NumpyVectorizeTransformer(ast.NodeTransformer):
    """Lower scalar TVB dfun AST into vectorized NumPy-safe AST.

    - Strips ``_{m}`` mode subscripts (handled via 2D ``(n_nodes, M)`` arrays).
    - Rewrites Python ternary ``a if cond else b`` into ``where(cond, a, b)``.
    - Strips ``nb.float32(...)`` / ``float32(...)`` casts so NumPy runs in ``float64``.
    """

    def visit_Name(self, node: ast.Name):
        if node.id.endswith(_MODE_SUFFIX_SENTINEL):
            base = node.id[: -len(_MODE_SUFFIX_SENTINEL)]
            return ast.copy_location(ast.Name(id=base, ctx=node.ctx), node)
        return node

    def visit_IfExp(self, node: ast.IfExp):
        self.generic_visit(node)
        return ast.copy_location(
            ast.Call(
                func=ast.Name(id="where", ctx=ast.Load()),
                args=[node.test, node.body, node.orelse],
                keywords=[],
            ),
            node,
        )

    def visit_Call(self, node: ast.Call):
        self.generic_visit(node)
        fname = None
        if isinstance(node.func, ast.Name):
            fname = node.func.id
        elif isinstance(node.func, ast.Attribute):
            fname = node.func.attr
        if fname in ("float32", "float64", "float") and len(node.args) == 1:
            return node.args[0]
        return node


_NUMPY_MATH_ENV = {
    "np": np,
    "numpy": np,
    "math": math,
    "pi": float(np.pi),
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "exp": np.exp,
    "log": np.log,
    "log10": np.log10,
    "sqrt": np.sqrt,
    "tanh": np.tanh,
    "sinh": np.sinh,
    "cosh": np.cosh,
    "atan": np.arctan,
    "arctan": np.arctan,
    "asin": np.arcsin,
    "arcsin": np.arcsin,
    "acos": np.arccos,
    "arccos": np.arccos,
    "abs": np.abs,
    "fabs": np.abs,
    "floor": np.floor,
    "ceil": np.ceil,
    "sign": np.sign,
    "minimum": np.minimum,
    "maximum": np.maximum,
    "pow": np.power,
    "log1p": np.log1p,
    "expm1": np.expm1,
    "hypot": np.hypot,
    "cbrt": np.cbrt,
    "where": np.where,
}


def _to_numpy_expr(expr: str) -> str:
    tree = _parse_sj_expr(expr)
    new_tree = _NumpyVectorizeTransformer().visit(tree)
    ast.fix_missing_locations(new_tree)
    return ast.unparse(new_tree)


def _compile_numpy_evaluator(
    svars: tuple[str, ...],
    cvars: list[str],
    param_names: list[str],
    constants: dict[str, float],
    helpers: list[tuple[str, str, str]],
    dm_names: list[str],
    dm_ops: list[tuple[str, str, str]],
    intermediates: list[tuple[str, str]],
    svd: dict[str, str],
) -> Callable:
    """Compile a fast pure-NumPy vectorized ``dfun`` evaluator from symbolic metadata."""
    ns = dict(_NUMPY_MATH_ENV)
    for cname, cval in constants.items():
        ns[cname] = float(np.asarray(cval).ravel()[0])

    # Compile helpers in declaration order so later helpers can call earlier ones.
    for hname, hargs, hexpr in helpers:
        body_src = _to_numpy_expr(hexpr)
        fn_src = f"def {hname}({hargs}):\n    return {body_src}\n"
        exec(compile(fn_src, f"<sj_helper:{hname}>", "exec"), ns)

    op_mats = {op[1] for op in dm_ops}
    svar_idx = {sv: i for i, sv in enumerate(svars)}

    lines = [
        "def _eval_sj_dfun(state_variables, coupling_vals, params, dm_arrays):",
        "    n_nodes = state_variables.shape[1]",
        "    n_modes = state_variables.shape[2]",
        "    out = np.empty((%d, n_nodes, n_modes), dtype=np.float64)" % len(svars),
    ]
    for si, sv in enumerate(svars):
        lines.append(f"    {sv} = state_variables[{si}]")
    for ci, cv in enumerate(cvars):
        lines.append(f"    {cv} = coupling_vals[{ci}]")
    for pname in param_names:
        lines.append(f"    {pname} = params[{pname!r}]")
    for dn in dm_names:
        if dn not in op_mats:
            lines.append(f"    {dn} = dm_arrays[{dn!r}]")
    for op_name, op_mat, op_svar in dm_ops:
        lines.append(
            f"    {op_name} = state_variables[{svar_idx[op_svar]}] @ dm_arrays[{op_mat!r}]"
        )
    for iname, iexpr in intermediates:
        lines.append(f"    {iname} = {_to_numpy_expr(iexpr)}")
    for si, sv in enumerate(svars):
        lines.append(f"    out[{si}] = {_to_numpy_expr(svd[sv])}")
    lines.append("    return out")

    src = "\n".join(lines) + "\n"
    exec(compile(src, "<sj_dfun>", "exec"), ns)
    return ns["_eval_sj_dfun"]


# ---------------------------------------------------------------------------
# Neotraits cloning helpers
# ---------------------------------------------------------------------------


def _clone_narray_trait(
    orig: NArray,
    *,
    default=None,
    domain=None,
    label: str | None = None,
    doc: str | None = None,
) -> NArray:
    """Instantiate a fresh unbound ``NArray`` copying metadata from *orig*."""
    if default is None:
        new_default = (
            np.array(orig.default, copy=True) if orig.default is not None else None
        )
    else:
        new_default = np.asarray(default, dtype=orig.dtype)
    return NArray(
        dtype=orig.dtype,
        default=new_default,
        domain=orig.domain if domain is None else domain,
        label=orig.label if label is None else label,
        doc=orig.doc if doc is None else doc,
        required=orig.required,
    )


def _log_range(domain) -> Range | None:
    """Transform a strictly positive ``Range`` to log-space for ``family='lognormal'``."""
    if isinstance(domain, Range) and domain.lo > 0.0 and domain.hi > 0.0:
        return Range(
            lo=float(math.log(domain.lo)),
            hi=float(math.log(domain.hi)),
            step=0.05,
        )
    return None


# ---------------------------------------------------------------------------
# Base class & factory
# ---------------------------------------------------------------------------


class PseudospectralReducedBase(Model):
    """Base class for Pseudospectral Stefanescu-Jirsa reduced-set models.

    Quadrature arrays (``mode_weights``, ``SJ_W_MAT``, ``SJ_Z_*``) and backend
    hints (``inner_precision``, ``noise_correlation``) are intentionally stored
    as plain class attributes (not ``neotraits`` declarative attributes) so that
    :meth:`Model._spatialize_model_parameters` never attempts to reshape them
    when ``sim.number_of_nodes == number_of_modes``.
    """

    dfun_mode = "combined"
    mode_weights: np.ndarray | None = None
    inner_precision: str = "float32"
    noise_correlation: str = "shared"
    sj_spec: PseudospectralSJSpec | None = None
    _base_model_cls: type | None = None
    _compiled_numpy_dfun: Callable | None = None

    def configure(self):
        # Ensure per-instance mutable copy of state_variable_boundaries before
        # Model._setup_sv_boundaries mutates infinite entries in-place.
        svb = getattr(self, "state_variable_boundaries", None)
        if isinstance(svb, dict):
            self.__dict__["state_variable_boundaries"] = {
                k: np.array(v, dtype=np.float64, copy=True) for k, v in svb.items()
            }
        super().configure()

    def population_mean(self, values: np.ndarray, axis: int = -1) -> np.ndarray:
        """Compute the quadrature-weighted population expectation along *axis*."""
        arr = np.asarray(values, dtype=np.float64)
        w = np.asarray(self.mode_weights, dtype=np.float64)
        if arr.shape[axis] != w.size:
            raise ValueError(
                f"Expected mode axis length {w.size}, got shape {arr.shape} (axis={axis})"
            )
        return np.tensordot(arr, w, axes=([axis], [0]))

    def population_variance(self, values: np.ndarray, axis: int = -1) -> np.ndarray:
        """Compute the quadrature-weighted population variance along *axis*."""
        arr = np.asarray(values, dtype=np.float64)
        mean = self.population_mean(arr, axis=axis)
        mean_exp = np.expand_dims(mean, axis=axis)
        w = np.asarray(self.mode_weights, dtype=np.float64)
        return np.tensordot((arr - mean_exp) ** 2, w, axes=([axis], [0]))

    def parameter_nodes(self, param_name: str) -> np.ndarray:
        """Evaluate the physical collocation parameter values ``theta_m`` per node.

        Returns an array of shape ``(n_nodes_or_1, number_of_modes)`` in ``float64``.
        """
        if self.sj_spec is None:
            raise RuntimeError("sj_spec is not attached to this model")
        for idx, dp in enumerate(self.sj_spec.dist_params):
            if dp.name == param_name:
                mu = np.asarray(
                    getattr(self, dp.resolved_mu_param), dtype=np.float64
                ).reshape(-1, 1)
                sigma = np.asarray(
                    getattr(self, dp.resolved_sigma_param), dtype=np.float64
                ).reshape(-1, 1)
                z = np.asarray(getattr(self, f"SJ_Z_{idx}"), dtype=np.float64).reshape(
                    1, -1
                )
                if dp.family in ("gaussian", "jacobi"):
                    return mu + sigma * z
                if dp.family == "lognormal":
                    return np.exp(mu + sigma * z)
                if dp.family == "lognormal_mean":
                    w = np.asarray(self.mode_weights, dtype=np.float64).reshape(1, -1)
                    e_sz = np.exp(sigma * z)
                    z_norm = np.sum(w * e_sz, axis=-1, keepdims=True)
                    return mu * e_sz / z_norm
                raise ValueError(f"Unsupported family {dp.family!r}")
        raise KeyError(
            f"Parameter {param_name!r} is not a distributed parameter of "
            f"{type(self).__name__}"
        )

    def _contract_coupling(
        self, coupling: np.ndarray, n_nodes: int, local_coupling=0.0, state_variables=None
    ) -> list[np.ndarray]:
        """Contract incoming coupling across modes via ``mode_weights`` (Option B).

        Idempotent for inputs already constant across modes (default
        ``InterProjection`` or broadcast ``Stimulus``) and exact for
        identity-mapped inputs (classic ``Simulator`` and ``IntraProjection``).
        """
        cvars = list(getattr(self, "coupling_terms", None) or ())
        if not cvars:
            return []
        w_row = np.asarray(self.mode_weights, dtype=np.float64).reshape(1, -1)
        n_modes = w_row.shape[1]
        c_arr = np.asarray(coupling, dtype=np.float64)
        out: list[np.ndarray] = []
        for ci in range(len(cvars)):
            sl = c_arr[ci]
            if sl.ndim == 2 and sl.shape[-1] == n_modes:
                val = np.sum(sl * w_row, axis=-1, keepdims=True)
            elif sl.ndim == 2 and sl.shape[-1] == 1:
                val = sl
            elif sl.ndim == 1:
                val = sl.reshape(n_nodes, 1)
            else:
                val = np.broadcast_to(sl, (n_nodes, n_modes))
                val = np.sum(val * w_row, axis=-1, keepdims=True)
            out.append(val)

        # Optional surface / scalar local_coupling parity for base models
        has_lc = (
            (not isinstance(local_coupling, (int, float)))
            or float(local_coupling) != 0.0
        )
        if has_lc and state_variables is not None and out:
            base_name = (
                self._base_model_cls.__name__
                if self._base_model_cls is not None
                else ""
            )
            if base_name == "JansenRit":
                src = state_variables[1] - state_variables[2]
                lc_term = local_coupling * src
                lc_c = np.sum(lc_term * w_row, axis=-1, keepdims=True)
                out[0] = out[0] + lc_c
            elif base_name == "KIonEx":
                lc_term = local_coupling * state_variables[0]
                lc_c = np.sum(lc_term * w_row, axis=-1, keepdims=True)
                out[0] = out[0] + lc_c
        return out

    def dfun(self, state_variables, coupling, local_coupling=0.0):
        """Vectorized pure-NumPy ``float64`` reference derivative evaluator.

        Parameters
        ----------
        state_variables : ndarray, shape (n_svars, n_nodes, number_of_modes)
            Current state tensor.
        coupling : ndarray, shape (n_cvar, n_nodes, number_of_modes) or (n_cvar, n_nodes, 1)
            Incoming long-range coupling tensor.
        local_coupling : float or sparse matrix, default 0.0
            Optional local surface coupling.
        """
        sv = np.asarray(state_variables, dtype=np.float64)
        n_nodes = sv.shape[1]
        n_modes = sv.shape[2]
        if n_modes != self.number_of_modes:
            raise ValueError(
                f"{type(self).__name__}.dfun expected number_of_modes="
                f"{self.number_of_modes}, got state_variables.shape={sv.shape}"
            )

        # Explicitly reshape every parameter to (n_nodes_or_1, 1) so 1D spatial
        # arrays never silently broadcast along the mode axis when n_nodes == M.
        params = {}
        for pname in self.parameter_names:
            arr = np.asarray(getattr(self, pname), dtype=np.float64).ravel()
            if arr.size == 1:
                params[pname] = arr.reshape(1, 1)
            elif arr.size == n_nodes:
                params[pname] = arr.reshape(n_nodes, 1)
            else:
                raise ValueError(
                    f"{type(self).__name__}.{pname}: expected size 1 or "
                    f"n_nodes={n_nodes}, got size {arr.size}"
                )

        op_mats = {op[1] for op in self.derived_matrix_ops}
        dm_arrays = {}
        for dn in self.derived_matrix_names:
            arr = np.asarray(getattr(self, dn), dtype=np.float64)
            if dn in op_mats:
                dm_arrays[dn] = arr.reshape(n_modes, n_modes)
            else:
                dm_arrays[dn] = arr.reshape(1, n_modes)

        coupling_vals = self._contract_coupling(
            coupling, n_nodes, local_coupling=local_coupling, state_variables=sv
        )
        return type(self)._compiled_numpy_dfun(sv, coupling_vals, params, dm_arrays)


def create_pseudospectral_model(
    spec: PseudospectralSJSpec,
    *,
    module: str | None = None,
) -> type[PseudospectralReducedBase]:
    """Synthesize a declarative combined-mode TVB ``Model`` subclass from *spec*.

    Parameters
    ----------
    spec : PseudospectralSJSpec
        Validated quadrature, distribution, and local-coupling specification.
    module : str, optional
        ``__module__`` assigned to the synthesized class (defaults to this module).
    """
    Z, W = build_quadrature(spec)
    M_total, P = Z.shape
    base_cls = spec.base_cls

    base_params = [str(p) for p in _cls_attr_default(base_cls, "parameter_names", ())]
    base_svars = tuple(str(s) for s in _cls_attr_default(base_cls, "state_variables", ()))
    base_cvars = [str(c) for c in _cls_attr_default(base_cls, "coupling_terms", ())]
    base_consts = dict(_cls_attr_default(base_cls, "dfun_constants", {}) or {})
    base_helpers = [
        (str(h[0]), str(h[1]), str(h[2]))
        for h in (_cls_attr_default(base_cls, "dfun_helpers", ()) or ())
    ]
    base_inter = [
        (str(it[0]), str(it[1]))
        for it in (_cls_attr_default(base_cls, "dfun_intermediates", ()) or ())
    ]
    base_svd = {
        str(k): str(v)
        for k, v in dict(_cls_attr_default(base_cls, "state_variable_dfuns", {}) or {}).items()
    }
    base_svr = {
        str(k): np.array(v, dtype=np.float64, copy=True)
        for k, v in dict(_cls_attr_default(base_cls, "state_variable_range", {}) or {}).items()
    }
    base_svb = _cls_attr_default(base_cls, "state_variable_boundaries", None)

    dist_by_name: dict[str, tuple[int, DistParamSpec]] = {
        dp.name: (idx, dp) for idx, dp in enumerate(spec.dist_params)
    }

    namespace: dict[str, object] = {
        "__module__": module if module is not None else __name__,
        "__doc__": (
            f"Pseudospectral Stefanescu-Jirsa ({M_total}-mode) decomposition of "
            f"{base_cls.__name__} over "
            f"{', '.join(dp.name for dp in spec.dist_params)}."
        ),
    }

    # 1. Synthesize fresh neotraits NArray attributes & ordered parameter_names
    new_param_names: list[str] = []
    for pname in base_params:
        orig_trait = getattr(base_cls, pname)
        if pname not in dist_by_name:
            namespace[pname] = _clone_narray_trait(orig_trait)
            new_param_names.append(pname)
        else:
            _idx, dp = dist_by_name[pname]
            mu_name = dp.resolved_mu_param
            sig_name = dp.resolved_sigma_param

            base_default_val = float(np.asarray(orig_trait.default).ravel()[0])
            if dp.default_mu is not None:
                mu_default = float(dp.default_mu)
            elif dp.family == "lognormal":
                if base_default_val <= 0.0:
                    raise ValueError(
                        f"Cannot take log of non-positive default {base_default_val} "
                        f"for lognormal parameter {pname!r}"
                    )
                mu_default = float(math.log(base_default_val))
            else:
                mu_default = base_default_val

            mu_domain = (
                _log_range(orig_trait.domain)
                if dp.family == "lognormal"
                else orig_trait.domain
            )
            namespace[mu_name] = NArray(
                dtype=np.float64,
                default=np.array([mu_default], dtype=np.float64),
                domain=mu_domain,
                label=f"{orig_trait.label} (mean)" if dp.family != "lognormal" else f"{orig_trait.label} (log-median)",
                doc=f"Population location/mean hyperparameter for {pname} ({dp.family}).",
            )

            sig_default = float(dp.default_sigma)
            sig_hi = max(1.0, 4.0 * sig_default) if sig_default > 0.0 else 1.0
            namespace[sig_name] = NArray(
                dtype=np.float64,
                default=np.array([sig_default], dtype=np.float64),
                domain=Range(lo=0.0, hi=sig_hi, step=0.01),
                label=f"{orig_trait.label} (dispersion)",
                doc=(
                    f"Population dispersion hyperparameter for {pname} ({dp.family}; "
                    f"half-width for jacobi, log-std for lognormal/lognormal_mean)."
                ),
            )
            new_param_names.extend([mu_name, sig_name])

    # Unique local coupling gain parameters
    seen_gain_params: set[str] = set()
    for lc in spec.local_couplings:
        if lc.gain_param not in seen_gain_params:
            seen_gain_params.add(lc.gain_param)
            step = max((lc.gain_hi - lc.gain_lo) / 100.0, 1e-4)
            namespace[lc.gain_param] = NArray(
                dtype=np.float64,
                default=np.array([float(lc.gain_default)], dtype=np.float64),
                domain=Range(lo=float(lc.gain_lo), hi=float(lc.gain_hi), step=step),
                label=f":math:`{lc.gain_param}`",
                doc=f"Intra-node cross-mode local coupling gain ({lc.mode} on {lc.target}).",
            )
            new_param_names.append(lc.gain_param)

    # 2. Build derived arrays (plain class attrs — NOT Final/NArray traits!)
    sj_w_mat = np.repeat(W[:, np.newaxis], M_total, axis=1).astype(np.float64, copy=True)
    derived_matrix_names: list[str] = ["SJ_W_MAT"]
    namespace["SJ_W_MAT"] = sj_w_mat
    for idx in range(P):
        z_name = f"SJ_Z_{idx}"
        derived_matrix_names.append(z_name)
        namespace[z_name] = Z[:, idx].astype(np.float64, copy=True)

    # Deduplicated derived_matrix_ops preserving declaration order
    derived_matrix_ops: list[tuple[str, str, str]] = []
    seen_op_names: set[str] = set()
    for lc in spec.local_couplings:
        for op_name, src_svar in lc.mean_ops:
            if op_name not in seen_op_names:
                seen_op_names.add(op_name)
                derived_matrix_ops.append((op_name, "SJ_W_MAT", src_svar))

    # 3. Synthesize ordered dfun_intermediates & state_variable_dfuns
    new_helpers = list(base_helpers)
    new_inter: list[tuple[str, str]] = []

    # 3a. Parameter reconstruction intermediates
    for idx, dp in enumerate(spec.dist_params):
        mu_p = dp.resolved_mu_param
        sig_p = dp.resolved_sigma_param
        z_ref = f"SJ_Z_{idx}_{{m}}"
        if dp.family in ("gaussian", "jacobi"):
            new_inter.append((dp.name, f"{mu_p} + {sig_p} * {z_ref}"))
        elif dp.family == "lognormal":
            new_inter.append((dp.name, f"exp({mu_p} + {sig_p} * {z_ref})"))
        elif dp.family == "lognormal_mean":
            norm_inters = build_lognormal_norm_intermediates(
                W, Z[:, idx], dp.name, sig_p
            )
            new_inter.extend(norm_inters)
            new_inter.append(
                (dp.name, f"{mu_p} * exp({sig_p} * {z_ref}) / _sj_norm_{dp.name}")
            )
        else:
            raise ValueError(f"Unsupported family {dp.family!r}")

    # 3b. Local couplings: replace_var & additive_coupling intermediates
    replace_specs: list[tuple[LocalCouplingSpec, str]] = []
    coupling_subst: dict[str, str] = {}
    for lc in spec.local_couplings:
        if lc.mode == "replace_var":
            eff_name = f"_sj_eff_{lc.target}"
            new_inter.append((eff_name, lc.expr))
            replace_specs.append((lc, eff_name))
        elif lc.mode == "additive_coupling":
            eff_c = f"_sj_c_{lc.target}"
            current_c = coupling_subst.get(lc.target, lc.target)
            new_inter.append((eff_c, f"({current_c}) + ({lc.expr})"))
            coupling_subst[lc.target] = eff_c

    # 3c. Rewrite base intermediates
    replace_counts = {id(lc): 0 for lc, _ in replace_specs}
    for iname, iexpr in base_inter:
        rewritten = iexpr
        if coupling_subst:
            rewritten, _ = _substitute_identifiers(rewritten, coupling_subst)
        for lc, eff_name in replace_specs:
            if (
                lc.target_intermediates is None
                or iname in lc.target_intermediates
            ):
                rewritten, n_sub = _substitute_identifiers(
                    rewritten, {lc.target: eff_name}
                )
                replace_counts[id(lc)] += n_sub
        new_inter.append((iname, rewritten))

    for lc, _ in replace_specs:
        if replace_counts[id(lc)] == 0:
            raise ValueError(
                f"LocalCouplingSpec(mode='replace_var', target={lc.target!r}) "
                f"matched zero occurrences in {base_cls.__name__}.dfun_intermediates; "
                f"use 'additive_rhs' or 'additive_coupling', or check target_intermediates."
            )

    # 3d. Rewrite state_variable_dfuns
    new_svd: dict[str, str] = {}
    for sv in base_svars:
        expr = base_svd[sv]
        if coupling_subst:
            expr, _ = _substitute_identifiers(expr, coupling_subst)
        new_svd[sv] = expr

    for lc in spec.local_couplings:
        if lc.mode == "additive_rhs":
            new_svd[lc.target] = f"({new_svd[lc.target]}) + ({lc.expr})"

    # 3e. Optional safe_math rewriting (log -> cph_safe_log)
    if spec.safe_math:
        new_helpers = [
            (hname, hargs, _rewrite_safe_log(hexpr))
            for hname, hargs, hexpr in new_helpers
        ]
        new_helpers.insert(0, ("cph_safe_log", "_u", "log(maximum(_u, 1e-9))"))
        new_inter = [(iname, _rewrite_safe_log(iexpr)) for iname, iexpr in new_inter]
        new_svd = {sv: _rewrite_safe_log(expr) for sv, expr in new_svd.items()}

    # 4. Ranges & boundaries
    for sv, (lo, hi) in spec.range_overrides.items():
        if sv not in base_svars:
            raise ValueError(
                f"range_overrides key {sv!r} is not in {base_cls.__name__}.state_variables"
            )
        base_svr[sv] = np.array([float(lo), float(hi)], dtype=np.float64)

    merged_svb = None
    if base_svb is not None or spec.boundary_overrides:
        merged_svb = {
            str(k): np.array(v, dtype=np.float64, copy=True)
            for k, v in (base_svb or {}).items()
        }
        for sv, (lo, hi) in spec.boundary_overrides.items():
            if sv not in base_svars:
                raise ValueError(
                    f"boundary_overrides key {sv!r} is not in {base_cls.__name__}.state_variables"
                )
            merged_svb[sv] = np.array(
                [
                    -np.inf if lo is None else float(lo),
                    np.inf if hi is None else float(hi),
                ],
                dtype=np.float64,
            )

    # 5. Copy VOI choices/default cleanly into a fresh List trait
    orig_voi = getattr(base_cls, "variables_of_interest", None)
    if isinstance(orig_voi, List):
        voi_choices = tuple(orig_voi.choices) if orig_voi.choices else base_svars
        voi_default = tuple(orig_voi.default) if orig_voi.default else base_svars
        voi_doc = orig_voi.doc
    else:
        voi_choices = base_svars
        voi_default = tuple(orig_voi) if orig_voi else base_svars
        voi_doc = "Variables watched by Monitors."

    compiled_eval = _compile_numpy_evaluator(
        svars=base_svars,
        cvars=base_cvars,
        param_names=new_param_names,
        constants=base_consts,
        helpers=new_helpers,
        dm_names=derived_matrix_names,
        dm_ops=derived_matrix_ops,
        intermediates=new_inter,
        svd=new_svd,
    )

    namespace.update(
        {
            "state_variables": base_svars,
            "_nvar": len(base_svars),
            "number_of_modes": int(M_total),
            "cvar": np.array(base_cls.cvar, dtype=np.int32, copy=True),
            "stvar": (
                np.array(base_cls.stvar, dtype=np.int32, copy=True)
                if getattr(base_cls, "stvar", None) is not None
                else None
            ),
            "dfun_mode": "combined",
            "mode_weights": W.astype(np.float64, copy=True),
            "inner_precision": spec.inner_precision,
            "noise_correlation": spec.noise_correlation,
            "sj_spec": spec,
            "_base_model_cls": base_cls,
            "_compiled_numpy_dfun": staticmethod(compiled_eval),
            "derived_matrix_names": derived_matrix_names,
            "derived_matrix_ops": derived_matrix_ops,
            "parameter_names": List(
                of=str,
                label="List of parameters for this model",
                default=list(new_param_names),
            ),
            "coupling_terms": Final(
                label="Coupling terms",
                default=list(base_cvars),
            ),
            "dfun_constants": Final(
                label="Physical constants for dfun code generation",
                default=dict(base_consts),
            ),
            "dfun_helpers": Final(
                label="Helper functions for dfun code generation",
                default=list(new_helpers),
            ),
            "dfun_intermediates": Final(
                label="Intermediate computations for dfun code generation",
                default=list(new_inter),
            ),
            "state_variable_dfuns": Final(
                label="Drift functions for dfun code generation",
                default=dict(new_svd),
            ),
            "state_variable_range": Final(
                label="State Variable ranges [lo, hi]",
                default=base_svr,
            ),
            "variables_of_interest": List(
                of=str,
                label="Variables watched by Monitors",
                choices=voi_choices,
                default=voi_default,
                doc=voi_doc,
            ),
        }
    )
    if merged_svb is not None:
        namespace["state_variable_boundaries"] = Final(
            label="State Variable boundaries [lo, hi]",
            default=merged_svb,
        )

    return type(spec.class_name, (PseudospectralReducedBase,), namespace)

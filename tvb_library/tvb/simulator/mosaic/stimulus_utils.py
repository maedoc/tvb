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

"""
Factory helpers for creating :class:`~tvb.simulator.mosaic.stimulus.Stim` objects.

The single exported function, :func:`create_stimulus`, handles the common
boilerplate of resolving coupling variable names, validating sparse weight
matrices, and constructing a ready-to-configure :class:`Stim`.
"""

import numpy as np
from scipy import sparse as sp
from tvb.basic.neotraits.api import Attr, Final
from tvb.datatypes import equations as eqs
from tvb.datatypes.patterns import SpatioTemporalPattern

from .stimulus import Stim
from .projection_utils import create_all_to_all_weights


__all__ = [
    "create_stimulus",
    "constant_stim",
    "pulse_stim",
    "single_pulse_stim",
    "burst_stim",
    "sinusoid_stim",
    "efield_param_grid",
]


def create_stimulus(
    target_subnet,
    stimulus,
    stimulus_cvar,
    projection_scale=1.0,
    weights=None,
):
    """Create a Stim object with auto-configuration.

    This factory function simplifies Stim creation by auto-setting:
    - dt from target's scheme
    - Resolving named cvar to indices
    - Creating default all-to-all weights if not provided

    Parameters
    ----------
    target_subnet : Subnetwork
        Target subnetwork that will receive the stimulus
    stimulus : SpatioTemporalPattern
        Spatiotemporal pattern defining the stimulus (e.g., StimuliRegion)
    stimulus_cvar : str or list of str or ndarray of int
        Name(s) of target state variable(s) that receive stimulus.
        Can be a single string name, list of names, or integer indices.
    projection_scale : float, optional (default=1.0)
        Scaling factor for the stimulus
    weights : scipy.sparse.csr_matrix, optional
        Spatial weights matrix in CSR sparse format.
        Shape must be (n_nodes, n_nodes) where n_nodes = target_subnet.nnodes.
        If None, creates an all-to-all identity matrix.

    Returns
    -------
    Stim
        Configured Stim object (configure() must still be called before use)

    Examples
    --------
    >>> from tvb.datatypes import patterns, equations
    >>> from tvb.simulator.lab import *
    >>>
    >>> # Create spatial pattern (stimulate region 0)
    >>> stim_weights = np.zeros((n_nodes,))
    >>> stim_weights[0] = 1.0
    >>>
    >>> # Create temporal pattern (pulse train)
    >>> temporal = equations.PulseTrain()
    >>> temporal.parameters['onset'] = 500.0
    >>> temporal.parameters['T'] = 1000.0
    >>> temporal.parameters['tau'] = 100.0
    >>>
    >>> # Create stimulus pattern
    >>> stimulus = patterns.StimuliRegion(
    ...     temporal=temporal,
    ...     connectivity=conn,
    ...     weight=stim_weights
    ... )
    >>>
    >>> # Create Stim with named cvar
    >>> stim = create_stimulus(
    ...     target_subnet=cortex,
    ...     stimulus=stimulus,
    ...     stimulus_cvar='y0',
    ...     projection_scale=1.0
    ... )
    >>>
    >>> # Configure and use
    >>> stim.configure(simulation_length=1000.0)
    >>> coupling = stim.get_coupling(step=100)
    """
    # Validate inputs
    if target_subnet is None:
        raise ValueError("target_subnet must be provided")

    if stimulus is None:
        raise ValueError("stimulus must be provided")

    if not isinstance(stimulus, SpatioTemporalPattern):
        raise TypeError(
            f"stimulus must be a SpatioTemporalPattern, got {type(stimulus)}"
        )

    # For StimuliRegion, don't create default weights since the pattern already has spatial weights
    # Only create default weights if not provided and stimulus is not StimuliRegion
    from tvb.datatypes.patterns import StimuliRegion

    if weights is None and not isinstance(stimulus, StimuliRegion):
        weights = create_all_to_all_weights(target_subnet.nnodes)

    # Validate weights if provided
    if weights is not None:
        if not isinstance(weights, sp.csr_matrix):
            raise TypeError(
                f"weights must be a scipy.sparse.csr_matrix, got {type(weights)}"
            )
        n_nodes = target_subnet.nnodes
        if weights.shape != (n_nodes, n_nodes):
            raise ValueError(
                f"weights shape {weights.shape} must match target nodes "
                f"({n_nodes}, {n_nodes})"
            )

    # Create Stim object
    stim = Stim(
        target=target_subnet,
        stimulus=stimulus,
        target_cvar=stimulus_cvar,
        projection_scale=projection_scale,
        weights=weights,
    )

    return stim


def _make_weight_vector(n_nodes, target_node, amplitude=1.0, weight=None):
    """Build a per-node weight vector for StimuliRegion."""
    if weight is not None:
        w = np.asarray(weight, dtype=np.float64).ravel().copy()
        if w.shape != (n_nodes,):
            raise ValueError(
                f"weight must have length {n_nodes}, got shape {w.shape}"
            )
        return w
    if target_node is None:
        return np.full(n_nodes, float(amplitude), dtype=np.float64)
    w = np.zeros(n_nodes, dtype=np.float64)
    w[target_node] = float(amplitude)
    return w


def _build_region_stim(
    subnet,
    temporal,
    *,
    target_node=0,
    target_cvar=0,
    cvar=None,
    weight=None,
    projection_scale=1.0,
    scale=None,
    simulation_length=None,
    target_kind="coupling_slot",
    target_svar=None,
):
    """Create a regional Stim wrapping *temporal* with resolved cvar/weights."""
    from tvb.datatypes.patterns import StimuliRegion
    from .cvar_utils import resolve_target_cvar

    eff_cvar = target_cvar if cvar is None else cvar
    cvar_arr = resolve_target_cvar(subnet.model, eff_cvar)
    eff_scale = projection_scale if scale is None else scale
    w_vec = _make_weight_vector(subnet.nnodes, target_node, weight=weight)
    pattern = StimuliRegion.from_weights(weight=w_vec, temporal=temporal)
    stim = Stim(
        target=subnet,
        stimulus=pattern,
        target_cvar=cvar_arr,
        target_kind=target_kind,
        target_svar=target_svar,
        projection_scale=float(eff_scale),
    )
    if simulation_length is not None:
        stim.configure(simulation_length=simulation_length)
    return stim


def constant_stim(
    subnet,
    amplitude=None,
    target_node=0,
    target_cvar=0,
    projection_scale=1.0,
    simulation_length=None,
    *,
    weight=None,
    amp=None,
    cvar=None,
    scale=None,
    target_kind="coupling_slot",
    target_svar=None,
):
    """Create a constant-amplitude stimulus in one call."""
    from tvb.datatypes import equations as eqs

    eff_amp = amplitude if amp is None else amp
    if eff_amp is None:
        raise TypeError("constant_stim() missing required argument: 'amplitude' (or 'amp')")
    temporal = eqs.Linear()
    temporal.parameters["a"] = 0.0
    temporal.parameters["b"] = float(eff_amp)
    return _build_region_stim(
        subnet,
        temporal,
        target_node=target_node,
        target_cvar=target_cvar,
        cvar=cvar,
        weight=weight,
        projection_scale=projection_scale,
        scale=scale,
        simulation_length=simulation_length,
        target_kind=target_kind,
        target_svar=target_svar,
    )


class _InclusivePulseTrain(eqs.PulseTrain):
    """PulseTrain variant that fires inclusively on ``t == onset``."""

    equation = Final(
        label="Inclusive Pulse Train",
        default="where((var>=onset)&(((var-onset) % T) < tau), amp, 0)",
        doc=r"Inclusive-onset pulse train: ``amp`` when ``var >= onset`` and ``(var - onset) % T < tau``, else ``0``.",
    )


class _BurstTemporal(eqs.TemporalApplicableEquation):
    """Finite burst of ``n_pulses`` rectangular pulses separated by ``isi`` ms."""

    equation = Attr(
        field_type=str,
        default="0",
        label="Burst Pulse Train",
        doc="Declarative disjunction of ``n_pulses`` inclusive-onset rectangular pulse windows.",
    )

    parameters = Attr(
        field_type=dict,
        default=lambda: {"onset": 0.0, "isi": 10.0, "tau": 1.0, "amp": 1.0},
        label="Burst Parameters",
    )


def _make_pulse_train_temporal(onset: float, period: float, width: float, amp: float, *, inclusive_onset: bool = False):
    """Build a PulseTrain temporal equation, optionally firing inclusively on ``t == onset``."""
    temporal = _InclusivePulseTrain() if inclusive_onset else eqs.PulseTrain()
    temporal.parameters["onset"] = float(onset)
    temporal.parameters["T"] = float(period)
    temporal.parameters["tau"] = float(width)
    temporal.parameters["amp"] = float(amp)
    return temporal


def pulse_stim(
    subnet,
    amplitude=None,
    onset=None,
    period=None,
    pulse_width=None,
    target_node=0,
    target_cvar=0,
    projection_scale=1.0,
    simulation_length=None,
    *,
    weight=None,
    amp=None,
    T=None,
    width=None,
    tau=None,
    cvar=None,
    scale=None,
    target_kind="coupling_slot",
    target_svar=None,
    inclusive_onset: bool = False,
):
    """Create a pulse-train stimulus in one call."""
    eff_amp = amplitude if amp is None else amp
    eff_period = period if T is None else T
    eff_width = pulse_width
    if width is not None:
        eff_width = width
    elif tau is not None:
        eff_width = tau
    if eff_amp is None or onset is None or eff_period is None or eff_width is None:
        raise TypeError(
            "pulse_stim() requires amplitude/amp, onset, period/T, and pulse_width/width/tau"
        )
    temporal = _make_pulse_train_temporal(
        onset=float(onset),
        period=float(eff_period),
        width=float(eff_width),
        amp=float(eff_amp),
        inclusive_onset=bool(inclusive_onset),
    )
    return _build_region_stim(
        subnet,
        temporal,
        target_node=target_node,
        target_cvar=target_cvar,
        cvar=cvar,
        weight=weight,
        projection_scale=projection_scale,
        scale=scale,
        simulation_length=simulation_length,
        target_kind=target_kind,
        target_svar=target_svar,
    )


def single_pulse_stim(
    subnet,
    amplitude=None,
    onset=0.0,
    width=None,
    target_node=0,
    target_cvar=0,
    projection_scale=1.0,
    simulation_length=None,
    *,
    weight=None,
    amp=None,
    tau=None,
    cvar=None,
    scale=None,
    target_kind="coupling_slot",
    target_svar=None,
    inclusive_onset: bool = False,
):
    """Create a single non-repeating rectangular pulse stimulus (TMS / evoked pulse)."""
    eff_amp = amplitude if amp is None else amp
    eff_width = width if tau is None else tau
    if eff_amp is None or eff_width is None:
        raise TypeError("single_pulse_stim() requires amplitude/amp and width/tau")
    eff_period = max(
        float(simulation_length) * 10.0 if simulation_length is not None else 1e9,
        float(onset) + float(eff_width) * 10.0 + 1e6,
    )
    temporal = _make_pulse_train_temporal(
        onset=float(onset),
        period=float(eff_period),
        width=float(eff_width),
        amp=float(eff_amp),
        inclusive_onset=bool(inclusive_onset),
    )
    return _build_region_stim(
        subnet,
        temporal,
        target_node=target_node,
        target_cvar=target_cvar,
        cvar=cvar,
        weight=weight,
        projection_scale=projection_scale,
        scale=scale,
        simulation_length=simulation_length,
        target_kind=target_kind,
        target_svar=target_svar,
    )


def burst_stim(
    subnet,
    amplitude=None,
    onset=0.0,
    n_pulses: int = 3,
    isi: float = 10.0,
    width=None,
    target_node=0,
    target_cvar=0,
    projection_scale=1.0,
    simulation_length=None,
    *,
    weight=None,
    amp=None,
    tau=None,
    cvar=None,
    scale=None,
    target_kind="coupling_slot",
    target_svar=None,
):
    """Create a burst of ``n_pulses`` rectangular pulses separated by ``isi`` ms."""
    from tvb.datatypes import equations as eqs

    eff_amp = amplitude if amp is None else amp
    eff_width = width if tau is None else tau
    if eff_amp is None or eff_width is None:
        raise TypeError("burst_stim() requires amplitude/amp and width/tau")
    if int(n_pulses) <= 0:
        raise ValueError(f"n_pulses must be positive, got {n_pulses}")
    if float(isi) <= 0.0:
        raise ValueError(f"isi must be positive, got {isi}")

    n = int(n_pulses)
    clauses = "|".join(
        f"((var>={k}*isi+onset)&(var<{k}*isi+onset+tau))"
        for k in range(n)
    )
    temporal = _BurstTemporal(
        equation=f"where({clauses}, amp, 0)",
        parameters={
            "onset": float(onset),
            "isi": float(isi),
            "tau": float(eff_width),
            "amp": float(eff_amp),
        },
    )
    return _build_region_stim(
        subnet,
        temporal,
        target_node=target_node,
        target_cvar=target_cvar,
        cvar=cvar,
        weight=weight,
        projection_scale=projection_scale,
        scale=scale,
        simulation_length=simulation_length,
        target_kind=target_kind,
        target_svar=target_svar,
    )


def sinusoid_stim(
    subnet,
    amplitude=None,
    frequency=None,
    target_node=0,
    target_cvar=0,
    projection_scale=1.0,
    simulation_length=None,
    *,
    weight=None,
    amp=None,
    freq=None,
    cvar=None,
    scale=None,
    target_kind="coupling_slot",
    target_svar=None,
):
    """Create a sinusoidal stimulus in one call."""
    from tvb.datatypes import equations as eqs

    eff_amp = amplitude if amp is None else amp
    eff_freq = frequency if freq is None else freq
    if eff_amp is None or eff_freq is None:
        raise TypeError(
            "sinusoid_stim() requires amplitude/amp and frequency/freq"
        )
    temporal = eqs.Sinusoid()
    temporal.parameters["amp"] = float(eff_amp)
    temporal.parameters["frequency"] = float(eff_freq)
    return _build_region_stim(
        subnet,
        temporal,
        target_node=target_node,
        target_cvar=target_cvar,
        cvar=cvar,
        weight=weight,
        projection_scale=projection_scale,
        scale=scale,
        simulation_length=simulation_length,
        target_kind=target_kind,
        target_svar=target_svar,
    )


def efield_param_grid(
    base_value,
    efield_map,
    alphas,
    *,
    gain: float = 1.0,
    include_sham: bool = True,
    dedupe_sham: bool = True,
    dtype=np.float32,
):
    """Build ``(param_array, labels)`` for spatial E-field montage/dose sweeps."""
    if not efield_map:
        raise ValueError("efield_map must contain at least one montage.")
    out_dtype = np.dtype(dtype)
    first_vec = np.asarray(next(iter(efield_map.values())), dtype=out_dtype).ravel()
    n_nodes = int(first_vec.size)
    base_arr = np.broadcast_to(np.asarray(base_value, dtype=out_dtype), (n_nodes,)).copy()
    rows = []
    labels = []
    if include_sham:
        rows.append(base_arr.copy())
        labels.append("Sham")
    gain_f = float(gain)
    for montage, raw_vec in efield_map.items():
        vec = np.asarray(raw_vec, dtype=out_dtype).ravel()
        if vec.size != n_nodes:
            raise ValueError(f"E-field vector for {montage!r} has length {vec.size}, expected {n_nodes}.")
        dose_seq = alphas[montage] if isinstance(alphas, dict) else alphas
        for alpha in dose_seq:
            a_f = float(alpha)
            if include_sham and dedupe_sham and a_f == 0.0:
                continue
            rows.append(base_arr + (gain_f * a_f) * vec)
            labels.append(f"{montage} ({a_f:.2f})")
    return np.stack(rows, axis=0).astype(out_dtype), labels

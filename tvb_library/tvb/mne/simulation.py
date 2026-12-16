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
MNE-idiomatic whole-brain simulation wrapper (:class:`TVBSourceSimulator`).

Mirrors :class:`mne.simulation.SourceSimulator` so MNE-Python users can drive
neural-mass models on an MNE ``SourceSpaces`` + parcellation, attach regional
stimuli, export ``*SourceEstimate`` objects, and synthesize sensor-level
``RawArray`` / ``EvokedArray`` recordings through an MNE ``Forward``.
"""

from __future__ import annotations

import warnings
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from tvb.datatypes import equations, patterns
from tvb.datatypes.connectivity import Connectivity
from tvb.datatypes.time_series import TimeSeriesRegion
from tvb.mne.connectome import (
    LatentConnectome,
    _filter_labels,
    _require_mne,
    connectivity_from_mne,
)
from tvb.mne.forward import forward_operator_from_mne
from tvb.mne.io import tvb_to_evoked, tvb_to_raw, tvb_to_stc
from tvb.simulator import coupling as tvb_coupling
from tvb.simulator import integrators as tvb_integrators
from tvb.simulator import models as tvb_models
from tvb.simulator import monitors as tvb_monitors
from tvb.simulator.simulator import Simulator


class _CompositeStimuliRegion(patterns.StimuliRegion):
    """Region stimulus combining multiple (weight, temporal) components in Python."""

    def __init__(
        self,
        connectivity: Connectivity,
        components: List[Tuple[np.ndarray, Callable[[np.ndarray], np.ndarray]]],
    ) -> None:
        super().__init__(
            connectivity=connectivity,
            weight=np.zeros(connectivity.number_of_regions, dtype=np.float64),
            temporal=equations.PulseTrain(parameters={"onset": 0.0, "T": 1e9, "tau": 1.0, "amp": 0.0}),
        )
        self._components = components
        self._t_pattern: Optional[np.ndarray] = None

    def configure_space(self, region_mapping=None):
        self._spatial_pattern = np.zeros((self.connectivity.number_of_regions, 1), dtype=np.float64)

    def configure_time(self, time):
        self.time = np.asarray(time, dtype=np.float64)
        n_reg = self.connectivity.number_of_regions
        pat = np.zeros((n_reg, self.time.size), dtype=np.float64)
        for w_vec, temporal_fn in self._components:
            vals = np.asarray(temporal_fn(self.time), dtype=np.float64).ravel()
            if vals.size != self.time.size:
                raise ValueError(
                    f"Stimulus temporal callable returned length {vals.size}, expected {self.time.size}."
                )
            pat += w_vec[:, np.newaxis] * vals[np.newaxis, :]
        self._t_pattern = pat

    def __call__(self, temporal_indices=None, spatial_indices=None):
        if self._t_pattern is None:
            return np.zeros((self.connectivity.number_of_regions, 1), dtype=np.float64)
        if temporal_indices is None:
            out = self._t_pattern
        else:
            out = self._t_pattern[:, temporal_indices]
            if out.ndim == 1:
                out = out[:, np.newaxis]
        if spatial_indices is not None:
            out = out[spatial_indices]
        return out


def _make_temporal_fn(
    temporal: Any,
    sfreq: float,
    events: Optional[np.ndarray] = None,
    burn_in_ms: float = 0.0,
) -> Callable[[np.ndarray], np.ndarray]:
    """Convert a TVB equation, callable, or 1D waveform (+ optional events) into ``f(t_ms)``."""
    if isinstance(temporal, equations.Equation):
        def _eq_fn(t_ms: np.ndarray) -> np.ndarray:
            t_shift = np.asarray(t_ms, dtype=np.float64) - float(burn_in_ms)
            out = np.zeros_like(t_shift, dtype=np.float64)
            mask = t_shift >= 0.0
            if np.any(mask):
                out[mask] = temporal.evaluate(t_shift[mask])
            return out

        return _eq_fn

    if callable(temporal):
        def _call_fn(t_ms: np.ndarray) -> np.ndarray:
            t_shift = np.asarray(t_ms, dtype=np.float64) - float(burn_in_ms)
            out = np.zeros_like(t_shift, dtype=np.float64)
            mask = t_shift >= 0.0
            if np.any(mask):
                out[mask] = np.asarray(temporal(t_shift[mask]), dtype=np.float64)
            return out

        return _call_fn

    wf = np.asarray(temporal, dtype=np.float64).ravel()
    if wf.size == 0:
        return lambda t_ms: np.zeros_like(t_ms, dtype=np.float64)

    wf_dt_ms = 1e3 / float(sfreq)
    wf_t = np.arange(wf.size, dtype=np.float64) * wf_dt_ms

    if events is None:
        onsets_ms = [float(burn_in_ms)]
    else:
        ev = np.asarray(events)
        if ev.ndim == 2 and ev.shape[1] >= 1:
            # MNE events array: column 0 is sample index at sfreq
            onsets_ms = [float(burn_in_ms) + float(s) * wf_dt_ms for s in ev[:, 0]]
        else:
            # 1D onset times in seconds
            onsets_ms = [float(burn_in_ms) + float(s) * 1e3 for s in ev.ravel()]

    def _wf_fn(t_ms: np.ndarray) -> np.ndarray:
        t_arr = np.asarray(t_ms, dtype=np.float64)
        out = np.zeros_like(t_arr, dtype=np.float64)
        for onset in onsets_ms:
            rel = t_arr - onset
            out += np.interp(rel, wf_t, wf, left=0.0, right=0.0)
        return out

    return _wf_fn


def _draw_sensor_noise(
    n_ch: int,
    n_t: int,
    signal: np.ndarray,
    *,
    cov: Any = None,
    snr: Optional[float] = None,
    ch_names: Optional[Sequence[str]] = None,
    montage_matrix: Optional[np.ndarray] = None,
    ssp_projector: Optional[np.ndarray] = None,
    picked_ch_names: Optional[Sequence[str]] = None,
    nave: int = 1,
    random_state: Any = None,
) -> np.ndarray:
    """Draw multivariate Gaussian sensor noise, optionally scaled to a target SNR (dB)."""
    rng = (
        random_state
        if isinstance(random_state, np.random.Generator)
        else np.random.default_rng(random_state)
    )
    Z = rng.standard_normal((n_ch, n_t))

    if cov is not None:
        cov_names = list(cov["names"])
        C_raw = np.asarray(cov["data"], dtype=np.float64)
        out_names_list = None if ch_names is None else list(ch_names)
        picked_names_list = None if picked_ch_names is None else list(picked_ch_names)

        if (
            out_names_list is not None
            and picked_names_list is not None
            and out_names_list != picked_names_list
            and all(c in cov_names for c in out_names_list)
        ):
            # Covariance is already defined directly in post-montage (e.g. bipolar) channel space
            idx = [cov_names.index(c) for c in out_names_list]
            C = np.diag(C_raw[idx]) if C_raw.ndim == 1 else C_raw[np.ix_(idx, idx)]
        elif picked_names_list is not None and all(c in cov_names for c in picked_names_list):
            # Monopolar covariance in picked_ch_names space: propagate through SSP and montage/CAR
            idx = [cov_names.index(c) for c in picked_names_list]
            C_in = np.diag(C_raw[idx]) if C_raw.ndim == 1 else C_raw[np.ix_(idx, idx)]
            if ssp_projector is not None:
                C_in = ssp_projector @ C_in @ ssp_projector.T
            if montage_matrix is not None:
                C_in = montage_matrix @ C_in @ montage_matrix.T
            C = C_in
        elif out_names_list is not None and all(c in cov_names for c in out_names_list):
            idx = [cov_names.index(c) for c in out_names_list]
            C_in = np.diag(C_raw[idx]) if C_raw.ndim == 1 else C_raw[np.ix_(idx, idx)]
            if ssp_projector is not None:
                C_in = ssp_projector @ C_in @ ssp_projector.T
            if montage_matrix is not None:
                C_in = montage_matrix @ C_in @ montage_matrix.T
            C = C_in
        else:
            raise ValueError("Noise covariance channels do not match forward operator channels.")
        C_sym = 0.5 * (C + C.T)
        s = np.sqrt(np.maximum(np.diag(C_sym), 0.0))
        d_inv = np.where(s > 0.0, 1.0 / s, 0.0)
        C_corr = (d_inv[:, None] * C_sym) * d_inv[None, :]
        C_corr = 0.5 * (C_corr + C_corr.T)
        eigvals, eigvecs = np.linalg.eigh(C_corr)
        sqrt_ev = np.where(eigvals > 1e-12, np.sqrt(np.maximum(eigvals, 0.0)), 0.0)
        factor = (s[:, None] * eigvecs) * sqrt_ev[None, :]
        noise = (factor @ Z) / np.sqrt(float(max(1, int(nave))))
    else:
        noise = Z / np.sqrt(float(max(1, int(nave))))

    if snr is not None:
        sig_power = float(np.mean(signal * signal))
        noise_power = float(np.mean(noise * noise))
        if sig_power > 0.0 and noise_power > 0.0:
            target_noise_power = sig_power / (10.0 ** (float(snr) / 10.0))
            noise = noise * np.sqrt(target_noise_power / noise_power)

    return noise


class TVBSourceSimulator:
    """Whole-brain neural-mass simulator mirroring ``mne.simulation.SourceSimulator``.

    Parameters
    ----------
    src : mne.SourceSpaces
        MNE source space (surface, volume, or mixed).
    labels : sequence of mne.Label or str
        Ordered parcellation labels defining the TVB connectivity regions.
    connectivity : Connectivity, optional
        Pre-built TVB connectivity aligned with ``labels``. If omitted, built
        automatically via :func:`~tvb.mne.connectome.connectivity_from_mne`.
    model : tvb.simulator.models.Model, optional
        Neural mass model (defaults to :class:`~tvb.simulator.models.Generic2dOscillator`).
    coupling : tvb.simulator.coupling.Coupling, optional
        Long-range coupling function (defaults to ``Linear(a=np.array([0.015]))``).
    integrator : tvb.simulator.integrators.Integrator, optional
        Time integrator (defaults to ``HeunDeterministic(dt=dt_ms)``).
    backend : {"cpp", "python", "auto"}
        TVB simulator execution backend (default ``"cpp"``).
    subject : str, optional
        FreeSurfer subject name for exported ``SourceEstimate`` objects.
    latent_connectome : LatentConnectome, optional
        Optional latent prior passed to :func:`connectivity_from_mne` if ``connectivity`` is ``None``.
    parc : str, optional
        Parcellation name in ``latent_connectome``.
    dt_ms : float
        Default integration step size in milliseconds when ``integrator`` is ``None``.
    speed : float
        Conduction speed in ``mm/ms`` when building default connectivity.
    """

    def __init__(
        self,
        src: Any,
        labels: Sequence[Any],
        *,
        connectivity: Optional[Connectivity] = None,
        model: Optional[Any] = None,
        coupling: Optional[Any] = None,
        integrator: Optional[Any] = None,
        backend: str = "cpp",
        subject: Optional[str] = None,
        latent_connectome: Optional[LatentConnectome] = None,
        parc: Optional[str] = None,
        dt_ms: float = 0.5,
        speed: float = 4.0,
        drop_medial_wall: bool = True,
    ) -> None:
        _require_mne()
        self.src = src
        self.drop_medial_wall = bool(drop_medial_wall)
        self.labels = _filter_labels(labels, drop_medial_wall=self.drop_medial_wall)
        if connectivity is None:
            self.connectivity = connectivity_from_mne(
                src,
                self.labels,
                latent_connectome=latent_connectome,
                parc=parc,
                speed=speed,
                drop_medial_wall=self.drop_medial_wall,
            )
        else:
            self.connectivity = connectivity
            if self.connectivity.number_of_regions != len(self.labels):
                raise ValueError(
                    f"connectivity has {self.connectivity.number_of_regions} regions "
                    f"but {len(self.labels)} labels were provided."
                )

        self.model = model if model is not None else tvb_models.Generic2dOscillator()
        self.coupling = (
            coupling
            if coupling is not None
            else tvb_coupling.Linear(a=np.array([0.015], dtype=np.float64))
        )
        self.integrator = (
            integrator
            if integrator is not None
            else tvb_integrators.HeunDeterministic(dt=float(dt_ms))
        )
        self.backend = str(backend)
        self.subject = subject if subject is not None else getattr(src, "_subject", None)
        self._stimuli: List[Dict[str, Any]] = []
        self._last_ts: Optional[TimeSeriesRegion] = None
        self._last_sfreq: Optional[float] = None

    def _resolve_label_index(self, label: Any) -> int:
        if isinstance(label, (int, np.integer)):
            idx = int(label)
            if idx < 0 or idx >= len(self.labels):
                raise IndexError(f"Region index {idx} out of range [0, {len(self.labels)}).")
            return idx
        name = str(label.name) if hasattr(label, "name") else str(label)
        region_names = [str(r) for r in self.connectivity.region_labels]
        if name in region_names:
            return region_names.index(name)
        raise KeyError(f"Label {name!r} not found in connectivity region_labels.")

    def add_stimulus(
        self,
        label: Any,
        temporal: Any,
        weight: float = 1.0,
        events: Optional[np.ndarray] = None,
    ) -> "TVBSourceSimulator":
        """Attach a regional stimulus targeting ``label`` (mirrors ``SourceSimulator.add_data``).

        Parameters
        ----------
        label : mne.Label, str, int, or sequence thereof
            Target region(s) in ``self.labels``.
        temporal : tvb.datatypes.equations.Equation, callable, or 1D np.ndarray
            Temporal profile of the stimulus. Equations and callables receive
            time in milliseconds (relative to post-burn-in ``t = 0``). A 1D
            NumPy waveform is sampled at the simulation ``sfreq`` and placed at
            ``events`` onsets (or ``t = 0`` when ``events is None``).
        weight : float
            Spatial weight scaling the stimulus in the targeted region(s).
        events : np.ndarray, optional
            Optional MNE ``(n_events, 3)`` events array (sample indices at ``sfreq``)
            or 1D array of onset times in seconds.
        """
        if isinstance(label, (list, tuple)):
            indices = [self._resolve_label_index(lbl) for lbl in label]
        else:
            indices = [self._resolve_label_index(label)]

        self._stimuli.append(
            {
                "indices": indices,
                "temporal": temporal,
                "weight": float(weight),
                "events": None if events is None else np.asarray(events).copy(),
            }
        )
        return self

    def clear_stimuli(self) -> "TVBSourceSimulator":
        """Remove all previously attached stimuli."""
        self._stimuli.clear()
        return self

    def run(
        self,
        duration_s: float,
        sfreq: Optional[float] = None,
        *,
        burn_in_s: float = 0.0,
        backend: Optional[str] = None,
        initial_conditions: Optional[Union[str, np.ndarray]] = None,
    ) -> TimeSeriesRegion:
        """Run the whole-brain simulation and return a :class:`~tvb.datatypes.time_series.TimeSeriesRegion`.

        ``initial_conditions`` may be ``None`` (TVB default random history),
        ``"zero"`` (full-horizon zero history), a 2D ``(n_svar, n_reg)`` or
        3D ``(n_svar, n_reg, n_mode)`` state snapshot (automatically tiled
        across the full delay horizon), or an explicit 4D
        ``(horizon, n_svar, n_reg, n_mode)`` history array.
        """
        if float(duration_s) <= 0.0:
            raise ValueError(f"duration_s must be positive, got {duration_s}.")
        dt_ms = float(self.integrator.dt)
        if sfreq is None:
            # Default to a clean sampling rate whose period is an integer multiple of dt
            period_ms = max(dt_ms, 2.0)
            sfreq = 1e3 / period_ms
        else:
            sfreq = float(sfreq)
            period_ms = 1e3 / sfreq

        # Ensure monitor period is at least dt_ms
        if period_ms < dt_ms:
            raise ValueError(
                f"Requested sfreq={sfreq} Hz (period={period_ms:.4f} ms) is faster than "
                f"integrator dt={dt_ms:.4f} ms."
            )

        # Match TemporalAverage discrete step period (integer multiple of dt_ms)
        actual_period_ms = max(1, int(period_ms / dt_ms + 1e-9)) * dt_ms
        actual_sfreq = 1e3 / actual_period_ms
        if abs(actual_period_ms - period_ms) > 1e-6:
            warnings.warn(
                f"Requested sfreq={sfreq:.6g} Hz (period={period_ms:.6g} ms) is not an integer "
                f"multiple of integrator dt={dt_ms:.6g} ms; using actual sample_period="
                f"{actual_period_ms:.6g} ms (sfreq={actual_sfreq:.6g} Hz).",
                UserWarning,
                stacklevel=2,
            )

        burn_in_ms = float(burn_in_s) * 1e3
        total_ms = burn_in_ms + float(duration_s) * 1e3
        eff_backend = self.backend if backend is None else str(backend)

        resolved_ic: Optional[np.ndarray] = None
        if initial_conditions is not None:
            self.model.configure()
            self.connectivity.set_idelays(dt_ms)
            horizon = int(self.connectivity.idelays.max()) + 1
            n_svar = int(self.model.nvar)
            n_reg = int(self.connectivity.number_of_regions)
            n_mode = int(self.model.number_of_modes)
            if isinstance(initial_conditions, str):
                if initial_conditions.strip().lower() in ("zero", "zeros"):
                    resolved_ic = np.zeros((horizon, n_svar, n_reg, n_mode), dtype=np.float64)
                else:
                    raise ValueError(
                        f"Unknown string initial_conditions={initial_conditions!r}; "
                        "expected 'zero' or an ndarray."
                    )
            else:
                ic_arr = np.asarray(initial_conditions, dtype=np.float64)
                if ic_arr.ndim == 2:
                    if ic_arr.shape != (n_svar, n_reg):
                        raise ValueError(
                            f"2D initial_conditions shape {ic_arr.shape} != ({n_svar}, {n_reg})."
                        )
                    resolved_ic = np.broadcast_to(
                        ic_arr[np.newaxis, :, :, np.newaxis], (horizon, n_svar, n_reg, n_mode)
                    ).copy()
                elif ic_arr.ndim == 3:
                    if ic_arr.shape != (n_svar, n_reg, n_mode):
                        raise ValueError(
                            f"3D initial_conditions shape {ic_arr.shape} != ({n_svar}, {n_reg}, {n_mode})."
                        )
                    resolved_ic = np.broadcast_to(
                        ic_arr[np.newaxis, :, :, :], (horizon, n_svar, n_reg, n_mode)
                    ).copy()
                elif ic_arr.ndim == 4:
                    resolved_ic = ic_arr
                else:
                    raise ValueError(
                        f"initial_conditions must be 2D, 3D, or 4D ndarray (or 'zero'), "
                        f"got shape {ic_arr.shape}."
                    )

        stimulus_obj = None
        if self._stimuli:
            n_reg = self.connectivity.number_of_regions
            # Single stock TVB equation without burn-in offset can run directly on C++ backend
            if (
                len(self._stimuli) == 1
                and isinstance(self._stimuli[0]["temporal"], equations.Equation)
                and self._stimuli[0]["events"] is None
                and burn_in_ms == 0.0
            ):
                w_vec = np.zeros(n_reg, dtype=np.float64)
                for idx in self._stimuli[0]["indices"]:
                    w_vec[idx] += self._stimuli[0]["weight"]
                stimulus_obj = patterns.StimuliRegion(
                    connectivity=self.connectivity,
                    weight=w_vec,
                    temporal=self._stimuli[0]["temporal"],
                )
            else:
                components: List[Tuple[np.ndarray, Callable[[np.ndarray], np.ndarray]]] = []
                for spec in self._stimuli:
                    w_vec = np.zeros(n_reg, dtype=np.float64)
                    for idx in spec["indices"]:
                        w_vec[idx] += spec["weight"]
                    t_fn = _make_temporal_fn(
                        spec["temporal"],
                        sfreq=actual_sfreq,
                        events=spec["events"],
                        burn_in_ms=burn_in_ms,
                    )
                    components.append((w_vec, t_fn))
                stimulus_obj = _CompositeStimuliRegion(self.connectivity, components)
                # Composite callable/waveform stimuli execute in Python backend
                eff_backend = "python"

        mon = tvb_monitors.TemporalAverage(period=actual_period_ms)
        sim = Simulator(
            model=self.model,
            connectivity=self.connectivity,
            coupling=self.coupling,
            integrator=self.integrator,
            monitors=(mon,),
            stimulus=stimulus_obj,
            initial_conditions=resolved_ic,
            simulation_length=total_ms,
            backend=eff_backend,
        ).configure()

        (times_ms, data_4d), = sim.run()
        times_ms = np.asarray(times_ms, dtype=np.float64)
        data_4d = np.asarray(data_4d, dtype=np.float64)

        if burn_in_ms > 0.0:
            keep = times_ms >= burn_in_ms
            times_ms = times_ms[keep] - burn_in_ms
            data_4d = data_4d[keep]

        # Shift first sample to start cleanly at 0.0 ms
        if times_ms.size > 0:
            times_ms = times_ms - times_ms[0]

        ts = TimeSeriesRegion(
            data=data_4d,
            time=times_ms,
            start_time=0.0,
            sample_period=actual_period_ms,
            sample_period_unit="ms",
            connectivity=self.connectivity,
            title="TVBSourceSimulator Region",
        )
        ts.labels_dimensions = {
            ts.labels_ordering[1]: [str(v) for v in self.model.variables_of_interest],
            ts.labels_ordering[2]: [str(r) for r in self.connectivity.region_labels],
        }
        ts.configure()

        self._last_ts = ts
        self._last_sfreq = actual_sfreq
        return ts

    def to_stc(
        self,
        *,
        voi: int = 0,
        mode: int = 0,
        scale: float = 1.0,
        tmin: float = 0.0,
    ) -> Any:
        """Export the last simulation run as an MNE ``*SourceEstimate``."""
        if self._last_ts is None:
            raise RuntimeError("No simulation output available yet; call run(duration_s) first.")
        return tvb_to_stc(
            self._last_ts,
            self.src,
            labels=self.labels,
            subject=self.subject,
            voi=voi,
            mode=mode,
            scale=scale,
            tmin=tmin,
        )

    def _project_to_sensors(
        self,
        info: Any,
        fwd: Any,
        *,
        cov: Any = None,
        snr: Optional[float] = None,
        duration_s: Optional[float] = None,
        sfreq: Optional[float] = None,
        voi: int = 0,
        mode: int = 0,
        picks: Any = None,
        reference: Optional[str] = None,
        bipolar_pairs: Optional[Sequence[Sequence[str]]] = None,
        auto_bipolar_seeg: bool = False,
        reduction: str = "area_weighted_normal",
        dipole_scale: float = 1e-9,
        nave: int = 1,
        random_state: Any = None,
        run_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, float, Any, Any]:
        """Run (if needed), project sources through ``fwd``, and optionally add noise."""
        mne = _require_mne()
        from mne.io.constants import FIFF

        eff_sfreq = float(sfreq) if sfreq is not None else float(info["sfreq"])
        if duration_s is not None or self._last_ts is None:
            rk = dict(run_kwargs or {})
            eff_duration = 1.0 if duration_s is None else float(duration_s)
            self.run(duration_s=eff_duration, sfreq=eff_sfreq, **rk)

        assert self._last_ts is not None
        ts = self._last_ts
        src_data = np.asarray(ts.data[:, int(voi), :, int(mode)], dtype=np.float64).T  # (n_src, n_t)
        actual_sfreq = float(ts.sample_rate)

        fwd_op = forward_operator_from_mne(
            fwd,
            labels=self.labels,
            info=info,
            picks=picks,
            reference=reference,
            bipolar_pairs=bipolar_pairs,
            auto_bipolar_seeg=auto_bipolar_seeg,
            reduction=reduction,
            dipole_scale=dipole_scale,
            drop_medial_wall=self.drop_medial_wall,
        )
        sensor_data = fwd_op.gain @ src_data  # (n_out, n_t)

        if cov is not None or snr is not None:
            noise = _draw_sensor_noise(
                sensor_data.shape[0],
                sensor_data.shape[1],
                sensor_data,
                cov=cov,
                snr=snr,
                ch_names=fwd_op.out_ch_names,
                montage_matrix=fwd_op.montage_matrix,
                ssp_projector=fwd_op.ssp_projector,
                picked_ch_names=fwd_op.ch_names,
                nave=nave,
                random_state=random_state,
            )
            sensor_data = sensor_data + noise

        # Build matching output info (preserving bipolar midpoint positions when applicable)
        if fwd_op.bipolar_pairs is not None:
            bip_ch_type = "eeg" if fwd_op.modality == "EEG" else "seeg"
            out_info = mne.create_info(
                ch_names=fwd_op.out_ch_names,
                sfreq=actual_sfreq,
                ch_types=bip_ch_type,
            )
            ch_pos: Dict[str, np.ndarray] = {}
            bip_cf = "head"
            if fwd_op.info is not None:
                info_names = list(fwd_op.info["ch_names"])
                for row, (anode, cathode, pname) in enumerate(fwd_op.bipolar_pairs):
                    if anode in info_names and cathode in info_names:
                        ch_a = fwd_op.info["chs"][info_names.index(anode)]
                        ch_c = fwd_op.info["chs"][info_names.index(cathode)]
                        pa = np.asarray(ch_a["loc"][:3], dtype=np.float64)
                        pc = np.asarray(ch_c["loc"][:3], dtype=np.float64)
                        if np.all(np.isfinite(pa)) and np.all(np.isfinite(pc)):
                            ch_pos[pname] = 0.5 * (pa + pc)
                            if ch_a.get("coord_frame") == FIFF.FIFFV_COORD_MRI:
                                bip_cf = "mri"
            if not ch_pos and fwd_op.sensors is not None and fwd_op.sensors.locations is not None:
                locs_m = np.asarray(fwd_op.sensors.locations, dtype=np.float64) * 1e-3
                for row, pname in enumerate(fwd_op.out_ch_names):
                    if row < locs_m.shape[0] and np.all(np.isfinite(locs_m[row])):
                        ch_pos[pname] = locs_m[row]
                bip_cf = "mri"
            if ch_pos:
                montage = mne.channels.make_dig_montage(ch_pos=ch_pos, coord_frame=bip_cf)
                out_info.set_montage(montage, on_missing="ignore", verbose=False)
        else:
            out_info = fwd_op.info.copy()
            if not np.isclose(float(out_info["sfreq"]), actual_sfreq):
                with out_info._unlock():
                    out_info["sfreq"] = actual_sfreq

        return sensor_data, actual_sfreq, out_info, fwd_op

    def simulate_raw(
        self,
        info: Any,
        fwd: Any,
        cov: Any = None,
        snr: Optional[float] = None,
        *,
        duration_s: Optional[float] = None,
        sfreq: Optional[float] = None,
        voi: int = 0,
        mode: int = 0,
        picks: Any = None,
        reference: Optional[str] = None,
        bipolar_pairs: Optional[Sequence[Sequence[str]]] = None,
        auto_bipolar_seeg: bool = False,
        reduction: str = "area_weighted_normal",
        dipole_scale: float = 1e-9,
        random_state: Any = None,
        run_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Any:
        """Simulate sensor-level continuous data and return an ``mne.io.RawArray``."""
        sensor_data, actual_sfreq, out_info, fwd_op = self._project_to_sensors(
            info,
            fwd,
            cov=cov,
            snr=snr,
            duration_s=duration_s,
            sfreq=sfreq,
            voi=voi,
            mode=mode,
            picks=picks,
            reference=reference,
            bipolar_pairs=bipolar_pairs,
            auto_bipolar_seeg=auto_bipolar_seeg,
            reduction=reduction,
            dipole_scale=dipole_scale,
            nave=1,
            random_state=random_state,
            run_kwargs=run_kwargs,
        )
        times_ms = np.arange(sensor_data.shape[1], dtype=np.float64) * (1e3 / actual_sfreq)
        data_4d = sensor_data.T[:, np.newaxis, :, np.newaxis]
        return tvb_to_raw(
            (times_ms, data_4d),
            info=out_info,
            sensors=fwd_op.sensors,
            sfreq=actual_sfreq,
        )

    def simulate_evoked(
        self,
        info: Any,
        fwd: Any,
        cov: Any = None,
        snr: Optional[float] = None,
        *,
        duration_s: Optional[float] = None,
        sfreq: Optional[float] = None,
        tmin: float = 0.0,
        nave: int = 1,
        comment: str = "TVB",
        voi: int = 0,
        mode: int = 0,
        picks: Any = None,
        reference: Optional[str] = None,
        bipolar_pairs: Optional[Sequence[Sequence[str]]] = None,
        auto_bipolar_seeg: bool = False,
        reduction: str = "area_weighted_normal",
        dipole_scale: float = 1e-9,
        random_state: Any = None,
        run_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Any:
        """Simulate sensor-level evoked response and return an ``mne.EvokedArray``."""
        sensor_data, actual_sfreq, out_info, fwd_op = self._project_to_sensors(
            info,
            fwd,
            cov=cov,
            snr=snr,
            duration_s=duration_s,
            sfreq=sfreq,
            voi=voi,
            mode=mode,
            picks=picks,
            reference=reference,
            bipolar_pairs=bipolar_pairs,
            auto_bipolar_seeg=auto_bipolar_seeg,
            reduction=reduction,
            dipole_scale=dipole_scale,
            nave=nave,
            random_state=random_state,
            run_kwargs=run_kwargs,
        )
        times_ms = (
            float(tmin) * 1e3
            + np.arange(sensor_data.shape[1], dtype=np.float64) * (1e3 / actual_sfreq)
        )
        data_4d = sensor_data.T[:, np.newaxis, :, np.newaxis]
        return tvb_to_evoked(
            (times_ms, data_4d),
            info=out_info,
            sensors=fwd_op.sensors,
            sfreq=actual_sfreq,
            tmin=tmin,
            comment=comment,
            nave=nave,
        )

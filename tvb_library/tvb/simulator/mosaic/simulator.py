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
Top-level simulator for mosaic network models

``Simulator`` owns a ``NetworkSet`` and a list of TVB ``Monitor`` objects.  It
validates integration time steps across subnetworks (uniform for the Python
backend; integer-multiple multirate for the compiled C++ backend), wires up
the monitors, and executes the simulation loop.

Typical usage::

    sim = Simulator(nets=my_nets, monitors=[Raw()], simulation_length=1000.0)
    sim.configure()
    [(times, data)] = sim.run()

See Also
--------
tvb.simulator.simulator : Classic TVB simulator for comparison
"""

import math
import warnings
import numpy as np
from typing import List, Optional

import tvb.basic.neotraits.api as t
from tvb.simulator.monitors import (
    EEG,
    MEG,
    iEEG,
    BalloonWindkessel,
    Monitor,
    Projection,
    SpatialAverage,
)
from .network import NetworkSet
from .subnetwork import _configure_spatial_average_monitor


class Simulator(t.HasTraits):
    """Simulator for mosaic network models.

    The Simulator class manages the simulation of a mosaic network model,
    including configuration of monitors, backend selection, and time stepping.

    Attributes
    ----------
    nets : NetworkSet
        The network model to simulate
    monitors : list
        List of monitors for recording data
    simulation_length : float
        Total simulation time in milliseconds
    backend : str, default="auto"
        Execution backend: ``"auto"`` (selects ``"cpp"`` when ``_cpp`` is
        available and monitors/projections are supported, falling back to
        ``"python"``), ``"cpp"`` (C++ ``CppBackend``), ``"python"``
        (pure Python ``NetworkSet.step``), or ``"numpy_ref"`` (generated
        standalone pure-NumPy float64 script).
    rng_mode : str, default="numpy"
        Stochastic noise RNG mode: ``"numpy"`` (parity with NumPy's
        ``RandomState``) or ``"philox"`` (fast C++ Philox4x32-10 PRNG;
        requires ``backend="cpp"`` or ``backend="numpy_ref"``).
    """

    _BACKEND_OPTIONS = ("python", "cpp", "auto", "numpy_ref")
    _RNG_MODE_OPTIONS = ("numpy", "philox")

    nets: NetworkSet = t.Attr(NetworkSet, required=False, default=None)
    monitors: List[Monitor] = t.List(of=Monitor)
    simulation_length: float = t.Float(default=0.0)
    backend: str = t.Attr(
        field_type=str,
        default="auto",
        label="Backend",
        doc="Execution backend: 'auto', 'cpp', or 'python'.",
    )
    rng_mode: str = t.Attr(
        field_type=str,
        default="numpy",
        label="RNG Mode",
        doc="Stochastic noise RNG mode: 'numpy' or 'philox' (requires backend='cpp').",
    )

    def _validate_backend_and_rng(self):
        """Validate ``backend`` and ``rng_mode`` trait values and C++ availability."""
        if self.backend == "numba":
            raise ValueError(
                "backend='numba' has been retired; use backend='cpp' "
                "(or backend='python')."
            )
        if self.backend not in self._BACKEND_OPTIONS:
            raise ValueError(
                f"backend must be one of {self._BACKEND_OPTIONS}, got {self.backend!r}"
            )
        if self.rng_mode not in self._RNG_MODE_OPTIONS:
            raise ValueError(
                f"rng_mode must be one of {self._RNG_MODE_OPTIONS}, got {self.rng_mode!r}"
            )
        if self.rng_mode == "philox" and self.backend == "python":
            raise ValueError("rng_mode='philox' requires backend='cpp' or backend='numpy_ref'")
        cpp_available = False
        if self.backend in ("cpp", "auto"):
            try:
                from tvb.simulator.backend.cpp import (  # noqa: F401
                    CppBackend,
                    cpp_executor_supported,
                )
                cpp_available = bool(cpp_executor_supported())
                if self.backend == "cpp" and not cpp_available:
                    raise RuntimeError(
                        "backend='cpp' is unavailable on this CPU (missing required SIMD support)."
                    )
            except ImportError as exc:
                if self.backend == "cpp":
                    raise ImportError(
                        "backend='cpp' requires the compiled '_cpp' extension "
                        "(Python >= 3.11 or WASM build with '_cpp')."
                    ) from exc
        requested_auto = self.backend == "auto" or (
            self._requested_auto_backend and self.backend == self._auto_resolved_backend
        )
        if requested_auto and self.rng_mode == "philox" and not cpp_available:
            raise ImportError(
                "backend='auto' with rng_mode='philox' requires the compiled '_cpp' extension."
            )
        self._requested_auto_backend = requested_auto
        self._cpp_available = cpp_available
        if requested_auto:
            probe_key = (
                id(self.nets),
                tuple(id(m) for m in (self.monitors or ())),
                str(self.rng_mode),
            )
            if (
                self._auto_resolved_backend is not None
                and getattr(self, "_auto_probe_key", None) == probe_key
            ):
                self.backend = self._auto_resolved_backend
            elif self.nets is not None:
                self.backend = self._resolve_auto_backend(cpp_available)
                self._auto_probe_key = probe_key
            else:
                self.backend = "cpp" if cpp_available else "python"
                self._auto_probe_key = probe_key
            self._auto_resolved_backend = self.backend
            if self.backend == "python" and self.rng_mode == "philox":
                raise ValueError(
                    "backend='auto' resolved to 'python', which does not support rng_mode='philox'"
                )
        else:
            self._auto_resolved_backend = None
            self._auto_probe_key = None

    def __init__(self, **kwargs):
        self._requested_auto_backend = False
        self._auto_resolved_backend = None
        self._auto_probe_key = None
        self._cpp_backend = None
        self._last_state = None
        self._cpp_available = False
        self._configured = False
        self._python_buffers_initialized = False
        super().__init__(**kwargs)
        self._validate_backend_and_rng()
        if self.nets is not None:
            self.validate_dts()
            self.validate_vois()

    def _resolve_auto_backend(self, cpp_available: bool) -> str:
        """Resolve ``backend='auto'`` once traits (``nets``, ``monitors``) exist."""
        if not cpp_available:
            return "python"
        if any(
            isinstance(rec.monitor, (EEG, MEG, iEEG))
            for sn in self.nets.subnets
            for rec in sn.monitors
        ):
            return "python"
        for m in self.monitors:
            if isinstance(m, Projection):
                if getattr(m, "_gain", None) is None and getattr(m, "projection", None) is None:
                    return "python"
        # Probe lowering compatibility so custom Python Models/Couplings/Equations
        # cleanly fall back to "python" unless BalloonWindkessel / multi-rate requires "cpp".
        try:
            from tvb.simulator.backend.cpp.ir_adapters import lower_mosaic_network
            from tvb.simulator.backend.mosaic_common import _validate_multi_dt

            _validate_multi_dt(self.nets)
            subnet_monitors = None
            saved_rm = []
            if any(sn.monitors for sn in self.nets.subnets):
                subnet_monitors = {
                    sn.name: [rec.monitor for rec in sn.monitors]
                    for sn in self.nets.subnets
                    if sn.monitors
                }
            # Ensure SpatialAverage local monitors on unconfigured local_connectivity subnets
            # can see region_mapping during the pre-configure probe without mutating subnets.
            for sn in self.nets.subnets:
                if (
                    getattr(sn, "surface_region_mapping", None) is None
                    and getattr(sn, "local_connectivity", None) is not None
                    and getattr(sn.local_connectivity, "region_mapping", None) is not None
                ):
                    saved_rm.append((sn, sn.surface_region_mapping))
                    sn.surface_region_mapping = sn.local_connectivity.region_mapping
            try:
                lower_mosaic_network(
                    self.nets,
                    monitors=self.monitors if self.monitors else None,
                    profile="MosaicLegacy",
                    nstep=1,
                    rng_mode=self.rng_mode,
                    subnet_monitors=subnet_monitors,
                )
            finally:
                for sn, orig_rm in saved_rm:
                    sn.surface_region_mapping = orig_rm
        except Exception:
            if any(isinstance(m, BalloonWindkessel) for m in self.monitors) or any(
                isinstance(rec.monitor, BalloonWindkessel)
                for sn in self.nets.subnets
                for rec in sn.monitors
            ):
                raise
            return "python"
        return "cpp"

    def _single_subnet_region_mapping(self):
        """Return region mapping when ``nets`` has a single subnetwork."""
        if len(self.nets.subnets) != 1:
            return None
        sn0 = self.nets.subnets[0]
        rm = getattr(sn0, "surface_region_mapping", None)
        if rm is None and getattr(sn0, "local_connectivity", None) is not None:
            rm = getattr(sn0.local_connectivity, "region_mapping", None)
        return rm

    def validate_vois(self):
        """Configure monitor stock buffers based on total variables of interest.

        Counts the combined number of variables of interest across all
        subnetworks and the total node count, then calls ``_config_stock`` on
        any monitor that exposes it so the monitor allocates a correctly-sized
        internal ring buffer before the simulation starts.

        This method is called automatically during ``__init__``.
        """
        if len(self.monitors) == 0:
            return
        if self.nets._is_merged_mode():
            total_vois = len(self.nets.subnets[0].model.variables_of_interest)
            num_nodes = (
                max(int(ix) for sn in self.nets.subnets for ix in sn.node_indices) + 1
            )
        else:
            voi_counts = [len(sn.model.variables_of_interest) for sn in self.nets.subnets]
            total_vois = voi_counts[0] if len(set(voi_counts)) == 1 else sum(voi_counts)
            num_nodes = sum([sn.nnodes for sn in self.nets.subnets])
        for monitor in self.monitors:
            if hasattr(monitor, "_config_stock"):
                if hasattr(monitor, "compute_hrf"):
                    needs_hrf = monitor._interim_istep is None
                    if not needs_hrf and getattr(monitor, "dt", None) is not None:
                        dt_val = float(monitor.dt)
                        if dt_val > 0.0:
                            sr = float(getattr(monitor, "_stock_sample_rate", 2.0 ** -2))
                            exp_istep = max(1, int(round((1.0 / sr) / dt_val)))
                            exp_period = float(exp_istep) * dt_val
                            needs_hrf = (
                                int(monitor._interim_istep) != exp_istep
                                or getattr(monitor, "_interim_period", None) != exp_period
                            )
                            if not needs_hrf and getattr(monitor, "hrf_length", None) is not None:
                                exp_steps = int(np.ceil((1.0 / exp_period) * float(monitor.hrf_length)))
                                needs_hrf = getattr(monitor, "_stock_steps", None) != exp_steps
                    if needs_hrf:
                        monitor.compute_hrf()
                vois = getattr(monitor, "variables_of_interest", None)
                n_mon_vois = len(vois) if vois is not None else total_vois
                # NetworkSet.observe(flat=True) sums across modes to size 1.
                monitor._config_stock(n_mon_vois, num_nodes, 1)
            elif isinstance(monitor, SpatialAverage):
                _configure_spatial_average_monitor(
                    monitor,
                    num_nodes,
                    surface_region_mapping=self._single_subnet_region_mapping(),
                )
            elif isinstance(monitor, Projection) and (
                getattr(monitor, "_gain_is_explicit", False)
                or getattr(monitor, "_gain", None) is not None
                or getattr(monitor, "projection", None) is not None
            ):
                if (
                    getattr(monitor, "sensors", None) is not None
                    and not getattr(monitor, "_gain_is_explicit", False)
                ):
                    monitor.sensors.configure()
                vois = getattr(monitor, "variables_of_interest", None)
                monitor.voi = (
                    np.asarray(vois, dtype=int)
                    if vois is not None
                    else np.arange(total_vois, dtype=int)
                )
                gain_mat = getattr(monitor, "gain", None)
                if gain_mat is None and getattr(monitor, "projection", None) is not None:
                    gain_mat = monitor.projection.projection_data
                if gain_mat is not None:
                    gain_arr = np.asarray(gain_mat, dtype=np.float64)
                    eff_dt = float(getattr(monitor, "dt", None) or getattr(self, "_dt0", 1.0))
                    if not getattr(monitor, "_gain_configuration_done", False):
                        from tvb.simulator.backend.ref import ReferenceBackend

                        monitor._period_in_steps = max(
                            1, int(ReferenceBackend.iround(float(monitor.period) / eff_dt))
                        )
                    monitor._state = np.zeros(
                        (gain_arr.shape[0], len(monitor.voi)), dtype=np.float64
                    )
                    if isinstance(monitor, EEG):
                        n_sensors = (
                            int(getattr(monitor.sensors, "number_of_sensors", 0) or 0)
                            if getattr(monitor, "sensors", None) is not None
                            else 0
                        ) or gain_arr.shape[0]
                        ref_vec = np.zeros((n_sensors,), dtype=np.float64)
                        ref = getattr(monitor, "reference", None)
                        if ref:
                            if (
                                str(ref).lower() != "average"
                                and getattr(monitor, "sensors", None) is not None
                            ):
                                sensor_names = list(monitor.sensors.labels)
                                ref_vec[sensor_names.index(ref)] = 1.0
                            else:
                                ref_vec[:] = 1.0 / n_sensors
                        ref_mask = np.isfinite(gain_arr).all(axis=1)
                        monitor._ref_vec_mask = ref_mask
                        monitor._ref_vec = ref_vec[ref_mask]
                    if getattr(monitor, "obsnoise", None) is not None:
                        if getattr(monitor.obsnoise, "ntau", 0.0) > 0.0:
                            monitor.obsnoise.configure_coloured(
                                dt=eff_dt, shape=(gain_arr.shape[0], len(monitor.voi))
                            )
                        else:
                            monitor.obsnoise.configure_white(dt=eff_dt)

    def validate_dts(self):
        """Validate integration time steps across subnetworks and configure monitors.

        For ``backend == "python"``, every subnetwork must share the same
        ``dt`` as the first subnetwork (``NetworkSet.step`` is single-rate).
        For the compiled backend (``"cpp"``), each subnetwork's
        ``dt`` must be an integer multiple of the smallest ``dt`` across
        subnetworks (``self._dt0``).  All global monitors are then configured
        with ``self._dt0`` and ``voi = slice(None)``.

        Raises
        ------
        ValueError
            If ``nets`` is empty, ``backend == "python"`` and subnetworks
            differ in ``dt``, or if a compiled backend receives
            non-integer-multiple ``dt`` values.

        Notes
        -----
        Called automatically during ``__init__`` when ``nets`` is provided; the
        validated base step size is stored as ``self._dt0`` for use by
        ``configure`` and ``run``.
        """
        if self.nets is None or not getattr(self.nets, "subnets", None):
            raise ValueError(
                "Simulator.nets must contain at least one Subnetwork before configuring."
            )
        self._validate_backend_and_rng()
        self._validate_monitor_placement()
        if self.backend == "python":
            self._dt0 = self.nets.subnets[0].scheme.dt
            for sn in self.nets.subnets[1:]:
                if self._dt0 != sn.scheme.dt:
                    raise ValueError(
                        f"dt mismatch across subnetworks: expected {self._dt0}, "
                        f"got {sn.scheme.dt} for subnetwork '{sn.name}'"
                    )
        else:
            from tvb.simulator.backend.mosaic_common import _validate_multi_dt

            self._dt0 = _validate_multi_dt(self.nets)
        for monitor in self.monitors:
            monitor: Monitor
            monitor._config_dt(self._dt0)
            if isinstance(monitor, Projection) and (
                getattr(monitor, "_gain_is_explicit", False)
                or getattr(monitor, "_gain", None) is not None
            ):
                vois = getattr(monitor, "variables_of_interest", None)
                if vois is not None:
                    monitor.voi = np.asarray(vois, dtype=int)
            elif not isinstance(monitor, BalloonWindkessel):
                vois = getattr(monitor, "variables_of_interest", None)
                if vois is not None:
                    monitor.voi = np.asarray(vois, dtype=int)
                else:
                    monitor.voi = slice(None)  # all vars

    def _validate_monitor_placement(self):
        if self.backend not in ("cpp", "numpy_ref") and any(
                isinstance(rec.monitor, BalloonWindkessel)
                for sn in self.nets.subnets for rec in sn.monitors):
            raise NotImplementedError(
                "BalloonWindkessel local Recorders require the explicit C++ "
                "backend (backend='cpp')"
            )
        if self.backend not in ("cpp", "numpy_ref") and any(isinstance(m, BalloonWindkessel) for m in self.monitors):
            raise NotImplementedError("BalloonWindkessel requires the explicit C++ backend (backend='cpp')")

        if self.backend == "cpp" and any(isinstance(rec.monitor, (EEG, MEG, iEEG))
                                         for sn in self.nets.subnets for rec in sn.monitors):
            raise NotImplementedError(
                "C++ EEG/MEG/iEEG monitors cannot be local or Recorder; "
                "place them in Simulator(monitors=[...]), not Subnetwork.monitors."
            )

    def configure(self):
        """Configure the simulator and its monitors."""
        if self.nets is None:
            raise ValueError("Simulator.nets must be set before configure().")
        self._validate_backend_and_rng()
        self._validate_monitor_placement()
        if self.monitors and len(self.nets.subnets) > 1:
            missing = [sn.name for sn in self.nets.subnets if sn.node_indices is None]
            if missing:
                warnings.warn(
                    f"Global monitors are attached but subnetwork(s) {missing} do not "
                    f"have node_indices set. Monitor output will be in concatenated "
                    f"subnetwork order, not original connectome order. Set node_indices "
                    f"on each Subnetwork to obtain connectome-ordered output.",
                    UserWarning,
                    stacklevel=2,
                )

        for subnet in self.nets.subnets:
            # Subnetwork.configure() also configures its IntraProjections and stimuli
            subnet.configure(simulation_length=self.simulation_length)
            # Configure recorders in each subnetwork
            for recorder in subnet.monitors:
                recorder.configure(self.simulation_length)

        # Configure the NetworkSet, which configures InterProjections
        self.nets.configure()
        if getattr(self, "_requested_auto_backend", False):
            self.backend = self._resolve_auto_backend(
                getattr(self, "_cpp_available", False)
            )
            if self.backend == "python" and self.rng_mode == "philox":
                raise ValueError(
                    "backend='auto' resolved to 'python', which does not support rng_mode='philox'"
                )
        # Re-validate dts and monitor stocks in case nets/monitors were mutated
        self.validate_dts()
        self.validate_vois()
        self._python_buffers_initialized = False
        self._last_cpp_snapshot = None
        self._configured = True
        return self

    def run(self, **kwargs):
        """Run the simulation and return recorded monitor data.

        If the simulator has not yet been configured (i.e. ``configure`` has
        not been called), it is configured automatically before the time loop
        begins.

        Parameters
        ----------
        initial_conditions : list of ndarray, optional
            One state array per subnetwork, each with shape
            ``(nvar, nnodes, modes)``.  When provided, these arrays are used
            directly as the initial state and to pre-fill projection history
            buffers.  Takes precedence over ``random_state``.
        random_state : None, int, or numpy.random.RandomState, optional
            Seed or generator used to draw random initial conditions from each
            model's ``state_variable_range`` (matching classic TVB default
            behaviour).  Ignored when ``initial_conditions`` is supplied.

            * ``None`` (default) — use the global ``numpy.random`` module.
            * ``int`` — create a ``numpy.random.RandomState`` seeded with
              this value, so results are reproducible.
            * ``numpy.random.RandomState`` — use the provided instance
              directly.

        Returns
        -------
        list of tuple
            One ``(times, data)`` tuple per monitor, where ``times`` is a
            1-D ``ndarray`` of recording time points and ``data`` is an
            ``ndarray`` of the corresponding monitor output.  Returns an
            empty list when no monitors are attached.

        Examples
        --------
        >>> [(t, d)] = sim.run()
        >>> [(t, d)] = sim.run(random_state=42)          # reproducible ICs
        >>> [(t, d)] = sim.run(initial_conditions=[ic])  # explicit ICs
        """
        if self.nets is None:
            raise ValueError("Simulator.nets must be set before run().")
        self._validate_backend_and_rng()
        self._validate_monitor_placement()
        # Configure if not already done
        if not getattr(self, "_configured", False):
            self.configure()

        # Accept initial_conditions, random_state, and noise_seed as parameters to run()
        initial_conditions = kwargs.pop("initial_conditions", None)
        random_state = kwargs.pop("random_state", None)
        noise_seed = kwargs.pop("noise_seed", None)
        if kwargs:
            raise TypeError(
                f"Simulator.run() got unexpected keyword argument(s): {sorted(kwargs)}"
            )

        saved_seeds = []
        cpp_seed_override = None
        if noise_seed is not None:
            base_seed = int(noise_seed)
            if self.backend == "cpp" and str(self.rng_mode) != "numpy":
                cpp_seed_override = base_seed
            else:
                for idx, sn in enumerate(self.nets.subnets):
                    noise_obj = getattr(getattr(sn, "scheme", None), "noise", None)
                    if noise_obj is not None:
                        prev_seed = getattr(noise_obj, "noise_seed", None)
                        prev_rs = getattr(noise_obj, "random_stream", None)
                        saved_seeds.append((noise_obj, prev_seed, prev_rs))
                        sn_seed = base_seed + idx
                        if hasattr(noise_obj, "noise_seed"):
                            noise_obj.noise_seed = sn_seed
                        if hasattr(noise_obj, "random_stream") and prev_rs is not None:
                            noise_obj.random_stream = np.random.RandomState(sn_seed)

        try:
            if self.backend == "cpp":
                return self._run_cpp(initial_conditions, random_state, seed=cpp_seed_override)
            if self.backend == "numpy_ref":
                return self._run_numpy_ref(initial_conditions, random_state)
            return self._run_python(initial_conditions, random_state)
        finally:
            for noise_obj, prev_seed, prev_rs in saved_seeds:
                if hasattr(noise_obj, "noise_seed"):
                    noise_obj.noise_seed = prev_seed
                if hasattr(noise_obj, "random_stream") and prev_rs is not None:
                    noise_obj.random_stream = prev_rs

    @staticmethod
    def _capture_monitor_state(mon) -> dict:
        inst = vars(mon)
        state = {}
        for attr in ("_stock", "_interim_stock", "_state", "_aa_state"):
            val = inst.get(attr)
            if isinstance(val, np.ndarray):
                state[attr] = np.array(val, copy=True)
            elif val is None and attr == "_aa_state":
                state[attr] = None
        return state

    @staticmethod
    def _restore_monitor_state(mon, state: dict) -> None:
        for attr, val in state.items():
            setattr(mon, attr, np.array(val, copy=True) if isinstance(val, np.ndarray) else val)

    def _iter_all_projections(self):
        seen = set()
        for p in getattr(self.nets, "projections", ()) or ():
            if id(p) not in seen:
                seen.add(id(p))
                yield p
        for sn in self.nets.subnets:
            for p in getattr(sn, "projections", ()) or ():
                if id(p) not in seen:
                    seen.add(id(p))
                    yield p

    def snapshot(self) -> dict:
        """Capture a snapshot of simulator state, delay buffers, RNG/OU state, monitors, and parameters."""
        if self.nets is None:
            raise ValueError("Simulator.nets must be set before snapshot().")
        last_state = getattr(self, "_last_state", None)
        if last_state is None and hasattr(self.nets, "states") and self.nets.states is not None:
            last_state = [np.array(s, copy=True) for s in self.nets.states]
        elif last_state is not None:
            last_state = [np.array(s, copy=True) for s in last_state]
        params = {}
        noise_states = {}
        for sn in self.nets.subnets:
            sn_params = {}
            for pname in getattr(sn.model, "parameter_names", ()):
                if hasattr(sn.model, pname):
                    sn_params[pname] = np.array(getattr(sn.model, pname), copy=True)
            params[sn.name] = sn_params
            nz = getattr(getattr(sn, "scheme", None), "noise", None)
            if nz is not None:
                ns = {}
                rs = getattr(nz, "random_stream", None)
                if rs is not None and hasattr(rs, "get_state"):
                    ns["random_stream"] = rs.get_state()
                for attr in ("dt", "_E", "_sqrt_1_E2", "_dt_sqrt_lambda", "_eta"):
                    val = getattr(nz, attr, None)
                    if val is not None:
                        ns[attr] = np.array(val, copy=True) if isinstance(val, np.ndarray) else val
                noise_states[sn.name] = ns
        py_bufs_init = bool(getattr(self, "_python_buffers_initialized", False))
        proj_buffers = (
            [
                np.array(p._history_buffer, copy=True)
                if getattr(p, "_history_buffer", None) is not None
                else None
                for p in self._iter_all_projections()
            ]
            if py_bufs_init
            else None
        )
        mon_states = [self._capture_monitor_state(m) for m in self.monitors]
        step = int(getattr(self, "_last_step", 0))
        dt0 = float(getattr(self, "_dt0", 0.0) or 0.0)
        snap = {
            "states": last_state,
            "params": params,
            "simulation_length": float(self.simulation_length),
            "step": step,
            "time": step * dt0,
            "proj_buffers": proj_buffers,
            "python_buffers_initialized": py_bufs_init,
            "monitor_states": mon_states,
            "noise_states": noise_states,
        }
        cpp_snap = getattr(self, "_last_cpp_snapshot", None)
        if cpp_snap is not None:
            snap["cpp_snapshot"] = cpp_snap
        return snap

    def restore(self, snap: dict, *, reset_vars: Optional[dict] = None) -> "Simulator":
        """Restore simulator state, delay buffers, RNG/OU state, monitors, and parameters from :meth:`snapshot`."""
        if self.nets is None:
            raise ValueError("Simulator.nets must be set before restore().")
        saved_params = snap.get("params") or {}
        for sn in self.nets.subnets:
            if sn.name in saved_params:
                for pname, val in saved_params[sn.name].items():
                    setattr(sn.model, pname, np.array(val, copy=True))
        saved_states = snap.get("states")
        applied_reset_vars = False
        if saved_states is not None:
            restored = [np.array(s, copy=True) for s in saved_states]
            if reset_vars:
                for sn_idx, sn in enumerate(self.nets.subnets):
                    sv_map = reset_vars.get(sn.name)
                    if isinstance(sv_map, dict):
                        sv_names = list(getattr(sn.model, "state_variables", ()))
                        for sv_name, val in sv_map.items():
                            sv_i = sv_names.index(sv_name) if isinstance(sv_name, str) else int(sv_name)
                            restored[sn_idx][sv_i] = val
                            applied_reset_vars = True
            self._last_state = restored
            if hasattr(self.nets, "states"):
                self.nets.states = [np.array(s, copy=True) for s in restored]
        if "step" in snap:
            self._last_step = int(snap["step"])
        saved_bufs = snap.get("proj_buffers")
        if saved_bufs is not None:
            projs = list(self._iter_all_projections())
            if len(saved_bufs) != len(projs):
                raise ValueError(
                    f"Snapshot proj_buffers length ({len(saved_bufs)}) does not match "
                    f"number of projections ({len(projs)})."
                )
            for p, buf in zip(projs, saved_bufs):
                p._history_buffer = np.array(buf, copy=True) if buf is not None else None
        if "python_buffers_initialized" in snap:
            self._python_buffers_initialized = bool(snap["python_buffers_initialized"])
        else:
            self._python_buffers_initialized = (
                saved_bufs is not None and any(b is not None for b in saved_bufs)
            )
        saved_mons = snap.get("monitor_states")
        if saved_mons is not None:
            if len(saved_mons) != len(self.monitors):
                raise ValueError(
                    f"Snapshot monitor_states length ({len(saved_mons)}) does not match "
                    f"number of monitors ({len(self.monitors)})."
                )
            for m, ms in zip(self.monitors, saved_mons):
                self._reset_monitor_accumulators(m)
                self._restore_monitor_state(m, ms)
        saved_noise = snap.get("noise_states") or {}
        for sn in self.nets.subnets:
            ns = saved_noise.get(sn.name)
            nz = getattr(getattr(sn, "scheme", None), "noise", None)
            if ns and nz is not None:
                if "random_stream" in ns and getattr(nz, "random_stream", None) is not None:
                    nz.random_stream.set_state(ns["random_stream"])
                for attr in ("dt", "_E", "_sqrt_1_E2", "_dt_sqrt_lambda", "_eta"):
                    if attr in ns:
                        val = ns[attr]
                        setattr(nz, attr, np.array(val, copy=True) if isinstance(val, np.ndarray) else val)
        if "cpp_snapshot" in snap and not applied_reset_vars:
            self._last_cpp_snapshot = snap["cpp_snapshot"]
        else:
            self._last_cpp_snapshot = None
        return self

    def continue_from(self, state_or_snap, *, simulation_length: Optional[float] = None, **kwargs):
        """Continue simulation from a prior :meth:`snapshot` dict or list of final state arrays."""
        prev_len = float(self.simulation_length)
        prev_resume = getattr(self, "_active_resume_snap", None)
        if simulation_length is not None:
            self.simulation_length = float(simulation_length)
        try:
            if isinstance(state_or_snap, dict):
                if not getattr(self, "_configured", False):
                    self.configure()
                self.restore(state_or_snap)
                ics = state_or_snap.get("states")
                self._active_resume_snap = state_or_snap
            else:
                ics = [np.array(s, copy=True) for s in state_or_snap]
                self._active_resume_snap = None
            return self.run(initial_conditions=ics, **kwargs)
        finally:
            self._active_resume_snap = prev_resume
            self.simulation_length = prev_len

    def run_batch(
        self,
        *,
        noise_seeds=None,
        n_seeds: Optional[int] = None,
        initial_conditions=None,
        params=None,
        grid: bool = False,
        device: Optional[str] = None,
        **kwargs,
    ):
        """Run a batched multi-seed (and optional parameter) sweep via ``notebook.sweep``."""
        from tvb.simulator.backend.cpp import notebook as _nb

        return _nb.sweep(
            self,
            params=params,
            grid=grid,
            initial_states=initial_conditions,
            seeds=noise_seeds,
            n_seeds=n_seeds,
            device=device,
            **kwargs,
        )

    def run_dict(self, **kwargs):
        """Run the simulation and return ``{label: (times, data)}`` dict.

        Global monitors are keyed by lowercase class name (disambiguated with
        ``_{i}`` when repeated); local subnet monitors are keyed by
        ``"{subnet.name}:{monitor_class}"``.
        """
        results = self.run(**kwargs)
        labels = []
        counts = {}
        for m in self.monitors:
            base = type(m).__name__.lower()
            idx = counts.get(base, 0)
            counts[base] = idx + 1
            labels.append(base if idx == 0 else f"{base}_{idx}")
        for sn in self.nets.subnets:
            for rec in sn.monitors:
                base = f"{sn.name}:{type(rec.monitor).__name__.lower()}"
                idx = counts.get(base, 0)
                counts[base] = idx + 1
                labels.append(base if idx == 0 else f"{base}_{idx}")
        if len(labels) != len(results):
            return {f"monitor_{i}": pair for i, pair in enumerate(results)}
        return dict(zip(labels, results))

    def _empty_afferent_shape(self, subs, *, is_local: bool, sn):
        any_mm = any(int(getattr(s.model, "number_of_modes", 1)) > 1 for s in subs)
        if is_local and sn is not None:
            nv = len(sn.model.cvar)
            nn = int(sn.nnodes)
            nm = int(getattr(sn.model, "number_of_modes", 1)) if any_mm else 1
            return (0, int(nv), int(nn), int(nm))
        cvar_counts = {len(s.model.cvar) for s in subs}
        nv = len(subs[0].model.cvar) if len(cvar_counts) == 1 else sum(len(s.model.cvar) for s in subs)
        if self.nets._is_merged_mode():
            nn = max(int(ix) for s in subs for ix in s.node_indices) + 1
        else:
            nn = sum(int(s.nnodes) for s in subs)
        nm = max(int(getattr(s.model, "number_of_modes", 1)) for s in subs) if any_mm else 1
        return (0, int(nv), int(nn), int(nm))

    @staticmethod
    def _override_local_voi_count(mon, default_nv: int) -> int:
        raw_voi = getattr(mon, "voi", None)
        if raw_voi is not None and not isinstance(raw_voi, slice) and np.asarray(raw_voi).size > 0:
            return int(np.asarray(raw_voi).size)
        return default_nv

    @staticmethod
    def _empty_spatial_average_nn(mon, default_nn: int, *, is_local: bool, sn, n_subs: int) -> int:
        sm = getattr(mon, "spatial_mean", None)
        if sm is not None:
            return int(np.asarray(sm).shape[0])
        mask = getattr(mon, "spatial_mask", None)
        if mask is None and (is_local or n_subs == 1) and sn is not None:
            mask = getattr(sn, "surface_region_mapping", None)
        if mask is None:
            return default_nn
        m_arr = np.asarray(mask)
        if m_arr.dtype != bool:
            return int(np.asarray(m_arr, dtype=int).max()) + 1
        if m_arr.size > 0 and bool(np.all(m_arr)):
            return 1
        return int(np.unique(m_arr.astype(int)).max()) + 1

    @staticmethod
    def _empty_projection_nv_nn(mon, default_nv: int, default_nn: int):
        nv, nn = default_nv, default_nn
        g = getattr(mon, "gain", None)
        if g is None and getattr(mon, "projection", None) is not None:
            g = mon.projection.projection_data
        if g is not None:
            nn = int(np.asarray(g).shape[0])
        voi_raw = getattr(mon, "variables_of_interest", None)
        if voi_raw is not None and not isinstance(voi_raw, slice) and len(np.atleast_1d(voi_raw)) > 0:
            nv = len(np.atleast_1d(voi_raw))
        return nv, nn

    def _empty_numpy_ref_shape(self, mon, default_nv: int, default_nn: int, *, is_local: bool = False, sn=None):
        """Return 4-D ``(0, V, N, M)`` shape matching backend='cpp'/'python' when T == 0."""
        from tvb.simulator.monitors import (
            AfferentCoupling,
            AfferentCouplingTemporalAverage,
            GlobalAverage,
            SpatialAverage,
        )

        subs = self.nets.subnets
        if isinstance(mon, (AfferentCoupling, AfferentCouplingTemporalAverage)):
            return self._empty_afferent_shape(subs, is_local=is_local, sn=sn)

        nv, nn = int(default_nv), int(default_nn)
        if is_local and sn is not None and not isinstance(mon, BalloonWindkessel):
            nv = self._override_local_voi_count(mon, nv)

        if isinstance(mon, BalloonWindkessel):
            nv = 1
        elif isinstance(mon, GlobalAverage):
            nn = 1 if (is_local or self.nets._is_merged_mode() or len(subs) == 1) else len(subs)
        elif isinstance(mon, SpatialAverage):
            nn = self._empty_spatial_average_nn(mon, nn, is_local=is_local, sn=sn, n_subs=len(subs))
        elif isinstance(mon, Projection):
            nv, nn = self._empty_projection_nv_nn(mon, nv, nn)
        return (0, nv, nn, 1)

    def _run_numpy_ref(self, initial_conditions=None, random_state=None):
        """Run simulation using the standalone pure-NumPy float64 reference generator."""
        from tvb.simulator.backend import numpy_ref

        self._last_cpp_snapshot = None
        self._python_buffers_initialized = False
        ics = list(self._resolve_ics(initial_conditions, random_state))
        has_recorders = any(sn.monitors for sn in self.nets.subnets)
        raw = numpy_ref.run(self, initial_conditions=ics)
        subs = self.nets.subnets
        if self.nets._is_merged_mode():
            g_nv = len(subs[0].model.variables_of_interest)
            g_nn = max(int(ix) for sn in subs for ix in sn.node_indices) + 1
        else:
            voi_lens = {len(sn.model.variables_of_interest) for sn in subs}
            g_nv = len(subs[0].model.variables_of_interest) if len(voi_lens) == 1 else sum(len(sn.model.variables_of_interest) for sn in subs)
            g_nn = sum(int(sn.nnodes) for sn in subs)

        def _fmt_out(mon, pair, default_nv, default_nn, *, is_local=False, sn=None):
            t_arr, d_arr = np.asarray(pair[0], dtype=np.float64), np.asarray(pair[1], dtype=np.float64)
            if t_arr.shape[0] == 0:
                sh = self._empty_numpy_ref_shape(mon, default_nv, default_nn, is_local=is_local, sn=sn)
                return np.zeros((0,), dtype=np.float64), np.zeros(sh, dtype=np.float64)
            if d_arr.ndim == 3:
                d_arr = d_arr[..., None]
            return t_arr, d_arr

        if has_recorders:
            outs_raw, l_outs_raw = raw
            outs = [_fmt_out(m, p, g_nv, g_nn) for m, p in zip(self.monitors, outs_raw)]
            subnet_results = {}
            idx = 0
            for sn in subs:
                if sn.monitors:
                    n_rec = len(sn.monitors)
                    sn_nv = len(sn.model.variables_of_interest)
                    sn_nn = int(sn.nnodes)
                    subnet_results[sn.name] = [
                        _fmt_out(rec.monitor, l_outs_raw[idx + k], sn_nv, sn_nn, is_local=True, sn=sn)
                        for k, rec in enumerate(sn.monitors)
                    ]
                    idx += n_rec
            self._populate_subnet_recorders(subnet_results)
            return outs
        return [_fmt_out(m, p, g_nv, g_nn) for m, p in zip(self.monitors, raw)]

    def _resolve_ics(self, initial_conditions, random_state):
        """Resolve initial conditions from explicit arrays or random state."""
        if initial_conditions is not None:
            return self.nets.zero_states(
                initial_states=[ic.copy() for ic in initial_conditions]
            )
        if random_state is None:
            rng = np.random
        elif isinstance(random_state, int):
            rng = np.random.RandomState(random_state)
        else:
            rng = random_state
        return self.nets.random_states(rng)

    @staticmethod
    def _reset_monitor_accumulators(monitor) -> None:
        """Zero per-run accumulation buffers on a monitor instance."""
        inst_vars = vars(monitor)
        for attr in ("_stock", "_interim_stock", "_state"):
            buf = inst_vars.get(attr)
            if isinstance(buf, np.ndarray) and buf.ndim > 0:
                buf.fill(0.0)
        if "_aa_state" in inst_vars:
            monitor._aa_state = None

    def _flatten_coupling_obs(self, cs) -> np.ndarray:
        """Flatten per-subnet afferent coupling arrays matching ``NetworkSet.observe(flat=True)``."""
        if not self.nets.subnets:
            return np.empty((0, 0, 0))
        total_modes = max(int(c.shape[2]) for c in cs)
        if self.nets._is_merged_mode():
            n_cvars = cs[0].shape[0]
            total_nodes = max(int(ix) for sn in self.nets.subnets for ix in sn.node_indices) + 1
            out = np.zeros((n_cvars, total_nodes, total_modes), dtype=np.float64)
            for sn, c in zip(self.nets.subnets, cs):
                out[:, sn.node_indices, : c.shape[2]] = c
            return out
        if len({c.shape[0] for c in cs}) == 1:
            n_cvars = cs[0].shape[0]
            total_nodes = sum(c.shape[1] for c in cs)
            out = np.zeros((n_cvars, total_nodes, total_modes), dtype=np.float64)
            node_off = 0
            for c in cs:
                nn, nm = c.shape[1], c.shape[2]
                out[:, node_off : node_off + nn, :nm] = c
                node_off += nn
            return out
        total_cvars = sum(c.shape[0] for c in cs)
        total_nodes = sum(c.shape[1] for c in cs)
        out = np.zeros((total_cvars, total_nodes, total_modes), dtype=np.float64)
        cvar_off = 0
        node_off = 0
        for c in cs:
            nc, nn, nm = c.shape
            out[cvar_off : cvar_off + nc, node_off : node_off + nn, :nm] = c
            cvar_off += nc
            node_off += nn
        return out

    def _run_python(self, initial_conditions=None, random_state=None):
        """Run simulation using the Python NetworkSet.step loop."""
        from tvb.simulator.monitors import AfferentCoupling

        self._last_cpp_snapshot = None
        resume_snap = getattr(self, "_active_resume_snap", None)
        resuming = (
            isinstance(resume_snap, dict)
            and resume_snap.get("proj_buffers") is not None
            and bool(resume_snap.get("python_buffers_initialized", True))
        )
        start_step = int(resume_snap.get("step", 0)) if resuming else 0

        if not resuming:
            for mon in self.monitors:
                self._reset_monitor_accumulators(mon)
            for sn in self.nets.subnets:
                for rec in sn.monitors:
                    rec.configure(self.simulation_length)
                    self._reset_monitor_accumulators(rec.monitor)

        mts = [[] for _ in self.monitors]
        mxs = [[] for _ in self.monitors]

        x = self._resolve_ics(initial_conditions, random_state)

        if not resuming:
            # Initialize projection history buffers with initial state
            # to match classic TVB simulator behavior (history filled with ICs)
            self.nets.init_projection_buffers(x)
        self._python_buffers_initialized = True

        need_aff = any(isinstance(mon, AfferentCoupling) for mon in self.monitors)
        stop = int(math.ceil(self.simulation_length / self._dt0))
        for step in range(start_step + 1, start_step + stop + 1):
            if need_aff:
                cs = self.nets.cfun(step, x)
                cox = self._flatten_coupling_obs(cs)
                x = self.nets.step(step, x, coupling=cs)
            else:
                cox = None
                x = self.nets.step(step, x)
            if self.monitors:
                ox = self.nets.observe(x, flat=True)
                for mt, mx, mon in zip(mts, mxs, self.monitors):
                    rec_in = cox if isinstance(mon, AfferentCoupling) else ox
                    maybe_tx = mon.record(step, rec_in)
                    if maybe_tx is not None:
                        mt.append(maybe_tx[0])
                        mx.append(maybe_tx[1])
        self._last_state = [np.array(s, copy=True) for s in x]
        self._last_step = start_step + stop
        return [(np.array(t), np.array(x)) for t, x in zip(mts, mxs)]

    def _run_cpp(self, initial_conditions=None, random_state=None, *, seed=None):
        """Run simulation using a cached CppBackend instance."""
        be = getattr(self, "_cpp_backend", None)
        if be is None:
            from tvb.simulator.backend.cpp import CppBackend

            be = CppBackend()
            self._cpp_backend = be
        return self._run_compiled_backend(
            be, initial_conditions, random_state, seed=seed
        )

    def _run_compiled_backend(self, be, initial_conditions=None, random_state=None, *, seed=None):
        """Run simulation using the compiled C++ backend."""
        self._python_buffers_initialized = False
        resume_snap = getattr(self, "_active_resume_snap", None)
        cpp_resume = resume_snap.get("cpp_snapshot") if isinstance(resume_snap, dict) else None
        x = self._resolve_ics(initial_conditions, random_state) if cpp_resume is None else None
        ics = list(x) if x is not None else None
        nstep = int(math.ceil(self.simulation_length / self._dt0))
        extra_kw = {"seed": int(seed)} if seed is not None else {}

        has_recorders = any(sn.monitors for sn in self.nets.subnets)
        if self.monitors and any(isinstance(m, BalloonWindkessel) for m in self.monitors):
            if any(sn.model.number_of_modes != 1 for sn in self.nets.subnets):
                raise NotImplementedError("BalloonWindkessel requires one source mode")
        cn = getattr(self, "_cpp_compiled_net", None)
        if cpp_resume is not None:
            if cn is None:
                cn = be.compile(self.nets, width=1)
                self._cpp_compiled_net = cn
            if has_recorders:
                subnet_monitors = {
                    sn.name: [rec.monitor for rec in sn.monitors]
                    for sn in self.nets.subnets
                    if sn.monitors
                }
                raw, new_snap, subnet_results = cn.resume(
                    cpp_resume,
                    nstep,
                    return_snapshot=True,
                    monitors=self.monitors if self.monitors else None,
                    subnet_monitors=subnet_monitors,
                    rng_mode=self.rng_mode,
                    **extra_kw,
                )
                self._last_cpp_snapshot = new_snap
                self._last_state = [np.array(s, copy=True) for s in new_snap["states"]]
                self._last_step = int(new_snap["step"])
                result = self._reassemble_monitor_outputs(raw) if self.monitors else []
                self._populate_subnet_recorders(subnet_results)
                return result
            raw, new_snap = cn.resume(
                cpp_resume,
                nstep,
                return_snapshot=True,
                monitors=self.monitors if self.monitors else [],
                rng_mode=self.rng_mode,
                **extra_kw,
            )
            self._last_cpp_snapshot = new_snap
            self._last_state = [np.array(s, copy=True) for s in new_snap["states"]]
            self._last_step = int(new_snap["step"])
            return self._reassemble_monitor_outputs(raw) if self.monitors else []

        cn = be.compile(self.nets, width=1)
        self._cpp_compiled_net = cn
        if has_recorders:
            subnet_monitors = {
                sn.name: [rec.monitor for rec in sn.monitors]
                for sn in self.nets.subnets
                if sn.monitors
            }
            raw, new_snap, subnet_results = cn.run(
                nstep,
                initial_states=ics,
                monitors=self.monitors if self.monitors else None,
                return_snapshot=True,
                rng_mode=self.rng_mode,
                subnet_monitors=subnet_monitors,
                **extra_kw,
            )
            self._last_cpp_snapshot = new_snap
            self._last_state = [np.array(s, copy=True) for s in new_snap["states"]]
            self._last_step = int(new_snap["step"])
            result = self._reassemble_monitor_outputs(raw) if self.monitors else []
            self._populate_subnet_recorders(subnet_results)
            return result

        if self.monitors:
            raw, new_snap = cn.run(
                nstep,
                initial_states=ics,
                monitors=self.monitors,
                return_snapshot=True,
                rng_mode=self.rng_mode,
                **extra_kw,
            )
            self._last_cpp_snapshot = new_snap
            self._last_state = [np.array(s, copy=True) for s in new_snap["states"]]
            self._last_step = int(new_snap["step"])
            return self._reassemble_monitor_outputs(raw)

        # No monitors or recorders: run and return empty list (matching Python path)
        _, new_snap = cn.run(
            nstep,
            initial_states=ics,
            monitors=[],
            return_snapshot=True,
            rng_mode=self.rng_mode,
            **extra_kw,
        )
        self._last_cpp_snapshot = new_snap
        self._last_state = [np.array(s, copy=True) for s in new_snap["states"]]
        self._last_step = int(new_snap["step"])
        return []

    def _populate_subnet_recorders(self, subnet_results):
        """Populate per-subnetwork Recorder buffers from single-pass C++ outputs."""
        for sn in self.nets.subnets:
            if not sn.monitors:
                continue
            mon_outputs = subnet_results.get(sn.name, ())
            for rec, (t_arr, d_arr) in zip(sn.monitors, mon_outputs):
                t_arr = np.asarray(t_arr, dtype=np.float64)
                d_arr = np.asarray(d_arr, dtype=np.float32)
                n_emitted = int(t_arr.shape[0])
                if n_emitted == 0:
                    rec.times = None
                    rec.samples = None
                    rec._current_idx = 0
                    rec._empty_sample_shape = d_arr.shape[1:]
                    continue
                if rec.num_samples is None or n_emitted > rec.num_samples:
                    rec.num_samples = n_emitted
                if (
                    rec.samples is None
                    or rec.samples.shape[0] < rec.num_samples
                    or rec.samples.shape[1:] != d_arr.shape[1:]
                ):
                    rec._allocate_arrays(d_arr.shape[1:])
                if rec.times.dtype != np.float64:
                    rec.times = rec.times.astype(np.float64)
                rec.times[:n_emitted] = t_arr
                rec.samples[:n_emitted] = d_arr
                rec._current_idx = n_emitted

    def _reassemble_monitor_outputs(self, raw):
        """Reassemble compiled backend monitor outputs into ``(times, data)`` pairs."""
        # raw is list[list[tuple(times, data)]] indexed by [monitor][subnet].
        # Merged monitors (GlobalAverage, SpatialAverage, Projection)
        # return a single-element list from _apply_monitors.
        result = []
        for monitor, mon_raw in zip(self.monitors, raw):
            if isinstance(monitor, BalloonWindkessel):
                # The stream is already stamped on its exact physical grid.
                [(times, data)] = mon_raw
                result.append((times, data))
                continue
            times, subnet_data = zip(*mon_raw)
            dt_f64 = float(self._dt0)
            dt_f32 = float(np.float32(dt_f64))
            snapped_times = []
            for t in times:
                t_arr = np.asarray(t, dtype=np.float64)
                if t_arr.size == 0:
                    snapped_times.append(t_arr)
                    continue
                if dt_f32 != dt_f64 and dt_f32 > 0.0:
                    q64 = t_arr / dt_f64 * 2.0
                    q32 = t_arr / dt_f32 * 2.0
                    r64 = float(np.max(np.abs(q64 - np.rint(q64))))
                    r32 = float(np.max(np.abs(q32 - np.rint(q32))))
                    half_ticks = np.rint(q32) if r32 < r64 else np.rint(q64)
                else:
                    half_ticks = np.rint(t_arr / dt_f64 * 2.0)
                snapped_times.append((half_ticks / 2.0) * dt_f64)
            times = tuple(snapped_times)
            # Single-subnet or merged monitor: single-element list, use directly
            if len(mon_raw) == 1:
                result.append((times[0], subnet_data[0]))
                continue

            t = times[0]
            if not all(np.array_equal(t, other) for other in times[1:]):
                raise ValueError("Monitor time grids differ across subnetworks")

            voi_counts = {d.shape[1] for d in subnet_data}
            mode_counts = {d.shape[3] for d in subnet_data}
            if (
                self.nets._is_merged_mode()
                and len(voi_counts) == 1
                and all(
                    d.shape[2] == len(sn.node_indices)
                    for sn, d in zip(self.nets.subnets, subnet_data)
                )
            ):
                # Merged mode: scatter per-subnet nodes into connectome order.
                # Use d.shape[3] (observed output has modes summed to 1)
                # rather than model.number_of_modes.
                total_nodes = (
                    max(int(ix) for sn in self.nets.subnets for ix in sn.node_indices)
                    + 1
                )
                total_vois = subnet_data[0].shape[1]
                n_modes = max(mode_counts)
                fill_val = 0.0
                from tvb.simulator.monitors import Bold as _BoldMon

                if isinstance(monitor, _BoldMon):
                    from tvb.datatypes import equations as _tvb_eq

                    hrf_eq = getattr(monitor, "hrf_kernel", None)
                    if isinstance(hrf_eq, _tvb_eq.FirstOrderVolterra):
                        hp = getattr(hrf_eq, "parameters", None) or {}
                        fill_val = -float(hp.get("k_1", 5.6)) * float(hp.get("V_0", 0.02))
                data = np.full(
                    (len(t), total_vois, total_nodes, n_modes), fill_val, dtype=np.float64
                )
                for sn, d in zip(self.nets.subnets, subnet_data):
                    data[:, :, sn.node_indices, : d.shape[3]] = d
            elif len(voi_counts) == 1 and len(mode_counts) == 1:
                # Unmerged with identical VOI counts: concatenate nodes only
                data = np.concatenate(subnet_data, axis=2)
            else:
                # Unmerged with heterogeneous VOI counts: block-diagonal
                # VOI + node placement matching NetworkSet.observe(flat=True)
                total_vois = sum(d.shape[1] for d in subnet_data)
                total_nodes = sum(d.shape[2] for d in subnet_data)
                n_modes = max(mode_counts)
                fill_val = 0.0
                from tvb.simulator.monitors import Bold as _BoldMon

                if isinstance(monitor, _BoldMon):
                    from tvb.datatypes import equations as _tvb_eq

                    hrf_eq = getattr(monitor, "hrf_kernel", None)
                    if isinstance(hrf_eq, _tvb_eq.FirstOrderVolterra):
                        hp = getattr(hrf_eq, "parameters", None) or {}
                        fill_val = -float(hp.get("k_1", 5.6)) * float(hp.get("V_0", 0.02))
                data = np.full(
                    (len(t), total_vois, total_nodes, n_modes), fill_val, dtype=np.float64
                )
                voi_off = 0
                node_off = 0
                for d in subnet_data:
                    nv, nn, nm = d.shape[1], d.shape[2], d.shape[3]
                    data[:, voi_off : voi_off + nv, node_off : node_off + nn, :nm] = d
                    voi_off += nv
                    node_off += nn
            result.append((t, data))
        return result

    @property
    def local_results(self) -> dict:
        """Return ``{subnetwork_name: [(times, data), ...]}`` for all local Recorders."""
        return {sn.name: sn.recorded for sn in self.nets.subnets if sn.monitors}

    def to_numpy(self, initial_conditions=None, **kwargs):
        """Emit a standalone pure-NumPy reference script for this simulator."""
        from tvb.simulator.backend import numpy_ref

        return numpy_ref.emit(self, initial_conditions=initial_conditions, **kwargs)

    def to_matlab(self, initial_conditions=None, **kwargs):
        """Emit a standalone pure-MATLAB/Octave reference function for this simulator."""
        from tvb.simulator.backend import matlab_ref

        return matlab_ref.emit(self, initial_conditions=initial_conditions, **kwargs)

    def compare_cpp(self, initial_conditions=None, **kwargs):
        """Run the standalone NumPy reference against C++ and return a :class:`ParityReport`."""
        from tvb.simulator.backend import numpy_ref

        return numpy_ref.compare_cpp(self, initial_conditions=initial_conditions, **kwargs)

    def to_pyrates(self, *, initial_conditions=None, name=None, path=None, simulation_length=None):
        """Export this Mosaic simulator to PyRates YAML/Python templates."""
        from tvb.simulator.backend.numpy_ref.pyrates import to_pyrates

        return to_pyrates(
            self,
            initial_conditions=initial_conditions,
            name=name,
            path=path,
            simulation_length=simulation_length,
        )

    def _tvb_visual_block_(self):
        """Return a declarative VisualBlock diagram for rich Jupyter display."""
        from tvb.basic.repr_html import VisualBlock, format_value, peek_trait

        is_configured = bool(getattr(self, "_configured", False))
        status = ("ready", "Configured") if is_configured else ("unready", "Unconfigured")

        sim_len = peek_trait(self, "simulation_length", 0.0)
        backend = peek_trait(self, "backend", "auto")
        rng_mode = peek_trait(self, "rng_mode", "numpy")
        nets = peek_trait(self, "nets")
        mon_list = list(peek_trait(self, "monitors") or ())

        details = {
            "simulation_length": f"{format_value(sim_len)} ms",
            "backend": backend,
            "rng_mode": rng_mode,
        }
        if mon_list:
            details["global_monitors"] = len(mon_list)

        subtitle = f"backend={backend}, {format_value(sim_len)} ms"

        children = []
        if nets is not None:
            children.append(nets)
        if mon_list:
            children.append(
                VisualBlock(
                    "parallel",
                    mon_list,
                    title="Global Monitors",
                    status="neutral",
                    dash_wrapped=True,
                )
            )

        return VisualBlock(
            "serial",
            children,
            title="Mosaic Simulator",
            subtitles=subtitle,
            details=details,
            status=status,
            dash_wrapped=True,
        )


MosaicSimulator = Simulator

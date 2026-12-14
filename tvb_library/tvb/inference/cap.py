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
Cohort-Amortized Personalization (CAP) & Personalized Effective Connectivity
(CAPEC) workflows for The Virtual Brain.

Provides modality-agnostic (ERP, CSD, rs-fMRI BOLD, MEG/EEG, sEEG) cohort
simulation banks using per-simulation C++/WGSL ``ProjectionWeights`` and
``ProjectionLengths`` sweeps, sensor-geometry-invariant observation operators,
CAP summary features, and end-to-end personalized effective connectivity
inference ``p(z_sc, theta_dyn | x_obs) -> (SC_hat, EC_hat, dynamics_hat)``.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from tvb.datatypes.connectivity import Connectivity
from tvb.datatypes.inference import AmortizedPosterior, SimulationBank
from tvb.inference.basis import LinearParameterBasis
from tvb.inference.calibration import evaluate_calibration
from tvb.inference.crosscoder import LatentConnectome
from tvb.inference.features_pipeline import FeaturePipeline
from tvb.inference.npe import NPE
from tvb.inference.priors import ProductPrior
from tvb.inference.surrogate import LatentSurrogate

__all__ = [
    "GainInverseProjection",
    "ptp_features",
    "homotopic_fc_features",
    "make_union_connectivity",
    "build_cohort_connectivity_overrides",
    "simulate_cohort_bank",
    "PersonalizedECResult",
    "CohortAmortizedEC",
]


class GainInverseProjection:
    """Sensor-geometry-invariant linear inverse projection ``sensor -> source``.

    Supports regularized Moore-Penrose pseudo-inverse (``method='pinv'``,
    recommended—preserves source amplitude ratios across electrode geometries)
    and row-normalized transpose (``method='normalized_transpose'``, matching
    the CAP-VEP heuristic).
    """

    def __init__(
        self,
        gain: np.ndarray,
        *,
        method: str = "pinv",
        rcond: float = 1e-2,
        log_transform: bool = False,
    ) -> None:
        g = np.asarray(gain, dtype=np.float64)
        if g.ndim != 2 or g.shape[0] == 0 or g.shape[1] == 0:
            raise ValueError(f"Expected 2D gain matrix (n_sensors, n_regions), got {g.shape}.")
        self.gain = g.copy()
        self.n_sensors, self.n_regions = int(g.shape[0]), int(g.shape[1])
        self.method = str(method).strip().lower()
        self.rcond = float(rcond)
        self.log_transform = bool(log_transform)
        if self.method == "pinv":
            self.operator = np.linalg.pinv(self.gain, rcond=self.rcond)  # (R, S)
        elif self.method == "normalized_transpose":
            row_sum = np.sum(np.abs(self.gain), axis=1, keepdims=True) + 1e-10
            self.operator = (self.gain / row_sum).T  # (R, S)
        else:
            raise ValueError(
                f"Unsupported method {method!r}; expected 'pinv' or 'normalized_transpose'."
            )

    def project_to_source(self, sensor_ts: np.ndarray) -> np.ndarray:
        """Map sensor time series ``(..., n_time, n_sensors)`` to ``(..., n_time, n_regions)``."""
        arr = np.asarray(sensor_ts, dtype=np.float64)
        if arr.shape[-1] != self.n_sensors:
            raise ValueError(
                f"Expected trailing sensor dimension {self.n_sensors}, got {arr.shape}."
            )
        if self.log_transform:
            arr = np.exp(arr)
        src = arr @ self.operator.T
        if self.log_transform:
            src = np.log(np.maximum(src, 1e-12))
        return src

    def forward_project(self, source_ts: np.ndarray) -> np.ndarray:
        """Map source time series ``(..., n_time, n_regions)`` to ``(..., n_time, n_sensors)``."""
        arr = np.asarray(source_ts, dtype=np.float64)
        if arr.shape[-1] != self.n_regions:
            raise ValueError(
                f"Expected trailing region dimension {self.n_regions}, got {arr.shape}."
            )
        if self.log_transform:
            return np.log(np.maximum(np.exp(arr) @ self.gain.T, 1e-12))
        return arr @ self.gain.T

    def roundtrip_source(self, source_ts: np.ndarray) -> np.ndarray:
        """Apply forward gain + inverse operator to simulated source signals for sim/data symmetry."""
        return self.project_to_source(self.forward_project(source_ts))


def ptp_features(
    ts: np.ndarray,
    *,
    time_axis: int = 0,
    zscore: bool = False,
) -> np.ndarray:
    """Peak-to-peak amplitude per channel/region with optional per-simulation z-scoring."""
    arr = np.asarray(ts, dtype=np.float64)
    ptp = np.ptp(arr, axis=time_axis)
    if zscore:
        flat = ptp.reshape(-1)
        std = float(np.std(flat))
        if std > 1e-10:
            ptp = (ptp - float(np.mean(flat))) / std
    return np.asarray(ptp, dtype=np.float64)


def homotopic_fc_features(
    ts: np.ndarray,
    left_idx: Sequence[int],
    right_idx: Sequence[int],
    *,
    fcd_window: int = 5,
) -> Dict[str, float]:
    """Compute CAP 1000BRAINS aging macroscale FC/FCD summary statistics.

    Expects ``ts`` of shape ``(n_time, n_regions)`` and matched ``left_idx``,
    ``right_idx`` sequences indexing homotopic region pairs across hemispheres.
    Returns mean homotopic FC, mean interhemispheric FC, global FC mean/std,
    and interhemispheric FCD variance.
    """
    arr = np.asarray(ts, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D (n_time, n_regions) time series, got {arr.shape}.")
    nt, nn = arr.shape
    l_idx = np.asarray(left_idx, dtype=int)
    r_idx = np.asarray(right_idx, dtype=int)
    if l_idx.shape != r_idx.shape or l_idx.size == 0:
        raise ValueError("left_idx and right_idx must be non-empty arrays of equal length.")

    with np.errstate(divide="ignore", invalid="ignore"):
        fc = np.corrcoef(arr, rowvar=False)
    fc = np.nan_to_num(fc, nan=0.0, posinf=0.0, neginf=0.0)
    iu, ju = np.triu_indices(nn, k=1)
    fc_triu = fc[iu, ju]

    homotopic = fc[l_idx, r_idx]
    interh = fc[np.ix_(l_idx, r_idx)].ravel()

    # Sliding-window interhemispheric FCD variance
    w = max(2, min(int(fcd_window), nt))
    n_win = max(0, nt - w + 1)
    fcd_var = 0.0
    if n_win >= 3:
        vecs = np.empty((n_win, l_idx.size * r_idx.size), dtype=np.float64)
        for t0 in range(n_win):
            seg = arr[t0 : t0 + w]
            with np.errstate(divide="ignore", invalid="ignore"):
                c = np.corrcoef(seg, rowvar=False)
            c = np.nan_to_num(c, nan=0.0, posinf=0.0, neginf=0.0)
            vecs[t0] = c[np.ix_(l_idx, r_idx)].ravel()
        cov_w = np.cov(vecs)
        if cov_w.ndim == 2 and cov_w.shape[0] >= 2:
            wi, wj = np.triu_indices(cov_w.shape[0], k=1)
            fcd_var = float(np.var(cov_w[wi, wj]))

    return {
        "fc_mean": float(np.mean(fc_triu)),
        "fc_std": float(np.std(fc_triu)),
        "fc_homotopic_mean": float(np.mean(homotopic)),
        "fc_homotopic_std": float(np.std(homotopic)),
        "fc_interh_mean": float(np.mean(interh)),
        "fc_interh_std": float(np.std(interh)),
        "fcd_interh_var": float(fcd_var),
    }


def make_union_connectivity(
    template: Union[Connectivity, LatentConnectome],
    *,
    parc: Optional[Union[str, int]] = None,
    speed: float = 3.0,
    placeholder_weight: float = 1e-12,
    default_tract_length: float = 10.0,
) -> Connectivity:
    """Create a TVB ``Connectivity`` with dense off-diagonal CSR support.

    Ensures every off-diagonal edge ``(i != j)`` is present in the compiled
    CSR projection so per-simulation ``ProjectionWeights`` / ``ProjectionLengths``
    overrides can inject arbitrary cohort connectomes without changing CSR
    structure.
    """
    if isinstance(template, LatentConnectome):
        if parc is None:
            parc = template.parcs[0]
        base = template.decode_connectivity(
            template.prior_mean,
            parc,
            speed=speed,
            default_tract_length=default_tract_length,
        )
    else:
        base = copy.deepcopy(template)

    w = np.asarray(base.weights, dtype=np.float64).copy()
    nn = int(w.shape[0])
    off_diag = ~np.eye(nn, dtype=bool)
    w = np.where(off_diag & (w == 0.0), float(placeholder_weight), w)
    np.fill_diagonal(w, 0.0)
    base.weights = w
    if base.tract_lengths is None or base.tract_lengths.shape != (nn, nn):
        tl = np.full((nn, nn), float(default_tract_length), dtype=np.float64)
        np.fill_diagonal(tl, 0.0)
        base.tract_lengths = tl
    base.configure()
    return base


def _extract_csr_edges(
    matrices: np.ndarray, indptr: np.ndarray, indices: np.ndarray
) -> np.ndarray:
    """Extract CSR-ordered edge values ``(M, nnz)`` float32 from ``(M, N, N)`` matrices."""
    mats = np.asarray(matrices, dtype=np.float32)
    if mats.ndim == 2:
        mats = mats[None, :, :]
    if mats.ndim != 3:
        raise ValueError(
            f"Expected 2D (N, N) or 3D (M, N, N) connectivity matrices, got shape {mats.shape}."
        )
    n_rows = len(indptr) - 1
    max_col = int(np.max(indices)) + 1 if len(indices) > 0 else 0
    if mats.shape[1] != n_rows or mats.shape[2] < max_col:
        raise ValueError(
            f"Connectivity matrix shape {mats.shape[1:]} is incompatible with compiled "
            f"projection CSR dimensions ({n_rows}, >= {max_col})."
        )
    row_counts = np.diff(indptr)
    rows = np.repeat(np.arange(n_rows, dtype=np.intp), row_counts)
    cols = np.asarray(indices, dtype=np.intp)
    return np.ascontiguousarray(mats[:, rows, cols], dtype=np.float32)


def build_cohort_connectivity_overrides(
    compiled_net: Any,
    weights_batch: np.ndarray,
    *,
    lengths_batch: Optional[np.ndarray] = None,
    pool_indices: Optional[np.ndarray] = None,
    proj_idx: int = 0,
) -> List[Any]:
    """Build C++/WGSL ``SweepOverrideSpec`` overrides for per-simulation connectomes.

    Parameters
    ----------
    compiled_net : _cpp.ir.CompiledNetwork
        Compiled unified v2 network whose projection ``proj_idx`` defines the
        target CSR sparsity graph ``(indptr, indices)``.
    weights_batch : ndarray, shape ``(n_sweep, N, N)`` or ``(pool_size, N, N)``
        Weight matrices for each simulation (or pool entries when
        ``pool_indices`` is given).
    lengths_batch : ndarray, optional
        Optional tract-length matrices (mm) matching ``weights_batch.shape``.
    pool_indices : ndarray of int32, optional
        If provided (length ``n_sweep``), indexes into ``weights_batch`` (and
        ``lengths_batch``) so a compact pool of connectomes can be shared across
        thousands of simulations.
    proj_idx : int
        Projection index in ``compiled_net.projections``.
    """
    from tvb.simulator.backend.cpp import _cpp

    ir = _cpp.ir
    proj = compiled_net.projections[int(proj_idx)]
    indptr = np.asarray(proj.indptr, dtype=np.intp)
    indices = np.asarray(proj.indices, dtype=np.intp)
    pool_arr = (
        None
        if pool_indices is None
        else np.ascontiguousarray(pool_indices, dtype=np.int32).ravel()
    )

    w_edges = _extract_csr_edges(weights_batch, indptr, indices).ravel()
    overrides = [
        ir.SweepOverrideSpec(
            target=ir.OverrideTarget.ProjectionWeights,
            index=int(proj_idx),
            values=w_edges,
            pool_indices=pool_arr,
        )
    ]
    if lengths_batch is not None:
        l_edges = _extract_csr_edges(lengths_batch, indptr, indices).ravel()
        overrides.append(
            ir.SweepOverrideSpec(
                target=ir.OverrideTarget.ProjectionLengths,
                index=int(proj_idx),
                values=l_edges,
                pool_indices=pool_arr,
            )
        )
    return overrides


def _build_scalar_and_basis_overrides(
    sim: Any,
    net_spec: Any,
    compiled_net: Any,
    mon_specs: Sequence[Any],
    theta_phys: np.ndarray,
    *,
    dynamics_param_names: Sequence[str],
    dynamics_indices: Sequence[int],
    param_basis: Optional[LinearParameterBasis] = None,
    basis_param_name: Optional[str] = None,
    basis_indices: Optional[Sequence[int]] = None,
) -> List[Any]:
    """Lower dynamics scalar params and optional LinearParameterBasis into SweepOverrideSpecs."""
    from tvb.simulator.backend.cpp.ir_adapters import lower_sweep_overrides

    param_grid: Dict[str, np.ndarray] = {}
    for pname, col_idx in zip(dynamics_param_names, dynamics_indices):
        param_grid[str(pname)] = np.ascontiguousarray(
            theta_phys[:, int(col_idx)], dtype=np.float32
        )

    if param_basis is not None and basis_indices is not None:
        b_name = str(basis_param_name or param_basis.param_name)
        b_coeffs = theta_phys[:, list(basis_indices)]
        regional = np.asarray(param_basis.expand(b_coeffs), dtype=np.float32)  # (B, N)
        for node_i in range(param_basis.n_regions):
            param_grid[f"{b_name}[{node_i}]"] = np.ascontiguousarray(
                regional[:, node_i], dtype=np.float32
            )

    if not param_grid:
        return []
    return list(
        lower_sweep_overrides(
            sim,
            net_spec,
            compiled_net,
            param_grid,
            monitors=getattr(sim, "monitors", None),
            mon_specs=mon_specs,
        )
    )


def simulate_cohort_bank(
    simulator: Any,
    prior: Any,
    feature_extractor: Union[FeaturePipeline, Callable[[np.ndarray, np.ndarray], np.ndarray]],
    *,
    n_samples: int,
    latent_connectome: Optional[LatentConnectome] = None,
    parc: Optional[Union[str, int]] = None,
    connectome_indices: Optional[Sequence[int]] = None,
    param_basis: Optional[LinearParameterBasis] = None,
    basis_param_name: Optional[str] = None,
    basis_indices: Optional[Sequence[int]] = None,
    dynamics_param_names: Optional[Sequence[str]] = None,
    dynamics_indices: Optional[Sequence[int]] = None,
    sc_pool_size: Optional[int] = None,
    normalize_sc_max: bool = False,
    decode_lengths: bool = False,
    simulation_length: Optional[float] = None,
    burn_in_ms: float = 0.0,
    chunk_size: int = 256,
    device: str = "auto",
    seed: int = 42,
) -> SimulationBank:
    """Generate a CAP ``SimulationBank`` using batched C++/WGSL ``ProjectionWeights`` sweeps.

    Works seamlessly across neural mass models (MPR, SupHopf, Epileptor2D,
    Jansen-Rit, Wong-Wang, etc.) and observation modalities (ERP, CSD, BOLD,
    sEEG/EEG/MEG) with zero JAX or PyTorch dependency.
    """
    from tvb.simulator.backend.cpp import _cpp
    from tvb.simulator.backend.cpp.ir_adapters import lower_classic_simulator

    n_total = int(n_samples)
    if n_total <= 0:
        raise ValueError(f"n_samples must be positive, got {n_samples}.")

    theta = np.asarray(prior.sample(n_total, seed=int(seed)), dtype=np.float64)
    theta_phys = np.asarray(prior.apply_transform_batch(theta), dtype=np.float64)

    sim_work = copy.deepcopy(simulator)
    if simulation_length is not None:
        sim_work.simulation_length = float(simulation_length)
    if latent_connectome is not None:
        use_parc = parc if parc is not None else latent_connectome.parcs[0]
        sim_work.connectivity = make_union_connectivity(
            latent_connectome,
            parc=use_parc,
            speed=float(np.asarray(sim_work.connectivity.speed).ravel()[0])
            if getattr(sim_work, "connectivity", None) is not None
            else 3.0,
        )
    else:
        use_parc = parc

    sim_work.configure()
    ir = _cpp.ir
    net_spec, mon_specs, n_steps = lower_classic_simulator(
        sim_work,
        simulation_length=sim_work.simulation_length,
        profile=ir.ScientificProfile.UnifiedV2,
        rng_mode="philox",
    )
    compiled_net = ir.compile_network(net_spec)
    mon_plan = ir.plan_monitors(compiled_net, mon_specs)

    # Resolve parameter index mappings
    if latent_connectome is not None and connectome_indices is None and sc_pool_size is None:
        connectome_indices = list(range(latent_connectome.nlat))
    conn_idx = None if connectome_indices is None else [int(i) for i in connectome_indices]
    b_idx = None if basis_indices is None else [int(i) for i in basis_indices]

    if dynamics_param_names is None:
        used = set(conn_idx or ()) | set(b_idx or ())
        dyn_idx = [j for j in range(theta.shape[1]) if j not in used]
        dyn_names = [prior.names[j] for j in dyn_idx]
    else:
        dyn_names = [str(n) for n in dynamics_param_names]
        if dynamics_indices is not None:
            dyn_idx = [int(i) for i in dynamics_indices]
        else:
            name_to_col = {str(nm): j for j, nm in enumerate(prior.names)}
            dyn_idx = [name_to_col[nm] for nm in dyn_names]

    # Pre-sample compact SC pool if requested (e.g. CAP-VEP sc_pool)
    sc_pool_w: Optional[np.ndarray] = None
    sc_pool_l: Optional[np.ndarray] = None
    pool_assign: Optional[np.ndarray] = None
    if latent_connectome is not None and sc_pool_size is not None:
        rng_pool = np.random.default_rng(int(seed) + 7919)
        if decode_lengths and latent_connectome.has_lengths:
            sc_pool_w, sc_pool_l = latent_connectome.sample_connectome_pool(
                int(sc_pool_size),
                use_parc,
                seed=int(seed) + 17,
                normalize_max=normalize_sc_max,
                include_lengths=True,
            )
        else:
            sc_pool_w = latent_connectome.sample_connectome_pool(
                int(sc_pool_size),
                use_parc,
                seed=int(seed) + 17,
                normalize_max=normalize_sc_max,
                include_lengths=False,
            )
        pool_assign = rng_pool.integers(0, int(sc_pool_size), size=n_total, dtype=np.int32)

    is_pipeline = isinstance(feature_extractor, FeaturePipeline)
    feat_chunks: List[np.ndarray] = []
    valid_chunks: List[np.ndarray] = []

    eff_chunk = max(1, min(int(chunk_size), n_total))
    for start in range(0, n_total, eff_chunk):
        end = min(n_total, start + eff_chunk)
        bsz = end - start
        th_c = theta_phys[start:end]
        overrides: List[Any] = []

        if latent_connectome is not None:
            if sc_pool_w is not None and pool_assign is not None:
                overrides.extend(
                    build_cohort_connectivity_overrides(
                        compiled_net,
                        sc_pool_w,
                        lengths_batch=sc_pool_l,
                        pool_indices=pool_assign[start:end],
                    )
                )
            elif conn_idx is not None:
                z_c = th_c[:, conn_idx]
                w_c = latent_connectome.decode_weights(
                    z_c, use_parc, clip_positive=True, normalize_max=normalize_sc_max
                )
                l_c = (
                    latent_connectome.decode_lengths(z_c, use_parc)
                    if (decode_lengths and latent_connectome.has_lengths)
                    else None
                )
                overrides.extend(
                    build_cohort_connectivity_overrides(
                        compiled_net, w_c, lengths_batch=l_c
                    )
                )

        overrides.extend(
            _build_scalar_and_basis_overrides(
                sim_work,
                net_spec,
                compiled_net,
                mon_specs,
                th_c,
                dynamics_param_names=dyn_names,
                dynamics_indices=dyn_idx,
                param_basis=param_basis,
                basis_param_name=basis_param_name,
                basis_indices=b_idx,
            )
        )

        cfg = ir.SweepConfig()
        cfg.n_sweep = bsz
        cfg.n_steps = n_steps
        cfg.retain_traces = True
        cfg.has_seed = True
        cfg.seed = int(seed) + start * 101
        cfg.overrides = overrides
        if device and device != "auto":
            cfg.device = str(device)
            cfg.device_explicit = True

        runner = ir.SweepRunner(compiled_net, mon_plan, cfg)
        res = runner.run()
        had_nf = np.asarray(res.had_non_finite, dtype=bool)
        times_raw, data_raw = res.monitor_outputs[0]
        times = np.asarray(times_raw, dtype=np.float64)
        data = np.asarray(data_raw, dtype=np.float64)
        if burn_in_ms > 0.0:
            keep = times >= float(burn_in_ms)
            if np.any(keep):
                times = times[keep]
                data = data[:, keep]

        rows_feat: List[np.ndarray] = []
        row_ok = ~had_nf
        last_exc: Optional[Exception] = None
        for b in range(bsz):
            if not row_ok[b]:
                rows_feat.append(None)  # type: ignore[arg-type]
                continue
            try:
                if is_pipeline:
                    fv = np.asarray(
                        feature_extractor.extract((times, data[b])), dtype=np.float64
                    ).ravel()
                else:
                    fv = np.asarray(feature_extractor(times, data[b]), dtype=np.float64).ravel()
                if not np.all(np.isfinite(fv)):
                    row_ok[b] = False
                    rows_feat.append(None)  # type: ignore[arg-type]
                else:
                    rows_feat.append(fv)
            except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                last_exc = exc
                row_ok[b] = False
                rows_feat.append(None)  # type: ignore[arg-type]

        fdim = next((r.size for r in rows_feat if r is not None), 0)
        if fdim == 0:
            msg = "All simulations in chunk failed or produced non-finite features."
            if last_exc is not None:
                raise RuntimeError(f"{msg} Last error: {last_exc}") from last_exc
            raise RuntimeError(msg)
        chunk_mat = np.full((bsz, fdim), np.nan, dtype=np.float64)
        for b, r in enumerate(rows_feat):
            if r is not None:
                chunk_mat[b] = r
        feat_chunks.append(chunk_mat)
        valid_chunks.append(row_ok)

    x_all = np.vstack(feat_chunks)
    valid_all = np.concatenate(valid_chunks)
    bank = SimulationBank(
        theta=theta,
        features=x_all,
        valid_mask=valid_all,
        param_names=list(prior.names),
        prior_spec=prior.to_dict(),
        n_sims=n_total,
        n_valid=int(np.sum(valid_all)),
        seed=int(seed),
    )
    return bank


@dataclass
class PersonalizedECResult:
    """Result of CAPEC personalized effective connectivity inference.

    Applicable to any functional modality (ERP, CSD, rs-fMRI BOLD, MEG/EEG,
    sEEG): contains posterior samples over ``(z_sc, theta_dyn)``, decoded
    personalized structural connectivity ``SC(z_sc)``, effective connectivity
    ``EC = k * SC(z_sc)`` (with posterior uncertainty), and graph summaries.
    """

    parc: str
    posterior_samples: np.ndarray  # (S, D)
    param_names: List[str]
    z_sc_samples: np.ndarray  # (S, K)
    z_sc_mean: np.ndarray  # (K,)
    z_sc_std: np.ndarray  # (K,)
    dynamics_mean: Dict[str, float]
    dynamics_std: Dict[str, float]
    sc_mean: np.ndarray  # (N, N)
    sc_std: np.ndarray  # (N, N)
    ec_mean: np.ndarray  # (N, N)
    ec_std: np.ndarray  # (N, N)
    region_labels: np.ndarray
    lengths_mean: Optional[np.ndarray] = None
    coupling_param: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def n_regions(self) -> int:
        return int(self.ec_mean.shape[0])

    @property
    def ec_index(self) -> float:
        """Scalar effective connectivity strength (mean off-diagonal EC)."""
        n = self.n_regions
        iu, ju = np.triu_indices(n, k=1)
        return float(np.mean(self.ec_mean[iu, ju]))

    def graph_metrics(self) -> Dict[str, Any]:
        """Basic graph-theoretic summary of the inferred personalized EC."""
        w = np.asarray(self.ec_mean, dtype=np.float64)
        n = w.shape[0]
        iu, ju = np.triu_indices(n, k=1)
        edges = w[iu, ju]
        strength = np.sum(w, axis=1)
        return {
            "ec_index": float(np.mean(edges)),
            "ec_edge_std": float(np.std(edges)),
            "node_strength": strength,
            "mean_node_strength": float(np.mean(strength)),
            "max_node_strength": float(np.max(strength)),
            "mean_posterior_edge_std": float(np.mean(self.ec_std[iu, ju])),
        }

    def to_connectivity(self, *, use_ec: bool = False, speed: float = 3.0) -> Connectivity:
        """Convert inferred personalized SC (or EC) into a configured TVB ``Connectivity``."""
        mat = self.ec_mean if use_ec else self.sc_mean
        nn = mat.shape[0]
        tl = (
            self.lengths_mean.copy()
            if self.lengths_mean is not None
            else np.full((nn, nn), 10.0, dtype=np.float64)
        )
        np.fill_diagonal(tl, 0.0)
        conn = Connectivity(
            weights=mat.copy(),
            tract_lengths=tl,
            region_labels=self.region_labels.copy(),
            centres=np.zeros((nn, 3), dtype=np.float64),
            speed=np.array([float(speed)], dtype=np.float64),
            undirected=True,
        )
        conn.configure()
        return conn


class CohortAmortizedEC:
    """Standard Cohort-Amortized Personalized Effective Connectivity (CAPEC) workflow.

    Modality-agnostic: works identically for ERP, CSD, rs-fMRI BOLD, MEG/EEG,
    or sEEG feature vectors. Jointly infers connectome latent coordinates
    ``z_sc`` and dynamical parameters ``theta_dyn`` from functional observations
    alone (no subject dMRI required), decoding personalized SC and EC
    ``k * W(z_sc)`` with full posterior uncertainty, plus optional fast
    :class:`LatentSurrogate` compilation.
    """

    def __init__(
        self,
        latent_connectome: LatentConnectome,
        parc: Union[str, int],
        dynamics_prior: Any,
        *,
        coupling_param: Optional[str] = None,
        estimator: str = "NSF",
        estimator_kwargs: Optional[Dict[str, Any]] = None,
        backend: str = "auto",
    ) -> None:
        self.latent_connectome = latent_connectome
        self.parc = latent_connectome.parcs[latent_connectome._parc_index(parc)]
        self.dynamics_prior = dynamics_prior
        self.sc_prior = latent_connectome.prior(prefix="z_sc")
        self.joint_prior = ProductPrior([self.sc_prior, dynamics_prior])
        self.coupling_param = coupling_param
        self.npe = NPE(
            estimator=estimator,
            estimator_kwargs=estimator_kwargs,
            backend=backend,
        )
        self.surrogate: Optional[LatentSurrogate] = None
        self.bank: Optional[SimulationBank] = None
        self._normalize_sc_max: bool = False

    @property
    def n_lat(self) -> int:
        return self.latent_connectome.nlat

    @property
    def dynamics_names(self) -> List[str]:
        return list(self.dynamics_prior.names)

    def fit_from_bank(
        self,
        bank: SimulationBank,
        *,
        fit_surrogate: bool = False,
        surrogate_kwargs: Optional[Dict[str, Any]] = None,
        **npe_train_kwargs: Any,
    ) -> "CohortAmortizedEC":
        """Train the amortized posterior (and optional :class:`LatentSurrogate`) on a SimulationBank."""
        valid = np.asarray(bank.valid_mask, dtype=bool)
        theta = np.asarray(bank.theta, dtype=np.float64)[valid]
        x = np.asarray(bank.features, dtype=np.float64)[valid]
        self.bank = bank
        self.npe.fit(self.joint_prior, theta, x, **npe_train_kwargs)
        if fit_surrogate:
            skw = dict(surrogate_kwargs or {})
            hidden = skw.pop("hidden_dims", (128, 128))
            ens = skw.pop("ensemble_size", 1)
            self.surrogate = LatentSurrogate(
                hidden_dims=hidden,
                ensemble_size=ens,
                param_names=list(self.joint_prior.names),
            )
            self.surrogate.fit(theta, x, **skw)
        return self

    def fit(
        self,
        simulator: Any,
        feature_extractor: Union[FeaturePipeline, Callable[[np.ndarray, np.ndarray], np.ndarray]],
        *,
        n_samples: int = 1024,
        simulation_length: Optional[float] = None,
        burn_in_ms: float = 0.0,
        normalize_sc_max: bool = False,
        decode_lengths: bool = False,
        chunk_size: int = 256,
        device: str = "auto",
        seed: int = 42,
        fit_surrogate: bool = False,
        surrogate_kwargs: Optional[Dict[str, Any]] = None,
        **npe_train_kwargs: Any,
    ) -> "CohortAmortizedEC":
        """End-to-end: simulate cohort bank on CPU/WGSL GPU and train NPE (+ optional surrogate)."""
        self._normalize_sc_max = bool(normalize_sc_max)
        bank = simulate_cohort_bank(
            simulator,
            self.joint_prior,
            feature_extractor,
            n_samples=n_samples,
            latent_connectome=self.latent_connectome,
            parc=self.parc,
            connectome_indices=list(range(self.n_lat)),
            dynamics_param_names=self.dynamics_names,
            dynamics_indices=list(range(self.n_lat, self.joint_prior.dim)),
            normalize_sc_max=normalize_sc_max,
            decode_lengths=decode_lengths,
            simulation_length=simulation_length,
            burn_in_ms=burn_in_ms,
            chunk_size=chunk_size,
            device=device,
            seed=seed,
        )
        return self.fit_from_bank(
            bank,
            fit_surrogate=fit_surrogate,
            surrogate_kwargs=surrogate_kwargs,
            **npe_train_kwargs,
        )

    def infer(
        self,
        x_obs: np.ndarray,
        *,
        n_samples: int = 500,
        coupling_param: Optional[str] = None,
        normalize_sc_max: Optional[bool] = None,
        seed: int = 0,
    ) -> PersonalizedECResult:
        """Infer personalized SC, EC, and dynamics posterior from observed features ``x_obs``."""
        eff_norm_max = (
            self._normalize_sc_max if normalize_sc_max is None else bool(normalize_sc_max)
        )
        samples = np.asarray(
            self.npe.sample(np.asarray(x_obs, dtype=np.float64), n_samples=int(n_samples), seed=int(seed)),
            dtype=np.float64,
        )
        samples_phys = np.asarray(
            self.joint_prior.apply_transform_batch(samples), dtype=np.float64
        )
        z_s = samples_phys[:, : self.n_lat]
        dyn_s = samples_phys[:, self.n_lat :]

        sc_s = self.latent_connectome.decode_weights(
            z_s, self.parc, clip_positive=True, normalize_max=eff_norm_max
        )
        sc_mean = np.mean(sc_s, axis=0)
        sc_std = np.std(sc_s, axis=0)

        dyn_mean = {
            nm: float(np.mean(dyn_s[:, i])) for i, nm in enumerate(self.dynamics_names)
        }
        dyn_std = {
            nm: float(np.std(dyn_s[:, i])) for i, nm in enumerate(self.dynamics_names)
        }

        c_name = coupling_param if coupling_param is not None else self.coupling_param
        if c_name is None and len(self.dynamics_names) > 0:
            # Auto-detect common coupling parameter names
            for cand in self.dynamics_names:
                low = cand.lower()
                if low in ("a", "g", "k", "coupling.a", "coupling.scale", "connectivity.scale"):
                    c_name = cand
                    break

        if c_name is not None and c_name in self.dynamics_names:
            c_col = self.dynamics_names.index(c_name)
            c_vals = dyn_s[:, c_col][:, None, None]
            ec_s = c_vals * sc_s
        else:
            ec_s = sc_s

        lengths_mean = None
        if self.latent_connectome.has_lengths:
            idx = self.latent_connectome._parc_index(self.parc)
            if self.latent_connectome.w_dec_len[idx] is not None:
                lengths_mean = np.mean(
                    self.latent_connectome.decode_lengths(z_s, self.parc), axis=0
                )

        return PersonalizedECResult(
            parc=self.parc,
            posterior_samples=samples,
            param_names=list(self.joint_prior.names),
            z_sc_samples=z_s,
            z_sc_mean=np.mean(z_s, axis=0),
            z_sc_std=np.std(z_s, axis=0),
            dynamics_mean=dyn_mean,
            dynamics_std=dyn_std,
            sc_mean=sc_mean,
            sc_std=sc_std,
            ec_mean=np.mean(ec_s, axis=0),
            ec_std=np.std(ec_s, axis=0),
            region_labels=self.latent_connectome.region_labels(self.parc),
            lengths_mean=lengths_mean,
            coupling_param=c_name,
        )

    def evaluate_recovery(
        self,
        theta_test: np.ndarray,
        x_test: np.ndarray,
        *,
        n_posterior_samples: int = 256,
        seed: int = 0,
    ) -> Dict[str, Any]:
        """Run standard CAP calibration (shrinkage, z-score, HPD coverage, SBC) on held-out pairs."""
        report = evaluate_calibration(
            self.npe,
            self.joint_prior,
            np.asarray(theta_test, dtype=np.float64),
            np.asarray(x_test, dtype=np.float64),
            n_posterior_samples=int(n_posterior_samples),
            seed=int(seed),
        )
        return {
            "calibration_report": report,
            "shrinkage_mean": np.mean(report.shrinkage, axis=0),
            "z_score_mean": np.mean(np.abs(report.z_scores), axis=0),
            "hpd_coverage": report.hpd_coverage,
        }

    def save_posterior(self, path: Union[str, Path]) -> Path:
        """Save the trained NPE as a native TVB ``AmortizedPosterior`` artifact."""
        post = AmortizedPosterior(
            estimator_kind=self.npe.estimator_kind,
            ensemble_size=self.npe.ensemble_size,
            param_names=list(self.joint_prior.names),
            prior_spec=self.joint_prior.to_dict(),
            tvbn_blob=np.frombuffer(self.npe.to_bytes(), dtype=np.uint8),
            backend_kind=self.npe.backend,
            training_metadata={
                "parc": self.parc,
                "n_lat": self.n_lat,
                "coupling_param": self.coupling_param,
                "param_dim": self.npe.param_dim,
                "feature_dim": self.npe.feature_dim,
            },
        )
        out = Path(path)
        post.save(out)
        return out

# -*- coding: utf-8 -*-
"""Helpers for reproducing Pang et al. (2023), Nature 618:566-574."""

from __future__ import annotations

import os
import pathlib
import time
from typing import Dict, List, Tuple

import gdist
import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import tvb_data
from scipy.stats import pearsonr
from tvb.analyzers import apply_balloon_windkessel
from tvb.basic.neotraits.api import Final, List as TList, NArray, Range
from tvb.datatypes.connectivity import Connectivity
from tvb.datatypes.surfaces import CorticalSurface
from tvb.simulator import coupling, integrators, models, monitors, noise, simulator
from tvb.simulator.backend.cpp import expr_compiler
from tvb.simulator.mosaic import NetworkSet, Subnetwork
from tvb.simulator.mosaic.simulator import Simulator as MosaicSimulator

from paper_reproductions.data_utils import compose_paired_figure


TASK_NAMES = (
    "Social",
    "Motor",
    "Gambling",
    "Working memory",
    "Language",
    "Emotion",
    "Relational",
)


class DampedWaveModeExpr(models.Model):
    """Per-mode damped neural field wave equation (Pang et al., 2023; Robinson et al., 2003).

    Equations for eigenmode k with Laplace-Beltrami eigenvalue lambda_k:
        d(phi)/dt = vel
        d(vel)/dt = gamma_s^2 * (q_drive - (2 / gamma_s) * vel - phi * (1 + r_s^2 * mode_lambda))
    Time units: ms (gamma_s = 0.116 ms^-1 = 116 s^-1, r_s = 30.0 mm).
    """

    gamma_s = NArray(
        label="Damping rate [ms^-1]",
        default=np.array([0.116]),
        domain=Range(lo=0.01, hi=1.0, step=0.005),
    )
    r_s = NArray(
        label="Spatial length scale [mm]",
        default=np.array([30.0]),
        domain=Range(lo=1.0, hi=100.0, step=1.0),
    )
    mode_lambda = NArray(
        label="Eigenvalue [mm^-2]",
        default=np.array([0.0]),
        domain=Range(lo=0.0, hi=10.0, step=1e-4),
    )
    q_drive = NArray(
        label="External modal drive",
        default=np.array([0.0]),
        domain=Range(lo=-100.0, hi=100.0, step=0.1),
    )

    state_variables = ["phi", "vel"]
    _nvar = 2
    cvar = np.array([0], dtype=np.int32)
    state_variable_range = Final(
        default={"phi": np.array([-5.0, 5.0]), "vel": np.array([-5.0, 5.0])}
    )
    variables_of_interest = TList(of=str, default=("phi",))
    parameter_names = TList(
        of=str, default=["gamma_s", "r_s", "mode_lambda", "q_drive"]
    )
    dfun_intermediates = Final(
        default=[
            ("g2", "gamma_s * gamma_s"),
            ("k_eff", "1.0 + r_s * r_s * mode_lambda"),
        ]
    )
    state_variable_dfuns = Final(
        default={
            "phi": "vel",
            "vel": "g2 * (q_drive + c_0 - (2.0 / gamma_s) * vel - phi * k_eff)",
        }
    )

    def dfun(self, state_variables, coupling_term, local_coupling=0.0):
        phi, vel = state_variables[0], state_variables[1]
        c0 = coupling_term[0]
        g = self.gamma_s
        k_eff = 1.0 + (self.r_s ** 2) * self.mode_lambda
        dphi = vel
        dvel = (g ** 2) * (self.q_drive + c0 - (2.0 / g) * vel - phi * k_eff)
        return np.array([dphi, dvel])


def verify_exprvm_parity(model: models.Model, state: np.ndarray, cpl: np.ndarray) -> float:
    """Compare one-step pure-Python Euler dfun against compiled C++ ExprVm MosaicSimulator."""
    model.variables_of_interest = ("phi", "vel")
    model.configure()
    expr_compiler.ensure_custom_expr_model(model)
    dt = 0.05
    d_py = model.dfun(state[:, None, :], cpl[:, None, :])[:, 0, 0]
    x_next_py = state[:, 0] + dt * d_py
    sn = Subnetwork(
        name="parity_check",
        model=model,
        scheme=integrators.EulerDeterministic(dt=dt),
        nnodes=1,
    )
    msim = MosaicSimulator(
        nets=NetworkSet(subnets=[sn]),
        monitors=[monitors.Raw()],
        simulation_length=dt,
        backend="cpp",
    )
    [(_, y)] = msim.run(initial_conditions=[state[:, None, :].astype(np.float64)])
    x_next_cpp = y[0, :, 0, 0]
    return float(np.max(np.abs((x_next_py - x_next_cpp) / dt)))


def load_tvb_lh_cortex_and_connectome() -> Dict[str, np.ndarray]:
    """Load bundled TVB cortex_16384.zip (LH), connectivity_76.zip, and regionMapping."""
    cs = CorticalSurface.from_file("cortex_16384.zip")
    cs.configure()
    conn = Connectivity.from_file("connectivity_76.zip")
    conn.speed = np.array([10.0])
    conn.configure()

    td = os.path.dirname(tvb_data.__file__)
    rm_path = os.path.join(td, "regionMapping", "regionMapping_16k_76.txt")
    rm_full = np.loadtxt(rm_path, dtype=int)

    n = len(cs.vertices)
    tri = cs.triangles
    rows = np.concatenate([tri[:, 0], tri[:, 1], tri[:, 2], tri[:, 1], tri[:, 2], tri[:, 0]])
    cols = np.concatenate([tri[:, 1], tri[:, 2], tri[:, 0], tri[:, 0], tri[:, 1], tri[:, 2]])
    adj = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    _, labels = sp.csgraph.connected_components(adj, directed=False)

    # Verify the left hemisphere directly via region labels ('l*' prefix) and positive mean y (L-R axis).
    comp_lh = [
        c for c in range(2) if all(str(conn.region_labels[r]).startswith("l") for r in np.unique(rm_full[labels == c]))
    ]
    lh_comp = comp_lh[0] if comp_lh else int(np.argmax([cs.vertices[labels == c, 1].mean() for c in range(2)]))
    lh_mask = labels == lh_comp
    lh_idx = np.where(lh_mask)[0]

    remap = -np.ones(n, dtype=np.int32)
    remap[lh_idx] = np.arange(len(lh_idx), dtype=np.int32)
    lh_tris = remap[tri[np.all(lh_mask[tri], axis=1)]]
    lh_verts = cs.vertices[lh_idx].astype(np.float64)
    lh_rm = rm_full[lh_idx]
    lh_regions = np.unique(lh_rm)

    return {
        "verts": lh_verts,
        "tris": lh_tris,
        "region_map": lh_rm,
        "lh_regions": lh_regions,
        "lh_indices": lh_idx,
        "connectivity": conn,
        "sc_weights": conn.weights.copy(),
        "sc_lengths": conn.tract_lengths.copy(),
        "region_labels": conn.region_labels.copy(),
    }


def compute_cotangent_lbo(verts: np.ndarray, tris: np.ndarray) -> Tuple[sp.csc_matrix, sp.csc_matrix]:
    """Assemble cotangent Laplace-Beltrami stiffness S and lumped mass M matrices."""
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    e0, e1, e2 = v2 - v1, v0 - v2, v1 - v0

    cross = np.cross(e2, -e1)
    area = 0.5 * np.linalg.norm(cross, axis=1)
    area_safe = np.maximum(area, 1e-10)

    def _cot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        dot = np.sum(a * b, axis=1)
        return np.clip(dot / (2.0 * area_safe), -50.0, 50.0)

    c0 = 0.5 * _cot(-e1, e2)
    c1 = 0.5 * _cot(-e2, e0)
    c2 = 0.5 * _cot(-e0, e1)

    i0, i1, i2 = tris[:, 0], tris[:, 1], tris[:, 2]
    rows = np.concatenate([i1, i2, i2, i0, i0, i1, i0, i1, i2])
    cols = np.concatenate([i2, i1, i0, i2, i1, i0, i0, i1, i2])
    vals = np.concatenate([-c0, -c0, -c1, -c1, -c2, -c2, c1 + c2, c0 + c2, c0 + c1])
    n = len(verts)
    stiffness = sp.csr_matrix((vals, (rows, cols)), shape=(n, n)).tocsc()

    mass_diag = np.zeros(n, dtype=np.float64)
    a3 = area_safe / 3.0
    np.add.at(mass_diag, i0, a3)
    np.add.at(mass_diag, i1, a3)
    np.add.at(mass_diag, i2, a3)
    mass = sp.diags(np.maximum(mass_diag, 1e-8), format="csc")
    return stiffness, mass


def _symmetric_graph_laplacian(adj: sp.csr_matrix) -> sp.csc_matrix:
    """Compute unnormalized symmetric graph Laplacian L = D - W."""
    w = 0.5 * (adj + adj.T)
    w.setdiag(0.0)
    w.eliminate_zeros()
    deg = np.asarray(w.sum(axis=1)).ravel()
    return (sp.diags(deg) - w).tocsc()


def _surface_knn_edr_graph(
    verts: np.ndarray, tris: np.ndarray, lam_edr: float = 0.12
) -> sp.csr_matrix:
    """Build sparse 2-ring surface neighborhood EDR affinity matrix."""
    n = len(verts)
    rows = np.concatenate([tris[:, 0], tris[:, 1], tris[:, 2], tris[:, 1], tris[:, 2], tris[:, 0]])
    cols = np.concatenate([tris[:, 1], tris[:, 2], tris[:, 0], tris[:, 0], tris[:, 1], tris[:, 2]])
    ones = np.ones(len(rows), dtype=np.float64)
    ring1 = sp.csr_matrix((ones, (rows, cols)), shape=(n, n))
    ring1.data[:] = 1.0
    ring2 = (ring1 @ ring1).tocoo()
    mask = ring2.row != ring2.col
    r, c = ring2.row[mask], ring2.col[mask]
    d = np.linalg.norm(verts[r] - verts[c], axis=1)
    w = np.exp(-lam_edr * d)
    return sp.csr_matrix((w, (r, c)), shape=(n, n))


def _build_connectome_vertex_graph(
    ring1: sp.csr_matrix,
    region_map: np.ndarray,
    sc_weights: np.ndarray,
    lh_regions: np.ndarray,
    density_matched: bool,
    rng: np.random.Generator,
) -> sp.csr_matrix:
    """Combine local surface mesh adjacency with long-range SC edges (Pang Fig. 2a)."""
    n = ring1.shape[0]
    w_sc = sc_weights[np.ix_(lh_regions, lh_regions)].copy()
    np.fill_diagonal(w_sc, 0.0)
    w_sc /= max(float(w_sc.max()), 1e-8)

    reg_verts = {int(r): np.where(region_map == r)[0] for r in lh_regions}
    rows, cols, vals = [], [], []
    n_edges_per_pair = 4 if density_matched else 14
    pairs = np.argwhere(np.triu(w_sc, k=1) > 0.08)
    for ia, ib in pairs:
        va = reg_verts[int(lh_regions[ia])]
        vb = reg_verts[int(lh_regions[ib])]
        k = min(n_edges_per_pair, len(va), len(vb))
        if k == 0:
            continue
        sa = rng.choice(va, size=k, replace=False)
        sb = rng.choice(vb, size=k, replace=False)
        wt = float(w_sc[ia, ib]) * (0.35 if density_matched else 0.85)
        rows.extend(np.concatenate([sa, sb]))
        cols.extend(np.concatenate([sb, sa]))
        vals.extend(np.full(2 * k, wt))

    lr = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))
    return (ring1 + lr).tocsr()


def _solve_modes(mat: sp.csc_matrix, mass: sp.csc_matrix | None, n_modes: int) -> Tuple[np.ndarray, np.ndarray]:
    """Solve smallest n_modes eigenpairs using shift-invert eigsh."""
    evals, evecs = spla.eigsh(mat, k=n_modes, M=mass, sigma=-1e-4, which="LM")
    order = np.argsort(np.maximum(evals, 0.0))
    evals = np.maximum(evals[order], 0.0)
    evecs = evecs[:, order]
    # Normalize columns to unit mass norm (or unit L2 norm for graph Laplacians).
    for k in range(evecs.shape[1]):
        v = evecs[:, k]
        nrm = float(np.sqrt(v @ (mass @ v))) if mass is not None else float(np.linalg.norm(v))
        if nrm > 1e-12:
            evecs[:, k] = v / nrm
    return evals, evecs


def _bases_cache_path(n_modes: int) -> pathlib.Path:
    return pathlib.Path.home() / ".cache" / "tvb_paper_reproductions" / "pang2023" / f"bases_{n_modes}_lh_v1.npz"


def _load_or_cache_bases(
    data: Dict[str, np.ndarray], n_modes: int
) -> Dict[str, object] | None:
    cache_path = _bases_cache_path(n_modes)
    if not cache_path.exists():
        return None
    t0 = time.perf_counter()
    z = np.load(cache_path)
    out: Dict[str, object] = {}
    for name in ("Geometric", "EDR", "Connectome", "Connectome (density matched)"):
        key = name.replace(" ", "_").replace("(", "").replace(")", "")
        out[name] = (z[f"eval_{key}"], z[f"evec_{key}"])
    out["mass"] = sp.diags(z["mass_diag"], format="csc")
    out["v1_seed"] = int(z["v1_seed"])
    out["gdist_v1"] = z["gdist_v1"]
    out["wavelengths_mm"] = z["wavelengths_mm"]
    out["cold_elapsed_s"] = float(z["cold_elapsed_s"]) if "cold_elapsed_s" in z else 0.0
    out["elapsed_s"] = time.perf_counter() - t0
    out["cache_hit"] = True
    return out


def _save_bases_cache(bases: Dict[str, object], n_modes: int) -> None:
    cache_path = _bases_cache_path(n_modes)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, np.ndarray] = {
        "mass_diag": bases["mass"].diagonal(),
        "v1_seed": np.array(bases["v1_seed"]),
        "gdist_v1": bases["gdist_v1"],
        "wavelengths_mm": bases["wavelengths_mm"],
        "cold_elapsed_s": np.array(bases["cold_elapsed_s"]),
    }
    for name in ("Geometric", "EDR", "Connectome", "Connectome (density matched)"):
        key = name.replace(" ", "_").replace("(", "").replace(")", "")
        payload[f"eval_{key}"] = bases[name][0]
        payload[f"evec_{key}"] = bases[name][1]
    np.savez(cache_path, **payload)


def _select_occipital_v1_seed(data: Dict[str, np.ndarray]) -> int:
    """Select posterior occipital pole vertex inside lV1 (x is AP in cortex_16384)."""
    verts = data["verts"]
    rm = data["region_map"]
    labels = [str(lbl) for lbl in data["region_labels"]]
    if "lV1" in labels:
        v1_idx = np.where(rm == labels.index("lV1"))[0]
        if v1_idx.size > 0:
            return int(v1_idx[int(np.argmin(verts[v1_idx, 0]))])
    return int(np.argmin(verts[:, 0]))


def compute_all_eigenmode_bases(data: Dict[str, np.ndarray], n_modes: int = 200) -> Dict[str, object]:
    """Compute Geometric (LBO), EDR, Connectome, and density-matched Connectome eigenmodes."""
    cached = _load_or_cache_bases(data, n_modes)
    if cached is not None:
        return cached
    t0 = time.perf_counter()
    verts, tris = data["verts"], data["tris"]
    stiff, mass = compute_cotangent_lbo(verts, tris)
    eval_geo, evec_geo = _solve_modes(stiff, mass, n_modes)

    edr_adj = _surface_knn_edr_graph(verts, tris, lam_edr=0.12)
    eval_edr, evec_edr = _solve_modes(_symmetric_graph_laplacian(edr_adj), None, n_modes)

    n = len(verts)
    rows = np.concatenate([tris[:, 0], tris[:, 1], tris[:, 2], tris[:, 1], tris[:, 2], tris[:, 0]])
    cols = np.concatenate([tris[:, 1], tris[:, 2], tris[:, 0], tris[:, 0], tris[:, 1], tris[:, 2]])
    ring1 = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    ring1.data[:] = 1.0

    rng = np.random.default_rng(42)
    sc_adj = _build_connectome_vertex_graph(
        ring1, data["region_map"], data["sc_weights"], data["lh_regions"], False, rng
    )
    sc_dm_adj = _build_connectome_vertex_graph(
        ring1, data["region_map"], data["sc_weights"], data["lh_regions"], True, rng
    )
    eval_sc, evec_sc = _solve_modes(_symmetric_graph_laplacian(sc_adj), None, n_modes)
    eval_dm, evec_dm = _solve_modes(_symmetric_graph_laplacian(sc_dm_adj), None, n_modes)

    # Geodesic distance from verified posterior occipital pole (lV1 seed) using gdist.
    v1_seed = _select_occipital_v1_seed(data)
    gdist_v1 = gdist.compute_gdist(verts, tris, np.array([v1_seed], dtype=np.int32))
    wavelengths_mm = 2.0 * np.pi / np.sqrt(np.maximum(eval_geo[1:], 1e-6))
    elapsed = time.perf_counter() - t0

    bases: Dict[str, object] = {
        "Geometric": (eval_geo, evec_geo),
        "EDR": (eval_edr, evec_edr),
        "Connectome": (eval_sc, evec_sc),
        "Connectome (density matched)": (eval_dm, evec_dm),
        "mass": mass,
        "v1_seed": v1_seed,
        "gdist_v1": gdist_v1,
        "wavelengths_mm": wavelengths_mm,
        "cold_elapsed_s": elapsed,
        "elapsed_s": elapsed,
        "cache_hit": False,
    }
    _save_bases_cache(bases, n_modes)
    return bases


def _parcellate_series(
    vertex_ts: np.ndarray, region_map: np.ndarray, lh_regions: np.ndarray
) -> np.ndarray:
    """Average vertex time series (T, V) into LH regions (T, R)."""
    out = np.zeros((vertex_ts.shape[0], len(lh_regions)), dtype=np.float64)
    for i, r in enumerate(lh_regions):
        mask = region_map == r
        if mask.any():
            out[:, i] = vertex_ts[:, mask].mean(axis=1)
    return out


def _fc_matrix(ts: np.ndarray) -> np.ndarray:
    """Compute zero-diagonal Pearson functional connectivity matrix."""
    fc = np.corrcoef(ts.T)
    fc = np.nan_to_num(fc, nan=0.0)
    np.fill_diagonal(fc, 0.0)
    return fc


def _upper_corr(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation of upper triangles of two square matrices."""
    iu = np.triu_indices(a.shape[0], k=1)
    return float(pearsonr(a[iu], b[iu]).statistic)


def run_wave_model_and_wong_wang_baseline(
    data: Dict[str, np.ndarray], bases: Dict[str, object]
) -> Dict[str, object]:
    """Run damped neural field wave equation (TVB ExprVm) + BOLD + ReducedWongWang baseline."""
    eval_geo, evec_geo = bases["Geometric"]
    mass = bases["mass"]
    n_modes = evec_geo.shape[1]

    # 1. Parity check for custom ExprVm wave model (zero coupling).
    parity_model = DampedWaveModeExpr(
        gamma_s=np.array([0.116]), r_s=np.array([30.0]), mode_lambda=np.array([float(eval_geo[5])])
    )
    parity_diff = verify_exprvm_parity(
        parity_model, np.array([[0.2], [-0.01]]), np.array([[0.0]])
    )

    # 2. V1-like occipital pulse evoked wave (matching demo_wave_model_simulation.m).
    gdist_v1 = bases["gdist_v1"]
    stim_spatial = np.exp(-0.5 * (gdist_v1 / 12.0) ** 2)
    q_evoke = evec_geo.T @ (mass @ stim_spatial)
    evoke_model = DampedWaveModeExpr(
        gamma_s=np.array([0.116]), r_s=np.array([30.0]), mode_lambda=eval_geo, q_drive=q_evoke * 20.0
    )
    evoke_model.variables_of_interest = ("phi", "vel")
    sn_ev = Subnetwork(
        name="wave_evoke",
        model=evoke_model,
        scheme=integrators.HeunDeterministic(dt=0.5),
        nnodes=n_modes,
    )
    ev_len_ms = 12.0
    msim_ev = MosaicSimulator(
        nets=NetworkSet(subnets=[sn_ev]),
        monitors=[monitors.TemporalAverage(period=1.0)],
        simulation_length=ev_len_ms,
        backend="cpp",
    )
    [(t_on, y_on)] = msim_ev.run(initial_conditions=[np.zeros((2, n_modes, 1))])
    x_mid = y_on[-1:, 0, :, 0].reshape(1, n_modes, 1)
    vel_mid = y_on[-1:, 1, :, 0].reshape(1, n_modes, 1)
    ic_free = np.concatenate([x_mid, vel_mid], axis=0)

    free_model = DampedWaveModeExpr(
        gamma_s=np.array([0.116]), r_s=np.array([30.0]), mode_lambda=eval_geo, q_drive=np.zeros(n_modes)
    )
    sn_free = Subnetwork(
        name="wave_free",
        model=free_model,
        scheme=integrators.HeunDeterministic(dt=0.5),
        nnodes=n_modes,
    )
    msim_free = MosaicSimulator(
        nets=NetworkSet(subnets=[sn_free]),
        monitors=[monitors.TemporalAverage(period=2.0)],
        simulation_length=100.0,
        backend="cpp",
    )
    [(t_free, y_free)] = msim_free.run(initial_conditions=[ic_free])
    evoked_modes = np.vstack([y_on[:, 0, :, 0], y_free[:, 0, :, 0]])
    evoked_t = np.concatenate([t_on, t_free + ev_len_ms])
    evoked_surf = evoked_modes @ evec_geo.T

    # 3. Spontaneous resting-state waves (stochastic drive in TVB ExprVm) -> Balloon-Windkessel BOLD.
    rest_model = DampedWaveModeExpr(
        gamma_s=np.array([0.116]), r_s=np.array([30.0]), mode_lambda=eval_geo, q_drive=np.zeros(n_modes)
    )
    nsig = np.array([0.0, 0.22])
    sn_rest = Subnetwork(
        name="wave_rest",
        model=rest_model,
        scheme=integrators.HeunStochastic(dt=2.0, noise=noise.Additive(nsig=nsig)),
        nnodes=n_modes,
    )
    msim_rest = MosaicSimulator(
        nets=NetworkSet(subnets=[sn_rest]),
        monitors=[monitors.TemporalAverage(period=10.0)],
        simulation_length=120_000.0,
        backend="cpp",
    )
    [(t_rest, y_rest)] = msim_rest.run(
        initial_conditions=[np.zeros((2, n_modes, 1))], noise_seed=2023
    )
    mode_rest = y_rest[:, 0, :, 0]
    parcel_basis = _parcellate_series(evec_geo.T, data["region_map"], data["lh_regions"])
    parcel_neural = mode_rest @ parcel_basis
    parcel_neural_z = (parcel_neural - parcel_neural.mean(axis=0)) / (
        parcel_neural.std(axis=0) + 1e-8
    )
    t_bold, bold_wave = apply_balloon_windkessel(
        0.15 * parcel_neural_z, dt_ms=10.0, tr_ms=720.0
    )
    bold_wave = bold_wave[15:]  # discard hemodynamic transient
    fc_wave = _fc_matrix(bold_wave)

    # 4. TVB ReducedWongWang baseline on connectivity_76.zip -> apply_balloon_windkessel (matched z-score scale).
    conn = data["connectivity"]
    rww = models.ReducedWongWang(w=np.array([0.9]), I_o=np.array([0.33]))
    sim_rww = simulator.Simulator(
        model=rww,
        connectivity=conn,
        coupling=coupling.Linear(a=np.array([0.04])),
        integrator=integrators.HeunStochastic(
            dt=1.0, noise=noise.Additive(nsig=np.array([0.002]), noise_seed=2023)
        ),
        monitors=(monitors.TemporalAverage(period=10.0),),
        initial_conditions=np.full((1, 1, conn.number_of_regions, 1), 0.1),
        backend="cpp",
    )
    sim_rww.configure()
    [(_, y_rww)] = sim_rww.run(simulation_length=120_000.0)
    lh_idx = data["lh_regions"]
    rww_lh = y_rww[:, 0, lh_idx, 0]
    rww_lh_z = (rww_lh - rww_lh.mean(axis=0)) / (rww_lh.std(axis=0) + 1e-8)
    _, bold_rww = apply_balloon_windkessel(0.15 * rww_lh_z, dt_ms=10.0, tr_ms=720.0)
    bold_rww = bold_rww[15:]
    fc_rww = _fc_matrix(bold_rww)

    # Reference geometric-distance + SC proxy target FC (clearly labeled as synthetic HCP proxy).
    sc_lh = data["sc_weights"][np.ix_(lh_idx, lh_idx)].copy()
    np.fill_diagonal(sc_lh, 0.0)
    sc_lh /= max(float(sc_lh.max()), 1e-8)
    centres_lh = conn.centres[lh_idx]
    d_lh = np.linalg.norm(centres_lh[:, None, :] - centres_lh[None, :, :], axis=-1)
    fc_proxy = 0.65 * np.exp(-d_lh / 38.0) + 0.35 * sc_lh
    np.fill_diagonal(fc_proxy, 0.0)

    return {
        "parity_diff": parity_diff,
        "evoked_t": evoked_t,
        "evoked_surf": evoked_surf,
        "mode_rest": mode_rest,
        "t_bold": t_bold[15:],
        "bold_wave": bold_wave,
        "fc_wave": fc_wave,
        "fc_rww": fc_rww,
        "fc_proxy": fc_proxy,
        "r_fc_wave": _upper_corr(fc_wave, fc_proxy),
        "r_fc_rww": _upper_corr(fc_rww, fc_proxy),
    }


def _generate_synthetic_task_maps(
    data: Dict[str, np.ndarray], bases: Dict[str, object]
) -> np.ndarray:
    """Create 7 smooth multi-scale cortical task maps (spatial Gaussians; proxy for HCP contrasts)."""
    verts = data["verts"]
    rng = np.random.default_rng(2023)
    maps = []
    # Mix of coarse and intermediate spatial blobs on the 3D cortical manifold (neutral to all bases).
    for _ in range(7):
        field = np.zeros(len(verts), dtype=np.float64)
        for _blob in range(18):
            center = verts[int(rng.integers(0, len(verts)))]
            sigma = float(rng.uniform(10.0, 28.0))
            sign = float(rng.choice([-1.0, 1.0]))
            d2 = np.sum((verts - center) ** 2, axis=1)
            field += sign * np.exp(-0.5 * d2 / (sigma ** 2))
        field = (field - field.mean()) / (field.std() + 1e-8)
        maps.append(field)
    return np.column_stack(maps)


def _recon_curve_for_basis(
    target_maps: np.ndarray, evecs: np.ndarray, mass: sp.csc_matrix | None, n_grid: np.ndarray
) -> np.ndarray:
    """Compute mean Pearson reconstruction accuracy across N modes (N in n_grid)."""
    if mass is not None:
        coeffs = evecs.T @ (mass @ target_maps)
    else:
        coeffs = evecs.T @ target_maps
    accs = np.zeros((len(n_grid), target_maps.shape[1]), dtype=np.float64)
    for gi, k in enumerate(n_grid):
        rec = evecs[:, :k] @ coeffs[:k, :]
        for ti in range(target_maps.shape[1]):
            accs[gi, ti] = float(pearsonr(target_maps[:, ti], rec[:, ti]).statistic)
    return accs


def _removal_curves(
    target_maps: np.ndarray, evecs: np.ndarray, mass: sp.csc_matrix
) -> Tuple[np.ndarray, np.ndarray]:
    """Compare removing top long-wavelength vs top short-wavelength modes (Pang Fig. 3b)."""
    n_modes = evecs.shape[1]
    coeffs = evecs.T @ (mass @ target_maps)
    fracs = np.linspace(0.0, 0.98, 25)
    drop_long = np.zeros((len(fracs), target_maps.shape[1]))
    drop_short = np.zeros((len(fracs), target_maps.shape[1]))
    for fi, frac in enumerate(fracs):
        n_rm = int(round(frac * n_modes))
        rec_l = evecs[:, n_rm:] @ coeffs[n_rm:, :]
        rec_s = evecs[:, : n_modes - n_rm] @ coeffs[: n_modes - n_rm, :]
        for ti in range(target_maps.shape[1]):
            drop_long[fi, ti] = float(pearsonr(target_maps[:, ti], rec_l[:, ti]).statistic)
            drop_short[fi, ti] = float(pearsonr(target_maps[:, ti], rec_s[:, ti]).statistic)
    return drop_long, drop_short


def run_modal_reconstruction_benchmark(
    data: Dict[str, np.ndarray], bases: Dict[str, object], wave_res: Dict[str, object]
) -> Dict[str, object]:
    """Compare Geometric, EDR, Connectome, and Connectome(DM) modal reconstruction accuracy."""
    task_maps = _generate_synthetic_task_maps(data, bases)
    mass = bases["mass"]
    n_grid = np.array([2, 5, 10, 20, 30, 50, 75, 100, 125, 150, 175, 200], dtype=int)

    curves: Dict[str, np.ndarray] = {}
    basis_names = ("Geometric", "EDR", "Connectome", "Connectome (density matched)")
    for name in basis_names:
        _, evecs = bases[name]
        m = mass if name == "Geometric" else None
        curves[name] = _recon_curve_for_basis(task_maps, evecs, m, n_grid)

    # Power spectrum of task maps on geometric eigenmodes (Pang Fig. 3a).
    _, evec_geo = bases["Geometric"]
    coeffs_geo = evec_geo.T @ (mass @ task_maps)
    power = np.mean(coeffs_geo ** 2, axis=1)
    power /= np.sum(power)

    drop_long, drop_short = _removal_curves(task_maps, evec_geo, mass)

    # Modal FC reconstruction accuracy from resting-state wave model modes.
    mode_rest = wave_res["mode_rest"]
    vertex_rest = mode_rest @ evec_geo.T
    parcel_rest = _parcellate_series(vertex_rest, data["region_map"], data["lh_regions"])
    fc_true = _fc_matrix(parcel_rest)
    fc_grid = np.array([5, 10, 20, 50, 100, 150, 200], dtype=int)
    fc_curves: Dict[str, np.ndarray] = {}
    for name in basis_names:
        _, evecs = bases[name]
        m = mass if name == "Geometric" else None
        c = (evecs.T @ (m @ vertex_rest.T)) if m is not None else (evecs.T @ vertex_rest.T)
        vals = []
        for k in fc_grid:
            rec_v = (evecs[:, :k] @ c[:k, :]).T
            rec_p = _parcellate_series(rec_v, data["region_map"], data["lh_regions"])
            vals.append(_upper_corr(_fc_matrix(rec_p), fc_true))
        fc_curves[name] = np.array(vals)

    return {
        "n_grid": n_grid,
        "curves": curves,
        "power": power,
        "drop_long": drop_long,
        "drop_short": drop_short,
        "fracs": np.linspace(0.0, 0.98, 25),
        "fc_grid": fc_grid,
        "fc_curves": fc_curves,
        "task_maps": task_maps,
    }


def _plot_cortex_scatter(
    ax: plt.Axes,
    verts: np.ndarray,
    values: np.ndarray,
    title: str,
    cmap: str = "RdBu_r",
    vmax: float | None = None,
    seed_idx: int | None = None,
):
    """Fast 2D lateral projection of LH cortex (x=AP, z=SI, depth=y ascending toward lateral)."""
    order = np.argsort(verts[:, 1])  # medial (-y) to lateral (+y) for LH
    vm = vmax if vmax is not None else float(np.percentile(np.abs(values), 98) + 1e-8)
    sc = ax.scatter(
        verts[order, 0],
        verts[order, 2],
        c=values[order],
        s=3.4,
        cmap=cmap,
        vmin=-vm,
        vmax=vm,
        edgecolors="none",
        rasterized=True,
    )
    if seed_idx is not None:
        ax.scatter(
            verts[seed_idx, 0],
            verts[seed_idx, 2],
            marker="*",
            s=95,
            color="lime",
            edgecolor="black",
            lw=0.6,
            zorder=10,
        )
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_title(title, fontsize=8.5, pad=2)
    return sc


def plot_eigenmodes_and_recon(
    data: Dict[str, np.ndarray], bases: Dict[str, object], recon: Dict[str, object]
) -> plt.Figure:
    """Figure 1: Geometric vs Connectome vs EDR eigenmodes and reconstruction curves (Pang Fig. 2)."""
    verts = data["verts"]
    fig = plt.figure(figsize=(14.6, 7.2))
    gs = fig.add_gridspec(2, 5, height_ratios=[1.0, 1.05], hspace=0.34, wspace=0.44, left=0.05, right=0.97)

    show_modes = [0, 1, 2, 3, 19]
    for col, m_idx in enumerate(show_modes):
        ax_g = fig.add_subplot(gs[0, col])
        _plot_cortex_scatter(
            ax_g, verts, bases["Geometric"][1][:, m_idx], rf"Geometric $\psi_{{{m_idx + 1}}}$"
        )
    ax_c = fig.add_subplot(gs[1, 0:2])
    styles = {
        "Geometric": ("black", "-", 2.4, 5),
        "EDR": ("#1f77b4", "--", 1.9, 4),
        "Connectome (density matched)": ("#2ca02c", "-.", 1.8, 3),
        "Connectome": ("#7e2f8e", "-", 1.9, 2),
    }
    n_grid = recon["n_grid"]
    for name, (col_c, ls, lw, zo) in styles.items():
        mean_acc = recon["curves"][name].mean(axis=1)
        ax_c.plot(n_grid, mean_acc, lw=lw, ls=ls, color=col_c, zorder=zo, label=name)
    ax_c.set(
        xlabel="Number of modes (N)",
        ylabel="Reconstruction accuracy (r)",
        title="Task-map reconstruction accuracy (7 proxy maps)",
        ylim=(0, 1.02),
    )
    ax_c.grid(alpha=0.28)
    ax_c.legend(fontsize=7.5, frameon=False, loc="lower right")

    ax_d = fig.add_subplot(gs[1, 2:4])
    diff_sc = (recon["curves"]["Geometric"] - recon["curves"]["Connectome"]).T
    x_edges = np.concatenate([[n_grid[0] - 1.5], 0.5 * (n_grid[:-1] + n_grid[1:]), [n_grid[-1] + 12.5]])
    y_edges = np.arange(len(TASK_NAMES) + 1) - 0.5
    im = ax_d.pcolormesh(x_edges, y_edges, diff_sc, cmap="RdBu_r", vmin=-0.25, vmax=0.25, shading="flat")
    ax_d.invert_yaxis()
    ax_d.set_yticks(range(len(TASK_NAMES)))
    ax_d.set_yticklabels(TASK_NAMES, fontsize=7.5)
    ax_d.set_xticks([2, 20, 50, 100, 150, 200])
    ax_d.set(xlabel="Number of modes (N)", title="Accuracy diff: Geometric − Connectome")
    fig.colorbar(im, ax=ax_d, fraction=0.046, pad=0.03)

    ax_f = fig.add_subplot(gs[1, 4])
    for name, (col_c, ls, lw, zo) in styles.items():
        short = "Conn (DM)" if "density" in name else name
        ax_f.plot(recon["fc_grid"], recon["fc_curves"][name], "o", ls=ls, ms=3.2, lw=lw * 0.85, color=col_c, zorder=zo, label=short)
    ax_f.set(
        xlabel="Modes (N)",
        ylabel="FC r (self-recon)",
        title="Modal FC fit (wave basis)",
        ylim=(0, 1.02),
    )
    ax_f.grid(alpha=0.28)
    ax_f.legend(fontsize=6.5, frameon=False, loc="lower right")
    fig.suptitle(
        "Pang et al. (2023) Reproduction — TVB cortex_16384 LH Geometric vs Connectome/EDR Eigenmodes",
        fontsize=11,
        y=0.98,
    )
    return fig


def plot_waves_bold_and_spectrum(
    data: Dict[str, np.ndarray],
    bases: Dict[str, object],
    wave_res: Dict[str, object],
    recon: Dict[str, object],
) -> plt.Figure:
    """Figure 2: Evoked waves (ExprVm), BOLD FC vs proxy & ReducedWongWang, wavelength spectrum & removal."""
    verts = data["verts"]
    fig = plt.figure(figsize=(15.4, 7.2))
    gs = fig.add_gridspec(2, 5, hspace=0.38, wspace=0.44, left=0.04, right=0.95)

    snap_ms = [10, 20, 40, 80]
    t_ev = wave_res["evoked_t"]
    snap_idx = [int(np.argmin(np.abs(t_ev - tt))) for tt in snap_ms]
    shared_vmax = float(np.percentile(np.abs(wave_res["evoked_surf"][snap_idx]), 99) + 1e-8)
    last_sc = None
    for i, idx in enumerate(snap_idx):
        ax = fig.add_subplot(gs[0, i])
        seed_show = bases["v1_seed"] if i == 0 else None
        last_sc = _plot_cortex_scatter(
            ax, verts, wave_res["evoked_surf"][idx], f"lV1 Wave t = {t_ev[idx]:.1f} ms",
            vmax=shared_vmax, seed_idx=seed_show,
        )
    cax = fig.add_subplot(gs[0, 4])
    cax.set_axis_off()
    cb = fig.colorbar(last_sc, ax=cax, fraction=0.22, aspect=14, location="left")
    cb.set_label(r"Wave amplitude $\phi$ (a.u.)", fontsize=8.5)
    cax.text(0.45, 0.5, "Shared scale\nacross t = 10–80 ms\n★ = lV1 seed\n(posterior pole)", va="center", fontsize=8, color="0.25")

    ax_pow = fig.add_subplot(gs[1, 0])
    ax_pow.semilogy(np.arange(1, 201), recon["power"], color="#1f77b4", lw=1.0)
    wl_mm = bases["wavelengths_mm"]
    for target_wl in (120.0, 80.0, 50.0, 40.0):
        if wl_mm.min() <= target_wl <= wl_mm.max():
            m_pos = int(np.argmin(np.abs(wl_mm - target_wl))) + 2
            ax_pow.axvline(m_pos, ls="--", lw=0.8, color="0.4")
            ax_pow.text(m_pos - 2, 0.08, f"~{wl_mm[m_pos - 2]:.0f} mm", rotation=90, va="top", ha="right", fontsize=6.5)
    ax_pow.set(xlabel="Mode", ylabel="Normalized power", title="Wavelength spectrum")
    ax_pow.grid(alpha=0.25)

    ax_rm = fig.add_subplot(gs[1, 1])
    pct = 100.0 * recon["fracs"]
    ax_rm.plot(pct, recon["drop_long"].mean(axis=1), color="#d62728", lw=2.0, label="Drop long-λ")
    ax_rm.plot(pct, recon["drop_short"].mean(axis=1), color="#1f77b4", ls="--", lw=2.0, label="Drop short-λ")
    ax_rm.set(xlabel="% modes removed", ylabel="Accuracy (r)", title="Mode removal (7 maps)", ylim=(0, 1.02))
    ax_rm.legend(fontsize=7.2, frameon=False)
    ax_rm.grid(alpha=0.25)

    fc_panels = [
        (gs[1, 2], wave_res["fc_proxy"], "Synthetic proxy FC"),
        (gs[1, 3], wave_res["fc_wave"], f"Wave+BW FC (r={wave_res['r_fc_wave']:.2f})"),
        (gs[1, 4], wave_res["fc_rww"], f"RWW+BW FC (r={wave_res['r_fc_rww']:.2f})"),
    ]
    for slot, mat, ttl in fc_panels:
        ax_m = fig.add_subplot(slot)
        im_m = ax_m.imshow(mat, cmap="RdBu_r", vmin=-0.6, vmax=0.8)
        ax_m.set_title(ttl, fontsize=8.8)
        ax_m.set(xlabel="LH region", ylabel="LH region")
        fig.colorbar(im_m, ax=ax_m, fraction=0.046, pad=0.03)

    fig.suptitle(
        "Damped Neural Field Waves (TVB ExprVm, continuous vel), Balloon-Windkessel BOLD & Wavelength Spectrum",
        fontsize=11,
        y=0.98,
    )
    return fig


def plot_paired_comparison(
    ref_path: pathlib.Path,
    data: Dict[str, np.ndarray],
    bases: Dict[str, object],
    recon: Dict[str, object],
) -> plt.Figure:
    """Gast-style paired comparison: published Nature Fig. 2 (top) vs TVB reproduction (bottom)."""
    repro_fig = plt.figure(figsize=(12.2, 4.0))
    sub = repro_fig.add_gridspec(1, 3, width_ratios=[1.25, 1.0, 1.0], wspace=0.24)
    ax_acc = repro_fig.add_subplot(sub[0])
    n_grid = recon["n_grid"]
    styles = [
        ("Geometric", "black", "-", 2.4, 5),
        ("EDR", "#1f77b4", "--", 1.9, 4),
        ("Connectome (density matched)", "#2ca02c", "-.", 1.8, 3),
        ("Connectome", "#7e2f8e", "-", 1.9, 2),
    ]
    for name, col_c, ls, lw, zo in styles:
        ax_acc.plot(n_grid, recon["curves"][name].mean(axis=1), lw=lw, ls=ls, color=col_c, zorder=zo, label=name)
    ax_acc.set(
        xlabel="Number of modes (N)",
        ylabel="Reconstruction accuracy (r)",
        title="TVB reproduction: accuracy vs N",
        ylim=(0, 1.02),
    )
    ax_acc.legend(fontsize=7.3, frameon=False, loc="lower right")
    ax_acc.grid(alpha=0.28)

    ax_m2 = repro_fig.add_subplot(sub[1])
    _plot_cortex_scatter(ax_m2, data["verts"], bases["Geometric"][1][:, 1], r"TVB LH Geometric $\psi_2$")
    ax_m3 = repro_fig.add_subplot(sub[2])
    _plot_cortex_scatter(ax_m3, data["verts"], bases["EDR"][1][:, 1], r"TVB LH EDR $\psi_2$")

    paired = compose_paired_figure(
        ref_path,
        repro_fig,
        ref_title="Original: Pang et al. (2023), Nature Fig. 2 (CC-BY 4.0) — Geometric, EDR & Connectome eigenmodes",
        repro_title="TVB Reproduction — cortex_16384 LH Eigenmodes & Modal Reconstruction",
        layout="vertical",
        figsize=(12.2, 9.2),
    )
    plt.close(repro_fig)
    return paired

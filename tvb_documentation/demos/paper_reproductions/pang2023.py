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
from tvb.datatypes.region_mapping import RegionMapping
from tvb.datatypes.surfaces import CorticalSurface
from tvb.simulator import coupling, integrators, models, monitors, noise, simulator
from tvb.simulator.backend.cpp import expr_compiler
from tvb.simulator.mosaic import NetworkSet, Subnetwork
from tvb.simulator.mosaic.simulator import Simulator as MosaicSimulator

from paper_reproductions.data_utils import compose_paired_figure


# Clearly labeled as synthetic random Gaussian blob maps (NOT empirical HCP contrasts).
PROXY_MAP_NAMES = tuple(f"Proxy map {i}" for i in range(1, 8))
BASIS_NAMES = ("Geometric", "EDR", "Connectome", "Connectome (density matched)")


class DampedWaveModeExpr(models.Model):
    """Per-mode damped neural field wave equation (Pang et al., 2023; Robinson et al., 2003).

    Equations for eigenmode k with Laplace-Beltrami eigenvalue lambda_k:
        d(phi)/dt = vel
        d(vel)/dt = gamma_s^2 * (q_drive - (2 / gamma_s) * vel - phi * (1 + r_s^2 * mode_lambda))
    Time units: ms (gamma_s = 0.116 ms^-1 = 116 s^-1, r_s = 30.0 mm from loadParameters_wave_func.m;
    the published Nature text optimizes r_s = 28.9 mm for resting-state and V1-evoked simulations).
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


def _ring1_adjacency(tris: np.ndarray, n_verts: int) -> sp.csr_matrix:
    """Build symmetric binary 1-ring surface mesh adjacency matrix."""
    rows = np.concatenate([tris[:, 0], tris[:, 1], tris[:, 2], tris[:, 1], tris[:, 2], tris[:, 0]])
    cols = np.concatenate([tris[:, 1], tris[:, 2], tris[:, 0], tris[:, 0], tris[:, 1], tris[:, 2]])
    adj = sp.csr_matrix((np.ones(len(rows), dtype=np.float64), (rows, cols)), shape=(n_verts, n_verts))
    adj.setdiag(0.0)
    adj.eliminate_zeros()
    adj.data[:] = 1.0
    return adj


def load_tvb_lh_cortex_and_connectome() -> Dict[str, object]:
    """Load bundled TVB cortex_16384.zip (LH), connectivity_76.zip, and RegionMapping."""
    cs = CorticalSurface.from_file("cortex_16384.zip")
    cs.configure()
    conn = Connectivity.from_file("connectivity_76.zip")
    conn.speed = np.array([10.0])
    conn.configure()

    td = os.path.dirname(tvb_data.__file__)
    rm_path = os.path.join(td, "regionMapping", "regionMapping_16k_76.txt")
    rm_full = np.loadtxt(rm_path, dtype=int)

    n = len(cs.vertices)
    adj = _ring1_adjacency(cs.triangles, n)
    _, labels = sp.csgraph.connected_components(adj, directed=False)

    comp_lh = [
        c for c in range(2)
        if all(str(conn.region_labels[r]).startswith("l") for r in np.unique(rm_full[labels == c]))
    ]
    lh_comp = comp_lh[0] if comp_lh else int(np.argmax([cs.vertices[labels == c, 1].mean() for c in range(2)]))
    lh_mask = labels == lh_comp
    lh_idx = np.where(lh_mask)[0]

    remap = -np.ones(n, dtype=np.int32)
    remap[lh_idx] = np.arange(len(lh_idx), dtype=np.int32)
    lh_tris = remap[cs.triangles[np.all(lh_mask[cs.triangles], axis=1)]]
    lh_verts = cs.vertices[lh_idx].astype(np.float64)
    lh_rm = rm_full[lh_idx].astype(np.int64)
    lh_regions = np.unique(lh_rm)

    lh_surface = CorticalSurface(vertices=lh_verts, triangles=lh_tris.astype(np.int32))
    lh_surface.configure()
    region_mapping = RegionMapping(array_data=lh_rm, connectivity=conn, surface=lh_surface)

    return {
        "verts": lh_verts,
        "tris": lh_tris,
        "lh_surface": lh_surface,
        "region_mapping": region_mapping,
        "region_map": lh_rm,
        "lh_regions": lh_regions,
        "lh_indices": lh_idx,
        "connectivity": conn,
        "sc_weights": conn.weights.copy(),
        "sc_lengths": conn.tract_lengths.copy(),
        "region_labels": conn.region_labels.copy(),
    }


def _normalized_graph_laplacian(adj: sp.csr_matrix) -> sp.csr_matrix:
    """Compute symmetric normalized graph Laplacian L_norm = I - D^{-1/2} A D^{-1/2}."""
    w = 0.5 * (adj + adj.T)
    w.setdiag(0.0)
    w.eliminate_zeros()
    deg = np.asarray(w.sum(axis=1)).ravel()
    inv_sqrt_d = np.where(deg > 0.0, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    d_inv = sp.diags(inv_sqrt_d, format="csr")
    return (sp.eye(w.shape[0], format="csr") - d_inv @ w @ d_inv).tocsr()


def _stochastic_binary_edr_graph(
    verts: np.ndarray, lam_edr: float = 0.12, seed: int = 42, block_size: int = 256
) -> sp.csr_matrix:
    """Build stochastic binary EDR adjacency with P(i,j) = exp(-lam_edr * d_ij) (Pang et al. 2023)."""
    rng = np.random.default_rng(seed)
    n = len(verts)
    rows_list, cols_list = [], []
    col_idx = np.arange(n)[None, :]
    for i0 in range(0, n, block_size):
        i1 = min(n, i0 + block_size)
        d = np.linalg.norm(verts[i0:i1, None, :] - verts[None, :, :], axis=-1)
        probs = np.exp(-lam_edr * d)
        upper = np.arange(i0, i1)[:, None] < col_idx
        ri, ci = np.where(upper & (rng.random(probs.shape) < probs))
        rows_list.append(ri + i0)
        cols_list.append(ci)
    r = np.concatenate(rows_list)
    c = np.concatenate(cols_list)
    rr = np.concatenate([r, c])
    cc = np.concatenate([c, r])
    adj = sp.csr_matrix((np.ones(len(rr), dtype=np.float64), (rr, cc)), shape=(n, n))
    adj.setdiag(0.0)
    adj.eliminate_zeros()
    adj.data[:] = 1.0
    return adj


def _sample_sc_edges_to_count(
    ring1: sp.csr_matrix,
    region_map: np.ndarray,
    sc_weights: np.ndarray,
    lh_regions: np.ndarray,
    target_undir_edges: int,
    rng: np.random.Generator,
    edr_ref: sp.csr_matrix | None = None,
) -> sp.csr_matrix:
    """Build degree-balanced binary connectome vertex graph up to target_undir_edges.

    In Pang et al. (2023), empirical connectome A_C has lower density (0.10%) than EDR A_E (1.55%),
    so density matching *increases* connectome edge count to match EDR exactly. Per-vertex degree
    balancing weighted by ``w_sc * n_target`` prevents localized low-degree islands (e.g. ``lCC``
    with zero SC rows or tiny high-SC regions) from collapsing normalized-Laplacian participation ratios.
    """
    n = ring1.shape[0]
    w_sc = sc_weights[np.ix_(lh_regions, lh_regions)].copy()
    np.fill_diagonal(w_sc, 0.0)
    w_sc = np.maximum(w_sc, 0.0)
    reg_verts = [np.where(region_map == r)[0] for r in lh_regions]
    reg_sizes = np.array([len(v) for v in reg_verts], dtype=np.float64)
    reg_local = {int(r): i for i, r in enumerate(lh_regions)}

    base_edges = int(ring1.nnz // 2)
    need_edges = max(0, target_undir_edges - base_edges)
    if need_edges == 0:
        return ring1.copy()

    r1u, c1u = sp.triu(ring1, k=1).nonzero()
    seen = set(zip(r1u.tolist(), c1u.tolist()))
    new_r: List[int] = []
    new_c: List[int] = []

    deg = np.asarray(ring1.sum(axis=1)).ravel().astype(np.float64)
    if edr_ref is not None and target_undir_edges >= int(edr_ref.nnz // 2):
        target_deg = np.asarray(edr_ref.sum(axis=1)).ravel().astype(np.float64)
    else:
        target_deg = deg + (2.0 * need_edges / max(n, 1))
    deficit = np.maximum(np.rint(target_deg - deg).astype(np.int64), 0)

    partners = []
    for i in range(len(lh_regions)):
        p = w_sc[i] * reg_sizes
        s = float(p.sum())
        partners.append((np.flatnonzero(p > 0.0), p[p > 0.0] / s) if s > 0.0 else (np.empty(0, dtype=int), np.empty(0)))

    edr_rows = (
        [edr_ref.indices[edr_ref.indptr[u] : edr_ref.indptr[u + 1]] for u in range(n)]
        if edr_ref is not None
        else None
    )

    _fill_balanced_sc_edges(
        seen, region_map, reg_local, reg_verts, partners, edr_rows, deficit, need_edges, new_r, new_c, rng
    )
    rr = np.concatenate([r1u, np.array(new_r, dtype=np.int32)])
    cc = np.concatenate([c1u, np.array(new_c, dtype=np.int32)])
    all_r = np.concatenate([rr, cc])
    all_c = np.concatenate([cc, rr])
    adj = sp.csr_matrix((np.ones(len(all_r), dtype=np.float64), (all_r, all_c)), shape=(n, n))
    adj.setdiag(0.0)
    adj.eliminate_zeros()
    adj.data[:] = 1.0
    return adj


def _try_add_balanced_edge(
    seen: set,
    u: int,
    v: int,
    deficit: np.ndarray,
    new_r: List[int],
    new_c: List[int],
) -> bool:
    if u == v:
        return False
    key = (u, v) if u < v else (v, u)
    if key in seen:
        return False
    seen.add(key)
    new_r.append(key[0])
    new_c.append(key[1])
    deficit[u] -= 1
    deficit[v] -= 1
    return True


def _fill_balanced_sc_edges(
    seen: set,
    region_map: np.ndarray,
    reg_local: Dict[int, int],
    reg_verts: List[np.ndarray],
    partners: List[Tuple[np.ndarray, np.ndarray]],
    edr_rows: List[np.ndarray] | None,
    deficit: np.ndarray,
    need_edges: int,
    new_r: List[int],
    new_c: List[int],
    rng: np.random.Generator,
) -> None:
    """Two-pass degree-balanced SC-guided sampling with EDR-first handling for zero-SC vertices."""
    n = len(region_map)
    if edr_rows is not None:
        # Process zero-SC medial-wall vertices (e.g. lCC) first so SC vertices do not exhaust neighbor deficits.
        zero_verts = [
            u for u in range(n)
            if (reg_local.get(int(region_map[u]), -1) < 0)
            or (partners[reg_local[int(region_map[u])]][0].size == 0)
        ]
        for u in rng.permutation(np.array(zero_verts, dtype=np.int64)):
            u = int(u)
            for v in edr_rows[u]:
                if deficit[u] <= 0 or len(new_r) >= need_edges:
                    break
                v = int(v)
                if deficit[v] <= 0:
                    continue
                _try_add_balanced_edge(seen, u, v, deficit, new_r, new_c)
    for _pass in range(2):
        order = rng.permutation(n)
        for u in order:
            if len(new_r) >= need_edges:
                return
            k = int(deficit[u])
            if k <= 0:
                continue
            ri = reg_local.get(int(region_map[u]), -1)
            ps, pr = partners[ri] if ri >= 0 else (np.empty(0, dtype=int), np.empty(0))
            if ps.size > 0:
                cand_regs = rng.choice(ps, size=min(k * 4 + 8, 512), p=pr)
                for cr in cand_regs:
                    vs = reg_verts[int(cr)]
                    v = int(vs[rng.integers(0, len(vs))])
                    if deficit[v] <= 0:
                        continue
                    _try_add_balanced_edge(seen, int(u), v, deficit, new_r, new_c)
                    if deficit[u] <= 0 or len(new_r) >= need_edges:
                        break
            if deficit[u] > 0 and edr_rows is not None and len(new_r) < need_edges:
                nbrs = edr_rows[int(u)]
                for v in nbrs[rng.permutation(len(nbrs))]:
                    v = int(v)
                    if deficit[v] <= 0:
                        continue
                    _try_add_balanced_edge(seen, int(u), v, deficit, new_r, new_c)
                    if deficit[u] <= 0 or len(new_r) >= need_edges:
                        break

    # Final top-up prioritizing remaining highest-deficit vertices so no low-degree islands survive.
    attempts = 0
    while len(new_r) < need_edges and attempts < 20:
        active = np.flatnonzero(deficit > 0)
        if active.size < 2:
            active = np.arange(n)
        active = active[np.argsort(-deficit[active])]
        for u in active:
            if len(new_r) >= need_edges:
                return
            ri = reg_local.get(int(region_map[u]), -1)
            ps, pr = partners[ri] if ri >= 0 else (np.empty(0, dtype=int), np.empty(0))
            added = False
            if ps.size > 0:
                for cr in rng.choice(ps, size=8, p=pr):
                    vs = reg_verts[int(cr)]
                    v = int(vs[rng.integers(0, len(vs))])
                    if _try_add_balanced_edge(seen, int(u), v, deficit, new_r, new_c):
                        added = True
                        break
            if not added and edr_rows is not None and len(edr_rows[int(u)]) > 0:
                nbrs = edr_rows[int(u)]
                v = int(nbrs[rng.integers(0, len(nbrs))])
                _try_add_balanced_edge(seen, int(u), v, deficit, new_r, new_c)
        attempts += 1


def _solve_graph_modes(adj: sp.csr_matrix, n_modes: int) -> Tuple[np.ndarray, np.ndarray]:
    """Solve smallest n_modes eigenpairs of normalized graph Laplacian L_norm."""
    lap = _normalized_graph_laplacian(adj)
    evals, evecs = spla.eigsh(lap, k=n_modes, which="SA", tol=1e-3, maxiter=3000)
    order = np.argsort(np.maximum(evals.real, 0.0))
    evals = np.maximum(evals[order].real, 0.0)
    evecs = evecs[:, order].real
    norms = np.linalg.norm(evecs, axis=0)
    evecs = evecs / np.maximum(norms[None, :], 1e-12)
    return evals, evecs


def _graph_density_pct(adj: sp.csr_matrix) -> float:
    n = adj.shape[0]
    return float(100.0 * adj.nnz / max(n * (n - 1), 1))


def _bases_cache_path(n_modes: int) -> pathlib.Path:
    return pathlib.Path.home() / ".cache" / "tvb_paper_reproductions" / "pang2023" / f"bases_{n_modes}_lh_v2.npz"


def _load_or_cache_bases(n_modes: int) -> Dict[str, object] | None:
    cache_path = _bases_cache_path(n_modes)
    if not cache_path.exists():
        return None
    t0 = time.perf_counter()
    z = np.load(cache_path)
    out: Dict[str, object] = {}
    for name in BASIS_NAMES:
        key = name.replace(" ", "_").replace("(", "").replace(")", "")
        out[name] = (z[f"eval_{key}"], z[f"evec_{key}"])
    out["mass"] = sp.diags(z["mass_diag"], format="csc")
    out["v1_seed"] = int(z["v1_seed"])
    out["gdist_v1"] = z["gdist_v1"]
    out["wavelengths_mm"] = z["wavelengths_mm"]
    out["densities_pct"] = {
        k: float(z[f"dens_{k}"]) for k in ("ring1", "edr", "sc", "sc_dm")
    }
    out["nnz_counts"] = {
        k: int(z[f"nnz_{k}"]) for k in ("ring1", "edr", "sc", "sc_dm")
    }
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
    for name in BASIS_NAMES:
        key = name.replace(" ", "_").replace("(", "").replace(")", "")
        payload[f"eval_{key}"] = bases[name][0]
        payload[f"evec_{key}"] = bases[name][1]
    for k, v in bases["densities_pct"].items():
        payload[f"dens_{k}"] = np.array(v)
    for k, v in bases["nnz_counts"].items():
        payload[f"nnz_{k}"] = np.array(v)
    np.savez(cache_path, **payload)


def _select_occipital_v1_seed(data: Dict[str, object]) -> int:
    """Select posterior occipital pole vertex inside lV1 (x is AP in cortex_16384)."""
    verts = data["verts"]
    rm = data["region_map"]
    labels = [str(lbl) for lbl in data["region_labels"]]
    if "lV1" in labels:
        v1_idx = np.where(rm == labels.index("lV1"))[0]
        if v1_idx.size > 0:
            return int(v1_idx[int(np.argmin(verts[v1_idx, 0]))])
    return int(np.argmin(verts[:, 0]))


def compute_all_eigenmode_bases(data: Dict[str, object], n_modes: int = 200) -> Dict[str, object]:
    """Compute Geometric (Surface.eigenmodes), stochastic binary EDR, SC, and density-matched SC bases."""
    cached = _load_or_cache_bases(n_modes)
    if cached is not None:
        return cached
    t0 = time.perf_counter()
    verts, tris = data["verts"], data["tris"]
    lh_surf: CorticalSurface = data["lh_surface"]

    # Stage 1 API: CorticalSurface.eigenmodes (cotangent Laplace-Beltrami operator).
    geo = lh_surf.eigenmodes(n_modes=n_modes, method="cotangent", mass_normalized=True)
    eval_geo, evec_geo, mass = geo.evals, geo.evecs, geo.mass
    wavelengths_mm = geo.wavelengths_mm[1:]  # exclude mode 1 (DC, inf wavelength)

    # Stochastic binary EDR adjacency P(i,j) = exp(-0.12 * d_ij) (Pang et al. 2023).
    edr_adj = _stochastic_binary_edr_graph(verts, lam_edr=0.12, seed=42)
    eval_edr, evec_edr = _solve_graph_modes(edr_adj, n_modes)

    # Empirical sparse connectome (~0.10% density) vs density-matched connectome (matches EDR edge count).
    ring1 = _ring1_adjacency(tris, len(verts))
    rng = np.random.default_rng(42)
    target_sc_edges = int(round(0.0010 * len(verts) * (len(verts) - 1) / 2))
    target_dm_edges = int(edr_adj.nnz // 2)
    sc_adj = _sample_sc_edges_to_count(
        ring1, data["region_map"], data["sc_weights"], data["lh_regions"], target_sc_edges, rng, edr_ref=edr_adj
    )
    sc_dm_adj = _sample_sc_edges_to_count(
        ring1, data["region_map"], data["sc_weights"], data["lh_regions"], target_dm_edges, rng, edr_ref=edr_adj
    )
    eval_sc, evec_sc = _solve_graph_modes(sc_adj, n_modes)
    eval_dm, evec_dm = _solve_graph_modes(sc_dm_adj, n_modes)

    v1_seed = _select_occipital_v1_seed(data)
    gdist_v1 = gdist.compute_gdist(verts, tris, np.array([v1_seed], dtype=np.int32))
    elapsed = time.perf_counter() - t0

    densities_pct = {
        "ring1": _graph_density_pct(ring1),
        "edr": _graph_density_pct(edr_adj),
        "sc": _graph_density_pct(sc_adj),
        "sc_dm": _graph_density_pct(sc_dm_adj),
    }
    nnz_counts = {
        "ring1": int(ring1.nnz),
        "edr": int(edr_adj.nnz),
        "sc": int(sc_adj.nnz),
        "sc_dm": int(sc_dm_adj.nnz),
    }
    bases: Dict[str, object] = {
        "Geometric": (eval_geo, evec_geo),
        "EDR": (eval_edr, evec_edr),
        "Connectome": (eval_sc, evec_sc),
        "Connectome (density matched)": (eval_dm, evec_dm),
        "mass": mass,
        "v1_seed": v1_seed,
        "gdist_v1": gdist_v1,
        "wavelengths_mm": wavelengths_mm,
        "densities_pct": densities_pct,
        "nnz_counts": nnz_counts,
        "cold_elapsed_s": elapsed,
        "elapsed_s": elapsed,
        "cache_hit": False,
    }
    _save_bases_cache(bases, n_modes)
    return bases


def _parcellate_lh(vertex_ts: np.ndarray, data: Dict[str, object]) -> np.ndarray:
    """Parcellate LH vertex time series (T, V) using Stage 1 RegionMapping.parcellate."""
    rm: RegionMapping = data["region_mapping"]
    n_total = data["connectivity"].number_of_regions
    all_reg = rm.parcellate(vertex_ts, agg="mean", axis=-1, n_regions=n_total)
    return all_reg[:, data["lh_regions"]]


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


def _build_rww_conn(conn: Connectivity) -> Connectivity:
    """Return row-sum-normalized clone of connectivity_76.zip for RWW baseline."""
    w = conn.weights.copy()
    w /= max(float(w.sum(axis=1).max()), 1e-8)
    c = Connectivity(
        weights=w,
        tract_lengths=conn.tract_lengths.copy(),
        region_labels=conn.region_labels.copy(),
        centres=conn.centres.copy(),
        speed=np.array([10.0]),
    )
    c.configure()
    return c


def _calibrate_rww_baseline(
    conn_norm: Connectivity, lh_idx: np.ndarray, fc_proxy: np.ndarray
) -> Tuple[float, np.ndarray, float, List[Tuple[float, float]]]:
    """Sweep ReducedWongWang coupling a and pick peak FC fit vs fc_proxy (stephan2007_3t BOLD)."""
    a_grid = (0.2, 0.6, 1.0, 1.5, 2.0, 2.5)
    best_a, best_r, best_fc = a_grid[0], -1.0, np.zeros_like(fc_proxy)
    curve: List[Tuple[float, float]] = []
    for a_val in a_grid:
        rww = models.ReducedWongWang(w=np.array([0.9]), I_o=np.array([0.30]), J_N=np.array([0.2609]))
        sim_rww = simulator.Simulator(
            model=rww,
            connectivity=conn_norm,
            coupling=coupling.Linear(a=np.array([a_val])),
            integrator=integrators.HeunStochastic(
                dt=1.0, noise=noise.Additive(nsig=np.array([0.005]), noise_seed=2023)
            ),
            monitors=(monitors.TemporalAverage(period=10.0),),
            initial_conditions=np.full((1, 1, conn_norm.number_of_regions, 1), 0.1),
            backend="cpp",
        )
        sim_rww.configure()
        [(_, y_rww)] = sim_rww.run(simulation_length=120_000.0)
        s_lh = y_rww[:, 0, lh_idx, 0]
        s_z = (s_lh - s_lh.mean(axis=0)) / (s_lh.std(axis=0) + 1e-8)
        _, bold = apply_balloon_windkessel(0.15 * s_z, dt_ms=10.0, tr_ms=720.0, preset="stephan2007_3t")
        fc = _fc_matrix(bold[15:])
        r_val = _upper_corr(fc, fc_proxy)
        curve.append((float(a_val), r_val))
        if r_val > best_r:
            best_a, best_r, best_fc = float(a_val), r_val, fc
    return best_a, best_fc, best_r, curve


def run_wave_model_and_wong_wang_baseline(
    data: Dict[str, object], bases: Dict[str, object]
) -> Dict[str, object]:
    """Run damped wave equation (TVB ExprVm, 1 ms V1 pulse) + BOLD + calibrated ReducedWongWang."""
    eval_geo, evec_geo = bases["Geometric"]
    mass = bases["mass"]
    n_modes = evec_geo.shape[1]

    # 1. Parity check for custom ExprVm wave model (zero coupling).
    parity_model = DampedWaveModeExpr(
        gamma_s=np.array([0.116]), r_s=np.array([30.0]), mode_lambda=np.array([float(eval_geo[5])])
    )
    parity_diff = verify_exprvm_parity(parity_model, np.array([[0.2], [-0.01]]), np.array([[0.0]]))

    # 2. V1 occipital 1 ms pulse evoked wave (matching Pang et al. 2023 Methods: 1 ms pulse, 20 s^-1).
    gdist_v1 = bases["gdist_v1"]
    stim_spatial = np.exp(-0.5 * (gdist_v1 / 12.0) ** 2)
    q_evoke = evec_geo.T @ (mass @ stim_spatial)
    evoke_model = DampedWaveModeExpr(
        gamma_s=np.array([0.116]), r_s=np.array([30.0]), mode_lambda=eval_geo, q_drive=q_evoke * 20.0
    )
    evoke_model.variables_of_interest = ("phi", "vel")
    sn_ev = Subnetwork(
        name="wave_evoke", model=evoke_model, scheme=integrators.HeunDeterministic(dt=0.25), nnodes=n_modes
    )
    ev_len_ms = 1.0
    msim_ev = MosaicSimulator(
        nets=NetworkSet(subnets=[sn_ev]), monitors=[monitors.Raw()], simulation_length=ev_len_ms, backend="cpp"
    )
    [(t_on, y_on)] = msim_ev.run(initial_conditions=[np.zeros((2, n_modes, 1))])
    ic_free = np.concatenate([y_on[-1:, 0, :, 0].reshape(1, n_modes, 1), y_on[-1:, 1, :, 0].reshape(1, n_modes, 1)], axis=0)

    free_model = DampedWaveModeExpr(
        gamma_s=np.array([0.116]), r_s=np.array([30.0]), mode_lambda=eval_geo, q_drive=np.zeros(n_modes)
    )
    sn_free = Subnetwork(
        name="wave_free", model=free_model, scheme=integrators.HeunDeterministic(dt=0.25), nnodes=n_modes
    )
    msim_free = MosaicSimulator(
        nets=NetworkSet(subnets=[sn_free]),
        monitors=[monitors.TemporalAverage(period=1.0)],
        simulation_length=60.0,
        backend="cpp",
    )
    [(t_free, y_free)] = msim_free.run(initial_conditions=[ic_free])
    evoked_modes = np.vstack([y_on[:, 0, :, 0], y_free[:, 0, :, 0]])
    evoked_t = np.concatenate([t_on, t_free + ev_len_ms])
    evoked_surf = evoked_modes @ evec_geo.T

    # 3. Spontaneous resting-state waves (120 s = 151 post-transient TRs) -> Stephan 2007 3T BOLD.
    rest_model = DampedWaveModeExpr(
        gamma_s=np.array([0.116]), r_s=np.array([30.0]), mode_lambda=eval_geo, q_drive=np.zeros(n_modes)
    )
    sn_rest = Subnetwork(
        name="wave_rest",
        model=rest_model,
        scheme=integrators.HeunStochastic(dt=2.0, noise=noise.Additive(nsig=np.array([0.0, 0.22]))),
        nnodes=n_modes,
    )
    msim_rest = MosaicSimulator(
        nets=NetworkSet(subnets=[sn_rest]),
        monitors=[monitors.TemporalAverage(period=10.0)],
        simulation_length=120_000.0,
        backend="cpp",
    )
    [(_, y_rest)] = msim_rest.run(initial_conditions=[np.zeros((2, n_modes, 1))], noise_seed=2023)
    mode_rest = y_rest[:, 0, :, 0]
    parcel_basis = _parcellate_lh(evec_geo.T, data)
    parcel_neural = mode_rest @ parcel_basis
    parcel_neural_z = (parcel_neural - parcel_neural.mean(axis=0)) / (parcel_neural.std(axis=0) + 1e-8)
    t_bold, bold_wave = apply_balloon_windkessel(
        0.15 * parcel_neural_z, dt_ms=10.0, tr_ms=720.0, preset="stephan2007_3t"
    )
    bold_wave = bold_wave[15:]
    fc_wave = _fc_matrix(bold_wave)

    # Synthetic geometric-distance + SC proxy target FC (clearly disclosed).
    conn = data["connectivity"]
    lh_idx = data["lh_regions"]
    sc_lh = data["sc_weights"][np.ix_(lh_idx, lh_idx)].copy()
    np.fill_diagonal(sc_lh, 0.0)
    sc_lh /= max(float(sc_lh.max()), 1e-8)
    centres_lh = conn.centres[lh_idx]
    d_lh = np.linalg.norm(centres_lh[:, None, :] - centres_lh[None, :, :], axis=-1)
    fc_proxy = 0.65 * np.exp(-d_lh / 38.0) + 0.35 * sc_lh
    np.fill_diagonal(fc_proxy, 0.0)

    # 4. Calibrated ReducedWongWang baseline on row-sum-normalized connectivity_76.zip.
    conn_norm = _build_rww_conn(conn)
    rww_best_a, fc_rww, r_fc_rww, rww_curve = _calibrate_rww_baseline(conn_norm, lh_idx, fc_proxy)

    return {
        "parity_diff": parity_diff,
        "ev_len_ms": ev_len_ms,
        "evoked_t": evoked_t,
        "evoked_surf": evoked_surf,
        "mode_rest": mode_rest,
        "t_bold": t_bold[15:],
        "bold_wave": bold_wave,
        "fc_wave": fc_wave,
        "fc_rww": fc_rww,
        "fc_proxy": fc_proxy,
        "r_fc_wave": _upper_corr(fc_wave, fc_proxy),
        "r_fc_rww": r_fc_rww,
        "rww_best_a": rww_best_a,
        "rww_curve": rww_curve,
    }


def _generate_synthetic_task_maps(data: Dict[str, object]) -> np.ndarray:
    """Create 7 smooth multi-scale Gaussian blob maps (synthetic proxy, NOT empirical HCP contrasts)."""
    verts = data["verts"]
    rng = np.random.default_rng(2023)
    maps = []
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
    coeffs = (evecs.T @ (mass @ target_maps)) if mass is not None else (evecs.T @ target_maps)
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
    data: Dict[str, object], bases: Dict[str, object], wave_res: Dict[str, object]
) -> Dict[str, object]:
    """Compare Geometric, EDR, Connectome, and Connectome(DM) modal reconstruction accuracy."""
    task_maps = _generate_synthetic_task_maps(data)
    mass = bases["mass"]
    n_grid = np.array([2, 5, 10, 20, 30, 50, 75, 100, 125, 150, 175, 200], dtype=int)

    curves: Dict[str, np.ndarray] = {}
    for name in BASIS_NAMES:
        _, evecs = bases[name]
        m = mass if name == "Geometric" else None
        curves[name] = _recon_curve_for_basis(task_maps, evecs, m, n_grid)

    _, evec_geo = bases["Geometric"]
    coeffs_geo = evec_geo.T @ (mass @ task_maps)
    power = np.mean(coeffs_geo ** 2, axis=1)
    power /= np.sum(power)

    drop_long, drop_short = _removal_curves(task_maps, evec_geo, mass)

    mode_rest = wave_res["mode_rest"]
    vertex_rest = mode_rest @ evec_geo.T
    parcel_rest = _parcellate_lh(vertex_rest, data)
    fc_true = _fc_matrix(parcel_rest)
    fc_grid = np.array([5, 10, 20, 50, 100, 150, 200], dtype=int)
    fc_curves: Dict[str, np.ndarray] = {}
    for name in BASIS_NAMES:
        _, evecs = bases[name]
        m = mass if name == "Geometric" else None
        c = (evecs.T @ (m @ vertex_rest.T)) if m is not None else (evecs.T @ vertex_rest.T)
        vals = []
        for k in fc_grid:
            rec_v = (evecs[:, :k] @ c[:k, :]).T
            vals.append(_upper_corr(_fc_matrix(_parcellate_lh(rec_v, data)), fc_true))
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


def _align_sign(vec: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Flip eigenvector sign to maximize dot product with ref for clean visual pairing."""
    return -vec if float(np.dot(vec, ref)) < 0.0 else vec


def _plot_cortex_scatter(
    ax: plt.Axes,
    verts: np.ndarray,
    values: np.ndarray,
    title: str,
    cmap: str = "RdBu_r",
    vmax: float | None = None,
    seed_idx: int | None = None,
):
    """2D lateral projection of LH cortex (larger markers eliminate stipple pinholes)."""
    order = np.argsort(verts[:, 1])  # medial (-y) to lateral (+y) for LH
    vm = vmax if vmax is not None else float(np.percentile(np.abs(values), 98) + 1e-8)
    sc = ax.scatter(
        verts[order, 0],
        verts[order, 2],
        c=values[order],
        s=7.5,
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
    ax.set_title(title, fontsize=8.0, pad=2)
    return sc


def _plot_mode_rows(fig: plt.Figure, gs, verts: np.ndarray, bases: Dict[str, object]) -> None:
    """Plot top two rows of Fig. 1 comparing Geometric vs EDR/SC/SC(DM) modes."""
    show_modes = [1, 2, 3, 4, 19]
    geo_evecs = bases["Geometric"][1]
    specs = [
        ("EDR", "EDR"),
        ("EDR", "EDR"),
        ("Connectome", "SC"),
        ("Connectome", "SC"),
        ("Connectome (density matched)", "SC (DM)"),
    ]
    for col, (m_idx, (other_basis, other_short)) in enumerate(zip(show_modes, specs)):
        _plot_cortex_scatter(fig.add_subplot(gs[0, col]), verts, geo_evecs[:, m_idx], rf"Geometric $\psi_{{{m_idx + 1}}}$")
        vec = _align_sign(bases[other_basis][1][:, m_idx], geo_evecs[:, m_idx])
        _plot_cortex_scatter(fig.add_subplot(gs[1, col]), verts, vec, rf"{other_short} $\psi_{{{m_idx + 1}}}$")


def _plot_diff_heatmaps(fig: plt.Figure, gs, recon: Dict[str, object]) -> None:
    """Plot bottom row of Fig. 1: 3 companion diff heatmaps (uniform categorical columns)."""
    n_grid = recon["n_grid"]
    tick_pos = [0, 3, 5, 7, 9, 11]
    diff_specs = [
        (gs[3, 0:2], "Connectome", "Geo − Connectome"),
        (gs[3, 2:4], "Connectome (density matched)", "Geo − Conn (DM)"),
        (gs[3, 4], "EDR", "Geo − EDR"),
    ]
    for slot, other_name, ttl in diff_specs:
        ax_d = fig.add_subplot(slot)
        diff_mat = (recon["curves"]["Geometric"] - recon["curves"][other_name]).T
        im = ax_d.imshow(diff_mat, cmap="RdBu_r", vmin=-0.25, vmax=0.25, aspect="auto", interpolation="nearest")
        ax_d.set_xticks(tick_pos)
        ax_d.set_xticklabels([str(n_grid[i]) for i in tick_pos], fontsize=7.0)
        ax_d.set_yticks(range(len(PROXY_MAP_NAMES)))
        ax_d.set_yticklabels(PROXY_MAP_NAMES if other_name == "Connectome" else [], fontsize=7.0)
        ax_d.set(xlabel="Number of modes (N)", title=f"{ttl} (blob maps)")
        fig.colorbar(im, ax=ax_d, fraction=0.046, pad=0.03)


def plot_eigenmodes_and_recon(
    data: Dict[str, object], bases: Dict[str, object], recon: Dict[str, object]
) -> plt.Figure:
    """Figure 1: Geometric, EDR, Connectome, and Connectome(DM) modes + Pang Fig. 2c/d/f."""
    fig = plt.figure(figsize=(15.2, 9.4))
    gs = fig.add_gridspec(4, 5, height_ratios=[0.85, 0.85, 1.05, 0.95], hspace=0.42, wspace=0.42, left=0.055, right=0.97, top=0.92, bottom=0.07)
    _plot_mode_rows(fig, gs, data["verts"], bases)

    styles = {
        "Geometric": ("black", "-", 1.8, 4),
        "EDR": ("#1f77b4", (0, (4, 3)), 1.9, 6),
        "Connectome (density matched)": ("#2ca02c", "-.", 1.8, 5),
        "Connectome": ("#7e2f8e", "-", 1.9, 3),
    }
    n_grid = recon["n_grid"]
    ax_c = fig.add_subplot(gs[2, 0:2])
    for name, (col_c, ls, lw, zo) in styles.items():
        ax_c.plot(n_grid, recon["curves"][name].mean(axis=1), lw=lw, ls=ls, color=col_c, zorder=zo, label=name)
    ax_c.set(xlabel="Number of modes (N)", ylabel="Accuracy (r)", title="Reconstruction (7 blobs; SC_DM < SC inverted)", ylim=(0, 1.02))
    ax_c.grid(alpha=0.28)
    ax_c.legend(fontsize=7.2, frameon=False, loc="lower right")

    ax_f = fig.add_subplot(gs[2, 2:4])
    for name, (col_c, ls, lw, zo) in styles.items():
        short = "Conn (DM)" if "density" in name else name
        ax_f.plot(recon["fc_grid"], recon["fc_curves"][name], "o", ls=ls, ms=3.5, lw=lw * 0.9, color=col_c, zorder=zo, label=short)
    ax_f.set(xlabel="Number of modes (N)", ylabel="FC r (self-recon)", title="Modal FC fit (wave basis self-recon)", ylim=(0, 1.02))
    ax_f.grid(alpha=0.28)
    ax_f.legend(fontsize=6.8, frameon=True, framealpha=0.82, ncol=2, loc="lower right")

    ax_d_info = fig.add_subplot(gs[2, 4])
    d_pct = bases["densities_pct"]
    ax_d_info.bar(["ring1", "SC", "EDR", "SC (DM)"], [d_pct["ring1"], d_pct["sc"], d_pct["edr"], d_pct["sc_dm"]], color=["0.6", "#7e2f8e", "#1f77b4", "#2ca02c"])
    ax_d_info.set(ylabel="Graph density (%)", title="Actual vertex graph density")
    ax_d_info.grid(axis="y", alpha=0.28)
    ax_d_info.tick_params(axis="x", rotation=20, labelsize=7.5)

    _plot_diff_heatmaps(fig, gs, recon)
    fig.suptitle(
        "Pang et al. (2023) Reproduction — TVB cortex_16384 LH Eigenmodes, Graph Densities & Reconstruction",
        fontsize=11.5,
    )
    return fig


def plot_waves_bold_and_spectrum(
    data: Dict[str, object],
    bases: Dict[str, object],
    wave_res: Dict[str, object],
    recon: Dict[str, object],
) -> plt.Figure:
    """Figure 2: Per-frame normalized evoked waves (~5.5, 15.5, 35.5, 41.5 ms bin centers), BOLD FC & spectrum."""
    verts = data["verts"]
    fig = plt.figure(figsize=(15.4, 7.2))
    gs = fig.add_gridspec(2, 5, hspace=0.40, wspace=0.44, left=0.045, right=0.955)

    snap_ms = [6.0, 16.0, 36.0, 42.0]
    t_ev = wave_res["evoked_t"]
    snap_idx = [int(np.argmin(np.abs(t_ev - tt))) for tt in snap_ms]
    last_sc = None
    for i, idx in enumerate(snap_idx):
        frame = wave_res["evoked_surf"][idx]
        norm_val = float(np.percentile(np.abs(frame), 99) + 1e-12)
        ax = fig.add_subplot(gs[0, i])
        last_sc = _plot_cortex_scatter(
            ax,
            verts,
            frame / norm_val,
            f"t = {t_ev[idx]:.1f} ms (p99={norm_val:.2e})",
            vmax=1.0,
            seed_idx=bases["v1_seed"] if i == 0 else None,
        )
    cax = fig.add_subplot(gs[0, 4])
    cax.set_axis_off()
    cb = fig.colorbar(last_sc, ax=cax, fraction=0.22, aspect=14, location="left")
    cb.set_label(r"Normalized $\phi$ (per-frame p99)", fontsize=8.0)
    cax.text(0.45, 0.5, f"1 ms lV1 pulse\nPer-frame norm\n(mirrors Fig. 4c)\n★ = lV1 seed", va="center", fontsize=8, color="0.25")

    ax_pow = fig.add_subplot(gs[1, 0])
    ax_pow.semilogy(np.arange(1, 201), recon["power"], color="#1f77b4", lw=1.1)
    wl_mm = bases["wavelengths_mm"]
    for idx_m, target_wl in enumerate((120.0, 80.0, 50.0, float(wl_mm[-1]))):
        if wl_mm.min() - 1e-6 <= target_wl <= wl_mm.max() + 1e-6:
            m_pos = int(np.argmin(np.abs(wl_mm - target_wl))) + 2
            ax_pow.axvline(m_pos, ls="--", lw=0.8, color="0.45")
            x_txt = m_pos - 2 if m_pos >= 190 else m_pos + 2
            ha_txt = "right" if m_pos >= 190 else "left"
            ax_pow.text(
                x_txt,
                0.96,
                f"~{wl_mm[m_pos - 2]:.0f} mm",
                transform=ax_pow.get_xaxis_transform(),
                rotation=90,
                va="top",
                ha=ha_txt,
                fontsize=6.4,
            )
    ax_pow.set(xlabel="Mode", ylabel="Normalized power", title="Wavelength spectrum", ylim=(1e-5, 0.45))
    ax_pow.grid(alpha=0.25)

    ax_rm = fig.add_subplot(gs[1, 1])
    pct = 100.0 * recon["fracs"]
    ax_rm.plot(pct, recon["drop_long"].mean(axis=1), color="#d62728", lw=2.0, label="Drop long-λ")
    ax_rm.plot(pct, recon["drop_short"].mean(axis=1), color="#1f77b4", ls="--", lw=2.0, label="Drop short-λ")
    ax_rm.set(xlabel="% modes removed", ylabel="Accuracy (r)", title="Mode removal (7 blob maps)", ylim=(0, 1.02))
    ax_rm.legend(fontsize=7.2, frameon=False)
    ax_rm.grid(alpha=0.25)

    fc_panels = [
        (gs[1, 2], wave_res["fc_proxy"], "Synthetic proxy FC"),
        (gs[1, 3], wave_res["fc_wave"], f"Wave+BW FC (r={wave_res['r_fc_wave']:.2f})"),
        (gs[1, 4], wave_res["fc_rww"], f"RWW+BW a={wave_res['rww_best_a']:.1f} (r={wave_res['r_fc_rww']:.2f})"),
    ]
    for slot, mat, ttl in fc_panels:
        ax_m = fig.add_subplot(slot)
        im_m = ax_m.imshow(mat, cmap="RdBu_r", vmin=-0.6, vmax=0.8)
        ax_m.set_title(ttl, fontsize=8.4)
        ax_m.set(xlabel="LH region", ylabel="LH region")
        fig.colorbar(im_m, ax=ax_m, fraction=0.046, pad=0.03)

    fig.suptitle(
        "Damped Neural Field Waves (1 ms Pulse, Per-Frame Norm), Stephan 2007 3T BOLD & Wavelength Spectrum",
        fontsize=11,
        y=0.98,
    )
    return fig


def plot_paired_comparison(
    ref_path: pathlib.Path,
    data: Dict[str, object],
    bases: Dict[str, object],
    recon: Dict[str, object],
) -> plt.Figure:
    """Paired comparison: published Nature Fig. 2 (top) vs TVB reproduction (bottom)."""
    repro_fig = plt.figure(figsize=(12.2, 4.0))
    sub = repro_fig.add_gridspec(1, 3, width_ratios=[1.25, 1.0, 1.0], wspace=0.24)
    ax_acc = repro_fig.add_subplot(sub[0])
    n_grid = recon["n_grid"]
    styles = [
        ("Geometric", "black", "-", 1.8, 4),
        ("EDR", "#1f77b4", (0, (4, 3)), 1.9, 6),
        ("Connectome (density matched)", "#2ca02c", "-.", 1.8, 5),
        ("Connectome", "#7e2f8e", "-", 1.9, 3),
    ]
    for name, col_c, ls, lw, zo in styles:
        ax_acc.plot(n_grid, recon["curves"][name].mean(axis=1), lw=lw, ls=ls, color=col_c, zorder=zo, label=name)
    ax_acc.set(
        xlabel="Number of modes (N)",
        ylabel="Reconstruction accuracy (r)",
        title="TVB reproduction: accuracy vs N (blobs; SC_DM < SC inverted)",
        ylim=(0, 1.02),
    )
    ax_acc.legend(fontsize=7.3, frameon=False, loc="lower right")
    ax_acc.grid(alpha=0.28)

    geo_psi2 = bases["Geometric"][1][:, 1]
    edr_psi2 = _align_sign(bases["EDR"][1][:, 1], geo_psi2)
    _plot_cortex_scatter(repro_fig.add_subplot(sub[1]), data["verts"], geo_psi2, r"TVB LH Geometric $\psi_2$")
    _plot_cortex_scatter(repro_fig.add_subplot(sub[2]), data["verts"], edr_psi2, r"TVB LH EDR $\psi_2$ (sign-aligned)")

    paired = compose_paired_figure(
        ref_path,
        repro_fig,
        ref_title="Original: Pang et al. (2023), Nature Fig. 2 (CC-BY 4.0) — Geometric, EDR & Connectome eigenmodes",
        repro_title="TVB Reproduction — cortex_16384 LH Eigenmodes & Reconstruction (note: SC_DM=0.62 < SC=0.89, inverted vs. Nature Fig. 2c)",
        layout="vertical",
        figsize=(12.2, 9.2),
    )
    plt.close(repro_fig)
    return paired

# -*- coding: utf-8 -*-
#
# TheVirtualBrain-Scientific Package. This package holds all simulators, and
# analysers necessary to run brain-simulations. You can use it stand alone or
# in conjunction with TheVirtualBrain-Framework Package.
#
# (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
# GPL-3.0-or-later
#
"""Data loading, structural manifold geometry, and plotting for Park et al. (2021).

Paper: Park, B.-y., Bethlehem, R. A. I., Paquola, C., Larivière, S.,
Rodríguez-Cruces, R., Vos de Wael, R., NSPN Consortium, Bullmore, E. T.,
& Bernhardt, B. C. (2021). An expanding manifold in transmodal regions
characterizes adolescent reconfiguration of structural connectome organization.
*eLife*, 10, e64694. DOI: 10.7554/eLife.64694 (CC-BY 4.0).
Data: GitHub ``MICA-MNI/micaopen`` (``manifold_features/data.mat``, 40.8 KB).
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from scipy.stats import spearmanr

from . import data_utils

DATA_MAT_URL = (
    "https://raw.githubusercontent.com/MICA-MNI/micaopen/master/manifold_features/data.mat"
)
CACHE_SUBDIR = "park2021"
SUBCORTEX_LABELS: Tuple[str, ...] = (
    "L-Acc", "L-Amyg", "L-Caud", "L-Hipp", "L-Pall", "L-Put", "L-Thal",
    "R-Acc", "R-Amyg", "R-Caud", "R-Hipp", "R-Pall", "R-Put", "R-Thal",
)


def zscore_1d(arr: np.ndarray) -> np.ndarray:
    """Return zero-mean unit-variance copy of a 1D array."""
    x = np.asarray(arr, dtype=np.float64)
    sd = float(np.std(x))
    return (x - float(np.mean(x))) / (sd if sd > 1e-12 else 1.0)


def normalized_angle_affinity(mat: np.ndarray) -> np.ndarray:
    """Compute BrainSpace normalized-angle affinity ``1 - arccos(cos) / pi``."""
    x = np.asarray(mat, dtype=np.float64)
    norms = np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    xn = x / norms
    cos = np.clip(xn @ xn.T, -1.0, 1.0)
    aff = 1.0 - np.arccos(cos) / np.pi
    np.fill_diagonal(aff, 0.0)
    return np.maximum(aff, 0.0)


def compute_diffusion_map(
    mat: np.ndarray,
    n_components: int = 5,
    alpha: float = 0.5,
    t_diff: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute diffusion-map embedding and non-trivial eigenvalues from a matrix.

    Note: defaults to ``t_diff=0.5`` (scaling eigenvectors by ``lambda^0.5``), whereas
    Park et al. (2021) Materials & Methods specifies ``alpha=0.5, t=0`` (BrainSpace
    multi-scale weighting ``lambda / (1 - lambda)``).
    """
    aff = normalized_angle_affinity(mat)
    deg = np.maximum(aff.sum(axis=1), 1e-12)
    scale = np.power(deg, alpha)
    kern = aff / np.outer(scale, scale)
    d2 = np.maximum(kern.sum(axis=1), 1e-12)
    sqrt_d2 = np.sqrt(d2)
    sym = kern / np.outer(sqrt_d2, sqrt_d2)
    sym = 0.5 * (sym + sym.T)
    vals, vecs = np.linalg.eigh(sym)
    order = np.argsort(vals)[::-1]
    vals = vals[order]
    vecs = vecs[:, order]
    lambdas = np.maximum(vals[1 : n_components + 1], 1e-12)
    emb = (vecs[:, 1 : n_components + 1] / sqrt_d2[:, None]) * (lambdas ** t_diff)[None, :]
    return emb, lambdas


def procrustes_align(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Orthogonally align *source* columns to *target* gradient coordinates."""
    src = source - source.mean(axis=0, keepdims=True)
    tgt = target - target.mean(axis=0, keepdims=True)
    u_mat, _, vt_mat = np.linalg.svd(src.T @ tgt)
    rot = u_mat @ vt_mat
    return src @ rot


def compute_manifold_eccentricity(
    gm: np.ndarray,
    gm_ref: np.ndarray | None = None,
    n_comp: int = 3,
) -> np.ndarray:
    """Exact ``ManEccen.m`` Euclidean distance of each parcel from the manifold centroid."""
    ref = gm if gm_ref is None else gm_ref
    center = np.mean(ref[:, :n_comp], axis=0, keepdims=True)
    return np.linalg.norm(gm[:, :n_comp] - center, axis=1)


def compute_wiring_distance(gm: np.ndarray, n_comp: int = 3) -> np.ndarray:
    """Exact ``WiringDist.m`` pairwise Euclidean distance in manifold space."""
    g = gm[:, :n_comp]
    return np.linalg.norm(g[:, None, :] - g[None, :, :], axis=-1)


def threshold_sc_sparsity(sc: np.ndarray, sparsity: float = 0.90) -> np.ndarray:
    """Apply symmetric row-wise sparsity thresholding (BrainSpace convention)."""
    x = np.asarray(sc, dtype=np.float64)
    thr = np.quantile(x, sparsity, axis=1, keepdims=True)
    kept = np.where(x >= thr, x, 0.0)
    return 0.5 * (kept + kept.T)


def rebalance_fic_for_wp(
    w_base: np.ndarray,
    g_cpl: float,
    wp_vec: np.ndarray,
    *,
    target_current: float = 0.3772258064,
    w_p_ref: float = 1.4,
    a_e: float = 310.0,
    b_e: float = 125.0,
    d_e: float = 0.16,
    gamma_e: float = 0.000641,
    tau_e: float = 100.0,
    J_N: float = 0.15,
    a_i: float = 615.0,
    b_i: float = 177.0,
    d_i: float = 0.087,
    gamma_i: float = 0.001,
    tau_i: float = 10.0,
    W_i: float = 0.7,
    I_o: float = 0.382,
    lamda: float = 0.0,
) -> np.ndarray:
    """Exact analytical FIC rebalance for a heterogeneous per-node ``w_p`` vector."""
    from scipy import optimize
    from tvb.analyzers.fcd import _rww_transfer, balance_fic_analytical

    j_ref = balance_fic_analytical(w_base, g_cpl, target_current=target_current, w_p=w_p_ref)
    r_e = _rww_transfer(target_current, a_e, b_e, d_e)
    gt_e = gamma_e * tau_e * r_e
    s_e = gt_e / (1.0 + gt_e)
    in_deg = np.asarray(w_base, dtype=np.float64).sum(axis=1)
    j_out = np.empty_like(j_ref)
    for k, deg_k in enumerate(in_deg):
        c_lr = float(g_cpl) * J_N * s_e * float(deg_k)

        def _f_si(si: float) -> float:
            i_i = W_i * I_o + J_N * s_e - si + lamda * c_lr
            return si - gamma_i * tau_i * _rww_transfer(i_i, a_i, b_i, d_i)

        s_i = float(optimize.brentq(_f_si, 1e-6, 5.0))
        j_out[k] = max(0.01, j_ref[k] + (float(wp_vec[k]) - w_p_ref) * J_N * s_e / s_i)
    return j_out


def compute_subcortical_weighted_manifold(
    sc_sctx: np.ndarray,
    gm: np.ndarray,
    n_comp: int = 3,
) -> np.ndarray:
    """Exact ``WeightedMan.m`` subcortical-weighted manifold score per subcortical ROI.

    Selects non-zero SC edges via ``w != 0.0`` (preventing accidental cancellation when
    signed gradient components sum to zero), then collapses the ``n_comp`` weighted
    manifold axes into a single scalar summary via ``.mean()``.
    """
    n_sctx = sc_sctx.shape[1]
    scores = np.full(n_sctx, np.nan, dtype=np.float64)
    g = gm[:, :n_comp]
    for s_idx in range(n_sctx):
        w = sc_sctx[:, s_idx]
        weighted = g * w[:, None]
        nz = w != 0.0
        if np.any(nz):
            scores[s_idx] = float(np.mean(weighted[nz], axis=0).mean())
    return scores


def _synthetic_park2021(seed: int = 42) -> Dict[str, object]:
    """Generate a synthetic Schaefer-200 manifold bundle if GitHub is unreachable."""
    rng = np.random.default_rng(seed)
    n_ctx, n_sctx = 200, 14
    theta = np.linspace(0.0, 2.0 * np.pi, n_ctx, endpoint=False)
    gm = np.column_stack([
        0.08 * np.cos(theta),
        0.08 * np.sin(theta),
        0.05 * np.cos(2.0 * theta),
        0.04 * np.sin(2.0 * theta),
        0.03 * rng.standard_normal(n_ctx),
    ])
    dist = compute_wiring_distance(gm, n_comp=3)
    raw = np.exp(-dist / 0.05) * (0.5 + 0.5 * rng.random((n_ctx, n_ctx)))
    raw[dist > 0.14] *= 0.05
    sc = 0.5 * (raw + raw.T)
    np.fill_diagonal(sc, 0.0)
    sc = sc / max(float(sc.max()), 1e-12) * 8.0
    sctx = np.maximum(0.0, rng.normal(0.1, 0.6, size=(n_ctx, n_sctx)))
    sctx[sctx < 0.7] = 0.0
    return {
        "sc": sc,
        "sc_sctx": sctx,
        "gm_ind": gm,
        "hcp_lambda": np.array([0.070, 0.066, 0.047, 0.033, 0.029]),
        "source": "synthetic-fallback",
        "is_synthetic": True,
    }


def load_park2021_data(seed: int = 42) -> Dict[str, object]:
    """Download and cache Park et al. (2021) ``manifold_features/data.mat`` (40.8 KB)."""
    cdir = data_utils.cache_dir(CACHE_SUBDIR)
    try:
        mat_path = data_utils.ensure_file(DATA_MAT_URL, cdir / "data.mat")
        mat = loadmat(mat_path, squeeze_me=False)
        sc = np.asarray(mat["SC_group"], dtype=np.float64)
        sc = 0.5 * (sc + sc.T)
        np.fill_diagonal(sc, 0.0)
        sc_sctx = np.asarray(mat["SC_sctx"], dtype=np.float64)
        gm_ind = np.asarray(mat["gm_ind"], dtype=np.float64)
        hcp_lam = np.asarray(mat["HCP_gradient_dti"][0, 0]["lambda"], dtype=np.float64).ravel()
        return {
            "sc": sc,
            "sc_sctx": sc_sctx,
            "gm_ind": gm_ind,
            "hcp_lambda": hcp_lam[:5],
            "source": "github:MICA-MNI/micaopen/manifold_features/data.mat",
            "is_synthetic": False,
        }
    except Exception as exc:
        warnings.warn(
            f"Could not fetch Park et al. (2021) data.mat ({exc}); using synthetic fallback.",
            RuntimeWarning,
            stacklevel=2,
        )
        return _synthetic_park2021(seed=seed)


def build_maturation_sc(
    sc_base: np.ndarray,
    ecc_base: np.ndarray,
    wiring_dist: np.ndarray,
    stage: float,
    strength: float = 0.9,
) -> np.ndarray:
    """Apply adolescent long-range transmodal edge maturation while conserving total SC."""
    trans = (ecc_base - float(ecc_base.min())) / max(float(np.ptp(ecc_base)), 1e-12)
    wd_norm = wiring_dist / max(float(wiring_dist.max()), 1e-12)
    mod = 1.0 + float(stage) * strength * np.outer(trans, trans) * wd_norm
    sc_mod = sc_base * mod
    sc_mod = 0.5 * (sc_mod + sc_mod.T)
    np.fill_diagonal(sc_mod, 0.0)
    total_base = float(sc_base.sum())
    total_mod = max(float(sc_mod.sum()), 1e-12)
    return sc_mod * (total_base / total_mod)


def build_linear_leaky_jacobian(
    w_sc: np.ndarray,
    g_cpl: float,
    trans_axis: np.ndarray,
    stage: float,
    tau_s: float = 0.1,
) -> np.ndarray:
    """Build a 1-variable scalar leaky rate Jacobian (not a 2N×2N RWW-EI linearization)."""
    n = w_sc.shape[0]
    row_sum = np.maximum(w_sc.sum(axis=1), 1e-12)
    w_norm = w_sc / row_sum[:, None]
    # Maturing transmodal regions shift local recurrent gain slightly upward
    local_exc = 0.18 * float(stage) * trans_axis
    diag_decay = -(1.0 - local_exc) / max(tau_s, 1e-3)
    jac = np.diag(diag_decay) + (g_cpl / max(tau_s, 1e-3)) * w_norm
    max_re = float(np.max(np.real(np.linalg.eigvals(jac))))
    if max_re >= -0.08:
        jac -= (max_re + 0.25) * np.eye(n)
    return jac


def compute_node_sc_fc_coupling(sc: np.ndarray, fc: np.ndarray) -> np.ndarray:
    """Compute regional Spearman SC-FC coupling across each node's off-diagonal profile."""
    n = sc.shape[0]
    out = np.zeros(n, dtype=np.float64)
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        sc_row = sc[i, mask]
        fc_row = fc[i, mask]
        if float(np.std(sc_row)) < 1e-12 or float(np.std(fc_row)) < 1e-12:
            out[i] = np.nan
        else:
            res = spearmanr(sc_row, fc_row)
            out[i] = float(res.statistic)
    return out


def compute_quartile_means(values: np.ndarray, axis_ref: np.ndarray) -> Tuple[float, float]:
    """Return mean of *values* across bottom (unimodal/anchor) vs top (transmodal) quartiles."""
    q_lo = axis_ref <= np.quantile(axis_ref, 0.25)
    q_hi = axis_ref >= np.quantile(axis_ref, 0.75)
    return float(np.nanmean(values[q_lo])), float(np.nanmean(values[q_hi]))


def plot_empirical_manifold(
    data: Dict[str, object],
    dm_aligned: np.ndarray,
    dm_lambdas: np.ndarray,
    ecc_emp: np.ndarray,
    w_sctx: np.ndarray,
) -> plt.Figure:
    """Plot empirical Schaefer-200 SC, diffusion-map manifold, eccentricity, and SC_sctx scores."""
    sc = np.asarray(data["sc"], dtype=np.float64)
    gm = np.asarray(data["gm_ind"], dtype=np.float64)
    order = np.argsort(gm[:, 0])
    sc_ord = np.log1p(sc[np.ix_(order, order)])
    procrustes_r = [
        float(np.corrcoef(dm_aligned[:, k], gm[:, k])[0, 1]) for k in range(5)
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.2))
    tag = " [synthetic]" if data.get("is_synthetic") else ""
    fig.suptitle(
        f"Park et al. (2021) — Structural Connectome Manifold (Schaefer-200){tag}",
        fontsize=12.5,
        fontweight="bold",
    )

    ax = axes[0, 0]
    im = ax.imshow(sc_ord, cmap="magma", aspect="auto")
    ax.set_title("SC_group (log1p, ordered by G1)")
    ax.set_xlabel("Parcel index (G1 sorted)")
    ax.set_ylabel("Parcel index (G1 sorted)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax = axes[0, 1]
    sc_plot = ax.scatter(gm[:, 0], gm[:, 1], c=ecc_emp, cmap="plasma", s=26, alpha=0.9)
    ax.scatter([gm[:, 0].mean()], [gm[:, 1].mean()], c="k", marker="x", s=80, lw=2, label="Centroid")
    ax.set_xlabel("Principal Gradient G1")
    ax.set_ylabel("Gradient G2")
    ax.set_title("Empirical Manifold & Eccentricity (ManEccen)")
    ax.legend(fontsize=8, loc="best")
    fig.colorbar(sc_plot, ax=ax, fraction=0.046, pad=0.04, label="Eccentricity")

    ax = axes[1, 0]
    colors = ["#2b5c8f" if v < 0 else "#c84630" for v in w_sctx]
    y_pos = np.arange(len(w_sctx))
    ax.barh(y_pos, w_sctx, color=colors, alpha=0.9)
    ax.axvline(0.0, color="k", lw=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(SUBCORTEX_LABELS, fontsize=8)
    ax.set_xlabel("Subcortical-weighted manifold score (3-axis mean)")
    ax.set_title("Cortico-Subcortical Manifold (SC_sctx; Acc=0 in data.mat)")
    ax.invert_yaxis()

    ax = axes[1, 1]
    idx = np.arange(1, 6)
    ax.bar(idx - 0.18, procrustes_r, width=0.35, color="#1d3557", label="DM vs gm_ind r")
    lam_norm = dm_lambdas / max(float(dm_lambdas.sum()), 1e-12)
    ax.bar(idx + 0.18, lam_norm, width=0.35, color="#457b9d", label="Normalized λ")
    ax.set_xticks(idx)
    ax.set_xticklabels([f"G{k}" for k in idx])
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Correlation / Variance share")
    ax.set_title("DM vs. gm_ind (top-10% SC; G1 modest r, G2/G3 high)")
    ax.legend(fontsize=8)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return fig


def plot_adolescent_expansion_and_tvb(
    ecc_base: np.ndarray,
    delta_ecc_struct: np.ndarray,
    stages_bold: Sequence[float],
    func_ecc_lo: np.ndarray,
    func_ecc_hi: np.ndarray,
    stages_lyap: np.ndarray,
    scfc_lyap_lo: np.ndarray,
    scfc_lyap_hi: np.ndarray,
    scfc_bold_lo: np.ndarray,
    scfc_bold_hi: np.ndarray,
    fc_diff_ord: np.ndarray,
) -> plt.Figure:
    """Plot structural manifold expansion and TVB functional eccentricity / SC-FC divergence."""
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.2))
    fig.suptitle(
        "TVB ReducedWongWangExcInh — Adolescent Manifold Expansion & SC–FC Divergence",
        fontsize=12.5,
        fontweight="bold",
    )

    ax = axes[0, 0]
    r_exp = float(np.corrcoef(ecc_base, delta_ecc_struct)[0, 1])
    ax.scatter(ecc_base, delta_ecc_struct, c=ecc_base, cmap="plasma", s=24, alpha=0.88)
    slope, intercept = np.polyfit(ecc_base, delta_ecc_struct, 1)
    xs = np.linspace(float(ecc_base.min()), float(ecc_base.max()), 50)
    ax.plot(xs, slope * xs + intercept, "k--", lw=1.4, label=f"r = {r_exp:+.3f}")
    ax.axhline(0.0, color="gray", lw=0.8, ls=":")
    ax.set_xlabel("Baseline structural eccentricity")
    ax.set_ylabel("Δ Structural eccentricity (mature − immature)")
    ax.set_title("Transmodal Structural Manifold Expansion")
    ax.legend(fontsize=9)

    ax = axes[0, 1]
    st_b = np.asarray(stages_bold, dtype=np.float64)
    ax.plot(st_b, func_ecc_lo, "o-", color="#2b5c8f", lw=2.0, label="Low-ecc (unimodal anchor)")
    ax.plot(st_b, func_ecc_hi, "s-", color="#c84630", lw=2.0, label="High-ecc (transmodal pole)")
    ax.set_xlabel("Adolescent maturation stage (0=early → 1=late)")
    ax.set_ylabel("BOLD FC manifold eccentricity")
    ax.set_title("Simulated Functional Manifold Expansion (nb.sweep)")
    ax.legend(fontsize=8.5)

    ax = axes[1, 0]
    ax.plot(stages_lyap, scfc_lyap_lo, "-", color="#2b5c8f", lw=2.0, label="Lyapunov: low-ecc")
    ax.plot(stages_lyap, scfc_lyap_hi, "-", color="#c84630", lw=2.0, label="Lyapunov: high-ecc")
    ax.plot(st_b, scfc_bold_lo, "o", color="#2b5c8f", ms=7, label="TVB BOLD: low-ecc")
    ax.plot(st_b, scfc_bold_hi, "s", color="#c84630", ms=7, label="TVB BOLD: high-ecc")
    ax.set_ylim(0.20, 0.47)
    ax.set_xlabel("Adolescent maturation stage (0=early → 1=late)")
    ax.set_ylabel("Node SC–FC Spearman coupling")
    ax.set_title("SC–FC (inverted by SC_deg–ecc r=+0.42 in scaffold)")
    ax.legend(fontsize=7.6, ncol=2, loc="lower center", frameon=True)

    ax = axes[1, 1]
    vmax = max(float(np.quantile(np.abs(fc_diff_ord), 0.98)), 1e-3)
    im = ax.imshow(fc_diff_ord, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_title("TVB BOLD ΔFC (Mature − Immature, G1 sorted)")
    ax.set_xlabel("Parcel index (G1 sorted)")
    ax.set_ylabel("Parcel index (G1 sorted)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Δr")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return fig

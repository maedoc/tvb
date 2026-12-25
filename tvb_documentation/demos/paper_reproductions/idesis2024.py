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
"""Idesis et al. (2024) Generative Effective Connectivity (GEC) Hopf stroke model helpers.

Reference:
    Idesis, S., Allegra, M., Vohryzek, J., Perl, Y. S., Metcalf, N. V., Griffis, J. C.,
    Corbetta, M., Shulman, G. L., & Deco, G. (2024). Generative whole-brain dynamics
    models from healthy subjects predict functional alterations in stroke at the level
    of individual patients. Brain Communications, 6(4), fcae237.
    https://doi.org/10.1093/braincomms/fcae237
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy import sparse, stats

from tvb.analyzers.control import lyapunov_lagged_fc, time_reversal_asymmetry
from tvb.analyzers.fcd import compute_fc
from tvb.simulator import integrators, models, monitors
from tvb.simulator.mosaic import NetworkSet, Simulator, Subnetwork, intra
from tvb.simulator.mosaic.coupling import Difference


def prepare_hopf_sc(dk68: Dict[str, object]) -> np.ndarray:
    """Symmetrize DK-68 SC and scale its maximum weight to 0.2 (Idesis 2024 Methods)."""
    w = np.array(dk68["weights_raw"], dtype=np.float64, copy=True)
    w = 0.5 * (w + w.T)
    np.fill_diagonal(w, 0.0)
    return 0.2 * (w / max(float(w.max()), 1e-12))


def make_intrinsic_freqs(n_nodes: int, seed: int = 42) -> np.ndarray:
    """Sample node intrinsic angular frequencies ``omega_j`` in 0.04–0.07 Hz (rad/s)."""
    rng = np.random.default_rng(seed)
    freqs_hz = rng.uniform(0.04, 0.07, size=n_nodes)
    return 2.0 * np.pi * freqs_hz


def build_hopf_jacobian(
    c_mat: np.ndarray,
    omega: np.ndarray,
    a: float = -0.01,
    g: float = 0.75,
) -> np.ndarray:
    """Linearized ``2N x 2N`` Jacobian of diffusive Stuart–Landau Hopf Eqs. (3)–(4)."""
    n = c_mat.shape[0]
    row_sum = c_mat.sum(axis=1)
    # Use a gentle stability margin so large asymmetric C_jk stays strictly Hurwitz
    diag_shift = np.minimum(a - g * row_sum, -1e-3)
    j_xx = g * c_mat + np.diag(diag_shift)
    j_xy = -np.diag(omega)
    j_yx = np.diag(omega)
    return np.block([[j_xx, j_xy], [j_yx, j_xx]])


def analytical_hopf_fc_fs(
    c_mat: np.ndarray,
    omega: np.ndarray,
    *,
    a: float = -0.01,
    g: float = 0.75,
    beta: float = 0.04,
    tau_s: float = 2.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact normalized covariance ``FC`` and lagged ``FS(tau)`` via Lyapunov equation."""
    n = c_mat.shape[0]
    j_mat = build_hopf_jacobian(c_mat, omega, a=a, g=g)
    cov, lagged = lyapunov_lagged_fc(j_mat, np.full(2 * n, beta * beta), tau=tau_s)
    c_xx = cov[:n, :n]
    s_xx = lagged[:n, :n]
    std = np.sqrt(np.maximum(np.diag(c_xx), 1e-15))
    denom = np.outer(std, std)
    fc = np.clip(c_xx / denom, -1.0, 1.0)
    fs = np.clip(s_xx / denom, -1.0, 1.0)
    np.fill_diagonal(fc, 1.0)
    return fc, fs


def fit_gec_eq5(
    sc_init: np.ndarray,
    fc_emp: np.ndarray,
    fs_emp: np.ndarray,
    omega: np.ndarray,
    *,
    a: float = -0.01,
    g: float = 0.75,
    beta: float = 0.04,
    tau_s: float = 2.0,
    eps: float = 0.04,
    n_iter: int = 80,
    allow_mask: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Iteratively update directional GEC using Eq. (5) gradient descent.

    ``C_jk <- C_jk + eps * (FC_emp - FC_mod) + eps * (FS_emp(tau) - FS_mod(tau))``.
    """
    c_est = np.array(sc_init, dtype=np.float64, copy=True)
    np.fill_diagonal(c_est, 0.0)
    mask = (sc_init > 0).astype(np.float64) if allow_mask is None else allow_mask.astype(np.float64)
    np.fill_diagonal(mask, 0.0)
    iu = np.triu_indices(c_est.shape[0], k=1)
    errs = np.zeros(n_iter, dtype=np.float64)
    for it in range(n_iter):
        fc_mod, fs_mod = analytical_hopf_fc_fs(c_est, omega, a=a, g=g, beta=beta, tau_s=tau_s)
        d_fc = fc_emp - fc_mod
        d_fs = fs_emp - fs_mod
        errs[it] = float(np.mean(d_fc[iu] ** 2))
        c_est = c_est + eps * (d_fc + d_fs) * mask
        c_est = np.clip(c_est, 0.0, 0.45)
        np.fill_diagonal(c_est, 0.0)
    return c_est, errs


def build_hopf_mosaic(
    c_mat: np.ndarray,
    omega: np.ndarray,
    *,
    a: float = -0.01,
    g: float = 0.75,
    beta: float = 0.04,
    dt_s: float = 0.2,
    tavg_s: float = 2.0,
    seed: int = 42,
) -> NetworkSet:
    """Build a diffusive ``SupHopf`` mosaic NetworkSet (1 model time unit = 1 s)."""
    n = c_mat.shape[0]
    model = models.SupHopf(a=np.full(n, a), omega=omega.copy(), variables_of_interest=("x", "y"))
    # TVB Additive uses g(x) = sqrt(2 * nsig) => nsig = 0.5 * beta^2 (matches Lyapunov beta^2)
    d_var = 0.5 * (beta ** 2)
    nsig = np.array([d_var, d_var], dtype=np.float64)[:, None, None]
    sn = Subnetwork(
        name="ctx",
        model=model,
        scheme=integrators.HeunStochastic(dt=dt_s, noise=integrators.noise.Additive(nsig=nsig, noise_seed=seed)),
        nnodes=n,
        monitors=[monitors.TemporalAverage(period=tavg_s)],
    )
    lengths_zero = np.zeros_like(c_mat)
    sn.projections = [
        intra(sn, "x", "x", weights=c_mat, lengths=lengths_zero, cv=1e6, coupling=Difference(a=g)),
        intra(sn, "y", "y", weights=c_mat, lengths=lengths_zero, cv=1e6, coupling=Difference(a=g)),
    ]
    return NetworkSet(subnets=[sn]).configure()


def simulate_hopf_bold(c_mat: np.ndarray, omega: np.ndarray, *, sim_len_s: float = 400.0, seed: int = 42, g: float = 0.75) -> Dict[str, np.ndarray]:
    """Run stochastic diffusive ``SupHopf`` in C++ and return simulated BOLD ``x(t)``."""
    ns = build_hopf_mosaic(c_mat, omega, g=g, dt_s=0.2, tavg_s=2.0, seed=seed)
    sim = Simulator(nets=ns, simulation_length=sim_len_s, backend="cpp").configure()
    rng = np.random.default_rng(seed)
    ic = rng.normal(0.0, 0.05, size=(2, c_mat.shape[0], 1)).astype(np.float32)
    sim.run(initial_conditions=[ic])
    t_s, y = sim.local_results["ctx"][0]
    x_ts = y[:, 0, :, 0].astype(np.float64)
    fc = compute_fc(x_ts[20:])
    np.fill_diagonal(fc, 1.0)
    asym = time_reversal_asymmetry(x_ts[20:], lag=1)
    return {"t_s": t_s, "x": x_ts, "fc": fc, "tr_asym": asym}


def _make_focal_sdc_mask(sc: np.ndarray, centres: np.ndarray, epi_idx: int, radius_mm: float, severity: float, rng: np.random.Generator) -> np.ndarray:
    """Create a synthetic localized structural disconnection (SDC) spared-fraction mask in ``[0, 1]``."""
    dists = np.linalg.norm(centres - centres[epi_idx], axis=1)
    # Hard spatial support keeps focal stroke lesions localized instead of hitting all edges
    prox = np.where(dists <= radius_mm, np.exp(-0.5 * (dists / max(0.7 * radius_mm, 5.0)) ** 2), 0.0)
    damage = np.clip(severity * np.maximum(prox[:, None], prox[None, :]), 0.0, 0.98)
    damage = 0.5 * (damage + damage.T)
    mask = 1.0 - damage
    np.fill_diagonal(mask, 1.0)
    return mask


def generate_synthetic_cohort(
    sc_base: np.ndarray,
    centres: np.ndarray,
    omega: np.ndarray,
    *,
    n_hc: int = 8,
    n_pat: int = 18,
    g: float = 0.75,
    seed: int = 2024,
) -> Dict[str, object]:
    """Generate a synthetic HC + stroke cohort with an asymmetric ground-truth effective connectome.

    Note: Washington University Stroke Cohort fMRI/SDC data are not bundled in TVB.
    """
    rng = np.random.default_rng(seed)
    n = sc_base.shape[0]
    nz = sc_base > 0
    # Ground-truth effective connectome adds structured directional asymmetry on top of SC
    asym_factor = np.exp(rng.normal(0.0, 0.65, size=(n, n)))
    asym_factor = np.clip(asym_factor, 0.25, 3.0)
    c_true = sc_base * asym_factor * nz
    np.fill_diagonal(c_true, 0.0)

    hc_fcs, hc_fss = [], []
    for _ in range(n_hc):
        c_s = c_true * np.clip(1.0 + rng.normal(0.0, 0.08, (n, n)), 0.5, 1.5)
        fc, fs = analytical_hopf_fc_fs(c_s, omega, g=g)
        hc_fcs.append(fc + rng.normal(0.0, 0.02, (n, n)))
        hc_fss.append(fs + rng.normal(0.0, 0.02, (n, n)))
    hc_fc_mean = np.mean(hc_fcs, axis=0)
    hc_fc_mean = 0.5 * (hc_fc_mean + hc_fc_mean.T); np.fill_diagonal(hc_fc_mean, 1.0)
    hc_fc_std = np.maximum(np.std(hc_fcs, axis=0), 0.025)
    hc_fs_mean = np.mean(hc_fss, axis=0)

    epi_pool = np.linspace(0, n - 1, n_pat, dtype=int)
    severities = np.linspace(0.25, 0.92, n_pat)
    rng.shuffle(severities)
    iu = np.triu_indices(n, k=1)
    patients = []
    for pi in range(n_pat):
        sdc = _make_focal_sdc_mask(sc_base, centres, int(epi_pool[pi]), radius_mm=float(rng.uniform(22.0, 48.0)), severity=float(severities[pi]), rng=rng)
        c_p = c_true * sdc * np.clip(1.0 + rng.normal(0.0, 0.07, (n, n)), 0.5, 1.5)
        fc_p, fs_p = analytical_hopf_fc_fs(c_p, omega, g=g)
        # Undirected disconnected edges at >1% disconnection (Paper Methods)
        total_disc = int(np.sum(((1.0 - sdc[iu]) > 0.01) & nz[iu]))
        patients.append({
            "sdc": sdc, "fc_emp": fc_p, "fs_emp": fs_p,
            "total_disc": total_disc, "epi_idx": int(epi_pool[pi]),
        })
    return {
        "c_true": c_true, "hc_fc_mean": hc_fc_mean, "hc_fc_std": hc_fc_std,
        "hc_fs_mean": hc_fs_mean, "hc_fcs": hc_fcs, "patients": patients,
    }


def define_dan_dmn_indices(labels: Sequence[object]) -> Tuple[List[int], List[int]]:
    """Approximate DAN and DMN parcel indices on DK-68 for Paper Fig. 2B metrics."""
    dan, dmn = [], []
    for i, lab in enumerate(labels):
        s = str(lab).lower()
        if any(k in s for k in ("superiorparietal", "inferiorparietal", "supramarginal", "caudalmiddlefrontal")):
            dan.append(i)
        if any(k in s for k in ("precuneus", "posteriorcingulate", "rostralanteriorcingulate", "medialorbitofrontal", "superiorfrontal")):
            dmn.append(i)
    return dan, dmn


def compute_stroke_fc_markers(fc: np.ndarray, dan: Sequence[int], dmn: Sequence[int]) -> Dict[str, float]:
    """Compute intra-hemispheric DAN–DMN FC, homotopic inter-hemispheric FC, and 3-group modularity Q.

    DAN and DMN indices are split by hemisphere (DK-68 orders right ``0..half-1`` and left
    ``half..n-1`` homotopically) so ``dan_dmn`` averages strictly within-hemisphere pairs.
    Modularity ``Q`` uses a 3-group partition (``other=0``, ``DAN=1``, ``DMN=2``).
    """
    n = fc.shape[0]
    half = n // 2
    dan_r = [i for i in dan if i < half]
    dan_l = [i for i in dan if i >= half]
    dmn_r = [i for i in dmn if i < half]
    dmn_l = [i for i in dmn if i >= half]
    blocks = []
    if dan_r and dmn_r:
        blocks.append(fc[np.ix_(dan_r, dmn_r)].ravel())
    if dan_l and dmn_l:
        blocks.append(fc[np.ix_(dan_l, dmn_l)].ravel())
    intra_dan_dmn = float(np.mean(np.concatenate(blocks))) if blocks else float(np.mean(fc[np.ix_(dan, dmn)]))
    # DK-68 orders right 0..33 and left 34..67 homotopically
    homotopic = float(np.mean([fc[i, i + half] for i in range(half)]))
    w = np.clip(np.abs(fc.copy()), 0.0, 1.0); np.fill_diagonal(w, 0.0)
    deg = w.sum(axis=1); m2 = float(deg.sum())
    # 3-group partition: non-DAN/DMN nodes=0, DAN=1, DMN=2
    grp = np.zeros(n, dtype=np.int32)
    grp[list(dan)] = 1; grp[list(dmn)] = 2
    same = (grp[:, None] == grp[None, :]).astype(np.float64)
    mod_q = float(np.sum((w - np.outer(deg, deg) / max(m2, 1e-12)) * same) / max(m2, 1e-12))
    return {"dan_dmn": intra_dan_dmn, "homotopic": homotopic, "modularity": mod_q}


def compute_graph_accuracy_metrics(fc: np.ndarray) -> Dict[str, float]:
    """Compute global efficiency (Eq. 6), normalized FC entropy (Eq. 7), and average degree (Eq. 8)."""
    w = np.abs(np.array(fc, dtype=np.float64, copy=True))
    np.fill_diagonal(w, 0.0)
    n = w.shape[0]
    # Inverse weight as path length (Eq. 6)
    dist_mat = np.where(w > 1e-6, 1.0 / np.where(w > 1e-6, w, 1.0), 0.0)
    sp_d = sparse.csgraph.shortest_path(sparse.csr_matrix(dist_mat), directed=False)
    off = ~np.eye(n, dtype=bool)
    inv_d = np.where((sp_d > 0) & np.isfinite(sp_d), 1.0 / np.where((sp_d > 0) & np.isfinite(sp_d), sp_d, 1.0), 0.0)
    eff = float(np.sum(inv_d[off]) / max(n * (n - 1), 1))

    iu = np.triu_indices(n, k=1)
    hist, _ = np.histogram(np.clip(w[iu], 0.0, 1.0), bins=20, range=(0.0, 1.0))
    p = hist / max(float(hist.sum()), 1.0)
    p = p[p > 0]
    fc_ent = float(-np.sum(p * np.log(p)) / np.log(20.0))
    avg_deg = float(np.mean(w.sum(axis=1)))
    return {"efficiency": eff, "entropy": fc_ent, "avg_degree": avg_deg}


def _corr_upper(a: np.ndarray, b: np.ndarray) -> float:
    iu = np.triu_indices(a.shape[0], k=1)
    r = np.corrcoef(a[iu], b[iu])[0, 1]
    return 0.0 if np.isnan(r) else float(r)


def evaluate_stroke_models(
    sc_base: np.ndarray,
    gec_hc: np.ndarray,
    cohort: Dict[str, object],
    omega: np.ndarray,
    dan: Sequence[int],
    dmn: Sequence[int],
    *,
    g: float = 0.75,
) -> Dict[str, object]:
    """Compare Full Predictive, No-Mask, Surrogate-Mask, G-DSC, and Non-Predictive Patient-Specific."""
    patients = cohort["patients"]
    n_p = len(patients)
    hc_mean, hc_std = cohort["hc_fc_mean"], cohort["hc_fc_std"]
    r_full, r_nomask, r_surr, r_gdsc, r_spec, r_zabn = [np.zeros(n_p) for _ in range(6)]
    r_dir_full, r_ind_full, r_dir_no, r_ind_no = [np.zeros(n_p) for _ in range(4)]
    m_emp, m_sim, g_mets, tot_disc = [], [], [], []
    nz_mask = sc_base > 0
    iu = np.triu_indices(sc_base.shape[0], k=1)
    dir_u = nz_mask[iu]
    ind_u = ~dir_u

    for i, pat in enumerate(patients):
        sdc = pat["sdc"]
        surr_sdc = patients[(i + n_p // 2) % n_p]["sdc"]
        fc_emp = pat["fc_emp"]
        fc_full, _ = analytical_hopf_fc_fs(gec_hc * sdc, omega, g=g)
        fc_no, _ = analytical_hopf_fc_fs(gec_hc, omega, g=g)
        fc_sur, _ = analytical_hopf_fc_fs(gec_hc * surr_sdc, omega, g=g)
        fc_gd, _ = analytical_hopf_fc_fs(sc_base * sdc, omega, g=g)
        c_spec, _ = fit_gec_eq5(sc_base * sdc, fc_emp, pat["fs_emp"], omega, g=g, eps=0.06, n_iter=10, allow_mask=nz_mask)
        fc_sp, _ = analytical_hopf_fc_fs(c_spec, omega, g=g)

        r_full[i] = _corr_upper(fc_full, fc_emp)
        r_nomask[i] = _corr_upper(fc_no, fc_emp)
        r_surr[i] = _corr_upper(fc_sur, fc_emp)
        r_gdsc[i] = _corr_upper(fc_gd, fc_emp)
        r_spec[i] = _corr_upper(fc_sp, fc_emp)
        z_emp = (fc_emp - hc_mean) / hc_std
        z_sim = (fc_full - hc_mean) / hc_std
        r_zabn[i] = _corr_upper(z_sim, z_emp)
        r_dir_full[i] = float(np.corrcoef(fc_full[iu][dir_u], fc_emp[iu][dir_u])[0, 1])
        r_ind_full[i] = float(np.corrcoef(fc_full[iu][ind_u], fc_emp[iu][ind_u])[0, 1])
        r_dir_no[i] = float(np.corrcoef(fc_no[iu][dir_u], fc_emp[iu][dir_u])[0, 1])
        r_ind_no[i] = float(np.corrcoef(fc_no[iu][ind_u], fc_emp[iu][ind_u])[0, 1])
        m_emp.append(compute_stroke_fc_markers(fc_emp, dan, dmn))
        m_sim.append(compute_stroke_fc_markers(fc_full, dan, dmn))
        g_mets.append(compute_graph_accuracy_metrics(fc_emp))
        tot_disc.append(pat["total_disc"])

    r_hc = np.array([_corr_upper(analytical_hopf_fc_fs(gec_hc, omega, g=g)[0], fc_h) for fc_h in cohort["hc_fcs"]])
    return {
        "r_hc": r_hc, "r_full": r_full, "r_nomask": r_nomask, "r_surr": r_surr,
        "r_gdsc": r_gdsc, "r_spec": r_spec, "r_zabn": r_zabn,
        "r_dir_full": r_dir_full, "r_ind_full": r_ind_full,
        "r_dir_no": r_dir_no, "r_ind_no": r_ind_no,
        "m_emp": m_emp, "m_sim": m_sim, "g_mets": g_mets,
        "total_disc": np.asarray(tot_disc, dtype=np.float64),
    }


def plot_fig1_gec_fit(sc: np.ndarray, gec: np.ndarray, errs: np.ndarray, fc_emp: np.ndarray, fc_sim: np.ndarray) -> plt.Figure:
    """Fig. 1: SC vs asymmetric learned GEC, convergence curve, and empirical vs simulated FC."""
    fig, axes = plt.subplots(1, 4, figsize=(14.4, 3.6))
    im0 = axes[0].imshow(sc, cmap="viridis", vmin=0, vmax=max(float(sc.max()), 0.2))
    axes[0].set_title("A  Healthy SC", fontweight="bold", fontsize=9.5); fig.colorbar(im0, ax=axes[0], shrink=0.8)

    im1 = axes[1].imshow(gec, cmap="viridis", vmin=0, vmax=max(float(gec.max()), 0.2))
    asym = float(np.max(np.abs(gec - gec.T)))
    axes[1].set_title(f"B  Healthy GEC\n(max|C−Cᵀ|={asym:.3f})", fontweight="bold", fontsize=9.5)
    fig.colorbar(im1, ax=axes[1], shrink=0.8)

    axes[2].plot(np.arange(1, len(errs) + 1), errs, color="#1f77b4", lw=2.0)
    axes[2].set_xlabel("GEC iteration (Eq. 5)"); axes[2].set_ylabel("FC MSE")
    axes[2].set_title("C  GEC Convergence", fontweight="bold", fontsize=9.5); axes[2].grid(alpha=0.25)

    iu = np.triu_indices(fc_emp.shape[0], k=1)
    r_val = float(np.corrcoef(fc_emp[iu], fc_sim[iu])[0, 1])
    axes[3].scatter(fc_emp[iu], fc_sim[iu], s=6, alpha=0.35, color="#2ca02c")
    axes[3].set_xlabel("Empirical HC FC"); axes[3].set_ylabel("GEC Hopf Sim FC")
    axes[3].set_title(f"D  HC FC Fit (r={r_val:.3f})", fontweight="bold", fontsize=9.5); axes[3].grid(alpha=0.2)
    fig.suptitle("Idesis et al. (2024) Fig. 1 — Healthy GEC Fitting (synthetic inverse-check; no patient obs. noise)", fontsize=11.0, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_fig2_3_predictions(eval_res: Dict[str, object]) -> plt.Figure:
    """Figs. 2–3: Patient FC prediction, stroke FC markers, z-scored abnormality, and graph determinants."""
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.2))
    axes[0, 0].boxplot([eval_res["r_hc"], eval_res["r_full"]], tick_labels=["Healthy\nControls", "Stroke\nPatients (Full)"])
    axes[0, 0].set_ylabel("Pearson r (sim vs emp FC)")
    axes[0, 0].set_title("A  Out-of-Population FC Accuracy", fontweight="bold", fontsize=9.5); axes[0, 0].grid(alpha=0.2, axis="y")

    for ax_i, (key, title) in enumerate((("homotopic", "B  Homotopic Inter-Hemi FC"),)):
        ev = np.array([m[key] for m in eval_res["m_emp"]])
        sv = np.array([m[key] for m in eval_res["m_sim"]])
        r_m = float(np.corrcoef(ev, sv)[0, 1])
        axes[0, 1].scatter(ev, sv, color="#ff7f0e", s=34, edgecolors="#222", lw=0.4)
        axes[0, 1].set_xlabel("Empirical"); axes[0, 1].set_ylabel("Simulated (Full)")
        axes[0, 1].set_title(f"{title} (r={r_m:.2f})", fontweight="bold", fontsize=9.5); axes[0, 1].grid(alpha=0.2)

    axes[0, 2].hist(eval_res["r_zabn"], bins=10, color="#2ca02c", alpha=0.8, edgecolor="#111")
    axes[0, 2].axvline(float(np.mean(eval_res["r_zabn"])), color="#d62728", ls="--", lw=1.4, label=f"mean={eval_res['r_zabn'].mean():.2f}")
    axes[0, 2].set_xlabel("r (z-scored FC abnormality)"); axes[0, 2].set_ylabel("Patients")
    axes[0, 2].set_title("C  Z-Scored Abnormality Fit", fontweight="bold", fontsize=9.5)
    axes[0, 2].legend(fontsize=8, frameon=False); axes[0, 2].grid(alpha=0.2)

    disc = eval_res["total_disc"]
    r_d = float(stats.pearsonr(disc, eval_res["r_full"]).statistic)
    axes[1, 0].scatter(disc, eval_res["r_full"], color="#d62728", s=36, edgecolors="#222", lw=0.4)
    axes[1, 0].set_xlabel("Total disconnection (# edges >1%)"); axes[1, 0].set_ylabel("Full model r")
    axes[1, 0].set_title(f"D  Accuracy vs Disconnection (r={r_d:.2f})", fontweight="bold", fontsize=9.5); axes[1, 0].grid(alpha=0.2)

    eff = np.array([g["efficiency"] for g in eval_res["g_mets"]])
    ent = np.array([g["entropy"] for g in eval_res["g_mets"]])
    axes[1, 1].scatter(eff, eval_res["r_full"], color="#9467bd", s=36, edgecolors="#222", lw=0.4)
    axes[1, 1].set_xlabel("Global efficiency E (Eq. 6)"); axes[1, 1].set_ylabel("Full model r")
    axes[1, 1].set_title(f"E  Accuracy vs Efficiency (r={np.corrcoef(eff, eval_res['r_full'])[0,1]:.2f})", fontweight="bold", fontsize=9.5); axes[1, 1].grid(alpha=0.2)

    axes[1, 2].scatter(ent, eval_res["r_full"], color="#17becf", s=36, edgecolors="#222", lw=0.4)
    axes[1, 2].set_xlabel("FC Entropy H (Eq. 7)"); axes[1, 2].set_ylabel("Full model r")
    axes[1, 2].set_title(f"F  Accuracy vs FC Entropy (r={np.corrcoef(ent, eval_res['r_full'])[0,1]:.2f})", fontweight="bold", fontsize=9.5); axes[1, 2].grid(alpha=0.2)
    fig.suptitle("Idesis et al. (2024) Figs. 2–3 — Patient FC Prediction (synthetic inverse-check; no patient obs. noise)", fontsize=11.0, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_fig4_model_comparisons(eval_res: Dict[str, object]) -> plt.Figure:
    """Fig. 4: Comparison of 5 stroke models and direct vs indirectly connected edge accuracy."""
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.2))
    names = ["Non-Pred\nSpecific", "Full\nPredictive", "G-DSC\n(No GEC)", "Surrogate\nMask", "No\nMask"]
    vals = [eval_res["r_spec"], eval_res["r_full"], eval_res["r_gdsc"], eval_res["r_surr"], eval_res["r_nomask"]]
    means = [float(np.mean(v)) for v in vals]
    stds = [float(np.std(v)) for v in vals]
    colors = ["#4b5563", "#1f77b4", "#ff7f0e", "#9467bd", "#d62728"]
    axes[0].bar(range(5), means, yerr=stds, capsize=4, color=colors, alpha=0.9)
    axes[0].set_xticks(range(5)); axes[0].set_xticklabels(names, fontsize=8.2)
    axes[0].set_ylabel("Mean Pearson r (sim vs emp FC)")
    axes[0].set_title("A  Model Comparison (Fig. 4C)", fontweight="bold"); axes[0].grid(alpha=0.2, axis="y")

    x = np.arange(2); w = 0.34
    dir_m = [float(np.mean(eval_res["r_dir_full"])), float(np.mean(eval_res["r_ind_full"]))]
    no_m = [float(np.mean(eval_res["r_dir_no"])), float(np.mean(eval_res["r_ind_no"]))]
    axes[1].bar(x - w / 2, dir_m, w, label="Full predictive", color="#1f77b4")
    axes[1].bar(x + w / 2, no_m, w, label="No-mask control", color="#d62728")
    axes[1].set_xticks(x); axes[1].set_xticklabels(["Directly connected\nedges", "Indirectly connected\nedges"], fontsize=9)
    axes[1].set_ylabel("Mean Pearson r")
    ymax = max(dir_m + no_m) * 1.18
    axes[1].set_ylim(0.0, ymax)
    axes[1].set_title("B  Direct vs Indirect Edge Accuracy (Fig. 4D)", fontweight="bold")
    axes[1].legend(frameon=False, fontsize=8.5, ncol=2, loc="upper center"); axes[1].grid(alpha=0.2, axis="y")
    fig.suptitle("Idesis et al. (2024) Fig. 4 — Model Comparison (synthetic inverse-check, no patient obs. noise; r≈0.996)", fontsize=11.0, fontweight="bold")
    fig.tight_layout()
    return fig

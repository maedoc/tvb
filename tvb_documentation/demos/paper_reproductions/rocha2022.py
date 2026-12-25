# -*- coding: utf-8 -*-
#
# TheVirtualBrain-Scientific Package. This package holds all simulators, and
# analysers necessary to run brain-simulations. You can use it stand alone or
# in conjunction with TheVirtualBrain-Framework Package.
#
# (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
# GPL-3.0-or-later
#
"""Helpers for Rocha et al. (2022) personalized stroke connectome criticality demo.

Citation: Rocha, R. P., Kocillari, L., Suweis, S., De Filippo De Grazia, M.,
Thiebaut de Schotten, M., Zorzi, M., & Corbetta, M. (2022). Recovery of neural
dynamics criticality in personalized whole-brain models of stroke.
Nature Communications, 13(1), 3683. DOI: 10.1038/s41467-022-30892-6 (CC-BY 4.0).
Data: Zenodo 10.5281/zenodo.6459955 / https://github.com/CorbettaLab/Rodrigo2022NatComm.
"""

from __future__ import annotations

import io
import warnings
import zipfile
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from . import data_utils

ROCHA_ZENODO_URL = (
    "https://zenodo.org/api/records/6459955/files/"
    "CorbettaLab/Rodrigo2022NatComm-V1.0.zip/content"
)

# Exact 31 activation thresholds from upstream DYN.f90
DYN_T_VALS = np.array(
    [
        0.0000, 0.0132, 0.0264, 0.0396, 0.0528, 0.0660, 0.0792, 0.0924,
        0.1056, 0.1105, 0.1155, 0.1188, 0.1221, 0.1287, 0.1320, 0.1353,
        0.1386, 0.1419, 0.1452, 0.1485, 0.1518, 0.1551, 0.1584, 0.1617,
        0.1650, 0.1683, 0.1716, 0.1782, 0.1848, 0.1914, 0.1980,
    ],
    dtype=np.float64,
)
# Exact transition probabilities from DYN.f90: (r1-1)/p1 = 5/1000, (r2-1)/p2 = 360/1000
P_SPONT = 0.005
P_RECOV = 0.360


def _synthetic_fallback() -> Dict[str, object]:
    rng = np.random.default_rng(42)
    n = 120
    raw = rng.random((n, n))
    raw = 0.5 * (raw + raw.T)
    np.fill_diagonal(raw, 0.0)
    raw[raw < 0.88] = 0.0
    row_s = np.maximum(raw.sum(axis=1, keepdims=True), 1e-12)
    con_mat = raw / row_s
    # Lesion ~15% of edges to mimic focal stroke SC disconnection
    pat = con_mat.copy()
    pat[:25, :] *= 0.25
    pat[:, :25] *= 0.25
    pat = pat / np.maximum(pat.sum(axis=1, keepdims=True), 1e-12)
    return {
        "con_mat": con_mat,
        "controls_t1": [con_mat] * 4,
        "patients_3mo": [pat] * 4,
        "patients_12mo": [0.6 * pat + 0.4 * con_mat] * 4,
        "paired_patient_ids": ["syn0", "syn1", "syn2", "syn3"],
        "ref_t": DYN_T_VALS,
        "ref_ctrl_s1": np.zeros_like(DYN_T_VALS),
        "ref_ctrl_s2": np.zeros_like(DYN_T_VALS),
        "ref_pat_3mo_s1": np.zeros_like(DYN_T_VALS),
        "ref_pat_3mo_s2": np.zeros_like(DYN_T_VALS),
        "ref_pat_1yr_s2": np.zeros_like(DYN_T_VALS),
        "is_synthetic": True,
    }


def _read_cohort_matrices(zf: zipfile.ZipFile, sub_name: str, tp_code: str, max_n: int) -> List[np.ndarray]:
    member = next(n for n in zf.namelist() if n.endswith(sub_name))
    mats: List[np.ndarray] = []
    with zipfile.ZipFile(io.BytesIO(zf.read(member))) as szf:
        files = sorted(
            x for x in szf.namelist() if x.endswith(".txt") and f"_{tp_code}_" in x.split("/")[-1][:10]
        )
        for fname in files[:max_n]:
            mats.append(np.loadtxt(io.BytesIO(szf.read(fname)), dtype=np.float64))
    return mats


def _read_paired_patient_matrices(
    zf: zipfile.ZipFile,
    max_n: int,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[str]]:
    """Load longitudinal patient SCs present at BOTH 3 months (pat_3) and 1 year (pat_1).

    Verified verbatim from Source_Data/README.txt:
      pat3 = 3 months patient (t1, n=54)
      pat1 = 1 year patient   (t2, n=59)
    """
    member = next(n for n in zf.namelist() if n.endswith("patients.zip"))
    with zipfile.ZipFile(io.BytesIO(zf.read(member))) as szf:
        names = sorted(x for x in szf.namelist() if x.endswith(".txt"))
        p3_map = {x.split("/")[-1].split("_")[2]: x for x in names if x.split("/")[-1].startswith("pat_3_")}
        p1_map = {x.split("/")[-1].split("_")[2]: x for x in names if x.split("/")[-1].startswith("pat_1_")}
        paired_ids = sorted(set(p3_map) & set(p1_map))[:max_n]
        mats_3mo = [np.loadtxt(io.BytesIO(szf.read(p3_map[sid])), dtype=np.float64) for sid in paired_ids]
        mats_1yr = [np.loadtxt(io.BytesIO(szf.read(p1_map[sid])), dtype=np.float64) for sid in paired_ids]
    return mats_3mo, mats_1yr, paired_ids


def _read_source_curve(szf: zipfile.ZipFile, rel_path: str) -> np.ndarray:
    arr = np.loadtxt(io.BytesIO(szf.read(rel_path)), delimiter=",", dtype=np.float64)
    # Row 0 holds subject IDs; rows 1..31 hold values across the 31 thresholds
    return np.nanmean(arr[1:, :], axis=1)


def load_rocha2022_data(max_per_group: int = 6, synthetic: bool = False) -> Dict[str, object]:
    """Load 319-ROI connectome, paired control/stroke SCs, and Source_Data curves.

    Timepoint mapping verified from ``Source_Data/README.txt``:
    ``con_3_*`` -> Controls t1 (n=24), ``pat_3_*`` -> Stroke 3 mo t1 (n=54),
    ``pat_1_*`` -> Stroke 1 yr t2 (n=59). Only longitudinal patients present in
    BOTH ``pat_3`` and ``pat_1`` (34 total) are returned.
    """
    if synthetic:
        warnings.warn("Using synthetic connectome fallback for rocha2022.")
        return _synthetic_fallback()
    try:
        rdir = data_utils.cache_dir("rocha2022")
        zpath = data_utils.ensure_file(ROCHA_ZENODO_URL, rdir / "Rodrigo2022NatComm-V1.0.zip", timeout=180)
        with zipfile.ZipFile(zpath) as zf:
            cm_name = next(n for n in zf.namelist() if n.endswith("con_mat.txt"))
            con_mat = np.loadtxt(io.BytesIO(zf.read(cm_name)), dtype=np.float64)
            ctrl_t1 = _read_cohort_matrices(zf, "controls.zip", "3", max_per_group)
            pat_3mo, pat_12mo, paired_ids = _read_paired_patient_matrices(zf, max_per_group)
            sd_name = next(n for n in zf.namelist() if n.endswith("Source_Data.zip"))
            with zipfile.ZipFile(io.BytesIO(zf.read(sd_name))) as szf:
                ref_t = np.loadtxt(io.BytesIO(szf.read("Source_Data/Fig2-Fig3/controls/t_vals.csv")), delimiter=",")
                ref_c_s1 = _read_source_curve(szf, "Source_Data/Fig2-Fig3/controls/Controls_t1_S1.csv")
                ref_c_s2 = _read_source_curve(szf, "Source_Data/Fig2-Fig3/controls/Controls_t1_S2.csv")
                ref_p3_s1 = _read_source_curve(szf, "Source_Data/Fig2-Fig3/patients/Patients_t1_S1.csv")
                ref_p3_s2 = _read_source_curve(szf, "Source_Data/Fig2-Fig3/patients/Patients_t1_S2.csv")
                ref_p1_s2 = _read_source_curve(szf, "Source_Data/Fig2-Fig3/patients/Patients_t2_S2.csv")
        return {
            "con_mat": con_mat,
            "controls_t1": ctrl_t1,
            "patients_3mo": pat_3mo,
            "patients_12mo": pat_12mo,
            "paired_patient_ids": paired_ids,
            "ref_t": ref_t,
            "ref_ctrl_s1": ref_c_s1,
            "ref_ctrl_s2": ref_c_s2,
            "ref_pat_3mo_s1": ref_p3_s1,
            "ref_pat_3mo_s2": ref_p3_s2,
            "ref_pat_1yr_s2": ref_p1_s2,
            "is_synthetic": False,
        }
    except Exception as exc:
        warnings.warn(f"Could not download Rocha (2022) dataset ({exc}); using synthetic fallback.")
        return _synthetic_fallback()


def _cluster_s1_s2(adj_bin: np.ndarray, excited_hist: np.ndarray) -> Tuple[float, float]:
    """Mean largest (S1) and second-largest (S2) active connected-component sizes."""
    s1_list = np.zeros(excited_hist.shape[0], dtype=np.float64)
    s2_list = np.zeros(excited_hist.shape[0], dtype=np.float64)
    for t_idx in range(excited_hist.shape[0]):
        active = np.flatnonzero(excited_hist[t_idx])
        if active.size == 0:
            continue
        sub = adj_bin[np.ix_(active, active)]
        _, labels = connected_components(csr_matrix(sub), directed=False)
        sizes = np.sort(np.bincount(labels))[::-1]
        s1_list[t_idx] = float(sizes[0])
        s2_list[t_idx] = float(sizes[1]) if sizes.size > 1 else 0.0
    return float(s1_list.mean()), float(s2_list.mean())


def _run_gh_trial(
    sc_mat: np.ndarray,
    adj_bin: np.ndarray,
    thr: float,
    n_steps: int,
    burn_in: int,
    rng: np.random.Generator,
) -> Tuple[float, float, float, float, np.ndarray]:
    n = sc_mat.shape[0]
    state = rng.integers(-1, 2, size=n, dtype=np.int8)
    hist = np.zeros((n_steps - burn_in, n), dtype=np.int8)
    for step in range(n_steps):
        exc = (state == 1).astype(np.float64)
        input_sum = sc_mat @ exc
        u = rng.random(n)
        next_state = np.zeros(n, dtype=np.int8)
        next_state[(state == 0) & ((u < P_SPONT) | (input_sum > thr))] = 1
        next_state[state == 1] = -1
        next_state[(state == -1) & (u >= P_RECOV)] = -1
        state = next_state
        if step >= burn_in:
            hist[step - burn_in] = (state == 1).astype(np.int8)
    s1, s2 = _cluster_s1_s2(adj_bin, hist)
    pop = hist.mean(axis=1)
    return s1, s2, float(pop.mean()), float(pop.var()), hist


def run_gh_sweep(
    sc_mat: np.ndarray,
    t_vals: np.ndarray,
    *,
    n_steps: int = 800,
    burn_in: int = 200,
    n_trials: int = 4,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Multi-trial 3-state Greenberg-Hastings cellular automaton adapted from ``DYN.f90``.

    Divergences from upstream ``DYN.f90`` (documented explicitly):
    - Line 193: initializes states uniformly in ``{-1, 0, +1}`` rather than all-quiescent/fixed seed.
    - Line 200: uses strict ``input_sum > thr`` instead of ``>= thr`` so ``thr == 0.0`` does not
      excite quiescent nodes with zero active neighbors (note: low-threshold stroke SCs can still
      exhibit a ``T_c = 0.0`` argmax boundary peak on individual subjects).
    """
    rng = np.random.default_rng(seed)
    n = sc_mat.shape[0]
    adj_bin = ((sc_mat + sc_mat.T) > 0.0).astype(np.int8)
    s1_arr = np.zeros(len(t_vals), dtype=np.float64)
    s2_arr = np.zeros(len(t_vals), dtype=np.float64)
    act_mean = np.zeros(len(t_vals), dtype=np.float64)
    act_var = np.zeros(len(t_vals), dtype=np.float64)
    sample_hist = np.zeros((n_steps - burn_in, n), dtype=np.int8)

    for ti, thr in enumerate(t_vals):
        t_s1 = t_s2 = t_am = t_av = 0.0
        for tr_idx in range(n_trials):
            s1, s2, am, av, hist = _run_gh_trial(sc_mat, adj_bin, float(thr), n_steps, burn_in, rng)
            t_s1 += s1
            t_s2 += s2
            t_am += am
            t_av += av
            if tr_idx == 0 and ti == int(len(t_vals) // 3):
                sample_hist = hist
        inv_tr = 1.0 / max(n_trials, 1)
        s1_arr[ti] = t_s1 * inv_tr
        s2_arr[ti] = t_s2 * inv_tr
        act_mean[ti] = t_am * inv_tr
        act_var[ti] = t_av * inv_tr
    return {
        "t_vals": t_vals,
        "S1": s1_arr,
        "S2": s2_arr,
        "act_mean": act_mean,
        "act_var": act_var,
        "tc": float(t_vals[int(np.argmax(s2_arr))]),
        "sample_hist": sample_hist,
    }


def summarize_cohort_gh(
    mats: List[np.ndarray],
    t_vals: np.ndarray,
    *,
    n_steps: int = 400,
    burn_in: int = 120,
    n_trials: int = 2,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Average Greenberg-Hastings S1/S2 curves across a cohort of connectomes."""
    s1_all = np.zeros((len(mats), len(t_vals)), dtype=np.float64)
    s2_all = np.zeros((len(mats), len(t_vals)), dtype=np.float64)
    tc_all = np.zeros(len(mats), dtype=np.float64)
    for idx, mat in enumerate(mats):
        res = run_gh_sweep(mat, t_vals, n_steps=n_steps, burn_in=burn_in, n_trials=n_trials, seed=seed + idx)
        s1_all[idx] = res["S1"]
        s2_all[idx] = res["S2"]
        tc_all[idx] = float(res["tc"])
    s1_mean = s1_all.mean(axis=0)
    s2_mean = s2_all.mean(axis=0)
    nonzero = tc_all > 0.0
    return {
        "S1_mean": s1_mean,
        "S2_mean": s2_mean,
        "S2_std": s2_all.std(axis=0),
        "tc_vals": tc_all,
        "tc_s2_mean": float(t_vals[int(np.argmax(s2_mean))]),
        "tc_interior_mean": float(tc_all[nonzero].mean()) if np.any(nonzero) else float("nan"),
        "n_tc_zero": int(np.sum(~nonzero)),
    }


def scale_sc_by_preserved_degree(sc_mat: np.ndarray, ref_mean_degree: float) -> Tuple[np.ndarray, float]:
    """Rescale a row-stochastic SC by relative binary degree vs. controls.

    Because Rocha et al. (2022) SCs are row-stochastic (rowsum = 1.0000), a
    homogeneous mean-field model sees identical total input drive for every
    patient regardless of lesion extent unless scaled by preserved degree.
    """
    mean_deg = float((sc_mat > 0.0).sum(axis=1).mean())
    ratio = mean_deg / max(float(ref_mean_degree), 1e-12)
    return sc_mat * ratio, ratio


def compute_rww_susceptibility(traces: np.ndarray, sc_mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute global variance (susceptibility), mean S, and symmetrized SC-FC r across G."""
    n_g = traces.shape[0]
    susc = np.zeros(n_g, dtype=np.float64)
    mean_s = np.zeros(n_g, dtype=np.float64)
    sc_fc_r = np.zeros(n_g, dtype=np.float64)
    iu = np.triu_indices(sc_mat.shape[0], k=1)
    # Symmetrize SC to match undirected Pearson FC
    sc_sym = 0.5 * (sc_mat + sc_mat.T)
    sc_vec = sc_sym[iu]
    for i in range(n_g):
        sig = traces[i]  # (n_time, n_roi)
        mean_s[i] = float(sig.mean())
        susc[i] = float(sig.mean(axis=1).var())
        if sig.std() > 1e-8 and sc_vec.std() > 1e-8:
            fc = np.corrcoef(sig.T)
            fc = np.nan_to_num(fc, nan=0.0)
            sc_fc_r[i] = float(np.corrcoef(fc[iu], sc_vec)[0, 1])
    return susc, mean_s, sc_fc_r


def plot_gh_criticality(
    gh_tpl: Dict[str, np.ndarray],
    ctrl_coh: Dict[str, np.ndarray],
    pat_3mo_coh: Dict[str, np.ndarray],
    pat_12mo_coh: Dict[str, np.ndarray],
    ref_data: Dict[str, object],
) -> plt.Figure:
    """Plot Greenberg-Hastings phase transition, Source_Data comparison, and stroke shift."""
    fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.2), constrained_layout=True)

    t = gh_tpl["t_vals"]
    axes[0].plot(t, gh_tpl["S1"], color="#1a202c", lw=2.0, label="S1 (sim, template)")
    ax_r = axes[0].twinx()
    ax_r.plot(t, gh_tpl["S2"], color="#c53030", lw=2.0, label="S2 (sim, template)")
    if np.any(ref_data["ref_ctrl_s2"] > 0):
        ax_r.plot(ref_data["ref_t"], ref_data["ref_ctrl_s2"], color="#c53030", ls=":", lw=1.6, label="S2 (published ctrl)")
    axes[0].axvline(gh_tpl["tc"], color="#718096", ls="--", lw=1.2)
    axes[0].set_title(rf"Single Template GH (800 steps, 4 trials; $T_c$ = {gh_tpl['tc']:.3f})")
    axes[0].set_xlabel("Activation threshold T")
    axes[0].set_ylabel("Largest cluster S1")
    ax_r.set_ylabel("2nd-largest cluster S2", color="#c53030")
    h1, l1 = axes[0].get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    axes[0].legend(h1 + h2, l1 + l2, loc="lower left", fontsize=7.5, framealpha=0.9)

    n_pat = len(pat_3mo_coh["tc_vals"])
    axes[1].plot(t, ctrl_coh["S2_mean"], color="#2b6cb0", lw=2.0, label="Controls t1 (con_3)")
    axes[1].plot(t, pat_3mo_coh["S2_mean"], color="#c53030", lw=2.0, ls="--", label="Stroke 3 mo (pat_3)")
    axes[1].plot(t, pat_12mo_coh["S2_mean"], color="#38a169", lw=2.0, ls="-.", label="Stroke 1 yr (pat_1)")
    axes[1].set_title(f"Paired Cohort S2 (n={n_pat}, 400 steps vs N=24/2000)")
    axes[1].set_xlabel("Activation threshold T")
    axes[1].set_ylabel("Mean S2 cluster size")
    axes[1].legend(fontsize=8)

    if np.any(ref_data["ref_ctrl_s2"] > 0):
        rt = ref_data["ref_t"]
        axes[2].plot(rt, ref_data["ref_ctrl_s2"], color="#2b6cb0", lw=2.0, label="Controls t1 (N=24)")
        axes[2].plot(rt, ref_data["ref_pat_3mo_s2"], color="#c53030", lw=2.0, ls="--", label="Stroke 3 mo (N=54)")
        axes[2].plot(rt, ref_data["ref_pat_1yr_s2"], color="#38a169", lw=2.0, ls="-.", label="Stroke 1 yr (N=59)")
        axes[2].legend(fontsize=8)
    axes[2].set_title("Published Source_Data (Fig. 2–3) Reference")
    axes[2].set_xlabel("Activation threshold T")
    axes[2].set_ylabel("Mean S2 cluster size")

    fig.suptitle(
        "Rocha et al. (2022) — Greenberg–Hastings Criticality (Template 800 / Cohort 400 steps vs. Published N=24, 2000 steps)",
        fontsize=11.5,
        fontweight="bold",
    )
    return fig


def plot_tvb_rww_comparison(
    g_vals: np.ndarray,
    rww_ctrl: Dict[str, np.ndarray],
    rww_pat_3mo: Dict[str, np.ndarray],
    rww_pat_12mo: Dict[str, np.ndarray],
    paired_id: str = "",
) -> plt.Figure:
    """Plot continuous TVB ReducedWongWang susceptibility and SC-FC across stroke states."""
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 3.9), constrained_layout=True)

    pid_tag = f" #{paired_id}" if paired_id else ""
    for label, res, col, ls in (
        ("Control (con_3)", rww_ctrl, "#2b6cb0", "-"),
        (f"Stroke 3 mo (pat_3{pid_tag})", rww_pat_3mo, "#c53030", "--"),
        (f"Stroke 1 yr (pat_1{pid_tag})", rww_pat_12mo, "#38a169", "-."),
    ):
        axes[0].plot(g_vals, res["mean_s"], color=col, ls=ls, lw=2.0, label=label)
        axes[1].plot(g_vals, res["susc"], color=col, ls=ls, lw=2.0, label=label)
        axes[2].plot(g_vals, res["sc_fc"], color=col, ls=ls, lw=2.0, label=label)

    axes[0].set_title("Mean Synaptic Gating ⟨S⟩ (degree-scaled)")
    axes[0].set_xlabel("Global coupling G")
    axes[0].set_ylabel("⟨S⟩")
    axes[0].legend(fontsize=8)

    axes[1].set_title("Susceptibility Var(⟨S⟩(t))")
    axes[1].set_xlabel("Global coupling G")
    axes[1].set_ylabel("Variance")

    axes[2].set_title("Symmetrized SC–FC Correlation")
    axes[2].set_xlabel("Global coupling G")
    axes[2].set_ylabel("Pearson r")

    fig.suptitle(
        "TVB Continuous Counterpart — Degree-Scaled ReducedWongWang Criticality Shift",
        fontsize=12,
        fontweight="bold",
    )
    return fig

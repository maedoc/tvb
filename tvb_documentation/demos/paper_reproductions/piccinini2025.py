# -*- coding: utf-8 -*-
#
# TheVirtualBrain-Scientific Package. This package holds all simulators, and
# analysers necessary to run brain-simulations.
#
# (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
# GPL-3.0-or-later
#
"""Helpers for reproducing Piccinini et al. (2025), Commun. Biol. 8:409.

Paper: *Transient destabilization of whole brain dynamics induced by N,N-Dimethyltryptamine (DMT).*
DOI: ``10.1038/s42003-025-07576-0`` (CC-BY 4.0).
Upstream data/code: ``https://github.com/juanpiccinini/DMT-whole-brain`` (no repo LICENSE file).
"""

from __future__ import annotations

import csv
import io
import warnings
import zipfile
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, filtfilt
from scipy.stats import pearsonr
from tvb.analyzers.fcd import compute_fc, compute_sw_fcd, fcd_ks_distance
from tvb.simulator import models

from .data_utils import cache_dir, ensure_file

PICCININI_ZIP_URL = "https://github.com/juanpiccinini/DMT-whole-brain/archive/refs/heads/main.zip"
PICCININI_ROOT = "DMT-whole-brain-main"
RSN_NAMES = ("Vis", "ES", "Aud", "SM", "DM", "EC")


def _from_aal_to_deco(arr: np.ndarray) -> np.ndarray:
    """Reorder AAL-90 cerebral vector into Deco hemisphere order (matches upstream repo)."""
    out = np.zeros(90, dtype=np.float64)
    out[0:45] = arr[0:90:2]
    out[-1:44:-1] = arr[1:90:2]
    return out


def _read_csv_vector(raw: bytes) -> np.ndarray:
    text = raw.decode("utf-8", "replace").strip()
    return np.fromstring(text.replace("\n", ","), sep=",", dtype=np.float64)


def _norm_01(arr: np.ndarray) -> np.ndarray:
    lo, hi = float(np.nanmin(arr)), float(np.nanmax(arr))
    return (arr - lo) / max(hi - lo, 1e-12)


def _parse_delta_peak_csv(raw: bytes, f_ext_target: float = 0.01) -> Dict[str, object]:
    """Aggregate bundled ``df_susceptibility_delta_peak.csv`` by RSN at ``F_ext == f_ext_target``."""
    sums: Dict[str, List[float]] = {}
    rec_map: Dict[str, float] = {}
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8", "replace")))
    for row in reader:
        if abs(float(row.get("F_ext", -1.0)) - f_ext_target) > 1e-6:
            continue
        net = str(row.get("net_name", "")).strip()
        if not net:
            continue
        sums.setdefault(net, []).append(float(row["max_value"]))
        rec_map[net] = float(row["5HT2a Density"])
    names = sorted(sums.keys())
    means = np.array([float(np.mean(sums[k])) for k in names], dtype=np.float64)
    receptors = np.array([rec_map[k] for k in names], dtype=np.float64)
    return {"net_names": names, "delta_peak_mean": means, "receptor_5ht2a": receptors}


def _make_synthetic_piccinini2025() -> Dict[str, object]:
    """Deterministic synthetic fallback mirroring AAL-90 SC, empirical FC/FCD, and 5-HT2A maps."""
    rng = np.random.default_rng(42)
    n = 90
    raw = rng.uniform(0.0, 1.0, size=(n, n))
    sc = 0.5 * (raw + raw.T) * (rng.random((n, n)) < 0.35)
    np.fill_diagonal(sc, 0.0)
    sc = 0.2 * sc / np.maximum(sc.max(), 1e-12)
    omega = rng.uniform(0.19, 0.35, size=n)
    fc_base = np.clip(0.5 * (sc / max(sc.max(), 1e-12)) + 0.1 * rng.standard_normal((n, n)), -0.4, 0.9)
    fc_base = 0.5 * (fc_base + fc_base.T)
    np.fill_diagonal(fc_base, 1.0)
    fcd_v = np.clip(rng.normal(0.5, 0.15, size=500), 0.05, 0.98)
    r_base = _norm_01(np.sin(np.linspace(0.0, 3.0 * np.pi, n)) + 1.2)
    return {
        "source": "synthetic_fallback",
        "sc": sc,
        "omega_rad_s": omega,
        "fc_dmt": fc_base,
        "fc_pcb": fc_base,
        "fcd_dmt_vec": fcd_v,
        "fcd_pcb_vec": np.clip(fcd_v + 0.05, 0.05, 0.98),
        "sync_dmt": 0.236,
        "sync_pcb": 0.206,
        "meta_dmt": 0.128,
        "meta_pcb": 0.116,
        "pet_beliveau": r_base,
        "pet_savli": np.clip(r_base + 0.05 * rng.standard_normal(n), 0.0, 1.0),
        "pet_talbot": np.clip(r_base + 0.08 * rng.standard_normal(n), 0.0, 1.0),
        "rsn_member": np.eye(n, 6, dtype=np.uint8),
        "emp_delta_peak": {"net_names": list(RSN_NAMES), "delta_peak_mean": np.linspace(1.0, 2.0, 6), "receptor_5ht2a": np.linspace(0.2, 0.8, 6)},
    }


def load_piccinini2025_dataset() -> Dict[str, object]:
    """Download/cache ``juanpiccinini/DMT-whole-brain`` AAL-90 SC, observables, and 3 PET maps."""
    try:
        zpath = cache_dir("piccinini2025") / "DMT-whole-brain-main.zip"
        ensure_file(PICCININI_ZIP_URL, zpath)
        with zipfile.ZipFile(zpath) as zf:
            sc_mat = loadmat(io.BytesIO(zf.read(f"{PICCININI_ROOT}/SC_data.mat")))
            emp = loadmat(io.BytesIO(zf.read(f"{PICCININI_ROOT}/empirical_observables_DMT_experiment.mat")))
            mem = loadmat(io.BytesIO(zf.read(f"{PICCININI_ROOT}/membership_rsn.mat")))
            pet_bel = _from_aal_to_deco(_read_csv_vector(zf.read(f"{PICCININI_ROOT}/5HT2a_cimbi_hc29_beliveau.csv"))[:90])
            pet_sav = _from_aal_to_deco(_read_csv_vector(zf.read(f"{PICCININI_ROOT}/5HT2a_alt_hc19_savli.csv"))[:90])
            pet_tal = _from_aal_to_deco(_read_csv_vector(zf.read(f"{PICCININI_ROOT}/5HT2a_mdl_hc3_talbot.csv"))[:90])
            emp_peak = _parse_delta_peak_csv(zf.read(f"{PICCININI_ROOT}/df_susceptibility_delta_peak.csv"))
        sc = np.asarray(sc_mat["SC"], dtype=np.float64)
        np.fill_diagonal(sc, 0.0)
        omega = 0.5 * (np.asarray(emp["freq_DMT"], dtype=np.float64).ravel() + np.asarray(emp["freq_PCB"], dtype=np.float64).ravel())
        return {
            "source": "github:juanpiccinini/DMT-whole-brain",
            "sc": sc,
            "omega_rad_s": omega,
            "fc_dmt": np.asarray(emp["FC_DMT"], dtype=np.float64),
            "fc_pcb": np.asarray(emp["FC_PCB"], dtype=np.float64),
            "fcd_dmt_vec": np.asarray(emp["FCD_hist_DMT"], dtype=np.float64).ravel(),
            "fcd_pcb_vec": np.asarray(emp["FCD_hist_PCB"], dtype=np.float64).ravel(),
            "sync_dmt": float(np.asarray(emp["Synchronization_DMT"]).ravel()[0]),
            "sync_pcb": float(np.asarray(emp["Synchronization_PCB"]).ravel()[0]),
            "meta_dmt": float(np.asarray(emp["Metastability_DMT"]).ravel()[0]),
            "meta_pcb": float(np.asarray(emp["Metastability_PCB"]).ravel()[0]),
            "pet_beliveau": _norm_01(pet_bel),
            "pet_savli": _norm_01(pet_sav),
            "pet_talbot": _norm_01(pet_tal),
            "rsn_member": np.asarray(mem["rsn_member"], dtype=np.uint8),
            "emp_delta_peak": emp_peak,
        }
    except Exception as exc:  # pragma: no cover - network fallback
        warnings.warn(f"Falling back to synthetic piccinini2025 dataset: {exc}", RuntimeWarning)
        return _make_synthetic_piccinini2025()


def pk_bolus_envelope(t_s: np.ndarray, t_onset_s: float, beta_s: float) -> np.ndarray:
    """Normalized gamma-bolus envelope ``(t_rel/beta) * exp(1 - t_rel/beta)`` peaking at 1."""
    t_rel = np.maximum(np.asarray(t_s, dtype=np.float64) - t_onset_s, 0.0)
    return (t_rel / max(beta_s, 1e-6)) * np.exp(1.0 - t_rel / max(beta_s, 1e-6))


def build_dmt_hopf_pk_model(
    omega_rad_s: np.ndarray,
    r_5ht2a: np.ndarray,
    a_0: float = 0.07,
    delta_a: float = 0.25,
    beta_s: float = 284.0,
    t_onset_s: float = 120.0,
    f_amp: float = 0.0,
    f_stim_hz: float = 0.05,
    stim_w: np.ndarray | None = None,
):
    """Build time-varying pharmacokinetic Hopf model via ``ExprModel.from_equations``."""
    n = len(omega_rad_s)
    sw = np.ones(n, dtype=np.float64) if stim_w is None else np.asarray(stim_w, dtype=np.float64)
    cls = models.ExprModel.from_equations(
        name="DmtHopfPK",
        state_vars=("x", "y", "tau_s"),
        params={
            "a_0": float(a_0),
            "delta_a": float(delta_a),
            "beta_s": float(beta_s),
            "t_onset_s": float(t_onset_s),
            "omega": np.asarray(omega_rad_s, dtype=np.float64).reshape(-1, 1),
            "r_5ht2a": np.asarray(r_5ht2a, dtype=np.float64).reshape(-1, 1),
            "f_amp": float(f_amp),
            "f_stim_hz": float(f_stim_hz),
            "stim_w": sw.reshape(-1, 1),
        },
        intermediates=[
            ("t_rel", "max(tau_s - t_onset_s, 0.0)"),
            ("u_pk", "t_rel / beta_s"),
            ("pk_env", "u_pk * exp(1.0 - u_pk)"),
            ("a_eff", "(a_0 - delta_a * r_5ht2a * pk_env) * 0.001"),
            ("w_ms", "omega * 0.001"),
            ("r2", "x * x + y * y"),
            ("f_ext", "f_amp * cos(6.283185307179586 * f_stim_hz * tau_s) * stim_w * 0.001"),
        ],
        equations={
            "x": "a_eff * x - w_ms * y - r2 * x * 0.001 + c_x + f_ext",
            "y": "a_eff * y + w_ms * x - r2 * y * 0.001 + c_y",
            "tau_s": "0.001",
        },
        coupling_terms=("c_x", "c_y"),
        cvar=[0, 1],
        ranges={"x": (-1.5, 1.5), "y": (-1.5, 1.5), "tau_s": (0.0, 2000.0)},
        boundaries={"x": (-3.0, 3.0), "y": (-3.0, 3.0)},
        voi=("x", "y", "tau_s"),
        auto_hash_name=True,
        default_compensated_f32=False,
        doc="Piccinini et al. (2025) time-varying pharmacokinetic supercritical Hopf model.",
    )
    return cls()


def score_static_sweep(
    traces: np.ndarray,
    g_grid: np.ndarray,
    a_grid: np.ndarray,
    fc_emp: np.ndarray,
    fcd_emp_vec: np.ndarray,
    *,
    tr_s: float = 2.0,
    band: Tuple[float, float] = (0.01, 0.08),
) -> Dict[str, np.ndarray]:
    """Score static ``(G, a)`` ``SupHopf`` sweep by bandpass-filtered FC r and FCD KS distance.

    Applies a 2nd-order zero-phase Butterworth bandpass ``band`` (matching upstream
    ``template_sim.py`` ``filter_band=(0.01, 0.08)``) at ``fs = 1 / tr_s`` before computing
    static FC, and passes ``tr_s`` and ``band`` to ``compute_sw_fcd``.
    """
    n_g, n_a = len(g_grid), len(a_grid)
    n_nodes = fc_emp.shape[0]
    iu = np.triu_indices(n_nodes, k=1)
    nyq = 0.5 / float(tr_s)
    b, a_filt = butter(2, [band[0] / nyq, band[1] / nyq], btype="band")
    fc_r = np.zeros((n_g, n_a), dtype=np.float64)
    fcd_ks = np.zeros((n_g, n_a), dtype=np.float64)
    for idx in range(n_g * n_a):
        ig, ia = divmod(idx, n_a)
        x_2d = np.asarray(traces[idx, :, 0, :, 0], dtype=np.float64)
        x_det = x_2d - np.mean(x_2d, axis=0, keepdims=True)
        x_filt = filtfilt(b, a_filt, x_det, axis=0) if x_det.shape[0] >= 18 else x_det
        fc_sim = compute_fc(x_filt)
        fc_r[ig, ia] = float(pearsonr(fc_sim[iu], fc_emp[iu]).statistic)
        _, fcd_v = compute_sw_fcd(x_2d, window_size=30, window_step=4, tr_s=tr_s, band=band)
        fcd_ks[ig, ia] = float(fcd_ks_distance(fcd_v, fcd_emp_vec)) if fcd_v.size else np.nan
    return {"fc_r": fc_r, "fcd_ks": fcd_ks}


def compute_windowed_susceptibility(
    x_pert: np.ndarray,
    x_base: np.ndarray,
    t_s: np.ndarray,
    win_s: float = 120.0,
    step_s: float = 30.0,
    normalize_by_baseline: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute time-resolved regional reactivity ``chi_i(t)``.

    When ``normalize_by_baseline=True`` (default), returns the amplitude-normalized
    relative susceptibility ``RMS(x_pert - x_base) / RMS(x_base)``. Because lowering
    the supercritical Hopf bifurcation parameter ``a(t)`` shrinks the limit-cycle
    radius ``sqrt(a)``, unnormalized ``RMS(x_pert - x_base)`` is mechanically smaller
    in DMT than PCB (yielding negative ``Delta chi_max`` across all 90 regions),
    whereas normalizing by ``RMS(x_base)`` isolates relative destabilization.
    """
    diff = x_pert - x_base
    centers: List[float] = []
    chi_rows: List[np.ndarray] = []
    t_cur = float(t_s[0]) + 0.5 * win_s
    t_end = float(t_s[-1]) - 0.5 * win_s
    while t_cur <= t_end:
        mask = (t_s >= t_cur - 0.5 * win_s) & (t_s < t_cur + 0.5 * win_s)
        if np.any(mask):
            centers.append(t_cur)
            rms_diff = np.sqrt(np.mean(diff[mask] ** 2, axis=0))
            if normalize_by_baseline:
                rms_base = np.sqrt(np.mean(x_base[mask] ** 2, axis=0))
                chi_rows.append(rms_diff / np.maximum(rms_base, 1e-6))
            else:
                chi_rows.append(rms_diff)
        t_cur += step_s
    return np.array(centers, dtype=np.float64), np.vstack(chi_rows)


def correlate_with_pet_maps(
    delta_chi_peak: np.ndarray,
    data: Dict[str, object],
) -> Dict[str, Tuple[float, float]]:
    """Correlate peak regional differential reactivity against all 3 5-HT2A PET maps."""
    out: Dict[str, Tuple[float, float]] = {}
    for label, key in (
        ("Beliveau (CIMBI-36)", "pet_beliveau"),
        ("Savli (altanserin)", "pet_savli"),
        ("Talbot (MDL100907)", "pet_talbot"),
    ):
        res = pearsonr(delta_chi_peak, np.asarray(data[key], dtype=np.float64))
        out[label] = (float(res.statistic), float(res.pvalue))
    return out


def plot_static_calibration(
    g_grid: np.ndarray,
    a_grid: np.ndarray,
    scores: Dict[str, np.ndarray],
    data: Dict[str, object],
) -> plt.Figure:
    """Plot Fig. 2 static ``(G, a)`` FC/FCD fit maps and empirical DMT vs. PCB FCD."""
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))
    im0 = axes[0].imshow(scores["fc_r"], origin="lower", aspect="auto", cmap="viridis")
    axes[0].set_xticks(range(len(a_grid)))
    axes[0].set_xticklabels([f"{a:.2f}" for a in a_grid])
    axes[0].set_yticks(range(len(g_grid)))
    axes[0].set_yticklabels([f"{g:.2f}" for g in g_grid])
    axes[0].set_xlabel("Bifurcation a")
    axes[0].set_ylabel("Coupling G")
    axes[0].set_title("Static SupHopf FC Correlation (r)")
    plt.colorbar(im0, ax=axes[0], fraction=0.046)

    im1 = axes[1].imshow(scores["fcd_ks"], origin="lower", aspect="auto", cmap="magma_r")
    axes[1].set_xticks(range(len(a_grid)))
    axes[1].set_xticklabels([f"{a:.2f}" for a in a_grid])
    axes[1].set_yticks(range(len(g_grid)))
    axes[1].set_yticklabels([f"{g:.2f}" for g in g_grid])
    axes[1].set_xlabel("Bifurcation a")
    axes[1].set_ylabel("Coupling G")
    axes[1].set_title("FCD KS Distance vs. Empirical DMT")
    plt.colorbar(im1, ax=axes[1], fraction=0.046)

    axes[2].hist(data["fcd_pcb_vec"], bins=30, density=True, alpha=0.55, label="Emp. PCB", color="steelblue")
    axes[2].hist(data["fcd_dmt_vec"], bins=30, density=True, alpha=0.55, label="Emp. DMT", color="crimson")
    axes[2].set_xlabel("FCD correlation value")
    axes[2].set_ylabel("Density")
    axes[2].set_title("Empirical FCD Distributions (AAL-90)")
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_transient_destabilization(
    t_s: np.ndarray,
    a_dmt: np.ndarray,
    a_pcb: np.ndarray,
    t_win: np.ndarray,
    chi_dmt: np.ndarray,
    chi_pcb: np.ndarray,
    delta_peak: np.ndarray,
    pet_corrs: Dict[str, Tuple[float, float]],
    data: Dict[str, object],
    *,
    bolus_start_s: float = 420.0,
    bolus_end_s: float = 1080.0,
    f_stim_hz: float = 0.04,
    a_0: float = 0.07,
    chi_null: np.ndarray | None = None,
    n_seeds: int = 6,
) -> plt.Figure:
    """Plot Figs. 3–5: PK trajectories, envelope reactivity ``chi(t)``, and 5-HT2A alignment."""
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 7.8))
    axes[0, 0].plot(t_s, a_dmt, lw=2.0, color="crimson", label="DMT mean a(t) (Δa=0.0223, β=284 s)")
    axes[0, 0].plot(t_s, a_pcb, lw=2.0, color="steelblue", ls="--", label="PCB mean a(t) (Δa=0.0068, β=588 s)")
    axes[0, 0].axhline(0.0, color="0.35", lw=0.9, ls=":")
    axes[0, 0].set_xlabel("Time (s)")
    axes[0, 0].set_ylabel("Mean bifurcation a(t) (5-HT2A weighted)")
    axes[0, 0].set_title(f"PK Bifurcation Trajectory (Fig. 3, supercritical a₀={a_0:+.2f})")
    axes[0, 0].legend(fontsize=8)

    axes[0, 1].plot(t_win, chi_dmt.mean(axis=1), "o-", lw=1.8, color="crimson", label="DMT χ_env,rel(t)")
    axes[0, 1].plot(t_win, chi_pcb.mean(axis=1), "s--", lw=1.8, color="steelblue", label="PCB χ_env,rel(t)")
    if chi_null is not None:
        axes[0, 1].plot(t_win, chi_null.mean(axis=1), ":", lw=1.5, color="0.4", label="No-drug null (Δa=0)")
    axes[0, 1].axvspan(bolus_start_s, bolus_end_s, color="gold", alpha=0.14, label="Full post-onset bolus")
    axes[0, 1].set_xlabel("Window Center (s)")
    axes[0, 1].set_ylabel("Relative envelope reactivity RMS(Δr)/RMS(r₀)")
    axes[0, 1].set_title(f"Envelope Reactivity ({n_seeds}-seed, a₀={a_0:+.2f}, F_ext=0.01, f={f_stim_hz:.2f} Hz)")
    axes[0, 1].legend(fontsize=7.6)

    pet_bel = np.asarray(data["pet_beliveau"], dtype=np.float64)
    r_bel, p_bel = pet_corrs["Beliveau (CIMBI-36)"]
    axes[1, 0].scatter(pet_bel, delta_peak, s=26, color="darkorchid", alpha=0.8)
    m, b = np.polyfit(pet_bel, delta_peak, 1)
    xs = np.linspace(0.0, 1.0, 50)
    axes[1, 0].plot(xs, m * xs + b, "k--", lw=1.3)
    axes[1, 0].axhline(0.0, color="0.5", lw=0.8, ls=":")
    axes[1, 0].set_xlabel("5-HT2A PET density (Beliveau, norm.)")
    axes[1, 0].set_ylabel(r"Peak $\Delta\chi_{\mathrm{env,rel}}$ (DMT − PCB)")
    axes[1, 0].set_title(rf"Simulated $\Delta\chi_{{\mathrm{{env,rel}},\max}}$ vs. 5-HT2A (r={r_bel:+.3f}, p={p_bel:.2e})")

    emp_pk = data["emp_delta_peak"]
    axes[1, 1].scatter(emp_pk["receptor_5ht2a"], emp_pk["delta_peak_mean"], s=55, color="teal")
    for name, xv, yv in zip(emp_pk["net_names"], emp_pk["receptor_5ht2a"], emp_pk["delta_peak_mean"]):
        axes[1, 1].annotate(name, (xv, yv), xytext=(4, 4), textcoords="offset points", fontsize=8)
    axes[1, 1].set_xlabel("Bundled RSN 5-HT2A Density")
    axes[1, 1].set_ylabel("Paper Empirical Mean Peak Value")
    axes[1, 1].set_title("Bundled CSV: RSN Peak vs. 5-HT2A (F_ext=0.01, Fig. 5)")
    fig.tight_layout()
    return fig

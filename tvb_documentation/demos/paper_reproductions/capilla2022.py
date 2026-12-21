# -*- coding: utf-8 -*-
#
# TheVirtualBrain-Scientific Package. This package holds all simulators, and
# analysers necessary to run brain-simulations. You can use it stand alone or
# in conjunction with TheVirtualBrain-Framework Package.
#
# (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
# GPL-3.0-or-later
#
"""Pure-Python NIfTI-1 atlas loader, MEG helpers, and plotting for Capilla et al. (2022).

Paper: Capilla, A., Arana, L., García-Huéscar, M., Melcón, M., Groß, J., & Campo, P. (2022).
The natural frequencies of the resting human brain: An MEG-based atlas. *NeuroImage*, 258, 119373.
DOI: 10.1016/j.neuroimage.2022.119373 (Paper CC-BY-NC-ND 4.0 — NO manuscript figures copied;
GitHub data/code MIT licensed: https://github.com/necog-UAM/OMEGA-NaturalFrequencies).
"""

from __future__ import annotations

import gzip
import pathlib
import struct
import warnings
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from scipy.stats import pearsonr, spearmanr
from tvb.analyzers import spectral

from . import data_utils

CAPILLA_BASE = (
    "https://raw.githubusercontent.com/necog-UAM/OMEGA-NaturalFrequencies/"
    "main/Suppl%20File1_NaturalFreq"
)
CAPILLA_FILES = {
    "NaturalFreq.nii": f"{CAPILLA_BASE}/NaturalFreq.nii",
    "NaturalFreq_Low95CI.nii": f"{CAPILLA_BASE}/NaturalFreq_Low95%25CI.nii",
    "NaturalFreq_High95CI.nii": f"{CAPILLA_BASE}/NaturalFreq_High95%25CI.nii",
    "voxels_inside_10mm.nii": f"{CAPILLA_BASE}/voxels_inside_10mm.nii",
    "aal_voxel_label_10mm.mat": f"{CAPILLA_BASE}/aal_voxel_label_10mm.mat",
}
_NIFTI_DTYPES = {
    2: np.uint8,
    4: np.int16,
    8: np.int32,
    16: np.float32,
    64: np.float64,
}


def read_nifti1_volume(path: pathlib.Path) -> Tuple[np.ndarray, np.ndarray]:
    """Read an uncompressed or gzipped NIfTI-1 file using pure Python ``struct`` (no nibabel)."""
    raw = path.read_bytes()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    dims = struct.unpack_from("<8h", raw, 40)
    datatype = struct.unpack_from("<h", raw, 70)[0]
    vox_offset = int(struct.unpack_from("<f", raw, 108)[0])
    scl_slope, scl_inter = struct.unpack_from("<ff", raw, 112)
    dtype = _NIFTI_DTYPES.get(datatype, np.float32)
    shape = tuple(int(d) for d in dims[1 : 1 + max(1, dims[0])])
    arr = np.frombuffer(raw, dtype=dtype, offset=vox_offset).astype(np.float64)
    n_vox = int(np.prod(shape))
    vol = np.squeeze(arr[:n_vox].reshape(shape, order="F"))
    if scl_slope != 0.0 and np.isfinite(scl_slope):
        vol = vol * scl_slope + scl_inter
    sx = struct.unpack_from("<4f", raw, 280)
    sy = struct.unpack_from("<4f", raw, 296)
    sz = struct.unpack_from("<4f", raw, 312)
    affine = np.array([sx, sy, sz, (0.0, 0.0, 0.0, 1.0)], dtype=np.float64)
    return vol, affine


def _positive_median(vals: np.ndarray, default: float = np.nan) -> float:
    good = vals[np.isfinite(vals) & (vals > 0.0)]
    return float(np.median(good)) if good.size > 0 else default


def _aggregate_aal_rois(
    nf: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    mask_10mm: np.ndarray,
    affine: np.ndarray,
    aal_mat: Dict[str, object],
) -> Dict[str, object]:
    vox_aal = np.asarray(aal_mat["voxel_inside_aal"], dtype=np.int64)
    lab_r = np.asarray(aal_mat["label_inside_aal_reduc"], dtype=np.int64)
    labels = [str(s) for s in np.asarray(aal_mat["aal_label_reduc"]).ravel()]
    names, medians, lows, highs, centroids = [], [], [], [], []
    for roi_i, name in enumerate(labels, start=1):
        vox_ids = vox_aal[lab_r == roi_i]
        m = np.isin(mask_10mm, vox_ids)
        med = _positive_median(nf[m])
        if not np.isfinite(med):
            continue
        ijk = np.argwhere(m)
        mni = (affine[:3, :3] @ ijk.T + affine[:3, 3:4]).T
        names.append(name)
        medians.append(med)
        lows.append(_positive_median(lo[m], default=med))
        highs.append(_positive_median(hi[m], default=med))
        centroids.append(mni.mean(axis=0))
    return {
        "roi_names": names,
        "roi_freq_hz": np.asarray(medians, dtype=np.float64),
        "roi_low_ci": np.asarray(lows, dtype=np.float64),
        "roi_high_ci": np.asarray(highs, dtype=np.float64),
        "roi_mni": np.asarray(centroids, dtype=np.float64),
    }


def _synthetic_capilla2022_dataset(seed: int = 42) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    n_roi = 40
    mni_y = np.linspace(-82.0, 54.0, n_roi)
    mni = np.column_stack([rng.uniform(-42.0, 42.0, n_roi), mni_y, rng.uniform(0.0, 52.0, n_roi)])
    # Occipital alpha (~10.5 Hz) -> central beta (~20 Hz) -> frontal theta/beta mix
    freqs = np.where(
        mni_y < -45.0,
        rng.normal(10.8, 0.8, n_roi),
        np.where(mni_y < 15.0, rng.normal(19.5, 3.0, n_roi), rng.choice([5.2, 22.8], n_roi)),
    )
    freqs = np.clip(freqs, 2.5, 27.0)
    names = [f"AAL_ROI_{i + 1:02d}" for i in range(n_roi)]
    vox_mni = np.repeat(mni, 25, axis=0) + rng.normal(0.0, 4.0, size=(n_roi * 25, 3))
    vox_freq = np.repeat(freqs, 25) + rng.normal(0.0, 0.8, size=n_roi * 25)
    return {
        "roi_names": names,
        "roi_freq_hz": freqs,
        "roi_low_ci": np.maximum(freqs - 1.5, 1.5),
        "roi_high_ci": freqs + 1.5,
        "roi_mni": mni,
        "vox_mni": vox_mni,
        "vox_freq_hz": np.clip(vox_freq, 2.0, 28.0),
        "is_synthetic": True,
    }


def load_capilla2022_dataset(seed: int = 42) -> Dict[str, object]:
    """Load OMEGA MEG natural-frequency NIfTI atlas and AAL 10 mm labels."""
    cdir = data_utils.cache_dir("capilla2022")
    try:
        paths = {fn: data_utils.ensure_file(url, cdir / fn) for fn, url in CAPILLA_FILES.items()}
        nf, aff = read_nifti1_volume(paths["NaturalFreq.nii"])
        lo, _ = read_nifti1_volume(paths["NaturalFreq_Low95CI.nii"])
        hi, _ = read_nifti1_volume(paths["NaturalFreq_High95CI.nii"])
        mk, _ = read_nifti1_volume(paths["voxels_inside_10mm.nii"])
        aal = loadmat(paths["aal_voxel_label_10mm.mat"], squeeze_me=True, struct_as_record=False)
        rois = _aggregate_aal_rois(nf, lo, hi, mk, aff, aal)
        valid = np.isfinite(nf) & (nf > 0.0)
        ijk_all = np.argwhere(valid)[::40]
        vox_mni = (aff[:3, :3] @ ijk_all.T + aff[:3, 3:4]).T
        vox_f = nf[ijk_all[:, 0], ijk_all[:, 1], ijk_all[:, 2]]
        return {**rois, "vox_mni": vox_mni, "vox_freq_hz": vox_f, "is_synthetic": False}
    except Exception as exc:
        warnings.warn(
            f"Could not fetch Capilla et al. (2022) atlas ({exc}); using synthetic fallback.",
            RuntimeWarning,
            stacklevel=2,
        )
        return _synthetic_capilla2022_dataset(seed=seed)


def map_atlas_to_connectome(
    conn_centres: np.ndarray,
    roi_mni: np.ndarray,
    roi_freq_hz: np.ndarray,
) -> np.ndarray:
    """Assign each TVB connectome region the median empirical frequency of its nearest AAL ROI.

    TVB ``connectivity_76.zip`` uses ``(PA, RL, IS)`` axes whereas MNI uses ``(LR, PA, IS)``;
    rotate connectome centres via ``(-y_tvb, x_tvb, z_tvb)`` before matching.
    """
    c_mni = np.column_stack([-conn_centres[:, 1], conn_centres[:, 0], conn_centres[:, 2]])
    dists = np.linalg.norm(c_mni[:, None, :] - roi_mni[None, :, :], axis=-1)
    nn_idx = np.argmin(dists, axis=1)
    return np.asarray(roi_freq_hz[nn_idx], dtype=np.float64)


def build_meg_helmet_gain(
    conn_centres: np.ndarray,
    n_sensors: int = 48,
    radius_scale: float = 1.45,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build a synthetic upper spherical-cap sensor array and unipolar ``1/r^2`` smoother."""
    center = conn_centres.mean(axis=0)
    span = float(np.max(np.linalg.norm(conn_centres - center, axis=1)))
    r_helm = span * radius_scale
    idx = np.arange(n_sensors, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 0.88 * idx / n_sensors)  # upper spherical cap
    theta = np.pi * (1.0 + np.sqrt(5.0)) * idx
    sx = r_helm * np.sin(phi) * np.cos(theta)
    sy = r_helm * np.sin(phi) * np.sin(theta)
    sz = r_helm * np.cos(phi)
    sensors = center[None, :] + np.column_stack([sx, sy, sz])
    disp = sensors[:, None, :] - conn_centres[None, :, :]
    dist = np.maximum(np.linalg.norm(disp, axis=-1), 10.0)
    # Scalar unipolar 1/r^2 spatial smoother (not a signed dipolar tangential MEG leadfield)
    gain = 1.0 / (dist ** 2)
    gain = gain / np.maximum(gain.sum(axis=1, keepdims=True), 1e-12)
    return gain, sensors


def extract_peak_frequencies(
    ts_t_n: np.ndarray,
    fs_hz: float,
    band: Tuple[float, float] = (1.5, 30.0),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Welch PSD and peak natural frequency per region/sensor."""
    x = np.asarray(ts_t_n, dtype=np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    nperseg = min(512, x.shape[0])
    freqs, psd = spectral.compute_welch_psd(x, fs=fs_hz, nperseg=nperseg, axis=0)
    peaks = np.array(
        [float(spectral.compute_peak_frequency(freqs, psd[:, i], band=band)) for i in range(x.shape[1])],
        dtype=np.float64,
    )
    return freqs, psd, peaks


def plot_empirical_atlas(ds: Dict[str, object], is_synthetic: bool = False) -> plt.Figure:
    """Plot empirical OMEGA MEG natural-frequency atlas directly from NIfTI/AAL data."""
    vox_mni = np.asarray(ds["vox_mni"], dtype=np.float64)
    vox_f = np.asarray(ds["vox_freq_hz"], dtype=np.float64)
    roi_mni = np.asarray(ds["roi_mni"], dtype=np.float64)
    roi_f = np.asarray(ds["roi_freq_hz"], dtype=np.float64)
    lo = np.asarray(ds["roi_low_ci"], dtype=np.float64)
    hi = np.asarray(ds["roi_high_ci"], dtype=np.float64)
    names: List[str] = list(ds["roi_names"])

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6))
    fig.suptitle(
        "Capilla et al. (2022) — Empirical OMEGA MEG Natural-Frequency Atlas (No Manuscript Figures Copied)"
        + (" [Synthetic Fallback]" if is_synthetic else ""),
        fontsize=11.0,
        fontweight="bold",
    )

    sc = axes[0].scatter(vox_mni[:, 1], vox_mni[:, 2], c=vox_f, s=9, cmap="turbo", vmin=2.0, vmax=26.0, alpha=0.8)
    axes[0].set_xlabel("MNI Y — Posterior → Anterior (mm)")
    axes[0].set_ylabel("MNI Z — Inferior → Superior (mm)")
    axes[0].set_title("Sagittal Projection of NaturalFreq.nii")
    fig.colorbar(sc, ax=axes[0], shrink=0.82, label="Natural freq (Hz)")
    axes[0].grid(alpha=0.25)

    r_sp = float(spearmanr(roi_mni[:, 1], roi_f).statistic)
    axes[1].scatter(roi_mni[:, 1], roi_f, c=roi_f, s=55, cmap="turbo", vmin=2.0, vmax=26.0, edgecolors="k", lw=0.4)
    axes[1].axhspan(8.0, 12.0, color="#ffb703", alpha=0.14, label="Alpha (8–12 Hz)")
    axes[1].axhspan(15.0, 26.0, color="#457b9d", alpha=0.10, label="Beta (15–26 Hz)")
    axes[1].set_xlabel("ROI MNI Y (mm)")
    axes[1].set_ylabel("Median natural frequency (Hz)")
    axes[1].set_title(f"40 Reduced AAL ROIs (Spearman ρ = {r_sp:+.2f})")
    axes[1].legend(frameon=False, fontsize=8.0, loc="upper left")
    axes[1].grid(alpha=0.3)

    order = np.argsort(roi_mni[:, 1])
    pick = order[np.linspace(0, len(order) - 1, min(14, len(order)), dtype=int)]
    yp = np.arange(len(pick))
    err_lo = np.maximum(roi_f[pick] - lo[pick], 0.0)
    err_hi = np.maximum(hi[pick] - roi_f[pick], 0.0)
    axes[2].errorbar(roi_f[pick], yp, xerr=[err_lo, err_hi], fmt="o", color="#1d3557", ecolor="#8d99ae", capsize=3)
    axes[2].set_yticks(yp)
    axes[2].set_yticklabels([names[i][:28].rstrip(" (") for i in pick], fontsize=7.5)
    axes[2].set_xlabel("Natural frequency (Hz) with 95% CI")
    axes[2].set_title("Posterior → Anterior ROI Profile")
    axes[2].grid(axis="x", alpha=0.3)

    fig.tight_layout()
    return fig


def plot_tvb_natural_freq_reproduction(
    conn_centres: np.ndarray,
    target_f: np.ndarray,
    hom_peaks: np.ndarray,
    grad_peaks: np.ndarray,
    freqs: np.ndarray,
    psd_grad: np.ndarray,
    meg_peaks: np.ndarray,
) -> plt.Figure:
    """Compare homogeneous vs. time-constant-graded TVB JansenRit + MEG natural frequencies."""
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.0))
    fig.suptitle(
        "TVB Time-Constant-Graded JansenRit + monitors.MEG — Natural-Frequency Gradient",
        fontsize=12,
        fontweight="bold",
    )

    r_hom = float(pearsonr(target_f, hom_peaks).statistic) if np.std(hom_peaks) > 1e-6 else 0.0
    r_grad = float(pearsonr(target_f, grad_peaks).statistic) if np.std(grad_peaks) > 1e-6 else 0.0
    axes[0, 0].scatter(target_f, hom_peaks, s=30, color="#8d99ae", alpha=0.8, label=f"Homogeneous (r={r_hom:+.2f})")
    axes[0, 0].scatter(target_f, grad_peaks, s=34, color="#e63946", alpha=0.88, edgecolors="k", lw=0.3, label=f"Graded (r={r_grad:+.2f})")
    lims = [2.0, 27.0]
    axes[0, 0].plot(lims, lims, "k--", lw=1.0)
    axes[0, 0].set_xlabel("Empirical atlas frequency (Hz)")
    axes[0, 0].set_ylabel("TVB simulated peak frequency (Hz)")
    axes[0, 0].set_title("Prescribed Time-Rescaling Check (by construction)")
    axes[0, 0].legend(frameon=False, fontsize=8.5)
    axes[0, 0].grid(alpha=0.3)

    # TVB connectivity_76 stores Posterior -> Anterior along centres[:, 0]
    y_ap = conn_centres[:, 0]
    axes[0, 1].scatter(y_ap, target_f, s=26, color="#1d3557", alpha=0.7, label="Empirical AAL target")
    axes[0, 1].scatter(y_ap, grad_peaks, s=28, color="#e63946", marker="^", alpha=0.85, label="TVB graded JansenRit")
    axes[0, 1].set_xlabel("Connectome X — Posterior → Anterior (mm)")
    axes[0, 1].set_ylabel("Peak frequency (Hz)")
    axes[0, 1].set_title("Caudo-Rostral Frequency Gradient")
    axes[0, 1].legend(frameon=False, fontsize=8.5)
    axes[0, 1].grid(alpha=0.3)

    # Representative spectra: slowest (delta/theta), alpha, fastest (beta)
    order = np.argsort(target_f)
    picks = [order[2], int(np.argmin(np.abs(target_f - 10.6))), order[-3]]
    labels_p = ["Frontal (low-freq)", "Occipital (alpha)", "Beta ROI"]
    colors_p = ["#457b9d", "#2a9d8f", "#e63946"]
    for idx_r, lab, col in zip(picks, labels_p, colors_p):
        p_norm = psd_grad[:, idx_r] / max(float(psd_grad[:, idx_r].max()), 1e-12)
        axes[1, 0].plot(freqs, p_norm, lw=2.0, color=col, label=f"{lab} ({grad_peaks[idx_r]:.1f} Hz)")
    axes[1, 0].set_xlim(1.0, 32.0)
    axes[1, 0].set_xlabel("Frequency (Hz)")
    axes[1, 0].set_ylabel("Normalized PSD")
    axes[1, 0].set_title("Graded JansenRit Regional Spectra")
    axes[1, 0].legend(frameon=False, fontsize=8.5)
    axes[1, 0].grid(alpha=0.3)

    axes[1, 1].hist(target_f, bins=12, alpha=0.55, color="#1d3557", label="Empirical targets")
    axes[1, 1].hist(grad_peaks, bins=12, alpha=0.55, color="#e63946", label="TVB cortical peaks")
    axes[1, 1].hist(meg_peaks, bins=12, alpha=0.45, color="#2a9d8f", label="MEG sensor peaks")
    axes[1, 1].set_xlabel("Peak frequency (Hz)")
    axes[1, 1].set_ylabel("Count")
    axes[1, 1].set_title("Emp. vs. Source vs. MEG (1/r² → 2–3.5 Hz)")
    axes[1, 1].legend(frameon=False, fontsize=8.5)
    axes[1, 1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    return fig

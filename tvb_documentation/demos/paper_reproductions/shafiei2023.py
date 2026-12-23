# -*- coding: utf-8 -*-
#
# TheVirtualBrain-Scientific Package. This package holds all simulators, and
# analysers necessary to run brain-simulations. You can use it stand alone or
# in conjunction with TheVirtualBrain-Framework Package.
#
# (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
# GPL-3.0-or-later
#
"""Data loading, analysis, and plotting helpers for Shafiei et al. (2023).

Paper: Shafiei, G., Fulcher, B. D., Voytek, B., Satterthwaite, T. D.,
Baillet, S., & Misic, B. (2023). Neurophysiological signatures of cortical
micro-architecture. *Nature Communications*, 14(1), 6000.
DOI: 10.1038/s41467-023-41689-6 (CC-BY 4.0).
Data: https://github.com/netneurolab/shafiei_megdynamics (BSD-3-Clause).
"""

from __future__ import annotations

import pathlib
import warnings
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr
from tvb.analyzers import complexity, spectral

from . import data_utils

SHAFIEI_RAW_BASE = (
    "https://raw.githubusercontent.com/netneurolab/shafiei_megdynamics/main/data"
)
SHAFIEI_FILES = {
    "avg_hctsafeat_schaefer100.npy": "schaefer100/avg_hctsafeat_schaefer100.npy",
    "receptor_data_scale100.csv": "schaefer100/receptor_data_scale100.csv",
    "receptor_names_pet.npy": "schaefer100/receptor_names_pet.npy",
    "all_microsc_schaefer100.npy": "schaefer100/all_microsc_schaefer100.npy",
    "all_microsc_labels.npy": "schaefer100/all_microsc_labels.npy",
    "hctsafeatID_schaefer100.txt": "schaefer100/hctsafeatID_schaefer100.txt",
    "Schaefer_100_centres.txt": "SchaeferParcellation/Schaefer_100_centres.txt",
    "ops_modified.txt": "ops_modified.txt",
}
MEG_BANDS = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}


def _zscore_cols(arr: np.ndarray) -> np.ndarray:
    mu = np.nanmean(arr, axis=0, keepdims=True)
    sd = np.nanstd(arr, axis=0, keepdims=True)
    return np.divide(arr - mu, sd, out=np.zeros_like(arr), where=sd > 1e-12)


def _zscore_1d(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float64)
    sd = float(np.nanstd(v))
    return (v - float(np.nanmean(v))) / sd if sd > 1e-12 else np.zeros_like(v)


def _download_shafiei_files(sdir: pathlib.Path) -> None:
    for fname, rel_url in SHAFIEI_FILES.items():
        data_utils.ensure_file(f"{SHAFIEI_RAW_BASE}/{rel_url}", sdir / fname)


def _load_feature_names(sdir: pathlib.Path) -> List[str]:
    ops = [
        ln.strip()
        for ln in (sdir / "ops_modified.txt").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    ids = [
        int(round(float(ln.strip())))
        for ln in (sdir / "hctsafeatID_schaefer100.txt").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    return [ops[i - 1] if 1 <= i <= len(ops) else f"op_{i}" for i in ids]


def _load_schaefer_centres(path: pathlib.Path) -> np.ndarray:
    coords: List[List[float]] = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        toks = ln.split()
        if len(toks) >= 4:
            coords.append([float(toks[1]), float(toks[2]), float(toks[3])])
    return np.asarray(coords, dtype=np.float64)


def _synthetic_shafiei_dataset(seed: int = 42) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    n_parc, n_feat = 100, 200
    axis = np.linspace(-1.5, 1.5, n_parc)
    s_centres = np.column_stack([
        np.concatenate([rng.uniform(-55, -5, 50), rng.uniform(5, 55, 50)]),
        rng.uniform(-80, 55, n_parc),
        rng.uniform(-20, 65, n_parc),
    ])
    hctsa = axis[None, :] * rng.normal(0.8, 0.3, (n_feat, 1)) + 0.6 * rng.standard_normal(
        (n_feat, n_parc)
    )
    rec_names = np.array(
        ["5HT1a", "5HT2a", "D1", "D2", "GABAa", "M1", "mGluR5", "MOR", "NET", "CB1"]
    )
    slopes = np.array([-0.6, -0.2, -0.6, -0.3, 0.1, 0.2, -0.2, -0.5, 0.5, -0.4])
    receptors = axis[:, None] * slopes[None, :] + 0.7 * rng.standard_normal((n_parc, len(rec_names)))
    micro_names = np.array(["myelinmap", "genepc1", "thickness", "pc1receptor", "synapse density"])
    m_slopes = np.array([0.65, 0.60, -0.35, 0.50, -0.15])
    micro = axis[:, None] * m_slopes[None, :] + 0.7 * rng.standard_normal((n_parc, len(micro_names)))
    feat_names = [f"AC_{i + 1}" if i < 20 else f"feat_{i}" for i in range(n_feat)]
    return {
        "hctsa": hctsa,
        "feature_names": feat_names,
        "receptors": receptors,
        "receptor_names": rec_names,
        "microsc": micro,
        "microsc_labels": micro_names,
        "schaefer_centres": s_centres,
        "is_synthetic": True,
    }


def load_shafiei_dataset(seed: int = 42) -> Dict[str, object]:
    """Load Schaefer-100 resting MEG ``hctsa``, PET receptor, and micro-architecture maps."""
    sdir = data_utils.cache_dir("shafiei2023")
    try:
        _download_shafiei_files(sdir)
        return {
            "hctsa": np.load(sdir / "avg_hctsafeat_schaefer100.npy").astype(np.float64),
            "feature_names": _load_feature_names(sdir),
            "receptors": np.loadtxt(sdir / "receptor_data_scale100.csv", delimiter=",").astype(
                np.float64
            ),
            "receptor_names": np.array(
                [str(x) for x in np.load(sdir / "receptor_names_pet.npy", allow_pickle=True)]
            ),
            "microsc": np.load(sdir / "all_microsc_schaefer100.npy").astype(np.float64),
            "microsc_labels": np.array(
                [str(x) for x in np.load(sdir / "all_microsc_labels.npy", allow_pickle=True)]
            ),
            "schaefer_centres": _load_schaefer_centres(sdir / "Schaefer_100_centres.txt"),
            "is_synthetic": False,
        }
    except Exception as exc:
        warnings.warn(
            f"Could not fetch Shafiei et al. (2023) dataset ({exc}); using synthetic fallback.",
            RuntimeWarning,
            stacklevel=2,
        )
        return _synthetic_shafiei_dataset(seed=seed)


def compute_hctsa_pc1(hctsa: np.ndarray) -> Dict[str, object]:
    """Compute dominant PC1/PC2 axes across cortical parcels via SVD (no sklearn)."""
    arr = np.asarray(hctsa, dtype=np.float64)
    sd = arr.std(axis=1)
    valid = (sd > 1e-12) & np.all(np.isfinite(arr), axis=1)
    hz = ((arr[valid] - arr[valid].mean(axis=1, keepdims=True)) / sd[valid, None]).T
    u, s, vt = np.linalg.svd(hz, full_matrices=False)
    var_exp = (s ** 2) / np.maximum(np.sum(s ** 2), 1e-12)
    pc1 = u[:, 0] * s[0]
    pc2 = u[:, 1] * s[1] if u.shape[1] > 1 else np.zeros_like(pc1)
    return {
        "pc1": _zscore_1d(pc1),
        "pc2": _zscore_1d(pc2),
        "var_exp": var_exp,
        "loadings_pc1": vt[0],
        "n_valid": int(valid.sum()),
    }


def correlate_map_table(
    target: np.ndarray, matrix: np.ndarray, names: Sequence[str]
) -> List[Tuple[str, float, float]]:
    """Return ``(name, r, p)`` correlations sorted by ``|r|`` descending."""
    rows: List[Tuple[str, float, float]] = []
    for j, name in enumerate(names):
        res = pearsonr(target, matrix[:, j])
        rows.append((str(name), float(res.statistic), float(res.pvalue)))
    rows.sort(key=lambda item: abs(item[1]), reverse=True)
    return rows


def orient_pc1_with_myelin(
    pc1: np.ndarray, microsc: np.ndarray, microsc_labels: Sequence[str]
) -> np.ndarray:
    """Fix SVD sign ambiguity so positive PC1 aligns with higher intracortical myelin."""
    labels = [str(x) for x in microsc_labels]
    if "myelinmap" in labels:
        j = labels.index("myelinmap")
        if pearsonr(pc1, microsc[:, j]).statistic < 0:
            return -pc1
    return pc1


def map_schaefer100_to_dk68(
    values_100: np.ndarray,
    schaefer_centres: np.ndarray,
    dk68_centres: np.ndarray,
) -> Tuple[np.ndarray, float]:
    """Map Schaefer-100 (0..49 LH, 50..99 RH) onto DK-68 (0..33 RH, 34..67 LH) by MNI centroid.

    TVB ``connectivity_68.zip`` stores ``(AP, RL, IS)`` coordinates; rotate to MNI ``(LR, PA, IS)``
    and affine-align each hemisphere onto the empirical Schaefer-100 centroids.
    """
    v = np.asarray(values_100, dtype=np.float64)
    d_raw = np.asarray(dk68_centres, dtype=np.float64)
    s_xyz = np.asarray(schaefer_centres, dtype=np.float64)
    d_mid = d_raw.mean(axis=0)
    d_mni = np.column_stack([-(d_raw[:, 1] - d_mid[1]), -(d_raw[:, 0] - d_mid[0]), d_raw[:, 2] - d_mid[2]])
    out = np.empty(d_raw.shape[0], dtype=np.float64)
    nn_dists: List[np.ndarray] = []
    # Match right hemisphere (DK 0..33 <-> Schaefer 50..99), then left (DK 34..67 <-> Schaefer 0..49).
    for sl_d, sl_s in ((slice(0, 34), slice(50, 100)), (slice(34, 68), slice(0, 50))):
        dm = d_mni[sl_d]
        sm = s_xyz[sl_s]
        dm_fit = (dm - dm.mean(axis=0)) / np.maximum(dm.std(axis=0), 1e-6) * sm.std(axis=0) + sm.mean(axis=0)
        dists = np.linalg.norm(dm_fit[:, None, :] - sm[None, :, :], axis=-1)
        nn = np.argmin(dists, axis=1)
        out[sl_d] = v[sl_s][nn]
        nn_dists.append(dists[np.arange(len(nn)), nn])
    return _zscore_1d(out), float(np.concatenate(nn_dists).mean())


def build_meg_leadfield(centres_mm: np.ndarray, n_sensors: int = 32) -> np.ndarray:
    """Construct a Biot-Savart ``1/r^3`` tangential-dipole MEG leadfield proxy on a helmet shell.

    In a spherical conductor, radial dipoles produce identically zero external radial
    magnetic field (``s_norm · (r × (s - r)) ≡ 0``). Each cortical dipole is therefore
    projected onto a unit tangential orientation ``t = (radial × ref) / ||radial × ref||``.
    """
    pts = np.asarray(centres_mm, dtype=np.float64)
    center = pts.mean(axis=0)
    rel = pts - center
    radius = float(np.max(np.linalg.norm(rel, axis=1))) + 30.0
    idx = np.linspace(0.0, 1.0, n_sensors)
    theta = np.arccos(1.0 - 1.35 * idx)
    phi = np.pi * (1.0 + 5.0 ** 0.5) * np.arange(n_sensors)
    s_pos = radius * np.column_stack(
        [np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)]
    )
    s_norm = s_pos / np.linalg.norm(s_pos, axis=1, keepdims=True)
    diff = s_pos[:, None, :] - rel[None, :, :]
    dist = np.linalg.norm(diff, axis=2) + 12.0
    radial = rel / np.maximum(np.linalg.norm(rel, axis=1, keepdims=True), 1e-6)
    # Tangential cortical dipole orientation perpendicular to the radial normal
    ref = np.zeros_like(radial)
    use_y = np.abs(radial[:, 2]) > 0.9
    ref[~use_y, 2] = 1.0
    ref[use_y, 1] = 1.0
    dipole = np.cross(radial, ref)
    dipole = dipole / np.maximum(np.linalg.norm(dipole, axis=1, keepdims=True), 1e-6)
    cross = np.cross(dipole[None, :, :], diff)
    gain = np.sum(cross * s_norm[:, None, :], axis=2) / (dist ** 3)
    return gain / np.maximum(np.std(gain), 1e-12)


def extract_spectral_complexity_features(
    ts_t_n: np.ndarray, fs_hz: float
) -> Dict[str, np.ndarray]:
    """Compute regional peak frequency, 1/f exponent, alpha/delta ratio, entropy, and LZc."""
    n_t, n_nodes = ts_t_n.shape
    freqs, psd = spectral.compute_welch_psd(ts_t_n, fs=fs_hz, nperseg=min(512, n_t), axis=0)
    _, slopes, _ = spectral.detrend_one_over_f(freqs, psd, fit_range=(2.0, 40.0), axis=0)
    peak_f = spectral.compute_peak_frequency(freqs, psd, band=(4.0, 20.0), axis=0)
    bp = spectral.compute_bandpower(freqs, psd, MEG_BANDS, axis=0, relative=True)
    spec_ent = np.asarray(complexity.compute_spectral_entropy(ts_t_n, axis=0), dtype=np.float64)
    lzc = np.array(
        [float(complexity.compute_lzc(ts_t_n[::2, j])) for j in range(n_nodes)],
        dtype=np.float64,
    )
    return {
        "freqs": freqs,
        "psd": psd,
        "slope": np.asarray(slopes, dtype=np.float64),
        "peak_f": np.asarray(peak_f, dtype=np.float64),
        "alpha_rel": np.asarray(bp["alpha"], dtype=np.float64),
        "delta_rel": np.asarray(bp["delta"], dtype=np.float64),
        "theta_rel": np.asarray(bp["theta"], dtype=np.float64),
        "beta_rel": np.asarray(bp["beta"], dtype=np.float64),
        "spec_ent": spec_ent,
        "lzc": lzc,
    }


def compute_emp_feature_summary(
    hctsa: np.ndarray, feature_names: Sequence[str]
) -> Dict[str, np.ndarray]:
    """Extract interpretable empirical ``hctsa`` indices when present in the loaded table."""
    names = list(feature_names)
    summary: Dict[str, np.ndarray] = {}
    targets = [
        ("AC_1", "ac1"),
        ("AC_10", "ac10"),
        ("EN_PermEn_3_1.normPermEn", "perm_en"),
        ("SC_FluctAnal_2_dfa_50_0_logi.alpha", "dfa_alpha"),
        ("SP_Summaries_welch_rect.maxw", "welch_peak_w"),
    ]
    for raw_name, key in targets:
        if raw_name in names:
            summary[key] = _zscore_1d(hctsa[names.index(raw_name)])
    return summary


def plot_empirical_overview(
    pc1: np.ndarray,
    var_exp: np.ndarray,
    rec_corrs: List[Tuple[str, float, float]],
    micro_corrs: List[Tuple[str, float, float]],
    is_synthetic: bool = False,
) -> plt.Figure:
    """Plot empirical MEG ``hctsa`` PC1 variance, PET receptor, and micro-architecture links."""
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))
    fig.suptitle(
        "Shafiei et al. (2023) — Empirical Resting MEG hctsa Dynamics vs. Micro-Architecture"
        + (" [Synthetic Fallback]" if is_synthetic else ""),
        fontsize=12,
        fontweight="bold",
    )

    k = min(12, len(var_exp))
    axes[0].bar(np.arange(1, k + 1), 100.0 * var_exp[:k], color="#2a6f97")
    axes[0].set_xlabel("Principal component")
    axes[0].set_ylabel("Variance explained (%)")
    axes[0].set_title(f"hctsa PCA (PC1 = {100.0 * var_exp[0]:.1f}%)")
    axes[0].grid(axis="y", alpha=0.3)

    top_r = rec_corrs[:10][::-1]
    vals_r = [r[1] for r in top_r]
    cols_r = ["#c1121f" if v > 0 else "#003049" for v in vals_r]
    axes[1].barh([r[0] for r in top_r], vals_r, color=cols_r, alpha=0.88)
    axes[1].axvline(0.0, color="k", lw=0.8)
    axes[1].set_xlabel("Pearson r with hctsa PC1")
    axes[1].set_title("Top PET Receptor Correlates")
    axes[1].grid(axis="x", alpha=0.3)

    top_m = micro_corrs[:10][::-1]
    vals_m = [m[1] for m in top_m]
    cols_m = ["#2d6a4f" if v > 0 else "#bc6c25" for v in vals_m]
    axes[2].barh([m[0] for m in top_m], vals_m, color=cols_m, alpha=0.88)
    axes[2].axvline(0.0, color="k", lw=0.8)
    axes[2].set_xlabel("Pearson r with hctsa PC1")
    axes[2].set_title("Micro-Architecture Correlates")
    axes[2].grid(axis="x", alpha=0.3)

    fig.tight_layout()
    return fig


def plot_tvb_receptor_comparison(
    emp_pc1_68: np.ndarray,
    rec_axis_68: np.ndarray,
    hom_feat: Dict[str, np.ndarray],
    het_feat: Dict[str, np.ndarray],
    sweep_s: np.ndarray,
    sweep_r_ent: np.ndarray,
    sweep_r_lzc: np.ndarray,
    meg_freqs: np.ndarray,
    meg_psd_mean: np.ndarray,
) -> plt.Figure:
    """Compare homogeneous vs. receptor-modulated TVB Jansen-Rit MEG dynamics."""
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2))
    fig.suptitle(
        "TVB Receptor-Modulated Jansen-Rit Model vs. Empirical MEG Dynamics",
        fontsize=12,
        fontweight="bold",
    )

    axes[0, 0].semilogy(meg_freqs, meg_psd_mean, color="#1d3557", lw=2.0)
    axes[0, 0].axvspan(4.0, 8.0, color="#fde68a", alpha=0.35, label="Theta (4–8 Hz)")
    axes[0, 0].axvspan(8.0, 13.0, color="#a8dadc", alpha=0.35, label="Alpha (8–13 Hz)")
    axes[0, 0].set_xlim(1.0, 45.0)
    axes[0, 0].set_xlabel("Frequency (Hz)")
    axes[0, 0].set_ylabel("Mean sensor PSD (a.u.)")
    axes[0, 0].set_title("Simulated MEG PSD (Receptor-Shifted Theta–Alpha)")
    axes[0, 0].legend(frameon=False)
    axes[0, 0].grid(alpha=0.3)

    axes[0, 1].plot(sweep_s, sweep_r_ent, "o-", color="#2a9d8f", lw=2.0, label="Spectral entropy")
    axes[0, 1].plot(sweep_s, sweep_r_lzc, "s--", color="#e76f51", lw=2.0, label="LZc complexity")
    axes[0, 1].axhline(0.0, color="k", lw=0.8, ls=":")
    axes[0, 1].set_xlabel("Receptor modulation strength s_rec")
    axes[0, 1].set_ylabel("Pearson r vs. empirical hctsa PC1")
    axes[0, 1].set_title("Receptor Heterogeneity Sweep")
    axes[0, 1].legend(frameon=False)
    axes[0, 1].grid(alpha=0.3)

    r_hom = pearsonr(emp_pc1_68, hom_feat["spec_ent"]).statistic
    r_het = pearsonr(emp_pc1_68, het_feat["spec_ent"]).statistic
    axes[1, 0].scatter(emp_pc1_68, _zscore_1d(hom_feat["spec_ent"]), s=26, alpha=0.6, color="#6c757d", label=f"Homogeneous (r={r_hom:+.2f})")
    axes[1, 0].scatter(emp_pc1_68, _zscore_1d(het_feat["spec_ent"]), s=30, alpha=0.8, color="#2a9d8f", label=f"Receptor-het (r={r_het:+.2f})")
    axes[1, 0].set_xlabel("Empirical hctsa PC1 (DK-68 mapped)")
    axes[1, 0].set_ylabel("Simulated spectral entropy (z)")
    axes[1, 0].set_title("Spatial Alignment: Spectral Entropy")
    axes[1, 0].legend(frameon=False)
    axes[1, 0].grid(alpha=0.3)

    r_pf = pearsonr(rec_axis_68, het_feat["alpha_rel"]).statistic
    axes[1, 1].scatter(rec_axis_68, _zscore_1d(het_feat["alpha_rel"]), s=30, alpha=0.8, color="#457b9d", label=f"Relative alpha (r={r_pf:+.2f})")
    axes[1, 1].scatter(rec_axis_68, _zscore_1d(het_feat["lzc"]), s=26, alpha=0.75, color="#e76f51", label=f"LZc (r={pearsonr(rec_axis_68, het_feat['lzc']).statistic:+.2f})")
    axes[1, 1].set_xlabel("PET receptor PC1 axis (DK-68 mapped)")
    axes[1, 1].set_ylabel("Simulated dynamical feature (z)")
    axes[1, 1].set_title("Neurochemical Axis Shapes Local Dynamics")
    axes[1, 1].legend(frameon=False)
    axes[1, 1].grid(alpha=0.3)

    fig.tight_layout()
    return fig

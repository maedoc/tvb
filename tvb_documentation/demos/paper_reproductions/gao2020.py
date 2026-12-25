# -*- coding: utf-8 -*-
#
# TheVirtualBrain-Scientific Package. This package holds all simulators, and
# analysers necessary to run brain-simulations. You can use it stand alone or
# in conjunction with TheVirtualBrain-Framework Package.
#
# (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
# GPL-3.0-or-later
#
"""Gao et al. (2020) MNI Open iEEG Atlas intrinsic timescale helpers.

Reference:
    Gao, R., van den Brink, R. L., Pfeffer, T., & Voytek, B. (2020).
    Neuronal timescales are functionally dynamic and shaped by cortical
    microarchitecture. eLife, 9, e61277.
    https://doi.org/10.7554/eLife.61277
"""

from __future__ import annotations

import csv
import pathlib
import urllib.error
import warnings
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter, ScalarFormatter
import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import pearsonr, spearmanr

from . import data_utils

GAO_RAW_BASE = "https://raw.githubusercontent.com/rdgao/field-echos/master/data"
GAO_FILES = {
    "df_human.csv": f"{GAO_RAW_BASE}/df_human.csv",
    "df_human_features.csv": f"{GAO_RAW_BASE}/df_human_features.csv",
}
LOBE_NAMES = {
    0: "Occipital",
    1: "Parietal",
    2: "Insula",
    3: "Frontal",
    4: "Temporal",
}
LOBE_COLORS = {
    0: "#4C72B0",
    1: "#55A868",
    2: "#C44E52",
    3: "#8172B2",
    4: "#CCB974",
}
_FALLBACK_EXC = (urllib.error.URLError, TimeoutError, OSError, RuntimeError)


def _safe_float(val: str) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return float("nan")


def _parse_human_csv(path: pathlib.Path) -> Dict[str, np.ndarray]:
    cols = ("x", "y", "z", "lobe", "region", "exp", "knee_freq", "tau", "r2")
    buf: Dict[str, List[float]] = {k: [] for k in cols}
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            for k in cols:
                buf[k].append(_safe_float(row.get(k, "")))
    tau_ms = np.asarray(buf["tau"], dtype=np.float64) * 1000.0
    valid = (
        np.isfinite(tau_ms)
        & (tau_ms > 0.0)
        & np.isfinite(buf["knee_freq"])
        & np.isfinite(buf["exp"])
    )
    return {
        "x": np.asarray(buf["x"], dtype=np.float64)[valid],
        "y": np.asarray(buf["y"], dtype=np.float64)[valid],
        "z": np.asarray(buf["z"], dtype=np.float64)[valid],
        "lobe": np.asarray(buf["lobe"], dtype=np.int64)[valid],
        "region": np.asarray(buf["region"], dtype=np.int64)[valid],
        "exp": np.asarray(buf["exp"], dtype=np.float64)[valid],
        "knee_freq": np.asarray(buf["knee_freq"], dtype=np.float64)[valid],
        "tau_ms": tau_ms[valid],
        "log_tau_ms": np.log10(tau_ms[valid]),
        "r2": np.asarray(buf["r2"], dtype=np.float64)[valid],
    }


def _parse_features_csv(path: pathlib.Path) -> Dict[str, np.ndarray]:
    names: List[str] = []
    cols = ("tau", "logtau", "T1T2", "gPC1")
    buf: Dict[str, List[float]] = {k: [] for k in cols}
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            names.append(str(row.get("", "")))
            for k in cols:
                buf[k].append(_safe_float(row.get(k, "")))
    tau_ms = np.asarray(buf["tau"], dtype=np.float64)
    logtau = np.asarray(buf["logtau"], dtype=np.float64)
    t1t2 = np.asarray(buf["T1T2"], dtype=np.float64)
    gpc1 = np.asarray(buf["gPC1"], dtype=np.float64)
    valid = np.isfinite(tau_ms) & np.isfinite(logtau) & np.isfinite(t1t2) & np.isfinite(gpc1)
    return {
        "names": np.asarray(names, dtype=object)[valid],
        "tau_ms": tau_ms[valid],
        "logtau": logtau[valid],
        "t1t2": t1t2[valid],
        "gpc1": gpc1[valid],
    }


def _synthetic_gao_fallback() -> Dict[str, object]:
    rng = np.random.default_rng(42)
    n_ch = 600
    lobe = rng.integers(0, 5, size=n_ch)
    tau_ms = rng.lognormal(mean=np.log(16.0), sigma=0.45, size=n_ch)
    kf = 1000.0 / (2.0 * np.pi * tau_ms)
    human = {
        "x": rng.uniform(-55.0, 55.0, size=n_ch),
        "y": rng.uniform(-80.0, 45.0, size=n_ch),
        "z": rng.uniform(-25.0, 60.0, size=n_ch),
        "lobe": lobe,
        "region": rng.integers(0, 38, size=n_ch),
        "exp": np.clip(rng.normal(3.3, 0.7, size=n_ch), 1.5, 5.5),
        "knee_freq": kf,
        "tau_ms": tau_ms,
        "log_tau_ms": np.log10(tau_ms),
        "r2": np.clip(rng.normal(0.95, 0.03, size=n_ch), 0.7, 0.999),
    }
    n_p = 180
    gpc1 = rng.normal(0.0, 28.0, size=n_p)
    t1t2 = np.clip(1.35 + 0.002 * gpc1 + rng.normal(0.0, 0.08, size=n_p), 1.0, 1.7)
    logtau = 1.32 - 0.003 * gpc1 + rng.normal(0.0, 0.1, size=n_p)
    feats = {
        "names": np.asarray([f"P{i}" for i in range(n_p)], dtype=object),
        "tau_ms": 10.0 ** logtau,
        "logtau": logtau,
        "t1t2": t1t2,
        "gpc1": gpc1,
    }
    return {"human": human, "features": feats, "is_synthetic": True}


def load_gao2020_dataset() -> Dict[str, object]:
    """Load Gao et al. (2020) MNI Open iEEG Atlas spectral-knee CSV tables."""
    gdir = data_utils.cache_dir("gao2020")
    try:
        for fname, url in GAO_FILES.items():
            data_utils.ensure_file(url, gdir / fname)
        human = _parse_human_csv(gdir / "df_human.csv")
        features = _parse_features_csv(gdir / "df_human_features.csv")
        return {"human": human, "features": features, "is_synthetic": False}
    except _FALLBACK_EXC as exc:
        warnings.warn(
            f"gao2020 download failed ({exc}); using deterministic synthetic fallback.",
            RuntimeWarning,
            stacklevel=2,
        )
        return _synthetic_gao_fallback()


def lorentzian_log10(f: np.ndarray, b: float, logk: float, chi: float) -> np.ndarray:
    """Log10 Lorentzian aperiodic PSD model: ``b - log10(10^logk + f^chi)``."""
    return b - np.log10(10.0 ** logk + np.maximum(f, 1e-12) ** chi)


def fit_lorentzian_knee(
    freqs: np.ndarray,
    psd: np.ndarray,
    fmin: float = 1.5,
    fmax: float = 80.0,
) -> Tuple[float, float, float, float, np.ndarray]:
    """Fit Lorentzian knee model to one 1D PSD; return ``(tau_ms, f_knee, chi, r2, popt)``."""
    mask = (freqs >= fmin) & (freqs <= fmax) & (psd > 0.0) & np.isfinite(psd)
    fm = freqs[mask]
    lp = np.log10(np.maximum(psd[mask], 1e-30))
    p0 = [float(lp[0] + 1.0), 2.0, 2.0]
    bounds = ([-25.0, -4.0, 0.5], [25.0, 8.0, 6.0])
    popt, _ = curve_fit(lorentzian_log10, fm, lp, p0=p0, bounds=bounds, maxfev=6000)
    pred = lorentzian_log10(fm, *popt)
    k = 10.0 ** float(popt[1])
    chi = float(popt[2])
    f_knee = k ** (1.0 / chi)
    tau_ms = 1000.0 / (2.0 * np.pi * f_knee)
    ss_tot = float(np.sum((lp - np.mean(lp)) ** 2))
    r2 = 1.0 - float(np.sum((lp - pred) ** 2)) / max(ss_tot, 1e-12)
    return tau_ms, float(f_knee), chi, r2, popt


def fit_population_knees(
    freqs: np.ndarray,
    psd_2d: np.ndarray,
    fmin: float = 1.5,
    fmax: float = 80.0,
) -> Dict[str, np.ndarray]:
    """Fit Lorentzian knee parameters across every column (region) of ``psd_2d``."""
    n_reg = psd_2d.shape[1]
    tau_ms = np.zeros(n_reg, dtype=np.float64)
    f_knee = np.zeros(n_reg, dtype=np.float64)
    chi = np.zeros(n_reg, dtype=np.float64)
    r2 = np.zeros(n_reg, dtype=np.float64)
    popts = np.zeros((n_reg, 3), dtype=np.float64)
    for idx in range(n_reg):
        tau_ms[idx], f_knee[idx], chi[idx], r2[idx], popts[idx] = fit_lorentzian_knee(
            freqs, psd_2d[:, idx], fmin=fmin, fmax=fmax
        )
    return {
        "tau_ms": tau_ms,
        "log_tau_ms": np.log10(np.maximum(tau_ms, 1e-6)),
        "f_knee": f_knee,
        "chi": chi,
        "r2": r2,
        "popts": popts,
    }


def _parcel_hierarchy_score(label: str, ap_coord: float) -> float:
    low = label.lower()
    if any(k in low for k in (
        "pericalcarine", "cuneus", "lingual", "lateraloccipital",
        "postcentral", "precentral", "transversetemporal",
    )):
        base = 0.0
    elif any(k in low for k in (
        "precuneus", "superiorparietal", "inferiorparietal",
        "supramarginal", "paracentral", "isthmuscingulate",
    )):
        base = 0.35
    elif any(k in low for k in (
        "middletemporal", "superiortemporal", "inferiortemporal",
        "fusiform", "bankssts",
    )):
        base = 0.55
    elif any(k in low for k in (
        "caudalanteriorcingulate", "caudalmiddlefrontal",
        "parsopercularis", "parsorbitalis", "parstriangularis",
        "posteriorcingulate", "rostralanteriorcingulate",
        "rostralmiddlefrontal", "superiorfrontal",
    )):
        base = 0.65
    elif any(k in low for k in (
        "entorhinal", "parahippocampal", "temporalpole", "insula",
        "lateralorbitofrontal", "medialorbitofrontal", "frontalpole",
    )):
        base = 0.90
    else:
        raise ValueError(f"Unmatched DK-68 region label in _parcel_hierarchy_score: {label!r}")
    # TVB connectivity_68.zip stores Anterior->Posterior along centres[:, 0] (frontal~40, occipital~173).
    ap_norm = np.clip((180.0 - ap_coord) / 150.0, 0.0, 1.0)
    return 0.65 * base + 0.35 * float(ap_norm)


def build_dk68_hierarchy_proxy(labels: np.ndarray, centres: np.ndarray) -> np.ndarray:
    """Return normalized ``[0, 1]`` sensory-to-transmodal hierarchy score on DK-68."""
    assert len(labels) == 68, f"Expected 68 DK-68 labels, got {len(labels)}"
    raw = np.array(
        [_parcel_hierarchy_score(str(lab), float(centres[i, 0])) for i, lab in enumerate(labels)],
        dtype=np.float64,
    )
    return (raw - raw.min()) / max(float(raw.max() - raw.min()), 1e-12)


def _ols_line(x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float, float]:
    slope, intercept = np.polyfit(x, y, 1)
    xs = np.linspace(float(x.min()), float(x.max()), 100)
    res = pearsonr(x, y)
    return xs, slope * xs + intercept, float(res.statistic), float(res.pvalue)


def plot_fig2_empirical_ieeg(emp_human: Dict[str, np.ndarray]) -> plt.Figure:
    """Plot MNI Open iEEG Atlas cortical timescale topography and lobe distributions."""
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4), constrained_layout=True)

    sc = axes[0].scatter(
        emp_human["y"],
        emp_human["z"],
        c=emp_human["log_tau_ms"],
        cmap="viridis",
        s=14,
        alpha=0.75,
        edgecolors="none",
    )
    cbar = fig.colorbar(sc, ax=axes[0], shrink=0.88)
    cbar.set_label(r"$\log_{10}(\tau\;[\mathrm{ms}])$")
    axes[0].set_xlabel("MNI y (Posterior → Anterior, mm)")
    axes[0].set_ylabel("MNI z (mm)")
    axes[0].set_title(f"(a) MNI iEEG Channels (n={len(emp_human['tau_ms'])})")

    lobe_ids = sorted(LOBE_NAMES.keys())
    lobe_data = [emp_human["tau_ms"][emp_human["lobe"] == lid] for lid in lobe_ids]
    bp = axes[1].boxplot(
        lobe_data,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#111111", "linewidth": 1.6},
    )
    for patch, lid in zip(bp["boxes"], lobe_ids):
        patch.set_facecolor(LOBE_COLORS[lid])
        patch.set_alpha(0.75)
    axes[1].set_xticks(range(1, len(lobe_ids) + 1))
    axes[1].set_xticklabels([LOBE_NAMES[lid] for lid in lobe_ids], rotation=20)
    axes[1].set_ylabel(r"Intrinsic timescale $\tau$ (ms)")
    axes[1].set_yscale("log")
    axes[1].set_yticks([5, 10, 20, 40])
    axes[1].yaxis.set_major_formatter(ScalarFormatter())
    axes[1].yaxis.set_minor_formatter(NullFormatter())
    axes[1].set_title("(b) Timescale by Cortical Lobe")

    for lid in lobe_ids:
        mask = emp_human["lobe"] == lid
        axes[2].scatter(
            emp_human["knee_freq"][mask],
            emp_human["exp"][mask],
            s=10,
            alpha=0.45,
            color=LOBE_COLORS[lid],
            label=LOBE_NAMES[lid],
        )
    axes[2].set_xscale("log")
    axes[2].set_xticks([2, 5, 10, 20, 50])
    axes[2].xaxis.set_major_formatter(ScalarFormatter())
    axes[2].xaxis.set_minor_formatter(NullFormatter())
    axes[2].set_xlabel(r"Lorentzian knee frequency $f_k$ (Hz)")
    axes[2].set_ylabel(r"Aperiodic exponent $\chi$")
    axes[2].set_title("(c) Knee Frequency vs. 1/f Exponent")
    axes[2].legend(frameon=False, fontsize=8, markerscale=1.8)
    return fig


def plot_fig3_microarchitecture(emp_features: Dict[str, np.ndarray]) -> plt.Figure:
    """Plot Glasser-180 empirical log10(tau) vs. T1w/T2w myelin and gene expression gPC1."""
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), constrained_layout=True)

    specs = [
        (axes[0], emp_features["t1t2"], "T1w/T2w Myelin Proxy", "(a) Timescale vs. T1w/T2w", "#3b6fb6"),
        (axes[1], emp_features["gpc1"], "Gene Expression PC1 (gPC1)", "(b) Timescale vs. gPC1", "#c44e52"),
    ]
    for ax, xval, xlabel, title, color in specs:
        ax.scatter(xval, emp_features["logtau"], s=24, alpha=0.72, color=color, edgecolors="white", linewidths=0.3)
        xs, ys, r_val, p_val = _ols_line(xval, emp_features["logtau"])
        rho_val = float(spearmanr(xval, emp_features["logtau"]).statistic)
        ax.plot(xs, ys, color="#1f2937", linewidth=1.8, linestyle="--")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(r"$\log_{10}(\tau\;[\mathrm{ms}])$")
        ax.set_title(f"{title}  (r={r_val:+.3f}, ρ={rho_val:+.3f}, p={p_val:.1e}*)")
    fig.suptitle("*Parametric OLS p-values (no spin-null correction)", fontsize=9, y=0.01, color="#555555")
    return fig


def plot_tvb_vs_empirical(
    freqs: np.ndarray,
    psd_sim: np.ndarray,
    fits_sim: Dict[str, np.ndarray],
    h_proxy: np.ndarray,
    emp_features: Dict[str, np.ndarray],
    sweep_slopes: np.ndarray,
    sweep_r: np.ndarray,
    sweep_tau_min: np.ndarray,
    sweep_tau_max: np.ndarray,
) -> plt.Figure:
    """Plot TVB Zerlaut Lorentzian knee fits, hierarchy match, and slope sweep."""
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.6), constrained_layout=True)
    f_mask = (freqs >= 1.5) & (freqs <= 80.0)
    fm = freqs[f_mask]

    # (a) Quintile-averaged unimodal (fast) vs. transmodal (slow) simulated PSDs + Lorentzian fits
    q_lo, q_hi = np.quantile(h_proxy, [0.2, 0.8])
    m_fast = h_proxy <= q_lo
    m_slow = h_proxy >= q_hi
    for mask, grp_lab, col in (
        (m_fast, "Unimodal Q1", "#3b6fb6"),
        (m_slow, "Transmodal Q5", "#c44e52"),
    ):
        mean_psd = np.mean(psd_sim[:, mask], axis=1)
        tau_q, _, _, _, popt_q = fit_lorentzian_knee(freqs, mean_psd, fmin=1.5, fmax=80.0)
        axes[0, 0].loglog(fm, mean_psd[f_mask], color=col, alpha=0.55, linewidth=1.2)
        fit_y = 10.0 ** lorentzian_log10(fm, *popt_q)
        axes[0, 0].loglog(fm, fit_y, color=col, linestyle="--", linewidth=1.8, label=f"{grp_lab} (τ={tau_q:.1f} ms)")
    axes[0, 0].set_xticks([2, 5, 10, 20, 50])
    axes[0, 0].xaxis.set_major_formatter(ScalarFormatter())
    axes[0, 0].xaxis.set_minor_formatter(NullFormatter())
    axes[0, 0].set_xlabel("Frequency (Hz)")
    axes[0, 0].set_ylabel("PSD (a.u./Hz)")
    axes[0, 0].set_title(f"(a) TVB PSDs & Lorentzian Fits (med R²={np.median(fits_sim['r2']):.3f})")
    axes[0, 0].legend(frameon=False, fontsize=9)

    # (b) Simulated log10(tau) vs. cortical hierarchy proxy
    xs, ys, r_val, p_val = _ols_line(h_proxy, fits_sim["log_tau_ms"])
    rho_val = float(spearmanr(h_proxy, fits_sim["log_tau_ms"]).statistic)
    axes[0, 1].scatter(h_proxy, fits_sim["log_tau_ms"], s=28, alpha=0.8, color="#2a9d8f", edgecolors="white", linewidths=0.3)
    axes[0, 1].plot(xs, ys, color="#1f2937", linestyle="--", linewidth=1.8)
    axes[0, 1].set_xlabel("DK-68 Hierarchy Proxy (0=Unimodal → 1=Transmodal)")
    axes[0, 1].set_ylabel(r"Simulated $\log_{10}(\tau\;[\mathrm{ms}])$")
    axes[0, 1].set_title(f"(b) TVB Timescale Hierarchy (r={r_val:+.3f}, ρ={rho_val:+.3f}, p={p_val:.1e})")

    # (c) Parameter sweep over population time-constant slope ΔT
    ax_c = axes[1, 0]
    ax_c.plot(sweep_slopes, sweep_r, "o-", color="#3b6fb6", linewidth=2.0, label="r(hierarchy, log τ)")
    ax_c.set_xlabel(r"Time-constant gradient $\Delta T$ (ms)")
    ax_c.set_ylabel(r"Hierarchy correlation $r$", color="#3b6fb6")
    ax_c.tick_params(axis="y", labelcolor="#3b6fb6")
    ax_c.set_ylim(-0.3, 1.05)
    ax_c2 = ax_c.twinx()
    ax_c2.fill_between(sweep_slopes, sweep_tau_min, sweep_tau_max, color="#e76f51", alpha=0.2, label="Sim τ range")
    ax_c2.axhline(float(emp_features["tau_ms"].min()), color="#6b7280", linestyle=":", linewidth=1.1, label="Emp τ min/max")
    ax_c2.axhline(float(emp_features["tau_ms"].max()), color="#6b7280", linestyle=":", linewidth=1.1)
    ax_c2.set_ylabel(r"$\tau$ min–max span (ms)", color="#c44e52")
    ax_c2.tick_params(axis="y", labelcolor="#c44e52")
    h1, l1 = ax_c.get_legend_handles_labels()
    h2, l2 = ax_c2.get_legend_handles_labels()
    ax_c.legend(
        h1 + h2, l1 + l2, frameon=True, facecolor="white", framealpha=0.88,
        edgecolor="none", fontsize=6.6, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 0.065),
    )
    ax_c.set_title("(c) Graded vs. Homogeneous Time Constants")

    # (d) Distribution comparison: empirical Glasser-180 vs. simulated DK-68
    bins = np.linspace(0.7, 1.9, 20)
    axes[1, 1].hist(emp_features["logtau"], bins=bins, density=True, alpha=0.55, color="#4C72B0", label="Empirical Glasser-180")
    axes[1, 1].hist(fits_sim["log_tau_ms"], bins=bins, density=True, alpha=0.55, color="#e76f51", label="TVB Zerlaut DK-68")
    axes[1, 1].set_xlabel(r"$\log_{10}(\tau\;[\mathrm{ms}])$")
    axes[1, 1].set_ylabel("Probability density")
    axes[1, 1].set_title("(d) Empirical vs. Simulated Timescale Distribution")
    axes[1, 1].legend(frameon=False, fontsize=9)
    return fig

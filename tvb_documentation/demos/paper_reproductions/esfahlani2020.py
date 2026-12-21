# -*- coding: utf-8 -*-
#
# TheVirtualBrain-Scientific Package. This package holds all simulators, and
# analysers necessary to run brain-simulations.
#
# (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
# GPL-3.0-or-later
#
"""Helpers for reproducing Zamani Esfahlani et al. (2020), PNAS 117(45):28393-28401.

Paper: *High-amplitude cofluctuations in cortical activity drive functional connectivity.*
DOI: ``10.1073/pnas.2005531117`` (**CC-BY-NC-ND 4.0** — NO manuscript PDF figures are copied or composed!).
Open data: ``https://github.com/brain-networks/edge-ts`` (``data/ts.mat``, ``hcp200.mat``).
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from scipy.stats import pearsonr
from tvb.analyzers.fcd import compute_sw_fcd, fcd_ks_distance

from .data_utils import cache_dir, ensure_file

EDGE_TS_URL = "https://raw.githubusercontent.com/brain-networks/edge-ts/master/data/ts.mat"
HCP200_URL = "https://raw.githubusercontent.com/brain-networks/edge-ts/master/hcp200.mat"


def _make_synthetic_esfahlani2020() -> Dict[str, object]:
    """Deterministic synthetic fallback mirroring ``(1200, 200)`` fMRI with 16 systems."""
    rng = np.random.default_rng(42)
    n_t, n_nodes = 1200, 200
    labels = np.repeat(np.arange(1, 17, dtype=np.int64), 13)[:n_nodes]
    net_names = [f"Sys{i:02d}" for i in range(1, 17)]
    ts = rng.standard_normal((n_t, n_nodes)) * 0.6
    # Inject sparse high-amplitude system co-fluctuation bursts
    for t0 in (80, 240, 410, 620, 830, 1020):
        burst = np.zeros(n_nodes)
        for s in range(1, 17):
            burst[labels == s] = rng.choice([-1.0, 1.0]) * rng.uniform(1.0, 2.2)
        env = np.exp(-0.5 * ((np.arange(n_t) - t0) / 6.0) ** 2)[:, None]
        ts += env * burst[None, :]
    return {
        "source": "synthetic_fallback",
        "ts": ts,
        "labels": labels,
        "net_names": net_names,
        "tr_s": 0.72,
    }


def _extract_net_names(raw_net: np.ndarray) -> List[str]:
    names: List[str] = []
    for entry in raw_net.ravel():
        val = entry
        while isinstance(val, np.ndarray) and val.size > 0:
            val = val.ravel()[0]
        names.append(str(val))
    return names


def load_esfahlani2020_dataset() -> Dict[str, object]:
    """Download/cache ``brain-networks/edge-ts`` ``ts.mat`` ``(1200, 200)`` and ``hcp200.mat``."""
    try:
        cdir = cache_dir("esfahlani2020")
        p_ts = ensure_file(EDGE_TS_URL, cdir / "ts.mat")
        p_hcp = ensure_file(HCP200_URL, cdir / "hcp200.mat")
        ts = np.asarray(loadmat(p_ts)["ts"], dtype=np.float64)
        hcp = loadmat(p_hcp)
        labels = np.asarray(hcp["lab"], dtype=np.int64).ravel()
        net_names = _extract_net_names(hcp["net"])
        return {
            "source": "github:brain-networks/edge-ts",
            "ts": ts,
            "labels": labels,
            "net_names": net_names,
            "tr_s": 0.72,
        }
    except Exception as exc:  # pragma: no cover - network fallback
        warnings.warn(f"Falling back to synthetic esfahlani2020 dataset: {exc}", RuntimeWarning)
        return _make_synthetic_esfahlani2020()


def zscore_columns(ts: np.ndarray) -> np.ndarray:
    """Column-wise population z-score ``(T, N)`` so mean ETS equals exact Pearson FC."""
    arr = np.asarray(ts, dtype=np.float64)
    mu = arr.mean(axis=0, keepdims=True)
    sd = arr.std(axis=0, keepdims=True)
    return (arr - mu) / np.where(sd > 1e-12, sd, 1.0)


def compute_rss_from_ts(ts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact upper-triangle RSS co-fluctuation amplitude in ``O(T N)`` time."""
    z = zscore_columns(ts)
    z2 = z ** 2
    sum_z2 = z2.sum(axis=1)
    sum_z4 = (z2 ** 2).sum(axis=1)
    rss2 = np.maximum(0.5 * (sum_z2 ** 2 - sum_z4), 0.0)
    return z, np.sqrt(rss2)


def compute_ets_subset(z: np.ndarray, max_edges: int = 1200, seed: int = 42) -> np.ndarray:
    """Compute a representative ``(E, T)`` edge time series subset for carpet visualization."""
    n = z.shape[1]
    iu_i, iu_j = np.triu_indices(n, k=1)
    n_edges = len(iu_i)
    if n_edges > max_edges:
        rng = np.random.default_rng(seed)
        pick = np.sort(rng.choice(n_edges, size=max_edges, replace=False))
        iu_i, iu_j = iu_i[pick], iu_j[pick]
    return (z[:, iu_i] * z[:, iu_j]).T


def _fc_from_frame_indices(z: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Exact mean-ETS functional connectivity restricted to frame subset ``idx``."""
    sub = z[idx]
    return (sub.T @ sub) / max(len(idx), 1)


def compute_fc_reconstruction_curve(
    ts: np.ndarray,
    fractions: Sequence[float] = (0.01, 0.02, 0.05, 0.10, 0.20, 0.30, 0.50, 1.0),
) -> Dict[str, object]:
    """Compute full FC, top-5% FC, bottom-50% FC, and ``r(FC_sub, FC_full)`` across fractions."""
    z, rss = compute_rss_from_ts(ts)
    n_t = z.shape[0]
    order = np.argsort(rss)
    fc_full = _fc_from_frame_indices(z, np.arange(n_t))
    iu = np.triu_indices(z.shape[1], k=1)
    full_vec = fc_full[iu]

    k_top5 = max(1, int(round(0.05 * n_t)))
    k_bot5 = max(1, int(round(0.05 * n_t)))
    k_bot50 = max(1, int(round(0.50 * n_t)))
    fc_top5 = _fc_from_frame_indices(z, order[-k_top5:])
    fc_bot5 = _fc_from_frame_indices(z, order[:k_bot5])
    fc_bot50 = _fc_from_frame_indices(z, order[:k_bot50])

    r_top, r_bot = [], []
    for frac in fractions:
        k = max(1, int(round(float(frac) * n_t)))
        rt = float(pearsonr(_fc_from_frame_indices(z, order[-k:])[iu], full_vec)[0])
        rb = float(pearsonr(_fc_from_frame_indices(z, order[:k])[iu], full_vec)[0])
        r_top.append(rt)
        r_bot.append(rb)
    return {
        "n_t": n_t,
        "rss": rss,
        "rss_peak_ratio": float(rss.max() / max(np.median(rss), 1e-12)),
        "rss_p95_med": float(np.percentile(rss, 95) / max(np.median(rss), 1e-12)),
        "rss_p99_med": float(np.percentile(rss, 99) / max(np.median(rss), 1e-12)),
        "fc_full": fc_full,
        "fc_top5": fc_top5,
        "fc_bot50": fc_bot50,
        "fractions": np.asarray(fractions, dtype=np.float64),
        "r_top": np.asarray(r_top, dtype=np.float64),
        "r_bot": np.asarray(r_bot, dtype=np.float64),
        "r_top5": float(pearsonr(fc_top5[iu], full_vec)[0]),
        "r_bot5": float(pearsonr(fc_bot5[iu], full_vec)[0]),
        "r_bot50": float(pearsonr(fc_bot50[iu], full_vec)[0]),
        "top5_threshold": float(rss[order[-k_top5]]),
    }


def phase_randomize_surrogate(ts: np.ndarray, seed: int = 42, joint: bool = True) -> np.ndarray:
    """Create FFT phase-randomized surrogate.

    When ``joint=True`` (default), a single shared random phase shift per frequency
    bin is applied across all parcels, preserving both power spectra and static FC
    / cross-spectra (Prichard & Theiler 1994). When ``joint=False``, each parcel
    gets an independent phase shift, destroying static FC.
    """
    rng = np.random.default_rng(seed)
    arr = np.asarray(ts, dtype=np.float64)
    n_t, n_nodes = arr.shape
    fft_vals = np.fft.rfft(arr, axis=0)
    n_freq = fft_vals.shape[0]
    phase_shape = (n_freq, 1) if joint else (n_freq, n_nodes)
    rand_phases = np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, size=phase_shape))
    rand_phases[0, :] = 1.0
    if n_t % 2 == 0:
        rand_phases[-1, :] = 1.0
    surr = np.fft.irfft(fft_vals * rand_phases, n=n_t, axis=0)
    return surr


def build_modular_sc_200(
    labels: np.ndarray,
    intra_w: float = 1.0,
    inter_w: float = 0.06,
    seed: int = 42,
) -> np.ndarray:
    """Build a 200-node 16-system modular structural connectome (no FC leakage)."""
    rng = np.random.default_rng(seed)
    same = labels[:, None] == labels[None, :]
    noise = rng.uniform(0.7, 1.3, size=same.shape)
    w = np.where(same, intra_w * noise, inter_w * noise)
    w = 0.5 * (w + w.T)
    np.fill_diagonal(w, 0.0)
    row_sum = w.sum(axis=1, keepdims=True)
    return w / np.where(row_sum > 1e-12, row_sum, 1.0)


def compute_fcd_vector(ts: np.ndarray, window_size: int = 40, window_step: int = 10) -> np.ndarray:
    """Compute sliding-window FCD upper-triangle distribution using ``tvb.analyzers.fcd``."""
    _, fcd_vals = compute_sw_fcd(ts, window_size=window_size, window_step=window_step)
    return fcd_vals


def summarize_model_comparison(
    emp_ts: np.ndarray,
    model_ts_dict: Dict[str, np.ndarray],
    labels: np.ndarray,
    window_size: int = 40,
    window_step: int = 10,
) -> Dict[str, Dict[str, object]]:
    """Compare Empirical, TVB models, and FFT null on ETS/RSS, top-5% FC, and FCD KS."""
    emp_fcd = compute_fcd_vector(emp_ts, window_size=window_size, window_step=window_step)
    same_mask = labels[:, None] == labels[None, :]
    iu = np.triu_indices(len(labels), k=1)
    same_vec = same_mask[iu]

    all_ts = {"Empirical": emp_ts, **model_ts_dict}
    out: Dict[str, Dict[str, object]] = {}
    for name, ts in all_ts.items():
        rec = compute_fc_reconstruction_curve(ts)
        fcd_v = emp_fcd if name == "Empirical" else compute_fcd_vector(ts, window_size=window_size, window_step=window_step)
        ks = 0.0 if name == "Empirical" else float(fcd_ks_distance(emp_fcd, fcd_v))
        fc_top_v = rec["fc_top5"][iu]
        fc_bot_v = rec["fc_bot50"][iu]
        mod_gap = float(np.mean(np.abs(fc_top_v[same_vec])) - np.mean(np.abs(fc_bot_v[same_vec])))
        out[name] = {**rec, "fcd_ks": ks, "fcd_vals": fcd_v, "intra_event_gain": mod_gap}
    return out


def plot_empirical_ets_and_rss(data: Dict[str, object], emp_rec: Dict[str, object]) -> plt.Figure:
    """Original plot of empirical ETS carpet, RSS co-fluctuation trace, and top-5% threshold."""
    z, rss = compute_rss_from_ts(data["ts"])
    order_nodes = np.argsort(data["labels"])
    ets = compute_ets_subset(z[:, order_nodes], max_edges=900, seed=42)
    t_s = np.arange(len(rss)) * float(data["tr_s"])

    fig, axes = plt.subplots(2, 1, figsize=(11.2, 5.4), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]}, constrained_layout=True)
    im = axes[0].imshow(ets, aspect="auto", cmap="RdBu_r", vmin=-3.0, vmax=3.0, extent=[t_s[0], t_s[-1], ets.shape[0], 0])
    axes[0].set_ylabel("Sampled edges (ordered)")
    axes[0].set_title("Empirical Edge Time Series (ETS) — brain-networks/edge-ts")
    plt.colorbar(im, ax=axes[0], fraction=0.015, pad=0.01, label="$z_i(t) z_j(t)$")

    axes[1].plot(t_s, rss, color="#1f78b4", lw=1.0, label="RSS amplitude")
    thresh = emp_rec["top5_threshold"]
    axes[1].axhline(thresh, color="#d95f02", ls="--", lw=1.2, label=f"Top-5% threshold ({thresh:.1f})")
    hi = rss >= thresh
    axes[1].fill_between(t_s, thresh, rss, where=hi, color="#d95f02", alpha=0.4)
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("RSS(t)")
    axes[1].set_title(f"Global Co-Fluctuation RSS (max/median = {emp_rec['rss_peak_ratio']:.2f}×)")
    axes[1].legend(frameon=False, fontsize=8, loc="upper right")
    return fig


def plot_fc_reconstruction_grid(
    summary: Dict[str, Dict[str, object]],
    labels: np.ndarray,
) -> plt.Figure:
    """Original comparison of empirical Full vs Top-5% vs Bottom-50% FC and model curves."""
    order = np.argsort(labels)
    emp = summary["Empirical"]
    fig, axes = plt.subplots(1, 4, figsize=(14.4, 3.5), constrained_layout=True)
    for ax, key, title, cb_lbl in (
        (axes[0], "fc_full", "Empirical Full FC (±0.80)", "Pearson r"),
        (axes[1], "fc_top5", f"Top-5% Events (r={emp['r_top5']:.3f}; auto scale)", "Mean ETS $e_{ij} = z_i z_j$"),
        (axes[2], "fc_bot50", f"Bottom-50% Frames (r={emp['r_bot50']:.3f}; auto scale)", "Mean ETS $e_{ij} = z_i z_j$"),
    ):
        mat = emp[key][np.ix_(order, order)]
        vlim = 0.8 if key == "fc_full" else float(max(0.25, np.percentile(np.abs(mat), 98)))
        im = ax.imshow(mat, cmap="RdBu_r", vmin=-vlim, vmax=vlim)
        ax.set_title(title)
        ax.set_xlabel("Parcel (system order)")
        ax.set_ylabel("Parcel (system order)")
        plt.colorbar(im, ax=ax, fraction=0.046, label=cb_lbl)

    pal = {
        "Empirical": "#000000",
        "SupHopf (critical)": "#d95f02",
        "ReducedWongWang + BOLD": "#1b9e77",
        "Linear (stationary null)": "#7570b3",
        "FFT Surrogate (joint)": "#2b8cbe",
        "FFT Surrogate (indep.)": "#888888",
    }
    for name, info in summary.items():
        col = pal.get(name, "#333333")
        axes[3].plot(info["fractions"] * 100.0, info["r_top"], "-o", ms=3.5, lw=1.7, color=col, label=name)
    axes[3].set_xlabel("Retained top-RSS frames (%)")
    axes[3].set_ylabel("Pearson $r(\\mathrm{FC}_{\\mathrm{top}}, \\mathrm{FC}_{\\mathrm{full}})$")
    axes[3].set_title("FC Reconstruction vs Event Fraction")
    axes[3].set_ylim(0.0, 1.03)
    axes[3].legend(frameon=False, fontsize=7.0, loc="lower right")
    return fig


def plot_rss_tails_and_fcd(summary: Dict[str, Dict[str, object]]) -> plt.Figure:
    """Plot normalized RSS heavy-tail CCDF, peak ratio, and FCD KS distance across models."""
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.6), constrained_layout=True)
    pal = {
        "Empirical": "#000000",
        "SupHopf (critical)": "#d95f02",
        "ReducedWongWang + BOLD": "#1b9e77",
        "Linear (stationary null)": "#7570b3",
        "FFT Surrogate (joint)": "#2b8cbe",
        "FFT Surrogate (indep.)": "#888888",
    }
    for name, info in summary.items():
        norm_rss = np.sort(info["rss"] / max(np.median(info["rss"]), 1e-12))
        ccdf = 1.0 - np.arange(len(norm_rss)) / max(len(norm_rss), 1)
        axes[0].semilogy(norm_rss, ccdf, lw=1.8, color=pal.get(name, "#333333"), label=name)
    axes[0].set_xlabel("Normalized RSS / median(RSS)")
    axes[0].set_ylabel("Tail probability $P(\\mathrm{RSS} \\geq x)$")
    axes[0].set_title("Heavy-Tailed Event Distribution")
    axes[0].legend(frameon=False, fontsize=7.0)

    names = list(summary.keys())
    cols = [pal.get(n, "#333333") for n in names]
    ratios = [summary[n]["rss_p95_med"] for n in names]
    axes[1].bar(np.arange(len(names)), ratios, color=cols, alpha=0.88)
    axes[1].set_xticks(np.arange(len(names)), [n.replace("FFT Surrogate ", "FFT ") for n in names], rotation=22, ha="right", fontsize=7.5)
    axes[1].set_ylabel("RSS p95 / median")
    axes[1].set_title("Tail Burst Ratio (T-robust)")

    mod_names = [n for n in names if n != "Empirical"]
    ks_vals = [summary[n]["fcd_ks"] for n in mod_names]
    m_cols = [pal.get(n, "#333333") for n in mod_names]
    axes[2].bar(np.arange(len(mod_names)), ks_vals, color=m_cols, alpha=0.88)
    axes[2].set_xticks(np.arange(len(mod_names)), [n.replace("FFT Surrogate ", "FFT ") for n in mod_names], rotation=22, ha="right", fontsize=7.5)
    axes[2].set_ylabel("FCD KS distance vs Empirical")
    axes[2].set_title("Dynamic FC Fit (fcd_ks_distance)")
    return fig

# -*- coding: utf-8 -*-
#
# TheVirtualBrain-Scientific Package. This package holds all simulators, and
# analysers necessary to run brain-simulations.
#
# (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
# GPL-3.0-or-later
#
"""Helpers for reproducing Martínez-Molina et al. (2024), Network Neuroscience 8(1):158-177.

Paper: *The evolution of whole-brain turbulent dynamics during recovery from traumatic brain injury.*
DOI: ``10.1162/netn_a_00346`` (CC-BY 4.0).
Code/data: ``https://github.com/noechan/TBI_ON_turbu_Hopf`` (CC-BY-NC 4.0, compact raw files only)
and OpenNeuro ``ds000220`` metadata (CC0).
Distance/SC pairing: Schaefer-400 ``hcp_group_mtrx-400.mat`` from ``brain-networks/local_scfc`` (CC-BY 4.0).
"""

from __future__ import annotations

import csv
import json
import warnings
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal
from scipy.io import loadmat
from tvb.analyzers.fcd import compute_fc
from tvb.analyzers.waves import (
    amplitude_turbulence,
    cross_scale_information_cascade,
    information_cascade,
    local_kuramoto_order,
)

from .data_utils import cache_dir, ensure_file

TBI_RAW_BASE = "https://raw.githubusercontent.com/noechan/TBI_ON_turbu_Hopf/main"
DS000220_BASE = "https://s3.amazonaws.com/openneuro.org/ds000220"
SCHAEFER400_MAT_URL = "https://raw.githubusercontent.com/brain-networks/local_scfc/main/data/hcp_group_mtrx-400.mat"


def parse_participants_tsv(path) -> Dict[str, object]:
    """Parse OpenNeuro ``ds000220`` ``participants.tsv`` using stdlib ``csv``."""
    tbi_rows: List[Dict[str, str]] = []
    hc_rows: List[Dict[str, str]] = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            pid = row.get("participant_id", "")
            if "tbi" in pid:
                tbi_rows.append(row)
            elif "control" in pid:
                hc_rows.append(row)
    m1 = [float(r["months_injury_time1"]) for r in tbi_rows if r.get("months_injury_time1") not in ("", "N/A")]
    m12 = [float(r["months_time1_time2"]) for r in tbi_rows if r.get("months_time1_time2") not in ("", "N/A")]
    m23 = [float(r["months_time2_time3"]) for r in tbi_rows if r.get("months_time2_time3") not in ("", "N/A")]
    return {
        "n_tbi": len(tbi_rows),
        "n_hc": len(hc_rows),
        "mean_mo_tp1": float(np.mean(m1)) if m1 else 3.0,
        "mean_mo_tp2": float(np.mean(m1) + np.mean(m12)) if (m1 and m12) else 6.0,
        "mean_mo_tp3": float(np.mean(m1) + np.mean(m12) + np.mean(m23)) if (m1 and m12 and m23) else 12.0,
    }


def _extract_cell_ts(mat_path, col_idx: int = 0) -> List[np.ndarray]:
    """Extract non-empty ``(T, N)`` arrays from MATLAB cell array ``tseries``."""
    mat = loadmat(mat_path)
    cells = mat["tseries"]
    out: List[np.ndarray] = []
    for r in range(cells.shape[0]):
        arr = np.asarray(cells[r, col_idx], dtype=np.float64)
        if arr.size == 0:
            continue
        if arr.shape[0] == 400 and arr.shape[1] != 400:
            arr = arr.T
        out.append(arr)
    return out


def diagnose_schaefer400_alignment(
    hc_ts_list: Sequence[np.ndarray],
    fc_ref: np.ndarray,
) -> Dict[str, float]:
    """Compare homotopic (i, i+200) FC and global FC correlation to detect parcel misalignment."""
    n = fc_ref.shape[0]
    half = n // 2
    iu = np.triu_indices(n, k=1)
    fc_emp = np.tanh(
        np.mean([np.arctanh(np.clip(compute_fc(ts), -0.999999, 0.999999)) for ts in hc_ts_list], axis=0)
    )
    np.fill_diagonal(fc_emp, 1.0)
    emp_homo = float(np.mean([fc_emp[i, i + half] for i in range(half)]))
    ref_homo = float(np.mean([fc_ref[i, i + half] for i in range(half)]))
    emp_glob = float(fc_emp[iu].mean())
    ref_glob = float(fc_ref[iu].mean())
    r_val = float(np.corrcoef(fc_emp[iu], fc_ref[iu])[0, 1])
    return {
        "emp_homo": emp_homo,
        "emp_global": emp_glob,
        "ref_homo": ref_homo,
        "ref_global": ref_glob,
        "r_fc_grp_ref": r_val,
        "is_aligned": bool(emp_homo > 2.0 * max(emp_glob, 1e-6) and r_val > 0.4),
    }


def _make_synthetic_martinez_molina2024() -> Dict[str, object]:
    """Deterministic synthetic fallback mirroring Schaefer-400 longitudinal TBI fMRI."""
    rng = np.random.default_rng(42)
    n_parcels, n_tr, n_sub = 400, 144, 6
    coords = rng.uniform(-60.0, 60.0, size=(n_parcels, 3))
    diff = coords[:, None, :] - coords[None, :, :]
    dist = np.sqrt(np.sum(diff ** 2, axis=-1))
    sc = np.exp(-0.08 * dist)
    np.fill_diagonal(sc, 0.0)
    t = np.arange(n_tr) * 2.0
    groups: Dict[str, List[np.ndarray]] = {}
    for gname, coh in (("HC", 0.70), ("TBI_3mo", 0.35), ("TBI_6mo", 0.50), ("TBI_12mo", 0.58)):
        subs = []
        for _ in range(n_sub):
            phase0 = rng.uniform(0.0, 2.0 * np.pi)
            glob = np.sin(2.0 * np.pi * 0.03 * t + phase0)[:, None]
            local = rng.standard_normal((n_tr, n_parcels))
            subs.append(coh * glob + (1.0 - coh) * local)
        groups[gname] = subs
    return {
        "source": "synthetic_fallback",
        "groups": groups,
        "dist_mm": dist,
        "sc_emp": sc,
        "fc_ref": sc,
        "alignment": {"emp_homo": 0.0, "emp_global": 0.0, "ref_homo": 0.0, "ref_global": 0.0, "r_fc_grp_ref": 0.0, "is_aligned": False},
        "participants": {"n_tbi": 14, "n_hc": 12, "mean_mo_tp1": 2.9, "mean_mo_tp2": 6.0, "mean_mo_tp3": 11.7},
        "dataset_name": "Cost Analysis TBI (synthetic fallback)",
        "tr_s": 2.0,
    }


def load_martinez_molina2024_dataset() -> Dict[str, object]:
    """Download/cache compact ``TBI_ON_turbu_Hopf`` Schaefer-400 files and ``ds000220`` metadata."""
    try:
        cdir = cache_dir("martinez_molina2024")
        p_hc = ensure_file(f"{TBI_RAW_BASE}/time-series/tseries_openneuro_hc_tp1_sch400.mat", cdir / "tseries_openneuro_hc_tp1_sch400.mat")
        p_tbi = ensure_file(f"{TBI_RAW_BASE}/time-series/tseries_openneuro_tbi_tp123_sch400.mat", cdir / "tseries_openneuro_tbi_tp123_sch400.mat")
        p_dd = ensure_file(f"{DS000220_BASE}/dataset_description.json", cdir / "dataset_description.json")
        p_pt = ensure_file(f"{DS000220_BASE}/participants.tsv", cdir / "participants.tsv")
        sc_dir = cache_dir("zamani_esfahlani2022")
        p_sc = ensure_file(SCHAEFER400_MAT_URL, sc_dir / "hcp_group_mtrx-400.mat")

        sc_mat = loadmat(p_sc)
        dist = np.asarray(sc_mat["d"], dtype=np.float64)
        sc_emp = np.asarray(sc_mat["sc"], dtype=np.float64)
        fc_ref = np.asarray(sc_mat["fc"], dtype=np.float64)
        np.fill_diagonal(dist, 0.0)
        np.fill_diagonal(sc_emp, 0.0)
        dd = json.loads(p_dd.read_text(encoding="utf-8", errors="replace"))
        groups = {
            "HC": _extract_cell_ts(p_hc, col_idx=0),
            "TBI_3mo": _extract_cell_ts(p_tbi, col_idx=0),
            "TBI_6mo": _extract_cell_ts(p_tbi, col_idx=1),
            "TBI_12mo": _extract_cell_ts(p_tbi, col_idx=2),
        }
        alignment = diagnose_schaefer400_alignment(groups["HC"], fc_ref)
        if not alignment["is_aligned"]:
            warnings.warn(
                f"Schaefer-400 parcel ordering mismatch detected between OpenNeuro .mat and "
                f"hcp_group_mtrx-400.mat (homotopic FC={alignment['emp_homo']:.3f} vs "
                f"{alignment['ref_homo']:.3f}; r={alignment['r_fc_grp_ref']:.3f}). "
                f"Distance-kernel metrics on OpenNeuro TS are exploratory until aligned.",
                RuntimeWarning,
            )
        return {
            "source": "github:noechan/TBI_ON_turbu_Hopf + openneuro:ds000220 + brain-networks/local_scfc",
            "groups": groups,
            "dist_mm": dist,
            "sc_emp": sc_emp,
            "fc_ref": fc_ref,
            "alignment": alignment,
            "participants": parse_participants_tsv(p_pt),
            "dataset_name": dd.get("Name", "Cost Analysis TBI"),
            "tr_s": 2.0,
        }
    except Exception as exc:  # pragma: no cover - network fallback
        warnings.warn(f"Falling back to synthetic martinez_molina2024 dataset: {exc}", RuntimeWarning)
        return _make_synthetic_martinez_molina2024()


def bandpass_hilbert_phase(
    ts: np.ndarray,
    tr_s: float = 2.0,
    flp: float = 0.008,
    fhi: float = 0.08,
) -> np.ndarray:
    """2nd-order Butterworth bandpass (0.008–0.08 Hz) and Hilbert instantaneous phase ``(T, N)``."""
    arr = np.asarray(ts, dtype=np.float64)
    arr = arr - arr.mean(axis=0, keepdims=True)
    fnq = 1.0 / (2.0 * float(tr_s))
    b, a = signal.butter(2, [flp / fnq, fhi / fnq], btype="bandpass")
    filt = signal.filtfilt(b, a, arr, axis=0)
    return np.angle(signal.hilbert(filt, axis=0))


def compute_peak_frequencies(ts_list: Sequence[np.ndarray], tr_s: float = 2.0) -> np.ndarray:
    """Compute narrowband mean peak oscillation frequency (Hz) per parcel across subjects."""
    fs = 1.0 / float(tr_s)
    psd_sum = None
    freqs = None
    for ts in ts_list:
        arr = ts - ts.mean(axis=0, keepdims=True)
        freqs, pxx = signal.welch(arr, fs=fs, nperseg=min(64, arr.shape[0]), axis=0)
        psd_sum = pxx if psd_sum is None else psd_sum + pxx
    psd_mean = psd_sum / max(len(ts_list), 1)
    mask = (freqs >= 0.008) & (freqs <= 0.08)
    idx = np.argmax(psd_mean[mask], axis=0)
    return freqs[mask][idx]


def compute_fc_distance_curve(
    fc: np.ndarray,
    dist_mm: np.ndarray,
    n_bins: int = 20,
    max_dist: float | None = None,
    edges: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute binned mean FC vs Euclidean distance (matching empirical ``corrfcn``)."""
    iu = np.triu_indices(fc.shape[0], k=1)
    d_vals = dist_mm[iu]
    f_vals = fc[iu]
    if edges is None:
        d_max = float(np.percentile(d_vals, 98)) if max_dist is None else float(max_dist)
        edges = np.linspace(0.0, d_max, n_bins + 1)
    else:
        edges = np.asarray(edges, dtype=np.float64)
        n_bins = len(edges) - 1
    centers = 0.5 * (edges[:-1] + edges[1:])
    curve = np.full(n_bins, np.nan, dtype=np.float64)
    for i in range(n_bins):
        m = (d_vals >= edges[i]) & (d_vals < edges[i + 1])
        if np.any(m):
            curve[i] = float(np.mean(f_vals[m]))
    return centers, curve


def compute_empirical_turbulence(
    data: Dict[str, object],
    lambdas: Sequence[float] = (0.27, 0.21, 0.15, 0.09, 0.06, 0.03),
    lam_ref: float = 0.09,
) -> Dict[str, object]:
    """Evaluate TVB ``amplitude_turbulence``, same-scale autocorr, and ``cross_scale_information_cascade``."""
    dist_mm = data["dist_mm"]
    tr_s = float(data["tr_s"])
    lam_arr = np.asarray(lambdas, dtype=np.float64)
    lam_tuple = tuple(float(x) for x in lam_arr)
    results: Dict[str, Dict[str, object]] = {}
    iu_full = np.triu_indices(dist_mm.shape[0], k=1)
    shared_edges = np.linspace(0.0, float(np.percentile(dist_mm[iu_full], 98)), 21)
    for gname, ts_list in data["groups"].items():
        turb_mat = np.zeros((len(ts_list), len(lam_arr)), dtype=np.float64)
        rloc_means = np.zeros((len(ts_list), len(lam_arr)), dtype=np.float64)
        autocorr_vals = np.zeros(len(ts_list), dtype=np.float64)
        cascade_vals = np.zeros(len(ts_list), dtype=np.float64)
        fc_z_sum = np.zeros((dist_mm.shape[0], dist_mm.shape[0]), dtype=np.float64)
        for s_idx, ts in enumerate(ts_list):
            phases = bandpass_hilbert_phase(ts, tr_s=tr_s)
            cs_res = cross_scale_information_cascade(
                phases, dist_mm, lambdas=lam_tuple, lags=(1, 2, 3), zero_diagonal=True, is_phase=True
            )
            for l_idx, r_loc in enumerate(cs_res["r_local"]):
                turb_mat[s_idx, l_idx] = float(np.std(r_loc))
                rloc_means[s_idx, l_idx] = float(np.mean(r_loc))
            # Match lam_ref across empirical & simulated TVB information_cascade (same-scale autocorr)
            ic_lags = information_cascade(
                phases, dist_mm, lags=(1, 2, 3), lam=lam_ref, zero_diagonal=True, is_phase=True
            )
            autocorr_vals[s_idx] = float(np.mean(ic_lags))
            cascade_vals[s_idx] = float(cs_res["cascade_mean"])
            fc_z_sum += np.arctanh(np.clip(compute_fc(ts), -0.999999, 0.999999))
        fc_mean = np.tanh(fc_z_sum / max(len(ts_list), 1))
        np.fill_diagonal(fc_mean, 1.0)
        centers, fc_curve = compute_fc_distance_curve(fc_mean, dist_mm, edges=shared_edges)
        results[gname] = {
            "turb_mat": turb_mat,
            "rloc_means": rloc_means,
            "autocorr": autocorr_vals,
            "cascade": cascade_vals,
            "fc_mean": fc_mean,
            "fc_dist_edges": shared_edges,
            "fc_dist_centers": centers,
            "fc_dist_curve": fc_curve,
            "f_diff": compute_peak_frequencies(ts_list, tr_s=tr_s),
        }
    return {"lambdas": lam_arr, "lam_ref": float(lam_ref), "groups": results}


def build_edr_connectome(
    dist_mm: np.ndarray,
    sc_emp: np.ndarray,
    lam: float = 0.18,
    long_range_quantile: float = 0.92,
) -> np.ndarray:
    """Build EDR + long-range structural exception matrix max-normalized to ``0.2``."""
    c = np.exp(-float(lam) * dist_mm)
    np.fill_diagonal(c, 0.0)
    nz = sc_emp[sc_emp > 0]
    if nz.size > 0:
        thresh = float(np.quantile(nz, long_range_quantile))
        mask = sc_emp >= thresh
        c[mask] = np.maximum(c[mask], sc_emp[mask])
    np.fill_diagonal(c, 0.0)
    return c / max(float(c.max()), 1e-12) * 0.2


def score_hopf_g_sweep(
    traces_x: np.ndarray,
    g_values: np.ndarray,
    dist_sub: np.ndarray,
    emp_groups: Dict[str, Dict[str, object]],
    *,
    fc_ref_sub: np.ndarray | None = None,
    lambdas: Sequence[float] = (0.27, 0.21, 0.15, 0.09, 0.06, 0.03),
    lam_ref: float = 0.09,
    tr_s: float = 2.0,
    n_seeds: int = 1,
) -> Dict[str, object]:
    """Score simulated ``SupHopf`` traces on turbulence, cross-scale cascade, and aligned FC fit."""
    kern = np.exp(-float(lam_ref) * dist_sub)
    np.fill_diagonal(kern, 0.0)
    lam_tuple = tuple(float(x) for x in lambdas)
    lam_idx = int(np.argmin(np.abs(np.asarray(lam_tuple) - float(lam_ref))))
    n_g = len(g_values)
    turb = np.zeros(n_g, dtype=np.float64)
    turb_sem = np.zeros(n_g, dtype=np.float64)
    sync_mean = np.zeros(n_g, dtype=np.float64)
    cascade = np.zeros(n_g, dtype=np.float64)
    cascade_sem = np.zeros(n_g, dtype=np.float64)
    autocorr = np.zeros(n_g, dtype=np.float64)
    fc_curves: List[np.ndarray] = []
    centers = None
    first_emp = next(iter(emp_groups.values()), {})
    shared_edges = first_emp.get("fc_dist_edges")

    for idx in range(n_g):
        if n_seeds > 1 and traces_x.shape[0] == n_g * n_seeds:
            seed_traces = traces_x[idx * n_seeds : (idx + 1) * n_seeds]
        elif traces_x.ndim == 4:
            seed_traces = traces_x[idx]
        else:
            seed_traces = traces_x[idx : idx + 1]
        t_vals, s_vals, c_vals, a_vals = [], [], [], []
        fc_z_sum = None
        for ts_raw in seed_traces:
            ts = np.asarray(ts_raw, dtype=np.float64)
            phases = bandpass_hilbert_phase(ts, tr_s=tr_s)
            t_vals.append(amplitude_turbulence(phases, kern, is_phase=True))
            s_vals.append(float(np.mean(local_kuramoto_order(phases, kern, zero_diagonal=True))))
            cs_res = cross_scale_information_cascade(
                phases, dist_sub, lambdas=lam_tuple, lags=(1, 2, 3), zero_diagonal=True, is_phase=True
            )
            c_vals.append(float(cs_res["cascade_mean"]))
            a_vals.append(
                float(np.mean(information_cascade(phases, dist_sub, lags=(1, 2, 3), lam=lam_ref, zero_diagonal=True, is_phase=True)))
            )
            fc_s = np.clip(compute_fc(ts), -0.999999, 0.999999)
            fc_z_sum = np.arctanh(fc_s) if fc_z_sum is None else fc_z_sum + np.arctanh(fc_s)
        k_s = len(t_vals)
        turb[idx] = float(np.mean(t_vals))
        turb_sem[idx] = float(np.std(t_vals, ddof=1) / np.sqrt(k_s)) if k_s > 1 else 0.0
        sync_mean[idx] = float(np.mean(s_vals))
        cascade[idx] = float(np.mean(c_vals))
        cascade_sem[idx] = float(np.std(c_vals, ddof=1) / np.sqrt(k_s)) if k_s > 1 else 0.0
        autocorr[idx] = float(np.mean(a_vals))
        fc_sim = np.tanh(fc_z_sum / max(k_s, 1))
        np.fill_diagonal(fc_sim, 1.0)
        centers, curve = compute_fc_distance_curve(fc_sim, dist_sub, edges=shared_edges)
        fc_curves.append(curve)

    fc_curve_arr = np.stack(fc_curves, axis=0)
    # Aligned HCP-400 FC-distance reference curve (avoids fitting misaligned OpenNeuro curves)
    ref_fc_curve = None
    best_ref_idx: int | None = None
    ref_rmse = np.full(n_g, np.nan, dtype=np.float64)
    has_valid_ref = False
    if fc_ref_sub is not None:
        _, cand_ref_curve = compute_fc_distance_curve(fc_ref_sub, dist_sub, edges=shared_edges)
        if np.any(np.isfinite(cand_ref_curve)):
            rmse_vals = []
            for i in range(n_g):
                diff2 = (fc_curve_arr[i] - cand_ref_curve) ** 2
                rmse_vals.append(float(np.sqrt(np.nanmean(diff2))) if np.any(np.isfinite(diff2)) else float("nan"))
            ref_rmse = np.array(rmse_vals, dtype=np.float64)
            if np.any(np.isfinite(ref_rmse)):
                ref_fc_curve = cand_ref_curve
                best_ref_idx = int(np.nanargmin(ref_rmse))
                has_valid_ref = True

    # Match group working points to empirical turbulence (and aligned hcp400 FC-distance fit for HC)
    best_g: Dict[str, Tuple[int, float]] = {}
    for gname, info in emp_groups.items():
        emp_turb = float(np.asarray(info["turb_mat"], dtype=np.float64)[:, lam_idx].mean())
        turb_err = np.abs(turb - emp_turb) / max(float(np.ptp(turb)), 1e-6)
        if has_valid_ref and gname == "HC":
            ref_span = float(np.nanmax(ref_rmse) - np.nanmin(ref_rmse))
            fc_err = ref_rmse / max(ref_span, 1e-6)
            combined_err = 0.5 * turb_err + 0.5 * fc_err
            bi = int(np.nanargmin(combined_err)) if np.any(np.isfinite(combined_err)) else int(np.argmin(turb_err))
        else:
            bi = int(np.argmin(turb_err))
        best_g[gname] = (bi, float(g_values[bi]))

    return {
        "g_values": g_values,
        "turb": turb,
        "turb_sem": turb_sem,
        "sync_mean": sync_mean,
        "cascade": cascade,
        "cascade_sem": cascade_sem,
        "autocorr": autocorr,
        "fc_dist_centers": centers,
        "fc_dist_curves": fc_curve_arr,
        "ref_fc_curve": ref_fc_curve,
        "ref_rmse": ref_rmse,
        "best_ref": (best_ref_idx, float(g_values[best_ref_idx])) if best_ref_idx is not None else (None, float("nan")),
        "best_g": best_g,
    }


def compute_perturbation_reactivity(
    base_traces: np.ndarray,
    pert_traces: np.ndarray,
    eps: float,
    labels: Sequence[str],
    *,
    hub_indices: np.ndarray | None = None,
) -> Dict[str, Dict[str, object]]:
    """Compute whole-brain reactivity and non-hub recruitment ratio under sustained forcing."""
    out: Dict[str, Dict[str, object]] = {}
    n_nodes = base_traces.shape[-1]
    non_hub = np.setdiff1d(np.arange(n_nodes), hub_indices) if hub_indices is not None else None
    for idx, lbl in enumerate(labels):
        diff = np.asarray(pert_traces[idx]) - np.asarray(base_traces[idx])
        curve = np.sqrt(np.mean((diff / float(eps)) ** 2, axis=1))
        entry: Dict[str, object] = {
            "curve": curve,
            "mean_reactivity": float(np.mean(curve)),
            "peak_reactivity": float(np.max(curve)),
        }
        if hub_indices is not None and non_hub is not None and non_hub.size > 0:
            hub_rms = np.sqrt(np.mean(diff[:, hub_indices] ** 2, axis=1))
            nh_rms = np.sqrt(np.mean(diff[:, non_hub] ** 2, axis=1))
            spread = nh_rms / np.maximum(hub_rms, 1e-9)
            entry["hub_rms"] = float(np.mean(hub_rms))
            entry["nonhub_rms"] = float(np.mean(nh_rms))
            entry["spread_curve"] = spread
            entry["mean_spread_ratio"] = float(np.mean(spread))
            entry["peak_spread_ratio"] = float(np.max(spread))
        out[lbl] = entry
    return out


def plot_empirical_turbulence(emp: Dict[str, object]) -> plt.Figure:
    """Plot empirical Schaefer-400 turbulence vs scale, cascade recovery, and FC-distance decay."""
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 3.8), constrained_layout=True)
    order = ("HC", "TBI_3mo", "TBI_6mo", "TBI_12mo")
    colors = {"HC": "#1b9e77", "TBI_3mo": "#d95f02", "TBI_6mo": "#7570b3", "TBI_12mo": "#e7298a"}
    labels = {"HC": "HC", "TBI_3mo": "TBI 3 mo", "TBI_6mo": "TBI 6 mo", "TBI_12mo": "TBI 12 mo"}
    lams = emp["lambdas"]
    for g in order:
        tm = emp["groups"][g]["turb_mat"]
        mu = tm.mean(axis=0)
        sem = tm.std(axis=0) / np.sqrt(max(tm.shape[0], 1))
        axes[0].plot(lams, mu, "-o", color=colors[g], lw=1.9, ms=4, label=labels[g])
        axes[0].fill_between(lams, mu - sem, mu + sem, color=colors[g], alpha=0.14)
    axes[0].set_xlabel("Spatial decay $\\lambda$ (mm$^{-1}$)")
    axes[0].set_ylabel("Amplitude turbulence std($R_\\lambda$)")
    axes[0].set_title("Empirical Turbulence Across Scales")
    axes[0].legend(frameon=False, fontsize=8)

    cas_means = [emp["groups"][g]["cascade"].mean() for g in order]
    cas_sems = [emp["groups"][g]["cascade"].std() / np.sqrt(max(len(emp["groups"][g]["cascade"]), 1)) for g in order]
    axes[1].bar(np.arange(len(order)), cas_means, yerr=cas_sems, color=[colors[g] for g in order], alpha=0.88, capsize=4)
    axes[1].set_xticks(np.arange(len(order)), [labels[g] for g in order])
    axes[1].set_ylim(max(0.0, min(cas_means) - 0.12), min(1.0, max(cas_means) + 0.12))
    axes[1].set_ylabel("Cross-scale info cascade (lags 1–3)")
    axes[1].set_title("Cross-Scale Cascade (Exploratory)")

    for g in order:
        axes[2].plot(
            emp["groups"][g]["fc_dist_centers"],
            emp["groups"][g]["fc_dist_curve"],
            color=colors[g],
            lw=1.9,
            label=labels[g],
        )
    axes[2].set_xlabel("Euclidean distance (mm)")
    axes[2].set_ylabel("Mean empirical FC")
    axes[2].set_title("Empirical FC–Distance Decay")
    axes[2].legend(frameon=False, fontsize=8)
    return fig


def plot_hopf_sweep_and_reactivity(
    sw_scores: Dict[str, object],
    emp: Dict[str, object],
    reactivity: Dict[str, Dict[str, object]],
    dt_out_s: float = 2.0,
) -> plt.Figure:
    """Plot ``SupHopf`` G-sweep turbulence/cross-scale cascade, aligned FC fit, and sustained forcing."""
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.9), constrained_layout=True)
    gv = sw_scores["g_values"]
    l1 = axes[0].plot(gv, sw_scores["turb"], "-o", color="#d95f02", lw=2.0, ms=4.0, label="Turbulence std($R_\\lambda$)")
    if "turb_sem" in sw_scores:
        axes[0].fill_between(gv, sw_scores["turb"] - sw_scores["turb_sem"], sw_scores["turb"] + sw_scores["turb_sem"], color="#d95f02", alpha=0.14)
    axes[0].set_xlabel("Global coupling $G$")
    axes[0].set_ylabel("Amplitude turbulence", color="#d95f02")
    ax0_r = axes[0].twinx()
    l2 = ax0_r.plot(gv, sw_scores["cascade"], "--s", color="#1b9e77", lw=1.7, ms=3.8, label="Cross-scale cascade")
    if "cascade_sem" in sw_scores:
        ax0_r.fill_between(gv, sw_scores["cascade"] - sw_scores["cascade_sem"], sw_scores["cascade"] + sw_scores["cascade_sem"], color="#1b9e77", alpha=0.14)
    ax0_r.set_ylabel("Cross-scale info cascade (lags 1–3)", color="#1b9e77")
    lines = l1 + l2
    axes[0].legend(lines, [ln.get_label() for ln in lines], frameon=False, fontsize=7.4, loc="best")
    axes[0].set_title("TVB SupHopf $G$-Sweep (Matched Metric)")

    c = sw_scores["fc_dist_centers"]
    if sw_scores.get("ref_fc_curve") is not None:
        axes[1].plot(c, sw_scores["ref_fc_curve"], color="#1d4ed8", lw=2.2, label="Aligned HCP-400 FC")
    axes[1].plot(emp["groups"]["HC"]["fc_dist_centers"], emp["groups"]["HC"]["fc_dist_curve"], color="#1b9e77", lw=1.3, alpha=0.45, ls=":", label="HC OpenNeuro (explor.)")
    bi_ref, g_ref = sw_scores.get("best_ref", sw_scores["best_g"]["HC"])
    bi_hc, g_hc = sw_scores["best_g"]["HC"]
    if bi_ref is not None:
        axes[1].plot(c, sw_scores["fc_dist_curves"][bi_ref], "--", color="#dc2626", lw=1.9, label=f"Sim G={g_ref:.2f} (best HCP fit)")
    if bi_hc != bi_ref:
        axes[1].plot(c, sw_scores["fc_dist_curves"][bi_hc], "-.", color="#1b9e77", lw=1.5, label=f"Sim G={g_hc:.2f} (HC turb+FC)")
    axes[1].set_xlabel("Euclidean distance (mm)")
    axes[1].set_ylabel("Mean FC")
    axes[1].set_title("Aligned HCP-400 vs. TVB SupHopf FC")
    axes[1].legend(frameon=False, fontsize=7.2)

    pal = {"HC": "#1b9e77", "TBI_3mo": "#d95f02", "TBI_6mo": "#7570b3", "TBI_12mo": "#e7298a"}
    fallback_colors = plt.cm.viridis(np.linspace(0.15, 0.88, max(len(reactivity), 1)))
    has_spread = all("spread_curve" in info for info in reactivity.values())
    for idx, (lbl, info) in enumerate(reactivity.items()):
        y_arr = info["spread_curve"] if has_spread else info["curve"]
        t_axis = np.arange(len(y_arr)) * float(dt_out_s)
        col = pal.get(lbl, fallback_colors[idx])
        val = info["mean_spread_ratio"] if has_spread else info["mean_reactivity"]
        axes[2].plot(t_axis, y_arr, lw=2.0, color=col, label=f"{lbl} (mean={val:.3f})")
    axes[2].set_xlabel("Time during sustained forcing (s)")
    axes[2].set_ylabel(r"Recruited ratio $\|\Delta x_{\mathrm{nonhub}}\| / \|\Delta x_{\mathrm{hub}}\|$" if has_spread else r"Reactivity $\|\Delta x(t)\| / \varepsilon$")
    axes[2].set_title("Sustained Hub-Forcing Recruitment" if has_spread else "In Silico Perturbation Reactivity")
    if has_spread:
        ymax = max(float(np.max(info["spread_curve"])) for info in reactivity.values())
        axes[2].set_ylim(0.0, ymax * 1.32)
        axes[2].legend(frameon=False, fontsize=6.9, ncol=2, loc="upper center")
    else:
        axes[2].legend(frameon=False, fontsize=7.3)
    return fig

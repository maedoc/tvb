# -*- coding: utf-8 -*-
#
# TheVirtualBrain-Scientific Package. This package holds all simulators, and
# analysers necessary to run brain-simulations. You can use it stand alone or
# in conjunction with TheVirtualBrain-Framework Package.
#
# (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
# GPL-3.0-or-later
#
"""F-TRACT heterogeneous axonal conduction delay loader and plots (Lemarechal et al. 2022).

Paper: Lemarechal, J.-D., Jedynak, M., Trebaul, L., et al. (F-TRACT Consortium, 2022).
A brain atlas of axonal and synaptic delays based on modelling of cortico-cortical
evoked potentials. *Brain*, 145(5), 1653-1667. DOI: 10.1093/brain/awab362
(Paper license: CC-BY-NC 4.0 — NO manuscript figures are copied or reproduced here.
Dataset license: Zenodo 7015415, CC-BY 4.0.)
"""

from __future__ import annotations

import pathlib
import struct
import warnings
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from tvb.datatypes.connectivity import Connectivity

from . import data_utils, neuro_io

SUB_DIR = "lemarechal2022"
FTRACT_ZIP_URL = "https://zenodo.org/api/records/7015415/files/f-tract_v2112.zip/content"

# Verified local header offsets inside immutable Zenodo 7015415 f-tract_v2112.zip (915 MB).
# Fetching these compressed Lausanne2008-33 CSV members directly via HTTP Range downloads
# ~115 KB total instead of the 137 MB ZIP central directory or 915 MB archive.
FTRACT_MEMBERS: Dict[str, Tuple[str, int, int, int]] = {
    "adult_delay": (
        "ages_15_100/sr_8.40/seg_None_None/pl_200/Lausanne2008-33/export/axonal_conduction_delay/axonal_conduction_delay.csv",
        328213017, 13107, 8,
    ),
    "adult_velocity": (
        "ages_15_100/sr_8.40/seg_None_None/pl_200/Lausanne2008-33/export/fiber_distance_axonal_velocity/fiber_distance_axonal_velocity.csv",
        328623245, 27478, 8,
    ),
    "adult_prob": (
        "ages_15_100/sr_8.40/seg_None_None/pl_200/Lausanne2008-33/export/probability/probability.csv",
        328165726, 17997, 8,
    ),
    "adult_peak_latency": (
        "ages_15_100/sr_8.40/seg_None_None/pl_200/Lausanne2008-33/export/peak_latency/peak_latency.csv",
        328695890, 7684, 8,
    ),
    "adult_fiber_dist": (
        "ages_15_100/sr_8.40/seg_None_None/pl_200/Lausanne2008-33/export/fiber_distance/fiber_distance.csv",
        328264244, 25412, 8,
    ),
    "child_delay": (
        "ages_0_15/sr_8.40/seg_None_None/pl_200/Lausanne2008-33/export/axonal_conduction_delay/axonal_conduction_delay.csv",
        29838903, 8991, 8,
    ),
    "child_velocity": (
        "ages_0_15/sr_8.40/seg_None_None/pl_200/Lausanne2008-33/export/fiber_distance_axonal_velocity/fiber_distance_axonal_velocity.csv",
        30207146, 17833, 8,
    ),
}


def _fetch_zip_member_at_offset(key: str, dest: pathlib.Path) -> Tuple[pathlib.Path, int]:
    """Fetch a verified member via HTTP Range at its local header offset, with CD fallback."""
    member_name, lh_off, comp_size, method = FTRACT_MEMBERS[key]
    if dest.exists() and dest.stat().st_size > 0:
        return dest, comp_size
    try:
        lh = neuro_io.fetch_http_range(FTRACT_ZIP_URL, lh_off, lh_off + 29, timeout=30)
        if lh[:4] != b"PK\x03\x04":
            raise RuntimeError("Local header signature mismatch")
        fn_len, ex_len = struct.unpack_from("<HH", lh, 26)
        name_bytes = neuro_io.fetch_http_range(FTRACT_ZIP_URL, lh_off + 30, lh_off + 29 + fn_len, timeout=30)
        if not name_bytes.decode("utf-8", errors="replace").endswith(pathlib.Path(member_name).name):
            raise RuntimeError("Local header filename mismatch")
        data_start = lh_off + 30 + fn_len + ex_len
        comp = neuro_io.fetch_http_range(FTRACT_ZIP_URL, data_start, data_start + comp_size - 1, timeout=60)
        payload = neuro_io._decompress_zip_member(comp, method)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(payload)
        return dest, comp_size
    except Exception:
        out = neuro_io.fetch_remote_zip_member(FTRACT_ZIP_URL, member_name, dest)
        return out, int(out.stat().st_size)


def _parse_ftract_csv(path: pathlib.Path) -> Tuple[List[str], np.ndarray]:
    """Parse an F-TRACT parcel matrix CSV (comments start with ``#``)."""
    lines = [ln for ln in path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip() and not ln.startswith("#")]
    col_labels = [c.strip() for c in lines[0].split(",")[1:]]
    rows: List[List[float]] = []
    for ln in lines[1:]:
        parts = ln.split(",")
        rows.append([float(x) if x.strip() and x.strip().lower() != "nan" else np.nan for x in parts[1:]])
    return col_labels, np.asarray(rows, dtype=np.float64)


def _canon_label(label: str) -> str:
    s = str(label).strip().lower()
    s = s.replace("ctx-lh-", "l").replace("ctx-rh-", "r")
    return s.replace("-", "").replace("_", "")


def _align_to_dk68(ftract_labels: List[str], mat: np.ndarray, dk_labels: List[str]) -> np.ndarray:
    """Reindex an F-TRACT ``(stim, rec)`` matrix onto TVB ``connectivity_68.zip`` order."""
    idx_map = {_canon_label(lab): i for i, lab in enumerate(ftract_labels)}
    n = len(dk_labels)
    out = np.full((n, n), np.nan, dtype=np.float64)
    for i, li in enumerate(dk_labels):
        fi = idx_map.get(_canon_label(li))
        if fi is None:
            continue
        for j, lj in enumerate(dk_labels):
            fj = idx_map.get(_canon_label(lj))
            if fj is not None:
                out[i, j] = mat[fi, fj]
    return out


def _synthetic_ftract_dataset(dk_labels: List[str], seed: int = 42) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    conn = Connectivity.from_file("connectivity_68.zip")
    conn.configure()
    lengths = np.asarray(conn.tract_lengths, dtype=np.float64)
    vel = np.clip(rng.lognormal(np.log(3.9), 0.45, size=lengths.shape), 1.0, 14.0)
    ins_mask = np.array(["insula" in str(l).lower() for l in dk_labels])
    vel[ins_mask, :] *= 1.65
    vel[:, ins_mask] *= 1.65
    delay = lengths / vel
    np.fill_diagonal(delay, np.nan)
    sparse = rng.random(lengths.shape) > 0.45
    delay = np.where(sparse, np.nan, delay)
    peak = delay + 14.0 + rng.normal(0.0, 2.0, size=lengths.shape)
    return {
        "dk_labels": dk_labels,
        "adult_delay_ms": delay,
        "adult_velocity_ms": np.where(sparse, np.nan, vel),
        "adult_prob": np.where(sparse, 0.0, rng.uniform(0.05, 0.85, size=lengths.shape)),
        "adult_peak_ms": peak,
        "adult_fiber_mm": np.where(sparse, np.nan, lengths),
        "child_delay_ms": delay * 1.28,
        "child_velocity_ms": np.where(sparse, np.nan, vel * 0.78),
        "bytes_downloaded": 0,
        "is_synthetic": True,
    }


def load_lemarechal2022_dataset(seed: int = 42, synthetic: bool = False) -> Dict[str, object]:
    """Load Lausanne2008-33 F-TRACT delay/velocity matrices via HTTP Range (<200 KB)."""
    conn = Connectivity.from_file("connectivity_68.zip")
    conn.configure()
    dk_labels = [str(l) for l in conn.region_labels]
    if synthetic:
        return _synthetic_ftract_dataset(dk_labels, seed=seed)
    cdir = data_utils.cache_dir(SUB_DIR)
    try:
        mats: Dict[str, np.ndarray] = {}
        total_bytes = 0
        for key in FTRACT_MEMBERS:
            dest, nbytes = _fetch_zip_member_at_offset(key, cdir / f"{key}.csv")
            total_bytes += nbytes
            labels, mat = _parse_ftract_csv(dest)
            mats[key] = _align_to_dk68(labels, mat, dk_labels)
        return {
            "dk_labels": dk_labels,
            "adult_delay_ms": mats["adult_delay"],
            "adult_velocity_ms": mats["adult_velocity"],
            "adult_prob": mats["adult_prob"],
            "adult_peak_ms": mats["adult_peak_latency"],
            "adult_fiber_mm": mats["adult_fiber_dist"],
            "child_delay_ms": mats["child_delay"],
            "child_velocity_ms": mats["child_velocity"],
            "bytes_downloaded": total_bytes,
            "is_synthetic": False,
        }
    except Exception as exc:
        warnings.warn(
            f"Could not fetch F-TRACT v2112 CSV members ({exc}); using synthetic fallback.",
            RuntimeWarning,
            stacklevel=2,
        )
        return _synthetic_ftract_dataset(dk_labels, seed=seed)


def build_heterogeneous_tract_lengths(
    lengths_mm: np.ndarray,
    ftract_delay_ms: np.ndarray,
    speed_ref: float = 4.1,
) -> np.ndarray:
    """Inject empirical F-TRACT ``(stim, rec)`` delays into TVB ``tract_lengths[target, source]``.

    Note: ``2,089 / 4,624`` (``45.2%``) directed DK-68 pairs carry valid F-TRACT adult delays;
    the remaining ``54.8%`` retain the baseline homogeneous DK-68 tract lengths (at ``speed_ref``).
    """
    eff = np.asarray(lengths_mm, dtype=np.float64).copy()
    # F-TRACT stores rows=stimulated, cols=recorded; TVB indexes weights/lengths[target, source].
    delay_ts = np.asarray(ftract_delay_ms, dtype=np.float64).T
    valid = np.isfinite(delay_ts) & (delay_ts > 0.5) & (delay_ts < 80.0)
    eff[valid] = delay_ts[valid] * float(speed_ref)
    np.fill_diagonal(eff, 0.0)
    return eff


def summarize_ftract_atlas(ds: Dict[str, object]) -> Dict[str, float]:
    """Compute summary statistics matching Lemarechal et al. (2022) benchmarks."""
    d_ad = np.asarray(ds["adult_delay_ms"], dtype=np.float64)
    v_ad = np.asarray(ds["adult_velocity_ms"], dtype=np.float64)
    d_ch = np.asarray(ds["child_delay_ms"], dtype=np.float64)
    labels = list(ds["dk_labels"])
    ins_idx = [i for i, l in enumerate(labels) if "insula" in l.lower()]
    valid_ad = d_ad[np.isfinite(d_ad) & (d_ad > 0)]
    valid_v = v_ad[np.isfinite(v_ad) & (v_ad > 0)]
    valid_ch = d_ch[np.isfinite(d_ch) & (d_ch > 0)]
    ins_mask = np.zeros_like(d_ad, dtype=bool)
    ins_mask[ins_idx, :] = True
    ins_mask[:, ins_idx] = True
    np.fill_diagonal(ins_mask, False)
    ins_vals = d_ad[ins_mask]
    ins_valid = ins_vals[np.isfinite(ins_vals) & (ins_vals > 0)]
    n_pairs = float(d_ad.shape[0] * d_ad.shape[1])
    return {
        "adult_median_delay_ms": float(np.median(valid_ad)),
        "adult_frac_gt20ms": float(np.mean(valid_ad > 20.0)),
        "adult_median_velocity_ms": float(np.median(valid_v)),
        "insula_median_delay_ms": float(np.median(ins_valid)) if ins_valid.size else float("nan"),
        "child_median_delay_ms": float(np.median(valid_ch)),
        "n_valid_pairs": float(valid_ad.size),
        "coverage_pct": 100.0 * float(valid_ad.size) / max(n_pairs, 1.0),
    }


def plot_lemarechal2022_results(
    ds: Dict[str, object],
    stats: Dict[str, float],
    lat_homo: np.ndarray,
    lat_het: np.ndarray,
    emp_peak: np.ndarray,
    *,
    is_synthetic: bool = False,
) -> plt.Figure:
    """Plot empirical F-TRACT delays, velocity distribution, and TVB N1 latency benchmark."""
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), constrained_layout=True)
    tag = " [synthetic fallback]" if is_synthetic else " (Zenodo 7015415, CC-BY 4.0)"

    ax = axes[0, 0]
    im = ax.imshow(ds["adult_delay_ms"], vmin=0.0, vmax=40.0, cmap="viridis_r", aspect="auto")
    fig.colorbar(im, ax=ax, shrink=0.82, label="Axonal delay (ms, clipped at 40)")
    ax.set_title(f"F-TRACT Adult Axonal Delays (DK-68){tag}")
    ax.set_xlabel("Recorded region")
    ax.set_ylabel("Stimulated region")

    ax = axes[0, 1]
    v_ad = np.asarray(ds["adult_velocity_ms"], dtype=np.float64)
    v_ch = np.asarray(ds["child_velocity_ms"], dtype=np.float64)
    v_ad = v_ad[np.isfinite(v_ad) & (v_ad > 0) & (v_ad < 20)]
    v_ch = v_ch[np.isfinite(v_ch) & (v_ch > 0) & (v_ch < 20)]
    ax.hist(v_ad, bins=32, density=True, alpha=0.65, color="#2b6cb0", label=f"≥15 y (med={stats['adult_median_velocity_ms']:.2f} m/s)")
    ax.hist(v_ch, bins=32, density=True, alpha=0.45, color="#c05621", label="<15 y")
    ax.axvline(stats["adult_median_velocity_ms"], color="#1a365d", ls="--", lw=1.4)
    ax.set_title("Axonal Conduction Velocity Distribution")
    ax.set_xlabel("Velocity (m/s, <20 m/s shown)")
    ax.set_ylabel("Density")
    ax.legend(fontsize=8.5)

    ax = axes[1, 0]
    dist = np.asarray(ds["adult_fiber_mm"], dtype=np.float64).ravel()
    delay = np.asarray(ds["adult_delay_ms"], dtype=np.float64).ravel()
    ok = np.isfinite(dist) & np.isfinite(delay) & (dist > 0) & (delay > 0) & (delay < 50)
    ax.scatter(dist[ok], delay[ok], s=10, alpha=0.30, color="#4a5568", label="F-TRACT pairs")
    xs = np.linspace(0, float(np.nanpercentile(dist[ok], 98)), 100)
    ax.plot(xs, xs / stats["adult_median_velocity_ms"], color="#c53030", lw=2.0, label=f"Homogeneous v={stats['adult_median_velocity_ms']:.2f} m/s")
    ax.set_title("Conduction Delay vs. Fiber Length")
    ax.set_xlabel("Fiber length (mm)")
    ax.set_ylabel("Axonal delay (ms)")
    ax.legend(fontsize=8.5)

    ax = axes[1, 1]
    ok_e = np.isfinite(emp_peak) & np.isfinite(lat_homo) & np.isfinite(lat_het)
    err_h = float(np.sqrt(np.mean((lat_homo[ok_e] - emp_peak[ok_e]) ** 2))) if np.any(ok_e) else float("nan")
    err_f = float(np.sqrt(np.mean((lat_het[ok_e] - emp_peak[ok_e]) ** 2))) if np.any(ok_e) else float("nan")
    ch = lat_homo[ok_e] - np.mean(lat_homo[ok_e] - emp_peak[ok_e]) if np.any(ok_e) else np.array([])
    cf = lat_het[ok_e] - np.mean(lat_het[ok_e] - emp_peak[ok_e]) if np.any(ok_e) else np.array([])
    crmse_h = float(np.sqrt(np.mean((ch - emp_peak[ok_e]) ** 2))) if np.any(ok_e) else float("nan")
    crmse_f = float(np.sqrt(np.mean((cf - emp_peak[ok_e]) ** 2))) if np.any(ok_e) else float("nan")
    ax.scatter(
        emp_peak[ok_e], lat_homo[ok_e], s=26, alpha=0.70, color="#c05621",
        label=f"v=4.1 m/s (raw={err_h:.1f}, cRMSE={crmse_h:.1f} ms)",
    )
    ax.scatter(
        emp_peak[ok_e], lat_het[ok_e], s=26, alpha=0.78, color="#2f855a",
        label=f"F-TRACT (raw={err_f:.1f}, cRMSE={crmse_f:.1f} ms)",
    )
    lim = [10.0, 96.0]
    ax.plot(lim, lim, "k--", lw=1.0, alpha=0.6)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_title("TVB JR N1 Latency (JR ~25–30 ms offset)")
    ax.set_xlabel("Empirical F-TRACT peak latency (ms)")
    ax.set_ylabel("Simulated N1 latency (ms)")
    ax.legend(fontsize=8.0)
    for axis in axes.ravel():
        axis.grid(alpha=0.25)
    return fig

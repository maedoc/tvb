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
"""Coronel-Oliveros et al. (2021) cholinergic/noradrenergic Jansen-Rit helpers.

Reference:
    Coronel-Oliveros, C., Cofre, R., & Orio, P. (2021). Cholinergic neuromodulation
    of inhibitory interneurons facilitates functional integration in whole-brain models.
    PLOS Computational Biology, 17(3), e1008737.
    https://doi.org/10.1371/journal.pcbi.1008737
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal
from scipy.sparse import csgraph

from tvb.analyzers.fcd import compute_fc
from tvb.analyzers.fmri_balloon import apply_balloon_windkessel
from tvb.analyzers.phase_synchrony import compute_kuramoto_order
from tvb.analyzers.spectral import compute_welch_psd
from tvb.simulator import integrators
from tvb.simulator.models.expr_model import ExprModel
from tvb.simulator.mosaic import Linear, NetworkSet, Subnetwork, intra

from .data_utils import load_dk68_connectome

JR_PARAMS = {
    "A": 3.25,
    "B": 22.0,
    "a": 100.0,
    "a_bar": 50.0,
    "b": 50.0,
    "C": 135.0,
    "C1": 135.0,
    "C2": 108.0,
    "C3": 33.75,
    "C4": 33.75,
    "e0": 5.0,
    "v0": 6.0,
    "r0": 0.56,
    "r1": 0.56,
    "r2": 0.56,
    "p_mu": 2.0,
    "p_sigma": 2.0,
}


def build_coronel_jr_model_cls():
    """Return declarative 8-ODE ``ExprModel`` matching Coronel-Oliveros (2021) Eq. (5)."""
    return ExprModel.from_equations(
        "CoronelJR2021",
        state_vars=("x0", "y0", "x1", "y1", "x2", "y2", "x3", "y3"),
        params={
            "alpha": (0.5, 0.0, 1.5),
            "beta": (0.25, 0.0, 1.0),
            "r0": (0.56, 0.01, 2.0),
            "r1": (0.56, 0.01, 2.0),
            "r2": (0.56, 0.01, 2.0),
            "A": (3.25, 0.1, 10.0),
            "B": (22.0, 1.0, 50.0),
            "a": (100.0, 10.0, 300.0),
            "a_bar": (50.0, 10.0, 300.0),
            "b": (50.0, 10.0, 200.0),
            "C": (135.0, 1.0, 400.0),
            "C1": (135.0, 1.0, 400.0),
            "C2": (108.0, 1.0, 400.0),
            "C3": (33.75, 1.0, 200.0),
            "C4": (33.75, 1.0, 200.0),
            "e0": (5.0, 0.5, 20.0),
            "v0": (6.0, 0.0, 20.0),
            "p_mu": (2.0, 0.0, 50.0),
        },
        intermediates=(
            ("v_pyr", "C2 * x1 - C4 * x2 + C * alpha * coupling[0]"),
            ("arg0", "max(-40.0, min(40.0, r0 * (v0 - v_pyr)))"),
            ("S0", "e0 / (1.0 + exp(arg0))"),
            ("arg1", "max(-40.0, min(40.0, r1 * (v0 - (C1 * x0 - C * beta * x2))))"),
            ("S1", "e0 / (1.0 + exp(arg1))"),
            ("arg2", "max(-40.0, min(40.0, r2 * (v0 - C3 * x0)))"),
            ("S2", "e0 / (1.0 + exp(arg2))"),
        ),
        equations={
            "x0": "0.001 * y0",
            "y0": "0.001 * (A * a * S0 - 2.0 * a * y0 - a * a * x0)",
            "x1": "0.001 * y1",
            "y1": "0.001 * (A * a * (p_mu + S1) - 2.0 * a * y1 - a * a * x1)",
            "x2": "0.001 * y2",
            "y2": "0.001 * (B * b * S2 - 2.0 * b * y2 - b * b * x2)",
            "x3": "0.001 * y3",
            "y3": "0.001 * (A * a_bar * S0 - 2.0 * a_bar * y3 - a_bar * a_bar * x3)",
        },
        cvar=[6],
        voi=["x1", "x2", "x3"],
        ranges={
            "x0": (0.0, 0.15), "y0": (-2.0, 2.0),
            "x1": (0.0, 0.25), "y1": (-5.0, 5.0),
            "x2": (0.0, 0.8), "y2": (-10.0, 10.0),
            "x3": (0.0, 0.15), "y3": (-2.0, 2.0),
        },
        doc="Modified Jansen-Rit with cholinergic alpha/beta and noradrenergic r0 (Coronel-Oliveros et al., 2021).",
    )


CoronelJRModel = build_coronel_jr_model_cls()


def load_normalized_dk68() -> Dict[str, object]:
    """Load TVB DK-68 connectome symmetrized and row-normalized (Paper Eq. 4)."""
    base = load_dk68_connectome(speed_m_s=10.0)
    w_raw = np.asarray(base["weights_raw"], dtype=np.float64)
    w_sym = 0.5 * (w_raw + w_raw.T)
    np.fill_diagonal(w_sym, 0.0)
    rsum = np.maximum(w_sym.sum(axis=1, keepdims=True), 1e-12)
    w_norm = w_sym / rsum
    return {
        "weights": w_norm,
        "labels": base["labels"],
        "centres": base["centres"],
    }


def make_jr_ic(n_nodes: int = 68, seed: int = 42) -> np.ndarray:
    """Create small randomized initial condition for the 8-ODE modified JR model."""
    rng = np.random.default_rng(seed)
    ic = np.zeros((8, n_nodes, 1), dtype=np.float32)
    ic[0, :, 0] = rng.uniform(0.02, 0.08, n_nodes)
    ic[2, :, 0] = rng.uniform(0.05, 0.18, n_nodes)
    ic[4, :, 0] = rng.uniform(0.05, 0.25, n_nodes)
    ic[6, :, 0] = ic[0, :, 0]
    return ic


def build_coronel_net(
    w: np.ndarray,
    alpha: float = 0.5,
    beta: float = 0.25,
    r0: float = 0.56,
    dt: float = 1.0,
    p_sigma: float = 2.0,
    seed: int = 42,
) -> NetworkSet:
    """Build 68-node zero-delay modified JR ``mosaic`` NetworkSet."""
    model = CoronelJRModel(
        alpha=np.array([alpha]),
        beta=np.array([beta]),
        r0=np.array([r0]),
        variables_of_interest=("x1", "x2", "x3"),
    )
    # Continuous-time Euler-Maruyama matching Eq. (5) p(t) ~ N(mu=2, sigma=p_sigma) s^-1 at dt=1 ms:
    # TVB Additive injects sqrt(2 * nsig * dt) * N(0,1), so nsig_y1 = 0.5 * step_sigma^2
    # gives dt-invariant sqrt(dt) noise scaling (exact match at dt = 1.0 ms).
    step_sigma = 0.001 * JR_PARAMS["A"] * JR_PARAMS["a"] * p_sigma
    d_y1 = 0.5 * (step_sigma ** 2)
    nsig = np.zeros((8, 1, 1), dtype=np.float64)
    nsig[3, 0, 0] = d_y1
    sn = Subnetwork(
        name="ctx",
        model=model,
        scheme=integrators.EulerStochastic(
            dt=dt, noise=integrators.noise.Additive(nsig=nsig, noise_seed=seed)
        ),
        nnodes=w.shape[0],
    )
    sn.projections = [intra(sn, "x3", "x3", weights=w, coupling=Linear(a=1.0))]
    return NetworkSet(subnets=[sn]).configure()


def extract_eeg_and_bold(
    x1: np.ndarray,
    x2: np.ndarray,
    x3: np.ndarray,
    w: np.ndarray,
    alpha: float,
    r0: float,
    dt_sample_ms: float = 10.0,
    tr_ms: float = 1000.0,
    burn_s: float = 10.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute source EEG ν_i(t) (Eq. 7) and BW BOLD B_i(t) (Eqs. 8-9)."""
    p = JR_PARAMS
    z_in = x3 @ w.T
    v_pyr = p["C2"] * x1 - p["C4"] * x2 + p["C"] * alpha * z_in
    arg = np.clip(r0 * (p["v0"] - v_pyr), -40.0, 40.0)
    zeta = p["e0"] / (1.0 + np.exp(arg))
    # Paper Eqs. (8)-(9) use resting oxygen extraction E0 = 0.4, giving k1=2.7726, k2=0.2, k3=0.5
    # (the stephan2007_3t preset alone would resolve to E0=0.34 -> k1=2.3567, k2=0.17, k3=0.5).
    bw_out = apply_balloon_windkessel(
        zeta, dt_ms=dt_sample_ms, tr_ms=tr_ms, preset="stephan2007_3t", E0=0.4
    )
    bold = np.asarray(bw_out[1] if isinstance(bw_out, tuple) else bw_out, dtype=np.float64)
    cut_e = min(int(round(burn_s * 1000.0 / dt_sample_ms)), max(0, v_pyr.shape[0] // 4))
    cut_b = min(int(round(burn_s * 1000.0 / tr_ms)), max(0, bold.shape[0] // 4))
    return v_pyr[cut_e:], bold[cut_b:]


def compute_pos_sfc(
    bold_tn: np.ndarray,
    fs_hz: float = 1.0,
    band: Tuple[float, float] = (0.02, 0.10),
    flatline_std: float = 1e-4,
) -> np.ndarray:
    """Bandpass BOLD and return positive-weighted static FC matrix (diagonal & flatlines zeroed).

    The band upper edge (0.10 Hz) and 3rd-order **Bessel** filter match the paper's Methods;
    the paper's 0.01 Hz lower edge and FT-surrogate/FDR thresholding require the paper's 660 s
    simulations and are out of this demo's budget (40 s post-burn-in trace), so positive
    clipping is kept and disclosed in the demo scope table.
    """
    flatline = np.std(bold_tn, axis=0) < flatline_std
    nyq = 0.5 * fs_hz
    lo, hi = max(0.01, band[0]), min(band[1], 0.48 * fs_hz)
    if lo < hi and bold_tn.shape[0] > 18:
        b, a = signal.bessel(3, [lo / nyq, hi / nyq], btype="band")
        sig = signal.filtfilt(b, a, bold_tn - bold_tn.mean(axis=0, keepdims=True), axis=0)
    else:
        sig = bold_tn - bold_tn.mean(axis=0, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        fc = np.corrcoef(sig.T)
    fc = np.nan_to_num(fc, nan=0.0)
    fc = np.clip(fc, 0.0, 1.0)
    if np.any(flatline):
        fc[flatline, :] = 0.0
        fc[:, flatline] = 0.0
    np.fill_diagonal(fc, 0.0)
    return fc


def compute_global_efficiency(w_pos: np.ndarray) -> float:
    """Compute weighted global efficiency E_w (Eq. 13) via Dijkstra shortest paths."""
    n = w_pos.shape[0]
    if n < 2 or float(np.max(w_pos)) <= 1e-12:
        return 0.0
    length = np.where(w_pos > 1e-9, 1.0 / np.maximum(w_pos, 1e-9), 0.0)
    dist = csgraph.dijkstra(length, directed=False)
    inv_d = np.where((dist > 0.0) & np.isfinite(dist), 1.0 / np.where(dist > 0.0, dist, 1.0), 0.0)
    np.fill_diagonal(inv_d, 0.0)
    return float(np.sum(inv_d) / (n * (n - 1)))


def _modularity_score(w_pos: np.ndarray, comm: np.ndarray, total_w: float) -> float:
    k = w_pos.sum(axis=1)
    q = 0.0
    for c in np.unique(comm):
        idx = np.where(comm == c)[0]
        if idx.size == 0:
            continue
        w_in = float(np.sum(w_pos[np.ix_(idx, idx)]))
        k_c = float(np.sum(k[idx]))
        q += w_in - (k_c * k_c) / total_w
    return float(q / total_w)


def _best_community_for_node(
    node: int,
    row_i: np.ndarray,
    k: np.ndarray,
    comm: np.ndarray,
    total_w: float,
) -> int:
    ci = int(comm[node])
    mask_ci = comm == ci
    sum_row_ci = float(np.sum(row_i[mask_ci]))
    sum_k_ci = float(np.sum(k[mask_ci])) - k[node]
    best_c, best_gain = ci, 0.0
    for c in np.unique(comm):
        c_int = int(c)
        if c_int == ci:
            continue
        mask_c = comm == c_int
        gain = float(np.sum(row_i[mask_c])) - sum_row_ci
        deg_diff = k[node] * (sum_k_ci - float(np.sum(k[mask_c]))) / total_w
        delta_q = 2.0 * (gain + deg_diff) / total_w
        if delta_q > best_gain + 1e-7:
            best_gain = delta_q
            best_c = c_int
    return best_c


def compute_weighted_modularity(w_pos: np.ndarray) -> float:
    """Compute weighted Newman modularity Q_w (Eq. 14) via greedy community merging."""
    total_w = float(np.sum(w_pos))
    if total_w <= 1e-12:
        return 0.0
    n = w_pos.shape[0]
    comm = np.arange(n, dtype=np.int32)
    k = w_pos.sum(axis=1)
    for _ in range(4):
        improved = False
        for i in range(n):
            best_c = _best_community_for_node(i, w_pos[i], k, comm, total_w)
            if best_c != int(comm[i]):
                comm[i] = best_c
                improved = True
        if not improved:
            break
    return max(0.0, _modularity_score(w_pos, comm, total_w))


def compute_eeg_sync_and_snr(eeg_tn: np.ndarray, fs_hz: float = 100.0) -> Tuple[float, float]:
    """Compute Kuramoto order R̄ (Eq. 10) and Welch PSD SNR in dB (Eq. 11)."""
    freqs, psd = compute_welch_psd(eeg_tn, fs=fs_hz, nperseg=min(512, eeg_tn.shape[0]), axis=0)
    mask_band = (freqs >= 2.0) & (freqs <= min(30.0, 0.45 * fs_hz))
    f_sub = freqs[mask_band]
    p_sub = psd[mask_band]
    if f_sub.size < 4:
        return 0.0, 0.0
    snrs = []
    peak_freqs = []
    for ch in range(p_sub.shape[1]):
        pk_i = int(np.argmax(p_sub[:, ch]))
        f_pk = float(f_sub[pk_i])
        peak_freqs.append(f_pk)
        sig_m = np.abs(f_sub - f_pk) <= 1.0
        # Eq. (11): exclude the 2nd-5th harmonics (±1 Hz around k * f_pk) from the noise band
        harm_m = np.zeros_like(sig_m)
        for k in range(2, 6):
            harm_m |= np.abs(f_sub - k * f_pk) <= 1.0
        noi_m = ~sig_m & ~harm_m
        p_sig = float(np.sum(p_sub[sig_m, ch]))
        p_noi = float(np.sum(p_sub[noi_m, ch]))
        if p_sig > 1e-18 and p_noi > 1e-18:
            snrs.append(10.0 * np.log10(p_sig / p_noi))
    f_med = float(np.median(peak_freqs))
    lo, hi = max(1.0, f_med - 3.0), min(0.45 * fs_hz, f_med + 3.0)
    _, r_mean, _ = compute_kuramoto_order(eeg_tn, fs=fs_hz, band=(lo, hi), axis=0)
    return float(r_mean), float(np.mean(snrs)) if snrs else 0.0


def compute_clarkson_fcd(
    bold_tn: np.ndarray,
    win_s: int = 16,
    step_s: int = 2,
    flatline_std: float = 1e-4,
) -> Tuple[np.ndarray, float, float]:
    """Compute FCD matrix via Clarkson angular distance (Eq. 16), var(FCD), and d_typ.

    Nodes with post-burn-in BOLD std below ``flatline_std`` are zeroed in each window FC
    to suppress shared Balloon–Windkessel cold-start transient correlations.
    """
    n_t, n_reg = bold_tn.shape
    starts = range(0, n_t - win_s + 1, step_s)
    if len(starts) < 4:
        return np.zeros((1, 1), dtype=np.float64), 0.0, 0.0
    if win_s < 2:
        return np.zeros((len(starts), len(starts)), dtype=np.float64), 0.0, 0.0
    flatline = np.std(bold_tn, axis=0) < flatline_std
    iu_fc = np.triu_indices(n_reg, k=1)
    pair_flat = flatline[iu_fc[0]] | flatline[iu_fc[1]]
    vecs = np.empty((len(starts), iu_fc[0].size), dtype=np.float64)
    for idx, start in enumerate(starts):
        v = compute_fc(bold_tn[start : start + win_s], return_upper=True)
        v = np.clip(np.nan_to_num(v, nan=0.0), 0.0, 1.0)
        if np.any(pair_flat):
            v[pair_flat] = 0.0
        vecs[idx] = v
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    if float(np.max(norms)) <= 1e-12:
        return np.zeros((len(starts), len(starts)), dtype=np.float64), 0.0, 0.0
    u = np.where(norms > 1e-12, vecs / np.where(norms > 1e-12, norms, 1.0), 0.0)
    # Clarkson angular distance: (1/sqrt(2)) * ||u_i - u_j||_2 = sqrt(max(0, 1 - u_i . u_j))
    dots = np.clip(u @ u.T, -1.0, 1.0)
    fcd = np.sqrt(np.maximum(0.0, 1.0 - dots))
    offset = min(max(1, int(np.ceil(win_s / max(step_s, 1)))), fcd.shape[0] - 1)
    iu_fcd = np.triu_indices(fcd.shape[0], k=offset)
    vals = fcd[iu_fcd]
    diag_vals = np.diag(fcd, k=offset)
    d_typ = float(np.median(diag_vals)) if diag_vals.size > 0 else 0.0
    return fcd, float(np.var(vals)) if vals.size > 0 else 0.0, d_typ


def analyze_sweep_batch(
    tavg_arr: np.ndarray,
    w: np.ndarray,
    alphas: Sequence[float],
    r0s: Sequence[float],
    dt_sample_ms: float = 10.0,
    tr_ms: float = 1000.0,
    win_s: int = 16,
    step_s: int = 2,
) -> Dict[str, np.ndarray]:
    """Compute E_w, Q_w, R̄, SNR, var(FCD), and d_typ across a flattened sweep batch."""
    n = tavg_arr.shape[0]
    keys = ("eff", "mod", "r_sync", "snr", "var_fcd", "d_typ")
    out = {k: np.zeros(n, dtype=np.float64) for k in keys}
    for i in range(n):
        x1 = np.asarray(tavg_arr[i, :, 0, :, 0], dtype=np.float64)
        x2 = np.asarray(tavg_arr[i, :, 1, :, 0], dtype=np.float64)
        x3 = np.asarray(tavg_arr[i, :, 2, :, 0], dtype=np.float64)
        eeg, bold = extract_eeg_and_bold(
            x1, x2, x3, w, alpha=float(alphas[i]), r0=float(r0s[i]),
            dt_sample_ms=dt_sample_ms, tr_ms=tr_ms,
        )
        sfc = compute_pos_sfc(bold, fs_hz=1000.0 / tr_ms)
        out["eff"][i] = compute_global_efficiency(sfc)
        out["mod"][i] = compute_weighted_modularity(sfc)
        r_sync, snr = compute_eeg_sync_and_snr(eeg, fs_hz=1000.0 / dt_sample_ms)
        out["r_sync"][i] = r_sync
        out["snr"][i] = snr
        _, var_f, d_typ = compute_clarkson_fcd(bold, win_s=win_s, step_s=step_s)
        out["var_fcd"][i] = var_f
        out["d_typ"][i] = d_typ
    return out


def _centre_extent(x_vals: np.ndarray, y_vals: np.ndarray) -> list:
    """Centre-aware ``imshow`` extent: pixel CENTRES land on the data values, not pixel edges."""
    x = np.asarray(x_vals, dtype=np.float64)
    y = np.asarray(y_vals, dtype=np.float64)
    dx = float(np.mean(np.diff(x))) if len(x) > 1 else 1.0
    dy = float(np.mean(np.diff(y))) if len(y) > 1 else 1.0
    return [float(x[0] - dx / 2.0), float(x[-1] + dx / 2.0), float(y[0] - dy / 2.0), float(y[-1] + dy / 2.0)]


def _set_param_ticks(ax, x_vals: np.ndarray, y_vals: np.ndarray) -> None:
    """Place categorical ticks exactly at the sampled parameter values."""
    ax.set_xticks(np.asarray(x_vals, dtype=np.float64))
    ax.set_xticklabels([f"{v:g}" for v in x_vals], fontsize=8)
    ax.set_yticks(np.asarray(y_vals, dtype=np.float64))
    ax.set_yticklabels([f"{v:g}" for v in y_vals], fontsize=8)


def plot_fig2_alpha_beta(
    alpha_vals: np.ndarray,
    beta_vals: np.ndarray,
    eff_2d: np.ndarray,
    mod_2d: np.ndarray,
) -> plt.Figure:
    """Fig. 2: E_w and Q_w across (alpha, beta) plus 1D slices."""
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.2))
    extent = _centre_extent(alpha_vals, beta_vals)
    im0 = axes[0, 0].imshow(eff_2d, origin="lower", aspect="auto", cmap="viridis", extent=extent)
    axes[0, 0].set_title(r"A  Global Efficiency $E_w$ (Integration)", fontweight="bold")
    axes[0, 0].set_xlabel("Excitatory gain α"); axes[0, 0].set_ylabel("Inhibitory gain β")
    _set_param_ticks(axes[0, 0], alpha_vals, beta_vals)
    fig.colorbar(im0, ax=axes[0, 0], shrink=0.84)

    im1 = axes[0, 1].imshow(mod_2d, origin="lower", aspect="auto", cmap="magma", extent=extent)
    axes[0, 1].set_title(r"B  Modularity $Q_w$ (Segregation)", fontweight="bold")
    axes[0, 1].set_xlabel("Excitatory gain α"); axes[0, 1].set_ylabel("Inhibitory gain β")
    _set_param_ticks(axes[0, 1], alpha_vals, beta_vals)
    fig.colorbar(im1, ax=axes[0, 1], shrink=0.84)

    bi = int(np.argmin(np.abs(beta_vals - 0.25)))
    axes[1, 0].plot(alpha_vals, eff_2d[bi], "o-", color="#1f77b4", label=r"$E_w$")
    axes[1, 0].plot(alpha_vals, mod_2d[bi], "s-", color="#d62728", label=r"$Q_w$")
    axes[1, 0].set_title(f"C  α-Slice at β = {beta_vals[bi]:.2f}", fontweight="bold")
    axes[1, 0].set_xlabel("Excitatory gain α"); axes[1, 0].set_ylabel("Graph metric")
    axes[1, 0].legend(frameon=False); axes[1, 0].grid(alpha=0.25)

    ai = int(np.argmin(np.abs(alpha_vals - 0.50)))
    axes[1, 1].plot(beta_vals, eff_2d[:, ai], "o-", color="#1f77b4", label=r"$E_w$")
    axes[1, 1].plot(beta_vals, mod_2d[:, ai], "s-", color="#d62728", label=r"$Q_w$")
    axes[1, 1].set_title(f"D  β-Slice at α = {alpha_vals[ai]:.2f}", fontweight="bold")
    axes[1, 1].set_xlabel("Inhibitory gain β"); axes[1, 1].set_ylabel("Graph metric")
    axes[1, 1].legend(frameon=False); axes[1, 1].grid(alpha=0.25)
    fig.suptitle("Coronel-Oliveros et al. (2021) Fig. 2 — (α, β) Integration & Segregation", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    return fig


def plot_fig3_regimes_sfc(samples: Sequence[Tuple[str, np.ndarray, np.ndarray]]) -> plt.Figure:
    """Fig. 3: Representative BOLD traces and positive sFC matrices across (alpha, beta)."""
    n_col = len(samples)
    fig, axes = plt.subplots(2, n_col, figsize=(2.8 * n_col, 5.2))
    for ci, (label, bold, sfc) in enumerate(samples):
        t = np.arange(bold.shape[0])
        axes[0, ci].plot(t, bold[:, :8], lw=0.75, alpha=0.85)
        axes[0, ci].set_title(label, fontsize=8.8, fontweight="bold")
        axes[0, ci].set_xticks([])
        if ci == 0:
            axes[0, ci].set_ylabel("BOLD (a.u.)")
        axes[1, ci].imshow(sfc, cmap="viridis", vmin=0.0, vmax=1.0)
        axes[1, ci].set_xlabel("Region")
        if ci == 0:
            axes[1, ci].set_ylabel("Region")
    fig.suptitle("Coronel-Oliveros et al. (2021) Fig. 3 — BOLD Traces & sFC Across (α, β)", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    return fig


def plot_figs45_alpha_r0(
    alpha_vals: np.ndarray,
    r0_vals: np.ndarray,
    res_b0: Dict[str, np.ndarray],
    res_b04: Dict[str, np.ndarray],
) -> plt.Figure:
    """Figs. 4–5: (alpha, r0) maps comparing beta=0 vs beta=0.4 for BOLD and EEG metrics."""
    extent = _centre_extent(alpha_vals, r0_vals)
    shape = (len(r0_vals), len(alpha_vals))
    panels = [
        (res_b0["eff"], r"$E_w$ (β = 0.0)", "viridis"),
        (res_b04["eff"], r"$E_w$ (β = 0.4)", "viridis"),
        (res_b04["mod"], r"$Q_w$ (β = 0.4)", "magma"),
        (res_b0["r_sync"], r"Kuramoto $\bar{R}$ (β = 0.0)", "plasma"),
        (res_b04["r_sync"], r"Kuramoto $\bar{R}$ (β = 0.4)", "plasma"),
        (res_b04["snr"], r"EEG SNR dB (β = 0.4)", "inferno"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 6.8))
    for ax, (arr, title, cmap) in zip(axes.ravel(), panels):
        im = ax.imshow(arr.reshape(shape), origin="lower", aspect="auto", cmap=cmap, extent=extent)
        ax.set_title(title, fontsize=9.8, fontweight="bold")
        ax.set_xlabel("Excitatory gain α"); ax.set_ylabel("Filter gain r₀ (mV⁻¹)")
        _set_param_ticks(ax, alpha_vals, r0_vals)
        fig.colorbar(im, ax=ax, shrink=0.84)
    fig.suptitle("Coronel-Oliveros et al. (2021) Figs. 4–5 — Inhibitory Gain Enables NA Integration", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    return fig


def plot_figs67_fcd(
    alpha_vals: np.ndarray,
    r0_vals: np.ndarray,
    res_b04: Dict[str, np.ndarray],
    example_fcds: Sequence[Tuple[str, np.ndarray]],
) -> plt.Figure:
    """Figs. 6–7: Clarkson FCD examples, multistability var(FCD), and speed d_typ."""
    extent = _centre_extent(alpha_vals, r0_vals)
    shape = (len(r0_vals), len(alpha_vals))
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 6.9))
    for ci, (lbl, fcd_m) in enumerate(example_fcds[:3]):
        im = axes[0, ci].imshow(fcd_m, cmap="jet", vmin=0.0, vmax=1.0)
        axes[0, ci].set_title(f"FCD: {lbl}", fontsize=9.5, fontweight="bold")
        axes[0, ci].set_xlabel("Window"); axes[0, ci].set_ylabel("Window")
        fig.colorbar(im, ax=axes[0, ci], shrink=0.82)

    im_v = axes[1, 0].imshow(res_b04["var_fcd"].reshape(shape), origin="lower", aspect="auto", cmap="viridis", extent=extent)
    axes[1, 0].set_title("A  Multistability var(FCD) (β = 0.4)", fontweight="bold")
    axes[1, 0].set_xlabel("Excitatory gain α"); axes[1, 0].set_ylabel("Filter gain r₀")
    _set_param_ticks(axes[1, 0], alpha_vals, r0_vals)
    fig.colorbar(im_v, ax=axes[1, 0], shrink=0.82)

    im_d = axes[1, 1].imshow(res_b04["d_typ"].reshape(shape), origin="lower", aspect="auto", cmap="magma", extent=extent)
    axes[1, 1].set_title("B  Typical FCD Speed d_typ (β = 0.4)", fontweight="bold")
    axes[1, 1].set_xlabel("Excitatory gain α"); axes[1, 1].set_ylabel("Filter gain r₀")
    _set_param_ticks(axes[1, 1], alpha_vals, r0_vals)
    fig.colorbar(im_d, ax=axes[1, 1], shrink=0.82)

    ri = len(r0_vals) - 1
    ax_c = axes[1, 2]
    l1 = ax_c.plot(alpha_vals, res_b04["var_fcd"].reshape(shape)[ri], "o-", color="#1f77b4", label="var(FCD)")
    ax_c.set_xlabel("Excitatory gain α")
    ax_c.set_ylabel("var(FCD)", color="#1f77b4")
    ax_c.tick_params(axis="y", labelcolor="#1f77b4")
    ax_c2 = ax_c.twinx()
    l2 = ax_c2.plot(alpha_vals, res_b04["d_typ"].reshape(shape)[ri], "s-", color="#d62728", label="d_typ")
    ax_c2.set_ylabel("d_typ", color="#d62728")
    ax_c2.tick_params(axis="y", labelcolor="#d62728")
    ax_c.set_title(f"C  α-Slice at r₀ = {r0_vals[ri]:.2f} mV⁻¹", fontweight="bold", pad=22)
    lines = l1 + l2
    ax_c.legend(
        lines,
        [ln.get_label() for ln in lines],
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        fontsize=8.5,
    )
    ax_c.grid(alpha=0.25)
    fig.suptitle("Coronel-Oliveros et al. (2021) Figs. 6–7 — Clarkson-Distance FCD Dynamics", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    return fig

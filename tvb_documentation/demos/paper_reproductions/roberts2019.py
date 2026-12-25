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
"""Roberts et al. (2019) metastable brain waves helpers & figures.

Reference:
    Roberts, J. A., Gollo, L. L., Abeysuriya, R. G., Roberts, G., Mitchell, P. B.,
    Woolrich, M. W., & Breakspear, M. (2019). Metastable brain waves.
    Nature Communications, 10, 1056. https://doi.org/10.1038/s41467-019-08999-0
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from scipy import signal, stats

from tvb.analyzers import waves
from tvb.datatypes.connectivity import Connectivity
from tvb.simulator import integrators, models, monitors
from tvb.simulator.mosaic import NetworkSet, Simulator, Subnetwork, intra
from tvb.simulator.mosaic.coupling import HyperbolicTangent


def _row_normalize(weights: np.ndarray) -> np.ndarray:
    w = np.array(weights, dtype=np.float64, copy=True)
    np.fill_diagonal(w, 0.0)
    rs = w.sum(axis=1, keepdims=True)
    return np.divide(w, rs, out=np.zeros_like(w), where=rs > 0.0)


def load_connectome_96(tau_ms: float = 1.0, cv_m_s: float = 10.0) -> Dict[str, object]:
    """Load TVB's bundled 96-region connectome with balanced 48/48 hemispheres."""
    conn = Connectivity.from_file("connectivity_96.zip")
    conn.configure()
    w_raw = np.array(conn.weights, dtype=np.float64)
    np.fill_diagonal(w_raw, 0.0)
    w_sym = 0.5 * (w_raw + w_raw.T)
    w_norm = _row_normalize(w_sym)
    centres = np.asarray(conn.centres, dtype=np.float64)
    tract_mm = 0.5 * (conn.tract_lengths + conn.tract_lengths.T)
    np.fill_diagonal(tract_mm, 0.0)
    # Fallback Euclidean distance where tract length is missing
    euclid_mm = np.linalg.norm(centres[:, None, :] - centres[None, :, :], axis=-1)
    lengths_mm = np.where(tract_mm > 0.0, tract_mm, euclid_mm)
    np.fill_diagonal(lengths_mm, 0.0)
    unif_len_mm = np.full_like(w_norm, float(tau_ms) * float(cv_m_s))
    np.fill_diagonal(unif_len_mm, 0.0)
    left_mask = centres[:, 0] < 0.0
    right_mask = ~left_mask
    return {
        "weights": w_norm,
        "weights_sym": w_sym,
        "centres": centres,
        "lengths_mm": lengths_mm,
        "uniform_lengths_mm": unif_len_mm,
        "left_mask": left_mask,
        "right_mask": right_mask,
        "labels": np.asarray(conn.region_labels),
        "cv_m_s": float(cv_m_s),
        "tau_ms": float(tau_ms),
    }


def make_initial_state(n_nodes: int, seed: int = 42) -> np.ndarray:
    """Create random initial state ``(3, n_nodes, 1)`` for ``LarterBreakspear``."""
    rng = np.random.default_rng(seed)
    ic = np.zeros((3, n_nodes, 1), dtype=np.float32)
    ic[0, :, 0] = rng.uniform(-0.3, 0.3, n_nodes)
    ic[1, :, 0] = rng.uniform(0.1, 0.6, n_nodes)
    ic[2, :, 0] = rng.uniform(-0.2, 0.2, n_nodes)
    return ic


def build_lb_mosaic(
    conn: Dict[str, object],
    *,
    c: float = 0.6,
    tau_ms: float = 1.0,
    dt: float = 0.2,
    tavg_period: float = 1.0,
    weights_override: Optional[np.ndarray] = None,
) -> Tuple[NetworkSet, models.LarterBreakspear]:
    """Construct a ``LarterBreakspear`` mosaic matching Roberts et al. (2019) Eqs. (1)–(6).

    ``HyperbolicTangent(a=0.5, b=1.0, midpoint=0.0, sigma=0.65)`` implements
    the exact excitatory firing-rate sigmoid ``Q_V(V) = 0.5 * (1 + tanh(V / 0.65))``.
    """
    w = _row_normalize(conn["weights"] if weights_override is None else weights_override)
    n_nodes = w.shape[0]
    cv_m_s = float(conn["cv_m_s"])
    lmat = np.full_like(w, float(tau_ms) * cv_m_s)
    np.fill_diagonal(lmat, 0.0)
    lb = models.LarterBreakspear(
        C=np.array([float(c)]),
        aee=np.array([0.4]),
        aei=np.array([2.0]),
        aie=np.array([2.0]),
        ane=np.array([1.0]),
        ani=np.array([0.4]),
        rNMDA=np.array([0.25]),
        gCa=np.array([1.1]),
        gNa=np.array([6.7]),
        gK=np.array([2.0]),
        gL=np.array([0.5]),
        d_V=np.array([0.65]),
        d_Z=np.array([0.7]),
        Iext=np.array([0.3]),
        b=np.array([0.1]),
        phi=np.array([0.7]),
    )
    sn = Subnetwork(
        name="ctx",
        model=lb,
        scheme=integrators.HeunDeterministic(dt=float(dt)),
        nnodes=n_nodes,
        monitors=[monitors.TemporalAverage(period=float(tavg_period))],
    )
    qv_coupling = HyperbolicTangent(a=0.5, b=1.0, midpoint=0.0, sigma=0.65)
    sn.projections = [intra(sn, "V", "V", weights=w, lengths=lmat, cv=cv_m_s, coupling=qv_coupling)]
    net = NetworkSet(subnets=[sn]).configure()
    return net, lb


def extract_hilbert_phases(v_ts: np.ndarray) -> np.ndarray:
    """Compute instantaneous Hilbert phase ``(T, N)`` from zero-mean membrane potential."""
    vc = v_ts - np.mean(v_ts, axis=0, keepdims=True)
    return np.angle(signal.hilbert(vc, axis=0))


def run_lb_simulation(
    conn: Dict[str, object],
    *,
    c: float = 0.6,
    tau_ms: float = 1.0,
    sim_len_ms: float = 6000.0,
    burn_in_ms: float = 1000.0,
    dt: float = 0.2,
    tavg_period: float = 1.0,
    weights_override: Optional[np.ndarray] = None,
    seed: int = 42,
) -> Dict[str, object]:
    """Run ``LarterBreakspear`` simulation and return post-burn-in voltage and phases."""
    net, _ = build_lb_mosaic(
        conn, c=c, tau_ms=tau_ms, dt=dt, tavg_period=tavg_period, weights_override=weights_override
    )
    n_nodes = conn["weights"].shape[0]
    ic = make_initial_state(n_nodes, seed=seed)
    sim = Simulator(nets=net, simulation_length=float(sim_len_ms), backend="cpp").configure()
    sim.run(initial_conditions=[ic])
    t_ms, y = sim.local_results["ctx"][0]
    keep = t_ms >= float(burn_in_ms)
    v_post = np.asarray(y[keep, 0, :, 0], dtype=np.float64)
    t_post = np.asarray(t_ms[keep], dtype=np.float64)
    phases = extract_hilbert_phases(v_post)
    return {"t_ms": t_post, "V": v_post, "phases": phases, "backend": sim.backend}


def compute_sync_metrics(
    phases: np.ndarray, centres: np.ndarray, radius_mm: float = 25.0
) -> Dict[str, float]:
    """Compute local/global Kuramoto order and amplitude turbulence via ``tvb.analyzers.waves``."""
    dmat = np.linalg.norm(centres[:, None, :] - centres[None, :, :], axis=-1)
    kernel = (dmat <= float(radius_mm)).astype(np.float64)
    r_local_mat = waves.local_kuramoto_order(phases, kernel)
    r_global_ts = np.abs(np.mean(np.exp(1j * phases), axis=1))
    turb = waves.amplitude_turbulence(phases, kernel, is_phase=True)
    return {
        "r_local": float(np.mean(r_local_mat)),
        "r_global": float(np.mean(r_global_ts)),
        "turbulence": float(turb),
    }


def _window_lag_xcorr(a: np.ndarray, b: np.ndarray, max_lag: int) -> np.ndarray:
    """Compute overlap-normalized lagged cross-correlation (avoids ``(n-|lag|)/n`` attenuation)."""
    a0 = a - a.mean()
    b0 = b - b.mean()
    out = np.zeros(2 * max_lag + 1, dtype=np.float64)
    n = len(a0)
    for idx, lag in enumerate(range(-max_lag, max_lag + 1)):
        if lag < 0:
            a_sl, b_sl = a0[: n + lag], b0[-lag:]
        elif lag > 0:
            a_sl, b_sl = a0[lag:], b0[: n - lag]
        else:
            a_sl, b_sl = a0, b0
        denom = float(np.linalg.norm(a_sl) * np.linalg.norm(b_sl))
        out[idx] = float(np.dot(a_sl, b_sl) / denom) if denom >= 1e-12 else 0.0
    return out


def _detect_dwell_times(inv_var: np.ndarray, t_centres_ms: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    thr = float(np.mean(inv_var))
    above = inv_var > thr
    trans_idx: List[int] = []
    start = None
    for i, flag in enumerate(above):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            peak = start + int(np.argmax(inv_var[start:i]))
            trans_idx.append(peak)
            start = None
    if start is not None:
        trans_idx.append(start + int(np.argmax(inv_var[start:])))
    trans_t = t_centres_ms[np.asarray(trans_idx, dtype=int)] if trans_idx else np.array([], dtype=np.float64)
    dwell = np.diff(trans_t) if len(trans_t) > 1 else np.array([], dtype=np.float64)
    return trans_t, dwell


def compute_interhemispheric_cc(
    phases: np.ndarray,
    left_mask: np.ndarray,
    right_mask: np.ndarray,
    *,
    fs_hz: float = 1000.0,
    win_ms: float = 100.0,
    step_ms: float = 10.0,
    max_lag_ms: float = 25.0,
) -> Dict[str, np.ndarray]:
    """Compute sliding-window interhemispheric cross-correlation ``C(t, l)`` & dwell times."""
    r_l = np.abs(np.mean(np.exp(1j * phases[:, left_mask]), axis=1))
    r_r = np.abs(np.mean(np.exp(1j * phases[:, right_mask]), axis=1))
    win_n = max(10, int(round(win_ms * fs_hz / 1000.0)))
    step_n = max(1, int(round(step_ms * fs_hz / 1000.0)))
    max_lag = max(1, int(round(max_lag_ms * fs_hz / 1000.0)))
    starts = np.arange(0, max(1, len(r_l) - win_n + 1), step_n)
    cc = np.empty((len(starts), 2 * max_lag + 1), dtype=np.float64)
    for idx, s in enumerate(starts):
        cc[idx] = _window_lag_xcorr(r_l[s : s + win_n], r_r[s : s + win_n], max_lag)
    t_centres_ms = (starts + 0.5 * win_n) * (1000.0 / fs_hz)
    lags_ms = np.arange(-max_lag, max_lag + 1) * (1000.0 / fs_hz)
    var_l = np.var(cc, axis=1)
    inv_var = 1.0 / np.maximum(var_l, 1e-6)
    trans_t, dwell = _detect_dwell_times(inv_var, t_centres_ms)
    return {
        "cc": cc,
        "t_ms": t_centres_ms,
        "lags_ms": lags_ms,
        "inv_var": inv_var,
        "trans_t_ms": trans_t,
        "dwell_ms": dwell,
        "r_l": r_l,
        "r_r": r_r,
    }


def make_phase_randomized_surrogate(v_ts: np.ndarray, seed: int = 42) -> np.ndarray:
    """Create FFT phase-randomized surrogate preserving per-node power spectra.

    Independent random phases per node break cross-node wave structure while
    preserving each node's amplitude spectrum.
    """
    rng = np.random.default_rng(seed)
    n_t, _ = v_ts.shape
    fft_vals = np.fft.rfft(v_ts - v_ts.mean(axis=0, keepdims=True), axis=0)
    node_jitter = rng.uniform(0.0, 2.0 * np.pi, size=fft_vals.shape)
    node_jitter[0, :] = 0.0
    if n_t % 2 == 0:
        node_jitter[-1, :] = 0.0
    surr_fft = np.abs(fft_vals) * np.exp(1j * node_jitter)
    return np.fft.irfft(surr_fft, n=n_t, axis=0)


def compute_velocity_recurrence(velocity: np.ndarray, stride: int = 20) -> np.ndarray:
    """Compute mean unit-vector velocity alignment ``<v_i . v_j>`` across times."""
    v_sub = velocity[::stride]
    norms = np.linalg.norm(v_sub, axis=-1, keepdims=True)
    unit_v = np.divide(v_sub, norms, out=np.zeros_like(v_sub), where=norms > 1e-12)
    flat = unit_v.reshape(unit_v.shape[0], -1)
    n_nodes = unit_v.shape[1]
    return (flat @ flat.T) / float(n_nodes)


def randomize_edges_symmetric(weights: np.ndarray, frac: float, seed: int = 42) -> np.ndarray:
    """Swap upper-triangular edge weights for proportion ``frac`` (Roberts Fig. 10b)."""
    rng = np.random.default_rng(seed)
    w = np.array(weights, dtype=np.float64, copy=True)
    n = w.shape[0]
    iu, ju = np.triu_indices(n, k=1)
    vals = w[iu, ju].copy()
    k = int(round(np.clip(frac, 0.0, 1.0) * len(vals)))
    if k > 1:
        idx = rng.choice(len(vals), size=k, replace=False)
        vals[idx] = rng.permutation(vals[idx])
    out = np.zeros_like(w)
    out[iu, ju] = vals
    out[ju, iu] = vals
    return _row_normalize(out)


def make_exponential_network(lengths_mm: np.ndarray, slope: float = -0.025) -> np.ndarray:
    """Build synthetic pure exponential distance-rule connectome (Roberts Fig. 10c)."""
    w = np.power(10.0, float(slope) * lengths_mm)
    np.fill_diagonal(w, 0.0)
    return _row_normalize(w)


def _scatter_cortex_top(ax, centres: np.ndarray, values: np.ndarray, cmap: str, vmin=None, vmax=None, s: float = 55.0):
    sc = ax.scatter(centres[:, 0], centres[:, 1], c=values, cmap=cmap, vmin=vmin, vmax=vmax, s=s, edgecolors="k", linewidths=0.35)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    return sc


def plot_fig1_wave_snapshots(
    t_ms: np.ndarray, v_ts: np.ndarray, centres: np.ndarray, start_idx: int = 400, step: int = 3,
    label: str = "c=0.6, τ=1 ms",
) -> plt.Figure:
    """Plot six sequential top-view cortical snapshots of membrane potential ``V(t)``.

    Colour limits are the 5–95 percentiles of the *whole* post-burn-in trace (not just the
    six displayed frames) so all panels share a consistent scale.
    """
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.2), constrained_layout=True)
    idxs = [start_idx + i * step for i in range(6)]
    vmin, vmax = np.percentile(v_ts, [5, 95])
    last_sc = None
    for ax, idx in zip(axes.ravel(), idxs):
        last_sc = _scatter_cortex_top(ax, centres, v_ts[idx], cmap="RdBu_r", vmin=vmin, vmax=vmax, s=68.0)
        ax.set_title(f"t = +{idx * (t_ms[1] - t_ms[0]) - idxs[0] * (t_ms[1] - t_ms[0]):.0f} ms")
    fig.colorbar(last_sc, ax=axes, shrink=0.82, label="Pyramidal potential V (a.u.)")
    fig.suptitle(f"Roberts et al. (2019) Fig. 1 — Large-Scale Wave Snapshots ({label})", fontweight="bold")
    return fig


def plot_fig2_wave_speeds(wave_res: Dict[str, object], centres: np.ndarray) -> plt.Figure:
    """Plot instantaneous speed distribution, nodal speed histogram, midline trend, and map."""
    vel = np.asarray(wave_res["velocity"], dtype=np.float64)
    spd_m_s = np.linalg.norm(vel, axis=-1) / 1000.0  # mm/s -> m/s
    valid = spd_m_s[(spd_m_s > 0.05) & (spd_m_s < 200.0)]
    nodal_mean = np.array([
        np.median(spd_m_s[:, i][(spd_m_s[:, i] > 0.05) & (spd_m_s[:, i] < 200.0)])
        if np.any((spd_m_s[:, i] > 0.05) & (spd_m_s[:, i] < 200.0)) else 0.0
        for i in range(centres.shape[0])
    ])

    fig, axes = plt.subplots(1, 4, figsize=(15.0, 3.6), constrained_layout=True)
    axes[0].hist(np.log10(valid), bins=40, density=True, color="#3b6ea5", alpha=0.85)
    axes[0].set_xlabel(r"$\log_{10}$(speed [m s$^{-1}$])")
    axes[0].set_ylabel("PDF")
    axes[0].set_title(f"Instantaneous (med={np.median(valid):.1f} m/s)")

    pos = nodal_mean[nodal_mean > 0]
    axes[1].hist(pos, bins=18, density=True, color="#7aa6c2", alpha=0.75)
    if len(pos) > 3 and np.std(pos) > 1e-6:
        xs = np.linspace(pos.min(), pos.max(), 120)
        axes[1].plot(xs, stats.gaussian_kde(pos)(xs), color="#b22222", lw=1.8)
    axes[1].set_xlabel(r"Nodal median speed [m s$^{-1}$]")
    axes[1].set_title("Nodal Distribution")

    dist_mid = np.abs(centres[:, 0])
    r_val, p_val = stats.pearsonr(dist_mid, nodal_mean)
    axes[2].scatter(dist_mid, nodal_mean, s=28, color="#2c3e50", alpha=0.8)
    axes[2].set_xlabel("Distance from midline |x| (mm)")
    axes[2].set_ylabel(r"Speed [m s$^{-1}$]")
    axes[2].set_title(f"Midline Trend (r={r_val:.2f}, p={p_val:.2g})")

    sc = _scatter_cortex_top(axes[3], centres, nodal_mean, cmap="viridis", s=52.0)
    fig.colorbar(sc, ax=axes[3], shrink=0.8, label=r"m s$^{-1}$")
    axes[3].set_title("Cortical Speed Map")
    fig.suptitle("Roberts et al. (2019) Fig. 2 — Wave Propagation Speeds", fontweight="bold")
    return fig


def plot_fig3_4_transitions_dwell(cc_res: Dict[str, np.ndarray]) -> plt.Figure:
    """Plot interhemispheric cross-correlation, transitions, and dwell-time distribution."""
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 6.8), constrained_layout=True)
    cc = cc_res["cc"]
    t_ms = cc_res["t_ms"]
    lags = cc_res["lags_ms"]
    im = axes[0, 0].pcolormesh(t_ms, lags, cc.T, cmap="RdBu_r", vmin=-1.0, vmax=1.0, shading="auto")
    for tt in cc_res["trans_t_ms"]:
        axes[0, 0].axvline(tt, color="k", lw=0.6, alpha=0.55)
    axes[0, 0].set_ylabel("Lag (ms)")
    axes[0, 0].set_title("Interhemispheric Cross-Correlation C(t, l)")
    fig.colorbar(im, ax=axes[0, 0], shrink=0.85)

    iv = cc_res["inv_var"]
    axes[0, 1].plot(t_ms, iv, color="#2c3e50", lw=1.0)
    axes[0, 1].axhline(iv.mean(), color="#c0392b", ls="--", lw=1.2, label="Mean threshold")
    axes[0, 1].set_xlabel("Time (ms)")
    axes[0, 1].set_ylabel(r"1 / Var$_l$[C(t, l)]")
    axes[0, 1].set_title(f"Transition Detector ({len(cc_res['trans_t_ms'])} transitions)")
    axes[0, 1].legend(frameon=False)

    dwell = cc_res["dwell_ms"]
    if len(dwell) > 2:
        axes[1, 0].hist(dwell, bins=20, density=True, color="#3b6ea5", alpha=0.82)
        axes[1, 0].axvline(np.median(dwell), color="#c0392b", ls="--", label=f"Median = {np.median(dwell):.0f} ms")
        axes[1, 0].legend(frameon=False)
        sd = np.sort(dwell)
        ucdf = 1.0 - np.arange(1, len(sd) + 1) / (len(sd) + 1.0)
        axes[1, 1].loglog(sd, ucdf, "ko", ms=4, alpha=0.8, label="Model 1-CDF")
        loc, scale = stats.expon.fit(sd, floc=0.0)
        ks_exp = stats.kstest(sd, "expon", args=(loc, scale))
        s_log, loc_l, sc_l = stats.lognorm.fit(sd, floc=0.0)
        ks_log = stats.kstest(sd, "lognorm", args=(s_log, loc_l, sc_l))
        # AIC: expon has 1 free param (scale, loc fixed at 0), lognorm has 2 (s, scale)
        n_d = len(sd)
        ll_exp = float(np.sum(stats.expon.logpdf(sd, loc=loc, scale=scale)))
        ll_log = float(np.sum(stats.lognorm.logpdf(sd, s_log, loc=loc_l, scale=sc_l)))
        aic_exp = 2 * 1 - 2 * ll_exp
        aic_log = 2 * 2 - 2 * ll_log
        print(
            f"Dwell-time fits (n={n_d}): KS expon D={ks_exp.statistic:.4f} p={ks_exp.pvalue:.3g} | "
            f"KS lognorm D={ks_log.statistic:.4f} p={ks_log.pvalue:.3g} | "
            f"AIC expon={aic_exp:.1f} vs lognorm={aic_log:.1f} (lower=better)"
        )
        axes[1, 1].loglog(
            sd, 1.0 - stats.expon.cdf(sd, loc=loc, scale=scale), "c-", lw=1.6,
            label=f"Exponential (KS D={ks_exp.statistic:.3f}, p={ks_exp.pvalue:.2g})",
        )
        axes[1, 1].loglog(
            sd, 1.0 - stats.lognorm.cdf(sd, s_log, loc=loc_l, scale=sc_l), "b--", lw=1.6,
            label=f"Lognormal (KS D={ks_log.statistic:.3f}, p={ks_log.pvalue:.2g})",
        )
        axes[1, 1].legend(frameon=False, fontsize=8.5)
    # Pin decade-only ticks on the log-log upper-tail panel so major/minor labels never collide
    # (the dwell sample grew from ~34 to ~225 events, which crowds the default minor ticks).
    axes[1, 1].xaxis.set_major_locator(mticker.LogLocator(base=10.0, numticks=6))
    axes[1, 1].xaxis.set_minor_locator(mticker.NullLocator())
    axes[1, 1].xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    axes[1, 1].yaxis.set_major_locator(mticker.LogLocator(base=10.0, numticks=6))
    axes[1, 1].yaxis.set_minor_locator(mticker.NullLocator())
    axes[1, 1].yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    axes[1, 0].set_xlabel("Dwell time (ms)")
    axes[1, 0].set_ylabel("PDF")
    axes[1, 0].set_title("Metastable Dwell-Time PDF")
    axes[1, 1].set_xlabel("Dwell time (ms)")
    axes[1, 1].set_ylabel("1 - CDF")
    axes[1, 1].set_title("Upper Tail Distribution")
    fig.suptitle("Roberts et al. (2019) Figs. 3–4 — Metastable Transitions & Dwell Times", fontweight="bold")
    return fig


def plot_fig5_6_recurrence_flow(
    v_ts: np.ndarray,
    phases: np.ndarray,
    centres: np.ndarray,
    wave_res: Dict[str, object],
    *,
    snap_idx: int = 400,
    seed: int = 42,
) -> plt.Figure:
    """Plot velocity-field recurrence (model vs surrogate) and phase-flow quiver snapshot."""
    vel_mod = np.asarray(wave_res["velocity"], dtype=np.float64)
    rec_mod = compute_velocity_recurrence(vel_mod, stride=25)
    surr_v = make_phase_randomized_surrogate(v_ts, seed=seed)
    surr_ph = extract_hilbert_phases(surr_v)
    surr_res = waves.detect_phase_waves(surr_ph, centres, dt_s=0.001)
    rec_surr = compute_velocity_recurrence(np.asarray(surr_res["velocity"], dtype=np.float64), stride=25)

    fig, axes = plt.subplots(1, 4, figsize=(15.5, 3.6), constrained_layout=True)
    im0 = axes[0].imshow(rec_mod, cmap="RdBu_r", vmin=-1.0, vmax=1.0, origin="lower")
    axes[0].set_title("Model Recurrence")
    axes[0].set_xlabel("Time index")
    axes[0].set_ylabel("Time index")
    fig.colorbar(im0, ax=axes[0], shrink=0.78)

    im1 = axes[1].imshow(rec_surr, cmap="RdBu_r", vmin=-1.0, vmax=1.0, origin="lower")
    axes[1].set_title("Fourier Surrogate")
    axes[1].set_xlabel("Time index")
    fig.colorbar(im1, ax=axes[1], shrink=0.78)

    iu = np.triu_indices(rec_mod.shape[0], k=1)
    ks_rec = stats.ks_2samp(rec_mod[iu], rec_surr[iu])
    print(
        f"Velocity recurrence model vs Fourier surrogate: KS 2-sample D={ks_rec.statistic:.4f}, "
        f"p={ks_rec.pvalue:.3g} (n_mod={len(rec_mod[iu])}, n_surr={len(rec_surr[iu])})"
    )
    axes[2].hist(rec_mod[iu], bins=35, density=True, alpha=0.65, color="#3b6ea5", label="Model")
    axes[2].hist(rec_surr[iu], bins=35, density=True, alpha=0.55, color="#c0392b", label="Surrogate")
    axes[2].set_xlabel(r"Alignment $\langle \hat{v}_i \cdot \hat{v}_j \rangle$")
    axes[2].set_ylabel("PDF")
    axes[2].set_title(f"Recurrence Distribution (KS D={ks_rec.statistic:.3f}, p={ks_rec.pvalue:.2g})")
    axes[2].legend(frameon=False)

    idx = min(snap_idx, vel_mod.shape[0] - 1)
    vx, vy = vel_mod[idx, :, 0], vel_mod[idx, :, 1]
    mag = np.hypot(vx, vy)
    safe = np.where(mag > 1e-6, mag, 1.0)
    _scatter_cortex_top(axes[3], centres, phases[idx], cmap="twilight", vmin=-np.pi, vmax=np.pi, s=36.0)
    axes[3].quiver(centres[:, 0], centres[:, 1], vx / safe, vy / safe, color="k", scale=14, width=0.006, alpha=0.85)
    axes[3].set_title(f"Phase Flow Vectors (t={idx} ms)")
    fig.suptitle("Roberts et al. (2019) Figs. 5–6 — Recurrence & Phase Flow", fontweight="bold")
    return fig


def plot_fig8_param_sweep(
    c_vals: Sequence[float],
    tau_vals: Sequence[float],
    fc_grid: np.ndarray,
    metrics: Dict[str, np.ndarray],
) -> plt.Figure:
    """Plot FC matrix grid and order-parameter summaries across ``(c, tau)``."""
    nc, nt = len(c_vals), len(tau_vals)
    fig = plt.figure(figsize=(14.0, 5.2), constrained_layout=True)
    gs = fig.add_gridspec(nc, nt + 2)
    for ic in range(nc):
        for it in range(nt):
            ax = fig.add_subplot(gs[ic, it])
            ax.imshow(fc_grid[ic, it], cmap="RdBu_r", vmin=-1.0, vmax=1.0)
            ax.set_xticks([])
            ax.set_yticks([])
            if ic == 0:
                ax.set_title(f"τ = {tau_vals[it]:g} ms")
            if it == 0:
                ax.set_ylabel(f"c = {c_vals[ic]:.1f}")

    for k, (key, title, cmap) in enumerate([("r_local", "R_local", "viridis"), ("turbulence", "Turbulence std(R_loc)", "magma")]):
        ax = fig.add_subplot(gs[:, nt + k])
        # origin="upper" matches the FC panels above (row 0 = smallest c at the top)
        im = ax.imshow(metrics[key], cmap=cmap, aspect="auto", origin="upper")
        ax.set_xticks(range(nt))
        ax.set_xticklabels([f"{t:g}" for t in tau_vals])
        ax.set_yticks(range(nc))
        ax.set_yticklabels([f"{c:.1f}" for c in c_vals])
        ax.set_xlabel("τ (ms)")
        ax.set_ylabel("c")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, shrink=0.72)
    fig.suptitle("Roberts et al. (2019) Fig. 8 — Coupling (c) × Delay (τ) Regimes", fontweight="bold")
    return fig


def plot_fig10_surrogates(rand_res: Dict[str, np.ndarray], exp_res: Dict[str, np.ndarray]) -> plt.Figure:
    """Plot local/global synchrony & turbulence across randomized and exponential networks."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0), constrained_layout=True)
    ax0 = axes[0]
    p = rand_res["fracs"]
    ax0.plot(p, rand_res["r_local"], "o-", color="#1f77b4", lw=2.0, label="R_local")
    ax0.plot(p, rand_res["r_global"], "s--", color="#d62728", lw=2.0, label="R_global")
    ax0.plot(p, rand_res["turbulence"], "^:", color="#2ca02c", lw=1.8, label="Turbulence")
    ax0.set_xlabel("Proportion of randomized edges")
    ax0.set_ylabel("Synchrony / Turbulence")
    ax0.set_ylim(0.0, 1.05)
    ax0.set_title("Fig. 10b — Progressive Edge Randomization")
    ax0.legend(frameon=False)

    ax1 = axes[1]
    sl = exp_res["slopes"]
    ax1.plot(sl, exp_res["r_local"], "o-", color="#1f77b4", lw=2.0, label="R_local")
    ax1.plot(sl, exp_res["r_global"], "s--", color="#d62728", lw=2.0, label="R_global")
    ax1.plot(sl, exp_res["turbulence"], "^:", color="#2ca02c", lw=1.8, label="Turbulence")
    ax1.set_xlabel(r"Exponential slope ($\log_{10} W$ vs distance [mm$^{-1}$])")
    ax1.set_ylabel("Synchrony / Turbulence")
    ax1.set_ylim(0.0, 1.05)
    ax1.set_title("Fig. 10c — Pure Exponential Distance Rule")
    ax1.legend(frameon=False)
    fig.suptitle("Roberts et al. (2019) Fig. 10 — Spatial Embedding & Distance-Rule Surrogates", fontweight="bold")
    return fig

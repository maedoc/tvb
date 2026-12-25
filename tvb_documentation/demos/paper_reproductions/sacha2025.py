# -*- coding: utf-8 -*-
#
# TheVirtualBrain-Scientific Package. This package holds all simulators, and
# analysers necessary to run brain-simulations. You can use it stand alone or
# in conjunction with TheVirtualBrain-Framework Package.
#
# (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
# GPL-3.0-or-later
#
"""Helpers for Sacha et al. (2025) molecular anesthesia & NREM TVB demo.

Citation: Sacha, M., Tesler, F., Cofre, R., & Destexhe, A. (2025).
A computational approach to evaluate how molecular mechanisms impact
large-scale brain activity. Nature Computational Science, 5(5):405-417.
DOI: 10.1038/s43588-025-00796-8 (CC-BY 4.0).
Archive: https://doi.org/10.5281/zenodo.15035287 (CC-BY 4.0).
"""

from __future__ import annotations

import io
import warnings
import zipfile
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr
from tvb.analyzers import complexity, fcd, spectral
from tvb.simulator import integrators, models, monitors
from tvb.simulator.mosaic import NetworkSet, Simulator, Subnetwork, intra, pulse_stim
from tvb.simulator.mosaic.coupling import Linear

from . import data_utils

ZENODO_SACHA_URL = (
    "https://zenodo.org/api/records/15035287/files/"
    "paper_pipeline_hub-master.zip/content"
)
ZIP_ROOT = "paper_pipeline_hub-master"

# Transfer-function polynomial coefficients from parameter_M_Berlin_new.py
P_E_DEFAULT = np.array(
    [
        -0.05017034,
        0.00451531,
        -0.00794377,
        -0.00208418,
        -0.00054697,
        0.00341614,
        -0.01156433,
        0.00194753,
        0.00274079,
        -0.01066769,
    ],
    dtype=np.float64,
)
P_I_DEFAULT = np.array(
    [
        -0.05184978,
        0.00615930,
        -0.01403522,
        0.00166511,
        -0.00205590,
        0.00318432,
        -0.03112775,
        0.00656668,
        0.00171829,
        -0.04516385,
    ],
    dtype=np.float64,
)

STATE_ORDER = ("wake", "nrem", "propofol", "ketamine")
STATE_CONFIGS: Dict[str, Dict[str, object]] = {
    "wake": {
        "label": "Wake (AI)",
        "color": "#2b6cb0",
        "b_e": 5.0,
        "tau_i": 5.0,
        "tau_e": 5.0,
        "iext": 0.315e-3,
    },
    "nrem": {
        "label": r"NREM (high $b_e$)",
        "color": "#2f855a",
        "b_e": 120.0,
        "tau_i": 5.0,
        "tau_e": 5.0,
        "iext": 0.315e-3,
    },
    "propofol": {
        "label": r"Propofol (high $\tau_i$)",
        "color": "#805ad5",
        "b_e": 30.0,
        "tau_i": 7.0,
        "tau_e": 5.0,
        "iext": 0.315e-3,
    },
    "ketamine": {
        "label": r"Ketamine (low $\tau_e$)",
        "color": "#c05621",
        "b_e": 30.0,
        "tau_i": 5.0,
        "tau_e": 3.75,
        "iext": 0.315e-3,
    },
}


def _read_ql_connectome(zf: zipfile.ZipFile) -> Dict[str, object]:
    """Read the 68-region QL_20120814 connectome from the Zenodo ZIP."""
    conn_zip_path = (
        f"{ZIP_ROOT}/TVB/tvb_model_reference/data/QL_20120814/Connectivity.zip"
    )
    prefix = "QL_20120814_Connectivity"
    with zipfile.ZipFile(io.BytesIO(zf.read(conn_zip_path))) as cz:
        weights = np.loadtxt(
            io.BytesIO(cz.read(f"{prefix}/weights.txt")), dtype=np.float64
        )
        lengths = np.loadtxt(
            io.BytesIO(cz.read(f"{prefix}/tract_lengths.txt")), dtype=np.float64
        )
        labels, centres = data_utils._read_centres_bytes(
            cz.read(f"{prefix}/centres.txt")
        )
    np.fill_diagonal(weights, 0.0)
    col_sums = np.sum(weights, axis=0, keepdims=True)
    w_norm = weights / (col_sums + 1e-12)
    return {
        "weights_raw": weights,
        "weights": w_norm,
        "lengths_mm": lengths,
        "labels": labels,
        "centres": centres,
    }


def _read_precalc_bifurcations(zf: zipfile.ZipFile) -> Dict[str, np.ndarray]:
    """Load precomputed critical adaptation thresholds from Zenodo archive."""
    base = f"{ZIP_ROOT}/Dyn_Analysis"
    b_thr_e = np.load(io.BytesIO(zf.read(f"{base}/dynamical_precalc/b_thresh_tau_e.npy")))
    b_thr_i = np.load(io.BytesIO(zf.read(f"{base}/trials/b_thresh_tau_i.npy")))
    return {
        "tau_e_vals": np.asarray(b_thr_e[:, 0], dtype=np.float64),
        "b_crit_tau_e": np.asarray(b_thr_e[:, 2], dtype=np.float64),
        "tau_i_vals": np.asarray(b_thr_i[:, 1], dtype=np.float64),
        "b_crit_tau_i": np.asarray(b_thr_i[:, 2], dtype=np.float64),
    }


def _synthetic_fallback() -> Dict[str, object]:
    dk68 = data_utils.load_dk68_connectome(speed_m_s=4.0)
    w_raw = np.asarray(dk68["weights_raw"], dtype=np.float64)
    np.fill_diagonal(w_raw, 0.0)
    w_norm = w_raw / (np.sum(w_raw, axis=0, keepdims=True) + 1e-12)
    tau_e = np.linspace(2.0, 6.9, 50)
    tau_i = np.linspace(3.0, 7.1, 42)
    precalc = {
        "tau_e_vals": tau_e,
        "b_crit_tau_e": np.clip(14.0 * (tau_e - 2.5), 0.0, 60.0),
        "tau_i_vals": tau_i,
        "b_crit_tau_i": np.clip(48.0 - 11.0 * (tau_i - 3.0), 0.0, 60.0),
    }
    return {
        "weights_raw": w_raw,
        "weights": w_norm,
        "lengths_mm": np.asarray(dk68["lengths_mm"], dtype=np.float64),
        "labels": np.asarray(dk68["labels"]),
        "centres": np.asarray(dk68["centres"], dtype=np.float64),
        "precalc": precalc,
        "is_synthetic": True,
    }


def load_sacha2025_data(synthetic: bool = False) -> Dict[str, object]:
    """Load QL_20120814 connectome and bifurcation curves from Zenodo 15035287."""
    if synthetic:
        warnings.warn("Using synthetic fallback (bundled DK-68) for sacha2025.")
        return _synthetic_fallback()
    try:
        zip_path = data_utils.cache_dir("sacha2025") / "paper_pipeline_hub-master.zip"
        data_utils.ensure_file(ZENODO_SACHA_URL, zip_path, timeout=180)
        with zipfile.ZipFile(zip_path) as zf:
            conn = _read_ql_connectome(zf)
            precalc = _read_precalc_bifurcations(zf)
        conn["precalc"] = precalc
        conn["is_synthetic"] = False
        conn["zip_path"] = str(zip_path)
        return conn
    except Exception as exc:
        warnings.warn(
            f"Could not download Sacha et al. (2025) Zenodo archive ({exc}); "
            "falling back to TVB bundled DK-68 connectome."
        )
        return _synthetic_fallback()


def build_zerlaut_model(
    b_e: float = 5.0,
    tau_i: float = 5.0,
    tau_e: float = 5.0,
    iext: float = 0.315e-3,
    weight_noise: float = 1e-4,
) -> models.ZerlautAdaptationSecondOrder:
    """Create a stock TVB ZerlautAdaptationSecondOrder model for one molecular state."""
    return models.ZerlautAdaptationSecondOrder(
        g_L=np.array([10.0]),
        E_L_e=np.array([-64.0]),
        E_L_i=np.array([-65.0]),
        C_m=np.array([200.0]),
        a_e=np.array([0.0]),
        a_i=np.array([0.0]),
        b_e=np.array([float(b_e)]),
        b_i=np.array([0.0]),
        tau_w_e=np.array([500.0]),
        tau_w_i=np.array([1.0]),
        E_e=np.array([0.0]),
        E_i=np.array([-80.0]),
        Q_e=np.array([1.5]),
        Q_i=np.array([5.0]),
        tau_e=np.array([float(tau_e)]),
        tau_i=np.array([float(tau_i)]),
        N_tot=np.array([10000]),
        p_connect_e=np.array([0.05]),
        p_connect_i=np.array([0.05]),
        g=np.array([0.2]),
        T=np.array([20.0]),
        P_e=P_E_DEFAULT.copy(),
        P_i=P_I_DEFAULT.copy(),
        external_input_ex_ex=np.array([float(iext)]),
        external_input_ex_in=np.array([0.0]),
        external_input_in_ex=np.array([float(iext)]),
        external_input_in_in=np.array([0.0]),
        tau_OU=np.array([5.0]),
        weight_noise=np.array([float(weight_noise)]),
        K_ext_e=np.array([400]),
        K_ext_i=np.array([0]),
        variables_of_interest=("E",),
    )


def make_zerlaut_network(
    w_norm: np.ndarray,
    lengths_mm: np.ndarray,
    model: models.ZerlautAdaptationSecondOrder,
    *,
    dt_ms: float = 0.25,
    monitor_period_ms: float = 5.0,
    coupling_a: float = 0.3,
    speed_m_s: float = 4.0,
    seed: int = 42,
) -> NetworkSet:
    """Assemble a single-population 68-node Zerlaut mosaic NetworkSet."""
    n = w_norm.shape[0]
    nsig = np.zeros((8, n), dtype=np.float64)
    nsig[7, :] = 1.0
    subnet = Subnetwork(
        name="ctx",
        model=model,
        scheme=integrators.HeunStochastic(
            dt=dt_ms,
            noise=integrators.noise.Additive(nsig=nsig, noise_seed=seed),
        ),
        nnodes=n,
        monitors=[monitors.TemporalAverage(period=monitor_period_ms)],
    )
    subnet.projections = [
        intra(
            subnet,
            "E",
            "E",
            weights=w_norm,
            lengths=lengths_mm,
            cv=speed_m_s,
            coupling=Linear(a=np.array([coupling_a])),
        )
    ]
    return NetworkSet(subnets=[subnet]).configure()


def default_initial_conditions(n_nodes: int) -> np.ndarray:
    """Return initial state matching parameter_M_Berlin_new.py (W_e = 100 pA)."""
    ic = np.zeros((8, n_nodes, 1), dtype=np.float64)
    ic[5, :, 0] = 100.0
    return ic


def _sc_fc_corr(w_raw: np.ndarray, fc_mat: np.ndarray) -> float:
    iu = np.triu_indices(w_raw.shape[0], k=1)
    sc_sym = 0.5 * (w_raw + w_raw.T)
    x = np.log1p(sc_sym[iu])
    y = fc_mat[iu]
    valid = np.isfinite(x) & np.isfinite(y)
    if np.sum(valid) < 5 or np.std(y[valid]) < 1e-12:
        return 0.0
    return float(pearsonr(x[valid], y[valid]).statistic)


def simulate_molecular_state(
    w_norm: np.ndarray,
    w_raw: np.ndarray,
    lengths_mm: np.ndarray,
    cfg: Dict[str, object],
    *,
    sim_ms: float = 7200.0,
    burn_in_ms: float = 2200.0,
    dt_ms: float = 0.25,
    monitor_period_ms: float = 5.0,
    seed: int = 42,
) -> Dict[str, object]:
    """Run one molecular state in C++ mosaic and compute FC, PSD, LZC."""
    n = w_norm.shape[0]
    model = build_zerlaut_model(
        b_e=float(cfg["b_e"]),
        tau_i=float(cfg["tau_i"]),
        tau_e=float(cfg["tau_e"]),
        iext=float(cfg["iext"]),
    )
    nets = make_zerlaut_network(
        w_norm,
        lengths_mm,
        model,
        dt_ms=dt_ms,
        monitor_period_ms=monitor_period_ms,
        seed=seed,
    )
    sim = Simulator(nets=nets, simulation_length=sim_ms, backend="cpp").configure()
    sim.run(initial_conditions=[default_initial_conditions(n)])
    t_ms, y_out = sim.local_results["ctx"][0]
    keep = t_ms >= burn_in_ms
    t_s = np.asarray(t_ms[keep] - burn_in_ms, dtype=np.float64) / 1000.0
    e_hz = np.asarray(y_out[keep, 0, :, 0], dtype=np.float64) * 1e3
    mean_hz = e_hz.mean(axis=1)

    # Low-pass/slow FC computed on firing-rate fluctuations
    e_centered = e_hz - e_hz.mean(axis=0, keepdims=True)
    stds = e_centered.std(axis=0)
    if np.all(stds > 1e-9):
        fc_mat = fcd.compute_fc(e_centered, diag=0.0)
    else:
        fc_mat = np.zeros((n, n), dtype=np.float64)
    sc_fc_r = _sc_fc_corr(w_raw, fc_mat)

    fs_hz = 1000.0 / monitor_period_ms
    freqs, psd = spectral.compute_welch_psd(e_centered, fs=fs_hz, nperseg=min(256, len(t_s)))
    lzc_vals = complexity.compute_lzc(e_hz, binarize="median", normalize=True, axis=0)

    return {
        "label": str(cfg["label"]),
        "color": str(cfg["color"]),
        "t_s": t_s,
        "e_hz": e_hz,
        "mean_hz": mean_hz,
        "mean_rate": float(e_hz.mean()),
        "slow_wave_cv": float(mean_hz.std() / max(mean_hz.mean(), 1e-6)),
        "fc": fc_mat,
        "sc_fc_r": sc_fc_r,
        "freqs": freqs,
        "psd_mean": psd.mean(axis=1),
        "lzc_mean": float(np.mean(lzc_vals)),
        "backend": str(sim.backend),
    }


def run_bifurcation_sweep(
    w_norm: np.ndarray,
    lengths_mm: np.ndarray,
    b_vals: np.ndarray,
    tau_vals: np.ndarray,
    *,
    sweep_param: str = "tau_i",
    sim_ms: float = 2500.0,
    burn_in_ms: float = 500.0,
    dt_ms: float = 0.25,
    monitor_period_ms: float = 10.0,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Sweep (b_e, tau_i) or (b_e, tau_e) across the C++ Zerlaut mosaic model.

    Note: ``ZerlautAdaptationSecondOrder`` exposes coupling/noise parameters to
    ``nb.sweep``, so biophysical parameter grids iterate over C++ ``Simulator``.
    """
    n = w_norm.shape[0]
    ic = default_initial_conditions(n)
    nb_b, nb_t = len(b_vals), len(tau_vals)
    mean_grid = np.zeros((nb_b, nb_t), dtype=np.float64)
    cv_grid = np.zeros((nb_b, nb_t), dtype=np.float64)
    for bi, b_val in enumerate(b_vals):
        for ti, t_val in enumerate(tau_vals):
            kwargs = {"b_e": float(b_val), "tau_i": 5.0, "tau_e": 5.0}
            kwargs[sweep_param] = float(t_val)
            nets = make_zerlaut_network(
                w_norm,
                lengths_mm,
                build_zerlaut_model(**kwargs),
                dt_ms=dt_ms,
                monitor_period_ms=monitor_period_ms,
                seed=seed,
            )
            sim = Simulator(nets=nets, simulation_length=sim_ms, backend="cpp").configure()
            sim.run(initial_conditions=[ic])
            t_ms, y_out = sim.local_results["ctx"][0]
            e_hz = np.asarray(y_out[t_ms >= burn_in_ms, 0, :, 0], dtype=np.float64) * 1e3
            mean_ts = e_hz.mean(axis=1)
            m_val = float(mean_ts.mean())
            mean_grid[bi, ti] = m_val
            cv_grid[bi, ti] = float(mean_ts.std() / max(m_val, 1e-6))
    return {
        "b_vals": np.asarray(b_vals, dtype=np.float64),
        "tau_vals": np.asarray(tau_vals, dtype=np.float64),
        "mean_hz": mean_grid,
        "slow_wave_cv": cv_grid,
        "param": np.array(sweep_param),
    }


def _run_two_stage_pulse(
    w_norm: np.ndarray,
    lengths_mm: np.ndarray,
    cfg: Dict[str, object],
    stim_nodes: List[int],
    *,
    stim_amp_khz_per_ms: float = 0.0015,
    pulse_width_ms: float = 40.0,
    base_ms: float = 2400.0,
    resp_ms: float = 800.0,
    dt_ms: float = 0.25,
    monitor_period_ms: float = 4.0,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run paired continuous stim-minus-sham trajectories preserving the full delay ring buffer."""
    n = w_norm.shape[0]
    sim_len = float(base_ms + resp_ms)
    w_stim = np.zeros(n, dtype=np.float64)
    w_stim[stim_nodes] = 1.0
    ic = default_initial_conditions(n)

    def _run_arm(amp: float) -> Tuple[np.ndarray, np.ndarray]:
        model = build_zerlaut_model(
            b_e=float(cfg["b_e"]),
            tau_i=float(cfg["tau_i"]),
            tau_e=float(cfg["tau_e"]),
            iext=float(cfg["iext"]),
        )
        nets = make_zerlaut_network(
            w_norm, lengths_mm, model, dt_ms=dt_ms, monitor_period_ms=monitor_period_ms, seed=seed
        )
        if amp != 0.0:
            sn = nets.subnets[0]
            sn.stimuli = [
                pulse_stim(
                    sn,
                    amp=float(amp),
                    onset=float(base_ms),
                    period=max(sim_len * 2.0, 10000.0),
                    width=float(pulse_width_ms),
                    weight=w_stim,
                    target_svar="E",
                    simulation_length=sim_len,
                )
            ]
            nets.configure()
        sim = Simulator(nets=nets, simulation_length=sim_len, backend="cpp").configure()
        sim.run(initial_conditions=[ic])
        t_m, y_m = sim.local_results["ctx"][0]
        return np.asarray(t_m, dtype=np.float64), np.asarray(y_m[:, 0, :, 0], dtype=np.float64) * 1e3

    t_s, e_stim = _run_arm(stim_amp_khz_per_ms)
    _, e_sham = _run_arm(0.0)
    post = t_s >= float(base_ms)
    return t_s[post] - float(base_ms), e_stim[post] - e_sham[post]


def _run_pci_trial(
    w_norm: np.ndarray,
    lengths_mm: np.ndarray,
    cfg: Dict[str, object],
    stim_nodes: List[int],
    *,
    stim_amp_khz_per_ms: float = 0.0015,
    pulse_width_ms: float = 40.0,
    pre_ms: float = 2400.0,
    base_window_ms: float = 400.0,
    resp_ms: float = 600.0,
    dt_ms: float = 0.25,
    monitor_period_ms: float = 4.0,
    seed: int = 42,
    ic_seed: int = 1000,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Run one continuous evoked trial with ``pulse_stim`` preserving the full 68-node delay history.

    Returns ``(t_pos, e_pre, e_stim, status)`` where ``status`` is ``"ok"`` or ``"truncated"``.
    """
    n = w_norm.shape[0]
    # Pad by one monitor period so bin-centered TemporalAverage timestamps always cover n_post samples.
    sim_len = float(pre_ms + resp_ms + monitor_period_ms)
    w_stim = np.zeros(n, dtype=np.float64)
    w_stim[stim_nodes] = 1.0

    model = build_zerlaut_model(
        b_e=float(cfg["b_e"]),
        tau_i=float(cfg["tau_i"]),
        tau_e=float(cfg["tau_e"]),
        iext=float(cfg["iext"]),
    )
    nets = make_zerlaut_network(
        w_norm, lengths_mm, model, dt_ms=dt_ms, monitor_period_ms=monitor_period_ms, seed=seed
    )
    if stim_amp_khz_per_ms != 0.0:
        sn = nets.subnets[0]
        sn.stimuli = [
            pulse_stim(
                sn,
                amp=float(stim_amp_khz_per_ms),
                onset=float(pre_ms),
                period=max(sim_len * 2.0, 10000.0),
                width=float(pulse_width_ms),
                weight=w_stim,
                target_svar="E",
                simulation_length=sim_len,
            )
        ]
        nets.configure()

    # Randomize per-trial adaptation IC around W_e=100 pA to break pre-stimulus phase locking.
    rng = np.random.default_rng(ic_seed)
    ic = default_initial_conditions(n)
    ic[5, :, 0] += rng.uniform(-15.0, 15.0, size=n)

    sim = Simulator(nets=nets, simulation_length=sim_len, backend="cpp").configure()
    sim.run(initial_conditions=[ic])
    t_ms, y_out = sim.local_results["ctx"][0]
    t_ms = np.asarray(t_ms, dtype=np.float64)
    e_hz = np.asarray(y_out[:, 0, :, 0], dtype=np.float64) * 1e3

    n_pre = int(round(base_window_ms / monitor_period_ms))
    n_post = int(round(resp_ms / monitor_period_ms))
    i0 = int(np.searchsorted(t_ms, float(pre_ms)))
    if i0 < n_pre or i0 + n_post > len(t_ms):
        return (
            np.array([], dtype=np.float64),
            np.array([], dtype=np.float64),
            np.array([], dtype=np.float64),
            "truncated",
        )
    e_pre = e_hz[i0 - n_pre : i0]
    e_stim = e_hz[i0 : i0 + n_post]
    t_pos = np.arange(n_post, dtype=np.float64) * float(monitor_period_ms)
    return t_pos, e_pre, e_stim, "ok"


def run_pci_protocol(
    w_norm: np.ndarray,
    lengths_mm: np.ndarray,
    stim_nodes: Optional[List[int]] = None,
    *,
    stim_amp_khz_per_ms: float = 0.0015,
    pulse_width_ms: float = 40.0,
    n_seeds: int = 24,
    seed: int = 42,
    pfp_threshold_hz: float = 150.0,
    monitor_period_ms: float = 4.0,
) -> Dict[str, Dict[str, object]]:
    """Compute trial-averaged evoked response and PCI-st via continuous ``pulse_stim`` trials."""
    nodes = stim_nodes if stim_nodes is not None else [2, 3, 36, 37]
    results: Dict[str, Dict[str, object]] = {}
    stagger_ms = 9.0 * float(monitor_period_ms)  # 36.0 ms at 4.0 ms monitor period
    for s_idx, name in enumerate(STATE_ORDER):
        cfg = STATE_CONFIGS[name]
        bases, resps = [], []
        n_pfp = 0
        n_trunc = 0
        t_pos = np.array([], dtype=np.float64)
        for k in range(n_seeds):
            # Stagger pre-stimulus duration by an exact multiple of monitor_period_ms to break phase locking.
            pre_ms_k = 2400.0 + stagger_ms * (k % 8)
            t_k, e_pre, e_stim, status = _run_pci_trial(
                w_norm,
                lengths_mm,
                cfg,
                nodes,
                stim_amp_khz_per_ms=stim_amp_khz_per_ms,
                pulse_width_ms=pulse_width_ms,
                pre_ms=pre_ms_k,
                monitor_period_ms=monitor_period_ms,
                seed=seed + 100 * s_idx + 2 * k,
                ic_seed=1000 + 100 * s_idx + k,
            )
            if status == "truncated" or e_pre.size == 0 or e_stim.size == 0:
                n_trunc += 1
                continue
            if (
                not np.isfinite(e_pre).all()
                or not np.isfinite(e_stim).all()
                or float(np.max(e_pre)) > pfp_threshold_hz
                or float(np.max(e_stim)) > pfp_threshold_hz
            ):
                n_pfp += 1
                continue
            t_pos = t_k
            bases.append(e_pre)
            resps.append(e_stim)
        if not bases:
            raise RuntimeError(
                f"All {n_seeds} PCI trials failed for state '{name}' (pfp={n_pfp}, trunc={n_trunc})."
            )
        base_avg = np.mean(np.stack(bases, axis=0), axis=0)
        resp_avg = np.mean(np.stack(resps, axis=0), axis=0)
        dt_mon = float(np.median(np.diff(t_pos)))
        ev_mean = np.vstack([base_avg, resp_avg])
        t_rel = np.concatenate(
            [np.arange(-base_avg.shape[0], 0, dtype=np.float64) * dt_mon, t_pos]
        )
        base_mask = t_rel < 0.0
        resp_mask = (t_rel >= 0.0) & (t_rel <= 500.0)
        ev_cent = (ev_mean - ev_mean[base_mask].mean(axis=0, keepdims=True)).T
        pci_st = float(
            complexity.compute_pcist(
                ev_cent,
                base_mask=base_mask,
                resp_mask=resp_mask,
                max_var=0.99,
                min_snr=1.1,
                k=1.2,
            )
        )
        ev_resp_lzc = float(
            np.mean(complexity.compute_lzc(ev_cent[:, resp_mask], binarize="median", axis=1))
        )
        results[name] = {
            "label": str(cfg["label"]),
            "color": str(cfg["color"]),
            "t_rel_ms": t_rel,
            "evoked_hz": ev_mean,
            "evoked_dev": ev_cent,
            "base_rms": float(np.sqrt(np.mean(ev_cent[:, base_mask] ** 2))),
            "resp_rms": float(np.sqrt(np.mean(ev_cent[:, resp_mask] ** 2))),
            "pci_st": pci_st,
            "evoked_lzc": ev_resp_lzc,
            "n_valid": len(bases),
            "n_pfp": n_pfp,
            "n_trunc": n_trunc,
        }
    return results


def plot_state_dynamics(state_results: Dict[str, Dict[str, object]]) -> plt.Figure:
    """Plot firing-rate rasters and mean traces for the 4 molecular states."""
    fig, axes = plt.subplots(2, 4, figsize=(14.5, 5.6), constrained_layout=True, sharex=True)
    for col, name in enumerate(STATE_ORDER):
        sr = state_results[name]
        t_s = sr["t_s"]
        e_hz = sr["e_hz"]
        mean_hz = sr["mean_hz"]
        im = axes[0, col].imshow(
            e_hz.T,
            aspect="auto",
            origin="lower",
            extent=[float(t_s[0]), float(t_s[-1]), 0, e_hz.shape[1]],
            cmap="magma",
            vmin=0.0,
            vmax=max(6.0, float(np.percentile(e_hz, 98))),
        )
        axes[0, col].set_title(str(sr["label"]), fontsize=10, fontweight="bold")
        if col == 0:
            axes[0, col].set_ylabel("Region (DK-68)")
        if col == 3:
            fig.colorbar(im, ax=axes[0, col], label="Rate (Hz)", fraction=0.046)
        axes[1, col].plot(t_s, mean_hz, color=str(sr["color"]), lw=1.2)
        axes[1, col].set_xlabel("Time (s)")
        axes[1, col].set_ylim(0.0, max(6.8, float(mean_hz.max() * 1.25)))
        axes[1, col].text(
            0.96,
            0.94,
            f"mean={sr['mean_rate']:.2f} Hz\nCV={sr['slow_wave_cv']:.2f}",
            transform=axes[1, col].transAxes,
            ha="right",
            va="top",
            fontsize=8,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.88},
        )
        if col == 0:
            axes[1, col].set_ylabel("Mean E (Hz)")
    fig.suptitle(
        "Sacha et al. (2025) — Molecular Shifts Drive AI Wake to UP–DOWN Slow Waves",
        fontsize=12,
        fontweight="bold",
    )
    return fig


def plot_bifurcation_heatmaps(
    sweep_i: Dict[str, np.ndarray],
    sweep_e: Dict[str, np.ndarray],
    precalc: Dict[str, np.ndarray],
) -> plt.Figure:
    """Plot (b_e, tau_i) and (b_e, tau_e) slow-wave CV with Zenodo b_crit overlay."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), constrained_layout=True)
    panels = [
        (axes[0], sweep_i, precalc["tau_i_vals"], precalc["b_crit_tau_i"], r"$\tau_i$ (ms) — Propofol (GABA$_A$)"),
        (axes[1], sweep_e, precalc["tau_e_vals"], precalc["b_crit_tau_e"], r"$\tau_e$ (ms) — Ketamine (NMDA)"),
    ]
    for ax, sw, t_pre, b_pre, xlabel in panels:
        tv = sw["tau_vals"]
        bv = sw["b_vals"]
        im = ax.imshow(
            sw["slow_wave_cv"],
            aspect="auto",
            origin="lower",
            extent=[float(tv[0]), float(tv[-1]), float(bv[0]), float(bv[-1])],
            cmap="viridis",
        )
        mask = (t_pre >= tv[0]) & (t_pre <= tv[-1])
        ax.plot(t_pre[mask], b_pre[mask], color="#ff6b6b", lw=2.2, ls="--", label=r"Paper $b_{\mathrm{crit}}$ (Zenodo)")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(r"Adaptation $b_e$ (pA)")
        ax.set_title(f"Slow-Wave CV ({xlabel.split('—')[1].strip()})")
        ax.legend(loc="upper right", fontsize=8, frameon=True, framealpha=0.88)
        fig.colorbar(im, ax=ax, label="Global rate CV")
    fig.suptitle(
        r"AI → UP–DOWN Transition Across Molecular Parameters vs. Precomputed $b_{\mathrm{crit}}$",
        fontsize=12,
        fontweight="bold",
    )
    return fig


def plot_sc_fc_and_pci(
    state_results: Dict[str, Dict[str, object]],
    pci_results: Dict[str, Dict[str, object]],
    sham_results: Optional[Dict[str, Dict[str, object]]] = None,
) -> plt.Figure:
    """Plot PSDs, SC–FC correlations, evoked traces, and PCI-st across states."""
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.6), constrained_layout=True)
    labels = [STATE_CONFIGS[k]["label"] for k in STATE_ORDER]
    colors = [str(STATE_CONFIGS[k]["color"]) for k in STATE_ORDER]

    # (0, 0) Mean Welch PSD
    for name in STATE_ORDER:
        sr = state_results[name]
        f = sr["freqs"]
        m = (f >= 0.3) & (f <= 30.0)
        axes[0, 0].semilogy(f[m], sr["psd_mean"][m] + 1e-12, color=str(sr["color"]), lw=1.8, label=str(sr["label"]))
    axes[0, 0].set_xlabel("Frequency (Hz)")
    axes[0, 0].set_ylabel("PSD (Hz²/Hz)")
    axes[0, 0].set_title("Mean Excitatory Population PSD")
    axes[0, 0].legend(fontsize=8)

    # (0, 1) SC–FC correlation & spontaneous LZC
    sc_fc = [float(state_results[k]["sc_fc_r"]) for k in STATE_ORDER]
    x = np.arange(len(STATE_ORDER))
    axes[0, 1].bar(x, sc_fc, color=colors, edgecolor="#1a202c", linewidth=0.6)
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(labels, rotation=15, ha="right", fontsize=8.5)
    axes[0, 1].set_ylabel("SC–FC Pearson r")
    axes[0, 1].set_title("Structure–Function Coupling")
    axes[0, 1].axhline(0.0, color="#718096", lw=0.8)

    # (1, 0) Evoked RMS response around pulse at t = 0
    for name in STATE_ORDER:
        pr = pci_results[name]
        rms = np.sqrt(np.mean(pr["evoked_dev"] ** 2, axis=0))
        axes[1, 0].plot(pr["t_rel_ms"], rms, color=str(pr["color"]), lw=1.7, label=str(pr["label"]))
    if sham_results is not None and "wake" in sham_results:
        sr_w = sham_results["wake"]
        rms_sh = np.sqrt(np.mean(sr_w["evoked_dev"] ** 2, axis=0))
        axes[1, 0].plot(sr_w["t_rel_ms"], rms_sh, color="#2b6cb0", ls=":", lw=1.4, label="Wake sham (amp=0)")
    axes[1, 0].axvline(0.0, color="#1a202c", ls="--", lw=1.0, label="Pulse onset")
    axes[1, 0].set_xlabel("Time relative to pulse (ms)")
    axes[1, 0].set_ylabel("Evoked RMS deviation (Hz)")
    axes[1, 0].set_title("Trial-Avg Evoked Response (vs. Spont. Baseline)")
    axes[1, 0].legend(fontsize=7.5)

    # (1, 1) PCI-st & evoked LZC
    pci_vals = [float(pci_results[k]["pci_st"]) for k in STATE_ORDER]
    ymax = max(pci_vals + [1.0])
    if sham_results is not None:
        sham_vals = [float(sham_results[k]["pci_st"]) for k in STATE_ORDER]
        ymax = max(ymax, max(sham_vals))
        w = 0.38
        bars_e = axes[1, 1].bar(x - w / 2, pci_vals, width=w, color=colors, edgecolor="#1a202c", linewidth=0.6, label="Evoked")
        bars_s = axes[1, 1].bar(x + w / 2, sham_vals, width=w, color="#cbd5e0", edgecolor="#4a5568", linewidth=0.6, hatch="//", label="Sham (amp=0)")
        axes[1, 1].set_ylim(0.0, ymax * 1.24)
        for bar, val in zip(bars_e, pci_vals):
            axes[1, 1].text(bar.get_x() + bar.get_width() / 2, val + 0.02 * ymax, f"{val:.2f}", ha="center", va="bottom", fontsize=7.5)
        for bar, val in zip(bars_s, sham_vals):
            axes[1, 1].text(bar.get_x() + bar.get_width() / 2, val + 0.02 * ymax, f"{val:.2f}", ha="center", va="bottom", fontsize=7.0, color="#4a5568")
        axes[1, 1].legend(fontsize=7.5, loc="upper right")
    else:
        bars = axes[1, 1].bar(x, pci_vals, color=colors, edgecolor="#1a202c", linewidth=0.6)
        axes[1, 1].set_ylim(0.0, ymax * 1.18)
        for bar, val in zip(bars, pci_vals):
            axes[1, 1].text(bar.get_x() + bar.get_width() / 2, val + 0.02 * ymax, f"{val:.2f}", ha="center", va="bottom", fontsize=8.5)
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(labels, rotation=15, ha="right", fontsize=8.5)
    axes[1, 1].set_ylabel(r"PCI$^{st}$")
    axes[1, 1].set_title("Perturbational Complexity Index (Evoked vs. Sham)")

    fig.suptitle(
        "Spectral, Structure–Function & Perturbational Signatures Across States",
        fontsize=12,
        fontweight="bold",
    )
    return fig

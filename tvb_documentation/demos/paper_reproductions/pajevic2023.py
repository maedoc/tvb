# -*- coding: utf-8 -*-
#
# TheVirtualBrain-Scientific Package. This package holds all simulators, and
# analysers necessary to run brain-simulations.
#
# (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
# GPL-3.0-or-later
#
"""Clean-room helpers for reproducing Pajevic et al. (2023), eLife 12:e81982.

DOI: https://doi.org/10.7554/eLife.81982 (CC0 paper; reference repo GPL-3.0).
This module implements the published Oligodendrocyte-Mediated Myelin Plasticity
(OMP) equations clean-room in Python and couples them with TVB's ``Kuramoto``
model through an epoch-based adaptive ``Connectivity.tract_lengths`` wrapper.
"""

from __future__ import annotations

import io
import warnings
import zipfile
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from tvb.analyzers import metric_kuramoto_index
from tvb.datatypes.connectivity import Connectivity
from tvb.simulator import coupling, integrators, models, monitors, simulator

from . import data_utils

OMP_ZIP_URL = "https://github.com/pajevic/OMPmodel/archive/refs/heads/main.zip"
DEFAULT_PARAMS: Dict[str, float] = {
    "taunom": 50.0,
    "taumin": 3.0,
    "taumax": 100.0,
    "taug": 30.0,
    "taus": 200.0,
    "lamm": 0.1,
    "lama": 0.01,
    "lamh": 1e-6,  # Matches upstream DefaultValues.txt / ompsimulator.py.
    "nax": 10,
    "nol": 5,
    "fixedel_std": 5.0,
    "jitter": 1.0,
    "qa": 1.0,
}


def _parse_default_values_txt(txt: str) -> Tuple[Dict[str, float], Dict[str, List[float]]]:
    parsed = dict(DEFAULT_PARAMS)
    sweep_ranges: Dict[str, List[float]] = {}
    for line in txt.splitlines():
        if "=" not in line or line.strip().startswith("#"):
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        tokens = [tok.strip() for tok in v.split(",") if tok.strip()]
        if k in ("taunom", "taumin", "taumax", "taug", "taus", "lamm", "lama", "lamh"):
            vals = [float(t) for t in tokens]
            sweep_ranges[k] = vals
            parsed[k] = vals[0]
        elif k in ("nax", "nol"):
            vals_i = [int(t) for t in tokens]
            sweep_ranges[k] = [float(x) for x in vals_i]
            parsed[k] = vals_i[0]
    return parsed, sweep_ranges


def load_omp_defaults(synthetic: bool = False) -> Dict[str, object]:
    """Fetch ``pajevic/OMPmodel`` archive for reference ``DefaultValues.txt`` sweep ranges."""
    if synthetic:
        return {"params": dict(DEFAULT_PARAMS), "sweep_ranges": {}, "source": "synthetic"}
    cache = data_utils.cache_dir("pajevic2023")
    zp = cache / "ompmodel.zip"
    try:
        data_utils.ensure_file(OMP_ZIP_URL, zp, timeout=30)
        with zipfile.ZipFile(zp) as zf:
            txt = zf.read("OMPmodel-main/scripts/DefaultValues.txt").decode("utf-8", errors="replace")
            ref_bytes = zf.read("OMPmodel-main/results/testrun1orig-results.npy")
        parsed, sweep_ranges = _parse_default_values_txt(txt)
        ref_arr = np.load(io.BytesIO(ref_bytes), allow_pickle=True)
        return {
            "params": parsed,
            "sweep_ranges": sweep_ranges,
            "ref_len": int(np.size(ref_arr)),
            "source": "github_ompmodel",
        }
    except Exception as exc:  # pragma: no cover - network fallback
        warnings.warn(f"Pajevic 2023 OMPmodel download failed ({exc}); using embedded defaults.")
        return {"params": dict(DEFAULT_PARAMS), "sweep_ranges": {}, "source": "synthetic"}


def omp_release_coeffs(taur: float, taud: float, qa: float = 1.0) -> Tuple[float, float, float]:
    """Return second-order two-exponential OL transient coefficients ``(aic, bic, cic)``.

    Used by ``_advance_omp_exact_state`` and ``_step_ol_chain`` for the exact
    difference-of-exponentials kernel of Pajevic et al. (2023), Eqs. (7)–(8)/(19)–(20):
    with ``taur = tau_g / 2`` and ``taud = tau_g``, ``b_rate = bic = 1 / tau_g`` and
    ``a_rate = aic - bic = 2 / tau_g`` yield ``G(t) = (2 q_a / tau_g) exp(-t/tau_g) (1 - exp(-t/tau_g))``
    (peak at ``tau_g ln 2``, unit-normalized integral ``q_a``).
    """
    tausum = taud + taur
    aic = tausum / (taud * taur)
    bic = 1.0 / taud
    cic = qa * tausum / (taur * taud * taud)
    return aic, bic, cic


def _sample_poisson_times(t_epoch_ms: float, taus_ms: float, rng: np.random.Generator) -> List[float]:
    times: List[float] = []
    t = float(rng.exponential(taus_ms))
    while t < t_epoch_ms:
        times.append(t)
        t += float(rng.exponential(taus_ms))
    return times


def _generate_epoch_spikes(
    nax: int,
    t_epoch_ms: float,
    taus_ms: float,
    jitter_ms: float,
    rng: np.random.Generator,
    uncorrelated_mask: np.ndarray | None = None,
) -> List[Tuple[float, int]]:
    """Generate correlated (or mixed correlated/uncorrelated) Poisson spike events."""
    mask = np.zeros(nax, dtype=bool) if uncorrelated_mask is None else uncorrelated_mask
    events: List[Tuple[float, int]] = []
    for base_t in _sample_poisson_times(t_epoch_ms, taus_ms, rng):
        for i in np.where(~mask)[0]:
            tsp = base_t + float(rng.normal(0.0, jitter_ms))
            if 0.0 <= tsp < t_epoch_ms:
                events.append((tsp, int(i)))
    for i in np.where(mask)[0]:
        events.extend((tu, int(i)) for tu in _sample_poisson_times(t_epoch_ms, taus_ms, rng))
    events.sort(key=lambda pair: pair[0])
    return events


def _advance_omp_exact_state(
    dt: float,
    u_slow: float,
    u_fast: float,
    mprom: np.ndarray,
    tau_ol: np.ndarray,
    dmrate: float,
    cfg: Dict[str, float],
) -> Tuple[float, float, np.ndarray, np.ndarray, float]:
    """Exact two-exponential propagator for OL transient, promoter, delay, and rate.

    Implements the difference-of-exponentials kernel of Pajevic et al. (2023),
    eLife 12:e81982 Eqs. (7)–(8)/(19)–(20):
    ``G(t) = (2 q_a / tau_g) exp(-t / tau_g) (1 - exp(-t / tau_g))``
    using decay rates ``b_rate = bic = 1 / tau_g`` and ``a_rate = aic - bic = 2 / tau_g``
    obtained from ``omp_release_coeffs(0.5 * tau_g, tau_g, q_a)`` (peak at ``tau_g ln 2``,
    integral ``q_a``).
    """
    if dt <= 0.0:
        return u_slow, u_fast, mprom, tau_ol, dmrate
    nol = int(cfg["nol"])
    otmin = cfg["taumin"] / nol
    otmax = cfg["taumax"] / nol
    otnom = cfg["taunom"] / nol
    span = otmax - otmin
    taug = cfg["taug"]
    aic, bic, _ = omp_release_coeffs(0.5 * taug, taug, cfg["qa"])
    b_rate = bic
    a_rate = aic - bic
    lama = cfg["lama"]
    e_slow = float(np.exp(-b_rate * dt))
    e_fast = float(np.exp(-a_rate * dt))
    em = float(np.exp(-lama * dt))
    fd = np.clip((otmax - tau_ol) / span, 0.0, 1.0)
    fm = np.clip((tau_ol - otmin) / span, 0.0, 1.0)
    dm_new = dmrate * float(np.exp(dt * cfg["lamh"] * (otnom - float(np.mean(tau_ol)))))
    tau_new = np.clip(tau_ol + dmrate * dt * fd - mprom * (1.0 - em) * fm, otmin, otmax)
    return u_slow * e_slow, u_fast * e_fast, mprom * em, tau_new, max(1e-9, dm_new)


def _step_ol_chain(
    spikes: List[Tuple[float, int]],
    mprom: np.ndarray,
    tau_ol: np.ndarray,
    dmrate: np.ndarray,
    cfg: Dict[str, float],
    *,
    ol_state: Tuple[np.ndarray, np.ndarray] | None = None,
    t_ep_ms: float | None = None,
) -> None:
    nol = int(cfg["nol"])
    otnom = cfg["taunom"] / nol
    aic, bic, _ = omp_release_coeffs(0.5 * cfg["taug"], cfg["taug"], cfg["qa"])
    b_rate = bic
    a_rate = aic - bic
    amp_g = cfg["qa"] * (a_rate * b_rate) / (a_rate - b_rate)
    u_slow_arr, u_fast_arr = (
        (np.zeros(nol, dtype=np.float64), np.zeros(nol, dtype=np.float64))
        if ol_state is None
        else ol_state
    )
    for ol in range(nol):
        u_slow, u_fast, t_prev = float(u_slow_arr[ol]), float(u_fast_arr[ol]), 0.0
        mp, to, dr = mprom[ol], tau_ol[ol], float(dmrate[ol])
        next_spikes: List[Tuple[float, int]] = []
        for tsp, ax in spikes:
            if tsp > t_prev:
                u_slow, u_fast, mp, to, dr = _advance_omp_exact_state(
                    tsp - t_prev, u_slow, u_fast, mp, to, dr, cfg
                )
                t_prev = tsp
            g_val = amp_g * (u_slow - u_fast)
            u_slow += 1.0
            u_fast += 1.0
            mp[ax] += cfg["lamm"] * g_val
            next_spikes.append((tsp + float(to[ax]) - otnom, ax))
        if t_ep_ms is not None and t_ep_ms > t_prev:
            u_slow, u_fast, mp, to, dr = _advance_omp_exact_state(
                t_ep_ms - t_prev, u_slow, u_fast, mp, to, dr, cfg
            )
        u_slow_arr[ol], u_fast_arr[ol] = u_slow, u_fast
        mprom[ol], tau_ol[ol], dmrate[ol] = mp, to, dr
        next_spikes.sort(key=lambda pair: pair[0])
        spikes = next_spikes


def run_omp_experiment(
    *,
    n_epochs: int = 36,
    epoch_s: float = 10.0,
    taug: float = 30.0,
    jitter: float = 1.0,
    mixed: bool = False,
    seed: int = 42,
    override: Dict[str, float] | None = None,
) -> Dict[str, np.ndarray]:
    """Run clean-room OMP myelin-plasticity simulation across chained OLs."""
    cfg = dict(DEFAULT_PARAMS)
    cfg.update({"taug": float(taug), "jitter": float(jitter)})
    if override:
        cfg.update(override)
    rng = np.random.default_rng(seed)
    nax, nol = int(cfg["nax"]), int(cfg["nol"])
    otnom = cfg["taunom"] / nol
    fixedel = rng.normal(0.0, cfg["fixedel_std"], size=nax)
    fixedel -= fixedel.mean()
    tau_ol = np.full((nol, nax), otnom, dtype=np.float64) + rng.normal(0.0, 0.05 * otnom, size=(nol, nax))
    dmrate = np.full(nol, cfg["lamm"] * nax / (cfg["taus"] ** 2), dtype=np.float64)
    mprom = np.zeros((nol, nax), dtype=np.float64)
    uncorr = np.zeros(nax, dtype=bool)
    if mixed:
        uncorr[nax // 2 :] = True

    delay_hist = np.zeros((n_epochs + 1, nax), dtype=np.float64)
    spread_all = np.zeros(n_epochs + 1, dtype=np.float64)
    spread_corr = np.zeros(n_epochs + 1, dtype=np.float64)
    spread_uncorr = np.zeros(n_epochs + 1, dtype=np.float64)

    def _record(ep: int) -> None:
        tot = fixedel + tau_ol.sum(axis=0)
        delay_hist[ep] = tot
        spread_all[ep] = float(np.std(tot))
        spread_corr[ep] = float(np.std(tot[~uncorr])) if mixed else spread_all[ep]
        spread_uncorr[ep] = float(np.std(tot[uncorr])) if mixed else 0.0

    _record(0)
    t_ep_ms = epoch_s * 1000.0
    ol_state = (np.zeros(nol, dtype=np.float64), np.zeros(nol, dtype=np.float64))
    for ep in range(1, n_epochs + 1):
        raw_spikes = _generate_epoch_spikes(nax, t_ep_ms, cfg["taus"], cfg["jitter"], rng, uncorr if mixed else None)
        # Apply fixed axonal delay offsets at entry to the first oligodendrocyte.
        spikes = sorted(((tsp + float(fixedel[ax]), ax) for tsp, ax in raw_spikes), key=lambda p: p[0])
        _step_ol_chain(spikes, mprom, tau_ol, dmrate, cfg, ol_state=ol_state, t_ep_ms=t_ep_ms)
        _record(ep)

    return {
        "epochs": np.arange(n_epochs + 1, dtype=np.float64),
        "delays_ms": delay_hist,
        "spread_all": spread_all,
        "spread_corr": spread_corr,
        "spread_uncorr": spread_uncorr,
        "fixedel_ms": fixedel,
        "uncorr_mask": uncorr,
    }


def run_omp_mixed_ensemble(
    *,
    n_seeds: int = 5,
    base_seed: int = 42,
    n_epochs: int = 36,
    epoch_s: float = 10.0,
    taug: float = 30.0,
    jitter: float = 1.0,
    override: Dict[str, float] | None = None,
) -> Dict[str, np.ndarray]:
    """Average the Fig. 4 mixed-bundle (5 correlated + 5 uncorrelated) selective-sync curves."""
    corr_curves = []
    uncorr_curves = []
    epochs = None
    for idx in range(int(n_seeds)):
        res = run_omp_experiment(
            n_epochs=n_epochs,
            epoch_s=epoch_s,
            taug=taug,
            jitter=jitter,
            mixed=True,
            seed=base_seed + idx,
            override=override,
        )
        epochs = res["epochs"]
        corr_curves.append(res["spread_corr"])
        uncorr_curves.append(res["spread_uncorr"])
    c_arr = np.asarray(corr_curves, dtype=np.float64)
    u_arr = np.asarray(uncorr_curves, dtype=np.float64)
    return {
        "epochs": epochs,
        "n_seeds": np.array([int(n_seeds)], dtype=np.int32),
        "spread_corr": c_arr.mean(axis=0),
        "spread_corr_std": c_arr.std(axis=0),
        "spread_uncorr": u_arr.mean(axis=0),
        "spread_uncorr_std": u_arr.std(axis=0),
    }


def sweep_omp_robustness(
    taug_vals: np.ndarray, jitter_vals: np.ndarray, seed: int = 42
) -> Dict[str, np.ndarray]:
    """Compact custom tau_g x jitter robustness sweep (cf. eLife Fig. 3E)."""
    ratio = np.zeros((len(taug_vals), len(jitter_vals)), dtype=np.float64)
    for i, tg in enumerate(taug_vals):
        for j, jit in enumerate(jitter_vals):
            res = run_omp_experiment(n_epochs=24, epoch_s=10.0, taug=float(tg), jitter=float(jit), seed=seed)
            ratio[i, j] = res["spread_all"][-1] / (res["spread_all"][0] + 1e-12)
    return {"taug_vals": taug_vals, "jitter_vals": jitter_vals, "spread_ratio": ratio}


def _make_bundle_connectivity(
    delays_ms: np.ndarray, speed_mm_ms: float = 1.0, symmetric_delays: bool = True
) -> Connectivity:
    """Build a 10-node TVB ``Connectivity`` encoding axonal conduction delays.

    When ``symmetric_delays=True``, uses ``0.5 * (tau_i + tau_j)`` (which scales the
    effective delay std by ``1 / sqrt(2)`` relative to one-way source-axon arrival delays).
    """
    n = delays_ms.size
    weights = (np.ones((n, n), dtype=np.float64) - np.eye(n)) / max(1, n - 1)
    if symmetric_delays:
        d_mat = 0.5 * (delays_ms[:, None] + delays_ms[None, :])
    else:
        d_mat = np.broadcast_to(delays_ms[None, :], (n, n)).copy()
    np.fill_diagonal(d_mat, 0.0)
    lengths = np.maximum(0.5, d_mat * speed_mm_ms)
    conn = Connectivity(
        weights=weights,
        tract_lengths=lengths,
        region_labels=np.array([f"Ax{i}" for i in range(n)]),
        centres=np.column_stack([np.arange(n, dtype=np.float64) * 10.0, np.zeros(n), np.zeros(n)]),
        speed=np.array([speed_mm_ms]),
    )
    conn.configure()
    return conn


def _init_kuramoto_history(
    sim: simulator.Simulator,
    delays: np.ndarray,
    omega_rad_ms: float,
    dt_ms: float,
    init_mode: str,
    phi_rand: np.ndarray,
) -> None:
    h_len = sim.history.buffer.shape[0]
    t_hist = np.arange(-h_len + 1, 1, dtype=np.float64) * dt_ms
    if init_mode == "lag_phi":
        phi0 = -omega_rad_ms * (delays - np.mean(delays))
    else:
        phi0 = phi_rand
    sim.history.buffer[:, 0, :, 0] = t_hist[:, None] * omega_rad_ms + phi0[None, :]
    sim.current_state[:] = sim.history.buffer[-1]


def run_tvb_kuramoto_omp_epochs(
    omp_delays_ms: np.ndarray,
    *,
    epoch_indices: np.ndarray | None = None,
    sim_len_ms: float = 2500.0,
    dt_ms: float = 0.5,
    init_mode: str = "lag_phi",
    symmetric_delays: bool = True,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Evaluate TVB ``Kuramoto`` synchronization as OMP updates ``Connectivity.tract_lengths``.

    ``init_mode="lag_phi"`` initializes phases with delay-scaled phase dispersion
    ``-omega * (delays - mean(delays))`` (note: under ``symmetric_delays=True``,
    this provides dispersed initial conditions rather than exact pairwise
    arrival-phase cancellation); ``init_mode="random"`` uses identical random
    initial phases across all epochs for an unconfounded steady-state comparison
    (``r_end``).
    """
    if epoch_indices is None:
        epoch_indices = np.linspace(0, omp_delays_ms.shape[0] - 1, 7, dtype=int)
    n_ax = omp_delays_ms.shape[1]
    rng = np.random.default_rng(seed)
    phi_rand = rng.uniform(-np.pi, np.pi, size=n_ax)
    # 60 Hz full-cycle resonance (60 Hz * 50 ms = 3 cycles = 6*pi rad) keeps delayed coupling attractive.
    omega_rad_ms = 2.0 * np.pi * 60.0 * 1e-3
    n_ep = len(epoch_indices)
    kur_mean = np.zeros(n_ep, dtype=np.float64)
    kur_init = np.zeros(n_ep, dtype=np.float64)
    kur_end = np.zeros(n_ep, dtype=np.float64)
    kur_meta = np.zeros(n_ep, dtype=np.float64)
    spread = np.zeros(n_ep, dtype=np.float64)
    r_traces = []
    t_out = None
    for idx, ep in enumerate(epoch_indices):
        delays = omp_delays_ms[ep]
        spread[idx] = float(np.std(delays))
        conn = _make_bundle_connectivity(delays, speed_mm_ms=1.0, symmetric_delays=symmetric_delays)
        sim = simulator.Simulator(
            model=models.Kuramoto(omega=np.full(n_ax, omega_rad_ms, dtype=np.float64)),
            connectivity=conn,
            coupling=coupling.Kuramoto(a=np.array([0.005], dtype=np.float64)),
            integrator=integrators.HeunDeterministic(dt=dt_ms),
            monitors=(monitors.TemporalAverage(period=1.0),),
            simulation_length=sim_len_ms,
        ).configure()
        _init_kuramoto_history(sim, delays, omega_rad_ms, dt_ms, init_mode, phi_rand)
        ((t_ms, y),) = sim.run()
        phases = np.asarray(y[200:, 0, :, 0], dtype=np.float64)
        r_t, r_mean, r_std = metric_kuramoto_index.compute_kuramoto_order(
            phases, is_phase=True, axis=0
        )
        tail = max(50, len(r_t) // 5)
        kur_init[idx] = float(r_t[0])
        kur_mean[idx] = float(r_mean)
        kur_end[idx] = float(np.mean(r_t[-tail:]))
        kur_meta[idx] = float(r_std)
        r_traces.append(r_t)
        t_out = np.asarray(t_ms[200:], dtype=np.float64)
    return {
        "epoch_indices": epoch_indices,
        "spread_ms": spread,
        "kuramoto_r": kur_mean,
        "kuramoto_r_init": kur_init,
        "kuramoto_r_end": kur_end,
        "metastability": kur_meta,
        "r_traces": np.asarray(r_traces, dtype=np.float64),
        "t_ms": t_out,
    }


def plot_omp_sync_and_selective(
    corr_res: Dict[str, np.ndarray], mixed_res: Dict[str, np.ndarray]
) -> plt.Figure:
    """Plot OMP delay convergence (cf. eLife Fig. 3) and selective correlated-bundle sync (cf. Fig. 4)."""
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), constrained_layout=True)
    ep = corr_res["epochs"]
    for ax_i in range(corr_res["delays_ms"].shape[1]):
        axes[0].plot(ep, corr_res["delays_ms"][:, ax_i], lw=1.0, alpha=0.85)
    axes[0].set_title("cf. Fig. 3: Axonal Delays Converge (10 Correlated)", fontsize=10.2)
    axes[0].set_xlabel("Plasticity Epoch")
    axes[0].set_ylabel(r"Total Delay $\tau_i$ (ms)")
    axes[0].grid(alpha=0.25)

    axes[1].plot(ep, corr_res["spread_all"], "o-", color="#2563eb", lw=1.5, label="All correlated")
    axes[1].set_title(r"Latency Spread $\sigma_\tau$ Collapse")
    axes[1].set_xlabel("Plasticity Epoch")
    axes[1].set_ylabel(r"$\sigma_\tau$ (ms)")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)

    em = mixed_res["epochs"]
    n_s = int(mixed_res["n_seeds"][0]) if "n_seeds" in mixed_res else 1
    c_mu, u_mu = mixed_res["spread_corr"], mixed_res["spread_uncorr"]
    axes[2].plot(em, c_mu, "o-", color="#16a34a", lw=1.5, markersize=3.5, label=f"Correlated (n=5)")
    axes[2].plot(em, u_mu, "s--", color="#dc2626", lw=1.4, markersize=3.2, label=f"Uncorrelated (n=5)")
    if "spread_corr_std" in mixed_res:
        c_sd = mixed_res["spread_corr_std"]
        u_sd = mixed_res["spread_uncorr_std"]
        axes[2].fill_between(em, np.maximum(0.0, c_mu - c_sd), c_mu + c_sd, color="#16a34a", alpha=0.18)
        axes[2].fill_between(em, np.maximum(0.0, u_mu - u_sd), u_mu + u_sd, color="#dc2626", alpha=0.16)
    axes[2].set_title(
        f"cf. Fig. 4: Selective Sync (Mixed, n={n_s} seeds)" if n_s > 1 else "cf. Fig. 4: Selective Synchronization (Mixed)",
        fontsize=10.0,
    )
    axes[2].set_xlabel("Plasticity Epoch")
    axes[2].set_ylabel(r"$\sigma_\tau$ (ms)")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.25)
    fig.suptitle("Pajevic et al. (2023) — Oligodendrocyte-Mediated Myelin Plasticity (OMP)", fontsize=12)
    return fig


def plot_omp_sweep_and_tvb(
    sw: Dict[str, np.ndarray], tvb_res: Dict[str, np.ndarray]
) -> plt.Figure:
    """Plot custom OMP tau_g x jitter sweep (cf. Fig. 3E) and coupled TVB ``Kuramoto`` synchronization."""
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.1))
    im = axes[0].imshow(
        sw["spread_ratio"],
        origin="lower",
        aspect="auto",
        cmap="viridis_r",
        vmin=0.0,
        vmax=0.8,
    )
    for r in range(sw["spread_ratio"].shape[0]):
        for c in range(sw["spread_ratio"].shape[1]):
            val = float(sw["spread_ratio"][r, c])
            txt_c = "#0f172a" if val < 0.45 else "white"
            axes[0].text(c, r, f"{val:.2f}", ha="center", va="center", fontsize=8, color=txt_c)
    axes[0].set_xticks(range(len(sw["jitter_vals"])))
    axes[0].set_xticklabels([f"{v:.0f}" for v in sw["jitter_vals"]])
    axes[0].set_yticks(range(len(sw["taug_vals"])))
    axes[0].set_yticklabels([f"{v:.0f}" for v in sw["taug_vals"]])
    axes[0].set_xlabel("Spike Jitter (ms)")
    axes[0].set_ylabel(r"OL Transient $\tau_g$ (ms)")
    axes[0].set_title(r"Custom $\tau_g \times$ Jitter Ratio (cf. Fig. 3E)", fontsize=9.8)
    fig.colorbar(im, ax=axes[0], shrink=0.85, pad=0.03, label=r"Final / initial $\sigma_\tau$ ratio")

    ep = tvb_res["epoch_indices"]
    l1 = axes[1].plot(ep, tvb_res["kuramoto_r"], "o-", color="#7c3aed", lw=1.6, label="Mean R (lag_phi)")
    l_end = axes[1].plot(ep, tvb_res["kuramoto_r_end"], "^:", color="#0f766e", lw=1.3, label="End R (steady)")
    ax2 = axes[1].twinx()
    l2 = ax2.plot(ep, tvb_res["spread_ms"], "s--", color="#ea580c", lw=1.4, label=r"$\sigma_\tau$ (ms)")
    axes[1].set_xlabel("Plasticity Epoch")
    axes[1].set_ylabel("Kuramoto Order R", color="#7c3aed")
    ax2.set_ylabel(r"$\sigma_\tau$ (ms)", color="#ea580c")
    axes[1].set_title("TVB Kuramoto + Adaptive Delays")
    lines = l1 + l_end + l2
    axes[1].legend(lines, [ln.get_label() for ln in lines], fontsize=7.0, loc="center right")
    axes[1].grid(alpha=0.25)

    t = tvb_res["t_ms"]
    axes[2].plot(t, tvb_res["r_traces"][0], color="#94a3b8", lw=1.1, label=f"Epoch {ep[0]} (initial)")
    axes[2].plot(t, tvb_res["r_traces"][-1], color="#7c3aed", lw=1.4, label=f"Epoch {ep[-1]} (myelinated)")
    axes[2].set_xlabel("Time (ms)")
    axes[2].set_ylabel("Instantaneous R(t)")
    axes[2].set_ylim(0.0, 1.05)
    axes[2].set_title("Kuramoto R(t): Pre vs. Post Plasticity")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.25)
    fig.suptitle("Pajevic et al. (2023) — Robustness & TVB Epoch-Based Adaptive Delays", fontsize=12)
    fig.subplots_adjust(left=0.06, right=0.97, bottom=0.14, top=0.84, wspace=0.44)
    return fig

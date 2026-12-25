# -*- coding: utf-8 -*-
"""Helpers for reproducing Herzog et al. (2023).

*A whole-brain model of the neural entropy increase elicited by psychedelic drugs.*
Scientific Reports 13:6244 (2023), DOI: ``10.1038/s41598-023-32649-7``.
Reference repo: ``https://github.com/paulodder/dmf_entropy``.

Uses TVB's stock ``models.DecoBalancedExcInh`` (L'Hôpital-guarded Dynamic Mean Field)
with the repository's empirical AAL-90 structural connectome, PET 5-HT2A receptor
density map, and empirical PCB/LSD FC & FCD data, Vulkan sweeps with joint
``derived={"dmf.J_i": ...}`` Feedback Inhibition Control
(``backend.sweep(..., derived=..., device="vulkan:0")``), and Stage 1 analyzers
(``apply_balloon_windkessel(..., preset="stephan2007_3t")``, ``compute_fc``,
``compute_sw_fcd``, ``fcd_ks_distance``).

Noise-scale note: TVB's ``DecoBalancedExcInh`` integrates in ms
(``tau_e = 100 ms, tau_i = 10 ms, gamma_e = 0.000641 ms^-1``). Under
``HeunStochastic(dt=1.0)`` with ``noise.Additive(nsig=D)``, each 1 ms step adds
``sqrt(2 * D * dt_ms) * N(0, 1)``, so ``D = 5e-5`` yields an effective per-step
noise amplitude ``sigma_eff = sqrt(2 * D) = 0.01`` matching ``fastdmf``'s
``sigma = 0.01`` convention at ``dt = 1 ms`` (note: in seconds-unit Euler–Maruyama
``0.01 * sqrt(0.001)`` would be ``31.6×`` smaller).

Ordering note: ``emp_fc`` in ``fc_fcd_bold_sig_pcb_lsd.mat`` is stored in
interleaved AAL-90 order (``L1, R1, ...``) while ``sc90`` and ``receptors`` use
Deco hemispheric order (``L1..L45, R45..R1``); we align ``emp_fc`` via
``sort_ids`` before computing correlations.

FCD pooling note: We pool only the upper triangle of each subject's FCD matrix
(excluding diagonal ``1.0`` entries), which is statistically cleaner than the
MATLAB script's full flattened ``this_fcd(:)``.
"""

from __future__ import annotations

import pathlib
import time
import urllib.request
from typing import Dict, Tuple

import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, filtfilt
from scipy.special import gammaln, psi
from scipy.stats import pearsonr, spearmanr

from tvb.analyzers import (
    apply_balloon_windkessel,
    compute_fc,
    compute_sw_fcd,
    fcd_ks_distance,
)
from tvb.simulator import integrators, models, monitors, noise
from tvb.simulator.backend import sweep
from tvb.simulator.mosaic import (
    Linear as MosaicLinear,
    NetworkSet,
    Simulator,
    Subnetwork,
    intra,
)

from .data_utils import compose_paired_figure

REPO_RAW = "https://raw.githubusercontent.com/paulodder/dmf_entropy/main"
CACHE_DIR = pathlib.Path.home() / ".cache" / "tvb_paper_reproductions" / "herzog2023"

# Canonical AAL-90 lobe groupings from new_fig2.m (1-indexed -> 0-indexed)
AAL_GROUPS = {
    "Cingulate": list(range(30, 36)),
    "Frontal": list(range(2, 16)) + list(range(18, 28)),
    "Limbic": list(range(36, 42)),
    "Occipital": list(range(42, 56)),
    "Parietal": list(range(58, 70)),
    "Sensorimotor": [0, 1, 16, 17, 56, 57],
    "Subcortical": list(range(70, 78)),
    "Temporal": [28, 29] + list(range(78, 90)),
}

# Short bilateral labels (first 45 pairs, sorted by AAL)
AAL_SHORT_LABELS = [
    "Precentral", "Front Sup", "Front Sup Orb", "Front Mid", "Front Mid Orb",
    "Front Inf Ope", "Front Inf Tri", "Front Inf Orb", "Rolandic Oper", "Supp Motor Ar",
    "Olfactory", "Front Sup Med", "Front Med Orb", "Rectus", "Insula",
    "Cingulum Ant", "Cingulum Mid", "Cingulum Post", "Hippocampus", "ParaHippocamp",
    "Amygdala", "Calcarine", "Cuneus", "Lingual", "Occipital Sup",
    "Occipital Mid", "Occipital Inf", "Fusiform", "Postcentral", "Parietal Sup",
    "Parietal Inf", "SupraMarginal", "Angular", "Precuneus", "Paracentr Lob",
    "Caudate", "Putamen", "Pallidum", "Thalamus", "Heschl",
    "Temporal Sup", "Tempr Pol Sup", "Temporal Mid", "Tempr Pol Mid", "Temporal Inf",
]

# TVB Additive noise uses sqrt(2*D*dt_ms); D = 5e-5 -> sigma_eff = 0.01 per 1 ms step
SIGMA_DIFFUSION_D = 5e-5
BOLD_PRESET = "stephan2007_3t"
BOLD_DRIVE_SCALE = 0.1
FCD_WINDOW_TRS = 30
FCD_STEP_TRS = 2
# Fig. 2/3 parameters from fitting_dmf_to_rest_lsd.m:389-392 (selG=2.4, sel_wgaine=sel_wgaini=0.024)
G_OPT = 2.4
W_GAIN = 0.024
SWEEP_N_G = 20
SWEEP_DURATION_MS = 120000.0
EXP_DURATION_MS = 300000.0
EXP_SEEDS = (10, 20, 30, 40)


def _ensure_file(rel_path: str, local_name: str) -> pathlib.Path:
    repo_file = CACHE_DIR / "repo" / rel_path
    if repo_file.exists():
        return repo_file
    cached = CACHE_DIR / "downloads" / local_name
    if cached.exists():
        return cached
    cached.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(
        f"{REPO_RAW}/{rel_path}",
        headers={"User-Agent": "tvb-paper-reproductions"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        cached.write_bytes(resp.read())
    return cached


def load_herzog2023_dataset() -> Dict[str, object]:
    """Load AAL-90 SC, 5-HT2A PET density, and Deco-aligned PCB/LSD FC & FCD."""
    sc_path = _ensure_file("parameters/SC_and_5ht2a_receptors.mat", "SC_and_5ht2a_receptors.mat")
    fc_path = _ensure_file("parameters/fc_fcd_bold_sig_pcb_lsd.mat", "fc_fcd_bold_sig_pcb_lsd.mat")
    sc_mat = loadmat(sc_path)
    fc_mat = loadmat(fc_path)

    sc90 = np.asarray(sc_mat["sc90"], dtype=np.float64)
    c_mat = sc90 / np.max(sc90) * 0.2
    np.fill_diagonal(c_mat, 0.0)
    receptors = np.asarray(sc_mat["receptors"], dtype=np.float64).reshape(-1)
    strength = np.sum(c_mat, axis=1) / 2.0

    emp_fc = np.asarray(fc_mat["fc"], dtype=np.float64)  # (90, 90, 15, 2) interleaved AAL-90
    emp_fcd = np.asarray(fc_mat["fcd"], dtype=np.float64)  # (95, 95, 15, 2)
    tr_s = float(np.asarray(fc_mat["tr"]).item())
    flp = float(np.asarray(fc_mat["flp"]).item())
    fhi = float(np.asarray(fc_mat["fhi"]).item())

    n = c_mat.shape[0]
    sort_ids = np.concatenate([np.arange(0, n, 2), np.arange(1, n, 2)[::-1]])
    raw_pcb = np.tanh(np.arctanh(np.clip(emp_fc[:, :, :, 0], -0.999999, 0.999999)).mean(axis=2))
    raw_lsd = np.tanh(np.arctanh(np.clip(emp_fc[:, :, :, 1], -0.999999, 0.999999)).mean(axis=2))
    np.fill_diagonal(raw_pcb, 1.0)
    np.fill_diagonal(raw_lsd, 1.0)
    emp_fc_pcb = raw_pcb[np.ix_(sort_ids, sort_ids)]
    emp_fc_lsd = raw_lsd[np.ix_(sort_ids, sort_ids)]

    iu = np.triu_indices(n, k=1)
    sc_fc_unaligned_pcb = float(pearsonr(c_mat[iu], raw_pcb[iu])[0])
    sc_fc_aligned_pcb = float(pearsonr(c_mat[iu], emp_fc_pcb[iu])[0])
    sc_fc_unaligned_lsd = float(pearsonr(c_mat[iu], raw_lsd[iu])[0])
    sc_fc_aligned_lsd = float(pearsonr(c_mat[iu], emp_fc_lsd[iu])[0])
    rec_str_corr = float(pearsonr(strength, receptors)[0])

    aal_lobe = np.zeros(n, dtype=int)
    lobe_names = list(AAL_GROUPS.keys())
    for gi, name in enumerate(lobe_names):
        aal_lobe[AAL_GROUPS[name]] = gi
    dmf_lobe = aal_lobe[sort_ids]

    return {
        "C": c_mat,
        "receptors": receptors,
        "strength": strength,
        "emp_fc_pcb": emp_fc_pcb,
        "emp_fc_lsd": emp_fc_lsd,
        "emp_fcd_pcb": emp_fcd[:, :, :, 0],
        "emp_fcd_lsd": emp_fcd[:, :, :, 1],
        "tr_s": tr_s,
        "flp": flp,
        "fhi": fhi,
        "lobe_id": dmf_lobe,
        "lobe_names": lobe_names,
        "sort_ids": sort_ids,
        "sc_fc_unaligned_pcb": sc_fc_unaligned_pcb,
        "sc_fc_aligned_pcb": sc_fc_aligned_pcb,
        "sc_fc_unaligned_lsd": sc_fc_unaligned_lsd,
        "sc_fc_aligned_lsd": sc_fc_aligned_lsd,
        "rec_str_corr": rec_str_corr,
        "source": "paulodder/dmf_entropy (AAL-90 SC, 5-HT2A PET, PCB/LSD fMRI)",
    }


def analytic_fic_ji(strength: np.ndarray, g_val: float, alpha: float = 1.5) -> np.ndarray:
    """Analytical Feedback Inhibition Control weights from Herzog et al. (2023)."""
    return alpha * g_val * strength + 1.0


def build_dmf_network(
    c_mat: np.ndarray,
    g_val: float,
    j_i: np.ndarray,
    m_i: np.ndarray,
    dt: float = 1.0,
    sigma_d: float = SIGMA_DIFFUSION_D,
) -> NetworkSet:
    """Build stock TVB ``DecoBalancedExcInh`` AAL-90 mosaic network."""
    n = c_mat.shape[0]
    model = models.DecoBalancedExcInh(
        G=np.array([float(g_val)]),
        J_i=np.asarray(j_i, dtype=np.float64),
        M_i=np.asarray(m_i, dtype=np.float64),
        lamda=np.array([0.0]),
        variables_of_interest=("S_e", "S_i"),
    )
    scheme = integrators.HeunStochastic(
        dt=dt,
        noise=noise.Additive(nsig=np.array([sigma_d, sigma_d])),
    )
    sn = Subnetwork(name="dmf", nnodes=n, model=model, scheme=scheme)
    sn.projections = [
        intra(sn, "S_e", "S_e", weights=c_mat, lengths=np.zeros_like(c_mat), cv=1e6, coupling=MosaicLinear(a=1.0))
    ]
    return NetworkSet(subnets=[sn]).configure()


def synaptic_to_firing_rate_hz(
    s_e: np.ndarray,
    c_mat: np.ndarray,
    g_val: float,
    j_i: np.ndarray,
    m_i: np.ndarray,
    s_i: np.ndarray,
) -> np.ndarray:
    """Compute excitatory population firing rate ``H_e`` (Hz) matching DecoBalancedExcInh."""
    a_e, b_e, d_e = 310.0, 125.0, 0.16
    j_n, w_p, w_e, i_o = 0.15, 1.4, 1.0, 0.382
    coup = g_val * j_n * (s_e @ c_mat.T)
    i_e = w_e * i_o + w_p * j_n * s_e + coup - s_i * j_i[None, :]
    x_e = (a_e * i_e - b_e) * m_i[None, :]
    du = d_e * x_e
    safe = np.abs(du) < 1e-5
    du_safe = np.where(safe, 1.0, du)
    return np.where(safe, 1.0 / d_e + 0.5 * x_e, x_e / (1.0 - np.exp(-du_safe)))


def gamma_differential_entropy(rates_hz: np.ndarray) -> np.ndarray:
    """Compute regional differential entropy via the exact Gamma formula (nats)."""
    n_nodes = rates_hz.shape[1]
    out = np.zeros(n_nodes, dtype=np.float64)
    for idx in range(n_nodes):
        x = np.maximum(rates_hz[:, idx], 1e-4)
        mu = float(np.mean(x))
        var = float(np.var(x))
        if var < 1e-8 or not np.isfinite(mu) or not np.isfinite(var):
            out[idx] = np.nan
            continue
        k = (mu * mu) / var
        theta = var / mu
        out[idx] = k + np.log(theta) + gammaln(k) + (1.0 - k) * psi(k)
    return out


def bold_fc_and_fcd(
    rates_hz: np.ndarray,
    dt_ms: float,
    tr_s: float,
    flp: float,
    fhi: float,
    preset: str = BOLD_PRESET,
    fcd_window: int = FCD_WINDOW_TRS,
    fcd_step: int = FCD_STEP_TRS,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert firing rates to BOLD via ``apply_balloon_windkessel`` + Stage 1 FC/FCD.

    Trims ``min(10, T // 5)`` leading TRs to discard the Balloon-Windkessel HRF
    startup transient (leaving ``110 TRs`` from a ``120 TR`` post-burn-in input).
    """
    _, bold_ts = apply_balloon_windkessel(
        rates_hz,
        dt_ms=dt_ms,
        tr_ms=tr_s * 1000.0,
        drive_scale=BOLD_DRIVE_SCALE,
        preset=preset,
    )
    bold = np.nan_to_num(np.asarray(bold_ts, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    burn = min(10, bold.shape[0] // 5)
    bold = bold[burn:]
    bold -= bold.mean(axis=0, keepdims=True)
    fs = 1.0 / tr_s
    nyq = 0.5 * fs
    if bold.shape[0] > 18 and 0 < flp < fhi < nyq:
        b, a = butter(2, [flp, fhi], btype="bandpass", fs=fs)
        bold = filtfilt(b, a, bold, axis=0)
    fc = compute_fc(bold)
    win = min(fcd_window, max(6, bold.shape[0] // 2))
    if bold.shape[0] >= win + 4:
        fcd_mat, fcd_vals = compute_sw_fcd(bold, window_size=win, window_step=fcd_step)
    else:
        fcd_mat = np.eye(1)
        fcd_vals = np.array([], dtype=np.float64)
    return fc, fcd_mat, fcd_vals


def pool_empirical_fcd(emp_fcd_3d: np.ndarray) -> np.ndarray:
    """Flatten upper-triangle FCD entries pooled across all 15 empirical subjects."""
    iu = np.triu_indices(emp_fcd_3d.shape[0], k=1)
    pooled = np.concatenate([emp_fcd_3d[:, :, s][iu] for s in range(emp_fcd_3d.shape[2])])
    return pooled[np.isfinite(pooled)]


def run_vulkan_coupling_sweep(
    dataset: Dict[str, object],
    net: NetworkSet | None = None,
    g_vals: np.ndarray | None = None,
    duration_ms: float = SWEEP_DURATION_MS,
) -> Dict[str, object]:
    """Run Vulkan sweep over ``G`` with joint ``derived={"dmf.J_i": ...}`` FIC."""
    c_mat = dataset["C"]
    strength = dataset["strength"]
    n = c_mat.shape[0]
    if g_vals is None:
        g_vals = np.linspace(0.4, 3.0, SWEEP_N_G, dtype=np.float64)
    if net is None:
        net = build_dmf_network(c_mat, g_val=G_OPT, j_i=analytic_fic_ji(strength, G_OPT), m_i=np.ones(n), dt=1.0)

    def _fic_derived(param_map: dict) -> np.ndarray:
        g_row = np.asarray(param_map["dmf.G"], dtype=np.float64)
        return 1.5 * g_row[:, None] * strength[None, :] + 1.0

    derived = {"dmf.J_i": _fic_derived}
    mon = [monitors.TemporalAverage(period=10.0)]
    sweep(net, 200, params={"dmf.G": g_vals[:2]}, derived=derived, grid=False, monitors=mon, device="vulkan:0", seed=42)

    n_steps = int(duration_ms)
    t0 = time.perf_counter()
    res_v = sweep(net, n_steps, params={"dmf.G": g_vals}, derived=derived, grid=False, monitors=mon, device="vulkan:0", seed=42)
    t_vul = time.perf_counter() - t0

    t0 = time.perf_counter()
    sweep(net, n_steps, params={"dmf.G": g_vals}, derived=derived, grid=False, monitors=mon, device="cpu-openmp", seed=42)
    t_cpu = time.perf_counter() - t0

    return summarize_coupling_sweep(dataset, res_v, g_vals, t_vul, t_cpu, duration_ms)


def summarize_coupling_sweep(
    dataset: Dict[str, object],
    res_v: object,
    g_vals: np.ndarray,
    t_vul: float,
    t_cpu: float,
    duration_ms: float = SWEEP_DURATION_MS,
) -> Dict[str, object]:
    """Extract firing rate, entropy, and BOLD PCB FC fit across the joint ``(G, J_i)`` sweep."""
    c_mat = dataset["C"]
    strength = dataset["strength"]
    emp_fc = dataset["emp_fc_pcb"]
    n = c_mat.shape[0]
    iu = np.triu_indices(n, k=1)
    sq = np.asarray(res_v.squeezed())
    burn = sq.shape[1] // 5
    mean_ent = np.zeros(len(g_vals))
    mean_fr = np.zeros(len(g_vals))
    bold_fc_corr = np.zeros(len(g_vals))
    for i, g_v in enumerate(g_vals):
        j_i = analytic_fic_ji(strength, float(g_v))
        r_hz = synaptic_to_firing_rate_hz(sq[i, burn:, 0, :], c_mat, float(g_v), j_i, np.ones(n), sq[i, burn:, 1, :])
        mean_fr[i] = float(np.mean(r_hz))
        mean_ent[i] = float(np.nanmean(gamma_differential_entropy(r_hz)))
        sim_fc, _, _ = bold_fc_and_fcd(r_hz, dt_ms=10.0, tr_s=dataset["tr_s"], flp=dataset["flp"], fhi=dataset["fhi"])
        bold_fc_corr[i] = float(pearsonr(sim_fc[iu], emp_fc[iu])[0])

    return {
        "g_vals": g_vals,
        "mean_ent": mean_ent,
        "mean_fr": mean_fr,
        "fc_corr": bold_fc_corr,
        "t_vulkan": t_vul,
        "t_cpu": t_cpu,
        "n_g": len(g_vals),
        "duration_s": duration_ms / 1000.0,
        "device_used": str(getattr(res_v, "device_used", "vulkan:0")),
        "had_non_finite": bool(np.any(getattr(res_v, "had_non_finite", False))),
    }


def _run_dmf_bold_condition(
    dataset: Dict[str, object],
    g_val: float,
    m_i: np.ndarray,
    duration_ms: float = EXP_DURATION_MS,
    seed: int = 10,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    c_mat = dataset["C"]
    strength = dataset["strength"]
    n = c_mat.shape[0]
    j_i = analytic_fic_ji(strength, g_val)
    net = build_dmf_network(c_mat, g_val=g_val, j_i=j_i, m_i=m_i, dt=1.0, sigma_d=SIGMA_DIFFUSION_D)
    sim = Simulator(
        nets=net,
        monitors=[monitors.TemporalAverage(period=10.0)],
        simulation_length=duration_ms,
        backend="cpp",
    )
    sim.configure()
    res = sim.run(initial_conditions=[np.full((2, n, 1), 0.1, dtype=np.float64)], noise_seed=int(seed))
    arr = np.asarray(res[0][1])[:, :, :, 0]
    burn = arr.shape[0] // 5
    r_hz = synaptic_to_firing_rate_hz(arr[burn:, 0, :], c_mat, g_val, j_i, m_i, arr[burn:, 1, :])
    ent = gamma_differential_entropy(r_hz)
    fc, fcd_mat, fcd_vals = bold_fc_and_fcd(
        r_hz,
        dt_ms=10.0,
        tr_s=dataset["tr_s"],
        flp=dataset["flp"],
        fhi=dataset["fhi"],
    )
    return ent, fc, fcd_mat, fcd_vals


def run_5ht2a_entropy_experiment(
    dataset: Dict[str, object],
    g_opt: float = G_OPT,
    w_gain: float = W_GAIN,
    duration_ms: float = EXP_DURATION_MS,
    seeds: Tuple[int, ...] = EXP_SEEDS,
) -> Dict[str, object]:
    """Compare Baseline, empirical 5-HT2A gain, and shuffled-map null models."""
    receptors = dataset["receptors"]
    n = len(receptors)
    m_base = np.ones(n)
    m_5ht = 1.0 + w_gain * receptors
    rng = np.random.default_rng(123)
    m_shuf = 1.0 + w_gain * rng.permutation(receptors)

    ent_base, ent_5ht, ent_shuf = [], [], []
    fc_pcb_list, fc_lsd_list, fcd_pcb_ks, fcd_lsd_ks = [], [], [], []
    iu = np.triu_indices(n, k=1)
    emp_fcd_pcb = pool_empirical_fcd(dataset["emp_fcd_pcb"])
    emp_fcd_lsd = pool_empirical_fcd(dataset["emp_fcd_lsd"])
    fcd_shape = (0, 0)

    for sd in seeds:
        eb, fcb, fcd_mat_b, fcd_vb = _run_dmf_bold_condition(dataset, g_opt, m_base, duration_ms, sd)
        e5, fc5, _, fcd_v5 = _run_dmf_bold_condition(dataset, g_opt, m_5ht, duration_ms, sd)
        es, _, _, _ = _run_dmf_bold_condition(dataset, g_opt, m_shuf, duration_ms, sd)
        fcd_shape = fcd_mat_b.shape
        ent_base.append(eb)
        ent_5ht.append(e5)
        ent_shuf.append(es)
        fc_pcb_list.append(float(pearsonr(fcb[iu], dataset["emp_fc_pcb"][iu])[0]))
        fc_lsd_list.append(float(pearsonr(fc5[iu], dataset["emp_fc_lsd"][iu])[0]))
        if fcd_vb.size > 0:
            fcd_pcb_ks.append(float(fcd_ks_distance(fcd_vb, emp_fcd_pcb)))
        if fcd_v5.size > 0:
            fcd_lsd_ks.append(float(fcd_ks_distance(fcd_v5, emp_fcd_lsd)))

    return _aggregate_entropy_stats(
        dataset, ent_base, ent_5ht, ent_shuf, fc_pcb_list, fc_lsd_list,
        fcd_pcb_ks, fcd_lsd_ks, g_opt, w_gain, len(seeds), duration_ms, fcd_shape,
    )


def _aggregate_entropy_stats(
    dataset: Dict[str, object],
    ent_base: list,
    ent_5ht: list,
    ent_shuf: list,
    fc_pcb_list: list,
    fc_lsd_list: list,
    fcd_pcb_ks: list,
    fcd_lsd_ks: list,
    g_opt: float,
    w_gain: float,
    n_seeds: int,
    duration_ms: float,
    fcd_shape: Tuple[int, int],
) -> Dict[str, object]:
    eb_m = np.nanmean(ent_base, axis=0)
    e5_m = np.nanmean(ent_5ht, axis=0)
    es_m = np.nanmean(ent_shuf, axis=0)
    dh = (e5_m - eb_m) / np.maximum(np.abs(eb_m), 1e-6)
    dh_abs = e5_m - eb_m
    dh_sd = np.nanstd((np.asarray(ent_5ht) - np.asarray(ent_base)) / np.maximum(np.abs(eb_m), 1e-6), axis=0)
    dh_shuf = (es_m - eb_m) / np.maximum(np.abs(eb_m), 1e-6)

    strength = dataset["strength"]
    receptors = dataset["receptors"]
    r_str, p_str = spearmanr(strength, dh, nan_policy="omit")
    r_rec, p_rec = spearmanr(receptors, dh, nan_policy="omit")
    valid_rec = np.isfinite(receptors) & np.isfinite(dh)
    if np.sum(valid_rec) > 2:
        r_rec_p, p_rec_p = pearsonr(receptors[valid_rec], dh[valid_rec])
    else:
        r_rec_p, p_rec_p = float("nan"), float("nan")
    r_rec_shuf, _ = spearmanr(receptors, dh_shuf, nan_policy="omit")
    r_lin, p_lin = pearsonr(eb_m, e5_m)

    return {
        "ent_base": eb_m,
        "ent_5ht": e5_m,
        "ent_shuf": es_m,
        "ent_base_all": np.asarray(ent_base),
        "ent_5ht_all": np.asarray(ent_5ht),
        "delta_h": dh,
        "delta_h_abs": dh_abs,
        "delta_h_sd": dh_sd,
        "delta_h_shuf": dh_shuf,
        "r_strength": float(r_str),
        "p_strength": float(p_str),
        "r_receptor": float(r_rec),
        "p_receptor": float(p_rec),
        "r_receptor_pearson": float(r_rec_p),
        "p_receptor_pearson": float(p_rec_p),
        "r_receptor_r2": float(r_rec_p ** 2),
        "r_rec_shuf": float(r_rec_shuf),
        "r_linear": float(r_lin),
        "p_linear": float(p_lin),
        "fc_corr_pcb": float(np.tanh(np.arctanh(np.clip(fc_pcb_list, -0.999999, 0.999999)).mean())),
        "fc_corr_lsd": float(np.tanh(np.arctanh(np.clip(fc_lsd_list, -0.999999, 0.999999)).mean())),
        "fcd_ks_pcb": float(np.mean(fcd_pcb_ks)) if fcd_pcb_ks else float("nan"),
        "fcd_ks_lsd": float(np.mean(fcd_lsd_ks)) if fcd_lsd_ks else float("nan"),
        "fcd_shape": fcd_shape,
        "g_opt": g_opt,
        "w_gain": w_gain,
        "n_seeds": n_seeds,
        "duration_s": duration_ms / 1000.0,
    }


def _timing_label(t_vul: float, t_cpu: float) -> str:
    if t_vul <= t_cpu:
        return f"{t_vul:.2f}s vs CPU {t_cpu:.2f}s, {t_cpu / max(t_vul, 1e-6):.2f}× GPU"
    return f"{t_vul:.2f}s vs CPU {t_cpu:.2f}s, {t_vul / max(t_cpu, 1e-6):.2f}× slower"


def plot_herzog2023_main(dataset: Dict[str, object], sweep_res: Dict[str, object], exp_res: Dict[str, object]):
    """Render 4-panel reproduction mirroring Herzog et al. (2023) Figs. 2 & 3."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.4), constrained_layout=True)

    # Panel A: Regional entropy distributions
    ax = axes[0, 0]
    eb = exp_res["ent_base_all"].ravel()
    e5 = exp_res["ent_5ht_all"].ravel()
    eb, e5 = eb[np.isfinite(eb)], e5[np.isfinite(e5)]
    bins = np.linspace(min(eb.min(), e5.min()) - 0.05, max(eb.max(), e5.max()) + 0.05, 32)
    ax.hist(eb, bins=bins, density=True, alpha=0.65, color="#2146a8", label=f"Baseline (μ={eb.mean():.2f})")
    ax.hist(e5, bins=bins, density=True, alpha=0.65, color="#b81d1d", label=f"5-HT2A agonism (μ={e5.mean():.2f})")
    ax.axvline(eb.mean(), color="#2146a8", ls="--", lw=1.6)
    ax.axvline(e5.mean(), color="#b81d1d", ls="--", lw=1.6)
    ax.set_xlabel("Local differential entropy (nats)")
    ax.set_ylabel("Density")
    ax.set_title(f"A. Entropy shift (G={exp_res['g_opt']:.1f}, w_gain={exp_res['w_gain']:.3f})")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(alpha=0.25)

    # Panel B: Linear scatter with colorbar
    ax = axes[0, 1]
    eb_m, e5_m = exp_res["ent_base"], exp_res["ent_5ht"]
    sc = ax.scatter(eb_m, e5_m, c=dataset["strength"], cmap="plasma", s=46, edgecolor="k", lw=0.4)
    lims = [min(eb_m.min(), e5_m.min()) - 0.05, max(eb_m.max(), e5_m.max()) + 0.05]
    ax.plot(lims, lims, "k--", lw=1.1, label="Identity")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("Baseline local entropy (nats)")
    ax.set_ylabel("5-HT2A local entropy (nats)")
    ax.set_title(f"B. Linear heterogeneous shift (r={exp_res['r_linear']:.3f})")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.grid(alpha=0.25)
    fig.colorbar(sc, ax=ax, label="AAL-90 structural strength")

    # Panel C: Layout-aware subgridspec (no fig.add_axes bypass)
    axes[1, 0].set_axis_off()
    gs_c = axes[1, 0].get_subplotspec().subgridspec(1, 2, wspace=0.14)
    ax_c1 = fig.add_subplot(gs_c[0, 0])
    ax_c2 = fig.add_subplot(gs_c[0, 1], sharey=ax_c1)
    ax_c1.scatter(dataset["strength"], exp_res["delta_h"], color="#2146a8", alpha=0.82, s=26)
    ax_c1.set_xlabel("Structural strength")
    ax_c1.set_ylabel("Relative Δh")
    ax_c1.set_title(f"C1. Strength (ρ={exp_res['r_strength']:.2f})", fontsize=9.8)
    ax_c1.grid(alpha=0.25)

    ax_c2.scatter(
        dataset["receptors"], exp_res["delta_h"], color="#b81d1d", alpha=0.82, s=26,
        label=f"Real (ρ={exp_res['r_receptor']:.2f}, Pearson R²={exp_res['r_receptor_r2']:.3f})",
    )
    ax_c2.scatter(
        dataset["receptors"], exp_res["delta_h_shuf"], color="#888888", alpha=0.55, s=20,
        label=f"Shuf (ρ={exp_res['r_rec_shuf']:.2f})",
    )
    y_lo, y_hi = ax_c1.get_ylim()
    ax_c1.set_ylim(y_lo, y_hi + 0.24 * (y_hi - y_lo))
    ax_c2.set_xlabel("5-HT2A density")
    plt.setp(ax_c2.get_yticklabels(), visible=False)
    ax_c2.set_title("C2. 5-HT2A density vs. null", fontsize=9.8)
    ax_c2.legend(frameon=False, fontsize=7.6, loc="upper left")
    ax_c2.grid(alpha=0.25)

    # Panel D: Joint (G, J_i(G)) Balloon-Windkessel BOLD sweep
    ax = axes[1, 1]
    g = sweep_res["g_vals"]
    l1 = ax.plot(g, sweep_res["mean_ent"], "o-", color="#b81d1d", ms=4, lw=1.8, label="Mean entropy (nats)")
    ax.set_xlabel("Global coupling G  [joint derived $J_i(G)$]")
    ax.set_ylabel("Mean local entropy (nats)", color="#b81d1d")
    ax2 = ax.twinx()
    l2 = ax2.plot(g, sweep_res["fc_corr"], "s--", color="#2146a8", ms=3.8, lw=1.6, label="BOLD PCB FC r")
    ax2.set_ylabel("Empirical BOLD PCB FC r", color="#2146a8")
    ax.set_title(
        f"D. {sweep_res['device_used']} {sweep_res['n_g']}-pt G-sweep "
        f"({_timing_label(sweep_res['t_vulkan'], sweep_res['t_cpu'])})"
    )
    lines = l1 + l2
    ax.legend(lines, [ln.get_label() for ln in lines], frameon=False, fontsize=8.2, loc="upper left")
    ax.grid(alpha=0.25)

    fig.suptitle(
        "Herzog et al. (2023) — TVB Reproduction (DecoBalancedExcInh + AAL-90 + Stephan 2007 3T BOLD)",
        fontsize=12.5,
        fontweight="bold",
    )
    return fig


def plot_herzog2023_paired_comparison(dataset: Dict[str, object], exp_res: Dict[str, object], ref_path: pathlib.Path):
    """Pair original Herzog et al. (2023) Fig. 2 with all 45 bilateral AAL-90 regions."""
    import matplotlib.pyplot as plt

    repro_fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(11.8, 7.2), constrained_layout=True)
    dh = exp_res["delta_h"]
    dh_bil = 0.5 * (dh[:45] + dh[45:][::-1])
    # Plot ALL 45 bilateral regions so highest-Δh regions (e.g. Cuneus/Precuneus) are never dropped
    order = np.argsort(dh_bil)
    y = np.arange(len(order))
    ax_l.barh(y, dh_bil[order], color="#9c0d0d", alpha=0.88)
    ax_l.set_yticks(y)
    ax_l.set_yticklabels([AAL_SHORT_LABELS[i] for i in order], fontsize=6.4)
    ax_l.invert_yaxis()
    ax_l.set_xlabel("Relative entropy change Δh")
    ax_l.set_title("TVB all 45 bilateral AAL-90 regions (lowest top → highest bottom)", fontsize=9.2)
    ax_l.grid(axis="x", alpha=0.25)

    eb_m, e5_m = exp_res["ent_base"], exp_res["ent_5ht"]
    ax_r.scatter(eb_m, e5_m, color="#b81d1d", edgecolor="k", lw=0.4, s=42, alpha=0.85)
    lims = [min(eb_m.min(), e5_m.min()) - 0.04, max(eb_m.max(), e5_m.max()) + 0.04]
    ax_r.plot(lims, lims, "k--", lw=1.1)
    ax_r.set_xlim(lims)
    ax_r.set_ylim(lims)
    ax_r.set_xlabel("Local entropy without 5-HT2A agonism (nats)")
    ax_r.set_ylabel("Local entropy with 5-HT2A agonism (nats)")
    ax_r.set_title(
        f"TVB linear shift (r={exp_res['r_linear']:.3f}, ρ_str={exp_res['r_strength']:.2f}, "
        f"Pearson R²_rec={exp_res['r_receptor_r2']:.3f})",
        fontsize=9.2,
    )
    ax_r.grid(alpha=0.25)

    fig = compose_paired_figure(
        ref_path,
        repro_fig,
        ref_title="Original manuscript — Herzog et al., Sci Rep 13:6244 (2023), Fig. 2 (CC-BY 4.0)",
        repro_title=(
            f"TVB Reproduction — DecoBalancedExcInh (G={exp_res['g_opt']:.1f}, "
            f"w_gain={exp_res['w_gain']:.3f}, {exp_res['duration_s']:.0f} s)"
        ),
        layout="vertical",
        figsize=(11.8, 13.4),
    )
    plt.close(repro_fig)
    return fig

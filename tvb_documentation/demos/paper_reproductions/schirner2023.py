# -*- coding: utf-8 -*-
"""Helpers for reproducing Schirner, Deco & Ritter (2023).

*Learning how network structure shapes decision-making for bio-inspired computing.*
Nature Communications 14:2963 (2023), DOI: ``10.1038/s41467-023-38626-y``.
Reference repo: ``https://github.com/BrainModes/fast-slow``.

Assembles a TVB ``mosaic`` multiscale network coupling:
1. A cortical large-scale BNM (stock ``models.ReducedWongWangExcInh`` with
   Deco-scaled ``connectivity_76.zip`` and joint ``derived`` FIC
   ``balance_fic_analytical(sc, G, lamda)``), and
2. A competing 2AFC Murray–Jaramillo–Wang (2017) frontoparietal decision-making
   circuit built with ``models.ExprModel.from_equations``
   (``Competing2AFCExpr``, ``default_compensated_f32=True``, ``tau_s = 60 ms``).

Axis convention audit (vs. published Fig. 5c):
In Murray–Jaramillo–Wang (2017) ``2-node-model.py``, Module 1 (``S_A1, S_B1``,
weaker self-excitation ``J_SAME_M1 = 0.3169``) receives the sensory evidence
(``I_app_A, I_app_B``), while Module 2 (``S_A2, S_B2``, stronger self-excitation
``J_SAME_M2 = 0.3510``) acts as the downstream readout pool. Correlating input
noise in M1 boosts accuracy strongly whereas correlating M2 noise has minimal
effect. In Schirner et al. (2023) Fig. 5c, accuracy rises vertically downward
along ``Input correlation PPC``, so mapping **M1 = PPC (sensory input)** and
**M2 = PFC (readout)** reproduces the exact Fig. 5c orientation.
"""

from __future__ import annotations

import pathlib
import time
from typing import Dict, Tuple

import numpy as np
from scipy.stats import pearsonr

from tvb.analyzers import compute_fc
from tvb.analyzers.fcd import balance_fic_analytical
from tvb.datatypes import connectivity
from tvb.simulator import integrators, models, monitors, noise
from tvb.simulator.backend import sweep
from tvb.simulator.backend.cpp import eval_model_dfun
from tvb.simulator.mosaic import (
    Linear as MosaicLinear,
    NetworkSet,
    Simulator,
    Subnetwork,
    inter,
    intra,
)

from .data_utils import compose_paired_figure

# Exact Murray–Jaramillo–Wang (2017) synaptic weights from 2-node-model.py
J_SAME_M1 = 0.3169
J_DIFF_M1 = -0.0330
J_SAME_M2 = 0.3510
J_DIFF_M2 = -0.0671
J_SAME_M2_TO_M1 = 0.0200
J_DIFF_M2_TO_M1 = -0.0200
J_SAME_M1_TO_M2 = 0.0750
J_DIFF_M1_TO_M2 = -0.0750
I0_DM = 0.334
# Paper Methods & 2-node-model.py:145,373 specify tau_S = 60 ms, 30 Hz PFC correctness
# threshold (40 Hz integration readout in Murray-Jaramillo-Wang 2017), and MW_noise_SD = 0.007347.
TAU_S_MS = 60.0
DECISION_THRESH_HZ = 30.0
MW_NOISE_SD = 0.007347
AMP_SWEEP_CONTRAST = 2.4   # ~74% accuracy at (0,0) matching Fig. 5a purple/magenta center
CORR_SWEEP_CONTRAST = 3.2  # yields 80-100% accuracy span across corr_PPC matching Fig. 5c
SWEEP_DURATION_MS = 30000.0
TRIAL_HORIZON_MS = 8000
N_TRIALS_DEFAULT = 400
CTX_G_OPT = 0.86
CTX_LAM_OPT = 0.40


def _ww_expr(u: str) -> str:
    """Clean, non-redundant L'Hôpital-guarded Wong–Wang transfer expression."""
    return f"{u}/(1.0 - exp(-clip(d_act*{u}, -50.0, 50.0)))"


def _build_competing_2afc_cls():
    """Construct Competing2AFCExpr via Stage 1 ``models.ExprModel.from_equations``."""
    return models.ExprModel.from_equations(
        name="Competing2AFCExpr",
        state_vars=("S_A1", "S_B1", "S_A2", "S_B2"),
        params={
            "a_act": 270.0,
            "b_act": 108.0,
            "d_act": 0.154,
            "gamma": 0.641,
            "tau_s": TAU_S_MS,
            "I_0": I0_DM,
            "I_app_A": 0.0118 * 1.064,
            "I_app_B": 0.0118 * 0.936,
            "I_bias_m1": 0.0,
            "I_bias_m2": 0.0,
            "g_ctx": 0.02,
            "lsi_mean": 0.0,
            "lsi_scale": 1.0,
            "mix_lsi": 1.0,
        },
        intermediates=[
            # Normalize large-scale cortical coupling c_pfc matching 2-node-model.py:299-303:
            # LSI_norm = (c_pfc - lsi_mean) * lsi_scale, mixed as mix_lsi * LSI_norm into I_A1 & I_B1.
            ("lsi_norm", "(c_pfc - lsi_mean) * lsi_scale"),
            ("I_A1", "0.3169*S_A1 - 0.0330*S_B1 + 0.0200*S_A2 - 0.0200*S_B2 + I_0 + I_app_A + I_bias_m1 + g_ctx * mix_lsi * lsi_norm"),
            ("I_B1", "-0.0330*S_A1 + 0.3169*S_B1 - 0.0200*S_A2 + 0.0200*S_B2 + I_0 + I_app_B + I_bias_m1 + g_ctx * mix_lsi * lsi_norm"),
            ("I_A2", "0.0750*S_A1 - 0.0750*S_B1 + 0.3510*S_A2 - 0.0671*S_B2 + I_0 + I_bias_m2"),
            ("I_B2", "-0.0750*S_A1 + 0.0750*S_B1 - 0.0671*S_A2 + 0.3510*S_B2 + I_0 + I_bias_m2"),
            ("u_A1", "a_act*I_A1 - b_act"),
            ("u_B1", "a_act*I_B1 - b_act"),
            ("u_A2", "a_act*I_A2 - b_act"),
            ("u_B2", "a_act*I_B2 - b_act"),
            ("r_A1", f"where(abs(u_A1) < 1e-4, 1.0/d_act + 0.5*u_A1, {_ww_expr('u_A1')})"),
            ("r_B1", f"where(abs(u_B1) < 1e-4, 1.0/d_act + 0.5*u_B1, {_ww_expr('u_B1')})"),
            ("r_A2", f"where(abs(u_A2) < 1e-4, 1.0/d_act + 0.5*u_A2, {_ww_expr('u_A2')})"),
            ("r_B2", f"where(abs(u_B2) < 1e-4, 1.0/d_act + 0.5*u_B2, {_ww_expr('u_B2')})"),
        ],
        equations={
            "S_A1": "-S_A1/tau_s + 0.001*gamma*(1.0 - S_A1)*r_A1",
            "S_B1": "-S_B1/tau_s + 0.001*gamma*(1.0 - S_B1)*r_B1",
            "S_A2": "-S_A2/tau_s + 0.001*gamma*(1.0 - S_A2)*r_A2",
            "S_B2": "-S_B2/tau_s + 0.001*gamma*(1.0 - S_B2)*r_B2",
        },
        cvar=(0,),
        coupling_terms=("c_pfc",),
        ranges={s: (0.05, 0.9) for s in ("S_A1", "S_B1", "S_A2", "S_B2")},
        boundaries={s: (0.0, 1.0) for s in ("S_A1", "S_B1", "S_A2", "S_B2")},
        voi=("S_A1", "S_B1", "S_A2", "S_B2"),
        default_compensated_f32=True,
        doc="Two-module competing 2AFC Wong–Wang decision circuit (Murray–Jaramillo–Wang 2017).",
    )


Competing2AFCExpr = _build_competing_2afc_cls()


def _ww_transfer(u: np.ndarray, d: float = 0.154) -> np.ndarray:
    safe = np.abs(u) < 1e-4
    u_safe = np.where(safe, 1.0, u)
    return np.where(safe, 1.0 / d + 0.5 * u, u_safe / (1.0 - np.exp(-np.clip(d * u_safe, -50.0, 50.0))))


def verify_competing_2afc_parity() -> float:
    """Verify NumPy ``dfun`` vs. compiled ``ExprVm`` parity via ``eval_model_dfun``."""
    model = Competing2AFCExpr()
    model.configure()
    x = np.array([[[0.25]], [[0.18]], [[0.30]], [[0.12]]], dtype=np.float64)
    c = np.array([[[0.40]]], dtype=np.float64)
    d_py = model.dfun(x, c)
    d_vm = eval_model_dfun(model, x, c, allow_custom=True)
    max_diff = float(np.max(np.abs(d_py - d_vm)))
    if not np.allclose(d_py, d_vm, rtol=1e-4, atol=1e-6):
        raise AssertionError(f"Competing2AFCExpr parity mismatch: {max_diff:.3e}")
    return max_diff


def load_schirner2023_dataset() -> Dict[str, object]:
    """Load TVB template 76-node connectome (Deco-scaled to max 0.2) & hub indices."""
    conn = connectivity.Connectivity.from_file("connectivity_76.zip")
    conn.configure()
    sc = conn.weights.copy().astype(np.float64)
    sc = 0.5 * (sc + sc.T)
    np.fill_diagonal(sc, 0.0)
    sc = sc / max(np.max(sc), 1e-8) * 0.2
    strength = sc.sum(axis=1)
    labels = [str(x) for x in conn.region_labels]
    label_to_idx = {nm: i for i, nm in enumerate(labels)}
    # Explicit bilateral matched frontoparietal hubs (avoids RH-only [:6] slice and PCI/PCM/PCS cingulate matches)
    pfc_hubs = ("rPFCCL", "rPFCDL", "rPFCM", "lPFCCL", "lPFCDL", "lPFCM")
    ppc_hubs = ("rPCIP", "rIP", "lPCIP", "lIP")
    pfc_idx = [label_to_idx[nm] for nm in pfc_hubs if nm in label_to_idx]
    ppc_idx = [label_to_idx[nm] for nm in ppc_hubs if nm in label_to_idx]
    pfc_idx = pfc_idx or list(range(6))
    ppc_idx = ppc_idx or list(range(12, 18))
    return {
        "sc": sc,
        "lengths": conn.tract_lengths.copy(),
        "strength": strength,
        "labels": labels,
        "pfc_idx": pfc_idx,
        "ppc_idx": ppc_idx,
        "source": "TVB connectivity_76.zip template (Deco-scaled proxy for GDPR HCP-379)",
    }


def build_ctx_network(
    sc: np.ndarray,
    g_val: float,
    strength: np.ndarray,
    lam_val: float = CTX_LAM_OPT,
) -> NetworkSet:
    """Build 76-node ``ReducedWongWangExcInh`` with ``(G, lamda)``-dependent FIC ``J_i(G, lamda)``."""
    del strength
    n = sc.shape[0]
    j_i = balance_fic_analytical(sc, float(g_val), lamda=float(lam_val))
    model = models.ReducedWongWangExcInh(
        G=np.array([float(g_val)]),
        J_i=j_i,
        lamda=np.array([float(lam_val)]),
        variables_of_interest=("S_e", "S_i"),
    )
    scheme = integrators.HeunStochastic(dt=1.0, noise=noise.Additive(nsig=np.array([5e-5, 5e-5])))
    sn = Subnetwork(name="ctx", nnodes=n, model=model, scheme=scheme)
    sn.projections = [
        intra(sn, "S_e", "S_e", weights=sc, lengths=np.zeros_like(sc), cv=1e6, coupling=MosaicLinear(a=1.0))
    ]
    return NetworkSet(subnets=[sn]).configure()


def run_vulkan_ei_sweep(
    dataset: Dict[str, object],
    net: NetworkSet | None = None,
    duration_ms: float = SWEEP_DURATION_MS,
) -> Dict[str, object]:
    """Run single 48-run ``(G, lamda)`` 30 s Vulkan sweep with joint ``derived`` ``J_i(G, lamda)``."""
    sc = dataset["sc"]
    strength = dataset["strength"]
    g_vals = np.linspace(0.5, 3.0, 8, dtype=np.float64)
    lam_vals = np.linspace(0.0, 1.0, 6, dtype=np.float64)
    if net is None:
        net = build_ctx_network(sc, g_val=CTX_G_OPT, strength=strength, lam_val=CTX_LAM_OPT)

    def _fic_table(p):
        gs = np.asarray(p["ctx.G"], dtype=np.float64)
        ls = (
            np.asarray(p["ctx.lamda"], dtype=np.float64)
            if "ctx.lamda" in p
            else np.full_like(gs, CTX_LAM_OPT)
        )
        return np.stack(
            [balance_fic_analytical(sc, float(g), lamda=float(l)) for g, l in zip(gs, ls)],
            axis=0,
        )

    derived = {"ctx.J_i": _fic_table}
    mon = [monitors.TemporalAverage(period=10.0)]
    sweep(net, 200, params={"ctx.G": g_vals[:2]}, derived=derived, grid=False, monitors=mon, device="vulkan:0", seed=42)

    pgrid = {"ctx.G": g_vals, "ctx.lamda": lam_vals}
    t0 = time.perf_counter()
    res_v = sweep(net, int(duration_ms), params=pgrid, derived=derived, grid=True, monitors=mon, device="vulkan:0", seed=42)
    t_vul = time.perf_counter() - t0

    t0 = time.perf_counter()
    sweep(net, int(duration_ms), params=pgrid, derived=derived, grid=True, monitors=mon, device="cpu-openmp", seed=42)
    t_cpu = time.perf_counter() - t0

    sq = np.asarray(res_v.squeezed())
    grid_se = np.asarray(res_v.grid_view(sq[:, :, 0, :]))
    return _score_ei_grid(sc, grid_se, g_vals, lam_vals, t_vul, t_cpu, str(getattr(res_v, "device_used", "vulkan:0")), duration_ms)


def _score_ei_grid(
    sc: np.ndarray,
    grid_se: np.ndarray,
    g_vals: np.ndarray,
    lam_vals: np.ndarray,
    t_vul: float,
    t_cpu: float,
    device_used: str,
    duration_ms: float,
) -> Dict[str, object]:
    n = sc.shape[0]
    iu = np.triu_indices(n, k=1)
    burn = grid_se.shape[2] // 4
    mean_fc = np.zeros((len(g_vals), len(lam_vals)))
    sc_fc_r = np.zeros((len(g_vals), len(lam_vals)))
    mean_se = np.zeros((len(g_vals), len(lam_vals)))
    for i in range(len(g_vals)):
        for j in range(len(lam_vals)):
            seg = grid_se[i, j, burn:, :]
            mean_se[i, j] = float(np.mean(seg))
            fc = compute_fc(seg)
            mean_fc[i, j] = float(np.mean(fc[iu]))
            sc_fc_r[i, j] = float(pearsonr(fc[iu], sc[iu])[0]) if np.std(fc[iu]) > 1e-8 else 0.0
    return {
        "g_vals": g_vals,
        "lam_vals": lam_vals,
        "mean_fc": mean_fc,
        "sc_fc_r": sc_fc_r,
        "mean_se": mean_se,
        "t_vulkan": t_vul,
        "t_cpu": t_cpu,
        "device_used": device_used,
        "duration_s": duration_ms / 1000.0,
    }


def _simulate_2afc_batch(
    bias_m1: float,
    bias_m2: float,
    corr_m1: float = 0.0,
    corr_m2: float = 0.0,
    contrast: float = 6.4,
    n_trials: int = N_TRIALS_DEFAULT,
    n_steps: int = TRIAL_HORIZON_MS,
    dt: float = 1.0,
    sigma: float = 0.009,
    seed: int = 0,
    tau_s: float = TAU_S_MS,
    thresh_hz: float = DECISION_THRESH_HZ,
) -> Tuple[float, float, float]:
    """Vectorized 2AFC batch (M1=PPC, M2=PFC) returning (acc%, mean_RT_s, undec%)."""
    rng = np.random.default_rng(seed)
    s_a1 = np.full(n_trials, 0.10, dtype=np.float64)
    s_b1 = np.full(n_trials, 0.10, dtype=np.float64)
    s_a2 = np.full(n_trials, 0.10, dtype=np.float64)
    s_b2 = np.full(n_trials, 0.10, dtype=np.float64)
    n_a1, n_b1, n_a2, n_b2 = (np.zeros(n_trials) for _ in range(4))
    i_app_a = 0.0118 * (1.0 + contrast / 100.0)
    i_app_b = 0.0118 * (1.0 - contrast / 100.0)
    dec_t = np.full(n_trials, np.nan)
    dec_win = np.zeros(n_trials, dtype=bool)
    decided = np.zeros(n_trials, dtype=bool)

    tau_ampa = 2.0
    decay = dt / tau_ampa
    ou_scale = np.sqrt(dt / tau_ampa) * sigma
    # Align shared/independent mixing with upstream 2-node-model.py:299-303:
    # LSI_A1, LSI_B1 = 0.5 * noise + 0.5 * LSI_PPC (variance-preserving correlated decomposition).
    c1_s, c1_i = np.sqrt(max(corr_m1, 0.0)), np.sqrt(max(1.0 - corr_m1, 0.0))
    c2_s, c2_i = np.sqrt(max(corr_m2, 0.0)), np.sqrt(max(1.0 - corr_m2, 0.0))

    for step in range(n_steps):
        sh1, sh2 = rng.standard_normal(n_trials), rng.standard_normal(n_trials)
        # Shared LSI component + independent noise component preserving total input SD
        lsi_1 = c1_s * sh1
        lsi_2 = c2_s * sh2
        n_a1 += -decay * n_a1 + ou_scale * (0.5 * c1_i * rng.standard_normal(n_trials) + 0.5 * lsi_1) * 2.0
        n_b1 += -decay * n_b1 + ou_scale * (0.5 * c1_i * rng.standard_normal(n_trials) + 0.5 * lsi_1) * 2.0
        n_a2 += -decay * n_a2 + ou_scale * (0.5 * c2_i * rng.standard_normal(n_trials) + 0.5 * lsi_2) * 2.0
        n_b2 += -decay * n_b2 + ou_scale * (0.5 * c2_i * rng.standard_normal(n_trials) + 0.5 * lsi_2) * 2.0

        ia1 = J_SAME_M1 * s_a1 + J_DIFF_M1 * s_b1 + J_SAME_M2_TO_M1 * s_a2 + J_DIFF_M2_TO_M1 * s_b2 + I0_DM + i_app_a + bias_m1 + n_a1
        ib1 = J_DIFF_M1 * s_a1 + J_SAME_M1 * s_b1 + J_DIFF_M2_TO_M1 * s_a2 + J_SAME_M2_TO_M1 * s_b2 + I0_DM + i_app_b + bias_m1 + n_b1
        ia2 = J_SAME_M1_TO_M2 * s_a1 + J_DIFF_M1_TO_M2 * s_b1 + J_SAME_M2 * s_a2 + J_DIFF_M2 * s_b2 + I0_DM + bias_m2 + n_a2
        ib2 = J_DIFF_M1_TO_M2 * s_a1 + J_SAME_M1_TO_M2 * s_b1 + J_DIFF_M2 * s_a2 + J_SAME_M2 * s_b2 + I0_DM + bias_m2 + n_b2

        ra1, rb1 = _ww_transfer(270.0 * ia1 - 108.0), _ww_transfer(270.0 * ib1 - 108.0)
        ra2, rb2 = _ww_transfer(270.0 * ia2 - 108.0), _ww_transfer(270.0 * ib2 - 108.0)
        s_a1 = np.clip(s_a1 + dt * (-s_a1 / tau_s + 0.000641 * (1.0 - s_a1) * ra1), 0.0, 1.0)
        s_b1 = np.clip(s_b1 + dt * (-s_b1 / tau_s + 0.000641 * (1.0 - s_b1) * rb1), 0.0, 1.0)
        s_a2 = np.clip(s_a2 + dt * (-s_a2 / tau_s + 0.000641 * (1.0 - s_a2) * ra2), 0.0, 1.0)
        s_b2 = np.clip(s_b2 + dt * (-s_b2 / tau_s + 0.000641 * (1.0 - s_b2) * rb2), 0.0, 1.0)

        hit_a = (~decided) & (ra2 >= thresh_hz) & (ra2 > rb2)
        hit_b = (~decided) & (rb2 >= thresh_hz) & (rb2 > ra2)
        dec_t[hit_a | hit_b] = step * dt / 1000.0
        dec_win[hit_a] = True
        decided |= hit_a | hit_b
        if decided.all():
            break

    undec = ~decided
    # Undecided trials never crossed the 30 Hz threshold -> counted as misses with RT = horizon
    dec_t[undec] = n_steps * dt / 1000.0
    return float(100.0 * dec_win.mean()), float(np.nanmean(dec_t)), float(100.0 * undec.mean())


def run_fig5_input_landscape(n_trials: int = N_TRIALS_DEFAULT, n_steps: int = TRIAL_HORIZON_MS) -> Dict[str, object]:
    """Reproduce Fig. 5a–d with ``tau_s=60 ms``, ``30 Hz`` threshold, 8 s horizon."""
    amps = np.linspace(-0.01, 0.01, 13)
    corrs = np.linspace(0.0, 1.0, 11)
    acc_amp = np.zeros((len(amps), len(amps)))
    rt_amp = np.zeros((len(amps), len(amps)))
    undec_amp = np.zeros((len(amps), len(amps)))
    for i, a_ppc in enumerate(amps):
        for j, a_pfc in enumerate(amps):
            acc_amp[i, j], rt_amp[i, j], undec_amp[i, j] = _simulate_2afc_batch(
                bias_m1=float(a_ppc), bias_m2=float(a_pfc),
                contrast=AMP_SWEEP_CONTRAST,
                n_trials=n_trials, n_steps=n_steps, seed=100 + i * 20 + j,
            )

    acc_cor = np.zeros((len(corrs), len(corrs)))
    rt_cor = np.zeros((len(corrs), len(corrs)))
    for i, c_ppc in enumerate(corrs):
        for j, c_pfc in enumerate(corrs):
            acc_cor[i, j], rt_cor[i, j], _ = _simulate_2afc_batch(
                bias_m1=0.0, bias_m2=0.0, corr_m1=float(c_ppc), corr_m2=float(c_pfc),
                contrast=CORR_SWEEP_CONTRAST,
                n_trials=n_trials, n_steps=n_steps, seed=500 + i * 20 + j,
            )

    return {
        "amps": amps,
        "corrs": corrs,
        "acc_amp": acc_amp,
        "rt_amp": rt_amp,
        "undec_amp": undec_amp,
        "acc_cor": acc_cor,
        "rt_cor": rt_cor,
        "tau_s": TAU_S_MS,
        "thresh_hz": DECISION_THRESH_HZ,
        "horizon_s": n_steps / 1000.0,
        "n_trials": n_trials,
    }


def run_mosaic_multiscale_demo(
    dataset: Dict[str, object],
    sim_length_ms: float = 20000.0,
    seed: int = 7,
) -> Dict[str, object]:
    """Run TVB ``mosaic`` coupling 76-node ``ReducedWongWangExcInh`` into ``Competing2AFCExpr``."""
    sc = dataset["sc"]
    n_ctx = sc.shape[0]
    ctx_model = models.ReducedWongWangExcInh(
        G=np.array([CTX_G_OPT]),
        J_i=balance_fic_analytical(sc, float(CTX_G_OPT), lamda=float(CTX_LAM_OPT)),
        lamda=np.array([CTX_LAM_OPT]),
        variables_of_interest=("S_e",),
    )
    # Estimate cortical S_e mean/SD for upstream 2-node-model.py:299-303 LSI normalization:
    # LSI_PPC = (drive - mean_norm) * (MW_NOISE_SD / std_norm), mixed 50/50 with local noise.
    ctx_probe = Subnetwork(
        name="ctx", nnodes=n_ctx, node_indices=np.arange(n_ctx), model=ctx_model,
        scheme=integrators.HeunStochastic(dt=1.0, noise=noise.Additive(nsig=np.array([5e-5, 5e-5]))),
        monitors=[monitors.TemporalAverage(period=10.0)],
    )
    ctx_probe.projections = [
        intra(ctx_probe, "S_e", "S_e", weights=sc, lengths=np.zeros_like(sc), cv=1e6, coupling=MosaicLinear(a=1.0))
    ]
    sim_probe = Simulator(nets=NetworkSet(subnets=[ctx_probe]).configure(), simulation_length=5000.0, backend="cpp").configure()
    sim_probe.run(initial_conditions=[np.full((2, n_ctx, 1), 0.15)], noise_seed=seed)
    _, y_probe = sim_probe.local_results["ctx"][0]
    ppc_drv = np.asarray(y_probe[100:, 0, :, 0])[:, dataset["ppc_idx"]].mean(axis=1)
    lsi_mean = float(np.mean(ppc_drv))
    lsi_scale = float(MW_NOISE_SD / max(float(np.std(ppc_drv)), 1e-4))

    dm_model = Competing2AFCExpr(
        g_ctx=np.array([1.0]),
        lsi_mean=np.array([lsi_mean]),
        lsi_scale=np.array([lsi_scale]),
        mix_lsi=np.array([0.5]),
        variables_of_interest=("S_A1", "S_B1", "S_A2", "S_B2"),
    )
    ctx = Subnetwork(
        name="ctx", nnodes=n_ctx, node_indices=np.arange(n_ctx), model=ctx_model,
        scheme=integrators.HeunStochastic(dt=1.0, noise=noise.Additive(nsig=np.array([5e-5, 5e-5]))),
        monitors=[monitors.TemporalAverage(period=10.0)],
    )
    ctx.projections = [
        intra(ctx, "S_e", "S_e", weights=sc, lengths=np.zeros_like(sc), cv=1e6, coupling=MosaicLinear(a=1.0))
    ]
    # Match local noise SD = 0.5 * MW_NOISE_SD (= 0.003674) under TVB Additive convention:
    # increment SD = sqrt(2 * nsig * dt) => nsig = 0.5 * (0.5 * MW_NOISE_SD)^2 for dt = 1.0 ms.
    # (Applied directly on gating variables S as white noise; OU current noise is used in _simulate_2afc_batch.)
    dm_nsig = 0.5 * (0.5 * MW_NOISE_SD) ** 2
    dm = Subnetwork(
        name="dm", nnodes=1, node_indices=np.array([0]), model=dm_model,
        scheme=integrators.EulerStochastic(dt=1.0, noise=noise.Additive(nsig=np.full(4, dm_nsig))),
        monitors=[monitors.TemporalAverage(period=10.0)],
    )
    w_ppc = np.zeros((1, n_ctx), dtype=np.float64)
    w_ppc[0, dataset["ppc_idx"]] = 1.0 / len(dataset["ppc_idx"])
    # Route bilateral PPC hubs into Module 1 (M1 = PPC sensory input); target_cvar="S_A1" feeds
    # the shared coupling slot (named c_pfc in Competing2AFCExpr) into both I_A1 and I_B1.
    inter_p = inter(ctx, dm, source_cvar="S_e", target_cvar="S_A1", weights=w_ppc,
                    lengths=np.zeros((1, n_ctx)), cv=1e6, coupling=MosaicLinear(a=1.0))
    net = NetworkSet(subnets=[ctx, dm], projections=[inter_p]).configure()

    sim = Simulator(nets=net, simulation_length=sim_length_ms, backend="cpp")
    sim.configure()
    sim.run(
        initial_conditions=[np.full((2, n_ctx, 1), 0.15), np.full((4, 1, 1), 0.10)],
        noise_seed=seed,
    )
    ctx_t, ctx_y = sim.local_results["ctx"][0]
    dm_t, dm_y = sim.local_results["dm"][0]
    ctx_ts = np.asarray(ctx_y)[:, 0, :, 0]
    dm_ts = np.asarray(dm_y)[:, :, 0, 0]  # (T, 4): S_A1, S_B1, S_A2, S_B2
    outcome = "Correct (A wins)" if dm_ts[-1, 2] > dm_ts[-1, 3] else "Error (B wins)"

    # Speed-accuracy curve across positive shared input biases (decided regime)
    biases = np.linspace(-0.004, 0.009, 9)
    sat_acc, sat_rt = [], []
    for k, b in enumerate(biases):
        a, r, _ = _simulate_2afc_batch(bias_m1=float(b), bias_m2=float(b), seed=900 + k)
        sat_acc.append(a)
        sat_rt.append(r)
    sat_res = pearsonr(sat_rt, sat_acc)
    burn = ctx_ts.shape[0] // 4
    ctx_fc = compute_fc(ctx_ts[burn:])
    iu = np.triu_indices(n_ctx, k=1)
    return {
        "t_ms": np.asarray(ctx_t),
        "dm_t_ms": np.asarray(dm_t),
        "ctx_mean_se": ctx_ts.mean(axis=1),
        "ctx_fc_mean": float(np.mean(ctx_fc[iu])),
        "ctx_sc_fc_r": float(pearsonr(ctx_fc[iu], sc[iu])[0]),
        "dm_arr": dm_ts,
        "trial_seed": seed,
        "trial_outcome": outcome,
        "biases": biases,
        "sat_acc": np.asarray(sat_acc),
        "sat_rt": np.asarray(sat_rt),
        "sat_r": float(sat_res.statistic),
        "sat_p": float(sat_res.pvalue),
    }


def _timing_label(t_vul: float, t_cpu: float) -> str:
    if t_vul <= t_cpu:
        return f"{t_vul:.2f}s vs CPU {t_cpu:.2f}s, {t_cpu / max(t_vul, 1e-6):.2f}× GPU"
    return f"{t_vul:.2f}s vs CPU {t_cpu:.2f}s, {t_vul / max(t_cpu, 1e-6):.2f}× slower"


def plot_schirner2023_main(ei_res: Dict[str, object], f5_res: Dict[str, object], ms_res: Dict[str, object]):
    """Render 4-panel reproduction mirroring Schirner, Deco & Ritter (2023)."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 9.2), constrained_layout=True)
    amp_ticks = [-0.010, -0.005, 0.000, 0.005, 0.010]
    amp_lbls = ["-0.010", "-0.005", "0.000", "0.005", "0.010"]

    ax = axes[0, 0]
    a = f5_res["amps"]
    im = ax.imshow(f5_res["acc_amp"], origin="upper", aspect="auto", extent=[a[0], a[-1], a[-1], a[0]], cmap="inferno")
    ax.set_xticks(amp_ticks); ax.set_xticklabels(amp_lbls)
    ax.set_yticks(amp_ticks); ax.set_yticklabels(amp_lbls)
    ax.set_xlabel("Input amplitude PFC / M2 (nA)")
    ax.set_ylabel("Input amplitude PPC / M1 (nA)")
    ax.set_title(f"A. Accuracy (%) — τ_S={f5_res['tau_s']:.0f} ms, {f5_res['thresh_hz']:.0f} Hz")
    fig.colorbar(im, ax=ax, label="Accuracy (%)")

    ax = axes[0, 1]
    im2 = ax.imshow(f5_res["rt_amp"], origin="upper", aspect="auto", extent=[a[0], a[-1], a[-1], a[0]], cmap="magma")
    ax.set_xticks(amp_ticks); ax.set_xticklabels(amp_lbls)
    ax.set_yticks(amp_ticks); ax.set_yticklabels(amp_lbls)
    ax.set_xlabel("Input amplitude PFC / M2 (nA)")
    ax.set_ylabel("Input amplitude PPC / M1 (nA)")
    ax.set_title(f"B. Integration time (s) — {f5_res['horizon_s']:.0f} s horizon")
    fig.colorbar(im2, ax=ax, label="RT / integration time (s)")

    ax = axes[1, 0]
    g, lam = ei_res["g_vals"], ei_res["lam_vals"]
    im3 = ax.imshow(ei_res["sc_fc_r"].T, origin="lower", aspect="auto", extent=[g[0], g[-1], lam[0], lam[-1]], cmap="viridis")
    ax.set_xlabel("Global coupling G  [joint derived $J_i(G, \\lambda)$]")
    ax.set_ylabel("Feedforward inhibition λ")
    ax.set_title(
        f"C. {ei_res['device_used']} {ei_res['duration_s']:.0f}s SC–FC r "
        f"({_timing_label(ei_res['t_vulkan'], ei_res['t_cpu'])})"
    )
    fig.colorbar(im3, ax=ax, label="SC–FC correlation r")

    ax = axes[1, 1]
    sc_plot = ax.scatter(ms_res["sat_rt"], ms_res["sat_acc"], c=ms_res["biases"], cmap="coolwarm", s=85, edgecolor="k", lw=0.6)
    ax.plot(ms_res["sat_rt"], ms_res["sat_acc"], "k--", lw=1.2, alpha=0.65)
    ax.set_xlabel("Decision integration time (s)")
    ax.set_ylabel("Correct decisions (%)")
    ax.set_title(f"D. Speed–accuracy trade-off (r={ms_res['sat_r']:.2f}, p={ms_res['sat_p']:.2e})")
    ax.grid(alpha=0.25)
    fig.colorbar(sc_plot, ax=ax, label="Shared bias (nA)")

    fig.suptitle(
        "Schirner, Deco & Ritter (2023) — TVB Reproduction (Mosaic RWW + 2AFC ExprModel)",
        fontsize=12.5,
        fontweight="bold",
    )
    return fig


def plot_schirner2023_multiscale_traces(ms_res: Dict[str, object]):
    """Visualize live ``mosaic`` cortical (``ctx``) and local 2AFC (``dm``) traces."""
    import matplotlib.pyplot as plt

    fig, (ax_c, ax_d) = plt.subplots(2, 1, figsize=(10.5, 5.4), sharex=True, constrained_layout=True)
    t_s = ms_res["t_ms"] / 1000.0
    dm_t_s = ms_res["dm_t_ms"] / 1000.0
    dm_arr = ms_res["dm_arr"]

    ax_c.plot(t_s, ms_res["ctx_mean_se"], color="#2b83e8", lw=1.6, label="ctx mean $S_e$ (76 nodes)")
    ax_c.set_ylabel("Cortical $S_e$")
    ax_c.set_title(
        f"Multiscale mosaic coupling — ctx → Competing2AFCExpr "
        f"(mean FC={ms_res['ctx_fc_mean']:.3f}, SC–FC r={ms_res['ctx_sc_fc_r']:.3f})"
    )
    ax_c.legend(frameon=False, loc="upper right")
    ax_c.grid(alpha=0.25)

    labels = ("$S_{A1}$ (PPC/M1)", "$S_{B1}$ (PPC/M1)", "$S_{A2}$ (PFC/M2)", "$S_{B2}$ (PFC/M2)")
    styles = (("-", "#d62728"), ("--", "#d62728"), ("-", "#1f77b4"), ("--", "#1f77b4"))
    for k, (lbl, (ls, col)) in enumerate(zip(labels, styles)):
        ax_d.plot(dm_t_s, dm_arr[:, k], ls=ls, color=col, lw=1.7, label=lbl)
    ax_d.set_xlabel("Time (s)")
    ax_d.set_ylabel("NMDA gating $S$")
    ax_d.set_title(f"Local monitor: sim.local_results['dm'] — seed={ms_res['trial_seed']} ({ms_res['trial_outcome']})")
    ax_d.legend(frameon=False, ncol=4, loc="center right", fontsize=8.5)
    ax_d.grid(alpha=0.25)
    return fig


def plot_schirner2023_paired_comparison(f5_res: Dict[str, object], ref_path: pathlib.Path):
    """Pair original Schirner et al. (2023) Fig. 5 with our TVB reproduction."""
    import matplotlib.pyplot as plt

    repro_fig, axes = plt.subplots(2, 2, figsize=(9.8, 6.2), constrained_layout=True)
    a, c = f5_res["amps"], f5_res["corrs"]
    panels = [
        (0, 0, f5_res["acc_amp"], [a[0], a[-1], a[-1], a[0]], "inferno", "PFC / M2 amp (nA)", "PPC / M1 amp (nA)", "TVB — Accuracy (%)", "Accuracy (%)"),
        (0, 1, f5_res["rt_amp"], [a[0], a[-1], a[-1], a[0]], "magma", "PFC / M2 amp (nA)", "PPC / M1 amp (nA)", "TVB — Integration time (s)", "RT (s)"),
        (1, 0, f5_res["acc_cor"], [c[0], c[-1], c[-1], c[0]], "inferno", "PFC / M2 corr", "PPC / M1 corr", "TVB — Accuracy (%)", "Accuracy (%)"),
        (1, 1, f5_res["rt_cor"], [c[0], c[-1], c[-1], c[0]], "magma", "PFC / M2 corr", "PPC / M1 corr", "TVB — Integration time (s)", "RT (s)"),
    ]
    for r, col, mat, ext, cmap, xl, yl, ttl, cbl in panels:
        ax = axes[r, col]
        im = ax.imshow(mat, origin="upper", aspect="auto", extent=ext, cmap=cmap)
        if r == 0:
            ax.set_xticks([-0.01, 0.0, 0.01])
            ax.set_yticks([-0.01, 0.0, 0.01])
        ax.set_xlabel(xl, fontsize=8.5)
        ax.set_ylabel(yl, fontsize=8.5)
        ax.set_title(ttl, fontsize=9.4)
        fig_cb = repro_fig.colorbar(im, ax=ax, shrink=0.92)
        fig_cb.set_label(cbl, fontsize=8.0)

    fig = compose_paired_figure(
        ref_path,
        repro_fig,
        ref_title="Original manuscript — Schirner, Deco & Ritter, Nat Commun 14:2963 (2023), Fig. 5 (CC-BY 4.0)",
        repro_title=(
            f"TVB Reproduction — τ_S={f5_res['tau_s']:.0f} ms, {f5_res['thresh_hz']:.0f} Hz, "
            f"{f5_res['n_trials']} trials/px, {f5_res['horizon_s']:.0f} s horizon"
        ),
        layout="vertical",
        figsize=(10.6, 10.6),
    )
    plt.close(repro_fig)
    return fig

# -*- coding: utf-8 -*-
"""Helpers for reproducing Schirner, Deco & Ritter (2023).

*Learning how network structure shapes decision-making for bio-inspired computing.*
Nature Communications 14:2963 (2023), DOI: ``10.1038/s41467-023-38626-y``.
Reference repo: ``https://github.com/BrainModes/fast-slow``.

Assembles a TVB ``mosaic`` multiscale network coupling:
1. A cortical large-scale BNM (stock ``models.ReducedWongWangExcInh`` with
   ``G``-dependent analytical FIC ``J_i(G) = 1.0 + 0.35 * G * strength``), and
2. A competing 2AFC Murray–Jaramillo–Wang (2017) frontoparietal decision-making
   circuit implemented as a custom C++ ``ExprVm`` model
   (``Competing2AFCExpr``, ``default_compensated_f32=True``).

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

from tvb.basic.neotraits.api import Final, List as TraitList, NArray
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


def _ww_expr(u: str) -> str:
    """Clean, non-redundant L'Hôpital-guarded Wong–Wang transfer expression."""
    return f"{u}/(1.0 - exp(-clip(d_act*{u}, -50.0, 50.0)))"


class Competing2AFCExpr(models.Model):
    """Two-module competing 2AFC Wong–Wang decision circuit as C++ ``ExprVm``.

    Models coupled sensory/PPC (Module 1: ``S_A1, S_B1``) and readout/PFC
    (Module 2: ``S_A2, S_B2``) pools with NMDA gating (``tau_S = 100 ms``),
    L'Hôpital-guarded Wong–Wang transfer function, and external cortical drive
    ``c_pfc`` (from the ``mosaic`` ``inter()`` projection).
    """

    nvar = 4
    nintvar = 0
    _nvar = 4
    cvar = np.array([0, 2], dtype=np.int32)
    number_of_modes = 1
    state_variables = ("S_A1", "S_B1", "S_A2", "S_B2")
    variables_of_interest = TraitList(
        of=str,
        default=("S_A1", "S_B1", "S_A2", "S_B2"),
        choices=("S_A1", "S_B1", "S_A2", "S_B2"),
    )
    state_variable_range = Final(
        default={
            "S_A1": np.array([0.05, 0.9]),
            "S_B1": np.array([0.05, 0.9]),
            "S_A2": np.array([0.05, 0.9]),
            "S_B2": np.array([0.05, 0.9]),
        }
    )
    state_variable_boundaries = Final(
        default={
            "S_A1": np.array([0.0, 1.0]),
            "S_B1": np.array([0.0, 1.0]),
            "S_A2": np.array([0.0, 1.0]),
            "S_B2": np.array([0.0, 1.0]),
        }
    )
    default_compensated_f32 = True
    coupling_terms = ("c_pfc",)
    parameter_names = (
        "a_act", "b_act", "d_act", "gamma", "tau_s",
        "I_0", "I_app_A", "I_app_B", "I_bias_m1", "I_bias_m2", "g_ctx",
    )

    a_act = NArray(default=np.array([270.0]))
    b_act = NArray(default=np.array([108.0]))
    d_act = NArray(default=np.array([0.154]))
    gamma = NArray(default=np.array([0.641]))
    tau_s = NArray(default=np.array([100.0]))
    I_0 = NArray(default=np.array([I0_DM]))
    I_app_A = NArray(default=np.array([0.0118 * 1.064]))
    I_app_B = NArray(default=np.array([0.0118 * 0.936]))
    I_bias_m1 = NArray(default=np.array([0.0]))
    I_bias_m2 = NArray(default=np.array([0.0]))
    g_ctx = NArray(default=np.array([0.02]))

    dfun_intermediates = Final(
        default=(
            ("I_A1", "0.3169*S_A1 - 0.0330*S_B1 + 0.0200*S_A2 - 0.0200*S_B2 + I_0 + I_app_A + I_bias_m1 + g_ctx*c_pfc"),
            ("I_B1", "-0.0330*S_A1 + 0.3169*S_B1 - 0.0200*S_A2 + 0.0200*S_B2 + I_0 + I_app_B + I_bias_m1 + g_ctx*c_pfc"),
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
        )
    )
    state_variable_dfuns = Final(
        default={
            "S_A1": "-S_A1/tau_s + 0.001*gamma*(1.0 - S_A1)*r_A1",
            "S_B1": "-S_B1/tau_s + 0.001*gamma*(1.0 - S_B1)*r_B1",
            "S_A2": "-S_A2/tau_s + 0.001*gamma*(1.0 - S_A2)*r_A2",
            "S_B2": "-S_B2/tau_s + 0.001*gamma*(1.0 - S_B2)*r_B2",
        }
    )

    def dfun(self, state_variables, coupling, local_coupling=0.0):
        s_a1, s_b1, s_a2, s_b2 = state_variables[:4]
        c_pfc = coupling[0] if coupling is not None and len(coupling) > 0 else 0.0
        ext = self.g_ctx * c_pfc
        i_a1 = J_SAME_M1 * s_a1 + J_DIFF_M1 * s_b1 + J_SAME_M2_TO_M1 * s_a2 + J_DIFF_M2_TO_M1 * s_b2 + self.I_0 + self.I_app_A + self.I_bias_m1 + ext
        i_b1 = J_DIFF_M1 * s_a1 + J_SAME_M1 * s_b1 + J_DIFF_M2_TO_M1 * s_a2 + J_SAME_M2_TO_M1 * s_b2 + self.I_0 + self.I_app_B + self.I_bias_m1 + ext
        i_a2 = J_SAME_M1_TO_M2 * s_a1 + J_DIFF_M1_TO_M2 * s_b1 + J_SAME_M2 * s_a2 + J_DIFF_M2 * s_b2 + self.I_0 + self.I_bias_m2
        i_b2 = J_DIFF_M1_TO_M2 * s_a1 + J_SAME_M1_TO_M2 * s_b1 + J_DIFF_M2 * s_a2 + J_SAME_M2 * s_b2 + self.I_0 + self.I_bias_m2
        r_a1 = _ww_transfer(self.a_act * i_a1 - self.b_act, self.d_act)
        r_b1 = _ww_transfer(self.a_act * i_b1 - self.b_act, self.d_act)
        r_a2 = _ww_transfer(self.a_act * i_a2 - self.b_act, self.d_act)
        r_b2 = _ww_transfer(self.a_act * i_b2 - self.b_act, self.d_act)
        return np.array([
            -s_a1 / self.tau_s + 0.001 * self.gamma * (1.0 - s_a1) * r_a1,
            -s_b1 / self.tau_s + 0.001 * self.gamma * (1.0 - s_b1) * r_b1,
            -s_a2 / self.tau_s + 0.001 * self.gamma * (1.0 - s_a2) * r_a2,
            -s_b2 / self.tau_s + 0.001 * self.gamma * (1.0 - s_b2) * r_b2,
        ])


def _ww_transfer(u: np.ndarray, d: float = 0.154) -> np.ndarray:
    safe = np.abs(u) < 1e-4
    u_safe = np.where(safe, 1.0, u)
    return np.where(safe, 1.0 / d + 0.5 * u, u_safe / (1.0 - np.exp(-np.clip(d * u_safe, -50.0, 50.0))))


def verify_competing_2afc_parity() -> float:
    """Verify NumPy ``dfun`` vs. compiled ``ExprVm`` parity via ``eval_model_dfun``."""
    model = Competing2AFCExpr()
    model.configure()
    x = np.array([[[0.25]], [[0.18]], [[0.30]], [[0.12]]], dtype=np.float64)
    c = np.array([[[0.40]], [[0.0]]], dtype=np.float64)
    d_py = model.dfun(x, c)
    d_vm = eval_model_dfun(model, x, c, allow_custom=True)
    max_diff = float(np.max(np.abs(d_py - d_vm)))
    if not np.allclose(d_py, d_vm, rtol=1e-4, atol=1e-6):
        raise AssertionError(f"Competing2AFCExpr parity mismatch: {max_diff:.3e}")
    return max_diff


def load_schirner2023_dataset() -> Dict[str, object]:
    """Load TVB template 76-node connectome & identify PFC/PPC hub nodes."""
    conn = connectivity.Connectivity.from_file("connectivity_76.zip")
    conn.configure()
    sc = conn.weights.copy().astype(np.float64)
    sc = 0.5 * (sc + sc.T)
    np.fill_diagonal(sc, 0.0)
    sc = sc / max(np.max(sc), 1e-8)
    strength = sc.sum(axis=1)
    labels = [str(x) for x in conn.region_labels]
    pfc_idx = [i for i, nm in enumerate(labels) if any(k in nm.upper() for k in ("PFC", "F1", "F2", "F3", "OF"))][:6]
    ppc_idx = [i for i, nm in enumerate(labels) if any(k in nm.upper() for k in ("PC", "IP", "SP", "P1", "P2"))][:6]
    pfc_idx = pfc_idx or list(range(6))
    ppc_idx = ppc_idx or list(range(12, 18))
    return {
        "sc": sc,
        "lengths": conn.tract_lengths.copy(),
        "strength": strength,
        "labels": labels,
        "pfc_idx": pfc_idx,
        "ppc_idx": ppc_idx,
        "source": "TVB connectivity_76.zip template (proxy for GDPR-restricted HCP-379)",
    }


def _build_ctx_network(sc: np.ndarray, g_val: float, strength: np.ndarray, lam_val: float = 0.2) -> NetworkSet:
    """Build 76-node ``ReducedWongWangExcInh`` with ``G``-dependent FIC ``J_i(G)``."""
    n = sc.shape[0]
    j_i = 1.0 + 0.35 * float(g_val) * strength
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


def run_vulkan_ei_sweep(dataset: Dict[str, object]) -> Dict[str, object]:
    """Run ``(G, lamda)`` sweep with ``G``-dependent FIC ``J_i(G)`` on Vulkan vs CPU."""
    sc = dataset["sc"]
    strength = dataset["strength"]
    n = sc.shape[0]
    g_vals = np.linspace(0.5, 3.0, 8, dtype=np.float64)
    lam_vals = np.linspace(0.0, 1.0, 6, dtype=np.float64)
    n_steps = 4000
    iu = np.triu_indices(n, k=1)

    # Warmup shader cache
    warm_net = _build_ctx_network(sc, g_vals[0], strength)
    sweep(warm_net, 200, params={"ctx.lamda": lam_vals[:2]}, grid=False,
          monitors=[monitors.TemporalAverage(period=10.0)], device="vulkan:0")

    mean_fc = np.zeros((len(g_vals), len(lam_vals)))
    sc_fc_r = np.zeros((len(g_vals), len(lam_vals)))
    mean_se = np.zeros((len(g_vals), len(lam_vals)))
    t_vul, t_cpu = 0.0, 0.0
    device_used = "vulkan:0"

    for i, g_v in enumerate(g_vals):
        net = _build_ctx_network(sc, float(g_v), strength)
        t0 = time.perf_counter()
        res_v = sweep(
            net, n_steps, params={"ctx.lamda": lam_vals}, grid=False,
            monitors=[monitors.TemporalAverage(period=10.0)], device="vulkan:0",
        )
        t_vul += time.perf_counter() - t0
        device_used = str(getattr(res_v, "device_used", device_used))

        t0 = time.perf_counter()
        sweep(
            net, n_steps, params={"ctx.lamda": lam_vals}, grid=False,
            monitors=[monitors.TemporalAverage(period=10.0)], device="cpu-openmp",
        )
        t_cpu += time.perf_counter() - t0

        sq = np.asarray(res_v.squeezed())
        burn = sq.shape[1] // 4
        for j in range(len(lam_vals)):
            seg = sq[j, burn:, 0, :]
            mean_se[i, j] = float(np.mean(seg))
            fc = np.nan_to_num(np.corrcoef(seg.T), nan=0.0)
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
    }


def _simulate_2afc_batch(
    bias_m1: float,
    bias_m2: float,
    corr_m1: float = 0.0,
    corr_m2: float = 0.0,
    contrast: float = 6.4,
    n_trials: int = 400,
    n_steps: int = 4000,
    dt: float = 1.0,
    sigma: float = 0.009,
    seed: int = 0,
) -> Tuple[float, float]:
    """Vectorized 2AFC trial batch (M1 = sensory/PPC, M2 = readout/PFC) with dt-safe OU."""
    rng = np.random.default_rng(seed)
    s_a1 = np.full(n_trials, 0.10, dtype=np.float64)
    s_b1 = np.full(n_trials, 0.10, dtype=np.float64)
    s_a2 = np.full(n_trials, 0.10, dtype=np.float64)
    s_b2 = np.full(n_trials, 0.10, dtype=np.float64)
    n_a1 = np.zeros(n_trials)
    n_b1 = np.zeros(n_trials)
    n_a2 = np.zeros(n_trials)
    n_b2 = np.zeros(n_trials)
    i_app_a = 0.0118 * (1.0 + contrast / 100.0)
    i_app_b = 0.0118 * (1.0 - contrast / 100.0)
    dec_t = np.full(n_trials, np.nan)
    dec_win = np.zeros(n_trials, dtype=bool)
    decided = np.zeros(n_trials, dtype=bool)

    tau_ampa = 2.0
    decay = dt / tau_ampa
    ou_scale = np.sqrt(dt / tau_ampa) * sigma
    c1_s, c1_i = np.sqrt(max(corr_m1, 0.0)), np.sqrt(max(1.0 - corr_m1, 0.0))
    c2_s, c2_i = np.sqrt(max(corr_m2, 0.0)), np.sqrt(max(1.0 - corr_m2, 0.0))

    for step in range(n_steps):
        sh1 = rng.standard_normal(n_trials)
        sh2 = rng.standard_normal(n_trials)
        n_a1 += -decay * n_a1 + ou_scale * (c1_s * sh1 + c1_i * rng.standard_normal(n_trials))
        n_b1 += -decay * n_b1 + ou_scale * (c1_s * sh1 + c1_i * rng.standard_normal(n_trials))
        n_a2 += -decay * n_a2 + ou_scale * (c2_s * sh2 + c2_i * rng.standard_normal(n_trials))
        n_b2 += -decay * n_b2 + ou_scale * (c2_s * sh2 + c2_i * rng.standard_normal(n_trials))

        ia1 = J_SAME_M1 * s_a1 + J_DIFF_M1 * s_b1 + J_SAME_M2_TO_M1 * s_a2 + J_DIFF_M2_TO_M1 * s_b2 + I0_DM + i_app_a + bias_m1 + n_a1
        ib1 = J_DIFF_M1 * s_a1 + J_SAME_M1 * s_b1 + J_DIFF_M2_TO_M1 * s_a2 + J_SAME_M2_TO_M1 * s_b2 + I0_DM + i_app_b + bias_m1 + n_b1
        ia2 = J_SAME_M1_TO_M2 * s_a1 + J_DIFF_M1_TO_M2 * s_b1 + J_SAME_M2 * s_a2 + J_DIFF_M2 * s_b2 + I0_DM + bias_m2 + n_a2
        ib2 = J_DIFF_M1_TO_M2 * s_a1 + J_SAME_M1_TO_M2 * s_b1 + J_DIFF_M2 * s_a2 + J_SAME_M2 * s_b2 + I0_DM + bias_m2 + n_b2

        ra1, rb1 = _ww_transfer(270.0 * ia1 - 108.0), _ww_transfer(270.0 * ib1 - 108.0)
        ra2, rb2 = _ww_transfer(270.0 * ia2 - 108.0), _ww_transfer(270.0 * ib2 - 108.0)
        s_a1 = np.clip(s_a1 + dt * (-s_a1 / 100.0 + 0.000641 * (1.0 - s_a1) * ra1), 0.0, 1.0)
        s_b1 = np.clip(s_b1 + dt * (-s_b1 / 100.0 + 0.000641 * (1.0 - s_b1) * rb1), 0.0, 1.0)
        s_a2 = np.clip(s_a2 + dt * (-s_a2 / 100.0 + 0.000641 * (1.0 - s_a2) * ra2), 0.0, 1.0)
        s_b2 = np.clip(s_b2 + dt * (-s_b2 / 100.0 + 0.000641 * (1.0 - s_b2) * rb2), 0.0, 1.0)

        hit_a = (~decided) & (ra2 >= 25.0) & (ra2 > rb2)
        hit_b = (~decided) & (rb2 >= 25.0) & (rb2 > ra2)
        dec_t[hit_a | hit_b] = step * dt / 1000.0
        dec_win[hit_a] = True
        decided |= hit_a | hit_b
        if decided.all():
            break

    undec = ~decided
    dec_win[undec] = ra2[undec] > rb2[undec]
    dec_t[undec] = n_steps * dt / 1000.0
    return float(100.0 * dec_win.mean()), float(np.nanmean(dec_t))


def run_fig5_input_landscape() -> Dict[str, object]:
    """Reproduce Fig. 5a–d with ``amps=[-0.01, 0.01]``, 400 trials/px, 4000 ms."""
    amps = np.linspace(-0.01, 0.01, 13)
    corrs = np.linspace(0.0, 1.0, 11)
    # Row (y-axis) = PPC (M1 sensory input), Col (x-axis) = PFC (M2 readout)
    acc_amp = np.zeros((len(amps), len(amps)))
    rt_amp = np.zeros((len(amps), len(amps)))
    for i, a_ppc in enumerate(amps):
        for j, a_pfc in enumerate(amps):
            acc_amp[i, j], rt_amp[i, j] = _simulate_2afc_batch(
                bias_m1=float(a_ppc), bias_m2=float(a_pfc),
                n_trials=400, n_steps=4000, seed=100 + i * 20 + j,
            )

    acc_cor = np.zeros((len(corrs), len(corrs)))
    rt_cor = np.zeros((len(corrs), len(corrs)))
    for i, c_ppc in enumerate(corrs):
        for j, c_pfc in enumerate(corrs):
            acc_cor[i, j], rt_cor[i, j] = _simulate_2afc_batch(
                bias_m1=0.0, bias_m2=0.0, corr_m1=float(c_ppc), corr_m2=float(c_pfc),
                n_trials=400, n_steps=4000, seed=500 + i * 20 + j,
            )

    return {
        "amps": amps,
        "corrs": corrs,
        "acc_amp": acc_amp,
        "rt_amp": rt_amp,
        "acc_cor": acc_cor,
        "rt_cor": rt_cor,
    }


def run_mosaic_multiscale_demo(dataset: Dict[str, object]) -> Dict[str, object]:
    """Run TVB ``mosaic`` coupling 76-node ``ReducedWongWangExcInh`` into ``Competing2AFCExpr``."""
    sc = dataset["sc"]
    n_ctx = sc.shape[0]
    g_ctx = 1.8
    ctx_model = models.ReducedWongWangExcInh(
        G=np.array([g_ctx]),
        J_i=1.0 + 0.35 * g_ctx * dataset["strength"],
        lamda=np.array([0.2]),
        variables_of_interest=("S_e",),
    )
    dm_model = Competing2AFCExpr(variables_of_interest=("S_A1", "S_B1", "S_A2", "S_B2"))
    ctx = Subnetwork(
        name="ctx", nnodes=n_ctx, node_indices=np.arange(n_ctx), model=ctx_model,
        scheme=integrators.HeunStochastic(dt=1.0, noise=noise.Additive(nsig=np.array([5e-5, 5e-5]))),
        monitors=[monitors.TemporalAverage(period=10.0)],
    )
    ctx.projections = [
        intra(ctx, "S_e", "S_e", weights=sc, lengths=np.zeros_like(sc), cv=1e6, coupling=MosaicLinear(a=1.0))
    ]
    dm = Subnetwork(
        name="dm", nnodes=1, node_indices=np.array([0]), model=dm_model,
        scheme=integrators.EulerStochastic(dt=1.0, noise=noise.Additive(nsig=np.array([1e-5, 1e-5, 1e-5, 1e-5]))),
        monitors=[monitors.TemporalAverage(period=10.0)],
    )
    w_hub = np.zeros((1, n_ctx), dtype=np.float64)
    w_hub[0, dataset["pfc_idx"]] = 1.0 / len(dataset["pfc_idx"])
    inter_p = inter(ctx, dm, source_cvar="S_e", target_cvar="S_A1", weights=w_hub,
                    lengths=np.zeros((1, n_ctx)), cv=1e6, coupling=MosaicLinear(a=0.05))
    net = NetworkSet(subnets=[ctx, dm], projections=[inter_p]).configure()

    sim = Simulator(nets=net, simulation_length=2500.0, backend="cpp")
    sim.configure()
    sim.run(
        initial_conditions=[np.full((2, n_ctx, 1), 0.15), np.full((4, 1, 1), 0.10)],
        noise_seed=7,
    )
    ctx_t, ctx_y = sim.local_results["ctx"][0]
    dm_t, dm_y = sim.local_results["dm"][0]
    ctx_ts = np.asarray(ctx_y)[:, 0, :, 0]
    dm_ts = np.asarray(dm_y)[:, :, 0, 0]  # (T, 4): S_A1, S_B1, S_A2, S_B2

    # Speed-accuracy curve across shared input bias levels
    biases = np.linspace(-0.009, 0.009, 9)
    sat_acc, sat_rt = [], []
    for k, b in enumerate(biases):
        a, r = _simulate_2afc_batch(bias_m1=float(b), bias_m2=float(b), n_trials=400, n_steps=4000, seed=900 + k)
        sat_acc.append(a)
        sat_rt.append(r)
    sat_res = pearsonr(sat_rt, sat_acc)
    ctx_fc = np.nan_to_num(np.corrcoef(ctx_ts[50:].T), nan=0.0)
    iu = np.triu_indices(n_ctx, k=1)
    return {
        "t_ms": np.asarray(ctx_t),
        "dm_t_ms": np.asarray(dm_t),
        "ctx_mean_se": ctx_ts.mean(axis=1),
        "ctx_fc_mean": float(np.mean(ctx_fc[iu])),
        "dm_arr": dm_ts,
        "biases": biases,
        "sat_acc": np.asarray(sat_acc),
        "sat_rt": np.asarray(sat_rt),
        "sat_r": float(sat_res.statistic),
        "sat_p": float(sat_res.pvalue),
    }


def _timing_label(t_vul: float, t_cpu: float) -> str:
    if t_vul <= t_cpu:
        return f"{t_vul:.2f}s vs CPU {t_cpu:.2f}s ({t_cpu / max(t_vul, 1e-6):.2f}× GPU)"
    return f"{t_vul:.2f}s vs CPU {t_cpu:.2f}s ({t_vul / max(t_cpu, 1e-6):.2f}× slower)"


def plot_schirner2023_main(ei_res: Dict[str, object], f5_res: Dict[str, object], ms_res: Dict[str, object]):
    """Render 4-panel reproduction mirroring Schirner, Deco & Ritter (2023)."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 9.0), constrained_layout=True)

    # Panel A: Accuracy % vs PFC/PPC input amplitude (Fig. 5a)
    ax = axes[0, 0]
    a = f5_res["amps"]
    im = ax.imshow(f5_res["acc_amp"], origin="upper", aspect="auto", extent=[a[0], a[-1], a[-1], a[0]], cmap="inferno")
    ax.set_xlabel("Input amplitude PFC / M2 (nA)")
    ax.set_ylabel("Input amplitude PPC / M1 (nA)")
    ax.set_title("A. Correct decisions (%) vs. input amplitude")
    fig.colorbar(im, ax=ax, label="Accuracy (%)")

    # Panel B: Integration time (s) vs PFC/PPC input amplitude (Fig. 5b)
    ax = axes[0, 1]
    im2 = ax.imshow(f5_res["rt_amp"], origin="upper", aspect="auto", extent=[a[0], a[-1], a[-1], a[0]], cmap="magma")
    ax.set_xlabel("Input amplitude PFC / M2 (nA)")
    ax.set_ylabel("Input amplitude PPC / M1 (nA)")
    ax.set_title("B. Integration time (s) vs. input amplitude")
    fig.colorbar(im2, ax=ax, label="RT / integration time (s)")

    # Panel C: (G, lamda) SC-FC correlation with G-dependent J_i(G)
    ax = axes[1, 0]
    g, lam = ei_res["g_vals"], ei_res["lam_vals"]
    im3 = ax.imshow(ei_res["sc_fc_r"].T, origin="lower", aspect="auto", extent=[g[0], g[-1], lam[0], lam[-1]], cmap="viridis")
    ax.set_xlabel("Global coupling G  [$J_i(G)$ updated]")
    ax.set_ylabel("Feedforward inhibition λ")
    ax.set_title(
        f"C. {ei_res['device_used']} SC–FC r "
        f"({_timing_label(ei_res['t_vulkan'], ei_res['t_cpu'])})"
    )
    fig.colorbar(im3, ax=ax, label="SC–FC correlation r")

    # Panel D: Speed-accuracy trade-off with r and p-value
    ax = axes[1, 1]
    sc_plot = ax.scatter(ms_res["sat_rt"], ms_res["sat_acc"], c=ms_res["biases"], cmap="coolwarm", s=85, edgecolor="k", lw=0.6)
    ax.plot(ms_res["sat_rt"], ms_res["sat_acc"], "k--", lw=1.2, alpha=0.65)
    ax.set_xlabel("Decision integration time (s)")
    ax.set_ylabel("Correct decisions (%)")
    ax.set_title(f"D. Speed–accuracy trade-off (r={ms_res['sat_r']:.2f}, p={ms_res['sat_p']:.2e})")
    ax.grid(alpha=0.25)
    fig.colorbar(sc_plot, ax=ax, label="Shared bias (nA)")

    fig.suptitle(
        "Schirner, Deco & Ritter (2023) — TVB Reproduction (Mosaic RWW + 2AFC ExprVm)",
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

    ax_c.plot(t_s, ms_res["ctx_mean_se"], color="#2b83e8", lw=1.8, label="ctx mean $S_e$ (76 nodes)")
    ax_c.set_ylabel("Cortical $S_e$")
    ax_c.set_title(f"Multiscale mosaic coupling — ctx → Competing2AFCExpr (mean FC = {ms_res['ctx_fc_mean']:.3f})")
    ax_c.legend(frameon=False, loc="upper right")
    ax_c.grid(alpha=0.25)

    labels = ("$S_{A1}$ (PPC/M1)", "$S_{B1}$ (PPC/M1)", "$S_{A2}$ (PFC/M2)", "$S_{B2}$ (PFC/M2)")
    styles = (("-", "#d62728"), ("--", "#d62728"), ("-", "#1f77b4"), ("--", "#1f77b4"))
    for k, (lbl, (ls, col)) in enumerate(zip(labels, styles)):
        ax_d.plot(dm_t_s, dm_arr[:, k], ls=ls, color=col, lw=1.8, label=lbl)
    ax_d.set_xlabel("Time (s)")
    ax_d.set_ylabel("NMDA gating $S$")
    ax_d.set_title("Local monitor: sim.local_results['dm'] competing 2AFC traces")
    ax_d.legend(frameon=False, ncol=4, loc="center right", fontsize=8.5)
    ax_d.grid(alpha=0.25)
    return fig


def plot_schirner2023_paired_comparison(f5_res: Dict[str, object], ref_path: pathlib.Path):
    """Pair original Schirner et al. (2023) Fig. 5 with our TVB reproduction via ``compose_paired_figure``."""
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
        repro_title="TVB Reproduction — 400 trials/px, 4 s horizon, M1=PPC / M2=PFC",
        layout="vertical",
        figsize=(10.6, 10.6),
    )
    plt.close(repro_fig)
    return fig

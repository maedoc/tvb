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
"""Lorenzi et al. (2025) cMF-TVB ExprVm model, mosaic builders, and figure helpers.

Reference:
    Lorenzi, R. M., Palesi, F., Casellato, C., Gandini Wheeler-Kingshott, C. A. M.,
    & D'Angelo, E. (2025). Region-specific mean field models enhance simulations of
    local and global brain dynamics. npj Systems Biology and Applications, 11, 66.
    https://doi.org/10.1038/s41540-025-00543-9
"""

from __future__ import annotations

import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from typing import Callable, Dict, List, Sequence, Tuple, TypeVar

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from scipy import signal, stats

from tvb.analyzers.fcd import compute_fc
from tvb.analyzers.spectral import compute_welch_psd
from tvb.basic.neotraits.api import Final, List as TraitList, NArray, Range
from tvb.simulator import integrators, models, monitors
from tvb.simulator.mosaic import NetworkSet, Simulator, Subnetwork, inter, intra
from tvb.simulator.mosaic.coupling import Linear

from .data_utils import load_lorenzi_dataset

DCN_INDICES = np.array([103, 104, 105, 113, 114, 115], dtype=int)
CEREB_INDICES = np.arange(0, 93, dtype=int)
CRBL_CTX_INDICES = np.array(
    [i for i in range(93, 126) if i not in set(DCN_INDICES.tolist())], dtype=int
)
CEREB_DCN_INDICES = np.concatenate([CEREB_INDICES, DCN_INDICES])
LEFT_CRUS_II_POS = 4  # index inside 27-region cerebellar cortex ordering

BANDS = {
    "delta": (0.4, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 12.0),
    "beta": (12.0, 30.0),
    "gamma": (30.0, 100.0),
}
BAND_COLORS = {
    "delta": "#f4b6a6",
    "theta": "#a8d8a8",
    "alpha": "#a7a4cc",
    "beta": "#e9c6df",
    "gamma": "#f7e38c",
}
PAPER_PEAKS_HZ = {
    "delta": 3.0,
    "theta": 6.0,
    "alpha": 11.0,
    "beta": 20.0,
    "gamma": 64.0,
}
PSD_PEAK_THRESHOLD = 0.4
C_CMF = "#e3c51b"
C_TVB = "#6aa1c8"
# Paper Results p. 3: "activated by 4 Hz random activity on mossy fibres" (kHz units).
EXT_MOSSY_KHZ = 4.0e-3
# Intra-cerebellar parallel-fiber coupling gain in kHz units. At 4.0 Hz mossy drive
# (GrC ~ 0.10 Hz, GoC ~ 1.57 Hz, PC std ~ 0.92 Hz), a=10.0 yields positive Left/Right<->Vermis
# FC (+0.156 vs. empirical +0.175), whereas the starved 0.315 Hz drive flipped it to -0.189.
INTRA_CRBL_GAIN = 10.0
# PC -> DCN inhibitory coupling gain on CerebellarMF PC rates (kHz).
# At a=-0.25, median |G*J_N*c_inh|/(W_e*I_o) ~ 0.0045 (weak modulation).
# Scaling 10x to a=-2.5 yields median ratio ~ 0.045 (no DCN saturation; 2.7x higher DCN BOLD std
# and higher DCN FC correlation than -0.25), whereas a=-25.0 suppresses/collapses DCN BOLD.
PC_DCN_GAIN = -2.5
# Verified integration step: dt=0.2 ms matches dt=0.1 ms (crbl_bold_corr=0.9991, dcn_bold_corr=0.9998,
# pop_rel_err=0.0424) while min SC delay 6.202/3.0=2.067 ms retains 10.34 steps (avoid dt=0.5 ms!).
DEFAULT_DT_MS = 0.2
ACTIVITY_BURN_FRAC = 1.0 / 3.0
BOLD_BURN_FRAC = 1.0 / 3.0
# Homologous Left-Right pairs & Left/Right-Vermis pairs inside the 27-region SUIT ordering.
HOMOLOGOUS_LR_PAIRS = [(k, 17 + k) for k in range(10)]
LR_VERMIS_PAIRS = [
    (2, 10), (4, 11), (5, 12), (6, 13), (7, 14), (8, 15), (9, 16),
    (19, 10), (21, 11), (22, 12), (23, 13), (24, 14), (25, 15), (26, 16),
]

_T = TypeVar("_T")
_R = TypeVar("_R")
_WORKER_CTX: Dict[str, object] = {}


def _parallel_map(fn: Callable[[_T], _R], tasks: Sequence[_T], max_workers: int | None = None) -> List[_R]:
    """Run *fn* over *tasks* using a fork pool (fallback to sequential if unavailable)."""
    n_tasks = len(tasks)
    if n_tasks <= 1:
        return [fn(t) for t in tasks]
    n_workers = min(16, os.cpu_count() or 4) if max_workers is None else max(1, int(max_workers))
    n_workers = min(n_workers, n_tasks)
    if n_workers <= 1:
        return [fn(t) for t in tasks]
    try:
        ctx = mp.get_context("fork")
    except ValueError:
        return [fn(t) for t in tasks]
    # Keep single OpenMP thread per forked worker to avoid core oversubscription.
    prev_omp = os.environ.get("OMP_NUM_THREADS")
    prev_blas = os.environ.get("OPENBLAS_NUM_THREADS")
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    try:
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
            return list(ex.map(fn, tasks))
    except (OSError, PermissionError):
        return [fn(t) for t in tasks]
    finally:
        if prev_omp is None:
            os.environ.pop("OMP_NUM_THREADS", None)
        else:
            os.environ["OMP_NUM_THREADS"] = prev_omp
        if prev_blas is None:
            os.environ.pop("OPENBLAS_NUM_THREADS", None)
        else:
            os.environ["OPENBLAS_NUM_THREADS"] = prev_blas


class DecoWongWangDualChannelExpr(models.Model):
    """Deco et al. (2014) E-I Wong-Wang model with separate exc/inh coupling channels.

    Implements Eqs. (22)-(26) of Lorenzi et al. (2025) as a C++ ``ExprVm`` custom
    model so cerebellar Purkinje-cell projections can deliver signed inhibitory
    coupling directly to deep cerebellar nuclei via TVB ``mosaic``.
    """

    a_e = NArray(default=np.array([310.0]), domain=Range(lo=0.0, hi=1000.0))
    b_e = NArray(default=np.array([125.0]), domain=Range(lo=0.0, hi=500.0))
    d_e = NArray(default=np.array([0.16]), domain=Range(lo=0.01, hi=2.0))
    gamma_e = NArray(default=np.array([0.641e-3]), domain=Range(lo=0.0, hi=0.01))
    tau_e = NArray(default=np.array([100.0]), domain=Range(lo=1.0, hi=500.0))
    w_p = NArray(default=np.array([1.4]), domain=Range(lo=0.0, hi=5.0))
    J_N = NArray(default=np.array([0.15]), domain=Range(lo=0.0, hi=2.0))
    W_e = NArray(default=np.array([1.0]), domain=Range(lo=0.0, hi=5.0))
    a_i = NArray(default=np.array([615.0]), domain=Range(lo=0.0, hi=2000.0))
    b_i = NArray(default=np.array([177.0]), domain=Range(lo=0.0, hi=500.0))
    d_i = NArray(default=np.array([0.087]), domain=Range(lo=0.01, hi=2.0))
    gamma_i = NArray(default=np.array([1.0e-3]), domain=Range(lo=0.0, hi=0.01))
    tau_i = NArray(default=np.array([10.0]), domain=Range(lo=1.0, hi=200.0))
    J_i = NArray(default=np.array([1.0]), domain=Range(lo=0.0, hi=10.0))
    W_i = NArray(default=np.array([0.7]), domain=Range(lo=0.0, hi=5.0))
    I_o = NArray(default=np.array([0.382]), domain=Range(lo=0.0, hi=2.0))
    I_ext = NArray(default=np.array([0.0]), domain=Range(lo=-5.0, hi=5.0))
    G = NArray(default=np.array([2.0]), domain=Range(lo=0.0, hi=20.0))
    lam = NArray(default=np.array([0.0]), domain=Range(lo=0.0, hi=1.0))

    state_variable_range = Final(
        default={"S_e": np.array([0.0, 1.0]), "S_i": np.array([0.0, 1.0])}
    )
    state_variable_boundaries = Final(
        default={"S_e": np.array([0.0, 1.0]), "S_i": np.array([0.0, 1.0])}
    )
    variables_of_interest = TraitList(
        of=str, default=("S_e",), choices=("S_e", "S_i")
    )
    state_variables = ("S_e", "S_i")
    _nvar = 2
    cvar = np.array([0, 1], dtype=np.int32)
    coupling_terms = ("c_exc", "c_inh_pc")
    parameter_names = (
        "a_e", "b_e", "d_e", "gamma_e", "tau_e", "w_p", "J_N", "W_e",
        "a_i", "b_i", "d_i", "gamma_i", "tau_i", "J_i", "W_i",
        "I_o", "I_ext", "G", "lam",
    )
    default_compensated_f32 = True

    dfun_intermediates = Final(
        default=(
            ("c_tot", "c_exc + c_inh_pc"),
            ("I_e", "W_e * I_o + w_p * J_N * S_e + G * J_N * c_tot - J_i * S_i + I_ext"),
            ("I_i", "W_i * I_o + J_N * S_e - S_i + lam * G * J_N * c_tot"),
            ("x_e", "a_e * I_e - b_e"),
            ("x_i", "a_i * I_i - b_i"),
            ("r_e", "where(abs(d_e * x_e) < 1e-5, 1.0 / d_e + 0.5 * x_e, x_e / (1.0 - exp(-d_e * x_e)))"),
            ("r_i", "where(abs(d_i * x_i) < 1e-5, 1.0 / d_i + 0.5 * x_i, x_i / (1.0 - exp(-d_i * x_i)))"),
        )
    )
    state_variable_dfuns = Final(
        default={
            "S_e": "-S_e / tau_e + (1.0 - S_e) * gamma_e * r_e",
            "S_i": "-S_i / tau_i + gamma_i * r_i",
        }
    )

    def dfun(self, state_variables, coupling, local_coupling=0.0):
        """NumPy reference RHS matching ``state_variable_dfuns``."""
        S_e, S_i = state_variables[0], state_variables[1]
        c_tot = coupling[0] + coupling[1]
        I_e = (
            self.W_e * self.I_o
            + self.w_p * self.J_N * S_e
            + self.G * self.J_N * c_tot
            - self.J_i * S_i
            + self.I_ext
        )
        I_i = self.W_i * self.I_o + self.J_N * S_e - S_i + self.lam * self.G * self.J_N * c_tot
        x_e = self.a_e * I_e - self.b_e
        x_i = self.a_i * I_i - self.b_i
        r_e = np.where(
            np.abs(self.d_e * x_e) < 1e-5,
            1.0 / self.d_e + 0.5 * x_e,
            x_e / (1.0 - np.exp(-self.d_e * x_e)),
        )
        r_i = np.where(
            np.abs(self.d_i * x_i) < 1e-5,
            1.0 / self.d_i + 0.5 * x_i,
            x_i / (1.0 - np.exp(-self.d_i * x_i)),
        )
        dS_e = -S_e / self.tau_e + (1.0 - S_e) * self.gamma_e * r_e
        dS_i = -S_i / self.tau_i + self.gamma_i * r_i
        return np.array([dS_e, dS_i])


def _normalize_weights(w: np.ndarray) -> np.ndarray:
    w_out = np.array(w, dtype=np.float64, copy=True)
    max_val = np.max(np.abs(w_out))
    return w_out / max_val if max_val > 0 else w_out


def _crbl_initial_state(nnodes: int) -> np.ndarray:
    base = np.array([0.5e-3, 4.0e-3, 15.0e-3, 30.0e-3, 0.0], dtype=np.float32)
    return np.repeat(base[:, None, None], nnodes, axis=1)


def _ww_initial_state(nnodes: int) -> np.ndarray:
    base = np.array([0.05, 0.05], dtype=np.float32)
    return np.repeat(base[:, None, None], nnodes, axis=1)


def _build_crbl_model(ext_mossy_khz: float = EXT_MOSSY_KHZ) -> models.CerebellarMF:
    return models.CerebellarMF(
        external_input_ex_ex=np.array([ext_mossy_khz]),
        external_input_in_ex=np.array([ext_mossy_khz]),
        use_legacy_goc_e_e=np.array([False]),
        variables_of_interest=("GrC", "GoC", "MLI", "PC"),
    )


def _crbl_scheme(dt: float = DEFAULT_DT_MS, sigma_ou: float = 0.02, seed: int = 42) -> integrators.HeunStochastic:
    # CerebellarMF multiplies the OU state internally by weight_noise (4e-3).
    # sigma_ou=0.02 yields stationary std ~0.102 Hz (~2.6% of 4.0 Hz mossy drive; ~32% of 0.315 Hz).
    nsig = np.array([0.0, 0.0, 0.0, 0.0, 0.5 * (sigma_ou ** 2)])[:, None, None]
    return integrators.HeunStochastic(
        dt=dt,
        noise=integrators.noise.Additive(
            nsig=nsig, noise_seed=seed, random_stream=np.random.RandomState(seed)
        ),
    )


def _ww_scheme(dt: float = DEFAULT_DT_MS, sigma: float = 0.001, seed: int = 42) -> integrators.HeunStochastic:
    nsig = np.array([0.5 * (sigma ** 2)])
    return integrators.HeunStochastic(
        dt=dt,
        noise=integrators.noise.Additive(
            nsig=nsig, noise_seed=seed, random_stream=np.random.RandomState(seed)
        ),
    )


def _make_bold_matrix(emp_bold: np.ndarray, idx: np.ndarray) -> np.ndarray:
    sub = emp_bold[:, idx]
    return compute_fc(sub, method="pearson", diag=0.0)


def _gmm(x: np.ndarray) -> np.ndarray:
    """Global min-max normalize array to [0, 1] (kept for backward compatibility)."""
    lo, hi = float(np.min(x)), float(np.max(x))
    return (x - lo) / (hi - lo + 1e-12)


def _rmm(x: np.ndarray) -> np.ndarray:
    """Per-region min-max normalize (T, N) BOLD array to [0, 1]."""
    lo = np.min(x, axis=0, keepdims=True)
    hi = np.max(x, axis=0, keepdims=True)
    return (x - lo) / (hi - lo + 1e-12)


def _zscore_cols(x: np.ndarray) -> np.ndarray:
    """Per-region demean + unit-std z-score (T, N) BOLD array (removes scanner DC offset)."""
    mu = np.mean(x, axis=0, keepdims=True)
    sd = np.std(x, axis=0, keepdims=True)
    return (x - mu) / np.where(sd > 1e-12, sd, 1.0)


def _fc_upper_corr(fc_a: np.ndarray, fc_b: np.ndarray) -> float:
    """Pearson correlation between upper triangles of two FC matrices."""
    iu = np.triu_indices(fc_a.shape[0], k=1)
    a, b = fc_a[iu], fc_b[iu]
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    r = float(np.corrcoef(a, b)[0, 1])
    return 0.0 if not np.isfinite(r) else r


def _bold_timepoint_mae(emp_scaled: np.ndarray, sim_scaled: np.ndarray) -> np.ndarray:
    """Regional time-point-wise BOLD MAE on scale-matched (z-scored or normalized) series."""
    return np.mean(np.abs(emp_scaled - sim_scaled), axis=0)


def _sim_bold_to_fc(bold_ts: np.ndarray, discard_frac: float = BOLD_BURN_FRAC) -> np.ndarray:
    t_cut = int(len(bold_ts) * discard_frac)
    data = bold_ts[t_cut:]
    return compute_fc(data, method="pearson", diag=0.0)


def pc_dcn_pathway_strength(
    dataset: Dict[str, object],
    pc_mean_khz: float,
    G: float = 2.0,
    J_N: float = 0.15,
    pc_a: float = PC_DCN_GAIN,
    W_e: float = 1.0,
    I_o: float = 0.382,
) -> Dict[str, float]:
    """Compute incoming DCN row-sum inhibitory strength |G*J_N*c_inh_pc| / (W_e*I_o)."""
    ratios: List[np.ndarray] = []
    subjects: Dict[str, Dict[str, np.ndarray]] = dataset["subjects"]
    for sid in dataset["subject_ids"]:
        w_c2d = subjects[sid]["weights_126"][np.ix_(DCN_INDICES, CRBL_CTX_INDICES)]
        c_inh = np.abs(pc_a * (w_c2d @ np.full(len(CRBL_CTX_INDICES), pc_mean_khz)))
        ratios.append((G * J_N * c_inh) / (W_e * I_o))
    arr = np.concatenate(ratios)
    return {
        "min": float(arr.min()),
        "median": float(np.median(arr)),
        "max": float(arr.max()),
        "we_io": float(W_e * I_o),
        "pc_a": float(pc_a),
    }


def cerebellar_fc_stripes(fc: np.ndarray) -> Dict[str, float]:
    """Summarize mean off-diagonal, homologous L-R, and L/R-Vermis cerebellar FC."""
    iu = np.triu_indices(fc.shape[0], k=1)
    off = fc[iu]
    return {
        "mean_off": float(np.mean(off)),
        "frac_neg": float(np.mean(off < 0.0)),
        "min": float(np.min(off)),
        "max": float(np.max(off)),
        "hom_lr": float(np.mean([fc[i, j] for i, j in HOMOLOGOUS_LR_PAIRS])),
        "lr_vermis": float(np.mean([fc[i, j] for i, j in LR_VERMIS_PAIRS])),
    }


def build_open_loop_mosaic(
    weights_27: np.ndarray,
    lengths_27: np.ndarray,
    model_name: str = "crbl_mf",
    dt: float = DEFAULT_DT_MS,
    tavg_period: float = 4.0,
    seed: int = 42,
    ext_mossy_khz: float = EXT_MOSSY_KHZ,
    intra_crbl_gain: float = INTRA_CRBL_GAIN,
) -> Tuple[NetworkSet, List[np.ndarray]]:
    """Build 27-node open-loop cerebellar mosaic for CRBL MF, WW, WC, or GO."""
    mons = [monitors.TemporalAverage(period=tavg_period), monitors.Bold(period=720.0)]
    if model_name == "crbl_mf":
        model = _build_crbl_model(ext_mossy_khz=ext_mossy_khz)
        sn = Subnetwork(name="crbl", model=model, scheme=_crbl_scheme(dt=dt, seed=seed), nnodes=27, monitors=mons)
        # Integer target channel 1 = CerebellarMF "parallel" coupling term (state index 0 = GrC)
        sn.projections = [
            intra(sn, 0, 1, weights=weights_27, lengths=lengths_27, cv=3.0, coupling=Linear(a=intra_crbl_gain))
        ]
        return NetworkSet(subnets=[sn]).configure(), [_crbl_initial_state(27)]

    model_map = {
        "ww": (models.ReducedWongWang(w=np.array([0.9]), I_o=np.array([0.33])), "S", "S", 0.25),
        "wc": (models.WilsonCowan(), "E", "E", 0.15),
        "go": (models.Generic2dOscillator(a=np.array([-0.5])), "V", "V", 0.05),
    }
    model, src_cvar, tgt_cvar, gain = model_map[model_name]
    sn = Subnetwork(name="crbl", model=model, scheme=_ww_scheme(dt=dt, seed=seed), nnodes=27, monitors=mons)
    sn.projections = [
        intra(sn, src_cvar, tgt_cvar, weights=weights_27, lengths=lengths_27, cv=3.0, coupling=Linear(a=gain))
    ]
    ic_val = 0.05 if model_name == "ww" else 0.0
    ic = np.full((model._nvar, 27, 1), ic_val, dtype=np.float32)
    return NetworkSet(subnets=[sn]).configure(), [ic]


def build_closed_loop_cmf_mosaic(
    weights_126: np.ndarray,
    lengths_126: np.ndarray,
    dt: float = DEFAULT_DT_MS,
    tavg_period: float = 4.0,
    seed: int = 100,
    ext_mossy_khz: float = EXT_MOSSY_KHZ,
    intra_crbl_gain: float = INTRA_CRBL_GAIN,
    pc_dcn_gain: float = PC_DCN_GAIN,
) -> Tuple[NetworkSet, List[np.ndarray]]:
    """Build 126-node closed-loop cMF-TVB mosaic (27 CerebellarMF + 99 WW/DCN)."""
    crbl_idx = CRBL_CTX_INDICES
    cdcn_idx = CEREB_DCN_INDICES
    mons_crbl = [monitors.TemporalAverage(period=tavg_period), monitors.Bold(period=720.0)]
    mons_cdcn = [monitors.TemporalAverage(period=tavg_period), monitors.Bold(period=720.0)]

    # 4.0e-3 kHz = 4.0 Hz baseline mossy-fiber input (Lorenzi et al. 2025, Results p. 3).
    crbl = Subnetwork(
        name="crbl_ctx",
        model=_build_crbl_model(ext_mossy_khz=ext_mossy_khz),
        scheme=_crbl_scheme(dt=dt, seed=seed),
        nnodes=len(crbl_idx),
        node_indices=crbl_idx,
        monitors=mons_crbl,
    )
    cereb_dcn = Subnetwork(
        name="cereb_dcn",
        model=DecoWongWangDualChannelExpr(G=np.array([2.0])),
        scheme=_ww_scheme(dt=dt, seed=seed + 1000),
        nnodes=len(cdcn_idx),
        node_indices=cdcn_idx,
        monitors=mons_cdcn,
    )

    w_cc = weights_126[np.ix_(crbl_idx, crbl_idx)]
    l_cc = lengths_126[np.ix_(crbl_idx, crbl_idx)]
    w_dd = weights_126[np.ix_(cdcn_idx, cdcn_idx)]
    l_dd = lengths_126[np.ix_(cdcn_idx, cdcn_idx)]
    w_d2c = weights_126[np.ix_(crbl_idx, cdcn_idx)]
    l_d2c = lengths_126[np.ix_(crbl_idx, cdcn_idx)]
    w_c2d = weights_126[np.ix_(cdcn_idx, crbl_idx)]
    l_c2d = lengths_126[np.ix_(cdcn_idx, crbl_idx)]

    # Verified integer indices because TVB resolve_target_cvar matches state_variables[cvar]:
    #   CerebellarMF:      0="mossy",  1="parallel"; source state 0=GrC, 3=PC
    #   DecoWongWangDual:  0="c_exc",  1="c_inh_pc"; source state 0=S_e
    crbl.projections = [
        intra(crbl, 0, 1, weights=w_cc, lengths=l_cc, cv=3.0, coupling=Linear(a=intra_crbl_gain))
    ]
    # Effective excitatory gain: G_eff = G * a = 2.0 * 0.25 = 0.50
    cereb_dcn.projections = [
        intra(cereb_dcn, 0, 0, weights=w_dd, lengths=l_dd, cv=3.0, coupling=Linear(a=0.25))
    ]
    p_d2c = inter(
        cereb_dcn, crbl, 0, 0, weights=w_d2c, lengths=l_d2c, cv=3.0, coupling=Linear(a=0.02)
    )
    # Purkinje-cell outputs (state index 3, kHz) inhibit DCN via channel 1 ("c_inh_pc").
    p_c2d = inter(
        crbl, cereb_dcn, 3, 1, weights=w_c2d, lengths=l_c2d, cv=3.0, coupling=Linear(a=pc_dcn_gain)
    )
    ns = NetworkSet(subnets=[crbl, cereb_dcn], projections=[p_d2c, p_c2d]).configure()
    return ns, [_crbl_initial_state(len(crbl_idx)), _ww_initial_state(len(cdcn_idx))]


def build_homogeneous_tvb_mosaic(
    weights_126: np.ndarray,
    lengths_126: np.ndarray,
    dt: float = DEFAULT_DT_MS,
    seed: int = 200,
) -> Tuple[NetworkSet, List[np.ndarray]]:
    """Build 126-node homogeneous Wong-Wang TVB control mosaic."""
    mons = [monitors.Bold(period=720.0)]
    wb = Subnetwork(
        name="whole_brain",
        model=DecoWongWangDualChannelExpr(G=np.array([2.0])),
        scheme=_ww_scheme(dt=dt, seed=seed),
        nnodes=126,
        node_indices=np.arange(126),
        monitors=mons,
    )
    # Effective excitatory gain: G_eff = G * a = 2.0 * 0.25 = 0.50
    wb.projections = [
        intra(wb, 0, 0, weights=weights_126, lengths=lengths_126, cv=3.0, coupling=Linear(a=0.25))
    ]
    return NetworkSet(subnets=[wb]).configure(), [_ww_initial_state(126)]


def _open_loop_worker(task: Tuple[int, str]) -> Dict[str, object]:
    idx, mname = task
    ctx = _WORKER_CTX
    sid = ctx["sids"][idx]  # type: ignore[index]
    sub = ctx["subjects"][sid]  # type: ignore[index]
    sim_len_ms = float(ctx["sim_len_ms"])  # type: ignore[arg-type]
    dt = float(ctx["dt"])  # type: ignore[arg-type]
    ext_mossy_khz = float(ctx["ext_mossy_khz"])  # type: ignore[arg-type]
    intra_crbl_gain = float(ctx["intra_crbl_gain"])  # type: ignore[arg-type]

    emp_fc = _make_bold_matrix(sub["emp_bold"], CRBL_CTX_INDICES)
    ns, ics = build_open_loop_mosaic(
        sub["weights_27"],
        sub["lengths_27"],
        model_name=mname,
        dt=dt,
        seed=42 + idx,
        ext_mossy_khz=ext_mossy_khz,
        intra_crbl_gain=intra_crbl_gain,
    )
    sim = Simulator(nets=ns, simulation_length=sim_len_ms, backend="cpp").configure()
    sim.run(initial_conditions=ics)
    t_tavg, y_tavg = sim.local_results["crbl"][0]
    _, y_bold = sim.local_results["crbl"][1]
    b_arr = y_bold[:, 0, :, 0]
    b_cut = int(b_arr.shape[0] * BOLD_BURN_FRAC)
    n_pts = b_arr.shape[0] - b_cut
    emp_seg = sub["emp_bold"][b_cut : b_cut + n_pts, CRBL_CTX_INDICES]
    sim_seg = b_arr[b_cut:]
    sim_fc = _sim_bold_to_fc(b_arr)

    out: Dict[str, object] = {
        "idx": idx,
        "mname": mname,
        "backend": sim.backend,
        "emp_fc": emp_fc,
        "sim_fc": sim_fc,
        "fc_corr": _fc_upper_corr(emp_fc, sim_fc),
        "mae_z": _bold_timepoint_mae(_zscore_cols(emp_seg), _zscore_cols(sim_seg)),
        "mae_norm": _bold_timepoint_mae(_rmm(emp_seg), _rmm(sim_seg)),
    }
    if mname == "crbl_mf" and idx == 0:
        t_burn = int(len(t_tavg) * ACTIVITY_BURN_FRAC)
        out["example_t_s"] = t_tavg[t_burn:] / 1000.0
        out["example_rates_hz"] = y_tavg[t_burn:, :, LEFT_CRUS_II_POS, 0] * 1000.0
        out["example_pop_means_hz"] = {
            p: float(np.mean(y_tavg[t_burn:, pi, :, 0]) * 1000.0)
            for pi, p in enumerate(("GrC", "GoC", "MLI", "PC"))
        }
    return out


def run_open_loop_study(
    dataset: Dict[str, object],
    sim_len_ms: float = 57600.0,
    dt: float = DEFAULT_DT_MS,
    ext_mossy_khz: float = EXT_MOSSY_KHZ,
    intra_crbl_gain: float = INTRA_CRBL_GAIN,
    max_workers: int | None = None,
) -> Dict[str, object]:
    """Run 27-node open-loop comparison (CRBL MF vs WW, WC, GO) in parallel across subjects."""
    sids: List[str] = dataset["subject_ids"]
    subjects: Dict[str, Dict[str, np.ndarray]] = dataset["subjects"]
    models_list = ("crbl_mf", "ww", "wc", "go")
    tasks = [(idx, mname) for idx in range(len(sids)) for mname in models_list]

    _WORKER_CTX.clear()
    _WORKER_CTX.update({
        "sids": sids,
        "subjects": subjects,
        "sim_len_ms": sim_len_ms,
        "dt": dt,
        "ext_mossy_khz": ext_mossy_khz,
        "intra_crbl_gain": intra_crbl_gain,
    })
    try:
        rows = _parallel_map(_open_loop_worker, tasks, max_workers=max_workers)
    finally:
        _WORKER_CTX.clear()

    mae_z: Dict[str, List[np.ndarray]] = {m: [] for m in models_list}
    mae_norm: Dict[str, List[np.ndarray]] = {m: [] for m in models_list}
    fc_corr: Dict[str, List[float]] = {m: [] for m in models_list}
    sim_fcs: Dict[str, List[np.ndarray]] = {m: [] for m in models_list}
    emp_fcs: Dict[int, np.ndarray] = {}
    example_rates = None
    example_t = None
    open_pop_means_hz: Dict[str, float] = {}
    backend_used = None

    for r in sorted(rows, key=lambda d: (d["idx"], models_list.index(d["mname"]))):  # type: ignore[arg-type,index]
        m = str(r["mname"])
        backend_used = r["backend"]
        emp_fcs[int(r["idx"])] = r["emp_fc"]  # type: ignore[arg-type,assignment]
        sim_fcs[m].append(r["sim_fc"])  # type: ignore[arg-type]
        fc_corr[m].append(float(r["fc_corr"]))  # type: ignore[arg-type]
        mae_z[m].append(r["mae_z"])  # type: ignore[arg-type]
        mae_norm[m].append(r["mae_norm"])  # type: ignore[arg-type]
        if "example_t_s" in r:
            example_t = r["example_t_s"]
            example_rates = r["example_rates_hz"]
            open_pop_means_hz = r["example_pop_means_hz"]  # type: ignore[assignment]

    return {
        "backend": backend_used,
        "dt_ms": dt,
        "ext_mossy_khz": ext_mossy_khz,
        "subject_ids": sids,
        "labels_27": subjects[sids[0]]["labels_27"],
        "mae_regional": {m: np.array(v) for m, v in mae_z.items()},
        "mae_norm": {m: np.array(v) for m, v in mae_norm.items()},
        "fc_corr": {m: np.array(v) for m, v in fc_corr.items()},
        "sim_fc_mean": {m: np.mean(v, axis=0) for m, v in sim_fcs.items()},
        "emp_fc_mean": np.mean([emp_fcs[i] for i in range(len(sids))], axis=0),
        "example_t_s": example_t,
        "example_rates_hz": example_rates,
        "example_pop_means_hz": open_pop_means_hz,
    }


def _bold_coherence_matrix(
    ts: np.ndarray,
    fs: float = 1.0 / 0.72,
    nperseg: int | None = None,
) -> Tuple[np.ndarray, int]:
    """Vectorized rFFT Welch magnitude-squared coherence matching ``scipy.signal.coherence``."""
    t_len, n = ts.shape
    # Require >= 3 segments (nperseg <= len(ts) // 3) so coherence is never identically 1.0.
    default_nper = max(4, min(128, t_len // 3))
    nper = int(default_nper if nperseg is None else min(nperseg, t_len))
    step = max(1, nper - nper // 2)
    n_seg = 1 + (t_len - nper) // step
    idx = np.arange(nper)[None, :] + (np.arange(n_seg) * step)[:, None]
    win = signal.windows.hann(nper, sym=False)
    segs = ts[idx, :]
    segs = segs - segs.mean(axis=1, keepdims=True)
    segs = segs * win[None, :, None]
    X = np.fft.rfft(segs, axis=1)  # (n_seg, n_freq, n)
    pxx = np.mean(np.abs(X) ** 2, axis=0)  # (n_freq, n)
    pxy = np.einsum("sfi,sfj->fij", X, np.conj(X)) / float(n_seg)
    denom = pxx[:, :, None] * pxx[:, None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        cxy = (np.abs(pxy) ** 2) / denom
        coh = np.nanmean(cxy, axis=0)
    coh = np.where(np.isfinite(coh), np.clip(coh, 0.0, 1.0), 0.0)
    np.fill_diagonal(coh, 1.0)
    return coh, nper


def _coherence_metrics(emp_coh: np.ndarray, sim_coh: np.ndarray) -> Dict[str, float]:
    n = emp_coh.shape[0]
    iu = np.triu_indices(n, k=1)
    a, b = emp_coh[iu], sim_coh[iu]
    mae = float(np.mean(np.abs(a - b)))
    frob = float(np.linalg.norm(emp_coh - sim_coh, ord="fro"))
    cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    pcc = float(stats.pearsonr(a, b).statistic) if np.std(a) > 0 and np.std(b) > 0 else 0.0
    scc = float(stats.spearmanr(a, b).statistic) if np.std(a) > 0 and np.std(b) > 0 else 0.0
    p = np.clip(a, 1e-6, None); p /= p.sum()
    q = np.clip(b, 1e-6, None); q /= q.sum()
    kl = float(np.sum(p * np.log(p / q)))
    return {"MAE": mae, "Frobenius": frob, "Cosine": cos, "KL": kl, "PCC": pcc, "SCC": scc}


def _extract_closed_loop_fcs(sim: Simulator) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    _, b_crbl = sim.local_results["crbl_ctx"][1]
    _, b_cdcn = sim.local_results["cereb_dcn"][1]
    wb_bold = np.zeros((b_crbl.shape[0], 126), dtype=np.float64)
    wb_bold[:, CRBL_CTX_INDICES] = b_crbl[:, 0, :, 0]
    wb_bold[:, CEREB_DCN_INDICES] = b_cdcn[:, 0, :, 0]
    fc_wb = _sim_bold_to_fc(wb_bold)
    fc_crbl = fc_wb[np.ix_(CRBL_CTX_INDICES, CRBL_CTX_INDICES)]
    fc_dcn = fc_wb[np.ix_(DCN_INDICES, DCN_INDICES)]
    return fc_crbl, fc_dcn, fc_wb, b_crbl[:, 0, :, 0]


def _closed_loop_worker(task: Tuple[int, str]) -> Dict[str, object]:
    idx, kind = task
    ctx = _WORKER_CTX
    sid = ctx["sids"][idx]  # type: ignore[index]
    sub = ctx["subjects"][sid]  # type: ignore[index]
    sim_len_ms = float(ctx["sim_len_ms"])  # type: ignore[arg-type]
    dt = float(ctx["dt"])  # type: ignore[arg-type]
    ext_mossy_khz = float(ctx["ext_mossy_khz"])  # type: ignore[arg-type]
    intra_crbl_gain = float(ctx["intra_crbl_gain"])  # type: ignore[arg-type]
    pc_dcn_gain = float(ctx["pc_dcn_gain"])  # type: ignore[arg-type]

    if kind == "cmf":
        ns_c, ics_c = build_closed_loop_cmf_mosaic(
            sub["weights_126"],
            sub["lengths_126"],
            dt=dt,
            seed=100 + idx,
            ext_mossy_khz=ext_mossy_khz,
            intra_crbl_gain=intra_crbl_gain,
            pc_dcn_gain=pc_dcn_gain,
        )
        sim_c = Simulator(nets=ns_c, simulation_length=sim_len_ms, backend="cpp").configure()
        sim_c.run(initial_conditions=ics_c)
        t_c, y_c = sim_c.local_results["crbl_ctx"][0]
        _, b_crbl = sim_c.local_results["crbl_ctx"][1]
        _, b_cdcn = sim_c.local_results["cereb_dcn"][1]
        b_crbl_arr = b_crbl[:, 0, :, 0]
        b_cdcn_arr = b_cdcn[:, 0, :, 0]
        t_cut = int(len(t_c) * ACTIVITY_BURN_FRAC)
        out: Dict[str, object] = {
            "idx": idx,
            "kind": kind,
            "backend": sim_c.backend,
            "b_crbl": b_crbl_arr,
            "b_cdcn": b_cdcn_arr,
            "rates_250hz": y_c[t_cut:, :, :, 0] * 1000.0,
        }
        if idx == 0:
            out["example_t_s"] = t_c[t_cut:] / 1000.0
            out["example_rates_hz"] = y_c[t_cut:, :, LEFT_CRUS_II_POS, 0] * 1000.0
        return out

    ns_t, ics_t = build_homogeneous_tvb_mosaic(
        sub["weights_126"], sub["lengths_126"], dt=dt, seed=200 + idx
    )
    sim_t = Simulator(nets=ns_t, simulation_length=sim_len_ms, backend="cpp").configure()
    sim_t.run(initial_conditions=ics_t)
    _, b_wb_t = sim_t.local_results["whole_brain"][0]
    return {
        "idx": idx,
        "kind": kind,
        "backend": sim_t.backend,
        "b_wb": b_wb_t[:, 0, :, 0],
    }


def run_closed_loop_study(
    dataset: Dict[str, object],
    sim_len_ms: float = 57600.0,
    dt: float = DEFAULT_DT_MS,
    ext_mossy_khz: float = EXT_MOSSY_KHZ,
    intra_crbl_gain: float = INTRA_CRBL_GAIN,
    pc_dcn_gain: float = PC_DCN_GAIN,
    max_workers: int | None = None,
) -> Dict[str, object]:
    """Run 126-node closed-loop cMF-TVB vs homogeneous TVB in parallel across subjects."""
    sids: List[str] = dataset["subject_ids"]
    subjects: Dict[str, Dict[str, np.ndarray]] = dataset["subjects"]
    tasks = [(idx, kind) for idx in range(len(sids)) for kind in ("cmf", "tvb")]

    _WORKER_CTX.clear()
    _WORKER_CTX.update({
        "sids": sids,
        "subjects": subjects,
        "sim_len_ms": sim_len_ms,
        "dt": dt,
        "ext_mossy_khz": ext_mossy_khz,
        "intra_crbl_gain": intra_crbl_gain,
        "pc_dcn_gain": pc_dcn_gain,
    })
    try:
        raw_rows = _parallel_map(_closed_loop_worker, tasks, max_workers=max_workers)
    finally:
        _WORKER_CTX.clear()

    cmf_by_idx = {int(r["idx"]): r for r in raw_rows if r["kind"] == "cmf"}
    tvb_by_idx = {int(r["idx"]): r for r in raw_rows if r["kind"] == "tvb"}

    res_z = {k: [] for k in ("crbl_cmf", "crbl_tvb", "dcn_cmf", "dcn_tvb", "wb_cmf", "wb_tvb")}
    res_norm = {k: [] for k in ("crbl_cmf", "crbl_tvb", "dcn_cmf", "dcn_tvb", "wb_cmf", "wb_tvb")}
    fc_corr = {k: [] for k in ("crbl_cmf", "crbl_tvb", "dcn_cmf", "dcn_tvb", "wb_cmf", "wb_tvb")}
    fc_crbl_cmf, fc_crbl_tvb, emp_fc_crbl_list = [], [], []
    coh_cmf, coh_tvb = [], []
    emp_coh_means, emp_full_coh_means, cmf_coh_means, tvb_coh_means = [], [], [], []
    coh_nperseg = 0
    sim_n_trs = 0
    emp_n_windows = 0
    rates_250hz = []
    example_t, example_rates = None, None
    backend_used = None

    for idx, sid in enumerate(sids):
        sub = subjects[sid]
        rc = cmf_by_idx[idx]
        rt = tvb_by_idx[idx]
        backend_used = rc["backend"]

        emp_wb = _make_bold_matrix(sub["emp_bold"], np.arange(126))
        emp_crbl = emp_wb[np.ix_(CRBL_CTX_INDICES, CRBL_CTX_INDICES)]
        emp_dcn = emp_wb[np.ix_(DCN_INDICES, DCN_INDICES)]
        emp_fc_crbl_list.append(emp_crbl)

        b_crbl_c = rc["b_crbl"]  # type: ignore[assignment]
        b_cdcn_c = rc["b_cdcn"]  # type: ignore[assignment]
        b_wb_arr = rt["b_wb"]  # type: ignore[assignment]
        rates_250hz.append(rc["rates_250hz"])
        if idx == 0:
            example_t = rc["example_t_s"]
            example_rates = rc["example_rates_hz"]

        wb_c_full = np.zeros((b_crbl_c.shape[0], 126), dtype=np.float64)
        wb_c_full[:, CRBL_CTX_INDICES] = b_crbl_c
        wb_c_full[:, CEREB_DCN_INDICES] = b_cdcn_c

        fc_wb_c = _sim_bold_to_fc(wb_c_full)
        fc_crbl_c = fc_wb_c[np.ix_(CRBL_CTX_INDICES, CRBL_CTX_INDICES)]
        fc_dcn_c = fc_wb_c[np.ix_(DCN_INDICES, DCN_INDICES)]

        fc_wb_t = _sim_bold_to_fc(b_wb_arr)
        fc_crbl_t = fc_wb_t[np.ix_(CRBL_CTX_INDICES, CRBL_CTX_INDICES)]
        fc_dcn_t = fc_wb_t[np.ix_(DCN_INDICES, DCN_INDICES)]

        b_cut = int(b_crbl_c.shape[0] * BOLD_BURN_FRAC)
        n_pts = b_crbl_c.shape[0] - b_cut
        emp_seg = sub["emp_bold"][b_cut : b_cut + n_pts]
        sim_c_seg = wb_c_full[b_cut:]
        sim_t_seg = b_wb_arr[b_cut:]

        emp_z, sim_c_z, sim_t_z = _zscore_cols(emp_seg), _zscore_cols(sim_c_seg), _zscore_cols(sim_t_seg)
        res_z["crbl_cmf"].append(_bold_timepoint_mae(emp_z[:, CRBL_CTX_INDICES], sim_c_z[:, CRBL_CTX_INDICES]))
        res_z["crbl_tvb"].append(_bold_timepoint_mae(emp_z[:, CRBL_CTX_INDICES], sim_t_z[:, CRBL_CTX_INDICES]))
        res_z["dcn_cmf"].append(_bold_timepoint_mae(emp_z[:, DCN_INDICES], sim_c_z[:, DCN_INDICES]))
        res_z["dcn_tvb"].append(_bold_timepoint_mae(emp_z[:, DCN_INDICES], sim_t_z[:, DCN_INDICES]))
        res_z["wb_cmf"].append(_bold_timepoint_mae(emp_z, sim_c_z))
        res_z["wb_tvb"].append(_bold_timepoint_mae(emp_z, sim_t_z))

        emp_n, sim_c_n, sim_t_n = _rmm(emp_seg), _rmm(sim_c_seg), _rmm(sim_t_seg)
        res_norm["crbl_cmf"].append(_bold_timepoint_mae(emp_n[:, CRBL_CTX_INDICES], sim_c_n[:, CRBL_CTX_INDICES]))
        res_norm["crbl_tvb"].append(_bold_timepoint_mae(emp_n[:, CRBL_CTX_INDICES], sim_t_n[:, CRBL_CTX_INDICES]))
        res_norm["dcn_cmf"].append(_bold_timepoint_mae(emp_n[:, DCN_INDICES], sim_c_n[:, DCN_INDICES]))
        res_norm["dcn_tvb"].append(_bold_timepoint_mae(emp_n[:, DCN_INDICES], sim_t_n[:, DCN_INDICES]))
        res_norm["wb_cmf"].append(_bold_timepoint_mae(emp_n, sim_c_n))
        res_norm["wb_tvb"].append(_bold_timepoint_mae(emp_n, sim_t_n))

        fc_corr["crbl_cmf"].append(_fc_upper_corr(emp_crbl, fc_crbl_c))
        fc_corr["crbl_tvb"].append(_fc_upper_corr(emp_crbl, fc_crbl_t))
        fc_corr["dcn_cmf"].append(_fc_upper_corr(emp_dcn, fc_dcn_c))
        fc_corr["dcn_tvb"].append(_fc_upper_corr(emp_dcn, fc_dcn_t))
        fc_corr["wb_cmf"].append(_fc_upper_corr(emp_wb, fc_wb_c))
        fc_corr["wb_tvb"].append(_fc_upper_corr(emp_wb, fc_wb_t))
        fc_crbl_cmf.append(fc_crbl_c)
        fc_crbl_tvb.append(fc_crbl_t)

        # Match both nperseg and series length (via averaged non-overlapping sim_n_trs-TR empirical windows)
        # so empirical and simulated Welch MSC share the same finite-DOF null bias.
        sim_n_trs = int(n_pts)
        coh_nperseg = max(4, min(128, sim_n_trs // 3))
        emp_ts = sub["emp_bold"][:, CRBL_CTX_INDICES]
        emp_full_coh, _ = _bold_coherence_matrix(emp_ts, nperseg=coh_nperseg)
        n_win = emp_ts.shape[0] // sim_n_trs
        emp_n_windows = int(max(1, n_win))
        if n_win >= 1:
            emp_coh = np.mean(
                [
                    _bold_coherence_matrix(emp_ts[w * sim_n_trs : (w + 1) * sim_n_trs], nperseg=coh_nperseg)[0]
                    for w in range(n_win)
                ],
                axis=0,
            )
        else:
            emp_coh = emp_full_coh
        cmf_coh_m, _ = _bold_coherence_matrix(b_crbl_c[b_cut:], nperseg=coh_nperseg)
        tvb_coh_m, _ = _bold_coherence_matrix(b_wb_arr[b_cut:, CRBL_CTX_INDICES], nperseg=coh_nperseg)
        iu = np.triu_indices(emp_coh.shape[0], k=1)
        emp_coh_means.append(float(np.mean(emp_coh[iu])))
        emp_full_coh_means.append(float(np.mean(emp_full_coh[iu])))
        cmf_coh_means.append(float(np.mean(cmf_coh_m[iu])))
        tvb_coh_means.append(float(np.mean(tvb_coh_m[iu])))
        coh_cmf.append(_coherence_metrics(emp_coh, cmf_coh_m))
        coh_tvb.append(_coherence_metrics(emp_coh, tvb_coh_m))

    rates_arr = np.array(rates_250hz)  # (subj, time, 4, 27)
    pop_means_hz = {
        p: float(np.mean(rates_arr[:, :, pi, :]))
        for pi, p in enumerate(("GrC", "GoC", "MLI", "PC"))
    }
    pop_stds_hz = {
        p: float(np.std(rates_arr[:, :, pi, :]))
        for pi, p in enumerate(("GrC", "GoC", "MLI", "PC"))
    }
    emp_fc_mean = np.mean(emp_fc_crbl_list, axis=0)
    cmf_fc_mean = np.mean(fc_crbl_cmf, axis=0)
    tvb_fc_mean = np.mean(fc_crbl_tvb, axis=0)
    return {
        "backend": backend_used,
        "dt_ms": dt,
        "ext_mossy_khz": ext_mossy_khz,
        "pc_dcn_gain": pc_dcn_gain,
        "subject_ids": sids,
        "labels_27": subjects[sids[0]]["labels_27"],
        "weights_33": subjects[sids[0]]["weights_126"][np.ix_(np.arange(93, 126), np.arange(93, 126))],
        "labels_33": subjects[sids[0]]["labels_126"][93:126],
        "mae": {k: np.array(v) for k, v in res_z.items()},
        "mae_norm": {k: np.array(v) for k, v in res_norm.items()},
        "fc_corr": {k: np.array(v) for k, v in fc_corr.items()},
        "emp_fc_crbl_mean": emp_fc_mean,
        "cmf_fc_crbl_mean": cmf_fc_mean,
        "tvb_fc_crbl_mean": tvb_fc_mean,
        "fc_stripes": {
            "emp": cerebellar_fc_stripes(emp_fc_mean),
            "cmf": cerebellar_fc_stripes(cmf_fc_mean),
            "tvb": cerebellar_fc_stripes(tvb_fc_mean),
        },
        "rates_250hz": rates_arr,
        "pop_means_hz": pop_means_hz,
        "pop_stds_hz": pop_stds_hz,
        "example_t_s": example_t,
        "example_rates_hz": example_rates,
        "coherence_cmf": coh_cmf,
        "coherence_tvb": coh_tvb,
        "coherence_meta": {
            "nperseg": int(coh_nperseg),
            "sim_n_trs": int(sim_n_trs),
            "emp_n_windows": int(emp_n_windows),
            "emp_mean": float(np.mean(emp_coh_means)),
            "emp_full_mean": float(np.mean(emp_full_coh_means)),
            "cmf_mean": float(np.mean(cmf_coh_means)),
            "tvb_mean": float(np.mean(tvb_coh_means)),
        },
    }


def _draw_cerebellar_lobule_map(
    ax: plt.Axes,
    values: np.ndarray,
    labels: Sequence[str],
    title: str,
    vmin: float | None = None,
    vmax: float | None = None,
):
    """Render 27-region SUIT cerebellar cortex MAE as Left / Vermis / Right flat grid."""
    grid = np.full((10, 3), np.nan)
    row_names = ["I–IV", "V", "VI", "Crus I", "Crus II", "VIIb", "VIIIa", "VIIIb", "IX", "X"]
    for idx, lab in enumerate(labels):
        s = str(lab)
        if s.startswith("Left_"):
            col, key = 0, s[5:]
        elif s.startswith("Vermis_"):
            col, key = 1, s[7:]
        else:
            col, key = 2, s[6:]
        row_lookup = {"I_IV": 0, "V": 1, "VI": 2, "CrusI": 3, "CrusII": 4, "VIIb": 5, "VIIIa": 6, "VIIIb": 7, "IX": 8, "X": 9}
        if key in row_lookup:
            grid[row_lookup[key], col] = values[idx]
    finite = grid[np.isfinite(grid)]
    lo = float(np.min(finite)) if (vmin is None and finite.size) else float(0.0 if vmin is None else vmin)
    hi = float(np.max(finite)) if (vmax is None and finite.size) else float(1.0 if vmax is None else vmax)
    if hi - lo < 1e-6:
        hi = lo + 1e-3
    im = ax.imshow(grid, cmap="viridis", vmin=lo, vmax=hi, aspect="auto")
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["Left", "Vermis", "Right"], fontsize=8)
    ax.set_yticks(range(10))
    ax.set_yticklabels(row_names, fontsize=7)
    ax.set_title(title, fontsize=10, fontweight="bold")
    return im


def _tight_shared_range(arrays: Sequence[np.ndarray], pad_frac: float = 0.05) -> Tuple[float, float]:
    vals = np.concatenate([np.asarray(a, dtype=np.float64).ravel() for a in arrays])
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return 0.0, 1.0
    lo, hi = float(vals.min()), float(vals.max())
    span = max(hi - lo, 0.01)
    return lo - pad_frac * span, hi + pad_frac * span


def _draw_chord_edges(
    ax: plt.Axes,
    weights_33: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    dcn_local: set[int],
) -> None:
    """Draw quadratic Bezier edges for the 33-node cerebellar chord diagram.

    TVB Connectivity stores ``weights_33[target_i, source_j]``:
      - ``i in dcn_local`` and ``j not in dcn_local`` => PC->DCN inhibitory (green, max 0.205)
      - all other edges (PF ctx->ctx, DCN->ctx, DCN->DCN) => excitatory (red)
    """
    n = len(xs)
    w_max = float(np.max(weights_33)) + 1e-12
    t = np.linspace(0, 1, 30)
    edges = []
    for i in range(n):
        for j in range(n):
            if i == j or weights_33[i, j] <= 0:
                continue
            edges.append((float(weights_33[i, j]), i, j))
    # Draw weakest first so strong PC->DCN (green) and PF (red) arcs stay visible.
    for w_val, i, j in sorted(edges, key=lambda e: e[0]):
        strength = np.clip(w_val / w_max, 0.05, 1.0)
        is_pc_to_dcn = (i in dcn_local) and (j not in dcn_local)
        color = "#2ca02c" if is_pc_to_dcn else "#d62728"
        mid_x, mid_y = 0.25 * (xs[i] + xs[j]), 0.25 * (ys[i] + ys[j])
        bx = (1 - t) ** 2 * xs[j] + 2 * (1 - t) * t * mid_x + t ** 2 * xs[i]
        by = (1 - t) ** 2 * ys[j] + 2 * (1 - t) * t * mid_y + t ** 2 * ys[i]
        ax.plot(bx, by, color=color, alpha=0.20 + 0.58 * strength, lw=0.6 + 1.8 * strength)


def plot_fig2b_cerebellar_chord(weights_33: np.ndarray, labels_33: Sequence[str]) -> plt.Figure:
    """Fig. 2B: Circular chord graph of curated 33-node cerebellar SC (27 ctx + 6 DCN)."""
    n = len(labels_33)
    dcn_local = {10, 11, 12, 20, 21, 22}
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    xs, ys = np.cos(angles), np.sin(angles)

    fig, ax = plt.subplots(figsize=(8.6, 8.2))
    fig.subplots_adjust(left=0.04, right=0.96, top=0.91, bottom=0.10)
    ax.set_xlim(-1.38, 1.38)
    ax.set_ylim(-1.38, 1.38)
    ax.set_aspect("equal")
    ax.axis("off")
    _draw_chord_edges(ax, weights_33, xs, ys, dcn_local)

    node_colors = ["#1f77b4" if i in dcn_local else "#ff7f0e" for i in range(n)]
    ax.scatter(xs, ys, s=90, c=node_colors, edgecolors="white", zorder=5)
    for i, lab in enumerate(labels_33):
        ang_deg = np.degrees(angles[i])
        ha = "left" if -90 < ang_deg < 90 or ang_deg > 270 else "right"
        rot = ang_deg if ha == "left" else ang_deg - 180
        clean_lab = (
            str(lab)
            .replace("_I_IV", " I–IV")
            .replace("CrusII", "Crus II")
            .replace("CrusI", "Crus I")
            .replace("_", " ")
        )
        ax.text(1.09 * xs[i], 1.09 * ys[i], clean_lab, fontsize=6.5,
                ha=ha, va="center", rotation=rot, rotation_mode="anchor")

    handles = [
        mpatches.Patch(color="#d62728", label="Excitatory (PF / DCN→ctx)"),
        mpatches.Patch(color="#2ca02c", label="Inhibitory (PC→DCN)"),
        mpatches.Patch(color="#ff7f0e", label="Cerebellar cortex (27)"),
        mpatches.Patch(color="#1f77b4", label="DCN (6)"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, frameon=False, fontsize=8.5)
    fig.suptitle("Lorenzi et al. (2025) Fig. 2B — Curated Intra-Cerebellar SC (33 regions)", fontsize=11.5, fontweight="bold", y=0.96)
    return fig


def _plot_rate_grid(fig: plt.Figure, gs_slot, t_s: np.ndarray, rates_hz: np.ndarray, title: str) -> None:
    sub = gs_slot.subgridspec(2, 2, hspace=0.68, wspace=0.32)
    pops = ("GrC", "GoC", "MLI", "PC")
    # 50 ms zoom window matching paper Figs. 4A/5A
    dt_s = float(np.median(np.diff(t_s))) if len(t_s) > 1 else 0.004
    z_end = min(len(t_s), max(2, int(round(0.050 / dt_s))))
    for k, pop in enumerate(pops):
        ax = fig.add_subplot(sub[k // 2, k % 2])
        ax.plot(t_s, rates_hz[:, k], color="#7f7f7f", lw=0.6, label="Left Crus II")
        ymin, ymax = float(np.min(rates_hz[:, k])), float(np.max(rates_hz[:, k]))
        span = max(ymax - ymin, 1e-3)
        ax.set_ylim(ymin - 0.08 * span, ymax + 0.62 * span)
        ax.set_ylabel(r"$\nu$ [Hz]", fontsize=8)
        ax.set_xlabel("t [s]", fontsize=8)
        ax.set_title(pop, fontsize=9, fontweight="bold")
        ax.tick_params(labelsize=7)
        ins = ax.inset_axes([0.63, 0.58, 0.34, 0.30])
        ins.plot(t_s[:z_end] * 1000.0, rates_hz[:z_end, k], color="#374151", lw=0.9)
        ins.set_xticks([]); ins.set_yticks([])
        ins.set_title("50 ms zoom", fontsize=6.2, pad=2)
    fig.text(0.02, 0.96, title, fontsize=11, fontweight="bold")
    fig.text(0.04, 0.905, "A.", fontsize=11, fontweight="bold")


def _plot_subject_mae_and_box(
    ax_line: plt.Axes,
    ax_box: plt.Axes,
    mae_dict: Dict[str, np.ndarray],
    colors: Dict[str, str],
    labels: Dict[str, str],
    title: str,
) -> None:
    n_subj = next(iter(mae_dict.values())).shape[0]
    x = np.arange(1, n_subj + 1)
    box_data, box_colors, box_labels = [], [], []
    for key, arr in mae_dict.items():
        mean_s = arr.mean(axis=1)
        sem_s = arr.std(axis=1, ddof=1) / np.sqrt(arr.shape[1]) if arr.shape[1] > 1 else np.zeros_like(mean_s)
        c = colors[key]
        ax_line.plot(x, mean_s, "o-", color=c, lw=1.8, ms=5, label=labels[key])
        ax_line.fill_between(x, mean_s - sem_s, mean_s + sem_s, color=c, alpha=0.18)
        box_data.append(mean_s)
        box_colors.append(c)
        box_labels.append(labels[key])
    ax_line.set_xlabel("Subject #", fontsize=9)
    ax_line.set_ylabel("MAE", fontsize=9)
    ax_line.set_xticks(x)
    ax_line.set_title(title, fontsize=10, fontweight="bold", pad=18)
    ax_line.legend(frameon=False, fontsize=8, ncol=max(2, len(mae_dict)), loc="lower center", bbox_to_anchor=(0.5, 1.00))
    ax_line.grid(alpha=0.25)

    bp = ax_box.boxplot(box_data, patch_artist=True, widths=0.55)
    for patch, col in zip(bp["boxes"], box_colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.85)
    ax_box.set_xticklabels(box_labels, fontsize=8, rotation=15)
    ax_box.set_ylim(ax_line.get_ylim())
    ax_box.grid(axis="y", alpha=0.25)


def plot_fig4_open_loop(open_res: Dict[str, object]) -> plt.Figure:
    """Fig. 4: Open-loop 27-node cerebellar MF firing rates, regional MAE, and benchmarks."""
    fig = plt.figure(figsize=(12, 10))
    gs = fig.add_gridspec(3, 4, height_ratios=[1.25, 1.0, 0.95], hspace=0.5, wspace=0.38)
    _plot_rate_grid(fig, gs[0, :], open_res["example_t_s"], open_res["example_rates_hz"],
                    "Lorenzi et al. (2025) Fig. 4 — Open-Loop Multi-Node CRBL MF")

    names = [("crbl_mf", "CRBL MF"), ("ww", "WW"), ("wc", "WC"), ("go", "GO")]
    map_vals = [open_res["mae_regional"][k].mean(axis=0) for k, _ in names]
    vmin, vmax = _tight_shared_range(map_vals)
    im = None
    for col, ((key, title), vals) in enumerate(zip(names, map_vals)):
        ax = fig.add_subplot(gs[1, col])
        im = _draw_cerebellar_lobule_map(ax, vals, open_res["labels_27"], title, vmin=vmin, vmax=vmax)
    fig.text(0.04, 0.59, "B.", fontsize=11, fontweight="bold")
    cax = fig.add_axes([0.92, 0.37, 0.015, 0.22])
    fig.colorbar(im, cax=cax, label="z-scored BOLD MAE")

    ax_l = fig.add_subplot(gs[2, :3])
    ax_b = fig.add_subplot(gs[2, 3])
    colors = {"crbl_mf": C_CMF, "ww": C_TVB, "wc": "#70ad47", "go": "#ed7d31"}
    labels = {"crbl_mf": "CRBL MF", "ww": "WW", "wc": "WC", "go": "GO"}
    _plot_subject_mae_and_box(ax_l, ax_b, open_res["mae_regional"], colors, labels, "C  Subject-by-subject Cerebellar z-scored BOLD MAE")
    ax_l.set_ylabel("z-scored MAE", fontsize=9)
    return fig


def plot_fig5_closed_loop_crbl(closed_res: Dict[str, object]) -> plt.Figure:
    """Fig. 5: Closed-loop cMF-TVB cerebellar cortex firing rates and MAE vs TVB."""
    fig = plt.figure(figsize=(11.5, 9.5))
    gs = fig.add_gridspec(3, 4, height_ratios=[1.25, 1.0, 0.95], hspace=0.5, wspace=0.4)
    _plot_rate_grid(fig, gs[0, :], closed_res["example_t_s"], closed_res["example_rates_hz"],
                    "Lorenzi et al. (2025) Fig. 5 — Closed-Loop cMF-TVB (Cerebellar Cortex)")

    v_cmf = closed_res["mae"]["crbl_cmf"].mean(axis=0)
    v_tvb = closed_res["mae"]["crbl_tvb"].mean(axis=0)
    vmin, vmax = _tight_shared_range([v_cmf, v_tvb])
    ax_m1 = fig.add_subplot(gs[1, 1])
    im1 = _draw_cerebellar_lobule_map(ax_m1, v_cmf, closed_res["labels_27"], "B  cMF-TVB", vmin=vmin, vmax=vmax)
    ax_m2 = fig.add_subplot(gs[1, 2])
    _draw_cerebellar_lobule_map(ax_m2, v_tvb, closed_res["labels_27"], "TVB (WW)", vmin=vmin, vmax=vmax)
    cax = fig.add_axes([0.76, 0.37, 0.015, 0.22])
    fig.colorbar(im1, cax=cax, label="z-scored BOLD MAE")

    ax_l = fig.add_subplot(gs[2, :3])
    ax_b = fig.add_subplot(gs[2, 3])
    _plot_subject_mae_and_box(
        ax_l, ax_b,
        {"cmf": closed_res["mae"]["crbl_cmf"], "tvb": closed_res["mae"]["crbl_tvb"]},
        {"cmf": C_CMF, "tvb": C_TVB},
        {"cmf": "cMF-TVB", "tvb": "TVB (WW)"},
        "C  Cerebellar Cortex z-scored BOLD MAE",
    )
    ax_l.set_ylabel("z-scored MAE", fontsize=9)
    return fig


def plot_fig6_dcn_and_wholebrain(closed_res: Dict[str, object]) -> plt.Figure:
    """Fig. 6: Deep cerebellar nuclei (A) and whole-brain 126-region (B) z-scored BOLD MAE."""
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.8), gridspec_kw={"width_ratios": [3.2, 1.0]})
    _plot_subject_mae_and_box(
        axes[0, 0], axes[0, 1],
        {"cmf": closed_res["mae"]["dcn_cmf"], "tvb": closed_res["mae"]["dcn_tvb"]},
        {"cmf": C_CMF, "tvb": C_TVB}, {"cmf": "cMF-TVB", "tvb": "TVB (WW)"},
        "A  Deep Cerebellar Nuclei (6 regions)",
    )
    axes[0, 0].set_ylabel("z-scored MAE", fontsize=9)
    _plot_subject_mae_and_box(
        axes[1, 0], axes[1, 1],
        {"cmf": closed_res["mae"]["wb_cmf"], "tvb": closed_res["mae"]["wb_tvb"]},
        {"cmf": C_CMF, "tvb": C_TVB}, {"cmf": "cMF-TVB", "tvb": "TVB (WW)"},
        "B  Whole Brain (126 regions)",
    )
    axes[1, 0].set_ylabel("z-scored MAE", fontsize=9)
    fig.suptitle("Lorenzi et al. (2025) Fig. 6 — DCN and Whole-Brain z-scored BOLD MAE", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


def compute_fig7_metrics(closed_res: Dict[str, object], fs_hz: float = 250.0) -> Dict[str, object]:
    """Compute Welch PSD, per-band frequency-normalized AUCnorm shares, and PSD>=0.4 peaks."""
    rates = closed_res["rates_250hz"]  # (n_subj, n_t, 4, 27)
    nper = min(1024, rates.shape[1])
    freqs, psd = compute_welch_psd(rates, fs=fs_hz, nperseg=nper, axis=1)
    psd_mean = psd.mean(axis=0)  # (n_freq, 4, 27)
    psd_norm = psd_mean / (psd_mean.max(axis=0, keepdims=True) + 1e-12)

    band_names = list(BANDS.keys())
    auc_norm = np.zeros((4, len(band_names)))
    reg_band = np.zeros((27, len(band_names)))
    n_freq_band: Dict[str, int] = {}
    for bi, bname in enumerate(band_names):
        lo, hi = BANDS[bname]
        fmask = (freqs >= lo) & (freqs < hi)
        nf = int(np.sum(fmask))
        n_freq_band[bname] = nf
        if nf == 0:
            continue
        # Paper-faithful AUCnorm = AUC / n_freq_in_band (removes unequal-bandwidth gamma inflation).
        b_int = np.trapezoid(psd_norm[fmask], freqs[fmask], axis=0) / float(nf)
        auc_norm[:, bi] = b_int.mean(axis=1)
        reg_band[:, bi] = b_int.mean(axis=0)

    pop_pct = 100.0 * auc_norm / (auc_norm.sum(axis=1, keepdims=True) + 1e-12)
    reg_pct = 100.0 * reg_band / (reg_band.sum(axis=1, keepdims=True) + 1e-12)

    mean_psd_all = psd_norm.mean(axis=(1, 2))
    band_peaks: Dict[str, Dict[str, object]] = {}
    for bname, (lo, hi) in BANDS.items():
        fmask = (freqs >= lo) & (freqs < hi)
        if not np.any(fmask):
            band_peaks[bname] = {"hz": np.nan, "psd": 0.0, "reported": False, "paper_hz": PAPER_PEAKS_HZ[bname]}
            continue
        sub_f = freqs[fmask]
        sub_p = mean_psd_all[fmask]
        kmax = int(np.argmax(sub_p))
        p_val = float(sub_p[kmax])
        band_peaks[bname] = {
            "hz": float(sub_f[kmax]),
            "psd": p_val,
            "reported": bool(p_val >= PSD_PEAK_THRESHOLD),
            "paper_hz": PAPER_PEAKS_HZ[bname],
        }
    return {
        "freqs": freqs,
        "df_hz": float(freqs[1] - freqs[0]) if len(freqs) > 1 else np.nan,
        "psd_norm": psd_norm,
        "mean_psd_all": mean_psd_all,
        "band_names": band_names,
        "n_freq_band": n_freq_band,
        "auc_norm": auc_norm,
        "pop_pct": pop_pct,
        "reg_pct": reg_pct,
        "band_peaks": band_peaks,
    }


def plot_fig7_rhythms(closed_res: Dict[str, object], fs_hz: float = 250.0) -> plt.Figure:
    """Fig. 7 (A-C) emergent rhythms using frequency-normalized AUCnorm and PSD>=0.4 threshold."""
    m = compute_fig7_metrics(closed_res, fs_hz=fs_hz)
    freqs = m["freqs"]  # type: ignore[assignment]
    band_names = m["band_names"]  # type: ignore[assignment]
    pop_pct = m["pop_pct"]  # type: ignore[assignment]
    reg_pct = m["reg_pct"]  # type: ignore[assignment]
    mean_psd_all = m["mean_psd_all"]  # type: ignore[assignment]
    band_peaks = m["band_peaks"]  # type: ignore[assignment]
    pops = ("GrC", "GoC", "MLI", "PC")

    fig = plt.figure(figsize=(12, 7.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.1], hspace=0.48, wspace=0.3)

    ax_a = fig.add_subplot(gs[0, 0])
    x = np.arange(4)
    w = 0.16
    for bi, bname in enumerate(band_names):
        ax_a.bar(x + (bi - 2) * w, pop_pct[:, bi], width=w, color=BAND_COLORS[bname], edgecolor="#666", lw=0.4, label=bname)
    ax_a.set_xticks(x); ax_a.set_xticklabels(pops)
    ax_a.set_ylabel("AUCnorm share (%)")
    ax_a.set_title("A  Population band power (AUCnorm)", fontweight="bold", pad=22)
    ax_a.set_ylim(0.0, max(float(pop_pct.max()) * 1.20, 10.0))
    ax_a.legend(frameon=False, fontsize=7.5, ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.00))

    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.plot(freqs, mean_psd_all, color="#222222", lw=1.2)
    ax_b.axhline(PSD_PEAK_THRESHOLD, color="#b91c1c", ls="--", lw=0.9, alpha=0.8, label=f"Threshold PSD={PSD_PEAK_THRESHOLD}")
    y_top = max(float(mean_psd_all.max()) * 1.28, 0.9)
    label_offsets = {
        "delta": (0.0, 0.13),
        "theta": (7.5, 0.11),
        "alpha": (8.5, 0.07),
        "beta": (7.0, 0.06),
        "gamma": (4.0, 0.07),
    }
    for bname in band_names:
        pk = band_peaks[bname]  # type: ignore[index]
        if pk["reported"]:
            ax_b.scatter([pk["hz"]], [pk["psd"]], color=BAND_COLORS[bname], edgecolors="#222", s=40, zorder=5)
            dx, dy = label_offsets.get(bname, (3.0, 0.07))
            ax_b.annotate(
                f"{bname}: {pk['hz']:.1f} Hz",
                xy=(pk["hz"], pk["psd"]),
                xytext=(pk["hz"] + dx, min(y_top - 0.07, pk["psd"] + dy)),
                fontsize=6.8,
                arrowprops={"arrowstyle": "-", "lw": 0.6, "color": "#555"},
            )
    ax_b.set_xlim(0, 100)
    ax_b.set_ylim(0, y_top)
    ax_b.set_xlabel("Frequency [Hz]"); ax_b.set_ylabel("Normalized PSD")
    ax_b.set_title("B  Cerebellar network spectrum (band argmax, PSD≥0.4)", fontweight="bold")
    ax_b.legend(frameon=False, fontsize=7.2, loc="upper right")
    ax_b.grid(alpha=0.25)

    ax_c = fig.add_subplot(gs[1, :])
    rx = np.arange(27)
    bottom = np.zeros(27)
    for bi, bname in enumerate(band_names):
        ax_c.bar(rx, reg_pct[:, bi], bottom=bottom, color=BAND_COLORS[bname], edgecolor="white", lw=0.3, label=bname)
        bottom += reg_pct[:, bi]
    ax_c.set_xticks(rx)
    ax_c.set_xticklabels([str(l).replace("_", " ") for l in closed_res["labels_27"]], rotation=75, fontsize=7)
    ax_c.set_ylim(0, 100); ax_c.set_ylabel("AUCnorm band share (%)")
    ax_c.set_title("C  AUCnorm band weights across all 27 cerebellar cortical regions", fontweight="bold")
    ax_c.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=8)
    fig.suptitle("Lorenzi et al. (2025) Fig. 7 — Emergent Cerebellar Rhythms", fontsize=12, fontweight="bold")
    return fig


def plot_supp_fig5_psd(closed_res: Dict[str, object], fs_hz: float = 250.0) -> plt.Figure:
    """Supp. Fig. 5: Population-specific Welch PSD profiles across 27 cerebellar regions."""
    rates = closed_res["rates_250hz"]
    nper = min(1024, rates.shape[1])
    freqs, psd = compute_welch_psd(rates, fs=fs_hz, nperseg=nper, axis=1)
    psd_mean = psd.mean(axis=0)
    pops = ("GrC", "GoC", "MLI", "PC")
    fig_s5, axes = plt.subplots(2, 2, figsize=(10.2, 6.4), sharex=True)
    for k, pop in enumerate(pops):
        ax = axes[k // 2, k % 2]
        for bname, (lo, hi) in BANDS.items():
            ax.axvspan(lo, hi, color=BAND_COLORS[bname], alpha=0.22, label=f"{bname} ({lo:g}–{hi:g} Hz)" if k == 0 else None)
        ax.semilogy(freqs, psd_mean[:, k, :].mean(axis=1) + 1e-12, color="#1f77b4", lw=1.4)
        ax.set_title(f"{pop} mean PSD", fontweight="bold"); ax.set_xlim(0, 100); ax.grid(alpha=0.25)
        ax.set_ylabel("PSD [Hz²/Hz]"); ax.set_xlabel("Frequency [Hz]")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig_s5.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.935), ncol=5, frameon=False, fontsize=8)
    fig_s5.suptitle("Lorenzi et al. (2025) Supp. Fig. 5 — Population PSD Profiles", fontsize=11.5, fontweight="bold", y=0.98)
    fig_s5.tight_layout(rect=[0, 0, 1, 0.90])
    return fig_s5


def plot_supp_fig3_fc(open_res: Dict[str, object]) -> plt.Figure:
    """Supp. Fig. 3: Open-loop 27x27 empirical vs simulated cerebellar FC."""
    fig3, axes = plt.subplots(1, 5, figsize=(14, 3.0))
    panels = [
        ("Empirical FC", open_res["emp_fc_mean"]),
        ("CRBL MF", open_res["sim_fc_mean"]["crbl_mf"]),
        ("WW", open_res["sim_fc_mean"]["ww"]),
        ("WC", open_res["sim_fc_mean"]["wc"]),
        ("GO", open_res["sim_fc_mean"]["go"]),
    ]
    for ax, (title, mat) in zip(axes, panels):
        im = ax.imshow(mat, cmap="RdBu_r", vmin=-0.8, vmax=0.8)
        ax.set_title(title, fontsize=9, fontweight="bold")
        ax.set_xticks([]); ax.set_yticks([])
    fig3.colorbar(im, ax=axes.ravel().tolist(), shrink=0.8, label="Pearson r")
    fig3.suptitle("Lorenzi et al. (2025) Supp. Fig. 3 — Open-Loop Cerebellar FC", fontsize=11, fontweight="bold")
    return fig3


def plot_supp_fig4_fc(closed_res: Dict[str, object]) -> plt.Figure:
    """Supp. Fig. 4: Closed-loop 27x27 empirical vs cMF-TVB vs TVB cerebellar FC."""
    fig4, axes4 = plt.subplots(1, 3, figsize=(10.5, 3.3))
    panels4 = [
        ("Empirical FC", closed_res["emp_fc_crbl_mean"]),
        ("cMF-TVB", closed_res["cmf_fc_crbl_mean"]),
        ("TVB (WW)", closed_res["tvb_fc_crbl_mean"]),
    ]
    for ax, (title, mat) in zip(axes4, panels4):
        im4 = ax.imshow(mat, cmap="RdBu_r", vmin=-0.8, vmax=0.8)
        ax.set_title(title, fontsize=9, fontweight="bold")
        ax.set_xticks([]); ax.set_yticks([])
    fig4.colorbar(im4, ax=axes4.ravel().tolist(), shrink=0.8, label="Pearson r")
    fig4.suptitle("Lorenzi et al. (2025) Supp. Fig. 4 — Closed-Loop Cerebellar FC", fontsize=11, fontweight="bold")
    return fig4


def summarize_table3_coherence(closed_res: Dict[str, object]) -> str:
    """Format Table 3 BOLD coherence comparison (cMF-TVB vs homogeneous TVB)."""
    cmf = closed_res["coherence_cmf"]
    tvb = closed_res["coherence_tvb"]
    meta = closed_res.get("coherence_meta", {})
    lines = []
    if meta:
        emp_win = meta.get("emp_n_windows", 1)
        emp_full = meta.get("emp_full_mean")
        full_note = f", full-1200TR emp={emp_full:.4f}" if emp_full is not None else ""
        lines.append(
            f"Shared nperseg={meta['nperseg']} on matched {meta['sim_n_trs']}-TR windows (emp avg of {emp_win} windows) | "
            f"mean off-diag MSC: emp_matched={meta['emp_mean']:.4f}{full_note}, "
            f"cMF-TVB={meta['cmf_mean']:.4f}, TVB={meta['tvb_mean']:.4f}"
        )
        lines.append(
            "Note: short 54-TR Welch windows (nperseg=18, noverlap=9) carry substantial finite-DOF MSC null bias "
            "(~0.21-0.23 for white noise vs. ~0.009 at 1200 TRs); matching empirical window length equates this bias."
        )
    lines.append("Metric      | cMF-TVB mean | TVB mean     | p-value (paired t)")
    lines.append("-" * 64)
    for key in ("MAE", "Frobenius", "Cosine", "KL", "PCC", "SCC"):
        a = np.array([d[key] for d in cmf])
        b = np.array([d[key] for d in tvb])
        p = float(stats.ttest_rel(a, b).pvalue) if len(a) > 1 and np.std(a - b) > 0 else np.nan
        lines.append(f"{key:11s} | {a.mean():12.4f} | {b.mean():12.4f} | {p:.4g}")
    return "\n".join(lines)

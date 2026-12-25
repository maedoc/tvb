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
"""Reproduction helpers for Hofsähs et al. (2026) TMS-EEG & GABAergic deficits in MDD.

Reference:
    Hofsähs, T., Pille, M., Kern, L., Negi, A., Meier, J. M., & Ritter, P. (2026).
    The Virtual Brain links transcranial magnetic stimulation evoked potentials and
    inhibitory neurotransmitter changes in major depressive disorder.
    Imaging Neuroscience, 4. https://doi.org/10.1162/IMAG.a.1147
"""

from __future__ import annotations

import time
from typing import Dict, List, Sequence, Tuple

import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
from matplotlib.gridspec import GridSpec
from scipy import optimize, stats

from tvb.basic.neotraits.api import Final, List as TraitList, NArray, Range
from tvb.simulator import backend, fit, integrators, models, monitors, mosaic, noise

# ---------------------------------------------------------------------------
# Constants matching Hofsähs et al. (2026) & TMS_MDD repository
# ---------------------------------------------------------------------------

DEFAULT_A = 3.25
DEFAULT_B = 22.0
DEFAULT_a = 0.10        # 100 s^-1 in TVB ms^-1 units
DEFAULT_b = 0.05        # 50 s^-1 in TVB ms^-1 units
DEFAULT_C1 = 135.0
DEFAULT_C2 = 108.0
DEFAULT_C3 = 33.75
DEFAULT_C4 = 33.75
DEFAULT_Q_CON = 0.068   # sub-Hopf excitable cortical tonic drive
DEFAULT_G_COU = 0.095
DEFAULT_SPEED = 2.5     # m/s (mm/ms)
DEFAULT_DT = 0.25       # ms
DEFAULT_STIM_AMP = 7.5
DEFAULT_STIM_TAU = 10.0
DEFAULT_LF_SCALE = 0.0005
STAGE2_Q_RANGE = (0.010, 0.022)  # sub-Hopf excitable Stage-2 cohort grid (below Hopf ridge)
STAGE2_G_RANGE = (0.005, 0.011)
# Stage-1 dipole-unit gain applied ONLY when comparing simulated EEG (µV) against
# empirical only_high_trial.mat during SC optimization. Stage-2 GMFA sweeps report
# scale-invariant relative (%) changes against each subject's default simulation.
STAGE1_EMPIRICAL_LF_GAIN = 7.5
# Pre-stimulus settling window for Stage-2 sweeps so slow b=25 s^-1 transients settle.
SWEEP_SIM_LEN_MS = 900.0
SWEEP_ONSET_MS = 600.0
SWEEP_STEPS = int(round(SWEEP_SIM_LEN_MS / DEFAULT_DT))
SWEEP_SLICE = slice(int(SWEEP_ONSET_MS) - 50, int(SWEEP_SIM_LEN_MS))

COHORT_SUBJECT_INDICES = (0, 3, 6, 7, 10, 14, 17, 19)  # includes sub-07 (6), sub-08 (7), sub-15 (14)
GMFA_WINDOW_MS = (55, 275)
PEAK_WINDOWS_MS = (
    ("N45", (35, 52)),
    ("P60", (53, 75)),
    ("N100", (85, 125)),
    ("P185", (150, 235)),
)

# Signature Hofsähs et al. (2026) palette (3_analysis.py)
COL_BLUE = "#34a5f8"
COL_PURPLE = "#b28ad5"
COL_MAGENTA = "#ce5e9f"
COL_DARK_BLUE = "#005382"
COL_DARK_MAG = "#d20077"

CMAP_SC = mcolors.LinearSegmentedColormap.from_list(
    "hofsaehs_sc",
    [(0.0, "#000000"), (0.12, "#005382"), (0.28, "#00b7ff"), (0.52, "#d20077"), (0.72, "#f761b0"), (0.90, "#fed9fc"), (1.0, "#ffffff")],
)
CMAP_BAND = mcolors.LinearSegmentedColormap.from_list(
    "hofsaehs_band",
    [(0.0, "#00b7ff"), (0.5, "#f8d0ff"), (1.0, "#f761b0")],
)
CMAP_TRACE_BLUE = mcolors.LinearSegmentedColormap.from_list("t_blue", ["#0c69a8", "#34a5f8", "#6cc3ff"])
CMAP_TRACE_PURPLE = mcolors.LinearSegmentedColormap.from_list("t_purple", ["#7a549e", "#b28ad5", "#cca6ee"])
CMAP_TRACE_MAGENTA = mcolors.LinearSegmentedColormap.from_list("t_mag", ["#983570", "#ce5e9f", "#e878b8"])


# ---------------------------------------------------------------------------
# Custom ExprVm Model (Paper Eqs. 4–12 in TVB ms units)
# ---------------------------------------------------------------------------

class JansenRitTMSMDDExpr(models.Model):
    """Jansen–Rit cortical column with Eq. 11 sigmoidal coupling and virtual TMS input.

    Implements Eqs. (4)–(12) of Hofsähs et al. (2026) in TVB millisecond units
    (``a = 0.1 ms^-1 = 100 s^-1``, ``b = 0.05 ms^-1 = 50 s^-1``), exposing
    ``v_psp = y1 - y2`` as an integrated fast state variable for C++ ``ExprVm``
    execution, delay-line coupling, and adjoint backpropagation.
    """

    A = NArray(default=np.array([DEFAULT_A]), domain=Range(lo=0.1, hi=20.0))
    B = NArray(default=np.array([DEFAULT_B]), domain=Range(lo=0.1, hi=100.0))
    a = NArray(default=np.array([DEFAULT_a]), domain=Range(lo=0.005, hi=0.5))
    b = NArray(default=np.array([DEFAULT_b]), domain=Range(lo=0.005, hi=0.5))
    C1 = NArray(default=np.array([DEFAULT_C1]), domain=Range(lo=1.0, hi=500.0))
    C2 = NArray(default=np.array([DEFAULT_C2]), domain=Range(lo=1.0, hi=500.0))
    C3 = NArray(default=np.array([DEFAULT_C3]), domain=Range(lo=1.0, hi=500.0))
    C4 = NArray(default=np.array([DEFAULT_C4]), domain=Range(lo=1.0, hi=500.0))
    v0 = NArray(default=np.array([6.0]), domain=Range(lo=0.0, hi=20.0))
    r = NArray(default=np.array([0.56]), domain=Range(lo=0.05, hi=2.0))
    nu_max2 = NArray(default=np.array([0.005]), domain=Range(lo=1e-4, hi=0.1))
    q_con = NArray(default=np.array([DEFAULT_Q_CON]), domain=Range(lo=-1.0, hi=1.0))
    g_cou = NArray(default=np.array([DEFAULT_G_COU]), domain=Range(lo=0.0, hi=20.0))

    state_variable_range = Final(
        default={
            "v_psp": np.array([-20.0, 20.0]),
            "y0": np.array([-1.0, 1.0]),
            "y1": np.array([-50.0, 50.0]),
            "y2": np.array([-50.0, 50.0]),
            "y3": np.array([-1.0, 1.0]),
            "y4": np.array([-1.0, 1.0]),
            "y5": np.array([-1.0, 1.0]),
        }
    )
    variables_of_interest = TraitList(
        of=str,
        default=("v_psp",),
        choices=("v_psp", "y0", "y1", "y2", "y3", "y4", "y5"),
    )
    state_variables = ("v_psp", "y0", "y1", "y2", "y3", "y4", "y5")
    _nvar = 7
    cvar = np.array([0, 0], dtype=np.int32)
    coupling_terms = ("x_net", "q_sti")
    parameter_names = (
        "A", "B", "a", "b", "C1", "C2", "C3", "C4", "v0", "r", "nu_max2", "q_con", "g_cou",
    )

    dfun_intermediates = Final(
        default=(
            ("sigm_pc", "nu_max2 / (1.0 + exp(r * (v0 - (y1 - y2))))"),
            ("sigm_ein", "nu_max2 / (1.0 + exp(r * (v0 - C1 * y0)))"),
            ("sigm_iin", "nu_max2 / (1.0 + exp(r * (v0 - C3 * y0)))"),
            ("q_cou", "-0.5 + 1.0 / (1.0 + exp(-4.0 * g_cou * x_net))"),
        )
    )
    state_variable_dfuns = Final(
        default={
            "v_psp": "y4 - y5",
            "y0": "y3",
            "y1": "y4",
            "y2": "y5",
            "y3": "A * a * sigm_pc - 2.0 * a * y3 - a * a * y0",
            "y4": "A * a * (C2 * sigm_ein + q_cou + q_con + q_sti) - 2.0 * a * y4 - a * a * y1",
            "y5": "B * b * (C4 * sigm_iin) - 2.0 * b * y5 - b * b * y2",
        }
    )

    def dfun(self, state_variables, coupling, local_coupling=0.0):
        """NumPy reference RHS matching ``state_variable_dfuns``."""
        _, y0, y1, y2, y3, y4, y5 = state_variables
        x_net, q_sti = coupling[0], coupling[1]
        sigm_pc = self.nu_max2 / (1.0 + np.exp(self.r * (self.v0 - (y1 - y2))))
        sigm_ein = self.nu_max2 / (1.0 + np.exp(self.r * (self.v0 - self.C1 * y0)))
        sigm_iin = self.nu_max2 / (1.0 + np.exp(self.r * (self.v0 - self.C3 * y0)))
        q_cou = -0.5 + 1.0 / (1.0 + np.exp(-4.0 * self.g_cou * x_net))
        return np.array([
            y4 - y5,
            y3,
            y4,
            y5,
            self.A * self.a * sigm_pc - 2.0 * self.a * y3 - self.a * self.a * y0,
            self.A * self.a * (self.C2 * sigm_ein + q_cou + self.q_con + q_sti)
            - 2.0 * self.a * y4 - self.a * self.a * y1,
            self.B * self.b * (self.C4 * sigm_iin) - 2.0 * self.b * y5 - self.b * self.b * y2,
        ])


# ---------------------------------------------------------------------------
# Shared simulation, GMFA & statistics helpers
# ---------------------------------------------------------------------------

def _default_x0(n_nodes: int = 200) -> np.ndarray:
    x0 = np.zeros((7, n_nodes, 1), dtype=np.float64)
    x0[1] = 0.053
    x0[2] = 9.7
    x0[3] = 6.8
    x0[0] = x0[2] - x0[3]
    return x0


def _renorm_log_sym(mat: np.ndarray) -> np.ndarray:
    """Symmetrize, log-transform, zero diagonal, and Frobenius-normalize SC."""
    sym = 0.5 * (np.asarray(mat, dtype=np.float64) + np.asarray(mat, dtype=np.float64).T)
    np.fill_diagonal(sym, 0.0)
    logged = np.log1p(np.maximum(sym, 0.0))
    nrm = float(np.linalg.norm(logged))
    return logged / nrm if nrm > 0.0 else logged


def _build_mosaic_sim(
    weights: np.ndarray | sp.spmatrix,
    lengths: np.ndarray,
    stim_weights: np.ndarray,
    *,
    leadfield: np.ndarray | None = None,
    q_con: float | np.ndarray = DEFAULT_Q_CON,
    g_cou: float = DEFAULT_G_COU,
    sim_len: float = 600.0,
    onset: float = 300.0,
    stochastic: bool = True,
    nsig_y4: float = 0.0003,
    seed: int = 42,
    use_eeg_monitor: bool = False,
) -> mosaic.Simulator:
    """Assemble a native ``mosaic.Simulator`` for the 200-ROI Jansen–Rit TMS model."""
    n_nodes = int(lengths.shape[0])
    q_arr = np.atleast_1d(np.asarray(q_con, dtype=np.float64))
    model = JansenRitTMSMDDExpr(q_con=q_arr, g_cou=np.array([float(g_cou)]))
    if stochastic:
        nsig = np.zeros(7, dtype=np.float64)
        nsig[5] = float(nsig_y4)
        scheme = integrators.EulerStochastic(
            dt=DEFAULT_DT, noise=noise.Additive(nsig=nsig, noise_seed=seed)
        )
    else:
        scheme = integrators.EulerDeterministic(dt=DEFAULT_DT)

    local_mons = [] if use_eeg_monitor else [monitors.TemporalAverage(period=1.0)]
    sn = mosaic.Subnetwork(
        name="ctx", model=model, nnodes=n_nodes, scheme=scheme, monitors=local_mons
    )
    w_csr = weights if sp.issparse(weights) else sp.csr_matrix(weights)
    w_csr = w_csr.tocsr()
    w_csr.eliminate_zeros()
    sn.projections = [
        mosaic.intra(
            sn, "v_psp", 0, weights=w_csr, lengths=lengths,
            cv=DEFAULT_SPEED, coupling=mosaic.Linear(a=1.0),
        )
    ]
    sn.add_stimulus(
        mosaic.single_pulse_stim(
            sn, amp=DEFAULT_STIM_AMP, onset=onset,
            tau=DEFAULT_STIM_TAU, cvar=1, weight=stim_weights,
        )
    )
    ns = mosaic.NetworkSet(subnets=[sn]).configure()
    glob_mons = []
    if use_eeg_monitor:
        assert leadfield is not None
        glob_mons = [fit.make_eeg_monitor(DEFAULT_LF_SCALE * leadfield, period=1.0, reference=None)]
    return mosaic.Simulator(
        nets=ns, monitors=glob_mons, simulation_length=sim_len, backend="cpp"
    ).configure()


def verify_custom_models_parity() -> Dict[str, float]:
    """Check C++ ``ExprVm`` vs Python reference parity on a 2-node TMS simulation."""
    w = np.array([[0.0, 0.25], [0.25, 0.0]], dtype=np.float64)
    l = np.array([[0.0, 25.0], [25.0, 0.0]], dtype=np.float64)
    sw = np.array([0.8, 0.0], dtype=np.float64)
    x0 = _default_x0(2)
    outs = {}
    for bk in ("python", "cpp"):
        sim = _build_mosaic_sim(
            w, l, sw, sim_len=120.0, onset=40.0, stochastic=False, use_eeg_monitor=False
        )
        sim.backend = bk
        sim.configure()
        sim.run(initial_conditions=[x0])
        _, arr = sim.local_results["ctx"][0]
        outs[bk] = np.asarray(arr, dtype=np.float64)
    err = float(np.max(np.abs(outs["cpp"] - outs["python"])))
    return {"JansenRitTMSMDDExpr": err}


def compute_gmfa(eeg_tc: np.ndarray) -> np.ndarray:
    """Compute Global Mean Field Amplitude across the last (channel) axis."""
    arr = np.asarray(eeg_tc, dtype=np.float64)
    centered = arr - np.mean(arr, axis=-1, keepdims=True)
    return np.sqrt(np.mean(centered ** 2, axis=-1))


def _fit_linear_reg(x: np.ndarray, y: np.ndarray) -> Dict[str, object]:
    lr = stats.linregress(x, y)
    yhat = lr.slope * x + lr.intercept
    sse = float(np.sum((y - yhat) ** 2))
    r_val = float(abs(lr.rvalue))
    return {"kind": "Linear", "yhat": yhat, "sse": sse, "r": r_val, "p": float(lr.pvalue)}


def _fit_quad_reg(x: np.ndarray, y: np.ndarray) -> Dict[str, object]:
    coeffs = np.polyfit(x, y, 2)
    yhat = np.polyval(coeffs, x)
    sse = float(np.sum((y - yhat) ** 2))
    tss = float(np.sum((y - np.mean(y)) ** 2))
    n = len(y)
    f_stat = ((tss - sse) / 2.0) / max(sse / max(n - 3, 1), 1e-18)
    p_val = float(1.0 - stats.f.cdf(f_stat, 2, max(n - 3, 1)))
    r_val = float(abs(stats.pearsonr(y, yhat).statistic)) if np.std(yhat) > 1e-12 else 0.0
    return {
        "kind": "Quadratic",
        "yhat": yhat,
        "sse": sse,
        "r": r_val,
        "p": p_val,
        "coeff2": float(coeffs[0]),
        "coeff1": float(coeffs[1]),
        "x_range": (float(x.min()), float(x.max())),
    }


def _fit_exp_reg(x: np.ndarray, y: np.ndarray) -> Dict[str, object]:
    x0 = float(x.min())
    xs = x - x0
    span = max(float(xs.max()), 1e-6)
    p0 = [float(np.median(y[-8:])), float(y[0] - np.median(y[-8:])), 3.0 / span]
    bounds = ([-500.0, -500.0, 1e-3 / span], [500.0, 500.0, 20.0 / span])

    def _exp_fn(xv: np.ndarray, a0: float, a1: float, k: float) -> np.ndarray:
        return a0 + a1 * np.exp(-k * xv)

    try:
        popt, _ = optimize.curve_fit(_exp_fn, xs, y, p0=p0, bounds=bounds, maxfev=8000)
        yhat = _exp_fn(xs, *popt)
        sse = float(np.sum((y - yhat) ** 2))
        tss = float(np.sum((y - np.mean(y)) ** 2))
        n = len(y)
        f_stat = ((tss - sse) / 2.0) / max(sse / max(n - 3, 1), 1e-18)
        p_val = float(1.0 - stats.f.cdf(f_stat, 2, max(n - 3, 1)))
        r_val = float(abs(stats.pearsonr(y, yhat).statistic)) if np.std(yhat) > 1e-12 else 0.0
    except (RuntimeError, ValueError):
        yhat = np.full_like(y, float(np.mean(y)))
        sse, r_val, p_val = float("inf"), 0.0, 1.0
    return {"kind": "Exponential", "yhat": yhat, "sse": sse, "r": r_val, "p": p_val}


def fit_best_regression(x: np.ndarray, y: np.ndarray) -> Dict[str, object]:
    """Compare linear, quadratic, and exponential regressions by SSE (Section 2.4)."""
    xv = np.asarray(x, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    candidates = [_fit_linear_reg(xv, yv), _fit_quad_reg(xv, yv), _fit_exp_reg(xv, yv)]
    best = min(candidates, key=lambda d: d["sse"])
    best["all_sse"] = {c["kind"]: c["sse"] for c in candidates}
    return best


def describe_regression_shape(reg: Dict[str, object]) -> str:
    """Return a concise shape descriptor matching the winning regression curve."""
    kind = str(reg.get("kind", ""))
    yhat = np.asarray(reg.get("yhat", []), dtype=np.float64)
    if kind == "Quadratic":
        c2 = float(reg.get("coeff2", 0.0))
        c1 = float(reg.get("coeff1", 0.0))
        x_lo, x_hi = reg.get("x_range", (0.0, 1.0))
        if abs(c2) > 1e-18:
            xv = -c1 / (2.0 * c2)
            span = max(x_hi - x_lo, 1e-12)
            # Only label U-shaped / inverted-U when the vertex sits clearly inside the sweep domain
            if (x_lo + 0.12 * span) < xv < (x_hi - 0.12 * span):
                return "(U-shaped)" if c2 >= 0.0 else "(inverted-U)"
        if yhat.size >= 2:
            if c2 >= 0.0:
                return "(decaying convex)" if yhat[-1] < yhat[0] else "(rising convex)"
            return "(decaying concave)" if yhat[-1] < yhat[0] else "(rising concave)"
        return "(U-shaped)" if c2 >= 0.0 else "(inverted-U)"
    if yhat.size >= 2:
        return "(decaying)" if yhat[-1] < yhat[0] else "(rising)"
    return "(flat)"


def _fmt_p(p_val: float) -> str:
    return "p < 0.001" if p_val < 0.001 else f"p={p_val:.3f}"


def _fmt_p_sci(p_val: float) -> str:
    return "p < 1e-16" if p_val < 1e-16 else f"p={p_val:.2e}"


def _fill_gradient_band(
    ax: plt.Axes, x: np.ndarray, mean: np.ndarray, std: np.ndarray, label: str
) -> None:
    """Plot the paper's signature blue-to-magenta horizontal gradient ±1 SD band."""
    poly = ax.fill_between(x, mean - std, mean + std, color="none", edgecolor="none")
    if label:
        ax.fill_between([], [], [], facecolor=COL_PURPLE, alpha=0.55, edgecolor=COL_BLUE, lw=0.8, label=label)
    paths = poly.get_paths()
    if not paths:
        return
    verts = paths[0].vertices
    grad = ax.imshow(
        np.linspace(0.0, 1.0, 256).reshape(1, -1),
        cmap=CMAP_BAND,
        aspect="auto",
        alpha=0.82,
        extent=[float(verts[:, 0].min()), float(verts[:, 0].max()), float(verts[:, 1].min()), float(verts[:, 1].max())],
        zorder=1,
    )
    grad.set_clip_path(paths[0], transform=ax.transData)


def _plot_eeg_butterfly(
    ax: plt.Axes,
    t_ms: np.ndarray,
    eeg: np.ndarray,
    cmap: mcolors.Colormap,
    title: str,
    *,
    show_stim_label: bool = False,
    ylim: Tuple[float, float] | None = None,
) -> None:
    n_ch = eeg.shape[1]
    colors = cmap(np.linspace(0.0, 1.0, n_ch))
    for ch in range(n_ch):
        ax.plot(t_ms, eeg[:, ch], color=colors[ch], lw=0.65, alpha=0.72)
    lbl = "Stimulus" if show_stim_label else None
    ax.axvline(0.0, color="#111827", ls="--", lw=1.0, label=lbl)
    ax.set_xlim(float(t_ms[0]), float(t_ms[-1]))
    if ylim is not None:
        ax.set_ylim(ylim)
    ax.set_title(title, fontsize=9.5)
    ax.set_ylabel("Amplitude (µV)", fontsize=8.5)
    if show_stim_label:
        ax.legend(fontsize=7.2, loc="upper right", frameon=True)
    ax.grid(alpha=0.2)


# ---------------------------------------------------------------------------
# Study 1 (Fig. 1): Individual SC optimization via C++ FitProblem + Workflow
# ---------------------------------------------------------------------------

def _baseline_correct_tep(raw_ch_t: np.ndarray) -> np.ndarray:
    """Slice -50..+250 ms (samples 950:1250) and subtract pre-stimulus baseline."""
    seg = np.asarray(raw_ch_t[:, 950:1250], dtype=np.float64).T
    return seg - np.mean(seg[:50], axis=0, keepdims=True)


def build_subject_fit_problem(
    data: Dict[str, object], sub_idx: int, *, lr: float = 0.02
) -> Tuple[fit.FitProblem, np.ndarray, sp.csr_matrix, float]:
    """Assemble Stage-1 ``FitProblem`` with baseline-matched Trajectory + GMFA targets."""
    emp = _baseline_correct_tep(data["teps"][sub_idx])
    sc_sp = np.asarray(data["sc_sparse"], dtype=np.float64)
    sc_csr = sp.csr_matrix(sc_sp)
    sc_csr.eliminate_zeros()
    dist = np.asarray(data["tract_lengths"], dtype=np.float64)
    lf = np.asarray(data["leadfield"], dtype=np.float64) * STAGE1_EMPIRICAL_LF_GAIN
    sw = np.asarray(data["stim_weights"], dtype=np.float64)

    sim = _build_mosaic_sim(
        sc_csr, dist, sw, leadfield=lf, q_con=DEFAULT_Q_CON, g_cou=DEFAULT_G_COU,
        sim_len=410.0, onset=160.0, stochastic=False, use_eeg_monitor=True,
    )
    x0 = _default_x0(dist.shape[0])
    # Baseline-matched losses: both target and simulation subtract t in [-50, 0) ms
    targets = [
        fit.TrajectoryTarget(emp[:, None, :, None], monitor_idx=0, loss="mse", baseline_window=(0, 50)),
        fit.GMFATarget(compute_gmfa(emp), monitor_idx=0, baseline_window=(0, 50), weight=0.5),
    ]
    params = [
        fit.FitParameter(
            "ctx.intra.weights",
            initial=np.ones(sc_csr.nnz, dtype=np.float64),
            weight_mode="multiplicative",
            bijector=fit.Softplus(0.0),
        ),
        fit.FitParameter("ctx.q_con", per_node=True, bounds=(0.04, 0.12)),
        fit.FitParameter("ctx.stim.0.scale", bounds=(0.3, 4.0)),
    ]
    priors = [fit.GaussianPrior("ctx.intra.weights", mean=1.0, std=0.25)]
    prob = fit.FitProblem(
        sim, targets, params, priors=priors,
        simulation_length=410.0, burn_in=110.0, initial_states=[x0],
    )
    return prob, emp, sc_csr, float(lr)


def _optimize_single_subject(
    data: Dict[str, object], sub_idx: int, n_steps: int = 12, lr: float = 0.02
) -> Dict[str, object]:
    prob, emp, sc_csr, opt_lr = build_subject_fit_problem(data, sub_idx, lr=lr)
    res = fit.AdamWOptimizer(lr=opt_lr, max_grad_norm=5.0).run(prob, prob.initial_z(), n_steps=n_steps)
    ev = prob.evaluate(res.z)
    sim_eeg = np.asarray(ev.outputs[0][1], dtype=np.float64)[:, 0, :, 0]
    sim_eeg = sim_eeg - np.mean(sim_eeg[:50], axis=0, keepdims=True)
    ch_rs = [
        float(stats.pearsonr(emp[:, c], sim_eeg[:, c]).statistic)
        for c in range(emp.shape[1])
        if np.std(emp[:, c]) > 1e-8 and np.std(sim_eeg[:, c]) > 1e-8
    ]
    # Rebuild re-normalized symmetric log-transformed SC for physiological Stage-2 sweeps
    mult = np.asarray(res.params["ctx.intra.weights"], dtype=np.float64).ravel()
    w_raw = sc_csr.copy()
    w_raw.data = w_raw.data * np.maximum(mult, 0.0)
    w_opt_norm = _renorm_log_sym(w_raw.toarray())
    return {
        "sub_idx": int(sub_idx),
        "emp_eeg": emp,
        "sim_eeg": sim_eeg,
        "loss_hist": np.asarray(res.history_loss, dtype=np.float64),
        "pcc_mean": float(np.mean(ch_rs)) if ch_rs else 0.0,
        "gmfa_pcc": float(stats.pearsonr(compute_gmfa(emp), compute_gmfa(sim_eeg)).statistic),
        "w_opt_norm": w_opt_norm,
        "q_con_mean": float(np.mean(res.params["ctx.q_con"])),
        "stim_scale": float(np.asarray(res.params["ctx.stim.0.scale"]).ravel()[0]),
    }


def run_fig1_workflow_and_optimization(
    data: Dict[str, object],
    subject_indices: Sequence[int] = COHORT_SUBJECT_INDICES,
    n_steps: int = 12,
    lr: float = 0.02,
) -> Dict[str, object]:
    """Optimize sparse Schaefer-200 SCs across the healthy subject cohort (Fig. 1)."""
    t0 = time.perf_counter()
    subjects = [_optimize_single_subject(data, idx, n_steps=n_steps, lr=lr) for idx in subject_indices]
    elapsed = time.perf_counter() - t0

    # Example sub-15 (index 14) low / default / high b waveforms for Fig. 1G–J
    # Use the same sub-Hopf midpoint (q_con=0.016, g_cou=0.008) as Stage-2/Fig. 5
    # so Fig. 1 waveforms share the same damped baseline regime as Figs. 2–5.
    ex_sub = next((s for s in subjects if s["sub_idx"] == 14), subjects[0])
    q_mid = 0.5 * (STAGE2_Q_RANGE[0] + STAGE2_Q_RANGE[1])
    g_mid = 0.5 * (STAGE2_G_RANGE[0] + STAGE2_G_RANGE[1])
    sim_ex = _build_mosaic_sim(
        ex_sub["w_opt_norm"],
        data["tract_lengths"],
        data["stim_weights"],
        q_con=q_mid,
        g_cou=g_mid,
        sim_len=SWEEP_SIM_LEN_MS,
        onset=SWEEP_ONSET_MS,
        stochastic=True,
        nsig_y4=0.00025,
        seed=15,
    )
    sw_ex = backend.sweep(
        sim_ex, SWEEP_STEPS, params={"ctx.b": np.array([0.025, 0.050, 0.075])},
        device="cpu-openmp", initial_states=[_default_x0(200)], seed=15,
    )
    v_ex = np.asarray(sw_ex.tavg["ctx"], dtype=np.float64)[:, SWEEP_SLICE, 0, :, 0]
    eeg_ex = np.einsum("btr,cr->btc", v_ex, DEFAULT_LF_SCALE * np.asarray(data["leadfield"]))
    eeg_ex = eeg_ex - eeg_ex[:, :45, :].mean(axis=1, keepdims=True)
    return {
        "subjects": subjects,
        "example_sub": ex_sub,
        "example_t_ms": np.arange(-50, 300, dtype=np.float64),
        "example_eeg_b": eeg_ex,
        "example_gmfa_b": compute_gmfa(eeg_ex),
        "mean_pcc": float(np.mean([s["pcc_mean"] for s in subjects])),
        "mean_gmfa_pcc": float(np.mean([s["gmfa_pcc"] for s in subjects])),
        "elapsed_s": float(elapsed),
    }


def _draw_jr_schematic(ax: plt.Axes) -> None:
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")
    pc = mpatches.Polygon([(0.06, 0.50), (0.34, 0.64), (0.34, 0.36)], closed=True, facecolor="#1f2937", edgecolor="#111827", lw=1.2)
    ein = mpatches.Ellipse((0.68, 0.72), 0.28, 0.20, facecolor="#3f7f9e", edgecolor="#25546c", lw=1.2)
    iin = mpatches.Ellipse((0.68, 0.24), 0.28, 0.20, facecolor=COL_MAGENTA, edgecolor="#8c3668", lw=1.2)
    ax.add_patch(pc); ax.add_patch(ein); ax.add_patch(iin)
    ax.text(0.24, 0.50, "PC", color="white", fontsize=10.5, fontweight="bold", ha="center", va="center")
    ax.text(0.68, 0.72, "EIN", color="white", fontsize=10.5, fontweight="bold", ha="center", va="center")
    ax.text(0.68, 0.24, "IIN", color="white", fontsize=10.5, fontweight="bold", ha="center", va="center")
    kw_exc = dict(arrowstyle="-|>", lw=2.0, color="#3f7f9e", mutation_scale=13)
    kw_inh = dict(arrowstyle="-|>", lw=2.0, color=COL_MAGENTA, mutation_scale=13)
    ax.annotate("", xy=(0.54, 0.74), xytext=(0.28, 0.61), arrowprops={**kw_exc, "connectionstyle": "arc3,rad=-0.20"})
    ax.annotate("", xy=(0.21, 0.58), xytext=(0.55, 0.79), arrowprops={**kw_exc, "connectionstyle": "arc3,rad=0.28"})
    ax.annotate("", xy=(0.54, 0.22), xytext=(0.28, 0.39), arrowprops={**kw_exc, "connectionstyle": "arc3,rad=0.20"})
    ax.annotate("", xy=(0.21, 0.42), xytext=(0.55, 0.17), arrowprops={**kw_inh, "connectionstyle": "arc3,rad=-0.28"})
    ax.text(0.42, 0.675, "$C_1$ (+)", fontsize=8.0, color="#25546c", fontweight="bold", ha="left")
    ax.text(0.28, 0.87, "$C_2$ (+), $a$", fontsize=8.2, color="#25546c", fontweight="bold")
    ax.text(0.42, 0.295, "$C_3$ (+)", fontsize=8.0, color="#25546c", fontweight="bold", ha="left")
    ax.text(0.24, 0.08, "$C_4$ (−), $b$  [altered]", fontsize=8.2, color="#8c3668", fontweight="bold")
    ax.annotate("$q_{sti}$ (TMS)\n+ $q_{cou}$", xy=(0.80, 0.80), xytext=(0.95, 0.98),
                fontsize=7.3, ha="right", va="top", color="#111827",
                arrowprops=dict(arrowstyle="-|>", lw=1.3, color="#111827"))
    ax.set_title("A. Jansen–Rit Microcircuit", fontsize=10, fontweight="bold")


def plot_fig1_workflow(res1: Dict[str, object], data: Dict[str, object]) -> plt.Figure:
    """Reproduce Hofsähs et al. (2026) Figure 1 methodological workflow."""
    fig = plt.figure(figsize=(15.0, 9.8))
    gs = GridSpec(3, 4, height_ratios=[1.15, 1.0, 0.92], hspace=0.50, wspace=0.66)

    _draw_jr_schematic(fig.add_subplot(gs[0, 0]))

    ax_b = fig.add_subplot(gs[0, 1])
    sc_emp = np.asarray(data["sc_norm"], dtype=np.float64)
    im_b = ax_b.imshow(sc_emp, cmap=CMAP_SC, vmin=0.0, vmax=float(np.percentile(sc_emp, 99.5)))
    ax_b.set_title("B. Empirical SC $\\tilde{M}$ (linear)", fontsize=10, fontweight="bold")
    ax_b.set_xlabel("Region", fontsize=8.5); ax_b.set_ylabel("Region", fontsize=8.5)
    cb_b = plt.colorbar(im_b, ax=ax_b, fraction=0.046, pad=0.03)
    cb_b.ax.tick_params(labelsize=7.5)

    ax_c = fig.add_subplot(gs[0, 2])
    ex = res1["example_sub"]
    sc_opt = ex["w_opt_norm"].copy()
    pos = sc_opt[sc_opt > 0.0]
    vmax_c = float(np.percentile(pos, 99.0)) if pos.size else 1.0
    im_c = ax_c.imshow(sc_opt, cmap=CMAP_SC, vmin=0.0, vmax=vmax_c)
    ax_c.set_title(f"C. Optimized SC $M$ (sub-{ex['sub_idx'] + 1:02d}, linear)", fontsize=9.8, fontweight="bold")
    ax_c.set_xlabel("Region", fontsize=8.5); ax_c.set_ylabel("Region", fontsize=8.5)
    cb_c = plt.colorbar(im_c, ax=ax_c, fraction=0.046, pad=0.03)
    cb_c.ax.tick_params(labelsize=7.5)

    ax_d = fig.add_subplot(gs[0, 3])
    sw = np.asarray(data["stim_weights"], dtype=np.float64)
    ax_d.bar(np.arange(len(sw)), sw, width=1.8, color=COL_BLUE, edgecolor=COL_DARK_BLUE, lw=0.4)
    idx_nz = data["stim_indices"]
    ax_d.scatter(idx_nz, sw[idx_nz], color=COL_DARK_MAG, s=26, zorder=4, label=f"{len(idx_nz)} L-M1 parcels")
    ax_d.set_xlim(0, 100)
    ax_d.set_xlabel("Parcel index (left hemi)", fontsize=8.5)
    ax_d.set_ylabel("Normalized E-field", fontsize=8.5)
    ax_d.set_title("D. Virtual Left-M1 TMS", fontsize=10, fontweight="bold")
    ax_d.legend(fontsize=7.6, frameon=True, loc="upper right")
    ax_d.grid(alpha=0.25)

    # Row 2: Empirical vs Fitted TEP & Loss curve
    t_fit = np.arange(-50, 250, dtype=np.float64)
    ax_e = fig.add_subplot(gs[1, 0:2])
    emp_g = compute_gmfa(ex["emp_eeg"])
    sim_g = compute_gmfa(ex["sim_eeg"])
    for ch in range(0, 62, 3):
        ax_e.plot(t_fit, ex["emp_eeg"][:, ch], color="#9ca3af", lw=0.6, alpha=0.55)
    ax_e.plot(t_fit, emp_g, color="#111827", lw=2.1, label="Empirical GMFA")
    ax_e.plot(t_fit, sim_g, color=COL_PURPLE, lw=2.1, ls="--", label=f"Fitted TVB GMFA (r={ex['gmfa_pcc']:.2f})")
    ax_e.axvline(0.0, color="#dc2626", ls="--", lw=1.0, label="Stimulus")
    ax_e.set_xlim(-50, 250)
    ax_e.set_xlabel("Time (ms)", fontsize=8.5); ax_e.set_ylabel("Amplitude / GMFA (µV)", fontsize=8.5)
    ax_e.set_title(f"E. Empirical vs. Fitted TEP (sub-{ex['sub_idx'] + 1:02d}, 62-ch mean PCC={ex['pcc_mean']:.2f})", fontsize=10, fontweight="bold")
    ax_e.legend(fontsize=7.8, loc="upper right", frameon=True)
    ax_e.grid(alpha=0.2)

    ax_loss = fig.add_subplot(gs[1, 2:4])
    sub_cols = cm.cool(np.linspace(0.05, 0.90, max(len(res1["subjects"]), 1)))
    for i_s, s in enumerate(res1["subjects"]):
        lh = s["loss_hist"]
        is_ex = s["sub_idx"] == ex["sub_idx"]
        ax_loss.plot(
            np.arange(1, len(lh) + 1), lh / max(lh[0], 1e-9),
            color=COL_DARK_MAG if is_ex else sub_cols[i_s],
            alpha=1.0 if is_ex else 0.78,
            lw=1.8 if is_ex else 1.05,
            label=f"sub-{s['sub_idx'] + 1:02d}" + (" (ex.)" if is_ex else ""),
            zorder=4 if is_ex else 2,
        )
    ax_loss.set_xlabel("AdamW Step (C++ reverse-mode adjoint)", fontsize=8.5)
    ax_loss.set_ylabel("Normalized MSE Loss", fontsize=8.5)
    ax_loss.set_title(f"F. Cohort Optimization ({len(res1['subjects'])} subjects, {res1['elapsed_s']:.1f} s)", fontsize=10, fontweight="bold")
    ax_loss.legend(fontsize=6.6, ncol=2, frameon=True, loc="upper right")
    ax_loss.grid(alpha=0.25)

    # Row 3: Low / Default / High b TEPs + GMFA comparison
    t_ex = res1["example_t_ms"]
    eegs = res1["example_eeg_b"]
    y_lim = (-float(np.abs(eegs).max()) * 1.12, float(np.abs(eegs).max()) * 1.12)
    specs = [
        (0, CMAP_TRACE_BLUE, "G. Low $b$ (25 s$^{-1}$, sub-Hopf)"),
        (1, CMAP_TRACE_PURPLE, "H. Default $b$ (50 s$^{-1}$, sub-Hopf)"),
        (2, CMAP_TRACE_MAGENTA, "I. High $b$ (75 s$^{-1}$, sub-Hopf)"),
    ]
    for col_i, cmap_i, title_i in specs:
        ax_i = fig.add_subplot(gs[2, col_i])
        _plot_eeg_butterfly(ax_i, t_ex, eegs[col_i], cmap_i, title_i, ylim=y_lim)
        ax_i.set_xlabel("Time (ms)", fontsize=8.5)

    ax_g = fig.add_subplot(gs[2, 3])
    gmfa_ex = res1["example_gmfa_b"]
    ax_g.plot(t_ex, gmfa_ex[0], color=COL_BLUE, lw=2.0, label="Low $b$ (25)")
    ax_g.plot(t_ex, gmfa_ex[1], color=COL_PURPLE, lw=2.0, label="Default $b$ (50)")
    ax_g.plot(t_ex, gmfa_ex[2], color=COL_MAGENTA, lw=2.0, label="High $b$ (75)")
    ax_g.axvline(0.0, color="#111827", ls="--", lw=1.0)
    ax_g.set_xlim(-50, 300)
    ax_g.set_xlabel("Time (ms)", fontsize=8.5); ax_g.set_ylabel("GMFA (µV)", fontsize=8.5)
    ax_g.set_title("J. GMFA Comparison", fontsize=10, fontweight="bold")
    ax_g.legend(fontsize=7.4, frameon=True, loc="upper right")
    ax_g.grid(alpha=0.2)

    fig.suptitle("Hofsähs et al. (2026) Fig. 1 — TVB Virtual TMS Workflow & SC Optimization", fontsize=12.5, fontweight="bold", y=0.99)
    return fig


# ---------------------------------------------------------------------------
# Study 2 & 3 (Figs. 2, 3, 4): 51-point b & C4 sweeps + TEP peaks
# ---------------------------------------------------------------------------

def _sweep_subject_param(
    w_opt: np.ndarray,
    data: Dict[str, object],
    param_key: str,
    values: np.ndarray,
    q_con: float,
    g_cou: float,
    seed: int,
    nsig_y4: float = 0.00025,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run one 51-point ``backend.sweep`` with 600 ms pre-stim settling and [-50, -5) ms baseline subtraction."""
    sim = _build_mosaic_sim(
        w_opt, data["tract_lengths"], data["stim_weights"],
        q_con=q_con, g_cou=g_cou, sim_len=SWEEP_SIM_LEN_MS, onset=SWEEP_ONSET_MS,
        stochastic=True, nsig_y4=nsig_y4, seed=seed,
    )
    sw = backend.sweep(
        sim, SWEEP_STEPS, params={param_key: values}, device="cpu-openmp",
        initial_states=[_default_x0(200)], seed=seed,
    )
    v_all = np.asarray(sw.tavg["ctx"], dtype=np.float64)[:, SWEEP_SLICE, 0, :, 0]  # (51, 350, 200)
    eeg_all = np.einsum("btr,cr->btc", v_all, DEFAULT_LF_SCALE * np.asarray(data["leadfield"]))
    # Subtract per-channel pre-stimulus baseline ([-50, -5) ms -> indices 0:45) so resting DC
    # offset at low inhibitory decay (e.g. b=25 s^-1) does not inflate relative GMFA AUC.
    eeg_all = eeg_all - eeg_all[:, :45, :].mean(axis=1, keepdims=True)
    gmfa_all = compute_gmfa(eeg_all)
    return gmfa_all, eeg_all


def run_fig2_fig3_inhibitory_sweeps(
    res1: Dict[str, object], data: Dict[str, object]
) -> Dict[str, object]:
    """Run 51-point ``b`` and ``C4`` sweeps (-50%..+50%, 2% step) over the cohort."""
    factors = np.round(np.arange(0.50, 1.501, 0.02), 5)
    b_vals_ms = factors * DEFAULT_b
    b_vals_s = factors * 50.0
    c4_vals = factors * DEFAULT_C4
    n_sub = len(res1["subjects"])
    gmfa_b_all = np.zeros((n_sub, 51, 350), dtype=np.float64)
    gmfa_c4_all = np.zeros((n_sub, 51, 350), dtype=np.float64)
    ex_b_eeg, ex_b_gmfa, ex_c4_eeg, ex_c4_gmfa = None, None, None, None
    qs = np.linspace(STAGE2_Q_RANGE[0], STAGE2_Q_RANGE[1], n_sub)
    gs = np.linspace(STAGE2_G_RANGE[0], STAGE2_G_RANGE[1], n_sub)

    t0 = time.perf_counter()
    for i, sub in enumerate(res1["subjects"]):
        sidx = sub["sub_idx"]
        q_s = float(qs[i])
        g_s = float(gs[i])
        # Average 3 seeds per subject to damp stochastic Hopf-boundary spikes near b ~ 40 s^-1.
        b_seeds = [100 + sidx + 1000 * k for k in range(3)]
        c4_seeds = [200 + sidx + 1000 * k for k in range(3)]
        gb_sum, eb_sum = None, None
        for sd in b_seeds:
            g_i, e_i = _sweep_subject_param(sub["w_opt_norm"], data, "ctx.b", b_vals_ms, q_s, g_s, seed=sd, nsig_y4=0.00025)
            gb_sum = g_i if gb_sum is None else gb_sum + g_i
            eb_sum = e_i if eb_sum is None else eb_sum + e_i
        gb, eb = gb_sum / len(b_seeds), eb_sum / len(b_seeds)
        gc_sum, ec_sum = None, None
        for sd in c4_seeds:
            g_i, e_i = _sweep_subject_param(sub["w_opt_norm"], data, "ctx.C4", c4_vals, q_s, g_s, seed=sd, nsig_y4=0.00025)
            gc_sum = g_i if gc_sum is None else gc_sum + g_i
            ec_sum = e_i if ec_sum is None else ec_sum + e_i
        gc, ec = gc_sum / len(c4_seeds), ec_sum / len(c4_seeds)
        gmfa_b_all[i] = gb
        gmfa_c4_all[i] = gc
        if sidx == 7 or (ex_b_eeg is None and i == 0):
            ex_b_eeg = eb[[0, 25, 50]]
            ex_b_gmfa = gb[[0, 25, 50]]
        if sidx == 6 or (ex_c4_eeg is None and i == 0):
            ex_c4_eeg = ec[[11, 25, 50]]
            ex_c4_gmfa = gc[[11, 25, 50]]

    w0, w1 = 50 + GMFA_WINDOW_MS[0], 50 + GMFA_WINDOW_MS[1]
    auc_b = gmfa_b_all[:, :, w0:w1].sum(axis=-1)
    auc_c4 = gmfa_c4_all[:, :, w0:w1].sum(axis=-1)
    rel_b = 100.0 * auc_b / np.maximum(auc_b[:, 25:26], 1e-12)
    rel_c4 = 100.0 * auc_c4 / np.maximum(auc_c4[:, 25:26], 1e-12)
    mean_b, std_b = rel_b.mean(axis=0), rel_b.std(axis=0)
    mean_c4, std_c4 = rel_c4.mean(axis=0), rel_c4.std(axis=0)
    pre_b = gmfa_b_all[:, :, :50]
    pre_c4 = gmfa_c4_all[:, :, :50]
    prestim_stats = {
        "b_mean_uv": pre_b[:, [0, 25, 50], :].mean(axis=(0, 2)),
        "b_drift_uv": np.ptp(pre_b[:, [0, 25, 50], :], axis=2).mean(axis=0),
        "c4_mean_uv": pre_c4[:, [0, 25, 50], :].mean(axis=(0, 2)),
        "c4_drift_uv": np.ptp(pre_c4[:, [0, 25, 50], :], axis=2).mean(axis=0),
        "q_grid": qs,
        "g_grid": gs,
    }
    return {
        "b_vals_s": b_vals_s,
        "c4_vals": c4_vals,
        "factors": factors,
        "gmfa_b_all": gmfa_b_all,
        "gmfa_c4_all": gmfa_c4_all,
        "rel_b": rel_b,
        "rel_c4": rel_c4,
        "mean_b": mean_b,
        "std_b": std_b,
        "mean_c4": mean_c4,
        "std_c4": std_c4,
        "prestim_stats": prestim_stats,
        "reg_b": fit_best_regression(b_vals_s, mean_b),
        "reg_c4": fit_best_regression(c4_vals, mean_c4),
        "t_ms": np.arange(-50, 300, dtype=np.float64),
        "ex_b_eeg": ex_b_eeg,
        "ex_b_gmfa": ex_b_gmfa,
        "ex_c4_eeg": ex_c4_eeg,
        "ex_c4_gmfa": ex_c4_gmfa,
        "elapsed_s": float(time.perf_counter() - t0),
    }


def _fig23_spec(res2: Dict[str, object], is_b: bool) -> Dict[str, object]:
    if is_b:
        return {
            "x": res2["b_vals_s"],
            "mean": res2["mean_b"],
            "std": res2["std_b"],
            "reg": res2["reg_b"],
            "eegs": res2["ex_b_eeg"],
            "gmfas": res2["ex_b_gmfa"],
            "xlabel": "$b$ (s$^{-1}$)",
            "titles": ("B. EEG sub-08, $b$=25 s$^{-1}$", "C. EEG sub-08, $b$=50 s$^{-1}$", "D. EEG sub-08, $b$=75 s$^{-1}$"),
            "legs": ("$b$=25 s$^{-1}$", "$b$=50 s$^{-1}$", "$b$=75 s$^{-1}$"),
            "a_title": "A. Effect of Inhibitory Decay Rate $b$ on Relative TEP GMFA",
            "sup": "Hofsähs et al. (2026) Fig. 2 — Inhibitory Decay Rate $b$ Modulation",
        }
    return {
        "x": res2["c4_vals"],
        "mean": res2["mean_c4"],
        "std": res2["std_c4"],
        "reg": res2["reg_c4"],
        "eegs": res2["ex_c4_eeg"],
        "gmfas": res2["ex_c4_gmfa"],
        "xlabel": "$C_4$",
        "titles": ("B. EEG sub-07, $C_4$=24.3", "C. EEG sub-07, $C_4$=33.75", "D. EEG sub-07, $C_4$=50.625"),
        "legs": ("$C_4$=24.3", "$C_4$=33.75", "$C_4$=50.625"),
        "a_title": "A. Effect of Inhibitory Synapses $C_4$ on Relative TEP GMFA",
        "sup": "Hofsähs et al. (2026) Fig. 3 — Inhibitory Synapses $C_4$ Modulation",
    }


def _plot_fig2_or_3(res2: Dict[str, object], *, is_b: bool) -> plt.Figure:
    spec = _fig23_spec(res2, is_b)
    x, mean, std, reg = spec["x"], spec["mean"], spec["std"], spec["reg"]
    eegs, gmfas, t_ms = spec["eegs"], spec["gmfas"], res2["t_ms"]

    fig = plt.figure(figsize=(13.2, 6.8))
    gs = GridSpec(4, 2, width_ratios=[1.55, 1.0], hspace=0.58, wspace=0.28)
    ax_a = fig.add_subplot(gs[:, 0])
    ax_a.axhline(100.0, color="#6b7280", ls="--", lw=1.6, label="GMFA default (100%)")
    ax_a.plot(x, mean, color="#4b5563", lw=2.0, zorder=3, label="GMFA mean")
    _fill_gradient_band(ax_a, x, mean, std, label="GMFA standard deviation")
    fit_lbl = f"{reg['kind']} Fit\n|r|={reg['r']:.2f}, {_fmt_p(reg['p'])}"
    yhat_plot = np.maximum(reg["yhat"], 0.0)
    ax_a.plot(x, yhat_plot, color="#111827", ls="--", lw=2.6, zorder=4, label=fit_lbl)
    ax_a.set_xlim(float(x[0]), float(x[-1]))
    y_hi = max(float(np.max(mean + std)), float(np.max(yhat_plot)), 120.0)
    ax_a.set_ylim(0.0, y_hi * 1.12)
    ax_a.set_xlabel(spec["xlabel"], fontsize=11.5)
    ax_a.set_ylabel("GMFA (% of default)", fontsize=11.5)
    ax_a.set_title(spec["a_title"], fontsize=11.2, fontweight="bold")
    ax_a.legend(fontsize=8.8, loc="upper right", frameon=True)
    ax_a.grid(alpha=0.25)

    ylim = (-float(np.abs(eegs).max()) * 1.12, float(np.abs(eegs).max()) * 1.12)
    for idx, cmap_i in enumerate((CMAP_TRACE_BLUE, CMAP_TRACE_PURPLE, CMAP_TRACE_MAGENTA)):
        ax_i = fig.add_subplot(gs[idx, 1])
        _plot_eeg_butterfly(ax_i, t_ms, eegs[idx], cmap_i, spec["titles"][idx], show_stim_label=(idx == 0), ylim=ylim)
        if idx < 2:
            ax_i.set_xticklabels([])
    ax_e = fig.add_subplot(gs[3, 1])
    for idx, (col_i, ll) in enumerate(zip((COL_BLUE, COL_PURPLE, COL_MAGENTA), spec["legs"])):
        ax_e.plot(t_ms, gmfas[idx], color=col_i, lw=2.0, label=ll)
    ax_e.axvline(0.0, color="#111827", ls="--", lw=1.0)
    ax_e.set_xlim(-50, 300)
    g_lo = max(0.0, float(np.min(gmfas)) * 0.88)
    g_hi = float(np.max(gmfas)) * 1.28 + 1e-6
    ax_e.set_ylim(g_lo, g_hi)
    ax_e.set_xlabel("Time (ms)", fontsize=9.5)
    ax_e.set_ylabel("GMFA (µV)", fontsize=8.5)
    ax_e.set_title("E. GMFA Comparison", fontsize=9.5)
    ax_e.legend(fontsize=7.3, loc="upper right", frameon=True)
    ax_e.grid(alpha=0.2)

    fig.suptitle(spec["sup"], fontsize=12.2, fontweight="bold", y=0.98)
    return fig


def plot_fig2_b_effect(res2: Dict[str, object]) -> plt.Figure:
    """Reproduce Hofsähs et al. (2026) Figure 2."""
    return _plot_fig2_or_3(res2, is_b=True)


def plot_fig3_c4_effect(res2: Dict[str, object]) -> plt.Figure:
    """Reproduce Hofsähs et al. (2026) Figure 3."""
    return _plot_fig2_or_3(res2, is_b=False)


def extract_fig4_tep_peaks(res2: Dict[str, object]) -> Dict[str, object]:
    """Compute relative GMFA across canonical TEP peaks N45, P60, N100, P185 (Fig. 4)."""
    peaks: Dict[str, Dict[str, object]] = {}
    for name, (t0, t1) in PEAK_WINDOWS_MS:
        i0, i1 = 50 + t0, 50 + t1
        auc_b = res2["gmfa_b_all"][:, :, i0:i1].sum(axis=-1)
        auc_c4 = res2["gmfa_c4_all"][:, :, i0:i1].sum(axis=-1)
        rel_b = 100.0 * auc_b / np.maximum(auc_b[:, 25:26], 1e-12)
        rel_c4 = 100.0 * auc_c4 / np.maximum(auc_c4[:, 25:26], 1e-12)
        mb, sb = rel_b.mean(axis=0), rel_b.std(axis=0)
        mc, sc = rel_c4.mean(axis=0), rel_c4.std(axis=0)
        peaks[name] = {
            "window_ms": (t0, t1),
            "mean_b": mb, "std_b": sb, "reg_b": fit_best_regression(res2["b_vals_s"], mb),
            "mean_c4": mc, "std_c4": sc, "reg_c4": fit_best_regression(res2["c4_vals"], mc),
        }
    return {"b_vals_s": res2["b_vals_s"], "c4_vals": res2["c4_vals"], "peaks": peaks}


def _plot_peak_panel(
    ax: plt.Axes,
    xv: np.ndarray,
    mv: np.ndarray,
    sv: np.ndarray,
    rg: Dict[str, object],
    title: str,
    *,
    ylabel: str = "",
    xlabel: str = "",
    show_base_legend: bool = False,
) -> None:
    ax.axhline(100.0, color="#6b7280", ls=":", lw=1.3, label="Default (100%)" if show_base_legend else None)
    ax.plot(xv, mv, color="#4b5563", lw=1.6, zorder=3)
    _fill_gradient_band(ax, xv, mv, sv, label="±1 SD" if show_base_legend else "")
    lbl = f"{rg['kind']} Fit\n|r|={rg['r']:.2f}, {_fmt_p(rg['p'])}"
    yhat_plot = np.maximum(rg["yhat"], 0.0)
    ax.plot(xv, yhat_plot, color="#111827", ls="--", lw=2.0, zorder=4, label=lbl)
    ax.set_xlim(float(xv[0]), float(xv[-1]))
    y_lo = max(0.0, min(float(np.min(mv - sv)), float(np.min(yhat_plot)), 95.0))
    y_hi = max(float(np.max(mv + sv)), float(np.max(yhat_plot)), 105.0)
    pad = max(0.08 * (y_hi - y_lo), 4.0)
    ax.set_ylim(max(0.0, y_lo - pad), y_hi + pad)
    ax.set_title(title, fontsize=9.8, fontweight="bold")
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9.0)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9.8)
    ax.legend(fontsize=7.3, loc="upper right", frameon=True)
    ax.grid(alpha=0.22)


def plot_fig4_tep_peaks(res4: Dict[str, object]) -> plt.Figure:
    """Reproduce Hofsähs et al. (2026) Figure 4 (4×2 grid for N45, P60, N100, P185)."""
    fig, axes = plt.subplots(4, 2, figsize=(11.8, 10.6))
    bx, cx = res4["b_vals_s"], res4["c4_vals"]
    for row, (name, _) in enumerate(PEAK_WINDOWS_MS):
        info = res4["peaks"][name]
        w_lbl = f"{name} ({info['window_ms'][0]}–{info['window_ms'][1]} ms)"
        _plot_peak_panel(
            axes[row, 0], bx, info["mean_b"], info["std_b"], info["reg_b"],
            f"A{row + 1}. {w_lbl}",
            ylabel=f"{name}\nGMFA (%)",
            xlabel="$b$ (s$^{-1}$)" if row == 3 else "",
            show_base_legend=(row == 0),
        )
        _plot_peak_panel(
            axes[row, 1], cx, info["mean_c4"], info["std_c4"], info["reg_c4"],
            f"B{row + 1}. {w_lbl}",
            xlabel="$C_4$" if row == 3 else "",
        )
    fig.suptitle("Hofsähs et al. (2026) Fig. 4 — Peak-Specific GMFA Alterations (N45, P60, N100, P185)", fontsize=12.0, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.97])
    return fig


# ---------------------------------------------------------------------------
# Study 4 (Supp. Figs. S2, S3, S6): Kernel, Sigmoid, C3 & 2D (b, C4) Grid
# ---------------------------------------------------------------------------

def run_fig5_supplementary_mechanisms(
    res1: Dict[str, object], data: Dict[str, object]
) -> Dict[str, object]:
    """Compute Supplementary S2 (kernel/sigmoid), S6 (C3 sweep), and S3 (2D b×C4 grid)."""
    ex = res1["example_sub"]
    q_mid = 0.5 * (STAGE2_Q_RANGE[0] + STAGE2_Q_RANGE[1])
    g_mid = 0.5 * (STAGE2_G_RANGE[0] + STAGE2_G_RANGE[1])
    sim = _build_mosaic_sim(
        ex["w_opt_norm"], data["tract_lengths"], data["stim_weights"],
        q_con=q_mid, g_cou=g_mid, sim_len=SWEEP_SIM_LEN_MS, onset=SWEEP_ONSET_MS,
        stochastic=True, nsig_y4=0.00025, seed=15,
    )
    x0 = _default_x0(200)
    b0, b1 = int(SWEEP_ONSET_MS) - 50, int(SWEEP_ONSET_MS) - 5
    w0, w1 = int(SWEEP_ONSET_MS) + GMFA_WINDOW_MS[0], int(SWEEP_ONSET_MS) + GMFA_WINDOW_MS[1]

    # Supp. Fig. S6: C3 (PC -> IIN) 51-point sweep averaged over 3 seeds (baseline-subtracted over [-50, -5) ms)
    c3_vals = np.round(np.arange(0.50, 1.501, 0.02), 5) * DEFAULT_C3
    lf_m = DEFAULT_LF_SCALE * np.asarray(data["leadfield"])
    seeds = (15, 1015, 2015)
    rel_c3_sum = np.zeros(len(c3_vals), dtype=np.float64)
    for sd in seeds:
        sim_sd = _build_mosaic_sim(
            ex["w_opt_norm"], data["tract_lengths"], data["stim_weights"],
            q_con=q_mid, g_cou=g_mid, sim_len=SWEEP_SIM_LEN_MS, onset=SWEEP_ONSET_MS,
            stochastic=True, nsig_y4=0.00025, seed=sd,
        )
        sw_c3 = backend.sweep(sim_sd, SWEEP_STEPS, params={"ctx.C3": c3_vals}, device="cpu-openmp", initial_states=[x0], seed=sd)
        v_c3_all = np.asarray(sw_c3.tavg["ctx"], dtype=np.float64)
        t_c3 = v_c3_all[:, w0:w1, 0, :, 0] - v_c3_all[:, b0:b1, 0, :, 0].mean(axis=1, keepdims=True)
        eeg_c3_w = np.einsum("btr,cr->btc", t_c3, lf_m)
        auc_c3 = compute_gmfa(eeg_c3_w).sum(axis=-1)
        rel_c3_sum += 100.0 * auc_c3 / max(float(auc_c3[25]), 1e-12)
    rel_c3 = rel_c3_sum / len(seeds)

    # Supp. Fig. S3: 15×15 simultaneous (b, C4) grid sweep averaged over 3 seeds (baseline-subtracted over [-50, -5) ms)
    fac2d = np.linspace(0.50, 1.50, 15)
    b_grid_ms = fac2d * DEFAULT_b
    c4_grid = fac2d * DEFAULT_C4
    rel_2d_sum = np.zeros((15, 15), dtype=np.float64)
    for sd in seeds:
        sim_sd = _build_mosaic_sim(
            ex["w_opt_norm"], data["tract_lengths"], data["stim_weights"],
            q_con=q_mid, g_cou=g_mid, sim_len=SWEEP_SIM_LEN_MS, onset=SWEEP_ONSET_MS,
            stochastic=True, nsig_y4=0.00025, seed=sd,
        )
        sw_2d = backend.sweep(
            sim_sd, SWEEP_STEPS, params={"ctx.b": b_grid_ms, "ctx.C4": c4_grid},
            grid=True, device="cpu-openmp", initial_states=[x0], seed=sd,
        )
        v_2d_all = np.asarray(sw_2d.tavg["ctx"], dtype=np.float64)
        t_2d = v_2d_all[:, w0:w1, 0, :, 0] - v_2d_all[:, b0:b1, 0, :, 0].mean(axis=1, keepdims=True)
        eeg_2d_w = np.einsum("btr,cr->btc", t_2d, lf_m)
        auc_2d = compute_gmfa(eeg_2d_w).sum(axis=-1).reshape(15, 15)
        rel_2d_sum += 100.0 * auc_2d / max(float(auc_2d[7, 7]), 1e-12)
    rel_2d = rel_2d_sum / len(seeds)

    return {
        "c3_vals": c3_vals,
        "rel_c3": rel_c3,
        "reg_c3": fit_best_regression(c3_vals, rel_c3),
        "b_grid_s": fac2d * 50.0,
        "c4_grid": c4_grid,
        "rel_2d": rel_2d,
        "n_seeds": len(seeds),
    }


def plot_fig5_supplementary_mechanisms(res5: Dict[str, object]) -> plt.Figure:
    """Reproduce Supplementary Figures S2, S6, and S3 in a 2×2 layout."""
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.6))

    # A: IPSP impulse response h_i(t) (Supp. Fig. S2A)
    ax_a = axes[0, 0]
    t_s = np.linspace(0.0, 0.15, 300)
    for b_s, col in ((25.0, COL_BLUE), (50.0, COL_PURPLE), (75.0, COL_MAGENTA)):
        h_t = DEFAULT_B * b_s * t_s * np.exp(-b_s * t_s)
        ax_a.plot(t_s * 1000.0, h_t, color=col, lw=2.2, label=f"$b$={int(b_s)} s$^{{-1}}$ (peak={1000/b_s:.0f} ms)")
    ax_a.set_xlabel("Time (ms)"); ax_a.set_ylabel("IPSP $h_\\iota(t)$ (mV/s)")
    ax_a.set_title("A. Inhibitory Response Kernel (Supp. S2A)", fontsize=10.2, fontweight="bold")
    ax_a.legend(fontsize=8.0, frameon=True); ax_a.grid(alpha=0.25)

    # B: Inhibitory feedback sigmoid C4 * S(C3 * y0) (Supp. Fig. S2B)
    ax_b = axes[0, 1]
    y0 = np.linspace(-0.02, 0.28, 300)
    sigm = 5.0 / (1.0 + np.exp(0.56 * (6.0 - DEFAULT_C3 * y0)))
    for c4_v, col in ((16.875, COL_BLUE), (33.75, COL_PURPLE), (50.625, COL_MAGENTA)):
        ax_b.plot(y0, c4_v * sigm, color=col, lw=2.2, label=f"$C_4$={c4_v:.3f}")
    ax_b.axvline(0.053, color="#111827", ls=":", lw=1.2, label="Op. point $y_0$=0.053")
    ax_b.set_xlabel("PC mean PSP $y_0$ (mV)"); ax_b.set_ylabel("$C_4 S(C_3 y_0)$ (s$^{-1}$)")
    ax_b.set_title("B. Inhibitory Feedback Gain (Supp. S2B)", fontsize=10.2, fontweight="bold")
    ax_b.legend(fontsize=7.6, frameon=True, loc="upper left"); ax_b.grid(alpha=0.25)

    # C: C3 (PC -> IIN) sweep (Supp. Fig. S6)
    ax_c = axes[1, 0]
    c3, rc3, reg3 = res5["c3_vals"], res5["rel_c3"], res5["reg_c3"]
    ax_c.axhline(100.0, color="#6b7280", ls=":", lw=1.4, label="Default (100%)")
    ax_c.plot(c3, rc3, color=COL_BLUE, lw=2.0, label="Simulated GMFA")
    yhat3 = np.maximum(reg3["yhat"], 0.0)
    ax_c.plot(c3, yhat3, color="#111827", ls="--", lw=2.0, label=f"{reg3['kind']} Fit (|r|={reg3['r']:.2f}, {_fmt_p(reg3['p'])})")
    ax_c.set_xlim(float(c3[0]), float(c3[-1]))
    y_top3 = max(float(np.max(rc3)), float(np.max(yhat3)), 120.0)
    ax_c.set_ylim(0.0, y_top3 * 1.28)
    ax_c.set_xlabel("$C_3$ (PC $\\to$ IIN synapses)"); ax_c.set_ylabel("GMFA (% of default)")
    n_sd = int(res5.get("n_seeds", 1))
    ax_c.set_title(f"C. Effect of $C_3$ Alteration (Supp. S6, sub-15, {n_sd} seeds)", fontsize=9.6, fontweight="bold")
    ax_c.legend(fontsize=7.6, frameon=True, loc="upper left"); ax_c.grid(alpha=0.25)

    # D: 2D (b, C4) interaction heatmap (Supp. Fig. S3) — true unclipped vmax
    ax_d = axes[1, 1]
    bg, cg, r2d = res5["b_grid_s"], res5["c4_grid"], res5["rel_2d"]
    vmax = float(np.max(r2d))
    im = ax_d.imshow(
        r2d, origin="lower", aspect="auto", cmap="magma",
        extent=[float(cg[0]), float(cg[-1]), float(bg[0]), float(bg[-1])],
        vmin=float(np.min(r2d)), vmax=vmax,
    )
    ax_d.scatter([DEFAULT_C4], [50.0], color="#22d3ee", edgecolor="black", s=65, zorder=5, label="Default (50, 33.75)")
    ax_d.set_xlabel("$C_4$ (IIN $\\to$ PC synapses)"); ax_d.set_ylabel("$b$ (s$^{-1}$)")
    ax_d.set_title(f"D. Simultaneous $(b, C_4)$ Grid (sub-15, {n_sd} seeds; peak={vmax:.1f}%)", fontsize=9.3, fontweight="bold")
    ax_d.legend(fontsize=7.8, loc="upper right", frameon=True)
    plt.colorbar(im, ax=ax_d, fraction=0.046, pad=0.03, label="GMFA (% of default)")

    fig.suptitle("Hofsähs et al. (2026) Supplementary — Mechanisms, $C_3$ & 2D $(b, C_4)$ Interaction", fontsize=12.0, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    return fig

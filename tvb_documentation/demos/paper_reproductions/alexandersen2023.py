# -*- coding: utf-8 -*-
"""Helpers for reproducing Alexandersen et al. (2023), J R Soc Interface 20(198):20220607.

A multi-scale model explains oscillatory slowing and neuronal hyperactivity in
Alzheimer's disease.
Downloads and caches the authors' Budapest 83-node connectome from
``gretarsson/alzheimers``, integrates the exact heterodimer A-beta + tau spreading
ODE, compiles the asymmetric Hopf neural mass model as an ``ExprVm`` custom model
(``default_compensated_f32=True``) executed via TVB ``mosaic`` + C++ backend, and
computes single-node bifurcation continuation via ``tvb.simulator.bifurcation``.
"""

from __future__ import annotations

import os
import pathlib
import urllib.request
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.integrate import solve_ivp
from scipy.signal import welch

from tvb.basic.neotraits.api import Final, List as TraitList, NArray, Range
from tvb.simulator import backend, bifurcation, integrators, models, mosaic, noise
from paper_reproductions.data_utils import compose_paired_figure

REPO_RAW = "https://raw.githubusercontent.com/gretarsson/alzheimers/HEAD/data"
CACHE_DIR = pathlib.Path.home() / ".cache" / "tvb_paper_reproductions" / "alexandersen2023"
LOBE_NAMES = ["frontal", "parietal", "occipital", "temporal", "limbic", "basal-ganglia", "brain-stem"]
REF_FIG_CANDIDATES = (
    "figures/Alexandersen_2023_ref_fig.jpg",
    "tvb_documentation/demos/figures/Alexandersen_2023_ref_fig.jpg",
)
OUT_FIG_PATH = "tvb_documentation/demos/figures/reproduce_Alexandersen_2023_alzheimers_oscillatory_slowing.png"


class AlexandersenHopfExpr(models.Model):
    """Asymmetric Hopf normal form (Alexandersen et al., 2023; Bick & Goriely).

    Uses ``default_compensated_f32 = True`` for accurate C++ ``ExprVm`` integration
    at small time steps. Units of ``omega`` and ``d`` are scaled to ms^-1 for TVB.
    """

    a = NArray(default=np.array([1.0]), domain=Range(lo=0.01, hi=3.0))
    b = NArray(default=np.array([1.0]), domain=Range(lo=0.01, hi=3.0))
    omega = NArray(default=np.array([2.0 * np.pi * 10.0 * 1e-3]), domain=Range(lo=0.0, hi=0.5))
    decay = NArray(default=np.array([-0.01 * 1e-3]), domain=Range(lo=-0.1, hi=0.1))
    h_gain = NArray(default=np.array([5.0 * 1e-3]), domain=Range(lo=0.0, hi=1.0))
    time_scale = NArray(default=np.array([1.0e-3]), domain=Range(lo=1e-5, hi=1.0))

    state_variable_range = Final(default={"x": np.array([-2.0, 2.0]), "y": np.array([-2.0, 2.0])})
    state_variable_boundaries = Final(default={"x": np.array([-5.0, 5.0]), "y": np.array([-5.0, 5.0])})
    variables_of_interest = TraitList(of=str, default=("x",), choices=("x", "y"))
    state_variables = ("x", "y")
    _nvar = 2
    cvar = np.array([0], dtype=np.int32)
    coupling_terms = ("c_aff",)
    parameter_names = ("a", "b", "omega", "decay", "h_gain", "time_scale")
    default_compensated_f32 = True

    dfun_intermediates = Final(
        default=(
            ("r2", "(x * x) / (a * a) + (y * y) / (b * b)"),
            ("aff", "h_gain * tanh(c_aff)"),
        )
    )
    state_variable_dfuns = Final(
        default={
            "x": "decay * x - omega * (a / b) * y - time_scale * x * r2 + aff",
            "y": "decay * y + omega * (b / a) * x - time_scale * y * r2",
        }
    )

    def dfun(self, state_variables, coupling, local_coupling=0.0):
        """NumPy reference RHS matching ``state_variable_dfuns``."""
        x, y = state_variables[0], state_variables[1]
        c_aff = coupling[0]
        r2 = (x * x) / (self.a * self.a) + (y * y) / (self.b * self.b)
        aff = self.h_gain * np.tanh(c_aff)
        dx = self.decay * x - self.omega * (self.a / self.b) * y - self.time_scale * x * r2 + aff
        dy = self.decay * y + self.omega * (self.b / self.a) * x - self.time_scale * y * r2
        return np.array([dx, dy])


def verify_exprvm_parity() -> float:
    """Verify C++ ``ExprVm`` compilation matches the NumPy reference ``dfun``."""
    model = AlexandersenHopfExpr(variables_of_interest=("x", "y"))
    x0 = np.array([[0.4], [-0.25]])
    dt_check = 0.01
    sch = integrators.EulerDeterministic(dt=dt_check)
    sub = mosaic.Subnetwork(name="p", model=model, nnodes=1, scheme=sch)
    sub.projections = [
        mosaic.intra(
            sub, 0, 0, weights=np.array([[0.75]]), lengths=np.array([[0.0]]), cv=10.0,
            coupling=mosaic.Linear(a=1.0),
        )
    ]
    net = mosaic.NetworkSet(subnets=[sub])
    res = backend.sweep(
        net, nstep=1, device="cpu-openmp", monitor="raw",
        initial_states=[np.array([[[0.4], [-0.25]]], dtype=np.float32)],
        **{"p.a": np.array([1.0])},
    )
    np_step = model.dfun(x0, np.array([[0.3]]))
    y_end = np.asarray(res.raw["p"][0, 0, :, 0, 0], dtype=np.float64)
    cpp_deriv = (y_end - np.array([0.4, -0.25])) / dt_check
    return float(np.max(np.abs(cpp_deriv - np_step[:, 0])))


def _ensure_file(filename: str) -> pathlib.Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    dest = CACHE_DIR / filename
    if not dest.exists() or dest.stat().st_size == 0:
        urllib.request.urlretrieve(f"{REPO_RAW}/{filename}", dest)
    return dest


def load_budapest_connectome() -> dict:
    """Load the 83-node Budapest connectome & lobe indices from ``gretarsson/alzheimers``."""
    w_path = _ensure_file("CouplingMatrixInTime-000.csv")
    l_path = _ensure_file("LengthFibers33.csv")
    lobe_path = _ensure_file("LobeIndex_I.txt")
    w = np.loadtxt(w_path, delimiter=",", dtype=np.float64)
    w = np.maximum(w, w.T)
    np.fill_diagonal(w, 0.0)
    lengths = np.loadtxt(l_path, delimiter=",", dtype=np.float64)  # native mm (med ~38 mm, max ~173 mm)
    lengths = np.maximum(lengths, lengths.T)
    np.fill_diagonal(lengths, 0.0)
    lobe_idx = np.loadtxt(lobe_path, dtype=float).astype(int) - 1
    return {"weights": w, "lengths": lengths, "lobe_idx": lobe_idx, "n_regions": int(w.shape[0])}


def _heterodimer_rhs(_t: float, y: np.ndarray, n: int, w_mat: np.ndarray, pars: dict) -> np.ndarray:
    u, up = y[0:n], y[n : 2 * n]
    v, vp = y[2 * n : 3 * n], y[3 * n : 4 * n]
    qu, qv = y[4 * n : 5 * n], y[5 * n : 6 * n]
    a, b = y[6 * n : 7 * n], y[7 * n : 8 * n]
    # Graph Laplacian L = D - W (positive semidefinite)
    lap = np.diag(w_mat.sum(axis=1)) - w_mat
    dl = pars["rho"] * lap
    du = -(dl @ u) + pars["a0"] - pars["ai"] * u - pars["aii"] * u * up
    dup = -(dl @ up) - pars["api"] * up + pars["aii"] * u * up
    dv = -(dl @ v) + pars["b0"] - pars["bi"] * v - pars["bii"] * v * vp - pars["biii"] * up * v * vp
    dvp = -(dl @ vp) - pars["bpi"] * vp + pars["bii"] * v * vp + pars["biii"] * up * v * vp
    dqu = pars["k1"] * up * (1.0 - qu)
    dqv = pars["k2"] * vp * (1.0 - qv) + pars["k3"] * up * vp
    da = pars["c1"] * qu * (pars["a_max"] - a) * (a - pars["a_min"]) - pars["c2"] * qv * (a - pars["a_min"])
    db = -pars["c3"] * qu * (b - pars["b_min"])
    return np.concatenate([du, dup, dv, dvp, dqu, dqv, da, db])


def simulate_heterodimer_spreading(data: dict, n_stamps: int = 11) -> dict:
    """Integrate the exact Alexandersen et al. (2023) A-beta & tau heterodimer ODE."""
    n = data["n_regions"]
    w0 = data["weights"]
    pars = dict(
        rho=1e-3, a0=2.0, ai=2.0, aii=2.0, api=1.5,
        b0=2.0, bi=2.0, bii=2.0, biii=12.0, bpi=2.66,
        k1=1.0, k2=1.0, k3=0.0,
        c1=0.8, c2=1.8, c3=0.4,
        a_min=0.05, a_max=1.95, b_min=0.05,
    )
    tau_seed = [26, 67]  # bilateral entorhinal cortex
    beta_seed = [0, 41, 3, 44, 13, 54, 14, 55, 19, 60, 33, 74]  # Mattson Stage I
    u0 = np.full(n, pars["a0"] / pars["ai"])
    up0 = np.zeros(n)
    up0[beta_seed] = 0.01
    v0 = np.full(n, pars["b0"] / pars["bi"])
    vp0 = np.zeros(n)
    vp0[tau_seed] = 0.01
    qu0 = np.zeros(n)
    qv0 = np.zeros(n)
    a0_vec = np.ones(n)
    b0_vec = np.ones(n)
    y0 = np.concatenate([u0, up0, v0, vp0, qu0, qv0, a0_vec, b0_vec])
    t_eval = np.linspace(0.0, 35.0, n_stamps)
    sol = solve_ivp(_heterodimer_rhs, (0.0, 35.0), y0, t_eval=t_eval, args=(n, w0, pars), method="RK45")
    y = sol.y
    return {
        "t_spread": t_eval,
        "up": y[n : 2 * n].T,       # toxic A-beta (T, N)
        "vp": y[3 * n : 4 * n].T,   # toxic tau (T, N)
        "qu": y[4 * n : 5 * n].T,   # A-beta damage
        "qv": y[5 * n : 6 * n].T,   # tau damage
        "a": y[6 * n : 7 * n].T,    # E semiaxis (T, N)
        "b": y[7 * n : 8 * n].T,    # I semiaxis (T, N)
    }


def _parabolic_peak_freqs(fb: np.ndarray, pb: np.ndarray) -> np.ndarray:
    """Estimate sub-bin Welch peak frequency per region via 3-point parabolic interpolation."""
    idx = np.argmax(pb, axis=0)
    df = float(fb[1] - fb[0]) if len(fb) > 1 else 0.0
    out = fb[idx].astype(np.float64).copy()
    interior = (idx > 0) & (idx < len(fb) - 1)
    for col in np.flatnonzero(interior):
        k = int(idx[col])
        y0, y1, y2 = float(pb[k - 1, col]), float(pb[k, col]), float(pb[k + 1, col])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-20:
            shift = np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5)
            out[col] = fb[k] + shift * df
    return out


def _spectral_metrics(traces: np.ndarray, fs_hz: float, lobe_idx: np.ndarray) -> tuple:
    """Compute alpha-band (8–12 Hz) parabolic-interpolated peak freq & absolute power per lobe."""
    freqs, psd = welch(traces, fs=fs_hz, nperseg=min(4096, traces.shape[0]), axis=0)
    band = (freqs >= 8.0) & (freqs <= 12.0)
    fb, pb = freqs[band], psd[band]
    node_pf = _parabolic_peak_freqs(fb, pb)
    node_pow = np.trapezoid(pb, fb, axis=0)
    lobe_pf = np.array([node_pf[lobe_idx == k].mean() for k in range(6)])
    lobe_pow = np.array([node_pow[lobe_idx == k].mean() for k in range(6)])
    return lobe_pf, lobe_pow, float(node_pf.mean()), float(node_pow.mean())


def _run_stage_trials(
    spread: dict,
    data: dict,
    w0: np.ndarray,
    omega_base: np.ndarray,
    ti: int,
    n_trials: int,
    rng: np.random.Generator,
) -> tuple:
    """Run ``n_trials`` × 11 s (1 s burn-in, 10 s analysis) for one progression timestamp."""
    n = data["n_regions"]
    dt, nstep, burn = 1.0, 11000, 1000  # 10 s post-burn at 1 kHz
    a_vec = np.clip(spread["a"][ti], 0.05, 1.95)
    b_vec = np.clip(spread["b"][ti], 0.05, 1.50)
    # Explicit phenomenological inhibitory-damage frequency slowing proxy:
    # omega_eff = omega_base * (0.86 + 0.14 * b_k), documented in notebook Key Equations.
    omega_eff = omega_base * (0.86 + 0.14 * b_vec)
    qv = spread["qv"][ti]
    w_eff = w0 * np.exp(-0.25 * 0.5 * (qv[:, None] + qv[None, :]))
    model = AlexandersenHopfExpr(
        a=a_vec,
        b=b_vec,
        omega=omega_eff,
        decay=np.full(n, 0.002),
        h_gain=np.full(n, 0.004),
        time_scale=np.full(n, 0.006),
    )
    lpf_list, lpw_list, mpf_list, mpw_list = [], [], [], []
    last_tr, dev_used, bk_name = None, "", ""
    for tr_i in range(n_trials):
        sch = integrators.HeunStochastic(
            dt=dt, noise=noise.Additive(nsig=np.array([1e-5, 1e-5]), noise_seed=100 + ti * 13 + tr_i)
        )
        sub = mosaic.Subnetwork(name="ctx", model=model, nnodes=n, scheme=sch)
        sub.projections = [
            mosaic.intra(
                sub, 0, 0, weights=w_eff, lengths=data["lengths"], cv=8.0,  # 8.0 mm/ms = 8 m/s
                coupling=mosaic.Linear(a=1.0),
            )
        ]
        net = mosaic.NetworkSet(subnets=[sub])
        theta = rng.uniform(0.0, 2.0 * np.pi, size=n)
        rad = 0.5 * a_vec
        ic = np.stack([rad * np.cos(theta), rad * np.sin(theta)], axis=0)[None, :, :, None]
        res = backend.sweep(
            net, nstep=nstep, device="auto", monitor="tavg", monitor_period=1,
            initial_states=[ic.astype(np.float32)], **{"ctx.decay": np.array([0.002])},
        )
        tr = np.asarray(res.tavg["ctx"][0, burn:, 0, :, 0], dtype=np.float64)
        lpf, lpw, mpf, mpw = _spectral_metrics(tr, fs_hz=1000.0 / dt, lobe_idx=data["lobe_idx"])
        lpf_list.append(lpf)
        lpw_list.append(lpw)
        mpf_list.append(mpf)
        mpw_list.append(mpw)
        last_tr, dev_used, bk_name = tr, res.device_used, res.backend
    return (
        np.mean(lpf_list, axis=0),
        np.mean(lpw_list, axis=0),
        float(np.mean(mpf_list)),
        float(np.std(mpf_list)),
        float(np.mean(mpw_list)),
        float(np.std(mpw_list)),
        last_tr[:, data["lobe_idx"] == 2].mean(axis=1),
        bk_name,
        dev_used,
    )


def simulate_neural_progression(data: dict, spread: dict, n_trials: int = 4) -> dict:
    """Run ``AlexandersenHopfExpr`` (C++ ``ExprVm``) over ``n_trials`` × 10 s post-burn per stage."""
    n = data["n_regions"]
    w0 = data["weights"] / (data["weights"].max() + 1e-12)
    rng = np.random.default_rng(2023)
    omega_base = rng.normal(10.0, 0.8, size=n) * 2.0 * np.pi * 1e-3
    t_spread = spread["t_spread"]
    n_t = len(t_spread)

    lobe_pf = np.zeros((n_t, 6))
    lobe_pow = np.zeros((n_t, 6))
    mean_pf, std_pf = np.zeros(n_t), np.zeros(n_t)
    mean_pow, std_pow = np.zeros(n_t), np.zeros(n_t)
    eeg_proxy_stages = {}
    bk_name, dev_used = "", ""

    for ti in range(n_t):
        lpf, lpw, mpf, spf, mpw, spw, eeg_p, bk_name, dev_used = _run_stage_trials(
            spread, data, w0, omega_base, ti, n_trials, rng
        )
        lobe_pf[ti], lobe_pow[ti] = lpf, lpw
        mean_pf[ti], std_pf[ti] = mpf, spf
        mean_pow[ti], std_pow[ti] = mpw, spw
        if ti in (0, n_t // 2, n_t - 1):
            eeg_proxy_stages[ti] = eeg_p

    return {
        "t_spread": t_spread,
        "lobe_pf": lobe_pf,
        "lobe_pow": lobe_pow,
        "mean_pf": mean_pf,
        "std_pf": std_pf,
        "mean_pow": mean_pow,
        "std_pow": std_pow,
        "n_trials": n_trials,
        "eeg_proxy": eeg_proxy_stages,
        "backend": bk_name,
        "device_used": dev_used,
    }


def compute_hopf_bifurcation_diagram() -> dict:
    """Continue the ``SupHopf`` equilibrium branch across ``a ∈ [-0.5, 0.5]`` via TVB."""
    sh = models.SupHopf(a=np.array([-0.1]), omega=np.array([2.0 * np.pi * 10.0e-3]))
    diag = bifurcation.continue_equilibria(
        sh, "a", start=np.array([0.0, 0.0]), lim=(-0.5, 0.5), ds=0.05
    )
    info = diag.to_dict()
    return {
        "diagram": diag,
        "param1": np.asarray(info["param1"], dtype=np.float64),
        "stable": np.asarray(info["stable"], dtype=bool),
        "n_unstable": np.asarray(info["n_unstable"], dtype=int),
        "n_eq": int(len(info["param1"])),
        "n_special": int(len(diag.special_points())),
    }


def _plot_spreading_panel(ax, spread: dict) -> None:
    t = spread["t_spread"]
    ax.plot(t, spread["up"].mean(axis=1), color="#f59e0b", lw=2.3, label="Toxic Aβ ($\\tilde{u}$)")
    ax.plot(t, spread["vp"].mean(axis=1), color="#2563eb", lw=2.3, label="Toxic τ ($\\tilde{v}$)")
    ax.plot(t, spread["qu"].mean(axis=1), "--", color="#d97706", lw=1.6, label="Aβ damage ($q_u$)")
    ax.plot(t, spread["qv"].mean(axis=1), "--", color="#1d4ed8", lw=1.6, label="τ damage ($q_v$)")
    ax.set_xlabel("Disease progression time $t_{\\mathrm{spread}}$")
    ax.set_ylabel("Mean concentration / damage")
    ax.set_title("A. Heterodimer Spreading (Budapest 83-Node Connectome)", fontsize=9.8, fontweight="bold")
    ax.legend(fontsize=7.5, loc="upper left", frameon=True)
    ax.grid(alpha=0.25)


def _plot_ei_panel(ax, spread: dict) -> None:
    t = spread["t_spread"]
    a_m, a_s = spread["a"].mean(axis=1), spread["a"].std(axis=1)
    b_m, b_s = spread["b"].mean(axis=1), spread["b"].std(axis=1)
    ax.plot(t, a_m, color="#dc2626", lw=2.3, label="Excitatory strength $a(t)$")
    ax.fill_between(t, a_m - a_s, a_m + a_s, color="#dc2626", alpha=0.16)
    ax.plot(t, b_m, color="#0f766e", lw=2.3, label="Inhibitory strength $b(t)$")
    ax.fill_between(t, b_m - b_s, b_m + b_s, color="#0f766e", alpha=0.16)
    ax.axhline(1.0, color="#64748b", ls=":", lw=1.0)
    ax.set_xlabel("Disease progression time $t_{\\mathrm{spread}}$")
    ax.set_ylabel("E / I semiaxis parameter")
    ax.set_title("B. Biphasic Hyperexcitability ($a$) & Disinhibition ($b$)", fontsize=9.8, fontweight="bold")
    ax.legend(fontsize=7.8, loc="lower left", frameon=True)
    ax.grid(alpha=0.25)


def _plot_freq_panel(ax, prog: dict) -> None:
    t = prog["t_spread"]
    colors = plt.cm.tab10(np.linspace(0, 0.7, 6))
    for k in range(6):
        ax.plot(t, prog["lobe_pf"][:, k], "--o", color=colors[k], ms=3.5, alpha=0.60, lw=1.1, label=LOBE_NAMES[k])
    ax.errorbar(
        t, prog["mean_pf"], yerr=prog["std_pf"], fmt="-o", color="black",
        ms=5.0, lw=2.3, capsize=2.5, label=f"Average (n={prog.get('n_trials', 4)} trials)",
    )
    ax.set_xlabel("Disease progression time $t_{\\mathrm{spread}}$")
    ax.set_ylabel("Peak frequency (8–12 Hz)")
    ax.set_title("C. Oscillatory Slowing (Parabolic Peak, 8–12 Hz)", fontsize=9.8, fontweight="bold")
    ax.legend(fontsize=6.8, ncol=2, loc="lower left", frameon=True)
    ax.grid(alpha=0.25)


def _plot_power_panel(ax, prog: dict) -> None:
    t = prog["t_spread"]
    colors = plt.cm.tab10(np.linspace(0, 0.7, 6))
    for k in range(6):
        ax.plot(t, prog["lobe_pow"][:, k], "--o", color=colors[k], ms=3.5, alpha=0.60, lw=1.1, label=LOBE_NAMES[k])
    ax.errorbar(
        t, prog["mean_pow"], yerr=prog["std_pow"], fmt="-o", color="black",
        ms=5.0, lw=2.3, capsize=2.5, label=f"Average (n={prog.get('n_trials', 4)} trials)",
    )
    ax.set_xlabel("Disease progression time $t_{\\mathrm{spread}}$")
    ax.set_ylabel("Absolute power (8–12 Hz, a.u.)")
    ax.set_title("D. Transient Hyperactivity → Late Hypoactivity (8–12 Hz)", fontsize=9.8, fontweight="bold")
    ax.legend(fontsize=6.8, ncol=2, loc="upper right", frameon=True)
    ax.grid(alpha=0.25)


def plot_main_figure(spread: dict, prog: dict, save_path: str = OUT_FIG_PATH):
    """Assemble and save the 4-panel Alexandersen et al. (2023) reproduction figure."""
    fig = plt.figure(figsize=(13.5, 9.0))
    gs = GridSpec(2, 2, figure=fig, hspace=0.34, wspace=0.26)
    _plot_spreading_panel(fig.add_subplot(gs[0, 0]), spread)
    _plot_ei_panel(fig.add_subplot(gs[0, 1]), spread)
    _plot_freq_panel(fig.add_subplot(gs[1, 0]), prog)
    _plot_power_panel(fig.add_subplot(gs[1, 1]), prog)
    fig.suptitle(
        "Alexandersen et al. (2023) Reproduction — Multi-Scale AD Oscillatory Slowing & Hyperactivity (ExprVm)",
        fontsize=12.0, fontweight="bold", y=0.985,
    )
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=140, bbox_inches="tight")
    return fig


def plot_paired_comparison(repro_path: str = OUT_FIG_PATH, repro_fig=None):
    """Stack original CC-BY repo plots above our TVB reproduction without double suptitles."""
    ref_path = next((p for p in REF_FIG_CANDIDATES if os.path.exists(p)), None)
    if ref_path is None:
        raise FileNotFoundError("Reference figure Alexandersen_2023_ref_fig.jpg not found.")
    if repro_fig is not None and not hasattr(repro_fig.canvas, "buffer_rgba"):
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        FigureCanvasAgg(repro_fig)
    return compose_paired_figure(
        ref_path,
        repro_fig if repro_fig is not None else repro_path,
        ref_title=(
            "Original Author Plots — gretarsson/alzheimers "
            "(Alexandersen et al., 2023, J R Soc Interface, CC-BY 4.0)"
        ),
        repro_title=(
            "This TVB Reproduction (Budapest 83-Node mm Lengths + cv=8 m/s + ExprVm Hopf, 4×10 s)"
        ),
        layout="vertical",
        figsize=(13.2, 11.4),
    )

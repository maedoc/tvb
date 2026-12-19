# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.8
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Reproducing Just, Mercadal & Ruffini (2026): Nonlinear Frequency Mixing & Infra-Slow Oscillations
#
# *"Nonlinear frequency mixing as a mechanism for the generation of infra-slow
# oscillations in coupled neural mass models"*
# — Alex Just, Borja Mercadal & Giulio Ruffini (bioRxiv, Dec 3, 2026,
# [doi:10.64898/2026.12.02.770783](https://doi.org/10.64898/2026.12.02.770783)).
#
# This notebook reproduces all **6 main figures (Figs. 1–6)** plus **Fig. B.1** of
# the paper using **deterministic, delay-free, noise-free Jansen–Rit** columns
# executed in parallel on TVB's C++17 `ExprVm` / `mosaic.sweep` engine:
#
# - **Fig. 1**: Analytic population sigmoid as an infra-slow demodulator
#   (two-tone beating input, 2D intermodulation lattice $\Lambda$, low-pass BOLD
#   proxy vs. beat-squared envelope BLP).
# - **Fig. B.1**: Monotonic dependence of the autonomous Jansen–Rit limit-cycle
#   frequency $f_{\mathrm{JR}}(p)$ on constant drive $p \in [200, 300]\;\mathrm{s^{-1}}$
#   ($10.86 \to 11.14\;\mathrm{Hz}$).
# - **Fig. 2**: Forced single Jansen–Rit column under constant drive, detuned
#   weak forcing ($f_{\mathrm{ext}} = 10.00\;\mathrm{Hz}$), and near-resonant weak
#   forcing ($f_{\mathrm{ext}} = 10.65\;\mathrm{Hz}$) with Balloon–Windkessel BOLD.
# - **Fig. 3**: Global spectral structure of the forced column: (A) weak forcing
#   $A_{\mathrm{ext}} = 1\;\mathrm{s^{-1}}$, (B) 1:1 Arnold tongue & ISB zoom,
#   (C) strong forcing $A_{\mathrm{ext}} = 190\;\mathrm{s^{-1}}$ (subharmonics).
# - **Fig. 4**: Two **unidirectionally** coupled Jansen–Rit columns (Goldilocks
#   regime, large detuning, entrained regime, and 2D $(G, \Delta P)$ map).
# - **Fig. 5**: Two **bidirectionally** coupled Jansen–Rit columns (2D
#   $(G, \Delta P)$ map + 1D sweeps of $\Delta P$ at $G=1$ and $G$ at
#   $\Delta P = 13\;\mathrm{s^{-1}}$ with spectrograms, BOLD power, and PLV).
# - **Fig. 6**: Whole-brain delay-free, noise-free Jansen–Rit network — 2D
#   $(G, \Delta P)$ maps of mean BOLD power, alpha-band spectral entropy,
#   metastability $\sigma_R$, and mean Kuramoto $\langle R \rangle$, plus node
#   and network-mean PSDs at operating points (I–IV).
#
# > **Connectome note**: The paper uses TVB's default 76-region CoCoMac connectome
# > (`connectivity_76.zip`) minus its 2 disconnected corpus callosum regions
# > (74 nodes). If `tvb_data` is installed this notebook loads `connectivity_76.zip`
# > directly; otherwise it falls back cleanly to TVB's bundled
# > `data/hcp_84_connectome.npz` (84 regions, zero-delay, row-normalized).

# %% [markdown]
# ## 0. Setup, Parameters & Helpers (Tables B.1, D.1, E.1)

# %%
import os
import pathlib
import time

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt, welch

from tvb.basic.neotraits.api import Final, List, NArray, Range
from tvb.simulator import integrators, models, monitors
from tvb.simulator.backend import has_cpp, sweep
from tvb.simulator.backend.cpp import ir_adapters
from tvb.simulator.mosaic import (
    Linear,
    NetworkSet,
    SigmoidalJansenRit,
    Subnetwork,
    inter,
    intra,
)

if not has_cpp():
    raise RuntimeError("This demo requires TVB's compiled C++ backend (has_cpp() == True).")

plt.rcParams.update(
    {
        "figure.dpi": 115,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9.5,
    }
)

_BASE_DIR = (
    pathlib.Path(__file__).resolve().parent
    if "__file__" in globals()
    else (
        pathlib.Path("tvb_documentation/demos")
        if pathlib.Path("tvb_documentation/demos/data/hcp_84_connectome.npz").exists()
        else pathlib.Path(".")
    )
)
_FIG_DIR = _BASE_DIR / "figures"
_FIG_DIR.mkdir(parents=True, exist_ok=True)

# Paper Table E.1 uses fs = 256 Hz (dt = 1000/256 ms) with zero delays & zero noise.
QUICK_RUN = os.environ.get("QUICK_RUN", "0") == "1"
FS_HZ = 256.0
DT_MS = 1000.0 / FS_HZ  # 3.90625 ms (exact fs = 256 Hz)

# Canonical Jansen–Rit parameters (Table B.1, TVB ms units)
JR_A = 3.25
JR_B = 22.0
JR_a = 0.1      # 100 s^-1
JR_b = 0.05     # 50 s^-1
JR_C1 = 135.0
JR_C2 = 108.0   # 0.8 * 135
JR_C3 = 33.75   # 0.25 * 135
JR_C4 = 33.75   # 0.25 * 135
JR_E0 = 0.0025  # half max firing rate = 2.5 s^-1 (TVB multiplies by 2 -> 5 s^-1)
JR_V0 = 6.0
JR_R = 0.56


def jr_sigmoid_s(v):
    """Jansen–Rit sigmoid in s^-1 (Eq. 3, Table B.1)."""
    return 5.0 / (1.0 + np.exp(JR_R * (JR_V0 - v)))


class BalloonWindkesselAppD(models.Model):
    """Exact Appendix D (Eqs. D.1–D.4, Table D.1) as a second mosaic ``Subnetwork``.

    Coupled from the neural subnet via two zero-delay ``inter`` projections:
      - ``y0_in``   <- ``neural.y0`` (identity; local excitatory feedback C2 * σ(C1 * y0))
      - ``c_net_s`` <- ``G * W @ σ(y1 - y2)`` in s^-1 (SigmoidalJansenRit, cmax=5.0)
    """

    p_bar = NArray(default=np.array([250.0]), domain=Range(lo=50.0, hi=500.0, step=1.0))
    dP = NArray(default=np.array([0.0]), domain=Range(lo=0.0, hi=100.0, step=1.0))
    u_het = NArray(default=np.array([0.0]), domain=Range(lo=-1.0, hi=1.0, step=0.01))
    X0_est = NArray(default=np.array([750.0]), domain=Range(lo=100.0, hi=2000.0, step=10.0))
    gamma_bw = NArray(default=np.array([0.41]))
    kappa_bw = NArray(default=np.array([0.65]))
    tau_bw = NArray(default=np.array([0.98]))
    alpha_bw = NArray(default=np.array([0.32]))
    E0_bw = NArray(default=np.array([0.4]))

    state_variables = ("s_bw", "f_bw", "v_bw", "q_bw")
    _nvar = 4
    cvar = np.array([0, 1], dtype=np.int32)
    coupling_terms = Final(default=["y0_in", "c_net_s"])
    parameter_names = List(
        of=str,
        default="p_bar dP u_het X0_est gamma_bw kappa_bw tau_bw alpha_bw E0_bw".split(),
    )
    state_variable_dfuns = Final(
        default={
            "s_bw": "1e-3 * ((((p_bar + dP * u_het) + c_net_s + 108.0 * (5.0 / (1.0 + exp(0.56 * (6.0 - 135.0 * y0_in))))) / max(X0_est, 1e-6) - 1.0) - kappa_bw * (s_bw - 1.0) - gamma_bw * (f_bw - 1.0))",
            "f_bw": "1e-3 * (s_bw - 1.0)",
            "v_bw": "1e-3 / tau_bw * (f_bw - pow(max(v_bw, 1e-4), 1.0 / alpha_bw))",
            "q_bw": "1e-3 / tau_bw * (max(f_bw, 1e-4) * (1.0 - exp(log(1.0 - E0_bw) / max(f_bw, 1e-4))) / E0_bw - pow(max(v_bw, 1e-4), 1.0 / alpha_bw - 1.0) * q_bw)",
        }
    )
    variables_of_interest = List(of=str, choices=state_variables, default=("v_bw", "q_bw"))
    state_variable_range = Final(default={k: np.array([0.5, 2.0]) for k in state_variables})

    def dfun(self, state_variables, coupling, local_coupling=0.0):
        s, f, v, q = state_variables
        y0_in, c_net_s = coupling[0, :], coupling[1, :]
        X_exc = (self.p_bar + self.dP * self.u_het) + c_net_s + 108.0 * jr_sigmoid_s(135.0 * y0_in)
        xn = X_exc / np.maximum(self.X0_est, 1e-6)
        fs = np.maximum(f, 1e-4)
        vs = np.maximum(v, 1e-4)
        v_out = vs ** (1.0 / self.alpha_bw)
        d = np.empty_like(state_variables)
        d[0] = 1e-3 * ((xn - 1.0) - self.kappa_bw * (s - 1.0) - self.gamma_bw * (f - 1.0))
        d[1] = 1e-3 * (s - 1.0)
        d[2] = 1e-3 / self.tau_bw * (f - v_out)
        d[3] = 1e-3 / self.tau_bw * (fs * (1.0 - (1.0 - self.E0_bw) ** (1.0 / fs)) / self.E0_bw - v_out * q / vs)
        return d


class ForcedBalloonWindkesselAppD(models.Model):
    """Appendix D Balloon–Windkessel subnet for the forced single JR column (Figs. 2, 3B).

    Coupled via two ``inter`` projections from ``col``:
      - ``y0_in``    <- ``col.y0`` (identity)
      - ``c_osc_in`` <- ``col.c_osc`` (identity, unit-amplitude cosine carrier)
    """

    p_bar = NArray(default=np.array([200.0]), domain=Range(lo=50.0, hi=500.0, step=1.0))
    A_ext = NArray(default=np.array([0.0]), domain=Range(lo=0.0, hi=300.0, step=1.0))
    X0_est = NArray(default=np.array([620.0]), domain=Range(lo=100.0, hi=2000.0, step=10.0))
    gamma_bw = NArray(default=np.array([0.41]))
    kappa_bw = NArray(default=np.array([0.65]))
    tau_bw = NArray(default=np.array([0.98]))
    alpha_bw = NArray(default=np.array([0.32]))
    E0_bw = NArray(default=np.array([0.4]))

    state_variables = ("s_bw", "f_bw", "v_bw", "q_bw")
    _nvar = 4
    cvar = np.array([0, 1], dtype=np.int32)
    coupling_terms = Final(default=["y0_in", "c_osc_in"])
    parameter_names = List(
        of=str,
        default="p_bar A_ext X0_est gamma_bw kappa_bw tau_bw alpha_bw E0_bw".split(),
    )
    state_variable_dfuns = Final(
        default={
            "s_bw": "1e-3 * (((p_bar + A_ext * c_osc_in + 108.0 * (5.0 / (1.0 + exp(0.56 * (6.0 - 135.0 * y0_in))))) / max(X0_est, 1e-6) - 1.0) - kappa_bw * (s_bw - 1.0) - gamma_bw * (f_bw - 1.0))",
            "f_bw": "1e-3 * (s_bw - 1.0)",
            "v_bw": "1e-3 / tau_bw * (f_bw - pow(max(v_bw, 1e-4), 1.0 / alpha_bw))",
            "q_bw": "1e-3 / tau_bw * (max(f_bw, 1e-4) * (1.0 - exp(log(1.0 - E0_bw) / max(f_bw, 1e-4))) / E0_bw - pow(max(v_bw, 1e-4), 1.0 / alpha_bw - 1.0) * q_bw)",
        }
    )
    variables_of_interest = List(of=str, choices=state_variables, default=("v_bw", "q_bw"))
    state_variable_range = Final(default={k: np.array([0.5, 2.0]) for k in state_variables})

    def dfun(self, state_variables, coupling, local_coupling=0.0):
        s, f, v, q = state_variables
        y0_in, c_osc_in = coupling[0, :], coupling[1, :]
        X_exc = self.p_bar + self.A_ext * c_osc_in + 108.0 * jr_sigmoid_s(135.0 * y0_in)
        xn = X_exc / np.maximum(self.X0_est, 1e-6)
        fs = np.maximum(f, 1e-4)
        vs = np.maximum(v, 1e-4)
        v_out = vs ** (1.0 / self.alpha_bw)
        d = np.empty_like(state_variables)
        d[0] = 1e-3 * ((xn - 1.0) - self.kappa_bw * (s - 1.0) - self.gamma_bw * (f - 1.0))
        d[1] = 1e-3 * (s - 1.0)
        d[2] = 1e-3 / self.tau_bw * (f - v_out)
        d[3] = 1e-3 / self.tau_bw * (fs * (1.0 - (1.0 - self.E0_bw) ** (1.0 / fs)) / self.E0_bw - v_out * q / vs)
        return d


def bold_readout_app_d(v, q, *, E0=0.4, V0=0.04, nu0=40.3, TE=0.04, eps=1.43, r0=25.0):
    """Exact algebraic BOLD readout (Eqs. D.5–D.6, Table D.1) from (v, q)."""
    k1 = 4.3 * nu0 * E0 * TE
    k2 = eps * r0 * E0 * TE
    k3 = eps - 1.0
    vv = np.maximum(v, 1e-4)
    return V0 * (k1 * (1.0 - q) + k2 * (1.0 - q / vv) + k3 * (1.0 - vv))


def plv_pair(sig_a, sig_b):
    """Exact phase-locking value (Eq. 12) between two 1D real signals."""
    pa = np.angle(hilbert(sig_a - sig_a.mean()))
    pb = np.angle(hilbert(sig_b - sig_b.mean()))
    return float(np.abs(np.mean(np.exp(1j * (pa - pb)))))


def kuramoto_stats(fr_mat):
    """Mean Kuramoto <R> and metastability std(R) (Eq. 11) from (T, N) firing rates."""
    z = hilbert(fr_mat - fr_mat.mean(axis=0, keepdims=True), axis=0)
    phi = np.angle(z)
    R_t = np.abs(np.mean(np.exp(1j * phi), axis=1))
    return float(R_t.mean()), float(R_t.std())


def alpha_spectral_entropy(fr_mat, fs, band=(6.0, 14.0), seg_s=32.0):
    """Normalized Shannon spectral entropy in the alpha band (Eqs. 13–14)."""
    nperseg = min(fr_mat.shape[0], int(round(seg_s * fs)))
    f, P = welch(fr_mat - fr_mat.mean(axis=0, keepdims=True), fs=fs, window="hann", nperseg=nperseg, axis=0)
    mask = (f >= band[0]) & (f <= band[1])
    Pm = np.maximum(P[mask], 1e-30)
    pk = Pm / Pm.sum(axis=0, keepdims=True)
    K = pk.shape[0]
    se_node = -np.sum(pk * np.log2(pk), axis=0) / np.log2(K)
    return float(se_node.mean())


def make_jr_model(mu_vec_ms, *, variables_of_interest=("y0", "y1", "y2")):
    return models.JansenRit(
        A=np.array([JR_A]),
        B=np.array([JR_B]),
        a=np.array([JR_a]),
        b=np.array([JR_b]),
        v0=np.array([JR_V0]),
        nu_max=np.array([JR_E0]),
        r=np.array([JR_R]),
        J=np.array([JR_C1]),
        a_1=np.array([1.0]),
        a_2=np.array([0.8]),
        a_3=np.array([0.25]),
        a_4=np.array([0.25]),
        mu=np.asarray(mu_vec_ms, dtype=np.float64),
        variables_of_interest=variables_of_interest,
    )


def load_wb_connectome():
    """Load TVB connectivity_76 (dropping 2 empty callosal nodes -> 74), else HCP-84."""
    import importlib.util

    if importlib.util.find_spec("tvb_data") is not None:
        from tvb.datatypes.connectivity import Connectivity

        c = Connectivity.from_file("connectivity_76.zip")
        W = np.asarray(c.weights, dtype=np.float64).copy()
        labels = [str(x) for x in c.region_labels]
        np.fill_diagonal(W, 0.0)
        keep = (W.sum(axis=1) > 0) | (W.sum(axis=0) > 0)
        W = W[np.ix_(keep, keep)]
        labels = [labels[i] for i in range(len(labels)) if keep[i]]
        src_name = f"TVB CoCoMac connectivity_76 ({W.shape[0]} connected nodes)"
    else:
        d = np.load(_BASE_DIR / "data" / "hcp_84_connectome.npz")
        W = d["weights_avg"].astype(np.float64).copy()
        np.fill_diagonal(W, 0.0)
        labels = [f"R{i}" for i in range(W.shape[0])]
        src_name = f"Bundled HCP-84 connectome ({W.shape[0]} nodes; connectivity_76 not installed)"
    rs = W.sum(axis=1, keepdims=True)
    W_norm = np.divide(W, rs, out=np.zeros_like(W), where=rs > 0)
    return W_norm, labels, src_name


W_WB, WB_LABELS, WB_SOURCE = load_wb_connectome()
print(f"Whole-brain SC : {WB_SOURCE}")
print(f"Integration    : fs={FS_HZ:.0f} Hz (dt={DT_MS:.5f} ms), QUICK_RUN={QUICK_RUN}")

# %% [markdown]
# ## 1. Figure 1 — The Population Sigmoid as an Infra-Slow Demodulator
#
# Analytic demonstration with two equal carriers at $f_1 = 0.50\;\mathrm{Hz}$ and
# $f_2 = 0.54\;\mathrm{Hz}$ ($A_1 = A_2 = 1.2\;\mathrm{mV}$) around operating point
# $A_0 = 5.0\;\mathrm{mV}$ (away from the inflection point $v_0 = 6.0\;\mathrm{mV}$).
# Passing $x(t)$ through the Jansen–Rit sigmoid generates the 2D intermodulation
# lattice $\Lambda = \{\ell_1 f_1 + \ell_2 f_2\}$ whose anti-diagonal difference
# family ($\ell_1 = -\ell_2$) populates the infra-slow band ($< 0.1\;\mathrm{Hz}$).

# %%
fs1 = 20.0
T1 = 100.0
PAD_S = 50.0
t1_pad = np.arange(-PAD_S, T1 + PAD_S, 1.0 / fs1)
A0, A1, A2 = 5.0, 1.2, 1.2
f1, f2 = 0.50, 0.54
x1_pad = A0 + A1 * np.cos(2.0 * np.pi * f1 * t1_pad) + A2 * np.cos(2.0 * np.pi * f2 * t1_pad)
y1_pad = jr_sigmoid_s(x1_pad)

# Band-limited power (squared envelope of AC input)
env_x_pad = np.abs(hilbert(x1_pad - A0))
blp_pad = env_x_pad**2

# Low-pass < 0.1 Hz BOLD proxy (zero-phase Butterworth on padded record -> zero edge transient!)
sos_lp = butter(4, 0.1, btype="lowpass", fs=fs1, output="sos")
y1_lp_pad = sosfiltfilt(sos_lp, y1_pad - y1_pad.mean())
x1_lp_pad = sosfiltfilt(sos_lp, x1_pad - x1_pad.mean())

keep1 = (t1_pad >= 0.0) & (t1_pad < T1)
t1 = t1_pad[keep1]
x1 = x1_pad[keep1]
y1 = y1_pad[keep1]
env_x = env_x_pad[keep1]
blp = blp_pad[keep1]
y1_lp = y1_lp_pad[keep1]
x1_lp = x1_lp_pad[keep1]
blp_c = blp - blp.mean()
scale_blp = np.dot(y1_lp, blp_c) / np.dot(blp_c, blp_c)

# Single-sided amplitude spectrum
def amp_spectrum(sig, fs):
    w = np.hanning(len(sig))
    s = (sig - sig.mean()) * w
    spec = 2.0 * np.abs(np.fft.rfft(s)) / w.sum()
    freqs = np.fft.rfftfreq(len(sig), 1.0 / fs)
    return freqs, spec

fx, sx = amp_spectrum(x1, fs1)
fy, sy = amp_spectrum(y1, fs1)
fb, sb = amp_spectrum(y1_lp, fs1)

# 2D IMD lattice amplitude estimates up to |l1|, |l2| <= 3 using a longer clean record
t1_lat = np.arange(0.0, 500.0, 1.0 / fs1)
x_lat = A0 + A1 * np.cos(2.0 * np.pi * f1 * t1_lat) + A2 * np.cos(2.0 * np.pi * f2 * t1_lat)
y_lat = jr_sigmoid_s(x_lat)
l_vals = np.arange(-3, 4)
lat_amp = np.zeros((len(l_vals), len(l_vals)))
for i, l1 in enumerate(l_vals):
    for j, l2 in enumerate(l_vals):
        f_ij = l1 * f1 + l2 * f2
        if l1 == 0 and l2 == 0:
            lat_amp[i, j] = np.mean(y_lat)
        else:
            c = np.mean(y_lat * np.exp(-1j * 2.0 * np.pi * f_ij * t1_lat))
            lat_amp[i, j] = max(2.0 * np.abs(c), 1e-8)

fig1 = plt.figure(figsize=(14.4, 6.6))
gs1 = gridspec.GridSpec(2, 4, hspace=0.48, wspace=0.44)

# (A) Input time series + envelope + LP
ax = fig1.add_subplot(gs1[0, 0])
ax.plot(t1, x1, color="#4e79a7", lw=0.8, label=r"$x(t)$")
ax.plot(t1, A0 + env_x, color="k", lw=1.1, label="Envelope")
ax.plot(t1, A0 + x1_lp, color="#d64545", lw=1.2, label="<0.1 Hz")
ax.set_title("A  Input $x(t)$", fontsize=9.5)
ax.set_xlabel("Time (s)")
ax.set_ylabel("Membrane potential (mV)")
ax.legend(fontsize=7, loc="upper right")

# (B) Input spectrum
ax = fig1.add_subplot(gs1[1, 0])
ax.axvspan(0, 0.1, color="#f8d7da", alpha=0.8, label="ISB")
ax.semilogy(fx, np.maximum(sx, 1e-5), color="#4e79a7", lw=1.0)
ax.set_xlim(0, 1.6)
ax.set_ylim(1e-4, 3)
ax.set_title("B  Input spectrum", fontsize=9.5)
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel("Amplitude (mV)")

# (C) Population sigmoid operating point
ax = fig1.add_subplot(gs1[0, 1])
v_grid = np.linspace(-2, 16, 400)
ax.axvspan(A0 - (A1 + A2), A0 + (A1 + A2), color="#dceeff", alpha=0.8, label="Input range")
ax.plot(v_grid, jr_sigmoid_s(v_grid), color="k", lw=1.6)
ax.scatter([A0], [jr_sigmoid_s(A0)], c="#2b7bba", s=55, zorder=5, label=r"$A_0=5$ mV")
ax.axvline(JR_V0, color="0.5", ls="--", lw=1.0, label=r"$v_0=6$ mV")
ax.set_title("C  Population sigmoid", fontsize=9.5)
ax.set_xlabel("v (mV)")
ax.set_ylabel(r"$\sigma(v)$ ($\mathrm{s^{-1}}$)")
ax.legend(fontsize=7, loc="upper left")

# (D) IMD lattice
ax = fig1.add_subplot(gs1[1, 1])
L1, L2 = np.meshgrid(l_vals, l_vals, indexing="ij")
sc_d = ax.scatter(L1.ravel(), L2.ravel(), c=np.log10(lat_amp.ravel()), cmap="RdBu_r", s=180, vmin=-6, vmax=0.5)
# Highlight difference family l1 = -l2
diag_l = l_vals[l_vals != 0]
ax.scatter(diag_l, -diag_l, facecolors="none", edgecolors="#d64545", linewidths=2.0, s=210)
ax.set_xticks(l_vals)
ax.set_yticks(l_vals)
ax.set_xlabel(r"$\ell_1$")
ax.set_ylabel(r"$\ell_2$")
ax.set_title(r"D  IMD lattice $\Lambda$", fontsize=9.5)
cbar_d = fig1.colorbar(sc_d, ax=ax, orientation="horizontal", fraction=0.06, pad=0.26, label=r"$\log_{10}$ amp")

# (E) Output firing rate
ax = fig1.add_subplot(gs1[0, 2])
ax.plot(t1, y1, color="#4e79a7", lw=0.7)
ax.plot(t1, y1.mean() + y1_lp, color="#d64545", lw=1.4, label="ISO (<0.1 Hz)")
ax.set_title(r"E  Output $\sigma(x(t))$", fontsize=9.5)
ax.set_xlabel("Time (s)")
ax.set_ylabel(r"Firing rate ($\mathrm{s^{-1}}$)")
ax.legend(fontsize=7.5)

# (F) Output spectrum
ax = fig1.add_subplot(gs1[1, 2])
ax.axvspan(0, 0.1, color="#f8d7da", alpha=0.8)
ax.semilogy(fy, np.maximum(sy, 1e-5), color="#4e79a7", lw=0.9)
mask_isb = fy < 0.1
ax.semilogy(fy[mask_isb], np.maximum(sy[mask_isb], 1e-5), color="#d64545", lw=1.2)
ax.set_xlim(0, 1.6)
ax.set_ylim(1e-4, 3)
ax.set_title("F  Output spectrum", fontsize=9.5)
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel(r"Amplitude ($\mathrm{s^{-1}}$)")

# (G) BOLD proxy vs scaled BLP
ax = fig1.add_subplot(gs1[0, 3])
ax.plot(t1, y1_lp * 100.0, color="#d64545", lw=1.5, label="BOLD proxy (<0.1 Hz)")
ax.plot(t1, scale_blp * blp_c * 100.0, color="k", ls="--", lw=1.1, label="Scaled BLP")
ax.set_title("G  BOLD proxy (<0.1 Hz)", fontsize=9.5)
ax.set_xlabel("Time (s)")
ax.set_ylabel(r"Firing rate ($10^{-2}\;\mathrm{s^{-1}}$)")
ax.legend(fontsize=7)

# (H) BOLD-proxy spectrum
ax = fig1.add_subplot(gs1[1, 3])
ax.axvspan(0, 0.1, color="#f8d7da", alpha=0.8, label="ISB")
ax.semilogy(fb, np.maximum(sb, 1e-5), color="#d64545", lw=1.2, label="BOLD proxy")
ax.semilogy(fy, np.maximum(sy, 1e-5), color="0.6", lw=0.7, alpha=0.6, label="Before filter")
ax.set_xlim(0, 0.20)
ax.set_ylim(1e-4, 2)
ax.set_title("H  BOLD-proxy spectrum", fontsize=9.5)
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel(r"Amplitude ($\mathrm{s^{-1}}$)")
ax.legend(fontsize=7)

fig1.suptitle("Figure 1 — The Jansen–Rit population sigmoid as an infra-slow demodulator", fontsize=11.5, y=0.99)
fig1.savefig(_FIG_DIR / "just2026_fig01_demodulator.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 2. Custom `ForcedJansenRit` Model & Fig. B.1 ($f_{\mathrm{JR}}(p)$ Tuning Curve)
#
# To run hundreds of sinusoidal forcing frequencies **in parallel** inside TVB's
# C++17 `ExprVm` engine without Python callbacks, we embed a unit-circle Hopf
# oscillator `(c_osc, s_osc)` inside `ForcedJansenRit` so
# $p(t) = \bar{p} + A_{\mathrm{ext}}\,\cos(2\pi f_{\mathrm{ext}} t)$ stays at
# exact unit amplitude indefinitely.

# %%
class ForcedJansenRit(models.Model):
    """Sinusoidally forced Jansen–Rit column (Eqs. 4–9, Table B.1) in TVB ms units."""

    p_bar = NArray(default=np.array([0.200]), domain=Range(lo=0.05, hi=0.5, step=0.01))
    A_ext = NArray(default=np.array([0.0]), domain=Range(lo=0.0, hi=0.3, step=0.001))
    f_ext = NArray(default=np.array([10.0]), domain=Range(lo=0.01, hi=60.0, step=0.1))

    state_variables = ("y0", "y1", "y2", "y3", "y4", "y5", "c_osc", "s_osc")
    _nvar = 8
    cvar = np.array([0, 6], dtype=np.int32)
    parameter_names = List(of=str, default=["p_bar", "A_ext", "f_ext"])
    state_variable_dfuns = Final(
        default={
            "y0": "y3",
            "y1": "y4",
            "y2": "y5",
            "y3": "3.25 * 0.1 * (0.005 / (1.0 + exp(0.56 * (6.0 - (y1 - y2))))) - 0.2 * y3 - 0.01 * y0",
            "y4": "3.25 * 0.1 * ((p_bar + A_ext * c_osc) + 108.0 * (0.005 / (1.0 + exp(0.56 * (6.0 - 135.0 * y0))))) - 0.2 * y4 - 0.01 * y1",
            "y5": "22.0 * 0.05 * (33.75 * (0.005 / (1.0 + exp(0.56 * (6.0 - 33.75 * y0))))) - 0.1 * y5 - 0.0025 * y2",
            # Self-stabilized unit-circle quadrature oscillator at f_ext (Hz -> rad/ms)
            "c_osc": "-2.0 * pi * f_ext * 1e-3 * s_osc + 0.05 * c_osc * (1.0 - c_osc * c_osc - s_osc * s_osc)",
            "s_osc": "2.0 * pi * f_ext * 1e-3 * c_osc + 0.05 * s_osc * (1.0 - c_osc * c_osc - s_osc * s_osc)",
        }
    )
    variables_of_interest = List(of=str, choices=state_variables, default=("y0", "y1", "y2"))
    state_variable_range = Final(default={k: np.array([0.0, 1.0]) for k in state_variables})

    def dfun(self, state_variables, coupling, local_coupling=0.0):
        y0, y1, y2, y3, y4, y5, c_o, s_o = state_variables
        w = 2.0 * np.pi * self.f_ext * 1e-3
        r2 = c_o * c_o + s_o * s_o
        d = np.empty_like(state_variables)
        d[0], d[1], d[2] = y3, y4, y5
        d[3] = 3.25 * 0.1 * (0.005 / (1.0 + np.exp(0.56 * (6.0 - (y1 - y2))))) - 0.2 * y3 - 0.01 * y0
        d[4] = 3.25 * 0.1 * ((self.p_bar + self.A_ext * c_o) + 108.0 * (0.005 / (1.0 + np.exp(0.56 * (6.0 - 135.0 * y0))))) - 0.2 * y4 - 0.01 * y1
        d[5] = 22.0 * 0.05 * (33.75 * (0.005 / (1.0 + np.exp(0.56 * (6.0 - 33.75 * y0))))) - 0.1 * y5 - 0.0025 * y2
        d[6] = -w * s_o + 0.05 * c_o * (1.0 - r2)
        d[7] = w * c_o + 0.05 * s_o * (1.0 - r2)
        return d


def build_forced_net(dt_ms=DT_MS, with_bold=True):
    sn_col = Subnetwork(
        name="col",
        model=ForcedJansenRit(),
        nnodes=1,
        scheme=integrators.RungeKutta4thOrderDeterministic(dt=dt_ms),
    )
    if not with_bold:
        return NetworkSet(subnets=[sn_col]).configure()
    sn_b = Subnetwork(
        name="bold",
        model=ForcedBalloonWindkesselAppD(X0_est=np.array([620.0])),
        nnodes=1,
        scheme=integrators.RungeKutta4thOrderDeterministic(dt=dt_ms),
    )
    p_y0 = inter(sn_col, sn_b, "y0", "s_bw", weights=np.ones((1, 1)), lengths=np.zeros((1, 1)), cv=10.0, coupling=Linear(a=np.array([1.0])))
    p_co = inter(sn_col, sn_b, "c_osc", "f_bw", weights=np.ones((1, 1)), lengths=np.zeros((1, 1)), cv=10.0, coupling=Linear(a=np.array([1.0])))
    return NetworkSet(subnets=[sn_col, sn_b], projections=[p_y0, p_co]).configure()


# Fig. B.1: autonomous limit-cycle frequency f_JR(p) for p in [200, 300] s^-1
p_vals_s = np.linspace(200.0, 300.0, 51)
ic_forced = np.zeros((8, 1), dtype=np.float32)
ic_forced[6, 0] = 1.0  # c_osc(0) = 1
ic_bw1 = np.ones((4, 1), dtype=np.float32)

net_f_only = build_forced_net(with_bold=False)
net_f = build_forced_net(with_bold=True)
t0 = time.perf_counter()
sw_b1 = sweep(
    net_f_only,
    nstep=int(round(100000.0 / DT_MS)),  # 100 s
    monitors=[monitors.TemporalAverage(period=DT_MS)],
    params={
        "col.p_bar": (p_vals_s * 1e-3).astype(np.float32),
        "col.A_ext": np.zeros(len(p_vals_s), dtype=np.float32),
        "col.f_ext": np.full(len(p_vals_s), 10.0, dtype=np.float32),
    },
    initial_states=[ic_forced],
    device="cpu",
)
f_jr_curve = np.empty(len(p_vals_s))
tr_b1 = int(round(20.0 * FS_HZ))
for i in range(len(p_vals_s)):
    arr = sw_b1.tavg["col"][i]
    v = arr[tr_b1:, 1, 0, 0] - arr[tr_b1:, 2, 0, 0]
    fr = jr_sigmoid_s(v)
    f_w, P_w = welch(fr - fr.mean(), fs=FS_HZ, nperseg=len(fr))
    # Parabolic peak interpolation for sub-bin frequency accuracy
    pk = int(np.argmax(P_w))
    if 0 < pk < len(P_w) - 1:
        y_l, y_c, y_r = np.log(P_w[pk - 1] + 1e-30), np.log(P_w[pk] + 1e-30), np.log(P_w[pk + 1] + 1e-30)
        delta = 0.5 * (y_l - y_r) / (y_l - 2.0 * y_c + y_r + 1e-30)
    else:
        delta = 0.0
    f_jr_curve[i] = f_w[pk] + delta * (f_w[1] - f_w[0])

print(
    f"Fig. B.1 ({len(p_vals_s)} cols x 100 s) in {time.perf_counter() - t0:.2f} s | "
    f"f_JR(200)={f_jr_curve[0]:.3f} Hz, f_JR(300)={f_jr_curve[-1]:.3f} Hz"
)

# %% [markdown]
# ## 3. Figure 2 — Forced Jansen–Rit Column & Infra-Slow BOLD Emergence
#
# Three forcing conditions at $\bar{p} = 200\;\mathrm{s^{-1}}$:
# 1. Unforced ($A_{\mathrm{ext}} = 0$) — autonomous $f_{\mathrm{JR}} \approx 10.86\;\mathrm{Hz}$ only.
# 2. Detuned weak forcing ($f_{\mathrm{ext}} = 10.00\;\mathrm{Hz},\; A_{\mathrm{ext}} = 1\;\mathrm{s^{-1}}$) — beat $\approx 0.86\;\mathrm{Hz}$ too fast for BOLD.
# 3. Near-resonant weak forcing ($f_{\mathrm{ext}} = 10.65\;\mathrm{Hz},\; A_{\mathrm{ext}} = 1\;\mathrm{s^{-1}}$) — difference tone $\approx 0.21\;\mathrm{Hz}$ enters the BOLD filter roll-off.

# %%
T_FIG2_S = 200.0 if QUICK_RUN else 800.0
TR_FIG2_S = 50.0
BOLD_DS_F = 16
DT_BOLD_S = (DT_MS * BOLD_DS_F) * 1e-3
t0 = time.perf_counter()
sw_f2 = ir_adapters.run_ir_sweep_result(
    net_f,
    int(round((T_FIG2_S * 1000.0) / DT_MS)),
    {
        "col.p_bar": np.full(3, 0.200, dtype=np.float32),
        "col.A_ext": np.array([0.0, 0.001, 0.001], dtype=np.float32),
        "col.f_ext": np.array([10.0, 10.0, 10.65], dtype=np.float32),
        "bold.p_bar": np.full(3, 200.0, dtype=np.float32),
        "bold.A_ext": np.array([0.0, 1.0, 1.0], dtype=np.float32),
    },
    subnet_monitors={
        "col": [monitors.TemporalAverage(period=DT_MS)],
        "bold": [monitors.TemporalAverage(period=DT_MS * BOLD_DS_F)],
    },
    initial_states=[ic_forced, ic_bw1],
    device="cpu",
)
print(f"Fig. 2 (2-subnet mosaic, 3 runs x {T_FIG2_S:.0f} s) in {time.perf_counter() - t0:.2f} s")

fig2, axes2 = plt.subplots(3, 3, figsize=(13.2, 8.6), sharex="row")
tr_2 = int(round(TR_FIG2_S * FS_HZ))
titles2 = [
    r"$A_{\mathrm{ext}} = 0\;\mathrm{s^{-1}}$ (autonomous)",
    r"$f_{\mathrm{ext}} = 10.00$ Hz, $A_{\mathrm{ext}} = 1\;\mathrm{s^{-1}}$",
    r"$f_{\mathrm{ext}} = 10.65$ Hz, $A_{\mathrm{ext}} = 1\;\mathrm{s^{-1}}$",
]
colors2 = ["#2ca02c", "#1f77b4", "#d62728"]

for ci in range(3):
    arr = sw_f2.tavg["col"][ci]
    v = (arr[:, 1, 0, 0] - arr[:, 2, 0, 0]).astype(np.float64)
    fr = jr_sigmoid_s(v)
    t_all = np.arange(len(fr)) / FS_HZ
    # Read BOLD directly from the second C++ mosaic subnet (v_bw, q_bw)!
    vb = sw_f2.tavg["bold"][ci, :, 0, 0, 0].astype(np.float64)
    qb = sw_f2.tavg["bold"][ci, :, 1, 0, 0].astype(np.float64)
    bold_t = bold_readout_app_d(vb, qb)
    t_b = np.arange(len(bold_t)) * DT_BOLD_S

    # Row 0: steady-state firing rate (10 s window)
    w0, w1 = tr_2, min(len(fr), tr_2 + int(10.0 * FS_HZ))
    axes2[0, ci].plot(t_all[w0:w1], fr[w0:w1], color=colors2[ci], lw=0.8)
    axes2[0, ci].set_title(titles2[ci], fontsize=9.8)
    axes2[0, ci].set_xlabel("Time (s)")
    if ci == 0:
        axes2[0, ci].set_ylabel(r"Firing rate ($\mathrm{s^{-1}}$)")

    # Row 1: PSD (0–30 Hz)
    f_p, P_p = welch(fr[tr_2:] - fr[tr_2:].mean(), fs=FS_HZ, nperseg=min(len(fr) - tr_2, int(100.0 * FS_HZ)))
    axes2[1, ci].axvspan(0, 0.1, color="#fff3b0", alpha=0.8)
    axes2[1, ci].semilogy(f_p, np.maximum(P_p, 1e-18), color=colors2[ci], lw=0.9)
    axes2[1, ci].set_xlim(0, 30)
    axes2[1, ci].set_ylim(1e-16, 1e2)
    axes2[1, ci].set_xlabel("Frequency (Hz)")
    if ci == 0:
        axes2[1, ci].set_ylabel("PSD (P/Hz)")

    # Row 2: BOLD signal (50–90 s)
    b0 = int(round(TR_FIG2_S / DT_BOLD_S))
    b1 = min(len(bold_t), b0 + int(round(40.0 / DT_BOLD_S)))
    axes2[2, ci].plot(t_b[b0:b1], bold_t[b0:b1] - bold_t[b0:].mean(), color=colors2[ci], lw=1.2)
    axes2[2, ci].set_xlabel("Time (s)")
    if ci == 0:
        axes2[2, ci].set_ylabel("Relative BOLD")

fig2.suptitle("Figure 2 — Frequency mixing & infra-slow BOLD in the forced Jansen–Rit column", fontsize=11.5, y=0.99)
fig2.tight_layout(rect=[0, 0, 1, 0.965])
fig2.savefig(_FIG_DIR / "just2026_fig02_forced_column.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 4. Figure 3 — Global Spectral Structure, Arnold Tongue & Subharmonics
#
# Sweeping forcing frequency $f_{\mathrm{ext}}$ across:
# - **(A)** Weak forcing ($A_{\mathrm{ext}} = 1\;\mathrm{s^{-1}}$), broadband $f_{\mathrm{ext}} \in [0.5, 40]\;\mathrm{Hz}$.
# - **(B)** Magnified 1:1 Arnold tongue ($f_{\mathrm{ext}} \in [10.0, 11.8]\;\mathrm{Hz}$) showing both main-band collapse, infra-slow baseband ($< 0.8\;\mathrm{Hz}$), and BOLD power.
# - **(C)** Strong forcing ($A_{\mathrm{ext}} = 190\;\mathrm{s^{-1}}$), revealing half-integer subharmonic lines.

# %%
def run_forced_spectrogram(f_grid, A_ext_s, *, T_s=180.0, tr_s=30.0, max_f_psd=40.0, nperseg_s=40.0, compute_bold=False):
    if compute_bold:
        sw = ir_adapters.run_ir_sweep_result(
            net_f,
            int(round((T_s * 1000.0) / DT_MS)),
            {
                "col.p_bar": np.full(len(f_grid), 0.200, dtype=np.float32),
                "col.A_ext": np.full(len(f_grid), A_ext_s * 1e-3, dtype=np.float32),
                "col.f_ext": f_grid.astype(np.float32),
                "bold.p_bar": np.full(len(f_grid), 200.0, dtype=np.float32),
                "bold.A_ext": np.full(len(f_grid), A_ext_s, dtype=np.float32),
            },
            subnet_monitors={
                "col": [monitors.TemporalAverage(period=DT_MS)],
                "bold": [monitors.TemporalAverage(period=DT_MS * BOLD_DS_F)],
            },
            initial_states=[ic_forced, ic_bw1],
            device="cpu",
        )
    else:
        sw = sweep(
            net_f_only,
            nstep=int(round((T_s * 1000.0) / DT_MS)),
            monitors=[monitors.TemporalAverage(period=DT_MS)],
            params={
                "col.p_bar": np.full(len(f_grid), 0.200, dtype=np.float32),
                "col.A_ext": np.full(len(f_grid), A_ext_s * 1e-3, dtype=np.float32),
                "col.f_ext": f_grid.astype(np.float32),
            },
            initial_states=[ic_forced],
            device="cpu",
        )
    i0 = int(round(tr_s * FS_HZ))
    b0 = int(round(tr_s / DT_BOLD_S))
    nperseg = min(int(round(nperseg_s * FS_HZ)), int(round((T_s - tr_s) * FS_HZ)))
    cols = []
    bold_pow = np.zeros(len(f_grid))
    freqs_out = None
    for idx_f in range(len(f_grid)):
        arr = sw.tavg["col"][idx_f]
        v = (arr[:, 1, 0, 0] - arr[:, 2, 0, 0]).astype(np.float64)
        fr = jr_sigmoid_s(v)
        f_w, P_w = welch(fr[i0:] - fr[i0:].mean(), fs=FS_HZ, nperseg=nperseg)
        fmask = f_w <= max_f_psd
        if freqs_out is None:
            freqs_out = f_w[fmask]
        lp = np.log10(np.maximum(P_w[fmask], 1e-16))
        cols.append(lp)
        if compute_bold:
            vb = sw.tavg["bold"][idx_f, b0:, 0, 0, 0].astype(np.float64)
            qb = sw.tavg["bold"][idx_f, b0:, 1, 0, 0].astype(np.float64)
            bold_pow[idx_f] = float(np.var(bold_readout_app_d(vb, qb)))
    spec = np.column_stack(cols)
    spec = (spec - spec.min()) / max(spec.max() - spec.min(), 1e-12)
    return freqs_out, spec, bold_pow


t0 = time.perf_counter()
n_f3 = 81 if QUICK_RUN else 161
f_broad = np.linspace(0.5, 40.0, n_f3)
f_tongue = np.linspace(10.0, 11.8, n_f3)
T_f3 = 120.0 if QUICK_RUN else 240.0
fw_a, S_a, _ = run_forced_spectrogram(f_broad, 1.0, T_s=T_f3, max_f_psd=40.0, compute_bold=False)
fw_b, S_b, bp_b = run_forced_spectrogram(f_tongue, 1.0, T_s=T_f3, max_f_psd=12.0, nperseg_s=80.0 if not QUICK_RUN else 50.0, compute_bold=True)
fw_c, S_c, _ = run_forced_spectrogram(f_broad, 190.0, T_s=T_f3, max_f_psd=40.0, compute_bold=False)
print(f"Fig. 3 (3 x {n_f3} runs x {T_f3:.0f} s) in {time.perf_counter() - t0:.2f} s")

fig3 = plt.figure(figsize=(13.5, 7.6))
gs3 = gridspec.GridSpec(3, 3, height_ratios=[1.2, 1.0, 0.8], hspace=0.48, wspace=0.32)

ax_a = fig3.add_subplot(gs3[0:2, 0])
ax_a.imshow(S_a, origin="lower", aspect="auto", cmap="inferno", extent=[f_broad[0], f_broad[-1], fw_a[0], fw_a[-1]])
ax_a.set_title(r"A  Weak forcing ($A_{\mathrm{ext}}=1\;\mathrm{s^{-1}}$)", fontsize=9.8)
ax_a.set_xlabel(r"Forcing frequency $f_{\mathrm{ext}}$ (Hz)")
ax_a.set_ylabel("Response frequency (Hz)")

ax_b1 = fig3.add_subplot(gs3[0, 1])
bm1 = (fw_b >= 10.0) & (fw_b <= 11.8)
ax_b1.imshow(S_b[bm1], origin="lower", aspect="auto", cmap="inferno", extent=[f_tongue[0], f_tongue[-1], fw_b[bm1][0], fw_b[bm1][-1]])
ax_b1.set_title("B  1:1 Arnold tongue (main band)", fontsize=9.5)
ax_b1.set_ylabel("Freq (Hz)")

ax_b2 = fig3.add_subplot(gs3[1, 1])
bm2 = fw_b <= 0.8
ax_b2.imshow(S_b[bm2], origin="lower", aspect="auto", cmap="inferno", extent=[f_tongue[0], f_tongue[-1], fw_b[bm2][0], fw_b[bm2][-1]])
ax_b2.set_title("Infra-slow band (0–0.8 Hz)", fontsize=9.5)
ax_b2.set_ylabel("Freq (Hz)")

ax_b3 = fig3.add_subplot(gs3[2, 1])
ax_b3.plot(f_tongue, bp_b, color="#d62728", lw=1.4)
ax_b3.set_title("Hemodynamic activation (BOLD power)", fontsize=9.5)
ax_b3.set_xlabel(r"Forcing frequency $f_{\mathrm{ext}}$ (Hz)")
ax_b3.set_ylabel("BOLD power")
ax_b3.set_xlim(f_tongue[0], f_tongue[-1])

ax_c = fig3.add_subplot(gs3[0:2, 2])
im_c = ax_c.imshow(S_c, origin="lower", aspect="auto", cmap="inferno", extent=[f_broad[0], f_broad[-1], fw_c[0], fw_c[-1]])
ax_c.set_title(r"C  Strong forcing ($A_{\mathrm{ext}}=190\;\mathrm{s^{-1}}$)", fontsize=9.8)
ax_c.set_xlabel(r"Forcing frequency $f_{\mathrm{ext}}$ (Hz)")
ax_c.set_ylabel("Response frequency (Hz)")
fig3.colorbar(im_c, ax=ax_c, fraction=0.046, pad=0.04, label="Normalized log PSD")

# Embed Fig. B.1 tuning curve in bottom-left panel for completeness!
ax_b1ref = fig3.add_subplot(gs3[2, 0])
ax_b1ref.plot(p_vals_s, f_jr_curve, color="#2b7bba", lw=1.6)
ax_b1ref.set_title(r"Fig. B.1  $f_{\mathrm{JR}}(p)$ tuning curve", fontsize=9.5)
ax_b1ref.set_xlabel(r"Constant input $p$ ($\mathrm{s^{-1}}$)")
ax_b1ref.set_ylabel(r"$f_{\mathrm{JR}}$ (Hz)")

ax_note3 = fig3.add_subplot(gs3[2, 2])
ax_note3.set_axis_off()
ax_note3.text(
    0.04,
    0.5,
    "Note: Inside the 1:1 tongue,\n"
    "the 2D IMD lattice collapses\n"
    "onto a 1D harmonic series,\n"
    "silencing infra-slow BOLD.\n"
    "Strong forcing introduces\n"
    "half-integer subharmonics.",
    fontsize=9,
    va="center",
    bbox=dict(boxstyle="round,pad=0.45", fc="#f6f7f9", ec="#cccccc"),
)

fig3.suptitle("Figure 3 — Global spectral structure, phase locking & subharmonics", fontsize=11.5, y=0.985)
fig3.savefig(_FIG_DIR / "just2026_fig03_spectral_structure.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 5. Figure 4 — Two Unidirectionally Coupled Jansen–Rit Columns
#
# Sender `JR_1` drives receiver `JR_2` with weight $G$ (zero delay, zero noise),
# with $p_1 = \bar{p} - \Delta P$, $p_2 = \bar{p} + \Delta P$ ($\bar{p} = 250\;\mathrm{s^{-1}}$):
# - **(A)** Goldilocks: $(p_1, p_2) = (230, 270),\; G = 1$
# - **(B)** Large detuning: $(p_1, p_2) = (200, 300),\; G = 1$
# - **(C)** Entrained: $(p_1, p_2) = (245, 255),\; G = 1$
# - **(D)** 2D $(G, \Delta P) \in [0, 3] \times [0, 50]$ receiver BOLD power + PLV contours.

# %%
class HeteroJansenRit(models.Model):
    """Jansen–Rit (Table B.1) with scalar ΔP & G scaling fixed per-node pattern `u_het`.

    Writing `mu_i = p_bar + dP * u_het[i]` lets TVB's 1-D `sweep(...)` scan an
    entire 2-D `(G, ΔP)` plane in one vectorized C++17 kernel!
    """

    p_bar = NArray(default=np.array([0.250]), domain=Range(lo=0.05, hi=0.5, step=0.01))
    dP = NArray(default=np.array([0.0]), domain=Range(lo=0.0, hi=0.1, step=0.001))
    u_het = NArray(default=np.array([0.0]), domain=Range(lo=-1.0, hi=1.0, step=0.01))

    state_variables = ("y0", "y1", "y2", "y3", "y4", "y5")
    _nvar = 6
    cvar = np.array([1, 2, 0], dtype=np.int32)
    coupling_terms = Final(default=["c_net"])
    parameter_names = List(of=str, default=["p_bar", "dP", "u_het"])
    state_variable_dfuns = Final(
        default={
            "y0": "y3",
            "y1": "y4",
            "y2": "y5",
            "y3": "3.25 * 0.1 * (0.005 / (1.0 + exp(0.56 * (6.0 - (y1 - y2))))) - 0.2 * y3 - 0.01 * y0",
            "y4": "3.25 * 0.1 * ((p_bar + dP * u_het) + 108.0 * (0.005 / (1.0 + exp(0.56 * (6.0 - 135.0 * y0)))) + c_net) - 0.2 * y4 - 0.01 * y1",
            "y5": "22.0 * 0.05 * (33.75 * (0.005 / (1.0 + exp(0.56 * (6.0 - 33.75 * y0))))) - 0.1 * y5 - 0.0025 * y2",
        }
    )
    variables_of_interest = List(of=str, choices=state_variables, default=("y0", "y1", "y2"))
    state_variable_range = Final(default={k: np.array([0.0, 1.0]) for k in state_variables})

    def dfun(self, state_variables, coupling, local_coupling=0.0):
        y0, y1, y2, y3, y4, y5 = state_variables
        c_net = coupling[0, :]
        d = np.empty_like(state_variables)
        d[0], d[1], d[2] = y3, y4, y5
        d[3] = 3.25 * 0.1 * (0.005 / (1.0 + np.exp(0.56 * (6.0 - (y1 - y2))))) - 0.2 * y3 - 0.01 * y0
        d[4] = 3.25 * 0.1 * ((self.p_bar + self.dP * self.u_het) + 108.0 * (0.005 / (1.0 + np.exp(0.56 * (6.0 - 135.0 * y0)))) + c_net) - 0.2 * y4 - 0.01 * y1
        d[5] = 22.0 * 0.05 * (33.75 * (0.005 / (1.0 + np.exp(0.56 * (6.0 - 33.75 * y0))))) - 0.1 * y5 - 0.0025 * y2
        return d


def build_two_col_net(bidirectional=False, dt_ms=DT_MS):
    m = HeteroJansenRit(u_het=np.array([-1.0, 1.0]))
    sn_p = Subnetwork(
        name="pair",
        model=m,
        nnodes=2,
        scheme=integrators.RungeKutta4thOrderDeterministic(dt=dt_ms),
    )
    W2 = np.array([[0.0, 1.0], [1.0, 0.0]]) if bidirectional else np.array([[0.0, 0.0], [1.0, 0.0]])
    sn_p.projections = [
        intra(
            sn_p,
            ("y1", "y2"),
            ("y1", "y2"),
            weights=W2,
            lengths=np.zeros((2, 2)),
            cv=10.0,
            coupling=SigmoidalJansenRit(
                cmin=np.array([0.0]), cmax=np.array([0.005]),
                midpoint=np.array([6.0]), r=np.array([0.56]), a=np.array([1.0]), use_classic=1,
            ),
        )
    ]
    sn_b = Subnetwork(
        name="bold",
        model=BalloonWindkesselAppD(u_het=np.array([-1.0, 1.0]), X0_est=np.array([750.0])),
        nnodes=2,
        scheme=integrators.RungeKutta4thOrderDeterministic(dt=dt_ms),
    )
    p_y0 = inter(sn_p, sn_b, "y0", "s_bw", weights=np.eye(2), lengths=np.zeros((2, 2)), cv=10.0, coupling=Linear(a=np.array([1.0])))
    p_cn = inter(
        sn_p, sn_b, ("y1", "y2"), "f_bw", weights=W2, lengths=np.zeros((2, 2)), cv=10.0,
        coupling=SigmoidalJansenRit(
            cmin=np.array([0.0]), cmax=np.array([5.0]),
            midpoint=np.array([6.0]), r=np.array([0.56]), a=np.array([1.0]), use_classic=1,
        ),
    )
    return NetworkSet(subnets=[sn_p, sn_b], projections=[p_y0, p_cn]).configure()


def run_two_col_sweep(net, G_arr, dP_arr, *, T_s=260.0, tr_s=20.0, p_bar=250.0, receiver_only=True):
    """Run batch of (G, ΔP) pairs for a 2-subnet mosaic (HeteroJR -> BalloonWindkesselAppD)."""
    n = len(G_arr)
    ic_p = np.zeros((6, 2), dtype=np.float32)
    ic_b = np.ones((4, 2), dtype=np.float32)
    sw = ir_adapters.run_ir_sweep_result(
        net,
        int(round((T_s * 1000.0) / DT_MS)),
        {
            "pair.dP": (dP_arr * 1e-3).astype(np.float32),
            "bold.dP": dP_arr.astype(np.float32),
            "pair.intra.a": G_arr.astype(np.float32),
            "pair_to_bold#1.a": G_arr.astype(np.float32),
        },
        subnet_monitors={
            "pair": [monitors.TemporalAverage(period=DT_MS)],
            "bold": [monitors.TemporalAverage(period=DT_MS * BOLD_DS_F)],
        },
        initial_states=[ic_p, ic_b],
        device="cpu",
    )
    i0 = int(round(tr_s * FS_HZ))
    b0 = int(round(tr_s / DT_BOLD_S))
    bold_p = np.empty(n)
    plvs = np.empty(n)
    fr_list = []
    bold_list = []
    for i in range(n):
        arr = sw.tavg["pair"][i]
        v = (arr[:, 1, :, 0] - arr[:, 2, :, 0]).astype(np.float64)
        fr = jr_sigmoid_s(v)
        vb = sw.tavg["bold"][i, :, 0, :, 0].astype(np.float64)
        qb = sw.tavg["bold"][i, :, 1, :, 0].astype(np.float64)
        yb = bold_readout_app_d(vb, qb)
        bold_p[i] = float(np.var(yb[b0:, 1])) if receiver_only else float(np.var(yb[b0:], axis=0).mean())
        plvs[i] = plv_pair(fr[i0:, 0], fr[i0:, 1])
        fr_list.append(fr)
        bold_list.append((yb, DT_BOLD_S))
    return bold_p, plvs, fr_list, bold_list


# Check exact projection coupling parameter name once
net_uni = build_two_col_net(bidirectional=False)
net_bi = build_two_col_net(bidirectional=True)

# 3 exemplar unidirectional traces (A, B, C)
T_ex2 = 160.0 if QUICK_RUN else 400.0
bp_uex, plv_uex, fr_uex, bold_uex = run_two_col_sweep(
    net_uni,
    np.array([1.0, 1.0, 1.0]),
    np.array([20.0, 50.0, 5.0]),  # (230,270), (200,300), (245,255)
    T_s=T_ex2,
    receiver_only=True,
)

# 2D (G, dP) map for Fig. 4D
n_g2 = 24 if QUICK_RUN else 36
G_grid2 = np.linspace(0.0, 3.0, n_g2)
dP_grid2 = np.linspace(0.0, 50.0, n_g2)
GG2, DP2 = np.meshgrid(G_grid2, dP_grid2)
T_map2 = 160.0 if QUICK_RUN else 320.0
t0 = time.perf_counter()
bp_uni_flat, plv_uni_flat, _, _ = run_two_col_sweep(
    net_uni, GG2.ravel(), DP2.ravel(), T_s=T_map2, receiver_only=True
)
BP_UNI = bp_uni_flat.reshape(n_g2, n_g2)
PLV_UNI = plv_uni_flat.reshape(n_g2, n_g2)
print(f"Fig. 4D unidirectional ({n_g2}x{n_g2} grid x {T_map2:.0f} s) in {time.perf_counter() - t0:.2f} s")

fig4 = plt.figure(figsize=(13.0, 7.6))
gs4 = gridspec.GridSpec(3, 3, width_ratios=[1.0, 1.05, 1.25], hspace=0.48, wspace=0.36)
u_labels = [
    "A  Goldilocks (230, 270; G=1)",
    "B  Large detuning (200, 300; G=1)",
    "C  Entrained (245, 255; G=1)",
]
i0_u = int(round(20.0 * FS_HZ))
for ri in range(3):
    fr_r = fr_uex[ri][i0_u:, 1]
    f_w, P_w = welch(fr_r - fr_r.mean(), fs=FS_HZ, nperseg=min(len(fr_r), int(80.0 * FS_HZ)))
    ax_s = fig4.add_subplot(gs4[ri, 0])
    ax_s.semilogy(f_w, np.maximum(P_w, 1e-18), color="#5b2c83", lw=0.9)
    ax_s.set_xlim(9.0, 12.2)
    ax_s.set_ylim(1e-14, 1e2)
    ax_s.set_title(u_labels[ri], fontsize=9.0)
    ax_s.set_ylabel("PSD (P/Hz)")
    if ri == 2:
        ax_s.set_xlabel("Frequency (Hz)")

    yb, dt_b = bold_uex[ri]
    tb = np.arange(yb.shape[0]) * dt_b
    bm = (tb >= 20.0) & (tb <= 90.0)
    ax_b = fig4.add_subplot(gs4[ri, 1])
    ax_b.plot(tb[bm], yb[bm, 1] - yb[bm, 1].mean(), color="#5b2c83", lw=1.1)
    ax_b.set_title(f"Receiver BOLD (PLV={plv_uex[ri]:.2f})", fontsize=9.0)
    ax_b.set_ylabel("Rel. BOLD")
    if ri == 2:
        ax_b.set_xlabel("Time (s)")

ax_d4 = fig4.add_subplot(gs4[:, 2])
im4 = ax_d4.pcolormesh(GG2, DP2, BP_UNI, cmap="inferno", shading="auto")
cs4 = ax_d4.contour(GG2, DP2, PLV_UNI, levels=[0.1, 0.2, 0.4, 0.6, 0.8, 0.99], colors="white", linewidths=0.75)
ax_d4.clabel(cs4, fmt="%.2f", fontsize=7.5)
for Gp, dPp, mrk in [(1.0, 20.0, "A"), (1.0, 50.0, "B"), (1.0, 5.0, "C")]:
    ax_d4.scatter([Gp], [dPp], c="white", s=160, edgecolors="k", zorder=5)
    ax_d4.text(Gp, dPp, mrk, ha="center", va="center", fontsize=8, fontweight="bold", zorder=6)
ax_d4.set_xlabel("Coupling Strength (G)")
ax_d4.set_ylabel(r"Input Spread $\Delta P$ ($\mathrm{s^{-1}}$)")
ax_d4.set_title("D  Goldilocks Zone (receiver BOLD power)")
fig4.colorbar(im4, ax=ax_d4, fraction=0.046, pad=0.04, label="BOLD power")

fig4.suptitle("Figure 4 — Unidirectionally coupled Jansen–Rit columns", fontsize=11.5, y=0.985)
fig4.savefig(_FIG_DIR / "just2026_fig04_unidirectional.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 6. Figure 5 — Bidirectionally Coupled Jansen–Rit Columns
#
# - **(A)** 2D $(G, \Delta P) \in [0, 3] \times [0, 50]$ mean BOLD power + PLV contours.
# - **(B)** 1D sweep over $\Delta P \in [0, 50]\;\mathrm{s^{-1}}$ at fixed $G = 1.0$.
# - **(C)** 1D sweep over $G \in [0, 3]$ at fixed $\Delta P = 13.0\;\mathrm{s^{-1}}$.

# %%
t0 = time.perf_counter()
bp_bi_flat, plv_bi_flat, _, _ = run_two_col_sweep(
    net_bi, GG2.ravel(), DP2.ravel(), T_s=T_map2, receiver_only=False
)
BP_BI = bp_bi_flat.reshape(n_g2, n_g2)
PLV_BI = plv_bi_flat.reshape(n_g2, n_g2)

# 1D sweeps for B and C
n_1d = 61 if QUICK_RUN else 101
dP_1d = np.linspace(0.0, 50.0, n_1d)
G_1d = np.linspace(0.0, 3.0, n_1d)
T_1d = 180.0 if QUICK_RUN else 360.0

bp_swB, plv_swB, fr_swB, _ = run_two_col_sweep(net_bi, np.ones(n_1d), dP_1d, T_s=T_1d, receiver_only=False)
bp_swC, plv_swC, fr_swC, _ = run_two_col_sweep(net_bi, G_1d, np.full(n_1d, 13.0), T_s=T_1d, receiver_only=False)
print(f"Fig. 5 bidirectional map + 1D sweeps in {time.perf_counter() - t0:.2f} s")


def stack_bi_spectrogram(fr_list, tr_s=20.0, nperseg_s=60.0):
    i0 = int(round(tr_s * FS_HZ))
    nperseg = min(int(round(nperseg_s * FS_HZ)), fr_list[0].shape[0] - i0)
    cols = []
    fw = None
    for fr in fr_list:
        f_w, P_w = welch(fr[i0:] - fr[i0:].mean(axis=0, keepdims=True), fs=FS_HZ, nperseg=nperseg, axis=0)
        fw = f_w
        cols.append(np.log10(np.maximum(P_w.mean(axis=1), 1e-16)))
    S = np.column_stack(cols)
    return fw, (S - S.min()) / max(S.max() - S.min(), 1e-12)


fw_B, S_B = stack_bi_spectrogram(fr_swB)
fw_C, S_C = stack_bi_spectrogram(fr_swC)

fig5 = plt.figure(figsize=(12.6, 10.2))
gs5 = gridspec.GridSpec(4, 2, height_ratios=[1.25, 0.95, 0.85, 0.85], hspace=0.5, wspace=0.35)

ax_a5 = fig5.add_subplot(gs5[0, :])
im5 = ax_a5.pcolormesh(GG2, DP2, BP_BI, cmap="inferno", shading="auto")
cs5 = ax_a5.contour(GG2, DP2, PLV_BI, levels=[0.1, 0.2, 0.4, 0.6, 0.8, 0.99], colors="white", linewidths=0.75)
ax_a5.clabel(cs5, fmt="%.2f", fontsize=7.5)
ax_a5.axvline(1.0, color="#66c2a5", ls="--", lw=1.2, label="Sweep B (G=1)")
ax_a5.axhline(13.0, color="#fc8d62", ls="--", lw=1.2, label=r"Sweep C ($\Delta P=13$)")
ax_a5.set_title("A  Bidirectionally coupled Goldilocks Zone (mean BOLD power)", fontsize=10)
ax_a5.set_xlabel("Coupling Strength (G)")
ax_a5.set_ylabel(r"Input Spread $\Delta P$ ($\mathrm{s^{-1}}$)")
ax_a5.legend(fontsize=8, loc="upper left")
fig5.colorbar(im5, ax=ax_a5, fraction=0.025, pad=0.02, label="BOLD power")

for ci, (xs, fw_x, S_x, bp_x, plv_x, xl, ttl) in enumerate([
    (dP_1d, fw_B, S_B, bp_swB, plv_swB, r"Input Spread $\Delta P$ ($\mathrm{s^{-1}}$)", "B  Sweep $\\Delta P$ (fixed G=1.0)"),
    (G_1d, fw_C, S_C, bp_swC, plv_swC, "Coupling Strength (G)", r"C  Sweep G (fixed $\Delta P$=13.0)"),
]):
    m_main = (fw_x >= 10.6) & (fw_x <= 11.4)
    m_base = fw_x <= 0.6
    ax_m = fig5.add_subplot(gs5[1, ci])
    ax_m.imshow(S_x[m_main], origin="lower", aspect="auto", cmap="inferno", extent=[xs[0], xs[-1], fw_x[m_main][0], fw_x[m_main][-1]])
    ax_m.set_title(ttl + " — main band", fontsize=9.5)
    ax_m.set_ylabel("Main Band (Hz)")

    ax_bs = fig5.add_subplot(gs5[2, ci])
    ax_bs.imshow(S_x[m_base], origin="lower", aspect="auto", cmap="inferno", extent=[xs[0], xs[-1], fw_x[m_base][0], fw_x[m_base][-1]])
    ax_bs.set_ylabel("Baseband (Hz)")

    ax_bp = fig5.add_subplot(gs5[3, ci])
    ax_bp.plot(xs, bp_x, color="#d62728", lw=1.5, label="BOLD power")
    ax_bp.set_xlabel(xl)
    ax_bp.set_ylabel("BOLD power", color="#d62728")
    ax_plv = ax_bp.twinx()
    ax_plv.plot(xs, plv_x, color="#008080", ls="--", lw=1.3, label="PLV")
    ax_plv.set_ylabel("PLV", color="#008080")
    ax_plv.set_ylim(-0.05, 1.05)

fig5.suptitle("Figure 5 — Boundaries of the BOLD-active zone in bidirectionally coupled columns", fontsize=11.5, y=0.985)
fig5.savefig(_FIG_DIR / "just2026_fig05_bidirectional.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 7. Figure 6 — Whole-Brain Network: Spectral Entropy, Metastability & BOLD
#
# Delay-free, noise-free Jansen–Rit whole-brain network with uniform constant
# inputs $p_i = 250 + \mathcal{U}(-\Delta P, \Delta P)$ (`seed = 42`, Table E.1).
# Maps $(G, \Delta P) \in [0.05, 40] \times [0.5, 60]$ across:
# - **(A)** Mean BOLD power
# - **(B)** Mean alpha-band (6–14 Hz) spectral entropy
# - **(C)** Metastability $\sigma_R = \mathrm{std}(R(t))$
# - **(D)** Mean Kuramoto order parameter $\langle R \rangle$
# - **(E)** Node & network-mean PSDs at operating points I `(30, 10)`, II `(20, 40)`,
#   III `(40, 50)`, and IV `(5, 30)`.

# %%
N_WB = W_WB.shape[0]
rng_wb = np.random.default_rng(42)
u_hetero = rng_wb.uniform(-1.0, 1.0, size=N_WB)

def build_wb_net(dt_ms=DT_MS):
    m = HeteroJansenRit(u_het=u_hetero.copy())
    sn_w = Subnetwork(
        name="wb",
        model=m,
        nnodes=N_WB,
        scheme=integrators.RungeKutta4thOrderDeterministic(dt=dt_ms),
    )
    sn_w.projections = [
        intra(
            sn_w,
            ("y1", "y2"),
            ("y1", "y2"),
            weights=W_WB,
            lengths=np.zeros((N_WB, N_WB)),
            cv=10.0,
            coupling=SigmoidalJansenRit(
                cmin=np.array([0.0]), cmax=np.array([0.005]),
                midpoint=np.array([6.0]), r=np.array([0.56]), a=np.array([1.0]), use_classic=1,
            ),
        )
    ]
    sn_b = Subnetwork(
        name="bold",
        model=BalloonWindkesselAppD(u_het=u_hetero.copy(), X0_est=np.array([750.0])),
        nnodes=N_WB,
        scheme=integrators.RungeKutta4thOrderDeterministic(dt=dt_ms),
    )
    p_y0 = inter(sn_w, sn_b, "y0", "s_bw", weights=np.eye(N_WB), lengths=np.zeros((N_WB, N_WB)), cv=10.0, coupling=Linear(a=np.array([1.0])))
    p_cn = inter(
        sn_w, sn_b, ("y1", "y2"), "f_bw", weights=W_WB, lengths=np.zeros((N_WB, N_WB)), cv=10.0,
        coupling=SigmoidalJansenRit(
            cmin=np.array([0.0]), cmax=np.array([5.0]),
            midpoint=np.array([6.0]), r=np.array([0.56]), a=np.array([1.0]), use_classic=1,
        ),
    )
    return NetworkSet(subnets=[sn_w, sn_b], projections=[p_y0, p_cn]).configure()


net_wb = build_wb_net()
n_wb_g = 12 if QUICK_RUN else 18
G_wb = np.linspace(0.05, 40.0, n_wb_g)
dP_wb = np.linspace(0.5, 60.0, n_wb_g)
GGw, DPw = np.meshgrid(G_wb, dP_wb)
G_flat, dP_flat = GGw.ravel(), DPw.ravel()

T_wb = 140.0 if QUICK_RUN else 260.0
tr_wb = 40.0
i0_wb = int(round(tr_wb * FS_HZ))
b0_wb = int(round(tr_wb / DT_BOLD_S))
ic_wb0 = np.zeros((6, N_WB), dtype=np.float32)
ic_bw0 = np.ones((4, N_WB), dtype=np.float32)

t0 = time.perf_counter()
bold_wb = np.empty(len(G_flat))
se_wb = np.empty(len(G_flat))
meta_wb = np.empty(len(G_flat))
R_wb = np.empty(len(G_flat))

# Run 2-subnet mosaic (wb + bold) in chunks of 24 to keep RAM bounded
BATCH = 24
for b0 in range(0, len(G_flat), BATCH):
    b1 = min(len(G_flat), b0 + BATCH)
    gb = G_flat[b0:b1]
    dpb = dP_flat[b0:b1]
    sw_b = ir_adapters.run_ir_sweep_result(
        net_wb,
        int(round((T_wb * 1000.0) / DT_MS)),
        {
            "wb.dP": (dpb * 1e-3).astype(np.float32),
            "bold.dP": dpb.astype(np.float32),
            "wb.intra.a": gb.astype(np.float32),
            "wb_to_bold#1.a": gb.astype(np.float32),
            "bold.X0_est": (620.0 + 3.5 * gb).astype(np.float32),
        },
        subnet_monitors={
            "wb": [monitors.TemporalAverage(period=DT_MS)],
            "bold": [monitors.TemporalAverage(period=DT_MS * BOLD_DS_F)],
        },
        initial_states=[ic_wb0, ic_bw0],
        device="cpu",
    )
    m_b = b1 - b0
    for k in range(m_b):
        arr = sw_b.tavg["wb"][k]
        v = (arr[:, 1, :, 0] - arr[:, 2, :, 0]).astype(np.float64)
        fr = jr_sigmoid_s(v)
        vb = sw_b.tavg["bold"][k, b0_wb:, 0, :, 0].astype(np.float64)
        qb = sw_b.tavg["bold"][k, b0_wb:, 1, :, 0].astype(np.float64)
        yb = bold_readout_app_d(vb, qb)
        idx_out = b0 + k
        bold_wb[idx_out] = float(np.var(yb, axis=0).mean())
        se_wb[idx_out] = alpha_spectral_entropy(fr[i0_wb:], FS_HZ, seg_s=32.0)
        r_m, r_s = kuramoto_stats(fr[i0_wb:])
        R_wb[idx_out] = r_m
        meta_wb[idx_out] = r_s

BOLD_MAP = bold_wb.reshape(n_wb_g, n_wb_g)
SE_MAP = se_wb.reshape(n_wb_g, n_wb_g)
META_MAP = meta_wb.reshape(n_wb_g, n_wb_g)
R_MAP = R_wb.reshape(n_wb_g, n_wb_g)
print(f"Fig. 6 A–D (2-subnet mosaic, {n_wb_g}x{n_wb_g} grid x {T_wb:.0f} s) in {time.perf_counter() - t0:.2f} s")

# 4 representative operating points I–IV (Fig. 6E)
EX_PTS = [
    ("I", 30.0, 10.0),
    ("II", 20.0, 40.0),
    ("III", 40.0, 50.0),
    ("IV", 5.0, 30.0),
]
g_ex = np.array([g for _, g, _ in EX_PTS], dtype=np.float32)
dp_ex = np.array([dp for _, _, dp in EX_PTS], dtype=np.float32)
sw_ex = ir_adapters.run_ir_sweep_result(
    net_wb,
    int(round((T_wb * 1000.0) / DT_MS)),
    {
        "wb.dP": (dp_ex * 1e-3).astype(np.float32),
        "bold.dP": dp_ex.astype(np.float32),
        "wb.intra.a": g_ex,
        "wb_to_bold#1.a": g_ex,
        "bold.X0_est": (620.0 + 3.5 * g_ex).astype(np.float32),
    },
    subnet_monitors={
        "wb": [monitors.TemporalAverage(period=DT_MS)],
        "bold": [monitors.TemporalAverage(period=DT_MS * BOLD_DS_F)],
    },
    initial_states=[ic_wb0, ic_bw0],
    device="cpu",
)

fig6 = plt.figure(figsize=(14.0, 9.2))
gs6 = gridspec.GridSpec(3, 4, height_ratios=[1.15, 0.9, 0.9], hspace=0.52, wspace=0.35)

maps6 = [
    (np.log10(np.maximum(BOLD_MAP, 1e-12)), "A  log10 Mean BOLD Power", "inferno"),
    (SE_MAP, "B  Alpha Spectral Entropy", "inferno"),
    (META_MAP, "C  Metastability (std R)", "inferno"),
    (R_MAP, "D  Mean Kuramoto R", "inferno"),
]
for ci, (mat, ttl, cmap_m) in enumerate(maps6):
    ax = fig6.add_subplot(gs6[0, ci])
    im = ax.pcolormesh(GGw, DPw, mat, cmap=cmap_m, shading="auto")
    for lbl, g_p, dp_p in EX_PTS:
        ax.scatter([g_p], [dp_p], c="white", s=90, edgecolors="k", zorder=5)
        ax.text(g_p, dp_p, lbl, ha="center", va="center", fontsize=6.5, fontweight="bold", zorder=6)
    ax.set_title(ttl, fontsize=9.5)
    ax.set_xlabel("Global coupling (G)")
    if ci == 0:
        ax.set_ylabel(r"Input spread ($\Delta P$)")
    fig6.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

rep_nodes = np.linspace(0, N_WB - 1, 5, dtype=int)
for ci, (lbl, g_p, dp_p) in enumerate(EX_PTS):
    arr = sw_ex.tavg["wb"][ci]
    v = (arr[:, 1, :, 0] - arr[:, 2, :, 0]).astype(np.float64)
    fr = jr_sigmoid_s(v)
    vb = sw_ex.tavg["bold"][ci, b0_wb:, 0, :, 0].astype(np.float64)
    qb = sw_ex.tavg["bold"][ci, b0_wb:, 1, :, 0].astype(np.float64)
    yb = bold_readout_app_d(vb, qb)
    bp_mean = float(np.var(yb, axis=0).mean())
    se_v = alpha_spectral_entropy(fr[i0_wb:], FS_HZ, seg_s=32.0)
    r_m, r_s = kuramoto_stats(fr[i0_wb:])
    fw_e, P_e = welch(fr[i0_wb:] - fr[i0_wb:].mean(axis=0, keepdims=True), fs=FS_HZ, nperseg=min(len(fr) - i0_wb, int(32.0 * FS_HZ)), axis=0)

    ax_top = fig6.add_subplot(gs6[1, ci])
    ax_top.axvspan(6, 14, color="#fff3b0", alpha=0.7)
    for ni in rep_nodes:
        ax_top.semilogy(fw_e, np.maximum(P_e[:, ni], 1e-18), lw=0.7, alpha=0.85)
    ax_top.set_xlim(0, 26)
    ax_top.set_ylim(1e-15, 1e2)
    ax_top.set_title(f"({lbl}) G={g_p:.0f}, ΔP={dp_p:.0f}", fontsize=9.5)
    if ci == 0:
        ax_top.set_ylabel("Node PSDs (N=5)")

    ax_bot = fig6.add_subplot(gs6[2, ci])
    ax_bot.axvspan(6, 14, color="#fff3b0", alpha=0.7)
    ax_bot.semilogy(fw_e, np.maximum(P_e.mean(axis=1), 1e-18), color="#1f77b4", lw=1.0)
    ax_bot.set_xlim(0, 26)
    ax_bot.set_ylim(1e-15, 1e2)
    ax_bot.set_xlabel("Frequency (Hz)")
    if ci == 0:
        ax_bot.set_ylabel("Mean PSD")
    ax_bot.text(
        0.97,
        0.92,
        f"SE={se_v:.3f}\n⟨R⟩={r_m:.2f}\nσR={r_s:.2f}\nBOLD={bp_mean:.1e}",
        transform=ax_bot.transAxes,
        ha="right",
        va="top",
        fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", alpha=0.85, ec="0.7"),
    )

fig6.suptitle(f"Figure 6 — Whole-brain alpha SE, metastability & BOLD ({WB_SOURCE})", fontsize=11.5, y=0.985)
fig6.savefig(_FIG_DIR / "just2026_fig06_whole_brain.png", bbox_inches="tight")
plt.show()

print("All 6 figures (+ Fig. B.1) generated in:", _FIG_DIR)

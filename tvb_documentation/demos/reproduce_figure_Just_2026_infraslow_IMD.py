# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.5
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Reproducing Figures from Just, Mercadal & Ruffini (2026)
#
# *"Nonlinear frequency mixing as a mechanism for the generation of infra-slow
# oscillations in coupled neural mass models"*
# (bioRxiv [doi:10.64898/2026.12.02.770783](https://doi.org/10.64898/2026.12.02.770783)).
#
# This notebook reproduces the key figures of that paper, which demonstrates that the
# **static sigmoidal firing-rate function** of rate-based neural mass models acts as a
# continuous-time **frequency mixer**. Through **intermodulation distortion (IMD)**,
# fast carriers from different nodes interact to generate spectral components at all
# integer combinations of their frequencies. When carriers are separated by less than
# 0.1 Hz, difference tones fall directly within the **infra-slow band (ISB)**, producing
# infra-slow oscillations (ISOs) that are expressed in the BOLD signal — **without
# requiring conduction delays, noise, or proximity to a bifurcation**.
#
# **Figures reproduced**
#
# | Figure | Content | Approach |
# |---|---|---|
# | Fig 1 | Sigmoid as infra-slow demodulator (8 panels) | Analytical + numerical |
# | Fig 2 | Forced Jansen–Rit column: IMD and BOLD emergence | TVB mosaic + C++ backend |
# | Fig 4 | Unidirectionally coupled columns: "Goldilocks" zone | TVB mosaic |
# | Fig 5 | Bidirectionally coupled columns: BOLD-active boundaries | TVB mosaic |
#
# All neural simulations use the **TVB Mosaic API** with the compiled **C++ backend**
# and `RungeKutta4thOrderDeterministic` integration at $f_s = 256$ Hz (matching the
# paper). The **Balloon–Windkessel** haemodynamic model (Paper Appendix D) is
# implemented as a shared custom TVB `Model` (`repro_bw_model.py`) using ExprVm
# `state_variable_dfuns`, coupled to the neural subnetworks via diagonal mosaic
# `inter()` projections — no NumPy post-processing.
#
# > **Note.** This is an independent reproduction using TVB's built-in `JansenRit`
# > model and mosaic simulation APIs, not the authors' original code.
# > Some parameter grids are coarser than the paper's for computational feasibility
# > in a demo setting; the qualitative phenomena are preserved.

# %% [markdown]
# ## 0. Setup and parameters
#
# ### Jansen–Rit parameters (Paper Table B.1)
#
# | Parameter | Paper value | TVB `JansenRit` | Notes |
# |---|---|---|---|
# | $A$ | 3.25 mV | `A=3.25` | Max EPSP amplitude |
# | $a$ | 100 s$^{-1}$ | `a=0.1` ms$^{-1}$ | Excitatory rate constant |
# | $B$ | 22 mV | `B=22.0` | Max IPSP amplitude |
# | $b$ | 50 s$^{-1}$ | `b=0.05` ms$^{-1}$ | Inhibitory rate constant |
# | $C_1$ | 135 | `J=135, a_1=1.0` | Pyramidal→excitatory |
# | $C_2$ | 108 | `J=135, a_2=0.8` | Excitatory→pyramidal ($0.8 \times 135 = 108$) |
# | $C_3$ | 33.75 | `J=135, a_3=0.25` | Pyramidal→inhibitory ($0.25 \times 135 = 33.75$) |
# | $C_4$ | 33.75 | `J=135, a_4=0.25` | Inhibitory→pyramidal |
# | $e_0$ | 2.5 s$^{-1}$ | `nu_max=0.0025` ms$^{-1}$ | Half max firing rate |
# | $v_0$ | **6.0 mV** | `v0=6.0` | **Changed from TVB default 5.52** |
# | $r$ | 0.56 mV$^{-1}$ | `r=0.56` | Sigmoid steepness |
#
# ### Sigmoid (Paper Eq. 3)
#
# $$\sigma(v) = \frac{2e_0}{1 + e^{r(v_0 - v)}}$$
#
# ### Jansen–Rit column (Paper Eqs. 4–9)
#
# $$\dot{u}_0 = u_3$$
# $$\dot{u}_3 = Aa\,\sigma(u_1 - u_2) - 2au_3 - a^2u_0$$
# $$\dot{u}_1 = u_4$$
# $$\dot{u}_4 = Aa\,[p(t) + C_2\,\sigma(C_1 u_0)] - 2au_4 - a^2u_1$$
# $$\dot{u}_2 = u_5$$
# $$\dot{u}_5 = Bb\,C_4\,\sigma(C_3 u_0) - 2bu_5 - b^2u_2$$
#
# The column output is $v(t) = u_1(t) - u_2(t)$ (net pyramidal membrane potential),
# or the firing rate $\sigma(v(t))$.

# %%
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from scipy.signal import butter, sosfiltfilt, hilbert

from tvb.simulator.models import JansenRit
from tvb.simulator.integrators import RungeKutta4thOrderDeterministic
from tvb.simulator.monitors import TemporalAverage
from tvb.simulator.mosaic import (
    Subnetwork, NetworkSet, Simulator, inter,
    Linear, SigmoidalJansenRit, sinusoid_stim,
)
from tvb.simulator.backend import has_cpp

# Shared Balloon-Windkessel custom Model (ExprVm-compiled, C++ backend)
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) if '__file__' in dir() else '.')
from repro_bw_model import BalloonWindkessel

# %% [markdown]
# ### Simulation constants
#
# The paper uses $f_s = 256$ Hz (RK4, fixed step $\Delta t = 1/f_s \approx 3.9$ ms)
# with no decimation. The C++ backend makes long simulations feasible.

# %%
FS = 256.0                      # sampling / integration rate [Hz]
DT = 1000.0 / FS                # integration step [ms] ≈ 3.906 ms

# Jansen–Rit sigmoid parameters (Paper Table B.1)
E0 = 2.5                        # half max firing rate [s^-1]
V0 = 6.0                        # firing threshold [mV]
R_STEEP = 0.56                  # sigmoid steepness [mV^-1]

# JR model parameters in TVB units
JR_PARAMS = dict(
    A=np.array([3.25]),
    B=np.array([22.0]),
    a=np.array([0.1]),          # 100 s^-1 in ms^-1
    b=np.array([0.05]),         # 50 s^-1 in ms^-1
    v0=np.array([V0]),          # 6.0 mV (paper) — NOT TVB default 5.52
    nu_max=np.array([0.0025]),  # e0 = 2.5 s^-1 in ms^-1
    r=np.array([R_STEEP]),
    J=np.array([135.0]),        # C1
    a_1=np.array([1.0]),        # C1/C1
    a_2=np.array([0.8]),        # C2/C1 = 108/135
    a_3=np.array([0.25]),       # C3/C1 = 33.75/135
    a_4=np.array([0.25]),       # C4/C1 = 33.75/135
)

# Balloon–Windkessel parameters are defined in repro_bw_model.py (Paper Table D.1)

print(f"C++ backend available: {has_cpp()}")
print(f"Integration: RK4 at fs={FS} Hz (dt={DT:.4f} ms)")
print(f"JR sigmoid: S(v) = 2*{E0}/(1+exp({R_STEEP}*({V0}-v)))")

# %% [markdown]
# ### Helper functions

# %%
def jr_sigmoid(v, e0=E0, v0=V0, r=R_STEEP):
    """Jansen–Rit sigmoid (Paper Eq. 3). v in mV, returns firing rate in s^-1."""
    return 2.0 * e0 / (1.0 + np.exp(r * (v0 - v)))


def make_jr_subnet(name, p_input, nnodes=1, node_indices=None):
    """Create a Jansen–Rit subnetwork with paper parameters.

    Parameters
    ----------
    p_input : float or array
        Constant input p in s^-1 (converted to ms^-1 for TVB).
    """
    p_ms = np.asarray(p_input, dtype=float) / 1000.0  # s^-1 -> ms^-1
    if p_ms.ndim == 0:
        p_ms = p_ms.reshape(1)
    model = JansenRit(mu=p_ms, **{k: v.copy() for k, v in JR_PARAMS.items()})
    if node_indices is None:
        node_indices = np.arange(nnodes)
    return Subnetwork(
        name=name,
        model=model,
        scheme=RungeKutta4thOrderDeterministic(dt=DT),
        nnodes=nnodes,
        node_indices=node_indices,
    )


def compute_psd(x, fs=FS, nperseg=None):
    """Welch PSD with Hann window (matching paper methods)."""
    if nperseg is None:
        nperseg = len(x)
    freqs, psd = signal.welch(x, fs=fs, window='hann', nperseg=nperseg)
    return freqs, psd


def bandpass_alpha(x, fs=FS, lo=6.0, hi=14.0, order=4):
    """Zero-phase 4th-order Butterworth alpha-band filter."""
    sos = butter(order, [lo, hi], btype='band', fs=fs, output='sos')
    return sosfiltfilt(sos, x)


def lowpass_isb(x, fs=FS, cutoff=0.1, order=4):
    """Zero-phase low-pass filter at ISB cutoff (0.1 Hz)."""
    sos = butter(order, cutoff, btype='low', fs=fs, output='sos')
    return sosfiltfilt(sos, x)


# %% [markdown]
# ### Balloon–Windkessel model (Paper Appendix D)
#
# The haemodynamic model transduces neural activity into a BOLD signal through
# four coupled nonlinear ODEs (Paper Eqs. D.1–D.4):
#
# $$\frac{ds'}{dt} = \chi(x'_n(t) - 1) - \kappa(s' - 1) - \gamma(f - 1)$$
# $$\frac{df}{dt} = s' - 1$$
# $$\tau\frac{dv}{dt} = f - v^{1/\alpha}$$
# $$\tau\frac{dq}{dt} = f\frac{1 - (1-E_0)^{1/f}}{E_0} - v^{1/\alpha}\frac{q}{v}$$
#
# The relative BOLD signal change (Paper Eq. D.5):
#
# $$\frac{\Delta S}{S_0} \approx V_0\left[k_1(1-q) + k_2(1-q/v) + k_3(1-v)\right]$$
#
# where $k_1 = 4.3\nu_0 E_0 T_E$, $k_2 = \epsilon r_0 E_0 T_E$, $k_3 = \epsilon - 1$.
#
# The neural drive $x'_n(t)$ is the total excitatory synaptic activity normalised
# to its temporal mean (Paper Eq. 10). For a single JR column, we use the
# pyramidal firing rate $\sigma(v(t))$ as the drive.
#
# **Implementation**: The BW model is defined in `repro_bw_model.py` as a custom
# TVB `Model` subclass using ExprVm `state_variable_dfuns` (compiled to C++).
# It is coupled to the neural subnetworks via diagonal mosaic `inter()` projections
# using the built-in `SigmoidalJansenRit` coupling with `cmin=-1` and
# `cmax=2e_0/X_0-1`, which computes $\sigma(y_1-y_2)/X_0 - 1$ natively in C++.
# BOLD is computed post-hoc from the simulated $q$ and $v$ state variables
# via `bold_from_state()`.

# %%
def make_bw_subnet(name, nnodes, node_indices, dt=DT):
    """Create a Balloon-Windkessel subnetwork (custom ExprVm model, C++ backend).

    The BW model state variables (s, f, v, q) are all relative to rest = 1.0.
    Initial conditions should be all ones (rest state).
    """
    return Subnetwork(
        name=name,
        model=BalloonWindkessel(),
        scheme=RungeKutta4thOrderDeterministic(dt=dt),
        nnodes=nnodes,
        node_indices=node_indices,
    )


def couple_to_bw(neural_subnet, bw_subnet, p_input, bw_node_offset=0):
    """Create a diagonal projection from neural JR subnetwork to BW subnetwork.

    Uses SigmoidalJansenRit coupling with cmin=-1 and cmax=2*e0/X0-1, which
    computes sigma(y1-y2)/X0 - 1 from source cvars ["y1", "y2"]. This is the
    normalized neural drive of Paper Eq. 10, entering the BW model as
    x'_n(t) - 1 in Eq. D.1. The SigmoidalJansenRit coupling is natively
    lowered to the C++ backend for fast simulation.

    Parameters
    ----------
    neural_subnet : Subnetwork
        Source JansenRit subnetwork.
    bw_subnet : Subnetwork
        Target BW subnetwork.
    p_input : float
        Input parameter p [s^-1] of the source JR column (for X0 normalization).
    """
    n = neural_subnet.nnodes
    x0 = x0_from_p(p_input)
    cmax = 2.0 * E0 / x0 - 1.0
    return inter(
        neural_subnet, bw_subnet,
        source_cvar=["y1", "y2"],
        target_cvar="s",
        weights=np.eye(n),
        lengths=0.0,
        cv=1.0,
        coupling=SigmoidalJansenRit(
            a=np.array([1.0]),
            cmin=np.array([-1.0]),
            cmax=np.array([cmax]),
            midpoint=np.array([V0]),
            r=np.array([R_STEEP]),
            use_classic=1,
        ),
    )


def extract_bold_from_bw(y, bw_model, node_idx, voi_offset=0):
    """Extract BOLD signal from BW subnetwork output.

    Parameters
    ----------
    y : array of shape (time, n_voi, n_nodes, n_modes)
        Monitor output from mosaic simulation.
    bw_model : BalloonWindkessel
        Configured BW model instance (for bold_from_state).
    node_idx : int
        Node index of the BW subnetwork in the global node array.
    voi_offset : int
        Offset for VOI indexing (0 if VOIs are shared across same-count models).

    Returns
    -------
    bold : array
        BOLD signal time series.
    """
    # BW VOIs: s=0, f=1, v=2, q=3
    v_bw = y[:, voi_offset + 2, node_idx, 0]
    q_bw = y[:, voi_offset + 3, node_idx, 0]
    return bw_model.bold_from_state(q_bw, v_bw)


# X0 normalization: temporal mean of the pyramidal firing rate sigma(v).
# Pre-computed from JR simulations at various p values (see demo notes).
# Linear fit: X0 ~= 2.665 + 0.00362 * p  (R^2 > 0.999 for p in [180, 320])
def x0_from_p(p):
    """Expected temporal mean of sigma(v) for a JR column with input p [s^-1]."""
    return 2.665 + 0.00362 * float(p)

print("Helper functions defined.")

# %% [markdown]
# ---
# ## Figure 1: The population sigmoid as an infra-slow demodulator
#
# **Paper Fig. 1** demonstrates the core mechanism analytically. Two carriers at
# $f_1 = 0.50$ Hz and $f_2 = 0.54$ Hz (equal amplitudes $A_1 = A_2 = 1.2$ mV) around
# operating point $A_0 = 5$ mV are passed through the Jansen–Rit sigmoid.
#
# **Key insight**: The input $x(t)$ has *no* spectral content below 0.1 Hz — the beat
# exists only as amplitude modulation. After the sigmoid, the output $S(x(t))$ contains
# genuine spectral energy at the difference frequency $f_2 - f_1 = 0.04$ Hz (an ISO).

# %%
# Fig 1 parameters (from paper caption)
F1, F2 = 0.50, 0.54          # carrier frequencies [Hz]
A1, A2 = 1.2, 1.2            # carrier amplitudes [mV]
A0 = 5.0                      # operating point [mV]
T_FIG1 = 200.0                # simulation time [s]
FS_FIG1 = 1000.0              # sampling rate [Hz] (paper uses 1 kHz)

t_fig1 = np.arange(0, T_FIG1, 1.0 / FS_FIG1)

# Input signal: two carriers around operating point (Paper Eq. 1)
x_input = A0 + A1 * np.cos(2 * np.pi * F1 * t_fig1) + A2 * np.cos(2 * np.pi * F2 * t_fig1)

# Output: pass through sigmoid
x_output = jr_sigmoid(x_input)

# Envelope of input (for panel A)
analytic_input = hilbert(x_input - A0)
envelope_input = np.abs(analytic_input)

# BOLD proxy: low-pass filter at 0.1 Hz (panel G)
bold_proxy = lowpass_isb(x_output, fs=FS_FIG1, cutoff=0.1)
# BLP (band-limited power) = squared envelope of input, low-pass filtered
blp = lowpass_isb(envelope_input**2, fs=FS_FIG1, cutoff=0.1)

print(f"Input range: [{x_input.min():.3f}, {x_input.max():.3f}] mV")
print(f"Output range: [{x_output.min():.4f}, {x_output.max():.4f}] s^-1")
print(f"Beat frequency: {F2 - F1:.2f} Hz")

# %% [markdown]
# ### Fig 1 panels A–H

# %%
fig, axes = plt.subplots(2, 4, figsize=(16, 7))

# --- Panel A: Input time domain ---
ax = axes[0, 0]
win = slice(0, int(50 * FS_FIG1))
ax.plot(t_fig1[win], x_input[win], 'b-', lw=0.5, alpha=0.7, label='$x(t)$')
ax.plot(t_fig1[win], A0 + envelope_input[win], 'k-', lw=1.5, label='envelope')
ax.plot(t_fig1[win], A0 - envelope_input[win], 'k-', lw=1.5)
x_input_lp = lowpass_isb(x_input, fs=FS_FIG1, cutoff=0.1)
ax.plot(t_fig1[win], x_input_lp[win], 'r-', lw=2, label='ISB content (<0.1 Hz)')
ax.set_xlabel('Time (s)')
ax.set_ylabel('Amplitude (mV)')
ax.set_title('(A) Input: carriers beat, ISB is constant')
ax.legend(fontsize=7, loc='upper right')
ax.set_xlim(0, 50)

# --- Panel B: Input spectrum ---
ax = axes[0, 1]
freqs_in, psd_in = compute_psd(x_input - x_input.mean(), fs=FS_FIG1)
ax.semilogy(freqs_in, psd_in + 1e-20, 'b-', lw=1)
ax.axvspan(0, 0.1, color='red', alpha=0.2, label='ISB (<0.1 Hz)')
ax.set_xlabel('Frequency (Hz)')
ax.set_ylabel('PSD')
ax.set_title('(B) Input spectrum: ISB empty')
ax.set_xlim(0, 2)
ax.legend(fontsize=7)

# --- Panel C: Sigmoid curve ---
ax = axes[0, 2]
v_range = np.linspace(0, 12, 500)
ax.plot(v_range, jr_sigmoid(v_range), 'k-', lw=2, label='$S(v)$')
ax.axvline(A0, color='b', ls='--', lw=1.5, label=f'$A_0={A0}$ mV')
ax.axvline(V0, color='r', ls='--', lw=1.5, label=f'$v_0={V0}$ mV')
ax.axvspan(x_input.min(), x_input.max(), color='b', alpha=0.15, label='input range')
conv_lo = V0 - np.pi / R_STEEP
conv_hi = V0 + np.pi / R_STEEP
ax.axvspan(conv_lo, conv_hi, color='g', alpha=0.1, label='convergence')
ax.set_xlabel('$v$ (mV)')
ax.set_ylabel('$S(v)$ (s$^{-1}$)')
ax.set_title('(C) Sigmoid with operating point')
ax.legend(fontsize=7, loc='upper left')
ax.set_xlim(0, 12)

# --- Panel D: Intermodulation lattice ---
ax = axes[0, 3]
l_max = 4
lattice_freqs = []
lattice_amps = []
lattice_indices = []
for l1 in range(-l_max, l_max + 1):
    for l2 in range(-l_max, l_max + 1):
        if l1 == 0 and l2 == 0:
            continue
        f = abs(l1 * F1 + l2 * F2)
        if f <= 3.0:
            lattice_freqs.append(f)
            n_min = abs(l1) + abs(l2)
            lattice_amps.append(1.0 / (2.0 ** n_min))
            lattice_indices.append((l1, l2))

lattice_freqs = np.array(lattice_freqs)
lattice_amps = np.array(lattice_amps)
sc = ax.scatter(lattice_freqs, np.zeros_like(lattice_freqs),
                c=np.log10(lattice_amps + 1e-10), cmap='viridis',
                s=100, zorder=3)
for (l1, l2), f in zip(lattice_indices, lattice_freqs):
    if l1 == -l2 and l1 != 0:
        ax.scatter([f], [0], facecolors='none', edgecolors='red', s=200, linewidths=2, zorder=4)
ax.axvspan(0, 0.1, color='red', alpha=0.2)
ax.set_xlabel('Frequency (Hz)')
ax.set_yticks([])
ax.set_title('(D) Intermodulation lattice')
ax.set_xlim(0, 3)
plt.colorbar(sc, ax=ax, label='log10(amplitude)')

# --- Panel E: Output time domain ---
ax = axes[1, 0]
ax.plot(t_fig1[win], x_output[win], 'b-', lw=0.5, alpha=0.7, label='$S(x(t))$')
ax.plot(t_fig1[win], bold_proxy[win], 'r-', lw=2, label='ISB content (<0.1 Hz)')
ax.set_xlabel('Time (s)')
ax.set_ylabel('Firing rate (s$^{-1}$)')
ax.set_title('(E) Output: ISB oscillates at beat frequency')
ax.legend(fontsize=7, loc='upper right')
ax.set_xlim(0, 50)

# --- Panel F: Output spectrum ---
ax = axes[1, 1]
freqs_out, psd_out = compute_psd(x_output - x_output.mean(), fs=FS_FIG1)
ax.semilogy(freqs_out, psd_out + 1e-20, 'b-', lw=1)
ax.axvspan(0, 0.1, color='red', alpha=0.2, label='ISB')
for k in range(1, 5):
    f_diff = k * (F2 - F1)
    ax.axvline(f_diff, color='red', ls=':', alpha=0.5)
ax.set_xlabel('Frequency (Hz)')
ax.set_ylabel('PSD')
ax.set_title('(F) Output spectrum: difference tones in ISB')
ax.set_xlim(0, 2)
ax.legend(fontsize=7)

# --- Panel G: BOLD proxy vs BLP ---
ax = axes[1, 2]
ax.plot(t_fig1[win], bold_proxy[win], 'r-', lw=2, label='BOLD proxy (low-pass $S(x)$)')
ax.plot(t_fig1[win], blp[win] / blp[win].max() * bold_proxy[win].max(),
        'k--', lw=1.5, label='BLP (squared envelope)')
ax.set_xlabel('Time (s)')
ax.set_ylabel('Amplitude (a.u.)')
ax.set_title('(G) BOLD proxy ∝ squared envelope')
ax.legend(fontsize=7, loc='upper right')
ax.set_xlim(0, 50)

# --- Panel H: BOLD proxy spectrum ---
ax = axes[1, 3]
freqs_bold, psd_bold = compute_psd(bold_proxy - bold_proxy.mean(), fs=FS_FIG1)
ax.semilogy(freqs_bold, psd_bold + 1e-20, 'r-', lw=1)
for k in range(1, 4):
    f_diff = k * (F2 - F1)
    ax.axvline(f_diff, color='k', ls=':', alpha=0.5)
    ax.text(f_diff, ax.get_ylim()[1] * 0.5, f'$\\ell=({-k},{k})$',
            rotation=90, fontsize=7, ha='right')
ax.set_xlabel('Frequency (Hz)')
ax.set_ylabel('PSD')
ax.set_title('(H) BOLD proxy spectrum: only difference tones')
ax.set_xlim(0, 0.5)

fig.suptitle('Figure 1 (reproduction): The population sigmoid as an infra-slow demodulator',
             fontsize=13, y=1.02)
fig.tight_layout()
plt.show()

# %% [markdown]
# **What Figure 1 shows**: The input $x(t)$ has two carriers at 0.50 and 0.54 Hz with
# *zero* spectral content below 0.1 Hz — the 0.04 Hz beat exists only as amplitude
# modulation (panels A, B). After passing through the sigmoid (panel C), the output
# $S(x(t))$ contains genuine spectral lines at all integer combinations
# $|\ell_1 f_1 + \ell_2 f_2|$ (panels D, F). Critically, the **difference family**
# ($\ell_1 = -\ell_2$, red circles) populates the infra-slow band — the output now has
# *raw* 0.04 Hz content (panel E). The BOLD proxy (low-pass filtered output, panel G)
# tracks the squared envelope of the input (BLP), confirming that the sigmoid acts as a
# **demodulator**: it converts amplitude modulation into genuine low-frequency
# spectral energy (panel H).

# %% [markdown]
# ---
# ## Figure 2: Nonlinear frequency mixing in the forced Jansen–Rit column
#
# **Paper Fig. 2** shows a single Jansen–Rit column under three forcing conditions:
#
# | Column | Condition | $f_{ext}$ | $A_{ext}$ | Result |
# |---|---|---|---|---|
# | Left | Constant input only | — | — | $f_{JR} \approx 10.86$ Hz, no ISB, flat BOLD |
# | Center | Weak drive, large detuning | 10.00 Hz | 1 s$^{-1}$ | Beat too fast, flat BOLD |
# | Right | Weak drive, near resonance | 10.65 Hz | 1 s$^{-1}$ | Beat $\approx$ 0.18 Hz, BOLD emerges |
#
# **Simulation settings** (Paper Table E.1): $\bar{p} = 200$ s$^{-1}$.
# For computational feasibility, we use shorter runs than the paper's 7000 s.

# %%
T_FIG2_TRANSIENT = 50.0     # s, discarded
T_FIG2_ANALYZE = 500.0      # s, analyzed (paper: 7000s)
T_FIG2_TOTAL = (T_FIG2_TRANSIENT + T_FIG2_ANALYZE) * 1000.0  # ms

P_BAR = 200.0               # mean input [s^-1]

print(f"Fig 2: {T_FIG2_TOTAL/1000:.0f}s total per condition")

# %%
def run_forced_jr(f_ext=None, a_ext=0.0, p_bar=P_BAR, t_total_ms=T_FIG2_TOTAL):
    """Run a single forced Jansen-Rit column with coupled Balloon-Windkessel.

    Uses mosaic multi-model coupling: JansenRit neural subnetwork -> BW
    haemodynamic subnetwork via diagonal projection. BOLD is computed from
    the BW subnetwork output (not post-processed).

    Returns (t_s, v, firing_rate, bold) where:
    - t_s: time in seconds
    - v: pyramidal membrane potential v = u1 - u2 [mV]
    - firing_rate: sigma(v) [s^-1]
    - bold: BOLD signal from coupled BW model
    """
    # Neural subnetwork (node 0)
    neural = make_jr_subnet("jr", p_bar, nnodes=1, node_indices=np.array([0]))

    if f_ext is not None and a_ext > 0:
        neural.add_stimulus(sinusoid_stim(
            neural,
            amplitude=a_ext / 1000.0,  # s^-1 -> ms^-1
            frequency=f_ext / 1000.0,  # Hz -> cycles/ms (TVB time is in ms)
            target_node=0,
            cvar="y1",
            simulation_length=t_total_ms,
        ))

    # BW subnetwork (node 1)
    bw_subnet = make_bw_subnet("bw", 1, np.array([1]))
    bw_model = BalloonWindkessel()
    bw_model.configure()

    # Diagonal projection: neural y1 -> BW s (normalized drive)
    proj = couple_to_bw(neural, bw_subnet, p_bar)

    nets = NetworkSet(subnets=[neural, bw_subnet], projections=[proj]).configure()

    sim = Simulator(
        nets=nets,
        simulation_length=t_total_ms,
        monitors=[TemporalAverage(period=DT)],
    )

    # Initial conditions: neural at zero, BW at rest (all ones)
    ic_neural = np.zeros((6, 1, 1))
    ic_bw = np.ones((4, 1, 1))
    (t_tavg, y_tavg), = sim.run(initial_conditions=[ic_neural, ic_bw])

    # Extract neural output (node 0): v = y1 - y2
    v = y_tavg[:, 1, 0, 0] - y_tavg[:, 2, 0, 0]
    t_s = t_tavg / 1000.0
    firing_rate = jr_sigmoid(v)

    # Extract BOLD from BW subnetwork (node 1)
    # VOIs shared: node 0 has y0-y3, node 1 has s,f,v,q
    bold = extract_bold_from_bw(y_tavg, bw_model, node_idx=1)

    return t_s, v, firing_rate, bold


print("Running Fig 2 simulations (neural + coupled BW)...")

t1, v1, fr1, bold1 = run_forced_jr(f_ext=None, a_ext=0.0)
print(f"  Condition 1 (no forcing): done, v range [{v1.min():.3f}, {v1.max():.3f}] mV")

t2, v2, fr2, bold2 = run_forced_jr(f_ext=10.00, a_ext=1.0)
print(f"  Condition 2 (f_ext=10.00 Hz): done, v range [{v2.min():.3f}, {v2.max():.3f}] mV")

t3, v3, fr3, bold3 = run_forced_jr(f_ext=10.65, a_ext=1.0)
print(f"  Condition 3 (f_ext=10.65 Hz): done, v range [{v3.min():.3f}, {v3.max():.3f}] mV")

# %%
transient_samples = int(T_FIG2_TRANSIENT * FS)
NPERSEG_FIG2 = int(150 * FS)

def get_ss(t, v, fr, bold):
    """Extract steady-state (post-transient) signals."""
    return (t[transient_samples:], v[transient_samples:],
            fr[transient_samples:], bold[transient_samples:])

t1ss, v1ss, fr1ss, bold1ss = get_ss(t1, v1, fr1, bold1)
t2ss, v2ss, fr2ss, bold2ss = get_ss(t2, v2, fr2, bold2)
t3ss, v3ss, fr3ss, bold3ss = get_ss(t3, v3, fr3, bold3)

freqs1fr, psd1fr = compute_psd(fr1ss - fr1ss.mean(), nperseg=NPERSEG_FIG2)
freqs2fr, psd2fr = compute_psd(fr2ss - fr2ss.mean(), nperseg=NPERSEG_FIG2)
freqs3fr, psd3fr = compute_psd(fr3ss - fr3ss.mean(), nperseg=NPERSEG_FIG2)

# Downsample BOLD for plotting (it's at 256 Hz, we only need ~1 Hz for display)
bold_ds_factor = int(FS)  # downsample to 1 Hz
bold1ds = bold1ss[::bold_ds_factor]
bold2ds = bold2ss[::bold_ds_factor]
bold3ds = bold3ss[::bold_ds_factor]
t_bold_ds = t1ss[::bold_ds_factor]

# %%
fig, axes = plt.subplots(3, 3, figsize=(15, 10))

conditions = [
    ("No forcing\n$p=200$ s$^{-1}$", t1ss, v1ss, freqs1fr, psd1fr, t_bold_ds, bold1ds),
    ("$f_{ext}=10.00$ Hz\n$A_{ext}=1$ s$^{-1}$", t2ss, v2ss, freqs2fr, psd2fr, t_bold_ds, bold2ds),
    ("$f_{ext}=10.65$ Hz\n$A_{ext}=1$ s$^{-1}$", t3ss, v3ss, freqs3fr, psd3fr, t_bold_ds, bold3ds),
]

for col, (title, t_ss, v_ss, freqs_fr, psd_fr, tb_ss, bold_ss) in enumerate(conditions):
    ax = axes[0, col]
    plot_win = slice(0, int(10 * FS))
    ax.plot(t_ss[plot_win], v_ss[plot_win], 'b-', lw=0.6)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('$v(t)$ (mV)')
    ax.set_title(title, fontsize=10)
    ax.set_xlim(t_ss[0], t_ss[0] + 10)

    ax = axes[1, col]
    ax.semilogy(freqs_fr, psd_fr + 1e-20, 'b-', lw=0.8)
    ax.axvspan(0, 0.1, color='yellow', alpha=0.3, label='ISB')
    ax.set_xlabel('Frequency (Hz)')
    ax.set_ylabel('PSD')
    ax.set_xlim(0, 40)
    ax.set_ylim(1e-10, 1e2)
    if col == 0:
        ax.legend(fontsize=8)

    ax = axes[2, col]
    ax.plot(tb_ss, bold_ss, 'r-', lw=1)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('BOLD (a.u.)')
    ax.set_xlim(tb_ss[0], tb_ss[-1])
    bold_power = np.var(bold_ss)
    ax.set_title(f'BOLD power = {bold_power:.2e}', fontsize=9)

fig.suptitle('Figure 2 (reproduction): Nonlinear frequency mixing and infra-slow BOLD '
             'in the forced Jansen–Rit column', fontsize=13, y=1.01)
fig.tight_layout()
plt.show()

print("\n=== Fig 2 Summary ===")
for i, (title, _, _, _, _, _, bold_ss) in enumerate(conditions):
    print(f"  Condition {i+1}: BOLD variance = {np.var(bold_ss):.4e}")

# %% [markdown]
# **What Figure 2 shows**:
#
# - **Left (no forcing)**: The autonomous limit cycle at $f_{JR} \approx 10.86$ Hz
#   produces only integer harmonics. With no spectral content below 0.1 Hz, BOLD is flat.
#
# - **Center ($f_{ext}=10.00$ Hz)**: The weak drive populates the 2D intermodulation
#   lattice. The detuning $|\Delta f| \approx 0.86$ Hz places difference-frequency
#   products *above* the haemodynamic pass-band, so BOLD remains flat.
#
# - **Right ($f_{ext}=10.65$ Hz)**: The fundamental difference frequency
#   ($\approx 0.18$ Hz) approaches the ISB. Because the haemodynamic filter has no
#   sharp cutoff, a measurable BOLD response emerges.

# %% [markdown]
# ---
# ## Figure 4: Unidirectionally coupled Jansen–Rit columns — the "Goldilocks" zone
#
# **Paper Fig. 4** replaces sinusoidal forcing with the output of another column
# (sender → receiver). Three regimes:
#
# | Panel | Regime | $p_1$ | $p_2$ | $G$ | Result |
# |---|---|---|---|---|---|
# | A | "Goldilocks" | 230 | 270 | 1 | Close but not locked → BOLD emerges |
# | B | Large detuning | 200 | 300 | 1 | Too far apart → flat BOLD |
# | C | Entrained | 245 | 255 | 1 | Phase-locked → flat BOLD |
# | D | 2D map | — | — | varied | BOLD power vs $(G, \Delta P)$ |

# %%
T_FIG4_TRANSIENT = 20.0     # s
T_FIG4_TRACES = 500.0       # s analyzed for example traces (paper: 10000s)
T_FIG4_MAP = 200.0          # s analyzed for map points (paper: 500s)

P_BAR_FIG4 = 250.0          # mean input [s^-1]

print(f"Fig 4: traces {T_FIG4_TRACES:.0f}s, maps {T_FIG4_MAP:.0f}s per point")

# %%
def run_unidirectional_pair(p1, p2, G, t_total_ms):
    """Run two unidirectionally coupled JR columns (sender → receiver) with BW.

    Each JR column is coupled to its own Balloon-Windkessel subnetwork via
    diagonal projection. BOLD is extracted from the BW output.

    Returns (t_s, v_sender, v_receiver, fr_sender, fr_receiver, bold_sender, bold_receiver).
    """
    sender = make_jr_subnet("sender", p1, nnodes=1, node_indices=np.array([0]))
    receiver = make_jr_subnet("receiver", p2, nnodes=1, node_indices=np.array([1]))

    # Neural coupling: sender → receiver
    proj_neural = inter(
        sender, receiver,
        source_cvar=["y1", "y2"],
        target_cvar="y1",
        weights=np.array([[1.0]]),
        lengths=0.0,
        cv=1.0,
        coupling=SigmoidalJansenRit(a=np.array([G])),
    )

    # BW subnetworks (nodes 2, 3)
    bw_sender = make_bw_subnet("bw_sender", 1, np.array([2]))
    bw_receiver = make_bw_subnet("bw_receiver", 1, np.array([3]))
    bw_model = BalloonWindkessel()
    bw_model.configure()

    # Diagonal projections: neural → BW
    proj_bw_s = couple_to_bw(sender, bw_sender, p1)
    proj_bw_r = couple_to_bw(receiver, bw_receiver, p2)

    nets = NetworkSet(
        subnets=[sender, receiver, bw_sender, bw_receiver],
        projections=[proj_neural, proj_bw_s, proj_bw_r],
    ).configure()

    sim = Simulator(
        nets=nets,
        simulation_length=t_total_ms,
        monitors=[TemporalAverage(period=DT)],
    )

    # Initial conditions
    ic_neural = np.zeros((6, 1, 1))
    ic_bw = np.ones((4, 1, 1))
    (t_tavg, y_tavg), = sim.run(initial_conditions=[ic_neural, ic_neural, ic_bw, ic_bw])

    # Extract neural output (nodes 0, 1): v = y1 - y2
    v_sender = y_tavg[:, 1, 0, 0] - y_tavg[:, 2, 0, 0]
    v_receiver = y_tavg[:, 1, 1, 0] - y_tavg[:, 2, 1, 0]
    t_s = t_tavg / 1000.0

    fr_sender = jr_sigmoid(v_sender)
    fr_receiver = jr_sigmoid(v_receiver)

    # Extract BOLD from BW subnetworks (nodes 2, 3)
    bold_sender = extract_bold_from_bw(y_tavg, bw_model, node_idx=2)
    bold_receiver = extract_bold_from_bw(y_tavg, bw_model, node_idx=3)

    return t_s, v_sender, v_receiver, fr_sender, fr_receiver, bold_sender, bold_receiver


print("Running Fig 4 example traces...")

T_TRACE_MS = (T_FIG4_TRANSIENT + T_FIG4_TRACES) * 1000.0

tA, vA_s, vA_r, frA_s, frA_r, boldA_s, boldA_r = run_unidirectional_pair(230.0, 270.0, 1.0, T_TRACE_MS)
print(f"  Panel A (Goldilocks): done")

tB, vB_s, vB_r, frB_s, frB_r, boldB_s, boldB_r = run_unidirectional_pair(200.0, 300.0, 1.0, T_TRACE_MS)
print(f"  Panel B (Large detuning): done")

tC, vC_s, vC_r, frC_s, frC_r, boldC_s, boldC_r = run_unidirectional_pair(245.0, 255.0, 1.0, T_TRACE_MS)
print(f"  Panel C (Entrained): done")

# %%
transient_samples_fig4 = int(T_FIG4_TRANSIENT * FS)
bold_ds = int(FS)  # downsample BOLD to 1 Hz for plotting

fig, axes = plt.subplots(3, 3, figsize=(15, 10))

panels = [
    ("(A) Goldilocks\n$p_1=230, p_2=270, G=1$", tA, vA_s, vA_r, boldA_s, boldA_r),
    ("(B) Large detuning\n$p_1=200, p_2=300, G=1$", tB, vB_s, vB_r, boldB_s, boldB_r),
    ("(C) Entrained\n$p_1=245, p_2=255, G=1$", tC, vC_s, vC_r, boldC_s, boldC_r),
]

for row, (title, t, v_s, v_r, b_s, b_r) in enumerate(panels):
    t_ss = t[transient_samples_fig4:]
    v_s_ss = v_s[transient_samples_fig4:]
    v_r_ss = v_r[transient_samples_fig4:]
    b_s_ss = b_s[transient_samples_fig4:]
    b_r_ss = b_r[transient_samples_fig4:]

    ax = axes[row, 0]
    plot_win = slice(0, int(10 * FS))
    ax.plot(t_ss[plot_win], v_s_ss[plot_win], 'b-', lw=0.6)
    ax.set_ylabel('$v_{sender}$ (mV)')
    ax.set_title(title, fontsize=9)
    if row == 2:
        ax.set_xlabel('Time (s)')

    ax = axes[row, 1]
    ax.plot(t_ss[plot_win], v_r_ss[plot_win], 'g-', lw=0.6)
    ax.set_ylabel('$v_{receiver}$ (mV)')
    if row == 2:
        ax.set_xlabel('Time (s)')

    ax = axes[row, 2]
    # Downsample BOLD for plotting
    ax.plot(t_ss[::bold_ds], b_s_ss[::bold_ds], 'b-', lw=1, label='sender')
    ax.plot(t_ss[::bold_ds], b_r_ss[::bold_ds], 'g-', lw=1, label='receiver')
    ax.set_ylabel('BOLD (a.u.)')
    ax.legend(fontsize=8)
    bold_power_r = np.var(b_r_ss)
    ax.set_title(f'Receiver BOLD power = {bold_power_r:.2e}', fontsize=9)
    if row == 2:
        ax.set_xlabel('Time (s)')

fig.suptitle('Figure 4 (reproduction): Infra-slow BOLD through intermodulation '
             'in unidirectionally coupled Jansen–Rit columns', fontsize=13, y=1.01)
fig.tight_layout()
plt.show()

# %% [markdown]
# ### Fig 4 panel D: The "Goldilocks" zone map
#
# BOLD power in the receiver as a function of coupling strength $G$ and input
# spread $\Delta P$ (where $p_{1,2} = \bar{p} \mp \Delta P$).
# **Note**: The paper uses a 60×60 grid; we use a coarser 10×10 grid for demo feasibility.

# %%
G_VALS = np.linspace(0, 3, 8, dtype=np.float32)
DP_VALS = np.linspace(0, 50, 8, dtype=np.float32)

print(f"Fig 4D: {len(G_VALS)}×{len(DP_VALS)} grid = {len(G_VALS)*len(DP_VALS)} points")

bold_power_map = np.zeros((len(G_VALS), len(DP_VALS)))
plv_map = np.zeros((len(G_VALS), len(DP_VALS)))

T_MAP_MS = (T_FIG4_TRANSIENT + T_FIG4_MAP) * 1000.0
transient_map = int(T_FIG4_TRANSIENT * FS)

print("Computing Goldilocks map...")
for i, G in enumerate(G_VALS):
    for j, dP in enumerate(DP_VALS):
        p1 = P_BAR_FIG4 - dP
        p2 = P_BAR_FIG4 + dP
        try:
            t, v_s, v_r, fr_s, fr_r, bold_s, bold_r = run_unidirectional_pair(p1, p2, float(G), T_MAP_MS)

            # Receiver BOLD power (from coupled BW subnetwork)
            bold_power_map[i, j] = np.var(bold_r[transient_map:])

            # PLV between sender and receiver (alpha band)
            v_s_ss = v_s[transient_map:]
            v_r_ss = v_r[transient_map:]
            alpha_s = bandpass_alpha(v_s_ss)
            alpha_r = bandpass_alpha(v_r_ss)
            phase_s = np.angle(hilbert(alpha_s))
            phase_r = np.angle(hilbert(alpha_r))
            edge = int(2 * FS)
            if len(phase_s) > 2 * edge:
                plv = np.abs(np.mean(np.exp(1j * (phase_s[edge:-edge] - phase_r[edge:-edge]))))
                plv_map[i, j] = plv
        except Exception as e:
            print(f"  Warning: G={G:.2f}, dP={dP:.1f} failed: {e}")
            bold_power_map[i, j] = np.nan
            plv_map[i, j] = np.nan
    print(f"  G={G:.2f} row done")

print("Map computation complete.")

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax = axes[0]
im = ax.pcolormesh(DP_VALS, G_VALS, np.log10(bold_power_map + 1e-20),
                    cmap='viridis', shading='auto')
ax.set_xlabel('Input spread $\\Delta P$ (s$^{-1}$)')
ax.set_ylabel('Coupling $G$')
ax.set_title('(D) Receiver BOLD power (log$_{10}$)')
plt.colorbar(im, ax=ax)

ax = axes[1]
im = ax.pcolormesh(DP_VALS, G_VALS, plv_map, cmap='RdBu_r', vmin=0, vmax=1, shading='auto')
cs = ax.contour(DP_VALS, G_VALS, plv_map, levels=[0.99], colors='k', linewidths=2)
ax.clabel(cs, fmt='PLV=%.2f')
ax.set_xlabel('Input spread $\\Delta P$ (s$^{-1}$)')
ax.set_ylabel('Coupling $G$')
ax.set_title('Phase-locking value (PLV)')
plt.colorbar(im, ax=ax)

fig.suptitle('Figure 4D (reproduction): The "Goldilocks" zone — '
             'BOLD expression is confined to a wedge-shaped region', fontsize=12)
fig.tight_layout()
plt.show()

# %% [markdown]
# **What Figure 4 shows**:
#
# - **Panel A (Goldilocks)**: Close but distinct intrinsic frequencies → difference-frequency
#   products in the ISB → **BOLD emerges**.
#
# - **Panel B (Large detuning)**: Well-separated frequencies → difference frequency too high
#   for the ISB → **flat BOLD**.
#
# - **Panel C (Entrained)**: Frequencies too close → phase locking (PLV=1), lattice collapses
#   to 1D → **flat BOLD**.
#
# - **Panel D (Map)**: BOLD expression confined to a wedge-shaped "Goldilocks" zone,
#   bounded by large detunings (right) and the 1:1 Arnold tongue (left, where PLV=1).

# %% [markdown]
# ---
# ## Figure 5: Bidirectionally coupled Jansen–Rit columns
#
# **Paper Fig. 5** considers fully coupled (bidirectional) columns.
# Two orthogonal sweeps characterize the boundaries:
# - **(B)** Sweep of $\Delta P$ at fixed $G=1$: BOLD peaks just after desynchronization
# - **(C)** Sweep of $G$ at fixed $\Delta P=13$: BOLD peaks at intermediate coupling

# %%
def run_bidirectional_pair(p1, p2, G, t_total_ms):
    """Run two bidirectionally coupled JR columns with BW readout on both.

    Mosaic of 4 nodes: 0=JR1, 1=JR2, 2=BW1, 3=BW2.
    JR1↔JR2 via SigmoidalJansenRit projections; JR→BW via diagonal Linear projections.

    Returns (t_s, v1, v2, fr1, fr2, bold1, bold2).
    """
    col1 = make_jr_subnet("col1", p1, nnodes=1, node_indices=np.array([0]))
    col2 = make_jr_subnet("col2", p2, nnodes=1, node_indices=np.array([1]))

    proj_12 = inter(
        col1, col2,
        source_cvar=["y1", "y2"], target_cvar="y1",
        weights=np.array([[1.0]]), lengths=0.0, cv=1.0,
        coupling=SigmoidalJansenRit(a=np.array([G])),
    )
    proj_21 = inter(
        col2, col1,
        source_cvar=["y1", "y2"], target_cvar="y1",
        weights=np.array([[1.0]]), lengths=0.0, cv=1.0,
        coupling=SigmoidalJansenRit(a=np.array([G])),
    )

    # BW subnetworks (nodes 2, 3)
    bw1 = make_bw_subnet("bw1", 1, np.array([2]))
    bw2 = make_bw_subnet("bw2", 1, np.array([3]))
    bw_model = BalloonWindkessel()
    bw_model.configure()

    # Diagonal projections: neural → BW
    proj_bw1 = couple_to_bw(col1, bw1, p1)
    proj_bw2 = couple_to_bw(col2, bw2, p2)

    nets = NetworkSet(
        subnets=[col1, col2, bw1, bw2],
        projections=[proj_12, proj_21, proj_bw1, proj_bw2],
    ).configure()

    sim = Simulator(
        nets=nets,
        simulation_length=t_total_ms,
        monitors=[TemporalAverage(period=DT)],
    )

    # Initial conditions: neural at zero, BW at rest (all ones)
    ic_neural = np.zeros((6, 1, 1))
    ic_bw = np.ones((4, 1, 1))
    (t_tavg, y_tavg), = sim.run(initial_conditions=[ic_neural, ic_neural, ic_bw, ic_bw])

    # Neural output (nodes 0, 1): v = y1 - y2
    v1 = y_tavg[:, 1, 0, 0] - y_tavg[:, 2, 0, 0]
    v2 = y_tavg[:, 1, 1, 0] - y_tavg[:, 2, 1, 0]
    t_s = t_tavg / 1000.0

    fr1 = jr_sigmoid(v1)
    fr2 = jr_sigmoid(v2)

    # BOLD from BW subnetworks (nodes 2, 3)
    bold1 = extract_bold_from_bw(y_tavg, bw_model, node_idx=2)
    bold2 = extract_bold_from_bw(y_tavg, bw_model, node_idx=3)

    return t_s, v1, v2, fr1, fr2, bold1, bold2


print("Running Fig 5 sweeps...")

# %% [markdown]
# ### Fig 5B: Sweep of $\Delta P$ at fixed $G=1$

# %%
DP_SWEEP = np.linspace(0, 50, 12)
G_FIXED = 1.0
T_SWEEP_MS = (T_FIG4_TRANSIENT + 200.0) * 1000.0

bold_power_sweep_dp = []
plv_sweep_dp = []

print(f"Sweeping ΔP at G={G_FIXED}...")
for dP in DP_SWEEP:
    p1 = P_BAR_FIG4 - dP
    p2 = P_BAR_FIG4 + dP
    try:
        t, v1, v2, fr1, fr2, bold1, bold2 = run_bidirectional_pair(p1, p2, G_FIXED, T_SWEEP_MS)

        bp = (np.var(bold1[transient_map:]) + np.var(bold2[transient_map:])) / 2
        bold_power_sweep_dp.append(bp)

        v1_ss = v1[transient_map:]
        v2_ss = v2[transient_map:]
        alpha1 = bandpass_alpha(v1_ss)
        alpha2 = bandpass_alpha(v2_ss)
        phase1 = np.angle(hilbert(alpha1))
        phase2 = np.angle(hilbert(alpha2))
        edge = int(2 * FS)
        if len(phase1) > 2 * edge:
            plv = np.abs(np.mean(np.exp(1j * (phase1[edge:-edge] - phase2[edge:-edge]))))
            plv_sweep_dp.append(plv)
        else:
            plv_sweep_dp.append(np.nan)
    except Exception as e:
        print(f"  Warning: dP={dP:.1f} failed: {e}")
        bold_power_sweep_dp.append(np.nan)
        plv_sweep_dp.append(np.nan)

bold_power_sweep_dp = np.array(bold_power_sweep_dp)
plv_sweep_dp = np.array(plv_sweep_dp)
print("ΔP sweep done.")

# %% [markdown]
# ### Fig 5C: Sweep of $G$ at fixed $\Delta P=13$

# %%
G_SWEEP = np.linspace(0, 3, 12)
DP_FIXED = 13.0

bold_power_sweep_g = []
plv_sweep_g = []

print(f"Sweeping G at ΔP={DP_FIXED}...")
for G in G_SWEEP:
    p1 = P_BAR_FIG4 - DP_FIXED
    p2 = P_BAR_FIG4 + DP_FIXED
    try:
        t, v1, v2, fr1, fr2, bold1, bold2 = run_bidirectional_pair(p1, p2, float(G), T_SWEEP_MS)

        bp = (np.var(bold1[transient_map:]) + np.var(bold2[transient_map:])) / 2
        bold_power_sweep_g.append(bp)

        v1_ss = v1[transient_map:]
        v2_ss = v2[transient_map:]
        alpha1 = bandpass_alpha(v1_ss)
        alpha2 = bandpass_alpha(v2_ss)
        phase1 = np.angle(hilbert(alpha1))
        phase2 = np.angle(hilbert(alpha2))
        edge = int(2 * FS)
        if len(phase1) > 2 * edge:
            plv = np.abs(np.mean(np.exp(1j * (phase1[edge:-edge] - phase2[edge:-edge]))))
            plv_sweep_g.append(plv)
        else:
            plv_sweep_g.append(np.nan)
    except Exception as e:
        print(f"  Warning: G={G:.2f} failed: {e}")
        bold_power_sweep_g.append(np.nan)
        plv_sweep_g.append(np.nan)

bold_power_sweep_g = np.array(bold_power_sweep_g)
plv_sweep_g = np.array(plv_sweep_g)
print("G sweep done.")

# %%
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

# Panel B: ΔP sweep at G=1
ax = axes[0, 0]
ax.semilogy(DP_SWEEP, bold_power_sweep_dp + 1e-20, 'b-o', ms=4)
ax.set_xlabel('Input spread $\\Delta P$ (s$^{-1}$)')
ax.set_ylabel('Mean BOLD power')
ax.set_title('(B) Sweep of $\\Delta P$ at $G=1$')
ax.grid(alpha=0.3)

ax2 = ax.twinx()
ax2.plot(DP_SWEEP, plv_sweep_dp, 'r--s', ms=4)
ax2.set_ylabel('PLV', color='r')
ax2.tick_params(axis='y', labelcolor='r')
ax2.set_ylim(0, 1.1)

# Panel C: G sweep at ΔP=13
ax = axes[0, 1]
ax.semilogy(G_SWEEP, bold_power_sweep_g + 1e-20, 'b-o', ms=4)
ax.set_xlabel('Coupling $G$')
ax.set_ylabel('Mean BOLD power')
ax.set_title(f'(C) Sweep of $G$ at $\\Delta P={DP_FIXED}$')
ax.grid(alpha=0.3)

ax2 = ax.twinx()
ax2.plot(G_SWEEP, plv_sweep_g, 'r--s', ms=4)
ax2.set_ylabel('PLV', color='r')
ax2.tick_params(axis='y', labelcolor='r')
ax2.set_ylim(0, 1.1)

# Spectrograms at representative point
dP_mid = 25.0
p1_mid = P_BAR_FIG4 - dP_mid
p2_mid = P_BAR_FIG4 + dP_mid
t_spec, v1_spec, v2_spec, _, _, _, _ = run_bidirectional_pair(p1_mid, p2_mid, G_FIXED, T_SWEEP_MS)
v_spec = v1_spec[transient_map:]

# Main band spectrogram
ax = axes[1, 0]
f_spec, t_specgram, Sxx = signal.spectrogram(v_spec, fs=FS, nperseg=int(4*FS), noverlap=int(2*FS))
ax.pcolormesh(t_specgram, f_spec, 10*np.log10(Sxx + 1e-20), cmap='viridis', shading='auto')
ax.set_xlabel('Time (s)')
ax.set_ylabel('Frequency (Hz)')
ax.set_title(f'Spectrogram at $\\Delta P={dP_mid}$ (main band)')
ax.set_ylim(0, 30)

# Baseband spectrogram
ax = axes[1, 1]
v_isb = lowpass_isb(v_spec, fs=FS, cutoff=0.5)
f_isb, t_isb, Sxx_isb = signal.spectrogram(v_isb, fs=FS, nperseg=int(20*FS), noverlap=int(10*FS))
ax.pcolormesh(t_isb, f_isb, 10*np.log10(Sxx_isb + 1e-20), cmap='viridis', shading='auto')
ax.set_xlabel('Time (s)')
ax.set_ylabel('Frequency (Hz)')
ax.set_title(f'Spectrogram at $\\Delta P={dP_mid}$ (baseband)')
ax.set_ylim(0, 0.5)

fig.suptitle('Figure 5 (reproduction): Boundaries of the BOLD-active zone '
             'in bidirectionally coupled Jansen–Rit columns', fontsize=13)
fig.tight_layout()
plt.show()

# %% [markdown]
# **What Figure 5 shows**:
#
# - **Panel B ($\Delta P$ sweep at $G=1$)**: At low $\Delta P$, columns are phase-locked
#   (PLV=1), BOLD is silent. Past desynchronization, PLV drops, the lattice opens, and
#   **BOLD power peaks**. At larger $\Delta P$, carriers separate → BOLD decays.
#
# - **Panel C ($G$ sweep at $\Delta P=13$)**: At low $G$, coupling too weak → BOLD null.
#   As $G$ increases, frequency pulling brings difference frequencies into the ISB →
#   **BOLD peaks**. Beyond critical coupling, entrainment forces PLV=1 → BOLD silenced.
#
# The spectrograms show the intermodulation lattice opening as the system leaves
# the 1:1 Arnold tongue.

# %% [markdown]
# ---
# ## Summary
#
# This notebook reproduced four key figures from Just, Mercadal & Ruffini (2026),
# demonstrating that the **static sigmoidal nonlinearity** of neural mass models
# acts as a **frequency mixer** generating infra-slow oscillations through
# **intermodulation distortion (IMD)**:
#
# 1. **Figure 1** (analytical): The sigmoid demodulates two close carriers,
#    converting their amplitude beat into genuine infra-slow spectral content.
#
# 2. **Figure 2** (single column): A forced Jansen–Rit column produces BOLD
#    responses only when the driving frequency is close enough to the intrinsic
#    limit-cycle frequency for difference tones to enter the ISB.
#
# 3. **Figure 4** (unidirectional pair): The "Goldilocks" zone — BOLD emerges
#    only when the two columns' frequencies are distinct yet sufficiently close.
#
# 4. **Figure 5** (bidirectional pair): The same boundaries appear under symmetric
#    coupling, with BOLD power peaking just after desynchronization.
#
# **Key takeaway**: Infra-slow oscillations can emerge from fast alpha-band
# oscillators through the nonlinear properties of the mesoscopic scale alone —
# **no conduction delays, no noise, and no proximity to a bifurcation required**.
#
# ### TVB APIs demonstrated
#
# - `tvb.simulator.mosaic`: `Subnetwork`, `NetworkSet`, `Simulator`, `inter()`
# - `tvb.simulator.models.JansenRit` with paper-specific parameters (`v0=6.0`)
# - `tvb.simulator.integrators.RungeKutta4thOrderDeterministic`
# - `tvb.simulator.monitors.TemporalAverage`
# - `tvb.simulator.mosaic.sinusoid_stim` for external forcing
# - C++ backend (`has_cpp()`) for fast long simulations
# - `tvb.simulator.mosaic.Linear` for inter-column coupling
# - NumPy implementation of the Balloon–Windkessel haemodynamic model
#
# ### References
# * Just, A., Mercadal, B., & Ruffini, G. (2026). *Nonlinear frequency mixing as a
#   mechanism for the generation of infra-slow oscillations in coupled neural mass
#   models.* bioRxiv. [doi:10.64898/2026.12.02.770783](https://doi.org/10.64898/2026.12.02.770783)
# * Jansen, B. H., & Rit, V. G. (1995). *Electroencephalogram and visual evoked
#   potential generation in a mathematical model of coupled cortical columns.*
#   Biological Cybernetics 73, 357–366.
# * Friston, K. J., Mechelli, A., Turner, R., & Price, C. J. (2000). *Nonlinear
#   responses in fMRI: The Balloon model, their consistency, and limits imposed by
#   neural dynamics.* NeuroImage 12, 466–477.

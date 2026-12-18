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
# # Reproducing Figures from Forrester et al. (2024)
#
# *"Whole brain functional connectivity: Insights from next generation neural mass
# modelling incorporating electrical synapses"*
# (PLoS Comput Biol 20(12): e1012647, [doi:10.1371/journal.pcbi.1012647](https://doi.org/10.1371/journal.pcbi.1012647)).
#
# This notebook reproduces key figures from that paper, which introduces a **next
# generation neural mass model** derived from an exact mean-field reduction of
# spiking QIF (quadratic integrate-and-fire) neurons with **both chemical and
# electrical synapses (gap junctions)**.
#
# **Figures reproduced**
#
# | Figure | Content | Approach |
# |---|---|---|
# | Fig 5 | Example timeseries: $V_E$, $R_E$, $\|Z_E\|$ with envelopes | Custom ExprVm model + C++ backend |
# | Fig 7 | Gap junctions support rich dynamic FC | Custom ExprVm model + mosaic network |
# | Fig 9 | Gap junction coupling modulates FC structure | Parameter sweeps |
#
# The model is implemented as a **custom TVB `Model` subclass** using
# `state_variable_dfuns` — symbolic expressions compiled in-process to C++ ExprVm
# bytecode (same pattern as `custom_model_robinson_eeg_spectra.py`). This gives
# access to TVB's C++ backend, mosaic network API, and parameter sweeps.
#
# > **Note.** This is an independent reproduction, not the authors' code.
# > The authors' C++ code is at [github.com/UoN-Math-Neuro/NFESOLVE](https://github.com/UoN-Math-Neuro/NFESOLVE).

# %% [markdown]
# ## 0. The Model
#
# ### Microscopic level: QIF neurons with chemical and electrical synapses
#
# Each neuron follows quadratic integrate-and-fire dynamics with both chemical
# synapses (conductance-based) and **gap junctions** (electrical synapses,
# ohmic coupling $\kappa_v(\nu_p - \nu_n)$).
#
# ### Mesoscopic level: Ott-Antonsen mean-field reduction (Paper Eqs. 7–9)
#
# For an **excitatory-inhibitory (E-I) pair** with reciprocal and self connections:
#
# $$\tau_a \dot{R}_a = -R_a \sum_b (g_{ab} + \kappa_v^{ab}) + 2R_a V_a + \frac{\Delta_a}{\pi \tau_a}$$
#
# $$\tau_a \dot{V}_a = \eta_0^a + V_a^2 - \pi^2 \tau_a^2 R_a^2 + \sum_b g_{ab}(v_{syn}^{ab} - V_a) + \sum_b \kappa_v^{ab}(V_b - V_a)$$
#
# $$\dot{g}_{ab} = \alpha_{ab}(s_{ab} - g_{ab}), \qquad \dot{s}_{ab} = \alpha_{ab}(\kappa_s^{ab} R_b - s_{ab})$$
#
# where $a, b \in \{E, I\}$. This gives **12 ODEs per brain region**.
#
# ### Kuramoto order parameter (Paper Eq. 6)
#
# $$W = \pi\tau R + iV, \qquad Z = \frac{1 - W^*}{1 + W^*}$$
#
# ### Default parameters (Paper Methods)
#
# | Parameter | E | I | Description |
# |---|---|---|---|
# | $\eta_0$ | -2.5 | 3.0 | Mean background input |
# | $\Delta$ | 0.5 | 0.5 | Cauchy half-width |
# | $\tau$ (s) | 0.011 | 0.012 | Membrane time constant |
# | $\alpha$ (s$^{-1}$) | 50 (EE), 40 (EI) | 50 (IE), 40 (II) | Synaptic rates |
# | $\kappa_s$ | 0.5 (EE), 0.3 (EI) | 0.7 (IE), 0.3 (II) | Chemical coupling |
# | $v_{syn}$ (mV) | 10 (E), -10 (I) | 10 (E), -10 (I) | Reversal potentials |
# | $\kappa_v$ | 0.01 (EE), 0 (EI) | 0 (IE), 0.025 (II) | **Gap junction** coupling |

# %%
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from scipy.signal import hilbert, butter, sosfiltfilt

from tvb.basic.neotraits.api import Final, List, NArray, Range
from tvb.simulator import models, integrators, monitors
from tvb.simulator.mosaic import (
    Subnetwork, NetworkSet, Simulator, intra, inter, Linear,
)
from tvb.simulator.backend import has_cpp

print(f"C++ backend available: {has_cpp()}")

# %% [markdown]
# ## 1. Custom ExprVm Model: `ForresterEIGapJunction`
#
# The model is defined as a TVB `Model` subclass with `state_variable_dfuns` —
# symbolic strings compiled to C++ ExprVm bytecode. All derivatives are scaled
# by `1e-3` because the paper uses seconds while TVB integrates in milliseconds
# (same pattern as the Robinson demo).
#
# **Gap junction note**: Self-gap-junctions ($\kappa_v^{EE}$, $\kappa_v^{II}$)
# contribute to the firing-rate equation as decay terms ($-R_a \kappa_v^{aa}$)
# but have zero net effect on the voltage equation (since $V_a - V_a = 0$).
# Cross-gap-junctions ($\kappa_v^{EI}$, $\kappa_v^{IE}$) provide direct voltage
# coupling $\kappa_v^{ab}(V_b - V_a)$. The paper sets cross-coupling to zero
# (gap junctions are mostly between same-type neurons).

# %%
class ForresterEIGapJunction(models.Model):
    r"""
    E-I pair mean-field model with chemical and electrical (gap junction) synapses,
    from Forrester et al. (2024), PLoS Comput Biol 20(12): e1012647.

    Implements Paper Eqs. 7-9. State variables (12 per node):
      R_E, V_E, R_I, V_I          : firing rates and membrane potentials
      g_EE, g_EI, g_IE, g_II      : synaptic conductances
      s_EE, s_EI, s_IE, s_II      : synaptic gating variables

    Inter-node coupling enters V_E via Coupling_Term_V_E (mosaic projections).
    All derivatives scaled by 1e-3 (paper: seconds; TVB: milliseconds).
    """

    eta_E = NArray(default=np.array([-2.5]), domain=Range(lo=-10.0, hi=10.0, step=0.1))
    eta_I = NArray(default=np.array([3.0]), domain=Range(lo=-10.0, hi=10.0, step=0.1))
    Delta_E = NArray(default=np.array([0.5]), domain=Range(lo=0.0, hi=5.0, step=0.05))
    Delta_I = NArray(default=np.array([0.5]), domain=Range(lo=0.0, hi=5.0, step=0.05))
    tau_E = NArray(default=np.array([0.011]), domain=Range(lo=0.001, hi=0.1, step=0.001))
    tau_I = NArray(default=np.array([0.012]), domain=Range(lo=0.001, hi=0.1, step=0.001))

    alpha_EE = NArray(default=np.array([50.0]), domain=Range(lo=1.0, hi=200.0, step=1.0))
    alpha_EI = NArray(default=np.array([40.0]), domain=Range(lo=1.0, hi=200.0, step=1.0))
    alpha_IE = NArray(default=np.array([50.0]), domain=Range(lo=1.0, hi=200.0, step=1.0))
    alpha_II = NArray(default=np.array([40.0]), domain=Range(lo=1.0, hi=200.0, step=1.0))

    kappa_s_EE = NArray(default=np.array([0.5]), domain=Range(lo=0.0, hi=5.0, step=0.05))
    kappa_s_EI = NArray(default=np.array([0.3]), domain=Range(lo=0.0, hi=5.0, step=0.05))
    kappa_s_IE = NArray(default=np.array([0.7]), domain=Range(lo=0.0, hi=5.0, step=0.05))
    kappa_s_II = NArray(default=np.array([0.3]), domain=Range(lo=0.0, hi=5.0, step=0.05))

    v_syn_EE = NArray(default=np.array([10.0]), domain=Range(lo=-50.0, hi=50.0, step=1.0))
    v_syn_EI = NArray(default=np.array([-10.0]), domain=Range(lo=-50.0, hi=50.0, step=1.0))
    v_syn_IE = NArray(default=np.array([10.0]), domain=Range(lo=-50.0, hi=50.0, step=1.0))
    v_syn_II = NArray(default=np.array([-10.0]), domain=Range(lo=-50.0, hi=50.0, step=1.0))

    kappa_v_EE = NArray(default=np.array([0.01]), domain=Range(lo=0.0, hi=1.0, step=0.005),
                        doc="Gap junction E->E coupling strength")
    kappa_v_EI = NArray(default=np.array([0.0]), domain=Range(lo=0.0, hi=1.0, step=0.005),
                        doc="Gap junction I->E coupling strength")
    kappa_v_IE = NArray(default=np.array([0.0]), domain=Range(lo=0.0, hi=1.0, step=0.005),
                        doc="Gap junction E->I coupling strength")
    kappa_v_II = NArray(default=np.array([0.025]), domain=Range(lo=0.0, hi=1.0, step=0.005),
                        doc="Gap junction I->I coupling strength")

    coupling_terms = Final(default=["Coupling_Term_R_E", "Coupling_Term_V_E"])
    parameter_names = List(of=str, default=[
        "eta_E", "eta_I", "Delta_E", "Delta_I", "tau_E", "tau_I",
        "alpha_EE", "alpha_EI", "alpha_IE", "alpha_II",
        "kappa_s_EE", "kappa_s_EI", "kappa_s_IE", "kappa_s_II",
        "v_syn_EE", "v_syn_EI", "v_syn_IE", "v_syn_II",
        "kappa_v_EE", "kappa_v_EI", "kappa_v_IE", "kappa_v_II",
    ])

    state_variables = (
        "R_E", "V_E", "R_I", "V_I",
        "g_EE", "g_EI", "g_IE", "g_II",
        "s_EE", "s_EI", "s_IE", "s_II",
    )
    _nvar = 12
    cvar = np.array([0, 1], dtype=np.int32)  # R_E (output) and V_E (input) are coupling variables

    state_variable_range = Final(default={
        "R_E": np.array([0.0, 10.0]), "V_E": np.array([-5.0, 5.0]),
        "R_I": np.array([0.0, 10.0]), "V_I": np.array([-5.0, 5.0]),
        "g_EE": np.array([0.0, 5.0]), "g_EI": np.array([0.0, 5.0]),
        "g_IE": np.array([0.0, 5.0]), "g_II": np.array([0.0, 5.0]),
        "s_EE": np.array([0.0, 5.0]), "s_EI": np.array([0.0, 5.0]),
        "s_IE": np.array([0.0, 5.0]), "s_II": np.array([0.0, 5.0]),
    })

    state_variable_boundaries = Final(default={
        "R_E": np.array([0.0, np.inf]), "R_I": np.array([0.0, np.inf]),
    })

    variables_of_interest = List(of=str, choices=state_variables,
                                  default=("R_E", "V_E", "R_I", "V_I"))

    state_variable_dfuns = Final(default={
        "R_E": "1e-3 * (-R_E * (g_EE + g_EI + kappa_v_EE + kappa_v_EI) + 2.0 * R_E * V_E + Delta_E / (math.pi * tau_E)) / tau_E",
        "R_I": "1e-3 * (-R_I * (g_IE + g_II + kappa_v_IE + kappa_v_II) + 2.0 * R_I * V_I + Delta_I / (math.pi * tau_I)) / tau_I",
        "V_E": "1e-3 * (eta_E + V_E**2 - math.pi**2 * tau_E**2 * R_E**2 + g_EE * (v_syn_EE - V_E) + g_EI * (v_syn_EI - V_E) + kappa_v_EI * (V_I - V_E) + Coupling_Term_V_E) / tau_E",
        "V_I": "1e-3 * (eta_I + V_I**2 - math.pi**2 * tau_I**2 * R_I**2 + g_IE * (v_syn_IE - V_I) + g_II * (v_syn_II - V_I) + kappa_v_IE * (V_E - V_I)) / tau_I",
        "g_EE": "1e-3 * alpha_EE * (s_EE - g_EE)",
        "g_EI": "1e-3 * alpha_EI * (s_EI - g_EI)",
        "g_IE": "1e-3 * alpha_IE * (s_IE - g_IE)",
        "g_II": "1e-3 * alpha_II * (s_II - g_II)",
        "s_EE": "1e-3 * alpha_EE * (kappa_s_EE * R_E - s_EE)",
        "s_EI": "1e-3 * alpha_EI * (kappa_s_EI * R_I - s_EI)",
        "s_IE": "1e-3 * alpha_IE * (kappa_s_IE * R_E - s_IE)",
        "s_II": "1e-3 * alpha_II * (kappa_s_II * R_I - s_II)",
    })

    def dfun(self, state_variables, coupling, local_coupling=0.0):
        """NumPy fallback matching state_variable_dfuns (for Python backend parity)."""
        (R_E, V_E, R_I, V_I,
         g_EE, g_EI, g_IE, g_II,
         s_EE, s_EI, s_IE, s_II) = state_variables
        pi = np.pi
        CT_V_E = coupling[1] if coupling is not None and len(coupling) > 1 else 0.0
        s = 1e-3
        return np.array([
            s * (-R_E * (g_EE + g_EI + self.kappa_v_EE + self.kappa_v_EI)
                 + 2.0 * R_E * V_E + self.Delta_E / (pi * self.tau_E)) / self.tau_E,
            s * (self.eta_E + V_E**2 - pi**2 * self.tau_E**2 * R_E**2
                 + g_EE * (self.v_syn_EE - V_E) + g_EI * (self.v_syn_EI - V_E)
                 + self.kappa_v_EI * (V_I - V_E) + CT_V_E) / self.tau_E,
            s * (-R_I * (g_IE + g_II + self.kappa_v_IE + self.kappa_v_II)
                 + 2.0 * R_I * V_I + self.Delta_I / (pi * self.tau_I)) / self.tau_I,
            s * (self.eta_I + V_I**2 - pi**2 * self.tau_I**2 * R_I**2
                 + g_IE * (self.v_syn_IE - V_I) + g_II * (self.v_syn_II - V_I)
                 + self.kappa_v_IE * (V_E - V_I)) / self.tau_I,
            s * self.alpha_EE * (s_EE - g_EE),
            s * self.alpha_EI * (s_EI - g_EI),
            s * self.alpha_IE * (s_IE - g_IE),
            s * self.alpha_II * (s_II - g_II),
            s * self.alpha_EE * (self.kappa_s_EE * R_E - s_EE),
            s * self.alpha_EI * (self.kappa_s_EI * R_I - s_EI),
            s * self.alpha_IE * (self.kappa_s_IE * R_E - s_IE),
            s * self.alpha_II * (self.kappa_s_II * R_I - s_II),
        ])


print("ForresterEIGapJunction model defined.")

# %% [markdown]
# ### Helper functions

# %%
def kuramoto_from_rv(R, V, tau):
    """Compute Kuramoto order parameter Z from R and V (Paper Eq. 6).

    W = pi*tau*R + i*V, Z = (1 - W*)/(1 + W*)
    """
    W = np.pi * tau * R + 1j * V
    Z = (1.0 - np.conj(W)) / (1.0 + np.conj(W))
    return Z


def make_initial_conditions(nnodes, seed=42):
    """Create initial conditions near a reasonable operating point."""
    rng = np.random.default_rng(seed)
    ic = np.zeros((12, nnodes, 1))
    ic[0, :, 0] = 0.05 + 0.01 * rng.standard_normal(nnodes)  # R_E
    ic[1, :, 0] = -1.0 + 0.1 * rng.standard_normal(nnodes)    # V_E
    ic[2, :, 0] = 0.05 + 0.01 * rng.standard_normal(nnodes)  # R_I
    ic[3, :, 0] = -1.0 + 0.1 * rng.standard_normal(nnodes)    # V_I
    return ic


def make_ei_subnet(name, nnodes, kappa_v_EE=0.01, kappa_v_II=0.025,
                   kappa_v_EI=0.0, kappa_v_IE=0.0, dt=0.05, node_indices=None):
    """Create an E-I subnetwork with specified gap junction strengths."""
    model = ForresterEIGapJunction(
        kappa_v_EE=np.array([kappa_v_EE]),
        kappa_v_EI=np.array([kappa_v_EI]),
        kappa_v_IE=np.array([kappa_v_IE]),
        kappa_v_II=np.array([kappa_v_II]),
    )
    if node_indices is None:
        node_indices = np.arange(nnodes)
    return Subnetwork(
        name=name,
        model=model,
        scheme=integrators.HeunDeterministic(dt=dt),
        nnodes=nnodes,
        node_indices=node_indices,
    )


print("Helper functions defined.")

# %% [markdown]
# ## 2. Single E-I pair dynamics: Gap junction ON vs OFF
#
# First, let's examine how gap junction coupling alters the local E-I dynamics.
# With default parameters, gap junctions primarily affect the firing-rate
# equations (as decay terms $-R_a\kappa_v^{aa}$), since self-gap-junctions
# have zero net voltage current ($V_a - V_a = 0$).

# %%
DT = 0.05  # ms
T_SINGLE = 5000.0  # ms (5 seconds)

# Gap junction ON (paper defaults)
subnet_on = make_ei_subnet("ei_on", 1, kappa_v_EE=0.01, kappa_v_II=0.025, dt=DT)
nets_on = NetworkSet(subnets=[subnet_on], projections=[]).configure()
sim_on = Simulator(nets=nets_on, simulation_length=T_SINGLE,
                   monitors=[monitors.TemporalAverage(period=1.0)])
(t_on, y_on), = sim_on.run(initial_conditions=[make_initial_conditions(1)])

# Gap junction OFF
subnet_off = make_ei_subnet("ei_off", 1, kappa_v_EE=0.0, kappa_v_II=0.0, dt=DT)
nets_off = NetworkSet(subnets=[subnet_off], projections=[]).configure()
sim_off = Simulator(nets=nets_off, simulation_length=T_SINGLE,
                    monitors=[monitors.TemporalAverage(period=1.0)])
(t_off, y_off), = sim_off.run(initial_conditions=[make_initial_conditions(1)])

print(f"Gap ON:  R_E range [{y_on[:, 0, 0, 0].min():.4f}, {y_on[:, 0, 0, 0].max():.4f}]")
print(f"Gap OFF: R_E range [{y_off[:, 0, 0, 0].min():.4f}, {y_off[:, 0, 0, 0].max():.4f}]")

# %%
# Compute Kuramoto order parameters
Z_E_on = kuramoto_from_rv(y_on[:, 0, 0, 0], y_on[:, 1, 0, 0], 0.011)
Z_E_off = kuramoto_from_rv(y_off[:, 0, 0, 0], y_off[:, 1, 0, 0], 0.011)
Z_I_on = kuramoto_from_rv(y_on[:, 2, 0, 0], y_on[:, 3, 0, 0], 0.012)
Z_I_off = kuramoto_from_rv(y_off[:, 2, 0, 0], y_off[:, 3, 0, 0], 0.012)

# Discard transient
transient = 1000  # 1 second
t_disp = t_on[transient:] / 1000.0  # convert to seconds

fig, axes = plt.subplots(4, 2, figsize=(14, 10))

# R_E
axes[0, 0].plot(t_disp, y_on[transient:, 0, 0, 0], 'b-', lw=0.8, label='Gap ON')
axes[0, 0].plot(t_disp, y_off[transient:, 0, 0, 0], 'r--', lw=0.8, label='Gap OFF')
axes[0, 0].set_ylabel('$R_E$')
axes[0, 0].set_title('Excitatory firing rate')
axes[0, 0].legend(fontsize=8)
axes[0, 0].grid(alpha=0.3)

# V_E
axes[1, 0].plot(t_disp, y_on[transient:, 1, 0, 0], 'b-', lw=0.8, label='Gap ON')
axes[1, 0].plot(t_disp, y_off[transient:, 1, 0, 0], 'r--', lw=0.8, label='Gap OFF')
axes[1, 0].set_ylabel('$V_E$ (mV)')
axes[1, 0].set_title('Excitatory membrane potential')
axes[1, 0].legend(fontsize=8)
axes[1, 0].grid(alpha=0.3)

# R_I
axes[2, 0].plot(t_disp, y_on[transient:, 2, 0, 0], 'b-', lw=0.8, label='Gap ON')
axes[2, 0].plot(t_disp, y_off[transient:, 2, 0, 0], 'r--', lw=0.8, label='Gap OFF')
axes[2, 0].set_ylabel('$R_I$')
axes[2, 0].set_title('Inhibitory firing rate')
axes[2, 0].legend(fontsize=8)
axes[2, 0].grid(alpha=0.3)

# V_I
axes[3, 0].plot(t_disp, y_on[transient:, 3, 0, 0], 'b-', lw=0.8, label='Gap ON')
axes[3, 0].plot(t_disp, y_off[transient:, 3, 0, 0], 'r--', lw=0.8, label='Gap OFF')
axes[3, 0].set_ylabel('$V_I$ (mV)')
axes[3, 0].set_xlabel('Time (s)')
axes[3, 0].set_title('Inhibitory membrane potential')
axes[3, 0].legend(fontsize=8)
axes[3, 0].grid(alpha=0.3)

# |Z_E|
axes[0, 1].plot(t_disp, np.abs(Z_E_on[transient:]), 'b-', lw=0.8, label='Gap ON')
axes[0, 1].plot(t_disp, np.abs(Z_E_off[transient:]), 'r--', lw=0.8, label='Gap OFF')
axes[0, 1].set_ylabel('$|Z_E|$')
axes[0, 1].set_title('Excitatory synchrony')
axes[0, 1].legend(fontsize=8)
axes[0, 1].grid(alpha=0.3)

# |Z_I|
axes[1, 1].plot(t_disp, np.abs(Z_I_on[transient:]), 'b-', lw=0.8, label='Gap ON')
axes[1, 1].plot(t_disp, np.abs(Z_I_off[transient:]), 'r--', lw=0.8, label='Gap OFF')
axes[1, 1].set_ylabel('$|Z_I|$')
axes[1, 1].set_title('Inhibitory synchrony')
axes[1, 1].legend(fontsize=8)
axes[1, 1].grid(alpha=0.3)

# Phase portrait: R_E vs V_E
axes[2, 1].plot(y_on[transient:, 1, 0, 0], y_on[transient:, 0, 0, 0], 'b-', lw=0.5, alpha=0.7, label='Gap ON')
axes[2, 1].plot(y_off[transient:, 1, 0, 0], y_off[transient:, 0, 0, 0], 'r--', lw=0.5, alpha=0.7, label='Gap OFF')
axes[2, 1].set_xlabel('$V_E$ (mV)')
axes[2, 1].set_ylabel('$R_E$')
axes[2, 1].set_title('Phase portrait (E population)')
axes[2, 1].legend(fontsize=8)
axes[2, 1].grid(alpha=0.3)

# Power spectra of R_E
fs = 1000.0  # Hz (period=1ms)
freqs_on, psd_on = signal.welch(y_on[transient:, 0, 0, 0], fs=fs, nperseg=len(y_on[transient:])//4)
freqs_off, psd_off = signal.welch(y_off[transient:, 0, 0, 0], fs=fs, nperseg=len(y_off[transient:])//4)
axes[3, 1].semilogy(freqs_on, psd_on + 1e-20, 'b-', lw=1, label='Gap ON')
axes[3, 1].semilogy(freqs_off, psd_off + 1e-20, 'r--', lw=1, label='Gap OFF')
axes[3, 1].set_xlabel('Frequency (Hz)')
axes[3, 1].set_ylabel('PSD')
axes[3, 1].set_title('Power spectrum of $R_E$')
axes[3, 1].set_xlim(0, 200)
axes[3, 1].legend(fontsize=8)
axes[3, 1].grid(alpha=0.3)

fig.suptitle('Single E-I pair dynamics: effect of gap junction coupling\n'
             '(custom ExprVm model, C++ backend)', fontsize=13)
fig.tight_layout()
plt.show()

# %% [markdown]
# ## 3. Network of E-I pairs: Whole-brain dynamics (Fig 5 style)
#
# Paper Fig 5 shows example timeseries from a whole-brain network. Each region
# is an E-I pair, coupled through long-range excitatory connections. We use
# the mosaic `intra()` projection to connect nodes within a single subnetwork.
#
# For computational feasibility, we simulate a reduced network of $N = 8$ nodes
# with synthetic connectivity.

# %%
N_NODES = 8
K_EXT = 0.2  # Global coupling strength (paper default)

# Synthetic structural connectivity (row-normalized)
rng = np.random.default_rng(42)
W_SC = rng.uniform(0.1, 1.0, (N_NODES, N_NODES))
np.fill_diagonal(W_SC, 0.0)
W_SC = W_SC / W_SC.sum(axis=1, keepdims=True)

print(f"Network: {N_NODES} nodes, SC density: {np.count_nonzero(W_SC) / W_SC.size:.2f}")

# %%
def run_network(kappa_v_EE, kappa_v_II, W, k_ext, t_total_ms, dt=0.05, seed=42):
    """Run a network of E-I pairs with intra-subnetwork coupling."""
    subnet = make_ei_subnet(
        "network", N_NODES,
        kappa_v_EE=kappa_v_EE, kappa_v_II=kappa_v_II,
        dt=dt,
    )
    # Intra-subnetwork projection: R_E -> V_E coupling through SC matrix
    subnet.projections = [
        intra(
            subnet, "R_E", "V_E",
            weights=W,
            lengths=0.0,  # no delays for simplicity
            cv=1.0,
            coupling=Linear(a=np.array([k_ext])),
        )
    ]
    nets = NetworkSet(subnets=[subnet]).configure()
    sim = Simulator(
        nets=nets,
        simulation_length=t_total_ms,
        monitors=[monitors.TemporalAverage(period=1.0)],
    )
    ic = make_initial_conditions(N_NODES, seed=seed)
    (t, y), = sim.run(initial_conditions=[ic])
    return t, y


T_NETWORK = 10000.0  # ms (10 seconds)

print("Running network simulations...")
t_net_on, y_net_on = run_network(0.01, 0.025, W_SC, K_EXT, T_NETWORK)
print(f"  Gap ON: done, shape {y_net_on.shape}")

t_net_off, y_net_off = run_network(0.0, 0.0, W_SC, K_EXT, T_NETWORK)
print(f"  Gap OFF: done, shape {y_net_off.shape}")

# %% [markdown]
# ### Figure 5 style: Example timeseries from selected nodes

# %%
# Select 3 nodes for display
nodes_display = [0, 3, 6]
colors = ['blue', 'red', 'orange']
node_names = ['Node 0', 'Node 3', 'Node 6']

# Discard transient (first 2 seconds)
transient_net = 2000
t_disp_net = t_net_on[transient_net:] / 1000.0

# Compute Kuramoto order parameters for all nodes
Z_E_all = np.zeros((len(t_disp_net), N_NODES), dtype=complex)
for n in range(N_NODES):
    Z_E_all[:, n] = kuramoto_from_rv(
        y_net_on[transient_net:, 0, n, 0],
        y_net_on[transient_net:, 1, n, 0],
        0.011,
    )

fig, axes = plt.subplots(3, 3, figsize=(15, 10))

for col, (node, color, name) in enumerate(zip(nodes_display, colors, node_names)):
    # R_E with envelope
    ax = axes[0, col]
    r_e = y_net_on[transient_net:, 0, node, 0]
    envelope = np.abs(hilbert(r_e - r_e.mean()))
    ax.plot(t_disp_net, r_e, color=color, lw=0.3, alpha=0.5)
    ax.plot(t_disp_net, r_e.mean() + envelope, 'k-', lw=1.5, label='envelope')
    ax.plot(t_disp_net, r_e.mean() - envelope, 'k-', lw=1.5)
    ax.set_ylabel('$R_E$')
    ax.set_title(f'{name}: Excitatory firing rate')
    ax.legend(fontsize=8)
    ax.set_xlim(t_disp_net[0], t_disp_net[-1])

    # V_E with envelope
    ax = axes[1, col]
    v_e = y_net_on[transient_net:, 1, node, 0]
    envelope_v = np.abs(hilbert(v_e - v_e.mean()))
    ax.plot(t_disp_net, v_e, color=color, lw=0.3, alpha=0.5)
    ax.plot(t_disp_net, v_e.mean() + envelope_v, 'k-', lw=1.5)
    ax.plot(t_disp_net, v_e.mean() - envelope_v, 'k-', lw=1.5)
    ax.set_ylabel('$V_E$ (mV)')
    ax.set_title(f'{name}: Excitatory membrane potential')
    ax.set_xlim(t_disp_net[0], t_disp_net[-1])

    # |Z_E| with envelope
    ax = axes[2, col]
    z_e = np.abs(Z_E_all[:, node])
    envelope_z = np.abs(hilbert(z_e - z_e.mean()))
    ax.plot(t_disp_net, z_e, color=color, lw=0.3, alpha=0.5)
    ax.plot(t_disp_net, z_e.mean() + envelope_z, 'k-', lw=1.5)
    ax.plot(t_disp_net, z_e.mean() - envelope_z, 'k-', lw=1.5)
    ax.set_ylabel('$|Z_E|$')
    ax.set_xlabel('Time (s)')
    ax.set_title(f'{name}: Excitatory synchrony')
    ax.set_xlim(t_disp_net[0], t_disp_net[-1])

fig.suptitle('Figure 5 (reproduction): Example timeseries from network simulation\n'
             'Gap junction coupling ON (custom ExprVm model, C++ backend)', fontsize=13)
fig.tight_layout()
plt.show()

# %% [markdown]
# ## 4. Dynamic FC comparison (Fig 7 style)
#
# Paper Fig 7 shows that gap junction coupling supports richer dynamic functional
# connectivity. We compute sliding-window FC matrices and compare their temporal
# variability between gap ON and OFF conditions.

# %%
def compute_sliding_window_fc(data, window_size=2000, step_size=500):
    """Compute sliding-window FC matrices.

    Parameters
    ----------
    data : array of shape (n_steps, n_nodes)
        Time series data (e.g., R_E for all nodes)
    window_size : int
        Window size in samples
    step_size : int
        Step size in samples
    """
    n_steps, N = data.shape
    n_windows = (n_steps - window_size) // step_size + 1
    fc_matrices = np.zeros((n_windows, N, N))
    for w in range(n_windows):
        start = w * step_size
        end = start + window_size
        fc_matrices[w] = np.corrcoef(data[start:end].T)
    return fc_matrices


def compute_fcd_variability(fc_matrices):
    """Compute FCD variability: mean std of upper-triangular FC values."""
    n_windows, N, _ = fc_matrices.shape
    triu_indices = np.triu_indices(N, k=1)
    fc_vectors = fc_matrices[:, triu_indices[0], triu_indices[1]]
    return np.mean(np.std(fc_vectors, axis=0))


# Extract R_E for all nodes (post-transient)
R_E_on_all = y_net_on[transient_net:, 0, :, 0]  # (time, nodes)
R_E_off_all = y_net_off[transient_net:, 0, :, 0]

print("Computing sliding-window FC...")
fc_on = compute_sliding_window_fc(R_E_on_all, window_size=2000, step_size=500)
fc_off = compute_sliding_window_fc(R_E_off_all, window_size=2000, step_size=500)

fcd_var_on = compute_fcd_variability(fc_on)
fcd_var_off = compute_fcd_variability(fc_off)

print(f"  FCD variability (Gap ON):  {fcd_var_on:.4f}")
print(f"  FCD variability (Gap OFF): {fcd_var_off:.4f}")

# %%
fig, axes = plt.subplots(2, 3, figsize=(15, 8))

ax = axes[0, 0]
im = ax.imshow(np.mean(fc_on, axis=0), vmin=-1, vmax=1, cmap='RdBu_r')
ax.set_title(f'Mean FC (Gap ON)\nFCD var = {fcd_var_on:.4f}')
plt.colorbar(im, ax=ax)

ax = axes[0, 1]
im = ax.imshow(np.mean(fc_off, axis=0), vmin=-1, vmax=1, cmap='RdBu_r')
ax.set_title(f'Mean FC (Gap OFF)\nFCD var = {fcd_var_off:.4f}')
plt.colorbar(im, ax=ax)

ax = axes[0, 2]
im = ax.imshow(np.mean(fc_on, axis=0) - np.mean(fc_off, axis=0), vmin=-0.5, vmax=0.5, cmap='RdBu_r')
ax.set_title('FC difference (ON - OFF)')
plt.colorbar(im, ax=ax)

n_windows = fc_on.shape[0]
for idx, w_idx in enumerate([0, n_windows//2, n_windows-1]):
    ax = axes[1, idx]
    im = ax.imshow(fc_on[w_idx], vmin=-1, vmax=1, cmap='RdBu_r')
    ax.set_title(f'FC window {w_idx} (Gap ON)')
    plt.colorbar(im, ax=ax)

fig.suptitle('Figure 7 (reproduction): Gap junction coupling supports rich dynamic FC\n'
             '(custom ExprVm model, C++ backend)', fontsize=13)
fig.tight_layout()
plt.show()

# %% [markdown]
# ## 5. Gap junction dose-response (Fig 9 style)
#
# Paper Fig 9 shows that gap junction coupling strength systematically modulates
# FC structure. We simulate with different gap junction strengths and measure
# how FC and FCD variability change.

# %%
KAPPA_V_SCALES = [0.0, 0.5, 1.0, 2.0]
fc_by_scale = []
fcd_by_scale = []

print("Simulating with different gap junction strengths...")
for scale in KAPPA_V_SCALES:
    kv_EE = 0.01 * scale
    kv_II = 0.025 * scale
    print(f"  Scale {scale:.1f} (kappa_v^EE={kv_EE:.4f}, kappa_v^II={kv_II:.4f})...")
    t_tmp, y_tmp = run_network(kv_EE, kv_II, W_SC, K_EXT, T_NETWORK)
    R_E_tmp = y_tmp[transient_net:, 0, :, 0]
    fc_tmp = compute_sliding_window_fc(R_E_tmp, window_size=2000, step_size=500)
    fc_by_scale.append(np.mean(fc_tmp, axis=0))
    fcd_by_scale.append(compute_fcd_variability(fc_tmp))

# %%
fig, axes = plt.subplots(2, 4, figsize=(16, 8))

for idx, (scale, fc, fcd_var) in enumerate(zip(KAPPA_V_SCALES, fc_by_scale, fcd_by_scale)):
    ax = axes[0, idx]
    im = ax.imshow(fc, vmin=-1, vmax=1, cmap='RdBu_r')
    ax.set_title(f'Gap scale={scale:.1f}\nFCD var={fcd_var:.4f}')
    plt.colorbar(im, ax=ax)

    ax = axes[1, idx]
    triu = np.triu_indices(N_NODES, k=1)
    ax.hist(fc[triu], bins=20, alpha=0.7, color='steelblue')
    ax.set_xlabel('FC value')
    ax.set_ylabel('Count')
    ax.set_title(f'FC distribution (scale={scale:.1f})')

fig.suptitle('Figure 9 (reproduction): Gap junction coupling modulates FC structure\n'
             '(custom ExprVm model, C++ backend)', fontsize=13)
fig.tight_layout()
plt.show()

print("\n=== Summary: Effect of gap junction strength ===")
print(f"{'Scale':<10} {'kappa_v^EE':<12} {'kappa_v^II':<12} {'FCD var':<10}")
for scale, fcd_var in zip(KAPPA_V_SCALES, fcd_by_scale):
    print(f"{scale:<10.1f} {0.01*scale:<12.4f} {0.025*scale:<12.4f} {fcd_var:<10.4f}")

# %% [markdown]
# ---
# ## Summary
#
# This notebook reproduced key figures from Forrester et al. (2024) using a
# **custom TVB `Model` subclass** with `state_variable_dfuns` compiled to C++
# ExprVm bytecode — the same pattern as `custom_model_robinson_eeg_spectra.py`.
#
# **Key features**:
#
# 1. **Custom ExprVm model** (`ForresterEIGapJunction`): 12-ODE E-I pair mean-field
#    with chemical and electrical synapses, compiled to C++ for fast simulation.
#
# 2. **Gap junction effects**: Self-gap-junctions ($\kappa_v^{EE}$, $\kappa_v^{II}$)
#    modulate firing-rate dynamics through decay terms; cross-gap-junctions
#    provide direct voltage coupling.
#
# 3. **Mosaic network API**: `intra()` projections for inter-node coupling through
#    structural connectivity matrices.
#
# 4. **C++ backend**: Fast simulation enabling parameter sweeps and network
#    simulations.
#
# ### TVB APIs demonstrated
#
# - Custom `Model` subclass with `state_variable_dfuns` (ExprVm compilation)
# - `tvb.simulator.mosaic`: `Subnetwork`, `NetworkSet`, `Simulator`, `intra()`
# - `tvb.simulator.integrators.HeunDeterministic`
# - `tvb.simulator.monitors.TemporalAverage`
# - C++ backend (`has_cpp()`)
# - `tvb.simulator.mosaic.Linear` coupling
#
# ### References
# * Forrester, M., Petros, S., Cattell, O., Lai, Y. M., O'Dea, R. D.,
#   Sotiropoulos, S., & Coombes, S. (2024). *Whole brain functional connectivity:
#   Insights from next generation neural mass modelling incorporating electrical
#   synapses.* PLoS Computational Biology, 20(12), e1012647.
# * Coombes, S., & Byrne, Á. (2019). *Next generation neural mass models.* In
#   Nonlinear Dynamics in Computational Neuroscience (pp. 1-16). Springer, Cham.
# * Montbrió, E., Pazó, D., & Roxin, A. (2015). *Macroscopic description for
#   networks of spiking neurons.* Physical Review X, 5(2), 021028.
# * Authors' code: [github.com/UoN-Math-Neuro/NFESOLVE](https://github.com/UoN-Math-Neuro/NFESOLVE)

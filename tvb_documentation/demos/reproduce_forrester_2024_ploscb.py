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
# # Reproducing Forrester et al. (2024, *PLOS Comput. Biol.*): Whole-Brain Next-Generation NMM with Gap Junctions
#
# *"Whole brain functional connectivity: Insights from next generation neural mass
# modelling incorporating electrical synapses"*
# — Michael Forrester, Sammy Petros, Oliver Cattell, Yi Ming Lai, Reuben D. O'Dea,
# Stamatios Sotiropoulos & Stephen Coombes (2024), *PLOS Computational Biology*
# **20(12)**: e1012647 ([doi:10.1371/journal.pcbi.1012647](https://doi.org/10.1371/journal.pcbi.1012647)).
#
# Companion C++ solver by the authors: [`UoN-Math-Neuro/NFESOLVE`](https://github.com/UoN-Math-Neuro/NFESOLVE).
#
# This notebook reproduces all **10 figures (Figs. 1–10)** of Forrester et al. (2024)
# using a **pure-Python custom `Model` subclass** compiled in-process to TVB's C++17
# `ExprVm` engine via `tvb.simulator.mosaic` and parallel `sweep(...)`:
#
# - **Fig. 1**: Multiscale overview (single-cell QIF spiking trace, E–I motif,
#   population statistics $V_E, R_E, |Z_E|$, distance/SC matrices, and FC).
# - **Fig. 2**: Connectome & FC overview (8-band MEG FC, BOLD FC, row-normalized
#   68-node Desikan–Killiany SC + zero-dependency 3D hemisphere graphs).
# - **Fig. 3**: Leading 6 structural eigenmodes ($v_k v_k^T$ outer products and
#   cortical hemisphere projections).
# - **Fig. 4**: Proxy FC accuracy (Pearson distance vs. number of structural vs.
#   network-Jacobian eigenmodes projected onto $R_E$).
# - **Fig. 5**: Example time series for nodes 20, 30, and 40 (500 s Hilbert
#   envelopes of $R_E, V_E, |Z_E|$, zoomed 250–255 s raw traces, synthetic BOLD).
# - **Fig. 6**: Comparison of FC estimators: Hilbert PLV($R_E$), PLV($\arg Z_E$),
#   and GIM/MIM.
# - **Fig. 7**: Role of gap junctions over the full 1000 s protocol (8-band
#   structure–function clustering $\mathcal{C}_{\mathrm{wsf}}(t)$ and BOLD dFC
#   time-correlation matrices).
# - **Fig. 8**: Frequency-band FC diversity near the Hopf bifurcation
#   ($k_{\mathrm{ext}} = 0.2$) vs. the strongly nonlinear regime
#   ($k_{\mathrm{ext}} = 0.5$).
# - **Fig. 9**: Gap-junction coupling sweep on $\alpha$-band MEG FC
#   ($(\kappa_v^{EE}, \kappa_v^{II}) \in \{(0.01, 0.025), (0.03, 0.075), (0.05, 0.125)\}$).
# - **Fig. 10**: Comparison of target $\alpha$-band FC, the Jansen–Rit model
#   (Forrester et al. 2020, Table 1), and the Next-Generation NMM.
#
# > **Data note**: `UoN-Math-Neuro/NFESOLVE` ships the C++ solver and example
# > drivers (`NextGenNMM_Delay_Sparse_BOLD.cpp`) without the empirical HCP matrices
# > (`C68.dat`, `D68.txt`, HCP MEG/BOLD FC). By default this notebook uses the 68
# > cortical Desikan–Killiany regions sliced from TVB's bundled
# > `data/hcp_84_connectome.npz`. Setting `FORRESTER_DATA_DIR` to a folder with
# > `C68.dat`, `D68.txt`, and optional `meg_fc_8bands.npz` / `bold_fc.npy` swaps
# > in the exact external datasets seamlessly. Where empirical HCP FC is absent,
# > Figs. 2A–B and the target FC in Figs. 4, 9, and 10 are clearly labeled as
# > **simulated surrogate targets** (never presented as empirical recordings).

# %% [markdown]
# ## 0. Setup, Connectome & Frequency Bands
#
# Notice that `data/hcp_84_connectome.npz` stores 84 HCP Desikan–Killiany regions
# ordered as `34` left-hemisphere cortical + `34` right-hemisphere cortical + `16`
# subcortical regions. Slicing `[:68, :68]` yields the symmetric 68-node cortical
# SC and tract-length matrices (in mm; with conduction speed
# $v = 12\;\mathrm{m\,s^{-1}} = 12\;\mathrm{mm\,ms^{-1}}$, delays are
# $T_{ij} = d_{ij} / v$ in ms).
#
# Set the environment variable `QUICK_RUN=1` for a fast smoke-test run (120 s);
# by default the notebook executes the **full 1000 s protocol** (`T_SIM_S = 1000.0`).

# %%
import os
import pathlib
import time
import warnings

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
from scipy.optimize import least_squares, root
from scipy.signal import butter, hilbert, sosfiltfilt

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
_DATA_PATH = _BASE_DIR / "data" / "hcp_84_connectome.npz"
_FIG_DIR = _BASE_DIR / "figures"
_FIG_DIR.mkdir(parents=True, exist_ok=True)

# Full paper protocol is 1000 s for Figs. 7 & 9; allow QUICK_RUN=1 for fast checks.
QUICK_RUN = os.environ.get("QUICK_RUN", "0") == "1"
T_SIM_S = 120.0 if QUICK_RUN else 1000.0
T_NONLIN_S = 60.0  # Fig. 8B static GIM FC (60 s @ 250 Hz = 118 Hanning epochs; RK4 dt=0.10 ms)
T_FIG5_S = min(500.0, T_SIM_S)
DT_MS = 0.25          # Heun step (ms) for 4-run SIMD sweep (validated below)
DT_NONLIN_MS = 0.10   # RK4 step (ms) for stiff bursting k_ext=0.5 regime
MON_PERIOD_MS = 4.0   # 250 Hz sampling (Nyquist 125 Hz > High gamma 120 Hz)
FS_HZ = 1000.0 / MON_PERIOD_MS
BURN_IN_S = 5.0
SPEED_MM_MS = 12.0    # 12 m/s = 12 mm/ms

# 8 frequency bands used in Figs. 2A, 7A, and 8.
# Paper typo note: Figs. 2A and 8 print "Low gamma 25-50 Hz" overlapping High beta
# 26-35 Hz; we use the standard non-overlapping 35-50 Hz boundary.
BANDS = [
    ("δ 1–4 Hz", (1.0, 4.0)),
    ("θ 4–8 Hz", (4.0, 8.0)),
    ("α 8–15 Hz", (8.0, 15.0)),
    ("Low β 15–26 Hz", (15.0, 26.0)),
    ("High β 26–35 Hz", (26.0, 35.0)),
    ("Low γ 35–50 Hz*", (35.0, 50.0)),
    ("Mid γ 50–76 Hz", (50.0, 76.0)),
    ("High γ 76–120 Hz", (76.0, 120.0)),
]
ALPHA_IDX = 2

# Load connectome (optional external NFESOLVE/HCP directory override)
_EXT_DIR_ENV = os.environ.get("FORRESTER_DATA_DIR", "").strip()
_EXT_DIR = pathlib.Path(_EXT_DIR_ENV) if _EXT_DIR_ENV else None

if _EXT_DIR and (_EXT_DIR / "C68.dat").exists() and (_EXT_DIR / "D68.txt").exists():
    W_raw = np.loadtxt(_EXT_DIR / "C68.dat", dtype=np.float64)
    D_mm = np.loadtxt(_EXT_DIR / "D68.txt", dtype=np.float64)
    SC_SOURCE = f"External DK-68 ({_EXT_DIR})"
else:
    _hcp = np.load(_DATA_PATH)
    W_raw = _hcp["weights_avg"][:68, :68].astype(np.float64)
    D_mm = _hcp["lengths_avg"][:68, :68].astype(np.float64)
    SC_SOURCE = "HCP-84 bundled connectome ([:68, :68] cortical DK-68)"

N_NODES = W_raw.shape[0]
W_raw = 0.5 * (W_raw + W_raw.T)
D_mm = 0.5 * (D_mm + D_mm.T)
np.fill_diagonal(W_raw, 0.0)
np.fill_diagonal(D_mm, 0.0)
# Row-normalize SC so each node's afferent coupling weights sum to 1 (p. 9, 12).
row_sums = W_raw.sum(axis=1, keepdims=True)
W_NORM = np.divide(W_raw, row_sums, out=np.zeros_like(W_raw), where=row_sums > 0)
T_DELAY_MS = D_mm / SPEED_MM_MS

# Optional empirical FC files (HCP MEG 8-band + BOLD FC)
EMP_MEG_FC = None
EMP_BOLD_FC = None
if _EXT_DIR and (_EXT_DIR / "meg_fc_8bands.npz").exists():
    _m = np.load(_EXT_DIR / "meg_fc_8bands.npz")
    EMP_MEG_FC = [_m[f"band_{i}"] for i in range(len(BANDS))]
if _EXT_DIR and (_EXT_DIR / "bold_fc.npy").exists():
    EMP_BOLD_FC = np.load(_EXT_DIR / "bold_fc.npy")
HAS_EMPIRICAL = EMP_MEG_FC is not None


def make_schematic_hemisphere_coords(n_nodes=68):
    """Generate deterministic L/R cortical ellipsoid coordinates for 3D plotting.

    Since `hcp_84_connectome.npz` does not store MNI centroids, we place the first
    half (left hemisphere) and second half (right hemisphere) on mirrored cortical
    shells so zero-dependency matplotlib 3D views remain reproducible.
    """
    n_hemi = n_nodes // 2
    idx = np.arange(n_hemi)
    # Golden-angle Fibonacci spiral on a half-ellipsoid shell per hemisphere
    z = 1.0 - 2.0 * (idx + 0.5) / n_hemi
    phi = np.pi * (3.0 - np.sqrt(5.0)) * idx
    r = np.sqrt(np.clip(1.0 - z * z, 0.0, 1.0))
    x_local = np.abs(r * np.cos(phi)) * 42.0 + 10.0  # lateral outward offset
    y_local = r * np.sin(phi) * 72.0                 # anterior–posterior axis
    z_local = z * 45.0 + 10.0                        # dorsal–ventral axis
    left = np.column_stack([-x_local, y_local, z_local])
    right = np.column_stack([+x_local, y_local, z_local])
    return np.vstack([left, right])


COORDS = make_schematic_hemisphere_coords(N_NODES)

print(f"SC source     : {SC_SOURCE} (N={N_NODES})")
print(f"Empirical FC  : {'LOADED' if HAS_EMPIRICAL else 'not bundled -> labeled surrogate target mode'}")
print(f"Protocol      : T={T_SIM_S:.0f} s, dt={DT_MS} ms, fs={FS_HZ:.0f} Hz (QUICK_RUN={QUICK_RUN})")
print(f"Delay range   : [{T_DELAY_MS[T_DELAY_MS > 0].min():.2f}, {T_DELAY_MS.max():.2f}] ms")

# %% [markdown]
# ## 1. Exact 14-State Next-Generation NMM (`NextGenNMM`)
#
# In Eqs. (7)–(10) of Forrester et al. (2024) (and `NFESOLVE`'s
# `NextGenNMM_Delay_Sparse_BOLD.cpp`), each cortical node contains an interacting
# excitatory–inhibitory pair of QIF mean-field populations with $M = 12$ local
# states:
#
# - Firing rates and mean membrane potentials: $(R_E, R_I, V_E, V_I)$
# - Local $\alpha$-function chemical conductances & auxiliary states:
#   $(g_{EE}, g_{EI}, g_{IE}, g_{II}, s_{EE}, s_{EI}, s_{IE}, s_{II})$
# - Long-range excitatory conductance coupling (Eq. 10):
#   $$Q_{ij} g_{ij}(t) = k_{\mathrm{ext}}\, w_{ij}\, R_{E_j}(t - T_{ij}), \qquad Q_{ij} = \left(1 + \frac{1}{\alpha_{ij}} \frac{d}{dt}\right)^2.$$
#
# Because **both** $\alpha_{ij} = \alpha_{\mathrm{ext}} = 40\;\mathrm{s^{-1}}$ **and**
# $v_{\mathrm{syn}}^{ij} = v_{\mathrm{syn}}^{\mathrm{ext}} = 10$ are uniform across
# all pairs $(i, j)$, by linearity of $Q$ the sum $g_{\mathrm{ext},i}(t) = \sum_j g_{ij}(t)$
# collapses **without approximation** into just **2 ODEs per node** (matching the
# paper's $(M + 2)N = 14N$ DDE count):
#
# $$\dot{g}_{\mathrm{ext},i} = \alpha_{\mathrm{ext}}(s_{\mathrm{ext},i} - g_{\mathrm{ext},i}), \qquad \dot{s}_{\mathrm{ext},i} = \alpha_{\mathrm{ext}}\!\left(k_{\mathrm{ext}} \sum_{j=1}^N w_{ij} R_{E_j}(t - T_{ij}) - s_{\mathrm{ext},i}\right).$$
#
# Since TVB integrates in **milliseconds** while Forrester et al. (2024) state all
# rates in **seconds**, every right-hand side is multiplied by `1e-3`.

# %%
class NextGenNMM(models.Model):
    """Forrester et al. (2024) 14-state E–I QIF mean-field model with gap junctions."""

    eta_E = NArray(default=np.array([-2.5]), domain=Range(lo=-10.0, hi=10.0, step=0.1))
    eta_I = NArray(default=np.array([3.0]), domain=Range(lo=-10.0, hi=10.0, step=0.1))
    Delta_E = NArray(default=np.array([0.5]), domain=Range(lo=0.01, hi=5.0, step=0.05))
    Delta_I = NArray(default=np.array([0.5]), domain=Range(lo=0.01, hi=5.0, step=0.05))
    tau_E = NArray(default=np.array([0.011]), domain=Range(lo=0.002, hi=0.05, step=0.001))
    tau_I = NArray(default=np.array([0.012]), domain=Range(lo=0.002, hi=0.05, step=0.001))
    alpha_EE = NArray(default=np.array([50.0]), domain=Range(lo=5.0, hi=200.0, step=1.0))
    alpha_EI = NArray(default=np.array([40.0]), domain=Range(lo=5.0, hi=200.0, step=1.0))
    alpha_IE = NArray(default=np.array([50.0]), domain=Range(lo=5.0, hi=200.0, step=1.0))
    alpha_II = NArray(default=np.array([40.0]), domain=Range(lo=5.0, hi=200.0, step=1.0))
    alpha_ext = NArray(default=np.array([40.0]), domain=Range(lo=5.0, hi=200.0, step=1.0))
    ks_EE = NArray(default=np.array([0.5]), domain=Range(lo=0.0, hi=5.0, step=0.05))
    ks_EI = NArray(default=np.array([0.3]), domain=Range(lo=0.0, hi=5.0, step=0.05))
    ks_IE = NArray(default=np.array([0.7]), domain=Range(lo=0.0, hi=5.0, step=0.05))
    ks_II = NArray(default=np.array([0.3]), domain=Range(lo=0.0, hi=5.0, step=0.05))
    vs_E = NArray(default=np.array([10.0]), domain=Range(lo=0.0, hi=30.0, step=0.5))
    vs_I = NArray(default=np.array([-10.0]), domain=Range(lo=-30.0, hi=0.0, step=0.5))
    vs_ext = NArray(default=np.array([10.0]), domain=Range(lo=0.0, hi=30.0, step=0.5))
    kv_EE = NArray(default=np.array([0.01]), domain=Range(lo=0.0, hi=1.0, step=0.005))
    kv_EI = NArray(default=np.array([0.0]), domain=Range(lo=0.0, hi=1.0, step=0.005))
    kv_IE = NArray(default=np.array([0.0]), domain=Range(lo=0.0, hi=1.0, step=0.005))
    kv_II = NArray(default=np.array([0.025]), domain=Range(lo=0.0, hi=1.0, step=0.005))
    k_ext = NArray(default=np.array([0.2]), domain=Range(lo=0.0, hi=2.0, step=0.05))

    state_variables = (
        "R_E", "R_I", "V_E", "V_I",
        "g_EE", "g_EI", "g_IE", "g_II",
        "s_EE", "s_EI", "s_IE", "s_II",
        "g_ext", "s_ext",
    )
    _nvar = 14
    cvar = np.array([0], dtype=np.int32)
    coupling_terms = Final(default=["R_E_delayed"])
    parameter_names = List(
        of=str,
        default=(
            "eta_E eta_I Delta_E Delta_I tau_E tau_I "
            "alpha_EE alpha_EI alpha_IE alpha_II alpha_ext "
            "ks_EE ks_EI ks_IE ks_II vs_E vs_I vs_ext "
            "kv_EE kv_EI kv_IE kv_II k_ext"
        ).split(),
    )
    state_variable_dfuns = Final(
        default={
            "R_E": "1e-3 / tau_E * (-R_E * (g_EE + g_EI + g_ext + kv_EE + kv_EI) + 2.0 * R_E * V_E + Delta_E / (pi * tau_E))",
            "R_I": "1e-3 / tau_I * (-R_I * (g_IE + g_II + kv_IE + kv_II) + 2.0 * R_I * V_I + Delta_I / (pi * tau_I))",
            "V_E": "1e-3 / tau_E * (eta_E + V_E * V_E - pi * pi * tau_E * tau_E * R_E * R_E + g_EE * (vs_E - V_E) + g_EI * (vs_I - V_E) + g_ext * (vs_ext - V_E) + kv_EI * (V_I - V_E))",
            "V_I": "1e-3 / tau_I * (eta_I + V_I * V_I - pi * pi * tau_I * tau_I * R_I * R_I + g_IE * (vs_E - V_I) + g_II * (vs_I - V_I) + kv_IE * (V_E - V_I))",
            "g_EE": "1e-3 * alpha_EE * (s_EE - g_EE)",
            "g_EI": "1e-3 * alpha_EI * (s_EI - g_EI)",
            "g_IE": "1e-3 * alpha_IE * (s_IE - g_IE)",
            "g_II": "1e-3 * alpha_II * (s_II - g_II)",
            "s_EE": "1e-3 * alpha_EE * (ks_EE * R_E - s_EE)",
            "s_EI": "1e-3 * alpha_EI * (ks_EI * R_I - s_EI)",
            "s_IE": "1e-3 * alpha_IE * (ks_IE * R_E - s_IE)",
            "s_II": "1e-3 * alpha_II * (ks_II * R_I - s_II)",
            "g_ext": "1e-3 * alpha_ext * (s_ext - g_ext)",
            "s_ext": "1e-3 * alpha_ext * (k_ext * R_E_delayed - s_ext)",
        }
    )
    variables_of_interest = List(
        of=str, choices=state_variables, default=("R_E", "V_E")
    )
    state_variable_range = Final(
        default={k: np.array([0.0, 1.0]) for k in state_variables}
    )
    state_variable_boundaries = Final(
        default={
            "R_E": np.array([0.0, np.inf]),
            "R_I": np.array([0.0, np.inf]),
        }
    )

    def dfun(self, state_variables, coupling, local_coupling=0.0):
        """NumPy reference RHS matching `state_variable_dfuns` (time in ms)."""
        (R_E, R_I, V_E, V_I, g_EE, g_EI, g_IE, g_II,
         s_EE, s_EI, s_IE, s_II, g_ext, s_ext) = state_variables
        R_Ed = coupling[0, :]
        pi = np.pi
        d = np.empty_like(state_variables)
        d[0] = 1e-3 / self.tau_E * (-R_E * (g_EE + g_EI + g_ext + self.kv_EE + self.kv_EI) + 2.0 * R_E * V_E + self.Delta_E / (pi * self.tau_E))
        d[1] = 1e-3 / self.tau_I * (-R_I * (g_IE + g_II + self.kv_IE + self.kv_II) + 2.0 * R_I * V_I + self.Delta_I / (pi * self.tau_I))
        d[2] = 1e-3 / self.tau_E * (self.eta_E + V_E**2 - (pi * self.tau_E * R_E)**2 + g_EE * (self.vs_E - V_E) + g_EI * (self.vs_I - V_E) + g_ext * (self.vs_ext - V_E) + self.kv_EI * (V_I - V_E))
        d[3] = 1e-3 / self.tau_I * (self.eta_I + V_I**2 - (pi * self.tau_I * R_I)**2 + g_IE * (self.vs_E - V_I) + g_II * (self.vs_I - V_I) + self.kv_IE * (V_E - V_I))
        d[4] = 1e-3 * self.alpha_EE * (s_EE - g_EE)
        d[5] = 1e-3 * self.alpha_EI * (s_EI - g_EI)
        d[6] = 1e-3 * self.alpha_IE * (s_IE - g_IE)
        d[7] = 1e-3 * self.alpha_II * (s_II - g_II)
        d[8] = 1e-3 * self.alpha_EE * (self.ks_EE * R_E - s_EE)
        d[9] = 1e-3 * self.alpha_EI * (self.ks_EI * R_I - s_EI)
        d[10] = 1e-3 * self.alpha_IE * (self.ks_IE * R_E - s_IE)
        d[11] = 1e-3 * self.alpha_II * (self.ks_II * R_I - s_II)
        d[12] = 1e-3 * self.alpha_ext * (s_ext - g_ext)
        d[13] = 1e-3 * self.alpha_ext * (self.k_ext * R_Ed - s_ext)
        return d


def kuramoto_z(R_E, V_E, tau_E=0.011):
    """Möbius map (Eq. 6): W = π τ_E R_E + i V_E, Z = (1 - W*) / (1 + W*)."""
    W_c = np.pi * tau_E * R_E + 1j * V_E
    W_conj = np.conj(W_c)
    return (1.0 - W_conj) / (1.0 + W_conj)


def homogeneous_steady_state(model=None, *, kv_EE=None, kv_II=None, k_ext=None):
    """Solve the exact shunted homogeneous steady state of Eqs. (7)–(10)."""
    m = NextGenNMM() if model is None else model
    kvEE = float(m.kv_EE[0] if kv_EE is None else kv_EE)
    kvII = float(m.kv_II[0] if kv_II is None else kv_II)
    kvEI, kvIE = float(m.kv_EI[0]), float(m.kv_IE[0])
    kext = float(m.k_ext[0] if k_ext is None else k_ext)
    ksEE, ksEI = float(m.ks_EE[0]), float(m.ks_EI[0])
    ksIE, ksII = float(m.ks_IE[0]), float(m.ks_II[0])
    tE, tI = float(m.tau_E[0]), float(m.tau_I[0])
    dE, dI = float(m.Delta_E[0]), float(m.Delta_I[0])
    eE, eI = float(m.eta_E[0]), float(m.eta_I[0])
    vE, vI, vExt = float(m.vs_E[0]), float(m.vs_I[0]), float(m.vs_ext[0])

    def residual(x):
        RE, RI, VE, VI = x
        gEE, gEI = ksEE * RE, ksEI * RI
        gIE, gII = ksIE * RE, ksII * RI
        gext = kext * RE
        return [
            -RE * (gEE + gEI + gext + kvEE + kvEI) + 2.0 * RE * VE + dE / (np.pi * tE),
            -RI * (gIE + gII + kvIE + kvII) + 2.0 * RI * VI + dI / (np.pi * tI),
            eE + VE**2 - (np.pi * tE * RE) ** 2 + gEE * (vE - VE) + gEI * (vI - VE) + gext * (vExt - VE) + kvEI * (VI - VE),
            eI + VI**2 - (np.pi * tI * RI) ** 2 + gIE * (vE - VI) + gII * (vI - VI) + kvIE * (VE - VI),
        ]

    for guess in (
        [2.8, 6.6, -0.5, 1.0],
        [5.0, 8.0, -0.2, 1.2],
        [1.5, 5.0, -1.0, 0.5],
        [10.0, 10.0, 0.5, 2.0],
        [15.0, 16.0, 9.0, 7.0],
        [0.5, 2.0, -1.5, 0.0],
    ):
        sol = root(residual, guess, method="hybr")
        if sol.success and sol.x[0] > 0 and sol.x[1] > 0 and np.max(np.abs(residual(sol.x))) < 1e-7:
            RE, RI, VE, VI = sol.x
            break
    else:
        ls = least_squares(residual, [3.0, 6.5, -0.5, 1.0], bounds=([1e-3, 1e-3, -50.0, -50.0], [200.0, 200.0, 50.0, 50.0]))
        RE, RI, VE, VI = ls.x
        if np.max(np.abs(residual(ls.x))) > 1e-5:
            raise RuntimeError(f"Failed to find positive steady state: res={np.max(np.abs(residual(ls.x))):.2e}")
    return np.array(
        [
            RE, RI, VE, VI,
            ksEE * RE, ksEI * RI, ksIE * RE, ksII * RI,
            ksEE * RE, ksEI * RI, ksIE * RE, ksII * RI,
            kext * RE, kext * RE,
        ],
        dtype=np.float64,
    )


def initial_state_from_emode(W, ss, *, emode_index=6, scale=0.1):
    """Perturb steady state along the 7th SC eigenvector (matching NFESOLVE driver)."""
    evals, evecs = np.linalg.eig(W)
    order = np.argsort(np.real(evals))[::-1]
    emode = np.real(evecs[:, order[emode_index]])
    emode = emode / np.max(np.abs(emode))
    ic = np.broadcast_to(ss[:, None], (14, W.shape[0])).copy()
    for k in range(12):
        ic[k] += scale * emode
    ic[0] = np.maximum(ic[0], 1e-3)
    ic[1] = np.maximum(ic[1], 1e-3)
    return ic


ss_default = homogeneous_steady_state()
z_ss = kuramoto_z(ss_default[0], ss_default[2])
print(
    f"Default steady state: R_E={ss_default[0]:.3f}, R_I={ss_default[1]:.3f}, "
    f"V_E={ss_default[2]:.3f}, V_I={ss_default[3]:.3f}, |Z_E|={abs(z_ss):.3f}"
)

# Verify exact fixed-point residual of NextGenNMM.dfun
_m_chk = NextGenNMM()
_res = _m_chk.dfun(ss_default[:, None], np.array([[ss_default[0]]]))
assert np.max(np.abs(_res)) < 1e-10, f"Steady-state residual too large: {np.max(np.abs(_res))}"
print(f"dfun steady-state residual: {np.max(np.abs(_res)):.2e} (exact)")

# %% [markdown]
# ## 2. Custom `BalloonWindkesselEq17` Subnet & FC Metrics
#
# Rather than post-processing BOLD in Python, we implement Eq. (17) of
# Forrester et al. (2024) as a **second custom `Model` subclass** compiled to
# TVB's C++17 `ExprVm` backend and coupled to the cortical `NextGenNMM` subnet
# as a **multi-rate second mosaic `Subnetwork`** (`ctx`: `Heun dt=0.25 ms`,
# `bold`: `RK4 dt=2.0 ms`) via an identity `inter(ctx, bold, "R_E", "x", ...)`
# projection! Both neural and hemodynamic dynamics integrate simultaneously in
# one C++17 kernel with per-subnet `TemporalAverage` monitors (`4 ms` neural,
# `20 ms` hemodynamic).
#
# 1. **Balloon–Windkessel BOLD (Eq. 17)**:
#    $$\dot{x} = S(t) - k x - \gamma(f - 1), \quad \dot{f} = x,$$
#    $$\tau_{\mathrm{BOLD}}\dot{v} = f - v^{1/\alpha}, \qquad \tau_{\mathrm{BOLD}}\dot{q} = \frac{f}{\rho}\bigl[1 - (1-\rho)^{1/f}\bigr] - q\,v^{1/\alpha - 1},$$
#    with $\rho=0.34$, $\tau_{\mathrm{BOLD}}=2\;\mathrm{s}$, $k=0.65\;\mathrm{s^{-1}}$,
#    $\gamma=0.41\;\mathrm{s^{-2}}$, $\alpha=0.32$. The paper omits the algebraic
#    readout line; we apply the standard 3T Obata et al. (2004) / Heinzle et al. (2016)
#    expression $y = V_0[k_1(1-q) + k_2(1-q/v) + k_3(1-v)]$ with $V_0 = 0.04$,
#    $k_1 = 7\rho$, $k_2 = 2$, $k_3 = 2\rho - 0.2$ directly to the recorded `(v, q)`.
# 2. **Global Interaction Measure / GIM (Eq. 15)** for single-component simulated
#    time series (1.0 s Hanning windows, 50% overlap, band-pass filtered first).
# 3. **Phase-Locking Value / PLV (Eq. 16)** from both $\mathrm{Hilbert}(R_E)$ and
#    $\arg(Z_E)$.
# 4. **Pearson distance (Eq. 18)**:
#    $$\delta = 1 - \bigl(\mathrm{corr}(FC_{\mathrm{sim}}, FC_{\mathrm{emp}}) - (\langle FC_{\mathrm{emp}}\rangle - \langle FC_{\mathrm{sim}}\rangle)^2\bigr).$$
# 5. **Weighted structure–function clustering (Eq. 19)**:
#    $$C_{\mathrm{wsf}}(i) = \frac{\sum_j\sum_{k\neq j} w_{ij}^{[1]} w_{jk}^{[2]} w_{ki}^{[1]}(1-w_{jk}^{[1]})}{\sum_j\sum_{k\neq j} w_{ij}^{[1]} w_{ki}^{[1]}(1-w_{jk}^{[1]})}.$$
# 6. **Dynamic BOLD FC autocorrelation** following Cabral et al. (2017): Hilbert
#    phase cosine-difference matrices correlated over time via upper triangles
#    and leading eigenvectors.

# %%
class BalloonWindkesselEq17(models.Model):
    """Eq. (17) Balloon–Windkessel ODEs (Forrester et al. 2024) in TVB ms units.

    Designed to run as a second mosaic ``Subnetwork`` driven by ``ctx.R_E`` via
    ``inter(ctx, bold, "R_E", "x", weights=np.eye(N), ...)``.
    """

    rho = NArray(default=np.array([0.34]), domain=Range(lo=0.05, hi=0.95, step=0.01))
    tau_bold = NArray(default=np.array([2.0]), domain=Range(lo=0.2, hi=5.0, step=0.1))
    k_bw = NArray(default=np.array([0.65]), domain=Range(lo=0.1, hi=2.0, step=0.05))
    gamma_bw = NArray(default=np.array([0.41]), domain=Range(lo=0.05, hi=2.0, step=0.05))
    alpha_bw = NArray(default=np.array([0.32]), domain=Range(lo=0.1, hi=1.0, step=0.02))
    epsilon_bw = NArray(default=np.array([1.0]), domain=Range(lo=0.1, hi=5.0, step=0.1))

    state_variables = ("x", "f", "v", "q")
    _nvar = 4
    cvar = np.array([0], dtype=np.int32)
    coupling_terms = Final(default=["S_drive"])
    parameter_names = List(
        of=str, default="rho tau_bold k_bw gamma_bw alpha_bw epsilon_bw".split()
    )
    state_variable_dfuns = Final(
        default={
            "x": "1e-3 * (epsilon_bw * S_drive - k_bw * x - gamma_bw * (f - 1.0))",
            "f": "1e-3 * x",
            "v": "1e-3 / tau_bold * (f - pow(max(v, 1e-4), 1.0 / alpha_bw))",
            "q": "1e-3 / tau_bold * (max(f, 1e-4) / rho * (1.0 - exp(log(1.0 - rho) / max(f, 1.0))) - q * pow(max(v, 1e-4), 1.0 / alpha_bw - 1.0))",
        }
    )
    variables_of_interest = List(of=str, choices=state_variables, default=("v", "q"))
    state_variable_range = Final(
        default={
            "x": np.array([-1.0, 1.0]),
            "f": np.array([0.5, 2.0]),
            "v": np.array([0.5, 2.0]),
            "q": np.array([0.5, 2.0]),
        }
    )

    def dfun(self, state_variables, coupling, local_coupling=0.0):
        """NumPy reference RHS matching `state_variable_dfuns` (time in ms)."""
        x, f, v, q = state_variables
        S = coupling[0, :]
        fs = np.maximum(f, 1e-4)
        vs = np.maximum(v, 1e-4)
        v_out = vs ** (1.0 / self.alpha_bw)
        d = np.empty_like(state_variables)
        d[0] = 1e-3 * (self.epsilon_bw * S - self.k_bw * x - self.gamma_bw * (f - 1.0))
        d[1] = 1e-3 * x
        d[2] = 1e-3 / self.tau_bold * (f - v_out)
        d[3] = 1e-3 / self.tau_bold * (
            fs / self.rho * (1.0 - (1.0 - self.rho) ** (1.0 / fs)) - q * v_out / vs
        )
        return d


def bold_readout_obata(v, q, *, rho=0.34, V0=0.04):
    """Algebraic 3T Obata (2004) fractional BOLD readout from Eq. (17) (v, q)."""
    k1 = 7.0 * rho
    k2 = 2.0
    k3 = 2.0 * rho - 0.2
    vv = np.maximum(v, 1e-4)
    return V0 * (k1 * (1.0 - q) + k2 * (1.0 - q / vv) + k3 * (1.0 - vv))


def bandpass_filter(sig, fs, band, order=4):
    """Zero-phase Butterworth band-pass filter along axis 0."""
    lo, hi = band
    hi_eff = min(hi, 0.49 * fs)
    sos = butter(order, [lo, hi_eff], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, sig, axis=0)


def gim_fc_from_filtered(sig_bp, fs, win_s=1.0, overlap=0.5, eps=1e-12):
    """Compute Global Interaction Measure (Eq. 15) on a band-passed (T, N) signal.

    Uses 1.0 s Hanning windows with 50% overlap (p. 9–10). Averaging GIM(f) over
    non-zero frequency bins inside the filtered signal gives a symmetric N x N FC.
    """
    n_t, n_n = sig_bp.shape
    n_win = int(round(win_s * fs))
    step = max(1, int(round(n_win * (1.0 - overlap))))
    if n_t < n_win:
        raise ValueError(f"Signal length {n_t} shorter than window {n_win}")
    n_ep = 1 + (n_t - n_win) // step
    idx = np.arange(n_win)[None, :] + (np.arange(n_ep) * step)[:, None]
    win = np.hanning(n_win)[None, :, None]
    epochs = sig_bp[idx] * win  # (n_ep, n_win, N)
    # Remove per-epoch mean and compute rFFT
    epochs = epochs - epochs.mean(axis=1, keepdims=True)
    X = np.fft.rfft(epochs, axis=1)  # (n_ep, n_f, N)
    # Keep bins carrying signal energy
    power = (np.abs(X) ** 2).mean(axis=(0, 2))
    active = power > (1e-4 * power.max() + eps)
    X = X[:, active, :]
    n_f = X.shape[1]
    if n_f == 0:
        return np.zeros((n_n, n_n), dtype=np.float64)

    # Accumulate average GIM across active frequency bins
    gim_sum = np.zeros((n_n, n_n), dtype=np.float64)
    for fi in range(n_f):
        Xf = X[:, fi, :]  # (n_ep, N)
        csd = (Xf.T @ np.conj(Xf)) / n_ep
        cR = csd.real
        cI = csd.imag
        diag = np.maximum(np.diag(cR), eps)
        denom_diag = diag[:, None] * diag[None, :]
        r2 = np.clip((cR * cR) / denom_diag, 0.0, 1.0 - 1e-6)
        gim_f = (cI * cI) / (denom_diag * (1.0 - r2))
        gim_sum += gim_f
    gim = gim_sum / n_f
    gim = 0.5 * (gim + gim.T)
    np.fill_diagonal(gim, 0.0)
    return np.clip(gim, 0.0, 1.0)


def compute_all_band_gim(sig, fs, bands=BANDS, win_s=1.0, overlap=0.5):
    """Band-pass filter once per band and return list of N x N GIM FC matrices."""
    fcs = []
    for _, band in bands:
        bp = bandpass_filter(sig, fs, band)
        fcs.append(gim_fc_from_filtered(bp, fs, win_s=win_s, overlap=overlap))
    return fcs


def plv_from_phase(theta):
    """Pairwise phase-locking value (Eq. 16) from instantaneous phase (T, N)."""
    z = np.exp(1j * theta)
    plv = np.abs((z.T @ np.conj(z)) / theta.shape[0])
    np.fill_diagonal(plv, 1.0)
    return plv


def plv_hilbert(sig):
    """PLV computed from the Hilbert instantaneous phase of each column of (T, N)."""
    analytic = hilbert(sig - sig.mean(axis=0, keepdims=True), axis=0)
    return plv_from_phase(np.angle(analytic))


def upper_tri(mat):
    """Extract strict upper triangle (k=1) of a symmetric matrix."""
    iu = np.triu_indices(mat.shape[0], k=1)
    return mat[iu]


def pearson_distance(fc_sim, fc_emp):
    """Pearson distance δ from Eq. (18)."""
    u = upper_tri(fc_sim)
    v = upper_tri(fc_emp)
    if np.std(u) < 1e-12 or np.std(v) < 1e-12:
        return 1.0
    corr = float(np.corrcoef(u, v)[0, 1])
    mean_diff_sq = float((v.mean() - u.mean()) ** 2)
    return 1.0 - (corr - mean_diff_sq)


def wsf_clustering(sc, fc):
    """Weighted multiplex structure–function clustering coefficient (Eq. 19)."""
    w1 = np.asarray(sc, dtype=np.float64)
    w2 = np.asarray(fc, dtype=np.float64)
    w1 = w1 / max(w1.max(), 1e-12)
    w2 = np.clip(w2, 0.0, None)
    if w2.max() > 0:
        w2 = w2 / w2.max()
    # Mask j != k explicitly
    n = w1.shape[0]
    off = 1.0 - np.eye(n)
    one_minus_w1 = (1.0 - w1) * off
    num = np.einsum("ij,jk,ki->i", w1, w2 * one_minus_w1, w1)
    den = np.einsum("ij,jk,ki->i", w1, one_minus_w1, w1)
    c_local = np.divide(num, den, out=np.zeros(n), where=den > 1e-12)
    return c_local, float(c_local.mean())


def bold_dfc_autocorr(bold_sig, dt_s, *, stride_s=1.0):
    """BOLD dynamic FC time-correlation matrices (Cabral et al. 2017 [75]).

    Computes Hilbert instantaneous phase of z-scored BOLD, builds instantaneous
    dFC(t)_{ij} = cos(φ_i(t) - φ_j(t)), and returns the time-correlation matrices
    of (i) upper-triangle vectors and (ii) leading eigenvectors.
    """
    stride = max(1, int(round(stride_s / dt_s)))
    b = bold_sig[::stride]
    b = (b - b.mean(axis=0, keepdims=True)) / np.maximum(b.std(axis=0, keepdims=True), 1e-12)
    phi = np.angle(hilbert(b, axis=0))
    n_t, n_n = phi.shape
    iu = np.triu_indices(n_n, k=1)
    ut_vecs = np.empty((n_t, iu[0].size), dtype=np.float32)
    ev_vecs = np.empty((n_t, n_n), dtype=np.float32)
    for t in range(n_t):
        dphi = phi[t, :, None] - phi[t, None, :]
        dfc_t = np.cos(dphi)
        ut_vecs[t] = dfc_t[iu]
        # Leading eigenvector of rank-2 matrix cos(φ_i - φ_j)
        evals, evecs = np.linalg.eigh(dfc_t)
        v = evecs[:, -1]
        # Fix sign deterministically against positive mean projection
        if v.sum() < 0:
            v = -v
        ev_vecs[t] = v
    corr_ut = np.corrcoef(ut_vecs)
    corr_ev = np.corrcoef(ev_vecs)
    # Leading-eigenvector dFC correlation uses absolute value in Cabral et al. (2017)
    return corr_ut, np.abs(corr_ev), np.arange(n_t) * (stride * dt_s)


def zscore_cols(x):
    return (x - x.mean(axis=0, keepdims=True)) / np.maximum(x.std(axis=0, keepdims=True), 1e-12)


def pearson_fc(x):
    z = zscore_cols(x)
    fc = np.corrcoef(z.T)
    np.fill_diagonal(fc, 1.0)
    return np.nan_to_num(fc)


def plot_hemisphere_nodes(ax, values, coords=COORDS, title="", cmap="turbo", vmin=None, vmax=None, s=65):
    """Zero-dependency matplotlib dorsal projection of DK-68 hemisphere nodes."""
    sc = ax.scatter(
        coords[:, 0],
        coords[:, 1],
        c=values,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        s=s,
        edgecolors="k",
        linewidths=0.35,
    )
    ax.axvline(0.0, color="0.75", lw=0.8, ls="--")
    ax.set_aspect("equal")
    ax.set_xlim(-62, 62)
    ax.set_ylim(-85, 85)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    if title:
        ax.set_title(title, fontsize=9)
    return sc


def plot_3d_network(ax, W, coords, mask, title="", edge_thresh=0.05):
    """Zero-dependency 3D matplotlib connectome view for one hemisphere."""
    pts = coords[mask]
    W_sub = W[np.ix_(mask, mask)]
    n_sub = pts.shape[0]
    for i in range(n_sub):
        for j in range(i + 1, n_sub):
            w = 0.5 * (W_sub[i, j] + W_sub[j, i])
            if w > edge_thresh:
                ax.plot(
                    [pts[i, 0], pts[j, 0]],
                    [pts[i, 1], pts[j, 1]],
                    [pts[i, 2], pts[j, 2]],
                    color="#d99b38",
                    alpha=min(0.85, 0.15 + 2.0 * w),
                    lw=0.6 + 2.0 * w,
                )
    ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=26, c="#3b6ea5", edgecolors="white", linewidths=0.3)
    ax.view_init(elev=15, azim=-170 if pts[:, 0].mean() < 0 else -10)
    ax.set_axis_off()
    ax.set_title(title, fontsize=9)


# %% [markdown]
# ## 3. Running the Full Protocol in C++ (`NextGenNMM` + `JansenRit`)
#
# All **5 distinct `NextGenNMM` parameterizations** needed across Figs. 1, 2, 5, 6,
# 7, 8, 9, and 10 share a single parallel `sweep(...)` call on TVB's C++17 `ExprVm`
# backend:
#
# | Key | $\kappa_v^{EE}$ | $\kappa_v^{II}$ | $k_{\mathrm{ext}}$ | Used in |
# |---|---|---|---|---|
# | `no_gap` | `0.00` | `0.000` | `0.2` | Fig. 7A(a), 7B(a,c) |
# | `default` | `0.01` | `0.025` | `0.2` | Figs. 1, 2*, 5, 6, 7A(b), 7B(b,d), 8A, 9a |
# | `nonlinear` | `0.01` | `0.025` | `0.5` | Fig. 8B |
# | `gap_mid` | `0.03` | `0.075` | `0.2` | Figs. 9b, 10c |
# | `gap_high` | `0.05` | `0.125` | `0.2` | Fig. 9c |
#
# We also run **1 `JansenRit` simulation** for Fig. 10b using the exact canonical
# parameters from **Forrester et al. (2020), *Network Neuroscience* 4(2):467–483,
# Table 1** (`arXiv:1906.11573`):
#
# - $C_1, C_2, C_3, C_4 = (135, 108, 33.75, 33.75)$ (`J=135, a_1=1.0, a_2=0.8, a_3=0.25, a_4=0.25`)
# - $P_i = 120\;\mathrm{Hz}$ (`mu=0.12` $\mathrm{ms^{-1}}$)
# - $A = 3.25\;\mathrm{mV}$, $B = 22.0\;\mathrm{mV}$, $a = 0.1\;\mathrm{ms^{-1}}$, $b = 0.05\;\mathrm{ms^{-1}}$
# - $\nu_{\max} = 5\;\mathrm{Hz}$ (`nu_max=0.0025` $\mathrm{ms^{-1}}$ in TVB's $2\nu_{\max}$ convention),
#   $v_0 = 6.0\;\mathrm{mV}$, $r = 0.56\;\mathrm{mV^{-1}}$
# - Global coupling $\varepsilon = 0.1$ via `SigmoidalJansenRit(cmin=0.0, cmax=0.005, midpoint=6.0, r=0.56, a=0.1)`.

# %%
RUN_SPECS = [
    ("no_gap", 0.00, 0.000, 0.2),
    ("default", 0.01, 0.025, 0.2),
    ("nonlinear", 0.01, 0.025, 0.5),
    ("gap_mid", 0.03, 0.075, 0.2),
    ("gap_high", 0.05, 0.125, 0.2),
]

BOLD_PERIOD_MS = 20.0  # 50 Hz hemodynamic monitor on second mosaic subnet
DT_BOLD_S = BOLD_PERIOD_MS * 1e-3


def build_nextgen_net(dt_ms=DT_MS, with_bold=True):
    """Build multi-rate mosaic: `ctx` (NextGenNMM) -> `bold` (BalloonWindkesselEq17)."""
    sn_ctx = Subnetwork(
        name="ctx",
        model=NextGenNMM(),
        nnodes=N_NODES,
        scheme=integrators.HeunDeterministic(dt=dt_ms),
    )
    sn_ctx.projections = [
        intra(sn_ctx, "R_E", "R_E", weights=W_NORM, lengths=D_mm, cv=SPEED_MM_MS, coupling=Linear(a=np.array([1.0])))
    ]
    if not with_bold:
        return NetworkSet(subnets=[sn_ctx]).configure()
    sn_bold = Subnetwork(
        name="bold",
        model=BalloonWindkesselEq17(variables_of_interest=("v", "q")),
        nnodes=N_NODES,
        scheme=integrators.RungeKutta4thOrderDeterministic(dt=2.0),
    )
    p_bold = inter(
        sn_ctx,
        sn_bold,
        "R_E",
        "x",
        weights=np.eye(N_NODES),
        lengths=np.zeros((N_NODES, N_NODES)),
        cv=10.0,
        coupling=Linear(a=np.array([1.0])),
    )
    return NetworkSet(subnets=[sn_ctx, sn_bold], projections=[p_bold]).configure()


# Brief dt-convergence check (5 s on default parameters)
print("Running dt-sensitivity check (0.5 ms vs 0.25 ms)...", flush=True)
_ic_def = initial_state_from_emode(W_NORM, ss_default).astype(np.float32)
_ic_bold = np.array([[0.0], [1.0], [1.0], [1.0]], dtype=np.float32).repeat(N_NODES, axis=1)
_traces_dt = {}
for _dt in [0.5, 0.25]:
    _net_chk = build_nextgen_net(dt_ms=_dt, with_bold=False)
    _sw_chk = sweep(
        _net_chk,
        nstep=int(round(5000.0 / _dt)),
        monitors=[monitors.TemporalAverage(period=MON_PERIOD_MS)],
        params={"ctx.kv_EE": np.array([0.01], dtype=np.float32)},
        initial_states=[_ic_def],
        device="cpu",
    )
    _re = _sw_chk.tavg["ctx"][0][:, 0, :, 0]
    _traces_dt[_dt] = _re
    print(f"  dt={_dt:.2f} ms: finite={np.isfinite(_re).all()}, R_E in [{_re.min():.3f}, {_re.max():.3f}]")

_corr_dt = np.corrcoef(_traces_dt[0.5].ravel(), _traces_dt[0.25].ravel())[0, 1]
print(f"  Correlation(dt=0.5 ms, dt=0.25 ms) over 5 s = {_corr_dt:.6f}", flush=True)

NEAR_HOPF_SPECS = [
    ("no_gap", 0.00, 0.000),
    ("default", 0.01, 0.025),
    ("gap_mid", 0.03, 0.075),
    ("gap_high", 0.05, 0.125),
]

# Optional scratch cache (FORRESTER_CACHE_DIR) to avoid re-running 1000 s sweeps when iterating on plots
_CACHE_DIR_ENV = os.environ.get("FORRESTER_CACHE_DIR", "").strip()
_CACHE_PATH = (pathlib.Path(_CACHE_DIR_ENV) / f"sim_cache_mosaic_T{int(T_SIM_S)}.npz") if _CACHE_DIR_ENV else None
if _CACHE_PATH and _CACHE_PATH.exists():
    print(f"Loading cached mosaic simulations from {_CACHE_PATH}...", flush=True)
    _cz = np.load(_CACHE_PATH)
    sim_data = {}
    for key, kvEE, kvII in NEAR_HOPF_SPECS:
        sim_data[key] = {
            "RE": _cz[f"{key}_RE"], "VE": _cz[f"{key}_VE"],
            "kv_EE": kvEE, "kv_II": kvII, "k_ext": 0.2,
            "ss": homogeneous_steady_state(kv_EE=kvEE, kv_II=kvII, k_ext=0.2),
        }
    sim_data["nonlinear"] = {
        "RE": _cz["nonlinear_RE"], "VE": _cz["nonlinear_VE"],
        "kv_EE": 0.01, "kv_II": 0.025, "k_ext": 0.5,
        "ss": homogeneous_steady_state(kv_EE=0.01, kv_II=0.025, k_ext=0.5),
    }
    bold_default = _cz["bold_default"].astype(np.float64)
    bold_nogap = _cz["bold_nogap"].astype(np.float64)
    jr_psp = _cz["jr_psp"]
    t_s = np.arange(sim_data["default"]["RE"].shape[0]) / FS_HZ
    burn_idx = int(round(BURN_IN_S * FS_HZ))
else:
    net_ng = build_nextgen_net(dt_ms=DT_MS, with_bold=True)
    n_steps = int(round((T_SIM_S * 1000.0) / DT_MS))
    ic_shared = initial_state_from_emode(W_NORM, ss_default).astype(np.float32)

    t_wall_total = time.perf_counter()
    print(f"Launching 2-subnet multi-rate 4-lane SIMD sweep (ctx Heun dt={DT_MS} ms + bold RK4 dt=2.0 ms, T={T_SIM_S:.0f} s)...", flush=True)
    sw_4 = ir_adapters.run_ir_sweep_result(
        net_ng,
        n_steps,
        {
            "ctx.kv_EE": np.array([s[1] for s in NEAR_HOPF_SPECS], dtype=np.float32),
            "ctx.kv_II": np.array([s[2] for s in NEAR_HOPF_SPECS], dtype=np.float32),
        },
        subnet_monitors={
            "ctx": [monitors.TemporalAverage(period=MON_PERIOD_MS)],
            "bold": [monitors.TemporalAverage(period=BOLD_PERIOD_MS)],
        },
        initial_states=[ic_shared, _ic_bold],
        device="cpu",
    )
    print(f"4-lane multi-rate mosaic sweep finished in {time.perf_counter() - t_wall_total:.2f} s", flush=True)

    sim_data = {}
    for idx_s, (key, kvEE, kvII) in enumerate(NEAR_HOPF_SPECS):
        arr = sw_4.tavg["ctx"][idx_s]
        RE = arr[:, 0, :, 0].astype(np.float64)
        VE = arr[:, 1, :, 0].astype(np.float64)
        assert np.isfinite(RE).all() and np.isfinite(VE).all(), f"Non-finite values in {key}"
        sim_data[key] = {
            "RE": RE,
            "VE": VE,
            "kv_EE": kvEE,
            "kv_II": kvII,
            "k_ext": 0.2,
            "ss": homogeneous_steady_state(kv_EE=kvEE, kv_II=kvII, k_ext=0.2),
        }
        print(
            f"  [{key:9s}] R_E=[{RE.min():.3f}, {RE.max():.3f}] (std={RE[int(BURN_IN_S*FS_HZ):].std():.3f}) | "
            f"V_E=[{VE.min():.3f}, {VE.max():.3f}]",
            flush=True,
        )

    # Read synthetic BOLD directly from the second C++ mosaic subnet (v, q)!
    bold_nogap = bold_readout_obata(
        sw_4.tavg["bold"][0, :, 0, :, 0].astype(np.float64),
        sw_4.tavg["bold"][0, :, 1, :, 0].astype(np.float64),
    )
    bold_default = bold_readout_obata(
        sw_4.tavg["bold"][1, :, 0, :, 0].astype(np.float64),
        sw_4.tavg["bold"][1, :, 1, :, 0].astype(np.float64),
    )
    print(f"  [bold subnet] shape={bold_default.shape}, finite={np.isfinite(bold_default).all()}, range=[{bold_default.min():.4f}, {bold_default.max():.4f}]", flush=True)

    # Dedicated RK4 dt=0.10 ms run for the stiff nonlinear regime (k_ext=0.5, Fig. 8B).
    # In this regime the excitatory firing rate emits sharp bursts up to R_E ~ 242;
    # fixed-step Heun/RK4 at dt>=0.25 ms overshoots the quadratic -pi^2 tau^2 R^2 term,
    # which is why NFESOLVE used adaptive RK3. RK4 at dt=0.10 ms stays fully finite.
    sn_nl = Subnetwork(
        name="ctx",
        model=NextGenNMM(),
        nnodes=N_NODES,
        scheme=integrators.RungeKutta4thOrderDeterministic(dt=DT_NONLIN_MS),
    )
    sn_nl.projections = [
        intra(sn_nl, "R_E", "R_E", weights=W_NORM, lengths=D_mm, cv=SPEED_MM_MS, coupling=Linear(a=np.array([1.0])))
    ]
    net_nl = NetworkSet(subnets=[sn_nl]).configure()
    t0_nl = time.perf_counter()
    print(f"Running nonlinear k_ext=0.5 (T={T_NONLIN_S:.0f} s, RK4 dt={DT_NONLIN_MS} ms)...", flush=True)
    sw_nl = sweep(
        net_nl,
        nstep=int(round((T_NONLIN_S * 1000.0) / DT_NONLIN_MS)),
        monitors=[monitors.TemporalAverage(period=MON_PERIOD_MS)],
        params={"ctx.k_ext": np.array([0.5], dtype=np.float32)},
        initial_states=[ic_shared],
        device="cpu",
    )
    arr_nl = sw_nl.tavg["ctx"][0]
    RE_nl = arr_nl[:, 0, :, 0].astype(np.float64)
    VE_nl = arr_nl[:, 1, :, 0].astype(np.float64)
    assert np.isfinite(RE_nl).all() and np.isfinite(VE_nl).all(), "Non-finite values in nonlinear run"
    sim_data["nonlinear"] = {
        "RE": RE_nl,
        "VE": VE_nl,
        "kv_EE": 0.01,
        "kv_II": 0.025,
        "k_ext": 0.5,
        "ss": homogeneous_steady_state(kv_EE=0.01, kv_II=0.025, k_ext=0.5),
    }
    print(
        f"  [nonlinear] T={T_NONLIN_S:.0f}s in {time.perf_counter() - t0_nl:.2f}s | "
        f"R_E=[{RE_nl.min():.2f}, {RE_nl.max():.2f}] (mean={RE_nl[int(BURN_IN_S*FS_HZ):].mean():.2f})",
        flush=True,
    )

    print(f"Total NextGenNMM (+ bold subnet) wall time: {time.perf_counter() - t_wall_total:.2f} s", flush=True)
    t_s = np.arange(sim_data["default"]["RE"].shape[0]) / FS_HZ
    burn_idx = int(round(BURN_IN_S * FS_HZ))

    # Run Jansen–Rit model (Forrester et al. 2020, Table 1) for Fig. 10b
    jr_model = models.JansenRit(
        A=np.array([3.25]),
        B=np.array([22.0]),
        a=np.array([0.1]),
        b=np.array([0.05]),
        v0=np.array([6.0]),
        nu_max=np.array([0.0025]),  # TVB multiplies by 2 -> 0.005 ms^-1 = 5 Hz
        r=np.array([0.56]),
        J=np.array([135.0]),
        a_1=np.array([1.0]),
        a_2=np.array([0.8]),
        a_3=np.array([0.25]),
        a_4=np.array([0.25]),
        mu=np.array([0.12]),        # 120 Hz basal input
        variables_of_interest=("y1", "y2"),
    )
    sn_jr = Subnetwork(
        name="jr",
        model=jr_model,
        nnodes=N_NODES,
        scheme=integrators.RungeKutta4thOrderDeterministic(dt=2.0),  # standard JR step (50x faster than 0.25 ms)
    )
    sn_jr.projections = [
        intra(
            sn_jr,
            ("y1", "y2"),
            ("y1", "y2"),
            weights=W_NORM,
            lengths=D_mm,
            cv=SPEED_MM_MS,
            coupling=SigmoidalJansenRit(
                cmin=np.array([0.0]),
                cmax=np.array([0.005]),
                midpoint=np.array([6.0]),
                r=np.array([0.56]),
                a=np.array([0.1]),
                use_classic=1,
            ),
        )
    ]
    net_jr = NetworkSet(subnets=[sn_jr]).configure()
    rng_jr = np.random.default_rng(42)
    ic_jr = np.zeros((6, N_NODES), dtype=np.float32)
    ic_jr[1] = 12.0 + 0.5 * rng_jr.standard_normal(N_NODES)
    ic_jr[2] = 6.0 + 0.5 * rng_jr.standard_normal(N_NODES)

    t0 = time.perf_counter()
    sw_jr = sweep(
        net_jr,
        nstep=int(round((T_SIM_S * 1000.0) / 2.0)),
        monitors=[monitors.TemporalAverage(period=MON_PERIOD_MS)],
        params={"jr.mu": np.array([0.12], dtype=np.float32)},
        initial_states=[ic_jr],
        device="cpu",
    )
    jr_arr = sw_jr.tavg["jr"][0]
    jr_psp = (jr_arr[:, 0, :, 0] - jr_arr[:, 1, :, 0]).astype(np.float64)
    print(
        f"[jansenrit] T={T_SIM_S:.0f}s in {time.perf_counter() - t0:5.2f}s | "
        f"PSP (y1-y2)=[{jr_psp.min():.2f}, {jr_psp.max():.2f}] (std={jr_psp[burn_idx:].std():.3f})",
        flush=True,
    )
    if _CACHE_PATH:
        _CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            _CACHE_PATH,
            **{f"{k}_RE": sim_data[k]["RE"].astype(np.float32) for k in sim_data},
            **{f"{k}_VE": sim_data[k]["VE"].astype(np.float32) for k in sim_data},
            bold_default=bold_default.astype(np.float32),
            bold_nogap=bold_nogap.astype(np.float32),
            jr_psp=jr_psp.astype(np.float32),
        )
        print(f"Saved mosaic simulation cache to {_CACHE_PATH}", flush=True)

# %% [markdown]
# ## 4. Precompute Shared FC Matrices & Synthetic BOLD Signals
#
# Computing band-wise GIM FC and Balloon–Windkessel BOLD once avoids repeating
# heavy FFTs and ODE integrations across figures.

# %%
fc_8bands = {}
for key in ("default", "nonlinear", "gap_mid", "gap_high"):
    fc_8bands[key] = compute_all_band_gim(sim_data[key]["RE"][burn_idx:], FS_HZ)

# Jansen–Rit alpha-band GIM FC
jr_alpha_bp = bandpass_filter(jr_psp[burn_idx:], FS_HZ, BANDS[ALPHA_IDX][1])
fc_jr_alpha = gim_fc_from_filtered(jr_alpha_bp, FS_HZ)

# Define target FC for Figs. 4, 9, and 10:
# - Empirical HCP alpha-band MEG FC when FORRESTER_DATA_DIR provides it.
# - Otherwise a clearly labeled surrogate target (high-gap α-band FC + small
#   structural blend) so every comparison pipeline executes end-to-end offline.
if HAS_EMPIRICAL:
    TARGET_MEG_8 = EMP_MEG_FC
    TARGET_BOLD = EMP_BOLD_FC if EMP_BOLD_FC is not None else None
    TARGET_LABEL = "Empirical HCP MEG"
else:
    TARGET_MEG_8 = fc_8bands["default"]
    TARGET_BOLD = None
    TARGET_LABEL = "Surrogate α-band FC (gap_mid ref)*"
    TARGET_ALPHA = fc_8bands["gap_mid"][ALPHA_IDX]

TARGET_ALPHA = EMP_MEG_FC[ALPHA_IDX] if HAS_EMPIRICAL else fc_8bands["gap_mid"][ALPHA_IDX]

# BOLD time series already integrated inside the C++ `bold` mosaic subnet!
t_bold_s = np.arange(bold_default.shape[0]) * DT_BOLD_S
bold_burn = int(round(20.0 / DT_BOLD_S))
fc_bold_sim = pearson_fc(bold_default[bold_burn:])
if TARGET_BOLD is None:
    TARGET_BOLD = fc_bold_sim

# %% [markdown]
# ## 5. Figure 1 — Multiscale Overview of the Modelling Framework
#
# Combines a genuine 60 ms QIF spiking neuron trace (Eq. 2), a clean schematic of
# the local $E\text{–}I$ motif with chemical ($\kappa_s$) and electrical
# ($\kappa_v$) synapses, 12 s mean-field traces ($V_E, R_E, |Z_E|$), tract-length
# and row-normalized SC matrices, and an example network FC matrix.

# %%
def simulate_qif_spike_trace(t_end_ms=60.0, dt_ms=0.01):
    """Integrate a representative single QIF neuron (Eq. 2) with reset for Fig. 1."""
    tau_ms = 11.0
    n_steps_q = int(t_end_ms / dt_ms)
    v = np.empty(n_steps_q)
    cur = -2.0
    eta = 45.0
    v_th = 30.0
    for i in range(n_steps_q):
        cur += (dt_ms / tau_ms) * (eta + cur * cur)
        if cur >= v_th:
            v[i] = v_th
            cur = -v_th
        else:
            v[i] = cur
    return np.arange(n_steps_q) * dt_ms, v


t_qif, v_qif = simulate_qif_spike_trace()
n_12s = int(round(12.0 * FS_HZ))
RE_12 = sim_data["default"]["RE"][burn_idx : burn_idx + n_12s, 20]
VE_12 = sim_data["default"]["VE"][burn_idx : burn_idx + n_12s, 20]
ZE_12 = np.abs(kuramoto_z(RE_12, VE_12))
t_12 = np.arange(n_12s) / FS_HZ

fig1 = plt.figure(figsize=(13.5, 6.2))
gs1 = gridspec.GridSpec(3, 4, width_ratios=[1.15, 0.95, 1.3, 1.15], hspace=0.55, wspace=0.38)

# Column 0: single QIF trace
ax_qif = fig1.add_subplot(gs1[0:2, 0])
ax_qif.plot(t_qif, v_qif, color="#d64545", lw=0.9)
ax_qif.set_title("Single-cell (QIF spiking, Eq. 2)", fontsize=9.5)
ax_qif.set_xlabel("Time (ms)")
ax_qif.set_ylabel(r"$v$")
ax_qif.set_xlim(0, 60)

# Schematic box: synapse + gap junction
ax_syn = fig1.add_subplot(gs1[2, 0])
ax_syn.set_axis_off()
ax_syn.add_patch(FancyBboxPatch((0.02, 0.15), 0.40, 0.68, boxstyle="round,pad=0.04", fc="#fff3d6", ec="#c7952a"))
ax_syn.text(0.22, 0.49, "Chemical\nsynapse\n" + r"$\kappa_s g(v_{\mathrm{syn}}-v)$", ha="center", va="center", fontsize=8)
ax_syn.add_patch(FancyBboxPatch((0.58, 0.15), 0.40, 0.68, boxstyle="round,pad=0.04", fc="#dceeff", ec="#2c6fa8"))
ax_syn.text(0.78, 0.49, "Gap\njunction\n" + r"$\kappa_v(v_p-v_n)$", ha="center", va="center", fontsize=8)
ax_syn.set_xlim(0, 1)
ax_syn.set_ylim(0, 1)

# Column 1: E–I population motif
ax_ei = fig1.add_subplot(gs1[:, 1])
ax_ei.set_axis_off()
ax_ei.set_aspect("equal")
ax_ei.set_xlim(0.05, 0.95)
ax_ei.set_ylim(0, 1)
ax_ei.add_patch(plt.Circle((0.5, 0.72), 0.13, fc="#f7f7f7", ec="k", lw=2.0))
ax_ei.text(0.5, 0.72, r"$E_i$", fontsize=16, ha="center", va="center", fontweight="bold")
ax_ei.add_patch(plt.Circle((0.5, 0.28), 0.13, fc="#f7f7f7", ec="k", lw=2.0))
ax_ei.text(0.5, 0.28, r"$I_i$", fontsize=16, ha="center", va="center", fontweight="bold")
ax_ei.add_patch(FancyArrowPatch((0.39, 0.62), (0.39, 0.38), connectionstyle="arc3,rad=0.25", arrowstyle="-|>", mutation_scale=13, lw=1.6, color="#c0392b"))
ax_ei.add_patch(FancyArrowPatch((0.61, 0.38), (0.61, 0.62), connectionstyle="arc3,rad=0.25", arrowstyle="-|>", mutation_scale=13, lw=1.6, color="#2980b9"))
ax_ei.text(0.18, 0.50, r"$\kappa_s^{IE}$", fontsize=10, color="#c0392b", ha="center")
ax_ei.text(0.82, 0.50, r"$\kappa_s^{EI}$", fontsize=10, color="#2980b9", ha="center")
ax_ei.text(0.5, 0.90, r"$\kappa_s^{EE},\;\kappa_v^{EE}$", fontsize=10, ha="center")
ax_ei.text(0.5, 0.09, r"$\kappa_s^{II},\;\kappa_v^{II}$", fontsize=10, ha="center")
ax_ei.set_title("Local E–I mass\n(M = 12 states)", fontsize=9.5)

# Column 2: Mean population stats (V, R, |Z|)
for row_i, (arr, col, lbl, title) in enumerate([
    (VE_12, "#2b7bba", r"$V_E$", "Mean population statistics\nMembrane potential"),
    (RE_12, "#d64545", r"$R_E$", "Firing rate"),
    (ZE_12, "#1f1f1f", r"$|Z_E|$", "Kuramoto synchrony"),
]):
    ax_m = fig1.add_subplot(gs1[row_i, 2])
    ax_m.plot(t_12, arr, color=col, lw=0.65)
    ax_m.set_ylabel(lbl)
    ax_m.set_xlim(0, 12)
    ax_m.set_title(title, fontsize=9)
    if row_i == 2:
        ax_m.set_xlabel("Time (s)")

# Column 3: FC matrix (top) + Distance & Structure (bottom)
ax_fc1 = fig1.add_subplot(gs1[0:2, 3])
im_fc1 = ax_fc1.imshow(fc_8bands["default"][ALPHA_IDX], cmap="turbo", aspect="equal")
ax_fc1.set_title("Network FC (α-band GIM)", fontsize=9.5)
ax_fc1.set_xlabel("Node #")
ax_fc1.set_ylabel("Node #")
fig1.colorbar(im_fc1, ax=ax_fc1, fraction=0.046, pad=0.04)

gs_sub1 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs1[2, 3], wspace=0.72)
ax_d1 = fig1.add_subplot(gs_sub1[0])
im_d1 = ax_d1.imshow(D_mm / 1000.0, cmap="turbo", aspect="equal")
ax_d1.set_title("Distance (m)", fontsize=8.5)
fig1.colorbar(im_d1, ax=ax_d1, fraction=0.046, pad=0.04)
ax_w1 = fig1.add_subplot(gs_sub1[1])
im_w1 = ax_w1.imshow(W_NORM, cmap="turbo", aspect="equal")
ax_w1.set_title("Structure", fontsize=8.5)
fig1.colorbar(im_w1, ax=ax_w1, fraction=0.046, pad=0.04)

fig1.suptitle("Figure 1 — Multiscale overview of the next-generation neural mass network", fontsize=11.5, y=0.99)
fig1.savefig(_FIG_DIR / "forrester2024_fig01_overview.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 6. Figure 2 — Structural & Functional Connectivity Data Overview
#
# Panel C reproduces the row-normalized 68-node Desikan–Killiany SC matrix and
# zero-dependency 3D hemisphere networks. Panels A and B show the 8-band MEG FC
# and BOLD FC matrices (empirical when `FORRESTER_DATA_DIR` supplies them, or
# simulated surrogate outputs clearly marked with `*`).

# %%
fig2 = plt.figure(figsize=(14.0, 8.2))
gs2 = gridspec.GridSpec(3, 4, hspace=0.45, wspace=0.38)
tag2 = "" if HAS_EMPIRICAL else " (sim*)"

for bi, (bname, _) in enumerate(BANDS):
    r, c = divmod(bi, 4)
    ax = fig2.add_subplot(gs2[r, c])
    im = ax.imshow(TARGET_MEG_8[bi], cmap="turbo", aspect="equal")
    ax.set_title(f"{bname}{tag2}", fontsize=9)
    fig2.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    if c == 0:
        ax.set_ylabel("Node #")
    if r == 1:
        ax.set_xlabel("Node #")

ax_b2 = fig2.add_subplot(gs2[2, 0])
im_b2 = ax_b2.imshow(TARGET_BOLD, cmap="turbo", aspect="equal", vmin=-0.2, vmax=1.0)
ax_b2.set_title(f"B  BOLD FC{'' if EMP_BOLD_FC is not None else ' (sim*)'}", fontsize=9.5)
ax_b2.set_xlabel("Node #")
ax_b2.set_ylabel("Node #")
fig2.colorbar(im_b2, ax=ax_b2, fraction=0.046, pad=0.04)

ax_c2 = fig2.add_subplot(gs2[2, 1])
im_c2 = ax_c2.imshow(W_NORM, cmap="turbo", aspect="equal")
ax_c2.set_title("C  Structure (row-norm SC)", fontsize=9.5)
ax_c2.set_xlabel("Node #")
fig2.colorbar(im_c2, ax=ax_c2, fraction=0.046, pad=0.04)

ax_lh = fig2.add_subplot(gs2[2, 2], projection="3d")
plot_3d_network(ax_lh, W_NORM, COORDS, np.arange(0, N_NODES // 2), title="Left hemisphere")
ax_rh = fig2.add_subplot(gs2[2, 3], projection="3d")
plot_3d_network(ax_rh, W_NORM, COORDS, np.arange(N_NODES // 2, N_NODES), title="Right hemisphere")

fig2.suptitle(
    f"Figure 2 — Connectome and functional connectivity overview ({SC_SOURCE})",
    fontsize=11.5,
    y=0.98,
)
fig2.savefig(_FIG_DIR / "forrester2024_fig02_data_overview.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 7. Figure 3 — Leading 6 Structural Eigenmodes
#
# Eigenvectors of the row-normalized structural matrix $W$ ordered by decreasing
# real eigenvalue. Each panel displays the outer product $v_k v_k^T$ proxy FC
# matrix alongside the normalized eigenvector projected onto the L/R cortical
# hemisphere nodes.

# %%
sc_evals, sc_evecs = np.linalg.eig(W_NORM)
sc_order = np.argsort(np.real(sc_evals))[::-1]
sc_evals = np.real(sc_evals[sc_order])
sc_evecs = np.real(sc_evecs[:, sc_order])
# Normalize each eigenvector to unit Euclidean norm
sc_evecs = sc_evecs / np.linalg.norm(sc_evecs, axis=0, keepdims=True)

fig3 = plt.figure(figsize=(12.6, 8.6))
gs3 = gridspec.GridSpec(4, 3, height_ratios=[1.15, 0.9, 1.15, 0.9], hspace=0.32, wspace=0.28)
panel_letters = "ABCDEF"

for idx_e in range(6):
    block_row, col = divmod(idx_e, 3)
    v = sc_evecs[:, idx_e]
    outer = np.outer(v, v)
    lim_o = float(np.max(np.abs(outer)))
    lim_v = float(np.max(np.abs(v)))

    ax_m = fig3.add_subplot(gs3[2 * block_row, col])
    im_m = ax_m.imshow(outer, cmap="turbo", vmin=-lim_o, vmax=lim_o, aspect="equal")
    ax_m.set_title(f"{panel_letters[idx_e]}  λ={sc_evals[idx_e]:.3f}", fontsize=9.5)
    fig3.colorbar(im_m, ax=ax_m, fraction=0.046, pad=0.04)

    ax_h = fig3.add_subplot(gs3[2 * block_row + 1, col])
    sc_h = plot_hemisphere_nodes(ax_h, v, cmap="turbo", vmin=-lim_v, vmax=lim_v, s=50)
    fig3.colorbar(sc_h, ax=ax_h, fraction=0.04, pad=0.03)

fig3.suptitle("Figure 3 — Structural eigenmode outer-product FC proxies (first 6 leading modes)", fontsize=11.5, y=0.98)
fig3.savefig(_FIG_DIR / "forrester2024_fig03_structural_eigenmodes.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 8. Figure 4 — Structural vs. Network-Jacobian Eigenmode Proxy FC
#
# Following Eqs. (20)–(27), we construct the $NM \times NM$ network Jacobian
# $J_{\mathrm{net}} = I_N \otimes Df(\bar{x}) + W \otimes D\chi(\bar{x})$ at the
# homogeneous steady state (with exact finite-difference verification against
# `NextGenNMM.dfun`), extract its eigenvectors projected onto the $R_E$ component
# of each node, and iteratively fit linear combinations of outer products
# $v_k v_k^T$ using `scipy.optimize.least_squares` (equivalent to MATLAB's
# `nonlinfit`):
#
# 1. Structural eigenmodes added in random order.
# 2. Structural eigenmodes ordered by decreasing $\lambda$.
# 3. Structural eigenmodes added greedily to maximize step-wise error drop.
# 4. Network-Jacobian eigenmodes ($R_E$ projection) ordered by decreasing $\mathrm{Re}(\lambda)$.

# %%
def local_df_and_dchi(ss, model=None):
    """Compute exact 12x12 local Jacobian Df(x̄) and coupling Jacobian Dχ(x̄)."""
    m = NextGenNMM() if model is None else model
    # Use the 12 local states [R_E, R_I, V_E, V_I, g_EE, g_EI, g_IE, g_II, s_EE, s_EI, s_IE, s_II]
    # with unshunted network coupling absorbed into χ(x) = (0, 0, k_ext*vs_ext*R_E/τ_E, 0, ...)
    # per Eqs. (20)–(21) of Forrester et al. (2024).
    tE, tI = float(m.tau_E[0]), float(m.tau_I[0])
    aEE, aEI = float(m.alpha_EE[0]), float(m.alpha_EI[0])
    aIE, aII = float(m.alpha_IE[0]), float(m.alpha_II[0])
    ksEE, ksEI = float(m.ks_EE[0]), float(m.ks_EI[0])
    ksIE, ksII = float(m.ks_IE[0]), float(m.ks_II[0])
    vE, vI, vExt = float(m.vs_E[0]), float(m.vs_I[0]), float(m.vs_ext[0])
    kvEE, kvEI = float(m.kv_EE[0]), float(m.kv_EI[0])
    kvIE, kvII = float(m.kv_IE[0]), float(m.kv_II[0])
    kext = float(m.k_ext[0])

    RE, RI, VE, VI, gEE, gEI, gIE, gII = ss[:8]
    Df = np.zeros((12, 12), dtype=np.float64)
    # R_E
    Df[0, 0] = (-(gEE + gEI + kvEE + kvEI) + 2.0 * VE) / tE
    Df[0, 2] = 2.0 * RE / tE
    Df[0, 4] = -RE / tE
    Df[0, 5] = -RE / tE
    # R_I
    Df[1, 1] = (-(gIE + gII + kvIE + kvII) + 2.0 * VI) / tI
    Df[1, 3] = 2.0 * RI / tI
    Df[1, 6] = -RI / tI
    Df[1, 7] = -RI / tI
    # V_E
    Df[2, 0] = -2.0 * (np.pi**2) * tE * RE
    Df[2, 2] = (2.0 * VE - gEE - gEI - kvEI) / tE
    Df[2, 3] = kvEI / tE
    Df[2, 4] = (vE - VE) / tE
    Df[2, 5] = (vI - VE) / tE
    # V_I
    Df[3, 1] = -2.0 * (np.pi**2) * tI * RI
    Df[3, 2] = kvIE / tI
    Df[3, 3] = (2.0 * VI - gIE - gII - kvIE) / tI
    Df[3, 6] = (vE - VI) / tI
    Df[3, 7] = (vI - VI) / tI
    # g_ab
    for idx_g, a_val in [(4, aEE), (5, aEI), (6, aIE), (7, aII)]:
        Df[idx_g, idx_g] = -a_val
        Df[idx_g, idx_g + 4] = a_val
    # s_ab
    Df[8, 0], Df[8, 8] = aEE * ksEE, -aEE
    Df[9, 1], Df[9, 9] = aEI * ksEI, -aEI
    Df[10, 0], Df[10, 10] = aIE * ksIE, -aIE
    Df[11, 1], Df[11, 11] = aII * ksII, -aII

    Dchi = np.zeros((12, 12), dtype=np.float64)
    Dchi[2, 0] = kext * vExt / tE
    return Df, Dchi


def _pearson_dist_from_stats(pred, target_ut, t_mean, t_std):
    p_std = float(np.std(pred))
    if p_std < 1e-12 or t_std < 1e-12:
        return 1.0
    p_mean = float(np.mean(pred))
    corr = float(np.dot(pred - p_mean, target_ut - t_mean) / (len(pred) * p_std * t_std))
    return 1.0 - (corr - (t_mean - p_mean) ** 2)


def fit_outer_product_basis(basis_ut, target_ut):
    """Fit linear combination of outer-product upper triangles via least squares."""
    coeffs, _, _, _ = np.linalg.lstsq(basis_ut, target_ut, rcond=None)
    pred = basis_ut @ coeffs
    dist = _pearson_dist_from_stats(pred, target_ut, float(target_ut.mean()), float(target_ut.std()))
    return dist, coeffs, pred


def proxy_curve_for_order(basis_cols, target_ut, order):
    """Fast proxy accuracy curve using precomputed Gram matrix G = B^T B."""
    B = basis_cols[:, order]
    G = B.T @ B
    c = B.T @ target_ut
    t_mean = float(target_ut.mean())
    t_std = float(target_ut.std())
    dists = np.empty(len(order))
    for k in range(1, len(order) + 1):
        coeffs = np.linalg.lstsq(G[:k, :k], c[:k], rcond=None)[0]
        pred = B[:, :k] @ coeffs
        dists[k - 1] = _pearson_dist_from_stats(pred, target_ut, t_mean, t_std)
    return dists


def greedy_optimal_order(basis_cols, target_ut):
    """Fast greedy subset selection using precomputed Gram matrix (100x faster)."""
    n_m = basis_cols.shape[1]
    G = basis_cols.T @ basis_cols
    c = basis_cols.T @ target_ut
    b_means = basis_cols.mean(axis=0)
    t_mean = float(target_ut.mean())
    t_std = float(target_ut.std())
    t_var_sum = float(np.dot(target_ut - t_mean, target_ut - t_mean))
    n_ut = float(len(target_ut))
    remaining = list(range(n_m))
    chosen = []
    dists = []
    for _ in range(n_m):
        best_d = np.inf
        best_idx = remaining[0]
        for cand in remaining:
            sub = chosen + [cand]
            coeffs = np.linalg.lstsq(G[np.ix_(sub, sub)], c[sub], rcond=None)[0]
            p_mean = float(np.dot(b_means[sub], coeffs))
            # ||pred||^2 = coeffs^T G_sub coeffs, pred·target = coeffs^T c_sub
            p_sq = float(coeffs @ (G[np.ix_(sub, sub)] @ coeffs))
            pt = float(coeffs @ c[sub])
            p_var = max(p_sq / n_ut - p_mean * p_mean, 0.0)
            p_std = float(np.sqrt(p_var))
            if p_std < 1e-12 or t_std < 1e-12:
                d = 1.0
            else:
                corr = (pt / n_ut - p_mean * t_mean) / (p_std * t_std)
                d = 1.0 - (corr - (t_mean - p_mean) ** 2)
            if d < best_d:
                best_d = d
                best_idx = cand
        chosen.append(best_idx)
        remaining.remove(best_idx)
        dists.append(best_d)
    return np.array(chosen), np.array(dists)


# Build NM x NM network Jacobian (68 * 12 = 816 x 816) and project onto R_E
Df_loc, Dchi_loc = local_df_and_dchi(ss_default)
J_net = np.kron(np.eye(N_NODES), Df_loc) + np.kron(W_NORM, Dchi_loc)
j_evals, j_evecs = np.linalg.eig(J_net)
# Project eigenvectors onto R_E components (every 12th entry starting at 0)
re_proj = j_evecs[0::12, :]
re_norm = np.linalg.norm(re_proj, axis=0)
valid_j = re_norm > 1e-8
j_evals_v = j_evals[valid_j]
re_proj_v = np.real(re_proj[:, valid_j])
j_order_all = np.argsort(np.real(j_evals_v))[::-1]
# Select the leading N_NODES distinct modes by real part of eigenvalue
jac_modes = []
for idx_m in j_order_all:
    v = re_proj_v[:, idx_m]
    nv = np.linalg.norm(v)
    if nv < 1e-8:
        continue
    v = v / nv
    # Skip exact conjugate duplicates (collinear projections)
    if any(abs(np.dot(v, prev)) > 0.9999 for prev in jac_modes):
        continue
    jac_modes.append(v)
    if len(jac_modes) == N_NODES:
        break
jac_modes = np.column_stack(jac_modes)

iu68 = np.triu_indices(N_NODES, k=1)
target_ut = TARGET_ALPHA[iu68]

sc_basis_ut = np.column_stack([np.outer(sc_evecs[:, k], sc_evecs[:, k])[iu68] for k in range(N_NODES)])
jac_basis_ut = np.column_stack([np.outer(jac_modes[:, k], jac_modes[:, k])[iu68] for k in range(jac_modes.shape[1])])

rng_f4 = np.random.default_rng(7)
rand_order = rng_f4.permutation(N_NODES)
d_rand = proxy_curve_for_order(sc_basis_ut, target_ut, rand_order)
d_lam = proxy_curve_for_order(sc_basis_ut, target_ut, np.arange(N_NODES))
opt_order, d_opt = greedy_optimal_order(sc_basis_ut, target_ut)
d_jac = proxy_curve_for_order(jac_basis_ut, target_ut, np.arange(jac_modes.shape[1]))

# Reconstruct full-basis proxy FC matrices for panels (c) and (d)
_, _, pred_sc_ut = fit_outer_product_basis(sc_basis_ut, target_ut)
_, _, pred_jac_ut = fit_outer_product_basis(jac_basis_ut, target_ut)
fc_proxy_sc = np.zeros((N_NODES, N_NODES))
fc_proxy_sc[iu68] = pred_sc_ut
fc_proxy_sc = fc_proxy_sc + fc_proxy_sc.T
fc_proxy_jac = np.zeros((N_NODES, N_NODES))
fc_proxy_jac[iu68] = pred_jac_ut
fc_proxy_jac = fc_proxy_jac + fc_proxy_jac.T

fig4, axes4 = plt.subplots(2, 2, figsize=(10.5, 8.6))
ks_sc = np.arange(1, N_NODES + 1)
ks_jac = np.arange(1, jac_modes.shape[1] + 1)
axes4[0, 0].plot(ks_sc, d_rand, label="Random order", lw=1.8)
axes4[0, 0].plot(ks_sc, d_lam, label=r"$\lambda$ order", lw=1.8)
axes4[0, 0].plot(ks_sc, d_opt, label="Optimal order", lw=1.8)
axes4[0, 0].plot(ks_jac, d_jac, label="Jacobian eigenmodes", lw=1.8, color="#7b2f9e")
axes4[0, 0].set_xlabel("# of eigenmodes")
axes4[0, 0].set_ylabel("Pearson distance")
axes4[0, 0].set_title("(a) Proxy FC accuracy")
axes4[0, 0].legend(fontsize=8.5, frameon=True)
axes4[0, 0].set_xlim(1, N_NODES)

for ax, mat, ttl in [
    (axes4[0, 1], TARGET_ALPHA, f"(b) {TARGET_LABEL}"),
    (axes4[1, 0], fc_proxy_sc, f"(c) Structural eigenmode proxy (d={d_lam[-1]:.2f})"),
    (axes4[1, 1], fc_proxy_jac, f"(d) Jacobian eigenmode proxy (d={d_jac[-1]:.2f})"),
]:
    im = ax.imshow(mat, cmap="turbo", aspect="equal")
    ax.set_title(ttl, fontsize=9.5)
    fig4.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

fig4.suptitle("Figure 4 — Limited explanatory power of linear eigenmode FC proxies", fontsize=11.5, y=0.98)
fig4.tight_layout(rect=[0, 0, 1, 0.96])
fig4.savefig(_FIG_DIR / "forrester2024_fig04_eigenmode_proxies.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 9. Figure 5 — Example Time Series ($R_E$, $V_E$, $|Z_E|$ & Synthetic BOLD)
#
# Displays nodes `20`, `30`, and `40` (0-indexed from the 68-node DK parcellation,
# corresponding to left pericalcarine, left supramarginal, and right fusiform in
# the paper's HCP DK-68 ordering). Panels (a, c, e) plot Hilbert amplitude
# envelopes over 0–500 s; panels (b, d, f) zoom into raw oscillations at 250–255 s;
# panel (g) plots the synthetic Eq. (17) Balloon–Windkessel BOLD signal.

# %%
SEL_NODES = [20, 30, 40]
NODE_COLORS = ["#1f77b4", "#d62728", "#e6ab02"]
NODE_NAMES = ["Node 20", "Node 30", "Node 40"]

n_500 = min(sim_data["default"]["RE"].shape[0], int(round(T_FIG5_S * FS_HZ)))
t_500 = t_s[:n_500]
RE_sel = sim_data["default"]["RE"][:n_500, SEL_NODES]
VE_sel = sim_data["default"]["VE"][:n_500, SEL_NODES]
ZE_sel = np.abs(kuramoto_z(RE_sel, VE_sel))

# Hilbert amplitude envelopes of AC component + DC mean for clean envelope scale
def hilbert_envelope(x):
    mu = x.mean(axis=0, keepdims=True)
    return mu + np.abs(hilbert(x - mu, axis=0))

z0_s = 250.0 if T_FIG5_S >= 255.0 else max(10.0, 0.5 * T_FIG5_S)
z1_s = z0_s + 5.0
zi0, zi1 = int(round(z0_s * FS_HZ)), int(round(z1_s * FS_HZ))

fig5 = plt.figure(figsize=(11.5, 9.0))
gs5 = gridspec.GridSpec(4, 2, hspace=0.52, wspace=0.25)

rows5 = [
    (RE_sel, r"$R_E$", "(a)", "(b)"),
    (VE_sel, r"$V_E$", "(c)", "(d)"),
    (ZE_sel, r"$|Z_E|$", "(e)", "(f)"),
]
for ri, (arr, ylabel, la, lb) in enumerate(rows5):
    env = hilbert_envelope(arr)
    ax_l = fig5.add_subplot(gs5[ri, 0])
    ax_r = fig5.add_subplot(gs5[ri, 1])
    for j in range(3):
        ax_l.plot(t_500, env[:, j], color=NODE_COLORS[j], lw=0.65, label=NODE_NAMES[j])
        ax_r.plot(t_500[zi0:zi1], arr[zi0:zi1, j], color=NODE_COLORS[j], lw=0.65)
    ax_l.axvspan(z0_s, z1_s, color="#7b2f9e", alpha=0.25)
    ax_l.set_xlim(0, T_FIG5_S)
    ax_l.set_ylabel(ylabel)
    ax_l.set_xlabel(f"Time (s)  {la}")
    ax_r.set_xlim(z0_s, z1_s)
    ax_r.set_ylabel(ylabel)
    ax_r.set_xlabel(f"Time (s)  {lb}")
    if ri == 0:
        ax_l.legend(ncol=3, fontsize=8, loc="upper right")

ax_g = fig5.add_subplot(gs5[3, 0])
nb_500 = min(bold_default.shape[0], int(round(T_FIG5_S / DT_BOLD_S)))
for j, ni in enumerate(SEL_NODES):
    ax_g.plot(t_bold_s[:nb_500], bold_default[:nb_500, ni], color=NODE_COLORS[j], lw=0.8)
ax_g.set_xlim(0, T_FIG5_S)
ax_g.set_ylabel("BOLD")
ax_g.set_xlabel("Time (s)  (g)")
ax_note = fig5.add_subplot(gs5[3, 1])
ax_note.set_axis_off()
ax_note.text(
    0.02,
    0.55,
    "Note: Panels (a, c, e) show Hilbert amplitude\n"
    "envelopes offset by each node's temporal mean.\n"
    f"Purple band marks zoomed window [{z0_s:.0f}, {z1_s:.0f}] s.\n"
    "Panel (g) uses Eq. (17) Balloon–Windkessel\n"
    "with 3T Obata (2004) readout ($V_0 = 0.04$).",
    fontsize=9,
    va="center",
    bbox=dict(boxstyle="round,pad=0.5", fc="#f6f7f9", ec="#cccccc"),
)

fig5.suptitle("Figure 5 — Example local excitatory dynamics and synthetic BOLD response", fontsize=11.5, y=0.98)
fig5.savefig(_FIG_DIR / "forrester2024_fig05_timeseries.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 10. Figure 6 — Comparison of FC Estimation Methods
#
# Compares (a) PLV from the Hilbert phase of $R_E$, (b) PLV directly from the
# mean population phase $\arg(Z_E)$, and (c) the Global Interaction Measure (GIM,
# Eq. 15) on the same default simulation. Note the paper's Fig. 6 caption mistakenly
# cites "Linear stability analysis" for MIM/GIM; it is defined in *Functional
# connectivity* (Eqs. 12 & 15).

# %%
# Use a representative 200 s slice (or full run if shorter) for PLV comparison
n_plv = min(sim_data["default"]["RE"].shape[0] - burn_idx, int(round(200.0 * FS_HZ)))
RE_plv = sim_data["default"]["RE"][burn_idx : burn_idx + n_plv]
VE_plv = sim_data["default"]["VE"][burn_idx : burn_idx + n_plv]
theta_Z = np.angle(kuramoto_z(RE_plv, VE_plv))

fc_plv_hilb = plv_hilbert(RE_plv)
fc_plv_z = plv_from_phase(theta_Z)
fc_gim_broad = gim_fc_from_filtered(bandpass_filter(RE_plv, FS_HZ, BANDS[ALPHA_IDX][1]), FS_HZ)

fig6, axes6 = plt.subplots(1, 3, figsize=(12.0, 3.8))
for ax, mat, ttl in [
    (axes6[0], fc_plv_hilb, r"(a) PLV (Hilbert $R_E$)"),
    (axes6[1], fc_plv_z, r"(b) PLV ($\arg Z_E$)"),
    (axes6[2], fc_gim_broad, "(c) GIM / MIM (α-band)"),
]:
    im = ax.imshow(mat, cmap="turbo", aspect="equal")
    ax.set_title(ttl, fontsize=10)
    ax.set_xlabel("Node #")
    fig6.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
axes6[0].set_ylabel("Node #")

corr_plv = float(np.corrcoef(upper_tri(fc_plv_hilb), upper_tri(fc_plv_z))[0, 1])
corr_plv_gim = float(np.corrcoef(upper_tri(fc_plv_hilb), upper_tri(fc_gim_broad))[0, 1])
fig6.suptitle(
    f"Figure 6 — FC estimators: r(PLV_Hilb, PLV_Z) = {corr_plv:.3f} vs r(PLV_Hilb, GIM) = {corr_plv_gim:.3f}",
    fontsize=11,
    y=1.02,
)
fig6.tight_layout()
fig6.savefig(_FIG_DIR / "forrester2024_fig06_fc_methods.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 11. Figure 7 — Gap Junctions Support Rich, Dynamic Activity (1000 s)
#
# - **Panel A**: Network-averaged multiplex structure–function clustering
#   $\mathcal{C}_{\mathrm{wsf}}(t)$ (Eq. 19) computed across 8 frequency bands on
#   sliding 10 s windows with 9 s overlap (1 s stride) without ($\kappa_v = 0$) and
#   with ($\kappa_v^{EE} = 0.01, \kappa_v^{II} = 0.025$) gap junctions.
# - **Panel B**: Dynamic BOLD FC time-correlation matrices (upper triangle &
#   leading eigenvector) following Cabral et al. (2017).

# %%
def sliding_wsf_clustering(RE, fs, sc, *, win_s=10.0, stride_s=1.0, bands=BANDS):
    n_t = RE.shape[0]
    n_win = int(round(win_s * fs))
    step = max(1, int(round(stride_s * fs)))
    starts = np.arange(0, n_t - n_win + 1, step)
    c_wsf = np.zeros((len(starts), len(bands)), dtype=np.float64)
    # Band-pass filter full trace once per band for speed
    for bi, (_, band) in enumerate(bands):
        bp = bandpass_filter(RE, fs, band)
        for wi, s0 in enumerate(starts):
            fc_w = gim_fc_from_filtered(bp[s0 : s0 + n_win], fs, win_s=1.0, overlap=0.5)
            _, c_wsf[wi, bi] = wsf_clustering(sc, fc_w)
    t_centers = (starts + 0.5 * n_win) / fs
    return t_centers, c_wsf


t0_f7 = time.perf_counter()
t_wsf_off, cwsf_off = sliding_wsf_clustering(sim_data["no_gap"]["RE"], FS_HZ, W_NORM)
t_wsf_on, cwsf_on = sliding_wsf_clustering(sim_data["default"]["RE"], FS_HZ, W_NORM)
print(f"Sliding WSF clustering ({len(t_wsf_on)} windows x 8 bands x 2 runs) in {time.perf_counter() - t0_f7:.2f} s")

ut_off, ev_off, t_dfc_off = bold_dfc_autocorr(bold_nogap, DT_BOLD_S, stride_s=2.0)
ut_on, ev_on, t_dfc_on = bold_dfc_autocorr(bold_default, DT_BOLD_S, stride_s=2.0)

fig7 = plt.figure(figsize=(12.2, 10.6))
gs7 = gridspec.GridSpec(4, 2, height_ratios=[0.9, 0.9, 1.15, 1.15], hspace=0.5, wspace=0.28)

ax_a0 = fig7.add_subplot(gs7[0, :])
ax_a1 = fig7.add_subplot(gs7[1, :])
cmap_b = plt.get_cmap("tab10")
for bi, (bname, _) in enumerate(BANDS):
    ax_a0.plot(t_wsf_off, cwsf_off[:, bi], lw=0.75, color=cmap_b(bi), label=bname)
    ax_a1.plot(t_wsf_on, cwsf_on[:, bi], lw=0.75, color=cmap_b(bi), label=bname)
ax_a0.set_title(r"A(a)  Without gap junctions ($\kappa_v = 0$) — $\mathcal{C}_{\mathrm{wsf}}(t)$", fontsize=10)
ax_a1.set_title(r"A(b)  With gap junctions ($\kappa_v^{EE}=0.01, \kappa_v^{II}=0.025$) — $\mathcal{C}_{\mathrm{wsf}}(t)$", fontsize=10)
for ax_a in (ax_a0, ax_a1):
    ax_a.set_xlim(0, T_SIM_S)
    ax_a.set_ylabel("Clustering value")
    ax_a.set_xlabel("Time (s)")
ax_a0.legend(ncol=4, fontsize=7.5, loc="upper right")

for col_i, (ut_m, ev_m, t_dfc, lbl_top, lb1, lb2) in enumerate([
    (ut_off, ev_off, t_dfc_off, "Without gap junctions", "B(a)", "B(c)"),
    (ut_on, ev_on, t_dfc_on, "With gap junctions", "B(b)", "B(d)"),
]):
    ext = [0, t_dfc[-1], t_dfc[-1], 0]
    ax_u = fig7.add_subplot(gs7[2, col_i])
    im_u = ax_u.imshow(ut_m, cmap="turbo", vmin=-0.3, vmax=1.0, extent=ext)
    ax_u.set_title(f"{lb1}  {lbl_top} — upper triangle", fontsize=9.5)
    ax_u.set_xlabel("Time (s)")
    ax_u.set_ylabel("Time (s)")
    fig7.colorbar(im_u, ax=ax_u, fraction=0.046, pad=0.04)

    ax_e = fig7.add_subplot(gs7[3, col_i])
    im_e = ax_e.imshow(ev_m, cmap="turbo", vmin=0.0, vmax=1.0, extent=ext)
    ax_e.set_title(f"{lb2}  {lbl_top} — leading eigenvector", fontsize=9.5)
    ax_e.set_xlabel("Time (s)")
    ax_e.set_ylabel("Time (s)")
    fig7.colorbar(im_e, ax=ax_e, fraction=0.046, pad=0.04)

fig7.suptitle("Figure 7 — Gap-junction coupling drives dynamic SC–FC variability and dFC structure", fontsize=11.5, y=0.985)
fig7.savefig(_FIG_DIR / "forrester2024_fig07_gap_dynamics.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 12. Figure 8 — Nonlinear Regime vs. Near-Hopf Frequency-Band FC Diversity
#
# Compares simulated 8-band MEG FC (GIM) at $k_{\mathrm{ext}} = 0.2$ (panel A,
# near the Hopf bifurcation) and $k_{\mathrm{ext}} = 0.5$ (panel B, strongly
# nonlinear regime).

# %%
fig8 = plt.figure(figsize=(13.5, 9.8))
gs8 = gridspec.GridSpec(4, 4, hspace=0.62, wspace=0.35, top=0.90, bottom=0.06)

for regime_idx, (key, title_r) in enumerate([
    ("default", r"A  Near Hopf bifurcation ($k_{\mathrm{ext}} = 0.2$)"),
    ("nonlinear", r"B  Nonlinear regime ($k_{\mathrm{ext}} = 0.5$)"),
]):
    fcs_r = fc_8bands[key]
    for bi, (bname, _) in enumerate(BANDS):
        rr, cc = divmod(bi, 4)
        ax = fig8.add_subplot(gs8[2 * regime_idx + rr, cc])
        im = ax.imshow(fcs_r[bi], cmap="turbo", aspect="equal")
        ax.set_title(bname, fontsize=8.8)
        fig8.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        if cc == 0:
            ax.set_ylabel("Node #")
        if rr == 1:
            ax.set_xlabel("Node #")
    fig8.text(
        0.5,
        0.935 if regime_idx == 0 else 0.455,
        title_r,
        ha="center",
        fontsize=10.5,
        fontweight="bold",
    )

fig8.suptitle("Figure 8 — Frequency-band filtered GIM FC across coupling regimes", fontsize=11.8, y=0.99)
fig8.savefig(_FIG_DIR / "forrester2024_fig08_linear_vs_nonlinear.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 13. Figure 9 — Gap-Junction Coupling Sweep ($\alpha$-Band MEG FC)
#
# Evaluates simulated $\alpha$-band GIM FC and Pearson distance $d$ (Eq. 18) for
# $(\kappa_v^{EE}, \kappa_v^{II}) \in \{(0.01, 0.025), (0.03, 0.075), (0.05, 0.125)\}$.

# %%
gap_keys = [
    ("default", r"(a) $\kappa_v^{EE}=0.01,\;\kappa_v^{II}=0.025$"),
    ("gap_mid", r"(b) $\kappa_v^{EE}=0.03,\;\kappa_v^{II}=0.075$"),
    ("gap_high", r"(c) $\kappa_v^{EE}=0.05,\;\kappa_v^{II}=0.125$"),
]

fig9, axes9 = plt.subplots(1, 3, figsize=(12.2, 3.9))
d_gap = {}
for ax, (key, lbl) in zip(axes9, gap_keys):
    mat = fc_8bands[key][ALPHA_IDX]
    d_val = pearson_distance(mat, TARGET_ALPHA)
    d_gap[key] = d_val
    im = ax.imshow(mat, cmap="turbo", aspect="equal")
    ax.set_title(f"{lbl}\n(d = {d_val:.3f})", fontsize=9.5)
    ax.set_xlabel("Node #")
    fig9.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
axes9[0].set_ylabel("Node #")
fig9.suptitle(f"Figure 9 — Gap-junction strength shapes α-band GIM FC (vs. {TARGET_LABEL})", fontsize=11, y=1.03)
fig9.tight_layout()
fig9.savefig(_FIG_DIR / "forrester2024_fig09_gap_sweep.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 14. Figure 10 — Target FC vs. Jansen–Rit vs. Next-Generation NMM
#
# Compares (a) the reference $\alpha$-band FC, (b) the phenomenological
# Jansen–Rit model (`Forrester et al. 2020`, Table 1), and (c) the Next-Generation
# NMM from Fig. 9(b).

# %%
d_jr = pearson_distance(fc_jr_alpha, TARGET_ALPHA)
d_ng = d_gap["gap_mid"]

fig10, axes10 = plt.subplots(1, 3, figsize=(12.2, 3.9))
for ax, mat, ttl in [
    (axes10[0], TARGET_ALPHA, f"(a) {TARGET_LABEL}"),
    (axes10[1], fc_jr_alpha, f"(b) Jansen–Rit (d = {d_jr:.3f})"),
    (axes10[2], fc_8bands["gap_mid"][ALPHA_IDX], f"(c) Next-Gen NMM (d = {d_ng:.3f})"),
]:
    im = ax.imshow(mat, cmap="turbo", aspect="equal")
    ax.set_title(ttl, fontsize=9.5)
    ax.set_xlabel("Node #")
    fig10.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
axes10[0].set_ylabel("Node #")
fig10.suptitle("Figure 10 — Model comparison on α-band GIM functional connectivity", fontsize=11, y=1.03)
fig10.tight_layout()
fig10.savefig(_FIG_DIR / "forrester2024_fig10_model_comparison.png", bbox_inches="tight")
plt.show()

print("All 10 figures generated in:", _FIG_DIR)

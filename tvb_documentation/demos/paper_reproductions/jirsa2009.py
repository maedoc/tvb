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
"""Jirsa (2009) neural field ExprVm model, dual-channel mosaic builders, and figures.

Reference:
    Jirsa, V. K. (2009). Neural field dynamics with local and global connectivity
    and time delay. Philosophical Transactions of the Royal Society A, 367(1891),
    1131-1143. https://doi.org/10.1098/rsta.2008.0260
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
from matplotlib.gridspec import GridSpec
from scipy import signal

from tvb.analyzers.spectral import compute_welch_psd
from tvb.basic.neotraits.api import Final, List as TraitList, NArray, Range
from tvb.simulator import integrators, models, monitors
from tvb.simulator.mosaic import NetworkSet, Simulator, Subnetwork, intra
from tvb.simulator.mosaic.coupling import Linear


class JirsaNeuralFieldExpr(models.Model):
    """1D continuous neural field with local homogeneous and global delayed coupling.

    Implements Jirsa (2009) Eqs. (2.1), (2.12), (2.19), and (3.1) as a compiled
    C++ ``ExprVm`` model with dual-channel ``mosaic`` coupling:

    - Channel ``0`` (``c_hom``): local translationally invariant connectivity
      (``W_hom`` exponential kernel or nearest-neighbor diffusive flux
      ``d_lat * (psi_{i-1} + psi_{i+1})``).
    - Channel ``1`` (``c_het``): global two-point heterogeneous delayed pathway
      ``sum_j mu_{ij} psi_j(t - |x_i - x_j| / v)``.

    Setting ``use_tanh = 0.0`` (default) recovers the exact linearized dynamics
    of Eqs. (2.19) and (3.1); setting ``use_tanh > 0`` adds a stabilizing cubic
    term ``-use_tanh * psi^3`` to keep supercritical trajectories bounded.
    """

    eps = NArray(default=np.array([0.0035]), domain=Range(lo=1e-6, hi=100.0))
    d_lat = NArray(default=np.array([0.0]), domain=Range(lo=0.0, hi=1000.0))
    use_tanh = NArray(default=np.array([0.0]), domain=Range(lo=0.0, hi=10.0))

    state_variable_range = Final(default={"psi": np.array([-2.0, 2.0])})
    variables_of_interest = TraitList(of=str, default=("psi",), choices=("psi",))
    state_variables = ("psi",)
    _nvar = 1
    cvar = np.array([0, 0], dtype=np.int32)
    coupling_terms = ("c_hom", "c_het")
    parameter_names = ("eps", "d_lat", "use_tanh")

    state_variable_dfuns = Final(
        default={"psi": "-(eps + 2.0 * d_lat) * psi + c_hom + c_het - use_tanh * psi * psi * psi"}
    )

    def dfun(self, state_variables, coupling, local_coupling=0.0):
        """NumPy reference RHS matching ``state_variable_dfuns``."""
        psi = state_variables[0]
        c_hom, c_het = coupling[0], coupling[1]
        dpsi = -(self.eps + 2.0 * self.d_lat) * psi + c_hom + c_het - self.use_tanh * (psi ** 3)
        return np.array([dpsi])


def build_exponential_hom_weights(n_nodes: int, sigma_space: float, dx: float = 1.0) -> np.ndarray:
    """Build row-normalized periodic exponential kernel (Jirsa 2009, Eq. 2.9)."""
    xs = np.arange(n_nodes, dtype=np.float64) * dx
    ring_len = n_nodes * dx
    dist = np.minimum(np.abs(xs[:, None] - xs[None, :]), ring_len - np.abs(xs[:, None] - xs[None, :]))
    kern = np.exp(-dist / sigma_space) / (2.0 * sigma_space)
    np.fill_diagonal(kern, 0.0)
    kern /= kern.sum(axis=1, keepdims=True)
    return kern


def build_diffusive_hom_weights(n_nodes: int, d_lat: float) -> np.ndarray:
    """Build periodic nearest-neighbor diffusive off-diagonal weights (Eq. 2.12)."""
    w_hom = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    idx = np.arange(n_nodes)
    w_hom[idx, (idx - 1) % n_nodes] = d_lat
    w_hom[idx, (idx + 1) % n_nodes] = d_lat
    return w_hom


def _make_scheme(dt: float, sigma: float, seed: int):
    if sigma <= 0.0:
        return integrators.HeunDeterministic(dt=dt)
    return integrators.EulerStochastic(
        dt=dt,
        noise=integrators.noise.Additive(
            nsig=np.array([0.5 * (sigma ** 2)]),
            noise_seed=seed,
            random_stream=np.random.RandomState(seed),
        ),
    )


def build_two_oscillator_mosaic(
    mu_12: float,
    mu_21: float,
    tau_ms: float,
    eps: float = 0.1,
    dt: float = 0.01,
    sigma: float = 0.0,
    seed: int = 42,
    cubic_sat: float = 0.0,
    monitor=None,
) -> Tuple[NetworkSet, Subnetwork]:
    """Build 2-node delayed ``mosaic`` implementing Jirsa (2009) Eq. (3.1)."""
    model = JirsaNeuralFieldExpr(
        eps=np.array([eps]),
        d_lat=np.array([0.0]),
        use_tanh=np.array([cubic_sat]),
    )
    mon = monitor if monitor is not None else monitors.Raw()
    sn = Subnetwork(
        name="two_osc",
        model=model,
        scheme=_make_scheme(dt, sigma, seed),
        nnodes=2,
        monitors=[mon],
    )
    w_het = np.array([[0.0, mu_12], [mu_21, 0.0]], dtype=np.float64)
    l_het = np.array([[0.0, tau_ms], [tau_ms, 0.0]], dtype=np.float64)
    sn.projections = [
        intra(
            sn,
            "psi",
            1,
            weights=sp.csr_matrix(w_het),
            lengths=sp.csr_matrix(l_het),
            cv=1.0,
            coupling=Linear(a=1.0),
        )
    ]
    return NetworkSet(subnets=[sn]).configure(), sn


def build_neural_field_1d_mosaic(
    n_nodes: int = 24,
    eps: float = 0.0035,
    d_lat: float = 0.0035,
    mu_12: float = 0.0,
    mu_21: float = 0.0,
    tau_het_ms: float = 11.8,
    x1_idx: int = 6,
    x2_idx: int = 18,
    hom_delay_ms: float = 0.2,
    dt: float = 0.1,
    sigma: float = 0.09,
    seed: int = 42,
    monitor=None,
) -> Tuple[NetworkSet, Subnetwork]:
    """Build 1D ring ``mosaic`` neural field with local diffusion and two-point delay."""
    model = JirsaNeuralFieldExpr(eps=np.array([eps]), d_lat=np.array([d_lat]))
    mon = monitor if monitor is not None else monitors.Raw()
    sn = Subnetwork(
        name="field_1d",
        model=model,
        scheme=_make_scheme(dt, sigma, seed),
        nnodes=n_nodes,
        monitors=[mon],
    )
    projs = []
    if d_lat > 0.0:
        w_hom = build_diffusive_hom_weights(n_nodes, d_lat)
        l_hom = np.where(w_hom > 0.0, hom_delay_ms, 0.0)
        projs.append(
            intra(
                sn,
                "psi",
                0,
                weights=sp.csr_matrix(w_hom),
                lengths=sp.csr_matrix(l_hom),
                cv=1.0,
                coupling=Linear(a=1.0),
            )
        )
    if mu_12 != 0.0 or mu_21 != 0.0:
        w_het = np.zeros((n_nodes, n_nodes), dtype=np.float64)
        l_het = np.zeros((n_nodes, n_nodes), dtype=np.float64)
        w_het[x1_idx, x2_idx] = mu_12
        w_het[x2_idx, x1_idx] = mu_21
        l_het[x1_idx, x2_idx] = tau_het_ms
        l_het[x2_idx, x1_idx] = tau_het_ms
        projs.append(
            intra(
                sn,
                "psi",
                1,
                weights=sp.csr_matrix(w_het),
                lengths=sp.csr_matrix(l_het),
                cv=1.0,
                coupling=Linear(a=1.0),
            )
        )
    sn.projections = projs
    return NetworkSet(subnets=[sn]).configure(), sn


def _run_mosaic_cpp(
    nets: NetworkSet,
    sn: Subnetwork,
    sim_len_ms: float,
    ic: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, str]:
    sim = Simulator(nets=nets, simulation_length=sim_len_ms)
    sim.configure()
    if sim.backend != "cpp":
        raise RuntimeError(f"Expected C++ backend, got {sim.backend!r}")
    if ic is not None:
        sim.run(initial_conditions=[ic])
    else:
        sim.run()
    t, y = sn.recorded[0]
    return t, y, sim.backend


# ---------------------------------------------------------------------------
# Figure 1: 1D continuous neural field schematic & Green's function limit
# ---------------------------------------------------------------------------

def _draw_field_schematic(ax: plt.Axes) -> None:
    ax.set_xlim(-0.5, 11.5)
    ax.set_ylim(-1.9, 2.2)
    ax.axis("off")

    xs_left = np.array([0.4, 0.9, 1.4, 2.1, 2.8, 3.5])
    xs_right = np.array([7.5, 8.2, 8.9, 9.6, 10.1, 10.6])
    mid_dots = np.array([4.3, 5.5, 6.7])
    ax.scatter(xs_left, np.zeros_like(xs_left), s=[18, 22, 26, 36, 48, 70], color="#1f2937", zorder=3)
    ax.scatter(xs_right, np.zeros_like(xs_right), s=[70, 48, 36, 26, 22, 18], color="#1f2937", zorder=3)
    ax.scatter(mid_dots, np.zeros_like(mid_dots), s=14, color="#6b7280", zorder=3)

    # Highlight x1 and x2 sites
    ax.scatter([3.5, 7.5], [0.0, 0.0], s=110, facecolors="none", edgecolors="#2563eb", lw=1.8, zorder=4)
    ax.text(3.5, 0.30, r"$x_1$", ha="center", va="bottom", fontsize=12, fontweight="bold")
    ax.text(7.5, 0.30, r"$x_2$", ha="center", va="bottom", fontsize=12, fontweight="bold")

    # Axis line and ψ(x, t) label
    ax.annotate("", xy=(11.1, 0.65), xytext=(8.8, 0.65), arrowprops=dict(arrowstyle="->", lw=1.6, color="black"))
    ax.text(10.0, 0.78, r"$x$", ha="center", va="bottom", fontsize=11)
    ax.text(10.2, -0.35, r"$\psi(x, t)$", ha="center", va="top", fontsize=12)

    # Upper directed arc f_12: x_2 -> x_1 (matches w_het[0, 1] = mu_12, Eq. 2.14 / 3.1)
    upper = mpatches.FancyArrowPatch(
        (7.5, 0.20), (3.5, 0.20),
        connectionstyle="arc3,rad=0.40",
        arrowstyle="-|>,head_length=8,head_width=5",
        lw=2.0, color="#1d4ed8", zorder=2,
    )
    ax.add_patch(upper)
    ax.text(5.5, 1.32, r"$f_{12}(x, X) = \mu_{12}\,\delta(x - x_1)\delta(X - x_2)$",
            ha="center", va="bottom", fontsize=10.5, color="#1e3a8a")

    # Lower directed arc f_21: x_1 -> x_2 (matches w_het[1, 0] = mu_21, Eq. 2.14 / 3.1)
    lower = mpatches.FancyArrowPatch(
        (3.5, -0.20), (7.5, -0.20),
        connectionstyle="arc3,rad=0.40",
        arrowstyle="-|>,head_length=8,head_width=5",
        lw=2.0, color="#b91c1c", zorder=2,
    )
    ax.add_patch(lower)
    ax.text(5.5, -1.32, r"$f_{21}(x, X) = \mu_{21}\,\delta(x - x_2)\delta(X - x_1)$",
            ha="center", va="top", fontsize=10.5, color="#7f1d1d")

    ax.text(5.5, -0.35, r"$d = |x_2 - x_1|, \quad \tau = d / v$",
            ha="center", va="top", fontsize=9.2, color="#374151")
    ax.set_title("A. 1D Neural Field with Two-Point Heterogeneous Delay (Fig. 1)", fontsize=11, pad=8)


def plot_fig1_architecture_and_greens() -> plt.Figure:
    """Plot Jirsa (2009) Fig. 1 schematic alongside Green's function diffusive limit."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.3), gridspec_kw={"width_ratios": [1.15, 1.0]})
    _draw_field_schematic(ax1)

    sigma = 0.35
    k = np.linspace(0.0, 2.2, 300)
    g_exact_0 = 1.0 / (1.0 + (sigma * k) ** 2)
    z = 1.0 + 1j * 1.0 * sigma * k
    g_exact_delay = np.real(z / (z ** 2 + (sigma * k) ** 2))
    g_diff = 1.0 - (sigma * k) ** 2

    ax2.plot(k, g_exact_0, lw=2.0, color="#111827", label=r"Exact $2\pi\tilde{G}(k, 0) = [1+(\sigma k)^2]^{-1}$")
    ax2.plot(k, g_exact_delay, lw=1.8, ls="-.", color="#2563eb", label=r"Exact $\mathrm{Re}[2\pi\tilde{G}(k, \omega)]$ ($\omega/c = 1.0\,k$)")
    ax2.plot(k, g_diff, lw=1.8, ls="--", color="#dc2626", label=r"Diffusive approx. $1 - \sigma^2 k^2$ ($\omega=0$, Eq. 2.11)")
    ax2.axhline(0.0, color="#9ca3af", lw=0.8)
    ax2.set_xlim(0.0, 2.2)
    ax2.set_ylim(0.2, 1.08)
    ax2.set_xlabel(r"Wavenumber $k$")
    ax2.set_ylabel(r"Normalized $2\pi\tilde{G}(k, \omega)$")
    ax2.set_title(r"B. Local Homogeneous Kernel & Diffusive Limit ($\sigma = 0.35$)", fontsize=11, pad=8)
    ax2.legend(fontsize=8.2, frameon=True, loc="lower left")
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Figure 2: 3D Critical Stability Surface + live C++ 2-node DDE verification
# ---------------------------------------------------------------------------

def critical_delay_surface(
    mu12: np.ndarray,
    mu21: np.ndarray,
    eps: float = 1.0,
    tau_cap: float = 6.0,
) -> np.ndarray:
    """Compute minimal critical delay ``tau_min(mu12, mu21)`` from Eq. (3.5).

    For ``mu12 * mu21 < -eps^2``, eigenvalues ``beta = +-i*b`` cross the
    imaginary axis at ``omega = sqrt(b^2 - eps^2)`` and
    ``tau_min = arctan(eps / omega) / omega``.
    """
    prod = mu12 * mu21
    tau = np.full_like(prod, np.nan, dtype=np.float64)
    su_mask = prod < -(eps ** 2)
    omega = np.sqrt(-prod[su_mask] - eps ** 2)
    tau_vals = np.arctan2(eps, omega) / omega
    tau[su_mask] = np.where(tau_vals <= tau_cap, tau_vals, np.nan)
    return tau


def run_fig2_stability_surface(eps_verify: float = 0.1) -> Dict[str, object]:
    """Compute exact Fig. 2 surface and run 4 live C++ 2-node DDE verifications."""
    grid = np.linspace(-5.0, 5.0, 141)
    m12, m21 = np.meshgrid(grid, grid)
    # Qubbaj & Jirsa (2007) / Jirsa (2009) Fig. 2 plots the rescaled unit eps=1.0
    # surface so S, U, and SU quadrants share the same visible [-5, 5]^2 frame.
    tau_surf = critical_delay_surface(m12, m21, eps=1.0, tau_cap=6.0)

    cases = [
        ("S: (0.08, -0.08), τ=5.0", 0.08, -0.08, 5.0, 40.0, "#16a34a"),
        ("U: (0.25, 0.25), τ=1.0", 0.25, 0.25, 1.0, 18.0, "#dc2626"),
        ("SU below: (0.5, -0.5), τ=0.25", 0.5, -0.5, 0.25, 45.0, "#2563eb"),
        ("SU above: (0.5, -0.5), τ=0.58", 0.5, -0.5, 0.58, 45.0, "#9333ea"),
    ]
    traces = {}
    backends = []
    for label, a12, a21, tau, t_end, color in cases:
        nets, sn = build_two_oscillator_mosaic(a12, a21, tau, eps=eps_verify, dt=0.01)
        ic = np.array([[[0.2], [0.0]]], dtype=np.float32)
        t, y, bname = _run_mosaic_cpp(nets, sn, t_end, ic=ic)
        backends.append(bname)
        traces[label] = {"t": t, "x1": y[:, 0, 0, 0], "x2": y[:, 0, 1, 0], "color": color}

    # Anti-diagonal critical delay curve for eps_verify = 0.1
    mu_scan = np.linspace(0.105, 1.2, 300)
    omega_scan = np.sqrt(mu_scan ** 2 - eps_verify ** 2)
    tau_crit_eps = np.arctan2(eps_verify, omega_scan) / omega_scan

    return {
        "m12": m12,
        "m21": m21,
        "tau_surf": tau_surf,
        "traces": traces,
        "backends": backends,
        "mu_scan": mu_scan,
        "tau_crit_eps": tau_crit_eps,
        "eps_verify": eps_verify,
    }


def _annotate_3d_box(ax, x: float, y: float, z: float, text: str) -> None:
    ax.text(
        x, y, z, text,
        ha="center", va="center", fontsize=10, fontweight="bold",
        color="#1f2937",
        bbox=dict(boxstyle="square,pad=0.22", facecolor="#9ca3af", edgecolor="white", alpha=0.88),
        zorder=10,
    )


def _plot_hyperbolic_su_wings(ax3d, eps: float = 1.0, tau_cap: float = 6.0, box_max: float = 5.0) -> None:
    """Plot smooth boundary-aligned SU wings and U base regions with zero sawtooth clipping."""
    from scipy import optimize

    def _tau_of_s(s_val: float) -> float:
        om = np.sqrt(s_val - eps ** 2)
        return float(np.arctan2(eps, om) / om)

    s_lo = optimize.brentq(lambda s: _tau_of_s(s) - tau_cap, eps ** 2 + 1e-6, eps ** 2 + 10.0)
    s_grid = np.linspace(s_lo, box_max ** 2, 55)
    t_param = np.linspace(0.0, 1.0, 40)
    s_mat = s_grid[:, None]
    m_lo = s_mat / box_max
    m12_su = m_lo + t_param[None, :] * (box_max - m_lo)
    m21_su = -s_mat / m12_su
    omega = np.sqrt(s_mat - eps ** 2)
    z_su = np.broadcast_to(np.arctan2(eps, omega) / omega, m12_su.shape)

    # Smooth U base regions (mu12 * mu21 > eps^2)
    s_u = np.linspace(eps ** 2, box_max ** 2, 35)[:, None]
    m_lo_u = s_u / box_max
    m12_u = m_lo_u + t_param[None, :] * (box_max - m_lo_u)
    m21_u = s_u / m12_u
    z_u = np.zeros_like(m12_u)

    for sgn in (1.0, -1.0):
        ax3d.plot_surface(
            sgn * m12_u, sgn * m21_u, z_u,
            color="#9ca3af", alpha=0.68, linewidth=0, antialiased=True,
        )
        ax3d.plot_surface(
            sgn * m12_su, sgn * m21_su, z_su,
            color="#d1d5db", edgecolor="#4b5563", linewidth=0.28,
            rstride=2, cstride=2, alpha=0.92,
        )


def plot_fig2_stability_surface(res: Dict[str, object]) -> plt.Figure:
    """Plot Jirsa (2009) Fig. 2 3D stability surface and live C++ DDE trajectories."""
    fig = plt.figure(figsize=(13.8, 6.2))
    gs = GridSpec(2, 2, width_ratios=[1.32, 1.0], height_ratios=[1.0, 1.08], hspace=0.40, wspace=0.26)

    ax3d = fig.add_subplot(gs[:, 0], projection="3d")
    _plot_hyperbolic_su_wings(ax3d, eps=1.0, tau_cap=6.0, box_max=5.0)
    ax3d.view_init(elev=24, azim=-135)
    ax3d.set_xlim(-5.0, 5.0)
    ax3d.set_ylim(-5.0, 5.0)
    ax3d.set_zlim(0.0, 6.0)
    ax3d.set_xlabel(r"$\mu_{12}$", labelpad=8, fontsize=11)
    ax3d.set_ylabel(r"$\mu_{21}$", labelpad=8, fontsize=11)
    ax3d.set_zlabel(r"$\tau$", labelpad=4, fontsize=11)
    ax3d.set_xticks([-5, 0, 5])
    ax3d.set_yticks([5, 0, -5])
    ax3d.set_zticks([0, 1, 2, 3, 4, 5, 6])

    _annotate_3d_box(ax3d, 3.0, -3.0, 1.35, "SU")
    _annotate_3d_box(ax3d, -3.0, 3.0, 1.35, "SU")
    _annotate_3d_box(ax3d, 3.2, 3.2, 0.15, "U")
    _annotate_3d_box(ax3d, -3.2, -3.2, 0.15, "U")
    ax3d.text(1.5, -0.35, 0.08, "S", fontsize=11, fontweight="bold", ha="center", color="#111827")
    ax3d.text(-1.5, 0.35, 0.08, "S", fontsize=11, fontweight="bold", ha="center", color="#111827")
    ax3d.set_title(r"A. Stability Surface $\tau_{\min}(\mu_{12}, \mu_{21})$ (Fig. 2, rescaled $\epsilon=1$)", fontsize=11, pad=6)

    # Top-right: anti-diagonal cross-section at eps = 0.1 with C++ test points
    ax_cs = fig.add_subplot(gs[0, 1])
    ax_cs.plot(res["mu_scan"], res["tau_crit_eps"], lw=2.0, color="#111827", label=r"$\tau_{\min}(\mu, -\mu)$ ($\epsilon=0.1$)")
    ax_cs.fill_between(res["mu_scan"], res["tau_crit_eps"], 2.0, color="#ede9fe", alpha=0.7, label="Unstable (above)")
    ax_cs.fill_between(res["mu_scan"], 0.0, res["tau_crit_eps"], color="#dbeafe", alpha=0.55, label="Stable (below)")
    ax_cs.scatter([0.5, 0.5], [0.25, 0.58], s=65, color=["#2563eb", "#9333ea"], zorder=5, edgecolor="white")
    ax_cs.annotate("below", (0.5, 0.25), xytext=(0.56, 0.16), fontsize=8.5, color="#1d4ed8")
    ax_cs.annotate("above", (0.5, 0.58), xytext=(0.56, 0.68), fontsize=8.5, color="#7e22ce")
    ax_cs.set_xlim(0.1, 1.1)
    ax_cs.set_ylim(0.0, 1.8)
    ax_cs.set_xlabel(r"Antisymmetric strength $\mu = \mu_{12} = -\mu_{21}$")
    ax_cs.set_ylabel(r"Critical delay $\tau$ (ms)")
    ax_cs.set_title(r"B. Cross-Section at $\epsilon = 0.1\ \mathrm{ms}^{-1}$ (Eq. 3.5)", fontsize=10.5)
    ax_cs.legend(fontsize=8, loc="upper right")
    ax_cs.grid(alpha=0.25)

    # Bottom-right: live TVB C++ trajectories with expanded ylim and legend clear of traces
    ax_tr = fig.add_subplot(gs[1, 1])
    for label, info in res["traces"].items():
        if label.startswith("U:"):
            abs_x = np.abs(info["x1"])
            hit = np.flatnonzero(abs_x >= 0.96)
            end = int(hit[0]) + 1 if hit.size else len(abs_x)
            t_u = info["t"][:end]
            x_u = np.clip(info["x1"][:end], -0.96, 0.96)
            ax_tr.plot(t_u, x_u, lw=1.6, ls="--", color=info["color"], label=label)
            ax_tr.annotate(
                "diverges",
                xy=(t_u[-1], x_u[-1]),
                xytext=(min(t_u[-1] + 2.5, 36.0), 0.78),
                fontsize=7.6, color=info["color"],
                arrowprops=dict(arrowstyle="->", color=info["color"], lw=0.9),
            )
        else:
            ax_tr.plot(info["t"], info["x1"], lw=1.4, color=info["color"], label=label)
    ax_tr.set_xlim(0.0, 45.0)
    ax_tr.set_ylim(-0.98, 0.98)
    ax_tr.set_xlabel("Time (ms)")
    ax_tr.set_ylabel(r"$x_1(t)$")
    ax_tr.set_title("C. Live TVB C++ 2-Node DDE Verification (Eq. 3.1)", fontsize=10.5)
    ax_tr.legend(fontsize=7.3, loc="upper center", bbox_to_anchor=(0.5, -0.26), ncol=2, frameon=False)
    ax_tr.grid(alpha=0.25)

    fig.subplots_adjust(left=0.02, right=0.97, top=0.92, bottom=0.17)
    return fig


# ---------------------------------------------------------------------------
# Figure 3: Dispersion relation omega^2(k) and instability intersection k_c
# ---------------------------------------------------------------------------

def plot_fig3_dispersion_relation(
    mu: float = 1.0,
    d_dist: float = 2.0 * np.pi,
    eps: float = 0.55,
    d_diff: float = 1.15,
) -> plt.Figure:
    """Plot Jirsa (2009) Fig. 3 dispersion relation and wavenumber threshold."""
    k = np.linspace(0.0, 1.4, 700)
    omega2 = (mu * np.cos(k * d_dist)) ** 2 - (d_diff * k ** 2 + eps) ** 2
    lhs = d_diff * k ** 2 + eps
    rhs_pos = mu * np.cos(k * d_dist)
    rhs_neg = -mu * np.cos(k * d_dist)

    fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(7.6, 6.2), sharex=True)

    pos_curve = np.where(omega2 >= 0.0, omega2, np.nan)
    neg_curve = np.where(omega2 < 0.0, omega2, np.nan)
    ax_a.plot(k, pos_curve, lw=2.0, color="#111827", label=r"Available ($\omega^2 \geq 0$)")
    ax_a.plot(k, neg_curve, lw=1.6, ls=":", color="#111827", label=r"Unavailable ($\omega^2 < 0$)")
    ax_a.axhline(0.0, color="#9ca3af", lw=0.7)
    ax_a.set_ylim(-4.0, 2.0)
    ax_a.set_yticks([-4, -2, 0, 2])
    ax_a.set_ylabel(r"$\omega^2$", fontsize=11)
    ax_a.set_title("(a)", loc="left", fontsize=11, fontstyle="italic", pad=4)
    ax_a.legend(fontsize=8.5, loc="lower left", frameon=False)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)

    ax_b.plot(k, lhs, lw=1.9, color="#111827", label=r"$Dk^2 + \epsilon$")
    ax_b.plot(k, rhs_pos, lw=1.6, ls="--", color="#111827", label=r"$\mu\cos(kd),\ \mu > 0$")
    ax_b.plot(k, rhs_neg, lw=1.6, ls=":", color="#111827", label=r"$\mu\cos(kd),\ \mu < 0$")
    ax_b.axhline(0.0, color="#9ca3af", lw=0.7)

    # Critical wavenumber k_c where lhs intersects rhs_neg on the rising lobe (k > 0.5)
    search = k >= 0.5
    diff_neg = np.abs(lhs[search] - rhs_neg[search])
    kc = float(k[search][np.argmin(diff_neg)])
    yc = float(d_diff * kc ** 2 + eps)
    ax_b.plot([kc, kc], [0.0, yc], lw=1.1, ls="--", color="#374151")
    ax_b.scatter([kc], [yc], s=32, color="#111827", zorder=5)
    ax_b.text(kc + 0.018, 0.14, r"$k_c$", fontsize=11, va="center")

    ax_b.set_xlim(0.0, 1.4)
    ax_b.set_ylim(-1.0, 2.0)
    ax_b.set_yticks([-1, 0, 1, 2])
    ax_b.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4])
    ax_b.set_xlabel(r"$k$", fontsize=11)
    ax_b.set_ylabel(r"Damping $Dk^2+\epsilon$ / $\mu\cos(kd)$", fontsize=10)
    ax_b.set_title("(b)", loc="left", fontsize=11, fontstyle="italic", pad=4)
    ax_b.legend(fontsize=8.3, loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=False, ncol=3)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    fig.suptitle("Fig. 3: Dispersion Relation & Spatial Mode Instability (Eqs. 3.12–3.14)", fontsize=11.5, y=0.98)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Figure 4: Global Field Power (GFP) spectra (1-1000 Hz) via live C++ mosaic
# ---------------------------------------------------------------------------

def _simulate_gfp(
    n_nodes: int,
    eps: float,
    d_lat: float,
    mu_12: float,
    mu_21: float,
    tau_het_ms: float,
    sigma: float = 0.115,
    dt: float = 0.1,
    sim_len_ms: float = 25000.0,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, str]:
    if n_nodes == 2 and d_lat == 0.0:
        nets, sn = build_two_oscillator_mosaic(
            mu_12=mu_12, mu_21=mu_21, tau_ms=tau_het_ms, eps=eps, dt=dt, sigma=sigma, seed=seed
        )
    else:
        nets, sn = build_neural_field_1d_mosaic(
            n_nodes=n_nodes, eps=eps, d_lat=d_lat, mu_12=mu_12, mu_21=mu_21,
            tau_het_ms=tau_het_ms, x1_idx=6, x2_idx=18, dt=dt, sigma=sigma, seed=seed,
        )
    _, y, bname = _run_mosaic_cpp(nets, sn, sim_len_ms)
    discard = int(5000.0 / dt)
    sig = y[discard:, 0, :, 0]
    fs = 1000.0 / dt
    f, pxx = compute_welch_psd(sig, fs=fs, nperseg=32768, axis=0)
    return f, pxx.mean(axis=1), bname


def run_fig4_power_spectra() -> Dict[str, object]:
    """Run live C++ stochastic ``mosaic`` simulations for Jirsa (2009) Fig. 4."""
    eps = 0.0035
    d_lat = 0.0035
    sigma = 0.09

    f_hom, gfp_hom, b_hom = _simulate_gfp(24, eps, d_lat, 0.0, 0.0, 0.0, sigma=sigma, seed=42)
    f_het, gfp_het, b_het = _simulate_gfp(2, eps, 0.0, 0.032, -0.032, 0.9, sigma=sigma, seed=43)
    f_mix, gfp_mix, b_mix = _simulate_gfp(24, eps, d_lat, 0.0315, -0.0315, 9.6, sigma=sigma, seed=44)

    # Section 4 Conclusions control: purely excitatory fibers (mu_12 = mu_21 > 0)
    # kept below the uniform k=0 stability threshold to illustrate weak oscillatory peaking.
    f_exc, gfp_exc, b_exc = _simulate_gfp(24, eps, d_lat, 0.0065, 0.0065, 48.0, sigma=sigma, seed=45)

    return {
        "hom": (f_hom, gfp_hom),
        "het": (f_het, gfp_het),
        "mix": (f_mix, gfp_mix),
        "exc": (f_exc, gfp_exc),
        "backends": [b_hom, b_het, b_mix, b_exc],
    }


def _plot_slope_minus_two(ax: plt.Axes, f_ref: np.ndarray, anchor: Tuple[float, float]) -> None:
    f0, p0 = anchor
    ax.loglog(f_ref, p0 * (f_ref / f0) ** (-2.0), ls=":", lw=1.4, color="#374151", label=r"Slope $-2$ ($1/f^2$)")


def plot_fig4_power_spectra(res: Dict[str, object]) -> plt.Figure:
    """Plot Jirsa (2009) Fig. 4 GFP spectra and excitatory-fiber control."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.1))

    mask = (res["hom"][0] >= 1.0) & (res["hom"][0] <= 1000.0)
    f_h, p_h = res["hom"][0][mask], res["hom"][1][mask]
    f_t, p_t = res["het"][0][mask], res["het"][1][mask]
    f_m, p_m = res["mix"][0][mask], res["mix"][1][mask]
    f_e, p_e = res["exc"][0][mask], res["exc"][1][mask]

    ax1.loglog(f_h, p_h, ls="-.", lw=1.7, color="#1f2937", label="Purely homogeneous")
    ax1.loglog(f_t, p_t, ls="--", lw=1.6, color="#2563eb", label=r"Purely heterogeneous ($\mu_{12}=-\mu_{21}$)")
    ax1.loglog(f_m, p_m, ls="-", lw=1.9, color="#dc2626", label=r"Mixed ($\mu_{12}=-\mu_{21}$)")
    _plot_slope_minus_two(ax1, np.array([1.2, 800.0]), (10.0, 0.004))
    fit_m = (f_m >= 10.0) & (f_m <= 500.0)
    slope_m = float(np.polyfit(np.log10(f_m[fit_m]), np.log10(p_m[fit_m]), 1)[0])
    ax1.text(0.96, 0.94, f"Mixed fit (10–500 Hz):\nslope = {slope_m:.3f}", transform=ax1.transAxes,
             ha="right", va="top", fontsize=8.3,
             bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#d1d5db", alpha=0.9))
    ax1.set_xlim(1.0, 1000.0)
    ax1.set_ylim(1e-8, 2.0)
    ax1.set_xlabel("frequency (Hz)")
    ax1.set_ylabel("power")
    ax1.set_title(r"A. Global Field Power Spectra (Fig. 4, $\mu_{12}=-\mu_{21}$)", fontsize=11)
    ax1.legend(fontsize=8.3, loc="lower left", frameon=True)
    ax1.grid(alpha=0.2, which="both")

    ax2.loglog(f_m, p_m, ls="-", lw=1.8, color="#dc2626", label=r"Antisymmetric mixed ($\mu_{12}=-\mu_{21}$)")
    ax2.loglog(f_e, p_e, ls="-", lw=1.6, color="#059669", label=r"Excitatory mixed ($\mu_{12}=\mu_{21}>0,\ \tau=48$ ms)")
    _plot_slope_minus_two(ax2, np.array([1.2, 800.0]), (10.0, 0.004))
    fit_e = (f_e >= 10.0) & (f_e <= 500.0)
    slope_e = float(np.polyfit(np.log10(f_e[fit_e]), np.log10(p_e[fit_e]), 1)[0])
    ax2.text(0.96, 0.94, f"Excitatory fit (10–500 Hz):\nslope = {slope_e:.3f}", transform=ax2.transAxes,
             ha="right", va="top", fontsize=8.3,
             bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#d1d5db", alpha=0.9))
    ax2.set_xlim(1.0, 1000.0)
    ax2.set_ylim(1e-8, 2.0)
    ax2.set_xlabel("frequency (Hz)")
    ax2.set_ylabel("power")
    ax2.set_title(r"B. Antisymmetric vs. Purely Excitatory Fibers (Sec. 4)", fontsize=11)
    ax2.legend(fontsize=8.3, loc="lower left", frameon=True)
    ax2.grid(alpha=0.2, which="both")

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Figure 5: Human rest-state EEG analogue (empirical Cz EEG unavailable)
# ---------------------------------------------------------------------------

def run_fig5_eeg_analogue() -> Dict[str, object]:
    """Run a 60 s mixed-field alpha-loop TVB C++ simulation at 1 kHz effective fs.

    The empirical 4-min eyes-closed Cz EEG recording in Jirsa (2009) Fig. 5 is
    not publicly distributed. This function builds a clearly labeled simulated
    analogue with an ~10 Hz alpha resonance from delayed heterogeneous coupling
    superposed on the local homogeneous ``1/f^2`` background.
    """
    eps = 0.0035
    d_lat = 0.0035
    # Two-point loop near ~10 Hz: omega0 = 2*pi*10 rad/s = 0.0628 rad/ms
    mu = 0.063
    tau_ms = 2.55
    dt = 0.2
    nets, sn = build_neural_field_1d_mosaic(
        n_nodes=24,
        eps=eps,
        d_lat=d_lat,
        mu_12=mu,
        mu_21=-mu,
        tau_het_ms=tau_ms,
        x1_idx=6,
        x2_idx=18,
        dt=dt,
        sigma=0.025,
        seed=7,
        monitor=monitors.SubSample(period=1.0),
    )
    _, y, bname = _run_mosaic_cpp(nets, sn, 60000.0)
    # Spatial average mimicking Cz scalp summation after 5 s transient discard
    sig_cz = y[5000:, 0, :, 0].mean(axis=1)
    # Anti-aliasing filter simulating hardware 1 kHz EEG amplifier rolloff near Nyquist (500 Hz)
    sos = signal.butter(4, 380.0 / 500.0, btype="low", output="sos")
    sig_cz = signal.sosfiltfilt(sos, sig_cz)
    freqs = np.fft.rfftfreq(len(sig_cz), d=1e-3)
    power = (np.abs(np.fft.rfft(sig_cz)) ** 2) / len(sig_cz)
    keep = freqs > 0.0
    return {"freqs": freqs[keep], "power": power[keep], "backend": bname}


def plot_fig5_eeg_analogue(res: Dict[str, object]) -> plt.Figure:
    """Plot Fig. 5 natural-log spectrum analogue with explicit data-availability note."""
    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    ln_f = np.log(res["freqs"])
    ln_p = np.log(np.maximum(res["power"], 1e-18))

    # Alpha band 8-12 Hz in natural log coordinates
    ax.axvspan(np.log(8.0), np.log(12.0), color="#fef3c7", alpha=0.8, label="Alpha band (8–12 Hz)")
    ax.plot(ln_f, ln_p, lw=0.65, color="#1f2937", alpha=0.92, label="TVB C++ mixed-field analogue (1 kHz)")

    # Reference slope -2 line aligned cleanly with the 1/f^2 background
    x_line = np.array([1.2, 5.8])
    y_line = -2.0 * x_line + 1.0
    ax.plot(x_line, y_line, ls=":", lw=1.7, color="#dc2626", label=r"Slope $-2$ ($1/f^2$)")
    ax.axvline(np.log(380.0), color="#6b7280", ls="--", lw=1.1, label="380 Hz anti-aliasing rolloff")

    ax.set_xlim(-4.2, 6.3)
    ymax = max(8.0, float(np.max(ln_p)) + 1.5)
    ax.set_ylim(-26.0, ymax)
    ax.set_xticks([-4, -2, 0, 2, 4, 6])
    ax.set_xlabel(r"$\ln f$ ($f$ in Hz)", fontsize=11)
    ax.set_ylabel(r"$\ln(\mathrm{power})$", fontsize=11)
    sec_ax = ax.secondary_xaxis("top", functions=(np.exp, np.log))
    sec_ax.set_xticks([0.02, 0.1, 1.0, 10.0, 100.0, 380.0])
    sec_ax.set_xticklabels(["0.02", "0.1", "1", "10", "100", "380"], fontsize=8.5)
    sec_ax.set_xlabel("Frequency $f$ (Hz)", fontsize=10, labelpad=6)
    ax.set_title("Fig. 5: Rest-State EEG Spectrum Analogue (Simulated — Empirical Cz Unavailable)", fontsize=11, pad=12)
    ax.legend(fontsize=8.8, loc="lower left", frameon=True)
    ax.grid(alpha=0.22)
    ax.text(
        0.98, 0.04,
        "Data note: Jirsa (2009) empirical 4-min\n"
        "eyes-closed Cz EEG (1 kHz) is not publicly\n"
        "available; showing TVB C++ simulated analogue.",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fffbeb", edgecolor="#d97706", alpha=0.95),
    )
    fig.tight_layout()
    return fig

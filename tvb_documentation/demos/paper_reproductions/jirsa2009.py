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
    hom_delay_ms: float = 0.0,
    dt: float = 0.1,
    sigma: float = 0.09,
    seed: int = 42,
    monitor=None,
) -> Tuple[NetworkSet, Subnetwork]:
    """Build 1D ring ``mosaic`` neural field with local diffusion and two-point delay.

    The local diffusive channel (channel 0) is instantaneous (zero-length edges)
    per Eq. (2.12)/(2.19), which carries no transmission delay; ``hom_delay_ms``
    is kept only for sensitivity checks.
    """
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
    # Jirsa (2009) Fig. 2 caption: stability surface at eps = 0.1, the same working
    # point as Panels B/C; paper frame [-5, 5]^2 with tau capped at 6 ms.
    tau_surf = critical_delay_surface(m12, m21, eps=eps_verify, tau_cap=6.0)

    cases = [
        ("S: (0.08, -0.08), τ=5.0", 0.08, -0.08, 5.0, 40.0, "#16a34a"),
        ("U: (0.25, 0.25), τ=1.0", 0.25, 0.25, 1.0, 18.0, "#dc2626"),
        ("SU below: (0.5, -0.5), τ=0.25", 0.5, -0.5, 0.25, 45.0, "#2563eb"),
        ("SU above: (0.5, -0.5), τ=0.58", 0.5, -0.5, 0.58, 45.0, "#9333ea"),
    ]
    traces = {}
    backends = []
    stats = {}
    for label, a12, a21, tau, t_end, color in cases:
        nets, sn = build_two_oscillator_mosaic(a12, a21, tau, eps=eps_verify, dt=0.01)
        ic = np.array([[[0.2], [0.0]]], dtype=np.float32)
        t, y, bname = _run_mosaic_cpp(nets, sn, t_end, ic=ic)
        backends.append(bname)
        x1 = np.asarray(y[:, 0, 0, 0], dtype=np.float64)
        traces[label] = {"t": t, "x1": x1, "x2": y[:, 0, 1, 0], "color": color}
        amp_init = float(np.max(np.abs(x1[: min(200, len(x1))]))) + 1e-12
        amp_final = float(np.max(np.abs(x1[int(0.8 * len(x1)) :])))
        info_s = {"amp_ratio": amp_final / amp_init}
        if a12 * a21 < -(eps_verify ** 2):
            omega_th = float(np.sqrt(-a12 * a21 - eps_verify ** 2))
            info_s["f_analytical_hz"] = omega_th / (2.0 * np.pi) * 1e3
            # Estimate frequency from positive-going zero crossings after initial transient
            xh = x1[len(x1) // 6 :]
            th = t[len(t) // 6 :]
            zc = np.flatnonzero((xh[:-1] <= 0.0) & (xh[1:] > 0.0))
            if zc.size >= 2:
                periods_ms = np.diff(th[zc])
                info_s["f_measured_hz"] = float(1e3 / np.median(periods_ms))
        stats[label] = info_s

    # Anti-diagonal critical delay curve for eps_verify = 0.1
    mu_scan = np.linspace(0.105, 1.2, 300)
    omega_scan = np.sqrt(mu_scan ** 2 - eps_verify ** 2)
    tau_crit_eps = np.arctan2(eps_verify, omega_scan) / omega_scan

    return {
        "m12": m12,
        "m21": m21,
        "tau_surf": tau_surf,
        "traces": traces,
        "stats": stats,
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
    eps_surf = float(res.get("eps_verify", 0.1))
    _plot_hyperbolic_su_wings(ax3d, eps=eps_surf, tau_cap=6.0, box_max=5.0)
    ax3d.view_init(elev=35, azim=-135)
    ax3d.set_xlim(-5.0, 5.0)
    ax3d.set_ylim(-5.0, 5.0)
    ax3d.set_zlim(0.0, 6.0)
    ax3d.set_xlabel(r"$\mu_{12}$", labelpad=8, fontsize=11)
    ax3d.set_ylabel(r"$\mu_{21}$", labelpad=8, fontsize=11)
    ax3d.set_zlabel(r"$\tau$", labelpad=4, fontsize=11)
    ax3d.set_xticks([-5, 0, 5])
    ax3d.set_yticks([5, 0, -5])
    ax3d.set_zticks([0, 1, 2, 3, 4, 5, 6])

    # Region labels placed for the eps=0.1 surface: SU wings rise steeply toward
    # the razor-thin S belt |mu12*mu21| <= eps^2 = 0.01 along the axes (paper Fig. 2).
    # S label coords satisfy |(-0.0005)*(-3.0)| = 0.0015 << 0.01 (strictly inside S).
    for sgn in (1.0, -1.0):
        _annotate_3d_box(ax3d, 2.2 * sgn, -2.2 * sgn, 0.40, "SU")
        _annotate_3d_box(ax3d, 3.2 * sgn, 3.2 * sgn, 0.15, "U")
    ax3d.text(-0.0005, -3.0, 0.10, "S", fontsize=11, fontweight="bold", ha="center", color="#111827")
    ax3d.text(-3.0, -0.0005, 0.10, "S", fontsize=11, fontweight="bold", ha="center", color="#111827")
    ax3d.set_title(
        r"A. Stability Surface $\tau_{\min}(\mu_{12}, \mu_{21})$ at $\epsilon = 0.1\ \mathrm{ms}^{-1}$ (Fig. 2)",
        fontsize=11, pad=6,
    )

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
    d_dist: float = 10.0,
    eps: float = 0.55,
    d_diff: float = 1.15,
) -> plt.Figure:
    """Plot Jirsa (2009) Fig. 3 dispersion relation and wavenumber threshold.

    Illustrative parameters (not printed in the paper) chosen to reproduce the
    paper's lobe structure: with ``d = 10`` the mu>0 branch's first recurrence
    lobe at ``k = 2*pi/d`` is tangent to ``Dk^2 + eps``, giving the paper's
    ``k_c`` intersection; as in the paper's own Fig. 3b the uniform mode k=0
    sits above threshold (``mu > eps``).
    """
    k = np.linspace(0.0, 1.4, 700)
    omega2 = (mu * np.cos(k * d_dist)) ** 2 - (d_diff * k ** 2 + eps) ** 2
    lhs = d_diff * k ** 2 + eps
    rhs_pos = mu * np.cos(k * d_dist)
    rhs_neg = -mu * np.cos(k * d_dist)

    fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(7.6, 6.2), sharex=True)

    pos_curve = np.where((omega2 >= 0.0) & (omega2 <= 2.0), omega2, np.nan)
    neg_curve = np.where((omega2 < 0.0) & (omega2 >= -4.0), omega2, np.nan)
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

    # Critical wavenumber k_c: tangent intersection of the mu>0 branch's first
    # recurrence lobe (k ~ 2*pi/d) with Dk^2+eps, as marked in paper Fig. 3b.
    k_star = 2.0 * np.pi / d_dist
    search = (k >= k_star - 0.2) & (k <= k_star + 0.2)
    diff_pos = np.abs(lhs[search] - rhs_pos[search])
    kc = float(k[search][np.argmin(diff_pos)])
    yc = float(mu * np.cos(kc * d_dist))
    ax_b.plot([kc, kc], [0.0, yc], lw=1.1, ls="--", color="#374151")
    ax_b.scatter([kc], [yc], s=32, color="#111827", zorder=5)
    ax_b.text(kc + 0.018, 0.25, r"$k_c$", fontsize=11, va="center")
    print(
        f"Fig. 3 (mu={mu}, eps={eps}, D={d_diff}, d={d_dist:g}): uniform mode k=0 margin "
        f"mu-eps={mu - eps:+.2f} (>0 = above threshold, as drawn in paper Fig. 3b) | "
        f"k_c={kc:.3f} on the mu>0 branch (curve gap {float(diff_pos.min()):.4f})"
    )

    ax_b.set_xlim(0.0, 1.4)
    ax_b.set_ylim(-1.2, 3.0)
    ax_b.set_yticks([-1, 0, 1, 2, 3])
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
    # Paper's ordinate (Fig. 4 caption, p. 1140): global field power = spatial
    # integral (sum over nodes) of the per-node power spectra.
    return f, pxx.sum(axis=1), bname


def run_fig4_power_spectra() -> Dict[str, object]:
    """Run live C++ stochastic ``mosaic`` simulations for Jirsa (2009) Fig. 4."""
    eps = 0.0035
    d_lat = 0.0035
    sigma = 0.09

    f_hom, gfp_hom, b_hom = _simulate_gfp(24, eps, d_lat, 0.0, 0.0, 0.0, sigma=sigma, seed=42)
    f_het, gfp_het, b_het = _simulate_gfp(2, eps, 0.0, 0.032, -0.032, 0.9, sigma=sigma, seed=43)
    f_mix, gfp_mix, b_mix = _simulate_gfp(24, eps, d_lat, 0.0315, -0.0315, 9.6, sigma=sigma, seed=44)

    # Section 4 (p. 1141) control: purely excitatory fibres (mu_12 = mu_21 > 0).
    # The paper states their first instability is mostly non-oscillatory, so no
    # discrete spectral peak is expected (verified by peak-to-1/f^2-baseline ratio below).
    f_exc, gfp_exc, b_exc = _simulate_gfp(24, eps, d_lat, 0.0065, 0.0065, 48.0, sigma=sigma, seed=45)

    metrics = {}
    for tag, (f, g) in (
        ("hom", (f_hom, gfp_hom)),
        ("het", (f_het, gfp_het)),
        ("mix", (f_mix, gfp_mix)),
        ("exc", (f_exc, gfp_exc)),
    ):
        band = (f >= 1.0) & (f <= 30.0)
        fit = (f >= 10.0) & (f <= 500.0)
        slope, intercept = np.polyfit(np.log10(f[fit]), np.log10(g[fit]), 1)
        # Measure peak excess above the fitted high-frequency 1/f^2 baseline (dB)
        # so monotone rolloff curves (hom, exc) are cleanly distinguished from discrete peaks (het, mix).
        bg_1_30 = 10.0 ** (slope * np.log10(f[band]) + intercept)
        excess_db = 10.0 * np.log10(np.maximum(g[band], 1e-18) / np.maximum(bg_1_30, 1e-18))
        pk_i = int(np.argmax(excess_db))
        peak_excess_db = float(excess_db[pk_i])
        peak_hz = float(f[band][pk_i]) if peak_excess_db >= 3.0 else float("nan")
        argmax_hz = float(f[band][int(np.argmax(g[band]))])
        low_mask = (f >= 0.5) & (f < 3.0)
        low_power = float(np.trapezoid(g[low_mask], f[low_mask])) if np.any(low_mask) else 0.0
        metrics[tag] = {
            "peak_hz": peak_hz,
            "argmax_hz": argmax_hz,
            "peak_excess_db": peak_excess_db,
            "slope_10_500": float(slope),
            "low_power_lt3hz": low_power,
        }

    return {
        "hom": (f_hom, gfp_hom),
        "het": (f_het, gfp_het),
        "mix": (f_mix, gfp_mix),
        "exc": (f_exc, gfp_exc),
        "backends": [b_hom, b_het, b_mix, b_exc],
        "metrics": metrics,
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

    # -2 reference line anchored just above the mixed curve's high-frequency rolloff
    f_mix_all, p_mix_all = res["mix"]
    pos = (f_mix_all > 0.0) & (p_mix_all > 0.0)
    p100 = float(10.0 ** np.interp(np.log10(100.0), np.log10(f_mix_all[pos]), np.log10(p_mix_all[pos])))
    slope_anchor = (100.0, 3.0 * p100)
    f_ref = np.array([10.0, 1000.0])

    ax1.loglog(f_h, p_h, ls="-.", lw=1.7, color="#1f2937", label="Purely homogeneous")
    ax1.loglog(f_t, p_t, ls="--", lw=1.6, color="#2563eb", label=r"Purely heterogeneous ($\mu_{12}=-\mu_{21}$)")
    ax1.loglog(f_m, p_m, ls="-", lw=1.9, color="#dc2626", label=r"Mixed ($\mu_{12}=-\mu_{21}$)")
    _plot_slope_minus_two(ax1, f_ref, slope_anchor)
    slope_m = res["metrics"]["mix"]["slope_10_500"]
    pk_m = res["metrics"]["mix"]["peak_hz"]
    pk_t = res["metrics"]["het"]["peak_hz"]
    ax1.text(
        0.96, 0.94,
        f"Mixed slope (10–500 Hz): {slope_m:.3f}\nPeaks: het {pk_t:.2f} Hz, mix {pk_m:.2f} Hz",
        transform=ax1.transAxes, ha="right", va="top", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#d1d5db", alpha=0.9),
    )
    ax1.set_xlim(1.0, 1000.0)
    ax1.set_ylim(1e-8, 20.0)
    ax1.set_xlabel("frequency (Hz)")
    ax1.set_ylabel(r"GFP (spatial sum of PSD)")
    ax1.set_title(r"A. Global Field Power Spectra (Fig. 4, $\mu_{12}=-\mu_{21}$)", fontsize=11)
    ax1.legend(fontsize=8.3, loc="lower left", frameon=True)
    ax1.grid(alpha=0.2, which="both")

    ax2.loglog(f_m, p_m, ls="-", lw=1.8, color="#dc2626", label=r"Antisymmetric mixed ($\mu_{12}=-\mu_{21}$)")
    ax2.loglog(f_e, p_e, ls="-", lw=1.6, color="#059669", label=r"Excitatory mixed ($\mu_{12}=\mu_{21}>0,\ \tau=48$ ms)")
    _plot_slope_minus_two(ax2, f_ref, slope_anchor)
    slope_e = res["metrics"]["exc"]["slope_10_500"]
    exc_db = res["metrics"]["exc"]["peak_excess_db"]
    ax2.text(
        0.96, 0.94,
        f"Excitatory slope (10–500 Hz): {slope_e:.3f}\nPeak excess vs. 1/f²: {exc_db:+.1f} dB",
        transform=ax2.transAxes, ha="right", va="top", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#d1d5db", alpha=0.9),
    )
    ax2.set_xlim(1.0, 1000.0)
    ax2.set_ylim(1e-8, 20.0)
    ax2.set_xlabel("frequency (Hz)")
    ax2.set_ylabel(r"GFP (spatial sum of PSD)")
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
    superposed on the local homogeneous ``1/f^2`` background. The intrinsic rate
    ``eps = 5e-4 ms^-1`` puts the Ornstein-Uhlenbeck corner at ~0.08 Hz so the
    ``1/f^2`` law extends down to ~0.1-0.5 Hz; ``tau = 1.8 ms`` sits ~0.11 ms
    below the ring-damped Hopf threshold (1.908 ms). No anti-aliasing filter is
    applied (the paper describes none); the raw 1 kHz spectrum is returned.
    """
    eps = 0.0005
    d_lat = 0.0035
    # Two-point loop near ~10 Hz: omega0 = 2*pi*10 rad/s = 0.0628 rad/ms
    mu = 0.063
    tau_ms = 1.8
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
    fs_hz = 1000.0
    freqs = np.fft.rfftfreq(len(sig_cz), d=1.0 / fs_hz)
    # Power spectral density (1/Hz) matching compute_welch_psd scaling so both curves overlay exactly
    power = (np.abs(np.fft.rfft(sig_cz)) ** 2) / (len(sig_cz) * fs_hz)
    keep = freqs > 0.0
    freqs, power = freqs[keep], power[keep]

    band = (freqs >= 5.0) & (freqs <= 20.0)
    alpha_peak_hz = float(freqs[band][np.argmax(power[band])])
    slopes = {}
    for lo, hi in ((12.0, 100.0), (20.0, 200.0)):
        m = (freqs >= lo) & (freqs <= hi)
        slopes[f"{lo:g}-{hi:g}"] = float(
            np.polyfit(np.log(freqs[m]), np.log(power[m]), 1)[0]
        )
    # Smoothed Welch envelope for visual readability over faint raw periodogram
    f_w, p_w = compute_welch_psd(sig_cz[:, None], fs=fs_hz, nperseg=16384, axis=0)
    mw = f_w > 0.0
    return {
        "freqs": freqs,
        "power": power,
        "welch_freqs": f_w[mw],
        "welch_power": p_w[mw, 0],
        "backend": bname,
        "alpha_peak_hz": alpha_peak_hz,
        "slopes": slopes,
        "ou_corner_hz": eps / (2.0 * np.pi) * 1000.0,
    }


def plot_fig5_eeg_analogue(res: Dict[str, object]) -> plt.Figure:
    """Plot Fig. 5 natural-log spectrum analogue with explicit data-availability note."""
    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    ln_f = np.log(res["freqs"])
    ln_p = np.log(np.maximum(res["power"], 1e-18))

    # Alpha band 8-12 Hz in natural log coordinates
    ax.axvspan(np.log(8.0), np.log(12.0), color="#fef3c7", alpha=0.8, label="Alpha band (8–12 Hz)")
    ax.plot(ln_f, ln_p, lw=0.45, color="#9ca3af", alpha=0.60, label="Raw periodogram PSD (1 kHz)")
    if "welch_freqs" in res:
        ax.plot(
            np.log(res["welch_freqs"]),
            np.log(np.maximum(res["welch_power"], 1e-18)),
            lw=1.7, color="#1f2937", label="Welch PSD envelope (nperseg=16384)",
        )

    # Fit power-law slope over 1-100 Hz excluding the 8-12 Hz alpha band
    f_all = np.asarray(res["freqs"])
    p_all = np.asarray(res["power"])
    m_fit = ((f_all >= 1.0) & (f_all <= 100.0)) & ~((f_all >= 8.0) & (f_all <= 12.0))
    slope_fit, intercept_fit = np.polyfit(np.log(f_all[m_fit]), np.log(np.maximum(p_all[m_fit], 1e-18)), 1)
    x_line = np.array([np.log(1.0), np.log(400.0)])
    y_line = slope_fit * x_line + intercept_fit + 1.4
    ax.plot(x_line, y_line, ls=":", lw=1.9, color="#dc2626", label=f"Fit 1–100 Hz (excl. α): slope={slope_fit:.2f}")

    ax.set_xlim(-4.2, 6.4)
    ymax = max(2.0, float(np.max(ln_p)) + 1.5)
    ymin = float(np.percentile(ln_p, 1)) - 6.0
    ax.set_ylim(min(ymin, -26.0), ymax)
    ax.set_xticks([-4, -2, 0, 2, 4, 6])
    ax.set_xlabel(r"$\ln f$ ($f$ in Hz)", fontsize=11)
    ax.set_ylabel(r"$\ln(\mathrm{power})$", fontsize=11)
    sec_ax = ax.secondary_xaxis("top", functions=(np.exp, np.log))
    sec_ax.set_xticks([0.02, 0.1, 1.0, 10.0, 100.0, 500.0])
    sec_ax.set_xticklabels(["0.02", "0.1", "1", "10", "100", "500"], fontsize=8.5)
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

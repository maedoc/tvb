# Shared Balloon-Windkessel custom Model for TVB mosaic simulations.
# Used by reproduce_figure_Just_2026_infraslow_IMD demo.
#
# The BW model is coupled to JansenRit neural subnetworks via diagonal mosaic
# inter() projections using the built-in SigmoidalJansenRit coupling with
# cmin=-1 and cmax=2*e0/X0-1, which computes sigma(y1-y2)/X0 - 1 natively
# in the C++ backend.

import numpy as np
from tvb.basic.neotraits.api import Final, List, NArray, Range
from tvb.simulator import models


class BalloonWindkessel(models.Model):
    r"""
    Balloon-Windkessel haemodynamic model (Friston et al. 2000),
    as used in Just, Mercadal & Ruffini (2026), Appendix D.

    State variables (4 per node, all relative to rest = 1.0):
      s : vasodilatory signal
      f : blood inflow
      v : blood volume (balloon)
      q : deoxyhaemoglobin content

    The neural drive enters as a DEVIATION from rest via Coupling_Term_drive:
      Coupling_Term_drive = x_norm - 1.0  (0 at rest, !=0 for activity changes)

    For JansenRit source populations, use SigmoidalJansenRit coupling with:
      cmin = -1.0
      cmax = 2*e0/X0 - 1.0
      midpoint = v0
      r = r_steepness
      a = 1.0
      use_classic = 1
    This computes sigma(y1-y2)/X0 - 1 from source cvars ["y1", "y2"], where X0
    is the temporal mean of the pyramidal firing rate sigma(v).

    Equations (Paper Eqs. D.1-D.4, with drive as deviation from rest):
      ds/dt = chi * drive - kappa * (s - 1) - gamma * (f - 1)
      df/dt = s - 1
      tau * dv/dt = f - v^(1/alpha)
      tau * dq/dt = f * (1 - (1-E0)^(1/f)) / E0 - v^(1/alpha - 1) * q

    BOLD signal (Paper Eq. D.5, computed post-hoc from q and v):
      dS/S0 = V0 * (k1*(1-q) + k2*(1-q/v) + k3*(1-v))

    All derivatives scaled by 1e-3 (paper: seconds; TVB: milliseconds).
    Compiled to C++ ExprVm bytecode via state_variable_dfuns.
    """

    kappa = NArray(default=np.array([0.65]), domain=Range(lo=0.0, hi=5.0, step=0.05),
                   doc="Rate constant of vasodilatory signal decay [s^-1]")
    gamma = NArray(default=np.array([0.41]), domain=Range(lo=0.0, hi=5.0, step=0.01),
                   doc="Rate constant of autoregulatory feedback [s^-2]")
    tau = NArray(default=np.array([0.98]), domain=Range(lo=0.1, hi=5.0, step=0.01),
                 doc="Mean transit time of blood [s]")
    alpha = NArray(default=np.array([0.32]), domain=Range(lo=0.1, hi=1.0, step=0.01),
                   doc="Grubb's vessel stiffness exponent")
    E0 = NArray(default=np.array([0.4]), domain=Range(lo=0.1, hi=1.0, step=0.05),
                doc="Resting oxygen extraction fraction")
    V0 = NArray(default=np.array([0.04]), domain=Range(lo=0.01, hi=0.2, step=0.01),
                doc="Resting venous blood volume fraction")
    nu0 = NArray(default=np.array([40.3]), domain=Range(lo=1.0, hi=100.0, step=0.1),
                 doc="Frequency offset at outer vessel surface [s^-1]")
    TE = NArray(default=np.array([0.04]), domain=Range(lo=0.01, hi=0.2, step=0.01),
                doc="Echo time [s]")
    epsilon = NArray(default=np.array([1.43]), domain=Range(lo=0.5, hi=3.0, step=0.01),
                     doc="Ratio of intravascular to extravascular signal")
    r0 = NArray(default=np.array([25.0]), domain=Range(lo=1.0, hi=100.0, step=0.1),
                doc="Slope of intravascular relaxation rate [s^-1]")
    chi = NArray(default=np.array([1.0]), domain=Range(lo=0.0, hi=10.0, step=0.1),
                 doc="Unit gain for neural drive [s^-2]")

    coupling_terms = Final(default=["Coupling_Term_drive"])
    parameter_names = List(of=str, default=[
        "kappa", "gamma", "tau", "alpha", "E0", "V0",
        "nu0", "TE", "epsilon", "r0", "chi",
    ])

    state_variables = ("s", "f", "v", "q")
    _nvar = 4
    cvar = np.array([0], dtype=np.int32)  # s receives the neural drive

    state_variable_range = Final(default={
        "s": np.array([0.0, 5.0]), "f": np.array([0.0, 5.0]),
        "v": np.array([0.0, 5.0]), "q": np.array([0.0, 5.0]),
    })

    state_variable_boundaries = Final(default={
        "s": np.array([0.0, np.inf]), "f": np.array([0.0, np.inf]),
        "v": np.array([1e-6, np.inf]), "q": np.array([1e-6, np.inf]),
    })

    variables_of_interest = List(of=str, choices=state_variables,
                                  default=("s", "f", "v", "q"))

    state_variable_dfuns = Final(default={
        "s": "1e-3 * (chi * Coupling_Term_drive - kappa * (s - 1.0) - gamma * (f - 1.0))",
        "f": "1e-3 * (s - 1.0)",
        "v": "1e-3 * (f - v**(1.0/alpha)) / tau",
        "q": "1e-3 * (f * (1.0 - (1.0 - E0)**(1.0/f)) / E0 - v**(1.0/alpha - 1.0) * q) / tau",
    })

    def dfun(self, state_variables, coupling, local_coupling=0.0):
        """NumPy fallback matching state_variable_dfuns."""
        s, f, v, q = state_variables
        drive = coupling[0] if coupling is not None and len(coupling) > 0 else 0.0
        sc = 1e-3
        f_safe = max(f, 1e-6)
        v_safe = max(v, 1e-6)
        return np.array([
            sc * (self.chi * drive - self.kappa * (s - 1.0) - self.gamma * (f - 1.0)),
            sc * (s - 1.0),
            sc * (f - v_safe**(1.0/self.alpha)) / self.tau,
            sc * (f_safe * (1.0 - (1.0 - self.E0)**(1.0/f_safe)) / self.E0
                  - v_safe**(1.0/self.alpha - 1.0) * q) / self.tau,
        ])

    def bold_from_state(self, q, v):
        """Compute BOLD signal from q and v arrays (Paper Eq. D.5)."""
        k1 = 4.3 * float(np.asarray(self.nu0).flat[0]) * float(np.asarray(self.E0).flat[0]) * float(np.asarray(self.TE).flat[0])
        k2 = float(np.asarray(self.epsilon).flat[0]) * float(np.asarray(self.r0).flat[0]) * float(np.asarray(self.E0).flat[0]) * float(np.asarray(self.TE).flat[0])
        k3 = float(np.asarray(self.epsilon).flat[0]) - 1.0
        V0 = float(np.asarray(self.V0).flat[0])
        v_safe = np.maximum(v, 1e-6)
        return V0 * (k1 * (1.0 - q) + k2 * (1.0 - q / v_safe) + k3 * (1.0 - v))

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
# This program is free software: you can redistribute it and/or modify it under the
# terms of the GNU General Public License as published by the Free Software Foundation,
# either version 3 of the License, or (at your option) any later version.
# This program is distributed in the hope that it will be useful, but WITHOUT ANY
# WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
# PARTICULAR PURPOSE.  See the GNU General Public License for more details.
# You should have received a copy of the GNU General Public License along with this
# program.  If not, see <http://www.gnu.org/licenses/>.
#
#
#   CITATION:
# When using The Virtual Brain for scientific publications, please cite it as explained here:
# https://www.thevirtualbrain.org/tvb/zwei/neuroscience-publications
#
#

"""
Implementation of differet BOLD signal models. Four different models are distinguished: 

+ CBM_N: Classical BOLD Model Non-linear
+ CBM_L: Classical BOLD Model Linear
+ RBM_N: Revised   BOLD Model Non-linear (default)
+ RBM_L: Revised   BOLD Model Linear

``Classical`` means that the coefficients used to compute the BOLD signal are
derived as described in [Obata2004]_ . ``Revised`` coefficients are defined in
[Stephan2007]_

References:

.. [Stephan2007] Stephan KE, Weiskopf N, Drysdale PM, Robinson PA,
                 Friston KJ (2007) Comparing hemodynamic models with 
                 DCM. NeuroImage 38: 387-401.

.. [Obata2004]  Obata, T.; Liu, T. T.; Miller, K. L.; Luh, W. M.; Wong, E. C.; Frank, L. R. &
                Buxton, R. B. (2004) **Discrepancies between BOLD and flow dynamics in primary and
                supplementary motor areas: application of the balloon model to the
                interpretation of BOLD transients.** Neuroimage, 21:144-153

.. moduleauthor:: Paula Sanz Leon <Paula@tvb.invalid>

"""

import math
import numpy

import tvb.datatypes.time_series as time_series
from tvb.basic.neotraits.api import HasTraits, TVBEnum, Attr, NArray, Range, Float, EnumAttr
import tvb.simulator.integrators as integrators_module


BALLOON_PRESETS = {
    "tvb_legacy_bw": {
        "description": (
            "Historical TVB apply_balloon_windkessel convention (divides by "
            "tau_s=0.65 s, tau_f=0.41 s; revised Stephan 2007 readout with epsilon=1.0, "
            "E0=0.4, V0=0.04). Preserved as default for exact backward compatibility."
        ),
        "rate_form": False,
        "readout": "stephan2007",
        "tau_s": 0.65,
        "tau_f": 0.41,
        "kappa": 1.0 / 0.65,
        "gamma": 1.0 / 0.41,
        "tau_o": 0.98,
        "alpha": 0.32,
        "E0": 0.4,
        "V0": 0.04,
        "epsilon": 1.0,
        "TE": 0.04,
        "nu0": 40.3,
        "r0": 25.0,
    },
    "stephan2007_3t": {
        "description": (
            "Stephan et al. (2007) Table 1 3T revised BOLD model with multiplicative "
            "rates kappa=0.65 s^-1 (tau_s=1/kappa~1.538 s), gamma=0.41 s^-1 "
            "(tau_f=1/gamma~2.439 s), tau_o=0.98 s, alpha=0.32, E0=rho=0.34, V0=0.04, "
            "epsilon=0.5, TE=0.04 s, nu0=40.3 Hz, r0=25.0 Hz. "
            "Readout: k1=4.3*nu0*E0*TE, k2=epsilon*r0*E0*TE, k3=1-epsilon."
        ),
        "rate_form": True,
        "readout": "stephan2007",
        "kappa": 0.65,
        "gamma": 0.41,
        "tau_s": 1.0 / 0.65,
        "tau_f": 1.0 / 0.41,
        "tau_o": 0.98,
        "alpha": 0.32,
        "E0": 0.34,
        "V0": 0.04,
        "epsilon": 0.5,
        "TE": 0.04,
        "nu0": 40.3,
        "r0": 25.0,
    },
    "friston2003_15t": {
        "description": (
            "Friston et al. (2003) / Obata et al. (2004) 1.5T classical BOLD model with "
            "multiplicative rates kappa=0.65 s^-1, gamma=0.41 s^-1, tau_o=0.98 s, "
            "alpha=0.32, E0=rho=0.34, V0=0.02. "
            "Readout: k1=7*E0, k2=2.0, k3=2*E0-0.2."
        ),
        "rate_form": True,
        "readout": "obata2004",
        "kappa": 0.65,
        "gamma": 0.41,
        "tau_s": 1.0 / 0.65,
        "tau_f": 1.0 / 0.41,
        "tau_o": 0.98,
        "alpha": 0.32,
        "E0": 0.34,
        "V0": 0.02,
        "epsilon": 1.0,
        "TE": 0.04,
        "nu0": 40.3,
        "r0": 25.0,
    },
}


class NeuralInputTransformations(TVBEnum):
    ABS_DIFF = "abs_diff"
    SUM = "sum"
    NONE = "none"


class BoldModels(TVBEnum):
    LINEAR = "linear"
    NONLINEAR = "nonlinear"


class BalloonModel(HasTraits):
    """

    A class for calculating the simulated BOLD signal given a TimeSeries
    object of TVB and returning another TimeSeries object.

    The haemodynamic model parameters based on constants for a 1.5 T scanner.

    .. deprecated::
        Legacy analyzer retained for backward compatibility with existing
        ``TimeSeries`` workflows. For new code, prefer
        :func:`apply_balloon_windkessel` (e.g. ``preset="stephan2007_3t"``),
        which uses fractional ``V0=0.04`` and Stephan (2007) rate constants
        ``kappa=0.65 s^-1, gamma=0.41 s^-1`` (and optional C++ batch
        acceleration) instead of the legacy :class:`BalloonModel` defaults
        (``V0=4.0`` percent, ``tau_f=1.44 s``).

    """

    # NOTE: a potential problem when the input is a TimeSeriesSurface.
    # TODO: add an spatial averaging for TimeSeriesSurface.

    time_series = Attr(
        field_type=time_series.TimeSeries,
        label="Time Series",
        required=True,
        doc="""The timeseries that represents the input neural activity""")

    integrator = Attr(
        field_type=integrators_module.Integrator,
        label="Integration scheme",
        default=integrators_module.HeunDeterministic,
        required=True,
        doc=""" A tvb.simulator.Integrator object which is an integration
        scheme with supporting attributes such as integration step size and
        noise specification for stochastic methods. It is used to compute the
        time courses of the balloon model state variables.""")

    bold_model = EnumAttr(
        default=BoldModels.NONLINEAR,
        label="Select BOLD model equations",
        doc="""Select the set of equations for the BOLD model.""")

    RBM = Attr(
        field_type=bool,
        label="Revised BOLD Model",
        default=True,
        required=True,
        doc="""Select classical vs revised BOLD model (CBM or RBM).
        Coefficients  k1, k2 and k3 will be derived accordingly.""")

    normalize_neural_input = Attr(
        field_type=bool,
        default=False,
        required=True,
        doc="""Set if the mean should be subtracted from the neural input.""")

    neural_input_transformation = EnumAttr(
        default=NeuralInputTransformations.NONE,
        label="Neural input transformation",
        doc=""" This represents the operation to perform on the state-variable(s) of
        the model used to generate the input TimeSeries. ``none`` takes the
        first state-variable as neural input; `` abs_diff`` is the absolute
        value of the derivative (first order difference) of the first state variable; 
        ``sum``: sum all the state-variables of the input TimeSeries.""")

    tau_s = Float(
        label=r":math:`\tau_s`",
        default=1.54,
        required=True,
        doc="""Balloon model parameter. Time of signal decay (s), equal to 1/kappa
        (Stephan 2007 kappa=0.65 s^-1 -> tau_s~1.54 s).""")

    tau_f = Float(
        label=r":math:`\tau_f`",
        default=1.44,
        required=True,
        doc="""Balloon model parameter. Time of flow-dependent elimination or
        feedback regulation (s), equal to 1/gamma. Note: legacy TVB default is
        1.44 s; Stephan (2007) gamma=0.41 s^-1 corresponds to tau_f~2.44 s.""")

    tau_o = Float(
        label=r":math:`\tau_o`",
        default=0.98,
        required=True,
        doc="""
        Balloon model parameter. Haemodynamic transit time (s). The average
        time blood take to traverse the venous compartment. It is the  ratio
        of resting blood volume (V0) to resting blood flow (F0).""")

    alpha = Float(
        label=r":math:`\tau_f`",
        default=0.32,
        required=True,
        doc="""Balloon model parameter. Stiffness parameter. Grubb's exponent.""")

    TE = Float(
        label=":math:`TE`",
        default=0.04,
        required=True,
        doc="""BOLD parameter. Echo Time""")

    V0 = Float(
        label=":math:`V_0`",
        default=4.0,
        required=True,
        doc="""BOLD parameter. Resting blood volume in percent (legacy BalloonModel default 4.0 == 0.04 fraction).""")

    E0 = Float(
        label=":math:`E_0`",
        default=0.4,
        required=True,
        doc="""BOLD parameter. Resting oxygen extraction fraction.""")

    epsilon = NArray(
        label=r":math:`\epsilon`",
        default=numpy.array([0.5]),
        domain=Range(lo=0.5, hi=2.0, step=0.25),
        required=True,
        doc=""" BOLD parameter. Ratio of intra- and extravascular signals. In principle  this
        parameter could be derived from empirical data and spatialized.""")

    nu_0 = Float(
        label=r":math:`\nu_0`",
        default=40.3,
        required=True,
        doc="""BOLD parameter. Frequency offset at the outer surface of magnetized vessels (Hz).""")

    r_0 = Float(
        label=":math:`r_0`",
        default=25.,
        required=True,
        doc=""" BOLD parameter. Slope r0 of intravascular relaxation rate (Hz). Only used for
        ``revised`` coefficients. """)

    def evaluate(self):
        """
        Calculate simulated BOLD signal
        """
        cls_attr_name = self.__class__.__name__ + ".time_series"
        # self.time_series.trait["data"].log_debug(owner=cls_attr_name)

        # NOTE: Just using the first state variable, although in the Bold monitor
        #      input is the sum over the state-variables. Only time-series
        #      from basic monitors should be used as inputs.

        neural_activity, t_int = self.input_transformation(self.time_series, self.neural_input_transformation)
        input_shape = neural_activity.shape
        result_shape = self.result_shape(input_shape)
        self.log.debug("Result shape will be: %s" % str(result_shape))

        balloon_nvar = 4

        # NOTE: hard coded initial conditions
        state = numpy.zeros((input_shape[0], balloon_nvar, input_shape[2], input_shape[3]))  # s
        state[0, 1, :] = 1.  # f
        state[0, 2, :] = 1.  # v
        state[0, 3, :] = 1.  # q

        # BOLD model coefficients
        k1, k2, k3 = self.compute_derived_parameters()

        # prepare integrator
        self.integrator.dt = 1. / self.time_series.sample_rate  # s
        self.integrator.configure()
        self.log.debug("Integration time step size will be: %s seconds" % str(self.integrator.dt))

        scheme = self.integrator.scheme

        # NOTE: the following variables are not used in this integration but
        # required due to the way integrators scheme has been defined.

        local_coupling = 0.0
        stimulus = 0.0

        # Do some checks:
        if numpy.isnan(neural_activity).any():
            self.log.warning("NaNs detected in the neural activity!!")

        # normalise the time-series.
        if self.normalize_neural_input:
            neural_activity = neural_activity - neural_activity.mean(axis=0)[numpy.newaxis, :]

        # solve equations (vectorized across (nodes, modes) with cached scalars)
        inv_tau_s = 1.0 / float(self.tau_s)
        inv_tau_f = 1.0 / float(self.tau_f)
        inv_tau_o = 1.0 / float(self.tau_o)
        inv_alpha = 1.0 / float(self.alpha)
        e0 = float(self.E0)
        inv_e0 = 1.0 / e0
        one_minus_e0 = 1.0 - e0
        dt = float(self.integrator.dt)
        n_steps = int(t_int.shape[0])
        n_nodes, n_modes = input_shape[2], input_shape[3]
        buf_df = numpy.empty((balloon_nvar, n_nodes, n_modes), dtype=numpy.float64)

        def _dfun_fast(sv, ni, lc=0.0):
            s_c = sv[0]
            f_c = numpy.maximum(sv[1], 1e-6)
            v_c = numpy.maximum(sv[2], 1e-6)
            q_c = sv[3]
            v_pow = v_c ** inv_alpha
            buf_df[0] = ni[0] - inv_tau_s * s_c - inv_tau_f * (f_c - 1.0)
            buf_df[1] = s_c
            buf_df[2] = inv_tau_o * (f_c - v_pow)
            buf_df[3] = inv_tau_o * (
                f_c * (1.0 - one_minus_e0 ** (1.0 / f_c)) * inv_e0 - v_pow * (q_c / v_c)
            )
            return buf_df.copy()

        integ_type = type(self.integrator)
        x_in = neural_activity[:, 0, :, :]
        if integ_type is integrators_module.HeunDeterministic and one_minus_e0 > 0.0:
            s_c = state[0, 0].copy()
            f_c = state[0, 1].copy()
            v_c = state[0, 2].copy()
            q_c = state[0, 3].copy()
            half_dt = 0.5 * dt
            log_unex = math.log(one_minus_e0)
            for step in range(1, n_steps):
                u = x_in[step - 1]
                fc = numpy.maximum(f_c, 1e-6)
                vc = numpy.maximum(v_c, 1e-6)
                vp = numpy.exp(inv_alpha * numpy.log(vc))
                k1s = u - inv_tau_s * s_c - inv_tau_f * (fc - 1.0)
                k1f = s_c
                k1v = inv_tau_o * (fc - vp)
                k1q = inv_tau_o * (fc * (-numpy.expm1(log_unex / fc)) * inv_e0 - vp * (q_c / vc))
                sp = s_c + dt * k1s
                fp = numpy.maximum(f_c + dt * k1f, 1e-6)
                vp_in = numpy.maximum(v_c + dt * k1v, 1e-6)
                qp = q_c + dt * k1q
                vp2 = numpy.exp(inv_alpha * numpy.log(vp_in))
                k2s = u - inv_tau_s * sp - inv_tau_f * (fp - 1.0)
                k2f = sp
                k2v = inv_tau_o * (fp - vp2)
                k2q = inv_tau_o * (fp * (-numpy.expm1(log_unex / fp)) * inv_e0 - vp2 * (qp / vp_in))
                s_new = s_c + half_dt * (k1s + k2s)
                f_c = f_c + half_dt * (k1f + k2f)
                v_c = v_c + half_dt * (k1v + k2v)
                q_c = q_c + half_dt * (k1q + k2q)
                s_c = s_new
                state[step, 0] = s_c
                state[step, 1] = f_c
                state[step, 2] = v_c
                state[step, 3] = q_c
        elif integ_type is integrators_module.EulerDeterministic and one_minus_e0 > 0.0:
            s_c = state[0, 0].copy()
            f_c = state[0, 1].copy()
            v_c = state[0, 2].copy()
            q_c = state[0, 3].copy()
            log_unex = math.log(one_minus_e0)
            for step in range(1, n_steps):
                u = x_in[step - 1]
                fc = numpy.maximum(f_c, 1e-6)
                vc = numpy.maximum(v_c, 1e-6)
                vp = numpy.exp(inv_alpha * numpy.log(vc))
                ds = u - inv_tau_s * s_c - inv_tau_f * (fc - 1.0)
                df = s_c
                dv = inv_tau_o * (fc - vp)
                dq = inv_tau_o * (fc * (-numpy.expm1(log_unex / fc)) * inv_e0 - vp * (q_c / vc))
                s_new = s_c + dt * ds
                f_c = f_c + dt * df
                v_c = v_c + dt * dv
                q_c = q_c + dt * dq
                s_c = s_new
                state[step, 0] = s_c
                state[step, 1] = f_c
                state[step, 2] = v_c
                state[step, 3] = q_c
        else:
            for step in range(1, n_steps):
                state[step, :] = scheme(state[step - 1, :], _dfun_fast,
                                        neural_activity[step - 1, :], local_coupling, stimulus)
        if numpy.isnan(state).any():
            self.log.warning("NaNs detected...")

        # NOTE: just for the sake of clarity, define the variables used in the BOLD model
        s = state[:, 0, :]
        f = state[:, 1, :]
        v = state[:, 2, :]
        q = state[:, 3, :]

        # BOLD models
        if self.bold_model.value == "nonlinear":
            """
            Non-linear BOLD model equations.
            Page 391. Eq. (13) top in [Stephan2007]_
            """
            y_bold = numpy.array(self.V0 * (k1 * (1. - q) + k2 * (1. - q / v) + k3 * (1. - v)))
            y_b = y_bold[:, numpy.newaxis, :, :]
            self.log.debug("Max value: %s" % str(y_b.max()))

        else:
            """
            Linear BOLD model equations.
            Page 391. Eq. (13) bottom in [Stephan2007]_ 
            """
            y_bold = numpy.array(self.V0 * ((k1 + k2) * (1. - q) + (k3 - k2) * (1. - v)))
            y_b = y_bold[:, numpy.newaxis, :, :]

        bold_signal = time_series.TimeSeriesRegion(
            data=y_b,
            time=t_int,
            sample_period=self.integrator.dt,  # s
            sample_period_unit='s')

        return bold_signal

    def compute_derived_parameters(self):
        """
        Compute derived parameters :math:`k_1`, :math:`k_2` and :math:`k_3`.
        """

        if not self.RBM:
            """
            Classical BOLD Model Coefficients [Obata2004]_
            Page 389 in [Stephan2007]_, Eq. (3)
            """
            k1 = 7.0 * float(self.E0)
            k2 = 2.0
            k3 = float(2.0 * float(self.E0) - 0.2)
        else:
            """
            Revised BOLD Model Coefficients.
            Generalized BOLD signal model.
            Page 400 in [Stephan2007]_, Eq. (12)
            """
            eps = self.epsilon
            if isinstance(eps, numpy.ndarray) and eps.size == 1:
                eps = float(eps.item())
            k1 = float(4.3 * float(self.nu_0) * float(self.E0) * float(self.TE))
            k2 = eps * float(self.r_0) * float(self.E0) * float(self.TE)
            k3 = 1.0 - eps
            if numpy.ndim(k2) == 0:
                k2 = float(k2)
            if numpy.ndim(k3) == 0:
                k3 = float(k3)

        return k1, k2, k3

    def input_transformation(self, time_series, mode):
        """
        Perform an operation on the input time-series.
        """

        self.log.debug("Computing: %s on the input time series" % str(mode))
        unit_factor = time_series.sample_rate * time_series.sample_period

        if mode == NeuralInputTransformations.NONE:
            ts = time_series.data[:, 0, :, :]
            ts = ts[:, numpy.newaxis, :, :]
            t_int = time_series.time / unit_factor  # (s)

        elif mode == NeuralInputTransformations.ABS_DIFF:
            ts = abs(numpy.diff(time_series.data, axis=0))
            t_int = time_series.time[1:] / unit_factor  # (s)

        elif mode == NeuralInputTransformations.SUM:
            ts = numpy.sum(time_series.data, axis=1)
            ts = ts[:, numpy.newaxis, :, :]
            t_int = time_series.time / unit_factor  # (s)

        else:
            self.log.error("Bad operation/transformation mode, must be one of:")
            self.log.error("('abs_diff', 'sum', 'none')")
            raise Exception("Bad transformation mode")

        return ts, t_int

    def balloon_dfun(self, state_variables, neural_input, local_coupling=0.0):
        r"""
        The Balloon model equations. See Eqs. (4-10) in [Stephan2007]_
        .. math::
                \frac{ds}{dt} &= x - \kappa\,s - \gamma \,(f-1) \\
                \frac{df}{dt} &= s \\
                \frac{dv}{dt} &= \frac{1}{\tau_o} \, (f - v^{1/\alpha})\\
                \frac{dq}{dt} &= \frac{1}{\tau_o}\left(f \, \frac{1-(1-E_0)^{1/f}}{E_0} - v^{1/\alpha} \frac{q}{v}\right)\\
                \kappa &= \frac{1}{\tau_s}\\
                \gamma &= \frac{1}{\tau_f}
        """

        s = state_variables[0, :]
        f = numpy.maximum(state_variables[1, :], 1e-6)
        v = numpy.maximum(state_variables[2, :], 1e-6)
        q = state_variables[3, :]

        x = neural_input[0, :]

        ds = x - (1. / self.tau_s) * s - (1. / self.tau_f) * (f - 1)
        df = s
        dv = (1. / self.tau_o) * (f - v ** (1. / self.alpha))
        dq = (1. / self.tau_o) * ((f * (1. - (1. - self.E0) ** (1. / f)) / self.E0) -
                                  (v ** (1. / self.alpha)) * (q / v))

        return numpy.array([ds, df, dv, dq])

    def result_shape(self, input_shape):
        """Returns the shape of the main result of fmri balloon ..."""
        result_shape = (input_shape[0], input_shape[1],
                        input_shape[2], input_shape[3])
        return result_shape

    def result_size(self, input_shape):
        """
        Returns the storage size in Bytes of the main result of .
        """
        result_size = numpy.sum(list(map(numpy.prod, self.result_shape(input_shape)))) * 8.0  # Bytes
        return result_size

    def extended_result_size(self, input_shape):
        """
        Returns the storage size in Bytes of the extended result of the ....
        That is, it includes storage of the evaluated ... attributes
        such as ..., etc.
        """
        extend_size = self.result_size(input_shape)  # Currently no derived attributes.
        return extend_size


def _compute_readout_coeffs(cfg):
    e0_val = float(cfg["E0"])
    if cfg["readout"] == "obata2004":
        return 7.0 * e0_val, 2.0, 2.0 * e0_val - 0.2
    if cfg["readout"] == "stephan2007":
        k1 = 4.3 * float(cfg["nu0"]) * e0_val * float(cfg["TE"])
        k2 = float(cfg["epsilon"]) * float(cfg["r0"]) * e0_val * float(cfg["TE"])
        return k1, k2, 1.0 - float(cfg["epsilon"])
    raise ValueError(f"Unknown readout {cfg['readout']!r}. Expected 'stephan2007' or 'obata2004'.")


def _apply_rate_overrides(cfg, tau_s, tau_f, kappa, gamma):
    has_tau = tau_s is not None or tau_f is not None
    has_rate = kappa is not None or gamma is not None
    if has_tau and has_rate:
        raise ValueError("Specify either (kappa, gamma) rates or (tau_s, tau_f) denominators, not both.")
    if has_rate:
        cfg["kappa"] = float(kappa) if kappa is not None else cfg["kappa"]
        cfg["gamma"] = float(gamma) if gamma is not None else cfg["gamma"]
        cfg["tau_s"], cfg["tau_f"] = 1.0 / cfg["kappa"], 1.0 / cfg["gamma"]
        return
    if has_tau:
        cfg["tau_s"] = float(tau_s) if tau_s is not None else cfg["tau_s"]
        cfg["tau_f"] = float(tau_f) if tau_f is not None else cfg["tau_f"]
        cfg["kappa"], cfg["gamma"] = 1.0 / cfg["tau_s"], 1.0 / cfg["tau_f"]


def _resolve_balloon_params(
    preset,
    tau_s,
    tau_f,
    kappa,
    gamma,
    tau_o,
    alpha,
    E0,
    V0,
    epsilon,
    TE,
    nu0,
    r0,
    readout,
):
    """Resolve effective Balloon-Windkessel rates and readout coefficients."""
    key = "tvb_legacy_bw" if preset is None else str(preset)
    if key not in BALLOON_PRESETS:
        raise ValueError(f"Unknown Balloon preset {preset!r}. Expected one of {tuple(BALLOON_PRESETS)}.")
    cfg = dict(BALLOON_PRESETS[key])
    _apply_rate_overrides(cfg, tau_s, tau_f, kappa, gamma)
    overrides = {
        "tau_o": tau_o, "alpha": alpha, "E0": E0, "V0": V0,
        "epsilon": epsilon, "TE": TE, "nu0": nu0, "r0": r0, "readout": readout,
    }
    for name, val in overrides.items():
        if val is not None:
            cfg[name] = val if name == "readout" else float(val)
    if not (0.0 < float(cfg["E0"]) < 1.0):
        raise ValueError(f"Balloon-Windkessel E0 must be in (0, 1), got {cfg['E0']}.")
    for p_name in ("tau_o", "alpha", "kappa", "gamma", "V0"):
        p_val = float(cfg[p_name])
        if not math.isfinite(p_val) or p_val <= 0.0:
            raise ValueError(f"Balloon-Windkessel {p_name} must be finite and > 0, got {p_val}.")
    if float(cfg["V0"]) >= 1.0:
        raise ValueError(f"Balloon-Windkessel V0 must be in (0, 1), got {cfg['V0']}.")
    if float(cfg["alpha"]) > 1.0:
        raise ValueError(f"Balloon-Windkessel alpha must be in (0, 1], got {cfg['alpha']}.")
    k1, k2, k3 = _compute_readout_coeffs(cfg)
    cfg["k1"], cfg["k2"], cfg["k3"] = float(k1), float(k2), float(k3)
    return cfg


def _get_cpp_balloon_batch():
    """Return optional C++ batch Balloon-Windkessel binding if available."""
    try:
        from tvb.simulator.backend.cpp import _cpp
        fn = getattr(_cpp, "apply_balloon_windkessel_batch", None)
        return fn if callable(fn) else None
    except ImportError:
        return None


def _try_cpp_balloon(x_3d, dt_ms, tr_ms, drive_scale, cfg, n_sub, integrator):
    """Attempt fast C++ batch Balloon-Windkessel evaluation; return ``(times, bold)`` or None."""
    fn = _get_cpp_balloon_batch()
    if fn is None:
        return None
    times_arr, bold_arr = fn(
        numpy.ascontiguousarray(x_3d, dtype=numpy.float64),
        float(dt_ms),
        None if tr_ms is None else float(tr_ms),
        kappa=float(cfg["kappa"]),
        gamma=float(cfg["gamma"]),
        tau=float(cfg["tau_o"]),
        alpha=float(cfg["alpha"]),
        rho=float(cfg["E0"]),
        v0=float(cfg["V0"]),
        k1=float(cfg["k1"]),
        k2=float(cfg["k2"]),
        k3=float(cfg["k3"]),
        epsilon=float(cfg["epsilon"]),
        drive_baseline=0.0,
        drive_scale=float(drive_scale),
        substeps=int(n_sub),
        scheme=str(integrator),
    )
    return (
        numpy.asarray(times_arr, dtype=numpy.float64),
        numpy.asarray(bold_arr, dtype=numpy.float64),
    )


def _bw_deriv(s, f, v, q, u, kappa, gamma, inv_tau_o, inv_alpha, e0, inv_e0, log_unex):
    """Compute Balloon-Windkessel state derivatives with safe clamping on f, v."""
    v_pow = numpy.exp(inv_alpha * numpy.log(v))
    out_o2 = f * (-numpy.expm1(log_unex / f)) * inv_e0
    ds = u - kappa * s - gamma * (f - 1.0)
    df = s
    dv = inv_tau_o * (f - v_pow)
    dq = inv_tau_o * (out_o2 - v_pow * (q / v))
    return ds, df, dv, dq


def _clamp_inplace(arr, lo, hi):
    numpy.maximum(arr, lo, out=arr)
    numpy.minimum(arr, hi, out=arr)
    return arr


def _run_bw_numpy(x_3d, h, n_sub, drive_scale, cfg, integrator):
    """Pure-NumPy Balloon-Windkessel solver over ``(B, T, N)`` without redundant clips."""
    n_b, n_t, n_nodes = x_3d.shape
    kappa = float(cfg["kappa"])
    gamma = float(cfg["gamma"])
    inv_tau_o = 1.0 / float(cfg["tau_o"])
    inv_alpha = 1.0 / float(cfg["alpha"])
    e0 = float(cfg["E0"])
    inv_e0 = 1.0 / e0
    log_unex = math.log1p(-e0)
    v0, k1, k2, k3 = float(cfg["V0"]), float(cfg["k1"]), float(cfg["k2"]), float(cfg["k3"])
    use_rk4 = integrator == "rk4"

    s = numpy.zeros((n_b, n_nodes), dtype=numpy.float64)
    f = numpy.ones((n_b, n_nodes), dtype=numpy.float64)
    v = numpy.ones((n_b, n_nodes), dtype=numpy.float64)
    q = numpy.ones((n_b, n_nodes), dtype=numpy.float64)
    bold = numpy.empty((n_b, n_t, n_nodes), dtype=numpy.float64)
    half_h = 0.5 * h
    h6 = h / 6.0

    valid = numpy.ones((n_b, n_nodes), dtype=bool)
    for t_idx in range(n_t):
        u = float(drive_scale) * x_3d[:, t_idx, :]
        if not use_rk4:
            valid &= numpy.isfinite(u)
        for _ in range(n_sub):
            if use_rk4:
                s, f, v, q = _bw_rk4_step(
                    s, f, v, q, u, h, half_h, h6,
                    kappa, gamma, inv_tau_o, inv_alpha, e0, inv_e0, log_unex,
                )
            else:
                with numpy.errstate(over="ignore", invalid="ignore"):
                    ds, df, dv, dq = _bw_deriv(
                        s, f, v, q, u, kappa, gamma, inv_tau_o, inv_alpha, e0, inv_e0, log_unex
                    )
                    s_n = s + h * ds
                    f_n = f + h * df
                    v_n = v + h * dv
                    q_n = q + h * dq
                valid &= (
                    numpy.isfinite(s_n)
                    & numpy.isfinite(f_n)
                    & numpy.isfinite(v_n)
                    & numpy.isfinite(q_n)
                )
                s = numpy.where(valid, s_n, numpy.nan)
                f = numpy.where(valid, _clamp_inplace(f_n, 1e-3, 50.0), numpy.nan)
                v = numpy.where(valid, _clamp_inplace(v_n, 1e-3, 50.0), numpy.nan)
                q = numpy.where(valid, _clamp_inplace(q_n, 0.0, 50.0), numpy.nan)
        bold[:, t_idx, :] = v0 * (k1 * (1.0 - q) + k2 * (1.0 - q / v) + k3 * (1.0 - v))
    return bold


def _bw_valid_state(s, f, v, q):
    return (
        numpy.isfinite(s)
        & numpy.isfinite(f) & (f > 0.0)
        & numpy.isfinite(v) & (v > 0.0)
        & numpy.isfinite(q) & (q > 0.0)
    )


def _bw_rk4_step(s, f, v, q, u, h, half_h, h6, kappa, gamma, inv_tau_o, inv_alpha, e0, inv_e0, log_unex):
    """Single unclamped RK4 substep matching C++ ``bw_eval_batch_rk4``.

    Elements leaving the positive domain (``f, v, q <= 0`` or non-finite state)
    become ``NaN`` rather than being silently clipped.
    """
    valid = _bw_valid_state(s, f, v, q) & numpy.isfinite(u)

    def _safe_deriv(ss, ff, vv, qq, mask):
        s_in = numpy.where(mask, ss, 0.0)
        f_in = numpy.where(mask, ff, 1.0)
        v_in = numpy.where(mask, vv, 1.0)
        q_in = numpy.where(mask, qq, 1.0)
        u_in = numpy.where(mask, u, 0.0)
        return _bw_deriv(
            s_in, f_in, v_in, q_in, u_in,
            kappa, gamma, inv_tau_o, inv_alpha, e0, inv_e0, log_unex,
        )

    with numpy.errstate(over="ignore", invalid="ignore", divide="ignore"):
        k1s, k1f, k1v, k1q = _safe_deriv(s, f, v, q, valid)
        s2, f2, v2, q2 = s + half_h * k1s, f + half_h * k1f, v + half_h * k1v, q + half_h * k1q
        valid = valid & _bw_valid_state(s2, f2, v2, q2)
        k2s, k2f, k2v, k2q = _safe_deriv(s2, f2, v2, q2, valid)
        s3, f3, v3, q3 = s + half_h * k2s, f + half_h * k2f, v + half_h * k2v, q + half_h * k2q
        valid = valid & _bw_valid_state(s3, f3, v3, q3)
        k3s, k3f, k3v, k3q = _safe_deriv(s3, f3, v3, q3, valid)
        s4, f4, v4, q4 = s + h * k3s, f + h * k3f, v + h * k3v, q + h * k3q
        valid = valid & _bw_valid_state(s4, f4, v4, q4)
        k4s, k4f, k4v, k4q = _safe_deriv(s4, f4, v4, q4, valid)
        s_new = s + h6 * (k1s + 2.0 * (k2s + k3s) + k4s)
        f_new = f + h6 * (k1f + 2.0 * (k2f + k3f) + k4f)
        v_new = v + h6 * (k1v + 2.0 * (k2v + k3v) + k4v)
        q_new = q + h6 * (k1q + 2.0 * (k2q + k3q) + k4q)
        valid = valid & _bw_valid_state(s_new, f_new, v_new, q_new)
    return (
        numpy.where(valid, s_new, numpy.nan),
        numpy.where(valid, f_new, numpy.nan),
        numpy.where(valid, v_new, numpy.nan),
        numpy.where(valid, q_new, numpy.nan),
    )


def _resample_bold_linear(times_ms, bold_3d, tr_ms):
    t_end = float(times_ms[-1])
    t_out = numpy.arange(0.0, t_end + 1e-9, float(tr_ms), dtype=numpy.float64)
    if t_out.size == 0:
        t_out = numpy.array([0.0], dtype=numpy.float64)
    n_b, _, n_nodes = bold_3d.shape
    out = numpy.empty((n_b, t_out.size, n_nodes), dtype=numpy.float64)
    for b in range(n_b):
        for n in range(n_nodes):
            out[b, :, n] = numpy.interp(t_out, times_ms, bold_3d[b, :, n])
    return t_out, out


def _normalize_bw_input(neural_ts):
    x = numpy.asarray(neural_ts, dtype=numpy.float64)
    if x.ndim == 1:
        return x[None, :, None], 1
    if x.ndim == 2:
        return x[None, :, :], 2
    if x.ndim == 3:
        return x, 3
    raise ValueError(f"Expected 1-D, 2-D (time, nodes), or 3-D (batch, time, nodes) array, got shape {x.shape}.")


def _warn_non_integer_tr(tr_f, dt_f):
    import warnings
    step = max(1, int(round(tr_f / dt_f)))
    warnings.warn(
        f"apply_balloon_windkessel: tr_ms={tr_f} is not an integer multiple of dt_ms={dt_f}; "
        f"rounding stride to {step} samples (effective TR={step * dt_f} ms). "
        "Pass resample=True to linearly interpolate onto the exact tr_ms grid.",
        UserWarning,
        stacklevel=3,
    )


def _downsample_or_resample_bold(times_ms, bold_3d, dt_f, tr_f, need_downsample, non_int_tr, resample):
    if not need_downsample:
        return times_ms, bold_3d
    if non_int_tr and resample:
        return _resample_bold_linear(times_ms, bold_3d, tr_f)
    step = max(1, int(round(tr_f / dt_f)))
    return times_ms[::step], bold_3d[:, ::step, :]


def _plan_bw_tr(dt_f, tr_ms, resample):
    if not math.isfinite(dt_f) or dt_f <= 0.0:
        raise ValueError(f"dt_ms must be finite and > 0, got {dt_f!r}.")
    tr_f = None if tr_ms is None else float(tr_ms)
    if tr_f is not None:
        if not math.isfinite(tr_f) or tr_f <= 0.0:
            raise ValueError(f"tr_ms must be finite and > 0, got {tr_ms!r}.")
        if tr_f < dt_f:
            raise ValueError(
                f"tr_ms ({tr_f}) must be >= dt_ms ({dt_f}); upsampling below input dt_ms is not supported."
            )
    need_downsample = tr_f is not None and tr_f > dt_f
    non_int_tr = need_downsample and abs(tr_f / dt_f - round(tr_f / dt_f)) > 1e-3
    if non_int_tr and not resample:
        _warn_non_integer_tr(tr_f, dt_f)
    cpp_tr = None if (non_int_tr and resample) else tr_ms
    return tr_f, need_downsample, non_int_tr, cpp_tr


def _squeeze_bw_output(bold_3d, orig_ndim):
    return bold_3d[0] if orig_ndim < 3 else bold_3d


def apply_balloon_windkessel(
    neural_ts,
    dt_ms: float,
    *,
    tr_ms: float = None,
    drive_scale: float = 1.0,
    preset: str = None,
    integrator: str = "clamped_euler",
    tau_s: float = None,
    tau_f: float = None,
    kappa: float = None,
    gamma: float = None,
    tau_o: float = None,
    alpha: float = None,
    E0: float = None,
    V0: float = None,
    epsilon: float = None,
    TE: float = None,
    nu0: float = None,
    r0: float = None,
    readout: str = None,
    substeps: int = 1,
    resample: bool = False,
):
    """Apply the Friston/Stephan Balloon-Windkessel model to a ``(T, N)`` or ``(B, T, N)`` neural trace.

    Returns ``(times_ms, bold)`` where ``bold`` is fractional signal change
    ``Delta S / S_0`` sampled at ``dt_ms`` (or downsampled to ``tr_ms`` when given).

    Parameters
    ----------
    preset : {"tvb_legacy_bw", "stephan2007_3t", "friston2003_15t"}, optional
        Named hemodynamic preset from :data:`BALLOON_PRESETS`. Defaults to
        ``"tvb_legacy_bw"`` for backward compatibility. Note that legacy TVB
        divides by ``tau_s=0.65 s, tau_f=0.41 s``, whereas Friston (2003) and
        Stephan (2007) define **multiplicative rates** ``kappa=0.65 s^-1``
        (``tau_s~1.538 s``) and ``gamma=0.41 s^-1`` (``tau_f~2.439 s``).
    integrator : {"clamped_euler", "rk4"}, default="clamped_euler"
        Time-stepping scheme. ``"clamped_euler"`` clamps ``f, v`` to ``[1e-3, 50.0]``
        and ``q`` to ``[0.0, 50.0]``; ``"rk4"`` is unclamped (matching C++
        ``bw_eval_batch_rk4``) and returns ``NaN`` if states leave the positive domain.
    tau_s, tau_f : float, optional
        Decay/feedback **denominators** in seconds (mutually exclusive with ``kappa, gamma``).
    kappa, gamma : float, optional
        Decay/feedback **rates** in s^-1 (mutually exclusive with ``tau_s, tau_f``).
    resample : bool, default=False
        When ``True`` and ``tr_ms`` is not an integer multiple of ``dt_ms``,
        linearly interpolate onto the exact ``tr_ms`` grid instead of striding
        by ``round(tr_ms / dt_ms)``.
    """
    if integrator not in ("clamped_euler", "rk4"):
        raise ValueError(f"Unknown integrator {integrator!r}. Expected 'clamped_euler' or 'rk4'.")
    x_3d, orig_ndim = _normalize_bw_input(neural_ts)
    cfg = _resolve_balloon_params(
        preset, tau_s, tau_f, kappa, gamma, tau_o, alpha, E0, V0, epsilon, TE, nu0, r0, readout
    )
    dt_f = float(dt_ms)
    dt_s = dt_f * 1e-3
    req_sub = max(1, int(substeps))
    n_sub = max(req_sub, int(numpy.ceil(dt_s / 0.005))) if dt_s / req_sub > 0.01 else req_sub

    tr_f, need_downsample, non_int_tr, cpp_tr = _plan_bw_tr(dt_f, tr_ms, resample)
    cpp_res = _try_cpp_balloon(x_3d, dt_ms, cpp_tr, drive_scale, cfg, n_sub, integrator)
    if cpp_res is not None:
        times_ms, bold_3d = cpp_res
        times_ms, bold_3d = _downsample_or_resample_bold(
            times_ms, bold_3d, dt_f, tr_f, non_int_tr and resample, True, True
        )
        return times_ms, _squeeze_bw_output(bold_3d, orig_ndim)

    bold_3d = _run_bw_numpy(x_3d, dt_s / n_sub, n_sub, drive_scale, cfg, integrator)
    times_ms = numpy.arange(x_3d.shape[1], dtype=numpy.float64) * dt_f
    times_ms, bold_3d = _downsample_or_resample_bold(
        times_ms, bold_3d, dt_f, tr_f, need_downsample, non_int_tr, resample
    )
    return times_ms, _squeeze_bw_output(bold_3d, orig_ndim)

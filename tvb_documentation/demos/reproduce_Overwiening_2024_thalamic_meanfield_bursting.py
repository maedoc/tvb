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
# # Reproducing Overwiening et al. (2024): Conductance-Based Thalamic Mean-Field (TC–TRN)
#
# **Citation**: Overwiening, J., Tesler, F., Guarino, D., & Destexhe, A. (2024).
# *A multi-scale study of thalamic state-dependent responsiveness.*
# **PLOS Computational Biology**, 20(12), e1012262.
# DOI: [10.1371/journal.pcbi.1012262](https://doi.org/10.1371/journal.pcbi.1012262).
#
# **License Note**: Paper is **CC-BY 4.0**. Only the two 208-byte transfer-function fit arrays
# (`NEW6params_TC.npy`, `NEW6params_RE.npy`) are fetched from
# [`joverwiening/thalamic-mean-field`](https://github.com/joverwiening/thalamic-mean-field) (no repo
# `LICENSE` file); the conductance-based mean-field equations are implemented directly from the
# published paper inside TVB's `ExprModel.from_equations` + `mosaic`.
#
# ## Mathematical Formulation
# Each thalamic population (`TC` = thalamocortical relay, `RE`/`TRN` = thalamic reticular nucleus)
# evolves under the Destexhe/Zerlaut conductance-based AdEx mean-field formalism:
#
# $$\mu_G = G_l + Q_e \tau_e f_e + Q_i \tau_i f_i, \qquad
# \mu_V = \frac{Q_e\tau_e f_e E_e + Q_i\tau_i f_i E_i + G_l E_l - w}{\mu_G},$$
# $$\nu_{\mathrm{TF}} = \frac{1}{2\tau_V}\operatorname{erfc}\!\left(\frac{V_{\mathrm{th}}(\mu_V, \sigma_V, \tau_V^N) - \mu_V}{\sqrt{2}\,\sigma_V}\right), \qquad
# T\dot{\nu} = \nu_{\mathrm{TF}} - \nu, \qquad
# \dot{w} = -\frac{w}{\tau_w} + b\nu + \frac{a(\mu_V - E_l)}{\tau_w}.$$
#
# **Why `ExprModel` in `mosaic`?** Stock `ZerlautAdaptationSecondOrder` shares one `E/I` node, whereas
# Overwiening et al. (2024) require distinct `TC` and `RE` transfer-function polynomials (`P_TC`, `P_RE`)
# and cholinergic/sleep membrane sets. Wiring `TC` and `RE` as two separate `mosaic.Subnetwork`s linked
# by `inter(TC→RE)`, `inter(RE→TC)`, and `intra(RE→RE)` reproduces the exact circuit topology cleanly.
# *(Note: we use the dimensionally consistent `tau_i * U_i` term inside `tau_V` rather than the `Qi * Ui`
# typo in line 41 of upstream `MF_script.py`, and include `/tau_w` in the `w` ODE matching `MF_script.py:80`,
# whereas paper Eqs. 2 & 7 omit `/tau_w`.)*
#
# ## Paper vs. Demo Scope
# | Aspect | Overwiening et al. (2024) | This Demo |
# |---|---|---|
# | Spiking validation (Fig. 2) | Brian2 AdEx TC–RE spiking network | Mean-field `ExprModel` verified against Python `dfun` (`ExprVm` parity) |
# | Transfer-function order | 2nd-order moments (`nu, w, c_ee, c_ei, c_ii`) | 1st-order adaptive (`nu, w`) inside 2-population TVB `mosaic` (captures `w` adaptation, not explicit `I_T` burst current) |
# | States & protocols | Awake ACh, sleep control rebound (Table 1 lists TC `b=200 pA`), 10–15 Hz spindles | Awake (+pulse), sleep control (TC `b=20 pA` matching `cell_library.py:76`, **hyperpolarization-release step**), `cell_library.py` `thalamus_oscillations` sleep-like **theta (~5.9 Hz)** oscillation (vs. 10–15 Hz spindle band) |
# | Extra check | — | Confirms stock `ZerlautAdaptationSecondOrder` availability |

# %% [markdown]
# ## 1. Load Fitted TC & RE Transfer-Function Coefficients (`NEW6params_{TC,RE}.npy`)

# %%
import matplotlib.pyplot as plt
import numpy as np
from tvb.simulator import integrators, models, monitors
from tvb.simulator.mosaic import NetworkSet, Simulator, Subnetwork, inter, intra
from tvb.simulator.mosaic.coupling import Linear

from paper_reproductions import data_utils, overwiening2024 as o24

tf = o24.load_thalamic_tf_coeffs()
p_tc, p_re = tf["P_TC"], tf["P_RE"]
print(f"Source: {tf['source']} | P_TC[0]={p_tc[0]:.2f} mV, P_RE[0]={p_re[0]:.2f} mV")
print("Stock TVB sibling verified:", models.ZerlautAdaptationSecondOrder.__name__)

# %% [markdown]
# ## 2. Build 2-Subnetwork TVB `mosaic` (`TC` + `RE`) & Verify `ExprVm` Parity
#
# We construct `ThalamicTC` and `ThalamicRE` with `ExprModel.from_equations`, couple them via
# `inter(tc, re)`, `inter(re, tc)`, and `intra(re, re)`, and compare the **awake (ACh)**,
# **sleep (control)**, and **sleep spindle** states under a brief 150 ms sensory pulse.

# %%
def run_tc_re_mosaic(
    state_name: str,
    nu_ext_hz: float = 4.0,
    stim_amp_hz: float = 40.0,
    sim_len_ms: float = 2000.0,
    t_stim_ms: tuple = (1000.0, 1150.0),
    re_fb_scale: float = 0.0625,
):
    """Build and run the 2-subnetwork TC–RE thalamic circuit in TVB C++ mosaic."""
    cfg = o24.THALAMIC_STATES[state_name]
    tc_model = o24.build_thalamic_pop_model(
        "ThalamicTC", cfg["TC"], p_tc,
        nu_ext_hz=nu_ext_hz, stim_amp_hz=stim_amp_hz * 0.125,
        t_stim_start_ms=t_stim_ms[0], t_stim_end_ms=t_stim_ms[1],
        c_exc_scale=0.0, c_inh_scale=1.0,
    )
    re_model = o24.build_thalamic_pop_model(
        "ThalamicRE", cfg["RE"], p_re,
        nu_ext_hz=nu_ext_hz, stim_amp_hz=0.0,
        t_stim_start_ms=t_stim_ms[0], t_stim_end_ms=t_stim_ms[1],
        c_exc_scale=re_fb_scale, c_inh_scale=1.0,
    )
    tc_sn = Subnetwork(
        name="tc", model=tc_model,
        scheme=integrators.EulerDeterministic(dt=0.25),
        nnodes=1, monitors=[monitors.TemporalAverage(period=1.0)],
    )
    re_sn = Subnetwork(
        name="re", model=re_model,
        scheme=integrators.EulerDeterministic(dt=0.25),
        nnodes=1, monitors=[monitors.TemporalAverage(period=1.0)],
    )
    w1 = np.array([[1.0]], dtype=np.float64)
    z1 = np.array([[0.0]], dtype=np.float64)
    tc_sn.projections = []
    # Route inhibitory RE->RE and RE->TC into coupling slot 1 ("w" -> c_inh) and excitatory TC->RE into slot 0 ("nu" -> c_exc)
    re_sn.projections = [intra(re_sn, "nu", "w", weights=w1, lengths=z1, cv=1000.0, coupling=Linear(a=1.0))]
    cross = [
        inter(tc_sn, re_sn, "nu", "nu", weights=w1, lengths=z1, cv=1000.0, coupling=Linear(a=1.0)),
        inter(re_sn, tc_sn, "nu", "w", weights=w1, lengths=z1, cv=1000.0, coupling=Linear(a=1.0)),
    ]
    nets = NetworkSet(subnets=[tc_sn, re_sn], projections=cross).configure()
    sim = Simulator(nets=nets, simulation_length=sim_len_ms, backend="cpp").configure()
    ic_tc = np.array([[[2.0]], [[0.0]], [[0.0]]], dtype=np.float32)
    ic_re = np.array([[[10.0]], [[0.0]], [[0.0]]], dtype=np.float32)
    sim.run(initial_conditions=[ic_tc, ic_re])
    t_ms, y_tc = sim.local_results["tc"][0]
    _, y_re = sim.local_results["re"][0]
    return {
        "t_ms": np.asarray(t_ms, dtype=np.float64),
        "nu_tc": np.asarray(y_tc[:, 0, 0, 0], dtype=np.float64),
        "w_tc": np.asarray(y_tc[:, 1, 0, 0], dtype=np.float64),
        "nu_re": np.asarray(y_re[:, 0, 0, 0], dtype=np.float64),
        "w_re": np.asarray(y_re[:, 1, 0, 0], dtype=np.float64),
    }


# Verify Python dfun vs C++ ExprVm parity on ThalamicTC
m_chk = o24.build_thalamic_pop_model("ThalamicTC", o24.THALAMIC_STATES["awake_ACh"]["TC"], p_tc, nu_ext_hz=4.0)
x0_chk = np.array([[[5.0]], [[50.0]], [[500.0]]], dtype=np.float64)
diff_vm = data_utils.verify_exprvm_parity(m_chk, x0_chk, np.zeros((2, 1, 1)), rtol=1e-3, atol=1e-2)
print(f"ThalamicTC ExprVm parity max |diff| = {diff_vm:.3e}")

runs = {
    "awake_ACh": run_tc_re_mosaic("awake_ACh", nu_ext_hz=4.0, stim_amp_hz=40.0),
    # Negative prepulse tests adaptation-recovery rebound upon release (note: 1st-order MF lacks explicit I_T current)
    "sleep_control": run_tc_re_mosaic("sleep_control", nu_ext_hz=3.0, stim_amp_hz=-20.0),
    "sleep_spindle": run_tc_re_mosaic("sleep_spindle", nu_ext_hz=0.0, stim_amp_hz=40.0),
}
for k, r in runs.items():
    pre = float(r["nu_tc"][500:950].mean())
    during = float(r["nu_tc"][1010:1140].mean())
    post_pk = float(r["nu_tc"][1150:1450].max())
    print(
        f"{k:14s} | TC pre={pre:5.2f} Hz | during={during:5.2f} Hz | post-release peak={post_pk:5.2f} Hz "
        f"| std_pre={r['nu_tc'][400:950].std():.2f}"
    )

fig_states = o24.plot_state_comparison(runs, stim_window_ms=(1000.0, 1150.0))
plt.show()

# %% [markdown]
# ## 3. State-Dependent Conductance-Gain Curve & Spontaneous Oscillation Spectrum
#
# Note that the 1st-order `TC–RE` mean-field reduction shifts the spontaneous bursting peak into **theta (~5.86 Hz)**,
# driven by slow `RE` adaptation (`tau_w = 100 ms`), with a dominant **16.6 Hz 3× harmonic just above** the physiological
# **10–15 Hz human sleep spindle band** (shaded gray for comparison; a weaker 10.7 Hz 2× peak sits inside the band). Because the 1st-order mean-field omits explicit T-type
# calcium (`I_T`) bursting, the `gain` curve measures conductance-dependent divisive gain rather than
# true `I_T` burst-vs-tonic amplification.

# %%
ext_grid = np.array([0.5, 1.5, 3.0, 6.0, 10.0], dtype=np.float64)
gain_ach = np.zeros_like(ext_grid)
gain_sleep = np.zeros_like(ext_grid)
for i, ext_hz in enumerate(ext_grid):
    # Longer burn-in (1200 ms) so RE adaptation w equilibrates before the sensory pulse
    r_a = run_tc_re_mosaic("awake_ACh", nu_ext_hz=float(ext_hz), stim_amp_hz=40.0, sim_len_ms=2000.0, t_stim_ms=(1200.0, 1350.0))
    r_s = run_tc_re_mosaic("sleep_control", nu_ext_hz=float(ext_hz), stim_amp_hz=40.0, sim_len_ms=2000.0, t_stim_ms=(1200.0, 1350.0))
    gain_ach[i] = float(r_a["nu_tc"][1200:1500].max() - r_a["nu_tc"][750:1180].mean())
    gain_sleep[i] = float(r_s["nu_tc"][1200:1500].max() - r_s["nu_tc"][750:1180].mean())

# Unstimulated 3.5 s runs (1 s burn-in) for sleep-like theta vs. awake PSD comparison
r_sp0 = run_tc_re_mosaic("sleep_spindle", nu_ext_hz=0.0, stim_amp_hz=0.0, sim_len_ms=3500.0)
r_aw0 = run_tc_re_mosaic("awake_ACh", nu_ext_hz=4.0, stim_amp_hz=0.0, sim_len_ms=3500.0)
f_sp, p_sp, pk_sp = o24.compute_psd_peak(r_sp0["nu_tc"][1000:], fs_hz=1000.0)
f_aw, p_aw, pk_aw = o24.compute_psd_peak(r_aw0["nu_tc"][1000:], fs_hz=1000.0)
sp_std = float(r_sp0["nu_tc"][1000:].std())
aw_std = float(r_aw0["nu_tc"][1000:].std())
sp_lbl = f"{pk_sp:.2f} Hz (theta band; published spindles 10–15 Hz)" if sp_std >= 0.5 else "aperiodic / fixed point"
aw_lbl = f"{pk_aw:.2f} Hz" if aw_std >= 0.5 else "aperiodic / fixed point"
print(f"Unstimulated PSD — Sleep-like osc.: {sp_lbl} (std={sp_std:.2f} Hz) | Awake: {aw_lbl} (std={aw_std:.2f} Hz)")

fig_gain = o24.plot_responsiveness_and_spindle_psd(ext_grid, gain_ach, gain_sleep, f_sp, p_sp, f_aw, p_aw, pk_sp)
plt.show()

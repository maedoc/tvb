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
# # Reproducing Pallavicini et al. (2021): Inhaled DMT EEG Alpha Collapse, `1/f` Flattening & LZC Rise with TVB AdEx Mean-Field Modeling
#
# **Citation**: Pallavicini, C., Cavanna, F., Zamberlan, F., de la Fuente, L. A., Ilksoy, Y., Perl, Y. S., Arias, M., Romero, C., Carhart-Harris, R., Timmermann, C., & Tagliazucchi, E. (2021).
# *Neural and subjective effects of inhaled N,N-dimethyltryptamine in natural settings.*
# **Journal of Psychopharmacology**, 35(4), 406–420.
# DOI: [10.1177/0269881120981384](https://doi.org/10.1177/0269881120981384).
#
# > **License Notice**: The journal manuscript is a SAGE subscription article, so **no manuscript figures are copied or embedded here**. All empirical curves are computed directly from the **CC-BY 4.0** open dataset on Zenodo ([`3992359`](https://zenodo.org/records/3992359)) and plotted alongside original TVB simulations.
#
# ## Biophysical 5-HT2A Mechanism
# Acute inhaled DMT acts predominantly via **5-HT2A receptor agonism**, which partially closes neuronal leak potassium channels ($K^+$ leak blockade). In TVB's second-order Adaptive Exponential (`ZerlautAdaptationSecondOrder`) mean-field model, increasing 5-HT2A gain $s \in [0, 1]$ lowers leak conductance $g_L$, depolarizes resting potentials $(E_{L,e}, E_{L,i})$, attenuates spike-frequency adaptation $b_e$, and increases excitatory tone — driving cortical circuits from a slower, lower-complexity baseline into a flatter `1/f`, high-Lempel–Ziv complexity (LZC) asynchronous-irregular state.
#
# ## Paper vs. Demo Scope
# | Aspect | Pallavicini et al. (2021) | This Demo |
# |---|---|---|
# | Empirical cohort | 35 participants, 24-ch BioSemi EO/EC/DMT EEG + psychometrics | Live Zenodo `3992359` `scales_results.csv` (cohort 5D-ASC) + paired `S32-EC.bdf` & `S32-DMT.bdf` (120 s each via `neuro_io.read_bdf`) |
# | Artifact handling | ICA + visual rejection | Common-average reference + unified 3–40 Hz bandpass + 75th-percentile RMS 4 s epoch mask + per-epoch Welch PSD averaging |
# | TVB model | Empirical analysis only | Whole-brain `ZerlautAdaptationSecondOrder` (`connectivity_76.zip`) + 5-HT2A leak/adaptation modulation + 24-ch `monitors.EEG.from_region_gain` |
# | Metrics | Band power (`δ 1–4, θ 4–8, α 8–12, β 12–30, γ 30–40 Hz` per bioRxiv preprint), LZC, entropy, subjective correlations | Posterior band power (`α 8–12, β 12–30 Hz`; `*Delta` reflects residual `3–4 Hz` post `3–40 Hz` bandpass), matched `detrend_one_over_f` (`3–40 Hz`), `100 Hz`-matched `compute_lzc`, `compute_spectral_entropy` (5 empirical posterior electrodes vs. 5 most posterior simulated spherical sensors) |

# %% [markdown]
# ## 1. Empirical Paired Inhaled-DMT EEG (`S32`: EC vs. DMT) & Psychometric Context
#
# We download `scales_results.csv`, `S32-EC.bdf`, and `S32-DMT.bdf` from Zenodo `3992359` (passing `user_agent="curl/8.5.0"` so Zenodo serves HTTP 200/206 cleanly) and quantify posterior (`Pz, P3, P4, O1, O2`) alpha suppression, `1/f` flattening, and LZC increase.

# %%
import numpy as np
import matplotlib.pyplot as plt
from tvb.datatypes.connectivity import Connectivity
from tvb.simulator import integrators, models, monitors
from tvb.simulator.mosaic import NetworkSet, Simulator, Subnetwork, intra
from tvb.simulator.mosaic.coupling import Linear
from paper_reproductions import pallavicini2021 as pv

ds = pv.load_pallavicini_dataset(max_seconds=120.0, seed=42)
scales = ds["scales"]
emp_ec = pv.analyze_dmt_eeg(ds["ec"])
emp_dmt = pv.analyze_dmt_eeg(ds["dmt"])

print(
    f"Zenodo 3992359 (synthetic={ds['is_synthetic']}): n_scales={int(scales['n_participants'])} | "
    f"S32 5D-ASC Total={scales['s32_5d_total']:.0f} (cohort mean={scales['cohort_5d_mean']:.0f}±{scales['cohort_5d_std']:.0f})"
)
for lbl, sm in (("S32-EC ", emp_ec), ("S32-DMT", emp_dmt)):
    bp = sm["bandpower"]
    print(
        f"  {lbl} (kept {sm['n_epochs_kept']} epochs): 1/f={sm['one_over_f_exp']:.3f} | LZC={sm['lzc']:.3f} | "
        f"SpEnt={sm['spectral_entropy']:.3f} | d={bp['delta']:.3f} t={bp['theta']:.3f} "
        f"a={bp['alpha']:.3f} b={bp['beta']:.3f} g={bp['gamma']:.3f}"
    )

# %% [markdown]
# ## 2. Whole-Brain TVB `ZerlautAdaptationSecondOrder` + 5-HT2A Modulation Sweep
#
# We initialize TVB's `ZerlautAdaptationSecondOrder` at the Goldman et al. (2023) baseline working point on `connectivity_76.zip`, attach a 24-channel BioSemi spherical-proxy `monitors.EEG.from_region_gain` forward operator, and sweep the 5-HT2A agonist parameter $s \in [0, 1]$ modulating $(E_{L,e}, E_{L,i}, g_L, b_e, \nu_{\mathrm{ext}})$.

# %%
conn = Connectivity.from_file("connectivity_76.zip")
conn.configure()
w = np.array(conn.weights, dtype=np.float64)
np.fill_diagonal(w, 0.0)
row_s = w.sum(axis=1, keepdims=True)
w_norm = np.divide(w, row_s, out=np.zeros_like(w), where=row_s > 0)
lengths_mm = 0.5 * (conn.tract_lengths + conn.tract_lengths.T)
np.fill_diagonal(lengths_mm, 0.0)
n_reg = len(w_norm)
eeg_gain, post_sim_idx = pv.build_biosemi24_gain(conn.centres, n_sensors=24, return_posterior_idx=True)
print(f"Matched posterior simulated sensor indices (out of 24): {post_sim_idx.tolist()}")


def run_zerlaut_dmt(s_5ht2a: float, sim_ms: float = 8000.0, burn_ms: float = 2000.0, seed: int = 42):
    """Simulate whole-brain ZerlautAdaptationSecondOrder EEG at 5-HT2A gain *s_5ht2a* in [0, 1]."""
    ext = 0.315e-3 + 0.05e-3 * s_5ht2a
    model = models.ZerlautAdaptationSecondOrder(
        E_L_e=np.full(n_reg, -63.0 + 1.5 * s_5ht2a),
        E_L_i=np.full(n_reg, -65.0 + 0.3 * s_5ht2a),
        g_L=np.full(n_reg, 10.0 - 0.5 * s_5ht2a),
        a_e=np.full(n_reg, 0.0),
        b_e=np.full(n_reg, 60.0 - 45.0 * s_5ht2a),
        a_i=np.full(n_reg, 0.0),
        b_i=np.full(n_reg, 0.0),
        tau_w_e=np.full(n_reg, 500.0),
        tau_w_i=np.full(n_reg, 1.0),
        T=np.full(n_reg, 20.0),
        external_input_ex_ex=np.full(n_reg, ext),
        external_input_ex_in=np.full(n_reg, 0.0),
        external_input_in_ex=np.full(n_reg, ext),
        external_input_in_in=np.full(n_reg, 0.0),
        K_ext_e=np.full(n_reg, 400),
        K_ext_i=np.full(n_reg, 0),
        weight_noise=np.full(n_reg, 1e-4),
        tau_OU=np.full(n_reg, 5.0),
    )
    sn = Subnetwork(
        name="cortex",
        model=model,
        scheme=integrators.HeunStochastic(
            dt=0.5,
            noise=integrators.noise.Additive(
                nsig=np.array([[0.0], [0.0], [0.0], [0.0], [0.0], [0.0], [0.0], [1.0]]),
                noise_seed=seed,
            ),
        ),
        nnodes=n_reg,
    )
    sn.projections = [intra(sn, "E", "E", weights=w_norm, lengths=lengths_mm, cv=4.0, coupling=Linear(a=0.008))]
    mon_eeg = monitors.EEG.from_region_gain(eeg_gain, period=4.0, variables_of_interest=[0])
    sim = Simulator(
        nets=NetworkSet(subnets=[sn]).configure(),
        monitors=[mon_eeg],
        simulation_length=sim_ms,
        backend="cpp",
    ).configure()
    t_ms, y_out = sim.run()[0]
    fs_sim = 1000.0 / float(np.median(np.diff(t_ms)))
    keep = t_ms >= burn_ms
    return np.asarray(y_out[keep, 0, :, 0], dtype=np.float64), fs_sim


s_vals = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float64)
sweep_metrics = []
for idx, s_val in enumerate(s_vals):
    eeg_t_ch, fs_sim = run_zerlaut_dmt(float(s_val), seed=42 + idx)
    sm = pv.analyze_tvb_eeg(eeg_t_ch, fs_sim, fit_range=(3.0, 40.0), channel_idx=post_sim_idx)
    sweep_metrics.append(sm)
    bp = sm["bandpower"]
    print(
        f"  TVB s={s_val:.2f}: 1/f={sm['one_over_f_exp']:.3f} | LZC={sm['lzc']:.3f} | "
        f"SpEnt={sm['spectral_entropy']:.3f} | d={bp['delta']:.2f} t={bp['theta']:.2f} "
        f"a={bp['alpha']:.2f} b={bp['beta']:.2f}"
    )

fig = pv.plot_pallavicini_results(emp_ec, emp_dmt, scales, s_vals, sweep_metrics, is_synthetic=bool(ds["is_synthetic"]))
plt.show()

# %% [markdown]
# ## 3. Key Findings & Modeling Caveat
# - Empirical `S32` inhaled DMT EEG (unified `3–40 Hz` bandpass aligned with the `1/f` fit range, 22 matched
#   RMS-cleaned 4 s epochs, per-epoch Welch PSD averaging) suppresses the `0.6/2.1 Hz` blink/drift skirt while preserving
#   posterior alpha collapse (`8–12 Hz`: `0.192 → 0.132`, **−31%**), residual `3–4 Hz` delta increase (`0.114 → 0.197`),
#   5-posterior-channel `3–40 Hz` `1/f` log-log slope flattening (`-1.808 → -1.399`, **+0.409**), and higher `100 Hz`-matched LZC (`0.858 → 0.905`, **+0.047**).
# - TVB's `ZerlautAdaptationSecondOrder` 5-HT2A leak-blockade sweep (averaged across 5 matched posterior spherical
#   sensors) reproduces the **qualitative direction** of `3–40 Hz` `1/f` flattening and LZC surge as the cortical network
#   shifts from adapted low-activity fluctuations into high-entropy asynchronous dynamics (note `s` co-varies 5 parameters:
#   `b_e`, `ext`, `E_L_e`, `E_L_i`, `g_L`, overshooting empirical magnitudes).
# - **Caveat**: Single-population firing-rate readout in `ZerlautAdaptationSecondOrder` lacks an isolated narrowband
#   posterior alpha generator (unlike a corticothalamic or Jansen–Rit loop). Consequently, **delta decreases (`0.27 → 0.02`),
#   beta surges (`0.12 → 0.60`), and `SpEnt` rises (`0.67 → 0.83`, with a slight dip to `0.66` at `s = 0.25`)** (while `alpha` varies non-monotonically across `0.12 → 0.10 → 0.19 → 0.26 → 0.20` at `100 Hz` resampling via `resample_poly(x, 2, 5)`), even
#   as `1/f` flattening (`-2.48 → -0.98`) and `100 Hz`-matched LZC (`0.56 → 0.92`) match the empirical DMT direction (note: minor run-to-run variation arises from stochastic `ZerlautAdaptationSecondOrder` noise).

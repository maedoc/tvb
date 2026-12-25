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
# # Reproducing Grabot et al. (2025): Visual Cortical Traveling Waves with Simultaneous MEG–EEG Forward Modeling
#
# **Citation**: Grabot, L., Merholz, G., Winawer, J. A., Heeger, D. J., & Dugué, L. (2025).
# *Traveling waves in the human visual cortex: An MEG-EEG model-based approach.*
# **PLOS Computational Biology**, 21(4), e1013007.
# DOI: [10.1371/journal.pcbi.1013007](https://doi.org/10.1371/journal.pcbi.1013007)
# (**CC-BY 4.0** paper; **CC-BY 4.0** Zenodo archive [`13968952`](https://zenodo.org/records/13968952)).
#
# ## Biophysical Approach & Cortical Magnification
# Following Horton & Hoyt (1991) and `2_code_toolbox/wavesmodel/toolbox/simulation.py`, visual eccentricity $x$ (in degrees of visual angle) maps onto cortical distance (in mm) along early visual cortex (V1):
#
# $$d_{\mathrm{cort}}(x) = \operatorname{sign}(x)\,\frac{17.3\,|x|}{|x| + 0.75}.$$
#
# We place a coupled 5 Hz oscillatory patch on TVB's folded `cortex_16384` bilateral V1 surface (`lV1` + `rV1` vertices ordered posterior → anterior), wire directed delayed `intra` projections to generate **traveling-out** (fovea → periphery), **traveling-in** (periphery → fovea), and **standing** waves, and observe them **simultaneously** through TVB's `monitors.EEG.from_region_gain` (62 clean EEG channels) and `monitors.MEG.from_region_gain` (248 clean MEG channels).
#
# ## Paper vs. Demo Scope
# | Aspect | Grabot et al. (2025) | This Demo |
# |---|---|---|
# | Empirical data | 19-subject simultaneous MEG (mag+grad) + EEG + pRF FreeSurfer (~28 GB raw) | Live Zenodo `13968952` `2_code_toolbox.zip` (431 KB) + `Pipeline6_*_R2.csv` fetched via HTTP Range from `1_code_figures.zip` |
# | Cortical geometry | Subject-specific retinotopic V1–V3 pRF surfaces | TVB bundled `cortex_16384.zip` bilateral `lV1` + `rV1` patch (32 eccentricity-ordered vertices; ~184 mm surface arc span vs. 9.2 mm Horton–Hoyt `cort_eccen_mm`, uniform 12 mm coupling lengths) |
# | Wave generator | Analytic retinotopic sinusoids (`TRAV_OUT`, `TRAV_IN`, `STANDING`) | TVB `ExprModel.from_equations` (5 Hz Hopf-like oscillators) with delayed directed `intra` projections |
# | Forward operators | Subject MEG (mag+grad) + EEG BEM leadfields | Simultaneous TVB `monitors.EEG.from_region_gain` (62-ch) + `monitors.MEG.from_region_gain` (248-ch; dimensionless scaled leadfield `std ≈ 2.4e-6`) |
# | Evaluation metric | Complex cross-condition $R^2$ & frequency specificity (Figs. 4–5) | Identical mean-centered complex Pearson $R^2$ (`numpy.corrcoef` equivalent) confusion matrix + discriminability index $D = \overline{R^2_{\mathrm{diag}}} - \overline{R^2_{\mathrm{off}}}$ + adjacent-ring circular phase-gradient speed (`Δφ`, `mm/s`, guarded for `|Δφ| < 0.05 rad`) |

# %% [markdown]
# ## 1. Empirical V1 Wave Model-Comparison Data (Zenodo `13968952`)
#
# We download `2_code_toolbox.zip` and extract the two compact empirical model-comparison CSV tables directly from `1_code_figures.zip` using HTTP Range requests (`neuro_io.fetch_remote_zip_member`) — avoiding the 22 MB full archive and 28 GB raw dataset.

# %%
import numpy as np
import matplotlib.pyplot as plt
from tvb.simulator import integrators, monitors
from tvb.simulator.models.expr_model import ExprModel
from tvb.simulator.mosaic import NetworkSet, Simulator, Subnetwork, intra
from tvb.simulator.mosaic.coupling import Linear
from paper_reproductions import grabot2025 as gr

ds = gr.load_grabot_dataset(seed=42)
print(
    f"Loaded Grabot (2025): n_subjects={ds['n_subjects']} | "
    f"toolbox cort_eccen_mm={ds['toolbox_has_cort_eccen']} | synthetic={ds['is_synthetic']}"
)
for ch in ("m", "g", "e"):
    mat = ds["cond_r2_mean"][ch]
    print(
        f"  Empirical {gr.CHAN_LABELS[ch]:8s} diag R²="
        f"{np.diag(mat).round(3).tolist()} | D={gr.discriminability_index(mat):+.3f}"
    )

fig_emp = gr.plot_empirical_grabot(ds)
plt.show()

# %% [markdown]
# ## 2. Simultaneous TVB `monitors.EEG` + `monitors.MEG` Forward Simulation on `cortex_16384`
#
# We extract bilateral V1 (`lV1`, `rV1`) vertices from TVB's `cortex_16384.zip` paired with `projection_eeg_62_surface_16k.mat` (62 clean channels) and `projection_meg_276_surface_16k.npy` (248 finite channels after excluding 28 NaN reference/bad rows).

# %%
patch = gr.build_v1_cortex_patch(n_rings=16)
n_v = len(patch["patch_idx"])
n_rings = int(patch["n_rings"])
print(
    f"Bilateral V1 patch: {n_v} vertices (from {int(patch['n_v1_total'])} V1 vertices) | "
    f"surface ring arc span={float(patch['ring_arc_mm']):.1f} mm (median step={float(patch['ring_step_median_mm']):.1f} mm) "
    f"vs. Horton–Hoyt cort_eccen_mm span={float(patch['ecc_span_mm']):.1f} mm | "
    f"EEG gain={patch['eeg_gain'].shape} | MEG gain={patch['meg_gain'].shape}"
)

V1WaveOsc = ExprModel.from_equations(
    "V1WaveOsc",
    state_vars=["x", "y"],
    params={"omega": 2.0 * np.pi * 5.0 / 1000.0, "mu": 0.30, "drive": 0.0},
    equations={
        "x": "(mu - x*x - y*y)*x - omega*y + c_0 + drive",
        "y": "(mu - x*x - y*y)*y + omega*x",
    },
    cvar=[0],
    voi=["x"],
)


def run_v1_wave(mode: str, cv_m_s: float = 0.6, sim_ms: float = 3000.0, burn_ms: float = 1000.0, seed: int = 42):
    """Simulate a V1 wave mode and record simultaneous source, EEG-62, and MEG-248 signals."""
    weights, lengths = gr.build_wave_mode_weights(mode, n_rings=n_rings)
    cv_eff = cv_m_s if mode != "STANDING" else 2.5
    model = V1WaveOsc(
        omega=np.full(n_v, 2.0 * np.pi * 5.0 / 1000.0),
        mu=np.full(n_v, 0.30),
        drive=np.zeros(n_v),
    )
    sn = Subnetwork(
        name="v1_patch",
        model=model,
        scheme=integrators.EulerStochastic(
            dt=1.0,
            noise=integrators.noise.Additive(nsig=np.array([[0.005], [0.0]]), noise_seed=seed),
        ),
        nnodes=n_v,
    )
    sn.projections = [intra(sn, "x", "x", weights=weights, lengths=lengths, cv=cv_eff, coupling=Linear(a=0.018))]
    mon_eeg = monitors.EEG.from_region_gain(patch["eeg_gain"], period=10.0, variables_of_interest=[0])
    mon_meg = monitors.MEG.from_region_gain(patch["meg_gain"], period=10.0, variables_of_interest=[0])
    mon_src = monitors.TemporalAverage(period=10.0, variables_of_interest=np.array([0]))
    sim = Simulator(
        nets=NetworkSet(subnets=[sn]).configure(),
        monitors=[mon_eeg, mon_meg, mon_src],
        simulation_length=sim_ms,
        backend="cpp",
    ).configure()
    ic = np.zeros((2, n_v, 1), dtype=np.float32)
    ic[0, :, 0] = 0.5
    (t_e, y_e), (_, y_m), (_, y_s) = sim.run(initial_conditions=[ic])
    keep = t_e >= burn_ms
    t_s = np.asarray(t_e[keep], dtype=np.float64) / 1000.0
    eeg_ts = np.asarray(y_e[keep, 0, :, 0], dtype=np.float64).T
    meg_ts = np.asarray(y_m[keep, 0, :, 0], dtype=np.float64).T
    src_ts = np.asarray(y_s[keep, 0, :, 0], dtype=np.float64)
    return t_s, eeg_ts, meg_ts, src_ts


# Average confusion matrices across 3 seeds to reduce single-seed STANDING drift asymmetry.
seeds_cm = (42, 43, 44)
sim_eeg_mats, sim_meg_mats, sim_comb_mats = [], [], []
for s_idx, seed_val in enumerate(seeds_cm):
    pe_s, pm_s, pc_s = {}, {}, {}
    for mode in gr.WAVE_MODES:
        t_s, eeg_ts, meg_ts, src_ts = run_v1_wave(mode, cv_m_s=0.6, seed=seed_val)
        ce = gr.complex_sensor_vector(eeg_ts, t_s, freq_hz=5.0)
        cm = gr.complex_sensor_vector(meg_ts, t_s, freq_hz=5.0)
        pe_s[mode] = ce
        pm_s[mode] = cm
        pc_s[mode] = np.concatenate([ce / np.linalg.norm(ce), cm / np.linalg.norm(cm)])
        if s_idx == 0:
            pw = gr.measure_source_wave_direction(src_ts[:, :n_rings], dt_s=0.01, ecc_mm=patch["ecc_mm"][:n_rings])
            v_str = (
                f"{pw['velocity_x']:+.1f} mm/s (ecc scale; paper stim 100 mm/s)"
                if np.isfinite(pw["velocity_x"])
                else "n/a (standing, |Δφ| < 0.05 rad)"
            )
            print(
                f"  {mode:8s} (seed {seed_val}): Δφ={pw['dphi_rad']:+.3f} rad/ring, "
                f"coh={pw['coherence']:.2f}, v_x={v_str}"
            )
    sim_eeg_mats.append(gr.compute_confusion_matrix(pe_s))
    sim_meg_mats.append(gr.compute_confusion_matrix(pm_s))
    sim_comb_mats.append(gr.compute_confusion_matrix(pc_s))

sim_eeg_mat = np.mean(sim_eeg_mats, axis=0)
sim_meg_mat = np.mean(sim_meg_mats, axis=0)
sim_comb_mat = np.mean(sim_comb_mats, axis=0)
print(
    f"3-seed mean sensor discriminability D: EEG-62={gr.discriminability_index(sim_eeg_mat):+.3f} | "
    f"MEG-248={gr.discriminability_index(sim_meg_mat):+.3f} | "
    f"Combined={gr.discriminability_index(sim_comb_mat):+.3f}"
)

# %% [markdown]
# ## 3. Conduction-Velocity Sweep: When Do MEG and EEG Disambiguate Wave Topologies?
#
# Sweeping axonal conduction velocity (`cv = 0.4–1.6 m/s`) modulates the cortical phase gradient across V1 eccentricity rings. Averaging `EEG-62`, `MEG-248`, and `Combined` (at `cv = 0.6 m/s`) over the identical 3-seed set `seeds_cm = (42, 43, 44)` and `3000 ms` (`1000 ms` burn-in) window keeps Panel 4 apples-to-apples; because this idealized V1 patch has minimal sensor noise, simulated discriminability (`D ≈ 0.40–0.55`) remains substantially higher than empirical `n = 19` MEG/EEG (`D ≈ 0.06–0.11`) and varies non-monotonically with `cv` due to phase-wrap interference along the folded calcarine strip. Note that `TRAV_OUT`/`TRAV_IN` speeds (`8.8–11.2 mm/s` on the `9.2 mm` Horton–Hoyt `ecc_mm` scale, corresponding to `~176–224 mm/s` on the `184 mm` physical ring arc) are reported alongside the paper's `0.1 m/s = 100 mm/s` stimulus speed.

# %%
cvs = np.array([0.4, 0.6, 0.9, 1.2, 1.6], dtype=np.float64)
disc_eeg = np.zeros(len(cvs))
disc_meg = np.zeros(len(cvs))
for idx, cv_val in enumerate(cvs):
    if np.isclose(cv_val, 0.6):
        disc_eeg[idx] = gr.discriminability_index(sim_eeg_mat)
        disc_meg[idx] = gr.discriminability_index(sim_meg_mat)
    else:
        eeg_mats_i, meg_mats_i = [], []
        for seed_val in seeds_cm:
            pe_i, pm_i = {}, {}
            for mode in gr.WAVE_MODES:
                t_s, eeg_ts, meg_ts, _ = run_v1_wave(
                    mode, cv_m_s=float(cv_val), sim_ms=3000.0, burn_ms=1000.0, seed=seed_val
                )
                pe_i[mode] = gr.complex_sensor_vector(eeg_ts, t_s, freq_hz=5.0)
                pm_i[mode] = gr.complex_sensor_vector(meg_ts, t_s, freq_hz=5.0)
            eeg_mats_i.append(gr.compute_confusion_matrix(pe_i))
            meg_mats_i.append(gr.compute_confusion_matrix(pm_i))
        disc_eeg[idx] = gr.discriminability_index(np.mean(eeg_mats_i, axis=0))
        disc_meg[idx] = gr.discriminability_index(np.mean(meg_mats_i, axis=0))
    print(f"  cv={cv_val:.1f} m/s -> D_EEG={disc_eeg[idx]:+.3f}, D_MEG={disc_meg[idx]:+.3f}")

fig_tvb = gr.plot_tvb_dual_meeg(
    patch,
    sim_eeg_mat,
    sim_meg_mat,
    sim_comb_mat,
    cvs,
    disc_eeg,
    disc_meg,
    ds["cond_r2_mean"],
)
plt.show()

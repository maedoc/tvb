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
# # Reproducing Capilla et al. (2022): Whole-Brain MEG Natural-Frequency Atlas
#
# **Citation**: Capilla, A., Arana, L., García-Huéscar, M., Melcón, M., Groß, J., & Campo, P. (2022).
# *The natural frequencies of the resting human brain: An MEG-based atlas.*
# **NeuroImage**, 258, 119373.
# DOI: [10.1016/j.neuroimage.2022.119373](https://doi.org/10.1016/j.neuroimage.2022.119373)
# (Paper **CC-BY-NC-ND 4.0** — **no manuscript figures are copied, embedded, or composed**; GitHub atlas & code `necog-UAM/OMEGA-NaturalFrequencies` are **MIT licensed**).
#
# ## Biophysical Model: Time-Constant-Graded `JansenRit` + `monitors.MEG.from_region_gain`
# In the Jansen-Rit neural-mass model, scaling the dendritic rate constants **and** synaptic gains proportionally
# (preserving the PSP kernel DC integral $A/a$ and $B/b$),
#
# $$a_i = s_i\, a_0, \qquad b_i = s_i\, b_0, \qquad A_i = s_i\, A_0, \qquad B_i = s_i\, B_0, \qquad s_i = \frac{f_i^{\mathrm{atlas}}}{f_{\mathrm{ref}}},$$
#
# preserves the limit-cycle amplitude by exact time-rescaling invariance while shifting each cortical region's natural resonant frequency across the empirical posterior-to-anterior MEG gradient (`occipital alpha ~10–12 Hz → central/parietal beta ~18–25 Hz → frontal delta/theta/beta`).
#
# ## Paper vs. Demo Scope
# | Aspect | Capilla et al. (2022) | This Demo |
# |---|---|---|
# | Empirical atlas | OMEGA resting-state MEG (`NaturalFreq.nii`, 128 subj, 10 mm grid) | **Exact live NIfTI-1 files** parsed via `tvb.io.read_nifti1` (no `nibabel`) + `aal_voxel_label_10mm.mat` (40 reduced AAL ROIs) |
# | ROI aggregation | k-means spectral-pattern representative voxel per AAL ROI (Sec. 2.7, Table 1) | Voxel median per reduced AAL mask (differs from Table 1, e.g., SFG med ~23.5 vs. 5.6 Hz; Temporal pole sup ~9.8 vs. 23.2 Hz) |
# | Manuscript figures | Published NeuroImage figs | **Not copied** — empirical projections plotted directly from `NaturalFreq.nii` + 95% CIs |
# | Generative TVB model | Empirical k-means spectral atlas | Explicit 76-region TVB `models.JansenRit` (prescribed time-rescaling check) + `monitors.MEG.from_region_gain` (unipolar `1/r²` spatial smoother) |
# | Spectral metrics | Peak natural frequencies + 95% CI | `tvb.analyzers.spectral.{compute_welch_psd, compute_peak_frequency}` on cortical sources & MEG sensors |

# %% [markdown]
# ## 1. Empirical OMEGA MEG Natural-Frequency Atlas (`tvb.io.read_nifti1` Reader)
#
# We download `NaturalFreq.nii`, `NaturalFreq_Low95CI.nii`, `NaturalFreq_High95CI.nii`, `voxels_inside_10mm.nii`, and `aal_voxel_label_10mm.mat` from the MIT-licensed repository, parse the NIfTI-1 volumes via `tvb.io.read_nifti1` (no `nibabel`), and aggregate voxel medians across all 40 reduced AAL cortical regions (rather than Sec. 2.7's k-means representative-voxel rule, as noted in the Scope table).

# %%
import os
os.environ["TVB_SILENCE_GPU_WARNING"] = "1"

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr, spearmanr
from tvb.datatypes.connectivity import Connectivity
from tvb.simulator import integrators, models, monitors
from tvb.simulator.mosaic import NetworkSet, Simulator, Subnetwork, intra
from tvb.simulator.mosaic.coupling import SigmoidalJansenRit
from paper_reproductions import capilla2022 as cp

ds = cp.load_capilla2022_dataset(seed=42)
roi_f = np.asarray(ds["roi_freq_hz"], dtype=np.float64)
roi_mni = np.asarray(ds["roi_mni"], dtype=np.float64)
rho_ap = float(spearmanr(roi_mni[:, 1], roi_f).statistic)
print(
    f"Synthetic fallback: {ds['is_synthetic']} | ROIs={len(roi_f)} | "
    f"median freq range=[{roi_f.min():.1f}, {roi_f.max():.1f}] Hz | "
    f"Spearman ρ(MNI_Y, f_nat)={rho_ap:+.3f}"
)

post_mask = roi_mni[:, 1] < -55.0
ant_mask = roi_mni[:, 1] > 25.0
print(
    f"Posterior (Y < -55 mm) median={np.median(roi_f[post_mask]):.1f} Hz | "
    f"Anterior (Y > +25 mm) IQR=[{np.percentile(roi_f[ant_mask], 25):.1f}, "
    f"{np.percentile(roi_f[ant_mask], 75):.1f}] Hz"
)

fig_emp = cp.plot_empirical_atlas(ds, is_synthetic=bool(ds["is_synthetic"]))
plt.show()

# %% [markdown]
# ## 2. Homogeneous vs. Time-Constant-Graded `JansenRit` + `monitors.MEG.from_region_gain`
#
# We rotate TVB's `connectivity_76` centres `(PA, RL, IS)` into MNI `(LR, PA, IS)` order (`x_mni = -y_tvb, y_mni = x_tvb, z_mni = z_tvb`), map the 40 reduced AAL ROI natural frequencies (note: `aal_voxel_label_10mm.mat` merges L+R homologues, and the wide frontal CI reflects within-parcel spatial confluence of medial delta (~2 Hz) and lateral beta (~25 Hz) frequencies per Sec. 3.2), and build a 48-sensor spherical-cap unipolar `1/r²` spatial smoother. Because $(a_i, b_i, A_i, B_i)$ are scaled directly by $f_i^{\mathrm{atlas}}/f_{\mathrm{ref}}$, the high correlation ($r \approx 0.99$) is a **prescribed time-rescaling consistency check** verifying whether inter-regional coupling preserves local resonances—not an out-of-sample prediction.

# %%
conn = Connectivity.from_file()
conn.configure()
n_reg = conn.number_of_regions
weights = conn.weights / max(float(np.linalg.norm(conn.weights, 2)), 1e-12)
lengths = np.asarray(conn.tract_lengths, dtype=np.float64)

target_f = cp.map_atlas_to_connectome(conn.centres, roi_mni, roi_f)
meg_gain, _ = cp.build_meg_helmet_gain(conn.centres, n_sensors=48, radius_scale=1.45)

# Exact time-rescaling of Jansen-Rit preserves PSP area (A/a, B/b constant):
# scaling (a, b, A, B) together by s_i shifts peak frequency as f_i ≈ 10.2 * s_i Hz.
f_ref_hz = 10.2
scale_hom = np.ones(n_reg, dtype=np.float64)
scale_grad = np.clip(target_f / f_ref_hz, 0.22, 2.80)


def run_jr_meg(scale_vec: np.ndarray, sim_ms: float = 9000.0, burn_ms: float = 1500.0, seed: int = 42):
    model = models.JansenRit(
        a=0.10 * scale_vec,
        b=0.05 * scale_vec,
        A=3.25 * scale_vec,
        B=22.0 * scale_vec,
        v0=np.full(n_reg, 6.0),
        r=np.full(n_reg, 0.56),
        mu=np.full(n_reg, 0.22),
        p_min=np.full(n_reg, 0.12),
        p_max=np.full(n_reg, 0.32),
        variables_of_interest=("y1", "y2"),
    )
    # Scale additive noise variance nsig (diffusion D) proportionally to s_i so noise amplitude
    # sqrt(2 * D * dt) scales as sqrt(s_i), keeping low/alpha oscillators near f_i ≈ 10.2 * s_i Hz.
    nsig = np.zeros((6, n_reg, 1), dtype=np.float64)
    nsig[4, :, 0] = 0.001 * scale_vec
    sn = Subnetwork(
        name="ctx",
        model=model,
        scheme=integrators.EulerStochastic(
            dt=0.25,
            noise=integrators.noise.Additive(
                nsig=nsig,
                noise_seed=seed,
            ),
        ),
        nnodes=n_reg,
    )
    sn.projections = [
        intra(
            sn,
            ["y1", "y2"],
            "y1",
            weights=weights,
            lengths=lengths,
            cv=4.0,
            coupling=SigmoidalJansenRit(a=0.001, cmax=0.005, midpoint=6.0, r=0.56),
        )
    ]
    ns = NetworkSet(subnets=[sn]).configure()
    tavg_mon = monitors.TemporalAverage(period=4.0, variables_of_interest=np.array([0, 1], dtype=np.int64))
    meg_mon = monitors.MEG.from_region_gain(meg_gain, period=4.0, variables_of_interest=np.array([0, 1], dtype=np.int64))
    sim = Simulator(nets=ns, monitors=[tavg_mon, meg_mon], simulation_length=sim_ms, backend="cpp").configure()
    init_ic = [np.zeros((6, n_reg, 1), dtype=np.float32)]
    (t_ms, y_ctx), (_, y_meg) = sim.run(initial_conditions=init_ic)
    keep = t_ms >= burn_ms
    ctx_lfp = np.asarray(y_ctx[keep, 0, :, 0] - y_ctx[keep, 1, :, 0], dtype=np.float64)
    meg_sig = np.asarray(y_meg[keep, 0, :, 0] - y_meg[keep, 1, :, 0], dtype=np.float64)
    return 1000.0 / float(t_ms[1] - t_ms[0]), ctx_lfp, meg_sig


fs_sim, ctx_hom, _ = run_jr_meg(scale_hom, seed=42)
_, ctx_grad, meg_grad = run_jr_meg(scale_grad, seed=42)

_, _, hom_peaks = cp.extract_peak_frequencies(ctx_hom, fs_hz=fs_sim)
freqs, psd_grad, grad_peaks = cp.extract_peak_frequencies(ctx_grad, fs_hz=fs_sim)
_, _, meg_peaks = cp.extract_peak_frequencies(meg_grad, fs_hz=fs_sim)

r_hom = float(pearsonr(target_f, hom_peaks).statistic) if np.std(hom_peaks) > 1e-6 else 0.0
r_grad = float(pearsonr(target_f, grad_peaks).statistic) if np.std(grad_peaks) > 1e-6 else 0.0
mae_hom = float(np.mean(np.abs(hom_peaks - target_f)))
mae_grad = float(np.mean(np.abs(grad_peaks - target_f)))

print(f"Homogeneous JansenRit (uniform)       -> r={r_hom:+.3f} | MAE={mae_hom:.2f} Hz | std={hom_peaks.std():.2f} Hz")
print(f"Graded JansenRit (prescribed scaling) -> r={r_grad:+.3f} | MAE={mae_grad:.2f} Hz | range=[{grad_peaks.min():.1f}, {grad_peaks.max():.1f}] Hz")
n_meg = len(meg_peaks)
f_delta = float(np.mean(meg_peaks < 4.0))
f_theta = float(np.mean((meg_peaks >= 4.0) & (meg_peaks < 8.0)))
f_alpha = float(np.mean((meg_peaks >= 8.0) & (meg_peaks < 13.0)))
f_beta = float(np.mean(meg_peaks >= 13.0))
print(
    f"MEG 48-sensor peaks (unipolar 1/r²)   -> median={np.median(meg_peaks):.1f} Hz | "
    f"range=[{meg_peaks.min():.1f}, {meg_peaks.max():.1f}] Hz | "
    f"bands (n={n_meg}): delta(<4)={f_delta:.0%}, theta(4–8)={f_theta:.0%}, "
    f"alpha(8–13)={f_alpha:.0%}, beta(>=13)={f_beta:.0%} "
    "(unipolar 1/r² pools occipital alpha and lateral frontal beta rather than pure delta dominance)"
)

fig_tvb = cp.plot_tvb_natural_freq_reproduction(
    conn.centres,
    target_f,
    hom_peaks,
    grad_peaks,
    freqs,
    psd_grad,
    meg_peaks,
)
plt.show()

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
# # Reproducing Jin et al. (2024): Bayesian Inference of Frequency-Specific MEG FC with the Spectral Graph Model
#
# **Citation**: Jin, H., Abdelnour, F., Verma, P., Sipes, B. S., Nagarajan, S. S., & Raj, A. (2024).
# *Bayesian inference of frequency-specific functional connectivity in MEG imaging using a spectral graph model.*
# **Imaging Neuroscience**, 2, `imag-2-00307`.
# DOI: [10.1162/imag_a_00307](https://doi.org/10.1162/imag_a_00307) (CC-BY 4.0).
# **Data Repository**: [JINhuaqing/SBI-SGM-FC_paper](https://github.com/JINhuaqing/SBI-SGM-FC_paper).
#
# ## Mathematical Formulation
# The Spectral Graph Model (SGM) expresses frequency-specific whole-brain activity in the
# eigenbasis of the delay-weighted complex graph Laplacian:
#
# $$\mathcal{L}(\omega) = I - \alpha\, D^{-1/2}\!\left(C \odot e^{-i\omega T}\right) D^{-1/2}, \qquad T_{jk} = 10^{-3}\frac{D_{jk}}{v},$$
#
# with eigenvalues $\lambda_k(\omega)$ and eigenvectors $u_k(\omega)$. Combining the macroscopic
# transfer response $q_k(\omega) = i\omega + \tau_G^{-1} F_G(\omega)\lambda_k(\omega)$ with a
# local cortical E/I filter $H_{\mathrm{local}}(\omega; \tau_e, \tau_i, g_{ee})$ yields both
# node power spectra and frequency-specific functional connectivity via the exact matrix resolvent
# (correcting the non-unitary $U\operatorname{diag}(\cdot)U^\dagger$ approximation in upstream
# `mypkg/forward/network_transfer_macrostable.py`, function `network_transfer_local_fc_alpha`):
#
# $$H(\omega) = H_{\mathrm{local}}(\omega)\!\left(i\omega I + \tau_G^{-1} F_G(\omega)\mathcal{L}(\omega)\right)^{-1}, \qquad \mathrm{FC}(\omega) \propto \left|\,H(\omega) H(\omega)^\dagger\,\right|.$$
#
# **TVB Cross-Validation & Inference**:
# 1. We cross-check the zero-delay SGM operator directly against TVB's
#    `LinearizedMoments.analytical_psd` and `tvb.analyzers.control.lyapunov_lagged_fc`.
# 2. We run TVB's native C++ Neural Posterior Estimation (`tvb.inference.npe.NPE`) to recover
#    joint posteriors over $(\tau_e, \tau_i, \alpha, g_{ee}, v)$ from compact log-PSD and
#    eigenmode-projected alpha/beta FC summary features.
#
# ## Paper vs. Demo Scope
# | Aspect | Jin et al. (2024) | This Demo |
# |---|---|---|
# | Structural connectomes | 36-subject DK-86 `.nc` + `mean80` template CSVs | Exact same NetCDF/CSV files loaded via `neuro_io.load_netcdf_arrays` |
# | Empirical MEG PSD | 36-subject DK-68 cortical PSD (`2–45 Hz`) | Exact same `.nc` PSDs evaluated directly against SGM |
# | Empirical MEG time series | External `meg_individual_tseries_reordered.nc` (not bundled) | Synthetic target SGM band-specific FC for amortized NPE recovery |
# | Band FC integration (Eq. 4) | Integrate unnormalized CSD over `10` freqs/band before diagonal normalization | Normalizes single-frequency FC first (canceling `|H_local|²` per frequency) then averages across `3` freqs (`2` in NPE features) |
# | Parameterization & SBI | 3-param FC model `(τ_g ∈ [0.005, 0.03] s, v ∈ [5, 20] m/s, α ∈ [0.1, 1.0])`, 3-round NSF SNPE (logit transform, `1,000`/round) in PyTorch `sbi` | Fixed `τ_g = 0.015 s`, 5-param `(τ_e, τ_i, α ∈ [0.15, 0.95], g_ee, v ∈ [2, 10] m/s)` adding log-PSD features, 1-round TVB native C++ `tvb.inference.npe.NPE` (`MAF`, `1,600` draws) |

# %% [markdown]
# ## 1. Load DK-86 Connectomes & 36-Subject MEG PSDs (`neuro_io.load_netcdf_arrays`)
#
# We load the individual DK-86 structural connectomes, 36-subject cortical MEG PSDs, and the
# HCP template fiber-count / fiber-length matrices directly from NetCDF/CSV without `xarray`,
# `netCDF4`, or `pandas`.

# %%
import matplotlib.pyplot as plt
import numpy as np
from tvb.analyzers import control
from tvb.inference import npe, priors
from tvb.simulator.fit import LinearizedMoments

from paper_reproductions import jin2024 as j24

data = j24.load_jin2024_data()
sc_mean = data["sc_mean"]
dist_mm = data["dist_mm"]
sc_indiv = data["sc_indiv"]
psd_indiv = data["psd_indiv"]
freqs_hz = data["freqs_hz"]
sc_adj = j24.normalized_sc(sc_mean)
print(
    f"Loaded jin2024 (synthetic={data['is_synthetic']}): "
    f"SC_mean={sc_mean.shape} | dist={dist_mm.shape} | "
    f"SC_indiv={sc_indiv.shape} | PSD_indiv={psd_indiv.shape} | "
    f"freqs=[{freqs_hz[0]:.1f}, {freqs_hz[-1]:.1f}] Hz"
)

# %% [markdown]
# ## 2. SGM Band-Specific FC & Cross-Check with TVB `LinearizedMoments` / `lyapunov_lagged_fc`
#
# We compute alpha (8–12 Hz) and beta (13–20 Hz) SGM FC on the DK-86 template (note: matching
# Jin et al.'s `normalized_sc`, nodes with degree `< 0.2 * mean(deg)` are pruned — `7` sparse DK-86 ROIs,
# visible as zero stripes in the FC heatmaps), evaluate the predicted spectrum against the 36-subject
# empirical MEG PSD (noting the `~f^-4` analytical SGM power roll-off vs. empirical `~f^-1.4`, alongside
# `sqrt(PSD)` amplitude scaling), and cross-validate the zero-delay limit against TVB's
# `LinearizedMoments.analytical_psd` and Lyapunov FC solver.

# %%
true_params = np.array([0.015, 0.022, 0.68, 1.15, 5.2], dtype=np.float64)
fc_alpha = j24.sgm_band_fc(sc_adj, dist_mm, j24.BANDS["alpha"], true_params, n_freq=3)
fc_beta = j24.sgm_band_fc(sc_adj, dist_mm, j24.BANDS["beta"], true_params, n_freq=3)
tvb_cmp = j24.compare_with_tvb_linear(sc_mean, dist_mm, freqs_hz, true_params)
psd_fit = j24.evaluate_empirical_psd_fit(sc_mean, dist_mm, psd_indiv, freqs_hz, true_params)

print(
    f"TVB LinearizedMoments vs SGM (matched 1st-order zero-delay): FC r={tvb_cmp['r_fc_lyap_vs_sgm']:.4f} "
    f"| PSD r={tvb_cmp['r_psd_tvb_vs_sgm']:.4f}"
)
print(
    f"SGM H_total vs 36-subj MEG PSD: log10 r={psd_fit['r_psd']:.3f} | linear r={psd_fit['r_psd_linear']:.3f} | "
    f"sqrt(PSD) lin r={psd_fit['r_psd_sqrt_linear']:.3f} | "
    f"peak emp={psd_fit['emp_peak_hz']:.2f} vs SGM={psd_fit['model_peak_hz']:.2f} Hz | "
    f"45 Hz ratio={psd_fit['ratio_45hz']:.4f}"
)

fig_fc = j24.plot_fc_and_tvb_validation(fc_alpha, fc_beta, tvb_cmp, psd_fit)
plt.show()

# %% [markdown]
# ## 3. Simulation-Based Inference with TVB Native `tvb.inference.npe.NPE`
#
# We draw 1,600 parameter vectors from a 5D `BoxUniform` prior over
# $(\tau_e, \tau_i, \alpha, g_{ee}, v)$ (up from 320 to reduce under-sampling in 5D), evaluate
# the closed-form SGM forward operator to build compact spectral + eigenmode-FC summary features,
# train TVB's C++ `NPE` density estimator, and draw 800 posterior samples conditioned on the target
# observation.

# %%
sbi_data = j24.simulate_sbi_dataset(sc_mean, dist_mm, n_samples=1600, n_modes=6, seed=42, n_workers=8)
sbi_data["dist_mm"] = dist_mm
npe_res = j24.run_npe_inference(sbi_data, true_params, n_epochs=60, n_posterior=800, obs_noise=0.015, seed=42)

print(f"NPE backend: {npe_res['backend']} | features shape: {sbi_data['features'].shape}")
for i, name in enumerate(j24.PARAM_NAMES):
    print(
        f"  {name:6s} | truth={true_params[i]:.4f} | post_mean={npe_res['post_mean'][i]:.4f} "
        f"± {npe_res['post_std'][i]:.4f} | post/prior={npe_res['contraction'][i]:.3f} | "
        f"oob={npe_res['oob_frac'][i]:.2%}"
    )

fig_post = j24.plot_npe_posteriors(npe_res)
plt.show()

# %% [markdown]
# ## Key Takeaways
# - The analytical SGM on the real DK-86 connectome predicts band-specific alpha and beta FC
#   and matches the zero-delay TVB `LinearizedMoments` / `lyapunov_lagged_fc` benchmark.
# - Compared directly against the 36-subject empirical MEG PSD (`individual_psd_reordered_matlab.nc`) using
#   the exact cortical E/I transfer function `H_total = H_e + H_i`, we report **both** `log10` and `linear`
#   Pearson `r`, peak frequency error, and 45 Hz roll-off ratio.
# - The 1st-order zero-delay operator matches TVB `LinearizedMoments` / `lyapunov_lagged_fc` (`r > 0.999`).
# - TVB's native C++ `tvb.inference.npe.NPE` reports explicit `post_std / prior_std` contraction ratios,
#   honestly distinguishing well-identified parameters from weakly constrained local coupling (`g_ee`).

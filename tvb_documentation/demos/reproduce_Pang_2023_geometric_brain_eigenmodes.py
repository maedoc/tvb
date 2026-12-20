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
# # Reproducing Pang et al. (2023): Geometric Constraints on Human Brain Function
#
# **Paper**: Pang, J. C., Aquino, K. M., Oldehinkel, M., Robinson, P. A., Fulcher, B. D., Breakspear, M., & Fornito, A. (2023).
# *Geometric constraints on human brain function.* **Nature**, 618(7965), 566–574.
# DOI: [10.1038/s41586-023-06098-1](https://doi.org/10.1038/s41586-023-06098-1) (CC-BY 4.0).
# **Companion Repositories**: [NSBLab/neuromodes](https://github.com/NSBLab/neuromodes) and [BMHLab/BrainEigenmodes_legacy](https://github.com/BMHLab/BrainEigenmodes_legacy).
#
# ## Governing Equations (Neural Field Damped Wave Model)
# In modal coordinates of the cortical Laplace–Beltrami Operator ($\Delta \psi_k = -\lambda_k \psi_k$),
# neural activity $\phi(\mathbf{r}, t) = \sum_k \phi_k(t)\psi_k(\mathbf{r})$ obeys (Robinson et al., 2003; Pang et al., 2023):
#
# $$\frac{d\phi_k}{dt} = v_k, \qquad \frac{dv_k}{dt} = \gamma_s^2\left[Q_k(t) - \frac{2}{\gamma_s}v_k - (1 + r_s^2\lambda_k)\phi_k\right]$$
#
# with default axonal length scale $r_s = 30\;\text{mm}$ and damping rate $\gamma_s = 116\;\text{s}^{-1} = 0.116\;\text{ms}^{-1}$.
#
# ## Paper vs. TVB Demo Comparison
# | Feature | Pang et al. (2023) | This TVB Demo |
# |---|---|---|
# | Cortical mesh | `fsLR_32k` midthickness LH (~32k vertices) | Bundled TVB `cortex_16384.zip` LH (`8,192` vertices) + `gdist` |
# | Eigenmodes ($N=200$) | LaPy FEM LBO vs EDR vs HCP DTI connectome | `scipy.sparse` cotangent LBO vs EDR ($\lambda=0.12\;\text{mm}^{-1}$) vs `connectivity_76.zip` |
# | Dynamics | `model_neural_waves.m` (MATLAB ODE/Fourier) | Custom TVB C++ `ExprVm` (`DampedWaveModeExpr`) vs `ReducedWongWang` baseline |
# | Hemodynamics | Balloon–Windkessel forward model | `tvb.analyzers.apply_balloon_windkessel(tr_ms=720.0)` |
# | Task / FC targets | HCP resting-state & 47 task contrasts ($N=255$) | 7 smooth synthetic cortical proxy task maps & resting-state proxy FC |
# | Reference figure | Published Nature Fig. 2 (CC-BY 4.0) | Paired comparison with `Pang_2023_ref_fig.jpg` |

# %%
import pathlib
import numpy as np
import matplotlib.pyplot as plt
from paper_reproductions import pang2023 as p23

data = p23.load_tvb_lh_cortex_and_connectome()
bases = p23.compute_all_eigenmode_bases(data, n_modes=200)
timing_lbl = (
    f"loaded from cache in {bases['elapsed_s']:.2f} s (cold solve was {bases['cold_elapsed_s']:.2f} s)"
    if bases.get("cache_hit")
    else f"cold solve in {bases['elapsed_s']:.2f} s"
)
v1_xyz = data["verts"][bases["v1_seed"]].round(1)
print(
    f"Loaded verified LH cortex (mean y={data['verts'][:, 1].mean():.1f} mm): "
    f"{len(data['verts'])} vertices, {len(data['tris'])} tris, {len(data['lh_regions'])} LH regions | "
    f"4×200 eigenmode bases {timing_lbl}"
)
print(
    f"Mode 2–200 wavelength range: {bases['wavelengths_mm'][0]:.1f} mm → {bases['wavelengths_mm'][-1]:.1f} mm | "
    f"lV1 seed #{bases['v1_seed']} xyz={v1_xyz} | gdist max = {bases['gdist_v1'].max():.1f} mm"
)

# %% [markdown]
# ## 1. Damped Neural Field Wave Simulation (TVB `ExprVm`), BOLD & `ReducedWongWang` Baseline
#
# We embed the 200-mode damped wave ODE inside TVB's native C++ `ExprVm` engine (`DampedWaveModeExpr`),
# verify exact parity against pure Python, simulate both V1-evoked traveling waves and 120 s of
# stochastic resting-state fluctuations, transform neural rates via `tvb.analyzers.apply_balloon_windkessel`,
# and benchmark against TVB's `models.ReducedWongWang` on `connectivity_76.zip`.

# %%
wave_res = p23.run_wave_model_and_wong_wang_baseline(data, bases)
recon = p23.run_modal_reconstruction_benchmark(data, bases, wave_res)
print(f"DampedWaveModeExpr C++ ExprVm parity max |Δ| = {wave_res['parity_diff']:.2e}")
print(
    f"BOLD FC vs proxy target: Wave+BW r = {wave_res['r_fc_wave']:.3f} | "
    f"ReducedWongWang+BW r = {wave_res['r_fc_rww']:.3f}"
)
print(
    "Mean task-map accuracy @ N=200: "
    + ", ".join(f"{k}={v[-1].mean():.3f}" for k, v in recon["curves"].items())
)

# %% [markdown]
# ## 2. Eigenmodes & Modal Reconstruction Accuracy (Paper Fig. 2)

# %%
fig1 = p23.plot_eigenmodes_and_recon(data, bases, recon)
plt.show()

# %% [markdown]
# ## 3. Traveling Waves, Balloon–Windkessel BOLD & Wavelength Removal (Paper Figs. 3–4)

# %%
fig2 = p23.plot_waves_bold_and_spectrum(data, bases, wave_res, recon)
plt.show()

# %% [markdown]
# ## 4. Comparison with Original Manuscript Figure
#
# Below we pair the published open-access Figure 2 of Pang et al. (2023) (Nature, CC-BY 4.0)
# directly above our TVB reproduction of geometric vs. EDR/connectome eigenmodes and
# modal reconstruction accuracy curves across $N = 1\dots 200$ modes.

# %%
_ref = pathlib.Path("figures/Pang_2023_ref_fig.jpg")
if not _ref.exists():
    _ref = pathlib.Path("tvb_documentation/demos/figures/Pang_2023_ref_fig.jpg")
fig_cmp = p23.plot_paired_comparison(_ref, data, bases, recon)
plt.show()

# %% [markdown]
# ## Key Takeaways
# - **Geometric eigenmodes parsimoniously capture cortical activity**: On TVB's label-verified `cortex_16384.zip`
#   left hemisphere (`mean y > 0`, `lV1` posterior pole seed), low-order Laplace–Beltrami modes capture smooth
#   macroscale gradients and match/outperform EDR and connectome-Laplacian bases on the 7 synthetic task-map proxies.
# - **Caveats — synthetic `fc_proxy` and modal self-reconstruction**: The target FC matrix is a synthetic
#   distance + SC proxy (`0.65·exp(-d/38) + 0.35·SC`), not empirical HCP fMRI, and the *Modal FC fit* curve
#   measures self-reconstruction of wave-model resting activity generated in the geometric eigenmode basis.
# - **Native C++ `ExprVm` wave model**: Modal wave equations compile in-process without external C++ toolchains,
#   match pure Python to machine precision, preserve velocity continuity (`vel_mid`) across the `t = 12 ms`
#   pulse-to-free transition, and compare Balloon–Windkessel BOLD FC against z-scored `ReducedWongWang` at matched drive scale.
# - **Long-wavelength dominance**: Removing the top 25% long-wavelength modes drops reconstruction accuracy far
#   more sharply than removing the top 25% short-wavelength modes, replicating Pang et al. (2023) Fig. 3b.

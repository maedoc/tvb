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
# # Reproducing Jirsa (2009): Neural Field Dynamics with Local and Global Connectivity and Time Delay
#
# **Citations**:
# - Jirsa, V. K. (2009). *Neural field dynamics with local and global connectivity and time delay*.
#   **Philosophical Transactions of the Royal Society A**, 367(1891), 1131–1143.
#   DOI: [10.1098/rsta.2008.0260](https://doi.org/10.1098/rsta.2008.0260).
# - Qubbaj, M. R., & Jirsa, V. K. (2007). *Neural field dynamics with heterogeneous connection topology*.
#   **Physical Review Letters**, 98(23), 238102.
#   DOI: [10.1103/PhysRevLett.98.238102](https://doi.org/10.1103/PhysRevLett.98.238102).
#
# ## Scientific Motivation
# Large-scale brain dynamics combine two distinct architectural motifs:
# 1. **Locally homogeneous, translationally invariant connectivity** $W_{\text{hom}}(|x-y|)$ within cortical tissue, which in the short-range limit reduces to spatial diffusion $D\,\partial_x^2\psi$ and generates the ubiquitous **$1/f^2$ power-law rolloff** of resting-state EEG.
# 2. **Globally heterogeneous, delayed two-point pathways** $W_{\text{het}}(x,y) = \sum_{i \neq j}\mu_{ij}\delta(x - x_i)\delta(y - x_j)$ with finite transmission delay $\tau = |x_2 - x_1|/v$, which destabilize discrete spatial-temporal modes and generate **characteristic spectral line peaks**.
#
# The linearized integro-differential field equation (Jirsa 2009, Eq. 2.19) reads:
# $$\dot{\psi}(x,t) = -\epsilon\psi(x,t) + D\frac{\partial^2}{\partial x^2}\psi(x,t) + \sum_{i,j=1,\,i\neq j}^{2}\mu_{ij}\delta(x-x_i)\psi(x_j, t - |x_i-x_j|/v).$$
#
# ## TVB `ExprVm` & `mosaic` Architecture
# - **`JirsaNeuralFieldExpr`**: Compiled C++ `ExprVm` custom model with dual coupling channels `("c_hom", "c_het")` mapping directly onto local homogeneous and global heterogeneous inputs.
# - **Dual `intra` `mosaic` projections**: Channel `0` carries the local periodic diffusive Laplacian $W_{\text{hom}}$ (approximating the Eq. 2.9 exponential kernel `build_exponential_hom_weights`); channel `1` carries the sparse delayed two-point connection $(\mu_{12}, \mu_{21}, \tau)$ through TVB's C++ delay ring buffer (`w_het[0, 1] = μ₁₂` maps `x₂ → x₁`, `w_het[1, 0] = μ₂₁` maps `x₁ → x₂`).
# - **Stochastic noise convention (`nsig = 0.5 * sigma**2`)**: TVB's `integrators.noise.Additive` applies the stochastic increment as $\sqrt{2\,\mathrm{nsig}\,dt}\,\xi_t$. Setting $\mathrm{nsig} = \frac{1}{2}\sigma^2$ recovers standard Euler–Maruyama diffusion $\sigma\sqrt{dt}\,\xi_t$ with variance $\sigma^2 dt$.
#
# > **Data availability note**: Figures 1–4 are purely theoretical/simulation results requiring no external dataset. **Figure 5** in Jirsa (2009) shows an empirical 4-minute single-electrode (`Cz`) eyes-closed human rest-state EEG recording sampled at `1 kHz`, which is not publicly distributed with the paper. We document this explicitly and present a TVB C++ simulated mixed-connectivity neural-field **alpha-rhythm analogue** (`8–12 Hz` peak riding on a `-2` power law).

# %%
import numpy as np
import matplotlib.pyplot as plt
from paper_reproductions import data_utils, jirsa2009 as j09

model = j09.JirsaNeuralFieldExpr(eps=np.array([0.0035]), d_lat=np.array([0.0035]))
x0 = np.array([[0.15]])
c0 = np.array([[0.02], [-0.01]])
diff = data_utils.verify_exprvm_parity(model, x0, c0)
assert diff < 1e-6, f"ExprVm parity failed: {diff}"
print(f"JirsaNeuralFieldExpr C++ ExprVm parity verified (max |Δ| = {diff:.2e})")

# Quick kernel check: exponential kernel (Eq. 2.9) becomes localized onto nearest neighbors as σ → 0
w_exp_broad = j09.build_exponential_hom_weights(n_nodes=24, sigma_space=2.0, dx=1.0)
w_exp_local = j09.build_exponential_hom_weights(n_nodes=24, sigma_space=0.45, dx=1.0)
nn_mass_broad = w_exp_broad[0, 1] + w_exp_broad[0, -1]
nn_mass_local = w_exp_local[0, 1] + w_exp_local[0, -1]
print(f"Eq. (2.9) exponential kernel nearest-neighbor weight share: σ=2.0 → {nn_mass_broad:.3f}, σ=0.45 → {nn_mass_local:.3f}")

# %% [markdown]
# ## 1. Neural Field Architecture & Diffusive Green's Function Limit (Fig. 1 & Eqs. 2.9–2.14)
#
# We reproduce the 1D continuous neural field schematic with heterogeneous two-point delayed projections $f_{12}(x, X)$ ($x_2 \to x_1$) and $f_{21}(x, X)$ ($x_1 \to x_2$) (Fig. 1, p. 1136; Qubbaj & Jirsa 2007), alongside the exact Fourier-space exponential Green's function $\tilde{G}(k,\omega)$ (Eq. 2.10) at both $\omega = 0$ and $\omega/c = 1.0\,k$ (showing the wave-propagation dispersion shift) and its short-range diffusive approximation $1 - \sigma^2 k^2$ (Eq. 2.11).

# %%
fig1 = j09.plot_fig1_architecture_and_greens()
plt.show()

# %% [markdown]
# ## 2. Critical Stability Surface of Two Delayed Oscillators (Fig. 2 & Eqs. 3.1–3.6)
#
# Setting $D=0$ reduces Eq. (2.19) to two delay-coupled oscillators whose eigenmodes satisfy $\lambda + \epsilon - \beta e^{-\lambda\tau} = 0$ with $\beta = \pm\sqrt{\mu_{12}\mu_{21}}$.
# Regions **S** ($|\beta| \le \epsilon$) are always stable, **U** ($\mu_{12}\mu_{21} > \epsilon^2$) are always unstable, and **SU** ($\mu_{12}\mu_{21} < -\epsilon^2$) destabilize via a Hopf bifurcation as $\tau$ crosses $\tau_{\min}$ from below (since $\mathrm{d}\operatorname{Re}[\lambda]/\mathrm{d}\tau = \omega^2/|K|^2 > 0$, Eq. 3.6).
#
# > **Scaling note ($\epsilon = 1$ vs $\epsilon = 0.1\ \mathrm{ms}^{-1}$)**: Following Qubbaj & Jirsa (2007) and Jirsa (2009) Fig. 2, **Panel A** displays the **rescaled dimensionless** stability surface ($\epsilon = 1$) using smooth boundary-aligned hyperbolic coordinates so the **S**, **U**, and **SU** quadrants fit cleanly in $[-5, 5]^2$ without sawtooth clipping. **Panels B–C** evaluate Eq. (3.5) and verify all four regimes via live deterministic TVB C++ 2-node delayed `mosaic` simulations at $\epsilon = 0.1\ \mathrm{ms}^{-1}$ (`dt = 0.01 ms`, where $\tau$ is in ms and $\mu_{ij}$ is in $\mathrm{ms}^{-1}$).

# %%
res_fig2 = j09.run_fig2_stability_surface(eps_verify=0.1)
print("Fig. 2 verification backends:", res_fig2["backends"])
fig2 = j09.plot_fig2_stability_surface(res_fig2)
plt.show()

# %% [markdown]
# ## 3. Dispersion Relation & Spatial Mode Instability (Fig. 3 & Eqs. 3.12–3.14)
#
# For the symmetric case $\mu_{12} = \mu_{21} = \mu$ with local diffusion $D > 0$, the characteristic equation yields the dispersion relation $\omega^2 = \mu^2\cos^2(kd) - (Dk^2+\epsilon)^2$ (Fig. 3a).
# Intersections of $Dk^2+\epsilon$ with $\mu\cos(kd)$ at $\cos(\omega\tau)=1$ identify the critical destabilizing wavenumber $k_c$ (Fig. 3b). Higher wavenumbers experience stronger diffusive damping.
#
# **Fig. 3 parameters**: $\mu = 1.0$, $d = 2\pi$, $\epsilon = 0.55$, $D = 1.15$.

# %%
fig3 = j09.plot_fig3_dispersion_relation()
plt.show()

# %% [markdown]
# ## 4. Global Field Power Spectra: Local $1/f^2$ vs. Global Peaks (Fig. 4 & Sec. 4)
#
# We run live stochastic C++ `mosaic` simulations (`dt = 0.1 ms`, `10 kHz` raw sampling, `25 s` total with `5 s` burn-in, `σ = 0.09`, `nsig = 0.5 * σ² = 0.00405`, Welch `nperseg = 32768`) near stability with white noise:
#
# | Curve | $N$ | $\epsilon$ ($\mathrm{ms}^{-1}$) | $d_{\mathrm{lat}}$ ($\mathrm{ms}^{-1}$) | $(\mu_{12}, \mu_{21})$ ($\mathrm{ms}^{-1}$) | $\tau_{\mathrm{het}}$ (ms) | Seed |
# |---|---|---|---|---|---|---|
# | Purely homogeneous | 24 | 0.0035 | 0.0035 | (0, 0) | — | 42 |
# | Purely heterogeneous | 2 | 0.0035 | 0 | (+0.032, −0.032) | 0.9 | 43 |
# | Mixed (antisymmetric) | 24 | 0.0035 | 0.0035 | (+0.0315, −0.0315) | 9.6 | 44 |
# | Mixed (excitatory control) | 24 | 0.0035 | 0.0035 | (+0.0065, +0.0065) | 48.0 | 45 |
#
# Panel A recovers Jirsa's key signature: homogeneous diffusion produces the low-frequency $1/f^2$ slope, heterogeneous delay produces a sharp discrete spectral peak, and mixed connectivity exhibits **both**. Panel B tests Jirsa's Section 4 conclusion (p. 1141) comparing antisymmetric ($\mu_{12}=-\mu_{21}$) against purely excitatory ($\mu_{12}=\mu_{21}>0$) long-range pathways. The reference `1/f²` line is anchored at `(10 Hz, 0.004)` alongside the fitted `10–500 Hz` log-log slope.

# %%
res_fig4 = j09.run_fig4_power_spectra()
print("Fig. 4 simulation backends:", res_fig4["backends"])
fig4 = j09.plot_fig4_power_spectra(res_fig4)
plt.show()

# %% [markdown]
# ## 5. Resting-State EEG Spectrum Analogue (Fig. 5 — Empirical Cz Data Unavailable)
#
# The empirical 4-minute eyes-closed single-electrode (`Cz`) human rest-state EEG recording (`1 kHz`) plotted in Jirsa (2009) Fig. 5 is not publicly released.
# Below, we show a **TVB C++ simulated mixed-connectivity analogue** (`60 s`, `dt = 0.2 ms`, `SubSample` at `1 kHz`, `5 s` burn-in, $\mu_{12} = -\mu_{21} = 0.063\ \mathrm{ms}^{-1}$, $\tau = 2.55\text{ ms}$, $\sigma = 0.025$) whose global delayed loop generates an alpha-band (`8–12 Hz`) resonance superposed on the local neural field's slope `-2` power-law background on natural-log axes ($\ln f$, $\ln\text{power}$), with a secondary top axis in Hz.
#
# > **Why the spectrum flattens below ~3 Hz**: Each damped Ornstein–Uhlenbeck mode obeys $S(\omega) \propto (\omega^2 + \gamma_k^2)^{-1}$. For the uniform spatial mode, the corner frequency is $f_c = \epsilon / (2\pi) \approx 0.56\text{ Hz}$ (since $\epsilon = 0.0035\ \mathrm{ms}^{-1} = 3.5\ \mathrm{s}^{-1}$), and the spatially averaged `Cz` signal also picks up the delayed-loop anti-resonance and finite-window variance, flattening the low-frequency plateau below ~3 Hz before the hardware-style `380 Hz` 4th-order Butterworth anti-aliasing filter rolls off near Nyquist (`500 Hz`).

# %%
res_fig5 = j09.run_fig5_eeg_analogue()
print(f"Fig. 5 analogue backend: {res_fig5['backend']}")
fig5 = j09.plot_fig5_eeg_analogue(res_fig5)
plt.show()

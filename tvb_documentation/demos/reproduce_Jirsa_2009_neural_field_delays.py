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
# 1. **Locally homogeneous, translationally invariant connectivity** $W_{\text{hom}}(|x-y|)$ within cortical tissue, which in the short-range limit reduces to spatial diffusion $D\,\partial_x^2\psi$ and **enhances low-frequency (`< 3 Hz`) power**.
# 2. **Globally heterogeneous, delayed two-point pathways** $W_{\text{het}}(x,y) = \sum_{i \neq j}\mu_{ij}\delta(x - x_i)\delta(y - x_j)$ with finite transmission delay $\tau = |x_2 - x_1|/v$, which destabilize discrete spatial-temporal modes and generate **characteristic spectral line peaks**.
#
# The linearized integro-differential field equation (Jirsa 2009, Eq. 2.19) reads:
# $$\dot{\psi}(x,t) = -\epsilon\psi(x,t) + D\frac{\partial^2}{\partial x^2}\psi(x,t) + \sum_{i,j=1,\,i\neq j}^{2}\mu_{ij}\delta(x-x_i)\psi(x_j, t - |x_i-x_j|/v).$$
#
# ## TVB `ExprVm` & `mosaic` Architecture
# - **`JirsaNeuralFieldExpr`**: Compiled C++ `ExprVm` custom model with dual coupling channels `("c_hom", "c_het")` mapping directly onto local homogeneous and global heterogeneous inputs.
# - **Dual `intra` `mosaic` projections**: Channel `0` carries the local periodic diffusive Laplacian $W_{\text{hom}}$ (approximating Eq. 2.9 exponential kernel `build_exponential_hom_weights`) as **instantaneous zero-length edges** (Eq. 2.12/2.19 has no delay on the local term); channel `1` carries the sparse delayed two-point connection $(\mu_{12}, \mu_{21}, \tau)$ through TVB's C++ delay ring buffer (`w_het[0, 1] = μ₁₂` maps `x₂ → x₁`, `w_het[1, 0] = μ₂₁` maps `x₁ → x₂`).
# - **Stochastic noise convention (`nsig = 0.5 * sigma**2`)**: TVB's `integrators.noise.Additive` applies $\sqrt{2\,\mathrm{nsig}\,dt}\,\xi_t$, so $\mathrm{nsig} = \frac{1}{2}\sigma^2$ yields exact Euler–Maruyama diffusion $\sigma\sqrt{dt}\,\xi_t$.
#
# > **Data availability note**: Figures 1–4 are purely theoretical/simulation results requiring no external dataset. **Figure 5** in Jirsa (2009) shows an empirical 4-minute single-electrode (`Cz`) eyes-closed human rest-state EEG recording sampled at `1 kHz`, which is not publicly distributed. We present a clearly labeled TVB C++ simulated mixed-connectivity **alpha-rhythm analogue**.

# %% [markdown]
# ## 1. Spatial Connectivity Kernels & Parameter Inspection
#
# We construct and inspect both the Eq. (2.9) exponential kernel (verifying nearest-neighbor localization as $\sigma \to 0$) and the periodic diffusive Laplacian weights $W_{\mathrm{hom}}$ used on the 24-node 1D cortical ring.

# %%
import numpy as np
import matplotlib.pyplot as plt
import scipy.sparse as sp
from tvb.simulator import integrators, monitors
from tvb.simulator.mosaic import NetworkSet, Subnetwork, intra
from tvb.simulator.mosaic.coupling import Linear
from tvb.analyzers.spectral import compute_welch_psd
from paper_reproductions import data_utils, jirsa2009 as j09

w_exp_broad = j09.build_exponential_hom_weights(n_nodes=24, sigma_space=2.0, dx=1.0)
w_exp_local = j09.build_exponential_hom_weights(n_nodes=24, sigma_space=0.45, dx=1.0)
w_diff_ring = j09.build_diffusive_hom_weights(n_nodes=24, d_lat=0.0035)
print(
    f"W_exp shape: {w_exp_local.shape} | row-sum range: [{w_exp_local.sum(axis=1).min():.3f}, {w_exp_local.sum(axis=1).max():.3f}]"
)
print(
    f"Eq. (2.9) nearest-neighbor share: σ=2.0 → {w_exp_broad[0, 1] + w_exp_broad[0, -1]:.3f}, "
    f"σ=0.45 → {w_exp_local[0, 1] + w_exp_local[0, -1]:.3f}"
)
print(f"Diffusive ring W_hom nnz: {np.count_nonzero(w_diff_ring)} | range: [{w_diff_ring.min():.4f}, {w_diff_ring.max():.4f}]")

# %% [markdown]
# ## 2. Explicit `JirsaNeuralFieldExpr`, Dual-Channel `Subnetwork` & `ExprVm` Parity
#
# We explicitly instantiate `JirsaNeuralFieldExpr` with `("c_hom", "c_het")`, attach it to a 24-node `Subnetwork` with `EulerStochastic` (`nsig = 0.5 * σ²`), wire both `intra` projections (channel `0` instantaneous local diffusion with zero-length edges per Eq. 2.12, channel `1` delayed two-point loop), wrap in `NetworkSet`, and verify C++ `ExprVm` parity against NumPy `dfun`.

# %%
sigma_demo = 0.09
nf_model = j09.JirsaNeuralFieldExpr(eps=np.array([0.0035]), d_lat=np.array([0.0035]))
nf_sn = Subnetwork(
    name="field_1d",
    model=nf_model,
    scheme=integrators.EulerStochastic(
        dt=0.1,
        noise=integrators.noise.Additive(nsig=np.array([0.5 * sigma_demo ** 2]), noise_seed=42),
    ),
    nnodes=24,
    monitors=[monitors.Raw()],
)
w_het_ex = np.zeros((24, 24), dtype=np.float64)
l_het_ex = np.zeros((24, 24), dtype=np.float64)
w_het_ex[6, 18], w_het_ex[18, 6] = 0.0315, -0.0315
l_het_ex[6, 18] = l_het_ex[18, 6] = 9.6
nf_sn.projections = [
    intra(nf_sn, "psi", 0, weights=sp.csr_matrix(w_diff_ring), lengths=sp.csr_matrix((24, 24)), cv=1.0, coupling=Linear(a=1.0)),
    intra(nf_sn, "psi", 1, weights=sp.csr_matrix(w_het_ex), lengths=sp.csr_matrix(l_het_ex), cv=1.0, coupling=Linear(a=1.0)),
]
nf_net = NetworkSet(subnets=[nf_sn]).configure()

diff = data_utils.verify_exprvm_parity(nf_model, np.array([[0.15]]), np.array([[0.02], [-0.01]]))
assert diff < 1e-6, f"ExprVm parity failed: {diff}"
print(f"NetworkSet subnets: {[s.name for s in nf_net.subnets]} | n_projections: {len(nf_sn.projections)} | ExprVm max|Δ|={diff:.2e}")

# %% [markdown]
# ## 3. Neural Field Architecture & Diffusive Green's Function Limit (Fig. 1 & Eqs. 2.9–2.14)
#
# We reproduce the 1D continuous neural field schematic with heterogeneous two-point delayed projections $f_{12}(x, X)$ ($x_2 \to x_1$) and $f_{21}(x, X)$ ($x_1 \to x_2$) (Fig. 1, p. 1136; Qubbaj & Jirsa 2007), alongside the exact Fourier-space exponential Green's function $\tilde{G}(k,\omega)$ (Eq. 2.10) at both $\omega = 0$ and $\omega/c = 1.0\,k$ and its short-range diffusive approximation $1 - \sigma^2 k^2$ evaluated at $\omega = 0$ (Eq. 2.11).

# %%
fig1 = j09.plot_fig1_architecture_and_greens()
plt.show()

# %% [markdown]
# ## 4. Critical Stability Surface & Delay-Margin Tuning (Figs. 2–3 & Eqs. 3.1–3.14)
#
# Setting $D=0$ reduces Eq. (2.19) to two delay-coupled oscillators whose eigenmodes satisfy $\lambda + \epsilon - \beta e^{-\lambda\tau} = 0$ with $\beta = \pm\sqrt{\mu_{12}\mu_{21}}$.
# Regions **S** ($|\beta| \le \epsilon$) are always stable, **U** ($\mu_{12}\mu_{21} > \epsilon^2$) are always unstable, and **SU** ($\mu_{12}\mu_{21} < -\epsilon^2$) destabilize via a Hopf bifurcation as $\tau$ crosses $\tau_{\min}$ from below (Eq. 3.6).
#
# > **Working point ($\epsilon = 0.1\ \mathrm{ms}^{-1}$, paper Fig. 2 caption)**: Following Jirsa (2009) Fig. 2 ("Stability surface ... at $\epsilon = 0.1$"), **all three panels share one epsilon**. Panel A plots the Eq. (3.5) surface $\tau_{\min}(\mu_{12},\mu_{21})$ at $\epsilon = 0.1\ \mathrm{ms}^{-1}$ over the paper's $[-5,5]^2$ frame with $\tau$ capped at $6\ \mathrm{ms}$; at this working point the always-stable **S** belt is the razor-thin region $|\mu_{12}\mu_{21}| \le \epsilon^2 = 0.01$ along the axes (where the **S** labels sit strictly inside at `|μ₁₂μ₂₁| = 0.0015`), **U** fills the $(\pm,\pm)$ quadrants, and the **SU** wings rise steeply toward the S belt. Panels B–C evaluate Eq. (3.5) and verify all four regimes via live deterministic TVB C++ 2-node delayed `mosaic` simulations (`dt = 0.01 ms`, where $\tau$ is in ms and $\mu_{ij}$ is in $\mathrm{ms}^{-1}$).

# %%
# Explicit analytical stability check (Eq. 3.5) for Fig. 2 & Fig. 5 working points
tau_fig2_test = float(j09.critical_delay_surface(np.array([0.5]), np.array([-0.5]), eps=0.1)[0])
tau_fig5_iso = float(j09.critical_delay_surface(np.array([0.063]), np.array([-0.063]), eps=0.0005)[0])
tau_fig5_eff = float(j09.critical_delay_surface(np.array([0.063]), np.array([-0.063]), eps=0.0075)[0])
print(f"Eq. (3.5) τ_crit — Fig. 2 (μ=0.5, ε=0.1): {tau_fig2_test:.3f} ms (tested below=0.25, above=0.58)")
print(f"Eq. (3.5) τ_crit — Fig. 5 (μ=0.063): isolated ε=0.0005 → {tau_fig5_iso:.3f} ms | ring ε_eff≈0.0075 → {tau_fig5_eff:.3f} ms (τ=1.8 ms ⇒ {tau_fig5_eff - 1.8:.3f} ms margin below Hopf)")

res_fig2 = j09.run_fig2_stability_surface(eps_verify=0.1)
print("Fig. 2 verification backends:", res_fig2["backends"])
for label, st in res_fig2["stats"].items():
    extra = ""
    if "f_analytical_hz" in st:
        f_m = st.get("f_measured_hz", float("nan"))
        extra = f" | f_meas={f_m:.1f} Hz vs. ω/(2π)={st['f_analytical_hz']:.1f} Hz"
    print(f"  {label}: final/init amp ratio={st['amp_ratio']:.2e}{extra}")
fig2 = j09.plot_fig2_stability_surface(res_fig2)
plt.show()

# %% [markdown]
# For the symmetric case $\mu_{12} = \mu_{21} = \mu$ with local diffusion $D > 0$, the characteristic equation yields the dispersion relation $\omega^2 = \mu^2\cos^2(kd) - (Dk^2+\epsilon)^2$ (Fig. 3a).
# Intersections of the damping rate $Dk^2+\epsilon$ with $\mu\cos(kd)$ at $\cos(\omega\tau)=1$ identify the critical destabilizing wavenumber $k_c$ (Fig. 3b).
#
# **Illustrative parameters matching Fig. 3**: $\mu = 1.0$, $d = 10.0$, $\epsilon = 0.55$, $D = 1.15$ (numerical values are not printed in Jirsa 2009 Fig. 3; chosen to reproduce its lobe structure and tangent $k_c$ intersection). As in the paper's own Fig. 3b, the dashed $\mu\cos(kd)$ curve starts **above** $Dk^2+\epsilon$ at $k=0$ ($\mu = 1.0 > \epsilon = 0.55$), so the uniform mode is already unstable; the paper's point (p. 1139) is that $k=0$ is the mode *closest to* the instability and that higher-$k$ modes are increasingly damped. The printed $k_c = 0.603$ marks where the next spatial mode marginally destabilizes — the near-tangent intersection of the $\mu>0$ branch's first recurrence lobe (peak at $k = 2\pi/d \approx 0.63$) with $Dk^2+\epsilon$ — while higher mode numbers remain stable.

# %%
fig3 = j09.plot_fig3_dispersion_relation()
plt.show()

# %% [markdown]
# ## 5. Global Field Power Spectra: Local `< 3 Hz` Enhancement vs. Global Peaks (Fig. 4 & Sec. 4)
#
# We run live stochastic C++ `mosaic` simulations (`dt = 0.1 ms`, `10 kHz` raw sampling, `25 s` total with `5 s` burn-in, `σ = 0.09`, `nsig = 0.5 * σ² = 0.00405`, `tvb.analyzers.spectral.compute_welch_psd` with `nperseg = 32768`):
#
# | Curve | $N$ | $\epsilon$ ($\mathrm{ms}^{-1}$) | $d_{\mathrm{lat}}$ ($\mathrm{ms}^{-1}$) | $(\mu_{12}, \mu_{21})$ ($\mathrm{ms}^{-1}$) | $\tau_{\mathrm{het}}$ (ms) | Seed |
# |---|---|---|---|---|---|---|
# | Purely homogeneous | 24 | 0.0035 | 0.0035 | (0, 0) | — | 42 |
# | Purely heterogeneous | 2 | 0.0035 | 0 | (+0.032, −0.032) | 0.9 | 43 |
# | Mixed (antisymmetric) | 24 | 0.0035 | 0.0035 | (+0.0315, −0.0315) | 9.6 | 44 |
# | Mixed (excitatory control) | 24 | 0.0035 | 0.0035 | (+0.0065, +0.0065) | 48.0 | 45 |
#
# The ordinate is the paper's **global field power (GFP)** — the spatial integral (sum over nodes) of the per-node power spectra (Fig. 4 caption, p. 1140) — and per-curve **peak excess above the fitted `1/f²` baseline (dB)**, peak frequency (reported when excess `≥ 3 dB`, otherwise `none`), and 10–500 Hz log-log slope are printed below. Note the purely heterogeneous curve is a 2-node loop ($N=2$) while the other curves are 24-node rings, so its absolute GFP scale is not directly comparable; the paper's claims concern spectral *shape*. All curves share the asymptotic high-frequency **`1/f²` rolloff** above ~10 Hz because every first-order linear SDE/DDE driven by white noise satisfies $S(\omega) \propto \omega^{-2}$. Local homogeneous diffusion specifically **enhances low-frequency (`< 3 Hz`) power**, which the purely heterogeneous 2-node loop lacks, while the delayed heterogeneous loop introduces a sharp discrete spectral peak (matching Jirsa p. 1140). Panel B compares antisymmetric ($\mu_{12}=-\mu_{21}$) against purely excitatory ($\mu_{12}=\mu_{21}>0$) long-range pathways: per Sec. 4 (p. 1141) the first instability of purely excitatory fibres is mostly **non-oscillatory**, confirmed quantitatively by the absence of a discrete peak above the `1/f²` baseline.

# %%
res_fig4 = j09.run_fig4_power_spectra()
print("Fig. 4 simulation backends:", res_fig4["backends"])
for tag, m in res_fig4["metrics"].items():
    pk_str = f"{m['peak_hz']:.2f} Hz" if np.isfinite(m["peak_hz"]) else f"none (argmax={m['argmax_hz']:.2f} Hz)"
    print(
        f"  Fig. 4 {tag}: discrete peak={pk_str} (excess={m['peak_excess_db']:+.1f} dB vs. 1/f²) "
        f"| slope(10-500 Hz)={m['slope_10_500']:.3f} | P(0.5-3 Hz)={m['low_power_lt3hz']:.3f}"
    )
lt3_ratio_db = 10.0 * np.log10(
    res_fig4["metrics"]["mix"]["low_power_lt3hz"] / max(res_fig4["metrics"]["het"]["low_power_lt3hz"], 1e-18)
)
print(f"  Fig. 4 <3 Hz GFP enhancement (Mixed / Purely Het): {lt3_ratio_db:+.1f} dB (includes N=24 vs. N=2 scale)")
fig4 = j09.plot_fig4_power_spectra(res_fig4)
plt.show()

# %% [markdown]
# ## 6. Resting-State EEG Spectrum Analogue (Fig. 5 — Empirical Cz Data Unavailable)
#
# The empirical 4-minute eyes-closed single-electrode (`Cz`) human rest-state EEG recording (`1 kHz`) plotted in Jirsa (2009) Fig. 5 is not publicly released.
# Below we show a **TVB C++ simulated mixed-connectivity analogue** (`60 s`, `dt = 0.2 ms`, `SubSample` at `1 kHz`, `5 s` burn-in, $\epsilon = 0.0005\ \mathrm{ms}^{-1}$, $\mu_{12} = -\mu_{21} = 0.063\ \mathrm{ms}^{-1}$, $\tau = 1.8\text{ ms}$, $\sigma = 0.025$).
#
# > **Diffusive stabilization & proximity-to-Hopf tuning**: As an isolated 2-node pair ($\epsilon = 0.0005\ \mathrm{ms}^{-1}$), this loop would be **unstable** ($\tau_{\mathrm{crit}} = 0.126\text{ ms} < 1.8\text{ ms}$). Embedding it inside the 24-node diffusive ring adds effective local damping ($\epsilon_{\mathrm{eff}} \approx \epsilon + 2d_{\mathrm{lat}} = 0.0075\ \mathrm{ms}^{-1}$), shifting the Hopf threshold to $\tau_{\mathrm{crit}} \approx 1.908\text{ ms}$ — just **`0.108 ms` below Hopf** — which produces a razor-sharp ~10 Hz alpha peak rising several orders of magnitude above the `1/f²` floor.
#
# > **Low-frequency behaviour & slope check**: with $\epsilon = 0.0005\ \mathrm{ms}^{-1}$ the Ornstein–Uhlenbeck corner of the uniform mode sits at $f_c = \epsilon/(2\pi) \approx 0.08\text{ Hz}$, so the `1/f²` law extends down to ~0.1–0.5 Hz instead of flattening below ~3 Hz. **No anti-aliasing filter is applied** (Jirsa 2009 describes none; the steep cliff near 400 Hz in the paper's empirical Fig. 5 is EEG-hardware rolloff, not emulated here). The raw 1 kHz periodogram is plotted faintly behind a smoothed Welch PSD envelope (`nperseg = 16384`), with a regression fit over `1–100 Hz` (excluding the `8–12 Hz` alpha band) alongside the printed `12–100 Hz` and `20–200 Hz` slopes for direct comparison with the paper's "exponent of slightly less than −2" (p. 1140). (Near-Hopf C++ stochastic runs can drift in the last decimal of the slopes across executions.)

# %%
res_fig5 = j09.run_fig5_eeg_analogue()
f5, p5 = res_fig5["freqs"], res_fig5["power"]
pk_idx = int(np.argmax(p5[(f5 >= 5.0) & (f5 <= 20.0)]))
f_band = f5[(f5 >= 5.0) & (f5 <= 20.0)]
print(
    f"Fig. 5 analogue backend: {res_fig5['backend']} | alpha peak freq: {f_band[pk_idx]:.2f} Hz "
    f"| OU corner: {res_fig5['ou_corner_hz']:.3f} Hz "
    f"| slope(12-100 Hz): {res_fig5['slopes']['12-100']:.3f} | slope(20-200 Hz): {res_fig5['slopes']['20-200']:.3f}"
)
fig5 = j09.plot_fig5_eeg_analogue(res_fig5)
plt.show()

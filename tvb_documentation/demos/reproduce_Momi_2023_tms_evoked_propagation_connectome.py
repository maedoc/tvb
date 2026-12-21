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
# # Reproducing Momi et al. (2023): TMS-Evoked Propagation Through the Human Connectome
#
# **Citation**: Momi, D., Wang, Z., Griffiths, J. D., & Fornito, A. (2023).
# *TMS-evoked responses are driven by recurrent large-scale network dynamics*.
# **eLife**, 12, e83232. DOI: [10.7554/eLife.83232](https://doi.org/10.7554/eLife.83232).
#
# ## Mathematical Formulation: Connectome-Based Jansen–Rit TMS-EEG Model (Eqs. 1–11)
# Each cortical node $j$ contains excitatory interneurons ($v_1$), inhibitory interneurons ($v_2$), and pyramidal cells ($v_3$) obeying second-order synaptic impulse-response operators:
#
# $$\dot{v}_{j1} = x_{j1}, \quad \dot{x}_{j1} = \frac{H_e}{\tau_e}(p + \mathrm{conn}_j + C_1 S(C_2 v_{j3})) - \frac{2}{\tau_e} x_{j1} - \frac{1}{\tau_e^2} v_{j1},$$
# $$\dot{v}_{j2} = x_{j2}, \quad \dot{x}_{j2} = \frac{H_i}{\tau_i}(C_4 S(C_3 v_{j3})) - \frac{2}{\tau_i} x_{j2} - \frac{1}{\tau_i^2} v_{j2},$$
# $$\dot{v}_{j3} = x_{j3}, \quad \dot{x}_{j3} = \frac{H_e}{\tau_e} S(v_{j1} - v_{j2}) - \frac{2}{\tau_e} x_{j3} - \frac{1}{\tau_e^2} v_{j3}, \qquad S(v) = \frac{e_0}{1 + \exp(r(v_0 - v))}.$$
#
# *(Note: Paper Eq. 4 prints `1 - exp(...)`, a sign typo for the standard sigmoid `1 + exp(...)`.)*
# Source-space postsynaptic potentials $r(t) = v_1(t) - v_2(t)$ are projected to 64 scalp EEG sensors via a lead-field matrix $Y = G\, r^\top$.
#
# ## Virtual Dissection Protocol (Fig. 4) & `tau_i` SVD Analysis (Fig. 5)
# Using a **smooth time-gated lesion switch inside `JansenRitTMSExpr`** (`gate = 1 - lesion_mask * 0.5 * (1 + tanh((clk - t_cut) * 2))`), we sever recurrent incoming connections to the maximally activated cortical hubs at **20 ms, 50 ms, and 100 ms** post-TMS and compare against the **intact** connectome inside C++ `mosaic.Simulator` with exact axonal delays. We quantify complexity with `tvb.analyzers.complexity.compute_pcist` and `compute_lzc`, and sweep inhibitory synaptic time constant $\tau_i$ via `backend.sweep` to inspect SVD eigenmodes 1 & 2.
#
# ## Paper vs. Demo Scope
# | Aspect | Momi et al. (2023) | This Demo |
# |---|---|---|
# | Connectome | HCP-400 Schaefer-200 normalized Laplacian | Bundled TVB `connectivity_68.zip` (DK-68, Laplacian inspected + positive SC projection for excitation) |
# | TMS E-field | SimNIBS 83%-thresholded MNI map (left M1) | Gaussian proxy E-field centered on `l_precentral` via `mosaic.single_pulse_stim` |
# | Lead-field | FreeSurfer BEM 64-channel EEG | Spherical upper-scalp 64-channel radial dipole matrix |
# | Parameter fitting | PyTorch ADAM on 20 empirical subjects | Forward illustrative parameters (`g_conn=12.0`, `stim_amp=4.5`) + `nb.sweep` over $\tau_i$ |

# %% [markdown]
# ## 1. Connectome, Normalized Laplacian, TMS E-Field & 64-Channel Lead-Field Setup
#
# We load DK-68 (`v = 6 m/s`), verify that its normalized graph Laplacian has strictly non-positive real eigenvalues (matching Paper Methods), build the E-field stimulus mask centered on left M1 (`l_precentral`), group regions into 7 Yeo network proxies, and construct the 64-channel spherical lead-field matrix.

# %%
import numpy as np
import matplotlib.pyplot as plt
from tvb.simulator import backend as nb
from paper_reproductions import data_utils, momi2023 as mm

dk68 = data_utils.load_dk68_connectome(speed_m_s=6.0)
w_pos = dk68["weights"]
labels = [str(l) for l in dk68["labels"]]
centres = dk68["centres"]
lap = mm.prepare_laplacian_sc(dk68)
lap_eigs = np.linalg.eigvals(lap)
m1_idx = labels.index("l_precentral")
efield_w = mm.build_tms_efield_weights(centres, target_idx=m1_idx)
leadfield, elec = mm.build_64ch_leadfield(centres, n_ch=64, seed=42)
yeo_nets = mm.define_yeo_proxy_networks(labels)
print(
    f"DK-68 shape: {w_pos.shape} | Laplacian max Re(λ): {np.max(np.real(lap_eigs)):.3e} | "
    f"min Re(λ): {np.min(np.real(lap_eigs)):.3f}"
)
print(
    f"TMS target: {labels[m1_idx]} (idx={m1_idx}) | active E-field nodes: {int(np.sum(efield_w > 0))} | "
    f"lead-field shape: {leadfield.shape}"
)

# %% [markdown]
# ## 2. Declarative `JansenRitTMSExpr` Parity Check & Intact TMS-EEG Run (Figs. 2–3)
#
# We verify single-step C++ `ExprVm` parity of `JansenRitTMSExpr` against its synthesized NumPy `dfun`, simulate a 400 ms window (`-100` to `+300 ms` around a 5 ms single-pulse TMS stimulus delivered to left M1 via `mosaic.single_pulse_stim`), and inspect sensor-space butterfly waveforms, scalp topographies, Yeo proxy network propagation, and `PCIst` / `LZC`.

# %%
tms_model = mm.JansenRitTMSExpr(tau_i=np.array([20.0]), g_conn=np.array([12.0]))
ic_p = mm.make_tms_ic(2, seed=0)
diff = data_utils.verify_exprvm_parity(tms_model, ic_p, np.zeros((1, 2, 1)))
print(f"JansenRitTMSExpr nvar={tms_model._nvar} | ExprVm max|Δ|={diff:.2e}")

ic_full = mm.make_tms_ic(68, seed=42)
intact = mm.run_tms_condition(
    w_pos, dk68["lengths_mm"], efield_w, leadfield, ic_full,
    tau_i=20.0, g_conn=12.0, t_cut_ms=1e6, stim_onset_ms=100.0, sim_len_ms=400.0,
)
print(f"Intact TMS-EEG — PCIst={intact['pcist']:.3f} | mean LZC={intact['lzc']:.3f} | EEG shape={intact['eeg'].shape}")
fig_23 = mm.plot_fig2_3_tep_overview(intact, yeo_nets, elec)
plt.show()

# %% [markdown]
# ## 3. Virtual Dissection Experiment: 20 ms vs 50 ms vs 100 ms Lesions (Fig. 4)
#
# We identify the maximally activated recurrent hubs from the intact TEP (`> mean + 1.2 SD` over `0–300 ms`, plus left M1), then re-run the exact same delayed C++ simulation while gating off incoming recurrent connections to those hubs at **+20 ms**, **+50 ms**, and **+100 ms** post-TMS.
#
# > **Important finding in this short deterministic proxy**: Rather than suppressing late GMFP as in Momi et al. (2023) Fig. 4, severing recurrent input here introduces a post-cut DC baseline offset (visible at `150–300 ms`) relative to the pre-TMS baseline, so late GMFP AUC *increases* `1.08–1.18×` across all three cuts and `Lesion 50 ms` raises `PCIst` (`3.968` vs Intact `3.888`). Replicating strict late TEP suppression requires pre-equilibrated states and subject-fitted parameters rather than illustrative forward settings.

# %%
hub_mask = mm.identify_target_hubs(intact["psp"], intact["t_rel_ms"], target_idx=m1_idx)
print(f"Virtual dissection hub mask: {int(hub_mask.sum())} nodes (incl. {[labels[i] for i in np.flatnonzero(hub_mask)[:5]]})")

conds = {"Intact": intact}
for lbl, t_rel_cut in (("Lesion 20 ms", 20.0), ("Lesion 50 ms", 50.0), ("Lesion 100 ms", 100.0)):
    res_c = mm.run_tms_condition(
        w_pos, dk68["lengths_mm"], efield_w, leadfield, ic_full,
        tau_i=20.0, g_conn=12.0, t_cut_ms=100.0 + t_rel_cut, lesion_mask=hub_mask,
        stim_onset_ms=100.0, sim_len_ms=400.0,
    )
    conds[lbl] = res_c
    late_m = (res_c["t_rel_ms"] >= 50.0) & (res_c["t_rel_ms"] <= 200.0)
    gmfp_auc = float(np.sum(np.sqrt(np.mean(res_c["eeg"][late_m] ** 2, axis=1))))
    print(f"  {lbl:>13s}: PCIst={res_c['pcist']:.3f} | LZC={res_c['lzc']:.3f} | Late GMFP AUC={gmfp_auc:.2f}")

fig_4 = mm.plot_fig4_virtual_dissection(conds, target_idx=m1_idx)
plt.show()

# %% [markdown]
# ## 4. Inhibitory Synaptic Time Constant `τ_i` Sweep & SVD Eigenmodes (Fig. 5)
#
# Using `tvb.simulator.backend.sweep`, we sweep the inhibitory synaptic time constant `τ_i ∈ {14, 17, 20, 23, 26, 30} ms`, project each run into 64-channel EEG space, compute its SVD eigenmodes, and inspect how early vs late TEP mode amplitudes covary with `τ_i`.

# %%
tau_vals = np.array([14.0, 17.0, 20.0, 23.0, 26.0, 30.0])
ns_sw = mm.build_tms_mosaic(
    w_pos, dk68["lengths_mm"], efield_w,
    tau_i=20.0, g_conn=12.0, stim_onset_ms=100.0, sim_len_ms=400.0, dt=0.5, tavg_period=1.0,
)
sw_tau = nb.sweep(
    ns_sw, 800,
    params={"model.tau_i": tau_vals},
    grid=False, initial_states=[ic_full], n_workers=3, monitor_period=2,
)
t_rel_sw = intact["t_rel_ms"]
base_m = intact["base_mask"]
svd_template_u = mm.compute_svd_eigenmodes(intact["eeg"], intact["t_rel_ms"])["u"]
svd_list = []
for k, tau_v in enumerate(tau_vals):
    y_k = sw_tau.tavg["ctx"][k]
    psp_k = y_k[:, 0, :, 0] - y_k[:, 1, :, 0]
    psp_kc = psp_k - psp_k[base_m].mean(axis=0, keepdims=True)
    eeg_k = (leadfield @ psp_kc.T).T
    svd_raw = mm.compute_svd_eigenmodes(eeg_k, t_rel_sw)
    svd_k = mm.align_svd_to_template(svd_raw, svd_template_u)
    svd_list.append(svd_k)
    print(
        f"  τ_i={tau_v:4.1f} ms | Mode 1: lat={svd_k['lat1_ms']:5.1f} ms, amp={svd_k['amp1']:6.2f} | "
        f"Mode 2: lat={svd_k['lat2_ms']:5.1f} ms, amp={svd_k['amp2']:6.2f}"
    )

fig_5 = mm.plot_fig5_tau_i_svd(tau_vals, svd_list, elec)
plt.show()

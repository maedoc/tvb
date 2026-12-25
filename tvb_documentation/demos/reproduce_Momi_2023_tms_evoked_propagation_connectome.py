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
# Using a **smooth time-gated lesion switch inside `JansenRitTMSExpr`** (`gate = 1 - lesion_mask * 0.5 * (1 + tanh((clk - t_cut) * 2))`, `conn_eff = gate * c_conn + c_stim`), we sever recurrent incoming connections to the maximally activated cortical hubs at **20 ms, 50 ms, and 100 ms** post-TMS (leaving the direct TMS pulse on `c_stim` ungated) and compare against the **intact** connectome inside C++ `mosaic.Simulator` with exact axonal delays. We quantify complexity with `tvb.analyzers.complexity.compute_pcist` and `compute_lzc`, and sweep inhibitory synaptic time constant $\tau_i$ via `backend.sweep` to inspect SVD eigenmodes 1 & 2.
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
print("Yeo proxy counts:", {k: len(v) for k, v in yeo_nets.items()})

# %% [markdown]
# ## 2. Declarative `JansenRitTMSExpr` Parity Check & Intact TMS-EEG Run (Figs. 2–3)
#
# We verify single-step C++ `ExprVm` parity of `JansenRitTMSExpr` against its synthesized NumPy `dfun`, simulate a 400 ms window (`-100` to `+300 ms` around a 5 ms single-pulse TMS stimulus delivered to left M1 via `mosaic.single_pulse_stim`), and inspect sensor-space butterfly waveforms, scalp topographies, Yeo proxy network propagation, and `PCIst` / `LZC`.

# %%
tms_model = mm.JansenRitTMSExpr(tau_i=np.array([20.0]))
ic_p = mm.make_tms_ic(2, seed=0)
diff = data_utils.verify_exprvm_parity(tms_model, ic_p, np.zeros((2, 2, 1)))
print(f"JansenRitTMSExpr nvar={tms_model._nvar} | ExprVm max|Δ|={diff:.2e}")

ic_full = mm.make_tms_ic(68, seed=42)
intact = mm.run_tms_condition(
    w_pos, dk68["lengths_mm"], efield_w, leadfield, ic_full,
    tau_i=20.0, g_conn=12.0, t_cut_ms=1e6, stim_onset_ms=100.0, sim_len_ms=400.0,
    subtract_sham=True,
)
print(f"Intact TMS-EEG — PCIst={intact['pcist']:.3f} | mean LZC={intact['lzc']:.3f} | EEG shape={intact['eeg'].shape}")
fig_23 = mm.plot_fig2_3_tep_overview(intact, yeo_nets, elec)
plt.show()

# %% [markdown]
# ## 3. Virtual Dissection Experiment: 20 ms vs 50 ms vs 100 ms Lesions (Fig. 4)
#
# We identify the maximally activated recurrent hubs from the intact TEP (`> mean + 1.2 SD` over `0–300 ms`, plus left M1), then re-run the exact same delayed C++ simulation while gating off incoming recurrent connections to those hubs at **+20 ms**, **+50 ms**, and **+100 ms** post-TMS. Each condition subtracts a matched unstimulated control (`psp_lesion_stim - psp_lesion_sham`) with identical `t_cut_ms` and `lesion_mask` to isolate the evoked TMS response from the static equilibrium shift induced by severing recurrent excitation.
#
# > **Scope / direction-of-effect caveat (Fig. 4 Panel C):** In Momi et al. (2023) Fig. 4 (fitted HCP-400 Schaefer-200 Laplacian connectome), early virtual lesions (20 ms, 50 ms) *reduce* the late (~100 ms) TEP component. Under this un-fitted DK-68 positive-SC proxy (severing incoming links to 3 hubs), **all three virtual lesions instead *increase* Late GMFP AUC (`50–200 ms`; `1.19× / 1.16× / 1.08×` Intact) and `PCIst` (`1.11× / 1.03× / 1.05×` Intact)** due to altered phase/damping dynamics rather than reproducing empirical early-lesion suppression. As a cross-check, we also evaluate the cached **HCP-400 Schaefer-200** connectome + real 62-channel BEM leadfield + SimNIBS L-M1 weights (`g_conn = 25.0`), where `PCIst` more than doubles and all three virtual lesions *reduce* Late GMFP AUC (`0.92× / 0.89× / 0.85×`). (DK-68 is retained for the main plots because it carries anatomical region labels for the 7 Yeo proxy networks and 3D scalp sensor coordinates.)

# %%
hub_mask = mm.identify_target_hubs(intact["psp"], intact["t_rel_ms"], target_idx=m1_idx)
print(f"Virtual dissection hub mask: {int(hub_mask.sum())} nodes (incl. {[labels[i] for i in np.flatnonzero(hub_mask)[:5]]})")

conds = {"Intact": intact}
late_m0 = (intact["t_rel_ms"] >= 50.0) & (intact["t_rel_ms"] <= 200.0)
intact_auc = float(np.sum(np.sqrt(np.mean(intact["eeg"][late_m0] ** 2, axis=1))))
print(f"  {'Intact':>13s}: PCIst={intact['pcist']:.3f} (1.00×) | LZC={intact['lzc']:.3f} | Late GMFP AUC (50–200 ms)={intact_auc:.2f} (1.00×)")
for lbl, t_rel_cut in (("Lesion 20 ms", 20.0), ("Lesion 50 ms", 50.0), ("Lesion 100 ms", 100.0)):
    res_c = mm.run_tms_condition(
        w_pos, dk68["lengths_mm"], efield_w, leadfield, ic_full,
        tau_i=20.0, g_conn=12.0, t_cut_ms=100.0 + t_rel_cut, lesion_mask=hub_mask,
        stim_onset_ms=100.0, sim_len_ms=400.0, subtract_sham=True,
    )
    conds[lbl] = res_c
    late_m = (res_c["t_rel_ms"] >= 50.0) & (res_c["t_rel_ms"] <= 200.0)
    gmfp_auc = float(np.sum(np.sqrt(np.mean(res_c["eeg"][late_m] ** 2, axis=1))))
    print(
        f"  {lbl:>13s}: PCIst={res_c['pcist']:.3f} ({res_c['pcist'] / intact['pcist']:.2f}×) | "
        f"LZC={res_c['lzc']:.3f} | Late GMFP AUC (50–200 ms)={gmfp_auc:.2f} ({gmfp_auc / intact_auc:.2f}×)"
    )

fig_4 = mm.plot_fig4_virtual_dissection(conds, target_idx=m1_idx)
plt.show()

# Cross-check virtual lesions on the cached HCP-400 Schaefer-200 connectome + BEM 62-ch leadfield + SimNIBS L-M1 weights
s200 = data_utils.load_hofsaehs2026_dataset()
s200_ic = mm.make_tms_ic(int(s200["n_regions"]), seed=42)
s200_m1 = int(np.argmax(s200["stim_weights"]))
s200_intact = mm.run_tms_condition(
    s200["sc_norm"], s200["tract_lengths"], s200["stim_weights"], s200["leadfield"], s200_ic,
    tau_i=20.0, g_conn=25.0, stim_onset_ms=100.0, sim_len_ms=400.0, subtract_sham=True,
)
s200_hubs = mm.identify_target_hubs(s200_intact["psp"], s200_intact["t_rel_ms"], target_idx=s200_m1)
s200_late0 = (s200_intact["t_rel_ms"] >= 50.0) & (s200_intact["t_rel_ms"] <= 200.0)
s200_iauc = float(np.sum(np.sqrt(np.mean(s200_intact["eeg"][s200_late0] ** 2, axis=1))))
print(
    f"\nHCP-400 Schaefer-200 cross-check (g_conn=25.0, hubs={int(s200_hubs.sum())}): "
    f"Intact PCIst={s200_intact['pcist']:.3f} | Late GMFP AUC={s200_iauc:.1f}"
)
for lbl, t_rel_cut in (("Lesion 20 ms", 20.0), ("Lesion 50 ms", 50.0), ("Lesion 100 ms", 100.0)):
    r_s = mm.run_tms_condition(
        s200["sc_norm"], s200["tract_lengths"], s200["stim_weights"], s200["leadfield"], s200_ic,
        tau_i=20.0, g_conn=25.0, t_cut_ms=100.0 + t_rel_cut, lesion_mask=s200_hubs,
        stim_onset_ms=100.0, sim_len_ms=400.0, subtract_sham=True,
    )
    lm = (r_s["t_rel_ms"] >= 50.0) & (r_s["t_rel_ms"] <= 200.0)
    auc_s = float(np.sum(np.sqrt(np.mean(r_s["eeg"][lm] ** 2, axis=1))))
    print(
        f"  {lbl:>13s}: PCIst={r_s['pcist']:.3f} ({r_s['pcist'] / s200_intact['pcist']:.2f}×) | "
        f"Late GMFP AUC={auc_s:.1f} ({auc_s / s200_iauc:.2f}×)"
    )

# %% [markdown]
# ## 4. Inhibitory Synaptic Time Constant `τ_i` Sweep & SVD Eigenmodes (Fig. 5)
#
# Using `tvb.simulator.backend.sweep`, we sweep the inhibitory synaptic time constant `τ_i ∈ {14, 17, 20, 23, 26, 30} ms` with matched sham subtraction (`stim_amp=0.0`), project each run into 64-channel EEG space, compute its SVD eigenmodes, and align modes via Hungarian matching (`scipy.optimize.linear_sum_assignment`) against the `τ_i = 20 ms` sweep template (`tmpl_idx = 2`). Panels A–C plot the representative `τ_i = 20 ms` eigenmodes, and Panel D annotates the transient Mode 2 resonant spike near `τ_i = 23 ms`.

# %%
tau_vals = np.array([14.0, 17.0, 20.0, 23.0, 26.0, 30.0])
ns_sw = mm.build_tms_mosaic(
    w_pos, dk68["lengths_mm"], efield_w,
    tau_i=20.0, g_conn=12.0, stim_onset_ms=100.0, sim_len_ms=400.0, dt=0.5, tavg_period=1.0,
)
ns_sham_sw = mm.build_tms_mosaic(
    w_pos, dk68["lengths_mm"], efield_w,
    tau_i=20.0, g_conn=12.0, stim_amp=0.0, stim_onset_ms=100.0, sim_len_ms=400.0, dt=0.5, tavg_period=1.0,
)
sw_tau = nb.sweep(
    ns_sw, 800,
    params={"model.tau_i": tau_vals},
    grid=False, initial_states=[ic_full], n_workers=3, monitor_period=2,
)
sw_sham = nb.sweep(
    ns_sham_sw, 800,
    params={"model.tau_i": tau_vals},
    grid=False, initial_states=[ic_full], n_workers=3, monitor_period=2,
)
t_rel_sw = intact["t_rel_ms"]
base_m = intact["base_mask"]
eeg_sw = []
for k in range(len(tau_vals)):
    y_k = sw_tau.tavg["ctx"][k]
    y_s = sw_sham.tavg["ctx"][k]
    psp_k = (y_k[:, 0, :, 0] - y_k[:, 1, :, 0]) - (y_s[:, 0, :, 0] - y_s[:, 1, :, 0])
    psp_kc = psp_k - psp_k[base_m].mean(axis=0, keepdims=True)
    eeg_sw.append((leadfield @ psp_kc.T).T)
tmpl_idx = int(np.argmin(np.abs(tau_vals - 20.0)))
svd_template_u = mm.compute_svd_eigenmodes(eeg_sw[tmpl_idx], t_rel_sw)["u"]
svd_list = []
for k, tau_v in enumerate(tau_vals):
    svd_raw = mm.compute_svd_eigenmodes(eeg_sw[k], t_rel_sw)
    svd_k = mm.align_svd_to_template(svd_raw, svd_template_u)
    svd_list.append(svd_k)
    print(
        f"  τ_i={tau_v:4.1f} ms | Mode 1: lat={svd_k['lat1_ms']:5.1f} ms, amp={svd_k['amp1']:6.2f} (ov={svd_k['overlap'][0]:.2f}) | "
        f"Mode 2: lat={svd_k['lat2_ms']:5.1f} ms, amp={svd_k['amp2']:6.2f} (ov={svd_k['overlap'][1]:.2f}) | "
        f"s[:3]={np.round(svd_k['s'][:3], 1).tolist()}"
    )

fig_5 = mm.plot_fig5_tau_i_svd(tau_vals, svd_list, elec, tmpl_idx=tmpl_idx)
plt.show()

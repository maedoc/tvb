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
# # Reproducing Shafiei et al. (2023): Neurophysiological Signatures of Cortical Micro-Architecture
#
# **Citation**: Shafiei, G., Fulcher, B. D., Voytek, B., Satterthwaite, T. D., Baillet, S., & Mišić, B. (2023).
# *Neurophysiological signatures of cortical micro-architecture*.
# **Nature Communications**, 14(1), 6000.
# DOI: [10.1038/s41467-023-41689-6](https://doi.org/10.1038/s41467-023-41689-6) (Paper **CC-BY 4.0**; data/code **BSD-3-Clause** at [`netneurolab/shafiei_megdynamics`](https://github.com/netneurolab/shafiei_megdynamics)).
#
# ## Biophysical Model & Equations
# Each cortical region $j$ is modeled by TVB's `models.JansenRit` neural-mass equations (postsynaptic potentials $y_0, y_1, y_2$ in mV; TVB integrates in ms):
#
# $$\ddot{y}_0 = A a\, S(y_1 - y_2) - 2a\dot{y}_0 - a^2 y_0,$$
# $$\ddot{y}_1 = A a \left(p_j(t) + C_2 S(C_1 y_0)\right) - 2a\dot{y}_1 - a^2 y_1,$$
# $$\ddot{y}_2 = B_j b_j C_4 S(C_3 y_0) - 2b_j\dot{y}_2 - b_j^2 y_2,$$
#
# with sigmoid $S(v) = \frac{2\nu_{\max}}{1 + e^{r(v_0 - v)}}$. We modulate the local inhibitory synaptic gain $B_j$ and inhibitory decay rate $b_j$ linearly along the empirical PET neurotransmitter receptor axis $z_j^{\mathrm{PET}}$:
#
# $$B_j = B_0 \left(1 + s_{\mathrm{rec}}\, z_j^{\mathrm{PET}}\right), \qquad b_j = b_0 \left(1 - 0.35\, s_{\mathrm{rec}}\, z_j^{\mathrm{PET}}\right),$$
#
# and project cortical pyramidal activity $(y_1 - y_2)$ through `monitors.MEG.from_region_gain` (32 tangential helmet sensors) and `monitors.TemporalAverage` (region-level LFPs).
#
# **TVB Unit Conversions**: Unscaled Jansen–Rit parameters are $a = 0.1\,\mathrm{ms}^{-1}$ ($100\,\mathrm{s}^{-1}$), $b_0 = 0.05\,\mathrm{ms}^{-1}$ ($50\,\mathrm{s}^{-1}$), $A = 3.25\,\mathrm{mV}$, $B_0 = 22.0\,\mathrm{mV}$ (`dt = 1.0 ms`, monitor period `5.0 ms`, $f_s = 200\,\mathrm{Hz}$). In `run_jansen_rit_meg` below, all four are uniformly time-rescaled by $s_0 = 1.65$ ($a = 0.165\,\mathrm{ms}^{-1}$, $b_0 = 0.0825\,\mathrm{ms}^{-1}$, $A = 5.3625\,\mathrm{mV}$, $B_0 = 36.3\,\mathrm{mV}$; preserving $A/a$ and $B_0/b_0$) to shift baseline oscillations from $\sim 5.8\,\mathrm{Hz}$ to $\sim 9.4\,\mathrm{Hz}$ alpha.
#
# ## Paper vs. Demo Scope
# | Aspect | Shafiei et al. (2023) | This Demo |
# |---|---|---|
# | Empirical data | HCP resting-state MEG `hctsa` (6,880 features) + 18 PET receptors + 27 microstructural maps (Schaefer-100/400) | Live cached Schaefer-100 `avg_hctsafeat_schaefer100.npy`, `receptor_data_scale100.csv`, `all_microsc_schaefer100.npy` |
# | Connectome | Schaefer-100 / 400 cortical parcels | TVB bundled `connectivity_68.zip` (DK-68) with **within-hemisphere MNI centroid matching** (`Schaefer_100_centres.txt`, mean distance ≈ 11 mm) |
# | Dynamics features | Full `hctsa` library + spatial-autocorrelation-preserving spin nulls | TVB `analyzers.spectral` (`compute_welch_psd`, `detrend_one_over_f`, `compute_bandpower`, `compute_peak_frequency`) & `analyzers.complexity` (`compute_spectral_entropy`, `compute_lzc` at 100 Hz) |
# | Forward model | HCP individual MEG source reconstruction (LCMV) | `monitors.MEG.from_region_gain` (32-sensor Biot-Savart `1/r³` tangential-dipole helmet proxy) + `TemporalAverage` |
# | Jansen–Rit time scale | Empirical MEG analysis (no NMM) | Uniform `s_0 = 1.65` rescaling of `(A, B_0, a, b_0)` (preserving `A/a`, `B_0/b_0`) to center baseline oscillations near `~9.4 Hz` alpha |

# %% [markdown]
# ## 1. Empirical Resting-State MEG `hctsa` vs. PET Receptor & Micro-Architecture Maps (Figs. 1–4)
#
# We download the live Schaefer-100 dataset from `netneurolab/shafiei_megdynamics`, extract the dominant neurophysiological axis (PC1 via SVD, oriented with intracortical `myelinmap`), and correlate it against all 18 PET neurotransmitter receptor maps and all 45 micro-architectural maps (note that the source `all_microsc_schaefer100.npy` bundle includes several PET maps such as `D1`, `5HT1a`, `MOR`, and `NET` alongside structural/cellular maps).

# %%
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
from tvb.simulator import integrators, models, monitors
from tvb.simulator.mosaic import NetworkSet, Simulator, Subnetwork, intra
from tvb.simulator.mosaic.coupling import SigmoidalJansenRit
from paper_reproductions import data_utils, shafiei2023 as sh

ds = sh.load_shafiei_dataset(seed=42)
hctsa = ds["hctsa"]
receptors = ds["receptors"]
microsc = ds["microsc"]

pca = sh.compute_hctsa_pc1(hctsa)
pc1 = sh.orient_pc1_with_myelin(pca["pc1"], microsc, ds["microsc_labels"])
rec_corrs = sh.correlate_map_table(pc1, receptors, ds["receptor_names"])
micro_corrs = sh.correlate_map_table(pc1, microsc, ds["microsc_labels"])
emp_feats = sh.compute_emp_feature_summary(hctsa, ds["feature_names"])

# Compute first principal component of the 18 PET receptor maps
rz = (receptors - receptors.mean(axis=0)) / np.maximum(receptors.std(axis=0), 1e-12)
ur, sr, _ = np.linalg.svd(rz, full_matrices=False)
rec_pc1 = sh.orient_pc1_with_myelin(ur[:, 0] * sr[0], microsc, ds["microsc_labels"])
rec_pc1 = (rec_pc1 - rec_pc1.mean()) / max(rec_pc1.std(), 1e-12)

print(
    f"Loaded hctsa {hctsa.shape} (valid={pca['n_valid']}), "
    f"receptors {receptors.shape}, microsc {microsc.shape}, synthetic={ds['is_synthetic']}"
)
print(f"hctsa PC1 variance explained: {100.0 * pca['var_exp'][0]:.1f}% | PC2: {100.0 * pca['var_exp'][1]:.1f}%")
print("Top 5 PET receptors vs hctsa PC1:", [(k, round(r, 3)) for k, r, _ in rec_corrs[:5]])
print("Top 5 micro-arch maps vs hctsa PC1:", [(k, round(r, 3)) for k, r, _ in micro_corrs[:5]])
if "perm_en" in emp_feats and "ac1" in emp_feats:
    print(
        f"Empirical hctsa anchors vs PC1: AC_1 r={pearsonr(pc1, emp_feats['ac1']).statistic:+.3f} | "
        f"EN_PermEn r={pearsonr(pc1, emp_feats['perm_en']).statistic:+.3f} "
        "(negative r(entropy, PC1) = higher-myelin sensory cortex is more rhythmic)"
    )

fig_emp = sh.plot_empirical_overview(pc1, pca["var_exp"], rec_corrs, micro_corrs, ds["is_synthetic"])
plt.show()

# %% [markdown]
# ## 2. Receptor-Modulated Whole-Brain TVB `JansenRit` Model + `monitors.MEG`
#
# We explicitly construct TVB's `models.JansenRit` on `connectivity_68.zip` (DK-68) inside `mosaic.Subnetwork`, mapping the empirical Schaefer-100 PET receptor axis onto regional inhibitory gain $B_j$ and inhibitory decay rate $b_j$. We attach **both** `monitors.TemporalAverage` (for parcel-level pyramidal PSP `y1 - y2`) and `monitors.MEG.from_region_gain` (32 tangential helmet sensors).

# %%
dk68 = data_utils.load_dk68_connectome(speed_m_s=10.0)
w_sc = dk68["weights"]
lengths_mm = dk68["lengths_mm"]
n_nodes = w_sc.shape[0]
emp_pc1_68, map_dist_mm = sh.map_schaefer100_to_dk68(pc1, ds["schaefer_centres"], dk68["centres"])
rec_axis_68, _ = sh.map_schaefer100_to_dk68(rec_pc1, ds["schaefer_centres"], dk68["centres"])
rec_axis_68 = np.clip(rec_axis_68, -2.2, 2.2)
meg_gain = sh.build_meg_leadfield(dk68["centres"], n_sensors=32)
print(f"Centroid-aligned Schaefer-100 -> DK-68 mean nearest-neighbor distance: {map_dist_mm:.1f} mm")

def run_jansen_rit_meg(s_rec: float, sim_ms: float = 9000.0, burn_ms: float = 2000.0, seed: int = 42):
    # Uniform time-rescaling s_0=1.65 (preserving A/a, B/b) centers baseline JansenRit near ~9.2 Hz alpha
    # (unscaled mu=0.22 oscillates near ~5.8 Hz under TVB's stochastic defaults).
    s0 = 1.65
    b_amp = np.clip(22.0 * (1.0 + s_rec * rec_axis_68), 10.0, 38.0) * s0
    b_rate = np.clip(0.05 * (1.0 - 0.35 * s_rec * rec_axis_68), 0.025, 0.085) * s0
    jr_model = models.JansenRit(
        A=np.full(n_nodes, 3.25 * s0),
        B=b_amp,
        a=np.full(n_nodes, 0.1 * s0),
        b=b_rate,
        mu=np.full(n_nodes, 0.22),
        variables_of_interest=("y0", "y1", "y2"),
    )
    nsig = np.zeros((6, n_nodes), dtype=np.float64)
    nsig[4, :] = 0.018
    sn = Subnetwork(
        name="cortex",
        model=jr_model,
        scheme=integrators.EulerStochastic(
            dt=1.0,
            noise=integrators.noise.Additive(nsig=nsig, noise_seed=seed),
        ),
        nnodes=n_nodes,
        monitors=[monitors.TemporalAverage(period=5.0)],
    )
    sn.projections = [
        intra(
            sn,
            source_cvar=["y1", "y2"],
            target_cvar="y1",
            weights=w_sc,
            lengths=lengths_mm,
            cv=10.0,
            coupling=SigmoidalJansenRit(a=0.45),
        )
    ]
    meg_mon = monitors.MEG.from_region_gain(
        meg_gain,
        period=5.0,
        variables_of_interest=[1, 2],
    )
    sim = Simulator(
        nets=NetworkSet(subnets=[sn]).configure(),
        monitors=[meg_mon],
        simulation_length=sim_ms,
        backend="cpp",
    ).configure()
    res = sim.run(initial_conditions=[np.zeros((6, n_nodes, 1), dtype=np.float32)])
    t_ms, reg_out = sim.local_results["cortex"][0]
    _, meg_out = res[0]
    keep = t_ms >= burn_ms
    lfp = np.asarray(reg_out[keep, 1, :, 0] - reg_out[keep, 2, :, 0], dtype=np.float64)
    meg_ts = np.asarray(meg_out[keep, 0, :, 0] - meg_out[keep, 1, :, 0], dtype=np.float64)
    return lfp, meg_ts

lfp_hom, _ = run_jansen_rit_meg(s_rec=0.0, seed=42)
lfp_het, meg_het = run_jansen_rit_meg(s_rec=0.22, seed=42)
print(f"Simulated LFP shape: {lfp_het.shape} | MEG sensor shape: {meg_het.shape} (fs=200 Hz)")

# %% [markdown]
# ## 3. Spectral & Complexity Sweep Comparing Homogeneous vs. Receptor-Modulated Networks
#
# We evaluate TVB's native `analyzers.spectral` (`compute_welch_psd`, `detrend_one_over_f`, `compute_bandpower`, `compute_peak_frequency`) and `analyzers.complexity` (`compute_spectral_entropy`, and `compute_lzc` subsampled at 100 Hz) across a sweep of receptor heterogeneity strengths $s_{\mathrm{rec}}$. Notice that **negative** `r(spec_ent, emp_pc1)` matches the empirical sign (`r(PC1, EN_PermEn) = -0.830`), because high-myelin sensory cortex is more rhythmic and lower-entropy than association cortex. Both Fig. 2b and Fig. 2c use identical `9 s` runs (`7 s` post-burn-in).

# %%
from tvb.analyzers import spectral as tvb_spec
fs_hz = 200.0
hom_feat = sh.extract_spectral_complexity_features(lfp_hom, fs_hz)
het_feat = sh.extract_spectral_complexity_features(lfp_het, fs_hz)
meg_f, meg_psd = tvb_spec.compute_welch_psd(meg_het, fs=fs_hz, nperseg=512, axis=0)
meg_psd_mean = meg_psd.mean(axis=1)

sweep_s = np.array([0.0, 0.08, 0.16, 0.22, 0.30])
sweep_r_ent = np.zeros(len(sweep_s))
sweep_r_lzc = np.zeros(len(sweep_s))
for idx, s_val in enumerate(sweep_s):
    lfp_i, _ = run_jansen_rit_meg(s_rec=float(s_val), sim_ms=9000.0, burn_ms=2000.0, seed=42)
    feat_i = sh.extract_spectral_complexity_features(lfp_i, fs_hz)
    sweep_r_ent[idx] = float(pearsonr(emp_pc1_68, feat_i["spec_ent"]).statistic)
    sweep_r_lzc[idx] = float(pearsonr(emp_pc1_68, feat_i["lzc"]).statistic)
    print(
        f"s_rec={s_val:.2f} | peak_f={feat_i['peak_f'].mean():.2f} Hz "
        f"| 1/f slope={feat_i['slope'].mean():.2f} "
        f"| r(ent, emp)={sweep_r_ent[idx]:+.3f} | r(lzc, emp)={sweep_r_lzc[idx]:+.3f}"
    )

fig_tvb = sh.plot_tvb_receptor_comparison(
    emp_pc1_68,
    rec_axis_68,
    hom_feat,
    het_feat,
    sweep_s,
    sweep_r_ent,
    sweep_r_lzc,
    meg_f,
    meg_psd_mean,
)
plt.show()

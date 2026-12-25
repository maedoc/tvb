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
# # Reproducing Montemurro et al. (2024): Aging Alpha Slowing & Aperiodic `1/f` Flattening
#
# **Citation**: Montemurro, S., Borek, D., Marinazzo, D., Zago, S., Masina, F., Napoli, E.,
# Filippini, N., & Arcara, G. (2024). *Aperiodic component of EEG power spectrum and cognitive
# performance are modulated by education in aging.* **Scientific Reports**, 14(1), 15111.
# DOI: [10.1038/s41598-024-66049-2](https://doi.org/10.1038/s41598-024-66049-2) (**CC-BY 4.0**).
#
# **Dataset**: MPI-Leipzig Mind-Brain-Body (**LEMON**) open preprocessed eyes-closed EEG via GWDG
# HTTPS (Babayan et al., 2019, *Scientific Data* 6:180308, `10.1038/sdata.2018.308`).
#
# ## Separating Periodic Alpha Slowing from Aperiodic `1/f` Flattening
# Healthy aging alters **both** components of the posterior eyes-closed EEG power spectrum:
#
# $$\log_{10} P(f) = b - \chi \log_{10} f + P_{\mathrm{periodic}}(f).$$
#
# In TVB's `models.JansenRit` on the 68-region DK connectome (`connectivity_68.zip`) projected through
# a 19-channel 10–20 `monitors.EEG.from_region_gain` leadfield, we map a 2D grid over **inhibitory
# gain $B$** (inverse E/I proxy: $\downarrow B \Rightarrow \uparrow A/B$) and **inhibitory synaptic
# rate $b$** ($\downarrow b \Rightarrow$ slower IPSP decay), plus an axonal conduction-velocity (`cv`)
# control sweep, directly extracting $\chi$ via `spectral.detrend_one_over_f` and IAPF via
# `spectral.compute_peak_frequency`.
#
# ## Paper vs. Demo Scope
# | Aspect | Montemurro et al. (2024) | This Demo |
# |---|---|---|
# | Cohort | LEMON (`N=179` young & older adults) | Full `META_File_IDs_...csv` age counts + **3-subj/group EC mini-cohort** (`Young`: `sub-010003,17,22`, `Older`: `sub-010002,04,06`; first 60 s) |
# | Spectral parameterization | `specparam` / `FOOOF` aperiodic + IAPF | **Alpha + beta masked (`7–13, 13–28 Hz`) + `peak_z=1.0`** `spectral.detrend_one_over_f` (`5–40 Hz`, plus `3–40 Hz` range check) |
# | Mechanistic TVB extension | Empirical aging & education analysis | Whole-brain `JansenRit` (DK-68, baseline `b=0.062`) 2D `(b, B)` sweep (`3–15 Hz` IAPF band) + weak (`a=0.45`) vs. **strong (`a=10.0`)** `cv` control |
# | Education covariate | Headline aging moderator | Parsed & printed per participant (full `META_LEMON.csv` education counts + mini-cohort age–education confound explicitly disclosed) |
# | Note on individual variability | Group-level IAPF slows with age | 3-subj/group medians ± IQRs dampen single-subject exceptions (still illustrative, not inferential) |

# %% [markdown]
# ## 1. Empirical LEMON Resting-State Eyes-Closed EEG Mini-Cohort
#
# We download `META_File_IDs_...csv` and **3 young (`20–25 yr`) + 3 older (`65–70 yr`)** preprocessed
# eyes-closed `.set/.fdt` recordings from GWDG HTTPS, extract the 9 common posterior parieto-occipital
# channels, and fit the aperiodic `1/f` background after masking out the broad `7–13 Hz` alpha peak
# (preventing the ~5× `2 Hz` overshoot observed when fitting across the alpha bump).

# %%
import os
os.environ["TVB_SILENCE_GPU_WARNING"] = "1"

import matplotlib.pyplot as plt
import numpy as np
from tvb.datatypes.sensors import SensorsEEG
from tvb.simulator import integrators, models, monitors
from tvb.simulator.backend.cpp import notebook as nb
from tvb.simulator.mosaic import NetworkSet, Subnetwork, intra
from tvb.simulator.mosaic.coupling import SigmoidalJansenRit

from paper_reproductions import montemurro2024 as m24

ds = m24.load_montemurro2024_dataset(max_seconds=60.0, seed=42)
emp_sum = m24.summarize_lemon_groups(ds["groups"])
print(
    f"Synthetic fallback: {ds['is_synthetic']} | Full META: "
    f"Young={ds['meta_summary']['young']}, Older={ds['meta_summary']['older']} (total={ds['meta_summary']['total']})"
)
if ds["meta_summary"].get("older_edu"):
    print(f"  Full META Older Education: {ds['meta_summary']['older_edu']}")
    print(f"  Full META Young Education: {ds['meta_summary']['young_edu']}")
for label in ("Young", "Older"):
    s = emp_sum[label]
    print(
        f"  {label:5s} (n={s['n']}): αβ-masked 1/f χ(5-40)={s['exponent'][1]:.2f} "
        f"[{s['exponent'][0]:.2f}, {s['exponent'][2]:.2f}] (R²={s['fit_r2']:.2f}) | "
        f"χ(3-40)={s['exponent_3_40'][1]:.2f} (R²={s['fit_r2_3_40']:.2f}) | "
        f"med IAPF_per={s['iapf_periodic'][1]:.2f} Hz [{s['iapf_periodic'][0]:.2f}, {s['iapf_periodic'][2]:.2f}]"
    )
    for rec, it in zip(ds["groups"][label], s["items"]):
        print(
            f"      {rec['sid']} | Age={rec['age']} | Edu={rec['education']} | Sex={rec.get('gender','n/a')} | "
            f"χ_5-40={it['exponent']:.2f} (raw={it['exponent_tvb_raw']:.2f}, R²={it['fit_r2']:.2f}) | "
            f"χ_3-40={it['exponent_3_40']:.2f} (R²={it['fit_r2_3_40']:.2f}) | IAPF_per={it['iapf_periodic']:.2f} Hz"
        )
print(
    "  NOTE (confound disclosure): In this 6-subject mini-cohort, Education is 100% confounded "
    "with Age (3/3 Young = Gymnasium, 3/3 Older = Realschule) and Sex (3/3 Older = female); "
    "independent moderation tests require the full LEMON cohort (Older includes Gymnasium & Realschule)."
)

fig_emp = m24.plot_empirical_lemon(emp_sum, ds["meta_summary"], is_synthetic=bool(ds["is_synthetic"]))
plt.show()

# %% [markdown]
# ## 2. Visible TVB `JansenRit` + 10–20 `monitors.EEG` Aging Manifold Sweep
#
# We explicitly construct TVB's `models.JansenRit` on DK-68 (`connectivity_68.zip`) with
# `monitors.EEG.from_region_gain` and run a 2D `nb.sweep(..., grid=True)` across inhibitory decay
# rate $b \in [0.042, 0.052, 0.062, 0.072]\,\mathrm{ms}^{-1}$ and inhibitory gain
# $B \in [17, 22, 27, 32]\,\mathrm{mV}$.

# %%
setup = m24.build_dk68_eeg_setup()
w_sc = setup["weights"]
lengths_mm = setup["lengths"]
gain_19x68 = setup["gain"]
ch_1020 = setup["ch_names"]
n_nodes = w_sc.shape[0]

sensors_1020 = SensorsEEG(labels=np.array(ch_1020), locations=setup["sensor_locations"])
eeg_mon = monitors.EEG.from_region_gain(
    gain_19x68,
    sensors=sensors_1020,
    period=4.0,
    variables_of_interest=[0, 1],
)


def make_jr_network(cv_m_s: float = 10.0, coupling_a: float = 0.45) -> NetworkSet:
    jr = models.JansenRit(
        A=np.full(n_nodes, 3.25),
        B=np.full(n_nodes, 22.0),
        a=np.full(n_nodes, 0.10),
        b=np.full(n_nodes, 0.062),
        mu=np.full(n_nodes, 0.22),
        variables_of_interest=("y1", "y2"),
    )
    nsig = np.zeros((6, n_nodes), dtype=np.float64)
    nsig[4, :] = 0.025  # Diffusion D = nsig; TVB noise amplitude g = sqrt(2 * nsig) ≈ 0.224.
    sn = Subnetwork(
        name="ctx",
        model=jr,
        scheme=integrators.EulerStochastic(
            dt=0.5,
            noise=integrators.noise.Additive(nsig=nsig, noise_seed=42),
        ),
        nnodes=n_nodes,
    )
    sn.projections = [
        intra(
            sn,
            source_cvar=["y1", "y2"],
            target_cvar="y1",
            weights=w_sc,
            lengths=lengths_mm,
            cv=cv_m_s,
            coupling=SigmoidalJansenRit(a=coupling_a),
        )
    ]
    return NetworkSet(subnets=[sn]).configure()


b_vals = np.array([0.042, 0.052, 0.062, 0.072], dtype=np.float64)
B_vals = np.array([17.0, 22.0, 27.0, 32.0], dtype=np.float64)
nets_grid = make_jr_network(cv_m_s=10.0)

sw_grid = nb.sweep(
    nets_grid,
    simulation_length=12000.0,
    burn_in_ms=2000.0,
    monitor_period_ms=4.0,
    seed=42,
    device="cpu",
    grid=True,
    **{"ctx.b": b_vals, "ctx.B": B_vals},
)
src_g = np.asarray(sw_grid.tavg["ctx"], dtype=np.float64)
eeg_g = (src_g[:, :, 0, :, 0] - src_g[:, :, 1, :, 0]) @ eeg_mon.gain.T
fs_sim = 250.0
print(f"2D grid sweep elapsed: {sw_grid.elapsed_seconds:.2f} s | grid={sw_grid.grid_shape} | EEG={eeg_g.shape}")

exp_grid = np.zeros((len(b_vals), len(B_vals)), dtype=np.float64)
iapf_grid = np.zeros_like(exp_grid)
for i in range(len(b_vals)):
    for j in range(len(B_vals)):
        k = i * len(B_vals) + j
        m = m24.analyze_aperiodic_and_alpha(
            eeg_g[k].T, fs_sim, ch_1020, m24.POST_LABELS, alpha_band=(3.0, 15.0)
        )
        exp_grid[i, j] = m["exponent"]
        iapf_grid[i, j] = m["iapf_raw"]

print(f"1/f χ range across (b, B): [{exp_grid.min():.2f}, {exp_grid.max():.2f}]")
print(f"IAPF range across (b, B): [{iapf_grid.min():.2f}, {iapf_grid.max():.2f}] Hz")
print(
    f"Aging shift proxy (b=0.062, B=27 -> B=17): χ {exp_grid[2, 2]:.2f} -> {exp_grid[2, 0]:.2f} | "
    f"Slowing (b=0.072 -> 0.052 at B=22): IAPF {iapf_grid[3, 1]:.2f} -> {iapf_grid[1, 1]:.2f} Hz"
)

# %% [markdown]
# ## 3. Conduction-Velocity Control Sweep (Weak `a=0.45` vs. Strong `a=10.0` Coupling)
#
# Varying long-range axonal conduction velocity $v \in [2, 4, 7, 10, 14]\,\mathrm{m/s}$ under
# **both** weak coupling (`SigmoidalJansenRit(a=0.45)`) and strong coupling (`a=10.0`) shows
# that both regimes exhibit weak delay sensitivity here: weak coupling is essentially invariant
# (`IAPF = 9.05 Hz`, `χ = 1.96–1.97`), while strong coupling produces only modest shifts
# (`IAPF: 9.09 -> 9.07 Hz`, Δ = `0.02 Hz`; `χ: 1.90 -> 1.96`, Δ = `0.06`).

# %%
cv_vals = np.array([2.0, 4.0, 7.0, 10.0, 14.0], dtype=np.float64)
cv_iapf = np.zeros(len(cv_vals), dtype=np.float64)
cv_exp = np.zeros(len(cv_vals), dtype=np.float64)
cv_iapf_strong = np.zeros(len(cv_vals), dtype=np.float64)
cv_exp_strong = np.zeros(len(cv_vals), dtype=np.float64)
for idx, cv in enumerate(cv_vals):
    sw_w = nb.sweep(
        make_jr_network(cv_m_s=float(cv), coupling_a=0.45),
        simulation_length=10000.0,
        burn_in_ms=2000.0,
        monitor_period_ms=4.0,
        seeds=[42],
        device="cpu",
    )
    sw_s = nb.sweep(
        make_jr_network(cv_m_s=float(cv), coupling_a=10.0),
        simulation_length=10000.0,
        burn_in_ms=2000.0,
        monitor_period_ms=4.0,
        seeds=[42],
        device="cpu",
    )
    ec_w = (np.asarray(sw_w.tavg["ctx"], dtype=np.float64)[0, :, 0, :, 0] - np.asarray(sw_w.tavg["ctx"], dtype=np.float64)[0, :, 1, :, 0]) @ eeg_mon.gain.T
    ec_s = (np.asarray(sw_s.tavg["ctx"], dtype=np.float64)[0, :, 0, :, 0] - np.asarray(sw_s.tavg["ctx"], dtype=np.float64)[0, :, 1, :, 0]) @ eeg_mon.gain.T
    mc_w = m24.analyze_aperiodic_and_alpha(ec_w.T, fs_sim, ch_1020, m24.POST_LABELS, alpha_band=(3.0, 15.0))
    mc_s = m24.analyze_aperiodic_and_alpha(ec_s.T, fs_sim, ch_1020, m24.POST_LABELS, alpha_band=(3.0, 15.0))
    cv_iapf[idx], cv_exp[idx] = mc_w["iapf_raw"], mc_w["exponent"]
    cv_iapf_strong[idx], cv_exp_strong[idx] = mc_s["iapf_raw"], mc_s["exponent"]
    print(
        f"  cv={cv:4.1f} m/s | weak(a=0.45): IAPF={cv_iapf[idx]:.2f} Hz, χ={cv_exp[idx]:.2f} "
        f"| strong(a=10.0): IAPF={cv_iapf_strong[idx]:.2f} Hz, χ={cv_exp_strong[idx]:.2f}"
    )

fig_tvb = m24.plot_tvb_aging_manifold(
    b_vals, B_vals, exp_grid, iapf_grid, cv_vals, cv_iapf, cv_exp,
    cv_iapf_strong=cv_iapf_strong, cv_exp_strong=cv_exp_strong,
)
plt.show()

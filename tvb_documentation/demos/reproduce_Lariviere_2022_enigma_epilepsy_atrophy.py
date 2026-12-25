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
# # ENIGMA-Epilepsy Network Atrophy & TVB Virtual Resection (Companion Extension to Larivière et al., 2022)
#
# **Citation**: Larivière, S., Royer, J., Rodríguez-Cruces, R., Paquola, C., Caligiuri, M. E., Gambardella, A., Concha, L., Keller, S. S., Cendes, F., Yasuda, C. L., Bonilha, L., Gleichgerrcht, E. L., Focke, N. K. N., Domin, M., von Podewils, F., Langner, S., Rummel, C., Wiest, R., Martin, P., Kotikalapudi, R., ..., Bernasconi, N., & Bernhardt, B. C. (2022).
# *Structural network alterations in focal and generalized epilepsy assessed in a worldwide ENIGMA study follow axes of epilepsy risk gene expression*.
# **Nature Communications**, 13, 4320.
# DOI: [10.1038/s41467-022-31730-5](https://doi.org/10.1038/s41467-022-31730-5).
# License: **CC-BY 4.0** (data: `MICA-MNI/ENIGMA`, BSD 3-Clause).
#
# > **Paper-Identity Note:** *Nat. Commun.* 13:4320 analyzes **structural covariance networks** (`578` TLE, `288` IGE, `1,328` HC; clustering, path length, small-world index at density `K = 0.08`, sweep `0.05–0.50` vs. `1,000` random nets) and **AHBA epilepsy risk-gene expression** (HS `r = 0.33, p_spin = 0.0028`; IGE `r = 0.31, p_spin = 0.0032`), and explicitly reports in **Supp. Fig. 2** that cortical atrophy does **not** explain covariance changes (`r = 0.097` TLE, `r = -0.058` IGE). The SC/FC neighbor-atrophy epicenter likelihood, hub deletion, and TVB `Epileptor2D` virtual resection below are an **illustrative atrophy-informed companion extension** on the same ENIGMA-Epilepsy 82-ROI datasets (epicenter/atrophy mapping relates to companion ENIGMA-Epilepsy papers such as Larivière et al., 2020/2021, *not* *Nat. Commun.* 13:4320).
#
# ## Mathematical Formulation
# We seed TVB's whole-brain `models.Epileptor2D` on the exact 82-node cortico-subcortical HCP connectome (68 Desikan-Killiany cortical + 14 subcortical gray-matter ROIs, excluding lateral ventricles `LLatVent`/`RLatVent`):
#
# $$\dot{x}_{1,i} = -x_{1,i}^3 - 2 x_{1,i}^2 + 1 - z_i + I_{\mathrm{ext}}, \qquad \dot{z}_i = r \Big( 4 (x_{1,i} - x_{0,i}) - z_i + K_s \sum_{j=1}^{82} W_{ij}(x_{1,j} - x_{1,i}) \Big).$$
#
# Syndrome-specific epileptogenicity $x_{0,i}$ is parameterized directly from empirical ENIGMA-Epilepsy atrophy $d_{\mathrm{ICV},i}$:
#
# $$x_{0,i} = x_{0,\mathrm{base}} + k_{\mathrm{atr}} \max(0, -d_{\mathrm{ICV},i}),$$
#
# where negative `d_icv` (thinner cortex / smaller subcortical volume, e.g. `Lhippo` in L-TLE, `Rhippo` in R-TLE, bilateral thalamus in GGE) shifts nodes closer to or above the seizure threshold ($x_{0,\mathrm{crit}} \approx -2.062$ for `Iext=3.1, c=1.0, r=0.002`). Under `Difference` coupling with $K_s < 0$ (and `lengths = 0`, instantaneous coupling), seizing regions ($x_{1,j} > x_{1,i}$) suppress the slow permittivity variable $z_i$ of SC-connected neighbors, recruiting them into ictal discharge.
#
# *Quenching note on unnormalized `W`:* Because `w_norm = w / w.max()` is **not row-normalized**, `Rhippo` (`row sum = 19.37`) and `Lhippo` (`row sum = 17.30`) experience strong coupling pull. At large `|Ks|` (`≥ 0.18`), non-seizing neighbors add positive `dz/dt` to the seizing `Rhippo` epicenter, **quenching its burst** before recruitment spreads (`R-TLE` drops `82/82 → 1/82`!). Note also that `tract_lengths = 1 / max(w_norm, 1e-3)` on `Connectivity` is a dimensionless topological proxy (HCP Euclidean/fiber lengths in mm are not bundled in `MICA-MNI/ENIGMA`).
#
# ## Paper vs. Demo Scope
# | Aspect | Larivière et al. (2022) | This Demo |
# |---|---|---|
# | Cohort data | Worldwide ENIGMA-Epilepsy structural covariance (`578` TLE, `288` IGE, `1,328` HC) | Live `MICA-MNI/ENIGMA` 82-ROI atrophy summary CSVs (`allepi`, `gge`, `tlemtsl`, `tlemtsr`: 68 CT + 14 SubVol; note positive `d_icv` in `Lamyg`/`Ramyg` in TLE) |
# | Connectome | Subject-level structural covariance graphs (`K = 0.08`, sweep `0.05–0.50` vs. `1,000` random nets) | Normative HCP `strucMatrix_with_sctx.csv` & `funcMatrix_with_sctx.csv` `(82, 82)` (`lengths=0` instantaneous in Epileptor) |
# | Graph & gene analysis | Clustering, path length, small-world index + AHBA risk genes (HS `r = 0.33`, IGE `r = 0.31`; Supp. Fig. 2 atrophy null `r = 0.097/-0.058`) | Companion atrophy-informed workflow: SC/FC neighbor-atrophy epicenter likelihood + `tvb.analyzers.graph` (`betweenness_bin`, `efficiency_bin`, `sequential_targeted_deletion`) |
# | Generative model | Static structural-covariance / risk-gene associations | Illustrative TVB `Epileptor2D` whole-brain propagation (`4000 ms`, `period=10 ms`), matched `nb.sweep` over `Ks`, and virtual resection |

# %% [markdown]
# ## 1. Load Live ENIGMA-Epilepsy 82-ROI Atrophy Maps & Epicenter Correlations
#
# We fetch the 4 ENIGMA-Epilepsy syndrome summary-statistic tables alongside the matching 82×82 HCP structural and functional connectomes, verify ROI label alignment, and compute SC/FC-weighted neighbor-atrophy correlations.

# %%
import numpy as np
import matplotlib.pyplot as plt
from tvb.simulator import integrators, models, monitors
from tvb.simulator.backend.cpp import notebook as nb
from tvb.simulator.mosaic import NetworkSet, Simulator, Subnetwork, intra
from tvb.simulator.mosaic.coupling import Difference
from paper_reproductions import lariviere2022 as lar

data = lar.load_lariviere2022_data()
conn = lar.build_enigma82_connectivity(data["sc"], data["labels"])
epi_stats = lar.compute_epicenter_stats(data["d_icv"], data["sc"], data["fc"], data["labels"])
print(f"Source: {data['source']} | SC: {data['sc'].shape} | FC: {data['fc'].shape} | ROIs: {len(data['labels'])}")
for syn in lar.SYNDROMES:
    st = epi_stats[syn]
    print(f"  {syn:8s}: r_SC={st['r_sc']:+.3f}, r_FC={st['r_fc']:+.3f}, top epicenter={st['top_label']}")
fig_emp = lar.plot_empirical_enigma(data, epi_stats)
plt.show()

# %% [markdown]
# ## 2. Graph Hubness & Targeted Deletion Robustness (`tvb.analyzers.graph`)
#
# Using TVB's built-in graph analyzers, we quantify binary betweenness centrality, global/local efficiency, and robustness under sequential targeted deletion of the highest strength, degree, and betweenness hubs.

# %%
gmetrics = lar.compute_graph_metrics(conn, density=0.20)
print(
    f"Binary global efficiency — 20% density: {gmetrics['eff_global'][0]:.3f} | "
    f"unthresholded (w>0): {gmetrics['eff_global_full'][0]:.3f} | "
    f"Mean local efficiency (20%): {gmetrics['eff_local'].mean():.3f} | "
    f"Top betweenness hub: {data['labels'][int(np.argmax(gmetrics['betweenness']))]}"
)
fig_graph = lar.plot_graph_robustness(gmetrics, data["d_icv"]["tlemtsl"])
plt.show()

# %% [markdown]
# ## 3. Whole-Brain TVB `Epileptor2D` Model, `nb.sweep` & Virtual Resection
#
# We explicitly construct TVB's `models.Epileptor2D` on the 82-node HCP connectome with atrophy-weighted epileptogenicity $x_0$ (`x0_base = -2.24`, `k_atrophy = 0.32`), run a C++ `nb.sweep` across coupling strength $K_s$ (matching **`sim_len_ms = 4000.0`** and **`period = 10.0 ms`** to virtual resection), and compare **epicenter virtual resection** against a **control cortical resection** (`L_bankssts`, index 0). In `GGE`, `R_precentral` ranks above `Rthal`/`Lthal` in `epi_score` because `epi_score` weights regional atrophy and SC-neighbor atrophy equally; with milder diffuse atrophy, `GGE` remains subthreshold (`max x_0 = -2.111 < -2.062`).

# %%
def _run_epileptor_sim(weights, x0_vec, ks_val, sim_len_ms=4000.0, seed=42):
    """Run one 82-node Epileptor2D trajectory via TVB mosaic C++ backend."""
    n = weights.shape[0]
    ep_model = models.Epileptor2D(
        x0=x0_vec,
        r=np.full(n, 0.002),
        Ks=np.full(n, ks_val),
        Kvf=np.zeros(n),
        variables_of_interest=("x1", "z"),
    )
    sn = Subnetwork(
        name="ctx",
        model=ep_model,
        scheme=integrators.EulerStochastic(
            dt=0.5,
            noise=integrators.noise.Additive(nsig=np.array([[1e-5], [0.0]]), noise_seed=seed),
        ),
        nnodes=n,
        monitors=[monitors.TemporalAverage(period=10.0)],
    )
    sn.projections = [
        intra(sn, "x1", "x1", weights=weights, lengths=np.zeros_like(weights), cv=1000.0, coupling=Difference(a=1.0))
    ]
    sim = Simulator(nets=NetworkSet(subnets=[sn]).configure(), simulation_length=sim_len_ms, backend="cpp").configure()
    init_ic = np.tile(np.array([[-2.0], [3.0]]), (1, n))[..., None].astype(np.float32)
    sim.run(initial_conditions=[init_ic])
    t_ms, y_out = sim.local_results["ctx"][0]
    return np.asarray(t_ms, dtype=np.float64), np.asarray(y_out[:, 0, :, 0], dtype=np.float64)


def _sweep_ks_recruitment(weights, x0_vec, ks_vals, sim_len_ms=4000.0, seed=42):
    """Sweep coupling strength Ks in parallel lanes via tvb.simulator.backend.cpp.notebook.sweep."""
    n = weights.shape[0]
    ep_model = models.Epileptor2D(
        x0=x0_vec, r=np.full(n, 0.002), Ks=np.full(n, float(ks_vals[0])), Kvf=np.zeros(n), variables_of_interest=("x1", "z")
    )
    sn = Subnetwork(
        name="ctx",
        model=ep_model,
        scheme=integrators.EulerStochastic(
            dt=0.5, noise=integrators.noise.Additive(nsig=np.array([[1e-5], [0.0]]), noise_seed=seed)
        ),
        nnodes=n,
        monitors=[monitors.TemporalAverage(period=10.0)],
    )
    sn.projections = [
        intra(sn, "x1", "x1", weights=weights, lengths=np.zeros_like(weights), cv=1000.0, coupling=Difference(a=1.0))
    ]
    ns = NetworkSet(subnets=[sn]).configure()
    init_ic = np.tile(np.array([[-2.0], [3.0]]), (1, n))[..., None].astype(np.float32)
    res = nb.sweep(
        ns,
        simulation_length=sim_len_ms,
        monitor="tavg",
        monitor_period_ms=10.0,
        initial_states=[init_ic],
        seed=seed,
        device="cpu",
        params={"ctx.Ks": np.asarray(ks_vals, dtype=np.float64)},
    )
    tr = np.asarray(res.tavg["ctx"], dtype=np.float64)
    return np.asarray([int((tr[k, :, 0, :, 0] > -0.5).any(axis=0).sum()) for k in range(len(ks_vals))], dtype=np.float64)


ks_vals = np.array([-0.02, -0.05, -0.08, -0.12, -0.18, -0.28])
w_base = conn.weights.copy()
x1_traces = {}
resection_res = {}
sweep_summary = {"ks_vals": ks_vals}

for syn in ("tlemtsl", "tlemtsr", "gge"):
    x0_syn = lar.build_syndrome_x0(data["d_icv"][syn], x0_base=-2.24, k_atrophy=0.32)
    t_ms, x1_intact = _run_epileptor_sim(w_base, x0_syn, ks_val=-0.10, sim_len_ms=4000.0, seed=42)
    x1_traces[syn] = x1_intact
    seiz_intact, _ = lar.compute_recruitment_metrics(x1_intact, t_ms)

    # Virtual resection: top empirical epicenter vs control cortical node (idx 0)
    epi_idx = int(epi_stats[syn]["top_idx"])
    w_epi, x0_epi = w_base.copy(), x0_syn.copy()
    w_epi[epi_idx, :] = 0.0; w_epi[:, epi_idx] = 0.0; x0_epi[epi_idx] = -3.0
    _, x1_epi = _run_epileptor_sim(w_epi, x0_epi, ks_val=-0.10, sim_len_ms=4000.0, seed=42)
    seiz_epi, _ = lar.compute_recruitment_metrics(x1_epi, t_ms)

    ctrl_idx = 0 if epi_idx != 0 else 1
    w_ctrl, x0_ctrl = w_base.copy(), x0_syn.copy()
    w_ctrl[ctrl_idx, :] = 0.0; w_ctrl[:, ctrl_idx] = 0.0; x0_ctrl[ctrl_idx] = -3.0
    _, x1_ctrl = _run_epileptor_sim(w_ctrl, x0_ctrl, ks_val=-0.10, sim_len_ms=4000.0, seed=42)
    seiz_ctrl, _ = lar.compute_recruitment_metrics(x1_ctrl, t_ms)

    resection_res[syn] = {
        "intact": int(seiz_intact.sum()),
        "epicenter_resected": int(seiz_epi.sum()),
        "control_resected": int(seiz_ctrl.sum()),
        "epicenter_label": data["labels"][epi_idx],
    }
    sweep_summary[syn] = _sweep_ks_recruitment(w_base, x0_syn, ks_vals)
    sw_txt = ", ".join(f"{abs(k):.2f}:{int(c)}" for k, c in zip(ks_vals, sweep_summary[syn]))
    print(
        f"{syn:8s} (cut {resection_res[syn]['epicenter_label']:8s}): "
        f"intact={seiz_intact.sum():2d}, epi_cut={seiz_epi.sum():2d}, ctrl_cut={seiz_ctrl.sum():2d} / 82 | |Ks|->n: {sw_txt}"
    )

fig_epi = lar.plot_epileptor_and_resection(t_ms, x1_traces, resection_res, sweep_summary)
plt.show()

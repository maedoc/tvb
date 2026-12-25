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
# # Reproducing Taher et al. (2020): Exact Neural Mass Model for Synaptic-Based Working Memory
#
# **Citation**: Taher, H., Torcini, A., & Olmi, S. (2020).
# *Exact neural mass model for synaptic-based working memory*.
# **PLOS Computational Biology**, 16(12), e1008533 (CC-BY 4.0). DOI: [10.1371/journal.pcbi.1008533](https://doi.org/10.1371/journal.pcbi.1008533).
#
# ## Mathematical Formulation (Exact QIF + Tsodyks–Markram STP, Eqs. 1–3, 14, 17–18)
# Each population $k = 0$ (inhibitory) or $k = 1, \dots, N_{\mathrm{pop}}$ (excitatory item pools) evolves as:
#
# $$\tau_m^n \dot{r}_k = \frac{\Delta_k}{\pi \tau_m^n} + 2 r_k v_k, \qquad \tau_m^n \dot{v}_k = v_k^2 + H_k - (\pi \tau_m^n r_k)^2 + I_B + I_S^{(k)}(t) + \tau_m^n \sum_l \tilde{J}_{kl}(t) r_l,$$
# with short-term depression ($x_k$) and facilitation ($u_k$) modulating **only** excitatory-to-excitatory synapses $\tilde{J}_{kl}(t) = J_{kl} u_l(t) x_l(t)$:
#
# $$\dot{x}_k = \frac{1 - x_k}{\tau_d} - u_k x_k r_k, \qquad \dot{u}_k = \frac{U_0 - u_k}{\tau_f} + U_0 (1 - u_k) r_k,$$
# where $U_0 = 0.2$, $\tau_d = 200\text{ ms}$, $\tau_f = 1500\text{ ms}$.
#
# ## Paper vs. Demo Scope
# | Aspect | Taher et al. (2020) | This Demo |
# |---|---|---|
# | Single pop STP (Fig. 1) | Double pulse ($I_S=2$, 0.15 s), $N=200\text{k}$ spiking vs MF | Exact Eq. (14) `ExprModel` simulated via TVB C++ `mosaic.Simulator` (`TemporalAverage`) |
# | Two-item circuit (Figs. 3, 5, 6) | $a=0.4$, $I_B \in \{1.2, 1.532, 2.0\}$ | Exact 10D `ExprModel` (`ExprVm` parity verified) + fast RK4 protocol runs (raw $x_k, u_k$; Fig. 5B uses $\Delta T_2 = 0.60$ s inside juggling basin) |
# | Multi-item capacity (Figs. 8–11) | $N_{\mathrm{pop}}=7$ + 1I, Eqs. (22–27) bound (`3.6–4.8`) | Exact 7E+1I parameters, exact Eq. (27) $N_c^{\max}$ range (`3.53–4.79`), Welch bandpower ($\theta,\beta,\gamma$) |
# | Competition phase map (Fig. 6D) | $80\times 150$ × 20 phases | 3 canonical slices ($\Delta T_2 = 0.2, 0.6, 1.2$ s) for fast runtime |

# %% [markdown]
# ## 1. `ExprModel` Setup & `ExprVm` Bytecode Parity Verification
#
# We explicitly construct both the 4D single-population QIF+STP model (`TaherSingleSTPExpr`, Eq. 14) and the 10D two-item circuit (`TaherTwoItemSTPExpr`, Eqs. 1–3) via `tvb.simulator.models.ExprModel.from_equations(...)` and verify compiled C++ `ExprVm` bytecode parity against NumPy `dfun`.

# %%
import numpy as np
import matplotlib.pyplot as plt
from tvb.analyzers.spectral import compute_bandpower, compute_welch_psd
from paper_reproductions import data_utils, taher2020 as th

m1 = th.make_single_stp_model()
m2 = th.make_two_item_stp_model(i_b=1.532, a=0.4)

x1 = np.array([[[2.0], [10.0]], [[-0.5], [0.2]], [[0.8], [0.4]], [[0.25], [0.6]]], dtype=np.float64)
d1 = data_utils.verify_exprvm_parity(m1, x1, np.array([[[0.0], [2.0]]]))
x2 = np.array([
    [1.0, 2.0], [-0.4, -0.1],
    [0.8, 5.0], [-0.5, 0.2], [0.75, 0.5], [0.3, 0.65],
    [0.6, 1.5], [-0.5, -0.2], [0.80, 0.7], [0.26, 0.35],
], dtype=np.float64)[:, :, None]
d2 = data_utils.verify_exprvm_parity(m2, x2, np.array([[[0.2], [0.0]], [[0.0], [0.1]]]))
print(f"TaherSingleSTPExpr ExprVm max|Δ|={d1:.2e} | TaherTwoItemSTPExpr (10D) ExprVm max|Δ|={d2:.2e}")
print("Two-item couplings (a=0.4):", {k: round(v, 3) for k, v in th.two_item_couplings(0.4).items()})

# %% [markdown]
# ## 2. Single Excitatory Population with STP via TVB `mosaic.Simulator` (Fig. 1)
#
# Two identical rectangular pulses ($I_S = 2$, duration `0.15 s`, gap `0.15 s`) drive population bursts of decreasing amplitude while depleting resources $x$ ($\tau_d = 0.2$ s) and building lasting synaptic facilitation $u$ ($\tau_f = 1.5$ s). Here we wire `TaherSingleSTPExpr` directly into a TVB `mosaic.Subnetwork` / `NetworkSet` with `monitors.TemporalAverage` and run all five stimulus segments using the compiled C++ `ExprVm` backend (`backend="cpp"`).

# %%
f1_res = th.simulate_fig1_single_pop(dt=0.0002, period=0.001)
print(
    f"Single pop (backend={f1_res['backend']}): peak r={f1_res['r'].max():.1f} Hz | min x={f1_res['x'].min():.3f} | "
    f"max u={f1_res['u'].max():.3f} | u(end)={f1_res['u'][-1]:.3f} (facilitation trace)"
)
fig_1 = th.plot_fig1_single_stp(f1_res)
plt.show()

# %% [markdown]
# ## 3. Three Working-Memory Operational Modes (Fig. 3)
#
# Varying only the nonspecific background current $I_B$ transitions the two-item circuit through:
# - **A (`I_B = 1.2`)**: Silent synaptic memory with **selective reactivation** by a weak nonspecific readout pulse at `t = 1.55 s`.
# - **B (`I_B = 1.532`)**: **Spontaneous reactivation** via periodic population bursts (cleared when $I_B \to 1.2$ at `t = 2.15 s`).
# - **C (`I_B = 2.0`)**: **Persistent asynchronous activity** ($r_1 \approx 8.6$ Hz, cleared at `t = 2.15 s`).
#
# > **Comparison notes vs. paired ref Fig. 3**: The reference plots min–max normalized $\tilde{x}_k, \tilde{u}_k$, whereas our reproduction plots raw STP state variables $x_k, u_k \in [0, 1]$ directly. Each mode initializes from its true asynchronous steady state for $I_B$ (8 s relaxation pre-roll) rather than the paper's min–max normalized $(\tilde{x}, \tilde{u}) = (0.79, 0.26)$.

# %%
modes = th.simulate_fig3_three_modes(dt=0.0002)
for key, d in modes.items():
    r1_mid = d["y"][(d["t_s"] >= 1.0) & (d["t_s"] <= 2.0), 2]
    print(f"  {key:14s}: peak r1={d['y'][:, 2].max():5.1f} Hz | r1(1–2s)=[{r1_mid.min():.2f}, {r1_mid.max():.2f}] Hz | u1_max={d['y'][:, 5].max():.3f}")
fig_3 = th.plot_fig3_three_modes(modes)
ref3 = th.ref_image_path("ref_fig3.png")
if ref3 is not None:
    fig_3_pair = data_utils.compose_paired_figure(
        ref3, fig_3, ref_title="Taher et al. (2020) Fig. 3 (CC-BY)", repro_title="TVB Exact QIF+STP Reproduction"
    )
    plt.close(fig_3)
plt.show()

# %% [markdown]
# ## 4. Two-Item Memory Juggling (Fig. 5)
#
# Shared inhibition forces two facilitated items to alternate in **anti-phase**, either driven by periodic nonspecific readout pulses ($I_B = 1.2$; `0.15 s` pulse duration + `0.40 s` inter-pulse interval = `0.55 s` onset-to-onset period per Taher et al. p. 14, with `t ∈ [2.4, 3.0] s` reserved for Item 2 cueing) or spontaneously via self-sustained population bursts ($I_B = 1.532$). For **A** (`periodic`), readout pulse amplitude is raised slightly (`0.15` vs. `0.10` in the paper) so both items sustain alternating post-`3.0 s` reactivations across the skipped cue gap (`corr ≈ -0.32`). For **B** (`spontaneous`), using a slightly longer second-item loading pulse ($\Delta T_2 = 0.60$ s vs. `0.35 s` in the text) places the trajectory cleanly inside the symmetric anti-phase juggling basin (with `0.35 s`, Item 2 dominates and suppresses Item 1 after $t \approx 2.1$ s).

# %%
jug = th.simulate_fig5_juggling(dt=0.0002)
for key, d in jug.items():
    r1, r2 = d["y"][d["t_s"] > 3.2, 2], d["y"][d["t_s"] > 3.2, 6]
    corr = float(np.corrcoef(r1, r2)[0, 1])
    print(f"  juggling ({key:11s}): corr(r1, r2) after t=3.2 s = {corr:+.3f}")
fig_5 = th.plot_fig5_juggling(jug)
ref5 = th.ref_image_path("ref_fig5.png")
if ref5 is not None:
    fig_5_pair = data_utils.compose_paired_figure(
        ref5, fig_5, ref_title="Taher et al. (2020) Fig. 5 (CC-BY)", repro_title="TVB Reproduction (Anti-Phase Juggling)"
    )
    plt.close(fig_5)
plt.show()

# %% [markdown]
# ## 5. Item Competition, 7-Item Capacity & Spectral Load (Figs. 6, 8 & 11)
#
# We reproduce the three competition outcomes (`Item 1 wins`, `Juggling`, `Item 2 wins`) for $\Delta T_2 \in \{0.2, 0.6, 1.2\}$ s, simulate sequential loading in the exact 7E+1I multi-item architecture ($N_L = 1, 3, 5$; Fig. 8 interval `1.25 s`, `t_end = 15.5 s`, post-load analysis on `t ≥ 5.5 s` so Item 5's `5.10–5.30 s` loading pulse is excluded; solved with tight Radau tolerances `rtol=1e-7, atol=1e-9, max_step=0.001 s`), report the analytic capacity estimate $N_c^{\max}$ from Eqs. (22–27) (note: code uses `(N_pop - 1)` vs. printed Eq. 24 `(N_pop - 2)` to match the paper's `93–126 ms / 3.6–4.8` numeric range), and quantify $\theta$ (`3–11 Hz`), $\beta$ (`11–25 Hz`), and $\gamma$ (`25–100 Hz`) bandpower of $v_0$ via `tvb.analyzers.spectral.compute_bandpower`. Note that sampling ~2.2 kHz QIF population bursts at `dt = 0.002 s` (`250 Hz` Nyquist) introduces Nyquist aliasing into the `v_0` bandpower estimates, so they should be read qualitatively alongside peak rates.

# %%
comp = th.simulate_fig6_competition(dt=0.0003)
for key, d in comp.items():
    print(f"  competition {key}: P={float(d['P']):.3f} -> {d['outcome']}")

nc_lo = th.analytic_max_capacity(n_pop=7, x_u=0.5)
nc_mid = th.analytic_max_capacity(n_pop=7, x_u=0.75)
nc_hi = th.analytic_max_capacity(n_pop=7, x_u=1.0)
multi_runs = {nl: th.simulate_multi_item_7(n_load=nl, dt=0.002, t_end=15.5) for nl in (1, 3, 5)}
print(f"Analytic maximal WM capacity N_c^max (Eqs. 22–27): {nc_lo:.2f}–{nc_hi:.2f} items (midpoint {nc_mid:.2f}; paper: 3.6–4.8)")
bands = {"theta": (3.0, 11.0), "beta": (11.0, 25.0), "gamma": (25.0, 100.0)}
for nl, d in multi_runs.items():
    mask = d["t_s"] >= 5.5
    f, psd = compute_welch_psd(d["v0"][mask], fs=float(d["fs_hz"]))
    bp = compute_bandpower(f, psd, bands)
    print(f"  N_L={nl}: theta={float(bp['theta']):.4f} | beta={float(bp['beta']):.4f} | gamma={float(bp['gamma']):.4f}")
fig_6 = th.plot_fig6_and_capacity(comp, multi_runs)
plt.show()

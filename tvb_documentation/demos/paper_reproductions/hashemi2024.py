# -*- coding: utf-8 -*-
"""Helpers to reproduce Hashemi et al. (2024), SBI on virtual brain models of disorders.

Paper:
    Hashemi, M., Ziaeemehr, A., Woodman, M. M., Fousek, J., Petkoski, S., &
    Jirsa, V. (2024). Simulation-based inference on virtual brain models of
    disorders. Machine Learning: Science and Technology 5(3):035019.
    DOI: 10.1088/2632-2153/ad6230. (HAL: hal-04654276, CC-BY 4.0)
    Repo: https://github.com/ins-amu/SBI-VBMs
"""

from __future__ import annotations

import pathlib
import time
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec

from tvb.inference import (
    NPE,
    BoxUniform,
    FeaturePipeline,
    infer_posterior,
    sample_prior_predictive,
    shrinkage_zscore,
)
from tvb.simulator import coupling, integrators, models, monitors, mosaic, noise
from tvb.simulator.backend import cpp as _cpp
from tvb.simulator.backend import sweep
from tvb.simulator.fit import (
    FitParameter,
    FitProblem,
    StanLaplaceSampler,
    StanPathfinderSampler,
    TrajectoryTarget,
    analyze_identifiability,
    simulate,
)

from .data_utils import compose_paired_figure


def _demos_dir() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parent.parent


def detect_vulkan_device() -> tuple[str, str]:
    """Return ``(device_id, human_name)`` preferring hardware Vulkan GPU."""
    for dev in _cpp.available_sweep_devices():
        if getattr(dev, "id", "").startswith("vulkan:") and getattr(
            dev, "is_hardware_gpu", False
        ):
            return str(dev.id), str(dev.name)
    return "cpu-openmp", "CPU OpenMP"


def load_disordered_connectome() -> dict[str, Any]:
    """Load HCP-84 connectome (no ROI labels; paper uses N_n=88) and full-hemisphere lesion proxies.

    Note: Hashemi et al. (2024) Section 2.2 defines M_intra as limbic-system afferent/efferent
    connections. Because bundled hcp_84_connectome.npz omits ROI labels, `m_intra_all` is a
    full-hemisphere intra-hemispheric proxy (92.2% of SC weight), NOT limbic-only.
    """
    raw = np.load(_demos_dir() / "data" / "hcp_84_connectome.npz")
    w = np.asarray(raw["weights_avg"], dtype=np.float64)
    w = 0.5 * (w + w.T)
    np.fill_diagonal(w, 0.0)
    w_max = w / max(float(w.max()), 1e-12)
    w_norm = w / max(float(w.sum(axis=1).max()), 1e-12)
    n = w_norm.shape[0]
    half = n // 2
    m_inter = np.zeros_like(w_norm)
    m_inter[:half, half:] = w_norm[:half, half:]
    m_inter[half:, :half] = w_norm[half:, :half]
    m_intra_all = w_norm - m_inter
    return {
        "weights": w_norm,
        "weights_max": w_max,
        "m_inter": m_inter,
        "m_intra_all": m_intra_all,
        "n_nodes": n,
        "half": half,
    }


def apply_disorder_masks(
    data: dict[str, Any], g: float, alpha: float, beta: float
) -> np.ndarray:
    """Compute SC_disordered = max(0, G*SC - alpha*M_inter - beta*M_intra_all)."""
    sc = g * data["weights"] - alpha * data["m_inter"] - beta * data["m_intra_all"]
    return np.maximum(sc, 0.0)


def summarize_disorder_lesions(data: dict[str, Any]) -> dict[str, float]:
    """Evaluate inter- and full-hemisphere intra-hemispheric proxy lesion masks."""
    base = float(apply_disorder_masks(data, g=1.0, alpha=0.0, beta=0.0).sum())
    inter_les = float(apply_disorder_masks(data, g=1.0, alpha=0.5, beta=0.0).sum())
    intra_les = float(apply_disorder_masks(data, g=1.0, alpha=0.0, beta=0.5).sum())
    both_les = float(apply_disorder_masks(data, g=1.0, alpha=0.4, beta=0.4).sum())
    return {
        "intact_sum": base,
        "inter_retained_pct": 100.0 * inter_les / max(base, 1e-12),
        "intra_retained_pct": 100.0 * intra_les / max(base, 1e-12),
        "combined_retained_pct": 100.0 * both_les / max(base, 1e-12),
    }


def _compute_fc(ts_tn: np.ndarray) -> np.ndarray:
    c = ts_tn - ts_tn.mean(axis=0, keepdims=True)
    z = c / (c.std(axis=0, keepdims=True) + 1e-8)
    fc = (z.T @ z) / max(ts_tn.shape[0], 1)
    np.fill_diagonal(fc, 1.0)
    return np.clip(fc, -1.0, 1.0)


def _compute_fcd(ts_tn: np.ndarray, win: int = 24, step: int = 4) -> np.ndarray:
    n_t, n_n = ts_tn.shape
    iu = np.triu_indices(n_n, 1)
    vecs = []
    for start in range(0, max(n_t - win + 1, 1), step):
        seg = ts_tn[start : start + win]
        if seg.shape[0] < 4:
            break
        v = _compute_fc(seg)[iu]
        vecs.append(v - v.mean())
    if len(vecs) < 2:
        return np.eye(2)
    m = np.stack(vecs, axis=0)
    m /= np.linalg.norm(m, axis=1, keepdims=True) + 1e-8
    return np.clip(m @ m.T, -1.0, 1.0)


def _build_mpr_net(
    weights: np.ndarray,
    eta: float = -4.6,
    j_val: float = 14.5,
    delta: float = 0.7,
    scale: float = 1.4,
    dt: float = 0.02,
    nsig: float | list[float] = (0.002, 0.002),
) -> mosaic.NetworkSet:
    mpr = models.MontbrioPazoRoxin(
        eta=np.array([eta]),
        J=np.array([j_val]),
        Delta=np.array([delta]),
        cr=np.array([1.0]),
        cv=np.array([0.0]),
    )
    sn = mosaic.Subnetwork(
        name="mpr",
        model=mpr,
        nnodes=int(weights.shape[0]),
        scheme=integrators.HeunStochastic(
            dt=dt,
            noise=noise.Additive(nsig=np.atleast_1d(np.asarray(nsig, dtype=np.float64))),
        ),
    )
    sn.projections = [
        mosaic.intra(
            sn,
            source_cvar=0,
            target_cvar=0,
            weights=weights,
            cv=1.0,
            dt=dt,
            scale=scale,
            coupling=coupling.Difference(),
        )
    ]
    return mosaic.NetworkSet(subnets=[sn]).configure()


def run_mpr_homogeneous_sbi(
    data: dict[str, Any],
    n_train: int = 3600,
    n_cal: int = 400,
    n_steps: int = 100000,
    epochs: int = 90,
) -> dict[str, Any]:
    """Infer 4D (G, J, eta, Delta) via compact 15-feature Vulkan MPR sweep & show Fig. 4 ridges."""
    dev_id, dev_name = detect_vulkan_device()
    dt = 0.02  # 100,000 steps = 2000 ms (1800 ms post-burn-in)
    nsig_v = 0.015  # Paper Eq. (2): sigma^2 = 2 * nsig_v = 0.03 (sigma = 0.173) injected ONLY into v_dot
    net = _build_mpr_net(data["weights_max"], scale=1.2, dt=dt, nsig=[0.0, nsig_v])
    params = ["coupling_scale", "mpr.J", "mpr.eta", "mpr.Delta"]
    # Demo-scaled 4D prior vs paper (G:[0,1], J:[1,30], eta:[-6,-3.5], Delta:[0.1,2]).
    prior = BoxUniform([0.05, 8.0, -5.8, 0.25], [2.5, 22.0, -3.7, 1.6])
    theta_target = np.array([1.20, 14.5, -4.6, 0.70])
    period = 10.0
    burn_in_ms = 200.0
    # Compact global mean/std spatio-temporal features (10) + unreduced 84x84 fc_summary (5)
    # = 15 features total (vs 425 raw node-wise features). fc_summary MUST run without
    # spatial_reduction="mean_std" (otherwise effective_spatial_count=2 collapses FC to a 2x2
    # corr(mean_t, std_t) with three dead zero columns).
    st_feature_names = ["mean", "std", "skewness", "kurtosis", "average_power"]
    feature_names = st_feature_names + ["fc_summary"]
    fs_hz = 1000.0 / period
    fp_st = FeaturePipeline(
        st_feature_names, voi_indices=[0], burn_in_ms=burn_in_ms, fs=fs_hz, spatial_reduction="mean_std"
    )
    fp_fc = FeaturePipeline(["fc_summary"], voi_indices=[0], burn_in_ms=burn_in_ms, fs=fs_hz)
    mon = [monitors.TemporalAverage(period=period)]

    n_requested = n_train + n_cal
    t0 = time.perf_counter()
    bank_st = sample_prior_predictive(
        net, prior, param_names=params, feature_pipeline=fp_st,
        n_sims=n_requested, seed=10, noise_seed=1337, n_steps=n_steps,
        device=dev_id, monitors=mon, discard_invalid=False,
    )
    bank_fc = sample_prior_predictive(
        net, prior, param_names=params, feature_pipeline=fp_fc,
        n_sims=n_requested, seed=10, noise_seed=1337, n_steps=n_steps,
        device=dev_id, monitors=mon, discard_invalid=False,
    )
    t_sim = time.perf_counter() - t0

    if not np.allclose(bank_st.theta, bank_fc.theta, atol=1e-6, rtol=1e-6):
        raise RuntimeError("Mismatch between spatio-temporal and FC prior draws.")
    n_fc_cols = 5
    if bank_fc.features.shape[-1] != n_fc_cols:
        raise ValueError(f"Expected fc_summary width {n_fc_cols}, got {bank_fc.features.shape[-1]}")

    valid_mask = np.asarray(bank_st.valid_mask, dtype=bool) & np.asarray(bank_fc.valid_mask, dtype=bool)
    all_theta = np.asarray(bank_st.theta, dtype=np.float32)[valid_mask]
    all_features = np.concatenate(
        [
            np.asarray(bank_st.features, dtype=np.float32)[valid_mask],
            np.asarray(bank_fc.features, dtype=np.float32)[valid_mask],
        ],
        axis=1,
    )
    n_valid = int(np.sum(valid_mask))
    valid_rate = float(n_valid) / max(n_requested, 1)
    invalid_rate = 1.0 - valid_rate

    n_tr = min(n_train, int(0.85 * n_valid))
    th_tr, x_tr = all_theta[:n_tr], all_features[:n_tr]
    th_cal, x_cal = all_theta[n_tr:], all_features[n_tr:]
    dists = np.linalg.norm(
        (th_cal - theta_target[None, :]) / (prior.std[None, :] + 1e-8), axis=1
    )
    oi = int(np.argmin(dists))
    th_obs, x_obs = th_cal[oi], x_cal[oi]

    npe_full = NPE(estimator="MAF", prior=prior)
    npe_full.fit(th_tr, x_tr, epochs=epochs, batch_size=128, seed=10)
    post_full = infer_posterior(npe_full, x_obs, n_samples=3000, seed=10)
    sh_full, z_full = shrinkage_zscore(
        post_full.samples[None, :, :], th_obs[None, :], np.asarray(prior.std)
    )

    npe_fc = NPE(estimator="MAF", prior=prior)
    npe_fc.fit(th_tr, x_tr[:, -n_fc_cols:], epochs=epochs, batch_size=128, seed=10)
    post_fc = infer_posterior(npe_fc, x_obs[-n_fc_cols:], n_samples=2500, seed=10)
    sh_fc, _ = shrinkage_zscore(
        post_fc.samples[None, :, :], th_obs[None, :], np.asarray(prior.std)
    )

    burn_idx = int(round(burn_in_ms / period))

    def _roll(th: np.ndarray, seed_val: int) -> np.ndarray:
        r = sweep(
            net, n_steps, device=dev_id, seed=seed_val, noise_seeds=[seed_val],
            monitors=mon,
            coupling_scale=np.array([float(th[0])]),
            **{
                "mpr.J": np.array([float(th[1])]),
                "mpr.eta": np.array([float(th[2])]),
                "mpr.Delta": np.array([float(th[3])]),
            },
        )
        return np.asarray(r.squeezed(), dtype=np.float64)[0, burn_idx:, 0, :]

    th_hat = np.median(post_full.samples, axis=0)
    ts_obs = _roll(th_obs, 1)
    ts_pred = _roll(th_hat, 2)
    win = max(12, ts_obs.shape[0] // 7)
    step = max(2, win // 5)
    return {
        "device_id": dev_id,
        "device_name": dev_name,
        "params": ["G", "J", r"$\eta$", r"$\Delta$"],
        "feature_names": feature_names,
        "prior": prior,
        "theta_target": theta_target,
        "theta_true": np.asarray(th_obs, dtype=np.float64),
        "samples": np.asarray(post_full.samples, dtype=np.float64),
        "samples_fc": np.asarray(post_fc.samples, dtype=np.float64),
        "shrink_full": np.asarray(sh_full[0], dtype=np.float64),
        "shrink_fc": np.asarray(sh_fc[0], dtype=np.float64),
        "z_full": np.asarray(z_full[0], dtype=np.float64),
        "corr": np.corrcoef(post_full.samples.T),
        "ts_obs": ts_obs,
        "ts_pred": ts_pred,
        "dt": dt,
        "period": period,
        "nsig": [0.0, nsig_v],
        "post_ms": int(round(n_steps * dt - burn_in_ms)),
        "n_features": int(x_tr.shape[1]),
        "fc_obs": _compute_fc(ts_obs),
        "fc_pred": _compute_fc(ts_pred),
        "fcd_obs": _compute_fcd(ts_obs, win=win, step=step),
        "fcd_pred": _compute_fcd(ts_pred, win=win, step=step),
        "n_requested": n_requested,
        "n_valid": n_valid,
        "valid_rate": valid_rate,
        "invalid_rate": invalid_rate,
        "n_train_actual": int(n_tr),
        "t_sim": t_sim,
    }


def _build_epileptor_2subnet(
    weights12: np.ndarray,
    focus_idx: int = 2,
    x0_focus: float = -1.48,
    x0_healthy: float = -2.05,
    scale: float = 0.28,
) -> mosaic.NetworkSet:
    """Build 2-subnet Epileptor2D (focus: 1 node, propagation-zone healthy: 11 nodes, Ks=-0.5)."""
    n = int(weights12.shape[0])
    f_idx = np.array([focus_idx], dtype=int)
    h_idx = np.array([i for i in range(n) if i != focus_idx], dtype=int)
    w_fh = weights12[np.ix_(f_idx, h_idx)]
    w_hf = weights12[np.ix_(h_idx, f_idx)]
    w_hh = weights12[np.ix_(h_idx, h_idx)]

    mf = models.Epileptor2D(
        x0=np.array([x0_focus]), r=np.array([0.008]), tt=np.array([1.0]),
        Ks=np.array([-0.5]), Kvf=np.array([0.0]),
    )
    mh = models.Epileptor2D(
        x0=np.array([x0_healthy]), r=np.array([0.008]), tt=np.array([1.0]),
        Ks=np.array([-0.5]), Kvf=np.array([0.0]),
    )
    sch = integrators.HeunDeterministic(dt=0.05)
    cpl = coupling.Difference(a=np.array([1.0]))
    cpl_hf = coupling.Difference(a=np.array([scale]))
    sn_f = mosaic.Subnetwork(name="focus", model=mf, nnodes=1, scheme=sch)
    sn_h = mosaic.Subnetwork(name="healthy", model=mh, nnodes=len(h_idx), scheme=sch)
    sn_h.projections = [
        mosaic.intra(sn_h, 0, 0, weights=w_hh, cv=1.0, dt=0.05, scale=scale, coupling=cpl)
    ]
    p_fh = mosaic.inter(sn_h, sn_f, 0, 0, weights=w_fh, cv=1.0, dt=0.05, scale=scale, coupling=cpl)
    # Put the swept gain strictly in coupling.a (scale=1.0) so sweep/fit/SBI overrides of
    # "focus_to_healthy.a" do NOT double-multiply by a baked-in projection scale=0.28.
    p_hf = mosaic.inter(sn_f, sn_h, 0, 0, weights=w_hf, cv=1.0, dt=0.05, scale=1.0, coupling=cpl_hf)
    return mosaic.NetworkSet(subnets=[sn_f, sn_h], projections=[p_fh, p_hf]).configure()


def run_epileptor_sbi_vs_fit(
    data: dict[str, Any], n_train: int = 2400, n_steps: int = 4000
) -> dict[str, Any]:
    """Compare NPE, StanPathfinder & StanLaplace on identical (focus_to_healthy.a, focus.x0)."""
    dev_id, dev_name = detect_vulkan_device()
    w12 = data["weights"][:12, :12].copy()
    w12 = w12 / max(float(w12.sum(axis=1).max()), 1e-12)
    true_g, true_x0 = 0.28, -1.48
    net = _build_epileptor_2subnet(w12, focus_idx=2, x0_focus=true_x0, x0_healthy=-2.05, scale=true_g)
    mon = monitors.TemporalAverage(period=0.5)
    obs = np.asarray(simulate(net, n_steps=n_steps, monitors=[mon])[0][1], dtype=np.float64)
    obs_x = obs[:, 0, :, 0]  # (T, 12): col 0 = focus, cols 1..11 = propagation-zone healthy

    param_names = ["focus_to_healthy.a", "focus.x0"]
    prior = BoxUniform([0.05, -2.4], [0.60, -1.1])
    burn_in_ms = 100.0
    fp = FeaturePipeline(
        ["mean", "std", "max", "skewness", "kurtosis"],
        voi_indices=[0],
        burn_in_ms=burn_in_ms,
        fs=2000.0,
    )
    n_requested = n_train + 200
    t0 = time.perf_counter()
    bank = sample_prior_predictive(
        net, prior, param_names=param_names,
        feature_pipeline=fp, n_sims=n_requested, seed=42,
        n_steps=n_steps, device=dev_id, monitors=[mon],
    )
    t_vk = time.perf_counter() - t0
    t_tr0 = time.perf_counter()
    npe = NPE(estimator="MAF", ensemble_size=3, prior=prior)
    npe.fit(bank.theta[:n_train], bank.features[:n_train], n_epochs=90, batch_size=128, seed=42)
    t_npe_train = time.perf_counter() - t_tr0
    t_inf0 = time.perf_counter()
    x_obs_feat = fp.transform(obs)[0]
    post_npe = infer_posterior(npe, x_obs_feat, n_samples=1500, seed=42)
    t_npe_infer = time.perf_counter() - t_inf0
    npe_draws = np.asarray(post_npe.samples, dtype=np.float64)

    params = [
        FitParameter("focus_to_healthy.a", initial=0.20, bounds=(0.05, 0.60)),
        FitParameter("focus.x0", initial=-1.80, bounds=(-2.4, -1.1)),
    ]
    prob = FitProblem(
        net,
        targets=[TrajectoryTarget(obs[:, 0:1, :, 0], monitor_idx=0, loss="mse", weight=500.0)],
        params=params,
        n_steps=n_steps,
        monitors=[mon],
    )
    t1 = time.perf_counter()
    pf = StanPathfinderSampler(num_paths=4, num_draws=400, max_lbfgs_iters=35, seed=0).sample(prob)
    t_pf = time.perf_counter() - t1
    t2 = time.perf_counter()
    lap = StanLaplaceSampler(num_draws=400, max_lbfgs_iters=45, seed=0).sample(prob)
    t_lap = time.perf_counter() - t2
    ident = analyze_identifiability(prob, z=lap.z_mode)

    burn_idx = int(round(burn_in_ms / 0.5))

    def _ppc_energy(draws: np.ndarray, k: int = 16) -> np.ndarray:
        idx = np.linspace(0, len(draws) - 1, k, dtype=int)
        vals = []
        for g_v, x0_v in draws[idx]:
            net_p = _build_epileptor_2subnet(w12, focus_idx=2, x0_focus=float(x0_v), x0_healthy=-2.05, scale=float(g_v))
            tr = np.asarray(simulate(net_p, n_steps=n_steps, monitors=[mon])[0][1], dtype=np.float64)[burn_idx:, 0, :, 0]
            vals.append(tr.std(axis=0))
        return np.stack(vals, axis=0)

    eigs = np.asarray(
        ident.eigenvalues if hasattr(ident, "eigenvalues") else lap.hessian_eigenvalues,
        dtype=np.float64,
    )
    evecs = np.asarray(ident.eigenvectors, dtype=np.float64) if hasattr(ident, "eigenvectors") else np.eye(2)
    return {
        "device_id": dev_id,
        "device_name": dev_name,
        "param_names": param_names,
        "theta_true": np.array([true_g, true_x0]),
        "prior": prior,
        "npe_draws": npe_draws,
        "pf_draws": np.asarray(pf.theta, dtype=np.float64),
        "lap_draws": np.asarray(lap.theta, dtype=np.float64),
        "lap_mode": np.asarray(lap.theta_mode, dtype=np.float64),
        "hess_eigs": eigs,
        "hess_evecs": evecs,
        "t_vk": t_vk,
        "t_npe_train": t_npe_train,
        "t_npe_infer": t_npe_infer,
        "t_npe_total": t_vk + t_npe_train + t_npe_infer,
        "t_pf": t_pf,
        "t_lap": t_lap,
        "obs_std": obs_x[burn_idx:].std(axis=0),
        "obs_x": obs_x,
        "ppc_npe": _ppc_energy(npe_draws, k=16),
        "ppc_lap": _ppc_energy(np.asarray(lap.theta, dtype=np.float64), k=16),
        "n_requested": n_requested,
        "n_valid": int(bank.n_valid),
        "invalid_rate": float(bank.invalid_rate),
    }


def _split_matrix(
    ax: plt.Axes,
    up: np.ndarray,
    lo: np.ndarray,
    title: str,
    ylabel: str,
    vmin: float = -0.15,
    vmax: float = 0.45,
) -> Any:
    n = up.shape[0]
    comb = np.full((n, n), np.nan)
    comb[np.triu_indices(n, 1)] = up[np.triu_indices(n, 1)]
    comb[np.tril_indices(n, -1)] = lo[np.tril_indices(n, -1)]
    cmap = plt.get_cmap("hot").copy()
    cmap.set_bad("white")
    im = ax.imshow(comb, cmap=cmap, vmin=vmin, vmax=vmax, aspect="equal")
    ax.set_title(title, fontsize=8.5)
    ax.set_ylabel(ylabel, fontsize=8.5)
    ax.set_xticks([])
    ax.set_yticks([])
    return im


def plot_mpr_fig4_repro(mpr: dict[str, Any]) -> plt.Figure:
    """Plot Hashemi et al. (2024) Fig. 4 style 4D pairplot + traces + FC/FCD."""
    names = mpr["params"]
    s = mpr["samples"]
    th = mpr["theta_true"]
    lo = np.asarray(mpr["prior"].low, dtype=float)
    hi = np.asarray(mpr["prior"].high, dtype=float)
    d = len(names)
    fig = plt.figure(figsize=(11.8, 9.0))
    gs = GridSpec(d, d, hspace=0.58, wspace=0.40)

    for i in range(d):
        ax = fig.add_subplot(gs[i, i])
        ax.hist(mpr["samples_fc"][:, i], bins=24, density=True, color="gray", alpha=0.35, label="FC only")
        ax.hist(s[:, i], bins=24, density=True, color="#d62728", alpha=0.75, label="Spatio-temp")
        ax.axvline(th[i], color="#2ca02c", ls="--", lw=1.8)
        ax.axhline(1.0 / (hi[i] - lo[i]), color="#1f77b4", lw=1.2)
        ax.set(xlim=(lo[i], hi[i]), xlabel=names[i], yticks=[])
        if i == 0:
            ax.set_xticks([0.05, 1.0, 2.0, 2.5])
            ax.legend(fontsize=6.5, loc="upper right")
        for j in range(i + 1, d):
            ax2 = fig.add_subplot(gs[i, j])
            ax2.hist2d(s[:, j], s[:, i], bins=26, range=[[lo[j], hi[j]], [lo[i], hi[i]]], cmap="hot")
            ax2.scatter([th[j]], [th[i]], marker="*", s=85, color="#00e676", edgecolor="k", lw=0.4)
            rho = float(mpr["corr"][i, j])
            # Place badge opposite the ridge orientation to avoid overlapping bright density peaks.
            bx, by, ha = (0.95, 0.80, "right") if rho < 0 else (0.05, 0.80, "left")
            ax2.text(
                bx, by, rf"$\rho={rho:.2f}$", transform=ax2.transAxes, ha=ha,
                color="white", fontsize=7.5,
                bbox=dict(boxstyle="round,pad=0.18", facecolor="black", alpha=0.70, edgecolor="none"),
            )
            ax2.set(xticks=[], yticks=[])

    t = np.arange(mpr["ts_obs"].shape[0]) * mpr["period"]
    post_ms = int(mpr.get("post_ms", round(mpr["ts_obs"].shape[0] * mpr["period"])))
    ax_tr = fig.add_subplot(gs[1, 0])
    for r in range(3):
        sig = mpr["ts_obs"][:, r * 20]
        ax_tr.plot(t, sig - sig.mean() + r * 0.04, color="#2ca02c", lw=0.9)
    ax_tr.set(title=f"Observed ({post_ms} ms)", ylabel="r [a.u.]", yticks=[], xticks=[])
    ax_pr = fig.add_subplot(gs[2, 0])
    for r in range(3):
        sig = mpr["ts_pred"][:, r * 20]
        ax_pr.plot(t, sig - sig.mean() + r * 0.04, color="#d62728", lw=0.9)
    ax_pr.set(title=f"Predicted ({post_ms} ms)", ylabel="r [a.u.]", yticks=[], xlabel="t [ms]")
    ax_fc = fig.add_subplot(gs[3, 0])
    im_fc = _split_matrix(ax_fc, mpr["fc_obs"], mpr["fc_pred"], "FC (obs/pred)", "", vmin=-0.15, vmax=0.45)
    plt.colorbar(im_fc, ax=ax_fc, fraction=0.046, pad=0.04)
    ax_fcd = fig.add_subplot(gs[3, 1])
    im_fcd = _split_matrix(ax_fcd, mpr["fcd_obs"], mpr["fcd_pred"], "FCD (obs/pred)", "", vmin=0.0, vmax=0.5)
    plt.colorbar(im_fcd, ax=ax_fcd, fraction=0.046, pad=0.04)
    fig.suptitle(
        f"Hashemi et al. (2024) Fig. 4 — MPR {post_ms} ms ({mpr.get('n_features', 15)} feat., {mpr['device_name']}, dt={mpr['dt']} ms)",
        fontsize=11.0,
    )
    fig.subplots_adjust(left=0.06, right=0.97, top=0.92, bottom=0.08)
    return fig


def plot_epileptor_comparison(epi: dict[str, Any]) -> plt.Figure:
    """Compare NPE vs StanPathfinder vs StanLaplace + Hessian eigenvectors + PPC recruitment."""
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.4))
    ax = axes[0]
    npe_lbl = f"NPE ({epi['t_npe_total']:.1f}s total: {epi['t_vk']:.1f}s Vk)"
    ax.scatter(epi["npe_draws"][::2, 0], epi["npe_draws"][::2, 1], s=8, alpha=0.25, color="#1f77b4", label=npe_lbl)
    ax.scatter(epi["pf_draws"][:, 0], epi["pf_draws"][:, 1], s=10, alpha=0.35, color="#ff7f0e", label=f"Pathfinder ({epi['t_pf']:.1f}s)")
    ax.scatter(epi["lap_draws"][:, 0], epi["lap_draws"][:, 1], s=10, alpha=0.35, color="#d62728", label=f"Laplace ({epi['t_lap']:.1f}s)")
    ax.scatter([epi["theta_true"][0]], [epi["theta_true"][1]], marker="*", s=160, color="#00e676", edgecolor="k", zorder=6, label="True")
    ax.set(xlabel="focus→healthy coupling $a$", ylabel="Focus excitability (focus.x0)", title="A. NPE vs. Pathfinder vs. Laplace")
    ax.legend(fontsize=6.8, loc="best")
    ax.grid(alpha=0.3)

    ax = axes[1]
    eigs_raw = np.abs(epi["hess_eigs"])
    order = np.argsort(eigs_raw)[::-1]
    eigs = np.maximum(eigs_raw[order], 1e-8)
    p_short = ["a", "x0"]
    bar_labels = []
    for k, oi in enumerate(order):
        dom = p_short[int(np.argmax(np.abs(epi["hess_evecs"][:, oi])))]
        bar_labels.append(rf"$\lambda_{k+1}$ ({dom})")
    bars = ax.bar(bar_labels, eigs, color=["#2ca02c", "#9467bd"], alpha=0.85)
    for bar, val in zip(bars, eigs):
        ax.text(bar.get_x() + bar.get_width() / 2, val * 1.35, f"{val:.2e}", ha="center", va="bottom", fontsize=7.5)
    ax.set(yscale="log", ylabel="|Hessian eigenvalue|", ylim=(eigs.min() * 0.25, eigs.max() * 8.0),
           title="B. Adjoint Identifiability Spectrum")
    ax.grid(alpha=0.3, axis="y")

    ax = axes[2]
    rois = np.arange(12)
    npe_q10, npe_q90 = np.quantile(epi["ppc_npe"], 0.1, axis=0), np.quantile(epi["ppc_npe"], 0.9, axis=0)
    lap_q10, lap_q90 = np.quantile(epi["ppc_lap"], 0.1, axis=0), np.quantile(epi["ppc_lap"], 0.9, axis=0)
    ax.plot(rois, epi["obs_std"], "ko-", lw=1.8, ms=5, label="Observed")
    ax.fill_between(rois, npe_q10, npe_q90, color="#1f77b4", alpha=0.32, label="NPE 10–90% PPC")
    ax.fill_between(rois, lap_q10, lap_q90, color="#d62728", alpha=0.32, label="Laplace 10–90% PPC")
    ax.set(xlabel="2-subnet ROI index (0 = focus, 1–11 = prop. zone)", ylabel="Post-burn-in activity std",
           title="C. Posterior Predictive Recruitment Check")
    ax.legend(fontsize=7.0, loc="lower left")
    ax.grid(alpha=0.3)

    # Focus-node inset zoom so narrow PPC bands are directly verifiable.
    inset = ax.inset_axes([0.52, 0.20, 0.43, 0.36])
    inset.errorbar([0], [epi["obs_std"][0]], fmt="ko", ms=4.5)
    inset.vlines([-0.15], npe_q10[0], npe_q90[0], color="#1f77b4", lw=4, alpha=0.8)
    inset.vlines([0.15], lap_q10[0], lap_q90[0], color="#d62728", lw=4, alpha=0.8)
    pad = max(0.01, (max(npe_q90[0], lap_q90[0], epi["obs_std"][0]) - min(npe_q10[0], lap_q10[0], epi["obs_std"][0])) * 0.4)
    inset.set(xlim=(-0.4, 0.4), ylim=(min(npe_q10[0], lap_q10[0], epi["obs_std"][0]) - pad, max(npe_q90[0], lap_q90[0], epi["obs_std"][0]) + pad),
              xticks=[-0.15, 0, 0.15], xticklabels=["NPE", "Obs", "Lap"])
    inset.set_title("Focus zoom", fontsize=6.5)
    inset.tick_params(labelsize=6.2)
    inset.grid(alpha=0.25)

    fig.tight_layout()
    return fig


def plot_paired_reference(mpr: dict[str, Any]) -> plt.Figure:
    """Pair original Hashemi et al. (2024) Fig. 4 with our TVB reproduction."""
    ref_path = _demos_dir() / "figures" / "Hashemi_2024_ref_fig.jpg"
    repro = plot_mpr_fig4_repro(mpr)
    try:
        fig = compose_paired_figure(
            ref_path,
            repro,
            ref_title="Original Fig. 4 (Hashemi et al., 2024, MLST 5:035019, CC-BY)",
            repro_title="TVB + Vulkan GPU + tvb.inference Reproduction",
            layout="horizontal",
            figsize=(14.0, 6.8),
        )
    finally:
        plt.close(repro)
    return fig

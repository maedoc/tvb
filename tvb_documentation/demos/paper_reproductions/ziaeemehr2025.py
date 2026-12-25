# -*- coding: utf-8 -*-
"""Helpers to reproduce Ziaeemehr et al. (2025), Virtual Brain Inference (VBI).

Paper:
    Ziaeemehr, A., Woodman, M., Domide, L., Petkoski, S., Jirsa, V., &
    Hashemi, M. (2025). Virtual Brain Inference (VBI): A flexible and
    integrative toolkit for efficient probabilistic inference on whole-brain
    models. eLife 14:RP106194. DOI: 10.7554/eLife.106194.
    Repo: https://github.com/ins-amu/vbi (OA CC-BY 4.0).

Source note: Cross-checked against cached VoR ``oa_fulltext.xml`` (PMC12700528,
CC-BY 4.0) and eLife Fig. 7 (``Ziaeemehr_2025_ref_fig.jpg``).
"""

from __future__ import annotations

import pathlib
import time
from typing import Any

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.gridspec import GridSpec

from tvb.inference import (
    NPE,
    BoxUniform,
    FeaturePipeline,
    evaluate_calibration,
    infer_posterior,
    sample_prior_predictive,
    sbc_ranks,
    shrinkage_zscore,
)
from tvb.simulator import coupling, integrators, models, monitors, mosaic, noise
from tvb.simulator.backend import cpp as _cpp
from tvb.simulator.backend import sweep

from .data_utils import compose_paired_figure


def _demos_dir() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parent.parent


def load_hcp84_connectome() -> dict[str, Any]:
    """Load the bundled 84-region HCP connectome (max-weight and degree-normalized)."""
    data_path = _demos_dir() / "data" / "hcp_84_connectome.npz"
    raw = np.load(data_path)
    weights = np.asarray(raw["weights_avg"], dtype=np.float64)
    weights = 0.5 * (weights + weights.T)
    np.fill_diagonal(weights, 0.0)
    w_max = weights / max(float(weights.max()), 1e-12)
    w_norm = weights / max(float(weights.sum(axis=1).max()), 1e-12)
    labels = (
        [str(x) for x in raw["region_labels"]]
        if "region_labels" in raw.files
        else [f"R{i:02d}" for i in range(w_norm.shape[0])]
    )
    return {
        "weights": w_norm,
        "weights_max": w_max,
        "weights_raw": weights,
        "n_nodes": int(w_norm.shape[0]),
        "labels": labels,
    }


def detect_vulkan_device() -> tuple[str, str]:
    """Return ``(device_id, human_name)`` preferring hardware Vulkan GPU."""
    for dev in _cpp.available_sweep_devices():
        if getattr(dev, "id", "").startswith("vulkan:") and getattr(
            dev, "is_hardware_gpu", False
        ):
            return str(dev.id), str(dev.name)
    return "cpu-openmp", "CPU OpenMP"


def _build_mosaic_network(
    model: Any,
    weights: np.ndarray,
    dt: float,
    cvar: int = 0,
    scale: float = 0.5,
    nsig: float | list[float] = 1e-4,
    diffusive: bool = False,
) -> mosaic.NetworkSet:
    """Wrap a stock TVB model in a zero-delay 84-region Mosaic NetworkSet."""
    n_nodes = int(weights.shape[0])
    cpl = coupling.Difference(a=np.array([1.0])) if diffusive else coupling.Linear()
    nsig_arr = np.atleast_1d(np.asarray(nsig, dtype=np.float64))
    sn = mosaic.Subnetwork(
        name="m",
        model=model,
        nnodes=n_nodes,
        scheme=integrators.HeunStochastic(
            dt=dt, noise=noise.Additive(nsig=nsig_arr)
        ),
    )
    sn.projections = [
        mosaic.intra(
            sn,
            source_cvar=cvar,
            target_cvar=cvar,
            weights=weights,
            cv=1.0,
            dt=dt,
            scale=scale,
            coupling=cpl,
        )
    ]
    return mosaic.NetworkSet(subnets=[sn]).configure()


def _compact_mpr_features(x_raw: np.ndarray, sc_deg: np.ndarray) -> np.ndarray:
    """Compress raw 341-D MPR features into 19 log-scaled coupling-informative summaries.

    Raw ``["mean", "std", "average_power", "fc_summary", "fc_eigenspectrum"]`` yields
    ``4*84 + 5 = 341`` dimensions dominated by high-``eta`` amplitude swings, starving
    ``G`` identifiability on ``<= 3000`` draws. Log-scaling cross-regional dispersion
    and correlating regional mean/std with the known structural degree ``sc_deg``
    isolates global coupling ``G`` cleanly alongside the 5 FC summaries and top-5
    FC eigenvalues.
    """
    n = int(sc_deg.shape[0])
    arr = np.atleast_2d(np.asarray(x_raw, dtype=np.float64))
    m = arr[:, :n]
    s = arr[:, n : 2 * n]
    p = arr[:, 2 * n : 3 * n]
    fc_sum = arr[:, 3 * n : 3 * n + 5]
    fc_eig = np.sort(arr[:, 3 * n + 5 :], axis=1)[:, -5:][:, ::-1]
    deg_c = sc_deg - sc_deg.mean()
    deg_norm = float(np.linalg.norm(deg_c)) + 1e-12
    m_c = m - m.mean(axis=1, keepdims=True)
    m_std = m_c.std(axis=1)
    corr_m_deg = (m_c @ deg_c) / (np.linalg.norm(m_c, axis=1) * deg_norm + 1e-12)
    s_c = s - s.mean(axis=1, keepdims=True)
    corr_s_deg = (s_c @ deg_c) / (np.linalg.norm(s_c, axis=1) * deg_norm + 1e-12)
    m_mean = m.mean(axis=1)
    s_mean = s.mean(axis=1)
    p_mean = p.mean(axis=1)
    log_feats = np.column_stack([
        np.log10(np.maximum(m_mean, 1e-6)),
        np.log10(np.maximum(m_std, 1e-6)),
        np.log10(np.maximum(m_std / np.maximum(np.abs(m_mean), 1e-6), 1e-6)),
        np.log10(np.maximum(s_mean, 1e-6)),
        np.log10(np.maximum(s.std(axis=1), 1e-6)),
        np.log10(np.maximum(p_mean, 1e-8)),
        np.log10(np.maximum(p.std(axis=1), 1e-8)),
        corr_m_deg,
        corr_s_deg,
    ])
    return np.concatenate([log_feats, fc_sum, np.log1p(np.maximum(fc_eig, 0.0))], axis=1)


def make_model_configs(data: dict[str, Any]) -> list[dict[str, Any]]:
    """Build benchmark configs for MPR (dt=0.02 for stability), RWW, and Epileptor2D."""
    w_norm = data["weights"]
    w_max = data["weights_max"]
    sc_deg_max = w_max.sum(axis=1)
    mpr = models.MontbrioPazoRoxin(
        eta=np.array([-4.6]),
        J=np.array([14.5]),
        Delta=np.array([0.7]),
        cr=np.array([1.0]),
        cv=np.array([0.0]),
    )
    rww = models.ReducedWongWang(w=np.array([0.9]))
    epi2d = models.Epileptor2D(
        x0=np.array([-2.2]),
        tt=np.array([1.0]),
        Ks=np.array([-0.5]),
        Kvf=np.array([0.0]),
    )
    return [
        {
            "name": "MPR",
            "net": _build_mosaic_network(
                mpr, w_max, dt=0.02, scale=1.4, nsig=[0.0, 0.015], diffusive=True
            ),
            "dt": 0.02,
            "n_steps": 40000,  # 800 ms (750 ms post-burn-in; 200x shorter than 150 s eLife BOLD)
            "period": 5.0,
            "burn_in_ms": 50.0,
            "params": ["coupling_scale", "m.eta"],
            "prior": BoxUniform([0.05, -6.0], [3.0, -3.5]),
            "features": ["mean", "std", "average_power", "fc_summary", "fc_eigenspectrum"],
            "feature_projector": lambda x, _d=sc_deg_max: _compact_mpr_features(x, _d),
        },
        {
            "name": "RWW",
            "net": _build_mosaic_network(rww, w_norm, dt=1.0, nsig=1e-4),
            "dt": 1.0,
            "n_steps": 1000,
            "period": 10.0,
            "burn_in_ms": 100.0,
            "params": ["coupling_scale", "m.w"],
            "prior": BoxUniform([0.1, 0.4], [3.0, 1.2]),
            "features": ["mean", "std", "average_power", "fc_summary"],
        },
        {
            "name": "Epileptor2D",
            "net": _build_mosaic_network(
                epi2d, w_norm, dt=0.05, nsig=1e-4, diffusive=True
            ),
            "dt": 0.05,
            "n_steps": 8000,  # 400 ms (360 ms post-burn-in)
            "period": 0.5,
            "burn_in_ms": 40.0,
            "params": ["coupling_scale", "m.x0"],
            "prior": BoxUniform([0.0, -2.6], [0.5, -1.4]),
            "features": ["mean", "std", "max", "fc_summary"],
        },
    ]


# Keep private alias for backwards compatibility if referenced internally.
_make_model_configs = make_model_configs


def _time_bank(
    cfg: dict[str, Any], n_sims: int, device: str, seed: int = 0
) -> tuple[float, int, float]:
    fp = FeaturePipeline(
        cfg["features"],
        voi_indices=[0],
        burn_in_ms=cfg["burn_in_ms"],
        fs=1000.0 / float(cfg["period"]),
    )
    t0 = time.perf_counter()
    bank = sample_prior_predictive(
        cfg["net"],
        cfg["prior"],
        param_names=cfg["params"],
        feature_pipeline=fp,
        n_sims=n_sims,
        seed=seed,
        n_steps=cfg["n_steps"],
        device=device,
        monitors=[monitors.TemporalAverage(period=cfg["period"])],
    )
    elapsed = time.perf_counter() - t0
    return elapsed, int(bank.n_valid), float(bank.invalid_rate)


def run_vulkan_benchmarks(
    data: dict[str, Any], batch_sizes: tuple[int, ...] = (64, 128, 512)
) -> dict[str, Any]:
    """Benchmark hardware Vulkan GPU vs CPU OpenMP across MPR, RWW, Epileptor2D."""
    dev_id, dev_name = detect_vulkan_device()
    cfgs = make_model_configs(data)
    rows: list[dict[str, Any]] = []
    for cfg in cfgs:
        if dev_id.startswith("vulkan"):
            _time_bank(
                {**cfg, "n_steps": 200, "burn_in_ms": 0.0, "period": min(cfg["period"], cfg["dt"] * 20.0)},
                8,
                dev_id,
                seed=99,
            )
        for n_sims in batch_sizes:
            t_vk, n_ok, inv_rate = _time_bank(cfg, n_sims, dev_id, seed=0)
            t_cpu, _, _ = _time_bank(cfg, n_sims, "cpu-openmp", seed=0)
            rows.append(
                {
                    "model": cfg["name"],
                    "n_sims": int(n_sims),
                    "t_vk": float(t_vk),
                    "t_cpu": float(t_cpu),
                    "sps_vk": float(n_sims / max(t_vk, 1e-9)),
                    "sps_cpu": float(n_sims / max(t_cpu, 1e-9)),
                    "speedup": float(t_cpu / max(t_vk, 1e-9)),
                    "n_valid": n_ok,
                    "invalid_rate": inv_rate,
                }
            )
    return {"device_id": dev_id, "device_name": dev_name, "rows": rows}


def _simulate_single(
    net: mosaic.NetworkSet,
    n_steps: int,
    params: dict[str, float],
    period: float = 5.0,
    seed: int = 7,
    device: str = "cpu-openmp",
) -> np.ndarray:
    kw = {k: np.array([v], dtype=np.float64) for k, v in params.items()}
    res = sweep(
        net,
        n_steps,
        device=device,
        seed=seed,
        noise_seeds=[seed],
        monitors=[monitors.TemporalAverage(period=period)],
        **kw,
    )
    return np.asarray(res.squeezed(), dtype=np.float64)[0]


def _compute_fc(ts_tn: np.ndarray) -> np.ndarray:
    """Compute correlation matrix FC from a (T, N) time series."""
    centered = ts_tn - ts_tn.mean(axis=0, keepdims=True)
    std = centered.std(axis=0, keepdims=True) + 1e-8
    z = centered / std
    fc = (z.T @ z) / max(ts_tn.shape[0], 1)
    np.fill_diagonal(fc, 1.0)
    return np.clip(fc, -1.0, 1.0)


def _compute_fcd(ts_tn: np.ndarray, win: int = 24, step: int = 4) -> np.ndarray:
    """Compute sliding-window cosine/Pearson FCD matrix from (T, N)."""
    n_t, n_n = ts_tn.shape
    tril_i, tril_j = np.tril_indices(n_n, -1)
    vecs = []
    for start in range(0, max(n_t - win + 1, 1), step):
        seg = ts_tn[start : start + win]
        if seg.shape[0] < 4:
            break
        v = _compute_fc(seg)[tril_i, tril_j]
        vecs.append(v - v.mean())
    if len(vecs) < 2:
        return np.eye(2)
    mat = np.stack(vecs, axis=0)
    mat = mat / (np.linalg.norm(mat, axis=1, keepdims=True) + 1e-8)
    return np.clip(mat @ mat.T, -1.0, 1.0)


def _train_and_eval_model(
    cfg: dict[str, Any],
    theta_true: np.ndarray,
    n_train: int,
    n_cal: int,
    device: str,
    estimator: str = "MAF",
    epochs: int = 45,
    ensemble_size: int = 3,
    weight_decay: float = 1e-3,
    patience: int = 6,
    validation_fraction: float = 0.15,
    seed: int = 42,
    shared_bank: Any = None,
    shared_t_sim: float = 0.0,
) -> dict[str, Any]:
    """Generate Vulkan prior-predictive bank, fit NPE, infer & calibrate."""
    n_requested = n_train + n_cal
    if shared_bank is not None:
        bank = shared_bank
        t_sim = float(shared_t_sim)
    else:
        fp = FeaturePipeline(
            cfg["features"],
            voi_indices=[0],
            burn_in_ms=cfg["burn_in_ms"],
            fs=1000.0 / float(cfg["period"]),
        )
        t0 = time.perf_counter()
        bank = sample_prior_predictive(
            cfg["net"],
            cfg["prior"],
            param_names=cfg["params"],
            feature_pipeline=fp,
            n_sims=n_requested,
            seed=seed,
            n_steps=cfg["n_steps"],
            device=device,
            monitors=[monitors.TemporalAverage(period=cfg["period"])],
        )
        t_sim = time.perf_counter() - t0
    valid = int(bank.n_valid)
    proj = cfg.get("feature_projector")
    feats_all = proj(bank.features) if proj is not None else bank.features
    n_tr = min(n_train, int(0.8 * valid))
    th_tr, x_tr = bank.theta[:n_tr], feats_all[:n_tr]
    th_cal, x_cal = bank.theta[n_tr:], feats_all[n_tr:]

    t1 = time.perf_counter()
    npe = NPE(estimator=estimator, ensemble_size=ensemble_size, prior=cfg["prior"])
    npe.fit(
        th_tr,
        x_tr,
        n_epochs=epochs,
        batch_size=128,
        weight_decay=weight_decay,
        patience=patience,
        validation_fraction=validation_fraction,
        seed=seed,
    )
    t_train = time.perf_counter() - t1

    dists = np.linalg.norm(
        (th_cal - theta_true[None, :]) / (cfg["prior"].std[None, :] + 1e-8), axis=1
    )
    obs_idx = int(np.argmin(dists))
    th_obs = np.asarray(th_cal[obs_idx], dtype=np.float64)
    x_obs = np.asarray(x_cal[obs_idx], dtype=np.float64)

    t2 = time.perf_counter()
    post = infer_posterior(npe, x_obs, n_samples=2000, seed=seed)
    t_infer = time.perf_counter() - t2

    cal_n = min(150, th_cal.shape[0])
    cal_report = evaluate_calibration(
        npe, cfg["prior"], th_cal[:cal_n], x_cal[:cal_n], n_posterior_samples=150, seed=seed
    )
    ranks = sbc_ranks(
        npe, th_cal[:cal_n], x_cal[:cal_n], n_posterior_samples=150, seed=seed
    )
    shrink, zsc = shrinkage_zscore(
        post.samples[None, :, :],
        th_obs[None, :],
        np.asarray(cfg["prior"].std, dtype=np.float64),
    )
    return {
        "name": cfg["name"],
        "params": cfg["params"],
        "prior": cfg["prior"],
        "npe": npe,
        "theta_true": th_obs,
        "theta_target": theta_true,
        "samples": np.asarray(post.samples, dtype=np.float64),
        "shrinkage": np.asarray(shrink[0], dtype=np.float64),
        "zscore": np.asarray(zsc[0], dtype=np.float64),
        "calibration": cal_report,
        "ranks": np.asarray(ranks, dtype=np.float64),
        "n_requested": n_requested,
        "n_valid": valid,
        "valid_rate": float(bank.valid_rate),
        "invalid_rate": float(bank.invalid_rate),
        "n_train": n_tr,
        "t_sim": t_sim,
        "t_train": t_train,
        "t_infer_ms": t_infer * 1000.0,
        "estimator": estimator,
        "device": device,
        "net": cfg["net"],
        "n_steps": cfg["n_steps"],
        "period": cfg["period"],
        "burn_in_ms": cfg["burn_in_ms"],
        "_bank": bank,
    }


def _simulate_pair(
    res: dict[str, Any], seed_obs: int = 11, seed_pred: int = 23
) -> tuple[np.ndarray, np.ndarray]:
    p_names = res["params"]
    obs_p = {k: float(v) for k, v in zip(p_names, res["theta_true"])}
    pred_p = {k: float(v) for k, v in zip(p_names, np.median(res["samples"], axis=0))}
    burn_idx = int(round(res["burn_in_ms"] / max(res["period"], 1e-6)))
    ts_obs = _simulate_single(
        res["net"], res["n_steps"], obs_p, period=res["period"], seed=seed_obs
    )[burn_idx:, 0, :]
    ts_pred = _simulate_single(
        res["net"], res["n_steps"], pred_p, period=res["period"], seed=seed_pred
    )[burn_idx:, 0, :]
    return ts_obs, ts_pred


def run_vbi_suite(
    data: dict[str, Any],
    n_train: int = 3000,
    n_cal: int = 600,
    epochs: int = 45,
    ensemble_size: int = 3,
) -> dict[str, Any]:
    """Run amortized NPE inference across MPR, RWW, and Epileptor2D on Vulkan."""
    dev_id, dev_name = detect_vulkan_device()
    cfgs = make_model_configs(data)
    targets = {
        "MPR": np.array([1.40, -4.6]),
        "RWW": np.array([1.2, 0.85]),
        "Epileptor2D": np.array([0.22, -1.85]),
    }
    results: dict[str, Any] = {}
    for cfg in cfgs:
        res = _train_and_eval_model(
            cfg,
            targets[cfg["name"]],
            n_train,
            n_cal,
            device=dev_id,
            estimator="MAF",
            epochs=epochs,
            ensemble_size=ensemble_size,
        )
        ts_obs, ts_pred = _simulate_pair(res)
        res["ts_obs"] = ts_obs
        res["ts_pred"] = ts_pred
        res["fc_obs"] = _compute_fc(ts_obs)
        res["fc_pred"] = _compute_fc(ts_pred)
        win = max(12, ts_obs.shape[0] // 8)
        step = max(2, win // 5)
        res["fcd_obs"] = _compute_fcd(ts_obs, win=win, step=step)
        res["fcd_pred"] = _compute_fcd(ts_pred, win=win, step=step)
        results[cfg["name"]] = res

    mpr_bank = results["MPR"].pop("_bank")
    mpr_t_sim = results["MPR"]["t_sim"]
    for _k in ("RWW", "Epileptor2D"):
        results[_k].pop("_bank", None)
    mpr_nsf = _train_and_eval_model(
        cfgs[0],
        targets["MPR"],
        n_train,
        n_cal,
        device=dev_id,
        estimator="NSF",
        epochs=epochs,
        ensemble_size=ensemble_size,
        seed=43,
        shared_bank=mpr_bank,
        shared_t_sim=mpr_t_sim,
    )
    mpr_nsf.pop("_bank", None)
    results["MPR_NSF"] = mpr_nsf
    return {"device_id": dev_id, "device_name": dev_name, "models": results}


def run_mpr_heterogeneous_demo(
    data: dict[str, Any],
    n_groups: int = 12,
    n_train: int = 1800,
    n_steps: int = 20000,
    epochs: int = 45,
    ensemble_size: int = 3,
    chunk_size: int = 600,
) -> dict[str, Any]:
    """Infer 12-group heterogeneous excitability eta_g on HCP-84 via real Vulkan MPR runs."""
    dev_id, _ = detect_vulkan_device()
    rng = np.random.default_rng(2025)
    weights = data["weights_max"]
    n_nodes = data["n_nodes"]
    group_size = n_nodes // n_groups
    group_ids = np.clip(np.arange(n_nodes) // group_size, 0, n_groups - 1)
    eta_true_g = np.clip(
        np.linspace(-5.6, -3.9, n_groups) + rng.uniform(-0.15, 0.15, n_groups),
        -5.9,
        -3.6,
    )

    g_true = 1.2
    period = 5.0
    burn_idx = 10  # 50 ms at period=5 ms (400 ms total at dt=0.02, n_steps=20000)
    mpr_base = models.MontbrioPazoRoxin(
        eta=np.full(n_nodes, -4.6),
        J=np.array([14.5]),
        Delta=np.array([0.7]),
        cr=np.array([1.0]),
        cv=np.array([0.0]),
    )
    net = _build_mosaic_network(
        mpr_base, weights, dt=0.02, scale=g_true, nsig=[0.0, 0.015], diffusive=True
    )

    def _extract_group_feats(ts_btn: np.ndarray) -> np.ndarray:
        """Compute (B, 3*n_groups) group-averaged mean, log-std, log-power features."""
        r_post = ts_btn[:, burn_idx:, :]  # (B, T, N)
        m_n = np.mean(r_post, axis=1)
        s_n = np.std(r_post, axis=1)
        p_n = np.mean(r_post * r_post, axis=1)
        m_g = np.stack([m_n[:, group_ids == g].mean(axis=1) for g in range(n_groups)], axis=1)
        s_g = np.stack([s_n[:, group_ids == g].mean(axis=1) for g in range(n_groups)], axis=1)
        p_g = np.stack([p_n[:, group_ids == g].mean(axis=1) for g in range(n_groups)], axis=1)
        return np.concatenate(
            [
                np.log10(np.maximum(m_g, 1e-6)),
                np.log10(np.maximum(s_g, 1e-6)),
                np.log10(np.maximum(p_g, 1e-8)),
            ],
            axis=1,
        )

    prior = BoxUniform([-6.0] * n_groups, [-3.5] * n_groups)
    n_total = n_train + 200
    theta_all = np.asarray(prior.sample(n_total, rng=rng), dtype=np.float64)
    feat_chunks: list[np.ndarray] = []
    valid_chunks: list[np.ndarray] = []
    t0 = time.perf_counter()
    for start in range(0, n_total, chunk_size):
        end = min(start + chunk_size, n_total)
        eta_nodes = theta_all[start:end][:, group_ids]
        sw = sweep(
            net,
            n_steps,
            params={"m.eta": eta_nodes},
            grid=False,
            device=dev_id,
            monitors=[monitors.TemporalAverage(period=period)],
            seed=42 + start,
        )
        raw_r = np.asarray(sw.squeezed(), dtype=np.float64)[:, :, 0, :]  # (B, T, N)
        ok = np.all(np.isfinite(raw_r), axis=(1, 2)) & (np.max(np.abs(raw_r), axis=(1, 2)) < 50.0)
        valid_chunks.append(ok)
        raw_safe = np.where(np.isfinite(raw_r), raw_r, 0.0)
        feat_chunks.append(_extract_group_feats(raw_safe))
    t_sim = time.perf_counter() - t0

    valid_mask = np.concatenate(valid_chunks, axis=0)
    theta_ok = theta_all[valid_mask]
    x_ok = np.concatenate(feat_chunks, axis=0)[valid_mask]
    n_tr = min(n_train, int(0.9 * len(theta_ok)))
    invalid_rate = float(1.0 - np.mean(valid_mask))

    t1 = time.perf_counter()
    npe = NPE(estimator="MAF", ensemble_size=ensemble_size, prior=prior)
    npe.fit(theta_ok[:n_tr], x_ok[:n_tr], n_epochs=epochs, batch_size=128, seed=7)
    t_train = time.perf_counter() - t1

    obs_sw = sweep(
        net,
        n_steps,
        params={"m.eta": eta_true_g[group_ids][None, :]},
        grid=False,
        device=dev_id,
        monitors=[monitors.TemporalAverage(period=period)],
        seed=999,
    )
    ts_vk_full = np.asarray(obs_sw.squeezed(), dtype=np.float64)[:, :, 0, :]
    x_obs = _extract_group_feats(ts_vk_full)[0]
    ts_vk = ts_vk_full[0, burn_idx:, :]

    post = infer_posterior(npe, x_obs, n_samples=2500, seed=7)
    shrink, zsc = shrinkage_zscore(
        post.samples[None, :, :],
        eta_true_g[None, :],
        np.asarray(prior.std, dtype=np.float64),
    )
    return {
        "eta_true": eta_true_g,
        "samples": np.asarray(post.samples, dtype=np.float64),
        "shrinkage": np.asarray(shrink[0], dtype=np.float64),
        "zscore": np.asarray(zsc[0], dtype=np.float64),
        "group_labels": [f"G{g+1:02d} ({data['labels'][g*group_size][:8]})" for g in range(n_groups)],
        "ts_vk": ts_vk,
        "fc_vk": _compute_fc(ts_vk),
        "device_id": dev_id,
        "n_valid": int(valid_mask.sum()),
        "n_requested": int(n_total),
        "invalid_rate": invalid_rate,
        "t_sim": float(t_sim),
        "t_train": float(t_train),
    }


def _split_matrix_plot(
    ax: plt.Axes,
    m_upper: np.ndarray,
    m_lower: np.ndarray,
    title_top: str,
    title_left: str,
    vmin: float = -0.2,
    vmax: float = 1.0,
) -> Any:
    """Plot upper-triangular observed vs lower-triangular predicted matrix."""
    n = m_upper.shape[0]
    comb = np.full((n, n), np.nan)
    iu = np.triu_indices(n, 1)
    il = np.tril_indices(n, -1)
    comb[iu] = m_upper[iu]
    comb[il] = m_lower[il]
    cmap = plt.get_cmap("hot").copy()
    cmap.set_bad("white")
    im = ax.imshow(comb, vmin=vmin, vmax=vmax, cmap=cmap, aspect="equal")
    ax.set_title(title_top, fontsize=9)
    ax.set_ylabel(title_left, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    return im


def plot_vulkan_benchmarks(bench: dict[str, Any]) -> plt.Figure:
    """Plot hardware Vulkan vs CPU OpenMP throughput and speedup across models."""
    rows = bench["rows"]
    models_u = ["MPR", "RWW", "Epileptor2D"]
    colors = {"MPR": "#1f77b4", "RWW": "#2ca02c", "Epileptor2D": "#d62728"}
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
    for name in models_u:
        sub = [r for r in rows if r["model"] == name]
        ns = [r["n_sims"] for r in sub]
        axes[0].plot(ns, [r["sps_vk"] for r in sub], "o-", color=colors[name], lw=2, label=f"{name} ({bench['device_id']})")
        axes[0].plot(ns, [r["sps_cpu"] for r in sub], "s--", color=colors[name], alpha=0.55, label=f"{name} (cpu-openmp)")
        axes[1].plot(ns, [r["speedup"] for r in sub], "o-", color=colors[name], lw=2, label=name)
    all_ns = sorted({int(r["n_sims"]) for r in rows})
    for ax in axes:
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(mticker.FixedLocator(all_ns))
        ax.xaxis.set_major_formatter(mticker.FixedFormatter([str(v) for v in all_ns]))
        ax.xaxis.set_minor_locator(mticker.NullLocator())
        ax.grid(alpha=0.3, which="both")
    axes[0].set(yscale="log", xlabel="Simulation bank size (N_sims)", ylabel="Throughput (sims / s)",
                title=f"84-ROI Bank Throughput ({bench['device_name']})")
    axes[0].legend(fontsize=7, ncol=2)
    axes[1].axhline(1.0, color="gray", ls=":", lw=1)
    axes[1].set(xlabel="Simulation bank size (N_sims)", ylabel="Vulkan / CPU OpenMP speedup (x)",
                title="Vulkan GPU Speedup vs CPU OpenMP")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    return fig


def _plot_maf_vs_nsf_bar(ax: plt.Axes, suite: dict[str, Any]) -> None:
    """Grouped bar comparing MPR_MAF vs MPR_NSF calibration metrics with explicit value labels."""
    maf = suite["models"]["MPR"]
    nsf = suite["models"]["MPR_NSF"]
    labels = ["Shrinkage", "HPD90", "min KS p"]
    v_maf = [float(maf["shrinkage"].mean()), float(maf["calibration"].hpd_at(0.9)), float(np.min(maf["calibration"].ks_pvalues))]
    v_nsf = [float(nsf["shrinkage"].mean()), float(nsf["calibration"].hpd_at(0.9)), float(np.min(nsf["calibration"].ks_pvalues))]
    x = np.arange(len(labels))
    w = 0.34
    b1 = ax.bar(x - w / 2, v_maf, w, color="#e64b35", label=f"MAF (train {maf['t_train']:.2f}s)")
    b2 = ax.bar(x + w / 2, v_nsf, w, color="#4e79a7", label=f"NSF (train {nsf['t_train']:.2f}s)")
    ax.bar_label(b1, fmt="%.2f", fontsize=7.0, padding=2)
    ax.bar_label(b2, fmt="%.2f", fontsize=7.0, padding=2)
    ax.axhline(0.90, color="#2ca02c", ls=":", lw=1.0, label="Target HPD90")
    ax.set(xticks=x, xticklabels=labels, ylim=(0.0, 1.18), title="MPR: MAF vs NSF Comparison")
    ax.legend(fontsize=7.2, loc="upper right")
    ax.grid(axis="y", alpha=0.25)


def plot_vbi_overview(suite: dict[str, Any]) -> plt.Figure:
    """Plot MPR, RWW, Epileptor2D posteriors, SBC uniformity & MAF-vs-NSF bar."""
    model_names = ["MPR", "RWW", "Epileptor2D"]
    fig = plt.figure(figsize=(13.8, 10.6))
    gs = GridSpec(4, 4, height_ratios=[1.0, 1.0, 1.0, 0.75], hspace=0.52, wspace=0.35)
    labels_map = {
        "MPR": (r"$G$", r"$\eta$"),
        "RWW": (r"$G$", r"$w$"),
        "Epileptor2D": (r"$G$", r"$x_0$"),
    }
    for row, name in enumerate(model_names):
        res = suite["models"][name]
        s = res["samples"]
        th = res["theta_true"]
        lo = np.asarray(res["prior"].low, dtype=float)
        hi = np.asarray(res["prior"].high, dtype=float)
        p0, p1 = labels_map[name]
        for j, lbl in enumerate((p0, p1)):
            ax = fig.add_subplot(gs[row, j])
            ax.hist(s[:, j], bins=28, density=True, color="#e64b35", alpha=0.75, label="NPE (MAF)")
            ax.axvline(th[j], color="#2ca02c", ls="--", lw=2, label="True")
            ax.axhline(1.0 / (hi[j] - lo[j]), color="#1f77b4", lw=1.2, label="Prior")
            ax.set(xlim=(lo[j], hi[j]), xlabel=lbl, ylabel="Density" if j == 0 else "")
            ax.set_title(f"{name}: {lbl} posterior", fontsize=9)
            if row == 0 and j == 0:
                ax.legend(fontsize=7)
        ax = fig.add_subplot(gs[row, 2])
        ax.hexbin(s[:, 0], s[:, 1], gridsize=22, cmap="inferno", mincnt=1)
        ax.scatter([th[0]], [th[1]], marker="*", s=130, color="#00e676", edgecolor="k", zorder=5)
        ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), xlabel=p0, ylabel=p1,
               title=f"{name}: joint ({res['t_infer_ms']:.1f} ms)")
        ax = fig.add_subplot(gs[row, 3])
        ranks = res["ranks"][:, 0]
        counts, _, _ = ax.hist(ranks, bins=10, range=(0, 150), color="#4e79a7", alpha=0.8, edgecolor="white")
        ax.axhline(len(ranks) / 10.0, color="k", ls="--", lw=1)
        max_c = max(float(counts.max()), len(ranks) / 10.0, 1.0)
        ax.set_ylim(0, max_c * 1.32)
        p_ks = float(np.min(res["calibration"].ks_pvalues))
        cov90 = float(res["calibration"].hpd_at(0.9))
        mean_abs_z = float(np.abs(res["zscore"]).mean())
        ax.set(xlabel="SBC rank (G)", ylabel="Count",
               title=f"Shrink={res['shrinkage'].mean():.3f}, |z|={mean_abs_z:.2f}, HPD90={cov90:.2f}")
        ax.text(0.03, 0.86, f"min KS p={p_ks:.2f}", transform=ax.transAxes, fontsize=7.5,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.90))

    ax_bar = fig.add_subplot(gs[3, :2])
    _plot_maf_vs_nsf_bar(ax_bar, suite)
    ax_ov = fig.add_subplot(gs[3, 2:])
    maf = suite["models"]["MPR"]
    nsf = suite["models"]["MPR_NSF"]
    ax_ov.hist(maf["samples"][:, 0], bins=28, density=True, color="#e64b35", alpha=0.55, label=f"MAF (shrink={maf['shrinkage'][0]:.3f})")
    ax_ov.hist(nsf["samples"][:, 0], bins=28, density=True, color="#4e79a7", alpha=0.55, label=f"NSF (shrink={nsf['shrinkage'][0]:.3f})")
    ax_ov.axvline(maf["theta_true"][0], color="#2ca02c", ls="--", lw=2, label="True G")
    ax_ov.set(xlim=(0.05, 3.0), xlabel=r"Global coupling $G$", ylabel="Density", title="MPR $G$ Posterior: MAF vs NSF")
    ax_ov.legend(fontsize=7.2)

    fig.suptitle(
        f"Virtual Brain Inference (VBI) in TVB — Amortized NPE on {suite['device_name']}",
        fontsize=12,
    )
    fig.subplots_adjust(left=0.06, right=0.97, top=0.93, bottom=0.06)
    return fig


def plot_mpr_elife7_repro(suite: dict[str, Any], het: dict[str, Any]) -> plt.Figure:
    """Reproduce layout of Ziaeemehr et al. (2025) eLife Fig. 7 panels A–G."""
    mpr = suite["models"]["MPR"]
    fig = plt.figure(figsize=(12.8, 8.8))
    gs = GridSpec(4, 3, width_ratios=[1.1, 1.1, 1.45], height_ratios=[0.75, 0.75, 1.2, 0.95], hspace=0.54, wspace=0.56)

    t = np.arange(mpr["ts_obs"].shape[0]) * mpr["period"]
    ax_a = fig.add_subplot(gs[0, :2])
    for i in range(4):
        sig = mpr["ts_obs"][:, i * 15]
        ax_a.plot(t, sig - sig.mean() + i * 0.04, color="#1b9e3e", lw=1.0)
    ax_a.set(ylabel="observed", title="A. Observed MPR rate (4/84 ROIs, 750 ms post-burn-in)", xticks=[], yticks=[])

    ax_b = fig.add_subplot(gs[1, :2])
    for i in range(4):
        sig = mpr["ts_pred"][:, i * 15]
        ax_b.plot(t, sig - sig.mean() + i * 0.04, color="#e64b35", lw=1.0)
    ax_b.set(ylabel="predicted", xlabel="Time [ms]", title="B. Posterior-predictive MPR rate (750 ms vs 150 s BOLD)", yticks=[])

    ax_c = fig.add_subplot(gs[2, 0])
    im_c = _split_matrix_plot(ax_c, mpr["fc_obs"], mpr["fc_pred"], "C. Obs FC (top) / Pred (bot)", "", vmin=-0.15, vmax=0.45)
    plt.colorbar(im_c, ax=ax_c, fraction=0.046, pad=0.04)

    ax_d = fig.add_subplot(gs[2, 1])
    im_d = _split_matrix_plot(ax_d, mpr["fcd_obs"], mpr["fcd_pred"], "D. Obs FCD (top) / Pred (bot)", "", vmin=0.0, vmax=0.5)
    plt.colorbar(im_d, ax=ax_d, fraction=0.046, pad=0.04)

    ax_f = fig.add_subplot(gs[3, 0])
    ax_f.hist(mpr["samples"][:, 0], bins=28, density=True, color="#e64b35", alpha=0.8)
    ax_f.axvline(mpr["theta_true"][0], color="#1b9e3e", ls="--", lw=2)
    ax_f.axhline(1.0 / (3.0 - 0.05), color="#1f77b4", lw=1.3, label="Prior")
    ax_f.set(xlim=(0.05, 3.0), xlabel=r"$G$", ylabel="Density", title="F. Global coupling G (Vulkan)")

    ax_g = fig.add_subplot(gs[3, 1])
    ax_g.scatter(het["shrinkage"], np.abs(het["zscore"]), marker="d", s=55, color="#f5a623", edgecolor="k", lw=0.4, label=r"$\eta_g$ (Vulkan 12-grp MPR)")
    ax_g.scatter([mpr["shrinkage"][0]], [abs(mpr["zscore"][0])], marker="^", s=105, color="#e64b35", edgecolor="k", lw=0.6, zorder=5, label=r"$G$ (Vulkan MPR)")
    ax_g.axvline(0.0, color="#555555", ls="--", lw=1.0, zorder=1)
    x_lo = min(0.0, float(mpr["shrinkage"][0]) - 0.08, float(np.min(het["shrinkage"])) - 0.05)
    z_top = max(5.0, float(np.abs(mpr["zscore"][0])) + 0.8, float(np.abs(het["zscore"]).max()) + 0.8)
    ax_g.set(xlim=(x_lo, 1.05), ylim=(0.0, z_top), xlabel="Shrinkage", ylabel="|Z-score|", title="G. Calibration diagnostics")
    ax_g.grid(alpha=0.3)
    ax_g.legend(fontsize=6.8, loc="upper left")

    ax_e = fig.add_subplot(gs[:, 2])
    cmap = plt.get_cmap("YlOrRd")
    n_g = len(het["eta_true"])
    for g in range(n_g):
        vals = het["samples"][:, g]
        hist, edges = np.histogram(vals, bins=40, range=(-6.0, -3.5), density=True)
        xc = 0.5 * (edges[:-1] + edges[1:])
        h_max = max(float(hist.max()), 1e-8)
        scaled = hist / h_max * 0.85
        col = cmap(0.2 + 0.75 * (g / max(n_g - 1, 1)))
        ax_e.fill_between(xc, g, g + scaled, color=col, alpha=0.88)
        ax_e.plot(xc, g + scaled, color="white", lw=0.6)
        # Properly scaled uniform prior reference height for each group's ridge.
        p_h = (1.0 / 2.5) / h_max * 0.85
        ax_e.plot([-6.0, -3.5], [g + p_h, g + p_h], color="#1f77b4", ls=":", lw=0.9, alpha=0.8)
        ax_e.plot([het["eta_true"][g], het["eta_true"][g]], [g, g + 0.75], color="#1b9e3e", lw=2.0)
    ax_e.set(
        xlim=(-6.0, -3.5),
        ylim=(-0.2, n_g + 0.2),
        yticks=range(n_g),
        yticklabels=het["group_labels"],
        xlabel=r"Excitability $\eta$",
        title="E. Group posteriors (Vulkan MPR; dotted blue = prior)",
    )
    ax_e.tick_params(axis="y", labelsize=7.5)
    fig.subplots_adjust(left=0.07, right=0.96, top=0.93, bottom=0.08)
    return fig


def plot_paired_reference(suite: dict[str, Any], het: dict[str, Any]) -> plt.Figure:
    """Pair original Ziaeemehr et al. (2025) eLife Fig. 7 with TVB reproduction."""
    ref_path = _demos_dir() / "figures" / "Ziaeemehr_2025_ref_fig.jpg"
    repro_fig = plot_mpr_elife7_repro(suite, het)
    try:
        fig = compose_paired_figure(
            ref_path,
            repro_fig,
            ref_title="Original eLife Fig. 7 (Ziaeemehr et al., 2025, CC-BY 4.0)",
            repro_title="TVB + Vulkan GPU + tvb.inference Reproduction",
            layout="horizontal",
            figsize=(14.5, 6.8),
        )
    finally:
        plt.close(repro_fig)
    return fig


def summarize_metrics(bench: dict[str, Any], suite: dict[str, Any]) -> dict[str, Any]:
    """Extract concise scalar metrics using Stage 1 PosteriorCalibrationReport properties."""
    out: dict[str, Any] = {"device": f"{suite['device_id']} ({suite['device_name']})"}
    for name in ("MPR", "RWW", "Epileptor2D", "MPR_NSF"):
        r = suite["models"][name]
        cal = r["calibration"]
        out[name] = {
            "shrinkage": float(r["shrinkage"].mean()),
            "shrink_g": float(r["shrinkage"][0]),
            "abs_z": float(np.abs(r["zscore"]).mean()),
            "cal_mean_abs_z": float(cal.mean_abs_z()),
            "cal_mean_z_bias": float(cal.mean_z_bias()),
            "hpd90": float(cal.hpd_at(0.9)),
            "min_ks_p": float(np.min(cal.ks_pvalues)),
            "n_requested": int(r["n_requested"]),
            "n_valid": int(r["n_valid"]),
            "invalid_rate": float(r["invalid_rate"]),
            "n_train": int(r["n_train"]),
            "t_sim": float(r["t_sim"]),
            "t_train": float(r["t_train"]),
            "t_infer_ms": float(r["t_infer_ms"]),
        }
    out["max_speedup"] = max(row["speedup"] for row in bench["rows"])
    return out

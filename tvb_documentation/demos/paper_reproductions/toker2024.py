# -*- coding: utf-8 -*-
#
# TheVirtualBrain-Scientific Package. This package holds all simulators, and
# analysers necessary to run brain-simulations.
#
# (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
# GPL-3.0-or-later
#
"""Helpers for reproducing Toker et al. (2024), eLife 13:e86547.

DOI: https://doi.org/10.7554/eLife.86547 (CC0).
Archive: Figshare 24777081 (3 EIRS-BG ``.conf`` files + ``figure_8_data.mat``).
Note: Figshare's R2 redirect requires a standard browser/curl User-Agent header.
"""

from __future__ import annotations

import re
import urllib.request
import warnings
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import scipy.io
from scipy.signal import butter, filtfilt, find_peaks, hilbert
from scipy.spatial import cKDTree
from tvb.analyzers import complexity, spectral
from tvb.simulator.models.expr_model import ExprModel

from . import data_utils

FIGSHARE_URLS: Dict[str, str] = {
    "wake_configuration_file.conf": "https://ndownloader.figshare.com/files/43558092",
    "anesthesia_configuration_file.conf": "https://ndownloader.figshare.com/files/43558107",
    "seizure_configuration_file.conf": "https://ndownloader.figshare.com/files/43558089",
    "figure_8_data.mat": "https://ndownloader.figshare.com/files/43558113",
}

POP_NAMES = ("Excitatory", "Inhibitory", "TRN", "Relay", "D1", "D2", "GPi", "GPe", "STN")
POP_SHORT = ("e", "i", "r", "s", "d1", "d2", "p1", "p2", "z")


def _download_figshare(url: str, dest) -> None:
    """Download a Figshare file using a User-Agent accepted by Figshare's R2 CDN."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8.5.0", "Accept": "*/*"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = resp.read()
    if len(data) < 64:
        raise RuntimeError(f"Unexpectedly small download ({len(data)} bytes) from {url}")
    dest.write_bytes(data)


def _synthetic_fallback_configs() -> Dict[str, object]:
    """Compact offline fallback mirroring the 9-pop EIRS-BG parameter scale."""
    base_theta = [0.0297, 0.0116, 0.0014, 0.0035, 0.0057, 0.0084, 0.0037, 0.0047, 0.0112]
    base_sigma = [0.00126, 0.00453, 0.00292, 0.00434, 0.00395, 0.00315, 0.00452, 0.00277, 0.00419]
    base_qmax = [228.0, 249.0, 752.0, 466.0, 97.0, 13.6, 222.0, 202.0, 255.7]
    base_q0 = [3.87, 4.35, 9.60, 2.76, 0.60, 0.42, 33.23, 30.02, 17.26]
    # Sparse active EIRS-BG connection skeleton (cid, src, dst, nu, alpha, beta, tau, gamma)
    skel = [
        (1, "Excitatory", "Excitatory", 1.83e-3, 85.9, 322.0, 0.0062, 220.1),
        (2, "Inhibitory", "Excitatory", -1.31e-3, 42.6, 281.0, 0.0433, 0.0),
        (3, "Relay", "Excitatory", 0.72e-3, 220.9, 193.0, 0.0281, 0.0),
        (5, "Excitatory", "Inhibitory", 1.13e-3, 85.8, 175.0, 0.0004, 232.2),
        (6, "Inhibitory", "Inhibitory", -0.51e-3, 113.6, 620.0, 0.0331, 0.0),
        (7, "Relay", "Inhibitory", 0.34e-3, 129.4, 555.0, 0.0252, 0.0),
        (8, "GPe", "Inhibitory", -0.02e-3, 75.7, 205.8, 0.0341, 0.0),
        (10, "Excitatory", "TRN", 0.29e-3, 80.1, 425.3, 0.0365, 73.0),
        (11, "Relay", "TRN", 0.02e-3, 45.1, 492.0, 0.0022, 0.0),
        (12, "GPe", "TRN", -0.33e-3, 187.0, 791.0, 0.0473, 0.0),
        (14, "Excitatory", "Relay", 0.49e-3, 63.1, 317.9, 0.0229, 138.0),
        (15, "TRN", "Relay", -0.33e-3, 44.8, 483.9, 0.0018, 0.0),
        (16, "GPi", "Relay", -0.02e-3, 182.0, 129.6, 0.0014, 0.0),
        (17, "GPe", "Relay", -0.22e-3, 162.8, 348.0, 0.0091, 0.0),
        (18, "Stimulus", "Relay", 0.96e-3, 63.8, 914.8, 0.0, 0.0),
        (20, "Excitatory", "D1", 0.80e-3, 246.5, 198.4, 0.0007, 23.0),
        (21, "Relay", "D1", 0.10e-3, 152.7, 258.0, 0.0015, 0.0),
        (22, "D1", "D1", -0.15e-3, 143.3, 521.6, 0.0022, 0.0),
        (23, "GPe", "D1", -0.09e-3, 122.0, 262.9, 0.0373, 0.0),
        (25, "Excitatory", "D2", 0.71e-3, 67.1, 899.7, 0.0007, 143.0),
        (26, "Relay", "D2", 0.02e-3, 125.0, 597.9, 0.0021, 0.0),
        (27, "D2", "D2", -0.25e-3, 53.2, 390.0, 0.0299, 0.0),
        (28, "GPe", "D2", -0.45e-3, 67.9, 294.7, 0.0455, 0.0),
        (30, "D1", "GPi", -0.08e-3, 41.0, 725.0, 0.0012, 0.0),
        (31, "GPe", "GPi", -0.03e-3, 116.1, 630.4, 0.0006, 0.0),
        (32, "STN", "GPi", 0.19e-3, 148.6, 403.4, 0.0012, 0.0),
        (34, "D2", "GPe", -0.22e-3, 37.0, 710.0, 0.0006, 0.0),
        (35, "GPe", "GPe", -0.10e-3, 23.4, 311.0, 0.0028, 0.0),
        (36, "STN", "GPe", 0.23e-3, 79.2, 367.8, 0.0004, 0.0),
        (38, "Excitatory", "STN", 0.11e-3, 91.9, 659.0, 0.0007, 95.0),
        (39, "GPe", "STN", -0.03e-3, 136.0, 730.0, 0.0006, 0.0),
    ]

    def _mk(theta_e: float, nu2_scale: float, nu14_scale: float) -> Dict[str, dict]:
        pops = {
            i + 1: {
                "name": POP_NAMES[i],
                "theta": theta_e if i == 0 else base_theta[i],
                "sigma": base_sigma[i],
                "qmax": base_qmax[i],
                "q0": base_q0[i],
            }
            for i in range(9)
        }
        pops[10] = {"name": "Stimulus", "mean": 2.6554, "std": 14.4109}
        conns, dends, props, nus = {}, {}, {}, {}
        for cid, src, dst, nu, alp, bet, tau, gam in skel:
            scale = nu2_scale if cid == 2 else (nu14_scale if cid == 14 else 1.0)
            conns[cid] = (src, dst)
            dends[cid] = {"alpha": alp, "beta": bet}
            props[cid] = {"kind": "Wave" if gam > 0 else "Map", "tau": tau, "gamma": gam}
            nus[cid] = nu * scale
        return {"conns": conns, "pops": pops, "dends": dends, "props": props, "nus": nus}

    s = np.linspace(0.0, 1.0, 51)
    fig8 = {
        "simulated_anesthesia_lyap": 0.33 + 1.0 * s,
        "simulated_anesthesia_k": 0.50 + 0.31 * s,
        "simulated_anesthesia_thal_to_cort": 0.014 - 0.020 * s,
        "simulated_anesthesia_cort_to_thal": 0.012 + 0.005 * s,
        "simulated_seizure_lyap": 0.33 - 3.55 * s,
        "simulated_seizure_k": 0.50 - 0.55 * s,
        "simulated_seizure_thal_to_cort": 0.014 - 0.69 * s,
        "simulated_seizure_cort_to_thal": 0.012 - 0.32 * s,
    }
    return {
        "wake": _mk(0.0297, 1.0, 1.0),
        "anesthesia": _mk(0.0545, 1.25, 0.85),
        "seizure": _mk(0.0220, 1.19, 1.47),
        "fig8": fig8,
        "source": "synthetic",
    }


def dendrite_eta(alpha: float, beta: float) -> float:
    """Synaptic response peak normalization factor ``eta(alpha, beta)`` (Eq. 4)."""
    a, b = float(alpha), float(beta)
    if abs(a - b) < 1e-9 * max(abs(a), abs(b), 1.0):
        return float(a * np.exp(-1.0))
    t_pk = np.log(b / a) / (b - a)
    return float((a * b / (b - a)) * (np.exp(-a * t_pk) - np.exp(-b * t_pk)))


def parse_eirs_conf(text: str) -> Dict[str, dict]:
    """Parse an ``nftsim`` EIRS-BG ``.conf`` file into structured Python dicts."""
    conns = {
        int(m.group(1)): (m.group(2), m.group(3))
        for m in re.finditer(r"Connection\s+(\d+)\s*-\s*(\w+)\s*->\s*(\w+)", text)
    }
    pops: Dict[int, dict] = {}
    dends: Dict[int, dict] = {}
    for blk in re.split(r"(?=Population\s+\d+:)", text)[1:]:
        hm = re.match(r"Population\s+(\d+):\s*(\w+)", blk)
        if not hm:
            continue
        pid, pname = int(hm.group(1)), hm.group(2)
        if pid <= 9:
            fm = re.search(
                r"Theta:\s*([-\deE.+]+)\s+Sigma:\s*([-\deE.+]+)\s+Qmax:\s*([-\deE.+]+)", blk
            )
            qm = re.search(r"Q:\s*([-\deE.+]+)", blk)
            pops[pid] = {
                "name": pname,
                "theta": float(fm.group(1)),
                "sigma": float(fm.group(2)),
                "qmax": float(fm.group(3)),
                "q0": float(qm.group(1)),
            }
            for dm in re.finditer(
                r"Dendrite\s+(\d+):\s*(Scaled|Unscaled)?[^\n]*?alpha:\s*([-\deE.+]+)\s+beta:\s*([-\deE.+]+)(?:\s+hsyn:\s*([-\deE.+]+))?",
                blk,
            ):
                dends[int(dm.group(1))] = {
                    "alpha": float(dm.group(3)),
                    "beta": float(dm.group(4)),
                    "scaled": dm.group(2) == "Scaled",
                    "hsyn": float(dm.group(5)) if dm.group(5) is not None else 0.0,
                }
        elif pid == 10:
            sm = re.search(r"Mean:\s*([-\deE.+]+)\s+StdDev:\s*([-\deE.+]+)", blk)
            pops[10] = {"name": "Stimulus", "mean": float(sm.group(1)), "std": float(sm.group(2))}
    props = {
        int(pm.group(1)): {
            "kind": pm.group(2),
            "tau": float(pm.group(3)),
            "gamma": float(pm.group(5)) if pm.group(5) else 0.0,
        }
        for pm in re.finditer(
            r"Propagator\s+(\d+):\s*(Wave|Map)\s*-\s*Tau:\s*([-\deE.+]+)"
            r"(?:\s+Range:\s*([-\deE.+]+)\s+gamma:\s*([-\deE.+]+))?",
            text,
        )
    }
    nus = {
        int(cm.group(1)): float(cm.group(2))
        for cm in re.finditer(r"Coupling\s+(\d+):\s*Map\s*-\s*nu:\s*([-\deE.+]+)", text)
    }
    return {"conns": conns, "pops": pops, "dends": dends, "props": props, "nus": nus}


def load_toker2024_dataset(synthetic: bool = False) -> Dict[str, object]:
    """Load the 3 EIRS-BG ``.conf`` files and ``figure_8_data.mat`` from Figshare 24777081."""
    if synthetic:
        return _synthetic_fallback_configs()
    cache = data_utils.cache_dir("toker2024")
    try:
        for fname, url in FIGSHARE_URLS.items():
            dest = cache / fname
            if not dest.exists() or dest.stat().st_size < 64:
                _download_figshare(url, dest)
        mat = scipy.io.loadmat(cache / "figure_8_data.mat")
        fig8 = {k: np.asarray(v, dtype=np.float64).ravel() for k, v in mat.items() if not k.startswith("__")}
        return {
            "wake": parse_eirs_conf((cache / "wake_configuration_file.conf").read_text()),
            "anesthesia": parse_eirs_conf((cache / "anesthesia_configuration_file.conf").read_text()),
            "seizure": parse_eirs_conf((cache / "seizure_configuration_file.conf").read_text()),
            "fig8": fig8,
            "source": "figshare_24777081",
        }
    except Exception as exc:  # pragma: no cover - network fallback
        warnings.warn(f"Toker 2024 Figshare download failed ({exc}); using synthetic fallback.")
        return _synthetic_fallback_configs()


def active_connection_ids(cfg: Dict[str, dict]) -> List[int]:
    """Return active non-perturbation connection IDs from a parsed EIRS-BG config."""
    return [c for c in sorted(cfg["conns"]) if cfg["conns"][c][0] != "Perturb"]


def interpolate_eirs_cfg(
    cfg_a: Dict[str, dict], cfg_b: Dict[str, dict], frac: float, mode: str = "geometric"
) -> Dict[str, dict]:
    """Interpolate all numeric EIRS-BG parameters between two states.

    Uses Eq. (8) geometric interpolation ``P0 * (P1 / P0) ** frac`` by default for
    same-sign nonzero parameters (falling back to linear for zero or sign-changing
    values), or pure linear interpolation when ``mode='linear'``.
    """
    f = float(frac)
    g = 1.0 - f

    def _lerp(a: float, b: float) -> float:
        if mode == "geometric" and a != 0.0 and b != 0.0 and (a > 0.0) == (b > 0.0):
            return float(a * ((b / a) ** f))
        return float(g * a + f * b)

    pops = {}
    for pid in cfg_a["pops"]:
        if pid <= 9:
            pops[pid] = {
                "name": cfg_a["pops"][pid]["name"],
                **{
                    k: _lerp(cfg_a["pops"][pid][k], cfg_b["pops"][pid][k])
                    for k in ("theta", "sigma", "qmax", "q0")
                },
            }
        else:
            pops[pid] = {
                "name": "Stimulus",
                "mean": _lerp(cfg_a["pops"][pid]["mean"], cfg_b["pops"][pid]["mean"]),
                "std": _lerp(cfg_a["pops"][pid]["std"], cfg_b["pops"][pid]["std"]),
            }
    dends = {
        c: {
            "alpha": _lerp(cfg_a["dends"][c]["alpha"], cfg_b["dends"][c]["alpha"]),
            "beta": _lerp(cfg_a["dends"][c]["beta"], cfg_b["dends"][c]["beta"]),
            "scaled": bool(cfg_a["dends"][c].get("scaled", False)),
            "hsyn": _lerp(cfg_a["dends"][c].get("hsyn", 0.0), cfg_b["dends"][c].get("hsyn", 0.0)),
        }
        for c in cfg_a["dends"]
    }
    props = {
        c: {
            "kind": cfg_a["props"][c]["kind"],
            "tau": _lerp(cfg_a["props"][c]["tau"], cfg_b["props"][c]["tau"]),
            "gamma": _lerp(cfg_a["props"][c]["gamma"], cfg_b["props"][c]["gamma"]),
        }
        for c in cfg_a["props"]
    }
    nus = {c: _lerp(cfg_a["nus"][c], cfg_b["nus"][c]) for c in cfg_a["nus"]}
    return {"conns": cfg_a["conns"], "pops": pops, "dends": dends, "props": props, "nus": nus}


def _dendrite_nu_scale(dend: dict, scale_hsyn: bool) -> float:
    if scale_hsyn and dend.get("scaled", False) and dend.get("hsyn", 0.0) > 0.0:
        return dend["hsyn"] / dendrite_eta(dend["alpha"], dend["beta"])
    return 1.0


def simulate_exact_eirs_delayed(
    cfg: Dict[str, dict],
    t_end_s: float = 20.0,
    dt_s: float = 0.0005,
    seed: int = 42,
    scale_hsyn: bool = False,
    noise_scale: float = 1.0,
) -> Dict[str, np.ndarray]:
    """Integrate the 31-dendrite delayed EIRS-BG ODEs parsed from ``.conf``.

    Notes:
    - Records both signed dendritic sum ``v_pop = sum(V_dend)`` (used in firing-rate
      equations) and unsigned LFP proxy ``lfp_pop = sum(|V_dend|)`` (paper LFP definition).
    - ``scale_hsyn=True`` applies Eqs. (4)–(5) peak normalization ``hsyn / eta(alpha, beta)``.
      Default is ``False`` because in this standalone Euler solver uniform ``31.5 / eta``
      attenuates ``GPe→TRN`` (conn. 12) to ``0.16–0.28×``, driving ``TRN`` high and silencing
      ``Relay`` / ``Excitatory`` across all three states (see demo Cell 1).
    - ``noise_scale`` scales the white-noise stimulus std (``1.0`` = exact ``.conf`` std at
      ``dt_ref=0.5 ms``; ``sqrt(0.0001/0.0005)≈0.447`` matches ``.conf`` ``Deltat=0.0001``
      step-noise scaling; ``0.30`` probes the low-noise near-critical regime).
    """
    rng = np.random.default_rng(seed)
    active = active_connection_ids(cfg)
    p2i = {POP_NAMES[i]: i + 1 for i in range(9)}
    buf = max(2, int(np.ceil(max(cfg["props"][c]["tau"] for c in active) / dt_s)) + 2)
    q_hist = np.zeros((buf, 10), dtype=np.float64)
    for pid in range(1, 10):
        q_hist[:, pid] = cfg["pops"][pid]["q0"]

    src = np.array([10 if cfg["conns"][c][0] == "Stimulus" else p2i[cfg["conns"][c][0]] for c in active])
    dst = np.array([p2i[cfg["conns"][c][1]] - 1 for c in active])
    alp = np.array([cfg["dends"][c]["alpha"] for c in active])
    bet = np.array([cfg["dends"][c]["beta"] for c in active])
    nu = np.array([cfg["nus"][c] * _dendrite_nu_scale(cfg["dends"][c], scale_hsyn) for c in active])
    wave = np.array([cfg["props"][c]["kind"] == "Wave" for c in active])
    gam = np.array([cfg["props"][c]["gamma"] if cfg["props"][c]["kind"] == "Wave" else 1.0 for c in active])
    lag = np.array([int(round(cfg["props"][c]["tau"] / dt_s)) for c in active])
    theta = np.array([cfg["pops"][k]["theta"] for k in range(1, 10)])
    sigma = np.array([cfg["pops"][k]["sigma"] for k in range(1, 10)])
    qmax = np.array([cfg["pops"][k]["qmax"] for k in range(1, 10)])
    q0_src = np.array([cfg["pops"][10]["mean"] if s == 10 else cfg["pops"][s]["q0"] for s in src])

    phi, dphi = q0_src.copy(), np.zeros_like(q0_src)
    v, dv = nu * q0_src, np.zeros_like(q0_src)
    is_stim = src == 10
    s_mean, s_std = cfg["pops"][10]["mean"], cfg["pops"][10]["std"]
    # Scale white-noise stimulus amplitude as 1/sqrt(dt_s) (referenced to dt_ref=0.5 ms) so
    # integrated variance dt_s^2 * Var(stim) scales linearly with dt_s (Euler-Maruyama consistency).
    s_std_eff = s_std * float(noise_scale) * np.sqrt(0.0005 / dt_s)
    nsteps = int(t_end_s / dt_s)
    stride = 4
    rec = np.zeros((nsteps // stride, 9), dtype=np.float64)
    rec_abs = np.zeros((nsteps // stride, 9), dtype=np.float64)
    ptr = 0
    for t in range(nsteps):
        q_del = q_hist[(ptr - lag) % buf, np.minimum(src, 9)].copy()
        if np.any(is_stim):
            q_del[is_stim] = s_mean + s_std_eff * rng.standard_normal()
        inp = np.where(wave, phi, q_del)
        ddphi = gam * gam * (q_del - phi) - 2.0 * gam * dphi
        phi += dt_s * dphi * wave
        dphi += dt_s * ddphi * wave
        ddv = alp * bet * (nu * inp - v) - (alp + bet) * dv
        v += dt_s * dv
        dv += dt_s * ddv
        vp = np.zeros(9, dtype=np.float64)
        np.add.at(vp, dst, v)
        qp = qmax / (1.0 + np.exp(-np.clip((vp - theta) / sigma, -40.0, 40.0)))
        ptr = (ptr + 1) % buf
        q_hist[ptr, 1:] = qp
        if t % stride == 0:
            va = np.zeros(9, dtype=np.float64)
            np.add.at(va, dst, np.abs(v))
            rec[t // stride] = vp
            rec_abs[t // stride] = va
    fs_hz = 1.0 / (dt_s * stride)
    return {
        "t_s": np.arange(rec.shape[0]) / fs_hz,
        "v_pop": rec,
        "lfp_pop": rec_abs,
        "fs_hz": np.array([fs_hz]),
    }


def extract_effective_tvb_params(cfg: Dict[str, dict], scale_hsyn: bool = False) -> Dict[str, float]:
    """Reduce a parsed EIRS-BG config to effective per-population parameters (ms units).

    Collapses per-connection dendritic filter rates ``(alpha, beta)`` via unweighted
    arithmetic mean per target population (max spreads up to ``5.2–10.9×`` for ``alpha``
    and ``3.9–7.1×`` for ``beta`` across ``wake``/``anesthesia``/``seizure``) and collapses
    the 7 ``Excitatory -> *`` ``Wave`` damping rates ``gamma`` into a single shared ``gamma_e``
    (``10.1×`` spread in ``wake`` [23.0–232.2 s⁻¹], ``21.4×`` in ``anesthesia`` [17.1–365.3 s⁻¹],
    and ``6.4×`` in ``seizure`` [36.5–232.2 s⁻¹]).
    """
    p2i = {POP_NAMES[i]: i for i in range(9)}
    active = active_connection_ids(cfg)
    params: Dict[str, float] = {}
    alp_acc = [[] for _ in range(9)]
    bet_acc = [[] for _ in range(9)]
    gam_e = []
    for c in active:
        src, dst = cfg["conns"][c]
        di = p2i[dst]
        alp_acc[di].append(cfg["dends"][c]["alpha"])
        bet_acc[di].append(cfg["dends"][c]["beta"])
        if src == "Excitatory" and cfg["props"][c]["kind"] == "Wave":
            gam_e.append(cfg["props"][c]["gamma"])
        tag = "stim" if src == "Stimulus" else POP_SHORT[p2i[src]]
        # Convert coupling weights from V*s to V*ms (1 s = 1000 ms) to match ms^-1 firing rates
        params[f"nu_{tag}_{POP_SHORT[di]}"] = cfg["nus"][c] * _dendrite_nu_scale(cfg["dends"][c], scale_hsyn) * 1000.0
    for i, s in enumerate(POP_SHORT):
        params[f"theta_{s}"] = cfg["pops"][i + 1]["theta"]
        params[f"sigma_{s}"] = cfg["pops"][i + 1]["sigma"]
        params[f"qmax_{s}"] = cfg["pops"][i + 1]["qmax"] * 1e-3  # ms^-1
        params[f"alpha_{s}"] = float(np.mean(alp_acc[i])) * 1e-3
        params[f"beta_{s}"] = float(np.mean(bet_acc[i])) * 1e-3
    params["gamma_e"] = float(np.mean(gam_e)) * 1e-3
    params["stim_mean"] = cfg["pops"][10]["mean"] * 1e-3
    return params


def build_eirs_bg_expr_model(cfg: Dict[str, dict], scale_hsyn: bool = False) -> ExprModel:
    """Build the 9-population EIRS-BG CBGT model (20 ODEs) via ``ExprModel.from_equations``."""
    ep = extract_effective_tvb_params(cfg, scale_hsyn=scale_hsyn)
    constants: Dict[str, float] = {}
    params: Dict[str, np.ndarray] = {}
    sweepable = ("theta_e", "theta_s", "nu_i_e", "nu_e_s", "nu_e_e", "nu_r_s", "stim_mean")
    for k, v in ep.items():
        if k in sweepable:
            params[k] = np.array([v], dtype=np.float64)
        else:
            constants[k] = v

    # Map each population target to its incoming weighted sum.
    p2i = {POP_NAMES[i]: i for i in range(9)}
    incoming: List[List[str]] = [[] for _ in range(9)]
    for c in active_connection_ids(cfg):
        src, dst = cfg["conns"][c]
        di = p2i[dst]
        if src == "Stimulus":
            incoming[di].append("nu_stim_s * (stim_mean + c0)")
        elif src == "Excitatory":
            incoming[di].append(f"nu_e_{POP_SHORT[di]} * phi_e")
        else:
            ss = POP_SHORT[p2i[src]]
            incoming[di].append(f"nu_{ss}_{POP_SHORT[di]} * q_{ss}")

    intermediates = [
        (f"q_{s}", f"qmax_{s} / (1.0 + exp(-(v_{s} - theta_{s}) / sigma_{s}))") for s in POP_SHORT
    ]
    equations: Dict[str, str] = {}
    for i, s in enumerate(POP_SHORT):
        rhs_in = " + ".join(incoming[i])
        equations[f"v_{s}"] = f"u_{s}"
        equations[f"u_{s}"] = (
            f"alpha_{s} * beta_{s} * ({rhs_in} - v_{s}) - (alpha_{s} + beta_{s}) * u_{s}"
        )
    equations["phi_e"] = "dphi_e"
    equations["dphi_e"] = "gamma_e * gamma_e * (q_e - phi_e) - 2.0 * gamma_e * dphi_e"

    state_vars = [f"v_{s}" for s in POP_SHORT] + [f"u_{s}" for s in POP_SHORT] + ["phi_e", "dphi_e"]
    cls = ExprModel.from_equations(
        "EIRSBG_Vms",
        state_vars=state_vars,
        params=params,
        intermediates=intermediates,
        equations=equations,
        constants=constants,
        coupling_terms=["c0"],
        cvar=[0],
        voi=["v_e", "v_s", "v_r", "v_p2", "v_z"],
        doc="Toker et al. (2024) 9-population EIRS-BG CBGT mean-field model (ms units).",
    )
    return cls(**params)


def _bandpass(x: np.ndarray, fs_hz: float, band: Tuple[float, float]) -> np.ndarray:
    lo, hi = band
    nyq = 0.5 * fs_hz
    hi_safe = min(hi, 0.92 * nyq)
    if lo <= 0.0 or lo >= hi_safe or x.size < 32:
        return x - np.mean(x)
    b, a = butter(3, [lo / nyq, hi_safe / nyq], btype="band")
    return filtfilt(b, a, x - np.mean(x))


def compute_zero_one_k(
    x: np.ndarray,
    fs_hz: float,
    seed: int = 42,
    n_c: int = 100,
    sigma: float = 0.5,
    prom_frac: float = 0.10,
    method: str = "eq14",
) -> float:
    """Modified Gottwald–Melbourne / Dawes–Freeland 0–1 chaos test ``K`` on 1–13 Hz activity.

    By default (``method='eq14'``), follows Toker et al. (2024) Eq. (14):
    - Discretizes the 1–13 Hz bandpass-filtered signal by retaining local maxima and minima
      with prominence > ``prom_frac`` (10%) of max amplitude.
    - Adds uniform noise ``sigma * eta_n`` (``sigma=0.5``, ``eta_n ~ U[-0.5, 0.5]``) to ``M_c(n)``.
    - Uses the median correlation across ``n_c=100`` random frequencies ``c in (pi/5, 4pi/5)``.
    """
    arr = np.asarray(x, dtype=np.float64)
    if arr.size < 30 or not np.all(np.isfinite(arr)):
        return float("nan")
    sig = _bandpass(arr, fs_hz, (1.0, 13.0))
    if not np.all(np.isfinite(sig)):
        return float("nan")
    if method == "eq14":
        amp = float(np.max(np.abs(sig)))
        if not np.isfinite(amp):
            return float("nan")
        if amp < 1e-12:
            return 0.0
        prom = prom_frac * amp
        p_max, _ = find_peaks(sig, prominence=prom)
        p_min, _ = find_peaks(-sig, prominence=prom)
        ext = np.sort(np.concatenate([p_max, p_min]))
        if ext.size < 30:
            return 0.0
        xs = sig[ext]
        sig_eff = float(sigma)
    else:
        step = max(1, int(round(fs_hz / 40.0)))
        xs = sig[::step]
        sig_eff = 0.0
    xs = (xs - xs.mean()) / (xs.std() + 1e-12)
    n = xs.size
    if n < 30:
        return float("nan")
    rng = np.random.default_rng(seed)
    cs = rng.uniform(np.pi / 5.0, 4.0 * np.pi / 5.0, size=n_c)
    t_idx = np.arange(n, dtype=np.float64)
    n_cut = max(5, n // 10)
    lags = np.arange(1, n_cut + 1, dtype=np.float64)
    eta = rng.uniform(-0.5, 0.5, size=(n_c, n_cut)) if sig_eff > 0.0 else None
    theta = np.outer(cs, t_idx)
    p = np.cumsum(xs[None, :] * np.cos(theta), axis=1)
    q = np.cumsum(xs[None, :] * np.sin(theta), axis=1)
    msd = np.empty((n_c, n_cut), dtype=np.float64)
    for j in range(1, n_cut + 1):
        dp = p[:, j:] - p[:, :-j]
        dq = q[:, j:] - q[:, :-j]
        msd[:, j - 1] = np.mean(dp * dp + dq * dq, axis=1)
    if eta is not None:
        msd += sig_eff * eta
    lc = lags - lags.mean()
    l_norm = float(np.linalg.norm(lc))
    mc = msd - msd.mean(axis=1, keepdims=True)
    m_norm = np.linalg.norm(mc, axis=1)
    valid = (m_norm > 0.0) & np.isfinite(m_norm) & (l_norm > 0.0)
    if not np.any(valid):
        return float("nan")
    rs = (mc[valid] @ lc) / (m_norm[valid] * l_norm)
    rs = rs[np.isfinite(rs)]
    return float(np.median(rs)) if rs.size else float("nan")


def compute_rosenstein_lle(
    x: np.ndarray, fs_hz: float, emb_dim: int = 5, lag_ms: float = 25.0, max_step: int = 40
) -> float:
    """Finite-time Rosenstein largest Lyapunov exponent estimate (s⁻¹) on 1–13 Hz activity."""
    sig = _bandpass(np.asarray(x, dtype=np.float64), fs_hz, (1.0, 13.0))
    step = max(1, int(round(fs_hz / 80.0)))
    xs = sig[::step]
    fs_d = fs_hz / step
    xs = (xs - xs.mean()) / (xs.std() + 1e-12)
    tau = max(1, int(round(lag_ms * 1e-3 * fs_d)))
    n_vec = xs.size - (emb_dim - 1) * tau - max_step
    if n_vec < 60:
        return float("nan")
    # Build delay-embedded phase space (cap length for fast deterministic execution)
    stride = max(1, n_vec // 400)
    idx_base = np.arange(0, n_vec, stride)
    mat = np.column_stack([xs[idx_base + k * tau] for k in range(emb_dim)])
    tree = cKDTree(mat)
    # Exclude temporally close neighbors (Theiler window ~ 0.25 s)
    theiler = max(2, int(round(0.25 * fs_d / stride)))
    k_q = min(mat.shape[0], 2 * theiler + 4)
    _, nn_idx = tree.query(mat, k=k_q)
    i_grid = np.arange(mat.shape[0])[:, None]
    far_mask = np.abs(nn_idx - i_grid) > theiler
    has_far = np.any(far_mask, axis=1)
    if not np.any(has_far):
        return float("nan")
    sel_i = np.flatnonzero(has_far)
    first_pos = np.argmax(far_mask[sel_i], axis=1)
    sel_j = nn_idx[sel_i, first_pos]
    ti = idx_base[sel_i]
    tj = idx_base[sel_j]
    s_arr = np.arange(1, max_step, dtype=np.intp)
    k_arr = np.arange(emb_dim, dtype=np.intp) * tau
    a_idx = ti[:, None, None] + s_arr[None, :, None] + k_arr[None, None, :]
    b_idx = tj[:, None, None] + s_arr[None, :, None] + k_arr[None, None, :]
    dist = np.linalg.norm(xs[a_idx] - xs[b_idx], axis=-1)
    valid_d = dist > 1e-10
    log_d = np.where(valid_d, np.log(np.where(valid_d, dist, 1.0)), 0.0)
    divs_s = np.sum(log_d, axis=0)
    counts_s = np.sum(valid_d, axis=0).astype(np.float64)
    valid = counts_s > 10
    if valid.sum() < 6:
        return float("nan")
    t_ax = s_arr[valid].astype(np.float64) / fs_d
    y_ax = divs_s[valid] / counts_s[valid]
    fit_n = min(12, t_ax.size)
    slope = np.polyfit(t_ax[:fit_n], y_ax[:fit_n], 1)[0]
    return float(slope)


def compute_symbolic_te(
    src_ts: np.ndarray,
    dst_ts: np.ndarray,
    fs_hz: float,
    lag_ms: float = 20.0,
    order: int = 3,
    tau_s: int = 3,
    n_surr: int = 20,
    seed: int = 42,
) -> float:
    """Surrogate-corrected symbolic (ordinal-pattern) CFC transfer entropy (bits).

    Computes ``TE(src 1–13 Hz phase → dst 52–104 Hz gamma amplitude)`` minus mean
    circular-shift surrogate TE to reduce finite-sample and harmonic bias.
    """
    src_arr = np.asarray(src_ts, dtype=np.float64)
    dst_arr = np.asarray(dst_ts, dtype=np.float64)
    if (
        src_arr.size == 0
        or dst_arr.size == 0
        or not np.all(np.isfinite(src_arr))
        or not np.all(np.isfinite(dst_arr))
    ):
        return float("nan")
    s_filt = _bandpass(src_arr, fs_hz, (1.0, 13.0))
    d_filt = _bandpass(dst_arr, fs_hz, (52.0, 104.0))
    if not np.all(np.isfinite(s_filt)) or not np.all(np.isfinite(d_filt)):
        return float("nan")
    s = np.cos(np.angle(hilbert(s_filt)))
    d = np.abs(hilbert(d_filt))
    if not np.all(np.isfinite(s)) or not np.all(np.isfinite(d)):
        return float("nan")
    step = max(1, int(round(fs_hz / 100.0)))
    s = s[::step]
    d = d[::step]
    lag = max(1, int(round(lag_ms * 1e-3 * (fs_hz / step))))

    def _encode(arr: np.ndarray) -> np.ndarray:
        n_enc = arr.size - (order - 1) * tau_s
        idx = np.arange(n_enc)[:, None] + np.arange(order)[None, :] * tau_s
        w = arr[idx]
        # Base-2 pairwise order signature (6 unique permutations for order=3)
        return (
            (w[:, 0] > w[:, 1]).astype(np.int32) * 4
            + (w[:, 0] > w[:, 2]).astype(np.int32) * 2
            + (w[:, 1] > w[:, 2]).astype(np.int32)
        )

    if s.size <= lag + order * tau_s + 40:
        return float("nan")
    sx = _encode(s)
    dy = _encode(d)
    n = min(sx.size, dy.size) - lag
    if n < 50:
        return float("nan")
    x_past = sx[:n]
    y_past = dy[:n]
    y_next = dy[lag : lag + n]

    def _h_cond(a: np.ndarray, b: np.ndarray) -> float:
        k = int(b.max()) + 1
        ja = a * k + b
        pa = np.bincount(b, minlength=k) / n
        pab = np.bincount(ja) / n
        nz = pab > 0
        b_idx = np.arange(pab.size) % k
        return float(np.sum(pab[nz] * np.log2(pa[b_idx[nz]] / pab[nz])))

    h_y_yp = _h_cond(y_next, y_past)
    te_raw = h_y_yp - _h_cond(y_next, y_past * 8 + x_past)
    if n_surr <= 0:
        return float(te_raw)
    rng = np.random.default_rng(seed)
    shifts = rng.integers(max(10, n // 10), max(11, n - n // 10), size=n_surr)
    nulls = [h_y_yp - _h_cond(y_next, y_past * 8 + np.roll(x_past, int(sh))) for sh in shifts]
    return float(te_raw - np.mean(nulls))


def _binned_mutual_info(a: np.ndarray, b: np.ndarray, bins: int = 8) -> float:
    hist, _, _ = np.histogram2d(a, b, bins=bins)
    total = hist.sum()
    if total <= 0:
        return 0.0
    p_xy = hist / total
    p_x = p_xy.sum(axis=1, keepdims=True)
    p_y = p_xy.sum(axis=0, keepdims=True)
    mask = p_xy > 0
    denom = (p_x @ p_y)[mask]
    return float(np.sum(p_xy[mask] * np.log(p_xy[mask] / denom)))


def compute_cfc_transfer(
    src_ts: np.ndarray,
    dst_ts: np.ndarray,
    fs_hz: float,
    lag_ms: float = 20.0,
    n_surr: int = 30,
    bins: int = 4,
    seed: int = 42,
) -> float:
    """Surrogate-corrected lagged cross-frequency PAC MI (1–13 Hz phase -> 52–104 Hz gamma amp).

    Uses ``bins=4`` and subtracts the mean circular-shift surrogate MI so finite-sample
    positive bias does not swamp genuine thalamocortical/corticothalamic transfer.
    """
    s_low = np.angle(hilbert(_bandpass(src_ts, fs_hz, (1.0, 13.0))))
    d_gam = np.abs(hilbert(_bandpass(dst_ts, fs_hz, (52.0, 104.0))))
    lag = max(1, int(round(lag_ms * 1e-3 * fs_hz)))
    if s_low.size <= lag + 32:
        return 0.0
    a = s_low[:-lag]
    b = d_gam[lag:]
    mi_obs = _binned_mutual_info(a, b, bins=bins)
    if n_surr <= 0:
        return mi_obs
    rng = np.random.default_rng(seed)
    shifts = rng.integers(max(10, a.size // 10), max(11, a.size - a.size // 10), size=n_surr)
    mi_null = np.mean([_binned_mutual_info(a, np.roll(b, int(sh)), bins=bins) for sh in shifts])
    return float(mi_obs - mi_null)


def evaluate_state_metrics(
    v_e: np.ndarray, v_s: np.ndarray, fs_hz: float, seed: int = 42
) -> Dict[str, float]:
    """Compute Eq. (14) K-statistic, Rosenstein LLE, symbolic TE, PAC MI, spectral entropy, peak freq."""
    f, psd = spectral.compute_welch_psd(v_e - np.mean(v_e), fs_hz, nperseg=min(1024, v_e.size))
    return {
        "k_stat": compute_zero_one_k(v_e, fs_hz, seed=seed, n_c=100, sigma=0.5, method="eq14"),
        "lle": compute_rosenstein_lle(v_e, fs_hz),
        "t2c_te": compute_symbolic_te(v_s, v_e, fs_hz, seed=seed),
        "c2t_te": compute_symbolic_te(v_e, v_s, fs_hz, seed=seed + 17),
        "t2c_cfc": compute_cfc_transfer(v_s, v_e, fs_hz, seed=seed),
        "c2t_cfc": compute_cfc_transfer(v_e, v_s, fs_hz, seed=seed + 17),
        "spec_ent": float(complexity.compute_spectral_entropy(v_e - np.mean(v_e), axis=0)),
        "peak_hz": float(spectral.compute_peak_frequency(f, psd, band=(1.0, 30.0))),
    }


def sweep_state_transition(
    cfg_start: Dict[str, dict],
    cfg_end: Dict[str, dict],
    fracs: np.ndarray,
    *,
    t_end_s: float = 20.0,
    dt_s: float = 0.0005,
    seed: int = 42,
    interp_mode: str = "geometric",
    use_abs_lfp: bool = True,
    noise_scale: float = 1.0,
) -> Dict[str, np.ndarray]:
    """Run delayed EIRS-BG Eq. (8) interpolation sweep over wake → anesthesia/seizure transitions."""
    n = len(fracs)
    keys = ("k_stat", "lle", "t2c_te", "c2t_te", "t2c_cfc", "c2t_cfc", "spec_ent", "peak_hz", "ve_std")
    out = {k: np.zeros(n, dtype=np.float64) for k in keys}
    for i, fr in enumerate(fracs):
        cfg = interpolate_eirs_cfg(cfg_start, cfg_end, float(fr), mode=interp_mode)
        sim1 = simulate_exact_eirs_delayed(
            cfg, t_end_s=t_end_s, dt_s=dt_s, seed=seed + i, noise_scale=noise_scale
        )
        fs = float(sim1["fs_hz"][0])
        keep = sim1["t_s"] >= 1.5
        arr = sim1["lfp_pop"] if use_abs_lfp else sim1["v_pop"]
        ve1, vs1 = arr[keep, 0], arr[keep, 3]
        m = evaluate_state_metrics(ve1, vs1, fs, seed=seed + i)
        for k in ("k_stat", "lle", "t2c_te", "c2t_te", "t2c_cfc", "c2t_cfc", "spec_ent", "peak_hz"):
            out[k][i] = m[k]
        out["ve_std"][i] = float(np.std(ve1))
    out["frac"] = np.asarray(fracs, dtype=np.float64)
    return out


def plot_state_waveforms_and_psd(
    state_sims: Dict[str, Dict[str, np.ndarray]],
) -> plt.Figure:
    """Plot cortical ``V_e`` waveforms and Welch PSDs across wake, anesthesia, and seizure."""
    fig, axes = plt.subplots(2, 3, figsize=(13, 5.5), constrained_layout=True)
    colors = {"wake": "#16a34a", "anesthesia": "#dc2626", "seizure": "#2563eb"}
    for idx, name in enumerate(("wake", "anesthesia", "seizure")):
        sim = state_sims[name]
        fs = float(sim["fs_hz"][0])
        t = sim["t_s"]
        ve = sim["v_pop"][:, 0]
        win = (t >= 3.0) & (t <= 6.0)
        axes[0, idx].plot(t[win], ve[win], color=colors[name], lw=0.9)
        axes[0, idx].set_title(f"{name.capitalize()} — Cortical $V_e$")
        axes[0, idx].set_xlabel("Time (s)")
        axes[0, idx].set_ylabel("$V_e$ (V)")
        axes[0, idx].grid(alpha=0.25)

        keep = t >= 1.5
        f, psd = spectral.compute_welch_psd(ve[keep] - ve[keep].mean(), fs, nperseg=1024)
        axes[1, idx].semilogy(f, psd + 1e-18, color=colors[name], lw=1.2)
        axes[1, idx].set_xlim(0.5, 110.0)
        axes[1, idx].set_xlabel("Frequency (Hz)")
        axes[1, idx].set_ylabel("PSD ($V^2$/Hz)")
        axes[1, idx].set_title(f"{name.capitalize()} PSD")
        axes[1, idx].grid(alpha=0.25)
    fig.suptitle("Toker et al. (2024) — 9-Population EIRS-BG Dynamics Across Brain States", fontsize=12)
    return fig


def plot_criticality_vs_cfc(
    sw_anes: Dict[str, np.ndarray],
    sw_seiz: Dict[str, np.ndarray],
    fig8_ref: Dict[str, np.ndarray],
    sw_anes_low: Dict[str, np.ndarray] | None = None,
    sw_seiz_low: Dict[str, np.ndarray] | None = None,
) -> plt.Figure:
    """Compare simulated wake→anesthesia/seizure CFC vs. Eq. (14) K & LLE against Fig. 8 data."""
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 7.6), constrained_layout=True)

    # Row 0: Our simulated EIRS-BG sweeps (Eq. 8 geom. interp., sum(|V_dend|), Eq. 14 K, symbolic TE, LLE)
    a_use = sw_anes_low if sw_anes_low is not None else sw_anes
    s_use = sw_seiz_low if sw_seiz_low is not None else sw_seiz
    n_tag = "0.3× σ" if sw_anes_low is not None else "1.0× σ"

    axes[0, 0].scatter(a_use["k_stat"], a_use["t2c_te"], c="#dc2626", s=55, alpha=0.85, label=f"Anesthesia ({n_tag})")
    axes[0, 0].scatter(s_use["k_stat"], s_use["t2c_te"], c="#2563eb", marker="^", s=55, alpha=0.85, label=f"Seizure ({n_tag})")
    axes[0, 0].scatter(a_use["k_stat"][0], a_use["t2c_te"][0], c="#16a34a", marker="*", s=165, zorder=5, label="Wake")
    axes[0, 0].axvline(0.5, color="#16a34a", ls=":", lw=0.9, alpha=0.6)
    axes[0, 0].axhline(0.0, color="#64748b", ls="--", lw=0.8)
    axes[0, 0].set_title(f"Sim (Eq. 14 K, {n_tag}): T→C Symbolic TE\n(sum(|V_dend|), 1–13→52–104 Hz)", fontsize=9.2)
    axes[0, 0].set_xlabel("Eq. (14) 0–1 Chaos K (extrema + σ=0.5)")
    axes[0, 0].set_ylabel("Δ Symbolic TE (bits)")
    axes[0, 0].legend(fontsize=7.6)
    axes[0, 0].grid(alpha=0.25)

    axes[0, 1].scatter(a_use["k_stat"], a_use["c2t_te"], c="#dc2626", s=55, alpha=0.85)
    axes[0, 1].scatter(s_use["k_stat"], s_use["c2t_te"], c="#2563eb", marker="^", s=55, alpha=0.85)
    axes[0, 1].scatter(a_use["k_stat"][0], a_use["c2t_te"][0], c="#16a34a", marker="*", s=165, zorder=5)
    axes[0, 1].axvline(0.5, color="#16a34a", ls=":", lw=0.9, alpha=0.6)
    axes[0, 1].axhline(0.0, color="#64748b", ls="--", lw=0.8)
    axes[0, 1].set_title(f"Sim (Eq. 14 K, {n_tag}): C→T Symbolic TE\n(sum(|V_dend|), 1–13→52–104 Hz)", fontsize=9.2)
    axes[0, 1].set_xlabel("Eq. (14) 0–1 Chaos K (extrema + σ=0.5)")
    axes[0, 1].set_ylabel("Δ Symbolic TE (bits)")
    axes[0, 1].grid(alpha=0.25)

    axes[0, 2].scatter(a_use["lle"], a_use["t2c_te"], c="#dc2626", s=55, alpha=0.85, label="Anesthesia")
    axes[0, 2].scatter(s_use["lle"], s_use["t2c_te"], c="#2563eb", marker="^", s=55, alpha=0.85, label="Seizure")
    axes[0, 2].scatter(a_use["lle"][0], a_use["t2c_te"][0], c="#16a34a", marker="*", s=165, zorder=5, label="Wake")
    axes[0, 2].axvline(0.0, color="#334155", ls=":", lw=0.9)
    axes[0, 2].axhline(0.0, color="#64748b", ls="--", lw=0.8)
    axes[0, 2].set_title(f"Sim (Rosenstein LLE, {n_tag}): T→C TE\n(full-noise K shown in stdout)", fontsize=9.2)
    axes[0, 2].set_xlabel("Est. Largest Lyapunov Exp. (s⁻¹)")
    axes[0, 2].set_ylabel("Δ Symbolic TE (bits)")
    axes[0, 2].grid(alpha=0.25)

    # Row 1: Published figure_8_data.mat reference (nftsim; normalized transfer entropy & LLE)
    axes[1, 0].scatter(fig8_ref["simulated_anesthesia_k"], fig8_ref["simulated_anesthesia_thal_to_cort"], c="#dc2626", s=40, alpha=0.75, label="Anesthesia")
    axes[1, 0].scatter(fig8_ref["simulated_seizure_k"], fig8_ref["simulated_seizure_thal_to_cort"], c="#2563eb", marker="^", s=40, alpha=0.75, label="Seizure")
    axes[1, 0].scatter(fig8_ref["simulated_anesthesia_k"][0], fig8_ref["simulated_anesthesia_thal_to_cort"][0], c="#16a34a", marker="*", s=165, zorder=5, label="Wake")
    axes[1, 0].axvline(0.5, color="#16a34a", ls=":", lw=0.9, alpha=0.6)
    axes[1, 0].set_title("Published Fig. 8 Ref. (nftsim): T→C TE\n(signed/normalized scale)", fontsize=9.2)
    axes[1, 0].set_xlabel("Ref. K-statistic (nftsim)")
    axes[1, 0].set_ylabel("Ref. normalized TE (signed)")
    axes[1, 0].legend(fontsize=7.6)
    axes[1, 0].grid(alpha=0.25)

    axes[1, 1].scatter(fig8_ref["simulated_anesthesia_k"], fig8_ref["simulated_anesthesia_cort_to_thal"], c="#dc2626", s=40, alpha=0.75)
    axes[1, 1].scatter(fig8_ref["simulated_seizure_k"], fig8_ref["simulated_seizure_cort_to_thal"], c="#2563eb", marker="^", s=40, alpha=0.75)
    axes[1, 1].scatter(fig8_ref["simulated_anesthesia_k"][0], fig8_ref["simulated_anesthesia_cort_to_thal"][0], c="#16a34a", marker="*", s=165, zorder=5)
    axes[1, 1].axvline(0.5, color="#16a34a", ls=":", lw=0.9, alpha=0.6)
    axes[1, 1].set_title("Published Fig. 8 Ref. (nftsim): C→T TE\n(signed/normalized scale)", fontsize=9.2)
    axes[1, 1].set_xlabel("Ref. K-statistic (nftsim)")
    axes[1, 1].set_ylabel("Ref. normalized TE (signed)")
    axes[1, 1].grid(alpha=0.25)

    axes[1, 2].scatter(fig8_ref["simulated_anesthesia_lyap"], fig8_ref["simulated_anesthesia_thal_to_cort"], c="#dc2626", s=40, alpha=0.75)
    axes[1, 2].scatter(fig8_ref["simulated_seizure_lyap"], fig8_ref["simulated_seizure_thal_to_cort"], c="#2563eb", marker="^", s=40, alpha=0.75)
    axes[1, 2].scatter(fig8_ref["simulated_anesthesia_lyap"][0], fig8_ref["simulated_anesthesia_thal_to_cort"][0], c="#16a34a", marker="*", s=165, zorder=5)
    axes[1, 2].axvline(0.0, color="#334155", ls=":", lw=0.9)
    axes[1, 2].set_title("Published Fig. 8 Ref. (nftsim): LLE vs T→C TE\n(signed/normalized scale)", fontsize=9.2)
    axes[1, 2].set_xlabel("Ref. Largest Lyapunov Exp.")
    axes[1, 2].set_ylabel("Ref. normalized TE (signed)")
    axes[1, 2].grid(alpha=0.25)

    fig.suptitle("Toker et al. (2024) — Edge-of-Chaos Criticality (Eq. 14 K & LLE) vs. CFC Transfer", fontsize=11.5)
    return fig

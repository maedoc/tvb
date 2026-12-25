# -*- coding: utf-8 -*-
#
# TheVirtualBrain-Scientific Package. This package holds all simulators, and
# analysers necessary to run brain-simulations.
#
# (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
# GPL-3.0-or-later
#
"""Helpers for reproducing Overwiening et al. (2024), PLOS Comput. Biol. 20(12):e1012262.

Paper: *A multi-scale study of thalamic state-dependent responsiveness.*
DOI: ``10.1371/journal.pcbi.1012262`` (CC-BY 4.0).
Upstream repo: ``https://github.com/joverwiening/thalamic-mean-field`` (no repo LICENSE file;
only the two 208-byte fitted polynomial coefficient arrays ``NEW6params_{TC,RE}.npy`` are loaded,
and the conductance-based mean-field equations are implemented cleanly from the published paper).
"""

from __future__ import annotations

import warnings
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import welch
from tvb.simulator import models

from .data_utils import cache_dir, ensure_file

RAW_BASE = "https://raw.githubusercontent.com/joverwiening/thalamic-mean-field/main"

# Published SI parameter sets (Overwiening et al. 2024, Table 1 / upstream cell_library.py).
# Stored in convenient TVB-aligned units: nS, mV, pF, ms, pA, Hz.
# Discrepancy disclosures vs. published PLOS Comput. Biol. manuscript:
#   - sleep_control TC: published Table 1 (pcbi.1012262.t001) & PDF both list b = 200 pA,
#     whereas upstream cell_library.py:76 (used here) sets b = 20 pA (10x lower; b=200 pA
#     drops baseline TC rate from 5.21 Hz to 2.27 Hz and pre-pulse std from 0.55 to 0.10 Hz).
#   - sleep_spindle: parameters come from upstream cell_library.py:149-185
#     (thalamus_oscillations), NOT Table 1.
#   - Adaptation ODE: paper Eqs. (2) & (7) omit /tau_w, while MF_script.py:80 (used here) divides by tau_w.
THALAMIC_STATES: Dict[str, Dict[str, Dict[str, float]]] = {
    "awake_ACh": {
        "TC": {
            "N_exc": 800.0, "N_inh": 25.0, "Q_e": 1.0, "Q_i": 6.0,
            "C_m": 160.0, "E_l": -65.0, "G_l": 10.0, "tau_w": 200.0,
            "a_w": 0.0, "b_w": 10.0, "tau_e": 5.0, "tau_i": 5.0,
            "E_e": 0.0, "E_i": -80.0, "T_mf": 5.0,
        },
        "RE": {
            "N_exc": 400.0, "N_inh": 150.0, "Q_e": 4.0, "Q_i": 1.0,
            "C_m": 200.0, "E_l": -75.0, "G_l": 10.0, "tau_w": 200.0,
            "a_w": 8.0, "b_w": 10.0, "tau_e": 5.0, "tau_i": 5.0,
            "E_e": 0.0, "E_i": -80.0, "T_mf": 5.0,
        },
    },
    "sleep_control": {
        "TC": {
            "N_exc": 800.0, "N_inh": 25.0, "Q_e": 1.0, "Q_i": 6.0,
            "C_m": 160.0, "E_l": -70.0, "G_l": 9.5, "tau_w": 270.0,
            "a_w": 24.0, "b_w": 20.0, "tau_e": 5.0, "tau_i": 5.0,
            "E_e": 0.0, "E_i": -80.0, "T_mf": 5.0,
        },
        "RE": {
            "N_exc": 400.0, "N_inh": 150.0, "Q_e": 4.0, "Q_i": 1.0,
            "C_m": 200.0, "E_l": -85.0, "G_l": 13.0, "tau_w": 230.0,
            "a_w": 28.0, "b_w": 20.0, "tau_e": 5.0, "tau_i": 5.0,
            "E_e": 0.0, "E_i": -80.0, "T_mf": 5.0,
        },
    },
    "sleep_spindle": {
        "TC": {
            "N_exc": 800.0, "N_inh": 25.0, "Q_e": 1.0, "Q_i": 6.0,
            "C_m": 160.0, "E_l": -50.0, "G_l": 10.0, "tau_w": 200.0,
            "a_w": 14.0, "b_w": 20.0, "tau_e": 5.0, "tau_i": 5.0,
            "E_e": 0.0, "E_i": -80.0, "T_mf": 5.0,
        },
        "RE": {
            "N_exc": 400.0, "N_inh": 150.0, "Q_e": 4.0, "Q_i": 1.0,
            "C_m": 200.0, "E_l": -75.0, "G_l": 10.0, "tau_w": 100.0,
            "a_w": 30.0, "b_w": 10.0, "tau_e": 5.0, "tau_i": 5.0,
            "E_e": 0.0, "E_i": -80.0, "T_mf": 5.0,
        },
    },
}


def load_thalamic_tf_coeffs() -> Dict[str, object]:
    """Download/cache ``NEW6params_TC.npy`` and ``NEW6params_RE.npy`` (volts -> mV)."""
    try:
        odir = cache_dir("overwiening2024")
        p_tc = np.load(ensure_file(f"{RAW_BASE}/NEW6params_TC.npy", odir / "NEW6params_TC.npy")).astype(np.float64)
        p_re = np.load(ensure_file(f"{RAW_BASE}/NEW6params_RE.npy", odir / "NEW6params_RE.npy")).astype(np.float64)
        source = "github:joverwiening/thalamic-mean-field"
    except Exception as exc:  # pragma: no cover - network fallback
        warnings.warn(f"Falling back to embedded thalamic TF coefficients: {exc}", RuntimeWarning)
        p_tc = np.array([-0.0473077, 0.00168071, 0.00097111, -0.00346337, 0.000475,
                         -0.00167624, -0.00645524, 0.00343409, -0.00114066, 0.00018571], dtype=np.float64)
        p_re = np.array([-0.04076713, -0.00198155, -0.00311646, 0.00357268, 0.00139368,
                         -0.00037952, -0.00032766, 0.00015772, 0.00026042, -0.00053141], dtype=np.float64)
        source = "embedded_fallback"
    return {"source": source, "P_TC": p_tc * 1e3, "P_RE": p_re * 1e3}  # Volts -> mV


def build_thalamic_pop_model(
    name: str,
    pop_params: Dict[str, float],
    tf_coeffs_mv: np.ndarray,
    nu_ext_hz: float = 4.0,
    stim_amp_hz: float = 0.0,
    t_stim_start_ms: float = 800.0,
    t_stim_end_ms: float = 950.0,
    c_exc_scale: float = 0.0625,
    c_inh_scale: float = 1.0,
):
    """Build conductance-based adaptive TC/RE population via ``ExprModel.from_equations``.

    Units: time in ``ms``, rates ``nu`` in ``Hz``, conductances in ``nS``,
    capacitance in ``pF``, voltages in ``mV``, adaptation current ``w`` in ``pA``.
    Conversion check: ``muG_e [nS] = Q_e [nS] * tau_e [ms] * (f_e [Hz] * 1e-3 [1/ms])``.
    """
    params: Dict[str, float] = {k: float(v) for k, v in pop_params.items()}
    for i in range(10):
        params[f"P{i}"] = float(tf_coeffs_mv[i])
    params.update(
        {
            "nu_ext": float(nu_ext_hz),
            "stim_amp": float(stim_amp_hz),
            "t_s0": float(t_stim_start_ms),
            "t_s1": float(t_stim_end_ms),
            "c_exc_scale": float(c_exc_scale),
            "c_inh_scale": float(c_inh_scale),
        }
    )
    # Smooth logistic pulse gate avoids discontinuity inside C++ ExprVm (valid for t <= 10,000 ms)
    intermediates = [
        ("pulse", "0.5 * (tanh((tau_ms - t_s0) * 0.5) - tanh((tau_ms - t_s1) * 0.5))"),
        ("f_exc", "max(nu_ext + stim_amp * pulse + c_exc_scale * c_exc, 1e-6) * N_exc * 0.001"),
        ("f_inh", "max(c_inh_scale * c_inh, 1e-6) * N_inh * 0.001"),
        ("muGe", "Q_e * tau_e * f_exc"),
        ("muGi", "Q_i * tau_i * f_inh"),
        ("muG", "G_l + muGe + muGi"),
        ("muV", "(muGe * E_e + muGi * E_i + G_l * E_l - w) / muG"),
        ("tau_m", "C_m / muG"),
        ("Ue", "(Q_e / muG) * (E_e - muV)"),
        ("Ui", "(Q_i / muG) * (E_i - muV)"),
        ("sV_sq", "f_exc * (Ue * tau_e) * (Ue * tau_e) / (2.0 * (tau_e + tau_m)) + f_inh * (Ui * tau_i) * (Ui * tau_i) / (2.0 * (tau_i + tau_m))"),
        ("sV", "sqrt(max(sV_sq, 1e-9))"),
        ("tv_num", "f_exc * (Ue * tau_e) * (Ue * tau_e) + f_inh * (Ui * tau_i) * (Ui * tau_i)"),
        ("tv_den", "f_exc * (Ue * tau_e) * (Ue * tau_e) / (tau_e + tau_m) + f_inh * (Ui * tau_i) * (Ui * tau_i) / (tau_i + tau_m)"),
        ("Tv", "max(tv_num / max(tv_den, 1e-18), 0.1)"),
        ("TvN", "Tv * G_l / C_m"),
        ("v1", "(muV + 60.0) * 0.1"),
        ("v2", "(sV - 4.0) / 6.0"),
        ("v3", "TvN - 0.5"),
        ("vth", "P0 + P1*v1 + P2*v2 + P3*v3 + P4*v1*v1 + P5*v1*v2 + P6*v1*v3 + P7*v2*v2 + P8*v2*v3 + P9*v3*v3"),
        ("nu_tf", "1000.0 / (2.0 * Tv) * erfc((vth - muV) / (1.4142135623730951 * sV))"),
        ("nu_clamped", "min(max(nu_tf, 0.0), 200.0)"),
    ]
    cls = models.ExprModel.from_equations(
        name=name,
        state_vars=("nu", "w", "tau_ms"),
        params=params,
        intermediates=intermediates,
        equations={
            "nu": "(nu_clamped - nu) / T_mf",
            "w": "(-w + a_w * (muV - E_l)) / tau_w + b_w * nu * 0.001",
            "tau_ms": "1.0",
        },
        coupling_terms=("c_exc", "c_inh"),
        # Slot 0 ("nu") receives excitatory coupling c_exc; slot 1 ("w") receives inhibitory coupling c_inh
        cvar=[0, 1],
        ranges={"nu": (0.0, 200.0), "w": (-500.0, 1500.0), "tau_ms": (0.0, 10000.0)},
        boundaries={"nu": (1e-6, 200.0), "w": (-1000.0, 3000.0)},
        voi=("nu", "w", "tau_ms"),
        auto_hash_name=True,
        default_compensated_f32=False,
        doc="Overwiening et al. (2024) conductance-based adaptive thalamic mean-field population.",
    )
    return cls()


def build_thalamic_it_gate_model(
    name: str,
    pop_params: Dict[str, float],
    tf_coeffs_mv: np.ndarray,
    *,
    g_t_ns: float = 2.0,
    tau_h_ms: float = 60.0,
    v_h_mv: float = -70.0,
    k_h_mv: float = 6.0,
    v_m_mv: float = -57.0,
    k_m_mv: float = 6.2,
    e_ca_mv: float = 120.0,
    nu_ext_hz: float = 0.0,
    c_exc_scale: float = 0.0625,
    c_inh_scale: float = 1.0,
):
    """Diagnostic 1st-order MF augmented with a phenomenological ``I_T`` slow-inactivation gate ``h_T``.

    Used solely to test whether adding a mean-level T-type calcium current shifts the
    spontaneous ``sleep_spindle`` oscillation from theta (~5.9 Hz) into 10–15 Hz spindles
    without 2nd-order covariance moments or AdEx bursting TF recalibration.
    """
    params: Dict[str, float] = {k: float(v) for k, v in pop_params.items()}
    for i in range(10):
        params[f"P{i}"] = float(tf_coeffs_mv[i])
    params.update(
        {
            "nu_ext": float(nu_ext_hz),
            "c_exc_scale": float(c_exc_scale),
            "c_inh_scale": float(c_inh_scale),
            "g_T": float(g_t_ns),
            "E_Ca": float(e_ca_mv),
            "v_h": float(v_h_mv),
            "k_h": float(k_h_mv),
            "tau_h": float(tau_h_ms),
            "v_m": float(v_m_mv),
            "k_m": float(k_m_mv),
        }
    )
    intermediates = [
        ("f_exc", "max(nu_ext + c_exc_scale * c_exc, 1e-6) * N_exc * 0.001"),
        ("f_inh", "max(c_inh_scale * c_inh, 1e-6) * N_inh * 0.001"),
        ("muGe", "Q_e * tau_e * f_exc"),
        ("muGi", "Q_i * tau_i * f_inh"),
        ("muG", "G_l + muGe + muGi"),
        ("muV_base", "(muGe * E_e + muGi * E_i + G_l * E_l - w) / muG"),
        ("m_inf", "1.0 / (1.0 + exp(-(muV_base - v_m) / k_m))"),
        ("h_inf", "1.0 / (1.0 + exp((muV_base - v_h) / k_h))"),
        ("I_T", "g_T * m_inf * m_inf * h_T * (E_Ca - muV_base)"),
        ("muV", "(muGe * E_e + muGi * E_i + G_l * E_l - w + I_T) / muG"),
        ("tau_m", "C_m / muG"),
        ("Ue", "(Q_e / muG) * (E_e - muV)"),
        ("Ui", "(Q_i / muG) * (E_i - muV)"),
        ("sV_sq", "f_exc * (Ue * tau_e) * (Ue * tau_e) / (2.0 * (tau_e + tau_m)) + f_inh * (Ui * tau_i) * (Ui * tau_i) / (2.0 * (tau_i + tau_m))"),
        ("sV", "sqrt(max(sV_sq, 1e-9))"),
        ("tv_num", "f_exc * (Ue * tau_e) * (Ue * tau_e) + f_inh * (Ui * tau_i) * (Ui * tau_i)"),
        ("tv_den", "f_exc * (Ue * tau_e) * (Ue * tau_e) / (tau_e + tau_m) + f_inh * (Ui * tau_i) * (Ui * tau_i) / (tau_i + tau_m)"),
        ("Tv", "max(tv_num / max(tv_den, 1e-18), 0.1)"),
        ("TvN", "Tv * G_l / C_m"),
        ("v1", "(muV + 60.0) * 0.1"),
        ("v2", "(sV - 4.0) / 6.0"),
        ("v3", "TvN - 0.5"),
        ("vth", "P0 + P1*v1 + P2*v2 + P3*v3 + P4*v1*v1 + P5*v1*v2 + P6*v1*v3 + P7*v2*v2 + P8*v2*v3 + P9*v3*v3"),
        ("nu_tf", "1000.0 / (2.0 * Tv) * erfc((vth - muV) / (1.4142135623730951 * sV))"),
        ("nu_clamped", "min(max(nu_tf, 0.0), 200.0)"),
    ]
    cls = models.ExprModel.from_equations(
        name=name,
        state_vars=("nu", "w", "h_T"),
        params=params,
        intermediates=intermediates,
        equations={
            "nu": "(nu_clamped - nu) / T_mf",
            "w": "(-w + a_w * (muV - E_l)) / tau_w + b_w * nu * 0.001",
            "h_T": "(h_inf - h_T) / tau_h",
        },
        coupling_terms=("c_exc", "c_inh"),
        cvar=[0, 1],
        ranges={"nu": (0.0, 200.0), "w": (-500.0, 1500.0), "h_T": (0.0, 1.0)},
        boundaries={"nu": (1e-6, 200.0), "w": (-1000.0, 3000.0), "h_T": (0.0, 1.0)},
        voi=("nu", "w", "h_T"),
        auto_hash_name=True,
        default_compensated_f32=False,
        doc="Diagnostic Overwiening (2024) 1st-order MF with phenomenological I_T burst gate.",
    )
    return cls()


def compute_psd_peak(trace: np.ndarray, fs_hz: float) -> Tuple[np.ndarray, np.ndarray, float]:
    """Compute Welch PSD of mean-centered firing rate and return peak frequency (Hz)."""
    x = trace - np.mean(trace)
    nperseg = min(len(x), 1024)
    freqs, psd = welch(x, fs=fs_hz, nperseg=nperseg)
    mask = freqs >= 1.0
    pk_f = float(freqs[mask][np.argmax(psd[mask])]) if np.any(mask) else 0.0
    return freqs, psd, pk_f


def plot_state_comparison(
    runs: Dict[str, Dict[str, np.ndarray]],
    stim_window_ms: Tuple[float, float],
    sleep_b200: Dict[str, np.ndarray] | None = None,
) -> plt.Figure:
    """Plot TC/RE firing rates, adaptation currents, and Table 1 b=200 pA comparison across 3 states."""
    fig, axes = plt.subplots(2, 3, figsize=(14.2, 7.3))
    titles = [
        ("awake_ACh", "Awake (ACh): Tonic Relay (+Pulse)"),
        ("sleep_control", "Sleep (Control): b=20 vs. Table 1 b=200 pA"),
        ("sleep_spindle", "Sleep-Like Theta (~5.9 Hz) Oscillation"),
    ]
    for col, (key, title) in enumerate(titles):
        r = runs[key]
        t_s = r["t_ms"] * 1e-3
        lbl_pulse = "Hyperpol. step" if key == "sleep_control" else "Sensory pulse"
        axes[0, col].axvspan(stim_window_ms[0] * 1e-3, stim_window_ms[1] * 1e-3, color="gold", alpha=0.28, label=lbl_pulse)
        axes[0, col].plot(t_s, r["nu_tc"], lw=1.6, color="royalblue", label="TC ν (b=20)" if key == "sleep_control" else "TC ν (Hz)")
        axes[0, col].plot(t_s, r["nu_re"], lw=1.4, color="crimson", alpha=0.85, label="RE ν (Hz)")
        if key == "sleep_control" and sleep_b200 is not None:
            axes[0, col].plot(
                sleep_b200["t_ms"] * 1e-3, sleep_b200["nu_tc"],
                lw=1.4, ls="--", color="#0f172a", label="TC ν (b=200, Table 1)",
            )
        axes[0, col].set_title(title, fontsize=10.0)
        axes[0, col].set_ylabel("Firing rate (Hz)")
        axes[0, col].legend(fontsize=7.2, loc="upper right")

        axes[1, col].plot(t_s, r["w_tc"], lw=1.5, color="royalblue", label="TC w (b=20)" if key == "sleep_control" else "TC w (pA)")
        axes[1, col].plot(t_s, r["w_re"], lw=1.3, color="crimson", alpha=0.85, label="RE w (pA)")
        if key == "sleep_control" and sleep_b200 is not None:
            axes[1, col].plot(
                sleep_b200["t_ms"] * 1e-3, sleep_b200["w_tc"],
                lw=1.3, ls="--", color="#0f172a", label="TC w (b=200, Table 1)",
            )
        axes[1, col].set_xlabel("Time (s)")
        axes[1, col].set_ylabel("Adaptation w (pA)")
        if col in (0, 1):
            axes[1, col].legend(fontsize=7.5, loc="upper right")
    fig.tight_layout()
    return fig


def plot_responsiveness_and_spindle_psd(
    ext_grid: np.ndarray,
    gain_ach: np.ndarray,
    gain_sleep: np.ndarray,
    freqs_sp: np.ndarray,
    psd_sp: np.ndarray,
    freqs_aw: np.ndarray,
    psd_aw: np.ndarray,
    pk_sp_hz: float,
    *,
    freqs_it: np.ndarray | None = None,
    psd_it: np.ndarray | None = None,
    pk_it_hz: float | None = None,
    freqs_fast_re: np.ndarray | None = None,
    psd_fast_re: np.ndarray | None = None,
    pk_fast_re_hz: float | None = None,
    gain_sleep_b200: np.ndarray | None = None,
) -> plt.Figure:
    """Plot sensory gain curves (Fig. 3–4) and sleep-spindle vs. awake PSD (Fig. 7)."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3))
    axes[0].plot(ext_grid, gain_ach, "o-", lw=1.8, color="steelblue", label="Awake (ACh) Δν_TC")
    axes[0].plot(ext_grid, gain_sleep, "s-", lw=1.8, color="crimson", label="Sleep (Control, b=20 pA)")
    if gain_sleep_b200 is not None:
        axes[0].plot(ext_grid, gain_sleep_b200, "^--", lw=1.5, color="#0f172a", label="Sleep (Table 1, b=200 pA)")
    axes[0].set_xlabel("Background cortical/sensory drive ν_ext (Hz)")
    axes[0].set_ylabel("Peak evoked TC response Δν_TC (Hz)")
    axes[0].set_title("State-Dependent Conductance-Gain Curve (Figs. 3–4)")
    axes[0].legend(fontsize=8.0)

    mask = freqs_sp <= 25.0
    axes[1].semilogy(freqs_sp[mask], np.maximum(psd_sp[mask], 1e-8), lw=1.8, color="darkorchid",
                     label=f"Base 1st-order MF (peak={pk_sp_hz:.2f} Hz)")
    if freqs_it is not None and psd_it is not None and pk_it_hz is not None:
        mit = freqs_it <= 25.0
        axes[1].semilogy(freqs_it[mit], np.maximum(psd_it[mit], 1e-8), lw=1.4, ls="-.", color="#0d9488",
                         label=f"+ phenom. I_T gate (peak={pk_it_hz:.2f} Hz)")
    if freqs_fast_re is not None and psd_fast_re is not None and pk_fast_re_hz is not None:
        mf = freqs_fast_re <= 25.0
        axes[1].semilogy(freqs_fast_re[mf], np.maximum(psd_fast_re[mf], 1e-8), lw=1.3, ls=":", color="#ea580c",
                         label=f"RE τ_w=20 ms (peak={pk_fast_re_hz:.2f} Hz)")
    axes[1].semilogy(freqs_aw[mask], np.maximum(psd_aw[mask], 1e-8), lw=1.4, color="steelblue", ls="--",
                     label="Awake (ACh, aperiodic)")
    axes[1].axvspan(10.0, 15.0, color="gray", alpha=0.14, label="Published spindle band (10–15 Hz)")
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].set_ylabel("TC Firing-Rate PSD (Hz²/Hz)")
    axes[1].set_title("Spontaneous Thalamic Oscillation Spectrum (vs. Spindle Band)")
    m2 = (freqs_sp >= 9.0) & (freqs_sp <= 13.5)
    m3 = (freqs_sp >= 14.5) & (freqs_sp <= 20.0)
    h2_hz = float(freqs_sp[m2][np.argmax(psd_sp[m2])]) if np.any(m2) else 0.0
    h3_hz = float(freqs_sp[m3][np.argmax(psd_sp[m3])]) if np.any(m3) else 0.0
    fig.text(
        0.74, 0.01,
        f"1st-order MF anchors peak in theta ({pk_sp_hz:.2f} Hz; 3× harmonic at {h3_hz:.1f} Hz, 2× at {h2_hz:.1f} Hz).\n"
        f"Neither a phenom. I_T gate nor 5× faster RE τ_w reaches 10–15 Hz spindles without 2nd-order MF.",
        ha="center", va="bottom", fontsize=7.0,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#cccccc", alpha=0.92),
    )
    axes[1].legend(fontsize=7.3, loc="lower left")
    fig.tight_layout(rect=[0.0, 0.11, 1.0, 1.0])
    return fig

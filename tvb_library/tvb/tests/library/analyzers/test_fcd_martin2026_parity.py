# -*- coding: utf-8 -*-
"""Unit tests for Martín et al. (2026) TVB C++ FCD and FIC parity utilities."""

import numpy as np
import pytest

from tvb.analyzers.fcd import (
    balance_fic,
    balance_fic_analytical,
    compute_fc,
    compute_ph_fcd,
    compute_phase_interaction_matrix,
    compute_sw_fcd,
    fcd_ks_distance,
)
from tvb.datatypes.connectivity import Connectivity
from tvb.simulator import coupling, integrators, models, monitors, simulator


def _synthetic_bold(seed: int = 0, t_len: int = 120, n_reg: int = 12) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 20.0 * np.pi, t_len)[:, None]
    base = np.sin(t + rng.uniform(0.0, 0.4, size=(1, n_reg)))
    slow = 0.6 * np.sin(0.25 * t + rng.uniform(0.0, 2.0 * np.pi, size=(1, n_reg)))
    return base + slow + 0.15 * rng.normal(size=(t_len, n_reg))


def test_compute_fc_properties():
    fc = compute_fc(_synthetic_bold())
    assert fc.shape == (12, 12)
    assert np.allclose(fc, fc.T, atol=1e-12)
    assert np.allclose(np.diag(fc), 1.0)
    assert np.all((fc >= -1.0) & (fc <= 1.0))


def test_compute_sw_fcd_properties():
    fcd, vals = compute_sw_fcd(_synthetic_bold(), window_size=20, window_step=3)
    assert fcd.shape[0] == fcd.shape[1] and fcd.shape[0] > 5
    assert vals.size == fcd.shape[0] * (fcd.shape[0] - 1) // 2
    assert np.allclose(fcd, fcd.T, atol=1e-12)
    assert np.allclose(np.diag(fcd), 1.0)
    assert np.all((vals >= -1.0) & (vals <= 1.0))


def test_compute_phase_interaction_and_ph_fcd():
    bold = _synthetic_bold(seed=1)
    ph_mat = compute_phase_interaction_matrix(bold, discard_offset=5)
    assert ph_mat.shape == (110, 12, 12)
    assert np.allclose(ph_mat, np.transpose(ph_mat, (0, 2, 1)), atol=1e-12)
    assert np.all((ph_mat >= -1.0) & (ph_mat <= 1.0))

    ph_fcd, vals = compute_ph_fcd(bold, discard_offset=5, avg_window=3)
    assert ph_fcd.shape == (108, 108)
    assert vals.size == 108 * 107 // 2
    assert np.allclose(ph_fcd, ph_fcd.T, atol=1e-12)
    assert np.all((vals >= -1.0) & (vals <= 1.0))


def test_fcd_ks_distance_identity_and_separation():
    _, va = compute_ph_fcd(_synthetic_bold(seed=2), discard_offset=5)
    assert fcd_ks_distance(va, va) == pytest.approx(0.0)
    rng = np.random.default_rng(3)
    vb = rng.uniform(-0.8, 0.0, size=va.size)
    assert fcd_ks_distance(va, vb) > 0.2


def test_balance_fic_clamps_high_coupling_rates():
    rng = np.random.default_rng(42)
    n = 16
    w = rng.uniform(0.05, 0.20, size=(n, n))
    np.fill_diagonal(w, 0.0)
    w = 0.5 * (w + w.T)
    G = 3.0

    j_ana = balance_fic_analytical(w, G)
    assert j_ana.shape == (n,)
    assert np.all(j_ana > 0.01)

    j_ref = balance_fic(w, G, refine_steps=6, sim_ms=2000.0, sigma=0.0, backend_name="cpp")
    conn = Connectivity(
        weights=w, tract_lengths=np.zeros_like(w), centres=np.zeros((n, 3)),
        region_labels=np.array([f"R{i}" for i in range(n)]), speed=np.array([1e6]),
    )
    conn.configure()

    def _max_rate(j_vec: np.ndarray) -> float:
        mdl = models.ReducedWongWangExcInh(G=np.array([G]), J_i=j_vec)
        sim = simulator.Simulator(
            model=mdl, connectivity=conn, coupling=coupling.Linear(a=np.array([1.0])),
            integrator=integrators.EulerDeterministic(dt=0.1),
            monitors=(monitors.TemporalAverage(period=10.0),),
            initial_conditions=np.full((2, 2, n, 1), 0.05),
            backend="cpp",
        ).configure()
        (_, data), = sim.run(simulation_length=3000.0)
        s_e = data[-50:, 0, :, 0].mean(axis=0)
        s_i = data[-50:, 1, :, 0].mean(axis=0)
        i_e = 0.382 + 1.4 * 0.15 * s_e + G * 0.15 * (w @ s_e) - j_vec * s_i
        u = 310.0 * i_e - 125.0
        r_e = np.where(np.abs(u) < 1e-6, 1.0 / 0.16, u / (1.0 - np.exp(-0.16 * u)))
        return float(np.max(r_e))

    rate_unbalanced = _max_rate(np.ones(n))
    rate_fic = _max_rate(j_ref)
    assert rate_unbalanced > 40.0
    assert rate_fic < 8.0

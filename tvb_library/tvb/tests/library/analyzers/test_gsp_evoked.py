# -*- coding: utf-8 -*-
"""Unit tests for tvb.analyzers.gsp_evoked (SDI & CCEP N1 latency)."""

from __future__ import annotations

import numpy as np
import pytest

from tvb.analyzers import compute_structural_decoupling_index, extract_ccep_n1_latency


def test_sdi_separates_low_and_high_graph_eigenmodes():
    n = 12
    sc = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        sc[i, (i + 1) % n] = 1.0
        sc[(i + 1) % n, i] = 1.0
    deg = sc.sum(axis=1)
    lap = np.eye(n) - np.diag(1.0 / np.sqrt(deg)) @ sc @ np.diag(1.0 / np.sqrt(deg))
    _, vecs = np.linalg.eigh(lap)
    t = np.linspace(0.0, 2.0 * np.pi, 200, endpoint=False)
    # Mix a dominant smooth mode (u_1) with a small high-frequency mode (u_{n-1}).
    ts_low = np.outer(np.sin(t), vecs[:, 1]) + 0.05 * np.outer(np.cos(3.0 * t), vecs[:, -1])
    res_low = compute_structural_decoupling_index(sc, ts_low, time_axis=0)
    assert res_low["sdi"].shape == (n,)
    assert np.all(np.isfinite(res_low["sdi"]))
    assert np.median(res_low["sdi"]) < 0.2

    ts_high = 0.05 * np.outer(np.sin(t), vecs[:, 1]) + np.outer(np.cos(3.0 * t), vecs[:, -1])
    res_high = compute_structural_decoupling_index(sc, ts_high, time_axis=0)
    assert np.median(res_high["sdi"]) > 5.0


def test_extract_ccep_n1_latency_recovers_peaks_and_mask():
    rng = np.random.default_rng(7)
    times = np.arange(-100.0, 150.0, 1.0)
    ev = rng.normal(0.0, 0.2, size=(times.size, 3))
    # Channel 0: negative N1 at 22 ms; Channel 1: positive at 45 ms; Channel 2: noise only.
    ev[:, 0] -= 4.0 * np.exp(-0.5 * ((times - 22.0) / 3.0) ** 2)
    ev[:, 1] += 3.5 * np.exp(-0.5 * ((times - 45.0) / 3.0) ** 2)
    res = extract_ccep_n1_latency(times, ev, stim_ms=0.0, min_zscore=5.0, polarity="abs")
    assert list(res["is_responder"]) == [True, True, False]
    np.testing.assert_allclose(res["latency_ms"][0], 22.0, atol=1.5)
    np.testing.assert_allclose(res["latency_ms"][1], 45.0, atol=1.5)
    assert np.isnan(res["latency_ms"][2])

    with pytest.raises(ValueError, match="polarity"):
        extract_ccep_n1_latency(times, ev, polarity="bad")


def test_sequential_targeted_deletion_masks_removed_nodes_on_zero_ties():
    from types import SimpleNamespace
    from tvb.analyzers.graph import sequential_targeted_deletion

    # Disconnected clusters where BC hits 0 well before all nodes are removed.
    n = 10
    w = np.zeros((n, n), dtype=np.float64)
    for pair in [(0, 1), (1, 2), (3, 4), (5, 6), (7, 8)]:
        w[pair[0], pair[1]] = w[pair[1], pair[0]] = 1.0
    _, _, _, _, lcc = sequential_targeted_deletion(SimpleNamespace(weights=w), n)
    # Final step leaves 2 isolated nodes, so LCC across all 3 criteria must collapse to 1.
    assert lcc[-1, 0] == 1
    assert lcc[-1, 1] == 1
    assert lcc[-1, 2] == 1


def test_trim_sweep_burn_in_trims_bold_dict():
    from tvb.simulator.backend.cpp.notebook import _trim_sweep_burn_in
    from tvb.simulator.backend.mosaic_common import SweepResult

    t = np.arange(10, dtype=np.float64) * 800.0
    bold_arr = np.arange(2 * 10 * 3, dtype=np.float64).reshape(2, 10, 3)
    res = SweepResult(times=t, bold={"ctx": bold_arr}, tavg={"ctx": bold_arr.copy()})
    _trim_sweep_burn_in(res, burn_in_steps=0, burn_in_ms=2400.0, dt_ms=1.0)
    assert res.times.shape == (7,)
    assert res.bold["ctx"].shape == (2, 7, 3)
    assert res.tavg["ctx"].shape == (2, 7, 3)
    np.testing.assert_allclose(res.bold["ctx"], bold_arr[:, 3:, :])

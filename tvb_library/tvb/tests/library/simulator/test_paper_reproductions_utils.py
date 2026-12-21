# -*- coding: utf-8 -*-
"""Offline regression tests for paper_reproductions helper utilities."""

from __future__ import annotations

import ast
import builtins
import pathlib
import sys

import numpy as np
import pytest

DEMOS_DIR = pathlib.Path(__file__).resolve().parents[5] / "tvb_documentation" / "demos"
PR_DIR = DEMOS_DIR / "paper_reproductions"


def _ensure_demos_path():
    if not PR_DIR.is_dir():
        pytest.skip("tvb_documentation/demos/paper_reproductions not present")
    if str(DEMOS_DIR) not in sys.path:
        sys.path.insert(0, str(DEMOS_DIR))


def test_no_undefined_download_or_local_scratch_paths():
    _ensure_demos_path()
    du_src = (PR_DIR / "data_utils.py").read_text(encoding="utf-8")
    assert "_download(" not in du_src
    assert "_download_url(" not in du_src
    assert "/home/duke/" not in du_src

    builtin_names = set(dir(builtins))
    for py_path in sorted(PR_DIR.glob("*.py")):
        src = py_path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(py_path))
        # Ensure module parses and contains no bare calls to removed helper names.
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in {"_download", "_download_url"}, (
                    f"{py_path.name}:{node.lineno} calls undefined {node.func.id}"
                )
        assert builtin_names  # keep lint happy


def test_geminiani_paired_thalamocortical_wiring_and_gambosi_fallback():
    _ensure_demos_path()
    from paper_reproductions import data_utils as du

    g = du._synthetic_gambosi_connectome()
    assert g["weights"].shape == (212, 212)

    raw = du._synthetic_geminiani_raw()
    conn_d, inds = du._insert_whiskers_214(raw)
    gains = {
        "WHISKERS_GAIN": 1.0,
        "TRIGS1_GAIN": 1.0,
        "MEDULLAS1_GAIN": 1.0,
        "CNM1_GAIN": 20.0,
        "CNS1_GAIN": 20.0,
        "M1FACIAL_GAIN": 1.0,
        "M1S1_GAIN": 1.0,
    }
    w = du._wire_geminiani_pathways(conn_d["weights"].copy(), inds, gains)
    block = w[np.ix_(inds["crtx"], inds["thalspec"])]
    # Paired 1-to-1 specific relay loops only (86 entries = 1.0), not dense 86x86=7396.
    assert np.count_nonzero(block == 1.0) == len(inds["crtx"])


def test_stasinski_nsig_parameter_contract():
    _ensure_demos_path()
    from paper_reproductions import stasinski2024 as st

    w = np.array([[0.0, 0.5], [0.5, 0.0]], dtype=np.float64)
    tl = np.array([[0.0, 10.0], [10.0, 0.0]], dtype=np.float64)
    ns_direct = st.build_dfic_mosaic(w, tl, nsig=1e-6, seed=7)
    ns_legacy = st.build_dfic_mosaic(w, tl, sigma=1e-3, seed=7)
    np.testing.assert_allclose(ns_direct.subnets[0].scheme.noise.nsig[3, 0, 0], 1e-6)
    np.testing.assert_allclose(ns_legacy.subnets[0].scheme.noise.nsig[3, 0, 0], 0.5e-6)

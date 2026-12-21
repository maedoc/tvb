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


def test_neuro_io_synthetic_set_fdt_and_bdf_roundtrip(tmp_path):
    _ensure_demos_path()
    import struct
    from scipy.io import savemat
    from paper_reproductions import neuro_io

    # 1. Synthetic EEGLAB .set + external .fdt
    arr = np.arange(20, dtype=np.float32).reshape(2, 10)
    fdt_path = tmp_path / "demo.fdt"
    arr.T.astype("<f4").tofile(fdt_path)
    set_path = tmp_path / "demo.set"
    savemat(set_path, {"srate": 10.0, "nbchan": 2, "pnts": 10, "trials": 1, "data": "demo.fdt"})
    loaded_set = neuro_io.read_eeglab_set(set_path, max_seconds=0.6)
    assert loaded_set["data"].shape == (2, 6)
    np.testing.assert_allclose(loaded_set["data"], arr[:, :6])

    # 2. Synthetic 24-bit BioSemi .bdf
    bdf_path = tmp_path / "demo.bdf"
    n_sig, n_samp, n_rec = 2, 4, 2
    hdr = (
        b"\xffBIOSEMI"
        + b" " * 80
        + b" " * 80
        + b"01.01.20"
        + b"00.00.00"
        + f"{256 + n_sig * 256:<8d}".encode("ascii")
        + b"24BIT" + b" " * 39
        + f"{n_rec:<8d}".encode("ascii")
        + f"{1.0:<8.1f}".encode("ascii")
        + f"{n_sig:<4d}".encode("ascii")
    )
    fields = (
        b"Fp1             Oz              "
        + b" " * (80 * n_sig)
        + b"uV      uV      "
        + b"-1000   -1000   "
        + b"1000    1000    "
        + b"-1000   -1000   "
        + b"1000    1000    "
        + b" " * (80 * n_sig)
        + f"{n_samp:<8d}{n_samp:<8d}".encode("ascii")
        + b" " * (32 * n_sig)
    )
    payload = bytearray()
    expected = np.array([[0, -100, 100, 500, 10, -20, 30, -40], [5, 15, -25, 35, -5, 25, -35, 45]], dtype=np.float64)
    for r in range(n_rec):
        for ch in range(n_sig):
            for v in expected[ch, r * n_samp : (r + 1) * n_samp]:
                iv = int(v) & 0xFFFFFF
                payload.extend(struct.pack("<I", iv)[:3])
    bdf_path.write_bytes(hdr + fields + bytes(payload))
    loaded_bdf = neuro_io.read_bdf(bdf_path)
    assert loaded_bdf["data"].shape == (2, 8)
    assert loaded_bdf["sfreq"] == 4.0
    np.testing.assert_allclose(loaded_bdf["data"], expected, atol=1e-6)


def test_neuro_io_zip_central_dir_parser():
    _ensure_demos_path()
    import io
    import zipfile
    from paper_reproductions import neuro_io

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("sub/hello.txt", b"tvb-range-ok")
    raw = buf.getvalue()
    cd_size, cd_off = neuro_io._parse_zip_eocd(raw)
    entries = list(neuro_io._iter_cd_entries(raw[cd_off : cd_off + cd_size]))
    assert entries[0][0] == "sub/hello.txt"


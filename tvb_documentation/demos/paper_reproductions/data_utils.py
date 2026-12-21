# -*- coding: utf-8 -*-
#
#
# TheVirtualBrain-Scientific Package. This package holds all simulators, and
# analysers necessary to run brain-simulations. You can use it stand alone or
# in conjunction with TheVirtualBrain-Framework Package. See content of the
# documentation-folder for more details. See also http://www.thevirtualbrain.org
#
# (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free Software Foundation,
# either version 3 of the License, or (at your option) any later version.
# This program is distributed in the hope that it will be useful, but WITHOUT ANY
# WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
# PARTICULAR PURPOSE.  See the GNU General Public License for more details.
# You should have received a copy of the GNU General Public License along with this
# program.  If not, see <http://www.gnu.org/licenses/>.
#
#
"""External dataset caching and connectome loading utilities (outside git tree)."""

from __future__ import annotations

import concurrent.futures
import csv
import gzip
import io
import os
import pathlib
import re
import shutil
import struct
import subprocess
import urllib.error
import urllib.parse
import urllib.request
import warnings
import zipfile
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.stats import pearsonr
from tvb.datatypes.connectivity import Connectivity


ZENODO_LORENZI_URL = (
    "https://zenodo.org/api/records/15181392/files/HCP4cMFTVB_data.zip/content"
)
FASTHDMF_RAW_BASE = (
    "https://raw.githubusercontent.com/Picardian14/fastHDMF-code/main/data"
)
MINDLIN_FILES = {
    "aal_sc.csv": f"{FASTHDMF_RAW_BASE}/SCs/Averaged_SCs/aal/healthy_average.csv",
    "aal_5ht2a.npy": f"{FASTHDMF_RAW_BASE}/receptor_maps/AAL_5HT2a_cimbi_hc29_beliveau_90.npy",
    "aal_fit_res_3-44.npy": f"{FASTHDMF_RAW_BASE}/LinearCoeffs/Averaged_SCs/aal/aal_fit_res_3-44.npy",
    "aal_fc.npy": f"{FASTHDMF_RAW_BASE}/FCs/Averaged_FCs/aal/healthy_average.npy",
    "aal_fcd.npy": f"{FASTHDMF_RAW_BASE}/FCDs/Averaged_FCDs/aal/healthy_average.npy",
}
CHEN_RAW_BASE = (
    "https://raw.githubusercontent.com/Dr-Chen-Xiaoyu/EC-FC-BPTT-DecoModel/HEAD"
)
CHEN_FILES = {
    "prepare_SC_EC_FC.npz": f"{CHEN_RAW_BASE}/prepare_SC_EC_FC.npz",
    "EC_26cases.npz": f"{CHEN_RAW_BASE}/2_plot_retained26cases/EC.npz",
    "FC_26cases.npz": f"{CHEN_RAW_BASE}/2_plot_retained26cases/FC.npz",
}
TVBOPTIM_RAW_BASE = (
    "https://raw.githubusercontent.com/virtual-twin/tvboptim/main/src/tvboptim/data"
)
PILLE_FILES = {
    "connectivity_dk_average.npz": "connectivity/dk_average/data.npz",
    "functional_dk_average.npz": "functional/dk_average/data.npz",
    "aparc_aseg_mni_09c.nii.gz": "plotting/dk_average/aparc+aseg-mni_09c.nii.gz",
    "fs_default_freesurfer_idx.csv": "plotting/dk_average/fs_default_freesurfer_idx.csv",
}
CHEN_HYBRID_REL = (
    "4_training_hybrid_loss/"
    "G1.0_w-32.0_I0.0_sigma1e-05_Adam_lr0.05_wLRx1_epo10k_lossratio0.75.bp"
)
GAMBOSI_RAW_BASE = (
    "https://raw.githubusercontent.com/benedettagambosi/multiarea_tvb_pd/main/"
    "code/multiarea_PD_tvb/tvb_scripts/connectome"
)
GAMBOSI_FILES = (
    "Connectivity_wavCntrs_TLwav_Benny_2025.h5",
    "inds_Benny_2025.npy",
    "major_structs_labels_Benny_2025.npy",
    "voxel_count_Benny_2025.npy",
)
GAMBOSI_MACRO_GROUPS = {
    "Motor Cortex": {"id": [1, 2], "color": "#81D29E"},
    "Somatosensory Cortex": {"id": list(range(3, 11)), "color": "#6BC48D"},
    "Associative Cortex": {"id": [0, 25, 26, 27, 28, 29, 30, 31], "color": "#52AD72"},
    "Temporal & Parietal": {"id": [24, 35, 36, 37, 40, 41, 42], "color": "#9FCAF3"},
    "Visual Cortex": {"id": list(range(17, 24)), "color": "#7EC0EE"},
    "Auditory Cortex": {"id": list(range(13, 17)), "color": "#A1C4E8"},
    "Other Cortical": {"id": [11, 12, 32, 33, 34, 38, 39, 86], "color": "#D0E5A9"},
    "Thalamus": {"id": list(range(43, 86)) + [91], "color": "#EAAEAE"},
    "Basal Ganglia": {"id": [89, 90, 95], "color": "#BACEDF"},
    "STN": {"id": [93], "color": "#992A2A"},
    "Pons": {"id": [97, 98, 99], "color": "#F4C8B0"},
    "Midbrain": {"id": [94, 96], "color": "#F4B0B3"},
    "Cerebellum": {"id": [103, 104, 105], "color": "#D9D97A"},
    "Other Subcortical": {"id": [87, 88, 92, 100, 101, 102], "color": "#C9C9C9"},
}


def cache_dir(subdir: str = "") -> pathlib.Path:
    """Return external cache directory controlled by ``TVB_PAPER_CACHE_DIR``."""
    env = os.environ.get("TVB_PAPER_CACHE_DIR")
    if env:
        base = pathlib.Path(env)
    else:
        xdg = os.environ.get("XDG_CACHE_HOME")
        base = (
            pathlib.Path(xdg) / "tvb_paper_reproductions"
            if xdg
            else pathlib.Path.home() / ".cache" / "tvb_paper_reproductions"
        )
    target = base / subdir if subdir else base
    target.mkdir(parents=True, exist_ok=True)
    return target


def ensure_file(
    url: str,
    dest: pathlib.Path,
    timeout: int = 120,
    user_agent: str = "tvb-paper-reproductions/1.0",
) -> pathlib.Path:
    """Download *url* to *dest* atomically with ``curl`` fallback if blocked."""
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": user_agent})
    try:
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as out:
                shutil.copyfileobj(resp, out)
        except (urllib.error.HTTPError, urllib.error.URLError):
            cmd = [
                "curl",
                "-fsSL",
                "--max-time",
                str(timeout),
                "-A",
                user_agent,
                "-o",
                str(tmp),
                url,
            ]
            subprocess.run(cmd, check=True)
        tmp.replace(dest)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise
    return dest


def _read_centres_bytes(raw: bytes) -> Tuple[np.ndarray, np.ndarray]:
    labels: List[str] = []
    coords: List[List[float]] = []
    for line in raw.decode("utf-8").strip().splitlines():
        parts = line.split()
        if len(parts) >= 4:
            labels.append(parts[0])
            coords.append([float(parts[1]), float(parts[2]), float(parts[3])])
    return np.array(labels), np.array(coords, dtype=np.float64)


def _read_tvb_zip_arrays(
    zip_bytes: bytes,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        weights = np.loadtxt(io.BytesIO(zf.read("weights.txt")), dtype=np.float64)
        lengths = np.loadtxt(
            io.BytesIO(zf.read("tract_lengths.txt")), dtype=np.float64
        )
        labels, centres = _read_centres_bytes(zf.read("centres.txt"))
    return weights, lengths, labels, centres


def load_lorenzi_dataset(max_subjects: int = 8) -> Dict[str, object]:
    """Load HCP4cMFTVB subjects (126-node SC, 27-node CRBL SC, empirical BOLD)."""
    zip_path = cache_dir("lorenzi2025") / "HCP4cMFTVB_data.zip"
    ensure_file(ZENODO_LORENZI_URL, zip_path)
    subjects: Dict[str, Dict[str, np.ndarray]] = {}
    with zipfile.ZipFile(zip_path) as zf:
        all_ids = sorted(
            {
                name.split("/")[1]
                for name in zf.namelist()
                if len(name.split("/")) > 2 and name.split("/")[1].isdigit()
            }
        )
        selected = all_ids[:max_subjects]
        for sid in selected:
            prefix = f"HCP4cMFTVB_data/{sid}"
            w126, l126, lab126, cen126 = _read_tvb_zip_arrays(
                zf.read(f"{prefix}/T1w/SC_dirCB.zip")
            )
            w27, l27, lab27, cen27 = _read_tvb_zip_arrays(
                zf.read(f"{prefix}/T1w/SC_dirCB_ONLYCRBL.zip")
            )
            bold = np.loadtxt(
                io.BytesIO(zf.read(f"{prefix}/Functional/Connectome/ROISignals_ROISignals.txt")),
                dtype=np.float64,
            )
            subjects[sid] = {
                "weights_126": w126,
                "lengths_126": l126,
                "labels_126": lab126,
                "centres_126": cen126,
                "weights_27": w27,
                "lengths_27": l27,
                "labels_27": lab27,
                "centres_27": cen27,
                "emp_bold": bold,
            }
    return {"subject_ids": selected, "subjects": subjects, "zip_path": str(zip_path)}


def load_mindlin_dataset() -> Dict[str, np.ndarray]:
    """Load AAL-90 SC, 5-HT2A map, linear calibration coeffs, and emp FC/FCD."""
    mdir = cache_dir("mindlin2026")
    for fname, url in MINDLIN_FILES.items():
        ensure_file(url, mdir / fname)
    sc_raw = np.loadtxt(mdir / "aal_sc.csv", delimiter=",", dtype=np.float64)
    np.fill_diagonal(sc_raw, 0.0)
    # Match fastHDMF/utils/data_loading.py: max-normalize then scale by 0.2.
    sc_norm = 0.2 * (sc_raw / sc_raw.max()) if sc_raw.max() > 0 else sc_raw
    rec_raw = np.load(mdir / "aal_5ht2a.npy").astype(np.float64).ravel()
    rec_norm = rec_raw / rec_raw.max() if rec_raw.max() > 0 else rec_raw
    fit_res = np.load(mdir / "aal_fit_res_3-44.npy").astype(np.float64).ravel()
    emp_fc = np.load(mdir / "aal_fc.npy").astype(np.float64)
    np.fill_diagonal(emp_fc, 0.0)
    emp_fcd_vec = np.load(mdir / "aal_fcd.npy").astype(np.float64).ravel()
    return {
        "sc": sc_norm,
        "sc_raw": sc_raw,
        "receptor_5ht2a": rec_norm,
        "fit_res": fit_res,
        "emp_fc": emp_fc,
        "emp_fcd_vec": emp_fcd_vec,
    }


def load_dk68_connectome(speed_m_s: float = 12.0) -> Dict[str, object]:
    """Load TVB's bundled 68-region Desikan-Killiany connectome, row-normalized."""
    conn = Connectivity.from_file("connectivity_68.zip")
    conn.configure()
    w = np.array(conn.weights, dtype=np.float64)
    np.fill_diagonal(w, 0.0)
    row_sums = w.sum(axis=1, keepdims=True)
    w_norm = np.divide(w, row_sums, out=np.zeros_like(w), where=row_sums > 0)
    lengths = 0.5 * (conn.tract_lengths + conn.tract_lengths.T)
    np.fill_diagonal(lengths, 0.0)
    delays_s = lengths / (speed_m_s * 1000.0)
    return {
        "weights": w_norm,
        "weights_raw": w,
        "lengths_mm": lengths,
        "delays_s": delays_s,
        "labels": np.asarray(conn.region_labels),
        "centres": np.asarray(conn.centres, dtype=np.float64),
        "speed_m_s": speed_m_s,
    }


def _mp_read_scalar(buf: bytes, pos: int, tag: int):
    fmt_map = {
        0xCA: (">f", 4), 0xCB: (">d", 8), 0xCC: (">B", 1), 0xCD: (">H", 2),
        0xCE: (">I", 4), 0xCF: (">Q", 8), 0xD0: (">b", 1), 0xD1: (">h", 2),
        0xD2: (">i", 4), 0xD3: (">q", 8),
    }
    if tag == 0xC0:
        return None, pos
    if tag == 0xC2:
        return False, pos
    if tag == 0xC3:
        return True, pos
    fmt, sz = fmt_map[tag]
    return struct.unpack(fmt, buf[pos : pos + sz])[0], pos + sz


def _mp_read_bytes(buf: bytes, pos: int, n: int, as_str: bool):
    raw = buf[pos : pos + n]
    return (raw.decode("utf-8", "replace") if as_str else raw), pos + n


def _mp_unpack(buf: bytes, pos: int = 0):
    b = buf[pos]
    pos += 1
    if b <= 0x7F:
        return b, pos
    if b >= 0xE0:
        return b - 256, pos
    if 0x80 <= b <= 0x8F:
        return _mp_read_map(buf, pos, b & 0x0F)
    if 0x90 <= b <= 0x9F:
        return _mp_read_array(buf, pos, b & 0x0F)
    if 0xA0 <= b <= 0xBF:
        return _mp_read_bytes(buf, pos, b & 0x1F, True)
    if b in (0xC0, 0xC2, 0xC3, 0xCA, 0xCB, 0xCC, 0xCD, 0xCE, 0xCF, 0xD0, 0xD1, 0xD2, 0xD3):
        return _mp_read_scalar(buf, pos, b)
    if b in (0xC4, 0xC5, 0xC6, 0xD9, 0xDA, 0xDB):
        fmt, sz = {0xC4: (">B", 1), 0xC5: (">H", 2), 0xC6: (">I", 4), 0xD9: (">B", 1), 0xDA: (">H", 2), 0xDB: (">I", 4)}[b]
        n = struct.unpack(fmt, buf[pos : pos + sz])[0]
        return _mp_read_bytes(buf, pos + sz, n, b >= 0xD9)
    if b in (0xC7, 0xC8, 0xC9, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8):
        return _mp_read_ext(buf, pos, b)
    if b in (0xDC, 0xDD, 0xDE, 0xDF):
        fmt, sz = (">H", 2) if b in (0xDC, 0xDE) else (">I", 4)
        n = struct.unpack(fmt, buf[pos : pos + sz])[0]
        return (_mp_read_array if b <= 0xDD else _mp_read_map)(buf, pos + sz, n)
    raise ValueError(f"Unsupported msgpack byte {hex(b)} at {pos - 1}")


def _mp_read_array(buf: bytes, pos: int, n: int):
    out = []
    for _ in range(n):
        val, pos = _mp_unpack(buf, pos)
        out.append(val)
    return out, pos


def _mp_read_map(buf: bytes, pos: int, n: int):
    out = {}
    for _ in range(n):
        key, pos = _mp_unpack(buf, pos)
        val, pos = _mp_unpack(buf, pos)
        out[key] = val
    return out, pos


def _mp_read_ext(buf: bytes, pos: int, tag: int):
    if tag >= 0xD4:
        n = 1 << (tag - 0xD4)
        ext_t = struct.unpack(">b", buf[pos : pos + 1])[0]
        pos += 1
    else:
        fmt, sz = {0xC7: (">Bb", 2), 0xC8: (">Hb", 3), 0xC9: (">Ib", 5)}[tag]
        n, ext_t = struct.unpack(fmt, buf[pos : pos + sz])
        pos += sz
    payload = buf[pos : pos + n]
    return ("ext", ext_t, _mp_unpack(payload, 0)[0]), pos + n


def _decode_bp_tree(obj):
    if isinstance(obj, tuple) and len(obj) == 3 and obj[0] == "ext" and obj[1] == 1:
        shape, dtype_s, raw = obj[2]
        return np.frombuffer(raw, dtype=np.dtype(dtype_s)).reshape(shape).copy()
    if isinstance(obj, dict):
        return {k: _decode_bp_tree(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_decode_bp_tree(v) for v in obj]
    return obj


def _load_bp_from_url(rel_path: str) -> Dict[str, object]:
    url = f"{CHEN_RAW_BASE}/" + urllib.parse.quote(rel_path.lstrip("./"), safe="/")
    with urllib.request.urlopen(url, timeout=120) as resp:
        raw = resp.read()
    return _decode_bp_tree(_mp_unpack(raw, 0)[0])


def _ensure_chen_extracted(cdir: pathlib.Path) -> None:
    ext_path = cdir / "retained26_extracted.npz"
    if not ext_path.exists():
        zf = np.load(cdir / "FC_26cases.npz", allow_pickle=True)
        ze = np.load(cdir / "EC_26cases.npz", allow_pickle=True)
        fc_paths = [str(p).lstrip("./") for p in zf["bppaths"]]
        ec_paths = [str(p).lstrip("./") for p in ze["bppaths"]]
        fc_trees = [_load_bp_from_url(f"2_plot_retained26cases/{p}") for p in fc_paths]
        ec_trees = [_load_bp_from_url(f"2_plot_retained26cases/{p}") for p in ec_paths]
        idx = np.unique(np.concatenate([[0], np.arange(19, 10000, 20)]))
        np.savez_compressed(
            ext_path,
            fc_bppaths=np.array(fc_paths),
            G=np.array([float(t["epoch_G"][-1]) for t in fc_trees]),
            w=np.stack([np.asarray(t["epoch_w"][-1], dtype=np.float64) for t in fc_trees]),
            I=np.stack([np.asarray(t["epoch_I"][-1], dtype=np.float64) for t in fc_trees]),
            sigma=np.stack([np.abs(np.asarray(t["loss_fun_FC"]["loss_function_FC0"]["loss_function_FC0.sigma"], dtype=np.float64)) for t in fc_trees]),
            S_init=np.stack([np.asarray(t["model"]["DecoModel0"]["DecoModel0.S"], dtype=np.float64).reshape(-1)[:68] for t in fc_trees]),
            fc_loss=np.stack([np.asarray(t["epoch_FCloss"], dtype=np.float64) for t in fc_trees]),
            sigma_trace=np.stack([np.abs(np.asarray(t["epoch_sigma"], dtype=np.float64))[::10] for t in fc_trees]),
            ec_bppaths=np.array(ec_paths),
            ec_G_trace=np.stack([np.asarray(t["epoch_G"], dtype=np.float64)[idx] for t in ec_trees]),
            ec_w_trace=np.stack([np.asarray(t["epoch_w"], dtype=np.float64)[idx] for t in ec_trees]),
            ec_I_trace=np.stack([np.asarray(t["epoch_I"], dtype=np.float64)[idx] for t in ec_trees]),
            ec_loss_trace=np.stack([np.asarray(t["epoch_ECloss"], dtype=np.float64)[idx] for t in ec_trees]),
        )
    hyb_path = cdir / "hybrid_alpha075.npz"
    if not hyb_path.exists():
        t = _load_bp_from_url(CHEN_HYBRID_REL)
        np.savez_compressed(
            hyb_path,
            G=float(t["epoch_G"][-1]),
            w=np.asarray(t["epoch_w"][-1], dtype=np.float64),
            I=np.asarray(t["epoch_I"][-1], dtype=np.float64),
            sigma=np.abs(np.asarray(t["epoch_sigma"][-1], dtype=np.float64)),
            alpha=0.75,
        )


def _match_dk68_centres(ctx_labels: np.ndarray) -> np.ndarray:
    """Align TVB ``connectivity_68.zip`` 3D centres to ENIGMA/F-TRACT DK-68 order."""
    conn = Connectivity.from_file("connectivity_68.zip")
    conn.configure()
    tvb_map = {}
    for lab, xyz in zip(conn.region_labels, conn.centres):
        key = str(lab).lower().replace("-", "").replace("_", "")
        tvb_map[key] = np.asarray(xyz, dtype=np.float64)
    out = np.zeros((len(ctx_labels), 3), dtype=np.float64)
    for i, lab in enumerate(ctx_labels):
        s = str(lab).lower().replace("ctx-lh-", "l").replace("ctx-rh-", "r").replace("-", "").replace("_", "")
        out[i] = tvb_map.get(s, np.asarray(conn.centres[i], dtype=np.float64))
    return out


def load_chen_dataset() -> Dict[str, object]:
    """Load Chen et al. (2026) DK-68 SC/EC/FC, hierarchy maps, and 26 retained models."""
    cdir = cache_dir("chen2026")
    for fname, url in CHEN_FILES.items():
        ensure_file(url, cdir / fname)
    _ensure_chen_extracted(cdir)

    p = np.load(cdir / "prepare_SC_EC_FC.npz", allow_pickle=True)
    ze = np.load(cdir / "EC_26cases.npz", allow_pickle=True)
    zf = np.load(cdir / "FC_26cases.npz", allow_pickle=True)
    zr = np.load(cdir / "retained26_extracted.npz", allow_pickle=True)
    zh = np.load(cdir / "hybrid_alpha075.npz", allow_pickle=True)

    sc = np.asarray(p["sc_ctx"], dtype=np.float64).copy()
    np.fill_diagonal(sc, 0.0)
    sc = sc / sc.max() if sc.max() > 0 else sc
    emp_fc = np.tanh(np.asarray(p["fc_ctx"], dtype=np.float64))
    np.fill_diagonal(emp_fc, np.nan)
    emp_ec = np.asarray(p["ftract_ctx"], dtype=np.float64).copy()
    np.fill_diagonal(emp_ec, np.nan)

    ctx_labels = np.asarray(p["ctx_labels"], dtype=object)
    centres = _match_dk68_centres(ctx_labels)

    anc_keys = [
        "checkpoints_ECstep/" + re.search(r"EC<([^>]+)>", str(s)).group(1) + ".bp"
        for s in zf["bppaths"]
    ]
    ec_idx = [{str(k).lstrip("./"): i for i, k in enumerate(ze["bppaths"])}[a] for a in anc_keys]
    tr_idx = [{str(k).lstrip("./"): i for i, k in enumerate(zr["ec_bppaths"])}[a] for a in anc_keys]

    ecs_26 = np.asarray(ze["ECs"][ec_idx], dtype=np.float64)
    fcs_bold_26 = np.asarray(zf["FCs_outBalloon"], dtype=np.float64)
    fcs_neural_26 = np.asarray(zf["FCs_outIdentity"], dtype=np.float64)

    iu = np.triu_indices(68, k=1)
    m_ec = ~np.isnan(emp_ec)
    r_ec_26 = np.array([pearsonr(ecs_26[k][m_ec], emp_ec[m_ec]).statistic for k in range(26)])
    r_fc_26 = np.array([pearsonr(fcs_bold_26[k][iu], emp_fc[iu]).statistic for k in range(26)])
    opt_idx = int(np.argmax(r_ec_26 + r_fc_26))

    return {
        "sc": sc,
        "emp_fc": emp_fc,
        "emp_ec": emp_ec,
        "labels": ctx_labels,
        "centres": centres,
        "hierarchy": np.asarray(p["hierarchy"], dtype=np.float64),
        "hierarchy_ids": [str(s) for s in p["hierarchyID_plt"]],
        "ecs_26": ecs_26,
        "fcs_bold_26": fcs_bold_26,
        "fcs_neural_26": fcs_neural_26,
        "r_ec_26": r_ec_26,
        "r_fc_26": r_fc_26,
        "opt_idx": opt_idx,
        "G_26": np.asarray(zr["G"], dtype=np.float64),
        "w_26": np.asarray(zr["w"], dtype=np.float64),
        "I_26": np.asarray(zr["I"], dtype=np.float64),
        "sigma_26": np.asarray(zr["sigma"], dtype=np.float64),
        "S_init_26": np.asarray(zr["S_init"], dtype=np.float64),
        "fc_loss_26": np.asarray(zr["fc_loss"], dtype=np.float64),
        "sigma_trace_26": np.asarray(zr["sigma_trace"], dtype=np.float64),
        "ec_G_trace_26": np.asarray(zr["ec_G_trace"][tr_idx], dtype=np.float64),
        "ec_w_trace_26": np.asarray(zr["ec_w_trace"][tr_idx], dtype=np.float64),
        "ec_I_trace_26": np.asarray(zr["ec_I_trace"][tr_idx], dtype=np.float64),
        "ec_loss_trace_26": np.asarray(zr["ec_loss_trace"][tr_idx], dtype=np.float64),
        "hybrid_075": {
            "G": float(zh["G"]),
            "w": np.asarray(zh["w"], dtype=np.float64),
            "I": np.asarray(zh["I"], dtype=np.float64),
            "sigma": np.asarray(zh["sigma"], dtype=np.float64),
            "alpha": float(zh["alpha"]),
        },
    }


def verify_exprvm_parity(
    model,
    x0: np.ndarray,
    c0: np.ndarray,
    rtol: float = 1e-4,
    atol: float = 1e-5,
) -> float:
    """Compile *model* to ExprVm and verify single-step C++ vs NumPy dfun parity."""
    from tvb.simulator.backend.cpp import CppBackend, expr_compiler
    from tvb.simulator.integrators import EulerDeterministic
    from tvb.simulator.mosaic import NetworkSet, Subnetwork

    expr_compiler.ensure_custom_expr_model(model)
    model.configure()
    n_nodes = int(x0.shape[1])
    dt = 0.05
    # Uncoupled subnetwork evaluates model.dfun at zero coupling.
    c_zero = np.zeros_like(c0, dtype=np.float64)
    deriv_py = model.dfun(x0.astype(np.float64), c_zero)
    y_py = x0.astype(np.float64) + dt * deriv_py

    subnet = Subnetwork(
        name="parity_check",
        model=model,
        scheme=EulerDeterministic(dt=dt),
        nnodes=n_nodes,
        node_indices=np.arange(n_nodes),
    )
    subnet.projections = []
    subnet.configure()
    nets = NetworkSet(subnets=[subnet], projections=[])
    nets.configure()
    backend = CppBackend()
    res = backend.run_network(
        nets,
        nstep=1,
        chunk_size=1,
        initial_states=[x0.astype(np.float32)],
    )
    _, data_cpp, _ = res[0]
    voi_names = list(model.variables_of_interest)
    sv_names = list(model.state_variables)
    voi_idx = [sv_names.index(v) for v in voi_names]
    y_cpp = data_cpp[0, :, :, 0].astype(np.float64)
    y_py_2d = np.asarray(y_py, dtype=np.float64).reshape(len(sv_names), n_nodes, -1)[
        voi_idx, :, 0
    ]
    diff = float(np.max(np.abs(y_cpp - y_py_2d)))
    if not np.allclose(y_cpp, y_py_2d, rtol=rtol, atol=atol):
        raise AssertionError(
            f"{type(model).__name__} ExprVm parity mismatch: max abs diff = {diff:.3e}"
        )
    return diff


def _ensure_pille_files(pdir: pathlib.Path) -> None:
    env_local = os.environ.get("TVB_PILLE_LOCAL_DIR")
    local_ref = pathlib.Path(env_local) if env_local else None
    for local_name, rel_url in PILLE_FILES.items():
        dst = pdir / local_name
        if dst.exists():
            continue
        src_local = (local_ref / rel_url) if local_ref is not None else None
        if src_local is not None and src_local.exists():
            shutil.copy2(src_local, dst)
        else:
            ensure_file(f"{TVBOPTIM_RAW_BASE}/{rel_url}", dst)


def _load_nifti1_int_volume(nii_gz_path: pathlib.Path) -> np.ndarray:
    """Parse a gzipped NIfTI-1 volume using only Python stdlib + NumPy."""
    with gzip.open(nii_gz_path, "rb") as fh:
        raw = fh.read()
    dims = struct.unpack("<8h", raw[40:56])
    datatype = struct.unpack("<h", raw[70:72])[0]
    vox_offset = int(struct.unpack("<f", raw[108:112])[0])
    dt_map = {2: np.uint8, 4: np.int16, 8: np.int32, 16: np.float32, 64: np.float64, 512: np.uint16}
    return np.frombuffer(raw[vox_offset:], dtype=dt_map[datatype]).reshape(dims[3], dims[2], dims[1]).T


def _build_axial_dk_projection(
    nii_path: pathlib.Path,
    csv_path: pathlib.Path,
    region_labels: List[str],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build 2D axial parcel-index map (``-1`` outside), mask, and 3D voxel centroids."""
    vol = _load_nifti1_int_volume(nii_path)
    fs_to_roi: Dict[int, int] = {}
    label_to_idx = {str(lab): i for i, lab in enumerate(region_labels)}
    with open(csv_path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            acr = str(row.get("acronym", "")).strip()
            if acr in label_to_idx:
                fs_idx = int(float(row["freesurfer_idx"]))
                fs_to_roi.setdefault(fs_idx, label_to_idx[acr])

    # Vectorized remapping from FreeSurfer label -> [0, 83] ROI index (-1 background)
    max_lbl = int(vol.max())
    lut = np.full(max_lbl + 1, -1, dtype=np.int16)
    for fs_idx, roi_i in fs_to_roi.items():
        if 0 <= fs_idx <= max_lbl:
            lut[fs_idx] = roi_i
    roi_vol = lut[np.clip(vol, 0, max_lbl)]

    # Top-down dorsal-to-ventral axial projection preferring cortical surface parcels
    mask_2d = np.any(vol > 0, axis=2)
    axial_roi = np.full(mask_2d.shape, -1, dtype=np.int16)
    for z in range(roi_vol.shape[2]):
        sl = roi_vol[:, :, z]
        fill = sl >= 0
        axial_roi[fill] = sl[fill]

    centroids = np.zeros((len(region_labels), 3), dtype=np.float64)
    for roi_i in range(len(region_labels)):
        pts = np.argwhere(roi_vol == roi_i)
        if pts.size > 0:
            centroids[roi_i] = pts.mean(axis=0)
    return axial_roi, mask_2d, centroids


OPENNEURO_DS002790_BASE = "https://s3.amazonaws.com/openneuro.org/ds002790"
_NIFTI_DT_MAP = {
    2: np.uint8,
    4: np.int16,
    8: np.int32,
    16: np.float32,
    64: np.float64,
    512: np.uint16,
}


def _read_nifti1_header_and_data(url: str) -> Tuple[np.ndarray, float, float, Tuple[int, ...]]:
    with urllib.request.urlopen(url, timeout=60) as resp:
        raw = gzip.decompress(resp.read())
    dims = struct.unpack("<8h", raw[40:56])
    datatype = struct.unpack("<h", raw[70:72])[0]
    vox_offset = int(struct.unpack("<f", raw[108:112])[0])
    scl_slope, scl_inter = struct.unpack("<ff", raw[112:120])
    arr = np.frombuffer(raw, dtype=_NIFTI_DT_MAP[datatype], offset=vox_offset)
    return arr, float(scl_slope), float(scl_inter), dims


def _build_fs_lut(csv_path: pathlib.Path, region_labels: List[str], max_label: int) -> np.ndarray:
    label_to_idx = {str(lab): i for i, lab in enumerate(region_labels)}
    lut = np.full(max_label + 1, -1, dtype=np.int16)
    with open(csv_path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            acr = str(row.get("acronym", "")).strip()
            if acr in label_to_idx:
                fs_idx = int(float(row["freesurfer_idx"]))
                if 0 <= fs_idx <= max_label:
                    lut[fs_idx] = label_to_idx[acr]
    return lut


def _parse_openneuro_events(ev_url: str) -> np.ndarray:
    with urllib.request.urlopen(ev_url, timeout=20) as resp:
        ev_txt = resp.read().decode("utf-8")
    rows = []
    for row in csv.DictReader(io.StringIO(ev_txt), delimiter="\t"):
        rt_s = str(row.get("response_time", "n/a")).strip()
        try:
            onset = float(row["onset"])
            rt = float(rt_s) if rt_s not in ("n/a", "", "NaN", "nan") else np.nan
        except (KeyError, ValueError):
            continue
        rows.append((onset, rt, str(row.get("trial_type", "")), str(row.get("response_accuracy", ""))))
    return np.array(rows, dtype=object)


def _fetch_openneuro_dk84_scan(
    kdir: pathlib.Path,
    csv_path: pathlib.Path,
    region_labels: List[str],
    sid: str,
    task: str,
) -> Dict[str, object]:
    out_npz = kdir / f"{sid}_{task}_dk84.npz"
    if out_npz.exists():
        d = np.load(out_npz, allow_pickle=True)
        return {"sid": sid, "bold": np.asarray(d["bold"], dtype=np.float64), "events": d["events"]}

    dseg_url = f"{OPENNEURO_DS002790_BASE}/derivatives/fmriprep/{sid}/func/{sid}_task-{task}_acq-seq_space-T1w_desc-aparcaseg_dseg.nii.gz"
    bold_url = f"{OPENNEURO_DS002790_BASE}/derivatives/fmriprep/{sid}/func/{sid}_task-{task}_acq-seq_space-T1w_desc-preproc_bold.nii.gz"
    d_arr, _, _, d_dims = _read_nifti1_header_and_data(dseg_url)
    nvox = int(d_dims[1]) * int(d_dims[2]) * int(d_dims[3])
    dseg_flat = d_arr[:nvox].astype(np.int32)

    b_arr, slope, inter, b_dims = _read_nifti1_header_and_data(bold_url)
    nt = int(b_dims[4])
    bold_tv = b_arr[: nvox * nt].reshape(nt, nvox).astype(np.float32)
    if slope != 0.0 and np.isfinite(slope):
        bold_tv = bold_tv * np.float32(slope) + np.float32(inter)

    lut = _build_fs_lut(csv_path, region_labels, int(max(dseg_flat.max(), 2100)))
    roi_vox = lut[np.clip(dseg_flat, 0, lut.size - 1)]
    roi_ts = np.zeros((nt, len(region_labels)), dtype=np.float32)
    for roi_i in range(len(region_labels)):
        mask = roi_vox == roi_i
        if np.any(mask):
            roi_ts[:, roi_i] = bold_tv[:, mask].mean(axis=1)

    if task != "restingstate":
        ev_arr = _parse_openneuro_events(f"{OPENNEURO_DS002790_BASE}/{sid}/func/{sid}_task-{task}_acq-seq_events.tsv")
    else:
        ev_arr = np.empty((0, 4), dtype=object)

    np.savez_compressed(out_npz, bold=roi_ts, events=ev_arr, tr=np.float32(2.0))
    return {"sid": sid, "bold": roi_ts.astype(np.float64), "events": ev_arr}


def load_kashyap2025_openneuro_dataset(
    subjects: Tuple[str, ...] = ("sub-0001", "sub-0002", "sub-0003", "sub-0004", "sub-0005", "sub-0006"),
) -> Dict[str, object]:
    """Load DK-84 parcellated OpenNeuro ds002790 (AOMIC-PIOP2) Rest + Task fMRI data.

    Dataset citation: Snoek et al. (2021), *Scientific Data* 8:85,
    DOI: 10.18112/openneuro.ds002790.v2.0.0 (CC0).
    """
    pille = load_pille2026_dataset()
    region_labels = list(pille["region_labels"])
    csv_path = cache_dir("pille2026") / "fs_default_freesurfer_idx.csv"
    kdir = cache_dir("kashyap2025")
    tasks = ("restingstate", "workingmemory", "stopsignal")
    jobs = [(s, t) for s in subjects for t in tasks]

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        flat_res = list(pool.map(lambda st: _fetch_openneuro_dk84_scan(kdir, csv_path, region_labels, st[0], st[1]), jobs))

    scans: Dict[str, List[Dict[str, object]]] = {t: [] for t in tasks}
    for (sid, task), item in zip(jobs, flat_res):
        scans[task].append(item)

    return {
        "tr": 2.0,
        "subjects": list(subjects),
        "scans": scans,
        "sc": pille["sc"],
        "lengths": pille["lengths"],
        "region_labels": region_labels,
        "axial_roi": pille["axial_roi"],
        "axial_mask": pille["axial_mask"],
        "centroids": pille["centroids"],
    }


def load_pille2026_dataset() -> Dict[str, object]:
    """Load open-access HCP-650 DK-84 normative dataset (EBRAINS DOI 10.25493/7T29-SSP)."""
    pdir = cache_dir("pille2026")
    _ensure_pille_files(pdir)

    sc_npz = np.load(pdir / "connectivity_dk_average.npz", allow_pickle=True)
    fc_npz = np.load(pdir / "functional_dk_average.npz", allow_pickle=True)

    weights_raw = np.asarray(sc_npz["weights"], dtype=np.float64)
    weights = weights_raw.copy()
    np.fill_diagonal(weights, 0.0)
    sc = weights / np.max(weights)
    lengths = np.asarray(sc_npz["lengths"], dtype=np.float64)
    region_labels = [str(s) for s in sc_npz["region_labels"].tolist()]

    emp_fc = np.asarray(fc_npz["fc"], dtype=np.float64)
    fcd_edges = np.asarray(fc_npz["fcd_edges"], dtype=np.float64)
    fcd_hist = np.asarray(fc_npz["fcd_hist"], dtype=np.float64)
    fcd_midpoints = 0.5 * (fcd_edges[1:] + fcd_edges[:-1])
    bw = float(fcd_edges[1] - fcd_edges[0])
    fcd_pdf = fcd_hist / np.maximum(fcd_hist.sum() * bw, 1e-12)
    fcd_cdf = np.cumsum(fcd_hist) / np.maximum(fcd_hist.sum(), 1e-12)

    idx_l = region_labels.index("L.LOG")
    idx_r = region_labels.index("R.LOG")
    dist_from_vc = 0.5 * (lengths[idx_l, :] + lengths[idx_r, :])
    d_min, d_max = float(dist_from_vc.min()), float(dist_from_vc.max())
    target_meg_freqs = 11.0 - (11.0 - 7.0) * (dist_from_vc - d_min) / max(d_max - d_min, 1e-12)

    axial_roi, axial_mask, centroids = _build_axial_dk_projection(
        pdir / "aparc_aseg_mni_09c.nii.gz",
        pdir / "fs_default_freesurfer_idx.csv",
        region_labels,
    )

    return {
        "sc": sc,
        "weights_raw": weights_raw,
        "lengths": lengths,
        "region_labels": region_labels,
        "emp_fc": emp_fc,
        "fcd_edges": fcd_edges,
        "fcd_midpoints": fcd_midpoints,
        "fcd_pdf": fcd_pdf,
        "fcd_cdf": fcd_cdf,
        "dist_from_vc": dist_from_vc,
        "vc_indices": (idx_l, idx_r),
        "target_meg_freqs": target_meg_freqs,
        "axial_roi": axial_roi,
        "axial_mask": axial_mask,
        "centroids": centroids,
    }


def _ensure_gambosi_files(target_dir: pathlib.Path) -> bool:
    """Download and cache the 4 Allen Mouse connectome files outside the git tree."""
    target_dir.mkdir(parents=True, exist_ok=True)
    missing = [name for name in GAMBOSI_FILES if not (target_dir / name).exists()]
    if not missing:
        return True
    for name in missing:
        url = f"{GAMBOSI_RAW_BASE}/{name}"
        try:
            ensure_file(url, target_dir / name)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            warnings.warn(f"Failed to download Gambosi file {name!r}: {exc}; using synthetic fallback.", RuntimeWarning)
            return False
    return True


def _synthetic_gambosi_connectome() -> Dict[str, object]:
    """Deterministic 212-ROI Allen-like mouse fallback if GitHub is unreachable."""
    rng = np.random.default_rng(2026)
    hemi = 106
    labels_r = [f"Right ROI_{i}" for i in range(hemi)]
    labels_r[1] = "Right Primary motor area"
    labels_r[2] = "Right Secondary motor area"
    labels_r[4] = "Right Primary somatosensory area, barrel field"
    labels_r[44] = "Right Specific Thalamus to Primary motor area"
    labels_r[47] = "Right Specific Thalamus to Primary somatosensory area, barrel field"
    labels_r[89] = "Right Striatum"
    labels_r[90] = "Right Pallidum"
    labels_r[91] = "Right Nonspecific Thalamus"
    labels_r[93] = "Right Subthalamic nucleus"
    labels_r[95] = "Right Substantia nigra, reticular part"
    labels_r[97] = "Right Pons Sensory"
    labels_r[98] = "Right Pons Motor"
    labels_r[101] = "Right Spinal nucleus of the trigeminal"
    labels_r[102] = "Right Inferior olivary complex"
    labels_r[103] = "Right Cerebellar Cortex"
    labels_r[104] = "Right Ansiform lobule"
    labels_r[105] = "Right Cerebellar Nuclei"
    labels = np.array(labels_r + [s.replace("Right ", "Left ") for s in labels_r], dtype="<U128")
    centres = rng.uniform(-5.0, 5.0, size=(2 * hemi, 3))
    centres[:hemi, 0] = np.abs(centres[:hemi, 0])
    centres[hemi:, 0] = -np.abs(centres[hemi:, 0])
    dist = np.linalg.norm(centres[:, None, :] - centres[None, :, :], axis=-1)
    weights = np.exp(-dist / 3.5) * rng.uniform(0.05, 1.0, size=dist.shape)
    np.fill_diagonal(weights, 0.0)
    tract_lengths = np.maximum(dist * 2.5, 0.5)
    np.fill_diagonal(tract_lengths, 0.0)
    inds = {
        "crtx": np.array(list(range(0, 43)) + list(range(106, 149)), dtype=int),
        "thalspec": np.array(list(range(43, 86)) + list(range(149, 192)), dtype=int),
        "thal": np.array([91, 197], dtype=int),
        "m1": np.array([1, 107], dtype=int),
        "m1thal": np.array([44, 150], dtype=int),
        "s1brl": np.array([4, 110], dtype=int),
        "s1brlthal": np.array([47, 153], dtype=int),
        "trigeminal": np.array([101, 207], dtype=int),
        "ponssens": np.array([97, 203], dtype=int),
        "ponsmotor": np.array([98, 204], dtype=int),
        "stn": np.array([93, 199], dtype=int),
        "snr": np.array([95, 201], dtype=int),
        "oliv": np.array([102, 208], dtype=int),
        "cereb_crtx": np.array([103, 209], dtype=int),
        "ansilob": np.array([104, 210], dtype=int),
        "cereb_nuclei": np.array([105, 211], dtype=int),
    }
    return {
        "region_labels": labels,
        "centres": centres,
        "weights": weights,
        "tract_lengths": tract_lengths,
        "inds": inds,
        "major_structs_labels": np.array(["synthetic"] * len(labels)),
        "voxel_count": np.ones(len(labels), dtype=np.int64),
        "source": "synthetic_fallback",
    }


def _load_gambosi_raw(pdir: pathlib.Path) -> Dict[str, object]:
    """Read cached Allen Mouse HDF5 connectome and metadata."""
    import h5py

    if not _ensure_gambosi_files(pdir):
        return _synthetic_gambosi_connectome()
    with h5py.File(pdir / "Connectivity_wavCntrs_TLwav_Benny_2025.h5", "r") as f:
        labels = np.array(f["region_labels"][()]).astype("<U128")
        centres = np.array(f["centres"][()], dtype=np.float64)
        weights = np.array(f["weights"][()], dtype=np.float64)
        tract_lengths = np.array(f["tract_lengths"][()], dtype=np.float64)
    inds_raw = np.load(pdir / "inds_Benny_2025.npy", allow_pickle=True).item()
    inds = {k: np.asarray(v, dtype=int) for k, v in inds_raw.items()}
    return {
        "region_labels": labels,
        "centres": centres,
        "weights": weights,
        "tract_lengths": tract_lengths,
        "inds": inds,
        "major_structs_labels": np.load(pdir / "major_structs_labels_Benny_2025.npy"),
        "voxel_count": np.load(pdir / "voxel_count_Benny_2025.npy"),
        "source": "allen_mouse_gambosi2026",
    }


def _block_mean(mat: np.ndarray, rows: List[int], cols: List[int], drop_diag: bool) -> float:
    """Mean off-diagonal block weight for macro-connectome aggregation."""
    block = mat[np.ix_(rows, cols)]
    if block.size == 0:
        return 0.0
    if drop_diag and rows == cols and len(rows) > 1:
        mask = ~np.eye(len(rows), dtype=bool)
        vals = block[mask]
        return float(vals.mean()) if vals.size else 0.0
    return float(block.mean())


def _build_gambosi_macro_connectome(weights: np.ndarray, hemi_offset: int = 106) -> Dict[str, object]:
    """Aggregate 212-ROI connectome into 28 bilateral macro-areas (R then L)."""
    names = list(GAMBOSI_MACRO_GROUPS.keys())
    colors = [GAMBOSI_MACRO_GROUPS[n]["color"] for n in names]
    ids_r = [list(GAMBOSI_MACRO_GROUPS[n]["id"]) for n in names]
    ids_l = [[i + hemi_offset for i in grp] for grp in ids_r]
    g = len(names)
    rr = np.zeros((g, g), dtype=np.float64)
    rl = np.zeros((g, g), dtype=np.float64)
    lr = np.zeros((g, g), dtype=np.float64)
    ll = np.zeros((g, g), dtype=np.float64)
    for i in range(g):
        for j in range(g):
            rr[i, j] = _block_mean(weights, ids_r[i], ids_r[j], drop_diag=(i == j))
            rl[i, j] = _block_mean(weights, ids_r[i], ids_l[j], drop_diag=False)
            lr[i, j] = _block_mean(weights, ids_l[i], ids_r[j], drop_diag=False)
            ll[i, j] = _block_mean(weights, ids_l[i], ids_l[j], drop_diag=(i == j))
    rr = 0.5 * (rr + rr.T)
    ll = 0.5 * (ll + ll.T)
    macro_2hemi = np.block([[rr, rl], [lr, ll]])
    labels_2hemi = [f"{n} (R)" for n in names] + [f"{n} (L)" for n in names]
    group_ids_bilateral = {
        n: np.array(ids_r[k] + ids_l[k], dtype=int) for k, n in enumerate(names)
    }
    return {
        "macro_weights": macro_2hemi,
        "macro_labels": labels_2hemi,
        "macro_base_labels": names,
        "macro_colors": colors + colors,
        "macro_base_colors": {n: GAMBOSI_MACRO_GROUPS[n]["color"] for n in names},
        "group_ids_bilateral": group_ids_bilateral,
    }


def load_gambosi2026_mouse_connectome(
    target_dir: pathlib.Path | None = None,
    thal_crtx_fix: str = "wd",
    speed: float = 3.0,
    dt: float = 0.1,
    tau_ct: float = 20.0,
) -> Dict[str, object]:
    """Load & preprocess the 212-ROI Allen Mouse connectome from Gambosi et al. (2026).

    Applies the exact log-transform, 99th-percentile normalization, subcortical/thalamic
    pruning, and optional ``thal_crtx_fix="wd"`` thalamocortical clamping used in
    ``multiarea_PD_tvb/tvb_scripts/tvb_script.py``.
    """
    pdir = pathlib.Path(target_dir) if target_dir is not None else cache_dir("gambosi2026")
    raw = _load_gambosi_raw(pdir)
    labels = raw["region_labels"]
    n_reg = len(labels)
    inds = dict(raw["inds"])

    # Exact logprocess_weights + build_connectivity preprocessing
    w = np.asarray(raw["weights"], dtype=np.float64).copy()
    w[~np.isfinite(w)] = 0.0
    wp = w > 0.0
    if np.any(wp):
        w[wp] = np.log((w[wp] / w[wp].min()) * np.e)
    w[~wp] = 0.0
    p99 = float(np.percentile(w, 99))
    if p99 > 0.0:
        w /= p99

    tl = np.maximum(speed * dt, np.asarray(raw["tract_lengths"], dtype=np.float64).copy())
    np.fill_diagonal(w, 0.0)

    # Extra index sets (exact match to tvb_script.py)
    all_idx = np.arange(n_reg, dtype=int)
    inds["subcrtx"] = np.delete(all_idx, inds["crtx"])
    is_thalspec = np.zeros(n_reg, dtype=bool)
    is_thalspec[inds["thalspec"]] = True
    is_crtx = np.zeros(n_reg, dtype=bool)
    is_crtx[inds["crtx"]] = True
    inds["subcrtx_not_thalspec"] = np.where(~is_crtx & ~is_thalspec)[0]
    inds["striatum"] = np.array([89, 195], dtype=int)
    inds["pallidum"] = np.array([90, 196], dtype=int)
    inds["snr"] = np.array([95, 201], dtype=int)
    inds["stn"] = np.array([93, 199], dtype=int)
    inds["ponsmotor"] = np.array([98, 204], dtype=int)
    inds["ponssens"] = np.array([97, 203], dtype=int)

    # Prune nonspecific subcortex <-> specific thalamus except trigeminal->s1brlthal and cereb_nuclei->m1thal
    sb_nt = inds["subcrtx_not_thalspec"]
    th_sp = inds["thalspec"]
    keep_trig = w[inds["s1brlthal"], inds["trigeminal"]].copy()
    keep_dcn = w[inds["m1thal"], inds["cereb_nuclei"]].copy()
    w[np.ix_(sb_nt, th_sp)] = 0.0
    w[np.ix_(th_sp, sb_nt)] = 0.0
    w[inds["s1brlthal"], inds["trigeminal"]] = keep_trig
    w[inds["m1thal"], inds["cereb_nuclei"]] = keep_dcn

    if thal_crtx_fix and "w" in thal_crtx_fix:
        w[inds["crtx"], inds["thalspec"]] = 1.0
        w[inds["thalspec"], inds["crtx"]] = 1.0
    if thal_crtx_fix and "d" in thal_crtx_fix:
        ct_len = speed * tau_ct
        tl[inds["crtx"], inds["thalspec"]] = ct_len
        tl[inds["thalspec"], inds["crtx"]] = ct_len

    macro = _build_gambosi_macro_connectome(w, hemi_offset=n_reg // 2)
    return {
        "weights": w,
        "weights_raw": np.asarray(raw["weights"], dtype=np.float64),
        "tract_lengths": tl,
        "centres": raw["centres"],
        "region_labels": labels,
        "inds": inds,
        "is_cortical": is_crtx,
        "is_thalspec": is_thalspec,
        "speed": float(speed),
        "dt": float(dt),
        "tau_ct": float(tau_ct),
        "source": raw["source"],
        **macro,
    }


_GEMINIANI_RAW_BASE = (
    "https://raw.githubusercontent.com/virtual-twin/"
    "tvb-multiscale-rising-net/main/rising_net/data/"
)
_GEMINIANI_FILES = (
    "Connectivity_wavCntrs_TLwav_SummedSubcortical_Thals.h5",
    "inds_SummedSubcortical_Thals.npy",
    "major_structs_labels_SummedSubcortical_Thals.npy",
    "voxel_count_SummedSubcortical_Thals.npy",
    "popa2013/COH.npy",
    "popa2013/PSD_M1.npy",
    "popa2013/PSD_S1.npy",
    "popa2013/barplot_PSDbands.csv",
)
_GEMINIANI_PATHWAY_GAINS = {
    "TRIG_GAIN": 60.0,
    "MEDULLA_GAIN": 60.0,
    "CEREB_GAIN": 60.0,
    "TRIGS1_GAIN": 1.0,
    "MEDULLAS1_GAIN": 1.0,
    "CNS1_GAIN": 20.0,
    "CNM1_GAIN": 20.0,
    "CNM1S1_GAIN": 0.5,
    "M1S1_GAIN": 1.0,
    "M1FACIAL_GAIN": 0.5,
    "FACIALTRIG_GAIN": 1.0,
    "WHISKERS_GAIN": 60.0,
}


def _parse_popa2013_bands(csv_path: pathlib.Path) -> Dict[str, Dict[str, float]]:
    """Parse ``popa2013/barplot_PSDbands.csv`` into mean/std dicts per condition."""
    import csv

    bands: Dict[str, Dict[str, float]] = {"control": {}, "muscimol": {}}
    with csv_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    for row in rows[2:]:
        if len(row) < 6 or not row[0].strip():
            continue
        name = row[0].strip().lower()
        bands["control"][name] = float(row[1])
        bands["control"][f"{name}_std"] = float(row[2])
        bands["muscimol"][name] = float(row[4])
        bands["muscimol"][f"{name}_std"] = float(row[5])
    return bands


def _synthetic_geminiani_raw() -> Dict[str, object]:
    """Deterministic offline fallback matching the 212-ROI mouse + Popa 2013 schema."""
    rng = np.random.default_rng(2026)
    n_reg = 212
    w = rng.lognormal(mean=-2.0, sigma=1.1, size=(n_reg, n_reg))
    np.fill_diagonal(w, 0.0)
    tl = rng.uniform(3.0, 28.0, size=(n_reg, n_reg))
    np.fill_diagonal(tl, 0.0)
    labels = np.array([f"ROI_{i}" for i in range(n_reg)], dtype="<U128")
    inds = {
        "crtx": np.concatenate([np.arange(0, 43), np.arange(106, 149)]),
        "thalspec": np.concatenate([np.arange(43, 86), np.arange(149, 192)]),
        "m1": np.array([1, 107]),
        "s1brl": np.array([4, 110]),
        "m1thal": np.array([44, 150]),
        "s1brlthal": np.array([47, 153]),
        "ponssens": np.array([95, 201]),
        "ponssens_trigeminal": np.array([96, 202]),
        "ponsmotor": np.array([97, 203]),
        "trigeminal": np.array([100, 206]),
        "facial": np.array([101, 207]),
        "oliv": np.array([102, 208]),
        "cereb_crtx": np.array([103, 209]),
        "ansilob": np.array([104, 210]),
        "cereb_nuclei": np.array([105, 211]),
    }
    freqs_coh = np.arange(5.0, 48.0, 1.0)
    coh_ctrl = 0.085 + 0.11 * np.exp(-0.5 * ((freqs_coh - 8.0) / 2.2) ** 2)
    coh_musc = 0.039 + 0.10 * np.exp(-0.5 * ((freqs_coh - 8.5) / 2.2) ** 2)
    f_psd = np.linspace(0.5, 47.5, 110)
    psd_m1 = np.column_stack([f_psd, 300.0 / (1.0 + f_psd ** 1.4) + 18.0 * np.exp(-0.5 * ((f_psd - 7.5) / 1.0) ** 2)])
    psd_s1 = np.column_stack([f_psd, 220.0 / (1.0 + f_psd ** 1.4) + 14.0 * np.exp(-0.5 * ((f_psd - 7.5) / 1.0) ** 2)])
    bands = {
        "control": {"delta": 0.612, "delta_std": 0.06, "theta": 0.241, "theta_std": 0.03,
                    "beta": 0.089, "beta_std": 0.015, "gamma": 0.044, "gamma_std": 0.019},
        "muscimol": {"delta": 0.660, "delta_std": 0.053, "theta": 0.223, "theta_std": 0.018,
                     "beta": 0.077, "beta_std": 0.009, "gamma": 0.047, "gamma_std": 0.011},
    }
    return {
        "weights": w,
        "tract_lengths": tl,
        "centres": rng.uniform(-5.0, 5.0, size=(n_reg, 3)),
        "region_labels": labels,
        "major_structs": labels.copy(),
        "voxel_count": np.ones(n_reg, dtype=np.float64),
        "inds": inds,
        "popa2013": {
            "freqs_coh": freqs_coh,
            "coh_control": coh_ctrl,
            "coh_muscimol": coh_musc,
            "psd_m1": psd_m1,
            "psd_s1": psd_s1,
            "psd_bands": bands,
        },
        "source": "synthetic_fallback",
    }


def _download_geminiani_files(pdir: pathlib.Path) -> bool:
    """Ensure all Geminiani et al. (2026) / Popa (2013) files exist in ``pdir``."""
    if all((pdir / rel).is_file() for rel in _GEMINIANI_FILES):
        return True
    pdir.mkdir(parents=True, exist_ok=True)
    for rel in _GEMINIANI_FILES:
        dst = pdir / rel
        if dst.is_file():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            ensure_file(f"{_GEMINIANI_RAW_BASE}{rel}", dst)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            warnings.warn(f"Failed to download Geminiani file {rel!r}: {exc}; using synthetic fallback.", RuntimeWarning)
            return False
    return True


def _load_geminiani_raw(pdir: pathlib.Path) -> Dict[str, object]:
    """Load raw rising_net connectome + Popa (2013) targets from cache or GitHub."""
    if not _download_geminiani_files(pdir):
        return _synthetic_geminiani_raw()
    import h5py

    h5_path = pdir / "Connectivity_wavCntrs_TLwav_SummedSubcortical_Thals.h5"
    with h5py.File(h5_path, "r") as fh:
        labels = np.array(fh["region_labels"][()]).astype("<U128")
        weights = np.array(fh["weights"][()], dtype=np.float64)
        tract_lengths = np.array(fh["tract_lengths"][()], dtype=np.float64)
        centres = np.array(fh["centres"][()], dtype=np.float64)
    inds_raw = np.load(pdir / "inds_SummedSubcortical_Thals.npy", allow_pickle=True).item()
    inds = {k: np.array(v, dtype=int, copy=True) for k, v in inds_raw.items()}
    if inds["ponssens"].size >= 4:
        inds["ponssens"] = inds["ponssens"][[0, 2]]
    major = np.load(pdir / "major_structs_labels_SummedSubcortical_Thals.npy")
    voxels = np.load(pdir / "voxel_count_SummedSubcortical_Thals.npy")
    coh = np.load(pdir / "popa2013/COH.npy")
    psd_m1 = np.load(pdir / "popa2013/PSD_M1.npy")
    psd_s1 = np.load(pdir / "popa2013/PSD_S1.npy")
    bands = _parse_popa2013_bands(pdir / "popa2013/barplot_PSDbands.csv")
    return {
        "weights": weights,
        "tract_lengths": tract_lengths,
        "centres": centres,
        "region_labels": labels,
        "major_structs": major,
        "voxel_count": voxels,
        "inds": inds,
        "popa2013": {
            "freqs_coh": np.arange(5.0, 48.0, 1.0),
            "coh_control": np.asarray(coh[0], dtype=np.float64),
            "coh_muscimol": np.asarray(coh[1], dtype=np.float64),
            "psd_m1": np.asarray(psd_m1, dtype=np.float64),
            "psd_s1": np.asarray(psd_s1, dtype=np.float64),
            "psd_bands": bands,
        },
        "source": "virtual-twin/tvb-multiscale-rising-net + Popa2013",
    }


def _insert_whiskers_214(raw: Dict[str, object]) -> Tuple[Dict[str, object], Dict[str, np.ndarray]]:
    """Insert bilateral Whiskers nodes into the 212-ROI connectome (exact tvb_script.py)."""
    n_orig = len(raw["region_labels"])
    half = n_orig // 2

    def _ins1(arr: np.ndarray, vals: Sequence[object]) -> np.ndarray:
        out = np.insert(arr, half, vals[0], axis=0)
        return np.insert(out, n_orig + 1, vals[1], axis=0)

    def _ins2(arr: np.ndarray, vals: Sequence[float]) -> np.ndarray:
        out = _ins1(arr, vals)
        out = np.insert(out, half, vals[0], axis=1)
        return np.insert(out, n_orig + 1, vals[1], axis=1)

    inds = {k: np.array(v, dtype=int, copy=True) for k, v in raw["inds"].items()}
    for val in inds.values():
        val[val >= half] = val[val >= half] + 1
    inds["whiskers"] = np.array([half, n_orig + 1], dtype=int)
    inds["medulla"] = inds["ponssens_trigeminal"].copy()

    w = _ins2(raw["weights"], [0.0, 0.0])
    w[inds["whiskers"], inds["facial"]] = 1.0
    tl = _ins2(raw["tract_lengths"], [0.0, 0.0])
    labels = _ins1(raw["region_labels"], ["Right Whiskers", "Left Whiskers"])
    centres = _ins1(raw["centres"], [np.zeros(3), np.zeros(3)])
    centres[inds["whiskers"]] = 0.5 * (centres[inds["facial"]] + centres[inds["trigeminal"]])
    out = {
        "weights": w,
        "tract_lengths": tl,
        "centres": centres,
        "region_labels": labels,
        "major_structs": _ins1(raw["major_structs"], ["Right Whiskers", "Left Whiskers"]),
        "voxel_count": _ins1(raw["voxel_count"], [0.0, 0.0]),
    }
    return out, inds


def _wire_geminiani_pathways(
    w: np.ndarray, inds: Dict[str, np.ndarray], gains: Dict[str, float]
) -> np.ndarray:
    """Apply contralateral sensorimotor pruning & pathway gains (tvb_script.py)."""
    n_reg = w.shape[0]
    is_crtx = np.zeros(n_reg, dtype=bool)
    is_crtx[inds["crtx"]] = True
    is_thal = np.zeros(n_reg, dtype=bool)
    is_thal[inds["thalspec"]] = True
    is_whisk = np.zeros(n_reg, dtype=bool)
    is_whisk[inds["whiskers"]] = True
    sb_nt = np.where(~is_crtx & ~is_thal & ~is_whisk)[0]

    # Contralateral crossings (TASK_LATERALITY = -1)
    trig_c = inds["trigeminal"][::-1]
    med_c = inds["ponssens_trigeminal"][::-1]
    cn_c = inds["cereb_nuclei"][::-1]
    keep_ts = w[inds["s1brlthal"], trig_c].copy()
    keep_ms = w[inds["s1brlthal"], med_c].copy()
    keep_cm = w[inds["m1thal"], cn_c].copy()
    keep_cs = w[inds["s1brlthal"], cn_c].copy()

    w[np.ix_(sb_nt, inds["thalspec"])] = 0.0
    w[np.ix_(inds["thalspec"], sb_nt)] = 0.0
    # Paired 1-to-1 specific thalamocortical relay loops (matching load_gambosi2026_mouse_connectome).
    if len(inds["crtx"]) == len(inds["thalspec"]):
        w[inds["crtx"], inds["thalspec"]] = 1.0
        w[inds["thalspec"], inds["crtx"]] = 1.0
    else:
        w[np.ix_(inds["crtx"], inds["thalspec"])] = 1.0
        w[np.ix_(inds["thalspec"], inds["crtx"])] = 1.0
    w[inds["whiskers"], inds["facial"]] = gains["WHISKERS_GAIN"] / 60.0
    w[inds["trigeminal"], inds["whiskers"]] = 1.0
    w[inds["s1brlthal"], trig_c] = np.maximum(keep_ts, 0.5) * gains["TRIGS1_GAIN"]
    w[inds["s1brlthal"], med_c] = np.maximum(keep_ms, 0.5) * gains["MEDULLAS1_GAIN"]
    w[inds["m1thal"], cn_c] = np.maximum(keep_cm, 0.5) * (gains["CNM1_GAIN"] / 20.0)
    w[inds["s1brlthal"], cn_c] = np.maximum(keep_cs, 0.5) * (gains["CNS1_GAIN"] / 20.0)
    w[inds["facial"], inds["m1"]] = np.maximum(w[inds["facial"], inds["m1"]], 0.5) * gains["M1FACIAL_GAIN"]
    w[inds["s1brl"], inds["m1"]] = np.maximum(w[inds["s1brl"], inds["m1"]], 0.5) * gains["M1S1_GAIN"]
    w[inds["m1"], inds["s1brl"]] = np.maximum(w[inds["m1"], inds["s1brl"]], 0.5) * gains["M1S1_GAIN"]
    return w


def load_geminiani2026_dataset(
    target_dir: pathlib.Path | str | None = None,
    speed: float = 3.0,
    dt: float = 0.1,
) -> Dict[str, object]:
    """Load the 214-ROI Allen Mouse + Whiskers connectome & Popa (2013) empirical data.

    Follows the exact ``rising_net/scripts/tvb_script.py`` pipeline: insert bilateral
    ``Whiskers`` nodes (212 -> 214 ROIs), log-transform positive weights, normalize by
    the 99th percentile, clamp specific thalamocortical weights to 1.0, and retain
    contralateral trigemino-/medullo-/cerebello-thalamic sensorimotor relays.
    """
    pdir = pathlib.Path(target_dir) if target_dir is not None else cache_dir("geminiani2026")
    raw = _load_geminiani_raw(pdir)
    conn, inds = _insert_whiskers_214(raw)

    w = np.asarray(conn["weights"], dtype=np.float64).copy()
    w[~np.isfinite(w)] = 0.0
    wp = w > 0.0
    if np.any(wp):
        w[wp] = np.log((w[wp] / w[wp].min()) * np.e)
    w[~wp] = 0.0
    p99 = float(np.percentile(w, 99))
    if p99 > 0.0:
        w /= p99
    np.fill_diagonal(w, 0.0)
    w = _wire_geminiani_pathways(w, inds, _GEMINIANI_PATHWAY_GAINS)
    tl = np.maximum(speed * dt, np.asarray(conn["tract_lengths"], dtype=np.float64).copy())

    n_reg = len(conn["region_labels"])
    is_crtx = np.zeros(n_reg, dtype=bool)
    is_crtx[inds["crtx"]] = True
    is_thal = np.zeros(n_reg, dtype=bool)
    is_thal[inds["thalspec"]] = True
    is_whisk = np.zeros(n_reg, dtype=bool)
    is_whisk[inds["whiskers"]] = True
    return {
        "weights": w,
        "tract_lengths": tl,
        "centres": conn["centres"],
        "region_labels": conn["region_labels"],
        "major_structs": conn["major_structs"],
        "voxel_count": conn["voxel_count"],
        "inds": inds,
        "is_cortical": is_crtx,
        "is_thalspec": is_thal,
        "is_whiskers": is_whisk,
        "pathway_gains": dict(_GEMINIANI_PATHWAY_GAINS),
        "speed": float(speed),
        "dt": float(dt),
        "popa2013": raw["popa2013"],
        "source": raw["source"],
    }


_MARTIN2026_SC_URL = (
    "https://raw.githubusercontent.com/neich/tvb-root-cpp/main/Data_Raw/Human_66.npz"
)


def _subdivide_sc(base_sc: np.ndarray, n_target: int, seed: int = 2026) -> np.ndarray:
    """Build a deterministic ``(n_target, n_target)`` human-scale SC from a base matrix."""
    rng = np.random.default_rng(seed)
    n_base = base_sc.shape[0]
    parent = np.floor(np.arange(n_target) * (n_base / float(n_target))).astype(int)
    parent = np.clip(parent, 0, n_base - 1)
    sc = base_sc[np.ix_(parent, parent)].astype(np.float64).copy()
    mask = rng.uniform(0.0, 1.0, size=(n_target, n_target)) < 0.35
    mask = np.triu(mask, k=1)
    mask = mask | mask.T
    sc *= mask
    jitter = rng.uniform(0.85, 1.15, size=(n_target, n_target))
    jitter = 0.5 * (jitter + jitter.T)
    sc *= jitter
    np.fill_diagonal(sc, 0.0)
    mx = float(np.max(sc))
    return sc / mx * 0.2 if mx > 0.0 else sc


def _make_5ht2a_map(n_reg: int, seed: int = 2026) -> np.ndarray:
    """Smooth posterior-to-sensorimotor cortical 5-HT2A proxy map in ``[0, 1]``."""
    rng = np.random.default_rng(seed)
    half = n_reg // 2
    idx = np.linspace(0.0, 1.0, half)
    base_hemi = 0.55 + 0.30 * np.cos(2.0 * np.pi * (idx - 0.15)) + 0.12 * rng.normal(size=half)
    vec = np.concatenate([base_hemi, base_hemi])
    if vec.size < n_reg:
        vec = np.concatenate([vec, [float(np.mean(vec))]])
    vec = np.clip(vec, 0.05, None)
    return vec / float(np.max(vec))


def _load_human66_sc(pdir: pathlib.Path) -> Tuple[np.ndarray, str]:
    """Load ``Human_66.npz`` from cache, GitHub raw, or TVB default connectome fallback."""
    dst = pdir / "Human_66.npz"
    if not dst.is_file():
        pdir.mkdir(parents=True, exist_ok=True)
        try:
            ensure_file(_MARTIN2026_SC_URL, dst)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            warnings.warn(f"Failed to download Human_66.npz: {exc}; using TVB default fallback.", RuntimeWarning)
    if dst.is_file():
        with np.load(dst) as npz:
            sc = np.asarray(npz["SC"], dtype=np.float64)
        np.fill_diagonal(sc, 0.0)
        mx = float(np.max(sc))
        return (sc / mx * 0.2 if mx > 0.0 else sc), "neich/tvb-root-cpp Human_66.npz"

    from tvb.datatypes.connectivity import Connectivity

    conn = Connectivity.from_file()
    sc = conn.weights[:66, :66].astype(np.float64).copy()
    np.fill_diagonal(sc, 0.0)
    mx = float(np.max(sc))
    return (sc / mx * 0.2 if mx > 0.0 else sc), "tvb_default_fallback_66"


def load_martin2026_dataset(
    target_dir: pathlib.Path | str | None = None,
) -> Dict[str, object]:
    """Load connectomes for the Martín et al. (2026) ``TVB C++`` comparison demo.

    Returns ``Human_66`` (Hagmann 66-ROI SC from ``neich/tvb-root-cpp``), TVB's built-in
    68/76-ROI human connectome, a deterministic 379-ROI Julich-scale connectome for
    Tables 1-2 / Figs. 4 & 6a benchmarks, and a normalized ``5-HT2A`` receptor map proxy.
    """
    from tvb.datatypes.connectivity import Connectivity

    pdir = pathlib.Path(target_dir) if target_dir is not None else cache_dir("martin2026")
    sc_66, source_66 = _load_human66_sc(pdir)

    try:
        conn_68 = Connectivity.from_file("connectivity_68.zip")
    except Exception:
        conn_68 = Connectivity.from_file()
    sc_68 = np.asarray(conn_68.weights, dtype=np.float64).copy()
    np.fill_diagonal(sc_68, 0.0)
    if float(np.max(sc_68)) > 0.0:
        sc_68 = sc_68 / float(np.max(sc_68)) * 0.2
    tl_68 = np.asarray(conn_68.tract_lengths, dtype=np.float64).copy()

    sc_379 = _subdivide_sc(sc_66, 379, seed=2026)
    return {
        "sc_66": sc_66,
        "sc_68": sc_68,
        "tl_68": tl_68,
        "sc_379": sc_379,
        "receptor_5ht2a_66": _make_5ht2a_map(sc_66.shape[0], seed=2026),
        "n_68": int(sc_68.shape[0]),
        "source_66": source_66,
    }


_HOFSAEHS_PYTEPFIT_BASE = (
    "https://raw.githubusercontent.com/GriffithsLab/PyTepFit/HEAD/data/"
)
_HOFSAEHS_STIM_URL = (
    "https://drive.google.com/uc?export=download&id=1XNlaE_fN1JtD0fACD--UgwXmrTQtfT4Y"
)
_HOFSAEHS_STIM_IDX = (19, 22, 23, 33, 44)
_HOFSAEHS_STIM_VALS = (0.00823931, 0.76388556, 0.39933604, 0.13352703, 0.01540833)
_HOFSAEHS_FILES = (
    ("Schaefer2018_200Parcels_7Networks_count.csv", f"{_HOFSAEHS_PYTEPFIT_BASE}Schaefer2018_200Parcels_7Networks_count.csv"),
    ("Schaefer2018_200Parcels_7Networks_distance.csv", f"{_HOFSAEHS_PYTEPFIT_BASE}Schaefer2018_200Parcels_7Networks_distance.csv"),
    ("leadfield.npy", f"{_HOFSAEHS_PYTEPFIT_BASE}leadfield"),
    ("only_high_trial.mat", f"{_HOFSAEHS_PYTEPFIT_BASE}only_high_trial.mat"),
)


def _fallback_hofsaehs_stim_weights(n_regions: int = 200) -> np.ndarray:
    """Exact 5-parcel left-M1 SimNIBS stimulation weight fallback (TMS_MDD)."""
    sw = np.zeros(n_regions, dtype=np.float64)
    for idx, val in zip(_HOFSAEHS_STIM_IDX, _HOFSAEHS_STIM_VALS):
        if idx < n_regions:
            sw[idx] = val
    return sw


def _download_hofsaehs_files(pdir: pathlib.Path) -> bool:
    """Download PyTepFit / Biabani & Rogasch (2019) assets into ``pdir``."""
    pdir.mkdir(parents=True, exist_ok=True)
    for fname, url in _HOFSAEHS_FILES:
        dst = pdir / fname
        if dst.is_file():
            continue
        try:
            ensure_file(url, dst)
        except Exception:
            return False
    stim_dst = pdir / "stim_weights.npy"
    if not stim_dst.is_file():
        try:
            ensure_file(_HOFSAEHS_STIM_URL, stim_dst)
        except Exception:
            np.save(stim_dst, _fallback_hofsaehs_stim_weights(200))
    return True


def _preprocess_hofsaehs_sc(sc_raw: np.ndarray, keep_pct: float = 88.0) -> Tuple[np.ndarray, np.ndarray]:
    """Symmetrize, log-transform, Frobenius-normalize SC and extract sparse backbone."""
    sym = 0.5 * (np.asarray(sc_raw, dtype=np.float64) + np.asarray(sc_raw, dtype=np.float64).T)
    np.fill_diagonal(sym, 0.0)
    logged = np.log1p(np.maximum(sym, 0.0))
    norm = float(np.linalg.norm(logged))
    sc_norm = logged / norm if norm > 0.0 else logged
    pos = sc_norm[sc_norm > 0.0]
    if pos.size == 0:
        return sc_norm, sc_norm.copy()
    thr = float(np.percentile(pos, keep_pct))
    sc_sp = np.where(sc_norm >= thr, sc_norm, 0.0)
    np.fill_diagonal(sc_sp, 0.0)
    norm_sp = float(np.linalg.norm(sc_sp))
    sc_sparse = sc_sp / norm_sp if norm_sp > 0.0 else sc_sp
    return sc_norm, sc_sparse


def _synthetic_hofsaehs2026_dataset() -> Dict[str, object]:
    """Deterministic offline fallback matching the Schaefer-200 / 62-ch EEG schema."""
    rng = np.random.default_rng(2026)
    n_reg, n_ch, n_sub, n_t = 200, 62, 20, 2000
    coords = rng.uniform(-70.0, 70.0, size=(n_reg, 3))
    dist = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    np.fill_diagonal(dist, 0.0)
    sc_raw = np.exp(-dist / 45.0) * rng.uniform(0.0, 50.0, size=(n_reg, n_reg))
    sc_norm, sc_sparse = _preprocess_hofsaehs_sc(sc_raw, keep_pct=88.0)
    leadfield = rng.normal(0.0, 0.15, size=(n_ch, n_reg))
    stim_weights = _fallback_hofsaehs_stim_weights(n_reg)
    t_ms = np.arange(n_t, dtype=np.float64) - 1000.0
    post = np.maximum(t_ms, 0.0)
    env = np.where(t_ms > 0.0, np.exp(-post / 95.0), 0.0)
    wave = (
        -1.8 * np.exp(-0.5 * ((post - 45.0) / 8.0) ** 2)
        + 2.4 * np.exp(-0.5 * ((post - 62.0) / 10.0) ** 2)
        - 3.5 * np.exp(-0.5 * ((post - 102.0) / 16.0) ** 2)
        + 4.2 * np.exp(-0.5 * ((post - 185.0) / 28.0) ** 2)
    ) * env
    spatial = rng.normal(0.0, 1.0, size=(n_sub, n_ch, 1))
    teps = spatial * wave[None, None, :] + rng.normal(0.0, 0.25, size=(n_sub, n_ch, n_t))
    return {
        "sc_raw": sc_raw,
        "sc_norm": sc_norm,
        "sc_sparse": sc_sparse,
        "tract_lengths": dist,
        "leadfield": leadfield,
        "stim_weights": stim_weights,
        "stim_indices": np.array(_HOFSAEHS_STIM_IDX, dtype=np.int32),
        "teps": teps,
        "n_subjects": n_sub,
        "n_channels": n_ch,
        "n_regions": n_reg,
        "source": "synthetic_fallback",
    }


def load_hofsaehs2026_dataset(
    target_dir: pathlib.Path | str | None = None,
) -> Dict[str, object]:
    """Load Schaefer-200 HCP-400 SC, 62-ch EEG leadfield, M1 TMS weights, and TEPs.

    Sources the open-access mirror in ``GriffithsLab/PyTepFit`` (Momi et al., 2023,
    *eLife* 12:e83232, MIT license), which redistributes the processed 20-subject
    Biabani & Rogasch (2019) single-pulse left-M1 120% RMT TMS-EEG dataset
    (``only_high_trial.mat``, shape ``(20, 62, 2000)`` at 1 kHz, pulse at sample 1000).
    """
    import scipy.io

    pdir = pathlib.Path(target_dir) if target_dir is not None else cache_dir("hofsaehs2026")
    if not _download_hofsaehs_files(pdir):
        return _synthetic_hofsaehs2026_dataset()

    sc_raw = np.loadtxt(pdir / "Schaefer2018_200Parcels_7Networks_count.csv", dtype=np.float64)
    dist = np.loadtxt(pdir / "Schaefer2018_200Parcels_7Networks_distance.csv", dtype=np.float64)
    leadfield = np.load(pdir / "leadfield.npy", allow_pickle=True).astype(np.float64)
    stim_path = pdir / "stim_weights.npy"
    stim_weights = (
        np.load(stim_path, allow_pickle=True).astype(np.float64).ravel()
        if stim_path.is_file()
        else _fallback_hofsaehs_stim_weights(sc_raw.shape[0])
    )
    teps = np.asarray(
        scipy.io.loadmat(pdir / "only_high_trial.mat")["only_high_trial"],
        dtype=np.float64,
    )
    sc_norm, sc_sparse = _preprocess_hofsaehs_sc(sc_raw, keep_pct=88.0)
    stim_indices = np.where(np.abs(stim_weights) > 0.0)[0].astype(np.int32)
    return {
        "sc_raw": sc_raw,
        "sc_norm": sc_norm,
        "sc_sparse": sc_sparse,
        "tract_lengths": dist,
        "leadfield": leadfield,
        "stim_weights": stim_weights,
        "stim_indices": stim_indices,
        "teps": teps,
        "n_subjects": int(teps.shape[0]),
        "n_channels": int(teps.shape[1]),
        "n_regions": int(sc_raw.shape[0]),
        "source": "GriffithsLab/PyTepFit (Biabani & Rogasch 2019 + HCP-400 Schaefer-200)",
    }


def _render_figure_to_rgb(fig_or_path) -> np.ndarray:
    """Load an image path or render a Matplotlib ``Figure`` without its inner suptitle."""
    from matplotlib.figure import Figure
    from PIL import Image

    if isinstance(fig_or_path, Figure):
        sup = getattr(fig_or_path, "_suptitle", None)
        prev_vis = sup.get_visible() if sup is not None else False
        if sup is not None:
            sup.set_visible(False)
        try:
            fig_or_path.canvas.draw()
            rgba = np.asarray(fig_or_path.canvas.buffer_rgba(), dtype=np.uint8)
            rgb = rgba[..., :3].copy()
        finally:
            if sup is not None:
                sup.set_visible(prev_vis)
        return rgb
    with Image.open(pathlib.Path(fig_or_path)) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def compose_paired_figure(
    ref_img_path,
    repro_fig_or_path,
    out_path=None,
    *,
    ref_title: str = "Manuscript Reference",
    repro_title: str = "TVB Reproduction",
    layout: str = "horizontal",
    figsize: Tuple[float, float] | None = None,
    dpi: int = 130,
):
    """Compose a manuscript reference image and TVB reproduction without double suptitles."""
    import matplotlib.pyplot as plt

    ref_rgb = _render_figure_to_rgb(ref_img_path)
    repro_rgb = _render_figure_to_rgb(repro_fig_or_path)
    is_vert = str(layout).strip().lower() in ("vertical", "v", "stacked")
    if figsize is None:
        figsize = (11.5, 9.6) if is_vert else (14.5, 6.2)
    nrows, ncols = (2, 1) if is_vert else (1, 2)
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, constrained_layout=True)
    for ax, rgb, title in zip(axes, (ref_rgb, repro_rgb), (ref_title, repro_title)):
        ax.imshow(rgb)
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=6)
        ax.axis("off")
    if out_path is not None:
        out_p = pathlib.Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_p, dpi=dpi, bbox_inches="tight", facecolor="white")
    return fig


def _pcist_select_components(
    sig_tc: np.ndarray,
    t_base: np.ndarray,
    t_resp: np.ndarray,
    max_var: float,
    min_snr: float,
) -> np.ndarray:
    """Return SNR-filtered SVD temporal components ``(n_comp, T)`` for PCIst."""
    centered = sig_tc - sig_tc[:, t_base].mean(axis=1, keepdims=True)
    u_mat, s_vals, vt_mat = np.linalg.svd(centered[:, t_resp], full_matrices=False)
    var = s_vals ** 2
    total_var = float(np.sum(var))
    if total_var <= 1e-18:
        return np.zeros((0, sig_tc.shape[1]), dtype=np.float64)
    cum = np.cumsum(var) / total_var
    n_keep = int(np.searchsorted(cum, float(max_var))) + 1
    n_keep = min(n_keep, u_mat.shape[1])
    proj = u_mat[:, :n_keep].T @ centered
    rms_base = np.sqrt(np.mean(proj[:, t_base] ** 2, axis=1) + 1e-18)
    rms_resp = np.sqrt(np.mean(proj[:, t_resp] ** 2, axis=1) + 1e-18)
    snr = rms_resp / rms_base
    return proj[snr > float(min_snr)]


def _pcist_component_delta(
    comp: np.ndarray,
    t_base: np.ndarray,
    t_resp: np.ndarray,
    k: float,
    n_steps: int,
) -> float:
    """Compute max state-transition difference ``max_eps(N_resp - k * N_base)`` for 1 component."""
    def _dist(seg: np.ndarray) -> np.ndarray:
        return np.abs(seg[:, None] - seg[None, :])

    d_base = _dist(comp[t_base])
    d_resp = _dist(comp[t_resp])
    max_d = float(max(np.max(d_resp), np.max(d_base), 1e-12))
    eps_grid = np.linspace(0.0, max_d, max(8, int(n_steps)))
    n_b = max(1, int(t_base.size))
    n_r = max(1, int(t_resp.size))
    best = 0.0
    for eps in eps_grid:
        mb = (d_base <= eps).astype(np.int8)
        mr = (d_resp <= eps).astype(np.int8)
        tb = float(np.sum(np.abs(np.diff(mb, axis=1)))) / (n_b * n_b)
        tr = float(np.sum(np.abs(np.diff(mr, axis=1)))) / (n_r * n_r)
        val = (tr - float(k) * tb) * n_r
        if val > best:
            best = val
    return best


def compute_pcist_comolatti(
    evoked_ts: np.ndarray,
    baseline_mask: np.ndarray,
    response_mask: np.ndarray,
    *,
    max_var: float = 0.99,
    min_snr: float = 1.1,
    k: float = 1.2,
    n_steps: int = 40,
) -> float:
    """Compute Comolatti et al. (2019) SVD + SNR-filtered state-transition ``PCIst``.

    Parameters
    ----------
    evoked_ts : ndarray, shape ``(T, C)`` or ``(C, T)``
        Trial-averaged evoked signal. If ``baseline_mask.shape[0] == evoked_ts.shape[0]``,
        axis 0 is treated as time; otherwise axis 1 is treated as time.
    baseline_mask, response_mask : bool ndarray of length ``T``
        Masks selecting baseline and post-stimulus response samples.
    """
    arr = np.asarray(evoked_ts, dtype=np.float64)
    b_mask = np.asarray(baseline_mask, dtype=bool)
    r_mask = np.asarray(response_mask, dtype=bool)
    if arr.ndim == 1:
        arr = arr[:, None]
    sig_tc = arr.T if arr.shape[0] == b_mask.size else arr
    t_base = np.flatnonzero(b_mask)
    t_resp = np.flatnonzero(r_mask)
    if t_base.size < 4 or t_resp.size < 4:
        return 0.0
    comps = _pcist_select_components(sig_tc, t_base, t_resp, max_var, min_snr)
    if comps.shape[0] == 0:
        return 0.0
    return float(
        sum(_pcist_component_delta(comps[i], t_base, t_resp, k, n_steps) for i in range(comps.shape[0]))
    )

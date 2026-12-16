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
# This program is free software: you can redistribute it and/or modify it under the
# terms of the GNU General Public License as published by the Free Software Foundation,
# either version 3 of the License, or (at your option) any later version.
# This program is distributed in the hope that it will be useful, but WITHOUT ANY
# WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
# PARTICULAR PURPOSE.  See the GNU General Public License for more details.
# You should have received a copy of the GNU General Public License along with this
# program.  If not, see <http://www.gnu.org/licenses/>.
#
#
#   CITATION:
# When using The Virtual Brain for scientific publications, please cite it as explained here:
# https://www.thevirtualbrain.org/tvb/zwei/neuroscience-publications
#
#

"""Smoke tests for MNE <-> TVB workflows (ERP/ERF, Resting DCM-CSD, Clinical sEEG/VEP, Neural-Field Patch Dipole Fit, Sleep Bifurcation, and Somato ERD-ERS)."""

from __future__ import annotations

import ast
import os
import pathlib
import shutil
import subprocess
import sys

import pytest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[5]
_DEMOS_DIR = _REPO_ROOT / "tvb_documentation" / "demos"
_CSD_DEMOS = (
    ("mne_csd_tvb_flavor.py", "mne_csd_tvb_flavor.png", "JansenRit DCM-CSD fit"),
    ("mne_csd_mne_flavor.py", "mne_csd_mne_flavor.png", "Bayesian Model Comparison"),
)
_ERP_DEMOS = (
    ("mne_erp_tvb_flavor.py", "mne_erp_tvb_flavor.png", "MNE dSPM source localization validation"),
    ("mne_erp_mne_flavor.py", "mne_erp_mne_flavor.png", "Exported MNE SourceEstimates"),
)
_SEEG_DEMOS = (
    ("mne_seeg_tvb_flavor.py", "mne_seeg_tvb_flavor.png", "MNE bipolar sEEG RawArray"),
    ("mne_seeg_mne_flavor.py", "mne_seeg_mne_flavor.png", "Sensor-level C++ adjoint refinement"),
)
_EXTENDED_DEMOS = (
    ("mne_patch_dipole_fit.py", "mne_patch_dipole_fit.png", "=== Part II-A: Matched Moment"),
    ("mne_sleep_bifurcation.py", "mne_sleep_bifurcation.png", "Exact AUTO-2000 bifurcation points:"),
    ("mne_somato_erd_ers.py", "mne_somato_erd_ers.png", "Total demo wall-clock runtime:"),
)
_ALL_DEMOS = _ERP_DEMOS + _CSD_DEMOS + _SEEG_DEMOS + _EXTENDED_DEMOS


def _cached_mne_datasets_present() -> bool:
    """Return True only when EEGBCI S001R01/R02 and fsaverage BEM/src are already cached locally."""
    mne_data = pathlib.Path(os.environ.get("MNE_DATA", pathlib.Path.home() / "mne_data")).expanduser()
    required = (
        mne_data / "MNE-eegbci-data" / "files" / "eegmmidb" / "1.0.0" / "S001" / "S001R01.edf",
        mne_data / "MNE-eegbci-data" / "files" / "eegmmidb" / "1.0.0" / "S001" / "S001R02.edf",
        mne_data / "MNE-fsaverage-data" / "fsaverage" / "bem" / "fsaverage-ico-5-src.fif",
        mne_data / "MNE-fsaverage-data" / "fsaverage" / "bem" / "fsaverage-5120-5120-5120-bem-sol.fif",
    )
    return all(p.is_file() for p in required)


def _cached_sample_dataset_present() -> bool:
    """Return True only when MNE-sample-data evoked, cov, fwd, inv, src, and aparc are cached locally."""
    mne_data = pathlib.Path(os.environ.get("MNE_DATA", pathlib.Path.home() / "mne_data")).expanduser()
    sample_root = mne_data / "MNE-sample-data"
    required = (
        sample_root / "MEG" / "sample" / "sample_audvis-ave.fif",
        sample_root / "MEG" / "sample" / "sample_audvis-cov.fif",
        sample_root / "MEG" / "sample" / "sample_audvis-meg-eeg-oct-6-fwd.fif",
        sample_root / "MEG" / "sample" / "sample_audvis-meg-eeg-oct-6-meg-eeg-inv.fif",
        sample_root / "subjects" / "sample" / "bem" / "sample-oct-6-src.fif",
        sample_root / "subjects" / "sample" / "label" / "lh.aparc.annot",
        sample_root / "subjects" / "sample" / "label" / "rh.aparc.annot",
    )
    return all(p.is_file() for p in required)


def _cached_seeg_datasets_present() -> bool:
    """Return True only when MNE-epilepsy-ecog-data and fsaverage src/aparc are cached locally."""
    mne_data = pathlib.Path(os.environ.get("MNE_DATA", pathlib.Path.home() / "mne_data")).expanduser()
    ieeg_dir = (
        mne_data
        / "MNE-epilepsy-ecog-data"
        / "sub-pt1"
        / "ses-presurgery"
        / "ieeg"
    )
    fs_root = mne_data / "MNE-fsaverage-data" / "fsaverage"
    required = (
        ieeg_dir / "sub-pt1_ses-presurgery_task-ictal_ieeg.vhdr",
        ieeg_dir / "sub-pt1_ses-presurgery_space-fsaverage_electrodes.tsv",
        ieeg_dir / "sub-pt1_ses-presurgery_task-ictal_events.tsv",
        fs_root / "bem" / "fsaverage-ico-5-src.fif",
        fs_root / "label" / "lh.aparc.annot",
        fs_root / "label" / "rh.aparc.annot",
    )
    return all(p.is_file() for p in required)


@pytest.mark.parametrize("script_name,_fig_name,_marker", _ALL_DEMOS)
def test_all_demos_jupytext_structure_and_ast(script_name: str, _fig_name: str, _marker: str):
    script_path = _DEMOS_DIR / script_name
    if not script_path.is_file():
        pytest.skip(f"Demo script not found at {script_path} (non-monorepo install)")
    src = script_path.read_text(encoding="utf-8")
    ast.parse(src, filename=str(script_path))
    assert "# %%" in src
    assert "TVB_DEMO_FIG_DIR" in src
    if script_name == "mne_sleep_bifurcation.py":
        assert "sleep_physionet" in src
    else:
        assert "update_path=False" in src


@pytest.mark.parametrize("script_name,fig_name,expected_output", _CSD_DEMOS)
def test_csd_demo_end_to_end_smoke(
    script_name: str, fig_name: str, expected_output: str, tmp_path: pathlib.Path
):
    pytest.importorskip("mne")
    if script_name == "mne_csd_tvb_flavor.py":
        pytest.importorskip("mne_connectivity")

    script_path = _DEMOS_DIR / script_name
    if not script_path.is_file():
        pytest.skip(f"Demo script not found at {script_path} (non-monorepo install)")
    if not _cached_mne_datasets_present():
        pytest.skip("Cached EEGBCI S001R01/R02 and fsaverage BEM datasets not present locally")

    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    env["TVB_DEMO_FIG_DIR"] = str(tmp_path)

    res = subprocess.run(
        [sys.executable, str(script_path)],
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert res.returncode == 0, (
        f"{script_name} failed (rc={res.returncode}):\n"
        f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    )
    assert expected_output in res.stdout, f"Missing {expected_output!r} in stdout:\n{res.stdout}"

    out_png = tmp_path / fig_name
    assert out_png.is_file() and out_png.stat().st_size > 10_000, (
        f"Expected non-empty diagnostic PNG at {out_png}"
    )


@pytest.mark.parametrize("script_name,fig_name,expected_output", _ERP_DEMOS)
def test_erp_demo_end_to_end_smoke(
    script_name: str, fig_name: str, expected_output: str, tmp_path: pathlib.Path
):
    pytest.importorskip("mne")

    script_path = _DEMOS_DIR / script_name
    if not script_path.is_file():
        pytest.skip(f"Demo script not found at {script_path} (non-monorepo install)")
    if not _cached_sample_dataset_present():
        pytest.skip("Cached MNE-sample-data dataset not present locally")

    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    env["TVB_DEMO_FIG_DIR"] = str(tmp_path)

    res = subprocess.run(
        [sys.executable, str(script_path)],
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert res.returncode == 0, (
        f"{script_name} failed (rc={res.returncode}):\n"
        f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    )
    assert expected_output in res.stdout, f"Missing {expected_output!r} in stdout:\n{res.stdout}"

    out_png = tmp_path / fig_name
    assert out_png.is_file() and out_png.stat().st_size > 10_000, (
        f"Expected non-empty diagnostic PNG at {out_png}"
    )


def test_erp_tvb_demo_cap_absent_fallback_smoke(tmp_path: pathlib.Path):
    """Verify CAP-absent fallback path cleanly executes end-to-end via TVB_CAP_DIR."""
    pytest.importorskip("mne")

    script_path = _DEMOS_DIR / "mne_erp_tvb_flavor.py"
    if not script_path.is_file():
        pytest.skip(f"Demo script not found at {script_path} (non-monorepo install)")
    if not _cached_sample_dataset_present():
        pytest.skip("Cached MNE-sample-data dataset not present locally")

    empty_cap_dir = tmp_path / "empty_cap"
    empty_cap_dir.mkdir()
    fig_dir = tmp_path / "figs"

    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    env["TVB_DEMO_FIG_DIR"] = str(fig_dir)
    env["TVB_CAP_DIR"] = str(empty_cap_dir)

    res = subprocess.run(
        [sys.executable, str(script_path)],
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert res.returncode == 0, (
        f"CAP-absent fallback failed (rc={res.returncode}):\n"
        f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    )
    assert "distance-decaying fallback" in res.stdout, f"Expected fallback mode:\n{res.stdout}"
    assert "MNE dSPM source localization validation" in res.stdout
    out_png = fig_dir / "mne_erp_tvb_flavor.png"
    assert out_png.is_file() and out_png.stat().st_size > 10_000


@pytest.mark.parametrize("script_name,fig_name,expected_output", _SEEG_DEMOS)
def test_seeg_demo_end_to_end_smoke(
    script_name: str, fig_name: str, expected_output: str, tmp_path: pathlib.Path
):
    pytest.importorskip("mne")
    pytest.importorskip("mne_bids")

    script_path = _DEMOS_DIR / script_name
    if not script_path.is_file():
        pytest.skip(f"Demo script not found at {script_path} (non-monorepo install)")
    if not _cached_seeg_datasets_present():
        pytest.skip("Cached MNE-epilepsy-ecog-data and fsaverage datasets not present locally")

    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    env["TVB_DEMO_FIG_DIR"] = str(tmp_path)

    # Isolate posterior cache writes inside tmp_path so pytest never mutates ~/.cache/tvb/cap
    if script_name == "mne_seeg_mne_flavor.py":
        iso_cache = tmp_path / "vep162_synth_ez_posterior.npz"
        default_cache = pathlib.Path.home() / ".cache" / "tvb" / "cap" / "vep162_synth_ez_posterior.npz"
        if default_cache.is_file():
            shutil.copy2(default_cache, iso_cache)
        env["TVB_CAP_POSTERIOR_CACHE"] = str(iso_cache)

    res = subprocess.run(
        [sys.executable, str(script_path)],
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert res.returncode == 0, (
        f"{script_name} failed (rc={res.returncode}):\n"
        f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    )
    assert expected_output in res.stdout, f"Missing {expected_output!r} in stdout:\n{res.stdout}"
    if script_name == "mne_seeg_mne_flavor.py":
        assert "Exported empirical epilepsy_ecog ictal map" in res.stdout, (
            f"Missing empirical epilepsy_ecog export confirmation in stdout:\n{res.stdout}"
        )

    out_png = tmp_path / fig_name
    assert out_png.is_file() and out_png.stat().st_size > 10_000, (
        f"Expected non-empty diagnostic PNG at {out_png}"
    )


def _cached_opm_dataset_present() -> bool:
    mne_data = pathlib.Path(os.environ.get("MNE_DATA", pathlib.Path.home() / "mne_data")).expanduser()
    opm_root = mne_data / "MNE-OPM-data"
    required = (
        opm_root / "MEG" / "OPM" / "OPM_SEF_raw.fif",
        opm_root / "MEG" / "OPM" / "OPM_empty_room_raw.fif",
        opm_root / "MEG" / "OPM" / "OPM_sample-fwd.fif",
        opm_root / "MEG" / "OPM" / "coil_def.dat",
        opm_root / "MEG" / "SQUID" / "SQUID_SEF.fif",
        opm_root / "MEG" / "SQUID" / "SQUID_empty_room.fif",
        opm_root / "MEG" / "SQUID" / "SQUID-trans.fif",
        opm_root / "subjects" / "OPM_sample" / "bem" / "OPM_sample-oct6-src.fif",
        opm_root / "subjects" / "OPM_sample" / "label" / "rh.BA3b_exvivo.label",
    )
    return all(p.is_file() for p in required)


def _cached_sleep_dataset_present() -> bool:
    mne_data = pathlib.Path(os.environ.get("MNE_DATA", pathlib.Path.home() / "mne_data")).expanduser()
    sleep_root = mne_data / "physionet-sleep-data"
    return (
        (sleep_root / "SC4001E0-PSG.edf").is_file()
        and (sleep_root / "SC4001EC-Hypnogram.edf").is_file()
    )


def _cached_somato_dataset_present() -> bool:
    mne_data = pathlib.Path(os.environ.get("MNE_DATA", pathlib.Path.home() / "mne_data")).expanduser()
    som_root = mne_data / "MNE-somato-data"
    required = (
        som_root / "sub-01" / "meg" / "sub-01_task-somato_meg.fif",
        som_root / "derivatives" / "sub-01" / "sub-01_task-somato-fwd.fif",
        som_root / "derivatives" / "freesurfer" / "subjects" / "01" / "label" / "rh.aparc.annot",
    )
    return all(p.is_file() for p in required)


@pytest.mark.parametrize("script_name,fig_name,expected_output", _EXTENDED_DEMOS)
def test_extended_demo_end_to_end_smoke(
    script_name: str, fig_name: str, expected_output: str, tmp_path: pathlib.Path
):
    pytest.importorskip("mne")
    if script_name == "mne_somato_erd_ers.py":
        pytest.importorskip("mne_bids")

    script_path = _DEMOS_DIR / script_name
    if not script_path.is_file():
        pytest.skip(f"Demo script not found at {script_path} (non-monorepo install)")

    if script_name == "mne_patch_dipole_fit.py" and not _cached_opm_dataset_present():
        pytest.skip("Cached MNE-OPM-data dataset not present locally")
    if script_name == "mne_sleep_bifurcation.py" and not _cached_sleep_dataset_present():
        pytest.skip("Cached physionet-sleep-data subject 0 not present locally")
    if script_name == "mne_somato_erd_ers.py" and not _cached_somato_dataset_present():
        pytest.skip("Cached MNE-somato-data BIDS dataset not present locally")

    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    env["TVB_DEMO_FIG_DIR"] = str(tmp_path)

    res = subprocess.run(
        [sys.executable, str(script_path)],
        env=env,
        capture_output=True,
        text=True,
        timeout=240,
    )
    assert res.returncode == 0, (
        f"{script_name} failed (rc={res.returncode}):\n"
        f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    )
    assert expected_output in res.stdout, f"Missing {expected_output!r} in stdout:\n{res.stdout}"

    out_png = tmp_path / fig_name
    assert out_png.is_file() and out_png.stat().st_size > 10_000, (
        f"Expected non-empty diagnostic PNG at {out_png}"
    )

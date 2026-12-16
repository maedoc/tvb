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

"""Pure-JSON structural validation tests for the pedagogical notebooks in ``tvb_documentation/demos/mne/``.

Deliberately requires zero ``mne``, ``nbformat``, or cached datasets so it runs cleanly
in minimal CI environments as well as full ``tvb-library[mne]`` installations.
"""

from __future__ import annotations

import ast
import base64
import json
import pathlib

import pytest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[5]
_MNE_NB_DIR = _REPO_ROOT / "tvb_documentation" / "demos" / "mne"

_EXPECTED_NOTEBOOKS = (
    "01_evoked_erp_meg_eeg.ipynb",
    "02_resting_spectra_dcm_csd.ipynb",
    "03_clinical_seeg_epilepsy_vep.ipynb",
    "04_neural_field_patch_dipole.ipynb",
    "05_sleep_stages_bifurcation.ipynb",
    "06_somatosensory_erd_ers_mosaic.ipynb",
)


def _cell_text(cell: dict) -> str:
    src = cell.get("source", "")
    return "".join(src) if isinstance(src, list) else str(src)


def _strip_cell_magics(code: str) -> str:
    return "\n".join(
        line for line in code.splitlines() if not line.lstrip().startswith("%")
    )


def test_mne_notebooks_readme_and_inventory():
    if not (_REPO_ROOT / "tvb_documentation" / "demos").is_dir():
        pytest.skip("Non-monorepo installation without tvb_documentation/demos")
    actual_nbs = {p.name for p in _MNE_NB_DIR.glob("*.ipynb")}
    assert actual_nbs == set(_EXPECTED_NOTEBOOKS), (
        f"Notebook inventory mismatch: expected {sorted(_EXPECTED_NOTEBOOKS)}, got {sorted(actual_nbs)}"
    )
    readme = _MNE_NB_DIR / "README.md"
    assert readme.is_file(), f"Missing pedagogical notebook README at {readme}"
    text = readme.read_text(encoding="utf-8")
    for nb_name in _EXPECTED_NOTEBOOKS:
        assert nb_name in text, f"{nb_name} missing from {readme}"


@pytest.mark.parametrize("nb_name", _EXPECTED_NOTEBOOKS)
def test_pedagogical_notebook_structure_execution_and_figures(nb_name: str):
    if not (_REPO_ROOT / "tvb_documentation" / "demos").is_dir():
        pytest.skip("Non-monorepo installation without tvb_documentation/demos")

    nb_path = _MNE_NB_DIR / nb_name
    assert nb_path.is_file(), f"Missing pedagogical notebook: {nb_path}"
    assert nb_path.stat().st_size < 2_500_000, f"{nb_name} unexpectedly large ({nb_path.stat().st_size} bytes)"

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb.get("nbformat") == 4, f"{nb_name} must use nbformat 4"
    cells = nb.get("cells", [])
    assert cells, f"{nb_name} has no cells"

    md_cells = [c for c in cells if c.get("cell_type") == "markdown"]
    code_cells = [c for c in cells if c.get("cell_type") == "code"]
    assert len(md_cells) >= 10, f"{nb_name}: expected >= 10 markdown cells, got {len(md_cells)}"
    assert len(code_cells) >= 8, f"{nb_name}: expected >= 8 code cells, got {len(code_cells)}"
    assert all(_cell_text(c).strip() for c in code_cells), f"{nb_name}: contains empty code cell"

    exec_counts = []
    n_png_figures = 0

    for idx, cell in enumerate(code_cells, start=1):
        code = _cell_text(cell)
        lines = code.splitlines()
        assert len(lines) <= 55, (
            f"{nb_name} code cell #{idx} has {len(lines)} lines (> 55 limit for pedagogical brevity)"
        )
        ast.parse(_strip_cell_magics(code), filename=f"{nb_name}#cell{idx}")
        if ".data_path(" in code:
            assert "update_path=False" in code, (
                f"{nb_name} code cell #{idx} calls data_path() without update_path=False"
            )
        for bad_prefix in ("/home/", "/Users/", "/mnt/"):
            assert bad_prefix not in code, f"{nb_name} code cell #{idx} contains machine path {bad_prefix!r}"

        exec_counts.append(cell.get("execution_count"))
        for out in cell.get("outputs", []):
            otype = out.get("output_type")
            assert otype != "error", f"{nb_name} cell #{idx} has error output: {out.get('ename')}: {out.get('evalue')}"
            if otype == "stream":
                assert out.get("name") != "stderr", (
                    f"{nb_name} cell #{idx} emitted noisy stderr output"
                )
                text_out = "".join(out.get("text", [])) if isinstance(out.get("text"), list) else str(out.get("text", ""))
                assert "Traceback (most recent call last)" not in text_out, (
                    f"{nb_name} cell #{idx} emitted raw traceback in stream"
                )
                for bad_prefix in ("/home/", "/Users/", "/mnt/"):
                    assert bad_prefix not in text_out, (
                        f"{nb_name} cell #{idx} printed machine path {bad_prefix!r} in output"
                    )
            data = out.get("data", {})
            if isinstance(data, dict) and "image/png" in data:
                png_b64 = data["image/png"]
                raw_png = base64.b64decode(png_b64)
                assert raw_png.startswith(b"\x89PNG\r\n\x1a\n") and len(raw_png) > 5000, (
                    f"{nb_name} cell #{idx} image/png output is invalid or unexpectedly small"
                )
                n_png_figures += 1

    assert exec_counts == list(range(1, len(code_cells) + 1)), (
        f"{nb_name}: expected sequential execution_count 1..{len(code_cells)}, got {exec_counts}"
    )
    assert n_png_figures >= 4, f"{nb_name}: expected >= 4 inline image/png figures, got {n_png_figures}"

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

"""Lightweight zero-extra-dependency BIDS TSV and JSON sidecar readers (stdlib only)."""

from __future__ import annotations

import csv
import io
import json
import pathlib
from typing import Any, Dict, List, Optional, Union


def read_bids_tsv(
    path: Union[str, pathlib.Path],
    *,
    na_as_none: bool = False,
) -> List[Dict[str, Optional[str]]]:
    """Read a UTF-8 (BOM-safe) BIDS ``.tsv`` file into a list of row dictionaries.

    When ``na_as_none=True``, BIDS missing-value tokens (``'n/a'``, case-insensitive)
    are converted to ``None``.
    """
    text = pathlib.Path(path).read_text(encoding="utf-8-sig")
    reader = csv.DictReader(io.StringIO(text), delimiter="\t")
    rows: List[Dict[str, Optional[str]]] = []
    for line_no, raw_row in enumerate(reader, start=2):
        if None in raw_row:
            raise ValueError(
                f"BIDS TSV {path} line {line_no} has extra column(s) beyond header "
                f"{reader.fieldnames!r}: {raw_row[None]!r}"
            )
        if na_as_none:
            row = {
                k: (None if v is None or v.strip().lower() == "n/a" else v)
                for k, v in raw_row.items()
            }
        else:
            row = dict(raw_row)
        rows.append(row)
    return rows


def read_bids_json(path: Union[str, pathlib.Path]) -> Dict[str, Any]:
    """Read a UTF-8 (BOM-safe) BIDS ``.json`` sidecar file."""
    text = pathlib.Path(path).read_text(encoding="utf-8-sig")
    return json.loads(text)


__all__ = ["read_bids_tsv", "read_bids_json"]

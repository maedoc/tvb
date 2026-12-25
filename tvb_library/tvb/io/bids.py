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
    reader = csv.reader(io.StringIO(text), delimiter="\t", quoting=csv.QUOTE_NONE)
    header = next(reader, None)
    if header is None:
        return []
    seen_hdr: Dict[str, int] = {}
    for col_i, col in enumerate(header):
        if col in seen_hdr:
            raise ValueError(
                f"BIDS TSV {path} has duplicate header column {col!r} "
                f"at indices {seen_hdr[col]} and {col_i}"
            )
        seen_hdr[col] = col_i
    rows: List[Dict[str, Optional[str]]] = []
    for line_no, values in enumerate(reader, start=2):
        if not values:
            continue
        if len(values) != len(header):
            raise ValueError(
                f"BIDS TSV {path} line {line_no} has {len(values)} column(s); "
                f"expected {len(header)} matching header {header!r}: {values!r}"
            )
        if na_as_none:
            row: Dict[str, Optional[str]] = {
                k: (None if v.strip().lower() == "n/a" else v)
                for k, v in zip(header, values)
            }
        else:
            row = dict(zip(header, values))
        rows.append(row)
    return rows


def read_bids_json(path: Union[str, pathlib.Path]) -> Dict[str, Any]:
    """Read a UTF-8 (BOM-safe) BIDS ``.json`` sidecar file."""
    text = pathlib.Path(path).read_text(encoding="utf-8-sig")
    obj = json.loads(text)
    if not isinstance(obj, dict):
        raise ValueError(
            f"BIDS JSON sidecar {path} must be a JSON object (dict), got {type(obj).__name__}"
        )
    return obj


__all__ = ["read_bids_tsv", "read_bids_json"]

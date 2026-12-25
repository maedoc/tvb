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

"""
DataTypes for mapping some TVB DataTypes to a Connectivity (regions).

In FreeSurfer terms, a RegionMapping is a parcellation and a VolumeMapping is a segmentation.

.. moduleauthor:: Lia Domide <lia.domide@codemart.ro>
.. moduleauthor:: Mihai Andrei <mihai.andrei@codemart.ro>
"""

import numpy
from tvb.basic.readers import try_get_absolute_path, FileReader
from tvb.datatypes.connectivity import Connectivity
from tvb.datatypes.surfaces import Surface
from tvb.datatypes.volumes import Volume
from tvb.basic.neotraits.api import HasTraits, Attr, NArray


class RegionMapping(HasTraits):
    """
    An array (of length Surface.vertices). Each value is representing the index in Connectivity regions
    to which the current vertex is mapped.
    """

    array_data = NArray(dtype=int)

    connectivity = Attr(field_type=Connectivity)

    surface = Attr(field_type=Surface)

    @staticmethod
    def from_file(source_file="regionMapping_16k_76.txt"):
        source_full_path = try_get_absolute_path("tvb_data.regionMapping", source_file)
        reader = FileReader(source_full_path)

        result = RegionMapping()
        result.array_data = reader.read_array(dtype=numpy.int32)
        return result

    @staticmethod
    def _aggregate_regions(flat, rm, n_reg, agg):
        out = numpy.zeros((flat.shape[0], n_reg), dtype=numpy.float64)
        valid = (rm >= 0) & (rm < n_reg)
        if agg in ("sum", "mean"):
            if numpy.any(valid):
                rm_v = rm[valid]
                numpy.add.at(out, (slice(None), rm_v), flat[:, valid])
                if agg == "mean":
                    counts = numpy.bincount(rm_v, minlength=n_reg).astype(numpy.float64)
                    safe = counts > 0
                    out[:, safe] /= counts[None, safe]
            return out
        fn_map = {"median": numpy.median, "max": numpy.max, "min": numpy.min}
        if agg not in fn_map:
            raise ValueError(f"Unknown agg {agg!r}. Expected 'mean', 'sum', 'median', 'max', or 'min'.")
        fn = fn_map[agg]
        for r in range(n_reg):
            sel = valid & (rm == r)
            if numpy.any(sel):
                out[:, r] = fn(flat[:, sel], axis=1)
        return out

    def parcellate(self, vertex_data, *, agg="mean", axis=-1, n_regions=None):
        """Aggregate vertex-wise array data into region-wise values along ``axis``.

        Parameters
        ----------
        vertex_data : ndarray
            Array whose length along ``axis`` matches ``len(self.array_data)``.
        agg : {"mean", "sum", "median", "max", "min"}, default="mean"
            Aggregation function applied within each region.
        axis : int, default=-1
            Axis corresponding to surface vertices.
        n_regions : int, optional
            Number of output regions; inferred from ``connectivity.number_of_regions``
            or ``array_data.max() + 1`` when omitted.
        """
        rm = numpy.asarray(self.array_data, dtype=numpy.int64).ravel()
        moved = numpy.moveaxis(numpy.asarray(vertex_data, dtype=numpy.float64), axis, -1)
        if moved.shape[-1] != rm.size:
            raise ValueError(
                f"vertex_data length along axis {axis} ({moved.shape[-1]}) != "
                f"RegionMapping length ({rm.size})."
            )
        conn = getattr(self, "connectivity", None)
        n_reg = int(n_regions) if n_regions is not None else (
            int(conn.number_of_regions) if conn is not None else (max(0, int(rm.max()) + 1) if rm.size else 0)
        )
        out = self._aggregate_regions(moved.reshape(-1, rm.size), rm, n_reg, agg)
        return numpy.moveaxis(out.reshape(moved.shape[:-1] + (n_reg,)), -1, axis)

    def broadcast(self, region_data, *, axis=-1, fill_value=None):
        """Broadcast region-wise array data back to vertex space along ``axis``."""
        rm = numpy.asarray(self.array_data, dtype=numpy.int64).ravel()
        arr = numpy.asarray(region_data)
        n_reg = arr.shape[axis]
        if n_reg == 0:
            out_dtype = arr.dtype
            if fill_value is None:
                if out_dtype.kind in ("f", "c"):
                    fv = numpy.nan
                elif out_dtype.kind in ("i", "u"):
                    out_dtype = numpy.float64
                    fv = numpy.nan
                elif out_dtype.kind == "b":
                    fv = False
                else:
                    fv = None
            else:
                fv = fill_value
                if out_dtype.kind in ("i", "u", "b"):
                    fv_arr = numpy.asarray(fv)
                    if not numpy.can_cast(fv_arr.dtype, out_dtype, casting="safe"):
                        out_dtype = numpy.result_type(out_dtype, fv_arr)
            axis_norm = axis % arr.ndim if arr.ndim > 0 else 0
            out_shape = arr.shape[:axis_norm] + (rm.size,) + arr.shape[axis_norm + 1 :]
            return numpy.full(out_shape, fv, dtype=out_dtype)
        valid = (rm >= 0) & (rm < n_reg)
        if numpy.all(valid):
            return numpy.take(arr, rm, axis=axis)
        safe_rm = numpy.where(valid, rm, 0)
        out = numpy.take(arr, safe_rm, axis=axis)
        if fill_value is None:
            if out.dtype.kind in ("f", "c"):
                fv = numpy.nan
            elif out.dtype.kind in ("i", "u"):
                out = out.astype(numpy.float64)
                fv = numpy.nan
            elif out.dtype.kind == "b":
                fv = False
            else:
                fv = None
        else:
            fv = fill_value
            if out.dtype.kind in ("i", "u", "b"):
                fv_arr = numpy.asarray(fv)
                if not numpy.can_cast(fv_arr.dtype, out.dtype, casting="safe"):
                    out = out.astype(numpy.result_type(out.dtype, fv_arr))
        out_moved = numpy.moveaxis(out, axis, -1).copy()
        out_moved[..., ~valid] = fv
        return numpy.moveaxis(out_moved, -1, axis)


class RegionVolumeMapping(HasTraits):
    """
    Each value is representing the index in Connectivity regions to which the current voxel is mapped.
    """

    array_data = NArray(dtype=int)

    connectivity = Attr(Connectivity)

    volume = Attr(Volume)

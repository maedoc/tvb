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

The Connectivity datatype.

.. moduleauthor:: Stuart A. Knock <stuart.knock@gmail.com>

"""

import os
import numpy
import scipy.stats
from copy import copy
from io import BytesIO
from tvb.basic.exceptions import ValidationException
from tvb.basic.neotraits.api import Attr, NArray, List, HasTraits, Int, narray_summary_info
from tvb.basic.neotraits.ex import TraitAttributeError
from tvb.basic.readers import ZipReader, H5Reader, try_get_absolute_path

_KNOWN_COORD_FRAMES = {
    "connectivity_68.zip": "PLS",
    "connectivity_76.zip": "ALS",
}
_AXIS_GROUP = {
    "R": (0, "L"), "L": (0, "R"),
    "A": (1, "P"), "P": (1, "A"),
    "S": (2, "I"), "I": (2, "S"),
}
_AXIS_TARGET_DIR = {
    "AP": "P", "PA": "A",
    "RL": "L", "LR": "R",
    "IS": "S", "SI": "I",
}


def _validate_coord_frame(code):
    """Validate a 3-letter orthogonal anatomical coordinate frame code (e.g. 'RAS')."""
    if not isinstance(code, str) or len(code) != 3:
        raise ValueError(f"Expected 3-letter anatomical coord_frame (e.g. 'RAS'), got {code!r}")
    upper = code.upper()
    groups = set()
    for ch in upper:
        if ch not in _AXIS_GROUP:
            raise ValueError(f"Invalid direction letter {ch!r} in coord_frame {code!r}; use L/R, P/A, I/S")
        grp = _AXIS_GROUP[ch][0]
        if grp in groups:
            raise ValueError(f"Duplicate anatomical axis in coord_frame {code!r}")
        groups.add(grp)
    return upper


def _pairwise_euclidean_distances(centres):
    """Return vectorized pairwise Euclidean distance matrix for ``(N, D)`` centres."""
    c = numpy.asarray(centres, dtype=numpy.float64)
    diff = c[:, numpy.newaxis, :] - c[numpy.newaxis, :, :]
    return numpy.linalg.norm(diff, axis=-1)


class Connectivity(HasTraits):
    region_labels = NArray(
        dtype='U128',
        label="Region labels",
        doc="""Short strings, 'labels', for the regions represented by the connectivity matrix.""")

    weights = NArray(
        label="Connection strengths",
        doc="""Matrix of values representing the strength of connections between regions, arbitrary units.""")

    undirected = Attr(
        field_type=bool,
        default=False, required=False,
        doc="1, when the weights matrix is square and symmetric over the main diagonal, 0 when directed graph.")

    tract_lengths = NArray(
        label="Tract lengths",
        doc="""The length of myelinated fibre tracts between regions.
            If not provided Euclidean distance between region centres is used.""")

    speed = NArray(
        label="Conduction speed",
        default=numpy.array([3.0]),
        doc="""A single number or matrix of conduction speeds for the myelinated fibre tracts between regions.""")

    centres = NArray(
        label="Region centres",
        doc="An array specifying the location of the centre of each region.")

    coord_frame = Attr(
        field_type=str,
        default=None,
        required=False,
        doc="""Optional 3-letter anatomical axis code naming the positive direction
            of ``centres`` columns ``(x, y, z)``, e.g. ``'RAS'`` (standard MNI:
            +x Right, +y Anterior, +z Superior), ``'PLS'`` (``connectivity_68.zip``),
            or ``'ALS'`` (``connectivity_76.zip``).""")

    cortical = NArray(
        dtype=bool,
        label="Cortical",
        required=False,
        doc="""A boolean vector specifying whether or not a region is part of the cortex.""")

    hemispheres = NArray(
        dtype=bool,
        label="Hemispheres (True for Right and False for Left Hemisphere",
        required=False,
        doc="""A boolean vector specifying whether or not a region is part of the right hemisphere""")

    orientations = NArray(
        label="Average region orientation",
        required=False,
        doc="""Unit vectors of the average orientation of the regions represented in the connectivity matrix.
            NOTE: Unknown data should be zeros.""")

    areas = NArray(
        label="Area of regions",
        required=False,
        doc="""Estimated area represented by the regions in the connectivity matrix.
            NOTE: Unknown data should be zeros.""")

    idelays = NArray(
        dtype=int,
        label="Conduction delay indices",
        required=False,
        doc="An array of time delays between regions in integration steps.")

    delays = NArray(
        label="Conduction delay",
        required=False,
        doc="""Matrix of time delays between regions in physical units, setting conduction speed automatically
            combines with tract lengths to update this matrix, i.e. don't try and change it manually.""")

    number_of_regions = Int(
        field_type=int,
        label="Number of regions",
        doc="""The number of regions represented in this Connectivity """)

    number_of_connections = Int(
        field_type=int,
        label="Number of connections",
        doc="""The number of non-zero entries represented in this Connectivity """)

    # Original Connectivity, from which current connectivity was edited.
    parent_connectivity = Attr(field_type=str, required=False)

    # In case of edited Connectivity, this are the nodes left in interest area,
    # the rest were part of a lesion, so they were removed.
    saved_selection = List(of=int)

    @property
    def subcortical_indices(self):
        subcortical_indices = numpy.flatnonzero(self.cortical == 0)
        return subcortical_indices

    @property
    def saved_selection_labels(self):
        """
        Taking the entity field saved_selection, convert indexes in that array
        into labels.
        """
        if self.saved_selection:
            idxs = [int(i) for i in self.saved_selection]
            result = ''
            for i in idxs:
                result += self.region_labels[i] + ','
            return result[:-1]
        else:
            return ''

    def is_right_hemisphere(self, idx):
        """
        :param idx:  Region IDX
        :return: True when hemispheres information is present and it shows that the current node is in the right
        hemisphere. When hemispheres info is not present, return True for the second half of the indices and
        False otherwise.
        """
        if self.hemispheres is not None and self.hemispheres.size:
            return self.hemispheres[idx]
        return idx >= self.number_of_regions / 2

    @property
    def hemisphere_order_indices(self):
        """
        A sequence of indices of rows/colums.
        These permute rows/columns so that the first half would belong to the first hemisphere
        If there is no hemisphere information returns the identity permutation
        """
        if self.hemispheres is not None and self.hemispheres.size:
            li, ri = [], []
            for i, is_right in enumerate(self.hemispheres):
                if is_right:
                    ri.append(i)
                else:
                    li.append(i)
            return numpy.array(li + ri)
        else:
            return numpy.arange(self.number_of_regions)

    @property
    def ordered_weights(self):
        """
        This view of the weights matrix lists all left hemisphere nodes before the right ones.
        It is used by viewers of the connectivity.
        """
        permutation = self.hemisphere_order_indices
        # how this works:
        # w[permutation, :] selects all rows at the indices present in the permutation array thus permuting the rows
        # [:, permutation] does the same to columns. See numpy index arrays
        return self.weights[permutation, :][:, permutation]

    @property
    def ordered_tracts(self):
        """
        Similar to :meth:`ordered_weights`
        """
        permutation = self.hemisphere_order_indices
        return self.tract_lengths[permutation, :][:, permutation]

    @property
    def ordered_labels(self):
        """
        Similar to :meth:`ordered_weights`
        """
        permutation = self.hemisphere_order_indices
        return self.region_labels[permutation]

    @property
    def ordered_centres(self):
        """
        Similar to :method:`ordered_weights`
        """
        permutation = self.hemisphere_order_indices
        return self.centres[permutation]

    def get_grouped_space_labels(self):
        """
        :return: A list [('left', [lh_labels)], ('right': [rh_labels])]
        """
        if self.hemispheres is not None and self.hemispheres.size:
            l, r = [], []

            for i, (is_right, label) in enumerate(zip(self.hemispheres, self.region_labels)):
                if is_right:
                    r.append((i, label))
                else:
                    l.append((i, label))
            return [('Left', l), ('Right', r)]
        else:
            return [('', list(enumerate(self.region_labels)))]

    def get_default_selection(self):
        # should this be sub-selection or all always?
        sel = self.saved_selection
        if sel is not None and len(sel) > 0:
            return sel
        else:
            return list(range(len(self.region_labels)))

    @property
    def binarized_weights(self):
        """
        :return: a matrix of he same size as weights, with 1 where weight > 0, and 0 in rest
        """
        result = numpy.zeros_like(self.weights)
        result = numpy.where(self.weights > 0, 1, result)
        return result

    def _get_optional_attr(self, name):
        """Return trait attribute value or ``None`` if unassigned."""
        try:
            return getattr(self, name)
        except TraitAttributeError:
            return None

    def configure(self):
        """
        Invoke the compute methods for computable attributes that haven't been
        set during initialization.
        """

        self.number_of_regions = int(self.weights.shape[0])
        # NOTE: In numpy 1.8 there is a function called count_zeros
        self.number_of_connections = int(self.weights.nonzero()[0].shape[0])

        tract_lengths = self._get_optional_attr("tract_lengths")
        if tract_lengths is None or tract_lengths.size == 0:
            self.compute_tract_lengths()
        region_labels = self._get_optional_attr("region_labels")
        if region_labels is None or region_labels.size == 0:
            self.compute_region_labels()
        hemispheres = self._get_optional_attr("hemispheres")
        if hemispheres is None or hemispheres.size == 0:
            self.try_compute_hemispheres()

        # This can not go into compute, as it is too complex reference
        # if self.delays.size == 0:
        # TODO: Because delays are stored and loaded the size was never 0.0 and
        #      so this wasn't being run, making the conduction_speed hack on the
        #      simulator non-functional. Inn the longer run it'll probably be
        #      necessary for delays to never be stored but always calculated
        #      from tract-lengths and speed...
        if self._get_optional_attr("speed") is None:
            self.log.warning("Connectivity.speed attribute not initialized properly, setting it to 3.0...")
            self.speed = numpy.array([3.0])

        # NOTE: Because of the conduction_speed hack for UI this must be evaluated here, even if delays
        # already has a value, otherwise setting speed in the UI has no effect...
        speed_arr = numpy.asarray(self.speed, dtype=numpy.float64)
        if numpy.any(numpy.isnan(speed_arr)) or numpy.any(speed_arr <= 0.0):
            raise ValueError("Connectivity.speed must be strictly positive (or +inf) and non-NaN.")
        tl_arr = numpy.asarray(self.tract_lengths, dtype=numpy.float64)
        if not numpy.all(numpy.isfinite(tl_arr)) or numpy.any(tl_arr < 0.0):
            raise ValueError("Connectivity.tract_lengths must be finite and non-negative.")
        delays_arr = tl_arr / speed_arr
        if not numpy.all(numpy.isfinite(delays_arr)) or numpy.any(delays_arr < 0.0):
            raise ValueError("Connectivity.delays must be finite and non-negative.")
        self.delays = delays_arr
        self._warn_zero_tract_lengths()

        self.undirected = bool(
            self.weights.ndim == 2
            and self.weights.shape[0] == self.weights.shape[1]
            and (self.weights.transpose() == self.weights).all()
        )

        self.validate()

    def _warn_zero_tract_lengths(self):
        """Log once if off-diagonal nonzero weights have zero tract length at finite speed."""
        if self.tract_lengths is None or self.weights is None or self.speed is None:
            return
        if not numpy.isfinite(self.speed).any():
            return
        n = self.weights.shape[0]
        off_diag = ~numpy.eye(n, dtype=bool)
        nz_edges = (self.weights != 0) & off_diag
        n_nz = int(numpy.count_nonzero(nz_edges))
        if n_nz == 0:
            return
        n_zero = int(numpy.count_nonzero(nz_edges & (self.tract_lengths == 0.0)))
        if n_zero > 0:
            pct = 100.0 * n_zero / n_nz
            self.log.warning(
                "%d/%d (%.1f%%) nonzero off-diagonal connections have tract_lengths == 0.0 "
                "(0 ms delay). Consider calling repair_tract_lengths(mode='euclidean').",
                n_zero, n_nz, pct,
            )

    def axis_index(self, axis: str):
        """Return ``(col_idx, sign)`` in ``self.centres`` for an anatomical axis.

        Parameters
        ----------
        axis:
            One of ``'AP'``, ``'PA'``, ``'RL'``, ``'LR'``, ``'IS'``, ``'SI'``.
            The second letter names the positive direction (e.g. ``'PA'`` increases
            from Posterior toward Anterior).
        """
        if not self.coord_frame:
            raise ValueError(
                "Connectivity.coord_frame is not set; assign a 3-letter anatomical code "
                "(e.g. 'RAS', 'PLS', or 'ALS') before querying axis orientation."
            )
        key = str(axis).upper()
        if key not in _AXIS_TARGET_DIR:
            raise ValueError(f"Unsupported axis {axis!r}; expected one of {sorted(_AXIS_TARGET_DIR)}")
        frame = _validate_coord_frame(self.coord_frame)
        target_dir = _AXIS_TARGET_DIR[key]
        opp_dir = _AXIS_GROUP[target_dir][1]
        if target_dir in frame:
            return frame.index(target_dir), 1
        return frame.index(opp_dir), -1

    def anterior_posterior_axis(self) -> numpy.ndarray:
        """Return region centre coordinates in mm along the Posterior → Anterior axis."""
        dim, sign = self.axis_index("PA")
        return sign * numpy.asarray(self.centres[:, dim], dtype=numpy.float64)

    def centres_in_frame(self, target: str = "RAS") -> numpy.ndarray:
        """Return ``self.centres`` reordered and sign-flipped into *target* frame.

        Note: this performs axis permutation and sign inversion only — it does NOT
        apply an affine translation or scaling to shift origins (e.g. into MNI space).
        """
        if not self.coord_frame:
            raise ValueError(
                "Connectivity.coord_frame is not set; cannot reorient centres without a source frame."
            )
        src = _validate_coord_frame(self.coord_frame)
        dst = _validate_coord_frame(target)
        out = numpy.empty((self.centres.shape[0], 3), dtype=numpy.float64)
        for out_col, dst_dir in enumerate(dst):
            if dst_dir in src:
                out[:, out_col] = self.centres[:, src.index(dst_dir)]
            else:
                opp = _AXIS_GROUP[dst_dir][1]
                out[:, out_col] = -self.centres[:, src.index(opp)]
        return out

    @property
    def mni_centres(self) -> numpy.ndarray:
        """Axis-reordered ``centres`` in ``'RAS'`` axis order (NO affine origin shift).

        This property performs axis permutation and sign-flip only. It is NOT a
        full affine MNI registration when the source archive uses a shifted origin
        (such as ``connectivity_68.zip``).
        """
        return self.centres_in_frame("RAS")

    def summary_info(self):
        summary = {
            "Number of regions": self.number_of_regions,
            "Number of connections": self.number_of_connections,
            "Undirected": self.undirected,
        }
        summary.update(narray_summary_info(self.areas, ar_name='areas', condensed=True))

        try:
            summary.update(narray_summary_info(self.weights, ar_name='weights', condensed=True))
            summary.update(narray_summary_info(self.weights[self.weights.nonzero()],
                                               ar_name='weights-non-zero', condensed=True))
        except TraitAttributeError:
            summary['weights'] = "undefined"

        try:
            summary.update(narray_summary_info(self.tract_lengths, ar_name='tract_lengths', condensed=True))
            summary.update(narray_summary_info(self.tract_lengths[self.tract_lengths.nonzero()],
                                               ar_name='tract_lengths-non-zero', condensed=True))
            summary.update(narray_summary_info(self.tract_lengths[self.weights.nonzero()],
                                               ar_name='tract_lengths (connections)', condensed=True))
        except TraitAttributeError:
            summary['tract_lengths'] = "undefined"

        return summary

    def set_idelays(self, dt):
        """
        Convert the time delays between regions in physical units into an array
        of linear indices into the simulator's history attribute.

        args:
            ``dt (float64)``: Length of integration time step...

        Updates attribute:
            ``idelays (numpy.array)``: Transmission delay between brain regions
            in integration steps.
        """
        # Express delays in integration steps
        dt_f = float(dt)
        if not numpy.isfinite(dt_f) or dt_f <= 0.0:
            raise ValueError(f"Connectivity.set_idelays requires finite dt > 0, got {dt!r}.")
        delays_arr = numpy.asarray(self.delays, dtype=numpy.float64)
        if not numpy.all(numpy.isfinite(delays_arr)) or numpy.any(delays_arr < 0.0):
            raise ValueError("Connectivity.delays must be finite and non-negative.")
        scaled = numpy.rint(delays_arr / dt_f)
        if not numpy.all(numpy.isfinite(scaled)) or numpy.any(scaled > numpy.iinfo(numpy.int32).max):
            raise ValueError("Connectivity.delays / dt exceeds int32 range.")
        self.idelays = scaled.astype(numpy.int32)
        self.has_delays = self.idelays.any()
        self._horizon = self.idelays.max() + 1
        nn = self.idelays.shape[0]
        self.inodes = numpy.tile(numpy.r_[:nn], (nn, 1))
        self.delay_indices = self.idelays * nn + self.inodes

    def compute_tract_lengths(self):
        """
        If no tract lengths data are available, this can be used to calculate
        the Euclidean distance between region centres to use as a proxy.

        """
        self.tract_lengths = _pairwise_euclidean_distances(self.centres)

    def repair_tract_lengths(
        self,
        mode: str = "euclidean",
        *,
        only_nonzero_weights: bool = True,
        in_place: bool = True,
    ) -> numpy.ndarray:
        """Backfill off-diagonal zero ``tract_lengths`` entries using centre distances.

        Parameters
        ----------
        mode:
            Repair strategy; currently only ``'euclidean'`` is supported.
        only_nonzero_weights:
            If ``True``, fill only off-diagonal edges where ``weights != 0``.
        in_place:
            If ``True``, assign the repaired matrix back to ``self.tract_lengths``.
        """
        if mode != "euclidean":
            raise ValueError(f"Unsupported repair mode {mode!r}; expected 'euclidean'.")
        base = numpy.array(self.tract_lengths, dtype=numpy.float64, copy=True)
        n = base.shape[0]
        off_diag = ~numpy.eye(n, dtype=bool)
        mask = off_diag & (base == 0.0)
        if only_nonzero_weights and self.weights is not None and self.weights.size > 0:
            mask = mask & (self.weights != 0.0)
        if numpy.any(mask):
            dists = _pairwise_euclidean_distances(self.centres)
            base[mask] = dists[mask]
        if in_place:
            self.tract_lengths = base
            speed = self._get_optional_attr("speed")
            if speed is not None and numpy.size(speed) > 0 and numpy.all(numpy.asarray(speed) > 0.0):
                self.delays = self.tract_lengths / speed
        return base

    def compute_region_labels(self):
        """
        Compute some labers, if missing
        """
        labels = ["region_%03d" % n for n in range(self.number_of_regions)]
        self.region_labels = numpy.array(labels, dtype="U128")

    def try_compute_hemispheres(self):
        """
        If all region labels are prefixed with L or R, then compute hemisphere side with that.
        """
        if self.region_labels is not None and self.region_labels.size > 0:
            import re
            if all(label is not None and re.fullmatch(r"region_\d+", str(label)) for label in self.region_labels):
                return
            hemispheres = []
            # Check if all labels are prefixed with R / L
            for label in self.region_labels:
                if label is not None and label.lower().startswith('r'):
                    hemispheres.append(True)
                elif label is not None and label.lower().startswith('l'):
                    hemispheres.append(False)
                else:
                    hemispheres = None
                    break
            # Check if all labels are sufixed with R / L
            if hemispheres is None:
                hemispheres = []
                for label in self.region_labels:
                    if label is not None and label.lower().endswith('r'):
                        hemispheres.append(True)
                    elif label is not None and label.lower().endswith('l'):
                        hemispheres.append(False)
                    else:
                        hemispheres = None
                        break
            if hemispheres is not None:
                self.hemispheres = numpy.array(hemispheres, dtype=numpy.bool_)

    def transform_remove_self_connections(self):
        """
        Remove the values from the main diagonal (self-connections)
        """
        result = numpy.array(self.weights, copy=True)
        numpy.fill_diagonal(result, 0.0)
        return result

    def scaled_weights(self, mode='tract'):
        """
        Scale the connection strengths (weights) and return the scaled matrix.
        Three simple types of scaling are supported.
        The ``scaling_mode``  is one of the following:

            'tract': Scale by a value such that the maximum absolute value of a single
                connection is 1.0. (Global scaling)

            'region': Scale by a value such that the maximum absolute value of the
                cumulative input to any region is 1.0. (Global-wise scaling)

            None: does nothing.

        NOTE: Currently multiple 'tract' and/or 'region' scalings without
            intermediate 'none' scaling mode destroy the ability to recover
            the original un-scaled weights matrix.

        """
        # NOTE: It is not yet clear how or if we will integrate this functinality
        #      into the UI. Currently the same effect can be achieved manually
        #      by using the coupling functions, it is just that, in certain
        #      situations, things are simplified by starting from a normalised
        #      weights matrix. However, in other situations it is not desirable
        #      to have a simple normalisation of this sort.
        # NOTE: We should probably separate the two cases implemented here into
        #      'scaling' and 'normalisation'. Normalisation implies that the norm
        #      of the samples is equal to 1, while here it is only scaling by a factor.

        self.log.info("Starting to normalize to mode: %s" % str(mode))

        normalisation_factor = None
        finite_weights = numpy.where(numpy.isfinite(self.weights), self.weights, 0.0)
        if mode in ("tract", "edge"):
            # global scaling
            normalisation_factor = numpy.abs(finite_weights).max()
        elif mode in ("region", "node"):
            # node-wise scaling; use L1 row sum when signed entries exist to avoid E/I cancellation
            if numpy.any(finite_weights < 0):
                normalisation_factor = numpy.max(numpy.abs(finite_weights).sum(axis=1))
            else:
                normalisation_factor = numpy.max(numpy.abs(finite_weights.sum(axis=1)))
        elif mode in (None, "none"):
            normalisation_factor = 1.0
        else:
            self.log.error("Bad weights normalisation mode, must be one of:")
            self.log.error("('tract', 'edge', 'region', 'node', 'none')")
            raise ValidationException("Bad weights normalisation mode")

        self.log.debug("Normalization factor is: %s" % str(normalisation_factor))
        mask = self.weights != 0.0
        finite_nz_mask = mask & numpy.isfinite(self.weights)
        result = copy(self.weights)
        if numpy.any(finite_nz_mask):
            if normalisation_factor == 0.0:
                raise ValueError(
                    f"Cannot scale connectivity weights with mode={mode!r}: normalization factor is 0.0."
                )
            result[finite_nz_mask] = self.weights[finite_nz_mask] / normalisation_factor
        return result

    def transform_binarize_matrix(self):
        """
        Transforms the weights matrix into a binary (unweighted) matrix
        """
        self.log.info("Transforming weighted matrix into unweighted matrix")

        result = numpy.zeros_like(self.weights)
        result = numpy.where(self.weights > 0, 1, result)
        return result

    def motif_linear_directed(self, number_of_regions=4, max_radius=100., return_type=None):
        """
        Generates a linear (open chain) unweighted directed graph with equidistant nodes.
        """

        iu1 = numpy.triu_indices(number_of_regions, 1)
        iu2 = numpy.triu_indices(number_of_regions, 2)

        self.weights = numpy.zeros((number_of_regions, number_of_regions))
        self.weights[iu1] = 1.0
        self.weights[iu2] = 0.0

        self.tract_lengths = max_radius * copy(self.weights)
        self.number_of_regions = number_of_regions
        self.create_region_labels(mode='numeric')

        if return_type is not None:
            return self.weights, self.tract_lengths
        else:
            pass

    def motif_linear_undirected(self, number_of_regions=4, max_radius=42.):
        """
        Generates a linear (open chain) unweighted undirected graph with equidistant nodes.
        """

        self.weights, self.tract_lengths = self.motif_linear_directed(number_of_regions=number_of_regions,
                                                                      max_radius=max_radius,
                                                                      return_type=True)

        self.weights += self.weights.T
        self.tract_lengths += self.tract_lengths.T
        self.number_of_regions = number_of_regions
        self.create_region_labels(mode='numeric')

    def motif_chain_directed(self, number_of_regions=4, max_radius=42., return_type=None):
        """
        Generates a closed unweighted directed graph with equidistant nodes.
        Depending on the centres it could be a box or a ring.
        """

        self.weights, self.tract_lengths = self.motif_linear_directed(number_of_regions=number_of_regions,
                                                                      max_radius=max_radius,
                                                                      return_type=True)

        self.weights[-1, 0] = 1.0
        self.tract_lengths[-1, 0] = max_radius
        self.number_of_regions = number_of_regions
        self.create_region_labels(mode='numeric')

        if return_type is not None:
            return self.weights, self.tract_lengths
        else:
            pass

    def motif_chain_undirected(self, number_of_regions=4, max_radius=42.):
        """
        Generates a closed unweighted undirected graph with equidistant nodes.
        Depending on the centres it could be a box or a ring.
        """

        weights, lengths = self.motif_chain_directed(number_of_regions=number_of_regions,
                                                     max_radius=max_radius,
                                                     return_type=True)

        # maximum() symmetrizes all cycle edges for n >= 3 without doubling n == 2.
        self.weights = numpy.maximum(weights, weights.T)
        self.tract_lengths = numpy.maximum(lengths, lengths.T)
        self.number_of_regions = number_of_regions
        self.create_region_labels(mode='numeric')

    def motif_all_to_all(self, number_of_regions=4, max_radius=42.):
        """
        Generates an all-to-all closed unweighted undirected graph with equidistant nodes.
        Self-connections are not included.
        """

        diagonal_elements = numpy.diag_indices(number_of_regions)

        self.weights = numpy.ones((number_of_regions, number_of_regions))
        self.weights[diagonal_elements] = 0.0
        self.tract_lengths = max_radius * copy(self.weights)
        self.number_of_regions = number_of_regions
        self.create_region_labels(mode='numeric')

    def centres_spherical(self, number_of_regions=4, max_radius=42., flat=False):
        """
        The nodes positions are distributed on a sphere.
        See: http://mathworld.wolfram.com/SphericalCoordinates.html

        If flat is true, then phi=pi/2 (z=0.0), the nodes are lying inside a circle.

        r    : radial
        theta: azimuthal
        polar: phi
        """

        # azimuth
        theta = numpy.random.uniform(low=-numpy.pi, high=numpy.pi, size=number_of_regions)

        # side of the cube
        u = numpy.random.uniform(low=0.0, high=1.0, size=number_of_regions)

        if flat:
            cosphi = 0.0
        else:
            # cos(elevation)
            cosphi = numpy.random.uniform(low=-1.0, high=1.0, size=number_of_regions)

        phi = numpy.arccos(cosphi)
        r = max_radius * pow(u, 1 / 2.0 if flat else 1 / 3.0)

        # To Cartesian coordinates
        x = r * numpy.sin(phi) * numpy.cos(theta)
        y = r * numpy.sin(phi) * numpy.sin(theta)
        z = r * numpy.cos(phi)

        self.centres = numpy.array([x, y, z]).T
        norm_xyz = numpy.sqrt(numpy.sum(self.centres ** 2, axis=1, keepdims=True))
        self.orientations = numpy.divide(
            self.centres,
            norm_xyz,
            out=numpy.zeros_like(self.centres),
            where=norm_xyz > 0.0,
        )

    def centres_toroidal(self, number_of_regions=4, max_radius=77., min_radius=13., mu=numpy.pi, kappa=numpy.pi / 6):
        """
        The nodes are lying on  a torus.
        See: http://mathworld.wolfram.com/Torus.html

        """

        u = scipy.stats.vonmises.rvs(kappa, loc=mu, size=number_of_regions)
        v = scipy.stats.vonmises.rvs(kappa, loc=mu, size=number_of_regions)

        # To cartesian coordinates
        x = (max_radius + min_radius * numpy.cos(v)) * numpy.cos(u)
        y = (max_radius + min_radius * numpy.cos(v)) * numpy.sin(u)
        z = min_radius * numpy.sin(v)

        # Tangent vector with respect to max_radius
        tx = -numpy.sin(u)
        ty = numpy.cos(u)
        tz = 0

        # Tangent vector with respect to min_radius
        sx = -numpy.cos(u) * numpy.sin(v)
        sy = numpy.sin(u) * (-numpy.sin(v))
        sz = numpy.cos(v)

        # Normal vector
        nx = ty * sz - tz * sy
        ny = tz * sx - tx * sz
        nz = tx * sy - ty * sx

        # Normalize normal vectors
        norm = numpy.sqrt(nx ** 2 + ny ** 2 + nz ** 2)
        nx /= norm
        ny /= norm
        nz /= norm

        self.orientations = numpy.array([nx, ny, nz]).T
        self.centres = numpy.array([x, y, z]).T

    def centres_annular(self, number_of_regions=4, max_radius=77., min_radius=13., mu=numpy.pi, kappa=numpy.pi / 6):
        """
        The nodes are lying inside an annulus.

        """

        r = numpy.random.uniform(low=min_radius, high=max_radius, size=number_of_regions)
        theta = scipy.stats.vonmises.rvs(kappa, loc=mu, size=number_of_regions)

        # To cartesian coordinates
        x = r * numpy.cos(theta)
        y = r * numpy.sin(theta)
        z = numpy.zeros(number_of_regions)

        self.centres = numpy.array([x, y, z]).T

    def centres_cubic(self, number_of_regions=4, max_radius=42., flat=False):
        """
        The nodes are positioined in a 3D grid inside the cube centred at the origin and
        with edges parallel to the axes, with an edge length of 2*max_radius.

        """

        # To cartesian coordinates
        x = numpy.linspace(-max_radius, max_radius, number_of_regions)
        y = numpy.linspace(-max_radius, max_radius, number_of_regions)

        if flat:
            z = numpy.zeros(number_of_regions)
        else:
            z = numpy.linspace(-max_radius, max_radius, number_of_regions)

        self.centres = numpy.array([x, y, z]).T

    def generate_surrogate_connectivity(self, number_of_regions, motif='chain', undirected=True,
                                        these_centres='spherical'):
        """
        This one generates some defaults.
        For more specific motifs, generate invoking each method separetly.

        """

        # NOTE: Luckily I went for 5 motifs ...
        if motif == 'chain' and undirected:
            self.motif_chain_undirected(number_of_regions=number_of_regions)
        elif motif == "chain" and not undirected:
            self.motif_chain_directed(number_of_regions=number_of_regions)
        elif motif == 'linear' and undirected:
            self.motif_linear_undirected(number_of_regions=number_of_regions)
        elif motif == 'linear' and not undirected:
            self.motif_linear_directed(number_of_regions=number_of_regions)
        else:
            self.log.info("Generating all-to-all connectivity \\")
            self.motif_all_to_all(number_of_regions=number_of_regions)

        # centres
        if these_centres in ("spherical", "annular", "toroidal", "cubic"):
            eval("self.centres_" + these_centres + "(number_of_regions=number_of_regions)")
        else:
            raise ValidationException("Bad centres geometry")

    def create_region_labels(self, mode="numeric"):

        """
        Assumes weights already exists
        """

        self.log.info("Create labels: %s" % str(mode))

        if mode in ("numeric", "num"):
            region_labels = [n for n in range(self.number_of_regions)]
            self.region_labels = numpy.array(region_labels).astype(str)
        elif mode in ("alphabetic", "alpha"):
            if self.number_of_regions < 26:
                self.region_labels = numpy.array(list(map(chr, list(range(65, 65 + self.number_of_regions))))).astype(
                    str)
            else:
                self.log.info("I'm too lazy to create several strategies to label regions. \\")
                self.log.info("Please choose mode 'numeric' or set your own labels\\")
        else:
            self.log.error("Bad region labels mode, must be one of:")
            self.log.error("('numeric', 'num', 'alphabetic', 'alpha')")
            raise ValidationException("Bad region labels mode")

    def unmapped_indices(self, region_mapping):
        """
        Compute vector of indices of regions in connectivity which are not in the given
        region mapping.

        """

        return numpy.setdiff1d(numpy.r_[:self.number_of_regions], region_mapping)

    @classmethod
    def _read(cls, reader):
        result = Connectivity()
        result.weights = reader.read_array_from_file("weights")
        if reader.has_file_like("centres"):
            result.centres = reader.read_array_from_file("centres", use_cols=(1, 2, 3))
            result.region_labels = reader.read_array_from_file("centres", dtype=numpy.str_, use_cols=(0,))
        else:
            result.centres = reader.read_array_from_file("centers", use_cols=(1, 2, 3))
            result.region_labels = reader.read_array_from_file("centers", dtype=numpy.str_, use_cols=(0,))
        result.orientations = reader.read_optional_array_from_file("average_orientations")
        result.cortical = reader.read_optional_array_from_file("cortical", dtype=numpy.bool_)
        result.hemispheres = reader.read_optional_array_from_file("hemispheres", dtype=numpy.bool_)
        result.areas = reader.read_optional_array_from_file("areas")
        result.tract_lengths = reader.read_array_from_file("tract_lengths")
        return result

    @classmethod
    def from_file(cls, source_file="connectivity_76.zip"):

        result = Connectivity()
        source_full_path = try_get_absolute_path("tvb_data.connectivity", source_file)

        if source_file.endswith(".h5"):
            reader = H5Reader(source_full_path)

            result.weights = reader.read_field("weights")
            result.centres = reader.read_field("centres")
            result.region_labels = reader.read_field("region_labels")
            result.orientations = reader.read_optional_field("orientations")
            result.cortical = reader.read_optional_field("cortical")
            result.hemispheres = reader.read_field("hemispheres")
            result.areas = reader.read_optional_field("areas")
            result.tract_lengths = reader.read_field("tract_lengths")

        else:
            reader = ZipReader(source_full_path)
            result = cls._read(reader)

        known_frame = _KNOWN_COORD_FRAMES.get(os.path.basename(source_file))
        if known_frame is not None and result.coord_frame is None:
            result.coord_frame = known_frame

        return result

    @classmethod
    def from_bytes_stream(cls, bytes_stream, content_type='.zip'):
        """Construct a Connectivity from a stream of bytes."""
        reader = ZipReader(BytesIO(bytes_stream))
        return cls._read(reader)

    @property
    def horizon(self):
        """The horizon is the maximum number of steps required in memory for simulation."""
        return self._horizon

    def set_centres(self, centres, expected_number_of_nodes):
        """Fill positions"""
        if centres is None:
            raise ValidationException("Region centres are required for Connectivity Regions! "
                                      "We expect a file that contains *centres* inside the uploaded ZIP.")
        if expected_number_of_nodes < 2:
            raise ValidationException("A connectivity with at least 2 nodes is expected")

        self.centres = centres

    def set_region_labels(self, region_labels):
        if region_labels is not None:
            self.region_labels = region_labels

    def set_weights(self, weights, expected_number_of_nodes):
        if weights is not None:
            if weights.shape != (expected_number_of_nodes, expected_number_of_nodes):
                raise ValidationException("Unexpected shape for weights matrix!  Should be %d x %d " % (
                    expected_number_of_nodes, expected_number_of_nodes))
            self.weights = weights

    def set_tract_lengths(self, tract_lengths, expected_number_of_nodes):
        """Fill and check tracts. Allow empty files for tracts, they will be computed by tvb-library."""
        if tract_lengths is not None and tract_lengths.size != 0:
            if numpy.any([x < 0 for x in tract_lengths.flatten()]):
                raise ValidationException("Negative values are not accepted in tracts matrix! "
                                          "Please check your file, and use values >= 0")
            if tract_lengths.shape != (expected_number_of_nodes, expected_number_of_nodes):
                raise ValidationException("Unexpected shape for tracts matrix!  Should be %d x %d " % (
                    expected_number_of_nodes, expected_number_of_nodes))
        self.tract_lengths = tract_lengths

    def set_orientations(self, orientations, expected_number_of_nodes):
        if orientations is not None:
            if len(orientations) != expected_number_of_nodes:
                raise ValidationException("Invalid size for vector orientation. "
                                          "Expected the same as region-centers number %d" % expected_number_of_nodes)
            self.orientations = orientations

    def set_areas(self, areas, expected_number_of_nodes):
        if areas is not None:
            if len(areas) != expected_number_of_nodes:
                raise ValidationException("Invalid size for vector areas. "
                                          "Expected the same as region-centers number %d" % expected_number_of_nodes)
            self.areas = areas

    def set_cortical(self, cortical, expected_number_of_nodes):
        if cortical is not None:
            if len(cortical) != expected_number_of_nodes:
                raise ValidationException("Invalid size for vector cortical. "
                                          "Expected the same as region-centers number %d" % expected_number_of_nodes)
            self.cortical = cortical

    def set_hemispheres(self, hemispheres, expected_number_of_nodes):
        if hemispheres is not None:
            if len(hemispheres) != expected_number_of_nodes:
                raise ValidationException("Invalid size for vector hemispheres. "
                                          "Expected the same as region-centers number %d" % expected_number_of_nodes)
            self.hemispheres = hemispheres

    @staticmethod
    def _is_nonempty_2d(arr):
        return arr is not None and hasattr(arr, "shape") and len(arr.shape) == 2 and arr.size > 0

    def _visual_plots_and_details(self, weights, tract_lengths, has_weights, has_lengths, n_regions, n_conns):
        from tvb.basic.repr_html import PlotGallery, format_value, matrix_heatmap_html, peek_trait

        plots = []
        if has_weights:
            w_plot = matrix_heatmap_html(weights, title="weights", scale="log1p", cmap="viridis")
            if w_plot is not None:
                plots.append(w_plot)
        if has_lengths:
            l_plot = matrix_heatmap_html(tract_lengths, title="tract_lengths", scale="linear", cmap="plasma", unit="mm")
            if l_plot is not None:
                plots.append(l_plot)

        details = {}
        if plots:
            details["_plots"] = PlotGallery(tuple(plots))
        if n_regions > 0:
            details["regions"] = n_regions
        if has_weights:
            details["connections"] = n_conns
            details["weights"] = format_value(weights)
        if has_lengths:
            details["tract_lengths"] = format_value(tract_lengths)
        undirected = peek_trait(self, "undirected")
        speed = peek_trait(self, "speed")
        areas = peek_trait(self, "areas")
        if undirected is not None:
            details["undirected"] = bool(undirected)
        if speed is not None:
            details["speed"] = f"{format_value(speed)} mm/ms"
        if areas is not None and getattr(areas, "size", 0) > 0:
            details["areas"] = format_value(areas)
        return plots, details

    def _tvb_visual_block_(self):
        """Return a declarative VisualBlock diagram with weights/lengths heatmaps."""
        from tvb.basic.repr_html import VisualBlock, peek_trait

        weights = peek_trait(self, "weights")
        tract_lengths = peek_trait(self, "tract_lengths")
        delays = peek_trait(self, "delays")
        undirected = peek_trait(self, "undirected")

        has_weights = self._is_nonempty_2d(weights)
        has_lengths = self._is_nonempty_2d(tract_lengths)
        is_configured = delays is not None and getattr(delays, "size", 0) > 0

        if is_configured:
            status = ("ready", "Configured")
        elif has_weights:
            status = ("neutral", None)
        else:
            status = ("unready", "Empty")

        if has_weights:
            n_regions = int(weights.shape[0])
        elif has_lengths:
            n_regions = int(tract_lengths.shape[0])
        else:
            n_regions = 0
        n_conns = int(numpy.count_nonzero(weights)) if has_weights else 0

        sub_parts = []
        if n_regions > 0:
            sub_parts.append(f"{n_regions} regions")
        if has_weights and n_regions > 0:
            density = 100.0 * float(n_conns) / float(n_regions * n_regions)
            sub_parts.append(f"{n_conns:,} conns ({density:.1f}%)")
        if undirected is True:
            sub_parts.append("undirected")

        plots, details = self._visual_plots_and_details(
            weights, tract_lengths, has_weights, has_lengths, n_regions, n_conns
        )

        return VisualBlock(
            "single",
            (),
            names="Connectivity",
            subtitles=", ".join(sub_parts) if sub_parts else "uninitialized",
            details=details or None,
            status=status,
            expanded="root" if plots else False,
        )

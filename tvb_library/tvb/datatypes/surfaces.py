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
Surface relates DataTypes.

.. moduleauthor:: Lia Domide <lia.domide@codemart.ro>
.. moduleauthor:: Stuart A. Knock <stuart.knock@gmail.com>
.. moduleauthor:: Marmaduke Woodman <marmaduke.woodman@univ-amu.fr>

"""
import warnings
import numpy
import scipy.sparse
from io import BytesIO

from tvb.basic import exceptions
from tvb.basic.neotraits.api import TVBEnum
from tvb.basic.neotraits.api import HasTraits, Attr, NArray, Final, Int, Float, narray_describe
from tvb.basic.readers import ZipReader, try_get_absolute_path

from tvb import gdist

_TVB_GDIST_MODULE = gdist


class ValidationResult(object):
    """
    Used by surface validate methods to report non-fatal failed validations
    """

    def __init__(self, logger):
        self.warnings = []
        self.log = logger

    def add_warning(self, message, data):
        self.warnings.append((message, data))
        self.log.warning(message)
        if data:
            self.log.debug(data)

    def merge(self, other):
        r = ValidationResult(self.log)
        r.warnings = self.warnings + other.warnings
        return r

    def summary(self):
        return '  |  '.join(message for message, _ in self.warnings)


class SurfaceTypesEnum(TVBEnum):
    CORTICAL_SURFACE = "Cortical Surface"
    BRAIN_SKULL_SURFACE = "Brain Skull"
    SKULL_SKIN_SURFACE = "Skull Skin"
    SKIN_AIR_SURFACE = "Skin Air"
    EEG_CAP_SURFACE = "EEG Cap"
    FACE_SURFACE = "Face"
    WHITE_MATTER_SURFACE = "White Matter"
    KEY_OPTION_READ_METADATA = 'Specified in the file metadata'  # This last option will be displayed only for gifti
    # surface importer


class Surface(HasTraits):
    """A base class for other surfaces."""

    vertices = NArray(
        label="Vertex positions",
        doc="""An array specifying coordinates for the surface vertices.""")

    triangles = NArray(
        dtype=int,
        label="Triangles",
        doc="""Array of indices into the vertices, specifying the triangles which define the surface.""")

    vertex_normals = NArray(
        label="Vertex normal vectors",
        required=False,
        doc="""An array of unit normal vectors for the surfaces vertices.""")

    triangle_normals = NArray(
        label="Triangle normal vectors",
        required=False,
        doc="""An array of unit normal vectors for the surfaces triangles.""")

    geodesic_distance_matrix = Attr(
        field_type=scipy.sparse.csc_matrix,
        label="Geodesic distance matrix",
        required=False,
        doc="""A sparse matrix of truncated geodesic distances""")

    number_of_vertices = Int(
        field_type=int,
        label="Number of vertices",
        doc="""The number of vertices making up this surface.""")

    number_of_triangles = Int(
        field_type=int,
        label="Number of triangles",
        doc="""The number of triangles making up this surface.""")

    edge_mean_length = Float()

    edge_min_length = Float()

    edge_max_length = Float()

    hemisphere_mask = NArray(dtype=bool, required=False,
                             label="An array specifying if a vertex belongs to the right hemisphere")

    zero_based_triangles = Attr(field_type=bool)

    bi_hemispheric = Attr(field_type=bool, default=False)

    surface_type = Final(field_type=str)

    valid_for_simulations = Attr(field_type=bool, default=True)

    @classmethod
    def _read(cls, reader):
        result = cls()
        result.vertices = reader.read_array_from_file("vertices.txt")
        result.vertex_normals = reader.read_array_from_file("normals.txt")
        result.triangles = reader.read_array_from_file("triangles.txt", dtype=numpy.int32)
        return result

    @classmethod
    def from_file(cls, source_file="cortex_16384.zip"):
        """Construct a Surface from source_file."""
        source_full_path = try_get_absolute_path("tvb_data.surfaceData", source_file)
        reader = ZipReader(source_full_path)

        return cls._read(reader)

    @classmethod
    def from_bytes_stream(cls, bytes_stream, content_type='.zip'):
        """Construct a Surface from a stream of bytes."""

        reader = ZipReader(BytesIO(bytes_stream))
        return cls._read(reader)

    def set_scaled_vertices(self, new_vertices):
        # The vertex values can be too small to be seen with the viewers or widgets, thus we scale them a bit.
        # Use a translation- and sign-invariant magnitude metric so origin-centered mm meshes are not inflated.
        arr = numpy.asarray(new_vertices)
        if arr.size > 0:
            centered = arr - numpy.mean(arr, axis=0, keepdims=True)
            extent = float(numpy.mean(numpy.abs(centered)))
            if 0.0 < extent < 0.1:
                new_vertices = new_vertices * 1000
            elif 0.0 < extent < 1:
                new_vertices = new_vertices * 100
            elif 0.0 < extent < 10:
                new_vertices = new_vertices * 10
        self.vertices = new_vertices

    def configure(self):
        """Compute additional attributes on surface data required for full functionality."""

        self.number_of_vertices = int(self.vertices.shape[0])
        self.number_of_triangles = int(self.triangles.shape[0])
        self.bi_hemispheric = self.hemisphere_mask is not None and numpy.unique(self.hemisphere_mask).size > 1

        if self.triangle_normals is None or self.triangle_normals.size == 0:
            self.log.debug("Triangle normals not available. Start to compute them.")
            self.compute_triangle_normals()
            self.log.debug("End computing triangles normals")

        if self.vertex_normals is None or self.vertex_normals.size == 0:
            self.log.debug("Vertex normals not available. Start to compute them.")
            self.compute_vertex_normals()
            self.log.debug("End computing vertex normals")

        if self._edge_lengths is None:
            self._edge_lengths = self.edge_lengths

    # from scientific surfaces
    _vertex_neighbours = None
    _vertex_triangles = None
    _triangle_centres = None
    _triangle_angles = None
    _triangle_areas = None
    _edges = None
    _number_of_edges = None
    _edge_lengths = None
    _edge_triangles = None

    def summary_info(self):
        """
        Gather scientifically interesting summary information from an instance
        of this datatype.
        """
        return {
            "Surface type": self.__class__.__name__,
            "Valid for simulations": self.valid_for_simulations,
            "Number of vertices": self.number_of_vertices,
            "Number of triangles": self.number_of_triangles,
            "Number of edges": self.number_of_edges,
            "Has two hemispheres": self.bi_hemispheric,
            "Edge lengths, mean (mm)": self.edge_mean_length,
            "Edge lengths, shortest (mm)": self.edge_min_length,
            "Edge lengths, longest (mm)": self.edge_max_length
        }

    def geodesic_distance(self, sources, max_dist=None, targets=None):
        """
        Calculate the geodesic distance between vertices of the surface using
        TVB's built-in parallel C++17 ``tvb.gdist`` engine (``_cpp.gdist``),
        falling back to external ``gdist`` only when unavailable.

        ``sources``: one or more indices into vertices, these are required,
            they specify the vertices from which the distance is calculated.
            NOTE: if multiple sources are provided then the distance returned
            is the shortest from the closest source.
        ``max_dist``: find the distance to vertices out as far as max_dist.
        ``targets``: one or more indices into vertices,.

        NOTE: Either ``targets`` or ``max_dist`` should be specified, but not
            both, specifying neither is equivalent to max_dist=1e100.

        NOTE: when max_dist is specifed, distances > max_dist are returned as
            numpy.inf

        If end_vertex is omitted the distance from the starting vertex to all
        vertices within max_dist will be returned, if max_dist is also omitted
        the distance to all vertices on the surface will be returned.

        """
        if max_dist is not None and targets is not None:
            raise ValueError("Specifying both targets and max_dist doesn't work.")

        if gdist is _TVB_GDIST_MODULE:
            max_d = gdist.GEODESIC_INF if max_dist is None else float(max_dist)
            return gdist.surface_compute_gdist(
                self,
                source_indices=sources,
                target_indices=targets,
                max_distance=max_d,
            )

        verts = numpy.ascontiguousarray(self.vertices, dtype=numpy.float64)
        tris = numpy.ascontiguousarray(self.triangles, dtype=numpy.int32)
        srcs = numpy.ascontiguousarray(sources, dtype=numpy.int32)
        if srcs.ndim == 0:
            srcs = srcs.reshape(1)
        kwd = {}

        if targets is not None:
            trgs = numpy.ascontiguousarray(targets, dtype=numpy.int32)
            if trgs.ndim == 0:
                trgs = trgs.reshape(1)
            kwd['target_indices'] = trgs

        if max_dist is not None:
            kwd['max_distance'] = max_dist

        dist = gdist.compute_gdist(verts, tris, source_indices=srcs, **kwd)
        return dist

    # TODO why two methods for this?
    def compute_geodesic_distance_matrix(self, max_dist):
        """
        Calculate a sparse matrix of the geodesic distance from each vertex to
        all vertices within max_dist of them on the surface,

        ``max_dist``: find the distance to vertices out as far as max_dist.

        NOTE: Compute time increases rapidly with max_dist and the memory
        efficiency of the sparse matrices decreases, so, don't use too large a
        value for max_dist...

        """
        if gdist is _TVB_GDIST_MODULE:
            dist = gdist.surface_local_gdist_matrix(self, max_distance=max_dist)
        else:
            dist = gdist.local_gdist_matrix(
                numpy.ascontiguousarray(self.vertices, dtype=numpy.float64),
                numpy.ascontiguousarray(self.triangles, dtype=numpy.int32),
                max_distance=max_dist,
            )

        self.geodesic_distance_matrix = dist

    @property
    def vertex_neighbours(self):
        """
        List of the set of neighbours for each vertex.
        """
        if self._vertex_neighbours is None:
            self._vertex_neighbours = self._find_vertex_neighbours()
        return self._vertex_neighbours

    def _find_vertex_neighbours(self):
        neighbours = [[] for _ in range(self.number_of_vertices)]
        for k in range(self.number_of_triangles):
            neighbours[self.triangles[k, 0]].append(self.triangles[k, 1])
            neighbours[self.triangles[k, 0]].append(self.triangles[k, 2])
            neighbours[self.triangles[k, 1]].append(self.triangles[k, 0])
            neighbours[self.triangles[k, 1]].append(self.triangles[k, 2])
            neighbours[self.triangles[k, 2]].append(self.triangles[k, 0])
            neighbours[self.triangles[k, 2]].append(self.triangles[k, 1])

        neighbours = list(map(frozenset, neighbours))

        return neighbours

    @property
    def vertex_triangles(self):
        """
        List of the set of triangles surrounding each vertex.
        """
        if self._vertex_triangles is None:
            self._vertex_triangles = self._find_vertex_triangles()
        return self._vertex_triangles

    def _find_vertex_triangles(self):
        # self.attr calls __get__@type_mapped which is performance sensitive here
        triangles = self.triangles

        vertex_triangles = [[] for _ in range(self.number_of_vertices)]
        for k in range(self.number_of_triangles):
            vertex_triangles[triangles[k, 0]].append(k)
            vertex_triangles[triangles[k, 1]].append(k)
            vertex_triangles[triangles[k, 2]].append(k)

        vertex_triangles = list(map(frozenset, vertex_triangles))

        return vertex_triangles

    def nth_ring(self, vertex, neighbourhood=2, contains=False):
        """
        Return the vertices of the nth ring around a given vertex, defaults to
        neighbourhood=2. NOTE: if you want neighbourhood=1 then you should
        directly access the property vertex_neighbours, ie use
        surf_obj.vertex_neighbours[vertex] setting contains=True returns all
        vertices from rings 1 to n inclusive.
        """
        ring = {vertex}
        local_vertices = {vertex}

        for _ in range(neighbourhood):
            neighbours = [self.vertex_neighbours[indx] for indx in ring]
            neighbours = set(vert for subset in neighbours for vert in subset)
            ring = neighbours.difference(local_vertices)
            local_vertices.update(ring)

        if contains:
            local_vertices.discard(vertex)
            return frozenset(local_vertices)
        return frozenset(ring)

    def compute_triangle_normals(self):
        """Calculates triangle normals."""
        tri_u = self.vertices[self.triangles[:, 1], :] - self.vertices[self.triangles[:, 0], :]
        tri_v = self.vertices[self.triangles[:, 2], :] - self.vertices[self.triangles[:, 0], :]

        tri_norm = numpy.cross(tri_u, tri_v)
        norms = numpy.sqrt(numpy.sum(tri_norm ** 2, axis=1, keepdims=True))
        tri_normals = numpy.zeros_like(tri_norm, dtype=numpy.float64)
        numpy.divide(tri_norm, norms, out=tri_normals, where=norms > 0.0)
        self.triangle_normals = tri_normals
        self.log.debug("triangle_normals")
        self.log.debug(narray_describe(self.triangle_normals))

    def compute_vertex_normals(self):
        """
        Estimates vertex normals, based on triangle normals weighted by the
        angle they subtend at each vertex (vectorized via ``np.add.at``).
        """
        n_v = self.number_of_vertices or self.vertices.shape[0]
        tris = numpy.asarray(self.triangles, dtype=numpy.int64)
        tri_angles = numpy.asarray(self.triangle_angles, dtype=numpy.float64)
        tri_norms = numpy.asarray(self.triangle_normals, dtype=numpy.float64)
        if tri_norms.size == 0 or tri_norms.shape != (tris.shape[0], 3):
            self.compute_triangle_normals()
            tri_norms = numpy.asarray(self.triangle_normals, dtype=numpy.float64)

        vert_norms = numpy.zeros((n_v, 3), dtype=numpy.float64)
        w_sum = numpy.zeros(n_v, dtype=numpy.float64)
        if tris.size > 0:
            tn_valid = (
                numpy.all(numpy.isfinite(tri_norms), axis=1)
                & (numpy.sum(tri_norms * tri_norms, axis=1) > 0.0)
            )
            w_corners = numpy.where(
                tn_valid[:, numpy.newaxis] & numpy.isfinite(tri_angles) & (tri_angles > 0.0),
                tri_angles,
                0.0,
            )
            flat_v = tris.ravel()
            flat_w = w_corners.ravel()
            numpy.add.at(w_sum, flat_v, flat_w)
            valid_c = flat_w > 0.0
            if numpy.any(valid_c):
                tri_rep = numpy.repeat(tri_norms, 3, axis=0)
                numpy.add.at(vert_norms, flat_v[valid_c], tri_rep[valid_c] * flat_w[valid_c, numpy.newaxis])

        good_w = numpy.isfinite(w_sum) & (w_sum > 0.0)
        vert_norms[good_w] /= w_sum[good_w, numpy.newaxis]
        vn_len = numpy.sqrt(numpy.sum(vert_norms * vert_norms, axis=1))
        good_n = good_w & numpy.isfinite(vn_len) & (vn_len > 0.0)
        vert_norms[good_n] /= vn_len[good_n, numpy.newaxis]

        bad_mask = ~good_n
        bad_normal_count = int(numpy.count_nonzero(bad_mask))
        if bad_normal_count:
            # If incident triangles are degenerate/absent or cancel, fall back to unit position vector
            pos = numpy.asarray(self.vertices[bad_mask], dtype=numpy.float64)
            pos_norm = numpy.sqrt(numpy.sum(pos * pos, axis=1))
            pos_ok = numpy.isfinite(pos_norm) & (pos_norm > 0.0)
            fallback = numpy.zeros_like(pos, dtype=numpy.float64)
            fallback[pos_ok] = pos[pos_ok] / pos_norm[pos_ok, numpy.newaxis]
            vert_norms[bad_mask] = fallback
            self.log.warning(" %d vertices have bad normals" % bad_normal_count)
        self.vertex_normals = vert_norms
        self.log.debug("vertex_normals")
        self.log.debug(narray_describe(self.vertex_normals))

    @property
    def triangle_areas(self):
        """An array specifying the area of the triangles making up a surface."""
        if self._triangle_areas is None:
            self._triangle_areas = self._find_triangle_areas()
        return self._triangle_areas

    def _find_triangle_areas(self):
        """Calculates the area of triangles making up a surface."""
        tri_u = self.vertices[self.triangles[:, 1], :] - self.vertices[self.triangles[:, 0], :]
        tri_v = self.vertices[self.triangles[:, 2], :] - self.vertices[self.triangles[:, 0], :]

        tri_norm = numpy.cross(tri_u, tri_v)
        triangle_areas = numpy.sqrt(numpy.sum(tri_norm ** 2, axis=1)) / 2.0
        triangle_areas = triangle_areas[:, numpy.newaxis]
        self.log.debug("triangle_areas")
        self.log.debug(narray_describe(triangle_areas))

        return triangle_areas

    @property
    def triangle_centres(self):
        """
        An array specifying the location of triangle centres.
        """
        if self._triangle_centres is None:
            self._triangle_centres = self._find_triangle_centres()
        return self._triangle_centres

    def _find_triangle_centres(self):
        """
        Calculate the location of the centre of all triangles comprising the mesh surface.
        """
        tri_verts = self.vertices[self.triangles, :]
        tri_centres = numpy.mean(tri_verts, axis=1)
        self.log.debug("tri_centres")
        self.log.debug(narray_describe(tri_centres))
        return tri_centres

    @property
    def triangle_angles(self):
        """
        An array containing the inner angles for each triangle, same shape as triangles.
        """
        if self._triangle_angles is None:
            self._triangle_angles = self._find_triangle_angles()
        return self._triangle_angles

    def _normalized_edge_vectors(self):
        """ for triangle abc computes the normalized vector edges b-a c-a c-b """
        tri_verts = self.vertices[self.triangles].astype(numpy.float64, copy=True)
        tri_verts[:, 2, :] -= tri_verts[:, 0, :]
        tri_verts[:, 1, :] -= tri_verts[:, 0, :]
        tri_verts[:, 0, :] = tri_verts[:, 2, :] - tri_verts[:, 1, :]
        # normalize safely; leave zero-length edges as NaN without divide-by-zero warnings
        norms = numpy.sqrt(numpy.sum(tri_verts ** 2, axis=2, keepdims=True))
        out = numpy.full_like(tri_verts, numpy.nan, dtype=numpy.float64)
        numpy.divide(tri_verts, norms, out=out, where=norms > 0.0)
        return out

    def _find_triangle_angles(self):
        """
        Calculates the inner angles of all the triangles which make up a surface
        """

        def _angle(a, b):
            """ Angle between normalized vectors. <a|b> = cos(alpha)"""
            return numpy.arccos(numpy.clip(numpy.sum(a * b, axis=1, keepdims=True), -1.0, 1.0))

        edges = self._normalized_edge_vectors()
        a0 = _angle(edges[:, 1, :], edges[:, 2, :])
        a1 = _angle(edges[:, 0, :], - edges[:, 1, :])
        a2 = numpy.pi - a0 - a1
        angles = numpy.hstack([a0, a1, a2])
        self.log.debug("triangle_angles")
        self.log.debug(narray_describe(angles))

        return angles

    @property
    def edges(self):
        """
        A sorted list of the two element tuples(vertex_0, vertex_1) representing
        the edges of the mesh.
        """
        if self._edges is None:
            self._edges = self._find_edges()
        return self._edges

    def _find_edges(self):
        """
        Find all the edges of the mesh surface, return them sorted as a list of
        two element tuple, where the elements are vertex indices.
        """
        v0 = numpy.vstack((self.triangles[:, 0][:, numpy.newaxis],
                           self.triangles[:, 0][:, numpy.newaxis],
                           self.triangles[:, 1][:, numpy.newaxis]))
        v1 = numpy.vstack((self.triangles[:, 1][:, numpy.newaxis],
                           self.triangles[:, 2][:, numpy.newaxis],
                           self.triangles[:, 2][:, numpy.newaxis]))
        edges = numpy.hstack((v0, v1))
        edges.sort(axis=1)
        edges = set(tuple(edges[k]) for k in range(edges.shape[0]))
        edges = sorted(edges)
        return edges

    @property
    def number_of_edges(self):
        """
        The number of edges making up the mesh surface.
        """
        if self._number_of_edges is None:
            try:
                self._number_of_edges = len(self.edges)
            except Exception:
                return 0
        return self._number_of_edges

    @property
    def edge_lengths(self):
        """
        The length of the edges defined in the ``edges`` attribute.

        Calculate the Euclidean distance between the pair of vertices that
        define the edges in the ``edges`` attribute, when missing.
        """
        if self._edge_lengths is None:
            elem = numpy.sqrt(((self.vertices[self.edges, :][:, 0, :] -
                                self.vertices[self.edges, :][:, 1, :]) ** 2).sum(axis=1))

            self.edge_mean_length = float(elem.mean())
            self.edge_min_length = float(elem.min())
            self.edge_max_length = float(elem.max())

            self._edge_lengths = elem
        return self._edge_lengths

    @property
    def edge_triangles(self):
        """
        List of the pairs of triangles sharing an edge.
        """
        if self._edge_triangles is None:
            self._edge_triangles = self._find_edge_triangles()
        return self._edge_triangles

    def _find_edge_triangles(self):
        triangles = [None] * self.number_of_edges
        for k in range(self.number_of_edges):
            triangles[k] = (frozenset(self.vertex_triangles[self.edges[k][0]]) &
                            frozenset(self.vertex_triangles[self.edges[k][1]]))
        return triangles

    def compute_topological_constants(self):
        """
        Returns a 4 tuple:
         * the Euler characteristic number
         * indices for any isolated vertices
         * indices of edges where the surface is pinched
         * indices of edges that border holes in the surface
        We call isolated vertices those who do not belong to at least 3 triangles.
        """
        euler = self.number_of_vertices + self.number_of_triangles - self.number_of_edges
        triangles_per_vertex = numpy.array(list(map(len, self.vertex_triangles)))
        isolated = numpy.nonzero(triangles_per_vertex < 3)
        triangles_per_edge = numpy.array(list(map(len, self.edge_triangles)))
        pinched_off = numpy.nonzero(triangles_per_edge > 2)
        holes = numpy.nonzero(triangles_per_edge < 2)
        return euler, isolated[0], pinched_off[0], holes[0]

    def validate_topology_for_simulations(self):
        """
        Validates if this surface can be used in simulations.
        The surface should be topologically equivalent to one or two closed spheres.
        It should not contain isolated vertices.
        It should not be pinched or have holes: all edges must belong to 2 triangles.
        The allowance for one or two closed surfaces is because the skull/etc
        should be represented by a single closed surface and we typically
        represent the cortex as one closed surface per hemisphere.

        :return: a ValidationResult
        """
        r = ValidationResult(self.log)

        euler, isolated, pinched_off, holes = self.compute_topological_constants()

        # The Euler characteristic for a 2D sphere embedded in a 3D space is 2.
        # This should be 2 or 4 -- meaning one or two closed topologically spherical surfaces
        if euler not in (2, 4):
            r.add_warning("Topologically not 1 or 2 spheres.", "Euler characteristic: " + str(euler))

        if len(isolated):
            r.add_warning("Has isolated vertices.", "Offending indices: \n" + str(isolated))

        if len(pinched_off):
            r.add_warning("Surface is pinched off.",
                          "These are edges with more than 2 triangles: \n" + str(pinched_off))

        if len(holes):
            r.add_warning("Has holes.", "Free boundaries: \n" + str(holes))

        return r

    def laplace_beltrami(self, fv, h=1.0):
        """
        Evaluates the discrete Laplace-Beltrami operator for a given vertex-wise function
        and geodesic distance matrix. From Belkin 2008:

        Let K be a mesh in R^3, with V its set of vertices. For face t in K, the number of vertices in t is #t, and
        V(t) is the set of vertices in t. For a function f : V -> R, this produces another function L_K^h f : V -> R,
        and L_K^h is computed for any w in V,

          L_K^h f (w) = 1 / (4 pi h^2) sum_{t in K} area(t) / #t sum_{p in V(t)} exp(-||p - w||^2/(4*h)) (f(p) - f(w))


        .. note::
            Legacy dense-matrix Belkin (2008) implementation. For cortical
            eigenmodes and large meshes, prefer the sparse O(V)-memory FEM
            operator :meth:`cotangent_lbo` and :meth:`eigenmodes`.

        :param fv: a function evaluated on each vertex, shape (n, )
        :param h: default 1.0
        :return: matrix of evaluated L-B operator

        """

        fv_arr = numpy.asarray(fv, dtype=numpy.float64)
        assert fv_arr.shape[0] == self.vertices.shape[0]
        assert hasattr(self, 'geodesic_distance_matrix')

        n_v = self.vertices.shape[0]
        tris = numpy.asarray(self.triangles, dtype=numpy.int64)
        areas = numpy.asarray(self.triangle_areas, dtype=numpy.float64).ravel()
        v_area = numpy.zeros(n_v, dtype=numpy.float64)
        if tris.size > 0:
            numpy.add.at(v_area, tris.ravel(), numpy.repeat(areas / 3.0, 3))

        gd = self.geodesic_distance_matrix
        is_sparse = scipy.sparse.issparse(gd)
        inv_4h = -1.0 / (4.0 * float(h))
        inv_norm = 1.0 / (4.0 * numpy.pi * float(h) ** 2)
        lbo = numpy.empty((n_v,) + fv_arr.shape[1:], dtype=numpy.float64)
        chunk = 512
        for w0 in range(0, n_v, chunk):
            w1 = min(n_v, w0 + chunk)
            gd_blk = gd[w0:w1, :].toarray() if is_sparse else gd[w0:w1, :]
            gd_blk = numpy.asarray(gd_blk, dtype=numpy.float64)
            wk = numpy.exp(gd_blk * gd_blk * inv_4h) * v_area[numpy.newaxis, :]
            row_sum = wk.sum(axis=1)
            if fv_arr.ndim == 1:
                lbo[w0:w1] = (wk @ fv_arr - row_sum * fv_arr[w0:w1]) * inv_norm
            else:
                rs_shape = (row_sum.shape[0],) + (1,) * (fv_arr.ndim - 1)
                lbo[w0:w1] = (
                    numpy.tensordot(wk, fv_arr, axes=([1], [0]))
                    - row_sum.reshape(rs_shape) * fv_arr[w0:w1]
                ) * inv_norm

        return lbo

    def _cotangent_lbo_scaled(self, clamp=50.0):
        """Assemble cotangent stiffness and unit-coordinate lumped mass with coordinate scale."""
        import scipy.sparse as sp

        verts = numpy.asarray(self.vertices, dtype=numpy.float64)
        tris = numpy.asarray(self.triangles, dtype=numpy.int64)
        v_centered = verts - numpy.mean(verts, axis=0, keepdims=True) if verts.shape[0] else verts
        raw_scale = float(numpy.max(numpy.abs(v_centered))) if v_centered.size else 0.0
        scale = raw_scale if (raw_scale > 0.0 and numpy.isfinite(raw_scale)) else 1.0
        verts_u = v_centered / scale

        v0 = verts_u[tris[:, 0]]
        v1 = verts_u[tris[:, 1]]
        v2 = verts_u[tris[:, 2]]
        e0, e1, e2 = v2 - v1, v0 - v2, v1 - v0

        area_u = 0.5 * numpy.linalg.norm(numpy.cross(e2, -e1), axis=1)
        area_safe = numpy.maximum(area_u, 1e-12)
        lim = float(clamp)
        c0_raw = numpy.sum(-e1 * e2, axis=1) / (2.0 * area_safe)
        c1_raw = numpy.sum(-e2 * e0, axis=1) / (2.0 * area_safe)
        c2_raw = numpy.sum(-e0 * e1, axis=1) / (2.0 * area_safe)
        clamped_mask = (numpy.abs(c0_raw) > lim) | (numpy.abs(c1_raw) > lim) | (numpy.abs(c2_raw) > lim)
        c0 = numpy.clip(c0_raw, -lim, lim)
        c1 = numpy.clip(c1_raw, -lim, lim)
        c2 = numpy.clip(c2_raw, -lim, lim)
        if numpy.any(clamped_mask):
            # Independent [-lim, lim] clipping breaks the cotangent identity and can yield
            # negative stiffness eigenvalues; zero negative cotangents on clamped triangles
            # so each clamped triangle stiffness matrix stays PSD.
            c0 = numpy.where(clamped_mask, numpy.maximum(c0, 0.0), c0)
            c1 = numpy.where(clamped_mask, numpy.maximum(c1, 0.0), c1)
            c2 = numpy.where(clamped_mask, numpy.maximum(c2, 0.0), c2)
            warnings.warn(
                f"Surface.cotangent_lbo clamped {int(numpy.sum(clamped_mask))}/{tris.shape[0]} "
                f"sliver triangle(s) to non-negative weights (clamp={lim}) to preserve PSD.",
                UserWarning,
                stacklevel=3,
            )
        c0 *= 0.5
        c1 *= 0.5
        c2 *= 0.5

        i0, i1, i2 = tris[:, 0], tris[:, 1], tris[:, 2]
        rows = numpy.concatenate([i1, i2, i2, i0, i0, i1, i0, i1, i2])
        cols = numpy.concatenate([i2, i1, i0, i2, i1, i0, i0, i1, i2])
        vals = numpy.concatenate([-c0, -c0, -c1, -c1, -c2, -c2, c1 + c2, c0 + c2, c0 + c1])
        n = verts_u.shape[0]
        stiffness = sp.csr_matrix((vals, (rows, cols)), shape=(n, n)).tocsc()

        mass_diag_u = numpy.zeros(n, dtype=numpy.float64)
        a3 = area_safe / 3.0
        numpy.add.at(mass_diag_u, i0, a3)
        numpy.add.at(mass_diag_u, i1, a3)
        numpy.add.at(mass_diag_u, i2, a3)
        mass_u_max = float(numpy.max(mass_diag_u)) if mass_diag_u.size else 0.0
        mass_u_floor = max(1e-12 * mass_u_max, numpy.finfo(numpy.float64).tiny) if mass_u_max > 0.0 else 1e-12
        mass_u = sp.diags(numpy.maximum(mass_diag_u, mass_u_floor), format="csc")
        return stiffness, mass_u, scale

    def cotangent_lbo(self, clamp=50.0):
        """Assemble sparse FEM cotangent Laplace-Beltrami stiffness and lumped mass matrices.

        Returns ``(stiffness, mass)`` as ``scipy.sparse.csc_matrix`` objects of
        shape ``(V, V)`` using O(V) memory (suitable for ``cortex_16384`` and
        larger meshes without allocating a dense geodesic distance matrix).
        """
        stiffness, mass_u, scale = self._cotangent_lbo_scaled(clamp=clamp)
        return stiffness, mass_u * (scale * scale)

    def eigenmodes(self, n_modes=50, method="cotangent", mass_normalized=True, clamp=50.0):
        """Compute the smallest Laplace-Beltrami geometric eigenmodes of the surface.

        Returns an :class:`EigenmodesResult` namedtuple ``(evals, evecs, wavelengths_mm, mass)``.
        """
        from collections import namedtuple
        import scipy.sparse.linalg as spla

        if method != "cotangent":
            raise ValueError(f"Unknown eigenmodes method {method!r}. Expected 'cotangent'.")
        stiffness, mass_u, scale = self._cotangent_lbo_scaled(clamp=clamp)
        n = stiffness.shape[0]
        if n < 3:
            raise ValueError(f"Surface.eigenmodes requires at least 3 vertices, got {n}.")
        k = max(1, min(int(n_modes), n - 2))
        evals_u, evecs_u = spla.eigsh(stiffness, k=k, M=mass_u, sigma=-1e-4, which="LM")
        order = numpy.argsort(evals_u.real)
        evals_u = numpy.maximum(evals_u[order].real, 0.0)
        evecs_u = evecs_u[:, order].real
        if mass_normalized:
            mu_diag = mass_u.diagonal()
            norms_u = numpy.sqrt(numpy.maximum(numpy.sum((evecs_u * evecs_u) * mu_diag[:, None], axis=0), 1e-18))
            evecs = (evecs_u / norms_u[None, :]) / scale
        else:
            evecs = evecs_u
        evals = evals_u / (scale * scale)
        mass = mass_u * (scale * scale)
        wavelengths = numpy.where(
            evals_u > 1e-12,
            (2.0 * numpy.pi / numpy.sqrt(numpy.maximum(evals_u, 1e-12))) * scale,
            numpy.inf,
        )
        result_cls = namedtuple("EigenmodesResult", ["evals", "evecs", "wavelengths_mm", "mass"])
        return result_cls(evals=evals, evecs=evecs, wavelengths_mm=wavelengths, mass=mass)

    @staticmethod
    def _coerce_lh_sign(axis, lh_sign):
        """Return +1 / -1 sign for left hemisphere along ``axis``."""
        if lh_sign is not None:
            val = float(lh_sign)
            if not numpy.isfinite(val) or val == 0.0:
                raise ValueError(f"lh_sign must be non-zero and finite; got {lh_sign!r}.")
            return 1 if val > 0.0 else -1
        return -1 if axis == 0 else 1

    def _resolve_lr_axis_and_sign(self, labels, n_comp, lr_axis=None, lh_sign=None):
        """Determine (axis, lh_sign) for geometric hemisphere selection."""
        if lr_axis is not None:
            axis = int(lr_axis)
            if axis not in (0, 1, 2):
                raise ValueError(f"lr_axis must be 0, 1, or 2; got {lr_axis!r}.")
            return axis, self._coerce_lh_sign(axis, lh_sign)

        means = numpy.array(
            [self.vertices[labels == c].mean(axis=0) for c in range(n_comp)],
            dtype=numpy.float64,
        )
        spans = means.max(axis=0) - means.min(axis=0)
        dom_axis = int(numpy.argmax(spans))
        use_dom = dom_axis != 1 and spans[dom_axis] > 2.0 * spans[1]
        axis = dom_axis if use_dom else 1
        msg = (
            f"Surface.extract_hemisphere has no region_mapping/connectivity metadata; "
            f"auto-detected dominant separation axis {axis} (span={spans[axis]:.2f} vs "
            f"y-span={spans[1]:.2f}). Pass lr_axis/lh_sign to override."
            if use_dom
            else "Surface.extract_hemisphere has no region_mapping/connectivity metadata; "
            "falling back to TVB PLS convention (y > 0 = LH). Pass lr_axis/lh_sign to override."
        )
        warnings.warn(msg, UserWarning, stacklevel=3)
        return axis, self._coerce_lh_sign(axis, lh_sign)

    def _select_hemisphere_component(
        self, labels, n_comp, want_lh, rm_arr, connectivity, *, lr_axis=None, lh_sign=None
    ):
        if rm_arr is not None and connectivity is not None:
            prefix = "l" if want_lh else "r"
            lbls = getattr(connectivity, "region_labels", None)
            if lbls is not None:
                matches = [
                    c for c in range(n_comp)
                    if all(
                        0 <= int(r) < len(lbls) and str(lbls[int(r)]).lower().startswith(prefix)
                        for r in numpy.unique(rm_arr[labels == c])
                        if int(r) >= 0
                    ) and numpy.any(rm_arr[labels == c] >= 0)
                ]
                if matches:
                    if len(matches) > 1:
                        warnings.warn(
                            f"Surface.extract_hemisphere found {len(matches)} matching connected components "
                            f"for side={'lh' if want_lh else 'rh'}; selecting the largest component.",
                            UserWarning,
                            stacklevel=3,
                        )
                    return max(matches, key=lambda c: int(numpy.sum(labels == c)))
        axis, sign = self._resolve_lr_axis_and_sign(labels, n_comp, lr_axis=lr_axis, lh_sign=lh_sign)
        comp_means = [float(self.vertices[labels == c, axis].mean()) for c in range(n_comp)]
        pick_max = want_lh if sign > 0 else not want_lh
        return int(numpy.argmax(comp_means) if pick_max else numpy.argmin(comp_means))

    def extract_hemisphere(
        self, side="lh", *, region_mapping=None, connectivity=None, lr_axis=None, lh_sign=None
    ):
        """Extract one hemisphere sub-mesh as a new surface instance.

        Parameters
        ----------
        side : {"lh", "rh", "left", "right"}, default="lh"
            Hemisphere to extract.
        region_mapping : RegionMapping or ndarray, optional
            Optional vertex-to-region mapping sliced to match the sub-mesh.
        connectivity : Connectivity, optional
            Optional connectivity used to verify hemisphere labels (``'l*'`` / ``'r*'``).
        lr_axis : {0, 1, 2}, optional
            Coordinate axis separating left/right hemispheres when metadata are absent.
            Defaults to dominant separation axis (with a warning) or TVB PLS axis ``1``.
        lh_sign : float, optional
            Sign of the left hemisphere relative to the right along ``lr_axis``
            (positive means larger coordinate is LH; negative means smaller is LH).
            Defaults to ``-1`` for ``lr_axis=0`` (RAS) and ``+1`` for ``lr_axis=1`` (PLS).

        Returns
        -------
        ``(sub_surface, vertex_idx, sub_region_map)``
        """
        import scipy.sparse as sp

        side_key = str(side).lower()
        if side_key in ("lh", "left", "l"):
            want_lh = True
        elif side_key in ("rh", "right", "r"):
            want_lh = False
        else:
            raise ValueError(f"Unknown hemisphere side {side!r}. Expected 'lh' or 'rh'.")

        verts = numpy.asarray(self.vertices, dtype=numpy.float64)
        tris = numpy.asarray(self.triangles, dtype=numpy.int64)
        n = verts.shape[0]
        rows = numpy.concatenate([tris[:, 0], tris[:, 1], tris[:, 2], tris[:, 1], tris[:, 2], tris[:, 0]])
        cols = numpy.concatenate([tris[:, 1], tris[:, 2], tris[:, 0], tris[:, 0], tris[:, 1], tris[:, 2]])
        adj = sp.csr_matrix((numpy.ones(rows.size, dtype=numpy.uint8), (rows, cols)), shape=(n, n))
        n_comp, labels = sp.csgraph.connected_components(adj, directed=False)
        if n_comp < 2:
            sub_rm = None
            if region_mapping is not None:
                sub_rm = numpy.asarray(getattr(region_mapping, "array_data", region_mapping), dtype=numpy.int32).copy()
            return type(self)(vertices=verts.copy(), triangles=tris.astype(numpy.int32).copy()), numpy.arange(n, dtype=numpy.int64), sub_rm

        rm_arr = None
        if region_mapping is not None:
            rm_arr = numpy.asarray(getattr(region_mapping, "array_data", region_mapping), dtype=numpy.int32)
        comp = self._select_hemisphere_component(
            labels, n_comp, want_lh, rm_arr, connectivity, lr_axis=lr_axis, lh_sign=lh_sign
        )
        mask = labels == comp
        v_idx = numpy.nonzero(mask)[0]
        remap = numpy.full(n, -1, dtype=numpy.int32)
        remap[v_idx] = numpy.arange(v_idx.size, dtype=numpy.int32)
        sub_tris = remap[tris[numpy.all(mask[tris], axis=1)]]
        sub_surf = type(self)(vertices=verts[v_idx], triangles=sub_tris)
        sub_rm = rm_arr[v_idx] if rm_arr is not None else None
        return sub_surf, v_idx, sub_rm

    def validate(self):
        self.number_of_vertices = self.vertices.shape[0]
        self.number_of_triangles = self.triangles.shape[0]

        if self.triangles.max() >= self.number_of_vertices:
            raise exceptions.ValidationException("There are triangles that index nonexistent vertices.")

        validation_result = self.validate_topology_for_simulations()

        self.valid_for_simulations = len(validation_result.warnings) == 0

        return validation_result

    @staticmethod
    def _triangles_to_lines(triangles):
        lines_array = []
        for a, b, c in triangles:
            lines_array.extend([a, b, b, c, c, a])
        return numpy.array(lines_array)

    def center(self):
        """
        Compute the center of the surface as the mean spot on all the three axes.
        """
        # is this different from return numpy.mean(self.vertices, axis=0) ?
        return [float(numpy.mean(self.vertices[:, 0])),
                float(numpy.mean(self.vertices[:, 1])),
                float(numpy.mean(self.vertices[:, 2]))]

    def compute_equation(self, focal_points, equation):
        """
        focal_points - a list of focal points. Used for specifying the vertices
        from which the distance is calculated.
        equation - the equation which should be evaluated
        """
        focal_points = numpy.array(focal_points, dtype=numpy.int32)
        dist = self.geodesic_distance(focal_points)
        return equation.evaluate(dist)


class WhiteMatterSurface(Surface):
    """White matter - gray matter interface surface."""
    surface_type = Final(field_type=str, default=SurfaceTypesEnum.WHITE_MATTER_SURFACE.value)


class CorticalSurface(Surface):
    """Cortical or pial surface."""
    surface_type = Final(field_type=str, default=SurfaceTypesEnum.CORTICAL_SURFACE.value)


class SkinAir(Surface):
    """Skin - air interface surface."""
    surface_type = Final(field_type=str, default=SurfaceTypesEnum.SKIN_AIR_SURFACE.value)

    @classmethod
    def from_file(cls, source_file="outer_skin_4096.zip"):
        return super(SkinAir, cls).from_file(source_file)


class BrainSkull(Surface):
    """Brain - inner skull interface surface."""
    surface_type = Final(field_type=str, default=SurfaceTypesEnum.BRAIN_SKULL_SURFACE.value)

    @classmethod
    def from_file(cls, source_file="inner_skull_4096.zip"):
        return super(BrainSkull, cls).from_file(source_file)


class SkullSkin(Surface):
    """Outer-skull - scalp interface surface."""
    surface_type = Final(field_type=str, default=SurfaceTypesEnum.SKULL_SKIN_SURFACE.value)

    @classmethod
    def from_file(cls, source_file="outer_skull_4096.zip"):
        return super(SkullSkin, cls).from_file(source_file)


class EEGCap(Surface):
    """EEG cap surface."""
    surface_type = Final(field_type=str, default=SurfaceTypesEnum.EEG_CAP_SURFACE.value)

    @classmethod
    def from_file(cls, source_file="scalp_1082.zip"):
        return super(EEGCap, cls).from_file(source_file)


class FaceSurface(Surface):
    """Face surface."""
    surface_type = Final(field_type=str, default=SurfaceTypesEnum.FACE_SURFACE.value)

    @classmethod
    def from_file(cls, source_file="face_8614.zip"):
        return super(FaceSurface, cls).from_file(source_file)


def make_surface(surface_type):
    """
    Build a Surface instance, based on an input type
    :param surface_type: one of the supported surface types
    :return: Instance of the corresponding surface lass, or None
    """
    if surface_type in [SurfaceTypesEnum.CORTICAL_SURFACE.value, "Pial"] or surface_type.startswith("Cortex"):
        return CorticalSurface()
    elif surface_type == SurfaceTypesEnum.BRAIN_SKULL_SURFACE.value:
        return BrainSkull()
    elif surface_type == SurfaceTypesEnum.SKULL_SKIN_SURFACE.value:
        return SkullSkin()
    elif surface_type in [SurfaceTypesEnum.SKIN_AIR_SURFACE.value, "SkinAir"]:
        return SkinAir()
    elif surface_type == SurfaceTypesEnum.EEG_CAP_SURFACE.value:
        return EEGCap()
    elif surface_type == SurfaceTypesEnum.FACE_SURFACE.value:
        return FaceSurface()
    elif surface_type == SurfaceTypesEnum.WHITE_MATTER_SURFACE.value:
        return WhiteMatterSurface()

    return None


def center_vertices(vertices):
    """
    Centres the vertices using means along axes.
    :param vertices: a numpy array of shape (n, 3)
    :returns: the centered array
    """
    return vertices - numpy.mean(vertices, axis=0).reshape((1, 3))

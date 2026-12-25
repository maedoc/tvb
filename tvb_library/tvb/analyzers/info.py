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
This module implements information theoretic analyses. 

TODO: Fix docstring of sampen
TODO: Convert sampen to a traited class
TODO: Fix compatibility with  Python 3 and recent numpy

.. moduleauthor:: Marmaduke Woodman <marmaduke.woodman@univ-amu.fr>

"""
import warnings
import numpy


def _count_template_matches_chebyshev(y_arr, m_val, r_val, abs_fn=numpy.abs):
    """Count strict ``||x_i - x_j||_inf < r`` template pairs for dims ``m`` and ``m+1``."""
    n_tpl = y_arr.size - m_val
    if not (r_val > 0.0) or numpy.isnan(r_val) or n_tpl < 2:
        return 0, 0
    from numpy.lib.stride_tricks import sliding_window_view

    y1 = sliding_window_view(y_arr[:-1], m_val)
    fin1 = numpy.all(numpy.isfinite(y1), axis=1)
    if numpy.all(fin1):
        orig_idx = None
        sub1 = y1
    else:
        orig_idx = numpy.flatnonzero(fin1)
        sub1 = y1[orig_idx]
    if sub1.shape[0] < 2:
        return 0, 0
    if numpy.isposinf(r_val):
        last = y_arr[m_val:] if orig_idx is None else y_arr[orig_idx + m_val]
        if numpy.all(numpy.abs(sub1) < 1e300) and numpy.all(
            (~numpy.isfinite(last)) | (numpy.abs(last) < 1e300)
        ):
            c1 = sub1.shape[0] * (sub1.shape[0] - 1) // 2
            n_fin_last = int(numpy.count_nonzero(numpy.isfinite(last)))
            c2 = n_fin_last * (n_fin_last - 1) // 2
            return int(c1), int(c2)
        c1 = 0
        c2 = 0
        with numpy.errstate(over="ignore", invalid="ignore"):
            for i in range(sub1.shape[0] - 1):
                d1 = numpy.max(abs_fn(sub1[i + 1 :] - sub1[i]), axis=1)
                m1 = d1 < r_val
                if not numpy.any(m1):
                    continue
                c1 += int(numpy.count_nonzero(m1))
                li = last[i]
                if numpy.isfinite(li):
                    c2 += int(numpy.count_nonzero(abs_fn(last[i + 1 :][m1] - li) < r_val))
        return c1, c2
    from scipy.spatial import cKDTree

    # cKDTree.query_pairs uses <= r; filter strictly < r for exact parity.
    pairs = cKDTree(sub1).query_pairs(r=float(r_val), p=numpy.inf, output_type="ndarray")
    if pairs.shape[0] == 0:
        return 0, 0
    pi, pj = pairs[:, 0], pairs[:, 1]
    d1 = numpy.max(abs_fn(sub1[pi] - sub1[pj]), axis=1)
    keep1 = d1 < r_val
    c1 = int(numpy.count_nonzero(keep1))
    if c1 == 0:
        return 0, 0
    if orig_idx is None:
        gi, gj = pi[keep1], pj[keep1]
    else:
        gi, gj = orig_idx[pi[keep1]], orig_idx[pj[keep1]]
    with numpy.errstate(invalid="ignore"):
        c2 = int(numpy.count_nonzero(abs_fn(y_arr[gi + m_val] - y_arr[gj + m_val]) < r_val))
    return c1, c2


def sampen(y, m=2, r=None, qse=False, taus=1, info=False,
           tile=numpy.tile, na=numpy.newaxis, abs=numpy.abs,
           log=numpy.log, r_=numpy.r_):
    """
    Computes (quadratic) sample entropy of a given input signal y, with
    embedding dimension n, and a match tolerance of r (ref 2). If an array
    of scale factors, taus, are given, the signal will be coarsened by each
    factor and a corresponding entropy will be computed (ref 1). If no value
    for r is given, it will be set to 0.15*y.std().

    Currently, the implementation is lazy and expects or coerces scale factors
    to integer values.

    With qse=False (default), standard sample entropy ``-log(p)`` is returned.
    With qse=True, the probability p is normalized by ``2 * r``, giving the
    quadratic sample entropy such that results from different values of r can
    be meaningfully compared (ref 2).

    When template match count ``c1 == 0``, ``p`` and ``e`` are returned as
    ``numpy.nan`` without raising a divide-by-zero warning. When ``c1 > 0`` and
    ``c2 == 0``, ``p`` is ``0.0`` and ``e`` is ``numpy.inf``.

    ref 1: Costa, M., Goldberger, A. L., and Peng C.-K. (2002) Multiscale Entropy
            Analysis of Complex Physiologic Time Series. Phys Rev Lett 89 (6).

    ref 2: Lake, D. E. and Moorman, J. R. (2010) Accurate estimation of entropy
            in very short physiological time series. Am J Physiol Heart Circ Physiol


    To check that algorithm is working, look at ref 1, fig 1, and run 
    
    >>> sampen(numpy.random.randn(3*10000), r=.15, taus=numpy.r_[1:20], qse=False, m=2)

    """

    # convert input to 1-D float64 array (supports Python lists/tuples)
    y = numpy.asarray(y, dtype=numpy.float64).ravel()

    # if multiple scales given, run on each
    if isinstance(taus, (list, tuple, numpy.ndarray)):
        results = [
            sampen(y, m=m, r=r, qse=qse, taus=int(tau), info=info,
                   tile=tile, na=na, abs=abs, log=log, r_=r_)
            for tau in taus
        ]
        return results if info else numpy.array(results)

    m = int(m)
    taus = int(taus)
    if m < 1:
        raise ValueError(f"Embedding dimension m must be >= 1, got {m}.")
    if taus < 1:
        raise ValueError(f"Scale factor taus must be >= 1, got {taus}.")

    # default value of r (computed on uncoarsened signal per Costa et al. 2002)
    if r is None:
        r = 0.15 * y.std()

    # if we have a scale factor, coarsen time series 
    if taus > 1:
        y = y[:y.shape[0] // taus * taus].reshape((-1, taus)).mean(axis=1)

    if y.size <= m + 1:
        raise ValueError(
            f"Coarsened signal length ({y.size}) must be > m + 1 ({m + 1})."
        )

    c1, c2 = _count_template_matches_chebyshev(y, m, float(r), abs_fn=abs)

    # ref 2, last paragraph of methods, warn inaccurate estimate
    if c2 < 5:
        warnings.warn("m+1 template match count is low, %d < 5" % c2, UserWarning, stacklevel=2)

    if c1 == 0:
        p = numpy.nan
        e = numpy.nan
    elif c2 == 0:
        p = 0.0
        e = numpy.inf
    else:
        p = c2 * 1.0 / c1
        e = -log(p / (2 * r) if qse else p)
        if e == 0.0:
            e = numpy.float64(0.0)

    if info:
        return e, p, c2, c1
    else:
        return e

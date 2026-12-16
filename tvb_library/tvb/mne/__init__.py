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
Deep MNE-Python <-> The Virtual Brain (TVB) integration package.

``mne`` is strictly optional for ``tvb-library``. Importing ``tvb.mne`` or
``tvb.mne.connectome`` does not import ``mne``; MNE-dependent functions import
``mne`` lazily and raise a clear ``ImportError`` if ``mne`` is not installed.
"""

from __future__ import annotations

from tvb.mne.connectome import LatentConnectome, connectivity_from_mne, is_medial_wall_label
from tvb.mne.csd import csd_from_mne, spectrum_from_mne, tvb_csd_to_mne
from tvb.mne.forward import (
    ForwardOperator,
    forward_operator_from_mne,
    group_seeg_bipolar_pairs,
    project_seeg_to_parcels,
    vep_inv_square_operator,
)
from tvb.mne.io import (
    epochs_to_tvb,
    evoked_to_tvb,
    raw_to_tvb,
    sensors_from_mne_info,
    stc_to_tvb,
    tvb_to_evoked,
    tvb_to_raw,
    tvb_to_stc,
)
from tvb.mne.patch import (
    CorticalPatch,
    PatchFitResult,
    PatchForward,
    build_local_field_connectivity,
    build_local_field_lengths,
    build_patch_mosaic_simulator,
    extract_cortical_patch,
    fit_neural_field_patch,
    geodesic_gaussian_kernel,
    patch_vertex_forward,
)
from tvb.mne.simulation import TVBSourceSimulator
from tvb.mne.sleep import (
    CANONICAL_SLEEP_BANDS,
    CANONICAL_SLEEP_STAGES,
    STAGE_MAP,
    SleepBifurcationReport,
    SleepStageSpectra,
    SleepTrajectoryFitResult,
    StageBifurcationPoint,
    StageFitSummary,
    compute_stage_bifurcation_margins,
    extract_sleep_stage_spectra,
    fit_sleep_stage_trajectory,
)
from tvb.mne.tfr import (
    TFRResult,
    band_envelope_from_mne,
    envelope_target_from_mne,
    stft_tokens_from_mne,
    tfr_from_mne,
)

__all__ = [
    "CANONICAL_SLEEP_BANDS",
    "CANONICAL_SLEEP_STAGES",
    "CorticalPatch",
    "ForwardOperator",
    "LatentConnectome",
    "PatchFitResult",
    "PatchForward",
    "STAGE_MAP",
    "SleepBifurcationReport",
    "SleepStageSpectra",
    "SleepTrajectoryFitResult",
    "StageBifurcationPoint",
    "StageFitSummary",
    "TFRResult",
    "TVBSourceSimulator",
    "band_envelope_from_mne",
    "build_local_field_connectivity",
    "build_local_field_lengths",
    "build_patch_mosaic_simulator",
    "compute_stage_bifurcation_margins",
    "connectivity_from_mne",
    "csd_from_mne",
    "envelope_target_from_mne",
    "epochs_to_tvb",
    "evoked_to_tvb",
    "extract_cortical_patch",
    "extract_sleep_stage_spectra",
    "fit_neural_field_patch",
    "fit_sleep_stage_trajectory",
    "forward_operator_from_mne",
    "geodesic_gaussian_kernel",
    "group_seeg_bipolar_pairs",
    "is_medial_wall_label",
    "patch_vertex_forward",
    "project_seeg_to_parcels",
    "raw_to_tvb",
    "sensors_from_mne_info",
    "spectrum_from_mne",
    "stc_to_tvb",
    "stft_tokens_from_mne",
    "tfr_from_mne",
    "tvb_csd_to_mne",
    "tvb_to_evoked",
    "tvb_to_raw",
    "tvb_to_stc",
    "vep_inv_square_operator",
]

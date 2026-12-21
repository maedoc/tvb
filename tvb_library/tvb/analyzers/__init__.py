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

from tvb.analyzers.metric_variance_global import compute_variance_global_metric
from tvb.analyzers.metric_kuramoto_index import compute_kuramoto_index_metric
from tvb.analyzers.metric_proxy_metastability import compute_proxy_metastability_metric
from tvb.analyzers.metric_variance_of_node_variance import compute_variance_of_node_variance_metric
from tvb.analyzers import complexity, control, fcd, fmri_balloon, gsp_evoked, phase_synchrony, spectral, surrogates, waves
from tvb.analyzers.gsp_evoked import (
    compute_structural_decoupling_index,
    extract_ccep_n1_latency,
)
from tvb.analyzers.complexity import (
    compute_fluidity,
    compute_higuchi_fd,
    compute_lzc,
    compute_pcist,
    compute_spectral_entropy,
)
from tvb.analyzers.control import (
    average_controllability,
    controllability_gramian,
    langevin_thermodynamics,
    lyapunov_lagged_fc,
    minimum_control_energy,
    modal_controllability,
    time_reversal_asymmetry,
)
from tvb.analyzers.fcd import (
    balance_fic,
    balance_fic_analytical,
    compute_fc,
    compute_ph_fcd,
    compute_phase_interaction_matrix,
    compute_sw_fcd,
    fcd_ks_distance,
)
from tvb.analyzers.phase_synchrony import (
    compute_gim,
    compute_gim_matrix,
    compute_kuramoto_order,
    compute_pac_mi,
    compute_plv,
)
from tvb.analyzers.fmri_balloon import BALLOON_PRESETS, BalloonModel, apply_balloon_windkessel
from tvb.analyzers.spectral import (
    compute_bandpower,
    compute_peak_frequency,
    compute_welch_psd,
    detrend_one_over_f,
)
from tvb.analyzers.surrogates import (
    circular_shift_surrogates,
    phase_randomize_surrogate,
)
from tvb.analyzers.waves import (
    amplitude_turbulence,
    circular_linear_corr,
    cross_scale_information_cascade,
    detect_phase_waves,
    information_cascade,
    local_kuramoto_order,
)

METRICS = {'GlobalVariance': compute_variance_global_metric,
           'KuramotoIndex': compute_kuramoto_index_metric,
           'ProxyMetastabilitySynchrony': compute_proxy_metastability_metric,
           'VarianceNodeVariance': compute_variance_of_node_variance_metric}

__all__ = [
    'METRICS',
    'BALLOON_PRESETS',
    'BalloonModel',
    'complexity',
    'control',
    'fcd',
    'fmri_balloon',
    'gsp_evoked',
    'phase_synchrony',
    'spectral',
    'surrogates',
    'waves',
    'apply_balloon_windkessel',
    'balance_fic',
    'balance_fic_analytical',
    'circular_linear_corr',
    'circular_shift_surrogates',
    'compute_bandpower',
    'compute_fc',
    'compute_fluidity',
    'compute_gim',
    'compute_gim_matrix',
    'compute_higuchi_fd',
    'compute_kuramoto_index_metric',
    'compute_kuramoto_order',
    'compute_lzc',
    'compute_pac_mi',
    'compute_pcist',
    'compute_ph_fcd',
    'compute_phase_interaction_matrix',
    'compute_peak_frequency',
    'compute_plv',
    'compute_proxy_metastability_metric',
    'compute_spectral_entropy',
    'compute_structural_decoupling_index',
    'compute_sw_fcd',
    'compute_variance_global_metric',
    'compute_variance_of_node_variance_metric',
    'compute_welch_psd',
    'controllability_gramian',
    'cross_scale_information_cascade',
    'average_controllability',
    'modal_controllability',
    'minimum_control_energy',
    'langevin_thermodynamics',
    'lyapunov_lagged_fc',
    'phase_randomize_surrogate',
    'time_reversal_asymmetry',
    'detrend_one_over_f',
    'fcd_ks_distance',
    'extract_ccep_n1_latency',
    'local_kuramoto_order',
    'amplitude_turbulence',
    'information_cascade',
    'detect_phase_waves',
]

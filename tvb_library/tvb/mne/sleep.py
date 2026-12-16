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

"""MNE-Python Sleep-Stage Spectral Extraction & TVB Bifurcation-Margin Bridge.

Connects sleep-scored MNE-Python polysomnography (PSG) recordings (e.g.
``mne.datasets.sleep_physionet``) to TVB's differentiable DCM-CSD fitting
engine (:class:`~tvb.simulator.fit.CSDFitProblem`) and embedded C++ AUTO-2000
bifurcation continuation engine (:mod:`tvb.simulator.bifurcation`).

All MNE-Python imports are performed lazily inside function bodies so that
importing :mod:`tvb.mne.sleep` never requires ``mne`` to be installed.
"""

from __future__ import annotations

import copy
import math
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from tvb.mne.connectome import _require_mne


# ---------------------------------------------------------------------------
# Standard Sleep-EDF stage & canonical EEG band definitions
# ---------------------------------------------------------------------------

STAGE_MAP: Dict[str, str] = {
    "Sleep stage W": "Wake",
    "Sleep stage 1": "N1",
    "Sleep stage 2": "N2",
    "Sleep stage 3": "N3",
    "Sleep stage 4": "N3",
    "Sleep stage R": "REM",
}

CANONICAL_SLEEP_STAGES: Tuple[str, ...] = ("Wake", "N1", "N2", "N3", "REM")

CANONICAL_SLEEP_BANDS: Dict[str, Tuple[float, float]] = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 12.0),
    "sigma": (11.0, 16.0),
    "beta": (16.0, 30.0),
}


def _trapezoid(y: np.ndarray, x: np.ndarray, axis: int = 0) -> np.ndarray:
    """NumPy 1.x / 2.x compatible trapezoidal integration."""
    trapz_fn = getattr(np, "trapezoid", None)
    if trapz_fn is None:
        trapz_fn = np.trapz
    return np.asarray(trapz_fn(y, x, axis=axis), dtype=np.float64)


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class SleepStageSpectra:
    """Per-stage spectral summary extracted from a sleep-scored MNE recording.

    Supports both attribute access and mapping-style lookup for core fields.
    """

    stages: Tuple[str, ...]
    freqs_hz: np.ndarray
    ch_names: List[str]
    psd: Dict[str, np.ndarray]
    csd: Dict[str, np.ndarray]
    n_epochs: Dict[str, int]
    band_powers: Dict[str, Dict[str, np.ndarray]]
    relative_band_powers: Dict[str, Dict[str, np.ndarray]]
    bands: Dict[str, Tuple[float, float]] = field(
        default_factory=lambda: dict(CANONICAL_SLEEP_BANDS)
    )
    epoch_duration_s: float = 30.0
    sfreq: float = 100.0
    hypnogram_stages: Optional[List[str]] = None
    hypnogram_times_s: Optional[np.ndarray] = None
    n_rejected_epochs: Dict[str, int] = field(default_factory=dict)

    def keys(self) -> Tuple[str, ...]:
        return (
            "stages",
            "freqs_hz",
            "ch_names",
            "psd",
            "csd",
            "n_epochs",
            "band_powers",
            "relative_band_powers",
            "bands",
        )

    def __getitem__(self, key: str) -> Any:
        if hasattr(self, key):
            return getattr(self, key)
        raise KeyError(key)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and key in self.keys()

    def __iter__(self) -> Iterator[str]:
        return iter(self.keys())

    def mean_band_power(
        self, stage: str, band: str, *, relative: bool = False
    ) -> float:
        """Return channel-averaged band power for ``stage`` and ``band``."""
        table = self.relative_band_powers if relative else self.band_powers
        return float(np.mean(table[stage][band]))

    def channel_band_power(
        self,
        stage: str,
        band: str,
        ch_name: Optional[str] = None,
        *,
        relative: bool = False,
    ) -> float:
        """Return band power on ``ch_name`` (or channel average if ``None``)."""
        if ch_name is None:
            return self.mean_band_power(stage, band, relative=relative)
        idx = self.ch_names.index(ch_name)
        table = self.relative_band_powers if relative else self.band_powers
        return float(table[stage][band][idx])

    def peak_frequency(
        self,
        stage: str,
        fmin: Optional[float] = None,
        fmax: Optional[float] = None,
        ch_idx: Optional[int] = None,
    ) -> float:
        """Return peak PSD frequency (Hz) for ``stage`` within ``[fmin, fmax]``."""
        freqs = self.freqs_hz
        mask = np.ones(freqs.size, dtype=bool)
        if fmin is not None:
            mask &= freqs >= float(fmin)
        if fmax is not None:
            mask &= freqs <= float(fmax)
        if not np.any(mask):
            raise ValueError(
                f"No frequencies in [{fmin}, {fmax}] Hz for stage {stage!r}."
            )
        p = self.psd[stage][mask]
        spec = p[:, int(ch_idx)] if ch_idx is not None else p.mean(axis=1)
        return float(freqs[mask][int(np.argmax(spec))])


@dataclass
class StageBifurcationPoint:
    """Single sleep stage evaluated on the model's equilibrium & bifurcation manifold."""

    stage: str
    cont_param: str
    param_value: float
    params: Dict[str, float]
    equilibrium: np.ndarray
    state_names: Tuple[str, ...]
    residual_norm: float
    eigenvalues: np.ndarray
    jacobian: Optional[np.ndarray]
    stability: str
    stable: bool
    n_unstable: int
    damping_margin: float
    damping_rate_s: float
    natural_freq_hz: float
    nearest_hopf: Optional[float]
    dist_to_hopf: float
    signed_dist_to_hopf: float
    nearest_lp: Optional[float]
    dist_to_lp: float
    signed_dist_to_lp: float
    hopf_points: List[float] = field(default_factory=list)
    lp_points: List[float] = field(default_factory=list)
    coupled: bool = False
    coupling_a: float = 0.0
    n_nodes: int = 1
    network_equilibrium: Optional[np.ndarray] = None


@dataclass
class SleepBifurcationReport:
    """Complete bifurcation-margin report across fitted sleep stages."""

    cont_param: str
    param_bounds: Tuple[float, float]
    model_name: str
    stages: Tuple[str, ...]
    stage_points: Dict[str, StageBifurcationPoint]
    reference_branch: Any
    stage_branches: Dict[str, Any] = field(default_factory=dict)
    hopf_points: List[Any] = field(default_factory=list)
    lp_points: List[Any] = field(default_factory=list)
    time_unit: str = "ms"
    coupled: bool = False

    @property
    def dist_to_hopf(self) -> Dict[str, float]:
        return {s: self.stage_points[s].dist_to_hopf for s in self.stages}

    @property
    def dist_to_lp(self) -> Dict[str, float]:
        return {s: self.stage_points[s].dist_to_lp for s in self.stages}

    @property
    def damping_margin(self) -> Dict[str, float]:
        return {s: self.stage_points[s].damping_margin for s in self.stages}

    @property
    def damping_rate_s(self) -> Dict[str, float]:
        return {s: self.stage_points[s].damping_rate_s for s in self.stages}

    @property
    def natural_freq_hz(self) -> Dict[str, float]:
        return {s: self.stage_points[s].natural_freq_hz for s in self.stages}

    def summary_table(self) -> str:
        """Return a human-readable ASCII summary of per-stage bifurcation margins."""
        lines = [
            f"Bifurcation Report: {self.model_name} along `{self.cont_param}` "
            f"in [{self.param_bounds[0]:.4g}, {self.param_bounds[1]:.4g}]",
            (
                f"{'Stage':<6s} {self.cont_param:>10s} {'Stability':<14s} "
                f"{'Damp [s^-1]':>12s} {'f_nat [Hz]':>10s} "
                f"{'d(HB)':>10s} {'d(LP)':>10s}"
            ),
            "-" * 78,
        ]
        for s in self.stages:
            pt = self.stage_points[s]
            dh = f"{pt.dist_to_hopf:10.5f}" if np.isfinite(pt.dist_to_hopf) else f"{'n/a':>10s}"
            dl = f"{pt.dist_to_lp:10.5f}" if np.isfinite(pt.dist_to_lp) else f"{'n/a':>10s}"
            lines.append(
                f"{s:<6s} {pt.param_value:10.5f} {pt.stability:<14s} "
                f"{pt.damping_rate_s:12.4f} {pt.natural_freq_hz:10.3f} {dh} {dl}"
            )
        return "\n".join(lines)


@dataclass
class StageFitSummary:
    """Per-stage DCM-CSD fit outputs and diagnostics."""

    stage: str
    fit_result: Any
    problem: Any
    fitted_params: Dict[str, float]
    freqs_hz: np.ndarray
    emp_psd: np.ndarray
    pred_psd: np.ndarray
    pred_csd: np.ndarray
    log_psd_corr: float
    per_channel_log_psd_corr: np.ndarray
    initial_data_loss: float
    final_data_loss: float
    equilibrium: Optional[np.ndarray] = None
    laplace: Optional[Any] = None
    elapsed_s: float = 0.0


@dataclass
class SleepTrajectoryFitResult:
    """Multi-stage sleep DCM-CSD trajectory fit and bifurcation report."""

    stages: Tuple[str, ...]
    stage_fits: Dict[str, StageFitSummary]
    fit_results: Dict[str, Any]
    fitted_stage_params: Dict[str, Dict[str, float]]
    log_psd_corr: Dict[str, float]
    pred_psd: Dict[str, np.ndarray]
    pred_csd: Dict[str, np.ndarray]
    bifurcation_report: Optional[SleepBifurcationReport] = None
    total_log_evidence: Optional[float] = None
    total_bic: Optional[float] = None
    total_aic: Optional[float] = None


# ---------------------------------------------------------------------------
# 1. Sleep-Stage Spectral Extraction from MNE PSG Recordings
# ---------------------------------------------------------------------------


def _compute_band_powers(
    freqs_hz: np.ndarray,
    psd: np.ndarray,
    bands: Mapping[str, Tuple[float, float]],
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Compute absolute and relative band powers ``(C,)`` from PSD ``(F, C)``."""
    total = np.maximum(_trapezoid(psd, freqs_hz, axis=0), 1e-30)
    abs_bp: Dict[str, np.ndarray] = {}
    rel_bp: Dict[str, np.ndarray] = {}
    for band_name, (lo, hi) in bands.items():
        mask = (freqs_hz >= float(lo)) & (freqs_hz <= float(hi))
        if int(np.count_nonzero(mask)) >= 2:
            val = np.maximum(_trapezoid(psd[mask], freqs_hz[mask], axis=0), 0.0)
        elif int(np.count_nonzero(mask)) == 1:
            df = float(np.median(np.diff(freqs_hz))) if freqs_hz.size >= 2 else 1.0
            val = np.maximum(psd[mask][0] * df, 0.0)
        else:
            val = np.zeros(psd.shape[1], dtype=np.float64)
        abs_bp[str(band_name)] = np.ascontiguousarray(val, dtype=np.float64)
        rel_bp[str(band_name)] = np.ascontiguousarray(val / total, dtype=np.float64)
    return abs_bp, rel_bp


def _reject_artifact_epochs(
    data: np.ndarray,
    reject_iqr_factor: Optional[float],
) -> Tuple[np.ndarray, int]:
    """Filter extreme-amplitude artifact epochs via robust peak-to-peak IQR."""
    n_ep = int(data.shape[0])
    if n_ep == 0:
        return np.zeros(0, dtype=np.intp), 0
    finite_mask = np.all(np.isfinite(data), axis=(1, 2))
    ptp = np.max(np.ptp(data, axis=-1), axis=-1)
    valid = finite_mask & (ptp > 0.0)

    if reject_iqr_factor is not None and int(np.count_nonzero(valid)) >= 5:
        v_ptp = ptp[valid]
        q25, q75 = np.percentile(v_ptp, [25.0, 75.0])
        iqr = float(q75 - q25)
        if iqr > 0.0:
            thresh = float(q75) + float(reject_iqr_factor) * iqr
            keep = valid & (ptp <= thresh)
        else:
            med = float(np.median(v_ptp))
            keep = valid & (ptp <= max(med * (1.0 + float(reject_iqr_factor)), 1e-30))
        if not np.any(keep):
            keep = valid
    else:
        keep = valid

    idx = np.flatnonzero(keep)
    return idx, int(n_ep - idx.size)


def _slice_into_sub_epochs(
    data: np.ndarray,
    sfreq: float,
    sub_epoch_duration_s: Optional[float],
    sub_epoch_overlap_s: Optional[float],
) -> Tuple[np.ndarray, float]:
    """Slice ``(N_ep, C, T)`` epochs into demeaned sub-windows for crisp CSD/PSD."""
    n_ep, n_ch, n_times = data.shape
    ep_dur_s = float(n_times) / float(sfreq)
    if sub_epoch_duration_s is None or float(sub_epoch_duration_s) >= ep_dur_s - (1.0 / sfreq):
        out = data - data.mean(axis=-1, keepdims=True)
        return np.ascontiguousarray(out, dtype=np.float64), ep_dur_s

    win_n = max(int(round(float(sub_epoch_duration_s) * sfreq)), 4)
    if win_n >= n_times:
        out = data - data.mean(axis=-1, keepdims=True)
        return np.ascontiguousarray(out, dtype=np.float64), ep_dur_s

    if sub_epoch_overlap_s is None:
        step_n = max(win_n // 2, 1)
    else:
        step_n = max(win_n - int(round(float(sub_epoch_overlap_s) * sfreq)), 1)

    starts = list(range(0, n_times - win_n + 1, step_n))
    chunks = [data[:, :, s : s + win_n] for s in starts]
    stacked = np.concatenate(chunks, axis=0)
    # Demean each sub-window here to remove DC drift before spectral estimation.
    stacked = stacked - stacked.mean(axis=-1, keepdims=True)
    return np.ascontiguousarray(stacked, dtype=np.float64), float(win_n) / float(sfreq)


def extract_sleep_stage_spectra(
    raw: Any,
    annotations: Optional[Any] = None,
    stages: Sequence[str] = CANONICAL_SLEEP_STAGES,
    epoch_duration_s: float = 30.0,
    fmin: float = 0.5,
    fmax: float = 30.0,
    picks: Any = "eeg",
    max_epochs_per_stage: Optional[int] = 40,
    *,
    stage_map: Optional[Mapping[str, str]] = None,
    csd_method: str = "multitaper",
    psd_method: str = "multitaper",
    bandwidth: Optional[float] = None,
    n_fft: Optional[int] = None,
    sub_epoch_duration_s: Optional[float] = 4.0,
    sub_epoch_overlap_s: Optional[float] = None,
    reject_iqr_factor: Optional[float] = 3.5,
    bands: Optional[Mapping[str, Tuple[float, float]]] = None,
    forward_op: Optional[Any] = None,
    verbose: Any = False,
) -> SleepStageSpectra:
    """Extract clean per-stage PSDs, complex CSDs, and canonical band powers from PSG.

    Parameters
    ----------
    raw : mne.io.BaseRaw
        Continuous polysomnography (PSG) recording (e.g. from
        ``mne.datasets.sleep_physionet``). Not mutated in place.
    annotations : mne.Annotations, path-like, or None, optional
        Hypnogram annotations (or EDF/FIF annotation path loaded via
        ``mne.read_annotations``). When ``None``, uses ``raw.annotations``.
    stages : sequence of str, optional
        Ordered canonical sleep stages to extract (default
        ``("Wake", "N1", "N2", "N3", "REM")``). Stages absent from the
        recording are skipped cleanly.
    epoch_duration_s : float, optional
        Sleep-scoring epoch duration in seconds (default ``30.0``).
    fmin, fmax : float, optional
        Lower and upper spectral frequency bounds in Hz (default ``0.5``–``30.0``).
    picks : str, list, array, or None, optional
        MNE channel picks (default ``"eeg"``; overridden by ``forward_op`` when supplied).
    max_epochs_per_stage : int or None, optional
        Maximum clean sleep-scoring epochs retained per stage (default ``40``).
        When more clean epochs are available, epochs are evenly subsampled
        across the recording.
    stage_map : mapping of str -> str, optional
        Custom annotation description to canonical stage mapping. Defaults to
        :data:`STAGE_MAP` augmented with direct canonical stage labels.
    csd_method : {"multitaper", "fourier"}, optional
        MNE CSD estimator passed to :func:`~tvb.mne.csd.csd_from_mne`.
    psd_method : {"multitaper", "welch"}, optional
        Auto-PSD estimator. ``"multitaper"`` extracts the exact real diagonal
        of the multitaper CSD (guaranteed self-consistent in ``V^2/Hz``);
        ``"welch"`` computes Welch auto-PSD on the same frequency grid.
    bandwidth : float, optional
        Multitaper spectral bandwidth in Hz (default ``max(1.0, 2.0 / win_s)``).
    n_fft : int, optional
        Optional FFT length for CSD/PSD estimation.
    sub_epoch_duration_s : float or None, optional
        Window length in seconds used to subdivide each clean 30 s sleep epoch
        for smooth spectral estimation (default ``4.0`` s, giving ``0.25 Hz``
        frequency spacing). Set ``None`` to use full ``epoch_duration_s`` windows.
    sub_epoch_overlap_s : float or None, optional
        Overlap in seconds between adjacent sub-epochs (default 50% overlap).
    reject_iqr_factor : float or None, optional
        Robust peak-to-peak IQR outlier rejection multiplier per stage
        (default ``3.5``). Set ``None`` to disable amplitude outlier rejection.
    bands : mapping of str -> (fmin, fmax), optional
        Canonical frequency bands for integrated band powers (defaults to
        :data:`CANONICAL_SLEEP_BANDS`).
    forward_op : ForwardOperator, optional
        Optional TVB-MNE forward operator for SSP/montage/whitener projection.
    verbose : bool, str, or int, optional
        MNE verbosity level.

    Returns
    -------
    SleepStageSpectra
    """
    mne = _require_mne()
    from tvb.mne.csd import csd_from_mne, spectrum_from_mne

    if not isinstance(raw, mne.io.BaseRaw):
        raise TypeError(f"raw must be an mne.io.BaseRaw instance, got {type(raw).__name__}.")
    if epoch_duration_s <= 0.0:
        raise ValueError(f"epoch_duration_s must be positive, got {epoch_duration_s}")
    if fmin < 0.0 or fmax <= fmin:
        raise ValueError(f"Expected 0 <= fmin < fmax, got fmin={fmin}, fmax={fmax}")

    psd_method_low = str(psd_method).lower()
    if psd_method_low not in ("multitaper", "welch"):
        raise ValueError(
            f"Unsupported psd_method {psd_method!r}; expected 'multitaper' or 'welch'."
        )

    eff_bands = dict(CANONICAL_SLEEP_BANDS if bands is None else bands)
    requested_stages = tuple(str(s) for s in stages)

    # Build annotation -> canonical stage lookup
    eff_map: Dict[str, str] = dict(STAGE_MAP) if stage_map is None else {
        str(k): str(v) for k, v in stage_map.items()
    }
    for s in requested_stages:
        eff_map.setdefault(s, s)

    # Work on a shallow copy so caller's Raw is never mutated
    raw_work = raw.copy()
    if annotations is not None:
        if isinstance(annotations, (str, os.PathLike)):
            annot_obj = mne.read_annotations(str(annotations))
        elif isinstance(annotations, mne.Annotations):
            annot_obj = annotations
        else:
            raise TypeError(
                "annotations must be mne.Annotations, a path, or None; "
                f"got {type(annotations).__name__}."
            )
        raw_work.set_annotations(annot_obj, emit_warning=False)

    if len(raw_work.annotations) == 0:
        raise ValueError(
            "No sleep-stage annotations found on `raw` and `annotations` is None."
        )

    # Pick channels before reading epoch data from disk
    if forward_op is not None:
        pick_idx = mne.pick_channels(
            raw_work.ch_names, include=list(forward_op.ch_names), ordered=True
        )
        if len(pick_idx) != len(forward_op.ch_names):
            missing = sorted(set(forward_op.ch_names) - set(raw_work.ch_names))
            raise ValueError(f"raw is missing channels required by forward_op: {missing}")
        raw_work.pick(pick_idx)
    elif picks is not None:
        raw_work.pick(picks)

    sfreq = float(raw_work.info["sfreq"])
    present_descs = set(str(d) for d in raw_work.annotations.description)

    # Assign a unique integer code per requested canonical stage
    stage_to_code: Dict[str, int] = {s: idx + 1 for idx, s in enumerate(requested_stages)}
    code_to_stage: Dict[int, str] = {idx + 1: s for idx, s in enumerate(requested_stages)}

    mne_event_id: Dict[str, int] = {}
    for raw_label, canon_stage in eff_map.items():
        if raw_label in present_descs and canon_stage in stage_to_code:
            mne_event_id[raw_label] = stage_to_code[canon_stage]

    if not mne_event_id:
        raise ValueError(
            f"None of the annotation labels {sorted(present_descs)} matched "
            f"requested stages {requested_stages} under stage_map."
        )

    events, _ = mne.events_from_annotations(
        raw_work,
        event_id=mne_event_id,
        chunk_duration=float(epoch_duration_s),
        verbose=verbose,
    )
    if events.shape[0] == 0:
        raise ValueError(
            f"No {epoch_duration_s:.1f} s sleep-stage epochs could be segmented from annotations."
        )

    hypnogram_stages = [code_to_stage[int(ev[2])] for ev in events]
    hypnogram_times_s = (events[:, 0].astype(np.float64) - float(raw_work.first_samp)) / sfreq

    tmax = float(epoch_duration_s) - (1.0 / sfreq)
    eff_ch_names = (
        list(forward_op.out_ch_names) if forward_op is not None else list(raw_work.ch_names)
    )

    found_stages: List[str] = []
    psd_by_stage: Dict[str, np.ndarray] = {}
    csd_by_stage: Dict[str, np.ndarray] = {}
    n_epochs_by_stage: Dict[str, int] = {}
    n_rejected_by_stage: Dict[str, int] = {}
    band_powers_by_stage: Dict[str, Dict[str, np.ndarray]] = {}
    rel_band_powers_by_stage: Dict[str, Dict[str, np.ndarray]] = {}
    common_freqs: Optional[np.ndarray] = None

    for stage_name in requested_stages:
        code = stage_to_code[stage_name]
        stage_events = events[events[:, 2] == code]
        if stage_events.shape[0] == 0:
            continue

        ep = mne.Epochs(
            raw_work,
            stage_events,
            event_id={stage_name: code},
            tmin=0.0,
            tmax=tmax,
            baseline=None,
            preload=True,
            reject_by_annotation=False,
            on_missing="ignore",
            verbose=verbose,
        )
        if len(ep) == 0:
            continue

        data = np.asarray(ep.get_data(copy=False), dtype=np.float64)
        clean_idx, n_rej = _reject_artifact_epochs(data, reject_iqr_factor)
        if clean_idx.size == 0:
            continue

        if max_epochs_per_stage is not None and clean_idx.size > int(max_epochs_per_stage):
            sel = np.linspace(0, clean_idx.size - 1, int(max_epochs_per_stage), dtype=int)
            clean_idx = clean_idx[sel]

        clean_data = data[clean_idx]
        n_kept = int(clean_data.shape[0])

        sub_data, eff_win_s = _slice_into_sub_epochs(
            clean_data,
            sfreq=sfreq,
            sub_epoch_duration_s=sub_epoch_duration_s,
            sub_epoch_overlap_s=sub_epoch_overlap_s,
        )
        sub_epochs = mne.EpochsArray(sub_data, raw_work.info.copy(), tmin=0.0, verbose=verbose)
        # Although sub_data is already demeaned in _slice_into_sub_epochs, calling
        # apply_baseline((None, None)) records a baseline on the EpochsArray to
        # satisfy MNE's csd_multitaper baseline check without warnings.
        sub_epochs.apply_baseline((None, None), verbose=False)
        eff_bw = float(bandwidth) if bandwidth is not None else max(1.0, 2.0 / eff_win_s)

        freqs_s, csd_s = csd_from_mne(
            sub_epochs,
            fmin=float(fmin),
            fmax=float(fmax),
            method=csd_method,
            forward_op=forward_op,
            picks="all" if forward_op is None else None,
            bandwidth=eff_bw,
            n_fft=n_fft,
            verbose=verbose,
        )
        if psd_method_low == "welch":
            eff_n_fft = int(n_fft) if n_fft is not None else int(sub_data.shape[-1])
            freqs_p, psd_s = spectrum_from_mne(
                sub_epochs,
                fmin=float(fmin),
                fmax=float(fmax),
                method="welch",
                forward_op=forward_op,
                picks="all" if forward_op is None else None,
                n_fft=eff_n_fft,
                verbose=verbose,
            )
            if freqs_p.shape != freqs_s.shape or not np.allclose(freqs_p, freqs_s, atol=1e-6):
                psd_s = np.vstack(
                    [np.interp(freqs_s, freqs_p, psd_s[:, c]) for c in range(psd_s.shape[1])]
                ).T
        else:
            psd_s = np.maximum(
                np.real(np.diagonal(csd_s, axis1=1, axis2=2)),
                0.0,
            )

        psd_s = np.ascontiguousarray(psd_s, dtype=np.float64)
        abs_bp, rel_bp = _compute_band_powers(freqs_s, psd_s, eff_bands)

        if common_freqs is None:
            common_freqs = freqs_s
        elif freqs_s.shape != common_freqs.shape or not np.allclose(freqs_s, common_freqs, atol=1e-6):
            raise RuntimeError(
                f"Inconsistent frequency grids across sleep stages: "
                f"{common_freqs.shape} vs {freqs_s.shape}."
            )

        found_stages.append(stage_name)
        psd_by_stage[stage_name] = psd_s
        csd_by_stage[stage_name] = csd_s
        n_epochs_by_stage[stage_name] = n_kept
        n_rejected_by_stage[stage_name] = n_rej
        band_powers_by_stage[stage_name] = abs_bp
        rel_band_powers_by_stage[stage_name] = rel_bp

    if not found_stages or common_freqs is None:
        raise ValueError(
            "No valid sleep-stage epochs survived segmentation and artifact rejection."
        )

    return SleepStageSpectra(
        stages=tuple(found_stages),
        freqs_hz=common_freqs,
        ch_names=eff_ch_names,
        psd=psd_by_stage,
        csd=csd_by_stage,
        n_epochs=n_epochs_by_stage,
        band_powers=band_powers_by_stage,
        relative_band_powers=rel_band_powers_by_stage,
        bands=eff_bands,
        epoch_duration_s=float(epoch_duration_s),
        sfreq=sfreq,
        hypnogram_stages=hypnogram_stages,
        hypnogram_times_s=hypnogram_times_s,
        n_rejected_epochs=n_rejected_by_stage,
    )


# ---------------------------------------------------------------------------
# 2. C++ AUTO-2000 Bifurcation Continuation & Margin Tracking
# ---------------------------------------------------------------------------


def _normalize_model_params(params: Mapping[str, Any]) -> Dict[str, float]:
    """Extract scalar float parameters, preserving bare names for ``model.*`` keys."""
    out: Dict[str, float] = {}
    for k, v in params.items():
        arr = np.asarray(v, dtype=np.float64).ravel()
        if arr.size == 0:
            continue
        fval = float(arr[0])
        ks = str(k)
        out[ks] = fval
        if ks.startswith("model."):
            out[ks[len("model."):]] = fval
    return out


def _instantiate_stage_model(
    model_factory: Any, stage_params: Mapping[str, float]
) -> Any:
    """Build and configure a TVB Model instance from ``model_factory`` and params."""
    if callable(model_factory):
        model = model_factory(dict(stage_params))
    else:
        model = copy.deepcopy(model_factory)
        for k, v in stage_params.items():
            attr = k[len("model."):] if k.startswith("model.") else k
            if hasattr(model, attr):
                cur = getattr(model, attr)
                if isinstance(cur, np.ndarray):
                    setattr(model, attr, np.full_like(cur, float(v), dtype=np.float64))
                else:
                    setattr(model, attr, np.array([float(v)], dtype=np.float64))
    if hasattr(model, "configure"):
        model.configure()
    return model


def _eval_cpp_jacobian_and_eigs(
    model: Any,
    state: np.ndarray,
    coupling: Any = None,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Evaluate exact C++ autodiff Jacobian via ``_cpp.ir.eval_model_jacobian``."""
    try:
        from tvb.simulator.backend.cpp import _cpp
        from tvb.simulator.fit.csd import _resolve_model_and_params
    except Exception:
        return None, None

    if not hasattr(_cpp, "ir") or not hasattr(_cpp.ir, "eval_model_jacobian"):
        return None, None

    try:
        model_name, model_info, params_2d, _ = _resolve_model_and_params(
            model, None, None, 1
        )
        n_svar = int(model_info.n_svar)
        n_cvar = max(1, int(model_info.n_cvar))
        x = np.ascontiguousarray(state, dtype=np.float64).reshape(n_svar, 1)
        if coupling is None:
            c = np.zeros((n_cvar, 1), dtype=np.float64)
        else:
            c_arr = np.asarray(coupling, dtype=np.float64).ravel()
            c = np.zeros((n_cvar, 1), dtype=np.float64)
            c[: min(n_cvar, c_arr.size), 0] = c_arr[: min(n_cvar, c_arr.size)]
        res = _cpp.ir.eval_model_jacobian(
            model_name, x, c, params_2d, wrt="state", dtype="float64"
        )
        J_raw = np.asarray(res["J_x"], dtype=np.float64)
        J = J_raw.reshape(n_svar, n_svar)
        eigs = np.linalg.eigvals(J)
        return J, eigs
    except Exception:
        return None, None


def _dominant_oscillation_freq_hz(eigs: np.ndarray, unit_scale: float) -> float:
    """Return natural frequency (Hz) of the least-damped oscillatory eigenmode."""
    osc = eigs[np.abs(eigs.imag) > 1e-8]
    if osc.size == 0:
        return 0.0
    pos = osc[osc.imag > 0.0]
    pool = pos if pos.size > 0 else osc
    dom = pool[int(np.argmax(pool.real))]
    return float(abs(dom.imag) * unit_scale / (2.0 * math.pi))


def _select_stage_equilibrium(
    eqs: Sequence[Any],
    hint: Optional[np.ndarray] = None,
    prefer_stable: bool = True,
) -> Any:
    """Select the relevant equilibrium branch for a sleep stage."""
    if not eqs:
        raise ValueError("No equilibria found.")
    if hint is not None:
        h = np.asarray(hint, dtype=np.float64).ravel()
        pool = list(eqs)
        if prefer_stable:
            stable_pool = [e for e in pool if e.stable]
            if stable_pool:
                # Prefer stable equilibria if one is reasonably close to the hint
                best_all = min(pool, key=lambda e: float(np.linalg.norm(e.state - h)))
                best_st = min(stable_pool, key=lambda e: float(np.linalg.norm(e.state - h)))
                if np.linalg.norm(best_st.state - h) <= 2.5 * max(
                    np.linalg.norm(best_all.state - h), 1e-3
                ):
                    return best_st
                return best_all
        return min(pool, key=lambda e: float(np.linalg.norm(e.state - h)))

    if prefer_stable:
        stable_pool = [e for e in eqs if e.stable]
        if stable_pool:
            return stable_pool[0]
    return eqs[0]


def _nearest_special_point(
    value: float, pts: Sequence[float]
) -> Tuple[Optional[float], float, float]:
    """Return ``(nearest_param, abs_dist, signed_dist)`` to bifurcation values."""
    if not pts:
        return None, float("inf"), float("nan")
    arr = np.asarray(pts, dtype=np.float64)
    idx = int(np.argmin(np.abs(arr - float(value))))
    nearest = float(arr[idx])
    signed = float(value) - nearest
    return nearest, abs(signed), signed


def _classify_stability(eigs: np.ndarray, tol: float = 1e-8) -> Tuple[str, bool, int]:
    """Classify equilibrium stability from Jacobian eigenvalues."""
    re = np.real(eigs)
    im = np.imag(eigs)
    n_pos = int(np.count_nonzero(re > tol))
    n_neg = int(np.count_nonzero(re < -tol))
    has_osc = bool(np.any(np.abs(im) > tol))
    if n_pos == 0 and n_neg == eigs.size:
        return ("stable_focus" if has_osc else "stable_node"), True, 0
    if n_pos == 0:
        return "center", True, 0
    if n_neg > 0:
        return ("saddle_focus" if has_osc else "saddle"), False, n_pos
    return ("unstable_focus" if has_osc else "unstable_node"), False, n_pos


def _eval_coupled_equilibrium_and_jacobian(
    model: Any,
    weights: np.ndarray,
    *,
    coupling_a: float,
    coupling_b: float = 0.0,
    coupling_scale: float = 1.0,
    cvar: Optional[Union[int, Sequence[int]]] = None,
    local_coupling: Any = None,
    x_init: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
    """Solve exact coupled-network fixed point and assemble ``A0 + Ac`` via C++ IR.

    Mirrors :class:`~tvb.simulator.fit.CSDFitProblem` so that coupled-network
    equilibria, Jacobians, and eigenvalues match the DCM-CSD linearization
    identically.

    Returns ``(x_eq, A_full, eigs, residual_norm, c_eq_mean)``.
    """
    from tvb.simulator.fit.csd import (
        _assemble_jacobians_vec,
        _default_x_init,
        _dense_square,
        _find_fixed_point_vec,
        _ir,
        _make_coupling_arrays,
        _resolve_cvar_list,
        _resolve_model_and_params,
    )

    w_mat = np.ascontiguousarray(weights, dtype=np.float64)
    if w_mat.ndim != 2 or w_mat.shape[0] != w_mat.shape[1]:
        raise ValueError(f"weights must be square 2D, got shape {w_mat.shape}")
    n_nodes = int(w_mat.shape[0])

    lc_mat = None
    if local_coupling is not None:
        lc_arr_in = np.asarray(local_coupling, dtype=np.float64)
        if lc_arr_in.ndim == 2:
            lc_mat = _dense_square(lc_arr_in, n_nodes, "local_coupling")

    mname, info, p_2d, _ = _resolve_model_and_params(model, None, None, n_nodes)
    n_svar = int(info.n_svar)
    n_cvar = max(1, int(info.n_cvar))
    n_lc = int(info.n_lc_channels)
    cvar_tuple = _resolve_cvar_list(cvar, model, info)

    if x_init is not None:
        raw_x = np.asarray(x_init, dtype=np.float64)
        if raw_x.shape == (n_svar, n_nodes, 1):
            x0 = np.ascontiguousarray(raw_x, dtype=np.float64)
        elif raw_x.shape == (n_svar, n_nodes):
            x0 = np.ascontiguousarray(raw_x[:, :, np.newaxis], dtype=np.float64)
        elif raw_x.size == n_svar:
            x0 = np.broadcast_to(
                raw_x.reshape(n_svar, 1, 1), (n_svar, n_nodes, 1)
            ).copy()
        else:
            x0 = _default_x_init(mname, n_svar, n_nodes)
    else:
        x0 = _default_x_init(mname, n_svar, n_nodes)

    x_eq, eq_ok = _find_fixed_point_vec(
        mname,
        info,
        x0,
        p_2d,
        w_mat,
        cvar_tuple,
        local_coupling=lc_mat,
        coupling_a=float(coupling_a),
        coupling_b=float(coupling_b),
        coupling_scale=float(coupling_scale),
    )
    if not eq_ok:
        x0_def = _default_x_init(mname, n_svar, n_nodes)
        x_eq2, eq_ok2 = _find_fixed_point_vec(
            mname,
            info,
            x0_def,
            p_2d,
            w_mat,
            cvar_tuple,
            local_coupling=lc_mat,
            coupling_a=float(coupling_a),
            coupling_b=float(coupling_b),
            coupling_scale=float(coupling_scale),
        )
        if eq_ok2:
            x_eq = x_eq2

    c_arr, lc_arr = _make_coupling_arrays(
        x_eq,
        w_mat,
        cvar_tuple,
        n_cvar,
        float(coupling_a),
        float(coupling_b),
        float(coupling_scale),
        lc_mat,
        n_lc,
    )
    res = _ir.eval_model_jacobian(
        mname, x_eq, c_arr, p_2d, lc=lc_arr, wrt="all", dtype="float64"
    )
    dx = np.asarray(res["dx"], dtype=np.float64)
    residual_norm = float(np.linalg.norm(dx))
    Jx = np.asarray(res["J_x"], dtype=np.float64)
    Jc = np.asarray(res["J_c"], dtype=np.float64)
    Jlc = (
        np.asarray(res["J_lc"], dtype=np.float64)
        if "J_lc" in res and lc_mat is not None
        else None
    )
    A0, Ac = _assemble_jacobians_vec(
        Jx,
        Jc,
        w_mat,
        cvar_tuple,
        float(coupling_a),
        float(coupling_scale),
        Jlc=Jlc,
        local_coupling=lc_mat,
    )
    A_full = A0 + Ac
    eigs = np.linalg.eigvals(A_full)
    c_eq_mean = np.ascontiguousarray(c_arr[:, :, 0].mean(axis=1), dtype=np.float64)
    return x_eq, A_full, eigs, residual_norm, c_eq_mean


def compute_stage_bifurcation_margins(
    model_factory: Any,
    fitted_stage_params: Mapping[str, Mapping[str, Any]],
    cont_param: str,
    param_bounds: Tuple[float, float],
    *,
    stages: Optional[Sequence[str]] = None,
    reference_stage: Optional[str] = None,
    stage_equilibria: Optional[Mapping[str, np.ndarray]] = None,
    state_hint: Optional[np.ndarray] = None,
    per_stage_continuation: bool = True,
    coupling: Any = None,
    local_coupling: Any = None,
    weights: Optional[np.ndarray] = None,
    coupling_a: Union[float, Mapping[str, float]] = 0.0,
    coupling_b: float = 0.0,
    coupling_scale: float = 1.0,
    cvar: Optional[Union[int, Sequence[int]]] = None,
    ds: float = 0.02,
    dsmin: float = 1e-5,
    dsmax: float = 0.2,
    nmx: int = 800,
    n_starts: int = 64,
    time_unit: str = "ms",
    **auto_kwargs: Any,
) -> SleepBifurcationReport:
    """Compute exact equilibria, eigenvalues, and AUTO-2000 bifurcation margins per sleep stage.

    Uses :func:`tvb.simulator.bifurcation.find_equilibria`,
    :func:`tvb.simulator.bifurcation.continue_equilibria` (embedded C++ AUTO-2000),
    and ``_cpp.ir.eval_model_jacobian`` to locate each sleep stage's equilibrium
    :math:`x^*(s)`, exact Jacobian eigenvalues :math:`\\lambda_k(s)`, damping
    margin :math:`-\\max \\operatorname{Re}\\lambda_k(s)`, natural oscillation
    frequency :math:`|\\operatorname{Im}\\lambda_{\\mathrm{dom}}| / (2\\pi)`, and
    exact parametric distance to the nearest Hopf (``HB``) and saddle-node
    (``LP``) bifurcations along ``cont_param``.

    When ``weights`` is provided and nonzero with a nonzero effective
    ``coupling_a``, each stage's equilibrium, Jacobian (``A0 + Ac``),
    eigenvalues, stability, damping margin, and natural frequency are computed
    on the **exact coupled network** (identical to :class:`~tvb.simulator.fit.CSDFitProblem`),
    while 1D ``AUTO-2000`` continuation pins each stage's equilibrium afferent
    coupling ``c(x*)``. When ``coupling_a == 0.0`` (or ``weights`` is zero /
    omitted), the network decouples into identical single-node systems and
    ``CSDFitProblem`` matches 1D ``AUTO-2000`` continuation exactly.

    Parameters
    ----------
    model_factory : callable or tvb.simulator.models.Model
        Callable ``model_factory(params_dict) -> Model`` (or template ``Model``
        instance whose scalar parameter traits are updated per stage).
    fitted_stage_params : mapping of str -> mapping of str -> float
        Per-stage parameter dictionaries (e.g. ``{"Wake": {"mu": 0.62}, ...}``
        or ``CSDFitProblem`` ``res.params`` dictionaries with ``"model."`` prefixes).
    cont_param : str
        Name of the continuous scalar model parameter to continue along
        (e.g. ``"mu"``, ``"b"``, ``"a"``, ``"I"``, ``"b_e"``).
    param_bounds : (float, float)
        Continuation interval ``(lo, hi)`` passed to ``continue_equilibria``.
    stages : sequence of str, optional
        Ordered subset of stages to analyze (defaults to keys of ``fitted_stage_params``).
    reference_stage : str, optional
        Stage whose fixed parameters define the shared ``reference_branch``
        (defaults to the first stage).
    stage_equilibria : mapping of str -> np.ndarray, optional
        Optional per-stage equilibrium guesses (e.g. from ``CSDFitProblem._last_x_star``).
    state_hint : np.ndarray, optional
        Optional global initial equilibrium hint when multiple equilibria coexist.
    per_stage_continuation : bool, optional
        If ``True`` (default), runs C++ AUTO-2000 continuation at each stage's
        specific non-continued parameters (and pinned coupled equilibrium afferent
        when coupled) so ``dist_to_hopf`` and ``dist_to_lp`` are accurate even
        when multiple biophysical parameters co-vary across stages.
        Set ``False`` to compute all distances against ``reference_branch``.
    coupling, local_coupling : float or sequence, optional
        Constant afferent/local coupling values pinned during single-node analysis.
    weights : np.ndarray, optional
        Optional ``(N, N)`` structural connectivity matrix for exact coupled-network
        equilibrium and ``A0 + Ac`` Jacobian evaluation.
    coupling_a : float or mapping of str -> float, optional
        Linear coupling strength (scalar or per-stage mapping; defaults to
        ``0.0`` for exact uncoupled single-node analysis, or reads
        ``"coupling.a"`` from ``fitted_stage_params[stage]`` when ``weights``
        is nonzero and ``coupling_a`` is not overridden).
    coupling_b, coupling_scale : float, optional
        Linear coupling offset and global scale matching ``CSDFitProblem``.
    cvar : int or sequence of int, optional
        Coupling state variable indices (defaults to ``model.cvar``).
    ds, dsmin, dsmax, nmx : float / int, optional
        AUTO-2000 pseudo-arclength continuation settings.
    n_starts : int, optional
        Halton multi-start count for ``find_equilibria``.
    time_unit : {"ms", "s"}, optional
        Model ODE time unit (default ``"ms"``; sets ``unit_scale = 1000.0`` for Hz/s^-1).
    **auto_kwargs : Any
        Additional AUTO-2000 options forwarded to ``continue_equilibria``.

    Returns
    -------
    SleepBifurcationReport
    """
    import tvb.simulator.bifurcation as bif

    if time_unit == "ms":
        unit_scale = 1000.0
    elif time_unit == "s":
        unit_scale = 1.0
    else:
        raise ValueError(f"time_unit must be 'ms' or 's', got {time_unit!r}")

    clean_cont = str(cont_param)
    if clean_cont.startswith("model."):
        clean_cont = clean_cont[len("model."):]

    lo, hi = float(param_bounds[0]), float(param_bounds[1])
    if lo > hi:
        lo, hi = hi, lo
    bounds_tuple = (lo, hi)

    stage_order = tuple(
        fitted_stage_params.keys() if stages is None else [str(s) for s in stages]
    )
    if not stage_order:
        raise ValueError("fitted_stage_params must contain at least one stage.")

    ref_stage = str(reference_stage) if reference_stage is not None else stage_order[0]
    if ref_stage not in fitted_stage_params:
        raise ValueError(f"reference_stage {ref_stage!r} not in fitted_stage_params.")

    w_mat: Optional[np.ndarray] = (
        np.ascontiguousarray(weights, dtype=np.float64) if weights is not None else None
    )
    has_nonzero_weights = w_mat is not None and bool(np.any(w_mat != 0.0))

    # Step 1: Locate exact equilibria & C++ AD Jacobians for every stage
    stage_models: Dict[str, Any] = {}
    stage_eqs: Dict[str, Any] = {}
    stage_norm_params: Dict[str, Dict[str, float]] = {}
    stage_pvals: Dict[str, float] = {}
    stage_jacs: Dict[str, Optional[np.ndarray]] = {}
    stage_eigs: Dict[str, np.ndarray] = {}
    stage_coupled_flags: Dict[str, bool] = {}
    stage_ca_vals: Dict[str, float] = {}
    stage_n_nodes: Dict[str, int] = {}
    stage_net_eqs: Dict[str, Optional[np.ndarray]] = {}
    stage_cont_coupling: Dict[str, Any] = {}
    stage_res_norms: Dict[str, float] = {}
    stage_stabilities: Dict[str, Tuple[str, bool, int]] = {}
    stage_state_names: Dict[str, Tuple[str, ...]] = {}
    stage_eq_1d: Dict[str, np.ndarray] = {}

    prev_state: Optional[np.ndarray] = (
        np.asarray(state_hint, dtype=np.float64).ravel() if state_hint is not None else None
    )

    for s in stage_order:
        norm_p = _normalize_model_params(fitted_stage_params[s])
        model_s = _instantiate_stage_model(model_factory, norm_p)
        if clean_cont in norm_p:
            pval = float(norm_p[clean_cont])
        else:
            pval = float(np.asarray(getattr(model_s, clean_cont), dtype=np.float64).ravel()[0])
            norm_p[clean_cont] = pval

        # Determine effective coupling strength for stage s
        if isinstance(coupling_a, Mapping):
            ca_s = float(coupling_a.get(s, norm_p.get("coupling.a", 0.0)))
        elif float(coupling_a) != 0.0:
            ca_s = float(coupling_a)
        elif has_nonzero_weights and "coupling.a" in norm_p:
            ca_s = float(norm_p["coupling.a"])
        else:
            ca_s = 0.0

        use_coupled_s = bool(
            has_nonzero_weights
            and abs(float(coupling_scale) * ca_s) > 0.0
        )

        raw_eq_hint: Optional[np.ndarray] = None
        hint_s: Optional[np.ndarray] = None
        if stage_equilibria is not None and s in stage_equilibria and stage_equilibria[s] is not None:
            raw_eq_hint = np.asarray(stage_equilibria[s], dtype=np.float64)
            if raw_eq_hint.ndim >= 2:
                hint_s = raw_eq_hint.reshape(raw_eq_hint.shape[0], -1).mean(axis=1)
            else:
                hint_s = raw_eq_hint.ravel()
        elif prev_state is not None:
            hint_s = prev_state

        if use_coupled_s:
            assert w_mat is not None
            x_init_coupled = raw_eq_hint if raw_eq_hint is not None else hint_s
            x_eq_net, A_full, eigs_use, res_norm, c_eq_mean = (
                _eval_coupled_equilibrium_and_jacobian(
                    model_s,
                    w_mat,
                    coupling_a=ca_s,
                    coupling_b=float(coupling_b),
                    coupling_scale=float(coupling_scale),
                    cvar=cvar,
                    local_coupling=local_coupling,
                    x_init=x_init_coupled,
                )
            )
            eq_1d = np.ascontiguousarray(x_eq_net[:, :, 0].mean(axis=1), dtype=np.float64)
            prev_state = eq_1d.copy()
            stab_str, is_stable, n_unstab = _classify_stability(eigs_use)
            s_names = tuple(str(sv) for sv in getattr(model_s, "state_variables", ()))
            if not s_names:
                s_names = tuple(f"u{i}" for i in range(eq_1d.size))

            # Build single-node Equilibrium pinned at c_eq_mean for 1D AUTO-2000 start
            eff_cont_c = coupling if coupling is not None else c_eq_mean
            eqs_pinned = bif.find_equilibria(
                model_s,
                initial_guesses=[eq_1d],
                n_starts=max(8, int(n_starts) // 4),
                coupling=eff_cont_c,
                local_coupling=(
                    local_coupling
                    if (local_coupling is None or np.ndim(local_coupling) == 0)
                    else None
                ),
            )
            eq_s = (
                _select_stage_equilibrium(eqs_pinned, hint=eq_1d, prefer_stable=is_stable)
                if eqs_pinned
                else eq_1d
            )

            stage_models[s] = model_s
            stage_eqs[s] = eq_s
            stage_norm_params[s] = norm_p
            stage_pvals[s] = pval
            stage_jacs[s] = A_full
            stage_eigs[s] = eigs_use
            stage_coupled_flags[s] = True
            stage_ca_vals[s] = ca_s
            stage_n_nodes[s] = int(w_mat.shape[0])
            stage_net_eqs[s] = x_eq_net
            stage_cont_coupling[s] = eff_cont_c
            stage_res_norms[s] = res_norm
            stage_stabilities[s] = (stab_str, is_stable, n_unstab)
            stage_state_names[s] = s_names
            stage_eq_1d[s] = eq_1d
        else:
            init_guesses = [hint_s] if hint_s is not None else None
            eqs_s = bif.find_equilibria(
                model_s,
                initial_guesses=init_guesses,
                n_starts=int(n_starts),
                coupling=coupling,
                local_coupling=local_coupling,
            )
            if not eqs_s:
                raise RuntimeError(
                    f"No equilibrium found for stage {s!r} ({type(model_s).__name__}, "
                    f"{clean_cont}={pval})."
                )
            eq_s = _select_stage_equilibrium(eqs_s, hint=hint_s, prefer_stable=True)
            prev_state = eq_s.state.copy()

            J_ad, eigs_ad = _eval_cpp_jacobian_and_eigs(model_s, eq_s.state, coupling=coupling)
            eigs_use = (
                eigs_ad
                if eigs_ad is not None
                else np.asarray(eq_s.eigenvalues, dtype=np.complex128)
            )

            stage_models[s] = model_s
            stage_eqs[s] = eq_s
            stage_norm_params[s] = norm_p
            stage_pvals[s] = pval
            stage_jacs[s] = J_ad
            stage_eigs[s] = eigs_use
            stage_coupled_flags[s] = False
            stage_ca_vals[s] = 0.0
            stage_n_nodes[s] = 1
            stage_net_eqs[s] = None
            stage_cont_coupling[s] = coupling
            stage_res_norms[s] = float(eq_s.residual_norm)
            stage_stabilities[s] = (str(eq_s.stability), bool(eq_s.stable), int(eq_s.n_unstable))
            stage_state_names[s] = tuple(eq_s.state_names)
            stage_eq_1d[s] = eq_s.state.copy()

    # Step 2: Trace 1D AUTO-2000 equilibrium continuation branch(es)
    def _run_continuation(model_obj: Any, eq_obj: Any, pval: float, cont_c: Any) -> Any:
        eff_lo = min(lo, pval - 0.05 * max(hi - lo, 1e-3))
        eff_hi = max(hi, pval + 0.05 * max(hi - lo, 1e-3))
        eff_lc = local_coupling if (local_coupling is None or np.ndim(local_coupling) == 0) else None
        return bif.continue_equilibria(
            model_obj,
            clean_cont,
            start=eq_obj,
            lim=(eff_lo, eff_hi),
            ds=float(ds),
            dsmin=float(dsmin),
            dsmax=float(dsmax),
            nmx=int(nmx),
            coupling=cont_c,
            local_coupling=eff_lc,
            **auto_kwargs,
        )

    ref_branch = _run_continuation(
        stage_models[ref_stage],
        stage_eqs[ref_stage],
        stage_pvals[ref_stage],
        stage_cont_coupling[ref_stage],
    )
    ref_hbs = sorted(ref_branch.special_points("HB"), key=lambda sp: sp.param1)
    ref_lps = sorted(ref_branch.special_points("LP"), key=lambda sp: sp.param1)

    stage_branches: Dict[str, Any] = {}
    stage_points: Dict[str, StageBifurcationPoint] = {}

    for s in stage_order:
        if per_stage_continuation:
            if s == ref_stage:
                br_s = ref_branch
            else:
                br_s = _run_continuation(
                    stage_models[s],
                    stage_eqs[s],
                    stage_pvals[s],
                    stage_cont_coupling[s],
                )
            stage_branches[s] = br_s
            hb_vals = sorted(float(sp.param1) for sp in br_s.special_points("HB"))
            lp_vals = sorted(float(sp.param1) for sp in br_s.special_points("LP"))
        else:
            stage_branches[s] = ref_branch
            hb_vals = [float(sp.param1) for sp in ref_hbs]
            lp_vals = [float(sp.param1) for sp in ref_lps]

        eigs_s = stage_eigs[s]
        pval = stage_pvals[s]
        stab_str, is_stable, n_unstab = stage_stabilities[s]

        max_re = float(np.max(eigs_s.real))
        damp_margin = -max_re
        damp_rate_s = damp_margin * unit_scale
        nat_freq = _dominant_oscillation_freq_hz(eigs_s, unit_scale)

        near_hb, d_hb, sd_hb = _nearest_special_point(pval, hb_vals)
        near_lp, d_lp, sd_lp = _nearest_special_point(pval, lp_vals)

        stage_points[s] = StageBifurcationPoint(
            stage=s,
            cont_param=clean_cont,
            param_value=pval,
            params=dict(stage_norm_params[s]),
            equilibrium=stage_eq_1d[s].copy(),
            state_names=stage_state_names[s],
            residual_norm=stage_res_norms[s],
            eigenvalues=eigs_s.copy(),
            jacobian=stage_jacs[s],
            stability=stab_str,
            stable=is_stable,
            n_unstable=n_unstab,
            damping_margin=damp_margin,
            damping_rate_s=damp_rate_s,
            natural_freq_hz=nat_freq,
            nearest_hopf=near_hb,
            dist_to_hopf=d_hb,
            signed_dist_to_hopf=sd_hb,
            nearest_lp=near_lp,
            dist_to_lp=d_lp,
            signed_dist_to_lp=sd_lp,
            hopf_points=hb_vals,
            lp_points=lp_vals,
            coupled=stage_coupled_flags[s],
            coupling_a=stage_ca_vals[s],
            n_nodes=stage_n_nodes[s],
            network_equilibrium=(
                stage_net_eqs[s].copy() if stage_net_eqs[s] is not None else None
            ),
        )

    any_coupled = any(stage_coupled_flags.values())
    return SleepBifurcationReport(
        cont_param=clean_cont,
        param_bounds=bounds_tuple,
        model_name=type(stage_models[ref_stage]).__name__,
        stages=stage_order,
        stage_points=stage_points,
        reference_branch=ref_branch,
        stage_branches=stage_branches,
        hopf_points=ref_hbs,
        lp_points=ref_lps,
        time_unit=time_unit,
        coupled=any_coupled,
    )


# ---------------------------------------------------------------------------
# 3. High-Level Multi-Stage DCM-CSD Sleep Trajectory Fitting
# ---------------------------------------------------------------------------


def _clone_fit_params_with_initials(
    fit_params: Sequence[Any],
    prev_params: Optional[Mapping[str, Any]],
) -> List[Any]:
    """Deep-copy FitParameters and optionally warm-start initials from ``prev_params``."""
    cloned = [copy.deepcopy(fp) for fp in fit_params]
    if not prev_params:
        return cloned
    for fp in cloned:
        fp_name = getattr(fp, "path", getattr(fp, "name", None))
        if fp_name not in prev_params:
            continue
        val = float(np.asarray(prev_params[fp_name], dtype=np.float64).ravel()[0])
        if not np.isfinite(val):
            continue
        lo, hi = getattr(fp, "bounds", (None, None))
        if lo is not None and hi is not None:
            lo_f, hi_f = float(lo), float(hi)
            pad = 0.02 * (hi_f - lo_f)
            val = float(np.clip(val, lo_f + pad, hi_f - pad))
        elif getattr(fp, "positive", False):
            val = max(val, 1e-4)
        fp.initial = val
    return cloned


def _infer_cont_bounds(
    fit_params: Sequence[Any],
    cont_param: str,
    fitted_stage_params: Mapping[str, Mapping[str, float]],
) -> Tuple[float, float]:
    """Infer sensible continuation bounds from FitParameter bounds or fitted values."""
    clean = cont_param[len("model."):] if cont_param.startswith("model.") else cont_param
    vals = []
    for pdict in fitted_stage_params.values():
        if clean in pdict:
            vals.append(float(pdict[clean]))
        elif f"model.{clean}" in pdict:
            vals.append(float(pdict[f"model.{clean}"]))

    for fp in fit_params:
        fp_name = getattr(fp, "path", getattr(fp, "name", None))
        if fp_name in (cont_param, clean, f"model.{clean}"):
            lo, hi = getattr(fp, "bounds", (None, None))
            if lo is not None and hi is not None:
                span = float(hi) - float(lo)
                return (float(lo) - 0.35 * span, float(hi) + 0.35 * span)

    if vals:
        vmin, vmax = min(vals), max(vals)
        span = max(vmax - vmin, 0.2 * max(abs(vmax), 1.0))
        return (vmin - 0.5 * span, vmax + 0.5 * span)
    return (-1.0, 1.0)


def fit_sleep_stage_trajectory(
    stage_spectra: SleepStageSpectra,
    model_builder: Callable[[Mapping[str, float]], Any],
    base_params: Mapping[str, float],
    fit_params: Sequence[Any],
    *,
    stages: Optional[Sequence[str]] = None,
    priors: Sequence[Any] = (),
    connectivity: Any = None,
    weights: Optional[np.ndarray] = None,
    tract_lengths: Optional[np.ndarray] = None,
    speed: Optional[float] = None,
    gain: Optional[np.ndarray] = None,
    obs_svar: int = 0,
    obs_weights: Optional[Any] = None,
    noise_svars: Optional[Sequence[int]] = None,
    coupling_a: float = 0.0,
    inn_sigma: float = 1.0,
    inn_alpha: float = 0.5,
    obs_sigma: float = 0.1,
    obs_alpha: float = 0.5,
    x_init: Optional[np.ndarray] = None,
    loss: str = "log_csd_mse",
    use_psd_only: bool = False,
    psd_scale: float = 1.0,
    freq_slice: Optional[slice] = None,
    fmin: Optional[float] = None,
    fmax: Optional[float] = None,
    warm_start_stages: bool = False,
    optimizer: Optional[Any] = None,
    maxiter: int = 40,
    compute_laplace: bool = False,
    cont_param: Optional[str] = None,
    param_bounds: Optional[Tuple[float, float]] = None,
    bifurcation_kwargs: Optional[Mapping[str, Any]] = None,
    time_unit: str = "ms",
) -> SleepTrajectoryFitResult:
    """Fit a TVB neural mass ``CSDFitProblem`` across sleep stages and track bifurcations.

    Parameters
    ----------
    stage_spectra : SleepStageSpectra
        Output of :func:`extract_sleep_stage_spectra`.
    model_builder : callable
        Callable ``model_builder(params_dict) -> tvb.simulator.models.Model``
        that constructs and configures a TVB model for a parameter dictionary.
    base_params : mapping of str -> float
        Baseline model parameter dictionary passed to ``model_builder``.
    fit_params : sequence of FitParameter
        Parameters to optimize via :class:`~tvb.simulator.fit.CSDFitProblem`.
    stages : sequence of str, optional
        Ordered sleep stages to fit (defaults to ``stage_spectra.stages``).
    priors : sequence of BasePrior, optional
        Optional Bayesian priors passed to ``CSDFitProblem``.
    connectivity : Connectivity, optional
        Optional TVB ``Connectivity`` (if omitted, ``weights`` is used or an
        uncoupled bank of nodes matching ``gain`` / channels is constructed).
    weights, tract_lengths, speed : array / float, optional
        Optional connectome matrices and conduction speed (mm/ms).
    gain : np.ndarray, optional
        Sensor forward gain matrix ``(C, N)`` in the same amplitude units as
        ``psd_scale * signal``. Defaults to ``np.eye(C)``.
    obs_svar, obs_weights, noise_svars : optional
        Observation state readout and stochastic innovation state indices.
    coupling_a : float, optional
        Baseline linear coupling scale (default ``0.0`` for single-node/uncoupled).
    inn_sigma, inn_alpha, obs_sigma, obs_alpha : float, optional
        Baseline colored :math:`1/f^\\alpha` innovation and observation noise parameters.
    x_init : np.ndarray, optional
        Initial equilibrium guess ``(n_svar, n_nodes, 1)``.
    loss : str, optional
        ``CSDFitProblem`` loss (default ``"log_csd_mse"``, or ``"log_psd_mse"``
        when ``use_psd_only=True``).
    use_psd_only : bool, optional
        If ``True``, fit auto-PSD ``(F, C)`` with ``loss="log_psd_mse"``.
    psd_scale : float, optional
        Amplitude scaling factor applied to empirical spectra (``target * psd_scale**2``)
        so spectral densities are :math:`\\mathcal{O}(1)` during optimization
        (e.g. ``1e6`` to convert Volts to microvolts).
    freq_slice : slice, optional
        Optional slice into the frequency grid (e.g. ``slice(None, None, 2)``).
    fmin, fmax : float, optional
        Optional frequency crop applied before fitting.
    warm_start_stages : bool, optional
        If ``True``, initialize each stage from the previous stage's MAP estimate
        and equilibrium. If ``False`` (default), start every stage from the
        consistent user-provided ``fit_params`` initials.
    optimizer : optimizer instance, optional
        TVB fit optimizer (defaults to ``ScipyOptimizer("L-BFGS-B", maxiter=maxiter)``).
    maxiter : int, optional
        Maximum L-BFGS-B iterations per stage when ``optimizer`` is ``None``.
    compute_laplace : bool, optional
        If ``True``, compute :func:`~tvb.simulator.fit.laplace_evidence` (Free
        Energy, AIC, BIC) per stage and aggregate totals across stages.
    cont_param : str, optional
        When provided, automatically runs :func:`compute_stage_bifurcation_margins`
        along ``cont_param`` across all fitted stages.
    param_bounds : (float, float), optional
        Continuation bounds for ``cont_param`` (inferred automatically if ``None``).
    bifurcation_kwargs : mapping, optional
        Extra keyword arguments forwarded to :func:`compute_stage_bifurcation_margins`.
    time_unit : {"ms", "s"}, optional
        Model ODE time unit (default ``"ms"``).

    Returns
    -------
    SleepTrajectoryFitResult
    """
    from tvb.simulator.fit import CSDFitProblem, ScipyOptimizer, csd_to_psd

    stage_order = tuple(
        stage_spectra.stages if stages is None else [str(s) for s in stages]
    )
    if not stage_order:
        raise ValueError("No sleep stages selected for trajectory fitting.")

    freqs_all = np.asarray(stage_spectra.freqs_hz, dtype=np.float64)
    freq_mask = np.ones(freqs_all.size, dtype=bool)
    if fmin is not None:
        freq_mask &= freqs_all >= float(fmin)
    if fmax is not None:
        freq_mask &= freqs_all <= float(fmax)
    idx_f = np.flatnonzero(freq_mask)
    if freq_slice is not None:
        idx_f = idx_f[freq_slice]
    if idx_f.size == 0:
        raise ValueError("Selected frequency mask/slice is empty.")
    freqs_fit = np.ascontiguousarray(freqs_all[idx_f], dtype=np.float64)

    n_ch = len(stage_spectra.ch_names)
    eff_gain = gain
    eff_weights = weights
    if connectivity is None and eff_weights is None:
        n_nodes = int(eff_gain.shape[1]) if eff_gain is not None else n_ch
        eff_weights = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    if eff_gain is None:
        n_nodes_g = (
            int(connectivity.number_of_regions)
            if connectivity is not None
            else int(eff_weights.shape[0])
        )
        if n_nodes_g == n_ch:
            eff_gain = np.eye(n_ch, dtype=np.float64)
        else:
            eff_gain = np.ones((n_ch, n_nodes_g), dtype=np.float64) / float(n_nodes_g)

    eff_loss = "log_psd_mse" if use_psd_only else str(loss)
    scale2 = float(psd_scale) ** 2

    stage_fits: Dict[str, StageFitSummary] = {}
    fit_results: Dict[str, Any] = {}
    fitted_stage_params: Dict[str, Dict[str, float]] = {}
    log_psd_corr_map: Dict[str, float] = {}
    pred_psd_map: Dict[str, np.ndarray] = {}
    pred_csd_map: Dict[str, np.ndarray] = {}
    stage_eq_map: Dict[str, np.ndarray] = {}

    prev_fitted: Optional[Dict[str, float]] = None
    prev_x_star: Optional[np.ndarray] = x_init

    for stage_name in stage_order:
        t0 = time.perf_counter()
        if stage_name not in stage_spectra.psd:
            raise KeyError(f"Stage {stage_name!r} not found in stage_spectra.")

        stage_params_init = _clone_fit_params_with_initials(
            fit_params, prev_fitted if warm_start_stages else None
        )
        init_dict = dict(base_params)
        for fp in stage_params_init:
            fp_name = getattr(fp, "path", getattr(fp, "name", ""))
            if fp_name.startswith("model."):
                init_dict[fp_name[len("model."):]] = float(
                    np.asarray(fp.initial, dtype=np.float64).ravel()[0]
                )
        model_s = _instantiate_stage_model(model_builder, init_dict)

        emp_psd_s = np.ascontiguousarray(stage_spectra.psd[stage_name][idx_f] * scale2, dtype=np.float64)
        emp_csd_s = np.ascontiguousarray(stage_spectra.csd[stage_name][idx_f] * scale2, dtype=np.complex128)
        target_s = emp_psd_s if use_psd_only else emp_csd_s

        x_init_s = prev_x_star if (warm_start_stages and prev_x_star is not None) else x_init

        prob_s = CSDFitProblem(
            model_s,
            connectivity=connectivity,
            weights=eff_weights,
            tract_lengths=tract_lengths,
            speed=speed,
            freqs_hz=freqs_fit,
            target_csd=target_s,
            params=stage_params_init,
            priors=list(priors),
            gain=eff_gain,
            obs_svar=obs_svar,
            obs_weights=obs_weights,
            noise_svars=noise_svars,
            coupling_a=coupling_a,
            inn_sigma=inn_sigma,
            inn_alpha=inn_alpha,
            obs_sigma=obs_sigma,
            obs_alpha=obs_alpha,
            x_init=x_init_s,
            loss=eff_loss,
            time_unit=time_unit,
        )

        ev_init = prob_s.evaluate(prob_s.initial_z(), compute_grad=False)
        opt = optimizer if optimizer is not None else ScipyOptimizer("L-BFGS-B", maxiter=int(maxiter))
        res_s = opt.run(prob_s)
        ev_fit = prob_s.evaluate(res_s.z, compute_grad=False)
        _, pred_csd_s = prob_s.predict(res_s.z)
        pred_psd_s = np.maximum(csd_to_psd(pred_csd_s), 1e-30)

        log_emp_mean = np.log(np.maximum(emp_psd_s.mean(axis=1), 1e-30))
        log_pred_mean = np.log(np.maximum(pred_psd_s.mean(axis=1), 1e-30))
        if np.std(log_emp_mean) > 1e-12 and np.std(log_pred_mean) > 1e-12:
            r_mean = float(np.corrcoef(log_emp_mean, log_pred_mean)[0, 1])
        else:
            r_mean = 0.0

        r_ch = np.zeros(emp_psd_s.shape[1], dtype=np.float64)
        for c in range(emp_psd_s.shape[1]):
            le = np.log(np.maximum(emp_psd_s[:, c], 1e-30))
            lp = np.log(np.maximum(pred_psd_s[:, c], 1e-30))
            if np.std(le) > 1e-12 and np.std(lp) > 1e-12:
                r_ch[c] = float(np.corrcoef(le, lp)[0, 1])

        fitted_flat = {
            str(k): float(np.asarray(v, dtype=np.float64).ravel()[0])
            for k, v in res_s.params.items()
        }
        merged_stage = dict(base_params)
        merged_stage.update(fitted_flat)
        for k, v in fitted_flat.items():
            if k.startswith("model."):
                merged_stage[k[len("model."):]] = v

        eq_star = (
            prob_s._last_x_star.copy()
            if getattr(prob_s, "_last_x_star", None) is not None
            else None
        )
        lap_res = prob_s.laplace_evidence(res_s) if compute_laplace else None
        elapsed = time.perf_counter() - t0

        stage_fits[stage_name] = StageFitSummary(
            stage=stage_name,
            fit_result=res_s,
            problem=prob_s,
            fitted_params=merged_stage,
            freqs_hz=freqs_fit,
            emp_psd=emp_psd_s,
            pred_psd=pred_psd_s,
            pred_csd=pred_csd_s,
            log_psd_corr=r_mean,
            per_channel_log_psd_corr=r_ch,
            initial_data_loss=float(ev_init.data_loss),
            final_data_loss=float(ev_fit.data_loss),
            equilibrium=eq_star,
            laplace=lap_res,
            elapsed_s=elapsed,
        )
        fit_results[stage_name] = res_s
        fitted_stage_params[stage_name] = merged_stage
        log_psd_corr_map[stage_name] = r_mean
        pred_psd_map[stage_name] = pred_psd_s
        pred_csd_map[stage_name] = pred_csd_s
        if eq_star is not None:
            stage_eq_map[stage_name] = eq_star

        prev_fitted = fitted_flat
        if eq_star is not None:
            prev_x_star = eq_star

    bif_report: Optional[SleepBifurcationReport] = None
    if cont_param is not None:
        eff_bounds = (
            param_bounds
            if param_bounds is not None
            else _infer_cont_bounds(fit_params, cont_param, fitted_stage_params)
        )
        bif_kw = dict(bifurcation_kwargs or {})
        w_bif = (
            np.asarray(connectivity.weights, dtype=np.float64)
            if (connectivity is not None and eff_weights is None)
            else eff_weights
        )
        stage_ca_map = {
            st: float(fitted_stage_params[st].get("coupling.a", coupling_a))
            for st in stage_order
        }
        has_coupled = (
            w_bif is not None
            and bool(np.any(np.asarray(w_bif, dtype=np.float64) != 0.0))
            and any(abs(v) > 0.0 for v in stage_ca_map.values())
        )
        if has_coupled:
            bif_kw.setdefault("weights", w_bif)
            bif_kw.setdefault("coupling_a", stage_ca_map)
        bif_report = compute_stage_bifurcation_margins(
            model_builder,
            fitted_stage_params,
            cont_param,
            eff_bounds,
            stages=stage_order,
            stage_equilibria=stage_eq_map if stage_eq_map else None,
            time_unit=time_unit,
            **bif_kw,
        )

    tot_log_ev: Optional[float] = None
    tot_bic: Optional[float] = None
    tot_aic: Optional[float] = None
    if compute_laplace:
        tot_log_ev = float(sum(sf.laplace.log_evidence for sf in stage_fits.values()))
        tot_bic = float(sum(sf.laplace.bic for sf in stage_fits.values()))
        tot_aic = float(sum(sf.laplace.aic for sf in stage_fits.values()))

    return SleepTrajectoryFitResult(
        stages=stage_order,
        stage_fits=stage_fits,
        fit_results=fit_results,
        fitted_stage_params=fitted_stage_params,
        log_psd_corr=log_psd_corr_map,
        pred_psd=pred_psd_map,
        pred_csd=pred_csd_map,
        bifurcation_report=bif_report,
        total_log_evidence=tot_log_ev,
        total_bic=tot_bic,
        total_aic=tot_aic,
    )


__all__ = [
    "CANONICAL_SLEEP_BANDS",
    "CANONICAL_SLEEP_STAGES",
    "STAGE_MAP",
    "SleepBifurcationReport",
    "SleepStageSpectra",
    "SleepTrajectoryFitResult",
    "StageBifurcationPoint",
    "StageFitSummary",
    "compute_stage_bifurcation_margins",
    "extract_sleep_stage_spectra",
    "fit_sleep_stage_trajectory",
]

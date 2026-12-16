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

"""MNE-Python Time-Frequency (TFR), Analytic Envelope, and STFT-Token Bridge for TVB.

Bridges MNE-Python time-frequency representations and band-limited oscillatory
envelopes (e.g., sensorimotor mu/beta ERD-ERS) directly into:

- :class:`tvb.simulator.fit.TrajectoryTarget` (``loss="envelope_phase"`` for
  differentiable C++ Hilbert analytic envelope + phase matching),
- :class:`tvb.inference.FeaturePipeline` (``["stft_tokens"]``) and
  :class:`tvb.inference.AttnMAFEstimator` (Transformer neural posterior estimation).

All MNE-Python imports are performed lazily inside function bodies so that
importing :mod:`tvb.mne.tfr` never requires ``mne`` to be installed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, hilbert, sosfiltfilt

from tvb.mne.connectome import _require_mne


@dataclass
class TFRResult:
    """Structured container returned by :func:`tfr_from_mne`.

    Supports both attribute access (``res.power``, ``res.times``, ``res.freqs``,
    ``res.ch_names``, ``res.tfr_mne``) and mapping-style lookup (``res["power"]``).
    """

    times: np.ndarray
    freqs: np.ndarray
    power: np.ndarray
    ch_names: List[str]
    tfr_mne: Any

    @property
    def times_ms(self) -> np.ndarray:
        """Time axis in milliseconds (TVB convention)."""
        return np.asarray(self.times, dtype=np.float64) * 1e3

    def keys(self) -> Tuple[str, ...]:
        return ("times", "freqs", "power", "ch_names", "tfr_mne")

    def __getitem__(self, key: str) -> Any:
        if key in self.keys():
            return getattr(self, key)
        raise KeyError(key)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key) if key in self.keys() else default

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and key in self.keys()

    def __iter__(self) -> Iterator[str]:
        return iter(self.keys())


def _picks_to_idx_fn():
    """Return MNE's ``_picks_to_idx`` across MNE >= 1.6 (``_fiff`` or ``io``)."""
    _require_mne()
    try:
        from mne._fiff.pick import _picks_to_idx
    except ImportError:  # pragma: no cover - older MNE fallback
        from mne.io.pick import _picks_to_idx  # type: ignore
    return _picks_to_idx


def _infer_out_ch_types(forward_op: Any) -> Union[str, List[str]]:
    """Select MNE-compatible data channel types for projected ``forward_op`` output."""
    n_out = int(forward_op.n_out)
    ch_types = list(getattr(forward_op, "ch_types", []))
    if len(ch_types) == n_out:
        return ch_types
    modality = str(getattr(forward_op, "modality", "")).upper()
    if modality == "MEG":
        return "mag"
    if modality == "SEEG":
        return "seeg"
    return "eeg"


def _extract_mne_sensor_array(
    inst: Any,
    *,
    forward_op: Optional[Any] = None,
    picks: Optional[Any] = None,
) -> Tuple[np.ndarray, np.ndarray, float, List[str], bool]:
    """Extract ``(data, times_s, sfreq, ch_names, is_epochs)`` from an MNE object.

    Returns ``data`` with shape ``(C, T)`` for Raw/Evoked or ``(E, C, T)`` for Epochs.
    """
    mne = _require_mne()
    is_raw = isinstance(inst, mne.io.BaseRaw)
    is_epochs = isinstance(inst, mne.BaseEpochs)
    is_evoked = isinstance(inst, mne.Evoked)
    if not (is_raw or is_epochs or is_evoked):
        raise TypeError(
            "Expected an mne Raw, Epochs, or Evoked instance, "
            f"got {type(inst).__name__}."
        )

    sfreq = float(inst.info["sfreq"])
    times_s = np.ascontiguousarray(inst.times, dtype=np.float64)

    if forward_op is not None:
        data = forward_op.apply_to_data(inst, as_tvb_target=False)
        ch_names = list(forward_op.out_ch_names)
        return np.ascontiguousarray(data, dtype=np.float64), times_s, sfreq, ch_names, is_epochs

    if picks is None:
        pick_idx = mne.pick_types(
            inst.info, meg=True, eeg=True, seeg=True, ecog=True, dbs=True, exclude="bads"
        )
        if len(pick_idx) == 0:
            pick_idx = np.arange(len(inst.ch_names), dtype=np.intp)
    else:
        _picks_to_idx = _picks_to_idx_fn()
        pick_idx = np.asarray(
            _picks_to_idx(inst.info, picks, none="data", exclude="bads", allow_empty=False),
            dtype=np.intp,
        )

    ch_names = [str(inst.ch_names[int(i)]) for i in pick_idx]
    if is_raw:
        data = np.asarray(inst.get_data(picks=pick_idx), dtype=np.float64)
    elif is_epochs:
        data = np.asarray(inst.get_data(picks=pick_idx), dtype=np.float64)
    else:
        data = np.asarray(inst.data[pick_idx], dtype=np.float64)

    return np.ascontiguousarray(data, dtype=np.float64), times_s, sfreq, ch_names, is_epochs


def _apply_envelope_baseline(
    env: np.ndarray,
    times_s: np.ndarray,
    baseline: Tuple[Optional[float], Optional[float]],
    mode: str = "percent",
    eps: float = 1e-12,
) -> np.ndarray:
    """Normalize an envelope array along its trailing time axis relative to ``baseline``."""
    bmin, bmax = baseline
    lo = float(times_s[0]) if bmin is None else float(bmin)
    hi = float(times_s[-1]) if bmax is None else float(bmax)
    mask = (times_s >= lo - 1e-12) & (times_s <= hi + 1e-12)
    if not np.any(mask):
        raise ValueError(
            f"Baseline window ({bmin}, {bmax}) s selects no samples in "
            f"[{times_s[0]:.4f}, {times_s[-1]:.4f}] s."
        )

    base_seg = env[..., mask]
    base_mean = np.mean(base_seg, axis=-1, keepdims=True)
    mode_low = str(mode).lower()
    if mode_low == "percent":
        return (env - base_mean) / np.maximum(np.abs(base_mean), eps)
    if mode_low == "ratio":
        return env / np.maximum(base_mean, eps)
    if mode_low == "logratio":
        return np.log10(np.maximum(env, eps) / np.maximum(base_mean, eps))
    if mode_low == "db":
        return 20.0 * np.log10(np.maximum(env, eps) / np.maximum(base_mean, eps))
    if mode_low == "mean":
        return env - base_mean
    if mode_low == "zscore":
        base_std = np.std(base_seg, axis=-1, keepdims=True)
        return (env - base_mean) / np.maximum(base_std, eps)
    raise ValueError(
        f"Unsupported baseline_mode {mode!r}; expected one of "
        "'percent', 'ratio', 'logratio', 'db', 'mean', 'zscore'."
    )


def tfr_from_mne(
    epochs: Any,
    freqs: Sequence[float],
    n_cycles: Optional[Union[float, Sequence[float]]] = None,
    method: str = "morlet",
    forward_op: Optional[Any] = None,
    baseline: Optional[Tuple[Optional[float], Optional[float]]] = None,
    mode: str = "logratio",
    average: bool = True,
    *,
    picks: Optional[Any] = None,
    decim: int = 1,
    n_jobs: Optional[int] = None,
    verbose: Any = False,
    **method_kw: Any,
) -> TFRResult:
    """Compute MNE time-frequency power, optionally in :class:`ForwardOperator` space.

    When ``forward_op`` is provided, epochs are first projected through
    :meth:`ForwardOperator.apply_to_data` (applying exact channel ordering,
    SSP, montage/bipolar referencing, and noise covariance whitening) so that
    the resulting time-frequency representation lives in the exact same
    observation space as TVB's forward monitor.

    Parameters
    ----------
    epochs : mne.BaseEpochs or mne.Evoked
        Epoched (or evoked) MNE sensor data.
    freqs : array-like of float
        Frequencies of interest in Hz.
    n_cycles : float or array-like of float, optional
        Number of cycles per frequency. Defaults to ``np.maximum(freqs / 2.0, 2.0)``.
    method : {"morlet", "multitaper"}
        Time-frequency decomposition method passed to ``compute_tfr``.
    forward_op : ForwardOperator, optional
        If provided, project sensor data into the operator's observation space
        before computing the TFR.
    baseline : tuple of (float or None, float or None), optional
        Baseline interval in seconds ``(bmin, bmax)`` applied via
        ``tfr.apply_baseline(baseline=baseline, mode=mode)``.
    mode : str
        Baseline correction mode (e.g., ``"logratio"``, ``"percent"``,
        ``"ratio"``, ``"mean"``, ``"zscore"``).
    average : bool
        Whether to average TFR power across epochs (only applies to ``Epochs``).
    picks : str, list, array, or None
        Channel picks when ``forward_op`` is ``None``.
    decim : int
        Decimation factor passed to ``compute_tfr``.
    n_jobs : int, optional
        Number of parallel jobs passed to MNE.
    verbose : bool, str, or int
        MNE verbosity level.
    **method_kw
        Additional keyword arguments forwarded to ``compute_tfr``.

    Returns
    -------
    TFRResult
        Dataclass (also supporting dict-style indexing) with attributes:
        ``times`` ``(T,)`` in seconds, ``freqs`` ``(F,)`` in Hz,
        ``power`` ``(C, F, T)`` (or ``(E, C, F, T)`` when ``average=False``),
        ``ch_names`` ``list[str]``, and ``tfr_mne`` (MNE TFR object).
    """
    mne = _require_mne()

    freqs_arr = np.ascontiguousarray(freqs, dtype=np.float64)
    if freqs_arr.ndim != 1 or freqs_arr.size == 0:
        raise ValueError("freqs must be a non-empty 1D sequence of frequencies in Hz.")
    if np.any(freqs_arr <= 0.0) or not np.all(np.isfinite(freqs_arr)):
        raise ValueError("freqs must contain finite positive values.")

    method_low = str(method).lower()
    if method_low not in ("morlet", "multitaper", "stockwell"):
        raise ValueError(
            f"Unsupported TFR method {method!r}; expected 'morlet', 'multitaper', or 'stockwell'."
        )

    is_epochs = isinstance(epochs, mne.BaseEpochs)
    is_evoked = isinstance(epochs, mne.Evoked)
    if not (is_epochs or is_evoked):
        raise TypeError(
            "epochs must be an mne.BaseEpochs or mne.Evoked instance, "
            f"got {type(epochs).__name__}."
        )

    if n_cycles is None:
        eff_n_cycles: Any = np.maximum(freqs_arr / 2.0, 2.0)
    else:
        eff_n_cycles = n_cycles

    if forward_op is not None:
        Y = forward_op.apply_to_data(epochs, as_tvb_target=False)
        sfreq = float(epochs.info["sfreq"])
        info_out = mne.create_info(
            ch_names=list(forward_op.out_ch_names),
            sfreq=sfreq,
            ch_types=_infer_out_ch_types(forward_op),
        )
        if is_epochs:
            inst_work: Any = mne.EpochsArray(
                Y,
                info_out,
                tmin=float(epochs.tmin),
                events=epochs.events.copy() if getattr(epochs, "events", None) is not None else None,
                event_id=dict(epochs.event_id) if getattr(epochs, "event_id", None) is not None else None,
                verbose=verbose,
            )
        else:
            inst_work = mne.EvokedArray(
                Y,
                info_out,
                tmin=float(epochs.tmin),
                nave=int(getattr(epochs, "nave", 1)),
                verbose=verbose,
            )
        eff_picks: Any = "all"
    else:
        inst_work = epochs
        eff_picks = picks

    tfr_kwargs: dict[str, Any] = dict(method_kw)
    if method_low != "stockwell":
        tfr_kwargs["n_cycles"] = eff_n_cycles
    if is_epochs:
        tfr_kwargs["average"] = bool(average)
        tfr_kwargs["return_itc"] = False

    tfr_obj = inst_work.compute_tfr(
        method=method_low,
        freqs=freqs_arr,
        picks=eff_picks,
        decim=int(decim),
        n_jobs=n_jobs,
        verbose=verbose,
        **tfr_kwargs,
    )

    if baseline is not None:
        tfr_obj.apply_baseline(baseline=baseline, mode=mode, verbose=verbose)

    return TFRResult(
        times=np.ascontiguousarray(tfr_obj.times, dtype=np.float64),
        freqs=np.ascontiguousarray(tfr_obj.freqs, dtype=np.float64),
        power=np.ascontiguousarray(tfr_obj.data, dtype=np.float64),
        ch_names=list(tfr_obj.ch_names),
        tfr_mne=tfr_obj,
    )


def band_envelope_from_mne(
    inst: Any,
    fmin: float,
    fmax: float,
    forward_op: Optional[Any] = None,
    baseline: Optional[Tuple[Optional[float], Optional[float]]] = None,
    smooth_ms: Optional[float] = None,
    average_epochs: bool = True,
    *,
    baseline_mode: str = "percent",
    picks: Optional[Any] = None,
    sfreq: Optional[float] = None,
    tmin_s: float = 0.0,
    filter_order: int = 4,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute a band-limited analytic Hilbert amplitude envelope aligned with TVB.

    Extracts single-trial (or evoked/raw) narrow-band activity in ``[fmin, fmax]`` Hz
    using zero-phase Butterworth bandpass filtering followed by the analytic
    Hilbert amplitude envelope ``|H(x)|``. For ``Epochs``, envelopes are computed
    per trial *before* epoch averaging so non-phase-locked induced power changes
    (such as sensorimotor mu/beta ERD and post-stimulus ERS rebound) are preserved.

    Parameters
    ----------
    inst : mne.io.BaseRaw, mne.BaseEpochs, mne.Evoked, or np.ndarray
        Input MNE data object, or a NumPy array of shape ``(C, T)`` or ``(E, C, T)``
        (when ``sfreq`` is given).
    fmin, fmax : float
        Lower and upper bandpass cutoff frequencies in Hz (``0 < fmin < fmax < sfreq / 2``).
    forward_op : ForwardOperator, optional
        If provided, projects data through ``forward_op.apply_to_data`` before
        bandpass filtering and envelope extraction.
    baseline : tuple of (float or None, float or None), optional
        Baseline window in seconds ``(bmin, bmax)`` for envelope normalization.
    smooth_ms : float, optional
        Gaussian temporal smoothing standard deviation in milliseconds.
    average_epochs : bool
        When ``inst`` is ``Epochs`` (or a 3D array), average trial envelopes
        into shape ``(T, 1, C, 1)`` if ``True``, or keep trials along the mode
        axis ``(T, 1, C, E)`` if ``False``.
    baseline_mode : {"percent", "ratio", "logratio", "db", "mean", "zscore"}
        Baseline normalization convention when ``baseline`` is provided.
    picks : str, list, array, or None
        Channel picks when ``forward_op`` is ``None`` and ``inst`` is an MNE object.
    sfreq : float, optional
        Sampling rate in Hz (required when ``inst`` is a NumPy array).
    tmin_s : float
        Start time in seconds when ``inst`` is a NumPy array.
    filter_order : int
        Butterworth bandpass filter order (applied via ``sosfiltfilt``).

    Returns
    -------
    times_ms : np.ndarray, shape ``(T,)``
        Time stamps in milliseconds (TVB convention).
    envelope_4d : np.ndarray, shape ``(T, 1, C, 1)`` or ``(T, 1, C, E)``
        Band-limited Hilbert amplitude envelope in TVB 4D monitor layout.
    """
    if isinstance(inst, np.ndarray):
        if sfreq is None or float(sfreq) <= 0.0:
            raise ValueError("sfreq must be a positive float when inst is a numpy.ndarray.")
        eff_sfreq = float(sfreq)
        if forward_op is not None:
            data = forward_op.apply_to_data(inst, as_tvb_target=False)
        else:
            data = np.asarray(inst, dtype=np.float64)
            if data.ndim == 1:
                data = data[np.newaxis, :]
            elif data.ndim not in (2, 3):
                raise ValueError(f"Expected 1D, 2D, or 3D ndarray, got shape {data.shape}.")
        is_epochs = data.ndim == 3
        n_times = int(data.shape[-1])
        times_s = float(tmin_s) + np.arange(n_times, dtype=np.float64) / eff_sfreq
    else:
        data, times_s, eff_sfreq, _ch_names, is_epochs = _extract_mne_sensor_array(
            inst, forward_op=forward_op, picks=picks
        )

    f_lo = float(fmin)
    f_hi = float(fmax)
    nyq = 0.5 * eff_sfreq
    if not (0.0 < f_lo < f_hi < nyq):
        raise ValueError(
            f"Require 0 < fmin < fmax < sfreq/2 ({nyq:.2f} Hz), got fmin={f_lo}, fmax={f_hi}."
        )
    if data.shape[-1] < 16:
        raise ValueError(f"Time series too short ({data.shape[-1]} samples) for bandpass envelope.")

    sos = butter(int(filter_order), [f_lo / nyq, f_hi / nyq], btype="bandpass", output="sos")
    padlen = min(3 * (2 * len(sos) + 1), data.shape[-1] - 1)
    filt = sosfiltfilt(sos, data, axis=-1, padlen=padlen)
    env = np.abs(hilbert(filt, axis=-1))

    if is_epochs and average_epochs:
        env = np.mean(env, axis=0)
        is_epochs_out = False
    else:
        is_epochs_out = is_epochs

    if smooth_ms is not None and float(smooth_ms) > 0.0:
        sigma_samples = (float(smooth_ms) * 1e-3) * eff_sfreq
        if sigma_samples > 0.0:
            env = gaussian_filter1d(env, sigma=sigma_samples, axis=-1, mode="nearest")

    if baseline is not None:
        env = _apply_envelope_baseline(env, times_s, baseline=baseline, mode=baseline_mode)

    if is_epochs_out:
        # (E, C, T) -> (T, 1, C, E)
        env_4d = np.ascontiguousarray(
            np.transpose(env, (2, 1, 0))[:, np.newaxis, :, :], dtype=np.float64
        )
    else:
        # (C, T) -> (T, 1, C, 1)
        env_4d = np.ascontiguousarray(env.T[:, np.newaxis, :, np.newaxis], dtype=np.float64)

    times_ms = np.ascontiguousarray(times_s * 1e3, dtype=np.float64)
    return times_ms, env_4d


def stft_tokens_from_mne(
    inst_or_array: Any,
    fs: Optional[float] = None,
    nperseg: int = 64,
    noverlap: int = 32,
    fmin: float = 4.0,
    fmax: float = 40.0,
    forward_op: Optional[Any] = None,
    log_power: bool = True,
    *,
    picks: Optional[Any] = None,
    log_eps: float = 1e-12,
    return_meta: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Extract 3D log-STFT tokens in TVB's ``AttnMAFEstimator`` / ``stft_tokens`` layout.

    Produces a 3D float64 tensor of shape ``(batch, n_frames, n_channels * n_freq_bins)``
    matching the exact periodic-Hann one-sided PSD normalization and channel-major /
    frequency-minor token packing used by TVB's
    :class:`tvb.inference.FeaturePipeline` (``["stft_tokens"]``) and
    :class:`tvb.inference.AttnMAFEstimator`.

    When ``fmin=0.0`` and ``log_power=True``, output values match TVB's C++/NumPy
    ``stft_tokens`` feature (``stft_win_samples=nperseg``,
    ``stft_hop_samples=nperseg - noverlap``, ``stft_f_max_hz=fmax``) to machine
    precision.

    Parameters
    ----------
    inst_or_array : mne.BaseEpochs, mne.Evoked, mne.io.BaseRaw, or np.ndarray
        Input MNE object or NumPy array. Supported NumPy array layouts when
        ``forward_op is None``:

        - ``(T,)`` -> ``(1, 1, T)``
        - ``(C, T)`` (MNE channel-first) -> ``(1, C, T)``
        - ``(B, C, T)`` (MNE Epochs) -> ``(B, C, T)``
        - ``(T, V, C, M)`` (TVB 4D monitor output) -> ``(1, V * C * M, T)``
    fs : float, optional
        Sampling rate in Hz. Inferred from ``inst_or_array.info["sfreq"]`` for
        MNE objects; required for NumPy arrays.
    nperseg : int
        STFT window length in samples (periodic Hann window).
    noverlap : int
        Overlap between consecutive STFT frames in samples (``0 <= noverlap < nperseg``).
    fmin, fmax : float
        Lower and upper frequency bounds in Hz (inclusive).
    forward_op : ForwardOperator, optional
        If provided, projects data through ``forward_op.apply_to_data`` first.
    log_power : bool
        If ``True`` (default), returns ``log10(maximum(psd, log_eps))`` matching
        TVB's ``stft_tokens`` feature; if ``False``, returns linear one-sided PSD.
    picks : str, list, array, or None
        Channel picks when ``forward_op`` is ``None`` and input is an MNE object.
    log_eps : float
        Floor applied before ``log10`` when ``log_power=True``.
    return_meta : bool
        If ``True``, returns ``(tokens, frame_times_s, freqs_hz)``; otherwise
        returns ``tokens`` alone.

    Returns
    -------
    tokens : np.ndarray, shape ``(batch, n_frames, n_channels * n_freq_bins)``
        Float64 STFT token sequence ready for :class:`tvb.inference.AttnMAFEstimator`.
    """
    nperseg_i = int(nperseg)
    noverlap_i = int(noverlap)
    if nperseg_i < 2:
        raise ValueError(f"nperseg must be >= 2, got {nperseg_i}.")
    if not (0 <= noverlap_i < nperseg_i):
        raise ValueError(f"Require 0 <= noverlap < nperseg, got noverlap={noverlap_i}, nperseg={nperseg_i}.")
    hop = nperseg_i - noverlap_i

    if isinstance(inst_or_array, np.ndarray):
        if fs is None or float(fs) <= 0.0:
            raise ValueError("fs must be a positive float when inst_or_array is a numpy.ndarray.")
        eff_fs = float(fs)
        if forward_op is not None:
            proj = forward_op.apply_to_data(inst_or_array, as_tvb_target=False)
            data_3d = proj[np.newaxis, :, :] if proj.ndim == 2 else proj
        else:
            arr = np.asarray(inst_or_array, dtype=np.float64)
            if arr.ndim == 1:
                data_3d = arr[np.newaxis, np.newaxis, :]
            elif arr.ndim == 2:
                data_3d = arr[np.newaxis, :, :]
            elif arr.ndim == 3:
                data_3d = arr
            elif arr.ndim == 4:
                # TVB 4D (T, V, C, M) -> (1, V * C * M, T) matching _stft_tokens_block
                n_t = arr.shape[0]
                data_3d = np.transpose(arr, (1, 2, 3, 0)).reshape(1, -1, n_t)
            else:
                raise ValueError(f"Unsupported ndarray ndim={arr.ndim}; expected 1..4.")
        tmin_s = 0.0
    else:
        data, times_s, inferred_fs, _ch_names, is_epochs = _extract_mne_sensor_array(
            inst_or_array, forward_op=forward_op, picks=picks
        )
        eff_fs = float(fs) if fs is not None else float(inferred_fs)
        if eff_fs <= 0.0:
            raise ValueError(f"fs must be positive, got {eff_fs}.")
        data_3d = data if is_epochs else data[np.newaxis, :, :]
        tmin_s = float(times_s[0]) if times_s.size > 0 else 0.0

    data_3d = np.ascontiguousarray(data_3d, dtype=np.float64)
    batch, n_ch, n_t = data_3d.shape
    if n_t < nperseg_i:
        raise ValueError(
            f"Signal length ({n_t} samples) is shorter than nperseg ({nperseg_i})."
        )

    freqs_all = np.arange(nperseg_i // 2 + 1, dtype=np.float64) * (eff_fs / float(nperseg_i))
    f_lo = float(fmin)
    f_hi = float(fmax)
    if f_lo > f_hi:
        raise ValueError(f"Require fmin <= fmax, got fmin={f_lo}, fmax={f_hi}.")
    mask = (freqs_all >= f_lo - 1e-12) & (freqs_all <= f_hi + 1e-12)
    freqs_sel = freqs_all[mask]
    if freqs_sel.size == 0:
        raise ValueError(
            f"No STFT frequency bins fall within [{f_lo}, {f_hi}] Hz "
            f"(frequency resolution df = {eff_fs / nperseg_i:.3f} Hz)."
        )
    n_f = int(freqs_sel.size)

    # Exact match to TVB's _stft_tokens_block periodic Hann + one-sided PSD scaling
    win = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(nperseg_i, dtype=np.float64) / float(nperseg_i))
    scale = 1.0 / (eff_fs * float(np.sum(win * win)))
    mult = np.full(nperseg_i // 2 + 1, 2.0 * scale, dtype=np.float64)
    mult[0] = scale
    if nperseg_i % 2 == 0:
        mult[-1] = scale
    mult_sel = mult[mask]

    n_frames = (n_t - nperseg_i) // hop + 1
    frames = np.lib.stride_tricks.sliding_window_view(data_3d, nperseg_i, axis=-1)[..., ::hop, :]
    # frames shape: (batch, n_ch, n_frames, nperseg)
    spec = np.fft.rfft(frames * win[None, None, None, :], axis=-1)[..., mask]
    # spec shape: (batch, n_ch, n_frames, n_f)
    psd = (spec.real ** 2 + spec.imag ** 2) * mult_sel[None, None, None, :]
    if log_power:
        vals = np.log10(np.maximum(psd, float(log_eps)))
    else:
        vals = psd

    # Pack to (batch, n_frames, n_ch * n_f) matching TVB's (n_tok, ns * n_f_tok)
    tokens = np.ascontiguousarray(
        np.transpose(vals, (0, 2, 1, 3)).reshape(batch, n_frames, n_ch * n_f),
        dtype=np.float64,
    )

    if return_meta:
        frame_centers = np.arange(n_frames, dtype=np.float64) * hop + 0.5 * (nperseg_i - 1)
        frame_times_s = tmin_s + frame_centers / eff_fs
        return tokens, frame_times_s, freqs_sel
    return tokens


def envelope_target_from_mne(
    evoked_or_epochs: Any,
    forward_op: Optional[Any] = None,
    monitor_idx: int = 0,
    w_env: float = 1.0,
    w_phase: float = 0.5,
    weight: float = 1.0,
    burn_in_ms: float = 0.0,
    *,
    picks: Optional[Any] = None,
    eps: float = 1e-6,
    times_ms: Optional[np.ndarray] = None,
) -> Any:
    """Build a :class:`tvb.simulator.fit.TrajectoryTarget` with ``loss="envelope_phase"``.

    Converts an MNE :class:`mne.Evoked` or averaged :class:`mne.BaseEpochs`
    (optionally projected through ``forward_op``) into a TVB ``(T, 1, C, 1)``
    target configured for C++ differentiable Hilbert analytic envelope + phase
    matching inside :class:`tvb.simulator.fit.FitProblem`.

    .. note::
        When ``evoked_or_epochs`` is an :class:`mne.BaseEpochs` (or 3D
        ``(E, C, T)`` array), trials are averaged in the time domain *before*
        Hilbert envelope extraction, which preserves phase-locked **evoked**
        responses. To model non-phase-locked **induced** oscillatory power
        modulations (such as sensorimotor mu/beta ERD and post-stimulus ERS),
        extract the single-trial induced envelope first with
        :func:`band_envelope_from_mne` (or construct a band-limited carrier
        modulated by the induced envelope) and pass that as the target.

    Parameters
    ----------
    evoked_or_epochs : mne.Evoked, mne.BaseEpochs, mne.io.BaseRaw, or np.ndarray
        Empirical or synthetic target time series. ``Epochs`` are averaged in
        the time domain across trials to produce a single ``(T, 1, C, 1)``
        evoked waveform (see note above for induced ERD/ERS targets).
    forward_op : ForwardOperator, optional
        If provided, projects data into the exact observation space of
        ``forward_op.to_tvb_monitor(...)``.
    monitor_idx : int
        Index of the corresponding TVB monitor inside :class:`FitProblem`.
    w_env : float
        Weight on the analytic Hilbert envelope discrepancy term.
    w_phase : float
        Weight on the instantaneous analytic phase discrepancy term.
    weight : float
        Overall scalar weight on this target inside :class:`FitProblem`.
    burn_in_ms : float
        Leading burn-in duration in milliseconds to trim from the target so its
        sample count aligns with ``FitProblem(..., burn_in=burn_in_ms)``.
    picks : str, list, array, or None
        Channel picks when ``forward_op`` is ``None`` and input is an MNE object.
    eps : float
        Numerical stability epsilon passed to C++ ``loss_envelope_phase_vjp``.
    times_ms : np.ndarray, optional
        Time stamps in milliseconds when ``evoked_or_epochs`` is a NumPy array
        and ``burn_in_ms > 0``.

    Returns
    -------
    tvb.simulator.fit.TrajectoryTarget
        Configured ``TrajectoryTarget(..., loss="envelope_phase")``.
    """
    from tvb.simulator.fit import TrajectoryTarget

    burn_ms = float(burn_in_ms)
    if burn_ms < 0.0 or not np.isfinite(burn_ms):
        raise ValueError(f"burn_in_ms must be finite and >= 0, got {burn_in_ms!r}.")

    period_ms: Optional[float] = None
    if isinstance(evoked_or_epochs, np.ndarray):
        if forward_op is not None:
            arr_proj = forward_op.apply_to_data(evoked_or_epochs, as_tvb_target=False)
            if arr_proj.ndim == 3:
                arr_2d = np.mean(arr_proj, axis=0)
            else:
                arr_2d = arr_proj
            target_4d = np.ascontiguousarray(arr_2d.T[:, np.newaxis, :, np.newaxis], dtype=np.float64)
        else:
            arr = np.asarray(evoked_or_epochs, dtype=np.float64)
            if arr.ndim == 4:
                target_4d = np.ascontiguousarray(arr, dtype=np.float64)
            elif arr.ndim == 3:
                arr_2d = np.mean(arr, axis=0)
                target_4d = np.ascontiguousarray(arr_2d.T[:, np.newaxis, :, np.newaxis], dtype=np.float64)
            elif arr.ndim == 2:
                target_4d = np.ascontiguousarray(arr.T[:, np.newaxis, :, np.newaxis], dtype=np.float64)
            elif arr.ndim == 1:
                target_4d = np.ascontiguousarray(arr[:, np.newaxis, np.newaxis, np.newaxis], dtype=np.float64)
            else:
                raise ValueError(f"Unsupported ndarray shape {arr.shape} for envelope_target_from_mne.")
        t_ms = np.asarray(times_ms, dtype=np.float64) if times_ms is not None else None
    else:
        data, times_s, sfreq_mne, _ch_names, is_epochs = _extract_mne_sensor_array(
            evoked_or_epochs, forward_op=forward_op, picks=picks
        )
        if is_epochs:
            data = np.mean(data, axis=0)
        target_4d = np.ascontiguousarray(data.T[:, np.newaxis, :, np.newaxis], dtype=np.float64)
        t_ms = times_s * 1e3
        if sfreq_mne > 0.0:
            period_ms = 1e3 / float(sfreq_mne)

    if burn_ms > 0.0:
        if t_ms is None:
            raise ValueError("times_ms must be provided when burn_in_ms > 0 with an ndarray input.")
        if t_ms.shape[0] != target_4d.shape[0]:
            raise ValueError(
                f"times_ms length ({t_ms.shape[0]}) does not match target length ({target_4d.shape[0]})."
            )
        if period_ms is None:
            if t_ms.shape[0] < 2:
                raise ValueError(
                    "times_ms must contain at least 2 samples to infer monitor period when burn_in_ms > 0."
                )
            diffs = np.diff(t_ms)
            period_ms = float(np.median(diffs))
            if not np.isfinite(period_ms) or period_ms <= 0.0:
                raise ValueError(f"times_ms must be strictly increasing, got median step {period_ms!r} ms.")
        # Match FitProblem's exact monitor-period burn-in rule:
        # sample e (0-indexed) closes at (e + 1) * period_ms and is kept iff close_step > burn_in_steps,
        # dropping exactly floor(burn_in_ms / period_ms) leading monitor samples.
        n_drop = int(np.floor((burn_ms + 1e-9) / period_ms))
        if n_drop >= target_4d.shape[0]:
            raise ValueError(
                f"burn_in_ms={burn_ms} removes all {target_4d.shape[0]} samples "
                f"(duration={float(target_4d.shape[0] * period_ms):.2f} ms)."
            )
        if n_drop > 0:
            target_4d = np.ascontiguousarray(target_4d[n_drop:], dtype=np.float64)

    return TrajectoryTarget(
        target_data=target_4d,
        monitor_idx=int(monitor_idx),
        loss="envelope_phase",
        weight=float(weight),
        w_env=float(w_env),
        w_phase=float(w_phase),
        eps=float(eps),
    )


__all__ = [
    "TFRResult",
    "band_envelope_from_mne",
    "envelope_target_from_mne",
    "stft_tokens_from_mne",
    "tfr_from_mne",
]

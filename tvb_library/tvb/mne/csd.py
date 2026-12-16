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

"""MNE-Python Cross-Spectral Density (CSD) and PSD conversion bridge for TVB.

All MNE-Python imports are performed lazily inside function bodies so that
importing :mod:`tvb.mne.csd` never requires ``mne`` to be installed.
"""

from __future__ import annotations

from typing import Any, List, Optional, Sequence, Tuple, Union

import numpy as np

from tvb.mne.connectome import _require_mne


def _enforce_hermitian(csd: np.ndarray) -> np.ndarray:
    """Symmetrize trailing ``(C, C)`` matrices to exact Hermitian ``complex128``."""
    arr = np.ascontiguousarray(csd, dtype=np.complex128)
    return 0.5 * (arr + np.conj(np.swapaxes(arr, -1, -2)))


def _extract_csd_tensor(csd_obj: Any, ch_order: Optional[Sequence[str]] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Unpack an MNE ``CrossSpectralDensity`` into ``(freqs_hz, (F, C, C))``."""
    freqs = np.ascontiguousarray(csd_obj.frequencies, dtype=np.float64)
    if freqs.size == 0:
        raise ValueError("MNE CrossSpectralDensity contains no frequencies in [fmin, fmax].")
    mats = np.stack(
        [np.asarray(csd_obj.get_data(frequency=float(f)), dtype=np.complex128) for f in freqs],
        axis=0,
    )
    if ch_order is not None:
        cur_names = list(csd_obj.ch_names)
        if cur_names != list(ch_order):
            idx = [cur_names.index(c) for c in ch_order]
            mats = mats[:, idx, :][:, :, idx]
    return freqs, _enforce_hermitian(mats)


def _raw_to_epochs(
    raw: Any,
    *,
    epoch_duration: Optional[float] = None,
    epoch_overlap: float = 0.0,
    verbose: Any = False,
) -> Any:
    """Segment an ``mne.io.BaseRaw`` into fixed-length epochs for CSD estimation."""
    mne = _require_mne()
    total_dur = float(raw.n_times) / float(raw.info["sfreq"])
    if epoch_duration is None:
        dur = 2.0 if total_dur >= 2.0 else max(total_dur - (1.0 / float(raw.info["sfreq"])), 0.1)
    else:
        dur = float(epoch_duration)
    if dur <= 0.0:
        raise ValueError(f"epoch_duration must be positive, got {dur}")
    if dur > total_dur:
        dur = total_dur
    return mne.make_fixed_length_epochs(
        raw,
        duration=dur,
        overlap=float(epoch_overlap),
        preload=True,
        proj=False,
        verbose=verbose,
    )


def csd_from_mne(
    raw_or_epochs: Any,
    fmin: float = 1.0,
    fmax: float = 45.0,
    method: str = "multitaper",
    forward_op: Optional[Any] = None,
    picks: Optional[Any] = None,
    bandwidth: Optional[float] = None,
    n_fft: Optional[int] = None,
    adaptive: bool = False,
    low_bias: bool = True,
    *,
    epoch_duration: Optional[float] = None,
    epoch_overlap: float = 0.0,
    tmin: Optional[float] = None,
    tmax: Optional[float] = None,
    n_jobs: Optional[int] = None,
    verbose: Any = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute empirical complex Hermitian CSD ``(freqs_hz, csd_matrix)`` from MNE data.

    When ``forward_op`` (:class:`~tvb.mne.forward.ForwardOperator`) is provided,
    automatically picks ``forward_op.ch_names`` in exact order and projects the
    sensor CSD through the fused SSP, montage/referencing, and covariance
    whitening operator :math:`O = W_{\\mathrm{cov}} M_{\\mathrm{montage}} P_{\\mathrm{ssp}}`:

    .. math::

        S_{\\mathrm{eff}}(\\omega) = O \\, S_{\\mathrm{raw}}(\\omega) \\, O^\\top

    so the resulting ``(F, C_out, C_out)`` CSD lives in the exact same
    observation space as :attr:`ForwardOperator.gain`.

    Parameters
    ----------
    raw_or_epochs : mne.io.BaseRaw or mne.BaseEpochs
        Empirical or synthetic MNE recording. ``Raw`` instances are segmented
        into fixed-length epochs via ``mne.make_fixed_length_epochs``.
    fmin, fmax : float
        Lower and upper frequency bounds in Hz.
    method : {"multitaper", "fourier"}
        MNE CSD estimator (:func:`mne.time_frequency.csd_multitaper` or
        :func:`mne.time_frequency.csd_fourier`).
    forward_op : ForwardOperator, optional
        TVB-MNE forward operator defining channel order, SSP, montage, and whitener.
    picks : str, list, array, or None
        Channel picks used when ``forward_op`` is ``None``.
    bandwidth : float, optional
        Multitaper bandwidth in Hz (only used for ``method="multitaper"``).
    n_fft : int, optional
        FFT length passed to MNE.
    adaptive : bool
        Use adaptive multitaper weights (``method="multitaper"``).
    low_bias : bool
        Keep only tapers with high spectral concentration (``method="multitaper"``).
    epoch_duration : float, optional
        Window length in seconds when converting ``Raw`` to ``Epochs`` (default ``2.0`` s).
    epoch_overlap : float
        Overlap in seconds between adjacent epochs when converting ``Raw``.
    tmin, tmax : float, optional
        Time window within each epoch.
    n_jobs : int, optional
        Number of parallel jobs passed to MNE.
    verbose : bool, str, or int
        MNE verbosity level.

    Returns
    -------
    freqs_hz : np.ndarray, shape ``(F,)``
        Frequencies in Hz.
    csd_matrix : np.ndarray, shape ``(F, C, C)``
        Complex Hermitian cross-spectral density tensor (``complex128``).
    """
    mne = _require_mne()
    from mne.time_frequency import csd_fourier, csd_multitaper

    method_low = str(method).lower()
    if method_low not in ("multitaper", "fourier"):
        raise ValueError(
            f"Unsupported method {method!r}; expected 'multitaper' or 'fourier'."
        )

    if isinstance(raw_or_epochs, mne.io.BaseRaw):
        epochs = _raw_to_epochs(
            raw_or_epochs,
            epoch_duration=epoch_duration,
            epoch_overlap=epoch_overlap,
            verbose=verbose,
        )
    elif isinstance(raw_or_epochs, mne.BaseEpochs):
        epochs = raw_or_epochs
    else:
        raise TypeError(
            "raw_or_epochs must be an mne.io.BaseRaw or mne.BaseEpochs instance, "
            f"got {type(raw_or_epochs).__name__}."
        )

    ch_order: Optional[List[str]] = None
    eff_picks: Any = picks
    projs_arg: Any = None
    if forward_op is not None:
        ch_order = list(forward_op.ch_names)
        pick_idx = mne.pick_channels(epochs.ch_names, include=ch_order, ordered=True)
        if len(pick_idx) != len(ch_order):
            missing = sorted(set(ch_order) - set(epochs.ch_names))
            raise ValueError(
                f"MNE data is missing channels required by forward_op: {missing}"
            )
        eff_picks = pick_idx
        projs_arg = []

    if method_low == "multitaper":
        csd_obj = csd_multitaper(
            epochs,
            fmin=float(fmin),
            fmax=float(fmax),
            tmin=tmin,
            tmax=tmax,
            picks=eff_picks,
            n_fft=n_fft,
            bandwidth=bandwidth,
            adaptive=bool(adaptive),
            low_bias=bool(low_bias),
            projs=projs_arg,
            n_jobs=n_jobs,
            verbose=verbose,
        )
    else:
        csd_obj = csd_fourier(
            epochs,
            fmin=float(fmin),
            fmax=float(fmax),
            tmin=tmin,
            tmax=tmax,
            picks=eff_picks,
            n_fft=n_fft,
            projs=projs_arg,
            n_jobs=n_jobs,
            verbose=verbose,
        )

    freqs, csd_raw = _extract_csd_tensor(csd_obj, ch_order=ch_order)

    if forward_op is not None:
        op = forward_op._effective_sensor_operator()
        if op is not None:
            csd_eff = np.einsum("ai,fij,bj->fab", op, csd_raw, op)
            return freqs, _enforce_hermitian(csd_eff)

    return freqs, csd_raw


def spectrum_from_mne(
    inst: Any,
    fmin: float = 1.0,
    fmax: float = 45.0,
    method: str = "welch",
    forward_op: Optional[Any] = None,
    picks: Optional[Any] = None,
    *,
    tmin: Optional[float] = None,
    tmax: Optional[float] = None,
    n_fft: Optional[int] = None,
    bandwidth: Optional[float] = None,
    verbose: Any = False,
    **method_kw: Any,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute auto-PSD ``(freqs_hz, psd)`` of shape ``(F, C)`` matched to ``forward_op``.

    When ``forward_op`` defines a non-trivial SSP projector, montage/bipolar
    differencing matrix, or covariance whitener, the sensor data is first
    projected through ``forward_op.apply_to_data`` before PSD estimation so
    cross-channel referencing and whitening are accounted for exactly.

    Parameters
    ----------
    inst : mne.io.BaseRaw or mne.BaseEpochs
        Empirical or synthetic MNE recording.
    fmin, fmax : float
        Lower and upper frequency bounds in Hz.
    method : {"welch", "multitaper"}
        PSD estimation method forwarded to ``inst.compute_psd``.
    forward_op : ForwardOperator, optional
        Optional forward operator whose observation space should be matched.
    picks : str, list, array, or None
        Channel picks used when ``forward_op`` is ``None``.
    tmin, tmax : float, optional
        Time crop passed to ``compute_psd``.
    n_fft : int, optional
        FFT length (passed to ``compute_psd`` for ``method="welch"``).
    bandwidth : float, optional
        Bandwidth in Hz (passed to ``compute_psd`` for ``method="multitaper"``).
    verbose : bool, str, or int
        MNE verbosity level.
    **method_kw : Any
        Additional keyword arguments forwarded to ``compute_psd``.

    Returns
    -------
    freqs_hz : np.ndarray, shape ``(F,)``
        Frequencies in Hz.
    psd : np.ndarray, shape ``(F, C)``
        Real non-negative auto-PSD array (averaged across epochs for ``Epochs``).
    """
    mne = _require_mne()
    if not isinstance(inst, (mne.io.BaseRaw, mne.BaseEpochs)):
        raise TypeError(
            "inst must be an mne.io.BaseRaw or mne.BaseEpochs instance, "
            f"got {type(inst).__name__}."
        )

    kw = dict(method_kw)
    if n_fft is not None and str(method).lower() == "welch":
        kw.setdefault("n_fft", int(n_fft))
    if bandwidth is not None and str(method).lower() == "multitaper":
        kw.setdefault("bandwidth", float(bandwidth))

    target_inst = inst
    eff_picks: Any = picks
    eff_tmin = tmin
    eff_tmax = tmax
    reorder: Optional[List[int]] = None

    if forward_op is not None:
        op = forward_op._effective_sensor_operator()
        sfreq = float(inst.info["sfreq"])
        if op is not None:
            inst_for_apply = inst
            if tmin is not None or tmax is not None:
                inst_for_apply = inst.copy().crop(tmin=tmin, tmax=tmax)
            Y = forward_op.apply_to_data(inst_for_apply, as_tvb_target=False)
            tmp_info = mne.create_info(
                ch_names=list(forward_op.out_ch_names),
                sfreq=sfreq,
                ch_types="misc",
            )
            if isinstance(inst_for_apply, mne.BaseEpochs):
                target_inst = mne.EpochsArray(
                    Y, tmp_info, tmin=float(inst_for_apply.tmin), verbose=verbose
                )
            else:
                target_inst = mne.io.RawArray(Y, tmp_info, verbose=verbose)
            eff_picks = "all"
            eff_tmin = None
            eff_tmax = None
        else:
            pick_idx = mne.pick_channels(
                inst.ch_names, include=forward_op.ch_names, ordered=True
            )
            if len(pick_idx) != len(forward_op.ch_names):
                missing = sorted(set(forward_op.ch_names) - set(inst.ch_names))
                raise ValueError(
                    f"MNE data is missing channels required by forward_op: {missing}"
                )
            eff_picks = pick_idx

    spec = target_inst.compute_psd(
        method=method,
        fmin=float(fmin),
        fmax=float(fmax),
        tmin=eff_tmin,
        tmax=eff_tmax,
        picks=eff_picks,
        verbose=verbose,
        **kw,
    )
    freqs = np.ascontiguousarray(spec.freqs, dtype=np.float64)
    data = np.asarray(spec.get_data(picks="all"), dtype=np.float64)
    if data.ndim == 3:
        # EpochsSpectrum: (n_epochs, n_channels, n_freqs) -> average over epochs
        data = data.mean(axis=0)
    if data.ndim != 2:
        raise ValueError(f"Unexpected Spectrum data shape {data.shape}")

    if forward_op is not None and forward_op._effective_sensor_operator() is None:
        spec_ch = list(spec.ch_names)
        expected = list(forward_op.ch_names)
        if spec_ch != expected:
            reorder = [spec_ch.index(c) for c in expected]
            data = data[reorder, :]

    # Transpose (C, F) -> (F, C)
    return freqs, np.ascontiguousarray(data.T, dtype=np.float64)


def tvb_csd_to_mne(
    freqs_hz: np.ndarray,
    csd_matrix: np.ndarray,
    info_or_ch_names: Union[Any, Sequence[str]],
    n_fft: Optional[int] = None,
    *,
    tmin: Optional[float] = None,
    tmax: Optional[float] = None,
    projs: Optional[List[Any]] = None,
) -> Any:
    """Wrap a TVB predicted ``(F, C, C)`` complex CSD into ``mne.time_frequency.CrossSpectralDensity``.

    Parameters
    ----------
    freqs_hz : np.ndarray, shape ``(F,)``
        Frequencies in Hz.
    csd_matrix : np.ndarray, shape ``(F, C, C)``
        Complex Hermitian cross-spectral density tensor.
    info_or_ch_names : mne.Info, ForwardOperator, or sequence of str
        Channel names (or an ``mne.Info`` / :class:`ForwardOperator` carrying them).
    n_fft : int, optional
        FFT length stored on the returned ``CrossSpectralDensity``. Inferred
        automatically from ``info["sfreq"]`` and frequency spacing when omitted.
    tmin, tmax : float, optional
        Optional time bounds metadata.
    projs : list, optional
        Optional SSP projectors metadata.

    Returns
    -------
    mne.time_frequency.CrossSpectralDensity
    """
    mne = _require_mne()
    from mne.time_frequency import CrossSpectralDensity

    freqs = np.ascontiguousarray(freqs_hz, dtype=np.float64).ravel()
    mat = _enforce_hermitian(csd_matrix)
    if mat.ndim != 3 or mat.shape[1] != mat.shape[2]:
        raise ValueError(f"csd_matrix must have shape (F, C, C), got {mat.shape}")
    F, C, _ = mat.shape
    if freqs.size != F:
        raise ValueError(
            f"freqs_hz length ({freqs.size}) does not match csd_matrix axis 0 ({F})."
        )

    sfreq: Optional[float] = None
    if isinstance(info_or_ch_names, mne.Info):
        ch_names = list(info_or_ch_names["ch_names"])
        sfreq = float(info_or_ch_names["sfreq"])
    elif hasattr(info_or_ch_names, "out_ch_names"):
        ch_names = list(info_or_ch_names.out_ch_names)
        if getattr(info_or_ch_names, "info", None) is not None:
            sfreq = float(info_or_ch_names.info["sfreq"])
    else:
        ch_names = [str(c) for c in info_or_ch_names]

    if len(ch_names) != C:
        raise ValueError(
            f"Channel count ({len(ch_names)}) does not match csd_matrix dimension ({C})."
        )

    if n_fft is None:
        if sfreq is not None and F >= 2:
            diffs = np.diff(freqs)
            pos_diffs = diffs[diffs > 0.0]
            if pos_diffs.size > 0:
                n_fft = max(2, int(round(sfreq / float(np.median(pos_diffs)))))
            else:
                n_fft = max(2 * F, 256)
        else:
            n_fft = max(2 * F, 256)

    iu0, iu1 = np.triu_indices(C)
    # MNE stores packed upper triangle with shape (n_pairs, n_freqs)
    packed = np.ascontiguousarray(mat[:, iu0, iu1].T, dtype=np.complex128)
    return CrossSpectralDensity(
        data=packed,
        ch_names=ch_names,
        frequencies=freqs,
        n_fft=int(n_fft),
        tmin=tmin,
        tmax=tmax,
        projs=projs,
    )

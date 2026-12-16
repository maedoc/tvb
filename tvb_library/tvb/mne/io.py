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
Bidirectional converters between MNE-Python data containers and TVB TimeSeries.

Handles SI <-> TVB unit conversions (``s`` <-> ``ms``, ``m`` <-> ``mm``),
coordinate frame transforms (head -> FreeSurfer Surface RAS via ``trans``),
bad-channel propagation via ``sensors.usable``, MEG coil orientations, and
surface / volume / mixed ``SourceEstimate`` objects.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from tvb.datatypes.sensors import (
    Sensors,
    SensorsEEG,
    SensorsInternal,
    SensorsMEG,
)
from tvb.datatypes.time_series import (
    TimeSeries,
    TimeSeriesEEG,
    TimeSeriesMEG,
    TimeSeriesRegion,
    TimeSeriesSEEG,
    TimeSeriesSurface,
)
from tvb.mne.connectome import _normalize_label_name, _require_mne


_EEG_TYPES = frozenset({"eeg"})
_MEG_TYPES = frozenset({"mag", "grad", "meg"})
_SEEG_TYPES = frozenset({"seeg", "ecog", "dbs"})


def _resolve_head_to_mri_trans(trans: Any):
    """Resolve ``trans`` to an MNE ``Transform`` mapping HEAD -> MRI (in meters)."""
    if trans is None:
        return None
    mne = _require_mne()
    from mne.io.constants import FIFF

    if isinstance(trans, (str, os.PathLike)):
        trans = mne.read_trans(trans)

    if isinstance(trans, mne.Transform):
        if trans["from"] == FIFF.FIFFV_COORD_HEAD and trans["to"] == FIFF.FIFFV_COORD_MRI:
            return trans
        if trans["from"] == FIFF.FIFFV_COORD_MRI and trans["to"] == FIFF.FIFFV_COORD_HEAD:
            return mne.transforms.invert_transform(trans)
        raise ValueError(
            f"Unsupported transform frames from={trans['from']} to={trans['to']}; "
            "expected HEAD <-> MRI."
        )

    arr = np.asarray(trans, dtype=np.float64)
    if arr.shape != (4, 4):
        raise ValueError(f"Expected 4x4 transform matrix or mne.Transform, got shape {arr.shape}.")
    return mne.Transform("head", "mri", arr)


def _resolve_picks_and_modality(
    info: Any, picks: Any
) -> Tuple[np.ndarray, str]:
    """Resolve channel indices (preserving bads for ``sensors.usable``) and TVB modality."""
    mne = _require_mne()

    if picks is None:
        all_types = info.get_channel_types()
        present = set()
        for t in all_types:
            if t in _EEG_TYPES:
                present.add("EEG")
            elif t in _MEG_TYPES:
                present.add("MEG")
            elif t in _SEEG_TYPES:
                present.add("SEEG")
        if len(present) == 0:
            raise ValueError(
                f"No EEG, MEG, or sEEG channels found in info (channel types: {sorted(set(all_types))})."
            )
        if len(present) > 1:
            raise ValueError(
                f"Multiple modalities found in info ({sorted(present)}); "
                "specify `picks` explicitly (e.g., picks='eeg', picks='meg', or picks='seeg')."
            )
        modality = next(iter(present))
        if modality == "EEG":
            pick_idx = mne.pick_types(info, eeg=True, meg=False, seeg=False, exclude=())
        elif modality == "MEG":
            pick_idx = mne.pick_types(info, meg=True, eeg=False, seeg=False, exclude=())
        else:
            pick_idx = mne.pick_types(
                info, seeg=True, ecog=True, dbs=True, meg=False, eeg=False, exclude=()
            )
        return np.asarray(pick_idx, dtype=np.intp), modality

    from mne._fiff.pick import _picks_to_idx

    pick_idx = np.asarray(
        _picks_to_idx(info, picks, none="data", exclude=(), allow_empty=False),
        dtype=np.intp,
    )
    picked_types = set(info.get_channel_types(picks=pick_idx))
    if picked_types.issubset(_EEG_TYPES):
        modality = "EEG"
    elif picked_types.issubset(_MEG_TYPES):
        modality = "MEG"
    elif picked_types.issubset(_SEEG_TYPES):
        modality = "SEEG"
    else:
        modality = "MISC"
    return pick_idx, modality


def sensors_from_mne_info(
    info: Any,
    picks: Any = None,
    *,
    modality: Optional[str] = None,
    trans: Any = None,
) -> Sensors:
    """Construct a configured TVB :class:`~tvb.datatypes.sensors.Sensors` from ``mne.Info``.

    Sensor locations are converted from meters to millimeters. Channels stored
    in the MEG device frame (``FIFFV_COORD_DEVICE``) are first transformed into
    the head frame via ``info['dev_head_t']`` when present. When ``trans`` is
    supplied, channels in the MNE head coordinate frame are transformed into
    FreeSurfer Surface RAS (MRI) coordinates (and MEG coil orientations
    ``loc[9:12]`` are rotated accordingly). Bad channels in ``info['bads']`` are
    recorded as ``False`` in ``sensors.usable``.
    """
    mne = _require_mne()
    from mne.io.constants import FIFF

    pick_idx, inferred_mod = _resolve_picks_and_modality(info, picks)

    mod = modality or inferred_mod
    head_to_mri = _resolve_head_to_mri_trans(trans)
    dev_head_t = info.get("dev_head_t")

    ch_names = [str(info["ch_names"][i]) for i in pick_idx]
    bads = set(info.get("bads", ()))
    usable = np.array([name not in bads for name in ch_names], dtype=bool)

    n_ch = len(pick_idx)
    locations_mm = np.zeros((n_ch, 3), dtype=np.float64)
    orientations = np.zeros((n_ch, 3), dtype=np.float64)

    for out_i, ch_i in enumerate(pick_idx):
        ch = info["chs"][int(ch_i)]
        loc = np.asarray(ch["loc"], dtype=np.float64)
        pos_m = loc[:3].copy()
        ori = loc[9:12].copy()
        coord_frame = ch.get("coord_frame", FIFF.FIFFV_COORD_HEAD)

        if coord_frame == FIFF.FIFFV_COORD_DEVICE and dev_head_t is not None:
            if np.all(np.isfinite(pos_m)):
                pos_m = mne.transforms.apply_trans(dev_head_t, pos_m, move=True)
            if np.all(np.isfinite(ori)) and np.linalg.norm(ori) > 0.0:
                ori = mne.transforms.apply_trans(dev_head_t, ori, move=False)
            coord_frame = FIFF.FIFFV_COORD_HEAD

        if head_to_mri is not None and coord_frame == FIFF.FIFFV_COORD_HEAD:
            if np.all(np.isfinite(pos_m)):
                pos_m = mne.transforms.apply_trans(head_to_mri, pos_m, move=True)
            if np.all(np.isfinite(ori)) and np.linalg.norm(ori) > 0.0:
                ori = mne.transforms.apply_trans(head_to_mri, ori, move=False)

        if np.all(np.isfinite(pos_m)):
            locations_mm[out_i] = pos_m * 1e3
        else:
            locations_mm[out_i] = np.nan

        norm_o = float(np.linalg.norm(ori)) if np.all(np.isfinite(ori)) else 0.0
        if norm_o > 0.0:
            orientations[out_i] = ori / norm_o
        else:
            orientations[out_i] = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    labels_arr = np.asarray(ch_names, dtype="U128")
    if mod == "EEG":
        sensors_obj: Sensors = SensorsEEG(
            labels=labels_arr,
            locations=locations_mm,
            usable=usable,
        )
    elif mod == "MEG":
        sensors_obj = SensorsMEG(
            labels=labels_arr,
            locations=locations_mm,
            orientations=orientations,
            usable=usable,
        )
    elif mod == "SEEG":
        sensors_obj = SensorsInternal(
            labels=labels_arr,
            locations=locations_mm,
            usable=usable,
        )
    else:
        sensors_obj = Sensors(
            sensors_type=mod,
            labels=labels_arr,
            locations=locations_mm,
            usable=usable,
        )
    sensors_obj.configure()
    return sensors_obj


def _make_sensor_timeseries(
    modality: str,
    data_4d: np.ndarray,
    time_ms: np.ndarray,
    start_time_ms: float,
    sample_period_ms: float,
    sensors_obj: Sensors,
    title: str,
) -> TimeSeries:
    """Instantiate the modality-matched TVB ``TimeSeries*`` datatype."""
    ch_names = [str(lbl) for lbl in sensors_obj.labels]
    if modality == "EEG":
        ts: TimeSeries = TimeSeriesEEG(
            data=data_4d,
            time=time_ms,
            start_time=float(start_time_ms),
            sample_period=float(sample_period_ms),
            sample_period_unit="ms",
            sensors=sensors_obj,
            title=title,
        )
    elif modality == "MEG":
        ts = TimeSeriesMEG(
            data=data_4d,
            time=time_ms,
            start_time=float(start_time_ms),
            sample_period=float(sample_period_ms),
            sample_period_unit="ms",
            sensors=sensors_obj,
            title=title,
        )
    elif modality == "SEEG":
        ts = TimeSeriesSEEG(
            data=data_4d,
            time=time_ms,
            start_time=float(start_time_ms),
            sample_period=float(sample_period_ms),
            sample_period_unit="ms",
            sensors=sensors_obj,
            title=title,
        )
    else:
        ts = TimeSeries(
            data=data_4d,
            time=time_ms,
            start_time=float(start_time_ms),
            sample_period=float(sample_period_ms),
            sample_period_unit="ms",
            title=title,
        )
    ts.labels_dimensions = {
        ts.labels_ordering[1]: ["signal"],
        ts.labels_ordering[2]: ch_names,
    }
    ts.configure()
    return ts


def raw_to_tvb(
    raw: Any,
    picks: Any = None,
    tmin: Optional[float] = None,
    tmax: Optional[float] = None,
    scale: float = 1.0,
    trans: Any = None,
) -> TimeSeries:
    """Convert an MNE :class:`mne.io.BaseRaw` into a TVB sensor ``TimeSeries``.

    Converts sample period and timestamps from seconds to milliseconds and
    sensor coordinates from meters to millimeters (applying ``trans`` to move
    head-frame coordinates into FreeSurfer Surface RAS when provided).
    """
    _require_mne()
    pick_idx, modality = _resolve_picks_and_modality(raw.info, picks)

    start = 0 if tmin is None else int(raw.time_as_index(float(tmin))[0])
    if tmax is None:
        stop = None
    else:
        stop = int(raw.time_as_index(float(tmax))[0]) + 1
        if stop <= start:
            raise ValueError(
                f"Invalid time window in raw_to_tvb: tmin={tmin} (start={start}) "
                f"must precede tmax={tmax} (stop={stop})."
            )

    data, times = raw.get_data(
        picks=pick_idx, start=start, stop=stop, return_times=True
    )
    data = np.asarray(data, dtype=np.float64) * float(scale)
    data_4d = np.ascontiguousarray(data.T[:, np.newaxis, :, np.newaxis], dtype=np.float64)

    sfreq = float(raw.info["sfreq"])
    sample_period_ms = 1e3 / sfreq
    time_ms = np.asarray(times, dtype=np.float64) * 1e3
    start_time_ms = float(time_ms[0]) if time_ms.size > 0 else 0.0

    sensors_obj = sensors_from_mne_info(
        raw.info, picks=pick_idx, modality=modality, trans=trans
    )
    return _make_sensor_timeseries(
        modality=modality,
        data_4d=data_4d,
        time_ms=time_ms,
        start_time_ms=start_time_ms,
        sample_period_ms=sample_period_ms,
        sensors_obj=sensors_obj,
        title=f"MNE Raw ({modality})",
    )


def evoked_to_tvb(
    evoked: Any,
    picks: Any = None,
    scale: float = 1.0,
    trans: Any = None,
) -> TimeSeries:
    """Convert an MNE :class:`mne.Evoked` into a TVB sensor ``TimeSeries``.

    Preserves ``evoked.tmin * 1e3`` as ``start_time`` in milliseconds.
    """
    _require_mne()
    pick_idx, modality = _resolve_picks_and_modality(evoked.info, picks)

    data = np.asarray(evoked.data[pick_idx], dtype=np.float64) * float(scale)
    data_4d = np.ascontiguousarray(data.T[:, np.newaxis, :, np.newaxis], dtype=np.float64)

    sfreq = float(evoked.info["sfreq"])
    sample_period_ms = 1e3 / sfreq
    time_ms = np.asarray(evoked.times, dtype=np.float64) * 1e3
    start_time_ms = float(evoked.tmin) * 1e3

    sensors_obj = sensors_from_mne_info(
        evoked.info, picks=pick_idx, modality=modality, trans=trans
    )
    comment = getattr(evoked, "comment", "") or modality
    return _make_sensor_timeseries(
        modality=modality,
        data_4d=data_4d,
        time_ms=time_ms,
        start_time_ms=start_time_ms,
        sample_period_ms=sample_period_ms,
        sensors_obj=sensors_obj,
        title=f"MNE Evoked ({comment})",
    )


def epochs_to_tvb(
    epochs: Any,
    picks: Any = None,
    average: bool = False,
    scale: float = 1.0,
    trans: Any = None,
) -> Union[TimeSeries, Tuple[TimeSeries, np.ndarray]]:
    """Convert an MNE :class:`mne.Epochs` object into a TVB sensor ``TimeSeries``.

    Parameters
    ----------
    epochs : mne.Epochs
        Epoched MNE data.
    picks : str, list, slice, or None
        Channel selection (defaults to the single electrophysiology modality).
    average : bool
        If ``True``, averages epochs via ``epochs.average()`` and delegates to
        :func:`evoked_to_tvb`, returning a single ``TimeSeries``.
        If ``False`` (default), returns ``(ts, events)`` where individual trials
        are stored along the 4th ``Mode`` axis of ``ts.data`` with shape
        ``(n_times, 1, n_channels, n_epochs)``.
    scale : float
        Multiplicative scaling factor applied to data values.
    trans : mne.Transform, path, or None
        Optional head <-> MRI transform to place sensor coordinates in Surface RAS ``mm``.
    """
    _require_mne()
    pick_idx, modality = _resolve_picks_and_modality(epochs.info, picks)

    if average:
        evoked = epochs.average(picks=pick_idx)
        return evoked_to_tvb(evoked, picks=np.arange(len(pick_idx)), scale=scale, trans=trans)

    ep_data = np.asarray(epochs.get_data(picks=pick_idx), dtype=np.float64) * float(scale)
    # (n_epochs, n_ch, n_t) -> (n_t, 1, n_ch, n_epochs)
    data_4d = np.ascontiguousarray(
        np.transpose(ep_data, (2, 1, 0))[:, np.newaxis, :, :], dtype=np.float64
    )

    sfreq = float(epochs.info["sfreq"])
    sample_period_ms = 1e3 / sfreq
    time_ms = np.asarray(epochs.times, dtype=np.float64) * 1e3
    start_time_ms = float(epochs.tmin) * 1e3

    sensors_obj = sensors_from_mne_info(
        epochs.info, picks=pick_idx, modality=modality, trans=trans
    )
    ts = _make_sensor_timeseries(
        modality=modality,
        data_4d=data_4d,
        time_ms=time_ms,
        start_time_ms=start_time_ms,
        sample_period_ms=sample_period_ms,
        sensors_obj=sensors_obj,
        title=f"MNE Epochs ({modality})",
    )
    return ts, np.asarray(epochs.events).copy()


def _extract_tvb_signal(
    ts_or_tuple: Any,
    *,
    voi: int = 0,
    mode: int = 0,
    scale: float = 1.0,
    time_unit: str = "ms",
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[float], Optional[float], Optional[Sensors], Optional[List[str]], Optional[str]]:
    """Normalize a TVB ``TimeSeries`` or ``(times, data)`` tuple to ``(n_space, n_t)``."""
    sensors_obj: Optional[Sensors] = None
    inferred_names: Optional[List[str]] = None
    inferred_ch_type: Optional[str] = None
    sfreq: Optional[float] = None
    tmin_s: Optional[float] = None

    if isinstance(ts_or_tuple, TimeSeries):
        ts = ts_or_tuple
        arr = np.asarray(ts.data, dtype=np.float64)
        times = None if ts.time is None else np.asarray(ts.time, dtype=np.float64)
        unit = str(ts.sample_period_unit or time_unit).lower()
        unit_scale = 1e-3 if unit in ("ms", "msec") else (1e-6 if unit in ("us", "usec") else 1.0)
        sfreq = float(ts.sample_rate)
        if ts.start_time is not None:
            tmin_s = float(ts.start_time) * unit_scale
        elif times is not None and times.size > 0:
            tmin_s = float(times[0]) * unit_scale
        else:
            tmin_s = 0.0

        sensors_obj = getattr(ts, "sensors", None)
        if ts.space_labels.size > 0:
            inferred_names = [str(lbl) for lbl in ts.space_labels]
        elif sensors_obj is not None and getattr(sensors_obj, "labels", None) is not None and sensors_obj.labels.size > 0:
            inferred_names = [str(lbl) for lbl in sensors_obj.labels]

        if isinstance(ts, TimeSeriesEEG):
            inferred_ch_type = "eeg"
        elif isinstance(ts, TimeSeriesMEG):
            inferred_ch_type = "mag"
        elif isinstance(ts, TimeSeriesSEEG):
            inferred_ch_type = "seeg"
    elif isinstance(ts_or_tuple, (tuple, list)) and len(ts_or_tuple) == 2:
        times_raw, data_raw = ts_or_tuple
        times = None if times_raw is None else np.asarray(times_raw, dtype=np.float64)
        arr = np.asarray(data_raw, dtype=np.float64)
        unit = str(time_unit).lower()
        unit_scale = 1e-3 if unit in ("ms", "msec") else (1e-6 if unit in ("us", "usec") else 1.0)
        if times is not None and times.size >= 2:
            dt_s = float(np.median(np.diff(times))) * unit_scale
            if dt_s > 0.0:
                sfreq = 1.0 / dt_s
        if times is not None and times.size > 0:
            tmin_s = float(times[0]) * unit_scale
        else:
            tmin_s = 0.0
    else:
        raise TypeError(
            "Expected a TVB TimeSeries instance or a (times, data) 2-tuple, "
            f"got {type(ts_or_tuple).__name__}."
        )

    if arr.ndim == 4:
        data_2d = arr[:, int(voi), :, int(mode)].T
    elif arr.ndim == 3:
        data_2d = arr[:, int(voi), :].T
    elif arr.ndim == 2:
        data_2d = arr.T
    else:
        raise ValueError(f"Expected 2D, 3D, or 4D TVB data array, got shape {arr.shape}.")

    data_2d = np.ascontiguousarray(data_2d * float(scale), dtype=np.float64)
    return data_2d, times, sfreq, tmin_s, sensors_obj, inferred_names, inferred_ch_type


def _build_mne_info_from_tvb(
    n_ch: int,
    *,
    info: Any = None,
    sensors: Optional[Sensors] = None,
    sfreq: Optional[float] = None,
    ch_types: Optional[Union[str, Sequence[str]]] = None,
    ch_names: Optional[Sequence[str]] = None,
    inferred_names: Optional[List[str]] = None,
    inferred_ch_type: Optional[str] = None,
    coord_frame: str = "head",
) -> Tuple[Any, Optional[Any]]:
    """Build an ``mne.Info`` (and optional ``DigMontage``) for TVB -> MNE conversion."""
    mne = _require_mne()
    from mne.io.constants import FIFF

    if info is not None:
        info_out = info.copy()
        if len(info_out["ch_names"]) != n_ch:
            raise ValueError(
                f"Provided info has {len(info_out['ch_names'])} channels, "
                f"but TVB data has {n_ch} spatial channels."
            )
        if sfreq is not None and not np.isclose(float(info_out["sfreq"]), float(sfreq)):
            with info_out._unlock():
                info_out["sfreq"] = float(sfreq)
        return info_out, None

    if sfreq is None or sfreq <= 0.0:
        raise ValueError("sfreq must be provided or inferable from the TVB TimeSeries / times array.")

    if ch_names is not None:
        names = [str(c) for c in ch_names]
    elif sensors is not None and getattr(sensors, "labels", None) is not None and sensors.labels.size == n_ch:
        names = [str(c) for c in sensors.labels]
    elif inferred_names is not None and len(inferred_names) == n_ch:
        names = list(inferred_names)
    else:
        names = [f"CH{i:03d}" for i in range(n_ch)]

    if len(names) != n_ch:
        raise ValueError(f"ch_names length ({len(names)}) != n_channels ({n_ch}).")

    if ch_types is not None:
        resolved_types: Union[str, List[str]] = (
            ch_types if isinstance(ch_types, str) else [str(t) for t in ch_types]
        )
    elif sensors is not None:
        if isinstance(sensors, SensorsEEG):
            resolved_types = "eeg"
        elif isinstance(sensors, SensorsMEG):
            resolved_types = "mag"
        elif isinstance(sensors, SensorsInternal):
            resolved_types = "seeg"
        else:
            resolved_types = inferred_ch_type or "misc"
    else:
        resolved_types = inferred_ch_type or "misc"

    info_out = mne.create_info(ch_names=names, sfreq=float(sfreq), ch_types=resolved_types)
    montage = None

    cf_low = str(coord_frame).lower()
    meg_cf_map = {
        "head": FIFF.FIFFV_COORD_HEAD,
        "mri": FIFF.FIFFV_COORD_MRI,
        "meg": FIFF.FIFFV_COORD_DEVICE,
        "device": FIFF.FIFFV_COORD_DEVICE,
    }
    meg_fiff_cf = meg_cf_map.get(cf_low, FIFF.FIFFV_COORD_HEAD)

    if sensors is not None:
        usable = getattr(sensors, "usable", None)
        if usable is not None and np.asarray(usable).size == n_ch:
            usable_bool = np.asarray(usable, dtype=bool).ravel()
            info_out["bads"] = [names[i] for i in range(n_ch) if not usable_bool[i]]

        locs = getattr(sensors, "locations", None)
        if locs is not None and np.asarray(locs).shape == (n_ch, 3):
            locs_m = np.asarray(locs, dtype=np.float64) * 1e-3
            ch_type_list = info_out.get_channel_types()
            dig_pos: Dict[str, np.ndarray] = {}
            oris = getattr(sensors, "orientations", None)
            has_oris = oris is not None and np.asarray(oris).shape == (n_ch, 3)

            for i, (name, ctype) in enumerate(zip(names, ch_type_list)):
                if not np.all(np.isfinite(locs_m[i])):
                    continue
                if ctype in ("eeg", "seeg", "ecog", "dbs"):
                    dig_pos[name] = locs_m[i]
                elif ctype in ("mag", "grad"):
                    info_out["chs"][i]["loc"][:3] = locs_m[i]
                    info_out["chs"][i]["coord_frame"] = meg_fiff_cf
                    if has_oris and np.all(np.isfinite(oris[i])):
                        ez = np.asarray(oris[i], dtype=np.float64)
                        nrm = float(np.linalg.norm(ez))
                        if nrm > 0.0:
                            ez = ez / nrm
                            # Complete right-handed orthonormal basis (ex, ey, ez)
                            ref = np.array([1.0, 0.0, 0.0]) if abs(ez[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
                            ex = np.cross(ref, ez)
                            ex /= np.linalg.norm(ex)
                            ey = np.cross(ez, ex)
                            info_out["chs"][i]["loc"][3:6] = ex
                            info_out["chs"][i]["loc"][6:9] = ey
                            info_out["chs"][i]["loc"][9:12] = ez

            if dig_pos:
                montage = mne.channels.make_dig_montage(
                    ch_pos=dig_pos, coord_frame=coord_frame
                )

    return info_out, montage


def tvb_to_raw(
    ts_or_tuple: Any,
    info: Any = None,
    sensors: Optional[Sensors] = None,
    sfreq: Optional[float] = None,
    ch_types: Optional[Union[str, Sequence[str]]] = None,
    ch_names: Optional[Sequence[str]] = None,
    voi: int = 0,
    mode: int = 0,
    scale: float = 1.0,
    time_unit: str = "ms",
    coord_frame: str = "head",
) -> Any:
    """Convert a TVB ``TimeSeries`` or ``(times, data)`` monitor tuple to ``mne.io.RawArray``."""
    mne = _require_mne()
    data_2d, _times, inferred_sfreq, _tmin_s, ts_sensors, inferred_names, inferred_ch_type = (
        _extract_tvb_signal(
            ts_or_tuple, voi=voi, mode=mode, scale=scale, time_unit=time_unit
        )
    )
    eff_sensors = sensors if sensors is not None else ts_sensors
    eff_sfreq = (
        float(sfreq)
        if sfreq is not None
        else (
            inferred_sfreq
            if inferred_sfreq is not None
            else (float(info["sfreq"]) if info is not None else None)
        )
    )
    info_out, montage = _build_mne_info_from_tvb(
        data_2d.shape[0],
        info=info,
        sensors=eff_sensors,
        sfreq=eff_sfreq,
        ch_types=ch_types,
        ch_names=ch_names,
        inferred_names=inferred_names,
        inferred_ch_type=inferred_ch_type,
        coord_frame=coord_frame,
    )
    raw = mne.io.RawArray(data_2d, info_out, verbose=False)
    if montage is not None:
        raw.set_montage(montage, on_missing="ignore", verbose=False)
    return raw


def tvb_to_evoked(
    ts_or_tuple: Any,
    info: Any = None,
    sensors: Optional[Sensors] = None,
    sfreq: Optional[float] = None,
    ch_types: Optional[Union[str, Sequence[str]]] = None,
    ch_names: Optional[Sequence[str]] = None,
    voi: int = 0,
    mode: int = 0,
    scale: float = 1.0,
    time_unit: str = "ms",
    tmin: Optional[float] = None,
    comment: str = "TVB",
    nave: int = 1,
    coord_frame: str = "head",
) -> Any:
    """Convert a TVB ``TimeSeries`` or ``(times, data)`` monitor tuple to ``mne.EvokedArray``."""
    mne = _require_mne()
    data_2d, _times, inferred_sfreq, inferred_tmin_s, ts_sensors, inferred_names, inferred_ch_type = (
        _extract_tvb_signal(
            ts_or_tuple, voi=voi, mode=mode, scale=scale, time_unit=time_unit
        )
    )
    eff_sensors = sensors if sensors is not None else ts_sensors
    eff_sfreq = (
        float(sfreq)
        if sfreq is not None
        else (
            inferred_sfreq
            if inferred_sfreq is not None
            else (float(info["sfreq"]) if info is not None else None)
        )
    )
    eff_tmin = float(tmin) if tmin is not None else float(inferred_tmin_s or 0.0)
    info_out, montage = _build_mne_info_from_tvb(
        data_2d.shape[0],
        info=info,
        sensors=eff_sensors,
        sfreq=eff_sfreq,
        ch_types=ch_types,
        ch_names=ch_names,
        inferred_names=inferred_names,
        inferred_ch_type=inferred_ch_type,
        coord_frame=coord_frame,
    )
    evoked = mne.EvokedArray(
        data_2d,
        info_out,
        tmin=eff_tmin,
        comment=comment,
        nave=int(nave),
        verbose=False,
    )
    if montage is not None:
        evoked.set_montage(montage, on_missing="ignore", verbose=False)
    return evoked


def tvb_to_stc(
    ts_or_tuple: Any,
    src: Any,
    labels: Optional[Sequence[Any]] = None,
    subject: Optional[str] = None,
    voi: int = 0,
    mode: int = 0,
    scale: float = 1.0,
    time_unit: str = "ms",
    tmin: Optional[float] = None,
    sfreq: Optional[float] = None,
    tstep: Optional[float] = None,
) -> Any:
    """Convert regional or vertex-level TVB output into an MNE ``*SourceEstimate``.

    Automatically constructs :class:`mne.SourceEstimate` (surface ``src``),
    :class:`mne.VolSourceEstimate` (volume ``src``), or
    :class:`mne.MixedSourceEstimate` (mixed surface + volume ``src``).
    For static single-frame maps (``n_t == 1``) where a sampling rate cannot be
    inferred from timestamps, ``tstep`` defaults to ``1.0`` s unless ``sfreq``
    or ``tstep`` is explicitly supplied.
    """
    mne = _require_mne()
    from mne.io.constants import FIFF

    if sfreq is not None and tstep is not None:
        raise ValueError("Specify at most one of `sfreq` or `tstep` in tvb_to_stc.")

    data_2d, _times, inferred_sfreq, inferred_tmin_s, _s, _n, _t = _extract_tvb_signal(
        ts_or_tuple, voi=voi, mode=mode, scale=scale, time_unit=time_unit
    )
    n_t = data_2d.shape[1]
    if tstep is not None:
        eff_tstep = float(tstep)
        if eff_tstep <= 0.0:
            raise ValueError(f"tstep must be positive, got {tstep}.")
    elif sfreq is not None:
        eff_sfreq = float(sfreq)
        if eff_sfreq <= 0.0:
            raise ValueError(f"sfreq must be positive, got {sfreq}.")
        eff_tstep = 1.0 / eff_sfreq
    elif inferred_sfreq is not None and inferred_sfreq > 0.0:
        eff_tstep = 1.0 / float(inferred_sfreq)
    elif n_t == 1:
        eff_tstep = 1.0
    else:
        raise ValueError(
            "Could not determine sampling rate from TVB time series / times; "
            "pass `sfreq` or `tstep` explicitly."
        )
    tstep = eff_tstep
    eff_tmin = float(tmin) if tmin is not None else float(inferred_tmin_s or 0.0)
    eff_subject = subject if subject is not None else getattr(src, "_subject", None)

    src_types = [s.get("type", "") for s in src]
    has_surf = any(t == "surf" for t in src_types)
    has_vol = any(t == "vol" for t in src_types)
    vertices = [np.asarray(s["vertno"], dtype=np.int64) for s in src]
    offsets = np.cumsum([0] + [len(v) for v in vertices])
    total_verts = int(offsets[-1])

    if labels is None:
        if data_2d.shape[0] != total_verts:
            raise ValueError(
                f"Vertex-level TVB data has {data_2d.shape[0]} rows, "
                f"but src has {total_verts} active vertices."
            )
        stc_data = data_2d
    else:
        if data_2d.shape[0] != len(labels):
            raise ValueError(
                f"Regional TVB data has {data_2d.shape[0]} regions, "
                f"but {len(labels)} labels were provided."
            )
        stc_data = np.zeros((total_verts, n_t), dtype=np.float64)

        surf_idx_by_hemi: Dict[str, int] = {}
        vol_idx_by_name: Dict[str, int] = {}
        for si, s in enumerate(src):
            if s.get("type") == "surf":
                sid = s.get("id")
                if sid == FIFF.FIFFV_MNE_SURF_LEFT_HEMI:
                    surf_idx_by_hemi["lh"] = si
                elif sid == FIFF.FIFFV_MNE_SURF_RIGHT_HEMI:
                    surf_idx_by_hemi["rh"] = si
                else:
                    surf_idx_by_hemi["lh" if "lh" not in surf_idx_by_hemi else "rh"] = si
            elif s.get("type") == "vol":
                seg_name = s.get("seg_name")
                if seg_name:
                    vol_idx_by_name[str(seg_name)] = si
                    vol_idx_by_name[_normalize_label_name(str(seg_name))] = si

        for lbl_i, lbl in enumerate(labels):
            if isinstance(lbl, mne.Label):
                hemi = str(lbl.hemi)
                if hemi not in surf_idx_by_hemi:
                    continue
                si = surf_idx_by_hemi[hemi]
                vno = vertices[si]
                mask = np.isin(vno, np.asarray(lbl.vertices, dtype=np.int64))
                if np.any(mask):
                    rows = int(offsets[si]) + np.flatnonzero(mask)
                    stc_data[rows, :] = data_2d[lbl_i]
            else:
                name = str(lbl)
                si = vol_idx_by_name.get(name)
                if si is None:
                    si = vol_idx_by_name.get(_normalize_label_name(name))
                if si is not None:
                    stc_data[int(offsets[si]):int(offsets[si + 1]), :] = data_2d[lbl_i]

    if has_surf and has_vol:
        return mne.MixedSourceEstimate(
            stc_data, vertices=vertices, tmin=eff_tmin, tstep=tstep, subject=eff_subject
        )
    if has_vol and not has_surf:
        return mne.VolSourceEstimate(
            stc_data, vertices=vertices, tmin=eff_tmin, tstep=tstep, subject=eff_subject
        )
    return mne.SourceEstimate(
        stc_data, vertices=vertices, tmin=eff_tmin, tstep=tstep, subject=eff_subject
    )


def stc_to_tvb(
    stc: Any,
    labels: Optional[Sequence[Any]] = None,
    src: Any = None,
    mode: str = "mean_flip",
    connectivity: Any = None,
    surface: Any = None,
    scale: float = 1.0,
) -> TimeSeries:
    """Convert an MNE ``*SourceEstimate`` into TVB ``TimeSeriesRegion`` or ``TimeSeriesSurface``."""
    mne = _require_mne()

    sample_period_ms = float(stc.tstep) * 1e3
    start_time_ms = float(stc.tmin) * 1e3
    time_ms = np.asarray(stc.times, dtype=np.float64) * 1e3

    if labels is not None:
        if src is None:
            raise ValueError("`src` is required when `labels` is provided to stc_to_tvb.")

        has_non_label = any(not isinstance(lbl, mne.Label) for lbl in labels)
        if not has_non_label and isinstance(stc, mne.SourceEstimate):
            tc = mne.extract_label_time_course(
                stc, list(labels), src, mode=mode, allow_empty=True, verbose=False
            )
            region_names = [str(lbl.name) for lbl in labels]
        else:
            # Handle MixedSourceEstimate / VolSourceEstimate / mixed cortical+volume labels
            n_t = stc.data.shape[1]
            tc = np.zeros((len(labels), n_t), dtype=np.float64)
            region_names = []

            stc_verts_raw = stc.vertices
            if isinstance(stc_verts_raw, np.ndarray):
                stc_verts_list = [stc_verts_raw]
            else:
                stc_verts_list = list(stc_verts_raw)
            if len(stc_verts_list) != len(src):
                raise ValueError(
                    f"stc.vertices has {len(stc_verts_list)} source spaces, "
                    f"but src has {len(src)}."
                )

            surf_indices = [i for i, s in enumerate(src) if s.get("type") == "surf"]
            vol_offsets: Dict[str, Tuple[int, int]] = {}
            offset = 0
            for s, verts_i in zip(src, stc_verts_list):
                nv = len(verts_i)
                if s.get("type") == "vol" and s.get("seg_name"):
                    sname = str(s["seg_name"])
                    vol_offsets[sname] = (offset, offset + nv)
                    vol_offsets[_normalize_label_name(sname)] = (offset, offset + nv)
                offset += nv

            surf_labels_idx: List[int] = []
            surf_labels: List[Any] = []
            for idx, lbl in enumerate(labels):
                if isinstance(lbl, mne.Label):
                    region_names.append(str(lbl.name))
                    surf_labels_idx.append(idx)
                    surf_labels.append(lbl)
                else:
                    name = str(lbl)
                    region_names.append(name)
                    span = vol_offsets.get(name) or vol_offsets.get(_normalize_label_name(name))
                    if span is None:
                        raise KeyError(f"Volume label {name!r} not found in src seg_names.")
                    tc[idx] = stc.data[span[0]:span[1]].mean(axis=0)

            if surf_labels:
                stc_surf = stc.surface() if isinstance(stc, mne.MixedSourceEstimate) else stc
                surf_src = mne.SourceSpaces([src[i] for i in surf_indices])
                surf_tc = mne.extract_label_time_course(
                    stc_surf, surf_labels, surf_src, mode=mode, allow_empty=True, verbose=False
                )
                for out_i, row in zip(surf_labels_idx, surf_tc):
                    tc[out_i] = row

        data_4d = np.ascontiguousarray(
            (np.asarray(tc, dtype=np.float64) * float(scale)).T[:, np.newaxis, :, np.newaxis],
            dtype=np.float64,
        )
        kwargs: Dict[str, Any] = dict(
            data=data_4d,
            time=time_ms,
            start_time=start_time_ms,
            sample_period=sample_period_ms,
            sample_period_unit="ms",
            title="MNE SourceEstimate (Region)",
        )
        if connectivity is not None:
            kwargs["connectivity"] = connectivity
        ts_reg = TimeSeriesRegion(**kwargs)
        ts_reg.labels_dimensions = {
            ts_reg.labels_ordering[1]: ["source"],
            ts_reg.labels_ordering[2]: region_names,
        }
        if connectivity is not None:
            ts_reg.configure()
        return ts_reg

    data_4d = np.ascontiguousarray(
        (np.asarray(stc.data, dtype=np.float64) * float(scale)).T[:, np.newaxis, :, np.newaxis],
        dtype=np.float64,
    )
    kwargs = dict(
        data=data_4d,
        time=time_ms,
        start_time=start_time_ms,
        sample_period=sample_period_ms,
        sample_period_unit="ms",
        title="MNE SourceEstimate (Surface)",
    )
    if surface is not None:
        kwargs["surface"] = surface
    ts_surf = TimeSeriesSurface(**kwargs)
    if surface is not None:
        ts_surf.configure()
    return ts_surf

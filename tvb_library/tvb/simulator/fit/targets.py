# -*- coding: utf-8 -*-
"""Differentiable fitting targets backed by C++ VJP kernels in ``_cpp.fit``."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import warnings
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from tvb.basic.repr_html import ReprHTMLMixin, VisualBlock, format_value
from ._ext import _cpp
from tvb.simulator.backend.feature_schema import (
    canonicalize_feature_name,
    get_feature_spec,
    infer_fs_hz_from_times_ms,
    normalize_feature_options,
    resolve_welch_window,
    select_freq_band_mask,
)

_cpp_fit = _cpp.fit


def _align_target_shape(target: np.ndarray, ref: np.ndarray, name: str) -> np.ndarray:
    """Align singleton axes of *target* to *ref*, rejecting axis transpositions or non-finite values."""
    tgt = np.ascontiguousarray(target, dtype=np.float64)
    if not np.all(np.isfinite(tgt)):
        raise ValueError(f"{name}: target contains non-finite values")
    if tgt.shape == ref.shape:
        return tgt
    if ref.ndim == 1 and tgt.ndim in (2, 3) and tgt.size == ref.size:
        return tgt.reshape(ref.shape)
    tgt_ns = tuple(d for d in tgt.shape if d != 1)
    ref_ns = tuple(d for d in ref.shape if d != 1)
    if tgt_ns != ref_ns:
        raise ValueError(
            f"{name} shape mismatch: simulated {ref.shape} vs target {tgt.shape}"
        )
    if tgt.ndim >= 2 and ref.ndim >= 2 and tgt.shape[0] > 1 and ref.shape[0] > 1:
        if tgt.shape[0] != ref.shape[0]:
            raise ValueError(
                f"{name} leading-axis mismatch: simulated {ref.shape} vs target {tgt.shape}"
            )
    return tgt.reshape(ref.shape)


def _broadcast_weights(weights: np.ndarray, ref: np.ndarray, name: str) -> np.ndarray:
    """Broadcast or singleton-align *weights* to match *ref.shape*."""
    w = np.ascontiguousarray(weights, dtype=np.float64)
    if not np.all(np.isfinite(w)):
        raise ValueError(f"{name}: weights contain non-finite values")
    if w.shape == ref.shape:
        return w
    if w.ndim <= ref.ndim:
        try:
            return np.ascontiguousarray(np.broadcast_to(w, ref.shape), dtype=np.float64)
        except ValueError:
            pass
    return _align_target_shape(w, ref, name)


_SPATIAL_FEATURES = frozenset({
    "fc",
    "fc_tril",
    "fc_corrcoef_tril",
    "fc_fisher_z",
    "fc_eigenspectrum",
    "fc_summary",
    "fc_sc_corr",
    "fcd",
    "fcd_wasserstein",
    "fcd_summary",
    "coherence",
    "spectral_coherence",
    "band_coherence",
    "kuramoto",
    "kuramoto_sync",
})

_NON_DIFFERENTIABLE_VBI_HINTS = {
    "zero_crossing": (
        "FeatureTarget('zero_crossing') is piecewise constant and non-differentiable; "
        "use FeatureTarget('surrogates') (smooth zero-crossing surrogate) instead."
    ),
    "peak_freq": (
        "FeatureTarget('peak_freq') uses discrete argmax; "
        "use FeatureTarget('soft_peak_freq') instead."
    ),
    "n_peaks": (
        "FeatureTarget('n_peaks') uses discrete threshold peak counting; "
        "use FeatureTarget('soft_peak_freq') or FeatureTarget('surrogates') instead."
    ),
    "first_peak_time": (
        "FeatureTarget('first_peak_time') uses discrete peak indexing; "
        "use FeatureTarget('temporal_centroid') or FeatureTarget('soft_peak_freq') instead."
    ),
    "mean_ibi": (
        "FeatureTarget('mean_ibi') uses discrete peak detection; "
        "use FeatureTarget('soft_peak_freq') instead."
    ),
    "stft_tokens": (
        "FeatureTarget('stft_tokens') produces high-dimensional spectrogram tokens; "
        "use FeatureTarget('welch_psd') or FeatureTarget('spectral_coherence') instead."
    ),
    "spectrum_stats": (
        "FeatureTarget('spectrum_stats') includes discrete argmax peak frequency; "
        "use FeatureTarget('spectral_centroid') or FeatureTarget('soft_peak_freq') instead."
    ),
    "spectrum_auc": (
        "FeatureTarget('spectrum_auc') is exposed for SBI sweeps; "
        "use FeatureTarget('welch_psd') with lo/hi band options instead."
    ),
    "spectrum_moments": (
        "FeatureTarget('spectrum_moments') is exposed for SBI sweeps; "
        "use FeatureTarget('welch_psd') or FeatureTarget('spectral_centroid') instead."
    ),
    "min": (
        "FeatureTarget('min') is pointwise non-smooth; "
        "use FeatureTarget('temporal_moments') or FeatureTarget('surrogates') instead."
    ),
    "calc_min": (
        "FeatureTarget('calc_min') is pointwise non-smooth; "
        "use FeatureTarget('temporal_moments') or FeatureTarget('surrogates') instead."
    ),
    "max": (
        "FeatureTarget('max') is pointwise non-smooth; "
        "use FeatureTarget('temporal_moments') or FeatureTarget('surrogates') instead."
    ),
    "calc_max": (
        "FeatureTarget('calc_max') is pointwise non-smooth; "
        "use FeatureTarget('temporal_moments') or FeatureTarget('surrogates') instead."
    ),
    "median": (
        "FeatureTarget('median') is an order statistic; "
        "use FeatureTarget('mean') or FeatureTarget('temporal_moments') instead."
    ),
    "calc_median": (
        "FeatureTarget('calc_median') is an order statistic; "
        "use FeatureTarget('mean') or FeatureTarget('temporal_moments') instead."
    ),
    "interq_range": (
        "FeatureTarget('interq_range') is a quantile difference; "
        "use FeatureTarget('iqr'), FeatureTarget('std'), or FeatureTarget('var') instead."
    ),
    "entropy": (
        "FeatureTarget('entropy') uses discontinuous histogram binning; "
        "use FeatureTarget('temporal_moments') or FeatureTarget('welch_psd') instead."
    ),
    "calc_entropy": (
        "FeatureTarget('calc_entropy') uses discontinuous histogram binning; "
        "use FeatureTarget('temporal_moments') or FeatureTarget('welch_psd') instead."
    ),
    "burstiness": (
        "FeatureTarget('burstiness') is event-threshold based; "
        "use FeatureTarget('temporal_moments') or FeatureTarget('surrogates') instead."
    ),
}


def _parse_loss_kind(loss: Any) -> Any:
    if isinstance(loss, _cpp_fit.LossKind):
        return loss
    if isinstance(loss, str):
        return _cpp_fit.parse_loss_kind(loss)
    raise ValueError(f"Unsupported loss kind {loss!r}")


def _canonicalize_fit_feature(feature: str) -> str:
    """Resolve pipeline-backed aliases (e.g. 'mean_abs_dev' -> 'mad') while preserving FitOnly names."""
    fn = str(feature)
    spec = get_feature_spec(fn)
    if spec is not None and spec.canonical_name != fn:
        return canonicalize_feature_name(fn)
    return fn


def _resolve_alias_opt(
    opt: Mapping[str, Any],
    primary_key: str,
    alias_key: str,
    converter: Callable[[Any], Any],
    default: Any = None,
) -> Any:
    p_raw = opt.get(primary_key)
    a_raw = opt.get(alias_key)
    if p_raw is not None and a_raw is not None:
        p_val = converter(p_raw)
        a_val = converter(a_raw)
        if isinstance(p_val, float):
            if not (p_val == a_val or (np.isfinite(p_val) and np.isfinite(a_val) and abs(p_val - a_val) <= 1e-12)):
                raise ValueError(
                    f"Conflicting feature options: {primary_key}={p_raw!r} vs {alias_key}={a_raw!r}"
                )
        elif p_val != a_val:
            raise ValueError(
                f"Conflicting feature options: {primary_key}={p_raw!r} vs {alias_key}={a_raw!r}"
            )
        return p_val
    if p_raw is not None:
        return converter(p_raw)
    if a_raw is not None:
        return converter(a_raw)
    return default


def _build_feature_options(
    opt: Mapping[str, Any],
    *,
    feature: str,
    times: Optional[np.ndarray] = None,
    auto_fs: bool = True,
) -> Any:
    fs_val = float(opt["fs"]) if opt.get("fs") is not None else None
    dt_val = float(opt["dt"]) if opt.get("dt") is not None else None
    if fs_val is None and dt_val is None and auto_fs and times is not None:
        fs_val = float(infer_fs_hz_from_times_ms(times, default_fs=1000.0))

    freq_mask_bool = None
    freq_mask_indices = None
    raw_mask = opt.get("freq_mask")
    raw_mask_bool = opt.get("freq_mask_bool")
    raw_mask_idx = opt.get("freq_mask_indices")
    n_mask_specs = sum(x is not None for x in (raw_mask, raw_mask_bool, raw_mask_idx))
    if n_mask_specs > 1:
        raise ValueError(
            "Conflicting frequency mask options: specify at most one of "
            "'freq_mask', 'freq_mask_bool', or 'freq_mask_indices'."
        )
    if raw_mask is not None:
        m_arr = np.asarray(raw_mask)
        if m_arr.ndim != 1:
            raise ValueError(
                f"freq_mask must be a 1D boolean mask or integer index sequence, got shape {m_arr.shape}"
            )
        if m_arr.dtype == bool:
            freq_mask_bool = np.ascontiguousarray(m_arr, dtype=bool)
        elif np.issubdtype(m_arr.dtype, np.integer):
            freq_mask_indices = np.ascontiguousarray(m_arr, dtype=np.int64)
        elif m_arr.size == 0:
            freq_mask_indices = np.empty(0, dtype=np.int64)
        else:
            raise ValueError(
                f"freq_mask must have boolean or integer dtype, got {m_arr.dtype}"
            )
    elif raw_mask_bool is not None:
        mb_arr = np.asarray(raw_mask_bool)
        if mb_arr.ndim != 1:
            raise ValueError(
                f"freq_mask_bool must be a 1D boolean mask, got shape {mb_arr.shape}"
            )
        if mb_arr.size > 0 and mb_arr.dtype != bool:
            raise ValueError(
                f"freq_mask_bool must have boolean dtype, got {mb_arr.dtype}"
            )
        freq_mask_bool = np.ascontiguousarray(mb_arr, dtype=bool)
    elif raw_mask_idx is not None:
        mi_arr = np.asarray(raw_mask_idx)
        if mi_arr.ndim != 1:
            raise ValueError(
                f"freq_mask_indices must be a 1D integer index sequence, got shape {mi_arr.shape}"
            )
        if mi_arr.size > 0 and not np.issubdtype(mi_arr.dtype, np.integer):
            raise ValueError(
                f"freq_mask_indices must have integer dtype, got {mi_arr.dtype}"
            )
        freq_mask_indices = np.ascontiguousarray(mi_arr, dtype=np.int64)

    surr_temp = (
        _resolve_alias_opt(opt, "surrogates_temp", "temp", float, default=0.05)
        if feature == "surrogates"
        else (float(opt["surrogates_temp"]) if opt.get("surrogates_temp") is not None else 0.05)
    )
    fc_matrix = _resolve_alias_opt(opt, "fc_matrix", "matrix", bool, default=None)
    fcd_p_order = _resolve_alias_opt(opt, "fcd_p_order", "p_order", int, default=2)
    loss_delta = _resolve_alias_opt(opt, "loss_delta", "delta", float, default=1.0)

    sc_tril = None
    if opt.get("sc_tril") is not None:
        sc_arr = np.ascontiguousarray(opt["sc_tril"], dtype=np.float64).ravel()
        if not np.all(np.isfinite(sc_arr)):
            raise ValueError("FeatureTarget options['sc_tril'] contains non-finite values")
        sc_tril = sc_arr

    lw_raw = opt.get("loss_weights")
    w_raw = opt.get("weights")
    if lw_raw is not None and w_raw is not None:
        lw_a = np.asarray(lw_raw, dtype=np.float64)
        w_a = np.asarray(w_raw, dtype=np.float64)
        if lw_a.shape != w_a.shape or not np.allclose(lw_a, w_a, rtol=1e-12, atol=1e-12):
            raise ValueError("Conflicting feature options: loss_weights vs weights")
    eff_lw = lw_raw if lw_raw is not None else w_raw
    loss_weights = None
    loss_weights_shape = None
    if eff_lw is not None:
        lw_arr = np.ascontiguousarray(eff_lw, dtype=np.float64)
        if lw_arr.size == 0:
            raise ValueError("FeatureTarget loss weights must not be empty")
        if not np.all(np.isfinite(lw_arr)):
            raise ValueError("FeatureTarget weights contain non-finite values")
        loss_weights = float(lw_arr) if lw_arr.ndim == 0 else lw_arr
        if lw_arr.ndim >= 1:
            loss_weights_shape = list(lw_arr.shape)

    roi_raw = opt.get("roi_indices")
    roi_indices: Optional[List[int]] = None
    if roi_raw is not None:
        roi_indices = []
        for idx_el in roi_raw:
            if isinstance(idx_el, (bool, np.bool_)):
                raise ValueError(
                    f"FeatureTarget options['roi_indices'] cannot contain bool elements, got {idx_el!r}"
                )
            roi_indices.append(int(idx_el))

    t_start_raw = opt.get("t_start")
    burn_in_ms_raw = opt.get("burn_in_ms")
    if t_start_raw is not None and burn_in_ms_raw is not None:
        if not math.isclose(float(t_start_raw), float(burn_in_ms_raw), rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError(
                f"Conflicting feature options: t_start={t_start_raw} vs burn_in_ms={burn_in_ms_raw}"
            )
    t_start_eff = t_start_raw if t_start_raw is not None else burn_in_ms_raw

    return _cpp_fit.FeatureOptions(
        fs=fs_val,
        dt=dt_val,
        t_start=(float(t_start_eff) if t_start_eff is not None else None),
        t_stop=(float(opt["t_stop"]) if opt.get("t_stop") is not None else None),
        lo=(float(opt["lo"]) if opt.get("lo") is not None else None),
        hi=(float(opt["hi"]) if opt.get("hi") is not None else None),
        freq_mask_bool=freq_mask_bool,
        freq_mask_indices=freq_mask_indices,
        nperseg=(int(opt["welch_nperseg"]) if opt.get("welch_nperseg") is not None else 256),
        noverlap=(int(opt["welch_noverlap"]) if opt.get("welch_noverlap") is not None else -1),
        nfft=(int(opt["nfft"]) if opt.get("nfft") is not None else -1),
        log_psd=(bool(opt["welch_log"]) if opt.get("welch_log") is not None else False),
        log_eps=(float(opt["log_eps"]) if opt.get("log_eps") is not None else 1e-12),
        soft_peak_temp=(
            float(opt["soft_peak_temp"]) if opt.get("soft_peak_temp") is not None else 1.0
        ),
        detrend_mean=(
            bool(opt["detrend_mean"]) if opt.get("detrend_mean") is not None else True
        ),
        taper=(str(opt["taper"]) if opt.get("taper") is not None else None),
        normalize=(bool(opt["normalize"]) if opt.get("normalize") is not None else False),
        order=(int(opt["order"]) if opt.get("order") is not None else 4),
        fisher=(bool(opt["fisher"]) if opt.get("fisher") is not None else True),
        surrogates_temp=surr_temp,
        huber_delta=(
            float(opt["huber_delta"]) if opt.get("huber_delta") is not None else 1.0
        ),
        fisher_z=(bool(opt["fisher_z"]) if opt.get("fisher_z") is not None else None),
        fc_shrinkage=(
            float(opt["fc_shrinkage"]) if opt.get("fc_shrinkage") is not None else None
        ),
        fc_matrix=fc_matrix,
        sc_tril=sc_tril,
        fcd_win_samples=(
            int(opt["fcd_win_samples"]) if opt.get("fcd_win_samples") is not None else None
        ),
        fcd_step_samples=(
            int(opt["fcd_step_samples"]) if opt.get("fcd_step_samples") is not None else None
        ),
        fcd_p_order=fcd_p_order,
        eps=(float(opt["eps"]) if opt.get("eps") is not None else None),
        loss_delta=loss_delta,
        loss_eps=(float(opt["loss_eps"]) if opt.get("loss_eps") is not None else None),
        loss_weights=loss_weights,
        loss_weights_shape=loss_weights_shape,
        spatial_reduction=opt.get("spatial_reduction", None),
        roi_indices=roi_indices,
    )


class BaseTarget(ReprHTMLMixin):
    """Base objective target mapping one monitor array -> ``(loss, cotan_f32)``."""

    monitor_idx: int = 0
    weight: float = 1.0

    def loss_and_cotangent(
        self, times: np.ndarray, data: np.ndarray, *, compute_grad: bool = True
    ) -> Tuple[float, Optional[np.ndarray]]:
        raise NotImplementedError

    def _tvb_visual_block_(self):
        """Return a declarative VisualBlock diagram for rich Jupyter display."""
        details: Dict[str, Any] = {
            "monitor_idx": self.monitor_idx,
            "weight": format_value(self.weight),
        }
        return VisualBlock(
            "single",
            (),
            names=type(self).__name__,
            subtitles=f"mon={self.monitor_idx}, w={format_value(self.weight)}",
            details=details,
            status="neutral",
        )


@dataclass
class TrajectoryTarget(BaseTarget):
    """Direct time-series discrepancy target on monitor emission ``(T, ...)``."""

    target_data: np.ndarray
    monitor_idx: int = 0
    loss: str = "mse"
    weight: float = 1.0
    weights: Optional[np.ndarray] = None
    delta: float = 1.0
    w_env: float = 1.0
    w_phase: float = 1.0
    eps: float = 1e-12
    voi: Optional[int] = None
    mode: Optional[int] = None
    baseline_window: Optional[Tuple[int, int]] = None

    def __post_init__(self):
        if self.target_data is None:
            raise ValueError("TrajectoryTarget.target_data must not be None")
        arr = np.asarray(self.target_data, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError("TrajectoryTarget.target_data contains non-finite values")
        if not np.isfinite(float(self.weight)):
            raise ValueError(f"TrajectoryTarget.weight must be finite, got {self.weight!r}")
        loss_kind = _parse_loss_kind(self.loss)
        if self.weights is not None and loss_kind not in (_cpp_fit.LossKind.Mse, _cpp_fit.LossKind.Rmse):
            raise ValueError(
                f"TrajectoryTarget.weights is only supported with loss='mse' or 'rmse', got loss={self.loss!r}"
            )

    def to_cpp_spec(self) -> Any:
        """Build a live C++ ``TrajectoryTargetSpec`` from current target attributes."""
        if self.target_data is None:
            raise ValueError("TrajectoryTarget.target_data must not be None")
        tgt_arr = np.ascontiguousarray(self.target_data, dtype=np.float64)
        if not np.all(np.isfinite(tgt_arr)):
            raise ValueError("TrajectoryTarget.target_data contains non-finite values")
        if not np.isfinite(float(self.weight)):
            raise ValueError(f"TrajectoryTarget.weight must be finite, got {self.weight!r}")
        loss_kind = _parse_loss_kind(self.loss)

        w_arg = None
        w_shape = None
        if self.weights is not None:
            if loss_kind not in (_cpp_fit.LossKind.Mse, _cpp_fit.LossKind.Rmse):
                raise ValueError(
                    f"TrajectoryTarget.weights is only supported with loss='mse' or 'rmse', got loss={self.loss!r}"
                )
            w_arr = np.ascontiguousarray(self.weights, dtype=np.float64)
            if w_arr.size == 0:
                raise ValueError("TrajectoryTarget.weights must not be empty")
            if not np.all(np.isfinite(w_arr)):
                raise ValueError("TrajectoryTarget.weights contains non-finite values")
            w_arg = float(w_arr) if w_arr.ndim == 0 else w_arr
            if w_arr.ndim >= 1:
                w_shape = list(w_arr.shape)

        if isinstance(self.voi, (bool, np.bool_)):
            raise ValueError(f"TrajectoryTarget.voi cannot be bool, got {self.voi!r}")
        if isinstance(self.mode, (bool, np.bool_)):
            raise ValueError(f"TrajectoryTarget.mode cannot be bool, got {self.mode!r}")

        bw_opt: Optional[Tuple[int, int]] = None
        if self.baseline_window is not None:
            bw_opt = (int(self.baseline_window[0]), int(self.baseline_window[1]))

        return _cpp_fit.TrajectoryTargetSpec(
            target_data=(float(tgt_arr) if tgt_arr.ndim == 0 else tgt_arr),
            target_shape=(list(tgt_arr.shape) if tgt_arr.ndim >= 1 else None),
            monitor_idx=int(self.monitor_idx),
            loss=loss_kind,
            weight=float(self.weight),
            weights=w_arg,
            weights_shape=w_shape,
            delta=float(self.delta),
            w_env=float(self.w_env),
            w_phase=float(self.w_phase),
            eps=float(self.eps),
            voi=(int(self.voi) if self.voi is not None else None),
            mode=(int(self.mode) if self.mode is not None else None),
            baseline_window=bw_opt,
        )

    def loss_and_cotangent(
        self, times: np.ndarray, data: np.ndarray, *, compute_grad: bool = True
    ) -> Tuple[float, Optional[np.ndarray]]:
        spec = self.to_cpp_spec()
        arr = np.ascontiguousarray(data)
        if arr.dtype not in (np.float32, np.float64):
            arr = arr.astype(np.float64)
        l_val, cot = _cpp_fit.eval_trajectory_target(spec, arr, compute_grad=bool(compute_grad))
        if not compute_grad:
            return float(l_val), None
        return float(l_val), np.asarray(cot, dtype=np.float32)

    def _tvb_visual_block_(self):
        """Return a declarative VisualBlock diagram for rich Jupyter display."""
        arr = np.asarray(self.target_data)
        details: Dict[str, Any] = {
            "loss": self.loss,
            "weight": format_value(self.weight),
            "monitor_idx": self.monitor_idx,
            "target_shape": str(arr.shape),
        }
        if self.voi is not None:
            details["voi"] = self.voi
        if self.mode is not None:
            details["mode"] = self.mode
        if self.weights is not None:
            details["weights"] = format_value(self.weights)
        return VisualBlock(
            "single",
            (),
            names="TrajectoryTarget",
            subtitles=f"{self.loss}, {arr.shape}, mon={self.monitor_idx}",
            details=details,
            status="neutral",
        )


def _eff_space_count(sr: Optional[str], n_space: int, roi_indices: Optional[Sequence[int]]) -> int:
    if sr == "mean":
        return 1
    if sr == "mean_std":
        return 2
    if sr == "roi_subset":
        return len(roi_indices) if roi_indices is not None else n_space
    return n_space


@dataclass
class FeatureTarget(BaseTarget):
    """Differentiable summary-feature discrepancy target evaluated in C++."""

    feature: str
    target_value: np.ndarray
    monitor_idx: int = 0
    loss: str = "mse"
    weight: float = 1.0
    options: Dict[str, Any] = field(default_factory=dict)
    voi: Optional[Union[int, Sequence[int]]] = None
    mode: Optional[int] = None
    voi_weights: Optional[Sequence[float]] = None

    def __post_init__(self):
        self.feature = _canonicalize_fit_feature(self.feature)
        if self.feature in _NON_DIFFERENTIABLE_VBI_HINTS:
            raise ValueError(_NON_DIFFERENTIABLE_VBI_HINTS[self.feature])
        self.options = dict(self.options or {})
        # Validate option aliases/format upfront without duplicating alias pairs
        # back into self.options, so subsequent in-place mutation of any alias works.
        normalize_feature_options(self.options, feature=self.feature)
        if self.target_value is None:
            raise ValueError("FeatureTarget.target_value must not be None")
        arr = np.asarray(self.target_value, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError("FeatureTarget.target_value contains non-finite values")
        if not np.isfinite(float(self.weight)):
            raise ValueError(f"FeatureTarget.weight must be finite, got {self.weight!r}")
        lk = _parse_loss_kind(self.loss)
        if lk == _cpp_fit.LossKind.EnvelopePhase:
            raise ValueError("Unsupported FeatureTarget loss 'envelope_phase'")
        if (
            self.options.get("weights", None) is not None
            or self.options.get("loss_weights", None) is not None
        ) and lk not in (_cpp_fit.LossKind.Mse, _cpp_fit.LossKind.Rmse):
            raise ValueError(
                f"FeatureTarget options['weights'] is only supported with loss='mse' or 'rmse', got loss={self.loss!r}"
            )
        if self.voi_weights is not None:
            v_sel = self.voi if self.voi is not None else self.options.get("voi", None)
            voi_tuple, _ = _normalize_voi_combination(v_sel, self.voi_weights, "FeatureTarget")
            if any(v is None for v in voi_tuple):
                raise ValueError(
                    "FeatureTarget.voi_weights requires explicit integer voi indices."
                )

    def to_cpp_spec(
        self, *, times: Optional[np.ndarray] = None, auto_fs: bool = True
    ) -> Any:
        """Build a live C++ ``FeatureTargetSpec`` from current target attributes."""
        eff_feature = _canonicalize_fit_feature(self.feature)
        if eff_feature in _NON_DIFFERENTIABLE_VBI_HINTS:
            raise ValueError(_NON_DIFFERENTIABLE_VBI_HINTS[eff_feature])
        if not np.isfinite(float(self.weight)):
            raise ValueError(f"FeatureTarget.weight must be finite, got {self.weight!r}")
        loss_kind = _parse_loss_kind(self.loss)
        if loss_kind == _cpp_fit.LossKind.EnvelopePhase:
            raise ValueError("Unsupported FeatureTarget loss 'envelope_phase'")
        if self.target_value is None:
            raise ValueError("FeatureTarget.target_value must not be None")
        tgt_arr = np.ascontiguousarray(self.target_value, dtype=np.float64)
        if not np.all(np.isfinite(tgt_arr)):
            raise ValueError("FeatureTarget.target_value contains non-finite values")

        opt = normalize_feature_options(self.options, feature=eff_feature)
        if (
            opt.get("weights", None) is not None
            or opt.get("loss_weights", None) is not None
        ) and loss_kind not in (_cpp_fit.LossKind.Mse, _cpp_fit.LossKind.Rmse):
            raise ValueError(
                f"FeatureTarget options['weights'] is only supported with loss='mse' or 'rmse', got loss={self.loss!r}"
            )
        cpp_opts = _build_feature_options(
            opt, feature=eff_feature, times=times, auto_fs=auto_fs
        )

        v_sel = self.voi if self.voi is not None else opt.get("voi", None)
        if v_sel is None:
            voi_indices: List[int] = []
        elif isinstance(v_sel, (bool, np.bool_)):
            raise ValueError(f"FeatureTarget.voi cannot be bool, got {v_sel!r}")
        elif isinstance(v_sel, (int, np.integer)):
            voi_indices = [int(v_sel)]
        else:
            voi_indices = []
            for v in v_sel:
                if isinstance(v, (bool, np.bool_)):
                    raise ValueError(
                        f"FeatureTarget.voi cannot contain bool elements, got {v!r}"
                    )
                voi_indices.append(int(v))
            if len(voi_indices) == 0:
                raise ValueError(
                    "FeatureTarget.voi sequence must not be empty (use None for all VOIs)"
                )

        voi_weights_arg: Optional[List[float]] = None
        if self.voi_weights is not None:
            voi_tuple, w_tuple = _normalize_voi_combination(v_sel, self.voi_weights, "FeatureTarget")
            if any(v is None for v in voi_tuple):
                raise ValueError(
                    "FeatureTarget.voi_weights requires explicit integer voi indices."
                )
            voi_indices = [int(v) for v in voi_tuple]
            voi_weights_arg = list(w_tuple)

        m_sel = self.mode if self.mode is not None else opt.get("mode", None)
        if isinstance(m_sel, (bool, np.bool_)):
            raise ValueError(f"FeatureTarget.mode cannot be bool, got {m_sel!r}")
        mode_val = int(m_sel) if m_sel is not None else None

        return _cpp_fit.FeatureTargetSpec(
            feature=eff_feature,
            target_value=(float(tgt_arr) if tgt_arr.ndim == 0 else tgt_arr),
            target_shape=(list(tgt_arr.shape) if tgt_arr.ndim >= 1 else None),
            monitor_idx=int(self.monitor_idx),
            loss=loss_kind,
            weight=float(self.weight),
            options=cpp_opts,
            voi_indices=voi_indices,
            voi_weights=voi_weights_arg,
            mode=mode_val,
        )

    def extract(self, data: Any, times: Optional[np.ndarray] = None) -> np.ndarray:
        """Compute summary feature array without gradient."""
        if isinstance(data, tuple) and len(data) == 2 and times is None:
            times, data = data
        t_arr = (
            None
            if times is None
            else np.ascontiguousarray(times, dtype=np.float64).ravel()
        )
        d_arr = np.ascontiguousarray(data)
        if d_arr.dtype not in (np.float32, np.float64):
            d_arr = d_arr.astype(np.float64)
        spec = self.to_cpp_spec(times=t_arr, auto_fs=True)
        return np.asarray(
            _cpp_fit.extract_feature_target(spec, d_arr, t_arr), dtype=np.float64
        )

    def loss_and_cotangent(
        self, times: np.ndarray, data: np.ndarray, *, compute_grad: bool = True
    ) -> Tuple[float, Optional[np.ndarray]]:
        t_arr = (
            None
            if times is None
            else np.ascontiguousarray(times, dtype=np.float64).ravel()
        )
        d_arr = np.ascontiguousarray(data)
        if d_arr.dtype not in (np.float32, np.float64):
            d_arr = d_arr.astype(np.float64)
        spec = self.to_cpp_spec(times=t_arr, auto_fs=True)
        l_val, cot = _cpp_fit.eval_feature_target(
            spec, t_arr, d_arr, compute_grad=bool(compute_grad)
        )
        if not compute_grad:
            return float(l_val), None
        return float(l_val), np.asarray(cot, dtype=np.float32)

    @classmethod
    def from_pipeline(
        cls,
        pipeline: Any,
        target: Any,
        *,
        times: Optional[np.ndarray] = None,
        trace_shape: Optional[Union[Tuple[int, ...], Mapping[Any, Tuple[int, ...]]]] = None,
        monitor_map: Optional[Mapping[Any, int]] = None,
        weights: Optional[Union[float, Mapping[str, float], Sequence[float]]] = None,
        loss: str = "mse",
        options: Optional[Mapping[str, Any]] = None,
    ) -> List["FeatureTarget"]:
        """Convert an inference ``FeaturePipeline`` + observation into differentiable ``FeatureTarget``s.

        ``target`` may be either raw simulation trace(s) (``ndarray``, ``(times, trace)``, or
        ``{monitor: trace}``) or a flat feature vector ``x_obs`` returned by
        ``pipeline.transform(...)`` (in which case ``trace_shape`` must be provided).
        """
        if pipeline.has_only_callables():
            raise ValueError(
                "FeatureTarget.from_pipeline cannot lower custom Python callable features."
            )
        extra_opts = dict(options or {})

        # Validate differentiability of every pipeline feature upfront
        for ent in pipeline._entries:
            for fn in ent["features"]:
                spec = get_feature_spec(fn)
                if spec is None or not spec.supports_fit_target or not spec.is_differentiable:
                    alt = (
                        f" Use {spec.differentiable_alternative!r} instead."
                        if spec is not None and spec.differentiable_alternative
                        else ""
                    )
                    raise ValueError(
                        f"Feature {fn!r} in FeaturePipeline is not differentiable in FeatureTarget.{alt}"
                    )

        def _resolve_mon_idx(mkey: Any) -> int:
            if mkey is None:
                return 0
            if isinstance(mkey, (int, np.integer)):
                return int(mkey)
            if monitor_map is not None and mkey in monitor_map:
                return int(monitor_map[mkey])
            if pipeline.monitor_names is not None and mkey in pipeline.monitor_names:
                return int(pipeline.monitor_names.index(mkey))
            if len(pipeline._entries) == 1:
                return 0
            raise ValueError(
                f"Cannot map monitor {mkey!r} to integer monitor_idx; pass monitor_map={{...}}."
            )

        def _lookup_fs_map(
            mapping: Mapping[Any, Any], keys: Sequence[Any], *, allow_sole: bool
        ) -> Optional[float]:
            if not mapping:
                return None
            for k in keys:
                if k in mapping:
                    return float(mapping[k])
                if isinstance(k, (int, np.integer)):
                    sk = str(int(k))
                    if sk in mapping:
                        return float(mapping[sk])
                elif isinstance(k, str):
                    try:
                        ik = int(k)
                    except ValueError:
                        ik = None
                    if ik is not None and ik in mapping:
                        return float(mapping[ik])
            if allow_sole and len(mapping) == 1:
                return float(next(iter(mapping.values())))
            return None

        def _entry_fs(
            ei: int, ent: Mapping[str, Any], mon_idx: int, t_arr: Optional[np.ndarray]
        ) -> float:
            mkey = ent["monitor"]
            keys: List[Any] = []
            if mkey is not None:
                keys.append(mkey)
            for ak in getattr(pipeline, "_entry_monitor_aliases", {}).get(ei, ()):
                if ak not in keys:
                    keys.append(ak)
            for k in (mon_idx, str(mon_idx)):
                if k not in keys:
                    keys.append(k)
            if mkey is None:
                for k in (None, 0, "0"):
                    if k not in keys:
                        keys.append(k)
            allow_sole = mkey is None and len(pipeline._entries) == 1
            if pipeline.fs is not None:
                if isinstance(pipeline.fs, Mapping):
                    val = _lookup_fs_map(pipeline.fs, keys, allow_sole=allow_sole)
                    if val is not None:
                        return val
                else:
                    return float(pipeline.fs)
            if pipeline.monitor_fs:
                val = _lookup_fs_map(pipeline.monitor_fs, keys, allow_sole=allow_sole)
                if val is not None:
                    return val
            if t_arr is not None:
                return float(infer_fs_hz_from_times_ms(t_arr))
            return 1000.0

        if pipeline.windows_ms is not None:
            win_specs: List[Tuple[Optional[float], Optional[float]]] = [
                (max(float(pipeline.burn_in_ms), float(w0)), float(w1))
                for w0, w1 in pipeline.windows_ms
            ]
        elif float(pipeline.burn_in_ms) > 0.0:
            win_specs = [(float(pipeline.burn_in_ms), None)]
        else:
            win_specs = [(None, None)]

        def _make_base_opts(fn: str, eff_fs: Optional[float], w0: Optional[float], w1: Optional[float]) -> Dict[str, Any]:
            opt_d: Dict[str, Any] = {}
            if eff_fs is not None:
                opt_d["fs"] = float(eff_fs)
            if fn != "psd_raw" and pipeline.has_band and pipeline.lo is not None and pipeline.hi is not None:
                opt_d["lo"] = float(pipeline.lo)
                opt_d["hi"] = float(pipeline.hi)
            if fn == "moments":
                opt_d["order"] = int(pipeline.order)
            if fn == "fc_fisher_z":
                opt_d["shrinkage"] = float(pipeline.fc_shrinkage)
            if fn in ("welch_psd", "psd_raw", "spectral_centroid", "soft_peak_freq", "spectral_coherence", "band_coherence"):
                opt_d["nperseg"] = int(pipeline.welch_nperseg)
                opt_d["noverlap"] = int(pipeline.welch_noverlap)
            if fn == "welch_psd":
                opt_d["log_psd"] = bool(pipeline.welch_log)
            if fn == "soft_peak_freq":
                opt_d["temp"] = float(pipeline.soft_peak_temp)
            if fn == "fc_sc_corr" and pipeline.sc_tril is not None:
                opt_d["sc_tril"] = pipeline.sc_tril
            if fn == "fcd_summary":
                opt_d["fcd_win_samples"] = int(pipeline.fcd_win_samples)
                opt_d["fcd_step_samples"] = int(pipeline.fcd_step_samples)
            if pipeline.spatial_reduction is not None:
                opt_d["spatial_reduction"] = pipeline.spatial_reduction
            if pipeline.roi_indices is not None:
                opt_d["roi_indices"] = list(pipeline.roi_indices)
            if w0 is not None:
                opt_d["t_start"] = float(w0)
            if w1 is not None:
                opt_d["t_stop"] = float(w1)
            opt_d.update(extra_opts)
            return opt_d

        is_seq_weights = (
            weights is not None
            and not isinstance(weights, (Mapping, int, float, np.floating, np.integer))
        )
        weights_seq = [float(w) for w in weights] if is_seq_weights else None

        def _weight_for(fn: str) -> float:
            if weights is None or weights_seq is not None:
                return 1.0
            if isinstance(weights, Mapping):
                return float(weights.get(fn, 1.0))
            return float(weights)

        def _apply_seq_weights(targets_list: List["FeatureTarget"]) -> List["FeatureTarget"]:
            if weights_seq is not None:
                if len(weights_seq) != len(targets_list):
                    raise ValueError(
                        f"weights sequence length ({len(weights_seq)}) must match "
                        f"number of emitted targets ({len(targets_list)})."
                    )
                for tgt_obj, w_val in zip(targets_list, weights_seq):
                    tgt_obj.weight = w_val
            return targets_list

        # Determine whether target is raw trace(s) vs flat feature vector x_obs
        is_trace_mode = (
            isinstance(target, (tuple, Mapping))
            or (isinstance(target, np.ndarray) and target.ndim >= 2 and not (target.ndim == 2 and target.shape[0] == 1 and trace_shape is not None))
        )
        if not is_trace_mode and trace_shape is None and times is not None:
            arr_t = np.asarray(target)
            if arr_t.ndim >= 2:
                is_trace_mode = True

        def _resolve_times_for_monitor(
            t_arg: Any, mkey: Any, mon_idx: int
        ) -> Optional[np.ndarray]:
            if isinstance(t_arg, Mapping):
                t_raw = next(
                    (t_arg[k] for k in (mkey, mon_idx, str(mon_idx)) if k in t_arg),
                    None,
                )
            else:
                t_raw = t_arg
            return (
                np.asarray(t_raw, dtype=np.float64).ravel()
                if t_raw is not None
                else None
            )

        out_targets: List[FeatureTarget] = []
        if is_trace_mode:
            for ei, ent in enumerate(pipeline._entries):
                mon_idx = _resolve_mon_idx(ent["monitor"])
                vois = ent["voi_indices"]
                voi_arg: Optional[Union[int, List[int]]] = (
                    None if vois is None else (int(vois[0]) if len(vois) == 1 else [int(v) for v in vois])
                )
                if isinstance(target, Mapping):
                    raw_ent = None
                    for k in (ent["monitor"], mon_idx, str(mon_idx)):
                        if k in target:
                            raw_ent = target[k]
                            break
                    if raw_ent is None:
                        raise KeyError(f"Monitor {ent['monitor']!r} missing from target dict.")
                else:
                    raw_ent = target
                if isinstance(raw_ent, tuple) and len(raw_ent) == 2:
                    t_mon, arr_mon = raw_ent
                    t_arr_m = (
                        np.asarray(t_mon, dtype=np.float64).ravel()
                        if t_mon is not None
                        else _resolve_times_for_monitor(times, ent["monitor"], mon_idx)
                    )
                else:
                    arr_mon = raw_ent
                    t_arr_m = _resolve_times_for_monitor(times, ent["monitor"], mon_idx)
                arr_mon_nd = np.asarray(arr_mon)
                eff_fs = _entry_fs(ei, ent, mon_idx, t_arr_m)
                if arr_mon_nd.ndim == 4:
                    v_list_tr = [int(v) for v in vois] if vois is not None else list(range(int(arr_mon_nd.shape[1])))
                    m_list_tr = list(range(int(arr_mon_nd.shape[3])))
                else:
                    v_list_tr = [0]
                    m_list_tr = [0]
                for fn in ent["features"]:
                    fan_vm = (
                        arr_mon_nd.ndim == 4
                        and fn in _SPATIAL_FEATURES
                        and (len(v_list_tr) > 1 or len(m_list_tr) > 1)
                    )
                    max_welch_nfft = 0
                    if (
                        len(win_specs) > 1
                        and fn in ("welch_psd", "psd_raw", "spectral_centroid", "soft_peak_freq", "spectral_coherence", "band_coherence")
                    ):
                        for w0_p, w1_p in win_specs:
                            if t_arr_m is not None:
                                m_p = np.ones(arr_mon_nd.shape[0], dtype=bool)
                                if w0_p is not None:
                                    m_p &= t_arr_m >= float(w0_p)
                                if w1_p is not None:
                                    m_p &= t_arr_m < float(w1_p)
                                T_p = int(np.sum(m_p))
                            else:
                                T_p = int(arr_mon_nd.shape[0])
                            if T_p > 0:
                                eff_p, _ = resolve_welch_window(T_p, pipeline.welch_nperseg, pipeline.welch_noverlap)
                                if eff_p > max_welch_nfft:
                                    max_welch_nfft = eff_p
                    for w0, w1 in win_specs:
                        opt_d = _make_base_opts(fn, eff_fs, w0, w1)
                        if max_welch_nfft > 0:
                            opt_d["nfft"] = max_welch_nfft
                        if fan_vm:
                            for v_i in v_list_tr:
                                for m_i in m_list_tr:
                                    probe = cls(
                                        feature=fn,
                                        target_value=np.zeros(1, dtype=np.float64),
                                        monitor_idx=mon_idx,
                                        loss=loss,
                                        weight=_weight_for(fn),
                                        options=dict(opt_d),
                                        voi=int(v_i),
                                        mode=int(m_i),
                                    )
                                    val = probe.extract(arr_mon, times=t_arr_m)
                                    probe.target_value = np.ascontiguousarray(val, dtype=np.float64)
                                    out_targets.append(probe)
                        else:
                            probe = cls(
                                feature=fn,
                                target_value=np.zeros(1, dtype=np.float64),
                                monitor_idx=mon_idx,
                                loss=loss,
                                weight=_weight_for(fn),
                                options=opt_d,
                                voi=voi_arg,
                            )
                            val = probe.extract(arr_mon, times=t_arr_m)
                            probe.target_value = np.ascontiguousarray(val, dtype=np.float64)
                            out_targets.append(probe)
            return _apply_seq_weights(out_targets)

        # Flat x_obs mode
        x_flat = np.asarray(target, dtype=np.float64).ravel()
        if trace_shape is None:
            raise ValueError(
                "FeatureTarget.from_pipeline received a 1D/flat feature vector; pass trace_shape=(T, V, S, M)."
            )
        cursor = 0
        for ei, ent in enumerate(pipeline._entries):
            mon_idx = _resolve_mon_idx(ent["monitor"])
            vois = ent["voi_indices"]
            voi_arg = (
                None if vois is None else (int(vois[0]) if len(vois) == 1 else [int(v) for v in vois])
            )
            if isinstance(trace_shape, Mapping):
                sh = None
                for k in (ent["monitor"], mon_idx, str(mon_idx)):
                    if k in trace_shape:
                        sh = tuple(trace_shape[k])
                        break
                if sh is None:
                    raise KeyError(f"Monitor {ent['monitor']!r} missing from trace_shape mapping.")
            else:
                sh = tuple(trace_shape)
            if len(sh) == 4:
                T_tot, V_raw, S_raw, M_eff = sh
            elif len(sh) == 3:
                T_tot, V_raw, S_raw = sh
                M_eff = 1
            elif len(sh) == 2:
                T_tot, S_raw = sh
                V_raw, M_eff = 1, 1
            else:
                raise ValueError(f"Expected 2D..4D trace_shape, got {sh!r}.")
            v_indices = [int(v) for v in vois] if vois is not None else list(range(int(V_raw)))
            V_eff = len(v_indices)
            S_eff = _eff_space_count(pipeline.spatial_reduction, S_raw, pipeline.roi_indices)
            C_dim = V_eff * S_eff * M_eff
            n_pairs = (S_eff * (S_eff - 1) // 2) if S_eff >= 2 else 0

            t_arr_m = _resolve_times_for_monitor(times, ent["monitor"], mon_idx)
            eff_fs = _entry_fs(ei, ent, mon_idx, t_arr_m)
            fs_for_grid = float(eff_fs)
            if win_specs != [(None, None)]:
                if t_arr_m is None:
                    t_arr_m = np.arange(T_tot, dtype=np.float64) * (1000.0 / fs_for_grid)
                elif t_arr_m.shape[0] != T_tot:
                    raise ValueError(
                        f"FeatureTarget.from_pipeline times length ({t_arr_m.shape[0]}) "
                        f"does not match trace_shape time axis ({T_tot})."
                    )

            win_lengths: List[int] = []
            for w0, w1 in win_specs:
                if w0 is None and w1 is None:
                    win_lengths.append(T_tot)
                else:
                    m_t = np.ones(T_tot, dtype=bool)
                    if w0 is not None:
                        m_t &= t_arr_m >= float(w0)
                    if w1 is not None:
                        m_t &= t_arr_m < float(w1)
                    win_lengths.append(int(np.sum(m_t)))

            n_win = len(win_specs)
            for fn in ent["features"]:
                # Determine per-window output shape matching FeaturePipeline.transform layout
                n_f_per_win: Optional[List[int]] = None
                if fn in ("welch_psd", "psd_raw", "spectral_coherence"):
                    max_welch_nfft = 0
                    for T_w in win_lengths:
                        if T_w > 0:
                            eff_np_w, _ = resolve_welch_window(T_w, pipeline.welch_nperseg, pipeline.welch_noverlap)
                            if eff_np_w > max_welch_nfft:
                                max_welch_nfft = eff_np_w
                    n_f_per_win = []
                    for T_w in win_lengths:
                        if T_w <= 0:
                            n_f_per_win.append(0)
                            continue
                        eff_np, _ = resolve_welch_window(T_w, pipeline.welch_nperseg, pipeline.welch_noverlap)
                        eff_nfft = max(eff_np, max_welch_nfft) if len(win_specs) > 1 else eff_np
                        freqs_w = np.arange(eff_nfft // 2 + 1, dtype=np.float64) * (fs_for_grid / float(eff_nfft))
                        if fn == "psd_raw":
                            n_f_per_win.append(int(freqs_w.shape[0]))
                        else:
                            bmask = select_freq_band_mask(
                                freqs_w,
                                pipeline.lo if pipeline.has_band else None,
                                pipeline.hi if pipeline.has_band else None,
                            )
                            n_f_per_win.append(
                                int(np.sum(bmask)) if bmask is not None else int(freqs_w.shape[0])
                            )
                    max_n_f = max(n_f_per_win) if n_f_per_win else 0
                    if fn == "psd_raw":
                        per_win_shape: Tuple[int, ...] = (C_dim, max_n_f)
                    elif fn == "welch_psd":
                        per_win_shape = (max_n_f, C_dim)
                    else:  # spectral_coherence
                        per_win_shape = (max_n_f, V_eff, n_pairs, M_eff)
                elif fn == "temporal_moments":
                    per_win_shape = (5, C_dim)
                elif fn == "moments":
                    per_win_shape = (int(pipeline.order) + 1, C_dim)
                elif fn in ("fc_tril", "fc_fisher_z", "band_coherence"):
                    per_win_shape = (V_eff, n_pairs, M_eff)
                elif fn == "fc_eigenspectrum":
                    per_win_shape = (V_eff, S_eff, M_eff)
                elif fn in ("fc_summary", "fcd_summary"):
                    per_win_shape = (5, V_eff, M_eff)
                elif fn == "kuramoto_sync":
                    per_win_shape = (2, V_eff, M_eff)
                elif fn == "fc_sc_corr":
                    per_win_shape = (V_eff, M_eff)
                else:
                    per_win_shape = (C_dim,)

                per_win_size = int(np.prod(per_win_shape))
                chunk = x_flat[cursor : cursor + n_win * per_win_size]
                if chunk.size != n_win * per_win_size:
                    raise ValueError(
                        f"Feature vector x_obs ended early at cursor={cursor} while reading {fn!r}."
                    )
                cursor += n_win * per_win_size
                is_spatial = fn in _SPATIAL_FEATURES
                fan_vm = is_spatial and (V_eff > 1 or M_eff > 1)
                for wi, (w0, w1) in enumerate(win_specs):
                    w_slice = chunk[wi * per_win_size : (wi + 1) * per_win_size].reshape(per_win_shape)
                    opt_d = _make_base_opts(fn, eff_fs, w0, w1)
                    if (
                        len(win_specs) > 1
                        and fn in ("welch_psd", "psd_raw", "spectral_centroid", "soft_peak_freq", "spectral_coherence", "band_coherence")
                    ):
                        max_nfft_fl = 0
                        for T_w_fl in win_lengths:
                            if T_w_fl > 0:
                                eff_fl, _ = resolve_welch_window(T_w_fl, pipeline.welch_nperseg, pipeline.welch_noverlap)
                                if eff_fl > max_nfft_fl:
                                    max_nfft_fl = eff_fl
                        if max_nfft_fl > 0:
                            opt_d["nfft"] = max_nfft_fl
                    if is_spatial:
                        vm_pairs = (
                            [(vp, v_indices[vp], mi) for vp in range(V_eff) for mi in range(M_eff)]
                            if fan_vm
                            else [(0, None, None)]
                        )
                        for vp, v_t, m_t in vm_pairs:
                            mi_idx = 0 if m_t is None else m_t
                            if fn == "spectral_coherence":
                                nf_w = n_f_per_win[wi] if n_f_per_win is not None else w_slice.shape[0]
                                tgt_val = w_slice[:nf_w, vp, :, mi_idx]
                            elif fn in ("fc_tril", "fc_fisher_z", "band_coherence", "fc_eigenspectrum"):
                                tgt_val = w_slice[vp, :, mi_idx]
                            elif fn in ("fc_summary", "fcd_summary", "kuramoto_sync"):
                                tgt_val = w_slice[:, vp, mi_idx]
                            elif fn == "fc_sc_corr":
                                tgt_val = np.array([w_slice[vp, mi_idx]], dtype=np.float64)
                            else:
                                tgt_val = w_slice
                            out_targets.append(
                                cls(
                                    feature=fn,
                                    target_value=np.ascontiguousarray(tgt_val, dtype=np.float64),
                                    monitor_idx=mon_idx,
                                    loss=loss,
                                    weight=_weight_for(fn),
                                    options=dict(opt_d),
                                    voi=(int(v_t) if fan_vm else voi_arg),
                                    mode=(int(m_t) if fan_vm else None),
                                )
                            )
                    else:
                        if fn == "psd_raw":
                            nf_w = n_f_per_win[wi] if n_f_per_win is not None else w_slice.shape[1]
                            tgt_val = w_slice[:, :nf_w].T  # pipeline packs (C, max_n_f); FeatureTarget uses (n_f, C)
                        elif fn == "welch_psd":
                            nf_w = n_f_per_win[wi] if n_f_per_win is not None else w_slice.shape[0]
                            tgt_val = w_slice[:nf_w, :]
                        else:
                            tgt_val = w_slice
                        out_targets.append(
                            cls(
                                feature=fn,
                                target_value=np.ascontiguousarray(tgt_val, dtype=np.float64),
                                monitor_idx=mon_idx,
                                loss=loss,
                                weight=_weight_for(fn),
                                options=opt_d,
                                voi=voi_arg,
                            )
                        )

        if cursor != x_flat.size:
            raise ValueError(
                f"Feature vector length mismatch: consumed {cursor} elements, expected {x_flat.size}."
            )
        return _apply_seq_weights(out_targets)

    def _tvb_visual_block_(self):
        """Return a declarative VisualBlock diagram for rich Jupyter display."""
        arr = np.asarray(self.target_value)
        details: Dict[str, Any] = {
            "feature": self.feature,
            "loss": self.loss,
            "weight": format_value(self.weight),
            "monitor_idx": self.monitor_idx,
            "target_shape": str(arr.shape),
        }
        if self.voi is not None:
            details["voi"] = format_value(self.voi)
        if self.voi_weights is not None:
            details["voi_weights"] = format_value(self.voi_weights)
        if self.mode is not None:
            details["mode"] = self.mode
        if self.options:
            details["options"] = format_value(self.options)
        return VisualBlock(
            "single",
            (),
            names=f"FeatureTarget({self.feature})",
            subtitles=f"{self.loss}, {arr.shape}, mon={self.monitor_idx}",
            details=details,
            status="neutral",
        )


@dataclass
class CustomTarget(BaseTarget):
    """User-supplied differentiable loss ``fn(data_f64) -> (loss, grad_f64)``."""

    fn: Callable[[np.ndarray], Tuple[float, np.ndarray]]
    monitor_idx: int = 0
    weight: float = 1.0

    def loss_and_cotangent(
        self, times: np.ndarray, data: np.ndarray, *, compute_grad: bool = True
    ) -> Tuple[float, Optional[np.ndarray]]:
        y = np.ascontiguousarray(data, dtype=np.float64)
        if y.shape[0] == 0:
            raise ValueError(
                "CustomTarget received 0 post-burn samples; reduce burn_in or increase simulation_length."
            )
        l_val, g = self.fn(y)
        if not compute_grad:
            return float(self.weight) * float(l_val), None
        g_arr = np.asarray(g, dtype=np.float64)
        if g_arr.shape != y.shape:
            raise ValueError(
                f"CustomTarget gradient shape {g_arr.shape} != monitor data shape {y.shape}"
            )
        if not np.all(np.isfinite(g_arr)):
            raise ValueError("CustomTarget gradient contains non-finite values")
        cot = np.ascontiguousarray(float(self.weight) * g_arr, dtype=np.float32)
        return float(self.weight) * float(l_val), cot

    def _tvb_visual_block_(self):
        """Return a declarative VisualBlock diagram for rich Jupyter display."""
        fn_name = getattr(self.fn, "__name__", type(self.fn).__name__)
        details: Dict[str, Any] = {
            "fn": fn_name,
            "monitor_idx": self.monitor_idx,
            "weight": format_value(self.weight),
        }
        return VisualBlock(
            "single",
            (),
            names=f"CustomTarget({fn_name})",
            subtitles=f"mon={self.monitor_idx}, w={format_value(self.weight)}",
            details=details,
            status="neutral",
        )


def fcd_quantile_length(
    n_steps: int = 0,
    dt: float = 1.0,
    period: float = 1.0,
    win_samples: int = 1,
    step_samples: int = 1,
    *,
    burn_in_steps: int = 0,
    n_quantiles: int = 20,
    n_samples: Optional[int] = None,
) -> int:
    """Return expected flattened FCD quantile vector length for given window settings.

    Pass ``n_samples`` directly when you already know the post-burn emitted sample count
    (e.g. ``n_tr_post``) instead of ``(n_steps, dt, period)``.
    """
    if n_samples is not None:
        n_emit = max(0, int(n_samples))
    else:
        total_ms = max(0, int(n_steps) - int(burn_in_steps)) * float(dt)
        n_emit = int(round(total_ms / float(period)))
    n_win = max(0, (n_emit - int(win_samples)) // max(1, int(step_samples)) + 1)
    n_pairs = n_win * (n_win - 1) // 2
    return min(int(n_quantiles), n_pairs) if n_pairs > 0 else int(n_quantiles)


def _extract_fc_matrix(data: np.ndarray, voi: Optional[int] = 0, mode: int = 0) -> np.ndarray:
    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim == 4:
        arr = arr[:, 0 if voi is None else int(voi), :, int(mode)]
    elif arr.ndim == 3:
        arr = arr[:, 0 if voi is None else int(voi), :]
    centered = arr - arr.mean(axis=0, keepdims=True)
    norms = np.maximum(np.sqrt(np.sum(centered * centered, axis=0, keepdims=True)), 1e-12)
    z = centered / norms
    return z.T @ z


def _fc_pearson_loss(
    emp_fc: np.ndarray,
    data: np.ndarray,
    *,
    voi: Optional[int] = 0,
    mode: int = 0,
    compute_grad: bool = True,
):
    arr = np.asarray(data, dtype=np.float64)
    shape_orig = arr.shape
    if arr.ndim == 4:
        ts = arr[:, 0 if voi is None else int(voi), :, int(mode)]
    elif arr.ndim == 3:
        ts = arr[:, 0 if voi is None else int(voi), :]
    else:
        ts = arr
    n_t, n_n = ts.shape
    iu = np.triu_indices(n_n, k=1)
    centered = ts - ts.mean(axis=0, keepdims=True)
    norms = np.maximum(np.sqrt(np.sum(centered * centered, axis=0)), 1e-12)
    z = centered / norms[None, :]
    sim_fc = z.T @ z
    x = sim_fc[iu]
    y = np.asarray(emp_fc, dtype=np.float64)[iu]
    xc = x - x.mean()
    yc = y - y.mean()
    sx = max(float(np.sqrt(np.sum(xc * xc))), 1e-12)
    sy = max(float(np.sqrt(np.sum(yc * yc))), 1e-12)
    r = float(np.sum(xc * yc) / (sx * sy))
    loss = 1.0 - r
    if not compute_grad:
        return loss, None
    dr_dx = (yc / (sx * sy)) - (r / (sx * sx)) * xc
    dL_dC = np.zeros((n_n, n_n), dtype=np.float64)
    dL_dC[iu] = -dr_dx
    dL_dC = dL_dC + dL_dC.T
    # dC/dz * dz/dcentered (dL_dC is already symmetrized with zero diagonal)
    dL_dz = z @ dL_dC
    dot_zz = np.sum(dL_dz * z, axis=0, keepdims=True)
    dL_dc = (dL_dz - z * dot_zz) / norms[None, :]
    dL_dts = dL_dc - dL_dc.mean(axis=0, keepdims=True)
    grad = np.zeros(shape_orig, dtype=np.float64)
    if arr.ndim == 4:
        grad[:, 0 if voi is None else int(voi), :, int(mode)] = dL_dts
    elif arr.ndim == 3:
        grad[:, 0 if voi is None else int(voi), :] = dL_dts
    else:
        grad = dL_dts
    return loss, grad


def _resolve_burn_in_samples(
    burn_in: int,
    burn_in_samples: Optional[int],
    burn_in_ms: Optional[float],
    *,
    fs: Optional[float] = None,
    fn_name: str,
) -> int:
    n_args = (
        int(burn_in != 0)
        + int(burn_in_samples is not None)
        + int(burn_in_ms is not None)
    )
    if n_args > 1:
        raise ValueError(
            f"{fn_name}: specify at most one of burn_in, burn_in_samples, or burn_in_ms."
        )
    if burn_in_ms is not None:
        ms_val = float(burn_in_ms)
        if ms_val < 0.0:
            raise ValueError(f"{fn_name}: burn_in_ms must be >= 0, got {burn_in_ms!r}.")
        if fs is None:
            if ms_val == 0.0:
                return 0
            raise ValueError(
                f"{fn_name} operates on monitor output samples; pass burn_in_samples= (or fs= with burn_in_ms=)."
            )
        return int(round(ms_val * float(fs) / 1000.0))
    raw = int(burn_in_samples) if burn_in_samples is not None else int(burn_in)
    if raw < 0:
        raise ValueError(f"{fn_name}: burn-in samples must be >= 0, got {raw}.")
    return raw


def _resolve_burn_in_ms(
    burn_in: int,
    burn_in_samples: Optional[int],
    burn_in_ms: Optional[float],
    *,
    fn_name: str,
) -> float:
    n_args = (
        int(burn_in != 0)
        + int(burn_in_samples is not None)
        + int(burn_in_ms is not None)
    )
    if n_args > 1:
        raise ValueError(
            f"{fn_name}: specify at most one of burn_in, burn_in_samples, or burn_in_ms."
        )
    if burn_in_samples is not None:
        if int(burn_in_samples) == 0:
            return 0.0
        raise ValueError(
            f"{fn_name} uses milliseconds ('t_start'); pass burn_in_ms= instead of burn_in_samples=."
        )
    if burn_in_ms is not None:
        ms_val = float(burn_in_ms)
        if ms_val < 0.0:
            raise ValueError(f"{fn_name}: burn_in_ms must be >= 0, got {burn_in_ms!r}.")
        return ms_val
    if burn_in > 0:
        warnings.warn(
            f"{fn_name}(burn_in=...) interprets burn_in as milliseconds (t_start). "
            "Pass burn_in_ms= explicitly to silence this warning.",
            FutureWarning,
            stacklevel=3,
        )
    if burn_in < 0:
        raise ValueError(f"{fn_name}: burn_in must be >= 0, got {burn_in!r}.")
    return float(burn_in)


def FCPearsonTarget(
    emp_fc: Optional[np.ndarray] = None,
    *,
    target_fc: Optional[np.ndarray] = None,
    monitor_idx: int = 0,
    weight: float = 1.0,
    voi: Optional[int] = 0,
    mode: int = 0,
    burn_in: int = 0,
    burn_in_samples: Optional[int] = None,
    burn_in_ms: Optional[float] = None,
    fs: Optional[float] = None,
) -> CustomTarget:
    """Convenience target minimizing ``1 - Pearson(sim_FC, emp_FC)``.

    Accepts either ``emp_fc`` (positional or keyword) or alias ``target_fc``.
    ``burn_in`` / ``burn_in_samples`` are in monitor output samples (or pass
    ``burn_in_ms`` together with ``fs``).
    """
    raw = emp_fc if emp_fc is not None else target_fc
    if raw is None:
        raise ValueError("FCPearsonTarget requires emp_fc (or alias target_fc).")
    emp = np.asarray(raw, dtype=np.float64)
    b = _resolve_burn_in_samples(
        burn_in, burn_in_samples, burn_in_ms, fs=fs, fn_name="FCPearsonTarget"
    )

    def _fn(y: np.ndarray):
        if b == 0:
            return _fc_pearson_loss(emp, y, voi=voi, mode=mode, compute_grad=True)
        if b >= y.shape[0]:
            raise ValueError(
                f"FCPearsonTarget: burn_in_samples={b} >= simulated length T={y.shape[0]}."
            )
        loss, g_sub = _fc_pearson_loss(emp, y[b:], voi=voi, mode=mode, compute_grad=True)
        g_full = np.zeros_like(y, dtype=np.float64)
        g_full[b:] = g_sub
        return loss, g_full

    _fn.__name__ = "fc_pearson"
    tgt_obj = CustomTarget(fn=_fn, monitor_idx=monitor_idx, weight=weight)

    def _cpp_spec_builder(mon_times: Optional[np.ndarray]) -> Optional[Any]:
        if isinstance(voi, (bool, np.bool_)) or isinstance(mode, (bool, np.bool_)):
            return None
        voi_eff = 0 if voi is None else int(voi)
        if voi_eff < 0 or not math.isfinite(float(tgt_obj.weight)):
            return None
        if emp.ndim != 2 or emp.shape[0] < 2 or emp.shape[0] != emp.shape[1]:
            return None
        if not np.all(np.isfinite(emp)) or not np.allclose(emp, emp.T, rtol=1e-12, atol=1e-12):
            return None
        t_start: Optional[float] = None
        if b > 0:
            if mon_times is None:
                return None
            t_arr = np.asarray(mon_times, dtype=np.float64).ravel()
            if t_arr.size <= b or not np.all(np.isfinite(t_arr)) or not np.all(np.diff(t_arr) > 0.0):
                return None
            t_start = float(t_arr[b])
        emp_tril = np.ascontiguousarray(emp[np.tril_indices(emp.shape[0], k=-1)], dtype=np.float64)
        return _cpp_fit.FeatureTargetSpec(
            feature="fc_tril",
            target_value=emp_tril,
            target_shape=list(emp_tril.shape),
            monitor_idx=int(tgt_obj.monitor_idx),
            loss=_cpp_fit.LossKind.Pearson,
            weight=float(tgt_obj.weight),
            options=_cpp_fit.FeatureOptions(t_start=t_start, loss_eps=1e-12),
            voi_indices=[voi_eff],
            mode=int(mode),
        )

    tgt_obj._cpp_spec_builder = _cpp_spec_builder
    return tgt_obj


def FCMSETarget(
    emp_fc: Optional[np.ndarray] = None,
    *,
    target_fc: Optional[np.ndarray] = None,
    monitor_idx: int = 0,
    weight: float = 1.0,
    voi: Optional[int] = 0,
    mode: int = 0,
    burn_in: int = 0,
    burn_in_samples: Optional[int] = None,
    burn_in_ms: Optional[float] = None,
) -> FeatureTarget:
    """Convenience target minimizing MSE between simulated and empirical FC.

    Accepts either ``emp_fc`` (positional or keyword) or alias ``target_fc``.
    Prefer explicit ``burn_in_ms`` (mapped to ``t_start`` on C++ ``FeatureOptions``);
    legacy ``burn_in`` is also interpreted as milliseconds.
    """
    raw = emp_fc if emp_fc is not None else target_fc
    if raw is None:
        raise ValueError("FCMSETarget requires emp_fc (or alias target_fc).")
    eff_ms = _resolve_burn_in_ms(
        burn_in, burn_in_samples, burn_in_ms, fn_name="FCMSETarget"
    )
    opts = {"t_start": eff_ms} if eff_ms > 0.0 else {}
    return FeatureTarget(
        feature="fc",
        target_value=np.asarray(raw, dtype=np.float64),
        monitor_idx=monitor_idx,
        loss="mse",
        weight=weight,
        options=opts,
        voi=voi,
        mode=mode,
    )


def ECTarget(
    emp_ec: np.ndarray,
    *,
    lag: int = 1,
    monitor_idx: int = 0,
    weight: float = 1.0,
    voi: Optional[int] = 0,
    mode: int = 0,
    burn_in: int = 0,
    burn_in_samples: Optional[int] = None,
    burn_in_ms: Optional[float] = None,
    fs: Optional[float] = None,
) -> CustomTarget:
    """Convenience target minimizing MSE on lag-``k`` cross-covariance (EC proxy)."""
    emp = np.asarray(emp_ec, dtype=np.float64)
    k = int(max(1, lag))
    b = _resolve_burn_in_samples(
        burn_in, burn_in_samples, burn_in_ms, fs=fs, fn_name="ECTarget"
    )

    def _fn(y: np.ndarray):
        arr = np.asarray(y, dtype=np.float64)
        if b > 0 and b >= arr.shape[0]:
            raise ValueError(
                f"ECTarget: burn_in_samples={b} >= simulated length T={arr.shape[0]}."
            )
        sub = arr[b:] if b > 0 else arr
        if sub.shape[0] <= k:
            raise ValueError(
                f"ECTarget: effective length T - burn_in_samples={sub.shape[0]} "
                f"(T={arr.shape[0]}, burn_in_samples={b}) must be > lag={k}."
            )
        if sub.ndim == 4:
            ts = sub[:, 0 if voi is None else int(voi), :, int(mode)]
        elif sub.ndim == 3:
            ts = sub[:, 0 if voi is None else int(voi), :]
        else:
            ts = sub
        c = ts - ts.mean(axis=0, keepdims=True)
        n_lag = c.shape[0] - k
        ec = (c[:-k].T @ c[k:]) / float(n_lag)
        diff = ec - emp
        loss = float(np.mean(diff * diff))
        dL_dec = (2.0 / float(diff.size)) * diff / float(n_lag)
        dL_dc = np.zeros_like(c)
        dL_dc[:-k] += c[k:] @ dL_dec.T
        dL_dc[k:] += c[:-k] @ dL_dec
        dL_dts = dL_dc - dL_dc.mean(axis=0, keepdims=True)
        grad_sub = np.zeros_like(sub)
        if sub.ndim == 4:
            grad_sub[:, 0 if voi is None else int(voi), :, int(mode)] = dL_dts
        elif sub.ndim == 3:
            grad_sub[:, 0 if voi is None else int(voi), :] = dL_dts
        else:
            grad_sub = dL_dts
        if b > 0:
            grad = np.zeros_like(arr)
            grad[b:] = grad_sub
            return loss, grad
        return loss, grad_sub

    _fn.__name__ = f"ec_lag{k}"
    return CustomTarget(fn=_fn, monitor_idx=monitor_idx, weight=weight)


def _extract_2d_slice(data: np.ndarray, voi: Optional[int], mode: int) -> np.ndarray:
    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim == 4:
        return arr[:, 0 if voi is None else int(voi), :, int(mode)]
    if arr.ndim == 3:
        return arr[:, 0 if voi is None else int(voi), :]
    return arr


def _scatter_2d_grad(
    grad_2d: np.ndarray, orig_shape: Tuple[int, ...], voi: Optional[int], mode: int
) -> np.ndarray:
    if len(orig_shape) == 4:
        g = np.zeros(orig_shape, dtype=np.float64)
        g[:, 0 if voi is None else int(voi), :, int(mode)] = grad_2d
        return g
    if len(orig_shape) == 3:
        g = np.zeros(orig_shape, dtype=np.float64)
        g[:, 0 if voi is None else int(voi), :] = grad_2d
        return g
    return grad_2d


def GMFATarget(
    emp_gmfa: np.ndarray,
    *,
    monitor_idx: int = 0,
    baseline_window: Optional[Tuple[int, int]] = None,
    weight: float = 1.0,
    voi: Optional[int] = 0,
    mode: int = 0,
    eps: float = 1e-12,
) -> CustomTarget:
    """Differentiable Global Mean Field Amplitude target with exact analytic VJP.

    Computes ``GMFA(t) = sqrt(mean_s((x_bc(t, s) - mean_s(x_bc(t, s)))^2) + eps)``
    with optional baseline subtraction over ``baseline_window=(b0, b1)`` samples.
    """
    emp = np.asarray(emp_gmfa, dtype=np.float64).ravel()
    if emp.size == 0 or not np.all(np.isfinite(emp)):
        raise ValueError("GMFATarget requires a non-empty finite target array.")
    bw = (int(baseline_window[0]), int(baseline_window[1])) if baseline_window is not None else None
    eps_f = max(float(eps), 1e-24)

    def _fn(y: np.ndarray) -> Tuple[float, np.ndarray]:
        arr = np.asarray(y, dtype=np.float64)
        ts = _extract_2d_slice(arr, voi, mode)
        if bw is not None:
            b0, b1 = bw
            if not (0 <= b0 < b1 <= ts.shape[0]):
                raise ValueError(
                    f"baseline_window=({b0}, {b1}) out of bounds for T={ts.shape[0]}."
                )
            ts_bc = ts - np.mean(ts[b0:b1], axis=0, keepdims=True)
        else:
            ts_bc = ts
        n_t, n_s = ts_bc.shape
        if emp.size != n_t:
            raise ValueError(f"GMFATarget length mismatch: simulated T={n_t} vs target {emp.size}")
        centered = ts_bc - np.mean(ts_bc, axis=1, keepdims=True)
        gmfa = np.sqrt(np.mean(centered * centered, axis=1) + eps_f)
        diff = gmfa - emp
        loss = float(np.mean(diff * diff))
        d_gmfa = (2.0 / float(n_t)) * diff
        d_cent = (d_gmfa / (float(n_s) * gmfa))[:, None] * centered
        d_bc = d_cent - np.mean(d_cent, axis=1, keepdims=True)
        if bw is not None:
            b0, b1 = bw
            d_ts = d_bc.copy()
            d_ts[b0:b1] -= np.sum(d_bc, axis=0) / float(max(1, b1 - b0))
        else:
            d_ts = d_bc
        return loss, _scatter_2d_grad(d_ts, arr.shape, voi, mode)

    _fn.__name__ = "gmfa"
    return CustomTarget(fn=_fn, monitor_idx=monitor_idx, weight=weight)


def _welch_psd_windows(n_t: int, nperseg: Optional[int], noverlap: Optional[int]) -> Tuple[int, List[int]]:
    n_seg = n_t if nperseg is None else min(max(1, int(nperseg)), n_t)
    if n_seg == n_t:
        return n_seg, [0]
    n_ov = (n_seg // 2) if noverlap is None else min(max(0, int(noverlap)), n_seg - 1)
    step = max(1, n_seg - n_ov)
    return n_seg, list(range(0, n_t - n_seg + 1, step))


def _per_roi_pearson_loss_and_grad(x: np.ndarray, target: np.ndarray) -> Tuple[float, np.ndarray]:
    n_roi = x.shape[1]
    tgt = np.broadcast_to(target[:, None] if target.ndim == 1 else target, x.shape)
    xc = x - np.mean(x, axis=0, keepdims=True)
    yc = tgt - np.mean(tgt, axis=0, keepdims=True)
    sx = np.maximum(np.sqrt(np.sum(xc * xc, axis=0)), 1e-12)
    sy = np.maximum(np.sqrt(np.sum(yc * yc, axis=0)), 1e-12)
    r = np.sum(xc * yc, axis=0) / (sx * sy)
    loss = float(1.0 - np.mean(r))
    dr_dx = (yc / (sx * sy)[None, :]) - (r / (sx * sx))[None, :] * xc
    return loss, (-1.0 / float(n_roi)) * dr_dx


def _interp_target_psd(
    tgt: np.ndarray,
    tgt_freqs: np.ndarray,
    sim_freqs: np.ndarray,
) -> np.ndarray:
    if tgt.ndim == 1:
        return np.interp(sim_freqs, tgt_freqs, tgt)
    return np.column_stack(
        [np.interp(sim_freqs, tgt_freqs, tgt[:, col]) for col in range(tgt.shape[1])]
    )


def _align_psd_target(
    tgt: np.ndarray,
    tgt_freqs: Optional[np.ndarray],
    sim_freqs: np.ndarray,
    *,
    n_t: int,
    n_seg: int,
    fs_f: float,
    lo: Optional[float],
    hi: Optional[float],
) -> np.ndarray:
    if tgt_freqs is not None:
        return _interp_target_psd(tgt, tgt_freqs, sim_freqs)
    if tgt.shape[0] != sim_freqs.size:
        df = float(sim_freqs[1] - sim_freqs[0]) if sim_freqs.size > 1 else fs_f
        raise ValueError(
            f"PSDPearsonTarget frequency bin mismatch: simulated {sim_freqs.size} vs target {tgt.shape[0]} "
            f"(n_t={n_t}, n_seg={n_seg}, fs={fs_f}, df={df:.6g}, lo={lo}, hi={hi}). "
            "Pass target_freqs= to linearly interpolate target_psd onto the simulated Welch grid."
        )
    return tgt


def _normalize_voi_combination(
    voi: Optional[Union[int, Sequence[int]]],
    voi_weights: Optional[Sequence[float]],
    fn_name: str,
) -> Tuple[Tuple[Optional[int], ...], Tuple[float, ...]]:
    if voi is None:
        voi_tuple: Tuple[Optional[int], ...] = (None,)
    elif isinstance(voi, (bool, np.bool_)):
        raise ValueError(f"{fn_name}: voi cannot be bool, got {voi!r}.")
    elif isinstance(voi, (int, np.integer)):
        voi_tuple = (int(voi),)
    elif isinstance(voi, Sequence) and not isinstance(voi, (str, bytes)):
        items = list(voi)
        if not items:
            raise ValueError(f"{fn_name}: voi sequence must be non-empty.")
        parsed = []
        for v in items:
            if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)):
                raise ValueError(f"{fn_name}: voi entries must be integers, got {v!r}.")
            parsed.append(int(v))
        voi_tuple = tuple(parsed)
    else:
        raise ValueError(f"{fn_name}: unsupported voi={voi!r}.")

    if voi_weights is None:
        return voi_tuple, (1.0,) * len(voi_tuple)
    w_arr = np.asarray(voi_weights, dtype=np.float64)
    if w_arr.ndim != 1 or w_arr.size != len(voi_tuple):
        raise ValueError(
            f"{fn_name}: voi_weights must be a 1-D sequence of length {len(voi_tuple)}, "
            f"got shape {w_arr.shape}."
        )
    if not np.all(np.isfinite(w_arr)):
        raise ValueError(f"{fn_name}: voi_weights must contain only finite values.")
    return voi_tuple, tuple(float(w) for w in w_arr)


def PSDPearsonTarget(
    target_psd: np.ndarray,
    *,
    target_freqs: Optional[np.ndarray] = None,
    fs: float,
    lo: Optional[float] = None,
    hi: Optional[float] = None,
    nperseg: Optional[int] = None,
    noverlap: Optional[int] = None,
    log_psd: bool = False,
    log_eps: float = 1e-12,
    monitor_idx: int = 0,
    weight: float = 1.0,
    voi: Optional[Union[int, Sequence[int]]] = 0,
    voi_weights: Optional[Sequence[float]] = None,
    mode: int = 0,
    burn_in: int = 0,
    burn_in_samples: Optional[int] = None,
    burn_in_ms: Optional[float] = None,
) -> CustomTarget:
    """Per-ROI mean Welch-PSD Pearson correlation target: ``1 - mean_i r(PSD_i, target_i)``.

    Avoids global-flatten amplitude dominance across ROIs (e.g. Cauchy PSD templates).
    ``target_psd`` may be 1D ``(n_freq,)`` (shared template) or 2D ``(n_freq, n_roi)``.
    When ``target_freqs`` is supplied, linearly interpolates ``target_psd`` onto the
    simulated Welch frequency grid inside ``[lo, hi]``.

    Pass a sequence of VOI indices in ``voi`` together with matching ``voi_weights``
    to score a linear combination of state variables (e.g. bipolar EEG/MEG dipole
    ``voi=(1, 2), voi_weights=(1.0, -1.0)`` for ``y1 - y2``) with exact adjoint VJP.
    """
    voi_tuple, weights_tuple = _normalize_voi_combination(
        voi, voi_weights, "PSDPearsonTarget"
    )
    tgt = np.asarray(target_psd, dtype=np.float64)
    if tgt.ndim not in (1, 2) or tgt.size == 0 or not np.all(np.isfinite(tgt)):
        raise ValueError("PSDPearsonTarget requires a finite 1D or 2D target_psd array.")
    tgt_f: Optional[np.ndarray] = None
    if target_freqs is not None:
        tgt_f = np.asarray(target_freqs, dtype=np.float64).ravel()
        if tgt_f.size != tgt.shape[0] or not np.all(np.isfinite(tgt_f)):
            raise ValueError(
                f"PSDPearsonTarget target_freqs must be finite 1D matching target_psd.shape[0]={tgt.shape[0]}."
            )
        if tgt_f.size > 1:
            order = np.argsort(tgt_f, kind="mergesort")
            tgt_f_sorted = tgt_f[order]
            if np.any(np.diff(tgt_f_sorted) == 0.0):
                raise ValueError("PSDPearsonTarget target_freqs must not contain duplicate values.")
            if not np.array_equal(order, np.arange(tgt_f.size)):
                tgt_f = tgt_f_sorted
                tgt = tgt[order] if tgt.ndim == 1 else tgt[order, :]
    fs_f = float(fs)
    if not (math.isfinite(fs_f) and fs_f > 0.0):
        raise ValueError(f"PSDPearsonTarget requires positive finite fs, got {fs!r}")
    b = _resolve_burn_in_samples(
        burn_in, burn_in_samples, burn_in_ms, fs=fs_f, fn_name="PSDPearsonTarget"
    )
    warned_flags = [False, False]  # [nperseg_clamp, freq_oob]

    def _fn(y: np.ndarray) -> Tuple[float, np.ndarray]:
        arr = np.asarray(y, dtype=np.float64)
        if b > 0 and b >= arr.shape[0]:
            raise ValueError(
                f"PSDPearsonTarget: burn_in_samples={b} >= simulated length T={arr.shape[0]}."
            )
        sub = arr[b:] if b > 0 else arr
        if sub.ndim in (3, 4):
            n_voi = int(sub.shape[1])
            for v_k in voi_tuple:
                v_eff = 0 if v_k is None else int(v_k)
                if v_eff < -n_voi or v_eff >= n_voi:
                    raise ValueError(
                        f"PSDPearsonTarget: voi index {v_k} out of bounds for axis size {n_voi}."
                    )
        if len(voi_tuple) == 1 and weights_tuple[0] == 1.0:
            ts = _extract_2d_slice(sub, voi_tuple[0], mode)
        else:
            ts = np.zeros_like(_extract_2d_slice(sub, voi_tuple[0], mode), dtype=np.float64)
            for v_k, w_k in zip(voi_tuple, weights_tuple):
                if w_k != 0.0:
                    ts = ts + w_k * _extract_2d_slice(sub, v_k, mode)
        n_t, _ = ts.shape
        if nperseg is not None and n_t < int(nperseg) and not warned_flags[0]:
            warned_flags[0] = True
            warnings.warn(
                f"PSDPearsonTarget: nperseg={int(nperseg)} clamped to n_t={n_t}.",
                UserWarning,
                stacklevel=2,
            )
        n_seg, starts = _welch_psd_windows(n_t, nperseg, noverlap)
        # Periodic Hann window matches scipy.signal.welch(fftbins=True) and C++ welch_psd.
        win = np.hanning(n_seg + 1)[:-1] if n_seg > 1 else np.ones(1, dtype=np.float64)
        sc = 1.0 / max(fs_f * float(np.sum(win * win)), 1e-30)
        n_win = len(starts)
        is_even = (n_seg % 2) == 0
        onesided = np.full(n_seg // 2 + 1, 2.0, dtype=np.float64)
        onesided[0] = 1.0
        if is_even and onesided.size > 1:
            onesided[-1] = 1.0

        ffts = []
        psd = np.zeros((n_seg // 2 + 1, ts.shape[1]), dtype=np.float64)
        for s0 in starts:
            seg_c = ts[s0 : s0 + n_seg] - np.mean(ts[s0 : s0 + n_seg], axis=0, keepdims=True)
            xf = np.fft.rfft(seg_c * win[:, None], axis=0)
            ffts.append(xf)
            psd += (xf.real * xf.real + xf.imag * xf.imag) * (sc * onesided[:, None])
        psd *= 1.0 / float(n_win)

        freqs = np.fft.rfftfreq(n_seg, d=1.0 / fs_f)
        fmask = np.ones(freqs.size, dtype=bool)
        if lo is not None:
            fmask &= freqs >= float(lo)
        if hi is not None:
            fmask &= freqs <= float(hi)
        if not np.any(fmask):
            raise ValueError("PSDPearsonTarget frequency band [lo, hi] selected 0 bins.")

        vals = np.log(np.maximum(psd, log_eps)) if log_psd else psd
        sel = vals[fmask, :]
        sim_f = freqs[fmask]
        if tgt_f is not None and not warned_flags[1] and (sim_f[0] < tgt_f[0] or sim_f[-1] > tgt_f[-1]):
            warned_flags[1] = True
            warnings.warn(
                f"PSDPearsonTarget: simulated frequency band [{sim_f[0]:.4g}, {sim_f[-1]:.4g}] Hz "
                f"extends outside target_freqs [{tgt_f[0]:.4g}, {tgt_f[-1]:.4g}] Hz; clamping endpoints.",
                UserWarning,
                stacklevel=2,
            )
        tgt_eff = _align_psd_target(
            tgt, tgt_f, sim_f, n_t=n_t, n_seg=n_seg, fs_f=fs_f, lo=lo, hi=hi
        )
        loss, d_sel = _per_roi_pearson_loss_and_grad(sel, tgt_eff)
        d_val = np.zeros_like(vals)
        d_val[fmask, :] = d_sel
        d_psd = (d_val / np.maximum(psd, log_eps)) * (psd > log_eps) if log_psd else d_val
        w_bin = d_psd * ((sc / float(n_win)) * onesided[:, None])

        d_ts = np.zeros_like(ts)
        for s0, xf in zip(starts, ffts):
            g_spec = w_bin * xf
            g_spec[0, :] *= 2.0
            if is_even and g_spec.shape[0] > 1:
                g_spec[-1, :] *= 2.0
            g_seg = np.fft.irfft(g_spec, n=n_seg, axis=0) * float(n_seg) * win[:, None]
            d_ts[s0 : s0 + n_seg] += g_seg - np.mean(g_seg, axis=0, keepdims=True)

        if len(voi_tuple) == 1 and weights_tuple[0] == 1.0:
            g_sub = _scatter_2d_grad(d_ts, sub.shape, voi_tuple[0], mode)
        else:
            g_sub = np.zeros(sub.shape, dtype=np.float64)
            for v_k, w_k in zip(voi_tuple, weights_tuple):
                if w_k != 0.0:
                    g_sub += w_k * _scatter_2d_grad(d_ts, sub.shape, v_k, mode)
        if b > 0:
            g_full = np.zeros_like(arr)
            g_full[b:] = g_sub
            return loss, g_full
        return loss, g_sub

    _fn.__name__ = "psd_pearson"
    tgt_obj = CustomTarget(fn=_fn, monitor_idx=monitor_idx, weight=weight)
    if not log_psd:
        def _cpp_spec_builder(mon_times: Optional[np.ndarray]) -> Optional[Any]:
            if isinstance(mode, (bool, np.bool_)) or not math.isfinite(float(tgt_obj.weight)):
                return None
            if any(v is not None and int(v) < 0 for v in voi_tuple):
                return None
            if mon_times is None:
                return None
            t_arr = np.asarray(mon_times, dtype=np.float64).ravel()
            if t_arr.size <= b or not np.all(np.isfinite(t_arr)):
                return None
            if b > 0 and not np.all(np.diff(t_arr) > 0.0):
                return None
            n_t = int(t_arr.size) - b
            if n_t < 2:
                return None
            if nperseg is not None and n_t < int(nperseg):
                return None
            n_seg, _ = _welch_psd_windows(n_t, nperseg, noverlap)
            if n_seg < 2:
                return None
            freqs = np.fft.rfftfreq(n_seg, d=1.0 / fs_f)
            fmask = np.ones(freqs.size, dtype=bool)
            if lo is not None:
                fmask &= freqs >= float(lo)
            if hi is not None:
                fmask &= freqs <= float(hi)
            if np.count_nonzero(fmask) < 2:
                return None
            sim_f = freqs[fmask]
            try:
                tgt_eff = _align_psd_target(
                    tgt, tgt_f, sim_f, n_t=n_t, n_seg=n_seg, fs_f=fs_f, lo=lo, hi=hi
                )
            except ValueError:
                return None
            if tgt_f is not None and not warned_flags[1] and (sim_f[0] < tgt_f[0] or sim_f[-1] > tgt_f[-1]):
                warned_flags[1] = True
                warnings.warn(
                    f"PSDPearsonTarget: simulated frequency band [{sim_f[0]:.4g}, {sim_f[-1]:.4g}] Hz "
                    f"extends outside target_freqs [{tgt_f[0]:.4g}, {tgt_f[-1]:.4g}] Hz; clamping endpoints.",
                    UserWarning,
                    stacklevel=2,
                )
            tgt_eff_arr = np.ascontiguousarray(tgt_eff, dtype=np.float64)
            nov_eff = (
                0
                if n_seg == n_t
                else ((n_seg // 2) if noverlap is None else min(max(0, int(noverlap)), n_seg - 1))
            )
            cpp_opts = _cpp_fit.FeatureOptions(
                fs=fs_f,
                lo=(float(lo) if lo is not None else None),
                hi=(float(hi) if hi is not None else None),
                nperseg=int(n_seg),
                noverlap=int(nov_eff),
                log_psd=False,
                t_start=(float(t_arr[b]) if b > 0 else None),
                loss_eps=1e-12,
            )
            voi_indices = [0 if v is None else int(v) for v in voi_tuple]
            cpp_voi_weights = (
                []
                if (len(voi_tuple) == 1 and weights_tuple[0] == 1.0)
                else list(weights_tuple)
            )
            return _cpp_fit.FeatureTargetSpec(
                feature="welch_psd",
                target_value=tgt_eff_arr,
                target_shape=list(tgt_eff_arr.shape),
                monitor_idx=int(tgt_obj.monitor_idx),
                loss=_cpp_fit.LossKind.Pearson,
                weight=float(tgt_obj.weight),
                options=cpp_opts,
                voi_indices=voi_indices,
                voi_weights=cpp_voi_weights,
                mode=int(mode),
            )

        tgt_obj._cpp_spec_builder = _cpp_spec_builder
    return tgt_obj

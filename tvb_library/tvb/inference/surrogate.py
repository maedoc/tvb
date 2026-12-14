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
Fast neural forward surrogate over CrossCoder latent connectomes and dynamics
parameters (the compiled-surrogate concept from ``tvb-xMax``).

Given a one-time :class:`~tvb.datatypes.inference.SimulationBank` of
``(theta, features)`` pairs—where ``theta`` may combine CrossCoder connectome
latent codes ``z_sc``, low-rank spatial basis coefficients, and neural mass
parameters—:class:`LatentSurrogate` trains a pure-NumPy/BLAS MLP ensemble
``f_hat(theta) -> x_hat`` with exact analytical Jacobians and VJPs.

Once trained, forward feature prediction, active-subspace sensitivity ranking,
and gradient-based MAP/least-squares refinement run in microseconds without
re-integrating whole-brain SDEs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.optimize import minimize

from tvb.inference.npe import Standardizer

__all__ = [
    "LatentSurrogate",
]


def _tanh_mlp_init(
    in_dim: int,
    hidden_dims: Sequence[int],
    out_dim: int,
    rng: np.random.Generator,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    dims = [int(in_dim)] + [int(h) for h in hidden_dims] + [int(out_dim)]
    layers: List[Tuple[np.ndarray, np.ndarray]] = []
    for d_in, d_out in zip(dims[:-1], dims[1:]):
        scale = np.sqrt(2.0 / float(d_in + d_out))
        w = rng.standard_normal((d_in, d_out)) * scale
        b = np.zeros(d_out, dtype=np.float64)
        layers.append((w, b))
    return layers


def _mlp_forward(
    layers: Sequence[Tuple[np.ndarray, np.ndarray]], x: np.ndarray
) -> Tuple[np.ndarray, List[Tuple[np.ndarray, Optional[np.ndarray]]]]:
    h = x
    cache: List[Tuple[np.ndarray, Optional[np.ndarray]]] = []
    last = len(layers) - 1
    for idx, (w, b) in enumerate(layers):
        z = h @ w + b
        if idx < last:
            a = np.tanh(z)
            cache.append((h, a))
            h = a
        else:
            cache.append((h, None))
            h = z
    return h, cache


def _mlp_backward(
    layers: Sequence[Tuple[np.ndarray, np.ndarray]],
    cache: Sequence[Tuple[np.ndarray, Optional[np.ndarray]]],
    grad_out: np.ndarray,
) -> Tuple[np.ndarray, List[Tuple[np.ndarray, np.ndarray]]]:
    g = grad_out
    grads: List[Tuple[np.ndarray, np.ndarray]] = [None] * len(layers)  # type: ignore[list-item]
    for idx in range(len(layers) - 1, -1, -1):
        w, _ = layers[idx]
        h_in, a_out = cache[idx]
        if a_out is not None:
            g = g * (1.0 - a_out * a_out)
        gw = h_in.T @ g
        gb = np.sum(g, axis=0)
        grads[idx] = (gw, gb)
        g = g @ w.T
    return g, grads


class LatentSurrogate:
    """Pure-NumPy forward surrogate ``(z_sc, theta_dyn) -> predicted features``.

    Supports multi-member deep ensembles for epistemic uncertainty estimation,
    exact analytical VJPs / Jacobians, parameter sensitivity analysis, fast
    L-BFGS-B inversion, and ``.npz`` persistence (zero JAX/PyTorch dependency).
    """

    def __init__(
        self,
        hidden_dims: Sequence[int] = (128, 128),
        ensemble_size: int = 1,
        param_names: Optional[Sequence[str]] = None,
        feature_names: Optional[Sequence[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        if not self.hidden_dims or any(h <= 0 for h in self.hidden_dims):
            raise ValueError(f"hidden_dims must be positive integers, got {hidden_dims}.")
        self.ensemble_size = int(ensemble_size)
        if self.ensemble_size <= 0:
            raise ValueError(f"ensemble_size must be positive, got {ensemble_size}.")
        self.param_names: Optional[List[str]] = (
            [str(n) for n in param_names] if param_names is not None else None
        )
        self.feature_names: Optional[List[str]] = (
            [str(n) for n in feature_names] if feature_names is not None else None
        )
        self.metadata: Dict[str, Any] = dict(metadata or {})

        self._in_dim: int = 0
        self._out_dim: int = 0
        self._theta_std: Optional[Standardizer] = None
        self._x_std: Optional[Standardizer] = None
        self._members: List[List[Tuple[np.ndarray, np.ndarray]]] = []
        self.train_losses: List[np.ndarray] = []
        self.val_losses: List[np.ndarray] = []
        self._is_trained: bool = False

    @property
    def is_trained(self) -> bool:
        return self._is_trained

    @property
    def param_dim(self) -> int:
        return self._in_dim

    @property
    def feature_dim(self) -> int:
        return self._out_dim

    def _check_trained(self) -> None:
        if not self._is_trained:
            raise RuntimeError("LatentSurrogate is not trained; call fit() first.")

    def fit(
        self,
        theta_or_bank: Any,
        x: Optional[np.ndarray] = None,
        *,
        epochs: int = 200,
        lr: float = 3e-3,
        batch_size: int = 64,
        val_fraction: float = 0.1,
        weight_decay: float = 1e-4,
        patience: int = 30,
        grad_clip: float = 5.0,
        seed: int = 42,
    ) -> "LatentSurrogate":
        """Train surrogate ensemble on ``(theta, x)`` or a ``SimulationBank``."""
        if x is None:
            # Accept a SimulationBank directly
            if hasattr(theta_or_bank, "theta") and (
                hasattr(theta_or_bank, "features") or hasattr(theta_or_bank, "x")
            ):
                th = np.asarray(theta_or_bank.theta, dtype=np.float64)
                feat_raw = (
                    theta_or_bank.features
                    if hasattr(theta_or_bank, "features")
                    else theta_or_bank.x
                )
                feat = np.asarray(feat_raw, dtype=np.float64)
                valid = getattr(theta_or_bank, "valid_mask", None)
                if valid is not None and np.asarray(valid).size == th.shape[0]:
                    mask = np.asarray(valid, dtype=bool)
                    th = th[mask]
                    feat = feat[mask]
                if self.param_names is None and getattr(theta_or_bank, "param_names", None):
                    self.param_names = [str(n) for n in theta_or_bank.param_names]
                if self.feature_names is None and getattr(theta_or_bank, "feature_names", None):
                    self.feature_names = [str(n) for n in theta_or_bank.feature_names]
            else:
                raise ValueError("Provide (theta, x) arrays or a SimulationBank.")
        else:
            th = np.asarray(theta_or_bank, dtype=np.float64)
            feat = np.asarray(x, dtype=np.float64)

        if th.ndim != 2 or feat.ndim != 2 or th.shape[0] != feat.shape[0]:
            raise ValueError(
                f"Expected matching 2D arrays theta (N, D) and x (N, F), got {th.shape} and {feat.shape}."
            )
        finite = np.all(np.isfinite(th), axis=1) & np.all(np.isfinite(feat), axis=1)
        th = th[finite]
        feat = feat[finite]
        n = int(th.shape[0])
        if n < 4:
            raise ValueError(f"Need at least 4 finite samples to train LatentSurrogate, got {n}.")

        self._in_dim = int(th.shape[1])
        self._out_dim = int(feat.shape[1])
        self._theta_std = Standardizer(th, axis=0)
        self._x_std = Standardizer(feat, axis=0)
        th_n = np.ascontiguousarray(self._theta_std.standardize(th), dtype=np.float64)
        x_n = np.ascontiguousarray(self._x_std.standardize(feat), dtype=np.float64)

        self._members = []
        self.train_losses = []
        self.val_losses = []

        for m_idx in range(self.ensemble_size):
            rng = np.random.default_rng(int(seed) + m_idx * 1009)
            perm = rng.permutation(n)
            n_val = max(1, int(round(n * float(val_fraction)))) if val_fraction > 0.0 and n >= 10 else 0
            n_tr = n - n_val
            tr_idx = perm[:n_tr]
            va_idx = perm[n_tr:] if n_val > 0 else perm[:n_tr]

            x_tr, y_tr = th_n[tr_idx], x_n[tr_idx]
            x_va, y_va = th_n[va_idx], x_n[va_idx]

            layers = _tanh_mlp_init(self._in_dim, self.hidden_dims, self._out_dim, rng)
            m_w = [np.zeros_like(w) for w, _ in layers]
            v_w = [np.zeros_like(w) for w, _ in layers]
            m_b = [np.zeros_like(b) for _, b in layers]
            v_b = [np.zeros_like(b) for _, b in layers]
            step = 0
            beta1, beta2, eps = 0.9, 0.999, 1e-8

            best_val = float("inf")
            best_layers = [(w.copy(), b.copy()) for w, b in layers]
            stale = 0
            tr_hist: List[float] = []
            va_hist: List[float] = []
            eff_bs = min(int(batch_size), n_tr)

            for _ in range(int(epochs)):
                order = rng.permutation(n_tr)
                ep_loss = 0.0
                n_batches = 0
                for start in range(0, n_tr, eff_bs):
                    idx_b = order[start : start + eff_bs]
                    xb = x_tr[idx_b]
                    yb = y_tr[idx_b]
                    pred, cache = _mlp_forward(layers, xb)
                    diff = pred - yb
                    loss_b = float(np.mean(diff * diff))
                    ep_loss += loss_b
                    n_batches += 1

                    g_out = (2.0 / float(diff.size)) * diff
                    _, grads = _mlp_backward(layers, cache, g_out)
                    step += 1
                    bc1 = 1.0 - beta1 ** step
                    bc2 = 1.0 - beta2 ** step
                    step_lr = float(lr) * np.sqrt(bc2) / bc1
                    for li, ((w, b), (gw, gb)) in enumerate(zip(layers, grads)):
                        if weight_decay > 0.0:
                            gw = gw + float(weight_decay) * w
                        gw = np.clip(gw, -grad_clip, grad_clip)
                        gb = np.clip(gb, -grad_clip, grad_clip)
                        m_w[li] = beta1 * m_w[li] + (1.0 - beta1) * gw
                        v_w[li] = beta2 * v_w[li] + (1.0 - beta2) * (gw * gw)
                        m_b[li] = beta1 * m_b[li] + (1.0 - beta1) * gb
                        v_b[li] = beta2 * v_b[li] + (1.0 - beta2) * (gb * gb)
                        w -= step_lr * m_w[li] / (np.sqrt(v_w[li]) + eps)
                        b -= step_lr * m_b[li] / (np.sqrt(v_b[li]) + eps)

                tr_hist.append(ep_loss / float(max(1, n_batches)))
                va_pred, _ = _mlp_forward(layers, x_va)
                va_loss = float(np.mean((va_pred - y_va) ** 2))
                va_hist.append(va_loss)
                if va_loss < best_val - 1e-7:
                    best_val = va_loss
                    best_layers = [(w.copy(), b.copy()) for w, b in layers]
                    stale = 0
                else:
                    stale += 1
                    if patience > 0 and stale >= int(patience):
                        break

            self._members.append(best_layers)
            self.train_losses.append(np.asarray(tr_hist, dtype=np.float64))
            self.val_losses.append(np.asarray(va_hist, dtype=np.float64))

        self._is_trained = True
        return self

    def predict(
        self, theta: np.ndarray, *, return_std: bool = False
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """Predict feature vector(s) for ``theta`` of shape ``(D,)`` or ``(N, D)``."""
        self._check_trained()
        arr = np.asarray(theta, dtype=np.float64)
        single = arr.ndim == 1
        if single:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[1] != self._in_dim:
            raise ValueError(f"Expected theta shape (..., {self._in_dim}), got {arr.shape}.")

        th_n = self._theta_std.standardize(arr)
        preds = np.stack(
            [self._x_std.destandardize(_mlp_forward(m, th_n)[0]) for m in self._members],
            axis=0,
        )  # (E, N, F)
        mean = np.mean(preds, axis=0)
        if return_std:
            std = np.std(preds, axis=0)
            return (mean[0], std[0]) if single else (mean, std)
        return mean[0] if single else mean

    def vjp(self, theta: np.ndarray, grad_x: np.ndarray) -> np.ndarray:
        """Exact analytical pullback ``dL/dtheta`` given ``dL/dx`` through ensemble mean."""
        self._check_trained()
        arr = np.asarray(theta, dtype=np.float64)
        gx = np.asarray(grad_x, dtype=np.float64)
        single = arr.ndim == 1
        if single:
            arr = arr[None, :]
        if gx.ndim == 1:
            gx = gx[None, :]
        if arr.shape != (gx.shape[0], self._in_dim) or gx.shape[1] != self._out_dim:
            raise ValueError(
                f"Incompatible shapes theta={arr.shape}, grad_x={gx.shape} "
                f"for surrogate ({self._in_dim} -> {self._out_dim})."
            )

        th_n = self._theta_std.standardize(arr)
        # x = x_n * x_std + x_mean => dL/dx_n = grad_x * x_std
        g_xn = (gx * self._x_std.std[None, :]) / float(len(self._members))
        g_thn = np.zeros_like(th_n)
        for m in self._members:
            _, cache = _mlp_forward(m, th_n)
            g_m, _ = _mlp_backward(m, cache, g_xn)
            g_thn += g_m
        g_th = g_thn / self._theta_std.std[None, :]
        return g_th[0] if single else g_th

    def jacobian(self, theta: np.ndarray) -> np.ndarray:
        """Exact Jacobian ``dx/dtheta`` of shape ``(F, D)`` for a single ``theta (D,)``."""
        th1 = np.asarray(theta, dtype=np.float64).reshape(-1)
        if th1.size != self._in_dim:
            raise ValueError(f"Expected 1D theta of length {self._in_dim}, got {th1.shape}.")
        eye_f = np.eye(self._out_dim, dtype=np.float64)
        th_rep = np.broadcast_to(th1[None, :], (self._out_dim, self._in_dim))
        return self.vjp(th_rep, eye_f)

    def sensitivity(self, theta_samples: np.ndarray) -> Dict[str, np.ndarray]:
        """Compute active-subspace / RMS Jacobian parameter sensitivity across samples."""
        self._check_trained()
        th = np.asarray(theta_samples, dtype=np.float64)
        if th.ndim == 1:
            th = th[None, :]
        c_mat = np.zeros((self._in_dim, self._in_dim), dtype=np.float64)
        rms = np.zeros(self._in_dim, dtype=np.float64)
        for row in th:
            jac = self.jacobian(row) / self._x_std.std[:, None]  # normalized output sensitivity
            c_mat += jac.T @ jac
            rms += np.sum(jac * jac, axis=0)
        denom = float(max(1, th.shape[0]))
        c_mat = 0.5 * (c_mat + c_mat.T) / denom
        evals, evecs = np.linalg.eigh(c_mat)
        order = np.argsort(evals)[::-1]
        return {
            "eigenvalues": np.maximum(evals[order], 0.0),
            "eigenvectors": evecs[:, order],
            "rms_sensitivity": np.sqrt(rms / denom),
        }

    def evaluate(self, theta_test: np.ndarray, x_test: np.ndarray) -> Dict[str, Any]:
        """Evaluate held-out surrogate fidelity (R2, per-feature R2, NRMSE, Pearson r)."""
        pred = self.predict(theta_test)
        y = np.asarray(x_test, dtype=np.float64)
        ss_res = np.sum((y - pred) ** 2, axis=0)
        ss_tot = np.sum((y - np.mean(y, axis=0, keepdims=True)) ** 2, axis=0)
        r2_feat = np.where(ss_tot > 1e-12, 1.0 - ss_res / np.maximum(ss_tot, 1e-12), 1.0)
        rmse = float(np.sqrt(np.mean((y - pred) ** 2)))
        nrmse = rmse / float(max(np.std(y), 1e-12))
        y_flat, p_flat = y.ravel(), pred.ravel()
        corr = (
            float(np.corrcoef(y_flat, p_flat)[0, 1])
            if np.std(y_flat) > 1e-12 and np.std(p_flat) > 1e-12
            else 0.0
        )
        return {
            "r2": float(np.mean(r2_feat)),
            "r2_per_feature": r2_feat,
            "rmse": rmse,
            "nrmse": nrmse,
            "pearson_r": corr,
        }

    def fit_point_estimate(
        self,
        x_obs: np.ndarray,
        *,
        prior: Optional[Any] = None,
        theta_init: Optional[np.ndarray] = None,
        obs_std: Optional[Union[float, np.ndarray]] = None,
        n_restarts: int = 4,
        maxiter: int = 200,
        seed: int = 0,
    ) -> Dict[str, Any]:
        """Fast gradient-based MAP / weighted least-squares inversion using the surrogate VJP."""
        self._check_trained()
        y_obs = np.asarray(x_obs, dtype=np.float64).reshape(self._out_dim)
        if obs_std is None:
            sigma = self._x_std.std.copy()
        else:
            sigma = np.broadcast_to(np.asarray(obs_std, dtype=np.float64), (self._out_dim,)).copy()
        inv_var = 1.0 / np.maximum(sigma * sigma, 1e-12)

        def _theta_loss_and_grad(th: np.ndarray) -> Tuple[float, np.ndarray]:
            pred = self.predict(th)
            resid = pred - y_obs
            nll = 0.5 * float(np.sum(resid * resid * inv_var))
            g_x = resid * inv_var
            grad = self.vjp(th, g_x)
            if prior is not None:
                lp = float(prior.log_prob(th)[0])
                glp = np.asarray(prior.grad_log_prob(th), dtype=np.float64).reshape(self._in_dim)
                if not np.isfinite(lp) or not np.all(np.isfinite(glp)):
                    return 1e30, np.zeros(self._in_dim, dtype=np.float64)
                nll -= lp
                grad = grad - glp
            return float(nll), np.asarray(grad, dtype=np.float64)

        use_unconstrained = prior is not None and hasattr(prior, "to_unconstrained")

        def loss_and_grad(vec: np.ndarray) -> Tuple[float, np.ndarray]:
            if use_unconstrained:
                th = np.asarray(prior.from_unconstrained(vec), dtype=np.float64).reshape(self._in_dim)
                if not bool(prior.in_support(th, strict=True)):
                    return 1e30, np.zeros(self._in_dim, dtype=np.float64)
                nll, g_th = _theta_loss_and_grad(th)
                du_dth = np.asarray(prior.du_dtheta(th), dtype=np.float64).reshape(self._in_dim)
                if not np.all(np.isfinite(du_dth)) or np.any(du_dth == 0.0):
                    return 1e30, np.zeros(self._in_dim, dtype=np.float64)
                return nll, np.asarray(g_th / du_dth, dtype=np.float64)
            return _theta_loss_and_grad(vec)

        starts: List[np.ndarray] = []
        if theta_init is not None:
            th_i = np.asarray(theta_init, dtype=np.float64).reshape(self._in_dim)
            if not use_unconstrained or bool(prior.in_support(th_i, strict=True)):
                starts.append(th_i)
        if prior is not None:
            extra = max(1, int(n_restarts) - len(starts))
            starts.extend(list(prior.sample(extra, seed=int(seed))))
        elif not starts:
            rng = np.random.default_rng(int(seed))
            for _ in range(max(1, int(n_restarts))):
                starts.append(
                    self._theta_std.mean + 0.5 * self._theta_std.std * rng.standard_normal(self._in_dim)
                )

        best_res = None
        for th0 in starts:
            x0 = (
                np.asarray(prior.to_unconstrained(th0), dtype=np.float64).reshape(self._in_dim)
                if use_unconstrained
                else th0
            )
            res = minimize(
                loss_and_grad,
                x0,
                method="L-BFGS-B",
                jac=True,
                options={"maxiter": int(maxiter)},
            )
            if best_res is None or float(res.fun) < float(best_res.fun):
                best_res = res

        x_opt = np.asarray(best_res.x, dtype=np.float64)
        theta_hat = (
            np.asarray(prior.from_unconstrained(x_opt), dtype=np.float64).reshape(self._in_dim)
            if use_unconstrained
            else x_opt
        )
        return {
            "theta": theta_hat,
            "x_pred": self.predict(theta_hat),
            "loss": float(best_res.fun),
            "success": bool(best_res.success),
            "nit": int(best_res.nit),
        }

    def save(self, path: Union[str, Path]) -> Path:
        """Save surrogate weights and standardizers to a pure-NumPy ``.npz`` file."""
        self._check_trained()
        out_path = Path(path)
        meta = {
            "format_version": "1.0",
            "in_dim": self._in_dim,
            "out_dim": self._out_dim,
            "hidden_dims": list(self.hidden_dims),
            "ensemble_size": len(self._members),
            "param_names": self.param_names,
            "feature_names": self.feature_names,
            "metadata": self.metadata,
            "theta_std": self._theta_std.to_dict(),
            "x_std": self._x_std.to_dict(),
        }
        arrays: Dict[str, np.ndarray] = {
            "meta_json": np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)
        }
        for mi, member in enumerate(self._members):
            for li, (w, b) in enumerate(member):
                arrays[f"m{mi}_w{li}"] = np.asarray(w, dtype=np.float32)
                arrays[f"m{mi}_b{li}"] = np.asarray(b, dtype=np.float32)
        np.savez(out_path, **arrays)
        return out_path

    @classmethod
    def load(cls, path: Union[str, Path]) -> "LatentSurrogate":
        """Load a :class:`LatentSurrogate` from ``.npz`` (``allow_pickle=False``)."""
        with np.load(Path(path), allow_pickle=False) as zf:
            meta = json.loads(bytes(zf["meta_json"].tobytes()).decode("utf-8"))
            surr = cls(
                hidden_dims=meta["hidden_dims"],
                ensemble_size=int(meta["ensemble_size"]),
                param_names=meta.get("param_names"),
                feature_names=meta.get("feature_names"),
                metadata=meta.get("metadata") or {},
            )
            surr._in_dim = int(meta["in_dim"])
            surr._out_dim = int(meta["out_dim"])
            surr._theta_std = Standardizer.from_dict(meta["theta_std"])
            surr._x_std = Standardizer.from_dict(meta["x_std"])
            n_layers = len(surr.hidden_dims) + 1
            surr._members = []
            for mi in range(surr.ensemble_size):
                layers = [
                    (
                        np.asarray(zf[f"m{mi}_w{li}"], dtype=np.float64),
                        np.asarray(zf[f"m{mi}_b{li}"], dtype=np.float64),
                    )
                    for li in range(n_layers)
                ]
                surr._members.append(layers)
            surr._is_trained = True
            return surr

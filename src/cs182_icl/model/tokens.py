"""PROTOCOL §5 token encoding and training-only normalization.

push    [F~, T~, 0, 0, 0]
outcome [0, 0, d~_obs, asinh~(d_obs/0.01), 1]
Row layout: push_0, outcome_0, push_1, outcome_1, ... The prediction for push j is read at
position 2j (its push token), which causal attention keeps blind to outcome_j.
Target for push j: (d_clean_j - mean_d) / std_d (raw standardized displacement).

Norm dict format (saved as `normalization` in meta.json of a run):
  {"F": {"mean","std"}, "T": {...}, "d_obs": {...}, "asinh_d_obs": {...}}

Known-parameter control (final report): with params=(log_m, mu) every push token gets two extra
features [.., log_m~, mu~] (token dim 7), standardized with "log_m"/"mu" stats of the training cubes.
The model then never has to infer the cube, so its error measures the architecture's own floor.

y-target variant (probe follow-up): with y_input=True every outcome token gets one more feature,
y~ = z(d_obs / (F T^2)), the line value of that push (physics.line_value), standardized with the "y"
stats of the training pushes; push tokens carry 0 there. With a y_output model the readout is y~ of the
query push and d = F T^2 y (y_to_d); the training loss stays the squared error of d (train/loop.py).
"""

from __future__ import annotations

import numpy as np
import torch

from cs182_icl.types import DT

ASINH_SCALE = 0.01
KEYS = ("F", "T", "d_obs", "asinh_d_obs")


def compute_norm(F: np.ndarray, k: np.ndarray, d_obs: np.ndarray) -> dict:
    """Mean/std over ALL pushes of the TRAIN split only (arrays any shape)."""
    vals = {
        "F": np.asarray(F, np.float64),
        "T": np.asarray(k, np.float64) * DT,
        "d_obs": np.asarray(d_obs, np.float64),
        "asinh_d_obs": np.arcsinh(np.asarray(d_obs, np.float64) / ASINH_SCALE),
    }
    return {n: {"mean": float(v.mean()), "std": float(v.std())} for n, v in vals.items()}


def compute_param_norm(m: np.ndarray, mu: np.ndarray) -> dict:
    """Mean/std of log m and mu over the TRAIN cubes (known-parameter control only)."""
    lm, mu = np.log(np.asarray(m, np.float64)), np.asarray(mu, np.float64)
    return {"log_m": {"mean": float(lm.mean()), "std": float(lm.std())},
            "mu": {"mean": float(mu.mean()), "std": float(mu.std())}}


def compute_y_norm(F: np.ndarray, k: np.ndarray, d_obs: np.ndarray) -> dict:
    """Mean/std of y = d_obs / (F T^2) over ALL pushes of the TRAIN split (y-target variant only)."""
    T = np.asarray(k, np.float64) * DT
    y = np.asarray(d_obs, np.float64) / (np.asarray(F, np.float64) * T * T)
    return {"y": {"mean": float(y.mean()), "std": float(y.std())}}


def line_value(F, T, d):
    """y = d / (F T^2), elementwise on tensors (same as physics.line_value)."""
    return d / (F * T * T)


def y_to_d(norm: dict, y_std, F, T):
    """Standardized y readout -> displacement d = F T^2 y (metres)."""
    return F * T * T * (y_std * norm["y"]["std"] + norm["y"]["mean"])


def encode(norm: dict, F, T, d_obs, params=None, y_input: bool = False) -> torch.Tensor:
    """F, T, d_obs: tensors (B, 11) -> tokens (B, 22, 5) float32. Pure function of the inputs.

    params: optional (log_m, mu), tensors (B,). Then tokens are (B, 22, 7) and every push token
    carries the cube's standardized log m and mu.
    y_input: outcome tokens also carry standardized y = d_obs / (F T^2) in the last column (dim + 1).
    Rows whose F is 0 (padding after a query) get y = 0 there, never a division by zero."""
    def z(x, key):
        return (x - norm[key]["mean"]) / norm[key]["std"]

    B, P = F.shape
    dim = (5 if params is None else 7) + int(y_input)
    push = torch.zeros(B, P, dim, dtype=torch.float32, device=F.device)
    out = torch.zeros_like(push)
    push[..., 0] = z(F, "F")
    push[..., 1] = z(T, "T")
    out[..., 2] = z(d_obs, "d_obs")
    out[..., 3] = z(torch.asinh(d_obs / ASINH_SCALE), "asinh_d_obs")
    out[..., 4] = 1.0
    if params is not None:
        log_m, mu = params
        push[..., 5] = z(log_m, "log_m")[:, None]
        push[..., 6] = z(mu, "mu")[:, None]
    if y_input:
        moving = F * T * T > 0
        y = line_value(torch.where(moving, F, torch.ones_like(F)), torch.where(moving, T, torch.ones_like(T)), d_obs)
        out[..., dim - 1] = torch.where(moving, z(y, "y"), torch.zeros_like(y))
    return torch.stack([push, out], dim=2).reshape(B, 2 * P, dim)


def standardize_target(norm: dict, d):
    return (d - norm["d_obs"]["mean"]) / norm["d_obs"]["std"]


def destandardize(norm: dict, y):
    return y * norm["d_obs"]["std"] + norm["d_obs"]["mean"]

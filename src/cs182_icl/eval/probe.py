"""Readouts of the cube from residual-stream activations, and the physics plug-in (final-report probe).

Question: at the query push token, does the residual stream hold the cube (log m, mu) accurately
enough that putting the decoded cube into the closed-form physics beats the model's own output?

Targets (each a small set of numbers per probe row, all known exactly from the dataset):
  mmu  (log m, mu)                  plug-in: analytic_displacement(exp(log m), mu, F_q, T_q)
  AB   (A, B), the line coefficients plug-in: F_q T_q^2 max(A F_q - B, 0)
  yq   A F_q - B (query slope)       plug-in: F_q T_q^2 max(yq, 0)
  d    the query displacement d      plug-in: d itself (a re-fit of the model's own head)
d / (F T^2) = A F - B for a moving push (physics.py), so yq is the single number the query needs.

Readouts: ridge regression (closed form, standardized features, unpenalized intercept, lambda chosen
on validation cubes), and ridge plus a small MLP (2 hidden layers) fitted to the ridge residual, trained
for all layers at once. A plain MLP cannot reach the precision needed here (on the known-parameter
control, where the cube is an input feature, it decoded to ~10 mm plug-in error against 0 for ridge),
so the MLP is a nonlinear correction that is kept only where it lowers the validation loss.
Float64 for ridge and physics; the MLP trains in float32.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from cs182_icl import physics

TARGETS = ("mmu", "AB", "yq", "d")
MU_FLOOR = 1e-3  # decoded mu is clipped here before the plug-in (mu <= 0 is unphysical)


# ------------------------------------------------------------------ targets and plug-in
def make_targets(name: str, m, mu, F_q, T_q, d_q) -> np.ndarray:
    """(n, k) float64 target matrix for target set `name` (see module docstring)."""
    m, mu, F_q, d_q = (np.asarray(a, np.float64) for a in (m, mu, F_q, d_q))
    A, B = physics.line_coeffs(m, mu)
    A, B = np.asarray(A), np.asarray(B)
    if name == "mmu":
        return np.stack([np.log(m), mu], axis=1)
    if name == "AB":
        return np.stack([A, B], axis=1)
    if name == "yq":
        return (A * F_q - B)[:, None]
    if name == "d":
        return d_q[:, None]
    raise ValueError(f"unknown target {name!r}")


def plug_in(name: str, y: np.ndarray, F_q, T_q) -> np.ndarray:
    """Predicted query displacement (m) from decoded targets y (n, k)."""
    y = np.asarray(y, np.float64)
    F_q, T_q = np.asarray(F_q, np.float64), np.asarray(T_q, np.float64)
    if name == "mmu":
        return np.asarray(physics.analytic_displacement(np.exp(y[:, 0]), np.maximum(y[:, 1], MU_FLOOR), F_q, T_q))
    if name == "AB":
        return F_q * T_q**2 * np.maximum(y[:, 0] * F_q - y[:, 1], 0.0)
    if name == "yq":
        return F_q * T_q**2 * np.maximum(y[:, 0], 0.0)
    if name == "d":
        return y[:, 0].copy()
    raise ValueError(f"unknown target {name!r}")


# ------------------------------------------------------------------ ridge
@dataclass
class Ridge:
    """Ridge fit on standardized features and targets; predict() returns targets in original units."""

    x_mean: np.ndarray
    x_std: np.ndarray
    y_mean: np.ndarray
    y_std: np.ndarray
    W: np.ndarray  # (p, k) in standardized units
    lam: float

    def predict(self, X: np.ndarray) -> np.ndarray:
        Z = (np.asarray(X, np.float64) - self.x_mean) / self.x_std
        return (Z @ self.W) * self.y_std + self.y_mean


def ridge_path(X: np.ndarray, Y: np.ndarray, lams) -> list[Ridge]:
    """Fit ridge for every lambda in `lams` with one eigendecomposition of Z'Z.

    Features are standardized with the training mean/std (std floored at 1e-8); the penalty is
    lam * n * ||W||^2, so lam is comparable across sample sizes.
    """
    X, Y = np.asarray(X, np.float64), np.asarray(Y, np.float64)
    n = X.shape[0]
    xm, xs = X.mean(0), np.maximum(X.std(0), 1e-8)
    ym, ys = Y.mean(0), np.maximum(Y.std(0), 1e-12)
    Z, V = (X - xm) / xs, (Y - ym) / ys
    evals, evecs = np.linalg.eigh(Z.T @ Z)
    proj = evecs.T @ (Z.T @ V)  # (p, k)
    out = []
    for lam in lams:
        W = evecs @ (proj / (evals + lam * n)[:, None])
        out.append(Ridge(xm, xs, ym, ys, W, float(lam)))
    return out


def fit_ridge_cv(X_tr, Y_tr, X_va, Y_va, lams) -> tuple[Ridge, np.ndarray]:
    """Ridge with lambda chosen by validation MSE of standardized targets (mean over target dims).

    Returns (best fit, validation loss per lambda)."""
    fits = ridge_path(X_tr, Y_tr, lams)
    ys = fits[0].y_std
    losses = np.array([np.mean(((f.predict(X_va) - Y_va) / ys) ** 2) for f in fits])
    return fits[int(np.argmin(losses))], losses


# ------------------------------------------------------------------ MLP (all layers at once)
def fit_mlp_layers(
    X_tr: torch.Tensor,
    Y_tr: np.ndarray,
    X_va: torch.Tensor,
    Y_va: np.ndarray,
    *,
    hidden: int = 256,
    steps: int = 3000,
    batch: int = 1024,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    eval_every: int = 100,
    seed: int = 0,
):
    """One 2-hidden-layer GELU MLP per layer, trained jointly (batched matmuls) with AdamW.

    X_tr: (L, n, p) float32 tensor on the target device; Y_*: (n, k) or (L, n, k) float64 numpy (one target
    per layer, e.g. the residual of that layer's ridge fit). Inputs and targets are standardized with
    training statistics per layer. The output layer starts at zero, so the MLP starts by predicting the
    training mean, and each layer keeps the weights of its lowest validation loss (checked at step 0 and
    every `eval_every` steps): early stopping per layer, never worse on validation than the start.
    Returns predict(X: (L, n, p) tensor) -> (L, n, k) float64 numpy, and the best validation loss per layer.
    """
    dev = X_tr.device
    L, n, p = X_tr.shape
    Y_tr = np.broadcast_to(Y_tr, (L, *Y_tr.shape[-2:])) if Y_tr.ndim == 2 else Y_tr
    Y_va = np.broadcast_to(Y_va, (L, *Y_va.shape[-2:])) if Y_va.ndim == 2 else Y_va
    k = Y_tr.shape[2]
    g = torch.Generator(device="cpu").manual_seed(seed)
    xm = X_tr.mean(1, keepdim=True)
    xs = X_tr.std(1, keepdim=True).clamp_min(1e-6)
    ym, ys = Y_tr.mean(1, keepdims=True), np.maximum(Y_tr.std(1, keepdims=True), 1e-12)
    yt = torch.as_tensor((Y_tr - ym) / ys, dtype=torch.float32, device=dev)
    yv = torch.as_tensor((Y_va - ym) / ys, dtype=torch.float32, device=dev)
    Ztr, Zva = (X_tr - xm) / xs, (X_va - xm) / xs

    def init(fan_in, fan_out):
        w = torch.randn(L, fan_in, fan_out, generator=g) * (2.0 / fan_in) ** 0.5
        return w.to(dev).requires_grad_(), torch.zeros(L, 1, fan_out, device=dev, requires_grad=True)

    (W1, b1), (W2, b2), (W3, b3) = init(p, hidden), init(hidden, hidden), init(hidden, k)
    with torch.no_grad():
        W3.zero_()
    params = [W1, b1, W2, b2, W3, b3]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)

    def f(Z, ps):
        w1, c1, w2, c2, w3, c3 = ps
        h = torch.nn.functional.gelu(torch.baddbmm(c1, Z, w1))
        h = torch.nn.functional.gelu(torch.baddbmm(c2, h, w2))
        return torch.baddbmm(c3, h, w3)

    with torch.no_grad():
        best = ((f(Zva, params) - yv) ** 2).mean(dim=(1, 2))  # step 0: the training mean
    best_ps = [q.detach().clone() for q in params]
    for step in range(1, steps + 1):
        idx = torch.randint(0, n, (batch,), generator=g).to(dev)
        loss = ((f(Ztr[:, idx], params) - yt[:, idx]) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % eval_every == 0 or step == steps:
            with torch.no_grad():
                v = ((f(Zva, params) - yv) ** 2).mean(dim=(1, 2))
                better = v < best
                best = torch.where(better, v, best)
                for q, bq in zip(params, best_ps):
                    bq[better] = q.detach()[better]

    def predict(X: torch.Tensor) -> np.ndarray:
        with torch.no_grad():
            out = f((X - xm) / xs, best_ps).double().cpu().numpy()
        return out * ys + ym

    return predict, best.cpu().numpy()

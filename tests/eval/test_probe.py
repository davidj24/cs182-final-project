"""Probe of the cube estimate: activations, ridge, plug-in and MLP readout on hand-built cases."""

import numpy as np
import torch

from cs182_icl import physics
from cs182_icl.eval.probe import TARGETS, fit_mlp_layers, fit_ridge_cv, make_targets, plug_in, ridge_path
from cs182_icl.model.activations import residual_stream
from cs182_icl.model.gpt2 import ModelConfig, PushGPT


def small_model(seed=0):
    torch.manual_seed(seed)
    return PushGPT(ModelConfig(n_layer=2, n_embd=32, n_head=4)).eval()


def cubes(n, seed):
    rng = np.random.default_rng(seed)
    m = np.exp(rng.uniform(np.log(0.5), np.log(1.5), n))
    mu = rng.uniform(0.3, 0.6, n)
    F = rng.uniform(13, 26, n)
    T = rng.integers(100, 201, n) * 0.001
    return m, mu, F, T, physics.analytic_displacement(m, mu, F, T)


def test_residual_stream_last_layer_reproduces_model_output():
    m = small_model()
    tok = torch.randn(3, 22, 5)
    acts = residual_stream(m, tok)
    assert acts.shape == (3, 3, 22, 32)  # (n_layer + 1, B, L, d)
    with torch.no_grad():
        out = m.head(m.ln_f(acts[-1])).squeeze(-1)
        torch.testing.assert_close(out, m(tok))
        torch.testing.assert_close(residual_stream(m, tok, [4, 6])[:, :, 1], acts[:, :, 6])


def test_residual_stream_is_causal():
    m = small_model()
    tok = torch.randn(2, 22, 5)
    t2 = tok.clone()
    t2[:, 9:] = torch.randn(2, 13, 5)
    a, b = residual_stream(m, tok, [8]), residual_stream(m, t2, [8])
    torch.testing.assert_close(a, b)


def test_plug_in_of_true_targets_is_the_closed_form():
    m, mu, F, T, d = cubes(50, 0)
    d = d.copy()
    for name in TARGETS:
        y = make_targets(name, m, mu, F, T, d)
        np.testing.assert_allclose(plug_in(name, y, F, T), d, rtol=1e-12, atol=1e-15)


def test_plug_in_clips_non_moving_pushes():
    # F below the static threshold mu m g: the cube does not move, every plug-in gives 0
    m, mu, F, T = np.array([1.0]), np.array([0.5]), np.array([3.0]), np.array([0.15])
    for name in ("mmu", "AB", "yq"):
        y = make_targets(name, m, mu, F, T, np.zeros(1))
        assert plug_in(name, y, F, T)[0] == 0.0


def test_ridge_recovers_a_linear_code_and_plug_in_is_exact():
    """Hand-built activations: 6 features, two of them an affine code of (log m, mu), rest noise.
    The ridge readout must decode (log m, mu) and the plug-in must match the physics."""
    rng = np.random.default_rng(1)

    def feats(m, mu):
        X = rng.normal(size=(len(m), 6))
        X[:, 1] = 3.0 * np.log(m) - 0.5
        X[:, 4] = -2.0 * mu + 1.0
        return X

    m, mu, F, T, d = cubes(400, 2)
    mv, muv, Fv, Tv, dv = cubes(100, 3)
    mt, mut, Ft, Tt, dt = cubes(100, 4)
    fit, losses = fit_ridge_cv(feats(m, mu), make_targets("mmu", m, mu, F, T, d), feats(mv, muv),
                               make_targets("mmu", mv, muv, Fv, Tv, dv), np.logspace(-12, 1, 14))
    assert fit.lam <= 1e-8 and losses.min() < 1e-12
    y = fit.predict(feats(mt, mut))
    np.testing.assert_allclose(y[:, 0], np.log(mt), atol=1e-7)
    np.testing.assert_allclose(plug_in("mmu", y, Ft, Tt), dt, rtol=1e-5, atol=1e-9)


def test_ridge_path_shrinks_with_lambda():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 5))
    Y = X @ rng.normal(size=(5, 1)) + 0.1 * rng.normal(size=(200, 1))
    norms = [np.linalg.norm(f.W) for f in ridge_path(X, Y, [1e-6, 1e-2, 1.0, 100.0])]
    assert all(a > b for a, b in zip(norms, norms[1:]))


def test_mlp_layers_beats_ridge_on_a_nonlinear_code():
    """Layer 0 holds y linearly; layer 1 holds it as an angle, (cos 3y, sin 3y), which is one-to-one
    on [-1, 1] but not linear. The MLP must decode layer 1 far better than ridge does."""

    rng = np.random.default_rng(0)
    y = rng.uniform(-1, 1, (3000, 1))
    yv = rng.uniform(-1, 1, (500, 1))

    def acts(v):
        l0 = np.concatenate([v, rng.normal(size=(len(v), 3))], 1)
        l1 = np.concatenate([np.cos(3 * v), np.sin(3 * v), rng.normal(size=(len(v), 2))], 1)
        return torch.tensor(np.stack([l0, l1]), dtype=torch.float32)

    Xtr, Xva = acts(y), acts(yv)
    predict, best = fit_mlp_layers(Xtr, y, Xva, yv, hidden=32, steps=600, batch=256, eval_every=50)
    p = predict(Xva)
    assert p.shape == (2, 500, 1)
    mlp_mse = np.mean((p[1] - yv) ** 2)
    ridge, _ = fit_ridge_cv(Xtr[1].double().numpy(), y, Xva[1].double().numpy(), yv, [1e-6])
    ridge_mse = np.mean((ridge.predict(Xva[1].double().numpy()) - yv) ** 2)
    assert mlp_mse < 0.3 * ridge_mse


def test_mlp_correction_never_worse_on_validation_than_its_start():
    """Fitted to pure-noise residuals, the zero-initialised MLP keeps (close to) its starting
    prediction: its selected validation loss is at most the step-0 loss."""
    rng = np.random.default_rng(5)
    X = torch.tensor(rng.normal(size=(2, 400, 4)), dtype=torch.float32)
    Xv = torch.tensor(rng.normal(size=(2, 200, 4)), dtype=torch.float32)
    r, rv = rng.normal(size=(2, 400, 1)), rng.normal(size=(2, 200, 1))
    predict, best = fit_mlp_layers(X, r, Xv, rv, hidden=16, steps=200, batch=64, eval_every=20)
    start = np.mean(((rv - r.mean(1, keepdims=True)) / r.std(1, keepdims=True)) ** 2, axis=(1, 2))
    assert np.all(best <= start + 1e-6)
    assert predict(Xv).shape == (2, 200, 1)

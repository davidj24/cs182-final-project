"""y-target variant: y = d / (F T^2) as an outcome feature and as the readout, loss still on d."""

import numpy as np
import torch

from cs182_icl import physics
from cs182_icl.model.gpt2 import ModelConfig, PushGPT
from cs182_icl.model.predict import model_predict
from cs182_icl.model.tokens import compute_norm, compute_y_norm, encode, y_to_d
from cs182_icl.train.data import make_synthetic
from cs182_icl.train.loop import batch_sq_err
from cs182_icl.types import DT, Action, Cube, Observation, TestItem


def data_and_norm():
    d = make_synthetic(20, 0)
    norm = compute_norm(d["F"], d["k"], d["d_obs"])
    norm.update(compute_y_norm(d["F"], d["k"], d["d_obs"]))
    return d, norm


def rows(d, n=6):
    t = lambda a: torch.tensor(a[:n, :11], dtype=torch.float64)
    return t(d["F"]), t(d["k"] * DT), t(d["d_obs"]), t(d["d_clean"])


class Stub(torch.nn.Module):
    """A 'model' that returns fixed readouts, to test the loss arithmetic alone."""

    def __init__(self, out, **cfg):
        super().__init__()
        self.cfg = ModelConfig(**cfg)
        self.out = out

    def push_predictions(self, tok):
        return self.out


def test_y_loss_equals_distance_loss_on_hand_built_case():
    d, norm = data_and_norm()
    F, T, d_obs, d_clean = rows(d)
    d_hat = d_clean + torch.linspace(-0.05, 0.05, 11)  # any predicted displacements
    base_out = ((d_hat - norm["d_obs"]["mean"]) / norm["d_obs"]["std"]).float()
    y_hat = d_hat / (F * T * T)
    y_out = ((y_hat - norm["y"]["mean"]) / norm["y"]["std"]).float()
    # exact in float64: y_to_d of the y readout is d_hat, and (F T^2)^2 (y_hat - y)^2 = (d_hat - d)^2
    y_out64 = (y_hat - norm["y"]["mean"]) / norm["y"]["std"]
    torch.testing.assert_close(y_to_d(norm, y_out64, F, T), d_hat, rtol=1e-12, atol=1e-12)
    y_true = d_clean / (F * T * T)
    torch.testing.assert_close((F * T * T) ** 2 * (y_hat - y_true) ** 2, (d_hat - d_clean) ** 2, rtol=1e-10, atol=1e-15)
    # the float32 training path agrees up to float32 rounding. Bound per element: the standardized error e
    # moves by at most eps * (|base readout| + |y readout| * std_y F T^2 / std_d + 4 |d| / std_d), the
    # last term for rounding d, F, T and their products to float32; e^2 then moves by 2 |e| that + its square.
    se_base = batch_sq_err(Stub(base_out), norm, (F, T, d_obs, d_clean)).double()
    se_y = batch_sq_err(Stub(y_out, token_dim=6, y_input=True, y_output=True), norm, (F, T, d_obs, d_clean)).double()
    eps, sd = float(np.finfo(np.float32).eps), norm["d_obs"]["std"]
    delta = eps * (base_out.double().abs() + y_out.double().abs() * norm["y"]["std"] * F * T * T / sd
                   + 4 * d_clean.abs() / sd)
    e = (d_hat - d_clean).abs() / sd
    assert torch.all((se_y - se_base).abs() <= 2 * e * delta + delta**2)


def test_options_off_leave_tokens_and_loss_unchanged():
    d, norm = data_and_norm()
    F, T, d_obs, d_clean = rows(d)
    tok = encode(norm, F, T, d_obs)
    assert tok.shape == (6, 22, 5)
    tok_y = encode(norm, F, T, d_obs, y_input=True)
    assert tok_y.shape == (6, 22, 6)
    torch.testing.assert_close(tok_y[..., :5], tok)
    torch.manual_seed(0)
    m = PushGPT(ModelConfig(n_layer=2, n_embd=32, n_head=4)).eval()
    with torch.no_grad():
        se = batch_sq_err(m, norm, (F, T, d_obs, d_clean))
        target = ((d_clean - norm["d_obs"]["mean"]) / norm["d_obs"]["std"]).float()
        torch.testing.assert_close(se, (m.push_predictions(tok) - target) ** 2)


def test_y_feature_is_the_line_value_on_outcome_tokens_only():
    d, norm = data_and_norm()
    F, T, d_obs, _ = rows(d)
    tok = encode(norm, F, T, d_obs, y_input=True)
    y = physics.line_value(d_obs.numpy(), F.numpy(), T.numpy())
    z = (y - norm["y"]["mean"]) / norm["y"]["std"]
    np.testing.assert_allclose(tok[:, 1::2, 5].numpy(), z, rtol=1e-5, atol=1e-5)
    assert torch.all(tok[:, 0::2, 5] == 0)


def test_y_feature_is_zero_on_padding_rows():
    d, norm = data_and_norm()
    F, T, d_obs, _ = rows(d)
    F[:, 5:], T[:, 5:], d_obs[:, 5:] = 0.0, 0.0, 0.0
    tok = encode(norm, F, T, d_obs, y_input=True)
    assert torch.isfinite(tok).all()
    assert torch.all(tok[:, 11::2, 5] == 0)


def test_model_predict_turns_y_back_into_distance():
    d, norm = data_and_norm()
    torch.manual_seed(0)
    m = PushGPT(ModelConfig(n_layer=2, n_embd=32, n_head=4, token_dim=6, y_input=True, y_output=True)).eval()
    ctx = [Observation(Action(float(d["F"][0, j]), int(d["k"][0, j])), j, float(d["d_clean"][0, j]),
                       float(d["d_obs"][0, j])) for j in range(3)]
    q = Action(float(d["F"][0, 5]), int(d["k"][0, 5]))
    item = TestItem(Cube(float(d["m"][0]), float(d["mu"][0]), 0), q, float(d["d_clean"][0, 5]), ctx)
    got = model_predict(m, [item], norm)[0]
    F = torch.zeros(1, 11, dtype=torch.float64); T = torch.zeros_like(F); dd = torch.zeros_like(F)
    for j, o in enumerate(ctx):
        F[0, j], T[0, j], dd[0, j] = o.action.F, o.action.T, o.d_obs
    F[0, 3], T[0, 3] = q.F, q.T
    tok = encode(norm, F, T, dd, y_input=True)
    tok[:, 7:] = 0.0
    with torch.no_grad():
        y = float(m(tok.float())[0, 6])
    assert abs(got - float(y_to_d(norm, y, q.F, q.T))) < 1e-6


def test_old_checkpoint_config_still_loads():
    cfg = {"n_layer": 2, "n_embd": 32, "n_head": 4, "seq_len": 22, "token_dim": 5}  # V2 format, no y keys
    c = ModelConfig(**cfg)
    assert not c.y_input and not c.y_output

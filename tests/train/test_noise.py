"""Noise in training, noisy datasets, the Bayes noise level and context-loss checkpointing."""

import numpy as np
import pytest
import torch

import cs182_icl.reference.bayes as B
from cs182_icl.model.gpt2 import ModelConfig, PushGPT
from cs182_icl.model.tokens import compute_norm
from cs182_icl.physics import analytic_displacement
from cs182_icl.reference.priors import TRAIN_PRIOR, base_grid
from cs182_icl.train.data import RowSampler, make_synthetic
from cs182_icl.train.loop import train
from cs182_icl.types import Action, Observation
from scripts.make_noisy_dataset import EXTRA, build_e3n, noisy_obs

SIGMA = 0.048
CPU = torch.device("cpu")


def test_sampler_noise_keeps_rows_and_targets_and_gather_is_clean():
    d = make_synthetic(10, 0)
    clean, noisy = RowSampler(d, CPU, 5), RowSampler(d, CPU, 5, noise_sigma=SIGMA)
    for _ in range(3):
        a, b = clean.sample(256), noisy.sample(256)
        assert all(torch.equal(a[i], b[i]) for i in (0, 1, 3))  # same rows, same clean targets
        err = b[2] - b[3]
        assert abs(float(err.std()) - SIGMA) < 0.003 and abs(float(err.mean())) < 0.003
    rows = (torch.arange(10), torch.arange(11).repeat(10, 1))
    assert torch.equal(noisy.gather(*rows)[2], clean.gather(*rows)[2])  # stored values only


def test_best_ctx_checkpoint_follows_context_loss(tmp_path):
    torch.manual_seed(0)
    d = make_synthetic(20, 0)
    norm = compute_norm(d["F"], d["k"], d["d_obs"])
    s = RowSampler(d, CPU, 0, noise_sigma=SIGMA)
    rows = (np.arange(10) % 20, np.stack([np.arange(11)] * 10))
    model = PushGPT(ModelConfig(n_layer=1, n_embd=32, n_head=4))
    recs = train(model, norm, s, s, rows, steps=30, batch=8, eval_every=10, log_every=10, run_dir=tmp_path)
    vals = [r for r in recs if r["type"] == "val"]
    best = min(vals, key=lambda r: r["val_loss_ctx"])
    assert torch.load(tmp_path / "best_ctx.pt", weights_only=False)["step"] == best["step"]
    assert recs[-1]["best_val_ctx"] == best["val_loss_ctx"]


def _brute_noisy_mean(obs, query, sigma, n=1500):
    """Plain dense grid over the prior (uniform in log m and mu)."""
    u, mu, _ = base_grid(TRAIN_PRIOR, n)
    m = np.exp(u)[:, None]
    mu = mu[None, :]
    ll = 0.0
    for o in obs:  # one Gaussian term per distinct measurement
        f = analytic_displacement(m, mu, o.action.F, o.action.T)
        var = sigma**2 + (B.R_MODEL * f + B.TAU_ABS) ** 2
        ll = ll - 0.5 * (o.d_obs - f) ** 2 / var - 0.5 * np.log(var)
    w = np.exp(ll - ll.max())
    return float((w * analytic_displacement(m, mu, query.F, query.T)).sum() / w.sum())


@pytest.mark.parametrize("acts", [[(20.0, 150)], [(14.0, 120), (25.0, 180)],
                                  [(19.0, 150), (19.0, 150), (19.0, 150), (24.0, 110)]])
def test_noisy_bayes_matches_dense_grid(acts):
    rng = np.random.default_rng(1)
    obs = []
    for i, (F, k) in enumerate(acts):  # repeats are fresh measurements (new IDs)
        d = float(analytic_displacement(0.9, 0.45, F, k * 1e-3))
        obs.append(Observation(Action(F, k), i, d, d + SIGMA * float(rng.standard_normal())))
    q = Action(17.5, 170)
    p = B.bayes_predict(obs + [obs[0]], q, sigma_d=SIGMA)  # the exact copy must not count
    assert p.status == "ok"
    assert p.d_pred == pytest.approx(_brute_noisy_mean(obs, q, SIGMA), rel=2e-4)
    assert B.predict_prefixes(obs, q, [len(obs)], sigma_d=SIGMA)[0].d_pred == p.d_pred


def test_noisy_bayes_accepts_negative_observation():
    o = Observation(Action(13.0, 100), 0, 0.02, -0.03)
    p = B.bayes_predict([o], Action(20.0, 150), sigma_d=SIGMA)
    assert p.status == "ok" and p.d_pred > 0


def test_noise_is_fixed_per_measurement_id():
    mid = np.array([[3, 4, 3, -1]])
    clean = np.array([[1.0, 2.0, 1.0, np.nan]])
    a, b = noisy_obs(clean, mid, SIGMA, 7), noisy_obs(clean, mid, SIGMA, 7)
    assert a[0, 0] == a[0, 2] != 1.0 and np.isnan(a[0, 3])
    assert np.array_equal(a, b, equal_nan=True)


def test_e3n_kinds_have_equal_lengths_and_expected_ids():
    e3 = {"condition": np.array(["E3/k=0"]), "item_id": np.array([0]), "cube_id": np.array([5]),
          "m": np.array([0.9]), "mu": np.array([0.4]), "query_F": np.array([19.0]), "query_k": np.array([150]),
          "d_query_clean": np.array([1.0]), "ctx_len": np.array([2]), "ctx_F": np.array([[14.0, 24.0]]),
          "ctx_k": np.array([[120, 180]]), "ctx_measurement_id": np.array([[0, 1]]),
          "ctx_d_clean": np.array([[0.5, 2.0]]), "ctx_d_obs": np.array([[0.5, 2.0]])}
    out = build_e3n(e3, 10, lambda cube, a: a.T, seed=0)
    assert len(out["item_id"]) == 3 * len(EXTRA)
    for cond, n, mids, ks in zip(out["condition"], out["ctx_len"], out["ctx_measurement_id"], out["ctx_k"]):
        kind, extra = cond.split("/")[1], int(cond.split("=")[1])
        assert n == 2 + extra
        used = mids[:n].tolist()
        assert len(set(used)) == (2 if kind == "copy" else n)
        if kind == "newdur":
            assert len(set(ks[:n].tolist())) == n and 150 not in ks[:n]
        else:
            assert set(ks[:n].tolist()) == {120, 180}

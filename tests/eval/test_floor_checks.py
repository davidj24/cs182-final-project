"""scripts/floor_checks.py: Bayes over the training cubes."""

import numpy as np
import pytest

from cs182_icl import physics
from cs182_icl.types import DT
from scripts.floor_checks import train_cube_bayes


def e1_items(m, mu, F, k, qF, qk):
    d = physics.analytic_displacement(m[:, None], mu[:, None], F, k * DT)
    return {"item_id": np.arange(len(m)), "m": m, "mu": mu, "ctx_F": F, "ctx_k": k, "ctx_d_obs": d,
            "query_F": qF, "query_k": qk,
            "d_query_clean": physics.analytic_displacement(m, mu, qF, qk * DT)}


def test_noise_free_bayes_over_training_cubes_finds_the_matching_cube():
    rng = np.random.default_rng(0)
    train = {"m": np.exp(rng.uniform(np.log(0.5), np.log(1.5), 50)), "mu": rng.uniform(0.3, 0.6, 50)}
    pick = np.array([3, 17])
    e1 = e1_items(train["m"][pick], train["mu"][pick], np.array([[14.0, 24.0], [16.0, 22.0]]),
                  np.array([[120, 180], [150, 110]]), np.array([20.0, 19.0]), np.array([130, 170]))
    pred = train_cube_bayes(e1, train, c=2, sigma_d=0.0)
    assert pred == pytest.approx(e1["d_query_clean"], rel=1e-9)


def test_no_context_gives_the_mean_over_training_cubes():
    train = {"m": np.array([0.8, 1.2]), "mu": np.array([0.4, 0.5])}
    e1 = e1_items(np.array([1.0]), np.array([0.45]), np.zeros((1, 1)) + 15.0, np.array([[150]]),
                  np.array([20.0]), np.array([150]))
    want = physics.analytic_displacement(train["m"], train["mu"], 20.0, 150 * DT).mean()
    assert train_cube_bayes(e1, train, c=0, sigma_d=0.0)[0] == pytest.approx(want)

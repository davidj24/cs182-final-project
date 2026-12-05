"""scripts/make_e2_large.py: design, noise rule and disjointness of the larger noisy E2 set."""

import numpy as np
import pytest

from cs182_icl.data import checks
from cs182_icl.physics import analytic_displacement
from cs182_icl.types import PushResult
from scripts.make_e2_large import CUBE_ID0, build_e2_large, check_disjoint
from scripts.make_noisy_dataset import unit_noise

SIGMA, NOISE_SEED, FIRST = 0.048, 7, 10_000


class AnalyticSim:
    """Stand-in for SimCache: the ideal law instead of MuJoCo."""

    def run(self, pairs):
        return [PushResult(float(analytic_displacement(c.m, c.mu, a.F, a.T)), 1.0, 0.0, False) for c, a in pairs]


@pytest.fixture(scope="module")
def e2():
    return build_e2_large(6, 0, FIRST, AnalyticSim(), SIGMA, NOISE_SEED)


def test_design_passes_the_e2_checks(e2):
    checks.check_schema({"e2": e2})
    assert checks.check_e2({"e2": e2}).startswith("6 items")


def test_noise_is_one_fixed_draw_per_measurement(e2):
    mid = e2["ctx_measurement_id"]
    ok = mid >= 0
    want = e2["ctx_d_clean"][ok] + SIGMA * np.array([unit_noise(NOISE_SEED, m) for m in mid[ok]])
    np.testing.assert_allclose(e2["ctx_d_obs"][ok], want, rtol=0, atol=1e-12)
    assert np.isnan(e2["ctx_d_obs"][~ok]).all()
    assert int(mid[ok].min()) >= FIRST


def test_cubes_are_new_and_the_build_is_deterministic(e2):
    assert int(e2["cube_id"].min()) >= CUBE_ID0
    again = build_e2_large(6, 0, FIRST, AnalyticSim(), SIGMA, NOISE_SEED)
    for k in e2:
        np.testing.assert_array_equal(e2[k], again[k])


def test_check_disjoint_rejects_overlap(e2):
    check_disjoint(e2, [({0, 1}, {(1.0, 0.4)})], FIRST)
    with pytest.raises(AssertionError):
        check_disjoint(e2, [({int(e2["cube_id"][0])}, set())], FIRST)
    with pytest.raises(AssertionError):
        check_disjoint(e2, [(set(), {(float(e2["m"][0]), float(e2["mu"][0]))})], FIRST)
    with pytest.raises(AssertionError):
        check_disjoint(e2, [(set(), set())], FIRST + 10**9)

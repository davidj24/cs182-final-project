"""scripts/paired_v2.py: seed averaging, cross-configuration pairing and within-configuration contrasts."""

import math

import numpy as np
import pytest

from scripts.paired_v2 import compare, contrast, seed_mean, seed_stats, within_pairs


def errs(values: dict) -> dict:
    """{(item, condition, c): sq err} from {(item, condition, c): value}."""
    return dict(values)


def test_seed_mean_keeps_only_keys_in_every_seed():
    a = {0: {(1, "E1", 2): 1.0, (2, "E1", 2): 5.0}, 1: {(1, "E1", 2): 3.0}}
    assert seed_mean(a) == {(1, "E1", 2): 2.0}


def test_compare_pairs_on_items_and_reports_seed_spread():
    items = range(40)
    a = {s: {(i, "E1", 2): 2.0 + s for i in items} for s in (0, 1, 2)}
    b = {s: {(i, "E1", 2): 1.0 for i in items} for s in (0, 1, 2)}
    (row,) = compare(a, b)
    assert row["n"] == 40 and row["condition"] == "E1" and row["c"] == 2
    assert row["mean_diff_m2"] == pytest.approx(2.0)  # seed means 3.0 vs 1.0
    assert row["ci_lo"] == pytest.approx(2.0) and row["ci_hi"] == pytest.approx(2.0)
    assert row["n_seed_pairs"] == 3 and row["seed_mean"] == pytest.approx(2.0)
    assert row["seed_se"] == pytest.approx(np.std([1, 2, 3], ddof=1) / math.sqrt(3))


def test_compare_against_a_single_reference_has_no_seed_pairs():
    a = {0: {(i, "E1", 1): float(i) for i in range(10)}, 1: {(i, "E1", 1): float(i) for i in range(10)}}
    ref = {0: {(i, "E1", 1): 0.0 for i in range(10)}}
    (row,) = compare(a, ref, matched_seeds=False)
    assert row["mean_diff_m2"] == pytest.approx(4.5) and row["n_seed_pairs"] == 0
    assert row["ci_lo"] < 4.5 < row["ci_hi"]


def test_contrast_matches_items_at_equal_c():
    e = {0: {}, 1: {}}
    for s in (0, 1):
        for i in range(20):
            e[s][(i, "E2/B", 2)] = 5.0
            e[s][(i, "E2/D", 2)] = 1.0
            e[s][(i, "E2/B", 4)] = 2.0
            e[s][(i, "E2/D", 4)] = 2.0 + s
    pairs, match_c = within_pairs("e2", {"E2/A", "E2/B", "E2/C", "E2/D"})
    rows = {r["c"]: r for r in contrast(e, pairs, match_c)}
    assert rows[2]["mean_diff_m2"] == pytest.approx(4.0) and rows[2]["n"] == 20
    assert rows[4]["mean_diff_m2"] == pytest.approx(-0.5)
    assert rows[4]["seed_mean"] == pytest.approx(-0.5) and rows[4]["n_seed_pairs"] == 2


def test_e3_copies_compare_with_k0_at_its_own_length():
    e = {0: {(i, "E3/k=0", 2): 1.0 for i in range(5)} | {(i, "E3/k=2", 4): 3.0 for i in range(5)}}
    pairs, match_c = within_pairs("e3", {"E3/k=0", "E3/k=2"})
    assert not match_c
    (row,) = contrast(e, pairs, match_c)
    assert row["contrast"] == "k=2 copies minus k=0" and row["mean_diff_m2"] == pytest.approx(2.0)


def test_seed_stats_handles_one_or_no_seed():
    assert seed_stats([])["n_seed_pairs"] == 0
    one = seed_stats([1.5])
    assert one["seed_mean"] == 1.5 and math.isnan(one["seed_se"])


def test_gain_difference_subtracts_bayes_gain_per_item():
    from scripts.paired_v2 import gain_difference
    # items 1..3: model gain (X - Y) = -4 on every seed; Bayes gain = -3, -4, -5 -> differences -1, 0, +1
    model = {s: {} for s in (0, 1)}
    for s in (0, 1):
        for i in (1, 2, 3):
            model[s][(i, "X", 2)] = 1.0 + s
            model[s][(i, "Y", 2)] = 5.0 + s
    bayes = {}
    for i, g in zip((1, 2, 3), (-3.0, -4.0, -5.0)):
        bayes[(i, "X", 2)] = 10.0 + g
        bayes[(i, "Y", 2)] = 10.0
    (row,) = gain_difference(model, bayes, [("x minus y", "X", "Y")])
    assert row["n"] == 3 and row["c"] == 2
    assert row["mean_diff_m2"] == pytest.approx(0.0)
    assert row["model_gain_m2"] == pytest.approx(-4.0) and row["bayes_gain_m2"] == pytest.approx(-4.0)
    assert row["ci_lo"] <= 0.0 <= row["ci_hi"]
    assert row["n_seed_pairs"] == 2 and row["seed_mean"] == pytest.approx(0.0)

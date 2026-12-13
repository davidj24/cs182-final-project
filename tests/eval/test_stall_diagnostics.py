"""scripts/stall_diagnostics.py on a hand-built case."""

import importlib.util
import sys
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    "stall_diagnostics", Path(__file__).resolve().parents[2] / "scripts" / "stall_diagnostics.py")
S = importlib.util.module_from_spec(spec)
sys.modules["stall_diagnostics"] = S
spec.loader.exec_module(S)


def rows(d, err):
    return {(r["quantity"], str(r["bin"])): r["value"] for r in S.anatomy(np.array(d, float), np.array(err, float))}


def test_anatomy_splits_by_true_displacement():
    # four cubes, one per quartile; both seeds err by 1, 2, 3 and 4 mm on them
    d = [4.0, 1.0, 3.0, 2.0]
    err = [[0.004, 0.004], [0.001, 0.001], [0.003, 0.003], [0.002, 0.002]]
    r = rows(d, err)
    assert np.isclose(r[("rmse_mm", "1")], 1.0) and np.isclose(r[("rmse_mm", "4")], 4.0)
    assert np.isclose(r[("mean_d_m", "1")], 1.0) and np.isclose(r[("mean_d_m", "4")], 4.0)
    assert np.isclose(r[("median_rel_err_pct", "2")], 0.1)                      # 2 mm on 2 m
    assert np.isclose(r[("sse_share_pct", "top_half")], 100 * (9 + 16) / 30)    # cubes with d = 3 and 4
    assert np.isclose(r[("rmse_mm", "all")], 1e3 * np.sqrt(30e-6 / 4))
    assert np.isclose(r[("seed_corr", "mean")], 1.0)                             # the seeds agree exactly


def test_seed_correlation_is_negative_when_seeds_err_in_opposite_directions():
    r = rows([1.0, 2.0, 3.0, 4.0], [[0.001, -0.001], [0.002, -0.002], [-0.001, 0.001], [0.003, -0.003]])
    assert np.isclose(r[("seed_corr", "mean")], -1.0)


def test_clip_stats_counts_logged_steps_above_the_clip(tmp_path):
    lines = ['{"type": "train", "step": 50, "grad_norm": 3.0}', '{"type": "train", "step": 100, "grad_norm": 0.5}',
             '{"type": "val", "step": 100, "val_loss": 1.0}', '{"type": "train", "step": 20000, "grad_norm": 0.2}',
             '{"type": "train", "step": 20050, "grad_norm": 1.5}']
    (tmp_path / "metrics.jsonl").write_text("\n".join(lines) + "\n")
    s = S.clip_stats(tmp_path)
    assert s["n_logged"] == 4 and s["clipped_pct"] == 50.0
    assert s["clipped_pct_first_10000"] == 50.0 and s["clipped_pct_after_10000"] == 50.0

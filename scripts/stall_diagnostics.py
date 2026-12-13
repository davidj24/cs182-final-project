"""Two small diagnostics for the noise-free plateau, from files that already exist (CPU, seconds).

    PYTHONPATH=src python scripts/stall_diagnostics.py --data $CS282A_DATA --out results/v2/diagnostics

1. error_anatomy.csv: where each model's E1 error sits. Test cubes are split into quartiles of the true
   displacement; per quartile we give the RMSE, the median relative error and the share of the summed squared
   error. We also give the correlation of the signed errors between training seeds on the same test cubes.
   Input: the per-case predictions written by scripts/probe_cube.py (--cases-out), which hold every model's own
   output next to the probe read-outs.
2. grad_clip.csv: how often the logged gradient norm exceeded the clip (1.0) in the base runs.
   Input: metrics.jsonl of runs/v2_150000/base_s*.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

CONFIGS = ("base", "ctx", "cubes10", "known")
CS = (2, 10)
CLIP = 1.0


def load_model_errors(cases: Path) -> dict:
    """{(config, c): (d_true[n_cubes], err[n_cubes, n_seeds])} with err = model prediction minus truth, metres."""
    seen: dict = {}
    with open(cases, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["config"] in CONFIGS and int(r["c"]) in CS:
                seen[(r["config"], int(r["c"]), int(r["seed"]), int(r["i"]))] = (float(r["d_true"]), float(r["model_pred"]))
    out = {}
    for config in CONFIGS:
        for c in CS:
            seeds = sorted({k[2] for k in seen if k[:2] == (config, c)})
            items = sorted({k[3] for k in seen if k[:2] == (config, c)})
            if not seeds:
                continue
            d = np.array([seen[(config, c, seeds[0], i)][0] for i in items])
            err = np.array([[seen[(config, c, s, i)][1] - seen[(config, c, s, i)][0] for s in seeds] for i in items])
            out[(config, c)] = (d, err)
    return out


def anatomy(d: np.ndarray, err: np.ndarray, n_bins: int = 4) -> list[dict]:
    """Rows of (quantity, bin, value) for one model at one context size.

    d: true displacement per test cube (m). err: signed error per cube and seed (m)."""
    se = (err**2).mean(axis=1)  # squared error averaged over seeds, per cube
    rel = np.sqrt(se) / d
    rows = [{"quantity": "rmse_mm", "bin": "all", "value": 1e3 * np.sqrt(se.mean())}]
    bins = np.array_split(np.argsort(d), n_bins)
    for b, idx in enumerate(bins, 1):
        rows += [{"quantity": "mean_d_m", "bin": b, "value": d[idx].mean()},
                 {"quantity": "rmse_mm", "bin": b, "value": 1e3 * np.sqrt(se[idx].mean())},
                 {"quantity": "median_rel_err_pct", "bin": b, "value": 100 * np.median(rel[idx])},
                 {"quantity": "sse_share_pct", "bin": b, "value": 100 * se[idx].sum() / se.sum()}]
    top = np.concatenate(bins[n_bins // 2:])
    rows.append({"quantity": "sse_share_pct", "bin": "top_half", "value": 100 * se[top].sum() / se.sum()})
    pairs = [np.corrcoef(err[:, a], err[:, b])[0, 1] for a, b in itertools.combinations(range(err.shape[1]), 2)]
    if pairs:
        rows += [{"quantity": "seed_corr", "bin": "mean", "value": float(np.mean(pairs))},
                 {"quantity": "seed_corr", "bin": "min", "value": float(np.min(pairs))}]
    return rows


def clip_stats(run: Path, early: int = 10_000) -> dict:
    """Share of logged training steps whose gradient norm exceeded the clip, overall and in the first steps."""
    steps, norms = [], []
    with open(run / "metrics.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("type") == "train":
                steps.append(r["step"])
                norms.append(r["grad_norm"])
    steps, norms = np.array(steps), np.array(norms)
    return {"run": run.name, "n_logged": len(norms), "clipped_pct": 100 * float((norms > CLIP).mean()),
            f"clipped_pct_first_{early}": 100 * float((norms[steps <= early] > CLIP).mean()),
            f"clipped_pct_after_{early}": 100 * float((norms[steps > early] > CLIP).mean()),
            "median_norm": float(np.median(norms))}


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="$CS282A_DATA")
    ap.add_argument("--cases", type=Path, help="default <data>/results/probe_v1/cases.csv")
    ap.add_argument("--out", type=Path, default=Path("results/v2/diagnostics"))
    a = ap.parse_args(argv)

    rows = []
    for (config, c), (d, err) in load_model_errors(a.cases or a.data / "results" / "probe_v1" / "cases.csv").items():
        for r in anatomy(d, err):
            rows.append({"config": config, "c": c, "n_cubes": len(d), "n_seeds": err.shape[1], **r})
    write(a.out / "error_anatomy.csv", rows)

    runs = sorted((a.data / "runs" / "v2_150000").glob("base_s*"))
    write(a.out / "grad_clip.csv", [clip_stats(r) for r in runs])


if __name__ == "__main__":
    main()

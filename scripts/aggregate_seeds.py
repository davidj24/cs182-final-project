"""Mean and standard error across training seeds for the run_v2.py results.

    python scripts/aggregate_seeds.py --results $CS282A_DATA/results/v2_150000 \
        --runs $CS282A_DATA/runs/v2_150000 --out results/v2

Writes seed_metrics.csv (one row per configuration, checkpoint, test dataset, experiment group,
context length and method), val_summary.csv (validation loss per configuration) and
val_curves.png (positions 1-10, mean and one standard error across seeds). Only finished
evaluations (DONE file) are read; n_seeds says how many went into each row. The standard error is
over training seeds. It does not include test-cube sampling, which the *_paired.csv files describe.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path

TAG = re.compile(r"^(?P<config>.+)_s(?P<seed>\d+)__(?P<ckpt>[^_].*?)__on_(?P<dataset>.+)$")
METRICS = ("mse_m2", "smse_trainvar", "median_rel_err", "n", "n_ok")  # n_ok: cases a method determined


def mean_se(values: list[float]) -> tuple[float, float]:
    n = len(values)
    mean = sum(values) / n
    if n < 2:
        return mean, float("nan")
    return mean, math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1) / n)


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(line for line in f if not line.startswith("#")))


def collect_metrics(results: Path) -> dict:
    """{(config, ckpt, dataset, experiment, group, c, method): {seed: row}}"""
    cells = defaultdict(dict)
    for out in sorted(results.iterdir()):
        m = TAG.match(out.name)
        if not m or not (out / "DONE").exists():
            continue
        for path in sorted(out.glob("*_metrics.csv")):
            for row in read_csv(path):
                key = (m["config"], m["ckpt"], m["dataset"], path.name.removesuffix("_metrics.csv"),
                       row["group"], row["c"], row["method"])
                cells[key][int(m["seed"])] = row
    return cells


def summarize(cells: dict) -> list[dict]:
    rows = []
    for key, by_seed in sorted(cells.items()):
        row = dict(zip(("config", "checkpoint", "dataset", "experiment", "group", "c", "method"), key))
        row["n_seeds"] = len(by_seed)
        for metric in METRICS:
            vals = [float(r[metric]) for r in by_seed.values() if r.get(metric) not in (None, "")]
            vals = [v for v in vals if math.isfinite(v)]
            mean, se = mean_se(vals) if vals else (float("nan"), float("nan"))
            row[f"{metric}_mean"], row[f"{metric}_se"] = mean, se
        rows.append(row)
    return rows


def val_records(runs: Path) -> dict:
    """{config: {seed: [val records]}} for finished runs."""
    out = defaultdict(dict)
    for run in sorted(runs.iterdir()):
        m = re.match(r"^(?P<config>.+)_s(?P<seed>\d+)$", run.name)
        if not m or not (run / "metrics.jsonl").exists():
            continue
        recs = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines() if line.strip()]
        if any(r.get("type") == "final" for r in recs):
            out[m["config"]][int(m["seed"])] = [r for r in recs if r.get("type") == "val"]
    return out


def write(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    write(a.out / "seed_metrics.csv", summarize(collect_metrics(a.results)))

    vals = val_records(a.runs)
    summary = []
    for config, by_seed in sorted(vals.items()):
        for name, pick in (("final", lambda v: v[-1]["val_loss_ctx"]),
                           ("lowest", lambda v: min(r["val_loss_ctx"] for r in v))):
            mean, se = mean_se([pick(v) for v in by_seed.values()])
            summary.append({"config": config, "which": f"{name} val loss, positions 1-10",
                            "n_seeds": len(by_seed), "mean": mean, "se": se})
    write(a.out / "val_summary.csv", summary)
    if not vals:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 3.5))
    for config, by_seed in sorted(vals.items()):
        steps = [r["step"] for r in min(by_seed.values(), key=len)]
        stats = [mean_se([v[i]["val_loss_ctx"] for v in by_seed.values()]) for i in range(len(steps))]
        mean = [s[0] for s in stats]
        se = [0.0 if math.isnan(s[1]) else s[1] for s in stats]
        line, = ax.plot(steps, mean, label=f"{config} (n={len(by_seed)})", lw=1.2)
        ax.fill_between(steps, [max(m - s, 0.1 * m) for m, s in zip(mean, se)], [m + s for m, s in zip(mean, se)],
                        color=line.get_color(), alpha=0.2, lw=0)
    ax.set_yscale("log")
    ax.set_xlabel("training step")
    ax.set_ylabel("validation loss, positions 1-10\n(standardized squared error)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(a.out / "val_curves.png", dpi=200)
    print(f"wrote {a.out / 'val_curves.png'}")


if __name__ == "__main__":
    main()

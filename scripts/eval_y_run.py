"""Evaluate the y-target run against base (and ctx) on the E1 test cubes of pilot_v1. CPU, about a minute.

    PYTHONPATH=src python scripts/eval_y_run.py --data $CS282A_DATA --out results/v2/ytarget

The y run (runs/ytarget_150000/y_s0) gets y = d / (F T^2) on every outcome token and predicts y; its
displacement is d = F_q T_q^2 y (model_predict). Its training loss is the squared error of d, as for base.
Every model is scored through the report's model_predict on the same 100 E1 cubes at every c in E1.

e1.csv     per run, checkpoint and c: n, mse_m2, rmse_mm, smse (mse / pilot training variance) and the
           median relative error
paired.csv y_s0 minus base_s0 (and minus ctx_s0) per c and checkpoint: mean difference in squared error
           over the 100 cubes with a 95% bootstrap interval (2,000 resamples, seed 0), as in the report
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from cs182_icl.eval.cases import load_npz_rows, prefix_cases
from cs182_icl.eval.experiments import E1_CS
from cs182_icl.eval.paired import summarize_diff
from cs182_icl.model.gpt2 import ModelConfig, PushGPT
from cs182_icl.model.predict import model_predict

VAR_PILOT = 2.333411382648144
RUNS = {"y_s0": "ytarget_150000/y_s0", "base_s0": "v2_150000/base_s0", "base_s1": "v2_150000/base_s1",
        "base_s2": "v2_150000/base_s2", "ctx_s0": "v2_150000/ctx_s0"}
CKPTS = ("best_ctx.pt", "last.pt")


def load(run: Path, ckpt: str):
    ck = torch.load(run / ckpt, map_location="cpu", weights_only=False)
    m = PushGPT(ModelConfig(**ck["model_cfg"]))
    m.load_state_dict(ck["model"])
    return m.eval(), ck["norm"], ck.get("step")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    data = a.data.expanduser().resolve()
    a.out.mkdir(parents=True, exist_ok=True)
    rows = load_npz_rows(data / "datasets/pilot_v1/e1.npz")
    sq, e1_rows = {}, []
    for name, rel in RUNS.items():
        for ckpt in CKPTS:
            model, norm, step = load(data / "runs" / rel, ckpt)
            for c in E1_CS:
                cases = prefix_cases(rows, [c])
                y = np.array([cs.target for cs in cases])
                p = model_predict(model, [cs.item for cs in cases], norm)
                err2 = (p - y) ** 2
                sq[(name, ckpt, c)] = err2
                e1_rows.append({"run": name, "checkpoint": ckpt, "step": step, "c": c, "n": len(y),
                                "mse_m2": float(err2.mean()), "rmse_mm": 1000 * float(np.sqrt(err2.mean())),
                                "smse": float(err2.mean()) / VAR_PILOT,
                                "median_rel_err": float(np.median(np.abs(p - y) / y))})
    paired = []
    for other in ("base_s0", "ctx_s0"):
        for ckpt in CKPTS:
            for c in E1_CS:
                s = summarize_diff(sq[("y_s0", ckpt, c)] - sq[(other, ckpt, c)], seed=0)
                paired.append({"a": "y_s0", "b": other, "checkpoint": ckpt, "c": c, "n": s["n"],
                               "mean_diff_m2": s["mean_diff"], "ci_lo": s["ci_lo"], "ci_hi": s["ci_hi"],
                               "rmse_a_mm": 1000 * float(np.sqrt(sq[("y_s0", ckpt, c)].mean())),
                               "rmse_b_mm": 1000 * float(np.sqrt(sq[(other, ckpt, c)].mean()))})
    for path, rs in ((a.out / "e1.csv", e1_rows), (a.out / "paired.csv", paired)):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rs[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rs)
        print(f"wrote {path} ({len(rs)} rows)")
    for r in paired:
        if r["checkpoint"] == "best_ctx.pt":
            print(f"y_s0 vs {r['b']:8s} c={r['c']:2d}: {r['rmse_a_mm']:8.2f} vs {r['rmse_b_mm']:8.2f} mm, "
                  f"diff {1e6 * r['mean_diff_m2']:+9.2f} mm^2 [{1e6 * r['ci_lo']:+9.2f}, {1e6 * r['ci_hi']:+9.2f}]")


if __name__ == "__main__":
    main()

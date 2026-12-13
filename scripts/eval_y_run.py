"""Evaluate the y-target runs against base and ctx on the E1 test cubes of pilot_v1. CPU, a few minutes.

    PYTHONPATH=src python scripts/eval_y_run.py --data $CS282A_DATA --out results/v2/ytarget

The y runs (runs/ytarget_150000/y_s<seed>) get y = d / (F T^2) on every outcome token and predict y; their
displacement is d = F_q T_q^2 y (model_predict). Their training loss is the squared error of d, as for base.
Every model is scored through the report's model_predict on the same 100 E1 cubes at every c in E1.
Seeds present on disk are used (y: 0-2 once trained; base and ctx: 0-2).

e1.csv     per run, checkpoint and c: n, mse_m2, rmse_mm, smse (mse / pilot training variance), median rel. error
agg.csv    per configuration, checkpoint and c: seed mean and SE of smse, RMSE of the seed-mean MSE (mm)
paired.csv y minus base and y minus ctx, per checkpoint and c, as in scripts/paired_v2.py: squared error averaged
           over seeds per test cube, mean difference over the 100 cubes with a 95% bootstrap (2,000 resamples,
           seed 0); plus seed_mean / seed_se of the seed-matched per-seed MSE differences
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
CONFIGS = {"y": "ytarget_150000/y", "base": "v2_150000/base", "ctx": "v2_150000/ctx"}
SEEDS = (0, 1, 2)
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
    sq, e1_rows, seeds = {}, [], {}
    for cfg, prefix in CONFIGS.items():
        seeds[cfg] = [s for s in SEEDS if (data / "runs" / f"{prefix}_s{s}" / "last.pt").exists()]
        for seed in seeds[cfg]:
            for ckpt in CKPTS:
                model, norm, step = load(data / "runs" / f"{prefix}_s{seed}", ckpt)
                for c in E1_CS:
                    cases = prefix_cases(rows, [c])
                    y = np.array([cs.target for cs in cases])
                    p = model_predict(model, [cs.item for cs in cases], norm)
                    err2 = (p - y) ** 2
                    sq[(cfg, seed, ckpt, c)] = err2
                    e1_rows.append({"config": cfg, "seed": seed, "checkpoint": ckpt, "step": step, "c": c,
                                    "n": len(y), "mse_m2": float(err2.mean()),
                                    "rmse_mm": 1000 * float(np.sqrt(err2.mean())), "smse": float(err2.mean()) / VAR_PILOT,
                                    "median_rel_err": float(np.median(np.abs(p - y) / y))})
    se = lambda v: float(np.std(v, ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float("nan")
    agg = []
    for cfg in CONFIGS:
        for ckpt in CKPTS:
            for c in E1_CS:
                mses = np.array([sq[(cfg, s, ckpt, c)].mean() for s in seeds[cfg]])
                agg.append({"config": cfg, "checkpoint": ckpt, "c": c, "n_seeds": len(mses),
                            "smse_mean": float(mses.mean()) / VAR_PILOT, "smse_se": se(mses / VAR_PILOT),
                            "rmse_mm": 1000 * float(np.sqrt(mses.mean())),
                            "rmse_min_mm": 1000 * float(np.sqrt(mses.min())), "rmse_max_mm": 1000 * float(np.sqrt(mses.max()))})
    paired = []
    for other in ("base", "ctx"):
        for ckpt in CKPTS:
            for c in E1_CS:
                a_ = np.mean([sq[("y", s, ckpt, c)] for s in seeds["y"]], axis=0)
                b_ = np.mean([sq[(other, s, ckpt, c)] for s in seeds[other]], axis=0)
                st = summarize_diff(a_ - b_, seed=0)
                common = [s for s in seeds["y"] if s in seeds[other]]
                per_seed = np.array([sq[("y", s, ckpt, c)].mean() - sq[(other, s, ckpt, c)].mean() for s in common])
                paired.append({"a": "y", "b": other, "checkpoint": ckpt, "c": c, "n": st["n"],
                               "n_seeds_a": len(seeds["y"]), "n_seeds_b": len(seeds[other]),
                               "mean_diff_m2": st["mean_diff"], "ci_lo": st["ci_lo"], "ci_hi": st["ci_hi"],
                               "seed_mean_m2": float(per_seed.mean()), "seed_se_m2": se(per_seed), "n_seed_pairs": len(common),
                               "rmse_a_mm": 1000 * float(np.sqrt(a_.mean())), "rmse_b_mm": 1000 * float(np.sqrt(b_.mean()))})
    for path, rs in ((a.out / "e1.csv", e1_rows), (a.out / "agg.csv", agg), (a.out / "paired.csv", paired)):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rs[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rs)
        print(f"wrote {path} ({len(rs)} rows)")
    print("seeds:", seeds)
    for r in paired:
        if r["checkpoint"] == "best_ctx.pt":
            print(f"y vs {r['b']:5s} c={r['c']:2d}: {r['rmse_a_mm']:8.2f} vs {r['rmse_b_mm']:8.2f} mm, "
                  f"diff {1e6 * r['mean_diff_m2']:+9.2f} mm^2 [{1e6 * r['ci_lo']:+9.2f}, {1e6 * r['ci_hi']:+9.2f}]  "
                  f"seed-matched {1e6 * r['seed_mean_m2']:+8.2f} +- {1e6 * r['seed_se_m2']:.2f} (n={r['n_seed_pairs']})")

if __name__ == "__main__":
    main()

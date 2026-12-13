"""One-at-a-time hyperparameter sensitivity check around base (appendix). CPU, a few minutes.

    PYTHONPATH=src python scripts/eval_hsens.py --data $CS282A_DATA --out results/v2/hsens

Runs (seed 0, pilot_v1, 50,000 steps, everything else as base), under runs/hsens_50000/:
  ref_s0      base settings (lr 1e-4, batch 256, weight decay 0.01)
  lr3e-5_s0   --lr 3e-5        lr3e-4_s0   --lr 3e-4
  b64_s0      --batch 64 (sees a quarter of the rows in the same number of steps)
  wd0_s0      --wd 0
plus the three 150k-step base runs (runs/v2_150000/base_s{0,1,2}) for the training-length comparison and the
seed spread. Every model is scored with the report's model_predict at best_ctx.pt (and last.pt) on the 100 E1
test cubes, next to Bayes (training prior, bayes_predict) on the same cases.

e1.csv    run, checkpoint, c: mse_m2, rmse_mm, smse (mse / pilot training variance), median rel. error, and the
          ratio of the model's RMSE to Bayes' RMSE
train.csv run: steps, wall-clock minutes, best-checkpoint step, and gradient clipping. The training log keeps
          the gradient norm of every 50th step (before clipping, as returned by clip_grad_norm_), so the share
          above 1.0 is measured on that 1-in-50 sample, over all logged steps and after warm-up
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from cs182_icl.eval.cases import load_npz_rows, prefix_cases
from cs182_icl.eval.experiments import E1_CS
from cs182_icl.model.gpt2 import ModelConfig, PushGPT
from cs182_icl.model.predict import model_predict
from cs182_icl.reference.bayes import bayes_predict

VAR_PILOT = 2.333411382648144
RUNS = {"ref_s0": "hsens_50000/ref_s0", "lr3e-5_s0": "hsens_50000/lr3e-5_s0", "lr3e-4_s0": "hsens_50000/lr3e-4_s0",
        "b64_s0": "hsens_50000/b64_s0", "wd0_s0": "hsens_50000/wd0_s0",
        "base150k_s0": "v2_150000/base_s0", "base150k_s1": "v2_150000/base_s1", "base150k_s2": "v2_150000/base_s2"}
CKPTS = ("best_ctx.pt", "last.pt")


def load(run: Path, ckpt: str):
    ck = torch.load(run / ckpt, map_location="cpu", weights_only=False)
    m = PushGPT(ModelConfig(**ck["model_cfg"]))
    m.load_state_dict(ck["model"])
    return m.eval(), ck["norm"], ck.get("step")


def train_stats(run: Path) -> dict:
    cfg = json.loads((run / "config.json").read_text())
    recs = [json.loads(line) for line in (run / "metrics.jsonl").open()]
    tr = [r for r in recs if r["type"] == "train"]
    fin = [r for r in recs if r["type"] == "final"][0]
    gn = np.array([r["grad_norm"] for r in tr])
    after = np.array([r["grad_norm"] for r in tr if r["step"] > cfg["warmup_steps"]])
    return {"steps": cfg["steps"], "lr": cfg["lr"], "batch": cfg["batch"], "weight_decay": cfg["weight_decay"],
            "wall_min": fin["wall_s"] / 60, "best_val_ctx": fin["best_val_ctx"],
            "n_logged_steps": len(gn), "clip_share_all": float((gn > 1.0).mean()),
            "clip_share_after_warmup": float((after > 1.0).mean()), "grad_norm_median_after_warmup": float(np.median(after))}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    data = a.data.expanduser().resolve()
    a.out.mkdir(parents=True, exist_ok=True)
    rows = load_npz_rows(data / "datasets/pilot_v1/e1.npz")
    cases = {c: prefix_cases(rows, [c]) for c in E1_CS}
    target = {c: np.array([cs.target for cs in cases[c]]) for c in E1_CS}
    bayes_rmse = {}
    for c in E1_CS:
        p = np.array([bayes_predict(cs.item.context, cs.item.query).d_pred for cs in cases[c]])
        bayes_rmse[c] = float(np.sqrt(np.mean((p - target[c]) ** 2)))
    e1, tr = [], []
    for name, rel in RUNS.items():
        run = data / "runs" / rel
        if not (run / "last.pt").exists():
            print(f"skip {name}: not finished")
            continue
        tr.append({"run": name, **train_stats(run)})
        for ckpt in CKPTS:
            model, norm, step = load(run, ckpt)
            for c in E1_CS:
                p = model_predict(model, [cs.item for cs in cases[c]], norm)
                err2 = (p - target[c]) ** 2
                rmse = float(np.sqrt(err2.mean()))
                e1.append({"run": name, "checkpoint": ckpt, "step": step, "c": c, "n": len(p),
                           "mse_m2": float(err2.mean()), "rmse_mm": 1000 * rmse, "smse": float(err2.mean()) / VAR_PILOT,
                           "median_rel_err": float(np.median(np.abs(p - target[c]) / target[c])),
                           "bayes_rmse_mm": 1000 * bayes_rmse[c], "ratio_to_bayes": rmse / bayes_rmse[c]})
    for path, rs in ((a.out / "e1.csv", e1), (a.out / "train.csv", tr)):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rs[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rs)
        print(f"wrote {path} ({len(rs)} rows)")
    get = {(r["run"], r["checkpoint"], r["c"]): r for r in e1}
    print(f"{'run':13s} " + " ".join(f"c={c:<2d} mm" for c in E1_CS) + "   (best_ctx.pt)")
    for t in tr:
        print(f"{t['run']:13s} " + " ".join(f"{get[(t['run'], 'best_ctx.pt', c)]['rmse_mm']:7.2f}" for c in E1_CS)
              + f"   clip>1: {100 * t['clip_share_after_warmup']:.1f}% after warm-up, {t['wall_min']:.0f} min")
    print(f"{'Bayes':13s} " + " ".join(f"{1000 * bayes_rmse[c]:7.3f}" for c in E1_CS))


if __name__ == "__main__":
    main()

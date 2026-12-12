"""Error-floor checks requested by the reviewers (final report). CPU only.

    PYTHONPATH=src python scripts/floor_checks.py --data $CS282A_DATA --out results/v2/floor

1. known_params.csv: the same transformer architecture trained with the cube's true log m and mu on every
   push token (scripts/train.py --known-params; runs under <data>/runs/final_known/known_s<seed>). It never
   has to infer the cube, so its E1 error is the architecture's own floor. Evaluated at the headline
   checkpoint (best_ctx.pt) on the E1 test cases of pilot_v1, at every c in E1.
2. train_cube_bayes.csv: a Bayes estimator whose prior is the 1,000 training cubes (uniform weights) instead
   of the continuous training prior. Same likelihood as the main Bayes reference
   (N(d_obs; f, sigma_d^2 + tau^2), tau = 9.5e-7 f + 1e-4 m). If the transformer tracked this estimator,
   its floor would be explained by memorizing the training cubes. E1 on pilot_v1 (sigma_d = 0) and
   noise_v1 (sigma_d = 0.0478 m).

Both report mse_m2 and smse (= mse / 2.333411382648144, the shared pilot variance) per c, per seed where
there are seeds.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from cs182_icl import physics
from cs182_icl.eval.experiments import E1_CS
from cs182_icl.model.gpt2 import ModelConfig, PushGPT
from cs182_icl.model.tokens import destandardize, encode
from cs182_icl.types import DT

VAR_PILOT = 2.333411382648144
R_MODEL, TAU_ABS = 9.5e-7, 1e-4


def load_e1(ds: Path) -> dict:
    with np.load(ds / "e1.npz") as z:
        return {k: z[k] for k in z.files}


def known_param_predictions(run: Path, ckpt: str, e1: dict, c: int) -> np.ndarray:
    """Prediction for every E1 item with the first c context pushes and the true (log m, mu)."""
    ck = torch.load(run / ckpt, map_location="cpu", weights_only=False)
    model = PushGPT(ModelConfig(**ck["model_cfg"]))
    model.load_state_dict(ck["model"])
    model.eval()
    norm = ck["norm"]
    n = len(e1["item_id"])
    F = np.zeros((n, 11)); T = np.zeros((n, 11)); d = np.zeros((n, 11))
    F[:, :c], T[:, :c], d[:, :c] = e1["ctx_F"][:, :c], e1["ctx_k"][:, :c] * DT, e1["ctx_d_obs"][:, :c]
    F[:, c], T[:, c] = e1["query_F"], e1["query_k"] * DT  # query push at position c; later slots unused (causal)
    t = lambda a: torch.as_tensor(a, dtype=torch.float32)
    params = (t(np.log(e1["m"])), t(e1["mu"]))
    with torch.no_grad():
        y = model.push_predictions(encode(norm, t(F), t(T), t(d), params))[:, c]
    return destandardize(norm, y.double()).numpy()


def train_cube_bayes(e1: dict, train: dict, c: int, sigma_d: float) -> np.ndarray:
    """Posterior mean over the training cubes (uniform prior) for every E1 item, first c pushes."""
    m, mu = train["m"][None, :], train["mu"][None, :]
    logw = np.zeros((len(e1["item_id"]), len(train["m"])))
    for j in range(c):
        f = physics.analytic_displacement(m, mu, e1["ctx_F"][:, j:j + 1], e1["ctx_k"][:, j:j + 1] * DT)
        var = sigma_d ** 2 + (R_MODEL * f + TAU_ABS) ** 2
        logw += -0.5 * (e1["ctx_d_obs"][:, j:j + 1] - f) ** 2 / var - 0.5 * np.log(var)
    w = np.exp(logw - logw.max(axis=1, keepdims=True))
    w /= w.sum(axis=1, keepdims=True)
    fq = physics.analytic_displacement(m, mu, e1["query_F"][:, None], e1["query_k"][:, None] * DT)
    return (w * fq).sum(axis=1)


def row(**kw) -> dict:
    kw["smse"] = kw["mse_m2"] / VAR_PILOT
    return kw


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ckpt", default="best_ctx.pt")
    a = ap.parse_args(argv)
    data = a.data.expanduser().resolve()
    a.out.mkdir(parents=True, exist_ok=True)

    pilot = data / "datasets" / "pilot_v1"
    e1 = load_e1(pilot)
    rows = []
    runs = sorted(p for p in (data / "runs" / "final_known").glob("known_s*")
                  if (p / a.ckpt).exists() and any('"type": "final"' in ln for ln in (p / "metrics.jsonl").open()))
    for run in runs:
        cfg = json.loads((run / "config.json").read_text())
        assert cfg.get("known_params") is True, run
        for c in E1_CS:
            err = (known_param_predictions(run, a.ckpt, e1, c) - e1["d_query_clean"]) ** 2
            rows.append(row(run=run.name, seed=cfg["seed"], checkpoint=a.ckpt, dataset="pilot_v1", c=c,
                            n=len(err), mse_m2=float(err.mean()), median_rel_err=float(np.median(
                                np.sqrt(err) / e1["d_query_clean"]))))
    write(a.out / "known_params.csv", rows)

    with np.load(pilot / "train.npz") as z:
        train = {k: z[k] for k in ("m", "mu")}
    rows = []
    for ds_name in ("pilot_v1", "noise_v1"):
        ds = data / "datasets" / ds_name
        sigma = float(json.loads((ds / "meta.json").read_text()).get("noise_sigma_d", 0.0))
        e = load_e1(ds)
        for c in E1_CS:
            err = (train_cube_bayes(e, train, c, sigma) - e["d_query_clean"]) ** 2
            rows.append(row(dataset=ds_name, sigma_d=sigma, c=c, n=len(err), mse_m2=float(err.mean()),
                            median_rel_err=float(np.median(np.sqrt(err) / e["d_query_clean"]))))
    write(a.out / "train_cube_bayes.csv", rows)


def write(path: Path, rows: list[dict]) -> None:
    if not rows:
        print(f"skip {path}: no rows")
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


if __name__ == "__main__":
    main()

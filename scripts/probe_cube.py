"""Probe: does the residual stream hold the cube better than the model's output uses it?

    PYTHONPATH=src python scripts/probe_cube.py --data $CS282A_DATA --out results/v2/probe \
        --cases-out $CS282A_DATA/results/probe_v1

For every run (base, ctx, cubes10 and the known-parameter control, seeds 0-2, checkpoint best_ctx.pt) and
three randomly initialised models, at the query push token (position 2c) of every E1 context size c:

1. collect the residual stream after the embedding and after each of the 12 blocks (layers 0-12), plus
   the final LayerNorm of layer 12 (layer 13), which is what the model's linear head reads;
2. fit readouts of the cube (ridge, and ridge plus an MLP on its residual) on rows from the 1,000 pilot_v1 TRAINING cubes (20 random 11-push rows per
   cube, the training row format), with lambda and early stopping on the 100 VALIDATION cubes (the
   fixed validation rows of val.npz);
3. turn the decoded cube into a displacement with the closed-form physics (eval/probe.py plug_in);
4. score on the 100 E1 test cubes of pilot_v1, which no readout or layer choice ever sees.

The layer is chosen per (run, c, target, readout) by the validation plug-in MSE. Controls: readouts on
randomly initialised models, ridge with training labels shuffled across cubes, ridge on the raw input
tokens, and the known-parameter run (it is given the cube, so its probe should be near exact).
Bayes (training prior, bayes_predict) is computed on the same E1 cases for the paired comparison.

Outputs (--out, committed): layers.csv (every layer), selected.csv (validation-chosen layer),
summary.csv (seed means and paired bootstrap against the model and Bayes), probe_cube.png.
Per-case predictions (--cases-out, not committed): cases.csv.gz, bayes_e1.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from cs182_icl.eval.cases import load_npz_rows
from cs182_icl.eval.experiments import E1_CS
from cs182_icl.eval.paired import summarize_diff
from cs182_icl.eval.probe import TARGETS, fit_mlp_layers, fit_ridge_cv, make_targets, plug_in
from cs182_icl.model.activations import residual_stream
from cs182_icl.model.gpt2 import N_PUSHES, ModelConfig, PushGPT
from cs182_icl.model.tokens import destandardize, encode
from cs182_icl.types import DT

VAR_PILOT = 2.333411382648144  # pilot_v1 training variance of d (m^2), the report's standardizer
LAMS = np.logspace(-8, 1, 19)
ROWS_PER_CUBE = 20
ROW_SEED = 0
MLP_TARGETS = ("mmu", "yq")
CONFIGS = {"base": "v2_150000/base", "ctx": "v2_150000/ctx", "cubes10": "v2_150000/cubes10",
           "known": "final_known/known"}


# ------------------------------------------------------------------ data
def load(path: Path) -> dict:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def sample_rows(split: dict, rows_per_cube: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """(row_cube, row_idx): `rows_per_cube` rows of 11 distinct pushes in random order per cube."""
    rng = np.random.default_rng(seed)
    n, P = split["F"].shape
    cube = np.repeat(np.arange(n), rows_per_cube)
    idx = np.stack([rng.permutation(P)[:N_PUSHES] for _ in cube])
    return cube, idx


def rows_from_split(split: dict, cube: np.ndarray, idx: np.ndarray) -> dict:
    g = lambda a: a[cube[:, None], idx]
    return {"F": g(split["F"]), "T": g(split["k"]) * DT, "d_obs": g(split["d_obs"]), "d_clean": g(split["d_clean"]),
            "m": split["m"][cube], "mu": split["mu"][cube], "cube": cube}


def e1_rows(e1: dict, c: int) -> dict:
    """E1 test rows for context size c: first c context pushes, the query at slot c, zeros after."""
    n = len(e1["item_id"])
    F, T, d = np.zeros((n, N_PUSHES)), np.zeros((n, N_PUSHES)), np.zeros((n, N_PUSHES))
    F[:, :c], T[:, :c], d[:, :c] = e1["ctx_F"][:, :c], e1["ctx_k"][:, :c] * DT, e1["ctx_d_obs"][:, :c]
    F[:, c], T[:, c] = e1["query_F"], e1["query_k"] * DT
    return {"F": F, "T": T, "d_obs": d, "m": e1["m"], "mu": e1["mu"]}


def query_of(rows: dict, c: int, e1: dict | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(F_q, T_q, d_q clean) of the push read at position 2c."""
    if e1 is not None:
        return e1["query_F"], e1["query_k"] * DT, e1["d_query_clean"]
    return rows["F"][:, c], rows["T"][:, c], rows["d_clean"][:, c]


def tokens(norm: dict, rows: dict, known: bool, dev, c_max: int | None = None) -> torch.Tensor:
    t = lambda a: torch.as_tensor(a, dtype=torch.float64, device=dev)
    params = (t(np.log(rows["m"])), t(rows["mu"])) if known else None
    tok = encode(norm, t(rows["F"]), t(rows["T"]), t(rows["d_obs"]), params)
    if c_max is not None:  # zero everything after the query push token (as model_predict does)
        tok[:, 2 * c_max + 1:] = 0.0
    return tok.float()


@torch.no_grad()
def activations(model, tok: torch.Tensor, positions, bs: int = 2048) -> torch.Tensor:
    """(n_layer + 2, n, len(positions), d) on the model's device: the residual stream after the embedding
    and each block (layers 0..n_layer), then ln_f of the last one (layer n_layer + 1), which is exactly
    what the linear head reads."""
    def one(t):
        a = residual_stream(model, t, positions)
        return torch.cat([a, model.ln_f(a[-1])[None]], dim=0)
    return torch.cat([one(tok[s:s + bs]) for s in range(0, len(tok), bs)], dim=1)


# ------------------------------------------------------------------ models
def load_run(run: Path, dev):
    ck = torch.load(run / "best_ctx.pt", map_location="cpu", weights_only=False)
    model = PushGPT(ModelConfig(**ck["model_cfg"]))
    model.load_state_dict(ck["model"])
    return model.to(dev).eval(), ck["norm"]


def model_list(data: Path, dev) -> list[dict]:
    out = []
    for cfg, prefix in CONFIGS.items():
        for s in (0, 1, 2):
            run = data / "runs" / f"{prefix}_s{s}"
            out.append({"config": cfg, "seed": s, "run": run.name, "load": (lambda r=run: load_run(r, dev)),
                        "known": cfg == "known"})
    base_norm = torch.load(data / "runs/v2_150000/base_s0/best_ctx.pt", map_location="cpu", weights_only=False)["norm"]
    for s in (0, 1, 2):
        def rand(s=s):
            torch.manual_seed(1000 + s)
            return PushGPT(ModelConfig()).to(dev).eval(), base_norm
        out.append({"config": "random", "seed": s, "run": f"random_s{s}", "load": rand, "known": False})
    return out


# ------------------------------------------------------------------ metrics
def plugin_metrics(d_pred, d_true) -> dict:
    err = d_pred - d_true
    mse = float(np.mean(err**2))
    return {"plugin_mse_m2": mse, "plugin_rmse_mm": 1000 * mse**0.5, "plugin_smse": mse / VAR_PILOT,
            "plugin_median_rel": float(np.median(np.abs(err) / d_true))}


def decode_metrics(name: str, y_pred, y_true) -> dict:
    out = {}
    labels = {"mmu": ("logm", "mu"), "AB": ("A", "B"), "yq": ("yq",), "d": ("d",)}[name]
    for j, lab in enumerate(labels):
        e = y_pred[:, j] - y_true[:, j]
        out[f"rmse_{lab}"] = float(np.sqrt(np.mean(e**2)))
        out[f"r2_{lab}"] = float(1 - np.mean(e**2) / np.var(y_true[:, j]))
    return out


# ------------------------------------------------------------------ Bayes
def bayes_e1(pilot: Path, path: Path) -> dict[tuple[int, int], float]:
    """{(item_id, c): Bayes posterior-mean prediction} on the E1 cases (cached in `path`)."""
    if path.exists():
        with open(path) as f:
            return {(int(r["item_id"]), int(r["c"])): float(r["d_pred"]) for r in csv.DictReader(f)}
    from cs182_icl.reference.bayes import bayes_predict

    out = {}
    for item_id, item in load_npz_rows(pilot / "e1.npz"):
        for c in E1_CS:
            p = bayes_predict(item.context[:c], item.query)
            assert p.status == "ok", (item_id, c, p)
            out[(item_id, c)] = float(p.d_pred)
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["item_id", "c", "d_pred"])
        w.writerows([(i, c, repr(v)) for (i, c), v in sorted(out.items())])
    return out


# ------------------------------------------------------------------ main loop
def probe_model(spec, tr, va, e1, dev, mlp_steps: int, log) -> tuple[list[dict], list[dict]]:
    """All readouts for one model. Returns (layer rows, per-case rows at the selected layer)."""
    model, norm = spec["load"]()
    pos = [2 * c for c in E1_CS]
    A_tr = activations(model, tokens(norm, tr, spec["known"], dev), pos)
    A_va = activations(model, tokens(norm, va, spec["known"], dev), pos)
    layer_rows, case_rows = [], []
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(tr["m"][::ROWS_PER_CUBE]))  # cube-level label shuffle (control)
    tr_shuf_cube = perm[tr["cube"]]
    for ci, c in enumerate(E1_CS):
        te = e1_rows(e1, c)
        A_te = activations(model, tokens(norm, te, spec["known"], dev, c_max=c), [2 * c])[:, :, 0]
        with torch.no_grad():
            model_pred = destandardize(norm, model.head(A_te[-1]).squeeze(-1).double().cpu().numpy())
        Fq_tr, Tq_tr, dq_tr = query_of(tr, c)
        Fq_va, Tq_va, dq_va = query_of(va, c)
        Fq_te, Tq_te, dq_te = query_of(None, c, e1)
        Xtr, Xva = A_tr[:, :, ci], A_va[:, :, ci]
        np_tr, np_va, np_te = (x.double().cpu().numpy() for x in (Xtr, Xva, A_te))
        base = {"config": spec["config"], "seed": spec["seed"], "run": spec["run"], "c": c}
        for name in TARGETS:
            Ytr = make_targets(name, tr["m"], tr["mu"], Fq_tr, Tq_tr, dq_tr)
            Yva = make_targets(name, va["m"], va["mu"], Fq_va, Tq_va, dq_va)
            Yte = make_targets(name, e1["m"], e1["mu"], Fq_te, Tq_te, dq_te)
            controls = [("none", Ytr)]
            if name in MLP_TARGETS and spec["config"] != "random":
                Ytr_shuf = make_targets(name, tr["m"][::ROWS_PER_CUBE][tr_shuf_cube], tr["mu"][::ROWS_PER_CUBE][tr_shuf_cube],
                                        Fq_tr, Tq_tr, dq_tr)
                controls.append(("shuffled", Ytr_shuf))
            for control, Yfit in controls:
                per_layer, ridge_tr = [], []
                for L in range(Xtr.shape[0]):
                    xtr, xva, xte = np_tr[L], np_va[L], np_te[L]
                    fit, _ = fit_ridge_cv(xtr, Yfit, xva, Yva, LAMS)
                    per_layer.append((L, fit.predict(xva), fit.predict(xte), {"lambda": fit.lam}))
                    ridge_tr.append(fit.predict(xtr))
                layer_rows += summarize_layers(base, name, "ridge", control, per_layer, Yva, Yte,
                                               (Fq_va, Tq_va, dq_va), (Fq_te, Tq_te, dq_te), case_rows, model_pred)
                if control == "none":
                    ridge = (np.stack(ridge_tr), np.stack([q[1] for q in per_layer]), np.stack([q[2] for q in per_layer]))
            if name in MLP_TARGETS:  # ridge + MLP fitted to the ridge residual, per layer
                rtr, rva, rte = ridge
                predict, _ = fit_mlp_layers(Xtr, Ytr[None] - rtr, Xva, Yva[None] - rva, steps=mlp_steps, seed=0)
                pva, pte = rva + predict(Xva), rte + predict(A_te)
                per_layer = [(L, pva[L], pte[L], {}) for L in range(Xtr.shape[0])]
                layer_rows += summarize_layers(base, name, "mlp", "none", per_layer, Yva, Yte,
                                               (Fq_va, Tq_va, dq_va), (Fq_te, Tq_te, dq_te), case_rows, model_pred)
        mm = plugin_metrics(model_pred, dq_te)
        log(f"  {spec['run']} c={c}: model rmse {mm['plugin_rmse_mm']:.2f} mm")
    del A_tr, A_va
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return layer_rows, case_rows


def summarize_layers(base, name, readout, control, per_layer, Yva, Yte, q_va, q_te, case_rows, model_pred):
    rows = []
    best_L, best_val = None, np.inf
    for L, pva, pte, extra in per_layer:
        val_mse = float(np.mean((plug_in(name, pva, q_va[0], q_va[1]) - q_va[2]) ** 2))
        d_te = plug_in(name, pte, q_te[0], q_te[1])
        r = dict(base, target=name, readout=readout, control=control, layer=L, val_plugin_mse_m2=val_mse,
                 **extra, **plugin_metrics(d_te, q_te[2]), **decode_metrics(name, pte, Yte))
        rows.append(r)
        if val_mse < best_val:
            best_L, best_val = L, val_mse
    for r in rows:
        r["selected"] = int(r["layer"] == best_L)
    L, _, pte, _ = per_layer[best_L]
    d_te = plug_in(name, pte, q_te[0], q_te[1])
    for i in range(len(d_te)):
        case_rows.append(dict(base, target=name, readout=readout, control=control, layer=best_L, i=i,
                              d_pred=float(d_te[i]), d_true=float(q_te[2][i]), model_pred=float(model_pred[i]),
                              y_pred=";".join(f"{v:.10g}" for v in pte[i])))
    return rows


def raw_input_baseline(norm, tr, va, e1, dev) -> list[dict]:
    """Ridge on the raw (encoded) tokens 0..2c, flattened: what a linear readout of the inputs gives."""
    rows = []
    tok_tr, tok_va = tokens(norm, tr, False, dev).cpu().numpy(), tokens(norm, va, False, dev).cpu().numpy()
    for c in E1_CS:
        tok_te = tokens(norm, e1_rows(e1, c), False, dev, c_max=c).cpu().numpy()
        flat = lambda t: t[:, : 2 * c + 1].reshape(len(t), -1).astype(np.float64)
        q_tr, q_va, q_te = query_of(tr, c), query_of(va, c), query_of(None, c, e1)
        for name in TARGETS:
            Ytr = make_targets(name, tr["m"], tr["mu"], *q_tr)
            Yva = make_targets(name, va["m"], va["mu"], *q_va)
            Yte = make_targets(name, e1["m"], e1["mu"], *q_te)
            fit, _ = fit_ridge_cv(flat(tok_tr), Ytr, flat(tok_va), Yva, LAMS)
            pva, pte = fit.predict(flat(tok_va)), fit.predict(flat(tok_te))
            val_mse = float(np.mean((plug_in(name, pva, q_va[0], q_va[1]) - q_va[2]) ** 2))
            rows.append(dict(config="raw_inputs", seed=0, run="raw_inputs", c=c, target=name, readout="ridge",
                             control="none", layer=-1, val_plugin_mse_m2=val_mse, **{"lambda": fit.lam},
                             **plugin_metrics(plug_in(name, pte, q_te[0], q_te[1]), q_te[2]),
                             **decode_metrics(name, pte, Yte), selected=1))
    return rows


# ------------------------------------------------------------------ summary
def summarize(selected: list[dict], cases: list[dict], bayes: dict, e1: dict) -> list[dict]:
    """Per (config, c, target, readout, control): seed mean/SE of RMSE, and the paired bootstrap over
    test cubes of seed-averaged squared error: plug-in minus model, plug-in minus Bayes."""
    item_ids = e1["item_id"]
    by_key = defaultdict(lambda: defaultdict(dict))  # key -> seed -> arrays
    for r in cases:
        k = (r["config"], r["c"], r["target"], r["readout"], r["control"])
        by_key[k][r["seed"]].setdefault("d", np.zeros(len(item_ids)))[r["i"]] = r["d_pred"]
        by_key[k][r["seed"]].setdefault("m", np.zeros(len(item_ids)))[r["i"]] = r["model_pred"]
    out = []
    for k, seeds in sorted(by_key.items(), key=lambda kv: tuple(map(str, kv[0]))):
        config, c, target, readout, control = k
        y = e1["d_query_clean"]
        bay = np.array([bayes[(int(i), c)] for i in item_ids])
        se_p = np.mean([(s["d"] - y) ** 2 for s in seeds.values()], axis=0)
        se_m = np.mean([(s["m"] - y) ** 2 for s in seeds.values()], axis=0)
        se_b = (bay - y) ** 2
        per_seed_p = [np.mean((s["d"] - y) ** 2) for s in seeds.values()]
        per_seed_m = [np.mean((s["m"] - y) ** 2) for s in seeds.values()]
        n_s = len(seeds)
        sd = lambda a: float(np.std(a, ddof=1) / np.sqrt(len(a))) if len(a) > 1 else float("nan")
        layers = sorted({r["layer"] for r in selected if (r["config"], r["c"], r["target"], r["readout"], r["control"]) == k})
        row = {"config": config, "c": c, "target": target, "readout": readout, "control": control, "n_seeds": n_s,
               "layers": "/".join(map(str, layers)),
               "plugin_rmse_mm": 1000 * float(np.mean(per_seed_p)) ** 0.5,
               "plugin_smse_mean": float(np.mean(per_seed_p)) / VAR_PILOT, "plugin_smse_se": sd(np.array(per_seed_p) / VAR_PILOT),
               "model_rmse_mm": 1000 * float(np.mean(per_seed_m)) ** 0.5,
               "model_smse_mean": float(np.mean(per_seed_m)) / VAR_PILOT, "model_smse_se": sd(np.array(per_seed_m) / VAR_PILOT),
               "bayes_rmse_mm": 1000 * float(np.mean(se_b)) ** 0.5, "bayes_smse": float(np.mean(se_b)) / VAR_PILOT}
        for lab, other in (("vs_model", se_m), ("vs_bayes", se_b)):
            s = summarize_diff(se_p - other, seed=0)
            row.update({f"{lab}_mean_diff_m2": s["mean_diff"], f"{lab}_ci_lo": s["ci_lo"], f"{lab}_ci_hi": s["ci_hi"]})
        if config != "random":
            diffs = [a - b for a, b in zip(per_seed_p, per_seed_m)]
            row.update({"vs_model_seed_mean_m2": float(np.mean(diffs)), "vs_model_seed_se_m2": sd(np.array(diffs))})
        out.append(row)
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cases-out", type=Path, required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--mlp-steps", type=int, default=2000)
    ap.add_argument("--only", nargs="*", default=None, help="run names to probe (default: all)")
    a = ap.parse_args(argv)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device(a.device)
    data = a.data.expanduser().resolve()
    pilot = data / "datasets" / "pilot_v1"
    meta = json.loads((pilot / "meta.json").read_text())
    assert meta["dataset_hash"].startswith("f722c512bae19c38"), meta["dataset_hash"]
    a.out.mkdir(parents=True, exist_ok=True)
    a.cases_out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:7.1f}s] {s}", flush=True)

    train, val, e1 = load(pilot / "train.npz"), load(pilot / "val.npz"), load(pilot / "e1.npz")
    tr = rows_from_split(train, *sample_rows(train, ROWS_PER_CUBE, ROW_SEED))
    va = rows_from_split(val, val["row_cube"], val["row_idx"])
    assert not set(train["cube_id"]) & set(e1["cube_id"]) and not set(val["cube_id"]) & set(e1["cube_id"])
    log(f"probe rows: train {len(tr['m'])} ({len(train['m'])} cubes), val {len(va['m'])}, E1 test {len(e1['m'])}")

    bayes = bayes_e1(pilot, a.cases_out / "bayes_e1.csv")
    log("bayes on E1 ready")

    layer_rows, case_rows = [], []
    specs = [s for s in model_list(data, dev) if a.only is None or s["run"] in a.only]
    for spec in specs:
        log(f"probing {spec['run']}")
        lr, cr = probe_model(spec, tr, va, e1, dev, a.mlp_steps, log)
        layer_rows += lr
        case_rows += cr
    base_norm = torch.load(data / "runs/v2_150000/base_s0/best_ctx.pt", map_location="cpu", weights_only=False)["norm"]
    raw = raw_input_baseline(base_norm, tr, va, e1, dev)
    layer_rows += raw

    selected = [r for r in layer_rows if r["selected"]]
    write_csv(a.out / "layers.csv", layer_rows)
    write_csv(a.out / "selected.csv", selected)
    write_csv(a.out / "summary.csv", summarize(selected, case_rows, bayes, e1))
    write_csv(a.cases_out / "cases.csv", case_rows)
    log("done")


if __name__ == "__main__":
    main()

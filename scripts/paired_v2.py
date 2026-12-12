"""Paired per-test-cube comparisons for the V2 seed matrix.

    PYTHONPATH=src:scripts python scripts/paired_v2.py --data $CS282A_DATA --out results/v2/paired

For every trained run (runs/v2_<steps>/<config>_s<seed>) and one checkpoint (default best_ctx.pt, the
headline rule), predicts every test case on CPU and caches the predictions under
<data>/results/v2_cases/. Squared errors are then averaged over the seeds a configuration has, per
test case, and compared on the same test cubes:

  config_vs_config.csv     configuration A minus B (for example ctx minus base), per experiment cell
  within_config.csv        contrasts inside one configuration (and inside training-prior Bayes, config
                           bayes_train): E2 same-force minus distinct-force, E3N fresh (or
                           new-duration) minus copy, E3 k copies minus none
  model_vs_reference.csv   transformer minus a reference estimator (Bayes, physics fit)
  gain_vs_bayes.csv        difference of differences: a within-configuration contrast of the transformer
                           minus the same contrast of training-prior Bayes, per test cube (added for the
                           final report: tests whether the model's gain from information equals Bayes')

Columns: n (test cubes), mean_diff_m2 (mean over cubes of the seed-averaged difference in squared
error), ci_lo/ci_hi (95% bootstrap over cubes, 2,000 resamples, seed 0), and, where both sides have
several seeds, seed_mean/seed_se/n_seed_pairs: the per-seed difference (seed-matched) averaged over
cubes, then the mean and standard error over seeds. The bootstrap interval treats the seed-averaged
models as fixed; seed_se is the training-seed variation. Neither includes the other.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from cs182_icl.eval import experiments as ex
from cs182_icl.eval.cases import load_npz_rows, prefix_cases, rows_as_cases
from cs182_icl.eval.paired import summarize_diff

# dataset -> experiments evaluated on it
EXPERIMENTS = {"pilot_v1": ("e1", "e2", "e3", "e4"), "cubes10_v1": ("e1", "e2", "e3", "e4"),
               "noise_v1": ("e1", "e2", "e3", "e3n", "e4"), "noise_e2big_v1": ("e2",)}
# (A, B, dataset of A, dataset of B): A minus B on the same test cubes
CONFIG_PAIRS = [("ctx", "base", "pilot_v1", "pilot_v1"), ("cubes10", "base", "cubes10_v1", "pilot_v1"),
                ("fp32", "base", "pilot_v1", "pilot_v1"), ("noise", "base", "noise_v1", "noise_v1"),
                ("noise", "base", "noise_e2big_v1", "noise_e2big_v1")]
# configuration -> datasets it is evaluated on here
EVAL_ON = {"base": ("pilot_v1", "noise_v1", "noise_e2big_v1"), "ctx": ("pilot_v1",), "cubes10": ("cubes10_v1",),
           "fp32": ("pilot_v1",), "noise": ("noise_v1", "noise_e2big_v1")}
REFERENCES = ("bayes_train", "physics_fit")


# ------------------------------------------------------------------ cases
def load_cases(ds: Path, exp: str) -> list:
    if exp in ("e1", "e4"):
        return prefix_cases(load_npz_rows(ds / f"{exp}.npz"), ex.E1_CS if exp == "e1" else ex.E4_CS)
    return rows_as_cases(load_npz_rows(ds / f"{exp}.npz"))


def case_signature(case) -> tuple:
    """What defines a test case apart from IDs: cube, query, context actions and observed values."""
    it = case.item
    return (case.item_id, case.c, it.condition, it.cube.m, it.cube.mu, it.query.F, it.query.k, it.d_query_clean,
            tuple((o.action.F, o.action.k, o.d_obs) for o in it.context))


def case_key(case) -> tuple:
    return (case.item_id, case.item.condition, case.c)


# ------------------------------------------------------------------ statistics (pure, tested)
def seed_mean(per_seed: dict[int, dict[tuple, float]]) -> dict[tuple, float]:
    """{seed: {case key: squared error}} -> {case key: mean over seeds}, keys present in every seed."""
    keys = set.intersection(*(set(v) for v in per_seed.values()))
    return {k: float(np.mean([v[k] for v in per_seed.values()])) for k in keys}


def group_of(key: tuple) -> tuple[str, int]:
    return key[1], key[2]  # (condition, c)


def compare(a: dict[int, dict], b: dict[int, dict], *, matched_seeds: bool = True) -> list[dict]:
    """A minus B per (condition, c), paired on item_id. a, b: {seed: {case key: sq err}}."""
    ma, mb = seed_mean(a), seed_mean(b)
    common = sorted(set(ma) & set(mb))
    groups = defaultdict(list)
    for k in common:
        groups[group_of(k)].append(k)
    shared = sorted(set(a) & set(b)) if matched_seeds else []
    rows = []
    for (cond, c), keys in sorted(groups.items()):
        st = summarize_diff(np.array([ma[k] - mb[k] for k in keys]), seed=0)
        per_seed = [float(np.mean([a[s][k] - b[s][k] for k in keys])) for s in shared]
        rows.append({"condition": cond, "c": c, "n": st["n"], "mean_diff_m2": st["mean_diff"],
                     "ci_lo": st["ci_lo"], "ci_hi": st["ci_hi"], **seed_stats(per_seed)})
    return rows


def contrast(errs: dict[int, dict], pairs: list[tuple[str, str, str]], match_c: bool = True) -> list[dict]:
    """Within one configuration: condition X minus condition Y on the same items.
    pairs: (label, condition X, condition Y). match_c: compare at equal c (else Y at its only c)."""
    m = seed_mean(errs)
    seeds = sorted(errs)
    rows = []
    for label, cx, cy in pairs:
        cs = sorted({k[2] for k in m if k[1] == cx})
        for c in cs:
            xs = {k[0]: k for k in m if k[1] == cx and k[2] == c}
            ys = {k[0]: k for k in m if k[1] == cy and (k[2] == c if match_c else True)}
            items = sorted(set(xs) & set(ys))
            if not items:
                continue
            st = summarize_diff(np.array([m[xs[i]] - m[ys[i]] for i in items]), seed=0)
            per_seed = [float(np.mean([errs[s][xs[i]] - errs[s][ys[i]] for i in items])) for s in seeds]
            rows.append({"contrast": label, "c": c, "n": st["n"], "mean_diff_m2": st["mean_diff"],
                         "ci_lo": st["ci_lo"], "ci_hi": st["ci_hi"], **seed_stats(per_seed)})
    return rows


def gain_difference(model: dict[int, dict], bayes: dict[tuple, float], pairs: list[tuple[str, str, str]],
                    match_c: bool = True) -> list[dict]:
    """(model X - model Y) - (Bayes X - Bayes Y) per item, then mean over items with a bootstrap interval.

    model: {seed: {case key: sq err}}; bayes: {case key: sq err}. Model errors are averaged over seeds
    per case (as in contrast()); per-seed values give seed_mean/seed_se."""
    m = seed_mean(model)
    seeds = sorted(model)
    rows = []
    for label, cx, cy in pairs:
        for c in sorted({k[2] for k in m if k[1] == cx}):
            def pick(d, cond, cc):
                return {k[0]: k for k in d if k[1] == cond and (k[2] == cc if (match_c or cond == cx) else True)}
            mx, my, bx, by = pick(m, cx, c), pick(m, cy, c), pick(bayes, cx, c), pick(bayes, cy, c)
            items = sorted(set(mx) & set(my) & set(bx) & set(by))
            if not items:
                continue
            bgain = {i: bayes[bx[i]] - bayes[by[i]] for i in items}
            st = summarize_diff(np.array([m[mx[i]] - m[my[i]] - bgain[i] for i in items]), seed=0)
            per_seed = [float(np.mean([model[s][mx[i]] - model[s][my[i]] - bgain[i] for i in items])) for s in seeds]
            rows.append({"contrast": label, "c": c, "n": st["n"], "mean_diff_m2": st["mean_diff"],
                         "ci_lo": st["ci_lo"], "ci_hi": st["ci_hi"],
                         "model_gain_m2": float(np.mean([m[mx[i]] - m[my[i]] for i in items])),
                         "bayes_gain_m2": float(np.mean(list(bgain.values()))), **seed_stats(per_seed)})
    return rows


def seed_stats(per_seed: list[float]) -> dict:
    n = len(per_seed)
    if n == 0:
        return {"n_seed_pairs": 0, "seed_mean": float("nan"), "seed_se": float("nan")}
    se = float(np.std(per_seed, ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    return {"n_seed_pairs": n, "seed_mean": float(np.mean(per_seed)), "seed_se": se}


def within_pairs(exp: str, conditions: set[str]) -> tuple[list, bool]:
    if exp == "e2":
        return [("same-force minus distinct-force, familiar-force query (A-C)", "E2/A", "E2/C"),
                ("same-force minus distinct-force, new-force query (B-D)", "E2/B", "E2/D")], True
    if exp == "e3n":
        out = []
        for k in (0, 1, 2, 4, 8):
            if f"E3N/copy/k={k}" in conditions:
                out += [(f"fresh minus copy, k={k}", f"E3N/fresh/k={k}", f"E3N/copy/k={k}"),
                        (f"new duration minus copy, k={k}", f"E3N/newdur/k={k}", f"E3N/copy/k={k}")]
        return out, True
    if exp == "e3":
        return [(f"k={k} copies minus k=0", f"E3/k={k}", "E3/k=0") for k in (1, 2, 4)
                if f"E3/k={k}" in conditions], False
    return [], True


# ------------------------------------------------------------------ predictions
def model_errors(run: Path, ckpt: str, ds: Path, exp: str, cases: list, cache_dir: Path) -> dict[tuple, float]:
    from cs182_icl.eval.predictors import ModelPredictor
    from pilot_load_run import load_checked

    cache_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads((ds / "meta.json").read_text())
    f = cache_dir / f"{run.name}__{ckpt.removesuffix('.pt')}__{ds.name}__{exp}.npz"
    sha = __import__("hashlib").sha256((run / ckpt).read_bytes()).hexdigest()
    if f.exists():
        z = np.load(f)
        if str(z["ckpt_sha256"]) == sha and str(z["dataset_hash"]) == meta["dataset_hash"] and len(z["d_pred"]) == len(cases):
            return errors_from(cases, z["d_pred"])
    model, norm, _, _ = load_checked(run, ckpt, os.environ.get("CS282A_DEVICE", "cpu"))
    pred = np.array([p.d_pred for p in ModelPredictor(model, norm).predict_batch(cases)])
    tmp = f.with_suffix(".tmp.npz")
    np.savez(tmp, d_pred=pred, ckpt_sha256=sha, dataset_hash=meta["dataset_hash"])
    tmp.rename(f)
    return errors_from(cases, pred)


def errors_from(cases: list, pred) -> dict[tuple, float]:
    return {case_key(cs): float((p - cs.target) ** 2) for cs, p in zip(cases, pred) if np.isfinite(p)}


def reference_errors(name: str, ds: Path, cases: list, read_dirs: list[Path], scratch: Path) -> dict[tuple, float]:
    """Reference predictions from an earlier evaluation's ref_cache (computed if absent)."""
    from cs182_icl.eval.cache import RefCache
    from cs182_icl.eval.cli import reference_predictors
    from cs182_icl.eval.predictors import bayes_status

    meta = json.loads((ds / "meta.json").read_text())
    preds = {p.name: p for p in reference_predictors()}
    bayes, _ = bayes_status(float(meta.get("noise_sigma_d", 0.0)))
    if bayes is not None:
        preds[bayes.name] = bayes
    if name not in preds:
        return {}
    cache = RefCache(scratch, read_dirs)
    out = cache.get_or_compute(preds[name], cases)
    return {case_key(cs): float((p.d_pred - cs.target) ** 2) for cs, p in zip(cases, out) if p.status == "ok"}


# ------------------------------------------------------------------ main
def write(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=os.environ.get("CS282A_DATA"))
    ap.add_argument("--steps", type=int, default=150_000)
    ap.add_argument("--ckpt", default="best_ctx.pt")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    data = a.data.expanduser().resolve()
    runs, results = data / "runs" / f"v2_{a.steps}", data / "results" / f"v2_{a.steps}"
    cache_dir = data / "results" / "v2_cases"
    scratch = data / "results" / "v2_cases_refs"
    a.out.mkdir(parents=True, exist_ok=True)

    finished = defaultdict(dict)  # config -> {seed: run dir}
    for run in sorted(runs.iterdir()):
        m = re.match(r"^(?P<config>[a-z0-9]+)_s(?P<seed>\d+)$", run.name)
        if m and (run / a.ckpt).exists() and any('"type": "final"' in ln for ln in (run / "metrics.jsonl").open()):
            finished[m["config"]][int(m["seed"])] = run
    print("finished runs:", {k: sorted(v) for k, v in finished.items()})

    cases, errs = {}, defaultdict(dict)  # errs[(config, dataset, exp)] = {seed: {key: sq err}}
    for config, by_seed in finished.items():
        for ds_name in EVAL_ON.get(config, ()):
            ds = data / "datasets" / ds_name
            if not ds.exists():
                continue
            for exp in EXPERIMENTS[ds_name]:
                if (ds_name, exp) not in cases:
                    cases[(ds_name, exp)] = load_cases(ds, exp)
                for seed, run in by_seed.items():
                    errs[(config, ds_name, exp)][seed] = model_errors(run, a.ckpt, ds, exp, cases[(ds_name, exp)], cache_dir)

    def same_cases(d1, d2, exp):
        s1 = [case_signature(c) for c in cases[(d1, exp)]]
        s2 = [case_signature(c) for c in cases[(d2, exp)]]
        return s1 == s2

    rows = []
    for ca, cb, da, db in CONFIG_PAIRS:
        for exp in EXPERIMENTS[da]:
            ka, kb = (ca, da, exp), (cb, db, exp)
            if ka not in errs or kb not in errs:
                continue
            if da != db and not same_cases(da, db, exp):
                print(f"skip {ca} vs {cb} on {exp}: test cases differ between {da} and {db}")
                continue
            for r in compare(errs[ka], errs[kb]):
                rows.append({"a": ca, "b": cb, "dataset": da if da == db else f"{da}|{db}", "experiment": exp,
                             "checkpoint": a.ckpt, "n_seeds_a": len(errs[ka]), "n_seeds_b": len(errs[kb]), **r})
    write(a.out / "config_vs_config.csv", rows)

    refs = {}  # (reference, dataset, exp) -> {0: {case key: sq err}}
    for ds_name, exp in sorted(cases):
        read = sorted({p.parent for p in results.glob(f"*__on_{ds_name}/DONE")} |
                      {d for d in [data / "results" / f"v2_refs_{ds_name}"] if d.exists()})
        for ref in REFERENCES:
            ref_err = reference_errors(ref, data / "datasets" / ds_name, cases[(ds_name, exp)], read, scratch)
            if ref_err:
                refs[(ref, ds_name, exp)] = {0: ref_err}

    rows = []
    sources = [(k, e) for k, e in errs.items()] + [(k, e) for k, e in refs.items() if k[0] == "bayes_train"]
    for (config, ds_name, exp), e in sorted(sources):
        pairs, match_c = within_pairs(exp, {c.item.condition for c in cases[(ds_name, exp)]})
        for r in contrast(e, pairs, match_c):
            rows.append({"config": config, "dataset": ds_name, "experiment": exp,
                         "checkpoint": a.ckpt if config not in REFERENCES else "", "n_seeds": len(e), **r})
    write(a.out / "within_config.csv", rows)

    rows = []
    for (config, ds_name, exp), e in sorted(errs.items()):
        for ref in REFERENCES:
            if (ref, ds_name, exp) not in refs:
                continue
            for r in compare(e, refs[(ref, ds_name, exp)], matched_seeds=False):
                rows.append({"config": config, "reference": ref, "dataset": ds_name, "experiment": exp,
                             "checkpoint": a.ckpt, "n_seeds": len(e), **r})
    write(a.out / "model_vs_reference.csv", rows)

    rows = []
    for (config, ds_name, exp), e in sorted(errs.items()):
        if ("bayes_train", ds_name, exp) not in refs:
            continue
        pairs, match_c = within_pairs(exp, {c.item.condition for c in cases[(ds_name, exp)]})
        for r in gain_difference(e, refs[("bayes_train", ds_name, exp)][0], pairs, match_c):
            rows.append({"config": config, "dataset": ds_name, "experiment": exp, "checkpoint": a.ckpt,
                         "n_seeds": len(e), **r})
    write(a.out / "gain_vs_bayes.csv", rows)


if __name__ == "__main__":
    main()

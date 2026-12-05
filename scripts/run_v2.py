"""Train and evaluate the V2 run matrix. Safe to re-run: finished steps are skipped.

    python scripts/run_v2.py --data $CS282A_DATA --priority 1            # 150,000 steps, seeds 0,1,2
    python scripts/run_v2.py --data $CS282A_DATA --priority 1 --dry-run  # list what would run

Needs the datasets in <data>/datasets (report/v2/RUN_5090.md). Writes
<data>/runs/v2_<steps>/<config>_s<seed>/ and <data>/results/v2_<steps>/<config>_s<seed>__<ckpt>__on_<dataset>/.
An interrupted training run or evaluation is renamed to *.partialN and started again from the beginning.
Then: python scripts/aggregate_seeds.py --results <data>/results/v2_<steps> --runs <data>/runs/v2_<steps> --out <dir>
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]

# name -> (priority, training dataset, extra train.py arguments, seeds, datasets to evaluate on)
CONFIGS = {
    "base": (1, "pilot_v1", [], (0, 1, 2), ("pilot_v1", "noise_v1")),
    "ctx": (1, "pilot_v1", ["--loss-first-pos", "1"], (0, 1, 2), ("pilot_v1",)),
    "noise": (1, "noise_v1", [], (0, 1, 2), ("noise_v1",)),
    "cubes10": (2, "cubes10_v1", [], (0, 1, 2), ("cubes10_v1",)),
    "fp32": (3, "pilot_v1", ["--matmul", "float32"], (0,), ("pilot_v1",)),
}
CKPTS = ("best_ctx.pt", "last.pt", "best.pt")  # headline first, then sensitivity rows


def finished_training(run: Path) -> bool:
    log = run / "metrics.jsonl"
    if not log.exists():
        return False
    recs = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
    kinds = {r.get("type") for r in recs}
    return "final" in kinds and "stopped_early" not in kinds


def set_aside(path: Path) -> None:
    n = 1
    while path.with_name(f"{path.name}.partial{n}").exists():
        n += 1
    path.rename(path.with_name(f"{path.name}.partial{n}"))


def jobs(priority: int, only: list[str] | None, seeds: list[int] | None):
    """Seed by seed within each priority, so every configuration has seed 0 before any has seed 1."""
    chosen = [(n, c) for n, c in CONFIGS.items() if (n in only if only else c[0] <= priority)]
    for p in sorted({c[0] for _, c in chosen}):
        for seed in (0, 1, 2):
            for name, cfg in chosen:
                if cfg[0] == p and seed in cfg[3] and (seeds is None or seed in seeds):
                    yield name, seed, cfg


def eval_experiments(dataset_dir: Path) -> str:
    return "e1,e2,e3,e4" + (",e3n" if (dataset_dir / "e3n.npz").exists() else "")


def earlier_results(results: Path, data: Path, dataset: str) -> list[str]:
    """--reuse-cache arguments: finished evaluations of the same dataset hold the reference predictions
    (the cache key covers the reference code and the test cases, so a stale entry cannot be picked up)."""
    dirs = [data / "results" / f"v2_refs_{dataset}"]
    dirs += sorted(p.parent for p in results.glob(f"*__on_{dataset}/DONE"))
    return [x for d in dirs if (d / "ref_cache").is_dir() for x in ("--reuse-cache", str(d))][:4]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=os.environ.get("CS282A_DATA"))
    ap.add_argument("--steps", type=int, default=150_000)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--priority", type=int, default=1, help="run configurations up to this priority")
    ap.add_argument("--only", nargs="*", choices=list(CONFIGS), help="named configurations instead")
    ap.add_argument("--seeds", nargs="*", type=int)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if not a.data:
        sys.exit("--data or CS282A_DATA is required")
    data = Path(a.data).expanduser().resolve()
    if a.steps >= 20_000 and not a.dry_run and not torch.cuda.is_available():
        sys.exit("no CUDA GPU visible to PyTorch; refusing to start long runs on the CPU (check nvidia-smi)")
    plan = list(jobs(a.priority, a.only, a.seeds))
    needed = {d for _, _, c in plan for d in (c[1], *c[4])}
    missing = sorted(d for d in needed if not (data / "datasets" / d / "meta.json").exists())
    if missing:
        sys.exit(f"missing datasets in {data / 'datasets'}: {', '.join(missing)}")
    runs, results, logs = data / "runs" / f"v2_{a.steps}", data / "results" / f"v2_{a.steps}", data / "logs"
    for d in (runs, results, logs):
        d.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CS282A_DATA=str(data),
               PYTHONPATH=os.pathsep.join([str(REPO / "src"), str(REPO / "scripts"), os.environ.get("PYTHONPATH", "")]))
    env.pop("CS282A_BAYES_PREDICTOR", None)
    env.setdefault("CS282A_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")  # model inference

    def call(cmd, log: Path, extra_env=None) -> bool:
        print(time.strftime("%H:%M:%S"), log.stem, flush=True)
        if a.dry_run:
            print("   ", " ".join(map(str, cmd)))
            return True
        with open(log, "w") as f:
            code = subprocess.run([sys.executable, *map(str, cmd)], cwd=REPO, env={**env, **(extra_env or {})},
                                  stdout=f, stderr=subprocess.STDOUT).returncode
        if code:
            print(f"    FAILED (exit {code}); see {log}", flush=True)
        return code == 0

    failed = []
    for name, seed, (_, train_set, extra, _, eval_sets) in plan:
        rid = f"{name}_s{seed}"
        run = runs / rid
        if not finished_training(run):
            if run.exists() and not a.dry_run:
                set_aside(run)
            ok = call([REPO / "scripts/train.py", "--dataset", data / "datasets" / train_set, "--steps", a.steps,
                       "--seed", seed, "--eval-every", a.eval_every, "--runs-root", runs, "--run-id", rid, *extra],
                      logs / f"v2_{a.steps}_train_{rid}.log")
            if not ok:
                failed.append(rid)
                continue
        for ckpt in CKPTS:
            for ds in eval_sets:
                tag = f"{rid}__{ckpt.removesuffix('.pt')}__on_{ds}"
                out = results / tag
                if (out / "DONE").exists():
                    continue
                if out.exists() and not a.dry_run:
                    set_aside(out)
                ok = call([REPO / "scripts/eval_run.py", "--dataset-dir", data / "datasets" / ds, "--out-dir", out,
                           "--experiments", eval_experiments(data / "datasets" / ds),
                           "--model-loader", "pilot_load_run:load", *earlier_results(results, data, ds)],
                          logs / f"v2_{a.steps}_eval_{tag}.log",
                          {"CS282A_RUN_DIR": str(run), "CS282A_CKPT": ckpt})
                if ok and not a.dry_run:
                    (out / "DONE").write_text("")
                elif not ok:
                    failed.append(tag)
    print(f"{len(plan)} runs planned; failures: {failed or 'none'}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()

"""Evaluate finished V2 runs on the larger noisy E2 set (scripts/make_e2_large.py). Safe to re-run.

    python scripts/eval_e2big_v2.py --data $CS282A_DATA

For each finished base and noise run (runs/v2_<steps>/) and each checkpoint, writes
results/v2_<steps>/<run>__<ckpt>__on_noise_e2big_v1/ (E2 only) in the layout run_v2.py uses, so
aggregate_seeds.py picks it up. Model inference runs on the CPU by default (--device), so this can run
while run_v2.py trains. Reference predictions are read from results/v2_refs_noise_e2big_v1 when present.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

from run_v2 import CKPTS, finished_training, set_aside  # noqa: E402

DATASET = "noise_e2big_v1"
CONFIGS = ("base", "noise")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=os.environ.get("CS282A_DATA"))
    ap.add_argument("--steps", type=int, default=150_000)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    data = a.data.expanduser().resolve()
    ds = data / "datasets" / DATASET
    runs, results, logs = data / "runs" / f"v2_{a.steps}", data / "results" / f"v2_{a.steps}", data / "logs"
    refs = data / "results" / f"v2_refs_{DATASET}"
    env = dict(os.environ, CS282A_DATA=str(data), CS282A_DEVICE=a.device, OMP_NUM_THREADS="4",
               PYTHONPATH=os.pathsep.join([str(REPO / "src"), str(REPO / "scripts")]))
    env.pop("CS282A_BAYES_PREDICTOR", None)
    failed, done = [], 0
    for config in CONFIGS:
        for seed in (0, 1, 2):
            run = runs / f"{config}_s{seed}"
            if not finished_training(run):
                continue
            for ckpt in CKPTS:
                tag = f"{run.name}__{ckpt.removesuffix('.pt')}__on_{DATASET}"
                out = results / tag
                if (out / "DONE").exists():
                    continue
                if out.exists():
                    set_aside(out)
                cmd = [sys.executable, REPO / "scripts/eval_run.py", "--dataset-dir", ds, "--out-dir", out,
                       "--experiments", "e2", "--model-loader", "pilot_load_run:load"]
                if (refs / "ref_cache").is_dir():
                    cmd += ["--reuse-cache", refs]
                with open(logs / f"v2_{a.steps}_eval_{tag}.log", "w") as f:
                    code = subprocess.run(list(map(str, cmd)), cwd=REPO, stdout=f, stderr=subprocess.STDOUT,
                                          env={**env, "CS282A_RUN_DIR": str(run), "CS282A_CKPT": ckpt}).returncode
                if code:
                    failed.append(tag)
                    print(f"FAILED {tag} (exit {code})", flush=True)
                else:
                    (out / "DONE").write_text("")
                    done += 1
                    print(f"done {tag}", flush=True)
    print(f"{done} evaluations written; failures: {failed or 'none'}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()

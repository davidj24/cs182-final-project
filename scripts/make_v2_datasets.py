"""Build the three V2 datasets in <data>/datasets and check that they match the reference copies.

    python scripts/make_v2_datasets.py --data $CS282A_DATA

pilot_v1 (the V1 data), noise_v1 (noisy validation and test sets) and cubes10_v1 (10,000 training
cubes). Datasets that already exist are only checked. A hash mismatch means the test data would not
be the data the reported results use: stop and copy the datasets from the machine that has them.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

EXPECTED = {  # meta.json dataset_hash: sha256 over the array contents of every file
    "pilot_v1": "f722c512bae19c386748f9396fb85a5c968e06fa7ac77f728a36832833559918",
    "noise_v1": "f2183d8e42e91eb96963c36fc2fffb7063bf84dd6264e2b64f4d378c61baacd7",
    "cubes10_v1": "caeef8fc2d923b44ac34aaf2eeff9bf2f1cfad61d47fe03065fc1e6e3e45516b",
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=os.environ.get("CS282A_DATA"))
    a = ap.parse_args()
    if not a.data:
        sys.exit("--data or CS282A_DATA is required")
    data = Path(a.data).expanduser().resolve()
    root = data / "datasets"
    root.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CS282A_DATA=str(data))
    workers = str(min(16, os.cpu_count() or 4))
    pilot = [REPO / "scripts/make_pilot_dataset.py", "--seed", "0", "--workers", workers]
    commands = {
        "pilot_v1": [*pilot, "--version", "pilot_v1"],
        "noise_v1": [REPO / "scripts/make_noisy_dataset.py", "--source", root / "pilot_v1", "--version", "noise_v1",
                     "--workers", workers],
        "cubes10_v1": [*pilot, "--version", "cubes10_v1", "--train", "10000"],
    }
    bad = []
    for name, cmd in commands.items():
        meta = root / name / "meta.json"
        if not meta.exists():
            print(f"building {name} ...", flush=True)
            log = data / f"make_{name}.log"
            with open(log, "w") as f:
                code = subprocess.run([sys.executable, *map(str, cmd)], cwd=REPO, env=env, stdout=f,
                                      stderr=subprocess.STDOUT).returncode
            if code:
                sys.exit(f"{name}: build failed, see {log}")
        got = json.loads(meta.read_text())["dataset_hash"]
        print(f"{name:<11} {'OK' if got == EXPECTED[name] else 'HASH MISMATCH'}  {got[:16]}")
        if got != EXPECTED[name]:
            bad.append(name)
    sys.exit(f"mismatch: {', '.join(bad)}" if bad else 0)


if __name__ == "__main__":
    main()

"""Larger noisy E2 test set (evaluation only), written to a NEW dataset directory.

    python scripts/make_e2_large.py --source $CS282A_DATA/datasets/noise_v1 --version noise_e2big_v1 \
        --exclude $CS282A_DATA/datasets/cubes10_v1

Added after the 50-cube noisy E2 set turned out to have little power, even for the Bayes reference.
It does not replace that set; both are reported. The new set has the same design as E2 (cells A-D,
PROTOCOL section 9, src/cs182_icl/data/build.py plan_e2) and the same noise rule as noise_v1
(sigma_d and noise seed copied from the source, one draw per measurement_id). Its cubes come from a
random stream no other dataset uses, get cube IDs no other split uses, and are checked to differ from
every training and validation cube of the source and of each --exclude dataset.

train.npz and val.npz are copied unchanged from the source, so normalization and the training-set
variance used by the metrics are the source's. Only e2.npz is new; it is the only test file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from cs182_icl.data import checks  # noqa: E402
from cs182_icl.data.build import Ids, SimCache, _cubes, pack_rows, plan_e2  # noqa: E402
from cs182_icl.data.store import content_sha256, file_sha256, git_provenance  # noqa: E402
from make_noisy_dataset import noisy_obs  # noqa: E402

STREAM = 11  # build.py STREAMS uses 1-10; 11 is used only here
CUBE_ID0 = 1_000_000  # above every cube ID in pilot_v1 and cubes10_v1


def max_measurement_id(ds: Path) -> int:
    best = -1
    for f in sorted(ds.glob("*.npz")):
        a = np.load(f)
        for key in ("measurement_id", "ctx_measurement_id"):
            if key in a:
                best = max(best, int(a[key].max()))
    return best


def known_cubes(ds: Path) -> tuple[set[int], set[tuple[float, float]]]:
    """Cube IDs and (m, mu) pairs of a dataset's train and val splits."""
    ids, params = set(), set()
    for split in ("train", "val"):
        a = np.load(ds / f"{split}.npz")
        ids |= {int(x) for x in a["cube_id"]}
        params |= {(float(m), float(mu)) for m, mu in zip(a["m"], a["mu"])}
    return ids, params


def build_e2_large(n: int, seed: int, first_id: int, sim, sigma: float, noise_seed: int,
                   cube_id0: int = CUBE_ID0) -> dict:
    """e2.npz arrays for n new cubes: clean outcomes from `sim` (SimCache-like), then fixed noise."""
    rng = np.random.default_rng([seed, STREAM])
    ids = Ids()
    ids.n = first_id
    cubes = _cubes(rng, n, cube_id0)
    arrays, _flags = pack_rows(plan_e2(cubes, rng, ids), sim)
    arrays["ctx_d_obs"] = noisy_obs(arrays["ctx_d_clean"], arrays["ctx_measurement_id"], sigma, noise_seed)
    return arrays


def check_disjoint(e2: dict, others: list[tuple[set[int], set[tuple[float, float]]]], first_id: int) -> None:
    cube_ids = {int(x) for x in e2["cube_id"]}
    params = {(float(m), float(mu)) for m, mu in zip(e2["m"], e2["mu"])}
    for ids, ps in others:
        assert not cube_ids & ids, "a new test cube ID is also a training or validation cube ID"
        assert not params & ps, "a new test cube has the (m, mu) of a training or validation cube"
    mid = e2["ctx_measurement_id"]
    assert int(mid[mid >= 0].min()) >= first_id, "measurement IDs overlap the source dataset's"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, type=Path, help="noisy dataset whose train/val/noise to reuse")
    ap.add_argument("--version", required=True, help="new directory name, next to --source")
    ap.add_argument("--exclude", nargs="*", type=Path, default=[], help="other datasets whose train/val cubes to avoid")
    ap.add_argument("--n", type=int, default=500, help="number of E2 items (cubes)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--allow-dirty", action="store_true")
    a = ap.parse_args(argv)

    src = a.source
    final = src.parent / a.version
    if final.exists() or Path(str(final) + ".tmp").exists():
        sys.exit(f"{final} exists; datasets are write-once")
    meta = json.loads((src / "meta.json").read_text())
    sigma = float(meta["noise_sigma_d"])
    if sigma <= 0:
        sys.exit("source dataset has no observation noise")
    prov = git_provenance(REPO, require_clean=not a.allow_dirty)
    seed = int(meta["generation_seed"])
    first_id = 1 + max(max_measurement_id(d) for d in [src, *a.exclude])

    sim = SimCache(a.workers, seed)
    e2 = build_e2_large(a.n, seed, first_id, sim, sigma, int(meta["noise_seed"]))
    check_disjoint(e2, [known_cubes(d) for d in [src, *a.exclude]], first_id)
    results = [checks.check_schema({"e2": e2}), checks.check_e2({"e2": e2})]

    tmp = Path(str(final) + ".tmp")
    tmp.mkdir()
    for name in ("train", "val"):
        shutil.copyfile(src / f"{name}.npz", tmp / f"{name}.npz")
    np.savez(tmp / "e2.npz", **e2)
    names = ("train", "val", "e2")
    content = {f"{n}.npz": content_sha256(dict(np.load(tmp / f"{n}.npz"))) for n in names}
    meta.update(
        version=a.version, dataset_version=a.version,
        e2_large={"n_items": a.n, "random_stream": [seed, STREAM], "cube_id0": CUBE_ID0,
                  "first_measurement_id": first_id, "source": str(src), "source_hash": meta.get("dataset_hash"),
                  "excluded": [str(d) for d in a.exclude],
                  "note": "added after the 50-cube noisy E2 set showed little power; evaluation only"},
        counts={"train": meta["counts"]["train"], "val": meta["counts"]["val"], "e2": int(len(e2["item_id"]))},
        cube_id_ranges={**{k: v for k, v in meta["cube_id_ranges"].items() if k in ("train", "val")},
                        "e2": [int(e2["cube_id"].min()), int(e2["cube_id"].max()) + 1]},
        npz_sha256={f"{n}.npz": file_sha256(tmp / f"{n}.npz") for n in names},
        content_sha256=content, checks_passed=list(results), **prov,
    )
    meta["dataset_hash"] = hashlib.sha256("".join(f"{k}:{v}\n" for k, v in sorted(content.items())).encode()).hexdigest()
    (tmp / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    tmp.rename(final)
    print(f"dataset written to {final}\n{results[1]}\ndataset_hash = {meta['dataset_hash']}")


if __name__ == "__main__":
    main()

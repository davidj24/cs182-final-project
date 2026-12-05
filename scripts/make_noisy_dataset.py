"""Noisy copy of a noise-free dataset (PROTOCOL sections 5 and 9), written to a NEW directory.

    python scripts/make_noisy_dataset.py --source $CS282A_DATA/datasets/pilot_v1 --version noise_v1

sigma_d = 0.05 x median clean training displacement. train.npz is copied unchanged (training adds
fresh noise per sampled row); val and test observations get fixed noise, one draw per
measurement_id, so an exact copy keeps its noisy value. Targets and normalization are unchanged.

Adds e3n.npz, the equal-length redundancy test: each E3 item's two base pushes followed by n extra
observations, n in {0,1,2,4,8}, of one kind:
  copy    exact copies of the base observations (same measurement_id and value)
  fresh   new measurements of the same actions (new ID, same clean outcome, new noise)
  newdur  the same forces with new durations (new simulator outcome, new noise)
"""

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from cs182_icl.data import sampling as S  # noqa: E402
from cs182_icl.data.build import SimCache  # noqa: E402
from cs182_icl.data.store import content_sha256, file_sha256, git_provenance  # noqa: E402
from cs182_icl.types import Action, Cube  # noqa: E402

NOISE_FRACTION = 0.05
KINDS = ("copy", "fresh", "newdur")
EXTRA = (0, 1, 2, 4, 8)
TESTS = ("e1", "e2", "e3", "e4", "e4_cellD")


def unit_noise(noise_seed: int, measurement_id: int) -> float:
    """Standard normal draw that depends only on (noise_seed, measurement_id)."""
    return float(np.random.default_rng([noise_seed, int(measurement_id)]).standard_normal())


def noisy_obs(d_clean, measurement_id, sigma: float, noise_seed: int):
    """d_clean + sigma * noise wherever measurement_id >= 0 (padding is left as it is)."""
    out = np.array(d_clean, dtype=np.float64, copy=True)
    mid = np.asarray(measurement_id)
    for idx in zip(*np.nonzero(mid >= 0)):
        out[idx] += sigma * unit_noise(noise_seed, mid[idx])
    return out


def build_e3n(e3: dict, next_id: int, outcome, seed: int) -> dict:
    """Arrays for e3n.npz (clean values; noise is added afterwards). `outcome(cube, action)`
    returns the clean displacement of a new push."""
    base_rows = np.nonzero(e3["condition"] == "E3/k=0")[0]
    rng = np.random.default_rng([seed, 31])
    n_max = max(EXTRA)
    rows = []  # (source row, condition, [(F, k, measurement_id, d_clean)])
    for i in base_rows:
        if int(e3["ctx_len"][i]) != 2:
            raise ValueError("E3/k=0 rows must hold exactly the two base pushes")
        base = [(float(e3["ctx_F"][i, j]), int(e3["ctx_k"][i, j]), int(e3["ctx_measurement_id"][i, j]),
                 float(e3["ctx_d_clean"][i, j])) for j in range(2)]
        cube = Cube(float(e3["m"][i]), float(e3["mu"][i]), int(e3["cube_id"][i]))
        used = {base[0][1], base[1][1], int(e3["query_k"][i])}
        pool = [k for k in range(S.K_RANGE[0], S.K_RANGE[1] + 1) if k not in used]
        durations = [int(k) for k in rng.choice(pool, size=n_max, replace=False)]
        extra = {"copy": [base[j % 2] for j in range(n_max)], "fresh": [], "newdur": []}
        for j in range(n_max):
            F, k, _, d = base[j % 2]
            extra["fresh"].append((F, k, next_id, d))
            next_id += 1
            extra["newdur"].append((F, durations[j], next_id, outcome(cube, Action(F, durations[j]))))
            next_id += 1
        for kind in KINDS:
            for n in EXTRA:
                rows.append((int(i), f"E3N/{kind}/k={n}", base + extra[kind][:n]))

    src = np.array([r[0] for r in rows])
    out = {k: e3[k][src].copy() for k in e3 if not k.startswith("ctx_") and k != "condition"}
    out["condition"] = np.array([r[1] for r in rows], dtype="<U32")
    out["ctx_len"] = np.array([len(r[2]) for r in rows], np.int64)
    cmax = int(out["ctx_len"].max())
    full = lambda dt, fill: np.full((len(rows), cmax), fill, dtype=dt)
    out.update(ctx_F=full(np.float64, np.nan), ctx_k=full(np.int64, -1), ctx_measurement_id=full(np.int64, -1),
               ctx_d_clean=full(np.float64, np.nan))
    for r, (_, _, ctx) in enumerate(rows):
        for j, (F, k, mid, d) in enumerate(ctx):
            out["ctx_F"][r, j], out["ctx_k"][r, j] = F, k
            out["ctx_measurement_id"][r, j], out["ctx_d_clean"][r, j] = mid, d
    out["ctx_d_obs"] = out["ctx_d_clean"].copy()
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", required=True, help="noise-free dataset directory")
    ap.add_argument("--version", required=True, help="name of the new directory, next to --source")
    ap.add_argument("--noise-seed", type=int, default=20261204)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--allow-dirty", action="store_true")
    a = ap.parse_args(argv)

    src = Path(a.source)
    final = src.parent / a.version
    if final.exists():
        sys.exit(f"{final} exists; datasets are write-once")
    meta = json.loads((src / "meta.json").read_text())
    if float(meta.get("noise_sigma_d", 0.0)) != 0.0:
        sys.exit("source dataset is already noisy")
    prov = git_provenance(REPO, require_clean=not a.allow_dirty)
    load = lambda n: dict(np.load(src / f"{n}.npz"))
    train = load("train")
    sigma = NOISE_FRACTION * float(np.median(train["d_clean"]))

    arrays = {"val": load("val")}
    arrays["val"]["d_obs"] = noisy_obs(arrays["val"]["d_clean"], arrays["val"]["measurement_id"], sigma, a.noise_seed)
    sets = {n: load(n) for n in TESTS}
    next_id = 1 + max(int(train["measurement_id"].max()), int(arrays["val"]["measurement_id"].max()),
                      *(int(s["ctx_measurement_id"].max()) for s in sets.values()))
    sim = SimCache(a.workers, int(meta["generation_seed"]))
    sets["e3n"] = build_e3n(sets["e3"], next_id, lambda c, act: sim.run([(c, act)])[0].d, a.noise_seed)
    for name, s in sets.items():
        s["ctx_d_obs"] = noisy_obs(s["ctx_d_clean"], s["ctx_measurement_id"], sigma, a.noise_seed)
        arrays[name] = s

    tmp = src.parent / (a.version + ".tmp")
    tmp.mkdir()
    shutil.copyfile(src / "train.npz", tmp / "train.npz")
    for name, arr in arrays.items():
        np.savez(tmp / f"{name}.npz", **arr)
    names = ["train", *arrays]
    content = {f"{n}.npz": content_sha256(train if n == "train" else arrays[n]) for n in names}
    meta.update(
        version=a.version, dataset_version=a.version, noise_sigma_d=sigma,
        noise_rule=f"sigma_d = {NOISE_FRACTION} x median clean training displacement; train.npz is clean "
                   "(noise is drawn at sampling time); val/test noise depends on (noise_seed, measurement_id)",
        noise_seed=a.noise_seed, noise_source_dataset=str(src), noise_source_dataset_hash=meta.get("dataset_hash"),
        npz_sha256={f"{n}.npz": file_sha256(tmp / f"{n}.npz") for n in names},
        content_sha256=content, checks_passed=[], **prov,
    )
    meta["counts"]["e3n"] = int(len(arrays["e3n"]["item_id"]))
    meta["dataset_hash"] = hashlib.sha256("".join(f"{k}:{v}\n" for k, v in sorted(content.items())).encode()).hexdigest()
    (tmp / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    tmp.rename(final)
    print(f"noisy dataset written to {final}\nsigma_d = {sigma!r} m  dataset_hash = {meta['dataset_hash']}")


if __name__ == "__main__":
    main()

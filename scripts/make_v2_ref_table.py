"""Print the report's Bayes-reference table, noise-free against noisy test sets (standard library only).

    python scripts/make_v2_ref_table.py

Reads results/v2/refs_pilot_v1/ and results/v2/refs_noise_v1/, written by
`scripts/eval_run.py --dataset-dir <dataset>` without a model. Standardized MSE is mse_m2 divided by
the training variance of d. Paired rows are differences of squared error on the same cubes with a 95%
bootstrap interval over cubes.
"""

import csv
import re
from pathlib import Path

REFS = Path(__file__).resolve().parents[1] / "results" / "v2"


def read(path: Path) -> tuple[list[str], list[dict]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [x for x in lines if x.startswith("#")], list(csv.DictReader(x for x in lines if not x.startswith("#")))


def bayes(dataset: str, experiment: str) -> tuple[float, dict]:
    header, rows = read(REFS / f"refs_{dataset}" / f"{experiment}_metrics.csv")
    var = None
    for row in rows:  # Var(d) = mse / standardized mse on any row where both are non-zero
        if row["method"] == "bayes_train" and float(row["smse_trainvar"]) > 0:
            var = float(row["mse_m2"]) / float(row["smse_trainvar"])
            break
    return var, {(r["group"], r["c"]): float(r["smse_trainvar"]) for r in rows if r["method"] == "bayes_train"}


def main():
    wanted = {
        "e1": [("E1", c) for c in ("0", "1", "2", "4", "8", "10")],
        "e2": [(f"E2/{cell}", c) for cell, c in (("B", "2"), ("D", "2"), ("B", "4"), ("D", "4"))],
        "e3n": [(f"E3N/{kind}/k={k}", str(2 + k)) for k in (0, 2, 8) for kind in ("copy", "fresh", "newdur")],
    }
    print("Bayes (training prior), standardized MSE\n")
    print(f"{'condition':<22}{'c':>3}{'noise-free':>14}{'noisy':>14}")
    for experiment, keys in wanted.items():
        noisy = bayes("noise_v1", experiment)[1]
        clean = bayes("pilot_v1", experiment)[1] if experiment != "e3n" else {}
        for key in keys:
            first = f"{clean[key]:14.2e}" if key in clean else f"{'-':>14}"
            print(f"{key[0]:<22}{key[1]:>3}{first}{noisy[key]:14.2e}")
    var = bayes("noise_v1", "e1")[0]
    print("\nPaired differences on noisy test sets, standardized, 95% interval (Bayes)")
    for name in ("e2_paired", "e3n_paired"):
        for r in read(REFS / "refs_noise_v1" / f"{name}.csv")[1]:
            if r["method_a"].startswith("bayes") and not re.search("k=0", r["group"]):
                print(f"{r['comparison']:<45}{r['group']:<12} c={r['c']:>2}  "
                      f"{float(r['mean_diff_sqerr_m2']) / var:10.2e} [{float(r['ci_lo']) / var:10.2e}, "
                      f"{float(r['ci_hi']) / var:10.2e}]")


if __name__ == "__main__":
    main()

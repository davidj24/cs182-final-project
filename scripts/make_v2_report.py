"""Figures and tables of report V2 from the committed CSVs in results/v2/ (CPU, seconds).

    python scripts/make_v2_report.py                          # figures -> report/v2/figures, tables -> report/v2/tables
    python scripts/make_v2_report.py --export-curves --runs $CS282A_DATA/runs/v2_150000   # refresh results/v2/curves.csv first

Inputs: results/v2/agg/seed_metrics.csv and val_summary.csv (scripts/aggregate_seeds.py),
results/v2/paired/*.csv (scripts/paired_v2.py), results/v2/curves.csv (--export-curves).
Every number in the V2 tables is printed from these files; nothing is typed in by hand.
Headline checkpoint: best_ctx (lowest validation loss over positions 1-10), fixed before the runs.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "results" / "v2"
FIG = REPO / "report" / "v2" / "figures"
TAB = REPO / "report" / "v2" / "tables"
HEAD = "best_ctx"
CONFIG_LABEL = {"base": "base", "ctx": "ctx (loss on positions 1--10)", "noise": "noise",
                "cubes10": "cubes10 (10$\\times$ cubes)", "fp32": "fp32 (one seed)"}
COLORS = {"base": "#1f77b4", "ctx": "#ff7f0e", "noise": "#2ca02c", "cubes10": "#9467bd", "fp32": "#8c564b",
          "bayes_train": "#000000", "physics_fit": "#7f7f7f"}
TRAIN_WINDOW = 500  # steps per averaged training-loss point in curves.csv
VAR_PILOT = 2.333411382648144  # pilot_v1 training Var(d), m^2: the one denominator for every configuration


# ------------------------------------------------------------------ io
def read(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(line for line in f if not line.startswith("#")))


def num(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def export_curves(runs: Path, out: Path) -> None:
    """Training loss (mean over TRAIN_WINDOW-step windows) and validation losses of finished runs."""
    rows = []
    for run in sorted(runs.iterdir()):
        m = re.match(r"^(?P<config>[a-z0-9]+)_s(?P<seed>\d+)$", run.name)
        if not m or not (run / "metrics.jsonl").exists():
            continue
        recs = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines() if line.strip()]
        if not any(r.get("type") == "final" for r in recs):
            continue
        win = defaultdict(list)
        for r in recs:
            if r["type"] == "train":
                win[math.ceil(r["step"] / TRAIN_WINDOW) * TRAIN_WINDOW].append(r["train_loss"])
            elif r["type"] == "val":
                rows.append({"config": m["config"], "seed": m["seed"], "kind": "val_all", "step": r["step"], "value": r["val_loss"]})
                rows.append({"config": m["config"], "seed": m["seed"], "kind": "val_ctx", "step": r["step"], "value": r["val_loss_ctx"]})
                rows.append({"config": m["config"], "seed": m["seed"], "kind": "val_pos0", "step": r["step"], "value": r["val_loss_per_pos"][0]})
        for step, v in sorted(win.items()):
            rows.append({"config": m["config"], "seed": m["seed"], "kind": "train", "step": step, "value": sum(v) / len(v)})
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["config", "seed", "kind", "step", "value"], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out} ({len(rows)} rows)")


class Metrics:
    """Lookup into seed_metrics.csv."""

    def __init__(self, path: Path):
        self.rows = read(path)
        self.idx = {(r["config"], r["checkpoint"], r["dataset"], r["experiment"], r["group"], r["c"], r["method"]): r
                    for r in self.rows}

    def get(self, config, dataset, exp, group, c, method="transformer", ckpt=HEAD, metric="smse"):
        """(mean, SE over seeds, n seeds). metric "smse" = mse_m2 / VAR_PILOT (shared denominator)."""
        r = self.idx.get((config, ckpt, dataset, exp, group, str(c), method))
        if r is None:
            return None
        if metric == "smse":
            return num(r["mse_m2_mean"]) / VAR_PILOT, num(r["mse_m2_se"]) / VAR_PILOT, int(r["n_seeds"])
        return num(r[f"{metric}_mean"]), num(r[f"{metric}_se"]), int(r["n_seeds"])

    def ref(self, dataset, exp, group, c, method, metric="smse"):
        """A reference estimator's value (identical across runs; read from any configuration)."""
        for r in self.rows:
            if (r["dataset"], r["experiment"], r["group"], r["c"], r["method"]) == (dataset, exp, group, str(c), method):
                if metric == "smse":
                    return num(r["mse_m2_mean"]) / VAR_PILOT
                return num(r[f"{metric}_mean"])
        return None

    def configs(self, dataset):
        return sorted({r["config"] for r in self.rows if r["dataset"] == dataset})


# ------------------------------------------------------------------ formatting
def sci(x: float, digits: int = 2) -> str:
    """LaTeX number: plain for 0.01 <= |x| < 1000, else a x 10^b."""
    if x is None or not math.isfinite(x):
        return "--"
    if x == 0:
        return "0"
    if 0.01 <= abs(x) < 1000:
        return f"{x:.{digits + 1}g}"
    e = math.floor(math.log10(abs(x)))
    return f"${x / 10**e:.{digits}g}\\times10^{{{e}}}$"


def pm(mean_se) -> str:
    if mean_se is None:
        return "--"
    mean, se, n = mean_se
    if n < 2 or not math.isfinite(se):
        return sci(mean)
    e = math.floor(math.log10(abs(mean))) if mean else 0
    return f"${mean / 10**e:.2g}\\pm{se / 10**e:.1g}$" + (f"$\\,(10^{{{e}}})$" if e else "")


def interval(mean, lo, hi, scale) -> str:
    return f"${mean / scale:+.2g}$ $[{lo / scale:.2g}, {hi / scale:.2g}]$"


def write_tex(name: str, body: str) -> None:
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / name).write_text("% generated by scripts/make_v2_report.py; do not edit\n" + body)
    print(f"wrote {TAB / name}")


# ------------------------------------------------------------------ figures
def plt_setup():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "pdf.fonttype": 42})
    return plt


def mean_se(vals):
    n = len(vals)
    m = sum(vals) / n
    se = math.sqrt(sum((v - m) ** 2 for v in vals) / (n - 1) / n) if n > 1 else 0.0
    return m, se


def fig_curves(curves: list[dict]) -> None:
    plt = plt_setup()
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.4))
    by = defaultdict(lambda: defaultdict(dict))  # (config, kind) -> step -> seed -> value
    for r in curves:
        by[(r["config"], r["kind"])][int(r["step"])][r["seed"]] = float(r["value"])
    for ax, kinds, title in ((axes[0], ("train", "val_all"), "all 11 positions"),
                             (axes[1], ("val_ctx",), "validation, positions 1--10")):
        for config in ("base", "ctx", "noise", "cubes10", "fp32"):
            for kind in kinds:
                pts = by.get((config, kind))
                if not pts:
                    continue
                steps = sorted(s for s in pts if len(pts[s]) == max(len(v) for v in pts.values()))
                st = [mean_se(list(pts[s].values())) for s in steps]
                m = [x[0] for x in st]
                se = [x[1] for x in st]
                ls = "-" if kind != "train" else ":"
                n = max(len(v) for v in pts.values())
                ax.plot(steps, m, ls, color=COLORS[config], lw=0.9,
                        label=f"{config} {'train' if kind == 'train' else 'val'} (n={n})")
                ax.fill_between(steps, [max(a - b, a * 0.2) for a, b in zip(m, se)], [a + b for a, b in zip(m, se)],
                                color=COLORS[config], alpha=0.2, lw=0)
        ax.set_yscale("log")
        ax.set_xlabel("training step")
        ax.set_title(title)
    axes[0].set_ylabel("standardized MSE")
    axes[0].legend(fontsize=5.5, ncol=2)
    axes[1].legend(fontsize=5.5)
    fig.tight_layout()
    save(fig, "fig_v2_curves")


def fig_e1(M: Metrics) -> None:
    plt = plt_setup()
    cs = [0, 1, 2, 4, 8, 10]
    panels = [("pilot_v1", ("base", "ctx", "cubes10", "fp32"), "noise-free test set"),
              ("noise_v1", ("base", "noise"), "noisy test set ($\\sigma_d=0.048$ m)")]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.5), sharey=True)
    for ax, (ds, configs, title) in zip(axes, panels):
        for config in configs:
            src_ds = "cubes10_v1" if config == "cubes10" else ds
            pts = [(c, M.get(config, src_ds, "e1", "E1", c)) for c in cs[1:]]
            pts = [(c, v) for c, v in pts if v]
            if not pts:
                continue
            ax.errorbar([c for c, _ in pts], [v[0] for _, v in pts], yerr=[v[1] if v[2] > 1 else 0 for _, v in pts],
                        marker="o", ms=3, lw=1, capsize=2, color=COLORS[config],
                        label=f"transformer, {config} (n={pts[0][1][2]})")
        for ref, ls in (("bayes_train", "--"),):
            ys = [(c, M.ref(ds, "e1", "E1", c, ref)) for c in cs[1:]]
            ys = [(c, y) for c, y in ys if y is not None]
            ax.plot([c for c, _ in ys], [y for _, y in ys], ls, color=COLORS[ref], lw=1, label="Bayes (training prior)")
        ax.set_yscale("log")
        ax.set_xlabel("context pushes $c$")
        ax.set_title(title)
        ax.legend(fontsize=6)
    axes[0].set_ylabel("standardized MSE")
    fig.tight_layout()
    save(fig, "fig_v2_e1")


def fig_noise_contrasts(within: list[dict]) -> None:
    """Left: E2 same-force minus distinct-force (new-force query), 50 and 500 cubes. Right: E3N."""
    plt = plt_setup()
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.5))
    ax = axes[0]
    x = 0
    ticks = []
    for ds, label in (("noise_v1", "50 cubes"), ("noise_e2big_v1", "500 cubes")):
        for c in (2, 4):
            for j, who in enumerate(("bayes_train", "noise", "base")):
                r = next((r for r in within if r["dataset"] == ds and r["experiment"] == "e2" and int(r["c"]) == c
                          and r["contrast"].endswith("(B-D)") and r["config"] == who), None)
                if r is None:
                    continue
                m, lo, hi = (num(r[k]) / VAR_PILOT for k in ("mean_diff_m2", "ci_lo", "ci_hi"))
                ax.errorbar([x + 0.25 * j], [m], yerr=[[m - lo], [hi - m]], fmt="o", ms=3, capsize=2,
                            color=COLORS.get(who, "k"), label=who if x == 0 else None)
            ticks.append((x + 0.25, f"{label}\n$c={c}$"))
            x += 1
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks([t for t, _ in ticks], [l for _, l in ticks], fontsize=6)
    ax.set_ylabel("same-force $-$ distinct-force\n(standardized squared error)")
    ax.set_title("E2, new-force query (B $-$ D)")
    ax.legend(fontsize=6)
    ax = axes[1]
    for who, mk in (("bayes_train", "s"), ("noise", "o"), ("base", "^")):
        for kind, ls in (("fresh", "-"), ("new duration", ":")):
            rs = [r for r in within if r["dataset"] == "noise_v1" and r["experiment"] == "e3n" and r["config"] == who
                  and r["contrast"].startswith(f"{kind} minus copy")]
            rs = sorted(rs, key=lambda r: int(r["contrast"].rsplit("=", 1)[1]))
            if not rs:
                continue
            ks = [int(r["contrast"].rsplit("=", 1)[1]) for r in rs]
            m = [num(r["mean_diff_m2"]) / VAR_PILOT for r in rs]
            lo = [num(r["ci_lo"]) / VAR_PILOT for r in rs]
            hi = [num(r["ci_hi"]) / VAR_PILOT for r in rs]
            ax.errorbar(ks, m, yerr=[[a - b for a, b in zip(m, lo)], [b - a for a, b in zip(m, hi)]], ls=ls, marker=mk,
                        ms=3, lw=0.9, capsize=2, color=COLORS.get(who, "k"), label=f"{who}: {kind}")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("extra observations $k$")
    ax.set_ylabel("minus exact copies\n(standardized squared error)")
    ax.set_title("E3N, equal length (50 cubes)")
    ax.legend(fontsize=5.5)
    fig.tight_layout()
    save(fig, "fig_v2_noise")


def save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=150)
    print(f"wrote {FIG / name}.pdf")


# ------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export-curves", action="store_true")
    ap.add_argument("--runs", type=Path)
    ap.add_argument("--results", type=Path, help="default results/v2 (other folders: testing only)")
    ap.add_argument("--out", type=Path, help="default report/v2; figures/ and tables/ go inside")
    a = ap.parse_args(argv)
    global RES, FIG, TAB
    if a.results:
        RES = a.results
    if a.out:
        FIG, TAB = a.out / "figures", a.out / "tables"
    if a.export_curves:
        export_curves(a.runs, RES / "curves.csv")
    M = Metrics(RES / "agg" / "seed_metrics.csv")
    fig_curves(read(RES / "curves.csv"))
    fig_e1(M)
    within = read(RES / "paired" / "within_config.csv") if (RES / "paired" / "within_config.csv").exists() else []
    fig_noise_contrasts(within)


if __name__ == "__main__":
    main()

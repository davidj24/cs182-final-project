"""Figures and tables of report V2 from the committed CSVs in results/v2/ (CPU, seconds).

    python scripts/make_v2_report.py                          # figures -> report/v2/figures, tables -> report/v2/tables
    python scripts/make_v2_report.py --export-curves --runs $CS282A_DATA/runs/v2_150000   # refresh results/v2/curves.csv first

Inputs: results/v2/agg/seed_metrics.csv and val_summary.csv (scripts/aggregate_seeds.py),
results/v2/paired/*.csv (scripts/paired_v2.py), results/v2/curves.csv (--export-curves), and when present
results/v2/floor/ (scripts/floor_checks.py), results/v2/ytarget/ (scripts/eval_y_run.py), results/v2/probe/
(scripts/probe_cube.py), results/v2/diagnostics/ (scripts/stall_diagnostics.py) and results/v2/hsens/
(scripts/eval_hsens.py).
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

import numpy as np

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "results" / "v2"
FIG = REPO / "report" / "v2" / "figures"
TAB = REPO / "report" / "v2" / "tables"
HEAD = "best_ctx"
Y_LABEL = "ratio"  # report name of the y-input, y-output runs (results/v2/ytarget; config "y" in the CSVs)
CONFIG_LABEL = {"base": "base", "ctx": "ctx (loss on positions 1--10)", "noise": "noise",
                "cubes10": "cubes10 (10$\\times$ cubes)", "fp32": "fp32 (one seed)"}
COLORS = {"base": "#1f77b4", "ctx": "#ff7f0e", "noise": "#2ca02c", "cubes10": "#9467bd", "fp32": "#8c564b",
          "bayes_train": "#000000", "physics_fit": "#7f7f7f"}
WHO = {"bayes_train": "Bayes", "noise": "noise model", "base": "base model"}  # legend names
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
    mant, e = f"{x:.{digits - 1}e}".split("e")  # round first, so 9.97e-4 becomes 1.0e-3, not 10e-4
    return f"${float(mant):g}\\times10^{{{int(e)}}}$"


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
        ax.set_xticks([0, 50_000, 100_000, 150_000], ["0", "50k", "100k", "150k"])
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
                            color=COLORS.get(who, "k"), label=WHO.get(who, who) if x == 0 else None)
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
                        ms=3, lw=0.9, capsize=2, color=COLORS.get(who, "k"), label=f"{WHO.get(who, who)}: {kind}")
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


# ------------------------------------------------------------------ tables
E1_CS = (0, 1, 2, 4, 10)
AGG_GROUP = {"E4/heavy": "E4 heavy OOD"}  # paired_v2 condition name -> aggregate_seeds group name


def ci_cell(r: dict | None, e: int) -> str:
    """Paired-bootstrap row -> 'mean [lo, hi]' in units of 10^e standardized squared error; * if 0 is outside."""
    if r is None:
        return "--"
    m, lo, hi = (num(r[k]) / VAR_PILOT / 10**e for k in ("mean_diff_m2", "ci_lo", "ci_hi"))
    star = "" if lo <= 0 <= hi else "$^*$"
    return f"${m:+.2f}$ $[{lo:+.2f}, {hi:+.2f}]${star}"


def seed_cell(r: dict | None, e: int) -> str:
    """Seed-matched difference: mean +- SE over seeds; '--' with fewer than two seed pairs."""
    if r is None or int(num(r.get("n_seed_pairs")) if r.get("n_seed_pairs") else 0) < 2:
        return "--"
    return f"${num(r['seed_mean']) / VAR_PILOT / 10**e:+.2f}\\pm{num(r['seed_se']) / VAR_PILOT / 10**e:.2f}$"


def ckpt_is_head(r: dict) -> bool:
    return r.get("checkpoint", "").removesuffix(".pt") in (HEAD, "")


def floor_rows(floor: dict | None, kind: str, ds: str) -> dict[int, tuple]:
    """{c: (mean, se, n)} from floor_checks.py output: kind "known" (per seed) or "tcb" (one row per c)."""
    if not floor or not floor.get(kind):
        return {}
    out = {}
    if kind == "known":
        by_c = {}
        for r in floor["known"]:
            if r["dataset"] == ds and r["checkpoint"].removesuffix(".pt") == HEAD:
                by_c.setdefault(int(r["c"]), []).append(num(r["smse"]))
        for c, v in by_c.items():
            se = float(np.std(v, ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float("nan")
            out[c] = (float(np.mean(v)), se, len(v))
    else:
        for r in floor["tcb"]:
            if r["dataset"] == ds:
                out[int(r["c"])] = (num(r["smse"]), float("nan"), 1)
    return out


def y_rows(y: dict | None) -> dict[int, tuple]:
    """{c: (sMSE mean, SE over seeds, n seeds)} of the ratio runs at the headline checkpoint (eval_y_run.py)."""
    return {int(r["c"]): (num(r["smse_mean"]), num(r["smse_se"]), int(r["n_seeds"]))
            for r in (y or {}).get("agg", []) if r["config"] == "y" and ckpt_is_head(r)}


def y_config_rows(y: dict | None) -> list[dict]:
    """The ratio runs' paired rows (eval_y_run.py) in the column layout of paired_v2's config_vs_config.csv."""
    return [{"a": r["a"], "b": r["b"], "dataset": "pilot_v1", "experiment": "e1", "checkpoint": r["checkpoint"],
             "condition": "E1", "c": r["c"], "n": r["n"], "mean_diff_m2": r["mean_diff_m2"], "ci_lo": r["ci_lo"],
             "ci_hi": r["ci_hi"], "n_seed_pairs": r["n_seed_pairs"], "seed_mean": r["seed_mean_m2"],
             "seed_se": r["seed_se_m2"]} for r in (y or {}).get("paired", [])]


def table_e1(M: Metrics, floor: dict | None = None, y: dict | None = None) -> str:
    """E1 standardized MSE (mean +- SE over seeds) for every configuration, plus references.

    With floor_checks.py output: a row for the known-parameter model (noise-free panel) and one for Bayes
    over the training cubes (both panels)."""
    panels = (("pilot_v1", "Noise-free test set", ("base", "ctx", "cubes10", "fp32")),
              ("noise_v1", "Noisy test set ($\\sigma_d=0.048$\\,m)", ("base", "noise")))
    lines = ["\\begin{tabular}{l" + "c" * len(E1_CS) + "}", "\\toprule",
             "& " + " & ".join(f"$c={c}$" for c in E1_CS) + " \\\\"]
    for ds, title, configs in panels:
        lines += ["\\midrule", f"\\multicolumn{{{len(E1_CS) + 1}}}{{l}}{{\\emph{{{title}}}}} \\\\"]
        for config in configs:
            src = "cubes10_v1" if config == "cubes10" else ds
            vals = [M.get(config, src, "e1", "E1", c) for c in E1_CS]
            if not any(vals):
                continue
            n = max(v[2] for v in vals if v)
            lines.append(f"{config} ($n={n}$) & " + " & ".join(pm(v) for v in vals) + " \\\\")
        ratio = y_rows(y) if ds == "pilot_v1" else {}
        if ratio:
            n = max(v[2] for v in ratio.values())
            lines.append(f"{Y_LABEL} ($n={n}$) & " + " & ".join(pm(ratio.get(c)) for c in E1_CS) + " \\\\")
        known = floor_rows(floor, "known", ds) if ds == "pilot_v1" else {}
        if known:
            n = max(v[2] for v in known.values())
            lines.append(f"known $m,\\mu$ ($n={n}$) & " + " & ".join(pm(known.get(c)) for c in E1_CS) + " \\\\")
        lines.append("Bayes & " + " & ".join(sci(M.ref(ds, "e1", "E1", c, "bayes_train")) for c in E1_CS) + " \\\\")
        tcb = floor_rows(floor, "tcb", ds)
        if tcb:
            lines.append("Bayes, train cubes & " + " & ".join(sci(tcb[c][0]) if c in tcb else "--" for c in E1_CS)
                         + " \\\\")
        cells = []
        for c in E1_CS:  # physics fit: mean over the cases it determines; show coverage when not all
            v, n, ok = (M.ref(ds, "e1", "E1", c, "physics_fit", metric=k) for k in ("smse", "n", "n_ok"))
            cell = sci(v) if ok else "--"
            if ok and n and ok < n:
                cell += f" ({ok:.0f}/{n:.0f})"
            cells.append(cell)
        lines.append("physics fit & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def base_dataset(r: dict) -> str:
    """Dataset of B in a config_vs_config row; paired_v2 writes "A_ds|B_ds" when they differ (cubes10)."""
    return r["dataset"].split("|")[-1]


def table_configs(cfg: list[dict]) -> str:
    """Each configuration minus base on E1 (same test cases): bootstrap over cubes and seed-matched SE."""
    order = (("ctx", "pilot_v1", -5), ("cubes10", "pilot_v1", -5), ("y", "pilot_v1", -5), ("fp32", "pilot_v1", -5),
             ("noise", "noise_v1", -4))
    lines = ["\\begin{tabular}{llcc}", "\\toprule",
             "Comparison (units) & $c$ & over cubes: mean [95\\% CI] & over seeds: mean $\\pm$ SE \\\\", "\\midrule"]
    for a, ds, e in order:
        rows = [r for r in cfg if r["a"] == a and r["b"] == "base" and base_dataset(r) == ds and r["experiment"] == "e1"
                and ckpt_is_head(r)]
        added = False
        for c in (2, 10):  # the two context sizes the text discusses
            r = next((r for r in rows if int(r["c"]) == c), None)
            if r is not None:
                name = Y_LABEL if a == "y" else a
                lines.append(f"{name} $-$ base ($10^{{{e}}}$) & {c} & {ci_cell(r, e)} & {seed_cell(r, e)} \\\\")
                added = True
        if added:
            lines.append("\\addlinespace")
    if lines[-1] == "\\addlinespace":
        lines.pop()
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


# (experiment, dataset, contrast suffix, c, row label, shown c/k)
CONTRASTS = (
    ("e2", "noise_v1", "new-force query (B-D)", 2, "E2 B$-$D, 50 cubes", "$c=2$"),
    ("e2", "noise_e2big_v1", "new-force query (B-D)", 2, "E2 B$-$D, 500 cubes", "$c=2$"),
    ("e2", "noise_v1", "new-force query (B-D)", 4, "E2 B$-$D, 50 cubes", "$c=4$"),
    ("e2", "noise_e2big_v1", "new-force query (B-D)", 4, "E2 B$-$D, 500 cubes", "$c=4$"),
    ("e2", "noise_e2big_v1", "familiar-force query (A-C)", 2, "E2 A$-$C, 500 cubes", "$c=2$"),
    ("e3n", "noise_v1", "fresh minus copy, k=2", 4, "E3N fresh $-$ copy", "$k=2$"),
    ("e3n", "noise_v1", "fresh minus copy, k=8", 10, "E3N fresh $-$ copy", "$k=8$"),
    ("e3n", "noise_v1", "new duration minus copy, k=8", 10, "E3N new dur.\\ $-$ copy", "$k=8$"),
)


def gain_row(gvb: list[dict], config: str, exp: str, ds: str, key: str, c: int) -> dict | None:
    return next((r for r in gvb if r["config"] == config and r["experiment"] == exp and r["dataset"] == ds
                 and r["contrast"].endswith(key) and int(r["c"]) == c and ckpt_is_head(r)), None)


def table_contrasts(within: list[dict], gvb: list[dict] | None = None) -> str:
    """Information contrasts on the noisy sets, units of 1e-4 standardized squared error (bootstrap over cubes).

    Last column (with gain_vs_bayes.csv): the noise model's contrast minus Bayes', paired per cube."""
    who = ("bayes_train", "noise", "base")
    gvb = gvb or []
    lines = ["\\begin{tabular}{lccccc}", "\\toprule",
             "Contrast & & Bayes & noise model & base model & noise $-$ Bayes \\\\", "\\midrule"]
    for exp, ds, key, c, label, shown in CONTRASTS:
        cells = []
        for w in who:
            r = next((r for r in within if r["experiment"] == exp and r["dataset"] == ds and r["config"] == w
                      and r["contrast"].endswith(key) and int(r["c"]) == c and ckpt_is_head(r)), None)
            cells.append(ci_cell(r, -4))
        cells.append(ci_cell(gain_row(gvb, "noise", exp, ds, key, c), -4))
        lines.append(f"{label} & {shown} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


# (dataset, experiment, paired_v2 condition, c, row label)
VS_BAYES = (
    ("noise_v1", "e1", "E1", 2, "E1, $c=2$"),
    ("noise_v1", "e1", "E1", 10, "E1, $c=10$"),
    ("noise_e2big_v1", "e2", "E2/B", 2, "E2 cell B (one other force), $c=2$"),
    ("noise_e2big_v1", "e2", "E2/D", 2, "E2 cell D (distinct forces), $c=2$"),
    ("noise_v1", "e3n", "E3N/copy/k=8", 10, "E3N, base + 8 copies"),
    ("noise_v1", "e3n", "E3N/fresh/k=8", 10, "E3N, base + 8 fresh"),
    ("noise_v1", "e4", "E4/heavy", 2, "E4 heavy cubes, $c=2$"),
    ("noise_v1", "e4", "E4/heavy", 10, "E4 heavy cubes, $c=10$"),
)


def table_vs_bayes(mvr: list[dict], M: Metrics) -> str:
    """Transformer minus Bayes on the noisy sets, as % of Bayes's MSE on the same cases (bootstrap over cubes)."""
    lines = ["\\begin{tabular}{lccc}", "\\toprule",
             "Condition & Bayes sMSE & noise model (\\%) & base model (\\%) \\\\", "\\midrule"]
    for ds, exp, cond, c, label in VS_BAYES:
        b = M.ref(ds, exp, AGG_GROUP.get(cond, cond), c, "bayes_train")
        cells = []
        for config in ("noise", "base"):
            r = next((r for r in mvr if r["config"] == config and r["reference"] == "bayes_train" and r["dataset"] == ds
                      and r["experiment"] == exp and r["condition"] == cond and int(r["c"]) == c and ckpt_is_head(r)),
                     None)
            if r is None or not b:
                cells.append("--")
                continue
            m, lo, hi = (100 * num(r[k]) / (b * VAR_PILOT) for k in ("mean_diff_m2", "ci_lo", "ci_hi"))
            star = "" if lo <= 0 <= hi else "$^*$"
            cells.append(f"${m:+.0f}$ $[{lo:+.0f}, {hi:+.0f}]${star}")
        lines.append(f"{label} & {sci(b)} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ numbers quoted in the text
def pct(x: float) -> str:
    return "--" if x is None or not math.isfinite(x) else f"{x:.2g}" if abs(x) < 10 else f"{x:.0f}"


GAIN_KEYS = {"new-force query (B-D)": "BD", "familiar-force query (A-C)": "AC", "fresh minus copy, k=2": "fresh-k2",
             "fresh minus copy, k=8": "fresh-k8", "new duration minus copy, k=8": "newdur-k8"}


def floor_numbers(floor: dict | None, gvb: list[dict]) -> dict[str, str]:
    """Keys for the final report's floor checks and gain differences."""
    V = {}
    for c, v in floor_rows(floor, "known", "pilot_v1").items():
        V[f"known-c{c}"] = pm(v)
        V[f"known-c{c}-mean"] = sci(v[0])
    for ds in ("pilot_v1", "noise_v1"):
        for c, v in floor_rows(floor, "tcb", ds).items():
            V[f"tcb-{ds}-c{c}"] = sci(v[0])
    if floor and floor.get("known"):
        V["known-nseeds"] = str(len({r["seed"] for r in floor["known"]}))
    for exp, ds, key, c, _, _ in CONTRASTS:
        for config in ("noise", "base"):
            r = gain_row(gvb, config, exp, ds, key, c)
            tag = f"gvb-{config}-{ds}-{GAIN_KEYS[key]}-c{c}"
            V[tag] = ci_cell(r, -4)
            if r is not None and num(r["bayes_gain_m2"]):
                g = num(r["bayes_gain_m2"])
                m, lo, hi = (100 * num(r[k]) / abs(g) for k in ("mean_diff_m2", "ci_lo", "ci_hi"))
                m, lo, hi = (int(round(x)) for x in (m, lo, hi))  # integers: no "-0"
                V[tag + "-pct"] = f"${m:+d}\\%$ $[{lo:+d}, {hi:+d}]$"
    return V


def floor_ratios(M: "Metrics", floor: dict | None) -> dict[str, str]:
    """How many times base's (and ctx's) seed-mean E1 sMSE exceeds the known-parameter model's, per c."""
    V = {}
    known = floor_rows(floor, "known", "pilot_v1")
    for config in ("base", "ctx"):
        for c in (2, 10):
            v = M.get(config, "pilot_v1", "e1", "E1", c)
            if v and c in known and known[c][0] > 0:
                V[f"known-ratio-{config}-c{c}"] = f"{v[0] / known[c][0]:.0f}"
    return V


def numbers(M: Metrics, cfg: list[dict], within: list[dict], mvr: list[dict], val: list[dict]) -> dict[str, str]:
    """Every number the V2 text quotes, keyed for \\V{key} in main.tex. Missing inputs give '--'."""
    V: dict[str, str] = {}
    for config in ("base", "ctx", "cubes10", "fp32", "noise"):
        n = max((r["n_seeds"] for r in M.rows if r["config"] == config and r["checkpoint"] == HEAD), default="0")
        V[f"nseeds-{config}"] = str(n)
    for ds, configs in (("pilot_v1", ("base", "ctx", "cubes10", "fp32")), ("noise_v1", ("base", "noise"))):
        tag = "nf" if ds == "pilot_v1" else "noisy"
        for c in (0, 1, 2, 4, 10):
            for config in configs:
                src = "cubes10_v1" if config == "cubes10" else ds
                v = M.get(config, src, "e1", "E1", c)
                V[f"e1-{tag}-{config}-c{c}"] = sci(v[0]) if v else "--"
                r = M.get(config, src, "e1", "E1", c, metric="median_rel_err")
                V[f"e1-{tag}-{config}-c{c}-mre"] = pct(100 * r[0]) if r else "--"
            V[f"e1-{tag}-bayes-c{c}"] = sci(M.ref(ds, "e1", "E1", c, "bayes_train"))
            r = M.ref(ds, "e1", "E1", c, "bayes_train", metric="median_rel_err")
            V[f"e1-{tag}-bayes-c{c}-mre"] = sci(100 * r) if r is not None else "--"
    # configuration minus base on E1, as % of base's MSE on the same cases (bootstrap over cubes)
    for a, ds in (("ctx", "pilot_v1"), ("cubes10", "pilot_v1"), ("y", "pilot_v1"), ("fp32", "pilot_v1"),
                  ("noise", "noise_v1")):
        for c in (1, 2, 10):
            r = next((r for r in cfg if r["a"] == a and r["b"] == "base" and base_dataset(r) == ds
                      and r["experiment"] == "e1" and int(r["c"]) == c and ckpt_is_head(r)), None)
            b = M.get("base", ds, "e1", "E1", c)
            if r is None or not b:
                V[f"cfg-{a}-c{c}"] = "--"
                continue
            m, lo, hi = (100 * num(r[k]) / (b[0] * VAR_PILOT) for k in ("mean_diff_m2", "ci_lo", "ci_hi"))
            V[f"cfg-{a}-c{c}"] = f"${m:+.0f}\\%$ $[{lo:+.0f}, {hi:+.0f}]$"
    # within-configuration contrasts, units 1e-5 (noise-free) or 1e-4 (noisy)
    for who in ("bayes_train", "base", "ctx", "noise", "cubes10"):
        for ds, e in (("pilot_v1", -5), ("noise_v1", -4), ("noise_e2big_v1", -4)):
            for c in (2, 4):
                for key, short in (("new-force query (B-D)", "BD"), ("familiar-force query (A-C)", "AC")):
                    r = next((r for r in within if r["config"] == who and r["dataset"] == ds and r["experiment"] == "e2"
                              and r["contrast"].endswith(key) and int(r["c"]) == c and ckpt_is_head(r)), None)
                    V[f"e2-{ds}-{who}-{short}-c{c}"] = ci_cell(r, e)
            for k in (1, 2, 4):
                r = next((r for r in within if r["config"] == who and r["dataset"] == ds and r["experiment"] == "e3"
                          and r["contrast"] == f"k={k} copies minus k=0" and ckpt_is_head(r)), None)
                V[f"e3-{ds}-{who}-k{k}"] = ci_cell(r, e)
    # transformer minus Bayes, % of Bayes MSE
    for config in ("noise", "base"):
        for ds, exp, cond, c, _ in VS_BAYES:
            r = next((r for r in mvr if r["config"] == config and r["reference"] == "bayes_train" and r["dataset"] == ds
                      and r["experiment"] == exp and r["condition"] == cond and int(r["c"]) == c and ckpt_is_head(r)),
                     None)
            b = M.ref(ds, exp, AGG_GROUP.get(cond, cond), c, "bayes_train")
            key = f"vsb-{config}-{ds}-{cond}-c{c}"
            if r is None or not b:
                V[key] = "--"
                continue
            m, lo, hi = (100 * num(r[k]) / (b * VAR_PILOT) for k in ("mean_diff_m2", "ci_lo", "ci_hi"))
            V[key] = f"${m:+.0f}\\%$ $[{lo:+.0f}, {hi:+.0f}]$"
    # E3N absolute errors (c = 2 + k)
    for kind in ("copy", "fresh", "newdur"):
        for k in (0, 1, 2, 4, 8):
            for config in ("noise", "base"):
                v = M.get(config, "noise_v1", "e3n", f"E3N/{kind}/k={k}", 2 + k)
                V[f"e3n-{config}-{kind}-k{k}"] = sci(v[0]) if v else "--"
            V[f"e3n-bayes-{kind}-k{k}"] = sci(M.ref("noise_v1", "e3n", f"E3N/{kind}/k={k}", 2 + k, "bayes_train"))
    # heavy cubes, median relative error (%)
    for config in ("base", "noise", "ctx", "cubes10"):
        for ds in ("pilot_v1", "noise_v1", "cubes10_v1"):
            for c in (0, 2, 10):
                r = M.get(config, ds, "e4", "E4 heavy OOD", c, metric="median_rel_err")
                if r:
                    V[f"e4-{ds}-{config}-c{c}-mre"] = pct(100 * r[0])
    for ds in ("pilot_v1", "noise_v1"):
        for c in (0, 2, 10):
            r = M.ref(ds, "e4", "E4 heavy OOD", c, "bayes_train", metric="median_rel_err")
            V[f"e4-{ds}-bayes-c{c}-mre"] = pct(100 * r) if r is not None else "--"
    # validation loss on positions 1-10 at the selected checkpoint
    for r in val:
        if r["which"].startswith("lowest"):
            V[f"val-{r['config']}"] = pm((num(r["mean"]), num(r["se"]), int(r["n_seeds"])))
    return V


def mm(smse: float | None) -> str:
    """RMSE in millimetres from a standardized MSE (pilot variance)."""
    return "--" if smse is None or not math.isfinite(smse) else f"{1e3 * math.sqrt(smse * VAR_PILOT):.2g}"


def stall_numbers(M: Metrics, floor: dict | None, y: dict | None, probe: list[dict], diag: dict) -> dict[str, str]:
    """Keys for the plateau paragraph: RMSE in mm, the ratio runs, the probe and the two diagnostics."""
    V = {}
    known, ratio = floor_rows(floor, "known", "pilot_v1"), y_rows(y)
    for c in (1, 2, 10):
        for config in ("base", "ctx", "cubes10"):
            v = M.get(config, "cubes10_v1" if config == "cubes10" else "pilot_v1", "e1", "E1", c)
            V[f"mm-{config}-c{c}"] = mm(v[0]) if v else "--"
        V[f"mm-bayes-c{c}"] = mm(M.ref("pilot_v1", "e1", "E1", c, "bayes_train"))
        V[f"mm-known-c{c}"] = mm(known[c][0]) if c in known else "--"
        V[f"mm-y-c{c}"] = mm(ratio[c][0]) if c in ratio else "--"
    for c, v in ratio.items():
        V[f"e1-nf-y-c{c}"] = sci(v[0])
    if ratio:
        V["nseeds-y"] = str(max(v[2] for v in ratio.values()))
    # ratio minus ctx, % of ctx's MSE on the same cases
    for r in y_config_rows(y):
        c, b = int(r["c"]), M.get("ctx", "pilot_v1", "e1", "E1", int(r["c"]))
        if r["a"] == "y" and r["b"] == "ctx" and ckpt_is_head(r) and b and c in (2, 10):
            m, lo, hi = (100 * num(r[k]) / (b[0] * VAR_PILOT) for k in ("mean_diff_m2", "ci_lo", "ci_hi"))
            V[f"yvc-c{c}"] = f"${m:+.0f}\\%$ $[{lo:+.0f}, {hi:+.0f}]$"
    # probe: plug-in RMSE (mm) of the selected read-outs, at c = 1, 2, 10
    def plug(configs, target, readout, cs=(1, 2, 10), col="plugin_rmse_mm"):
        return [num(r[col]) for r in probe if r["config"] in configs and r["target"] == target
                and r["readout"] == readout and r["control"] == "none" and int(r["c"]) in cs]

    trained = ("base", "ctx", "cubes10")
    for key, vals in (("probe-mmu", plug(trained, "mmu", "ridge")), ("probe-model", plug(trained, "mmu", "ridge",
                      col="model_rmse_mm")), ("probe-random-mmu", plug(("random",), "mmu", "ridge")),
                      ("probe-known-yq", plug(("known",), "yq", "mlp", cs=(1, 2, 4, 8, 10)))):
        if vals:
            V[f"{key}-lo"], V[f"{key}-hi"] = f"{min(vals):.2g}", f"{max(vals):.2g}"
    for config in trained:
        for v in plug((config,), "yq", "mlp", cs=(10,)):
            V[f"probe-yq-{config}-c10"] = f"{v:.2g}"
    # diagnostics: error by displacement quartile, seed correlation, gradient clipping
    an = {(r["config"], int(r["c"]), r["quantity"], r["bin"]): num(r["value"]) for r in diag.get("anatomy", [])}
    for config in ("base", "ctx", "cubes10", "known"):
        for c in (2, 10):
            if (config, c, "seed_corr", "mean") in an:
                V[f"diag-corr-{config}-c{c}"] = f"{an[(config, c, 'seed_corr', 'mean')]:.2f}"
            if (config, c, "sse_share_pct", "top_half") in an:
                V[f"diag-tophalf-{config}-c{c}"] = f"{an[(config, c, 'sse_share_pct', 'top_half')]:.0f}"
            for b in ("1", "4"):  # shortest- and longest-sliding quartile of test cubes
                for q, short, fmt in (("rmse_mm", "rmse", ".2g"), ("median_rel_err_pct", "rel", ".2g")):
                    if (config, c, q, b) in an:
                        V[f"diag-{short}-q{b}-{config}-c{c}"] = format(an[(config, c, q, b)], fmt)
    for b in ("1", "4"):
        if ("base", 10, "mean_d_m", b) in an:
            V[f"diag-meand-q{b}"] = f"{an[('base', 10, 'mean_d_m', b)]:.2f}"
    clip = diag.get("clip", [])
    if clip:
        for key, col in (("all", "clipped_pct"), ("early", "clipped_pct_first_10000")):
            vals = [num(r[col]) for r in clip]
            V[f"clip-{key}-lo"], V[f"clip-{key}-hi"] = f"{min(vals):.0f}", f"{max(vals):.0f}"
    return V


HSENS = (("ref_s0", "none (base, 50k steps)"), ("lr3e-5_s0", "learning rate $3\\times10^{-5}$"),
         ("lr3e-4_s0", "learning rate $3\\times10^{-4}$"), ("b64_s0", "batch size 64"), ("wd0_s0", "weight decay 0"))
HSENS_CS = (1, 2, 10)


def hsens_rmse(hs: dict) -> dict:
    """{(run, c): RMSE in mm} at the headline checkpoint (scripts/eval_hsens.py)."""
    return {(r["run"], int(r["c"])): num(r["rmse_mm"]) for r in hs.get("e1", []) if ckpt_is_head(r)}


def table_hsens(hs: dict) -> str:
    """One-at-a-time sensitivity runs: E1 RMSE (mm) and how often the gradient clip was active."""
    rm = hsens_rmse(hs)
    clip = {r["run"]: 100 * num(r["clip_share_after_warmup"]) for r in hs.get("train", [])}
    bayes = {int(r["c"]): num(r["bayes_rmse_mm"]) for r in hs.get("e1", []) if r["run"] == "ref_s0" and ckpt_is_head(r)}
    lines = ["\\begin{tabular}{l" + "c" * (len(HSENS_CS) + 1) + "}", "\\toprule",
             "Change against base & " + " & ".join(f"$c={c}$" for c in HSENS_CS) + " & clip active (\\%) \\\\", "\\midrule"]
    for run, label in HSENS:
        if (run, 10) in rm:
            lines.append(f"{label} & " + " & ".join(f"{rm[(run, c)]:.2f}" for c in HSENS_CS)
                         + f" & {clip.get(run, float('nan')):.1f} \\\\")
    base = sorted({r for r, _ in rm if r.startswith("base150k")})
    if base:
        lines.append("\\addlinespace")
        lines.append(f"none (base, 150k steps, {len(base)} seeds) & "
                     + " & ".join(f"{min(rm[(r, c)] for r in base):.2f}--{max(rm[(r, c)] for r in base):.2f}" for c in HSENS_CS)
                     + f" & {min(clip[r] for r in base):.1f}--{max(clip[r] for r in base):.1f} \\\\")
    if bayes:
        lines.append("Bayes & " + " & ".join(f"{bayes[c]:.2g}" for c in HSENS_CS) + " & \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def hsens_numbers(hs: dict) -> dict[str, str]:
    V, rm = {}, hsens_rmse(hs)
    short = [r for r, _ in HSENS if (r, 10) in rm]
    base = sorted({r for r, _ in rm if r.startswith("base150k")})
    if not short:
        return V
    for c in (2, 10):
        V[f"hs-lo-c{c}"], V[f"hs-hi-c{c}"] = (f"{f(rm[(r, c)] for r in short):.2g}" for f in (min, max))
        V[f"hs-ref-c{c}"] = f"{rm[('ref_s0', c)]:.2g}"
        if base:
            V[f"hs-base150-lo-c{c}"], V[f"hs-base150-hi-c{c}"] = (f"{f(rm[(r, c)] for r in base):.2g}" for f in (min, max))
    V["hs-c0-lo"], V["hs-c0-hi"] = (f"{f(rm[(r, 0)] for r in short) / 1e3:.2f}" for f in (min, max))
    V["hs-c1-lo"], V["hs-c1-hi"] = (f"{f(rm[(r, 1)] for r in short):.2g}" for f in (min, max))
    V["hs-n"] = str(len(short))
    ref = rm[("ref_s0", 10)]  # largest change of the c=10 RMSE against the 50k reference, in percent
    V["hs-maxdev-c10"] = f"{max(abs(rm[(r, 10)] / ref - 1) for r in short) * 100:.0f}"
    if base:
        V["hs-steps-pct-c10"] = "--".join(f"{100 * (1 - rm[(r, 10)] / ref):.0f}" for r in (max(base, key=lambda r: rm[(r, 10)]),
                                                                                       min(base, key=lambda r: rm[(r, 10)])))
    return V


def write_numbers(V: dict[str, str]) -> None:
    body = ["\\providecommand{\\V}[1]{\\ifcsname v@#1\\endcsname\\csname v@#1\\endcsname\\else\\textbf{??#1}\\fi}"]
    body += [f"\\expandafter\\def\\csname v@{k}\\endcsname{{{v}}}" for k, v in sorted(V.items())]
    write_tex("numbers.tex", "\n".join(body) + "\n")
    for k, v in sorted(V.items()):
        print(f"  {k} = {v}")


def table_ckpt(M: Metrics) -> str:
    """E1 sMSE at the three checkpoints of each run (sensitivity to the selection rule)."""
    cs = (1, 2, 10)
    lines = ["\\begin{tabular}{ll" + "c" * len(cs) + "}", "\\toprule",
             "Configuration & checkpoint & " + " & ".join(f"$c={c}$" for c in cs) + " \\\\", "\\midrule"]
    for config, ds in (("base", "pilot_v1"), ("ctx", "pilot_v1"), ("cubes10", "cubes10_v1"), ("fp32", "pilot_v1"),
                       ("noise", "noise_v1")):
        rows = []
        for ckpt in (HEAD, "last", "best"):
            vals = [M.get(config, ds, "e1", "E1", c, ckpt=ckpt) for c in cs]
            if any(vals):
                rows.append(f"{config} & {ckpt.replace('_', chr(92) + '_')} & " + " & ".join(pm(v) for v in vals) + " \\\\")
        if rows:
            lines += rows + ["\\addlinespace"]
    if lines[-1] == "\\addlinespace":
        lines.pop()
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def read_floor(res: Path) -> dict:
    f = res / "floor"
    return {k: read(f / n) for k, n in (("known", "known_params.csv"), ("tcb", "train_cube_bayes.csv"))
            if (f / n).exists()}


def read_optional(path: Path) -> list[dict]:
    return read(path) if path.exists() else []


def read_y(res: Path) -> dict:
    return {k: read_optional(res / "ytarget" / f"{k}.csv") for k in ("agg", "paired")}


def read_diag(res: Path) -> dict:
    return {"anatomy": read_optional(res / "diagnostics" / "error_anatomy.csv"),
            "clip": read_optional(res / "diagnostics" / "grad_clip.csv")}


def read_hsens(res: Path) -> dict:
    return {k: read_optional(res / "hsens" / f"{k}.csv") for k in ("e1", "train")}


def tables(M: Metrics, paired: Path, val: list[dict], floor: dict | None = None, y: dict | None = None,
           probe: list[dict] | None = None, diag: dict | None = None, hs: dict | None = None) -> None:
    cfg, within, mvr, gvb = ((read(paired / f"{n}.csv") if (paired / f"{n}.csv").exists() else [])
                             for n in ("config_vs_config", "within_config", "model_vs_reference", "gain_vs_bayes"))
    cfg = cfg + y_config_rows(y)
    write_tex("tab_v2_e1.tex", table_e1(M, floor, y))
    write_tex("tab_v2_configs.tex", table_configs(cfg))
    write_tex("tab_v2_contrasts.tex", table_contrasts(within, gvb))
    write_tex("tab_v2_vs_bayes.tex", table_vs_bayes(mvr, M))
    write_tex("tab_v2_ckpt.tex", table_ckpt(M))
    V = {**numbers(M, cfg, within, mvr, val), **floor_numbers(floor, gvb)}
    V.update(floor_ratios(M, floor))
    V.update(stall_numbers(M, floor, y, probe or [], diag or {}))
    if hs and hs.get("e1"):
        write_tex("tab_v2_hsens.tex", table_hsens(hs))
        V.update(hsens_numbers(hs))
    write_numbers(V)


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
    val = read(RES / "agg" / "val_summary.csv") if (RES / "agg" / "val_summary.csv").exists() else []
    tables(M, RES / "paired", val, read_floor(RES), read_y(RES), read_optional(RES / "probe" / "summary.csv"),
           read_diag(RES), read_hsens(RES))


if __name__ == "__main__":
    main()

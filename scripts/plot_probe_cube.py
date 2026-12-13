"""Figures for the cube probe, from the committed CSVs of scripts/probe_cube.py (CPU, seconds).

    python scripts/plot_probe_cube.py --probe results/v2/probe

probe_cube.{png,pdf}: E1 RMSE (mm, log scale) against context size c, one panel per configuration:
    the model's own output, the physics plug-in of the decoded cube (log m, mu) and of the decoded
    query slope yq = A F_q - B (ridge, and ridge plus MLP), Bayes (training prior), and the readout floor:
    the yq ridge+MLP plug-in on the known-parameter control, which is given the cube. Seed-averaged MSE.
probe_layers.{png,pdf}: by layer at c = 10 (ridge, seed means): test R^2 of log m and of mu, and the
    plug-in RMSE of yq. Layer 0 is the embedding, 1-12 the blocks, 13 the final LayerNorm.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

COLORS = {"base": "#1f77b4", "ctx": "#ff7f0e", "cubes10": "#9467bd", "random": "#7f7f7f", "known": "#2ca02c"}
NAMES = {"base": "base", "ctx": "ctx", "cubes10": "cubes10", "random": "random init", "known": "known-parameter"}
CS = (1, 2, 4, 8, 10)


def read(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def setup():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "pdf.fonttype": 42})
    return plt


def fig_rmse(plt, summary: list[dict], out: Path) -> None:
    get = {(r["config"], int(r["c"]), r["target"], r["readout"], r["control"]): r for r in summary}
    configs = ("base", "ctx", "cubes10")
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.8), sharey=True)
    for ax, cfg in zip(axes, configs):
        x = list(range(len(CS)))
        y = lambda tgt, ro, col: [float(get[(cfg, c, tgt, ro, "none")][col]) for c in CS]
        ax.plot(x, y("d", "ridge", "model_rmse_mm"), "-o", ms=3, lw=1.2, color=COLORS[cfg], label="model output")
        ax.plot(x, y("mmu", "ridge", "plugin_rmse_mm"), "--s", ms=3, lw=0.9, color="#555555",
                label=r"plug-in of decoded ($\log m,\mu$)")
        ax.plot(x, y("yq", "ridge", "plugin_rmse_mm"), ":^", ms=3, lw=0.9, color="#555555",
                label=r"plug-in of decoded $y_q$, ridge")
        ax.plot(x, y("yq", "mlp", "plugin_rmse_mm"), ":v", ms=3, lw=0.9, color="#aaaaaa",
                label=r"plug-in of decoded $y_q$, ridge+MLP")
        floor = [float(get[("known", c, "yq", "mlp", "none")]["plugin_rmse_mm"]) for c in CS]
        ax.plot(x, floor, "--", lw=0.9, color=COLORS["known"],
                label=r"readout floor: $y_q$ ridge+MLP on known-parameter model")
        ax.plot(x, y("d", "ridge", "bayes_rmse_mm"), "-", lw=0.9, color="k", label="Bayes (training prior)")
        ax.set_yscale("log")
        ax.set_xticks(x, [str(c) for c in CS])
        ax.set_xlabel("context pushes c")
        ax.set_title(NAMES[cfg], color=COLORS[cfg])
        ax.grid(axis="y", lw=0.3, alpha=0.5)
    axes[0].set_ylabel("E1 RMSE (mm)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.2, 1, 1))
    save(fig, out / "probe_cube")


def fig_layers(plt, layers: list[dict], out: Path, c: int = 10) -> None:
    acc = defaultdict(list)
    for r in layers:
        if int(r["c"]) == c and r["readout"] == "ridge" and r["control"] == "none" and r["config"] != "raw_inputs":
            acc[(r["config"], r["target"], int(r["layer"]))].append(r)
    configs = ("base", "ctx", "cubes10", "random")
    panels = (("mmu", "r2_logm", r"test $R^2$ of $\log m$", False), ("mmu", "r2_mu", r"test $R^2$ of $\mu$", False),
              ("yq", "plugin_mse_m2", r"$y_q$ plug-in RMSE (mm)", True))
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.3))
    for ax, (tgt, col, title, rmse) in zip(axes, panels):
        for cfg in configs:
            Ls = sorted(L for (cf, t, L) in acc if cf == cfg and t == tgt)
            ys = []
            for L in Ls:
                vals = [float(r[col]) for r in acc[(cfg, tgt, L)]]
                m = sum(vals) / len(vals)
                ys.append(1000 * math.sqrt(m) if rmse else m)
            ax.plot(Ls, ys, "-o", ms=2, lw=1, color=COLORS[cfg], label=NAMES[cfg])
        if rmse:
            ax.set_yscale("log")
        else:
            ax.set_ylim(-0.1, 1.02)
        ax.set_xlabel("layer")
        ax.set_title(title)
        ax.grid(axis="y", lw=0.3, alpha=0.5)
    axes[0].legend(loc="lower right")
    fig.suptitle(f"Ridge readouts at the query token, c = {c} (seed means)", fontsize=8)
    fig.tight_layout()
    save(fig, out / "probe_layers")


def save(fig, stem: Path) -> None:
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=150, bbox_inches="tight")
    print(f"wrote {stem}.png/.pdf")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probe", type=Path, default=Path("results/v2/probe"))
    a = ap.parse_args(argv)
    plt = setup()
    fig_rmse(plt, read(a.probe / "summary.csv"), a.probe)
    fig_layers(plt, read(a.probe / "layers.csv"), a.probe)


if __name__ == "__main__":
    main()

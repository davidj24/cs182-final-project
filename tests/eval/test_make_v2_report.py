"""scripts/make_v2_report.py: table cells and the shared-denominator lookup."""

import csv

import pytest

from scripts.make_v2_report import VAR_PILOT, Metrics, ci_cell, pm, seed_cell, table_e1, table_vs_bayes

AGG_FIELDS = ["config", "checkpoint", "dataset", "experiment", "group", "c", "method", "n_seeds",
              "mse_m2_mean", "mse_m2_se", "n_mean", "n_ok_mean"]


def write_agg(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=AGG_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in AGG_FIELDS})


def agg_row(config, ds, exp, group, c, method, mse, se="nan", n_seeds=3, n=100, n_ok=100):
    return dict(config=config, checkpoint="best_ctx", dataset=ds, experiment=exp, group=group, c=c, method=method,
                n_seeds=n_seeds, mse_m2_mean=mse, mse_m2_se=se, n_mean=n, n_ok_mean=n_ok)


def test_metrics_divide_every_config_by_the_pilot_variance(tmp_path):
    write_agg(tmp_path / "m.csv", [agg_row("cubes10", "cubes10_v1", "e1", "E1", 2, "transformer", 2 * VAR_PILOT, 0.0)])
    mean, se, n = Metrics(tmp_path / "m.csv").get("cubes10", "cubes10_v1", "e1", "E1", 2)
    assert mean == pytest.approx(2.0) and se == 0.0 and n == 3


def test_ci_cell_marks_intervals_that_exclude_zero():
    s = 1e-4 * VAR_PILOT
    assert ci_cell({"mean_diff_m2": 2 * s, "ci_lo": 1 * s, "ci_hi": 3 * s}, -4) == "$+2.00$ $[+1.00, +3.00]$$^*$"
    assert ci_cell({"mean_diff_m2": 1 * s, "ci_lo": -1 * s, "ci_hi": 3 * s}, -4) == "$+1.00$ $[-1.00, +3.00]$"
    assert ci_cell(None, -4) == "--"


def test_seed_cell_needs_two_seed_pairs():
    s = 1e-5 * VAR_PILOT
    assert seed_cell({"n_seed_pairs": "1", "seed_mean": s, "seed_se": "nan"}, -5) == "--"
    assert seed_cell({"n_seed_pairs": "3", "seed_mean": -s, "seed_se": 0.5 * s}, -5) == "$-1.00\\pm0.50$"


def test_pm_one_seed_has_no_error_bar():
    assert "pm" not in pm((3e-5, float("nan"), 1))
    assert "\\pm" in pm((3e-5, 1e-6, 3))


def test_table_e1_shows_physics_fit_coverage(tmp_path):
    rows = [agg_row("base", "pilot_v1", "e1", "E1", c, "transformer", 1e-4) for c in (0, 1, 2, 4, 10)]
    rows += [agg_row("base", "pilot_v1", "e1", "E1", c, "bayes_train", 1e-6) for c in (0, 1, 2, 4, 10)]
    rows += [agg_row("base", "pilot_v1", "e1", "E1", 2, "physics_fit", 1e-12, n_ok=56)]
    rows += [agg_row("base", "pilot_v1", "e1", "E1", 1, "physics_fit", "nan", n_ok=0)]
    write_agg(tmp_path / "m.csv", rows)
    tex = table_e1(Metrics(tmp_path / "m.csv"))
    fit = next(line for line in tex.splitlines() if line.startswith("physics fit"))
    assert "(56/100)" in fit
    assert fit.split(" & ")[2] == "--"  # c=1: never determined


def test_table_vs_bayes_is_percent_of_bayes_mse(tmp_path):
    bayes_m2 = 6e-4 * VAR_PILOT
    write_agg(tmp_path / "m.csv", [agg_row("noise", "noise_v1", "e1", "E1", 2, "bayes_train", bayes_m2)])
    mvr = [{"config": "noise", "reference": "bayes_train", "dataset": "noise_v1", "experiment": "e1",
            "condition": "E1", "c": "2", "checkpoint": "best_ctx.pt",
            "mean_diff_m2": 0.10 * bayes_m2, "ci_lo": 0.05 * bayes_m2, "ci_hi": 0.15 * bayes_m2}]
    tex = table_vs_bayes(mvr, Metrics(tmp_path / "m.csv"))
    row = next(line for line in tex.splitlines() if line.startswith("E1, $c=2$"))
    assert "$+10$ $[+5, +15]$$^*$" in row
    assert row.rstrip(" \\").endswith("--")  # no base row given


def test_sci_rounds_before_choosing_the_exponent():
    from scripts.make_v2_report import sci
    assert sci(9.97e-4) == "$1\\times10^{-3}$"
    assert sci(2.2e-5) == "$2.2\\times10^{-5}$"
    assert sci(0.664) == "0.664"


def test_table_configs_finds_cubes10_rows_labelled_with_both_datasets():
    from scripts.make_v2_report import table_configs
    s = 1e-5 * VAR_PILOT
    cfg = [{"a": "cubes10", "b": "base", "dataset": "cubes10_v1|pilot_v1", "experiment": "e1", "c": "2",
            "checkpoint": "best_ctx.pt", "mean_diff_m2": -s, "ci_lo": -2 * s, "ci_hi": -0.5 * s,
            "n_seed_pairs": "3", "seed_mean": -s, "seed_se": 0.1 * s}]
    assert "cubes10 $-$ base ($10^{-5}$) & 2 & $-1.00$" in table_configs(cfg)


def test_table_e1_adds_known_parameter_and_training_cube_rows(tmp_path):
    rows = [agg_row("base", "pilot_v1", "e1", "E1", c, "transformer", 1e-4) for c in (0, 1, 2, 4, 10)]
    rows += [agg_row("base", "pilot_v1", "e1", "E1", c, "bayes_train", 1e-6) for c in (0, 1, 2, 4, 10)]
    write_agg(tmp_path / "m.csv", rows)
    floor = {"known": [{"dataset": "pilot_v1", "checkpoint": "best_ctx.pt", "seed": s, "c": c, "smse": 1e-6 * (s + 1)}
                       for s in (0, 1, 2) for c in (0, 1, 2, 4, 10)],
             "tcb": [{"dataset": "pilot_v1", "c": c, "smse": 2e-4} for c in (0, 1, 2, 4, 10)]}
    tex = table_e1(Metrics(tmp_path / "m.csv"), floor)
    known = next(line for line in tex.splitlines() if line.startswith("known"))
    assert "($n=3$)" in known and "\\pm" in known
    assert next(line for line in tex.splitlines() if line.startswith("Bayes, train cubes")).count("2\\times10^{-4}") == 5


def test_gain_difference_column_and_percent_key():
    from scripts.make_v2_report import floor_numbers, table_contrasts
    s = 1e-4 * VAR_PILOT
    gvb = [{"config": "noise", "experiment": "e3n", "dataset": "noise_v1", "contrast": "fresh minus copy, k=8",
            "c": "10", "checkpoint": "best_ctx.pt", "mean_diff_m2": 0.08 * s, "ci_lo": -0.5 * s, "ci_hi": 0.88 * s,
            "bayes_gain_m2": -4.0 * s}]
    row = next(line for line in table_contrasts([], gvb).splitlines() if line.startswith("E3N fresh") and "k=8" in line)
    assert row.rstrip(" \\").endswith("$+0.08$ $[-0.50, +0.88]$")
    V = floor_numbers(None, gvb)
    assert V["gvb-noise-noise_v1-fresh-k8-c10-pct"] == "$+2\\%$ $[-12, +22]$"


import scripts.make_v2_report as R  # noqa: E402


def test_ratio_runs_get_a_row_in_both_e1_tables(tmp_path):
    """The y-input, y-output runs (eval_y_run.py) appear as "ratio" in the E1 and configuration tables."""
    y = {"agg": [{"config": "y", "checkpoint": "best_ctx.pt", "c": "10", "n_seeds": "3", "smse_mean": "1.2e-5",
                  "smse_se": "3e-7"}],
         "paired": [{"a": "y", "b": "base", "checkpoint": "best_ctx.pt", "c": "10", "n": "100",
                     "mean_diff_m2": str(-1e-5 * R.VAR_PILOT), "ci_lo": str(-2e-5 * R.VAR_PILOT),
                     "ci_hi": str(-0.5e-5 * R.VAR_PILOT), "seed_mean_m2": str(-1e-5 * R.VAR_PILOT),
                     "seed_se_m2": str(1e-6 * R.VAR_PILOT), "n_seed_pairs": "3"}]}
    assert R.y_rows(y)[10] == (1.2e-5, 3e-7, 3)
    cfg = R.table_configs(R.y_config_rows(y))
    assert "ratio $-$ base ($10^{-5}$) & 10 & $-1.00$ $[-2.00, -0.50]$$^*$ & $-1.00\\pm0.10$" in cfg


def test_mm_converts_standardized_mse_to_millimetres():
    assert R.mm(49e-6 / R.VAR_PILOT) == "7"      # 7 mm RMSE
    assert R.mm(None) == "--"


def test_sensitivity_table_and_numbers_use_the_headline_checkpoint():
    def e1(run, c, mm_, ckpt="best_ctx.pt"):
        return {"run": run, "checkpoint": ckpt, "c": str(c), "rmse_mm": str(mm_), "bayes_rmse_mm": "0.0025"}

    hs = {"e1": [e1("ref_s0", 0, 1230), e1("ref_s0", 1, 10), e1("ref_s0", 2, 8), e1("ref_s0", 10, 7.0),
                 e1("ref_s0", 10, 99, ckpt="last.pt"),
                 e1("b64_s0", 0, 1240), e1("b64_s0", 1, 11), e1("b64_s0", 2, 9), e1("b64_s0", 10, 7.7),
                 e1("base150k_s0", 1, 10.5), e1("base150k_s0", 2, 8.9), e1("base150k_s0", 10, 6.86)],
          "train": [{"run": "ref_s0", "clip_share_after_warmup": "0.02"}, {"run": "b64_s0", "clip_share_after_warmup": "0.07"},
                    {"run": "base150k_s0", "clip_share_after_warmup": "0.021"}]}
    t = R.table_hsens(hs)
    assert "none (base, 50k steps) & 10.00 & 8.00 & 7.00 & 2.0" in t and "batch size 64 & 11.00 & 9.00 & 7.70 & 7.0" in t
    V = R.hsens_numbers(hs)
    assert (V["hs-lo-c10"], V["hs-hi-c10"], V["hs-maxdev-c10"], V["hs-n"]) == ("7", "7.7", "10", "2")
    assert V["hs-steps-pct-c10"] == "2--2"      # 150k steps lower the 50k reference's 7.00 mm by 2%

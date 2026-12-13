# Probe: does the model hold the cube better than its output uses it?

At the query push token (position 2c) we read the residual stream of each model and decode the cube. We
then put the decoded cube into the closed-form physics and compare the resulting "plug-in" displacement
with the model's own output on the 100 E1 test cubes of `pilot_v1`. All numbers are E1 RMSE in mm (seed
mean of the MSE, then the square root). Nothing here has been added to the report yet.

## Answer

**No.** For base, ctx and cubes10, at every context size, no readout of the cube beats the model's own
output.

- **(log m, μ) is not stored in a readable form.** At c=10, log m decodes at R² 0.91–0.94 and μ at
  0.15–0.43 (best layer) (`probe_layers.png`). A randomly initialised network gives about the same, log m 0.91 and
  μ 0.14–0.16, and log m alone is near R² 0.9 from a linear readout of the raw inputs. log A =
  −2 log m − log μ + const takes about 92% of its variance from mass, so any single number that tracks
  one push already fixes log m that well. Plug-in error from decoded (log m, μ) is 39–64 mm, against
  the model's 5–11 mm.
- **The query slope y_q = A F_q − B decodes better, but still not better than the output.** With ridge
  plus MLP, the plug-in is 6.3 mm for ctx at c=10 against 5.2 mm for the model, and 11.6 mm against
  7.1 mm for base. Every paired difference is positive. The 95% CI includes 0 only for base at c=1 and
  ctx at c=2.
- **The readouts have their own floor of a similar size.** On the known-parameter control the cube is
  an input feature, and (log m, μ) decode exactly (plug-in 0.0 mm). Even there, the y_q ridge+MLP
  plug-in is 2.6–5.1 mm (c = 1 to 10). So this probe cannot resolve a cube estimate much better than about 5 mm.
  It shows that the model's readable cube is no better than its output, but it cannot show that the
  cube estimate is the model's bottleneck. In the terms of the plan, this is the "much larger" row:
  inconclusive on its own.
- **Side finding:** a per-c ridge re-fit of the output head, on the final LayerNorm, beats base's own
  head at c=10 (−5.5 mm², CI [−10.9, −0.3]; 7.1 → 6.7 mm), but not ctx's or cubes10's (CIs include 0).
  Base's shared head is also trained on the c=0 position. This matches the report's ctx result.

| Model | c | Model output | Plug-in (log m, μ) | Plug-in y_q, ridge | Plug-in y_q, ridge+MLP | Re-fit head (d, ridge) | Bayes |
|---|---|---|---|---|---|---|---|
| base | 1 | 11.3 | 64.2 | 20.0 | 12.3 | 10.7 | 9.061 |
| base | 2 | 9.2 | 48.5 | 21.6 | 12.3 | 8.5 | 0.844 |
| base | 10 | 7.1 | 46.1 | 17.5 | 11.6 | 6.7 | 0.002 |
| ctx | 1 | 9.2 | 39.7 | 12.1 | 11.0 | 9.4 | 9.061 |
| ctx | 2 | 7.2 | 50.9 | 12.0 | 8.6 | 7.2 | 0.844 |
| ctx | 10 | 5.2 | 50.3 | 8.8 | 6.3 | 5.2 | 0.002 |
| cubes10 | 1 | 9.6 | 54.6 | 15.2 | 11.4 | 9.7 | 9.061 |
| cubes10 | 2 | 7.1 | 45.5 | 18.9 | 10.0 | 7.2 | 0.844 |
| cubes10 | 10 | 5.9 | 38.8 | 12.7 | 8.9 | 5.9 | 0.002 |
| known (control) | 1 | 0.6 | 0.0 | 5.8 | 2.6 | 0.5 | 9.061 |
| known (control) | 2 | 0.6 | 0.0 | 8.0 | 3.6 | 0.6 | 0.844 |
| known (control) | 10 | 0.5 | 0.0 | 5.8 | 5.0 | 0.4 | 0.002 |
| random init (control) | 1 | 1595.5 | 58.2 | 54.5 | 13.6 | 101.0 | 9.061 |
| random init (control) | 2 | 1590.3 | 71.2 | 81.6 | 17.5 | 151.3 | 0.844 |
| random init (control) | 10 | 1603.5 | 63.7 | 65.5 | 31.8 | 119.6 | 0.002 |

The paired comparison uses squared error averaged over the 3 seeds per test cube, plug-in minus model,
with a 95% bootstrap over the 100 cubes (2,000 resamples, seed 0, the report's `summarize_diff`):

| Model | c | y_q ridge+MLP minus model (mm², 95% CI) | Re-fit head minus model (mm², 95% CI) |
|---|---|---|---|
| base | 1 | +24.1 [-18.4, +74.8] | -12.8 [-32.2, +7.8] |
| base | 2 | +66.3 [+15.1, +135.3] | -11.2 [-26.4, +1.3] |
| base | 10 | +84.0 [+39.6, +144.0] | -5.5 [-10.9, -0.3] |
| ctx | 1 | +35.6 [+7.6, +71.0] | +4.0 [-7.1, +19.3] |
| ctx | 2 | +21.7 [-0.2, +46.8] | -0.3 [-6.7, +5.6] |
| ctx | 10 | +13.3 [+5.0, +21.2] | +0.5 [-0.9, +2.3] |
| cubes10 | 1 | +38.7 [+6.1, +81.8] | +1.5 [-9.1, +12.6] |
| cubes10 | 2 | +49.1 [+18.8, +82.6] | +1.5 [-8.8, +10.5] |
| cubes10 | 10 | +45.3 [+15.3, +89.1] | +0.4 [-1.0, +1.8] |

`summary.csv` has every c (0, 1, 2, 4, 8, 10), the (A, B) target, the shuffled-label control,
plug-in minus Bayes, and the per-seed mean ± SE of each difference.

## Method

- **Models.** Checkpoint `best_ctx.pt` of base, ctx and cubes10 (seeds 0–2, release `v2-artifacts`),
  the known-parameter control (seeds 0–2), and 3 randomly initialised models (base's normalization).
  The model outputs reproduce the report: base 7.13 mm at c=10, and `model_predict` on CPU gives the
  same 8.891 / 7.132 mm for base_s0 at c=2 / 10.
- **Features.** The residual stream after the embedding (layer 0) and after each block (1–12), plus
  ln_f of block 12 (layer 13, what the head reads), at the query push token.
- **Fitting.** Readouts are fitted on 20 random 11-push rows per training cube (20,000 rows; the
  training row format). λ, MLP early stopping and the layer are all chosen on the 1,000 fixed
  validation rows (100 validation cubes), by plug-in MSE. Test cubes are never used for any choice.
- **Readouts.** Ridge (closed form, λ from 1e-8 to 10), and ridge plus a 2-hidden-layer MLP fitted to
  the ridge residual. On its own, an MLP decoded the known control's cube to only ~10 mm plug-in, so
  the MLP is a correction that starts at zero.
- **Targets.** (log m, μ); the line coefficients (A, B); the query slope y_q; and d itself.
- **Controls.** Random-init models, ridge with labels shuffled across training cubes (1,235–1,311 mm,
  the no-information level), ridge on the raw input tokens (`layers.csv`, config `raw_inputs`), and
  the known-parameter run.
- **Bayes.** Training prior, recomputed with `bayes_predict` on the same 600 E1 cases; it matches the
  committed `bayes_train` RMSE (9.061 / 0.844 / 0.0025 mm at c = 1 / 2 / 10).

## Reproduce

```bash
# checkpoints: report/v2/README.md section 2 (both release archives), extracted under $CS282A_DATA/runs
PYTHONPATH=src python scripts/probe_cube.py --data $CS282A_DATA --out results/v2/probe \
    --cases-out $CS282A_DATA/results/probe_v1      # ~17 min on one RTX 4090
python scripts/plot_probe_cube.py --probe results/v2/probe   # figures from the CSVs, seconds
```

Readouts were fitted in float32 activations on GPU with TF32 off. Per-case predictions (`cases.csv`,
68,400 rows) and the Bayes cache stay under `$CS282A_DATA/results/probe_v1`.

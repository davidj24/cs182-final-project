# y-target runs: does the model stall on arithmetic or on fitting the line?

Three training runs, `runs/ytarget_150000/y_s{0,1,2}` (150k steps each, about 34 min each on one RTX 4090,
run one after another). Everything is as base except:

| Part | Base | This run |
|---|---|---|
| Outcome token | distance, asinh(distance) | distance, asinh(distance), **y = d / (F T²)** |
| Model output | distance | **y**, then d = F T² y outside the network |
| Loss | squared error of d | (F T²)² (ŷ − y)², which is the same squared error of d (tested) |

Because the loss is the same number as base's, the validation loss and the `best_ctx.pt` rule are directly
comparable. All models are scored through the report's `model_predict` on the same 100 E1 test cubes.

## Result

E1 RMSE in mm (RMSE of the seed-mean MSE; per-seed values in brackets), headline checkpoint `best_ctx.pt`:

| c | y (seeds 0/1/2) | base (seeds 0/1/2) | ctx (seeds 0/1/2) |
|---|---|---|---|
| 1 | 10.26 (9.71 / 11.02 / 10.02) | 11.31 (10.85 / 10.21 / 12.72) | 9.19 (9.12 / 9.17 / 9.27) |
| 2 | 7.74 (8.21 / 7.51 / 7.49) | 9.17 (8.89 / 8.86 / 9.72) | 7.19 (7.13 / 7.10 / 7.35) |
| 4 | 6.21 (6.47 / 5.48 / 6.61) | 8.08 (8.51 / 7.56 / 8.14) | 5.84 (6.04 / 5.49 / 5.99) |
| 8 | 5.44 (5.68 / 5.11 / 5.51) | 7.30 (7.17 / 7.34 / 7.39) | 5.06 (5.52 / 4.28 / 5.29) |
| 10 | 5.27 (5.22 / 5.41 / 5.19) | 7.13 (7.13 / 7.04 / 7.22) | 5.19 (5.48 / 4.82 / 5.26) |

Paired comparisons in mm² (squared error averaged over seeds per test cube, mean over the 100 cubes, 95%
bootstrap; then the seed-matched difference, mean ± SE over the 3 seeds), as in `scripts/paired_v2.py`:

| c | y minus base | seed-matched | y minus ctx | seed-matched |
|---|---|---|---|---|
| 1 | −22.5 [−62.2, +11.2] | −22.5 ± 22.7 | +21.0 [+2.8, +42.1] | +21.0 ± 8.2 |
| 2 | −24.0 [−43.9, −6.2] | −24.0 ± 7.7 | +8.2 [−2.0, +18.3] | +8.2 ± 4.3 |
| 4 | −26.7 [−45.7, −13.4] | −26.7 ± 2.3 | +4.4 [−3.0, +12.0] | +4.4 ± 2.3 |
| 8 | −23.8 [−47.2, −7.6] | −23.8 ± 2.5 | +4.0 [−2.3, +9.7] | +4.0 ± 1.9 |
| 10 | −23.1 [−39.0, −10.9] | −23.1 ± 1.4 | +0.8 [−4.9, +6.3] | +0.8 ± 2.7 |

`last.pt` gives the same picture (c=10: y 5.16, base 7.02, ctx 5.17 mm). Full tables: `e1.csv` (per run),
`agg.csv` (seed mean and SE of the standardized MSE), `paired.csv`.

## Reading

- **Clearly better than base, by about 26% at c=10 (7.13 → 5.27 mm).** From c=2 up the paired interval
  excludes zero and the seed-matched difference is many SEs from zero. The seed-0 result holds up.
- **But only as good as ctx.** At c ≥ 2 no difference from ctx is significant (c=10: 5.27 against 5.19 mm).
  ctx reaches this level by only dropping the no-context position from the loss. At c=1 the y run is
  slightly worse than ctx.
- **Far from the 3.5 mm that would mean "the stall was arithmetic".** Also far from the known-parameter
  control (0.5 mm) and Bayes (0.002 mm). Handing the model y, and doing the multiplication for it, removes
  part of the gap. Most of the gap remains, and it looks like the in-context line fitting itself:
  inferring y = A F − B from a few (F, y) points and evaluating it at the query force.
- **Untested:** whether y plus ctx's loss stacks below 5 mm.

## Reproduce

```bash
for s in 0 1 2; do
  PYTHONPATH=src python scripts/train.py --dataset $CS282A_DATA/datasets/pilot_v1 --steps 150000 --seed $s \
      --eval-every 1000 --y-input --y-output --runs-root $CS282A_DATA/runs/ytarget_150000 --run-id y_s$s
done
PYTHONPATH=src python scripts/eval_y_run.py --data $CS282A_DATA --out results/v2/ytarget   # CPU, a few minutes
```

Seed 0 was trained at commit `6ba7071` and seeds 1–2 at `8b424a1`. The training code is identical between
the two; only results and the eval script changed. Each commit is recorded in the run's `config.json`.
Best validation loss on positions 1–10 (standardized): 2.05e-5, 2.04e-5 and 2.18e-5 for seeds 0, 1 and 2.

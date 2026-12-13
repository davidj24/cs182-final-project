# y-target run: does the model stall on arithmetic or on fitting the line?

One training run, `runs/ytarget_150000/y_s0` (seed 0, 150k steps, about 34 min on one RTX 4090).
Everything is as base except:

| Part | Base | This run |
|---|---|---|
| Outcome token | distance, asinh(distance) | distance, asinh(distance), **y = d / (F T²)** |
| Model output | distance | **y**, then d = F T² y outside the network |
| Loss | squared error of d | (F T²)² (ŷ − y)², which is the same squared error of d (tested) |

Because the loss is the same number as base's, the validation loss and the `best_ctx.pt` rule are directly
comparable. All models below are scored through the report's `model_predict` on the same 100 E1 test cubes.

## Result

E1 RMSE in mm, headline checkpoint `best_ctx.pt`:

| c | y run (s0) | base s0 | base s1 | base s2 | ctx s0 |
|---|---|---|---|---|---|
| 1 | 9.71 | 10.85 | 10.21 | 12.72 | 9.12 |
| 2 | 8.21 | 8.89 | 8.86 | 9.72 | 7.13 |
| 4 | 6.47 | 8.51 | 7.56 | 8.14 | 6.04 |
| 8 | 5.68 | 7.17 | 7.34 | 7.39 | 5.52 |
| 10 | 5.22 | 7.13 | 7.04 | 7.22 | 5.48 |

Paired against base s0 (squared-error difference, mm², 95% bootstrap over cubes): c=4 −30.6 [−59.8, −7.0],
c=8 −19.2 [−47.7, +1.3], c=10 −23.7 [−47.6, −6.6]. Against ctx s0 no difference at c ≥ 4 is significant
(c=10: −2.9 [−19.7, +9.1]). `last.pt` gives the same picture (c=10: 5.31 against base s0 6.88 and ctx s0 5.44).
Full tables: `e1.csv`, `paired.csv`.

## Reading

- **It is the "in between" case, not "well below 7 mm".** At c ≥ 4 the y run is better than all three
  base seeds (20–27% lower than the base seed mean), so the gain is not seed noise. But at 10 pushes it is at 5.2 mm, the level
  ctx already reaches by only dropping the no-context position from the loss. It is far from the 3.5 mm
  that would mean "the stall was arithmetic", from the known-parameter control (0.5 mm), and from Bayes
  (0.002 mm).
- **So arithmetic is a small part of the stall, and most of it is elsewhere.** Handing the model y and
  doing the multiplication for it removes part of the gap. What is left looks like the in-context line
  fitting itself: inferring y = A F − B from a few (F, y) points and evaluating it at the query force.
- **What one seed cannot say.** The size of the gain over base (about 2 mm at c=10) needs seeds 1 and 2
  before it goes in a table. Whether y plus ctx's loss (dropping c=0) stacks below 5 mm is untested.

## Reproduce

```bash
PYTHONPATH=src python scripts/train.py --dataset $CS282A_DATA/datasets/pilot_v1 --steps 150000 --seed 0 \
    --eval-every 1000 --y-input --y-output --runs-root $CS282A_DATA/runs/ytarget_150000 --run-id y_s0
PYTHONPATH=src python scripts/eval_y_run.py --data $CS282A_DATA --out results/v2/ytarget   # CPU, ~1 min
```

Trained at commit `6ba7071` (clean tree; recorded in the run's `config.json`). Best validation loss on
positions 1–10: 2.05e-5 (standardized), at step 118,000.

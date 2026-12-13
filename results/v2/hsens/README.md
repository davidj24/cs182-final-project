# Hyperparameter sensitivity check (50k steps, one at a time around base)

Reviewer 3 asked whether the main conclusions depend on the training settings. Five short runs, each base
with one setting changed. All use seed 0, `pilot_v1` and 50,000 steps, with everything else as base
(warm-up 2,000 steps, cosine decay, TF32, loss on positions 0–10). They ran one after another on one RTX
4090, 10–11 min each. Only existing `scripts/train.py` options were used. No value was tuned; this is not
a search.

## Result

E1 RMSE in mm on the 100 test cubes, headline checkpoint `best_ctx.pt`, with Bayes (training prior) on the
same cases:

| Run | Change | c=1 | c=2 | c=10 | c=10 / Bayes | Clip active* |
|---|---|---|---|---|---|---|
| ref | none (base at 50k steps) | 9.75 | 8.34 | 7.27 | 2,915× | 1.9% |
| lr 3e-5 | learning rate ÷3 | 10.05 | 8.87 | 7.14 | 2,862× | 2.7% |
| lr 3e-4 | learning rate ×3 | 10.15 | 8.25 | 6.75 | 2,704× | 1.1% |
| batch 64 | batch size ÷4 | 10.65 | 9.57 | 7.72 | 3,094× | 7.0% |
| wd 0 | weight decay 0.01 → 0 | 9.70 | 8.15 | 7.32 | 2,932× | 2.0% |
| base, 150k steps | seeds 0 / 1 / 2 | 10.85 / 10.21 / 12.72 | 8.89 / 8.86 / 9.72 | 7.13 / 7.04 / 7.22 | 2,822–2,894× | 2.1–2.8% |
| Bayes | | 9.06 | 0.844 | 0.0025 | | |

\* Share of logged steps after warm-up where the gradient norm before clipping exceeded 1.0, so the clip was
active. The training log keeps every 50th step, so this is a 1-in-50 sample (about 960 steps for a 50k run).

At c=0 every run gives 1,231–1,255 mm, against Bayes' 1,236 mm. `last.pt` gives the same picture:
c=10 6.60–7.61 mm for the 50k runs and 6.88–7.17 mm for base. Full tables: `e1.csv` (every c, both
checkpoints, standardized MSE) and `train.csv` (wall time, clipping, best validation loss).

## Reading

- **The conclusions do not depend on these settings.** Every run plateaus at 6.75–7.72 mm at c=10, about
  2,700–3,100× Bayes. Every run gets almost all of its gain from the first push: from about 1.23 m at c=0
  to about 10 mm at c=1, then only to about 7 mm by c=10. That is the same shape as the main results.
- **No setting stands out beyond what one seed can resolve.** Base's three 150k seeds span 7.04–7.22 mm at
  c=10 and 8.86–9.72 mm at c=2. The largest moves are lr 3e-4 (7% lower than ref at c=10) and batch 64
  (6% higher, and it also sees a quarter of the rows). Both are small and come from one seed.
- **Training length barely matters.** 50k steps give 7.27 mm at c=10 and 150k give 7.04–7.22 mm, so three
  times the training improves c=10 by 1–3%. At c=2 the 50k run is not worse (8.34 against 8.86–9.72). The
  50k runs chose their checkpoint at steps 48–49k, so validation loss was still creeping down at the end.
  This points to a plateau, not to a lack of training.
- **Gradient clipping is rarely active:** 1–3% of sampled steps after warm-up, and 7% at batch 64, where
  gradients are noisier.

## Limits

One seed per setting; 50k steps, shorter than the main runs; batch 64 mixes batch size with the amount of
data seen; one setting changed at a time, so interactions are untested. The schedule shape, warm-up length
and dropout are not tested here (the first two would need a code change; dropout is unused because every
training row is freshly sampled).

## Reproduce

```bash
for spec in "ref_s0" "lr3e-5_s0 --lr 3e-5" "lr3e-4_s0 --lr 3e-4" "b64_s0 --batch 64" "wd0_s0 --wd 0"; do
  set -- $spec; id=$1; shift
  PYTHONPATH=src python scripts/train.py --dataset $CS282A_DATA/datasets/pilot_v1 --steps 50000 --seed 0 \
      --eval-every 1000 --runs-root $CS282A_DATA/runs/hsens_50000 --run-id $id "$@"
done
PYTHONPATH=src python scripts/eval_hsens.py --data $CS282A_DATA --out results/v2/hsens   # CPU, a few minutes
```

ref was trained at commit `d0a9624` and the other four at `093f741`, which adds only `scripts/eval_hsens.py`; the
training code is identical (empty diff of `src/` and `scripts/train.py`). Each run's commit is in its `config.json`.

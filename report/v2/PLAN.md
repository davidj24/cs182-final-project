# Report V2 plan (written Fri Dec 4)

## Dates (PT)
| When | What |
|---|---|
| Mon Dec 7, 10:59 PM | Report V2: **new** CMT submission (do not edit the V1 one), all four members listed with their CMT emails |
| Wed Dec 9 | Peer reviews, round 2 (individual) |
| Sat Dec 12 | Final report + public repo with code **and checkpoints** |

Sources: Ed 8580860 (V2), Ed 8544232 (requirements).

## Decisions fixed before any new result
- **Checkpoint for headline results:** lowest validation loss over positions 1-10 (`best_ctx.pt`). Final (`last.pt`)
  and all-position (`best.pt`) checkpoints are reported as sensitivity rows.
- **Seeds:** 0, 1, 2 for every headline configuration. Test sets and validation set are identical across runs.
- **Error bars:** mean and standard error across seeds; paired test-cube intervals are reported separately.
- **Noise:** additive Gaussian on observed displacements, sigma_d = 0.048 m (PROTOCOL section 5: 5% of the median
  training displacement). Training draws fresh noise per sampled row; validation and test noise is fixed by seed;
  an exact copy keeps its noisy value; targets stay clean.
- **One change at a time** against the baseline (pilot settings, 150k steps, 1,000 train cubes).

## A. No 5090 needed (this laptop)
| # | Task | Status |
|---|---|---|
| A1 | `best_ctx.pt` selection, noise in training, full-precision switch, tests | done |
| A2 | Expose the Bayes noise level; check it against brute-force integration | done (4 cases against a dense grid) |
| A3 | Noisy test sets, including fresh repeats vs exact copies at equal length | done: `noise_v1`, with `e3n` |
| A4 | Bayes-only study under noise: does noise make E2 and redundancy informative? | done: see below |
| A5 | 10x training-cube dataset; confirm test sets are unchanged | done: `cubes10_v1`; test sets differ only in ID numbers |
| A6 | Seed aggregation tables/figures | done (tried on smoke runs) |
| A7 | 5090 run script (resumable, evaluates each run) and smoke test | done: `run_v2.py`, `RUN_5090.md`; smoke-tested on the laptop, not yet on the 5090 |
| A8 | Fallback 20k-step seeds on the GTX 1650 (about 86 min each, AC power only) | not run: laptop on battery |
| A9 | V2 report draft: methods for noise and selection; cover V1 section 5.1 and the course requirements | draft `main.tex` written, planned from V1 section 5.1 (no reviews posted) |

### Findings so far (reference estimators only; no V2 transformer runs yet)
- Noise raises Bayes error from about 3e-12 to 8e-5 (standardized, E1 with 10 pushes), so it is informative.
- Fresh repeats and new durations beat exact copies for Bayes at every k >= 1.
- **E2 under noise has little power with 50 cubes**, even for Bayes (new-force query: interval includes 0 at c=2).
  Open decision: add a larger noisy E2 test set (for example 500 cubes). Evaluation only, no retraining.
- `cubes10_v1` is a fresh draw of 10,000 training cubes, not a superset of the pilot's 1,000.
- The V2 draft's main text is 11 pages; it has to be cut to 10 when results go in.

## B. RTX 5090 runs
Times are **estimates** (the pilot's 150k steps took 34 min on an RTX 4090; run the benchmark first).

| Group | Configuration | Seeds | Est. time | Priority |
|---|---|---|---|---|
| base | loss on positions 0-10, no noise | 0,1,2 | 1.5-2 h | 1 |
| ctx | loss on positions 1-10, no noise | 0,1,2 | 1.5-2 h | 1 |
| noise | loss on positions 0-10, sigma_d = 0.048 m | 0,1,2 | 1.5-2 h | 1 |
| cubes10 | 10,000 train cubes, no noise | 0,1,2 | 1.5-2 h | 2 |
| fp32 | full float32 matmul, no noise | 0 | 0.5 h | 3 |

Priority 1 is about 5-6 h; everything is about 7-9 h including evaluation. Commands: see `RUN_5090.md`.
To fit the V2 deadline, priority 1 should start by **Sunday morning**.

## C. Needs David or teammates
1. No round-1 reviews to address: CMT showed none for our V1 submission on Dec 4. If a teammate has any, fold them in.
2. Boot the 5090 into Linux and run `RUN_5090.md`, or make it reachable.
3. Every member: confirm a CMT account and its email.
4. Teammates: who writes which part of V2; whether anyone has edited the Overleaf or has work not pushed.
5. Before Dec 12: agree to publish checkpoints (for example as a GitHub release).
6. Approve any push, and the new CMT submission.
7. Each person does their own round-2 reviews by Dec 9.

## Risks
- No 5090 by Sunday: V2 reports the 20k-step seed runs from A8 and marks 150k seeds as in progress.
- Noise results may not separate the transformer from Bayes any better; that would be reported as it is.
- The V1 report is at the 10-page limit, so additions need cuts.

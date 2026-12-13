# CS182 project explainer

How the code works, what each V2 result shows and does not show, and likely oral-exam questions. Numbers are from the final V2 runs (Dec 5, 2026); the report (`report/v2/main.tex`) is authoritative where they differ.

## 1. The question in one paragraph

A cube with hidden mass m and friction μ is pushed with force F for time T and slides a distance d. Ideal physics gives
d = F T² (A F − B), with A = 1/(2 m² μ g) and B = 1/(2m). So y = d/(F T²) is a straight line in F.
- Pushes at **one** force all give the same y. After one noise-free push, more durations at that force add no information about (m, μ).
- Two pushes at **different** forces fix the line, hence m and μ.

So two contexts of the same length can carry very different information. The project asks whether a transformer's accuracy follows the *information* in its context or just its *length*. The yardstick is a Bayes estimator that knows the physics and the training prior. Under squared error, its posterior mean is the best possible predictor.

## 2. Pipeline, file by file

| Stage | File | What it does |
|---|---|---|
| Physics | `src/cs182_icl/physics.py` | Closed-form d, stop time, line coefficients. |
| Simulator | `src/cs182_icl/sim/rollout.py` | MuJoCo, one slide joint, explicit Coulomb friction μ m g, 1 ms steps. Agrees with the formula to ~3e-7 relative, by construction (it implements the same law). |
| Sampling | `src/cs182_icl/data/sampling.py` | m log-uniform [0.5, 1.5] kg, μ uniform [0.3, 0.6], F uniform [13, 26] N, k uniform 100–200 steps (T = k ms). Actions never depend on the cube. |
| Datasets | `src/cs182_icl/data/build.py`, `scripts/make_pilot_dataset.py` | Train 1,000 cubes × 32 pushes; val 100 cubes with 1,000 fixed 11-push rows; test sets E1 (100 cubes), E2 (50), E3 (50), E4 heavy (50). Each split has its own random stream and disjoint cube IDs. `checks.py` asserts the design. |
| Noise | `scripts/make_noisy_dataset.py` | `noise_v1`: σ_d = 0.05 × median training d ≈ 0.0478 m. Val/test noise is one fixed draw per `measurement_id`; an exact copy keeps its noisy value. Adds `e3n` (equal-length copies vs fresh measurements vs new durations). |
| 10× data | `cubes10_v1` | Same builder, 10,000 training cubes. Test cubes and actions are identical to pilot_v1 except ID numbers. |
| Larger E2 | `scripts/make_e2_large.py` (new in V2) | `noise_e2big_v1`: 500 new cubes, same E2 design and noise rule, new random stream, cube IDs ≥ 1,000,000, checked against all train/val cubes. Added **after** seeing that 50 cubes had little power. |
| Tokens | `src/cs182_icl/model/tokens.py` | Push token `[F̃, T̃, 0, 0, 0]`; outcome token `[0, 0, d̃_obs, asinh(d_obs/0.01)~, 1]`. Tilde = standardized with training-split mean/std. |
| Model | `src/cs182_icl/model/gpt2.py` | GPT-2-style: linear input → learned positions → 12 pre-LN blocks (8 heads, width 256, 4× GELU MLP) → LN → linear head. 9,485,057 parameters. Causal attention via `scaled_dot_product_attention(is_causal=True)`. |
| Training | `src/cs182_icl/train/loop.py`, `train/data.py`, `scripts/train.py` | Each row: 11 distinct pushes of one cube in random order (22 tokens). Prediction for push j is read at push token j (position 2j), which cannot see outcome j. Loss: MSE on standardized clean d over positions `first_pos..10`. AdamW lr 1e-4, wd 0.01, batch 256, 2k warmup + cosine, grad clip 1, 150k steps, TF32 matmul. Noise runs add fresh noise to the inputs of every sampled row; targets stay clean. |
| Checkpoints | `loop.py` | `best.pt` = lowest val loss over all 11 positions; `best_ctx.pt` = lowest over positions 1–10 (**headline**, fixed before any V2 run); `last.pt` = final. |
| Prediction | `src/cs182_icl/model/predict.py` | Builds context + query tokens, zeroes everything after the query push, reads position 2c, de-standardizes. |
| References | `src/cs182_icl/reference/bayes.py`, `physics_fit.py`, `oracle.py` | Bayes: posterior mean with adaptive nested quadrature (inner over μ uses that d is affine in 1/μ; outer Gauss–Legendre over log m with zoom). Copies are removed by `measurement_id`; repeated measurements of one action are averaged with variance σ²/n + τ². τ = 9.5e-7 f + 1e-4 m allows tiny simulator mismatch. Physics fit: same-force rule or least squares on two+ forces ≥ 3 N apart, else "not determined". |
| Evaluation | `src/cs182_icl/eval/*`, `scripts/eval_run.py` | Runs E1–E4 (+E3N on noisy data), writes `e*_metrics.csv` and `e*_paired.csv`. Reference predictions are cached by a hash of code + cases. |
| Matrix | `scripts/run_v2.py` | Trains and evaluates base/ctx/noise (priority 1), cubes10 (2), fp32 (3). Resumable. |
| Aggregation | `scripts/aggregate_seeds.py` | Mean ± SE over seeds per (config, checkpoint, dataset, experiment, cell, c, method); validation curves. |
| Paired analysis | `scripts/paired_v2.py` (new in V2) | Per-test-cube squared errors averaged over seeds; paired bootstrap across configurations, within a configuration (E2 B−D, E3N fresh−copy), and against Bayes. Also seed-matched differences with SE over seeds. |

## 3. Configurations (one change each against base)

| Name | Change | Why |
|---|---|---|
| base | none (pilot settings, 150k steps, 1,000 cubes, loss on positions 0–10) | reference point |
| ctx | loss on positions 1–10 only (`--loss-first-pos 1`) | position 0 (no context) is ~99.95% of the loss; does it starve the contextual positions? |
| noise | σ_d = 0.048 m on observed displacements | makes Bayes error large enough that information effects become measurable |
| cubes10 | 10,000 training cubes | task diversity (Raventós et al.) as a cause of the plateau |
| fp32 | full float32 matmul instead of TF32 | numerical precision as a cause of the plateau (one seed) |

## 4. Experiments

- **E1**: 10 random context pushes per cube, prefixes c = 0,1,2,4,8,10, same query. Error vs amount of context.
- **E2**: query force in [17, 22] N. Cells: A same-force context at F_q; B one force ≥3 N away; C distinct forces including F_q; D distinct forces all ≥3 N away. A/C and B/D share durations. **B − D on a new-force query is the information contrast.**
- **E3**: two bracketing base pushes + k exact copies. Noise-free: tests only robustness to duplicates.
- **E3N** (noisy): base + k extra observations that are copies, fresh measurements, or new durations, equal length. **Fresh − copy tests whether the model distinguishes new information from repetition.**
- **E4**: heavy cubes m ∈ [1.5, 2.0] kg, outside training. Broad-prior Bayes as a fairer reference.

Metrics: standardized MSE = squared error / training Var(d) (2.33 m²), same denominator for every method; median relative error.

## 5. Statistics: what each interval means

- **SE over seeds** (aggregate_seeds): how much the result moves when retraining with a new seed. n = 3, so it is crude.
- **Paired bootstrap over test cubes**: how much the result would move on new test cubes for the *same* trained models. It ignores seed variation.
- Neither includes the other. Report both; say which one a claim rests on.
- Paired differences are taken on the same cubes because cube difficulty varies by orders of magnitude and cancels in the difference.

## 6. Results

**All 13 runs (base, ctx, noise, cubes10 x 3 seeds; fp32 x 1).** Values are sMSE (MSE / pilot Var(d)), mean ± SE over seeds; intervals are 95% paired bootstrap over test cubes on seed-averaged errors.

- Noise-free E1: base 2.2e-5 ± 0.03e-5 at c=10; Bayes 2.7e-12. ctx: 1.2e-5. ctx - base = -1.0e-5 [-1.6, -0.6] at c=10, SE over seeds 0.07e-5: real, but the gap to Bayes stays ~7 orders. H1 not supported.
  - What it doesn't show: the full cause of the plateau. ctx and cubes10 each explain part of it (next bullet); training length and model size are untested.
- Plateau causes, each minus base at c=2 / c=10 (% of base's MSE, bootstrap over cubes): ctx -38% / -47%; cubes10 -39% / -32%; fp32 -10% [-37, +17] / -6% [-17, +5] (one seed, not detectable). So loss weighting and data quantity both matter; matmul precision doesn't show up. None removes more than about half of base's error, and Bayes is ~7 orders lower.
  - Likely question: "Would ctx + cubes10 together close the gap?" Untested; the combination was not run.
- One push: median relative error 56% -> 0.57% (Bayes 0.46%). This is the prior, not leakage (Section "Why one push works").
- Noise-free E2 B-D (1e-5): Bayes 2.25 (c=2), 1.35 (c=4); ctx 1.50, 1.18; base 1.48, 0.62 (c=4 interval includes 0). Weak test: effect is the size of the model's own error.
- Noise-free E3: copies don't change Bayes, but lower base's error slightly (k=2: -0.69e-5, interval excludes 0). Redundancy doesn't hurt; small length effect.
- Noisy E1: noise model 9.0e-5 vs Bayes 8.0e-5 at c=10 (+13% [-7, +31]); +9% [-4, +23] at c=2. Base on noisy data +158% at c=10.
  - Odd: at c=1 the noise model (3.1e-3) is slightly worse than base (2.8e-3) and Bayes (2.9e-3); the noise-base interval includes 0.
- Noisy E2, 500 cubes, B-D at c=2 (1e-4): Bayes +4.26 [1.57, 7.20], noise +4.16 [1.33, 7.22], base +5.23. c=4: 3.14 / 3.46 / 4.27. On the original 50 cubes every c=2 interval includes 0.
  - The contrast matches Bayes. The levels don't quite: noise model is +3% [0, 6] (cell B) and +7% [3, 10] (cell D) above Bayes, both significant.
- E3N fresh-copy at k=8 (1e-4): noise -4.38 vs Bayes -4.43. Copies: noise model's error falls from 6.2e-4 (k=0) to 5.8e-4 (k=8), against Bayes' 5.6e-4 (+5% [-9, +17]); Bayes is flat. Fresh k=8: 1.4e-4 vs Bayes 1.1e-4, +27% [+7, +51]: the model uses fresh measurements but not fully.
- Heavy cubes (E4): noise model beats training-prior Bayes by 19% (c=2) and 41% (c=10). That Bayes's prior excludes m>1.5, so it is not optimal; this is not "better than optimal".
- **Final-report floor checks.**
  - Known-parameter control (same model, true log m and mu appended to every push token, 3 seeds): sMSE 1.2e-7 at c=0, 8.9e-8 at c=10. Base is 253x higher at c=2 and 246x at c=10 (ctx 130x). So most of the transformer's error is inferring the cube. The control is still >4 orders above Bayes (2.7e-12): this architecture/training has its own floor.
  - Bayes over the 1,000 training cubes: 1.4e-4 at c=10 (noise-free), 2.2e-4 (noisy). Worse than every configuration, so the transformer is not just recalling training cubes.
  - Precision: evaluation already ran with TF32 off (PyTorch default); a CPU re-evaluation of base reproduces the GPU numbers.
- **Final-report gain tests (model gain minus Bayes gain, paired bootstrap, 1e-4 sMSE).** Noise model: E3N fresh-copy k=8 +0.05 [-0.65, +0.92] (+1% [-15, +21] of Bayes' gain); k=2 -0.19 [-0.57, +0.19]; new durations k=8 -0.10 [-0.74, +0.67]; E2 B-D on 500 cubes c=2 -0.10 [-0.45, +0.28] (-2% [-10, +7]). No detectable difference. Base at k=8 gains *more* than Bayes (-4.38 [-8.41, -0.85]) because its error with copies is high.
- **Plateau follow-ups (Dec 12, branch `report-final`).** RMSE at c=10: base 7.1 mm, ctx 5.2, cubes10 5.9, known-parameter 0.45, Bayes 0.0025.
  - Ratio configuration (3 seeds): the network gets y = d/(F T²) on outcome tokens and outputs y; loss equal to base's. 5.3 mm at c=10: about 45% below base's MSE [-77, -21], not detectably different from ctx (+3% [-18, +23]). So the arithmetic of forming the ratio is part of the plateau, not most of it.
    - What it doesn't show: whether ratio and ctx fix the same thing (never combined).
  - Sensitivity check (5 runs, 50k steps, one seed): learning rate x3 and /3, batch 64, weight decay 0 all plateau at 6.7-7.7 mm at c=10. 50k steps give 7.3 mm against 7.0-7.2 mm at 150k, so the plateau is not a short-training effect over this range. Beyond 150k is untested.
  - Probe: linearly decoded (log m, μ) plugged into the formula gives 39-64 mm, against 5-11 mm for the models' outputs and 58-71 mm for a random network. No read-out beats the output. The probe's own resolution is 2.6-5.1 mm on the known-parameter model, so it cannot locate the bottleneck.
  - Errors are systematic: signed errors correlate across seeds at 0.83 (base), 0.90 (ctx), 0.96 (cubes10). The half of test cubes that slides most carries 84% of base's squared error.
  - Likely question: "So why does it plateau?" Our reading: imprecise fitting of the line y = A F - B from the context. That is an interpretation, not a tested cause.
- Honest one-liner: under noise the transformer's *gains* from information show no detectable difference from Bayes' in paired tests; its *level* is close to Bayes but measurably above it when contexts get long and informative. Without noise it plateaus far above Bayes.

## 7. Likely oral-exam questions

**Q: Why is one push already so informative (0.57% error at c=1 in the pilot)?**
A: One push fixes y = A F − B at one force, a line in (A, B). The prior box (m in [0.5, 1.5], μ in [0.3, 0.6]) cuts that line to a short segment, and along it predictions at other forces barely change. Exact Bayes at c=1 gets 0.46%. So it is mostly the prior, not a leak. The leakage audits: writing the true answer into the query outcome slot changes the prediction by exactly zero (causal mask); swapping another cube's context raises error to 71%.

**Q: Why compare to Bayes and not just the physics fit?**
A: Under squared error, the posterior mean under the training distribution is the best any predictor can do on that distribution. The gap to it measures information left unused. The physics fit ignores the prior, so it is undefined with one force and noisy with few pushes.

**Q: Is Bayes a strict lower bound?**
A: Not exactly. It includes a tiny discrepancy term τ = 9.5e-7 f + 1e-4 m, so it is optimal for a slightly softened likelihood. At the noise-free errors of ~1e-11 this matters; at the transformer's ~1e-5 it does not. Under noise (σ = 0.048 m) τ is negligible.

**Q: How do you stop the model seeing the answer?**
A: The prediction for push j is read at push token j, before outcome j. Attention is causal (`is_causal=True`). At test time everything after the query push is zeroed too.

**Q: Why standardized MSE with a shared denominator instead of NMSE(c)=MSE(c)/MSE(0)?**
A: A per-method denominator changes the scale per method and hides absolute differences. We divide every method's MSE by the same training Var(d). Caveat: the evaluator uses each dataset's own training variance, and cubes10's differs (2.253 vs 2.333 m²). The V2 tables divide every MSE by the pilot variance so configurations are comparable.

**Q: Why the best_ctx checkpoint?**
A: Position 0 (no context) is about 99.95% of the validation loss, so selecting on the all-position loss selects on no-context error. best_ctx selects on positions 1–10, the behaviour we study. The rule was fixed before any V2 run. last and best are reported as sensitivity rows.

**Q: Error bars: over what?**
A: Two kinds. SE over 3 training seeds (does the result survive retraining?) and paired bootstrap over test cubes (does it survive new test cubes for these models?). They answer different questions and neither contains the other.

**Q: Why add noise?**
A: Noise-free, Bayes reaches ~1e-11 from c=2 while the transformer sits at ~3e-5, so every information contrast for Bayes (~1e-5) is the size of the transformer's error floor. Noise raises Bayes's error to ~1e-4, so information differences become large relative to the model's error and testable. Noise also makes copies and fresh measurements genuinely different (E3N).

**Q: Why was a 500-cube E2 set added, and isn't that p-hacking?**
A: Bayes alone (no model involved) showed the 50-cube noisy E2 contrast at c=2 had an interval including zero, so the test had little power even for the optimal estimator. The larger set is evaluation only, same design, new cubes, built before looking at any transformer result on it. Both sets are reported, and the report says when and why the larger one was added. Training, steps, seeds and selection were not changed.

**Q: Why did you replace the MuJoCo contact scene?**
A: A free cube on a plane rotated or hopped in most pushes (906/1,000 rotated > 1°); normal force reached 8–41× mg. It did not realize the assumptions behind the analytic reference. The 1D slide joint with explicit Coulomb friction matches the law to 3e-7, by construction. So claims are about ideal dynamics only.

**Q: What does the transformer architecture look like? Parameters?**
A: Linear 5→256 input, learned positions (22), 12 pre-LN blocks of 8-head causal attention + 4× GELU MLP, final LN, linear 256→1. Per block ≈ 4·256² (attention) + 8·256² (MLP) ≈ 790k; ×12 ≈ 9.46M; plus embeddings and head → 9,485,057.

**Q: What would you do with more time?**
A: Log-target variant; longer training; E2/E3 on heavy cubes; linear probes for log m and μ in the residual stream; a structured-context training mixture so single-force contexts are not out of distribution.

**Q: What is the main confound in E2?**
A: Training contexts use random forces, so single-force contexts are rare in training. A same-vs-distinct gap could reflect familiarity rather than information. Comparing against Bayes on the same contexts separates what the information allows from what the model does, but does not remove the familiarity effect.

**Q: Why might the transformer plateau at ~0.4% while Bayes keeps improving?**
A: Candidates, each tested by one V2 configuration: loss dominated by position 0 (ctx), too few training tasks (cubes10), TF32 precision (fp32), optimization/budget (not tested: longer training). See section 6 for what the runs showed.

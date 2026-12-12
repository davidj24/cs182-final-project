# Report V2: what changed and what was cut

## Cut from the main text (11 pages -> 10 or fewer)
1. Related work condensed from six subsections to four paragraphs. Every citation kept; removed descriptive detail
   (e.g. per-paper findings for the gradient-descent line of work, examples of physical-inference systems).
2. V1 pilot result figures and tables (training curve, E1, E2, E3/E4, ablation, noisy-reference table) replaced by
   the V2 seed results: three figures (`fig_v2_curves`, `fig_v2_e1`, `fig_v2_noise`) and four tables
   (`tab_v2_e1`, `tab_v2_configs`, `tab_v2_contrasts`, `tab_v2_vs_bayes`).
3. The V1 loss-weighting ablation (20k steps, one seed) moved to an appendix paragraph. The ctx configuration repeats
   it at full length with three seeds.
4. The V1 noisy-reference table removed; its Bayes values appear in the V2 tables.
5. Per-position validation figure and the V1 "additional tables" appendix removed (V1 report keeps them). Replaced by a
   checkpoint-sensitivity table for the V2 runs.
6. "Work in progress and plan for V2" replaced by a short "Next steps" paragraph.
7. Reproduction appendix shortened to point at `report/v2/README.md`.

## Added
- Configuration paragraph in Methods (base, ctx, noise, cubes10, fp32).
- Uncertainty paragraph now covers both SE over seeds and bootstrap over test cubes.
- 500-cube noisy E2 evaluation set (`noise_e2big_v1`), added after the 50-cube Bayes-only evaluation showed little
  power. Both sets reported.
- Every number in the results text is generated into `report/v2/tables/numbers.tex` by `scripts/make_v2_report.py`.

## Final report (Dec 12): responses to peer review
Reviews: 4 on V2 (CMT paper 83), 7 on V1 (paper 65). Soomi's wording fixes (`REVIEW_FIXES.md`) are merged first.

| Review request | Where | What we did |
|---|---|---|
| Measure the architecture's own error floor: same model given the true m and mu (all 4 V2 reviewers; V1 R4, R7) | Methods "Floor checks", Results 4.2, Table 2 | New known-parameter model (`scripts/train.py --known-params`, 3 seeds, 150k steps, same checkpoint rule), evaluated by `scripts/floor_checks.py`. Result: its sMSE is about 1e-7; base's error is about 250 times higher, so most of base's error is inferring the cube; the control itself stays more than four orders of magnitude above Bayes |
| Compare with Bayes over the 1,000 training cubes (V1 R4, R7) | Results 4.2, Table 2 | Added (`floor_checks.py`); it is worse than every transformer configuration |
| Re-evaluate with TF32 off (V1 R4, R7) | Results 4.2 | Evaluation already runs in full float32; CPU re-prediction matches; training precision is the fp32 configuration |
| Directly test model gain minus Bayes gain instead of "similar" (all 4 V2 reviewers) | Results 4.5, Table 4 last column | New paired bootstrap (`paired_v2.py` -> `gain_vs_bayes.csv`) |
| Explain why the training ranges were narrowed (V2 R3) | Introduction, changes (v) | Added, with the reason from `docs/PROTOCOL.md` |
| Define "context push" early (V2 R1) | Introduction | Added |
| Justify the token design (V2 R1) | Methods 3.3 | Added |
| Discuss E4 more (V2 R1; V1 R7 confound) | Results 4.6 | Expanded, including the displacement-scale confound |
| Caption and wording fixes (Soomi's list) | Figure 4, Table 4, Section 3.5, Appendix A/C | Done |
| Train on mixed single-force contexts; wider prior; MLP baseline (V2 R2, R5; V1 R1, R3, R6) | Discussion, next steps | Not done (each needs new datasets and full training); listed as next steps |

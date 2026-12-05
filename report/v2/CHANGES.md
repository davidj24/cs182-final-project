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

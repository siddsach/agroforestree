# T137 supersampling simulation (2026-10-28)

Protocol declared (T137 and the Part A extension) before running. B028 attempt `full_20261028a`; frozen T133e 10 km folds; inner-validation selection only; test folds scored once. Code: `reproduction/b028_public_reproduction_20261021/t137_supersampling.py` (Part B jobs ran from snapshot `t137/code`, commit recorded in `t137/code/COMMIT`); figure script `make_figures.py`.

Tail species (12, < 500 positives): Samanea saman, Ziziphus jujuba, Aegle marmelos, Areca catechu, Tectona grandis, Ficus benghalensis, Eucalyptus tereticornis, Morus alba, Ficus religiosa, Tamarindus indica, Mangifera indica, Dalbergia sissoo. Mean tail prevalence 1.2%.

![T137](t137_figure.png)

## Part A: ranking with existing out-of-fold predictions (FINAL view; tail-macro, pooled over folds)

| Ranker | K=25 precision | enrichment | candidates per 100 positives | K=200 precision | enrichment | recall@200 |
|---|---|---|---|---|---|---|
| GSV + S2 TempCNN + SINR (late fusion, T124 weights) | 0.450 | 38.8 | 222 | 0.146 | 12.0 | 0.68 |
| GSV BioCLIP+LoRA | 0.434 | 37.5 | 230 | 0.140 | 11.5 | 0.65 |
| Two-stage: S2+SINR top 500 -> GSV rerank | 0.365 | 31.8 | 274 | 0.095 | 7.9 | 0.45 |
| Two-stage: S2+SINR top 200 -> GSV rerank | 0.309 | 26.7 | 324 | 0.063 | 5.2 | 0.30 |
| S2 TempCNN + SINR (late fusion) | 0.113 | 9.8 | 882 | 0.063 | 5.2 | 0.30 |
| S2 TempCNN | 0.111 | 9.7 | 904 | 0.061 | 5.1 | 0.29 |
| SINR | 0.052 | 4.5 | 1,923 | 0.050 | 4.2 | 0.24 |
| Random | prevalence | 1 | 8,216 | prevalence | 1 | - |

Full tables: `parta_final.csv` (+ `_per_species.csv`, K = 25/50/100/200), PRELIMINARY seed-42 view `parta_prelim_s42.csv` (same picture: S2+SINR 9.6x, two-stage M=500 30.2x, GSV 35.8x at K = 25). Satellite+location ranking enriches tail species ~5-10x over random; reranking the satellite shortlist with the GSV model (the real pipeline) multiplies that by ~3 at small K; at K = M the two-stage pipeline equals its stage 1 by construction.

## Part B: retraining with a ranked vs random budget (3 model seeds; `partb_s42-44.*`; seed 42 alone in `partb_s42.*`)

Ranked selection (round-robin over tail species, ranker = seed-trained S2+SINR) collects ~1.7x more tail positives than random: B = 500 -> 104-146 vs 62-89 per fold; B = 1000 -> 178-258 vs 122-170 (`partb_s42-44_selected_tail_positives.csv`). Retraining turns this into little AP:

| Model | Budget | Tail macro AP ranked | random (mean of 3) | seed only | ranked - random [95% CI] | ranked - seed [95% CI] |
|---|---|---|---|---|---|---|
| S2+SINR fusion | 500 | 0.066 | 0.068 | 0.066 | -0.001 [-0.006, +0.003] | +0.001 [-0.005, +0.006] |
| S2+SINR fusion | 1000 | 0.071 | 0.068 | 0.066 | +0.003 [-0.001, +0.007] | +0.005 [+0.001, +0.010] |
| S2 TempCNN | 1000 | 0.068 | 0.068 | 0.064 | +0.000 [-0.004, +0.005] | +0.004 [-0.001, +0.010] |
| SINR | 1000 | 0.052 | 0.047 | 0.048 | +0.005 [+0.002, +0.007] | +0.003 [-0.001, +0.007] |

Upper bound (seed + all of G, ~3,500 pixels): fusion tail AP 0.072. Top-5 macro AP (no harm): fusion 0.386 seed / 0.388 ranked500 / 0.396 ranked1000 / 0.411 all G; ranked500 is below random500 on top 5 (-0.009 [-0.012, -0.005]) because ranked selection spends the budget on tail candidates. Reading: ranking finds tail trees efficiently (Part A), but with these S2/SINR recipes a few hundred extra tail examples barely move tail AP; even all of G adds only +0.007.

## Disclosed limitations

- The pool is cleaner than real candidates: every pixel has a GSV image and a label, and it is mostly core19 (1,548 non-core19 pixels of 17,671).
- Prevalence in the pool differs from the real candidate population (the pool was itself curated), so precision/enrichment and candidates-per-100 do not transfer directly.
- Annotation cost and GSV yield (images missing or unusable in the field) are not simulated; the two-stage pipeline assumes a GSV image for every stage-1 candidate.
- Part B uses one fixed candidate fold per test fold (G = fold F+1) and 3 random draws; CIs resample location groups of the test folds only.

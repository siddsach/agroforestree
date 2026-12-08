# T140 pseudo-label experiment (2026-10-28)

Protocol declared (T140) before running. Question: does S2 TempCNN trained on GSV-model-predicted labels approach S2 trained on human labels? B028 attempt `full_20261028a`, frozen T133e 10 km folds, same pool and S2 TempCNN recipe as the main `s2_tcnn` arm; pseudo-labels are hard one-hot top-1 over the 19 core species; S2 early stopping/checkpoint on PSEUDO-labels only; test = human labels on the held-out fold, scored once. Code `reproduction/b028_public_reproduction_20261021/t140_pseudolabels.py` (jobs from snapshot `c5c3c03`; ids in `$OUT/attempts/full_20261028a/t140/submissions.txt`): zero-shot 50022575; cross-fit LoRA 50022578 / 50022756 / 50022759 (seeds 42/43/44, 10 runs each, all COMPLETED); S2 arrays 50022718/50022739 (seed 42), 50022757/50022758, 50022760/50022761 (all COMPLETED); report jobs 50023539 (PRELIMINARY) and 50023540 (FINAL).

Files: `t140_final.*` = 3 model seeds (S2 human-label row = the FINAL 3-seed `s2_tcnn`; pseudo-label rows = mean of seeds 42/43/44; cross-fit labels from the LoRA of the same seed); `t140_prelim_s42.*` = seed 42 only.

## Result (FINAL; pooled out-of-fold macro AP; deltas vs the human-label row, paired location-group bootstrap, 95% CI)

| Row | All 19 | Karnataka | Rajasthan | Top 5 | All 19 - human [CI] | Top 5 - human [CI] |
|---|---|---|---|---|---|---|
| S2 TempCNN, human labels (main arm) | 0.170 | 0.116 | 0.151 | 0.390 | - | - |
| S2 TempCNN, trained-GSV (cross-fitted) labels | 0.139 | 0.088 | 0.142 | 0.366 | -0.031 [-0.039, -0.025] | -0.024 [-0.030, -0.017] |
| S2 TempCNN, zero-shot BioCLIP-2 labels | 0.106 | 0.076 | 0.111 | 0.305 | -0.064 [-0.071, -0.059] | -0.085 [-0.093, -0.077] |
| Chance | 0.048 | 0.052 | 0.068 | | | |

Label quality against human labels on the outer training pixels (pooled over the 5 outer folds; each pixel counted in its 4 training folds):

| Labeller | Macro AP (19) | Macro AP (top 5) | Top-1 accuracy (core19 pixels) |
|---|---|---|---|
| GSV zero-shot BioCLIP-2 (3-template text bank) | 0.129 | 0.288 | 0.247 |
| GSV BioCLIP+LoRA cross-fitted, seed 42 / 43 / 44 | 0.369 / 0.361 / 0.368 | 0.689 / 0.684 / 0.690 | 0.619 / 0.615 / 0.621 |

Reading: S2 trained on cross-fitted GSV labels (62% top-1 correct) keeps about 82% of the human-label macro AP (0.139 vs 0.170) and 94% on the top 5 (0.366 vs 0.390); the loss is smaller in Rajasthan (-0.009) than in Karnataka (-0.028). Zero-shot BioCLIP-2 labels (25% top-1 correct) lose much more (0.106; top 5 0.305) but are still about 2x chance. PRELIMINARY seed 42 gives the same ordering (0.159 / 0.130 / 0.100).

## Disclosures

- Hard top-1 labels force a core19 species on every labelled pixel, including the 1,548 pool pixels whose human label is non-core19 (all-negative); this is part of what the pseudo-label setting measures.
- Deviation from the declaration (found after the run, NOT rerun): the declaration said the 5 pool pixels without a GSV image get no pseudo-label. In the cross-fitted setting `lora_arm` scores image-less pixels with the inner-train prevalence, so 3-5 of ~14,100 training rows per fold (<= 0.04%) received the most prevalent species as a hard label instead of being dropped (zero-shot correctly drops them: 70,664 vs 70,684 label rows). Expected effect negligible; a rerun of the 15 cross-fit S2 jobs (CPU, ~3 min each) would remove it if Sidd wants strict adherence.
- The cross-fit halves split blocks evenly (71-91 blocks each) but not pixels (A has 5,707-6,644 of ~14,100 training pixels per fold); the GSV labeller of each half trained on its own half only, with epoch selection on human labels inside that half (the labeller's training, not the S2 model's).
- Label-quality rows are on the outer training pixels (what S2 trained on), not on the test folds.

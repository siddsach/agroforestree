# T138 canopy-fraction analysis (2026-10-28)

Declared (T138) before running; no retraining. Main file: `t138_final.md` (FINAL 3-seed out-of-fold predictions); `t138_prelim_s42.md` = seed 42 only. Code `reproduction/b028_public_reproduction_20261021/t138_canopy.py`.

Reading (FINAL, all 19 species): S2 TempCNN beats SINR in every stratum, and the gap grows with canopy cover: +0.030 [0.024, 0.038] at zero Meta canopy cover (10,795 of 17,671 pixels, 61%) to +0.083 [0.065, 0.110] at >= 0.5 cover; S2 macro AP rises 0.157 -> 0.222 while SINR stays 0.127-0.139 and chance ~0.048. PlanetScope follows S2. Pixels with 2+ labelled trees (756) score higher than single-tree pixels for all three models (S2 0.212 vs 0.169).

Caveats: strata differ in species composition and size (macro AP over species with >= 5 positives per stratum); the canopy map is the Meta 1 m canopy cover over the exact 10 m pixel (positive control, SHA256 b76060d9...), an input outside the B028 inputs lock; 61% zero canopy suggests the canopy map misses many labelled trees (or placement error), so "0" is not "no tree". Descriptive, not causal.

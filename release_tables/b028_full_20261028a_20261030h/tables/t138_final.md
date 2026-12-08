# T138 canopy-fraction analysis (final)

Out-of-fold predictions (10 km blocked CV, B028 `full_20261028a`), no retraining. Strata as T133d. Macro AP over species with >= 5 positives in the stratum; chance = their mean prevalence; delta = S2 TempCNN - SINR, paired location-group bootstrap 95% CI.

| Variable | Stratum | Species | Pixels | n sp. | Chance | S2 TempCNN | PS TempCNN | SINR | S2 - SINR [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| canopy_cover | 0 | all19 | 10,795 | 19 | 0.047 | 0.157 | 0.158 | 0.127 | +0.030 [+0.024, +0.038] |
| canopy_cover | 0 | top5 | 10,795 | 5 | 0.132 | 0.362 | 0.363 | 0.306 | +0.056 [+0.043, +0.069] |
| canopy_cover | (0,0.25) | all19 | 3,548 | 19 | 0.049 | 0.185 | 0.178 | 0.125 | +0.060 [+0.047, +0.076] |
| canopy_cover | (0,0.25) | top5 | 3,548 | 5 | 0.146 | 0.424 | 0.416 | 0.314 | +0.110 [+0.089, +0.128] |
| canopy_cover | [0.25,0.5) | all19 | 1,762 | 19 | 0.049 | 0.209 | 0.203 | 0.136 | +0.073 [+0.056, +0.098] |
| canopy_cover | [0.25,0.5) | top5 | 1,762 | 5 | 0.144 | 0.450 | 0.428 | 0.320 | +0.130 [+0.100, +0.161] |
| canopy_cover | >=0.5 | all19 | 1,566 | 19 | 0.049 | 0.222 | 0.206 | 0.139 | +0.083 [+0.065, +0.110] |
| canopy_cover | >=0.5 | top5 | 1,566 | 5 | 0.143 | 0.440 | 0.466 | 0.329 | +0.111 [+0.082, +0.143] |
| trees_in_pixel | 1 | all19 | 16,915 | 19 | 0.048 | 0.169 | 0.168 | 0.126 | +0.043 [+0.038, +0.049] |
| trees_in_pixel | 1 | top5 | 16,915 | 5 | 0.138 | 0.391 | 0.389 | 0.309 | +0.082 [+0.072, +0.092] |
| trees_in_pixel | 2+ | all19 | 756 | 18 | 0.049 | 0.212 | 0.217 | 0.149 | +0.063 [+0.030, +0.100] |
| trees_in_pixel | 2+ | top5 | 756 | 5 | 0.125 | 0.377 | 0.393 | 0.313 | +0.064 [+0.019, +0.109] |

![T138 figure](t138_final.png)

Per-species APs: `t138_final_per_species.csv`.

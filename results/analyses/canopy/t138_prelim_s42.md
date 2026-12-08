# T138 canopy-fraction analysis (prelim_s42)

Out-of-fold predictions (10 km blocked CV, B028 `full_20261028a`), no retraining. Strata as T133d. Macro AP over species with >= 5 positives in the stratum; chance = their mean prevalence; delta = S2 TempCNN - SINR, paired location-group bootstrap 95% CI.

| Variable | Stratum | Species | Pixels | n sp. | Chance | S2 TempCNN | PS TempCNN | SINR | S2 - SINR [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| canopy_cover | 0 | all19 | 10,795 | 19 | 0.047 | 0.150 | 0.149 | 0.121 | +0.028 [+0.022, +0.035] |
| canopy_cover | 0 | top5 | 10,795 | 5 | 0.132 | 0.351 | 0.351 | 0.298 | +0.053 [+0.041, +0.066] |
| canopy_cover | (0,0.25) | all19 | 3,548 | 19 | 0.049 | 0.172 | 0.168 | 0.123 | +0.050 [+0.039, +0.062] |
| canopy_cover | (0,0.25) | top5 | 3,548 | 5 | 0.146 | 0.412 | 0.399 | 0.307 | +0.105 [+0.085, +0.124] |
| canopy_cover | [0.25,0.5) | all19 | 1,762 | 19 | 0.049 | 0.205 | 0.198 | 0.137 | +0.067 [+0.050, +0.090] |
| canopy_cover | [0.25,0.5) | top5 | 1,762 | 5 | 0.144 | 0.435 | 0.415 | 0.315 | +0.120 [+0.088, +0.150] |
| canopy_cover | >=0.5 | all19 | 1,566 | 19 | 0.049 | 0.202 | 0.201 | 0.139 | +0.063 [+0.045, +0.089] |
| canopy_cover | >=0.5 | top5 | 1,566 | 5 | 0.143 | 0.427 | 0.439 | 0.324 | +0.102 [+0.072, +0.133] |
| trees_in_pixel | 1 | all19 | 16,915 | 19 | 0.048 | 0.160 | 0.159 | 0.122 | +0.037 [+0.033, +0.044] |
| trees_in_pixel | 1 | top5 | 16,915 | 5 | 0.138 | 0.378 | 0.374 | 0.302 | +0.076 [+0.066, +0.087] |
| trees_in_pixel | 2+ | all19 | 756 | 18 | 0.049 | 0.195 | 0.204 | 0.142 | +0.053 [+0.028, +0.090] |
| trees_in_pixel | 2+ | top5 | 756 | 5 | 0.125 | 0.384 | 0.379 | 0.305 | +0.078 [+0.028, +0.124] |

![T138 figure](t138_prelim_s42.png)

Per-species APs: `t138_prelim_s42_per_species.csv`.

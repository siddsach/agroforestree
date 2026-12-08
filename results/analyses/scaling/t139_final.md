# T139 scaling-fit predictability (final; shot seeds [42, 43, 44])

Fit AP = a + b log(training positives) per species on the few-shot points only; predict at the full training-positive count (mean inner-train positives over the 5 folds); observed = all-data out-of-fold AP. Excluded (full count <= 100): Aegle marmelos, Samanea saman, Ziziphus jujuba.

| Modality | Species set | n | MAE | Mean error (pred - obs) | Macro predicted | Macro observed | Pearson r |
|---|---|---|---|---|---|---|---|
| GSV LoRA | eligible | 16 | 0.187 | -0.182 | 0.331 | 0.513 | 0.908 |
| GSV LoRA | top5 | 5 | 0.160 | -0.144 | 0.610 | 0.754 | 0.998 |
| S2 TempCNN | eligible | 16 | 0.022 | -0.020 | 0.178 | 0.198 | 0.991 |
| S2 TempCNN | top5 | 5 | 0.030 | -0.023 | 0.367 | 0.390 | 0.964 |
| PS TempCNN | eligible | 16 | 0.024 | -0.024 | 0.172 | 0.197 | 0.992 |
| PS TempCNN | top5 | 5 | 0.021 | -0.021 | 0.367 | 0.388 | 0.984 |
| SINR | eligible | 16 | 0.021 | +0.015 | 0.161 | 0.145 | 0.991 |
| SINR | top5 | 5 | 0.040 | +0.030 | 0.339 | 0.308 | 0.983 |

![T139 figure](t139_final.png)

Per species: `t139_final_per_species.csv`.

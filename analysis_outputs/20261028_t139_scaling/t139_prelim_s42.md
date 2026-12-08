# T139 scaling-fit predictability (prelim_s42; shot seeds [42])

Fit AP = a + b log(training positives) per species on the few-shot points only; predict at the full training-positive count (mean inner-train positives over the 5 folds); observed = all-data out-of-fold AP. Excluded (full count <= 100): Aegle marmelos, Samanea saman, Ziziphus jujuba.

| Modality | Species set | n | MAE | Mean error (pred - obs) | Macro predicted | Macro observed | Pearson r |
|---|---|---|---|---|---|---|---|
| GSV LoRA | eligible | 16 | 0.175 | -0.172 | 0.329 | 0.501 | 0.916 |
| GSV LoRA | top5 | 5 | 0.149 | -0.138 | 0.606 | 0.743 | 0.999 |
| S2 TempCNN | eligible | 16 | 0.019 | +0.002 | 0.188 | 0.186 | 0.984 |
| S2 TempCNN | top5 | 5 | 0.031 | +0.004 | 0.380 | 0.376 | 0.951 |
| PS TempCNN | eligible | 16 | 0.020 | -0.017 | 0.169 | 0.186 | 0.993 |
| PS TempCNN | top5 | 5 | 0.019 | -0.012 | 0.360 | 0.373 | 0.981 |
| SINR | eligible | 16 | 0.025 | +0.022 | 0.164 | 0.142 | 0.988 |
| SINR | top5 | 5 | 0.036 | +0.031 | 0.332 | 0.301 | 0.980 |

![T139 figure](t139_prelim_s42.png)

Per species: `t139_prelim_s42_per_species.csv`.

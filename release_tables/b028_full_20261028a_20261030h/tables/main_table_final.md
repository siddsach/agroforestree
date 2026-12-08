# Paper multimodality table - seeds 42/43/44

Attempt `full_20261028a`, view `final`, 17,671 pixels, 19 species, 10 km blocked spatial CV (5 folds, inner-validation selection only, test folds scored once). Pooled out-of-fold macro AP.

| Section | Row | Macro AP (all) | Karnataka | Rajasthan | Fold mean |
|---|---|---|---|---|---|
| single source | S2 TempCNN | 0.170 | 0.116 | 0.151 | 0.179 |
| single source | S1 TempCNN | 0.107 | 0.079 | 0.095 | 0.117 |
| single source | PlanetScope TempCNN | 0.169 | 0.111 | 0.158 | 0.172 |
| single source | AlphaEarth (XGBoost) | 0.142 | 0.109 | 0.122 | 0.150 |
| single source | Presto (XGBoost) | 0.131 | 0.090 | 0.126 | 0.141 |
| single source | Tessera (XGBoost) | 0.130 | 0.100 | 0.109 | 0.138 |
| single source | GSV BioCLIP+LoRA | 0.453 | 0.317 | 0.486 | 0.469 |
| single source | SkySat BioCLIP+LoRA | 0.086 | 0.059 | 0.095 | 0.093 |
| single source | Location: SINR (target-only) | 0.125 | 0.103 | 0.101 | 0.139 |
| single source | Location: coordinates net | 0.119 | 0.086 | 0.099 | 0.131 |
| intermediate fusion | Intermediate fusion: satellite S1+S2+PS (config 1) | 0.171 | 0.118 | 0.154 | 0.178 |
| intermediate fusion | Intermediate fusion: satellite + location (config 2) | 0.171 | 0.117 | 0.154 | 0.177 |
| intermediate fusion | Intermediate fusion: full system (config 3) | 0.357 | 0.226 | 0.352 | 0.370 |
| reference: simple late fusion | Late fusion (T124 grid): S2+PS | 0.185 | 0.125 | 0.167 | 0.192 |
| reference: simple late fusion | Late fusion (T124 grid): S2+SINR | 0.173 | 0.122 | 0.151 | 0.183 |
| reference: multiplicative geo prior | GSV x SINR | 0.444 | 0.322 | 0.435 | 0.457 |
| reference: multiplicative geo prior | S2 TempCNN x SINR | 0.169 | 0.121 | 0.146 | 0.182 |
| reference: simple late fusion | Late fusion (T124 grid): S2+S1+PS | 0.182 | 0.122 | 0.165 | 0.190 |
| reference: simple late fusion | Late fusion (T124 grid): S2+S1+PS+SINR | 0.182 | 0.123 | 0.165 | 0.192 |
| reference: simple late fusion | Late fusion (T124 grid): S2+S1+PS+AE+Presto+Tessera+GSV+SkySat+SINR | 0.467 | 0.321 | 0.477 | 0.490 |
| chance | Chance (constant score = prevalence) | 0.048 | 0.052 | 0.068 |  |

Paired location-group bootstrap (1,000 replicates; 95% CI):

| Comparison | Region | AP a | AP b | Delta | 95% CI |
|---|---|---|---|---|---|
| config 1 - location (SINR) | all | 0.171 | 0.125 | +0.0454 | [+0.0403, +0.0519] |
| config 1 - location (SINR) | Karnataka | 0.118 | 0.103 | +0.0147 | [+0.0085, +0.0217] |
| config 1 - location (SINR) | Rajasthan | 0.154 | 0.101 | +0.0531 | [+0.0484, +0.0601] |
| config 1 - best single source by inner-val (s2_tcnn) | all | 0.171 | 0.170 | +0.0013 | [-0.0039, +0.0057] |
| config 1 - best single source by inner-val (s2_tcnn) | Karnataka | 0.118 | 0.116 | +0.0018 | [-0.0042, +0.0077] |
| config 1 - best single source by inner-val (s2_tcnn) | Rajasthan | 0.154 | 0.151 | +0.0033 | [-0.0015, +0.0088] |
| config 1 - simple late fusion of the same sources (T124 grid) | all | 0.171 | 0.182 | -0.0108 | [-0.0165, -0.0063] |
| config 1 - simple late fusion of the same sources (T124 grid) | Karnataka | 0.118 | 0.122 | -0.0041 | [-0.0098, +0.0019] |
| config 1 - simple late fusion of the same sources (T124 grid) | Rajasthan | 0.154 | 0.165 | -0.0108 | [-0.0158, -0.0057] |
| config 2 - location (SINR) | all | 0.171 | 0.125 | +0.0456 | [+0.0402, +0.0527] |
| config 2 - location (SINR) | Karnataka | 0.117 | 0.103 | +0.0143 | [+0.0073, +0.0212] |
| config 2 - location (SINR) | Rajasthan | 0.154 | 0.101 | +0.0531 | [+0.0482, +0.0601] |
| config 2 - best single source by inner-val (s2_tcnn) | all | 0.171 | 0.170 | +0.0015 | [-0.0040, +0.0065] |
| config 2 - best single source by inner-val (s2_tcnn) | Karnataka | 0.117 | 0.116 | +0.0014 | [-0.0053, +0.0070] |
| config 2 - best single source by inner-val (s2_tcnn) | Rajasthan | 0.154 | 0.151 | +0.0033 | [-0.0018, +0.0086] |
| config 2 - simple late fusion of the same sources (T124 grid) | all | 0.171 | 0.182 | -0.0115 | [-0.0164, -0.0073] |
| config 2 - simple late fusion of the same sources (T124 grid) | Karnataka | 0.117 | 0.123 | -0.0058 | [-0.0109, -0.0008] |
| config 2 - simple late fusion of the same sources (T124 grid) | Rajasthan | 0.154 | 0.165 | -0.0117 | [-0.0167, -0.0069] |
| config 3 - location (SINR) | all | 0.357 | 0.125 | +0.2317 | [+0.2238, +0.2411] |
| config 3 - location (SINR) | Karnataka | 0.226 | 0.103 | +0.1235 | [+0.1144, +0.1342] |
| config 3 - location (SINR) | Rajasthan | 0.352 | 0.101 | +0.2517 | [+0.2435, +0.2639] |
| config 3 - best single source by inner-val (gsv_lora) | all | 0.357 | 0.453 | -0.0961 | [-0.1096, -0.0836] |
| config 3 - best single source by inner-val (gsv_lora) | Karnataka | 0.226 | 0.317 | -0.0902 | [-0.1113, -0.0741] |
| config 3 - best single source by inner-val (gsv_lora) | Rajasthan | 0.352 | 0.486 | -0.1340 | [-0.1511, -0.1182] |
| config 3 - simple late fusion of the same sources (T124 grid) | all | 0.357 | 0.467 | -0.1097 | [-0.1214, -0.0986] |
| config 3 - simple late fusion of the same sources (T124 grid) | Karnataka | 0.226 | 0.321 | -0.0944 | [-0.1121, -0.0799] |
| config 3 - simple late fusion of the same sources (T124 grid) | Rajasthan | 0.352 | 0.477 | -0.1249 | [-0.1411, -0.1111] |
| satellite + location (config 2) - satellite (config 1) | all | 0.171 | 0.171 | +0.0002 | [-0.0045, +0.0049] |
| satellite + location (config 2) - satellite (config 1) | Karnataka | 0.117 | 0.118 | -0.0004 | [-0.0059, +0.0050] |
| satellite + location (config 2) - satellite (config 1) | Rajasthan | 0.154 | 0.154 | -0.0000 | [-0.0033, +0.0029] |
| satellite + location (config 2) - location (coordinates net) | all | 0.171 | 0.119 | +0.0518 | [+0.0459, +0.0600] |
| satellite + location (config 2) - location (coordinates net) | Karnataka | 0.117 | 0.086 | +0.0312 | [+0.0239, +0.0394] |
| satellite + location (config 2) - location (coordinates net) | Rajasthan | 0.154 | 0.099 | +0.0549 | [+0.0504, +0.0617] |
| satellite fusion (config 1) - S2 TempCNN | all | 0.171 | 0.170 | +0.0013 | [-0.0039, +0.0057] |
| satellite fusion (config 1) - S2 TempCNN | Karnataka | 0.118 | 0.116 | +0.0018 | [-0.0042, +0.0077] |
| satellite fusion (config 1) - S2 TempCNN | Rajasthan | 0.154 | 0.151 | +0.0033 | [-0.0015, +0.0088] |
| full system (config 3) - GSV x SINR (geo prior) | all | 0.357 | 0.444 | -0.0870 | [-0.0992, -0.0758] |
| full system (config 3) - GSV x SINR (geo prior) | Karnataka | 0.226 | 0.322 | -0.0952 | [-0.1153, -0.0788] |
| full system (config 3) - GSV x SINR (geo prior) | Rajasthan | 0.352 | 0.435 | -0.0826 | [-0.0984, -0.0709] |

# Few-shot table (shot seeds 42/43/44; model seed 42)

Pooled out-of-fold macro AP, 10 km blocked CV, k positives per species from each fold's inner train (P2 protocol). Mean over shot seeds (SD in brackets when > 1 seed).

| System | k = 1 | k = 10 | k = 100 |
|---|---|---|---|
| GSV BioCLIP+LoRA | 0.126 (0.001) | 0.119 (0.005) | 0.267 (0.001) |
| S2 TempCNN | 0.057 (0.004) | 0.096 (0.004) | 0.126 (0.005) |
| PlanetScope TempCNN | 0.056 (0.003) | 0.076 (0.016) | 0.127 (0.003) |
| Location: SINR | 0.072 (0.006) | 0.098 (0.002) | 0.119 (0.001) |
| Late fusion S2 + SINR (scalar grid) | 0.072 (0.007) | 0.105 (0.003) | 0.135 (0.006) |
| Intermediate fusion: satellite S1+S2+PS (config 1) | 0.053 (0.001) | 0.096 (0.001) | 0.120 (0.004) |
| Intermediate fusion: satellite + location (config 2) | 0.060 (0.005) | 0.064 (0.002) | 0.122 (0.001) |

All systems (incl. those not in the curves):

| system | k | mean_all | sd_all | n | Karnataka | Rajasthan |
|---|---|---|---|---|---|---|
| ae_xgb | 1 | 0.0559 | 0.0016 | 3 | 0.0564 | 0.0718 |
| ae_xgb | 10 | 0.0840 | 0.0091 | 3 | 0.0754 | 0.0814 |
| ae_xgb | 100 | 0.1145 | 0.0045 | 3 | 0.0892 | 0.1001 |
| gsv_lora | 1 | 0.1265 | 0.0015 | 3 | 0.1240 | 0.1440 |
| gsv_lora | 10 | 0.1190 | 0.0052 | 3 | 0.1152 | 0.1343 |
| gsv_lora | 100 | 0.2668 | 0.0013 | 3 | 0.2215 | 0.2872 |
| lsinr | 1 | 0.0723 | 0.0063 | 3 | 0.0622 | 0.0773 |
| lsinr | 10 | 0.0985 | 0.0017 | 3 | 0.0697 | 0.0866 |
| lsinr | 100 | 0.1194 | 0.0011 | 3 | 0.0923 | 0.0959 |
| mf1 | 1 | 0.0531 | 0.0009 | 3 | 0.0564 | 0.0721 |
| mf1 | 10 | 0.0957 | 0.0009 | 3 | 0.0692 | 0.0873 |
| mf1 | 100 | 0.1196 | 0.0044 | 3 | 0.0813 | 0.1063 |
| mf2 | 1 | 0.0595 | 0.0049 | 3 | 0.0564 | 0.0696 |
| mf2 | 10 | 0.0642 | 0.0015 | 3 | 0.0620 | 0.0724 |
| mf2 | 100 | 0.1220 | 0.0015 | 3 | 0.0838 | 0.1062 |
| presto_xgb | 1 | 0.0598 | 0.0030 | 3 | 0.0561 | 0.0732 |
| presto_xgb | 10 | 0.0739 | 0.0043 | 3 | 0.0613 | 0.0836 |
| presto_xgb | 100 | 0.1020 | 0.0003 | 3 | 0.0685 | 0.1020 |
| ps_tcnn | 1 | 0.0561 | 0.0026 | 3 | 0.0555 | 0.0717 |
| ps_tcnn | 10 | 0.0756 | 0.0156 | 3 | 0.0633 | 0.0823 |
| ps_tcnn | 100 | 0.1270 | 0.0027 | 3 | 0.0840 | 0.1171 |
| s1_tcnn | 1 | 0.0534 | 0.0002 | 3 | 0.0529 | 0.0718 |
| s1_tcnn | 10 | 0.0637 | 0.0062 | 3 | 0.0542 | 0.0753 |
| s1_tcnn | 100 | 0.0912 | 0.0013 | 3 | 0.0688 | 0.0839 |
| s2_tcnn | 1 | 0.0569 | 0.0044 | 3 | 0.0568 | 0.0716 |
| s2_tcnn | 10 | 0.0957 | 0.0035 | 3 | 0.0774 | 0.0869 |
| s2_tcnn | 100 | 0.1255 | 0.0046 | 3 | 0.0861 | 0.1116 |
| s2_tcnn+lsinr | 1 | 0.0715 | 0.0074 | 3 | 0.0610 | 0.0780 |
| s2_tcnn+lsinr | 10 | 0.1054 | 0.0033 | 3 | 0.0749 | 0.0917 |
| s2_tcnn+lsinr | 100 | 0.1348 | 0.0065 | 3 | 0.0971 | 0.1126 |
| skysat_lora | 1 | 0.0506 | 0.0001 | 3 | 0.0541 | 0.0703 |
| skysat_lora | 10 | 0.0505 | 0.0001 | 3 | 0.0540 | 0.0704 |
| skysat_lora | 100 | 0.0663 | 0.0006 | 3 | 0.0570 | 0.0725 |
| tessera_xgb | 1 | 0.0538 | 0.0017 | 3 | 0.0559 | 0.0692 |
| tessera_xgb | 10 | 0.0751 | 0.0059 | 3 | 0.0665 | 0.0786 |
| tessera_xgb | 100 | 0.1043 | 0.0042 | 3 | 0.0844 | 0.0910 |

Notes (2026-10-29): FINAL, shot seeds 42/43/44 (model seed 42). Single-system rows = `final` view eval_fewshot_10km (independent check PASS); fusion rows = `midfusion/fewshot/k*/shot*/`. Table job 50023536. The config-2 dip at k = 10 (0.064, SD 0.002) repeats across all three shot seeds; not investigated or tuned.

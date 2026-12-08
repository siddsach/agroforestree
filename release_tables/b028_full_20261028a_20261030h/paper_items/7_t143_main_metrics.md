# T143 complete metrics (FINAL view, 3 model seeds, 10 km blocked CV, out-of-fold)

Macro AP = mean per-species AP (AUPRC). Top-1 accuracy: a pixel is correct if the argmax over the 19 species is one of its labelled species; over all labelled pixels and over pixels with a top-5 species; chance = always predict the most common species (Azadirachta indica). Late fusion rebuilt from stored T124 inner-validation weights (AP equals stored values to 1e-9).

| Input | Model | AP all 19 | AP top 5 | AUROC all 19 | AUROC top 5 | Top-1 acc (all) | Top-1 acc (top-5 px) | AP Karnataka | AP Rajasthan |
|---|---|---|---|---|---|---|---|---|---|
| Street view (GSV) | BioCLIP-2 ViT-L/14 + LoRA | 0.453 | 0.754 | 0.926 | 0.934 | 0.662 | 0.758 | 0.317 | 0.486 |
| Street view (GSV) | CLIP ViT-L/14 + LoRA | 0.346 | 0.709 | 0.898 | 0.924 | 0.623 | 0.750 | 0.228 | 0.390 |
| Street view (GSV) | ViT-B/16 (ImageNet) + LoRA | 0.283 | 0.545 | 0.863 | 0.859 | 0.525 | 0.650 | 0.197 | 0.303 |
| Street view (GSV) | ResNet-50 (ImageNet) | 0.325 | 0.666 | 0.888 | 0.907 | 0.593 | 0.715 | 0.223 | 0.353 |
| SkySat (VHR RGB) | BioCLIP-2 ViT-L/14 + LoRA | 0.086 | 0.244 | 0.647 | 0.689 | 0.332 | 0.441 | 0.059 | 0.095 |
| Sentinel-2 | TempCNN | 0.170 | 0.390 | 0.794 | 0.820 | 0.425 | 0.535 | 0.116 | 0.151 |
| Sentinel-2 | TempCNN, trained on GSV-model labels | 0.139 | 0.366 | 0.699 | 0.800 | 0.397 | 0.523 | 0.088 | 0.142 |
| Sentinel-2 | TempCNN, trained on zero-shot BioCLIP-2 labels | 0.106 | 0.305 | 0.667 | 0.743 | 0.217 | 0.276 | 0.076 | 0.111 |
| Sentinel-2 | MLP | 0.144 | 0.354 | 0.769 | 0.807 | 0.253 | 0.260 | 0.098 | 0.135 |
| Sentinel-2 | XGBoost | 0.131 | 0.338 | 0.715 | 0.786 | 0.326 | 0.391 | 0.090 | 0.121 |
| Sentinel-1 | TempCNN | 0.107 | 0.268 | 0.744 | 0.746 | 0.350 | 0.449 | 0.079 | 0.095 |
| Sentinel-1 | MLP | 0.105 | 0.264 | 0.731 | 0.742 | 0.121 | 0.102 | 0.078 | 0.094 |
| Sentinel-1 | XGBoost | 0.098 | 0.249 | 0.675 | 0.721 | 0.245 | 0.283 | 0.075 | 0.089 |
| PlanetScope | TempCNN | 0.169 | 0.388 | 0.798 | 0.821 | 0.419 | 0.531 | 0.111 | 0.158 |
| PlanetScope | MLP | 0.136 | 0.346 | 0.764 | 0.804 | 0.237 | 0.254 | 0.092 | 0.125 |
| PlanetScope | XGBoost | 0.129 | 0.337 | 0.714 | 0.784 | 0.334 | 0.400 | 0.087 | 0.121 |
| S1+S2 | TempCNN | 0.170 | 0.390 | 0.797 | 0.821 | 0.428 | 0.540 | 0.115 | 0.153 |
| S1+S2 | MLP | 0.147 | 0.358 | 0.774 | 0.806 | 0.253 | 0.260 | 0.098 | 0.140 |
| S1+S2 | XGBoost | 0.129 | 0.337 | 0.726 | 0.788 | 0.328 | 0.389 | 0.088 | 0.121 |
| S1+S2+PS | TempCNN | 0.173 | 0.394 | 0.802 | 0.824 | 0.433 | 0.546 | 0.118 | 0.154 |
| S1+S2+PS | MLP | 0.146 | 0.364 | 0.771 | 0.809 | 0.271 | 0.287 | 0.095 | 0.139 |
| S1+S2+PS | XGBoost | 0.137 | 0.353 | 0.715 | 0.797 | 0.343 | 0.412 | 0.096 | 0.125 |
| Geospatial embeddings | AlphaEarth, XGBoost | 0.142 | 0.362 | 0.753 | 0.806 | 0.345 | 0.409 | 0.109 | 0.122 |
| Geospatial embeddings | AlphaEarth, MLP | 0.152 | 0.375 | 0.800 | 0.820 | 0.223 | 0.214 | 0.120 | 0.128 |
| Geospatial embeddings | Presto, XGBoost | 0.131 | 0.338 | 0.739 | 0.793 | 0.324 | 0.375 | 0.090 | 0.126 |
| Geospatial embeddings | Presto, MLP | 0.139 | 0.365 | 0.788 | 0.815 | 0.208 | 0.201 | 0.093 | 0.135 |
| Geospatial embeddings | Tessera, XGBoost | 0.130 | 0.322 | 0.739 | 0.777 | 0.317 | 0.372 | 0.100 | 0.109 |
| Geospatial embeddings | Tessera, MLP | 0.151 | 0.352 | 0.781 | 0.799 | 0.195 | 0.180 | 0.117 | 0.122 |
| Location | SINR | 0.125 | 0.308 | 0.768 | 0.784 | 0.368 | 0.471 | 0.103 | 0.101 |
| Location | Coordinate network | 0.119 | 0.308 | 0.752 | 0.780 | 0.349 | 0.456 | 0.086 | 0.099 |
| Location + other sources (late fusion) | S2 TempCNN + SINR | 0.173 | 0.395 | 0.801 | 0.824 | 0.430 | 0.545 | 0.122 | 0.151 |
| Location + other sources (late fusion) | S2 + S1 + PS TempCNN + SINR | 0.182 | 0.407 | 0.810 | 0.831 | 0.442 | 0.564 | 0.123 | 0.165 |
| Location + other sources (late fusion) | All sources + SINR | 0.467 | 0.760 | 0.933 | 0.940 | 0.666 | 0.778 | 0.321 | 0.477 |
| Chance | Chance | 0.048 | 0.137 | 0.500 | 0.500 | 0.285 | 0.380 | 0.052 | 0.068 |

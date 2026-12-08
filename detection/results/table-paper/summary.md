# Detection on the published 2026-05-05 release (clean reproduction): paper table

Test: 2,698 chips (May `india_random_80_20` = release non-distshift id_test). Mean ± sample SD over seeds [0, 1, 2]. AP/P/R in %. Threshold chosen on validation (max F1); fixed 0.3 in the secondary table. State-balanced = May's state_macro_n_ge_10 (17 states). AP50 is COCO AP at IoU 0.5, maxDets 100 (as May).
‡ Plain-DETR + DINOv3 ViT-S (300 q): omitted (DINOv3 ViT-S/16 LVD-1689M pretrained weights unavailable: lost in the scratch purge, gated on Hugging Face).
Size tertiles (GT diameter = sqrt(mask area) × 0.5 m): small < 6.19 m ≤ medium < 9.57 m ≤ large.

### Paper table: state-balanced (threshold chosen on validation)

| Model | AP50 | Precision | Recall | Count R² | Count MAE | Count bias | Crown RMSE (m) | Geo RMSE (m) |
|---|---|---|---|---|---|---|---|---|
| Faster R-CNN | 62.6 ± 0.2 | 66.2 ± 2.5 | 58.6 ± 2.2 | 0.769 ± 0.013 | 6.197 ± 0.233 | -2.723 ± 1.403 | 2.236 ± 0.038 | 1.567 ± 0.013 |
| Mask R-CNN | 63.9 ± 1.1 | 66.1 ± 2.2 | 60.9 ± 1.8 | 0.781 ± 0.008 | 6.020 ± 0.325 | -1.927 ± 1.212 | 2.288 ± 0.033 | 1.572 ± 0.027 |
| Grounding DINO | 67.8 ± 1.0 | 63.8 ± 5.9 | 66.5 ± 6.1 | 0.758 ± 0.067 | 6.662 ± 0.241 | 1.263 ± 4.283 | 2.076 ± 0.133 | 1.482 ± 0.103 |
| Plain-DETR (ResNet-50, 300 q) | 60.4 ± 1.0 | 65.1 ± 4.0 | 58.6 ± 2.2 | 0.775 ± 0.016 | 5.946 ± 0.110 | -2.254 ± 2.014 | 2.123 ± 0.069 | 1.469 ± 0.070 |
| Plain-DETR + DINOv3 ViT-S (300 q) ‡ | omitted | omitted | omitted | omitted | omitted | omitted | omitted | omitted |

### Pooled (all 2,698 chips)

| Model | AP50 | Precision | Recall | Count R² | Count MAE | Count bias | Crown RMSE (m) | Geo RMSE (m) |
|---|---|---|---|---|---|---|---|---|
| Faster R-CNN | 63.7 ± 0.6 | 63.4 ± 1.7 | 63.8 ± 1.6 | 0.706 ± 0.024 | 7.696 ± 0.294 | 0.197 ± 1.253 | 1.878 ± 0.040 | 1.298 ± 0.015 |
| Mask R-CNN | 63.9 ± 0.4 | 62.4 ± 0.8 | 64.9 ± 0.8 | 0.703 ± 0.018 | 7.835 ± 0.259 | 1.034 ± 0.616 | 1.922 ± 0.025 | 1.314 ± 0.008 |
| Grounding DINO | 67.1 ± 1.3 | 62.3 ± 5.6 | 67.8 ± 5.7 | 0.718 ± 0.062 | 8.303 ± 0.811 | 2.515 ± 4.573 | 1.774 ± 0.119 | 1.258 ± 0.086 |
| Plain-DETR (ResNet-50, 300 q) | 60.9 ± 0.3 | 63.3 ± 3.3 | 62.7 ± 2.1 | 0.727 ± 0.016 | 7.095 ± 0.148 | -0.173 ± 2.219 | 1.907 ± 0.076 | 1.299 ± 0.062 |
| Plain-DETR + DINOv3 ViT-S (300 q) ‡ | omitted | omitted | omitted | omitted | omitted | omitted | omitted | omitted |

### Secondary: fixed threshold 0.3 (state-balanced)

| Model | AP50 | Precision | Recall | Count R² | Count MAE | Count bias | Crown RMSE (m) | Geo RMSE (m) |
|---|---|---|---|---|---|---|---|---|
| Faster R-CNN | 62.6 ± 0.2 | 55.4 ± 3.9 | 67.9 ± 3.0 | 0.794 ± 0.011 | 7.949 ± 1.919 | 5.214 ± 3.192 | 2.410 ± 0.043 | 1.691 ± 0.008 |
| Mask R-CNN | 63.9 ± 1.1 | 56.3 ± 3.2 | 69.1 ± 2.7 | 0.800 ± 0.014 | 7.815 ± 1.453 | 5.217 ± 2.616 | 2.387 ± 0.053 | 1.675 ± 0.050 |
| Grounding DINO | 67.8 ± 1.0 | 60.0 ± 0.6 | 69.7 ± 1.1 | 0.775 ± 0.038 | 6.971 ± 0.294 | 3.700 ± 0.460 | 2.148 ± 0.016 | 1.535 ± 0.012 |
| Plain-DETR (ResNet-50, 300 q) | 60.4 ± 1.0 | 59.8 ± 0.6 | 63.0 ± 1.7 | 0.796 ± 0.017 | 5.897 ± 0.205 | 1.159 ± 0.956 | 2.213 ± 0.052 | 1.544 ± 0.021 |
| Plain-DETR + DINOv3 ViT-S (300 q) ‡ | omitted | omitted | omitted | omitted | omitted | omitted | omitted | omitted |

### Secondary: excluding the 31 test chips pixel-identical to a train/val chip (state-balanced)

| Model | AP50 | Precision | Recall | Count R² | Count MAE | Count bias | Crown RMSE (m) | Geo RMSE (m) |
|---|---|---|---|---|---|---|---|---|
| Faster R-CNN | 62.4 ± 0.3 | 66.1 ± 2.5 | 58.5 ± 2.2 | 0.767 ± 0.013 | 6.209 ± 0.226 | -2.720 ± 1.414 | 2.242 ± 0.039 | 1.572 ± 0.013 |
| Mask R-CNN | 63.7 ± 1.1 | 66.0 ± 2.2 | 60.8 ± 1.8 | 0.781 ± 0.006 | 6.018 ± 0.319 | -1.906 ± 1.216 | 2.294 ± 0.033 | 1.577 ± 0.028 |
| Grounding DINO | 67.7 ± 1.0 | 63.7 ± 5.9 | 66.4 ± 6.2 | 0.757 ± 0.066 | 6.666 ± 0.262 | 1.270 ± 4.284 | 2.083 ± 0.132 | 1.489 ± 0.102 |
| Plain-DETR (ResNet-50, 300 q) | 60.4 ± 1.0 | 65.1 ± 4.0 | 58.6 ± 2.2 | 0.773 ± 0.016 | 5.952 ± 0.111 | -2.258 ± 2.024 | 2.127 ± 0.070 | 1.474 ± 0.070 |
| Plain-DETR + DINOv3 ViT-S (300 q) ‡ | omitted | omitted | omitted | omitted | omitted | omitted | omitted | omitted |

### COCO

| Model | AP @100 | AP75 @100 | AP @400 | AP75 @400 |
|---|---|---|---|---|
| Faster R-CNN | 38.3 ± 0.2 | 40.9 ± 0.5 | 38.9 ± 0.3 | 41.3 ± 0.6 |
| Mask R-CNN | 38.4 ± 0.5 | 41.4 ± 0.9 | 39.0 ± 0.6 | 41.8 ± 0.9 |
| Grounding DINO | 45.8 ± 1.1 | 50.0 ± 1.0 | 47.2 ± 1.1 | 51.5 ± 1.0 |
| Plain-DETR (ResNet-50, 300 q) | 30.7 ± 0.8 | 28.8 ± 1.8 | 30.7 ± 0.8 | 28.8 ± 1.8 |
| Plain-DETR + DINOv3 ViT-S (300 q) ‡ | omitted | omitted | omitted | omitted |

### By crown size (pooled)

| Model | small AP@100 | small AP50@100 | medium AP@100 | medium AP50@100 | large AP@100 | large AP50@100 | small recall | medium recall | large recall | small crown RMSE (m) | medium crown RMSE (m) | large crown RMSE (m) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Faster R-CNN | 38.5 ± 0.8 | 64.6 ± 1.1 | 44.9 ± 0.9 | 70.9 ± 1.5 | 32.4 ± 0.5 | 56.8 ± 0.1 | 64.7 ± 1.1 | 68.8 ± 2.8 | 58.1 ± 2.8 | 0.725 ± 0.024 | 1.222 ± 0.031 | 3.050 ± 0.074 |
| Mask R-CNN | 38.7 ± 0.6 | 64.6 ± 0.5 | 44.9 ± 0.8 | 70.7 ± 0.5 | 32.8 ± 0.4 | 57.0 ± 0.5 | 64.6 ± 1.6 | 70.2 ± 1.2 | 60.0 ± 0.8 | 0.710 ± 0.014 | 1.206 ± 0.006 | 3.125 ± 0.064 |
| Grounding DINO | 46.2 ± 1.1 | 68.8 ± 1.2 | 53.2 ± 0.7 | 73.9 ± 0.9 | 38.9 ± 0.8 | 59.4 ± 1.2 | 66.5 ± 7.2 | 73.7 ± 4.0 | 63.2 ± 5.9 | 0.701 ± 0.011 | 1.160 ± 0.042 | 2.837 ± 0.215 |
| Plain-DETR (ResNet-50, 300 q) | 28.2 ± 1.3 | 60.4 ± 0.7 | 36.3 ± 1.0 | 68.2 ± 0.2 | 27.9 ± 0.3 | 54.5 ± 0.3 | 61.7 ± 1.8 | 69.1 ± 2.1 | 57.3 ± 2.9 | 0.839 ± 0.014 | 1.305 ± 0.040 | 3.023 ± 0.105 |
| Plain-DETR + DINOv3 ViT-S (300 q) ‡ | omitted | omitted | omitted | omitted | omitted | omitted | omitted | omitted | omitted | omitted | omitted | omitted |

The May 2026 table selected checkpoints and thresholds on this same test split (the val alias) and is superseded by this table.
GPU training is not bit-reproducible; reruns should land within the reported ± SD.

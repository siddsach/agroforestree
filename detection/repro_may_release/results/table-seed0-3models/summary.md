# Seed-0 preliminary, 3 models (Faster R-CNN, Mask R-CNN, Grounding DINO): published 2026-05-05 release, clean reproduction

Test: 2,698 chips (May `india_random_80_20` = release non-distshift id_test). Mean ± sample SD over seeds [0]. AP/P/R in %. Threshold chosen on validation (max F1); fixed 0.3 in the secondary table. State-balanced = May's state_macro_n_ge_10 (17 states). AP50 is COCO AP at IoU 0.5, maxDets 100 (as May).
Size tertiles (GT diameter = sqrt(mask area) × 0.5 m): small < 6.19 m ≤ medium < 9.57 m ≤ large.

### Paper table: state-balanced (threshold chosen on validation)

| Model | AP50 | Precision | Recall | Count R² | Count MAE | Count bias | Crown RMSE (m) | Geo RMSE (m) |
|---|---|---|---|---|---|---|---|---|
| Faster R-CNN | 62.3 | 63.4 | 61.0 | 0.780 | 5.937 | -1.160 | 2.220 | 1.558 |
| Mask R-CNN | 64.2 | 68.2 | 58.8 | 0.789 | 6.368 | -3.285 | 2.268 | 1.564 |
| Grounding DINO | 67.7 | 60.4 | 69.2 | 0.778 | 6.804 | 3.264 | 2.137 | 1.546 |
| Plain-DETR (ResNet-50, 300 q) | pending | pending | pending | pending | pending | pending | pending | pending |
| Plain-DETR + DINOv3 ViT-S (300 q) | pending | pending | pending | pending | pending | pending | pending | pending |

### Pooled (all 2,698 chips)

| Model | AP50 | Precision | Recall | Count R² | Count MAE | Count bias | Crown RMSE (m) | Geo RMSE (m) |
|---|---|---|---|---|---|---|---|---|
| Faster R-CNN | 64.1 | 61.9 | 65.6 | 0.722 | 7.529 | 1.549 | 1.896 | 1.315 |
| Mask R-CNN | 64.1 | 63.3 | 64.1 | 0.695 | 7.813 | 0.323 | 1.943 | 1.321 |
| Grounding DINO | 66.9 | 58.6 | 70.4 | 0.714 | 9.114 | 5.141 | 1.838 | 1.311 |
| Plain-DETR (ResNet-50, 300 q) | pending | pending | pending | pending | pending | pending | pending | pending |
| Plain-DETR + DINOv3 ViT-S (300 q) | pending | pending | pending | pending | pending | pending | pending | pending |

### Secondary: fixed threshold 0.3 (state-balanced)

| Model | AP50 | Precision | Recall | Count R² | Count MAE | Count bias | Crown RMSE (m) | Geo RMSE (m) |
|---|---|---|---|---|---|---|---|---|
| Faster R-CNN | 62.3 | 50.9 | 71.3 | 0.789 | 10.158 | 8.895 | 2.442 | 1.696 |
| Mask R-CNN | 64.2 | 59.6 | 67.0 | 0.801 | 6.704 | 2.775 | 2.370 | 1.664 |
| Grounding DINO | 67.7 | 60.4 | 69.2 | 0.778 | 6.804 | 3.264 | 2.137 | 1.546 |
| Plain-DETR (ResNet-50, 300 q) | pending | pending | pending | pending | pending | pending | pending | pending |
| Plain-DETR + DINOv3 ViT-S (300 q) | pending | pending | pending | pending | pending | pending | pending | pending |

### Secondary: excluding the 31 test chips pixel-identical to a train/val chip (state-balanced)

| Model | AP50 | Precision | Recall | Count R² | Count MAE | Count bias | Crown RMSE (m) | Geo RMSE (m) |
|---|---|---|---|---|---|---|---|---|
| Faster R-CNN | 62.2 | 63.2 | 60.9 | 0.777 | 5.958 | -1.145 | 2.225 | 1.561 |
| Mask R-CNN | 64.1 | 68.1 | 58.7 | 0.787 | 6.362 | -3.274 | 2.275 | 1.570 |
| Grounding DINO | 67.6 | 60.4 | 69.1 | 0.777 | 6.820 | 3.272 | 2.144 | 1.552 |
| Plain-DETR (ResNet-50, 300 q) | pending | pending | pending | pending | pending | pending | pending | pending |
| Plain-DETR + DINOv3 ViT-S (300 q) | pending | pending | pending | pending | pending | pending | pending | pending |

### COCO

| Model | AP @100 | AP75 @100 | AP @400 | AP75 @400 |
|---|---|---|---|---|
| Faster R-CNN | 38.2 | 40.4 | 38.9 | 40.8 |
| Mask R-CNN | 38.8 | 42.2 | 39.4 | 42.5 |
| Grounding DINO | 45.8 | 50.2 | 47.3 | 51.7 |
| Plain-DETR (ResNet-50, 300 q) | pending | pending | pending | pending |
| Plain-DETR + DINOv3 ViT-S (300 q) | pending | pending | pending | pending |

### By crown size (pooled)

| Model | small AP@100 | small AP50@100 | medium AP@100 | medium AP50@100 | large AP@100 | large AP50@100 | small recall | medium recall | large recall | small crown RMSE (m) | medium crown RMSE (m) | large crown RMSE (m) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Faster R-CNN | 38.0 | 65.5 | 45.8 | 72.4 | 32.7 | 56.9 | 63.5 | 72.1 | 61.3 | 0.753 | 1.255 | 3.019 |
| Mask R-CNN | 38.8 | 64.0 | 45.1 | 70.7 | 33.1 | 57.6 | 63.4 | 69.0 | 60.1 | 0.707 | 1.203 | 3.150 |
| Grounding DINO | 46.0 | 68.8 | 53.3 | 73.6 | 38.9 | 59.2 | 69.5 | 75.7 | 66.2 | 0.708 | 1.180 | 2.948 |
| Plain-DETR (ResNet-50, 300 q) | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending |
| Plain-DETR + DINOv3 ViT-S (300 q) | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending | pending |

The May 2026 table selected checkpoints and thresholds on this same test split (the val alias) and is superseded by this table.
GPU training is not bit-reproducible; reruns should land within the reported ± SD.

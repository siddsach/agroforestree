# Detection Evaluation Metrics (2026-05-11)

This bundle contains compact evaluation metrics for the corrected detection runs. It intentionally excludes raw prediction tensors and large COCO prediction JSON files; it keeps the metric artifacts needed for tables, stratified analysis, and per-image count diagnostics.

## Recommended Paper Table

Use one table with two panels.

Panel A: overall detection performance, all final comparable models.

Source:

`paper_table_inputs/panel_a_overall_detection_metrics.csv`

Recommended columns:

`model`, `AP50`, `precision`, `recall`, `count_r2`, `crown_rmse_px`

Panel A is based on the final comparable deduplicated `india_random_80_20` eval split:

- 2,698 images
- score threshold 0.3
- per-image matching IoU 0.5 for precision/recall/count metrics
- COCO AP50 for the AP50 column

Panel B: zonewise robustness using count R2.

Source:

`paper_table_inputs/panel_b_zone_count_r2.csv`

Recommended columns:

`zone`, `n_images`, `Faster R-CNN`, `Mask R-CNN`, `GroundingDINO`, `Plain-DETR`, `Plain-DETR + DINOv3`

This keeps all models in the table while avoiding too many metrics. Use statewise results in the appendix, not the main table.

Appendix statewise table:

`paper_table_inputs/appendix_state_count_r2.csv`

## Metric Definitions

`AP50`: COCO AP at IoU 0.50 from the corrected eval summary.

`precision`, `recall`: thresholded detection precision/recall at score threshold 0.3, using IoU 0.5 matching.

`count_r2`: squared Pearson correlation between per-image annotated tree count `n_gt` and predicted tree count `n_pred`. This is not sklearn-style `1 - SSE/SST` calibration R2.

`count_mae`: mean absolute error between per-image `n_pred` and `n_gt`.

`crown_rmse_px`: crown diameter RMSE in pixels from matched detections. Zonewise crown RMSE is not included because the saved per-image outputs do not store object-level matched crown errors by region.

## Interpretation Context

The low aggregate count R2 is not just a high-density-image failure. The density breakdown shows that COASTAL and HILL are not the densest strata, while denser zones such as EASTERN_DRY perform better. The strongest pattern is zone-specific: COASTAL and HILL have visually ambiguous crowns and less consistent crown boundaries, whereas WESTERN_TRANSITION is much cleaner.

Suggested caption language:

Panel A reports aggregate detection metrics on the deduplicated India random 80/20 evaluation split. Panel B reports per-image tree count R2 stratified by agroclimatic zone using detections thresholded at 0.3. Count performance varies substantially by zone, with lower correlations in COASTAL and HILL regions despite these not being the densest strata, indicating that regional image and annotation characteristics contribute more than tree density alone.

## Bundle Layout

`paper_table_inputs/`

- `panel_a_overall_detection_metrics.csv`: main table Panel A.
- `panel_b_zone_count_r2.csv`: main table Panel B.
- `appendix_state_count_r2.csv`: appendix statewise count R2.
- `all_corrected_eval_runs_inventory.csv`: inventory of every corrected eval run/split included in this bundle.

`corrected_eval_v3_dedup_t03_best/`

Mirrors all corrected eval run directories, keeping only:

- `eval_summary.json`
- `eval_summary_table.png`
- `eval_*/tree_detection_metrics.json`
- `eval_*/per_image_results.json`
- `eval_*/raw_score_summary.json` where present

`analysis_outputs/detection_stratified_20260511_final_dedup_t03/`

State, region, agroclimatic-zone, biome, and country stratified metrics and pivots for the final 5 comparable models.

`analysis_outputs/detection_density_breakdown_20260511_final_dedup_t03/`

Density-bucket metrics by GT tree count per 400x400 chip.

`scripts/`

Scripts used or useful for regenerating pieces of the analysis.

## Important Caveats

Zonewise AP50 is not included here. Computing true zonewise AP50 requires rerunning COCO evaluation on each subset, not just aggregating per-image outputs.

Plain-DETR raw prediction boxes were not saved in the corrected eval outputs, so visualization overlays only used GT plus FRCNN, Mask R-CNN, and GroundingDINO boxes. Plain-DETR per-image counts and TP/FP/FN are included in the metric CSVs.

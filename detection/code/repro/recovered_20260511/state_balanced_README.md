# Detection State-Balanced Metrics

Generated: 2026-05-11

This bundle reports India-level tree detection performance as a state-balanced macro-average.
For each model, metrics are computed separately within each state, then averaged across states
so that every state receives equal weight.

## Recommended Headline Row

Use `aggregation == state_macro_n_ge_10` from:

`state_balanced_metrics/state_balanced_overall_metrics.csv`

This averages over the 17 states with at least 10 validation images. Kerala has 5 validation
images and is included only in `state_macro_all`.

## Metrics

- `AP50`: COCO AP at IoU 0.50, computed from raw detections within each state.
- `precision`, `recall`: thresholded at score 0.30 and IoU 0.50.
- `count_r2`: Pearson R^2 between predicted and annotated tree counts per image.
- `count_mae`, `count_bias`: predicted count minus annotated count, summarized per state.
- `crown_rmse_px`: RMSE of matched predicted vs. annotated crown box width in pixels.
- `geo_rmse_px`: RMSE of matched crown center localization in pixels.

## Files

- `state_balanced_metrics/state_balanced_overall_metrics.csv`: state-balanced headline and all-state aggregates.
- `state_balanced_metrics/state_model_metrics.csv`: per-state metrics for each model.
- `state_balanced_metrics/state_inventory.csv`: validation image and tree counts by state.
- `state_balanced_metrics/per_image_counts_by_model.csv`: per-image true counts, predicted counts, count errors, and state/zone metadata for each model.
- `state_balanced_metrics/manifest.json`: inputs, model prediction paths, thresholds, and definitions.
- `scripts/detection_state_balanced_metrics.py`: script used to regenerate these metrics.

Raw prediction JSONs are not duplicated here; they are referenced in `manifest.json` and were
also part of the earlier geostrata-balanced evaluation.

## Suggested Paper Wording

We report India-level detection performance as a macro-average across states, giving each state
equal weight. This prevents the overall metric from being dominated by the most heavily sampled
states while retaining a consistent geographic unit across the full evaluation set. We report
agroclimatic-zone breakdowns separately for Karnataka and Rajasthan, where zone labels are
available, to diagnose within-state ecological variation.

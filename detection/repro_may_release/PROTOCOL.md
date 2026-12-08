# Detection benchmark on the published 2026-05-05 release: protocol

This protocol was fixed before any training. It replaces the May 2026 detection table, which selected checkpoints and
thresholds on the split it reported (the `india_random_80_20` validation split was an alias of `id_test`).

## 1. Data

- **Source:** Source Cooperative, `https://source.coop/planet/agroforestry-individual-tree-detection-india`
  (S3 endpoint `https://data.source.coop/planet/agroforestry-individual-tree-detection-india/`), release
  `individual-tree-detection-20260505`: 13,492 chips, 353,644 crowns, one category.
- **Pinning.** Source Cooperative has no version identifier, so the release is pinned by
  - `pinned/source_listing_20261118.json`: the full S3 listing (54,022 objects: key, size, ETag, LastModified);
  - `pinned/release_SHA256SUMS`: SHA256 of the 13,546 downloaded files (everything except the `cogs/` duplicates of
    `geotiffs/` and the per-chip `stac/items/` JSONs, which are covered by the listing).
  MD5 matches the ETag for 13,545 files; the multipart-uploaded annotation JSON is checked by size and SHA256.
  `reproduce.sh` refuses to run if the live listing or any SHA256 differs.
- **Split:** the release's non-distshift partition (`splits/non_distshift_train_val_test.csv`, the May 2026
  `india_random_80_20` split): train 10,794, test (`id_test`) 2,698. The release's other partition (`india_train`
  12,143 / `india_id_test` 1,349) is not used.
- **Validation:** carved from the 10,794 training chips by whole geographic groups. Groups are connected components
  of chips whose STAC bounding-box centres lie within 1,000 m of each other. Within each state, groups are ordered by
  `sha256("may-repro-val-20261118:" + group)` and added until validation holds at least 10% of the state's training
  chips, skipping any group that would take the state above 20%. Training and validation share no group. Test chips
  are never moved. Result: train 9,595, validation 1,199, test 2,698 (`protocol.json`).
- **Annotations.** Two corrections reproduce what the May 2026 models were trained and evaluated on:
  1. The published `instances_india_tree_detection_coco_clean.json` marks all 353,644 crowns `iscrowd=1`, which
     standard COCO loaders treat as ignore regions; they are set to `iscrowd=0`.
  2. Exact duplicates (same image and bounding box rounded to 3 decimals) are removed, keeping the first
     (1,715 copies release-wide), with the original deduplication script vendored unchanged.

  Boxes and masks are otherwise unchanged.

## 2. Code and runtimes

- **Code:** the May 2026 detection code (`github.com/siddsach/treeshift` at `0fc2763`), vendored in `code/`. The only
  additions (`code_0fc2763_repro_additions.patch`) are a `--seed` option for Detectron2 and Grounding DINO
  (Plain-DETR already has one). Raw-prediction dumping (top 400 per chip, no score floor), selection and scoring
  live in `code/repro/`, outside the original code.
- **Containers:** built from the original `detectron.def` and `tree-shift.def`, with two edits: the Python 3.9
  get-pip URL, and apt download retries (`Acquire::Retries "10"`), which change how packages are fetched, not which.
  `tree-shift.def` pins DINOv3 at `31703e4c`; Grounding DINO is cloned at upstream HEAD, so the built images are the
  reproducible artefact. Image SHA256 and package lists are in `MANIFEST_SHA256.csv` and `pinned/`.

## 3. Models and recipes (as in May 2026)

| Model | Recipe |
|---|---|
| Faster R-CNN R50-FPN, COCO-pretrained | 1 GPU, batch 8, LR 0.005 constant, 67,500 iterations (50 epochs), gradient clip 1.0, validation every 1,350 iterations, checkpoints every 5,000 |
| Mask R-CNN R50-FPN, COCO-pretrained | as Faster R-CNN, with masks |
| MM-Grounding-DINO Swin-T | 1 GPU, batch 2, 20 epochs, LR 1.5e-4 (step x0.1 at 75%), validation every 2 epochs, Swin-T and BERT frozen |
| Plain-DETR, ResNet-50, 300 queries | 3 GPUs x batch 2, up to 50 epochs with early stopping on validation AP (patience 5, at least 10 epochs), LR 2e-4 with a drop at epoch 40, 300 one-to-one + 300 one-to-many queries (k = 5), two-stage, box refinement, backbone fine-tuned (LR 2e-5) |

Seeds 0, 1 and 2 for every model; results are mean ± sample SD over seeds.

A fifth May 2026 model, Plain-DETR with a DINOv3 ViT-S/16 (LVD-1689M) backbone, is not included: its pretrained
checkpoint (`dinov3_vits16_pretrain_lvd1689m-08c60483.pth`) is distributed by Meta under a gated licence and was not
available for this reproduction. The code supports it (`--models pdetr_dinov3s`, `DINOV3_VITS_WEIGHTS`).

## 4. Selection and test

- Each recipe's own early stopping or best-checkpoint logic runs on the validation carve.
- Among each run's saved checkpoints, the final one is chosen by pooled validation AP50 (maxDets 100).
- The score threshold maximises pooled validation F1 at IoU 0.5 over {0.05, 0.10, ..., 0.95}; the fixed threshold 0.3
  is also reported.
- The 2,698 test chips are predicted and scored once per run, after `selection.json` is written.

## 5. Metrics

- **Paper metrics** use the May 2026 scorer `detection_state_balanced_metrics.py`, imported unchanged: AP50;
  precision and recall at the threshold; count R² (squared Pearson), count MAE and bias; crown RMSE (box width,
  pixels x 0.5 m) and geolocation RMSE. Headline: mean over the 17 states with at least 10 test images; pooled values
  are also reported.
- COCO AP@[.50:.95] and AP75 at maxDets 100 and 400.
- Crown-size tertiles (GT diameter = sqrt(mask area) x 0.5 m, tertiles of the test GT): AP, AP50, recall and crown
  RMSE per bin.
- **Independent recheck:** `recheck.py` recomputes every table number from the saved predictions with plain
  pycocotools and a separate greedy-matching implementation, without importing the scorer; any difference above
  1e-6 fails.

## 6. Disclosures

- **Test leakage in the published split.** 31 test chips are pixel-identical to a training (30) or validation (1)
  chip. The headline uses all 2,698 test chips, as in May 2026; a secondary analysis excludes the 31
  (`protocol.json`, `cross_split_identical_pixels`). Selection is unaffected.
- **Faster/Mask R-CNN early stopping does not stop training.** The original early-stopping hook sets
  `trainer.max_iter`, but Detectron2's loop range is fixed at start, so training always runs the full 67,500
  iterations; the May 2026 logs show the same. Checkpoint choice follows section 4.
- **Plain-DETR stops before its learning-rate drop.** On the geographic validation carve, early stopping ends training
  at epoch 20, 36 and 20 (seeds 0, 1, 2), before the epoch-40 drop. The May 2026 run, validated on the test alias,
  trained all 50 epochs. The recipe and flags are identical.
- **Plain-DETR keeps the top 100 detections per chip** (as in May 2026), so its maxDets-400 COCO values equal the
  maxDets-100 values.
- **GPU training is not bit-reproducible.** Seeds are fixed, but reruns land within the reported SD, not on
  identical numbers.

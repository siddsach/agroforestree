# Reproducing the paper's detection table (published 2026-05-05 release)

Clean, one-command rerun of the DMLR paper's tree-detection table on the **published** release
(`source.coop/planet/agroforestry-individual-tree-detection-india`: 13,492 chips, 353,644 crowns).
Protocol, recipes and disclosures: `repro_may_release/PROTOCOL.md`. DMLR requirements: `DMLR_CHECK.md`.
The separate 2026-11-17 reannotated-label benchmark is another project and is not part of this repository.

## Runtime

Training and inference run inside the two Apptainer images (`repro_may_release/code/detectron.def`,
`repro_may_release/code/tree-shift.def`; image SHA256 in `repro_may_release/MANIFEST_SHA256.csv`). Data fetching, the
table builder and the recheck run on the host via `experiments/reannotated/activate_runtime.sh`: Sherlock modules
(`py-pytorch/2.4.1_py312`, `py-torchvision/0.19.1_py312`, `py-timm/1.0.12_py312`, `py-scipy/1.12.0_py312`) plus a venv
(`DET_ENV`) whose exact package list is `experiments/reannotated/env/detection-py312-freeze.txt`. On another cluster,
create a Python 3.12 venv from that file and point `DET_ENV` at it.

## One command

```bash
# on Sherlock, from a checkout of siddsach/agroforestree
export TREESHIFT_GIT=/path/to/clone/of/github.com/siddsach/treeshift      # only needed if the images must be built
export DINOV3_VITS_WEIGHTS=/path/to/dinov3_vits16_pretrain_lvd1689m-08c60483.pth   # gated (Meta / HF manual approval)
bash detection/reproduce.sh $GROUP_SCRATCH/$USER/may-release-repro-<date>
# the paper table as published (DINOv3 weights unavailable): --models "frcnn mrcnn gdino pdetr_r50"
# subset: --models "frcnn" --seeds "0"
```

The paper table (`table-paper/`) was produced from exactly these runs with:
```bash
python detection/repro_may_release/build_table.py --campaign <campaign> --out <campaign>/table-paper --seeds 0 1 2 \
  --omit 'pdetr_dinov3s=DINOv3 ViT-S/16 LVD-1689M pretrained weights unavailable: lost in the scratch purge, gated on Hugging Face'
python detection/repro_may_release/recheck.py --campaign <campaign> --table-dir <campaign>/table-paper
```

`reproduce.sh` submits a Slurm dependency DAG and exits; it starts no long-running process:
1. **fetch.** Downloads the release and compares the live S3 listing with `repro_may_release/pinned/source_listing_20261118.json` and every file with `pinned/release_SHA256SUMS`. It aborts on any difference.
2. **protocol.** `prepare_protocol_may.py`:
   - May's split: train 10,794 / test 2,698;
   - validation 1,199 carved from train by whole 1 km geographic groups;
   - `iscrowd` fixed to 0;
   - May's exact-duplicate rule;
   - test crown-size tertiles.
3. **containers.** `detectron.sif` and `tree-shift.sif` built from May's own defs (`siddsach/treeshift@0fc2763`). Existing images are used only if their SHA256 matches the manifest.
4. **runs.** One lane per model with seeds chained 0 → 1 → 2. GPUs: Faster/Mask R-CNN 1 each, Grounding DINO 1, Plain-DETR-R50 3, Plain-DETR + DINOv3 1, so at most 7 at once. Each run trains with the May recipe, picks the checkpoint and score threshold on **validation only**, then predicts and scores the 2,698 test chips **once**.
5. **table + independent recheck.**
   - `build_table.py` computes the paper metrics with May's own `detection_state_balanced_metrics.py`, unchanged.
   - `recheck.py` recomputes every number with plain pycocotools and its own matcher, and fails on any difference above 1e-6.

One model and seed, by hand:
```bash
sbatch --time=36:00:00 --constraint='GPU_CC:8.0|GPU_CC:8.6' detection/repro_may_release/run_repro.sbatch gdino 0 <campaign> <code tar>
```

## Outputs (`<campaign>/`)

- `release/` (+ `SHA256SUMS`, `FETCH_REPORT.json`) and `protocol-v1/` (`protocol.json`, `size_bins.json`, COCO layouts).
- Per run, `runs/<model>/seed<k>/`:
  - `train/` (checkpoints, logs), `val/` (raw validation predictions);
  - `selection.json`;
  - `test/predictions.json`, `test/metrics.json`, `test/per_image.csv`;
  - `timing.txt`.
- `table/` (`table-paper/` in the 2026-11-18 campaign): `summary.md`, `runs_long.csv` (every metric, seed and size bin), `RECHECK.json`.
- If a run's training finished but its selection/test step crashed, rerun only that step with `SELECT_ONLY=1 sbatch -G 1 … run_repro.sbatch <model> <seed> <campaign> <code tar>`. This was used once, for Plain-DETR-R50 seed 0. It refuses if `val/`, `test/` or `selection.json` already exist.
- Durable copies (2026-11-20 campaign): Oak `/oak/stanford/groups/dlobell/siddsach/results/tree_detection/may_release_repro_20261118/` (create-only, with `SHA256SUMS`; selected checkpoints only, the other training checkpoints are not kept) and `gs://sidd_rajasthan/results/tree_detection/may_release_repro_20261118/`. The small result files are also in git under `repro_may_release/results/`.

## Results (2026-11-20; test = 2,698 chips, mean ± SD over seeds 0/1/2)

Full tables: `repro_may_release/results/table-paper/summary.md`. Every metric, seed and size bin: `runs_long.csv`. The independent recheck (`RECHECK.json`) recomputed 384 numbers over 12 runs with 0 mismatches at 1e-6. Per-run selection (checkpoint and threshold, chosen on validation only) and test metrics: `repro_may_release/results/runs/`.

**Paper table: state-balanced (mean over the 17 states with ≥ 10 test chips), threshold chosen on validation**

| Model | AP50 | Precision | Recall | Count R² | Crown RMSE (m) |
|---|---|---|---|---|---|
| Faster R-CNN | 62.6 ± 0.2 | 66.2 ± 2.5 | 58.6 ± 2.2 | 0.769 ± 0.013 | 2.24 ± 0.04 |
| Mask R-CNN | 63.9 ± 1.1 | 66.1 ± 2.2 | 60.9 ± 1.8 | 0.781 ± 0.008 | 2.29 ± 0.03 |
| Grounding DINO | **67.8 ± 1.0** | 63.8 ± 5.9 | 66.5 ± 6.1 | 0.758 ± 0.067 | 2.08 ± 0.13 |
| Plain-DETR-R50 (300 q) | 60.4 ± 1.0 | 65.1 ± 4.0 | 58.6 ± 2.2 | 0.775 ± 0.016 | 2.12 ± 0.07 |
| Plain-DETR + DINOv3 ViT-S | omitted: pretrained weights unavailable | | | | |

**Pooled AP50 and COCO AP (maxDets 100):** Faster R-CNN 63.7 ± 0.6 / 38.3 ± 0.2; Mask R-CNN 63.9 ± 0.4 / 38.4 ± 0.5; Grounding DINO 67.1 ± 1.3 / 45.8 ± 1.1; Plain-DETR-R50 60.9 ± 0.3 / 30.7 ± 0.8.

**Crown-size tertiles (pooled AP50, small < 6.19 m ≤ medium < 9.57 m ≤ large):** all models do best on medium crowns and worst on large ones:
- Faster R-CNN 64.6 / 70.9 / 56.8;
- Mask R-CNN 64.6 / 70.7 / 57.0;
- Grounding DINO 68.8 / 73.9 / 59.4;
- Plain-DETR-R50 60.4 / 68.2 / 54.5.

Crown RMSE grows from about 0.7 m (small) to 2.8–3.1 m (large).

**Secondaries:**
- At the fixed 0.3 threshold, recall rises and precision falls for both R-CNNs (state-balanced count R² ≈ 0.79–0.80).
- Excluding the 31 duplicated test chips changes state-balanced AP50 by ≤ 0.2.

## Cost (measured, runs of 2026-11-18 to 2026-11-20)

Wall time per run, including validation selection and the single test pass:

| Model | GPUs | Per seed | Notes |
|---|---|---|---|
| Faster R-CNN | 1 × A100-40GB | 7.6–7.8 h | full 67,500 iterations (the early-stopping hook does not stop Detectron2 training; PROTOCOL.md section 6) |
| Mask R-CNN | 1 × A100-40GB (seed 0: V100-32GB) | 9.0–9.8 h on A100; 17.9 h on V100 | full 67,500 iterations |
| Grounding DINO | 1 × A100-40GB | 17.8–18.0 h | 20 epochs |
| Plain-DETR-R50 | 3 × A100-40GB | 2.9 / 5.2 / 3.0 h (seeds 0/1/2; early stop at epoch 20 / 36 / 20 of 50, ~8 min/epoch, before the epoch-40 LR drop) | May's run took 19.1 h (all 50 epochs, with the LR drop); selection and test pass 0.2 h on 1 GPU |

The 12 paper runs (4 models × 3 seeds) cost about 150 GPU-hours: Faster R-CNN 23, Mask R-CNN 37, Grounding DINO 54, Plain-DETR-R50 34. Building the table takes about 9 min per run, and the independent recheck about 5 min per run, both on CPU. The longest step is queueing: 3 GPUs on one node can wait 10+ hours on `serc`.

## Reproducibility notes

- GPU training is **not bit-reproducible** (non-deterministic CUDA kernels, data-loader ordering). Seeds are fixed, but a rerun lands within the reported mean ± SD, not on identical numbers.
- The May 2026 table selected checkpoints and thresholds on the split it reported; this table selects on a disjoint validation carve and supersedes it.
- 31 test chips are pixel-identical to a training (30) or validation (1) chip in the published split. The headline uses all 2,698 test chips, as May did; a declared secondary analysis excludes those 31 (state-balanced AP50 changes by ≤ 0.2).
- **Paper table scope.** Faster R-CNN, Mask R-CNN, Grounding DINO and Plain-DETR-R50 are each reported as mean ± SD over seeds 0/1/2. A model with a failed seed would show `(n=2)`. **Plain-DETR + DINOv3 ViT-S is omitted (‡)**: its ViT-S/16 LVD-1689M pretrained weights were lost in the scratch purge and are gated on Hugging Face.
- **Early stopping.** May's Faster/Mask R-CNN early-stopping hook never stops detectron2 training, so both May and this rerun train the full 67,500 iterations (PROTOCOL.md section 6). Plain-DETR's early stop does work. On the honest geographic validation set, seed 0 early-stopped at **epoch 20** (best val AP 0.240 at epoch 15, patience 5), seed 1 at **epoch 36** (best 0.254 at epoch 31) and seed 2 at **epoch 20** (best 0.247 at epoch 15), all **before the learning-rate drop at epoch 40**, so they trained at a constant LR of 2e-4. May's run trained all 50 epochs, including the LR drop. May's "validation" was the test set itself . The recipe and flags are identical; only the stopping point differs.
- **Plain-DETR detections are top-100 per chip** (`topk=100` at evaluation, as in May). Its "@400" COCO columns therefore equal @100. The headline metrics use maxDets 100, as May did.
- **Model selection is on validation only.** Checkpoints and score thresholds come from the geographic validation carve, and each run's test set is scored once. The selected checkpoint and threshold are in `runs/<model>/seed<k>/selection.json`.

# ML reproducibility checklist (DRAFT, T142, 2026-10-29)

Answers for the B028 benchmark (attempt `full_20261028a`). Paths are relative to the repository; "bundle" =
`release_tables/b028_full_20261028a_20261029e/` (or the latest bundle version).

## Models and algorithms

- **Clear description of the setting, models and algorithms.** Yes: `reproduction/b028_public_reproduction_20261021/README.md` and the module docstrings (each protocol was
  declared before running).
  Paper methods section: PLACEHOLDER.
- **Complexity / cost.** Measured GPU-hours and CPU-hours per stage in the B028 README (main run: 13.4 GPU-h, about 180
  allocated CPU-h, 5 h wall with up to 16 GPUs).
- **Link to code.** GitHub `siddsach/agroforestree` (PLACEHOLDER: public URL / tag; the
  branch is not merged or tagged).

## Datasets

- **Statistics.** `paper_items/1_dataset_summary*.csv` (pool, regions, location groups, blocks, folds, modality coverage,
  per-species support).
- **Splits.** Frozen 10 km blocked spatial 5-fold cross-validation; inner validation (inner fold 0 of each outer fold)
  for every choice (epochs, early stopping, fusion weights, model selection); test folds scored once. Fold files are
  regenerated deterministically by `b028.py` and checked against pinned SHA256s (`release_contract.json`). 1/5/15 km
  blocks as sensitivity.
- **Excluded data and preprocessing.** Benchmark = core-19 pool (17,671 pixels; non-core species all-negative);
  preprocessing in DATASHEET.md and `reproduction/b029_s2_reexport_20261023/`. Exclusions: k500 and historical
  architectures (`release_contract.json` > `exclusions`).
- **Download.** Public data: Source Cooperative (CC BY-NC 4.0). Inputs without a public route are listed with their
  interim route in `inputs.lock.json` (`public_gap`); `acquire.py` stages and SHA256-verifies all 24 inputs.
- **New data collection.** DATASHEET.md (Collection, Annotation).

## Code

- **Dependencies.** Apptainer container (SHA256-pinned, Python 3.10, torch 2.1.2, sklearn 1.5.1, xgboost 2.1.0) and a
  hash-locked featurisation venv (`env/requirements-featurize.lock.txt`, installed with `--require-hashes`).
- **Training and evaluation code.** `b028.py` (one-command DAG: inputs, features, folds, training, views, evaluations,
  independent check), add-on scripts (`midfusion*.py`, `t137`-`t141`, `skysat_check.py`), release tables
  (`t125_release_tables.py`).
- **Pretrained models.** BioCLIP-2 (pinned converted weights, SHA256 `bafd2bdf...`), Presto (`559c9d76...`), SatCLIP,
  TESSERA v1.0 embeddings; all hash-pinned in `inputs.lock.json` / `release_contract.json`.
- **README with commands and results.** `reproduction/b028_public_reproduction_20261021/README.md`; results in the bundle.
- **Tests and CI.** 26 offline tests (`test_b028_pipeline.py`), smoke mode (`b028.py run --mode smoke`).

## Experimental results

- **Hyperparameters.** Fixed recipes from earlier stages (TempCNN: AdamW 1e-3, wd 1e-4, batch 128, <= 100 epochs,
  patience 15, no class weights; XGBoost: historical Stage 1 settings with early stopping on inner-validation aucpr;
  BioCLIP-2 LoRA: rank 2, alpha 1, dropout 0.25, q/k/v on all vision blocks, AdamW 2e-4, batch 32, cosine schedule,
  10 epochs; fusion grids on inner validation). No hyperparameter search on test data. Changes made after test
  results were seen are disclosed: the MAIN fusion method was switched by the
  authors from simplex-grid late fusion to intermediate fusion after the PRELIMINARY seed-42 results (the late-fusion
  results are kept as an appendix and reference rows); the LoRA bias initialisation was fixed after the smoke test,
  before any full-scale result.
- **Number of runs.** Model seeds 42/43/44 for every trained arm (FINAL = 3-seed probability mean; a seed-42 PRELIMINARY
  view was looked at once and is disclosed); few-shot: 3 shot-selection seeds; expected-cell coverage checked
  (`coverage.csv`: 585 run files, 505 seed fits, add-ons complete).
- **Statistics and error bars.** Pooled out-of-fold macro AP (sklearn step-wise AP, not trapezoidal PR-AUC; species
  with >= 1 positive, >= 5 per region/fold); 95% CIs from a paired location-group bootstrap (1,000 resamples) for
  differences; CIs describe location-group sampling for fixed folds, not variation over folds, seeds or species. Few-shot
  SDs over shot seeds.
- **Independent verification.** All table values recomputed from raw prediction files with sklearn and labels rebuilt
  from the CSV manifests (`independent_replay.json`; worst difference 1.1e-16, tolerance 1e-9).
- **Runtime.** Per-stage wall times and GPU/CPU hours in the B028 README; `slurm_times.json`.
- **Computing infrastructure.** Stanford Sherlock (Slurm), CPU nodes for tabular and time-series arms, NVIDIA A100 80 GB
  (85 runs), V100 32 GB (35) and A100 40 GB (25) for image arms (`gpu_models.csv`); CPU thread count per arm in
  `thread_manifest.csv`.

## Determinism disclosure

- Bit-exact: input hashes, fold files, features, evaluation arithmetic, XGBoost arms, SINR location arms.
- CPU-trained TempCNN and MLP arms are reproducible bit-exactly only at a fixed CPU thread count: retraining with 8
  threads reproduces the earlier B029 predictions exactly; the B028 release run used 4 threads. Across thread counts
  pooled macro AP varies by up to 0.014; conclusions unchanged; the B028 numbers are the paper numbers
  (`analysis_outputs/20261029_rerun_tolerance/`).
- GPU (LoRA) training ran on a mix of A100 and V100 GPUs and was not tested for bit-reproducibility.
- Seed means are computed in float64 (float32 averaging changed multi-seed AP by up to 3.7e-6).

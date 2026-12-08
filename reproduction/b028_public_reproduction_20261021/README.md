# B028: public-data reproduction of the DMLR tree-species results

One entry point (`b028.py`) regenerates every main-paper table from this repository and the public dataset
(https://source.coop/planet/agroforestry-tree-species-identification-india), on a Slurm cluster with Apptainer.
Results of the release run (attempt `full_20261028a`): `release_tables/b028_full_20261028a_20261030h/` (start with its
`README.md`; paper figures/tables come from its `paper_items/`).

## What is computed

- 17,671 labelled 10 m pixels (Karnataka + Rajasthan), 19 core species (hard one-hot of the observed species; non-core
  pixels all-negative), 10 km blocked spatial cross-validation (5 outer folds, inner validation for every choice, test
  folds scored once), model seeds 42/43/44 (FINAL = 3-seed probability mean; a PRELIMINARY seed-42 view is also kept).
- Single sources: S2 / S1 / PlanetScope TempCNN, S2 MLP and XGBoost baselines, AlphaEarth / Presto / Tessera embeddings
  + XGBoost, GSV and SkySat BioCLIP-2 + LoRA, location (SINR target-only, coordinates net); the T136 location-source
  routes; 1/5/15 km block sensitivity; few-shot (k = 1/10/100, shot seeds 42/43/44).
- Fusion: MAIN = intermediate fusion (`midfusion.py`, configs 1-3); references = simple late fusion over all source
  subsets (`combos.py`, appendix) and multiplicative geo prior.
- Add-on analyses: T137 supersampling simulation, T138 canopy strata (appendix), T139 few-shot scaling fit, T140
  pseudo-labels, SkySat diagnostic check.
- Metric: pooled out-of-fold macro AP (sklearn step-wise average precision, not trapezoidal PR-AUC) with paired
  location-group bootstrap CIs (1,000). Definitions: the release bundle README.

## Requirements

- Slurm + Apptainer. Container `speciesmap_recovery_20260805.sif` (SHA256 `2db8d679...`; Python 3.10, torch 2.1.2,
  sklearn 1.5.1, xgboost 2.1.0; recipe in `release_contract.json` > `environment`).
- Featurization venv (Python 3.12): `env/build_featurize_env.sh` installs `env/requirements-featurize.lock.txt` with
  `--require-hashes`; `env/py` runs it.
- GPUs: one per LoRA task; at least 32 GB GPU memory is recommended (intermediate-fusion config 3 peaks at 18 GB;
  11-16 GB cards may run out of memory). The release run used A100-80, A100-40 and V100-32 (`gpu_models.csv`).

## Steps (fresh clone)

```bash
git clone https://github.com/siddsach/agroforestree.git && cd agroforestree/reproduction/b028_public_reproduction_20261021
cp config.example.json my_config.json      # edit input_root, output_root, container, featurize_venv, slurm partitions
export B028_CONFIG=$PWD/my_config.json
env/py -m unittest test_b028_pipeline       # offline tests (26)
# inputs: public routes first, then the documented interim routes for the public gaps (below), then verify every SHA256
env/py acquire.py stage --routes source_coop,source_coop_prefix,url
env/py acquire.py stage --routes local,doi,gcs
env/py acquire.py verify
env/py b028.py plan --mode full             # stage DAG, no side effects
env/py b028.py run --mode smoke --attempt my_smoke   # 1/8 of the pool, 1 LoRA epoch, 2 seeds: plumbing + timing
env/py b028.py run --mode full  --attempt my_full    # whole DAG, seed 42 first, then seeds 43/44
env/py b028.py status --attempt my_full              # per-stage receipts and Slurm states; `resume` resubmits only
                                                     # stages without a validated receipt
```

`run` refuses a dirty tree or a commit that is not on `origin/main`, snapshots the code with
`git archive`, writes `provenance.json`, and submits the stage DAG with `afterok` dependencies. GPU stages respect an
aggregate cap of 16 GPUs (`b028_common.GPU_CAP`).

Add-on analyses (run after the full attempt; each script's docstring has the exact usage):
`midfusion_submit.py` (+ `midfusion_eval.py paper|fewshot`), `t137_supersampling.py parta|partb|report`,
`t138_canopy.py`, `t139_scaling.py`, `t140_pseudolabels.py zeroshot|crossfit|s2|report`, `skysat_check.py`.
Paper Tables 1-2 values (mean +/- SD over the 3 model seeds, per-species AP / AUROC / top-1 recall):
`t143_perseed.py ATTEMPT OUT` (reads the final view, T140 and T144/T145 runs; late fusion re-applied per seed with the
stored T124 weights); `figures/make_paper_figures.py` builds the tables, figures and numbers.tex from its output.
Release tables: `t125_release_tables.py ATTEMPT REPO OUT` (creates OUT exclusively; checks expected-cell coverage and
replays every non-view row from raw predictions with sklearn).

## Cost (measured in the release run, 2026-10-28)

| Stage | Jobs | GPU-hours | CPU-hours (allocated) | Notes |
|---|---|---|---|---|
| inputs (verify, features, Presto, folds) | 6 | 0 | 0.7 | each stage <= 2 min |
| CPU arms, seeds 42-44 | 33 | 0 | 33 | 4 CPUs/task; main fold 15-23 min, sensitivity 14-16 min |
| LoRA arms, seeds 42-44 | 48 | 13.4 | 107 | 1 GPU + 8 CPUs; 7-29 min per run |
| evaluations, late-fusion appendix, independent checks | 18 | 0 | 40 | combos 24 min on 32 CPUs |
| intermediate fusion configs 1-2 (+ few-shot) | 36 | 0 | 16 | 1-5 min per fold |
| intermediate fusion config 3 | 15 | 9.4 | 76 | 23-60 min per fold |
| T137 / T140 / SkySat check | 78 | 5.3 | 63 | T140 cross-fit LoRA 30 runs |

The main full run took 5 h 05 min wall time with up to 16 GPUs (queue-dependent). The smoke run takes about 2.5 h.

## Public gaps (inputs without a public route today)

`release_contract.json` > `public_gaps` and `inputs.lock.json` (`public`, `public_gap` per input):
- Earth Engine S2/S1 release tables and the release-centre table: public once published on Source Cooperative.
- PlanetScope rows: redistribution depends on the Planet licence.
- AlphaEarth embeddings: regenerable from Earth Engine (account needed); the pinned npz is the interim route.
- iNaturalist curated core-19 package: Zenodo DOI not minted yet; `--local-zip` route until then (only the external
  location routes depend on it; the headline does not).
- GSV imagery is not redistributed. Outside users hydrate it with their own Street View API key from the public
  panorama ids: `GSV_API_KEY_FILE=... env/py hydrate_gsv_strict.py VECTORS_CSV TREE_METADATA_CSV OUT_DIR` (key read
  from a file, never logged; exits non-zero if any benchmark image is no longer served, because exact membership then
  cannot be reproduced). Our run used verified archived copies (manifest SHA256 `22f26466...`).

## Determinism and reproducibility (disclosed)

- Exact: input SHA256s, regenerated fold files, regenerated features (array equality), and all evaluation arithmetic
  on stored predictions (independent sklearn replay, |diff| <= 1e-9; observed <= 1.1e-16).
- XGBoost and SINR arms are bit-identical across runs. CPU-trained TempCNN and MLP arms are reproducible bit-exactly
  only at a fixed CPU thread count: 8 threads reproduces the B029 predictions exactly; the B028 release run used 4
  threads (`thread_manifest.csv`). Across thread counts pooled macro AP varies by up to 0.014 (S2 TempCNN 0.1726 vs
  0.1695); conclusions are unchanged and the B028 numbers are the paper numbers. The pre-declared 0.003 B028-vs-B029
  tolerance therefore does not hold for these arms (`analysis_outputs/20261029_rerun_tolerance/`). GPU (LoRA) training
  was not tested for bit-reproducibility; the release run mixed A100 and V100 GPUs (`gpu_models.csv`).
- Seed predictions are averaged in float64 (float32 averaging moved multi-seed AP by up to 3.7e-6).

## Licences

- Code: `pyproject.toml` declares MIT, but the repository has no `LICENSE` file; the project owner must confirm the
  licence before any public release.
- Data: the Source Cooperative dataset is under the licence stated on its page. Upstream models, embeddings and imagery
  (BioCLIP-2, Presto, SatCLIP, TESSERA, AlphaEarth/Earth Engine, PlanetScope, SkySat, Google Street View) keep their own
  terms; GSV images may not be redistributed and PlanetScope redistribution is pending the Planet licence.

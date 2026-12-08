#!/usr/bin/env bash
#SBATCH --job-name=b029-t133-s1e2
#SBATCH --partition=serc
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:30:00
#SBATCH --array=0-7
#SBATCH --output=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023/t133/stage1_t129e/logs/train-%A_%a.out
# B029 T133 Stage 1 rerun on the T129e Earth Engine release features (t133_featurize.py --source ee --ee-table t129e/release_s2/s2_ee_rows.parquet): 4 featurizations x {xgb, mlp}, core19, spatial1km seed 42, validation only (CPU).
set -euo pipefail
REPO=/scratch/groups/dlobell/siddsach/agroforestree_experiments/SpeciesMapping
DATA=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023
SIF=/scratch/groups/dlobell/siddsach/data/speciesmapping_dmlr_recovery_dependencies_20260805/container/speciesmap_recovery_20260805.sif
MAN=/scratch/groups/dlobell/siddsach/data/speciesmapping_location_prior_20260818/manifests
FEATS=(f1_baseline f2_monthly f3_presto f4_semimonth)
MODELS=(xgb mlp)
F=${FEATS[$((SLURM_ARRAY_TASK_ID / 2))]}; M=${MODELS[$((SLURM_ARRAY_TASK_ID % 2))]}
OUT=$DATA/t133/stage1_t129e/runs/${F}__${M}
(cd "$REPO" && git rev-parse HEAD) > $DATA/t133/stage1_t129e/logs/code_commit_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.txt
test ! -e "$OUT/val_metrics.csv"
apptainer exec -B /scratch "$SIF" python "$REPO/reproduction/b029_s2_reexport_20261023/t133_train_stage1.py" \
  $DATA/t133/stage1_t129e/features/$F.npz $MAN $OUT --model $M --seed 42

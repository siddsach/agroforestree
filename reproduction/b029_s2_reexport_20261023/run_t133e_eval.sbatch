#!/usr/bin/env bash
#SBATCH --job-name=b029-t133e-eval
#SBATCH --partition=serc
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023/t133e/logs/eval-%j.out
# B029 T133s2 evaluation for one block size (BLOCK km): pooled/per-fold/per-region/per-species macro AP, inner-val
# scalar late fusion, 1,000 paired location-group bootstraps. Run once, after every fold of every arm finished.
set -euo pipefail
REPO=/scratch/groups/dlobell/siddsach/agroforestree_experiments/SpeciesMapping
DATA=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023
SIF=/scratch/groups/dlobell/siddsach/data/speciesmapping_dmlr_recovery_dependencies_20260805/container/speciesmap_recovery_20260805.sif
CODE=$REPO/reproduction/b029_s2_reexport_20261023
(cd "$REPO" && git rev-parse HEAD) > $DATA/t133e/logs/code_commit_eval_${BLOCK}km_${SLURM_JOB_ID}.txt
apptainer exec -B /scratch "$SIF" python -W ignore $CODE/t133e_cv.py eval --block $BLOCK --workers 8 ${TAG:+--tag $TAG}

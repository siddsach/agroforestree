#!/usr/bin/env bash
#SBATCH --job-name=b029-t136-eval
#SBATCH --partition=serc
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023/t133e/logs/t136-eval-%j.out
# B029 T136 evaluation: inner-val location-source selection, late fusions, paired bootstraps.
# Run once, after every T136 arm exists for all 5 folds.
set -euo pipefail
REPO=/scratch/groups/dlobell/siddsach/agroforestree_experiments/SpeciesMapping
DATA=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023
SIF=/scratch/groups/dlobell/siddsach/data/speciesmapping_dmlr_recovery_dependencies_20260805/container/speciesmap_recovery_20260805.sif
(cd "$REPO" && git rev-parse HEAD) > $DATA/t133e/logs/code_commit_t136_eval_${SLURM_JOB_ID}.txt
apptainer exec -B /scratch "$SIF" python -W ignore $REPO/reproduction/b029_s2_reexport_20261023/t136_location_sources.py eval --workers 8

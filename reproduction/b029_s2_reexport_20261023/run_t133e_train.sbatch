#!/usr/bin/env bash
#SBATCH --job-name=b029-t133e-train
#SBATCH --partition=serc
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023/t133e/logs/train-%A_%a.out
# B029 T133s2 under the T133e blocked CV. BLOCK (km) from the environment, fold = SLURM_ARRAY_TASK_ID (0-4).
# Arms: all T133s2 arms for BLOCK=10, the sensitivity set otherwise (t133e_cv.py). Requires frozen_config.json.
set -euo pipefail
REPO=/scratch/groups/dlobell/siddsach/agroforestree_experiments/SpeciesMapping
DATA=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023
SIF=/scratch/groups/dlobell/siddsach/data/speciesmapping_dmlr_recovery_dependencies_20260805/container/speciesmap_recovery_20260805.sif
CODE=$REPO/reproduction/b029_s2_reexport_20261023
(cd "$REPO" && git rev-parse HEAD) > $DATA/t133e/logs/code_commit_train_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.txt
apptainer exec -B /scratch "$SIF" python -W ignore $CODE/t133e_cv.py train --block $BLOCK --fold $SLURM_ARRAY_TASK_ID ${ARMS:+--arms $ARMS}

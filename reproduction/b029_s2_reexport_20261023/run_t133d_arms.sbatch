#!/usr/bin/env bash
#SBATCH --job-name=b029-t133d-arms
#SBATCH --partition=serc
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023/t133d/logs/arms-%A_%a.out
# B029 T133d: one task per line of $TASKS (name, model, arm, features npz or -, npz key or -, optional extra-features npz); validation only (CPU).
set -euo pipefail
REPO=/scratch/groups/dlobell/siddsach/agroforestree_experiments/SpeciesMapping
DATA=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023
SIF=/scratch/groups/dlobell/siddsach/data/speciesmapping_dmlr_recovery_dependencies_20260805/container/speciesmap_recovery_20260805.sif
CODE=$REPO/reproduction/b029_s2_reexport_20261023
IFS=$'\t' read -r NAME MODEL ARM FEAT KEY XF < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$TASKS")
OUT=$DATA/t133d/arms/$NAME
(cd "$REPO" && git rev-parse HEAD) > $DATA/t133d/logs/code_commit_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.txt
test ! -e "$OUT/val_metrics.csv"
EXTRA=(); [ "$FEAT" != - ] && EXTRA+=(--features "$FEAT"); [ "$KEY" != - ] && EXTRA+=(--key "$KEY"); [ -n "${XF:-}" ] && [ "$XF" != - ] && EXTRA+=(--extra-features "$XF")
apptainer exec -B /scratch "$SIF" python -W ignore $CODE/t133d_train.py $OUT --model $MODEL --arm $ARM ${EXTRA[@]+"${EXTRA[@]}"} ${EXTRA_ARGS:-}

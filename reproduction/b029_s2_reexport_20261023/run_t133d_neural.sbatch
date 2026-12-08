#!/usr/bin/env bash
#SBATCH --job-name=b029-t133d-d4
#SBATCH --partition=serc
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023/t133d/logs/d4-%A_%a.out
# B029 T133d D4: shared multi-label neural models (t133d_neural.py), one task per line of $TASKS (name, args); CPU,
# seeds 42/43/44, validation only. EXTRA_ARGS (optional) is appended (e.g. --features for D3 variants).
set -euo pipefail
REPO=/scratch/groups/dlobell/siddsach/agroforestree_experiments/SpeciesMapping
DATA=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023
SIF=/scratch/groups/dlobell/siddsach/data/speciesmapping_dmlr_recovery_dependencies_20260805/container/speciesmap_recovery_20260805.sif
IFS=$'\t' read -r NAME ARGS < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$TASKS")
OUT=$DATA/t133d/neural/$NAME
(cd "$REPO" && git rev-parse HEAD) > $DATA/t133d/logs/code_commit_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.txt
test ! -e "$OUT/run.json"
read -r -a A <<< "$ARGS ${EXTRA_ARGS:-}"
apptainer exec -B /scratch "$SIF" python -W ignore $REPO/reproduction/b029_s2_reexport_20261023/t133d_neural.py $OUT --arch "${A[@]}"

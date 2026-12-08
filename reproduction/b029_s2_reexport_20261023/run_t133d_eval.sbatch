#!/usr/bin/env bash
#SBATCH --job-name=b029-t133d-eval
#SBATCH --partition=serc
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023/t133d/logs/eval-%j.out
# B029 T133d final evaluation, validation only. EVAL=headline | d1d2 | fusion | placement (1,000 paired location-group bootstraps).
set -euo pipefail
REPO=/scratch/groups/dlobell/siddsach/agroforestree_experiments/SpeciesMapping
DATA=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023
SIF=/scratch/groups/dlobell/siddsach/data/speciesmapping_dmlr_recovery_dependencies_20260805/container/speciesmap_recovery_20260805.sif
CODE=$REPO/reproduction/b029_s2_reexport_20261023
OUT=$DATA/t133d/eval_final
(cd "$REPO" && git rev-parse HEAD) > $DATA/t133d/logs/code_commit_eval_${EVAL}_${SLURM_JOB_ID}.txt
case $EVAL in
  headline) apptainer exec -B /scratch "$SIF" python -W ignore $CODE/t133d_eval.py $OUT --only headline ;;
  d1d2) apptainer exec -B /scratch "$SIF" python -W ignore $CODE/t133d_eval.py $OUT --only d1,d2,arms,neural ;;
  fusion) apptainer exec -B /scratch "$SIF" python -W ignore $CODE/t133d_eval_fusion.py $OUT ;;
  placement) apptainer exec -B /scratch "$SIF" python -W ignore $CODE/t133d_eval_placement.py $OUT ;;
esac

#!/usr/bin/env bash
#SBATCH --job-name=b029-t133d-offset
#SBATCH --partition=serc
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023/t133d/logs/offset-%j.out
# B029 T133d D8(iv): S2 XGBoost with the out-of-fold coordinates-model logit as a fixed offset (t133d_offset.py).
set -euo pipefail
REPO=/scratch/groups/dlobell/siddsach/agroforestree_experiments/SpeciesMapping
DATA=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023
SIF=/scratch/groups/dlobell/siddsach/data/speciesmapping_dmlr_recovery_dependencies_20260805/container/speciesmap_recovery_20260805.sif
(cd "$REPO" && git rev-parse HEAD) > $DATA/t133d/logs/code_commit_offset_${SLURM_JOB_ID}.txt
test ! -e $DATA/t133d/arms/offset_s2${SUFFIX:-}__xgb/run.json
apptainer exec -B /scratch "$SIF" python -W ignore $REPO/reproduction/b029_s2_reexport_20261023/t133d_offset.py $DATA/t133d/arms --suffix "${SUFFIX:-}" ${OFFSET_ARGS:-}

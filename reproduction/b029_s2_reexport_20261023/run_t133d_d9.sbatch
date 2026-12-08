#!/usr/bin/env bash
#SBATCH --job-name=b029-t133d-d9
#SBATCH --partition=serc
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=05:00:00
#SBATCH --output=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023/t133d/logs/d9-%j.out
# B029 T133d D9: cheap CV check of a spatial evaluation scheme (t133d_d9.py cv); SCHEME, RANGE_KM from the env.
# Train + val pixels only (test never loaded).
set -euo pipefail
REPO=/scratch/groups/dlobell/siddsach/agroforestree_experiments/SpeciesMapping
DATA=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023
SIF=/scratch/groups/dlobell/siddsach/data/speciesmapping_dmlr_recovery_dependencies_20260805/container/speciesmap_recovery_20260805.sif
(cd "$REPO" && git rev-parse HEAD) > $DATA/t133d/logs/code_commit_d9_${SLURM_JOB_ID}.txt
test ! -e $DATA/t133d/d9/d9_${D9_CMD:-cv}_${SCHEME}${TAG:-}.csv
apptainer exec -B /scratch "$SIF" python -W ignore $REPO/reproduction/b029_s2_reexport_20261023/t133d_d9.py ${D9_CMD:-cv} $DATA/t133d/d9 \
  --scheme $SCHEME --range-km ${RANGE_KM:-1} --tag "${TAG:-}" ${D9_ARGS:-}

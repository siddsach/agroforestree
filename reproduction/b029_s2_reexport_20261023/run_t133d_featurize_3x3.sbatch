#!/usr/bin/env bash
#SBATCH --job-name=b029-t133d-feat3x3
#SBATCH --partition=serc
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023/t133d/logs/feat3x3-%j.out
# B029 T133d D3: featurize the 3x3 export (t133d_featurize_3x3.py), centre regression-checked against Stage 1 f4.
set -euo pipefail
REPO=/scratch/groups/dlobell/siddsach/agroforestree_experiments/SpeciesMapping
DATA=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023
SIF=/scratch/groups/dlobell/siddsach/data/speciesmapping_dmlr_recovery_dependencies_20260805/container/speciesmap_recovery_20260805.sif
(cd "$REPO" && git rev-parse HEAD) > $DATA/t133d/logs/code_commit_feat3x3_${SLURM_JOB_ID}.txt
test ! -e $DATA/t133d/s2_3x3_features/featurize_meta.json
apptainer exec -B /scratch "$SIF" python -W ignore $REPO/reproduction/b029_s2_reexport_20261023/t133d_featurize_3x3.py \
  $DATA/t133d/s2_3x3_export $DATA/t133d/s2_3x3_features --workers 8 --check-f4 $DATA/t133/stage1_t129e/features/f4_semimonth.npz

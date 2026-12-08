#!/usr/bin/env bash
#SBATCH --job-name=b029-t133e-psfeat
#SBATCH --partition=serc,normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023/t133e/logs/psfeat-%j.out
# PlanetScope addendum: semi-monthly PlanetScope features for the T133e pool from the finished T131c run
# (+ pilot rows). Runs after the T131c summarize job succeeds.
set -euo pipefail
REPO=/scratch/groups/dlobell/siddsach/agroforestree_experiments/SpeciesMapping
DATA=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023
MAN=/scratch/groups/dlobell/siddsach/data/speciesmapping_location_prior_20260818/manifests
CODE=$REPO/species/satellite
(cd "$REPO" && git rev-parse HEAD) > $DATA/t133e/logs/code_commit_psfeat_${SLURM_JOB_ID}.txt
ml python/3.12
cd $CODE
python3 featurize_planetscope.py $DATA/export_planetscope/full $MAN $DATA/t133e/features_ps \
  --extra-rows $DATA/export_planetscope/pilot/rows --workers 8

#!/usr/bin/env bash
#SBATCH --job-name=b029-t131b-s1-ee
#SBATCH --partition=serc
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023/t131b_s1_ee/full-%j.out
# B029 T131b: Earth Engine COPERNICUS/S1_GRD, every acquisition 2022-2023, all pixels in pixels_b029_ee.csv (T129d
# centres), user ADC, project povertyparking. Resumable per pixel. Pilot: 200 pixels in 18 s with 12 requests.
set -euo pipefail
REPO=/scratch/groups/dlobell/siddsach/agroforestree_experiments/SpeciesMapping
DATA=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023
ml python/3.12
(cd "$REPO" && git rev-parse HEAD) > $DATA/t131b_s1_ee/code_commit_full_${SLURM_JOB_ID}.txt
python3 "$REPO/reproduction/b029_s2_reexport_20261023/export_s1_grd_ee.py" $DATA/inputs/pixels_b029_ee.csv $DATA/t131b_s1_ee/full_export --workers 16

#!/usr/bin/env bash
#SBATCH --job-name=b029-t129c-ee
#SBATCH --partition=serc
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023/t129c/ee-%j.out
# B029 T129c: Earth Engine S2_SR_HARMONIZED + Cloud Score+ for all T129 pixels (user ADC, project povertyparking).
# Resumable per pixel. ~5 s per pixel request, 16 concurrent requests.
set -euo pipefail
REPO=/scratch/groups/dlobell/siddsach/agroforestree_experiments/SpeciesMapping
DATA=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023
ml python/3.12
(cd "$REPO" && git rev-parse HEAD) > $DATA/t129c/code_commit_ee_${SLURM_JOB_ID}.txt
python3 "$REPO/reproduction/b029_s2_reexport_20261023/export_s2_raw.py" $DATA/inputs/pixels_t129.csv $DATA/t129c/ee_export --workers 16

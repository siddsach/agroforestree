#!/usr/bin/env bash
#SBATCH --job-name=b029-t133d-s2-3x3
#SBATCH --partition=serc
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023/t133d/s2_3x3-%j.out
# B029 T133d D3: Earth Engine S2 3x3 windows (release settings: S2_SR_HARMONIZED + Cloud Score+, 2022-2023,
# 50 m edge buffer, B2 10 m grid) for the 15,011 seed-42 train+val pixels (no test pixels). Regression on 6 pixels:
# centre cells equal the T129e release for every row.
set -euo pipefail
REPO=/scratch/groups/dlobell/siddsach/agroforestree_experiments/SpeciesMapping
DATA=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023
ml python/3.12
(cd "$REPO" && git rev-parse HEAD) > $DATA/t133d/code_commit_s2_3x3_${SLURM_JOB_ID}.txt
python3 $REPO/reproduction/b029_s2_reexport_20261023/export_s2_raw.py $DATA/t133d/pixels_seed42_trainval.csv \
  $DATA/t133d/s2_3x3_export --workers 16 --edge-buffer-m 50 --window 3

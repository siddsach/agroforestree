#!/usr/bin/env bash
#SBATCH --job-name=b029-t129e-edge
#SBATCH --partition=serc
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023/t129e/%x-%j.out
# B029 T129e: Earth Engine re-export with --edge-buffer-m 50 (footprint-edge fix) for every pixel in
# pixels_b029_ee.csv (T129d centres included). MODALITY=s2 -> t129e/s2_ee_export, MODALITY=s1 -> t129e/s1_ee_export.
set -euo pipefail
REPO=/scratch/groups/dlobell/siddsach/agroforestree_experiments/SpeciesMapping
DATA=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023
CODE=$REPO/reproduction/b029_s2_reexport_20261023
ml python/3.12
(cd "$REPO" && git rev-parse HEAD) > $DATA/t129e/code_commit_${MODALITY}_${SLURM_JOB_ID}.txt
if [ "$MODALITY" = s2 ]; then SCRIPT=export_s2_raw.py; else SCRIPT=export_s1_grd_ee.py; fi
python3 $CODE/$SCRIPT $DATA/inputs/pixels_b029_ee.csv $DATA/t129e/${MODALITY}_ee_export --workers 16 --edge-buffer-m 50

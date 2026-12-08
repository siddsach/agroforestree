#!/usr/bin/env bash
#SBATCH --job-name=b029-t129-export
#SBATCH --partition=serc
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023/t129/export-%j.out
# B029 T129: Planetary Computer S2 L2A export for all public pixels (inputs/pixels_t129.csv). CPU only.
# Resumable: finished scenes (export/items/*.csv.gz) are skipped and export/stac_items.json.gz fixes the selection.
set -euo pipefail
REPO=/scratch/groups/dlobell/siddsach/agroforestree_experiments/SpeciesMapping
DATA=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023
ml python/3.12
(cd "$REPO" && git rev-parse HEAD) > $DATA/t129/code_commit_export_${SLURM_JOB_ID}.txt  # system git lacks -C
python3 "$REPO/reproduction/b029_s2_reexport_20261023/mpc_export_s2_raw.py" \
  $DATA/inputs/pixels_t129.csv $DATA/t129/export --search-workers 8 --read-workers 48

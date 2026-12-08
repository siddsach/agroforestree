#!/usr/bin/env bash
#SBATCH --job-name=b029-t130-public-s2
#SBATCH --partition=serc
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023/t130/public-s2-%j.out
# B029 T130 input: all public S2 pixel CSVs -> one Parquet bundle + per-file SHA256. Network-bound, resumable by chunk.
set -euo pipefail
REPO=/scratch/groups/dlobell/siddsach/agroforestree_experiments/SpeciesMapping
DATA=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023
ml python/3.12
(cd "$REPO" && git rev-parse HEAD) > $DATA/t130/code_commit_public_s2_${SLURM_JOB_ID}.txt
python3 "$REPO/reproduction/b029_s2_reexport_20261023/fetch_public_s2.py" $DATA/inputs/publication_manifest_23156.csv $DATA/t130/public_s2 --workers 8

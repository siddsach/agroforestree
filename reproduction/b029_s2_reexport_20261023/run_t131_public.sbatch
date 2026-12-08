#!/usr/bin/env bash
#SBATCH --job-name=b029-t131-public
#SBATCH --partition=serc
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023/t131/public-%j.out
# B029 T131 input: all public S1 and PlanetScope pixel CSVs -> Parquet bundles + per-file SHA256 (network-bound, resumable).
set -euo pipefail
REPO=/scratch/groups/dlobell/siddsach/agroforestree_experiments/SpeciesMapping
DATA=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023
ml python/3.12
(cd "$REPO" && git rev-parse HEAD) > $DATA/t131/code_commit_public_${SLURM_JOB_ID}.txt
for M in s1 planetscope; do
  python3 "$REPO/reproduction/b029_s2_reexport_20261023/fetch_public_s2.py" $DATA/inputs/publication_manifest_23156.csv \
    $DATA/t131/public_$M --workers 8 --modality $M
done

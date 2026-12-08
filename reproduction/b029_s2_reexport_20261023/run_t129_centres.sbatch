#!/usr/bin/env bash
#SBATCH --job-name=b029-t129-centres
#SBATCH --partition=serc
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023/t129/centres-%j.out
# B029 T129: pixel bounds from the header of every public S2 CSV (resumable). Network-bound, CPU only.
set -euo pipefail
REPO=/scratch/groups/dlobell/siddsach/agroforestree_experiments/SpeciesMapping
DATA=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023
ml python/3.12
(cd "$REPO" && git rev-parse HEAD) > $DATA/t129/code_commit_centres_${SLURM_JOB_ID}.txt
python3 "$REPO/reproduction/b029_s2_reexport_20261023/fetch_pixel_centres.py" \
  $DATA/inputs/publication_manifest_23156.csv $DATA/inputs/pixel_centres_headers.csv --workers 8

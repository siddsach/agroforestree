#!/usr/bin/env bash
#SBATCH --job-name=b029-t129c-join
#SBATCH --partition=serc
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023/t129c/join-%j.out
# B029 T129c: join EE Cloud Score+ to the T129 MPC export and gap-fill from EE. Submit with afterok on both exports.
set -euo pipefail
REPO=/scratch/groups/dlobell/siddsach/agroforestree_experiments/SpeciesMapping
DATA=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023
ml python/3.12
(cd "$REPO" && git rev-parse HEAD) > $DATA/t129c/code_commit_join_${SLURM_JOB_ID}.txt
python3 "$REPO/reproduction/b029_s2_reexport_20261023/t129c_join.py" $DATA/t129/export $DATA/t129c/ee_export \
  $DATA/inputs/pixels_t129.csv $DATA/t129c/joined --workers 8

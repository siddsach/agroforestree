#!/usr/bin/env bash
#SBATCH --job-name=b029-t131c-plan
#SBATCH --partition=serc
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023/t131c_planetscope/full-plan-%j.out
# B029 T131c: quota-free Data API search + order plan for ALL release pixels (pixels_b029_ee.csv) -> full/ (no orders
# are submitted here; the full run follows the pilot report).
set -euo pipefail
REPO=/scratch/groups/dlobell/siddsach/agroforestree_experiments/SpeciesMapping
DATA=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023
ml python/3.12
(cd "$REPO" && git rev-parse HEAD) > $DATA/t131c_planetscope/code_commit_full_plan_${SLURM_JOB_ID}.txt
export PL_API_KEY="$(cat "$HOME/.config/planet/api_key")"
python3 "$REPO/reproduction/b029_s2_reexport_20261023/t131c_planetscope.py" search $DATA/inputs/pixels_b029_ee.csv $DATA/t131c_planetscope/full --workers 6
python3 "$REPO/reproduction/b029_s2_reexport_20261023/t131c_planetscope.py" plan $DATA/t131c_planetscope/full

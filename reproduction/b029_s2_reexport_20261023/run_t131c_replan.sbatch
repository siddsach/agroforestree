#!/usr/bin/env bash
#SBATCH --job-name=b029-t131c-replan
#SBATCH --partition=serc
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023/t131c_planetscope/replan-%j.out
# B029 T131c: quota-free re-plan with per-cell MultiPolygon AOIs. TARGET=full|pilot; for pilot, (pixel, item) pairs
# delivered by stage A (pilot/rows) are excluded. Writes TARGET/plan_mp.json. No orders are submitted.
set -euo pipefail
REPO=/scratch/groups/dlobell/siddsach/agroforestree_experiments/SpeciesMapping
DATA=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023
ml python/3.12
EX=""; if [ "$TARGET" = pilot ]; then EX="--exclude-rows $DATA/t131c_planetscope/pilot/rows"; fi
python3 "$REPO/reproduction/b029_s2_reexport_20261023/t131c_planetscope.py" plan $DATA/t131c_planetscope/$TARGET $EX --plan-name plan_mp.json

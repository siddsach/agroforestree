#!/usr/bin/env bash
#SBATCH --job-name=b029-t131c-full-summ
#SBATCH --partition=serc
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023/export_planetscope/full-summ-%j.out
# T131c: summarize the full run (afterok on run_t131c_full.sbatch). Quota-free.
set -euo pipefail
REPO=/scratch/groups/dlobell/siddsach/agroforestree_experiments/SpeciesMapping
P=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023/export_planetscope/full
ml python/3.12
python3 $REPO/species/satellite/export_planetscope.py summarize $P --plan-name plan_mp.json

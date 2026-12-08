#!/usr/bin/env bash
#SBATCH --job-name=b029-t131c-pilot-b
#SBATCH --partition=serc
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023/t131c_planetscope/pilot-b-%j.out
# B029 T131c pilot stage B: re-plan the rest of the 200-pixel pilot with per-cell MultiPolygon AOIs, excluding pairs
# delivered by stage A (job 49456826), then submit/poll/download/extract (resumable) and summarize. Key from
# ~/.config/planet/api_key via PL_API_KEY (never printed).
set -euo pipefail
REPO=/scratch/groups/dlobell/siddsach/agroforestree_experiments/SpeciesMapping
DATA=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023
P=$DATA/t131c_planetscope/pilot
CODE=$REPO/reproduction/b029_s2_reexport_20261023
ml python/3.12
(cd "$REPO" && git rev-parse HEAD) > $DATA/t131c_planetscope/code_commit_pilot_b_${SLURM_JOB_ID}.txt
export PL_API_KEY="$(cat "$HOME/.config/planet/api_key")"
test -e $P/plan_mp.json || python3 $CODE/t131c_planetscope.py plan $P --exclude-rows $P/rows --plan-name plan_mp.json
python3 $CODE/t131c_planetscope.py order $P --plan-name plan_mp.json --concurrent 20
python3 $CODE/t131c_planetscope.py summarize $P --plan-name plan_mp.json

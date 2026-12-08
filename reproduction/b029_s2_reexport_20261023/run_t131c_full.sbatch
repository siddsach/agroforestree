#!/usr/bin/env bash
#SBATCH --job-name=b029-t131c-full
#SBATCH --partition=serc
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=2-00:00:00
#SBATCH --output=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023/t131c_planetscope/full-%j.out
# B029 T131c full PlanetScope run: order/poll/download/extract every order of full/plan_mp.json
# (968 orders, 385,187 item clips; resumable, never resubmits a recorded order). Quota guard checks quota_used every
# 10 min (full/quota_log.jsonl) and stops new submissions (exit 3) if the rise exceeds 1.1 x the per-item clip-area
# projection of submitted orders + 1 km2, or quota_used reaches 25,000 km2. Key from ~/.config/planet/api_key.
set -euo pipefail
REPO=/scratch/groups/dlobell/siddsach/agroforestree_experiments/SpeciesMapping
DATA=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023
P=$DATA/t131c_planetscope/full
CODE=$REPO/reproduction/b029_s2_reexport_20261023
ml python/3.12
(cd "$REPO" && git rev-parse HEAD) > $DATA/t131c_planetscope/code_commit_full_${SLURM_JOB_ID}.txt
export PL_API_KEY="$(cat "$HOME/.config/planet/api_key")"
python3 $CODE/t131c_planetscope.py order $P --plan-name plan_mp.json --concurrent 20 --quota-check-s 600

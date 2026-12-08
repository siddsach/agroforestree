#!/usr/bin/env bash
#SBATCH --job-name=b029-t131c-pilot
#SBATCH --partition=serc
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023/t131c_planetscope/pilot-%j.out
# B029 T131c PlanetScope pilot (200 T128 pixels): submit/poll/download/extract planned orders. MAX_ORDERS limits the
# stage (0 = all). Resumable: orders already recorded in pilot/orders/ are not resubmitted. Key from
# ~/.config/planet/api_key via PL_API_KEY (never printed).
set -euo pipefail
REPO=/scratch/groups/dlobell/siddsach/agroforestree_experiments/SpeciesMapping
DATA=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023
ml python/3.12
(cd "$REPO" && git rev-parse HEAD) > $DATA/t131c_planetscope/code_commit_pilot_${SLURM_JOB_ID}.txt
export PL_API_KEY="$(cat "$HOME/.config/planet/api_key")"
python3 "$REPO/reproduction/b029_s2_reexport_20261023/t131c_planetscope.py" order $DATA/t131c_planetscope/pilot \
  --max-orders "${MAX_ORDERS:-0}" --concurrent 10
python3 "$REPO/reproduction/b029_s2_reexport_20261023/t131c_planetscope.py" summarize $DATA/t131c_planetscope/pilot

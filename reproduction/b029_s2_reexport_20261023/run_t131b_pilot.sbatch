#!/usr/bin/env bash
#SBATCH --job-name=b029-t131b-s1-pilot
#SBATCH --partition=serc
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023/t131b_s1_rtc/pilot-%j.out
# B029 T131b: Planetary Computer S1 RTC export for the 200 T128 pilot pixels, then comparison with the public S1 CSVs.
set -euo pipefail
REPO=/scratch/groups/dlobell/siddsach/agroforestree_experiments/SpeciesMapping
DATA=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023
CODE=$REPO/reproduction/b029_s2_reexport_20261023
ml python/3.12
cd "$CODE"
(cd "$REPO" && git rev-parse HEAD) > $DATA/t131b_s1_rtc/code_commit_pilot_${SLURM_JOB_ID}.txt
python3 mpc_export_s1_rtc.py $DATA/t128_pilot/pilot_pixels.csv $DATA/t131b_s1_rtc/pilot/export --read-workers 32
python3 compare_s1_pilot.py $DATA/t131b_s1_rtc/pilot/export $DATA/t128_pilot/pilot_pixels.csv \
  $DATA/t131b_s1_rtc/pilot/public_s1 $DATA/t131b_s1_rtc/pilot/comparison

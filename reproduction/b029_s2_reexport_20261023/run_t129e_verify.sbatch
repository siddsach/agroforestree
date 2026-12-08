#!/usr/bin/env bash
#SBATCH --job-name=b029-t129e-verify
#SBATCH --partition=serc
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023/t129e/verify-%j.out
# B029 T129e release verification: S2 (t129_ee_verify.py --export t129e/s2_ee_export) -> t129e/release_s2/;
# S1 (t131b_s1_verify.py) -> t129e/release_s1/; S1 vs historical public S1 at full scale (pilot criteria) ->
# t129e/release_s1/historical_comparison/.
set -euo pipefail
REPO=/scratch/groups/dlobell/siddsach/agroforestree_experiments/SpeciesMapping
DATA=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023
CODE=$REPO/reproduction/b029_s2_reexport_20261023
ml python/3.12
(cd "$REPO" && git rev-parse HEAD) > $DATA/t129e/code_commit_verify_${SLURM_JOB_ID}.txt
python3 $CODE/t129_ee_verify.py $DATA $DATA/t129e/release_s2 --export t129e/s2_ee_export
python3 $CODE/t131b_s1_verify.py $DATA t129e/s1_ee_export $DATA/t129e/release_s1
python3 $CODE/compare_s1_ee_pilot.py $DATA/t129e/s1_ee_export $DATA/inputs/pixels_b029_ee.csv \
  $DATA/t131/public_s1/public_s1.parquet $DATA/t129e/release_s1/historical_comparison

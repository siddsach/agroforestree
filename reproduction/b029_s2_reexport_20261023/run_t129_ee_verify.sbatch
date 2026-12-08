#!/usr/bin/env bash
#SBATCH --job-name=b029-t129-ee-verify
#SBATCH --partition=serc
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023/t129_ee_release/verify-%j.out
# B029 T129 (EE source) completeness check + T129c Cloud Score+ coverage + S2 release table (t129_ee_release/).
set -euo pipefail
REPO=/scratch/groups/dlobell/siddsach/agroforestree_experiments/SpeciesMapping
DATA=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023
ml python/3.12
(cd "$REPO" && git rev-parse HEAD) > $DATA/t129_ee_release/code_commit_verify_${SLURM_JOB_ID}.txt
python3 "$REPO/reproduction/b029_s2_reexport_20261023/t129_ee_verify.py" $DATA $DATA/t129_ee_release

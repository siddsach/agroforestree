#!/usr/bin/env bash
#SBATCH --job-name=b029-t131-audit
#SBATCH --partition=serc
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023/t131/audit-%j.out
# B029 T131: S1 and PlanetScope public-data audit -> t131/audit/.
set -euo pipefail
REPO=/scratch/groups/dlobell/siddsach/agroforestree_experiments/SpeciesMapping
DATA=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023
ml python/3.12
(cd "$REPO" && git rev-parse HEAD) > $DATA/t131/code_commit_audit_${SLURM_JOB_ID}.txt
python3 "$REPO/reproduction/b029_s2_reexport_20261023/t131_s1_ps_audit.py" $DATA $DATA/t131/audit_${SLURM_JOB_ID}  # per-job dir; t131/audit/ is a partial first attempt (job 49395045)

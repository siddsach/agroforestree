#!/usr/bin/env bash
#SBATCH --job-name=b029-t130-audit-t129e
#SBATCH --partition=serc
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023/t130/audit-t129e-%j.out
# B029 T130 rerun on the Earth Engine release (t129_ee_release/s2_ee_rows.parquet), public bundle + MPC cross-check
# -> t130/audit_ee_<jobid>/ (ledger + tables). The MPC-mode audit (49391520) stays in t130/audit/.
set -euo pipefail
REPO=/scratch/groups/dlobell/siddsach/agroforestree_experiments/SpeciesMapping
DATA=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023
ml python/3.12
(cd "$REPO" && git rev-parse HEAD) > $DATA/t130/code_commit_audit_t129e_${SLURM_JOB_ID}.txt
python3 "$REPO/reproduction/b029_s2_reexport_20261023/t130_s2_audit.py" $DATA $DATA/t130/audit_t129e_${SLURM_JOB_ID} --workers 8 --source ee --ee-table t129e/release_s2/s2_ee_rows.parquet

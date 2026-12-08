#!/usr/bin/env bash
#SBATCH --job-name=b029-mpc-pilot
#SBATCH --partition=serc
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023/t128_mpc_pilot/slurm-%j.out
# B029: Planetary Computer export of the 200 T128 pilot pixels, then comparison with the Earth Engine pilot.
# CPU only. Resumable: finished scenes are skipped on resubmission.
set -euo pipefail
REPO=/scratch/groups/dlobell/siddsach/agroforestree_experiments/SpeciesMapping
DATA=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023
CODE=$REPO/reproduction/b029_s2_reexport_20261023
ml python/3.12
cd "$DATA"
(cd "$REPO" && git rev-parse HEAD) > t128_mpc_pilot/code_commit_${SLURM_JOB_ID}.txt  # system git lacks -C
python3 "$CODE/mpc_export_s2_raw.py" t128_pilot/pilot_pixels.csv t128_mpc_pilot/export --read-workers 48
python3 "$CODE/compare_mpc_ee.py" t128_mpc_pilot/export t128_pilot/export t128_mpc_pilot/comparison

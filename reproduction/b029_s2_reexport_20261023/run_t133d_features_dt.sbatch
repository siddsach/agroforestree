#!/usr/bin/env bash
#SBATCH --job-name=b029-t133d-featdt
#SBATCH --partition=serc
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023/t133d/logs/featdt-%j.out
# B029 T133d: deterministic-tie (cs_cdf desc, then sys_index) featurization of the T129e release for seed-42
# train + val (no test pixels), and of the 3x3 export; centre variant must equal the release f4 exactly.
set -euo pipefail
REPO=/scratch/groups/dlobell/siddsach/agroforestree_experiments/SpeciesMapping
DATA=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023
SIF=/scratch/groups/dlobell/siddsach/data/speciesmapping_dmlr_recovery_dependencies_20260805/container/speciesmap_recovery_20260805.sif
MAN=/scratch/groups/dlobell/siddsach/data/speciesmapping_location_prior_20260818/manifests
CODE=$REPO/reproduction/b029_s2_reexport_20261023
(cd "$REPO" && git rev-parse HEAD) > $DATA/t133d/logs/code_commit_featdt_${SLURM_JOB_ID}.txt
ml python/3.12
python3 $CODE/t133_featurize.py $DATA $MAN $DATA/t133d/features_dt --source ee --ee-table t129e/release_s2/s2_ee_rows.parquet \
  --deterministic-ties --splits train val --workers 8
apptainer exec -B /scratch "$SIF" python -W ignore $CODE/t133d_featurize_3x3.py $DATA/t133d/s2_3x3_export \
  $DATA/t133d/s2_3x3_features_dt --workers 8 --deterministic-ties --check-f4 $DATA/t133d/features_dt/f4_semimonth.npz

#!/usr/bin/env bash
#SBATCH --job-name=b028-p1-tessera
#SBATCH --partition=serc
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/groups/dlobell/siddsach/data/agroforestree_outputs/b028_public_reproduction_20261021/logs/p1-tessera-%j.out
# B028 P1 input: TESSERA v1.0 2024 embeddings at the pool's release centres (geotessera 0.11.0, own venv).
set -euo pipefail
REPO=/scratch/groups/dlobell/siddsach/agroforestree_experiments/SpeciesMapping
O=/scratch/groups/dlobell/siddsach/data/agroforestree_outputs/b028_public_reproduction_20261021
(cd "$REPO" && git rev-parse HEAD) > $O/logs/p1-tessera-$SLURM_JOB_ID.commit
ml python/3.12
export PYTHONNOUSERSITE=1 XDG_CACHE_HOME=$SCRATCH/.cache
mkdir -p $O/inputs_v1/tessera
/home/groups/dlobell/siddsach/envs/speciesmapping_b028_tessera_py312/bin/python \
  $REPO/reproduction/b028_public_reproduction_20261021/tessera_embed.py \
  /scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023/t133e/pixels_pool.csv \
  $O/inputs_v1/tessera/tessera_v1.0_2024_pool.npz $O/tessera_tiles_$SLURM_JOB_ID

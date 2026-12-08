#!/usr/bin/env bash
#SBATCH --job-name=b028-p3-gsv
#SBATCH --partition=serc
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/groups/dlobell/siddsach/data/agroforestree_outputs/b028_public_reproduction_20261021/logs/p3-gsv-%j.out
# B028 P3: assemble the SHA256-manifested GSV image folder (create-only). OUT from the environment.
set -euo pipefail
REPO=/scratch/groups/dlobell/siddsach/agroforestree_experiments/SpeciesMapping
R=$REPO/reproduction/b028_public_reproduction_20261021
(cd "$REPO" && git rev-parse HEAD && git status --porcelain --untracked-files=no) > "$OUT.commit.txt"
"$R/env/py" "$R/assemble_gsv_images.py" "$VECTORS" "$OUT" --workers 16

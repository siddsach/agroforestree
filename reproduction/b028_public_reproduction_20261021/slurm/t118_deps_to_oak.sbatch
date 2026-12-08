#!/usr/bin/env bash
#SBATCH --job-name=b028-t118-deps-oak
#SBATCH --partition=serc
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/groups/dlobell/siddsach/data/agroforestree_outputs/b028_public_reproduction_20261021/logs/t118-deps-oak-%j.out
# B028 T118: durable Oak copy of every pinned dependency that lived only on purged scratch (create-only target),
# then a SHA256 manifest of source and target (must match file by file).
set -euo pipefail
S=/scratch/groups/dlobell/siddsach/data
DST=/oak/stanford/groups/dlobell/siddsach/speciesmapping/b028_dependencies_20261027
[ -e "$DST" ] && { echo "refusing: $DST exists"; exit 1; }
mkdir -p "$DST"
R=$S/speciesmapping_dmlr_recovery_dependencies_20260805
L=$S/agroforestree_outputs/location_prior_external_20260818
declare -A SRC=(
  [container]=$R/container
  [clip_lora_repo]=$R/external
  [bioclip2_dd1457e2]=$R/bioclip
  [bioclip_lora_weights]=$R/weights
  [recovery_manifests]=$R/manifests
  [location_prior_dependencies]=$L/dependencies
  [satclip_ckpt]=$S/speciesmapping_s2_reexport_20261023/t133d/deps
  [b026_sinr_external_adapt]=$L/runs/b026_core19_v1/sinr_coordinate/external_adapt
  [b026_satclip_external_adapt]=$L/runs/b026_core19_v1/satclip_bioclip/external_adapt
)
for k in "${!SRC[@]}"; do
  rsync -a "${SRC[$k]}/" "$DST/$k/"
  (cd "${SRC[$k]}" && find . -type f -print0 | sort -z | xargs -0 sha256sum) > "$DST/$k.source.sha256"
  (cd "$DST/$k" && find . -type f -print0 | sort -z | xargs -0 sha256sum) > "$DST/$k.target.sha256"
  cmp "$DST/$k.source.sha256" "$DST/$k.target.sha256" && echo "$k OK $(wc -l < $DST/$k.target.sha256) files"
done
du -sh "$DST"

#!/bin/bash
#SBATCH --job-name=may-repro-publish-oak
#SBATCH --partition=serc
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --output=%x_%j.out
# Durable copy of a reproduction campaign to Oak (create-only; refuses an existing destination).
# Kept: release/, protocol-v1/, pinned/, tables, logs, launch/, code tars, and per run everything except
# train/ checkpoints, plus the SELECTED checkpoint and the training logs/metrics. Writes SHA256SUMS of the copy.
# Usage: sbatch publish_oak.sbatch <campaign> <oak destination>
set -euo pipefail
C="$(realpath "$1")"; DST="$2"
[[ -e "$DST" ]] && { echo "refusing: $DST exists"; exit 3; }
mkdir -p "$DST.partial"; P="$DST.partial"
cd "$C"
rsync -a release protocol-v1 pinned launch logs code-*.tar code-*.tar.sha256 "$P/"
for t in table-*; do rsync -a "$t" "$P/"; done
for r in runs/*/seed*; do
  mkdir -p "$P/$r/train"
  rsync -a --exclude train "$r/" "$P/$r/"
  w=$(python3 -c "import json,sys;print(json.load(open('$r/selection.json'))['weights'])")
  rsync -a "$w" "$P/$r/train/"
  rsync -a --include='*.json' --include='*.txt' --include='*.log' --include='events.out.*' --include='last_checkpoint' \
        --include='*/' --exclude='*.pth' --exclude='*.pkl' --exclude='*' "$r/train/" "$P/$r/train/"
done
# COCO image folders are symlinks to release/geotiffs; make them relative so the copy is self-contained.
find "$P/protocol-v1" -type l -name images | while read -r l; do ln -sfn ../../../../release/geotiffs "$l"; done
[[ -z "$(find "$P" -xtype l)" ]] || { echo "broken symlinks in copy"; exit 4; }
(cd "$P" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
(cd "$P" && sha256sum --quiet --check SHA256SUMS) && echo "copy verified"
mv "$P" "$DST"
du -sh "$DST"; wc -l < "$DST/SHA256SUMS"; date

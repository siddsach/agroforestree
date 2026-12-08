#!/bin/bash
#SBATCH --job-name=may-repro-fetch
#SBATCH --partition=serc
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --output=%x_%j.out
# Usage: sbatch fetch_release.sbatch <code dir> <dest> <snapshot out> [pinned snapshot] [pinned SHA256SUMS]
set -euo pipefail
CODE="$1"; DEST="$2"; SNAP="$3"; PIN="${4:-}"; PSUMS="${5:-}"
hostname; date
if [[ -e "$DEST/SHA256SUMS" ]]; then echo "refusing: $DEST already fetched"; exit 3; fi
ARGS=(--snapshot-out "$SNAP" --dest "$DEST")
[[ -n "$PIN" ]] && ARGS+=(--pinned "$PIN")
[[ -n "$PSUMS" ]] && ARGS+=(--pinned-sums "$PSUMS")
python3 "$CODE/fetch_release.py" "${ARGS[@]}"
date; echo done

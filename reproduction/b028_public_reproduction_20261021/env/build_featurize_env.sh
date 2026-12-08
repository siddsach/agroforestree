#!/usr/bin/env bash
# Build the pinned B028 featurization environment (run inside a Slurm job, not on a login node).
# Usage: build_featurize_env.sh VENV_DIR   (Sherlock: $GROUP_HOME/siddsach/envs/speciesmapping_b028_featurize_py312)
set -euo pipefail
VENV=$1; HERE=$(cd "$(dirname "$0")" && pwd)
[ -e "$VENV" ] && { echo "refusing to reuse existing $VENV"; exit 1; }
ml purge >/dev/null 2>&1 || true; ml python/3.12 >/dev/null 2>&1 || true   # Sherlock; elsewhere: any CPython 3.12.1
python3.12 -c 'import sys; assert sys.version_info[:3] == (3, 12, 1), sys.version'
export PIP_CACHE_DIR=${SCRATCH:-/tmp}/.cache/pip PYTHONNOUSERSITE=1
python3.12 -m venv "$VENV"
if [ -f "$HERE/requirements-featurize.lock.txt" ]; then
  "$VENV/bin/pip" install --no-deps --require-hashes -r "$HERE/requirements-featurize.lock.txt"
else  # first build only: resolve from the .in pins and record the lock
  "$VENV/bin/pip" install -r "$HERE/requirements-featurize.in" --report "$VENV/pip_install_report.json"
fi
"$VENV/bin/pip" freeze --all > "$VENV/pip_freeze.txt"

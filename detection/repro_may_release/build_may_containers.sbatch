#!/bin/bash
#SBATCH --job-name=may-repro-build
#SBATCH --partition=serc
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=%x_%j.out
# Build the May-2026 TreeShift containers from siddsach/treeshift@<commit> (detectron.def, tree-shift.def).
# Changes (build-only): the Python 3.9 get-pip URL (bootstrap.pypa.io/get-pip.py dropped 3.9), and apt
# retries (Acquire::Retries 10) as the first %post line, because Ubuntu mirror fetches fail intermittently
# from Sherlock (2026-11-18: ~15% "Connection failed"). Package selection is unchanged. Fakeroot only.
# Usage: sbatch build_may_containers.sbatch <treeshift git dir> <commit> <oak out dir> <name: detectron|tree-shift>
set -euo pipefail
GITDIR="$1"; COMMIT="$2"; OUT="$3"; NAME="$4"
hostname; date
mkdir -p "$OUT"; [[ -e "$OUT/$NAME.sif" ]] && { echo "refusing to overwrite $OUT/$NAME.sif"; exit 1; }
module load system git/2.45.1
export APPTAINER_TMPDIR="$L_SCRATCH_JOB/tmp" APPTAINER_CACHEDIR="$L_SCRATCH_JOB/cache"
mkdir -p "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR" "$L_SCRATCH_JOB/ctx"
git -c safe.directory='*' -C "$GITDIR" archive "$COMMIT" | tar -x -C "$L_SCRATCH_JOB/ctx"
cd "$L_SCRATCH_JOB/ctx"
sed -e 's|https://bootstrap.pypa.io/get-pip.py|https://bootstrap.pypa.io/pip/3.9/get-pip.py|' \
    -e '0,/^%post/s|^%post.*|&\n    echo '"'"'Acquire::Retries "10";'"'"' > /etc/apt/apt.conf.d/80-retries|' "$NAME.def" > "$NAME.may.def"
diff "$NAME.def" "$NAME.may.def" || true
apptainer build --fakeroot "$L_SCRATCH_JOB/$NAME.sif" "$NAME.may.def"
apptainer test "$L_SCRATCH_JOB/$NAME.sif" || echo "WARNING: %test section failed or absent"
cp "$L_SCRATCH_JOB/$NAME.sif" "$OUT/$NAME.sif.partial" && mv "$OUT/$NAME.sif.partial" "$OUT/$NAME.sif"
(cd "$OUT" && sha256sum "$NAME.sif" > "$NAME.sif.sha256" && echo "$COMMIT" > "$NAME.source_commit")
cat "$OUT/$NAME.sif.sha256"; date

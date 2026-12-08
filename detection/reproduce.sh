#!/bin/bash
# One-click reproduction of the paper detection table on the published 2026-05-05 release.
# See detection/repro_may_release/PROTOCOL.md and detection/README_REPRO.md.
#
#   bash detection/reproduce.sh <campaign dir> [--models "frcnn mrcnn gdino pdetr_r50 pdetr_dinov3s"] [--seeds "0 1 2"]
#
# Submits a Slurm DAG (no supervisor process):
#   fetch (verify pinned listing + SHA256) -> protocol -> containers (locate+verify, or build)
#   -> per model one lane of runs, seeds chained 0 -> 1 -> 2 (lanes: frcnn 1 GPU, mrcnn 1, gdino 1,
#      pdetr_r50 3, pdetr_dinov3s 1 = at most 7 GPUs at once) -> table + independent recheck.
# Environment: REPRO_CONTAINERS (Oak image dir), REPRO_WEIGHTS (pretrained weights dir),
#              DINOV3_VITS_WEIGHTS (path to dinov3_vits16_pretrain_lvd1689m-08c60483.pth; gated, see README).
set -euo pipefail
CAMPAIGN="$(realpath -m "$1")"; shift
MODELS="frcnn mrcnn gdino pdetr_r50 pdetr_dinov3s"; SEEDS="0 1 2"
while [[ $# -gt 0 ]]; do case "$1" in --models) MODELS="$2"; shift 2;; --seeds) SEEDS="$2"; shift 2;; *) echo "unknown $1"; exit 2;; esac; done
HERE="$(cd "$(dirname "$0")" && pwd)"; RP="$HERE/repro_may_release"
REPO="$(git -C "$HERE" rev-parse --show-toplevel)"; COMMIT="$(git -C "$REPO" rev-parse HEAD)"
export REPRO_CONTAINERS="${REPRO_CONTAINERS:-/oak/stanford/groups/dlobell/siddsach/containers/may-release-repro-20261118}"
mkdir -p "$CAMPAIGN/logs" "$CAMPAIGN/pinned"
[[ -e "$CAMPAIGN/runs" ]] && { echo "refusing: $CAMPAIGN/runs exists (use a new campaign dir)"; exit 3; }
cd "$CAMPAIGN/logs"
log() { echo "$(date -Is) $*" | tee -a "$CAMPAIGN/launch_log.txt"; }
log "reproduce.sh at $REPO@$COMMIT models=[$MODELS] seeds=[$SEEDS]"

# frozen code archive of the vendored May code
git -C "$REPO" archive --format=tar -o "$CAMPAIGN/code-${COMMIT:0:12}.tar" "$COMMIT:detection/repro_may_release/code"
(cd "$CAMPAIGN" && sha256sum "code-${COMMIT:0:12}.tar" > "code-${COMMIT:0:12}.tar.sha256")
CODE_TAR="$CAMPAIGN/code-${COMMIT:0:12}.tar"

# 1. fetch + verify against the pinned listing and SHA256SUMS
F=$(sbatch --parsable "$RP/fetch_release.sbatch" "$RP" "$CAMPAIGN/release" "$CAMPAIGN/pinned/source_listing_live.json" \
      "$RP/pinned/source_listing_20261118.json" "$RP/pinned/release_SHA256SUMS")
log "fetch $F"
# 2. protocol (CPU)
P=$(sbatch --parsable --dependency=afterok:$F --job-name=may-repro-protocol --partition=serc --cpus-per-task=2 --mem=16G --time=02:00:00 \
      --wrap "set +u; source $HERE/experiments/reannotated/activate_runtime.sh; module load py-pyarrow/18.1.0_py312; set -u; python $RP/prepare_protocol_may.py --release $CAMPAIGN/release --out $CAMPAIGN/protocol-v1")
log "protocol $P"
# 3. containers: verify existing images, else build from May's defs at treeshift@0fc2763
DEP_DET=$P; DEP_TS=$P
for n in detectron tree-shift; do
  if [[ -f "$REPRO_CONTAINERS/$n.sif" ]] && (cd "$REPRO_CONTAINERS" && sha256sum --quiet --check "$n.sif.sha256") \
     && grep -q "$(cut -c1-64 "$REPRO_CONTAINERS/$n.sif.sha256")" "$RP/MANIFEST_SHA256.csv"; then
    log "container $n verified against manifest"
  else
    TS_GIT="${TREESHIFT_GIT:?set TREESHIFT_GIT to a clone of github.com/siddsach/treeshift to build $n.sif}"
    B=$(sbatch --parsable "$RP/build_may_containers.sbatch" "$TS_GIT" 0fc2763 "$REPRO_CONTAINERS" "$n"); log "build $n $B"
    [[ $n == detectron ]] && DEP_DET="$P:$B" || DEP_TS="$P:$B"
  fi
done
# 4. lanes
MEM24='GPU_MEM:24GB|GPU_MEM:32GB|GPU_MEM:40GB|GPU_MEM:48GB|GPU_MEM:80GB|GPU_MEM:141GB'; CC='GPU_CC:8.0|GPU_CC:8.6'
ALL=""
for m in $MODELS; do
  case $m in
    frcnn|mrcnn) opts=(--constraint="$MEM24"); dep=$DEP_DET ;;
    pdetr_r50) opts=(-G 3 --nodes=1 --cpus-per-task=12 --mem=96G --constraint="$CC"); dep=$DEP_TS ;;
    *) opts=(--constraint="$CC"); dep=$DEP_TS ;;
  esac
  prev=""
  for s in $SEEDS; do
    d="afterok:$dep"; [[ -n "$prev" ]] && d="afterok:$dep,afterany:$prev"
    j=$(sbatch --parsable --job-name="may-repro-$m-s$s" --time=36:00:00 "${opts[@]}" --dependency="$d" \
          "$RP/run_repro.sbatch" "$m" "$s" "$CAMPAIGN" "$CODE_TAR")
    log "run $m seed$s $j"; prev=$j; ALL="$ALL:$j"
  done
done
# 5. table + independent recheck. Models not run are listed as omitted, with a reason. Measured 2026-11-19: ~9 min table + ~5 min recheck per run, 1.5 GB.
OMIT=()
[[ " $MODELS " == *" pdetr_dinov3s "* ]] || OMIT=(--omit "pdetr_dinov3s=not run: DINOv3 ViT-S/16 LVD-1689M pretrained weights unavailable (gated on Hugging Face)")
TB=$(sbatch --parsable --dependency=afterany${ALL} --job-name=may-repro-table --partition=serc --cpus-per-task=2 --mem=16G --time=08:00:00 \
      --wrap "set +u; source $HERE/experiments/reannotated/activate_runtime.sh; set -u; python $RP/build_table.py --campaign $CAMPAIGN --out $CAMPAIGN/table --seeds $SEEDS $(printf "%q " "${OMIT[@]}") && python $RP/recheck.py --campaign $CAMPAIGN --table-dir $CAMPAIGN/table")
log "table+recheck $TB"
echo "Submitted. Follow $CAMPAIGN/launch_log.txt; results in $CAMPAIGN/table/summary.md and RECHECK.json"

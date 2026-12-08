#!/bin/bash
#SBATCH --job-name=may-repro
#SBATCH --partition=serc   # serc,gpu multi-partition requests sat PENDING Reason=None (2026-11-19)
#SBATCH -G 1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=36:00:00
#SBATCH --output=%x_%j.out
# One run of the May-release reproduction (PROTOCOL.md): May recipe, validation-only selection, single test pass.
#   sbatch [-G 3 for pdetr_r50] run_repro.sbatch <model: frcnn|mrcnn|gdino|pdetr_r50|pdetr_dinov3s> <seed> <campaign> <code tar>
set -euo pipefail
MODEL="$1"; SEED="$2"; CAMPAIGN="$3"; CODE_TAR="$4"
hostname; echo "job=$SLURM_JOB_ID model=$MODEL seed=$SEED"; date
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
CONTAINERS="${REPRO_CONTAINERS:-/oak/stanford/groups/dlobell/siddsach/containers/may-release-repro-20261118}"
WEIGHTS="${REPRO_WEIGHTS:-/oak/stanford/groups/dlobell/siddsach/containers/treeshift-detection-20261117/weights}"
PROTO="$CAMPAIGN/protocol-v1"; CFG=may_random_80_20
RUN="$CAMPAIGN/runs/$MODEL/seed$SEED"
# SELECT_ONLY=1: a finished training whose selection/test step crashed -> rerun selection + the single test pass only.
if [[ "${SELECT_ONLY:-0}" == 1 ]]; then
  [[ -d "$RUN/train" ]] || { echo "SELECT_ONLY: no $RUN/train"; exit 3; }
  [[ -e "$RUN/test" || -e "$RUN/val" || -e "$RUN/selection.json" ]] && { echo "SELECT_ONLY: refusing, selection/test outputs exist"; exit 3; }
elif [[ -e "$RUN/train" ]]; then echo "refusing to reuse $RUN/train"; exit 3; fi
mkdir -p "$RUN"; [[ "${SELECT_ONLY:-0}" == 1 ]] && mv "$RUN/code.txt" "$RUN/code.train.txt" 2>/dev/null || true
L="$L_SCRATCH_JOB"
(cd "$(dirname "$CODE_TAR")" && sha256sum --check --status "$(basename "$CODE_TAR").sha256")
mkdir -p "$L/code" "$L/geotiffs"; tar -xf "$CODE_TAR" -C "$L/code"; E="$L/code"
echo "code $CODE_TAR $(cut -c1-64 "$CODE_TAR.sha256")" | tee "$RUN/code.txt"
# images to node-local disk, verified against the pinned release SHA256SUMS
tar -C "$CAMPAIGN/release/geotiffs" -cf - . | tar -C "$L/geotiffs" -xf -
(cd "$L" && grep '  geotiffs/' "$CAMPAIGN/release/SHA256SUMS" | sha256sum --quiet --check) && echo "geotiffs verified" | tee -a "$RUN/code.txt"
mk() { mkdir -p "$L/$1/$CFG/$2/annotations"; cp "$3" "$L/$1/$CFG/$2/annotations/instances_$2.json"; ln -s "$L/geotiffs" "$L/$1/$CFG/$2/images"; }
mk coco train "$PROTO/coco/$CFG/train/annotations/instances_train.json"
mk coco val "$PROTO/coco/$CFG/val/annotations/instances_val.json"
mk coco_test val "$PROTO/coco_test/$CFG/id_test/annotations/instances_id_test.json"
mk coco_test id_test "$PROTO/coco_test/$CFG/id_test/annotations/instances_id_test.json"
VAL_GT="$L/coco/$CFG/val/annotations/instances_val.json"; TEST_GT="$L/coco_test/$CFG/id_test/annotations/instances_id_test.json"
export TORCH_HOME="${TORCH_HOME:-$SCRATCH/treeshift-torch-cache}" HF_HOME="${HF_HOME:-$SCRATCH/treeshift-hf-cache}"
for f in detectron.sif tree-shift.sif; do  # image hashes recorded at build
  [[ -f "$CONTAINERS/$f.sha256" ]] && (cd "$CONTAINERS" && sha256sum --quiet --check "$f.sha256") && echo "$f verified" | tee -a "$RUN/code.txt" || true
done
ctr() { local sif="$1"; shift
  apptainer exec --nv --pwd /workspace --bind "$L,$CAMPAIGN,$SCRATCH,$WEIGHTS" --bind "$E:/workspace" \
    --env "PYTHONPATH=/workspace" --env "TORCH_HOME=$TORCH_HOME" --env "HF_HOME=$HF_HOME" \
    --env "FVCORE_CACHE=$TORCH_HOME/fvcore" --env QT_QPA_PLATFORM=offscreen --env "TRITON_CACHE_DIR=$L/triton" \
    --env "LD_LIBRARY_PATH=/usr/local/lib/python3.9/dist-packages/PyQt5/Qt5/lib:${LD_LIBRARY_PATH:-}" \
    "$CONTAINERS/$sif" "$@"; }
SEL=(--train-dir "$RUN/train" --run-dir "$RUN" --val-gt "$VAL_GT" --test-gt "$TEST_GT" --images "$L/geotiffs" --size-bins "$PROTO/size_bins.json")
T0=$(date +%s)
train() { if [[ "${SELECT_ONLY:-0}" == 1 ]]; then echo "SELECT_ONLY: reusing $RUN/train" | tee -a "$RUN/timing.txt"; else ctr "$@"; fi; }
NG=${SLURM_GPUS_ON_NODE:-1}; PORT=$(( 29400 + SLURM_JOB_ID % 10000 ))
PDETR_COMMON=(--decoder_use_checkpoint --num_encoder_layers 6 --norm_type pre_norm --hidden_dim 256 --dim_feedforward 2048
  --nheads 8 --decoder_type global_rpe_decomp --decoder_rpe_type linear --decoder_rpe_hidden_dim 256 --two_stage
  --mixed_selection --with_box_refine --num_queries_one2one 300 --num_queries_one2many 300 --k_one2many 5 --add_transformer_encoder)
case "$MODEL" in
  frcnn|mrcnn)
    script=detectron_fastrcnn.py; arch=fastrcnn; extra=()
    [[ "$MODEL" == mrcnn ]] && { script=detectron_maskrcnn.py; arch=maskrcnn; extra=(--eval-mode distshift); }
    train detectron.sif python "$script" run --config "$CFG" --coco-dir "$L/coco" --train ${extra[@]+"${extra[@]}"} \
      --output-dir "$RUN/train" --batch-size 8 --max-iterations 67500 --learning-rate 0.005 --pretrained \
      --early-stopping-patience 5 --seed "$SEED"
    [[ "${SELECT_ONLY:-0}" == 1 ]] || echo "train_seconds $(( $(date +%s) - T0 ))" | tee -a "$RUN/timing.txt"
    ctr detectron.sif python repro/select_and_test.py --framework detectron --arch "$arch" "${SEL[@]}" ;;
  gdino)
    GW="$WEIGHTS/grounding_dino_swin-t_pretrain_obj365_goldg_grit9m_v3det_20231204_095047-b448804b.pth"
    train tree-shift.sif torchrun --standalone --nproc_per_node=1 --master_port=$PORT grounding_dino.py run --config "$CFG" \
      --coco-dir "$L/coco" --train --output-dir "$RUN/train" --batch-size 2 --epochs 20 --lr 0.00015 --num-workers 4 \
      --train-val-interval 2 --pretrained-weights "$GW" --seed "$SEED"
    [[ "${SELECT_ONLY:-0}" == 1 ]] || echo "train_seconds $(( $(date +%s) - T0 ))" | tee -a "$RUN/timing.txt"
    ctr tree-shift.sif python repro/select_and_test.py --framework gdino "${SEL[@]}" ;;
  pdetr_r50)
    train tree-shift.sif torchrun --standalone --nproc_per_node=$NG --master_port=$PORT plain_detr.py run --config "$CFG" \
      --coco-dir "$L/coco" --train --output-dir "$RUN/train" --batch-size 2 --epochs 50 --early_stop \
      --early_stop_patience 5 --early_stop_min_epochs 10 --early_stop_min_delta 0.0 --seed "$SEED" \
      --backbone resnet50 --num_feature_levels 1 --proposal_feature_levels 3 --proposal_in_stride 32 \
      --proposal_tgt_strides 8 16 32 "${PDETR_COMMON[@]}"
    [[ "${SELECT_ONLY:-0}" == 1 ]] || echo "train_seconds $(( $(date +%s) - T0 ))" | tee -a "$RUN/timing.txt"
    ctr tree-shift.sif python repro/select_and_test.py --framework plaindetr "${SEL[@]}" --coco-root "$L/coco" --coco-test-root "$L/coco_test" ;;
  pdetr_dinov3s)
    DW="${DINOV3_VITS_WEIGHTS:?set DINOV3_VITS_WEIGHTS to dinov3_vits16_pretrain_lvd1689m-08c60483.pth}"
    train tree-shift.sif torchrun --standalone --nproc_per_node=1 --master_port=$PORT plain_detr.py run --config "$CFG" \
      --coco-dir "$L/coco" --train --output-dir "$RUN/train" --batch-size 2 --epochs 40 --seed "$SEED" \
      --backbone dinov3 --dinov3_repo /opt/dinov3 --dinov3_model dinov3_vits16 --dinov3_weights "$DW" \
      --layers_to_use 3 6 9 11 --num_feature_levels 1 --proposal_feature_levels 1 --proposal_in_stride 16 \
      --proposal_tgt_strides 16 --n_windows_sqrt 3 "${PDETR_COMMON[@]}"
    [[ "${SELECT_ONLY:-0}" == 1 ]] || echo "train_seconds $(( $(date +%s) - T0 ))" | tee -a "$RUN/timing.txt"
    ctr tree-shift.sif python repro/select_and_test.py --framework plaindetr "${SEL[@]}" --coco-root "$L/coco" --coco-test-root "$L/coco_test" ;;
  *) echo "unknown model"; exit 2 ;;
esac
echo "total_seconds $(( $(date +%s) - T0 ))" | tee -a "$RUN/timing.txt"
touch "$RUN/COMPLETE"; date

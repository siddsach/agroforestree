#!/usr/bin/env python3
"""Compute state-balanced detection metrics from raw predictions."""

import argparse
import contextlib
import csv
import io
import json
import math
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


REPO_ROOT = Path("/scratch/groups/dlobell/siddsach/treeshift")
DEFAULT_COCO = REPO_ROOT / "coco_export_dedup_exact_bbox/india_random_80_20/val/annotations/instances_val.json"
DEFAULT_METADATA = Path("/scratch/groups/dlobell/aadityan/dataset/metadata.csv")
DEFAULT_OUT = REPO_ROOT / "analysis_outputs/detection_state_balanced_20260511_final_dedup_t03"

FINAL_MODELS = {
    "Faster R-CNN": {
        "short": "FRCNN",
        "predictions": REPO_ROOT / "outputs_corrected/detection_eval_v3_dedup_t03_best/fastrcnn_pretrained_india_random_80_20_23870600_best_t03/eval_val/coco_instances_results.json",
    },
    "Mask R-CNN": {
        "short": "Mask",
        "predictions": REPO_ROOT / "outputs_corrected/detection_eval_v3_dedup_t03_best/maskrcnn_pretrained_india_random_80_20_23870601_best_t03/eval_val/coco_instances_results.json",
    },
    "GroundingDINO": {
        "short": "GDINO",
        "predictions": REPO_ROOT / "outputs_corrected/detection_eval_v3_dedup_t03_best/grounding_dino_fixed_india_random_80_20_1gpu20ep_24510134_best_dedup_t03/eval_val/coco_dt_results.json",
    },
    "Plain-DETR": {
        "short": "DETR_RN_q300",
        "predictions": REPO_ROOT / "outputs_corrected/detection_eval_v3_dedup_t03_best/plaindetr_resnet_india_random_80_20_q300_o2m300_k5_24394614_1_checkpoint_best_t03/eval_val/coco_dt_results.json",
    },
    "Plain-DETR + DINOv3": {
        "short": "DETR_DINOv3_q300",
        "predictions": REPO_ROOT / "outputs_corrected/detection_eval_v3_dedup_t03_best/plaindetr_dinov3_india_random_80_20_q300_o2m300_k5_1gpu40ep_24394615_1_checkpoint0027_t03/eval_val/coco_dt_results.json",
    },
}


def basename(path):
    return Path(path).name


def load_metadata(path):
    out = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            out[basename(row["filename"])] = row
    return out


def stratum_for_image(image, metadata):
    name = basename(image["file_name"])
    meta = metadata.get(name, {})
    state = meta.get("state") or image.get("state") or "(blank)"
    return state, state, "", "state"


def iou_xywh(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1 = max(ax, bx)
    y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def pearson_r2(xs, ys):
    if len(xs) < 2:
        return None
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx == 0 or vy == 0:
        return None
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return (cov / math.sqrt(vx * vy)) ** 2


def summarize_tree_metrics(image_ids, gt_by_image, pred_by_image, threshold, iou_threshold):
    tp = fp = fn = 0
    crown_sq = []
    geo_sq = []
    n_gt = []
    n_pred = []
    for image_id in image_ids:
        gt_boxes = gt_by_image.get(image_id, [])
        pred_boxes = [
            p["bbox"] for p in sorted(
                pred_by_image.get(image_id, []),
                key=lambda item: item.get("score", 0.0),
                reverse=True,
            )
            if p.get("score", 0.0) >= threshold
        ]
        n_gt.append(len(gt_boxes))
        n_pred.append(len(pred_boxes))
        matched_gt = set()
        for pred_box in pred_boxes:
            best_iou = 0.0
            best_gi = -1
            for gi, gt_box in enumerate(gt_boxes):
                if gi in matched_gt:
                    continue
                cur_iou = iou_xywh(pred_box, gt_box)
                if cur_iou > best_iou:
                    best_iou = cur_iou
                    best_gi = gi
            if best_iou >= iou_threshold and best_gi >= 0:
                matched_gt.add(best_gi)
                tp += 1
                gt_box = gt_boxes[best_gi]
                crown_sq.append((pred_box[2] - gt_box[2]) ** 2)
                gt_cx = gt_box[0] + gt_box[2] / 2.0
                gt_cy = gt_box[1] + gt_box[3] / 2.0
                pd_cx = pred_box[0] + pred_box[2] / 2.0
                pd_cy = pred_box[1] + pred_box[3] / 2.0
                geo_sq.append((pd_cx - gt_cx) ** 2 + (pd_cy - gt_cy) ** 2)
            else:
                fp += 1
        fn += len(gt_boxes) - len(matched_gt)

    errors = [p - g for p, g in zip(n_pred, n_gt)]
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "n_gt": sum(n_gt),
        "n_pred": sum(n_pred),
        "mean_n_gt": sum(n_gt) / len(n_gt) if n_gt else None,
        "mean_n_pred": sum(n_pred) / len(n_pred) if n_pred else None,
        "precision": tp / (tp + fp) if (tp + fp) else None,
        "recall": tp / (tp + fn) if (tp + fn) else None,
        "count_r2": pearson_r2(n_gt, n_pred),
        "count_mae": sum(abs(e) for e in errors) / len(errors) if errors else None,
        "count_bias": sum(errors) / len(errors) if errors else None,
        "crown_rmse_px": math.sqrt(sum(crown_sq) / len(crown_sq)) if crown_sq else None,
        "geo_rmse_px": math.sqrt(sum(geo_sq) / len(geo_sq)) if geo_sq else None,
        "n_matched": len(crown_sq),
    }


def load_predictions(path):
    preds = json.loads(path.read_text())
    normalized_preds = []
    by_image = defaultdict(list)
    for pred in preds:
        normalized = dict(pred)
        normalized["category_id"] = 1
        normalized_preds.append(normalized)
        by_image[int(pred["image_id"])].append({
            "bbox": [float(v) for v in pred["bbox"]],
            "score": float(pred.get("score", 0.0)),
            "category_id": 1,
        })
    return normalized_preds, by_image


def ap50_for_images(coco_gt, coco_dt, image_ids):
    if not image_ids:
        return None
    evaluator = COCOeval(coco_gt, coco_dt, "bbox")
    evaluator.params.imgIds = list(image_ids)
    evaluator.params.catIds = [1]
    evaluator.params.maxDets = [1, 10, 100]
    with contextlib.redirect_stdout(io.StringIO()):
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    value = float(evaluator.stats[1])
    return None if value < 0 else value * 100.0


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def fmt(value):
    if value is None:
        return ""
    if isinstance(value, float):
        return "%.6f" % value
    return value


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: fmt(v) for k, v in row.items()})


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--coco", type=Path, default=DEFAULT_COCO)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--score-threshold", type=float, default=0.3)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--min-state-n", "--min-stratum-n", dest="min_state_n", type=int, default=10)
    return parser.parse_args()


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    metadata = load_metadata(args.metadata)
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO(str(args.coco))
    coco_data = json.loads(args.coco.read_text())

    gt_by_image = defaultdict(list)
    for ann in coco_data["annotations"]:
        gt_by_image[int(ann["image_id"])].append([float(v) for v in ann["bbox"]])

    strata = {}
    image_to_stratum = {}
    for image in coco_data["images"]:
        image_id = int(image["id"])
        key, state, zone, stratum_type = stratum_for_image(image, metadata)
        image_to_stratum[image_id] = key
        if key not in strata:
            strata[key] = {
                "stratum": key,
                "state": state,
                "zone": zone,
                "stratum_type": stratum_type,
                "image_ids": [],
            }
        strata[key]["image_ids"].append(image_id)

    stratum_rows = []
    balanced_rows = []
    for model_name, cfg in FINAL_MODELS.items():
        raw_preds, pred_by_image = load_predictions(cfg["predictions"])
        with contextlib.redirect_stdout(io.StringIO()):
            coco_dt = coco_gt.loadRes(raw_preds)

        model_stratum_rows = []
        for key in sorted(strata):
            item = strata[key]
            image_ids = item["image_ids"]
            tree = summarize_tree_metrics(
                image_ids,
                gt_by_image,
                pred_by_image,
                args.score_threshold,
                args.iou_threshold,
            )
            row = {
                "model": model_name,
                "model_key": cfg["short"],
                "stratum": key,
                "state": item["state"],
                "zone": item["zone"],
                "stratum_type": item["stratum_type"],
                "n_images": len(image_ids),
                "AP50": ap50_for_images(coco_gt, coco_dt, image_ids),
            }
            row.update(tree)
            model_stratum_rows.append(row)
            stratum_rows.append(row)

        for agg_name, min_n in [("state_macro_all", 1), ("state_macro_n_ge_%d" % args.min_state_n, args.min_state_n)]:
            subset = [r for r in model_stratum_rows if int(r["n_images"]) >= min_n]
            balanced_rows.append({
                "model": model_name,
                "model_key": cfg["short"],
                "aggregation": agg_name,
                "n_strata": len(subset),
                "n_images_total": sum(int(r["n_images"]) for r in subset),
                "AP50": mean([r["AP50"] for r in subset]),
                "precision": mean([r["precision"] for r in subset]),
                "recall": mean([r["recall"] for r in subset]),
                "count_r2": mean([r["count_r2"] for r in subset]),
                "count_mae": mean([r["count_mae"] for r in subset]),
                "count_bias": mean([r["count_bias"] for r in subset]),
                "crown_rmse_px": mean([r["crown_rmse_px"] for r in subset]),
                "geo_rmse_px": mean([r["geo_rmse_px"] for r in subset]),
                "score_threshold": args.score_threshold,
                "iou_threshold": args.iou_threshold,
            })

    inventory_rows = []
    for key in sorted(strata):
        item = strata[key]
        inventory_rows.append({
            "stratum": key,
            "state": item["state"],
            "zone": item["zone"],
            "stratum_type": item["stratum_type"],
            "n_images": len(item["image_ids"]),
            "n_gt": sum(len(gt_by_image[i]) for i in item["image_ids"]),
        })

    write_csv(args.out_dir / "state_inventory.csv", inventory_rows)
    write_csv(args.out_dir / "state_model_metrics.csv", stratum_rows)
    write_csv(args.out_dir / "state_balanced_overall_metrics.csv", balanced_rows)

    manifest = {
        "definition": "State-balanced India metrics: compute each metric within each state, then macro-average across states so every state receives equal weight.",
        "score_threshold": args.score_threshold,
        "iou_threshold": args.iou_threshold,
        "balanced_aggregations": [
            "state_macro_all: unweighted mean over all observed states",
            "state_macro_n_ge_%d: unweighted mean over states with at least %d images" % (args.min_state_n, args.min_state_n),
        ],
        "coco_annotations": str(args.coco),
        "metadata": str(args.metadata),
        "models": {name: str(cfg["predictions"]) for name, cfg in FINAL_MODELS.items()},
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("Wrote state-balanced metrics to %s" % args.out_dir)


if __name__ == "__main__":
    main()

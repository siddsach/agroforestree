#!/usr/bin/env python3
"""Write raw COCO-results predictions (top 400 per chip, no score floor) for one checkpoint.

  detectron  (detectron.sif):  --arch fastrcnn|maskrcnn --weights model_XXXX.pth
  plaindetr  (module runtime): --weights checkpointNNNN.pth (training args are read from it)
  gdino      (tree-shift.sif): --weights epoch_N.pth / best_*.pth

Boxes are clipped to the image and zero-area boxes dropped (same rule as
benchmark/train_dinov3.py). Test-time settings are otherwise the recipe's own.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

EXPERIMENTS = Path(__file__).resolve().parents[1]
MAX_DETS = 400


def clip_xyxy_to_records(image_id, boxes, scores, width, height, out):
    order = np.argsort(-scores, kind="stable")[:MAX_DETS]
    for k in order:
        x1, y1, x2, y2 = [float(v) for v in boxes[k]]
        x1, x2 = max(0.0, min(width, x1)), max(0.0, min(width, x2))
        y1, y2 = max(0.0, min(height, y1)), max(0.0, min(height, y2))
        if x2 <= x1 or y2 <= y1:
            continue
        out.append({"image_id": int(image_id), "category_id": 1, "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "score": float(scores[k])})


def run_detectron(a, images):
    import cv2
    import torch
    from detectron2.config import get_cfg
    from detectron2.engine import DefaultPredictor
    from detectron2 import model_zoo
    rel = {"fastrcnn": "COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml",
           "maskrcnn": "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"}[a.arch]
    local = EXPERIMENTS / "detectron2" / "configs" / rel  # path the training scripts use
    cfg = get_cfg()
    cfg.merge_from_file(str(local) if local.exists() else model_zoo.get_config_file(rel))
    cfg.MODEL.WEIGHTS = a.weights
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = 1
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.0
    cfg.TEST.DETECTIONS_PER_IMAGE = MAX_DETS
    if a.arch == "maskrcnn":
        cfg.INPUT.MASK_FORMAT = "bitmask"
    cfg.MODEL.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    predictor = DefaultPredictor(cfg)
    out = []
    for im in images:
        img = cv2.imread(str(Path(a.images) / im["file_name"]))
        inst = predictor(img)["instances"].to("cpu")
        clip_xyxy_to_records(im["id"], inst.pred_boxes.tensor.numpy(), inst.scores.numpy(),
                             im["width"], im["height"], out)
    return out, {"config": rel, "SCORE_THRESH_TEST": 0.0, "DETECTIONS_PER_IMAGE": MAX_DETS,
                 "MIN_SIZE_TEST": cfg.INPUT.MIN_SIZE_TEST}


def run_plaindetr(a, images):
    import torch
    sys.path.insert(0, str(EXPERIMENTS / "Plain-DETR"))
    from models import build_model
    from datasets import build_dataset
    import util.misc as utils
    ckpt = torch.load(a.weights, map_location="cpu", weights_only=False)
    args = ckpt["args"]
    args.hf_coco_dir = a.coco_root
    args.hf_coco_config = a.config
    args.distributed = False
    args.device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, post = build_model(args)
    missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
    if missing or unexpected:
        raise RuntimeError(f"checkpoint mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
    model.num_queries = model.num_queries_one2one
    model.transformer.two_stage_num_proposals = model.num_queries
    model.to(args.device).eval()
    dataset = build_dataset(image_set=a.split, args=args)
    wanted = {im["id"]: im for im in images}
    loader = torch.utils.data.DataLoader(dataset, batch_size=4, shuffle=False, collate_fn=utils.collate_fn,
                                         num_workers=min(4, os.cpu_count() or 1))
    out, seen = [], set()
    with torch.no_grad():
        for samples, targets in loader:
            outputs = model(samples.to(args.device))
            orig = torch.stack([t["orig_size"] for t in targets]).to(args.device)
            if getattr(args, "reparam", False):
                size = torch.stack([t["size"] for t in targets]).to(args.device)
                res = post["bbox"](outputs, size, orig)
            else:
                res = post["bbox"](outputs, orig)
            for t, r in zip(targets, res):
                iid = int(t["image_id"])
                im = wanted[iid]
                seen.add(iid)
                clip_xyxy_to_records(iid, r["boxes"].cpu().numpy(), r["scores"].cpu().numpy(),
                                     im["width"], im["height"], out)
    if seen != set(wanted):
        raise RuntimeError("dataset images differ from the annotation file")
    return out, {"epoch": ckpt.get("epoch"), "num_queries_one2one": args.num_queries_one2one,
                 "topk": getattr(args, "topk", None), "backbone": args.backbone, "seed": getattr(args, "seed", None)}


def run_gdino(a, images):
    from mmengine.config import Config
    from mmdet.apis import DetInferencer
    cfg = Config.fromfile(str(EXPERIMENTS / "configs" / "mm_grounding_dino_tree.py"))
    cfg.model.test_cfg.max_per_img = MAX_DETS
    inferencer = DetInferencer(model=cfg, weights=a.weights, device="cuda")
    out = []
    for im in images:
        res = inferencer(str(Path(a.images) / im["file_name"]), texts="tree", custom_entities=True,
                         pred_score_thr=0.0, return_datasamples=False, no_save_vis=True)["predictions"][0]
        boxes = np.asarray(res["bboxes"], float).reshape(-1, 4)
        scores = np.asarray(res["scores"], float).reshape(-1)
        clip_xyxy_to_records(im["id"], boxes, scores, im["width"], im["height"], out)
    return out, {"max_per_img": MAX_DETS, "text": "tree"}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("framework", choices=("detectron", "plaindetr", "gdino"))
    p.add_argument("--weights", required=True)
    p.add_argument("--gt", required=True, help="COCO annotation JSON defining the images to predict")
    p.add_argument("--images", help="image directory (detectron, gdino)")
    p.add_argument("--arch", choices=("fastrcnn", "maskrcnn"))
    p.add_argument("--coco-root", help="plaindetr: hf_coco_dir")
    p.add_argument("--config", default="may_random_80_20", help="plaindetr: hf_coco_config")
    p.add_argument("--split", default="val", help="plaindetr: image_set under <coco-root>/<config>")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    if Path(a.out).exists():
        raise FileExistsError(a.out)
    images = json.loads(Path(a.gt).read_text())["images"]
    t0 = time.time()
    preds, info = {"detectron": run_detectron, "plaindetr": run_plaindetr, "gdino": run_gdino}[a.framework](a, images)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out + ".partial", "w") as f:
        json.dump(preds, f)
    os.replace(a.out + ".partial", a.out)
    meta = {"framework": a.framework, "weights": os.path.abspath(a.weights), "gt": os.path.abspath(a.gt),
            "n_images": len(images), "n_predictions": len(preds), "max_dets": MAX_DETS,
            "seconds": round(time.time() - t0, 1), **info}
    with open(a.out.replace(".json", "") + ".meta.json", "x") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(meta))


if __name__ == "__main__":
    main()

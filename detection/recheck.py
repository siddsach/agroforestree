#!/usr/bin/env python3
"""Independent recheck of the reproduction table (PROTOCOL.md section 5).

Recomputes, from each run's saved test predictions and the frozen GT, every number in runs_long.csv that the
paper table uses, with plain pycocotools and a separately written greedy matcher. It does NOT import
code/repro/score.py or May's detection_state_balanced_metrics.py. Exit 1 on any |difference| > 1e-6.
"""
import argparse
import contextlib
import csv
import io
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

TOL = 1e-6
GSD = 0.5


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    u = a[2] * a[3] + b[2] * b[3] - inter
    return inter / u if u > 0 else 0.0


def tree(ids, gt, pred, thr):
    tp = fp = fn = 0
    cw, cg, ng, npd = [], [], [], []
    for i in ids:
        g = gt.get(i, [])
        ps = [p["bbox"] for p in sorted(pred.get(i, []), key=lambda p: p["score"], reverse=True) if p["score"] >= thr]
        ng.append(len(g)); npd.append(len(ps))
        used = set()
        for pb in ps:
            best, bj = 0.0, -1
            for j, gb in enumerate(g):
                if j in used:
                    continue
                v = iou(pb, gb)
                if v > best:
                    best, bj = v, j
            if bj >= 0 and best >= 0.5:
                used.add(bj); tp += 1
                cw.append((pb[2] - g[bj][2]) ** 2)
                cg.append(((pb[0] + pb[2] / 2) - (g[bj][0] + g[bj][2] / 2)) ** 2 + ((pb[1] + pb[3] / 2) - (g[bj][1] + g[bj][3] / 2)) ** 2)
            else:
                fp += 1
        fn += len(g) - len(used)
    x, y = np.array(ng, float), np.array(npd, float)
    r2 = None
    if len(x) > 1 and x.std() > 0 and y.std() > 0:
        r2 = float(np.corrcoef(x, y)[0, 1] ** 2)
    e = y - x
    return {"precision": tp / (tp + fp) if tp + fp else None, "recall": tp / (tp + fn) if tp + fn else None,
            "count_r2": r2, "count_mae": float(np.abs(e).mean()), "count_bias": float(e.mean()),
            "crown_rmse_m": math.sqrt(sum(cw) / len(cw)) * GSD if cw else None,
            "geo_rmse_m": math.sqrt(sum(cg) / len(cg)) * GSD if cg else None}


def ap50(cg, dt, ids):
    E = COCOeval(cg, dt, "bbox")
    E.params.imgIds, E.params.catIds, E.params.maxDets = list(ids), [1], [1, 10, 100]
    with contextlib.redirect_stdout(io.StringIO()):
        E.evaluate(); E.accumulate(); E.summarize()
    return None if E.stats[1] < 0 else float(E.stats[1])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--campaign", required=True, type=Path)
    p.add_argument("--table-dir", required=True, type=Path)
    a = p.parse_args()
    gtp = a.campaign / "protocol-v1/coco_test/may_random_80_20/id_test/annotations/instances_id_test.json"
    with contextlib.redirect_stdout(io.StringIO()):
        cg = COCO(str(gtp))
    data = json.loads(gtp.read_text())
    gt = defaultdict(list)
    for x in data["annotations"]:
        gt[x["image_id"]].append([float(v) for v in x["bbox"]])
    states = defaultdict(list)
    for im in data["images"]:
        states[im.get("state") or "(blank)"].append(im["id"])
    elig = [s for s, ids in states.items() if len(ids) >= 10]
    key_of = {"Faster R-CNN": "frcnn", "Mask R-CNN": "mrcnn", "Grounding DINO": "gdino",
              "Plain-DETR (ResNet-50, 300 q)": "pdetr_r50", "Plain-DETR + DINOv3 ViT-S (300 q)": "pdetr_dinov3s"}
    bad, checked = [], 0
    rows = list(csv.DictReader(open(a.table_dir / "runs_long.csv")))
    for row in rows:
        run = a.campaign / "runs" / key_of[row["model"]] / f"seed{row['seed']}"
        preds = json.loads((run / "test/predictions.json").read_text())
        pb = defaultdict(list)
        for q in preds:
            pb[int(q["image_id"])].append({"bbox": [float(v) for v in q["bbox"]], "score": float(q["score"])})
        res = [dict(q, category_id=1) for q in preds]
        with contextlib.redirect_stdout(io.StringIO()):
            dt = cg.loadRes(res)
        for tag, thr in (("sel", float(row["threshold"])), ("t030", 0.3)):
            per = {s: dict(tree(states[s], gt, pb, thr), AP50=ap50(cg, dt, states[s])) for s in elig}
            pooled = dict(tree([im["id"] for im in data["images"]], gt, pb, thr), AP50=ap50(cg, dt, [im["id"] for im in data["images"]]))
            for k in ("AP50", "precision", "recall", "count_r2", "count_mae", "count_bias", "crown_rmse_m", "geo_rmse_m"):
                vals = [per[s][k] for s in elig if per[s][k] is not None]
                mine = {"state": sum(vals) / len(vals) if vals else None, "pooled": pooled[k]}
                for scope in ("state", "pooled"):
                    col = f"{scope}_{k}_{tag}"
                    theirs = row.get(col)
                    checked += 1
                    if theirs in (None, "") and mine[scope] is None:
                        continue
                    if theirs in (None, "") or mine[scope] is None or abs(float(theirs) - mine[scope]) > TOL:
                        bad.append((row["model"], row["seed"], col, theirs, mine[scope]))
    report = {"runs": len(rows), "numbers_checked": checked, "mismatches": len(bad), "tolerance": TOL, "examples": bad[:20]}
    (a.table_dir / "RECHECK.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report, indent=1, default=str))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

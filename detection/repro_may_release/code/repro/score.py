#!/usr/bin/env python3
"""Common scorer for the reannotated detection rerun.

Paper-table metrics reproduce recovered_20260511/detection_state_balanced_metrics.py:
greedy score-ordered matching of thresholded detections to unmatched GT at IoU >= 0.5,
precision/recall, count R^2 = squared Pearson of per-image counts, count MAE/bias, crown
RMSE = RMSE of matched box widths, state-balanced = unweighted mean over states with
>= min_state_n images, per-state AP50 from COCOeval restricted to that state's images.

Greedy matching processes detections in descending score order and never revisits a
choice, so the matching for any threshold t is the prefix of the full matching with
score >= t. One pass per image therefore serves every threshold.
"""
import argparse
import contextlib
import csv
import io
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

IOU_THRESHOLD = 0.5
THRESHOLD_GRID = [round(0.05 * k, 2) for k in range(1, 20)]
MAX_DETS = [1, 100, 400]


def read_json(path):
    return json.loads(Path(path).read_text())


def load_gt(path):
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(str(path))
    return coco


def load_predictions(path, gt):
    preds = read_json(path)
    valid = set(gt.getImgIds())
    out = []
    for p in preds:
        if int(p["image_id"]) not in valid:
            raise ValueError(f"prediction for unknown image {p['image_id']}")
        x, y, w, h = [float(v) for v in p["bbox"]]
        if not (w > 0 and h > 0 and all(math.isfinite(v) for v in (x, y, w, h))):
            continue
        out.append({"image_id": int(p["image_id"]), "category_id": 1, "bbox": [x, y, w, h],
                    "score": float(p["score"])})
    return out


def iou_matrix(pred, gt):
    """pred [P,4], gt [G,4] in xywh -> IoU [P,G] (same formula as shared_utils._compute_iou)."""
    px1, py1, pw, ph = pred.T
    gx1, gy1, gw, gh = gt.T
    ix1 = np.maximum(px1[:, None], gx1[None])
    iy1 = np.maximum(py1[:, None], gy1[None])
    ix2 = np.minimum((px1 + pw)[:, None], (gx1 + gw)[None])
    iy2 = np.minimum((py1 + ph)[:, None], (gy1 + gh)[None])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    union = (pw * ph)[:, None] + (gw * gh)[None] - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1), 0.0)


def greedy_match(pred_boxes, gt_boxes):
    """Return, per prediction in the given (score-descending) order, matched GT index or -1."""
    P, G = len(pred_boxes), len(gt_boxes)
    match = np.full(P, -1, dtype=np.int64)
    if P == 0 or G == 0:
        return match
    iou = iou_matrix(np.asarray(pred_boxes, float), np.asarray(gt_boxes, float))
    free = np.ones(G, dtype=bool)
    for i in range(P):
        row = np.where(free, iou[i], -1.0)
        j = int(np.argmax(row))  # first maximum, as the strict '>' loop in the original
        if row[j] > 0 and row[j] >= IOU_THRESHOLD:
            match[i] = j
            free[j] = False
    return match


class Matched:
    """Per-image greedy matching over all detections, reusable for every threshold."""

    def __init__(self, gt, preds, size_boundaries=None):
        self.gt = gt
        self.image_ids = sorted(gt.getImgIds())
        by_image = defaultdict(list)
        for p in preds:
            by_image[p["image_id"]].append(p)
        self.rows = {}
        for iid in self.image_ids:
            anns = gt.loadAnns(gt.getAnnIds(imgIds=[iid]))
            gt_boxes = np.asarray([a["bbox"] for a in anns], float).reshape(-1, 4)
            gt_area = np.asarray([a["area"] for a in anns], float)
            ps = sorted(by_image.get(iid, []), key=lambda p: p["score"], reverse=True)
            pb = np.asarray([p["bbox"] for p in ps], float).reshape(-1, 4)
            sc = np.asarray([p["score"] for p in ps], float)
            m = greedy_match(pb, gt_boxes)
            gbin = np.zeros(len(anns), dtype=np.int64)
            if size_boundaries is not None:
                a1, a2 = size_boundaries
                gbin = np.where(gt_area < a1, 0, np.where(gt_area < a2, 1, 2))
            self.rows[iid] = dict(gt=gt_boxes, gbin=gbin, pred=pb, score=sc, match=m)

    def tree_metrics(self, image_ids, threshold, gsd):
        tp = fp = fn = 0
        crown_sq, geo_sq, n_gt, n_pred = [], [], [], []
        bin_tp = np.zeros(3, int)
        bin_n = np.zeros(3, int)
        bin_crown = [[], [], []]
        per_image = []
        for iid in image_ids:
            r = self.rows[iid]
            keep = r["score"] >= threshold
            m = r["match"][keep]
            pb = r["pred"][keep]
            hit = m >= 0
            t = int(hit.sum())
            f = int(len(m) - t)
            g = len(r["gt"])
            tp += t
            fp += f
            fn += g - t
            n_gt.append(g)
            n_pred.append(len(m))
            if t:
                gm = r["gt"][m[hit]]
                pm = pb[hit]
                dw = pm[:, 2] - gm[:, 2]
                crown_sq.extend((dw ** 2).tolist())
                dc = (pm[:, :2] + pm[:, 2:] / 2) - (gm[:, :2] + gm[:, 2:] / 2)
                geo_sq.extend((dc ** 2).sum(1).tolist())
                bins = r["gbin"][m[hit]]
                for b in range(3):
                    sel = bins == b
                    bin_tp[b] += int(sel.sum())
                    bin_crown[b].extend((dw[sel] ** 2).tolist())
            for b in range(3):
                bin_n[b] += int((r["gbin"] == b).sum())
            per_image.append({"image_id": iid, "n_gt": g, "n_pred": len(m), "tp": t, "fp": f, "fn": g - t})
        err = [p - g for p, g in zip(n_pred, n_gt)]
        prec = tp / (tp + fp) if tp + fp else None
        rec = tp / (tp + fn) if tp + fn else None
        out = {
            "n_images": len(image_ids), "tp": tp, "fp": fp, "fn": fn, "n_gt": sum(n_gt), "n_pred": sum(n_pred),
            "precision": prec, "recall": rec,
            "f1": (2 * prec * rec / (prec + rec)) if prec and rec else (0.0 if prec is not None and rec is not None else None),
            "count_r2": pearson_r2(n_gt, n_pred),
            "count_mae": float(np.mean(np.abs(err))) if err else None,
            "count_bias": float(np.mean(err)) if err else None,
            "crown_rmse_m": math.sqrt(np.mean(crown_sq)) * gsd if crown_sq else None,
            "geo_rmse_m": math.sqrt(np.mean(geo_sq)) * gsd if geo_sq else None,
            "n_matched": len(crown_sq),
            "size_bins": {name: {"n_gt": int(bin_n[b]), "tp": int(bin_tp[b]),
                                 "recall": bin_tp[b] / bin_n[b] if bin_n[b] else None,
                                 "crown_rmse_m": math.sqrt(np.mean(bin_crown[b])) * gsd if bin_crown[b] else None,
                                 "n_matched": len(bin_crown[b])}
                          for b, name in enumerate(("small", "medium", "large"))},
        }
        return out, per_image


def pearson_r2(xs, ys):
    """Same definition as recovered pearson_r2: None for <2 points or zero variance."""
    if len(xs) < 2:
        return None
    x = np.asarray(xs, float)
    y = np.asarray(ys, float)
    vx = ((x - x.mean()) ** 2).sum()
    vy = ((y - y.mean()) ** 2).sum()
    if vx == 0 or vy == 0:
        return None
    return float((((x - x.mean()) * (y - y.mean())).sum() / math.sqrt(vx * vy)) ** 2)


def coco_metrics(gt, dt, image_ids, area_ranges=None):
    """COCO box AP/AP50/AP75 at maxDets 100 and 400 (and per area range); AR at IoU .5."""
    labels = ["all"]
    ranges = [[0, 1e10]]
    if area_ranges:
        labels = ["all", "small", "medium", "large"]
        ranges = [area_ranges[k] for k in labels]
    empty = {f"{k}@{m}": 0.0 for k in ("AP", "AP50", "AP75") for m in (100, 400)}
    if dt is None:
        return {lab: dict(empty) for lab in labels}
    E = COCOeval(gt, dt, "bbox")
    E.params.imgIds = list(image_ids)
    E.params.catIds = [1]
    E.params.maxDets = MAX_DETS
    E.params.areaRng = ranges
    E.params.areaRngLbl = labels
    with contextlib.redirect_stdout(io.StringIO()):
        E.evaluate()
        E.accumulate()
    prec = E.eval["precision"]  # [T,R,K,A,M]
    rec = E.eval["recall"]      # [T,K,A,M]
    t50 = int(np.argmin(np.abs(E.params.iouThrs - 0.5)))
    t75 = int(np.argmin(np.abs(E.params.iouThrs - 0.75)))

    def mean_valid(x):
        x = x[x > -1]
        return float(x.mean()) if x.size else None

    out = {}
    for a, lab in enumerate(labels):
        d = {}
        for mi, m in enumerate(MAX_DETS):
            if m == 1:
                continue
            d[f"AP@{m}"] = mean_valid(prec[:, :, 0, a, mi])
            d[f"AP50@{m}"] = mean_valid(prec[t50, :, 0, a, mi])
            d[f"AP75@{m}"] = mean_valid(prec[t75, :, 0, a, mi])
            d[f"AR50@{m}"] = mean_valid(rec[t50, 0, a, mi])
            d[f"AR@{m}"] = mean_valid(rec[:, 0, a, mi])
        out[lab] = d
    return out


def load_res(gt, preds):
    if not preds:
        return None
    with contextlib.redirect_stdout(io.StringIO()):
        return gt.loadRes(preds)


def select_threshold(gt, preds, gsd):
    m = Matched(gt, preds)
    rows = []
    for t in THRESHOLD_GRID:
        tm, _ = m.tree_metrics(m.image_ids, t, gsd)
        rows.append({"threshold": t, "f1": tm["f1"], "precision": tm["precision"], "recall": tm["recall"]})
    best = max(rows, key=lambda r: (r["f1"] if r["f1"] is not None else -1, -r["threshold"]))
    return best["threshold"], rows


def full_report(gt, preds, threshold, size_bins, gsd, min_state_n=10, extra_thresholds=(0.3,)):
    bounds = size_bins["area_boundaries_px2"]
    m = Matched(gt, preds, bounds)
    dt = load_res(gt, preds)
    imgs = {i["id"]: i for i in gt.loadImgs(m.image_ids)}
    states = defaultdict(list)
    for iid in m.image_ids:
        states[imgs[iid].get("state") or "(blank)"].append(iid)
    report = {"threshold": threshold, "iou_threshold": IOU_THRESHOLD, "gsd_m": gsd,
              "n_predictions": len(preds), "size_bins": size_bins, "by_threshold": {}}
    report["coco"] = coco_metrics(gt, dt, m.image_ids, size_bins["coco_area_ranges_px2"])
    per_image_rows = None
    for t in [threshold] + [x for x in extra_thresholds if x != threshold]:
        pooled, per_image = m.tree_metrics(m.image_ids, t, gsd)
        pooled["AP50@100"] = report["coco"]["all"]["AP50@100"]
        pooled["AP50@400"] = report["coco"]["all"]["AP50@400"]
        state_rows = []
        for st in sorted(states):
            ids = states[st]
            tm, _ = m.tree_metrics(ids, t, gsd)
            cm = coco_metrics(gt, dt, ids)["all"]
            tm.pop("size_bins")
            state_rows.append({"state": st, **tm, "AP50@100": cm["AP50@100"], "AP50@400": cm["AP50@400"],
                               "AP@400": cm["AP@400"]})
        keys = ["AP50@100", "AP50@400", "AP@400", "precision", "recall", "f1", "count_r2", "count_mae",
                "count_bias", "crown_rmse_m", "geo_rmse_m"]
        macro = {}
        eligible = [r for r in state_rows if r["n_images"] >= min_state_n]
        for k in keys:
            vals = [r[k] for r in eligible if r[k] is not None]
            macro[k] = float(np.mean(vals)) if vals else None
        macro["n_states"] = len(eligible)
        macro["states"] = [r["state"] for r in eligible]
        report["by_threshold"][f"{t:.2f}"] = {"pooled": pooled, "state_macro_n_ge_%d" % min_state_n: macro,
                                              "per_state": state_rows}
        if t == threshold:
            per_image_rows = per_image
    for row in per_image_rows:
        row["state"] = imgs[row["image_id"]].get("state")
        row["zone"] = imgs[row["image_id"]].get("zone")
        row["filename"] = imgs[row["image_id"]]["file_name"]
    return report, per_image_rows


def write_new_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        json.dump(value, f, indent=1)
        f.write("\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ap", help="pooled COCO metrics (checkpoint selection)")
    a.add_argument("--gt", required=True)
    a.add_argument("--pred", required=True)
    a.add_argument("--out")
    t = sub.add_parser("threshold", help="val F1-optimal score threshold")
    t.add_argument("--gt", required=True)
    t.add_argument("--pred", required=True)
    t.add_argument("--gsd", type=float, default=0.5)
    t.add_argument("--out")
    r = sub.add_parser("report", help="full metrics at a frozen threshold")
    r.add_argument("--gt", required=True)
    r.add_argument("--pred", required=True)
    r.add_argument("--threshold", type=float, required=True)
    r.add_argument("--size-bins", required=True)
    r.add_argument("--min-state-n", type=int, default=10)
    r.add_argument("--out", required=True)
    r.add_argument("--per-image-csv", required=True)
    args = p.parse_args()
    gt = load_gt(args.gt)
    preds = load_predictions(args.pred, gt)
    if args.cmd == "ap":
        res = coco_metrics(gt, load_res(gt, preds), sorted(gt.getImgIds()))["all"]
        res["n_predictions"] = len(preds)
    elif args.cmd == "threshold":
        best, rows = select_threshold(gt, preds, args.gsd)
        res = {"selected_threshold": best, "criterion": "max pooled F1 at IoU>=0.5", "grid": rows}
    else:
        bins = read_json(args.size_bins)
        res, per_image = full_report(gt, preds, args.threshold, bins, bins["gsd_m"], args.min_state_n)
        with Path(args.per_image_csv).open("x", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(per_image[0].keys()))
            w.writeheader()
            w.writerows(per_image)
    if getattr(args, "out", None):
        write_new_json(args.out, res)
    print(json.dumps(res if args.cmd != "report" else res["by_threshold"][f"{args.threshold:.2f}"]["pooled"], indent=1)[:4000])


if __name__ == "__main__":
    main()

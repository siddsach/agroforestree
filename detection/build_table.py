#!/usr/bin/env python3
"""Paper table for the May-release reproduction from saved test predictions (PROTOCOL.md section 5).

Paper metrics use May's `detection_state_balanced_metrics.py` UNCHANGED (imported from
code/repro/recovered_20260511/): summarize_tree_metrics, ap50_for_images, state strata, mean over states with
>= 10 test images (state_macro_n_ge_10) and pooled. COCO AP/AP75 and crown-size tertiles come from
code/repro/score.py. Every number is recomputed independently by recheck.py.
"""
import argparse
import contextlib
import csv
import importlib.util
import io
import json
import statistics
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = [("frcnn", "Faster R-CNN"), ("mrcnn", "Mask R-CNN"), ("gdino", "Grounding DINO"),
          ("pdetr_r50", "Plain-DETR (ResNet-50, 300 q)"), ("pdetr_dinov3s", "Plain-DETR + DINOv3 ViT-S (300 q)")]
KEYS = ["AP50", "precision", "recall", "count_r2", "count_mae", "count_bias", "crown_rmse_m", "geo_rmse_m"]


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def may_metrics(may, gt_path, pred_path, threshold, gsd=0.5, min_n=10, exclude=()):
    """State-balanced + pooled paper metrics with May's own functions (optionally excluding test chips)."""
    from pycocotools.coco import COCO
    data = json.loads(Path(gt_path).read_text())
    if exclude:
        keep = {im["id"] for im in data["images"] if im["file_name"] not in set(exclude)}
        data = dict(data, images=[im for im in data["images"] if im["id"] in keep],
                    annotations=[x for x in data["annotations"] if x["image_id"] in keep])
    coco_gt = COCO()
    coco_gt.dataset = data
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt.createIndex()
    gt_by = defaultdict(list)
    for a in data["annotations"]:
        gt_by[int(a["image_id"])].append([float(v) for v in a["bbox"]])
    raw, pred_by = may.load_predictions(Path(pred_path))
    ids_keep = {im["id"] for im in data["images"]}
    raw = [r for r in raw if int(r["image_id"]) in ids_keep]
    with contextlib.redirect_stdout(io.StringIO()):
        coco_dt = coco_gt.loadRes(raw)
    strata = defaultdict(list)
    for im in data["images"]:
        strata[im.get("state") or "(blank)"].append(int(im["id"]))
    rows = {}
    for st, ids in sorted(strata.items()):
        tm = may.summarize_tree_metrics(ids, gt_by, pred_by, threshold, 0.5)
        ap = may.ap50_for_images(coco_gt, coco_dt, ids)  # May returns percent
        tm["AP50"] = None if ap is None else ap / 100.0
        tm["n_images"] = len(ids)
        rows[st] = tm
    allids = [int(im["id"]) for im in data["images"]]
    pooled = may.summarize_tree_metrics(allids, gt_by, pred_by, threshold, 0.5)
    ap = may.ap50_for_images(coco_gt, coco_dt, allids)
    pooled["AP50"] = None if ap is None else ap / 100.0
    for d in list(rows.values()) + [pooled]:
        d["crown_rmse_m"] = d["crown_rmse_px"] * gsd if d.get("crown_rmse_px") is not None else None
        d["geo_rmse_m"] = d["geo_rmse_px"] * gsd if d.get("geo_rmse_px") is not None else None
    elig = [r for r in rows.values() if r["n_images"] >= min_n]
    macro = {k: (statistics.mean([r[k] for r in elig if r[k] is not None]) if any(r[k] is not None for r in elig) else None) for k in KEYS}
    macro["n_states"] = len(elig)
    return {"state_macro_n_ge_10": macro, "pooled": {k: pooled.get(k) for k in KEYS}, "per_state": rows}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--campaign", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--title", default="Detection on the published 2026-05-05 release (clean reproduction)")
    p.add_argument("--model-seeds", action="append", default=[], metavar="KEY=S[,S]",
                   help="per-model seed list overriding --seeds, e.g. pdetr_r50=0 (marked in summary.md)")
    p.add_argument("--omit", action="append", default=[], metavar="KEY=REASON",
                   help="leave a model out of the table and state why, e.g. pdetr_dinov3s='weights unavailable'")
    a = p.parse_args()
    seeds_for = {k: list(a.seeds) for k, _ in MODELS}
    for spec in a.model_seeds:
        k, v = spec.split("=", 1)
        seeds_for[k] = [int(x) for x in v.split(",")]
    omitted = dict(spec.split("=", 1) for spec in a.omit)
    label = dict(MODELS)
    a.out.mkdir(parents=True, exist_ok=False)
    may = load_module(HERE / "code/repro/recovered_20260511/detection_state_balanced_metrics.py", "may_sb")
    gt = a.campaign / "protocol-v1/coco_test/may_random_80_20/id_test/annotations/instances_id_test.json"
    leaked = sorted({b for pair in json.loads((a.campaign / "protocol-v1/protocol.json").read_text())["cross_split_identical_pixels"]
                     for b in pair})  # filenames of both members; only test ones matter for exclusion
    test_names = {im["file_name"] for im in json.loads(gt.read_text())["images"]}
    leaked_test = [n for n in leaked if n in test_names]
    rows = []
    for key, name in MODELS:
        if key in omitted:
            continue
        for s in seeds_for[key]:
            run = a.campaign / "runs" / key / f"seed{s}"
            if not (run / "COMPLETE").exists():
                continue
            sel = json.loads((run / "selection.json").read_text())
            met = json.loads((run / "test/metrics.json").read_text())
            pred = run / "test/predictions.json"
            row = {"model": name, "seed": s, "selected": sel["selected"], "threshold": sel["threshold"]}
            for thr, tag in ((sel["threshold"], "sel"), (0.3, "t030")):
                mm = may_metrics(may, gt, pred, thr)
                for k in KEYS:
                    row[f"state_{k}_{tag}"] = mm["state_macro_n_ge_10"][k]
                    row[f"pooled_{k}_{tag}"] = mm["pooled"][k]
                row[f"n_states_{tag}"] = mm["state_macro_n_ge_10"]["n_states"]
            mx = may_metrics(may, gt, pred, sel["threshold"], exclude=leaked_test)  # declared secondary analysis (PROTOCOL.md section 6)
            for k in KEYS:
                row[f"state_{k}_noleak"] = mx["state_macro_n_ge_10"][k]
            row["n_leaked_test_excluded"] = len(leaked_test)
            for area in ("all", "small", "medium", "large"):
                for k in ("AP@100", "AP50@100", "AP75@100", "AP@400", "AP75@400"):
                    row[f"coco_{area}_{k}"] = met["coco"][area].get(k)
            b = met["by_threshold"][f"{sel['threshold']:.2f}"]["pooled"]["size_bins"]
            for bn in ("small", "medium", "large"):
                row[f"{bn}_recall"] = b[bn]["recall"]
                row[f"{bn}_crown_rmse_m"] = b[bn]["crown_rmse_m"]
            rows.append(row)
    if not rows:
        raise SystemExit("no completed runs")
    cols = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("model", "seed"), k))
    with (a.out / "runs_long.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    def ms(name, k):
        v = [r[k] for r in rows if r["model"] == name and r.get(k) is not None]
        if not v:
            return "pending"
        sc = 100 if any(t in k for t in ("AP", "precision", "recall")) else 1
        d = 1 if sc == 100 else 3
        txt = f"{statistics.mean(v) * sc:.{d}f}"
        key = {n: k for k, n in MODELS}[name]
        return txt + (f" ± {statistics.stdev(v) * sc:.{d}f}" if len(v) > 1 else "") + ("" if len(v) == len(seeds_for[key]) else f" (n={len(v)})")

    def shown(key, name):
        if key in omitted:
            return f"{name} ‡"
        return f"{name} †" if len(seeds_for[key]) < len(a.seeds) else name

    def table(title, cols_):
        out = [f"### {title}", "", "| Model | " + " | ".join(c[1] for c in cols_) + " |", "|---|" + "---|" * len(cols_)]
        for key, name in MODELS:
            cells = ["omitted"] * len(cols_) if key in omitted else [ms(name, c[0]) for c in cols_]
            out.append(f"| {shown(key, name)} | " + " | ".join(cells) + " |")
        return "\n".join(out) + "\n"
    bins = json.loads((a.campaign / "protocol-v1/size_bins.json").read_text())
    paper = [("state_AP50_sel", "AP50"), ("state_precision_sel", "Precision"), ("state_recall_sel", "Recall"),
             ("state_count_r2_sel", "Count R²"), ("state_count_mae_sel", "Count MAE"), ("state_count_bias_sel", "Count bias"),
             ("state_crown_rmse_m_sel", "Crown RMSE (m)"), ("state_geo_rmse_m_sel", "Geo RMSE (m)")]
    md = [f"# {a.title}", "",
          f"Test: 2,698 chips (May `india_random_80_20` = release non-distshift id_test). Mean ± sample SD over seeds {a.seeds}. "
          "AP/P/R in %. Threshold chosen on validation (max F1); fixed 0.3 in the secondary table. "
          "State-balanced = May's state_macro_n_ge_10 (17 states). AP50 is COCO AP at IoU 0.5, maxDets 100 (as May).",
          *[f"† {label[k]}: seed{'s' if len(v) > 1 else ''} {', '.join(map(str, v))} only (single-seed value, no SD)."
            for k, v in seeds_for.items() if k not in omitted and len(v) < len(a.seeds)],
          *[f"‡ {label[k]}: omitted ({r})." for k, r in omitted.items()],
          f"Size tertiles (GT diameter = sqrt(mask area) × 0.5 m): small < {bins['diameter_cutoffs_m'][0]:.2f} m ≤ medium < {bins['diameter_cutoffs_m'][1]:.2f} m ≤ large.", "",
          table("Paper table: state-balanced (threshold chosen on validation)", paper),
          table("Pooled (all 2,698 chips)", [(k.replace("state_", "pooled_"), n) for k, n in paper]),
          table("Secondary: fixed threshold 0.3 (state-balanced)", [(k.replace("_sel", "_t030"), n) for k, n in paper]),
          table(f"Secondary: excluding the {len(leaked_test)} test chips pixel-identical to a train/val chip (state-balanced)",
                [(k.replace("_sel", "_noleak"), n) for k, n in paper]),
          table("COCO", [("coco_all_AP@100", "AP @100"), ("coco_all_AP75@100", "AP75 @100"), ("coco_all_AP@400", "AP @400"), ("coco_all_AP75@400", "AP75 @400")]),
          table("By crown size (pooled)", [(f"coco_{b}_{m}", f"{b} {m}") for b in ("small", "medium", "large") for m in ("AP@100", "AP50@100")]
                + [(f"{b}_recall", f"{b} recall") for b in ("small", "medium", "large")]
                + [(f"{b}_crown_rmse_m", f"{b} crown RMSE (m)") for b in ("small", "medium", "large")]),
          "The May 2026 table selected checkpoints and thresholds on this same test split (the val alias) and is superseded by this table.",
          "GPU training is not bit-reproducible; reruns should land within the reported ± SD."]
    (a.out / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()

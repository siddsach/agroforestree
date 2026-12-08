#!/usr/bin/env python3
"""Validation-only checkpoint/threshold selection, then a single test inference and report.

Selection metric (May-release reproduction, PROTOCOL.md section 4): pooled validation AP50 at maxDets 100
(the paper's headline metric and May's early-stopping metric; ties -> earliest).
Threshold: pooled validation F1 at IoU>=0.5 over the declared grid. Both are written to
selection.json before any test prediction exists; a second test pass is refused.
"""
import argparse
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dump_predictions as dump  # noqa: E402
import score  # noqa: E402

SELECT = "AP50@100"


def candidates(framework, train_dir, shortlist):
    d = Path(train_dir)
    if framework == "detectron":
        c = sorted(d.glob("model_[0-9]*.pth")) + ([d / "model_final.pth"] if (d / "model_final.pth").exists() else [])
    elif framework == "gdino":
        c = sorted(d.glob("epoch_*.pth"), key=lambda p: int(re.findall(r"\d+", p.stem)[-1])) + sorted(d.glob("best_*.pth"))
    elif framework == "plaindetr":
        # Native per-epoch val AP (maxDets 100 == 400 here: <=100 queries) shortlists epochs; the
        # shortlisted checkpoints are re-scored with the common scorer.
        rows = [json.loads(l) for l in (d / "log.txt").read_text().splitlines() if l.strip()]
        scored = [(r["test_coco_eval_bbox"][1], r["epoch"]) for r in rows if "test_coco_eval_bbox" in r]  # AP50 @100
        best = sorted(scored, key=lambda x: (-x[0], x[1]))[:shortlist]
        c = [d / f"checkpoint{e:04}.pth" for _, e in sorted(best, key=lambda x: x[1])]
    else:
        raise ValueError(framework)
    if not c:
        raise FileNotFoundError(f"no checkpoints in {d}")
    return c


def predict(framework, arch, weights, gt, images, coco_root, split, out):
    if Path(out).exists():
        return json.loads(Path(out).read_text())
    a = SimpleNamespace(framework=framework, arch=arch, weights=str(weights), gt=gt, images=images,
                        coco_root=coco_root, config="may_random_80_20", split=split, out=out)
    ims = json.loads(Path(gt).read_text())["images"]
    preds, info = {"detectron": dump.run_detectron, "plaindetr": dump.run_plaindetr, "gdino": dump.run_gdino}[framework](a, ims)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out + ".partial", "w") as f:
        json.dump(preds, f)
    Path(out + ".partial").replace(out)
    with open(out.replace(".json", ".meta.json"), "w") as f:
        json.dump({"weights": str(weights), "n_predictions": len(preds), **info}, f, indent=1)
    return preds


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--framework", required=True, choices=("detectron", "plaindetr", "gdino", "dinov3"))
    p.add_argument("--arch")
    p.add_argument("--train-dir", required=True)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--val-gt", required=True)
    p.add_argument("--test-gt", required=True)
    p.add_argument("--images", required=True)
    p.add_argument("--coco-root", help="plaindetr train/val root")
    p.add_argument("--coco-test-root", help="plaindetr test root (its 'val' is india_id_test)")
    p.add_argument("--size-bins", required=True)
    p.add_argument("--shortlist", type=int, default=3)
    p.add_argument("--dinov3-test-predictions", help="dinov3: predictions.json from the runner's --evaluate-only test pass")
    p.add_argument("--stage", choices=("select", "test", "all"), default="all")
    a = p.parse_args()
    run = Path(a.run_dir)
    run.mkdir(parents=True, exist_ok=True)
    bins = score.read_json(a.size_bins)
    val_gt = score.load_gt(a.val_gt)
    sel_path = run / "selection.json"

    if a.stage in ("select", "all") and not sel_path.exists():
        rows = []
        if a.framework == "dinov3":
            log = [json.loads(l) for l in (Path(a.train_dir) / "metrics.jsonl").read_text().splitlines() if l.strip()]
            for r in log:
                f = Path(a.train_dir) / f"predictions_val_epoch_{r['epoch']:03d}.json"
                rows.append({"candidate": f"epoch_{r['epoch']:03d}", "val_predictions": str(f),
                             "native_val_AP@400": r["validation"].get("AP@400")})
            # The runner keeps checkpoint_best.pth = first epoch with the highest val AP@400; re-score that epoch.
            best_native = max(rows, key=lambda r: (r["native_val_AP@400"] if r["native_val_AP@400"] is not None else -1))
            sel_rows = [best_native]
        else:
            sel_rows = []
            for c in candidates(a.framework, a.train_dir, a.shortlist):
                out = str(run / "val" / f"{c.stem}.json")
                predict(a.framework, a.arch, c, a.val_gt, a.images, a.coco_root, "val", out)
                sel_rows.append({"candidate": c.stem, "weights": str(c), "val_predictions": out})
            rows = sel_rows
        for r in sel_rows:
            preds = score.load_predictions(r["val_predictions"], val_gt)
            r["val"] = score.coco_metrics(val_gt, score.load_res(val_gt, preds), sorted(val_gt.getImgIds()))["all"]
        best = max(sel_rows, key=lambda r: (r["val"][SELECT] if r["val"][SELECT] is not None else -1,
                                            -sel_rows.index(r)))
        thr, grid = score.select_threshold(val_gt, score.load_predictions(best["val_predictions"], val_gt), bins["gsd_m"])
        selection = {"metric": f"val {SELECT} (pooled)", "selected": best["candidate"],
                     "weights": best.get("weights", str(Path(a.train_dir) / "checkpoint_best.pth")),
                     "val_metrics": best["val"], "threshold": thr,
                     "threshold_rule": "max pooled val F1 at IoU>=0.5", "threshold_grid": grid,
                     "candidates": [{k: v for k, v in r.items() if k != "val_predictions"} for r in rows]}
        score.write_new_json(sel_path, selection)
        print(json.dumps({k: selection[k] for k in ("selected", "threshold", "val_metrics")}, indent=1))

    if a.stage in ("test", "all"):
        selection = json.loads(sel_path.read_text())
        test_dir = run / "test"
        if (test_dir / "metrics.json").exists():
            raise SystemExit("test already scored for this run; refusing a second pass")
        if a.framework == "dinov3":
            test_pred = a.dinov3_test_predictions
        else:
            test_pred = str(test_dir / "predictions.json")
            predict(a.framework, a.arch, selection["weights"], a.test_gt, a.images, a.coco_test_root, "val", test_pred)
        test_gt = score.load_gt(a.test_gt)
        preds = score.load_predictions(test_pred, test_gt)
        report, per_image = score.full_report(test_gt, preds, selection["threshold"], bins, bins["gsd_m"])
        report["selection"] = {k: selection[k] for k in ("selected", "weights", "threshold")}
        report["test_predictions"] = test_pred
        score.write_new_json(test_dir / "metrics.json", report)
        import csv
        with (test_dir / "per_image.csv").open("x", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(per_image[0].keys()))
            w.writeheader()
            w.writerows(per_image)
        print(json.dumps(report["by_threshold"][f"{selection['threshold']:.2f}"]["pooled"], indent=1)[:3000])


if __name__ == "__main__":
    main()

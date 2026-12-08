#!/usr/bin/env python3
"""Freeze the May-release reproduction protocol (PROTOCOL.md section 1). Writes a fresh directory:

  coco/may_random_80_20/{train,val}/            COCO layout for the May entry points (train = 10,794 minus val)
  coco_test/may_random_80_20/{val,id_test}/     the 2,698 test chips (val is an alias so eval-only code works)
  size_bins.json                                test GT crown-diameter tertiles (GT only, before any prediction)
  protocol.json, image_splits.csv               rule, counts, hashes, leakage and annotation-fix accounting

Annotation handling (both reproduce what May trained on): iscrowd=1 -> 0 for every crown; May's exact-duplicate
rule (tools/data/deduplicate_coco_export.py: key = (image_id, bbox rounded to 3 dp), keep first, renumber).
"""
import argparse
import collections
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from pycocotools import mask as mask_utils

HERE = Path(__file__).resolve().parent
CONFIG = "may_random_80_20"
VAL_FRACTION, VAL_CAP = 0.10, 0.20
VAL_SALT = "may-repro-val-20261118:"
GROUP_RADIUS_M = 1000.0


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        json.dump(value, f)


def spatial_groups():
    spec = importlib.util.spec_from_file_location("sp", HERE.parent / "experiments/temporal/prepare_protocol.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.spatial_groups


def may_dedup(annotations, digits=3):
    """Verbatim rule of May's tools/data/deduplicate_coco_export.py (per annotation file)."""
    seen, kept = set(), []
    for a in annotations:
        key = (int(a["image_id"]), tuple(round(float(v), digits) for v in a["bbox"]))
        if key in seen:
            continue
        seen.add(key)
        row = dict(a)
        row["id"] = len(kept) + 1
        kept.append(row)
    return kept


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--release", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    rel = a.release.resolve()
    a.out.mkdir(parents=True, exist_ok=False)
    coco_path = rel / "annotations/instances_india_tree_detection_coco_clean.json"
    coco = json.loads(coco_path.read_text())
    assert len(coco["images"]) == 13492 and len(coco["annotations"]) == 353644
    by_name = {im["file_name"]: im for im in coco["images"]}
    nd = {r["filename"]: r["non_distshift_split"] for r in csv.DictReader(open(rel / "splits/non_distshift_train_val_test.csv"))}
    assert set(nd) == set(by_name) and collections.Counter(nd.values()) == {"train": 10794, "id_test": 2698}

    t = pq.read_table(rel / "stac/items.parquet").to_pylist()
    centres, gsd = {}, set()
    for r in t:
        b = r["bbox"]
        centres[r["id"] + ".tiff"] = ((b["xmin"] + b["xmax"]) / 2, (b["ymin"] + b["ymax"]) / 2)
        gsd.add(float(r["gsd"]))
    assert set(centres) == set(by_name) and gsd == {0.5}, (len(set(centres) ^ set(by_name)), gsd)
    groups = spatial_groups()(centres, (), GROUP_RADIUS_M)
    members = collections.defaultdict(list)
    for n, g in groups.items():
        members[g].append(n)
    state = {n: by_name[n]["state"] for n in by_name}
    train_names = [n for n in by_name if nd[n] == "train"]
    state_train = collections.Counter(state[n] for n in train_names)
    gstate = {}
    for g, ns in members.items():
        tr = [n for n in ns if nd[n] == "train"]
        if tr:
            c = collections.Counter(state[n] for n in tr)
            gstate[g] = sorted(s for s, v in c.items() if v == max(c.values()))[0]
    val_groups = set()
    for s in sorted(state_train):
        target, cap, got = math.ceil(VAL_FRACTION * state_train[s]), VAL_CAP * state_train[s], 0
        for g in sorted((g for g, gs in gstate.items() if gs == s), key=lambda g: hashlib.sha256((VAL_SALT + g).encode()).hexdigest()):
            if got >= target:
                break
            size = sum(1 for n in members[g] if nd[n] == "train")
            if got + size > cap:
                continue
            val_groups.add(g)
            got += size
    split = {n: ("test" if nd[n] == "id_test" else ("val" if groups[n] in val_groups else "train")) for n in by_name}
    gsplit = {s: {groups[n] for n in by_name if split[n] == s} for s in ("train", "val", "test")}
    assert not gsplit["train"] & gsplit["val"]

    # annotation fixes
    crowd_before = collections.Counter(x.get("iscrowd") for x in coco["annotations"])
    anns = [dict(x, iscrowd=0) for x in coco["annotations"]]
    images = {im["id"]: im for im in coco["images"]}
    for x in anns:  # area must equal the RLE mask area (used for size bins)
        seg = x["segmentation"]
        rle = seg if isinstance(seg.get("counts"), str) else mask_utils.frPyObjects(seg, images[x["image_id"]]["height"], images[x["image_id"]]["width"])
        x["_mask_area"] = float(mask_utils.area(rle))
    area_mismatch = sum(1 for x in anns if abs(x["_mask_area"] - float(x["area"])) > 1)

    def subset(s):
        ids = {by_name[n]["id"] for n in by_name if split[n] == s}
        ims = [im for im in coco["images"] if im["id"] in ids]
        aa = [{k: v for k, v in x.items() if k != "_mask_area"} for x in anns if x["image_id"] in ids]
        kept = may_dedup(aa)
        return {"info": coco.get("info", {}), "licenses": coco.get("licenses", []), "categories": coco["categories"],
                "images": ims, "annotations": kept}, len(aa) - len(kept)
    subsets, removed = {}, {}
    for s in ("train", "val", "test"):
        subsets[s], removed[s] = subset(s)
    img_dir = rel / "geotiffs"

    def write_split(root, name, data):
        (root / name / "annotations").mkdir(parents=True)
        (root / name / "images").symlink_to(img_dir)
        write_json(root / name / "annotations" / f"instances_{name}.json", data)
    write_split(a.out / "coco" / CONFIG, "train", subsets["train"])
    write_split(a.out / "coco" / CONFIG, "val", subsets["val"])
    write_split(a.out / "coco_test" / CONFIG, "id_test", subsets["test"])
    write_split(a.out / "coco_test" / CONFIG, "val", subsets["test"])

    # size tertiles from deduplicated test GT mask areas (integers -> half-integer boundaries)
    ta = np.array([float(x["area"]) for x in subsets["test"]["annotations"]])
    q1, q2 = np.quantile(ta, [1 / 3, 2 / 3])
    a1, a2 = math.floor(q1) + 0.5, math.floor(q2) + 0.5
    bins = {"definition": "crown diameter = sqrt(GT mask area px^2) * 0.5 m; tertiles of the 2,698-chip test GT (after "
                          "iscrowd and May-dedup fixes), computed before any prediction; COCO areaRng uses the same px^2 boundaries",
            "gsd_m": 0.5, "n_test_crowns": int(ta.size), "area_boundaries_px2": [a1, a2],
            "diameter_cutoffs_m": [math.sqrt(a1) * 0.5, math.sqrt(a2) * 0.5],
            "coco_area_ranges_px2": {"all": [0, 1e10], "small": [0, a1], "medium": [a1, a2], "large": [a2, 1e10]},
            "test_crowns_per_bin": {"small": int((ta < a1).sum()), "medium": int(((ta > a1) & (ta < a2)).sum()), "large": int((ta > a2).sum())}}
    write_json(a.out / "size_bins.json", bins)

    # pixel identity across splits (cheap audit)
    seen, cross = {}, []
    for n in sorted(by_name):
        with Image.open(img_dir / n) as im:
            h = hashlib.sha256(np.asarray(im.convert("RGB")).tobytes()).hexdigest()
        if h in seen and seen[h][1] != split[n]:
            cross.append([seen[h][0], n])
        seen.setdefault(h, (n, split[n]))

    summ = lambda s: {"images": sum(1 for n in by_name if split[n] == s), "groups": len(gsplit[s]),
                      "annotations": len(subsets[s]["annotations"]), "dedup_removed": removed[s],
                      "states": dict(sorted(collections.Counter(state[n] for n in by_name if split[n] == s).items()))}
    write_json(a.out / "protocol.json", {
        "config": CONFIG, "release": str(rel), "annotation_sha256": sha(coco_path),
        "split_source": "splits/non_distshift_train_val_test.csv (= May india_random_80_20)",
        "split_csv_sha256": sha(rel / "splits/non_distshift_train_val_test.csv"),
        "val_rule": f"spatial groups radius {GROUP_RADIUS_M} m from stac/items.parquet bbox centres; per state target {VAL_FRACTION}, cap {VAL_CAP}, salt {VAL_SALT!r}",
        "n_groups": len(members), "splits": {s: summ(s) for s in ("train", "val", "test")},
        "train_val_groups_shared": 0,
        "test_images_in_groups_with_train": sum(1 for n in by_name if split[n] == "test" and groups[n] in gsplit["train"]),
        "iscrowd_before": dict(crowd_before), "iscrowd_after": {"0": len(anns)},
        "area_vs_mask_mismatch": area_mismatch, "cross_split_identical_pixels": cross,
        "states_with_ge10_test_images": sorted(s for s, c in collections.Counter(state[n] for n in by_name if split[n] == "test").items() if c >= 10)})
    with (a.out / "image_splits.csv").open("x", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename", "image_id", "state", "zone", "nondistshift_split", "protocol_split", "group_id"])
        for n in sorted(by_name):
            w.writerow([n, by_name[n]["id"], state[n], by_name[n].get("zone"), nd[n], split[n], groups[n]])
    print(json.dumps(json.loads((a.out / "protocol.json").read_text())["splits"], indent=1))
    print(json.dumps(bins, indent=1))


if __name__ == "__main__":
    main()

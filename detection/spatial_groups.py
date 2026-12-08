#!/usr/bin/env python3
"""Create a versioned engineering protocol without altering recovered inputs.

Individual crown masks are interpreted as instances despite the legacy all-crowd
flag. This explicit derived-label assumption still requires scientific review.
"""
import argparse
import collections
import csv
import hashlib
import json
import math
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def unique_filename_rows(path):
    """Fail before dictionary construction can silently discard inventory rows."""
    rows = {}
    with open(path, newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or "filename" not in reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError(f"Expected a unique filename column: {path}")
        for row in reader:
            name = row.get("filename")
            if not name or name != name.strip() or Path(name).name != name or None in row:
                raise ValueError(f"Malformed filename row: {path}")
            if name in rows:
                raise ValueError(f"Duplicate filename {name}: {path}")
            rows[name] = row
    if not rows:
        raise ValueError(f"Empty filename inventory: {path}")
    return rows


class UnionFind:
    def __init__(self, names):
        self.parent = {name: name for name in names}

    def find(self, name):
        if self.parent[name] != name:
            self.parent[name] = self.find(self.parent[name])
        return self.parent[name]

    def union(self, first, second):
        first, second = self.find(first), self.find(second)
        self.parent[max(first, second)] = min(first, second)


def distance_m(first, second):
    lat1, lat2 = math.radians(first[1]), math.radians(second[1])
    dlat = lat2 - lat1
    dlon = math.radians(second[0] - first[0])
    h = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 2 * 6371008.8 * math.asin(min(1, math.sqrt(h)))


def spatial_groups(locations, duplicate_sets=(), radius_m=1000):
    """Join neighboring centers globally in ECEF buckets (also across UTM zones)."""
    names = sorted(locations)
    union = UnionFind(names)
    buckets = collections.defaultdict(list)
    radius_earth = 6371008.8
    for name in names:
        lon, lat = locations[name]
        lon, lat = math.radians(lon), math.radians(lat)
        xyz = (radius_earth * math.cos(lat) * math.cos(lon),
               radius_earth * math.cos(lat) * math.sin(lon), radius_earth * math.sin(lat))
        cell = tuple(math.floor(value / radius_m) for value in xyz)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for other in buckets.get((cell[0] + dx, cell[1] + dy, cell[2] + dz), ()):
                        if distance_m(locations[name], locations[other]) <= radius_m:
                            union.union(name, other)
        buckets[cell].append(name)
    for group in duplicate_sets:
        present = sorted(set(group) & set(locations))
        for name in present[1:]:
            union.union(present[0], name)
    return {name: union.find(name) for name in names}


def split_for(group, seed):
    value = int(hashlib.sha256(f"{seed}:{group}".encode()).hexdigest()[:16], 16) / 2**64
    return "train" if value < .70 else "val" if value < .85 else "test"


def derive_annotations(coco, eligible):
    seen = set()
    annotations, removed, changed = [], [], []
    for original in coco["annotations"]:
        if original["image_id"] not in eligible:
            continue
        if original.get("category_id") != 1:
            raise ValueError("Engineering protocol supports the one-category tree reference only")
        box = original["bbox"]
        width, height = eligible[original["image_id"]]
        if (len(box) != 4 or not all(math.isfinite(float(v)) for v in box)
                or min(box[:2]) < 0 or min(box[2:]) <= 0
                or box[0] + box[2] > width + 1e-5 or box[1] + box[3] > height + 1e-5):
            raise ValueError(f"Invalid reference box: {original['id']}")
        geometry = original.get("segmentation")
        if not geometry:
            raise ValueError(f"Missing crown geometry: {original['id']}")
        key = (original["image_id"], original["category_id"], json.dumps(geometry, sort_keys=True))
        if key in seen:
            removed.append(original["id"])
            continue
        seen.add(key)
        annotation = dict(original)
        annotation["source_iscrowd"] = original.get("iscrowd", 0)
        annotation["iscrowd"] = 0
        if original.get("iscrowd", 0) != 0:
            changed.append(original["id"])
        annotations.append(annotation)
    return annotations, removed, changed


def prepare(args):
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"Use a new versioned output directory: {output}")
    coco = json.loads(Path(args.coco).read_text())
    locations = unique_filename_rows(args.locations)
    pairs = unique_filename_rows(args.pairs)
    images = [dict(image) for image in coco["images"] if Path(image["file_name"]).name in pairs]
    names = [Path(image["file_name"]).name for image in images]
    if len(set(names)) != len(names) or set(names) != set(pairs):
        raise ValueError("Pair filenames must match unique COCO image filenames")
    if len({image["id"] for image in coco["images"]}) != len(coco["images"]):
        raise ValueError("COCO image IDs must be unique")
    if len({ann["id"] for ann in coco["annotations"]}) != len(coco["annotations"]):
        raise ValueError("COCO annotation IDs must be unique")
    if set(names) - set(locations):
        raise ValueError("Every paired chip needs an audited location")
    coordinates = {Path(image["file_name"]).name: (float(locations[Path(image["file_name"]).name]["lon"]),
                    float(locations[Path(image["file_name"]).name]["lat"])) for image in images}
    duplicates = json.loads(Path(args.duplicates).read_text()) if args.duplicates else []
    groups = spatial_groups(coordinates, [row["filenames"] for row in duplicates], args.group_radius_m)
    eligible = {image["id"]: (image["width"], image["height"]) for image in images}
    annotations, removed, changed = derive_annotations(coco, eligible)
    records = []
    for image in images:
        name = Path(image["file_name"]).name
        if (image["width"], image["height"]) != (400, 400):
            raise ValueError(f"Expected audited 400x400 SkySat chip: {name}")
        row = pairs[name]
        records.append({"filename": name, "image_id": image["id"], "group_id": groups[name],
                        "split": split_for(groups[name], args.seed), "state": locations[name]["state"],
                        "reference_size": [image["height"], image["width"]],
                        "crs": locations[name]["crs"], "bounds": json.loads(locations[name]["bounds"]),
                        "skysat_path": row.get("skysat_path", row.get("skysat_local_path")),
                        "legacy_planetscope_path": row.get("planetscope_path", row.get("planetscope_local_path"))})
    counts = collections.Counter(row["split"] for row in records)
    if any(counts[split] == 0 for split in ("train", "val", "test")):
        raise ValueError(f"Independent splits cannot be constructed with this seed: {counts}")
    output.mkdir(parents=True)
    (output / "chips.json").write_text(json.dumps(records, indent=2) + "\n")
    for split in ("train", "val", "test"):
        ids = {row["image_id"] for row in records if row["split"] == split}
        derived = {"info": {"description": "Derived engineering instance labels; source crowd flags retained"},
                   "categories": coco["categories"], "images": [im for im in images if im["id"] in ids],
                   "annotations": [ann for ann in annotations if ann["image_id"] in ids]}
        (output / f"instances_{split}.json").write_text(json.dumps(derived, separators=(",", ":")) + "\n")
    provenance = {"schema_version": 1, "status": "engineering_protocol_not_adjudicated_benchmark",
                  "source_sha256": {key: sha256(getattr(args, key)) for key in ("coco", "pairs", "locations", "duplicates") if getattr(args, key)},
                  "split_seed": args.seed, "group_radius_m": args.group_radius_m,
                  "split_counts": counts, "spatial_groups": len(set(groups.values())),
                  "max_component_images": max(collections.Counter(groups.values()).values()),
                  "source_annotations_for_pairs": len(annotations) + len(removed),
                  "derived_annotations": len(annotations), "duplicate_annotation_ids_removed": removed,
                  "crowd_flags_changed": len(changed), "crowd_assumption": "Each source crown RLE is an individual instance",
                  "limitations": ["No manual geometry adjudication", "Unknown SkySat acquisition dates",
                                  "No negative-only images added", "Alignment quality not corrected",
                                  "All dates/resolutions of each site must use its existing split",
                                  "Group-hash split ratios are approximate, not state balanced"]}
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps({key: value for key, value in provenance.items() if key != "duplicate_annotation_ids_removed"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("coco", "pairs", "locations", "output"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--duplicates")
    parser.add_argument("--group-radius-m", type=float, default=1000)
    parser.add_argument("--seed", type=int, default=20260930)
    args = parser.parse_args()
    if args.group_radius_m < 1000:
        parser.error("Keep >=1km grouping for the audited 200m footprints")
    prepare(args)

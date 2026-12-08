#!/usr/bin/env python3
"""Freeze B026/T089 shared core19 occurrence/background/target manifests."""

import argparse
import csv
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA_ROOT = Path("/scratch/groups/dlobell/siddsach/data/speciesmapping_location_prior_20260818")
CURATED_ROOT = DATA_ROOT / "curated_snapshot"
MANIFEST_ROOT = DATA_ROOT / "manifests"
MANIFEST_ATTEMPT = DATA_ROOT / "attempts/t089_manifests_core19_repair_40185360_40181464"
TARGET_PARENT = Path("/scratch/groups/dlobell/siddsach/data/merged_karnataka_rajasthan_v3")
TARGET_TEMPLATE = "species_classification_vectors_5full_spatial1km_block_loop_20260710_seed{}"
TARGET_HASHES = {
    42: {"train": "e966e89955b6f1433a5d122d364defcf888406dc4d523445b200e6add8a52e66", "val": "978a14606a5c3c86fe9ac6af99c5632b9b05a19701303aa9014fb6315f6d065f", "test": "098c513cf0ffcdaefa08b0751b3a37b1588567ead8de7c330dedc4ab2094a12b"},
    43: {"train": "ded8505713d49add2bdbe0e23a015ade8d293e9f793a1dd56aa3e1cfc0679b4a", "val": "108b1d23166be1c7e5996c3cae098ebd2a32d35dd42ba2ba9515ed05a7cc00c9", "test": "4577ab6894b55e49241554d64fbb12a4c3abe743906621ba80c2161c0f0af7c4"},
    44: {"train": "db864ecbed43b6145694f1d59d5abb2faf433e8fad33a115926e2f02a01e6d80", "val": "aa153664b68089ad2901e994a0d2f290690d90d014d7b85345185c77ba26acda", "test": "7f33b2eb2e382ff6643ea155005442804e00929f3ba36891b41c5cf7a1134eb3"},
}
ARCHITECTURES = ("satclip_bioclip", "sinr_coordinate")
CORE19_LABEL_SHA256 = "9c532a8c693d1cf091fc3eecc1252313e9bdd5f94f374ee1b538498f7fecd8a8"
EXTERNAL_SPLIT_SEED = 20260818
GLOBAL_CELL_CAP = 8
GLOBAL_SPECIES_CAP = 20000
INDIA_CELL_CAP = 16
INDIA_SPECIES_CAP = 10000
BACKGROUND_RATIO = 1
BACKGROUND_WEIGHT = 0.25
GLOBAL_REPLAY_RATIO = 0.25
PRESENCE_FIELDS = [
    "sample_uid", "stage", "label", "dataset_species_id", "target_label", "latitude", "longitude",
    "cell_1km", "cell_10km", "source", "source_occurrence_uid", "sample_weight", "external_split",
]
TARGET_FIELDS = [
    "seed", "split", "role", "pixel_id", "latitude", "longitude", "observed_species_id",
    "observed_species_name", "location_prior_species_id", "is_core19", "split_file_sha256",
]


def sha256_file(path):
    digest = hashlib.sha256()
    with open(str(path), "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def core19_label_digest(rows):
    payload = "".join("{:03d}|{}\n".format(int(row["dataset_species_id"]), row["target_label"])
                      for row in sorted(rows, key=lambda item: int(item["dataset_species_id"])))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def stable_int(*parts):
    text = "\x1f".join(str(part) for part in parts).encode("utf-8")
    return int(hashlib.sha256(text).hexdigest(), 16)


def write_json_exclusive(path, payload):
    with open(str(path), "x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, ensure_ascii=False)
        handle.write("\n")


def write_csv_exclusive(path, fields, rows):
    with open(str(path), "x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def split_external_cells(rows, validation_fraction=0.1):
    by_species = defaultdict(lambda: defaultdict(list))
    for row in rows:
        by_species[int(row["dataset_species_id"])][row["cell_10km"]].append(row)
    train, validation = [], []
    split_cells = {}
    for species_id in sorted(by_species):
        cells = sorted(by_species[species_id], key=lambda cell: (stable_int(EXTERNAL_SPLIT_SEED, species_id, cell), cell))
        if len(cells) < 20:
            raise RuntimeError("inadequate global 10 km support for species {}: {}".format(species_id, len(cells)))
        n_validation = max(2, int(math.ceil(len(cells) * validation_fraction)))
        validation_cells = set(cells[:n_validation])
        train_cells = set(cells[n_validation:])
        if not train_cells or validation_cells & train_cells:
            raise RuntimeError("external spatial split failure")
        split_cells[species_id] = {"train": train_cells, "validation": validation_cells}
        for cell, members in by_species[species_id].items():
            (validation if cell in validation_cells else train).extend(members)
    return train, validation, split_cells


def balanced_select(rows, per_cell_cap, per_species_cap, salt):
    by_species_cell = defaultdict(lambda: defaultdict(list))
    density = Counter()
    for row in rows:
        key = (int(row["dataset_species_id"]), row["cell_1km"])
        density[key] += 1
        by_species_cell[key[0]][key[1]].append(row)
    selected = []
    for species_id in sorted(by_species_cell):
        cell_rows = {}
        for cell, members in by_species_cell[species_id].items():
            cell_rows[cell] = sorted(
                members, key=lambda row: (stable_int(salt, row["occurrence_uid"]), row["occurrence_uid"])
            )[:per_cell_cap]
        cells = sorted(cell_rows, key=lambda cell: (stable_int(salt, species_id, cell), cell))
        species_selected = []
        layer = 0
        while len(species_selected) < per_species_cap:
            added = False
            for cell in cells:
                if layer < len(cell_rows[cell]):
                    species_selected.append(cell_rows[cell][layer])
                    added = True
                    if len(species_selected) == per_species_cap:
                        break
            if not added:
                break
            layer += 1
        raw_weights = [1.0 / math.sqrt(density[(species_id, row["cell_1km"])]) for row in species_selected]
        weight_sum = sum(raw_weights)
        for row, raw_weight in zip(species_selected, raw_weights):
            item = dict(row)
            item["sample_weight"] = "{:.12g}".format(raw_weight / weight_sum if weight_sum else 0.0)
            selected.append(item)
    return selected


def presence_rows(rows, stage, external_split):
    result = []
    for row in sorted(rows, key=lambda item: (int(item["dataset_species_id"]), item["occurrence_uid"])):
        result.append({
            "sample_uid": "presence:{}:{}".format(stage, row["occurrence_uid"]),
            "stage": stage, "label": 1, "dataset_species_id": int(row["dataset_species_id"]),
            "target_label": row["target_label"], "latitude": row["latitude"], "longitude": row["longitude"],
            "cell_1km": row["cell_1km"], "cell_10km": row["cell_10km"], "source": row["source"],
            "source_occurrence_uid": row["occurrence_uid"], "sample_weight": row["sample_weight"],
            "external_split": external_split,
        })
    return result


def target_group_background(presences, candidate_rows, known_cells, stage, ratio=BACKGROUND_RATIO):
    candidates = sorted(candidate_rows, key=lambda row: row["occurrence_uid"])
    by_species = defaultdict(list)
    for candidate in candidates:
        for species_id in known_cells:
            if (int(candidate["dataset_species_id"]) != species_id
                    and candidate["cell_10km"] not in known_cells[species_id]):
                by_species[species_id].append(candidate)
    result = []
    for presence in presences:
        species_id = int(presence["dataset_species_id"])
        pool = by_species[species_id]
        if not pool:
            raise RuntimeError("no target-group background pool for species {}".format(species_id))
        for index in range(ratio):
            offset = stable_int(stage, presence["sample_uid"], index) % len(pool)
            coordinate = pool[offset]
            result.append({
                "sample_uid": "background:{}:{}:{}".format(stage, presence["sample_uid"], index),
                "stage": stage, "label": 0, "dataset_species_id": species_id,
                "target_label": presence["target_label"], "latitude": coordinate["latitude"],
                "longitude": coordinate["longitude"], "cell_1km": coordinate["cell_1km"],
                "cell_10km": coordinate["cell_10km"], "source": "target_group_background",
                "source_occurrence_uid": coordinate["occurrence_uid"],
                "sample_weight": "{:.12g}".format(float(presence["sample_weight"]) * BACKGROUND_WEIGHT),
                "external_split": presence["external_split"],
            })
    return result


def select_replay(global_train, india_count_by_species):
    result = []
    support = []
    by_species = defaultdict(list)
    for row in global_train:
        if not int(row["is_india"]):
            by_species[int(row["dataset_species_id"])].append(row)
    for species_id in sorted(india_count_by_species):
        desired = max(1, int(math.ceil(india_count_by_species[species_id] * GLOBAL_REPLAY_RATIO)))
        candidates = sorted(
            by_species[species_id], key=lambda row: (stable_int("global_replay", row["occurrence_uid"]), row["occurrence_uid"])
        )
        if not candidates:
            raise RuntimeError("zero non-India replay support for species {}".format(species_id))
        selected = min(desired, len(candidates))
        result.extend(candidates[:selected])
        support.append({
            "dataset_species_id": species_id, "india_records": india_count_by_species[species_id],
            "desired_replay_records": desired, "available_non_india_records": len(candidates),
            "selected_replay_records": selected,
            "realized_replay_ratio": float(selected) / float(india_count_by_species[species_id]),
            "support_capped": selected < desired,
        })
    return result, support


def target_manifests(output, labels):
    output_rows = []
    file_audit = []
    full_id_sets = {}
    roles = {"train": "fit_only", "val": "selection_only", "test": "evaluation_only"}
    for seed in sorted(TARGET_HASHES):
        ids = set()
        for split in ("train", "val", "test"):
            path = TARGET_PARENT / TARGET_TEMPLATE.format(seed) / "data_splits" / (split + ".csv")
            actual_sha = sha256_file(path)
            if actual_sha != TARGET_HASHES[seed][split]:
                raise RuntimeError("target split hash drift")
            rows = []
            with open(str(path), newline="", encoding="utf-8") as handle:
                for source in csv.DictReader(handle):
                    pixel_id = str(source["pixel_id"])
                    if pixel_id in ids:
                        raise RuntimeError("target pixel overlap within seed")
                    ids.add(pixel_id)
                    observed = int(source["species_id"])
                    rows.append({
                        "seed": seed, "split": split, "role": roles[split], "pixel_id": pixel_id,
                        "latitude": source["tree_lat"], "longitude": source["tree_lon"],
                        "observed_species_id": observed, "observed_species_name": source["species_name"],
                        "location_prior_species_id": observed if observed in labels else 0,
                        "is_core19": int(observed in labels), "split_file_sha256": actual_sha,
                    })
            write_csv_exclusive(output / "target_seed{}_{}.csv".format(seed, split), TARGET_FIELDS, rows)
            output_rows.extend(rows)
            file_audit.append({"seed": seed, "split": split, "path": str(path), "sha256": actual_sha, "rows": len(rows)})
        full_id_sets[seed] = ids
    if any(full_id_sets[seed] != full_id_sets[42] for seed in full_id_sets):
        raise RuntimeError("target population differs across seeds")
    return output_rows, file_audit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--curated", type=Path, required=True)
    parser.add_argument("--attempt", type=Path, required=True)
    parser.add_argument("--final", type=Path, required=True)
    parser.add_argument("--code-commit", required=True)
    args = parser.parse_args()
    if args.curated != CURATED_ROOT or args.attempt != MANIFEST_ATTEMPT or args.final != MANIFEST_ROOT:
        raise RuntimeError("T089 path outside exact approved roots")
    if args.attempt.exists() or args.final.exists():
        raise RuntimeError("T089 create-only collision")
    curated_manifest_path = args.curated / "manifest.json"
    with open(str(curated_manifest_path), encoding="utf-8") as handle:
        curated_manifest = json.load(handle)
    if (curated_manifest.get("status") != "PASS"
            or curated_manifest.get("batch") != "B026"
            or curated_manifest.get("estimand") != "core19"
            or curated_manifest.get("core19_label_sha256") != CORE19_LABEL_SHA256
            or curated_manifest.get("geographic_exclusion") is not False
            or curated_manifest.get("overwrite_or_delete") is not False):
        raise RuntimeError("curated manifest gate")
    expected_curated = {row["name"]: row for row in curated_manifest["files"]}
    actual_curated = {
        path.name: path for path in args.curated.iterdir()
        if path.is_file() and path != curated_manifest_path
    }
    if set(actual_curated) != set(expected_curated):
        raise RuntimeError("curated snapshot set differs from manifest")
    for name in sorted(expected_curated):
        path = actual_curated[name]
        row = expected_curated[name]
        if path.stat().st_size != row["size"] or sha256_file(path) != row["sha256"]:
            raise RuntimeError("curated snapshot hash/size drift: {}".format(name))
    curated_manifest_sha = sha256_file(curated_manifest_path)
    with open(str(args.curated / "curated_occurrences.csv"), encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if (not rows or len({int(row["dataset_species_id"]) for row in rows}) != 19
            or any(int(row["dataset_species_id"]) == 78 for row in rows)):
        raise RuntimeError("curated core19 closure")
    labels = {int(row["dataset_species_id"]): row["target_label"] for row in rows}
    if any(labels[int(row["dataset_species_id"])] != row["target_label"] for row in rows):
        raise RuntimeError("label mapping mismatch")
    if core19_label_digest([
            {"dataset_species_id": sid, "target_label": label}
            for sid, label in labels.items()]) != CORE19_LABEL_SHA256:
        raise RuntimeError("core19 label digest mismatch")
    args.attempt.mkdir(parents=True, exist_ok=False)
    label_rows = [{"class_index": index, "dataset_species_id": sid, "target_label": labels[sid]} for index, sid in enumerate(sorted(labels))]
    write_csv_exclusive(args.attempt / "label_mapping.csv", ["class_index", "dataset_species_id", "target_label"], label_rows)

    train_all, validation_all, split_cells = split_external_cells(rows)
    global_train = balanced_select(train_all, GLOBAL_CELL_CAP, GLOBAL_SPECIES_CAP, "global_train")
    global_validation = balanced_select(validation_all, GLOBAL_CELL_CAP, GLOBAL_SPECIES_CAP, "global_validation")
    india_candidates = [row for row in train_all if int(row["is_india"])]
    india = balanced_select(india_candidates, INDIA_CELL_CAP, INDIA_SPECIES_CAP, "india_adapt")
    india_counts = Counter(int(row["dataset_species_id"]) for row in india)
    if set(india_counts) != set(labels):
        raise RuntimeError("India adaptation lacks one or more core19 species")
    india_cells = defaultdict(set)
    for row in india:
        india_cells[int(row["dataset_species_id"])].add(row["cell_10km"])
    inadequate = {sid: len(cells) for sid, cells in india_cells.items() if len(cells) < 3}
    if inadequate:
        raise RuntimeError("inadequate India 10 km support: {}".format(inadequate))
    replay_candidates, replay_support = select_replay(global_train, india_counts)
    replay = balanced_select(replay_candidates, GLOBAL_CELL_CAP, GLOBAL_SPECIES_CAP, "replay")

    known_cells = defaultdict(set)
    for row in rows:
        known_cells[int(row["dataset_species_id"])].add(row["cell_10km"])
    global_train_presence = presence_rows(global_train, "global_train", "train")
    global_validation_presence = presence_rows(global_validation, "global_validation", "validation")
    india_presence = presence_rows(india, "india_adapt", "train")
    replay_presence = presence_rows(replay, "global_replay", "train")
    global_train_background = target_group_background(global_train_presence, train_all, known_cells, "global_train")
    global_validation_background = target_group_background(global_validation_presence, validation_all, known_cells, "global_validation")
    adapt_candidates = india + replay
    adapt_presence = india_presence + replay_presence
    adapt_background = target_group_background(adapt_presence, adapt_candidates, known_cells, "india_adapt_with_replay")

    files_and_rows = {
        "global_train_presence.csv": global_train_presence,
        "global_train_background.csv": global_train_background,
        "global_validation_presence.csv": global_validation_presence,
        "global_validation_background.csv": global_validation_background,
        "india_adapt_presence.csv": india_presence,
        "global_replay_presence.csv": replay_presence,
        "india_adapt_with_replay_background.csv": adapt_background,
    }
    for name, values in files_and_rows.items():
        write_csv_exclusive(args.attempt / name, PRESENCE_FIELDS, values)
    target_rows, target_files = target_manifests(args.attempt, labels)

    train_cell_overlap = {
        str(sid): len(value["train"] & value["validation"]) for sid, value in split_cells.items()
    }
    config = {
        "schema_version": 2, "batch": "B026", "task": "T089", "evaluation": "E128",
        "architectures": list(ARCHITECTURES), "shared_manifest_semantics": True,
        "estimand": "core19", "core19_label_sha256": CORE19_LABEL_SHA256,
        "external_evidence_framing": "public external-occurrence prior",
        "external_split": {"seed": EXTERNAL_SPLIT_SEED, "unit": "species x equal-area 10km cell", "validation_fraction": 0.1, "minimum_validation_cells": 2},
        "spatial_balance": {"global_per_species_1km_cell_cap": GLOBAL_CELL_CAP, "global_per_species_cap": GLOBAL_SPECIES_CAP, "india_per_species_1km_cell_cap": INDIA_CELL_CAP, "india_per_species_cap": INDIA_SPECIES_CAP, "weight": "inverse sqrt pre-cap species-cell density, normalized within species"},
        "presence_only": {"loss": "weighted binary cross entropy per focal species", "presence_label": 1, "background_label": 0, "background_semantics": "target-group sampled pseudoabsence, never asserted true absence", "background_ratio": BACKGROUND_RATIO, "background_weight": BACKGROUND_WEIGHT, "background_excludes_all known focal-species 10km cells": True},
        "adaptation": {"order": ["global", "india_with_global_replay"], "requested_global_replay_ratio_per_species": GLOBAL_REPLAY_RATIO, "replay_source": "non-India global-train only", "support_policy": "select min(requested, available), require at least one per core19 species, and ledger realized ratio"},
        "target_roles": {"train": "fit only", "val": "checkpoint/hyperparameter/threshold/fusion selection only", "test": "evaluation only"},
        "target_spatial_seeds": [42, 43, 44],
        "early_stopping": {"external": "macro validation AP over core19 presence/background", "target": "macro target-validation AP over core19"},
        "shared_tuning_budget": {"learning_rates": [0.0003, 0.001], "weight_decays": [0.0001, 0.001], "maximum_trials_per_architecture_route_seed": 4},
        "metrics": {"primary": "average_precision", "supporting": ["f1", "auroc"], "secondary": "accuracy"},
        "geographic_exclusion": None,
    }
    write_json_exclusive(args.attempt / "training_protocol.json", config)
    audit = {
        "status": "PASS", "curated_rows": len(rows), "global_train_presence": len(global_train_presence),
        "core19_label_sha256": CORE19_LABEL_SHA256,
        "global_validation_presence": len(global_validation_presence), "india_adapt_presence": len(india_presence),
        "global_replay_presence": len(replay_presence), "background_rows": sum(len(value) for name, value in files_and_rows.items() if "background" in name),
        "target_rows": len(target_rows), "target_files": target_files,
        "external_train_validation_cell_overlap_by_species": train_cell_overlap,
        "target_test_used_for_training_or_selection": False, "target_labels_used_for_external_manifest": False,
        "geographic_exclusion": False, "india_karnataka_rajasthan_retained": True,
        "minimum_india_10km_cells": min(len(cells) for cells in india_cells.values()),
        "global_replay_support": replay_support,
    }
    write_json_exclusive(args.attempt / "leakage_support_audit.json", audit)

    shared_names = ["label_mapping.csv"] + sorted(files_and_rows) + [
        "target_seed{}_{}.csv".format(seed, split) for seed in sorted(TARGET_HASHES) for split in ("train", "val", "test")
    ]
    shared_files = [{"name": name, "size": (args.attempt / name).stat().st_size, "sha256": sha256_file(args.attempt / name)} for name in shared_names]
    shared_digest = hashlib.sha256("\n".join("{}:{}".format(row["name"], row["sha256"]) for row in shared_files).encode("utf-8")).hexdigest()
    bindings = {
        "shared_data_manifest_sha256": shared_digest,
        "core19_label_sha256": CORE19_LABEL_SHA256,
        "architectures": {architecture: {"shared_data_manifest_sha256": shared_digest, "files": shared_files} for architecture in ARCHITECTURES},
        "byte_identical": True,
    }
    write_json_exclusive(args.attempt / "architecture_bindings.json", bindings)
    readme = """# B026 T089 shared core19 training manifests

Both location-prior architectures consume the exact same label, occurrence,
cell, background, replay, target-split, and role bytes. External supervision is
presence-only: target-group background samples are downweighted pseudoabsences,
not asserted absences. Global training precedes India adaptation with frozen
non-India global replay. Dense cells/species are capped deterministically after
10 km-cell validation partitioning; rare species are never erased.

The source is framed as a public external-occurrence prior. It is not an
external-data-free claim of geographic generalization.

Target train labels fit models, validation labels select checkpoints,
hyperparameters, thresholds, and later fusion, and test labels are evaluation
only. No state, target-neighborhood, cell, or distance exclusion is applied.
"""
    with open(str(args.attempt / "README.md"), "x", encoding="utf-8") as handle:
        handle.write(readme)
    files = []
    for path in sorted(p for p in args.attempt.iterdir() if p.is_file()):
        files.append({"name": path.name, "size": path.stat().st_size, "sha256": sha256_file(path)})
    manifest = {
        "schema_version": 2, "batch": "B026", "task": "T089", "evaluation": "E128", "status": "PASS",
        "code_commit": args.code_commit, "curated_manifest_sha256": curated_manifest_sha,
        "estimand": "core19", "core19_label_sha256": CORE19_LABEL_SHA256,
        "shared_data_manifest_sha256": shared_digest, "files_excluding_manifest": len(files),
        "bytes_excluding_manifest": sum(row["size"] for row in files), "files": files,
        "architectures_byte_identical": True, "target_test_selection_use": False,
        "overwrite_or_delete": False,
    }
    write_json_exclusive(args.attempt / "manifest.json", manifest)
    os.rename(str(args.attempt), str(args.final))
    print(json.dumps({"status": "PASS", "final": str(args.final), "shared_data_manifest_sha256": shared_digest, "counts": audit}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Fuse B026 core19 priors with immutable gsv_bioclip_lora predictions."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score


ARCHITECTURES = ("satclip_bioclip", "sinr_coordinate")
ROUTES = ("target_only", "external_frozen", "external_then_target")
SEEDS = (42, 43, 44)
CORE19_LABEL_SHA256 = "9c532a8c693d1cf091fc3eecc1252313e9bdd5f94f374ee1b538498f7fecd8a8"
PRIOR_WEIGHTS = tuple(index / 20.0 for index in range(21))
EPSILON = 1e-7


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, payload):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def write_csv(path, fields, rows):
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def logit(values):
    values = np.clip(values, EPSILON, 1.0 - EPSILON)
    return np.log(values) - np.log1p(-values)


def sigmoid(values):
    return 1.0 / (1.0 + np.exp(-np.clip(values, -40.0, 40.0)))


def prior_file(cell, split):
    if cell.name.startswith("seed") and cell.parent.name == "external_frozen":
        matches = list(cell.glob("{}_predictions_frozen.csv".format(split)))
    else:
        matches = list(cell.glob("{}_predictions_through_0020_selected_*.csv".format(split)))
    if len(matches) != 1:
        raise RuntimeError("exact prior prediction file absent: {} {}".format(cell, split))
    return matches[0]


def load_target_rows(path):
    rows = list(csv.DictReader(path.open(encoding="utf-8", newline="")))
    by_filename = {}
    unusable = []
    for row in rows:
        filename = Path(row["image_path"]).name
        if not filename:
            unusable.append(row)
            continue
        if filename in by_filename:
            raise RuntimeError("non-unique usable target filename: {}".format(filename))
        by_filename[filename] = row
    return rows, by_filename, unusable


def load_visual(path, config_path, target_by_filename, labels):
    payload = json.loads(path.read_text(encoding="utf-8"))
    config = json.loads(config_path.read_text(encoding="utf-8"))
    classnames = config["classnames"]
    if len(classnames) != 100 or len(set(classnames)) != 100:
        raise RuntimeError("visual class closure drift")
    indices = []
    for label in labels:
        matches = [index for index, name in enumerate(classnames) if name == label["target_label"]]
        if len(matches) != 1:
            raise RuntimeError("core19 label absent/ambiguous in visual classes")
        indices.append(matches[0])
    lengths = {len(payload[key]) for key in ("targets", "predictions", "probabilities", "filenames", "species_names")}
    if len(lengths) != 1:
        raise RuntimeError("visual payload length drift")
    result = {}
    for target, probabilities, filename, species_name in zip(
            payload["targets"], payload["probabilities"], payload["filenames"], payload["species_names"]):
        filename = Path(filename).name
        if filename not in target_by_filename or filename in result:
            raise RuntimeError("visual/target filename alignment failure")
        target_row = target_by_filename[filename]
        if classnames[int(target)] != species_name or target_row["species_name"] != species_name:
            raise RuntimeError("visual target species alignment failure")
        values = np.asarray(probabilities, dtype=np.float64)
        if values.shape != (100,) or not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
            raise RuntimeError("invalid visual probabilities")
        pixel_id = target_row["pixel_id"]
        if pixel_id in result:
            raise RuntimeError("multiple frozen visual predictions for one pixel")
        result[pixel_id] = values[indices]
    return result, classnames


def load_prior(path, labels, target_by_pixel, visual_pixels):
    label_by_id = {int(row["dataset_species_id"]): row["target_label"] for row in labels}
    grouped = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            species_id = int(row["dataset_species_id"])
            pixel_id = row["pixel_id"]
            if species_id not in label_by_id or row["target_label"] != label_by_id[species_id]:
                raise RuntimeError("non-core19 prior row")
            key = (pixel_id, species_id)
            if key in grouped:
                raise RuntimeError("duplicate prior prediction identity")
            probability = float(row["probability"])
            label = int(row["label"])
            expected = int(target_by_pixel[pixel_id]["species_name"] == label_by_id[species_id])
            if label != expected or label not in (0, 1) or not math.isfinite(probability) or not 0 <= probability <= 1:
                raise RuntimeError("prior target/value alignment failure")
            grouped[key] = probability
    expected = {(pixel_id, int(label["dataset_species_id"])) for pixel_id in target_by_pixel for label in labels}
    if set(grouped) != expected:
        raise RuntimeError("prior prediction closure mismatch")
    pixels = sorted(visual_pixels)
    probabilities = np.asarray([[grouped[(pixel, int(label["dataset_species_id"]))] for label in labels]
                                for pixel in pixels], dtype=np.float64)
    targets = np.asarray([[int(target_by_pixel[pixel]["species_name"] == label["target_label"]) for label in labels]
                          for pixel in pixels], dtype=np.int64)
    return pixels, targets, probabilities


def select_thresholds(targets, probabilities):
    thresholds = []
    for index in range(probabilities.shape[1]):
        best = (-1.0, None)
        for threshold in np.linspace(0.01, 0.99, 99):
            value = f1_score(targets[:, index], probabilities[:, index] >= threshold, zero_division=0)
            if value > best[0]:
                best = (float(value), float(threshold))
        thresholds.append(best[1])
    return thresholds


def metrics(targets, probabilities, thresholds, labels):
    rows = []
    for index, label in enumerate(labels):
        y = targets[:, index]
        score = probabilities[:, index]
        if len(np.unique(y)) != 2:
            raise RuntimeError("binary support absent for {}".format(label["target_label"]))
        predicted = score >= thresholds[index]
        rows.append({
            "dataset_species_id": int(label["dataset_species_id"]),
            "target_label": label["target_label"],
            "average_precision": float(average_precision_score(y, score)),
            "f1": float(f1_score(y, predicted, zero_division=0)),
            "auroc": float(roc_auc_score(y, score)),
            "accuracy": float(accuracy_score(y, predicted)),
            "threshold": float(thresholds[index]), "positives": int(y.sum()), "rows": int(len(y)),
        })
    macro = {name: float(np.mean([row[name] for row in rows]))
             for name in ("average_precision", "f1", "auroc", "accuracy")}
    return rows, macro


def prediction_rows(pixels, targets, visual, prior, fused, labels):
    for row_index, pixel_id in enumerate(pixels):
        for label_index, label in enumerate(labels):
            yield {
                "pixel_id": pixel_id, "dataset_species_id": label["dataset_species_id"],
                "target_label": label["target_label"], "label": int(targets[row_index, label_index]),
                "visual_probability": float(visual[row_index, label_index]),
                "prior_probability": float(prior[row_index, label_index]),
                "fused_probability": float(fused[row_index, label_index]),
            }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--manifests", type=Path, required=True)
    parser.add_argument("--visual-root", type=Path, required=True)
    parser.add_argument("--target-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    manifest_path = args.manifests / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["core19_label_sha256"] != CORE19_LABEL_SHA256:
        raise RuntimeError("core19 digest drift")
    labels = list(csv.DictReader((args.manifests / "label_mapping.csv").open(encoding="utf-8", newline="")))
    if len(labels) != 19 or any(row["target_label"] == "Saraca asoca" for row in labels):
        raise RuntimeError("core19 label closure drift")

    seed_data = {}
    alignment = []
    frozen_hashes = []
    for seed in SEEDS:
        visual_dir = (args.visual_root / "spatial1km_block_seed{}".format(seed) /
                      "gsv_bioclip_lora/all_species/shots_full/seed_42/bio_clip_fullshot_seed42_seed42")
        config_path = visual_dir / "config.json"
        split_data = {}
        for split, relative in (("val", "val_predictions.json"),
                                ("test", "evaluation/evaluation_predictions.json")):
            target_path = (args.target_root /
                           "species_classification_vectors_5full_spatial1km_block_loop_20260710_seed{}".format(seed) /
                           "data_splits" / "{}.csv".format(split))
            target_rows, by_filename, unusable = load_target_rows(target_path)
            target_by_pixel = {row["pixel_id"]: row for row in target_rows}
            if len(target_by_pixel) != len(target_rows):
                raise RuntimeError("target pixel identity drift")
            visual_path = visual_dir / relative
            visual_by_pixel, classnames = load_visual(visual_path, config_path, by_filename, labels)
            missing = sorted(set(target_by_pixel) - set(visual_by_pixel))
            if set(visual_by_pixel) - set(target_by_pixel):
                raise RuntimeError("visual-only target pixels")
            split_data[split] = {
                "target_by_pixel": target_by_pixel, "visual_by_pixel": visual_by_pixel,
                "visual_path": visual_path, "target_path": target_path,
            }
            alignment.append({
                "seed": seed, "split": split, "target_rows": len(target_rows),
                "frozen_visual_rows": len(visual_by_pixel), "matched_rows": len(visual_by_pixel),
                "prior_only_rows_excluded": len(missing), "visual_only_rows": 0,
                "missing_pixel_ids": missing, "unusable_empty_filename_rows": len(unusable),
                "target_sha256": sha256_file(target_path), "visual_prediction_sha256": sha256_file(visual_path),
                "visual_config_sha256": sha256_file(config_path),
            })
            frozen_hashes.append({"seed": seed, "split": split, "path": str(visual_path),
                                  "size": visual_path.stat().st_size, "sha256": sha256_file(visual_path)})
        seed_data[seed] = split_data

    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "alignment_report.json", {
        "status": "PASS", "estimand": "core19 exact frozen-visual intersection",
        "core19_label_sha256": CORE19_LABEL_SHA256, "rows": alignment,
        "missing_visual_policy": "exclude from visual-only, prior-only, and fused comparisons; never impute",
    })
    write_json(args.output / "frozen_visual_hashes.json", {"files": frozen_hashes})

    weight_rows = []
    macro_rows = []
    all_files = []
    prediction_fields = ["pixel_id", "dataset_species_id", "target_label", "label",
                         "visual_probability", "prior_probability", "fused_probability"]
    for architecture in ARCHITECTURES:
        for route in ROUTES:
            for seed in SEEDS:
                prepared = {}
                prior_hashes = {}
                for split in ("val", "test"):
                    source = seed_data[seed][split]
                    cell = args.runs_root / architecture / route / "seed{}".format(seed)
                    path = prior_file(cell, split)
                    pixels, targets, prior = load_prior(path, labels, source["target_by_pixel"],
                                                        set(source["visual_by_pixel"]))
                    visual = np.asarray([source["visual_by_pixel"][pixel] for pixel in pixels], dtype=np.float64)
                    prepared[split] = (pixels, targets, visual, prior)
                    prior_hashes[split] = {"path": str(path), "sha256": sha256_file(path), "size": path.stat().st_size}

                val_pixels, val_targets, val_visual, val_prior = prepared["val"]
                candidates = []
                for weight in PRIOR_WEIGHTS:
                    fused = sigmoid((1.0 - weight) * logit(val_visual) + weight * logit(val_prior))
                    score = float(np.mean([average_precision_score(val_targets[:, index], fused[:, index])
                                           for index in range(len(labels))]))
                    candidates.append((score, weight))
                best_score = max(value[0] for value in candidates)
                weight = next(value[1] for value in candidates if abs(value[0] - best_score) <= 1e-15)
                val_fused = sigmoid((1.0 - weight) * logit(val_visual) + weight * logit(val_prior))
                thresholds = select_thresholds(val_targets, val_fused)

                test_pixels, test_targets, test_visual, test_prior = prepared["test"]
                test_fused = sigmoid((1.0 - weight) * logit(test_visual) + weight * logit(test_prior))
                cell_dir = args.output / architecture / route / "seed{}".format(seed)
                cell_dir.mkdir(parents=True, exist_ok=False)
                write_csv(cell_dir / "val_predictions.csv", prediction_fields,
                          prediction_rows(val_pixels, val_targets, val_visual, val_prior, val_fused, labels))
                write_csv(cell_dir / "test_predictions.csv", prediction_fields,
                          prediction_rows(test_pixels, test_targets, test_visual, test_prior, test_fused, labels))

                comparison = {}
                report_rows = {}
                for name, probabilities in (("visual_only", test_visual), ("prior_only", test_prior), ("fused", test_fused)):
                    use_thresholds = thresholds if name == "fused" else select_thresholds(
                        val_targets, val_visual if name == "visual_only" else val_prior)
                    per_species, macro = metrics(test_targets, probabilities, use_thresholds, labels)
                    report_rows[name] = per_species
                    comparison[name] = macro
                    macro_rows.append(dict({"architecture": architecture, "route": route, "seed": seed,
                                            "variant": name}, **macro))
                report = {
                    "status": "PASS", "batch": "B026", "task": "T097", "evaluation": "E136",
                    "estimand": "core19", "core19_label_sha256": CORE19_LABEL_SHA256,
                    "architecture": architecture, "route": route, "seed": seed,
                    "fusion_rule": "sigmoid((1-prior_weight)*logit(visual)+prior_weight*logit(prior))",
                    "weight_grid": list(PRIOR_WEIGHTS), "selected_prior_weight": weight,
                    "selection_split": "target_validation_only", "selection_metric": "macro_average_precision_core19",
                    "selected_validation_macro_ap": best_score, "tie_break": "smallest_prior_weight",
                    "threshold_selection": "validation-only fixed 0.01..0.99 grid maximizing per-species F1; smallest tie",
                    "test_label_selection_use": False, "val_rows": len(val_pixels), "test_rows": len(test_pixels),
                    "thresholds": thresholds, "test_macro": comparison, "test_per_species": report_rows,
                    "prior_sources": prior_hashes,
                }
                write_json(cell_dir / "report.json", report)
                weight_rows.append({"architecture": architecture, "route": route, "seed": seed,
                                    "prior_weight": weight, "validation_macro_ap": best_score,
                                    "validation_rows": len(val_pixels), "test_rows": len(test_pixels),
                                    "test_label_selection_use": False})

    write_csv(args.output / "weight_ledger.csv",
              ["architecture", "route", "seed", "prior_weight", "validation_macro_ap",
               "validation_rows", "test_rows", "test_label_selection_use"], weight_rows)
    write_csv(args.output / "macro_comparisons.csv",
              ["architecture", "route", "seed", "variant", "average_precision", "f1", "auroc", "accuracy"],
              macro_rows)
    with (args.output / "README.md").open("x", encoding="utf-8") as handle:
        handle.write(
            "# B026 core19 frozen-visual fusion\n\n"
            "Every cell uses the same immutable `gsv_bioclip_lora` prediction for its spatial seed. "
            "One scalar prior-logit weight is selected on target validation macro AP; per-species F1 thresholds "
            "are selected on validation only. Test labels are evaluation-only. Saraca asoca is absent. "
            "Rows without an existing frozen visual prediction are excluded identically from fused, visual-only, "
            "and prior-only comparisons and are never imputed. The external occurrence data include target regions.\n"
        )
    for path in sorted(args.output.rglob("*")):
        if path.is_file() and path.name != "manifest.json":
            all_files.append({"name": str(path.relative_to(args.output)), "size": path.stat().st_size,
                              "sha256": sha256_file(path)})
    write_json(args.output / "manifest.json", {
        "status": "PASS", "batch": "B026", "task": "T097", "evaluation": "E136",
        "estimand": "core19", "core19_label_sha256": CORE19_LABEL_SHA256,
        "shared_data_manifest_sha256": manifest["shared_data_manifest_sha256"],
        "architecture_route_seed_cells": len(weight_rows), "comparison_rows": len(macro_rows),
        "fused_prediction_cells": 18, "visual_weights_or_predictions_modified": False,
        "test_label_selection_use": False, "saraca_rows": 0, "files": all_files,
    })
    print(json.dumps({"status": "PASS", "cells": len(weight_rows), "comparison_rows": len(macro_rows),
                      "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()

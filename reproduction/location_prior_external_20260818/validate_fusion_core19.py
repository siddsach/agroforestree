#!/usr/bin/env python3
"""Independent E136 validator for the B026 core19 fusion bundle."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score


ARCHITECTURES = ("satclip_bioclip", "sinr_coordinate")
ROUTES = ("target_only", "external_frozen", "external_then_target")
SEEDS = (42, 43, 44)
VARIANTS = ("visual_only", "prior_only", "fused")
CORE19_LABEL_SHA256 = "9c532a8c693d1cf091fc3eecc1252313e9bdd5f94f374ee1b538498f7fecd8a8"


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def logit(values):
    values = np.clip(values, 1e-7, 1.0 - 1e-7)
    return np.log(values) - np.log1p(-values)


def sigmoid(values):
    return 1.0 / (1.0 + np.exp(-np.clip(values, -40.0, 40.0)))


def read_predictions(path, label_ids):
    rows = list(csv.DictReader(path.open(encoding="utf-8", newline="")))
    identities = [(row["pixel_id"], int(row["dataset_species_id"])) for row in rows]
    if len(rows) != len(set(identities)) or {value[1] for value in identities} != set(label_ids):
        raise RuntimeError("prediction identity closure failure: {}".format(path))
    rows.sort(key=lambda row: (row["pixel_id"], int(row["dataset_species_id"])))
    pixels = sorted({row["pixel_id"] for row in rows})
    if len(rows) != len(pixels) * 19:
        raise RuntimeError("prediction matrix arithmetic failure")
    shape = (len(pixels), 19)
    labels = np.asarray([int(row["label"]) for row in rows], dtype=np.int64).reshape(shape)
    visual = np.asarray([float(row["visual_probability"]) for row in rows], dtype=np.float64).reshape(shape)
    prior = np.asarray([float(row["prior_probability"]) for row in rows], dtype=np.float64).reshape(shape)
    fused = np.asarray([float(row["fused_probability"]) for row in rows], dtype=np.float64).reshape(shape)
    if not all(np.isfinite(value).all() and (value >= 0).all() and (value <= 1).all()
               for value in (visual, prior, fused)):
        raise RuntimeError("non-finite/out-of-range predictions")
    return identities, labels, visual, prior, fused


def select_thresholds(labels, probabilities):
    values = []
    for index in range(19):
        best = (-1.0, None)
        for threshold in np.linspace(0.01, 0.99, 99):
            score = f1_score(labels[:, index], probabilities[:, index] >= threshold, zero_division=0)
            if score > best[0]:
                best = (score, float(threshold))
        values.append(best[1])
    return values


def macro_metrics(labels, probabilities, thresholds):
    metrics = {name: [] for name in ("average_precision", "f1", "auroc", "accuracy")}
    per_species = []
    for index in range(19):
        y, score = labels[:, index], probabilities[:, index]
        if len(np.unique(y)) != 2:
            raise RuntimeError("binary support absent")
        predicted = score >= thresholds[index]
        row = {
            "average_precision": average_precision_score(y, score),
            "f1": f1_score(y, predicted, zero_division=0),
            "auroc": roc_auc_score(y, score),
            "accuracy": accuracy_score(y, predicted),
        }
        per_species.append(row)
        for name, value in row.items():
            metrics[name].append(value)
    return {name: float(np.mean(values)) for name, values in metrics.items()}, per_species


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.bundle / "manifest.json").read_text(encoding="utf-8"))
    if manifest["core19_label_sha256"] != CORE19_LABEL_SHA256 or manifest["estimand"] != "core19":
        raise RuntimeError("manifest estimand drift")
    labels = list(csv.DictReader(args.labels.open(encoding="utf-8", newline="")))
    label_ids = [int(row["dataset_species_id"]) for row in labels]
    if len(labels) != 19 or len(set(label_ids)) != 19 or any(row["target_label"] == "Saraca asoca" for row in labels):
        raise RuntimeError("core19 label closure failure")

    manifest_files = {row["name"]: row for row in manifest["files"]}
    actual_files = {str(path.relative_to(args.bundle)) for path in args.bundle.rglob("*")
                    if path.is_file() and path.name != "manifest.json"}
    if set(manifest_files) != actual_files:
        raise RuntimeError("bundle exact file set failure")
    for name, row in manifest_files.items():
        path = args.bundle / name
        if path.stat().st_size != row["size"] or sha256_file(path) != row["sha256"]:
            raise RuntimeError("bundle file identity failure: {}".format(name))
    frozen = json.loads((args.bundle / "frozen_visual_hashes.json").read_text(encoding="utf-8"))["files"]
    for row in frozen:
        path = Path(row["path"])
        if path.stat().st_size != row["size"] or sha256_file(path) != row["sha256"]:
            raise RuntimeError("frozen visual identity changed")

    visual_reference = {}
    label_reference = {}
    cells = 0
    max_metric_error = 0.0
    max_formula_error = 0.0
    max_weight_score_error = 0.0
    for architecture in ARCHITECTURES:
        for route in ROUTES:
            for seed in SEEDS:
                cell = args.bundle / architecture / route / "seed{}".format(seed)
                report = json.loads((cell / "report.json").read_text(encoding="utf-8"))
                if report["core19_label_sha256"] != CORE19_LABEL_SHA256 or report["test_label_selection_use"]:
                    raise RuntimeError("cell provenance/leakage failure")
                val = read_predictions(cell / "val_predictions.csv", label_ids)
                test = read_predictions(cell / "test_predictions.csv", label_ids)
                weight = float(report["selected_prior_weight"])
                for split, values in (("val", val), ("test", test)):
                    identities, targets, visual, prior, fused = values
                    expected = sigmoid((1.0 - weight) * logit(visual) + weight * logit(prior))
                    max_formula_error = max(max_formula_error, float(np.max(np.abs(expected - fused))))
                    key = (seed, split)
                    if key not in visual_reference:
                        visual_reference[key] = (identities, visual)
                        label_reference[key] = targets
                    else:
                        reference_ids, reference_visual = visual_reference[key]
                        if identities != reference_ids or not np.array_equal(targets, label_reference[key]) or not np.array_equal(visual, reference_visual):
                            raise RuntimeError("frozen visual/sample identity differs across cells")
                candidates = []
                for candidate in [index / 20.0 for index in range(21)]:
                    probability = sigmoid((1.0 - candidate) * logit(val[2]) + candidate * logit(val[3]))
                    candidates.append(float(np.mean([average_precision_score(val[1][:, index], probability[:, index])
                                                     for index in range(19)])))
                selected_index = next(index for index, score in enumerate(candidates)
                                      if abs(score - max(candidates)) <= 1e-15)
                if weight != selected_index / 20.0:
                    raise RuntimeError("validation weight is not the declared optimum")
                max_weight_score_error = max(max_weight_score_error,
                                             abs(candidates[selected_index] - report["selected_validation_macro_ap"]))
                val_thresholds = {
                    "visual_only": select_thresholds(val[1], val[2]),
                    "prior_only": select_thresholds(val[1], val[3]),
                    "fused": select_thresholds(val[1], val[4]),
                }
                for variant, probabilities in zip(VARIANTS, (test[2], test[3], test[4])):
                    macro, per_species = macro_metrics(test[1], probabilities, val_thresholds[variant])
                    for name, value in macro.items():
                        max_metric_error = max(max_metric_error, abs(value - report["test_macro"][variant][name]))
                    reported_species = report["test_per_species"][variant]
                    for index, calculated in enumerate(per_species):
                        for name, value in calculated.items():
                            max_metric_error = max(max_metric_error, abs(value - reported_species[index][name]))
                if any(abs(a - b) > 1e-15 for a, b in zip(val_thresholds["fused"], report["thresholds"])):
                    raise RuntimeError("validation threshold drift")
                cells += 1
    if cells != 18 or max_formula_error > 1e-14 or max_metric_error > 1e-12 or max_weight_score_error > 1e-12:
        raise RuntimeError("numeric closure failure")

    alignment = json.loads((args.bundle / "alignment_report.json").read_text(encoding="utf-8"))
    if alignment["status"] != "PASS" or len(alignment["rows"]) != 6:
        raise RuntimeError("alignment report closure failure")
    result = {
        "status": "PASS", "batch": "B026", "task": "T097", "evaluation": "E136",
        "estimand": "core19", "core19_label_sha256": CORE19_LABEL_SHA256,
        "cells": cells, "comparison_cells": cells * 3, "frozen_visual_files_rehashed": len(frozen),
        "bundle_files_rehashed": len(manifest_files), "visual_identity_equal_across_all_cells": True,
        "sample_and_label_identity_equal_within_seed_split": True, "saraca_rows": 0,
        "test_label_selection_use": False, "max_formula_error": max_formula_error,
        "max_metric_error": max_metric_error, "max_weight_score_error": max_weight_score_error,
        "bundle_manifest_sha256": sha256_file(args.bundle / "manifest.json"),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

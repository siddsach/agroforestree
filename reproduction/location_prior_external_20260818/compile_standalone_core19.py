#!/usr/bin/env python3
"""Independently compile the exact B026 core19 standalone matrix."""

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score


ARCHITECTURES = ("satclip_bioclip", "sinr_coordinate")
ROUTES = ("target_only", "external_frozen", "external_then_target")
SEEDS = (42, 43, 44)
METRICS = ("average_precision", "f1", "auroc", "accuracy")
CORE19_LABEL_SHA256 = "9c532a8c693d1cf091fc3eecc1252313e9bdd5f94f374ee1b538498f7fecd8a8"
T_DF2_975 = 4.302652729911275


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


def files_for_cell(root, architecture, route, seed):
    cell = root / architecture / route / "seed{}".format(seed)
    if route == "external_frozen":
        return cell, cell / "target_evaluation_frozen.json", cell / "test_predictions_frozen.csv"
    reports = list(cell.glob("target_evaluation_through_0020_selected_*.json"))
    predictions = list(cell.glob("test_predictions_through_0020_selected_*.csv"))
    if len(reports) != 1 or len(predictions) != 1:
        raise RuntimeError("exact target report/prediction closure absent: {}".format(cell))
    return cell, reports[0], predictions[0]


def recompute_cell(root, architecture, route, seed, label_ids):
    cell, report_path, prediction_path = files_for_cell(root, architecture, route, seed)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    thresholds = {int(row["dataset_species_id"]): float(row["threshold"]) for row in report["test_per_species"]}
    grouped = defaultdict(list)
    identity = []
    with prediction_path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            species_id = int(row["dataset_species_id"])
            if species_id not in label_ids or species_id == 78:
                raise RuntimeError("non-core19 prediction row")
            label, probability = int(row["label"]), float(row["probability"])
            if label not in (0, 1) or not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
                raise RuntimeError("invalid prediction value")
            grouped[species_id].append((row["pixel_id"], label, probability, row["target_label"]))
            identity.append((row["pixel_id"], species_id, label))
    if set(grouped) != set(label_ids):
        raise RuntimeError("prediction species closure mismatch")
    rows = []
    for species_id in label_ids:
        values = sorted(grouped[species_id])
        y = np.asarray([value[1] for value in values], dtype=np.int64)
        probability = np.asarray([value[2] for value in values], dtype=np.float64)
        if len(np.unique(y)) != 2:
            raise RuntimeError("test binary support absent")
        threshold = thresholds[species_id]
        predicted = probability >= threshold
        rows.append({
            "architecture": architecture, "route": route, "seed": seed,
            "dataset_species_id": species_id, "target_label": values[0][3],
            "average_precision": float(average_precision_score(y, probability)),
            "f1": float(f1_score(y, predicted, zero_division=0)),
            "auroc": float(roc_auc_score(y, probability)),
            "accuracy": float(accuracy_score(y, predicted)),
            "threshold": threshold, "positives": int(y.sum()), "rows": int(len(y)),
            "prediction_sha256": sha256_file(prediction_path),
            "report_sha256": sha256_file(report_path),
        })
    macro = {metric: float(np.mean([row[metric] for row in rows])) for metric in METRICS}
    for metric in METRICS:
        if abs(macro[metric] - float(report["test_macro"][metric])) > 1e-10:
            raise RuntimeError("reported/recomputed metric mismatch")
    identity_payload = "".join("{}|{}|{}\n".format(*value) for value in sorted(identity)).encode("utf-8")
    return rows, macro, hashlib.sha256(identity_payload).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--manifests", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((args.manifests / "manifest.json").read_text(encoding="utf-8"))
    if manifest["core19_label_sha256"] != CORE19_LABEL_SHA256:
        raise RuntimeError("core19 manifest digest drift")
    labels = list(csv.DictReader((args.manifests / "label_mapping.csv").open(encoding="utf-8", newline="")))
    label_ids = [int(row["dataset_species_id"]) for row in labels]
    if len(label_ids) != 19 or 78 in label_ids:
        raise RuntimeError("label closure mismatch")

    per_species, macro_rows, identities = [], [], {}
    for architecture in ARCHITECTURES:
        for route in ROUTES:
            for seed in SEEDS:
                rows, macro, identity = recompute_cell(args.runs_root, architecture, route, seed, label_ids)
                per_species.extend(rows)
                macro_rows.append(dict({"architecture": architecture, "route": route, "seed": seed}, **macro))
                identities[(architecture, route, seed)] = identity
    if len(per_species) != 342 or len(macro_rows) != 18:
        raise RuntimeError("standalone matrix arithmetic")
    for seed in SEEDS:
        values = {identities[(architecture, route, seed)] for architecture in ARCHITECTURES for route in ROUTES}
        if len(values) != 1:
            raise RuntimeError("test label/sample identity drift within seed")

    summary = []
    for architecture in ARCHITECTURES:
        for route in ROUTES:
            selected = [row for row in macro_rows if row["architecture"] == architecture and row["route"] == route]
            for metric in METRICS:
                values = np.asarray([row[metric] for row in selected], dtype=np.float64)
                mean, sd = float(values.mean()), float(values.std(ddof=1))
                half = T_DF2_975 * sd / math.sqrt(3.0)
                summary.append({"architecture": architecture, "route": route, "metric": metric,
                                "seed_count": 3, "mean": mean, "sd": sd,
                                "ci95_low": mean - half, "ci95_high": mean + half, "df": 2})

    paired = []
    macro_lookup = {(row["architecture"], row["route"], row["seed"]): row for row in macro_rows}
    for architecture in ARCHITECTURES:
        for comparator in ("external_frozen", "external_then_target"):
            for seed in SEEDS:
                base, other = macro_lookup[(architecture, "target_only", seed)], macro_lookup[(architecture, comparator, seed)]
                for metric in METRICS:
                    paired.append({"architecture": architecture, "comparison": "{}_minus_target_only".format(comparator),
                                   "seed": seed, "metric": metric, "delta": other[metric] - base[metric]})

    species_delta = []
    species_lookup = {(row["architecture"], row["route"], row["seed"], row["dataset_species_id"]): row for row in per_species}
    for architecture in ARCHITECTURES:
        for species_id in label_ids:
            values = [species_lookup[(architecture, "external_then_target", seed, species_id)]["average_precision"] -
                      species_lookup[(architecture, "target_only", seed, species_id)]["average_precision"] for seed in SEEDS]
            species_delta.append({"architecture": architecture, "dataset_species_id": species_id,
                                  "target_label": species_lookup[(architecture, "target_only", 42, species_id)]["target_label"],
                                  "mean_ap_delta": float(np.mean(values)), "sd_ap_delta": float(np.std(values, ddof=1))})

    fields = ["architecture", "route", "seed", "dataset_species_id", "target_label"] + list(METRICS) + ["threshold", "positives", "rows", "prediction_sha256", "report_sha256"]
    write_csv(args.output / "standalone_per_species.csv", fields, per_species)
    write_csv(args.output / "standalone_macro_by_seed.csv", ["architecture", "route", "seed"] + list(METRICS), macro_rows)
    write_csv(args.output / "standalone_seed_summary.csv", ["architecture", "route", "metric", "seed_count", "mean", "sd", "ci95_low", "ci95_high", "df"], summary)
    write_csv(args.output / "paired_deltas.csv", ["architecture", "comparison", "seed", "metric", "delta"], paired)
    write_csv(args.output / "species_ap_deltas.csv", ["architecture", "dataset_species_id", "target_label", "mean_ap_delta", "sd_ap_delta"], species_delta)
    with (args.output / "README.md").open("x", encoding="utf-8") as handle:
        handle.write(
            "# B026 core19 standalone location priors\n\nAP is primary; F1/AUROC support; accuracy is secondary. "
            "The CI unit is the three spatial1km seeds (df=2 Student-t). Saraca asoca is excluded from every row and claim. "
            "External occurrence evidence includes target regions and is not an external-data-free geographic holdout.\n"
        )
    files = []
    for path in sorted(args.output.iterdir()):
        if path.name != "manifest.json":
            files.append({"name": path.name, "size": path.stat().st_size, "sha256": sha256_file(path)})
    write_json(args.output / "manifest.json", {
        "status": "PASS", "batch": "B026", "task": "T096", "evaluation": "E135",
        "estimand": "core19", "core19_label_sha256": CORE19_LABEL_SHA256,
        "shared_data_manifest_sha256": manifest["shared_data_manifest_sha256"],
        "architecture_route_seed_cells": 18, "per_species_rows": 342,
        "paired_delta_rows": len(paired), "species_delta_rows": len(species_delta),
        "test_identity_equal_within_seed": True, "target_test_selection_use": False,
        "files": files,
    })
    print(json.dumps({"status": "PASS", "output": str(args.output), "cells": 18, "per_species_rows": 342}, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Compile the create-only B026 core19 paper evidence bundle."""

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ARCHITECTURES = ("satclip_bioclip", "sinr_coordinate")
ROUTES = ("target_only", "external_frozen", "external_then_target")
SEEDS = (42, 43, 44)
METRICS = ("average_precision", "f1", "auroc", "accuracy")
CORE19_LABEL_SHA256 = "9c532a8c693d1cf091fc3eecc1252313e9bdd5f94f374ee1b538498f7fecd8a8"
T_DF2_975 = 4.302652729911275
COLORS = {"target_only": "#4C78A8", "external_frozen": "#F58518", "external_then_target": "#54A24B"}


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path):
    return list(csv.DictReader(path.open(encoding="utf-8", newline="")))


def write_csv(path, fields, rows):
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, payload):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def seed_summary(rows, dimensions):
    groups = defaultdict(list)
    for row in rows:
        key = tuple(row[name] for name in dimensions)
        for metric in METRICS:
            groups[(key, metric)].append(float(row[metric]))
    output = []
    for (key, metric), values in sorted(groups.items()):
        if len(values) != 3:
            raise RuntimeError("spatial-seed replicate closure failure")
        values = np.asarray(values, dtype=np.float64)
        mean, sd = float(values.mean()), float(values.std(ddof=1))
        half = T_DF2_975 * sd / math.sqrt(3.0)
        row = {name: value for name, value in zip(dimensions, key)}
        row.update({"metric": metric, "seed_count": 3, "mean": mean, "sd": sd,
                    "ci95_low": mean - half, "ci95_high": mean + half, "df": 2})
        output.append(row)
    return output


def save_figure(fig, stem):
    fig.savefig(str(stem) + ".png", dpi=180, bbox_inches="tight", metadata={"Software": "B026 core19 compiler"})
    fig.savefig(str(stem) + ".pdf", bbox_inches="tight", metadata={"Creator": "B026 core19 compiler", "CreationDate": None})
    plt.close(fig)


def source_identity(path):
    return {"path": str(path), "size": path.stat().st_size, "sha256": sha256_file(path)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--standalone", type=Path, required=True)
    parser.add_argument("--fusion", type=Path, required=True)
    parser.add_argument("--curated", type=Path, required=True)
    parser.add_argument("--manifests", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    source_manifests = [args.standalone / "manifest.json", args.fusion / "manifest.json",
                        args.curated / "manifest.json", args.manifests / "manifest.json"]
    loaded = [json.loads(path.read_text(encoding="utf-8")) for path in source_manifests]
    if any(value.get("status") != "PASS" or value.get("core19_label_sha256") != CORE19_LABEL_SHA256
           for value in loaded):
        raise RuntimeError("source manifest/core19 closure failure")
    labels = read_csv(args.manifests / "label_mapping.csv")
    if len(labels) != 19 or any(row["target_label"] == "Saraca asoca" for row in labels):
        raise RuntimeError("core19 labels drift")

    standalone_macro = read_csv(args.standalone / "standalone_macro_by_seed.csv")
    standalone_species = read_csv(args.standalone / "standalone_per_species.csv")
    fusion_macro = read_csv(args.fusion / "macro_comparisons.csv")
    weights = read_csv(args.fusion / "weight_ledger.csv")
    if len(standalone_macro) != 18 or len(standalone_species) != 342 or len(fusion_macro) != 54 or len(weights) != 18:
        raise RuntimeError("E135/E136 arithmetic drift")

    args.output.mkdir(parents=True, exist_ok=False)
    tables = args.output / "tables"
    figures = args.output / "figures"
    tables.mkdir(exist_ok=False)
    figures.mkdir(exist_ok=False)

    # Coverage table: curated iNaturalist records and unique support cells by core19 species and region.
    support = read_csv(args.curated / "spatial_support.csv")
    lookup = {(row["region"], int(row["dataset_species_id"])): row for row in support
              if row["stage"] == "curated" and row["source"] == "all"}
    coverage = []
    for label in labels:
        species_id = int(label["dataset_species_id"])
        row = {"dataset_species_id": species_id, "target_label": label["target_label"]}
        for region in ("global", "india", "karnataka", "rajasthan", "target_1km_cell", "target_10km_cell"):
            value = lookup.get((region, species_id), {"records": 0, "unique_1km_cells": 0, "unique_10km_cells": 0})
            row[region + "_records"] = int(value["records"])
            row[region + "_unique_1km_cells"] = int(value["unique_1km_cells"])
            row[region + "_unique_10km_cells"] = int(value["unique_10km_cells"])
        coverage.append(row)
    coverage_fields = ["dataset_species_id", "target_label"] + [region + suffix
        for region in ("global", "india", "karnataka", "rajasthan", "target_1km_cell", "target_10km_cell")
        for suffix in ("_records", "_unique_1km_cells", "_unique_10km_cells")]
    write_csv(tables / "coverage_by_species.csv", coverage_fields, coverage)

    standalone_summary = seed_summary(standalone_macro, ("architecture", "route"))
    write_csv(tables / "standalone_macro_by_seed.csv", list(standalone_macro[0]), standalone_macro)
    write_csv(tables / "standalone_seed_summary.csv",
              ["architecture", "route", "metric", "seed_count", "mean", "sd", "ci95_low", "ci95_high", "df"],
              standalone_summary)
    write_csv(tables / "standalone_per_species.csv", list(standalone_species[0]), standalone_species)

    fusion_summary = seed_summary(fusion_macro, ("architecture", "route", "variant"))
    write_csv(tables / "fusion_macro_by_seed.csv", list(fusion_macro[0]), fusion_macro)
    write_csv(tables / "fusion_seed_summary.csv",
              ["architecture", "route", "variant", "metric", "seed_count", "mean", "sd", "ci95_low", "ci95_high", "df"],
              fusion_summary)
    write_csv(tables / "fusion_weight_ledger.csv", list(weights[0]), weights)

    fusion_deltas = []
    macro_lookup = {(row["architecture"], row["route"], int(row["seed"]), row["variant"]): row for row in fusion_macro}
    for architecture in ARCHITECTURES:
        for route in ROUTES:
            for seed in SEEDS:
                for comparator in ("visual_only", "prior_only"):
                    for metric in METRICS:
                        fused = float(macro_lookup[(architecture, route, seed, "fused")][metric])
                        base = float(macro_lookup[(architecture, route, seed, comparator)][metric])
                        fusion_deltas.append({"architecture": architecture, "route": route, "seed": seed,
                                              "comparison": "fused_minus_{}".format(comparator),
                                              "metric": metric, "delta": fused - base})
    write_csv(tables / "fusion_deltas_by_seed.csv",
              ["architecture", "route", "seed", "comparison", "metric", "delta"], fusion_deltas)

    fusion_species = []
    for architecture in ARCHITECTURES:
        for route in ROUTES:
            for seed in SEEDS:
                report = json.loads((args.fusion / architecture / route / "seed{}".format(seed) / "report.json").read_text(encoding="utf-8"))
                for variant in ("visual_only", "prior_only", "fused"):
                    for row in report["test_per_species"][variant]:
                        fusion_species.append(dict({"architecture": architecture, "route": route,
                                                    "seed": seed, "variant": variant}, **row))
    if len(fusion_species) != 1026:
        raise RuntimeError("fusion per-species arithmetic")
    species_fields = ["architecture", "route", "seed", "variant", "dataset_species_id", "target_label"] + list(METRICS) + ["threshold", "positives", "rows"]
    write_csv(tables / "fusion_per_species.csv", species_fields, fusion_species)

    species_lookup = {(row["architecture"], row["route"], int(row["seed"]), row["variant"], int(row["dataset_species_id"])): row
                      for row in fusion_species}
    species_delta = []
    for architecture in ARCHITECTURES:
        for route in ROUTES:
            for label in labels:
                species_id = int(label["dataset_species_id"])
                values = [float(species_lookup[(architecture, route, seed, "fused", species_id)]["average_precision"]) -
                          float(species_lookup[(architecture, route, seed, "visual_only", species_id)]["average_precision"])
                          for seed in SEEDS]
                species_delta.append({"architecture": architecture, "route": route,
                                      "dataset_species_id": species_id, "target_label": label["target_label"],
                                      "mean_fused_minus_visual_ap": float(np.mean(values)),
                                      "sd_fused_minus_visual_ap": float(np.std(values, ddof=1)),
                                      "nonnegative_seed_count": int(sum(value >= 0 for value in values))})
    write_csv(tables / "fusion_species_ap_deltas.csv",
              ["architecture", "route", "dataset_species_id", "target_label",
               "mean_fused_minus_visual_ap", "sd_fused_minus_visual_ap", "nonnegative_seed_count"], species_delta)

    curves = []
    for architecture in ARCHITECTURES:
        for route in ("target_only", "external_then_target"):
            for seed in SEEDS:
                cell = args.runs_root / architecture / route / "seed{}".format(seed)
                for path in sorted(cell.glob("curve_epoch_*.json")):
                    row = json.loads(path.read_text(encoding="utf-8"))
                    curves.append({"architecture": architecture, "route": route, "seed": seed,
                                   "epoch": row["epoch"], "train_loss": row["train_loss"],
                                   "validation_macro_ap": row["validation_macro_ap"],
                                   "source_sha256": sha256_file(path)})
    if len(curves) != 240:
        raise RuntimeError("target learning-curve closure")
    write_csv(tables / "learning_curves.csv",
              ["architecture", "route", "seed", "epoch", "train_loss", "validation_macro_ap", "source_sha256"], curves)

    # Figure 1: global occurrence support (log scale), ordered by record count.
    ordered = sorted(coverage, key=lambda row: row["global_records"])
    fig, ax = plt.subplots(figsize=(9.2, 6.5))
    y = np.arange(19)
    ax.barh(y, [row["global_records"] for row in ordered], color="#4C78A8", label="records")
    ax.scatter([row["global_unique_10km_cells"] for row in ordered], y, color="#E45756", s=24, label="unique 10 km cells")
    ax.set_yticks(y); ax.set_yticklabels([row["target_label"] for row in ordered], fontsize=8)
    ax.set_xscale("log"); ax.set_xlabel("Count (log scale)"); ax.set_title("Core19 iNaturalist occurrence support")
    ax.legend(frameon=False); ax.grid(axis="x", alpha=0.2)
    save_figure(fig, figures / "coverage_support")

    # Figure 2: standalone macro AP with seed-level uncertainty.
    ap_summary = [row for row in standalone_summary if row["metric"] == "average_precision"]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.5), sharey=True)
    for ax, architecture in zip(axes, ARCHITECTURES):
        rows = [row for row in ap_summary if row["architecture"] == architecture]
        x = np.arange(3)
        means = [row["mean"] for row in rows]
        low = [row["mean"] - row["ci95_low"] for row in rows]
        high = [row["ci95_high"] - row["mean"] for row in rows]
        ax.bar(x, means, color=[COLORS[row["route"]] for row in rows], alpha=0.9)
        ax.errorbar(x, means, yerr=[low, high], fmt="none", ecolor="black", capsize=4, lw=1)
        ax.set_xticks(x); ax.set_xticklabels([row["route"].replace("_", "\n") for row in rows], fontsize=8)
        ax.set_title(architecture.replace("_", " + ")); ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Macro average precision")
    fig.suptitle("Standalone core19 location priors (mean and df=2 t interval across spatial seeds)")
    save_figure(fig, figures / "standalone_macro_ap")

    # Figure 3: fused-minus-visual AP, preserving all three spatial replicates.
    ap_delta = [row for row in fusion_deltas if row["metric"] == "average_precision" and row["comparison"] == "fused_minus_visual_only"]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.5), sharey=True)
    rng = np.random.RandomState(0)
    for ax, architecture in zip(axes, ARCHITECTURES):
        for index, route in enumerate(ROUTES):
            values = [row["delta"] for row in ap_delta if row["architecture"] == architecture and row["route"] == route]
            ax.scatter(index + rng.uniform(-0.06, 0.06, len(values)), values, color=COLORS[route], s=32, zorder=3)
            ax.plot([index - 0.16, index + 0.16], [np.mean(values)] * 2, color="black", lw=2)
        ax.axhline(0, color="black", lw=0.8); ax.set_xticks(range(3))
        ax.set_xticklabels([route.replace("_", "\n") for route in ROUTES], fontsize=8)
        ax.set_title(architecture.replace("_", " + ")); ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Fused − visual-only macro AP")
    fig.suptitle("Frozen-visual fusion across spatial seeds (points are seeds 42/43/44)")
    save_figure(fig, figures / "fusion_macro_ap_delta")

    # Figure 4: validation curves; means only, with seeds retained in the table.
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.2), sharex=True)
    for row_index, architecture in enumerate(ARCHITECTURES):
        for col_index, route in enumerate(("target_only", "external_then_target")):
            ax = axes[row_index, col_index]
            for seed in SEEDS:
                rows = [row for row in curves if row["architecture"] == architecture and row["route"] == route and row["seed"] == seed]
                ax.plot([row["epoch"] for row in rows], [row["validation_macro_ap"] for row in rows], label="seed {}".format(seed), alpha=0.85)
            ax.set_title("{} / {}".format(architecture.replace("_", " + "), route.replace("_", " ")), fontsize=9)
            ax.grid(alpha=0.2)
    for ax in axes[-1]: ax.set_xlabel("Epoch")
    for ax in axes[:, 0]: ax.set_ylabel("Validation macro AP")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("Target-stage learning curves (validation only)")
    save_figure(fig, figures / "target_learning_curves")

    curation = json.loads((args.curated / "curation_summary.json").read_text(encoding="utf-8"))
    write_json(args.output / "source_provenance.json", {
        "batch": "B026", "estimand": "core19", "core19_label_sha256": CORE19_LABEL_SHA256,
        "accepted_external_source": "verified 2026-08-20 iNaturalist archive only",
        "gbif_bytes": 0, "withheld_rows": 0, "saraca_rows": 0,
        "curated_records": curation["curated_records"], "target_neighborhood_records_retained": curation["target_neighborhood_records_retained"],
        "geographic_exclusion": None, "external_data_include_target_regions": True,
        "source_manifests": [source_identity(path) for path in source_manifests],
    })

    ap_rows = [row for row in fusion_summary if row["metric"] == "average_precision" and row["variant"] == "fused"]
    with (args.output / "RESULTS.md").open("x", encoding="utf-8") as handle:
        handle.write("# B026 core19 location-prior evidence\n\n")
        handle.write("AP is primary; F1 and AUROC are supporting; accuracy is secondary. Spatial1km seeds 42/43/44 are the replicate unit and df=2 Student-t intervals describe between-split uncertainty, not population-level significance.\n\n")
        handle.write("The estimand has exactly 19 species. Saraca asoca is excluded because every verified archive row withheld information; the completed visual core20 benchmark remains immutable. The external occurrence source is only the verified 2026-08-20 iNaturalist archive. It includes Karnataka, Rajasthan, and target-neighborhood records, so results are a public external-occurrence prior and are not external-data-free geographic generalization.\n\n")
        handle.write("## Fused macro AP (mean across spatial seeds)\n\n")
        handle.write("| Architecture | Route | Mean AP | SD |\n|---|---|---:|---:|\n")
        for row in ap_rows:
            handle.write("| {} | {} | {:.4f} | {:.4f} |\n".format(row["architecture"], row["route"], row["mean"], row["sd"]))
        handle.write("\nAll visual-only, prior-only, and fused comparisons use the exact frozen-visual intersection; unavailable visual rows are excluded identically and never imputed. Fusion weights and thresholds use validation only; target test labels are evaluation-only.\n")

    files = []
    for path in sorted(args.output.rglob("*")):
        if path.is_file() and path.name != "manifest.json":
            files.append({"name": str(path.relative_to(args.output)), "size": path.stat().st_size,
                          "sha256": sha256_file(path), "upload_permitted": True})
    write_json(args.output / "manifest.json", {
        "status": "PASS", "batch": "B026", "task": "T098", "evaluation": "E137",
        "estimand": "core19", "core19_label_sha256": CORE19_LABEL_SHA256,
        "standalone_cells": 18, "standalone_per_species_rows": 342,
        "fusion_cells": 18, "fusion_comparison_rows": 54, "fusion_per_species_rows": 1026,
        "coverage_species_rows": 19, "spatial_seed_replicates": 3, "ci_df": 2,
        "primary_metric": "average_precision", "saraca_rows": 0, "gbif_bytes": 0,
        "raw_occurrence_files": 0, "model_weight_files": 0, "files": files,
    })
    print(json.dumps({"status": "PASS", "files": len(files), "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()

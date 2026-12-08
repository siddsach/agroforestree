#!/usr/bin/env python3
"""Validate one route config and emit portable, dependency-ordered runner steps."""

import argparse
import json
import shlex
from pathlib import Path


ARCHITECTURES = ("satclip_bioclip", "sinr_coordinate")
ROUTES = ("target_only", "external_frozen", "external_then_target")
SEEDS = (42, 43, 44)
CORE19_LABEL_SHA256 = "9c532a8c693d1cf091fc3eecc1252313e9bdd5f94f374ee1b538498f7fecd8a8"
SHARED_DATA_MANIFEST_SHA256 = "e553a6900ab3ec7c14567150c9b6f9895c8fefe6d1b3682db71a94025e2f9232"


def load_config(path):
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("architecture") not in ARCHITECTURES or config.get("route") not in ROUTES:
        raise RuntimeError("unsupported architecture/route")
    if config.get("seeds") != list(SEEDS):
        raise RuntimeError("target seeds must be exactly 42/43/44")
    if (config.get("estimand") != "core19" or config.get("core19_label_sha256") != CORE19_LABEL_SHA256
            or config.get("shared_data_manifest_sha256") != SHARED_DATA_MANIFEST_SHA256):
        raise RuntimeError("core19/shared-data digest closure mismatch")
    expected = ["target"] if config["route"] == "target_only" else ["external_global", "external_adapt", "target"]
    if config.get("phases") != expected:
        raise RuntimeError("route phase closure mismatch")
    return config


def command(step, config, manifests, output_root, git_commit, runner_sha256):
    values = [
        "python", "-m", "reproduction.location_prior_external_20260818.run_location_prior",
        "--architecture", config["architecture"], "--phase", step["phase"],
        "--seed", str(step["seed"]), "--manifests", str(manifests),
        "--output", str(output_root / step["output"]), "--git-commit", git_commit,
        "--runner-sha256", runner_sha256,
        "--max-epochs", str(config["max_epochs"]), "--batch-size", str(config["batch_size"]),
        "--learning-rate", str(config["learning_rate"]), "--weight-decay", str(config["weight_decay"]),
        "--dropout", str(config["dropout"]),
    ]
    if step.get("route"):
        values.extend(["--route", step["route"]])
    if step.get("initial_checkpoint"):
        values.extend(["--initial-checkpoint", step["initial_checkpoint"]])
    if config["architecture"] == "sinr_coordinate":
        values.extend(["--sinr-levels", str(config["sinr_levels"]), "--sinr-width", str(config["sinr_width"]), "--sinr-blocks", str(config["sinr_blocks"])])
    else:
        values.extend(["--projector-width", str(config["projector_width"]), "--temperature", str(config["temperature"])])
    return " ".join(shlex.quote(value) for value in values)


def plan(config):
    architecture, route = config["architecture"], config["route"]
    steps = []
    if route != "target_only":
        steps.extend([
            {"phase": "external_global", "seed": 20260818, "output": "{}/external_global".format(architecture)},
            {"phase": "external_adapt", "seed": 20260818, "output": "{}/external_adapt".format(architecture),
             "initial_checkpoint": "@{}/external_global/selected_checkpoint".format(architecture)},
        ])
    for seed in SEEDS:
        step = {"phase": "target", "route": route, "seed": seed,
                "output": "{}/{}/seed{}".format(architecture, route, seed)}
        if route != "target_only":
            step["initial_checkpoint"] = "@{}/external_adapt/selected_checkpoint".format(architecture)
        steps.append(step)
    return steps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--manifests", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--git-commit", required=True)
    parser.add_argument("--runner-sha256", required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    steps = plan(config)
    print(json.dumps({
        "status": "PASS", "dry_run": True, "estimand": "core19",
        "architecture": config["architecture"], "route": config["route"],
        "steps": [dict(step, command=command(step, config, args.manifests, args.output_root, args.git_commit, args.runner_sha256)) for step in steps],
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

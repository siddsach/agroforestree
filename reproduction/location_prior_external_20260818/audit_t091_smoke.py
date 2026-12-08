#!/usr/bin/env python3
"""Independently close one T091 continuous-versus-resumed GPU smoke."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


CORE19_LABEL_SHA256 = "9c532a8c693d1cf091fc3eecc1252313e9bdd5f94f374ee1b538498f7fecd8a8"


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--architecture", required=True)
    parser.add_argument("--resumed", type=Path, required=True)
    parser.add_argument("--continuous", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists():
        raise FileExistsError("create-only smoke report exists")
    resumed_checkpoint = args.resumed / "checkpoint_epoch_0002.pt"
    continuous_checkpoint = args.continuous / "checkpoint_epoch_0002.pt"
    resumed = torch.load(str(resumed_checkpoint), map_location="cpu")
    continuous = torch.load(str(continuous_checkpoint), map_location="cpu")
    if set(resumed["model_state"]) != set(continuous["model_state"]):
        raise RuntimeError("checkpoint key drift")
    unequal = [name for name in resumed["model_state"] if not torch.equal(resumed["model_state"][name], continuous["model_state"][name])]
    if unequal:
        raise RuntimeError("continuous/resume model mismatch: {}".format(unequal[:3]))
    prediction_rows = 0
    species_ids = set()
    for root in (args.resumed, args.continuous):
        manifest = read_json(root / "run_manifest.json")
        if (manifest["architecture"] != args.architecture or manifest["route"] != "target_only"
                or manifest["estimand"] != "core19" or manifest["core19_label_sha256"] != CORE19_LABEL_SHA256
                or manifest["target_test_selection_use"] is not False):
            raise RuntimeError("run manifest closure mismatch")
        completion = read_json(root / "completion_epoch_0002.json")
        if completion["status"] != "PASS" or completion["target_test_labels_used_for_training_or_selection"] is not False:
            raise RuntimeError("completion/leakage gate")
        for split in ("val", "test"):
            paths = list(root.glob("{}_predictions_through_0002_selected_*.csv".format(split)))
            if len(paths) != 1:
                raise RuntimeError("exact resumed-horizon prediction file absent")
            path = paths[0]
            for row in csv.DictReader(path.open(encoding="utf-8", newline="")):
                probability = float(row["probability"])
                if not np.isfinite(probability) or probability < 0.0 or probability > 1.0:
                    raise RuntimeError("non-finite/out-of-range prediction")
                species_ids.add(int(row["dataset_species_id"]))
                prediction_rows += 1
    if len(species_ids) != 19 or 78 in species_ids:
        raise RuntimeError("smoke predictions are not exact core19")
    payload = {
        "status": "PASS", "task": "T091", "evaluation": "E130",
        "architecture": args.architecture, "estimand": "core19",
        "core19_label_sha256": CORE19_LABEL_SHA256,
        "continuous_resume_epoch2_model_state_equal": True,
        "resumed_checkpoint_sha256": sha256_file(resumed_checkpoint),
        "continuous_checkpoint_sha256": sha256_file(continuous_checkpoint),
        "prediction_rows_checked": prediction_rows,
        "species_ids": sorted(species_ids), "target_test_selection_use": False,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

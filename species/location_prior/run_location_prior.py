#!/usr/bin/env python3
"""Train/evaluate the B026 core19 location priors with create-only checkpoints."""

import argparse
import csv
import hashlib
import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, accuracy_score
from torch.utils.data import DataLoader, Dataset

from reproduction.location_prior_external_20260818.location_prior_models import (
    SINRCoordinateModel, SatCLIPBioCLIPModel, focal_binary_loss,
    load_satclip_encoder, target_multilabel_loss, trainable_parameter_names,
)


ARCHITECTURES = ("satclip_bioclip", "sinr_coordinate")
ROUTES = ("target_only", "external_frozen", "external_then_target")
PHASES = ("external_global", "external_adapt", "target")
PIN_PATH = Path(__file__).with_name("dependency_pins.json")
PREDICTION_FIELDS = ["pixel_id", "seed", "split", "dataset_species_id", "target_label", "label", "probability"]
CORE19_LABEL_SHA256 = "9c532a8c693d1cf091fc3eecc1252313e9bdd5f94f374ee1b538498f7fecd8a8"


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


def write_json_exclusive(path, payload):
    with open(str(path), "x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, ensure_ascii=False)
        handle.write("\n")


def write_csv_exclusive(path, fields, rows):
    with open(str(path), "x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_json(path):
    with open(str(path), encoding="utf-8") as handle:
        return json.load(handle)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False


def verify_manifest_root(root):
    manifest_path = root / "manifest.json"
    manifest = read_json(manifest_path)
    if (manifest.get("status") != "PASS" or manifest.get("architectures_byte_identical") is not True
            or manifest.get("batch") != "B026" or manifest.get("estimand") != "core19"
            or manifest.get("core19_label_sha256") != CORE19_LABEL_SHA256):
        raise RuntimeError("T089 manifest gate")
    for row in manifest["files"]:
        path = root / row["name"]
        if not path.is_file() or path.stat().st_size != row["size"] or sha256_file(path) != row["sha256"]:
            raise RuntimeError("T089 file drift: {}".format(path))
    return manifest, sha256_file(manifest_path)


def load_labels(root):
    rows = list(csv.DictReader(open(str(root / "label_mapping.csv"), encoding="utf-8")))
    if (len(rows) != 19 or any(int(row["dataset_species_id"]) == 78 for row in rows)
            or core19_label_digest(rows) != CORE19_LABEL_SHA256):
        raise RuntimeError("core19 label mapping closure")
    rows.sort(key=lambda row: int(row["class_index"]))
    if [int(row["class_index"]) for row in rows] != list(range(19)):
        raise RuntimeError("class indices are not contiguous")
    return rows, {int(row["dataset_species_id"]): int(row["class_index"]) for row in rows}


class ExternalDataset(Dataset):
    def __init__(self, paths, class_by_species, limit=None):
        self.rows = []
        for path in paths:
            self.rows.extend(csv.DictReader(open(str(path), encoding="utf-8")))
        self.rows.sort(key=lambda row: row["sample_uid"])
        if limit is not None:
            grouped = defaultdict(list)
            for row in self.rows:
                grouped[(int(row["dataset_species_id"]), int(row["label"]))].append(row)
            self.rows = [row for key in sorted(grouped) for row in grouped[key][:int(limit)]]
        self.coordinates = torch.tensor([
            [float(row["latitude"]), float(row["longitude"])] for row in self.rows
        ], dtype=torch.float32)
        self.classes = torch.tensor([
            class_by_species[int(row["dataset_species_id"])] for row in self.rows
        ], dtype=torch.long)
        self.labels = torch.tensor([float(row["label"]) for row in self.rows], dtype=torch.float32)
        self.weights = torch.tensor([float(row["sample_weight"]) for row in self.rows], dtype=torch.float32)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.coordinates[index], self.classes[index], self.labels[index], self.weights[index], index


class TargetDataset(Dataset):
    def __init__(self, path, class_by_species, limit=None):
        self.rows = list(csv.DictReader(open(str(path), encoding="utf-8")))
        self.rows.sort(key=lambda row: row["pixel_id"])
        self.class_count = len(class_by_species)
        if limit is not None:
            grouped = defaultdict(list)
            for row in self.rows:
                grouped[int(row["location_prior_species_id"])].append(row)
            self.rows = [row for key in sorted(grouped) for row in grouped[key][:int(limit)]]
        self.coordinates = torch.tensor([
            [float(row["latitude"]), float(row["longitude"])] for row in self.rows
        ], dtype=torch.float32)
        self.is_core = torch.tensor([int(row["is_core19"]) for row in self.rows], dtype=torch.bool)
        self.classes = torch.tensor([
            class_by_species.get(int(row["location_prior_species_id"]), 0) for row in self.rows
        ], dtype=torch.long)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.coordinates[index], self.classes[index], self.is_core[index], index


def verify_asset(path, expected_size, expected_sha):
    path = Path(path)
    if not path.is_file() or path.stat().st_size != int(expected_size) or sha256_file(path) != expected_sha:
        raise RuntimeError("pinned dependency drift: {}".format(path))
    return path


def local_git_revision(repo):
    git_dir = repo / ".git"
    head = (git_dir / "HEAD").read_text(encoding="ascii").strip()
    if not head.startswith("ref: "):
        return head
    ref = head[5:]
    loose = git_dir / ref
    if loose.is_file():
        return loose.read_text(encoding="ascii").strip()
    for line in (git_dir / "packed-refs").read_text(encoding="ascii").splitlines():
        if line and not line.startswith(("#", "^")):
            revision, name = line.split(" ", 1)
            if name == ref:
                return revision
    raise RuntimeError("pinned SatCLIP repository HEAD cannot be resolved")


def build_model(architecture, labels, args, device):
    if architecture == "sinr_coordinate":
        return SINRCoordinateModel(
            classes=len(labels), levels=args.sinr_levels, width=args.sinr_width,
            blocks=args.sinr_blocks, dropout=args.dropout,
        ).to(device)
    pins = read_json(PIN_PATH)
    satclip = pins["satclip"]
    bioclip = pins["bioclip"]
    repo = Path(satclip["local_repo"])
    if not (repo / ".git").is_dir():
        raise RuntimeError("pinned SatCLIP repository absent")
    revision = local_git_revision(repo)
    if revision != satclip["source_commit"]:
        raise RuntimeError("pinned SatCLIP source revision drift")
    checkpoint = verify_asset(satclip["checkpoint_path"], satclip["checkpoint_size"], satclip["checkpoint_sha256"])
    bank_path = verify_asset(bioclip["core20_text_bank_path"], bioclip["core20_text_bank_size"], bioclip["core20_text_bank_sha256"])
    bank_file = np.load(str(bank_path), allow_pickle=False)
    expected_ids = [int(row["dataset_species_id"]) for row in labels]
    actual_ids = [int(value) for value in bank_file["species_ids"].tolist()]
    if len(actual_ids) != 20 or len(set(actual_ids)) != 20 or not set(expected_ids).issubset(set(actual_ids)):
        raise RuntimeError("BioCLIP immutable core20 text bank closure mismatch")
    source_revision = str(bank_file["source_revision"].tolist()[0])
    if source_revision != bioclip["model_revision"]:
        raise RuntimeError("BioCLIP text bank source revision drift")
    selection = [actual_ids.index(species_id) for species_id in expected_ids]
    bank = torch.tensor(bank_file["embeddings"][selection].astype(np.float32))
    encoder = load_satclip_encoder(repo / "satclip", checkpoint, device)
    with torch.no_grad():
        dimension = int(encoder(torch.zeros((1, 2), dtype=torch.float64, device=device)).shape[1])
    return SatCLIPBioCLIPModel(
        encoder, dimension, bank, hidden=args.projector_width, temperature=args.temperature,
    ).to(device)


def external_files(root, phase):
    if phase == "external_global":
        train = [root / "global_train_presence.csv", root / "global_train_background.csv"]
    elif phase == "external_adapt":
        train = [
            root / "india_adapt_presence.csv", root / "global_replay_presence.csv",
            root / "india_adapt_with_replay_background.csv",
        ]
    else:
        raise RuntimeError("external files requested for target phase")
    validation = [root / "global_validation_presence.csv", root / "global_validation_background.csv"]
    return train, validation


def external_validation_ap(model, dataset, batch_size, device):
    model.eval()
    class_count = int(model.class_bias.shape[0]) if hasattr(model, "class_bias") else int(model.head.out_features)
    labels = [[] for _ in range(class_count)]
    scores = [[] for _ in range(class_count)]
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    with torch.no_grad():
        for coordinates, classes, outcomes, _, _ in loader:
            probability = torch.sigmoid(model(coordinates.to(device))).cpu()
            selected = probability.gather(1, classes.reshape(-1, 1)).reshape(-1)
            for cls, outcome, score in zip(classes.tolist(), outcomes.tolist(), selected.tolist()):
                labels[cls].append(outcome)
                scores[cls].append(score)
    values = [average_precision_score(labels[index], scores[index]) for index in range(class_count) if len(set(labels[index])) == 2]
    if len(values) != class_count:
        raise RuntimeError("external validation lacks binary support for every class")
    return float(np.mean(values))


def target_probabilities(model, dataset, batch_size, device):
    model.eval()
    probabilities = []
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    with torch.no_grad():
        for coordinates, _, _, _ in loader:
            probabilities.append(torch.sigmoid(model(coordinates.to(device))).cpu().numpy())
    return np.concatenate(probabilities, axis=0)


def target_labels(dataset):
    matrix = np.zeros((len(dataset), dataset.class_count), dtype=np.int64)
    core = dataset.is_core.numpy()
    indices = dataset.classes.numpy()
    matrix[np.where(core)[0], indices[core]] = 1
    return matrix


def select_thresholds(y_true, probabilities):
    thresholds = []
    for index in range(y_true.shape[1]):
        best = (float("-inf"), 0.5)
        for threshold in np.linspace(0.01, 0.99, 99):
            value = f1_score(y_true[:, index], probabilities[:, index] >= threshold, zero_division=0)
            if value > best[0]:
                best = (float(value), float(threshold))
        thresholds.append(best[1])
    return thresholds


def target_metrics(y_true, probabilities, thresholds, labels):
    rows = []
    for index, label in enumerate(labels):
        y = y_true[:, index]
        score = probabilities[:, index]
        if len(np.unique(y)) != 2:
            raise RuntimeError("target split lacks binary support for {}".format(label["target_label"]))
        prediction = score >= thresholds[index]
        rows.append({
            "dataset_species_id": int(label["dataset_species_id"]), "target_label": label["target_label"],
            "average_precision": float(average_precision_score(y, score)),
            "f1": float(f1_score(y, prediction, zero_division=0)),
            "auroc": float(roc_auc_score(y, score)), "accuracy": float(accuracy_score(y, prediction)),
            "threshold": float(thresholds[index]), "positives": int(y.sum()), "rows": int(len(y)),
        })
    return rows


def evaluation_epoch_label(max_epochs, selected_epoch):
    return "through_{:04d}_selected_{:04d}".format(int(max_epochs), int(selected_epoch))


def save_checkpoint_exclusive(path, model, optimizer, epoch, payload):
    checkpoint = dict(payload)
    checkpoint.update({
        "epoch": int(epoch), "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
        "torch_rng_state": torch.get_rng_state(), "numpy_rng_state": np.random.get_state(),
        "python_rng_state": random.getstate(),
        "cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    })
    with open(str(path), "xb") as handle:
        torch.save(checkpoint, handle)


def load_checkpoint(path, model, optimizer=None):
    checkpoint = torch.load(str(path), map_location="cpu")
    model.load_state_dict(checkpoint["model_state"])
    if optimizer is not None and checkpoint.get("optimizer_state") is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state"])
    torch.set_rng_state(checkpoint["torch_rng_state"])
    if checkpoint.get("cuda_rng_state_all") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state_all"])
    np.random.set_state(checkpoint["numpy_rng_state"])
    random.setstate(checkpoint["python_rng_state"])
    return checkpoint


def latest_checkpoint(output):
    paths = sorted(output.glob("checkpoint_epoch_*.pt"))
    return paths[-1] if paths else None


def run_training(model, optimizer, train_dataset, validation_fn, args, device, output, ancestry):
    start_epoch = 0
    if args.resume:
        checkpoint_path = latest_checkpoint(output)
        if checkpoint_path is None:
            raise RuntimeError("resume requested without checkpoint")
        checkpoint = load_checkpoint(checkpoint_path, model, optimizer)
        start_epoch = int(checkpoint["epoch"])
    curves = [
        read_json(path)
        for path in sorted(output.glob("curve_epoch_*.json"))
    ]
    if curves:
        best_curve = max(curves, key=lambda row: (row["validation_macro_ap"], -row["epoch"]))
        best_ap, best_epoch = float(best_curve["validation_macro_ap"]), int(best_curve["epoch"])
    else:
        best_ap, best_epoch = float("-inf"), None
    for epoch in range(start_epoch + 1, args.max_epochs + 1):
        model.train()
        losses = []
        generator = torch.Generator().manual_seed(args.seed + epoch)
        train_loader = DataLoader(
            train_dataset, batch_size=args.batch_size, shuffle=True,
            generator=generator, num_workers=0,
        )
        for batch in train_loader:
            coordinates = batch[0].to(device)
            logits = model(coordinates)
            if args.phase == "target":
                loss = target_multilabel_loss(logits, batch[1].to(device), batch[2].to(device))
            else:
                loss = focal_binary_loss(
                    logits, batch[1].to(device), batch[2].to(device), batch[3].to(device)
                )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([parameter for parameter in model.parameters() if parameter.requires_grad], 5.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        validation_ap = float(validation_fn())
        if not np.isfinite(validation_ap) or not losses or not np.isfinite(losses).all():
            raise RuntimeError("non-finite training curve")
        curve = {"epoch": epoch, "train_loss": float(np.mean(losses)), "validation_macro_ap": validation_ap}
        curves.append(curve)
        if validation_ap > best_ap:
            best_ap, best_epoch = validation_ap, epoch
        checkpoint_path = output / "checkpoint_epoch_{:04d}.pt".format(epoch)
        save_checkpoint_exclusive(checkpoint_path, model, optimizer, epoch, ancestry)
        write_json_exclusive(output / "curve_epoch_{:04d}.json".format(epoch), curve)
    if best_epoch is None:
        raise RuntimeError("no selected epoch")
    selection = {
        "selection_labels": "validation_only", "best_epoch_in_this_invocation": best_epoch,
        "best_validation_macro_ap": best_ap, "epochs": curves,
    }
    write_json_exclusive(output / "selection_through_epoch_{:04d}.json".format(args.max_epochs), selection)
    return output / "checkpoint_epoch_{:04d}.pt".format(best_epoch), selection


def emit_target_evaluation(model, manifests, seed, batch_size, device, output, epoch_label, labels, class_by_species, limit=None):
    validation = TargetDataset(manifests / "target_seed{}_val.csv".format(seed), class_by_species, limit)
    test = TargetDataset(manifests / "target_seed{}_test.csv".format(seed), class_by_species, limit)
    val_prob = target_probabilities(model, validation, batch_size, device)
    test_prob = target_probabilities(model, test, batch_size, device)
    val_y, test_y = target_labels(validation), target_labels(test)
    thresholds = select_thresholds(val_y, val_prob)
    val_metrics = target_metrics(val_y, val_prob, thresholds, labels)
    test_metrics = target_metrics(test_y, test_prob, thresholds, labels)
    for split, dataset, y_true, probability in (
            ("val", validation, val_y, val_prob), ("test", test, test_y, test_prob)):
        rows = []
        for row_index, source in enumerate(dataset.rows):
            for class_index, label in enumerate(labels):
                rows.append({
                    "pixel_id": source["pixel_id"], "seed": seed, "split": split,
                    "dataset_species_id": int(label["dataset_species_id"]), "target_label": label["target_label"],
                    "label": int(y_true[row_index, class_index]),
                    "probability": "{:.12g}".format(float(probability[row_index, class_index])),
                })
        write_csv_exclusive(output / "{}_predictions_{}.csv".format(split, epoch_label), PREDICTION_FIELDS, rows)
    report = {
        "selection": {"source": "target_validation_only", "thresholds": thresholds},
        "validation_per_species": val_metrics, "test_per_species": test_metrics,
        "validation_macro": {metric: float(np.mean([row[metric] for row in val_metrics])) for metric in ("average_precision", "f1", "auroc", "accuracy")},
        "test_macro": {metric: float(np.mean([row[metric] for row in test_metrics])) for metric in ("average_precision", "f1", "auroc", "accuracy")},
        "test_labels_used_for_training_or_selection": False,
    }
    write_json_exclusive(output / "target_evaluation_{}.json".format(epoch_label), report)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--architecture", choices=ARCHITECTURES, required=True)
    parser.add_argument("--phase", choices=PHASES, required=True)
    parser.add_argument("--route", choices=ROUTES)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--manifests", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--git-commit", required=True)
    parser.add_argument("--runner-sha256", required=True)
    parser.add_argument("--initial-checkpoint", type=Path)
    parser.add_argument("--max-epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--smoke-limit", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--sinr-levels", type=int, default=12)
    parser.add_argument("--sinr-width", type=int, default=256)
    parser.add_argument("--sinr-blocks", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--projector-width", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.07)
    args = parser.parse_args()
    actual_runner_sha256 = sha256_file(Path(__file__).resolve())
    if actual_runner_sha256 != args.runner_sha256:
        raise RuntimeError("declared/current runner SHA256 mismatch")
    if args.phase == "target" and args.route is None:
        raise RuntimeError("target phase requires route")
    if args.phase != "target" and args.route is not None:
        raise RuntimeError("external phase does not use a route label")
    if args.seed not in (42, 43, 44, 20260818):
        raise RuntimeError("unapproved seed")
    manifest, manifest_sha = verify_manifest_root(args.manifests)
    labels, class_by_species = load_labels(args.manifests)
    if args.resume:
        if not args.output.is_dir():
            raise RuntimeError("resume output absent")
    else:
        args.output.mkdir(parents=True, exist_ok=False)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(args.architecture, labels, args, device)
    initial_sha = None
    if args.initial_checkpoint is not None:
        initial_sha = sha256_file(args.initial_checkpoint)
        load_checkpoint(args.initial_checkpoint, model)
    elif args.phase == "external_adapt" or (args.phase == "target" and args.route in ("external_frozen", "external_then_target")):
        raise RuntimeError("phase/route requires external initial checkpoint")
    run_manifest = {
        "schema_version": 2, "batch": "B026", "task": "T090+", "architecture": args.architecture,
        "phase": args.phase, "route": args.route, "seed": args.seed, "git_commit": args.git_commit,
        "runner_sha256": actual_runner_sha256,
        "manifest_sha256": manifest_sha, "shared_data_manifest_sha256": manifest["shared_data_manifest_sha256"],
        "initial_checkpoint": str(args.initial_checkpoint) if args.initial_checkpoint else None,
        "initial_checkpoint_sha256": initial_sha, "device": str(device), "command": sys.argv,
        "trainable_parameters": trainable_parameter_names(model), "target_test_selection_use": False,
        "estimand": "core19", "core19_label_sha256": CORE19_LABEL_SHA256,
        "dependency_pins_sha256": sha256_file(PIN_PATH),
    }
    if not args.resume:
        write_json_exclusive(args.output / "run_manifest.json", run_manifest)
    else:
        existing = read_json(args.output / "run_manifest.json")
        for key in ("architecture", "phase", "route", "seed", "manifest_sha256", "initial_checkpoint_sha256"):
            if existing.get(key) != run_manifest.get(key):
                raise RuntimeError("resume ancestry drift: {}".format(key))

    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.learning_rate, weight_decay=args.weight_decay,
    )
    ancestry = {
        "architecture": args.architecture, "phase": args.phase, "route": args.route, "seed": args.seed,
        "git_commit": args.git_commit, "manifest_sha256": manifest_sha,
        "shared_data_manifest_sha256": manifest["shared_data_manifest_sha256"],
        "core19_label_sha256": CORE19_LABEL_SHA256,
        "initial_checkpoint_sha256": initial_sha,
    }
    if args.phase in ("external_global", "external_adapt"):
        train_paths, validation_paths = external_files(args.manifests, args.phase)
        train_data = ExternalDataset(train_paths, class_by_species, args.smoke_limit)
        validation_data = ExternalDataset(validation_paths, class_by_species, args.smoke_limit)
        validation_fn = lambda: external_validation_ap(model, validation_data, args.batch_size, device)
        selected, selection = run_training(model, optimizer, train_data, validation_fn, args, device, args.output, ancestry)
        write_json_exclusive(args.output / "completion_epoch_{:04d}.json".format(args.max_epochs), {
            "status": "PASS", "selected_checkpoint": str(selected), "selected_checkpoint_sha256": sha256_file(selected),
            "selection": selection, "target_rows_used": 0,
        })
    elif args.route == "external_frozen":
        if args.resume:
            raise RuntimeError("external_frozen evaluation has no resume training")
        report = emit_target_evaluation(
            model, args.manifests, args.seed, args.batch_size, device, args.output,
            "frozen", labels, class_by_species, args.smoke_limit,
        )
        write_json_exclusive(args.output / "completion_frozen.json", {
            "status": "PASS", "initial_checkpoint_sha256": initial_sha,
            "checkpoint_changed": False, "test_macro": report["test_macro"],
        })
    else:
        target_train = TargetDataset(args.manifests / "target_seed{}_train.csv".format(args.seed), class_by_species, args.smoke_limit)
        target_validation = TargetDataset(args.manifests / "target_seed{}_val.csv".format(args.seed), class_by_species, args.smoke_limit)
        validation_fn = lambda: float(np.mean([
            row["average_precision"] for row in target_metrics(
                target_labels(target_validation),
                target_probabilities(model, target_validation, args.batch_size, device),
                [0.5] * len(labels), labels,
            )
        ]))
        selected, selection = run_training(model, optimizer, target_train, validation_fn, args, device, args.output, ancestry)
        load_checkpoint(selected, model)
        report = emit_target_evaluation(
            model, args.manifests, args.seed, args.batch_size, device, args.output,
            evaluation_epoch_label(args.max_epochs, selection["best_epoch_in_this_invocation"]),
            labels, class_by_species, args.smoke_limit,
        )
        write_json_exclusive(args.output / "completion_epoch_{:04d}.json".format(args.max_epochs), {
            "status": "PASS", "selected_checkpoint": str(selected), "selected_checkpoint_sha256": sha256_file(selected),
            "selection": selection, "test_macro": report["test_macro"],
            "target_train_only_fit": True, "target_validation_only_selection": True,
            "target_test_labels_used_for_training_or_selection": False,
        })


if __name__ == "__main__":
    main()

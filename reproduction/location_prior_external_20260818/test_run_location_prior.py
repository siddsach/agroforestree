#!/usr/bin/env python3
"""Container tests for B026 core19 runner metrics, checkpoint, and route guards."""

import tempfile
import unittest
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from reproduction.location_prior_external_20260818.location_prior_models import SINRCoordinateModel
from reproduction.location_prior_external_20260818.run_location_prior import (
    ROUTES, load_checkpoint, save_checkpoint_exclusive, select_thresholds,
    target_metrics, run_training, set_seed, evaluation_epoch_label,
)


class TinyTarget(Dataset):
    def __init__(self):
        self.coordinates = torch.tensor([[10.0, 70.0], [11.0, 71.0], [12.0, 72.0], [13.0, 73.0]])

    def __len__(self):
        return len(self.coordinates)

    def __getitem__(self, index):
        return self.coordinates[index], torch.tensor(index % 2), torch.tensor(True), index


class RunnerTests(unittest.TestCase):
    def test_exact_three_routes(self):
        self.assertEqual(ROUTES, ("target_only", "external_frozen", "external_then_target"))

    def test_evaluation_label_is_unique_across_resume_horizons(self):
        self.assertEqual(evaluation_epoch_label(1, 1), "through_0001_selected_0001")
        self.assertEqual(evaluation_epoch_label(2, 1), "through_0002_selected_0001")

    def test_validation_thresholds_feed_all_metrics(self):
        y = np.zeros((8, 19), dtype=np.int64)
        scores = np.zeros((8, 19), dtype=np.float64)
        labels = []
        for index in range(19):
            y[index % 8, index] = 1
            scores[:, index] = np.linspace(0.1, 0.8, 8)
            scores[index % 8, index] = 0.99
            labels.append({"dataset_species_id": index + 1, "target_label": "s{}".format(index)})
        thresholds = select_thresholds(y, scores)
        rows = target_metrics(y, scores, thresholds, labels)
        self.assertEqual(len(rows), 19)
        self.assertTrue(all(np.isfinite(row["average_precision"]) for row in rows))

    def test_checkpoint_roundtrip_preserves_current_model(self):
        root = Path(tempfile.mkdtemp(prefix="b023_model_checkpoint_"))
        path = root / "checkpoint_epoch_0001.pt"
        model = SINRCoordinateModel(classes=19, levels=2, width=8, blocks=1, dropout=0.0)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        before = model(torch.tensor([[12.0, 77.0]])).detach().clone()
        save_checkpoint_exclusive(path, model, optimizer, 1, {"manifest_sha256": "x"})
        for parameter in model.parameters():
            parameter.data.add_(1.0)
        checkpoint = load_checkpoint(path, model, optimizer)
        after = model(torch.tensor([[12.0, 77.0]])).detach()
        self.assertEqual(checkpoint["epoch"], 1)
        self.assertTrue(torch.equal(before, after))
        with self.assertRaises(FileExistsError):
            save_checkpoint_exclusive(path, model, optimizer, 1, {})

    def test_epoch_seeded_resume_matches_continuous_training(self):
        continuous_root = Path(tempfile.mkdtemp(prefix="b023_continuous_"))
        resumed_root = Path(tempfile.mkdtemp(prefix="b023_resumed_"))
        data = TinyTarget()
        set_seed(7)
        base = SINRCoordinateModel(classes=19, levels=2, width=8, blocks=1, dropout=0.0)
        initial = {key: value.clone() for key, value in base.state_dict().items()}

        continuous = SINRCoordinateModel(classes=19, levels=2, width=8, blocks=1, dropout=0.0)
        continuous.load_state_dict(initial)
        continuous_optimizer = torch.optim.AdamW(continuous.parameters(), lr=0.001)
        args = SimpleNamespace(resume=False, max_epochs=2, phase="target", batch_size=2, seed=7)
        validation = lambda: float(torch.sigmoid(continuous(data.coordinates))[:, 0].mean().detach())
        run_training(continuous, continuous_optimizer, data, validation, args, torch.device("cpu"), continuous_root, {})

        resumed = SINRCoordinateModel(classes=19, levels=2, width=8, blocks=1, dropout=0.0)
        resumed.load_state_dict(initial)
        resumed_optimizer = torch.optim.AdamW(resumed.parameters(), lr=0.001)
        first = SimpleNamespace(resume=False, max_epochs=1, phase="target", batch_size=2, seed=7)
        resumed_validation = lambda: float(torch.sigmoid(resumed(data.coordinates))[:, 0].mean().detach())
        run_training(resumed, resumed_optimizer, data, resumed_validation, first, torch.device("cpu"), resumed_root, {})
        second = SimpleNamespace(resume=True, max_epochs=2, phase="target", batch_size=2, seed=7)
        run_training(resumed, resumed_optimizer, data, resumed_validation, second, torch.device("cpu"), resumed_root, {})

        continuous_state = torch.load(str(continuous_root / "checkpoint_epoch_0002.pt"), map_location="cpu")["model_state"]
        resumed_state = torch.load(str(resumed_root / "checkpoint_epoch_0002.pt"), map_location="cpu")["model_state"]
        self.assertTrue(all(torch.equal(continuous_state[key], resumed_state[key]) for key in continuous_state))


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""Non-network tests for the shared B026/T089 core19 sampling contract."""

import importlib.util
import unittest
from pathlib import Path


PATH = Path(__file__).with_name("prepare_training_manifests.py")
SPEC = importlib.util.spec_from_file_location("prepare_training_manifests", str(PATH))
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


def row(uid, species, cell1, cell10, india=0):
    return {
        "occurrence_uid": uid, "dataset_species_id": str(species), "target_label": "species{}".format(species),
        "latitude": "12", "longitude": "77", "cell_1km": cell1, "cell_10km": cell10,
        "source": "gbif", "is_india": str(india),
    }


class TrainingManifestTests(unittest.TestCase):
    def test_spatial_split_has_no_within_species_cell_overlap(self):
        rows = [row("r{}".format(i), 2, "a{}".format(i), "b{}".format(i)) for i in range(30)]
        train, validation, cells = module.split_external_cells(rows)
        self.assertTrue(train and validation)
        self.assertFalse(cells[2]["train"] & cells[2]["validation"])

    def test_balancing_caps_dense_cells_without_erasing_cells(self):
        rows = [row("r{}".format(i), 2, "dense", "ten") for i in range(20)]
        rows += [row("s{}".format(i), 2, "rare{}".format(i), "ten{}".format(i)) for i in range(3)]
        selected = module.balanced_select(rows, 2, 100, "test")
        self.assertEqual(sum(item["cell_1km"] == "dense" for item in selected), 2)
        self.assertEqual(sum(item["cell_1km"].startswith("rare") for item in selected), 3)

    def test_background_never_uses_known_focal_cell(self):
        presence_source = row("p", 2, "p1", "known")
        presence_source["sample_weight"] = "1"
        presence = module.presence_rows([presence_source], "global_train", "train")
        candidate = row("c", 3, "c1", "other")
        background = module.target_group_background(presence, [candidate], {2: {"known"}, 3: {"other"}}, "global_train")
        self.assertEqual(background[0]["label"], 0)
        self.assertEqual(background[0]["cell_10km"], "other")

    def test_replay_caps_at_positive_available_support_and_ledgers_ratio(self):
        global_train = [row("outside{}".format(i), 2, "c{}".format(i), "t{}".format(i)) for i in range(3)]
        replay, support = module.select_replay(global_train, {2: 20})
        self.assertEqual(len(replay), 3)
        self.assertEqual(support[0]["desired_replay_records"], 5)
        self.assertEqual(support[0]["selected_replay_records"], 3)
        self.assertTrue(support[0]["support_capped"])
        with self.assertRaises(RuntimeError):
            module.select_replay([], {2: 20})

    def test_protocol_is_shared_and_test_is_evaluation_only(self):
        source = PATH.read_text(encoding="utf-8")
        self.assertIn('ARCHITECTURES = ("satclip_bioclip", "sinr_coordinate")', source)
        self.assertIn("CORE19_LABEL_SHA256", source)
        self.assertIn('"is_core19"', source)
        self.assertNotIn('"is_core20"', source)
        self.assertIn('"public external-occurrence prior"', source)
        self.assertIn('"test": "evaluation only"', source)
        self.assertIn('"target_test_used_for_training_or_selection": False', source)
        self.assertIn('"geographic_exclusion": None', source)
        for forbidden in ("unlink(", "remove(", "rmtree(", "gsutil", "gcloud"):
            self.assertNotIn(forbidden, source)


if __name__ == "__main__":
    unittest.main()

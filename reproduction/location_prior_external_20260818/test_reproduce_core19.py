#!/usr/bin/env python3

import json
import importlib.util
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

PATH = Path(__file__).with_name("reproduce_core19.py")
SPEC = importlib.util.spec_from_file_location("reproduce_core19", str(PATH))
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


class ReproduceCore19Tests(unittest.TestCase):
    def test_dry_plans_are_nonnetwork_and_complete(self):
        config, roots = module.resolve_roots(module.HERE / "config.example.json", True)
        demo = module.demo_plan(config, roots)
        full = module.full_plan(config, roots)
        self.assertEqual(len(demo), 4)
        self.assertEqual(len(full), 27)  # fetch replaces admit + 3 curation stages (30 with frozen_archive)
        names = {row["name"] for row in full}
        self.assertIn("fetch_curated_package", names)  # B029 T135 default: published curated package
        self.assertNotIn("admit_frozen_archive", names)
        self.assertIn("compile_paper_bundle", names)
        for architecture in module.ARCHITECTURES:
            for route in module.ROUTES:
                for seed in module.SEEDS:
                    self.assertIn("{}_{}_seed{}".format(architecture, route, seed), names)
        self.assertNotIn("gbif", json.dumps(full).lower())
        self.assertNotIn("saraca asoca", json.dumps(full).lower())

    def test_frozen_archive_source_keeps_the_archive_replay_route(self):
        with tempfile.TemporaryDirectory(prefix="core19_cfg_") as tmp:
            cfg = module.read_json(module.HERE / "config.example.json")
            cfg["external_occurrence_source"] = "frozen_archive"
            path = Path(tmp) / "config.json"
            path.write_text(json.dumps(cfg), encoding="utf-8")
            config, roots = module.resolve_roots(path, True)
            names = [row["name"] for row in module.full_plan(config, roots)]
            self.assertEqual(names[0], "admit_frozen_archive")
            self.assertEqual(len(names), 30)
            self.assertNotIn("fetch_curated_package", names)

    def test_curated_package_pin_is_complete(self):
        pin = module.read_json(module.HERE.parent / "inat_curated_snapshot_release_20261026" / "package_pin.json")
        for key in ("doi", "download_url", "zip_name", "zip_bytes", "zip_sha256", "curated_manifest_sha256",
                    "sha256sums_sha256"):
            self.assertIn(key, pin)
        self.assertEqual(len(pin["zip_sha256"]), 64)

    def test_manifest_resume_is_verify_skip_and_drift_fails(self):
        with tempfile.TemporaryDirectory(prefix="core19_resume_") as tmp:
            root = Path(tmp) / "stage"; root.mkdir()
            (root / "manifest.json").write_text(json.dumps({"status": "PASS", "task": "T098",
                "core19_label_sha256": module.CORE19}), encoding="utf-8")
            row = module.stage("paper", ["never"], root, "T098")
            self.assertEqual(row["action"], "verify_skip")
            (root / "manifest.json").write_text(json.dumps({"status": "PASS", "task": "T098",
                "core19_label_sha256": "drift"}), encoding="utf-8")
            with self.assertRaises(SystemExit):
                module.stage("paper", ["never"], root, "T098")

    def test_lock_and_dependency_pins_agree(self):
        lock = module.read_json(module.LOCK)
        pins = module.read_json(module.HERE / "dependency_pins.json")
        self.assertEqual(lock["core19_label_sha256"], pins["core19_label_sha256"])
        self.assertEqual(lock["core19_label_sha256"], module.CORE19)
        self.assertEqual(lock["container"]["sha256"], "2db8d6797871bdc216bcf3a1ecb600b32b07e4cabaa5aea7b4dfb3e6dc39753a")


if __name__ == "__main__":
    unittest.main()

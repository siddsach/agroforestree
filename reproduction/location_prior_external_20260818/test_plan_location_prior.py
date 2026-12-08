#!/usr/bin/env python3

import json
import tempfile
import unittest
from pathlib import Path

from reproduction.location_prior_external_20260818.plan_location_prior import load_config, plan


class PlanTests(unittest.TestCase):
    def test_exact_six_route_configs(self):
        root = Path(__file__).with_name("configs")
        paths = sorted(root.glob("*.json"))
        self.assertEqual(len(paths), 6)
        pairs = set()
        for path in paths:
            config = load_config(path)
            pairs.add((config["architecture"], config["route"]))
            steps = plan(config)
            self.assertEqual([step["seed"] for step in steps if step["phase"] == "target"], [42, 43, 44])
        self.assertEqual(len(pairs), 6)

    def test_invalid_seed_set_fails_closed(self):
        root = Path(tempfile.mkdtemp()) / "bad.json"
        root.write_text(json.dumps({"architecture": "sinr_coordinate", "route": "target_only", "seeds": [42], "phases": ["target"]}))
        with self.assertRaises(RuntimeError):
            load_config(root)


if __name__ == "__main__":
    unittest.main()

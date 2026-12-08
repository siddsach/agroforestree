#!/usr/bin/env python3
"""Focused no-network regressions for B026/T106/E146."""

import importlib.util
import tempfile
import unittest
from pathlib import Path


PATH = Path(__file__).with_name("admit_inaturalist_core19_snapshot.py")
SPEC = importlib.util.spec_from_file_location("admit_inaturalist_core19_snapshot", str(PATH))
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


class Core19AdmissionTests(unittest.TestCase):
    def test_label_digest_is_order_independent_and_exact(self):
        rows = [{"dataset_species_id": 3, "target_label": "B"}, {"dataset_species_id": 2, "target_label": "A"}]
        self.assertEqual(module.label_digest(rows), module.label_digest(list(reversed(rows))))
        self.assertNotEqual(module.label_digest(rows), module.label_digest([rows[0], dict(rows[1], target_label="changed")]))

    def test_create_only_helpers_refuse_existing_files(self):
        with tempfile.TemporaryDirectory(prefix="b026_create_only_") as root:
            path = Path(root) / "value"
            module.write_bytes_exclusive(path, b"one")
            with self.assertRaises(FileExistsError):
                module.write_bytes_exclusive(path, b"two")

    def test_source_has_no_network_delete_gbif_copy_or_core20_claim(self):
        source = PATH.read_text(encoding="utf-8")
        for forbidden in ("urlopen", "requests.", "urllib.request", "boto3", "unlink(", "remove(", "rmtree(", "gsutil", "gcloud"):
            self.assertNotIn(forbidden, source)
        self.assertIn('"gbif_bytes_admitted": 0', source)
        self.assertIn('"withheld_rows_used": 0', source)
        self.assertIn('"estimand": "core19"', source)

    def test_exact_authority_constants(self):
        self.assertEqual(module.SARACA_ID, 78)
        self.assertEqual(module.SARACA_LABEL, "Saraca asoca")
        self.assertEqual(module.EXPECTED_ARCHIVE_BYTES, 28145674704)
        self.assertEqual(module.ARCHIVE_SHA256, "b0e8c39f3c02698e3d21d0c0321bf15ff1ed0767a949d9f163a656c4f74bacd7")


if __name__ == "__main__":
    unittest.main()

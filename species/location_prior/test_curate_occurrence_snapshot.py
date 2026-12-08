#!/usr/bin/env python3
"""Non-network tests for B023/T088 deterministic curation semantics."""

import importlib.util
import unittest
from pathlib import Path


PATH = Path(__file__).with_name("curate_occurrence_snapshot.py")
SPEC = importlib.util.spec_from_file_location("curate_occurrence_snapshot", str(PATH))
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


class CurationTests(unittest.TestCase):
    def test_canonical_decimal_is_exact_not_rounded(self):
        self.assertEqual(module.canonical_decimal("77.1000"), "77.1")
        self.assertNotEqual(module.canonical_decimal("77.1000001"), module.canonical_decimal("77.1"))

    def test_equal_area_cell_is_stable_and_has_two_scales(self):
        one = module.equal_area_cell("12.1", "77.1", 1000)
        ten = module.equal_area_cell("12.1", "77.1", 10000)
        self.assertTrue(one.startswith("sinusoidal_1000m_"))
        self.assertTrue(ten.startswith("sinusoidal_10000m_"))
        self.assertEqual(one, module.equal_area_cell(12.1, 77.1, 1000))

    def test_event_instants_normalize_to_utc(self):
        instant, date = module.parse_event("2020-01-02T05:30:00+05:30")
        self.assertEqual(instant, "2020-01-02T00:00:00Z")
        self.assertEqual(date, "2020-01-02")

    def test_inaturalist_identifier_is_recovered_from_gbif_reference(self):
        tokens = module.stable_identifier_tokens("gbif", {
            "occurrenceID": "x", "references": "https://www.inaturalist.org/observations/12345",
        })
        self.assertIn("inat:12345", tokens)

    def test_archive_identifier_is_recovered_for_cross_source_dedup(self):
        tokens = module.stable_identifier_tokens("inaturalist", {
            "id": "3bb7cc0e-1234-4abc-8abc-0123456789ab",
            "occurrenceID": "https://www.inaturalist.org/observations/12345",
        })
        self.assertIn("inat:12345", tokens)
        self.assertIn("uuid:3bb7cc0e-1234-4abc-8abc-0123456789ab", tokens)

    def test_archive_license_urls_normalize_to_allowed_codes(self):
        self.assertEqual(
            module.normalized_inaturalist_license("http://creativecommons.org/licenses/by-nc/4.0/"),
            "cc-by-nc",
        )
        self.assertEqual(
            module.normalized_inaturalist_license("https://creativecommons.org/publicdomain/zero/1.0/"),
            "cc0",
        )

    def test_archive_record_normalizes_without_geographic_exclusion(self):
        taxonomy = {2: {
            "target_label": "Aegle marmelos",
            "inat_taxon_id": 325928,
            "gbif_taxon_key": 5421195,
        }}
        record = {
            "id": "3bb7cc0e-1234-4abc-8abc-0123456789ab",
            "occurrenceID": "https://www.inaturalist.org/observations/12345",
            "taxonID": "https://www.inaturalist.org/taxa/325928",
            "decimalLatitude": "12.1", "decimalLongitude": "77.1",
            "license": "http://creativecommons.org/licenses/by/4.0/",
            "informationWithheld": "", "eventDate": "2025-01-02",
            "countryCode": "IN", "stateProvince": "Karnataka",
            "recordedBy": "Observer", "basisOfRecord": "HumanObservation",
        }
        meta = {
            "dataset_species_id": 2, "target_label": "Aegle marmelos",
            "response_sha256": "a" * 64, "transport": "weekly_archive",
        }
        page = module.RAW_ROOT / "inaturalist_archive/extractions/run_001/species_002.csv"
        row = module.base_normalize("inaturalist", meta, page, 0, record, taxonomy)
        self.assertEqual(row["failures"], [])
        self.assertEqual((row["is_india"], row["is_karnataka"], row["is_rajasthan"]), (1, 1, 0))
        self.assertEqual(row["dataset_key"], "inaturalist-weekly-dwca-2026-08-20")

    def test_b026_core19_raw_contract_is_the_only_t088_admission(self):
        source = PATH.read_text(encoding="utf-8")
        self.assertIn('manifest.get("evaluation") != "E146"', source)
        self.assertIn('manifest.get("gbif_bytes_admitted") != 0', source)
        self.assertIn('manifest.get("withheld_rows_used") != 0', source)
        self.assertIn('len(pointer.get("species") or []) != 19', source)
        self.assertEqual(module.CORE19_LABEL_SHA256,
                         "9c532a8c693d1cf091fc3eecc1252313e9bdd5f94f374ee1b538498f7fecd8a8")
        self.assertEqual(module.RAW_MANIFEST_SHA256,
                         "83318fbb5f5c3e1901a6ed09d44f48ac7bb1e6e14fbdbc99c97e31516ef2d660")

    def test_privacy_is_fail_closed(self):
        self.assertEqual(
            module.privacy_decision({"dataGeneralizations": "coordinates rounded to 0.1 degrees"}),
            "coordinate_generalization_disclosed",
        )
        with self.assertRaises(RuntimeError):
            module.privacy_decision({"informationWithheld": "see collection"})

    def test_region_flags_do_not_exclude(self):
        self.assertEqual(module.region_flags("inaturalist", {"place_ids": [6681, 7043]}), (True, True, False))
        self.assertEqual(module.region_flags("gbif", {
            "countryCode": "IN", "stateProvince": "Rajasthan", "gadm": {},
        }), (True, False, True))

    def test_source_contains_no_geographic_or_distance_filter(self):
        source = PATH.read_text(encoding="utf-8")
        self.assertNotIn("DISTANCE_FROM_CENTROID_IN_METERS", source)
        self.assertIn('"geographic_exclusion": None', source)
        self.assertIn('"distance_exclusion": None', source)
        for forbidden in ("unlink(", "remove(", "rmtree(", "gsutil", "gcloud"):
            self.assertNotIn(forbidden, source)

    def test_primary_and_replay_paths_are_isolated(self):
        self.assertNotEqual(module.CURATED_ATTEMPT, module.CURATED_REPLAY)
        self.assertEqual(module.CURATED_ATTEMPT.parent, module.DATA_ROOT / "attempts")
        self.assertEqual(module.CURATED_REPLAY.parent, module.DATA_ROOT / "attempts")

    def test_main_requires_explicit_three_phase_promotion(self):
        source = PATH.read_text(encoding="utf-8")
        self.assertIn('"--prepare-only"', source)
        self.assertIn('"--replay-only"', source)
        self.assertIn('"--promote-only"', source)
        self.assertIn("T088 byte-equivalence failure", source)


if __name__ == "__main__":
    unittest.main()

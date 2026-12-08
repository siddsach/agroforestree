#!/usr/bin/env python3
"""Non-network regression tests for B023/T086 source semantics."""

import importlib.util
import unittest
from pathlib import Path


PATH = Path(__file__).with_name("prepare_source_contract.py")
SPEC = importlib.util.spec_from_file_location("prepare_source_contract", str(PATH))
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


class SourceContractTests(unittest.TestCase):
    def taxon(self):
        return {"inat_taxon_id": 319135, "gbif_taxon_key": 3190474}

    def test_inaturalist_predicates_and_monotone_plan(self):
        url = module.inat_count_url(self.taxon(), module.REGIONS[0], "2026-08-18T20:00:00Z")
        for token in (
            "quality_grade=research", "geo=true", "geoprivacy=open",
            "obscuration=none",
            "license=cc0%2Ccc-by%2Ccc-by-nc", "created_d2=2026-08-18T20%3A00%3A00Z",
        ):
            self.assertIn(token, url)
        self.assertEqual(module.INAT_PAGE_SIZE, 200)

    def test_gbif_predicate_excludes_direct_inaturalist_before_retrieval(self):
        body = module.gbif_predicate(self.taxon(), module.REGIONS[0], "2026-08-18")
        predicates = body["predicate"]["predicates"]
        excluded = [row for row in predicates if row["type"] == "not"]
        self.assertEqual(len(excluded), 1)
        self.assertEqual(excluded[0]["predicate"]["key"], "DATASET_KEY")
        self.assertEqual(excluded[0]["predicate"]["value"], module.GBIF_INAT_DATASET)
        self.assertIn({"type": "equals", "key": "HAS_COORDINATE", "value": "true"}, predicates)
        self.assertIn({"type": "equals", "key": "HAS_GEOSPATIAL_ISSUE", "value": "false"}, predicates)

    def test_license_and_public_coordinate_allowlists_are_bounded(self):
        self.assertEqual(module.INAT_LICENSES, ("cc0", "cc-by", "cc-by-nc"))
        self.assertEqual(len(module.GBIF_LICENSES), 6)
        self.assertTrue(all("creativecommons.org" in value for value in module.GBIF_LICENSES))

    def test_exact_coordinate_canonicalization_has_no_rounding(self):
        self.assertEqual(module.canonical_decimal("12.3400"), "12.34")
        self.assertNotEqual(module.canonical_decimal("12.3400001"), module.canonical_decimal("12.3400002"))

    def test_no_geographic_exclusion_or_target_label_dedup(self):
        source = PATH.read_text(encoding="utf-8")
        self.assertIn('"dedup_uses_target_labels": False', source)
        self.assertIn("No species label, split label, state, neighborhood", source)
        self.assertNotIn("exclusion_buffer", source)
        self.assertNotIn("min_distance", source)

    def test_only_approved_roots_and_caps(self):
        self.assertEqual(str(module.RAW_ROOT), "/scratch/groups/dlobell/siddsach/data/speciesmapping_location_prior_20260818")
        self.assertEqual(str(module.RESULT_ROOT), "/scratch/groups/dlobell/siddsach/data/agroforestree_outputs/location_prior_external_20260818")
        self.assertEqual(module.GBIF_PAGE_SIZE, 300)
        self.assertEqual(module.GBIF_QUERY_LIMIT, 100000)


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""Non-network regressions for B023/T087 page admission and resume rules."""

import importlib.util
import tempfile
import unittest
from pathlib import Path


PATH = Path(__file__).with_name("acquire_occurrence_snapshot.py")
SPEC = importlib.util.spec_from_file_location("acquire_occurrence_snapshot", str(PATH))
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


class AcquisitionTests(unittest.TestCase):
    def inat(self):
        return {
            "id": 1,
            "uuid": "u",
            "uri": "https://www.inaturalist.org/observations/1",
            "quality_grade": "research",
            "license_code": "cc-by",
            "obscured": False,
            "private_geojson": None,
            "geoprivacy": None,
            "geojson": {"type": "Point", "coordinates": [77.1, 12.1]},
            "taxon": {"id": 2},
        }

    def gbif(self):
        return {
            "key": 1,
            "datasetKey": "11111111-1111-1111-1111-111111111111",
            "occurrenceStatus": "PRESENT",
            "license": "http://creativecommons.org/licenses/by/4.0/legalcode",
            "decimalLatitude": 12.1,
            "decimalLongitude": 77.1,
            "issues": [],
        }

    def test_admits_only_public_licensed_inaturalist(self):
        module.validate_inaturalist_record(self.inat())
        for field, bad in (("obscured", True), ("private_geojson", {"type": "Point"}),
                           ("license_code", "cc-by-sa"), ("geoprivacy", "private")):
            row = self.inat()
            row[field] = bad
            with self.assertRaises(RuntimeError):
                module.validate_inaturalist_record(row)

    def test_gbif_direct_mirror_and_unknown_license_fail(self):
        module.validate_gbif_record(self.gbif())
        mirror = self.gbif()
        mirror["datasetKey"] = module.t086.GBIF_INAT_DATASET
        with self.assertRaises(RuntimeError):
            module.validate_gbif_record(mirror)
        unknown = self.gbif()
        unknown["license"] = "all-rights-reserved"
        with self.assertRaises(RuntimeError):
            module.validate_gbif_record(unknown)

    def test_gbif_server_qualified_issues_remain_audit_fields(self):
        row = self.gbif()
        row["issues"] = [
            "GEODETIC_DATUM_INVALID",
            "GEODETIC_DATUM_ASSUMED_WGS84",
            "COORDINATE_PRECISION_INVALID",
            "FOOTPRINT_SRS_INVALID",
        ]
        module.validate_gbif_record(row)

        invalid = self.gbif()
        invalid["decimalLatitude"] = 91
        with self.assertRaises(RuntimeError):
            module.validate_gbif_record(invalid)

    def test_gbif_public_rounded_and_derived_annotations_are_not_fatal(self):
        row = self.gbif()
        row["issues"] = [
            "COORDINATE_ROUNDED",
            "COUNTRY_DERIVED_FROM_COORDINATES",
            "CONTINENT_DERIVED_FROM_COORDINATES",
        ]
        row["informationWithheld"] = None
        row["dataGeneralizations"] = None
        row["accessRights"] = None
        module.validate_gbif_record(row)

    def test_exact_paths_contract_and_no_delete_writer(self):
        self.assertEqual(module.DATA_ROOT, module.t086.RAW_ROOT)
        source = PATH.read_text(encoding="utf-8")
        self.assertIn('open(str(path), "xb")', source)
        self.assertIn('open(str(path), "x", encoding="utf-8")', source)
        for forbidden in ("unlink(", "remove(", "rmtree(", "scancel", "rclone", "gsutil"):
            self.assertNotIn(forbidden, source)

    def test_global_queries_have_no_geographic_exclusion(self):
        row = {"inat_taxon_id": 2, "gbif_taxon_key": 3}
        params = module.inaturalist_params(row, "2026-08-18T20:00:05Z")
        self.assertEqual(params["obscuration"], "none")
        self.assertNotIn("place_id", params)
        body = module.t086.gbif_predicate(row, ("global", None, None), "2026-08-18")
        keys = {p.get("key") for p in body["predicate"]["predicates"]}
        self.assertNotIn("GADM_GID", keys)
        self.assertNotIn("DISTANCE_FROM_CENTROID_IN_METERS", keys)

    def test_page_caps_are_exact(self):
        self.assertEqual(module.t086.INAT_PAGE_SIZE, 200)
        self.assertEqual(module.t086.GBIF_PAGE_SIZE, 300)
        self.assertEqual(module.t086.GBIF_QUERY_LIMIT, 100000)

    def test_reuse_copy_is_create_only_and_byte_exact(self):
        root = tempfile.mkdtemp(prefix="b023_t087_reuse_test_")
        source = Path(root) / "source"
        destination = Path(root) / "destination"
        (source / "nested").mkdir(parents=True)
        (source / "nested" / "page.json").write_bytes(b"immutable page\n")
        copied = module.copy_tree_exclusive(source, destination)
        self.assertEqual((destination / "nested" / "page.json").read_bytes(), b"immutable page\n")
        self.assertEqual(len(copied), 1)
        with self.assertRaises(RuntimeError):
            module.copy_tree_exclusive(source, destination)


if __name__ == "__main__":
    unittest.main()

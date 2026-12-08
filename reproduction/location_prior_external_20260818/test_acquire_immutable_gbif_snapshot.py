#!/usr/bin/env python3
"""Focused non-network regressions for B025/T105/E145."""

import importlib.util
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest import mock
from urllib.error import HTTPError


PATH = Path(__file__).with_name("acquire_immutable_gbif_snapshot.py")
SPEC = importlib.util.spec_from_file_location("acquire_immutable_gbif_snapshot", str(PATH))
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


class ImmutableGbifTests(unittest.TestCase):
    def taxonomy(self):
        return {"123": {"dataset_species_id": 2, "target_label": "species"}}

    def record(self):
        return {
            "gbifid": "99", "datasetkey": "11111111-1111-1111-1111-111111111111",
            "occurrencestatus": "PRESENT", "specieskey": "123", "taxonkey": "123",
            "decimallatitude": 12.1, "decimallongitude": 77.1,
            "license": "CC_BY_4_0", "issue": [], "recordedby": ["observer"],
        }

    def test_s3_list_parse_and_latest_bounded_prefix(self):
        raw = b'''<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">
        <IsTruncated>false</IsTruncated><Contents><Key>occurrence/2026-08-01/citation.txt</Key>
        <LastModified>2026-08-01T00:00:00.000Z</LastModified><ETag>"abc"</ETag><Size>10</Size>
        </Contents><CommonPrefixes><Prefix>occurrence/2026-08-01/</Prefix></CommonPrefixes>
        <CommonPrefixes><Prefix>occurrence/2026-07-01/</Prefix></CommonPrefixes></ListBucketResult>'''
        parsed = module.parse_list_response(raw)
        self.assertEqual(parsed["contents"][0]["size"], 10)
        self.assertEqual(module.select_snapshot_prefix(parsed["common_prefixes"]), "occurrence/2026-08-01/")
        with self.assertRaises(RuntimeError):
            module.select_snapshot_prefix(["occurrence/2026-07-01/"])

    def test_inventory_identity_is_order_independent_but_exact(self):
        one = {"key": "b", "size": 2, "etag": '"b"', "last_modified": "2026-08-01T00:00:00Z"}
        two = {"key": "a", "size": 1, "etag": '"a"', "last_modified": "2026-08-01T00:00:00Z"}
        self.assertEqual(module.inventory_identity([one, two]), module.inventory_identity([two, one]))
        changed = dict(two, size=3)
        self.assertNotEqual(module.inventory_identity([one, two]), module.inventory_identity([one, changed]))

    def test_pinned_inventory_requires_full_exact_identity(self):
        prefix = "occurrence/2026-08-01/"
        rows = [
            {"key": prefix + "citation.txt", "size": 1, "etag": '"a"',
             "last_modified": "2026-08-01T00:00:00Z"},
            {"key": prefix + "occurrence.parquet/000000", "size": 2, "etag": '"b"',
             "last_modified": "2026-08-01T00:00:00Z"},
        ]
        with mock.patch.multiple(
                module, PINNED_OBJECT_COUNT=2, PINNED_TOTAL_BYTES=3,
                PINNED_PARQUET_OBJECTS=1, PINNED_PARQUET_BYTES=2,
                PINNED_INVENTORY_SHA256=module.inventory_identity(rows)):
            observed, parquet = module.validate_pinned_inventory(prefix, rows)
            self.assertEqual(observed["object_count"], 2)
            self.assertEqual(len(parquet), 1)
            with self.assertRaises(RuntimeError):
                module.validate_pinned_inventory(prefix, [dict(rows[0], size=4), rows[1]])

    def test_retry_backoff_is_bounded_exponential(self):
        self.assertEqual([module.backoff_seconds(i) for i in range(1, 7)], [4, 8, 16, 32, 60, 60])
        self.assertEqual(module.MAX_ATTEMPTS, 5)

    def test_head_retry_preserves_numbered_evidence_before_success(self):
        class Response(object):
            status = 200
            headers = {"ETag": '"etag"', "Last-Modified": "Sat, 01 Aug 2026 00:00:00 GMT",
                       "Content-Length": "7"}
            def __enter__(self): return self
            def __exit__(self, *args): return False
            def read(self): return b""
            def getcode(self): return self.status
        with tempfile.TemporaryDirectory(prefix="b025_retry_test_") as root:
            client = module.PublicS3(Path(root))
            failure = HTTPError("https://example.invalid", 403, "transient", {}, None)
            with mock.patch.object(module, "urlopen", side_effect=[failure, Response()]), \
                    mock.patch.object(module.time, "sleep") as sleep:
                raw, meta = client.small_request("https://example.invalid", "head", method="HEAD")
            self.assertEqual(raw, b"")
            self.assertEqual(meta["attempt"], 2)
            self.assertEqual(sleep.call_args_list, [mock.call(4)])
            evidence = sorted(Path(root).glob("source_requests/*.json"))
            self.assertEqual(len(evidence), 2)

    def test_record_admission_and_exact_exclusions(self):
        accepted = module.normalized_record(self.record(), self.taxonomy())
        self.assertEqual(accepted["key"], 99)
        self.assertEqual(accepted["_dataset_species_id"], 2)
        mutations = [
            ("datasetkey", module.INAT_DATASET), ("occurrencestatus", "ABSENT"),
            ("license", "all-rights-reserved"), ("decimallatitude", 91),
            ("issue", ["COUNTRY_COORDINATE_MISMATCH"]),
            ("datageneralizations", "coordinates rounded"),
            ("informationwithheld", "sensitive locality withheld"),
        ]
        for field, bad in mutations:
            row = self.record()
            row[field] = bad
            self.assertIsNone(module.normalized_record(row, self.taxonomy()), field)
        ambiguous = self.record()
        ambiguous["informationwithheld"] = "see collection"
        with self.assertRaises(RuntimeError):
            module.normalized_record(ambiguous, self.taxonomy())

    def test_continuation_revalidates_completed_object_before_skip(self):
        with tempfile.TemporaryDirectory(prefix="b025_resume_test_") as root:
            destination = Path(root) / "source_objects/citation.txt"
            destination.parent.mkdir(parents=True)
            destination.write_bytes(b"citation\n")
            row = {
                "key": "occurrence/2026-08-01/citation.txt", "size": 9,
                "etag": '"etag"', "last_modified": "2026-08-01T00:00:00.000Z",
            }
            provenance = {
                "status": "PASS", "source": "official_gbif_monthly_snapshot",
                "key": row["key"], "url": module.ENDPOINT + row["key"],
                "size": row["size"], "etag": row["etag"],
                "last_modified": row["last_modified"],
                "sha256": module.sha256_file(destination), "credentials_used": False,
            }
            module.write_json_exclusive(destination.with_suffix(".txt.provenance.json"), provenance)
            client = module.PublicS3(Path(root), worker_attempt=2)
            observed, skipped = client.download_exact(row, destination, 1)
            self.assertTrue(skipped)
            self.assertEqual(observed["sha256"], provenance["sha256"])
            drifted = dict(row, etag='"changed"')
            with self.assertRaises(RuntimeError):
                client.download_exact(drifted, destination, 1)
            destination.write_bytes(b"corrupt!\n")
            with self.assertRaises(RuntimeError):
                client.download_exact(row, destination, 1)

    def test_continuation_preserves_old_partial_and_restarts_distinctly(self):
        class Response(object):
            status = 200
            headers = {
                "ETag": '"etag"', "Last-Modified": "Sat, 01 Aug 2026 00:00:00 GMT",
                "Content-Length": "3",
            }

            def __init__(self, content):
                self.content = content

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def getcode(self):
                return self.status

            def read(self, size=-1):
                content, self.content = self.content, b""
                return content

        with tempfile.TemporaryDirectory(prefix="b025_partial_resume_") as root:
            root = Path(root)
            destination = root / "source_objects/occurrence.parquet/000001"
            destination.parent.mkdir(parents=True)
            old_partial = destination.with_name(destination.name + ".partial_attempt_01")
            old_partial.write_bytes(b"preserved original partial")
            row = {
                "key": "occurrence/2026-08-01/occurrence.parquet/000001", "size": 3,
                "etag": '"etag"', "last_modified": "2026-08-01T00:00:00.000Z",
            }
            client = module.PublicS3(root, worker_attempt=2)
            with mock.patch.object(client, "head_exact"), \
                    mock.patch.object(module, "urlopen",
                                      side_effect=[Response(b"x"), Response(b"abc")]), \
                    mock.patch.object(module.time, "sleep") as sleep:
                provenance, skipped = client.download_exact(row, destination, 1)
            self.assertFalse(skipped)
            self.assertEqual(destination.read_bytes(), b"abc")
            self.assertEqual(old_partial.read_bytes(), b"preserved original partial")
            self.assertTrue(destination.with_name(
                destination.name + ".partial_worker_02_attempt_01").is_file())
            self.assertTrue(destination.with_name(
                destination.name + ".partial_worker_02_attempt_01.json").is_file())
            self.assertEqual(provenance["worker_attempt"], 2)
            self.assertEqual(sleep.call_args_list, [mock.call(4)])

    def test_continuation_requires_exact_timeout_and_fresh_run_root(self):
        with tempfile.TemporaryDirectory(prefix="b025_continuation_gate_") as root:
            root = Path(root)
            b024 = root / "b024"
            attempt = root / "attempt"
            (b024 / "archive").mkdir(parents=True)
            (b024 / "archive/archive_range_manifest.json").write_bytes(b"manifest\n")
            attempt.mkdir()
            module.write_json_exclusive(attempt / "worker_start.json", {
                "status": "STARTED", "slurm_job_id": module.ORIGINAL_WORKER_JOB_ID,
            })
            with mock.patch.multiple(
                    module, B024_ATTEMPT=b024, B025_ATTEMPT=attempt,
                    FINAL_RAW=root / "final", RESULT_ROOT=root / "result",
                    ARCHIVE_MANIFEST_SHA256=module.sha256_file(b024 / "archive/archive_range_manifest.json")):
                with self.assertRaises(RuntimeError):
                    module.initialize_attempt(attempt, "next", "commit", 2,
                                              module.ORIGINAL_WORKER_JOB_ID, "FAILED")
                run_root = module.initialize_attempt(attempt, "next", "commit", 2,
                                                     module.ORIGINAL_WORKER_JOB_ID, "TIMEOUT")
                self.assertEqual(run_root, attempt / "continuations/run_002")
                self.assertTrue((run_root / "worker_start.json").is_file())
                with self.assertRaises(RuntimeError):
                    module.initialize_attempt(attempt, "duplicate", "commit", 2,
                                              module.ORIGINAL_WORKER_JOB_ID, "TIMEOUT")

    def test_replay_identity_includes_keys_payloads_counts_and_terminals(self):
        manifest = {
            "records": 2, "pages": 1, "ordered_global_key_sha256": "keys",
            "ordered_page_payload_sha256": "pages", "species": [{
                "dataset_species_id": 2, "records": 2, "pages": 1,
                "ordered_key_sha256": "species-keys", "terminal_response_sha256": "terminal",
            }],
        }
        identity = module.replay_identity(manifest)
        self.assertEqual(identity["ordered_global_key_sha256"], "keys")
        changed = dict(manifest, ordered_page_payload_sha256="changed")
        self.assertNotEqual(identity, module.replay_identity(changed))

    def test_contract_and_source_are_create_only_and_credential_free(self):
        contract = module.load_contract()
        self.assertEqual(contract["batch"], "B025")
        self.assertEqual(contract["schema_version"], 2)
        self.assertEqual(contract["gbif_official_snapshot"]["pinned_inventory_identity_sha256"],
                         module.PINNED_INVENTORY_SHA256)
        self.assertEqual(contract["terminal_gated_continuation"]["maximum_continuations"], 1)
        source = PATH.read_text(encoding="utf-8")
        self.assertIn('open(str(path), "xb")', source)
        self.assertIn('headers={"If-Match": row["etag"]}', source)
        self.assertIn("replay_identity(pass_one) == replay_identity(pass_two)", source)
        self.assertIn("verified_completed_skip", source)
        self.assertIn("partial_worker_{:02d}_attempt_{:02d}", source)
        self.assertIn('attempt / "continuations/run_002"', source)
        self.assertNotIn("api.gbif.org", source)
        for forbidden in ("AWS_ACCESS_KEY", "AWS_SECRET", "boto3", "unlink(", "remove(", "rmtree("):
            self.assertNotIn(forbidden, source)
        self.assertEqual(module.SNAPSHOT_MIN, date(2026, 8, 1))
        self.assertEqual(module.SNAPSHOT_MAX, date(2026, 8, 20))


if __name__ == "__main__":
    unittest.main()

import hashlib
import importlib.util
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "weekly_archive", str(HERE / "acquire_weekly_archive_snapshot.py")
)
weekly = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(weekly)


class FakeResponse:
    def __init__(self, url, status, headers, body=b""):
        self.url = url
        self.status = status
        self.headers = headers
        self.body = io.BytesIO(body)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def getcode(self):
        return self.status

    def geturl(self):
        return self.url

    def read(self, size=-1):
        return self.body.read(size)


class WeeklyArchiveTests(unittest.TestCase):
    def test_contract_identity_and_range_arithmetic(self):
        contract, inherited, counts = weekly.load_contract()
        ranges = weekly.expected_ranges(contract)
        self.assertEqual(len(ranges), 210)
        self.assertEqual(
            ranges[0], {"index": 1, "start": 0, "end": 134217727, "bytes": 134217728}
        )
        self.assertEqual(
            ranges[-1]["end"] + 1, contract["inaturalist_archive"]["content_length"]
        )
        self.assertEqual(
            sum(row["bytes"] for row in ranges),
            contract["inaturalist_archive"]["content_length"],
        )
        self.assertEqual(len(counts), 20)
        self.assertEqual(inherited["inaturalist"]["fixed_parameters"]["obscuration"], "none")

    def test_license_and_public_coordinate_fail_closed(self):
        base = {
            "id": "uuid",
            "occurrenceID": "https://www.inaturalist.org/observations/1",
            "informationWithheld": "",
            "license": "https://creativecommons.org/licenses/by/4.0/",
            "decimalLatitude": "12.5",
            "decimalLongitude": "77.5",
        }
        self.assertIsNone(weekly.choose_exclusion(base))
        cases = [
            ("informationWithheld", "Coordinate uncertainty increased", "information_withheld"),
            ("license", "https://creativecommons.org/licenses/by-nd/4.0/", "license"),
            ("decimalLatitude", "nan", "coordinate"),
            ("occurrenceID", "", "identity"),
        ]
        for field, value, reason in cases:
            row = dict(base)
            row[field] = value
            self.assertEqual(weekly.choose_exclusion(row), reason)

    def test_taxon_id_parser(self):
        self.assertEqual(weekly.parse_taxon_id("https://www.inaturalist.org/taxa/325928"), 325928)
        self.assertEqual(weekly.parse_taxon_id("325928"), 325928)
        self.assertIsNone(weekly.parse_taxon_id(""))

    def test_metadata_semantics_fail_closed_on_research_license_privacy_schema(self):
        eml = b'''<eml packageId="iNaturalist.observations.eml.fixture">
          <dataset><title>iNaturalist Research-grade Observations</title>
          <pubDate>2026-08-17</pubDate><dateStamp>2026-08-17T00:00:00Z</dateStamp>
          <maintenance>weekly research CC0 CC-BY CC-BY-NC</maintenance></dataset></eml>'''
        meta = b'''<archive><core><files><location>observations.csv</location></files>
          <field term="http://rs.tdwg.org/dwc/terms/informationWithheld"/>
          <field term="http://purl.org/dc/terms/license"/>
          <field term="http://rs.tdwg.org/dwc/terms/decimalLatitude"/>
          <field term="http://rs.tdwg.org/dwc/terms/decimalLongitude"/>
          <field term="http://rs.tdwg.org/dwc/terms/taxonID"/>
          <field term="http://rs.tdwg.org/dwc/terms/scientificName"/>
          <field term="http://rs.tdwg.org/dwc/terms/occurrenceID"/>
          </core></archive>'''
        self.assertEqual(weekly.validate_metadata_semantics("eml.xml", eml)["status"], "PASS")
        self.assertEqual(weekly.validate_metadata_semantics("meta.xml", meta)["status"], "PASS")
        with self.assertRaises(RuntimeError):
            weekly.validate_metadata_semantics("eml.xml", b"<eml/>")
        with self.assertRaises(RuntimeError):
            weekly.validate_metadata_semantics("meta.xml", b"<archive/>")

    def test_concatenated_reader_supports_zip_random_access(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "fixture.zip"
            with zipfile.ZipFile(str(archive), "w", compression=zipfile.ZIP_DEFLATED) as handle:
                handle.writestr("eml.xml", b"eml")
                handle.writestr("meta.xml", b"meta")
                handle.writestr("observations.csv", b"id,taxonID\n1,2\n")
                handle.writestr("media.csv", b"id\n")
                handle.writestr("dna_derived_data.csv", b"id\n")
            raw = archive.read_bytes()
            paths = []
            for index, start in enumerate(range(0, len(raw), 17), 1):
                path = root / "part_{:03d}.bin".format(index)
                path.write_bytes(raw[start:start + 17])
                paths.append(path)
            reader = weekly.ConcatenatedRangeReader(paths)
            buffered = io.BufferedReader(reader, buffer_size=32)
            with zipfile.ZipFile(buffered, "r") as handle:
                self.assertEqual(handle.namelist(), [
                    "eml.xml", "meta.xml", "observations.csv", "media.csv", "dna_derived_data.csv"
                ])
                self.assertEqual(handle.read("observations.csv"), b"id,taxonID\n1,2\n")

    def test_existing_range_validation_and_partial_preservation(self):
        contract, _, _ = weekly.load_contract()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ranges"
            root.mkdir()
            expected = {"index": 1, "start": 0, "end": 2, "bytes": 3}
            partial = root / "range_001_attempt_001.bin"
            partial.write_bytes(b"x")
            self.assertIsNone(weekly.valid_existing_range(root, expected, contract))
            self.assertEqual(weekly.next_range_attempt(root, 1), 2)
            data = root / "range_001_attempt_002.bin"
            data.write_bytes(b"abc")
            meta = {
                "status": "PASS",
                "range_index": 1,
                "start": 0,
                "end": 2,
                "response_bytes": 3,
                "etag": contract["inaturalist_archive"]["etag"],
                "last_modified": contract["inaturalist_archive"]["last_modified"],
                "content_length": 3,
                "sha256": hashlib.sha256(b"abc").hexdigest(),
            }
            (root / "range_001_attempt_002.json").write_text(json.dumps(meta), encoding="utf-8")
            found = weekly.valid_existing_range(root, expected, contract)
            self.assertEqual(found[0], data)
            self.assertTrue(partial.exists())

    def test_failed_range_metadata_is_preserved_and_numbered(self):
        contract, _, _ = weekly.load_contract()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ranges"
            root.mkdir()
            expected = {"index": 7, "start": 30, "end": 39, "bytes": 10}
            failure = {
                "status": "FAILED", "range_index": 7, "attempt": 1,
                "start": 30, "end": 39, "response_bytes": 0,
                "partial_sha256": None,
            }
            (root / "range_007_attempt_001.json").write_text(
                json.dumps(failure), encoding="utf-8"
            )
            self.assertIsNone(weekly.valid_existing_range(root, expected, contract))
            self.assertEqual(weekly.next_range_attempt(root, 7), 2)

    def test_orphaned_range_is_preserved_and_ledgered_before_retry(self):
        contract, _, _ = weekly.load_contract()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ranges"
            root.mkdir()
            partial = root / "range_008_attempt_001.bin"
            partial.write_bytes(b"partial")
            expected = {"index": 8, "start": 70, "end": 79, "bytes": 10}
            self.assertIsNone(weekly.valid_existing_range(root, expected, contract))
            meta = json.loads(partial.with_suffix(".json").read_text(encoding="utf-8"))
            self.assertEqual(meta["status"], "FAILED_RECOVERED_ORPHAN")
            self.assertEqual(meta["partial_sha256"], hashlib.sha256(b"partial").hexdigest())
            self.assertEqual(weekly.next_range_attempt(root, 8), 2)

    def test_head_identity_is_exact_and_evidence_is_create_only(self):
        contract, _, _ = weekly.load_contract()
        archive = contract["inaturalist_archive"]
        headers = {
            "Content-Length": str(archive["content_length"]),
            "Last-Modified": archive["last_modified"],
            "ETag": archive["etag"],
            "Accept-Ranges": archive["accept_ranges"],
        }
        with tempfile.TemporaryDirectory() as tmp:
            attempt = Path(tmp)
            response = FakeResponse(archive["resolved_url"], 200, headers)
            with mock.patch.object(weekly, "urlopen", return_value=response):
                observed, evidence = weekly.head_archive(contract, attempt, "unit_test")
            self.assertEqual(observed, weekly.expected_archive_identity(contract))
            self.assertEqual(json.loads(evidence.read_text(encoding="utf-8"))["status"], "PASS")
            drift_headers = dict(headers)
            drift_headers["ETag"] = '"changed"'
            with mock.patch.object(
                    weekly, "urlopen",
                    return_value=FakeResponse(archive["resolved_url"], 200, drift_headers)) as fetch, mock.patch.object(
                    weekly.time, "sleep") as sleeper:
                with self.assertRaises(weekly.SourceIdentityDrift):
                    weekly.head_archive(contract, attempt, "unit_test_drift")
            self.assertEqual(fetch.call_count, 1)
            sleeper.assert_not_called()
            evidence_rows = sorted((attempt / "archive/head_checks").glob("head_*.json"))
            self.assertEqual(len(evidence_rows), 2)
            failure = json.loads(evidence_rows[-1].read_text(encoding="utf-8"))
            self.assertEqual(failure["status"], "FAILED")
            self.assertFalse(failure["retryable"])
            self.assertFalse(failure["retry_in_worker"])

    def test_required_head_retries_transient_403_with_bounded_backoff(self):
        contract, _, _ = weekly.load_contract()
        archive = contract["inaturalist_archive"]
        headers = {
            "Content-Length": str(archive["content_length"]),
            "Last-Modified": archive["last_modified"],
            "ETag": archive["etag"],
            "Accept-Ranges": archive["accept_ranges"],
        }
        transient = weekly.HTTPError(
            archive["resolved_url"], 403, "Forbidden", {"Retry-After": "1"}, io.BytesIO()
        )
        with tempfile.TemporaryDirectory() as tmp:
            attempt = Path(tmp)
            with mock.patch.object(
                    weekly, "urlopen", side_effect=[
                        transient, FakeResponse(archive["resolved_url"], 200, headers)
                    ]) as fetch, mock.patch.object(weekly.time, "sleep") as sleeper:
                observed, evidence = weekly.head_archive(
                    contract, attempt, "before_range_107_validation"
                )
            self.assertEqual(fetch.call_count, 2)
            self.assertEqual(observed, weekly.expected_archive_identity(contract))
            expected_delay = weekly.retry_delay(
                contract, "required_head:before_range_107_validation", 1
            )
            sleeper.assert_called_once_with(expected_delay)
            rows = sorted((attempt / "archive/head_checks").glob("head_*.json"))
            self.assertEqual(len(rows), 2)
            failure = json.loads(rows[0].read_text(encoding="utf-8"))
            success = json.loads(rows[1].read_text(encoding="utf-8"))
            self.assertEqual(failure["http_status"], 403)
            self.assertTrue(failure["retryable"])
            self.assertTrue(failure["retry_in_worker"])
            self.assertEqual(failure["retry_delay_seconds"], expected_delay)
            self.assertEqual(failure["response_headers"]["Retry-After"], "1")
            self.assertEqual(success["status"], "PASS")
            self.assertEqual(success["head_attempt"], 2)
            self.assertEqual(evidence, rows[1])

    def test_pre_range_head_retry_completes_before_conditional_range_get(self):
        contract, _, _ = weekly.load_contract()
        archive = contract["inaturalist_archive"]
        expected = {"index": 107, "start": 3, "end": 5, "bytes": 3}
        head_headers = {
            "Content-Length": str(archive["content_length"]),
            "Last-Modified": archive["last_modified"],
            "ETag": archive["etag"],
            "Accept-Ranges": archive["accept_ranges"],
        }
        range_headers = {
            "Content-Range": "bytes 3-5/{}".format(archive["content_length"]),
            "Content-Length": "3",
            "Last-Modified": archive["last_modified"],
            "ETag": archive["etag"],
        }
        transient = weekly.HTTPError(
            archive["resolved_url"], 403, "Forbidden", {}, io.BytesIO()
        )
        with tempfile.TemporaryDirectory() as tmp:
            attempt = Path(tmp) / "attempt"
            (attempt / "archive/ranges").mkdir(parents=True)
            (attempt / "archive/head_checks").mkdir()
            with mock.patch.object(
                    weekly, "urlopen", side_effect=[
                        transient,
                        FakeResponse(archive["resolved_url"], 200, head_headers),
                        FakeResponse(archive["resolved_url"], 206, range_headers, b"abc"),
                    ]) as fetch, mock.patch.object(weekly.time, "sleep") as sleeper:
                path, meta, created = weekly.download_range(contract, attempt, expected)
            self.assertTrue(created)
            self.assertEqual(path.read_bytes(), b"abc")
            self.assertEqual(meta["sha256"], hashlib.sha256(b"abc").hexdigest())
            self.assertEqual([call[0][0].get_method() for call in fetch.call_args_list], [
                "HEAD", "HEAD", "GET"
            ])
            self.assertEqual(sleeper.call_count, 1)
            head_rows = sorted((attempt / "archive/head_checks").glob("head_*.json"))
            self.assertEqual(len(head_rows), 2)
            self.assertEqual(
                json.loads(head_rows[0].read_text(encoding="utf-8"))["purpose"],
                "before_range_107_validation",
            )

    def test_exact_conditional_range_response_and_resume(self):
        contract, _, _ = weekly.load_contract()
        archive = contract["inaturalist_archive"]
        expected = {"index": 1, "start": 0, "end": 2, "bytes": 3}
        headers = {
            "Content-Range": "bytes 0-2/{}".format(archive["content_length"]),
            "Content-Length": "3",
            "Last-Modified": archive["last_modified"],
            "ETag": archive["etag"],
        }
        with tempfile.TemporaryDirectory() as tmp:
            attempt = Path(tmp) / "attempt"
            (attempt / "archive/ranges").mkdir(parents=True)
            (attempt / "archive/head_checks").mkdir()
            head_path = attempt / "archive/head_checks/head_000001.json"
            with mock.patch.object(
                    weekly, "head_archive",
                    return_value=(weekly.expected_archive_identity(contract), head_path)), mock.patch.object(
                    weekly, "urlopen",
                    return_value=FakeResponse(archive["resolved_url"], 206, headers, b"abc")) as fetch:
                path, meta, created = weekly.download_range(contract, attempt, expected)
            self.assertTrue(created)
            self.assertEqual(path.read_bytes(), b"abc")
            self.assertEqual(meta["content_range"], headers["Content-Range"])
            self.assertEqual(meta["sha256"], hashlib.sha256(b"abc").hexdigest())
            self.assertEqual(fetch.call_count, 1)
            request = fetch.call_args[0][0]
            self.assertEqual(request.get_header("If-match"), archive["etag"])
            self.assertEqual(request.get_header("Range"), "bytes=0-2")
            with mock.patch.object(
                    weekly, "head_archive",
                    return_value=(weekly.expected_archive_identity(contract), head_path)), mock.patch.object(
                    weekly, "urlopen") as no_fetch:
                resumed_path, resumed_meta, resumed_created = weekly.download_range(
                    contract, attempt, expected
                )
            self.assertEqual(resumed_path, path)
            self.assertEqual(resumed_meta, meta)
            self.assertFalse(resumed_created)
            no_fetch.assert_not_called()

    def test_range_identity_drift_stops_and_preserves_numbered_failure(self):
        contract, _, _ = weekly.load_contract()
        archive = contract["inaturalist_archive"]
        expected = {"index": 2, "start": 3, "end": 5, "bytes": 3}
        headers = {
            "Content-Range": "bytes 3-5/{}".format(archive["content_length"]),
            "Content-Length": "3",
            "Last-Modified": archive["last_modified"],
            "ETag": '"wrong-object"',
        }
        with tempfile.TemporaryDirectory() as tmp:
            attempt = Path(tmp) / "attempt"
            (attempt / "archive/ranges").mkdir(parents=True)
            (attempt / "archive/head_checks").mkdir()
            head_path = attempt / "archive/head_checks/head_000001.json"
            with mock.patch.object(
                    weekly, "head_archive",
                    return_value=(weekly.expected_archive_identity(contract), head_path)), mock.patch.object(
                    weekly, "urlopen",
                    return_value=FakeResponse(archive["resolved_url"], 206, headers, b"abc")):
                with self.assertRaises(weekly.SourceIdentityDrift):
                    weekly.download_range(contract, attempt, expected)
            failures = sorted((attempt / "archive/ranges").glob("range_002_attempt_*.json"))
            self.assertEqual(len(failures), 1)
            failure = json.loads(failures[0].read_text(encoding="utf-8"))
            self.assertEqual(failure["status"], "FAILED")
            self.assertFalse(failure["retryable"])
            self.assertFalse(failure["retry_in_worker"])

    def test_retry_policy_is_bounded_exponential_with_jitter(self):
        contract, _, _ = weekly.load_contract()
        policy = contract["inaturalist_archive"]["transport"]["retry"]
        delays = [weekly.retry_delay(contract, 5, retry) for retry in range(1, 6)]
        self.assertTrue(all(0 <= delay <= policy["maximum_seconds"] for delay in delays))
        self.assertGreaterEqual(delays[1], policy["base_seconds"] * 2)
        self.assertGreaterEqual(delays[2], policy["base_seconds"] * 4)
        self.assertEqual(delays, [weekly.retry_delay(contract, 5, retry) for retry in range(1, 6)])
        self.assertEqual(policy["maximum_attempts_per_required_head"], 5)
        self.assertTrue(policy["all_required_head_calls_use_bounded_retry"])
        self.assertFalse(weekly.is_retryable_error(weekly.SourceIdentityDrift("drift"), contract))
        self.assertTrue(weekly.is_retryable_error(weekly.ResponseValidationError("bad range"), contract))


if __name__ == "__main__":
    unittest.main()

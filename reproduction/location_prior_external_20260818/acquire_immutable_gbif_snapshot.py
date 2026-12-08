#!/usr/bin/env python3
"""Acquire B025 from an official immutable monthly GBIF snapshot.

The worker anonymously inventories and mirrors one dated GBIF AWS Open Data
snapshot, filters the complete local Parquet mirror twice, requires exact replay
equality, combines the accepted fresh GBIF pages with the preserved August-20
iNaturalist extraction, and promotes only an exact create-only raw snapshot.
"""

import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import shutil
import time
import xml.etree.ElementTree as ET
from datetime import date, datetime, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CONTRACT = REPO / "analysis_outputs/location_prior_external_20260818/t105_immutable_gbif_contract_20260820.json"
CONTRACT_SHA256 = "7db1c17c361096ab21d843a62b1870e0a95a7443bceef23770dc0bed35bd7dd5"
TAXONOMY = REPO / "analysis_outputs/location_prior_external_20260818/t086_source_contract_obscuration_none/taxonomy.csv"
TAXONOMY_SHA256 = "b44177ff3b56898aa528351953a29f084a9adc3a4b85af40d1a2e37c7ab30f61"
B024_ATTEMPT = Path("/scratch/groups/dlobell/siddsach/data/speciesmapping_location_prior_20260818/attempts/t104_weekly_archive_39975356")
B025_ATTEMPT = Path("/scratch/groups/dlobell/siddsach/data/speciesmapping_location_prior_20260818/attempts/t105_gbif_immutable_39975356")
FINAL_RAW = Path("/scratch/groups/dlobell/siddsach/data/speciesmapping_location_prior_20260818/raw_snapshot")
RESULT_ROOT = Path("/scratch/groups/dlobell/siddsach/data/agroforestree_outputs/location_prior_external_20260818")
ENDPOINT = "https://gbif-open-data-us-east-1.s3.us-east-1.amazonaws.com/"
INAT_DATASET = "50c9509d-22c7-4a22-a47d-8c48425ef4a7"
INAT_POINTER_SHA256 = "78c9ad512646832bc9f38e520cbc73ae6ebd14aa88b93b36b17594037323ad89"
ARCHIVE_MANIFEST_SHA256 = "e183df9618758dd1908474fc13e85ed2c2efde32d40c47563c372c258d432a21"
ARCHIVE_SHA256 = "b0e8c39f3c02698e3d21d0c0321bf15ff1ed0767a949d9f163a656c4f74bacd7"
RETRYABLE = {403, 408, 425, 429, 500, 502, 503, 504}
MAX_ATTEMPTS = 5
PAGE_SIZE = 300
GEOSPATIAL_ISSUES = {
    "ZERO_COORDINATE", "COORDINATE_OUT_OF_RANGE", "COORDINATE_INVALID",
    "COUNTRY_COORDINATE_MISMATCH", "PRESUMED_SWAPPED_COORDINATE",
    "PRESUMED_NEGATED_LONGITUDE", "PRESUMED_NEGATED_LATITUDE",
}
LICENSE_MAP = {
    "CC0_1_0": "https://creativecommons.org/publicdomain/zero/1.0/legalcode",
    "CC_BY_4_0": "https://creativecommons.org/licenses/by/4.0/legalcode",
    "CC_BY_NC_4_0": "https://creativecommons.org/licenses/by-nc/4.0/legalcode",
    "http://creativecommons.org/publicdomain/zero/1.0/legalcode": "http://creativecommons.org/publicdomain/zero/1.0/legalcode",
    "http://creativecommons.org/licenses/by/4.0/legalcode": "http://creativecommons.org/licenses/by/4.0/legalcode",
    "http://creativecommons.org/licenses/by-nc/4.0/legalcode": "http://creativecommons.org/licenses/by-nc/4.0/legalcode",
    "https://creativecommons.org/publicdomain/zero/1.0/legalcode": "https://creativecommons.org/publicdomain/zero/1.0/legalcode",
    "https://creativecommons.org/licenses/by/4.0/legalcode": "https://creativecommons.org/licenses/by/4.0/legalcode",
    "https://creativecommons.org/licenses/by-nc/4.0/legalcode": "https://creativecommons.org/licenses/by-nc/4.0/legalcode",
}
SNAPSHOT_MIN = date(2026, 8, 1)
SNAPSHOT_MAX = date(2026, 8, 20)
PINNED_SNAPSHOT_PREFIX = "occurrence/2026-08-01/"
PINNED_INVENTORY_SHA256 = "f5f75dcef0fcc5fc32b708e97daa45248541935314067b1408e779e9d41a7f65"
PINNED_OBJECT_COUNT = 9706
PINNED_TOTAL_BYTES = 285953696619
PINNED_PARQUET_OBJECTS = 9705
PINNED_PARQUET_BYTES = 285953696534
ORIGINAL_WORKER_JOB_ID = "40049191"


def utc_now():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with open(str(path), "rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json(payload):
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8") + b"\n"


def write_bytes_exclusive(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(str(path), "xb") as handle:
        handle.write(data)


def write_json_exclusive(path, payload):
    write_bytes_exclusive(path, json.dumps(
        payload, indent=2, sort_keys=True, ensure_ascii=False
    ).encode("utf-8") + b"\n")


def copy_exclusive(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with open(str(source), "rb") as read_handle, open(str(destination), "xb") as write_handle:
        for chunk in iter(lambda: read_handle.read(8 * 1024 * 1024), b""):
            write_handle.write(chunk)
    if source.stat().st_size != destination.stat().st_size or sha256_file(source) != sha256_file(destination):
        raise RuntimeError("create-only copy mismatch: {}".format(source))


def backoff_seconds(attempt):
    return min(60, 4 * (2 ** (attempt - 1)))


def load_contract():
    if sha256_file(CONTRACT) != CONTRACT_SHA256:
        raise RuntimeError("B025 contract hash drift")
    if sha256_file(TAXONOMY) != TAXONOMY_SHA256:
        raise RuntimeError("B025 taxonomy hash drift")
    with open(str(CONTRACT), encoding="utf-8") as handle:
        contract = json.load(handle)
    if (contract.get("schema_version") != 2
            or contract.get("batch") != "B025" or contract.get("task") != "T105"
            or contract.get("evaluation") != "E145"
            or contract["gbif_official_snapshot"].get("credentials") != "forbidden"
            or contract["gbif_official_snapshot"].get("live_occurrence_api") != "forbidden"
            or contract["deterministic_replay"].get("historical_gbif_pages_reused") != 0
            or contract["gbif_official_snapshot"].get("pinned_inventory_identity_sha256")
            != PINNED_INVENTORY_SHA256
            or contract["terminal_gated_continuation"].get("maximum_continuations") != 1
            or contract["terminal_gated_continuation"].get("original_worker_job_id")
            != int(ORIGINAL_WORKER_JOB_ID)):
        raise RuntimeError("B025 authority drift")
    return contract


def load_taxonomy():
    rows = []
    with open(str(TAXONOMY), encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            rows.append({
                "dataset_species_id": int(row["dataset_species_id"]),
                "target_label": row["target_label"],
                "gbif_taxon_key": str(row["gbif_taxon_key"]),
            })
    if len(rows) != 20 or len({row["gbif_taxon_key"] for row in rows}) != 20:
        raise RuntimeError("B025 core20 taxonomy closure")
    return rows


def parse_list_response(raw):
    root = ET.fromstring(raw)
    namespace = ""
    if root.tag.startswith("{"):
        namespace = root.tag.split("}", 1)[0] + "}"
    def text(node, name):
        value = node.findtext(namespace + name)
        return "" if value is None else value
    contents = []
    for node in root.findall(namespace + "Contents"):
        contents.append({
            "key": text(node, "Key"),
            "size": int(text(node, "Size")),
            "etag": text(node, "ETag"),
            "last_modified": text(node, "LastModified"),
        })
    prefixes = [text(node, "Prefix") for node in root.findall(namespace + "CommonPrefixes")]
    return {
        "contents": contents,
        "common_prefixes": prefixes,
        "is_truncated": text(root, "IsTruncated").lower() == "true",
        "next_continuation_token": text(root, "NextContinuationToken") or None,
    }


def select_snapshot_prefix(prefixes):
    candidates = []
    for prefix in prefixes:
        match = re.fullmatch(r"occurrence/(\d{4}-\d{2}-\d{2})/", prefix)
        if not match:
            continue
        parsed = datetime.strptime(match.group(1), "%Y-%m-%d").date()
        if SNAPSHOT_MIN <= parsed <= SNAPSHOT_MAX:
            candidates.append((parsed, prefix))
    if not candidates:
        raise RuntimeError("no current official GBIF snapshot prefix")
    candidates.sort()
    return candidates[-1][1]


def inventory_identity(rows):
    payload = "".join(
        "{}|{}|{}|{}\n".format(row["key"], row["size"], row["etag"], row["last_modified"])
        for row in sorted(rows, key=lambda item: item["key"])
    ).encode("utf-8")
    return sha256_bytes(payload)


def validate_pinned_inventory(snapshot_prefix, rows):
    parquet_prefix = snapshot_prefix + "occurrence.parquet/"
    parquet_rows = [row for row in rows if row["key"].startswith(parquet_prefix) and row["size"] > 0]
    observed = {
        "snapshot_prefix": snapshot_prefix,
        "identity_sha256": inventory_identity(rows),
        "object_count": len(rows),
        "bytes": sum(row["size"] for row in rows),
        "parquet_objects": len(parquet_rows),
        "parquet_bytes": sum(row["size"] for row in parquet_rows),
    }
    expected = {
        "snapshot_prefix": PINNED_SNAPSHOT_PREFIX,
        "identity_sha256": PINNED_INVENTORY_SHA256,
        "object_count": PINNED_OBJECT_COUNT,
        "bytes": PINNED_TOTAL_BYTES,
        "parquet_objects": PINNED_PARQUET_OBJECTS,
        "parquet_bytes": PINNED_PARQUET_BYTES,
    }
    if observed != expected:
        raise RuntimeError("pinned official GBIF inventory identity drift")
    return observed, parquet_rows


class PublicS3(object):
    def __init__(self, attempt, worker_attempt=1):
        self.attempt = attempt
        self.worker_attempt = worker_attempt
        self.request_index = 0
        self.request_root = (
            attempt / "source_requests" if worker_attempt == 1
            else attempt / "continuations/run_{:03d}/source_requests".format(worker_attempt)
        )

    def _evidence_path(self, purpose, attempt_number, suffix="json"):
        self.request_index += 1
        name = "request_{:06d}_{}_attempt_{:02d}.{}".format(
            self.request_index, re.sub(r"[^A-Za-z0-9_.-]", "_", purpose), attempt_number, suffix
        )
        return self.request_root / name

    def small_request(self, url, purpose, method="GET", headers=None):
        for attempt_number in range(1, MAX_ATTEMPTS + 1):
            request = Request(url, headers=headers or {}, method=method)
            raw_path = self._evidence_path(purpose, attempt_number, "bin")
            meta_path = raw_path.with_suffix(".json")
            try:
                with urlopen(request, timeout=120) as response:
                    raw = response.read()
                    status = getattr(response, "status", response.getcode())
                    response_headers = response.headers
                meta = {
                    "status": "PASS", "purpose": purpose, "method": method, "url": url,
                    "attempt": attempt_number, "retrieved_at": utc_now(), "http_status": status,
                    "response_bytes": len(raw), "response_sha256": sha256_bytes(raw),
                    "etag": response_headers.get("ETag"),
                    "last_modified": response_headers.get("Last-Modified"),
                    "content_length": response_headers.get("Content-Length"),
                }
                write_bytes_exclusive(raw_path, raw)
                write_json_exclusive(meta_path, meta)
                if status != 200:
                    raise RuntimeError("unexpected S3 status {}".format(status))
                return raw, meta
            except HTTPError as error:
                meta = {
                    "status": "FAILED", "purpose": purpose, "method": method, "url": url,
                    "attempt": attempt_number, "retrieved_at": utc_now(), "http_status": error.code,
                    "retryable": error.code in RETRYABLE,
                }
                write_json_exclusive(meta_path, meta)
                if error.code not in RETRYABLE or attempt_number == MAX_ATTEMPTS:
                    raise
            except Exception as error:
                write_json_exclusive(meta_path, {
                    "status": "FAILED", "purpose": purpose, "method": method, "url": url,
                    "attempt": attempt_number, "retrieved_at": utc_now(),
                    "error_class": type(error).__name__, "error": str(error),
                    "retryable": attempt_number < MAX_ATTEMPTS,
                })
                if attempt_number == MAX_ATTEMPTS:
                    raise
            time.sleep(backoff_seconds(attempt_number))
        raise RuntimeError("bounded request attempts exhausted")

    def list_page(self, prefix, purpose, delimiter=None, continuation=None):
        params = {"list-type": "2", "prefix": prefix}
        if delimiter is not None:
            params["delimiter"] = delimiter
        if continuation is not None:
            params["continuation-token"] = continuation
        raw, meta = self.small_request(ENDPOINT + "?" + urlencode(params), purpose)
        parsed = parse_list_response(raw)
        parsed["response_sha256"] = meta["response_sha256"]
        return parsed

    def list_all(self, prefix, pass_number):
        rows = []
        page = 1
        token = None
        response_hashes = []
        while True:
            parsed = self.list_page(
                prefix, "inventory_pass_{:02d}_page_{:04d}".format(pass_number, page),
                continuation=token,
            )
            rows.extend(parsed["contents"])
            response_hashes.append(parsed["response_sha256"])
            if not parsed["is_truncated"]:
                break
            token = parsed["next_continuation_token"]
            if not token:
                raise RuntimeError("truncated S3 inventory without continuation token")
            page += 1
        if not rows or len(rows) != len({row["key"] for row in rows}):
            raise RuntimeError("empty or duplicate S3 inventory")
        rows.sort(key=lambda row: row["key"])
        return rows, response_hashes

    def head_exact(self, row, purpose):
        url = ENDPOINT + quote(row["key"], safe="/")
        raw, meta = self.small_request(url, purpose, method="HEAD")
        if raw:
            raise RuntimeError("S3 HEAD returned a body")
        observed = {
            "etag": meta["etag"],
            "last_modified": meta["last_modified"],
            "size": int(meta["content_length"]),
        }
        expected = {
            "etag": row["etag"],
            "last_modified": format_s3_last_modified(row["last_modified"]),
            "size": row["size"],
        }
        if observed != expected:
            raise RuntimeError("official GBIF source identity drift: {}".format(row["key"]))
        return meta

    def verify_completed_object(self, row, destination):
        provenance = destination.with_suffix(destination.suffix + ".provenance.json")
        if not provenance.is_file():
            raise RuntimeError("existing source object lacks provenance")
        with open(str(provenance), encoding="utf-8") as handle:
            prior = json.load(handle)
        expected = {
            "status": "PASS", "source": "official_gbif_monthly_snapshot",
            "key": row["key"], "url": ENDPOINT + quote(row["key"], safe="/"),
            "size": row["size"], "etag": row["etag"],
            "last_modified": row["last_modified"], "credentials_used": False,
        }
        observed = {name: prior.get(name) for name in expected}
        if observed != expected or not re.fullmatch(r"[0-9a-f]{64}", str(prior.get("sha256") or "")):
            raise RuntimeError("existing source object provenance identity drift")
        if destination.stat().st_size != row["size"] or sha256_file(destination) != prior["sha256"]:
            raise RuntimeError("existing source object size/hash drift")
        return prior

    def download_exact(self, row, destination, ordinal):
        if destination.exists():
            return self.verify_completed_object(row, destination), True
        url = ENDPOINT + quote(row["key"], safe="/")
        for attempt_number in range(1, MAX_ATTEMPTS + 1):
            self.head_exact(row, "object_{:06d}_head".format(ordinal))
            partial = destination.with_name(
                destination.name + ".partial_worker_{:02d}_attempt_{:02d}".format(
                    self.worker_attempt, attempt_number
                )
            )
            failed = partial.with_suffix(partial.suffix + ".json")
            destination.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            size = 0
            request = Request(url, headers={"If-Match": row["etag"]})
            try:
                with urlopen(request, timeout=180) as response, open(str(partial), "xb") as handle:
                    status = getattr(response, "status", response.getcode())
                    response_headers = response.headers
                    if (status != 200 or response_headers.get("ETag") != row["etag"]
                            or int(response_headers.get("Content-Length")) != row["size"]
                            or response_headers.get("Last-Modified") != format_s3_last_modified(row["last_modified"])):
                        raise RuntimeError("official GBIF GET identity drift")
                    while True:
                        chunk = response.read(8 * 1024 * 1024)
                        if not chunk:
                            break
                        handle.write(chunk)
                        digest.update(chunk)
                        size += len(chunk)
                if size != row["size"]:
                    raise RuntimeError("official GBIF GET byte-count drift")
                if destination.exists():
                    raise RuntimeError("source object destination collision")
                os.rename(str(partial), str(destination))
                provenance = {
                    "status": "PASS", "source": "official_gbif_monthly_snapshot",
                    "key": row["key"], "url": url, "size": size,
                    "etag": row["etag"], "last_modified": row["last_modified"],
                    "sha256": digest.hexdigest(), "attempt": attempt_number,
                    "worker_attempt": self.worker_attempt,
                    "retrieved_at": utc_now(), "credentials_used": False,
                }
                write_json_exclusive(destination.with_suffix(destination.suffix + ".provenance.json"), provenance)
                return provenance, False
            except Exception as error:
                write_json_exclusive(failed, {
                    "status": "FAILED", "key": row["key"], "url": url,
                    "attempt": attempt_number, "bytes_preserved": size,
                    "partial_path": str(partial), "error_class": type(error).__name__,
                    "error": str(error), "retryable": attempt_number < MAX_ATTEMPTS,
                })
                if "identity drift" in str(error) or attempt_number == MAX_ATTEMPTS:
                    raise
                time.sleep(backoff_seconds(attempt_number))
        raise RuntimeError("bounded download attempts exhausted")


def format_s3_last_modified(value):
    parsed = datetime.strptime(value.split(".", 1)[0].rstrip("Z"), "%Y-%m-%dT%H:%M:%S")
    return parsed.strftime("%a, %d %b %Y %H:%M:%S GMT")


def canonical_column(name):
    return re.sub(r"[^a-z0-9]", "", name.lower())


def column_map(names):
    return {canonical_column(name): name for name in names}


def value(record, name):
    return record.get(name)


def iso_value(item):
    if item is None:
        return None
    if hasattr(item, "isoformat"):
        return item.isoformat()
    return str(item)


def finite_coordinate(latitude, longitude):
    try:
        latitude = float(latitude)
        longitude = float(longitude)
    except (TypeError, ValueError):
        return False
    return (math.isfinite(latitude) and math.isfinite(longitude)
            and -90 <= latitude <= 90 and -180 <= longitude <= 180
            and not (latitude == 0 and longitude == 0))


def privacy_eligible(raw):
    generalization = str(raw.get("datageneralizations") or "").strip().casefold()
    withheld = str(raw.get("informationwithheld") or "").strip().casefold()
    access = str(raw.get("accessrights") or "").strip().casefold()
    if generalization:
        return False
    if withheld:
        coordinate_terms = ("coordinate", "location", "locality", "latitude", "longitude", "sensitive", "privacy")
        if any(term in withheld for term in coordinate_terms):
            return False
        raise RuntimeError("ambiguous GBIF informationWithheld value")
    if access:
        restricted = ("private", "restricted", "confidential", "not public", "no access")
        public = ("public", "open", "creative commons", "http://", "https://", "cc0", "cc-by")
        if any(term in access for term in restricted):
            return False
        if not any(term in access for term in public):
            raise RuntimeError("ambiguous GBIF accessRights value")
    return True


def normalized_record(raw, species_by_key):
    species_key = str(raw.get("specieskey") or "")
    if species_key not in species_by_key:
        return None
    if str(raw.get("datasetkey") or "") == INAT_DATASET:
        return None
    if str(raw.get("occurrencestatus") or "").upper() != "PRESENT":
        return None
    if not finite_coordinate(raw.get("decimallatitude"), raw.get("decimallongitude")):
        return None
    if not privacy_eligible(raw):
        return None
    license_value = LICENSE_MAP.get(str(raw.get("license") or ""))
    if not license_value:
        return None
    issues = list(raw.get("issue") or [])
    if GEOSPATIAL_ISSUES.intersection(issues):
        return None
    try:
        key = int(raw.get("gbifid"))
    except (TypeError, ValueError):
        raise RuntimeError("GBIF snapshot stable ID is not numeric")
    if key <= 0:
        raise RuntimeError("GBIF snapshot stable ID is not positive")
    recorded_by = raw.get("recordedby") or []
    if isinstance(recorded_by, str):
        recorded_by = [recorded_by]
    identified_by = raw.get("identifiedby") or []
    if isinstance(identified_by, str):
        identified_by = [identified_by]
    return {
        "key": key,
        "datasetKey": str(raw.get("datasetkey") or ""),
        "occurrenceID": raw.get("occurrenceid"),
        "catalogNumber": raw.get("catalognumber"),
        "recordNumber": raw.get("recordnumber"),
        "references": raw.get("references"),
        "taxonKey": str(raw.get("taxonkey") or species_key),
        "acceptedTaxonKey": species_key,
        "speciesKey": species_key,
        "scientificName": raw.get("scientificname"),
        "decimalLatitude": raw.get("decimallatitude"),
        "decimalLongitude": raw.get("decimallongitude"),
        "coordinateUncertaintyInMeters": raw.get("coordinateuncertaintyinmeters"),
        "eventDate": iso_value(raw.get("eventdate")),
        "year": raw.get("year"), "month": raw.get("month"), "day": raw.get("day"),
        "basisOfRecord": raw.get("basisofrecord"),
        "occurrenceStatus": "PRESENT",
        "license": license_value,
        "rightsHolder": raw.get("rightsholder"),
        "recordedBy": recorded_by,
        "identifiedBy": identified_by,
        "publishingOrgKey": raw.get("publishingorgkey"),
        "lastInterpreted": iso_value(raw.get("lastinterpreted")),
        "issues": issues,
        "informationWithheld": raw.get("informationwithheld") or "",
        "dataGeneralizations": raw.get("datageneralizations") or "",
        "accessRights": raw.get("accessrights") or "",
        "countryCode": raw.get("countrycode"),
        "stateProvince": raw.get("stateprovince"),
        "locality": raw.get("locality"),
        "_dataset_species_id": species_by_key[species_key]["dataset_species_id"],
        "_target_label": species_by_key[species_key]["target_label"],
    }


PARQUET_FIELDS = [
    "gbifid", "datasetkey", "occurrencestatus", "specieskey", "taxonkey",
    "occurrenceid", "catalognumber", "recordnumber", "references", "scientificname",
    "decimallatitude", "decimallongitude", "coordinateuncertaintyinmeters",
    "eventdate", "year", "month", "day", "basisofrecord", "license",
    "rightsholder", "recordedby", "identifiedby", "publishingorgkey", "lastinterpreted",
    "issue", "informationwithheld", "datageneralizations", "accessrights",
    "countrycode", "stateprovince", "locality",
]


def scan_snapshot(source_paths, taxonomy_rows):
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    species_by_key = {row["gbif_taxon_key"]: row for row in taxonomy_rows}
    accepted = {row["dataset_species_id"]: [] for row in taxonomy_rows}
    all_keys = set()
    for source_path in source_paths:
        parquet = pq.ParquetFile(str(source_path))
        mapping = column_map(parquet.schema_arrow.names)
        missing = [name for name in PARQUET_FIELDS if name not in mapping]
        if missing:
            raise RuntimeError("GBIF snapshot schema missing {} in {}".format(missing, source_path))
        columns = [mapping[name] for name in PARQUET_FIELDS]
        for batch in parquet.iter_batches(batch_size=131072, columns=columns):
            names = column_map(batch.schema.names)
            species = pc.cast(batch.column(batch.schema.get_field_index(names["specieskey"])), pa.string())
            dataset = pc.cast(batch.column(batch.schema.get_field_index(names["datasetkey"])), pa.string())
            status = pc.cast(batch.column(batch.schema.get_field_index(names["occurrencestatus"])), pa.string())
            license_col = pc.cast(batch.column(batch.schema.get_field_index(names["license"])), pa.string())
            mask = pc.and_(
                pc.is_in(species, value_set=pa.array(sorted(species_by_key))),
                pc.and_(pc.not_equal(dataset, pa.scalar(INAT_DATASET)),
                        pc.equal(status, pa.scalar("PRESENT"))),
            )
            mask = pc.and_(mask, pc.is_in(license_col, value_set=pa.array(sorted(LICENSE_MAP))))
            filtered = batch.filter(mask)
            for raw_row in filtered.to_pylist():
                canonical = {canonical_column(name): item for name, item in raw_row.items()}
                record = normalized_record(canonical, species_by_key)
                if record is None:
                    continue
                key = record["key"]
                if key in all_keys:
                    raise RuntimeError("duplicate GBIF stable ID across complete snapshot")
                all_keys.add(key)
                species_id = record.pop("_dataset_species_id")
                record.pop("_target_label")
                accepted[species_id].append(record)
    for records in accepted.values():
        records.sort(key=lambda row: row["key"])
    return accepted


def write_pass(root, pass_number, records_by_species, taxonomy_rows, source_manifest_sha):
    if root.exists():
        raise RuntimeError("B025 deterministic pass collision")
    species_rows = []
    page_rows = []
    global_keys = []
    labels = {row["dataset_species_id"]: row["target_label"] for row in taxonomy_rows}
    for species_id in sorted(records_by_species):
        records = records_by_species[species_id]
        if not records:
            raise RuntimeError("B025 taxonomy/support failure: species {} has zero eligible GBIF records".format(
                species_id
            ))
        keys = [row["key"] for row in records]
        if keys != sorted(keys) or len(keys) != len(set(keys)):
            raise RuntimeError("B025 per-species key ordering/uniqueness failure")
        global_keys.extend(keys)
        species_root = root / "gbif/species_{:03d}".format(species_id)
        for offset in range(0, len(records), PAGE_SIZE):
            page_number = offset // PAGE_SIZE + 1
            selected = records[offset:offset + PAGE_SIZE]
            payload = {
                "count": len(records), "endOfRecords": offset + len(selected) == len(records),
                "limit": PAGE_SIZE, "offset": offset, "results": selected,
            }
            raw = canonical_json(payload)
            name = "page_{:06d}.json".format(page_number)
            page_path = species_root / "pages" / name
            write_bytes_exclusive(page_path, raw)
            provenance = {
                "schema_version": 1, "batch": "B025", "task": "T105",
                "source": "gbif_official_monthly_snapshot", "pass": pass_number,
                "dataset_species_id": species_id, "target_label": labels[species_id],
                "page_index": page_number, "offset": offset, "limit": PAGE_SIZE,
                "records": len(selected), "first_key": selected[0]["key"],
                "last_key": selected[-1]["key"], "expected_species_records": len(records),
                "response_bytes": len(raw), "response_sha256": sha256_bytes(raw),
                "raw_relative_path": str(page_path.relative_to(root)),
                "source_object_manifest_sha256": source_manifest_sha,
            }
            write_json_exclusive(species_root / "provenance" / name, provenance)
            page_rows.append({
                "dataset_species_id": species_id, "page_index": page_number,
                "path": str(page_path.relative_to(root)), "size": len(raw),
                "sha256": sha256_bytes(raw), "records": len(selected),
            })
        terminal = canonical_json({
            "count": len(records), "endOfRecords": True, "limit": 0,
            "offset": 0, "results": [],
        })
        terminal_path = species_root / "terminal_count.response.json"
        write_bytes_exclusive(terminal_path, terminal)
        write_json_exclusive(species_root / "terminal_count.json", {
            "schema_version": 1, "batch": "B025", "task": "T105",
            "source": "gbif_official_monthly_snapshot", "pass": pass_number,
            "dataset_species_id": species_id, "target_label": labels[species_id],
            "terminal_count": len(records), "response_bytes": len(terminal),
            "response_sha256": sha256_bytes(terminal),
            "raw_relative_path": str(terminal_path.relative_to(root)),
        })
        key_identity = sha256_bytes("".join("{}\n".format(key) for key in keys).encode("utf-8"))
        species_rows.append({
            "dataset_species_id": species_id, "target_label": labels[species_id],
            "records": len(records), "pages": int(math.ceil(len(records) / float(PAGE_SIZE))),
            "first_key": keys[0] if keys else None, "last_key": keys[-1] if keys else None,
            "ordered_key_sha256": key_identity,
            "terminal_response_sha256": sha256_bytes(terminal),
        })
    if len(global_keys) != len(set(global_keys)):
        raise RuntimeError("B025 global GBIF key uniqueness failure")
    manifest = {
        "schema_version": 1, "batch": "B025", "task": "T105",
        "evaluation": "E145", "status": "PASS", "pass": pass_number,
        "source_object_manifest_sha256": source_manifest_sha,
        "records": len(global_keys), "pages": len(page_rows), "species": species_rows,
        "pages_ledger": page_rows,
        "ordered_global_key_sha256": sha256_bytes(
            "".join("{}\n".format(key) for key in sorted(global_keys)).encode("utf-8")
        ),
        "ordered_page_payload_sha256": sha256_bytes(
            "".join("{}|{}|{}\n".format(row["path"], row["size"], row["sha256"])
                    for row in page_rows).encode("utf-8")
        ),
        "historical_gbif_pages_reused": 0,
        "geographic_exclusion": None,
    }
    write_json_exclusive(root / "pass_manifest.json", manifest)
    return manifest


def replay_identity(manifest):
    return {
        "records": manifest["records"], "pages": manifest["pages"],
        "species": [{
            "dataset_species_id": row["dataset_species_id"], "records": row["records"],
            "pages": row["pages"], "ordered_key_sha256": row["ordered_key_sha256"],
            "terminal_response_sha256": row["terminal_response_sha256"],
        } for row in manifest["species"]],
        "ordered_global_key_sha256": manifest["ordered_global_key_sha256"],
        "ordered_page_payload_sha256": manifest["ordered_page_payload_sha256"],
    }


def file_record(path, root):
    return {
        "path": str(path.relative_to(root)), "size": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def verify_exact_manifest(root, manifest):
    expected = {row["path"]: row for row in manifest["files"]}
    actual = {
        str(path.relative_to(root)): path for path in root.rglob("*")
        if path.is_file() and path.name != "manifest.json"
    }
    if set(expected) != set(actual):
        raise RuntimeError("B025 combined raw exact set mismatch")
    for name, row in expected.items():
        path = actual[name]
        if path.stat().st_size != row["size"] or sha256_file(path) != row["sha256"]:
            raise RuntimeError("B025 combined raw size/hash mismatch: {}".format(name))


def build_combined(attempt, run_root, worker_attempt, snapshot_prefix, inventory,
                   source_manifest, pass_one, pass_two, taxonomy_rows):
    stage = run_root / "combined_raw_stage"
    if stage.exists() or FINAL_RAW.exists() or RESULT_ROOT.exists():
        raise RuntimeError("B025 combined/final/result collision")
    stage.mkdir(parents=True, exist_ok=False)
    pointer_path = B024_ATTEMPT / "inaturalist_archive/extraction_pointer.json"
    if sha256_file(pointer_path) != INAT_POINTER_SHA256:
        raise RuntimeError("preserved August-20 extraction pointer drift")
    with open(str(pointer_path), encoding="utf-8") as handle:
        pointer = json.load(handle)
    if (pointer.get("status") != "PASS" or len(pointer.get("species") or []) != 20
            or pointer.get("eligible_rows") != 78856):
        raise RuntimeError("preserved August-20 extraction closure drift")
    copy_exclusive(pointer_path, stage / "inaturalist_archive/extraction_pointer.json")
    for row in pointer["species"]:
        source = B024_ATTEMPT / row["path"]
        if source.stat().st_size != row["size"] or sha256_file(source) != row["sha256"]:
            raise RuntimeError("preserved August-20 extraction file drift")
        copy_exclusive(source, stage / row["path"])
    accepted_root = run_root / "passes/pass_002/gbif"
    for source in sorted(path for path in accepted_root.rglob("*") if path.is_file()):
        copy_exclusive(source, stage / "gbif" / source.relative_to(accepted_root))
    copy_exclusive(run_root / "source_inventory.json", stage / "gbif_snapshot/source_inventory.json")
    copy_exclusive(run_root / "source_object_manifest.json", stage / "gbif_snapshot/source_object_manifest.json")
    copy_exclusive(run_root / "pass_comparison.json", stage / "gbif_snapshot/pass_comparison.json")
    copy_exclusive(run_root / "passes/pass_001/pass_manifest.json", stage / "gbif_snapshot/pass_001_manifest.json")
    copy_exclusive(run_root / "passes/pass_002/pass_manifest.json", stage / "gbif_snapshot/pass_002_manifest.json")
    citation_source = attempt / "source_objects/citation.txt"
    if not citation_source.is_file():
        raise RuntimeError("official GBIF citation.txt absent")
    copy_exclusive(citation_source, stage / "gbif_snapshot/citation.txt")
    gbif_by_id = {row["dataset_species_id"]: row for row in pass_two["species"]}
    species = []
    for inat in sorted(pointer["species"], key=lambda row: int(row["dataset_species_id"])):
        species_id = int(inat["dataset_species_id"])
        species.append({
            "dataset_species_id": species_id, "target_label": inat["target_label"],
            "inaturalist": inat, "gbif": gbif_by_id[species_id],
        })
    source_summary = {
        "schema_version": 3, "batch": "B025", "task": "T105",
        "evaluation": "E145", "status": "PASS",
        "source_contract_sha256": CONTRACT_SHA256,
        "inaturalist_source_contract_sha256": pointer["source_contract_sha256"],
        "inaturalist_transport": "official weekly Darwin Core archive",
        "inaturalist_snapshot_last_modified": "Thu, 20 Aug 2026 04:16:01 GMT",
        "inaturalist_archive_bytes": 28145674704,
        "inaturalist_archive_sha256": ARCHIVE_SHA256,
        "inaturalist_records": pointer["eligible_rows"],
        "gbif_transport": "official anonymous monthly AWS Open Data snapshot",
        "gbif_snapshot_prefix": snapshot_prefix,
        "gbif_snapshot_inventory_sha256": inventory["identity_sha256"],
        "gbif_source_object_manifest_sha256": source_manifest["ordered_identity_sha256"],
        "gbif_noninat_records": pass_two["records"], "gbif_pages": pass_two["pages"],
        "gbif_direct_inaturalist_records": 0, "historical_gbif_pages_reused": 0,
        "species": species, "geographic_exclusion": None,
        "karnataka_rajasthan_target_neighborhoods_retained": True,
        "raw_occurrence_upload": False,
    }
    write_json_exclusive(stage / "source_summary.json", source_summary)
    write_json_exclusive(stage / "source_ledger.json", {
        "schema_version": 1, "batch": "B025", "task": "T105", "status": "PASS",
        "worker_attempt": worker_attempt,
        "snapshot_prefix": snapshot_prefix, "inventory_identity_sha256": inventory["identity_sha256"],
        "source_object_identity_sha256": source_manifest["ordered_identity_sha256"],
        "pass_001_identity": replay_identity(pass_one), "pass_002_identity": replay_identity(pass_two),
        "historical_gbif_pages_reused": 0, "august_13_inaturalist_bytes_reused": 0,
    })
    readme = """# B025 E145 immutable combined raw snapshot

The iNaturalist leg is the preserved, independently rehashed August-20 weekly
Darwin Core extraction. The GBIF leg is freshly derived from one complete,
date-versioned official monthly GBIF AWS Open Data snapshot using anonymous
HTTPS. No historical GBIF page and no August-13 iNaturalist byte is accepted.

The GBIF source object inventory and full local mirror are preserved in the
B025 attempt. Two independent complete local Parquet passes must have identical
ordered GBIF keys, canonical page hashes, counts, and terminal responses before
this combined raw snapshot is atomically promoted. No geographic exclusion is
used. This is a public external-occurrence prior.
"""
    write_bytes_exclusive(stage / "README.md", readme.encode("utf-8"))
    replay_pre_manifest = sorted(
        (file_record(path, stage) for path in stage.rglob("*") if path.is_file()),
        key=lambda row: row["path"],
    )
    write_json_exclusive(stage / "independent_replay.json", {
        "schema_version": 1, "status": "PASS", "files": len(replay_pre_manifest),
        "bytes": sum(row["size"] for row in replay_pre_manifest),
        "ordered_identity_sha256": sha256_bytes(
            "".join("{}|{}|{}\n".format(row["path"], row["size"], row["sha256"])
                    for row in replay_pre_manifest).encode("utf-8")
        ),
        "pass_equality": replay_identity(pass_one) == replay_identity(pass_two),
    })
    files = sorted(
        (file_record(path, stage) for path in stage.rglob("*") if path.is_file()),
        key=lambda row: row["path"],
    )
    manifest = {
        "schema_version": 3, "batch": "B025", "task": "T105", "evaluation": "E145",
        "status": "PASS", "files_excluding_manifest": len(files),
        "bytes_excluding_manifest": sum(row["size"] for row in files), "files": files,
        "source_summary_sha256": sha256_file(stage / "source_summary.json"),
        "source_contract_sha256": CONTRACT_SHA256,
        "inaturalist_archive_sha256": ARCHIVE_SHA256,
        "gbif_snapshot_prefix": snapshot_prefix,
        "gbif_source_object_manifest_sha256": source_manifest["ordered_identity_sha256"],
        "historical_gbif_pages_reused": 0,
        "historical_august_13_inaturalist_shards_reused": 0,
        "raw_occurrence_upload": False, "overwrite_or_delete": False,
    }
    write_json_exclusive(stage / "manifest.json", manifest)
    verify_exact_manifest(stage, manifest)
    if FINAL_RAW.exists():
        raise RuntimeError("B025 final collision before promotion")
    os.rename(str(stage), str(FINAL_RAW))
    return source_summary, manifest


def initialize_attempt(attempt, job_id, code_commit, worker_attempt,
                       predecessor_job_id=None, predecessor_state=None):
    if attempt != B025_ATTEMPT or FINAL_RAW.exists() or RESULT_ROOT.exists():
        raise RuntimeError("B025 exact path/collision guard")
    if not B024_ATTEMPT.is_dir():
        raise RuntimeError("preserved B024 attempt absent")
    if sha256_file(B024_ATTEMPT / "archive/archive_range_manifest.json") != ARCHIVE_MANIFEST_SHA256:
        raise RuntimeError("preserved B024 archive manifest drift")
    if worker_attempt == 1:
        if attempt.exists():
            raise RuntimeError("B025 fresh attempt collision")
        if predecessor_job_id is not None or predecessor_state is not None:
            raise RuntimeError("B025 first worker predecessor drift")
        attempt.mkdir(parents=True, exist_ok=False)
        run_root = attempt
    elif worker_attempt == 2:
        if not attempt.is_dir():
            raise RuntimeError("B025 continuation attempt absent")
        if str(predecessor_job_id or "") != ORIGINAL_WORKER_JOB_ID or predecessor_state != "TIMEOUT":
            raise RuntimeError("B025 continuation terminal predecessor gate")
        if (attempt / "worker_failure.json").exists() or (attempt / "worker_complete.json").exists():
            raise RuntimeError("B025 continuation predecessor outcome is not resumable")
        with open(str(attempt / "worker_start.json"), encoding="utf-8") as handle:
            original_start = json.load(handle)
        if (str(original_start.get("slurm_job_id")) != ORIGINAL_WORKER_JOB_ID
                or original_start.get("status") != "STARTED"):
            raise RuntimeError("B025 continuation original worker identity drift")
        run_root = attempt / "continuations/run_002"
        if run_root.exists():
            raise RuntimeError("B025 continuation run collision")
        run_root.mkdir(parents=True, exist_ok=False)
    else:
        raise RuntimeError("B025 worker attempt must be 1 or 2")
    write_json_exclusive(run_root / "worker_start.json", {
        "schema_version": 2, "batch": "B025", "task": "T105", "status": "STARTED",
        "started_at": utc_now(), "slurm_job_id": job_id, "code_commit": code_commit,
        "worker_attempt": worker_attempt, "predecessor_job_id": predecessor_job_id,
        "predecessor_state": predecessor_state, "credentials_read": False,
        "historical_gbif_pages_reused": 0,
    })
    return run_root


def disk_gate(path):
    usage = shutil.disk_usage(str(path))
    stat = os.statvfs(str(path))
    disk = float(usage.used) / float(usage.total)
    inodes = 1.0 - float(stat.f_favail) / float(stat.f_files)
    if disk >= 0.85 or inodes >= 0.85:
        raise RuntimeError("B025 disk/inode stop gate")
    return {"disk_used_fraction": disk, "inode_used_fraction": inodes}


def projected_disk_gate(path, bytes_to_add):
    usage = shutil.disk_usage(str(path))
    if float(usage.used + int(bytes_to_add)) / float(usage.total) >= 0.85:
        raise RuntimeError("B025 projected full-mirror disk stop gate")


def rehash_preserved_inaturalist(output_root):
    """Independently replay every preserved B024 range and extraction hash."""
    manifest_path = B024_ATTEMPT / "archive/archive_range_manifest.json"
    with open(str(manifest_path), encoding="utf-8") as handle:
        manifest = json.load(handle)
    ranges = sorted(manifest.get("ranges") or [], key=lambda row: int(row["range_index"]))
    pre_repair = len(ranges) - int(manifest.get("new_range_shards", -1))
    if (manifest.get("status") != "PASS" or len(ranges) != 210 or pre_repair != 106
            or manifest.get("historical_august_13_inaturalist_shards_reused") != 0):
        raise RuntimeError("preserved B024 range closure drift")
    expected_start = 0
    full_digest = hashlib.sha256()
    verified_ranges = []
    for row in ranges:
        if int(row["start"]) != expected_start or int(row["end"]) < int(row["start"]):
            raise RuntimeError("preserved B024 range continuity failure")
        path = B024_ATTEMPT / row["relative_path"]
        digest = hashlib.sha256()
        size = 0
        with open(str(path), "rb") as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
                full_digest.update(chunk)
                size += len(chunk)
        expected_size = int(row["end"]) - int(row["start"]) + 1
        if size != expected_size or size != int(row["response_bytes"]) or digest.hexdigest() != row["sha256"]:
            raise RuntimeError("preserved B024 range hash/size drift")
        verified_ranges.append({
            "range_index": int(row["range_index"]), "path": row["relative_path"],
            "size": size, "sha256": digest.hexdigest(),
        })
        expected_start = int(row["end"]) + 1
    if expected_start != int(manifest["bytes"]):
        raise RuntimeError("preserved B024 reconstructed size drift")
    if full_digest.hexdigest() != manifest["full_archive_sha256"] or full_digest.hexdigest() != ARCHIVE_SHA256:
        raise RuntimeError("preserved B024 reconstructed archive hash drift")

    pointer_path = B024_ATTEMPT / "inaturalist_archive/extraction_pointer.json"
    if sha256_file(pointer_path) != INAT_POINTER_SHA256:
        raise RuntimeError("preserved B024 extraction pointer drift")
    with open(str(pointer_path), encoding="utf-8") as handle:
        pointer = json.load(handle)
    extraction_rows = []
    for row in sorted(pointer.get("species") or [], key=lambda item: int(item["dataset_species_id"])):
        path = B024_ATTEMPT / row["path"]
        observed_size = path.stat().st_size
        observed_sha = sha256_file(path)
        if observed_size != int(row["size"]) or observed_sha != row["sha256"]:
            raise RuntimeError("preserved B024 extraction hash/size drift")
        extraction_rows.append({
            "dataset_species_id": int(row["dataset_species_id"]), "path": row["path"],
            "size": observed_size, "sha256": observed_sha,
        })
    if len(extraction_rows) != 20 or int(pointer.get("eligible_rows", -1)) != 78856:
        raise RuntimeError("preserved B024 extraction closure drift")
    ledger = {
        "schema_version": 1, "batch": "B025", "task": "T105", "status": "PASS",
        "rehash_completed_at": utc_now(), "archive_range_shards": len(verified_ranges),
        "pre_repair_valid_range_shards": pre_repair,
        "repair_range_shards": int(manifest["new_range_shards"]),
        "archive_bytes": expected_start, "archive_sha256": full_digest.hexdigest(),
        "range_manifest_sha256": sha256_file(manifest_path), "ranges": verified_ranges,
        "extraction_pointer_sha256": INAT_POINTER_SHA256,
        "extraction_files": extraction_rows, "eligible_rows": int(pointer["eligible_rows"]),
        "historical_august_13_inaturalist_shards_reused": 0,
        "historical_august_13_inaturalist_bytes_reused": 0,
    }
    write_json_exclusive(output_root / "preserved_inaturalist_rehash.json", ledger)
    return ledger


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempt", type=Path, required=True)
    parser.add_argument("--final", type=Path, required=True)
    parser.add_argument("--code-commit", required=True)
    parser.add_argument("--slurm-job-id", required=True)
    parser.add_argument("--worker-attempt", type=int, choices=(1, 2), default=1)
    parser.add_argument("--predecessor-job-id")
    parser.add_argument("--predecessor-state")
    args = parser.parse_args()
    load_contract()
    taxonomy_rows = load_taxonomy()
    if args.attempt != B025_ATTEMPT or args.final != FINAL_RAW:
        raise RuntimeError("B025 command path guard")
    run_root = initialize_attempt(
        args.attempt, args.slurm_job_id, args.code_commit, args.worker_attempt,
        args.predecessor_job_id, args.predecessor_state,
    )
    try:
        disk_gate(args.attempt.parent)
        rehash_preserved_inaturalist(run_root)
        client = PublicS3(args.attempt, args.worker_attempt)
        discovery = client.list_page("occurrence/", "snapshot_discovery", delimiter="/")
        snapshot_prefix = select_snapshot_prefix(discovery["common_prefixes"])
        if snapshot_prefix != PINNED_SNAPSHOT_PREFIX:
            raise RuntimeError("pinned official GBIF snapshot prefix drift")
        inventory_one, hashes_one = client.list_all(snapshot_prefix, 1)
        write_json_exclusive(run_root / "inventory_pass_001.json", {
            "schema_version": 1, "status": "PASS", "snapshot_prefix": snapshot_prefix,
            "objects": inventory_one, "response_sha256s": hashes_one,
            "identity_sha256": inventory_identity(inventory_one),
        })
        time.sleep(10)
        inventory_two, hashes_two = client.list_all(snapshot_prefix, 2)
        if inventory_one != inventory_two:
            raise RuntimeError("official GBIF snapshot inventory drift")
        inventory_counts, parquet_rows = validate_pinned_inventory(snapshot_prefix, inventory_two)
        if args.worker_attempt == 2:
            with open(str(args.attempt / "source_inventory.json"), encoding="utf-8") as handle:
                original_inventory = json.load(handle)
            original_identity = {
                "snapshot_prefix": original_inventory.get("snapshot_prefix"),
                "identity_sha256": original_inventory.get("identity_sha256"),
                "object_count": original_inventory.get("object_count"),
                "bytes": original_inventory.get("bytes"),
                "parquet_objects": original_inventory.get("parquet_objects"),
                "parquet_bytes": original_inventory.get("parquet_bytes"),
            }
            if (original_inventory.get("status") != "PASS"
                    or original_inventory.get("objects") != inventory_two
                    or original_identity != inventory_counts):
                raise RuntimeError("B025 continuation original inventory identity drift")
        citation_key = snapshot_prefix + "citation.txt"
        if citation_key not in {row["key"] for row in inventory_two}:
            raise RuntimeError("official GBIF citation object absent")
        if not parquet_rows:
            raise RuntimeError("official GBIF Parquet object set absent")
        inventory = {
            "schema_version": 1, "batch": "B025", "task": "T105", "status": "PASS",
            "snapshot_prefix": snapshot_prefix, "objects": inventory_two,
            "object_count": len(inventory_two), "bytes": sum(row["size"] for row in inventory_two),
            "parquet_objects": len(parquet_rows), "parquet_bytes": sum(row["size"] for row in parquet_rows),
            "identity_sha256": inventory_identity(inventory_two),
            "inventory_pass_001_response_sha256s": hashes_one,
            "inventory_pass_002_response_sha256s": hashes_two,
            "credentials_used": False, "worker_attempt": args.worker_attempt,
            "pinned_inventory_identity_sha256": PINNED_INVENTORY_SHA256,
        }
        write_json_exclusive(run_root / "source_inventory.json", inventory)
        remaining_bytes = sum(
            row["size"] for row in inventory_two if row["size"] > 0
            and not (args.attempt / "source_objects" / row["key"][len(snapshot_prefix):]).exists()
        )
        projected_disk_gate(args.attempt, remaining_bytes)
        downloaded = []
        object_ledger = []
        for ordinal, row in enumerate(inventory_two, 1):
            relative = row["key"][len(snapshot_prefix):]
            if not relative or row["size"] == 0:
                continue
            provenance, skipped = client.download_exact(
                row, args.attempt / "source_objects" / relative, ordinal
            )
            downloaded.append(provenance)
            object_ledger.append({
                "key": row["key"], "size": row["size"], "etag": row["etag"],
                "last_modified": row["last_modified"], "sha256": provenance["sha256"],
                "action": "verified_completed_skip" if skipped else "fresh_conditional_download",
            })
            disk_gate(args.attempt)
        downloaded.sort(key=lambda row: row["key"])
        object_ledger.sort(key=lambda row: row["key"])
        expected_nonempty = [row for row in inventory_two if row["size"] > 0]
        if ([row["key"] for row in downloaded]
                != [row["key"] for row in expected_nonempty]):
            raise RuntimeError("local GBIF source mirror exact object-set mismatch")
        write_json_exclusive(run_root / "object_resume_ledger.json", {
            "schema_version": 1, "batch": "B025", "task": "T105", "status": "PASS",
            "worker_attempt": args.worker_attempt, "snapshot_prefix": snapshot_prefix,
            "inventory_identity_sha256": PINNED_INVENTORY_SHA256,
            "objects": object_ledger,
            "verified_completed_skips": sum(row["action"] == "verified_completed_skip" for row in object_ledger),
            "fresh_conditional_downloads": sum(row["action"] == "fresh_conditional_download" for row in object_ledger),
            "overwrite_or_delete": False,
        })
        source_manifest = {
            "schema_version": 1, "batch": "B025", "task": "T105", "status": "PASS",
            "snapshot_prefix": snapshot_prefix, "objects": downloaded,
            "object_count": len(downloaded), "bytes": sum(row["size"] for row in downloaded),
            "ordered_identity_sha256": sha256_bytes(
                "".join("{}|{}|{}|{}|{}\n".format(
                    row["key"], row["size"], row["etag"], row["last_modified"], row["sha256"]
                ) for row in downloaded).encode("utf-8")
            ),
            "credentials_used": False, "full_source_mirror": True,
            "worker_attempt": args.worker_attempt,
            "inventory_identity_sha256": PINNED_INVENTORY_SHA256,
        }
        write_json_exclusive(run_root / "source_object_manifest.json", source_manifest)
        source_paths = sorted(
            path for path in (args.attempt / "source_objects/occurrence.parquet").rglob("*")
            if (path.is_file() and ".provenance." not in path.name
                and ".partial_attempt_" not in path.name and ".partial_worker_" not in path.name)
        )
        if len(source_paths) != len(parquet_rows):
            raise RuntimeError("local Parquet source-object set mismatch")
        records_one = scan_snapshot(source_paths, taxonomy_rows)
        pass_one = write_pass(
            run_root / "passes/pass_001", 1, records_one, taxonomy_rows,
            source_manifest["ordered_identity_sha256"],
        )
        records_two = scan_snapshot(source_paths, taxonomy_rows)
        pass_two = write_pass(
            run_root / "passes/pass_002", 2, records_two, taxonomy_rows,
            source_manifest["ordered_identity_sha256"],
        )
        equal = replay_identity(pass_one) == replay_identity(pass_two)
        write_json_exclusive(run_root / "pass_comparison.json", {
            "schema_version": 1, "batch": "B025", "task": "T105",
            "status": "PASS" if equal else "FAILED", "identical": equal,
            "pass_001": replay_identity(pass_one), "pass_002": replay_identity(pass_two),
            "historical_gbif_pages_reused": 0, "worker_attempt": args.worker_attempt,
        })
        if not equal:
            raise RuntimeError("B025 independent GBIF replay mismatch")
        summary, manifest = build_combined(
            args.attempt, run_root, args.worker_attempt, snapshot_prefix, inventory, source_manifest,
            pass_one, pass_two, taxonomy_rows,
        )
        write_json_exclusive(run_root / "worker_complete.json", {
            "schema_version": 1, "batch": "B025", "task": "T105", "status": "PASS",
            "completed_at": utc_now(), "slurm_job_id": args.slurm_job_id,
            "worker_attempt": args.worker_attempt,
            "raw_manifest_sha256": sha256_file(FINAL_RAW / "manifest.json"),
            "gbif_records": summary["gbif_noninat_records"],
            "source_object_identity_sha256": source_manifest["ordered_identity_sha256"],
            "files_excluding_manifest": manifest["files_excluding_manifest"],
        })
    except Exception as error:
        write_json_exclusive(run_root / "worker_failure.json", {
            "schema_version": 1, "batch": "B025", "task": "T105", "status": "FAILED",
            "failed_at": utc_now(), "slurm_job_id": args.slurm_job_id,
            "worker_attempt": args.worker_attempt,
            "error_class": type(error).__name__, "error": str(error),
            "further_worker_permitted": False, "overwrite_or_delete": False,
        })
        raise


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Acquire B024/T104 from the pinned weekly iNaturalist archive plus GBIF.

The archive is downloaded as fixed create-only HTTP range shards. Failed shard
attempts are preserved and a repair creates only a new numbered attempt. The
complete immutable ZIP is exposed through a seekable concatenated reader, so no
second 28 GB assembled copy is needed. Only the observations core is scanned;
media and DNA members are never extracted.
"""

import argparse
import bisect
import csv
import hashlib
import importlib.util
import io
import json
import math
import os
import re
import shutil
import time
import zipfile
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


t086 = load_module("t086_contract", HERE / "prepare_source_contract.py")
live = load_module("t087_live", HERE / "acquire_occurrence_snapshot.py")

AMENDMENT = REPO / "analysis_outputs/location_prior_external_20260818/t103_source_contract_weekly_archive_20260820.json"
AMENDMENT_SHA256 = "9d9beda224d850d2d73783fdaa486040a37a7cb92b46faf7fe576f4c7459ef71"
TAXONOMY = REPO / "analysis_outputs/location_prior_external_20260818/t086_source_contract_obscuration_none/taxonomy.csv"
CORRECTED_ATTEMPT = t086.RAW_ROOT / "attempts/t087_raw_obscuration_none_39652365"
HISTORICAL_WEEKLY_ATTEMPT = t086.RAW_ROOT / "attempts/t087_weekly_archive_39652365"
HISTORICAL_STOP = REPO / "analysis_outputs/loop_state/b023_successor_reconcile_and_t087_stop_39746558.json"
HISTORICAL_STOP_SHA256 = "eaeadce6dab0011de738726943261f4ba6a5f51da4a7335a9c2dd8bb02dfd014"
WEEKLY_ATTEMPT = t086.RAW_ROOT / "attempts/t104_weekly_archive_39975356"
FINAL_RAW = t086.RAW_ROOT / "raw_snapshot"
RANGE_RE = re.compile(r"^range_(\d{3})_attempt_(\d{3})\.(bin|json)$")
TAXON_ID_RE = re.compile(r"(\d+)$")
ALLOWED_LICENSES = {
    "http://creativecommons.org/publicdomain/zero/1.0",
    "https://creativecommons.org/publicdomain/zero/1.0",
    "http://creativecommons.org/licenses/by/4.0",
    "https://creativecommons.org/licenses/by/4.0",
    "http://creativecommons.org/licenses/by-nc/4.0",
    "https://creativecommons.org/licenses/by-nc/4.0",
}


class SourceIdentityDrift(RuntimeError):
    """The remote object no longer has the exact pinned identity."""


class ResponseValidationError(RuntimeError):
    """A response for the pinned object failed transport validation."""


def utc_now():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def sha256_file(path):
    digest = hashlib.sha256()
    with open(str(path), "rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(value):
    return hashlib.sha256(value).hexdigest()


def write_json_exclusive(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(str(path), "x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, ensure_ascii=False)
        handle.write("\n")


def read_json(path):
    with open(str(path), encoding="utf-8") as handle:
        return json.load(handle)


def normalized_license(value):
    value = (value or "").strip().lower().rstrip("/")
    if value.endswith("/legalcode"):
        value = value[:-10].rstrip("/")
    return value


def finite_coordinate(latitude, longitude):
    try:
        latitude = float(latitude)
        longitude = float(longitude)
    except (TypeError, ValueError):
        return False
    return (math.isfinite(latitude) and math.isfinite(longitude)
            and -90 <= latitude <= 90 and -180 <= longitude <= 180)


def disk_gate(path):
    usage = shutil.disk_usage(str(path))
    used_fraction = float(usage.used) / float(usage.total)
    stat = os.statvfs(str(path))
    inode_fraction = 1.0 - (float(stat.f_favail) / float(stat.f_files))
    if used_fraction >= 0.85 or inode_fraction >= 0.85:
        raise RuntimeError("disk/inode stop gate: {:.3f}/{:.3f}".format(used_fraction, inode_fraction))
    return {"disk_used_fraction": used_fraction, "inode_used_fraction": inode_fraction}


def load_contract():
    if sha256_file(AMENDMENT) != AMENDMENT_SHA256:
        raise RuntimeError("B024 weekly archive contract hash drift")
    if sha256_file(HISTORICAL_STOP) != HISTORICAL_STOP_SHA256:
        raise RuntimeError("historical B023/T087 stop evidence hash drift")
    contract = read_json(AMENDMENT)
    inherited, counts = live.load_contract()
    archive = contract["inaturalist_archive"]
    transport = archive["transport"]
    if (contract.get("batch") != "B024" or contract.get("task") != "T103"
            or contract.get("schema_version") != 2
            or math.ceil(archive["content_length"] / transport["range_shard_bytes"])
            != transport["expected_range_shards"]
            or transport["expected_range_shards"] != 210
            or archive.get("expected_dataset_title") != "iNaturalist Research-grade Observations"
            or archive.get("expected_archive_license") != "CC-BY-NC-4.0"
            or archive.get("expected_eligible_observation_licenses")
            != ["CC0", "CC-BY", "CC-BY-NC"]):
        raise RuntimeError("archive shard arithmetic drift")
    retry = transport.get("retry") or {}
    recovery = contract.get("authority", {}).get("recovery_amendment") or {}
    if (retry.get("maximum_attempts_per_required_head") != 5
            or retry.get("all_required_head_calls_use_bounded_retry") is not True
            or retry.get("identity_drift_is_retryable") is not False
            or recovery.get("launch_defect_job_id") != 39977685
            or recovery.get("launch_defect_consumes_source_worker_systemic_failure_budget") is not False
            or recovery.get("source_worker_systemic_failure_job_ids") != [39978134]
            or recovery.get("source_worker_systemic_failures_consumed") != 1
            or recovery.get("exact_resume_repair_worker_permitted") is not True
            or recovery.get("resume_worker_attempt") != 2):
        raise RuntimeError("B024 recovery amendment or required-HEAD retry policy drift")
    if contract["gbif"]["direct_inaturalist_dataset_key_excluded_server_side"] != t086.GBIF_INAT_DATASET:
        raise RuntimeError("direct iNaturalist GBIF exclusion drift")
    if contract["destinations"]["fresh_attempt"] != str(WEEKLY_ATTEMPT):
        raise RuntimeError("weekly attempt contract path drift")
    if contract["preserved_provenance"]["historical_attempt"] != str(HISTORICAL_WEEKLY_ATTEMPT):
        raise RuntimeError("historical attempt contract path drift")
    if contract["preserved_provenance"]["inaturalist_shard_reuse_permitted"] is not False:
        raise RuntimeError("historical iNaturalist reuse prohibition drift")
    if WEEKLY_ATTEMPT == HISTORICAL_WEEKLY_ATTEMPT:
        raise RuntimeError("fresh and historical attempts collide")
    return contract, inherited, counts


def load_taxonomy():
    rows = []
    with open(str(TAXONOMY), encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            rows.append(row)
    if len(rows) != 20:
        raise RuntimeError("core20 taxonomy row count drift")
    by_inat = {}
    for row in rows:
        key = int(row["inat_taxon_id"])
        if key in by_inat:
            raise RuntimeError("duplicate iNaturalist taxon ID")
        by_inat[key] = row
    return rows, by_inat


def expected_ranges(contract):
    archive = contract["inaturalist_archive"]
    total = int(archive["content_length"])
    shard = int(archive["transport"]["range_shard_bytes"])
    rows = []
    for index, start in enumerate(range(0, total, shard), 1):
        end = min(total - 1, start + shard - 1)
        rows.append({"index": index, "start": start, "end": end, "bytes": end - start + 1})
    return rows


def initialize_attempt(attempt, counts):
    if attempt.exists():
        if not attempt.is_dir():
            raise RuntimeError("weekly attempt is not a directory")
        required = [attempt / "archive/ranges", attempt / "archive/head_checks", attempt / "gbif"]
        if not all(path.is_dir() for path in required):
            raise RuntimeError("existing fresh attempt has incomplete structure")
        return False
    if attempt != WEEKLY_ATTEMPT or attempt.parent != t086.RAW_ROOT / "attempts":
        raise RuntimeError("weekly attempt path outside contract")
    attempt.mkdir(parents=True, exist_ok=False)
    (attempt / "archive/ranges").mkdir(parents=True, exist_ok=False)
    (attempt / "archive/head_checks").mkdir(parents=True, exist_ok=False)
    destination_gbif = attempt / "gbif"
    destination_gbif.mkdir(parents=True, exist_ok=False)
    expected = {int(row["dataset_species_id"]): int(row["gbif_noninat_global"]) for row in counts}
    copied = []
    reused_species = []
    species_ledger = []
    for source_root in sorted((CORRECTED_ATTEMPT / "gbif").glob("species_*")):
        species_id = int(source_root.name.split("_")[-1])
        sequence = live.existing_sequence(source_root, "gbif")
        if (sum(len(records) for _, records in sequence) != expected[species_id]
                or not live.existing_terminal(source_root, "gbif", expected[species_id])):
            raise RuntimeError("corrected attempt contains a non-complete GBIF species")
        destination_root = destination_gbif / source_root.name
        file_rows = live.copy_tree_exclusive(source_root, destination_root)
        for file_row in file_rows:
            source_path = source_root / file_row["path"]
            destination_path = destination_root / file_row["path"]
            source_sha = sha256_file(source_path)
            destination_sha = sha256_file(destination_path)
            if (source_path.stat().st_size != file_row["size"]
                    or destination_path.stat().st_size != file_row["size"]
                    or source_sha != file_row["sha256"]
                    or destination_sha != source_sha):
                raise RuntimeError("GBIF reuse full verification failure: {}".format(source_path))
            copied.append({
                "source_path": str(source_path),
                "destination_path": str(destination_path.relative_to(attempt)),
                "size": file_row["size"],
                "source_sha256": source_sha,
                "destination_sha256": destination_sha,
            })
        reused_species.append(species_id)
        species_ledger.append({
            "dataset_species_id": species_id,
            "expected_records": expected[species_id],
            "verified_records": sum(len(records) for _, records in sequence),
            "verified_pages": len(sequence),
            "files": len(file_rows),
        })
    write_json_exclusive(attempt / "reused_gbif_shards.json", {
        "schema_version": 2,
        "batch": "B024",
        "task": "T104",
        "status": "PASS_VERIFIED_UNCHANGED_GBIF_ONLY",
        "source_contract": str(live.CONTRACT_ROOT / "source_contract.json"),
        "source_attempt": str(CORRECTED_ATTEMPT),
        "source_gbif_root": str(CORRECTED_ATTEMPT / "gbif"),
        "source_contract_sha256": live.CONTRACT_SHA256,
        "direct_inaturalist_dataset_key_excluded_server_side": t086.GBIF_INAT_DATASET,
        "reused_species_ids": reused_species,
        "reused_species": len(reused_species),
        "species": species_ledger,
        "copied_files": len(copied),
        "copied_bytes": sum(row["size"] for row in copied),
        "files": copied,
        "network_requests": 0,
        "inaturalist_files_copied": 0,
        "overwrite_or_delete": False,
    })
    return True


def expected_archive_identity(contract):
    archive = contract["inaturalist_archive"]
    return {
        "status": 200,
        "content_length": int(archive["content_length"]),
        "last_modified": archive["last_modified"],
        "etag": archive["etag"],
        "accept_ranges": archive["accept_ranges"],
    }


def next_numbered_evidence(root, prefix):
    root.mkdir(parents=True, exist_ok=True)
    existing = []
    pattern = re.compile(r"^{}_(\d{{6}})\.json$".format(re.escape(prefix)))
    for path in root.glob("{}_*.json".format(prefix)):
        match = pattern.match(path.name)
        if match:
            existing.append(int(match.group(1)))
    return root / "{}_{:06d}.json".format(prefix, max(existing or [0]) + 1)


def head_archive(contract, attempt, purpose):
    archive = contract["inaturalist_archive"]
    policy = archive["transport"]["retry"]
    maximum_attempts = int(policy["maximum_attempts_per_required_head"])
    expected = expected_archive_identity(contract)
    for head_attempt in range(1, maximum_attempts + 1):
        evidence_path = next_numbered_evidence(attempt / "archive/head_checks", "head")
        request = Request(archive["resolved_url"], method="HEAD", headers={
            "User-Agent": "SpeciesMapping-location-prior/1.0",
            "Accept-Encoding": "identity",
            "Cache-Control": "no-transform",
        })
        observed = None
        resolved_url = None
        response_headers = {}
        try:
            with urlopen(request, timeout=120) as response:
                status = getattr(response, "status", response.getcode())
                headers = response.headers
                resolved_url = response.geturl()
            observed = {
                "status": status,
                "content_length": int(headers.get("Content-Length") or -1),
                "last_modified": headers.get("Last-Modified"),
                "etag": headers.get("ETag"),
                "accept_ranges": headers.get("Accept-Ranges"),
            }
            if resolved_url != archive["resolved_url"] or observed != expected:
                raise SourceIdentityDrift(
                    "pinned archive HEAD drift: url={} observed={} expected={}".format(
                        resolved_url, observed, expected
                    )
                )
            write_json_exclusive(evidence_path, {
                "schema_version": 3,
                "batch": "B024",
                "task": "T104",
                "status": "PASS",
                "retrieved_at": utc_now(),
                "purpose": purpose,
                "head_attempt": head_attempt,
                "maximum_head_attempts": maximum_attempts,
                "url": archive["resolved_url"],
                "resolved_url": resolved_url,
                "method": "HEAD",
                "observed": observed,
                "expected": expected,
                "exact_identity_fields_validated": [
                    "status", "content_length", "last_modified", "etag", "accept_ranges"
                ],
                "matches_contract": True,
            })
            return observed, evidence_path
        except Exception as error:
            status = error.code if isinstance(error, HTTPError) else None
            headers = error.headers if isinstance(error, HTTPError) else None
            if headers is not None:
                for key in (
                        "Retry-After", "X-Cache", "X-Amz-Cf-Id", "Server", "Date",
                        "Content-Length", "Last-Modified", "ETag", "Accept-Ranges"):
                    if headers.get(key) is not None:
                        response_headers[key] = headers.get(key)
            retryable = is_retryable_error(error, contract)
            will_retry = retryable and head_attempt < maximum_attempts
            delay = retry_delay(
                contract, "required_head:{}".format(purpose), head_attempt
            ) if will_retry else None
            write_json_exclusive(evidence_path, {
                "schema_version": 3,
                "batch": "B024",
                "task": "T104",
                "status": "FAILED",
                "retrieved_at": utc_now(),
                "purpose": purpose,
                "head_attempt": head_attempt,
                "maximum_head_attempts": maximum_attempts,
                "url": archive["resolved_url"],
                "resolved_url": resolved_url,
                "method": "HEAD",
                "http_status": status,
                "response_headers": response_headers,
                "observed": observed,
                "expected": expected,
                "matches_contract": False,
                "error_class": error.__class__.__name__,
                "error": str(error),
                "retryable": retryable,
                "retry_in_worker": will_retry,
                "retry_delay_seconds": delay,
            })
            if not will_retry:
                raise
            time.sleep(delay)
    raise RuntimeError("required archive HEAD retries exhausted")


def reconcile_orphaned_ranges(range_root):
    recovered = []
    for data_path in sorted(range_root.glob("range_*_attempt_*.bin")):
        match = RANGE_RE.match(data_path.name)
        if not match:
            raise RuntimeError("unexpected range data path: {}".format(data_path))
        meta_path = data_path.with_suffix(".json")
        if meta_path.exists():
            continue
        size = data_path.stat().st_size
        write_json_exclusive(meta_path, {
            "schema_version": 2,
            "batch": "B024",
            "task": "T104",
            "status": "FAILED_RECOVERED_ORPHAN",
            "reconciled_at": utc_now(),
            "range_index": int(match.group(1)),
            "attempt": int(match.group(2)),
            "response_bytes": size,
            "partial_sha256": sha256_file(data_path),
            "partial_path": str(data_path),
            "reason": "worker ended after create-only data creation and before metadata closure",
            "overwrite_or_delete": False,
        })
        recovered.append(meta_path)
    return recovered


def valid_existing_range(range_root, expected, contract):
    reconcile_orphaned_ranges(range_root)
    candidates = []
    for meta_path in sorted(range_root.glob("range_{:03d}_attempt_*.json".format(expected["index"]))):
        match = RANGE_RE.match(meta_path.name)
        if not match:
            continue
        data_path = meta_path.with_suffix(".bin")
        meta = read_json(meta_path)
        if meta.get("status") != "PASS":
            if (meta.get("range_index") != expected["index"]
                    or (meta.get("start") is not None and meta.get("start") != expected["start"])
                    or (meta.get("end") is not None and meta.get("end") != expected["end"])):
                raise RuntimeError("failed archive range provenance drift: {}".format(meta_path))
            if data_path.exists():
                if (data_path.stat().st_size != meta.get("response_bytes")
                        or sha256_file(data_path) != meta.get("partial_sha256")):
                    raise RuntimeError("failed archive range partial drift: {}".format(meta_path))
            elif meta.get("response_bytes") != 0:
                raise RuntimeError("failed archive range byte arithmetic drift: {}".format(meta_path))
            continue
        if not data_path.is_file():
            raise RuntimeError("range provenance without data: {}".format(meta_path))
        if (meta.get("range_index") != expected["index"]
                or meta.get("start") != expected["start"]
                or meta.get("end") != expected["end"]
                or meta.get("response_bytes") != expected["bytes"]
                or meta.get("etag") != contract["inaturalist_archive"]["etag"]
                or meta.get("last_modified") != contract["inaturalist_archive"]["last_modified"]
                or meta.get("content_length") != expected["bytes"]
                or data_path.stat().st_size != expected["bytes"]
                or sha256_file(data_path) != meta.get("sha256")):
            raise RuntimeError("existing archive range identity drift: {}".format(meta_path))
        candidates.append((data_path, meta_path, meta))
    if len(candidates) > 1:
        raise RuntimeError("multiple valid attempts for archive range {}".format(expected["index"]))
    return candidates[0] if candidates else None


def next_range_attempt(range_root, index):
    attempts = []
    for path in range_root.glob("range_{:03d}_attempt_*.*".format(index)):
        match = RANGE_RE.match(path.name)
        if match:
            attempts.append(int(match.group(2)))
    return max(attempts or [0]) + 1


def retry_delay(contract, range_index, retry):
    policy = contract["inaturalist_archive"]["transport"]["retry"]
    exponential = min(
        int(policy["maximum_seconds"]),
        int(policy["base_seconds"]) * (2 ** max(0, retry - 1)),
    )
    jitter_max = int(policy["maximum_jitter_seconds"])
    seed = "{}:{}:{}".format(contract["inaturalist_archive"]["etag"], range_index, retry)
    jitter = int(hashlib.sha256(seed.encode("utf-8")).hexdigest()[:8], 16) % (jitter_max + 1)
    return min(int(policy["maximum_seconds"]), exponential + jitter)


def is_retryable_error(error, contract):
    if isinstance(error, SourceIdentityDrift):
        return False
    if isinstance(error, HTTPError):
        return error.code in set(
            contract["inaturalist_archive"]["transport"]["retry"]["retryable_http_statuses"]
        )
    return isinstance(error, (URLError, TimeoutError, OSError, ResponseValidationError))


def download_range(contract, attempt, expected):
    range_root = attempt / "archive/ranges"
    head, head_path = head_archive(
        contract, attempt, "before_range_{:03d}_validation".format(expected["index"])
    )
    existing = valid_existing_range(range_root, expected, contract)
    if existing:
        return existing[0], existing[2], False
    archive = contract["inaturalist_archive"]
    retries = int(archive["transport"]["retry"]["maximum_attempts_per_shard_per_worker"])
    for retry in range(1, retries + 1):
        disk_gate(attempt.parent)
        number = next_range_attempt(range_root, expected["index"])
        stem = "range_{:03d}_attempt_{:03d}".format(expected["index"], number)
        data_path = range_root / (stem + ".bin")
        meta_path = range_root / (stem + ".json")
        request = Request(archive["resolved_url"], headers={
            "User-Agent": "SpeciesMapping-location-prior/1.0",
            "Accept-Encoding": "identity",
            "Range": "bytes={}-{}".format(expected["start"], expected["end"]),
            "If-Match": archive["etag"],
        })
        digest = hashlib.sha256()
        observed_bytes = 0
        status = None
        headers = None
        expected_content_range = "bytes {}-{}/{}".format(
            expected["start"], expected["end"], archive["content_length"]
        )
        try:
            if retry > 1:
                head, head_path = head_archive(
                    contract, attempt,
                    "before_range_{:03d}_retry_{:03d}".format(expected["index"], retry),
                )
            with urlopen(request, timeout=600) as response, open(str(data_path), "xb") as handle:
                status = getattr(response, "status", response.getcode())
                headers = response.headers
                content_range = headers.get("Content-Range")
                etag = headers.get("ETag")
                last_modified = headers.get("Last-Modified")
                content_length = int(headers.get("Content-Length") or -1)
                resolved_url = response.geturl()
                if resolved_url != archive["resolved_url"] or etag != archive["etag"] or last_modified != archive["last_modified"]:
                    raise SourceIdentityDrift("archive range source identity drift")
                if (status != 206 or content_range != expected_content_range
                        or content_length != expected["bytes"]):
                    raise ResponseValidationError(
                        "archive range header mismatch status={} content_range={} content_length={}".format(
                            status, content_range, content_length
                        )
                    )
                for chunk in iter(lambda: response.read(4 * 1024 * 1024), b""):
                    if observed_bytes + len(chunk) > expected["bytes"]:
                        raise ResponseValidationError("archive range body exceeds declared shard")
                    handle.write(chunk)
                    digest.update(chunk)
                    observed_bytes += len(chunk)
                handle.flush()
                os.fsync(handle.fileno())
            if observed_bytes != expected["bytes"]:
                raise ResponseValidationError("archive range byte count mismatch")
            meta = {
                "schema_version": 2,
                "batch": "B024",
                "task": "T104",
                "status": "PASS",
                "source": "inaturalist_weekly_archive",
                "url": archive["resolved_url"],
                "retrieved_at": utc_now(),
                "range_index": expected["index"],
                "attempt": number,
                "start": expected["start"],
                "end": expected["end"],
                "request_range": "bytes={}-{}".format(expected["start"], expected["end"]),
                "conditional_etag": archive["etag"],
                "http_status": 206,
                "content_range": expected_content_range,
                "content_length": expected["bytes"],
                "etag": archive["etag"],
                "last_modified": archive["last_modified"],
                "response_bytes": observed_bytes,
                "sha256": digest.hexdigest(),
                "relative_path": str(data_path.relative_to(attempt)),
                "head_check": str(head_path.relative_to(attempt)),
                "historical_inaturalist_bytes_reused": 0,
            }
            write_json_exclusive(meta_path, meta)
            return data_path, meta, True
        except (HTTPError, URLError, TimeoutError, OSError, RuntimeError) as error:
            if isinstance(error, HTTPError):
                status = error.code
                headers = error.headers
            response_headers = {}
            if headers is not None:
                for key in ("Retry-After", "X-Cache", "X-Amz-Cf-Id", "Server", "Date", "ETag"):
                    if headers.get(key) is not None:
                        response_headers[key] = headers.get(key)
            retryable = is_retryable_error(error, contract)
            will_retry = retryable and retry < retries
            delay = retry_delay(contract, expected["index"], retry) if will_retry else None
            write_json_exclusive(meta_path, {
                "schema_version": 2,
                "batch": "B024",
                "task": "T104",
                "status": "FAILED",
                "source": "inaturalist_weekly_archive",
                "url": archive["resolved_url"],
                "retrieved_at": utc_now(),
                "range_index": expected["index"],
                "attempt": number,
                "start": expected["start"],
                "end": expected["end"],
                "request_range": "bytes={}-{}".format(expected["start"], expected["end"]),
                "conditional_etag": archive["etag"],
                "http_status": status,
                "response_headers": response_headers,
                "response_bytes": observed_bytes,
                "partial_sha256": digest.hexdigest() if data_path.exists() else None,
                "partial_path": str(data_path.relative_to(attempt)) if data_path.exists() else None,
                "error_class": error.__class__.__name__,
                "error": str(error),
                "retryable": retryable,
                "retry_in_worker": will_retry,
                "retry_delay_seconds": delay,
                "head_check": str(head_path.relative_to(attempt)),
            })
            if not will_retry:
                raise
            time.sleep(delay)
    raise RuntimeError("archive range retries exhausted")


def download_archive(contract, attempt):
    head, head_path = head_archive(contract, attempt, "pre_download")
    files = []
    metadata = []
    new_ranges = 0
    for expected in expected_ranges(contract):
        path, meta, created = download_range(contract, attempt, expected)
        files.append(path)
        metadata.append(meta)
        new_ranges += int(created)
    digest = hashlib.sha256()
    total = 0
    for path in files:
        with open(str(path), "rb") as handle:
            for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
                digest.update(chunk)
                total += len(chunk)
    if total != contract["inaturalist_archive"]["content_length"]:
        raise RuntimeError("complete archive byte closure failure")
    post_head, post_head_path = head_archive(contract, attempt, "post_reconstruction")
    report_path = attempt / "archive/archive_range_manifest.json"
    report = {
        "schema_version": 2,
        "batch": "B024",
        "task": "T104",
        "status": "PASS",
        "source_contract_sha256": AMENDMENT_SHA256,
        "head_check": str(head_path.relative_to(attempt)),
        "head": head,
        "post_reconstruction_head_check": str(post_head_path.relative_to(attempt)),
        "post_reconstruction_head": post_head,
        "range_shards": len(files),
        "new_range_shards": new_ranges,
        "bytes": total,
        "full_archive_sha256": digest.hexdigest(),
        "ranges": metadata,
        "historical_august_13_inaturalist_shards_reused": 0,
        "historical_august_13_inaturalist_bytes_reused": 0,
        "overwrite_or_delete": False,
    }
    if report_path.exists():
        prior = read_json(report_path)
        if prior != report:
            # A later resume may have a different HEAD-check path/new-range count.
            if (prior.get("full_archive_sha256") != report["full_archive_sha256"]
                    or prior.get("bytes") != report["bytes"]
                    or prior.get("ranges") != report["ranges"]):
                raise RuntimeError("archive range manifest drift")
            report = prior
    else:
        write_json_exclusive(report_path, report)
    return files, report


class ConcatenatedRangeReader(io.RawIOBase):
    def __init__(self, paths):
        super(ConcatenatedRangeReader, self).__init__()
        self.paths = list(paths)
        self.sizes = [path.stat().st_size for path in self.paths]
        self.starts = []
        offset = 0
        for size in self.sizes:
            self.starts.append(offset)
            offset += size
        self.length = offset
        self.position = 0
        self.current_index = None
        self.current_handle = None

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=os.SEEK_SET):
        if whence == os.SEEK_SET:
            position = offset
        elif whence == os.SEEK_CUR:
            position = self.position + offset
        elif whence == os.SEEK_END:
            position = self.length + offset
        else:
            raise ValueError("invalid whence")
        if position < 0:
            raise ValueError("negative seek")
        self.position = min(position, self.length)
        return self.position

    def _handle_for(self, index):
        if self.current_index != index:
            if self.current_handle is not None:
                self.current_handle.close()
            self.current_handle = open(str(self.paths[index]), "rb")
            self.current_index = index
        return self.current_handle

    def readinto(self, buffer):
        if self.position >= self.length:
            return 0
        view = memoryview(buffer)
        remaining = len(view)
        written = 0
        while remaining and self.position < self.length:
            index = bisect.bisect_right(self.starts, self.position) - 1
            local = self.position - self.starts[index]
            available = self.sizes[index] - local
            count = min(remaining, available)
            handle = self._handle_for(index)
            handle.seek(local)
            data = handle.read(count)
            if not data:
                raise IOError("unexpected range shard EOF")
            view[written:written + len(data)] = data
            self.position += len(data)
            written += len(data)
            remaining -= len(data)
        return written

    def close(self):
        if self.current_handle is not None:
            self.current_handle.close()
            self.current_handle = None
        super(ConcatenatedRangeReader, self).close()


class DigestingReader(io.RawIOBase):
    """Hash and count every uncompressed byte consumed from a ZIP member."""

    def __init__(self, source):
        super(DigestingReader, self).__init__()
        self.source = source
        self.digest = hashlib.sha256()
        self.bytes_read = 0

    def readable(self):
        return True

    def readinto(self, buffer):
        data = self.source.read(len(buffer))
        if not data:
            return 0
        count = len(data)
        buffer[:count] = data
        self.digest.update(data)
        self.bytes_read += count
        return count

    def close(self):
        if not self.closed:
            self.source.close()
        super(DigestingReader, self).close()

    @property
    def sha256(self):
        return self.digest.hexdigest()


def member_identity(info, bytes_read, digest):
    if bytes_read != info.file_size:
        raise RuntimeError("ZIP member byte closure failure: {}".format(info.filename))
    return {
        "name": info.filename,
        "uncompressed_bytes": info.file_size,
        "compressed_bytes": info.compress_size,
        "crc32": "{:08x}".format(info.CRC),
        "compression_method": info.compress_type,
        "flag_bits": info.flag_bits,
        "streamed_bytes": bytes_read,
        "sha256": digest,
        "crc_validated_by_zipfile_full_stream": True,
    }


def hash_member_fully(archive, info):
    digest = hashlib.sha256()
    total = 0
    with archive.open(info, "r") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
            total += len(chunk)
    return member_identity(info, total, digest.hexdigest())


def read_small_member_fully(archive, info, maximum_bytes=1024 * 1024):
    if info.file_size > maximum_bytes:
        raise RuntimeError("unexpectedly large metadata member: {}".format(info.filename))
    with archive.open(info, "r") as handle:
        data = handle.read(maximum_bytes + 1)
    if len(data) > maximum_bytes:
        raise RuntimeError("metadata member exceeds bounded read: {}".format(info.filename))
    return data, member_identity(info, len(data), sha256_bytes(data))


def local_name(value):
    return value.rsplit("}", 1)[-1]


def validate_metadata_semantics(name, data):
    try:
        root = ET.fromstring(data)
    except ET.ParseError as error:
        raise RuntimeError("invalid {} XML: {}".format(name, error))
    texts = [value.strip() for value in root.itertext() if value and value.strip()]
    combined = " ".join(texts).lower()
    attributes = []
    for element in root.iter():
        for key, value in element.attrib.items():
            attributes.append((local_name(key), value))
    if name == "eml.xml":
        required_fragments = [
            "inaturalist research-grade observations", "research", "weekly",
            "cc0", "cc-by", "cc-by-nc",
        ]
        missing = [fragment for fragment in required_fragments if fragment not in combined]
        package_id = root.attrib.get("packageId") or root.attrib.get("packageid")
        publication_dates = [
            (element.text or "").strip() for element in root.iter()
            if local_name(element.tag) in ("pubDate", "dateStamp") and (element.text or "").strip()
        ]
        if missing or not package_id or not publication_dates:
            raise RuntimeError(
                "EML research/license/snapshot semantic closure failure: missing={} package={} dates={}".format(
                    missing, package_id, publication_dates
                )
            )
        return {
            "status": "PASS",
            "title": "iNaturalist Research-grade Observations",
            "quality_grade": "research",
            "maintenance_frequency": "weekly",
            "eligible_observation_licenses": ["CC0", "CC-BY", "CC-BY-NC"],
            "archive_license": "CC-BY-NC-4.0",
            "package_id": package_id,
            "publication_and_metadata_dates": publication_dates,
        }
    if name == "meta.xml":
        attribute_values = [value for _, value in attributes]
        required_suffixes = [
            "informationWithheld", "license", "decimalLatitude", "decimalLongitude",
            "taxonID", "scientificName", "occurrenceID",
        ]
        missing = [
            suffix for suffix in required_suffixes
            if not any(value.endswith(suffix) for value in attribute_values)
        ]
        locations = [
            (element.text or "").strip() for element in root.iter()
            if local_name(element.tag) == "location" and (element.text or "").strip()
        ]
        if missing or "observations.csv" not in locations:
            raise RuntimeError(
                "Darwin Core schema/privacy/license semantic closure failure: missing={} locations={}".format(
                    missing, locations
                )
            )
        return {
            "status": "PASS",
            "core_file": "observations.csv",
            "privacy_field": "dwc:informationWithheld",
            "license_field": "dcterms:license",
            "coordinate_fields": ["dwc:decimalLatitude", "dwc:decimalLongitude"],
            "taxonomy_fields": ["dwc:taxonID", "dwc:scientificName"],
            "identity_field": "dwc:occurrenceID",
        }
    raise RuntimeError("unexpected metadata member semantic request: {}".format(name))


def parse_taxon_id(value):
    match = TAXON_ID_RE.search((value or "").strip())
    return int(match.group(1)) if match else None


def choose_exclusion(row):
    if (row.get("informationWithheld") or "").strip():
        return "information_withheld"
    if normalized_license(row.get("license")) not in ALLOWED_LICENSES:
        return "license"
    if not finite_coordinate(row.get("decimalLatitude"), row.get("decimalLongitude")):
        return "coordinate"
    if not ((row.get("id") or "").strip() and (row.get("occurrenceID") or "").strip()):
        return "identity"
    return None


def next_extraction_run(root):
    existing = []
    for path in root.glob("run_*"):
        try:
            existing.append(int(path.name.split("_")[-1]))
        except ValueError:
            raise RuntimeError("unexpected extraction run path")
    return max(existing or [0]) + 1


def validate_existing_extraction(attempt, report):
    run_root = attempt / report["run_root"]
    if (not run_root.is_dir() or len(report["species"]) != 20
            or report.get("archive_member_names_in_order")
            != ["eml.xml", "meta.xml", "observations.csv", "media.csv", "dna_derived_data.csv"]
            or not report.get("all_members_fully_streamed_and_crc_validated")
            or not report.get("metadata_research_license_privacy_schema_closure")):
        raise RuntimeError("existing extraction root/report drift")
    for row in report["species"]:
        path = attempt / row["path"]
        if path.stat().st_size != row["size"] or sha256_file(path) != row["sha256"]:
            raise RuntimeError("existing extraction file drift")
    return report


def extract_core20(contract, attempt, range_paths, archive_report, taxonomy, by_inat):
    pointer_path = attempt / "inaturalist_archive/extraction_pointer.json"
    if pointer_path.exists():
        return validate_existing_extraction(
            attempt, read_json(pointer_path)
        )
    extraction_root = attempt / "inaturalist_archive/extractions"
    extraction_root.mkdir(parents=True, exist_ok=True)
    run_number = next_extraction_run(extraction_root)
    run_root = extraction_root / "run_{:03d}".format(run_number)
    run_root.mkdir(parents=True, exist_ok=False)
    reader = ConcatenatedRangeReader(range_paths)
    buffered = io.BufferedReader(reader, buffer_size=4 * 1024 * 1024)
    writers = {}
    handles = {}
    counts = {}
    for row in taxonomy:
        species_id = int(row["dataset_species_id"])
        path = run_root / "species_{:03d}.csv".format(species_id)
        handles[species_id] = open(str(path), "x", encoding="utf-8", newline="")
        counts[species_id] = {
            "dataset_species_id": species_id,
            "target_label": row["target_label"],
            "archive_core20_rows": 0,
            "eligible_rows": 0,
            "exclusions": {"information_withheld": 0, "license": 0, "coordinate": 0, "identity": 0},
            "path": str(path.relative_to(attempt)),
        }
    total_archive_rows = 0
    members = []
    metadata_semantics = {}
    try:
        with zipfile.ZipFile(buffered, "r") as archive:
            infos = archive.infolist()
            names = [info.filename for info in infos]
            required = contract["inaturalist_archive"]["expected_members_in_order"]
            if names != required:
                raise RuntimeError("archive member set/order drift: {}".format(names))
            if any(info.is_dir() or (info.flag_bits & 0x1) for info in infos):
                raise RuntimeError("archive contains a directory or encrypted member")
            for info in infos:
                if info.filename in ("eml.xml", "meta.xml"):
                    data, identity = read_small_member_fully(archive, info)
                    members.append(identity)
                    metadata_semantics[info.filename] = validate_metadata_semantics(
                        info.filename, data
                    )
                    continue
                if info.filename != "observations.csv":
                    members.append(hash_member_fully(archive, info))
                    continue
                with archive.open(info, "r") as raw:
                    digesting = DigestingReader(raw)
                    member_buffer = io.BufferedReader(digesting, buffer_size=4 * 1024 * 1024)
                    text = io.TextIOWrapper(member_buffer, encoding="utf-8", newline="")
                    csv_reader = csv.DictReader(text)
                    required_fields = {
                        "id", "occurrenceID", "informationWithheld", "decimalLatitude",
                        "decimalLongitude", "taxonID", "scientificName", "license",
                    }
                    if not required_fields.issubset(set(csv_reader.fieldnames or [])):
                        raise RuntimeError("archive observations schema drift")
                    for species_id in sorted(handles):
                        writer = csv.DictWriter(
                            handles[species_id], fieldnames=csv_reader.fieldnames,
                            extrasaction="raise", lineterminator="\n"
                        )
                        writer.writeheader()
                        writers[species_id] = writer
                    for row in csv_reader:
                        total_archive_rows += 1
                        inat_id = parse_taxon_id(row.get("taxonID"))
                        taxon = by_inat.get(inat_id)
                        if taxon is None:
                            continue
                        species_id = int(taxon["dataset_species_id"])
                        counter = counts[species_id]
                        counter["archive_core20_rows"] += 1
                        exclusion = choose_exclusion(row)
                        if exclusion:
                            counter["exclusions"][exclusion] += 1
                            continue
                        writers[species_id].writerow(row)
                        counter["eligible_rows"] += 1
                    text.detach()
                    member_buffer.close()
                    members.append(member_identity(info, digesting.bytes_read, digesting.sha256))
    finally:
        for handle in handles.values():
            handle.close()
        buffered.close()
    species = []
    for species_id in sorted(counts):
        row = counts[species_id]
        path = attempt / row["path"]
        row["size"] = path.stat().st_size
        row["sha256"] = sha256_file(path)
        if row["archive_core20_rows"] != row["eligible_rows"] + sum(row["exclusions"].values()):
            raise RuntimeError("archive extraction arithmetic failure")
        species.append(row)
    report = {
        "schema_version": 2,
        "batch": "B024",
        "task": "T104",
        "status": "PASS",
        "source": "inaturalist_weekly_archive",
        "source_contract_sha256": AMENDMENT_SHA256,
        "archive_full_sha256": archive_report["full_archive_sha256"],
        "archive_last_modified": contract["inaturalist_archive"]["last_modified"],
        "archive_etag": contract["inaturalist_archive"]["etag"],
        "run_root": str(run_root.relative_to(attempt)),
        "total_archive_rows_scanned": total_archive_rows,
        "core20_rows": sum(row["archive_core20_rows"] for row in species),
        "eligible_rows": sum(row["eligible_rows"] for row in species),
        "excluded_rows": sum(sum(row["exclusions"].values()) for row in species),
        "species": species,
        "archive_members": members,
        "metadata_semantics": metadata_semantics,
        "metadata_research_license_privacy_schema_closure": True,
        "archive_member_names_in_order": [row["name"] for row in members],
        "archive_members_streamed_bytes": sum(row["streamed_bytes"] for row in members),
        "archive_member_ledger_sha256": sha256_bytes(
            json.dumps(members, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ),
        "all_members_fully_streamed_and_crc_validated": True,
        "geographic_exclusion": None,
        "privacy_rule": "empty informationWithheld only",
        "overwrite_or_delete": False,
    }
    write_json_exclusive(pointer_path, report)
    return report


def acquire_gbif(attempt, inherited, counts, contact):
    client = live.Client(
        "SpeciesMapping-location-prior/1.0 research-contact={}".format(contact),
        1.1, 0.2,
    )
    summaries = []
    for row in counts:
        summary = live.acquire_gbif(client, attempt, row, inherited["snapshot_cutoff_utc"])
        summaries.append({
            "dataset_species_id": row["dataset_species_id"],
            "target_label": row["target_label"],
            "gbif": summary,
        })
    return summaries, client.new_requests


def worker_run_path(attempt, worker_attempt, suffix):
    return attempt / "worker_runs/run_{:03d}_{}.json".format(worker_attempt, suffix)


def start_worker_run(attempt, worker_attempt, code_commit):
    if worker_attempt not in (1, 2):
        raise RuntimeError("B024 permits only the first worker and one exact repair")
    start_path = worker_run_path(attempt, worker_attempt, "start")
    if start_path.exists():
        raise RuntimeError("worker attempt start collision: {}".format(start_path))
    if worker_attempt == 2:
        prior_start = worker_run_path(attempt, 1, "start")
        prior_failure = worker_run_path(attempt, 1, "failure")
        if not prior_start.is_file() or not prior_failure.is_file():
            raise RuntimeError("repair worker requires preserved first-worker failure evidence")
    write_json_exclusive(start_path, {
        "schema_version": 1,
        "batch": "B024",
        "task": "T104",
        "status": "STARTED",
        "worker_attempt": worker_attempt,
        "started_at": utc_now(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_job_name": os.environ.get("SLURM_JOB_NAME"),
        "code_commit": code_commit,
        "source_contract_sha256": AMENDMENT_SHA256,
        "attempt": str(attempt),
        "historical_inaturalist_reuse_permitted": False,
    })
    return start_path


def fail_worker_run(attempt, worker_attempt, error):
    failure_path = worker_run_path(attempt, worker_attempt, "failure")
    if not failure_path.exists():
        write_json_exclusive(failure_path, {
            "schema_version": 1,
            "batch": "B024",
            "task": "T104",
            "status": "SYSTEMIC_WORKER_FAILURE",
            "worker_attempt": worker_attempt,
            "failed_at": utc_now(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "error_class": error.__class__.__name__,
            "error": str(error),
            "exact_missing_shard_repair_permitted": worker_attempt == 1,
            "further_worker_permitted": worker_attempt < 2,
            "overwrite_or_delete": False,
        })
    return failure_path


def record_pipeline_complete(attempt, worker_attempt, summary):
    path = worker_run_path(attempt, worker_attempt, "pipeline_complete")
    write_json_exclusive(path, {
        "schema_version": 1,
        "batch": "B024",
        "task": "T104",
        "status": "PIPELINE_COMPLETE_PENDING_MANIFEST_PROMOTION",
        "worker_attempt": worker_attempt,
        "completed_at": utc_now(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "inaturalist_records": summary["inaturalist_records"],
        "gbif_noninat_records": summary["gbif_noninat_records"],
        "historical_inaturalist_shards_reused": 0,
    })
    return path


def file_record(path, root, known_hashes):
    relative = str(path.relative_to(root))
    return {
        "path": relative,
        "size": path.stat().st_size,
        "sha256": known_hashes.get(relative) or sha256_file(path),
    }


def build_final_metadata(
        attempt, contract, counts, archive_report, extraction, gbif, new_requests,
        code_commit, worker_attempt):
    if len(gbif) != 20 or len(extraction["species"]) != 20:
        raise RuntimeError("T104 source/species closure failure")
    summary = {
        "schema_version": 2,
        "batch": "B024",
        "task": "T104",
        "evaluation": "E144",
        "status": "PASS",
        "source_contract_sha256": AMENDMENT_SHA256,
        "acquisition_code_commit": code_commit,
        "inaturalist_transport": "official weekly Darwin Core archive",
        "inaturalist_archive_last_modified": contract["inaturalist_archive"]["last_modified"],
        "inaturalist_archive_etag": contract["inaturalist_archive"]["etag"],
        "inaturalist_archive_bytes": archive_report["bytes"],
        "inaturalist_archive_sha256": archive_report["full_archive_sha256"],
        "inaturalist_archive_members": extraction["archive_members"],
        "inaturalist_archive_member_ledger_sha256": extraction["archive_member_ledger_sha256"],
        "all_archive_members_fully_streamed_and_crc_validated": True,
        "inaturalist_metadata_semantics": extraction["metadata_semantics"],
        "research_license_privacy_schema_closure": True,
        "historical_august_13_inaturalist_shards_reused": 0,
        "historical_august_13_inaturalist_bytes_reused": 0,
        "inaturalist_core20_raw_rows": extraction["core20_rows"],
        "inaturalist_records": extraction["eligible_rows"],
        "inaturalist_excluded_privacy_license_coordinate_identity_rows": extraction["excluded_rows"],
        "gbif_noninat_records": sum(row["gbif"]["records"] for row in gbif),
        "gbif_pages": sum(row["gbif"]["pages"] for row in gbif),
        "gbif_new_http_requests": new_requests,
        "gbif_direct_inaturalist_dataset_key": t086.GBIF_INAT_DATASET,
        "gbif_direct_inaturalist_records": 0,
        "species": [
            {
                "dataset_species_id": row["dataset_species_id"],
                "target_label": row["target_label"],
                "inaturalist": next(
                    item for item in extraction["species"]
                    if item["dataset_species_id"] == row["dataset_species_id"]
                ),
                "gbif": row["gbif"],
            }
            for row in gbif
        ],
        "geographic_exclusion": None,
        "karnataka_rajasthan_target_neighborhoods_retained": True,
        "raw_occurrence_upload": False,
    }
    write_json_exclusive(attempt / "source_summary.json", summary)
    ledger_path = attempt / "source_ledger.jsonl"
    with open(str(ledger_path), "x", encoding="utf-8") as handle:
        for path in sorted((attempt / "archive/ranges").glob("*.json")):
            handle.write(json.dumps(read_json(path), sort_keys=True) + "\n")
        for path in sorted(attempt.glob("gbif/species_*/provenance/page_*.json")):
            handle.write(json.dumps(read_json(path), sort_keys=True) + "\n")
        for path in sorted(attempt.glob("gbif/species_*/terminal_count.json")):
            handle.write(json.dumps(read_json(path), sort_keys=True) + "\n")
    readme = """# B024 T104 immutable raw occurrence snapshot

The iNaturalist leg comes from the user-authorized, pinned August 20, 2026
weekly Darwin Core archive. Zero bytes or shards from the preserved August 13
attempt were reused. The separate GBIF leg excludes direct-iNaturalist dataset
key 50c9509d-22c7-4a22-a47d-8c48425ef4a7 server-side. Only core20 rows with
finite public coordinates, allowed record licenses, stable identities, and an
empty informationWithheld field are eligible.

No geographic exclusion was applied. Karnataka, Rajasthan, India, and target
neighborhood records remain eligible for T088 exact deduplication. Raw source
bytes are local-only and must never be uploaded.
"""
    with open(str(attempt / "README.md"), "x", encoding="utf-8") as handle:
        handle.write(readme)
    record_pipeline_complete(attempt, worker_attempt, summary)
    known_hashes = {}
    for row in archive_report["ranges"]:
        known_hashes[row["relative_path"]] = row["sha256"]
    files = []
    for path in sorted(path for path in attempt.rglob("*") if path.is_file()):
        if path.name == "manifest.json":
            continue
        files.append(file_record(path, attempt, known_hashes))
    manifest = {
        "schema_version": 2,
        "batch": "B024",
        "task": "T104",
        "evaluation": "E144",
        "status": "PASS",
        "files_excluding_manifest": len(files),
        "bytes_excluding_manifest": sum(row["size"] for row in files),
        "files": files,
        "source_summary_sha256": sha256_file(attempt / "source_summary.json"),
        "source_ledger_sha256": sha256_file(ledger_path),
        "archive_full_sha256": archive_report["full_archive_sha256"],
        "archive_member_ledger_sha256": extraction["archive_member_ledger_sha256"],
        "historical_august_13_inaturalist_shards_reused": 0,
        "historical_august_13_inaturalist_bytes_reused": 0,
        "raw_occurrence_upload": False,
        "overwrite_or_delete": False,
    }
    write_json_exclusive(attempt / "manifest.json", manifest)
    return summary, manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempt", type=Path, required=True)
    parser.add_argument("--final", type=Path, required=True)
    parser.add_argument("--contact", required=True)
    parser.add_argument("--code-commit", required=True)
    parser.add_argument("--phase", choices=("all",), default="all")
    parser.add_argument("--worker-attempt", type=int, choices=(1, 2), required=True)
    args = parser.parse_args()
    contract, inherited, counts = load_contract()
    taxonomy, by_inat = load_taxonomy()
    if args.attempt != WEEKLY_ATTEMPT or args.final != FINAL_RAW:
        raise RuntimeError("T104 exact path guard")
    if args.final.exists() or t086.RESULT_ROOT.exists():
        raise RuntimeError("T104 final/result collision")
    if not t086.RAW_ROOT.is_dir():
        raise RuntimeError("B024 data root absent despite preserved B023 attempts")
    initialize_attempt(args.attempt, counts)
    start_worker_run(args.attempt, args.worker_attempt, args.code_commit)
    try:
        disk_gate(args.attempt.parent)
        range_paths, archive_report = download_archive(contract, args.attempt)
        extraction = extract_core20(
            contract, args.attempt, range_paths, archive_report, taxonomy, by_inat
        )
        gbif, new_requests = acquire_gbif(args.attempt, inherited, counts, args.contact)
        summary, manifest = build_final_metadata(
            args.attempt, contract, counts, archive_report, extraction, gbif,
            new_requests, args.code_commit, args.worker_attempt,
        )
        if args.final.exists():
            raise RuntimeError("T104 final collision before promotion")
        os.rename(str(args.attempt), str(args.final))
    except Exception as error:
        fail_worker_run(args.attempt, args.worker_attempt, error)
        raise
    print(json.dumps({
        "status": "PASS",
        "phase": "all",
        "final": str(args.final),
        "inaturalist_records": summary["inaturalist_records"],
        "gbif_noninat_records": summary["gbif_noninat_records"],
        "files_excluding_manifest": manifest["files_excluding_manifest"],
        "bytes_excluding_manifest": manifest["bytes_excluding_manifest"],
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

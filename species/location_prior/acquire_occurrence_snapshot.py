#!/usr/bin/env python3
"""Acquire the immutable B023/T087 iNaturalist and non-mirror GBIF snapshot."""

import argparse
import hashlib
import importlib.util
import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("t086_contract", str(HERE / "prepare_source_contract.py"))
t086 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(t086)

REPO = HERE.parents[1]
CONTRACT_ROOT = REPO / "analysis_outputs/location_prior_external_20260818/t086_source_contract_obscuration_none"
CONTRACT_SHA256 = "d25f3c90fb8a6aa1316679e362e90edb132484d3d87bfdc75aea0bfbadfc9d06"
CONTRACT_MANIFEST_SHA256 = "46417b3a1ca983fc66e49e7ff1779ae908b2009ad78a866be40189ab5820b8fb"
DATA_ROOT = t086.RAW_ROOT
RESULT_ROOT = t086.RESULT_ROOT
FAILED_ATTEMPT = DATA_ROOT / "attempts/t087_raw_39652365"
CORRECTED_ATTEMPT = DATA_ROOT / "attempts/t087_raw_obscuration_none_39652365"
def utc_now():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with open(str(path), "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json(payload):
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def write_json_exclusive(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(str(path), "x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, ensure_ascii=False)
        handle.write("\n")


def write_bytes_exclusive(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(str(path), "xb") as handle:
        handle.write(data)


def copy_tree_exclusive(source, destination):
    if destination.exists():
        raise RuntimeError("reuse destination collision: {}".format(destination))
    destination.mkdir(parents=True, exist_ok=False)
    copied = []
    for path in sorted(source.rglob("*")):
        relative = path.relative_to(source)
        target = destination / relative
        if path.is_dir():
            target.mkdir(parents=True, exist_ok=False)
        elif path.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            with open(str(path), "rb") as read_handle, open(str(target), "xb") as write_handle:
                for chunk in iter(lambda: read_handle.read(1024 * 1024), b""):
                    write_handle.write(chunk)
            if target.stat().st_size != path.stat().st_size or sha256_file(target) != sha256_file(path):
                raise RuntimeError("reused GBIF shard copy mismatch: {}".format(path))
            copied.append({
                "path": str(relative), "size": path.stat().st_size, "sha256": sha256_file(path),
            })
        else:
            raise RuntimeError("non-regular GBIF reuse path: {}".format(path))
    return copied


def finite_coordinate(latitude, longitude):
    try:
        lat = float(latitude)
        lon = float(longitude)
    except (TypeError, ValueError):
        return False
    return math.isfinite(lat) and math.isfinite(lon) and -90 <= lat <= 90 and -180 <= lon <= 180


def validate_inaturalist_record(record):
    failures = []
    if not isinstance(record.get("id"), int) or record["id"] <= 0:
        failures.append("invalid id")
    if record.get("quality_grade") != "research":
        failures.append("quality_grade")
    if record.get("license_code") not in t086.INAT_LICENSES:
        failures.append("license")
    if record.get("obscured") is not False:
        failures.append("obscured")
    if record.get("private_geojson") is not None:
        failures.append("private_geojson")
    if record.get("geoprivacy") not in (None, "open"):
        failures.append("geoprivacy")
    geojson = record.get("geojson") or {}
    coordinates = geojson.get("coordinates") or []
    if geojson.get("type") != "Point" or len(coordinates) != 2:
        failures.append("geojson")
    elif not finite_coordinate(coordinates[1], coordinates[0]):
        failures.append("coordinate")
    if not record.get("taxon") or not record.get("uuid") or not record.get("uri"):
        failures.append("identity")
    if failures:
        raise RuntimeError("iNaturalist privacy/license/schema failure {}: {}".format(record.get("id"), failures))


def validate_gbif_record(record):
    failures = []
    if not isinstance(record.get("key"), int) or record["key"] <= 0:
        failures.append("invalid key")
    if record.get("datasetKey") == t086.GBIF_INAT_DATASET:
        failures.append("direct iNaturalist mirror")
    if record.get("occurrenceStatus") != "PRESENT":
        failures.append("occurrenceStatus")
    if record.get("license") not in t086.GBIF_LICENSES:
        failures.append("license")
    if not finite_coordinate(record.get("decimalLatitude"), record.get("decimalLongitude")):
        failures.append("coordinate")
    if not record.get("datasetKey"):
        failures.append("dataset identity")
    if failures:
        raise RuntimeError("GBIF privacy/license/schema failure {}: {}".format(record.get("key"), failures))


class Client(object):
    def __init__(self, user_agent, inat_delay, gbif_delay):
        self.user_agent = user_agent
        self.inat_delay = inat_delay
        self.gbif_delay = gbif_delay
        self.new_requests = 0

    def fetch(self, url, source, body=None, retries=10):
        encoded = None if body is None else canonical_json(body)
        method = "GET" if body is None else "POST"
        for attempt in range(1, retries + 1):
            request = Request(url, data=encoded, headers={
                "User-Agent": self.user_agent,
                "Accept": "application/json",
                "Content-Type": "application/json",
            })
            try:
                with urlopen(request, timeout=120) as response:
                    raw = response.read()
                    status = getattr(response, "status", response.getcode())
                    headers = response.headers
                if status not in (200, 201):
                    raise RuntimeError("unexpected success status {}".format(status))
                payload = json.loads(raw.decode("utf-8"))
                self.new_requests += 1
                time.sleep(self.inat_delay if source == "inaturalist" else self.gbif_delay)
                return payload, raw, {
                    "method": method,
                    "url": url,
                    "request_body": body,
                    "retrieved_at": utc_now(),
                    "http_status": status,
                    "response_bytes": len(raw),
                    "response_sha256": sha256_bytes(raw),
                    "content_type": headers.get("Content-Type"),
                    "etag": headers.get("ETag"),
                    "last_modified": headers.get("Last-Modified"),
                    "attempt": attempt,
                }
            except HTTPError as error:
                if error.code == 429 or 500 <= error.code < 600:
                    delay = int(error.headers.get("Retry-After") or min(90, 5 * attempt))
                    time.sleep(delay)
                    continue
                raise
            except Exception:
                if attempt == retries:
                    raise
                time.sleep(min(90, 5 * attempt))
        raise RuntimeError("API retries exhausted: {}".format(url))


def load_contract():
    contract_path = CONTRACT_ROOT / "source_contract.json"
    manifest_path = CONTRACT_ROOT / "manifest.json"
    if sha256_file(contract_path) != CONTRACT_SHA256:
        raise RuntimeError("T086 source contract hash drift")
    if sha256_file(manifest_path) != CONTRACT_MANIFEST_SHA256:
        raise RuntimeError("T086 manifest hash drift")
    with open(str(contract_path), encoding="utf-8") as handle:
        contract = json.load(handle)
    with open(str(CONTRACT_ROOT / "dry_run_counts.json"), encoding="utf-8") as handle:
        counts = json.load(handle)["rows"]
    if (len(counts) != 20 or contract["snapshot_cutoff_utc"] != "2026-08-18T20:00:05Z"
            or contract["inaturalist"]["fixed_parameters"].get("obscuration") != "none"):
        raise RuntimeError("T086 contract closure drift")
    return contract, counts


def reuse_complete_gbif_shards(source_attempt, destination_attempt, counts):
    if source_attempt != FAILED_ATTEMPT or destination_attempt != CORRECTED_ATTEMPT:
        raise RuntimeError("GBIF reuse path mismatch")
    source = source_attempt / "gbif"
    if not source.is_dir() or (destination_attempt / "gbif").exists():
        raise RuntimeError("GBIF reuse source/destination guard")
    expected = {int(row["dataset_species_id"]): int(row["gbif_noninat_global"]) for row in counts}
    reused_species = []
    reused_pages = 0
    for root in sorted(source.glob("species_*")):
        species_id = int(root.name.split("_")[-1])
        sequence = existing_sequence(root, "gbif")
        if not sequence:
            raise RuntimeError("empty GBIF species reuse directory")
        records = sum(len(rows) for _, rows in sequence)
        if records != expected[species_id] or not existing_terminal(root, "gbif", expected[species_id]):
            raise RuntimeError("only complete GBIF species shards may be reused")
        reused_species.append(species_id)
        reused_pages += len(sequence)
    copied = copy_tree_exclusive(source, destination_attempt / "gbif")
    manifest = {
        "schema_version": 1, "batch": "B023", "task": "T087", "status": "REUSED_VALID_SHARDS",
        "source_attempt": str(source_attempt), "source_contract_change_affects_gbif": False,
        "reused_species_ids": reused_species, "reused_species": len(reused_species),
        "reused_data_pages": reused_pages, "copied_files": len(copied),
        "copied_bytes": sum(row["size"] for row in copied), "files": copied,
        "network_requests": 0, "overwrite_or_delete": False,
    }
    write_json_exclusive(destination_attempt / "reused_gbif_shards.json", manifest)
    return manifest


def species_root(attempt, source, species_id):
    return attempt / source / "species_{:03d}".format(species_id)


def verify_existing_page(raw_path, meta_path, source):
    if not raw_path.exists() or not meta_path.exists():
        raise RuntimeError("partial existing page pair: {} {}".format(raw_path, meta_path))
    raw = raw_path.read_bytes()
    meta = json.load(open(str(meta_path), encoding="utf-8"))
    if sha256_bytes(raw) != meta["response_sha256"] or len(raw) != meta["response_bytes"]:
        raise RuntimeError("existing page hash/size drift: {}".format(raw_path))
    payload = json.loads(raw.decode("utf-8"))
    records = payload.get("results") or []
    validator = validate_inaturalist_record if source == "inaturalist" else validate_gbif_record
    for record in records:
        validator(record)
    return meta, records


def existing_sequence(root, source):
    pages = root / "pages"
    provenance = root / "provenance"
    if not pages.exists() and not provenance.exists():
        pages.mkdir(parents=True, exist_ok=False)
        provenance.mkdir(parents=True, exist_ok=False)
        return []
    if not pages.is_dir() or not provenance.is_dir():
        raise RuntimeError("partial source directory")
    raw_files = sorted(pages.glob("page_*.json"))
    meta_files = sorted(provenance.glob("page_*.json"))
    if [p.name for p in raw_files] != [p.name for p in meta_files]:
        raise RuntimeError("raw/provenance page set mismatch")
    rows = []
    for index, (raw_path, meta_path) in enumerate(zip(raw_files, meta_files), 1):
        expected_name = "page_{:06d}.json".format(index)
        if raw_path.name != expected_name:
            raise RuntimeError("noncontiguous existing page sequence")
        meta, records = verify_existing_page(raw_path, meta_path, source)
        rows.append((meta, records))
    return rows


def existing_terminal(root, source, expected):
    raw_path = root / "terminal_count.response.json"
    meta_path = root / "terminal_count.json"
    if not raw_path.exists() and not meta_path.exists():
        return False
    if not raw_path.exists() or not meta_path.exists():
        raise RuntimeError("partial existing terminal-count pair")
    raw = raw_path.read_bytes()
    meta = json.load(open(str(meta_path), encoding="utf-8"))
    if sha256_bytes(raw) != meta["response_sha256"] or len(raw) != meta["response_bytes"]:
        raise RuntimeError("existing terminal-count hash/size drift")
    payload = json.loads(raw.decode("utf-8"))
    count_field = "total_results" if source == "inaturalist" else "count"
    if int(payload.get(count_field, -1)) != expected or payload.get("results"):
        raise RuntimeError("existing terminal-count semantic drift")
    return True


def inaturalist_params(row, cutoff, last_id=None, per_page=t086.INAT_PAGE_SIZE):
    params = {
        "taxon_id": row["inat_taxon_id"],
        "quality_grade": "research",
        "geo": "true",
        "geoprivacy": "open",
        "obscuration": "none",
        "license": ",".join(t086.INAT_LICENSES),
        "created_d2": cutoff,
        "order_by": "id",
        "order": "asc",
        "per_page": per_page,
    }
    if last_id is not None:
        params["id_above"] = last_id
    return params


def acquire_inaturalist(client, attempt, row, cutoff):
    root = species_root(attempt, "inaturalist", row["dataset_species_id"])
    existing = existing_sequence(root, "inaturalist")
    expected = int(row["inat_global"])
    collected = sum(len(records) for _, records in existing)
    ids = []
    for _, records in existing:
        ids.extend(record["id"] for record in records)
    if ids != sorted(ids) or len(ids) != len(set(ids)):
        raise RuntimeError("existing iNaturalist ID order/uniqueness failure")
    id_set = set(ids)
    last_id = ids[-1] if ids else None
    page_index = len(existing) + 1
    while collected < expected:
        params = inaturalist_params(row, cutoff, last_id=last_id)
        url = "https://api.inaturalist.org/v1/observations?" + urlencode(params)
        payload, raw, meta = client.fetch(url, "inaturalist")
        records = payload.get("results") or []
        if not records:
            raise RuntimeError("iNaturalist early empty page")
        page_ids = [record.get("id") for record in records]
        if page_ids != sorted(page_ids) or len(page_ids) != len(set(page_ids)):
            raise RuntimeError("iNaturalist page ID order/uniqueness failure")
        if last_id is not None and page_ids[0] <= last_id:
            raise RuntimeError("iNaturalist cursor regression")
        if any(record_id in id_set for record_id in page_ids):
            raise RuntimeError("iNaturalist cross-page duplicate")
        for record in records:
            validate_inaturalist_record(record)
        if page_index == 1 and int(payload.get("total_results", -1)) != expected:
            raise RuntimeError("iNaturalist count drift before acquisition")
        if collected + len(records) > expected:
            raise RuntimeError("iNaturalist returned more rows than frozen count")
        name = "page_{:06d}.json".format(page_index)
        raw_path = root / "pages" / name
        meta_path = root / "provenance" / name
        write_bytes_exclusive(raw_path, raw)
        meta.update({
            "source": "inaturalist",
            "dataset_species_id": row["dataset_species_id"],
            "target_label": row["target_label"],
            "page_index": page_index,
            "records": len(records),
            "first_id": page_ids[0],
            "last_id": page_ids[-1],
            "expected_species_records": expected,
            "raw_relative_path": str(raw_path.relative_to(attempt)),
        })
        write_json_exclusive(meta_path, meta)
        ids.extend(page_ids)
        id_set.update(page_ids)
        collected += len(records)
        last_id = page_ids[-1]
        page_index += 1
    if existing_terminal(root, "inaturalist", expected):
        return {"records": collected, "pages": page_index - 1, "first_id": ids[0] if ids else None, "last_id": ids[-1] if ids else None}
    terminal_params = inaturalist_params(row, cutoff, per_page=0)
    terminal_url = "https://api.inaturalist.org/v1/observations?" + urlencode(terminal_params)
    terminal, raw, meta = client.fetch(terminal_url, "inaturalist")
    if int(terminal.get("total_results", -1)) != expected or terminal.get("results"):
        raise RuntimeError("iNaturalist terminal count drift")
    raw_path = root / "terminal_count.response.json"
    meta_path = root / "terminal_count.json"
    write_bytes_exclusive(raw_path, raw)
    meta.update({
        "source": "inaturalist",
        "dataset_species_id": row["dataset_species_id"],
        "target_label": row["target_label"],
        "terminal_count": expected,
        "raw_relative_path": str(raw_path.relative_to(attempt)),
    })
    write_json_exclusive(meta_path, meta)
    return {"records": collected, "pages": page_index - 1, "first_id": ids[0] if ids else None, "last_id": ids[-1] if ids else None}


def acquire_gbif(client, attempt, row, cutoff):
    root = species_root(attempt, "gbif", row["dataset_species_id"])
    existing = existing_sequence(root, "gbif")
    expected = int(row["gbif_noninat_global"])
    collected = sum(len(records) for _, records in existing)
    keys = []
    for _, records in existing:
        keys.extend(record["key"] for record in records)
    key_set = set(keys)
    if len(keys) != len(key_set):
        raise RuntimeError("existing GBIF key uniqueness failure")
    page_index = len(existing) + 1
    while collected < expected:
        limit = min(t086.GBIF_PAGE_SIZE, expected - collected)
        body = t086.gbif_predicate(row, ("global", None, None), cutoff[:10])
        body["limit"] = limit
        body["offset"] = collected
        url = "https://api.gbif.org/v1/occurrence/search/predicate"
        payload, raw, meta = client.fetch(url, "gbif", body=body)
        if int(payload.get("count", -1)) != expected:
            raise RuntimeError("GBIF count drift during acquisition")
        records = payload.get("results") or []
        if len(records) != limit:
            raise RuntimeError("GBIF short/long page")
        page_keys = [record.get("key") for record in records]
        if len(page_keys) != len(set(page_keys)) or any(key in key_set for key in page_keys):
            raise RuntimeError("GBIF duplicate key across pages")
        for record in records:
            validate_gbif_record(record)
        name = "page_{:06d}.json".format(page_index)
        raw_path = root / "pages" / name
        meta_path = root / "provenance" / name
        write_bytes_exclusive(raw_path, raw)
        meta.update({
            "source": "gbif",
            "dataset_species_id": row["dataset_species_id"],
            "target_label": row["target_label"],
            "page_index": page_index,
            "offset": collected,
            "limit": limit,
            "records": len(records),
            "first_key": page_keys[0],
            "last_key": page_keys[-1],
            "expected_species_records": expected,
            "raw_relative_path": str(raw_path.relative_to(attempt)),
        })
        write_json_exclusive(meta_path, meta)
        keys.extend(page_keys)
        key_set.update(page_keys)
        collected += len(records)
        page_index += 1
    if existing_terminal(root, "gbif", expected):
        return {"records": collected, "pages": page_index - 1, "first_key": keys[0] if keys else None, "last_key": keys[-1] if keys else None}
    body = t086.gbif_predicate(row, ("global", None, None), cutoff[:10])
    body["limit"] = 0
    body["offset"] = 0
    terminal, raw, meta = client.fetch(
        "https://api.gbif.org/v1/occurrence/search/predicate", "gbif", body=body
    )
    if int(terminal.get("count", -1)) != expected or terminal.get("results"):
        raise RuntimeError("GBIF terminal count drift")
    raw_path = root / "terminal_count.response.json"
    meta_path = root / "terminal_count.json"
    write_bytes_exclusive(raw_path, raw)
    meta.update({
        "source": "gbif",
        "dataset_species_id": row["dataset_species_id"],
        "target_label": row["target_label"],
        "terminal_count": expected,
        "raw_relative_path": str(raw_path.relative_to(attempt)),
    })
    write_json_exclusive(meta_path, meta)
    return {"records": collected, "pages": page_index - 1, "first_key": keys[0] if keys else None, "last_key": keys[-1] if keys else None}


def build_final_metadata(attempt, contract, counts, summaries, client, code_commit):
    provenance_rows = []
    for path in sorted(attempt.glob("*/species_*/provenance/page_*.json")):
        provenance_rows.append(json.load(open(str(path), encoding="utf-8")))
    terminal_rows = []
    for path in sorted(attempt.glob("*/species_*/terminal_count.json")):
        terminal_rows.append(json.load(open(str(path), encoding="utf-8")))
    ledger_path = attempt / "page_ledger.jsonl"
    with open(str(ledger_path), "x", encoding="utf-8") as handle:
        for row in provenance_rows + terminal_rows:
            handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
    summary = {
        "schema_version": 1,
        "batch": "B023",
        "task": "T087",
        "evaluation": "E126",
        "status": "PASS",
        "snapshot_cutoff_utc": contract["snapshot_cutoff_utc"],
        "source_contract_sha256": CONTRACT_SHA256,
        "source_contract_manifest_sha256": CONTRACT_MANIFEST_SHA256,
        "acquisition_code_commit": code_commit,
        "species": summaries,
        "taxa": len(counts),
        "inaturalist_records": sum(row["inaturalist"]["records"] for row in summaries),
        "gbif_noninat_records": sum(row["gbif"]["records"] for row in summaries),
        "total_records": sum(row["inaturalist"]["records"] + row["gbif"]["records"] for row in summaries),
        "inaturalist_pages": sum(row["inaturalist"]["pages"] for row in summaries),
        "gbif_pages": sum(row["gbif"]["pages"] for row in summaries),
        "terminal_count_requests": len(terminal_rows),
        "new_http_requests": client.new_requests,
        "geographic_exclusion": None,
        "karnataka_rajasthan_target_neighborhoods_retained": True,
        "raw_occurrence_upload": False,
    }
    write_json_exclusive(attempt / "source_summary.json", summary)
    readme = """# B023 T087 immutable occurrence snapshot

This local create-only snapshot contains current iNaturalist research-grade,
open-coordinate, explicitly licensed observations and GBIF public-coordinate
PRESENT occurrences after server-side exclusion of GBIF's direct iNaturalist
dataset. Raw response bytes and page-level request/hash provenance are retained.

No geographic exclusion was applied. Karnataka, Rajasthan, and target
neighborhood observations remain eligible for exact-dedup curation. Raw
occurrence bytes are local-only and must never be uploaded to the result GCS
prefix.
"""
    with open(str(attempt / "README.md"), "x", encoding="utf-8") as handle:
        handle.write(readme)
    files = []
    for path in sorted(p for p in attempt.rglob("*") if p.is_file()):
        files.append({
            "path": str(path.relative_to(attempt)),
            "size": path.stat().st_size,
            "sha256": sha256_file(path),
        })
    manifest = {
        "schema_version": 1,
        "batch": "B023",
        "task": "T087",
        "evaluation": "E126",
        "status": "PASS",
        "files_excluding_manifest": len(files),
        "bytes_excluding_manifest": sum(row["size"] for row in files),
        "files": files,
        "source_summary_sha256": sha256_file(attempt / "source_summary.json"),
        "page_ledger_sha256": sha256_file(ledger_path),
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
    parser.add_argument("--inat-delay", type=float, default=1.1)
    parser.add_argument("--gbif-delay", type=float, default=0.2)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--privacy-corrected-new-attempt", action="store_true")
    parser.add_argument("--reuse-gbif-from", type=Path)
    args = parser.parse_args()
    contract, counts = load_contract()
    if RESULT_ROOT.exists():
        raise RuntimeError("B023 result root collision before T087")
    if args.final != DATA_ROOT / "raw_snapshot" or args.attempt.parent != DATA_ROOT / "attempts":
        raise RuntimeError("T087 path outside exact approved root")
    if args.final.exists():
        raise RuntimeError("T087 final collision")
    if args.resume:
        if not args.attempt.is_dir():
            raise RuntimeError("resume attempt absent")
        if args.privacy_corrected_new_attempt or args.reuse_gbif_from is not None:
            raise RuntimeError("resume cannot repeat the GBIF reuse setup")
    elif args.privacy_corrected_new_attempt:
        if args.attempt != CORRECTED_ATTEMPT or args.reuse_gbif_from != FAILED_ATTEMPT:
            raise RuntimeError("privacy-corrected attempt/reuse path mismatch")
        if not DATA_ROOT.is_dir() or args.attempt.exists():
            raise RuntimeError("privacy-corrected create-only root/attempt collision")
        args.attempt.mkdir(parents=True, exist_ok=False)
        reuse_complete_gbif_shards(args.reuse_gbif_from, args.attempt, counts)
    else:
        if args.reuse_gbif_from is not None:
            raise RuntimeError("GBIF reuse requires privacy-corrected new attempt")
        if DATA_ROOT.exists() or args.attempt.exists():
            raise RuntimeError("T087 create-only root/attempt collision")
        args.attempt.mkdir(parents=True, exist_ok=False)
    client = Client(
        "SpeciesMapping-location-prior/1.0 research-contact={}".format(args.contact),
        args.inat_delay,
        args.gbif_delay,
    )
    summaries = []
    for row in counts:
        inat = acquire_inaturalist(client, args.attempt, row, contract["snapshot_cutoff_utc"])
        gbif = acquire_gbif(client, args.attempt, row, contract["snapshot_cutoff_utc"])
        summaries.append({
            "dataset_species_id": row["dataset_species_id"],
            "target_label": row["target_label"],
            "inaturalist": inat,
            "gbif": gbif,
        })
    summary, manifest = build_final_metadata(
        args.attempt, contract, counts, summaries, client, args.code_commit
    )
    if args.final.exists():
        raise RuntimeError("T087 final collision before promotion")
    os.rename(str(args.attempt), str(args.final))
    print(json.dumps({
        "status": "PASS",
        "final": str(args.final),
        "total_records": summary["total_records"],
        "data_pages": summary["inaturalist_pages"] + summary["gbif_pages"],
        "new_http_requests": summary["new_http_requests"],
        "files_excluding_manifest": manifest["files_excluding_manifest"],
        "bytes_excluding_manifest": manifest["bytes_excluding_manifest"],
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

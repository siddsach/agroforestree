#!/usr/bin/env python3
"""Build deterministic T088 curation from B026/E146 core19 raw admission.

The raw T106 snapshot is read-only.  This program normalizes only the fields
needed for training/provenance, applies the frozen exclusion and exact-dedup
precedence, assigns spherical sinusoidal equal-area cells, and writes a
create-only output directory.  It deliberately has no geographic exclusion.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from urllib.parse import urlsplit


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CONTRACT_ROOT = REPO / "analysis_outputs/location_prior_external_20260818/t086_source_contract_obscuration_none"
INAT_CONTRACT_PATH = REPO / "analysis_outputs/location_prior_external_20260818/t103_source_contract_weekly_archive_20260820.json"
CORE19_LABEL_SHA256 = "9c532a8c693d1cf091fc3eecc1252313e9bdd5f94f374ee1b538498f7fecd8a8"
RAW_MANIFEST_SHA256 = "83318fbb5f5c3e1901a6ed09d44f48ac7bb1e6e14fbdbc99c97e31516ef2d660"
INAT_CONTRACT_SHA256 = "9d9beda224d850d2d73783fdaa486040a37a7cb92b46faf7fe576f4c7459ef71"
INAT_POINTER_SHA256 = "e3020eeeacd11bcf3e585cfa369b04af6a5d993cb5882a5112b34f8816cde721"
ARCHIVE_BYTES = 28145674704
ARCHIVE_SNAPSHOT_DATE = "2026-08-20"
ARCHIVE_LAST_MODIFIED = "Thu, 20 Aug 2026 04:16:01 GMT"
DATA_ROOT = Path("/scratch/groups/dlobell/siddsach/data/speciesmapping_location_prior_20260818")
RAW_ROOT = DATA_ROOT / "raw_snapshot"
CURATED_ROOT = DATA_ROOT / "curated_snapshot"
CURATED_ATTEMPT = DATA_ROOT / "attempts/t088_curated_core19_40181464"
CURATED_REPLAY = DATA_ROOT / "attempts/t088_curated_core19_replay_40181464"
TARGET_PARENT = Path("/scratch/groups/dlobell/siddsach/data/merged_karnataka_rajasthan_v3")
TARGET_TEMPLATE = "species_classification_vectors_5full_spatial1km_block_loop_20260710_seed{}"
TARGET_HASHES = {
    42: {
        "train": "e966e89955b6f1433a5d122d364defcf888406dc4d523445b200e6add8a52e66",
        "val": "978a14606a5c3c86fe9ac6af99c5632b9b05a19701303aa9014fb6315f6d065f",
        "test": "098c513cf0ffcdaefa08b0751b3a37b1588567ead8de7c330dedc4ab2094a12b",
    },
    43: {
        "train": "ded8505713d49add2bdbe0e23a015ade8d293e9f793a1dd56aa3e1cfc0679b4a",
        "val": "108b1d23166be1c7e5996c3cae098ebd2a32d35dd42ba2ba9515ed05a7cc00c9",
        "test": "4577ab6894b55e49241554d64fbb12a4c3abe743906621ba80c2161c0f0af7c4",
    },
    44: {
        "train": "db864ecbed43b6145694f1d59d5abb2faf433e8fad33a115926e2f02a01e6d80",
        "val": "aa153664b68089ad2901e994a0d2f290690d90d014d7b85345185c77ba26acda",
        "test": "7f33b2eb2e382ff6643ea155005442804e00929f3ba36891b41c5cf7a1134eb3",
    },
}
GBIF_INAT_DATASET = "50c9509d-22c7-4a22-a47d-8c48425ef4a7"
INAT_LICENSES = {"cc0", "cc-by", "cc-by-nc"}
GBIF_LICENSES = {
    "http://creativecommons.org/publicdomain/zero/1.0/legalcode",
    "http://creativecommons.org/licenses/by/4.0/legalcode",
    "http://creativecommons.org/licenses/by-nc/4.0/legalcode",
    "https://creativecommons.org/publicdomain/zero/1.0/legalcode",
    "https://creativecommons.org/licenses/by/4.0/legalcode",
    "https://creativecommons.org/licenses/by-nc/4.0/legalcode",
}
EARTH_RADIUS_M = 6371007.180918475
CURATED_FIELDS = [
    "occurrence_uid", "source", "source_id", "dataset_key", "dataset_species_id",
    "target_label", "latitude", "longitude", "event_instant_utc", "event_date",
    "recorder", "license", "basis_of_record", "coordinate_uncertainty_m",
    "cell_1km", "cell_10km", "is_india", "is_karnataka", "is_rajasthan",
    "shares_target_1km_cell", "shares_target_10km_cell", "raw_page", "raw_row_index",
    "raw_response_sha256", "stable_identifiers", "source_issues",
]
EXCLUSION_FIELDS = [
    "occurrence_uid", "source", "source_id", "dataset_species_id", "target_label",
    "reason", "winner_uid", "dedup_key", "latitude", "longitude", "raw_page",
    "raw_row_index", "raw_response_sha256",
]


def sha256_file(path):
    digest = hashlib.sha256()
    with open(str(path), "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def core19_label_digest(rows):
    payload = "".join("{:03d}|{}\n".format(int(row["dataset_species_id"]), row["target_label"])
                      for row in sorted(rows, key=lambda item: int(item["dataset_species_id"])))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def write_json_exclusive(path, payload):
    with open(str(path), "x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, ensure_ascii=False)
        handle.write("\n")


def canonical_decimal(value):
    number = Decimal(str(value).strip())
    if not number.is_finite():
        raise ValueError("non-finite coordinate")
    text = format(number.normalize(), "f")
    return "0" if text in ("-0", "+0") else text


def finite_coordinate(latitude, longitude):
    try:
        lat = float(latitude)
        lon = float(longitude)
    except (TypeError, ValueError):
        return False
    return math.isfinite(lat) and math.isfinite(lon) and -90 <= lat <= 90 and -180 <= lon <= 180


def equal_area_cell(latitude, longitude, size_m):
    """Stable square cell in a spherical sinusoidal equal-area projection."""
    lat = math.radians(float(latitude))
    lon = math.radians(float(longitude))
    x = EARTH_RADIUS_M * lon * math.cos(lat)
    y = EARTH_RADIUS_M * lat
    ix = int(math.floor(x / size_m))
    iy = int(math.floor(y / size_m))
    return "sinusoidal_{}m_{}_{}".format(int(size_m), ix, iy)


def normalize_text(value):
    return " ".join(str(value or "").strip().casefold().split())


def normalize_url(value):
    text = str(value or "").strip()
    if not text:
        return None
    try:
        parsed = urlsplit(text if "://" in text else "https://" + text)
    except ValueError:
        return None
    if not parsed.netloc:
        return None
    return "url:{}{}".format(parsed.netloc.casefold(), parsed.path.rstrip("/").casefold())


def stable_identifier_tokens(source, record):
    tokens = set()
    values = []
    if source == "inaturalist":
        values = [
            record.get("id"), record.get("uuid"), record.get("uri"),
            record.get("occurrenceID"), record.get("references"),
            record.get("catalogNumber"),
        ]
        if str(record.get("id") or "").strip().isdigit():
            tokens.add("inat:{}".format(int(str(record["id"]).strip())))
    else:
        values = [record.get("occurrenceID"), record.get("references")]
        if record.get("catalogNumber"):
            tokens.add("catalog:{}:{}".format(
                normalize_text(record.get("datasetKey")), normalize_text(record.get("catalogNumber"))
            ))
    for value in values:
        if not value:
            continue
        text = str(value).strip()
        url = normalize_url(text)
        if url:
            tokens.add(url)
        tokens.add("id:" + normalize_text(text))
        for match in re.findall(r"(?i)inaturalist(?:\.org)?/(?:observations/)?(\d+)", text):
            tokens.add("inat:" + str(int(match)))
        for match in re.findall(r"(?i)\b[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}\b", text):
            tokens.add("uuid:" + match.casefold())
    if source == "inaturalist" and record.get("uuid"):
        tokens.add("uuid:" + normalize_text(record["uuid"]))
    return sorted(tokens)


def parse_event(value, fallback_date=None):
    text = str(value or "").strip()
    first = text.split("/")[0].strip() if text else ""
    instant = ""
    date = ""
    match = re.match(
        r"^(\d{4}-\d{2}-\d{2})[T ](\d{2}:\d{2}:\d{2})(?:\.\d+)?(Z|[+-]\d{2}:?\d{2})$",
        first,
    )
    if match:
        offset = "+0000" if match.group(3) == "Z" else match.group(3).replace(":", "")
        parsed = datetime.strptime(
            "{}T{}{}".format(match.group(1), match.group(2), offset), "%Y-%m-%dT%H:%M:%S%z"
        )
        instant = parsed.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        date = match.group(1)
    elif re.match(r"^\d{4}-\d{2}-\d{2}$", first):
        date = first
    elif fallback_date and re.match(r"^\d{4}-\d{2}-\d{2}$", str(fallback_date)):
        date = str(fallback_date)
    return instant, date


def recorder_aliases(source, record):
    values = []
    if source == "inaturalist":
        user = record.get("user") or {}
        values.extend([user.get("login"), user.get("name")])
        if user.get("id") is not None:
            values.append("inaturalist-user-{}".format(user["id"]))
        values.extend([
            record.get("recordedBy"), record.get("identifiedBy"),
            record.get("recordedByID"),
        ])
    else:
        values.extend([record.get("recordedBy"), record.get("identifiedBy")])
    return sorted({normalize_text(value) for value in values if normalize_text(value)})


def region_flags(source, record):
    if source == "inaturalist" and record.get("place_ids") is not None:
        places = {int(value) for value in (record.get("place_ids") or [])}
        return 6681 in places, 7043 in places, 7215 in places
    gadm = record.get("gadm") or {}
    gid0 = normalize_text((gadm.get("level0") or {}).get("gid"))
    gid1 = normalize_text((gadm.get("level1") or {}).get("gid"))
    country = normalize_text(record.get("countryCode"))
    state = normalize_text(record.get("stateProvince"))
    india = gid0 == "ind" or country == "in"
    karnataka = gid1.startswith("ind.16_") or (india and state == "karnataka")
    rajasthan = gid1.startswith("ind.29_") or (india and state == "rajasthan")
    return india, karnataka, rajasthan


def privacy_decision(record):
    """Return an exclusion reason; raise when a nonempty value is ambiguous."""
    generalization = normalize_text(record.get("dataGeneralizations"))
    withheld = normalize_text(record.get("informationWithheld"))
    access = normalize_text(record.get("accessRights"))
    if generalization:
        return "coordinate_generalization_disclosed"
    if withheld:
        keys = ("coordinate", "location", "locality", "latitude", "longitude", "sensitive", "privacy")
        if any(key in withheld for key in keys):
            return "coordinate_information_withheld"
        raise RuntimeError("ambiguous informationWithheld value: {}".format(withheld))
    if access:
        restricted = ("private", "restricted", "confidential", "not public", "no access")
        public = ("public", "open", "creative commons", "http://", "https://", "cc0", "cc-by")
        if any(key in access for key in restricted):
            return "coordinate_access_restricted"
        if not any(key in access for key in public):
            raise RuntimeError("ambiguous accessRights value: {}".format(access))
    return None


def normalized_inaturalist_license(value):
    text = normalize_text(value).rstrip("/")
    if text in INAT_LICENSES:
        return text
    if "creativecommons.org/publicdomain/zero/" in text:
        return "cc0"
    if "creativecommons.org/licenses/by-nc/" in text:
        return "cc-by-nc"
    if "creativecommons.org/licenses/by/" in text:
        return "cc-by"
    return text


def parse_inaturalist_taxon_id(value):
    match = re.search(r"(\d+)\s*$", str(value or "").strip())
    return int(match.group(1)) if match else None


def target_coordinate_sets():
    coordinate_sets = {}
    file_rows = []
    for seed in sorted(TARGET_HASHES):
        coordinates = set()
        for split in ("train", "val", "test"):
            path = TARGET_PARENT / TARGET_TEMPLATE.format(seed) / "data_splits" / (split + ".csv")
            actual = sha256_file(path)
            if actual != TARGET_HASHES[seed][split]:
                raise RuntimeError("target split hash drift: {}".format(path))
            rows = 0
            with open(str(path), newline="", encoding="utf-8") as handle:
                for row in csv.DictReader(handle):
                    coordinates.add((canonical_decimal(row["tree_lat"]), canonical_decimal(row["tree_lon"])))
                    rows += 1
            file_rows.append({"seed": seed, "split": split, "path": str(path), "sha256": actual, "rows": rows})
        coordinate_sets[seed] = coordinates
    reference = coordinate_sets[42]
    if any(coordinate_sets[seed] != reference for seed in coordinate_sets):
        raise RuntimeError("target full-population coordinates differ across seeds")
    cell_1km = {equal_area_cell(lat, lon, 1000) for lat, lon in reference}
    cell_10km = {equal_area_cell(lat, lon, 10000) for lat, lon in reference}
    return reference, cell_1km, cell_10km, file_rows


def verify_raw_snapshot(raw_root):
    manifest_path = raw_root / "manifest.json"
    with open(str(manifest_path), encoding="utf-8") as handle:
        manifest = json.load(handle)
    expected = {row["path"]: row for row in manifest["files"]}
    actual = {
        str(path.relative_to(raw_root)): path
        for path in raw_root.rglob("*") if path.is_file() and path != manifest_path
    }
    if set(actual) != set(expected):
        raise RuntimeError("raw snapshot set differs from manifest")
    for name in sorted(expected):
        path = actual[name]
        row = expected[name]
        if path.stat().st_size != row["size"] or sha256_file(path) != row["sha256"]:
            raise RuntimeError("raw snapshot hash/size drift: {}".format(name))
    with open(str(raw_root / "source_summary.json"), encoding="utf-8") as handle:
        summary = json.load(handle)
    if (sha256_file(manifest_path) != RAW_MANIFEST_SHA256
            or manifest.get("schema_version") != 4
            or manifest.get("batch") != "B026"
            or manifest.get("task") != "T106"
            or manifest.get("evaluation") != "E146"
            or manifest.get("status") != "PASS"
            or manifest.get("estimand") != "core19"
            or manifest.get("core19_label_sha256") != CORE19_LABEL_SHA256
            or manifest.get("raw_occurrence_upload") is not False
            or manifest.get("overwrite_or_delete") is not False
            or summary.get("status") != "PASS"
            or summary.get("schema_version") != 4
            or summary.get("batch") != "B026"
            or summary.get("task") != "T106"
            or summary.get("evaluation") != "E146"
            or summary.get("estimand") != "core19"
            or summary.get("core19_label_sha256") != CORE19_LABEL_SHA256
            or summary.get("inaturalist_transport") != "official weekly Darwin Core archive"
            or summary.get("inaturalist_snapshot_last_modified") != ARCHIVE_LAST_MODIFIED
            or summary.get("inaturalist_archive_bytes") != ARCHIVE_BYTES
            or summary.get("inaturalist_records") != 78856
            or summary.get("gbif_records") != 0
            or summary.get("gbif_bytes_admitted") != 0
            or manifest.get("gbif_bytes_admitted") != 0
            or summary.get("withheld_rows_used") != 0
            or manifest.get("withheld_rows_used") != 0
            or summary.get("historical_gbif_pages_reused") != 0
            or manifest.get("historical_gbif_pages_reused") != 0
            or manifest.get("historical_august_13_inaturalist_shards_reused") != 0):
        raise RuntimeError("B026/E146 raw source/count/core19 closure drift")
    if sha256_file(INAT_CONTRACT_PATH) != INAT_CONTRACT_SHA256:
        raise RuntimeError("B024 iNaturalist contract drift")
    species = summary.get("species") or []
    if (len(species) != 19 or any(int(row["dataset_species_id"]) == 78 for row in species)
            or any(int(row["eligible_rows"]) <= 0 for row in species)
            or sum(int(row["eligible_rows"]) for row in species) != summary["inaturalist_records"]
            or core19_label_digest(species) != CORE19_LABEL_SHA256
            or (raw_root / "gbif").exists() or (raw_root / "gbif_snapshot").exists()):
        raise RuntimeError("weekly-archive core19 species arithmetic drift")
    return manifest, sha256_file(manifest_path), summary


def iter_raw_records(raw_root):
    pointer_path = raw_root / "inaturalist_archive/extraction_pointer.json"
    if sha256_file(pointer_path) != INAT_POINTER_SHA256:
        raise RuntimeError("August-20 extraction pointer hash drift")
    with open(str(pointer_path), encoding="utf-8") as handle:
        pointer = json.load(handle)
    if (pointer.get("status") != "PASS"
            or pointer.get("source") != "inaturalist_weekly_archive"
            or pointer.get("source_contract_sha256") != INAT_CONTRACT_SHA256
            or pointer.get("batch") != "B026" or pointer.get("task") != "T106"
            or pointer.get("evaluation") != "E146" or pointer.get("estimand") != "core19"
            or pointer.get("core19_label_sha256") != CORE19_LABEL_SHA256
            or len(pointer.get("species") or []) != 19
            or any(int(row["dataset_species_id"]) == 78 for row in pointer["species"])):
        raise RuntimeError("weekly-archive extraction pointer drift")
    for species in sorted(pointer["species"], key=lambda row: int(row["dataset_species_id"])):
        page = raw_root / species["path"]
        if (page.stat().st_size != species["size"]
                or sha256_file(page) != species["sha256"]):
            raise RuntimeError("weekly-archive extraction file drift: {}".format(page))
        meta = {
            "dataset_species_id": int(species["dataset_species_id"]),
            "target_label": species["target_label"],
            "response_sha256": species["sha256"],
            "transport": "weekly_archive",
        }
        with open(str(page), newline="", encoding="utf-8") as handle:
            for index, record in enumerate(csv.DictReader(handle)):
                yield "inaturalist", meta, page, index, record


def base_normalize(source, meta, page, index, record, taxonomy):
    species_id = int(meta["dataset_species_id"])
    label = meta["target_label"]
    if species_id not in taxonomy or label != taxonomy[species_id]["target_label"]:
        raise RuntimeError("curation taxonomy/label binding drift")
    archive_record = source == "inaturalist" and meta.get("transport") == "weekly_archive"
    source_id = str(record.get("id") if source == "inaturalist" else record.get("key"))
    uid = "{}:{}".format(source, source_id)
    failures = []
    if archive_record:
        latitude = record.get("decimalLatitude")
        longitude = record.get("decimalLongitude")
        if normalized_inaturalist_license(record.get("license")) not in INAT_LICENSES:
            failures.append("unrecognized_license")
        if parse_inaturalist_taxon_id(record.get("taxonID")) != taxonomy[species_id]["inat_taxon_id"]:
            failures.append("taxonomy_mismatch")
        privacy = privacy_decision(record)
        if privacy: failures.append(privacy)
        if not str(record.get("occurrenceID") or "").strip():
            failures.append("missing_stable_identity")
        event_instant, event_date = parse_event(record.get("eventDate"))
        license_value = record.get("license") or ""
        dataset_key = "inaturalist-weekly-dwca-{}".format(ARCHIVE_SNAPSHOT_DATE)
        basis = record.get("basisOfRecord") or "HUMAN_OBSERVATION"
        uncertainty = record.get("coordinateUncertaintyInMeters")
    elif source == "inaturalist":
        geo = record.get("geojson") or {}
        coords = geo.get("coordinates") or []
        latitude = coords[1] if len(coords) == 2 else None
        longitude = coords[0] if len(coords) == 2 else None
        if record.get("quality_grade") != "research": failures.append("inaturalist_quality")
        if record.get("license_code") not in INAT_LICENSES: failures.append("unrecognized_license")
        if record.get("obscured") is not False or record.get("private_geojson") is not None:
            failures.append("private_or_obscured_coordinate")
        if record.get("geoprivacy") not in (None, "open"): failures.append("private_geoprivacy")
        if (record.get("taxon") or {}).get("id") != taxonomy[species_id]["inat_taxon_id"]:
            failures.append("taxonomy_mismatch")
        event_instant, event_date = parse_event(record.get("time_observed_at"), record.get("observed_on"))
        license_value = record.get("license_code") or ""
        dataset_key = "inaturalist-live-v1"
        basis = "HUMAN_OBSERVATION"
        uncertainty = record.get("positional_accuracy")
    else:
        latitude = record.get("decimalLatitude")
        longitude = record.get("decimalLongitude")
        if record.get("datasetKey") == GBIF_INAT_DATASET: failures.append("direct_inaturalist_gbif_dataset")
        if record.get("occurrenceStatus") != "PRESENT": failures.append("occurrence_not_present")
        if record.get("license") not in GBIF_LICENSES: failures.append("unrecognized_license")
        accepted = str(taxonomy[species_id]["gbif_taxon_key"])
        taxon_keys = {str(record.get("taxonKey") or ""), str(record.get("acceptedTaxonKey") or ""),
                      str(record.get("speciesKey") or "")}
        if accepted not in taxon_keys: failures.append("taxonomy_mismatch")
        privacy = privacy_decision(record)
        if privacy: failures.append(privacy)
        event_instant, event_date = parse_event(record.get("eventDate"))
        license_value = record.get("license") or ""
        dataset_key = record.get("datasetKey") or ""
        basis = record.get("basisOfRecord") or ""
        uncertainty = record.get("coordinateUncertaintyInMeters")
    if not finite_coordinate(latitude, longitude):
        failures.append("invalid_coordinate")
        lat_text = lon_text = ""
    else:
        lat_text = canonical_decimal(latitude)
        lon_text = canonical_decimal(longitude)
    india, karnataka, rajasthan = region_flags(source, record)
    aliases = recorder_aliases(source, record)
    tokens = stable_identifier_tokens(source, record)
    result = {
        "occurrence_uid": uid,
        "source": source,
        "source_id": source_id,
        "dataset_key": dataset_key,
        "dataset_species_id": species_id,
        "target_label": label,
        "latitude": lat_text,
        "longitude": lon_text,
        "event_instant_utc": event_instant,
        "event_date": event_date,
        "recorder": aliases[0] if aliases else "",
        "recorder_aliases": aliases,
        "license": license_value,
        "basis_of_record": basis,
        "coordinate_uncertainty_m": "" if uncertainty is None else str(uncertainty),
        "cell_1km": equal_area_cell(lat_text, lon_text, 1000) if lat_text else "",
        "cell_10km": equal_area_cell(lat_text, lon_text, 10000) if lat_text else "",
        "is_india": int(india),
        "is_karnataka": int(karnataka),
        "is_rajasthan": int(rajasthan),
        "raw_page": str(page.relative_to(RAW_ROOT)),
        "raw_row_index": index,
        "raw_response_sha256": meta["response_sha256"],
        "stable_identifier_list": tokens,
        "stable_identifiers": "|".join(tokens),
        "source_issues": (
            "|".join(sorted(record.get("issues") or []))
            if isinstance(record.get("issues"), list)
            else str(record.get("issues") or "")
        ),
        "failures": failures,
    }
    return result


def write_csv(path, fields, rows):
    with open(str(path), "x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def support_rows(stage_records):
    groups = defaultdict(lambda: {"records": 0, "cell_1km": set(), "cell_10km": set()})
    regions = (
        ("global", lambda row: True),
        ("india", lambda row: bool(row["is_india"])),
        ("karnataka", lambda row: bool(row["is_karnataka"])),
        ("rajasthan", lambda row: bool(row["is_rajasthan"])),
        ("target_1km_cell", lambda row: bool(row["shares_target_1km_cell"])),
        ("target_10km_cell", lambda row: bool(row["shares_target_10km_cell"])),
    )
    for stage, records in stage_records.items():
        for row in records:
            for region, predicate in regions:
                if not predicate(row):
                    continue
                for source in (row["source"], "all"):
                    for species_id, label in ((row["dataset_species_id"], row["target_label"]), (0, "ALL_CORE19")):
                        key = (stage, region, source, species_id, label)
                        groups[key]["records"] += 1
                        if row["cell_1km"]: groups[key]["cell_1km"].add(row["cell_1km"])
                        if row["cell_10km"]: groups[key]["cell_10km"].add(row["cell_10km"])
    rows = []
    for key in sorted(groups):
        value = groups[key]
        rows.append({
            "stage": key[0], "region": key[1], "source": key[2],
            "dataset_species_id": key[3], "target_label": key[4],
            "records": value["records"], "unique_1km_cells": len(value["cell_1km"]),
            "unique_10km_cells": len(value["cell_10km"]),
        })
    return rows


def build_output(raw_root, output, code_commit):
    if output.exists():
        raise RuntimeError("curation output collision: {}".format(output))
    output.mkdir(parents=True, exist_ok=False)
    raw_manifest, raw_manifest_sha, raw_summary = verify_raw_snapshot(raw_root)
    taxonomy_rows = list(csv.DictReader(open(str(CONTRACT_ROOT / "taxonomy.csv"), encoding="utf-8")))
    taxonomy = {
        int(row["dataset_species_id"]): {
            "target_label": row["target_label"],
            "inat_taxon_id": int(row["inat_taxon_id"]),
            "gbif_taxon_key": int(row["gbif_taxon_key"]),
        } for row in taxonomy_rows if int(row["dataset_species_id"]) != 78
    }
    if len(taxonomy) != 19 or core19_label_digest([
            {"dataset_species_id": sid, "target_label": row["target_label"]}
            for sid, row in taxonomy.items()]) != CORE19_LABEL_SHA256:
        raise RuntimeError("T088 core19 taxonomy digest drift")
    target_coordinates, target_1km, target_10km, target_files = target_coordinate_sets()
    raw_rows = []
    initially_eligible = []
    exclusions = []
    privacy_values = {field: Counter() for field in ("informationWithheld", "dataGeneralizations", "accessRights")}
    for source, meta, page, index, record in iter_raw_records(raw_root):
        for field in privacy_values:
            if record.get(field):
                privacy_values[field]["{}|{}".format(source, str(record[field]))] += 1
        row = base_normalize(source, meta, page, index, record, taxonomy)
        row["shares_target_1km_cell"] = int(row["cell_1km"] in target_1km)
        row["shares_target_10km_cell"] = int(row["cell_10km"] in target_10km)
        raw_rows.append(row)
        if row["failures"]:
            for reason in row["failures"]:
                excluded = dict(row)
                excluded.update({"reason": reason, "winner_uid": "", "dedup_key": ""})
                exclusions.append(excluded)
        else:
            initially_eligible.append(row)
    expected_raw_records = raw_summary["inaturalist_records"]
    source_counts = Counter(row["source"] for row in raw_rows)
    if (len(raw_rows) != expected_raw_records
            or source_counts["inaturalist"] != raw_summary["inaturalist_records"]
            or source_counts["gbif"] != 0):
        raise RuntimeError("T088 raw record arithmetic drift")

    identifier_winners = {}
    instant_winners = {}
    date_recorder_winners = {}
    curated = []
    duplicates = []
    for row in initially_eligible:
        species = row["dataset_species_id"]
        winner = None
        reason = ""
        key_text = ""
        for token in row["stable_identifier_list"]:
            key = (species, token)
            if key in identifier_winners:
                winner, reason, key_text = identifier_winners[key], "duplicate_stable_identifier", token
                break
        if winner is None and row["event_instant_utc"]:
            key = (species, row["latitude"], row["longitude"], row["event_instant_utc"])
            if key in instant_winners:
                winner, reason, key_text = instant_winners[key], "duplicate_exact_coordinate_event_instant", "|".join(map(str, key))
        if winner is None and not row["event_instant_utc"] and row["event_date"]:
            for recorder in row["recorder_aliases"]:
                key = (species, row["latitude"], row["longitude"], row["event_date"], recorder)
                if key in date_recorder_winners:
                    winner, reason, key_text = date_recorder_winners[key], "duplicate_exact_coordinate_date_recorder", "|".join(map(str, key))
                    break
        if winner is not None:
            excluded = dict(row)
            excluded.update({"reason": reason, "winner_uid": winner, "dedup_key": key_text})
            exclusions.append(excluded)
            duplicates.append(excluded)
            continue
        coordinate = (row["latitude"], row["longitude"])
        if coordinate in target_coordinates:
            excluded = dict(row)
            excluded.update({
                "reason": "identifiable_target_exact_coordinate", "winner_uid": "target_unlabeled_coordinate",
                "dedup_key": "{}|{}".format(*coordinate),
            })
            exclusions.append(excluded)
            continue
        curated.append(row)
        for token in row["stable_identifier_list"]:
            identifier_winners[(species, token)] = row["occurrence_uid"]
        if row["event_instant_utc"]:
            instant_winners[(species, row["latitude"], row["longitude"], row["event_instant_utc"])] = row["occurrence_uid"]
        elif row["event_date"]:
            for recorder in row["recorder_aliases"]:
                date_recorder_winners[(species, row["latitude"], row["longitude"], row["event_date"], recorder)] = row["occurrence_uid"]

    write_csv(output / "curated_occurrences.csv", CURATED_FIELDS, curated)
    write_csv(output / "exclusions.csv", EXCLUSION_FIELDS, exclusions)
    write_csv(output / "deduplication.csv", EXCLUSION_FIELDS, duplicates)
    support = support_rows({"raw": raw_rows, "eligible_pre_dedup": initially_eligible, "curated": curated})
    write_csv(
        output / "spatial_support.csv",
        ["stage", "region", "source", "dataset_species_id", "target_label", "records", "unique_1km_cells", "unique_10km_cells"],
        support,
    )
    temporal = Counter()
    for stage, records in (("raw", raw_rows), ("eligible_pre_dedup", initially_eligible), ("curated", curated)):
        for row in records:
            year = row["event_date"][:4] if row["event_date"] else "unknown"
            temporal[(stage, row["source"], row["dataset_species_id"], row["target_label"], year)] += 1
    temporal_rows = [
        {"stage": key[0], "source": key[1], "dataset_species_id": key[2], "target_label": key[3], "year": key[4], "records": count}
        for key, count in sorted(temporal.items())
    ]
    write_csv(output / "temporal_support.csv", ["stage", "source", "dataset_species_id", "target_label", "year", "records"], temporal_rows)
    write_json_exclusive(output / "privacy_value_audit.json", {
        field: [{"value": value, "records": count} for value, count in sorted(counter.items())]
        for field, counter in privacy_values.items()
    })
    write_json_exclusive(output / "target_identity_audit.json", {
        "target_files": target_files,
        "unique_exact_coordinates": len(target_coordinates),
        "unique_equal_area_1km_cells": len(target_1km),
        "unique_equal_area_10km_cells": len(target_10km),
        "target_labels_read_for_dedup": False,
        "target_split_roles_used_for_dedup": False,
        "exact_coordinate_only": True,
        "distance_or_geographic_exclusion": False,
    })
    reason_counts = Counter(row["reason"] for row in exclusions)
    summary = {
        "schema_version": 2, "batch": "B026", "task": "T088", "evaluation": "E127",
        "status": "PASS", "code_commit": code_commit, "raw_manifest_sha256": raw_manifest_sha,
        "core19_label_sha256": CORE19_LABEL_SHA256, "estimand": "core19",
        "inaturalist_snapshot_publication_date": ARCHIVE_SNAPSHOT_DATE,
        "inaturalist_archive_sha256": raw_summary["inaturalist_archive_sha256"],
        "raw_records": len(raw_rows), "eligible_pre_dedup_records": len(initially_eligible),
        "curated_records": len(curated), "exclusion_ledger_rows": len(exclusions),
        "excluded_unique_occurrences": len({row["occurrence_uid"] for row in exclusions}),
        "duplicate_records": len(duplicates), "exclusion_reason_counts": dict(sorted(reason_counts.items())),
        "core19_taxa": len(taxonomy), "target_exact_coordinates": len(target_coordinates),
        "geographic_exclusion": None, "distance_exclusion": None,
        "target_neighborhood_records_retained": sum(row["shares_target_10km_cell"] for row in curated),
        "raw_snapshot_files_verified": raw_manifest["files_excluding_manifest"],
    }
    write_json_exclusive(output / "curation_summary.json", summary)
    readme = """# B026 T088 curated core19 public external-occurrence snapshot

Rows come only from the immutable B026/E146 August-20 iNaturalist snapshot.
Saraca asoca and every GBIF byte are absent. Taxonomy, public-coordinate,
license, and privacy rules are applied before deterministic exact deduplication.
Exact stable identifiers win before exact
taxon/coordinate/event instants and exact taxon/coordinate/date/recorder keys.
Only exact unlabeled target coordinates are removed; labels and split roles are
never consulted. No state, neighborhood, cell, or distance exclusion is used.

Spatial support uses a spherical sinusoidal equal-area projection with radius
6,371,007.180918475 m and floor-aligned 1,000 m and 10,000 m square cells.
Target-cell flags are reporting fields only. These data support a public
external-occurrence prior, not external-data-free geographic generalization.
"""
    with open(str(output / "README.md"), "x", encoding="utf-8") as handle:
        handle.write(readme)
    files = []
    for path in sorted(p for p in output.iterdir() if p.is_file()):
        files.append({"name": path.name, "size": path.stat().st_size, "sha256": sha256_file(path)})
    manifest = {
        "schema_version": 2, "batch": "B026", "task": "T088", "evaluation": "E127", "status": "PASS",
        "files_excluding_manifest": len(files), "bytes_excluding_manifest": sum(row["size"] for row in files),
        "files": files, "raw_manifest_sha256": raw_manifest_sha, "overwrite_or_delete": False,
        "geographic_exclusion": False, "estimand": "core19", "core19_label_sha256": CORE19_LABEL_SHA256,
    }
    write_json_exclusive(output / "manifest.json", manifest)
    if sha256_file(raw_root / "manifest.json") != raw_manifest_sha:
        raise RuntimeError("raw manifest changed during curation")
    return summary, manifest


def curated_identity(output):
    manifest_path = output / "manifest.json"
    with open(str(manifest_path), encoding="utf-8") as handle:
        manifest = json.load(handle)
    if (manifest.get("status") != "PASS"
            or manifest.get("batch") != "B026"
            or manifest.get("estimand") != "core19"
            or manifest.get("core19_label_sha256") != CORE19_LABEL_SHA256
            or manifest.get("geographic_exclusion") is not False
            or manifest.get("overwrite_or_delete") is not False):
        raise RuntimeError("T088 prepared manifest gate")
    expected = {row["name"]: row for row in manifest["files"]}
    expected["manifest.json"] = {
        "name": "manifest.json",
        "size": manifest_path.stat().st_size,
        "sha256": sha256_file(manifest_path),
    }
    actual = {path.name: path for path in output.iterdir() if path.is_file()}
    if set(actual) != set(expected):
        raise RuntimeError("T088 prepared output set drift")
    identity = []
    for name in sorted(expected):
        row = expected[name]
        path = actual[name]
        actual_row = {"name": name, "size": path.stat().st_size, "sha256": sha256_file(path)}
        if actual_row != row:
            raise RuntimeError("T088 prepared output hash/size drift: {}".format(name))
        identity.append(actual_row)
    return identity, manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--attempt", type=Path, required=True)
    parser.add_argument("--final", type=Path, required=True)
    parser.add_argument("--code-commit", required=True)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--replay-only", action="store_true")
    parser.add_argument("--promote-only", action="store_true")
    args = parser.parse_args()
    if args.raw != RAW_ROOT or args.final != CURATED_ROOT:
        raise RuntimeError("T088 path outside exact approved roots")
    if args.final.exists():
        raise RuntimeError("T088 final collision")
    if sum(int(value) for value in (args.prepare_only, args.replay_only, args.promote_only)) != 1:
        raise RuntimeError("T088 requires exactly one prepare/replay/promote mode")
    if args.promote_only:
        if args.attempt != CURATED_ATTEMPT:
            raise RuntimeError("T088 promotion attempt path mismatch")
        primary_identity, primary_manifest = curated_identity(args.attempt)
        replay_identity, replay_manifest = curated_identity(CURATED_REPLAY)
        if primary_identity != replay_identity or primary_manifest != replay_manifest:
            raise RuntimeError("T088 byte-equivalence failure")
        current_raw_sha = sha256_file(args.raw / "manifest.json")
        if (primary_manifest.get("raw_manifest_sha256") != current_raw_sha
                or replay_manifest.get("raw_manifest_sha256") != current_raw_sha):
            raise RuntimeError("raw manifest changed before T088 promotion")
        os.rename(str(args.attempt), str(args.final))
        print(json.dumps({
            "status": "PASS", "final": str(args.final),
            "byte_equivalent_files": len(primary_identity),
            "raw_manifest_sha256": current_raw_sha,
        }, indent=2, sort_keys=True))
        return
    if args.replay_only:
        if args.attempt != CURATED_REPLAY:
            raise RuntimeError("T088 replay attempt path mismatch")
        summary, manifest = build_output(args.raw, args.attempt, args.code_commit)
        print(json.dumps({
            "status": "REPLAY_READY", "output": str(args.attempt),
            "raw_records": summary["raw_records"], "curated_records": summary["curated_records"],
            "files_excluding_manifest": manifest["files_excluding_manifest"],
        }, indent=2, sort_keys=True))
        return
    if args.attempt != CURATED_ATTEMPT:
        raise RuntimeError("T088 primary attempt path mismatch")
    summary, manifest = build_output(args.raw, args.attempt, args.code_commit)
    print(json.dumps({
        "status": "PRIMARY_READY", "attempt": str(args.attempt), "raw_records": summary["raw_records"],
        "curated_records": summary["curated_records"], "duplicate_records": summary["duplicate_records"],
        "files_excluding_manifest": manifest["files_excluding_manifest"],
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

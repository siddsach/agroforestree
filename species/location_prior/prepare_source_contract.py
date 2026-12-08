#!/usr/bin/env python3
"""Create the B023/T086 source, taxonomy, privacy, and paging contract.

This command performs bounded metadata/count requests only.  It does not fetch
occurrence pages and it refuses to create or inspect the T087 raw destination.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import time
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


REPO = Path(__file__).resolve().parents[2]
PRELIMINARY = REPO / "analysis_outputs/current_occurrence_coverage_20260818/current_inat_gbif_core20_counts.json"
DATA_PARENT = Path("/scratch/groups/dlobell/siddsach/data/merged_karnataka_rajasthan_v3")
RAW_ROOT = Path("/scratch/groups/dlobell/siddsach/data/speciesmapping_location_prior_20260818")
RESULT_ROOT = Path("/scratch/groups/dlobell/siddsach/data/agroforestree_outputs/location_prior_external_20260818")
GBIF_INAT_DATASET = "50c9509d-22c7-4a22-a47d-8c48425ef4a7"
GBIF_PAGE_SIZE = 300
GBIF_QUERY_LIMIT = 100000
INAT_PAGE_SIZE = 200
INAT_LICENSES = ("cc0", "cc-by", "cc-by-nc")
GBIF_LICENSES = (
    "http://creativecommons.org/publicdomain/zero/1.0/legalcode",
    "http://creativecommons.org/licenses/by/4.0/legalcode",
    "http://creativecommons.org/licenses/by-nc/4.0/legalcode",
    "https://creativecommons.org/publicdomain/zero/1.0/legalcode",
    "https://creativecommons.org/licenses/by/4.0/legalcode",
    "https://creativecommons.org/licenses/by-nc/4.0/legalcode",
)
REGIONS = (
    ("global", None, None),
    ("india", "6681", "IND"),
    ("karnataka", "7043", "IND.16_1"),
    ("rajasthan", "7215", "IND.29_1"),
)
TARGET_SPLITS = {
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


def write_json(path, payload):
    with open(str(path), "x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, ensure_ascii=False)
        handle.write("\n")


def canonical_decimal(value):
    number = Decimal(str(value).strip())
    if not number.is_finite():
        raise ValueError("non-finite coordinate")
    result = format(number.normalize(), "f")
    return "0" if result in ("-0", "+0") else result


def target_split_path(seed, split):
    return DATA_PARENT / (
        "species_classification_vectors_5full_spatial1km_block_loop_20260710_seed{}".format(seed)
    ) / "data_splits" / (split + ".csv")


def target_identity_audit(core_ids):
    files = []
    seed_unions = {}
    coordinate_unions = {}
    core_unions = {}
    for seed in sorted(TARGET_SPLITS):
        split_ids = {}
        all_ids = set()
        all_coordinates = set()
        all_core = set()
        for split in ("train", "val", "test"):
            path = target_split_path(seed, split)
            actual_sha = sha256_file(path)
            if actual_sha != TARGET_SPLITS[seed][split]:
                raise RuntimeError("target split hash drift: {}".format(path))
            ids = set()
            core_count = 0
            with open(str(path), newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                required = {"pixel_id", "tree_lat", "tree_lon", "species_id", "species_name"}
                if not required.issubset(set(reader.fieldnames or [])):
                    raise RuntimeError("target split schema drift: {}".format(path))
                external_id_fields = sorted(
                    set(reader.fieldnames or []) & {"inat_id", "gbifID", "occurrenceID", "occurrence_id"}
                )
                rows = 0
                for row in reader:
                    rows += 1
                    pixel_id = row["pixel_id"].strip()
                    if not pixel_id or pixel_id in ids:
                        raise RuntimeError("blank/duplicate target pixel id: {}".format(path))
                    ids.add(pixel_id)
                    coordinate = "{}|{}".format(
                        canonical_decimal(row["tree_lat"]), canonical_decimal(row["tree_lon"])
                    )
                    all_coordinates.add(coordinate)
                    if int(row["species_id"]) in core_ids:
                        core_count += 1
                        all_core.add(pixel_id)
            if ids & all_ids:
                raise RuntimeError("target split identity overlap for seed {}".format(seed))
            all_ids.update(ids)
            split_ids[split] = ids
            files.append({
                "seed": seed,
                "split": split,
                "path": str(path),
                "size": path.stat().st_size,
                "sha256": actual_sha,
                "rows": rows,
                "core20_rows": core_count,
                "external_id_fields_present": external_id_fields,
            })
        seed_unions[seed] = all_ids
        coordinate_unions[seed] = all_coordinates
        core_unions[seed] = all_core
    first = min(seed_unions)
    for seed in seed_unions:
        if seed_unions[seed] != seed_unions[first]:
            raise RuntimeError("target full-population identity differs across spatial seeds")
        if coordinate_unions[seed] != coordinate_unions[first]:
            raise RuntimeError("target coordinate identity differs across spatial seeds")
        if core_unions[seed] != core_unions[first]:
            raise RuntimeError("target core20 identity differs across spatial seeds")
    coordinate_digest = sha256_bytes(
        ("\n".join(sorted(coordinate_unions[first])) + "\n").encode("utf-8")
    )
    pixel_digest = sha256_bytes(("\n".join(sorted(seed_unions[first])) + "\n").encode("utf-8"))
    core_digest = sha256_bytes(("\n".join(sorted(core_unions[first])) + "\n").encode("utf-8"))
    return {
        "files": files,
        "seeds": sorted(seed_unions),
        "split_files": len(files),
        "full_population_unique_pixels": len(seed_unions[first]),
        "full_population_unique_exact_tree_coordinates": len(coordinate_unions[first]),
        "core20_unique_pixels": len(core_unions[first]),
        "full_population_pixel_id_sha256": pixel_digest,
        "core20_pixel_id_sha256": core_digest,
        "unlabeled_exact_tree_coordinate_sha256": coordinate_digest,
        "dedup_uses_target_labels": False,
        "dedup_rule": (
            "Remove an external occurrence only when its canonical numeric latitude/longitude exactly "
            "equals an unlabeled target tree coordinate. No species label, split label, state, neighborhood, "
            "or distance buffer is used."
        ),
    }


class ApiClient(object):
    def __init__(self, user_agent, inat_delay, gbif_delay):
        self.user_agent = user_agent
        self.inat_delay = inat_delay
        self.gbif_delay = gbif_delay
        self.ledger = []

    def fetch(self, url, source, body=None, retries=8):
        encoded = None if body is None else canonical_json(body)
        method = "GET" if body is None else "POST"
        for attempt in range(1, retries + 1):
            request = Request(url, data=encoded, headers={
                "User-Agent": self.user_agent,
                "Accept": "application/json",
                "Content-Type": "application/json",
            })
            try:
                with urlopen(request, timeout=90) as response:
                    data = response.read()
                    status = getattr(response, "status", response.getcode())
                    headers = response.headers
                payload = json.loads(data.decode("utf-8"))
                self.ledger.append({
                    "source": source,
                    "method": method,
                    "url": url,
                    "request_body": body,
                    "retrieved_at": utc_now(),
                    "http_status": status,
                    "response_bytes": len(data),
                    "response_sha256": sha256_bytes(data),
                    "content_type": headers.get("Content-Type"),
                    "etag": headers.get("ETag"),
                    "last_modified": headers.get("Last-Modified"),
                    "attempt": attempt,
                })
                time.sleep(self.inat_delay if source == "inaturalist" else self.gbif_delay)
                return payload, data
            except HTTPError as error:
                if error.code == 429 or 500 <= error.code < 600:
                    delay = int(error.headers.get("Retry-After") or min(60, 5 * attempt))
                    time.sleep(delay)
                    continue
                raise
            except Exception:
                if attempt == retries:
                    raise
                time.sleep(min(60, 5 * attempt))
        raise RuntimeError("API retries exhausted: {}".format(url))


def resolve_taxa(client, preliminary_rows):
    resolved = []
    for baseline in preliminary_rows:
        name = baseline["species_name"]
        inat_url = "https://api.inaturalist.org/v1/taxa?" + urlencode({
            "q": name, "rank": "species", "per_page": 10,
        })
        inat_payload, _ = client.fetch(inat_url, "inaturalist")
        exact = [
            row for row in inat_payload.get("results", [])
            if (row.get("matched_term") or "").casefold() == name.casefold()
            or (row.get("name") or "").casefold() == name.casefold()
        ]
        active = [row for row in exact if row.get("is_active")]
        if len(active or exact) != 1:
            raise RuntimeError("unresolved/ambiguous iNaturalist taxon: {}".format(name))
        inat = (active or exact)[0]
        gbif_url = "https://api.gbif.org/v1/species/match?" + urlencode({
            "name": name, "kingdom": "Plantae",
        })
        gbif, _ = client.fetch(gbif_url, "gbif")
        if (gbif.get("matchType"), gbif.get("status")) != ("EXACT", "ACCEPTED"):
            raise RuntimeError("non-exact/non-accepted GBIF taxon: {}".format(name))
        if int(gbif.get("confidence", 0)) < 95 or not gbif.get("usageKey"):
            raise RuntimeError("low-confidence GBIF taxon: {}".format(name))
        row = {
            "dataset_species_id": int(baseline["dataset_species_id"]),
            "target_label": name,
            "inat_taxon_id": int(inat["id"]),
            "inat_accepted_name": inat.get("name"),
            "inat_matched_term": inat.get("matched_term"),
            "inat_active": bool(inat.get("is_active")),
            "gbif_taxon_key": int(gbif["usageKey"]),
            "gbif_accepted_name": gbif.get("scientificName"),
            "gbif_match_type": gbif.get("matchType"),
            "gbif_status": gbif.get("status"),
            "gbif_confidence": int(gbif.get("confidence")),
        }
        if int(baseline["inat_taxon_id"]) != row["inat_taxon_id"]:
            raise RuntimeError("iNaturalist taxon changed since preliminary audit: {}".format(name))
        if int(baseline["gbif_taxon_key"]) != row["gbif_taxon_key"]:
            raise RuntimeError("GBIF taxon changed since preliminary audit: {}".format(name))
        resolved.append(row)
    if len(resolved) != 20 or len({row["dataset_species_id"] for row in resolved}) != 20:
        raise RuntimeError("core20 taxonomy closure failed")
    return resolved


def inat_count_url(row, region, snapshot_cutoff):
    params = {
        "taxon_id": row["inat_taxon_id"],
        "quality_grade": "research",
        "geo": "true",
        "geoprivacy": "open",
        "obscuration": "none",
        "license": ",".join(INAT_LICENSES),
        "created_d2": snapshot_cutoff,
        "per_page": 1,
    }
    if region[1]:
        params["place_id"] = region[1]
    return "https://api.inaturalist.org/v1/observations?" + urlencode(params)


def gbif_predicate(row, region, gbif_cutoff_date):
    predicates = [
        {"type": "equals", "key": "TAXON_KEY", "value": str(row["gbif_taxon_key"])},
        {"type": "equals", "key": "HAS_COORDINATE", "value": "true"},
        {"type": "equals", "key": "HAS_GEOSPATIAL_ISSUE", "value": "false"},
        {"type": "equals", "key": "OCCURRENCE_STATUS", "value": "PRESENT"},
        {"type": "lessThanOrEquals", "key": "LAST_INTERPRETED", "value": gbif_cutoff_date},
        {"type": "not", "predicate": {
            "type": "equals", "key": "DATASET_KEY", "value": GBIF_INAT_DATASET,
        }},
    ]
    if region[2]:
        predicates.append({"type": "equals", "key": "GADM_GID", "value": region[2]})
    return {"limit": 0, "offset": 0, "predicate": {"type": "and", "predicates": predicates}}


def dry_counts(client, taxa, snapshot_cutoff):
    rows = []
    gbif_cutoff_date = snapshot_cutoff[:10]
    for taxon in taxa:
        result = dict(taxon)
        for region in REGIONS:
            inat, _ = client.fetch(inat_count_url(taxon, region, snapshot_cutoff), "inaturalist")
            inat_count = int(inat["total_results"])
            body = gbif_predicate(taxon, region, gbif_cutoff_date)
            gbif, _ = client.fetch(
                "https://api.gbif.org/v1/occurrence/search/predicate", "gbif", body=body
            )
            gbif_count = int(gbif["count"])
            result["inat_{}".format(region[0])] = inat_count
            result["gbif_noninat_{}".format(region[0])] = gbif_count
            result["combined_{}".format(region[0])] = inat_count + gbif_count
        if result["gbif_noninat_global"] > GBIF_QUERY_LIMIT:
            raise RuntimeError("GBIF registered bulk download required for {}".format(taxon["target_label"]))
        result["inat_pages_expected"] = int(math.ceil(result["inat_global"] / float(INAT_PAGE_SIZE)))
        result["gbif_pages_expected"] = int(math.ceil(result["gbif_noninat_global"] / float(GBIF_PAGE_SIZE)))
        rows.append(result)
    return rows


def validate_privacy_correction(client):
    swagger_url = "https://api.inaturalist.org/v1/swagger.json"
    swagger, swagger_bytes = client.fetch(swagger_url, "inaturalist")
    parameter = swagger.get("parameters", {}).get("obscuration", {})
    if parameter.get("name") != "obscuration" or "none" not in parameter.get("enum", []):
        raise RuntimeError("iNaturalist schema lacks obscuration=none")
    trigger_url = "https://api.inaturalist.org/v1/observations?" + urlencode({
        "id": "273132455", "quality_grade": "research", "geo": "true",
        "geoprivacy": "open", "obscuration": "none",
        "license": ",".join(INAT_LICENSES), "created_d2": "2026-08-18T20:00:05Z",
        "per_page": 1,
    })
    trigger, trigger_bytes = client.fetch(trigger_url, "inaturalist")
    if int(trigger.get("total_results", -1)) != 0 or trigger.get("results"):
        raise RuntimeError("obscuration=none did not exclude trigger observation")
    return {
        "swagger": {
            "url": swagger_url, "size": len(swagger_bytes), "sha256": sha256_bytes(swagger_bytes),
            "parameter": "obscuration", "selected_value": "none",
            "enum": parameter.get("enum"), "description": parameter.get("description"),
        },
        "trigger_observation": {
            "id": 273132455, "url": trigger_url, "total_results": 0,
            "size": len(trigger_bytes), "sha256": sha256_bytes(trigger_bytes),
        },
    }


def corrected_dry_counts(client, original_rows, snapshot_cutoff):
    rows = []
    for original in original_rows:
        row = dict(original)
        row["inat_taxon_id"] = int(row["inat_taxon_id"])
        row["gbif_taxon_key"] = int(row["gbif_taxon_key"])
        for region in REGIONS:
            payload, _ = client.fetch(inat_count_url(row, region, snapshot_cutoff), "inaturalist")
            count = int(payload["total_results"])
            old_count = int(original["inat_{}".format(region[0])])
            if count > old_count:
                raise RuntimeError("privacy-corrected iNaturalist count exceeds original")
            row["inat_{}".format(region[0])] = count
            row["combined_{}".format(region[0])] = count + int(row["gbif_noninat_{}".format(region[0])])
        row["inat_pages_expected"] = int(math.ceil(row["inat_global"] / float(INAT_PAGE_SIZE)))
        rows.append(row)
    return rows


def validate_documentation(client):
    inat, inat_bytes = client.fetch("https://api.inaturalist.org/v1/swagger.json", "inaturalist")
    gbif, gbif_bytes = client.fetch("https://techdocs.gbif.org/openapi/occurrence.json", "gbif")
    dataset, dataset_bytes = client.fetch(
        "https://api.gbif.org/v1/dataset/{}".format(GBIF_INAT_DATASET), "gbif"
    )
    required_inat = {
        "taxon_id", "quality_grade", "geo", "geoprivacy", "license", "created_d2",
        "obscuration", "id_above", "order", "order_by", "per_page",
    }
    if not required_inat.issubset(set(inat.get("parameters", {}))):
        raise RuntimeError("iNaturalist schema lacks required paging/privacy/license fields")
    observation_path = gbif.get("paths", {}).get("/occurrence/search/predicate", {})
    if "post" not in observation_path:
        raise RuntimeError("GBIF predicate search endpoint absent")
    if dataset.get("key") != GBIF_INAT_DATASET or dataset.get("title") != "iNaturalist Research-grade Observations":
        raise RuntimeError("GBIF direct-iNaturalist dataset identity drift")
    return {
        "inaturalist_openapi": {
            "url": "https://api.inaturalist.org/v1/swagger.json",
            "size": len(inat_bytes),
            "sha256": sha256_bytes(inat_bytes),
            "required_parameters": sorted(required_inat),
        },
        "gbif_occurrence_openapi": {
            "url": "https://techdocs.gbif.org/openapi/occurrence.json",
            "size": len(gbif_bytes),
            "sha256": sha256_bytes(gbif_bytes),
            "predicate_search_present": True,
            "page_size_limit": GBIF_PAGE_SIZE,
            "query_result_limit": GBIF_QUERY_LIMIT,
        },
        "gbif_direct_inaturalist_dataset": {
            "url": "https://api.gbif.org/v1/dataset/{}".format(GBIF_INAT_DATASET),
            "size": len(dataset_bytes),
            "sha256": sha256_bytes(dataset_bytes),
            "dataset_key": dataset.get("key"),
            "title": dataset.get("title"),
            "doi": dataset.get("doi"),
            "license": dataset.get("license"),
            "modified": dataset.get("modified"),
        },
        "policy_urls": [
            "https://www.inaturalist.org/pages/api+recommended+practices",
            "https://help.inaturalist.org/en/support/solutions/articles/151000169938-what-is-geoprivacy-what-does-it-mean-for-an-observation-to-be-obscured-",
            "https://help.inaturalist.org/en/support/solutions/articles/151000175695-what-are-licenses-how-can-i-update-the-licenses-on-my-content-",
            "https://techdocs.gbif.org/en/openapi/v1/occurrence",
            "https://www.gbif.org/terms",
            "https://www.gbif.org/citation-guidelines",
        ],
    }


def source_contract(snapshot_cutoff, docs, target_audit, counts):
    return {
        "schema_version": 1,
        "batch": "B023",
        "task": "T086",
        "evaluation": "E125",
        "generated_at": utc_now(),
        "snapshot_cutoff_utc": snapshot_cutoff,
        "scope": {
            "labels": "core20 only",
            "sources": ["iNaturalist", "GBIF excluding the direct iNaturalist dataset"],
            "geographic_acquisition": "global; no state, district, neighborhood, target-neighborhood, or distance exclusion",
            "interpretation": "public external-occurrence prior; not external-data-free geographic generalization",
        },
        "documentation": docs,
        "inaturalist": {
            "endpoint": "https://api.inaturalist.org/v1/observations",
            "fixed_parameters": {
                "quality_grade": "research", "geo": "true", "geoprivacy": "open",
                "obscuration": "none",
                "license": list(INAT_LICENSES), "created_d2": snapshot_cutoff,
                "order_by": "id", "order": "asc", "per_page": INAT_PAGE_SIZE,
            },
            "pagination": "monotone id_above; each next page uses the maximum prior id; page IDs strictly increase",
            "rate_limit": "one serialized request; >=1.1 seconds between calls; retry 429/5xx with bounded backoff; stay below 60/minute and 10,000/day",
            "public_coordinate_postconditions": [
                "quality_grade == research", "license_code in cc0/cc-by/cc-by-nc",
                "obscuration query == none",
                "obscured is false", "private_geojson is null",
                "geoprivacy is null or open", "finite public geojson Point coordinates",
            ],
            "license_exclusions": "unlicensed, ND, SA, or otherwise unrecognized observation licenses are ineligible and ledgered; photo/media licenses are irrelevant because no media are acquired",
        },
        "gbif": {
            "endpoint": "https://api.gbif.org/v1/occurrence/search/predicate",
            "fixed_predicates": [
                "TAXON_KEY equals resolved accepted key", "HAS_COORDINATE equals true",
                "HAS_GEOSPATIAL_ISSUE equals false", "OCCURRENCE_STATUS equals PRESENT",
                "LAST_INTERPRETED <= {}".format(snapshot_cutoff[:10]),
                "NOT DATASET_KEY == {}".format(GBIF_INAT_DATASET),
            ],
            "pagination": "offset/limit with page size <=300 and offset+limit <=100000; initial and terminal count equality plus exact unique-key closure required",
            "query_limit_guard": "every per-species global dry count must be <=100000; otherwise stop for a registered GBIF download rather than partition around the cap",
            "rate_limit": "one serialized request; >=0.2 seconds between calls; bounded 429/5xx backoff",
            "allowed_dataset_licenses": list(GBIF_LICENSES),
            "privacy_postconditions": "finite public decimal coordinates; direct iNaturalist dataset absent; nonempty informationWithheld/dataGeneralizations/accessRights are ledgered and excluded if coordinate privacy/generalization is indicated; ambiguity blocks",
        },
        "deduplication": {
            "precedence": [
                "exclude direct iNaturalist GBIF dataset in the server-side predicate before retrieval",
                "prefer the live iNaturalist row when any GBIF identifier/reference parses to the same iNaturalist observation ID",
                "collapse exact normalized stable URI/UUID/occurrenceID matches across or within sources",
                "collapse exact taxon+canonical-numeric-coordinate+event-instant matches; date-only matches additionally require the exact normalized recorder identity",
                "remove exact unlabeled target-coordinate matches using the frozen coordinate digest; labels and split roles are not consulted",
            ],
            "numeric_coordinate_semantics": "Decimal canonicalization only; no rounding, neighborhood, state, or distance buffer",
            "retained_geography": "legitimate Karnataka, Rajasthan, India, and target-neighborhood observations remain after exact rules",
        },
        "target_identity": target_audit,
        "planned_destinations": {
            "raw_root": str(RAW_ROOT / "raw_snapshot"),
            "curated_root": str(RAW_ROOT / "curated_snapshot"),
            "manifest_root": str(RAW_ROOT / "manifests"),
            "result_root": str(RESULT_ROOT),
            "create_only": True,
            "raw_root_absent_at_contract": not RAW_ROOT.exists(),
            "result_root_absent_at_contract": not RESULT_ROOT.exists(),
        },
        "required_raw_fields": {
            "inaturalist": [
                "id", "uuid", "uri", "taxon", "quality_grade", "license_code", "geoprivacy",
                "obscured", "private_geojson", "geojson", "location", "positional_accuracy",
                "observed_on", "time_observed_at", "created_at", "updated_at",
            ],
            "gbif": [
                "key", "datasetKey", "occurrenceID", "catalogNumber", "recordNumber", "references",
                "taxonKey", "acceptedTaxonKey", "scientificName", "decimalLatitude", "decimalLongitude",
                "coordinateUncertaintyInMeters", "eventDate", "year", "month", "day", "basisOfRecord",
                "occurrenceStatus", "license", "rightsHolder", "recordedBy", "publishingOrgKey",
                "lastInterpreted", "issues", "informationWithheld", "dataGeneralizations", "accessRights",
            ],
        },
        "dry_run": {
            "taxa": 20,
            "regions": [region[0] for region in REGIONS],
            "maximum_gbif_species_count": max(row["gbif_noninat_global"] for row in counts),
            "total_inaturalist": sum(row["inat_global"] for row in counts),
            "total_gbif_noninat": sum(row["gbif_noninat_global"] for row in counts),
            "total_combined_pre_dedup": sum(row["combined_global"] for row in counts),
            "expected_inaturalist_pages": sum(row["inat_pages_expected"] for row in counts),
            "expected_gbif_pages": sum(row["gbif_pages_expected"] for row in counts),
        },
        "stop_conditions": [
            "taxonomy no longer exact/accepted or any target split hash differs",
            "any GBIF per-species count exceeds the public search cap or registered/authenticated export is required",
            "license or coordinate privacy is absent, changed, unrecognized, or ambiguous",
            "pagination count/set is non-reproducible; source mutates during acquisition; duplicate leakage remains",
            "destination collision, Git divergence, controller overlap, disk >85%, cap violation, or two systemic failures",
        ],
    }


def write_outputs(attempt, final, contract, taxa, counts, target_audit, ledger):
    attempt.mkdir(parents=True, exist_ok=False)
    write_json(attempt / "source_contract.json", contract)
    write_json(attempt / "dry_run_counts.json", {"rows": counts, "summary": contract["dry_run"]})
    write_json(attempt / "target_identity_audit.json", target_audit)
    write_json(attempt / "request_response_ledger.json", {"requests": ledger})
    taxonomy_fields = list(taxa[0].keys())
    with open(str(attempt / "taxonomy.csv"), "x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=taxonomy_fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(taxa)
    count_fields = list(counts[0].keys())
    with open(str(attempt / "dry_run_counts.csv"), "x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=count_fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(counts)
    readme = """# B023 T086 source contract

This create-only bundle freezes the current public-source contract before any
occurrence page is acquired. It contains exact taxonomy resolution, strict
license/privacy predicates, server-side exclusion of GBIF's direct iNaturalist
dataset, target split/hash and unlabeled exact-coordinate identity, current dry
counts, paging limits, request/response hashes, and hard stop conditions.

The acquisition is global. Karnataka, Rajasthan, and target neighborhoods are
not excluded. Results must be described as a public external-occurrence prior,
not external-data-free geographic generalization.
"""
    with open(str(attempt / "README.md"), "x", encoding="utf-8") as handle:
        handle.write(readme)
    files = []
    for path in sorted(attempt.iterdir()):
        files.append({"name": path.name, "size": path.stat().st_size, "sha256": sha256_file(path)})
    manifest = {
        "schema_version": 1,
        "batch": "B023",
        "task": "T086",
        "evaluation": "E125",
        "status": "PASS",
        "files": files,
        "file_count_excluding_manifest": len(files),
        "request_count": len(ledger),
        "raw_occurrence_pages_acquired": 0,
        "worker_submitted": False,
        "gcs_operation": False,
    }
    write_json(attempt / "manifest.json", manifest)
    if final.exists():
        raise RuntimeError("T086 final destination collision")
    os.rename(str(attempt), str(final))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--attempt", type=Path, required=True)
    parser.add_argument("--contact", required=True)
    parser.add_argument("--snapshot-cutoff", required=True)
    parser.add_argument("--inat-delay", type=float, default=1.1)
    parser.add_argument("--gbif-delay", type=float, default=0.2)
    parser.add_argument("--privacy-correction", action="store_true")
    args = parser.parse_args()
    if args.output.exists() or args.attempt.exists():
        raise RuntimeError("T086 output/attempt collision")
    if args.privacy_correction:
        expected_output = REPO / "analysis_outputs/location_prior_external_20260818/t086_source_contract_obscuration_none"
        original_root = REPO / "analysis_outputs/location_prior_external_20260818/t086_source_contract"
        failed_attempt = RAW_ROOT / "attempts/t087_raw_39652365"
        if args.output != expected_output or not original_root.is_dir():
            raise RuntimeError("privacy correction path/original contract mismatch")
        if not failed_attempt.is_dir() or (RAW_ROOT / "raw_snapshot").exists() or RESULT_ROOT.exists():
            raise RuntimeError("privacy correction failed-attempt/final-root guard")
        if sha256_file(original_root / "source_contract.json") != "e20f58055e50a9bb8c888f711ff3b0e856198a875c097d5dafb65f3bd1593a51":
            raise RuntimeError("original source contract drift")
        client = ApiClient(
            "SpeciesMapping-location-prior/1.0 research-contact={}".format(args.contact),
            args.inat_delay, args.gbif_delay,
        )
        correction = validate_privacy_correction(client)
        original_contract = json.load(open(str(original_root / "source_contract.json"), encoding="utf-8"))
        original_rows = json.load(open(str(original_root / "dry_run_counts.json"), encoding="utf-8"))["rows"]
        taxa = list(csv.DictReader(open(str(original_root / "taxonomy.csv"), encoding="utf-8")))
        target_audit = json.load(open(str(original_root / "target_identity_audit.json"), encoding="utf-8"))
        counts = corrected_dry_counts(client, original_rows, args.snapshot_cutoff)
        docs = dict(original_contract["documentation"])
        docs["inaturalist_openapi"] = correction["swagger"]
        contract = source_contract(args.snapshot_cutoff, docs, target_audit, counts)
        contract["schema_version"] = 2
        contract["correction"] = {
            "supersedes_for_t087": "t086_source_contract",
            "original_source_contract_sha256": "e20f58055e50a9bb8c888f711ff3b0e856198a875c097d5dafb65f3bd1593a51",
            "reason": "geoprivacy=open does not exclude automatic taxon obscuration",
            "only_query_change": "add obscuration=none to every iNaturalist request",
            "trigger_observation": correction["trigger_observation"],
            "reused_without_network": ["taxonomy", "GBIF counts/predicates", "target identity audit", "GBIF documentation"],
            "new_request_count": len(client.ledger),
            "old_iNaturalist_pages_reusable": False,
            "old_GBIF_pages_reusable": True,
        }
        contract["planned_destinations"].update({
            "raw_root_absent_at_contract": False,
            "raw_final_absent_at_contract": True,
            "preserved_failed_attempt": str(failed_attempt),
        })
        write_outputs(args.attempt, args.output, contract, taxa, counts, target_audit, client.ledger)
        print(json.dumps({
            "status": "PASS", "output": str(args.output), "requests": len(client.ledger),
            "dry_run": contract["dry_run"], "privacy_correction": True,
        }, indent=2, sort_keys=True))
        return
    if RAW_ROOT.exists() or RESULT_ROOT.exists():
        raise RuntimeError("B023 data/result root collision before T086")
    preliminary = json.load(open(str(PRELIMINARY), encoding="utf-8"))
    preliminary_rows = preliminary["rows"]
    if len(preliminary_rows) != 20:
        raise RuntimeError("preliminary core20 closure failed")
    client = ApiClient(
        "SpeciesMapping-location-prior/1.0 research-contact={}".format(args.contact),
        args.inat_delay,
        args.gbif_delay,
    )
    docs = validate_documentation(client)
    taxa = resolve_taxa(client, preliminary_rows)
    target_audit = target_identity_audit({row["dataset_species_id"] for row in taxa})
    counts = dry_counts(client, taxa, args.snapshot_cutoff)
    contract = source_contract(args.snapshot_cutoff, docs, target_audit, counts)
    write_outputs(args.attempt, args.output, contract, taxa, counts, target_audit, client.ledger)
    print(json.dumps({
        "status": "PASS", "output": str(args.output), "requests": len(client.ledger),
        "dry_run": contract["dry_run"],
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

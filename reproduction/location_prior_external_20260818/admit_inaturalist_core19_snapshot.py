#!/usr/bin/env python3
"""Admit the preserved August-20 iNaturalist extraction for B026/T106/E146.

This program performs no network request.  It independently reads and hashes all
210 preserved T104 archive shards and all 20 extraction files twice, requires
the two replay identities to agree, and promotes a create-only raw snapshot that
contains only the 19 positive-support species.  Saraca asoca remains preserved
in T104 and is represented only by an explicit exclusion ledger.
"""

import argparse
import hashlib
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path


DATA_ROOT = Path("/scratch/groups/dlobell/siddsach/data/speciesmapping_location_prior_20260818")
T104_ATTEMPT = DATA_ROOT / "attempts/t104_weekly_archive_39975356"
DEFAULT_ATTEMPT = DATA_ROOT / "attempts/t106_inaturalist_core19_40181464"
FINAL_RAW = DATA_ROOT / "raw_snapshot"
RESULT_ROOT = Path("/scratch/groups/dlobell/siddsach/data/agroforestree_outputs/location_prior_external_20260818")
ARCHIVE_MANIFEST_SHA256 = "e183df9618758dd1908474fc13e85ed2c2efde32d40c47563c372c258d432a21"
ARCHIVE_SHA256 = "b0e8c39f3c02698e3d21d0c0321bf15ff1ed0767a949d9f163a656c4f74bacd7"
POINTER_SHA256 = "78c9ad512646832bc9f38e520cbc73ae6ebd14aa88b93b36b17594037323ad89"
INAT_CONTRACT_SHA256 = "9d9beda224d850d2d73783fdaa486040a37a7cb92b46faf7fe576f4c7459ef71"
SARACA_ID = 78
SARACA_LABEL = "Saraca asoca"
EXPECTED_ARCHIVE_BYTES = 28145674704
EXPECTED_ELIGIBLE_CORE20 = 78856


def utc_now():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def sha256_file(path):
    digest = hashlib.sha256()
    with open(str(path), "rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(value):
    return hashlib.sha256(value).hexdigest()


def canonical_json(payload):
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8") + b"\n"


def write_bytes_exclusive(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(str(path), "xb") as handle:
        handle.write(value)


def write_json_exclusive(path, payload):
    write_bytes_exclusive(path, json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False).encode("utf-8") + b"\n")


def copy_exclusive(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with open(str(source), "rb") as reader, open(str(destination), "xb") as writer:
        for chunk in iter(lambda: reader.read(8 * 1024 * 1024), b""):
            writer.write(chunk)
    if destination.stat().st_size != source.stat().st_size or sha256_file(destination) != sha256_file(source):
        raise RuntimeError("create-only copy mismatch: {}".format(source))


def read_json(path):
    with open(str(path), encoding="utf-8") as handle:
        return json.load(handle)


def disk_gate(path):
    usage = shutil.disk_usage(str(path))
    stat = os.statvfs(str(path))
    disk = float(usage.used) / float(usage.total)
    inodes = 1.0 - float(stat.f_favail) / float(stat.f_files)
    if disk >= 0.85 or inodes >= 0.85:
        raise RuntimeError("B026 disk/inode stop gate")
    return {"disk_used_fraction": disk, "inode_used_fraction": inodes}


def label_digest(species):
    payload = "".join("{:03d}|{}\n".format(int(row["dataset_species_id"]), row["target_label"])
                      for row in sorted(species, key=lambda item: int(item["dataset_species_id"])))
    return sha256_bytes(payload.encode("utf-8"))


def replay_preserved(pass_number, source_attempt=T104_ATTEMPT):
    manifest_path = source_attempt / "archive/archive_range_manifest.json"
    pointer_path = source_attempt / "inaturalist_archive/extraction_pointer.json"
    if sha256_file(manifest_path) != ARCHIVE_MANIFEST_SHA256:
        raise RuntimeError("T104 archive manifest drift")
    if sha256_file(pointer_path) != POINTER_SHA256:
        raise RuntimeError("T104 extraction pointer drift")
    manifest = read_json(manifest_path)
    pointer = read_json(pointer_path)
    ranges = sorted(manifest.get("ranges") or [], key=lambda row: int(row["range_index"]))
    if (manifest.get("status") != "PASS" or len(ranges) != 210
            or len(ranges) - int(manifest.get("new_range_shards", -1)) != 106
            or manifest.get("historical_august_13_inaturalist_shards_reused") != 0):
        raise RuntimeError("T104 range provenance closure drift")
    expected_start = 0
    archive_digest = hashlib.sha256()
    range_rows = []
    for row in ranges:
        start, end = int(row["start"]), int(row["end"])
        if start != expected_start or end < start:
            raise RuntimeError("T104 range continuity drift")
        path = source_attempt / row["relative_path"]
        digest = hashlib.sha256()
        size = 0
        with open(str(path), "rb") as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
                archive_digest.update(chunk)
                size += len(chunk)
        if size != end - start + 1 or size != int(row["response_bytes"]) or digest.hexdigest() != row["sha256"]:
            raise RuntimeError("T104 range identity drift")
        range_rows.append({"range_index": int(row["range_index"]), "size": size, "sha256": digest.hexdigest()})
        expected_start = end + 1
    if expected_start != EXPECTED_ARCHIVE_BYTES or archive_digest.hexdigest() != ARCHIVE_SHA256:
        raise RuntimeError("T104 reconstructed archive identity drift")
    species_rows = []
    for row in sorted(pointer.get("species") or [], key=lambda item: int(item["dataset_species_id"])):
        path = source_attempt / row["path"]
        observed = {"size": path.stat().st_size, "sha256": sha256_file(path)}
        if observed != {"size": int(row["size"]), "sha256": row["sha256"]}:
            raise RuntimeError("T104 extraction identity drift")
        species_rows.append({
            "dataset_species_id": int(row["dataset_species_id"]), "target_label": row["target_label"],
            "archive_core20_rows": int(row["archive_core20_rows"]), "eligible_rows": int(row["eligible_rows"]),
            "information_withheld_rows": int(row["exclusions"]["information_withheld"]),
            "path": row["path"], "size": observed["size"], "sha256": observed["sha256"],
        })
    if (len(species_rows) != 20 or sum(row["eligible_rows"] for row in species_rows) != EXPECTED_ELIGIBLE_CORE20
            or pointer.get("privacy_rule") != "empty informationWithheld only"):
        raise RuntimeError("T104 extraction arithmetic/privacy drift")
    saraca = [row for row in species_rows if row["dataset_species_id"] == SARACA_ID]
    if len(saraca) != 1 or saraca[0]["target_label"] != SARACA_LABEL or saraca[0]["archive_core20_rows"] != 209 or saraca[0]["eligible_rows"] != 0 or saraca[0]["information_withheld_rows"] != 209:
        raise RuntimeError("Saraca exclusion fact drift")
    retained = [row for row in species_rows if row["dataset_species_id"] != SARACA_ID]
    if len(retained) != 19 or any(row["eligible_rows"] <= 0 for row in retained):
        raise RuntimeError("core19 positive-support closure failure")
    identity = {
        "archive_sha256": archive_digest.hexdigest(), "archive_bytes": expected_start,
        "range_identity_sha256": sha256_bytes(canonical_json(range_rows)),
        "extraction_identity_sha256": sha256_bytes(canonical_json(species_rows)),
        "core19_label_sha256": label_digest(retained), "core19_eligible_rows": sum(row["eligible_rows"] for row in retained),
    }
    return {"schema_version": 1, "batch": "B026", "task": "T106", "evaluation": "E146",
            "status": "PASS", "pass_number": pass_number, "completed_at": utc_now(), "identity": identity,
            "ranges": range_rows, "species": species_rows}


def file_record(path, root):
    return {"path": str(path.relative_to(root)), "size": path.stat().st_size, "sha256": sha256_file(path)}


def verify_manifest(root, manifest):
    expected = {row["path"]: row for row in manifest["files"]}
    actual = {str(path.relative_to(root)): path for path in root.rglob("*") if path.is_file() and path.name != "manifest.json"}
    if set(expected) != set(actual):
        raise RuntimeError("B026 raw exact file-set mismatch")
    for name, row in expected.items():
        if actual[name].stat().st_size != row["size"] or sha256_file(actual[name]) != row["sha256"]:
            raise RuntimeError("B026 raw file identity drift: {}".format(name))


def build_snapshot(attempt, final, code_commit, first, second,
                   source_attempt=T104_ATTEMPT, result_root_guard=RESULT_ROOT):
    if first["identity"] != second["identity"]:
        raise RuntimeError("B026 independent replay mismatch")
    stage = attempt / "raw_stage"
    if stage.exists() or final.exists() or result_root_guard.exists():
        raise RuntimeError("B026 create-only destination collision")
    stage.mkdir(parents=True, exist_ok=False)
    original_pointer = read_json(source_attempt / "inaturalist_archive/extraction_pointer.json")
    retained = [row for row in original_pointer["species"] if int(row["dataset_species_id"]) != SARACA_ID]
    core19_digest = label_digest(retained)
    pointer = dict(original_pointer)
    pointer.update({"schema_version": 3, "batch": "B026", "task": "T106", "evaluation": "E146",
                    "source_pointer_sha256": POINTER_SHA256, "estimand": "core19", "core19_label_sha256": core19_digest,
                    "eligible_rows": sum(int(row["eligible_rows"]) for row in retained), "species": retained})
    write_json_exclusive(stage / "inaturalist_archive/extraction_pointer.json", pointer)
    for row in retained:
        copy_exclusive(source_attempt / row["path"], stage / row["path"])
    write_json_exclusive(stage / "replay/pass_001.json", first)
    write_json_exclusive(stage / "replay/pass_002.json", second)
    exclusion = {
        "schema_version": 1, "batch": "B026", "task": "T106", "evaluation": "E146", "status": "PASS",
        "excluded_dataset_species_id": SARACA_ID, "excluded_target_label": SARACA_LABEL,
        "reason": "zero public-coordinate positive support", "archive_rows": 209,
        "nonempty_informationWithheld_rows": 209, "eligible_rows": 0,
        "withheld_rows_used": 0, "applies_to": ["training", "evaluation", "fusion", "macro_statistics", "claims"],
        "visual_core20_benchmark_modified": False,
    }
    write_json_exclusive(stage / "estimand_exclusion.json", exclusion)
    source_summary = {
        "schema_version": 4, "batch": "B026", "task": "T106", "evaluation": "E146", "status": "PASS",
        "source": "verified August-20 iNaturalist weekly archive only", "estimand": "core19",
        "core19_label_sha256": core19_digest, "species": retained,
        "inaturalist_transport": "official weekly Darwin Core archive", "inaturalist_snapshot_last_modified": "Thu, 20 Aug 2026 04:16:01 GMT",
        "inaturalist_archive_bytes": EXPECTED_ARCHIVE_BYTES, "inaturalist_archive_sha256": ARCHIVE_SHA256,
        "inaturalist_records": sum(int(row["eligible_rows"]) for row in retained),
        "gbif_records": 0, "gbif_bytes_admitted": 0, "historical_gbif_pages_reused": 0,
        "historical_august_13_inaturalist_shards_reused": 0, "historical_august_13_inaturalist_bytes_reused": 0,
        "withheld_rows_used": 0, "geographic_exclusion": None, "raw_occurrence_upload": False,
    }
    write_json_exclusive(stage / "source_summary.json", source_summary)
    write_json_exclusive(stage / "source_ledger.json", {
        "schema_version": 1, "batch": "B026", "task": "T106", "status": "PASS",
        "source_attempt": str(source_attempt), "two_pass_identity": first["identity"],
        "network_requests": 0, "gbif_files_copied": 0, "gbif_bytes_admitted": 0,
        "august_13_files_copied": 0, "privacy_rule": "empty informationWithheld only",
        "overwrite_or_delete": False, "raw_occurrence_upload": False,
    })
    readme = """# B026 T106 core19 raw occurrence snapshot\n\nThis create-only snapshot contains only the independently rehashed August-20\niNaturalist extraction for the 19 positive-support location-prior labels. Saraca\nasoca is excluded because all 209 archive rows have nonempty\ninformationWithheld. No withheld row, GBIF byte, or August-13 byte is admitted.\nThe completed visual core20 benchmark is unchanged. This is a public external-\noccurrence prior with no geographic or distance exclusion.\n"""
    write_bytes_exclusive(stage / "README.md", readme.encode("utf-8"))
    files = sorted((file_record(path, stage) for path in stage.rglob("*") if path.is_file()), key=lambda row: row["path"])
    manifest = {
        "schema_version": 4, "batch": "B026", "task": "T106", "evaluation": "E146", "status": "PASS",
        "code_commit": code_commit, "estimand": "core19", "core19_label_sha256": core19_digest,
        "files_excluding_manifest": len(files), "bytes_excluding_manifest": sum(row["size"] for row in files), "files": files,
        "source_summary_sha256": sha256_file(stage / "source_summary.json"), "archive_full_sha256": ARCHIVE_SHA256,
        "gbif_bytes_admitted": 0, "historical_gbif_pages_reused": 0,
        "historical_august_13_inaturalist_shards_reused": 0, "withheld_rows_used": 0,
        "raw_occurrence_upload": False, "overwrite_or_delete": False,
    }
    write_json_exclusive(stage / "manifest.json", manifest)
    verify_manifest(stage, manifest)
    if final.exists():
        raise RuntimeError("B026 final collision before promotion")
    os.rename(str(stage), str(final))
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempt", type=Path, default=DEFAULT_ATTEMPT)
    parser.add_argument("--final", type=Path, default=FINAL_RAW)
    parser.add_argument("--source-attempt", type=Path, default=T104_ATTEMPT)
    parser.add_argument("--result-root-guard", type=Path, default=RESULT_ROOT)
    parser.add_argument("--code-commit", required=True)
    args = parser.parse_args()
    if args.attempt.exists() or args.final.exists() or args.result_root_guard.exists():
        raise RuntimeError("B026 exact create-only path guard")
    disk_gate(args.attempt.parent)
    args.attempt.mkdir(parents=True, exist_ok=False)
    first = replay_preserved(1, args.source_attempt)
    write_json_exclusive(args.attempt / "pass_001.json", first)
    second = replay_preserved(2, args.source_attempt)
    write_json_exclusive(args.attempt / "pass_002.json", second)
    manifest = build_snapshot(args.attempt, args.final, args.code_commit, first, second,
                              args.source_attempt, args.result_root_guard)
    write_json_exclusive(args.attempt / "admission_complete.json", {
        "schema_version": 1, "batch": "B026", "task": "T106", "evaluation": "E146", "status": "PASS",
        "completed_at": utc_now(), "final_manifest_sha256": sha256_file(args.final / "manifest.json"),
        "core19_label_sha256": manifest["core19_label_sha256"], "network_requests": 0,
    })


if __name__ == "__main__":
    main()

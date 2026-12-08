#!/usr/bin/env python3
"""B029 T135: build the curated iNaturalist core19 snapshot release package.

Usage: build_package.py --source CURATED_ROOT_PARENT --out PACKAGE_PARENT [--repo-pin PIN_JSON]

CURATED_ROOT_PARENT = the B026 location-prior data root holding curated_snapshot/, raw_snapshot/, manifests/
(archived copy: Oak speciesmapping/location_prior_20260818). Writes, create-only:
  PACKAGE_PARENT/<NAME>/          curated_snapshot/ (byte-identical B026 T088 files), provenance/, licence_attribution.csv,
                                  licence_summary.json, README.md, zenodo_metadata.json, SHA256SUMS
  PACKAGE_PARENT/<NAME>.zip       deterministic zip of that folder (fixed timestamps, sorted entries)
  PACKAGE_PARENT/zenodo_metadata.json
and the repository pin (zip size/SHA256, curated manifest SHA256, DOI/URL placeholders) at --repo-pin.
Standard library only. Reads nothing from the network.
"""
import argparse, csv, hashlib, json, os, shutil, sys, zipfile
from collections import Counter
from pathlib import Path

NAME = "inaturalist_core19_curated_snapshot_20260820_v1"
CURATED_MANIFEST_SHA256 = None  # filled from the source and checked against the B026 manifest gate below
ARCHIVE = dict(url="https://www.inaturalist.org/observations/gbif-observations-dwca.zip",
               etag='"88975b16ceabc519e13d3403565397ca-5369"', last_modified="Thu, 20 Aug 2026 04:16:01 GMT",
               bytes=28145674704, sha256="b0e8c39f3c02698e3d21d0c0321bf15ff1ed0767a949d9f163a656c4f74bacd7",
               eml_package_id="iNaturalist.observations.eml.1787004020", eml_title="iNaturalist Research-grade Observations",
               eml_archive_license="CC-BY-NC-4.0")
LICENCES = {"https://creativecommons.org/publicdomain/zero/1.0/": ("CC0-1.0", False),
            "https://creativecommons.org/licenses/by/4.0/": ("CC-BY-4.0", False),
            "https://creativecommons.org/licenses/by-nc/4.0/": ("CC-BY-NC-4.0", True)}
PROVENANCE = ["raw_snapshot/README.md", "raw_snapshot/manifest.json", "raw_snapshot/source_summary.json",
              "raw_snapshot/estimand_exclusion.json", "raw_snapshot/source_ledger.json",
              "raw_snapshot/inaturalist_archive/extraction_pointer.json", "manifests/label_mapping.csv"]
ZIP_TIME = (2026, 8, 20, 0, 0, 0)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def verify_curated(cur):
    m = json.load(open(cur / "manifest.json"))
    if (m.get("status") != "PASS" or m.get("batch") != "B026" or m.get("estimand") != "core19"
            or m.get("geographic_exclusion") is not False):
        raise SystemExit("curated manifest gate failed")
    names = {p.name for p in cur.iterdir() if p.is_file() and p.name != "manifest.json"}
    if names != {f["name"] for f in m["files"]}:
        raise SystemExit("curated file set differs from its manifest")
    for f in m["files"]:
        p = cur / f["name"]
        if p.stat().st_size != f["size"] or sha256(p) != f["sha256"]:
            raise SystemExit(f"curated file drift: {f['name']}")
    return m


def licence_table(src, curated_csv, out_csv):
    raw = {}
    for p in sorted((src / "raw_snapshot/inaturalist_archive/extractions/run_001").glob("species_*.csv")):
        for r in csv.DictReader(open(p, encoding="utf-8")):
            raw[r["id"]] = r
    rows, counts, flags = [], Counter(), Counter()
    fields = ["occurrence_uid", "inaturalist_observation_id", "observation_url", "target_label", "event_date",
              "license_code", "license_url", "non_commercial", "redistributable", "attribution", "rights_holder",
              "recorded_by", "recorded_by_id", "inaturalist_login", "flag"]
    for c in csv.DictReader(open(curated_csv, encoding="utf-8")):
        r = raw.get(c["source_id"])
        if r is None:
            raise SystemExit(f"curated record without raw row: {c['occurrence_uid']}")
        lic = c["license"]
        code, nc = LICENCES.get(lic, ("UNKNOWN", None))
        if r["license"].strip().rstrip("/") != lic.rstrip("/"):
            raise SystemExit(f"licence mismatch raw vs curated: {c['occurrence_uid']}")
        holder = (r.get("rightsHolder") or "").strip() or (r.get("recordedBy") or "").strip() or (r.get("inaturalistLogin") or "").strip()
        flag = []
        if code == "UNKNOWN":
            flag.append("NOT_REDISTRIBUTABLE_unknown_licence")
        if nc:
            flag.append("NON_COMMERCIAL")
        if not holder and code != "CC0-1.0":
            flag.append("NO_ATTRIBUTION_NAME")
        url = (r.get("references") or "").strip() or f"https://www.inaturalist.org/observations/{c['source_id']}"
        rows.append(dict(occurrence_uid=c["occurrence_uid"], inaturalist_observation_id=c["source_id"], observation_url=url,
                         target_label=c["target_label"], event_date=c["event_date"], license_code=code, license_url=lic,
                         non_commercial=int(bool(nc)), redistributable=int(code != "UNKNOWN"),
                         attribution=(f"{holder}, iNaturalist observation {c['source_id']} ({code})" if holder
                                      else f"iNaturalist observation {c['source_id']} ({code})"),
                         rights_holder=(r.get("rightsHolder") or "").strip(), recorded_by=(r.get("recordedBy") or "").strip(),
                         recorded_by_id=(r.get("recordedByID") or "").strip(), inaturalist_login=(r.get("inaturalistLogin") or "").strip(),
                         flag=";".join(flag)))
        counts[code] += 1
        for f in flag:
            flags[f] += 1
    with open(out_csv, "x", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    by_species = Counter((r["target_label"], r["license_code"]) for r in rows)
    return dict(records=len(rows), by_licence=dict(counts), flags=dict(flags),
                distinct_rights_holders=len({r["rights_holder"] or r["recorded_by"] for r in rows}),
                by_species_licence={f"{s}|{l}": n for (s, l), n in sorted(by_species.items())})


def readme(cm, summ, lic, cur_manifest_sha, counts, st):
    sp = "\n".join(f"| {s} | {n:,} |" for s, n in sorted(counts.items(), key=lambda x: -x[1]))
    nc = lic["by_licence"].get("CC-BY-NC-4.0", 0)
    return f"""# iNaturalist core19 curated occurrence snapshot (2026-08-20), SpeciesMapping location priors

This package holds the iNaturalist occurrence records that were used to train the SpeciesMapping external location
priors: SINR and SatCLIP-BioCLIP, in their external-frozen and external-then-target routes (B026). It contains
{summ['curated_records']:,} research-grade observations of 19 tree species ("core19").

**Why it is published.** The iNaturalist weekly Darwin Core archive URL always serves the latest weekly export, so
the 2026-08-20 snapshot cannot be downloaded again from the source. This package is the exact curated subset that
was actually used. The files are byte-identical to the B026 T088 curated snapshot; `curated_snapshot/manifest.json`
has SHA256 `{cur_manifest_sha}`.

## Provenance

- **Source archive:** iNaturalist weekly Darwin Core archive "{ARCHIVE['eml_title']}"
  - URL: {ARCHIVE['url']} (serves the latest export, not this one)
  - EML package `{ARCHIVE['eml_package_id']}`; ETag `{ARCHIVE['etag']}`; Last-Modified {ARCHIVE['last_modified']}
  - {ARCHIVE['bytes']:,} bytes; SHA256 `{ARCHIVE['sha256']}`
  - The archive-level licence in the EML is {ARCHIVE['eml_archive_license']}. Every record also carries its own licence.
- **Extraction:** `provenance/raw_snapshot/inaturalist_archive/extraction_pointer.json`.
  - All archive members were streamed with full CRC/SHA256 checks; 164,198,939 rows were scanned.
  - Rows were matched to the 20 core20 iNaturalist taxon IDs (taxonomy in the SpeciesMapping repository,
    `analysis_outputs/location_prior_external_20260818/t086_source_contract_obscuration_none/taxonomy.csv`):
    81,275 rows, of which 81,066 are core19.
- **Eligibility filters**, applied in this order (`choose_exclusion`, `acquire_weekly_archive_snapshot.py`):
  1. Privacy: rows with a non-empty `informationWithheld` are excluded. These are observations with
     obscured or withheld coordinates. 2,210 core19 rows were excluded this way.
  2. Licence must be CC0-1.0, CC-BY-4.0 or CC-BY-NC-4.0 (0 rows failed).
  3. Coordinates must be finite and in range (0 rows failed).
  4. The record must have both `id` and `occurrenceID` (0 rows failed).
- **Saraca asoca excluded.** All 209 of its archive rows have a non-empty `informationWithheld`, so it has no
  public-coordinate support (`provenance/raw_snapshot/estimand_exclusion.json`). The estimand is therefore core19.
- **Raw snapshot:** 78,856 eligible rows in 19 per-species files (`provenance/raw_snapshot/manifest.json`, SHA256
  `83318fbb...`).
- **Curation** (B026 T088, code commit `{summ['code_commit']}`):
  - Taxonomy, licence, privacy, coordinate and identity checks were re-run.
  - Exact deduplication: stable identifiers first, then exact taxon/coordinate/event instant, then exact
    taxon/coordinate/date/recorder. This removed 432 records (395 + 37), listed in `curated_snapshot/exclusions.csv`
    (`deduplication.csv` is the same ledger).
  - Rule: remove records at the exact (unlabelled) coordinates of the 16,414 target pixels. 0 records matched.
  - No geographic, neighbourhood or distance exclusion. 511 records share a 10 km cell with target data and are kept.
  - Target labels and split roles were never read.
- **Spatial support:** sinusoidal equal-area 1 km and 10 km cells (`spatial_support.csv`); temporal support in
  `temporal_support.csv`.

## Counts

- Records: {summ['curated_records']:,}.
- In India: {st['india']:,}. In Karnataka: {st['karnataka']:,}. In Rajasthan: {st['rajasthan']:,}.
- Event dates run from {st['date_min']} to {st['date_max']}.

| Species | Records |
|---|---|
{sp}

## Licences and attribution

Every record keeps its own iNaturalist licence:

| Licence | Records |
|---|---|
| CC-BY-NC-4.0 | {lic['by_licence'].get('CC-BY-NC-4.0', 0):,} |
| CC-BY-4.0 | {lic['by_licence'].get('CC-BY-4.0', 0):,} |
| CC0-1.0 | {lic['by_licence'].get('CC0-1.0', 0):,} |
| other or unknown | {lic['by_licence'].get('UNKNOWN', 0):,} |

- `licence_attribution.csv` lists one row per record: observation URL, licence code and URL, rights holder, observer
  name, ORCID or login, a ready-made attribution string, and flags.
- `NON_COMMERCIAL` flags the {nc:,} CC-BY-NC records.
- `NOT_REDISTRIBUTABLE_*` would flag any record without one of the three licences. There are
  {lic['flags'].get('NOT_REDISTRIBUTABLE_unknown_licence', 0)} such records.
- The records come from {lic['distinct_rights_holders']:,} distinct rights holders/observers.
- Because most records are CC-BY-NC, the compilation as a whole can only be reused non-commercially.
  - Commercial users must keep only the CC0 and CC-BY rows (`non_commercial == 0`).
  - Every reuse must keep attribution for each CC-BY and CC-BY-NC record.
- Please also cite iNaturalist and the GBIF-mediated "iNaturalist Research-grade Observations" dataset.

## Files

- `curated_snapshot/`: the B026 T088 files, unchanged.
  - `curated_occurrences.csv` is the training input.
  - Also: `manifest.json`, `curation_summary.json`, `exclusions.csv`, `deduplication.csv`, `spatial_support.csv`,
    `temporal_support.csv`, `privacy_value_audit.json`, `target_identity_audit.json`, `README.md`.
  - `target_identity_audit.json` records the SHA256 of the target split files and contains machine-specific paths
    from the original run.
- `provenance/`: raw-snapshot manifest, source summary, Saraca exclusion, source ledger, archive extraction pointer,
  and the core19 label mapping.
- `licence_attribution.csv` and `licence_summary.json`.
- `SHA256SUMS`: SHA256 of every file in the package.

## Use in SpeciesMapping

`reproduction/location_prior_external_20260818/fetch_curated_snapshot.py` downloads the package zip from its DOI,
checks the pinned zip SHA256 and every file, and places `curated_snapshot/` where the B026 manifest builder
(`prepare_training_manifests.py`) expects it. `reproduce_core19.py full` uses this route by default. The original
archive-replay route is kept for holders of the archived raw snapshot.
"""


def zenodo(summ, lic):
    return {"metadata": {
        "upload_type": "dataset",
        "title": "iNaturalist core19 curated occurrence snapshot (2026-08-20) used to train SpeciesMapping location priors",
        "creators": [{"name": "Sachdeva, Siddharth", "affiliation": "Stanford University",
                      "orcid": "0000-0000-0000-0000 (placeholder)"}],
        "description": (
            f"{summ['curated_records']:,} research-grade iNaturalist occurrence records of 19 tree species (core19), "
            "curated from the iNaturalist weekly Darwin Core archive published 2026-08-20 (SHA256 "
            f"{ARCHIVE['sha256']}). Used to train the SINR and SatCLIP-BioCLIP external location priors in the SpeciesMapping "
            "agroforestry tree-species benchmark (Karnataka and Rajasthan, India). Rows with non-empty informationWithheld "
            "(obscured/private coordinates) are excluded; Saraca asoca is excluded (no public-coordinate records); exact "
            "duplicates removed (432). Each record keeps its iNaturalist licence (CC0, CC-BY 4.0 or CC-BY-NC 4.0); a "
            "per-record licence and attribution table is included. Byte-identical to the snapshot used for training; "
            "see README.md for full provenance."),
        "access_right": "open",
        "license": "cc-by-nc-4.0",
        "keywords": ["iNaturalist", "species occurrence", "location prior", "tree species", "agroforestry", "India",
                     "SINR", "SatCLIP", "Darwin Core"],
        "version": "1.0",
        "publication_date": "YYYY-MM-DD (placeholder: set on upload)",
        "related_identifiers": [
            {"relation": "isDerivedFrom", "identifier": ARCHIVE["url"], "resource_type": "dataset",
             "note": f"iNaturalist weekly DwC-A, ETag {ARCHIVE['etag']}, SHA256 {ARCHIVE['sha256']}"},
            {"relation": "isDerivedFrom", "identifier": "10.15468/ab3s5x", "scheme": "doi", "resource_type": "dataset",
             "note": "GBIF dataset 'iNaturalist Research-grade Observations' (verify DOI before upload)"},
            {"relation": "isSupplementTo", "identifier": "https://github.com/siddsach/SpeciesMapping", "scheme": "url",
             "resource_type": "software"},
            {"relation": "isSupplementTo", "identifier": "https://source.coop/planet/agroforestry-tree-species-identification-india",
             "scheme": "url", "resource_type": "dataset"}],
        "notes": ("Licence suggestion: CC-BY-NC-4.0 for the compilation, because "
                  f"{lic['by_licence'].get('CC-BY-NC-4.0', 0):,} of {lic['records']:,} records are CC-BY-NC 4.0; per-record "
                  "licences in licence_attribution.csv govern reuse of individual records. Attribution required for "
                  "CC-BY and CC-BY-NC records.")}}


def write_zip(folder, zpath):
    files = sorted(p for p in folder.rglob("*") if p.is_file())
    with zipfile.ZipFile(zpath, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in files:
            zi = zipfile.ZipInfo(f"{folder.name}/{p.relative_to(folder).as_posix()}", date_time=ZIP_TIME)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            z.writestr(zi, p.read_bytes(), compresslevel=9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--repo-pin", type=Path, default=Path(__file__).with_name("package_pin.json"))
    a = ap.parse_args()
    cur = a.source / "curated_snapshot"
    cm = verify_curated(cur)
    cur_manifest_sha = sha256(cur / "manifest.json")
    pkg = a.out / NAME
    zpath = a.out / f"{NAME}.zip"
    if pkg.exists() or zpath.exists():
        raise SystemExit("create-only: package already exists")
    (pkg / "curated_snapshot").mkdir(parents=True)
    for p in sorted(cur.iterdir()):
        shutil.copyfile(p, pkg / "curated_snapshot" / p.name)
    for rel in PROVENANCE:
        dst = pkg / "provenance" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(a.source / rel, dst)
    verify_curated(pkg / "curated_snapshot")
    summ = json.load(open(cur / "curation_summary.json"))
    lic = licence_table(a.source, cur / "curated_occurrences.csv", pkg / "licence_attribution.csv")
    if lic["records"] != summ["curated_records"]:
        raise SystemExit("licence table row count != curated records")
    json.dump(lic, open(pkg / "licence_summary.json", "x"), indent=1, sort_keys=True)
    recs = list(csv.DictReader(open(cur / "curated_occurrences.csv", encoding="utf-8")))
    counts = Counter(r["target_label"] for r in recs)
    st = dict(india=sum(r["is_india"] == "1" for r in recs), karnataka=sum(r["is_karnataka"] == "1" for r in recs),
              rajasthan=sum(r["is_rajasthan"] == "1" for r in recs), date_min=min(r["event_date"] for r in recs),
              date_max=max(r["event_date"] for r in recs))
    (pkg / "README.md").write_text(readme(cm, summ, lic, cur_manifest_sha, counts, st), encoding="utf-8")
    zm = zenodo(summ, lic)
    json.dump(zm, open(pkg / "zenodo_metadata.json", "x"), indent=1)
    sums = [f"{sha256(p)}  {p.relative_to(pkg).as_posix()}" for p in sorted(pkg.rglob("*")) if p.is_file()]
    (pkg / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    write_zip(pkg, zpath)
    shutil.copyfile(pkg / "zenodo_metadata.json", a.out / "zenodo_metadata.json")
    pin = dict(name=NAME, doi="10.5281/zenodo.PLACEHOLDER",
               download_url=f"https://zenodo.org/records/PLACEHOLDER/files/{NAME}.zip?download=1",
               zip_name=zpath.name, zip_bytes=zpath.stat().st_size, zip_sha256=sha256(zpath),
               curated_manifest_sha256=cur_manifest_sha, curated_occurrences_sha256=sha256(cur / "curated_occurrences.csv"),
               sha256sums_sha256=sha256(pkg / "SHA256SUMS"), records=summ["curated_records"],
               source_archive_sha256=ARCHIVE["sha256"], status="PREPARED_NOT_UPLOADED")
    with open(a.repo_pin, "x") as h:
        json.dump(pin, h, indent=1)
        h.write("\n")
    print(json.dumps(dict(pin=pin, licences=lic["by_licence"], flags=lic["flags"]), indent=1))


if __name__ == "__main__":
    main()

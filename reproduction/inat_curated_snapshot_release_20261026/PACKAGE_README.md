# iNaturalist core19 curated occurrence snapshot (2026-08-20), SpeciesMapping location priors

This package holds the iNaturalist occurrence records that were used to train the SpeciesMapping external location
priors: SINR and SatCLIP-BioCLIP, in their external-frozen and external-then-target routes (B026). It contains
78,424 research-grade observations of 19 tree species ("core19").

**Why it is published.** The iNaturalist weekly Darwin Core archive URL always serves the latest weekly export, so
the 2026-08-20 snapshot cannot be downloaded again from the source. This package is the exact curated subset that
was actually used. The files are byte-identical to the B026 T088 curated snapshot; `curated_snapshot/manifest.json`
has SHA256 `d113b96eeee731d2e77ab8a2d0cb19c46642f8e69d20d262b9c9a9cbd863d707`.

## Provenance

- **Source archive:** iNaturalist weekly Darwin Core archive "iNaturalist Research-grade Observations"
  - URL: https://www.inaturalist.org/observations/gbif-observations-dwca.zip (serves the latest export, not this one)
  - EML package `iNaturalist.observations.eml.1787004020`; ETag `"88975b16ceabc519e13d3403565397ca-5369"`; Last-Modified Thu, 20 Aug 2026 04:16:01 GMT
  - 28,145,674,704 bytes; SHA256 `b0e8c39f3c02698e3d21d0c0321bf15ff1ed0767a949d9f163a656c4f74bacd7`
  - The archive-level licence in the EML is CC-BY-NC-4.0. Every record also carries its own licence.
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
- **Curation** (B026 T088, code commit `7ab7ec9b9d3ad74e782a382f8b3ab7b6a3aae457`):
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

- Records: 78,424.
- In India: 15,527. In Karnataka: 946. In Rajasthan: 1,276.
- Event dates run from 1960-08-10 to 2026-08-17.

| Species | Records |
|---|---|
| Morus alba | 22,405 |
| Cocos nucifera | 19,189 |
| Azadirachta indica | 7,539 |
| Mangifera indica | 7,507 |
| Ficus religiosa | 4,194 |
| Tamarindus indica | 2,847 |
| Pongamia pinnata | 2,468 |
| Tectona grandis | 2,406 |
| Ficus benghalensis | 1,780 |
| Samanea saman | 1,668 |
| Prosopis juliflora | 1,578 |
| Eucalyptus tereticornis | 1,315 |
| Vachellia nilotica | 1,092 |
| Ziziphus jujuba | 685 |
| Dalbergia sissoo | 492 |
| Aegle marmelos | 405 |
| Areca catechu | 349 |
| Prosopis cineraria | 263 |
| Ailanthus excelsa | 242 |

## Licences and attribution

Every record keeps its own iNaturalist licence:

| Licence | Records |
|---|---|
| CC-BY-NC-4.0 | 67,860 |
| CC-BY-4.0 | 7,545 |
| CC0-1.0 | 3,019 |
| other or unknown | 0 |

- `licence_attribution.csv` lists one row per record: observation URL, licence code and URL, rights holder, observer
  name, ORCID or login, a ready-made attribution string, and flags.
- `NON_COMMERCIAL` flags the 67,860 CC-BY-NC records.
- `NOT_REDISTRIBUTABLE_*` would flag any record without one of the three licences. There are
  0 such records.
- The records come from 33,034 distinct rights holders/observers.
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

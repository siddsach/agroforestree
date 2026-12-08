# B026 core19 external-occurrence location prior

The accepted scientific population is the verified 2026-08-20 iNaturalist
archive only. No GBIF byte or record with nonempty `informationWithheld` is
admitted. The location-prior estimand is exactly core19: `Saraca asoca` is
excluded from training, evaluation, fusion, macro statistics, and claims while
the completed visual core20 benchmark remains immutable.

`prepare_source_contract.py` creates the T086/E125 contract with bounded,
serialized official API metadata and count requests. It downloads no occurrence
pages. The command fails closed on taxonomy drift, target split hash drift,
license/privacy ambiguity, the GBIF 100,000-result public-search limit, or a
create-only destination collision.

The frozen acquisition includes global records and does not exclude Karnataka,
Rajasthan, or target neighborhoods. Target dedup uses exact unlabeled target
coordinates only; target test labels never influence external-data preparation.

`acquire_occurrence_snapshot.py` performs T087 after E125 is pushed/ref-equal.
It writes each raw response and provenance record create-only, validates every
record's public-coordinate/license contract before page admission, and can
resume only an exact verified partial attempt. It never uploads raw data.

`acquire_weekly_archive_snapshot.py` executes B024/T104 without mutating the
preserved failed B023/T087 attempt. It conditionally downloads the pinned
August 20 weekly Darwin Core object as 210 create-only 128 MiB range shards,
checks the exact object identity before every shard and after reconstruction,
uses bounded exponential backoff with deterministic jitter, and preserves
numbered failures and orphaned partials. It streams every ZIP member through
full SHA256/size/CRC closure while extracting only eligible core20 observation
rows. Zero August 13 iNaturalist bytes are reused. Only exact-size/full-SHA256
verified, unchanged non-mirror GBIF pages may be copied under a complete reuse
ledger; remaining pages retain the unchanged server-side dataset-key exclusion.

`curate_occurrence_snapshot.py` performs T088 only after the immutable raw
manifest passes. It reads the archive's hash-bound per-species Darwin Core CSVs
as the iNaturalist-first leg, independently revalidates taxonomy, record license,
privacy, coordinates, and stable identity, and then applies the declared
exact-dedup precedence, exact unlabeled target-coordinate removal, and spherical
sinusoidal equal-area 1 km/10 km support accounting. Regional and target-cell
membership are reporting fields and never exclusion rules. Its worker prepares
a primary attempt, builds an independent replay, requires exact byte identity,
rechecks raw immutability, and only then promotes the primary create-only root.

`prepare_training_manifests.py` performs T089 only after E127. It freezes one
byte-identical label/occurrence/cell/background/replay/target-split population
for both architectures, with deterministic dense-cell/species caps, spatial
validation cells, presence-only target-group background semantics, global to
India adaptation with non-India replay, and explicit target train/validation/
test roles.

## Portable staged reproduction

`reproduce_core19.py` is the dependency-free entry point. Copy
`config.example.json`, set its seven root variables, and use:

```bash
python3 reproduction/location_prior_external_20260818/reproduce_core19.py demo --dry-run
python3 reproduction/location_prior_external_20260818/reproduce_core19.py demo --execute
python3 reproduction/location_prior_external_20260818/reproduce_core19.py full --dry-run
python3 reproduction/location_prior_external_20260818/reproduce_core19.py full --execute
```

The demo executes non-network frozen-fixture contracts for admission, curation,
shared manifests, and the exact six architecture/route plans. The full graph
uses create-only stage roots and resumes only by verifying a PASS manifest or
an exact epoch-20 completion before skipping it. It stages the two-pass frozen
archive replay, two-pass curation, shared manifests, both architectures, all
three routes and spatial seeds, standalone compilation, validation-only frozen-
visual fusion, and the paper bundle. It resolves external checkpoint ancestry
from the preceding completion file at execution time. No command installs a
package or enables network access; model execution pins Hugging Face offline
mode and the runtime in `environment.lock.json`.

The six JSON files under `configs/` bind the identical core19 and shared-data
digests. `dependency_pins.json` pins SatCLIP/BioCLIP endpoints and weights;
`environment.lock.json` pins the 4.15 GB Apptainer image and numerical package
versions. The non-network GitHub workflow runs only standard-library contract
tests and demo/full dry plans; full numerical runs require the pinned container,
the immutable archive fixture, target splits, frozen visual predictions, and an
appropriate Sherlock GPU allocation.

## External occurrences from the published curated snapshot (B029 T135)

By default `reproduce_core19.py full` starts with `fetch_curated_snapshot.py`. It does not replay the Aug 20
iNaturalist archive, which can no longer be downloaded from its URL. The fetcher:

- obtains the curated core19 package from its DOI (pin:
  `reproduction/inat_curated_snapshot_release_20261026/package_pin.json`);
- checks the zip size/SHA256, every packaged file and the B026 curated-manifest gate;
- places a byte-identical `curated_snapshot/` for `prepare_training_manifests.py`.

Until the DOI is minted, the pin holds a placeholder. In that case, set `curated_package_local_zip` in the config to
the archived zip. To use the old archive-replay route instead, set `"external_occurrence_source": "frozen_archive"`;
that route needs `frozen_archive_attempt`.

Still to do for a fresh clone (B028 T119): `prepare_training_manifests.py` and later stages still check the original
Sherlock root paths.

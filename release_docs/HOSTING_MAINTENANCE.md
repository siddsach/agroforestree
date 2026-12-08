# Hosting, licensing and maintenance plan (DRAFT, T142, 2026-10-29)

DMLR follows the NeurIPS Evaluations & Datasets hosting guidelines: a reviewer-accessible URL, Croissant metadata (core +
minimal RAI) and a hosting/licensing/maintenance plan. Source Cooperative is not one of the platforms that generate
Croissant automatically (Harvard Dataverse, Kaggle, Hugging Face, OpenML), so this counts as self-hosting: we provide
the URL and a hand-written, validated Croissant file (`release_docs/croissant.json`, validated with mlcroissant 1.1.1,
`croissant_validation.log`). PLACEHOLDER: decide whether to also mirror on a preferred platform (e.g. Hugging Face) for
the review.

## Components, hosting and licence

| Component | Hosting | Licence / terms | Status |
|---|---|---|---|
| Public dataset (tree metadata, labels, SkySat crops, S1/S2/PlanetScope time series, manifests) | Source Cooperative, https://source.coop/planet/agroforestry-tree-species-identification-india | CC BY-NC 4.0 (release README) | public since 2026-05-05 |
| Benchmark re-exports (Earth Engine S2 with Cloud Score+, S1 GRD, release-centre table) | PLACEHOLDER (planned: Source Cooperative, same project) | PLACEHOLDER (CC BY-NC 4.0 expected; Copernicus terms apply to Sentinel data) | archived (Oak + GCS), not yet public |
| PlanetScope re-export (rows / derived features) | PLACEHOLDER | pending the Planet licence (raw rows vs derived features) | archived, not public |
| AlphaEarth embeddings (pinned npz) | PLACEHOLDER | Google Earth Engine terms; regenerable with an Earth Engine account | archived |
| Curated iNaturalist core-19 occurrence package | Zenodo, DOI PLACEHOLDER | CC BY-NC (per record licences, observers credited) | prepared, DOI not minted |
| Google Street View imagery | not redistributed; panorama ids in the public release; users hydrate with their own API key (`reproduction/b028_public_reproduction_20261021/hydrate_gsv_strict.py`) | Google Maps Platform terms | by design |
| Code and release tables | GitHub `siddsach/agroforestree` (tables: `release_tables/`) | Code: PolyForm Noncommercial 1.0.0; release tables: CC BY-NC 4.0 (`NOTICE.md`) | public repo state PLACEHOLDER |
| Full predictions, inputs and attempt logs (11 GB) | Oak + GCS (`gs://sidd_rajasthan/results/species_mapping/v3/b028_public_reproduction_20261029/`), private | - | PLACEHOLDER: public mirror for reviewers |

## Reviewer access

- Data: the Source Cooperative URL above (no login needed).
- Benchmark: PLACEHOLDER URL for the release bundle `release_tables/b028_full_20261028a_20261029{e or later}/` and code.

## Maintenance and versioning

- Maintainer: PLACEHOLDER (name, e-mail); issues via the GitHub tracker (PLACEHOLDER: repository visibility).
- Versioning: the public data release is versioned by date; the benchmark by semantic version (Croissant `version`
  1.0.0 = public data of 2026-05-05 + B028 benchmark of 2026-10-29). Every change gets a new version with change notes,
  new manifests (SHA256 per file) and an updated Croissant file; old versions stay available (create-only, never
  overwritten).
- Known pending corrections to schedule: re-keyed location ids for the 116 colliding trees in the public files (already
  fixed in the benchmark re-export); publication of the Earth Engine re-exports; Zenodo DOI for the iNaturalist package.
- Longevity: data on Source Cooperative (PLACEHOLDER: retention commitment); archival copies on Stanford Oak and Google
  Cloud Storage.

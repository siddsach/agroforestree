# Datasheet: Agroforestry tree-species identification, India (Karnataka + Rajasthan)

DRAFT for the DMLR submission (T142, 2026-10-29), following Gebru et al., "Datasheets for Datasets". Facts come from the
public release files (`README.md`, `dataset_summary.json`, `croissant.json` on Source Cooperative, release of
2026-05-05), the repository (code, audits) and the B028 release bundle
(`release_tables/b028_full_20261028a_20261030h/`). Items marked **PLACEHOLDER** must be filled by the authors.

## Motivation

- **Purpose.** To support individual-tree species identification in Indian agroforestry landscapes from multimodal data
  (street-level imagery, very-high-resolution satellite crops, satellite time series, pretrained Earth embeddings and
  location), and to benchmark how much each modality contributes, alone and in combination, under spatially blocked
  evaluation. Existing species datasets are dominated by forests and temperate cities; trees on farms and along roads in
  India are poorly represented.
- **Creators.** PLACEHOLDER (author list and affiliations; the project is run by Siddharth Sachdeva in the Lobell group,
  Stanford University).
- **Funding.** PLACEHOLDER (grants; Planet data access programme for SkySat/PlanetScope).

## Composition

- **Instances.** Individual trees, each linked to the 10 m Sentinel-2 pixel that contains it. The public release has
  23,156 trees (one per pixel) with 114 species names. The benchmark used in the paper is the 17,671-pixel core-19 pool
  (Karnataka 6,012, Rajasthan 11,659; 10,299 location groups; 202 blocks of 10 km).
- **Per instance (public release).** Tree metadata (`tree_metadata.csv`: detection geometry, crown bounding box and
  diameter, detector confidence, GSV panorama id and capture month, camera heading and distance, species label, label
  status, state, modality flags), a SkySat RGB crop (`skysat_crops/{pixel_id}_0.jpg`), Sentinel-1, Sentinel-2 and
  PlanetScope per-pixel time series (one CSV per pixel), and derived species vectors. Raw Google Street View (GSV) images
  are NOT included (panorama ids only).
- **Benchmark additions (B028).** Earth Engine re-exports of S2 and S1 (2022-2023, every acquisition; see
  Preprocessing), a PlanetScope re-export, AlphaEarth, Presto and TESSERA embeddings, frozen fold files (10 km primary;
  1/5/15 km sensitivity), shot lists for few-shot evaluation, and all predictions and tables
  (`release_tables/.../MANIFEST.csv`).
- **Labels.** Species of the tree as annotated by people on street-level imagery (`species_label`; `label_status` =
  labeled / no_tree / unlabeled; `species_all` lists all species annotated around the location). The benchmark target is
  a hard one-hot over the 19 most frequent ("core") species; pixels whose species is outside the core 19 (1,548 of
  17,671) are all-negative. Species counts in the pool range from 4,599 (Azadirachta indica) to 99 (Samanea saman);
  12 species have fewer than 500 examples (`paper_items/1_dataset_summary_per_species.csv`).
- **Sample, not a census.** Trees were found near roads covered by Street View in the selected districts (see
  Collection), so the dataset is a roadside sample of the two states, not a random sample of all trees.
- **Missing information.** 5 pool pixels have no GSV image; 5,215 public trees from a later annotation batch
  (`fresh_cvat_20260504`) have no public detection metadata; PlanetScope coverage depends on the acquisition record.
- **Relationships.** Trees share locations (several trees per sampled road location; `location_id`); the benchmark keeps
  location groups whole inside folds and blocks.
- **Recommended splits.** Frozen 10 km blocked spatial 5-fold CV with inner validation (fold files in the release
  bundle); random splits overstate accuracy because nearby trees are correlated.
- **Errors, noise, redundancy (audited in B029 T132 and the B028 SkySat check).** 116 trees carried a reused location id
  and pointed to the wrong pixel (fixed in the B029 re-export by recomputing the pixel from the tree coordinate);
  23% of audited trees have at least one automatic warning (another crown nearer the camera, detector confidence below
  0.65); 1,733 trees have less than half of their crown inside the 10 m pixel; for 12.2% of pool pixels the species of
  the tree shown in the SkySat crop (tree 0) differs from the pixel's target label (multi-species locations). Manual
  error rate: PLACEHOLDER (manual check of the T132 sample).
- **Self-contained?** No. GSV imagery must be fetched by users through Google's API from the panorama ids; satellite
  products are subject to Copernicus and Planet terms (see Distribution).
- **Confidential / sensitive data.** No names, contacts or personal identifiers are included. Precise tree coordinates
  are included and many trees stand on private farmland. GSV imagery (not redistributed) can show people, vehicles and
  houses; Google applies its own blurring.

## Collection process

- **Locations.** Sample locations in Karnataka and Rajasthan districts (`all_locations.csv`, `source` = district/city).
  PLACEHOLDER: how districts and road locations were chosen.
- **Tree detection.** Trees were detected on SkySat RGB tiles with the project's Detectron2 detector (`detectron_maskrcnn.py`)
  ("optimized_single_with_occlusion"; detector confidence >= 0.60 kept). Each detected crown gives a tree coordinate,
  bounding box, crown diameter and height estimate.
- **Linking to street view.** Each tree is linked to one Google Street View panorama (PLACEHOLDER: the panorama selection
  rule used by the collection pipeline; the released hydration code requests only that original panorama id); camera heading and
  distance to the tree were computed from the panorama and tree coordinates (recomputation matches the stored values to
  < 1 mm on all 17,941 audited trees) and an image facing the tree was taken (field of view 90 degrees). GSV capture
  months are recorded per tree (`gsv_date`).
- **Linking to Sentinel-2 pixels.** Each tree is assigned the 10 m S2 pixel containing it; the detector coordinate falls
  inside the sampled pixel for 95.7% of the non-relocated pixels (median tree-to-centre distance 4.0 m).
- **Who collected / compensation.** PLACEHOLDER (annotators, their training, compensation, ethical review if any).
- **Timeframe.** GSV captures: various years (PLACEHOLDER range from `gsv_date`); satellite time series used in the
  benchmark: calendar years 2022-2023; TESSERA embeddings: 2024 only (the only year with public coverage of these pixels).

## Annotation

- Species were annotated by people looking at the street-level image of each tree; `label_source` records the batch
  (`current_5full_release` or `fresh_cvat_20260504`, the latter exported from CVAT). PLACEHOLDER: annotation tool of the
  earlier batch. The pipeline also stored a model species prediction
  (`tree_species_prediction`, `tree_confidence`; PLACEHOLDER: which model), which is metadata, not the label.
- PLACEHOLDER: annotation guidelines, annotator expertise (botanical training?), agreement checks, and how ambiguous or
  occluded trees were handled.

## Preprocessing, cleaning, labelling

- **Sentinel-2 re-export (B029).** Google Earth Engine `COPERNICUS/S2_SR_HARMONIZED`, every acquisition in 2022-2023,
  sampled at the pixel; per-pixel Google Cloud Score+ (`GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED`, fields `cs` and
  `cs_cdf`) joined per acquisition, SCL retained; no scene-level cloud filter (the earlier export dropped scenes with
  CLOUDY_PIXEL_PERCENTAGE >= 30, which left very few clear observations in Karnataka). Benchmark features: deterministic
  semi-monthly composites (48 bins x 10 bands + NDVI + observed mask; ties broken by `cs_cdf`).
- **Sentinel-1 re-export.** Earth Engine `COPERNICUS/S1_GRD`, 2022-2023, every acquisition, point sampling at 10 m.
- **PlanetScope re-export.** Every PSScene acquisition 2022-2023 (8-band SuperDove surface reflectance where available,
  else 4-band) with UDM2 clear masks; semi-monthly composites of clear observations.
- **Embeddings.** AlphaEarth (Earth Engine satellite embedding), Presto (official weights, monthly inputs) and TESSERA
  v1.0 (2024) at the pixel centre.
- **Raw data retained?** Yes: per-acquisition rows with UTC time and quality fields are kept (archived; public release of
  the re-exports is PLACEHOLDER, see HOSTING_MAINTENANCE.md).
- **Software.** All preprocessing code is in the repository (`reproduction/b029_s2_reexport_20261023/`,
  `reproduction/b028_public_reproduction_20261021/`).

## Uses

- **Used for.** The paper's multimodal benchmark (single sources, fusion, few-shot, supersampling simulation,
  pseudo-labels; `release_tables/.../paper_items/`).
- **Other possible uses.** Species mapping research, label-efficient learning, sensor-fusion methods, active sampling of
  rare species.
- **Should not be used for.** Decisions about individual landowners, enforcement, or land tenure; claims about species
  distributions outside the sampled roadside locations or outside the two states; any use of GSV imagery that breaks
  Google's terms.
- **Risks.** Roadside sampling and the long tail (12 species < 500 examples) mean models are weakest exactly where rare
  species matter; spatial generalisation must be checked with blocked splits.

## Distribution

- **Public data release.** Source Cooperative, `planet/agroforestry-tree-species-identification-india`, licence CC BY-NC
  4.0 (as stated in the release README). URL: https://source.coop/planet/agroforestry-tree-species-identification-india
- **Benchmark artefacts.** Code and release tables on GitHub (`siddsach/agroforestree`;
  code licence PolyForm Noncommercial 1.0.0); predictions and inputs archived (PLACEHOLDER public URL/DOI).
- **External-occurrence package.** Curated iNaturalist core-19 snapshot (Aug 20 2026), CC BY-NC, Zenodo DOI PLACEHOLDER.
- **GSV.** Panorama ids only; users hydrate images with their own API key (`hydrate_gsv_strict.py`).

## Maintenance

- **Maintainer / contact.** PLACEHOLDER (name, e-mail, issue tracker).
- **Errata and versions.** Versioned releases with change notes and updated manifests and Croissant files; the public
  release is versioned by date (current: 2026-05-05). See HOSTING_MAINTENANCE.md.
- **Contributions.** PLACEHOLDER (whether external contributions are accepted, and how).

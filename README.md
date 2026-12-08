# Tree species and tree detection in Indian agroforestry: code for the DMLR paper

This repository holds the code and released result tables for the paper's two benchmarks. It contains only what the
paper needs; data and large outputs live in the public releases listed below.

| Part | Entry point | Data |
|---|---|---|
| Tree-species identification (Tables 1-2, Figures 3-4, appendix) | `reproduction/b028_public_reproduction_20261021/README.md` | [source.coop/planet/agroforestry-tree-species-identification-india](https://source.coop/planet/agroforestry-tree-species-identification-india) |
| Individual-tree detection (detection table) | `detection/README_REPRO.md`, `detection/reproduce.sh` | [source.coop/planet/agroforestry-individual-tree-detection-india](https://source.coop/planet/agroforestry-individual-tree-detection-india) (2026-05-05 release) |

Project page: https://siddsach.github.io/agroforestree (source in `docs/`, served by GitHub Pages).

## Layout

- `reproduction/b028_public_reproduction_20261021/`: one entry point (`b028.py`) that regenerates every species
  result from the public data on a Slurm cluster with Apptainer; per-seed paper tables (`t143_perseed.py`).
- `reproduction/b029_s2_reexport_20261023/`: Sentinel-1/2 export, featurisation and model modules imported by B028.
- `reproduction/location_prior_external_20260818/`, `reproduction/inat_curated_snapshot_release_20261026/`: the
  external location priors and the curated iNaturalist occurrence snapshot used to train them.
- `release_tables/b028_full_20261028a_20261030h/`: the released species result tables (start with its `README.md`).
- `analysis_outputs/20261028_t13*/`, `analysis_outputs/20261028_t140_*`: add-on analyses read by the paper tables
  (supersampling, canopy strata, few-shot scaling, pseudo-labels).
- `figures/`: `make_paper_figures.py` builds the paper's figures, tables and `numbers.tex` from the release bundle;
  `figures/out/` holds the built versions.
- `detection/`: the detection reproduction (`reproduce.sh`, protocol and recovered May 2026 recipes in
  `repro_may_release/`, table builder and independent pycocotools recheck), `DMLR_CHECK.md`, input manifest.
- `release_docs/`: datasheet, Croissant metadata, hosting and maintenance plan, limitations, reproducibility checklist.
- `slurm/containers/`: species runtime container recipe.
- `crossview/`: cross-view geolocalisation, linking overhead tree detections to street-level views (Google Street View
  or your own geolocated 360 panoramas); algorithm, parameters and known limitations in `crossview/README.md`.
  Example: `examples/crossview_demo.py` (figures in `examples/figures/`); tests: `python -m unittest tests.test_crossview`.

## Reproducing

Species: follow `reproduction/b028_public_reproduction_20261021/README.md` (`b028.py run --mode full`, then
`t143_perseed.py` and `figures/make_paper_figures.py`). Detection: follow `detection/README_REPRO.md`
(`bash detection/reproduce.sh OUT`). Both were run end to end on Stanford's Sherlock cluster; measured costs, the
pinned inputs (with SHA256) and every declared deviation are in those READMEs.

Released outputs (predictions, logs, tables) of the runs behind the paper are archived with SHA256 manifests; see the
two READMEs for their locations.

## Licence

Code: PolyForm Noncommercial 1.0.0 (`LICENSE.md`); commercial use needs a separate licence from the authors. Datasets and released result tables: CC BY-NC 4.0. Third-party code keeps its own licence; see `NOTICE.md`.

## Citation

See `CITATION.cff`.

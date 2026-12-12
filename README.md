# Agroforestree

Code and results for **Agroforestree: A Multimodal Dataset for Individual Tree Detection and Species Identification**
(Sachdeva, Tadeparti, Ingelsson, Lopez, Nalawade, Salecha, Biradar, Lobell).

Paper: https://arxiv.org/abs/2612.12318 · Project page: https://siddsach.github.io/agroforestree

## Data

| Dataset | Where |
|---|---|
| Species Identification Dataset (23,156 trees; street view, SkySat, Sentinel-1/2, PlanetScope) | [source.coop/planet/agroforestry-tree-species-identification-india](https://source.coop/planet/agroforestry-tree-species-identification-india) |
| Individual Tree Detection Dataset (13,492 chips, 353,644 crowns) | [source.coop/planet/agroforestry-individual-tree-detection-india](https://source.coop/planet/agroforestry-individual-tree-detection-india) |

## Start here

| I want to... | Go to |
|---|---|
| See the species results (paper Tables 1-2) | `figures/out/table1_main.csv`, `figures/out/table2_per_species.csv` |
| See the detection results (paper Table 2) | `detection/results/table-paper/summary.md` |
| Rebuild the paper's figures and tables | `python figures/make_paper_figures.py` (see `figures/README.md`) |
| Rerun the species benchmark from the public data | `species/README.md` |
| Rerun the detection benchmark | `bash detection/reproduce.sh` (see `detection/README.md`) |
| See how trees are linked to street-level images (NUTMGS) | `crossview/README.md`, `examples/crossview_demo.py` |
| Read the dataset documentation | `release_docs/` (datasheet, Croissant, limitations) |

## Layout

```
species/            species benchmark: one entry point (benchmark.py) reruns every species result on Slurm
  satellite/        Sentinel-1/2 and PlanetScope export, audits, features and models
    jobs/           the Slurm job scripts and model lists used for the export and audits
  location_prior/   location priors (SINR, coordinate network) and their iNaturalist training data
  inat_snapshot/    the curated iNaturalist occurrence package
results/
  species/          released species results: tables, predictions manifest, paper items (MANIFEST.csv pins every file)
  analyses/         supersampling, canopy, few-shot scaling and pseudo-label analyses
detection/          detection benchmark: reproduce.sh, PROTOCOL.md, original May 2026 code, results, recheck
crossview/          linking overhead tree detections to street-level views (Street View or 360 panoramas)
examples/           runnable cross-view example
figures/            make_paper_figures.py and the built figures and tables (figures/out/)
release_docs/       datasheet, Croissant metadata, hosting plan, limitations, reproducibility checklist
docs/               project page
```

Some data-file names inside `results/` keep the identifiers of the runs that produced them (for example
`t137_*` = supersampling, `t138_*` = canopy, `t139_*` = scaling, `t140_*` = pseudo-labels, `t143_*` = per-seed
tables). They are kept so that every file still matches its SHA256 in `results/species/MANIFEST.csv`.

## Reproducing

Species: follow `species/README.md` (`benchmark.py run --mode full`, then `per_seed_tables.py` and
`figures/make_paper_figures.py`). Detection: follow `detection/README.md` (`bash detection/reproduce.sh OUT`).
Both were run end to end on Stanford's Sherlock cluster; measured costs, pinned inputs (with SHA256) and every
disclosed deviation are in those READMEs.

## Licence

Code: PolyForm Noncommercial 1.0.0 (`LICENSE.md`); commercial use needs a separate licence from the authors.
Datasets and released result tables: CC BY-NC 4.0. Third-party code keeps its own licence; see `NOTICE.md`.

## Citation

```bibtex
@article{sachdeva2026agroforestree,
  title   = {Agroforestree: A Multimodal Dataset for Individual Tree Detection and Species Identification},
  author  = {Sachdeva, Siddharth and Tadeparti, Sidharth and Ingelsson, Hugo and Lopez, Isabel and
             Nalawade, Aaditya and Salecha, Aadesh and Biradar, Chandrashekhar and Lobell, David B.},
  journal = {arXiv preprint arXiv:2612.12318},
  year    = {2026}
}
```

Also in `CITATION.cff`.

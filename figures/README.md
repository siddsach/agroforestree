# Paper figures and tables (B028 T147)

`make_paper_figures.py` builds Figures 3-5, Tables 1-2 (+ appendix per-species tables) and `numbers.tex` into `out/`
from the pinned release bundle (MANIFEST SHA256 checked) plus staged sources listed in `out/SOURCES.csv`.
`out/STATUS.json` lists what is still pending (T145 SkySat backbone rows, T146 few-shot points). Rerun after they
land; no code change is needed.

    SIF=/oak/stanford/groups/dlobell/siddsach/speciesmapping/b028_dependencies_20261027/container/speciesmap_recovery_20260805.sif
    apptainer exec -B /scratch $SIF python figures/make_paper_figures.py

Figures (2026-10-30, Figures 3 and 4 merged): `figure3_fewshot` = main Figure 3 (few-shot top 5, 1 x 4, plus the
held-out validation panel of the log-linear scaling fit with MAE log-linear / power per model); `figure4_supersampling` =
main Figure 4 (annotations per 100 rare-species trees at K = 25); appendix: `figureA_fewshot_rare` (14 rare species,
k <= 100, own y-axis per panel, median + IQR, chance, N/14 labels), `figureA_scaling_fits` (per-species fits for S2,
PS, S2 + PS + location, SINR), `tableA_supersampling`. Rare-species text macros: `\Rare<Arm>NImprove`,
`\Rare<Arm>NSpecies`, `\Rare<Arm>MedianKOne`, `\Rare<Arm>MedianKOneZeroZero`, `\rareFourteenChance`.

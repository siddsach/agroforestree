# SkySat diagnostic check (2026-10-28/29)

Declared before running. Diagnostic only. Pre-declared outcome: if a bug is found, fix it, rerun the SkySat arm under T133e and disclose; otherwise report SkySat as is.

**Verdict: no pipeline bug found. SkySat is reported as is (P1 SkySat BioCLIP+LoRA, pooled macro AP 0.085 seed 42 / 0.086 FINAL, chance 0.048).** Three independent simple baselines on the same crops and folds reach the same level as the LoRA arm, the loader is correct, and the historical SkySat result was equally weak. The likely cause is the input itself: tiny single-date RGB crown crops (median 13 x 14 px, 54% of crops <= 16 px on the long side). One dataset-level label-semantics issue was found (below); it is not a SkySat code bug and changing labels would be a protocol change.

Code: `reproduction/b028_public_reproduction_20261021/skysat_check.py` (jobs ran from snapshot commit `2fa5b9f`); embeddings job 50012520 (1 GPU), baselines job 50012522 (CPU), sanity and report in allocation 49971297. Raw outputs: `$GROUP_SCRATCH/siddsach/data/agroforestree_outputs/b028_public_reproduction_20261021/attempts/full_20261028a/skysat_check_20261028/`; copies here: `results.csv`, `paired.csv`, `sanity.json`, `embed_meta.json`, `sample_grid_per_species.png`.

## 1. Pipeline sanity (`sanity.json`)

| Check | Result |
|---|---|
| Crops for pool pixels | 17,671 / 17,671 (public Source Cooperative `skysat_crops/<pixel_id>_0.jpg`) |
| Image mode | RGB for all 17,671 (PIL `Image.open().convert("RGB")`; no OpenCV/BGR path anywhere) |
| Channel order | natural colour: mean R/G/B as loaded 90.7 / 81.6 / 73.1; mean B > mean R in only 6.6% of crops; the sample grid shows brown soil and green/grey crowns (no blue vegetation as a BGR swap would give) |
| Crop size | width median 13 px (p10 5, p90 29, max 85); height median 14 px (p10 6, p90 32, max 88); 54% have a long side <= 16 px. Upsampled to 224 (x14 at the median) |
| Normalisation | BioCLIP/CLIP mean (0.481, 0.458, 0.408) / std (0.269, 0.261, 0.276), Resize(224, bicubic) + CenterCrop(224), identical to GSV |
| Crop <-> tree_id | every pool pixel has its tree `<pixel_id>_0` in the public `tree_metadata.csv`, all with `has_skysat = 1` |
| Crop tree label vs pixel label | **2,164 / 17,671 (12.2%) differ** (see below) |
| Public crop vs Oak copy (every 20th crop) | 749 byte-identical, 135 different bytes, 0 absent on Oak |
| LoRA predictions (seed 42, 5 folds) | not saturated: test p in [4e-5, 0.83], 0% > 0.99, 3-5% < 1e-3; ~3,100 distinct prediction rows per fold of ~3,500; median within-species SD 0.012-0.015 |
| LoRA training curves | inner-validation macro AP rises with epochs in every fold (e.g. fold 1: 0.079 -> 0.107; fold 3: 0.064 -> 0.081); selected epochs 7-10 of 10; selection AP 0.081-0.112 |
| Few-shot LoRA (P2) | inner-validation AP stays at prevalence (~0.05) for k = 1 and 10 across all epochs (the few-shot rows at chance are a real non-learning result, not a scoring bug) |

Crop tree vs pixel label: the SkySat crop always shows tree 0 of the pixel, whose public `species_label` differs from the pool's core19 observed species for 2,164 pixels. In 1,999 of them the pool label is one of the species listed in that tree record's `species_all` (multi-species pixels/neighbourhoods); 1,961 are single-tree pixels; 72 have no species label and 63 are `no_tree`. So the pixel-level target (the core19 "observed species" rule shared by every arm) is not always the species of the crown shown in the crop. This affects every image arm built on tree-0 crops and was raised in the Oct 21 audit (multi-hot vs single observed species); GSV reaches 0.44-0.45 under the same labels, so it cannot by itself explain SkySat at 0.085. Not changed (protocol).

## 2. Simple baselines (same crops, same 10 km folds, seed 42, inner-validation selection only, test scored once; `results.csv`, `paired.csv`)

| Method | Macro AP (all) | Karnataka | Rajasthan | minus LoRA [95% CI] (all) |
|---|---|---|---|---|
| SkySat BioCLIP+LoRA (P1, seed 42) | 0.085 | 0.058 | 0.094 | - |
| Frozen BioCLIP-2 image embedding + logistic regression (C on inner val) | 0.085 | 0.059 | 0.093 | +0.000 [-0.001, +0.002] |
| Frozen ImageNet ResNet-50 (IMAGENET1K_V1, SHA256 `0676ba61...`) + logistic regression | 0.084 | 0.058 | 0.091 | -0.001 [-0.003, +0.001] |
| XGBoost on colour / texture / crop-size statistics | 0.080 | 0.064 | 0.088 | -0.005 [-0.007, -0.003] |
| Chance (prevalence) | 0.048 | 0.052 | 0.068 | |

No simple baseline clearly beats the LoRA arm, so the LoRA training is not suspect. Inner validation chose the strongest regularisation in the declared grid (C = 0.001, the grid edge) for both logistic regressions in all 5 folds, consistent with weak signal; a still smaller C was not tried (grid declared before running).

## 3. Historical SkySat result (Oct 21 audit / Oct 1 export; old splits, core20, softmax head, test-selected)

SkySat BioCLIP+LoRA, spatial 1 km, core20 macro AP **0.096** (common-five 0.259); top-1 multiclass accuracy 0.287-0.339 across splits, with a historical SkySat ResNet-101 at 0.264-0.315. Same order as now (0.085), so the weak SkySat result predates B028.

## 4. Oak `merged_karnataka_rajasthan_v1/skysat_chips` (format only; not added as a modality)

14,999 `.npy` files (and 28,853 `.jpg`). Every sampled `.npy` is **3 bands, uint8** (RGB visual product, not 4-band multispectral or analytic radiance), shape side 2-34 px (median 10), e.g. `Ajmer_0_62_northeast_0.npy` (9, 11, 3), values 40-111. The `.npy` crop of a tree is smaller than its same-name `.jpg` (9 x 11 vs 21 x 17 px). For the RGB-vs-multispectral framing: the available SkySat material is single-date RGB at roughly crown size; no multispectral SkySat crops exist in these copies.

# Limitations and societal impact (DRAFT paragraphs, T142, 2026-10-29)

## Limitations

**Sampling.** The dataset is a roadside sample: trees were detected near roads with Street View coverage in selected
districts of Karnataka and Rajasthan (PLACEHOLDER: district selection). Trees far from roads, in forests, or in other
states are not represented, and the benchmark numbers do not estimate accuracy on a random sample of trees in India.
Rajasthan contributes two thirds of the 17,671-pixel pool, and two species (Azadirachta indica and Vachellia nilotica)
account for half of the core-19 labelled pixels.

**Long tail.** Twelve of the 19 benchmark species have fewer than 500 examples, and 1,548 pool pixels belong to species
outside the core 19. Rare-species accuracy is low for every satellite and location model (tail macro AP about 0.07 for
S2 TempCNN + SINR in the T137 retraining simulation), and adding a few hundred extra tail examples, even well-targeted ones, barely moves it in our
simulation (T137); conclusions about rare species are therefore tentative.

**Label noise and alignment.** Labels were annotated on street-level images, so they describe the tree visible from the
road. An automatic audit flagged 23% of trees (another crown nearer the camera, low detector confidence), 1,733 crowns
are less than half inside their 10 m pixel, and for 12.2% of pool pixels the tree in the SkySat crop is a different
species from the pixel label. Satellite models must learn a pixel-level signal from tree-level labels. The manual error
rate is PLACEHOLDER.

**Modalities and reproducibility.** Street-level imagery dominates the results (GSV alone 0.453 macro AP vs 0.17 for the
best satellite source), but raw images cannot be redistributed; reproducing image results needs a Google API key, and
panoramas may disappear over time. SkySat crops are tiny RGB chips (median 13 x 14 pixels) and score close to chance in our
setup (0.086 macro AP vs 0.048). Several inputs are not yet public (Earth Engine re-exports, PlanetScope re-export pending the Planet licence,
iNaturalist package DOI). CPU-trained neural baselines are bit-reproducible only at a fixed thread count (pooled AP varies
by up to 0.014 across thread counts), and GPU training was not tested for bit-reproducibility.

**Evaluation.** All results use one fixed set of 10 km blocked folds; confidence intervals resample location groups and
do not cover variation over folds, seeds or regions outside the data. The seed-42 test folds were looked at once
(preliminary tables) before the final scoring, and the main fusion method was changed after that look (disclosed).

## Societal impact

**Positive.** Species-level maps of trees on farms and along roads can support biodiversity monitoring, agroforestry
extension, and the design of tree-planting and carbon programmes that involve smallholder farmers, where field surveys
are expensive. The release documents how much each data source contributes, which helps practitioners choose affordable
inputs (open satellite data vs commercial imagery vs street-level imagery).

**Risks.** Tree coordinates are precise and many trees stand on private land. Species maps could be used to target
landowners (for example enforcement of tree-felling or land-use rules) or to make land-tenure or payment decisions about
individuals without local verification. Over-confident maps of rare or valuable species could direct illegal felling.
Models trained on this roadside sample may be systematically wrong elsewhere. We recommend aggregate use, local
validation before any decision affecting people, and not using the dataset to infer anything about individual
landowners. Street View imagery is not redistributed and must be accessed under Google's terms.

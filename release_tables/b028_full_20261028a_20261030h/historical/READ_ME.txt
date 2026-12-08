SPECIESMAPPING FULL-SHOT / FEW-SHOT RESULTS EXPORT, 2026-10-01

START HERE
speciesmapping_full_fewshot_main_core20.csv: 7,160 per-species/run rows.
  Full-shot: 22 models x 20 species x 4 splits = 1,760.
  Splits: grouped_random seed 42 and spatial1km_block seeds 42,43,44.
  Few-shot: 10 modality winners x 20 species x 3 budgets (1,10,100)
  x 3 spatial1km split seeds x 3 shot-selection seeds = 5,400.
  Use split_family=spatial1km_block for matched full/few-shot plots.
  Grouped-random results are separate; do not pool with spatial splits.

speciesmapping_full_fewshot_all_results.csv: 11,031 rows, containing the
main benchmark PLUS historical experiments, corrected-fusion smoke runs,
the 500-shot/five-species supplement, and B026/B027 core19 location results.
Filter benchmark_group before plotting or aggregating. These groups have
different species sets, test populations and protocols; NEVER pool all rows.
Historical/reused baselines are preserved for provenance, not extra replicates.
This export combines the identified compiled result bundles, not every raw
training log or checkpoint. Failed/superseded few-shot attempts are omitted.

main_core20_summary_95ci.csv: main-benchmark plotting summary, long format.
  species_id=__macro__ gives equal-weight means across the 20 species.
  Other species_id values give species-specific estimates.
  First average species within a shot seed, then shot seeds within a split,
  then calculate mean, sample SD, and two-sided 95% Student-t intervals across
  the THREE spatial splits (df=2). Full-shot has one model seed per split.
  Shot-selection seeds are nested repeats, NOT nine independent replicates.
  Grouped-random has one split and no uncertainty interval.
  Intervals are not clipped to [0,1]; they describe split variability, not
  population-level significance. n=3 intervals can be wide.
  Few-shot summary means/intervals were checked against the released summary.

coverage.csv: counts and available species/seeds per experiment/model/budget.
manifest.json: file sizes, SHA-256 hashes, row counts and validation counts.
source_inputs.zip: compiler and original inputs needed to regenerate CSVs.
  Unzip into a new directory and run python3 compile_export.py (Python >=3.9).

COLUMNS / IMPORTANT METRIC DISTINCTIONS
protocol: full_shot or few_shot. shot_budget: full or requested budget.
model/modality/architecture: preserve source naming; some newer rows have
route and variant (target_only, external_frozen, external_then_target, etc.).
split_seed, model_seed, shot_selection_seed are different concepts.
Blank fields mean not available/not applicable; never replace them with zero.
Metrics are fractions, not percentages. roc_auc normalizes source auroc.
AP, F1 and AUROC are the common per-species metrics across the main grid.
Precision/recall and other metrics are included wherever originally available.
support is positive test support; num_samples is evaluation population size.
selected_positive_samples/selected_negative_samples and capped_* expose
realized few-shot budgets (requested budgets may exceed available positives).

ACCURACY WARNING: main image classifiers (GSV/SkySat BioCLIP/ResNet) have
accuracy_scope=aggregate_multiclass: the run-wide multiclass accuracy is
repeated on species rows and is NOT species-specific accuracy or necessarily
restricted to the core20 labels. Original full-shot one-vs-rest accuracies
are preserved separately in per_species_binary_accuracy. Full-shot overall
accuracies were read from the 16 original evaluation reports and cross-checked
against the few-shot release endpoints where available. Other main models
use per_species_binary accuracy. Do not treat these as the same accuracy
definition. Per-species summary rows for aggregate accuracy are explicitly
marked as repeated aggregate metrics. AP is the common primary comparison.
Legacy supplemental accuracy scopes not verified are marked not_recorded.

benchmark_group and evaluation_population prevent mixing incompatible scopes.
primary_benchmark=true selects the core20 grid (including grouped-random).
B026/B027 are full-target-data location/fusion studies, not new few-shot runs;
route=external_frozen uses an externally trained prior without target-prior
fine-tuning. They exclude Saraca asoca and evaluate 19 species. B026 standalone
and visual-intersection populations differ. B027 uses the shared intersection.
B026 repeats matched visual-only baselines across route/architecture comparison
groups; these are paired comparators, not independent new runs. External
iNaturalist training includes target-neighborhood records, so it does not
establish external-data-free geographic generalization.

input_csv, input_csv_sha256, input_data_row trace each output row to a source.
source_report, selection hashes, provenance and original source fields are
preserved. Accuracy enrichment records its separate original report/hash.
The incomplete July few-shot export was replaced by the later completed,
validated 5,400-row table (including repaired runs), not appended to it.
Sixty source-manifest files were hash-verified and 600 full-shot winner
endpoints were cross-checked. No training/evaluation experiments were rerun.

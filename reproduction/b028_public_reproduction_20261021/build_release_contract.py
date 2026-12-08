"""B028 T116: write the machine-readable release contract for the approved B029/T134 design (create-only).

Usage: build_release_contract.py OUT.json

Arms, folds, seeds and protocol constants are read from the B029 code (t133e_cv, t136_location_sources) and the frozen
T133e configuration, so the contract cannot silently disagree with the code that runs. Reference results (the B029
evaluation tables the rerun is compared against) are pinned by SHA256.
"""
import json, os, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import b028_common as B  # noqa: E402

sys.path.insert(0, str(B.B029)); sys.path.insert(0, str(B.LOCPRIOR))
os.environ.setdefault("B029_DATA", "/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023")
import t133e_cv as E  # noqa: E402

B029_DATA = os.environ["B029_DATA"]
T136_TRAINED = ["sinr_ext_ft", "satclip_tgt", "satclip_ext_ft", "lnet_satclip", "lnet_sinrext"]
T136_FROZEN = ["sinr_ext", "satclip_ext"]  # external-only priors: deterministic predictions, one "seed"
REFERENCE_EVALS = ["eval_10km", "eval_10km_ps", "eval_10km_fusion", "eval_1km", "eval_5km", "eval_15km", "t136/eval_10km"]


P1_CPU = ["lsinr", "lnet", "s2_tcnn", "s2_mlp", "s2_xgb", "s1_tcnn", "ps_tcnn", "ae_xgb", "presto_xgb", "tessera_xgb",
          "s12_tcnn"]
P1_GPU = ["gsv_lora", "skysat_lora"]
FS_CPU = ["s2_tcnn", "ps_tcnn", "s1_tcnn", "ae_xgb", "presto_xgb", "tessera_xgb", "lsinr"]
FS_GPU = ["gsv_lora", "skysat_lora"]
KS, SHOT_SEEDS = [1, 10, 100], [42, 43, 44]


def families(fz):
    seeds, k = fz["seeds"], fz["k"]
    fam = [
        dict(id="p1_main_10km", task="T121", block_km=10, arms=P1_CPU, seeds=seeds, runner="t133e", gpus=0,
             approval="P1", extra_outputs={"s2_mlp": ["s2_mlp_apsel"]}, needs=["presto", "tessera"]),
        dict(id="p1_lora_10km", task="T121", block_km=10, arms=P1_GPU, seeds=seeds, runner="lora", gpus=1,
             approval="P1 + P3"),
        dict(id="t136_location_sources_10km", task="T123", block_km=10, arms=T136_TRAINED, seeds=seeds, runner="t136",
             gpus=0, approval="A6-T123 (B026 routes under T133e)", needs=["t136_embed"]),
        dict(id="t136_external_frozen_10km", task="T123", block_km=10, arms=T136_FROZEN, seeds=["frozen"], runner="t136",
             gpus=0, approval="A6-T123", needs=["t136_embed"]),
    ] + [dict(id=f"t133e_sensitivity_{b:g}km", task="T121-appendix", block_km=b, arms=fz["sensitivity_arms"], seeds=seeds,
              runner="t133e", gpus=0, approval="A4 (appendix sensitivity)") for b in fz["sensitivity_blocks_km"]]
    for f in fam:
        files = list(f["arms"]) + [x for a in f["arms"] for x in f.get("extra_outputs", {}).get(a, [])]
        f["expected_run_files"] = len(files) * k
        f["expected_seed_fits"] = len(f["arms"]) * k * (len(f["seeds"]) if f["seeds"] != ["frozen"] else 1)
        f["run_files"] = sorted(files)
    fewshot = dict(id="p2_fewshot_10km", task="T122", block_km=10, ks=KS, shot_seeds=SHOT_SEEDS, model_seeds=[42],
                   arms_cpu=FS_CPU, arms_gpu=FS_GPU, fusion=["s2_tcnn+lsinr"], approval="P2",
                   expected_run_files=len(KS) * len(SHOT_SEEDS) * k * (len(FS_CPU) + len(FS_GPU)),
                   expected_cells=len(KS) * len(SHOT_SEEDS) * (len(FS_CPU) + len(FS_GPU) + 1))
    return fam, fewshot


def main():
    out = sys.argv[1]
    fz = json.load(open(f"{B029_DATA}/t133e/frozen_config.json"))
    fam, fewshot = families(fz)
    ref = {}
    for ev in REFERENCE_EVALS:
        d = Path(B029_DATA) / "t133e" / ev
        ref[ev] = {p.name: B.sha256_file(p) for p in sorted(d.glob("*.csv"))}
    c = dict(
        schema_version=2, batch="B028", task="T116", created_utc=B.utc(),
        status="FROZEN (T116)",
        design="B029/T134 design with amendments A1-A5, A7, A8 (option i) and P1-P3",
        approved_scope=dict(
            execute=["T116", "T117", "T118", "T119", "T120", "then T121-T127 after a PASSING T120 smoke"],
            stop_conditions="failing smoke, B028 contract stop conditions, final hand-off",
            p1_p3="declared 2026-10-27 (implementation declaration)",
            execution_order=("Order only, protocol unchanged: phase A = seed 42 and shot seed 42 through "
                             "the whole DAG -> PRELIMINARY single-seed tables (view prelim_s42, fusion weights on seed-42 "
                             "inner validation, paired location-group bootstrap CIs) -> phase B = seeds 43/44 and shot "
                             "seeds 43/44 -> FINAL tables (view final, 3-seed probability mean, weights re-selected on "
                             "seed-mean inner validation). No change to arms, hyperparameters, features, selection or "
                             "folds after the preliminary look; disclose that seed-42 test folds were scored early."),
            limits=dict(gpu_aggregate_cap=B.GPU_CAP, gpu_cap_note="aggregate GPU limit",
                        max_concurrent_jobs=1000, k500="excluded", outputs="new only, unique attempt children",
                        gcs="create-only, destination-absence check, verified checksums",
                        git="push dmlr-paper-release; no merge, no tags, no publishing")),
        a8_inaturalist=dict(
            decision="option (i): curated core19 package is the external-occurrence source",
            package="inaturalist_core19_curated_snapshot_20260820_v1",
            zip_sha256="fd08bef5b32584abf217e177d6c40fda2af9ac014c8d2dee65e485597d629872", zip_bytes=9313921,
            doi=None, doi_status="NOT MINTED",
            interim_route="reproduction/location_prior_external_20260818/fetch_curated_snapshot.py --local-zip <archived zip>",
            public_acceptance="external routes (sinr_ext*, satclip_ext*, lnet_sinrext, lnet_satclip) wait for the DOI; "
                              "the headline (S2 + SINR target-only) does not depend on iNaturalist",
            supersedes="the T116 blocker in preflight_contract.json (pinned Aug 20 DwC-A no longer at the public URL)"),
        headline=dict(
            open_data="S2 TempCNN (no class weights, f4 deterministic) + SINR target-only per fold, scalar late fusion, "
                      "weight on inner validation",
            best_system="S2 + PlanetScope TempCNN late fusion (+ location), subject to the Planet licence",
            location_prior="SINR target-only retrained per fold (T136: external sources add nothing under 10 km blocks)",
            historical_baseline="B027 XGBoost-S2 fusion, separately labelled; historical 1,760/5,400 cells appendix or dropped"),
        protocol=dict(
            name="T133e blocked spatial CV", primary_block_km=fz["primary_block_km"],
            sensitivity_blocks_km=fz["sensitivity_blocks_km"], k=fz["k"], fold_rng_seed=fz["seed"],
            fold_attempts=fz["attempts"], seeds=fz["seeds"], fusion=fz["fusion"],
            fusion_addendum="simplex grid step 0.05 on logits, one weight vector per outer fold, inner-val macro AP",
            metrics="pooled out-of-fold macro AP (19 species), per fold (species with >= 5 test positives), per region, "
                    "per species; sklearn step-wise AP; 1,000 paired location-group bootstraps",
            selection="every choice (epochs, early stopping, checkpoints, fusion weights, location source) on inner "
                      "validation only; test folds scored once",
            fold_files_sha256=fz["folds"], b029_frozen_config_commit=fz["code_commit"]),
        pool=dict(n_pixels=17671, definition="B026 core19 target manifests target_seed42_{train,val,test} (roles ignored)",
                  manifests_sha256=fz["manifests"], labels="core19 one-hot of observed_species_id (label_mapping.csv order)",
                  lineage="historical spatial1km split files (merged_karnataka_rajasthan_v3 ..._seed{42,43,44}); "
                          "verified against the public Source Cooperative manifest in T117"),
        features={**{k: dict(sha256=v["sha256"], file=os.path.relpath(v["path"], f"{B029_DATA}/t133e"))
                     for k, v in fz["features"].items()},
                  # PlanetScope features were added after the freeze (addendum); pinned from the file B029 trained on
                  "ps": dict(sha256=B.sha256_file(E.FEATS["ps"]), file=os.path.relpath(E.FEATS["ps"], E.OUT))},
        families=fam, fewshot=fewshot,
        combination_rule=dict(task="T124", sources=["s2_tcnn", "s1_tcnn", "ps_tcnn", "ae_xgb", "presto_xgb", "tessera_xgb",
                                                    "gsv_lora", "skysat_lora", "lsinr"], n_subsets=511,
                              grid="simplex on logits; step 0.05 for <= 3 sources, 0.1 for >= 4; per outer fold on "
                                   "inner validation; ties -> first in ascending lexicographic order",
                              main_text="each source alone; full; leave-one-out; S2 TempCNN + SINR; 7 {S1,S2,PS} subsets "
                                        "with/without SINR; S1+S2 late vs joint s12_tcnn",
                              appendix="all other subsets, descriptive"),
        environment=dict(
            container=dict(path_oak="/oak/stanford/groups/dlobell/siddsach/speciesmapping/b028_dependencies_20261027/"
                                    "container/speciesmap_recovery_20260805.sif",
                           sha256="2db8d6797871bdc216bcf3a1ecb600b32b07e4cabaa5aea7b4dfb3e6dc39753a",
                           base="docker.io/pytorch/pytorch@sha256:3387e598cb94fc248d82e712a65b10931a990cea3a2e76362ca30d135f565de4",
                           python="3.10.13", torch="2.1.2", numpy="1.26.4", sklearn="1.5.1", xgboost="2.1.0",
                           presto_commit="11e207a668a34336ced1d8e492a1bd5849b96c4a", uses="training, evaluation, folds, Presto embed"),
            featurize_venv=dict(python="3.12.1 (Sherlock module python/3.12)", spec="env/requirements-featurize.in",
                                lock="env/requirements-featurize.lock.txt", uses="parquet reading, S2/S1/PS features, Presto inputs"),
            tessera_venv=dict(python="3.12.1", geotessera="0.11.0", lock="env/requirements-tessera.lock.txt"),
            weights=dict(presto="559c9d76f525bdf2dd3774da8b1e7f1510769b73baacac12e9e4d8d5c67fbe65",
                         bioclip_lora="bafd2bdff143936faa4402cd8912616ba0c2c10ca35d098ba5463109d7855d77",
                         bioclip2_safetensors="b7b2bf6fbc95799e42630e394cf95803892ab447c1a8ab629dbc82fbeaf7dfef",
                         satclip="c7596a5f7aacf72a7c49587a2a5a80f23cf61000a36b46e471c1422b273ca9c0",
                         clip_lora_commit="38a4922")),
        expected=dict(run_files=sum(f["expected_run_files"] for f in fam) + fewshot["expected_run_files"],
                      seed_fits=sum(f["expected_seed_fits"] for f in fam),
                      evaluations=["eval_10km", "eval_10km_combos", "eval_1km", "eval_5km", "eval_15km", "t136/eval_10km",
                                   "eval_fewshot_10km"]),
        reference_results=dict(source="B029 T133e/T133s2/T136 evaluation tables (historical B029 runs)", sha256=ref),
        acceptance=dict(
            deterministic_exact=["input SHA256s", "fold files (regenerated)", "features (regenerated, array equality)",
                                 "evaluation arithmetic replayed on stored predictions"],
            rerun_tolerance="predeclared 2026-10-27 before any B028 training: per arm and fusion row, pooled macro AP "
                            "|B028 - B029| <= 0.003 and every headline paired delta keeps its sign with CI overlap; "
                            "bitwise equality is reported where it holds; anything larger is a stop-and-report",
            independent_metrics="AP recomputed from raw prediction files and labels rebuilt from the pool CSVs with "
                                "sklearn.metrics.average_precision_score, |diff| <= 1e-9"),
        public_gaps=[
            "iNaturalist curated package DOI not minted",
            "EE S2/S1 release tables and PlanetScope rows not yet on Source Cooperative; interim "
            "routes = archived copies on Oak/GCS, SHA256-pinned",
            "PlanetScope redistribution (raw rows vs derived features) depends on the Planet licence",
            "AlphaEarth embeddings need an Earth Engine account to regenerate; pinned npz is the interim route",
            "GSV imagery: not redistributed; outside users hydrate it with their own API key from public pano IDs "
            "(hydrate_gsv_strict.py); our run uses the P3 verified copies (manifest 22f26466...)"],
        exclusions=["k500", "historical 1,760/5,400-cell grids (appendix/dropped, not rerun in B028)",
                    "historical architectures not in P1 (early-fusion *_loc except s12_tcnn, lxgb, s2ps_tcnn2)",
                    "tree detection, prevalence, annotation audit, dataset publishing"],
    )
    B.write_json_exclusive(out, c)
    print(json.dumps(c["expected"]), [(f["id"], f["expected_run_files"]) for f in fam])


if __name__ == "__main__":
    main()

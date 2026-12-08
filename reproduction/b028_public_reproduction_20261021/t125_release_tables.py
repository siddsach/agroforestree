"""B028 T125: compile the release table bundle from the FINAL view and the B028 add-on analyses (no training).

Usage (container): t125_release_tables.py ATTEMPT_DIR REPO_DIR OUT_DIR
OUT_DIR is created exclusively. It receives:
  coverage.csv              expected vs found run files and seed fits (release contract + add-on analyses); fails on a gap
  tables/                   main table (paper multimodality, FINAL), paired deltas, per-species AP/AUROC with support,
                            per-fold macro AP, support/prevalence, few-shot, sensitivity (1/5/15 km), location sources
                            (T136/B026 routes), T124 late-fusion appendix, T137-T140, SkySat check
  historical/               Oct 1 2026 historical export rows (different protocol; separately labelled) and a
                            descriptive historical-vs-rerun comparison; neither result set is altered
  independent_replay.json   sklearn AP recomputed from raw prediction files for every main-table, fusion, few-shot
                            fusion and T140 row not covered by the view's independent check; tolerance 1e-9
  MANIFEST.csv              SHA256 of every prediction file and input consumed and of every output file
  README.md                 metric definitions, undefined-metric handling, CI units, provenance
"""
import csv, hashlib, json, os, shutil, sys
from pathlib import Path

import numpy as np

TOL = 1e-9
HIST = Path("/home/groups/dlobell/siddsach/mac-mini-archive/exports/20261001")
HIST_MAP = {"tempcnn_s2": "s2_tcnn", "mlp_s2": "s2_mlp", "xgb_s2": "s2_xgb", "tempcnn_s1": "s1_tcnn",
            "tempcnn_planetscope": "ps_tcnn", "alphaearth": "ae_xgb", "presto": "presto_xgb", "tessera": "tessera_xgb",
            "gsv_bioclip_lora": "gsv_lora", "skysat_bioclip_lora": "skysat_lora", "tempcnn_s1s2": "s12_tcnn"}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""):
            h.update(c)
    return h.hexdigest()


def main():
    att, repo, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=False)
    (out / "tables").mkdir(); (out / "historical").mkdir()
    prov = json.load(open(att / "provenance.json"))
    inp = Path(prov["input_root"])
    view = att / "views" / "final"
    os.environ["B029_DATA"] = str(view / "data")
    os.environ["B029_MANIFESTS"] = str(inp / "pool" / "manifests")
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here)); sys.path.insert(0, str(here.parent / "b029_s2_reexport_20261023"))
    import pandas as pd
    from sklearn.metrics import average_precision_score, roc_auc_score
    import independent_metrics as IM
    import t133d_common as C
    import t133e_cv as E
    contract = json.load(open(here / "release_contract.json"))
    t133e = view / "data" / "t133e"
    manifest = []

    def rec(kind, p):
        manifest.append(dict(kind=kind, path=str(p), bytes=os.path.getsize(p), sha256=sha(p)))

    # ---------------------------------------------------------------- coverage
    cov = []
    runs = sorted(t133e.glob("runs/*/fold*/*.npz")) + sorted(t133e.glob("fewshot/k*/shot*/fold*/*.npz"))
    fits = 0
    for p in runs:
        z = np.load(p)
        fits += z["p_test"].shape[0]
        rec("prediction:final_view", p)
    cov.append(dict(family="release contract run files (FINAL view: main/LoRA/T136/sensitivity + few-shot)",
                    expected=contract["expected"]["run_files"], found=len(runs)))
    main_fits = sum(np.load(p)["p_test"].shape[0] for p in runs if "/runs/" in str(p) and p.stem != "s2_mlp_apsel")
    cov.append(dict(family="seed fits in FINAL main run files (s2_mlp_apsel = alternate checkpoint of the s2_mlp fits, "
                           "not counted)", expected=contract["expected"]["seed_fits"], found=main_fits))
    mf = sorted((att / "midfusion" / "runs").glob("10km/fold*/mf*_seed*.npz"))
    mfs = sorted((att / "midfusion" / "fewshot").glob("k*/shot*/fold*/mf*.npz"))
    t137 = sorted((att / "t137" / "partb").glob("fold*_seed*.npz"))
    t140c = sorted((att / "t140" / "crossfit").glob("seed*/fold*/half*/gsv_lora.npz"))
    t140s = sorted((att / "t140" / "runs").glob("*/fold*/s2_tcnn_seed*.npz"))
    t141 = sorted((att / "t141" / "fewshot").glob("k*/shot*/fold*/*.npz"))
    t144 = sorted((att / "t144").glob("runs_seed*/10km/fold*/*.npz"))
    for fam, got, exp in [("intermediate fusion configs 1-3 x 5 folds x seeds 42/43/44", mf, 45),
                          ("intermediate fusion few-shot configs 1-2 x k 1/10/100 x shot 42/43/44 x 5 folds", mfs, 90),
                          ("T137 Part B (5 test folds x seeds 42/43/44)", t137, 15),
                          ("T140 cross-fit GSV LoRA (5 folds x 2 halves x seeds 42/43/44)", t140c, 30),
                          ("T140 S2 on pseudo-labels (2 settings x 5 folds x seeds 42/43/44)", t140s, 30)] + \
            ([("T141 + T146 few-shot grid (k 3/30/300/1000 x shot 42/43/44 x 5 folds x 6 arms)", t141, 360)]
             if (att / "t141").exists() else []) + \
            ([("T144 + T145 per-seed runs ((12 arms + 7 apsel + 3 GSV + 3 SkySat backbones) x 5 folds x seeds 42/43/44)",
               t144, 375)] if (att / "t144").exists() else []):
        cov.append(dict(family=fam, expected=exp, found=len(got)))
        for p in got:
            rec("prediction:addon", p)
    rec("prediction:addon", att / "t140" / "zeroshot.npz")
    cv = pd.DataFrame(cov)
    cv["complete"] = [int(f) == int(e) for e, f in zip(cv.expected, cv.found)]
    cv.to_csv(out / "coverage.csv", index=False)
    assert cv.complete.all(), cv[~cv.complete]

    # ---------------------------------------------------------------- tables from the pipeline (copied verbatim)
    T = out / "tables"
    # main table = the float64 regeneration (2026-10-29; supersedes 20261028_fusion_table_final)
    copies = {"main_table_final.csv": repo / "analysis_outputs/20261029_fusion_table_final_f64.csv",
              "main_table_final_paired.csv": repo / "analysis_outputs/20261029_fusion_table_final_f64_paired.csv",
              "main_table_final.md": repo / "analysis_outputs/20261029_fusion_table_final_f64.md",
              "fewshot_final.csv": repo / "analysis_outputs/20261028_fewshot_table_final.csv",
              "fewshot_final_per_seed.csv": repo / "analysis_outputs/20261028_fewshot_table_final_per_seed.csv",
              "fewshot_final.md": repo / "analysis_outputs/20261028_fewshot_table_final.md"}
    for blk in ("10km", "1km", "5km", "15km"):
        for f in sorted((t133e / f"eval_{blk}").glob("*")):
            copies[f"arms_{blk}_{f.name}"] = f
    for f in sorted((t133e / "t136" / "eval_10km").glob("*")):
        copies[f"location_sources_t136_{f.name}"] = f
    for f in sorted((t133e / "eval_10km_combos").glob("*")):
        copies[f"appendix_late_fusion_t124_{f.name}"] = f
    for d_, pre in (("20261028_t137_supersampling", "t137_"), ("20261028_t138_canopy", "t138_"), ("20261028_t139_scaling", "t139_"),
                    ("20261028_t140_pseudolabels", "t140_"), ("skysat_check_20261028", "skysat_check_")):
        for f in sorted((repo / "analysis_outputs" / d_).glob("*")):
            if f.is_file() and f.suffix in (".csv", ".md", ".json", ".png"):
                copies[f"{pre}{f.name}" if not f.name.startswith(pre) else f.name] = f
    copies["independent_check_final_view.json"] = view / "independent_metrics.json"
    for dst, src in copies.items():
        shutil.copyfile(src, T / dst)
        rec("input_table", src)

    # ---------------------------------------------------------------- per-species, support, per-fold, AUROC (FINAL)
    d = E.pool()
    Y = C.Y(d)
    lab = C.labels().target_label.tolist()
    fo = pd.read_csv(t133e / "folds" / "folds_10km.csv").set_index("pixel_id").loc[d.pixel_id]
    fold_of = fo.fold.values
    res = E.load_block(10, d)
    row = {p: i for i, p in enumerate(d.pixel_id)}
    preds = {k: res[k]["oof"] for k in res}
    for c in (1, 2, 3):
        o = np.full((len(d), 19), np.nan)
        for f in range(5):
            zs = [np.load(att / "midfusion" / "runs" / "10km" / f"fold{f}" / f"mf{c}_seed{s}.npz") for s in (42, 43, 44)]
            o[[row[p] for p in zs[0]["pid_test"]]] = np.mean([z["p_test"].astype(np.float64).mean(0) for z in zs], 0)
        preds[f"midfusion_config{c}"] = o
    sup = []
    for j, s in enumerate(lab):
        r = dict(species=s, positives_pool=int(Y[:, j].sum()), prevalence_pool=float(Y[:, j].mean()))
        for reg in ("Karnataka", "Rajasthan"):
            m = d.region.eq(reg).values
            r[f"positives_{reg}"] = int(Y[m, j].sum())
        for f in range(5):
            r[f"test_positives_fold{f}"] = int(Y[fold_of == f, j].sum())
            r[f"inner_train_positives_fold{f}"] = int(Y[(fold_of != f) & (fo[f"inner_{f}"].values != 0), j].sum())
        sup.append(r)
    pd.DataFrame(sup).to_csv(T / "support_per_species.csv", index=False)
    ps_rows, pf_rows, au_rows = [], [], []
    for arm, p in preds.items():
        for j, s in enumerate(lab):
            ps_rows.append(dict(system=arm, species=s, positives=int(Y[:, j].sum()),
                                ap=average_precision_score(Y[:, j], p[:, j]), auroc=roc_auc_score(Y[:, j], p[:, j])))
        for f in range(5):
            m = fold_of == f
            ok = [j for j in range(19) if Y[m, j].sum() >= 5]
            pf_rows.append(dict(system=arm, fold=f, n_species=len(ok),
                                macro_ap=float(np.mean([average_precision_score(Y[m, j], p[m, j]) for j in ok]))))
        au_rows.append(dict(system=arm, macro_auroc=float(np.mean([roc_auc_score(Y[:, j], p[:, j]) for j in range(19)])),
                            macro_ap=float(np.mean([average_precision_score(Y[:, j], p[:, j]) for j in range(19)]))))
    pd.DataFrame(ps_rows).to_csv(T / "per_species_ap_auroc_final.csv", index=False)
    pd.DataFrame(pf_rows).to_csv(T / "per_fold_macro_ap_final.csv", index=False)
    pd.DataFrame(au_rows).to_csv(T / "macro_auroc_supplement_final.csv", index=False)
    import t125_paper_items as PI  # five paper items, T138 appendix, thread/device manifest
    PI.run(att, out, repo, pd, C, E, d, Y, lab, fo, res, dict(preds), average_precision_score)

    # ---------------------------------------------------------------- independent replay (csv labels, sklearn AP)
    pid, Yi, region = IM.labels(os.environ["B029_MANIFESTS"])
    assert list(pid) == list(d.pixel_id) and (Yi == Y).all()
    rowi = {p: i for i, p in enumerate(pid)}

    def load(paths_by_fold):
        o = np.full((len(pid), 19), np.nan)
        for f, paths in paths_by_fold.items():
            zs = [np.load(p) for p in paths]
            o[[rowi[p] for p in zs[0]["pid_test"]]] = np.mean([z["p_test"].astype(np.float64).mean(0) for z in zs], 0)
        assert not np.isnan(o).any()
        return o

    def three(P):
        return dict(all=IM.macro(Yi, P, 1), Karnataka=IM.macro(Yi[region == "Karnataka"], P[region == "Karnataka"], 5),
                    Rajasthan=IM.macro(Yi[region == "Rajasthan"], P[region == "Rajasthan"], 5))
    rep, worst = {}, 0.0
    main = pd.read_csv(T / "main_table_final.csv").set_index("key")
    view_runs = {a: load({f: [t133e / "runs" / "10km" / f"fold{f}" / f"{a}.npz"] for f in range(5)})
                 for a in ("s2_tcnn", "s1_tcnn", "ps_tcnn", "ae_xgb", "presto_xgb", "tessera_xgb", "gsv_lora",
                           "skysat_lora", "lsinr", "lnet")}
    cand = dict(view_runs)
    for c in (1, 2, 3):
        cand[f"mf{c}"] = load({f: [att / "midfusion" / "runs" / "10km" / f"fold{f}" / f"mf{c}_seed{s}.npz" for s in (42, 43, 44)]
                               for f in range(5)})
    cand["geo_gsv_lora"] = view_runs["gsv_lora"] * view_runs["lsinr"]
    cand["geo_s2_tcnn"] = view_runs["s2_tcnn"] * view_runs["lsinr"]
    for k, P in cand.items():
        mine = three(P)
        r = main.loc[k]
        diff = max(abs(mine[g] - float(r[f"ap_{g}"])) for g in mine)
        worst = max(worst, diff)
        rep[f"main_table:{k}"] = dict(independent=mine, max_abs_diff=diff)
    fs = pd.read_csv(T / "fewshot_final_per_seed.csv")
    for c in (1, 2):
        for k in (1, 10, 100):
            for s in (42, 43, 44):
                P = load({f: [att / "midfusion" / "fewshot" / f"k{k}" / f"shot{s}" / f"fold{f}" / f"mf{c}.npz"] for f in range(5)})
                mine = three(P)
                r = fs[(fs.system == f"mf{c}") & (fs.k == k) & (fs.shot_seed == s)].iloc[0]
                diff = max(abs(mine["all"] - r.pooled_all), abs(mine["Karnataka"] - r.pooled_Karnataka),
                           abs(mine["Rajasthan"] - r.pooled_Rajasthan))
                worst = max(worst, diff)
                rep[f"fewshot:mf{c}:k{k}:shot{s}"] = dict(independent=mine, max_abs_diff=diff)
    t140 = pd.read_csv(T / "t140_final_f64.csv").set_index("row")
    for setting, nm in (("crossfit", "S2 TempCNN, trained-GSV (cross-fitted) labels"), ("zeroshot", "S2 TempCNN, zero-shot BioCLIP-2 labels")):
        P = load({f: [att / "t140" / "runs" / setting / f"fold{f}" / f"s2_tcnn_seed{s}.npz" for s in (42, 43, 44)] for f in range(5)})
        mine = three(P)
        r = t140.loc[nm]
        diff = max(abs(mine[g] - float(r[f"all19_{g}"])) for g in mine)
        worst = max(worst, diff)
        rep[f"t140:{setting}"] = dict(independent=mine, max_abs_diff=diff)
    ok = bool(worst <= TOL)
    json.dump(dict(pass_=ok, tolerance=TOL, worst_abs_diff=worst, rows_checked=len(rep), rows=rep),
              open(out / "independent_replay.json", "w"), indent=1, default=float)

    # ---------------------------------------------------------------- historical family (separately labelled)
    H = out / "historical"
    for f in ("export/main_core20_summary_95ci.csv", "export/READ_ME.txt", "sources/b027/macro_across_seed_summary.csv",
              "sources/b027/per_species_across_seed_summary.csv"):
        shutil.copyfile(HIST / f, H / Path(f).name)
        rec("historical", HIST / f)
    h = pd.read_csv(H / "main_core20_summary_95ci.csv")
    h = h[(h.protocol == "full_shot") & (h.split_family == "spatial1km_block") & (h.species_id == "__macro__")
          & (h.metric == "average_precision") & h.model.isin(HIST_MAP)]
    au = pd.DataFrame(au_rows).set_index("system")
    cmp_rows = [dict(historical_model=r.model, rerun_arm=HIST_MAP[r.model], historical_macro_ap_core20_spatial1km=r["mean"],
                     historical_ci95=f"[{r.ci95_lower:.4f}, {r.ci95_upper:.4f}]", rerun_macro_ap_core19_10km_final=au.loc[HIST_MAP[r.model], "macro_ap"],
                     difference_rerun_minus_historical=au.loc[HIST_MAP[r.model], "macro_ap"] - r["mean"])
                for _, r in h.iterrows()]
    pd.DataFrame(cmp_rows).to_csv(H / "historical_vs_rerun_descriptive.csv", index=False)

    # ---------------------------------------------------------------- README + manifest
    for p in (here / "release_contract.json", here / "inputs.lock.json", att / "provenance.json", att / "config.json",
              t133e / "folds" / "folds_10km.csv", t133e / "folds" / "folds_1km.csv", t133e / "folds" / "folds_5km.csv",
              t133e / "folds" / "folds_15km.csv"):
        rec("input", p)
    commits = dict(main_pipeline=prov["commit"],
                   midfusion=sorted(p.name for p in (att / "midfusion" / "code").glob("*")),
                   t137=(att / "t137" / "code" / "COMMIT").read_text().strip(),
                   t140_and_finalize=(att / "t140" / "code" / "COMMIT").read_text().strip(),
                   skysat_check=(att / "skysat_check_20261028" / "code" / "COMMIT").read_text().strip())
    json.dump(dict(attempt=str(att), view="final", seeds=[42, 43, 44], commits=commits, coverage_complete=bool(cv.complete.all()),
                   independent_replay_pass=ok, independent_replay_worst=worst), open(out / "provenance.json", "w"), indent=1)
    open(out / "README.md", "w").write(README.format(commits=json.dumps(commits, indent=1), worst=worst, ok=ok,
                                                   rows=len(rep)))
    for p in sorted(out.rglob("*")):
        if p.is_file() and p.name != "MANIFEST.csv":
            manifest.append(dict(kind="output", path=str(p.relative_to(out)), bytes=p.stat().st_size, sha256=sha(p)))
    pd.DataFrame(manifest).to_csv(out / "MANIFEST.csv", index=False)
    print(cv.to_string(index=False)); print("independent replay pass", ok, "worst", worst, "rows", len(rep))
    print(pd.DataFrame(cmp_rows).round(4).to_string(index=False))


README = """# B028 release table bundle (T125)

Generated by `reproduction/b028_public_reproduction_20261021/t125_release_tables.py` from attempt `full_20261028a`,
FINAL view (3 model seeds 42/43/44; few-shot shot seeds 42/43/44), plus the B028 add-on analyses.
No training; every number is computed from stored predictions or copied verbatim from tables produced by the released code.

Code commits that produced the predictions/tables:
{commits}

## Contents

- `coverage.csv`: expected vs found prediction files (release contract: 585 run files; add-ons: intermediate fusion 45,
  few-shot fusion 90, T137 15, T140 30 + 30 + zero-shot). Generation fails on any gap.
- `tables/main_table_final.*`: paper multimodality table (single sources, intermediate fusion = MAIN fusion, simple late
  fusion and multiplicative geo-prior references, chance) with `main_table_final_paired.csv` (paired location-group
  bootstrap deltas). `per_species_ap_auroc_final.csv`, `per_fold_macro_ap_final.csv`, `support_per_species.csv`,
  `macro_auroc_supplement_final.csv`.
- `tables/arms_{{10,1,5,15}}km_*`: per-arm pooled/per-fold/per-species AP and scalar late fusion with location (T133e
  evaluator); 1/5/15 km = appendix sensitivity.
- `tables/location_sources_t136_*`: T123/T136 location-prior routes (B026 sources re-evaluated under T133e).
- `tables/appendix_late_fusion_t124_*`: T124 simplex-grid late fusion over all 511 source subsets (APPENDIX method since
  2026-10-28, with the reasons disclosed in the paper).
- `tables/fewshot_final*`: few-shot (P2 protocol) for the single systems, S2+SINR late fusion and intermediate-fusion
  configs 1-2.
- `tables/t137_*`, `t138_*`, `t139_*`, `t140_*`, `skysat_check_*`: supersampling simulation, canopy-fraction strata,
  scaling-fit predictability, pseudo-label experiment, SkySat diagnostic (each with its own README/REPORT).
- `historical/`: the Oct 1 2026 historical export (core20, 1 km spatial splits, test-selected few-shot winners, B027
  XGBoost-S2 fusion) copied unchanged, and `historical_vs_rerun_descriptive.csv` (macro AP of comparable models; different
  splits, species set and selection protocol, so the difference is descriptive only). Neither result set is altered.
- `independent_replay.json`: sklearn `average_precision_score` recomputed from the raw prediction files with labels
  rebuilt from the pool manifests by the csv module, for every main-table single-source, intermediate-fusion and geo-prior
  row, every few-shot fusion row and the T140 rows: {rows} rows, worst |difference| {worst:.3g}, pass = {ok}
  (tolerance 1e-9). Single-source, late-fusion, T124 and few-shot single-system tables were already checked by the FINAL
  view's independent check (`tables/independent_check_final_view.json`).
- `MANIFEST.csv`: SHA256 of every consumed prediction file, input table, contract, lock, provenance, fold files and of
  every file in this bundle.

## Paper items (figure-ready CSVs, `paper_items/`)

1. `1_dataset_summary*.csv` (pool, regions, groups, blocks, folds, modality coverage, per-species support);
2. `2_main_modality_x_species_{{wide,long}}.csv` (per-species AP for every main row, macro over all 19 and the top 5,
   per region, chance) and `2_main_paired_deltas.csv`;
3. `3_fewshot_curves_per_species.csv` (GSV, S2, PlanetScope, location, S2+SINR late fusion, intermediate fusion configs
   1-2: per-species AP at k = 1/10/100 on each shot seed 42/43/44, plus the all-data point) with the T139 log fits
   `3_fewshot_t139_fit*.csv`;
4. `4_t137_*.csv` (supersampling: Part A ranking incl. GSV and the two-stage pipeline; Part B retraining);
5. `5_t140_*.csv` (pseudo-label rows, paired deltas vs human labels, label quality).
7. `7_t143_*` (T143 complete metrics table: macro AP / AUROC, all 19 and top 5, top-1 accuracy, per region, paired
   location-group CIs vs S2 TempCNN and vs SINR, per-species AP and AUROC; produced by `t143_metrics.py`, copied verbatim;
   present from bundle version g on). `7b_t143_perseed_*` (per-seed version: each model seed scored separately, mean and
   sample SD over seeds 42/43/44 = the Table 1/2 values; per-species AP, AUROC and top-1 recall; script
   `7b_t143_perseed.py`; present from bundle version h on).
8. `8_t144_*.csv` (T144 missing model arms: satellite MLP/XGBoost grid, joint S1+S2+PS TempCNN, embedding MLPs and the
   GSV backbones ResNet-50 / ViT-B/16 LoRA / OpenAI CLIP ViT-L/14 LoRA; from bundle version h also the T145 SkySat
   backbones with the same recipes; pooled, top-5, per-region and per-species AP from the stacked FINAL view).
6. `6_t141_*.csv` (half-decade few-shot grid k = 1/3/10/30/100/300/1000 + all data, per species, with log-linear and
   saturating power-law fits, held-out validation and bootstrap CIs; present from bundle version f on).
   `6b_t146_*.csv`: the same for AlphaEarth XGBoost, Tessera XGBoost and the S2 TempCNN + PS TempCNN + SINR late fusion
   (simplex weights per k, shot seed and fold on inner validation: `6b_t146_simplex_weights.csv`; bundle version h on).
T138 (canopy fraction) is in `appendix/` only. `benchmark_splits/` holds the frozen fold files (10 km primary, 1/5/15 km
sensitivity).

## Reproducibility disclosure

CPU-trained TempCNN and MLP arms are reproducible bit-exactly only at a fixed CPU thread count: retraining with 8 threads
reproduces the B029 predictions exactly, while B028 trained these arms with 4 threads. Across thread counts the pooled
macro AP of an arm or fusion row varies by up to 0.014 (S2 TempCNN 0.1726 vs 0.1695; headline S2 TempCNN + SINR 0.1762
vs 0.1728). XGBoost and location (SINR) arms are bit-identical across runs. Conclusions are unchanged; the B028 numbers
are the paper numbers. The pre-declared B028-vs-B029 tolerance (0.003) therefore does not hold for these arms (details:
`analysis_outputs/20261029_rerun_tolerance/` in the repository). `thread_manifest.csv` records the CPU thread count and
device of every arm; `gpu_models.csv` the GPU model of every GPU run.

## Metric definitions

- AP = sklearn step-wise average precision (sum over thresholds of (R_n - R_n-1) P_n), NOT trapezoidal PR-AUC.
- Pooled macro AP: out-of-fold predictions of the 5 test folds concatenated (each pixel scored once, by the model that did
  not train on its fold), AP per species, mean over species with >= 1 positive (all) or >= 5 positives (per region,
  per fold). Species without enough positives in a subset are undefined there and excluded from that mean (never zero).
- AUROC (supplement only; the release contract's metric is AP): sklearn `roc_auc_score` per species, mean over the 19.
- F1 and accuracy are not reported for the rerun: they require a decision threshold, and the frozen release contract
  declares none (historical F1/accuracy values in `historical/` used the historical thresholds/argmax and are not comparable).
- Seeds: FINAL predictions are the mean of the 3 model seeds' probabilities; seeds are not treated as replicates.
- CIs: paired location-group bootstrap (1,000 replicates, resampling whole location groups of the pooled out-of-fold
  rows, 95% percentile interval); they describe sampling variability over location groups for fixed folds, not over
  folds, seeds or species. Species are never treated as independent replicates.
- Chance: AP of a constant score = species prevalence; reported as the mean prevalence of the scored species.
"""

if __name__ == "__main__":
    main()

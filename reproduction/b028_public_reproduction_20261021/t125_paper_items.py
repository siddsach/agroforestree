"""B028 T125 add-on: figure-ready CSVs for the five paper items, the T138 appendix, and the
thread-count / device manifest of every arm. Called from t125_release_tables.py; no training.

paper_items/1_dataset_summary*.csv            pool, regions, groups, blocks, folds, modality coverage, per-species support
paper_items/2_main_modality_x_species*.csv    per-species AP (19) + macro all 19 / top 5 / per region, every main row
paper_items/3_fewshot_curves_per_species.csv  per-species AP for k = 1/10/100 on each shot seed 42/43/44 and the
                                              all-data point; 3_fewshot_t139_fit.csv = T139 log fits (a, b, predicted)
paper_items/4_t137_*.csv                      supersampling Part A (incl. extension: GSV, two-stage) and Part B
paper_items/5_t140_*.csv                      pseudo-label rows, paired deltas, label quality
appendix/t138_*                               canopy-fraction analysis (appendix only)
thread_manifest.csv, gpu_models.csv           CPU threads / device for every arm and every GPU run
"""
import json, os, shutil
from pathlib import Path

import numpy as np

CURVES = ["gsv_lora", "s2_tcnn", "ps_tcnn", "lsinr", "s2_tcnn+lsinr", "mf1", "mf2"]
CURVE_NAMES = {"gsv_lora": "GSV BioCLIP+LoRA", "s2_tcnn": "S2 TempCNN", "ps_tcnn": "PlanetScope TempCNN",
               "lsinr": "Location (SINR)", "s2_tcnn+lsinr": "S2 TempCNN + SINR late fusion",
               "mf1": "Intermediate fusion: satellite (config 1)", "mf2": "Intermediate fusion: satellite + location (config 2)"}


def run(att, out, repo, pd, C, E, d, Y, lab, fo, res, preds, average_precision_score):
    P = out / "paper_items"; P.mkdir(); (out / "appendix").mkdir()
    fold_of = fo.fold.values
    row = {p: i for i, p in enumerate(d.pixel_id)}
    top5 = list(np.argsort(-Y.sum(0))[:5])
    prov = json.load(open(att / "provenance.json"))
    inp = Path(prov["input_root"])
    # ------------------------------------------------------------ 1 dataset summary
    t133e = Path(E.OUT)
    tm = pd.read_csv(inp / "source_coop" / "tree_metadata.csv")
    ntrees = tm.tree_id.str.rsplit("_", n=1).str[0].value_counts().reindex(d.pixel_id).fillna(0).astype(int)
    gsv = pd.read_csv(inp / "gsv" / "manifest.csv")
    cov = {}
    for m, f, key in (("S2", "features/f4_semimonth.npz", "series"), ("S1", "features_s1/s1_semimonth.npz", "series"),
                      ("PlanetScope", "features_ps/ps_semimonth.npz", "series")):
        X = C.npz_features(str(t133e / f), d.pixel_id.tolist(), key)
        last = X[..., -1]
        obs = last > 0 if np.isin(np.unique(last), [0, 1]).all() else np.isfinite(X).all(-1)  # mask channel if binary
        cov[m] = int((obs.sum(1) > 0).sum())
    o = [("pool pixels (10 m S2 pixels with a labelled tree)", len(d)),
         ("Karnataka pixels", int(d.region.eq("Karnataka").sum())), ("Rajasthan pixels", int(d.region.eq("Rajasthan").sum())),
         ("pixels labelled with a core-19 species", int(Y.sum(1).sum())), ("pixels with a non-core-19 label (all-negative)", int((Y.sum(1) == 0).sum())),
         ("location groups (atomic in CV)", int(d.loc_group.nunique())), ("10 km blocks", int(fo.block.nunique())),
         ("pixels with 1 / 2 / 3 labelled trees", "/".join(str(int((ntrees == k).sum())) for k in (1, 2, 3))),
         ("pixels with a GSV image", int(d.pixel_id.isin(gsv.pixel_id).sum())), ("pixels with a SkySat crop", len(d)),
         ("pixels with >= 1 S2 / S1 / PlanetScope observation", f"{cov['S2']} / {cov['S1']} / {cov['PlanetScope']}"),
         ("pixels with AlphaEarth / Presto / Tessera embeddings", f"{len(d)} / {len(d)} / {len(d)}")]
    o += [(f"outer fold {f}: test pixels / inner-train / inner-val", f"{int((fold_of == f).sum())} / "
           f"{int(((fold_of != f) & (fo[f'inner_{f}'].values != 0)).sum())} / {int(((fold_of != f) & (fo[f'inner_{f}'].values == 0)).sum())}")
          for f in range(5)]
    pd.DataFrame(o, columns=["item", "value"]).to_csv(P / "1_dataset_summary.csv", index=False)
    sp = []
    for j, s in enumerate(lab):
        sp.append(dict(species=s, top5=int(j in top5), tail_lt500=int(Y[:, j].sum() < 500), positives=int(Y[:, j].sum()),
                       prevalence=float(Y[:, j].mean()), positives_Karnataka=int(Y[d.region.eq("Karnataka").values, j].sum()),
                       positives_Rajasthan=int(Y[d.region.eq("Rajasthan").values, j].sum()),
                       mean_inner_train_positives=float(np.mean([Y[(fold_of != f) & (fo[f"inner_{f}"].values != 0), j].sum() for f in range(5)]))))
    pd.DataFrame(sp).sort_values("positives", ascending=False).to_csv(P / "1_dataset_summary_per_species.csv", index=False)
    # ------------------------------------------------------------ 2 main modality x species
    import combos as CB
    W = pd.read_csv(t133e / "eval_10km_combos" / "weights.csv")
    for nm, sub_ in (("late S2+PS", ("s2_tcnn", "ps_tcnn")), ("late S2+SINR", ("s2_tcnn", "lsinr")),
                     ("late S2+S1+PS", ("s2_tcnn", "s1_tcnn", "ps_tcnn")), ("late S2+S1+PS+SINR", ("s2_tcnn", "s1_tcnn", "ps_tcnn", "lsinr")),
                     ("late all 9 sources", tuple(CB.SOURCES))):
        sub_ = tuple(x for x in CB.SOURCES if x in sub_)
        wf = W[W.subset == CB.name(sub_)].sort_values("fold")
        preds[nm] = CB.fuse(res, sub_, [np.array([r[CB.SHORT[x]] for x in sub_]) for _, r in wf.iterrows()], fold_of, C)
    preds["geo GSV x SINR"] = preds["gsv_lora"] * preds["lsinr"]
    preds["geo S2 x SINR"] = preds["s2_tcnn"] * preds["lsinr"]
    order = [("single", k) for k in ("s2_tcnn", "s1_tcnn", "ps_tcnn", "ae_xgb", "presto_xgb", "tessera_xgb", "gsv_lora", "skysat_lora", "lsinr", "lnet")] + \
            [("intermediate fusion", f"midfusion_config{c}") for c in (1, 2, 3)] + \
            [("reference late fusion", k) for k in ("late S2+PS", "late S2+SINR", "late S2+S1+PS", "late S2+S1+PS+SINR", "late all 9 sources")] + \
            [("reference geo prior", k) for k in ("geo GSV x SINR", "geo S2 x SINR")]
    wide, longr = [], []
    ka, ra = d.region.eq("Karnataka").values, d.region.eq("Rajasthan").values
    for sec, k in order:
        p = preds[k]
        aps = [average_precision_score(Y[:, j], p[:, j]) for j in range(19)]
        r = dict(section=sec, system=k, macro_all19=float(np.mean(aps)), macro_top5=float(np.mean([aps[j] for j in top5])),
                 macro_Karnataka=C.macro_ap(Y[ka], p[ka], 5)[0], macro_Rajasthan=C.macro_ap(Y[ra], p[ra], 5)[0])
        r.update({s: a for s, a in zip(lab, aps)})
        wide.append(r)
        longr += [dict(section=sec, system=k, species=s, top5=int(j in top5), positives=int(Y[:, j].sum()), ap=a) for j, (s, a) in enumerate(zip(lab, aps))]
    chance = dict(section="chance", system="chance (prevalence)", macro_all19=float(Y.mean(0).mean()),
                  macro_top5=float(Y[:, top5].mean(0).mean()), macro_Karnataka=float(Y[ka][:, Y[ka].sum(0) >= 5].mean(0).mean()),
                  macro_Rajasthan=float(Y[ra][:, Y[ra].sum(0) >= 5].mean(0).mean()))
    chance.update({s: float(Y[:, j].mean()) for j, s in enumerate(lab)})
    wide.append(chance)
    pd.DataFrame(wide).to_csv(P / "2_main_modality_x_species_wide.csv", index=False)
    pd.DataFrame(longr).to_csv(P / "2_main_modality_x_species_long.csv", index=False)
    shutil.copyfile(out / "tables" / "main_table_final_paired.csv", P / "2_main_paired_deltas.csv")
    # ------------------------------------------------------------ 3 few-shot curves per species (+ T139 fit)
    fs_rows = []

    def fs_res(k, s, arm, root):
        o_, iv_ = np.full((len(d), 19), np.nan), {}
        for f in range(5):
            z = np.load(root / f"k{k}" / f"shot{s}" / f"fold{f}" / f"{arm}.npz")
            o_[[row[q] for q in z["pid_test"]]] = z["p_test"].astype(np.float64).mean(0)
            iv_[f] = (np.array([row[q] for q in z["pid_ival"]]), z["p_ival"].astype(np.float64).mean(0))
        return dict(oof=o_, ival=iv_)
    for k in (1, 10, 100):
        for s in (42, 43, 44):
            r_ = {a: fs_res(k, s, a, t133e / "fewshot") for a in ("gsv_lora", "s2_tcnn", "ps_tcnn", "lsinr")}
            ps_ = {a: r_[a]["oof"] for a in r_}
            ps_["s2_tcnn+lsinr"] = E.late(r_, "s2_tcnn", "lsinr", Y, fold_of)[0]
            for c in (1, 2):
                ps_[f"mf{c}"] = fs_res(k, s, f"mf{c}", att / "midfusion" / "fewshot")["oof"]
            n_real = np.zeros(19)
            for f in range(5):
                sh = pd.read_csv(t133e / "fewshot" / f"k{k}" / f"shot{s}" / f"fold{f}" / "shots.csv").pixel_id.map(row).values
                n_real += Y[sh].sum(0) / 5
            for a in CURVES:
                fs_rows += [dict(system=a, system_name=CURVE_NAMES[a], k=k, shot_seed=s, species=lab[j], top5=int(j in top5),
                                 train_positives_mean_over_folds=n_real[j], ap=average_precision_score(Y[:, j], ps_[a][:, j]))
                            for j in range(19)]
    full = np.mean([Y[(fold_of != f) & (fo[f"inner_{f}"].values != 0)].sum(0) for f in range(5)], 0)
    alld = {"gsv_lora": preds["gsv_lora"], "s2_tcnn": preds["s2_tcnn"], "ps_tcnn": preds["ps_tcnn"], "lsinr": preds["lsinr"],
            "s2_tcnn+lsinr": preds["late S2+SINR"], "mf1": preds["midfusion_config1"], "mf2": preds["midfusion_config2"]}
    for a in CURVES:
        fs_rows += [dict(system=a, system_name=CURVE_NAMES[a], k="all", shot_seed="all-data (3 model seeds)", species=lab[j],
                         top5=int(j in top5), train_positives_mean_over_folds=full[j], ap=average_precision_score(Y[:, j], alld[a][:, j]))
                    for j in range(19)]
    pd.DataFrame(fs_rows).to_csv(P / "3_fewshot_curves_per_species.csv", index=False)
    shutil.copyfile(repo / "analysis_outputs/20261028_t139_scaling/t139_final_per_species.csv", P / "3_fewshot_t139_fit.csv")
    shutil.copyfile(repo / "analysis_outputs/20261028_t139_scaling/t139_final.csv", P / "3_fewshot_t139_fit_summary.csv")
    # ------------------------------------------------------------ 4 T137, 5 T140, appendix T138
    t137 = repo / "analysis_outputs/20261028_t137_supersampling"
    for src, dst in (("parta_final.csv", "4_t137_partA_ranking_summary.csv"), ("parta_final_per_species.csv", "4_t137_partA_ranking_per_species.csv"),
                     ("partb_s42-44_f64.csv", "4_t137_partB_retraining.csv"), ("partb_s42-44_f64_paired.csv", "4_t137_partB_paired.csv"),
                     ("partb_s42-44_f64_per_species.csv", "4_t137_partB_per_species.csv"),
                     ("partb_s42-44_f64_selected_tail_positives.csv", "4_t137_partB_selected_tail_positives.csv")):
        shutil.copyfile(t137 / src, P / dst)
    t140 = repo / "analysis_outputs/20261028_t140_pseudolabels"
    for src, dst in (("t140_final_f64.csv", "5_t140_rows.csv"), ("t140_final_f64_paired.csv", "5_t140_paired.csv"),
                     ("t140_final_f64_label_quality.csv", "5_t140_label_quality.csv")):
        shutil.copyfile(t140 / src, P / dst)
    for f in sorted((repo / "analysis_outputs/20261028_t138_canopy").glob("*")):
        shutil.copyfile(f, out / "appendix" / f"t138_{f.name}" if not f.name.startswith("t138") else out / "appendix" / f.name)
    # ------------------------------------------------------------ 6 T141 (if run) and benchmark splits
    t141 = repo / "analysis_outputs/20261029_t141_scaling_law"
    if t141.exists():
        for f in sorted(t141.glob("*.csv")):
            shutil.copyfile(f, P / f"6_t141_{f.name}")
    t146 = repo / "analysis_outputs/20261030_t146_scaling_law"  # T146: AlphaEarth / Tessera XGBoost, S2+PS+SINR
    if (t146 / "alpha_and_validation.csv").exists():
        for f in sorted(t146.glob("*.csv")):
            shutil.copyfile(f, P / f"6b_t146_{f.name}")
    # ------------------------------------------------------------ 7 T143 and 8 T144 arms
    t143 = att / "t143_metrics_final_20261029"
    if t143.exists():
        for f in sorted(t143.glob("t143_*")):
            if f.suffix in (".csv", ".md"):
                shutil.copyfile(f, P / f"7_{f.name}")
    # 7b: per-seed T143 tables; B028_T143_PERSEED names the folder
    t143p = Path(os.environ["B028_T143_PERSEED"]) if os.environ.get("B028_T143_PERSEED") else None
    if t143p and t143p.exists():
        for f in sorted(t143p.glob("t143_perseed*")):
            if f.suffix in (".csv", ".md", ".py"):
                shutil.copyfile(f, P / f"7b_{f.name}")
    t144f = att / "t144" / "final" / "runs" / "10km"
    if t144f.exists():
        arms = sorted({q.stem for q in t144f.glob("fold0/*.npz")})
        rows44, long44 = [], []
        ka, ra = d.region.eq("Karnataka").values, d.region.eq("Rajasthan").values
        for a in arms:
            o = np.full((len(d), 19), np.nan)
            for f in range(5):
                z = np.load(t144f / f"fold{f}" / f"{a}.npz")
                o[[row[q] for q in z["pid_test"]]] = z["p_test"].astype(np.float64).mean(0)
            assert not np.isnan(o).any(), a
            ap_ = [average_precision_score(Y[:, j], o[:, j]) for j in range(19)]
            rows44.append(dict(arm=a, n_seeds=int(z["p_test"].shape[0]), macro_ap_all19=float(np.mean(ap_)),
                               macro_ap_top5=float(np.mean([ap_[j] for j in top5])),
                               macro_ap_Karnataka=C.macro_ap(Y[ka], o[ka], 5)[0], macro_ap_Rajasthan=C.macro_ap(Y[ra], o[ra], 5)[0]))
            long44 += [dict(arm=a, species=lab[j], top5=int(j in top5), positives=int(Y[:, j].sum()), ap=v) for j, v in enumerate(ap_)]
        pd.DataFrame(rows44).to_csv(P / "8_t144_arms_summary.csv", index=False)
        pd.DataFrame(long44).to_csv(P / "8_t144_arms_per_species.csv", index=False)
    (out / "benchmark_splits").mkdir()
    for f in sorted((t133e / "folds").glob("folds_*km.csv")):
        shutil.copyfile(f, out / "benchmark_splits" / f.name)
    # ------------------------------------------------------------ thread / device manifest
    thr = [
        ("B029 reference (T133e training, all CPU arms)", "run_t133e_train.sbatch", 8, "8 (torch.set_num_threads, XGBoost n_jobs)", "CPU"),
        ("B028 main + sensitivity CPU arms: s2_tcnn, s1_tcnn, ps_tcnn, s12_tcnn, s2_tcnn_loc, s2_mlp(+_apsel), lnet, lsinr, s2_xgb, ae_xgb, presto_xgb, tessera_xgb",
         "cpu_A (seed 42) / cpu_B (seeds 43, 44)", 4, "4 (torch.set_num_threads, XGBoost n_jobs)", "CPU"),
        ("B028 T136 location-source arms (sinr_ext_ft, satclip_tgt, satclip_ext_ft, lnet_satclip, lnet_sinrext; frozen sinr_ext, satclip_ext)",
         "cpu_A / cpu_B", 4, "4", "CPU"),
        ("B028 few-shot CPU arms (s2_tcnn, ps_tcnn, s1_tcnn, ae_xgb, presto_xgb, tessera_xgb, lsinr)", "cpu_A / cpu_B", 4, "4", "CPU"),
        ("B028 LoRA arms gsv_lora, skysat_lora (main + few-shot)", "gpu_A / gpu_B", 8, "not pinned (torch default); training on GPU", "1 GPU (model per run: gpu_models.csv)"),
        ("Presto embeddings (frozen)", "presto_embed", 8, "8 (input construction single-threaded per pixel)", "CPU"),
        ("Intermediate fusion configs 1-2 (main + few-shot)", "midfusion mf-c1/mf-c2, mf-fs-c1/mf-fs-c2", 8, "8", "CPU"),
        ("Intermediate fusion config 3", "midfusion mf-c3", 8, "8; image branches on GPU", "1 GPU (gpu_models.csv)"),
        ("T137 Part B (S2 TempCNN, SINR retraining)", "t137 partb", 8, "8", "CPU"),
        ("T140 S2 TempCNN on pseudo-labels", "t140 s2", 8, "8", "CPU"),
        ("T140 cross-fit GSV LoRA / zero-shot", "t140 crossfit / zeroshot", 8, "not pinned; GPU", "1 GPU (gpu_models.csv)"),
        ("T141 few-shot grid CPU arms (s2_tcnn, ps_tcnn, lsinr; k 3/30/300/1000)", "t141 cpu_s42/s43/s44", 4, "4 (as the P2 few-shot arms)", "CPU"),
        ("T141 few-shot grid gsv_lora", "t141 gpu2_s42/s43/s44 (resubmitted; 4 CPUs)", 4, "not pinned; GPU", "1 GPU (gpu_models.csv)"),
        ("T146 few-shot grid ae_xgb, tessera_xgb (k 3/30/300/1000)", "t141 t146_cpu_s42/s43/s44", 4, "4 (XGBoost n_jobs, as the P2 few-shot arms)", "CPU"),
        ("T144 satellite / embedding MLP + XGBoost arms, joint s12ps_tcnn", "t144 cpu_s42/s43/s44", 8, "8 (torch.set_num_threads, XGBoost n_jobs)", "CPU"),
        ("T144 GSV backbones gsv_resnet50, gsv_vit_b16_lora, gsv_clip_lora", "t144 gpu_<arm>", 4, "not pinned; GPU", "1 GPU (gpu_models.csv)"),
        ("T145 SkySat backbones skysat_resnet50, skysat_vit_b16_lora, skysat_clip_lora", "t144 gpu_<arm>", 4, "not pinned; GPU", "1 GPU (gpu_models.csv)"),
        ("SkySat check baselines (logistic regression, XGBoost)", "skysat baselines", 8, "sklearn/XGBoost (XGBoost n_jobs 8)", "CPU"),
    ]
    pd.DataFrame(thr, columns=["arms", "jobs", "cpus_per_task", "cpu_threads", "device"]).to_csv(out / "thread_manifest.csv", index=False)
    g = []
    for p in sorted((t133e / "runs" / "10km").glob("fold*/*_lora.npz")) + sorted((t133e / "fewshot").glob("k*/shot*/fold*/*_lora.npz")) + \
            sorted((att / "midfusion" / "runs" / "10km").glob("fold*/mf3_seed*.npz")) + sorted((att / "t140" / "crossfit").glob("seed*/fold*/half*/gsv_lora.npz")) + \
            sorted((att / "t141" / "fewshot").glob("k*/shot*/fold*/gsv_lora.npz")) + \
            sorted((att / "t144").glob("runs_seed*/10km/fold*/gsv_*.npz")) + \
            sorted((att / "t144").glob("runs_seed*/10km/fold*/skysat_*.npz")):
        m = json.loads(str(np.load(p)["meta"]))
        g.append(dict(file=str(p.relative_to(att)) if str(p).startswith(str(att)) else str(p), gpu=m.get("gpu")))
    pd.DataFrame(g).to_csv(out / "gpu_models.csv", index=False)

"""B028 MAIN fusion tables (MAIN fusion = intermediate fusion).

paper: the paper multimodality table. Rows = every single source (P1 arms incl. location) from the given view, then
       intermediate fusion configs (satellite S1+S2+PS = config 1; + location = config 2; [config 3]), pooled out-of-fold
       macro AP over species with a positive (per region: >= 5 positives), chance level (constant score = species
       prevalence; AP of a constant = prevalence), simple late-fusion reference rows (T124 `subsets_all.csv` of the same
       view), and paired location-group bootstrap deltas (1,000) declared before running.
Usage (container): midfusion_eval.py paper ATTEMPT --view prelim_s42 --seeds 42 --configs 1 2 --out PREFIX [--workers N]
Predictions of a config = mean over --seeds of midfusion/runs/10km/fold{F}/mf{C}_seed{S}.npz (all 5 folds required).
"""
import argparse, json, os, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

SINGLES = [("S2 TempCNN", "s2_tcnn"), ("S1 TempCNN", "s1_tcnn"), ("PlanetScope TempCNN", "ps_tcnn"),
           ("AlphaEarth (XGBoost)", "ae_xgb"), ("Presto (XGBoost)", "presto_xgb"), ("Tessera (XGBoost)", "tessera_xgb"),
           ("GSV BioCLIP+LoRA", "gsv_lora"), ("SkySat BioCLIP+LoRA", "skysat_lora"), ("Location: SINR (target-only)", "lsinr"),
           ("Location: coordinates net", "lnet")]
CONFIG_NAMES = {1: "Intermediate fusion: satellite S1+S2+PS (config 1)",
                2: "Intermediate fusion: satellite + location (config 2)",
                3: "Intermediate fusion: full system (config 3)"}
LATE_REF = [("Late fusion (T124 grid): S2+PS", "S2+PS"), ("Late fusion (T124 grid): S2+SINR", "S2+SINR")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["paper", "fewshot"]); ap.add_argument("att")
    ap.add_argument("--view", default="prelim_s42"); ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--configs", type=int, nargs="+", default=[1, 2]); ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    a = ap.parse_args()
    att = Path(a.att).resolve()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import midfusion as MF
    os.environ["B029_DATA"] = str(att / "views" / a.view / "data")
    prov = json.load(open(att / "provenance.json"))
    inp = Path(prov["input_root"])
    os.environ["B029_MANIFESTS"] = str(inp / "pool" / "manifests")
    for p in (MF.Path(MF.__file__).resolve().parent.parent / "b029_s2_reexport_20261023",):
        sys.path.insert(0, str(p))
    import pandas as pd
    import t133d_common as C
    import t133e_cv as E
    d = E.pool()
    fo = pd.read_csv(f"{E.OUT}/folds/folds_10km.csv").set_index("pixel_id").loc[d.pixel_id]
    fold_of = fo.fold.values
    Y = C.Y(d)
    row = {p: i for i, p in enumerate(d.pixel_id)}
    if a.cmd == "fewshot":
        regions = [("all", np.ones(len(d), bool), 1)] + [(r, d.region.eq(r).values, 5) for r in ("Karnataka", "Rajasthan")]
        return fewshot(a, att, d, Y, row, regions, C, E, pd)
    res = E.load_block(10, d)
    preds = {k: res[k]["oof"] for _, k in SINGLES}
    for c in a.configs:
        oof = np.full((len(d), 19), np.nan)
        for f in range(5):
            ps = [np.load(att / "midfusion" / "runs" / "10km" / f"fold{f}" / f"mf{c}_seed{s}.npz") for s in a.seeds]
            idx = [row[p] for p in ps[0]["pid_test"]]
            assert all((z["pid_test"] == ps[0]["pid_test"]).all() for z in ps)
            assert (fold_of[idx] == f).all()
            oof[idx] = np.mean([z["p_test"].astype(np.float64).mean(0) for z in ps], 0)  # float64 seed mean (as the view pipeline)
        assert not np.isnan(oof).any(), f"config {c}: missing out-of-fold rows"
        preds[f"mf{c}"] = oof
    regions = [("all", np.ones(len(d), bool), 1)] + [(r, d.region.eq(r).values, 5) for r in ("Karnataka", "Rajasthan")]

    def scores(p):
        r = {f"ap_{reg}": C.macro_ap(Y[m], p[m], mp)[0] for reg, m, mp in regions}
        r["fold_mean"] = float(np.mean([C.macro_ap(Y[fold_of == f], p[fold_of == f], 5)[0] for f in range(5)]))
        return r

    chance = {}
    for reg, m, mp in regions:  # AP of a constant score = prevalence
        keep = Y[m].sum(0) >= mp
        chance[f"ap_{reg}"] = float(Y[m][:, keep].mean(0).mean())
    rows = [dict(section="single source", row=n, key=k, **scores(preds[k])) for n, k in SINGLES]
    rows += [dict(section="intermediate fusion", row=CONFIG_NAMES[c], key=f"mf{c}", **scores(preds[f"mf{c}"]))
             for c in a.configs]
    sub = pd.read_csv(f"{E.OUT}/eval_10km_combos/subsets_all.csv").set_index("subset")
    for n, s in LATE_REF:
        rows.append(dict(section="reference: simple late fusion", row=n, key=s, ap_all=sub.loc[s, "pooled_all"],
                         ap_Karnataka=sub.loc[s, "pooled_Karnataka"], ap_Rajasthan=sub.loc[s, "pooled_Rajasthan"],
                         fold_mean=sub.loc[s, "fold_mean"]))
    # multiplicative geo prior (Mac Aodha et al. 2019; Cole et al. 2023): score = p_img * p_SINR (per-species AP is
    # invariant to dividing by the per-species prior)
    for img, nm in (("gsv_lora", "GSV"), ("s2_tcnn", "S2 TempCNN")):
        preds[f"geo_{img}"] = preds[img] * preds["lsinr"]
        rows.append(dict(section="reference: multiplicative geo prior", row=f"{nm} x SINR", key=f"geo_{img}",
                         **scores(preds[f"geo_{img}"])))
    # simple late fusion of the same source set as each config, rebuilt from the T124 per-fold weights (weights.csv)
    import combos as CB
    W = pd.read_csv(f"{E.OUT}/eval_10km_combos/weights.csv")
    SETS = {1: ("s2_tcnn", "s1_tcnn", "ps_tcnn"), 2: ("s2_tcnn", "s1_tcnn", "ps_tcnn", "lsinr"), 3: tuple(CB.SOURCES)}
    for c in a.configs:
        sub_ = tuple(x for x in CB.SOURCES if x in SETS[c])
        nm = CB.name(sub_)
        wf = W[W.subset == nm].sort_values("fold")
        assert len(wf) == 5, nm
        ws = [np.array([r[CB.SHORT[x]] for x in sub_]) for _, r in wf.iterrows()]
        resb = {k: res[k] for k in sub_}
        preds[f"late{c}"] = CB.fuse(resb, sub_, ws, fold_of, C)
        assert abs(C.macro_ap(Y, preds[f"late{c}"])[0] - sub.loc[nm, "pooled_all"]) < 1e-9, nm
        if nm not in [x for _, x in LATE_REF]:
            rows.append(dict(section="reference: simple late fusion", row=f"Late fusion (T124 grid): {nm}", key=f"late{c}",
                             **scores(preds[f"late{c}"])))
    # best single source of each config by fold-mean INNER-VALIDATION macro AP (never test)
    ival = {k: float(np.mean([C.macro_ap(Y[res[k]["ival"][f][0]], res[k]["ival"][f][1])[0] for f in range(5)]))
            for _, k in SINGLES}
    SRC = {1: ["s2_tcnn", "s1_tcnn", "ps_tcnn"], 2: ["s2_tcnn", "s1_tcnn", "ps_tcnn", "lsinr"],
           3: ["s2_tcnn", "s1_tcnn", "ps_tcnn", "ae_xgb", "presto_xgb", "tessera_xgb", "gsv_lora", "skysat_lora", "lsinr"]}
    best_single = {c: max(SRC[c], key=lambda k: ival[k]) for c in a.configs}
    rows.append(dict(section="chance", row="Chance (constant score = prevalence)", key="chance", **chance))
    t = pd.DataFrame(rows)
    comps = []
    for c in a.configs:
        comps += [(f"mf{c}", "lsinr", f"config {c} - location (SINR)"),
                  (f"mf{c}", best_single[c], f"config {c} - best single source by inner-val ({best_single[c]})"),
                  (f"mf{c}", f"late{c}", f"config {c} - simple late fusion of the same sources (T124 grid)")]
    if 1 in a.configs and 2 in a.configs:
        comps += [("mf2", "mf1", "satellite + location (config 2) - satellite (config 1)"),
                  ("mf2", "lnet", "satellite + location (config 2) - location (coordinates net)"),
                  ("mf1", "s2_tcnn", "satellite fusion (config 1) - S2 TempCNN")]
    if 3 in a.configs:
        comps += [("mf3", "geo_gsv_lora", "full system (config 3) - GSV x SINR (geo prior)")]
    comps = list(dict.fromkeys(comps))
    jobs = [((k, reg), Y[m], preds[x][m], preds[b][m], d.loc_group.values[m], 1000, mp)
            for x, b, k in comps for reg, m, mp in regions]
    with Pool(a.workers) as pool:
        out = pool.map(E._boot, jobs)  # = t133d_common.cluster_bootstrap_delta (location-group resampling)
    drows = [dict(comparison=k, region=reg, **r) for (k, reg), r in out]
    dt = pd.DataFrame(drows)
    meta = dict(attempt=str(att), view=a.view, seeds=a.seeds, configs=a.configs, n_pixels=len(d), n_boot=1000,
                inner_val_fold_mean_macro_ap=ival, best_single_by_inner_val=best_single,
                note="pooled out-of-fold macro AP, 10 km blocked CV (T133e); species with >= 1 positive (all) / >= 5 "
                     "(per region); deltas = paired location-group bootstrap, 95% percentile CI")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(f"{out}.csv", index=False)
    dt.to_csv(f"{out}_paired.csv", index=False)
    json.dump(meta, open(f"{out}_meta.json", "w"), indent=1)
    f3 = lambda v: "" if pd.isna(v) else f"{v:.3f}"  # noqa: E731
    L = [f"# Paper multimodality table - {'PRELIMINARY, seed ' + str(a.seeds[0]) + ' only' if len(a.seeds) == 1 else 'seeds ' + '/'.join(map(str, a.seeds))}",
         "", f"Attempt `{att.name}`, view `{a.view}`, 17,671 pixels, 19 species, 10 km blocked spatial CV (5 folds, "
         "inner-validation selection only, test folds scored once). Pooled out-of-fold macro AP.", "",
         "| Section | Row | Macro AP (all) | Karnataka | Rajasthan | Fold mean |", "|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['section']} | {r['row']} | {f3(r['ap_all'])} | {f3(r['ap_Karnataka'])} | {f3(r['ap_Rajasthan'])} | {f3(r.get('fold_mean'))} |")
    L += ["", "Paired location-group bootstrap (1,000 replicates; 95% CI):", "",
          "| Comparison | Region | AP a | AP b | Delta | 95% CI |", "|---|---|---|---|---|---|"]
    for r in drows:
        L.append(f"| {r['comparison']} | {r['region']} | {r['ap_a']:.3f} | {r['ap_b']:.3f} | {r['delta']:+.4f} | "
                 f"[{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}] |")
    open(f"{out}.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L), flush=True)


FS_CURVES = [("GSV BioCLIP+LoRA", "gsv_lora"), ("S2 TempCNN", "s2_tcnn"), ("PlanetScope TempCNN", "ps_tcnn"),
             ("Location: SINR", "lsinr"), ("Late fusion S2 + SINR (scalar grid)", "s2_tcnn+lsinr")]


def fewshot(a, att, d, Y, row, regions, C, E, pd):
    """Few-shot rows for intermediate-fusion configs under the P2 protocol (same k, folds, shot sets, pooling as
    fewshot.evaluate: pooled out-of-fold macro AP per (system, k, shot seed); per region >= 5 positives), merged with the
    view's eval_fewshot_10km/fewshot_per_seed.csv single-system rows."""
    single = pd.read_csv(f"{E.OUT}/eval_fewshot_10km/fewshot_per_seed.csv")
    single = single[single.shot_seed.isin(a.seeds)]
    rows = []
    for c in a.configs:
        for k in (1, 10, 100):
            for s in a.seeds:
                oof, ok = np.full((len(d), 19), np.nan), True
                for f in range(5):
                    p = att / "midfusion" / "fewshot" / f"k{k}" / f"shot{s}" / f"fold{f}" / f"mf{c}.npz"
                    if not p.exists():
                        ok = False
                        break
                    z = np.load(p)
                    oof[[row[q] for q in z["pid_test"]]] = z["p_test"].mean(0)
                if not ok:
                    continue
                assert not np.isnan(oof).any()
                r = dict(k=k, shot_seed=s, system=f"mf{c}", pooled_all=C.macro_ap(Y, oof)[0])
                for reg, m, mp in regions[1:]:
                    r[f"pooled_{reg}"] = C.macro_ap(Y[m], oof[m], mp)[0]
                rows.append(r)
    t = pd.concat([single, pd.DataFrame(rows)], ignore_index=True)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(f"{out}_per_seed.csv", index=False)
    g = t.groupby(["system", "k"]).agg(mean_all=("pooled_all", "mean"), sd_all=("pooled_all", "std"),
                                       n=("pooled_all", "size"),
                                       Karnataka=("pooled_Karnataka", "mean"), Rajasthan=("pooled_Rajasthan", "mean")).reset_index()
    g.to_csv(f"{out}.csv", index=False)
    names = dict([(k, n) for n, k in FS_CURVES] + [(f"mf{c}", CONFIG_NAMES[c]) for c in a.configs])
    L = [f"# Few-shot table ({'PRELIMINARY, shot seed ' + str(a.seeds[0]) if len(a.seeds) == 1 else 'shot seeds ' + '/'.join(map(str, a.seeds))}; model seed 42)",
         "", "Pooled out-of-fold macro AP, 10 km blocked CV, k positives per species from each fold's inner train "
         "(P2 protocol). Mean over shot seeds (SD in brackets when > 1 seed).", "",
         "| System | k = 1 | k = 10 | k = 100 |", "|---|---|---|---|"]
    for key, nm in names.items():
        cells = []
        for k in (1, 10, 100):
            r = g[(g.system == key) & (g.k == k)]
            cells.append("" if not len(r) else f"{r.mean_all.iloc[0]:.3f}" + (f" ({r.sd_all.iloc[0]:.3f})" if r.n.iloc[0] > 1 else ""))
        L.append(f"| {nm} | " + " | ".join(cells) + " |")
    L += ["", "All systems (incl. those not in the curves):", "", "| " + " | ".join(g.columns) + " |",
          "|" + "---|" * len(g.columns)]
    L += ["| " + " | ".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in r) + " |" for r in g.itertuples(index=False)]
    open(f"{out}.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L), flush=True)


if __name__ == "__main__":
    main()

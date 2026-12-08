"""B029 T133d evaluation (validation only): headline S2+location minus location-only tables, D1 within-location AUC,
D2 strata, D3/D4/D5 rows wherever their predictions exist. Writes CSV tables to OUT_DIR.

Usage: t133d_eval.py OUT_DIR [--n-boot 1000]

Image arms (t133d/arms/<name>__<model>, t133d/neural/<name>): for each image arm with a location reference of the same
model family the headline is reported three ways, always on identical validation rows:
 (a) late fusion with the coordinates-only model (cross-fitted convex logit mix) minus the coordinates-only model
 (b) early fusion (image + coordinates, same model) minus the coordinates-only model
 (c) late fusion with the B026 target-only SINR prior (cross-fitted) minus SINR alone (rows with a SINR prediction)
Overall: macro AP over the 19 species (all have validation positives). Per region: species with >= 5 positives in that
region. CIs: 1000 bootstrap resamples of location groups (paired). Neural arms use the mean of the 3 seeds.
"""
import argparse, glob, json, os, sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import t133d_common as C

T = f"{C.DATA}/t133d"
FAMILY_LOC = {"xgb": "loc__xgb", "mlp": "loc__mlp", "neural": "locnet"}


def load_preds(va, lab):
    preds, fam = {}, {}
    cols = [f"p_{s}" for s in lab.dataset_species_id]
    for d in sorted(glob.glob(f"{T}/arms/*/val_predictions.csv.gz")):
        name = os.path.basename(os.path.dirname(d))
        p = pd.read_csv(d).set_index("pixel_id").loc[va.pixel_id, cols].values
        preds[name], fam[name] = p, name.split("__")[1]
        a = d.replace("val_predictions.csv.gz", "val_predictions_apsel.csv.gz")
        if os.path.exists(a):
            preds[name + "_apsel"] = pd.read_csv(a).set_index("pixel_id").loc[va.pixel_id, cols].values
            fam[name + "_apsel"] = fam[name]
    for d in sorted(glob.glob(f"{T}/neural/*/run.json")):
        name = os.path.basename(os.path.dirname(d))
        fs = sorted(glob.glob(f"{os.path.dirname(d)}/val_predictions_seed*.csv.gz"))
        ps = [pd.read_csv(f).set_index("pixel_id").loc[va.pixel_id, cols].values for f in fs]
        preds[name], fam[name] = np.mean(ps, 0), "neural"
        preds[name + "__seeds"] = ps
    s = pd.read_csv(C.SINR_VAL)
    piv = s.pivot(index="pixel_id", columns="dataset_species_id", values="prior_probability")
    piv = piv[lab.dataset_species_id.tolist()]
    has = va.pixel_id.isin(piv.index).values
    sinr = np.full((len(va), len(lab)), np.nan)
    sinr[has] = piv.loc[va.pixel_id[has]].values
    # label check: B026 'label' equals our core19 one-hot on shared rows
    lb = s.pivot(index="pixel_id", columns="dataset_species_id", values="label")[lab.dataset_species_id.tolist()]
    assert (lb.loc[va.pixel_id[has]].values == C.Y(va[has], lab)).all(), "SINR labels disagree with manifest labels"
    return preds, fam, sinr, has


LOCATION_ONLY = {"sinrext__xgb", "satclip__xgb", "offset_loc__xgb"}


def is_image(name):
    if name in LOCATION_ONLY or name.startswith(("loc", "offset_", "gated")) or name.endswith("__seeds"):
        return False
    base = name.split("__")[0]
    return "_loc" not in base and "sinrext" not in base and "satclip" not in base


def loc_reference(name, fam):
    esi = "_esi" if "esi" in name else ""
    if fam == "neural":
        return ("locnet_nocw" if "nocw" in name else "locnet") + esi
    return "locesi__xgb" if (esi and fam == "xgb") else FAMILY_LOC.get(fam)


def early_partner(name):
    if "__" in name:
        base, model = name.split("__", 1)
        return f"{base}_loc__{model}"
    return f"{name}_loc"


def headline(va, Y, preds, fam, sinr, has, n_boot):
    rows = []
    regions = [("all", np.ones(len(va), bool), 1), ("Karnataka", va.region.eq("Karnataka").values, 5),
               ("Rajasthan", va.region.eq("Rajasthan").values, 5)]
    g = va.loc_group.values
    for name in sorted(preds):
        if not is_image(name) or name.endswith("_apsel"):
            continue
        locname = loc_reference(name, fam[name])
        if locname not in preds:
            continue
        p_img, p_loc = preds[name], preds[locname]
        fused_a, w_a = C.crossfit_late_fusion(Y, p_img, p_loc, g)
        fused_c = np.full_like(p_img, np.nan)
        fused_c[has], w_c = C.crossfit_late_fusion(Y[has], p_img[has], sinr[has], g[has])
        e = early_partner(name)
        for reg, m, mp in regions:
            mc = m & has
            base = dict(image_arm=name, family=fam[name], region=reg,
                        img_only_ap=C.macro_ap(Y[m], p_img[m], mp)[0], coords_only_ap=C.macro_ap(Y[m], p_loc[m], mp)[0])
            r = C.cluster_bootstrap_delta(Y[m], fused_a[m], p_loc[m], g[m], n_boot, min_pos=mp)
            rows.append(dict(base, comparison="(a) late fusion with coords model - coords model", weight_img=str(w_a), **r))
            if e in preds:
                r = C.cluster_bootstrap_delta(Y[m], preds[e][m], p_loc[m], g[m], n_boot, min_pos=mp)
                rows.append(dict(base, comparison="(b) early fusion img+coords - coords model", early_arm=e, **r))
            r = C.cluster_bootstrap_delta(Y[mc], fused_c[mc], sinr[mc], g[mc], n_boot, min_pos=mp)
            rows.append(dict(base, comparison="(c) late fusion with SINR target-only - SINR", weight_img=str(w_c),
                             img_only_ap_sinr_rows=C.macro_ap(Y[mc], p_img[mc], mp)[0], **r))
    return pd.DataFrame(rows)


def d1(va, Y, preds, sinr, has, n_boot, pos_mask=None, rows_mask=None):
    out, per = [], {}
    obs = va.observed_species_id.values
    g = va.loc_group.values
    items = [(k, v) for k, v in preds.items() if not k.endswith("__seeds")] + [("sinr_target_only", sinr)]
    for name, p in items:
        m = has if name == "sinr_target_only" else np.ones(len(va), bool)
        if rows_mask is not None:
            m = m & rows_mask
        idx = np.where(m)[0]
        w, n = C.within_location_pairs(Y[idx], p[idx], g[idx], obs[idx], None if pos_mask is None else pos_mask[idx])
        s, auc, keep = C.within_location_auc(w, n, n_boot=n_boot)
        out.append(dict(model=name, **s))
        per[name] = pd.Series(np.where(np.isin(np.arange(len(auc)), keep), auc, np.nan))
    return pd.DataFrame(out), pd.DataFrame(per)


def strata(va):
    t = pd.read_csv(f"{C.DATA}/inputs/tree_metadata.csv")
    t["pixel_id"] = t.tree_id.str.rsplit("_", n=1).str[0]
    a = t.groupby("pixel_id").agg(trees_in_pixel=("tree_id", "size"), crown_diameter_m=("tree_crown_diameter", "max"),
                                  detection_confidence=("tree_confidence", "max"))
    s = va[["pixel_id"]].merge(a, on="pixel_id", how="left")
    c = f"{T}/s2_3x3_features/ndvi_contrast.csv"
    if os.path.exists(c):
        s = s.merge(pd.read_csv(c)[["pixel_id", "ndvi_contrast"]], on="pixel_id", how="left")
    st = {}
    for col in ["crown_diameter_m", "detection_confidence", "ndvi_contrast"]:
        if col in s:
            st[col] = pd.qcut(s[col], 4, labels=["Q1", "Q2", "Q3", "Q4"]).astype(str).values
    st["trees_in_pixel"] = np.where(s.trees_in_pixel.fillna(1) >= 2, "2+", "1")
    # positive control: Meta 1 m canopy cover over the exact 10 m pixel and ESA
    # WorldCover class - the main dominance stratifiers
    pc = f"{C.DATA}/positive_control_20261025/labels.csv"
    if os.path.exists(pc):
        s = s.merge(pd.read_csv(pc)[["pixel_id", "canopy_cover", "wc_class"]], on="pixel_id", how="left")
        cc = s.canopy_cover.values
        st["canopy_cover"] = np.select([cc == 0, cc < 0.25, cc < 0.5, cc >= 0.5], ["0", "(0,0.25)", "[0.25,0.5)", ">=0.5"], "nan")
        wc = {10: "tree", 20: "shrub", 30: "grass", 40: "cropland", 50: "built-up", 60: "bare", 80: "water"}
        st["worldcover"] = s.wc_class.map(wc).fillna("other").values
    return st, s


def d2(va, Y, preds, n_boot, arms):
    st, raw = strata(va)
    rows = []
    for var, lab_ in st.items():
        for level in sorted(set(lab_) - {"nan"}):
            m = lab_ == level
            for name in arms:
                if name not in preds:
                    continue
                p = preds[name]
                ok = [k for k in range(Y.shape[1]) if 5 <= Y[m, k].sum() < m.sum()]
                aps = [C.fast_ap(Y[m, k], p[m, k]) for k in ok]
                aucs = [roc_auc_score(Y[m, k], p[m, k]) for k in ok]
                prev = [Y[m, k].mean() for k in ok]
                w, n = C.within_location_pairs(Y, p, va.loc_group.values, va.observed_species_id.values, pos_mask=m)
                s, _, _ = C.within_location_auc(w, n, n_boot=200)
                rows.append(dict(variable=var, stratum=level, model=name, n_pixels=int(m.sum()), n_species=len(ok),
                                 macro_ap=np.mean(aps), macro_prevalence=np.mean(prev), macro_ap_lift=np.mean(np.array(aps) / np.array(prev)),
                                 macro_auroc=np.mean(aucs), d1_within_loc_auc=s["macro_auc"], d1_ci_lo=s["ci_lo"],
                                 d1_ci_hi=s["ci_hi"], d1_pairs=s["n_pairs"],
                                 range=f"{raw[var][m].min():.3g}-{raw[var][m].max():.3g}" if var in raw and var != "trees_in_pixel" else ""))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--only", default="", help="comma list of sections: headline,d1,d2,arms,neural")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    va, lab = C.split("val"), C.labels()
    Y = C.Y(va, lab)
    preds, fam, sinr, has = load_preds(va, lab)
    secs = set(a.only.split(",")) if a.only else {"headline", "d1", "d2", "arms", "neural"}
    if "arms" in secs:
        rows = []
        for name, p in sorted(preds.items()):
            if name.endswith("__seeds"):
                continue
            r = dict(arm=name, family=fam.get(name), macro_ap_all=C.macro_ap(Y, p)[0],
                     macro_ap_sinr_rows=C.macro_ap(Y[has], p[has])[0])
            for reg in ["Karnataka", "Rajasthan"]:
                m = va.region.eq(reg).values
                r[f"macro_ap_{reg}"], r[f"n_species_{reg}"] = C.macro_ap(Y[m], p[m], 5)
            rows.append(r)
        rows.append(dict(arm="sinr_target_only", family="prior", macro_ap_sinr_rows=C.macro_ap(Y[has], sinr[has])[0],
                         **{f"macro_ap_{reg}": C.macro_ap(Y[has & va.region.eq(reg).values], sinr[has & va.region.eq(reg).values], 5)[0]
                            for reg in ["Karnataka", "Rajasthan"]}))
        pd.DataFrame(rows).to_csv(f"{a.out}/arms_macro_ap.csv", index=False)
        per = pd.DataFrame({k: C.per_species_ap(Y, v) for k, v in preds.items() if not k.endswith("__seeds")})
        per.insert(0, "species", lab.target_label); per.insert(1, "val_pos", Y.sum(0))
        per.to_csv(f"{a.out}/arms_per_species_ap.csv", index=False)
    if "neural" in secs:
        rows = []
        for name in preds:
            if name.endswith("__seeds"):
                for i, p in enumerate(preds[name]):
                    rows.append(dict(arm=name[:-7], seed_index=i, macro_ap=C.macro_ap(Y, p)[0]))
        if rows:
            pd.DataFrame(rows).to_csv(f"{a.out}/neural_per_seed.csv", index=False)
    if "headline" in secs:
        headline(va, Y, preds, fam, sinr, has, a.n_boot).to_csv(f"{a.out}/headline_deltas.csv", index=False)
    if "d1" in secs:
        s, per = d1(va, Y, preds, sinr, has, a.n_boot)
        s.to_csv(f"{a.out}/d1_within_location_auc.csv", index=False)
        per.insert(0, "species", lab.target_label)
        per.to_csv(f"{a.out}/d1_within_location_auc_per_species.csv", index=False)
        for reg in ["Karnataka", "Rajasthan"]:
            s, _ = d1(va, Y, preds, sinr, has, 300, rows_mask=va.region.eq(reg).values)
            s.to_csv(f"{a.out}/d1_within_location_auc_{reg}.csv", index=False)
    if "d2" in secs:
        arms = [x for x in ["s2f4dt__xgb", "s2f4dt__mlp", "loc__xgb", "s2f4dt_loc__xgb", "tempcnn_nocw_dt",
                            "tempcnn_nocw_dt_loc", "locnet_nocw", "s2wcentredt__xgb", "s2wall9dt__xgb",
                            "tempcnn_nocw_s2wall9dt"] if x in preds]
        d2(va, Y, preds, a.n_boot, arms).to_csv(f"{a.out}/d2_strata.csv", index=False)
    json.dump(dict(n_val=len(va), n_val_with_sinr=int(has.sum()), n_groups=int(va.loc_group.nunique()),
                   arms=sorted(k for k in preds if not k.endswith("__seeds"))), open(f"{a.out}/eval_meta.json", "w"), indent=1)


if __name__ == "__main__":
    main()

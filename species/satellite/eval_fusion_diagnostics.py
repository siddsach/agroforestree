"""(clean labels), D7 (per-species, complementarity, oracle), D8 (fusion study), all validation only,
with paired location-group bootstrap CIs (D10).

Usage: eval_fusion_diagnostics.py OUT_DIR [--n-boot 1000]

Pairs (S2 model, location model) on identical rows. Post-hoc fusion methods (2-fold cross-fit over validation location
groups: tuned on one half, scored on the other, never on the rows being scored):
  scalar     one convex logit weight for all species (as B027)
  (i)        one convex logit weight per species
  (ii)       stacking: per-species logistic regression on [logit s2, logit loc, logit s2 * logit loc] (L2, C=1)
  (iii)      Bayes: logit(loc posterior) + [logit(p_s2) - logit(prior the S2 model was trained under)]; no tuning.
             Balanced models (XGBoost scale_pos_weight, MLP/TempCNN pos_weight) have implied prior 0.5; no-class-weight
             nets have the train prevalence. Location posteriors from balanced models are shifted back by the train
             prior odds (a per-species constant, so within-species ranking = logit_loc + LR_s2).
Trained fusion arms are compared with their matched location-only model: (iv) offset_s2__xgb vs offset_loc__xgb,
(v) S2 + SINR-external / SatCLIP embedding vs the embedding alone, (vi) gated nets vs the matching location net.
"""
import argparse, json, os, sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features_common as C
from eval_diagnostics import load_preds, strata

BALANCED = lambda name: "nocw" not in name and name != "sinr_target_only"  # noqa: E731


def folds(groups, seed=0):
    g = pd.factorize(groups)[0]
    return np.random.default_rng(seed).permutation(g.max() + 1)[g] % 2


def per_species_weights(Y, ps, pl, groups, grid=np.round(np.arange(0, 1.0001, 0.05), 2)):
    f = folds(groups)
    out = np.zeros_like(ps)
    ls, ll = C.logit(ps), C.logit(pl)
    for k in range(Y.shape[1]):
        for h in (0, 1):
            t, a = f != h, f == h
            if Y[t, k].sum() == 0:
                w = 0.5
            else:
                w = max(grid, key=lambda w: C.fast_ap(Y[t, k], w * ls[t, k] + (1 - w) * ll[t, k]))
            out[a, k] = w * ls[a, k] + (1 - w) * ll[a, k]
    return out


def stacking(Y, ps, pl, groups):
    f = folds(groups)
    out = np.zeros_like(ps)
    ls, ll = C.logit(ps), C.logit(pl)
    for k in range(Y.shape[1]):
        X = np.column_stack([ls[:, k], ll[:, k], ls[:, k] * ll[:, k]])
        X = (X - X.mean(0)) / (X.std(0) + 1e-9)
        for h in (0, 1):
            t, a = f != h, f == h
            if Y[t, k].sum() < 2:
                out[a, k] = ls[a, k] + ll[a, k]
                continue
            m = LogisticRegression(C=1.0, max_iter=1000).fit(X[t], Y[t, k])
            out[a, k] = m.decision_function(X[a])
    return out


def bayes(ps, pl, prior_tr, s2_name, loc_name):
    lr = C.logit(ps) - (0.0 if BALANCED(s2_name) else C.logit(prior_tr))
    post = C.logit(pl) + (C.logit(prior_tr) if BALANCED(loc_name) else 0.0)
    return post + lr


def compare(Y, a, b, g, n_boot, mp=1):
    return C.cluster_bootstrap_delta(Y, a, b, g, n_boot, min_pos=mp)


def regions(va, has=None):
    base = np.ones(len(va), bool) if has is None else has
    return [("all", base, 1), ("Karnataka", base & va.region.eq("Karnataka").values, 5),
            ("Rajasthan", base & va.region.eq("Rajasthan").values, 5)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    va, tr, lab = C.split("val"), C.split("train"), C.labels()
    Y = C.Y(va, lab)
    prior_tr = C.Y(tr, lab).mean(0)
    preds, fam, sinr, has = load_preds(va, lab)
    preds["sinr_target_only"] = sinr
    g = va.loc_group.values
    pairs = [("s2f4__xgb", "loc__xgb"), ("s2f4__mlp", "loc__mlp"), ("tempcnn", "locnet"),
             ("tempcnn_nocw", "locnet_nocw"), ("s2f4__xgb", "sinr_target_only"), ("tempcnn_nocw", "sinr_target_only"),
             ("s2f1__xgb", "loc__xgb"), ("s2f1__xgb", "sinr_target_only"), ("ae3y__xgb", "loc__xgb"),
             ("s2f4dt__xgb", "loc__xgb"), ("s2f4dt__mlp", "loc__mlp"), ("tempcnn_nocw_dt", "locnet_nocw"),
             ("tempcnn_nocw_dt", "sinr_target_only"), ("s2f4dt__xgb", "sinr_target_only"), ("tempcnn_dt", "locnet"),
             ("tempcnn_nocw_dt_esi", "locnet_nocw_esi"), ("tempcnn_nocw_dt_esi", "sinr_target_only"),
             ("s2f4dtesi__xgb", "locesi__xgb"), ("s2wall9dt__xgb", "loc__xgb"), ("tempcnn_nocw_s2wall9dt", "locnet_nocw")]
    rows, fused_store = [], {}
    for s2, lc in pairs:
        if s2 not in preds or lc not in preds:
            continue
        m0 = has if lc == "sinr_target_only" else np.ones(len(va), bool)
        idx = np.where(m0)[0]
        ps, pl, Yi, gi = preds[s2][idx], preds[lc][idx], Y[idx], g[idx]
        sc, wsc = C.crossfit_late_fusion(Yi, ps, pl, gi)
        methods = {"scalar logit mix (B027)": C.logit(sc), "(i) per-species weights": per_species_weights(Yi, ps, pl, gi),
                   "(ii) stacking + interaction": stacking(Yi, ps, pl, gi),
                   "(iii) Bayes prior x likelihood ratio": bayes(ps, pl, prior_tr, s2, lc)}
        for meth, sc_ in methods.items():
            full = np.full(Y.shape, np.nan); full[idx] = sc_
            fused_store[(s2, lc, meth)] = full
            for reg, m, mp in regions(va, m0):
                r = compare(Y[m], full[m], preds[lc][m], g[m], a.n_boot, mp)
                rows.append(dict(s2_model=s2, location_model=lc, method=meth, region=reg,
                                 s2_only_ap=C.macro_ap(Y[m], preds[s2][m], mp)[0], **r))
    trained = [("(iv) offset model: S2 trees on fixed OOF coords logit", "offset_s2__xgb", "offset_loc__xgb"),
               ("(iv) offset model vs coords XGBoost (loc__xgb)", "offset_s2__xgb", "loc__xgb"),
               ("(v) S2 + SINR-external embedding (XGBoost)", "s2f4_sinrext__xgb", "sinrext__xgb"),
               ("(v) S2 + SatCLIP embedding (XGBoost)", "s2f4_satclip__xgb", "satclip__xgb"),
               ("(v) TempCNN + SINR-external embedding branch", "tempcnn_sinrext_loc", "locnet_sinrext"),
               ("(b) TempCNN + coords branch (early fusion)", "tempcnn_loc", "locnet"),
               ("(b) TempCNN no-cw + coords branch", "tempcnn_nocw_loc", "locnet_nocw"),
               ("(vi) gated TempCNN/coords", "gated", "locnet"),
               ("(vi) gated TempCNN/coords no-cw", "gated_nocw", "locnet_nocw"),
               ("(vi) gated TempCNN/SINR-external emb", "gated_sinrext", "locnet_sinrext"),
               ("(vi) gated TempCNN/SINR-external emb no-cw", "gated_sinrext_nocw", "locnet_sinrext_nocw"),
               ("(iv) offset model [dt features]", "offset_s2dt__xgb", "offset_locdt__xgb"),
               ("(v) S2 + SINR-external embedding (XGBoost) [dt]", "s2f4dt_sinrext__xgb", "sinrext__xgb"),
               ("(b) TempCNN no-cw + coords branch [dt]", "tempcnn_nocw_dt_loc", "locnet_nocw"),
               ("(b) TempCNN no-cw + coords branch [dt, inner-ES]", "tempcnn_nocw_dt_esi_loc", "locnet_nocw_esi"),
               ("(vi) gated TempCNN/coords no-cw [dt]", "gated_nocw_dt", "locnet_nocw"),
               ("(vi) gated TempCNN/coords no-cw [dt, inner-ES]", "gated_nocw_dt_esi", "locnet_nocw_esi"),
               ("(vi) gated TempCNN/SINR-external emb no-cw [dt]", "gated_sinrext_nocw_dt", "locnet_sinrext_nocw"),
               ("(b) XGBoost S2 + coords [dt]", "s2f4dt_loc__xgb", "loc__xgb"),
               ("(b) XGBoost S2 + coords [dt, inner-ES]", "s2f4dtesi_loc__xgb", "locesi__xgb")]
    for meth, f_, lc in trained:
        if f_ not in preds or lc not in preds:
            continue
        for reg, m, mp in regions(va):
            r = compare(Y[m], preds[f_][m], preds[lc][m], g[m], a.n_boot, mp)
            rows.append(dict(s2_model=f_, location_model=lc, method=meth, region=reg, **r))
    pd.DataFrame(rows).to_csv(f"{a.out}/d8_fusion.csv", index=False)

    # D6 clean-label subset
    fl = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../analysis_outputs/"
                     "b029_t132_tree_location_audit_20261024/tree_flags.csv.gz"),
                     usecols=["pixel_id", "F1_tree_outside_pixel", "F2b_occluder", "F3_nearer_crown_at_centre",
                              "F4_low_confidence", "any_strong_flag"])
    strong = fl[["F1_tree_outside_pixel", "F2b_occluder", "F3_nearer_crown_at_centre", "F4_low_confidence"]].any(axis=1)
    assert (strong == fl.any_strong_flag).all(), "any_strong_flag != F1|F2b|F3-nearer|F4 (T132 definition)"
    pf = fl.assign(strong=strong).groupby("pixel_id").strong.any()
    audited = va.pixel_id.isin(pf.index).values
    flagged = va.pixel_id.map(pf).fillna(True).astype(bool).values
    subsets = {"all val": np.ones(len(va), bool), "clean (audited, no strong flag)": audited & ~flagged,
               "flagged or unaudited": flagged}
    rows = []
    comps = [("late scalar", "s2f4__xgb", "loc__xgb"), ("late scalar", "tempcnn_nocw", "locnet_nocw"),
             ("late scalar", "tempcnn_nocw", "sinr_target_only"), ("late scalar", "s2f4__xgb", "sinr_target_only"),
             ("early", "s2f4_loc__xgb", "loc__xgb"), ("early", "tempcnn_nocw_loc", "locnet_nocw"),
             ("img only", "s2f4__xgb", "loc__xgb"), ("img only", "tempcnn_nocw", "locnet_nocw"),
             ("late scalar", "tempcnn_nocw_dt", "locnet_nocw"), ("late scalar", "tempcnn_nocw_dt", "sinr_target_only"),
             ("late scalar", "s2f4dt__xgb", "loc__xgb"), ("early", "tempcnn_nocw_dt_loc", "locnet_nocw"),
             ("img only", "tempcnn_nocw_dt", "locnet_nocw")]
    for sub, sm in subsets.items():
        for kind, s2, lc in comps:
            if s2 not in preds or lc not in preds:
                continue
            m = sm & (has if lc == "sinr_target_only" else True)
            p = fused_store.get((s2, lc, "scalar logit mix (B027)")) if kind == "late scalar" else preds[s2]
            if p is None:
                continue
            r = compare(Y[m], p[m], preds[lc][m], g[m], a.n_boot)
            rows.append(dict(subset=sub, kind=kind, s2_model=s2, location_model=lc, n_pos=int(Y[m].sum()), **r))
    pd.DataFrame(rows).to_csv(f"{a.out}/d6_clean_labels.csv", index=False)

    # D7 per-species deltas, complementarity, oracle
    rows, comp = [], []
    core = Y.sum(1) == 1
    for s2, lc in [("s2f4__xgb", "loc__xgb"), ("tempcnn_nocw", "locnet_nocw"), ("tempcnn_nocw", "sinr_target_only"),
                   ("s2f1__xgb", "sinr_target_only"), ("tempcnn_nocw_dt", "locnet_nocw"),
                   ("tempcnn_nocw_dt", "sinr_target_only"), ("s2f4dt__xgb", "loc__xgb")]:
        if s2 not in preds or lc not in preds:
            continue
        m = has if lc == "sinr_target_only" else np.ones(len(va), bool)
        ps, pl = preds[s2], preds[lc]
        best = fused_store.get((s2, lc, "(ii) stacking + interaction"))
        for k, sp in enumerate(lab.target_label):
            yk = Y[m, k]
            rows.append(dict(s2_model=s2, location_model=lc, species=sp, val_pos=int(yk.sum()),
                             prevalence=float(yk.mean()), ap_s2=C.fast_ap(yk, ps[m, k]), ap_loc=C.fast_ap(yk, pl[m, k]),
                             ap_stacked=C.fast_ap(yk, best[m, k]) if best is not None else np.nan))
        mm = m & core
        yt = Y[mm].argmax(1)
        for kk in (1, 3):
            rs = np.argsort(-ps[mm], 1)[:, :kk]; rl = np.argsort(-pl[mm], 1)[:, :kk]
            s_ok = (rs == yt[:, None]).any(1); l_ok = (rl == yt[:, None]).any(1)
            comp.append(dict(s2_model=s2, location_model=lc, top_k=kk, n=int(mm.sum()), s2_right=float(s_ok.mean()),
                             loc_right=float(l_ok.mean()), both=float((s_ok & l_ok).mean()),
                             s2_right_loc_wrong=float((s_ok & ~l_ok).mean()), loc_right_s2_wrong=float((~s_ok & l_ok).mean()),
                             neither=float((~s_ok & ~l_ok).mean()), oracle_either=float((s_ok | l_ok).mean())))
        # oracle AP: per species percentile ranks; positives take the better rank, negatives the better (lower) one
        rk = lambda p: pd.DataFrame(p).rank(pct=True).values  # noqa: E731
        Rs, Rl = rk(ps[m]), rk(pl[m])
        orc = np.where(Y[m] == 1, np.maximum(Rs, Rl), np.minimum(Rs, Rl))
        comp.append(dict(s2_model=s2, location_model=lc, top_k="oracle macro AP", n=int(m.sum()),
                         s2_right=C.macro_ap(Y[m], ps[m])[0], loc_right=C.macro_ap(Y[m], pl[m])[0],
                         oracle_either=C.macro_ap(Y[m], orc)[0],
                         both=C.macro_ap(Y[m], best[m])[0] if best is not None else np.nan))
    d = pd.DataFrame(rows)
    d["delta_stacked_minus_loc"] = d.ap_stacked - d.ap_loc
    d["delta_s2_minus_loc"] = d.ap_s2 - d.ap_loc
    d.to_csv(f"{a.out}/d7_per_species.csv", index=False)
    pd.DataFrame(comp).to_csv(f"{a.out}/d7_complementarity.csv", index=False)
    # D2 gap per stratum (canopy cover, WorldCover, crown, confidence, trees, NDVI contrast): S2-only, location-only,
    # scalar late fusion, paired delta (fused - location) with location-group bootstrap CI; species with >= 5
    # positives in the stratum
    st, _ = strata(va)
    rows = []
    for s2, lc in [("tempcnn_nocw_dt", "locnet_nocw"), ("s2f4dt__xgb", "loc__xgb"), ("tempcnn_nocw_dt", "sinr_target_only"),
                   ("tempcnn_nocw", "locnet_nocw")]:
        fz = fused_store.get((s2, lc, "scalar logit mix (B027)"))
        if fz is None:
            continue
        for var, levels in st.items():
            for level in sorted(set(levels) - {"nan"}):
                m = (levels == level) & ~np.isnan(fz[:, 0])
                if m.sum() < 50:
                    continue
                r = compare(Y[m], fz[m], preds[lc][m], g[m], a.n_boot, 5)
                rows.append(dict(variable=var, stratum=level, s2_model=s2, location_model=lc, n_pixels=int(m.sum()),
                                 s2_only_ap=C.macro_ap(Y[m], preds[s2][m], 5)[0], **r))
    pd.DataFrame(rows).to_csv(f"{a.out}/d2_gap_by_stratum.csv", index=False)
    json.dump(dict(n_val=len(va), clean=int(subsets["clean (audited, no strong flag)"].sum()),
                   flagged_or_unaudited=int(flagged.sum()), unaudited=int((~audited).sum())),
              open(f"{a.out}/fusion_meta.json", "w"), indent=1)


if __name__ == "__main__":
    main()

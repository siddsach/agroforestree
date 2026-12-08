"""D9: spatial autocorrelation range of species labels and a cheap check of alternative spatial evaluation
designs. Uses the seed-42 train + val pixels only (test rows never loaded).

Usage: spatial_autocorrelation.py correlogram OUT_DIR
       spatial_autocorrelation.py cv OUT_DIR --scheme {block1km,blockR,district} [--range-km R] [--folds 5]

correlogram: pairs within 30 km exactly (haversine BallTree) + 3M uniformly random pairs; distance bins from 0 to
1,000 km; per bin: P(same species) and, per species k, the co-occurrence ratio P(j is k | i is k) / prevalence_k in
the region of i (pooled over core19 species, weighted by pairs), within-region pairs only. 95% CI by resampling
location groups (200 replicates, pair weights). The range is reported as the smallest distance from which the pooled
ratio stays within 10% of 1 (the regional baseline).
cv: K-fold group CV over train+val. block1km = 1 km grid cells (no buffer; like the current split); blockR = R km cells
and, for each test fold, training pixels within R km of any test pixel are dropped (buffer); district = groups are
districts (first pixel_id token). Arms (XGBoost, Stage 1 hyperparameters, scale_pos_weight, early stopping on an inner
15% group split of the training fold - the test fold is never used for selection): coords-only, S2 f4, S2 f4 + coords,
and the late scalar logit mix of S2 and coords (weight chosen on the inner split). Metric: macro AP over species with
>= 5 test positives, per fold and pooled.
"""
import argparse, json, os, sys
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.neighbors import BallTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features_common as C

R_EARTH = 6371.0088
BINS = np.array([0, 0.05, 0.15, 0.3, 0.6, 1, 2, 3, 5, 7.5, 10, 15, 20, 30, 50, 75, 100, 150, 200, 300, 500, 1000])


def pooled():
    d = pd.concat([C.split("train"), C.split("val")], ignore_index=True)
    return d


def correlogram(out):
    d = pooled()
    lab = C.labels()
    Y = C.Y(d, lab)
    sp = np.where(Y.sum(1) == 1, Y.argmax(1), -1)  # core19 index or -1 (non-core19)
    obs = d.observed_species_id.values
    reg = d.region.values
    X = np.radians(np.column_stack([d.latitude, d.longitude]))
    tree = BallTree(X, metric="haversine")
    ind, dist = tree.query_radius(X, r=30 / R_EARTH, return_distance=True)
    I = np.concatenate([np.full(len(j), i) for i, j in enumerate(ind)])
    J = np.concatenate(ind); D = np.concatenate(dist) * R_EARTH
    keep = I < J
    I, J, D = I[keep], J[keep], D[keep]
    rng = np.random.default_rng(0)
    a, b = rng.integers(0, len(d), 3_000_000), rng.integers(0, len(d), 3_000_000)
    ok = a != b
    a, b = a[ok], b[ok]
    lat, lon = X[:, 0], X[:, 1]
    hav = np.sin((lat[b] - lat[a]) / 2) ** 2 + np.cos(lat[a]) * np.cos(lat[b]) * np.sin((lon[b] - lon[a]) / 2) ** 2
    Dr = 2 * R_EARTH * np.arcsin(np.sqrt(hav))
    far = Dr >= 30
    # exact pairs below 30 km (weight 1) + random pairs >= 30 km (weight = all-pairs / sampled-pairs)
    w_far = (len(d) * (len(d) - 1) / 2) / len(a)
    I = np.r_[I, a[far]]; J = np.r_[J, b[far]]; D = np.r_[D, Dr[far]]
    W = np.r_[np.ones(keep.sum()), np.full(far.sum(), w_far)]
    same_reg = reg[I] == reg[J]
    I, J, D, W = I[same_reg], J[same_reg], D[same_reg], W[same_reg]
    prev = {r: Y[reg == r].mean(0) for r in np.unique(reg)}
    rows = []
    gid = pd.factorize(d.loc_group)[0]
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        m = (D >= lo) & (D < hi)
        if m.sum() == 0:
            continue
        i, j, w = I[m], J[m], W[m]
        same = (obs[i] == obs[j]).astype(float)
        # co-occurrence ratio, symmetric: count each pair from both ends for core19 species
        num, den = 0.0, 0.0
        for x, y in ((i, j), (j, i)):
            c = sp[x] >= 0
            pk = np.array([prev[r][k] for r, k in zip(reg[x[c]], sp[x[c]])])
            num += np.sum(w[c] * (sp[y[c]] == sp[x[c]]))
            den += np.sum(w[c] * pk)
        # bootstrap over location groups of i (approximate: resample groups, reweight pairs)
        G = gid.max() + 1
        boots = []
        for _ in range(200):
            cnt = np.bincount(rng.integers(0, G, G), minlength=G).astype(float)
            ww = w * cnt[gid[i]] * cnt[gid[j]]
            n_, d_ = 0.0, 0.0
            for x, y in ((i, j), (j, i)):
                c = sp[x] >= 0
                pk = np.array([prev[r][k] for r, k in zip(reg[x[c]], sp[x[c]])])
                n_ += np.sum(ww[c] * (sp[y[c]] == sp[x[c]]))
                d_ += np.sum(ww[c] * pk)
            boots.append(n_ / d_ if d_ else np.nan)
        rows.append(dict(bin_lo_km=lo, bin_hi_km=hi, pairs=int(m.sum()), weighted_pairs=float(w.sum()),
                         p_same_species=float(np.sum(w * same) / w.sum()), cooccurrence_ratio=num / den,
                         ratio_ci_lo=float(np.nanpercentile(boots, 2.5)), ratio_ci_hi=float(np.nanpercentile(boots, 97.5)),
                         exact=bool(hi <= 30)))
    t = pd.DataFrame(rows)
    within = (t.cooccurrence_ratio - 1).abs() <= 0.10
    rng_km = None
    for k in range(len(t)):
        if within.iloc[k:].all():
            rng_km = float(t.bin_lo_km.iloc[k]); break
    # baseline P(same species) for random within-region pairs
    t.to_csv(f"{out}/d9_correlogram.csv", index=False)
    json.dump(dict(n_pixels=len(d), range_km_ratio_within_10pct=rng_km,
                   exact_pairs_lt_30km=int(keep.sum()), random_pairs=int(len(a))), open(f"{out}/d9_correlogram.json", "w"), indent=1)
    print(t.round(4).to_string(index=False)); print("range_km", rng_km)


def xgb_fit(Xtr, y, Xes, yes, threads):
    import xgboost as xgb
    n_pos = y.sum()
    m = xgb.XGBClassifier(n_estimators=500, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                          eval_metric="aucpr", early_stopping_rounds=30, random_state=42, n_jobs=threads,
                          scale_pos_weight=(len(y) - n_pos) / n_pos if n_pos else 1.0)
    if yes.sum() == 0:  # no positive in the inner split: fixed 100 trees
        m.set_params(n_estimators=100, early_stopping_rounds=None)
        m.fit(Xtr, y, verbose=False)
    else:
        m.fit(Xtr, y, eval_set=[(Xes, yes)], verbose=False)
    return m


def neural_fold(arch, use_loc, Xfit, Cfit, Yfit, Xes, Ces, Yes, Xte, Cte, seed=42):
    """No-class-weight shared multi-label net (neural.Net), epoch chosen on the inner split; test fold scored."""
    import argparse as _a
    import neural as N
    a = _a.Namespace(arch=arch, loc=use_loc, no_class_weight=True)
    p, info, _ = N.run(a, seed, Xfit, Xte, Cfit, Cte, Yfit, np.zeros((len(Xte), Yfit.shape[1]), int), es=(Xes, Ces, Yes))
    return p


def cv_neural(out, scheme, range_km, n_folds, features, tag):
    import torch
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    d = pooled()
    lab = C.labels()
    Y = C.Y(d, lab)
    S = C.npz_features(features, d.pixel_id.tolist(), "series").astype(np.float32)
    Cc = C.coord_features(d)
    lat, lon = d.latitude.values, d.longitude.values
    if scheme == "district":
        groups = d.pixel_id.str.split("_").str[0].values
    else:
        size = 1.0 if scheme == "block1km" else range_km
        ky = np.floor(lat * 111.32 / size).astype(int)
        kx = np.floor(lon * 111.32 * np.cos(np.radians(lat)) / size).astype(int)
        groups = np.char.add(np.char.add(ky.astype(str), "_"), kx.astype(str))
    X = np.radians(np.column_stack([lat, lon]))
    P = {k: np.full(Y.shape, np.nan) for k in ["locnet", "tempcnn", "tempcnn_loc"]}
    rows = []
    for f, (itr, ite) in enumerate(GroupKFold(n_folds).split(S, groups=groups)):
        if scheme == "blockR":
            dmin = BallTree(X[ite], metric="haversine").query(X[itr], k=1)[0][:, 0] * R_EARTH
            itr = itr[dmin > range_km]
        a_, b_ = next(GroupShuffleSplit(1, test_size=0.15, random_state=f).split(itr, groups=groups[itr]))
        ifit, ies = itr[a_], itr[b_]
        m, sd = S[ifit].mean((0, 1)), np.clip(S[ifit].std((0, 1)), 1e-6, None)
        cm, cs = Cc[ifit].mean(0), Cc[ifit].std(0)
        Sx, Cx = (S - m) / sd, (Cc - cm) / cs
        Z = np.zeros((len(d), 1, 1), np.float32)
        for name, arch, use_loc, XX in [("locnet", "loc", False, Z), ("tempcnn", "tempcnn", False, Sx),
                                        ("tempcnn_loc", "tempcnn", True, Sx)]:
            P[name][ite] = neural_fold(arch, use_loc, XX[ifit], Cx[ifit], Y[ifit].astype(np.float32), XX[ies], Cx[ies],
                                       Y[ies], XX[ite], Cx[ite])
        r = dict(scheme=scheme, fold=f, n_train=len(itr), n_test=len(ite))
        for name in P:
            r[f"ap_{name}"], r["n_species"] = C.macro_ap(Y[ite], P[name][ite], 5)
        rows.append(r)
        print(json.dumps(r), flush=True)
    pr = dict(scheme=scheme, fold="pooled", n_test=len(d))
    for name in P:
        pr[f"ap_{name}"], pr["n_species"] = C.macro_ap(Y, P[name], 5)
    t = pd.concat([pd.DataFrame(rows), pd.DataFrame([pr])], ignore_index=True)
    t["range_km"], t["features"] = range_km, features
    t.to_csv(f"{out}/d9_cvnn_{scheme}{tag}.csv", index=False)
    np.savez_compressed(f"{out}/d9_cvnn_{scheme}{tag}_oof.npz", pixel_ids=d.pixel_id.values, **P)


def cv(out, scheme, range_km, n_folds, features, tag):
    threads = int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))
    d = pooled()
    lab = C.labels()
    Y = C.Y(d, lab)
    F = C.npz_features(features, d.pixel_id.tolist())
    Cc = C.coord_features(d)
    lat, lon = d.latitude.values, d.longitude.values
    if scheme == "district":
        groups = d.pixel_id.str.split("_").str[0].values
    else:
        size = 1.0 if scheme == "block1km" else range_km
        ky = np.floor(lat * 111.32 / size).astype(int)
        kx = np.floor(lon * 111.32 * np.cos(np.radians(lat)) / size).astype(int)
        groups = np.char.add(np.char.add(ky.astype(str), "_"), kx.astype(str))
    X = np.radians(np.column_stack([lat, lon]))
    rows, P = [], {k: np.full(Y.shape, np.nan) for k in ["coords", "s2", "s2_coords", "late"]}
    for f, (itr, ite) in enumerate(GroupKFold(n_folds).split(F, groups=groups)):
        if scheme == "blockR":
            tree = BallTree(X[ite], metric="haversine")
            dmin = tree.query(X[itr], k=1)[0][:, 0] * R_EARTH
            itr = itr[dmin > range_km]
        inner = GroupShuffleSplit(1, test_size=0.15, random_state=f).split(itr, groups=groups[itr])
        a_, b_ = next(inner)
        ifit, ies = itr[a_], itr[b_]
        for k in range(Y.shape[1]):
            y = Y[:, k]
            if y[ifit].sum() == 0:
                continue
            outs = {}
            for name, M in [("coords", Cc), ("s2", F), ("s2_coords", np.column_stack([F, Cc]))]:
                m = xgb_fit(M[ifit], y[ifit], M[ies], y[ies], threads)
                outs[name] = (m.predict_proba(M[ite])[:, 1], m.predict_proba(M[ies])[:, 1])
                P[name][ite, k] = outs[name][0]
            ws = np.round(np.arange(0, 1.0001, 0.05), 2)
            if y[ies].sum():
                w = max(ws, key=lambda w: C.fast_ap(y[ies], w * C.logit(outs["s2"][1]) + (1 - w) * C.logit(outs["coords"][1])))
            else:
                w = 0.5
            P["late"][ite, k] = 1 / (1 + np.exp(-(w * C.logit(outs["s2"][0]) + (1 - w) * C.logit(outs["coords"][0]))))
        yt = Y[ite]
        r = dict(scheme=scheme, fold=f, n_train=len(itr), n_test=len(ite), n_groups_test=len(set(groups[ite])))
        for name in P:
            r[f"ap_{name}"], r["n_species"] = C.macro_ap(yt, P[name][ite], 5)
        rows.append(r)
        print(json.dumps(r), flush=True)
    t = pd.DataFrame(rows)
    pooled_r = dict(scheme=scheme, fold="pooled", n_train=np.nan, n_test=len(d))
    for name in P:
        pooled_r[f"ap_{name}"], pooled_r["n_species"] = C.macro_ap(Y, P[name], 5)
    t = pd.concat([t, pd.DataFrame([pooled_r])], ignore_index=True)
    t["range_km"] = range_km
    t["features"] = features
    t.to_csv(f"{out}/d9_cv_{scheme}{tag}.csv", index=False)
    np.savez_compressed(f"{out}/d9_cv_{scheme}{tag}_oof.npz", pixel_ids=d.pixel_id.values, **P)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["correlogram", "cv", "cvnn"]); ap.add_argument("out")
    ap.add_argument("--scheme", default="block1km"); ap.add_argument("--range-km", type=float, default=1.0)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--features", default=f"{C.DATA}/t133/stage1_t129e/features/f4_semimonth.npz")
    ap.add_argument("--tag", default="", help="output suffix, e.g. _dt")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.cmd == "correlogram":
        correlogram(a.out)
    elif a.cmd == "cv":
        cv(a.out, a.scheme, a.range_km, a.folds, a.features, a.tag)
    else:
        cv_neural(a.out, a.scheme, a.range_km, a.folds, a.features, a.tag)


if __name__ == "__main__":
    main()

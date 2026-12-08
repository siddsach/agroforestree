"""B028 T141 fit (declared before running; no training). Called by `t141_fewshot_grid.py ATTEMPT fit OUT`.

Curves: per arm (gsv_lora, s2_tcnn, ps_tcnn, lsinr, s2_tcnn+lsinr; T146 adds ae_xgb, tessera_xgb and the 3-source late
fusion s2_tcnn+ps_tcnn+lsinr with T124 simplex weights, 0.05 grid, chosen per (k, shot seed, outer fold) on inner-validation
macro AP) and species, AP of pooled out-of-fold predictions at
k = 1/3/10/30/100/300/1000 (mean over shot seeds 42/43/44; x = realized training positives, mean over folds) plus the
all-data point (FINAL view, x = mean inner-train positives). Realized counts equal to an earlier point's (cap reached) or
to the full count are flagged and not used in fits.
Fits per arm over species with >= 4 distinct points: (a) AP = a_s + b_s log n per species; (b) AP = c_s - d_s n^-alpha,
0 <= c_s <= 1, d_s >= 0, shared alpha (joint least squares). Validation: hold out each species' largest point (all
data), refit on the rest, predict it. Bootstrap (1,000) over species for alpha, ceilings and the (a) - (b) error gap.
"""
import json
from pathlib import Path

import numpy as np

KS = [1, 3, 10, 30, 100, 300, 1000]
ARMS = ["gsv_lora", "s2_tcnn", "ps_tcnn", "lsinr", "s2_tcnn+lsinr"]
SHOTS = [42, 43, 44]
NB = 1000


def fit_power(xs, ys, alpha0=0.5):
    """Joint fit: xs, ys = lists (one per species) of arrays. Returns alpha, c (S,), d (S,), cost."""
    from scipy.optimize import least_squares
    S = len(xs)
    c0 = np.array([min(1.0, max(y) + 0.02) for y in ys])
    d0 = np.array([max(1e-3, c - min(y)) for c, y in zip(c0, ys)])
    lo = np.r_[0.01, np.zeros(S), np.zeros(S)]
    hi = np.r_[3.0, np.ones(S), np.full(S, 10.0)]

    def res(p):
        a, c, d = p[0], p[1:S + 1], p[S + 1:]
        return np.concatenate([c[i] - d[i] * x ** (-a) - y for i, (x, y) in enumerate(zip(xs, ys))])
    r = least_squares(res, np.clip(np.r_[alpha0, c0, d0], lo + 1e-9, hi - 1e-9), bounds=(lo, hi))
    return r.x[0], r.x[1:S + 1], r.x[S + 1:], float(r.cost)


def fit_loglin(x, y):
    b, a = np.polyfit(np.log(x), y, 1)
    return a, b


def simplex_late(res, subset, Y, fold_of, C, wrows, tag):
    """T124 rule (combos.py): per outer fold, simplex weights on logits (0.05 grid for <= 3 sources, first maximum of
    inner-validation macro AP), applied to that fold's test predictions."""
    import combos
    ws = {}
    for f in range(5):
        iv = res[subset[0]]["ival"][f][0]
        for a in subset:
            assert (res[a]["ival"][f][0] == iv).all(), "inner-validation rows differ"
        X = np.stack([C.logit(res[a]["ival"][f][1]) for a in subset])
        best, bw = -1.0, None
        for w in combos.simplex(len(subset), 0.05 if len(subset) <= 3 else 0.1):
            ap = C.macro_ap(Y[iv], 1 / (1 + np.exp(-np.tensordot(w, X, 1))))[0]
            if ap > best:
                best, bw = ap, w
        ws[f] = bw
        wrows.append(dict(**tag, fold=f, inner_val_ap=best, **{a: float(w) for a, w in zip(subset, bw)}))
    return combos.fuse(res, subset, ws, fold_of, C)


def fit(att, out, setup, arms=None, ks=None, curves_only=False):
    """ks / curves_only (T147 preliminary figures): a subset of budgets and no fits, for arms whose new points are
    still running."""
    ARMS_ = arms or ARMS
    KS = ks or globals()["KS"]
    BASE = sorted({b for a in ARMS_ for b in a.split("+")})
    SIMPLEX = [a for a in ARMS_ if a.count("+") >= 2]  # T146: combos.py simplex late fusion
    wrows = []
    prov, inp, C, E = setup(att)  # data tree of the attempt (for folds / pool)
    import os, pandas as pd
    from sklearn.metrics import average_precision_score
    out.mkdir(parents=True, exist_ok=False)
    os.environ["B029_DATA"] = str(att / "views" / "final" / "data")
    import importlib
    C = importlib.reload(C)  # t133d_common reads B029_DATA at import
    E = importlib.reload(E)  # FINAL view for the all-data point (E.OUT = views/final/data/t133e)
    assert str(E.OUT).endswith("views/final/data/t133e"), E.OUT
    d = E.pool()
    Y = C.Y(d)
    lab = C.labels().target_label.tolist()
    row = {p: i for i, p in enumerate(d.pixel_id)}
    fo = pd.read_csv(f"{E.OUT}/folds/folds_10km.csv").set_index("pixel_id").loc[d.pixel_id]
    fold_of = fo.fold.values
    full = np.mean([Y[(fold_of != f) & (fo[f"inner_{f}"].values != 0)].sum(0) for f in range(5)], 0)
    old_root, new_root = att / "data" / "t133e" / "fewshot", att / "t141" / "fewshot"

    def load(root, k, s, arm):
        o, iv = np.full((len(d), 19), np.nan), {}
        for f in range(5):
            z = np.load(root / f"k{k}" / f"shot{s}" / f"fold{f}" / f"{arm}.npz")
            o[[row[q] for q in z["pid_test"]]] = z["p_test"].astype(np.float64).mean(0)
            iv[f] = (np.array([row[q] for q in z["pid_ival"]]), z["p_ival"].astype(np.float64).mean(0))
        assert not np.isnan(o).any()
        return dict(oof=o, ival=iv)
    rows, shot_rows = [], []
    nreal = {}
    for k in KS:
        root = old_root if k in (1, 10, 100) else new_root
        per_fold = []
        for s in SHOTS:
            nf = []
            for f in range(5):
                sh = pd.read_csv(root / f"k{k}" / f"shot{s}" / f"fold{f}" / "shots.csv").pixel_id.map(row).values
                nf.append(Y[sh].sum(0))
            per_fold.append(np.array(nf))
            assert (np.array(nf) == per_fold[0]).all(), "realized counts must not depend on the shot seed"
        nreal[k] = per_fold[0].mean(0)
        for s in SHOTS:
            res = {a: load(root, k, s, a) for a in BASE}
            P = {a: res[a]["oof"] for a in BASE}
            if "s2_tcnn+lsinr" in ARMS_:
                P["s2_tcnn+lsinr"] = E.late(res, "s2_tcnn", "lsinr", Y, fold_of)[0]
            for a in SIMPLEX:
                P[a] = simplex_late(res, a.split("+"), Y, fold_of, C, wrows, dict(arm=a, k=k, shot_seed=s))
            for a in ARMS_:
                for j in range(19):
                    shot_rows.append(dict(arm=a, species=lab[j], k=k, shot_seed=s, ap=average_precision_score(Y[:, j], P[a][:, j])))
    res_full = E.load_block(10, d)
    Pfull = {a: res_full[a]["oof"] for a in BASE}
    if "s2_tcnn+lsinr" in ARMS_:
        Pfull["s2_tcnn+lsinr"] = E.late(res_full, "s2_tcnn", "lsinr", Y, fold_of)[0]
    for a in SIMPLEX:
        Pfull[a] = simplex_late(res_full, a.split("+"), Y, fold_of, C, wrows, dict(arm=a, k="all data", shot_seed=np.nan))
    if wrows:
        pd.DataFrame(wrows).to_csv(out / "simplex_weights.csv", index=False)
    sr = pd.DataFrame(shot_rows)
    sr.to_csv(out / "curves_per_shot_seed.csv", index=False)
    m = sr.groupby(["arm", "species", "k"]).ap.agg(["mean", "std"]).reset_index()
    curves = []
    for a in ARMS_:
        for j, s in enumerate(lab):
            prev = None
            for k in KS:
                n = float(nreal[k][j])
                flag = ""
                if prev is not None and abs(n - prev) < 1e-9:
                    flag = "cap: realized count equals the previous point"
                elif abs(n - full[j]) < 1e-9:
                    flag = "cap: realized count equals the all-data count"
                r = m[(m.arm == a) & (m.species == s) & (m.k == k)].iloc[0]
                curves.append(dict(arm=a, species=s, point=f"k={k}", k=k, n=n, ap=r["mean"], ap_sd_shot_seeds=r["std"],
                                   flag=flag, used=int(flag == "")))
                if flag == "":
                    prev = n
            curves.append(dict(arm=a, species=s, point="all data", k=np.nan, n=float(full[j]),
                               ap=average_precision_score(Y[:, j], Pfull[a][:, j]), ap_sd_shot_seeds=np.nan, flag="", used=1))
    cv = pd.DataFrame(curves)
    cv.to_csv(out / "curves_per_species.csv", index=False)
    if curves_only:
        json.dump(dict(arms=ARMS_, ks=KS, shots=SHOTS, curves_only=True), open(out / "meta.json", "w"), indent=1)
        return
    # ---------------------------------------------------------------- fits
    fits, vals, alph, grid = [], [], [], []
    rng = np.random.default_rng(0)
    for a in ARMS_:
        sp = []
        for s in lab:
            u = cv[(cv.arm == a) & (cv.species == s) & (cv.used == 1)].sort_values("n")
            if u.n.nunique() >= 4:
                sp.append((s, u.n.values, u.ap.values))
        names = [s for s, _, _ in sp]
        xs, ys = [x for _, x, _ in sp], [y for _, _, y in sp]
        al, c, dd, _ = fit_power(xs, ys)
        # validation: hold out each species' largest point
        al_v, c_v, d_v, _ = fit_power([x[:-1] for x in xs], [y[:-1] for y in ys])
        err_a, err_b = [], []
        for i, (s, x, y) in enumerate(sp):
            aa, bb = fit_loglin(x, y)
            a_v, b_v = fit_loglin(x[:-1], y[:-1])
            pa, pb = a_v + b_v * np.log(x[-1]), c_v[i] - d_v[i] * x[-1] ** (-al_v)
            err_a.append(abs(pa - y[-1])); err_b.append(abs(pb - y[-1]))
            vals.append(dict(arm=a, species=s, n_heldout=x[-1], observed=y[-1], pred_loglin=pa, pred_power=pb,
                             abs_err_loglin=err_a[-1], abs_err_power=err_b[-1], n_fit_points=len(x) - 1))
            fits.append(dict(arm=a, species=s, n_points=len(x), loglin_a=aa, loglin_b=bb, power_c=c[i], power_d=dd[i],
                             power_alpha_shared=al))
            for n in np.geomspace(1, max(x[-1], 1) * 1.5, 40):
                grid.append(dict(arm=a, species=s, n=n, loglin=aa + bb * np.log(n), power=c[i] - dd[i] * n ** (-al)))
        err_a, err_b = np.array(err_a), np.array(err_b)
        bal, bgap, bc = [], [], {s: [] for s in names}
        for _ in range(NB):
            idx = rng.integers(0, len(sp), len(sp))
            ba, bcs, _, _ = fit_power([xs[i] for i in idx], [ys[i] for i in idx])
            bal.append(ba)
            bgap.append(err_a[idx].mean() - err_b[idx].mean())
            seen = set()
            for pos, i in enumerate(idx):
                if i not in seen:
                    bc[names[i]].append(bcs[pos]); seen.add(i)
        for f_ in fits:
            if f_["arm"] == a and f_["species"] in bc and bc[f_["species"]]:
                f_["power_c_ci_lo"], f_["power_c_ci_hi"] = np.percentile(bc[f_["species"]], [2.5, 97.5])
        alph.append(dict(arm=a, n_species=len(sp), alpha=al, alpha_ci_lo=np.percentile(bal, 2.5), alpha_ci_hi=np.percentile(bal, 97.5),
                         mae_heldout_loglin=err_a.mean(), mae_heldout_power=err_b.mean(), median_ae_loglin=np.median(err_a),
                         median_ae_power=np.median(err_b), mae_gap_loglin_minus_power=err_a.mean() - err_b.mean(),
                         gap_ci_lo=np.percentile(bgap, 2.5), gap_ci_hi=np.percentile(bgap, 97.5),
                         excluded_species=", ".join(sorted(set(lab) - set(names)))))
    pd.DataFrame(fits).to_csv(out / "fit_table.csv", index=False)
    pd.DataFrame(vals).to_csv(out / "predicted_vs_observed_heldout.csv", index=False)
    al = pd.DataFrame(alph)
    al.to_csv(out / "alpha_and_validation.csv", index=False)
    pd.DataFrame(grid).to_csv(out / "fitted_curves_grid.csv", index=False)
    json.dump(dict(arms=ARMS_, ks=KS, shots=SHOTS, n_boot=NB, flagged_points=int((cv.flag != "").sum()),
                   realized_positives_mean_over_folds={str(k): nreal[k].round(2).tolist() for k in KS},
                   full_counts=full.round(2).tolist(), species=lab), open(out / "meta.json", "w"), indent=1)
    print(al.round(4).to_string(index=False))

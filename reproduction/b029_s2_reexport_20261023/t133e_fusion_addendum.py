"""B029 T133s2 fusion addendum under the frozen T133e protocol (declared before it ran, 2026-10-26).

Usage: t133e_fusion_addendum.py [--block 10] [--n-boot 1000] [--workers 8] [--out-name eval_10km_fusion]

Late fusion on logits of 2 or 3 sources with weights on the simplex (step 0.05; 21 points for 2 sources, 231 for 3):
p = sigmoid(sum_i w_i * logit(p_i)), one weight vector for all species. Per outer fold the weights maximise the
inner-validation macro AP (species with a positive; seed-mean predictions, as t133e_cv.late); ties -> the first
weight vector in lexicographic order of (w_1, w_2, ...) ascending. Weights are applied to that fold's test
predictions; test folds are only scored. Reads the stored runs ($DATA/t133e/runs/{B}km), trains nothing. Metrics,
regions, per-fold AP and paired location-group bootstrap as t133e_cv.evaluate. The 2-source rows reproduce the
t133e_cv scalar grid exactly (check: s2_tcnn+lsinr, ps_tcnn+lsinr, ps_tcnn+lnet).
"""
import argparse, itertools, json, os, sys
from multiprocessing import Pool
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import t133d_common as C
import t133e_cv as E

LOC = ["lsinr", "lnet"]
# fused systems: name -> sources (order = weight order)
SYSTEMS = {"s2_tcnn+ps_tcnn": ["s2_tcnn", "ps_tcnn"]}
for L in LOC:
    SYSTEMS[f"s2_tcnn+{L}"] = ["s2_tcnn", L]
    SYSTEMS[f"ps_tcnn+{L}"] = ["ps_tcnn", L]
    SYSTEMS[f"s2_tcnn+ps_tcnn+{L}"] = ["s2_tcnn", "ps_tcnn", L]
    SYSTEMS[f"s2ps_tcnn2+{L}"] = ["s2ps_tcnn2", L]  # secondary (joint two-branch TempCNN)
SINGLE = ["lsinr", "lnet", "s2_tcnn", "ps_tcnn", "s2ps_tcnn2"]
COMPS = [("s2_tcnn+ps_tcnn", "s2_tcnn"), ("s2_tcnn+ps_tcnn", "ps_tcnn")]
for L in LOC:
    COMPS += [(f"ps_tcnn+{L}", L), (f"ps_tcnn+{L}", "ps_tcnn"),
              (f"s2_tcnn+ps_tcnn+{L}", L), (f"s2_tcnn+ps_tcnn+{L}", f"s2_tcnn+{L}"),
              (f"s2_tcnn+ps_tcnn+{L}", f"ps_tcnn+{L}"), (f"s2_tcnn+ps_tcnn+{L}", "s2_tcnn+ps_tcnn"),
              (f"s2_tcnn+{L}", L)]
COMPS += [("s2ps_tcnn2", "s2_tcnn"), ("s2ps_tcnn2", "ps_tcnn"), ("s2ps_tcnn2", "s2_tcnn+ps_tcnn")]
for L in LOC:
    COMPS += [(f"s2ps_tcnn2+{L}", L), (f"s2ps_tcnn2+{L}", f"s2_tcnn+ps_tcnn+{L}")]


def simplex(n, step=0.05):
    m = int(round(1 / step))
    return [tuple(round(k / m, 2) for k in c) + (round((m - sum(c)) / m, 2),)
            for c in itertools.product(range(m + 1), repeat=n - 1) if sum(c) <= m]


def fuse(ps, w):
    return 1 / (1 + np.exp(-sum(wi * C.logit(p) for wi, p in zip(w, ps))))


def late(res, srcs, Y, fold_of):
    grid = simplex(len(srcs))
    out, ws = np.zeros_like(res[srcs[0]]["oof"]), []
    for f in range(E.K):
        ii = res[srcs[0]]["ival"][f][0]
        for s in srcs[1:]:
            assert (res[s]["ival"][f][0] == ii).all()
        piv = [res[s]["ival"][f][1] for s in srcs]
        best, bw = -1, None
        for w in grid:  # strict > keeps the first maximum
            ap = C.macro_ap(Y[ii], fuse(piv, w))[0]
            if ap > best:
                best, bw = ap, w
        te = fold_of == f
        out[te] = fuse([res[s]["oof"][te] for s in srcs], bw)
        ws.append(dict(fold=f, inner_val_macro_ap=best, **{f"w_{s}": w for s, w in zip(srcs, bw)}))
    return out, ws


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", type=float, default=10)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out-name", default="eval_10km_fusion")
    a = ap.parse_args()
    d = E.pool()
    fo = pd.read_csv(f"{E.OUT}/folds/folds_{a.block:g}km.csv").set_index("pixel_id").loc[d.pixel_id]
    fz = json.load(open(f"{E.OUT}/frozen_config.json"))
    assert E.sha256(f"{E.OUT}/folds/folds_{a.block:g}km.csv") == fz["folds"][f"folds_{a.block:g}km.csv"]
    fold_of = fo.fold.values
    Y, lab = C.Y(d), C.labels()
    res = E.load_block(a.block, d)
    missing = [s for s in SINGLE if s not in res]
    print("arms loaded:", sorted(res), "missing:", missing, flush=True)
    out = f"{E.OUT}/{a.out_name}"
    os.makedirs(out, exist_ok=True)
    preds = {s: res[s]["oof"] for s in SINGLE if s in res}
    wrows = []
    for name, srcs in SYSTEMS.items():
        if all(s in res for s in srcs):
            preds[name], ws = late(res, srcs, Y, fold_of)
            wrows += [dict(system=name, **w) for w in ws]
    pd.DataFrame(wrows).to_csv(f"{out}/fusion_weights.csv", index=False)
    regions = [("all", np.ones(len(d), bool), 1)] + [(r, d.region.eq(r).values, 5) for r in ("Karnataka", "Rajasthan")]
    rows, frows = [], []
    for name, p in preds.items():
        r = dict(arm=name)
        for reg, m, mp in regions:
            r[f"pooled_{reg}"], r[f"n_species_{reg}"] = C.macro_ap(Y[m], p[m], mp)
        fa = [C.macro_ap(Y[fold_of == f], p[fold_of == f], 5)[0] for f in range(E.K)]
        r["fold_mean"], r["fold_sd"] = float(np.mean(fa)), float(np.std(fa, ddof=1))
        if name in res:
            ps = [C.macro_ap(Y, s)[0] for s in res[name]["oof_seeds"]]
            r["per_seed_pooled_mean"], r["per_seed_pooled_sd"] = float(np.mean(ps)), float(np.std(ps, ddof=1))
        rows.append(r)
        frows += [dict(arm=name, fold=f, macro_ap=fa[f]) for f in range(E.K)]
    pd.DataFrame(rows).to_csv(f"{out}/arms_pooled.csv", index=False)
    pd.DataFrame(frows).to_csv(f"{out}/arms_per_fold.csv", index=False)
    per = pd.DataFrame({k: C.per_species_ap(Y, v) for k, v in preds.items()})
    per.insert(0, "species", lab.target_label); per.insert(1, "positives", Y.sum(0))
    for reg in ("Karnataka", "Rajasthan"):
        per.insert(2, f"positives_{reg}", Y[d.region.eq(reg).values].sum(0))
    per.to_csv(f"{out}/per_species_ap.csv", index=False)
    preg = []
    for reg, m, mp in regions[1:]:
        for k, v in preds.items():
            preg.append(pd.DataFrame(dict(region=reg, species=lab.target_label, positives=Y[m].sum(0), arm=k,
                                          ap=C.per_species_ap(Y[m], v[m]))))
    pd.concat(preg).to_csv(f"{out}/per_species_region_ap.csv", index=False)
    comps = [(x, y) for x, y in COMPS if x in preds and y in preds]
    jobs = [((x, y, reg), Y[m], preds[x][m], preds[y][m], d.loc_group.values[m], a.n_boot, mp)
            for x, y in comps for reg, m, mp in regions]
    with Pool(a.workers) as pool_:
        res_b = pool_.map(E._boot, jobs)
    drows = []
    for (x, y, reg), r in res_b:
        fd = [C.macro_ap(Y[fold_of == f], preds[x][fold_of == f], 5)[0] - C.macro_ap(Y[fold_of == f], preds[y][fold_of == f], 5)[0]
              for f in range(E.K)] if reg == "all" else [np.nan] * E.K
        drows.append(dict(a=x, b=y, region=reg, **r, **{f"delta_fold{f}": v for f, v in enumerate(fd)}))
    pd.DataFrame(drows).to_csv(f"{out}/paired_deltas.csv", index=False)
    json.dump(dict(block_km=a.block, arms_loaded=sorted(res), systems=SYSTEMS, n_boot=a.n_boot, n_pixels=len(d),
                   missing_single_arms=missing, grid_step=0.05), open(f"{out}/eval_meta.json", "w"), indent=1)


if __name__ == "__main__":
    main()

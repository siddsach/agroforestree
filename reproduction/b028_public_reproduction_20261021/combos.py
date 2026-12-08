"""B028 T124 combination rule (declared before running, P1-P3 implementation declaration): every non-empty subset of the
9 sources by late fusion on logits with inner-validation simplex weights; no retraining.

Weights: one vector per outer fold, chosen on the fold's inner validation (seed-mean predictions, macro AP over species
with a positive) over the exhaustive simplex grid, step 0.05 for <= 3 sources and 0.1 for >= 4; candidates in
ascending lexicographic order of the integer tuple, first maximum kept. Single sources are the arms themselves.
Outputs $OUT/eval_10km_combos/: subsets_all.csv (every subset: pooled / per-region / fold-mean macro AP, weights),
main_text.csv (pre-declared rows), main_paired.csv (pre-declared paired location-group bootstraps, per region),
main_per_species.csv, appendix_subsets.csv (descriptive).
"""
import functools, itertools, json, os
from multiprocessing import Pool
import numpy as np
import pandas as pd

SOURCES = ["s2_tcnn", "s1_tcnn", "ps_tcnn", "ae_xgb", "presto_xgb", "tessera_xgb", "gsv_lora", "skysat_lora", "lsinr"]
SHORT = {"s2_tcnn": "S2", "s1_tcnn": "S1", "ps_tcnn": "PS", "ae_xgb": "AE", "presto_xgb": "Presto",
         "tessera_xgb": "Tessera", "gsv_lora": "GSV", "skysat_lora": "SkySat", "lsinr": "SINR"}
EXTRA_SINGLE = ["s2_mlp", "s2_xgb", "lnet", "s12_tcnn"]
K = 5
_G = {}


def _one_thread():
    """Pool initializer: one BLAS/OpenMP thread per worker (16 workers x 16 OpenBLAS threads oversubscribed the node
    ~8x in smoke 1/2; results are unchanged)."""
    from threadpoolctl import threadpool_limits
    _G["tpl"] = threadpool_limits(1)


@functools.lru_cache(maxsize=None)
def simplex(n, step):
    m = int(round(1 / step))
    if n == 1:
        return np.array([[1.0]])
    pts = [c for c in itertools.product(range(m + 1), repeat=n - 1) if sum(c) <= m]
    pts = sorted(tuple(c) + (m - sum(c),) for c in pts)
    return np.array(pts, dtype=np.float64) / m


def _best(args):
    subset, f = args
    C, Lv, Yv = _G["C"], _G["Lv"][f], _G["Yv"][f]
    X = np.stack([Lv[s] for s in subset])  # (n, rows, 19)
    grid = simplex(len(subset), 0.05 if len(subset) <= 3 else 0.1)
    best, bw = -1.0, None
    for w in grid:
        ap = C.macro_ap(Yv, 1 / (1 + np.exp(-np.tensordot(w, X, 1))))[0]
        if ap > best:
            best, bw = ap, w
    return subset, f, bw, best


def fuse(res, subset, weights, fold_of, C):
    out = np.zeros_like(res[subset[0]]["oof"])
    for f in range(K):
        m = fold_of == f
        out[m] = 1 / (1 + np.exp(-sum(w * C.logit(res[s]["oof"][m]) for w, s in zip(weights[f], subset))))
    return out


def name(subset):
    return "+".join(SHORT[s] for s in subset)


def run(E, C, n_boot, workers, block=10):
    d = E.pool()
    fo = pd.read_csv(f"{E.OUT}/folds/folds_{block:g}km.csv").set_index("pixel_id").loc[d.pixel_id]
    fold_of = fo.fold.values
    Y = C.Y(d)
    res = E.load_block(block, d)
    missing = [s for s in SOURCES if s not in res]
    assert not missing, f"sources missing for the combination rule: {missing}"
    out = f"{E.OUT}/eval_{block:g}km_combos"
    os.makedirs(out, exist_ok=False)
    _G.update(C=C, Lv={f: {s: C.logit(res[s]["ival"][f][1]) for s in SOURCES} for f in range(K)},
              Yv={f: Y[res[SOURCES[0]]["ival"][f][0]] for f in range(K)})
    for f in range(K):
        for s in SOURCES:
            assert (res[s]["ival"][f][0] == res[SOURCES[0]]["ival"][f][0]).all(), "inner-validation rows differ"
    subsets = [tuple(c) for n in range(2, len(SOURCES) + 1) for c in itertools.combinations(SOURCES, n)]
    with Pool(workers, initializer=_one_thread) as pool:
        got = pool.map(_best, [(s, f) for s in subsets for f in range(K)], chunksize=4)
    W = {}
    for subset, f, w, ap in got:
        W.setdefault(subset, {})[f] = (w, ap)
    preds, wrows = {}, []
    for s in SOURCES + [a for a in EXTRA_SINGLE if a in res]:
        preds[(s,)] = res[s]["oof"]
    for subset in subsets:
        ws = [W[subset][f][0] for f in range(K)]
        preds[subset] = fuse(res, subset, ws, fold_of, C)
        for f in range(K):
            wrows.append(dict(subset=name(subset), fold=f, inner_val_ap=W[subset][f][1],
                              **{SHORT[s]: float(w) for s, w in zip(subset, ws[f])}))
    pd.DataFrame(wrows).to_csv(f"{out}/weights.csv", index=False)
    regions = [("all", np.ones(len(d), bool), 1)] + [(r, d.region.eq(r).values, 5) for r in ("Karnataka", "Rajasthan")]
    rows = []
    for subset, p in preds.items():
        r = dict(subset="+".join(SHORT.get(s, s) for s in subset), n_sources=len(subset),
                 sources=",".join(subset), has_location=int("lsinr" in subset))
        for reg, m, mp in regions:
            r[f"pooled_{reg}"] = C.macro_ap(Y[m], p[m], mp)[0]
        r["fold_mean"] = float(np.mean([C.macro_ap(Y[fold_of == f], p[fold_of == f], 5)[0] for f in range(K)]))
        rows.append(r)
    allt = pd.DataFrame(rows)
    allt.to_csv(f"{out}/subsets_all.csv", index=False)
    full = tuple(SOURCES)
    sat = ["s1_tcnn", "s2_tcnn", "ps_tcnn"]
    sat_subsets = [tuple(c) for n in (1, 2, 3) for c in itertools.combinations(sat, n)]
    main = {(s,) for s in SOURCES + [a for a in EXTRA_SINGLE if a in res]} | {full} | \
           {tuple(s for s in SOURCES if s != x) for x in SOURCES} | {("s2_tcnn", "lsinr")} | \
           {tuple(sorted(ss, key=SOURCES.index)) for ss in sat_subsets} | \
           {tuple(sorted(ss + ("lsinr",), key=SOURCES.index)) for ss in sat_subsets}
    canon = lambda t: tuple(sorted(t, key=lambda s: SOURCES.index(s) if s in SOURCES else 99))  # noqa: E731
    main = {canon(t) for t in main}
    allt["main_text"] = [int(canon(tuple(s.split(","))) in main) for s in allt.sources]
    allt[allt.main_text == 1].to_csv(f"{out}/main_text.csv", index=False)
    allt[allt.main_text == 0].to_csv(f"{out}/appendix_subsets.csv", index=False)
    per = pd.DataFrame({"+".join(SHORT.get(s, s) for s in k): C.per_species_ap(Y, preds[k]) for k in preds if k in main})
    per.insert(0, "species", C.labels().target_label)
    per.insert(1, "positives", Y.sum(0))
    per.to_csv(f"{out}/main_per_species.csv", index=False)
    # pre-declared paired comparisons
    comps = [((s,), ("lsinr",), "source - SINR") for s in SOURCES if s != "lsinr"]
    comps += [(full, canon(tuple(x for x in SOURCES if x != s)), f"full - without {SHORT[s]}") for s in SOURCES]
    comps += [(("s2_tcnn", "lsinr"), ("lsinr",), "headline - SINR"), (("s2_tcnn", "lsinr"), ("s2_tcnn",), "headline - S2")]
    comps += [(canon(ss + ("lsinr",)), canon(ss), "subset + SINR - subset") for ss in sat_subsets]
    if "s12_tcnn" in res:
        comps += [(canon(("s2_tcnn", "s1_tcnn")), ("s12_tcnn",), "S1+S2 late - joint s12_tcnn")]
    jobs = [((a, b, kind, reg), Y[m], preds[a][m], preds[b][m], d.loc_group.values[m], n_boot, mp)
            for a, b, kind in comps for reg, m, mp in regions]
    with Pool(workers, initializer=_one_thread) as pool:
        outr = pool.map(E._boot, jobs)
    drows = []
    for (a, b, kind, reg), r in outr:
        fd = [C.macro_ap(Y[fold_of == f], preds[a][fold_of == f], 5)[0] - C.macro_ap(Y[fold_of == f], preds[b][fold_of == f], 5)[0]
              for f in range(K)] if reg == "all" else [np.nan] * K
        drows.append(dict(a="+".join(SHORT.get(s, s) for s in a), b="+".join(SHORT.get(s, s) for s in b),
                          comparison=kind, region=reg, **r, **{f"delta_fold{f}": v for f, v in enumerate(fd)}))
    pd.DataFrame(drows).to_csv(f"{out}/main_paired.csv", index=False)
    json.dump(dict(block_km=block, sources=SOURCES, n_subsets=len(subsets) + len(SOURCES), n_boot=n_boot,
                   n_pixels=len(d), grid="0.05 for <= 3 sources, 0.1 for >= 4"), open(f"{out}/meta.json", "w"), indent=1)
    print(allt.sort_values("pooled_all", ascending=False).head(15).to_string(), flush=True)

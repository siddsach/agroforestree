"""B028 T137 supersampling simulation (declared before running).

Usage (container):
  t137_supersampling.py ATTEMPT parta VIEW OUT_PREFIX            ranking metrics from existing out-of-fold predictions
  t137_supersampling.py ATTEMPT partb FOLD SEED                  retraining simulation for test fold FOLD, model seed SEED
  t137_supersampling.py ATTEMPT report SEEDS(comma) OUT_PREFIX   Part B tables + paired bootstraps (seed-mean predictions)
Part B outputs ATTEMPT/t137/partb/fold{F}_seed{S}.npz.
"""
import json, os, sys, time
from pathlib import Path

import numpy as np

KS = [25, 50, 100, 200]
BUDGETS = [500, 1000]
DRAWS = 3


def env(att, view=None):
    prov = json.load(open(att / "provenance.json"))
    inp = Path(prov["input_root"])
    os.environ["B029_DATA"] = str(att / "views" / view / "data") if view else str(att / "data")
    os.environ["B029_MANIFESTS"] = str(inp / "pool" / "manifests")
    os.environ["B028_DEPS"] = str(inp / "deps" / "location_prior_dependencies")
    here = Path(__file__).resolve().parent
    for p in (here.parent / "b029_s2_reexport_20261023", here.parent / "location_prior_external_20260818"):
        sys.path.insert(0, str(p))
    import pandas as pd
    import t133d_common as C
    import t133e_cv as E
    d = E.pool()
    fo = pd.read_csv(f"{E.OUT}/folds/folds_10km.csv").set_index("pixel_id").loc[d.pixel_id]
    Y = C.Y(d)
    pos = Y.sum(0)
    tail = [j for j in range(19) if pos[j] < 500]
    top5 = list(np.argsort(-pos)[:5])
    assert len(tail) == 12
    return pd, C, E, d, fo, Y, tail, top5


def parta(att, view, out):
    pd, C, E, d, fo, Y, tail, top5 = env(att, view)
    lab = C.labels().target_label.tolist()
    fold_of = fo.fold.values
    res = E.load_block(10, d)
    s2loc = E.late(res, "s2_tcnn", "lsinr", Y, fold_of)[0]
    rankers = {"S2 TempCNN + SINR (late fusion)": s2loc, "S2 TempCNN": res["s2_tcnn"]["oof"], "SINR": res["lsinr"]["oof"]}
    # Part A extension (declared before running): GSV alone; GSV + S2 + SINR late fusion (T124 inner-val weights);
    # two-stage = S2+SINR keeps top M per species and fold, GSV reranks them
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import combos as CB
    rankers["GSV BioCLIP+LoRA"] = res["gsv_lora"]["oof"]
    sub_ = ("s2_tcnn", "gsv_lora", "lsinr")
    W = pd.read_csv(f"{E.OUT}/eval_10km_combos/weights.csv")
    wf = W[W.subset == CB.name(sub_)].sort_values("fold")
    assert len(wf) == 5
    rankers["GSV + S2 TempCNN + SINR (late fusion)"] = CB.fuse(res, sub_, [np.array([r[CB.SHORT[x]] for x in sub_]) for _, r in wf.iterrows()], fold_of, C)
    for M in (200, 500):
        rankers[f"Two-stage: S2+SINR top {M} -> GSV rerank"] = ("two", M)
    rows = []
    for rk, P in rankers.items():
        for j in tail:
            for K in KS:
                hits = npos = n = 0
                for f in range(5):
                    idx = np.where(fold_of == f)[0]  # pool is sorted by pixel_id: stable sort keeps that order on ties
                    if isinstance(P, tuple):
                        st1 = idx[np.argsort(-s2loc[idx, j], kind="mergesort")][:P[1]]
                        st1 = np.sort(st1)
                        order = st1[np.argsort(-res["gsv_lora"]["oof"][st1, j], kind="mergesort")]
                    else:
                        order = idx[np.argsort(-P[idx, j], kind="mergesort")]
                    hits += int(Y[order[:K], j].sum()); npos += int(Y[idx, j].sum()); n += len(idx)
                prev = npos / n
                prec = hits / (5 * K)
                rows.append(dict(ranker=rk, species=lab[j], positives=npos, K=K, hits=hits, precision=prec,
                                 recall=hits / npos, prevalence=prev, enrichment=prec / prev,
                                 random_expected_hits=5 * K * prev,
                                 candidates_per_100_positives=100 / prec if prec > 0 else np.inf,
                                 random_candidates_per_100=100 / prev))
    t = pd.DataFrame(rows)
    t.to_csv(f"{out}_per_species.csv", index=False)
    m = t.groupby(["ranker", "K"]).agg(precision=("precision", "mean"), recall=("recall", "mean"),
                                         enrichment=("enrichment", "mean"), prevalence=("prevalence", "mean"),
                                         hits=("hits", "sum"), random_expected_hits=("random_expected_hits", "sum")).reset_index()
    m["candidates_per_100_positives"] = 100 / m.precision  # from the tail-macro precision
    m["random_candidates_per_100"] = 100 / m.prevalence
    m.to_csv(f"{out}.csv", index=False)
    return t, m


def round_robin(scores, cand, tail, B):
    order = {j: cand[np.argsort(-scores[cand, j], kind="mergesort")] for j in tail}
    ptr, sel, seen = {j: 0 for j in tail}, [], set()
    while len(sel) < min(B, len(cand)):
        for j in tail:
            while ptr[j] < len(order[j]) and order[j][ptr[j]] in seen:
                ptr[j] += 1
            if ptr[j] < len(order[j]) and len(sel) < B:
                i = order[j][ptr[j]]; sel.append(i); seen.add(i); ptr[j] += 1
    return np.array(sorted(sel))


def partb(att, F, seed):
    import argparse
    import torch
    pd, C, E, d, fo, Y, tail, top5 = env(att)
    import t133d_neural as N
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    out = att / "t137" / "partb"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"fold{F}_seed{seed}.npz"
    assert not path.exists(), path
    fold_of = fo.fold.values
    G_f = (F + 1) % 5
    te, G = fold_of == F, fold_of == G_f
    seedf = ~te & ~G
    V = seedf & (fo[f"inner_{F}"].values == 0)
    S = seedf & ~V
    pids = d.pixel_id.tolist()
    X = C.npz_features(f"{E.OUT}/features/f4_semimonth.npz", pids, "series").astype(np.float32)
    mu, sd = X[S].mean((0, 1)), np.clip(X[S].std((0, 1)), 1e-6, None)
    X = ((X - mu) / sd).astype(np.float32)
    coords = C.coord_features(d)
    cm, cs = coords[S].mean(0), np.clip(coords[S].std(0), 1e-6, None)
    Cz = ((coords - cm) / cs).astype(np.float32)
    LL = d[["latitude", "longitude"]].values.astype(np.float32)
    out_rows = np.r_[np.where(V)[0], np.where(G)[0], np.where(te)[0]]
    nV, nG = int(V.sum()), int(G.sum())
    a = argparse.Namespace(arch="tempcnn", loc=False, no_class_weight=True, split=None)

    def fit(mask):
        t0 = time.time()
        Yo = np.zeros((len(out_rows), 19), int)
        pt, it_t, _ = N.run(a, seed, X[mask], X[out_rows], Cz[mask], Cz[out_rows], Y[mask].astype(np.float32), Yo,
                            es=(X[V], Cz[V], Y[V]))
        ps, it_s = E.fit_sinr(seed, LL[mask], Y[mask], LL[V], Y[V], LL[out_rows])
        best = max(((C.macro_ap(Y[V], E.fuse(pt[:nV], ps[:nV], w))[0], -i, w) for i, w in
                    enumerate(np.round(np.arange(0, 1.0001, 0.05), 2))))
        w = best[2]
        pf = E.fuse(pt, ps, w)
        return dict(tcnn=pt, sinr=ps, fused=pf, w=w, sec=round(time.time() - t0),
                    tcnn_epoch=it_t["best_epoch"], sinr_epoch=it_s["best_epoch"])

    conds, sel = {}, {}
    conds["seed"] = fit(S)
    scoreG = np.zeros((len(d), 19))
    scoreG[np.where(G)[0]] = conds["seed"]["fused"][nV:nV + nG]  # ranker = seed-trained S2 + SINR late fusion
    cand = np.where(G)[0]
    for B in BUDGETS:
        sel[f"ranked{B}"] = round_robin(scoreG, cand, tail, B)
        for k in range(DRAWS):
            rng = np.random.default_rng([B, k, F])
            sel[f"random{B}_d{k}"] = np.sort(rng.choice(cand, size=B, replace=False))
    sel["allG"] = cand
    for name, s in sel.items():
        m = S.copy(); m[s] = True
        conds[name] = fit(m)
        print(json.dumps(dict(fold=F, seed=seed, cond=name, n_added=len(s), tail_pos_added=int(Y[s][:, tail].sum()),
                              w=conds[name]["w"], sec=conds[name]["sec"])), flush=True)
    sl = slice(nV + nG, None)
    np.savez_compressed(path, pid_test=np.array(pids)[te], **{f"{c}__{k}": v[k][sl].astype(np.float32)
                        for c, v in conds.items() for k in ("tcnn", "sinr", "fused")},
                        **{f"sel__{c}": np.array(pids)[s] for c, s in sel.items()},
                        meta=json.dumps(dict(fold=F, seed=seed, G_fold=G_f, n_seed_train=int(S.sum()), n_V=nV, n_G=nG,
                                             n_test=int(te.sum()), tail=tail, top5=top5,
                                             conds={c: {k: v[k] for k in ("w", "sec", "tcnn_epoch", "sinr_epoch")} for c, v in conds.items()},
                                             tail_positives_selected={c: int(Y[s][:, tail].sum()) for c, s in sel.items()}), default=float))
    print("WROTE", path, flush=True)


def report(att, seeds, out):
    pd, C, E, d, fo, Y, tail, top5 = env(att)
    lab = C.labels().target_label.tolist()
    row = {p: i for i, p in enumerate(d.pixel_id)}
    conds = ["seed"] + [f"ranked{B}" for B in BUDGETS] + [f"random{B}_d{k}" for B in BUDGETS for k in range(DRAWS)] + ["allG"]
    P, metas = {}, []
    for c in conds:
        for mdl in ("tcnn", "sinr", "fused"):
            P[(c, mdl)] = np.zeros((len(d), 19))
    for F in range(5):
        zs = [np.load(att / "t137" / "partb" / f"fold{F}_seed{s}.npz") for s in seeds]
        idx = [row[p] for p in zs[0]["pid_test"]]
        metas += [json.loads(str(z["meta"])) for z in zs]
        for c in conds:
            for mdl in ("tcnn", "sinr", "fused"):
                P[(c, mdl)][idx] = np.mean([z[f"{c}__{mdl}"].astype(np.float64) for z in zs], 0)  # float64 seed mean
    g = d.loc_group.values
    rows, prow = [], []
    for c in conds:
        for mdl in ("tcnn", "sinr", "fused"):
            p = P[(c, mdl)]
            ta = [C.fast_ap(Y[:, j], p[:, j]) for j in tail]
            rows.append(dict(condition=c, model=mdl, tail_macro_ap=float(np.mean(ta)),
                             top5_macro_ap=C.macro_ap(Y[:, top5], p[:, top5])[0], all19_macro_ap=C.macro_ap(Y, p)[0]))
            prow += [dict(condition=c, model=mdl, species=lab[j], ap=a) for j, a in zip(tail, ta)]
    t = pd.DataFrame(rows)
    # paired location-group bootstrap: ranked - mean(random draws), ranked - seed (tail macro AP; top-5 too)
    gi = pd.factorize(g)[0]
    members = pd.Series(np.arange(len(gi))).groupby(gi).apply(lambda s: s.values).tolist()
    rng = np.random.default_rng(0)
    picks = [np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))]) for _ in range(1000)]

    def mac(p, idx, cols):
        v = [C.fast_ap(Y[idx, j], p[idx, j]) for j in cols if Y[idx, j].sum() > 0]
        return float(np.mean(v))
    drows = []
    for B in BUDGETS:
        for mdl in ("tcnn", "sinr", "fused"):
            for cols, cname in ((tail, "tail12"), (top5, "top5")):
                pr, ps_ = P[(f"ranked{B}", mdl)], P[("seed", mdl)]
                prn = [P[(f"random{B}_d{k}", mdl)] for k in range(DRAWS)]
                full = np.arange(len(d))
                pt = mac(pr, full, cols)
                pnd = np.mean([mac(q, full, cols) for q in prn])
                psd = mac(ps_, full, cols)
                br, bs = [], []
                for idx in picks:
                    a_ = mac(pr, idx, cols)
                    br.append(a_ - np.mean([mac(q, idx, cols) for q in prn])); bs.append(a_ - mac(ps_, idx, cols))
                drows.append(dict(budget=B, model=mdl, species_set=cname, ranked=pt, random_mean=pnd, seed_only=psd,
                                  delta_ranked_minus_random=pt - pnd, ci_lo=float(np.percentile(br, 2.5)), ci_hi=float(np.percentile(br, 97.5)),
                                  delta_ranked_minus_seed=pt - psd, ci_lo_seed=float(np.percentile(bs, 2.5)), ci_hi_seed=float(np.percentile(bs, 97.5))))
    dt = pd.DataFrame(drows)
    t.to_csv(f"{out}.csv", index=False); dt.to_csv(f"{out}_paired.csv", index=False)
    pd.DataFrame(prow).to_csv(f"{out}_per_species.csv", index=False)
    sel = pd.DataFrame([dict(fold=m["fold"], seed=m["seed"], **{f"tailpos_{k}": v for k, v in m["tail_positives_selected"].items()}) for m in metas])
    sel.to_csv(f"{out}_selected_tail_positives.csv", index=False)
    return t, dt, sel


if __name__ == "__main__":
    att, cmd = Path(sys.argv[1]).resolve(), sys.argv[2]
    if cmd == "parta":
        parta(att, sys.argv[3], sys.argv[4])
    elif cmd == "partb":
        partb(att, int(sys.argv[3]), int(sys.argv[4]))
    else:
        t, dt, sel = report(att, [int(s) for s in sys.argv[3].split(",")], sys.argv[4])
        print(t.round(4).to_string(index=False)); print(dt.round(4).to_string(index=False)); print(sel.to_string(index=False))

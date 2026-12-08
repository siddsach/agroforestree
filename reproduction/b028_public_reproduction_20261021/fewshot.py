"""B028 P2 few-shot under T133e (declared before running): k positives per species from each fold's inner-train rows.

train: for outer fold F and shot seed S, the shot set = for every core19 species, k pixels observed as that species drawn
       uniformly without replacement from F's inner-train rows (numpy default_rng([S, F, k, species index])); the union is
       the training set. Inner validation and the test fold are those of the main grid. Model seed 42. Outputs
       $OUT/fewshot/k{k}/shot{S}/fold{F}/{arm}.npz (T133e format) + shots.csv.
evaluate: pooled out-of-fold macro AP per (system, k, shot seed), per region, mean/SD over shot seeds; s2_tcnn + lsinr
       late fusion with the scalar 0.05 grid on inner validation (t133e_cv.late).
"""
import argparse, json, os, time
import numpy as np
import pandas as pd

BLOCK = 10.0
MODEL_SEEDS = [42]
KS = [1, 10, 100]
SHOT_SEEDS = [42, 43, 44]
SYSTEMS = ["s2_tcnn", "ps_tcnn", "s1_tcnn", "ae_xgb", "presto_xgb", "tessera_xgb", "gsv_lora", "skysat_lora", "lsinr"]


def shots(E, C, d, fold, k, shot_seed):
    fo = pd.read_csv(f"{E.OUT}/folds/folds_{BLOCK:g}km.csv").set_index("pixel_id").loc[d.pixel_id]
    te = fo.fold.values == fold
    iv = (~te) & (fo[f"inner_{fold}"].values == 0)
    it = (~te) & ~iv
    Y = C.Y(d)
    mask = np.zeros(len(d), bool)
    for j in range(Y.shape[1]):
        cand = np.where(it & (Y[:, j] == 1))[0]
        rng = np.random.default_rng([shot_seed, fold, k, j])
        mask[rng.choice(cand, size=min(k, len(cand)), replace=False)] = True
    return mask, it, iv, te


def train(E, C, k, shot_seed, arms, folds, input_root, lora_map, out_root=None):
    """out_root (T141): write under OUT_ROOT/k{k}/shot{S}/fold{F} instead of $OUT/fewshot (default unchanged)."""
    import argparse as ap_
    import torch
    import t133d_neural as N
    threads = int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))
    torch.set_num_threads(threads)
    d = E.pool()
    Y = C.Y(d)
    pids = d.pixel_id.tolist()
    coords = C.coord_features(d)
    LL = d[["latitude", "longitude"]].values.astype(np.float32)
    for fold in folds:
        fit, it, iv, te = shots(E, C, d, fold, k, shot_seed)
        out_dir = f"{out_root or E.OUT + '/fewshot'}/k{k}/shot{shot_seed}/fold{fold}"
        os.makedirs(out_dir, exist_ok=True)
        pd.DataFrame({"pixel_id": np.array(pids)[fit]}).to_csv(f"{out_dir}/shots.csv", index=False)
        cm, cs = coords[it].mean(0), np.clip(coords[it].std(0), 1e-6, None)  # standardised on inner train, as E.train
        Cz = ((coords - cm) / cs).astype(np.float32)
        sel_out = np.r_[np.where(iv)[0], np.where(te)[0]]
        n_iv = int(iv.sum())
        for arm in arms:
            path = f"{out_dir}/{arm}.npz"
            if os.path.exists(path):
                continue
            t0 = time.time()
            if arm in lora_map:
                import lora_arm
                lora_arm.run(lora_map[arm], BLOCK, fold, MODEL_SEEDS, E, C, input_root, f"{input_root}/deps",
                             fit_mask=fit, out_dir=out_dir)
                continue
            kind, srcs, use_loc = E.ARMS[arm]
            P, infos = [], []
            for seed in MODEL_SEEDS:
                if kind == "sinr":
                    p, info = E.fit_sinr(seed, LL[fit], Y[fit], LL[iv], Y[iv], LL[sel_out])
                elif kind.startswith("nn_"):
                    a = ap_.Namespace(arch=kind[3:], loc=use_loc and kind != "nn_loc", no_class_weight=True, split=None)
                    X = E.load_feats(srcs, pids, flat=False)
                    mu, sd = X[it].mean((0, 1)), np.clip(X[it].std((0, 1)), 1e-6, None)  # inner-train statistics
                    X = ((X - mu) / sd).astype(np.float32)
                    Yo = np.zeros((len(sel_out), Y.shape[1]), int)
                    p, info, _ = N.run(a, seed, X[fit], X[sel_out], Cz[fit], Cz[sel_out], Y[fit].astype(np.float32), Yo,
                                       es=(X[iv], Cz[iv], Y[iv]))
                    info = {kk: v for kk, v in info.items() if kk != "val_macro_ap"}
                else:
                    X = E.load_feats(srcs, pids, flat=True)
                    p, info = np.zeros((len(sel_out), Y.shape[1])), []
                    for j in range(Y.shape[1]):
                        p[:, j], inf = E.fit_xgb(X[fit], Y[fit, j], X[iv], Y[iv, j], X[sel_out], seed, threads)
                        info.append(inf)
                P.append(p); infos.append(info)
            meta = dict(block_km=BLOCK, fold=fold, arm=arm, k=k, shot_seed=shot_seed, seeds=MODEL_SEEDS,
                        n_fit=int(fit.sum()), n_inner_val=n_iv, n_test=int(te.sum()), seconds=round(time.time() - t0),
                        info=infos)
            np.savez_compressed(path, pid_ival=np.array(pids)[iv], pid_test=np.array(pids)[te],
                                p_ival=np.stack([q[:n_iv] for q in P]).astype(np.float32),
                                p_test=np.stack([q[n_iv:] for q in P]).astype(np.float32),
                                meta=json.dumps(meta, default=float))
            print(json.dumps(dict(arm=arm, k=k, shot=shot_seed, fold=fold, n_fit=int(fit.sum()),
                                  ival=C.macro_ap(Y[iv], P[0][:n_iv])[0], seconds=round(time.time() - t0))), flush=True)


def evaluate(E, C, threads):
    d = E.pool()
    fo = pd.read_csv(f"{E.OUT}/folds/folds_{BLOCK:g}km.csv").set_index("pixel_id").loc[d.pixel_id]
    fold_of = fo.fold.values
    Y = C.Y(d)
    rows = []
    orig = E.OUT
    for k in KS:
        for s in SHOT_SEEDS:
            root = f"{orig}/fewshot/k{k}/shot{s}"
            if not os.path.isdir(root):
                continue
            res = {}
            row = {p: i for i, p in enumerate(d.pixel_id)}
            for f in range(5):
                fd = f"{root}/fold{f}"
                for fn in sorted(os.listdir(fd)) if os.path.isdir(fd) else []:
                    if fn.endswith(".npz"):
                        z = np.load(f"{fd}/{fn}")
                        r = res.setdefault(fn[:-4], dict(folds=set(), ival={}, oof=np.full((len(d), 19), np.nan)))
                        r["oof"][[row[p] for p in z["pid_test"]]] = z["p_test"].mean(0)
                        r["ival"][f] = (np.array([row[p] for p in z["pid_ival"]]), z["p_ival"].mean(0).astype(np.float64))
                        r["folds"].add(f)
            res = {a: r for a, r in res.items() if len(r["folds"]) == 5}
            preds = {a: r["oof"] for a, r in res.items()}
            if "s2_tcnn" in res and "lsinr" in res:
                preds["s2_tcnn+lsinr"], _ = E.late(res, "s2_tcnn", "lsinr", Y, fold_of)
            for name, p in preds.items():
                r = dict(k=k, shot_seed=s, system=name, pooled_all=C.macro_ap(Y, p)[0])
                for reg in ("Karnataka", "Rajasthan"):
                    m = d.region.eq(reg).values
                    r[f"pooled_{reg}"] = C.macro_ap(Y[m], p[m], 5)[0]
                rows.append(r)
    out = f"{orig}/eval_fewshot_10km"
    os.makedirs(out, exist_ok=True)
    t = pd.DataFrame(rows)
    t.to_csv(f"{out}/fewshot_per_seed.csv", index=False)
    if len(t):
        t.groupby(["system", "k"]).agg(mean_all=("pooled_all", "mean"), sd_all=("pooled_all", "std"),
                                       n_shot_seeds=("pooled_all", "size")).reset_index().to_csv(f"{out}/fewshot_summary.csv", index=False)
    print(t.groupby(["system", "k"]).pooled_all.mean().unstack() if len(t) else "no few-shot runs", flush=True)

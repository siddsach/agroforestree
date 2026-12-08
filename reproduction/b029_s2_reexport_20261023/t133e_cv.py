"""B029 T133e/T133s2: blocked spatial cross-validation (protocol declared before running, T133e card, 2026-10-26).

Usage: t133e_cv.py folds  [--blocks 10 1 5 15]
       t133e_cv.py freeze
       t133e_cv.py train  --block B --fold F --arms a,b,... [--seeds 42 43 44]
       t133e_cv.py eval   --block B [--n-boot 1000] [--workers N]

Pool = the 17,671 pixels of the B026 core19 manifests target_seed42_{train,val,test} (old roles ignored); labels =
core19 one-hot of observed_species_id (non-core19 rows all-negative). Location groups (t133d_common) are atomic; a
group sits in the B km UTM 43N cell holding its centroid. Blocks go to K=5 folds by the historical-style best-of-2,000
random greedy assignment (score: zero (fold, species) cells, fold-size error, min relative support). Inside each
outer fold the training blocks are split the same way; inner fold 0 = inner validation, used for every choice
(epochs, early stopping, checkpoints, fusion weights). The test fold only receives predictions.
Outputs under $DATA/t133e: folds/folds_{B}km.csv + summary, frozen_config.json, runs/{B}km/fold{F}/{arm}.npz,
eval_{B}km/*.csv.
"""
import argparse, hashlib, json, os, random, subprocess, sys, time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "location_prior_external_20260818"))
import t133d_common as C

OUT = f"{C.DATA}/t133e"
K = 5
SEED = 20261026
ATTEMPTS = 2000
FEATS = {"s2": f"{OUT}/features/f4_semimonth.npz", "s1": f"{OUT}/features_s1/s1_semimonth.npz",
         "ae": f"{OUT}/alphaearth_pool.npz", "ps": f"{OUT}/features_ps/ps_semimonth.npz"}
# arm -> (kind, feature sources, coords in the model)
ARMS = {
    "lnet": ("nn_loc", [], True), "lsinr": ("sinr", [], True), "lxgb": ("xgb", [], True),
    "s2_tcnn": ("nn_tempcnn", ["s2"], False), "s2_tcnn_loc": ("nn_tempcnn", ["s2"], True),
    "s2_xgb": ("xgb", ["s2"], False), "s2_xgb_loc": ("xgb", ["s2"], True),
    "s2_mlp": ("mlp", ["s2"], False),  # also writes s2_mlp_apsel
    "s1_tcnn": ("nn_tempcnn", ["s1"], False), "s1_tcnn_loc": ("nn_tempcnn", ["s1"], True),
    "s12_tcnn": ("nn_tempcnn", ["s1", "s2"], False), "s12_tcnn_loc": ("nn_tempcnn", ["s1", "s2"], True),
    "ae_xgb": ("xgb", ["ae"], False), "ae_xgb_loc": ("xgb", ["ae"], True),
    # PlanetScope addendum (declared 2026-10-26, added after the first launch): run with --arms, evaluated with --tag _ps
    "ps_tcnn": ("nn_tempcnn", ["ps"], False), "ps_tcnn_loc": ("nn_tempcnn", ["ps"], True),
    # fusion addendum (declared 2026-10-26 after T134, secondary): two-branch TempCNN, S2 branch + PlanetScope branch;
    # evaluated only by t133e_fusion_addendum.py
    "s2ps_tcnn2": ("nn_tempcnn2", ["s2", "ps"], False),
}
ADDENDUM_ARMS = ["ps_tcnn", "ps_tcnn_loc", "s2ps_tcnn2"]
PRIMARY_ARMS = [a for a in ARMS if a not in ADDENDUM_ARMS]  # the frozen first-launch set
SENS_ARMS = ["lnet", "lsinr", "s2_tcnn", "s2_tcnn_loc", "s2_xgb"]
LOCATION = ["lsinr", "lnet"]
IMAGE = ["s2_tcnn", "s2_xgb", "s2_mlp", "s2_mlp_apsel", "s1_tcnn", "s12_tcnn", "ae_xgb", "ps_tcnn"]
EARLY = {"s2_tcnn_loc": "lnet", "s2_xgb_loc": "lxgb", "s1_tcnn_loc": "lnet", "s12_tcnn_loc": "lnet", "ae_xgb_loc": "lxgb",
         "ps_tcnn_loc": "lnet"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 24), b""):
            h.update(c)
    return h.hexdigest()


def pool():
    d = pd.concat([pd.read_csv(f"{C.MAN}/target_seed42_{s}.csv") for s in ("train", "val", "test")], ignore_index=True)
    assert d.pixel_id.is_unique and len(d) == 17671, len(d)
    d = d.sort_values("pixel_id").reset_index(drop=True)
    d["region"] = np.where(d.latitude < 20.0, "Karnataka", "Rajasthan")
    d["loc_group"] = C.location_groups(d)
    return d


# ---------------------------------------------------------------- folds
def assign(n, S, seed, k=K, attempts=ATTEMPTS):
    """n (blocks,) pixel counts, S (blocks, species) positives -> fold per block (best of `attempts`)."""
    tot = S.sum(0)
    has = tot > 0
    best = None
    for a in range(attempts):
        order = np.random.default_rng([seed, a]).permutation(len(n))
        fold, size, sup = np.empty(len(n), int), np.zeros(k), np.zeros((k, S.shape[1]))
        for b in order:
            f = int(np.argmin(size))
            fold[b] = f
            size[f] += n[b]
            sup[f] += S[b]
        key = (int((sup[:, has] == 0).sum()), round(float(np.abs(size / size.sum() - 1 / k).sum()), 2),
               -float((sup[:, has] / (tot[has] / k)).min()))
        if best is None or key < best[0]:
            best = (key, fold.copy(), a)
    return best


def folds(blocks_km):
    from pyproj import Transformer
    from sklearn.neighbors import BallTree
    os.makedirs(f"{OUT}/folds", exist_ok=True)
    d = pool()
    Y = C.Y(d)
    x, y = Transformer.from_crs("EPSG:4326", "EPSG:32643", always_xy=True).transform(d.longitude.values, d.latitude.values)
    cen = pd.DataFrame({"loc_group": d.loc_group, "x": x, "y": y}).groupby("loc_group")[["x", "y"]].mean()
    rad = np.radians(d[["latitude", "longitude"]].values)
    for B in blocks_km:
        path = f"{OUT}/folds/folds_{B:g}km.csv"
        assert not os.path.exists(path), f"refusing to overwrite {path}"
        size = B * 1000.0
        gb = (np.floor(cen.x / size).astype(int).astype(str) + "_" + np.floor(cen.y / size).astype(int).astype(str))
        block = d.loc_group.map(gb).values
        bid, binv = np.unique(block, return_inverse=True)
        n = np.bincount(binv, minlength=len(bid))
        S = np.zeros((len(bid), Y.shape[1]))
        np.add.at(S, binv, Y)
        key, bf, att = assign(n, S, SEED)
        fold = bf[binv]
        out = pd.DataFrame({"pixel_id": d.pixel_id, "loc_group": d.loc_group, "region": d.region, "block": block,
                            "fold": fold})
        summ = dict(block_km=B, n_pixels=len(d), n_groups=int(d.loc_group.nunique()), n_blocks=len(bid),
                    outer=dict(key=key, attempt=att), inner={})
        for f in range(K):
            tr = fold != f
            bi = np.unique(binv[tr])
            key_i, bfi, att_i = assign(n[bi], S[bi], SEED + 1 + f)
            m = dict(zip(bi, bfi))
            inner = np.full(len(d), -1)
            inner[tr] = [m[b] for b in binv[tr]]
            out[f"inner_{f}"] = inner
            te, iv = fold == f, inner == 0
            it = tr & ~iv
            dist = BallTree(rad[tr], metric="haversine").query(rad[te], k=1)[0][:, 0] * 6371.0088
            summ["inner"][f] = dict(key=key_i, attempt=att_i)
            summ[f"fold{f}"] = dict(
                n_test=int(te.sum()), n_inner_train=int(it.sum()), n_inner_val=int(iv.sum()),
                test_by_region=d.region[te].value_counts().to_dict(),
                test_species_support=Y[te].sum(0).astype(int).tolist(),
                inner_val_species_support=Y[iv].sum(0).astype(int).tolist(),
                inner_train_species_support=Y[it].sum(0).astype(int).tolist(),
                test_species_ge5=int((Y[te].sum(0) >= 5).sum()),
                nearest_train_km=dict(min=float(dist.min()), p05=float(np.percentile(dist, 5)),
                                      median=float(np.median(dist)), share_lt_1km=float((dist < 1).mean())))
        out.to_csv(path, index=False)
        summ["sha256"] = sha256(path)
        json.dump(summ, open(f"{OUT}/folds/folds_{B:g}km_summary.json", "w"), indent=1)
        print(json.dumps({k: v for k, v in summ.items() if k in ("block_km", "n_blocks", "outer", "sha256")}),
              {f: (summ[f"fold{f}"]["n_test"], summ[f"fold{f}"]["n_inner_val"], summ[f"fold{f}"]["test_species_ge5"],
                   round(summ[f"fold{f}"]["nearest_train_km"]["median"], 2)) for f in range(K)}, flush=True)


def freeze():
    path = f"{OUT}/frozen_config.json"
    assert not os.path.exists(path), "frozen config exists; never rewritten"
    repo = os.path.abspath(os.path.join(HERE, "..", ".."))
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    dirty = subprocess.check_output(["git", "status", "--porcelain", "reproduction"], cwd=repo, text=True).strip()
    assert not dirty, "commit the code before freezing"
    cfg = dict(frozen_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), code_commit=commit, protocol="T133e/T133s2",
               k=K, seed=SEED, attempts=ATTEMPTS, arms={a: list(v) for a, v in ARMS.items()}, primary_block_km=10,
               primary_arms=PRIMARY_ARMS, sensitivity_blocks_km=[1, 5, 15], sensitivity_arms=SENS_ARMS,
               seeds=[42, 43, 44], fusion="scalar convex logit weight, grid 0..1 step 0.05, inner validation macro AP",
               folds={os.path.basename(p): sha256(f"{OUT}/folds/{p}") for p in sorted(os.listdir(f"{OUT}/folds")) if p.endswith(".csv")},
               features={k: dict(path=v, sha256=sha256(v)) for k, v in FEATS.items()},
               manifests={s: sha256(f"{C.MAN}/target_seed42_{s}.csv") for s in ("train", "val", "test")})
    json.dump(cfg, open(path, "w"), indent=1)
    print(json.dumps(cfg, indent=1))


# ---------------------------------------------------------------- training
def load_feats(srcs, pids, flat):
    parts = []
    for s in srcs:
        key = "xgb" if (flat and s == "ae") else "series"
        if s == "ae" and not flat:
            raise ValueError("AlphaEarth is used flat (XGBoost) only")
        a = C.npz_features(FEATS[s], pids, key).astype(np.float32)
        parts.append(a)
    if flat:
        return np.concatenate([p.reshape(len(pids), -1) for p in parts], 1)
    return np.concatenate(parts, 2)  # (N, 48, channels) series concatenated on channels


def fit_xgb(Xfit, yfit, Xsel, ysel, Xout, seed, threads):
    """Stage 1 / historical XGBoost hyperparameters; early stopping on inner validation aucpr."""
    import xgboost as xgb
    n_pos, n_neg = int(yfit.sum()), int(len(yfit) - yfit.sum())
    if n_pos == 0:
        return np.zeros(len(Xout)), dict(note="no positive in inner train")
    m = xgb.XGBClassifier(n_estimators=500 if ysel.sum() else 100, max_depth=6, learning_rate=0.05, subsample=0.8,
                          colsample_bytree=0.8, min_child_weight=1.0, reg_lambda=1.0, reg_alpha=0.0, gamma=0.0,
                          random_state=seed, eval_metric="aucpr", early_stopping_rounds=30 if ysel.sum() else None,
                          scale_pos_weight=n_neg / n_pos, n_jobs=threads)
    if ysel.sum():
        m.fit(Xfit, yfit, eval_set=[(Xsel, ysel)], verbose=False)
    else:
        m.fit(Xfit, yfit, verbose=False)
    return m.predict_proba(Xout)[:, 1], dict(best_iteration=int(getattr(m, "best_iteration", 99) or 99))


def fit_sinr(seed, Lfit, Yfit, Lsel, Ysel, Lout):
    """B026 SINR target-only, retrained on this fold's inner train; epoch by inner-validation macro AP."""
    import torch
    import torch.nn.functional as F
    from location_prior_models import SINRCoordinateModel
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    m = SINRCoordinateModel(classes=Yfit.shape[1], levels=12, width=256, blocks=4, dropout=0.1)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    xt, yt = torch.tensor(Lfit, dtype=torch.float32), torch.tensor(Yfit, dtype=torch.float32)
    xs, xo = torch.tensor(Lsel, dtype=torch.float32), torch.tensor(Lout, dtype=torch.float32)
    best, best_p, best_ep, hist = -1.0, None, 0, []
    for ep in range(1, 21):
        m.train()
        g = torch.Generator().manual_seed(seed + ep)
        for idx in torch.randperm(len(xt), generator=g).split(512):
            loss = F.binary_cross_entropy_with_logits(m(xt[idx]), yt[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0)
            opt.step()
        m.eval()
        with torch.no_grad():
            ap = C.macro_ap(Ysel, torch.sigmoid(m(xs)).numpy().astype(np.float64))[0]
            hist.append(ap)
            if ap > best:
                best, best_ep, best_p = ap, ep, torch.sigmoid(m(xo)).numpy().astype(np.float64)
    return best_p, dict(best_epoch=best_ep, selection_ap=best, curve=hist)


def train(block, fold, arms, seeds):
    import torch
    import t133d_neural as N
    from t133_train_stage1 import fit_mlp
    threads = int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))
    torch.set_num_threads(threads)
    smoke = os.environ.get("T133E_SMOKE") == "1"  # timing/plumbing only: writes under smoke/, prints inner-val AP only
    fpath = f"{OUT}/folds/folds_{block:g}km.csv"
    if not smoke:
        assert os.path.exists(f"{OUT}/frozen_config.json"), "freeze the configuration first"
        fz = json.load(open(f"{OUT}/frozen_config.json"))
        assert sha256(fpath) == fz["folds"][os.path.basename(fpath)], "fold file differs from the frozen one"
    d = pool()
    fo = pd.read_csv(fpath).set_index("pixel_id").loc[d.pixel_id]
    Y = C.Y(d)
    te = (fo.fold.values == fold)
    iv = (~te) & (fo[f"inner_{fold}"].values == 0)
    it = (~te) & ~iv
    runs = os.environ.get("B028_RUNS_SUBDIR", "runs")  # B028: per-seed run trees (default unchanged)
    out_dir = f"{OUT}/{'smoke' if smoke else runs}/{block:g}km/fold{fold}"
    os.makedirs(out_dir, exist_ok=True)
    sel_out = np.r_[np.where(iv)[0], np.where(te)[0]]  # rows scored: inner validation then test
    n_iv = int(iv.sum())
    pids = d.pixel_id.tolist()
    coords = C.coord_features(d)
    cm, cs = coords[it].mean(0), np.clip(coords[it].std(0), 1e-6, None)
    Cz = ((coords - cm) / cs).astype(np.float32)
    LL = d[["latitude", "longitude"]].values.astype(np.float32)
    for arm in arms:
        kind, srcs, use_loc = ARMS[arm]
        path = f"{out_dir}/{arm}.npz"
        if os.path.exists(path):
            print("exists, skipping", path, flush=True)
            continue
        t0 = time.time()
        P, P2, infos = [], [], []
        for seed in seeds:
            if kind == "sinr":
                p, info = fit_sinr(seed, LL[it], Y[it], LL[iv], Y[iv], LL[sel_out])
            elif kind.startswith("nn_"):
                a = argparse.Namespace(arch=kind[3:], loc=use_loc and kind != "nn_loc", no_class_weight=True,
                                       split=load_feats(srcs[:1], pids, flat=False).shape[2] if kind == "nn_tempcnn2" else None)
                if kind == "nn_loc":
                    X = np.zeros((len(d), 1, 1), np.float32)
                else:
                    X = load_feats(srcs, pids, flat=False)
                    mu, sd = X[it].mean((0, 1)), np.clip(X[it].std((0, 1)), 1e-6, None)
                    X = ((X - mu) / sd).astype(np.float32)
                Yo = np.zeros((len(sel_out), Y.shape[1]), int)  # test labels are never passed to the trainer
                p, info, _ = N.run(a, seed, X[it], X[sel_out], Cz[it], Cz[sel_out], Y[it].astype(np.float32), Yo,
                                   es=(X[iv], Cz[iv], Y[iv]))
                info = {k: v for k, v in info.items() if k != "val_macro_ap"}
            else:
                X = load_feats(srcs, pids, flat=True) if srcs else np.zeros((len(d), 0), np.float32)
                if use_loc:
                    X = np.column_stack([X, coords])
                p, p2, info = np.zeros((len(sel_out), Y.shape[1])), np.zeros((len(sel_out), Y.shape[1])), []
                for k in range(Y.shape[1]):
                    if kind == "xgb":
                        p[:, k], inf = fit_xgb(X[it], Y[it, k], X[iv], Y[iv, k], X[sel_out], seed, threads)
                    else:
                        p_iv, inf, p_iv_ap = fit_mlp(X[it], Y[it, k], X[iv], Y[iv, k], seed, threads, Xte=X[te])
                        p[:, k] = np.r_[p_iv, inf.pop("p_test_f1sel")]
                        p2[:, k] = np.r_[p_iv_ap, inf.pop("p_test_apsel")]
                        inf.pop("history")
                    info.append(inf)
                P2.append(p2)
            P.append(p)
            infos.append(info)
            print(json.dumps(dict(arm=arm, seed=seed, ival_macro_ap=C.macro_ap(Y[iv], p[:n_iv])[0],
                                  seconds=round(time.time() - t0))), flush=True)
        meta = dict(block_km=block, fold=fold, arm=arm, seeds=seeds, n_inner_train=int(it.sum()), n_inner_val=n_iv,
                    n_test=int(te.sum()), seconds=round(time.time() - t0), info=infos)
        save = lambda pp, name: np.savez_compressed(  # noqa: E731
            f"{out_dir}/{name}.npz", pid_ival=np.array(pids)[iv], pid_test=np.array(pids)[te],
            p_ival=np.stack([q[:n_iv] for q in pp]).astype(np.float32),
            p_test=np.stack([q[n_iv:] for q in pp]).astype(np.float32), meta=json.dumps(meta, default=float))
        if kind == "mlp":
            save(P2, arm + "_apsel")
        save(P, arm)


# ---------------------------------------------------------------- evaluation
def fuse(pi, pl, w):
    return 1 / (1 + np.exp(-(w * C.logit(pi) + (1 - w) * C.logit(pl))))


def load_block(block, d):
    """-> dict arm -> dict(oof (N,19) seed-mean, oof_seeds (S,N,19), ival {fold: (idx, p)})"""
    row = {p: i for i, p in enumerate(d.pixel_id)}
    res = {}
    for f in range(K):
        fd = f"{OUT}/runs/{block:g}km/fold{f}"
        for fn in sorted(os.listdir(fd)) if os.path.isdir(fd) else []:
            if not fn.endswith(".npz"):
                continue
            arm = fn[:-4]
            z = np.load(f"{fd}/{fn}")
            r = res.setdefault(arm, dict(folds=set(), ival={}))
            ti = np.array([row[p] for p in z["pid_test"]])
            if "oof_seeds" not in r:
                r["oof_seeds"] = np.full((z["p_test"].shape[0], len(d), z["p_test"].shape[2]), np.nan)
            r["oof_seeds"][:, ti] = z["p_test"]
            r["ival"][f] = (np.array([row[p] for p in z["pid_ival"]]), z["p_ival"].mean(0).astype(np.float64))
            r["folds"].add(f)
    for arm, r in list(res.items()):
        if len(r["folds"]) < K:
            print("incomplete arm, dropped:", arm, sorted(r["folds"]), flush=True)
            del res[arm]
            continue
        r["oof"] = r["oof_seeds"].mean(0).astype(np.float64)
    return res


def late(res, img, loc, Y, fold_of):
    """Per fold: w on inner validation (macro AP over species with a positive), applied to the test fold."""
    out, ws = np.zeros_like(res[img]["oof"]), []
    grid = np.round(np.arange(0, 1.0001, 0.05), 2)
    for f in range(K):
        ii, pi = res[img]["ival"][f]
        il, pl = res[loc]["ival"][f]
        assert (ii == il).all()
        w = max(grid, key=lambda w: C.macro_ap(Y[ii], fuse(pi, pl, w))[0])
        te = fold_of == f
        out[te] = fuse(res[img]["oof"][te], res[loc]["oof"][te], w)
        ws.append(float(w))
    return out, ws


def _boot(args):
    name, y, pa, pb, g, n_boot, mp = args
    return name, C.cluster_bootstrap_delta(y, pa, pb, g, n_boot, min_pos=mp)


def evaluate(block, n_boot, workers, tag=""):
    from multiprocessing import Pool
    d = pool()
    fo = pd.read_csv(f"{OUT}/folds/folds_{block:g}km.csv").set_index("pixel_id").loc[d.pixel_id]
    fold_of = fo.fold.values
    Y = C.Y(d)
    lab = C.labels()
    res = load_block(block, d)
    out = f"{OUT}/eval_{block:g}km{tag}"
    os.makedirs(out, exist_ok=True)
    preds, weights = {a: r["oof"] for a, r in res.items()}, []
    for img in [a for a in IMAGE if a in res]:
        for loc in [l for l in LOCATION if l in res]:
            preds[f"{img}+{loc}"], ws = late(res, img, loc, Y, fold_of)
            weights.append(dict(image=img, location=loc, **{f"w_fold{f}": w for f, w in enumerate(ws)}))
    pd.DataFrame(weights).to_csv(f"{out}/fusion_weights.csv", index=False)
    regions = [("all", np.ones(len(d), bool), 1)] + [(r, d.region.eq(r).values, 5) for r in ("Karnataka", "Rajasthan")]
    rows, frows = [], []
    for name, p in preds.items():
        r = dict(arm=name)
        for reg, m, mp in regions:
            r[f"pooled_{reg}"], r[f"n_species_{reg}"] = C.macro_ap(Y[m], p[m], mp)
        fa = [C.macro_ap(Y[fold_of == f], p[fold_of == f], 5)[0] for f in range(K)]
        r["fold_mean"], r["fold_sd"] = float(np.mean(fa)), float(np.std(fa, ddof=1))
        if name in res:
            ps = [C.macro_ap(Y, s)[0] for s in res[name]["oof_seeds"]]
            r["per_seed_pooled_mean"], r["per_seed_pooled_sd"] = float(np.mean(ps)), float(np.std(ps, ddof=1))
        rows.append(r)
        for f in range(K):
            m = fold_of == f
            frows.append(dict(arm=name, fold=f, macro_ap=C.macro_ap(Y[m], p[m], 5)[0], n_species=C.macro_ap(Y[m], p[m], 5)[1]))
    pd.DataFrame(rows).to_csv(f"{out}/arms_pooled.csv", index=False)
    pd.DataFrame(frows).to_csv(f"{out}/arms_per_fold.csv", index=False)
    per = pd.DataFrame({k: C.per_species_ap(Y, v) for k, v in preds.items()})
    per.insert(0, "species", lab.target_label); per.insert(1, "positives", Y.sum(0))
    per.to_csv(f"{out}/per_species_ap.csv", index=False)
    # paired comparisons (A - B on identical rows)
    comps = []
    for img in [a for a in IMAGE if a in res]:
        for loc in [l for l in LOCATION if l in res]:
            comps.append((f"{img}+{loc}", loc, "late fusion - location"))
            comps.append((f"{img}+{loc}", img, "late fusion - image only"))
        if "lsinr" in res:
            comps.append((img, "lsinr", "image only - SINR"))
    for e, loc in EARLY.items():
        if e in res and loc in res:
            comps.append((e, loc, "early fusion - matched location model"))
    for a, b in [("s2_tcnn+lsinr", "s2_xgb+lsinr"), ("s2_tcnn+lsinr", "s2_mlp+lsinr"), ("s2_tcnn", "s2_xgb"),
                 ("s2_tcnn", "s2_mlp"), ("s12_tcnn+lsinr", "s2_tcnn+lsinr"), ("lsinr", "lnet"),
                 ("s2_tcnn+lsinr", "ae_xgb+lsinr"), ("s2_tcnn_loc", "s2_tcnn+lnet"),
                 ("ps_tcnn+lsinr", "s2_tcnn+lsinr"), ("ps_tcnn", "s2_tcnn")]:
        if a in preds and b in preds:
            comps.append((a, b, "model comparison"))
    jobs = [((a, b, kind, reg), Y[m], preds[a][m], preds[b][m], d.loc_group.values[m], n_boot, mp)
            for a, b, kind in comps for reg, m, mp in regions]
    with Pool(workers) as pool_:
        out_rows = pool_.map(_boot, jobs)
    drows = []
    for (a, b, kind, reg), r in out_rows:
        fd = [C.macro_ap(Y[fold_of == f], preds[a][fold_of == f], 5)[0] - C.macro_ap(Y[fold_of == f], preds[b][fold_of == f], 5)[0]
              for f in range(K)] if reg == "all" else [np.nan] * K
        drows.append(dict(a=a, b=b, comparison=kind, region=reg, **r, **{f"delta_fold{f}": v for f, v in enumerate(fd)}))
    pd.DataFrame(drows).to_csv(f"{out}/paired_deltas.csv", index=False)
    json.dump(dict(block_km=block, arms=sorted(res), n_boot=n_boot, n_pixels=len(d),
                   fold_sizes=np.bincount(fold_of).tolist()), open(f"{out}/eval_meta.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["folds", "freeze", "train", "eval"])
    ap.add_argument("--blocks", type=float, nargs="+", default=[10, 1, 5, 15])
    ap.add_argument("--block", type=float, default=10); ap.add_argument("--fold", type=int)
    ap.add_argument("--arms", default=""); ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--n-boot", type=int, default=1000); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tag", default="", help="eval output suffix (PlanetScope addendum: _ps)")
    a = ap.parse_args()
    if a.cmd == "folds":
        folds(a.blocks)
    elif a.cmd == "freeze":
        freeze()
    elif a.cmd == "train":
        arms = a.arms.split(",") if a.arms else (PRIMARY_ARMS if a.block == 10 else SENS_ARMS)
        train(a.block, a.fold, arms, a.seeds)
    else:
        evaluate(a.block, a.n_boot, a.workers, a.tag)


if __name__ == "__main__":
    main()

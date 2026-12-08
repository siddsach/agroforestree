"""B029 T136: location-source comparison under the frozen T133e 10 km protocol (declared before running, T136 card).

Usage: t136_location_sources.py embed
       t136_location_sources.py train --fold F [--arms a,b] [--seeds 42 43 44]
       t136_location_sources.py eval  [--n-boot 1000] [--workers 8]

embed  -> $DATA/t133e/t136/embeddings.npz for all 17,671 pool pixels: SatCLIP-ViT16-L10 output (256), SINR-external
          penultimate features (256), and the two external-frozen B026 priors' probabilities (19 each). Every
          checkpoint/asset is SHA256-verified first.
train  -> $DATA/t133e/runs/10km/fold{F}/{arm}.npz (T133e format: pid_ival, pid_test, p_ival/p_test (S, n, 19), meta).
eval   -> $DATA/t133e/t136/eval_10km/: selection table (inner validation only), pooled / per-fold / per-region /
          per-species AP for every location source and its late fusions with S2 TempCNN and S2 + PS TempCNN, paired
          location-group bootstraps.
"""
import argparse, hashlib, json, os, random, sys, time
from multiprocessing import Pool
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
LP = os.path.join(HERE, "..", "location_prior_external_20260818")
sys.path.insert(0, LP)
import t133d_common as C  # noqa: E402
import t133e_cv as E  # noqa: E402
import t133e_fusion_addendum as FA  # noqa: E402

B026 = os.environ.get("B026_RUNS",  # B028: overridable (default = the B026 Sherlock run root)
                      "/scratch/groups/dlobell/siddsach/data/agroforestree_outputs/location_prior_external_20260818/runs/b026_core19_v1")
EXT = {"sinr": (f"{B026}/sinr_coordinate/external_adapt/checkpoint_epoch_0003.pt", "53233914a7a7"),
       "satclip": (f"{B026}/satclip_bioclip/external_adapt/checkpoint_epoch_0001.pt", "241ebdd87bff")}
SATCLIP_CKPT = f"{C.DATA}/t133d/deps/satclip-vit16-l10.ckpt"
OUT = f"{E.OUT}/t136"
EMB = f"{OUT}/embeddings.npz"
LOCS = ["lnet", "lsinr", "sinr_ext", "sinr_ext_ft", "satclip_tgt", "satclip_ext", "satclip_ext_ft", "lnet_satclip",
        "lnet_sinrext"]
NEW = LOCS[2:]
FROZEN = {"sinr_ext": "p_sinr_ext", "satclip_ext": "p_satclip_ext"}


def sha(path):
    return E.sha256(path)


def pins():
    p = json.load(open(os.path.join(LP, "dependency_pins.json")))
    deps = os.environ.get("B028_DEPS")  # B028: same pinned files (SHA256-checked) under a relocated root
    if deps:
        p["bioclip"]["core20_text_bank_path"] = os.path.join(deps, os.path.basename(p["bioclip"]["core20_text_bank_path"]))
        p["satclip"]["local_repo"] = os.path.join(deps, os.path.basename(p["satclip"]["local_repo"]))
    return p


def verify(path, prefix=None, size=None, full=None):
    h = sha(path)
    assert (prefix is None or h.startswith(prefix)) and (full is None or h == full), f"SHA256 drift: {path}"
    assert size is None or os.path.getsize(path) == size, f"size drift: {path}"
    return h


def text_bank():
    import torch
    b = pins()["bioclip"]
    verify(b["core20_text_bank_path"], size=b["core20_text_bank_size"], full=b["core20_text_bank_sha256"])
    z = np.load(b["core20_text_bank_path"], allow_pickle=False)
    ids = [int(v) for v in z["species_ids"].tolist()]
    assert str(z["source_revision"].tolist()[0]) == b["model_revision"]
    want = C.labels().dataset_species_id.astype(int).tolist()
    return torch.tensor(z["embeddings"][[ids.index(s) for s in want]].astype(np.float32))


def satclip_encoder():
    from location_prior_models import load_satclip_encoder
    p = pins()["satclip"]
    verify(SATCLIP_CKPT, size=p["checkpoint_size"], full=p["checkpoint_sha256"])
    return load_satclip_encoder(os.path.join(p["local_repo"], "satclip"), SATCLIP_CKPT, "cpu")


class SatHead:
    """SatCLIPBioCLIPModel without its frozen encoder: operates on the precomputed SatCLIP output."""

    @staticmethod
    def build(bank, seed=None, state=None):
        import torch, torch.nn as nn
        from location_prior_models import SatCLIPBioCLIPModel
        if seed is not None:
            torch.manual_seed(seed)
        m = SatCLIPBioCLIPModel(nn.Identity(), 256, bank, hidden=512, temperature=0.07)
        if state is not None:
            m.load_state_dict({k: v for k, v in state.items() if not k.startswith("location_encoder.")}, strict=True)
        m.forward = lambda z: SatHead.fwd(m, z)
        return m

    @staticmethod
    def fwd(m, z):
        import torch, torch.nn.functional as F
        p = F.normalize(m.projector(z), dim=1)
        return p @ m.text_bank.t() / m.log_temperature.exp().clamp(0.01, 1.0) + m.class_bias


def sinr_from_state(state):
    from location_prior_models import SINRCoordinateModel
    m = SINRCoordinateModel(classes=19, levels=12, width=256, blocks=4, dropout=0.1)
    m.load_state_dict(state)
    return m


def embed():
    import torch
    os.makedirs(OUT, exist_ok=True)
    d = E.pool()
    ll = torch.tensor(np.column_stack([d.latitude.values, d.longitude.values]), dtype=torch.float64)
    meta = dict(n=len(d))
    for k, (path, pre) in EXT.items():
        meta[f"{k}_ext_checkpoint"], meta[f"{k}_ext_sha256"] = path, verify(path, pre)
    sd = torch.load(EXT["sinr"][0], map_location="cpu")["model_state"]
    m = sinr_from_state(sd).eval()
    with torch.no_grad():
        h = m.residual(torch.nn.functional.gelu(m.input(m.coordinate_encoding(ll.float()))))
        p_sinr = torch.sigmoid(m.head(h)).numpy()
        assert np.allclose(m.head(h).numpy(), m(ll).numpy(), atol=1e-5)
    enc = satclip_encoder()
    with torch.no_grad():
        z = torch.cat([enc(ll[i:i + 2048][:, [1, 0]]).float() for i in range(0, len(ll), 2048)])
    # full B026 model (real encoder) vs head on the precomputed output: must agree
    from location_prior_models import SatCLIPBioCLIPModel
    bank = text_bank()
    full = SatCLIPBioCLIPModel(enc, 256, bank, hidden=512, temperature=0.07)
    st = torch.load(EXT["satclip"][0], map_location="cpu")["model_state"]
    full.load_state_dict(st, strict=True)
    full.eval()
    head = SatHead.build(bank, state=st).eval()
    with torch.no_grad():
        p_sat = torch.sigmoid(head.forward(z)).numpy()
        chk = torch.sigmoid(full(ll[:500].float())).numpy()
    meta["satclip_head_vs_full_max_abs_diff"] = float(np.abs(chk - p_sat[:500]).max())
    assert meta["satclip_head_vs_full_max_abs_diff"] < 1e-4
    # T133d computed the same SatCLIP / SINR-external embeddings for the seed-42 train+val pixels: compare
    for name, arr in (("satclip_emb", z.numpy()), ("sinr_ext_emb", h.numpy())):
        f = f"{C.DATA}/t133d/location_emb/{name}.npz"
        if os.path.exists(f):
            old = np.load(f, allow_pickle=True)
            row = {p: i for i, p in enumerate(d.pixel_id)}
            idx = [row[p] for p in old["pixel_ids"] if p in row]
            meta[f"{name}_vs_t133d_max_abs_diff"] = float(np.abs(arr[idx] - old["xgb"][[p in row for p in old["pixel_ids"]]]).max())
    np.savez_compressed(EMB, pixel_ids=d.pixel_id.values, satclip=z.numpy().astype(np.float32),
                        sinr_ext=h.numpy().astype(np.float32), p_sinr_ext=p_sinr.astype(np.float32),
                        p_satclip_ext=p_sat.astype(np.float32))
    meta["embeddings_sha256"] = sha(EMB)
    meta["satclip_pins"] = pins()["satclip"]
    meta["bioclip_pins"] = pins()["bioclip"]
    json.dump(meta, open(f"{OUT}/embeddings_meta.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in meta.items() if "pins" not in k}, indent=1))


def fit_target(model, Xfit, Yfit, Xsel, Ysel, Xout, seed):
    """B026 target-phase recipe (as t133e_cv.fit_sinr) for any model taking X rows; epoch by inner-val macro AP."""
    import torch, torch.nn.functional as F
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=1e-4)
    xt, yt = torch.tensor(Xfit, dtype=torch.float32), torch.tensor(Yfit, dtype=torch.float32)
    xs, xo = torch.tensor(Xsel, dtype=torch.float32), torch.tensor(Xout, dtype=torch.float32)
    best, best_p, best_ep, hist = -1.0, None, 0, []
    for ep in range(1, 21):
        model.train()
        g = torch.Generator().manual_seed(seed + ep)
        for idx in torch.randperm(len(xt), generator=g).split(512):
            loss = F.binary_cross_entropy_with_logits(model.forward(xt[idx]), yt[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 5.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            ap = C.macro_ap(Ysel, torch.sigmoid(model.forward(xs)).numpy().astype(np.float64))[0]
            hist.append(ap)
            if ap > best:
                best, best_ep = ap, ep
                best_p = torch.sigmoid(model.forward(xo)).numpy().astype(np.float64)
    return best_p, dict(seed=seed, best_epoch=best_ep, inner_val_ap=best, curve=hist)


def train(fold, arms, seeds):
    import torch
    import t133d_neural as N
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    fz = json.load(open(f"{E.OUT}/frozen_config.json"))
    fpath = f"{E.OUT}/folds/folds_10km.csv"
    assert sha(fpath) == fz["folds"]["folds_10km.csv"], "fold file differs from the frozen one"
    emb = np.load(EMB, allow_pickle=True)
    d = E.pool()
    assert (emb["pixel_ids"] == d.pixel_id.values).all()
    fo = pd.read_csv(fpath).set_index("pixel_id").loc[d.pixel_id]
    Y = C.Y(d)
    te = fo.fold.values == fold
    iv = (~te) & (fo[f"inner_{fold}"].values == 0)
    it = (~te) & ~iv
    sel_out = np.r_[np.where(iv)[0], np.where(te)[0]]
    n_iv = int(iv.sum())
    pids = np.array(d.pixel_id.tolist())
    smoke = os.environ.get("T136_SMOKE") == "1"  # timing/plumbing only, written under t133e/smoke/, not used
    runs = os.environ.get("B028_RUNS_SUBDIR", "runs")  # B028: per-seed run trees (default unchanged)
    out_dir = f"{E.OUT}/{'smoke' if smoke else runs}/10km/fold{fold}"
    os.makedirs(out_dir, exist_ok=True)
    LL = d[["latitude", "longitude"]].values.astype(np.float32)
    bank = text_bank() if any(a.startswith("satclip") for a in arms) else None
    for arm in arms:
        path = f"{out_dir}/{arm}.npz"
        if os.path.exists(path):
            print("exists, skipping", path, flush=True)
            continue
        t0, P, infos = time.time(), [], []
        if arm in FROZEN:
            P, infos = [emb[FROZEN[arm]][sel_out].astype(np.float64)], [dict(frozen=True, checkpoint_sha256=sha(EXT[arm.split("_")[0]][0]))]
        else:
            for seed in seeds:
                if arm == "sinr_ext_ft":
                    import torch as T
                    m = sinr_from_state(T.load(EXT["sinr"][0], map_location="cpu")["model_state"])
                    p, info = fit_target(m, LL[it], Y[it], LL[iv], Y[iv], LL[sel_out], seed)
                elif arm in ("satclip_tgt", "satclip_ext_ft"):
                    import torch as T
                    st = T.load(EXT["satclip"][0], map_location="cpu")["model_state"] if arm == "satclip_ext_ft" else None
                    m = SatHead.build(bank, seed=seed, state=st)
                    Z = emb["satclip"]
                    p, info = fit_target(m, Z[it], Y[it], Z[iv], Y[iv], Z[sel_out], seed)
                elif arm in ("lnet_satclip", "lnet_sinrext"):
                    Z = emb["satclip" if arm == "lnet_satclip" else "sinr_ext"].astype(np.float32)
                    mu, sd = Z[it].mean(0), np.clip(Z[it].std(0), 1e-6, None)
                    Z = ((Z - mu) / sd).astype(np.float32)
                    X = np.zeros((len(d), 1, 1), np.float32)
                    a = argparse.Namespace(arch="loc", loc=False, no_class_weight=True)
                    Yo = np.zeros((len(sel_out), Y.shape[1]), int)  # test labels never passed to the trainer
                    p, info, _ = N.run(a, seed, X[it], X[sel_out], Z[it], Z[sel_out], Y[it].astype(np.float32), Yo,
                                       es=(X[iv], Z[iv], Y[iv]))
                    info = {k: v for k, v in info.items() if k != "val_macro_ap"}
                else:
                    raise ValueError(arm)
                P.append(p)
                infos.append(info)
                print(json.dumps(dict(arm=arm, fold=fold, seed=seed, ival_macro_ap=C.macro_ap(Y[iv], p[:n_iv])[0],
                                      seconds=round(time.time() - t0))), flush=True)
        meta = dict(block_km=10, fold=fold, arm=arm, seeds=seeds if arm not in FROZEN else ["external"], task="T136",
                    n_inner_train=int(it.sum()), n_inner_val=n_iv, n_test=int(te.sum()), seconds=round(time.time() - t0),
                    info=infos, embeddings_sha256=sha(EMB))
        np.savez_compressed(path, pid_ival=pids[iv], pid_test=pids[te],
                            p_ival=np.stack([q[:n_iv] for q in P]).astype(np.float32),
                            p_test=np.stack([q[n_iv:] for q in P]).astype(np.float32), meta=json.dumps(meta, default=float))
        print(json.dumps(dict(arm=arm, fold=fold, ival_macro_ap_seedmean=C.macro_ap(Y[iv], np.mean(P, 0)[:n_iv])[0])), flush=True)


def evaluate(n_boot, workers):
    d = E.pool()
    fpath = f"{E.OUT}/folds/folds_10km.csv"
    assert sha(fpath) == json.load(open(f"{E.OUT}/frozen_config.json"))["folds"]["folds_10km.csv"]
    fold_of = pd.read_csv(fpath).set_index("pixel_id").loc[d.pixel_id].fold.values
    Y, lab = C.Y(d), C.labels()
    res = E.load_block(10, d)
    missing = [a for a in LOCS + ["s2_tcnn", "ps_tcnn"] if a not in res]
    assert not missing, f"missing arms: {missing}"
    out = f"{OUT}/eval_10km"
    os.makedirs(out, exist_ok=True)
    # 1) selection on inner validation only
    srows = []
    for L in LOCS:
        aps = [C.macro_ap(Y[res[L]["ival"][f][0]], res[L]["ival"][f][1])[0] for f in range(E.K)]
        srows.append(dict(location=L, inner_val_macro_ap_mean=float(np.mean(aps)), **{f"inner_val_fold{f}": v for f, v in enumerate(aps)}))
    sel = pd.DataFrame(srows)
    best = sel.location[sel.inner_val_macro_ap_mean.values.argmax()]  # argmax = first maximum in LOCS order
    sel["selected"] = sel.location == best
    sel.to_csv(f"{out}/selection_inner_val.csv", index=False)
    print(sel.round(4).to_string(), flush=True)
    # 2) predictions: singles, S2 + L, S2 + PS + L, S2 + PS
    preds = {a: res[a]["oof"] for a in LOCS + ["s2_tcnn", "ps_tcnn"]}
    systems = {"s2_tcnn+ps_tcnn": ["s2_tcnn", "ps_tcnn"]}
    for L in LOCS:
        systems[f"s2_tcnn+{L}"] = ["s2_tcnn", L]
        systems[f"s2_tcnn+ps_tcnn+{L}"] = ["s2_tcnn", "ps_tcnn", L]
    wrows = []
    for name, srcs in systems.items():
        preds[name], ws = FA.late(res, srcs, Y, fold_of)
        wrows += [dict(system=name, **w) for w in ws]
    pd.DataFrame(wrows).to_csv(f"{out}/fusion_weights.csv", index=False)
    regions = [("all", np.ones(len(d), bool), 1)] + [(r, d.region.eq(r).values, 5) for r in ("Karnataka", "Rajasthan")]
    rows, frows = [], []
    for name, p in preds.items():
        r = dict(arm=name, location=next((L for L in LOCS if name == L or name.endswith("+" + L)), ""))
        for reg, m, mp in regions:
            r[f"pooled_{reg}"], r[f"n_species_{reg}"] = C.macro_ap(Y[m], p[m], mp)
        fa = [C.macro_ap(Y[fold_of == f], p[fold_of == f], 5)[0] for f in range(E.K)]
        r["fold_mean"], r["fold_sd"] = float(np.mean(fa)), float(np.std(fa, ddof=1))
        if name in res:
            ps = [C.macro_ap(Y, s)[0] for s in res[name]["oof_seeds"]]
            r["n_seeds"] = len(ps)
            r["per_seed_pooled_mean"] = float(np.mean(ps))
            r["per_seed_pooled_sd"] = float(np.std(ps, ddof=1)) if len(ps) > 1 else np.nan
        rows.append(r)
        frows += [dict(arm=name, fold=f, macro_ap=fa[f]) for f in range(E.K)]
    pd.DataFrame(rows).to_csv(f"{out}/arms_pooled.csv", index=False)
    pd.DataFrame(frows).to_csv(f"{out}/arms_per_fold.csv", index=False)
    per = pd.DataFrame({k: C.per_species_ap(Y, v) for k, v in preds.items()})
    per.insert(0, "species", lab.target_label); per.insert(1, "positives", Y.sum(0))
    per.to_csv(f"{out}/per_species_ap.csv", index=False)
    preg = [pd.DataFrame(dict(region=reg, species=lab.target_label, positives=Y[m].sum(0), arm=k, ap=C.per_species_ap(Y[m], v[m])))
            for reg, m, mp in regions[1:] for k, v in preds.items()]
    pd.concat(preg).to_csv(f"{out}/per_species_region_ap.csv", index=False)
    # 3) paired comparisons
    comps = []
    for L in LOCS:
        if L != "lsinr":
            comps.append((L, "lsinr"))
        if L != "lnet":
            comps.append((L, "lnet"))
        comps += [(f"s2_tcnn+{L}", L), (f"s2_tcnn+ps_tcnn+{L}", "s2_tcnn+ps_tcnn")]
        if L != "lsinr":
            comps += [(f"s2_tcnn+{L}", "s2_tcnn+lsinr"), (f"s2_tcnn+ps_tcnn+{L}", "s2_tcnn+ps_tcnn+lsinr")]
    comps.append((f"s2_tcnn+{best}", "s2_tcnn"))
    jobs = [((a, b, reg), Y[m], preds[a][m], preds[b][m], d.loc_group.values[m], n_boot, mp)
            for a, b in comps for reg, m, mp in regions]
    with Pool(workers) as pool_:
        rb = pool_.map(E._boot, jobs)
    drows = []
    for (a, b, reg), r in rb:
        fd = [C.macro_ap(Y[fold_of == f], preds[a][fold_of == f], 5)[0] - C.macro_ap(Y[fold_of == f], preds[b][fold_of == f], 5)[0]
              for f in range(E.K)] if reg == "all" else [np.nan] * E.K
        drows.append(dict(a=a, b=b, region=reg, **r, **{f"delta_fold{f}": v for f, v in enumerate(fd)}))
    pd.DataFrame(drows).to_csv(f"{out}/paired_deltas.csv", index=False)
    json.dump(dict(block_km=10, locations=LOCS, selected=best, n_boot=n_boot, n_pixels=len(d), systems=systems,
                   embeddings_sha256=sha(EMB)), open(f"{out}/eval_meta.json", "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["embed", "train", "eval"])
    ap.add_argument("--fold", type=int)
    ap.add_argument("--arms", default=",".join(NEW))
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.cmd == "embed":
        embed()
    elif a.cmd == "train":
        train(a.fold, a.arms.split(","), a.seeds)
    else:
        evaluate(a.n_boot, a.workers)


if __name__ == "__main__":
    main()

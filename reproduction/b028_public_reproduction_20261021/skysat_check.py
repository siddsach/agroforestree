"""B028 SkySat diagnostic check. Diagnostic only.

Usage (container): skysat_check.py ATTEMPT_DIR OUT_DIR {sanity|embed|baselines|report}
  sanity     image loading (size, mode, channel order, BioCLIP normalisation), crop <-> tree_id <-> label agreement with the
             public tree_metadata.csv, public crop vs Oak copy bytes, per-species sample grid PNG, LoRA prediction
             statistics and per-epoch inner-val AP / loss (P1 run, seed 42), Oak skysat_chips .npy format.
  embed      (1 GPU) frozen BioCLIP-2 image embeddings (P1 eval transform, no LoRA) and ImageNet ResNet-50 (torchvision
             IMAGENET1K_V1, pinned file) pooled features for all 17,671 pool pixels -> OUT/emb_{bioclip,resnet50}.npz
  baselines  (CPU) 10 km folds, seed 42: logistic regression per species on each embedding (C in {1e-3..10} chosen by
             inner-validation macro AP; test scored once with the chosen C) and XGBoost (P1 recipe, early stopping on
             inner validation) on colour / texture / crop-size statistics -> OUT/runs/fold{F}/{method}.npz
  report     pooled / per-region macro AP of every method vs the SkySat LoRA arm (prelim_s42) and chance; paired
             location-group bootstraps (1,000) baseline - LoRA -> OUT/results.csv, OUT/paired.csv
"""
import json, os, sys
from pathlib import Path

import numpy as np

OAK_CHIPS = "/oak/stanford/groups/dlobell/siddsach/karnataka_streetview/merged_karnataka_rajasthan_v1/skysat_chips"
METHODS = ["logreg_bioclip", "logreg_resnet50", "xgb_stats"]


def env(att, view="prelim_s42"):
    prov = json.load(open(att / "provenance.json"))
    inp = Path(prov["input_root"])
    os.environ["B029_DATA"] = str(att / "views" / view / "data")
    os.environ["B029_MANIFESTS"] = str(inp / "pool" / "manifests")
    here = Path(__file__).resolve().parent
    for p in (here, here.parent / "b029_s2_reexport_20261023", here.parent / "location_prior_external_20260818"):
        sys.path.insert(0, str(p))
    import t133d_common as C
    import t133e_cv as E
    import lora_arm as LA
    d = E.pool()
    return inp, C, E, LA, d


def stats_features(img):
    """Colour, texture and crop-size statistics of one RGB crop (float in 0-255)."""
    a = np.asarray(img, dtype=np.float32)
    h, w = a.shape[:2]
    f = [h, w, h * w, w / h]
    hsv = np.asarray(img.convert("HSV"), dtype=np.float32)
    for x in (a, hsv):
        for c in range(3):
            v = x[..., c].ravel()
            f += [v.mean(), v.std(), *np.percentile(v, [10, 50, 90])]
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    s = r + g + b + 1e-6
    f += [(2 * g - r - b).mean(), (g / s).mean(), (r / s).mean(), (b / s).mean()]
    gray = a.mean(2)
    gy, gx = np.gradient(gray) if min(h, w) > 1 else (np.zeros_like(gray), np.zeros_like(gray))
    gm = np.hypot(gx, gy)
    lap = (np.roll(gray, 1, 0) + np.roll(gray, -1, 0) + np.roll(gray, 1, 1) + np.roll(gray, -1, 1) - 4 * gray)
    f += [gm.mean(), gm.std(), lap.var(), gray.std()]
    return np.array(f, np.float32)


def sanity(att, out):
    import csv, hashlib
    import pandas as pd
    from PIL import Image
    inp, C, E, LA, d = env(att)
    pids = d.pixel_id.tolist()
    paths = LA.image_paths("skysat", pids, str(inp))
    rep = {}
    rep["pool_pixels"], rep["with_crop"] = len(pids), int(sum(p is not None for p in paths))
    sizes, modes, means = [], {}, []
    for p in paths:
        im = Image.open(p)
        modes[im.mode] = modes.get(im.mode, 0) + 1
        sizes.append(im.size)
        means.append(np.asarray(im.convert("RGB"), np.float32).reshape(-1, 3).mean(0))
    s = np.array(sizes)
    rep["modes"] = modes
    rep["width_px"] = dict(zip(["min", "p10", "median", "p90", "max"], np.percentile(s[:, 0], [0, 10, 50, 90, 100]).tolist()))
    rep["height_px"] = dict(zip(["min", "p10", "median", "p90", "max"], np.percentile(s[:, 1], [0, 10, 50, 90, 100]).tolist()))
    rep["share_le_16px_side"] = float((s.max(1) <= 16).mean())
    m = np.array(means)
    rep["mean_RGB_as_loaded"] = m.mean(0).round(2).tolist()
    rep["share_crops_mean_B_gt_R"] = float((m[:, 2] > m[:, 0]).mean())
    rep["loader"] = "PIL Image.open(...).convert('RGB') (RGB order; no OpenCV/BGR path); BioCLIP/CLIP mean/std " \
                    f"{LA.CLIP_MEAN}/{LA.CLIP_STD}; eval Resize(224, bicubic)+CenterCrop(224) = upsampling x{224 / np.median(s.max(1)):.1f} at the median side"
    # crop <-> tree_id <-> label
    meta = {r["tree_id"]: r for r in csv.DictReader(open(inp / "source_coop" / "tree_metadata.csv"))}
    lab = C.labels()
    name_of = dict(zip(lab.dataset_species_id, lab.target_label))
    mism, miss, noflag = [], 0, 0
    for _, r in d.iterrows():
        t = meta.get(f"{r.pixel_id}_0")
        if t is None:
            miss += 1
            continue
        if t.get("has_skysat") != "1":
            noflag += 1
        if t["species_label"].strip().lower() != str(r.observed_species_name).strip().lower():
            mism.append((r.pixel_id, t["species_label"], r.observed_species_name))
    rep["tree_metadata_missing"] = miss
    rep["has_skysat_flag_not_1"] = noflag
    rep["label_mismatch_crop_tree_vs_pool"] = len(mism)
    rep["label_mismatch_examples"] = mism[:10]
    # public crop vs Oak copy (same file name)
    same, diff, absent = 0, 0, 0
    for p in paths[::20]:
        q = f"{OAK_CHIPS}/{os.path.basename(p)}"
        if not os.path.exists(q):
            absent += 1
            continue
        h = lambda x: hashlib.sha256(open(x, "rb").read()).hexdigest()  # noqa: E731
        same, diff = (same + 1, diff) if h(p) == h(q) else (same, diff + 1)
    rep["public_vs_oak_jpg_every_20th"] = dict(identical=same, different=diff, absent_on_oak=absent)
    # Oak .npy chips
    import glob
    npy = sorted(glob.glob(f"{OAK_CHIPS}/*.npy"))
    shp = [np.load(f, mmap_mode="r") for f in npy[::50]]
    rep["oak_npy"] = dict(files=len(npy), jpg_files=len(glob.glob(f"{OAK_CHIPS}/*.jpg")),
                          bands=sorted({a.shape[-1] for a in shp}), dtypes=sorted({str(a.dtype) for a in shp}),
                          side_px=dict(min=int(min(min(a.shape[:2]) for a in shp)), max=int(max(max(a.shape[:2]) for a in shp)),
                                       median=float(np.median([max(a.shape[:2]) for a in shp]))),
                          example=dict(file=os.path.basename(npy[0]), shape=list(np.load(npy[0]).shape),
                                       jpg_size_same_name=list(Image.open(npy[0][:-4] + ".jpg").size) if os.path.exists(npy[0][:-4] + ".jpg") else None))
    # LoRA predictions and curves (P1 run, seed 42)
    fo = pd.read_csv(f"{E.OUT}/folds/folds_10km.csv").set_index("pixel_id").loc[d.pixel_id]
    Y = C.Y(d)
    pr = []
    for f in range(5):
        z = np.load(f"{E.OUT}/runs/10km/fold{f}/skysat_lora.npz")
        info = json.loads(str(z["meta"]))["info"][0]
        p = z["p_test"][0]
        pr.append(dict(fold=f, best_epoch=info["best_epoch"], selection_ap=info["selection_ap"],
                       ival_curve=[round(x, 4) for x in info["curve"]], test_p_min=float(p.min()), test_p_max=float(p.max()),
                       share_p_gt_0_99=float((p > 0.99).mean()), share_p_lt_1e_3=float((p < 1e-3).mean()),
                       median_within_species_std=float(np.median(p.std(0))),
                       unique_rows=int(len(np.unique(p.round(6), axis=0)))))
    rep["lora_seed42"] = pr
    # sample grid per species
    from PIL import ImageDraw
    rng = np.random.default_rng(0)
    cell, per = 64, 12
    grid = Image.new("RGB", (cell * per + 200, cell * len(lab)), "white")
    dr = ImageDraw.Draw(grid)
    for j, sid in enumerate(lab.dataset_species_id):
        idx = np.where(Y[:, j] == 1)[0]
        dr.text((4, j * cell + 24), name_of[sid][:28], fill="black")
        for k, i in enumerate(rng.choice(idx, size=min(per, len(idx)), replace=False)):
            grid.paste(Image.open(paths[i]).convert("RGB").resize((cell, cell), Image.NEAREST), (200 + k * cell, j * cell))
    grid.save(out / "sample_grid_per_species.png")
    json.dump(rep, open(out / "sanity.json", "w"), indent=1, default=float)
    print(json.dumps(rep, indent=1, default=float)[:4000])


def embed(att, out):
    import torch
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset
    from torchvision import models, transforms
    inp, C, E, LA, d = env(att)
    pids = d.pixel_id.tolist()
    paths = LA.image_paths("skysat", pids, str(inp))
    dev = torch.device("cuda")
    deps = inp / "deps"
    sys.path.insert(0, f"{deps}/clip_lora_repo/CLIP-LoRA-Species-Mapping")
    import clip
    tf_clip = transforms.Compose([transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC), transforms.CenterCrop(224),
                                  transforms.ToTensor(), transforms.Normalize(LA.CLIP_MEAN, LA.CLIP_STD)])
    tf_rn = transforms.Compose([transforms.Resize(224, interpolation=transforms.InterpolationMode.BILINEAR), transforms.CenterCrop(224),
                                transforms.ToTensor(), transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])

    class DS(Dataset):
        def __init__(self, tf):
            self.tf = tf

        def __len__(self):
            return len(paths)

        def __getitem__(self, i):
            return self.tf(Image.open(paths[i]).convert("RGB"))

    model, _ = clip.load(f"{deps}/bioclip_lora_weights/bio_clip_model_weights.pt", device=dev)
    model.eval()
    fs = []
    with torch.no_grad():
        for x in DataLoader(DS(tf_clip), batch_size=128, num_workers=6):
            with torch.autocast("cuda", dtype=torch.float16):
                f = model.encode_image(x.to(dev)).float()
            fs.append((f / f.norm(dim=-1, keepdim=True)).cpu().numpy())
    np.savez_compressed(out / "emb_bioclip.npz", pixel_ids=np.array(pids), xgb=np.concatenate(fs))
    del model
    rn = models.resnet50()
    w = deps / "resnet50-0676ba61.pth" if (deps / "resnet50-0676ba61.pth").exists() else \
        Path.home() / ".cache/torch/hub/checkpoints/resnet50-0676ba61.pth"
    rn.load_state_dict(torch.load(w, map_location="cpu"))
    rn.fc = torch.nn.Identity()
    rn = rn.to(dev).eval()
    fs = []
    with torch.no_grad():
        for x in DataLoader(DS(tf_rn), batch_size=128, num_workers=6):
            fs.append(rn(x.to(dev)).float().cpu().numpy())
    np.savez_compressed(out / "emb_resnet50.npz", pixel_ids=np.array(pids), xgb=np.concatenate(fs))
    import hashlib
    json.dump(dict(resnet50_weights=str(w), sha256=hashlib.sha256(open(w, "rb").read()).hexdigest()),
              open(out / "embed_meta.json", "w"), indent=1)
    print("embeddings written", flush=True)


def baselines(att, out):
    import pandas as pd
    from PIL import Image
    from sklearn.linear_model import LogisticRegression
    inp, C, E, LA, d = env(att)
    pids = d.pixel_id.tolist()
    paths = LA.image_paths("skysat", pids, str(inp))
    threads = int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))
    fo = pd.read_csv(f"{E.OUT}/folds/folds_10km.csv").set_index("pixel_id").loc[d.pixel_id]
    Y = C.Y(d)
    sp = out / "stats_features.npz"
    if not sp.exists():
        np.savez_compressed(sp, pixel_ids=np.array(pids), xgb=np.stack([stats_features(Image.open(p).convert("RGB")) for p in paths]))
    X = {"logreg_bioclip": C.npz_features(str(out / "emb_bioclip.npz"), pids), "logreg_resnet50": C.npz_features(str(out / "emb_resnet50.npz"), pids),
         "xgb_stats": C.npz_features(str(sp), pids)}
    for f in range(5):
        te = fo.fold.values == f
        iv = (~te) & (fo[f"inner_{f}"].values == 0)
        it = (~te) & ~iv
        od = out / "runs" / f"fold{f}"
        od.mkdir(parents=True, exist_ok=True)
        for meth, A in X.items():
            if (od / f"{meth}.npz").exists():
                continue
            A = A.astype(np.float64)
            mu, sd = A[it].mean(0), np.clip(A[it].std(0), 1e-6, None)
            Z = (A - mu) / sd
            info = {}
            if meth.startswith("logreg"):
                best = (-1, None, None)
                for Cv in (1e-3, 1e-2, 1e-1, 1.0, 10.0):
                    piv, pte = np.zeros((iv.sum(), 19)), np.zeros((te.sum(), 19))
                    for j in range(19):
                        if Y[it, j].sum() == 0:
                            continue
                        m = LogisticRegression(C=Cv, max_iter=2000, random_state=42).fit(Z[it], Y[it, j])
                        piv[:, j], pte[:, j] = m.predict_proba(Z[iv])[:, 1], m.predict_proba(Z[te])[:, 1]
                    ap = C.macro_ap(Y[iv], piv)[0]
                    info[str(Cv)] = ap
                    if ap > best[0]:
                        best = (ap, piv, pte, Cv)
                piv, pte = best[1], best[2]
                info["chosen_C"] = best[3]
            else:
                piv, pte = np.zeros((iv.sum(), 19)), np.zeros((te.sum(), 19))
                sel = np.r_[np.where(iv)[0], np.where(te)[0]]
                for j in range(19):
                    p, _ = E.fit_xgb(Z[it], Y[it, j], Z[iv], Y[iv, j], Z[sel], 42, threads)
                    piv[:, j], pte[:, j] = p[:iv.sum()], p[iv.sum():]
            info["ival_macro_ap"] = C.macro_ap(Y[iv], piv)[0]
            np.savez_compressed(od / f"{meth}.npz", pid_ival=np.array(pids)[iv], pid_test=np.array(pids)[te],
                                p_ival=piv[None].astype(np.float32), p_test=pte[None].astype(np.float32),
                                meta=json.dumps(info, default=float))
            print(json.dumps(dict(fold=f, method=meth, **{k: v for k, v in info.items()})), flush=True)


def report(att, out):
    import pandas as pd
    from multiprocessing import Pool
    inp, C, E, LA, d = env(att)
    Y = C.Y(d)
    row = {p: i for i, p in enumerate(d.pixel_id)}
    fo = pd.read_csv(f"{E.OUT}/folds/folds_10km.csv").set_index("pixel_id").loc[d.pixel_id]

    def oof(tmpl):
        o = np.full((len(d), 19), np.nan)
        for f in range(5):
            z = np.load(tmpl.format(f=f))
            o[[row[p] for p in z["pid_test"]]] = z["p_test"].mean(0)
        assert not np.isnan(o).any()
        return o
    P = {"skysat_lora (P1, seed 42)": oof(f"{E.OUT}/runs/10km/fold{{f}}/skysat_lora.npz")}
    for m in METHODS:
        P[m] = oof(str(out / "runs" / "fold{f}" / f"{m}.npz"))
    regions = [("all", np.ones(len(d), bool), 1)] + [(r, d.region.eq(r).values, 5) for r in ("Karnataka", "Rajasthan")]
    rows = [dict(method=k, **{f"ap_{r}": C.macro_ap(Y[m], p[m], mp)[0] for r, m, mp in regions}) for k, p in P.items()]
    rows.append(dict(method="chance (prevalence)", **{f"ap_{r}": float(Y[m][:, Y[m].sum(0) >= mp].mean(0).mean()) for r, m, mp in regions}))
    pd.DataFrame(rows).to_csv(out / "results.csv", index=False)
    jobs = [((m, r), Y[mm], P[m][mm], P["skysat_lora (P1, seed 42)"][mm], d.loc_group.values[mm], 1000, mp)
            for m in METHODS for r, mm, mp in regions]
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))) as pool:
        res = pool.map(E._boot, jobs)
    pd.DataFrame([dict(comparison=f"{m} - skysat_lora", region=r, **v) for (m, r), v in res]).to_csv(out / "paired.csv", index=False)
    print(pd.DataFrame(rows).round(4).to_string(index=False))


if __name__ == "__main__":
    att, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    dict(sanity=sanity, embed=embed, baselines=baselines, report=report)[sys.argv[3]](att, out)

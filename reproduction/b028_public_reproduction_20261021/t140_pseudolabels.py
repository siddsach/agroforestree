"""B028 T140 pseudo-label experiment (declared before running).

Usage (container):
  t140_pseudolabels.py ATTEMPT zeroshot                   (1 GPU) BioCLIP-2 zero-shot scores on every pool GSV image
  t140_pseudolabels.py ATTEMPT crossfit FOLD HALF SEED    (1 GPU) GSV LoRA trained on half HALF (A|B) of outer fold
                                                          FOLD's training blocks, predicts the other half
  t140_pseudolabels.py ATTEMPT s2 FOLD SEED SETTING       (CPU) S2 TempCNN on pseudo-labels (SETTING zeroshot|crossfit)
  t140_pseudolabels.py ATTEMPT report VIEW SEEDS OUT      tables, paired bootstraps vs the human-label s2_tcnn row
Outputs under ATTEMPT/t140/.
"""
import hashlib, json, os, sys, time
from pathlib import Path

import numpy as np


def env(att, view=None):
    prov = json.load(open(att / "provenance.json"))
    inp = Path(prov["input_root"])
    os.environ["B029_DATA"] = str(att / "views" / view / "data") if view else str(att / "data")
    os.environ["B029_MANIFESTS"] = str(inp / "pool" / "manifests")
    here = Path(__file__).resolve().parent
    for p in (here, here.parent / "b029_s2_reexport_20261023"):
        sys.path.insert(0, str(p))
    import pandas as pd
    import t133d_common as C
    import t133e_cv as E
    d = E.pool()
    fo = pd.read_csv(f"{E.OUT}/folds/folds_10km.csv").set_index("pixel_id").loc[d.pixel_id]
    return inp, pd, C, E, d, fo


def h(s):
    return int(hashlib.sha256(s.encode()).hexdigest(), 16)


def halves(fo, F):
    """Fixed rule: among outer fold F's training rows, A = blocks with sha256(block) % 2 == 0."""
    R = fo.fold.values != F
    blk = fo.block.astype(str).values
    a = np.array([h(b) % 2 == 0 for b in blk])
    val = np.array([h("val" + b) % 5 == 0 for b in blk])
    return R, R & a, R & ~a, val


def zeroshot(att):
    import torch
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms
    inp, pd, C, E, d, fo = env(att)
    import lora_arm as LA
    deps = inp / "deps"
    sys.path.insert(0, f"{deps}/clip_lora_repo/CLIP-LoRA-Species-Mapping")
    import clip
    dev = torch.device("cuda")
    pids = d.pixel_id.tolist()
    paths = LA.image_paths("gsv", pids, str(inp))
    has = np.array([p is not None for p in paths])
    model, _ = clip.load(f"{deps}/bioclip_lora_weights/bio_clip_model_weights.pt", device=dev)
    model.eval()
    names = C.labels().target_label.tolist()
    with torch.no_grad():
        W = []
        for nm in names:
            f = model.encode_text(clip.tokenize([t.format(nm) for t in LA.TEMPLATES]).to(dev)).float()
            f = (f / f.norm(dim=-1, keepdim=True)).mean(0)
            W.append(f / f.norm())
        W = torch.stack(W, 1)
    tf = transforms.Compose([transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC), transforms.CenterCrop(224),
                             transforms.ToTensor(), transforms.Normalize(LA.CLIP_MEAN, LA.CLIP_STD)])
    idx = np.where(has)[0]

    class DS(Dataset):
        def __len__(self):
            return len(idx)

        def __getitem__(self, k):
            return tf(Image.open(paths[idx[k]]).convert("RGB"))
    cos = []
    with torch.no_grad():
        for x in DataLoader(DS(), batch_size=128, num_workers=6):
            with torch.autocast("cuda", dtype=torch.float16):
                f = model.encode_image(x.to(dev))
            f = f.float() / f.float().norm(dim=-1, keepdim=True)
            cos.append((f @ W).cpu().numpy())
    S = np.full((len(d), 19), np.nan, np.float32)
    S[idx] = np.concatenate(cos)
    (att / "t140").mkdir(exist_ok=True)
    np.savez_compressed(att / "t140" / "zeroshot.npz", pixel_ids=np.array(pids), cos=S, has=has)
    print("zeroshot written", int(has.sum()), flush=True)


def crossfit(att, F, half, seed):
    inp, pd, C, E, d, fo = env(att)
    import lora_arm as LA
    R, A, B, val = halves(fo, F)
    X, other = (A, B) if half == "A" else (B, A)
    sel = X & val
    fit = X & ~val
    out = att / "t140" / "crossfit" / f"seed{seed}" / f"fold{F}" / f"half{half}"
    LA.run("gsv", 10, F, [seed], E, C, str(inp), str(inp / "deps"), out_dir=str(out), masks=(fit, sel, other))
    json.dump(dict(fold=F, half=half, seed=seed, n_fit=int(fit.sum()), n_select=int(sel.sum()), n_predict=int(other.sum()),
                   rule="A = sha256(block) % 2 == 0 among rows with fold != F; select = sha256('val'+block) % 5 == 0 inside the half"),
              open(out / "crossfit_meta.json", "w"), indent=1)


def pseudo(att, d, fo, F, setting, seed):
    """Hard one-hot pseudo-labels for outer fold F's training rows; NaN rows = no label (no image)."""
    row = {p: i for i, p in enumerate(d.pixel_id)}
    P = np.full((len(d), 19), np.nan)
    if setting == "zeroshot":
        z = np.load(att / "t140" / "zeroshot.npz")
        assert (z["pixel_ids"] == d.pixel_id.values).all()
        P[:] = z["cos"]
    else:
        for half in ("A", "B"):
            z = np.load(att / "t140" / "crossfit" / f"seed{seed}" / f"fold{F}" / f"half{half}" / "gsv_lora.npz")
            P[[row[p] for p in z["pid_test"]]] = z["p_test"][0]
    R = fo.fold.values != F
    has = ~np.isnan(P).any(1) & R
    Yp = np.zeros((len(d), 19), np.float32)
    Yp[np.where(has)[0], np.nanargmax(P[has], 1)] = 1
    return Yp, has, P


def s2(att, F, seed, setting):
    import argparse
    import torch
    inp, pd, C, E, d, fo = env(att)
    import t133d_neural as N
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    out = att / "t140" / "runs" / setting / f"fold{F}"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"s2_tcnn_seed{seed}.npz"
    assert not path.exists(), path
    Yp, has, _ = pseudo(att, d, fo, F, setting, seed)
    te = fo.fold.values == F
    iv = ~te & (fo[f"inner_{F}"].values == 0)
    it = ~te & ~iv
    pids = d.pixel_id.tolist()
    X = C.npz_features(f"{E.OUT}/features/f4_semimonth.npz", pids, "series").astype(np.float32)
    mu, sd = X[it].mean((0, 1)), np.clip(X[it].std((0, 1)), 1e-6, None)  # as E.train (inner-train statistics)
    X = ((X - mu) / sd).astype(np.float32)
    coords = C.coord_features(d)
    cm, cs = coords[it].mean(0), np.clip(coords[it].std(0), 1e-6, None)
    Cz = ((coords - cm) / cs).astype(np.float32)
    fit, sel = it & has, iv & has
    out_rows = np.r_[np.where(iv)[0], np.where(te)[0]]
    a = argparse.Namespace(arch="tempcnn", loc=False, no_class_weight=True, split=None)
    t0 = time.time()
    Yo = np.zeros((len(out_rows), 19), int)  # human test labels are never passed to the trainer
    p, info, _ = N.run(a, seed, X[fit], X[out_rows], Cz[fit], Cz[out_rows], Yp[fit], Yo,
                       es=(X[sel], Cz[sel], Yp[sel].astype(int)))  # selection on PSEUDO-labels only
    n_iv = int(iv.sum())
    np.savez_compressed(path, pid_ival=np.array(pids)[iv], pid_test=np.array(pids)[te], p_ival=p[None, :n_iv].astype(np.float32),
                        p_test=p[None, n_iv:].astype(np.float32),
                        meta=json.dumps(dict(fold=F, seed=seed, setting=setting, n_fit=int(fit.sum()), n_select=int(sel.sum()),
                                             best_epoch=info["best_epoch"], selection_ap_pseudo=info["selection_ap"],
                                             seconds=round(time.time() - t0)), default=float))
    print("WROTE", path, info["best_epoch"], round(time.time() - t0), flush=True)


def report(att, view, seeds, out):
    from multiprocessing import Pool
    inp, pd, C, E, d, fo = env(att, view)
    Y = C.Y(d)
    row = {p: i for i, p in enumerate(d.pixel_id)}
    fold_of = fo.fold.values
    res = E.load_block(10, d)
    top5 = list(np.argsort(-Y.sum(0))[:5])
    preds = {"S2 TempCNN, human labels (main arm)": res["s2_tcnn"]["oof"]}
    for setting, nm in (("crossfit", "S2 TempCNN, trained-GSV (cross-fitted) labels"), ("zeroshot", "S2 TempCNN, zero-shot BioCLIP-2 labels")):
        o = np.full((len(d), 19), np.nan)
        for F in range(5):
            zs = [np.load(att / "t140" / "runs" / setting / f"fold{F}" / f"s2_tcnn_seed{s}.npz") for s in seeds]
            o[[row[p] for p in zs[0]["pid_test"]]] = np.mean([z["p_test"][0].astype(np.float64) for z in zs], 0)  # float64 seed mean
        assert not np.isnan(o).any()
        preds[nm] = o
    regions = [("all", np.ones(len(d), bool), 1)] + [(r, d.region.eq(r).values, 5) for r in ("Karnataka", "Rajasthan")]
    rows = []
    for nm, p in preds.items():
        r = dict(row=nm)
        for reg, m, mp in regions:
            r[f"all19_{reg}"] = C.macro_ap(Y[m], p[m], mp)[0]
        r["top5_all"] = C.macro_ap(Y[:, top5], p[:, top5])[0]
        rows.append(r)
    # label quality on the outer training pixels, pooled over the 5 outer folds (each pixel counted in 4 folds)
    core = Y.sum(1) > 0
    q = []
    for setting, nm in (("zeroshot", "label quality: GSV zero-shot (BioCLIP-2)"), ("crossfit", "label quality: GSV LoRA cross-fitted")):
        for s in (seeds if setting == "crossfit" else seeds[:1]):
            ys, ps, acc = [], [], []
            for F in range(5):
                Yp, has, P = pseudo(att, d, fo, F, setting, s)
                m = has
                ys.append(Y[m]); ps.append(P[m])
                acc.append(((Yp[m & core].argmax(1) == Y[m & core].argmax(1)).mean()))
            ys, ps = np.concatenate(ys), np.concatenate(ps)
            q.append(dict(row=nm, seed=s, macro_ap_all19=C.macro_ap(ys, ps)[0], macro_ap_top5=C.macro_ap(ys[:, top5], ps[:, top5])[0],
                          top1_accuracy_core19=float(np.mean(acc)), n_label_rows=len(ys)))
    t, qt = pd.DataFrame(rows), pd.DataFrame(q)
    base = preds["S2 TempCNN, human labels (main arm)"]
    jobs = []
    for nm, p in preds.items():
        if p is base:
            continue
        for reg, m, mp in regions:
            jobs.append(((nm, reg, "all19"), Y[m], p[m], base[m], d.loc_group.values[m], 1000, mp))
        jobs.append(((nm, "all", "top5"), Y[:, top5], p[:, top5], base[:, top5], d.loc_group.values, 1000, 1))
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))) as pool:
        bt = pool.map(E._boot, jobs)
    dt = pd.DataFrame([dict(row=k[0], region=k[1], species=k[2], **v) for k, v in bt])
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(f"{out}.csv", index=False); qt.to_csv(f"{out}_label_quality.csv", index=False); dt.to_csv(f"{out}_paired.csv", index=False)
    print(t.round(4).to_string(index=False)); print(qt.round(4).to_string(index=False)); print(dt.round(4).to_string(index=False))


if __name__ == "__main__":
    att, cmd = Path(sys.argv[1]).resolve(), sys.argv[2]
    if cmd == "zeroshot":
        zeroshot(att)
    elif cmd == "crossfit":
        crossfit(att, int(sys.argv[3]), sys.argv[4], int(sys.argv[5]))
    elif cmd == "s2":
        s2(att, int(sys.argv[3]), int(sys.argv[4]), sys.argv[5])
    else:
        report(att, sys.argv[3], [int(s) for s in sys.argv[4].split(",")], sys.argv[5])

"""B028 MAIN fusion: intermediate fusion, trained end to end per outer fold (declared before running,
"MAIN FUSION = intermediate fusion", implementation declaration, before any run).

Usage (inside the container): midfusion.py ATTEMPT_DIR CONFIG FOLD SEED [--out DIR] [--smoke-steps N]
  CONFIG 1 = S2+S1+PS TempCNN branches; 2 = 1 + location branch; 3 = 2 + AE/Presto/Tessera MLP projectors + GSV and
  SkySat BioCLIP-2+LoRA branches. Each branch -> ReLU(Linear(., 128)); concat -> Linear(., 256), ReLU, Dropout 0.5 ->
  Linear(256, 19); BCE (no class weights); ModDrop p = 0.2 per branch and sample (>= 1 branch kept); inner-validation
  macro AP selects the epoch; the test fold is scored with that epoch's weights only.
Writes OUT/runs/10km/fold{F}/mf{CONFIG}_seed{SEED}.npz in the T133e run format (p_ival/p_test of shape (1, n, 19)).
"""
import argparse, json, os, random, sys, time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

CONFIGS = {1: ["s2", "s1", "ps"], 2: ["s2", "s1", "ps", "loc"],
           3: ["s2", "s1", "ps", "ae", "presto", "tessera", "gsv", "skysat", "loc"]}
SERIES = {"s2": "features/f4_semimonth.npz", "s1": "features_s1/s1_semimonth.npz", "ps": "features_ps/ps_semimonth.npz"}
EMB = {"ae": "alphaearth_pool.npz", "presto": "features_presto/presto_2022_2023.npz",
       "tessera": "tessera_v1.0_2024_pool.npz"}
IMAGES = ["gsv", "skysat"]
WIDTH, P_DROP = 128, 0.2


def setup(att):
    """Same environment as b028_stage.py (attempt data tree, manifests, dependencies)."""
    prov = json.load(open(att / "provenance.json"))
    inp = Path(prov["input_root"])
    os.environ["B029_DATA"] = str(att / "data")
    os.environ["B029_MANIFESTS"] = str(inp / "pool" / "manifests")
    os.environ["B026_RUNS"] = str(inp / "deps" / "b026_runs")
    os.environ["B028_DEPS"] = str(inp / "deps" / "location_prior_dependencies")
    here = Path(__file__).resolve().parent
    for p in (here, here.parent / "b029_s2_reexport_20261023", here.parent / "location_prior_external_20260818"):
        sys.path.insert(0, str(p))
    import t133d_common as C
    import t133e_cv as E
    return prov, inp, C, E


def build(cfg, dims, deps):
    import torch
    import torch.nn as nn

    def tcnn(c, T=48):
        layers = []
        for _ in range(3):
            layers += [nn.Conv1d(c, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.2)]
            c = 64
        return nn.Sequential(*layers, nn.Flatten(), nn.Linear(64 * T, 256), nn.BatchNorm1d(256), nn.ReLU(),
                             nn.Dropout(0.5), nn.Linear(256, WIDTH), nn.ReLU())

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.names = CONFIGS[cfg]
            enc = {}
            for m in self.names:
                if m in SERIES:
                    enc[m] = tcnn(dims[m])
                elif m in EMB:
                    enc[m] = nn.Sequential(nn.Linear(dims[m], 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.2),
                                           nn.Linear(256, WIDTH), nn.ReLU())
                elif m == "loc":
                    enc[m] = nn.Sequential(nn.Linear(4, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(),
                                           nn.Linear(128, WIDTH), nn.ReLU())
                else:  # image projection; the BioCLIP+LoRA backbone lives in self.clip[m]
                    enc[m] = nn.Sequential(nn.Linear(768, WIDTH), nn.ReLU())
            self.enc = nn.ModuleDict(enc)
            self.clip = nn.ModuleDict()
            self.head = nn.Sequential(nn.Linear(len(self.names) * WIDTH, 256), nn.ReLU(), nn.Dropout(0.5),
                                      nn.Linear(256, 19))

        def forward(self, inp, keep):
            """inp: dict modality -> tensor (series (B,48,c), embeddings (B,d), loc (B,4), images (B,3,224,224));
            keep: (B, M) 0/1 branch mask (ModDrop and missing images)."""
            z = []
            for j, m in enumerate(self.names):
                if m in self.clip:
                    with torch.autocast("cuda", dtype=torch.float16):
                        f = self.clip[m].encode_image(inp[m])
                    f = f.float() / f.float().norm(dim=-1, keepdim=True).clamp_min(1e-6)
                    h = self.enc[m](f)
                elif m in SERIES:
                    h = self.enc[m](inp[m].transpose(1, 2))
                else:
                    h = self.enc[m](inp[m])
                z.append(h * keep[:, j:j + 1])
            return self.head(torch.cat(z, 1))

    net = Net()
    lora = []
    if any(m in IMAGES for m in CONFIGS[cfg]):
        sys.path.insert(0, f"{deps}/clip_lora_repo/CLIP-LoRA-Species-Mapping")
        import clip
        from loralib.utils import apply_lora, get_lora_parameters, mark_only_lora_as_trainable
        for m in CONFIGS[cfg]:
            if m in IMAGES:
                model, _ = clip.load(f"{deps}/bioclip_lora_weights/bio_clip_model_weights.pt", device="cuda")
                apply_lora(SimpleNamespace(backbone="ViT-L/14", encoder="vision", position="all", params=["q", "k", "v"],
                                           r=2, alpha=1, dropout_rate=0.25), model)
                model = model.cuda()
                mark_only_lora_as_trainable(model)
                del model.transformer  # text tower unused (encode_image only)
                net.clip[m] = model
                lora += list(get_lora_parameters(model))
    return net, lora


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("att"); ap.add_argument("config", type=int)
    ap.add_argument("fold", help="outer fold 0-4, or 'all'"); ap.add_argument("seed", type=int)
    ap.add_argument("--out", default="")
    ap.add_argument("--smoke-steps", type=int, default=0, help="plumbing/timing only: N steps x 1 epoch")
    ap.add_argument("--k", type=int, nargs="*", default=[], help="few-shot (P2 protocol, fewshot.shots): k values")
    ap.add_argument("--shot", type=int, default=None, help="few-shot shot-selection seed")
    a = ap.parse_args()
    att = Path(a.att).resolve()
    prov, inp, C, E = setup(att)
    folds = range(5) if a.fold == "all" else [int(a.fold)]
    for k in (a.k or [None]):
        for fold in folds:
            run_one(a, att, inp, C, E, fold, k)


def run_one(a, att, inp, C, E, fold, k):
    import pandas as pd
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
    threads = int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))
    torch.set_num_threads(threads)
    cfg, seed, block = a.config, a.seed, 10
    names = CONFIGS[cfg]
    use_img = any(m in IMAGES for m in names)
    dev = torch.device("cuda" if use_img else "cpu")
    root = Path(a.out or att / "midfusion")
    if k is None:
        out = root / "runs" / f"{block}km" / f"fold{fold}"
        path = out / f"mf{cfg}_seed{seed}.npz"
    else:  # few-shot: model seed 42 (P2 rule), outputs next to the P2 layout
        assert seed == 42 and a.shot is not None
        out = root / "fewshot" / f"k{k}" / f"shot{a.shot}" / f"fold{fold}"
        path = out / f"mf{cfg}.npz"
    out.mkdir(parents=True, exist_ok=True)
    if path.exists():
        print("exists, skipping", path, flush=True)
        return
    d = E.pool()
    fo = pd.read_csv(f"{E.OUT}/folds/folds_{block}km.csv").set_index("pixel_id").loc[d.pixel_id]
    Y = C.Y(d).astype(np.float32)
    te = fo.fold.values == fold
    iv = (~te) & (fo[f"inner_{fold}"].values == 0)
    it = (~te) & ~iv
    fit = it
    if k is not None:
        import fewshot as FS
        fit, it2, iv2, te2 = FS.shots(E, C, d, fold, k, a.shot)
        assert (it2 == it).all() and (iv2 == iv).all() and (te2 == te).all() and not (fit & ~it).any()
    pids = d.pixel_id.tolist()
    X, dims = {}, {}
    for m in names:  # standardized on inner train
        if m in SERIES:
            v = C.npz_features(f"{E.OUT}/{SERIES[m]}", pids, "series").astype(np.float32)
            mu, sd = v[it].mean((0, 1)), np.clip(v[it].std((0, 1)), 1e-6, None)
        elif m in EMB:
            v = C.npz_features(f"{E.OUT}/{EMB[m]}", pids, "xgb").astype(np.float32)
            mu, sd = v[it].mean(0), np.clip(v[it].std(0), 1e-6, None)
        elif m == "loc":
            v = C.coord_features(d)
            mu, sd = v[it].mean(0), np.clip(v[it].std(0), 1e-6, None)
        else:
            continue
        X[m] = torch.tensor((v - mu) / sd, dtype=torch.float32)
        dims[m] = v.shape[-1]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    net, lora = build(cfg, dims, str(inp / "deps"))
    net = net.to(dev)
    lora_ids = {id(p) for p in lora}
    other = [p for p in net.parameters() if p.requires_grad and id(p) not in lora_ids]
    groups = [dict(params=other, lr=1e-3, weight_decay=1e-4)]
    if lora:
        groups.append(dict(params=lora, lr=2e-4, weight_decay=1e-2))
    opt = torch.optim.AdamW(groups)
    Yt = torch.tensor(Y)
    has = {}
    if use_img:
        import lora_arm as LA
        from PIL import Image
        from torchvision import transforms
        paths = {m: LA.image_paths(m, pids, str(inp)) for m in IMAGES}
        has = {m: torch.tensor([p is not None for p in paths[m]], dtype=torch.float32) for m in IMAGES}
        tf_train = transforms.Compose([transforms.RandomResizedCrop(224, scale=(0.08, 1.0), interpolation=transforms.InterpolationMode.BICUBIC),
                                       transforms.RandomHorizontalFlip(0.5), transforms.ToTensor(), transforms.Normalize(LA.CLIP_MEAN, LA.CLIP_STD)])
        tf_eval = transforms.Compose([transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC), transforms.CenterCrop(224),
                                      transforms.ToTensor(), transforms.Normalize(LA.CLIP_MEAN, LA.CLIP_STD)])

        class DS(Dataset):
            def __init__(self, idx, tf):
                self.idx, self.tf = idx, tf

            def __len__(self):
                return len(self.idx)

            def __getitem__(self, k):
                i = int(self.idx[k])
                ims = [self.tf(Image.open(paths[m][i]).convert("RGB")) if paths[m][i] else torch.zeros(3, 224, 224)
                       for m in IMAGES]
                return ims[0], ims[1], i

    def batch_inputs(idx, ims=None):
        b = {m: X[m][idx].to(dev, non_blocking=True) for m in X}
        if ims is not None:
            for m, t in zip(IMAGES, ims):
                b[m] = t.to(dev, non_blocking=True)
        return b

    def avail(idx):
        k = torch.ones(len(idx), len(names))
        for j, m in enumerate(names):
            if m in has:
                k[:, j] = has[m][idx]
        return k

    def predict(rows):
        net.eval()
        res = []
        with torch.no_grad():
            if use_img:
                for g1, g2, idx in DataLoader(DS(rows, tf_eval), batch_size=64, num_workers=max(threads - 2, 1)):
                    res.append(torch.sigmoid(net(batch_inputs(idx, (g1, g2)), avail(idx).to(dev))).float().cpu())
            else:
                for idx in torch.tensor(rows).split(2048):
                    res.append(torch.sigmoid(net(batch_inputs(idx), avail(idx).to(dev))).cpu())
        return torch.cat(res).numpy().astype(np.float64)

    tr = np.where(fit)[0]  # training rows (inner train, or the few-shot shot set); standardization stays on inner train
    bs, max_ep, patience = (32, 10, None) if use_img else (128, 100, 15)
    if a.smoke_steps:
        max_ep = 1
    g = torch.Generator().manual_seed(seed)
    gm = torch.Generator().manual_seed(seed + 1)
    if use_img:
        dl = DataLoader(DS(tr, tf_train), batch_size=bs, shuffle=True, generator=g, num_workers=max(threads - 2, 1),
                        worker_init_fn=lambda w: np.random.seed(seed * 100 + w), pin_memory=True)
        steps = len(dl)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max_ep * steps, eta_min=1e-6)
        scaler = torch.cuda.amp.GradScaler()
    t0, best, best_ep, best_p, curve, wait = time.time(), -1.0, 0, None, [], 0
    for ep in range(1, max_ep + 1):
        net.train()
        losses, n = [], 0
        it_batches = dl if use_img else [(None, None, idx) for idx in torch.tensor(tr)[torch.randperm(len(tr), generator=g)].split(bs)]
        for g1, g2, idx in it_batches:
            if len(idx) < 2:
                continue
            keep = (torch.rand(len(idx), len(names), generator=gm) >= P_DROP).float()
            none = keep.sum(1) == 0
            if none.any():
                keep[none, torch.randint(0, len(names), (int(none.sum()),), generator=gm)] = 1.0
            keep = keep * avail(idx)
            opt.zero_grad(set_to_none=True)
            logits = net(batch_inputs(idx, (g1, g2) if use_img else None), keep.to(dev))
            loss = F.binary_cross_entropy_with_logits(logits.float(), Yt[idx].to(dev))
            if use_img:
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            else:
                loss.backward(); opt.step()
            losses.append(float(loss)); n += 1
            if a.smoke_steps and n >= a.smoke_steps:
                break
        p_iv = predict(np.where(iv)[0])
        ap_iv = C.macro_ap(Y[iv].astype(int), p_iv)[0]
        curve.append(dict(epoch=ep, loss=float(np.mean(losses)), ival_macro_ap=ap_iv))
        print(json.dumps(dict(config=cfg, fold=fold, seed=seed, **curve[-1], seconds=round(time.time() - t0),
                              max_mem_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2) if use_img else None)),
              flush=True)
        if ap_iv > best:
            best, best_ep, wait = ap_iv, ep, 0
            best_p = np.r_[p_iv, predict(np.where(te)[0])]  # test scored with this epoch's weights only
        else:
            wait += 1
            if patience and wait >= patience:
                break
    n_iv = int(iv.sum())
    meta = dict(config=cfg, branches=names, fold=fold, seed=seed, block_km=block, k=k, shot_seed=a.shot, n_fit=int(fit.sum()), best_epoch=best_ep,
                selection_ap=best, curve=curve, n_inner_train=int(it.sum()), n_inner_val=n_iv, n_test=int(te.sum()),
                seconds=round(time.time() - t0), p_moddrop=P_DROP, width=WIDTH, smoke_steps=a.smoke_steps,
                gpu=torch.cuda.get_device_name(0) if use_img else None,
                max_mem_gb=torch.cuda.max_memory_allocated() / 2**30 if use_img else None)
    P = np.array(pids)
    np.savez_compressed(path, pid_ival=P[iv], pid_test=P[te], p_ival=best_p[None, :n_iv].astype(np.float32),
                        p_test=best_p[None, n_iv:].astype(np.float32), meta=json.dumps(meta, default=float))
    print("WROTE", path, json.dumps(dict(best_epoch=best_ep, selection_ap=best, seconds=meta["seconds"])), flush=True)


if __name__ == "__main__":
    main()

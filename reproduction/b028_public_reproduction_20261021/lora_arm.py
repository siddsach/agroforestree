"""B028 P1 image arms under T133e: BioCLIP-2 (ViT-L/14) + LoRA on GSV images or SkySat crops (declared before running).

Called from b028_stage.py (`train_lora MODALITY BLOCK FOLD`) inside the container with one GPU; writes
$OUT/runs/{B}km/fold{F}/{gsv_lora|skysat_lora}.npz in the T133e format (pid_ival, pid_test, p_ival/p_test (S, n, 19)).

Recipe (historical CLIP-LoRA settings, multi-label head as every other release arm):
  - backbone: BioCLIP-2 weights (open_clip safetensors rev dd1457e2 converted to CLIP format, SHA256-pinned) loaded with
    the pinned CLIP-LoRA code (commit 38a4922); LoRA on q/k/v of every vision block, rank 2, alpha 1, dropout 0.25;
  - head: frozen BioCLIP text embeddings of the 19 core species (3 historical prompt templates, averaged), logits =
    100 * cosine + per-species learnable bias; BCE on the core19
    one-hot (non-core19 pixels all-negative), no class weights;
  - bias initialisation (B028 T120 fix, 2026-10-27, found in smoke 1 before any full run or test look): bias_j =
    logit(inner-train prevalence_j) - 100 * mean cosine(image, text_j) over the inner-train images under the frozen
    initial model (LoRA B = 0), so the initial mean logit sits at the prevalence. The first declared init (bias =
    logit prevalence alone) left logits near +25 (cosines ~0.25 x 100): every prediction saturated at 1.0 and the
    bias cannot move that far at lr 2e-4 (smoke 1, attempt smoke_20261028a);
  - AdamW lr 2e-4, wd 1e-2 (LoRA + bias), batch 32, cosine schedule over MAX_EPOCHS = 10, fp16 autocast;
    train transforms RandomResizedCrop(224, scale 0.08-1, bicubic) + horizontal flip, eval Resize+CenterCrop 224;
  - checkpoint = epoch with the best inner-validation macro AP (species with a positive); test fold scored once with it;
  - seeds 42/43/44 (torch/numpy/random + loader order); pixels without an image get the inner-train prevalence.
"""
import json, os, random, sys, time
from types import SimpleNamespace

import numpy as np

TEMPLATES = ["a specimen of a {} tree.", "a specimen of a {} tree species.", "a photo of a {} tree."]
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
MAX_EPOCHS = int(os.environ.get("B028_LORA_MAX_EPOCHS", "10"))


def image_paths(modality, pids, input_root):
    import csv
    if modality == "gsv":
        man = {r["pixel_id"]: r["image_filename"] for r in csv.DictReader(open(f"{input_root}/gsv/manifest.csv"))}
        root = f"{input_root}/gsv/images"
        return [f"{root}/{man[p]}" if p in man else None for p in pids]
    root = f"{input_root}/source_coop/skysat_crops"
    return [f"{root}/{p}_0.jpg" if os.path.exists(f"{root}/{p}_0.jpg") else None for p in pids]


def run(modality, block, fold, seeds, E, C, input_root, deps, fit_mask=None, out_dir=None, masks=None, weights=None, arm=None):
    """fit_mask (few-shot, T122): boolean pool mask replacing the inner-train rows; out_dir: where the npz goes.
    masks (T140 cross-fitting): (fit, select, predict) boolean pool masks replacing inner train / inner validation /
    test fold; the npz then holds p_ival = select rows and p_test = predict rows. Default behaviour unchanged."""
    import pandas as pd
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms
    sys.path.insert(0, f"{deps}/clip_lora_repo/CLIP-LoRA-Species-Mapping")
    import clip
    from loralib.utils import apply_lora, get_lora_parameters, mark_only_lora_as_trainable
    dev = torch.device("cuda")
    arm = arm or f"{modality}_lora"  # T144: arm/weights override (e.g. gsv_clip_lora with OpenAI CLIP ViT-L/14)
    d = E.pool()
    fo = pd.read_csv(f"{E.OUT}/folds/folds_{block:g}km.csv").set_index("pixel_id").loc[d.pixel_id]
    Y = C.Y(d).astype(np.float32)
    names = C.labels().target_label.tolist()
    te = fo.fold.values == fold
    iv = (~te) & (fo[f"inner_{fold}"].values == 0)
    it = (~te) & ~iv
    if fit_mask is not None:
        assert not (fit_mask & (te | iv)).any(), "few-shot rows must come from inner train"
        it = fit_mask
    if masks is not None:
        it, iv, te = masks
        assert not ((it & iv) | (it & te) | (iv & te)).any(), "fit / select / predict rows overlap"
    out_dir = out_dir or f"{E.OUT}/{os.environ.get('B028_RUNS_SUBDIR', 'runs')}/{block:g}km/fold{fold}"
    os.makedirs(out_dir, exist_ok=True)
    path = f"{out_dir}/{arm}.npz"
    if os.path.exists(path):
        print("exists, skipping", path, flush=True)
        return
    paths = image_paths(modality, d.pixel_id.tolist(), input_root)
    has = np.array([p is not None for p in paths])
    tf_train = transforms.Compose([transforms.RandomResizedCrop(224, scale=(0.08, 1.0), interpolation=transforms.InterpolationMode.BICUBIC),
                                   transforms.RandomHorizontalFlip(0.5), transforms.ToTensor(), transforms.Normalize(CLIP_MEAN, CLIP_STD)])
    tf_eval = transforms.Compose([transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC), transforms.CenterCrop(224),
                                  transforms.ToTensor(), transforms.Normalize(CLIP_MEAN, CLIP_STD)])

    class DS(Dataset):
        def __init__(self, idx, tf):
            self.idx, self.tf = idx, tf

        def __len__(self):
            return len(self.idx)

        def __getitem__(self, k):
            i = self.idx[k]
            return self.tf(Image.open(paths[i]).convert("RGB")), torch.from_numpy(Y[i]), i

    prior = np.clip(Y[it].mean(0), 1e-4, 1 - 1e-4)
    sel_out = np.r_[np.where(iv)[0], np.where(te)[0]]
    n_iv = int(iv.sum())
    P, infos, t0 = [], [], time.time()
    weights = weights or f"{deps}/bioclip_lora_weights/bio_clip_model_weights.pt"
    for seed in seeds:
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        model, _ = clip.load(weights, device=dev)
        model.eval()
        with torch.no_grad():
            W = []
            for nm in names:
                tok = clip.tokenize([t.format(nm) for t in TEMPLATES]).to(dev)
                f = model.encode_text(tok).float()
                f = f / f.norm(dim=-1, keepdim=True)
                f = f.mean(0)
                W.append(f / f.norm())
            W = torch.stack(W, 1)
        apply_lora(SimpleNamespace(backbone="ViT-L/14", encoder="vision", position="all", params=["q", "k", "v"], r=2,
                                   alpha=1, dropout_rate=0.25), model)
        model = model.to(dev)
        mark_only_lora_as_trainable(model)
        tr_idx = np.where(it & has)[0]
        model.eval()
        with torch.no_grad():  # mean cosine per species over the inner-train images, frozen initial model
            cs, n = torch.zeros(len(names), dtype=torch.float64, device=dev), 0
            for x, _, _ in DataLoader(DS(tr_idx, tf_eval), batch_size=64, num_workers=6):
                with torch.autocast("cuda", dtype=torch.float16):
                    f = model.encode_image(x.to(dev))
                f = f.float() / f.float().norm(dim=-1, keepdim=True)
                cs += (f @ W).double().sum(0)
                n += len(f)
            mean_cos = (cs / max(n, 1)).cpu().numpy()
        bias = torch.nn.Parameter(torch.tensor(np.log(prior / (1 - prior)) - 100.0 * mean_cos, dtype=torch.float32,
                                               device=dev))
        opt = torch.optim.AdamW(list(get_lora_parameters(model)) + [bias], lr=2e-4, weight_decay=1e-2)
        g = torch.Generator().manual_seed(seed)
        dl = DataLoader(DS(tr_idx, tf_train), batch_size=32, shuffle=True, generator=g, num_workers=6, drop_last=False,
                        worker_init_fn=lambda w: np.random.seed(seed * 100 + w))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, MAX_EPOCHS * len(dl), eta_min=1e-6)
        scaler = torch.cuda.amp.GradScaler()

        def predict(idx):
            model.eval()
            p = np.tile(prior, (len(idx), 1)).astype(np.float64)
            ok = np.array([has[i] for i in idx])
            sub = np.asarray(idx)[ok]
            res = []
            with torch.no_grad():
                for x, _, _ in DataLoader(DS(sub, tf_eval), batch_size=64, num_workers=6):
                    with torch.autocast("cuda", dtype=torch.float16):
                        f = model.encode_image(x.to(dev))
                    f = f.float() / f.float().norm(dim=-1, keepdim=True)
                    res.append(torch.sigmoid(100.0 * f @ W + bias).cpu().numpy())
            if len(sub):
                p[ok] = np.concatenate(res)
            return p

        best, best_ep, best_p, curve = -1.0, 0, None, []
        for ep in range(1, MAX_EPOCHS + 1):
            model.train()
            for x, y, _ in dl:
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16):
                    f = model.encode_image(x.to(dev))
                f = f.float() / f.float().norm(dim=-1, keepdim=True)
                loss = F.binary_cross_entropy_with_logits(100.0 * f @ W + bias, y.to(dev))
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
            p_iv = predict(np.where(iv)[0])
            ap = C.macro_ap(Y[iv].astype(int), p_iv)[0]
            curve.append(ap)
            print(json.dumps(dict(arm=arm, fold=fold, seed=seed, epoch=ep, ival_macro_ap=ap, loss=float(loss),
                                  seconds=round(time.time() - t0))), flush=True)
            if ap > best:
                best, best_ep = ap, ep
                best_p = np.r_[p_iv, predict(np.where(te)[0])]  # test scored with this epoch's weights only
        P.append(best_p)
        infos.append(dict(best_epoch=best_ep, selection_ap=best, curve=curve, n_train_images=int(len(tr_idx)),
                          init_mean_cos=[float(c) for c in mean_cos],
                          rows_without_image=int((~has[sel_out]).sum())))
        del model, opt
        torch.cuda.empty_cache()
    pids = np.array(d.pixel_id.tolist())
    meta = dict(block_km=block, fold=fold, arm=arm, seeds=seeds, n_inner_train=int(it.sum()), n_inner_val=n_iv,
                n_test=int(te.sum()), seconds=round(time.time() - t0), info=infos, max_epochs=MAX_EPOCHS,
                gpu=torch.cuda.get_device_name(0))
    np.savez_compressed(path, pid_ival=pids[iv], pid_test=pids[te],
                        p_ival=np.stack([q[:n_iv] for q in P]).astype(np.float32),
                        p_test=np.stack([q[n_iv:] for q in P]).astype(np.float32), meta=json.dumps(meta, default=float))

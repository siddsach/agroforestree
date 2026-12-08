"""B028 T144 (B) street-view backbones on the GSV images (declared before running). Called as
`t144_arms.py ATTEMPT gpu ARM FOLD SEED` with ARM in {gsv,skysat}_{resnet50,vit_b16_lora,clip_lora} (skysat_*: T145).
Outputs ATTEMPT/t144/runs_seed{SEED}/10km/fold{F}/{ARM}.npz in the lora_arm / T133e format.
"""
import json, math, random, sys, time
from pathlib import Path

import numpy as np

W = {"resnet50": "deps/t144_weights/resnet50-0676ba61.pth", "vit_b16_lora": "deps/t144_weights/vit_b_16-c867db91.pth",
     "clip_lora": "deps/t144_weights/ViT-L-14.pt"}  # keyed by backbone; the arm prefix (gsv_ / skysat_, T145) picks the images
IMNET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))


class LoRAMHA:
    """Factory for a q/k/v LoRA wrapper around torchvision's nn.MultiheadAttention (batch_first, frozen base)."""

    @staticmethod
    def wrap(mha, r=2, alpha=1, dropout=0.25):
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        class M(nn.Module):
            def __init__(self):
                super().__init__()
                self.base, self.h, d = mha, mha.num_heads, mha.embed_dim
                self.scale, self.drop = alpha / r, nn.Dropout(dropout)
                self.A = nn.ParameterList([nn.Parameter(torch.empty(r, d)) for _ in range(3)])
                self.B = nn.ParameterList([nn.Parameter(torch.zeros(d, r)) for _ in range(3)])
                for a in self.A:
                    nn.init.kaiming_uniform_(a, a=math.sqrt(5))  # loralib initialisation (B = 0)

            def forward(self, q_in, k_in, v_in, need_weights=False):
                x = q_in
                qkv = F.linear(x, self.base.in_proj_weight, self.base.in_proj_bias).chunk(3, -1)
                q, k, v = [t + self.scale * (self.drop(x) @ A.t() @ B.t()) for t, A, B in zip(qkv, self.A, self.B)]  # own dropout per branch
                b, n, d = q.shape
                sh = lambda t: t.view(b, n, self.h, d // self.h).transpose(1, 2)  # noqa: E731
                o = F.scaled_dot_product_attention(sh(q), sh(k), sh(v)).transpose(1, 2).reshape(b, n, d)
                return self.base.out_proj(o), None
        return M()


def run(att, arm, fold, seed):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import t144_arms as TA
    prov, inp, C, E = TA.setup(att)
    out_dir = att / "t144" / f"runs_seed{seed}" / "10km" / f"fold{fold}"
    out_dir.mkdir(parents=True, exist_ok=True)
    import lora_arm as LA
    modality, bb_key = arm.split("_", 1)
    assert modality in ("gsv", "skysat") and bb_key in W, arm
    if bb_key == "clip_lora":  # exactly the gsv_lora / skysat_lora recipe with the OpenAI CLIP ViT-L/14 weights
        LA.run(modality, 10, fold, [seed], E, C, str(inp), str(inp / "deps"), out_dir=str(out_dir),
               weights=str(inp / W[bb_key]), arm=arm)
        return
    import pandas as pd
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torchvision
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms as T
    path = out_dir / f"{arm}.npz"
    if path.exists():
        print("exists, skipping", path, flush=True)
        return
    dev = torch.device("cuda")
    d = E.pool()
    fo = pd.read_csv(f"{E.OUT}/folds/folds_10km.csv").set_index("pixel_id").loc[d.pixel_id]
    Y = C.Y(d).astype(np.float32)
    te = fo.fold.values == fold
    iv = (~te) & (fo[f"inner_{fold}"].values == 0)
    it = (~te) & ~iv
    paths = LA.image_paths(modality, d.pixel_id.tolist(), str(inp))
    has = np.array([p is not None for p in paths])
    prior = np.clip(Y[it].mean(0), 1e-4, 1 - 1e-4)
    if bb_key == "resnet50":  # streetview_features_training/train.py recipe
        tf_train = T.Compose([T.Resize((256, 256)), T.RandomCrop((224, 224)), T.RandomHorizontalFlip(0.5),
                              T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2), T.ToTensor(), T.Normalize(*IMNET)])
        tf_eval = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize(*IMNET)])
        bs, max_ep, patience, workers = 32, 20, 5, 3
    else:  # gsv_lora transforms, ImageNet normalisation
        tf_train = T.Compose([T.RandomResizedCrop(224, scale=(0.08, 1.0), interpolation=T.InterpolationMode.BICUBIC),
                              T.RandomHorizontalFlip(0.5), T.ToTensor(), T.Normalize(*IMNET)])
        tf_eval = T.Compose([T.Resize(224, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224), T.ToTensor(), T.Normalize(*IMNET)])
        bs, max_ep, patience, workers = 32, LA.MAX_EPOCHS, None, 3

    class DS(Dataset):
        def __init__(self, idx, tf):
            self.idx, self.tf = idx, tf

        def __len__(self):
            return len(self.idx)

        def __getitem__(self, k):
            i = self.idx[k]
            return self.tf(Image.open(paths[i]).convert("RGB")), torch.from_numpy(Y[i])

    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    state = torch.load(inp / W[bb_key], map_location="cpu")
    if bb_key == "resnet50":
        bb = torchvision.models.resnet50(weights=None); bb.load_state_dict(state)
        model = nn.Sequential(*list(bb.children())[:-2], nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(), nn.Dropout(0.5), nn.Linear(2048, 19))
        nn.init.normal_(model[-1].weight, 0, 0.01); nn.init.constant_(model[-1].bias, 0)
        params = list(model.parameters())
        opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", patience=3, factor=0.5)
        amp = False
    else:
        model = torchvision.models.vit_b_16(weights=None); model.load_state_dict(state)
        for p_ in model.parameters():
            p_.requires_grad = False
        for blk in model.encoder.layers:
            blk.self_attention = LoRAMHA.wrap(blk.self_attention)
        model.heads = nn.Linear(768, 19)
        nn.init.zeros_(model.heads.weight)
        with torch.no_grad():
            model.heads.bias.copy_(torch.tensor(np.log(prior / (1 - prior)), dtype=torch.float32))
        params = [p_ for p_ in model.parameters() if p_.requires_grad]
        opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=1e-2)
        amp = True
    model = model.to(dev)
    tr_idx = np.where(it & has)[0]
    g = torch.Generator().manual_seed(seed)
    dl = DataLoader(DS(tr_idx, tf_train), batch_size=bs, shuffle=True, generator=g, num_workers=workers,
                    worker_init_fn=lambda w: np.random.seed(seed * 100 + w))
    if bb_key != "resnet50":
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max_ep * len(dl), eta_min=1e-6)
    scaler = torch.cuda.amp.GradScaler(enabled=amp)

    def predict(idx):
        model.eval()
        p = np.tile(prior, (len(idx), 1)).astype(np.float64)
        ok = np.array([has[i] for i in idx]); sub = np.asarray(idx)[ok]
        res = []
        with torch.no_grad():
            for x, _ in DataLoader(DS(sub, tf_eval), batch_size=64, num_workers=workers):
                with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                    res.append(torch.sigmoid(model(x.to(dev)).float()).cpu().numpy())
        if len(sub):
            p[ok] = np.concatenate(res)
        return p
    t0, best, best_ep, best_p, curve, wait = time.time(), -1.0, 0, None, [], 0
    for ep in range(1, max_ep + 1):
        model.train()
        losses = []
        for x, y in dl:
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                logits = model(x.to(dev))
            loss = F.binary_cross_entropy_with_logits(logits.float(), y.to(dev))
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            if bb_key != "resnet50":
                sched.step()
            losses.append(float(loss))
        p_iv = predict(np.where(iv)[0])
        ap = C.macro_ap(Y[iv].astype(int), p_iv)[0]
        if bb_key == "resnet50":
            sched.step(ap)
        curve.append(dict(epoch=ep, loss=float(np.mean(losses)), ival_macro_ap=ap))
        print(json.dumps(dict(arm=arm, fold=fold, seed=seed, **curve[-1], seconds=round(time.time() - t0))), flush=True)
        if ap > best:
            best, best_ep, wait = ap, ep, 0
            best_p = np.r_[p_iv, predict(np.where(te)[0])]  # test scored with this epoch's weights only
        else:
            wait += 1
            if patience and wait >= patience:
                break
    pids = np.array(d.pixel_id.tolist())
    n_iv = int(iv.sum())
    meta = dict(block_km=10, fold=fold, arm=arm, seeds=[seed], n_inner_train=int(it.sum()), n_inner_val=n_iv, n_test=int(te.sum()),
                seconds=round(time.time() - t0), info=[dict(best_epoch=best_ep, selection_ap=best, curve=curve,
                n_train_images=int(len(tr_idx)), rows_without_image=int((~has[np.r_[np.where(iv)[0], np.where(te)[0]]]).sum()))],
                weights=W[bb_key], modality=modality, gpu=torch.cuda.get_device_name(0), max_epochs=max_ep)
    np.savez_compressed(path, pid_ival=pids[iv], pid_test=pids[te], p_ival=best_p[None, :n_iv].astype(np.float32),
                        p_test=best_p[None, n_iv:].astype(np.float32), meta=json.dumps(meta, default=float))
    print("WROTE", path, best_ep, round(best, 4), flush=True)


def main(att, argv):
    assert argv[0] == "gpu"
    run(att, argv[1], int(argv[2]), int(argv[3]))

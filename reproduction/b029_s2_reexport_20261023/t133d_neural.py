"""B029 T133d D4: one shared multi-label model for the 19 core19 species (instead of 19 one-vs-rest models).

Usage: t133d_neural.py OUT_DIR --arch {tempcnn,mlp,loc,gated} [--loc] [--no-class-weight] [--features NPZ]
                       [--loc-features NPZ] [--seeds 42 43 44]

tempcnn  Pelletier-style TempCNN on the semi-monthly series (N, 48, 12 = 10 bands + NDVI + observed mask):
         3 x [Conv1d k5, 64 ch, BatchNorm, ReLU, Dropout 0.2] -> flatten -> FC 256 (BN, ReLU, Dropout 0.5) -> 19
mlp      flattened series -> 512 -> 256 (BN, ReLU, Dropout 0.5) -> 19
loc      coordinates only (lat, lon, lat+lon, lat-lon) -> 128 -> 128 -> 19 (matched location-only model)
tempcnn2 two-branch TempCNN (B029 T133s2 addendum, S2 + PlanetScope): the input channels are split at `split`; each
         part gets its own TempCNN encoder (as tempcnn, -> 256); the two 256-d codes are concatenated -> 19
gated    D8(vi): TempCNN branch -> 19 S2 logits, location branch (128 -> 128) -> 19 location logits, and a learned
         per-species gate g = sigmoid(Linear([z_s2, z_loc])): logit = g * l_s2 + (1 - g) * l_loc.
--loc    adds the same coordinates through a 4 -> 64 -> 64 branch concatenated before the head (early fusion).
--loc-features NPZ  use NPZ[xgb] (a frozen location embedding, D8(v)) instead of the 4 coordinates in every
         location branch (standardized on train).
Inputs standardized per channel on train. Loss: BCE over 19 sigmoid outputs (non-core19 rows are all-negative);
class weighting = pos_weight n_neg/n_pos per species (train) unless --no-class-weight. AdamW lr 1e-3, wd 1e-4,
batch 128, <= 100 epochs, early stopping on validation macro AP (patience 15) - the epoch is selected on the same
validation rows that are scored, identically for every arm. --es-inner: early stopping on a 15% 1 km-block split of
TRAIN instead (validation never used for selection; robustness check). Validation only; test rows never loaded.
"""
import argparse, json, os, sys, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import t133d_common as C

F4 = f"{C.DATA}/t133/stage1_t129e/features/f4_semimonth.npz"


class Net(nn.Module):
    def __init__(self, arch, T, Cin, use_loc, K=19, loc_dim=4, split=None):
        super().__init__()
        self.arch, self.use_loc, self.split = arch, use_loc, split
        if arch == "tempcnn2":
            def enc(c):
                layers = []
                for _ in range(3):
                    layers += [nn.Conv1d(c, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.2)]
                    c = 64
                return nn.Sequential(*layers, nn.Flatten(), nn.Linear(64 * T, 256), nn.BatchNorm1d(256), nn.ReLU(),
                                     nn.Dropout(0.5))
            self.enc_a, self.enc_b = enc(split), enc(Cin - split)
            if use_loc:
                raise ValueError("tempcnn2 has no location branch")
            self.head = nn.Linear(512, K)
            return
        if arch == "gated":
            layers, c = [], Cin
            for _ in range(3):
                layers += [nn.Conv1d(c, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.2)]
                c = 64
            self.enc = nn.Sequential(*layers, nn.Flatten(), nn.Linear(64 * T, 256), nn.BatchNorm1d(256), nn.ReLU(),
                                     nn.Dropout(0.5))
            self.loc = nn.Sequential(nn.Linear(loc_dim, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU())
            self.head_s2, self.head_loc = nn.Linear(256, K), nn.Linear(128, K)
            self.gate = nn.Linear(256 + 128, K)
            return
        if arch == "tempcnn":
            layers, c = [], Cin
            for _ in range(3):
                layers += [nn.Conv1d(c, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.2)]
                c = 64
            self.enc = nn.Sequential(*layers, nn.Flatten(), nn.Linear(64 * T, 256), nn.BatchNorm1d(256), nn.ReLU(),
                                     nn.Dropout(0.5))
            d = 256
        elif arch == "mlp":
            self.enc = nn.Sequential(nn.Flatten(), nn.Linear(T * Cin, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.5),
                                     nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.5))
            d = 256
        else:
            self.enc, d = None, 0
        if use_loc or arch == "loc":
            h = 128 if arch == "loc" else 64
            self.loc = nn.Sequential(nn.Linear(loc_dim, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU())
            d += h
        self.head = nn.Linear(d, K)

    def forward(self, x, c):
        if self.arch == "tempcnn2":
            x = x.transpose(1, 2)
            return self.head(torch.cat([self.enc_a(x[:, :self.split]), self.enc_b(x[:, self.split:])], 1))
        if self.arch == "gated":
            zs, zl = self.enc(x.transpose(1, 2)), self.loc(c)
            g = torch.sigmoid(self.gate(torch.cat([zs, zl], 1)))
            return g * self.head_s2(zs) + (1 - g) * self.head_loc(zl)
        z = []
        if self.enc is not None:
            z.append(self.enc(x.transpose(1, 2) if self.arch == "tempcnn" else x))
        if self.use_loc or self.arch == "loc":
            z.append(self.loc(c))
        return self.head(torch.cat(z, 1))


def run(a, seed, Xtr, Xva, Ctr, Cva, Ytr, Yva, es=None):
    """es = (Xes, Ces, Yes): select the epoch on this set instead of validation; validation is only scored."""
    torch.manual_seed(seed); np.random.seed(seed)
    net = Net(a.arch, Xtr.shape[1], Xtr.shape[2], a.loc, loc_dim=Ctr.shape[1], split=getattr(a, "split", None))
    pw = torch.tensor((len(Ytr) - Ytr.sum(0)) / np.maximum(Ytr.sum(0), 1), dtype=torch.float32)
    crit = nn.BCEWithLogitsLoss(pos_weight=None if a.no_class_weight else pw)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    xt, ct, yt = map(lambda v: torch.tensor(v, dtype=torch.float32), (Xtr, Ctr, Ytr))
    xv, cv = torch.tensor(Xva, dtype=torch.float32), torch.tensor(Cva, dtype=torch.float32)
    g = torch.Generator().manual_seed(seed)
    best, best_p, best_ep, wait, hist = -1, None, 0, 0, []
    for ep in range(100):
        net.train()
        for idx in torch.randperm(len(xt), generator=g).split(128):
            if len(idx) < 2:
                continue
            opt.zero_grad()
            crit(net(xt[idx], ct[idx]), yt[idx]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            p = torch.sigmoid(net(xv, cv)).numpy().astype(np.float64)
            if es is not None:
                pe = torch.sigmoid(net(torch.tensor(es[0]), torch.tensor(es[1]))).numpy().astype(np.float64)
        ap, _ = C.macro_ap(Yva, p) if es is None else C.macro_ap(es[2], pe)
        hist.append(dict(epoch=ep + 1, val_macro_ap=C.macro_ap(Yva, p)[0], selection_ap=ap))
        if ap > best:
            best, best_p, best_ep, wait = ap, p, ep + 1, 0
        else:
            wait += 1
            if wait >= 15:
                break
    return best_p, dict(seed=seed, best_epoch=best_ep, selection_ap=best, val_macro_ap=C.macro_ap(Yva, best_p)[0],
                        epochs_run=len(hist)), hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--arch", choices=["tempcnn", "mlp", "loc", "gated"], required=True)
    ap.add_argument("--loc-features", default="")
    ap.add_argument("--es-inner", action="store_true")
    ap.add_argument("--loc", action="store_true"); ap.add_argument("--no-class-weight", action="store_true")
    ap.add_argument("--features", default=F4); ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    tr, va = C.split("train"), C.split("val")
    lab = C.labels()
    Ytr, Yva = C.Y(tr, lab).astype(np.float32), C.Y(va, lab)
    if a.loc_features:
        Ctr = C.npz_features(a.loc_features, tr.pixel_id.tolist(), "xgb").astype(np.float32)
        Cva = C.npz_features(a.loc_features, va.pixel_id.tolist(), "xgb").astype(np.float32)
    else:
        Ctr, Cva = C.coord_features(tr), C.coord_features(va)
    cm, cs = Ctr.mean(0), np.clip(Ctr.std(0), 1e-6, None)
    Ctr, Cva = (Ctr - cm) / cs, (Cva - cm) / cs
    if a.arch == "loc":
        Xtr, Xva = np.zeros((len(tr), 1, 1), np.float32), np.zeros((len(va), 1, 1), np.float32)
    else:
        Xtr = C.npz_features(a.features, tr.pixel_id.tolist(), "series").astype(np.float32)
        Xva = C.npz_features(a.features, va.pixel_id.tolist(), "series").astype(np.float32)
        m, s = Xtr.mean((0, 1)), np.clip(Xtr.std((0, 1)), 1e-6, None)
        Xtr, Xva = (Xtr - m) / s, (Xva - m) / s
    es = None
    if a.es_inner:
        fi, ei = C.inner_es_split(tr)
        es = (Xtr[ei], Ctr[ei], Ytr[ei].astype(int))
        Xtr, Ctr, Ytr = Xtr[fi], Ctr[fi], Ytr[fi]
    runs = []
    for seed in a.seeds:
        t0 = time.time()
        p, info, hist = run(a, seed, Xtr, Xva, Ctr, Cva, Ytr, Yva, es)
        info["seconds"] = round(time.time() - t0, 1)
        info["per_species_ap"] = C.per_species_ap(Yva, p).round(6).tolist()
        pd.DataFrame(p, columns=[f"p_{s}" for s in lab.dataset_species_id]).assign(pixel_id=va.pixel_id.values) \
            .to_csv(f"{a.out}/val_predictions_seed{seed}.csv.gz", index=False)
        pd.DataFrame(hist).to_csv(f"{a.out}/history_seed{seed}.csv", index=False)
        runs.append(info)
        print(json.dumps({k: v for k, v in info.items() if k != "per_species_ap"}), flush=True)
    json.dump(dict(vars(a), runs=runs, mean_val_macro_ap=float(np.mean([r["val_macro_ap"] for r in runs]))),
              open(f"{a.out}/run.json", "w"), indent=1)


if __name__ == "__main__":
    main()

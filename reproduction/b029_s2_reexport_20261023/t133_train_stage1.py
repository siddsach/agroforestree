"""B029 T133 Stage 1 screen: one binary model per core19 species, train on train, score validation only.

Usage: t133_train_stage1.py FEATURE_NPZ SPLIT_MANIFEST_DIR OUT_DIR --model {xgb,mlp} [--seed 42] [--species-limit N]

Test rows are never loaded (Stage 1 is validation-only). Hyperparameters are the historical full-shot defaults:
XGBoost = pixel_timeseries_training/train_xgboost_one_species.py defaults (500 trees, depth 6, lr 0.05, subsample
0.8, colsample 0.8, scale_pos_weight n_neg/n_pos, early stopping 30 rounds on validation aucpr).
MLP = slurm/scripts/run_final_model.sh mlp_s2 settings of pixel_timeseries_training/train_one_species.py
(flattened input standardized on train, hidden 512-256-128 with BatchNorm/ReLU/dropout 0.5, AdamW lr 1e-4 wd 1e-4,
batch 32 without a singleton last batch, BCE with pos_weight (1-p)/p when p < 0.4, ReduceLROnPlateau(max, 5, 0.5)
on validation F1 at the F1-tuned threshold, 50 epochs, early stop 15). Primary checkpoint: best validation F1
(historical rule). The epoch with the best validation AP is also recorded, labelled secondary.
"""
import argparse, json, os, time
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

THRESHOLDS = np.round(np.arange(0.01, 1.0, 0.01), 2)


def tune_f1(y, p):
    best_t, best = 0.5, -1.0
    for t in THRESHOLDS:  # same rule as train_one_species.tune_threshold_for_f1
        s = f1_score(y, (p >= t).astype(int), zero_division=0)
        if s > best or (s == best and abs(t - 0.5) < abs(best_t - 0.5)):
            best, best_t = float(s), float(t)
    return best_t, best


def fit_xgb(Xtr, ytr, Xva, yva, seed, threads):
    import xgboost as xgb
    n_pos, n_neg = int(ytr.sum()), int(len(ytr) - ytr.sum())
    m = xgb.XGBClassifier(n_estimators=500, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                          min_child_weight=1.0, reg_lambda=1.0, reg_alpha=0.0, gamma=0.0, random_state=seed,
                          eval_metric="aucpr", early_stopping_rounds=30,
                          scale_pos_weight=n_neg / n_pos if n_pos else 1.0, n_jobs=threads)
    m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    return m.predict_proba(Xva)[:, 1], dict(best_iteration=int(m.best_iteration)), None


def fit_mlp(Xtr, ytr, Xva, yva, seed, threads, Xte=None):
    """Xte (T133e blocked CV): also score these rows at the selected epochs; returned in info as p_test_f1sel /
    p_test_apsel. Selection still uses (Xva, yva) only."""
    import torch
    import torch.nn as nn
    torch.manual_seed(seed); np.random.seed(seed); torch.set_num_threads(threads)
    mean, std = Xtr.mean(0), np.clip(Xtr.std(0, ddof=1), 1e-6, None)  # compute_input_stats: torch std (unbiased)
    Xtr_s = torch.tensor((Xtr - mean) / std, dtype=torch.float32)
    Xva_s = torch.tensor((Xva - mean) / std, dtype=torch.float32)
    Xte_s = None if Xte is None else torch.tensor((Xte - mean) / std, dtype=torch.float32)
    ytr_t = torch.tensor(ytr, dtype=torch.float32).unsqueeze(1)
    layers, prev = [], Xtr.shape[1]
    for h in [512, 256, 128]:
        layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(0.5)]
        prev = h
    layers.append(nn.Linear(prev, 1))
    model = nn.Sequential(*layers)
    for mod in model.modules():
        if isinstance(mod, nn.Linear):
            nn.init.xavier_uniform_(mod.weight); nn.init.constant_(mod.bias, 0)
    pos = ytr.mean()
    pw = torch.tensor([(1 - pos) / pos]) if 0 < pos < 0.4 else None
    crit = nn.BCEWithLogitsLoss(pos_weight=pw)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", patience=5, factor=0.5)
    n, bs = len(Xtr_s), 32
    while n % bs == 1:  # batch_size_avoiding_singleton
        bs += 1
    g = torch.Generator().manual_seed(seed)
    best_f1, best_ap, wait, hist = -1.0, -1.0, 0, []
    p_f1 = p_ap = None
    for ep in range(50):
        model.train()
        for idx in torch.randperm(n, generator=g).split(bs):
            opt.zero_grad()
            loss = crit(model(Xtr_s[idx]), ytr_t[idx])
            loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            p = torch.sigmoid(model(Xva_s)).squeeze(1).numpy().astype(np.float64)
            pt = None if Xte_s is None else torch.sigmoid(model(Xte_s)).squeeze(1).numpy().astype(np.float64)
        t, _ = tune_f1(yva, p)
        f1 = f1_score(yva, (p >= t).astype(int), zero_division=0)
        ap = average_precision_score(yva, p)
        hist.append(dict(epoch=ep + 1, val_f1=float(f1), val_ap=float(ap), lr=opt.param_groups[0]["lr"]))
        sched.step(f1)
        if f1 > best_f1:
            best_f1, p_f1, wait, ep_f1, pt_f1 = f1, p.copy(), 0, ep + 1, pt
        else:
            wait += 1
        if ap > best_ap:
            best_ap, p_ap, ep_ap, pt_ap = ap, p.copy(), ep + 1, pt
        if wait >= 15:
            break
    info = dict(epochs_run=len(hist), primary_epoch_val_f1=ep_f1, secondary_epoch_val_ap=ep_ap, history=hist)
    if Xte is not None:
        info.update(p_test_f1sel=pt_f1, p_test_apsel=pt_ap)
    return p_f1, info, p_ap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("features"); ap.add_argument("manifests"); ap.add_argument("out")
    ap.add_argument("--model", choices=["xgb", "mlp"], required=True)
    ap.add_argument("--seed", type=int, default=42); ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--species-limit", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    threads = int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))
    z = np.load(a.features, allow_pickle=True)
    pid = [str(p) for p in z["pixel_ids"]]
    X = (z["xgb"] if a.model == "xgb" else z["series"].reshape(len(pid), -1)).astype(np.float32)
    row = {p: i for i, p in enumerate(pid)}
    labels = pd.read_csv(f"{a.manifests}/label_mapping.csv")  # core19, class order of B026/B027
    sp = {s: pd.read_csv(f"{a.manifests}/target_seed{a.split_seed}_{s}.csv") for s in ["train", "val"]}  # no test
    for s, d in sp.items():
        assert d.pixel_id.is_unique and d.pixel_id.isin(row).all(), s
    Xtr, Xva = X[[row[p] for p in sp["train"].pixel_id]], X[[row[p] for p in sp["val"].pixel_id]]
    species = labels.dataset_species_id.tolist()[: a.species_limit or None]
    rows, preds = [], {"pixel_id": sp["val"].pixel_id.values}
    for k, sid in enumerate(species):
        t0 = time.time()
        ytr = (sp["train"].observed_species_id.values == sid).astype(int)
        yva = (sp["val"].observed_species_id.values == sid).astype(int)
        fit = fit_xgb if a.model == "xgb" else fit_mlp
        p, info, p2 = fit(Xtr, ytr, Xva, yva, a.seed, threads)
        r = dict(species_id=sid, species=labels.target_label.iloc[k], model=a.model,
                 features=os.path.basename(a.features).replace(".npz", ""), n_train=len(ytr), pos_train=int(ytr.sum()),
                 n_val=len(yva), pos_val=int(yva.sum()), val_ap=float(average_precision_score(yva, p)),
                 val_auroc=float(roc_auc_score(yva, p)), val_prevalence=float(yva.mean()),
                 seconds=round(time.time() - t0, 1))
        if p2 is not None:
            r["val_ap_secondary_ap_selected"] = float(average_precision_score(yva, p2))
        r.update({k2: v for k2, v in info.items() if k2 != "history"})
        if "history" in info:
            pd.DataFrame(info["history"]).to_csv(f"{a.out}/history_species{sid}.csv", index=False)
        rows.append(r); preds[f"p_{sid}"] = p
        print(json.dumps(r), flush=True)
    pd.DataFrame(rows).to_csv(f"{a.out}/val_metrics.csv", index=False)
    pd.DataFrame(preds).to_csv(f"{a.out}/val_predictions.csv.gz", index=False)
    print(f"macro val AP {np.mean([r['val_ap'] for r in rows]):.4f} over {len(rows)} species", flush=True)


if __name__ == "__main__":
    main()

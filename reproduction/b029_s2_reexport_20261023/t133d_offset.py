"""B029 T133d D8(iv): residual/offset model - S2 XGBoost trained with the location logit as a fixed offset
(base_margin), so the trees only learn what location cannot explain. Validation only.

Usage: t133d_offset.py OUT_DIR [--features NPZ] [--folds 5] [--block-deg 0.1]

Location offset = coordinates-only XGBoost (same inputs as loc__xgb: lat, lon, lat+lon, lat-lon; 500 trees, depth 6,
lr 0.05, subsample/colsample 0.8, NO class weighting so the margin is a log-odds), fitted out-of-fold on train with
group folds over spatial blocks (block-deg x block-deg cells), each fold early-stopped (30 rounds, aucpr) on its own
held-out train fold. Train offset = out-of-fold margin; validation offset = mean margin of the fold models (no
validation rows used to build the offset). S2 model: XGBoost on the image features with base_margin = offset, same
hyperparameters as Stage 1 but no scale_pos_weight, early-stopped on validation aucpr like every other XGBoost arm.
Outputs (t133d/arms layout): <out>/offset_loc/val_predictions.csv.gz (the offset alone = matched location-only model)
and <out>/offset_s2/val_predictions.csv.gz (offset + S2 trees), each sigmoid(margin).
"""
import argparse, json, os, sys
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import t133d_common as C

HP = dict(n_estimators=500, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, min_child_weight=1.0,
          reg_lambda=1.0, eval_metric="aucpr", early_stopping_rounds=30)


def sig(m):
    return 1 / (1 + np.exp(-m))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--features", default=f"{C.DATA}/t133/stage1_t129e/features/f4_semimonth.npz")
    ap.add_argument("--folds", type=int, default=5); ap.add_argument("--block-deg", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42); ap.add_argument("--suffix", default="", help="e.g. dt -> offset_s2dt__xgb")
    a = ap.parse_args()
    threads = int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))
    tr, va = C.split("train"), C.split("val")
    lab = C.labels()
    Ytr, Yva = C.Y(tr, lab), C.Y(va, lab)
    Ctr, Cva = C.coord_features(tr), C.coord_features(va)
    Xtr = C.npz_features(a.features, tr.pixel_id.tolist()).reshape(len(tr), -1)
    Xva = C.npz_features(a.features, va.pixel_id.tolist()).reshape(len(va), -1)
    blocks = (np.floor(tr.latitude / a.block_deg).astype(int).astype(str) + "_" +
              np.floor(tr.longitude / a.block_deg).astype(int).astype(str)).values
    folds = list(GroupKFold(a.folds).split(Ctr, groups=blocks))
    off_tr, off_va = np.zeros(Ytr.shape), np.zeros(Yva.shape)
    p_s2 = np.zeros(Yva.shape)
    info = []
    for k, sid in enumerate(lab.dataset_species_id):
        y = Ytr[:, k]
        vm = []
        for f, (i_fit, i_hold) in enumerate(folds):
            m = xgb.XGBClassifier(**HP, random_state=a.seed, n_jobs=threads)
            m.fit(Ctr[i_fit], y[i_fit], eval_set=[(Ctr[i_hold], y[i_hold])], verbose=False)
            off_tr[i_hold, k] = m.predict(Ctr[i_hold], output_margin=True)
            vm.append(m.predict(Cva, output_margin=True))
        off_va[:, k] = np.mean(vm, 0)
        m = xgb.XGBClassifier(**HP, random_state=a.seed, n_jobs=threads)
        m.fit(Xtr, y, base_margin=off_tr[:, k], eval_set=[(Xva, Yva[:, k])], base_margin_eval_set=[off_va[:, k]],
              verbose=False)
        p_s2[:, k] = sig(m.predict(Xva, base_margin=off_va[:, k], output_margin=True))
        r = dict(species_id=int(sid), best_iteration=int(m.best_iteration),
                 ap_offset=C.fast_ap(Yva[:, k], off_va[:, k]), ap_offset_s2=C.fast_ap(Yva[:, k], p_s2[:, k]))
        info.append(r)
        print(json.dumps(r), flush=True)
    cols = [f"p_{s}" for s in lab.dataset_species_id]
    nl, ns = f"offset_loc{a.suffix}__xgb", f"offset_s2{a.suffix}__xgb"
    for name, p in [(nl, sig(off_va)), (ns, p_s2)]:
        os.makedirs(f"{a.out}/{name}", exist_ok=True)
        pd.DataFrame(p, columns=cols).assign(pixel_id=va.pixel_id.values).to_csv(f"{a.out}/{name}/val_predictions.csv.gz", index=False)
    pd.DataFrame(info).to_csv(f"{a.out}/{ns}/val_metrics.csv", index=False)
    json.dump(dict(vars(a), n_blocks=int(len(set(blocks))), macro_ap_offset=C.macro_ap(Yva, off_va)[0],
                   macro_ap_offset_s2=C.macro_ap(Yva, p_s2)[0]), open(f"{a.out}/{ns}/run.json", "w"), indent=1)


if __name__ == "__main__":
    main()

"""T133d: one-vs-rest core19 arms on seed-42 spatial1km train -> validation predictions (test never loaded).

Usage: train_diagnostic_arms.py OUT_DIR --model {xgb,mlp} --arm {loc,img,img_loc} [--features NPZ --key KEY] [--extra-features NPZ]

loc      coordinates only (lat, lon, lat+lon, lat-lon)          -> the matched "location-only" model
img      the image features only (NPZ[KEY], flattened)
img_loc  image features + the same coordinates (early fusion)
Models and hyperparameters are exactly the T133 Stage 1 ones (screen_featurizations.fit_xgb / fit_mlp: historical
full-shot defaults; XGBoost early-stops on validation aucpr, MLP primary checkpoint = best validation F1, secondary =
best validation AP). Writes val_predictions.csv.gz (primary), val_predictions_apsel.csv.gz (MLP secondary),
val_metrics.csv, run.json.
"""
import argparse, hashlib, json, os, sys, time
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features_common as C
from screen_featurizations import fit_mlp, fit_xgb


def fit_xgb_inner(Xfit, yfit, Xes, yes, Xva, seed, threads):
    """As screen_featurizations.fit_xgb (same hyperparameters, scale_pos_weight from the fit rows) but early-stopped on
    the inner train split; validation is only predicted."""
    import xgboost as xgb
    n_pos, n_neg = int(yfit.sum()), int(len(yfit) - yfit.sum())
    m = xgb.XGBClassifier(n_estimators=500 if yes.sum() else 100, max_depth=6, learning_rate=0.05, subsample=0.8,
                          colsample_bytree=0.8, min_child_weight=1.0, reg_lambda=1.0, reg_alpha=0.0, gamma=0.0,
                          random_state=seed, eval_metric="aucpr", early_stopping_rounds=30 if yes.sum() else None,
                          scale_pos_weight=n_neg / n_pos if n_pos else 1.0, n_jobs=threads)
    if yes.sum():
        m.fit(Xfit, yfit, eval_set=[(Xes, yes)], verbose=False)
    else:  # no positive in the inner split: fixed 100 trees
        m.fit(Xfit, yfit, verbose=False)
    return m.predict_proba(Xva)[:, 1], dict(best_iteration=int(getattr(m, "best_iteration", 99) or 99)), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--model", choices=["xgb", "mlp"], required=True)
    ap.add_argument("--arm", choices=["loc", "img", "img_loc"], required=True)
    ap.add_argument("--features", default=""); ap.add_argument("--key", default="")
    ap.add_argument("--extra-features", default="", help="D8(v): append NPZ[xgb] (e.g. a location embedding)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--es-inner", action="store_true", help="XGBoost only: early stopping on a 15%% 1 km-block train split")
    a = ap.parse_args()
    assert not (a.es_inner and a.model != "xgb"), "--es-inner is implemented for XGBoost arms (neural: neural.py)"
    os.makedirs(a.out, exist_ok=True)
    threads = int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))
    tr, va = C.split("train"), C.split("val")
    lab = C.labels()
    parts_tr, parts_va = [], []
    if a.arm in ("img", "img_loc"):
        key = a.key or ("xgb" if a.model == "xgb" else "series")
        ftr = C.npz_features(a.features, tr.pixel_id.tolist(), key)
        fva = C.npz_features(a.features, va.pixel_id.tolist(), key)
        parts_tr.append(ftr.reshape(len(tr), -1)); parts_va.append(fva.reshape(len(va), -1))
    if a.extra_features:
        parts_tr.append(C.npz_features(a.extra_features, tr.pixel_id.tolist(), "xgb").reshape(len(tr), -1))
        parts_va.append(C.npz_features(a.extra_features, va.pixel_id.tolist(), "xgb").reshape(len(va), -1))
    if a.arm in ("loc", "img_loc"):
        parts_tr.append(C.coord_features(tr)); parts_va.append(C.coord_features(va))
    Xtr = np.concatenate(parts_tr, 1).astype(np.float32)
    Xva = np.concatenate(parts_va, 1).astype(np.float32)
    if a.model == "mlp":  # MLP cannot take NaN; train-mean imputation (XGBoost handles NaN natively)
        mu = np.nanmean(Xtr, 0)
        mu = np.where(np.isnan(mu), 0, mu)
        Xtr = np.where(np.isnan(Xtr), mu, Xtr); Xva = np.where(np.isnan(Xva), mu, Xva)
    Ytr, Yva = C.Y(tr, lab), C.Y(va, lab)
    preds, preds2, rows = {"pixel_id": va.pixel_id.values}, {"pixel_id": va.pixel_id.values}, []
    fit = fit_xgb if a.model == "xgb" else fit_mlp
    if a.es_inner:
        fi, ei = C.inner_es_split(tr)
    for k, sid in enumerate(lab.dataset_species_id):
        t0 = time.time()
        if a.es_inner:
            p, info, p2 = fit_xgb_inner(Xtr[fi], Ytr[fi, k], Xtr[ei], Ytr[ei, k], Xva, a.seed, threads)
        else:
            p, info, p2 = fit(Xtr, Ytr[:, k], Xva, Yva[:, k], a.seed, threads)
        preds[f"p_{sid}"] = p
        if p2 is not None:
            preds2[f"p_{sid}"] = p2
        r = dict(species_id=sid, species=lab.target_label[k], val_ap=float(average_precision_score(Yva[:, k], p)),
                 pos_val=int(Yva[:, k].sum()), seconds=round(time.time() - t0, 1),
                 **{x: v for x, v in info.items() if x != "history"})
        if p2 is not None:
            r["val_ap_apsel"] = float(average_precision_score(Yva[:, k], p2))
        rows.append(r)
        print(json.dumps(r), flush=True)
    pd.DataFrame(preds).to_csv(f"{a.out}/val_predictions.csv.gz", index=False)
    if len(preds2) > 1:
        pd.DataFrame(preds2).to_csv(f"{a.out}/val_predictions_apsel.csv.gz", index=False)
    m = pd.DataFrame(rows)
    m.to_csv(f"{a.out}/val_metrics.csv", index=False)
    feat_sha = hashlib.sha256(open(a.features, "rb").read()).hexdigest() if a.features else None
    json.dump(dict(vars(a), n_features=int(Xtr.shape[1]), features_sha256=feat_sha, macro_val_ap=float(m.val_ap.mean()),
                   n_train=len(tr), n_val=len(va)), open(f"{a.out}/run.json", "w"), indent=1)
    print(f"macro val AP {m.val_ap.mean():.4f}", flush=True)


if __name__ == "__main__":
    main()

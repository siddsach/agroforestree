"""T143 per-seed tables: mean +/- SD across the 3 model seeds.

Each seed's out-of-fold predictions are scored separately; table value = mean of the per-seed scores, +/- = sample SD
(ddof=1). Late fusion per seed applies the stored per-fold T124 inner-validation weights to that seed's source
predictions. Per-species tables: AP, AUROC and top-1 recall, unique column names "<input>: <model>".
Usage (container): t143_perseed.py ATTEMPT_DIR OUT_DIR
  ATTEMPT_DIR = a B028 attempt (e.g. .../attempts/full_20261028a) with views/final, t140/runs and t144/runs_seed*;
  OUT_DIR is created (outputs: t143_perseed_main_metrics.{csv,md}, t143_perseed_values.csv,
  t143_perseed_per_species_{ap,auroc,top1_recall}.csv). Used for paper Tables 1-2 (bundle h: t143_perseed_20261030b).
"""
import json, os, sys
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parent.parent  # repo/reproduction
if len(sys.argv) != 3:
    sys.exit(__doc__)
att = Path(sys.argv[1]).resolve()
OUTD = Path(sys.argv[2]); OUTD.mkdir(parents=True, exist_ok=True)
os.environ["B029_DATA"] = str(att / "views/final/data")
os.environ["B029_MANIFESTS"] = str(Path(json.load(open(att / "provenance.json"))["input_root"]) / "pool/manifests")
sys.path[:0] = [str(R / "b028_public_reproduction_20261021"), str(R / "b029_s2_reexport_20261023")]
import pandas as pd
import t133d_common as C, t133e_cv as E, combos as CB
from sklearn.metrics import average_precision_score as aps, roc_auc_score as auc

SEEDS = (42, 43, 44)
d = E.pool(); Y = C.Y(d).astype(int); N = len(d); row = {p: i for i, p in enumerate(d.pixel_id)}
fold_of = pd.read_csv(f"{E.OUT}/folds/folds_10km.csv").set_index("pixel_id").loc[d.pixel_id].fold.values
sp = pd.read_csv(f"{E.OUT}/eval_10km_combos/main_per_species.csv")[["species", "positives"]]
assert (sp.positives.values == Y.sum(0)).all(), "species order"
names = sp.species.tolist(); top5 = list(np.argsort(-Y.sum(0))[:5])
VIEW = att / "views/final/data/t133e/runs/10km"


def place(chunks):
    o = np.full((N, 19), np.nan)
    for pid, p in chunks:
        o[[row[q] for q in pid]] = p
    assert not np.isnan(o).any()
    return o


def view_arm(arm):
    out = []
    zs = [np.load(VIEW / f"fold{f}" / f"{arm}.npz") for f in range(5)]
    assert all(z["p_test"].shape[0] == 3 for z in zs), arm
    for s in range(3):
        out.append(place([(z["pid_test"], z["p_test"][s].astype(np.float64)) for z in zs]))
    return out


def file_arm(path_fn):
    out = []
    for sd in SEEDS:
        ch = []
        for f in range(5):
            p = path_fn(sd, f)
            if not p.exists():
                return None
            z = np.load(p); pt = z["p_test"].astype(np.float64)
            ch.append((z["pid_test"], pt[0] if pt.ndim == 3 else pt))
        out.append(place(ch))
    return out


W = pd.read_csv(f"{E.OUT}/eval_10km_combos/weights.csv")
mt = pd.read_csv(f"{E.OUT}/eval_10km_combos/main_text.csv").set_index("subset")
inv = {v: k for k, v in CB.SHORT.items()}
VIEW_CACHE = {}


def late_arm(nm):
    sub_ = tuple(x for x in CB.SOURCES if x in [inv[t] for t in nm.split("+")])
    wf = W[W.subset == CB.name(sub_)].sort_values("fold"); assert len(wf) == 5, nm
    ws = [np.array([r[CB.SHORT[x]] for x in sub_]) for _, r in wf.iterrows()]
    srcs = {k: VIEW_CACHE.setdefault(k, view_arm(k)) for k in sub_}
    out = []
    for s in range(3):
        o = np.zeros((N, 19))
        for f in range(5):
            m = fold_of == f
            o[m] = 1 / (1 + np.exp(-sum(w * C.logit(srcs[k][s][m]) for w, k in zip(ws[f], sub_))))
        out.append(o)
    # sanity: the seed-mean fusion reproduces the stored T124 pooled AP
    srcm = {k: dict(oof=np.mean(srcs[k], 0)) for k in sub_}
    assert abs(C.macro_ap(Y, CB.fuse(srcm, sub_, ws, fold_of, C))[0] - mt.loc[nm, "pooled_all"]) < 1e-6, nm
    return out


T144 = att / "t144"
ROWS = [
 ("gsv_lora", "Street view (GSV)", "BioCLIP-2 ViT-L/14 + LoRA", "view"),
 ("gsv_clip_lora", "Street view (GSV)", "CLIP ViT-L/14 + LoRA", "t144"),
 ("gsv_vit_b16_lora", "Street view (GSV)", "ViT-B/16 (ImageNet) + LoRA", "t144"),
 ("gsv_resnet50", "Street view (GSV)", "ResNet-50 (ImageNet)", "t144"),
 ("skysat_lora", "SkySat RGB", "BioCLIP-2 ViT-L/14 + LoRA", "view"),
 ("skysat_clip_lora", "SkySat RGB", "CLIP ViT-L/14 + LoRA", "t144"),
 ("skysat_vit_b16_lora", "SkySat RGB", "ViT-B/16 (ImageNet) + LoRA", "t144"),
 ("skysat_resnet50", "SkySat RGB", "ResNet-50 (ImageNet)", "t144"),
 ("s2_tcnn", "Sentinel-2", "TempCNN", "view"),
 ("auto_crossfit", "Sentinel-2", "TempCNN, GSV-model labels", "auto"),
 ("auto_zeroshot", "Sentinel-2", "TempCNN, zero-shot BioCLIP-2 labels", "auto"),
 ("s2_mlp", "Sentinel-2", "MLP", "view"), ("s2_xgb", "Sentinel-2", "XGBoost", "view"),
 ("s1_tcnn", "Sentinel-1", "TempCNN", "view"), ("s1_mlp", "Sentinel-1", "MLP", "t144"), ("s1_xgb", "Sentinel-1", "XGBoost", "t144"),
 ("ps_tcnn", "PlanetScope", "TempCNN", "view"), ("ps_mlp", "PlanetScope", "MLP", "t144"), ("ps_xgb", "PlanetScope", "XGBoost", "t144"),
 ("s12_tcnn", "S1 + S2", "TempCNN", "view"), ("s12_mlp", "S1 + S2", "MLP", "t144"), ("s12_xgb", "S1 + S2", "XGBoost", "t144"),
 ("s12ps_tcnn", "S1 + S2 + PS", "TempCNN", "t144"), ("s12ps_mlp", "S1 + S2 + PS", "MLP", "t144"), ("s12ps_xgb", "S1 + S2 + PS", "XGBoost", "t144"),
 ("ae_mlp", "AlphaEarth", "MLP", "t144"), ("ae_xgb", "AlphaEarth", "XGBoost", "view"),
 ("presto_mlp", "Presto", "MLP", "t144"), ("presto_xgb", "Presto", "XGBoost", "view"),
 ("tessera_mlp", "Tessera", "MLP", "t144"), ("tessera_xgb", "Tessera", "XGBoost", "view"),
 ("lsinr", "Location", "SINR", "view"), ("lnet", "Location", "Coordinate network", "view"),
 ("late:S2+SINR", "Sentinel-2 + location", "S2 TempCNN + SINR (late fusion)", "late"),
 ("late:S2+S1+PS+SINR", "Sentinel-1 + Sentinel-2 + PlanetScope + location", "TempCNN per sensor + SINR (late fusion)", "late"),
 ("late:S2+S1+PS+AE+Presto+Tessera+GSV+SkySat+SINR", "All inputs + location", "One model per input + SINR (late fusion)", "late")]

P, META, pending = {}, {}, []
for key, inp, mod, src in ROWS:
    if src == "view":
        p = VIEW_CACHE.setdefault(key, view_arm(key))
    elif src == "t144":
        p = file_arm(lambda sd, f, k=key: T144 / f"runs_seed{sd}/10km/fold{f}/{k}.npz")
    elif src == "auto":
        st = key.split("_")[1]
        p = file_arm(lambda sd, f, st=st: att / "t140/runs" / st / f"fold{f}" / f"s2_tcnn_seed{sd}.npz")
    else:
        p = late_arm(key[5:])
    if p is None:
        pending.append(f"{inp}: {mod}"); continue
    P[key] = p; META[key] = (inp, mod)
print("PENDING:", pending, flush=True)

lab_px = Y.sum(1) > 0; t5_px = Y[:, top5].sum(1) > 0
reg = {r: d.region.eq(r).values for r in ("Karnataka", "Rajasthan")}


def per_species(p, fn):
    return np.array([fn(Y[:, j], p[:, j]) if 0 < Y[:, j].sum() < N else np.nan for j in range(19)])


def top1(p, m):
    return float(Y[np.where(m)[0], p[m].argmax(1)].mean())


def recall1(p):
    am = p.argmax(1)
    return np.array([float((am[Y[:, j] == 1] == j).mean()) for j in range(19)])


METRICS = ["macro_ap_all19", "macro_ap_top5", "macro_auroc_all19", "macro_auroc_top5", "top1_acc_all",
           "top1_acc_top5px", "macro_ap_Karnataka", "macro_ap_Rajasthan"]
rows, per_seed, ps_ap, ps_auc, ps_rec = [], [], {}, {}, {}
for k, plist in P.items():
    vals = {m: [] for m in METRICS}; a_s, u_s, r_s = [], [], []
    for si, p in enumerate(plist):
        a = per_species(p, aps); u = per_species(p, auc); rc = recall1(p)
        a_s.append(a); u_s.append(u); r_s.append(rc)
        v = dict(macro_ap_all19=np.nanmean(a), macro_ap_top5=a[top5].mean(), macro_auroc_all19=np.nanmean(u),
                 macro_auroc_top5=u[top5].mean(), top1_acc_all=top1(p, lab_px), top1_acc_top5px=top1(p, t5_px))
        for rn, m in reg.items():
            v[f"macro_ap_{rn}"] = C.macro_ap(Y[m], p[m], 5)[0]
        for m in METRICS:
            vals[m].append(v[m])
        per_seed.append(dict(key=k, input=META[k][0], model=META[k][1], seed=SEEDS[si], **v))
    r = dict(key=k, input=META[k][0], model=META[k][1], n_seeds=len(plist))
    for m in METRICS:
        r[m] = float(np.mean(vals[m])); r[m + "_sd"] = float(np.std(vals[m], ddof=1))
    rows.append(r)
    lab = f"{META[k][0]}: {META[k][1]}"
    ps_ap[lab] = (np.mean(a_s, 0), np.std(a_s, 0, ddof=1)); ps_auc[lab] = (np.mean(u_s, 0), np.std(u_s, 0, ddof=1))
    ps_rec[lab] = (np.mean(r_s, 0), np.std(r_s, 0, ddof=1))
assert len(ps_ap) == len(P), "duplicate per-species column labels"
prev = Y.mean(0); mc = int(np.argmax(Y.sum(0)))
chance = dict(key="chance", input="Reference", model="Chance", n_seeds=0, macro_ap_all19=prev.mean(),
              macro_ap_top5=prev[top5].mean(), macro_auroc_all19=.5, macro_auroc_top5=.5,
              top1_acc_all=float(Y[lab_px, mc].mean()), top1_acc_top5px=float(Y[t5_px, mc].mean()))
for rn, m in reg.items():
    keep = Y[m].sum(0) >= 5; chance[f"macro_ap_{rn}"] = float(Y[m][:, keep].mean(0).mean())
t = pd.concat([pd.DataFrame(rows), pd.DataFrame([chance])], ignore_index=True)
t.to_csv(OUTD / "t143_perseed_main_metrics.csv", index=False)
pd.DataFrame(per_seed).to_csv(OUTD / "t143_perseed_values.csv", index=False)
for tag, dct in (("ap", ps_ap), ("auroc", ps_auc), ("top1_recall", ps_rec)):
    out = pd.DataFrame({"species": names, "positives": Y.sum(0), "share_of_pixels": prev, "chance": prev})
    for lab, (mu, sd) in dct.items():
        out[lab] = mu; out[lab + " (sd)"] = sd
    out.sort_values("positives", ascending=False).to_csv(OUTD / f"t143_perseed_per_species_{tag}.csv", index=False)
f = lambda m, s: f"{m:.3f} ± {s:.3f}"
L = ["| Input | Model | AP (19) | AP (top 5) | AUROC (19) | AUROC (top 5) | Top-1 acc (19) | Top-1 acc (top-5 px) |",
     "|---|---|---|---|---|---|---|---|"]
for _, r in t.iterrows():
    if r.key == "chance":
        L.append("| Reference | Chance | " + " | ".join(f"{r[m]:.3f}" for m in METRICS[:6]) + " |")
    else:
        L.append(f"| {r.input} | {r.model} | " + " | ".join(f(r[m], r[m + '_sd']) for m in METRICS[:6]) + " |")
L += ["", "Mean ± SD across 3 model seeds (each seed scored separately). 10 km blocked CV, out-of-fold, 17,671 pixels.",
      "PENDING rows (not yet run): " + "; ".join(pending)]
open(OUTD / "t143_perseed_main_metrics.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))

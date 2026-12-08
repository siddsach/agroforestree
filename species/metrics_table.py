"""Complete metrics table. Stored out-of-fold predictions, FINAL view, float64 seed means; no retraining."""
import json, os, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
R = Path("/scratch/groups/dlobell/siddsach/agroforestree_experiments/SpeciesMapping/reproduction")
att = Path("/scratch/groups/dlobell/siddsach/data/agroforestree_outputs/b028_public_reproduction_20261021/attempts/full_20261028a")
OUTD = Path(sys.argv[1]); OUTD.mkdir(parents=True, exist_ok=True)
os.environ["B029_DATA"] = str(att / "views/final/data")
os.environ["B029_MANIFESTS"] = str(Path(json.load(open(att / "provenance.json"))["input_root"]) / "pool/manifests")
sys.path[:0] = [str(R / "b028_public_reproduction_20261021"), str(R / "b029_s2_reexport_20261023")]
import pandas as pd
import features_common as C, blocked_cv as E, combos as CB
from sklearn.metrics import average_precision_score as aps, roc_auc_score as auc
d = E.pool(); Y = C.Y(d).astype(int); row = {p: i for i, p in enumerate(d.pixel_id)}
fold_of = pd.read_csv(f"{E.OUT}/folds/folds_10km.csv").set_index("pixel_id").loc[d.pixel_id].fold.values
res = E.load_block(10, d)
sp = pd.read_csv(f"{E.OUT}/eval_10km_combos/main_per_species.csv")[["species", "positives"]]
assert (sp.positives.values == Y.sum(0)).all(), "species order"
names = sp.species.tolist(); top5 = list(np.argsort(-Y.sum(0))[:5])
P, META = {}, {}
def add(key, label, group, p): P[key] = np.asarray(p, np.float64); META[key] = (label, group)

T144 = att / "t144"
def t144_arm(arm):
    seeds_ok = []
    for sd in (42, 43, 44):
        fs = [T144 / f"runs_seed{sd}/10km/fold{f}/{arm}.npz" for f in range(5)]
        if all(p.exists() for p in fs):
            seeds_ok.append(fs)
    if len(seeds_ok) < 3:
        return None
    acc = np.zeros(Y.shape); seen = np.zeros(len(Y), bool)
    for fs in seeds_ok:
        for p in fs:
            z = np.load(p); pt = z["p_test"].astype(np.float64); pt = pt.mean(0) if pt.ndim == 3 else pt
            idx = [row[q] for q in z["pid_test"]]; acc[idx] += pt / len(seeds_ok); seen[idx] = True
    assert seen.all(), arm
    return acc
ROWS = [
 ("gsv_lora", "BioCLIP-2 ViT-L/14 + LoRA", "Street view (GSV)", "res"),
 ("gsv_clip_lora", "CLIP ViT-L/14 + LoRA", "Street view (GSV)", "t144"),
 ("gsv_vit_b16_lora", "ViT-B/16 (ImageNet) + LoRA", "Street view (GSV)", "t144"),
 ("gsv_resnet50", "ResNet-50 (ImageNet)", "Street view (GSV)", "t144"),
 ("skysat_lora", "BioCLIP-2 ViT-L/14 + LoRA", "SkySat (VHR RGB)", "res"),
 ("s2_tcnn", "TempCNN", "Sentinel-2", "res"),
 ("auto_crossfit", "TempCNN, trained on GSV-model labels", "Sentinel-2", "auto"),
 ("auto_zeroshot", "TempCNN, trained on zero-shot BioCLIP-2 labels", "Sentinel-2", "auto"),
 ("s2_mlp", "MLP", "Sentinel-2", "res"), ("s2_xgb", "XGBoost", "Sentinel-2", "res"),
 ("s1_tcnn", "TempCNN", "Sentinel-1", "res"), ("s1_mlp", "MLP", "Sentinel-1", "t144"), ("s1_xgb", "XGBoost", "Sentinel-1", "t144"),
 ("ps_tcnn", "TempCNN", "PlanetScope", "res"), ("ps_mlp", "MLP", "PlanetScope", "t144"), ("ps_xgb", "XGBoost", "PlanetScope", "t144"),
 ("s12_tcnn", "TempCNN", "S1+S2", "res"), ("s12_mlp", "MLP", "S1+S2", "t144"), ("s12_xgb", "XGBoost", "S1+S2", "t144"),
 ("s12ps_tcnn", "TempCNN", "S1+S2+PS", "t144"), ("s12ps_mlp", "MLP", "S1+S2+PS", "t144"), ("s12ps_xgb", "XGBoost", "S1+S2+PS", "t144"),
 ("ae_xgb", "AlphaEarth, XGBoost", "Geospatial embeddings", "res"), ("ae_mlp", "AlphaEarth, MLP", "Geospatial embeddings", "t144"),
 ("presto_xgb", "Presto, XGBoost", "Geospatial embeddings", "res"), ("presto_mlp", "Presto, MLP", "Geospatial embeddings", "t144"),
 ("tessera_xgb", "Tessera, XGBoost", "Geospatial embeddings", "res"), ("tessera_mlp", "Tessera, MLP", "Geospatial embeddings", "t144"),
 ("lsinr", "SINR", "Location", "res"), ("lnet", "Coordinate network", "Location", "res"),
 ("late:S2+SINR", "S2 TempCNN + SINR", "Location + other sources (late fusion)", "late"),
 ("late:S2+S1+PS+SINR", "S2 + S1 + PS TempCNN + SINR", "Location + other sources (late fusion)", "late"),
 ("late:S2+S1+PS+AE+Presto+Tessera+GSV+SkySat+SINR", "All sources + SINR", "Location + other sources (late fusion)", "late")]
W = pd.read_csv(f"{E.OUT}/eval_10km_combos/weights.csv"); mt = pd.read_csv(f"{E.OUT}/eval_10km_combos/main_text.csv").set_index("subset")
inv = {v: k for k, v in CB.SHORT.items()}
pending = []
for key, lab, grp, src in ROWS:
    if src == "res":
        p = res[key]["oof"]
    elif src == "t144":
        p = t144_arm(key)
    elif src == "auto":
        setting = key.split("_")[1]; o = np.full(Y.shape, np.nan)
        for F in range(5):
            zs = [np.load(att / "t140/runs" / setting / f"fold{F}" / f"s2_tcnn_seed{sd}.npz") for sd in (42, 43, 44)]
            o[[row[q] for q in zs[0]["pid_test"]]] = np.mean([z["p_test"][0].astype(np.float64) for z in zs], 0)
        assert not np.isnan(o).any(); p = o
    else:
        nm = key[5:]; sub_ = tuple(x for x in CB.SOURCES if x in [inv[t] for t in nm.split("+")])
        wf = W[W.subset == CB.name(sub_)].sort_values("fold"); assert len(wf) == 5, nm
        ws = [np.array([r[CB.SHORT[x]] for x in sub_]) for _, r in wf.iterrows()]
        p = CB.fuse({k: res[k] for k in sub_}, sub_, ws, fold_of, C)
        assert abs(C.macro_ap(Y, p)[0] - mt.loc[nm, "pooled_all"]) < 1e-9, nm
    if p is None:
        pending.append(f"{grp}: {lab}"); continue
    add(key, lab, grp, p)
print("PENDING rows:", pending, flush=True)
lab_px = Y.sum(1) > 0; t5_px = Y[:, top5].sum(1) > 0
reg = {r: d.region.eq(r).values for r in ("Karnataka", "Rajasthan")}
def per_species(p, fn): return np.array([fn(Y[:, j], p[:, j]) if 0 < Y[:, j].sum() < len(Y) else np.nan for j in range(19)])
def top1(p, m): return float((Y[m, p[m].argmax(1)] == 1).mean()) if False else float(Y[np.where(m)[0], p[m].argmax(1)].mean())
rows, psap, psauc = [], {}, {}
for k, p in P.items():
    a = per_species(p, aps); u = per_species(p, auc); psap[k] = a; psauc[k] = u
    r = dict(key=k, model=META[k][0], group=META[k][1], macro_ap_all19=np.nanmean(a), macro_ap_top5=a[top5].mean(),
             macro_auroc_all19=np.nanmean(u), macro_auroc_top5=u[top5].mean(),
             top1_acc_all=top1(p, lab_px), top1_acc_top5px=top1(p, t5_px))
    for rn, m in reg.items(): r[f"macro_ap_{rn}"] = C.macro_ap(Y[m], p[m], 5)[0]
    rows.append(r)
t = pd.DataFrame(rows)
prev = Y.mean(0); mc = int(np.argmax(Y.sum(0)))
chance = dict(key="chance", model="Chance", group="Chance", macro_ap_all19=prev.mean(), macro_ap_top5=prev[top5].mean(), macro_auroc_all19=0.5, macro_auroc_top5=0.5,
              top1_acc_all=float(Y[lab_px, mc].mean()), top1_acc_top5px=float(Y[t5_px, mc].mean()))
for rn, m in reg.items():
    keep = Y[m].sum(0) >= 5; chance[f"macro_ap_{rn}"] = float(Y[m][:, keep].mean(0).mean())
t = pd.concat([t, pd.DataFrame([chance])], ignore_index=True)
# paired location-group bootstrap: AP (all19, top5) and top-1 accuracy (all) vs S2 TempCNN and vs SINR
g = d.loc_group.values; ug, gi = np.unique(g, return_inverse=True); G = len(ug)
def boot_job(args):
    ka, kb, metric = args
    pa, pb = P[ka], P[kb]
    if metric == "acc":
        ca = (Y[np.arange(len(Y)), pa.argmax(1)] == 1) & lab_px; cb = (Y[np.arange(len(Y)), pb.argmax(1)] == 1) & lab_px
        n = np.bincount(gi, lab_px.astype(float), G); sa = np.bincount(gi, ca.astype(float), G); sb = np.bincount(gi, cb.astype(float), G)
        rng = np.random.default_rng(0); ds = []
        for _ in range(1000):
            w = np.bincount(rng.integers(0, G, G), minlength=G); ds.append((w @ sa - w @ sb) / (w @ n))
        dlt = (sa.sum() - sb.sum()) / n.sum()
    else:
        cols = list(range(19)) if metric == "ap_all19" else top5
        r = C.cluster_bootstrap_delta(Y[:, cols], pa[:, cols], pb[:, cols], g, n_boot=1000, seed=0)
        return (ka, kb, metric, r["delta"], r["ci_lo"], r["ci_hi"])
    return (ka, kb, metric, dlt, float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5)))
jobs = [(k, b, m) for k in P for b in ("s2_tcnn", "lsinr") if k != b for m in ("ap_all19", "ap_top5", "acc")]
if os.environ.get("T143_BOOT", "0") != "1":
    jobs = []
out = []
if jobs:
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))) as pool: out = pool.map(boot_job, jobs, chunksize=1)
dt = pd.DataFrame(out, columns=["row", "vs", "metric", "delta", "ci_lo", "ci_hi"])
dt["row_model"] = dt.row.map(lambda k: META[k][0]); dt["vs_model"] = dt.vs.map(lambda k: META[k][0])
t.to_csv(OUTD / "t143_main_metrics.csv", index=False); dt.to_csv(OUTD / "t143_paired_deltas.csv", index=False)
cols = [k for k in P]
pa_ = pd.DataFrame({META[k][0]: psap[k] for k in cols}); pa_.insert(0, "share_of_pixels", Y.mean(0)); pa_.insert(0, "positives", Y.sum(0)); pa_.insert(0, "species", names)
pu_ = pd.DataFrame({META[k][0]: psauc[k] for k in cols}); pu_.insert(0, "positives", Y.sum(0)); pu_.insert(0, "species", names)
pa_.sort_values("positives", ascending=False).to_csv(OUTD / "t143_per_species_ap.csv", index=False)
pu_.sort_values("positives", ascending=False).to_csv(OUTD / "t143_per_species_auroc.csv", index=False)
f3 = lambda v: "" if pd.isna(v) else f"{v:.3f}"
L = ["# T143 complete metrics (FINAL view, 3 model seeds, 10 km blocked CV, out-of-fold)", "",
     "Macro AP = mean per-species AP (AUPRC). Top-1 accuracy: a pixel is correct if the argmax over the 19 species is one of its labelled species; over all labelled pixels and over pixels with a top-5 species; chance = always predict the most common species (Azadirachta indica). Late fusion rebuilt from stored T124 inner-validation weights (AP equals stored values to 1e-9).", "",
     "| Input | Model | AP all 19 | AP top 5 | AUROC all 19 | AUROC top 5 | Top-1 acc (all) | Top-1 acc (top-5 px) | AP Karnataka | AP Rajasthan |", "|---|---|---|---|---|---|---|---|---|---|"]
for _, r in t.iterrows():
    L.append("| " + " | ".join([r.group, r.model] + [f3(r[c]) for c in ["macro_ap_all19", "macro_ap_top5", "macro_auroc_all19", "macro_auroc_top5", "top1_acc_all", "top1_acc_top5px", "macro_ap_Karnataka", "macro_ap_Rajasthan"]]) + " |")
open(OUTD / "t143_main_metrics.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))

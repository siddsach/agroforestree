"""B028 T139 scaling-fit predictability check (declared before running; no retraining).

Usage (container): t139_scaling.py ATTEMPT VIEW OUT_PREFIX
Per modality and species: fit AP = a + b log(n) on the few-shot points k = 1/10/100 (per-species AP of pooled
out-of-fold predictions, mean over the view's shot seeds; n = realized shots of that species, mean over folds),
predict at the full training-positive count (mean inner-train positives over folds), compare with the observed
all-data out-of-fold AP. Species with full count <= 100 are excluded (no extrapolation).
"""
import json, os, sys
from pathlib import Path

import numpy as np

MODS = [("GSV LoRA", "gsv_lora"), ("S2 TempCNN", "s2_tcnn"), ("PS TempCNN", "ps_tcnn"), ("SINR", "lsinr")]
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # dataviz default categorical slots 1-4


def main():
    att, view, out = Path(sys.argv[1]).resolve(), sys.argv[2], Path(sys.argv[3])
    prov = json.load(open(att / "provenance.json"))
    os.environ["B029_DATA"] = str(att / "views" / view / "data")
    os.environ["B029_MANIFESTS"] = str(Path(prov["input_root"]) / "pool" / "manifests")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "b029_s2_reexport_20261023"))
    import pandas as pd
    import t133d_common as C
    import t133e_cv as E
    d = E.pool()
    Y = C.Y(d)
    lab = C.labels().target_label.tolist()
    row = {p: i for i, p in enumerate(d.pixel_id)}
    fo = pd.read_csv(f"{E.OUT}/folds/folds_10km.csv").set_index("pixel_id").loc[d.pixel_id]
    full = np.mean([Y[(fo.fold.values != f) & (fo[f"inner_{f}"].values != 0)].sum(0) for f in range(5)], 0)
    res = E.load_block(10, d)
    shots = sorted(int(p.name[4:]) for p in Path(f"{E.OUT}/fewshot/k1").glob("shot*"))
    top5 = set(np.argsort(-Y.sum(0))[:5])
    rows = []
    for nm, key in MODS:
        obs = C.per_species_ap(Y, res[key]["oof"])
        pts = {}
        for k in (1, 10, 100):
            aps, ns = [], []
            for s in shots:
                oof = np.full((len(d), 19), np.nan)
                n = np.zeros(19)
                for f in range(5):
                    fd = f"{E.OUT}/fewshot/k{k}/shot{s}/fold{f}"
                    z = np.load(f"{fd}/{key}.npz")
                    oof[[row[p] for p in z["pid_test"]]] = z["p_test"].mean(0)
                    sp = pd.read_csv(f"{fd}/shots.csv").pixel_id.map(row).values
                    n += Y[sp].sum(0) / 5
                assert not np.isnan(oof).any()
                aps.append(C.per_species_ap(Y, oof)); ns.append(n)
            pts[k] = (np.mean(aps, 0), np.mean(ns, 0))
        for j in range(19):
            x = np.log([pts[k][1][j] for k in (1, 10, 100)])
            y = np.array([pts[k][0][j] for k in (1, 10, 100)])
            eligible = full[j] > 100
            b, a = np.polyfit(x, y, 1) if eligible else (np.nan, np.nan)
            pred = a + b * np.log(full[j]) if eligible else np.nan
            rows.append(dict(modality=nm, species=lab[j], top5=int(j in top5), full_train_positives=full[j],
                             n_k1=pts[1][1][j], n_k10=pts[10][1][j], n_k100=pts[100][1][j],
                             ap_k1=y[0], ap_k10=y[1], ap_k100=y[2], a=a, b=b, eligible=int(eligible),
                             predicted=pred, observed=obs[j], error=pred - obs[j] if eligible else np.nan))
    t = pd.DataFrame(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(f"{out}_per_species.csv", index=False)
    summ = []
    for nm, _ in MODS:
        s = t[(t.modality == nm) & (t.eligible == 1)]
        for sset, ss in (("eligible", s), ("top5", s[s.top5 == 1])):
            summ.append(dict(modality=nm, species_set=sset, n_species=len(ss), mae=ss.error.abs().mean(),
                             mean_error=ss.error.mean(), macro_predicted=ss.predicted.mean(), macro_observed=ss.observed.mean(),
                             corr=ss[["predicted", "observed"]].corr().iloc[0, 1] if len(ss) > 2 else np.nan))
    sm = pd.DataFrame(summ)
    sm.to_csv(f"{out}.csv", index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 4, figsize=(15, 4), sharex=True, sharey=True)
    for ax, (nm, _), col in zip(axes, MODS, COLORS):
        s = t[(t.modality == nm) & (t.eligible == 1)]
        ax.plot([0, 1], [0, 1], color="#b8b7b2", lw=1, zorder=0)
        ax.scatter(s.observed, s.predicted, s=30, color=col, edgecolor="#fcfcfb", lw=1, zorder=2,
                   marker="o", label="other species")
        s5 = s[s.top5 == 1]
        ax.scatter(s5.observed, s5.predicted, s=55, facecolor="none", edgecolor="#0b0b0b", lw=1.2, zorder=3, label="top 5")
        mae = sm[(sm.modality == nm) & (sm.species_set == "eligible")].mae.iloc[0]
        ax.set_title(f"{nm}  (MAE {mae:.3f}, n={len(s)})", fontsize=10)
        ax.set_xlabel("Observed all-data AP")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlim(0, 1); ax.set_ylim(-0.1, 1)
    axes[0].set_ylabel("Predicted AP (log fit on k = 1/10/100)")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle(f"T139: few-shot scaling fit vs all-data AP ({view}; species with > 100 training positives)", fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{out}.png", dpi=150)
    f3 = lambda v: "" if pd.isna(v) else f"{v:.3f}"  # noqa: E731
    L = [f"# T139 scaling-fit predictability ({view}; shot seeds {shots})", "",
         "Fit AP = a + b log(training positives) per species on the few-shot points only; predict at the full "
         "training-positive count (mean inner-train positives over the 5 folds); observed = all-data out-of-fold AP. "
         f"Excluded (full count <= 100): {', '.join(sorted(set(t[t.eligible == 0].species)))}.", "",
         "| Modality | Species set | n | MAE | Mean error (pred - obs) | Macro predicted | Macro observed | Pearson r |",
         "|---|---|---|---|---|---|---|---|"]
    for r in sm.itertuples():
        L.append(f"| {r.modality} | {r.species_set} | {r.n_species} | {f3(r.mae)} | {r.mean_error:+.3f} | {f3(r.macro_predicted)} | "
                 f"{f3(r.macro_observed)} | {f3(r.corr)} |")
    L += ["", f"![T139 figure]({Path(out).name}.png)", "", f"Per species: `{Path(out).name}_per_species.csv`."]
    open(f"{out}.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()

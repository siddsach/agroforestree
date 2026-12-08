"""B028 T138 canopy-fraction analysis (declared before running; no retraining).

Usage (container): t138_canopy.py ATTEMPT_DIR VIEW OUT_PREFIX
Out-of-fold predictions of S2 TempCNN, PS TempCNN and SINR from the view (10 km T133e folds, seed-mean), stratified
as T133d: Meta 1 m canopy cover over the exact 10 m pixel (positive_control_20261025/labels.csv; bins 0, (0,0.25),
[0.25,0.5), >=0.5) and labelled trees in the pixel (public tree_metadata.csv; 1 vs 2+). Per stratum: per-species AP and
macro AP over species with >= 5 positives in the stratum (all 19 and top 5), chance = mean prevalence of those
species, S2 - SINR paired location-group bootstrap (1,000).
"""
import hashlib, json, os, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

CANOPY = "/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023/positive_control_20261025/labels.csv"
CANOPY_SHA = "b76060d94ae5ceff46dda6f42684b0812594b2d4f01f2023f904fd60629db938"
MODELS = [("S2 TempCNN", "s2_tcnn"), ("PS TempCNN", "ps_tcnn"), ("SINR", "lsinr")]
COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]  # dataviz default categorical slots 1-3 (validated palette)


def main():
    att, view, out = Path(sys.argv[1]).resolve(), sys.argv[2], Path(sys.argv[3])
    prov = json.load(open(att / "provenance.json"))
    inp = Path(prov["input_root"])
    os.environ["B029_DATA"] = str(att / "views" / view / "data")
    os.environ["B029_MANIFESTS"] = str(inp / "pool" / "manifests")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "b029_s2_reexport_20261023"))
    import pandas as pd
    import t133d_common as C
    import t133e_cv as E
    assert hashlib.sha256(open(CANOPY, "rb").read()).hexdigest() == CANOPY_SHA
    d = E.pool()
    Y = C.Y(d)
    lab = C.labels().target_label.tolist()
    res = E.load_block(10, d)
    P = {k: res[k]["oof"] for _, k in MODELS}
    cc = pd.read_csv(CANOPY).set_index("pixel_id").loc[d.pixel_id, "canopy_cover"].values
    tm = pd.read_csv(inp / "source_coop" / "tree_metadata.csv")
    ntrees = tm.tree_id.str.rsplit("_", n=1).str[0].value_counts().reindex(d.pixel_id).fillna(0).values
    strata = {"canopy_cover": np.select([cc == 0, cc < 0.25, cc < 0.5, cc >= 0.5], ["0", "(0,0.25)", "[0.25,0.5)", ">=0.5"], "nan"),
              "trees_in_pixel": np.where(ntrees >= 2, "2+", "1")}
    top5 = list(np.argsort(-Y.sum(0))[:5])
    rows, prow, jobs = [], [], []
    for var, lv in strata.items():
        for level in [x for x in dict.fromkeys(["0", "(0,0.25)", "[0.25,0.5)", ">=0.5", "1", "2+"]) if (lv == x).any()]:
            m = lv == level
            for sset, cols in (("all19", list(range(19))), ("top5", top5)):
                ok = [k for k in cols if Y[m, k].sum() >= 5]
                r = dict(variable=var, stratum=level, species_set=sset, n_pixels=int(m.sum()), n_species=len(ok),
                         chance=float(np.mean([Y[m, k].mean() for k in ok])) if ok else np.nan)
                for nm, key in MODELS:
                    aps = [C.fast_ap(Y[m, k], P[key][m, k]) for k in ok]
                    r[nm] = float(np.mean(aps)) if ok else np.nan
                    if sset == "all19":
                        prow += [dict(variable=var, stratum=level, model=nm, species=lab[k], positives=int(Y[m, k].sum()),
                                      prevalence=float(Y[m, k].mean()), ap=a) for k, a in zip(ok, aps)]
                rows.append(r)
                if ok:
                    jobs.append(((var, level, sset), Y[m][:, ok], P["s2_tcnn"][m][:, ok], P["lsinr"][m][:, ok],
                                 d.loc_group.values[m], 1000, 5))
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))) as pool:
        boots = pool.map(E._boot, jobs)
    bd = {k: v for k, v in boots}
    for r in rows:
        b = bd.get((r["variable"], r["stratum"], r["species_set"]))
        if b:
            r.update(delta_s2_minus_sinr=b["delta"], ci_lo=b["ci_lo"], ci_hi=b["ci_hi"])
    t = pd.DataFrame(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(f"{out}.csv", index=False)
    pd.DataFrame(prow).to_csv(f"{out}_per_species.csv", index=False)
    # figure: macro AP (all 19) per stratum, two small multiples, one shared y-axis
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, gridspec_kw=dict(width_ratios=[4, 2]))
    for ax, var, title in zip(axes, ["canopy_cover", "trees_in_pixel"], ["Canopy cover of the 10 m pixel", "Labelled trees in pixel"]):
        s = t[(t.variable == var) & (t.species_set == "all19")]
        x = np.arange(len(s))
        w = 0.26
        for j, ((nm, _), col) in enumerate(zip(MODELS, COLORS)):
            ax.bar(x + (j - 1) * w, s[nm], w - 0.02, color=col, label=nm)
        for xi, ch in zip(x, s.chance):
            ax.plot([xi - 1.5 * w, xi + 1.5 * w], [ch, ch], ls="--", color="#52514e", lw=1.5)
        ax.set_xticks(x, [f"{a}\n(n={n:,})" for a, n in zip(s.stratum, s.n_pixels)])
        ax.set_title(title, fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e6e5e1", lw=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Macro AP (species with >= 5 positives)")
    axes[0].plot([], [], ls="--", color="#52514e", label="Chance (prevalence)")
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle(f"T138: AP by canopy cover and trees per pixel ({view}, 10 km CV)", fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{out}.png", dpi=150)
    f3 = lambda v: "" if pd.isna(v) else f"{v:.3f}"  # noqa: E731
    L = [f"# T138 canopy-fraction analysis ({view})", "",
         "Out-of-fold predictions (10 km blocked CV, B028 `full_20261028a`), no retraining. Strata as T133d. Macro AP over "
         "species with >= 5 positives in the stratum; chance = their mean prevalence; delta = S2 TempCNN - SINR, paired "
         "location-group bootstrap 95% CI.", "",
         "| Variable | Stratum | Species | Pixels | n sp. | Chance | S2 TempCNN | PS TempCNN | SINR | S2 - SINR [95% CI] |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in t.itertuples():
        L.append(f"| {r.variable} | {r.stratum} | {r.species_set} | {r.n_pixels:,} | {r.n_species} | {f3(r.chance)} | "
                 f"{f3(r._7)} | {f3(r._8)} | {f3(r.SINR)} | {r.delta_s2_minus_sinr:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] |")
    L += ["", f"![T138 figure]({Path(out).name}.png)", "", f"Per-species APs: `{Path(out).name}_per_species.csv`."]
    open(f"{out}.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()

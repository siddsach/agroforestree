"""B028 T147: DMLR paper figures, tables and numbers (declared before running).

Builds the paper's figures, tables and numbers from the pinned release bundle. One function per item:

  figure3()   "a" main Figure 3: few-shot top 5 (1 x 4) + held-out validation panel -> out/figure3_fewshot.{pdf,png,csv}
              "b" appendix: 14 rare species (1 x 4)           -> out/figureA_fewshot_rare.{pdf,png,csv}
  figureA_scaling_fits()  appendix: per-species scaling fits  -> out/figureA_scaling_fits.{pdf,png,csv}
  figure4_supersampling() main Figure 4: supersampling        -> out/figure4_supersampling.{pdf,png,csv}
  table1()    modalities x models (mean +/- SD, 3 seeds)      -> out/table1_main.{tex,csv}
  table2()    per-species AP and top-1 recall                 -> out/table2_per_species.{tex,csv}
  table_appendix_per_species()  every Table 1 model, AP / AUROC per species -> out/tableA_per_species_{ap,auroc}.tex
  numbers()   every number the text quotes                    -> out/numbers.tex (+ numbers.csv)

Sources (nothing is retrained or re-evaluated here):
  * the pinned release bundle (default `release_tables/b028_full_20261028a_20261030h`): MANIFEST.csv must have the
    pinned SHA256 (PINNED below) and every bundle file read must match its MANIFEST row;
  * items not yet in a bundle are read from their staged locations, and their SHA256 is written to out/SOURCES.csv:
      per-seed T143 tables  (bundle `paper_items/7b_t143_perseed_*` if present, else --perseed DIR),
      T146 few-shot curves  (bundle `paper_items/6b_t146_*` if present, else analysis_outputs/20261030_t146_scaling_law,
                             else the preliminary k = 1/10/100 curves analysis_outputs/20261030_t147_prelim_fewshot_curves).
    Missing arms or points (T145 SkySat backbones, T146 new k) are drawn as marked placeholders. Rerunning the
    script after they land picks them up with no code change.

Run (matplotlib 3.9 / pandas 2.2 / scipy 1.15 from the B028 container):
  apptainer exec -B /scratch $SIF python figures/make_paper_figures.py [--bundle DIR] [--perseed DIR] [--out DIR]
"""
import argparse, hashlib, json, os, sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/speciesmapping-matplotlib-cache")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "reproduction" / "b028_public_reproduction_20261021"))
PINNED = {"b028_full_20261028a_20261029g": "89fd7141004760c3172bcd87b69c1a66fc9caa0ddefbb49f4dd58541dfc9ad6f",
          "b028_full_20261028a_20261030h": "7650e520f3451b610b2152db8ae5c7613cc2c8d4042d7ed7a0e567dbafa2933b"}
DEFAULT_BUNDLE = REPO / "release_tables" / "b028_full_20261028a_20261030h"
DEFAULT_PERSEED = Path("/scratch/groups/dlobell/siddsach/data/agroforestree_outputs/b028_public_reproduction_20261021/"
                      "attempts/full_20261028a/t143_perseed_20261030b")
T146_DIRS = [REPO / "analysis_outputs" / "20261030_t146_scaling_law",
             REPO / "analysis_outputs" / "20261030_t147_prelim_fewshot_curves"]

BLUE, ORANGE, GRAY = "#226DA8", "#C77525", "#606974"
TINT_BLUE, TINT_GRAY, SEP, GRID = "#9DC3E2", "#B8BEC6", "#CAD0D8", "#E3E7ED"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.titlesize": 10, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "savefig.facecolor": "white",
})
NAMES = {
    "Azadirachta indica": "Neem", "Vachellia nilotica": "Babul", "Cocos nucifera": "Coconut",
    "Prosopis cineraria": "Khejri", "Ailanthus excelsa": "Ailanthus", "Pongamia pinnata": "Pongamia",
    "Prosopis juliflora": "Mesquite", "Dalbergia sissoo": "Shisham", "Mangifera indica": "Mango",
    "Tamarindus indica": "Tamarind", "Ficus religiosa": "Sacred fig", "Morus alba": "White mulberry",
    "Eucalyptus tereticornis": "Forest red gum", "Ficus benghalensis": "Banyan",
    "Tectona grandis": "Teak", "Areca catechu": "Areca palm", "Aegle marmelos": "Bael",
    "Ziziphus jujuba": "Indian jujube", "Samanea saman": "Rain tree",
}
KS = [1, 3, 10, 30, 100, 300, 1000]
X2MAX = 130.0  # Figure 3 row b x-limit (k <= 100)
XTICKS = [1, 3, 10, 30, 100, 300, 1000, 3000]
PENDING = "pending"


# ---------------------------------------------------------------- sources
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 24), b""):
            h.update(c)
    return h.hexdigest()


class Sources:
    def __init__(self, bundle, perseed, out):
        self.bundle, self.perseed, self.out = Path(bundle), Path(perseed), Path(out)
        name = self.bundle.name
        got = sha256(self.bundle / "MANIFEST.csv")
        if PINNED.get(name) != got:
            raise SystemExit(f"bundle {name}: MANIFEST.csv SHA256 {got} is not the pinned value {PINNED.get(name)}")
        m = pd.read_csv(self.bundle / "MANIFEST.csv")
        self.man = dict(zip(m[m.kind == "output"].path, m[m.kind == "output"].sha256))
        self.log = [dict(role="bundle_manifest", path=str(self.bundle / "MANIFEST.csv"), sha256=got)]

    def bundle_csv(self, rel):
        p = self.bundle / rel
        h = sha256(p)
        if self.man.get(rel) != h:
            raise SystemExit(f"{rel}: SHA256 {h} does not match the bundle MANIFEST")
        self.log.append(dict(role="bundle", path=rel, sha256=h))
        return pd.read_csv(p)

    def has(self, rel):
        return rel in self.man

    def staged_csv(self, path, role):
        h = sha256(path)
        self.log.append(dict(role=role, path=str(path), sha256=h))
        return pd.read_csv(path)

    def perseed_csv(self, name):
        rel = f"paper_items/7b_{name}"
        if self.has(rel):
            return self.bundle_csv(rel)
        return self.staged_csv(self.perseed / name, "staged:t143_perseed")

    def write_log(self):
        pd.DataFrame(self.log).drop_duplicates().to_csv(self.out / "SOURCES.csv", index=False)


def save(fig, out, name, values):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight", dpi=240)
    plt.close(fig)
    values.to_csv(out / f"{name}.csv", index=False)


def species_by_support(S):
    sp = S.bundle_csv("paper_items/1_dataset_summary_per_species.csv").sort_values("positives", ascending=False)
    missing = set(sp.species) - set(NAMES)
    if missing or len(sp) != 19:
        raise ValueError(f"Unexpected species set: {len(sp)} species, unnamed {missing}")
    return sp.reset_index(drop=True)


def fewshot_curves(S):
    """Per-species curves of every available arm: bundle T141 item 6, then T146 (bundle item 6b or staged).
    Returns (curves, source per arm)."""
    parts, src = [S.bundle_csv("paper_items/6_t141_curves_per_species.csv")], {}
    for a in parts[0].arm.unique():
        src[a] = "bundle item 6 (T141)"
    if S.has("paper_items/6b_t146_curves_per_species.csv"):
        extra = [(S.bundle_csv("paper_items/6b_t146_curves_per_species.csv"), "bundle item 6b (T146)")]
    else:
        extra = [(S.staged_csv(d / "curves_per_species.csv", f"staged:{d.name}"), d.name)
                 for d in T146_DIRS if (d / "curves_per_species.csv").exists()]
    for df, name in extra:
        new = df[~df.arm.isin(src)]
        for a in new.arm.unique():
            src[a] = name
        parts.append(new)
    return pd.concat(parts, ignore_index=True), src


def fit_inputs(S):
    """Fit tables (alpha/validation and held-out predictions) for every arm that has the full T141 grid."""
    al = [S.bundle_csv("paper_items/6_t141_alpha_and_validation.csv")]
    pv = [S.bundle_csv("paper_items/6_t141_predicted_vs_observed_heldout.csv")]
    if S.has("paper_items/6b_t146_alpha_and_validation.csv"):
        al.append(S.bundle_csv("paper_items/6b_t146_alpha_and_validation.csv"))
        pv.append(S.bundle_csv("paper_items/6b_t146_predicted_vs_observed_heldout.csv"))
    elif (T146_DIRS[0] / "alpha_and_validation.csv").exists():
        al.append(S.staged_csv(T146_DIRS[0] / "alpha_and_validation.csv", "staged:t146"))
        pv.append(S.staged_csv(T146_DIRS[0] / "predicted_vs_observed_heldout.csv", "staged:t146"))
    al, pv = pd.concat(al), pd.concat(pv)
    return al.drop_duplicates("arm"), pv.drop_duplicates(["arm", "species"])


def missing_ks(cv, arm):
    have = set(cv[(cv.arm == arm) & cv.k.notna()].k.astype(int))
    return [k for k in KS if k not in have]


def style_logx(ax, hi, short=False):
    """Log x-axis; labelled ticks at the decades (1, 10, 100, 1000), unlabelled ticks at 3, 30, 300, 3000."""
    ax.set_xscale("log")
    ax.set_xticks([t for t in XTICKS if t <= hi and str(t).startswith("1")],
                  [("1k" if t == 1000 and short else f"{t:,}") for t in XTICKS if t <= hi and str(t).startswith("1")])
    ax.set_xticks([t for t in XTICKS if t <= hi and str(t).startswith("3")], minor=True)
    ax.tick_params(axis="x", which="minor", labelbottom=False, length=2)
    ax.set_xlim(0.8, hi)
    ax.grid(axis="y", color=GRID, lw=.6)
    ax.set_axisbelow(True)


def pending_note(ax, ks):
    if ks:
        ax.text(.98, .97, f"k = {', '.join(map(str, ks))}:\n{PENDING}" if len(ks) > 2 else f"k = {', '.join(map(str, ks))}: {PENDING}", transform=ax.transAxes, ha="right", va="top",
                fontsize=6.5, color=ORANGE, style="italic")


# ---------------------------------------------------------------- Figure 3
def rare_summary(d, rare):
    """Row b statistics over the 14 non-top-5 species: per-k median and IQR (AP at requested budget k), number of
    species with a positive slope of AP vs log(training examples) over their used points k <= 100."""
    dk = d[d.k.notna() & (d.k <= 100) & d.species.isin(rare)]
    band = [(int(k), *np.percentile(g.ap, [25, 50, 75]), len(g)) for k, g in dk.groupby("k")]
    u = dk[dk.used == 1]
    slopes = {s: np.polyfit(np.log(g.n), g.ap, 1)[0] for s, g in u.groupby("species") if g.n.nunique() >= 2}
    return band, sum(v > 0 for v in slopes.values()), len(slopes), slopes


def figure3(S, sp, out, part="a"):
    """part "a" = main Figure 3 (figure3_fewshot): top 5 species, full range, shared y.
    part "b" = appendix figure (figureA_fewshot_rare): the 14 rare (non-top-5) species, k <= 100, own y-axis per panel,
    median + IQR band, chance line, N/14 labels."""
    cv, src = fewshot_curves(S)
    cols = [("gsv_lora", "GSV: BioCLIP-2 + LoRA"), ("s2_tcnn", "Sentinel-2: TempCNN"),
            ("ae_xgb", "AlphaEarth: XGBoost"), ("lsinr", "Location: SINR")]
    colors, markers = plt.get_cmap("tab20").colors, ("o", "s", "^", "v")
    species = sp.species.tolist()
    top5 = sp[sp.top5 == 1].species.tolist()
    xmax = max(4000.0, float(sp.mean_inner_train_positives.max()) * 1.35)
    rare = sp[sp.top5 == 0].species.tolist()
    chance = float(np.median(sp[sp.top5 == 0].prevalence))
    a = part == "a"
    if a:  # 4 few-shot panels + held-out validation panel of the scaling fit (same height)
        fig = plt.figure(figsize=(7.1, 2.75))
        gs = fig.add_gridspec(1, 6, width_ratios=[1, 1, 1, 1, .3, 1], wspace=.12, left=.075, right=.995, top=.88,
                              bottom=.33)
        axes = [fig.add_subplot(gs[0, i]) for i in range(4)]
        axv = fig.add_subplot(gs[0, 5])
    else:
        fig, axes = plt.subplots(1, 4, figsize=(7.1, 3.1))
    rows = []
    for c, (arm, title) in enumerate(cols):
        d = cv[cv.arm == arm]
        miss = missing_ks(cv, arm) if len(d) else KS
        ax = axes[c]
        style_logx(ax, xmax if a else X2MAX, short=a)
        ax.set_title(title.replace(": ", "\n") if a else title, fontsize=8.5 if a else 9, pad=4 if a else 34)
        if not len(d):
            ax.text(.5, .5, PENDING, transform=ax.transAxes, ha="center", color=ORANGE, style="italic")
            continue
        pending_note(ax, miss if a else [k for k in miss if k <= 100])
        for i, s in enumerate(species):
            if a != (s in top5):  # main = top 5 only; appendix = the 14 rare species only
                continue
            u = d[(d.species == s) & (d.used == 1)]
            kp = u[u.k.notna()].sort_values("n")
            full = u[u.point == "all data"]
            x, y, sd = kp.n.values, kp.ap.values, kp.ap_sd_shot_seeds.values
            if a:
                col = colors[i]
                ax.plot(np.r_[x, full.n.values], np.r_[y, full.ap.values], color=col, lw=1.45, marker=markers[i // 5],
                        ms=4, alpha=.95, zorder=3)
                ax.fill_between(x, y - sd, y + sd, color=col, alpha=.15, lw=0, zorder=2)
                ax.scatter(full.n.values, full.ap.values, color=[col], marker="s", s=23, zorder=4)
                pts = pd.concat([kp, full])
            else:
                kp = kp[kp.k <= 100]
                ax.plot(kp.n, kp.ap, color=TINT_GRAY, lw=.8, alpha=.75, zorder=1)
                pts = kp
            rows += [dict(figure=part, arm=arm, arm_source=src.get(arm, ""), species=s, point=q.point, k=q.k, n=q.n,
                          ap=q.ap, ap_sd_shot_seeds=q.ap_sd_shot_seeds) for _, q in pts.iterrows()]
        if a:
            ax.set_ylim(0, 1.0)
            if c:
                ax.tick_params(labelleft=False)
            continue
        band, n_imp, n_sl, slopes = rare_summary(d, rare)
        kk = [b[0] for b in band]
        ax.fill_between(kk, [b[1] for b in band], [b[3] for b in band], color=GRAY, alpha=.22, lw=0, zorder=2)
        ax.plot(kk, [b[2] for b in band], color="#222222", lw=2.2, zorder=4)
        ax.axhline(chance, color=GRAY, lw=.7, ls="--", zorder=1)
        assert band[0][0] == 1 and band[-1][0] == 100, band
        m1, m100 = band[0][2], band[-1][2]
        rows += [dict(figure=part, arm=arm, arm_source=src.get(arm, ""), species="rare-14 median", point=f"k={b[0]}",
                      k=b[0], n=b[0], ap=b[2], ap_q25=b[1], ap_q75=b[3], n_species=b[4]) for b in band]
        rows += [dict(figure=part, arm=arm, arm_source=src.get(arm, ""), species=sp_, point="slope vs log n (k<=100)",
                      slope=v, improves=int(v > 0)) for sp_, v in slopes.items()]
        rows.append(dict(figure=part, arm=arm, arm_source=src.get(arm, ""), species="rare-14 label", n_improve=n_imp,
                         n_species=n_sl, median_k1=m1, median_k100=m100, chance=chance))
        ax.text(.0, 1.03, f"{n_imp}/{n_sl} rare species improve\nmedian AP {m1:.3f} → {m100:.3f}\n(k = 1 → 100; chance {chance:.3f})",
                transform=ax.transAxes, fontsize=6.2, va="bottom", ha="left", color="#222222", linespacing=1.15)
        rare_y = np.r_[[b[3] for b in band], d[d.species.isin(rare) & (d.used == 1) & (d.k <= 100)].ap]
        ax.set_ylim(0, float(rare_y.max()) * 1.08)
    axes[0].set_ylabel("Average precision (AP)")
    if a:
        handles = [Line2D([], [], color=colors[species.index(s)], marker=markers[species.index(s) // 5], ms=4, lw=1.45,
                          label=NAMES[s]) for s in top5]
        handles.append(Line2D([], [], color=GRAY, marker="s", ls="none", ms=4.5, label="All data"))
        fig.text(.42, .17, "Training examples of the species (log scale)", ha="center", fontsize=9)
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.42, -.02), ncol=6, frameon=False, fontsize=7,
                   handlelength=1.7, columnspacing=1.0)
        al, pv = fit_inputs(S)
        validation_panel(axv, cv, al, pv, rows)
        foot = "10 km blocked CV; top 5 species; mean over 3 training-example draws (band: ±SD); model seed 42."
    else:
        handles = [Line2D([], [], color=TINT_GRAY, lw=.8, label="Each rare species"),
                   Line2D([], [], color="#222222", lw=2.2, label="Median of the 14 (band: IQR)"),
                   Line2D([], [], color=GRAY, lw=.7, ls="--", label="Chance: median prevalence of the 14")]
        fig.subplots_adjust(left=.09, right=.985, top=.75, bottom=.3, wspace=.3)
        fig.text(.535, .16, "Training examples of the species (log scale)", ha="center", fontsize=9)
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.535, .0), ncol=3, frameon=False, fontsize=7,
                   handlelength=1.7, columnspacing=1.2)
        foot = ("14 rare (non-top-5) species, k ≤ 100, own y-axis per panel; 10 km blocked CV; mean over 3 "
                "training-example draws; model seed 42.")
    fig.text(.42 if a else .5, -.09 if a else -.06, foot, ha="center", fontsize=6.5, color=GRAY)
    save(fig, out, "figure3_fewshot" if a else "figureA_fewshot_rare", pd.DataFrame(rows))
    return src


# ---------------------------------------------------------------- scaling fits (Figure 3 validation panel, appendix fits)
SHORT4 = {"s2_tcnn": "S2      ", "ps_tcnn": "PS      ", "s2_tcnn+ps_tcnn+lsinr": "S2+PS+L ", "lsinr": "SINR    "}


FIT_PANELS = [("s2_tcnn", "S2 TempCNN", BLUE), ("ps_tcnn", "PS TempCNN", ORANGE),
              ("s2_tcnn+ps_tcnn+lsinr", "S2 + PS + loc.", "#3F8F5A"), ("lsinr", "Location (SINR)", GRAY)]


def validation_panel(axv, cv, al, pv, rows):
    """Held-out validation of the scaling fit: predicted (log-linear, fit without the all-data point) vs observed
    all-data AP for every eligible species, coloured by model; MAE log-linear / power law in a legend below."""
    axv.plot([0, 1], [0, 1], color=SEP, lw=.8, ls="--", zorder=1)
    for arm, title, mcol in FIT_PANELS:
        q = pv[pv.arm == arm]
        a_ = al[al.arm == arm]
        if not len(q) or missing_ks(cv, arm):
            continue
        axv.scatter(q.observed, q.pred_loglin, s=9, color=mcol, alpha=.85, zorder=3,
                    label=f"{SHORT4[arm]}{a_.mae_heldout_loglin.iloc[0]:.3f} / {a_.mae_heldout_power.iloc[0]:.3f}")
        rows += [dict(figure="a", panel="validation", arm=arm, species=r.species, n=r.n_heldout, ap=r.observed,
                      pred_loglin=r.pred_loglin, pred_power=r.pred_power,
                      mae_loglin=a_.mae_heldout_loglin.iloc[0], mae_power=a_.mae_heldout_power.iloc[0])
                 for r in q.itertuples()]
    axv.set(xlim=(0, .8), ylim=(0, .8), xticks=[0, .4, .8], yticks=[0, .4, .8])
    axv.set_xlabel("Observed all-data AP", fontsize=8)
    axv.set_ylabel("Predicted, log-linear", fontsize=8, labelpad=1)
    axv.set_title("Held-out validation\nof the log-linear fit", fontsize=8.5)
    axv.grid(color=GRID, lw=.6)
    axv.legend(frameon=False, loc="upper center", bbox_to_anchor=(.45, -.3), handletextpad=.1, borderaxespad=0,
               title="Held-out MAE, log-linear / power", prop=dict(family="DejaVu Sans Mono", size=5.3),
               title_fontsize=5.5, alignment="left")


def figureA_scaling_fits(S, sp, out):
    """Appendix: per-species scaling fits (top 5) for S2, PS, S2 + PS + location and SINR."""
    import t141_fit
    cv, src = fewshot_curves(S)
    al, pv = fit_inputs(S)
    panels = FIT_PANELS
    colors, markers = plt.get_cmap("tab20").colors, ("o", "s", "^", "v")
    species = sp.species.tolist()
    top5 = sp[sp.top5 == 1].species.tolist()
    xmax = max(4000.0, float(sp.mean_inner_train_positives.max()) * 1.35)
    fig = plt.figure(figsize=(7.1, 2.45))
    gs = fig.add_gridspec(1, 4, wspace=.12, left=.08, right=.99, top=.9, bottom=.2)
    axes = [fig.add_subplot(gs[0, i]) for i in range(4)]
    rows = []
    for ax, (arm, title, mcol) in zip(axes, panels):
        style_logx(ax, xmax, short=True)
        ax.set_title(title, fontsize=8.5)
        d = cv[cv.arm == arm]
        miss = missing_ks(cv, arm) if len(d) else KS
        if not len(d):
            ax.text(.5, .5, PENDING, transform=ax.transAxes, ha="center", color=ORANGE, style="italic")
            continue
        pending_note(ax, miss)
        # held-out fit (all-data point excluded), exactly the T141 validation fit: per-species log-linear and the
        # joint saturating power law over every species of the arm with >= 4 used points
        sp_pts = []
        for s in species:
            u = d[(d.species == s) & (d.used == 1)].sort_values("n")
            if u.n.nunique() >= 4:
                sp_pts.append((s, u.n.values, u.ap.values))
        can_fit = not miss and len(sp_pts) > 0
        if can_fit:
            alpha, c_v, d_v, _ = t141_fit.fit_power([x[:-1] for _, x, _ in sp_pts], [y[:-1] for _, _, y in sp_pts])
            idx = {s: i for i, (s, _, _) in enumerate(sp_pts)}
        for s in top5:
            i = species.index(s)
            col = colors[i]
            u = d[(d.species == s) & (d.used == 1)]
            kp, full = u[u.k.notna()].sort_values("n"), u[u.point == "all data"]
            ax.plot(kp.n, kp.ap, ls="none", color=col, marker=markers[i // 5], ms=3.5, alpha=.95)
            ax.scatter(full.n, full.ap, color=[col], marker="*", s=55, zorder=4, edgecolor="white", lw=.4)
            for _, q in pd.concat([kp, full]).iterrows():
                rows.append(dict(panel=arm, kind="observed", species=s, point=q.point, n=q.n, ap=q.ap))
            if can_fit and s in idx:
                _, x, y = sp_pts[idx[s]]
                b, a = np.polyfit(np.log(x[:-1]), y[:-1], 1)
                g1 = np.geomspace(x[0], x[-2], 30)
                g2 = np.geomspace(x[-2], x[-1], 20)
                ax.plot(g1, a + b * np.log(g1), color=col, lw=1.2)
                ax.plot(g2, a + b * np.log(g2), color=col, lw=1.2, ls="--")
                gp = np.geomspace(x[0], x[-1], 50)
                ax.plot(gp, c_v[idx[s]] - d_v[idx[s]] * gp ** (-alpha), color=col, lw=.7, ls=":", alpha=.55)
                ref = pv[(pv.arm == arm) & (pv.species == s)]
                if len(ref):  # the fit reproduces the T141 held-out predictions
                    assert abs(ref.pred_loglin.iloc[0] - (a + b * np.log(x[-1]))) < 1e-6, (arm, s)
                    assert abs(ref.pred_power.iloc[0] - (c_v[idx[s]] - d_v[idx[s]] * x[-1] ** (-alpha))) < 1e-4, (arm, s)
                rows += [dict(panel=arm, kind="loglin_fit", species=s, n=float(n_), ap=float(a + b * np.log(n_)))
                         for n_ in np.r_[g1, g2]]
                rows += [dict(panel=arm, kind="power_fit", species=s, n=float(n_),
                              ap=float(c_v[idx[s]] - d_v[idx[s]] * n_ ** (-alpha))) for n_ in gp]
        ax.set_ylim(0, 0.8)
    axes[0].set_ylabel("Average precision (AP)")
    fig.text(.535, .035, "Training examples of the species (log scale)", ha="center", fontsize=9)
    for ax in axes[1:]:
        ax.set_yticklabels([])
    top_h = [Line2D([], [], color=colors[species.index(s)], marker=markers[species.index(s) // 5], ls="none", ms=4,
                    label=NAMES[s]) for s in top5]
    top_h += [Line2D([], [], color=GRAY, lw=1.2, label="Log-linear fit (k ≤ 1000)"),
              Line2D([], [], color=GRAY, lw=1.2, ls="--", label="extrapolated"),
              Line2D([], [], color=GRAY, lw=.7, ls=":", alpha=.55, label="Saturating power law"),
              Line2D([], [], color=GRAY, marker="*", ls="none", ms=7, label="Measured all-data AP")]
    fig.legend(handles=top_h, loc="lower center", bbox_to_anchor=(.535, -.2), ncol=5, frameon=False, fontsize=7,
               handlelength=1.8, columnspacing=1.1)
    save(fig, out, "figureA_scaling_fits", pd.DataFrame(rows))
    return al


# ---------------------------------------------------------------- Figure 4 (supersampling)
FIG4_SUPERSAMPLING = [(None, "Random", TINT_GRAY),
        ("SINR", "Location only", GRAY),
        ("S2 TempCNN", "S2 only", GRAY),
        ("S2 TempCNN + SINR (late fusion)", "S2 +\nlocation", GRAY),
        ("Two-stage: S2+SINR top 500 -> GSV rerank", "S2 + location\ntop 500,\nGSV rerank", ORANGE),
        ("GSV BioCLIP+LoRA", "Street view\n(GSV)", BLUE)]
FIG4_SUPERSAMPLING_APPENDIX = ["GSV BioCLIP+LoRA", "GSV + S2 TempCNN + SINR (late fusion)", "Two-stage: S2+SINR top 500 -> GSV rerank",
                 "Two-stage: S2+SINR top 200 -> GSV rerank", "S2 TempCNN + SINR (late fusion)", "S2 TempCNN", "SINR"]


def figure4_supersampling(S, sp, out):
    """Annotations needed to collect 100 trees of a rare species at K = 25 (100 / precision@25), log y."""
    rk = S.bundle_csv("paper_items/4_t137_partA_ranking_summary.csv")
    n_rare = int(sp.tail_lt500.sum())
    if n_rare != 12:
        raise ValueError(f"expected 12 rare species, got {n_rare}")
    k25 = rk[rk.K == 25].set_index("ranker")
    rows = []
    for name, label, color in FIG4_SUPERSAMPLING:
        if name is None:
            v = float(k25.random_candidates_per_100.iloc[0])
            assert np.allclose(k25.random_candidates_per_100, v)
            prec = 100 / v
        else:
            v, prec = float(k25.loc[name, "candidates_per_100_positives"]), float(k25.loc[name, "precision"])
            assert abs(v - 100 / prec) < 1e-6 * v, name
        rows.append(dict(method=label.replace("\n", " "), ranker=name or "random", K=25, precision_at_25=prec,
                         annotations_per_100_trees=v, color=color))
    vals = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7.1, 3.0))
    x = np.arange(len(vals))
    ax.bar(x, vals.annotations_per_100_trees, .62, color=vals.color)
    for xi, v in zip(x, vals.annotations_per_100_trees):
        ax.text(xi, v * 1.12, f"{v:,.0f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_yscale("log")
    ax.set_ylim(100, 30000)
    ax.set_yticks([100, 1000, 10000], ["100", "1,000", "10,000"])
    ax.minorticks_off()
    ax.set_xticks(x, [f[1] for f in FIG4_SUPERSAMPLING], fontsize=7.5)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Annotations (log scale)")
    ax.grid(axis="y", color=GRID, lw=.6)
    ax.set_axisbelow(True)
    ratio = vals.annotations_per_100_trees.iloc[0] / vals.annotations_per_100_trees.iloc[-1]
    ax.text(x[-1], vals.annotations_per_100_trees.iloc[-1] * 2.0, f"~{int(ratio)}x fewer\nthan random", ha="center",
            va="bottom", fontsize=7.5, color=BLUE, fontweight="bold")
    ax.set_title("Annotations needed to collect 100 trees of a rare species", fontsize=10)
    fig.text(.5, -.09, f"{n_rare} rare species (< 500 labelled pixels); top 25 ranked candidates per species; 10 km blocked CV.",
             ha="center", fontsize=6.5, color=GRAY)
    save(fig, out, "figure4_supersampling", vals)
    # appendix table: every ranker, K = 25/50/100/200
    app = rk[rk.ranker.isin(FIG4_SUPERSAMPLING_APPENDIX)].copy()
    app["ranker"] = pd.Categorical(app.ranker, FIG4_SUPERSAMPLING_APPENDIX, ordered=True)
    app = app.sort_values(["ranker", "K"])
    app.to_csv(out / "tableA_supersampling.csv", index=False)
    lines = ["\\begin{table}[t]", "\\centering", "\\scriptsize", "\\begin{tabular}{lrrrr}", "\\toprule",
             "Ranking & $K$ & Precision@$K$ & Annotations per 100 trees & Enrichment \\\\", "\\midrule"]
    for name, g in app.groupby("ranker", observed=True, sort=False):
        for i, r in enumerate(g.itertuples()):
            lines.append(f"{tex_escape(name) if i == 0 else ''} & {r.K} & {r.precision:.3f} & "
                         f"{r.candidates_per_100_positives:,.0f} & {r.enrichment:.1f} \\\\".replace(",", "{,}"))
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    lines += ["\\end{tabular}",
              f"\\caption{{Supersampling simulation for the {n_rare} rare species: precision of the top $K$ "
              f"candidates per species, annotations needed per 100 trees (random: "
              + f"{float(app.random_candidates_per_100.iloc[0]):,.0f}".replace(",", "{,}") + "), and enrichment over random.}",
              "\\label{tab:app-supersampling}", "\\end{table}"]
    (out / "tableA_supersampling.tex").write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------- tables
SECTIONS = [("Ground-level imagery", ["gsv_lora", "gsv_clip_lora", "gsv_vit_b16_lora", "gsv_resnet50"]),
            ("Overhead VHR imagery", ["skysat_lora", "skysat_clip_lora", "skysat_vit_b16_lora", "skysat_resnet50"]),
            ("Satellite time series", ["s2_tcnn", "auto_crossfit", "auto_zeroshot", "s2_mlp", "s2_xgb",
                                       "s1_tcnn", "s1_mlp", "s1_xgb", "ps_tcnn", "ps_mlp", "ps_xgb",
                                       "s12_tcnn", "s12_mlp", "s12_xgb", "s12ps_tcnn", "s12ps_mlp", "s12ps_xgb"]),
            ("Geospatial embeddings", ["ae_mlp", "ae_xgb", "presto_mlp", "presto_xgb", "tessera_mlp", "tessera_xgb"]),
            ("Location", ["lsinr", "lnet"]),
            ("Fusion with location", ["late:S2+SINR", "late:S2+S1+PS+SINR", "late:S2+S1+PS+AE+Presto+Tessera+GSV+SkySat+SINR"]),
            ("Reference", ["chance"])]
PLACEHOLDER = {"skysat_clip_lora": ("SkySat RGB", "CLIP ViT-L/14 + LoRA"),
               "skysat_vit_b16_lora": ("SkySat RGB", "ViT-B/16 (ImageNet) + LoRA"),
               "skysat_resnet50": ("SkySat RGB", "ResNet-50 (ImageNet)")}
INPUT_TEX = {"Street view (GSV)": "Street view (GSV)", "SkySat RGB": "SkySat (0.5\\,m RGB)",
             "Sentinel-1 + Sentinel-2 + PlanetScope + location": "S1 + S2 + PS + location",
             "All inputs + location": "All inputs + location\\textsuperscript{\\ddag}"}
METRICS = [("macro_ap_all19", "AP (19)"), ("macro_ap_top5", "AP (top 5)"), ("macro_auroc_all19", "AUROC (19)"),
           ("macro_auroc_top5", "AUROC (top 5)"), ("top1_acc_all", "Top-1 (19)"), ("top1_acc_top5px", "Top-1 (top 5)")]
SKYSAT_BASELINES = [("logreg_bioclip", "Frozen BioCLIP-2 + logistic regression"),
                    ("logreg_resnet50", "Frozen ResNet-50 + logistic regression"),
                    ("xgb_stats", "XGBoost on crop statistics")]


def tex_escape(s):
    return s.replace("&", "\\&").replace("%", "\\%").replace("_", "\\_")


def table1(S, out):
    mm = S.perseed_csv("t143_perseed_main_metrics.csv").set_index("key")
    sky = S.bundle_csv("tables/skysat_check_results.csv").set_index("method")
    lines, csv_rows = [], []
    colspec = "ll" + "c" * len(METRICS)
    lines += ["\\begin{table*}[t]", "\\centering", "\\scriptsize", "\\setlength{\\tabcolsep}{3.5pt}",
              f"\\begin{{tabular}}{{{colspec}}}", "\\toprule",
              "Input & Model & " + " & ".join(m[1] for m in METRICS) + " \\\\", "\\midrule"]
    pending = []
    for sec, keys in SECTIONS:
        lines.append(f"\\multicolumn{{{2 + len(METRICS)}}}{{l}}{{\\textit{{{sec}}}}} \\\\")
        present = [k for k in keys if k in mm.index]
        best = {}
        for inp, grp in mm.loc[present].groupby("input", sort=False):
            if len(grp) < 2 or inp == "Reference":
                continue
            for m, _ in METRICS:
                if grp[m].notna().any():
                    best[(inp, m)] = grp[m].idxmax()
        prev_inp = None
        for k in keys:
            if k not in mm.index:
                if k in PLACEHOLDER:
                    inp, model = PLACEHOLDER[k]
                    pending.append(k)
                    lines.append(f"{'' if inp == prev_inp else INPUT_TEX.get(inp, inp)} & {model} & "
                                 f"\\multicolumn{{{len(METRICS)}}}{{c}}{{\\textit{{pending (T145)}}}} \\\\")
                    csv_rows.append(dict(section=sec, key=k, input=inp, model=model, status="pending T145"))
                    prev_inp = inp
                    continue
                raise ValueError(f"row {k} missing from the per-seed table")
            r = mm.loc[k]
            inp, model = r.input, r.model
            dag = "\\textsuperscript{\\dag}" if k.startswith("auto_") else ""
            if k.startswith("auto_"):
                model = {"auto_crossfit": "TempCNN on GSV-model labels",
                         "auto_zeroshot": "TempCNN on zero-shot BioCLIP-2 labels"}[k]
            cells = []
            for m, _ in METRICS:
                v, sd = r[m], r.get(f"{m}_sd", np.nan)
                if pd.isna(v):
                    cells.append("--")
                    continue
                txt = f"{v:.3f}" if (k == "chance" or pd.isna(sd)) else f"{v:.3f}\\,$\\pm$\\,{sd:.3f}"
                if best.get((inp, m)) == k:
                    txt = f"\\textbf{{{txt}}}"
                cells.append(txt)
            show_inp = "" if inp == prev_inp else INPUT_TEX.get(inp, tex_escape(inp))
            lines.append(f"{show_inp} & {tex_escape(model)}{dag} & " + " & ".join(cells) + " \\\\")
            csv_rows.append(dict(section=sec, key=k, input=inp, model=model, status="ok",
                                 **{m: r[m] for m, _ in METRICS}, **{f"{m}_sd": r.get(f"{m}_sd", np.nan) for m, _ in METRICS}))
            prev_inp = inp
        if sec == "Overhead VHR imagery":
            lines.append(f"\\multicolumn{{{2 + len(METRICS)}}}{{l}}{{\\quad SkySat bug-check baselines (seed 42)}} \\\\")
            for key, label in SKYSAT_BASELINES:
                v = sky.loc[key, "ap_all"]
                lines.append(f" & {label} & {v:.3f} & -- & -- & -- & -- & -- \\\\")
                csv_rows.append(dict(section=sec, key=f"skysat_check:{key}", input="SkySat RGB", model=label,
                                     status="seed 42 only", macro_ap_all19=v))
        lines.append("\\midrule" if sec != "Reference" else "\\bottomrule")
    lines += ["\\end{tabular}",
              "\\caption{Species classification across inputs and models (10\\,km blocked cross-validation, "
              "out-of-fold predictions on all 17{,}671 pixels). Values are the mean $\\pm$ SD over $n=3$ model seeds "
              "(42/43/44) of the per-seed score; $\\pm$ is training (seed) variation, not sampling uncertainty "
              "(location-group bootstrap intervals in Appendix). AP = average precision (area under the "
              "precision--recall curve), averaged over species (19 or the 5 most common). Top-1 accuracy: a pixel is "
              "correct if the highest-scoring species is its labelled species; chance always predicts "
              "\\textit{Azadirachta indica}. MLP top-1 accuracy is low because its per-species scores come from "
              "independent models and are not comparable across species. "
              "\\textsuperscript{\\dag}Sentinel-2 TempCNN trained on labels predicted from street view (cross-fitted "
              "BioCLIP-2 LoRA model, or zero-shot BioCLIP-2) instead of human labels; tested on human labels. "
              "\\textsuperscript{\\ddag}Late fusion of S2, S1 and PlanetScope TempCNN, AlphaEarth, Presto and TESSERA "
              "XGBoost, GSV and SkySat BioCLIP-2 LoRA, and SINR. SkySat bug-check baselines: seed 42 only. "
              "Bold: best model per input and metric.}",
              "\\label{tab:main}", "\\end{table*}"]
    (out / "table1_main.tex").write_text("\n".join(lines) + "\n")
    pd.DataFrame(csv_rows).to_csv(out / "table1_main.csv", index=False)
    return mm, pending


T2_MODELS = [("Street view (GSV): BioCLIP-2 ViT-L/14 + LoRA", "GSV\\\\BioCLIP-2"),
             ("Sentinel-2: TempCNN", "S2\\\\TempCNN"),
             ("Sentinel-2: TempCNN, GSV-model labels", "S2 TempCNN\\\\GSV labels"),
             ("Sentinel-1: TempCNN", "S1\\\\TempCNN"),
             ("PlanetScope: TempCNN", "PS\\\\TempCNN"),
             ("S1 + S2 + PS: TempCNN", "S1+S2+PS\\\\TempCNN"),
             ("Location: SINR", "SINR\\\\location"),
             ("Sentinel-1 + Sentinel-2 + PlanetScope + location: TempCNN per sensor + SINR (late fusion)",
              "S1+S2+PS\\\\+ SINR")]


def _cell(v, sd, bold):
    t = f"{v:.3f}".lstrip("0") if v < 1 else f"{v:.2f}"
    t = f"{t}{{\\tiny$\\pm${sd:.3f}}}".replace("{\\tiny$\\pm$0.", "{\\tiny$\\pm$.")
    return f"\\textbf{{{t}}}" if bold else t


def table2(S, sp, out):
    ap = S.perseed_csv("t143_perseed_per_species_ap.csv").set_index("species")
    rc = S.perseed_csv("t143_perseed_per_species_top1_recall.csv").set_index("species")
    for m, _ in T2_MODELS:
        assert m in ap.columns and m in rc.columns, m
    top5 = set(sp[sp.top5 == 1].species)
    order = sp.species.tolist()
    head = lambda t: f"\\makecell{{{t}}}"  # noqa: E731
    n = len(T2_MODELS)
    lines = ["\\begin{table*}[p]", "\\centering", "\\tiny", "\\setlength{\\tabcolsep}{2pt}",
             "\\begin{sideways}\\begin{minipage}{\\textheight}\\centering",
             f"\\begin{{tabular}}{{lrrr|{'c' * n}|{'c' * n}}}", "\\toprule",
             f"& & & & \\multicolumn{{{n}}}{{c|}}{{Average precision}} & \\multicolumn{{{n}}}{{c}}{{Top-1 recall}} \\\\",
             "Species & Pixels & Share & Chance & " + " & ".join(head(h) for _, h in T2_MODELS) * 1 + " & "
             + " & ".join(head(h) for _, h in T2_MODELS) + " \\\\", "\\midrule"]
    rows = []
    for s in order:
        r = sp[sp.species == s].iloc[0]
        cells = []
        for tab in (ap, rc):
            vals = {m: tab.loc[s, m] for m, _ in T2_MODELS}
            nongsv = [m for m, _ in T2_MODELS[1:]]
            bm = max(nongsv, key=lambda m: vals[m])
            cells += [_cell(vals[m], tab.loc[s, f"{m} (sd)"], m == bm) for m, _ in T2_MODELS]
            rows += [dict(species=s, table="ap" if tab is ap else "top1_recall", model=m, mean=vals[m],
                          sd=tab.loc[s, f"{m} (sd)"], bold=int(m == bm)) for m, _ in T2_MODELS]
        star = "$^{\\star}$" if s in top5 else ""
        chance = f"{r.prevalence:.3f}".lstrip("0")
        lines.append(f"\\textit{{{s}}}{star} & {int(r.positives):,} & {100 * r.prevalence:.1f}\\% & {chance} & "
                     + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}",
              "\\caption{Per-species results (10\\,km blocked cross-validation, out-of-fold, all 17{,}671 pixels; "
              "mean{\\tiny$\\pm$SD} over 3 model seeds). Species sorted by labelled pixels; $^{\\star}$ the five most "
              "common. Chance = prevalence, the chance level of both AP and top-1 recall. Top-1 recall: share of the "
              "species' pixels for which it is the highest-scoring species. Bold: best non-GSV model per species "
              "within each group. S2 TempCNN, GSV labels: trained on cross-fitted street-view predictions.}",
              "\\label{tab:per-species}", "\\end{minipage}\\end{sideways}", "\\end{table*}"]
    (out / "table2_per_species.tex").write_text("\n".join(lines) + "\n")
    pd.DataFrame(rows).to_csv(out / "table2_per_species.csv", index=False)


def table_appendix_per_species(S, sp, out):
    for metric, fname in (("AP", "t143_perseed_per_species_ap.csv"), ("AUROC", "t143_perseed_per_species_auroc.csv")):
        t = S.perseed_csv(fname).set_index("species")
        models = [c for c in t.columns if c not in ("positives", "share_of_pixels", "chance") and not c.endswith("(sd)")]
        order = sp.species.tolist()
        lines = ["\\begin{table*}[p]", "\\centering", "\\tiny", "\\setlength{\\tabcolsep}{1.5pt}",
                 "\\begin{sideways}\\begin{minipage}{\\textheight}\\centering",
                 f"\\begin{{tabular}}{{l{'c' * len(order)}}}", "\\toprule",
                 "Model & " + " & ".join(f"\\rotatebox{{90}}{{{NAMES[s]}}}" for s in order) + " \\\\", "\\midrule"]
        for m in models:
            lines.append(tex_escape(m) + " & " + " & ".join(f"{t.loc[s, m]:.2f}".lstrip("0") for s in order) + " \\\\")
        lines += ["\\bottomrule", "\\end{tabular}",
                  f"\\caption{{Per-species {metric} of every Table~\\ref{{tab:main}} model (mean over 3 model seeds; "
                  "SDs in the released CSV). Species sorted by labelled pixels.}",
                  f"\\label{{tab:app-per-species-{metric.lower()}}}", "\\end{minipage}\\end{sideways}", "\\end{table*}"]
        (out / f"tableA_per_species_{metric.lower()}.tex").write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------- numbers.tex
DIG = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four", "5": "Five", "6": "Six", "7": "Seven",
       "8": "Eight", "9": "Nine"}


def macro_name(*parts):
    out = ""
    for p in parts:
        for tok in str(p).replace("+", " plus ").replace(":", " ").replace("_", " ").replace("-", " ").replace("/", " ").split():
            tok = "".join(DIG.get(ch, ch) for ch in tok if ch.isalnum())
            out += tok[:1].upper() + tok[1:]
    return out


def numbers(S, sp, mm, al, out):
    N = []

    def add(name, value, fmt, source):
        N.append(dict(macro=name, value=value, text=fmt.format(value) if not isinstance(value, str) else value,
                      source=source))
    add("nPixels", 17671, "{:,}", "bundle 1"); add("nSpecies", len(sp), "{:d}", "bundle item 1")
    add("nPositivePixels", int(sp.positives.sum()), "{:,}", "bundle item 1")
    add("nOtherSpeciesPixels", 17671 - int(sp.positives.sum()), "{:,}", "bundle item 1")
    add("topFiveSharePct", 100 * sp[sp.top5 == 1].positives.sum() / sp.positives.sum(), "{:.0f}", "bundle item 1")
    add("rarestPositives", int(sp.positives.min()), "{:d}", "bundle item 1")
    add("nRareSpecies", int(sp.tail_lt500.sum()), "{:d}", "bundle item 1")
    add("rareFourteenChance", float(np.median(sp[sp.top5 == 0].prevalence)), "{:.3f}", "bundle item 1")
    for k, r in mm.iterrows():
        for m, _ in METRICS:
            if pd.notna(r[m]):
                add(macro_name(k, m), r[m], "{:.3f}", "per-seed T143 mean")
                if pd.notna(r.get(f"{m}_sd", np.nan)) and k != "chance":
                    add(macro_name(k, m, "sd"), r[f"{m}_sd"], "{:.3f}", "per-seed T143 SD")
    cv, _ = fewshot_curves(S)
    for arm in cv.arm.unique():
        d = cv[cv.arm == arm]
        for k in sorted(d.k.dropna().unique()):
            # macro over all 19 species at the requested budget (capped species contribute their repeated point)
            add(macro_name("fewshot", arm, "k", int(k)), d[d.k == k].ap.mean(), "{:.3f}", "fewshot curves")
        add(macro_name("fewshot", arm, "alldata"), d[d.point == "all data"].ap.mean(), "{:.3f}", "fewshot curves")
        band, n_imp, n_sl, _ = rare_summary(d, sp[sp.top5 == 0].species.tolist())
        if band and band[0][0] == 1 and band[-1][0] == 100:
            add(macro_name("rare", arm, "n improve"), n_imp, "{:d}", "appendix figure A (rare species)")
            add(macro_name("rare", arm, "n species"), n_sl, "{:d}", "appendix figure A (rare species)")
            add(macro_name("rare", arm, "median k", 1), band[0][2], "{:.3f}", "appendix figure A (rare species)")
            add(macro_name("rare", arm, "median k", 100), band[-1][2], "{:.3f}", "appendix figure A (rare species)")
    for r in al.itertuples():
        add(macro_name("mae", r.arm, "loglin"), r.mae_heldout_loglin, "{:.3f}", "T141/T146 fit")
        add(macro_name("mae", r.arm, "power"), r.mae_heldout_power, "{:.3f}", "T141/T146 fit")
        add(macro_name("alpha", r.arm), r.alpha, "{:.2f}", "T141/T146 fit")
    rk = S.bundle_csv("paper_items/4_t137_partA_ranking_summary.csv")
    for name, short in (("GSV BioCLIP+LoRA", "gsv"), ("Two-stage: S2+SINR top 500 -> GSV rerank", "twostage"),
                        ("GSV + S2 TempCNN + SINR (late fusion)", "gsvstwoloc"), ("S2 TempCNN", "stwo"),
                        ("SINR", "sinr"), ("S2 TempCNN + SINR (late fusion)", "stwoloc")):
        for K in (25, 100):
            r = rk[(rk.ranker == name) & (rk.K == K)].iloc[0]
            add(macro_name("supersamp", short, "K", K, "enrichment"), r.enrichment, "{:.1f}", "bundle item 4")
            add(macro_name("supersamp", short, "K", K, "per hundred"), r.candidates_per_100_positives, "{:,.0f}", "bundle item 4")
    add("supersampRandomPerHundred", rk.random_candidates_per_100.iloc[0], "{:,.0f}", "bundle item 4")
    lq = S.bundle_csv("paper_items/5_t140_label_quality.csv")
    add("labelTopOneZeroShotPct", 100 * lq[lq.row.str.contains("zero-shot")].top1_accuracy_core19.mean(), "{:.0f}", "bundle item 5")
    add("labelTopOneCrossfitPct", 100 * lq[lq.row.str.contains("cross-fitted")].top1_accuracy_core19.mean(), "{:.0f}", "bundle item 5")
    df = pd.DataFrame(N)
    assert df.macro.is_unique, df.macro[df.macro.duplicated()].tolist()
    df.to_csv(out / "numbers.csv", index=False)
    lines = ["% Generated by figures/make_paper_figures.py (B028 T147). Do not edit by hand.",
             f"% Bundle {S.bundle.name}; staged sources in SOURCES.csv."]
    lines += [f"\\newcommand{{\\{r.macro}}}{{{r.text.replace(',', '{,}')}}}" for r in df.itertuples()]
    (out / "numbers.tex").write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default=str(DEFAULT_BUNDLE))
    ap.add_argument("--perseed", default=str(DEFAULT_PERSEED))
    ap.add_argument("--out", default=str(REPO / "figures" / "out"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    S = Sources(a.bundle, a.perseed, out)
    sp = species_by_support(S)
    src = figure3(S, sp, out, "a")
    figure3(S, sp, out, "b")
    al = figureA_scaling_fits(S, sp, out)
    figure4_supersampling(S, sp, out)
    mm, pending = table1(S, out)
    table2(S, sp, out)
    table_appendix_per_species(S, sp, out)
    numbers(S, sp, mm, al, out)
    S.write_log()
    status = dict(bundle=S.bundle.name, fewshot_arm_sources=src, table1_pending_rows=pending,
                  fewshot_missing_k={a_: missing_ks(fewshot_curves(S)[0], a_) for a_ in
                                     ["ae_xgb", "tessera_xgb", "s2_tcnn+ps_tcnn+lsinr"]})
    json.dump(status, open(out / "STATUS.json", "w"), indent=1)
    print(json.dumps(status, indent=1))


if __name__ == "__main__":
    main()

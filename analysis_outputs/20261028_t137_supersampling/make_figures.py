"""T137 figures from the committed CSVs in this directory (run in the B028 container: python make_figures.py)."""
import pandas as pd, numpy as np
import matplotlib, matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
COL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7"]  # dataviz default slots 1-7
ORDER = ["GSV + S2 TempCNN + SINR (late fusion)", "GSV BioCLIP+LoRA", "Two-stage: S2+SINR top 500 -> GSV rerank",
         "Two-stage: S2+SINR top 200 -> GSV rerank", "S2 TempCNN + SINR (late fusion)", "S2 TempCNN", "SINR"]
a = pd.read_csv("parta_final.csv")
b = pd.read_csv("partb_s42-44.csv")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5), gridspec_kw=dict(width_ratios=[3, 2]))
for nm, c in zip(ORDER, COL):
    s = a[a.ranker == nm].sort_values("K")
    ax1.plot(s.K, s.enrichment, color=c, lw=2, marker="o", ms=6, label=nm)
ax1.axhline(1, color="#52514e", ls="--", lw=1.2)
ax1.text(205, 1.6, "random = 1", fontsize=8, color="#52514e", ha="right")
ax1.set_xscale("log"); ax1.set_xticks([25, 50, 100, 200], ["25", "50", "100", "200"]); ax1.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax1.set_xlabel("K pixels annotated per species and fold"); ax1.set_ylabel("Enrichment (precision@K / prevalence)")
ax1.set_title("Part A: tail-species ranking (FINAL view, 12 tail species)", fontsize=10)
ax1.legend(frameon=False, fontsize=7.5, loc="upper right"); ax1.spines[["top", "right"]].set_visible(False)
ax1.grid(axis="y", color="#e6e5e1", lw=0.8)
f = b[b.model == "fused"].copy()
f["group"] = f.condition.str.replace(r"_d\d", "", regex=True)
g = f.groupby("group", sort=False).tail_macro_ap.agg(["mean", "min", "max"]).reindex(
    ["seed", "random500", "ranked500", "random1000", "ranked1000", "allG"])
x = np.arange(len(g))
ax2.bar(x, g["mean"], 0.6, color=["#b8b7b2", "#86b6ef", "#2a78d6", "#86b6ef", "#2a78d6", "#52514e"])
ax2.errorbar(x[[1, 3]], g["mean"].values[[1, 3]], yerr=[g["mean"].values[[1, 3]] - g["min"].values[[1, 3]], g["max"].values[[1, 3]] - g["mean"].values[[1, 3]]],
             fmt="none", ecolor="#0b0b0b", capsize=4, lw=1)
for xi, v in zip(x, g["mean"]):
    ax2.text(xi, v + 0.001, f"{v:.3f}", ha="center", fontsize=8)
ax2.set_xticks(x, ["seed only", "+500\nrandom", "+500\nranked", "+1000\nrandom", "+1000\nranked", "+all G\n(~3,500)"], fontsize=8)
ax2.set_ylabel("Tail macro AP (12 species), S2+SINR fusion"); ax2.set_ylim(0, 0.085)
ax2.set_title("Part B: retraining (3 seeds; random = mean, bars = range of 3 draws)", fontsize=10)
ax2.spines[["top", "right"]].set_visible(False); ax2.grid(axis="y", color="#e6e5e1", lw=0.8); ax2.set_axisbelow(True)
fig.tight_layout(); fig.savefig("t137_figure.png", dpi=150)

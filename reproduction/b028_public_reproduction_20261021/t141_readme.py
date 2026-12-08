"""Write analysis_outputs/20261029_t141_scaling_law/README.md from the fit CSVs (T141, all arms incl. GSV)."""
import csv, json, sys
from pathlib import Path

d = Path(sys.argv[1])
a = list(csv.DictReader(open(d / "alpha_and_validation.csv")))
m = json.load(open(d / "meta.json"))
f = lambda x: f"{float(x):.3f}"  # noqa: E731
L = ["# T141 half-decade few-shot grid + scaling-law fit - ALL arms incl. GSV (2026-10-29)", "",
     "Declared (T141) before running; generated automatically by the dependency-chained `t141_finalize` stage "
     "(`t141_fewshot_grid.py fit`, then `t141_readme.py`). CPU-arm results and caveats: `../20261029_t141_scaling_law_cpu_arms/README.md`. "
     f"Arms: {', '.join(m['arms'])}; k = {m['ks']} + all data; shot seeds {m['shots']}; flagged (capped) points: {m['flagged_points']}.", "",
     "| Arm | Species fitted | Shared alpha [95% CI] | Held-out MAE log-linear | Held-out MAE power law | log - power [95% CI] |",
     "|---|---|---|---|---|---|"]
for r in a:
    L.append(f"| {r['arm']} | {r['n_species']} | {f(r['alpha'])} [{f(r['alpha_ci_lo'])}, {f(r['alpha_ci_hi'])}] | {f(r['mae_heldout_loglin'])} | "
             f"{f(r['mae_heldout_power'])} | {float(r['mae_gap_loglin_minus_power']):+.3f} [{float(r['gap_ci_lo']):+.3f}, {float(r['gap_ci_hi']):+.3f}] |")
L += ["", "Files: curves_per_species.csv (8 points + flags), curves_per_shot_seed.csv, fit_table.csv (ceilings with bootstrap CIs), "
      "alpha_and_validation.csv, predicted_vs_observed_heldout.csv, fitted_curves_grid.csv, meta.json.",
      "Interpretation to be written by the authors (PLACEHOLDER); numbers above are copied from alpha_and_validation.csv."]
open(d / "README.md", "w").write("\n".join(L) + "\n")

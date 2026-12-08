"""B029 T133d D3 placement variants (validation only): crown-footprint (main fix) and canopy-snapped (loose upper
bound) 3x3 cell choices vs the centre pixel, for XGBoost and the no-class-weight TempCNN (mean of 3 seeds).

Usage: t133d_eval_placement.py OUT_DIR [--n-boot 1000]

Writes d3_placement_headline.csv (the t133d_eval headline table, (a)-(c), restricted to the placement arms and their
centre references) and d3_placement_vs_centre.csv (variant minus centre on identical rows, S2-only and S2 + location
late fusion with the coordinates model and with SINR target-only; paired location-group bootstrap).
"""
import argparse, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import t133d_common as C
from t133d_eval import load_preds, headline

# (variant, centre reference); the dt centre TempCNN is tempcnn_nocw_dt (3x3 centre == Stage 1 f4, deterministic ties)
PAIRS = [("s2wcrowndt__xgb", "s2wcentredt__xgb"), ("s2wsnapdt__xgb", "s2wcentredt__xgb"),
         ("tempcnn_nocw_s2wcrowndt", "tempcnn_nocw_dt"), ("tempcnn_nocw_s2wsnapdt", "tempcnn_nocw_dt")]
LOCS = {"xgb": "loc__xgb", "neural": "locnet_nocw"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    va, lab = C.split("val"), C.labels()
    Y = C.Y(va, lab)
    preds, fam, sinr, has = load_preds(va, lab)
    keep = {n for p in PAIRS for n in p} | {f"{n}_loc" if "__" not in n else n.replace("__", "_loc__") for p in PAIRS for n in p}
    keep |= set(LOCS.values())
    sub = {k: v for k, v in preds.items() if k in keep}
    headline(va, Y, sub, fam, sinr, has, a.n_boot).to_csv(f"{a.out}/d3_placement_headline.csv", index=False)
    g = va.loc_group.values
    rows = []
    for var, ref in PAIRS:
        loc = preds[LOCS[fam[var]]]
        r = C.cluster_bootstrap_delta(Y, preds[var], preds[ref], g, a.n_boot)
        rows.append(dict(variant=var, centre=ref, comparison="S2-only", **r))
        fv, _ = C.crossfit_late_fusion(Y, preds[var], loc, g)
        fr, _ = C.crossfit_late_fusion(Y, preds[ref], loc, g)
        rows.append(dict(variant=var, centre=ref, comparison="late fusion with coords model",
                         **C.cluster_bootstrap_delta(Y, fv, fr, g, a.n_boot)))
        fv, _ = C.crossfit_late_fusion(Y[has], preds[var][has], sinr[has], g[has])
        fr, _ = C.crossfit_late_fusion(Y[has], preds[ref][has], sinr[has], g[has])
        rows.append(dict(variant=var, centre=ref, comparison="late fusion with SINR target-only",
                         **C.cluster_bootstrap_delta(Y[has], fv, fr, g[has], a.n_boot)))
        print(rows[-3:], flush=True)
    pd.DataFrame(rows).to_csv(f"{a.out}/d3_placement_vs_centre.csv", index=False)


if __name__ == "__main__":
    main()

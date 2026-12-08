"""B029 T133d D3: semi-monthly (f4) features from the 3x3 S2 window export (export_s2_raw.py --window 3).

Usage: t133d_featurize_3x3.py EXPORT_DIR OUT_DIR [--workers N] [--check-f4 NPZ]

Every one of the 9 cells is featurized exactly like a pixel by t133_featurize.new_features (f4_semimonth: Cloud
Score+-clear obs cs_cdf >= 0.6 of that cell, one row per datatake, semi-monthly medians of 10 bands + NDVI, gaps
interpolated, observed-bin mask). Variants (npz: pixel_ids, series (N, 48, C), xgb = flattened):
  s2w_centre   cell r1c1 (= the release pixel; regression-checked against the Stage 1 f4 features)
  s2w_mean     per bin, mean of the cells observed in that bin (then interpolated), mask = any cell observed
  s2w_maxndvi  the cell with the highest mean NDVI over its observed bins (no labels involved)
  s2w_all9     the 9 cells' series as channels (48 x 9*12)
ndvi_contrast.csv: centre mean NDVI minus the mean of the 8 neighbours' mean NDVI (observed bins only) - for D2.
"""
import argparse, glob, json, os, sys
from multiprocessing import Pool
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import t133_featurize as F

CELLS = [(i, j) for i in range(3) for j in range(3)]
EE = {b: "B" + b[1:].lstrip("0") for b in F.NEW_BANDS}  # B02 -> B2


def interp(M, obs):
    return F.interp_fill(M, obs)


def one(path):
    pid = os.path.basename(path).replace(".csv.gz", "")
    d = pd.read_csv(path)
    series, ndvi_mean = [], []
    for i, j in CELLS:
        s = f"_r{i}c{j}"
        fr = pd.DataFrame({"acquired_utc": d.acquired_utc, "datatake": d.DATATAKE_IDENTIFIER, "cs_cdf": d["cs_cdf" + s],
                           "sys_index": d.sys_index,
                           **{f"harmonized_{b}": d[EE[b] + s] for b in F.NEW_BANDS}})
        fr["no_data"] = d[[EE[b] + s for b in F.NEW_BANDS] + ["B1" + s, "B9" + s]].isna().all(axis=1)
        _, out, _ = F.new_features((pid, fr))
        S = out["f4_semimonth"]  # (48, 12): 11 values + observed mask
        series.append(S)
        obs = S[:, -1] > 0
        ndvi_mean.append(S[obs, 10].mean() if obs.any() else np.nan)
    A = np.stack(series)  # (9, 48, 12)
    obs = A[:, :, -1] > 0
    cnt = obs.sum(0)
    M = np.full((48, 11), np.nan)
    has = cnt > 0
    M[has] = (A[:, has, :11] * obs[:, has, None]).sum(0) / cnt[has, None]
    mean_s = np.column_stack([interp(M, has), has.astype(float)])
    nm = np.array(ndvi_mean)
    best = int(np.nanargmax(nm)) if np.isfinite(nm).any() else 4
    contrast = nm[4] - np.nanmean(np.delete(nm, 4)) if np.isfinite(nm[4]) else np.nan
    return pid, A[4], mean_s, A[best], A.transpose(1, 0, 2).reshape(48, -1), dict(
        pixel_id=pid, ndvi_centre=nm[4], ndvi_neighbours=np.nanmean(np.delete(nm, 4)), ndvi_contrast=contrast,
        maxndvi_cell=f"r{CELLS[best][0]}c{CELLS[best][1]}", cells_observed=int(np.isfinite(nm).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("export"); ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--check-f4", default="")
    ap.add_argument("--deterministic-ties", action="store_true")
    a = ap.parse_args()
    F.DETERMINISTIC_TIES = a.deterministic_ties
    os.makedirs(a.out, exist_ok=True)
    files = sorted(glob.glob(f"{a.export}/pixels/*.csv.gz"))
    with Pool(a.workers) as p:
        res = p.map(one, files, chunksize=16)
    pids = np.array([r[0] for r in res])
    meta = dict(n=len(pids))
    for k, name in enumerate(["s2w_centre", "s2w_mean", "s2w_maxndvi", "s2w_all9"], start=1):
        S = np.stack([r[k] for r in res]).astype(np.float32)
        np.savez_compressed(f"{a.out}/{name}.npz", pixel_ids=pids, series=S, xgb=S.reshape(len(pids), -1))
        meta[name] = list(S.shape)
    st = pd.DataFrame([r[5] for r in res])
    st.to_csv(f"{a.out}/ndvi_contrast.csv", index=False)
    meta["maxndvi_cell_counts"] = st.maxndvi_cell.value_counts().to_dict()
    meta["ndvi_contrast"] = st.ndvi_contrast.describe().round(4).to_dict()
    if a.check_f4:
        z = np.load(a.check_f4, allow_pickle=True)
        row = {str(p): i for i, p in enumerate(z["pixel_ids"])}
        ref = z["series"][[row[p] for p in pids]]
        c = np.load(f"{a.out}/s2w_centre.npz")["series"]
        diff = np.abs(ref - c).reshape(len(pids), -1).max(1)
        meta["centre_vs_stage1_f4"] = dict(identical=int((diff == 0).sum()), within_1e6=int((diff < 1e-6).sum()),
                                           max_abs=float(diff.max()), n=len(pids),
                                           worst=[str(x) for x in pids[np.argsort(-diff)[:5]]])
    json.dump(meta, open(f"{a.out}/featurize_meta.json", "w"), indent=1, default=str)
    print(json.dumps(meta, indent=1, default=str))


if __name__ == "__main__":
    main()

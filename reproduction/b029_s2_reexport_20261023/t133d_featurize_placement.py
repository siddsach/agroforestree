"""B029 T133d D3 placement variants from the deterministic 3x3 features (s2_3x3_features_dt/s2w_all9.npz).

Usage: t133d_featurize_placement.py OUT_DIR

Cell (i, j) of the window = row i from north (i = dy + 1), column j from west (j = dx + 1) on the image's 10 m grid
(verified against direct samples at +-10 m in UTM). Seed-42 train + val pixels only.
  s2w_crown    MAIN placement fix: per semi-monthly bin, mean of the observed cells weighted by the area of the cell
               covered by the pixel's detected crown box(es) (public tree_metadata.csv tree_bbox, projected to the pixel's
               UTM zone; cells are 10 m squares around the pixel centre +-10 m). Mask = any weighted cell observed.
               Pixels whose crowns lie inside the centre cell get exactly the centre series; no bbox -> centre.
  s2w_snap     LOOSE UPPER BOUND: the series of the 3x3 cell with the largest Meta 1 m canopy cover (positive-control
               placement_5x5.csv; ties and zero canopy -> centre). It uses a
               canopy map to choose the cell, so it is not a deployable rule.
crown_weights.csv: per pixel the 9 weights, crown share inside the centre cell, snapped cell.
"""
import json, os, sys
import numpy as np
import pandas as pd
from pyproj import Transformer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import t133d_common as C
import t133_featurize as F

W = f"{C.DATA}/t133d/s2_3x3_features_dt/s2w_all9.npz"
CELLS = [(i, j) for i in range(3) for j in range(3)]


def overlap(a, b):  # boxes (x0, y0, x1, y1)
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    d = pd.concat([C.split("train"), C.split("val")], ignore_index=True)
    pids = d.pixel_id.tolist()
    S = C.npz_features(W, pids, "series").reshape(len(pids), 48, 9, 12)
    px = pd.read_csv(f"{C.DATA}/positive_control_20261025/pixels_full.csv").set_index("pixel_id").loc[pids]
    t = pd.read_csv(f"{C.DATA}/inputs/tree_metadata.csv", usecols=["tree_id", "tree_bbox"])
    t["pixel_id"] = t.tree_id.str.rsplit("_", n=1).str[0]
    boxes = t.dropna(subset=["tree_bbox"]).groupby("pixel_id").tree_bbox.apply(list).to_dict()
    tf = {}
    Wt = np.zeros((len(pids), 9))
    for n, p in enumerate(pids):
        r = px.loc[p]
        cells = [(r.utm_x + 10 * (j - 1) - 5, r.utm_y - 10 * (i - 1) - 5, r.utm_x + 10 * (j - 1) + 5, r.utm_y - 10 * (i - 1) + 5)
                 for i, j in CELLS]
        ep = int(r.utm_epsg)
        if ep not in tf:
            tf[ep] = Transformer.from_crs("EPSG:4326", f"EPSG:{ep}", always_xy=True)
        for b in boxes.get(p, []):
            w_, s_, e_, n_ = map(float, str(b).split(","))
            xs, ys = tf[ep].transform([w_, e_, w_, e_], [s_, s_, n_, n_])
            bb = (min(xs), min(ys), max(xs), max(ys))
            Wt[n] += [overlap(bb, c) for c in cells]
    nob = Wt.sum(1) == 0
    Wt[nob, 4] = 1.0
    crown = np.zeros((len(pids), 48, 12), np.float32)
    for n in range(len(pids)):
        obs = S[n, :, :, -1] > 0  # (48, 9)
        w = Wt[n][None, :] * obs
        tot = w.sum(1)
        M = np.full((48, 11), np.nan)
        has = tot > 0
        M[has] = (S[n][has][:, :, :11] * w[has][:, :, None]).sum(1) / tot[has, None]
        crown[n] = np.column_stack([F.interp_fill(M, has), has.astype(float)])
    pl = pd.read_csv(f"{C.DATA}/positive_control_20261025/placement_5x5.csv")
    pl = pl[pl.pixel_id.isin(set(pids)) & pl.dy.between(-1, 1) & pl.dx.between(-1, 1)]
    cov = pl.pivot_table(index="pixel_id", columns=["dy", "dx"], values="cover").reindex(pids)
    cov = cov[[(i - 1, j - 1) for i, j in CELLS]].values
    cov = np.nan_to_num(cov, nan=-1.0)
    snap = np.where(cov.max(1) > cov[:, 4], cov.argmax(1), 4)
    snap_s = S[np.arange(len(pids)), :, snap, :].astype(np.float32)
    for name, A in [("s2w_crown", crown), ("s2w_snap", snap_s)]:
        np.savez_compressed(f"{out}/{name}.npz", pixel_ids=np.array(pids), series=A, xgb=A.reshape(len(pids), -1))
    centre_share = Wt[:, 4] / Wt.sum(1)
    cw = pd.DataFrame(Wt, columns=[f"w_r{i}c{j}" for i, j in CELLS]).assign(
        pixel_id=pids, crown_share_centre=centre_share, no_bbox=nob, snap_cell=[f"r{CELLS[k][0]}c{CELLS[k][1]}" for k in snap])
    cw.to_csv(f"{out}/crown_weights.csv", index=False)
    meta = dict(n=len(pids), no_bbox=int(nob.sum()), crown_fully_in_centre=int((centre_share > 0.999).sum()),
                crown_share_centre=pd.Series(centre_share).describe().round(4).to_dict(),
                snapped_off_centre=int((snap != 4).sum()), canopy_missing=int((cov.max(1) < 0).sum()))
    json.dump(meta, open(f"{out}/placement_meta.json", "w"), indent=1)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()

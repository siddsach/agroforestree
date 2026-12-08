"""B029 T133s2: PlanetScope semi-monthly series (the f4 layout applied to PlanetScope) from the T131c rows
(`t131c_planetscope/full/rows/*.parquet`, plus pilot rows for pilot pixels not re-delivered) for the T133e pool.

Usage: t133e_featurize_ps.py T131C_DIR MANIFEST_DIR OUT_DIR [--extra-rows DIR ...] [--workers 8]

Declared 2026-10-26 before any PlanetScope Stage 2 run. Rows used: centre pixel valid (non-NaN bands) and udm2_clear == 1 (Planet's
per-pixel clear mask). Planet test-quality and preview rows are kept (flagged in the release, not dropped) and their
share is reported. Bands: the 4 bands common to PS2 (4-band) and SuperDove (8-band) SR assets, blue/green/red/nir,
SR DN / 10000 clipped to [0, 1], plus NDVI. Duplicate (pixel, item) rows (pilot + full) are collapsed. 48 semi-monthly
UTC bins over 2022-2023 from `acquired`; per bin the median of clear rows; observed-bin mask channel; empty bins
linearly interpolated in time (nearest at the edges); a pixel without clear rows gets zeros and an all-zero mask.
OUT_DIR/ps_semimonth.npz: pixel_ids, series (N, 48, 6), xgb (N, 288).
"""
import argparse, glob, hashlib, json, os, time
from multiprocessing import Pool
import numpy as np
import pandas as pd

from t133_featurize import interp_fill

BANDS = ["blue", "green", "red", "nir"]
COLS = ["pixel_id", "item_id", "acquired", "udm2_clear", "quality_category", "publishing_stage"] + BANDS


def featurize(arg):
    pid, d = arg
    if d is None or len(d) == 0:
        return pid, np.zeros((48, len(BANDS) + 2)), dict(pixel_id=pid, rows=0, clear_rows=0, observed_bins=0)
    n = len(d)
    d = d.drop_duplicates("item_id")
    d = d[d.udm2_clear == 1].dropna(subset=BANDS)  # an invalid centre pixel has NaN bands (pilot rows lack centre_valid)
    t = pd.to_datetime(d.acquired, utc=True, format="mixed")
    semi = (((t.dt.year - 2022) * 12 + t.dt.month - 1) * 2 + (t.dt.day > 15).astype(int)).values
    R = np.clip(d[BANDS].values / 10000.0, 0, 1)
    ndvi = (R[:, 3] - R[:, 2]) / np.maximum(R[:, 3] + R[:, 2], 1e-6)
    V = np.column_stack([R, ndvi])
    M = np.full((48, V.shape[1]), np.nan)
    for b in np.unique(semi):
        if 0 <= b < 48:
            M[b] = np.median(V[semi == b], axis=0)
    obs = ~np.isnan(M[:, 0])
    return pid, np.column_stack([interp_fill(M, obs), obs.astype(float)]), dict(
        pixel_id=pid, rows=n, clear_rows=len(d), observed_bins=int(obs.sum()),
        test_quality_clear_rows=int((d.quality_category == "test").sum()),
        preview_clear_rows=int((d.publishing_stage == "preview").sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("t131c"); ap.add_argument("manifests"); ap.add_argument("out")
    ap.add_argument("--extra-rows", nargs="*", default=[], help="additional rows/ dirs (e.g. the pilot)")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    path = f"{a.out}/ps_semimonth.npz"
    assert not os.path.exists(path), "refusing to overwrite"
    t0 = time.time()
    pids = pd.concat([pd.read_csv(f"{a.manifests}/target_seed42_{s}.csv", usecols=["pixel_id"])
                      for s in ("train", "val", "test")]).pixel_id.drop_duplicates().tolist()
    files = sorted(glob.glob(f"{a.t131c}/rows/*.parquet")) + [f for d in a.extra_rows for f in sorted(glob.glob(f"{d}/*.parquet"))]
    keep = set(pids)
    parts = []
    for f in files:
        x = pd.read_parquet(f, columns=COLS)
        parts.append(x[x.pixel_id.isin(keep)])
    e = pd.concat(parts, ignore_index=True)
    fr = {p: g for p, g in e.groupby("pixel_id", sort=False)}
    with Pool(a.workers) as pool:
        res = pool.map(featurize, [(p, fr.get(p)) for p in pids], chunksize=32)
    S = np.stack([r[1] for r in res]).astype(np.float32)
    np.savez_compressed(path, pixel_ids=np.array(pids), series=S, xgb=S.reshape(len(pids), -1))
    st = pd.DataFrame([r[2] for r in res])
    st.to_csv(f"{a.out}/ps_pixel_stats.csv", index=False)
    meta = dict(row_files=len(files), n_pixels=len(pids), pixels_without_clear_rows=int((st.clear_rows == 0).sum()),
                seconds=round(time.time() - t0), channels=BANDS + ["NDVI", "observed"],
                stats=st.describe().round(2).to_dict(), sha256=hashlib.sha256(open(path, "rb").read()).hexdigest())
    json.dump(meta, open(f"{a.out}/ps_featurize_meta.json", "w"), indent=1)
    print(json.dumps({k: meta[k] for k in ["row_files", "n_pixels", "pixels_without_clear_rows", "seconds", "sha256"]}),
          flush=True)


if __name__ == "__main__":
    main()

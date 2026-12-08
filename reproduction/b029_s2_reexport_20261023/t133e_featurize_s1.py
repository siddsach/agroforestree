"""B029 T133e: Sentinel-1 semi-monthly series (the f4 layout applied to S1) from the T129e Earth Engine release
(`t129e/release_s1/s1_ee_rows.parquet`, COPERNICUS/S1_GRD, VV/VH sigma0 dB) for every pixel in the given manifests.

Usage: t133e_featurize_s1.py DATA_DIR MANIFEST_DIR OUT_DIR [--seed 42] [--splits train val test] [--workers 8]

Rows without VV or VH are dropped; one row per (pixel, missionDataTakeID, pass) (slice-overlap duplicates; first by
sys_index, deterministic). 48 semi-monthly UTC bins over 2022-2023 (days 1-15, 16-end, from acquired_utc); per bin the
median of [VV, VH, VV - VH] (dB); observed-bin mask channel; empty bins linearly interpolated in time (nearest at the
edges), exactly as f4. Ascending and descending passes are pooled, as in the historical S1 features.
OUT_DIR/s1_semimonth.npz: pixel_ids, series (N, 48, 4), xgb (N, 192).
"""
import argparse, hashlib, json, os, time
from multiprocessing import Pool
import numpy as np
import pandas as pd

from t133_featurize import interp_fill

TABLE = "t129e/release_s1/s1_ee_rows.parquet"


def featurize(arg):
    pid, d = arg
    n = len(d)
    d = d.dropna(subset=["VV", "VH"]).sort_values("sys_index", kind="mergesort")
    d = d.drop_duplicates(["missionDataTakeID", "orbitProperties_pass"])
    t = pd.to_datetime(d.acquired_utc, utc=True, format="mixed")
    semi = (((t.dt.year - 2022) * 12 + t.dt.month - 1) * 2 + (t.dt.day > 15).astype(int)).values
    V = np.column_stack([d.VV.values, d.VH.values, d.VV.values - d.VH.values])
    M = np.full((48, 3), np.nan)
    for b in np.unique(semi):
        if 0 <= b < 48:
            M[b] = np.median(V[semi == b], axis=0)
    obs = ~np.isnan(M[:, 0])
    return pid, np.column_stack([interp_fill(M, obs), obs.astype(float)]), dict(pixel_id=pid, rows=n, used_rows=len(d),
                                                                                observed_bins=int(obs.sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data"); ap.add_argument("manifests"); ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=42); ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    assert not os.path.exists(f"{a.out}/s1_semimonth.npz"), "refusing to overwrite"
    t0 = time.time()
    pids = pd.concat([pd.read_csv(f"{a.manifests}/target_seed{a.seed}_{s}.csv", usecols=["pixel_id"])
                      for s in a.splits]).pixel_id.drop_duplicates().tolist()
    cols = ["pixel_id", "acquired_utc", "VV", "VH", "missionDataTakeID", "orbitProperties_pass", "sys_index"]
    e = pd.read_parquet(f"{a.data}/{TABLE}", columns=cols, filters=[("pixel_id", "in", pids)])
    fr = {p: g for p, g in e.groupby("pixel_id", sort=False)}
    missing = [p for p in pids if p not in fr]
    assert not missing, f"{len(missing)} pixels without S1 rows, e.g. {missing[:3]}"
    with Pool(a.workers) as pool:
        res = pool.map(featurize, [(p, fr[p]) for p in pids], chunksize=32)
    S = np.stack([r[1] for r in res]).astype(np.float32)
    path = f"{a.out}/s1_semimonth.npz"
    np.savez_compressed(path, pixel_ids=np.array(pids), series=S, xgb=S.reshape(len(pids), -1))
    st = pd.DataFrame([r[2] for r in res])
    st.to_csv(f"{a.out}/s1_pixel_stats.csv", index=False)
    meta = dict(table=TABLE, n_pixels=len(pids), seconds=round(time.time() - t0), channels=["VV", "VH", "VV-VH", "observed"],
                stats=st.describe().round(2).to_dict(), sha256=hashlib.sha256(open(path, "rb").read()).hexdigest())
    json.dump(meta, open(f"{a.out}/s1_featurize_meta.json", "w"), indent=1)
    print(json.dumps({k: meta[k] for k in ["n_pixels", "seconds", "sha256"]}), flush=True)


if __name__ == "__main__":
    main()

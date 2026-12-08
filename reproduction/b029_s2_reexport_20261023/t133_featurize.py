"""B029 T133 Stage 1: build the four S2 featurizations for every pixel in the frozen core19 spatial1km splits.

Usage: t133_featurize.py DATA_DIR SPLIT_MANIFEST_DIR OUT_DIR [--seed 42] [--workers N] [--limit N] [--source mpc|ee]

--source mpc (2026-10-24, Stage 1 array 49392580): new export = the T129c Planetary Computer join.
--source ee (2026-10-24 evening, release source): new export = t129_ee_release/s2_ee_rows.parquet (Earth Engine
S2_SR_HARMONIZED + Cloud Score+, T129d location fix); EE columns are mapped to the same names (B2 -> harmonized_B02,
DATATAKE_IDENTIFIER -> datatake, no_data = every band masked). Everything else is identical.

f1_baseline   historical loader replica (datasets/sentinel_2.py SentinelPixelDatasetFixedLength, T=96, 12 channels)
              on the public Source Cooperative S2 CSVs; XGBoost input = the historical [mean, std, min, max]
              aggregates (48), MLP input = the flattened 96x12 series. Checked against the historical cache.
f2_monthly    new export, Cloud Score+-clear obs (cs_cdf >= 0.6), per-month median of 10 bands + NDVI, 24 months,
              plus an observed-month mask channel; months without clear obs are linearly interpolated in time.
f3_presto     Presto/CropHarvest monthly format: per month the single least-cloudy observation (highest cs_cdf,
              any cloud state), 10 bands + NDVI, 24 months, gaps interpolated, no mask channel.
f4_semimonth  as f2 with 48 semi-monthly bins (days 1-15, 16-end).
New-export rows: no_data rows and rows missing any of the 10 bands are dropped; one row per (pixel, datatake),
highest cs_cdf first; harmonized DN / 10000 clipped to [0, 1]. Labels are not read here.
"""
import argparse, hashlib, json, os, time
from multiprocessing import Pool
import numpy as np
import pandas as pd

T = 96
SPECTRAL = ["ndvi", "evi", "reci", "ndre", "nbr"]
PUB_BANDS = ["b2_refl", "b3_refl", "b4_refl", "b5_refl", "b6_refl", "b7_refl", "b8_refl"]
FEATS = SPECTRAL + PUB_BANDS
NEW_BANDS = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]
CLEAR = 0.6
DATA = None
DETERMINISTIC_TIES = False  # Stage 1 runs used False; set True (or --deterministic-ties) for every new featurization


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 24), b""):
            h.update(c)
    return h.hexdigest()


def loader_series(df):
    """Replica of the SentinelPixelDatasetFixedLength value path (as in s2_filtering_diag.py, which reproduced
    the cached s2_T96_features.npz for 8,030/8,030 raw pixels)."""
    df = df.copy()
    for col in df.select_dtypes(include=[np.number]).columns:
        df[col] = df[col].replace([np.inf, -np.inf], np.nan)
        df[col] = 0.0 if df[col].isna().all() else df[col].fillna(df[col].dropna().mean())
    for f in FEATS:
        if f not in df.columns:
            df[f] = 0.0
    df = df.sort_values("date").reset_index(drop=True)
    n = len(df)
    X = np.zeros((T, len(FEATS)))
    if n == 0:
        return X
    if n >= T:
        idx = np.linspace(0, n - 1, T, dtype=int)
        for i, f in enumerate(FEATS):
            X[:, i] = np.nan_to_num(df[f].iloc[idx].values, nan=0.0, posinf=1.0, neginf=-1.0)
    else:
        old, new = np.arange(n), np.linspace(0, n - 1, T)
        for i, f in enumerate(FEATS):
            v = df[f].values.astype(float)
            ok = ~np.isnan(v)
            if ok.sum() > 1:
                X[:, i] = np.nan_to_num(np.interp(new, old[ok], v[ok]), nan=0.0, posinf=1.0, neginf=-1.0)
            elif ok.sum() == 1:
                X[:, i] = v[ok][0]
    return X


def interp_fill(V, observed):
    """V (T, C) with NaN rows where not observed -> linear interpolation over time index, nearest at edges."""
    t = np.arange(V.shape[0])
    if observed.sum() == 0:
        return np.zeros_like(V)
    out = V.copy()
    for c in range(V.shape[1]):
        out[:, c] = np.interp(t, t[observed], V[observed, c])
    return out


EE_NAME = {b: "B" + b[1:].lstrip("0") for b in NEW_BANDS}  # B02 -> B2, B8A -> B8A


def ee_frames(pids, table):
    cols = ["pixel_id", "acquired_utc", "DATATAKE_IDENTIFIER", "cs_cdf", "sys_index"] + list(EE_NAME.values()) + \
        ["B1", "B9"]  # no_data = every spectral band masked (as in the MPC rule, which covers all bands)
    e = pd.read_parquet(f"{DATA}/{table}", columns=cols, filters=[("pixel_id", "in", pids)])
    e = e.rename(columns={"DATATAKE_IDENTIFIER": "datatake", **{v: f"harmonized_{k}" for k, v in EE_NAME.items()}})
    e["no_data"] = e[[f"harmonized_{b}" for b in NEW_BANDS] + ["B1", "B9"]].isna().all(axis=1)
    return {p: g.drop(columns=["pixel_id", "B1", "B9"]) for p, g in e.groupby("pixel_id", sort=False)}


def new_features(arg):
    pid, d = arg if isinstance(arg, tuple) else (arg, None)
    if d is None:
        d = pd.read_csv(f"{DATA}/t129c/joined/pixels/{pid}.csv.gz",
                        usecols=["acquired_utc", "datatake", "no_data", "cs_cdf"] + [f"harmonized_{b}" for b in NEW_BANDS])
    n_rows = len(d)
    d = d[~d.no_data.astype(bool)].dropna(subset=[f"harmonized_{b}" for b in NEW_BANDS])
    if DETERMINISTIC_TIES and "sys_index" in d:
        # B029 T133d fix (2026-10-25): tile-overlap duplicates of one datatake often tie on cs_cdf; the unstable
        # quicksort kept whichever came first in the input, so features depended on row order. Ties now break on
        # the image id (stable sort).
        # cs_cdf rounded to 1e-6 first: sources store it at float32 or float64 precision (differences <= 3e-8)
        d = d.assign(cs_cdf=d.cs_cdf.round(6)).sort_values(["cs_cdf", "sys_index"], ascending=[False, True],
                                                           na_position="last", kind="mergesort")
    else:
        d = d.sort_values("cs_cdf", ascending=False, na_position="last")  # Stage 1 behaviour (order-dependent ties)
    d = d.drop_duplicates("datatake")
    t = pd.to_datetime(d.acquired_utc, utc=True, format="mixed")
    R = np.clip(d[[f"harmonized_{b}" for b in NEW_BANDS]].values / 10000.0, 0, 1)
    ndvi = (R[:, 6] - R[:, 2]) / np.maximum(R[:, 6] + R[:, 2], 1e-6)
    V = np.column_stack([R, ndvi]).astype(np.float64)
    month = ((t.dt.year - 2022) * 12 + t.dt.month - 1).values
    semi = month * 2 + (t.dt.day > 15).values.astype(int)
    cs = d.cs_cdf.values
    clear = cs >= CLEAR  # NaN cs -> not clear
    out = {}
    for name, idx, nb in [("f2_monthly", month, 24), ("f4_semimonth", semi, 48)]:
        M = np.full((nb, V.shape[1]), np.nan)
        for b in np.unique(idx[clear]):
            M[b] = np.median(V[clear & (idx == b)], axis=0)
        obs = ~np.isnan(M[:, 0])
        out[name] = np.column_stack([interp_fill(M, obs), obs.astype(float)])
    M = np.full((24, V.shape[1]), np.nan)
    order = np.argsort(-np.nan_to_num(cs, nan=-1.0), kind="stable")  # least cloudy first
    for i in order:
        if np.isnan(M[month[i], 0]):
            M[month[i]] = V[i]
    obs = ~np.isnan(M[:, 0])
    out["f3_presto"] = interp_fill(M, obs)
    stats = dict(pixel_id=pid, rows=n_rows, used_rows=len(d), clear_rows=int(clear.sum()),
                 clear_months=int(out["f2_monthly"][:, -1].sum()), clear_semimonths=int(out["f4_semimonth"][:, -1].sum()),
                 months_with_any_obs=int(obs.sum()))
    return pid, out, stats


def main():
    global DATA
    ap = argparse.ArgumentParser()
    ap.add_argument("data"); ap.add_argument("manifests"); ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=42); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--source", choices=["mpc", "ee"], default="mpc")
    ap.add_argument("--deterministic-ties", action="store_true", help="break cs_cdf ties on sys_index (T133d fix)")
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"], help="T133d: train val (no test pixels)")
    ap.add_argument("--ee-table", default="t129_ee_release/s2_ee_rows.parquet",
                    help="EE release table relative to DATA_DIR (T129e: t129e/release_s2/s2_ee_rows.parquet)")
    a = ap.parse_args()
    DATA = a.data
    global DETERMINISTIC_TIES
    DETERMINISTIC_TIES = a.deterministic_ties
    os.makedirs(a.out, exist_ok=False)
    t0 = time.time()
    mf = {s: f"{a.manifests}/target_seed{a.seed}_{s}.csv" for s in a.splits}
    pids = pd.concat([pd.read_csv(p, usecols=["pixel_id"]) for p in mf.values()]).pixel_id.drop_duplicates().tolist()
    if a.limit:
        pids = pids[:a.limit]
    # f1: historical loader replica on the public CSVs
    pub = pd.read_parquet(f"{a.data}/t130/public_s2/public_s2.parquet", columns=["pixel_file", "date"] + FEATS,
                          filters=[("pixel_file", "in", pids)])
    for c in FEATS:
        pub[c] = pd.to_numeric(pub[c], errors="coerce")
    groups = dict(tuple(pub.groupby("pixel_file", sort=False)))
    f1 = np.stack([loader_series(groups[p].drop(columns="pixel_file")) if p in groups else np.zeros((T, len(FEATS)))
                   for p in pids]).astype(np.float32)
    agg = np.concatenate([f1.mean(1), f1.std(1), f1.min(1), f1.max(1)], axis=1)
    cache = np.load(f"{a.data}/../speciesmapping_dmlr_recovery_dependencies_20260805/caches/s2_T96_features.npz",
                    allow_pickle=True)
    ci = {str(k): i for i, k in enumerate(cache["pixel_ids"])}
    hit = np.array([p in ci for p in pids])
    c = cache["features"][[ci[p] for p in np.array(pids)[hit]]].astype(float)
    rel = np.max(np.abs(c - agg[hit]) / (np.abs(c) + 1e-3), axis=1)
    check = dict(pixels=len(pids), in_cache=int(hit.sum()), missing_public_rows=int(sum(p not in groups for p in pids)),
                 reproduced_rel_1e4=int((rel < 1e-4).sum()), median_max_rel=float(np.median(rel)),
                 max_rel=float(rel.max()), worst=[str(x) for x in np.array(pids)[hit][np.argsort(-rel)[:5]]])
    print("f1 cache check", check, flush=True)
    np.savez_compressed(f"{a.out}/f1_baseline.npz", pixel_ids=np.array(pids), series=f1,
                        xgb=agg.astype(np.float32))
    # f2-f4 from the new export
    if a.source == "ee":
        fr = ee_frames(pids, a.ee_table)
        missing = [p for p in pids if p not in fr]
        assert not missing, f"{len(missing)} split pixels without EE rows, e.g. {missing[:3]}"
        args = [(p, fr[p]) for p in pids]
    else:
        args = pids
    with Pool(a.workers) as pool:
        res = pool.map(new_features, args, chunksize=32)
    assert [r[0] for r in res] == pids
    for name in ["f2_monthly", "f3_presto", "f4_semimonth"]:
        S = np.stack([r[1][name] for r in res]).astype(np.float32)
        np.savez_compressed(f"{a.out}/{name}.npz", pixel_ids=np.array(pids), series=S,
                            xgb=S.reshape(len(pids), -1))
    st = pd.DataFrame([r[2] for r in res])
    st.to_csv(f"{a.out}/pixel_stats.csv", index=False)
    meta = dict(source=a.source, ee_table=a.ee_table if a.source == "ee" else None, split_manifests={s: dict(path=p, sha256=sha256(p)) for s, p in mf.items()}, clear_threshold=CLEAR,
                f1_cache_check=check, pixel_stats=st.describe().round(3).to_dict(),
                zero_clear_pixels=int((st.clear_rows == 0).sum()), seconds=round(time.time() - t0),
                files={f: sha256(f"{a.out}/{f}") for f in sorted(os.listdir(a.out)) if f.endswith(".npz")},
                channels=dict(f1=FEATS, new=NEW_BANDS + ["NDVI"], f2_f4_extra="observed mask (last channel)"))
    json.dump(meta, open(f"{a.out}/featurize_meta.json", "w"), indent=1)
    print(json.dumps({k: meta[k] for k in ["f1_cache_check", "zero_clear_pixels", "seconds"]}), flush=True)


if __name__ == "__main__":
    main()

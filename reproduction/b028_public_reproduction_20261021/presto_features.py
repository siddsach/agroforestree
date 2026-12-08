"""B028 P1: frozen Presto embeddings for the T133e pool from the B029 release tables (declared before running).

Usage: presto_features.py inputs DATA_DIR MANIFEST_DIR OUT_NPZ [--workers N]     (featurization venv; reads parquet)
       presto_features.py embed  INPUTS_NPZ WEIGHTS_PT OUT_NPZ                    (container: torch + presto 11e207a)

inputs: per pixel and calendar month of 2022-2023 (24 months, UTC):
  S2 = the Presto/CropHarvest monthly format already used for f3: the single least-cloudy observation (highest cs_cdf,
       deterministic ties as f4) of the EE S2_SR_HARMONIZED release, 10 bands B2-B8A, B11, B12, months without any
       observation linearly interpolated (t133_featurize.new_features, f3_presto, x 10000 = harmonized DN);
  S1 = monthly median of VV and VH (dB) after the T133e S1 de-duplication, gaps interpolated as for S2.
embed: for each year separately (Presto is pretrained on 12-month sequences starting at `month`), the official
  presto.construct_single_presto_input (its own normalisation; ERA5/SRTM/Dynamic World absent -> masked) and the
  pretrained encoder (weights SHA256-pinned, nasaharvest/presto default_model.pt) with the pixel's release-centre
  lat/lon and start month 0 (January) -> 128-d per year; 2022 and 2023 concatenated -> 256-d (as AlphaEarth's
  annual embeddings are concatenated). OUT_NPZ: pixel_ids, xgb (N, 256), series (N, 1, 256).
"""
import argparse, hashlib, json, os, sys, time
import numpy as np

S2_BANDS = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 24), b""):
            h.update(c)
    return h.hexdigest()


def _s1_monthly(arg):
    import pandas as pd
    from t133_featurize import interp_fill
    pid, d = arg
    d = d.dropna(subset=["VV", "VH"]).sort_values("sys_index", kind="mergesort")
    d = d.drop_duplicates(["missionDataTakeID", "orbitProperties_pass"])
    t = pd.to_datetime(d.acquired_utc, utc=True, format="mixed")
    m = ((t.dt.year - 2022) * 12 + t.dt.month - 1).values
    V = np.column_stack([d.VV.values, d.VH.values])
    M = np.full((24, 2), np.nan)
    for b in np.unique(m):
        if 0 <= b < 24:
            M[b] = np.median(V[m == b], axis=0)
    obs = ~np.isnan(M[:, 0])
    return pid, (interp_fill(M, obs) if obs.any() else np.zeros((24, 2))), int(obs.sum())


def inputs(a):
    import pandas as pd
    from multiprocessing import Pool
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.join(here, "..", "b029_s2_reexport_20261023"))
    import t133_featurize as F
    F.DATA, F.DETERMINISTIC_TIES = a.data, True
    pids = pd.concat([pd.read_csv(f"{a.manifests}/target_seed42_{s}.csv", usecols=["pixel_id", "latitude", "longitude"])
                      for s in ("train", "val", "test")]).drop_duplicates("pixel_id")
    ids = pids.pixel_id.tolist()
    fr = F.ee_frames(ids, "t129e/release_s2/s2_ee_rows.parquet")
    with Pool(a.workers) as pool:
        r2 = pool.map(F.new_features, [(p, fr[p]) for p in ids], chunksize=32)
    s2 = np.stack([r[1]["f3_presto"][:, :10] * 10000.0 for r in r2]).astype(np.float32)
    cols = ["pixel_id", "acquired_utc", "VV", "VH", "sys_index", "missionDataTakeID", "orbitProperties_pass"]
    e = pd.read_parquet(f"{a.data}/t129e/release_s1/s1_ee_rows.parquet", columns=cols, filters=[("pixel_id", "in", ids)])
    g = {p: x for p, x in e.groupby("pixel_id", sort=False)}
    with Pool(a.workers) as pool:
        r1 = pool.map(_s1_monthly, [(p, g.get(p, e.iloc[:0])) for p in ids], chunksize=32)
    s1 = np.stack([r[1] for r in r1]).astype(np.float32)
    px = pd.read_csv(f"{a.data}/inputs/pixels_b029_ee.csv").set_index("pixel_id").loc[ids]
    latlon = px[["lat", "lon"]].values.astype(np.float32)
    np.savez_compressed(a.out, pixel_ids=np.array(ids), s2_dn=s2, s1_db=s1, latlon=latlon,
                        s1_observed_months=np.array([r[2] for r in r1]))
    print(json.dumps(dict(n=len(ids), s1_pixels_without_obs=int(sum(r[2] == 0 for r in r1)), sha256=sha256(a.out))))


_Z = {}


def _construct(args):
    """construct_single_presto_input for pixels [lo, hi) of year y (deterministic; run in worker processes:
    ~0.08 s per pixel-year serially, the encoder itself is negligible)."""
    import torch
    from presto import construct_single_presto_input
    torch.set_num_threads(1)
    lo, hi, y = args
    z, sl = _Z["z"], slice(12 * y, 12 * y + 12)
    out = []
    for i in range(lo, hi):
        x, m, dw = construct_single_presto_input(
            s1=torch.tensor(z["s1_db"][i, sl]), s1_bands=["VV", "VH"],
            s2=torch.tensor(z["s2_dn"][i, sl]), s2_bands=S2_BANDS, normalize=True)
        out.append((x.numpy(), m.numpy(), dw.numpy()))
    return out


def embed(a):
    import torch
    from multiprocessing import get_context
    from presto import Presto
    threads = int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))
    torch.set_num_threads(threads)
    z = np.load(a.inputs, allow_pickle=True)
    _Z["z"] = {k: z[k] for k in ("s1_db", "s2_dn")}
    model = Presto.construct()
    model.load_state_dict(torch.load(a.weights, map_location="cpu"))
    enc = model.encoder.eval()
    out = []
    n = len(z["pixel_ids"])
    for y in range(2):
        parts = [(lo, min(lo + 256, n), y) for lo in range(0, n, 256)]
        with get_context("fork").Pool(threads) as pool:
            rows = [r for part in pool.map(_construct, parts) for r in part]
        X = torch.from_numpy(np.stack([r[0] for r in rows])).float()
        M = torch.from_numpy(np.stack([r[1] for r in rows])).float()
        DW = torch.from_numpy(np.stack([r[2] for r in rows])).long()
        ll = torch.tensor(z["latlon"]).float()
        E = []
        with torch.no_grad():
            for s in range(0, len(X), 512):
                E.append(enc(X[s:s + 512], dynamic_world=DW[s:s + 512], latlons=ll[s:s + 512], mask=M[s:s + 512],
                             month=torch.zeros(len(X[s:s + 512]), dtype=torch.long), eval_task=True).numpy())
        out.append(np.concatenate(E))
    emb = np.concatenate(out, 1).astype(np.float32)
    assert np.isfinite(emb).all()
    np.savez_compressed(a.out, pixel_ids=z["pixel_ids"], xgb=emb, series=emb[:, None, :])
    meta = dict(n=len(emb), dim=emb.shape[1], weights=a.weights, weights_sha256=sha256(a.weights),
                inputs_sha256=sha256(a.inputs), out_sha256=sha256(a.out))
    json.dump(meta, open(a.out + ".json", "x"), indent=1)
    print(json.dumps(meta))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("inputs"); i.add_argument("data"); i.add_argument("manifests"); i.add_argument("out")
    i.add_argument("--workers", type=int, default=8)
    e = sub.add_parser("embed"); e.add_argument("inputs"); e.add_argument("weights"); e.add_argument("out")
    a = ap.parse_args()
    inputs(a) if a.cmd == "inputs" else embed(a)


if __name__ == "__main__":
    main()

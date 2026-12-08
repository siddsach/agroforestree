"""B029 T133d D5: frozen AlphaEarth annual embeddings (GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL, 64 bands, 10 m) at the
release pixel centres (inputs/pixels_b029_ee.csv) for the seed-42 train+val pixels (no test pixels).

Usage: t133d_alphaearth.py PIXELS_CSV OUT_NPZ [--years 2022 2023 2024] [--batch 400] [--workers 8]
Each year's mosaic is sampled with sampleRegions(scale=10, geometries=False) in batches; a pixel with no embedding
gets NaN. OUT_NPZ: pixel_ids, xgb = (N, 64 * n_years) concatenated by year, series = (N, n_years, 64), years.
The historical runs used the 2024 layer (feature_cache/alphaearth_2024_embeddings.npz, not recoverable).
"""
import argparse, concurrent.futures as cf, json, time
import ee
import numpy as np
import pandas as pd

COLL = "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL"
BANDS = [f"A{i:02d}" for i in range(64)]


def sample(img, chunk):
    fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([r.lon, r.lat]), {"pixel_id": r.pixel_id})
                               for r in chunk.itertuples()])
    for attempt in range(6):
        try:
            feats = img.sampleRegions(fc, scale=10, geometries=False).getInfo()["features"]
            return [f["properties"] for f in feats]
        except Exception as e:  # transient EE errors
            err = e
            time.sleep(2 ** attempt)
    raise RuntimeError(f"sampleRegions failed: {err}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pixels"); ap.add_argument("out")
    ap.add_argument("--years", type=int, nargs="+", default=[2022, 2023, 2024])
    ap.add_argument("--batch", type=int, default=400); ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    ee.Initialize(project="povertyparking")
    px = pd.read_csv(a.pixels)
    pid = px.pixel_id.tolist()
    row = {p: i for i, p in enumerate(pid)}
    S = np.full((len(px), len(a.years), 64), np.nan, np.float32)
    for yi, y in enumerate(a.years):
        img = ee.ImageCollection(COLL).filterDate(f"{y}-01-01", f"{y + 1}-01-01").mosaic().select(BANDS)
        chunks = [px.iloc[i:i + a.batch] for i in range(0, len(px), a.batch)]
        with cf.ThreadPoolExecutor(a.workers) as ex:
            for props in ex.map(lambda c: sample(img, c), chunks):
                for p in props:
                    S[row[p["pixel_id"]], yi] = [p.get(b, np.nan) for b in BANDS]
        print(y, "pixels with embedding", int((~np.isnan(S[:, yi, 0])).sum()), "/", len(px), flush=True)
    np.savez_compressed(a.out, pixel_ids=np.array(pid), xgb=S.reshape(len(px), -1), series=S, years=np.array(a.years))
    json.dump(dict(collection=COLL, years=a.years, n=len(px), coverage={str(y): int((~np.isnan(S[:, i, 0])).sum())
              for i, y in enumerate(a.years)}), open(a.out.replace(".npz", ".json"), "w"), indent=1)


if __name__ == "__main__":
    main()

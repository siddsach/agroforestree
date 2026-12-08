"""B028 P1 input: TESSERA embeddings at the release pixel centres via the official `geotessera` package.

Usage: tessera_embed.py PIXELS_CSV OUT_NPZ TILE_DIR [--year 2024] [--dataset-version 1.0]

PIXELS_CSV: pixel_id, lon, lat (the T133e pool at the B029 release centres). Public coverage of our pixels (probed
2026-10-27 with geotessera 0.11.0): dataset v1.0 (NPY, "legacy model") year 2024 only; v1.0 2022/2023 and v1.1-cambridge
return no coverage; v1.1-dclimate is zarr/icechunk only. Tiles are downloaded into TILE_DIR, every tile file is
SHA256-hashed into OUT_NPZ's sidecar manifest, then the tiles are removed tile by tile (disk stays bounded).
OUT_NPZ: pixel_ids, xgb (N, 128) float32 (NaN where a pixel has no coverage), series (N, 1, 128).
"""
import argparse, hashlib, json, os, shutil, sys, time
from collections import defaultdict
import numpy as np
import pandas as pd


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 24), b""):
            h.update(c)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pixels"); ap.add_argument("out"); ap.add_argument("tiles")
    ap.add_argument("--year", type=int, default=2024); ap.add_argument("--dataset-version", default="1.0")
    a = ap.parse_args()
    import geotessera
    from geotessera import GeoTessera
    assert not os.path.exists(a.out)
    t0 = time.time()
    px = pd.read_csv(a.pixels)
    tile = (np.floor(px.lon * 10).astype(int).astype(str) + "_" + np.floor(px.lat * 10).astype(int).astype(str)).values
    groups = defaultdict(list)
    for i, t in enumerate(tile):
        groups[t].append(i)
    emb = np.full((len(px), 128), np.nan, np.float32)
    files = []
    os.makedirs(a.tiles, exist_ok=False)
    for k, (t, idx) in enumerate(sorted(groups.items())):
        gt = GeoTessera(embeddings_dir=a.tiles, dataset_version=a.dataset_version)
        pts = [(float(px.lon[i]), float(px.lat[i])) for i in idx]
        emb[idx] = gt.sample_embeddings_at_points(pts, year=a.year, errors="coerce")
        for root, _, fs in os.walk(a.tiles):
            for f in fs:
                p = os.path.join(root, f)
                if f.endswith(".npy") or f.endswith(".tiff"):
                    files.append(dict(file=os.path.relpath(p, a.tiles), bytes=os.path.getsize(p), sha256=sha256(p)))
                    os.remove(p)
        if k % 20 == 0:
            print(k, len(groups), t, round(time.time() - t0), "s", flush=True)
    np.savez_compressed(a.out, pixel_ids=px.pixel_id.values.astype(str), xgb=emb, series=emb[:, None, :])
    cov = ~np.isnan(emb).any(1)
    meta = dict(geotessera=geotessera.__version__, dataset_version=a.dataset_version, year=a.year, n=len(px),
                covered=int(cov.sum()), tiles=len(groups), tile_files=sorted(files, key=lambda r: r["file"]),
                out_sha256=sha256(a.out), pixels_sha256=sha256(a.pixels), seconds=round(time.time() - t0))
    json.dump(meta, open(a.out + ".json", "x"), indent=1)
    print(json.dumps({k: v for k, v in meta.items() if k != "tile_files"}), flush=True)


if __name__ == "__main__":
    main()

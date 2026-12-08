"""B029: export every Sentinel-2 L2A acquisition (no scene cloud filter) for a list of pixel centres.

One output row per (pixel, acquisition): all S2_SR_HARMONIZED bands, Cloud Score+ (cs, cs_cdf)
joined by system:index, UTC acquisition time and scene metadata. Values come from the pixel
containing the point on the B2 (10 m) grid, matching the historical export's sampling grid.
Masked bands are kept as empty values rather than dropping the observation.

--edge-buffer-m B (B029 2026-10-24 evening): EE footprints can stop a few metres short of valid data, so
filterBounds(point) misses images that do cover the pixel. With B > 0 the collection is filterBounds(point
buffered by B m); `footprint_contains_point` is recorded per row and rows from images whose footprint does not
contain the point are kept only if a band has a value.

--window 3 (B029 T133d D3, 2026-10-25): instead of the single pixel, sample the 3x3 window of 10 m pixels around it on the
same per-image B2 grid (neighborhoodToArray, masked cells -> empty) for the 12 spectral bands, SCL, cs, cs_cdf;
columns <band>_r<i>c<j> (i, j = 0..2; r1c1 = the pixel the default mode samples). Other settings unchanged.

usage: export_s2_raw.py PIXELS_CSV OUT_DIR [--workers N] [--edge-buffer-m B] [--window 3]
PIXELS_CSV columns: pixel_id, lon, lat
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import time

import ee
import pandas as pd

S2 = "COPERNICUS/S2_SR_HARMONIZED"
CSP = "GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED"
START, END = "2022-01-01", "2024-01-01"  # filterDate end is exclusive -> includes 2023-12-31
PROJECT = "povertyparking"
PROPS = ["system:index", "system:time_start", "MGRS_TILE", "SPACECRAFT_NAME", "SENSING_ORBIT_NUMBER",
         "SENSING_ORBIT_DIRECTION", "PROCESSING_BASELINE", "CLOUDY_PIXEL_PERCENTAGE",
         "MEAN_SOLAR_ZENITH_ANGLE", "MEAN_SOLAR_AZIMUTH_ANGLE", "DATATAKE_IDENTIFIER", "GRANULE_ID"]


WIN_BANDS = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12", "SCL", "cs", "cs_cdf"]
WIN_MASKED = -99999


def pixel_collection(lon, lat, buffer_m=0, window=0):
    pt = ee.Geometry.Point([lon, lat])
    region = pt.buffer(buffer_m) if buffer_m else pt
    s2 = ee.ImageCollection(S2).filterBounds(region).filterDate(START, END)
    s2 = s2.linkCollection(ee.ImageCollection(CSP), ["cs", "cs_cdf"])

    def row(img):
        src = img
        if window:
            src = img.select(WIN_BANDS).toFloat().neighborhoodToArray(ee.Kernel.square(window // 2, "pixels"), WIN_MASKED)
        vals = src.reduceRegion(ee.Reducer.first(), pt, scale=10, crs=img.select("B2").projection())
        meta = {p.replace("system:", "sys_"): img.get(p) for p in PROPS}
        meta["footprint_contains_point"] = img.geometry().contains(pt, 1)
        return ee.Feature(None, vals.combine(ee.Dictionary(meta)))

    return s2.map(row)


def expand_window(df, window):
    """<band> = window x window nested list -> <band>_r<i>c<j>; WIN_MASKED -> empty."""
    for b in WIN_BANDS:
        if b not in df:
            continue
        cells = {f"{b}_r{i}c{j}": [] for i in range(window) for j in range(window)}
        for v in df[b]:
            for i in range(window):
                for j in range(window):
                    x = v[i][j] if isinstance(v, list) else None
                    cells[f"{b}_r{i}c{j}"].append(None if x is None or x == WIN_MASKED else x)
        df = df.drop(columns=b).assign(**cells)
    return df


def fetch(pid, lon, lat, out_dir, retries=5, buffer_m=0, window=0):
    path = os.path.join(out_dir, "pixels", f"{pid}.csv.gz")
    if os.path.exists(path):
        return pid, "skipped_exists", None
    for attempt in range(retries):
        try:
            feats = pixel_collection(lon, lat, buffer_m, window).getInfo()["features"]
            df = pd.DataFrame([f["properties"] for f in feats])
            if window and len(df):
                df = expand_window(df, window)
            if buffer_m and len(df) and window:
                vals = [c for c in df if c.split("_r")[0] in WIN_BANDS[:12] and c.endswith("r1c1")]
                df = df[df.footprint_contains_point.astype(bool) | df[vals].notna().any(axis=1)]
            elif buffer_m and len(df):
                bands = [c for c in ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12"] if c in df]
                df = df[df.footprint_contains_point.astype(bool) | df[bands].notna().any(axis=1)]
            df.insert(0, "pixel_id", pid)
            df.insert(1, "query_lon", lon)
            df.insert(2, "query_lat", lat)
            if len(df):
                df["acquired_utc"] = pd.to_datetime(df["sys_time_start"], unit="ms", utc=True).dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
                df = df.sort_values(["sys_time_start", "MGRS_TILE"]).reset_index(drop=True)
            tmp = path + ".tmp"
            df.to_csv(tmp, index=False, compression="gzip")
            os.replace(tmp, path)
            return pid, "ok", len(df)
        except Exception as e:  # EE quota/transient errors: back off and retry
            err = f"{type(e).__name__}: {e}"
            time.sleep(2 ** attempt)
    return pid, "failed", err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pixels_csv")
    ap.add_argument("out_dir")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--edge-buffer-m", type=float, default=0)
    ap.add_argument("--window", type=int, default=0, help="3 = 3x3 window around the pixel (T133d D3)")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out_dir, "pixels"), exist_ok=True)
    ee.Initialize(project=PROJECT)
    px = pd.read_csv(a.pixels_csv)
    log = []
    with cf.ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(fetch, r.pixel_id, r.lon, r.lat, a.out_dir, buffer_m=a.edge_buffer_m, window=a.window) for r in px.itertuples()]
        for i, f in enumerate(cf.as_completed(futs), 1):
            pid, status, info = f.result()
            log.append(dict(pixel_id=pid, status=status, info=info))
            if i % 25 == 0 or status == "failed":
                print(f"{i}/{len(px)} {pid} {status} {info}", flush=True)
    log = pd.DataFrame(log)
    log.to_csv(os.path.join(a.out_dir, "export_log.csv"), index=False)
    files = sorted(os.listdir(os.path.join(a.out_dir, "pixels")))
    manifest = {f: hashlib.sha256(open(os.path.join(a.out_dir, "pixels", f), "rb").read()).hexdigest() for f in files}
    json.dump(dict(collection=S2, cloud_score=CSP, start=START, end_exclusive=END, project=PROJECT, edge_buffer_m=a.edge_buffer_m, window=a.window,
                   ee_version=ee.__version__, n_pixels=len(px), status_counts=log.status.value_counts().to_dict(),
                   files_sha256=manifest), open(os.path.join(a.out_dir, "manifest.json"), "w"), indent=1)
    print(log.status.value_counts().to_string())


if __name__ == "__main__":
    main()

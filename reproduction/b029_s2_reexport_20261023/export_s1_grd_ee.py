"""B029 T131b: export every Earth Engine COPERNICUS/S1_GRD acquisition 2022-2023 for a list of pixel centres.

One output row per (pixel, S1 GRD product): all bands present (VV/VH/HH/HV in dB, incidence `angle`), UTC time and
per-row provenance (product id, platform, pass, relative/absolute orbit, datatake, slice, mode, polarisations,
resolution, timeliness, IPF/S1TBX versions). No mode/polarisation filter ("every acquisition"); the historical filter
(IW, 10 m, VV+VH) can be applied from the recorded columns. Sampling matches the historical extractor
(multi_level_dataset_scripts/sentinel1_data_extraction.py: sampleRegions at scale 10 in the image's own projection):
the value of the 10 m pixel of each image's VV grid that contains the point. Masked pixels are kept as empty values.
`n_slices_same_datatake` > 1 flags adjacent slices of one pass covering the point (duplicates kept).

--edge-buffer-m B (B029 2026-10-24 evening): EE footprints can stop a few metres short of valid data, so
filterBounds(point) misses images that do cover the pixel. With B > 0 the collection is filterBounds(point
buffered by B m); `footprint_contains_point` is recorded per row and rows from images whose footprint does not
contain the point are kept only if a band has a value.

usage: export_s1_grd_ee.py PIXELS_CSV OUT_DIR [--workers N]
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

S1 = "COPERNICUS/S1_GRD"
START, END = "2022-01-01", "2024-01-01"  # filterDate end is exclusive -> includes 2023-12-31
PROJECT = "povertyparking"
PROPS = ["system:index", "system:time_start", "system:time_end", "platform_number", "orbitProperties_pass",
         "relativeOrbitNumber_start", "relativeOrbitNumber_stop", "orbitNumber_start", "cycleNumber",
         "missionDataTakeID", "sliceNumber", "totalSlices", "instrumentMode", "instrumentSwath", "resolution",
         "resolution_meters", "productType", "productTimelinessCategory", "platformHeading",
         "GRD_Post_Processing_facility_name", "GRD_Post_Processing_software_name",
         "GRD_Post_Processing_software_version", "SNAP_Graph_Processing_Framework_GPF_vers",
         "S1TBX_Calibration_vers", "S1TBX_SAR_Processing_vers"]


def pixel_collection(lon, lat, buffer_m=0):
    pt = ee.Geometry.Point([lon, lat])
    region = pt.buffer(buffer_m) if buffer_m else pt
    s1 = ee.ImageCollection(S1).filterBounds(region).filterDate(START, END)

    def row(img):
        proj = img.select(0).projection()  # first band is VV or HH: the 10 m grid
        vals = img.reduceRegion(ee.Reducer.first(), pt, scale=10, crs=proj)
        meta = {p.replace("system:", "sys_"): img.get(p) for p in PROPS}
        meta["polarisations"] = ee.List(img.get("transmitterReceiverPolarisation")).join("+")
        meta["footprint_contains_point"] = img.geometry().contains(pt, 1)
        return ee.Feature(None, vals.combine(ee.Dictionary(meta)))

    return s1.map(row)


def fetch(pid, lon, lat, out_dir, retries=5, buffer_m=0):
    path = os.path.join(out_dir, "pixels", f"{pid}.csv.gz")
    if os.path.exists(path):
        return pid, "skipped_exists", None
    err = None
    for attempt in range(retries):
        try:
            feats = pixel_collection(lon, lat, buffer_m).getInfo()["features"]
            df = pd.DataFrame([f["properties"] for f in feats])
            if buffer_m and len(df):
                bands = [c for c in ["VV", "VH", "HH", "HV"] if c in df]
                df = df[df.footprint_contains_point.astype(bool) | df[bands].notna().any(axis=1)]
            df.insert(0, "pixel_id", pid)
            df.insert(1, "query_lon", lon)
            df.insert(2, "query_lat", lat)
            if len(df):
                df["acquired_utc"] = pd.to_datetime(df["sys_time_start"], unit="ms", utc=True).dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
                df["n_slices_same_datatake"] = df.groupby("missionDataTakeID").sys_index.transform("size")
                df = df.sort_values(["sys_time_start", "sys_index"]).reset_index(drop=True)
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
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out_dir, "pixels"), exist_ok=True)
    ee.Initialize(project=PROJECT)
    px = pd.read_csv(a.pixels_csv)
    log = []
    with cf.ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(fetch, r.pixel_id, r.lon, r.lat, a.out_dir, buffer_m=a.edge_buffer_m) for r in px.itertuples()]
        for i, f in enumerate(cf.as_completed(futs), 1):
            pid, status, info = f.result()
            log.append(dict(pixel_id=pid, status=status, info=info))
            if i % 250 == 0 or status == "failed":
                print(f"{i}/{len(px)} {pid} {status} {info}", flush=True)
    log = pd.DataFrame(log)
    log.to_csv(os.path.join(a.out_dir, "export_log.csv"), index=False)
    files = sorted(os.listdir(os.path.join(a.out_dir, "pixels")))
    manifest = {f: hashlib.sha256(open(os.path.join(a.out_dir, "pixels", f), "rb").read()).hexdigest() for f in files}
    json.dump(dict(collection=S1, start=START, end_exclusive=END, project=PROJECT, edge_buffer_m=a.edge_buffer_m, sampling="reduceRegion first, "
                   "scale 10, image VV/HH projection (= historical sampleRegions scale 10)",
                   ee_version=ee.__version__, n_pixels=len(px), status_counts=log.status.value_counts().to_dict(),
                   files_sha256=manifest), open(os.path.join(a.out_dir, "manifest.json"), "w"), indent=1)
    print(log.status.value_counts().to_string())


if __name__ == "__main__":
    main()

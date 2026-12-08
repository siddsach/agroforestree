"""B029 T131b: export every Sentinel-1 RTC acquisition for a list of pixel centres from Microsoft Planetary Computer.

Collection `sentinel-1-rtc` (radiometrically terrain-corrected gamma0 from IW GRD, linear power, 10 m UTM grid). For
each pixel, every 2022-2023 item whose footprint contains the pixel gets one row: VV/VH values of the 10 m pixel
containing the point (no-data -32768 written empty), plus dB conveniences, UTC times and provenance (item id, source
GRD product name, platform, orbit, datatake, slice, timeliness, orbit source). A pixel inside two overlapping slices of
one datatake gets a row per slice; `dup_group_size` > 1 flags it, nothing is dropped. If MPC holds several items for
one GRD product name they are all kept and `n_versions_same_grd` records it.

Work is organised by item (resumable: items/<item_id>.csv.gz), then regrouped into pixels/<pixel_id>.csv.gz.
Only the public STAC API and anonymous SAS token endpoint are used.

usage: mpc_export_s1_rtc.py PIXELS_CSV OUT_DIR [--read-workers N] [--cell-deg D]
PIXELS_CSV columns: pixel_id, lon, lat
"""
import argparse
import concurrent.futures as cf
import glob
import gzip
import hashlib
import json
import os
import threading
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import transform

from mpc_export_s2_raw import DATETIME, GDAL_ENV, STAC, contains, http_json

COLLECTION = "sentinel-1-rtc"
SAS = "https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel-1-rtc"
POLS = ["vv", "vh"]
NODATA = -32768.0
ENV = dict(GDAL_ENV, CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.tiff")
PROPS = {"platform": "platform", "sat:orbit_state": "orbit_state", "sat:relative_orbit": "relative_orbit",
         "sat:absolute_orbit": "absolute_orbit", "s1:datatake_id": "datatake_id", "s1:slice_number": "slice_number",
         "s1:total_slices": "total_slices", "s1:product_timeliness": "product_timeliness",
         "s1:orbit_source": "orbit_source", "sar:instrument_mode": "instrument_mode", "s1:resolution": "resolution",
         "start_datetime": "start_utc", "end_datetime": "end_utc", "proj:epsg": "epsg"}


class Token:
    """Anonymous SAS token, refreshed well before expiry; never written to outputs or logs."""

    def __init__(self):
        self.lock, self.value, self.fetched = threading.Lock(), None, 0.0

    def get(self):
        with self.lock:
            if self.value is None or time.time() - self.fetched > 1500:
                self.value, self.fetched = http_json(SAS)["token"], time.time()
            return self.value


def search_bbox(bbox):
    body = {"collections": [COLLECTION], "bbox": bbox, "datetime": DATETIME, "limit": 500}
    items, page = [], http_json(STAC, body)
    while True:
        items += page.get("features", [])
        nxt = next((l for l in page.get("links", []) if l.get("rel") == "next"), None)
        if not nxt:
            return items
        page = http_json(nxt["href"], nxt.get("body"))


def grd_name(item):
    """Source GRD product name (with its unique id), from the asset path .../<GRD product>/measurement/iw-vv.rtc.tiff."""
    return item["assets"]["vv"]["href"].split("/measurement/")[0].rsplit("/", 1)[-1]


def plan(px, out_dir, workers, cell_deg):
    px = px.assign(cell=(px.lon // cell_deg).astype(int).astype(str) + "_" + (px.lat // cell_deg).astype(int).astype(str))
    groups = list(px.groupby("cell"))
    cache = os.path.join(out_dir, "stac_items.json.gz")
    cached = json.load(gzip.open(cache, "rt")) if os.path.exists(cache) else None
    if cached is not None and (cached.get("cell_deg") != cell_deg or set(cached["groups"]) != {k for k, _ in groups}):
        raise SystemExit(f"{cache} was built for a different pixel list or --cell-deg; use a new OUT_DIR")
    t0 = time.time()
    if cached is None:
        def one(g):
            key, d = g
            pad = 0.0005
            return key, search_bbox([d.lon.min() - pad, d.lat.min() - pad, d.lon.max() + pad, d.lat.max() + pad])

        items, groups_ids = {}, {}
        with cf.ThreadPoolExecutor(workers) as ex:
            for i, (key, found) in enumerate(ex.map(one, groups), 1):
                groups_ids[key] = [it["id"] for it in found]
                items.update({it["id"]: it for it in found})
                if i % 100 == 0:
                    print(f"searched {i}/{len(groups)} cells, {len(items)} items ({time.time() - t0:.0f}s)", flush=True)
        with gzip.open(cache + ".tmp", "wt") as fh:
            json.dump(dict(cell_deg=cell_deg, groups=groups_ids, items=items), fh)
        os.replace(cache + ".tmp", cache)
    else:
        items, groups_ids = cached["items"], cached["groups"]
    members = defaultdict(list)
    for key, d in groups:
        lon, lat, pid = d.lon.values, d.lat.values, d.pixel_id.values
        for iid in groups_ids[key]:
            it = items[iid]
            w, so, e, n = it["bbox"]
            box = (lon >= w) & (lon <= e) & (lat >= so) & (lat <= n)
            if box.any():
                sub = np.flatnonzero(box)
                hit = sub[contains(it["geometry"], lon[sub], lat[sub])]
                members[iid] += list(zip(pid[hit], lon[hit], lat[hit]))
    tasks = {iid: (items[iid], sorted(p)) for iid, p in members.items() if p}
    by_grd = defaultdict(list)
    for iid, (it, _) in tasks.items():
        by_grd[grd_name(it)[:-5]].append(iid)  # name without the 4-char product unique id
    stats = dict(pixels=int(len(px)), search_cells=len(groups), cell_deg=cell_deg, items_found=len(items),
                 items_with_pixels=len(tasks), pixel_items=sum(len(p) for _, p in tasks.values()),
                 grd_names_with_several_items=sum(len(v) > 1 for v in by_grd.values()),
                 by_platform=pd.Series([t[0]["properties"].get("platform") for t in tasks.values()]).value_counts().to_dict(),
                 by_orbit_state=pd.Series([t[0]["properties"].get("sat:orbit_state") for t in tasks.values()]).value_counts().to_dict(),
                 search_seconds=round(time.time() - t0), from_cache=cached is not None)
    json.dump(stats, open(os.path.join(out_dir, "plan_summary.json"), "w"), indent=1)
    print("plan:", stats, flush=True)
    nver = {iid: len(v) for v in by_grd.values() for iid in v}
    return tasks, nver


def read_item(item, pixels, token):
    vals = {pid: {} for pid, _, _ in pixels}
    with rasterio.Env(**ENV):
        for b in POLS:
            with rasterio.open(f"{item['assets'][b]['href']}?{token.get()}") as src:
                xs, ys = transform("EPSG:4326", src.crs, [q[1] for q in pixels], [q[2] for q in pixels])
                rc = [src.index(x, y) for x, y in zip(xs, ys)]
                bh, bw = src.block_shapes[0]
                byblock = defaultdict(list)
                for (pid, _, _), (r, c) in zip(pixels, rc):
                    if 0 <= r < src.height and 0 <= c < src.width:
                        byblock[(r // bh, c // bw)].append((pid, r, c))
                for (br, bc), mem in byblock.items():
                    r0, c0 = br * bh, bc * bw
                    win = src.read(1, window=((r0, min(r0 + bh, src.height)), (c0, min(c0 + bw, src.width))))
                    for pid, r, c in mem:
                        v = float(win[r - r0, c - c0])
                        vals[pid][b] = None if (v == NODATA or not np.isfinite(v)) else v
    p = item["properties"]
    meta = {"item_id": item["id"], "grd_product": grd_name(item), "acquired_utc": p["datetime"],
            **{v: p.get(k) for k, v in PROPS.items()}}
    out = []
    for pid, lon, lat in pixels:
        row = {"pixel_id": pid, "query_lon": lon, "query_lat": lat, **meta}
        for b in POLS:
            v = vals[pid].get(b)
            row[b] = v
            row[f"{b}_db"] = 10 * np.log10(v) if v is not None and v > 0 else None
        row["no_data"] = all(vals[pid].get(b) is None for b in POLS)
        out.append(row)
    return out


def run_items(tasks, out_dir, workers):
    d = os.path.join(out_dir, "items")
    os.makedirs(d, exist_ok=True)
    token, t0, failed = Token(), time.time(), []
    todo = [(iid, t) for iid, t in sorted(tasks.items()) if not os.path.exists(os.path.join(d, f"{iid}.csv.gz"))]
    print(f"{len(tasks)} items, {len(tasks) - len(todo)} already done, {len(todo)} to read", flush=True)

    def one(job):
        iid, (item, pixels) = job
        for attempt in range(3):
            try:
                df = pd.DataFrame(read_item(item, pixels, token))
                tmp = os.path.join(d, f"{iid}.csv.gz.tmp")
                df.to_csv(tmp, index=False, compression="gzip")
                os.replace(tmp, os.path.join(d, f"{iid}.csv.gz"))
                return iid, None
            except Exception as e:
                err = type(e).__name__ + ": " + str(e).split("?")[0][:200]  # never log the SAS token
                time.sleep(5 * (attempt + 1))
        return iid, err

    with cf.ThreadPoolExecutor(workers) as ex:
        for i, (iid, err) in enumerate(ex.map(one, todo), 1):
            if err:
                failed.append(dict(item_id=iid, error=err))
                print(f"FAILED {iid}: {err}", flush=True)
            if i % 50 == 0:
                rate = i / (time.time() - t0)
                print(f"items {i}/{len(todo)} ({rate:.2f}/s, ~{(len(todo) - i) / rate / 60:.0f} min left)", flush=True)
    pd.DataFrame(failed, columns=["item_id", "error"]).to_csv(os.path.join(out_dir, "failed_items.csv"), index=False)
    return failed


def regroup(out_dir, pixel_ids, nver):
    d = os.path.join(out_dir, "pixels")
    os.makedirs(d, exist_ok=True)
    df = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(out_dir, "items", "*.csv.gz"))], ignore_index=True)
    df["n_versions_same_grd"] = df.item_id.map(nver).fillna(1).astype(int)
    df["dup_group_size"] = df.groupby(["pixel_id", "platform", "datatake_id"]).item_id.transform("size")
    df = df.sort_values(["pixel_id", "acquired_utc", "item_id"])
    written = 0
    for pid, g in df.groupby("pixel_id"):
        g.to_csv(os.path.join(d, f"{pid}.csv.gz"), index=False, compression="gzip")
        written += 1
    return written, sorted(set(pixel_ids) - set(df.pixel_id)), len(df)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pixels_csv")
    ap.add_argument("out_dir")
    ap.add_argument("--search-workers", type=int, default=8)
    ap.add_argument("--read-workers", type=int, default=32)
    ap.add_argument("--cell-deg", type=float, default=0.05)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    px = pd.read_csv(a.pixels_csv)
    t0 = time.time()
    tasks, nver = plan(px, a.out_dir, a.search_workers, a.cell_deg)
    failed = run_items(tasks, a.out_dir, a.read_workers)
    written, missing, nrows = regroup(a.out_dir, px.pixel_id.tolist(), nver)
    files = sorted(glob.glob(os.path.join(a.out_dir, "pixels", "*.csv.gz")))
    manifest = {os.path.basename(f): hashlib.sha256(open(f, "rb").read()).hexdigest() for f in files}
    json.dump(dict(stac=STAC, collection=COLLECTION, datetime=DATETIME, rasterio=rasterio.__version__,
                   gdal=rasterio.__gdal_version__, n_pixels=len(px), pixel_files=written, pixels_without_rows=missing,
                   rows=nrows, failed_items=len(failed), elapsed_s=round(time.time() - t0), files_sha256=manifest),
              open(os.path.join(a.out_dir, "manifest.json"), "w"), indent=1)
    print(f"done: {written} pixel files, {nrows} rows, {len(failed)} failed items, {len(missing)} pixels without rows, "
          f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

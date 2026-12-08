"""B029: export every Sentinel-2 L2A acquisition for a list of pixel centres from Microsoft Planetary Computer.

For each pixel, every 2022-2023 acquisition (datatake x MGRS tile) whose footprint contains the pixel gets one
row. When Planetary Computer holds several processed versions of an acquisition, ESA's reprocessing (S2RP,
Collection-1) is used; otherwise the highest processing baseline, then the latest processing time. The chosen
facility/baseline and the skipped alternatives are recorded on every row.

Values are raw L2A digital numbers of the pixel containing the point in each band's native grid (the same
pixel Earth Engine's B2-grid sampling returns). ESA's BOA_ADD_OFFSET (+1000 from baseline 04.00) is kept in
the raw columns (0 = no data, written empty); `harmonized_*` columns follow Earth Engine's S2_SR_HARMONIZED
(subtract 1000 from 04.00, clamp at 0). If the selected version has no data at a pixel, the next version with
data is used for that pixel and `fallback_from_item_id` records it.

Work is organised by scene: each selected STAC item is opened once per band and read for all pixels inside
it, written to items/<item_id>.csv.gz (resumable), then regrouped into pixels/<pixel_id>.csv.gz.
Only the public STAC API and anonymous SAS token endpoint are used.

usage: mpc_export_s2_raw.py PIXELS_CSV OUT_DIR [--workers N]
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
import urllib.request
from collections import defaultdict

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import transform

STAC = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
SAS = "https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel-2-l2a"
COLLECTION = "sentinel-2-l2a"
DATETIME = "2022-01-01T00:00:00Z/2023-12-31T23:59:59Z"
UA = "SpeciesMapping-B029/1.0 (+https://github.com/siddsach/SpeciesMapping)"
BANDS = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12"]
EXTRA = ["SCL", "AOT", "WVP"]
PROPS = {"s2:mgrs_tile": "mgrs_tile", "platform": "platform", "sat:relative_orbit": "relative_orbit",
         "sat:orbit_state": "orbit_state", "s2:processing_baseline": "processing_baseline",
         "s2:product_uri": "product_uri", "s2:granule_id": "granule_id", "s2:datatake_id": "datatake_id",
         "eo:cloud_cover": "scene_cloud_cover", "s2:mean_solar_zenith": "mean_solar_zenith",
         "s2:mean_solar_azimuth": "mean_solar_azimuth"}
GDAL_ENV = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
                GDAL_HTTP_MAX_RETRY="5", GDAL_HTTP_RETRY_DELAY="2", GDAL_HTTP_USERAGENT=UA,
                GDAL_HTTP_MULTIPLEX="YES", GDAL_HTTP_VERSION="2",
                GDAL_HTTP_TIMEOUT="60", GDAL_HTTP_CONNECTTIMEOUT="20")  # a stalled read fails and is retried


def http_json(url, body=None, retries=6):
    data = json.dumps(body).encode() if body is not None else None
    for a in range(retries):
        try:
            req = urllib.request.Request(url, data=data, headers={"User-Agent": UA, "Content-Type": "application/json"})
            return json.loads(urllib.request.urlopen(req, timeout=90).read())
        except Exception:
            if a == retries - 1:
                raise
            time.sleep(2 ** a)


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


def in_ring(lon, lat, ring):
    """Even-odd ray casting, vectorised over points (lon, lat: numpy arrays)."""
    inside = np.zeros(len(lon), bool)
    j = len(ring) - 1
    for i in range(len(ring)):
        xi, yi = ring[i][:2]
        xj, yj = ring[j][:2]
        if yi != yj:
            cross = ((yi > lat) != (yj > lat)) & (lon < (xj - xi) * (lat - yi) / (yj - yi) + xi)
            inside ^= cross
        j = i
    return inside


def contains(geom, lon, lat):
    polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
    out = np.zeros(len(lon), bool)
    for p in polys:
        hit = in_ring(lon, lat, p[0])
        for h in p[1:]:
            hit &= ~in_ring(lon, lat, h)
        out |= hit
    return out


def facility(item):
    g = item["properties"].get("s2:granule_id") or ""
    parts = g.split("_")
    return parts[5] if len(parts) > 5 else "unknown"


def version_rank(item):
    p = item["properties"]
    return (facility(item) == "S2RP", float(p.get("s2:processing_baseline") or 0), item["id"].split("_")[-1])


def acquisition_key(item):
    return item["id"].split("_")[2], item["properties"]["s2:mgrs_tile"]


def search_tile(tile):
    """Every item of one MGRS tile in the date range (all processed versions of every acquisition)."""
    body = {"collections": [COLLECTION], "datetime": DATETIME, "limit": 1000, "query": {"s2:mgrs_tile": {"eq": tile}}}
    items, page = [], http_json(STAC, body)
    while True:
        items += page.get("features", [])
        nxt = next((l for l in page.get("links", []) if l.get("rel") == "next"), None)
        if not nxt:
            return items
        page = http_json(nxt["href"], nxt.get("body"))


def plan(px, out_dir, workers, cell_deg):
    """Select one version per acquisition and return {item_id: (item, [pixels], alternates)}.

    A spatial search per grid cell only discovers MGRS tiles; each tile is then listed completely, so every version of
    an acquisition is a candidate whichever pixels are in the run. A pixel joins an acquisition if any version's
    footprint contains it; it is read from the top-ranked version and falls back down the ranking where that version
    has no data (read_item). STAC results are cached in stac_items.json.gz so a resubmission reuses the same selection."""
    if cell_deg > 0:
        px = px.assign(cell=(px.lon // cell_deg).astype(int).astype(str) + "_" + (px.lat // cell_deg).astype(int).astype(str))
    else:  # one search per location (pilot behaviour)
        px = px.assign(cell=px.pixel_id.str.rsplit("_", n=1).str[0])
    groups = list(px.groupby("cell"))
    cache = os.path.join(out_dir, "stac_items.json.gz")
    cached = json.load(gzip.open(cache, "rt")) if os.path.exists(cache) else None
    if cached is not None and (cached.get("cell_deg") != cell_deg or set(cached["cell_tiles"]) != {k for k, _ in groups}):
        raise SystemExit(f"{cache} was built for a different pixel list or --cell-deg; use a new OUT_DIR")
    t0 = time.time()
    if cached is None:
        def one(g):
            key, d = g
            pad = 0.0005
            found = search_bbox([d.lon.min() - pad, d.lat.min() - pad, d.lon.max() + pad, d.lat.max() + pad])
            return key, sorted({it["properties"]["s2:mgrs_tile"] for it in found})

        with cf.ThreadPoolExecutor(workers) as ex:
            cell_tiles = {}
            for i, (key, tiles) in enumerate(ex.map(one, groups), 1):
                cell_tiles[key] = tiles
                if i % 100 == 0:
                    print(f"searched {i}/{len(groups)} cells ({time.time() - t0:.0f}s)", flush=True)
        all_tiles = sorted(set().union(*cell_tiles.values()))
        with cf.ThreadPoolExecutor(workers) as ex:
            tile_items = dict(zip(all_tiles, ex.map(search_tile, all_tiles)))
        with gzip.open(cache + ".tmp", "wt") as fh:
            json.dump(dict(cell_deg=cell_deg, cell_tiles=cell_tiles, tile_items=tile_items), fh)
        os.replace(cache + ".tmp", cache)
    else:
        cell_tiles, tile_items = cached["cell_tiles"], cached["tile_items"]
    search_s = round(time.time() - t0)

    tasks, n_items, n_acq = {}, 0, 0
    for tile, its in sorted(tile_items.items()):
        d = px[px.cell.isin([c for c, ts in cell_tiles.items() if tile in ts])]
        lon, lat, pid = d.lon.values, d.lat.values, d.pixel_id.values
        by_acq = defaultdict(list)
        for it in its:
            by_acq[acquisition_key(it)].append(it)
        n_items += len(its)
        for acq, versions in by_acq.items():
            hit = np.zeros(len(d), bool)
            for v in versions:
                w, so, e, n = v["bbox"]
                box = (lon >= w) & (lon <= e) & (lat >= so) & (lat <= n)
                if box.any():
                    sub = np.flatnonzero(box)
                    hit[sub[contains(v["geometry"], lon[sub], lat[sub])]] = True
            if not hit.any():
                continue
            n_acq += 1
            versions.sort(key=version_rank, reverse=True)
            tasks[versions[0]["id"]] = (versions[0], sorted(zip(pid[hit], lon[hit], lat[hit])), versions[1:])
    stats = dict(locations=int(px.pixel_id.str.rsplit("_", n=1).str[0].nunique()), search_cells=len(groups),
                 cell_deg=cell_deg, tiles=len(tile_items), tile_items=n_items, acquisitions=n_acq,
                 selected_items=len(tasks),
                 selected_by_facility=pd.Series([facility(t[0]) for t in tasks.values()]).value_counts().to_dict(),
                 pixel_acquisitions=sum(len(t[1]) for t in tasks.values()), search_seconds=search_s,
                 plan_seconds=round(time.time() - t0), from_cache=cached is not None)
    json.dump(stats, open(os.path.join(out_dir, "plan_summary.json"), "w"), indent=1)
    print("plan:", stats, flush=True)
    return tasks


def harmonize(raw, baseline):
    """Earth Engine S2_SR_HARMONIZED convention: 0 is no data; subtract the 1000 offset from 04.00, clamp at 0."""
    if raw is None or raw == 0:
        return None
    return max(raw - 1000, 0) if baseline >= 4.0 else raw


def item_meta(item, alternates):
    p = item["properties"]
    return {"item_id": item["id"], "acquired_utc": p["datetime"], "facility": facility(item),
            "alternate_item_ids": ";".join(a["id"] for a in alternates), **{v: p.get(k) for k, v in PROPS.items()}}


def read_values(item, pixels, token):
    """{pixel_id: {band: raw DN}} for pixels inside the item's rasters."""
    rows = {pid: {} for pid, _, _ in pixels}
    with rasterio.Env(**GDAL_ENV):
        for b in BANDS + EXTRA:
            a = item["assets"].get(b)
            if not a:
                continue
            with rasterio.open(f"{a['href']}?{token.get()}") as src:
                xs, ys = transform("EPSG:4326", src.crs, [q[1] for q in pixels], [q[2] for q in pixels])
                rc = [src.index(x, y) for x, y in zip(xs, ys)]
                # read each internal COG block that holds pixels exactly once; pixels outside the raster get no value
                bh, bw = src.block_shapes[0]
                byblock = defaultdict(list)
                for (pid, _, _), (r, c) in zip(pixels, rc):
                    if 0 <= r < src.height and 0 <= c < src.width:
                        byblock[(r // bh, c // bw)].append((pid, r, c))
                for (br, bc), members in byblock.items():
                    r0, c0 = br * bh, bc * bw
                    win = src.read(1, window=((r0, min(r0 + bh, src.height)), (c0, min(c0 + bw, src.width))))
                    for pid, r, c in members:
                        rows[pid][b] = int(win[r - r0, c - c0])
    return rows


def has_data(vals):
    return any(vals.get(b) not in (None, 0) for b in BANDS)


def read_item(item, pixels, alternates, token):
    """Read the selected version; for pixels where it has no data, fall back to the next version that does."""
    vals = read_values(item, pixels, token)
    used = {pid: (item, None) for pid, _, _ in pixels}
    missing = [q for q in pixels if not has_data(vals[q[0]])]
    for alt in alternates:
        if not missing:
            break
        alt_vals = read_values(alt, missing, token)
        still = []
        for q in missing:
            if has_data(alt_vals[q[0]]):
                vals[q[0]], used[q[0]] = alt_vals[q[0]], (alt, item["id"])
            else:
                still.append(q)
        missing = still
    out = []
    for pid, lon, lat in pixels:
        src, fallback_from = used[pid]
        others = [v for v in [item] + list(alternates) if v["id"] != src["id"]]
        base = float(src["properties"].get("s2:processing_baseline") or 0)
        row = {"pixel_id": pid, "query_lon": lon, "query_lat": lat, **item_meta(src, others),
               "fallback_from_item_id": fallback_from, "no_data": not has_data(vals[pid])}
        for b in BANDS + EXTRA:
            v = vals[pid].get(b)
            row[b] = None if (b in BANDS and v == 0) else v
        for b in BANDS:
            row[f"harmonized_{b}"] = harmonize(vals[pid].get(b), base)
        out.append(row)
    return out


def run_items(tasks, out_dir, workers):
    d = os.path.join(out_dir, "items")
    os.makedirs(d, exist_ok=True)
    token, t0, failed = Token(), time.time(), []
    todo = [(iid, t) for iid, t in sorted(tasks.items(), key=lambda kv: (kv[1][0]["properties"]["s2:mgrs_tile"], kv[0]))
            if not os.path.exists(os.path.join(d, f"{iid}.csv.gz"))]
    print(f"{len(tasks)} selected items, {len(tasks) - len(todo)} already done, {len(todo)} to read", flush=True)

    def one(job):
        iid, (item, pixels, alts) = job
        for attempt in range(3):
            try:
                df = pd.DataFrame(read_item(item, pixels, alts, token))
                tmp = os.path.join(d, f"{iid}.csv.gz.tmp")
                df.to_csv(tmp, index=False, compression="gzip")
                os.replace(tmp, os.path.join(d, f"{iid}.csv.gz"))
                return iid, None
            except Exception as e:
                err = f"{type(e).__name__}: {str(e)[:200]}"
                time.sleep(5 * (attempt + 1))
        return iid, err

    with cf.ThreadPoolExecutor(workers) as ex:
        for i, (iid, err) in enumerate(ex.map(one, todo), 1):
            if err:
                failed.append(dict(item_id=iid, error=err))
                print(f"FAILED {iid}: {err}", flush=True)
            if i % 200 == 0:
                rate = i / (time.time() - t0)
                print(f"items {i}/{len(todo)} ({rate:.2f}/s, ~{(len(todo) - i) / rate / 60:.0f} min left)", flush=True)
    pd.DataFrame(failed, columns=["item_id", "error"]).to_csv(os.path.join(out_dir, "failed_items.csv"), index=False)
    return failed


def regroup(out_dir, pixel_ids):
    d = os.path.join(out_dir, "pixels")
    os.makedirs(d, exist_ok=True)
    df = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(out_dir, "items", "*.csv.gz"))], ignore_index=True)
    df = df.sort_values(["pixel_id", "acquired_utc", "mgrs_tile"])
    written = 0
    for pid, g in df.groupby("pixel_id"):
        g.to_csv(os.path.join(d, f"{pid}.csv.gz"), index=False, compression="gzip")
        written += 1
    missing = sorted(set(pixel_ids) - set(df.pixel_id))
    return written, missing, len(df)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pixels_csv")
    ap.add_argument("out_dir")
    ap.add_argument("--search-workers", type=int, default=8)
    ap.add_argument("--read-workers", type=int, default=48)
    ap.add_argument("--cell-deg", type=float, default=0.05, help="STAC search grid cell; 0 = one search per location")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    px = pd.read_csv(a.pixels_csv)
    t0 = time.time()
    tasks = plan(px, a.out_dir, a.search_workers, a.cell_deg)
    failed = run_items(tasks, a.out_dir, a.read_workers)
    written, missing, nrows = regroup(a.out_dir, px.pixel_id.tolist())
    files = sorted(glob.glob(os.path.join(a.out_dir, "pixels", "*.csv.gz")))
    manifest = {os.path.basename(f): hashlib.sha256(open(f, "rb").read()).hexdigest() for f in files}
    json.dump(dict(stac=STAC, collection=COLLECTION, datetime=DATETIME, version_rule="S2RP first, then max baseline, then latest processing time",
                   rasterio=rasterio.__version__, gdal=rasterio.__gdal_version__, n_pixels=len(px), pixel_files=written,
                   pixels_without_rows=missing, rows=nrows, failed_items=len(failed), elapsed_s=round(time.time() - t0),
                   files_sha256=manifest), open(os.path.join(a.out_dir, "manifest.json"), "w"), indent=1)
    print(f"done: {written} pixel files, {nrows} rows, {len(failed)} failed items, {len(missing)} pixels without rows, "
          f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

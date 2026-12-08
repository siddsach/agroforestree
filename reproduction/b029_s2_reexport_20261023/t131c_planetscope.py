"""B029 T131c: PlanetScope re-export (every PSScene acquisition 2022-2023) for a list of pixel centres.

Subcommands (all resumable; OUT_DIR holds every intermediate):
  search PIXELS_CSV OUT_DIR   Data API search per 0.05 deg cell -> items.parquet (properties, footprint, assets,
                              permissions) and pixel_items.parquet (item footprint contains the pixel centre).
  plan   OUT_DIR [--exclude-rows DIR]
                              per 0.05 deg cell: pixel boxes (centre +-HALF_M) merged until disjoint, grouped into
                              MultiPolygon clip AOIs of <= 300 boxes (Orders API vertex limit), so each scene is
                              ordered about once per cell (as the historical pipeline); orders of <= 500 items ->
                              plan.json with AOI area and item counts (quota projection). --exclude-rows skips
                              (pixel, item) pairs already delivered (earlier stage's rows/*.parquet).
  order  OUT_DIR [--max-orders N] [--concurrent N]
                              submit each planned order (PSScene, bundle analytic_8b_sr_udm2 with fallback
                              analytic_sr_udm2 = 4-band SR, clip tool, single zip), poll >= 60 s apart, download
                              the zip, extract rows. Never resubmits an order whose id is recorded.
  summarize OUT_DIR           rows/coverage/quota summary.

Extracted row = (pixel, item) where the item has data at the pixel: the PlanetScope pixel containing the pixel centre
(point sampling as for S2/S1; `centre_valid`),
all SR bands (8-band names; 4-band rows fill blue/green/red/nir), 3x3 mean of each band (valid pixels only),
UDM2 bands of the centre pixel and 3x3 clear count, plus per-row provenance (item id, instrument, satellite,
acquired UTC, sun/view angles, cloud/clear percent, quality, publishing stage, strip, asset type, order id);
Planet test-quality and preview-publishing rows are kept and flagged (flag_test_quality, flag_preview).
Items without an SR asset or without download permission are listed, not ordered.
The API key is read from PL_API_KEY and never printed or written.
"""
import argparse
import concurrent.futures as cf
import glob
import hashlib
import json
import math
import os
import sys
import threading
import time
import zipfile

import numpy as np
import pandas as pd
import requests

DATA_URL = "https://api.planet.com/data/v1"
ORDERS_URL = "https://api.planet.com/compute/ops/orders/v2"
SUBS_URL = "https://api.planet.com/auth/v1/experimental/public/my/subscriptions"
START, END = "2022-01-01T00:00:00Z", "2024-01-01T00:00:00Z"  # end exclusive -> includes 2023-12-31
CELL_DEG = 0.05
HALF_M = 15.0          # clip box half-size around the pixel centre (3x3 PlanetScope pixels need +-4.5 m)
MAX_ITEMS = 500
BUNDLE = "analytic_8b_sr_udm2,analytic_sr_udm2"
B8 = ["coastal_blue", "blue", "green_i", "green", "yellow", "red", "rededge", "nir"]
B4 = ["blue", "green", "red", "nir"]
UDM2 = ["udm2_clear", "udm2_snow", "udm2_shadow", "udm2_light_haze", "udm2_heavy_haze", "udm2_cloud",
        "udm2_confidence", "udm2_udm1"]
PROPS = ["acquired", "instrument", "satellite_id", "sun_azimuth", "sun_elevation", "view_angle", "satellite_azimuth",
         "cloud_cover", "clear_percent", "visible_percent", "quality_category", "publishing_stage", "strip_id",
         "ground_control", "pixel_resolution", "item_type"]
PLAN_ID = 3407  # E&R Departmental or Campus Package (PlanetScope quota)
# Quota guard: stop submitting if quota_used rises faster than the plan's per-item clip-area
# projection (sum of aoi_km2 x items of orders submitted or in flight since the run started) or nears 30,000 km2.
QUOTA_CAP_USED = 25000.0
QUOTA_RATE_FACTOR, QUOTA_RATE_SLACK_KM2 = 1.10, 1.0


def session():
    s = requests.Session()
    s.auth = (os.environ["PL_API_KEY"], "")
    return s


def req(s, method, url, **kw):
    for attempt in range(8):
        try:
            r = s.request(method, url, timeout=120, **kw)
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(min(60, 2 ** attempt))
                continue
            return r
        except requests.RequestException:
            time.sleep(min(60, 2 ** attempt))
    raise RuntimeError(f"{method} {url} failed after retries")


def quota(s):
    subs = req(s, "GET", SUBS_URL).json()
    q = [x for x in subs if x.get("plan_id") == PLAN_ID][0]
    return dict(quota_sqkm=q["quota_sqkm"], quota_used=q["quota_used"], time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))


def box(lon, lat, half_m):
    dlat = half_m / 111320.0
    dlon = half_m / (111320.0 * math.cos(math.radians(lat)))
    return lon - dlon, lat - dlat, lon + dlon, lat + dlat


def rect_geojson(w, s_, e, n):
    return {"type": "Polygon", "coordinates": [[[w, s_], [e, s_], [e, n], [w, n], [w, s_]]]}


def aoi_geojson(aoi):
    """aoi: one [w, s, e, n] rectangle (stage A plans) or a list of disjoint rectangles -> MultiPolygon."""
    if not isinstance(aoi[0], (list, tuple)):
        return rect_geojson(*aoi)
    return {"type": "MultiPolygon", "coordinates": [rect_geojson(*r)["coordinates"] for r in aoi]}


BOXES_PER_AOI = 300  # 5 vertices per box, Orders API limit 1500 vertices


def rect_km2(w, s_, e, n):
    return (e - w) * 111.32 * math.cos(math.radians((s_ + n) / 2)) * (n - s_) * 111.32


def point_in_geom(lon, lat, geom):
    polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
    for poly in polys:
        ring = np.asarray(poly[0])
        x, y = ring[:, 0], ring[:, 1]
        inside = False
        j = len(ring) - 1
        for i in range(len(ring)):
            if ((y[i] > lat) != (y[j] > lat)) and lon < (x[j] - x[i]) * (lat - y[i]) / (y[j] - y[i] + 1e-300) + x[i]:
                inside = not inside
            j = i
        if inside:
            return True
    return False


# ----------------------------------------------------------------------------------------------------- search
def search_cell(s, cell, g):
    w, s_, e, n = g.lon.min(), g.lat.min(), g.lon.max(), g.lat.max()
    w, s_, e, n = box(w, s_, HALF_M)[0], box(w, s_, HALF_M)[1], box(e, n, HALF_M)[2], box(e, n, HALF_M)[3]
    body = {"item_types": ["PSScene"], "filter": {"type": "AndFilter", "config": [
        {"type": "GeometryFilter", "field_name": "geometry", "config": rect_geojson(w, s_, e, n)},
        {"type": "DateRangeFilter", "field_name": "acquired", "config": {"gte": START, "lt": END}}]}}
    r = req(s, "POST", f"{DATA_URL}/quick-search?_page_size=250", json=body)
    r.raise_for_status()
    res = r.json()
    feats = res["features"]
    while res["_links"].get("_next"):
        res = req(s, "GET", res["_links"]["_next"]).json()
        feats += res["features"]
    items, links = [], []
    for f in feats:
        p = f["properties"]
        a8, a4 = "ortho_analytic_8b_sr" in f["assets"], "ortho_analytic_4b_sr" in f["assets"]
        perm = set(f.get("_permissions", []))
        items.append(dict(item_id=f["id"], cell=cell, **{k: p.get(k) for k in PROPS},
                          has_8b_sr=a8, has_4b_sr=a4, has_udm2="ortho_udm2" in f["assets"],
                          dl_8b_sr="assets.ortho_analytic_8b_sr:download" in perm,
                          dl_4b_sr="assets.ortho_analytic_4b_sr:download" in perm,
                          geometry=json.dumps(f["geometry"])))
        for r_ in g.itertuples():
            if point_in_geom(r_.lon, r_.lat, f["geometry"]):
                links.append(dict(pixel_id=r_.pixel_id, item_id=f["id"]))
    return cell, items, links


def cmd_search(a):
    os.makedirs(a.out, exist_ok=True)
    px = pd.read_csv(a.pixels)[["pixel_id", "lon", "lat"]]
    px["cell"] = (np.floor(px.lat / CELL_DEG).astype(int).astype(str) + "_" +
                  np.floor(px.lon / CELL_DEG).astype(int).astype(str))
    px.to_csv(f"{a.out}/pixels.csv", index=False)
    done_dir = f"{a.out}/search_cells"
    os.makedirs(done_dir, exist_ok=True)
    todo = [(c, g) for c, g in px.groupby("cell") if not os.path.exists(f"{done_dir}/{c}.json")]
    s = session()
    n_req = 0
    with cf.ThreadPoolExecutor(a.workers) as ex:
        for i, (cell, items, links) in enumerate(ex.map(lambda cg: search_cell(s, *cg), todo), 1):
            json.dump(dict(items=items, links=links), open(f"{done_dir}/{cell}.json", "w"))
            if i % 50 == 0:
                print(f"search {i}/{len(todo)} cells", flush=True)
    items, links = [], []
    for f in sorted(glob.glob(f"{done_dir}/*.json")):
        d = json.load(open(f))
        items += d["items"]
        links += d["links"]
    it = pd.DataFrame(items).drop_duplicates("item_id")
    it.to_parquet(f"{a.out}/items.parquet", index=False)
    pl = pd.DataFrame(links).drop_duplicates()
    pl.to_parquet(f"{a.out}/pixel_items.parquet", index=False)
    print(f"cells {px.cell.nunique()} items {len(it)} pixel-item pairs {len(pl)} pixels with items {pl.pixel_id.nunique()}/{len(px)}")


# ------------------------------------------------------------------------------------------------------- plan
def merge_rects(rects):
    """rects: list of [w, s, e, n, members]; merge overlapping rectangles until disjoint."""
    changed = True
    while changed:
        changed = False
        out = []
        for r in rects:
            for o in out:
                if r[0] <= o[2] and o[0] <= r[2] and r[1] <= o[3] and o[1] <= r[3]:
                    o[0], o[1], o[2], o[3] = min(o[0], r[0]), min(o[1], r[1]), max(o[2], r[2]), max(o[3], r[3])
                    o[4] += r[4]
                    changed = True
                    break
            else:
                out.append(r)
        rects = out
    return rects


def cmd_plan(a):
    px = pd.read_csv(f"{a.out}/pixels.csv")
    it = pd.read_parquet(f"{a.out}/items.parquet")
    pl = pd.read_parquet(f"{a.out}/pixel_items.parquet").merge(it, on="item_id")
    orderable = (pl.has_8b_sr & pl.dl_8b_sr) | (pl.has_4b_sr & pl.dl_4b_sr)
    pl[~orderable][["pixel_id", "item_id", "instrument", "acquired", "has_8b_sr", "has_4b_sr", "dl_8b_sr", "dl_4b_sr"]] \
        .to_csv(f"{a.out}/pixel_items_not_orderable.csv", index=False)
    pl = pl[orderable]
    n_excluded = 0
    if a.exclude_rows:
        done = pd.concat([pd.read_parquet(f, columns=["pixel_id", "item_id", "covered"])
                          for f in sorted(glob.glob(f"{a.exclude_rows}/*.parquet"))], ignore_index=True)
        key = set(zip(done.pixel_id, done.item_id))
        keep = np.array([k not in key for k in zip(pl.pixel_id, pl.item_id)])
        n_excluded = int((~keep).sum())
        pl = pl[keep]
    by_pix = pl.groupby("pixel_id").item_id.apply(set).to_dict()
    orders = []
    for cell, g in px.groupby("cell"):
        rects = merge_rects([[*box(r.lon, r.lat, HALF_M), [r.pixel_id]] for r in g.itertuples()])
        for k in range(0, len(rects), BOXES_PER_AOI):
            group = rects[k:k + BOXES_PER_AOI]
            members = [m for r in group for m in r[4]]
            ids = sorted(set().union(*[by_pix.get(m, set()) for m in members]))
            for b in range(0, len(ids), MAX_ITEMS):
                orders.append(dict(name=f"b029_t131c_mp_{cell}_g{k // BOXES_PER_AOI}_b{b // MAX_ITEMS}", cell=cell,
                                   aoi=[r[:4] for r in group], aoi_km2=sum(rect_km2(*r[:4]) for r in group),
                                   pixels=members, item_ids=ids[b:b + MAX_ITEMS]))
    plan = dict(half_m=HALF_M, bundle=BUNDLE, excluded_delivered_pairs=n_excluded, pixel_item_pairs_to_order=len(pl),
                pixel_item_pairs_x_box_km2=float(len(pl) * rect_km2(*box(0.0, 20.0, HALF_M))), n_orders=len(orders), n_items_ordered=sum(len(o["item_ids"]) for o in orders),
                aoi_km2_total=sum(o["aoi_km2"] for o in orders),
                aoi_km2_x_items=sum(o["aoi_km2"] * len(o["item_ids"]) for o in orders), orders=orders)
    json.dump(plan, open(f"{a.out}/{a.plan_name}", "w"), indent=1)
    print({k: v for k, v in plan.items() if k != "orders"})


# ------------------------------------------------------------------------------------------------------ order
def extract_zip(zpath, order, items, out_parquet):
    """Windowed reads (clip rasters of MultiPolygon AOIs span the whole cell, mostly nodata). One row per (pixel, SR
    file) where the pixel centre lies inside the raster and its 3x3 window has a valid value."""
    px = pd.read_csv(os.path.join(os.path.dirname(os.path.dirname(out_parquet)), "pixels.csv")).set_index("pixel_id")
    import rasterio
    from rasterio.warp import transform
    from rasterio.windows import Window
    rows = []
    with zipfile.ZipFile(zpath) as z:
        names = z.namelist()
    sr = [n for n in names if n.endswith(".tif") and "_3B_AnalyticMS_SR" in n]  # _SR_8b_clip.tif or _SR_clip.tif
    pix = order["pixels"]
    lons, lats = px.loc[pix, "lon"].tolist(), px.loc[pix, "lat"].tolist()
    xy_cache = {}
    for n in sr:
        base = os.path.basename(n)
        item_id = base.split("_3B_")[0]
        is8 = "_AnalyticMS_SR_8b" in base
        names_b = B8 if is8 else B4
        udm = [m for m in names if m.endswith(".tif") and "udm2" in m and os.path.basename(m).startswith(item_id + "_3B_")]
        meta = items.get(item_id, {})
        ds = rasterio.open(f"/vsizip/{zpath}/{n}")
        du = rasterio.open(f"/vsizip/{zpath}/{udm[0]}") if udm else None
        nod = ds.nodata if ds.nodata is not None else 0
        crs, tf, H, W = ds.crs, ds.transform, ds.height, ds.width
        if str(crs) not in xy_cache:
            xy_cache[str(crs)] = transform("EPSG:4326", crs, lons, lats)
        xs, ys = xy_cache[str(crs)]
        for pid, x, y in zip(pix, xs, ys):
            col, row = ~tf * (x, y)
            row, col = int(math.floor(row)), int(math.floor(col))
            if not (0 <= row < H and 0 <= col < W):
                continue
            r0, c0 = max(row - 1, 0), max(col - 1, 0)
            win = Window(c0, r0, min(col + 2, W) - c0, min(row + 2, H) - r0)
            a = ds.read(window=win).astype("float32")
            valid = ~np.all(a == nod, axis=0)
            if not valid.any():
                continue
            cr, cc = row - r0, col - c0
            rec = dict(pixel_id=pid, item_id=item_id, order_id=order["order_id"],
                       asset_type="ortho_analytic_8b_sr" if is8 else "ortho_analytic_4b_sr",
                       ps_crs=str(crs), ps_px_x=tf.c + (col + 0.5) * tf.a, ps_px_y=tf.f + (row + 0.5) * tf.e,
                       centre_valid=bool(valid[cr, cc]), n_valid_3x3=int(valid.sum()), **{k: meta.get(k) for k in PROPS},
                       flag_test_quality=meta.get("quality_category") == "test",
                       flag_preview=meta.get("publishing_stage") == "preview")
            for bi, bn in enumerate(names_b):
                rec[bn] = float(a[bi, cr, cc]) if valid[cr, cc] else np.nan
                rec[f"{bn}_3x3_mean"] = float(a[bi][valid].mean())
            if du is not None and du.shape == ds.shape:
                u = du.read(window=win).astype("float32")
                for ui, un in enumerate(UDM2[:u.shape[0]]):
                    rec[un] = float(u[ui, cr, cc])
                rec["udm2_clear_3x3"] = int(u[0][valid].sum())
            rows.append(rec)
        ds.close()
        if du is not None:
            du.close()
    df = pd.DataFrame(rows)
    for c in B8 + [f"{b}_3x3_mean" for b in B8] + UDM2:
        if c not in df:
            df[c] = np.nan
    df.to_parquet(out_parquet + ".tmp", index=False)
    os.replace(out_parquet + ".tmp", out_parquet)
    return len(df), len(sr)


def run_order(s, o, out, items, log, guard=None):
    rec_path = f"{out}/orders/{o['name']}.json"
    rec = json.load(open(rec_path)) if os.path.exists(rec_path) else {}
    if rec.get("extracted"):
        return rec
    if guard is not None and not rec.get("order_id") and guard["stop"].is_set():
        return dict(name=o["name"], skipped="quota_guard")
    if guard is not None and (not rec.get("order_id") or "state" not in rec):
        with guard["lock"]:
            guard["projected_km2"] += o["aoi_km2"] * len(o["item_ids"])
            guard["items"] += len(o["item_ids"])
    if not rec.get("order_id"):
        body = {"name": o["name"], "order_type": "partial",
                "products": [{"item_ids": o["item_ids"], "item_type": "PSScene", "product_bundle": BUNDLE}],
                "tools": [{"clip": {"aoi": aoi_geojson(o["aoi"])}}],
                "delivery": {"archive_type": "zip", "single_archive": True, "archive_filename": "{{name}}.zip"}}
        r = req(s, "POST", ORDERS_URL, json=body)
        if r.status_code not in (200, 202):
            rec = dict(name=o["name"], submit_status=r.status_code, submit_error=r.text[:2000])
            json.dump(rec, open(rec_path, "w"), indent=1)
            log(f"{o['name']} submit failed {r.status_code}")
            return rec
        rec = dict(name=o["name"], order_id=r.json()["id"], submitted=time.time(), n_items=len(o["item_ids"]),
                   aoi_km2=o["aoi_km2"])
        json.dump(rec, open(rec_path, "w"), indent=1)
    while True:
        st = req(s, "GET", f"{ORDERS_URL}/{rec['order_id']}").json()
        if st["state"] in ("success", "partial", "failed", "cancelled"):
            break
        time.sleep(60)
    rec.update(state=st["state"], last_message=st.get("last_message"), finished=time.time())
    results = (st.get("_links") or {}).get("results") or []
    zips = [x for x in results if x["name"].endswith(".zip")]
    if st["state"] in ("success", "partial") and zips:
        zpath = f"{out}/zips/{o['name']}.zip"
        if not os.path.exists(zpath):
            with req(s, "GET", zips[0]["location"], stream=True) as r:
                r.raise_for_status()
                with open(zpath + ".tmp", "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            os.replace(zpath + ".tmp", zpath)
        rec["zip_sha256"] = hashlib.sha256(open(zpath, "rb").read()).hexdigest()
        rec["zip_bytes"] = os.path.getsize(zpath)
        o = dict(o, order_id=rec["order_id"])
        rec["rows"], rec["sr_files"] = extract_zip(zpath, o, items, f"{out}/rows/{o['name']}.parquet")
        rec["extracted"] = True
    json.dump(rec, open(rec_path, "w"), indent=1)
    log(f"{o['name']} {rec.get('state')} items {rec.get('n_items')} sr_files {rec.get('sr_files')} rows {rec.get('rows')}")
    return rec


def cmd_order(a):
    for d in ["orders", "zips", "rows"]:
        os.makedirs(f"{a.out}/{d}", exist_ok=True)
    plan = json.load(open(f"{a.out}/{a.plan_name}"))
    it = pd.read_parquet(f"{a.out}/items.parquet").set_index("item_id")
    items = {k: {p: v[p] for p in PROPS} for k, v in it.iterrows()}
    s = session()
    q0 = quota(s)
    json.dump(q0, open(f"{a.out}/quota_before_{int(time.time())}.json", "w"))
    print("quota before", q0, flush=True)
    todo = plan["orders"][:a.max_orders] if a.max_orders else plan["orders"]
    guard = dict(stop=threading.Event(), done=threading.Event(), lock=threading.Lock(), projected_km2=0.0, items=0)

    def check():
        q = quota(s)
        with guard["lock"]:
            proj, n = guard["projected_km2"], guard["items"]
        rise = q["quota_used"] - q0["quota_used"]
        allowed = QUOTA_RATE_FACTOR * proj + QUOTA_RATE_SLACK_KM2
        rec = dict(q, rise_km2=rise, projected_km2=proj, allowed_km2=allowed, items_submitted=n)
        with open(f"{a.out}/quota_log.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        if q["quota_used"] >= QUOTA_CAP_USED or rise > allowed:
            rec["reason"] = "cap" if q["quota_used"] >= QUOTA_CAP_USED else "rate"
            json.dump(rec, open(f"{a.out}/quota_stop_{int(time.time())}.json", "w"), indent=1)
            print("QUOTA GUARD STOP", rec, flush=True)
            guard["stop"].set()

    def watch():
        while not guard["done"].wait(a.quota_check_s):
            try:
                check()
            except Exception as e:  # a failed quota read is logged, not fatal; the next check retries
                print("quota check failed", repr(e), flush=True)

    w = threading.Thread(target=watch, daemon=True)
    w.start()
    with cf.ThreadPoolExecutor(a.concurrent) as ex:
        list(ex.map(lambda o: run_order(s, o, a.out, items, lambda m: print(m, flush=True), guard), todo))
    guard["done"].set()
    check()
    q1 = quota(s)
    json.dump(q1, open(f"{a.out}/quota_after_{int(time.time())}.json", "w"))
    print("quota after", q1, flush=True)
    if guard["stop"].is_set():
        sys.exit(3)


def cmd_summarize(a):
    plan = json.load(open(f"{a.out}/{a.plan_name}"))
    recs = [json.load(open(f)) for f in sorted(glob.glob(f"{a.out}/orders/*.json"))]
    rows = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{a.out}/rows/*.parquet"))], ignore_index=True)
    px = pd.read_csv(f"{a.out}/pixels.csv")
    pl = pd.read_parquet(f"{a.out}/pixel_items.parquet")
    got = set(zip(rows.pixel_id, rows.item_id))
    want = set(zip(pl.pixel_id, pl.item_id))
    qs = sorted(glob.glob(f"{a.out}/quota_*.json"), key=os.path.getmtime)
    summ = dict(
        pixels=len(px), pixels_with_rows=int(rows.pixel_id.nunique()), rows=len(rows),
        rows_centre_valid=int(rows.centre_valid.sum()) if "centre_valid" in rows else int(rows.covered.sum()), pixel_item_pairs_searched=len(want),
        pairs_delivered=len(got & want), pairs_missing=len(want - got),
        orders=len(recs), order_states=pd.Series([r.get("state", r.get("submit_status")) for r in recs]).value_counts().to_dict(),
        items_ordered=plan["n_items_ordered"], aoi_km2_x_items_planned=plan["aoi_km2_x_items"],
        asset_type=rows.asset_type.value_counts().to_dict(), instrument=rows.instrument.value_counts().to_dict(),
        quality=rows.quality_category.value_counts().to_dict(), publishing=rows.publishing_stage.value_counts().to_dict(),
        acquisitions_per_pixel=rows.groupby("pixel_id").size().describe().round(1).to_dict(),
        udm2_clear_share=float((rows.udm2_clear == 1).mean()), zip_bytes=sum(r.get("zip_bytes", 0) for r in recs),
        quota_files=[json.load(open(q)) | dict(file=os.path.basename(q)) for q in qs])
    pd.DataFrame(sorted(want - got), columns=["pixel_id", "item_id"]).to_csv(f"{a.out}/pairs_missing.csv", index=False)
    json.dump(summ, open(f"{a.out}/summary.json", "w"), indent=1, default=str)
    print(json.dumps(summ, indent=1, default=str))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("search"); p.add_argument("pixels"); p.add_argument("out"); p.add_argument("--workers", type=int, default=6)
    p = sp.add_parser("plan"); p.add_argument("out"); p.add_argument("--exclude-rows", default="")
    p.add_argument("--plan-name", default="plan.json")
    p = sp.add_parser("order"); p.add_argument("out"); p.add_argument("--max-orders", type=int, default=0)
    p.add_argument("--plan-name", default="plan.json")
    p.add_argument("--concurrent", type=int, default=10)
    p.add_argument("--quota-check-s", type=int, default=600)
    p = sp.add_parser("summarize"); p.add_argument("out"); p.add_argument("--plan-name", default="plan.json")
    a = ap.parse_args()
    dict(search=cmd_search, plan=cmd_plan, order=cmd_order, summarize=cmd_summarize)[a.cmd](a)


if __name__ == "__main__":
    main()

"""B029 T131b diagnostic: which S1 product is correctly placed? Use Sentinel-2 as the geolocation reference.

Per pilot pixel and pass direction: temporal-mean RTC VH/VV (linear, then dB) and median S2 NDVI over clear
scenes, both warped onto the same 10 m S2 grid around the pixel. Find the integer shift (dy, dx) of the RTC
image that maximises spatial correlation with S2 (plus a sub-pixel parabola refinement). Convention:
RTC[i+dy, j+dx] ~ S2[i, j], i.e. RTC content appears displaced by (dy, dx) rows/cols from where S2 has it.
Rows increase southward, columns eastward.

Compare with the RTC-vs-historical offset d found earlier (historical centre ~ RTC at d):
  RTC shift ~ (0, 0) vs S2  -> RTC correctly placed; historical sampled at d (off the tree).
  RTC shift ~ d vs S2       -> historical correctly placed; RTC displaced.

usage: s1_geolocation_vs_s2.py S1_PILOT_DIR S2_JOINED_PIXELS_DIR OUT_DIR [--pixels N]
"""
import argparse
import concurrent.futures as cf
import glob
import json
import os

import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform

import mpc_export_s1_rtc as s1
import mpc_export_s2_raw as s2

H = 10        # half-size: 21x21 grid
SHIFT = 3     # search +-3 px
N_S2 = 12     # clear S2 scenes per pixel
N_S1 = 30     # RTC scenes per pixel per pass


def by_ids(stac_mod, collection, ids):
    out = []
    for i in range(0, len(ids), 50):
        out += stac_mod.http_json(s2.STAC, {"collections": [collection], "ids": ids[i:i + 50], "limit": 100})["features"]
    return {f["id"]: f for f in out}


def grid_for(lon, lat, href):
    """21x21 S2-aligned 10 m grid (CRS, transform) centred on the S2 pixel containing the point."""
    with rasterio.open(href) as src:
        (x,), (y,) = transform("EPSG:4326", src.crs, [lon], [lat])
        r, c = src.index(x, y)
        x0, y0 = src.transform * (c - H, r - H)
        return src.crs, from_origin(x0, y0, 10, 10)


def warp(href, crs, tf, resampling, nodata=None):
    with rasterio.open(href) as src:
        with WarpedVRT(src, crs=crs, transform=tf, width=2 * H + 1, height=2 * H + 1, resampling=resampling,
                       src_nodata=nodata if nodata is not None else src.nodata, nodata=np.nan, dtype="float32") as v:
            return v.read(1)


def best_shift(ref, mov):
    """Shift (dy, dx) maximising corr(ref[core], mov[core shifted]); returns int shift, subpixel shift, peak r, grid."""
    core = slice(SHIFT, 2 * H + 1 - SHIFT)
    a = ref[core, core]
    grid = np.full((2 * SHIFT + 1, 2 * SHIFT + 1), np.nan)
    for dy in range(-SHIFT, SHIFT + 1):
        for dx in range(-SHIFT, SHIFT + 1):
            b = mov[SHIFT + dy:2 * H + 1 - SHIFT + dy, SHIFT + dx:2 * H + 1 - SHIFT + dx]
            ok = np.isfinite(a) & np.isfinite(b)
            if ok.sum() > 50 and a[ok].std() > 0 and b[ok].std() > 0:
                grid[dy + SHIFT, dx + SHIFT] = np.corrcoef(a[ok], b[ok])[0, 1]
    if np.all(np.isnan(grid)):
        return None
    iy, ix = np.unravel_index(np.nanargmax(grid), grid.shape)

    def refine(v, i):
        if 0 < i < len(v) - 1 and np.all(np.isfinite(v[i - 1:i + 2])):
            den = v[i - 1] - 2 * v[i] + v[i + 1]
            return i + (0.5 * (v[i - 1] - v[i + 1]) / den if den != 0 else 0)
        return float(i)
    sy, sx = refine(grid[:, ix], iy) - SHIFT, refine(grid[iy, :], ix) - SHIFT
    return (int(iy - SHIFT), int(ix - SHIFT)), (float(sy), float(sx)), float(grid[iy, ix]), grid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("s1_pilot")
    ap.add_argument("s2_joined")
    ap.add_argument("out_dir")
    ap.add_argument("--pixels", type=int, default=60)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    s1rows = pd.concat([pd.read_csv(f) for f in glob.glob(f"{a.s1_pilot}/export/pixels/*.csv.gz")], ignore_index=True)
    s1rows = s1rows[~s1rows.no_data.astype(bool)]
    pids = sorted(s1rows.pixel_id.unique())
    meta = s1rows.groupby("pixel_id").agg(lon=("query_lon", "first"), lat=("query_lat", "first")).reset_index()
    meta["region"] = np.where(meta.lat > 20, "Rajasthan", "Karnataka")
    meta = pd.concat([g.sample(min(len(g), a.pixels // 2), random_state=0) for _, g in meta.groupby("region")])
    tok2, tok1 = s2.Token(), s1.Token()

    def one(p):
        f2 = os.path.join(a.s2_joined, f"{p.pixel_id}.csv.gz")
        if not os.path.exists(f2):
            return []
        r2 = pd.read_csv(f2)
        src_col = "source" if "source" in r2 else None
        r2 = r2[(r2.cs_cdf >= 0.8) & ~r2.no_data.astype(bool)]
        if src_col:
            r2 = r2[~r2[src_col].astype(str).str.contains("earth", case=False)]  # MPC scenes only (assets readable)
        r2 = r2.sort_values("cs_cdf", ascending=False).drop_duplicates("item_id")
        if len(r2) < 5:
            return []
        pick = r2.iloc[np.linspace(0, len(r2) - 1, min(N_S2, len(r2))).astype(int)]
        items2 = by_ids(s2, "sentinel-2-l2a", pick.item_id.tolist())
        first = next(iter(items2.values()))
        crs, tf = grid_for(p.lon, p.lat, f"{first['assets']['B04']['href']}?{tok2.get()}")
        ndvi = []
        with rasterio.Env(**s2.GDAL_ENV):
            for it in items2.values():
                try:
                    red = warp(f"{it['assets']['B04']['href']}?{tok2.get()}", crs, tf, Resampling.nearest, 0)
                    nir = warp(f"{it['assets']['B08']['href']}?{tok2.get()}", crs, tf, Resampling.nearest, 0)
                    with np.errstate(invalid="ignore", divide="ignore"):
                        ndvi.append((nir - red) / (nir + red))
                except Exception:
                    pass
        if len(ndvi) < 5:
            return []
        ref = np.nanmedian(np.stack(ndvi), axis=0)
        out = []
        rows1 = s1rows[s1rows.pixel_id == p.pixel_id]
        for orbit, g in rows1.groupby("orbit_state"):
            g = g.iloc[np.linspace(0, len(g) - 1, min(N_S1, len(g))).astype(int)]
            items1 = by_ids(s1, "sentinel-1-rtc", g.item_id.tolist())
            stacks = {"vh": [], "vv": []}
            with rasterio.Env(**s1.ENV):
                for it in items1.values():
                    for pol in ("vh", "vv"):
                        try:
                            stacks[pol].append(warp(f"{it['assets'][pol]['href']}?{tok1.get()}", crs, tf, Resampling.bilinear, s1.NODATA))
                        except Exception:
                            pass
            for pol, st in stacks.items():
                if len(st) < 8:
                    continue
                mean_db = 10 * np.log10(np.nanmean(np.stack(st), axis=0))
                res = best_shift(ref, mean_db)
                if res is None:
                    continue
                (dy, dx), (sy, sx), r, grid = res
                out.append(dict(pixel_id=p.pixel_id, region=p.region, orbit=orbit, pol=pol, n_s1=len(st), n_s2=len(ndvi),
                                dy=dy, dx=dx, sub_dy=sy, sub_dx=sx, peak_r=r, r_at_zero=float(grid[SHIFT, SHIFT])))
        return out

    with cf.ThreadPoolExecutor(12) as ex:
        res = pd.DataFrame([x for lst in ex.map(one, meta.itertuples()) for x in lst])
    res.to_csv(os.path.join(a.out_dir, "per_pixel_shifts.csv"), index=False)
    good = res[res.peak_r >= 0.3]
    summ = {}
    for (orbit, pol), g in good.groupby(["orbit", "pol"]):
        summ[f"{orbit}/{pol}"] = dict(n=len(g), median_sub_dy=round(float(g.sub_dy.median()), 2), median_sub_dx=round(float(g.sub_dx.median()), 2),
                                      share_zero_shift=round(float(((g.dy == 0) & (g.dx == 0)).mean()), 2),
                                      top_int_shifts=g.assign(s=list(zip(g.dy, g.dx))).s.astype(str).value_counts().head(5).to_dict(),
                                      median_peak_r=round(float(g.peak_r.median()), 2), median_r_at_zero=round(float(g.r_at_zero.median()), 2))
    summ["rows_total"], summ["rows_peak_r_ge_0.3"] = len(res), len(good)
    summ["reference_rtc_vs_historical_offset"] = "descending: 1-2 px west (dx -1..-2, dy 0); ascending: ~1 px north (dy -1, dx 0..-1)"
    json.dump(summ, open(os.path.join(a.out_dir, "summary.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()

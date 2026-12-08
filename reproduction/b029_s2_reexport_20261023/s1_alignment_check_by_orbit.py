"""B029 T131b diagnostic: is the RTC-vs-historical S1 disagreement speckle/processing or pixel misalignment?

For a sample of pilot pixels, read a 5x5 RTC window per matched acquisition and compare with the historical
single-pixel series: which offset tracks history best over time, and does spatial averaging raise agreement?

usage: s1_alignment_check.py MATCHED_ROWS_CSV_GZ OUT_DIR [--pixels N]
"""
import argparse
import concurrent.futures as cf
import json
import os

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import transform

import mpc_export_s1_rtc as s1

R = 2  # 5x5 window half-width


def db(x):
    x = np.asarray(x, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(x > 0, 10 * np.log10(x), np.nan)


def read_window(item, lon, lat, token, pol):
    a = item["assets"].get(pol)
    if not a:
        return None
    with rasterio.Env(**s1.ENV), rasterio.open(f"{a['href']}?{token.get()}") as src:
        (x,), (y,) = transform("EPSG:4326", src.crs, [lon], [lat])
        r, c = src.index(x, y)
        if r - R < 0 or c - R < 0 or r + R >= src.height or c + R >= src.width:
            return None
        w = src.read(1, window=((r - R, r + R + 1), (c - R, c + R + 1))).astype(float)
        w[w == s1.NODATA] = np.nan
        return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("matched")
    ap.add_argument("out_dir")
    ap.add_argument("--pixels", type=int, default=40)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    m = pd.read_csv(a.matched)
    m = m[~m.no_data.astype(bool) & m.hist_vv_db.notna() & m.hist_vh_db.notna()]
    px = (m.groupby("pixel_id").agg(lon=("query_lon", "first"), lat=("query_lat", "first"), region=("region", "first"), n=("item_id", "size"))
          .reset_index())
    px = pd.concat([g.sample(min(len(g), a.pixels // 2), random_state=0) for _, g in px.groupby("region")])
    token = s1.Token()

    def one_pixel(p):
        rows = m[m.pixel_id == p.pixel_id]
        items = {it["id"]: it for it in s1.search_bbox([p.lon - 1e-4, p.lat - 1e-4, p.lon + 1e-4, p.lat + 1e-4])}
        out = []
        for r in rows.itertuples():
            it = items.get(r.item_id)
            if it is None:
                continue
            wv, wh = read_window(it, p.lon, p.lat, token, "vv"), read_window(it, p.lon, p.lat, token, "vh")
            if wv is None or wh is None:
                continue
            out.append(dict(pixel_id=f"{p.pixel_id}|{r.orbit_state}", region=p.region, item_id=r.item_id, hist_vv=r.hist_vv_db, hist_vh=r.hist_vh_db,
                            vv=wv, vh=wh))
        return out

    with cf.ThreadPoolExecutor(16) as ex:
        recs = [x for lst in ex.map(one_pixel, px.itertuples()) for x in lst]
    print(f"read {len(recs)} acquisitions over {len(set(r['pixel_id'] for r in recs))} pixels", flush=True)

    res, offsets = {}, [(dr, dc) for dr in range(-R, R + 1) for dc in range(-R, R + 1)]
    best_counts = {pol: {} for pol in ("vv", "vh")}
    per_pixel = []
    for pol in ("vv", "vh"):
        by_px = {}
        for r in recs:
            by_px.setdefault(r["pixel_id"], []).append(r)
        centre_r, best_r, mean3_r, mean5_r = [], [], [], []
        pm = dict(hist=[], centre=[], mean3=[], mean5=[])
        for pid, lst in by_px.items():
            if len(lst) < 12:
                continue
            h = np.array([x[f"hist_{pol}"] for x in lst])
            stack = np.stack([x[pol] for x in lst])  # (T, 5, 5), linear power
            corr = {}
            for dr, dc in offsets:
                s = db(stack[:, R + dr, R + dc])
                ok = np.isfinite(s) & np.isfinite(h)
                corr[(dr, dc)] = np.corrcoef(s[ok], h[ok])[0, 1] if ok.sum() > 10 else np.nan
            best = max(corr, key=lambda k: -np.inf if np.isnan(corr[k]) else corr[k])
            best_counts[pol][str(best)] = best_counts[pol].get(str(best), 0) + 1
            m3 = db(np.nanmean(stack[:, R - 1:R + 2, R - 1:R + 2], axis=(1, 2)))
            m5 = db(np.nanmean(stack, axis=(1, 2)))
            ok3, ok5 = np.isfinite(m3) & np.isfinite(h), np.isfinite(m5) & np.isfinite(h)
            centre_r.append(corr[(0, 0)]); best_r.append(corr[best])
            mean3_r.append(np.corrcoef(m3[ok3], h[ok3])[0, 1]); mean5_r.append(np.corrcoef(m5[ok5], h[ok5])[0, 1])
            pm["hist"].append(np.nanmean(h)); pm["centre"].append(np.nanmean(db(stack[:, R, R])))
            pm["mean3"].append(np.nanmean(m3)); pm["mean5"].append(np.nanmean(m5))
            per_pixel.append(dict(pol=pol, pixel_id=pid, n=len(lst), best_offset=str(best), r_centre=corr[(0, 0)], r_best=corr[best],
                                  r_mean3=mean3_r[-1], r_mean5=mean5_r[-1]))
        pmr = {k: float(np.corrcoef(pm["hist"], pm[k])[0, 1]) for k in ("centre", "mean3", "mean5")}
        res[pol] = dict(pixels=len(centre_r),
                        median_time_r=dict(centre=float(np.nanmedian(centre_r)), best_offset=float(np.nanmedian(best_r)),
                                           mean3x3=float(np.nanmedian(mean3_r)), mean5x5=float(np.nanmedian(mean5_r))),
                        pixel_means_r=pmr,
                        best_offset_is_centre_share=round(best_counts[pol].get("(0, 0)", 0) / max(len(centre_r), 1), 3),
                        best_offset_counts=dict(sorted(best_counts[pol].items(), key=lambda kv: -kv[1])[:8]))
    pd.DataFrame(per_pixel).to_csv(os.path.join(a.out_dir, "per_pixel.csv"), index=False)
    json.dump(res, open(os.path.join(a.out_dir, "summary.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

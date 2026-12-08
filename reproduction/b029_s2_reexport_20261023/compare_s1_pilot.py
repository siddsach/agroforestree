"""B029 T131b: compare the Planetary Computer S1 RTC pilot with the public historical S1 CSVs (Earth Engine S1_GRD).

RTC (terrain-flattened gamma0) and EE GRD (sigma0, dB) are different quantities on different resampling grids, so
values are not expected to be equal. Acquisitions are matched by GRD product name without the 4-character product
unique id (EE and MPC hold different product versions of some acquisitions). Pre-declared pilot criteria
(set before the pilot ran, 2026-10-24):
  (a) >= 95% of historical acquisitions present in RTC, every missing one listed
  (b) <= 1% RTC rows without data
  (c) VV and VH: across-pixel correlation of per-pixel mean dB >= 0.7 and median (RTC - GRD) dB in [0, 4]

usage: compare_s1_pilot.py RTC_EXPORT_DIR PIXELS_CSV PUBLIC_S1_DIR OUT_DIR
"""
import io
import json
import os
import sys
import urllib.request

import numpy as np
import pandas as pd

BASE = "https://data.source.coop/planet/agroforestry-tree-species-identification-india/sentinel1_pixel_timeseries/pixel_data"
UA = "SpeciesMapping-B029/1.0 (+https://github.com/siddsach/SpeciesMapping)"


def public_csv(pid, d):
    path = os.path.join(d, f"{pid}_sentinel1_timeseries.csv")
    if not os.path.exists(path):
        req = urllib.request.Request(f"{BASE}/{pid}_sentinel1_timeseries.csv", headers={"User-Agent": UA})
        try:
            data = urllib.request.urlopen(req, timeout=60).read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            raise
        open(path + ".tmp", "wb").write(data)
        os.replace(path + ".tmp", path)
    return pd.read_csv(path)


def main():
    rtc_dir, pixels_csv, pub_dir, out = sys.argv[1:5]
    os.makedirs(pub_dir, exist_ok=True)
    os.makedirs(out, exist_ok=True)
    px = pd.read_csv(pixels_csv)
    region = dict(zip(px.pixel_id, px.get("region", pd.Series(["?"] * len(px)))))
    rows, hist, missing_pub = [], [], []
    for pid in px.pixel_id:
        f = os.path.join(rtc_dir, "pixels", f"{pid}.csv.gz")
        if os.path.exists(f):
            rows.append(pd.read_csv(f))
        o = public_csv(pid, pub_dir)
        if o is None:
            missing_pub.append(pid)
        else:
            hist.append(o.assign(pixel_id=pid))
    n = pd.concat(rows, ignore_index=True)
    o = pd.concat(hist, ignore_index=True)
    n["acq"], o["acq"] = n.grd_product.str[:-5], o.image_id.str[:-5]
    n["region"], o["region"] = n.pixel_id.map(region), o.pixel_id.map(region)
    m = n.merge(o[["pixel_id", "acq", "image_id", "vv", "vh"]].rename(columns={"vv": "hist_vv_db", "vh": "hist_vh_db"}),
                on=["pixel_id", "acq"], how="outer", indicator=True)
    both = m[m._merge == "both"].copy()
    hist_only = m[m._merge == "right_only"]
    rtc_only = m[m._merge == "left_only"]
    res = dict(pixels=int(len(px)), pixels_with_rtc_rows=int(n.pixel_id.nunique()), pixels_without_public_s1=missing_pub,
               rtc_rows=int(len(n)), hist_rows=int(len(o)), matched_rows=int(len(both)),
               hist_only_rows=int(len(hist_only)), rtc_only_rows=int(len(rtc_only)),
               hist_only_acquisitions=sorted(hist_only.acq.unique().tolist()),
               rtc_only_by_month=rtc_only.acquired_utc.str[:7].value_counts().sort_index().to_dict(),
               product_id_differs=int((both.grd_product != both.image_id).sum()),
               rtc_no_data_rows=int(n.no_data.sum()), rtc_dup_rows=int((n.dup_group_size > 1).sum()),
               rtc_versions_same_grd_rows=int((n.n_versions_same_grd > 1).sum()),
               rtc_by_platform=n.platform.value_counts().to_dict(), rtc_by_orbit=n.orbit_state.value_counts().to_dict())
    res["hist_acq_coverage"] = 1 - len(hist_only) / max(len(o), 1)
    crit = {}
    for pol in ["vv", "vh"]:
        d = both[f"{pol}_db"] - both[f"hist_{pol}_db"]
        means = both.groupby("pixel_id")[[f"{pol}_db", f"hist_{pol}_db"]].mean()
        r_space = float(means.corr().iloc[0, 1])
        r_time = both.groupby("pixel_id").apply(lambda g: g[f"{pol}_db"].corr(g[f"hist_{pol}_db"]), include_groups=False)
        by = {}
        for (reg, orb), g in both.groupby(["region", "orbit_state"]):
            by[f"{reg}:{orb}"] = dict(n=int(len(g)), median_diff_db=round(float((g[f"{pol}_db"] - g[f"hist_{pol}_db"]).median()), 3))
        res[pol] = dict(median_diff_db=float(d.median()), iqr_diff_db=[float(d.quantile(.25)), float(d.quantile(.75))],
                        r_pixel_means=r_space, median_r_time=float(r_time.median()), by_region_orbit=by)
        crit[f"{pol}_r_pixel_means_ge_0.7"] = r_space >= 0.7
        crit[f"{pol}_median_diff_in_0_4"] = 0 <= float(d.median()) <= 4
    crit["a_hist_acq_coverage_ge_0.95"] = res["hist_acq_coverage"] >= 0.95
    crit["b_no_data_le_1pct"] = res["rtc_no_data_rows"] <= 0.01 * len(n)
    res["criteria"] = crit
    res["pass"] = all(crit.values())
    both.to_csv(os.path.join(out, "matched_rows.csv.gz"), index=False, compression="gzip")
    hist_only[["pixel_id", "acq", "image_id", "region"]].to_csv(os.path.join(out, "hist_only_rows.csv"), index=False)
    json.dump(res, open(os.path.join(out, "summary.json"), "w"), indent=1, default=str)
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()

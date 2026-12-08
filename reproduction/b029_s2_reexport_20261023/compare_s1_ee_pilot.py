"""B029 T131b pilot check: Earth Engine S1_GRD re-export vs the historical public S1 CSVs (also EE S1_GRD).

Criteria (declared before the pilot ran):
 (a) >= 95% of historical (pixel, product) rows dated 2022-01-01..2023-12-31 present in the new export; missing listed.
 (b) matched rows whose new query point is within 1 m of the historical pixel centre: VV and VH equal within 1e-4 dB
     for >= 99% of rows; every mismatch listed.
 (c) <= 1% of new rows with VV or VH empty.
 (d) new rows absent from the historical files counted by reason (2023-12-31, non-historical mode/polarisation/
     resolution, other) and listed; unexplained ("other") rows <= 1% of new rows.
usage: compare_s1_ee_pilot.py NEW_EXPORT_DIR PIXELS_CSV PUBLIC_S1_DIR|PUBLIC_S1_PARQUET OUT_DIR
"""
import json
import os
import sys

import numpy as np
import pandas as pd


def enu_m(lat0, lon0, lat, lon):
    k = 111320.0
    return (lon - lon0) * k * np.cos(np.radians(lat0)), (lat - lat0) * k


def main():
    new_dir, pixels_csv, pub_dir, out = sys.argv[1:5]
    os.makedirs(out, exist_ok=True)
    px = pd.read_csv(pixels_csv)
    new = pd.concat([pd.read_csv(f"{new_dir}/pixels/{p}.csv.gz") for p in px.pixel_id
                     if os.path.exists(f"{new_dir}/pixels/{p}.csv.gz")], ignore_index=True)
    if pub_dir.endswith(".parquet"):  # combined public bundle (t131/public_s1/public_s1.parquet, key pixel_file)
        hist = pd.read_parquet(pub_dir, columns=["pixel_file", "image_id", "date_string", "vv", "vh", "pixel_west",
                                                 "pixel_east", "pixel_south", "pixel_north"])
        hist = hist[hist.pixel_file.isin(set(px.pixel_id))].rename(columns={"pixel_file": "pixel_id"})
        for c in ["vv", "vh", "pixel_west", "pixel_east", "pixel_south", "pixel_north"]:
            hist[c] = pd.to_numeric(hist[c], errors="coerce")
    else:
        hist = []
        for p in px.pixel_id:
            f = f"{pub_dir}/{p}_sentinel1_timeseries.csv"
            if os.path.exists(f):
                h = pd.read_csv(f)
                h["pixel_id"] = p
                hist.append(h)
        hist = pd.concat(hist, ignore_index=True)
    hist["utc_day"] = pd.to_datetime(hist.image_id.str.slice(17, 25), format="%Y%m%d")
    hist = hist[(hist.utc_day >= "2022-01-01") & (hist.utc_day <= "2023-12-31")]
    hist = hist.drop_duplicates(["pixel_id", "image_id"])
    if {"pixel_west", "pixel_east"} <= set(hist.columns):
        cen = hist.groupby("pixel_id")[["pixel_west", "pixel_east", "pixel_south", "pixel_north"]].first().dropna()
        cen = pd.DataFrame(dict(h_lon=(cen.pixel_west + cen.pixel_east) / 2, h_lat=(cen.pixel_south + cen.pixel_north) / 2))
    else:
        cen = pd.DataFrame(columns=["h_lon", "h_lat"])
    c = px.set_index("pixel_id").join(cen, how="left")
    dx, dy = enu_m(c.lat, c.lon, c.h_lat, c.h_lon)
    c["centre_offset_m"] = np.hypot(dx, dy)
    c[["lon", "lat", "h_lon", "h_lat", "centre_offset_m"]].to_csv(f"{out}/centre_offsets.csv")

    m = hist.merge(new, left_on=["pixel_id", "image_id"], right_on=["pixel_id", "sys_index"], how="left",
                   suffixes=("_h", ""), indicator=True)
    missing = m[m._merge == "left_only"]
    missing[["pixel_id", "image_id", "date_string"]].to_csv(f"{out}/hist_missing_in_new.csv", index=False)
    a_share = 1 - len(missing) / len(hist)

    mt = m[m._merge == "both"].copy()
    mt["centre_offset_m"] = mt.pixel_id.map(c.centre_offset_m)
    mt["dvv"] = (mt.VV - mt.vv).abs()
    mt["dvh"] = (mt.VH - mt.vh).abs()
    mt["equal"] = (mt.dvv <= 1e-4) & (mt.dvh <= 1e-4)
    same = mt[mt.centre_offset_m <= 1]
    b_share = same.equal.mean() if len(same) else float("nan")
    mt[~mt.equal][["pixel_id", "image_id", "centre_offset_m", "vv", "VV", "vh", "VH"]] \
        .to_csv(f"{out}/value_mismatches.csv", index=False)

    empty = new.VV.isna() | new.VH.isna() if "VH" in new else new.VV.isna()
    c_share = empty.mean()

    key = set(zip(hist.pixel_id, hist.image_id))
    nn = new[[k not in key for k in zip(new.pixel_id, new.sys_index)]].copy()
    hist_style = (nn.instrumentMode == "IW") & (nn.resolution_meters == 10) & (nn.polarisations == "VV+VH")
    nn["reason"] = np.where(nn.acquired_utc.str.startswith("2023-12-31"), "2023-12-31 (old end date exclusive)",
                            np.where(~hist_style, "mode/polarisation/resolution outside historical filter",
                                     np.where(~nn.pixel_id.isin(hist.pixel_id), "pixel has no historical file",
                                              "other")))
    nn[["pixel_id", "sys_index", "acquired_utc", "reason"]].to_csv(f"{out}/new_only_rows.csv", index=False)

    res = dict(
        n_pixels=len(px), n_new_pixel_files=int(new.pixel_id.nunique()), n_new_rows=len(new),
        n_hist_rows_2022_2023=len(hist), n_hist_pixels=int(hist.pixel_id.nunique()),
        centre_offset_m=c.centre_offset_m.describe().round(3).to_dict(),
        a_hist_present_share=round(a_share, 6), a_pass=bool(a_share >= 0.95), a_missing=len(missing),
        b_rows_checked=len(same), b_equal_share=round(float(b_share), 6), b_pass=bool(b_share >= 0.99),
        b_mismatches_all=int((~mt.equal).sum()),
        b_max_abs_diff_vv=float(same.dvv.max()) if len(same) else None,
        b_max_abs_diff_vh=float(same.dvh.max()) if len(same) else None,
        c_empty_share=round(float(c_share), 6), c_pass=bool(c_share <= 0.01), c_empty_rows=int(empty.sum()),
        d_new_only_by_reason=nn.reason.value_counts().to_dict(),
        new_rows_by_mode_pol=new.groupby(["instrumentMode", "polarisations"]).size().rename("n").reset_index()
        .to_dict("records"),
        duplicate_slice_rows=int((new.n_slices_same_datatake > 1).sum()),
    )
    res["pilot_pass"] = res["a_pass"] and res["b_pass"] and res["c_pass"] and res["d_new_only_by_reason"].get("other", 0) <= 0.01 * len(new)
    json.dump(res, open(f"{out}/summary.json", "w"), indent=1, default=str)
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()

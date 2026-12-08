"""B029 T129 (EE source) completeness check, T129c Cloud Score+ coverage, and assembly of the S2 release table.

Release S2 = the T129c Earth Engine export (t129c/ee_export/), with the 116 T129d location-fixed pixels taken from
t129d/s2_ee_export/. Checks: every public manifest pixel has a file or an explicit exclusion reason; per-file SHA256
equals the export manifest; every band of each sampled EE image is a column (band lists fetched from EE for a sample of
images per processing baseline); per-row PROCESSING_BASELINE present; band missingness by baseline. Cloud Score+
coverage by region/month/baseline. No gap fill. Writes OUT_DIR/{summary.json, release_pixels.csv, ...} and
OUT_DIR/s2_ee_rows.parquet (all release rows, with centre_source) plus its SHA256.

With --export REL_DIR (2026-10-24 evening, T129e) every pixel is read from DATA_DIR/REL_DIR (one export with the
T129d centres and --edge-buffer-m 50) and its manifest; `footprint_contains_point` counts are reported.

usage: t129_ee_verify.py DATA_DIR OUT_DIR [N_PIXELS_SMOKE] [--export REL_DIR]
"""
import hashlib
import json
import os
import sys

import ee
import numpy as np
import pandas as pd

CORE = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12", "AOT", "WVP", "SCL",
        "TCI_R", "TCI_G", "TCI_B", "MSK_CLDPRB", "MSK_SNWPRB", "QA60"]
OPTIONAL = ["QA10", "QA20", "MSK_CLASSI_OPAQUE", "MSK_CLASSI_CIRRUS", "MSK_CLASSI_SNOW_ICE"]
META = ["PROCESSING_BASELINE", "sys_index", "sys_time_start", "acquired_utc", "MGRS_TILE", "SPACECRAFT_NAME",
        "DATATAKE_IDENTIFIER", "GRANULE_ID", "SENSING_ORBIT_NUMBER", "CLOUDY_PIXEL_PERCENTAGE"]


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    args = sys.argv[1:]
    export = None
    if "--export" in args:
        i = args.index("--export")
        export = args[i + 1]
        del args[i:i + 2]
    data, out = args[:2]
    smoke = int(args[2]) if len(args) > 2 else 0
    os.makedirs(out, exist_ok=True)
    inp = f"{data}/inputs"
    man = pd.read_csv(f"{inp}/publication_manifest_23156.csv")
    px = pd.read_csv(f"{inp}/pixels_b029_ee.csv")
    exc = pd.read_csv(f"{inp}/pixels_t129_excluded.csv")
    main_m = json.load(open(f"{data}/{export or 't129c/ee_export'}/manifest.json"))["files_sha256"]
    fix_m = main_m if export else json.load(open(f"{data}/t129d/s2_ee_export/manifest.json"))["files_sha256"]

    rel = px[["pixel_id", "lon", "lat", "centre_source"]].copy()
    fixed = rel.centre_source == "tree_coordinate_t129d"
    if export:
        rel["file"] = f"{export}/pixels/" + rel.pixel_id + ".csv.gz"
    else:
        rel["file"] = np.where(fixed, "t129d/s2_ee_export/pixels/", "t129c/ee_export/pixels/") + rel.pixel_id + ".csv.gz"
    rel["region"] = np.where(rel.lat < 20, "Karnataka", "Rajasthan")
    if smoke:  # smoke test on a subset (first N plus some fixed pixels)
        rel = pd.concat([rel.head(smoke), rel[fixed].head(5)]).drop_duplicates("pixel_id")

    frames, rows = [], []
    for r in rel.itertuples():
        f = f"{data}/{r.file}"
        exp = (fix_m if r.centre_source == "tree_coordinate_t129d" else main_m).get(f"{r.pixel_id}.csv.gz")
        ok_file = os.path.exists(f)
        digest = sha(f) if ok_file else None
        df = pd.read_csv(f) if ok_file else pd.DataFrame()
        rows.append(dict(pixel_id=r.pixel_id, file_exists=ok_file, sha256=digest, sha256_matches_manifest=digest == exp,
                         n_rows=len(df), query_matches_centre=bool(len(df) == 0 or (
                             np.allclose(df.query_lon, r.lon, atol=1e-9) and np.allclose(df.query_lat, r.lat, atol=1e-9)))))
        if len(df):
            df["centre_source"] = r.centre_source
            df["region"] = r.region
            frames.append(df)
    chk = pd.DataFrame(rows)
    rel = rel.merge(chk, on="pixel_id")
    rel.to_csv(f"{out}/release_pixels.csv", index=False)
    d = pd.concat(frames, ignore_index=True)
    d["month"] = d.acquired_utc.str.slice(0, 7)

    acct = set(rel.pixel_id) | set(exc.pixel_id)
    unaccounted = sorted(set(man.pixel_id) - acct)
    extra = sorted(acct - set(man.pixel_id))

    # band lists of a sample of EE images, stratified by processing baseline
    ee.Initialize(project="povertyparking")
    imgs = d.drop_duplicates("sys_index")[["sys_index", "PROCESSING_BASELINE"]]
    samp = imgs.groupby("PROCESSING_BASELINE", group_keys=False).apply(lambda g: g.sample(min(len(g), 8), random_state=0))
    band_check = []
    for r in samp.itertuples():
        names = ee.Image(f"COPERNICUS/S2_SR_HARMONIZED/{r.sys_index}").bandNames().getInfo()
        cols = set(d.columns)
        band_check.append(dict(sys_index=r.sys_index, baseline=r.PROCESSING_BASELINE, n_bands=len(names),
                               bands_missing_from_export=",".join(sorted(set(names) - cols))))
    band_check = pd.DataFrame(band_check)
    band_check.to_csv(f"{out}/ee_band_list_check.csv", index=False)

    bl = d.PROCESSING_BASELINE.astype(str)
    miss = d[CORE + [c for c in OPTIONAL if c in d] + ["cs", "cs_cdf"]].isna().groupby(bl).mean().round(5)
    miss.insert(0, "rows", d.groupby(bl).size())
    miss.to_csv(f"{out}/band_missing_share_by_baseline.csv")
    core_null = d[CORE].isna()
    all_masked = core_null.all(axis=1)
    partial = core_null.any(axis=1) & ~all_masked

    has_cs = d.cs_cdf.notna()
    cs_month = d.assign(has_cs=has_cs).groupby(["region", "month"]).has_cs.agg(rows="size", with_cs="sum")
    cs_month["share"] = (cs_month.with_cs / cs_month.rows).round(5)
    cs_month.to_csv(f"{out}/cs_coverage_by_region_month.csv")
    no_cs_img = d[~has_cs].groupby("sys_index").size().rename("rows").sort_values(ascending=False)
    no_cs_img.to_csv(f"{out}/images_without_cs.csv")
    clear = d.cs_cdf >= 0.6

    summ = dict(
        manifest_pixels=len(man), release_pixels=len(rel), excluded_pixels=len(exc),
        excluded_reasons=exc.reason.value_counts().to_dict(), unaccounted_manifest_pixels=unaccounted,
        pixels_not_in_manifest=extra, files_missing=int((~rel.file_exists).sum()),
        sha256_mismatch=int((~rel.sha256_matches_manifest).sum()), query_point_mismatch=int((~rel.query_matches_centre).sum()),
        pixels_with_zero_rows=rel.loc[rel.n_rows == 0, "pixel_id"].tolist(),
        rows=len(d), rows_per_pixel=rel.n_rows.describe().round(1).to_dict(),
        centre_source=rel.centre_source.value_counts().to_dict(),
        rows_by_region=d.region.value_counts().to_dict(),
        images=int(d.sys_index.nunique()), rows_by_baseline=bl.value_counts().sort_index().to_dict(),
        processing_baseline_missing_rows=int(d.PROCESSING_BASELINE.isna().sum()),
        meta_missing_rows={c: int(d[c].isna().sum()) for c in META},
        ee_band_check_images=len(band_check), ee_band_check_missing=int((band_check.bands_missing_from_export != "").sum()),
        rows_all_core_bands_masked=int(all_masked.sum()), rows_some_core_bands_masked=int(partial.sum()),
        cs_rows=int(has_cs.sum()), cs_share=round(float(has_cs.mean()), 6),
        cs_share_by_region=d.assign(h=has_cs).groupby("region").h.mean().round(6).to_dict(),
        cs_share_by_year=d.assign(h=has_cs, y=d.month.str[:4]).groupby("y").h.mean().round(6).to_dict(),
        cs_worst_months=cs_month.sort_values("share").head(8).reset_index().to_dict("records"),
        rows_without_cs=int((~has_cs).sum()), images_without_cs=int(len(no_cs_img)),
        rows_without_cs_with_valid_bands=int((~has_cs & ~all_masked).sum()),
        cs_clear_rows_cdf_ge_0_6=int(clear.sum()), export=export or "t129c/ee_export + t129d/s2_ee_export",
        footprint_contains_point=d.footprint_contains_point.value_counts().to_dict() if "footprint_contains_point" in d else None,
    )
    d.drop(columns=["month"]).to_parquet(f"{out}/s2_ee_rows.parquet", index=False)
    summ["parquet_sha256"] = sha(f"{out}/s2_ee_rows.parquet")
    summ["release_pixels_sha256"] = sha(f"{out}/release_pixels.csv")
    json.dump(summ, open(f"{out}/summary.json", "w"), indent=1, default=str)
    print(json.dumps(summ, indent=1, default=str))


if __name__ == "__main__":
    main()

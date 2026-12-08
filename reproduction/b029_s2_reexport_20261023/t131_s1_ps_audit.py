"""B029 T131: apply the T130 checks to the public Sentinel-1 and PlanetScope pixel CSVs and their loaders.

Usage: t131_s1_ps_audit.py DATA_DIR OUT_DIR
Reads t131/public_s1/ and t131/public_planetscope/ (fetch_public_s2.py --modality ...), the S2 header pixel centres
(inputs/pixels_t129.csv) and the T129 location-collision list. Writes ledger.csv (count, example, proposed fix per
issue), summary.json and a few tables. Read-only on inputs.
"""
import argparse, json, os, re
import numpy as np
import pandas as pd

LEDGER = []
S1_FEATURES_LOADER_FILL = -20.0


def issue(key, scope, title, count, denom, example, fix, **extra):
    LEDGER.append(dict(key=key, scope=scope, issue=title, count=int(count), denominator=int(denom),
                       share=round(count / denom, 6) if denom else None, example=example, proposed_fix=fix, **extra))
    print(f"[{key}] {title}: {count}/{denom}", flush=True)


def ex(df, cols, n=1):
    return "; ".join(json.dumps({c: (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v))
                                 for c, v in r.items()}, default=str) for _, r in df[cols].head(n).iterrows())


def common(p, files, scope, take, key_day, out):
    """Checks shared by S1 and PlanetScope: files, date range, timestamps, duplicates."""
    n = len(p)
    bad = files[files.status != "ok"]
    issue(f"{scope}0", scope, f"manifest pixels without a public file (status {bad.status.value_counts().to_dict()})",
          len(bad), len(files), ",".join(bad.pixel_id.head(3)), "release a file for every pixel or list the gap")
    sch = files[files.status == "ok"].schema.value_counts()
    issue(f"{scope}0b", scope, f"distinct CSV schemas ({len(sch)}); files per schema {sch.values.tolist()}",
          len(sch) - 1, len(sch), "", "one schema per modality")
    yr = take.dt.year
    by_year = yr.value_counts().sort_index().to_dict()
    out_rng = ~yr.isin([2022, 2023])
    rng = pd.DataFrame(dict(pid=p.pixel_file, y=yr)).groupby("pid").y.agg(["min", "max"])
    issue(f"{scope}1", scope, f"rows outside 2022-2023 (rows by year {by_year}); pixels by first-last year "
          f"{rng.astype(str).agg('-'.join, axis=1).value_counts().to_dict()}", out_rng.sum(), n,
          ex(p[out_rng], ["pixel_file", key_day]), "one date window for every pixel and modality, or document per pixel")
    pd.DataFrame(dict(pid=p.pixel_file, y=yr)).groupby("y").pid.nunique().rename("pixels") \
        .to_csv(f"{out}/{scope}_pixels_by_year.csv")
    dec31 = (take.dt.strftime("%m-%d") == "12-31") & (yr == 2023)
    issue(f"{scope}1b", scope, "rows on 2023-12-31 (export end date exclusive?)", dec31.sum(), n, "",
          "inclusive end date")
    day = take.dt.strftime("%Y-%m-%d")
    dup = pd.DataFrame(dict(pid=p.pixel_file, d=day)).duplicated(keep=False)
    issue(f"{scope}2", scope, "same-day duplicate observations for a pixel", dup.sum(), n,
          ex(p[dup], ["pixel_file", key_day], 2), "keep, flag; one per acquisition at featurization")
    nobs = p.groupby("pixel_file").size()
    issue(f"{scope}3", scope, f"pixels with more than 96 observations (historical loader index-subsamples them to 96, "
          f"no calendar alignment); obs per pixel median {nobs.median():.0f}, max {nobs.max()}",
          (nobs > 96).sum(), len(nobs), "", "calendar-aligned featurization (as T133)",
          obs_dropped_by_loader=int((nobs[nobs > 96] - 96).sum()))
    return nobs


def audit_s1(data, out, centres, collisions):
    d = f"{data}/t131/public_s1"
    files = pd.read_csv(f"{d}/public_s1_files.csv")
    p = pd.read_parquet(f"{d}/public_s1.parquet", columns=["pixel_file", "date", "date_string", "image_id", "ascending",
                                                           "orbit", "vv", "vh", "pixel_west", "pixel_east",
                                                           "pixel_south", "pixel_north"])
    for c in ["vv", "vh", "pixel_west", "pixel_east", "pixel_south", "pixel_north"]:
        p[c] = pd.to_numeric(p[c], errors="coerce")
    n = len(p)
    take = pd.to_datetime(p.image_id.str.extract(r"_(\d{8}T\d{6})_")[0], format="%Y%m%dT%H%M%S", errors="coerce")
    nobs = common(p, files, "S1", take, "image_id", out)
    dt = pd.to_datetime(p.date.str.replace(r"\+00:00$", "", regex=True), errors="coerce", format="mixed")  # 32 pixels carry +00:00
    off = ((dt - take).dt.total_seconds() / 3600).round()
    day_mis = p.date_string.notna() & (dt.dt.strftime("%Y-%m-%d") != p.date_string)
    issue("S1t", "S1", f"`date`/`timestamp` naive local time, not UTC (offset hours {off.value_counts().head(4).to_dict()}; "
          f"pixels by offset {pd.DataFrame(dict(o=off, pid=p.pixel_file)).groupby('o').pid.nunique().to_dict()}); "
          "rows with `date` on another day than `date_string`", day_mis.sum(), n,
          ex(p[day_mis], ["pixel_file", "image_id", "date", "date_string"]), "publish UTC from the product name")
    known = p.ascending.notna() | p.orbit.notna()  # older 6-column schema has `orbit` instead of `ascending`
    asc = (p.ascending.astype(str).str.lower() == "true") | (p.orbit.astype(str).str.upper() == "ASCENDING")
    issue("S1u", "S1", f"rows without pass direction (orbit values in the old schema: "
          f"{p.orbit.dropna().value_counts().head(4).to_dict()})", (~known).sum(), n, "", "record pass per row")
    mix = pd.DataFrame(dict(pid=p.pixel_file, a=asc))[known].groupby("pid").a.agg(["mean", "size"])
    both = (mix["mean"] > 0) & (mix["mean"] < 1)
    ad = p.assign(a=asc)[known].groupby(["pixel_file", "a"]).vv.mean().unstack()
    diff = (ad[True] - ad[False]).dropna()
    issue("S1p", "S1", f"pixels whose series mixes ascending and descending passes (median ascending share "
          f"{mix['mean'].median():.2f}); median per-pixel VV mean difference ascending - descending {diff.median():.2f} dB "
          f"(IQR {diff.quantile(.25):.2f}..{diff.quantile(.75):.2f})", both.sum(), len(mix), "",
          "keep pass/relative orbit per row; featurize per pass or normalize; T131b shows the geolocation offset also "
          "depends on pass direction")
    orbit = p.image_id.str.extract(r"_(\d{6})_[0-9A-F]{6}_")[0]
    issue("S1o", "S1", "rows without a parseable absolute orbit in image_id", orbit.isna().sum(), n, "",
          "record relative orbit per row")
    for c in ["vv", "vh"]:
        v = p[c]
        bad = v.isna() | ~np.isfinite(v)
        issue(f"S1v_{c}", "S1", f"{c} missing or non-finite (historical loader fills -20 dB)", bad.sum(), n,
              ex(p[bad], ["pixel_file", "image_id", c]), "explicit no-data flag")
        rng = (v > 5) | (v < -40)
        issue(f"S1r_{c}", "S1", f"{c} outside [-40, 5] dB (min {v.min():.1f}, max {v.max():.1f})", rng.sum(), n,
              ex(p[rng], ["pixel_file", "image_id", c]), "flag; inspect (border noise, speckle, bright targets)")
    inv = p.vh > p.vv
    issue("S1x", "S1", "VH > VV (cross-pol above co-pol; unusual for natural targets)", inv.sum(), n,
          ex(p[inv], ["pixel_file", "image_id", "vv", "vh"]), "flag")
    nob = nobs.describe()
    geo = p.drop_duplicates("pixel_file").set_index("pixel_file")
    c = centres.set_index("pixel_id")
    j = geo.join(c, how="inner")
    dlon = ((j.pixel_west + j.pixel_east) / 2 - j.lon) * 111_320 * np.cos(np.deg2rad(j.lat))
    dlat = ((j.pixel_south + j.pixel_north) / 2 - j.lat) * 111_320
    dist = np.hypot(dlon, dlat)
    issue("S1g", "S1", f"S1 pixel centre more than 1 m from the S2 header centre (max {dist.max():.1f} m)",
          (dist > 1).sum(), len(j), "", "one pixel geometry for all modalities")
    issue("S1c", "S1", "pixels affected by the location_id collision (T130 P13 / T132 F1)",
          int(geo.index.isin(collisions).sum()), len(geo), "", "as T130 P13")
    return dict(rows=n, pixels=int(len(nobs)), obs_per_pixel=nob.round(1).to_dict())


def audit_ps(data, out, centres, collisions):
    d = f"{data}/t131/public_planetscope"
    files = pd.read_csv(f"{d}/public_planetscope_files.csv")
    bands = ["coastal_blue", "blue", "green_i", "green_ii", "yellow", "red", "red_edge", "nir"]
    num = bands + [f"{b}_refl" for b in bands] + ["ndvi", "evi", "reci", "sr", "nbr", "ndwi2"] + \
        [f"{b}_px4" for b in bands] + ["pixel_west", "pixel_east", "pixel_south", "pixel_north"]
    import pyarrow.parquet as pq
    have = set(pq.ParquetFile(f"{d}/public_planetscope.parquet").schema_arrow.names)
    p = pd.read_parquet(f"{d}/public_planetscope.parquet",
                        columns=[c for c in ["pixel_file", "date", "scene_id", "is_clear"] + num if c in have])
    for c in num:
        if c in p:
            p[c] = pd.to_numeric(p[c].replace("", np.nan), errors="coerce")
    n = len(p)
    take = pd.to_datetime(p.scene_id.str.slice(0, 15), format="%Y%m%d_%H%M%S", errors="coerce")
    nobs = common(p, files, "PS", take, "scene_id", out)
    dmis = p.date.astype(str).str.slice(0, 8) != p.scene_id.str.slice(0, 8)
    issue("PSt", "PS", "`date` differs from the UTC date in scene_id (date only, no time)", dmis.sum(), n,
          ex(p[dmis], ["pixel_file", "scene_id", "date"]), "publish UTC acquisition time from scene_id")
    prod = p.scene_id.str.extract(r"_(3B_\w+)$")[0]
    issue("PSs", "PS", f"scene products {prod.value_counts().to_dict()}", (prod != "3B_AnalyticMS_SR_8b").sum(), n, "",
          "one product (8-band SR); record instrument per row")
    clr = p.is_clear.astype(str).str.lower()
    issue("PSm", "PS", f"no per-pixel cloud mask (UDM2 downloaded but not applied; scene cloud cover <= 20%); "
          f"`is_clear` values {clr.value_counts().to_dict()}", int((clr != "false").sum()), n, "",
          "apply UDM2 clear/shadow/haze bits per pixel and release them (needs Planet access)")
    R = p[[f"{b}_refl" for b in bands]]
    hi = (R > 1).any(axis=1)
    issue("PSr", "PS", f"reflectance > 1.0 (max {np.nanmax(R.values):.2f})", hi.sum(), n,
          ex(p[hi], ["pixel_file", "scene_id", "blue_refl", "nir_refl"]), "mask clouds; clip at featurization")
    z = (p[bands] <= 0).any(axis=1)
    issue("PSz", "PS", "a band DN <= 0", z.sum(), n, ex(p[z], ["pixel_file", "scene_id"] + bands[:3]), "no-data flag")
    for idx, thr in [("evi", 10), ("reci", 50), ("sr", 50)]:
        if idx in p:
            b = p[idx].notna() & (~np.isfinite(p[idx]) | (p[idx].abs() > thr))
            issue(f"PSi_{idx}", "PS", f"`{idx}` non-finite or |{idx}| > {thr}", b.sum(), n,
                  ex(p[b], ["pixel_file", "scene_id", idx]), "do not ship derived indices")
    for c in ["nbr", "ndwi2"]:
        if c in p:
            issue(f"PSe_{c}", "PS", f"`{c}` empty (needs SWIR, which PlanetScope lacks): constant 0 channel in the "
                  "historical loader", int(p[c].isna().sum()), n, "", "drop the column")
    if "red_px4" in p:
        neq = (p[[f"{b}_px4" for b in bands]].values != p[bands].values).any(axis=1)
        issue("PSn", "PS", "band value differs from the centre of its 3x3 neighbourhood (px4)", neq.sum(), n,
              ex(p[neq], ["pixel_file", "scene_id", "red", "red_px4"]), "document which pixel the band columns are")
    nob = p[["pixel_west", "pixel_east", "pixel_south", "pixel_north"]].isna().all(axis=1)
    issue("PSg", "PS", "rows without pixel bounds (source/location columns also empty), so geometry is unverifiable",
          nob.sum(), n, ex(p[nob], ["pixel_file", "scene_id"]), "release the PlanetScope pixel geometry")
    names = files[files.status == "ok"].pixel_id
    found = names.apply(lambda s: bool(re.fullmatch(re.escape(s) + r"(_0|_.+)_planetscope_timeseries\.csv",
                                                    f"{s}_planetscope_timeseries.csv")))
    issue("PSl", "PS-loader", "public PlanetScope files the released loader can find (datasets/planetscope.py "
          "`_find_csv` expects `<pixel>_0_...` or `<pixel>_*_...`, public files are `<pixel>_planetscope_timeseries.csv`); "
          "the rest silently become all-zero series", int(found.sum()), len(names), names.iloc[0],
          "fix `_find_csv` to accept `<pixel>_planetscope_timeseries.csv` (B028 blocker for PlanetScope)")
    geo = p.drop_duplicates("pixel_file").set_index("pixel_file")
    issue("PSc", "PS", "pixels affected by the location_id collision (T130 P13)", int(geo.index.isin(collisions).sum()),
          len(geo), "", "as T130 P13")
    return dict(rows=n, pixels=int(len(nobs)), obs_per_pixel=nobs.describe().round(1).to_dict())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data"); ap.add_argument("out")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=False)
    centres = pd.read_csv(f"{a.data}/inputs/pixels_t129.csv")
    coll = set(pd.read_csv(f"{a.data}/inputs/pixels_t129_header_vs_metadata_disagreements.csv").pixel_id)
    s = dict(s1=audit_s1(a.data, a.out, centres, coll), planetscope=audit_ps(a.data, a.out, centres, coll))
    pd.DataFrame(LEDGER).to_csv(f"{a.out}/ledger.csv", index=False)
    json.dump(dict(s, ledger=LEDGER), open(f"{a.out}/summary.json", "w"), indent=1, default=str)
    print(json.dumps(s, indent=1, default=str))


if __name__ == "__main__":
    main()

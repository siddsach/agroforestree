"""B029 T130: S2 release audit. Counts every known data-quality issue on (a) the public Source Cooperative S2 CSVs
(T130 bundle) and (b) the new export, and writes a per-issue ledger with counts and an example.
--source mpc (2026-10-24, job 49391520): the T129/T129c Planetary Computer join. --source ee (2026-10-24 evening,
release source): the Earth Engine release table t129_ee_release/s2_ee_rows.parquet (T129c EE export + T129d fix), with
a cross-check against the MPC join.

Usage: t130_s2_audit.py DATA_DIR OUT_DIR [--workers N] [--limit N] [--source mpc|ee]
DATA_DIR is $GROUP_SCRATCH/siddsach/data/speciesmapping_s2_reexport_20261023. Read-only on inputs.
"""
import argparse, json, os, time
from multiprocessing import Pool
import numpy as np
import pandas as pd

BANDS = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12"]
B60 = ["B01", "B09"]
PUB_BANDS = ["b2", "b3", "b4", "b5", "b6", "b7", "b8", "b8a", "b11", "b12"]
PUB_TO_NEW = {b: "B" + b[1:].upper().zfill(2) if b != "b8a" else "B8A" for b in PUB_BANDS}
INDICES = ["ndvi", "evi", "savi", "msavi", "reci", "ndre", "ndre2", "ndwi", "ndwi2", "nbr", "sr"]
J_COLS = ["pixel_id", "query_lon", "query_lat", "item_id", "acquired_utc", "facility", "mgrs_tile",
          "processing_baseline", "scene_cloud_cover", "fallback_from_item_id", "no_data", "SCL", "datatake",
          "ee_sys_index", "cs", "cs_cdf", "cs_status", "source"] + BANDS + ["harmonized_" + b for b in BANDS]
LEDGER = []


def issue(key, scope, title, count, denom, example, fix, **extra):
    LEDGER.append(dict(key=key, scope=scope, issue=title, count=int(count), denominator=int(denom),
                       share=round(count / denom, 6) if denom else None, example=example, proposed_fix=fix, **extra))
    print(f"[{key}] {title}: {count}/{denom}", flush=True)


def ex(df, cols, n=1):
    return "; ".join(json.dumps({c: (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v))
                                 for c, v in r.items()}, default=str) for _, r in df[cols].head(n).iterrows())


def read_joined(path):
    d = pd.read_csv(path, usecols=lambda c: c in J_COLS, low_memory=False)
    for c in ["pixel_id", "facility", "mgrs_tile", "cs_status", "source"]:
        d[c] = d[c].astype("category")
    for c in BANDS + ["harmonized_" + b for b in BANDS] + ["SCL", "cs", "cs_cdf", "scene_cloud_cover"]:
        if c in d:
            d[c] = d[c].astype("float32")
    return d


def audit_public(data, out, limit):
    files = pd.read_csv(f"{data}/t130/public_s2/public_s2_files.csv")
    num = PUB_BANDS + [f"{b}_refl" for b in PUB_BANDS] + INDICES + ["cloud_cover", "qa60", "scl", "tree_count",
                                                                       "pixel_west", "pixel_east", "pixel_south",
                                                                       "pixel_north", "red_edge_position"]
    cols = ["date", "date_string", "image_id", "tile_id", "pixel_id", "pixel_file"] + num
    flt = [("pixel_file", "in", list(files.pixel_id.head(limit)))] if limit else None
    p = pd.read_parquet(f"{data}/t130/public_s2/public_s2.parquet", columns=cols, filters=flt)
    n = len(p)
    for c in num:
        p[c] = pd.to_numeric(p[c], errors="coerce").astype("float32" if c not in ("pixel_west", "pixel_east",
                                                                                   "pixel_south", "pixel_north")
                                                            else "float64")
    for c in ["pixel_file", "pixel_id", "tile_id"]:
        p[c] = p[c].astype("category")
    old = files[~files.schema.str.contains("date_string")]
    issue("P0", "public", "pixel files in the older 33-column schema (no date_string/tile/bounds/indices beyond 5)",
          len(old), len(files), old.pixel_id.iloc[0] if len(old) else "",
          "re-issue from the new export (T129 skips them: no pixel bounds to sample)")
    # timestamps
    dt = pd.to_datetime(p.date, errors="coerce", format="mixed")
    take = pd.to_datetime(p.image_id.str.slice(0, 15), format="%Y%m%dT%H%M%S", errors="coerce")
    off_h = ((dt - take).dt.total_seconds() / 3600).round()
    p["tz_offset_h"] = off_h
    has_ds = p.date_string.notna()
    day_mismatch = has_ds & (dt.dt.strftime("%Y-%m-%d") != p.date_string)
    offs = off_h.value_counts().head(6).to_dict()
    issue("P1", "public", "`date`/`timestamp` are naive local time of the exporting machine, not UTC "
          f"(offset vs datatake time, hours: {offs}); rows whose `date` day differs from `date_string`",
          day_mismatch.sum(), has_ds.sum(), ex(p[day_mismatch], ["pixel_id", "image_id", "date", "date_string"]),
          "publish UTC acquisition time (new export `acquired_utc`); drop or relabel the naive columns",
          pixels_with_nonzero_offset=int(p.loc[off_h != 0, "pixel_file"].nunique()))
    # duplicates across MGRS tiles
    key = p.date_string.fillna(take.dt.strftime("%Y-%m-%d"))
    dup = p.assign(k=key).duplicated(["pixel_file", "k"], keep=False)
    issue("P2", "public", "same-date duplicate observations (same pixel, same UTC day as in date_string)",
          dup.sum(), n, ex(p[dup].sort_values(["pixel_file", "date"]), ["pixel_id", "image_id", "tile_id", "b8"], 2),
          "keep every row but flag duplicates; featurization picks one per datatake (e.g. highest cs_cdf)",
          extra_rows_beyond_first=int(p.assign(k=key).duplicated(["pixel_file", "k"]).sum()))
    q = pd.DataFrame(dict(px=p.pixel_file, take=p.image_id.str.slice(0, 15), tile=p.image_id.str.slice(-6), k=key))
    same_tile = q.duplicated(["px", "take", "tile"], keep=False)
    cross_tile = q.duplicated(["px", "take"], keep=False) & ~same_tile
    other_take = dup & ~q.duplicated(["px", "take"], keep=False)
    issue("P2a", "public", "... same datatake and same MGRS tile, several EE products (granule pieces / versions of "
          "one acquisition)", same_tile.sum(), n, ex(p[same_tile], ["pixel_id", "image_id", "b8"], 2),
          "one version per acquisition (new export rule) with alternates recorded")
    issue("P2b", "public", "... same datatake, different MGRS tiles (tile overlap)", cross_tile.sum(), n,
          ex(p[cross_tile], ["pixel_id", "image_id", "b8"], 2), "keep, flag by datatake")
    issue("P2c", "public", "... same day, different datatakes", other_take.sum(), n,
          ex(p[other_take], ["pixel_id", "image_id", "b8"], 2), "keep, flag")
    # scene filter
    issue("P3", "public", "scene-level CLOUDY_PIXEL_PERCENTAGE >= 30 rows present (export filter was < 30)",
          (p.cloud_cover >= 30).sum(), n, f"max cloud_cover {p.cloud_cover.max():.3f}",
          "no scene filter; per-pixel Cloud Score+ (see N3 for what the filter removed)")
    # masks
    yr = take.dt.year
    qa = p.groupby(yr).qa60.apply(lambda s: int((s.fillna(0) != 0).sum())).to_dict()
    qa_rows = p.groupby(yr).size().to_dict()
    issue("P4", "public", f"QA60 non-zero rows by year {qa} of {qa_rows}: QA60 is empty in 2022-2023 (ESA stopped "
          "populating it with baseline 04.00), so QA60-based clear flags miss clouds", int((p.qa60.fillna(0) != 0)[yr >= 2022].sum()),
          int((yr >= 2022).sum()), "", "use Cloud Score+ (cs, cs_cdf) plus SCL; do not use QA60 for 2022-2023")
    clear67 = p.scl.isin([6, 7])
    issue("P5", "public", "`is_clear` = SCL in {4,5,6,7}: water (6) and unclassified (7) count as clear",
          clear67.sum(), n, ex(p[clear67], ["pixel_id", "image_id", "scl"]),
          "release SCL and Cloud Score+ raw; define clear as cs_cdf >= threshold, optionally SCL in {4,5}")
    # reflectance
    refl = p[[f"{b}_refl" for b in PUB_BANDS]]
    hi = (refl > 1).any(axis=1)
    zero = (p[PUB_BANDS] == 0).any(axis=1)
    issue("P6", "public", f"reflectance > 1.0 in any band (max {np.nanmax(refl.values):.3f})", hi.sum(), n,
          ex(p[hi], ["pixel_id", "image_id", "b2_refl", "b8_refl", "scl"]),
          "keep raw DN; clamp/mask at featurization (saturation/cloud), document")
    issue("P7", "public", "any band DN == 0 (no-data or clamped)", zero.sum(), n,
          ex(p[zero], ["pixel_id", "image_id"] + PUB_BANDS[:4]), "mark as no-data per band (new export: NaN + no_data)")
    # indices
    for idx, thr in [("evi", 10), ("reci", 50), ("sr", 50)]:
        bad = p[idx].notna() & (~np.isfinite(p[idx]) | (p[idx].abs() > thr))
        issue(f"P8_{idx}", "public", f"`{idx}` non-finite or |{idx}| > {thr} (unbounded ratio; max |{idx}| "
              f"{np.nanmax(np.abs(p[idx].replace([np.inf, -np.inf], np.nan))):.1f})", bad.sum(), n,
              ex(p[bad], ["pixel_id", "image_id", "b2_refl", "b4_refl", "b8_refl", idx]),
              "do not ship derived indices in the release; compute bounded indices at featurization on clear obs")
    rep = (p.red_edge_position - p[["b5_refl", "b6_refl", "b7_refl"]].mean(axis=1)).abs() < 1e-6
    issue("P9", "public", "`red_edge_position` is the mean of B5-B7 reflectance, not a red-edge position (nm)",
          rep.sum(), int(p.red_edge_position.notna().sum()), "", "rename or drop")
    npt = p.tree_count > 1
    issue("P10", "public", "`ndvi_per_tree` = ndvi / tree_count (not physically meaningful); rows with tree_count > 1",
          npt.sum(), int(p.tree_count.notna().sum()), "", "drop from release")
    # missing data
    nan_rows = p[PUB_BANDS].isna().any(axis=1)
    issue("P11", "public", "rows with a missing band value", nan_rows.sum(), n,
          ex(p[nan_rows], ["pixel_id", "image_id"] + PUB_BANDS[:3]), "explicit no-data flag per row")
    # coordinates
    lat = (p.pixel_south + p.pixel_north) / 2
    h_m = (p.pixel_north - p.pixel_south) * 111_320
    w_m = (p.pixel_east - p.pixel_west) * 111_320 * np.cos(np.deg2rad(lat))
    per_pix = pd.DataFrame(dict(pixel_id=p.pixel_file, w=w_m, h=h_m)).dropna().drop_duplicates("pixel_id")
    badbox = (per_pix.w - 10).abs().gt(1) | (per_pix.h - 10).abs().gt(1)
    issue("P12", "public", f"pixel bounds not ~10 m x 10 m (+-1 m); median {per_pix.w.median():.2f} x "
          f"{per_pix.h.median():.2f} m", badbox.sum(), len(per_pix), ex(per_pix[badbox], ["pixel_id", "w", "h"]),
          "publish the exact UTM pixel (EPSG, row/col) rather than lat/lon box")
    dis = pd.read_csv(f"{data}/inputs/pixels_t129_header_vs_metadata_disagreements.csv")
    issue("P13", "public", "pixel_id whose S2 header centre is far from its tree/metadata centre (location_id reused "
          "for two places; = T132 F1)", len(dis), len(files), ex(dis, list(dis.columns)[:6]),
          "re-key colliding location_ids; pair each tree with the pixel containing it; drop until fixed")
    pd.DataFrame({"tz_offset_h": off_h, "pixel_file": p.pixel_file}).groupby("tz_offset_h").pixel_file.nunique() \
        .rename("pixels").to_csv(f"{out}/public_tz_offset_pixels.csv")
    return p, files


def audit_new(data, out, workers, limit):
    jdir = f"{data}/t129c/joined/pixels"
    paths = sorted(os.path.join(jdir, f) for f in os.listdir(jdir))
    if limit:
        paths = paths[:limit]
    with Pool(workers) as pool:
        j = pd.concat(pool.map(read_joined, paths, chunksize=64), ignore_index=True)
    for c in ["pixel_id", "facility", "mgrs_tile", "cs_status", "source"]:
        j[c] = j[c].astype(str).astype("category")
    n = len(j)
    pix = pd.read_csv(f"{data}/inputs/pixels_t129.csv")
    region = dict(zip(pix.pixel_id, np.where(pix.lat > 20, "Rajasthan", "Karnataka")))  # as in t129c_join.py
    j["region"] = j.pixel_id.astype(str).map(region).astype("category")
    t = pd.to_datetime(j.acquired_utc, utc=True, errors="coerce", format="mixed")
    j["month"] = t.dt.strftime("%Y-%m")
    issue("N1", "new", "rows whose acquisition time does not parse as UTC", t.isna().sum(), n, "",
          "none needed if 0")
    dupe = j.duplicated(["pixel_id", "datatake"], keep=False)
    issue("N2", "new", "rows sharing (pixel, datatake) with another row (overlapping MGRS tiles); kept, flagged by "
          "datatake", dupe.sum(), n, ex(j[dupe].sort_values(["pixel_id", "datatake"]),
                                         ["pixel_id", "datatake", "mgrs_tile", "facility"], 2),
          "add an explicit `duplicate_group` column; featurization keeps one per datatake (highest cs_cdf)",
          extra_rows_beyond_first=int(j.duplicated(["pixel_id", "datatake"]).sum()))
    dday = j.assign(day=t.dt.strftime("%Y-%m-%d")).duplicated(["pixel_id", "day"], keep=False)
    issue("N2b", "new", "rows sharing (pixel, UTC day) with another row (comparable to P2)", dday.sum(), n,
          ex(j[dday].sort_values(["pixel_id", "acquired_utc"]), ["pixel_id", "item_id", "datatake", "source"], 2),
          "as N2")
    clear = j.cs_cdf >= 0.6
    sc = j.scene_cloud_cover >= 30
    issue("N3", "new", "Cloud Score+-clear (cs_cdf >= 0.6) rows from scenes the old 30% filter would drop",
          (clear & sc).sum(), int(clear.sum()), ex(j[clear & sc], ["pixel_id", "item_id", "scene_cloud_cover", "cs_cdf"]),
          "this is the recovered data; no scene filter")
    sclc = j.SCL.isin([4, 5])
    ct = pd.crosstab(clear.rename("cs_clear"), sclc.rename("scl_4_5"))
    ct.to_csv(f"{out}/new_cs_vs_scl.csv")
    issue("N4", "new", f"Cloud Score+ and SCL disagree (cs clear vs SCL in {{4,5}}); crosstab {ct.to_dict()}",
          (clear != sclc)[j.cs_cdf.notna()].sum(), int(j.cs_cdf.notna().sum()),
          ex(j[clear & ~sclc], ["pixel_id", "item_id", "SCL", "cs_cdf"]),
          "primary mask cs_cdf; report SCL agreement; validation-only sensitivity of the threshold")
    nocs = j.cs_cdf.isna() & ~j.no_data.astype(bool)
    issue("N5", "new", f"rows with data but no Cloud Score+ (cs_status: {j.loc[nocs, 'cs_status'].value_counts().to_dict()})",
          nocs.sum(), n, ex(j[nocs], ["pixel_id", "item_id", "cs_status"]),
          "keep rows, cs NaN; exclude from cs-clear featurization; list them (per_pixel_join.csv)")
    h = j[["harmonized_" + b for b in BANDS]]
    sat = (j[BANDS] >= 32767).any(axis=1)
    issue("N6", "new", "Planetary Computer rows with a saturated band (raw DN >= 32767)", sat.sum(), n,
          ex(j[sat], ["pixel_id", "item_id", "B01", "B02", "SCL", "cs_cdf"]), "mask saturated bands per value")
    hi = (h > 10000).any(axis=1)
    issue("N7", "new", "rows with harmonized reflectance > 1.0 in any band", hi.sum(), n,
          ex(j[hi], ["pixel_id", "item_id", "harmonized_B02", "harmonized_B08", "SCL", "cs_cdf"]),
          "keep raw; featurization uses cs-clear obs only and clips")
    hi_clear = hi & clear
    issue("N7b", "new", "... of which Cloud Score+-clear", hi_clear.sum(), int(clear.sum()),
          ex(j[hi_clear], ["pixel_id", "item_id", "harmonized_B02", "harmonized_B08", "SCL", "cs_cdf"]),
          "inspect; likely bright surfaces or mask misses")
    zero = (h == 0).any(axis=1)
    issue("N8", "new", "rows with a harmonized band clamped to 0 (raw < 1000 offset)", zero.sum(), n,
          ex(j[zero], ["pixel_id", "item_id", "B02", "harmonized_B02", "SCL"]), "flag; dark-object/shadow")
    nd = j.no_data.astype(bool)
    issue("N9", "new", "rows with no data in any band (scene edge after fallback)", nd.sum(), n,
          ex(j[nd], ["pixel_id", "item_id", "fallback_from_item_id"]), "kept as explicit no-data rows")
    part = ~nd & h.isna().any(axis=1)  # harmonized: EE gap rows carry no raw DNs by design
    only60 = ~nd & h[["harmonized_" + b for b in BANDS if b not in B60]].isna().all(axis=1)
    issue("N10", "new", f"rows with some but not all bands missing (of which only 60 m bands valid: {int(only60.sum())})",
          part.sum(), n, ex(j[part], ["pixel_id", "item_id", "B01", "B02", "B08"]),
          "per-band no-data; fallback should trigger per band (open)")
    fb = j.fallback_from_item_id.notna()
    issue("N11", "new", "rows read from a fallback version because the selected version had no data at the pixel",
          fb.sum(), n, ex(j[fb], ["pixel_id", "item_id", "fallback_from_item_id"]), "documented, per-row provenance")
    gap = j.source == "earth_engine"
    issue("N12", "new", "rows gap-filled from Earth Engine (acquisition missing on Planetary Computer)",
          gap.sum(), n, ex(j[gap], ["pixel_id", "ee_sys_index", "month"]), "tagged source=earth_engine (D2)")
    j.groupby(["region", "facility", t.dt.year.rename("year")], observed=True).size().rename("rows") \
        .to_csv(f"{out}/new_facility_by_region_year.csv")
    # clear observations per pixel-month: old rule (scene<30 and SCL 4/5) vs new (cs_cdf >= 0.6)
    old_clear = (~sc) & sclc
    first = ~j.duplicated(["pixel_id", "datatake"])
    pm = j[first].assign(old=old_clear[first], new=clear[first], mon=t[first].dt.month) \
        .groupby(["region", "pixel_id", "mon"], observed=True)[["old", "new"]].sum() \
        .groupby(["region", "mon"], observed=True).mean() / 2
    pm.round(3).to_csv(f"{out}/clear_obs_per_pixel_year_by_month.csv")
    return j


def compare(p, j, out):
    pk = p.assign(pixel_id=p.pixel_file.astype(str))[["pixel_id", "image_id"] + PUB_BANDS + ["scl"]]
    jj = j[j.ee_sys_index.notna()][["pixel_id", "ee_sys_index", "facility", "processing_baseline", "source"] +
                                   ["harmonized_" + PUB_TO_NEW[b] for b in PUB_BANDS] + ["SCL"]].copy()
    jj["pixel_id"] = jj.pixel_id.astype(str)
    jj = jj.drop_duplicates(["pixel_id", "ee_sys_index"])
    m = pk.merge(jj, left_on=["pixel_id", "image_id"], right_on=["pixel_id", "ee_sys_index"], how="left",
                 indicator=True)
    found = m._merge == "both"
    pix_new = set(j.pixel_id.astype(str).unique())
    in_scope = m.pixel_id.isin(pix_new)
    issue("C1", "public-vs-new", "public rows (pixels in the new export) with no matching new row by EE image id",
          (~found & in_scope).sum(), int(in_scope.sum()), ex(m[~found & in_scope], ["pixel_id", "image_id"]),
          "explained if EE image was replaced by a reprocessed product (different system:index)")
    mm = m[found].copy()
    diff = np.zeros(len(mm))
    for b in PUB_BANDS:
        diff = np.maximum(diff, (mm[b] - mm["harmonized_" + PUB_TO_NEW[b]]).abs().fillna(0).values)
    mm["max_abs_diff"] = diff
    mm["scl_equal"] = mm.scl == mm.SCL
    g = mm.groupby(["facility", "source"], observed=True).agg(rows=("max_abs_diff", "size"),
                                                              exact=("max_abs_diff", lambda s: int((s == 0).sum())),
                                                              median_max_abs_diff=("max_abs_diff", "median"),
                                                              scl_equal=("scl_equal", "sum")).reset_index()
    g.to_csv(f"{out}/public_vs_new_values_by_facility.csv", index=False)
    print(g.to_string(), flush=True)
    issue("C2", "public-vs-new", "matched rows whose band values differ (version/facility change; S2RP vs EE "
          "baseline >= 05.10 was exact in T128b)", (mm.max_abs_diff > 0).sum(), len(mm),
          ex(mm[mm.max_abs_diff > 0], ["pixel_id", "image_id", "facility", "max_abs_diff"]),
          "release records facility/baseline per row; values frozen on GCS")
    per = pd.DataFrame({"public_rows": p.groupby(p.pixel_file.astype(str)).size(),
                        "new_rows": j.groupby(j.pixel_id.astype(str), observed=True).size(),
                        "new_cs_clear": j[j.cs_cdf >= 0.6].groupby(j.pixel_id.astype(str), observed=True).size()})
    per.to_csv(f"{out}/per_pixel_rows_public_vs_new.csv")
    miss = per.new_rows.isna()
    issue("C3", "public-vs-new", "public pixels absent from the new export (no header bounds or ambiguous id; "
          "listed in inputs/pixels_t129_excluded.csv)", miss.sum(), len(per), ",".join(per[miss].index[:3]),
          "obtain bounds for the 258 (public all_metadata lacks them) or drop from the release")


EE_BANDS = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12"]
EE_B60 = ["B1", "B9"]
PUB_TO_EE = {b: b.upper() for b in PUB_BANDS}
EE_COLS = ["pixel_id", "query_lon", "query_lat", "sys_index", "acquired_utc", "MGRS_TILE", "PROCESSING_BASELINE",
           "CLOUDY_PIXEL_PERCENTAGE", "DATATAKE_IDENTIFIER", "SPACECRAFT_NAME", "SCL", "cs", "cs_cdf", "WVP", "AOT",
           "region", "centre_source"] + EE_BANDS


def audit_new_ee(data, out, limit, table="t129_ee_release/s2_ee_rows.parquet"):
    flt = None
    if limit:
        keep = pd.read_csv(f"{data}/inputs/pixels_b029_ee.csv").pixel_id.head(limit).tolist()
        flt = [("pixel_id", "in", keep)]
    j = pd.read_parquet(f"{data}/{table}", columns=EE_COLS, filters=flt)
    for c in ["pixel_id", "MGRS_TILE", "region", "centre_source", "SPACECRAFT_NAME", "DATATAKE_IDENTIFIER"]:
        j[c] = j[c].astype("category")
    for c in EE_BANDS + ["SCL", "cs", "cs_cdf", "CLOUDY_PIXEL_PERCENTAGE", "WVP", "AOT"]:
        j[c] = j[c].astype("float32")
    n = len(j)
    t = pd.to_datetime(j.acquired_utc, utc=True, errors="coerce", format="mixed")
    j["month"] = t.dt.strftime("%Y-%m")
    issue("E1", "ee", "rows whose acquisition time does not parse as UTC", t.isna().sum(), n, "", "none needed if 0")
    yr = t.dt.year
    issue("E1b", "ee", f"rows outside 2022-2023 (rows by year {yr.value_counts().sort_index().to_dict()})",
          (~yr.isin([2022, 2023])).sum(), n, "", "none needed if 0")
    dupe = j.duplicated(["pixel_id", "DATATAKE_IDENTIFIER"], keep=False)
    issue("E2", "ee", "rows sharing (pixel, datatake) with another row (overlapping MGRS tiles or granule pieces); "
          "kept, flagged by datatake", dupe.sum(), n,
          ex(j[dupe].sort_values(["pixel_id", "DATATAKE_IDENTIFIER"]), ["pixel_id", "sys_index", "MGRS_TILE"], 2),
          "add an explicit `duplicate_group` column; featurization keeps one per datatake (highest cs_cdf)",
          extra_rows_beyond_first=int(j.duplicated(["pixel_id", "DATATAKE_IDENTIFIER"]).sum()))
    same_tile = j.duplicated(["pixel_id", "DATATAKE_IDENTIFIER", "MGRS_TILE"], keep=False)
    issue("E2a", "ee", "... same datatake and same MGRS tile (several EE products for one granule)", same_tile.sum(), n,
          ex(j[same_tile], ["pixel_id", "sys_index", "B8"], 2), "keep, flag; one per acquisition at featurization")
    dday = j.assign(day=t.dt.strftime("%Y-%m-%d")).duplicated(["pixel_id", "day"], keep=False)
    issue("E2b", "ee", "rows sharing (pixel, UTC day) with another row (comparable to P2)", dday.sum(), n,
          ex(j[dday].sort_values(["pixel_id", "acquired_utc"]), ["pixel_id", "sys_index"], 2), "as E2")
    allm = j[EE_BANDS].isna().all(axis=1)
    clear = j.cs_cdf >= 0.6
    sc = j.CLOUDY_PIXEL_PERCENTAGE >= 30
    issue("E3", "ee", "Cloud Score+-clear (cs_cdf >= 0.6) rows from scenes the old 30% filter would drop",
          (clear & sc).sum(), int(clear.sum()), ex(j[clear & sc], ["pixel_id", "sys_index", "CLOUDY_PIXEL_PERCENTAGE", "cs_cdf"]),
          "this is the recovered data; no scene filter")
    sclc = j.SCL.isin([4, 5])
    ct = pd.crosstab(clear.rename("cs_clear"), sclc.rename("scl_4_5"))
    ct.to_csv(f"{out}/new_cs_vs_scl.csv")
    issue("E4", "ee", f"Cloud Score+ and SCL disagree (cs clear vs SCL in {{4,5}}); crosstab {ct.to_dict()}",
          (clear != sclc)[j.cs_cdf.notna()].sum(), int(j.cs_cdf.notna().sum()),
          ex(j[clear & ~sclc], ["pixel_id", "sys_index", "SCL", "cs_cdf"]),
          "primary mask cs_cdf; report SCL agreement; validation-only sensitivity of the threshold")
    nocs = j.cs_cdf.isna() & ~allm
    issue("E5", "ee", f"rows with data but no Cloud Score+ ({int(j.loc[nocs, 'sys_index'].nunique())} images)",
          nocs.sum(), n, ex(j[nocs], ["pixel_id", "sys_index", "month"]),
          "keep rows, cs NaN; exclude from cs-clear featurization; listed in t129_ee_release/images_without_cs.csv")
    b = j[EE_BANDS]
    sat = (b >= 31767).any(axis=1)  # raw 32767 saturation minus the 1000 harmonization offset (>= 04.00)
    issue("E6", "ee", f"rows with a saturated band (harmonized DN >= 31767; max DN {np.nanmax(b.values):.0f})", sat.sum(), n,
          ex(j[sat], ["pixel_id", "sys_index", "B1", "B2", "SCL", "cs_cdf"]), "mask saturated bands per value")
    hi = (b > 10000).any(axis=1)
    issue("E7", "ee", "rows with reflectance > 1.0 (DN > 10000) in any band", hi.sum(), n,
          ex(j[hi], ["pixel_id", "sys_index", "B2", "B8", "SCL", "cs_cdf"]), "keep raw; featurization uses cs-clear obs and clips")
    issue("E7b", "ee", "... of which Cloud Score+-clear", (hi & clear).sum(), int(clear.sum()),
          ex(j[hi & clear], ["pixel_id", "sys_index", "B2", "B8", "SCL", "cs_cdf"]), "inspect; bright surfaces or mask misses")
    zero = (b == 0).any(axis=1)
    issue("E8", "ee", "rows with a band DN == 0 (harmonized offset clamp or no-data)", zero.sum(), n,
          ex(j[zero], ["pixel_id", "sys_index", "B2", "B4", "SCL"]), "flag; dark-object/shadow")
    issue("E9", "ee", "rows with every band masked (scene edge / no-data)", allm.sum(), n,
          ex(j[allm], ["pixel_id", "sys_index"]), "kept as explicit no-data rows")
    part = ~allm & b.isna().any(axis=1)
    only60 = ~allm & j[[c for c in EE_BANDS if c not in EE_B60]].isna().all(axis=1)
    issue("E10", "ee", f"rows with some but not all spectral bands masked (only 60 m bands valid: {int(only60.sum())})",
          part.sum(), n, ex(j[part], ["pixel_id", "sys_index", "B1", "B2", "B8"]), "per-band no-data")
    wvp = j.WVP.isna() & ~allm
    issue("E10b", "ee", "rows with valid bands but WVP masked", wvp.sum(), n, ex(j[wvp], ["pixel_id", "sys_index", "PROCESSING_BASELINE"]),
          "document; WVP not used by the featurizations")
    bl = j.groupby("pixel_id", observed=True).PROCESSING_BASELINE.nunique()
    issue("E11", "ee", f"pixels whose series mixes processing baselines (rows by baseline "
          f"{j.PROCESSING_BASELINE.astype(str).value_counts().sort_index().to_dict()}); Copernicus reprocessing to 05.10 "
          "is partial in EE", (bl > 1).sum(), len(bl), "", "record PROCESSING_BASELINE per row (done); freeze values on GCS")
    fx = j.centre_source == "tree_coordinate_t129d"
    issue("E12", "ee", "pixels whose centre was recomputed from the tree coordinate (T129d location fix)",
          j.loc[fx, "pixel_id"].nunique(), int(j.pixel_id.nunique()), "", "documented in inputs/pixels_t129d_fixed.csv")
    j.groupby(["region", "PROCESSING_BASELINE", yr.rename("year")], observed=True).size().rename("rows") \
        .to_csv(f"{out}/new_baseline_by_region_year.csv")
    old_clear = (~sc) & sclc
    first = ~j.duplicated(["pixel_id", "DATATAKE_IDENTIFIER"])
    pm = j[first].assign(old=old_clear[first], new=clear[first], mon=t[first].dt.month) \
        .groupby(["region", "pixel_id", "mon"], observed=True)[["old", "new"]].sum() \
        .groupby(["region", "mon"], observed=True).mean() / 2
    pm.round(3).to_csv(f"{out}/clear_obs_per_pixel_year_by_month.csv")
    return j


def compare_ee(p, j, out, data, workers, limit):
    pk = p.assign(pixel_id=p.pixel_file.astype(str))[["pixel_id", "image_id"] + PUB_BANDS + ["scl"]]
    jj = j[["pixel_id", "sys_index", "PROCESSING_BASELINE", "centre_source"] + EE_BANDS + ["SCL"]].copy()
    jj["pixel_id"] = jj.pixel_id.astype(str)
    m = pk.merge(jj, left_on=["pixel_id", "image_id"], right_on=["pixel_id", "sys_index"], how="left", indicator=True)
    found = m._merge == "both"
    in_scope = m.pixel_id.isin(set(jj.pixel_id))
    fixed = set(jj.loc[jj.centre_source == "tree_coordinate_t129d", "pixel_id"])
    m["fixed"] = m.pixel_id.isin(fixed)
    issue("C1", "public-vs-ee", "public rows (pixels in the EE release) with no EE row of the same image id",
          (~found & in_scope).sum(), int(in_scope.sum()), ex(m[~found & in_scope], ["pixel_id", "image_id"]),
          "explained if EE replaced the product (reprocessing) or the row is outside 2022-2023")
    mm = m[found].copy()
    diff = np.zeros(len(mm))
    for bnd in PUB_BANDS:
        diff = np.maximum(diff, (mm[bnd] - mm[PUB_TO_EE[bnd]]).abs().fillna(0).values)
    mm["max_abs_diff"] = diff
    mm["scl_equal"] = mm.scl == mm.SCL
    g = mm.groupby(["PROCESSING_BASELINE", "fixed"], observed=True).agg(
        rows=("max_abs_diff", "size"), exact=("max_abs_diff", lambda s: int((s == 0).sum())),
        median_max_abs_diff=("max_abs_diff", "median"), scl_equal=("scl_equal", "sum")).reset_index()
    g.to_csv(f"{out}/public_vs_ee_values_by_baseline.csv", index=False)
    print(g.to_string(), flush=True)
    nf = ~mm.fixed
    issue("C2", "public-vs-ee", "matched rows (pixels not moved by T129d) whose band values differ (EE reprocessed "
          "the product in place: T128 found this only at baselines 05.10/05.11)", (mm.max_abs_diff[nf] > 0).sum(),
          int(nf.sum()), ex(mm[nf & (mm.max_abs_diff > 0)], ["pixel_id", "image_id", "PROCESSING_BASELINE", "max_abs_diff"]),
          "release records PROCESSING_BASELINE per row; values frozen on GCS")
    issue("C2b", "public-vs-ee", "matched rows at the 116 T129d pixels whose values differ (expected: different "
          "location)", (mm.max_abs_diff[mm.fixed] > 0).sum(), int(mm.fixed.sum()), "", "as intended")
    per = pd.DataFrame({"public_rows": p.groupby(p.pixel_file.astype(str)).size(),
                        "ee_rows": j.groupby(j.pixel_id.astype(str), observed=True).size(),
                        "ee_cs_clear": j[j.cs_cdf >= 0.6].groupby(j.pixel_id.astype(str), observed=True).size()})
    per.to_csv(f"{out}/per_pixel_rows_public_vs_new.csv")
    miss = per.ee_rows.isna()
    issue("C3", "public-vs-ee", "public pixels absent from the EE release (no header bounds or ambiguous id; listed in "
          "inputs/pixels_t129_excluded.csv)", miss.sum(), len(per), ",".join(per[miss].index[:3]),
          "obtain centres for the 258 (e.g. from the tree coordinate as in T129d) or drop from the release")
    # cross-check against the Planetary Computer join (MPC kept as a cross-check only)
    jdir = f"{data}/t129c/joined/pixels"
    paths = sorted(os.path.join(jdir, f) for f in os.listdir(jdir))
    if limit:
        paths = [q for q in paths if os.path.basename(q).split(".")[0] in set(jj.pixel_id)]
    with Pool(workers) as pool:
        mp = pd.concat(pool.map(read_joined, paths, chunksize=64), ignore_index=True)
    mp["pixel_id"] = mp.pixel_id.astype(str)
    nfx = ~jj.centre_source.eq("tree_coordinate_t129d")
    ek = set(zip(jj.pixel_id[nfx], jj.sys_index[nfx]))
    mk = set(zip(mp.pixel_id[mp.ee_sys_index.notna()], mp.ee_sys_index.dropna().astype(str)))
    issue("C4", "ee-vs-mpc", "EE release rows (pixels not moved by T129d) with no Planetary Computer row joined to the "
          "same EE image (incl. MPC coverage gaps that T129c filled from EE)", len(ek - mk), len(ek), "",
          "MPC is a cross-check only")
    s2rp = mp[(mp.facility.astype(str) == "S2RP") & mp.ee_sys_index.notna()][["pixel_id", "ee_sys_index"] +
                                                                              ["harmonized_" + c for c in BANDS]]
    x = s2rp.merge(jj[nfx & (jj.PROCESSING_BASELINE.astype(float) >= 5.10)], left_on=["pixel_id", "ee_sys_index"],
                   right_on=["pixel_id", "sys_index"])
    d = np.zeros(len(x))
    for a_, b_ in zip(BANDS, EE_BANDS):
        d = np.maximum(d, (x["harmonized_" + a_] - x[b_]).abs().fillna(0).values)
    issue("C5", "ee-vs-mpc", "S2RP (MPC) vs EE baseline >= 05.10 rows whose band values differ (T128b: 0 expected)",
          int((d > 0).sum()), len(x), "", "none needed if 0")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data"); ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--source", choices=["mpc", "ee"], default="mpc")
    ap.add_argument("--ee-table", default="t129_ee_release/s2_ee_rows.parquet")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=False)
    t0 = time.time()
    p, files = audit_public(a.data, a.out, a.limit)
    if a.source == "ee":
        j = audit_new_ee(a.data, a.out, a.limit, a.ee_table)
        compare_ee(p, j, a.out, a.data, a.workers, a.limit)
    else:
        j = audit_new(a.data, a.out, a.workers, a.limit)
        compare(p, j, a.out)
    led = pd.DataFrame(LEDGER)
    led.to_csv(f"{a.out}/ledger.csv", index=False)
    json.dump(dict(public_rows=len(p), public_files=len(files), new_rows=len(j),
                   new_pixels=int(j.pixel_id.nunique()), limit=a.limit, source=a.source, seconds=round(time.time() - t0),
                   ledger=LEDGER), open(f"{a.out}/summary.json", "w"), indent=1, default=str)
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

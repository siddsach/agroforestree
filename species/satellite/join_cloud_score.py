"""T129c: join Earth Engine Cloud Score+ to the Planetary Computer S2 export and fill MPC gaps from EE (D1, D2).

Key: (pixel_id, datatake sensing time, MGRS tile); MPC from item_id (S2B_MSIL2A_<datatake>_...), EE from system:index.
(a) D1: every MPC row gets `cs`/`cs_cdf` from the matching EE image. If EE holds several images for the key (separate
    granule pieces of one datatake), the one whose harmonized bands are closest to the MPC row is used;
    `ee_candidates` and `ee_match_max_abs_diff` record this. Rows with no EE match keep empty cs (`cs_status`); no
    other mask is substituted.
(b) D2: keys EE has but MPC lacks get one EE row (`source=earth_engine`): the EE image with band data, highest
    PROCESSING_BASELINE, then latest system:index. Its harmonized_* columns hold EE S2_SR_HARMONIZED DNs (already
    offset-corrected and clamped); raw band columns are empty because the raw DN cannot be recovered from clamped
    values. facility = ESA, processing_baseline = EE PROCESSING_BASELINE. MPC rows get `source=planetary_computer`.

usage: join_cloud_score.py MPC_EXPORT_DIR EE_EXPORT_DIR PIXELS_CSV OUT_DIR [--workers N]
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import os

import numpy as np
import pandas as pd

PAIRS = [("B01", "B1"), ("B02", "B2"), ("B03", "B3"), ("B04", "B4"), ("B05", "B5"), ("B06", "B6"), ("B07", "B7"),
         ("B08", "B8"), ("B8A", "B8A"), ("B09", "B9"), ("B11", "B11"), ("B12", "B12")]
KEY = ["pixel_id", "datatake", "mgrs_tile"]


def ee_to_mpc_schema(e):
    """EE gap rows in the MPC column layout."""
    out = pd.DataFrame({
        "pixel_id": e.pixel_id, "query_lon": e.query_lon, "query_lat": e.query_lat, "item_id": e.sys_index,
        "acquired_utc": e.acquired_utc, "facility": "ESA", "alternate_item_ids": None, "mgrs_tile": e.MGRS_TILE,
        "platform": e.SPACECRAFT_NAME, "relative_orbit": e.SENSING_ORBIT_NUMBER, "orbit_state": e.SENSING_ORBIT_DIRECTION.str.lower(),
        "processing_baseline": e.PROCESSING_BASELINE, "product_uri": None, "granule_id": e.GRANULE_ID,
        "datatake_id": e.DATATAKE_IDENTIFIER, "scene_cloud_cover": e.CLOUDY_PIXEL_PERCENTAGE,
        "mean_solar_zenith": e.MEAN_SOLAR_ZENITH_ANGLE, "mean_solar_azimuth": e.MEAN_SOLAR_AZIMUTH_ANGLE,
        "fallback_from_item_id": None, "no_data": e[[f"ee_{b}" for _, b in PAIRS]].isna().all(axis=1)})
    for a, _ in PAIRS:
        out[a] = np.nan
    for x in ["SCL", "AOT", "WVP"]:
        out[x] = e[x] if x in e else np.nan
    for a, b in PAIRS:
        out[f"harmonized_{a}"] = e[f"ee_{b}"]
    return out


def one(pid, mpc_dir, ee_dir, out_dir):
    mf, ef = f"{mpc_dir}/pixels/{pid}.csv.gz", f"{ee_dir}/pixels/{pid}.csv.gz"
    m = pd.read_csv(mf) if os.path.exists(mf) else None
    e = pd.read_csv(ef) if os.path.exists(ef) else None
    if m is None and (e is None or len(e) == 0):
        return dict(pixel_id=pid, status="no_rows")
    if e is None or len(e) == 0:
        e = pd.DataFrame(columns=["sys_index", "MGRS_TILE", "cs", "cs_cdf"] + [b for _, b in PAIRS])
    e = e.assign(datatake=e.sys_index.astype(str).str[:15], mgrs_tile=e.MGRS_TILE, pixel_id=pid)
    e = e.rename(columns={b: f"ee_{b}" for _, b in PAIRS})  # EE B8A/B11/B12 would collide with MPC raw columns
    stats = dict(pixel_id=pid, status="ok", ee_rows=int(len(e)), ee_status="present" if os.path.exists(ef) else "missing")
    parts = []
    if m is not None:
        m = m.assign(datatake=m.item_id.str.split("_").str[2])
        j = m.reset_index().merge(e[KEY + ["sys_index", "cs", "cs_cdf"] + [f"ee_{b}" for _, b in PAIRS]], on=KEY, how="left")
        diff = np.column_stack([(j[f"harmonized_{a}"] - j[f"ee_{b}"]).abs().values for a, b in PAIRS])
        j["ee_match_max_abs_diff"] = np.where(np.isnan(diff).all(axis=1), np.nan, np.nanmax(np.where(np.isnan(diff), -1, diff), axis=1))
        j["ee_candidates"] = j.groupby("index").sys_index.transform("count")
        j["_rank"] = j.ee_match_max_abs_diff.fillna(1e9)
        j = j.sort_values(["index", "_rank"]).drop_duplicates("index")
        j["cs_status"] = np.where(j.sys_index.isna(), "no_ee_image", np.where(j.cs.isna(), "ee_image_without_cs", "ok"))
        j = j.rename(columns={"sys_index": "ee_sys_index"}).drop(columns=["_rank"] + [f"ee_{b}" for _, b in PAIRS])
        j["source"] = "planetary_computer"
        parts.append(j.drop(columns="index"))
        stats.update(mpc_rows=int(len(m)), cs_ok=int((j.cs_status == "ok").sum()),
                     no_ee_image=int((j.cs_status == "no_ee_image").sum()),
                     ee_image_without_cs=int((j.cs_status == "ee_image_without_cs").sum()),
                     multi_candidate=int((j.ee_candidates > 1).sum()))
        have = set(map(tuple, m[KEY].values))
    else:
        have = set()
        stats.update(mpc_rows=0, cs_ok=0, no_ee_image=0, ee_image_without_cs=0, multi_candidate=0)
    gap = e[[k not in have for k in map(tuple, e[KEY].values)]]
    if len(gap):
        gap = gap.assign(_data=gap[[f"ee_{b}" for _, b in PAIRS]].notna().any(axis=1),
                         _second=gap.sys_index.str[16:31])
        gap = gap.sort_values(["_data", "PROCESSING_BASELINE", "_second"], ascending=False).drop_duplicates(KEY)
        g = ee_to_mpc_schema(gap)
        g["datatake"], g["cs"], g["cs_cdf"] = gap.datatake.values, gap.cs.values, gap.cs_cdf.values
        g["ee_sys_index"], g["ee_candidates"] = gap.sys_index.values, 1
        g["ee_match_max_abs_diff"] = np.nan
        g["cs_status"] = np.where(g.cs.isna(), "ee_image_without_cs", "ok")
        g["source"] = "earth_engine"
        parts.append(g)
        stats.update(gap_rows=int(len(g)), gap_months=g.acquired_utc.str[:7].value_counts().to_dict())
    else:
        stats.update(gap_rows=0, gap_months={})
    df = pd.concat(parts, ignore_index=True).sort_values(["acquired_utc", "mgrs_tile"])
    path = f"{out_dir}/pixels/{pid}.csv.gz"
    df.to_csv(path + ".tmp", index=False, compression="gzip")
    os.replace(path + ".tmp", path)
    stats["rows"] = int(len(df))
    stats["month_cs"] = (df.assign(month=df.acquired_utc.str[:7], ok=df.cs_status == "ok")
                         .groupby(["source", "month"]).ok.agg(["size", "sum"]).reset_index().values.tolist())
    stats["sha256"] = hashlib.sha256(open(path, "rb").read()).hexdigest()
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mpc_dir")
    ap.add_argument("ee_dir")
    ap.add_argument("pixels_csv")
    ap.add_argument("out_dir")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    os.makedirs(f"{a.out_dir}/pixels", exist_ok=True)
    px = pd.read_csv(a.pixels_csv)
    region = dict(zip(px.pixel_id, np.where(px.lat > 20, "Rajasthan", "Karnataka")))
    with cf.ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(one, px.pixel_id, [a.mpc_dir] * len(px), [a.ee_dir] * len(px), [a.out_dir] * len(px), chunksize=50))
    st = pd.DataFrame(res)
    st["region"] = st.pixel_id.map(region)
    mc = pd.DataFrame([dict(pixel_id=r["pixel_id"], source=s, month=mo, rows=n, cs_ok=k)
                       for r in res if r["status"] == "ok" for s, mo, n, k in r["month_cs"]])
    mc["region"] = mc.pixel_id.map(region)
    by_month = mc.groupby(["region", "source", "month"])[["rows", "cs_ok"]].sum().assign(
        cs_join_rate=lambda d: (d.cs_ok / d.rows).round(4)).reset_index()
    by_month.to_csv(f"{a.out_dir}/cs_join_by_region_source_month.csv", index=False)
    gaps = pd.DataFrame([dict(pixel_id=r["pixel_id"], month=mo, rows=n) for r in res if r["status"] == "ok"
                         for mo, n in r["gap_months"].items()])
    if len(gaps):
        gaps["region"] = gaps.pixel_id.map(region)
        gaps.groupby(["region", "month"]).rows.sum().reset_index().to_csv(f"{a.out_dir}/gap_fill_by_region_month.csv", index=False)
    st.drop(columns=["month_cs", "gap_months"]).to_csv(f"{a.out_dir}/per_pixel_join.csv", index=False)
    ok = st[st.status == "ok"]
    tot = lambda c: int(ok[c].sum())
    summary = dict(pixels=int(len(px)), status=st.status.value_counts().to_dict(),
                   ee_pixel_files_missing=int((st.get("ee_status") == "missing").sum()),
                   mpc_rows=tot("mpc_rows"), cs_ok=tot("cs_ok"), cs_join_rate=tot("cs_ok") / max(tot("mpc_rows"), 1),
                   no_ee_image=tot("no_ee_image"), ee_image_without_cs=tot("ee_image_without_cs"),
                   multi_candidate=tot("multi_candidate"), gap_rows=tot("gap_rows"), rows=tot("rows"),
                   by_region={r: dict(mpc_rows=int(g.mpc_rows.sum()), cs_ok=int(g.cs_ok.sum()), gap_rows=int(g.gap_rows.sum()))
                              for r, g in ok.groupby("region")},
                   files_sha256=dict(zip(ok.pixel_id + ".csv.gz", ok.sha256)))
    json.dump(summary, open(f"{a.out_dir}/manifest.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "files_sha256"}, indent=1))


if __name__ == "__main__":
    main()

"""B029 T129 input: pixel centres for every pixel in the public publication manifest.

Primary source: the pixel bounds in the header of each public S2 CSV (fetch_pixel_centres.py output), i.e. the pixel
whose S2 data was released. Public CSVs with an older schema have no bounds; for those, the centre comes from the
public all_metadata.json (accepted_pixels[].pixel_info.center, the field the historical extractor sampled), but only
if the pixel_id is unambiguous there: some location_ids are reused for different places, so a pixel_id can map to
several centres. Every other pixel is listed with a reason. Metadata-vs-header disagreements are written for T130.

usage: build_pixels_t129.py ALL_METADATA_JSON MANIFEST_CSV HEADER_CENTRES_CSV PILOT_PIXELS_CSV OUT_DIR
"""
import argparse
import hashlib
import json
import os

import numpy as np
import pandas as pd

TOL_DEG = 1e-6  # ~0.1 m: same centre up to float formatting


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("all_metadata")
    ap.add_argument("manifest")
    ap.add_argument("header_centres")
    ap.add_argument("pilot_pixels")
    ap.add_argument("out_dir")
    a = ap.parse_args()
    recs = []
    for loc in json.load(open(a.all_metadata)):
        for p in loc.get("accepted_pixels", []):
            c = (p.get("pixel_info") or {}).get("center") or []
            if len(c) == 2:
                recs.append(dict(pixel_id=f"{loc['location_id']}_{p.get('direction')}", lon=c[0], lat=c[1]))
    meta = pd.DataFrame(recs)
    loc_counts = pd.Series([l["location_id"] for l in json.load(open(a.all_metadata))]).value_counts()
    dup_locs = set(loc_counts[loc_counts > 1].index)
    meta["loc"] = meta.pixel_id.str.rsplit("_", n=1).str[0]
    meta_unique = meta[~meta["loc"].isin(dup_locs)].drop_duplicates("pixel_id")

    pids = pd.read_csv(a.manifest)["pixel_id"].drop_duplicates()
    hdr = pd.read_csv(a.header_centres).drop_duplicates("pixel_id", keep="last")
    df = pd.DataFrame({"pixel_id": pids}).merge(hdr, on="pixel_id", how="left")
    df["status"] = df.status.fillna("not_fetched")
    df["centre_source"] = np.where(df.status == "ok", "s2_csv_header", None)
    need = df.status != "ok"
    fb = df[need].drop(columns=["lon", "lat"]).merge(meta_unique[["pixel_id", "lon", "lat"]], on="pixel_id", how="left")
    df.loc[need, ["lon", "lat"]] = fb[["lon", "lat"]].values
    df.loc[need & df.lon.notna(), "centre_source"] = "all_metadata"
    df["pixel_id_loc"] = df.pixel_id.str.rsplit("_", n=1).str[0]
    df["reason"] = None
    df.loc[need & df.lon.isna() & df.pixel_id_loc.isin(dup_locs), "reason"] = "no_header_bounds_and_ambiguous_location_id"
    df.loc[need & df.lon.isna() & df.reason.isna(), "reason"] = "no_header_bounds_and_not_in_metadata:" + df.status

    os.makedirs(a.out_dir, exist_ok=True)
    out = os.path.join(a.out_dir, "pixels_t129.csv")
    ok = df[df.lon.notna()]
    ok[["pixel_id", "lon", "lat", "centre_source"]].to_csv(out, index=False)
    excluded = df[df.lon.isna()][["pixel_id", "status", "reason"]]
    excluded.to_csv(os.path.join(a.out_dir, "pixels_t129_excluded.csv"), index=False)

    # metadata vs header disagreements (T130 input): compare against every metadata candidate for the pixel_id
    cmp = df[df.status == "ok"][["pixel_id", "lon", "lat"]].merge(meta[["pixel_id", "lon", "lat"]], on="pixel_id",
                                                                    suffixes=("", "_meta"))
    cmp["d_deg"] = np.maximum(abs(cmp.lon - cmp.lon_meta), abs(cmp.lat - cmp.lat_meta))
    best = cmp.groupby("pixel_id").d_deg.min()
    disagree = cmp[cmp.pixel_id.isin(best[best > TOL_DEG].index)]
    disagree.to_csv(os.path.join(a.out_dir, "pixels_t129_header_vs_metadata_disagreements.csv"), index=False)

    pilot = pd.read_csv(a.pilot_pixels).merge(ok, on="pixel_id", suffixes=("_pilot", ""))
    pilot_maxdiff = float(np.abs(pilot[["lon_pilot", "lat_pilot"]].values - pilot[["lon", "lat"]].values).max())
    summary = dict(manifest_pixels=int(len(pids)), header_status=df.status.value_counts().to_dict(),
                   output_pixels=int(len(ok)), centre_source=ok.centre_source.value_counts().to_dict(),
                   excluded=int(len(excluded)), excluded_reasons=excluded.reason.value_counts().to_dict(),
                   duplicate_location_ids_in_metadata=len(dup_locs),
                   header_pixels_compared_with_metadata=int(best.size),
                   header_pixels_not_in_metadata=int((df.status == "ok").sum() - best.size),
                   header_vs_metadata_disagree=int((best > TOL_DEG).sum()),
                   header_vs_metadata_disagree_max_deg=float(best.max()) if best.size else None,
                   pilot_matched=int(len(pilot)), pilot_max_abs_deg_diff=pilot_maxdiff,
                   all_metadata_sha256=sha(a.all_metadata), header_centres_sha256=sha(a.header_centres),
                   manifest_sha256=sha(a.manifest), pixels_t129_sha256=sha(out))
    json.dump(summary, open(os.path.join(a.out_dir, "pixels_t129_summary.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

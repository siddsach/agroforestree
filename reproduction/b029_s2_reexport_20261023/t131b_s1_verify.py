"""B029 T131b: completeness check and release table for the Earth Engine S1_GRD export, plus the T130/T131-style
row checks (time, duplicates, empty rows, value ranges, provenance completeness).

Every public manifest pixel has a file or an explicit exclusion reason (inputs/pixels_t129_excluded.csv); per-file
SHA256 equals the export manifest; query point equals the release centre. Writes OUT_DIR/{summary.json,
release_pixels.csv, s1_ee_rows.parquet}.

usage: t131b_s1_verify.py DATA_DIR EXPORT_REL_DIR OUT_DIR
"""
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

PROV = ["sys_index", "sys_time_start", "platform_number", "orbitProperties_pass", "relativeOrbitNumber_start",
        "orbitNumber_start", "missionDataTakeID", "sliceNumber", "instrumentMode", "polarisations", "resolution_meters",
        "productTimelinessCategory", "GRD_Post_Processing_software_version", "acquired_utc"]


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    data, export, out = sys.argv[1:4]
    os.makedirs(out, exist_ok=True)
    inp = f"{data}/inputs"
    man = pd.read_csv(f"{inp}/publication_manifest_23156.csv")
    px = pd.read_csv(f"{inp}/pixels_b029_ee.csv")
    exc = pd.read_csv(f"{inp}/pixels_t129_excluded.csv")
    m = json.load(open(f"{data}/{export}/manifest.json"))
    files_sha = m["files_sha256"]
    frames, rows = [], []
    for r in px.itertuples():
        f = f"{data}/{export}/pixels/{r.pixel_id}.csv.gz"
        ok = os.path.exists(f)
        digest = sha(f) if ok else None
        df = pd.read_csv(f) if ok else pd.DataFrame()
        rows.append(dict(pixel_id=r.pixel_id, lon=r.lon, lat=r.lat, centre_source=r.centre_source, file=f"{export}/pixels/{r.pixel_id}.csv.gz",
                         file_exists=ok, sha256=digest, sha256_matches_manifest=digest == files_sha.get(f"{r.pixel_id}.csv.gz"),
                         n_rows=len(df), query_matches_centre=bool(len(df) == 0 or (
                             np.allclose(df.query_lon, r.lon, atol=1e-9) and np.allclose(df.query_lat, r.lat, atol=1e-9)))))
        if len(df):
            df["centre_source"] = r.centre_source
            df["region"] = "Karnataka" if r.lat < 20 else "Rajasthan"
            frames.append(df)
    rel = pd.DataFrame(rows)
    rel.to_csv(f"{out}/release_pixels.csv", index=False)
    d = pd.concat(frames, ignore_index=True)
    t = pd.to_datetime(d.acquired_utc, utc=True, format="mixed")
    acct = set(rel.pixel_id) | set(exc.pixel_id)
    empty = d.VV.isna() | d.VH.isna()
    dup = d.n_slices_same_datatake > 1
    ok = ~empty
    summ = dict(
        export=export, export_manifest={k: v for k, v in m.items() if k != "files_sha256"},
        manifest_pixels=len(man), release_pixels=len(rel), excluded_pixels=len(exc),
        unaccounted_manifest_pixels=sorted(set(man.pixel_id) - acct), files_missing=int((~rel.file_exists).sum()),
        sha256_mismatch=int((~rel.sha256_matches_manifest).sum()), query_point_mismatch=int((~rel.query_matches_centre).sum()),
        pixels_with_zero_rows=rel.loc[rel.n_rows == 0, "pixel_id"].tolist(),
        rows=len(d), rows_per_pixel=rel.n_rows.describe().round(1).to_dict(), rows_by_region=d.region.value_counts().to_dict(),
        rows_by_year=t.dt.year.value_counts().sort_index().to_dict(), time_unparsed=int(t.isna().sum()),
        rows_by_mode_pol={f"{k[0]} {k[1]}": int(v) for k, v in d.groupby(["instrumentMode", "polarisations"]).size().items()},
        rows_by_pass=d.orbitProperties_pass.value_counts().to_dict(), rows_by_platform=d.platform_number.value_counts().to_dict(),
        pixels_mixing_passes=int((d.groupby("pixel_id").orbitProperties_pass.nunique() > 1).sum()),
        rows_vv_or_vh_empty=int(empty.sum()), rows_duplicate_slices=int(dup.sum()),
        footprint_contains_point=d.footprint_contains_point.value_counts().to_dict() if "footprint_contains_point" in d else None,
        vv_outside_m40_5=int((ok & ((d.VV < -40) | (d.VV > 5))).sum()), vh_outside_m40_5=int((ok & ((d.VH < -40) | (d.VH > 5))).sum()),
        vh_gt_vv=int((ok & (d.VH > d.VV)).sum()),
        provenance_missing={c: int(d[c].isna().sum()) for c in PROV if c in d},
        ipf_versions=d.GRD_Post_Processing_software_version.astype(str).value_counts().to_dict(),
    )
    d.to_parquet(f"{out}/s1_ee_rows.parquet", index=False)
    summ["parquet_sha256"] = sha(f"{out}/s1_ee_rows.parquet")
    summ["release_pixels_sha256"] = sha(f"{out}/release_pixels.csv")
    json.dump(summ, open(f"{out}/summary.json", "w"), indent=1, default=str)
    print(json.dumps(summ, indent=1, default=str))


if __name__ == "__main__":
    main()

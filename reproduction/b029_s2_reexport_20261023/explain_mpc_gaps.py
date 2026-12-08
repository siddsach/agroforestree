"""B029 T128b follow-up: explain S2RP-vs-EE mismatches and acquisitions present on only one side.

usage: explain_mpc_gaps.py MPC_DIR EE_DIR
"""
import glob
import json
import sys
import time
import urllib.request

import numpy as np
import pandas as pd

MPC, EE = sys.argv[1:3]
UA = "SpeciesMapping-B029/1.0 (+https://github.com/siddsach/SpeciesMapping)"
PAIRS = [("B01", "B1"), ("B02", "B2"), ("B03", "B3"), ("B04", "B4"), ("B05", "B5"), ("B06", "B6"), ("B07", "B7"),
         ("B08", "B8"), ("B8A", "B8A"), ("B09", "B9"), ("B11", "B11"), ("B12", "B12")]
m = pd.concat([pd.read_csv(f) for f in glob.glob(f"{MPC}/pixels/*.csv.gz")], ignore_index=True)
e = pd.concat([pd.read_csv(f) for f in glob.glob(f"{EE}/pixels/*.csv.gz")], ignore_index=True)
e = e[e.pixel_id.isin(m.pixel_id.unique())].rename(columns={b: f"ee_{b}" for _, b in PAIRS} | {"SCL": "ee_SCL"})
m["datatake"] = m.item_id.str.split("_").str[2]
e["datatake"], e["mgrs_tile"] = e.sys_index.str[:15], e.MGRS_TILE
j = m.merge(e, on=["pixel_id", "datatake", "mgrs_tile"], how="outer", indicator=True)

print("== EE rows per (pixel, datatake, tile) > 1:", int(e.duplicated(["pixel_id", "datatake", "mgrs_tile"]).sum()))
b = j[(j._merge == "both") & (j.facility == "S2RP") & (j.PROCESSING_BASELINE >= 5.1)].copy()
eq = np.column_stack([(b[f"harmonized_{a}"] == b[f"ee_{x}"]).values for a, x in PAIRS] + [(b.SCL == b.ee_SCL).values])
bad = b[~eq.all(axis=1)]
print(f"== S2RP vs EE>=5.10 mismatches: {len(bad)} of {len(b)}")
cols = ["pixel_id", "datatake", "mgrs_tile", "PROCESSING_BASELINE", "processing_baseline", "sys_index", "item_id"]
for _, r in bad.head(10).iterrows():
    diffs = {a: (r[f"harmonized_{a}"], r[f"ee_{x}"]) for a, x in PAIRS if r[f"harmonized_{a}"] != r[f"ee_{x}"]}
    if r.SCL != r.ee_SCL:
        diffs["SCL"] = (r.SCL, r.ee_SCL)
    dup = int(((e.pixel_id == r.pixel_id) & (e.datatake == r.datatake) & (e.mgrs_tile == r.mgrs_tile)).sum())
    print(f"   {r.pixel_id} {r.datatake} {r.mgrs_tile} EE={r.PROCESSING_BASELINE} EE_rows_for_key={dup} MPC={r.item_id[-15:]} diffs={diffs}")

oe = j[j._merge == "right_only"]
print(f"\n== EE-only rows: {len(oe)}; distinct (datatake, tile): {oe[['datatake', 'mgrs_tile']].drop_duplicates().shape[0]}")
print("   by EE baseline:", oe.PROCESSING_BASELINE.round(2).value_counts().to_dict())
print("   by month:", pd.to_datetime(oe.datatake.str[:8]).dt.to_period("M").astype(str).value_counts().sort_index().to_dict())
keys = oe[["datatake", "mgrs_tile", "pixel_id", "query_lon_y" if "query_lon_y" in oe else "query_lon", ]].drop_duplicates(["datatake", "mgrs_tile"]).head(6)
lon_col = "query_lon_y" if "query_lon_y" in oe else "query_lon"
lat_col = "query_lat_y" if "query_lat_y" in oe else "query_lat"
for _, r in oe.drop_duplicates(["datatake", "mgrs_tile"]).head(6).iterrows():
    d = r.datatake
    day = f"{d[:4]}-{d[4:6]}-{d[6:8]}"
    body = {"collections": ["sentinel-2-l2a"], "intersects": {"type": "Point", "coordinates": [r[lon_col], r[lat_col]]},
            "datetime": f"{day}T00:00:00Z/{day}T23:59:59Z", "limit": 50}
    req = urllib.request.Request("https://planetarycomputer.microsoft.com/api/stac/v1/search", data=json.dumps(body).encode(),
                                 headers={"User-Agent": UA, "Content-Type": "application/json"})
    found = [f["id"] for f in json.loads(urllib.request.urlopen(req, timeout=60).read())["features"]]
    print(f"   EE-only {r.pixel_id} {d} {r.mgrs_tile}: MPC items that day at this point: {found}")
    time.sleep(0.5)

om = j[j._merge == "left_only"]
print(f"\n== MPC-only rows: {len(om)}; by facility: {om.facility.value_counts().to_dict()}")
allzero = (m[[a for a, _ in PAIRS]].fillna(0) == 0).all(axis=1)
print("   of which all-zero (nodata):", int(((j._merge == 'left_only') & (j[[a for a, _ in PAIRS]].fillna(0) == 0).all(axis=1)).sum()))
print("== all-zero MPC rows total:", int(allzero.sum()), "| in EE too:", int(j[(j._merge == 'both') & (j[[a for a, _ in PAIRS]].fillna(0) == 0).all(axis=1)].shape[0]))
z = j[(j._merge == "both") & (j[[a for a, _ in PAIRS]].fillna(0) == 0).all(axis=1)]
print("   EE values for those rows (B2 non-null share):", round(float(z.ee_B2.notna().mean()), 3) if len(z) else None)

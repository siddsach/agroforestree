"""B029: compare the Planetary Computer pilot export with the Earth Engine pilot export.

usage: compare_mpc_ee.py MPC_DIR EE_DIR OUT_DIR
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

MPC, EE, OUT = sys.argv[1:4]
os.makedirs(OUT, exist_ok=True)
PAIRS = [("B01", "B1"), ("B02", "B2"), ("B03", "B3"), ("B04", "B4"), ("B05", "B5"), ("B06", "B6"), ("B07", "B7"),
         ("B08", "B8"), ("B8A", "B8A"), ("B09", "B9"), ("B11", "B11"), ("B12", "B12")]

m = pd.concat([pd.read_csv(f) for f in glob.glob(f"{MPC}/pixels/*.csv.gz")], ignore_index=True)
e = pd.concat([pd.read_csv(f) for f in glob.glob(f"{EE}/pixels/*.csv.gz")], ignore_index=True)
e = e[e.pixel_id.isin(m.pixel_id.unique())]
e = e.rename(columns={b: f"ee_{b}" for _, b in PAIRS} | {"SCL": "ee_SCL"})
m["datatake"] = m.item_id.str.split("_").str[2]
e["datatake"] = e.sys_index.str[:15]
e["mgrs_tile"] = e.MGRS_TILE
for d in (m, e):
    d["region"] = np.where(d.query_lat > 20, "Rajasthan", "Karnataka")
m["year"] = m.acquired_utc.str[:4]

j = m.merge(e, on=["pixel_id", "datatake", "mgrs_tile"], how="outer", suffixes=("_mpc", "_ee"), indicator=True)
both = j[j._merge == "both"].copy()
bands_eq = np.column_stack([(both[f"harmonized_{a}"] == both[f"ee_{b}"]).values for a, b in PAIRS] + [(both.SCL == both.ee_SCL).values])
both["exact"] = bands_eq.all(axis=1)
both["max_abs_diff"] = np.nanmax(np.column_stack([(both[f"harmonized_{a}"] - both[f"ee_{b}"]).abs().values for a, b in PAIRS]), axis=1)
both["ee_baseline"] = both.PROCESSING_BASELINE.round(2)

by = (both.groupby(["facility", "ee_baseline"]).agg(rows=("exact", "size"), exact=("exact", "mean"),
                                                    median_max_abs_diff=("max_abs_diff", "median")).reset_index())
by.to_csv(f"{OUT}/match_by_facility_and_ee_baseline.csv", index=False)
share = m.groupby(["region", "year"]).facility.value_counts(normalize=True).unstack().fillna(0).round(3)
share.to_csv(f"{OUT}/selected_facility_share.csv")

summary = dict(
    pixels=int(m.pixel_id.nunique()), mpc_rows=int(len(m)), ee_rows=int(len(e)),
    matched=int(len(both)), only_mpc=int((j._merge == "left_only").sum()), only_ee=int((j._merge == "right_only").sum()),
    exact_rows=int(both.exact.sum()), exact_rate=round(float(both.exact.mean()), 4),
    exact_rate_s2rp_vs_ee_ge_5_10=round(float(both[(both.facility == "S2RP") & (both.ee_baseline >= 5.1)].exact.mean()), 4),
    mpc_rows_with_any_null_band=int(m[[a for a, _ in PAIRS]].isna().any(axis=1).sum()),
    mpc_rows_all_zero=int((m[[a for a, _ in PAIRS]].fillna(0) == 0).all(axis=1).sum()),
)
json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=1)
pd.set_option("display.width", 200)
print(json.dumps(summary, indent=1))
print("\nmatch by Planetary Computer facility x Earth Engine baseline:")
print(by.to_string(index=False))
print("\nselected facility share by region/year:")
print(share.to_string())
oe = j[j._merge == "right_only"]
if len(oe):
    print("\nEE-only examples:", oe[["pixel_id", "datatake", "mgrs_tile"]].head(5).to_dict("records"))
om = j[j._merge == "left_only"]
if len(om):
    print("MPC-only examples:", om[["pixel_id", "datatake", "mgrs_tile", "facility"]].head(5).to_dict("records"))

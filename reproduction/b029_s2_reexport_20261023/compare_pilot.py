"""B029 T128 acceptance: compare the new raw S2 export with the historical per-pixel CSVs.

usage: compare_pilot.py EXPORT_DIR OLD_PIXEL_DATA_DIR OUT_DIR
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

EXP, OLD, OUT = sys.argv[1:4]
os.makedirs(OUT, exist_ok=True)
BANDS = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]
CS_CLEAR = 0.60  # Cloud Score+ cs_cdf threshold recommended by its authors as a starting point
MONSOON = [6, 7, 8, 9]

new = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{EXP}/pixels/*.csv.gz"))], ignore_index=True)
pids = new.pixel_id.unique()
old = pd.concat([pd.read_csv(f"{OLD}/{p}_sentinel2_timeseries.csv") for p in pids], ignore_index=True)

new["utc"] = pd.to_datetime(new.acquired_utc)
new["month"] = new.utc.dt.month
new["region"] = np.where(new.query_lat > 20, "Rajasthan", "Karnataka")
new["old_filter_pass"] = new.CLOUDY_PIXEL_PERCENTAGE < 30
new["scl_clear"] = new.SCL.isin([4, 5])
new["csp_clear"] = new.cs_cdf >= CS_CLEAR

# 1) value equivalence on (pixel, image) pairs present in both
m = old.merge(new, left_on=["pixel_id", "image_id"], right_on=["pixel_id", "sys_index"], how="outer", indicator=True)
both = m[m._merge == "both"]
eq = {b: int((both[b.lower()] == both[b]).sum()) for b in BANDS + ["SCL", "QA60"] if b.lower() in both}
mism = {b: int(len(both) - n) for b, n in eq.items()}
only_old = m[m._merge == "left_only"]
only_new = m[m._merge == "right_only"]

# 2) what the old 30% scene filter removed, and what Cloud Score+ says about it
by = []
for (reg, mon), g in new.groupby(["region", "month"]):
    npx = new[new.region == reg].pixel_id.nunique()
    by.append(dict(region=reg, month=mon,
                   acq_per_px_yr=len(g) / npx / 2,
                   old_kept_per_px_yr=g.old_filter_pass.sum() / npx / 2,
                   old_kept_scl_clear_per_px_yr=(g.old_filter_pass & g.scl_clear).sum() / npx / 2,
                   new_csp_clear_per_px_yr=g.csp_clear.sum() / npx / 2,
                   recovered_csp_clear_per_px_yr=(~g.old_filter_pass & g.csp_clear).sum() / npx / 2))
by = pd.DataFrame(by)
by.to_csv(f"{OUT}/monthly_recovery_by_region.csv", index=False)

# 3) agreement between SCL and Cloud Score+ on clear/not-clear
agree = pd.crosstab(new.scl_clear, new.csp_clear, margins=True)
agree.to_csv(f"{OUT}/scl_vs_cloudscoreplus.csv")

summary = dict(
    pixels=int(len(pids)), new_rows=int(len(new)), old_rows=int(len(old)),
    pairs_in_both=int(len(both)), old_rows_missing_from_new=int(len(only_old)), new_rows_not_in_old=int(len(only_new)),
    new_rows_not_in_old_that_fail_old_filter=int((~only_new.old_filter_pass.astype(bool)).sum()) if len(only_new) else 0,
    value_mismatches_on_shared_pairs=mism,
    old_date_range=[str(old.date_string.min()), str(old.date_string.max())],
    new_utc_range=[str(new.utc.min()), str(new.utc.max())],
    cloud_score_plus_missing_rows=int(new.cs_cdf.isna().sum()),
    cs_clear_threshold=CS_CLEAR,
)
json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=1)

pd.set_option("display.width", 200); pd.set_option("display.float_format", lambda x: f"{x:.2f}")
print(json.dumps(summary, indent=1))
if len(only_old):
    print("\nexample old rows missing from new:"); print(only_old[["pixel_id", "image_id", "date_string"]].head().to_string(index=False))
print("\nper pixel per year, by month (old = scene cloud < 30%):")
print(by.pivot(index="month", columns="region", values=["old_kept_scl_clear_per_px_yr", "new_csp_clear_per_px_yr", "recovered_csp_clear_per_px_yr"]).to_string())
print("\nSCL clear (rows) vs Cloud Score+ clear (cols):"); print(agree.to_string())

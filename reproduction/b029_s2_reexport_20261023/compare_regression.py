"""B029 T129 regression: compare a new mpc_export_s2_raw.py export with the T128b pilot export for the same pixels.

The pilot predates eb3df1c (raw 0 written as 0 instead of empty, no per-pixel fallback, harmonized values not
clamped), so the comparison normalises raw 0 to no data and classifies every differing row:
  same_item_equal         same item, all raw bands/SCL/AOT/WVP equal (after normalisation)
  pilot_no_data_now_data  the pilot row had no data; the new row has data (from a fallback or another version)
  higher_ranked_version   the new row uses a version that ranks above the pilot's, and has data
  unexplained             anything else (a failed check)
Harmonized differences on same_item_equal rows must all be eb3df1c fixes: clamp (pilot value < 0, new value 0) or
no data (raw 0, new harmonized empty).

usage: compare_regression.py NEW_EXPORT_DIR PILOT_EXPORT_DIR PIXELS_CSV OUT_JSON
"""
import json
import sys

import numpy as np
import pandas as pd

BANDS = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12"]
RAW = BANDS + ["SCL", "AOT", "WVP"]
KEY = ["pixel_id", "acquired_utc", "mgrs_tile"]


def rank(item_id, facility, baseline):
    return (facility == "S2RP", float(baseline), item_id.split("_")[-1])


def load(d, pids):
    df = pd.concat([pd.read_csv(f"{d}/pixels/{p}.csv.gz") for p in pids], ignore_index=True)
    df[BANDS] = df[BANDS].replace(0, np.nan)
    return df


def main():
    new_dir, old_dir, pixels_csv, out = sys.argv[1:5]
    pids = pd.read_csv(pixels_csv).pixel_id
    new, old = load(new_dir, pids), load(old_dir, pids)
    m = new.merge(old, on=KEY, how="outer", suffixes=("", "_o"), indicator=True)
    both = m[m._merge == "both"].copy()
    eq = lambda c: (both[c] == both[c + "_o"]) | (both[c].isna() & both[c + "_o"].isna())
    raw_eq = np.column_stack([eq(c) for c in RAW]).all(1)
    new_data, old_data = both[BANDS].notna().any(axis=1), both[[b + "_o" for b in BANDS]].notna().any(axis=1)
    higher = np.array([rank(r.item_id, r.facility, r.processing_baseline) > rank(r.item_id_o, r.facility_o, r.processing_baseline_o)
                       for r in both.itertuples()])
    cls = np.select([(both.item_id == both.item_id_o) & raw_eq, ~old_data & new_data, higher & new_data],
                    ["same_item_equal", "pilot_no_data_now_data", "higher_ranked_version"], "unexplained")
    both["class"] = cls
    same = both[cls == "same_item_equal"]
    h_new = np.column_stack([same[f"harmonized_{b}"] for b in BANDS])
    h_old = np.column_stack([same[f"harmonized_{b}_o"] for b in BANDS])
    h_bad = ~((h_new == h_old) | (np.isnan(h_new) & np.isnan(h_old)))
    h_clamp = h_bad & (h_old < 0) & (h_new == 0)
    r_new = np.column_stack([same[b] for b in BANDS])
    h_nodata = h_bad & np.isnan(r_new) & np.isnan(h_new)  # raw 0 (no data): pilot harmonized it to a number
    res = dict(rows_new=len(new), rows_pilot=len(old), merge=m._merge.value_counts().to_dict(),
               classes=pd.Series(cls).value_counts().to_dict(), fallback_rows_new=int(new.fallback_from_item_id.notna().sum()),
               harmonized_diff_cells=int(h_bad.sum()), harmonized_diff_cells_clamp_fix=int(h_clamp.sum()),
               harmonized_diff_cells_nodata_fix=int(h_nodata.sum()),
               harmonized_nodata_fix_pilot_values=sorted(set(h_old[h_nodata].tolist())),
               unexplained_examples=both.loc[cls == "unexplained", KEY + ["item_id", "item_id_o"]].head(20).to_dict("records"))
    res["pass"] = (res["merge"].get("left_only", 0) == 0 and res["merge"].get("right_only", 0) == 0
                   and res["classes"].get("unexplained", 0) == 0 and int((h_bad & ~h_clamp & ~h_nodata).sum()) == 0)
    json.dump(res, open(out, "w"), indent=1, default=str)
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()

"""B029 T129d: recompute pixel centres for the 116 location-collision pixels from the tree coordinate.

The new centre is the centre of the 10 m pixel containing the public tree_metadata.csv tree coordinate on the
standard-UTM-zone 10 m grid (the grid every other header centre sits on: x, y mod 10 = 5).
Writes inputs/pixels_b029_ee.csv (= pixels_t129.csv with those centres replaced) and inputs/pixels_t129d_fixed.csv.

usage: build_pixels_t129d.py INPUTS_DIR TREE_FLAGS_CSV
"""
import hashlib
import json
import sys

import numpy as np
import pandas as pd
from rasterio.warp import transform


def utm_epsg(lon):
    return 32600 + int((lon + 180) // 6) + 1  # all pixels are north of the equator


def to_utm(lon, lat, epsg):
    x, y = transform("EPSG:4326", f"EPSG:{epsg}", [lon], [lat])
    return x[0], y[0]


def to_ll(x, y, epsg):
    lon, lat = transform(f"EPSG:{epsg}", "EPSG:4326", [x], [y])
    return lon[0], lat[0]


def main():
    inp, flags_csv = sys.argv[1:3]
    px = pd.read_csv(f"{inp}/pixels_t129.csv")
    flags = pd.read_csv(flags_csv)
    bad = flags[flags.F1_tree_outside_pixel == True]  # noqa: E712
    dis = pd.read_csv(f"{inp}/pixels_t129_header_vs_metadata_disagreements.csv")
    assert set(bad.pixel_id) == set(dis.pixel_id), "F1 set differs from the header-vs-metadata list"
    trees = pd.read_csv(f"{inp}/tree_metadata.csv")
    man = pd.read_csv(f"{inp}/publication_manifest_23156.csv")
    t = man[man.pixel_id.isin(bad.pixel_id)].merge(trees[["tree_id", "tree_lon", "tree_lat"]], on="tree_id")
    assert len(t) == len(bad) == t.pixel_id.nunique()

    rows = []
    for r in t.itertuples():
        epsg = utm_epsg(r.tree_lon)
        x, y = to_utm(r.tree_lon, r.tree_lat, epsg)
        cx, cy = np.floor(x / 10) * 10 + 5, np.floor(y / 10) * 10 + 5
        lon, lat = to_ll(cx, cy, epsg)
        old = px.loc[px.pixel_id == r.pixel_id].iloc[0]
        ox, oy = to_utm(old.lon, old.lat, epsg)
        rows.append(dict(pixel_id=r.pixel_id, tree_id=r.tree_id, tree_lon=r.tree_lon, tree_lat=r.tree_lat, utm_epsg=epsg,
                         utm_x=cx, utm_y=cy, lon=lon, lat=lat, old_lon=old.lon, old_lat=old.lat,
                         tree_to_new_centre_m=float(np.hypot(x - cx, y - cy)),
                         old_to_new_centre_m=float(np.hypot(ox - cx, oy - cy))))
    fx = pd.DataFrame(rows).sort_values("pixel_id")
    assert (fx.tree_to_new_centre_m <= 5 * 2 ** 0.5 + 1e-6).all()
    fx.to_csv(f"{inp}/pixels_t129d_fixed.csv", index=False)

    out = px.set_index("pixel_id")
    out.loc[fx.pixel_id, "lon"] = fx.lon.values
    out.loc[fx.pixel_id, "lat"] = fx.lat.values
    out.loc[fx.pixel_id, "centre_source"] = "tree_coordinate_t129d"
    out.reset_index().to_csv(f"{inp}/pixels_b029_ee.csv", index=False)

    sha = {f: hashlib.sha256(open(f"{inp}/{f}", "rb").read()).hexdigest()
           for f in ["pixels_t129d_fixed.csv", "pixels_b029_ee.csv"]}
    summ = dict(n_fixed=len(fx), n_pixels=len(out), tree_to_new_centre_m_max=fx.tree_to_new_centre_m.max(),
                old_to_new_centre_m=fx.old_to_new_centre_m.describe().round(1).to_dict(),
                centre_source=out.centre_source.value_counts().to_dict(), sha256=sha)
    json.dump(summ, open(f"{inp}/pixels_t129d_summary.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()

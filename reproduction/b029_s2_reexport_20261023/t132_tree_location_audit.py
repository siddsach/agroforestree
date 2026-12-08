"""B029 T132: automatic tree-location flags for the public release, plus a stratified sample for a manual check.

Inputs are public Source Cooperative files only: publication manifest (one tree per pixel), tree_metadata.csv
(detections: tree/camera coordinates, crown bbox/diameter, confidence, heading, distance) and the T129 pixel centres
(public S2 CSV headers). Flags per manifest tree:
  F1_tree_outside_pixel     tree centre outside its assigned 10 m S2 pixel (box of +-5 m around the pixel centre,
                            local metres); crown_frac_in_pixel = share of the crown disc inside that box
  F2_nearer_crown_in_fov    another public detection (any location) nearer the camera inside the 90-degree GSV view
  F2b_occluder              ... and inside the historical adaptive heading threshold (util/multi_level_dataset/
                            tree_utils_optimized.check_tree_visibility), i.e. an occluder the per-location filter missed
  F2b_occluder_same_location  ... with the occluder from the same location (the historical filter should exclude these)
  F3_other_crown_at_centre  another detection whose angular extent covers the image centre (the GSV heading);
                            F3_nearer_crown_at_centre: such a crown nearer the camera than the target (strong flag)
  F4_low_confidence         detector confidence < 0.65 (the pipeline keeps >= 0.60)
  heading/distance checks   stored heading/distance vs values recomputed from camera and tree coordinates
Detection source: every public detection is `optimized_single_with_occlusion` on SkySat (all_metadata.json); no
Brandt-map trees are identifiable. Manifest trees without public detection metadata are reported separately.

usage: t132_tree_location_audit.py INPUTS_DIR OUT_DIR
"""
import json
import os
import sys

import numpy as np
import pandas as pd

R = 6371008.8
FOV = 90.0
LOW_CONF = 0.65
HALF_PIXEL_M = 5.0


def enu(lat0, lon0, lat, lon):
    """Local east/north metres of (lat, lon) relative to (lat0, lon0) (equirectangular; fine at < 1 km)."""
    x = np.radians(lon - lon0) * R * np.cos(np.radians(lat0))
    y = np.radians(lat - lat0) * R
    return x, y


def bearing(lat1, lon1, lat2, lon2):
    p1, p2, dl = np.radians(lat1), np.radians(lat2), np.radians(lon2 - lon1)
    y = np.sin(dl) * np.cos(p2)
    x = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl)
    return np.degrees(np.arctan2(y, x)) % 360


def angdiff(a, b):
    return np.abs((a - b + 180) % 360 - 180)


def crown_fraction(dx, dy, radius, n=21):
    """Share of a crown disc (centre dx, dy, radius m) inside the +-5 m pixel box, by grid sampling."""
    g = np.linspace(-1, 1, n)
    gx, gy = np.meshgrid(g, g)
    disc = gx ** 2 + gy ** 2 <= 1
    px, py = gx[disc], gy[disc]
    out = np.empty(len(dx))
    for i, (x, y, r) in enumerate(zip(dx, dy, radius)):
        sx, sy = x + px * r, y + py * r
        out[i] = np.mean((np.abs(sx) <= HALF_PIXEL_M) & (np.abs(sy) <= HALF_PIXEL_M))
    return out


def main():
    inp, out = sys.argv[1:3]
    os.makedirs(out, exist_ok=True)
    man = pd.read_csv(f"{inp}/publication_manifest_23156.csv")
    det = pd.read_csv(f"{inp}/tree_metadata.csv")
    px = pd.read_csv(f"{inp}/pixels_t129.csv")
    bb = det.tree_bbox.str.split(",", expand=True).astype(float)
    det["crown_w_deg"] = (bb[2] - bb[0]).abs()

    t = man.merge(det, on="tree_id", how="left", suffixes=("", "_det")).merge(
        px[["pixel_id", "lon", "lat"]].rename(columns={"lon": "px_lon", "lat": "px_lat"}), on="pixel_id", how="left")
    t["has_detection_metadata"] = t.tree_lat.notna()
    t["has_pixel_centre"] = t.px_lon.notna()
    a = t[t.has_detection_metadata & t.has_pixel_centre].copy()

    # F1: tree vs assigned pixel
    dx, dy = enu(a.px_lat.values, a.px_lon.values, a.tree_lat.values, a.tree_lon.values)
    a["tree_dx_m"], a["tree_dy_m"] = dx, dy
    a["tree_to_pixel_centre_m"] = np.hypot(dx, dy)
    a["F1_tree_outside_pixel"] = (np.abs(dx) > HALF_PIXEL_M) | (np.abs(dy) > HALF_PIXEL_M)
    a["crown_frac_in_pixel"] = crown_fraction(dx, dy, a.tree_crown_diameter.clip(lower=0.5).values / 2)

    # heading/distance consistency
    a["heading_recomputed"] = bearing(a.gsv_lat.values, a.gsv_lon.values, a.tree_lat.values, a.tree_lon.values)
    a["heading_err_deg"] = angdiff(a.heading.values, a.heading_recomputed.values)
    cx, cy = enu(a.gsv_lat.values, a.gsv_lon.values, a.tree_lat.values, a.tree_lon.values)
    a["distance_recomputed"] = np.hypot(cx, cy)
    a["distance_err_m"] = np.abs(a.distance - a.distance_recomputed)

    # F2/F3: competing public detections around each camera (any location), within 60 m
    D = det[det.tree_lat.notna()].reset_index(drop=True)
    cell = 0.001  # ~110 m buckets
    D["k"] = list(zip((D.tree_lat // cell).astype(int), (D.tree_lon // cell).astype(int)))
    buckets = D.groupby("k").indices
    f2, f2b, f3, nfov, f2b_same, f3_near = [], [], [], [], [], []
    for r in a.itertuples():
        ki, kj = int(r.gsv_lat // cell), int(r.gsv_lon // cell)
        idx = np.concatenate([buckets.get((ki + di, kj + dj), np.array([], int)) for di in (-1, 0, 1) for dj in (-1, 0, 1)])
        c = D.iloc[idx]
        c = c[c.tree_id != r.tree_id]
        if len(c) == 0:
            f2.append(False); f2b.append(False); f3.append(False); nfov.append(0); f2b_same.append(False); f3_near.append(False)
            continue
        ox, oy = enu(r.gsv_lat, r.gsv_lon, c.tree_lat.values, c.tree_lon.values)
        od = np.hypot(ox, oy)
        oh = bearing(r.gsv_lat, r.gsv_lon, c.tree_lat.values, c.tree_lon.values)
        hd = angdiff(oh, r.heading)
        near = (od < r.distance_recomputed) & (od < 60) & (od > 0.5)
        in_fov = hd <= FOV / 2
        # historical adaptive threshold for this tree: 1.5 x max(3 deg, atan(crown width / distance))
        w_m = r.crown_w_deg * 111320 * np.cos(np.radians(r.tree_lat))
        thr = 1.5 * max(3.0, np.degrees(np.arctan2(w_m, r.distance_recomputed)))
        # other crown covers the image centre: its angular half-width at its distance spans the heading
        o_half = np.degrees(np.arctan2(c.tree_crown_diameter.values / 2, np.maximum(od, 0.5)))
        covers = (hd <= o_half) & (od < 60) & (od > 0.5)
        occ = near & (hd < thr)
        f2.append(bool((near & in_fov).any())); f2b.append(bool(occ.any()))
        f2b_same.append(bool((occ & (c.location_id.values == r.location_id)).any()))
        f3.append(bool(covers.any())); f3_near.append(bool((covers & (od < r.distance_recomputed)).any()))
        nfov.append(int((near & in_fov).sum()))
    a["F2_nearer_crown_in_fov"], a["n_nearer_crowns_in_fov"] = f2, nfov
    a["F2b_occluder"], a["F3_other_crown_at_centre"] = f2b, f3
    a["F2b_occluder_same_location"], a["F3_nearer_crown_at_centre"] = f2b_same, f3_near
    a["F4_low_confidence"] = a.tree_confidence < LOW_CONF
    flags = ["F1_tree_outside_pixel", "F2_nearer_crown_in_fov", "F2b_occluder", "F3_other_crown_at_centre", "F4_low_confidence"]
    flags += ["F2b_occluder_same_location", "F3_nearer_crown_at_centre"]
    strong = ["F1_tree_outside_pixel", "F2b_occluder", "F3_nearer_crown_at_centre", "F4_low_confidence"]
    a["any_strong_flag"] = a[strong].any(axis=1)

    cols = ["tree_id", "pixel_id", "species_name", "label_source", "state", "source", "location_id", "tree_lat", "tree_lon",
            "px_lat", "px_lon", "gsv_lat", "gsv_lon", "gsv_pano_id", "gsv_date", "heading", "distance", "tree_confidence",
            "tree_crown_diameter", "tree_dx_m", "tree_dy_m", "tree_to_pixel_centre_m", "crown_frac_in_pixel",
            "heading_err_deg", "distance_err_m", "n_nearer_crowns_in_fov"] + flags + ["any_strong_flag"]
    a[cols].to_csv(f"{out}/tree_flags.csv.gz", index=False, compression="gzip")

    def counts(g):
        d = {f: int(g[f].sum()) for f in flags + ["any_strong_flag"]}
        d["n"] = int(len(g))
        return d

    summary = dict(
        manifest_trees=int(len(t)),
        detection_source="all public detections: optimized_single_with_occlusion (SkySat detector); 0 Brandt-map trees identifiable",
        no_public_detection_metadata=t[~t.has_detection_metadata].label_source.value_counts().to_dict(),
        no_pixel_centre=int((~t.has_pixel_centre).sum()),
        audited=int(len(a)),
        flags_all=counts(a),
        flags_by_state={k: counts(g) for k, g in a.groupby("state", dropna=False)},
        flags_by_label_source={k: counts(g) for k, g in a.groupby("label_source")},
        tree_to_pixel_centre_m=a.tree_to_pixel_centre_m.describe(percentiles=[.5, .9, .99, .999]).round(3).to_dict(),
        tree_to_pixel_over_100m=int((a.tree_to_pixel_centre_m > 100).sum()),
        crown_frac_in_pixel_lt_0_5=int((a.crown_frac_in_pixel < 0.5).sum()),
        heading_err_deg=a.heading_err_deg.describe(percentiles=[.5, .99]).round(3).to_dict(),
        heading_err_over_5deg=int((a.heading_err_deg > 5).sum()),
        distance_err_m=a.distance_err_m.describe(percentiles=[.5, .99]).round(3).to_dict(),
        distance_err_over_2m=int((a.distance_err_m > 2).sum()),
        thresholds=dict(half_pixel_m=HALF_PIXEL_M, fov_deg=FOV, low_conf=LOW_CONF, neighbour_radius_m=60))

    # stratified manual-check sample (labelled trees only): per state, up to 25 per strong flag + 50 unflagged
    rng = np.random.RandomState(0)
    parts = []
    for st, g in a.groupby("state", dropna=False):
        for f in strong:
            s = g[g[f]]
            parts.append(s.sample(min(25, len(s)), random_state=rng).assign(stratum=f"{st}:{f}"))
        u = g[~g[flags].any(axis=1)]
        parts.append(u.sample(min(50, len(u)), random_state=rng).assign(stratum=f"{st}:unflagged"))
    smp = pd.concat(parts).drop_duplicates("tree_id")
    smp["gsv_url"] = ("https://www.google.com/maps/@?api=1&map_action=pano&pano=" + smp.gsv_pano_id.astype(str)
                      + "&heading=" + smp.heading.round(1).astype(str) + "&pitch=0&fov=90")
    smp["sat_url"] = ("https://www.google.com/maps/@?api=1&map_action=map&basemap=satellite&zoom=21&center="
                      + smp.tree_lat.round(7).astype(str) + "," + smp.tree_lon.round(7).astype(str))
    smp["manual_tree_correct"] = ""
    smp["manual_notes"] = ""
    smp[["stratum"] + cols + ["gsv_url", "sat_url", "manual_tree_correct", "manual_notes"]].to_csv(
        f"{out}/manual_check_sample.csv", index=False)
    summary["manual_sample"] = smp.stratum.value_counts().sort_index().to_dict()
    json.dump(summary, open(f"{out}/summary.json", "w"), indent=1, default=str)
    print(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()

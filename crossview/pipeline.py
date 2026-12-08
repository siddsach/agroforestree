"""From overhead tree detections to street-level views of each tree.

Release pipeline, per sampled road point:
  1. Find the nearest panorama within 50 m; its returned location is the camera position.
  2. Detect crowns in the overhead (SkySat) image within ~30 m of the camera (3 x 3 Sentinel-2 pixels); keep
     detections with confidence >= 0.6; each tree's position is its crown-box centre.
  3. Drop trees hidden behind a nearer crown (`geometry.visible`).
  4. For each remaining tree, point the camera at it: heading = bearing(camera -> tree), pitch 3, fov 90, 600 x 400.
Steps 1 and 4 are implemented here for any image source; step 2 needs a crown detector (see `detection/`).
"""
import csv

from .geometry import bbox_centre, bearing_deg, haversine_m, visible
from .sources import RELEASE_FOV, RELEASE_PITCH, RELEASE_SIZE, Panorama


def plan_views(camera, trees, occlusion=True):
    """Heading and distance from the camera to each tree, plus the visibility flag.

    camera: Panorama (or any object with lat, lon). trees: dicts with `bbox` (WGS84 "x1,y1,x2,y2") and optionally
    `lat`/`lon` (defaults to the box centre) and `id`.
    """
    trees = [dict(t) for t in trees]
    for t in trees:
        if "lat" not in t or "lon" not in t:
            t["lat"], t["lon"] = bbox_centre(t["bbox"])
    vis = visible(camera.lat, camera.lon, trees) if occlusion else [True] * len(trees)
    out = []
    for t, v in zip(trees, vis):
        out.append({**t, "heading": bearing_deg(camera.lat, camera.lon, t["lat"], t["lon"]),
                    "distance_m": haversine_m(camera.lat, camera.lon, t["lat"], t["lon"]), "visible": v})
    return out


def capture(source, camera, planned, pitch=RELEASE_PITCH, fov=RELEASE_FOV, size=RELEASE_SIZE):
    """Fetch one view per visible planned tree. Returns [(tree, PIL.Image)]."""
    return [(t, source.view(camera, t["heading"], pitch, fov, size)) for t in planned if t["visible"]]


def views_from_release(tree_metadata_csv, ids=None):
    """Read the released `tree_metadata.csv` (Source Cooperative species release) into camera/tree records.

    Each row links one tree (crown-box centre `tree_lat`/`tree_lon`, `tree_bbox`) to one Street View panorama
    (`gsv_pano_id`, camera `gsv_lat`/`gsv_lon`) with the stored `heading` and `distance`.
    """
    out = []
    with open(tree_metadata_csv) as f:
        for r in csv.DictReader(f):
            if ids and r["tree_id"] not in ids:
                continue
            if not r.get("gsv_pano_id") or not r.get("gsv_lat") or not r.get("tree_lat"):
                continue
            cam = Panorama(r["gsv_pano_id"], float(r["gsv_lat"]), float(r["gsv_lon"]), r.get("gsv_date", ""))
            out.append(dict(tree_id=r["tree_id"], camera=cam, lat=float(r["tree_lat"]), lon=float(r["tree_lon"]),
                            bbox=r["tree_bbox"], species=r.get("species_label", ""),
                            stored_heading=float(r["heading"]) if r.get("heading") else None,
                            stored_distance=float(r["distance"]) if r.get("distance") else None))
    return out

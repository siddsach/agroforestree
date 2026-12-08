"""Geometry used to link an overhead tree detection to a street-level camera.

These functions reproduce the rules of the collection pipeline that built the released tree-species dataset
(`multi_level_dataset_scripts/main_script_stratified.py` and `util/multi_level_dataset/tree_utils_optimized.py` in the
original SpeciesMapping repository, runs of Nov-Dec 2025). Recomputing `heading` and `distance` from the released
`tree_metadata.csv` with these functions matches the stored values (see `tests/test_crossview.py`).
"""
import math

EARTH_RADIUS_M = 6371000.0
METRES_PER_DEGREE_LAT = 111320.0


def haversine_m(lat1, lon1, lat2, lon2):
    """Great-circle distance in metres."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.asin(math.sqrt(a))


def bearing_deg(from_lat, from_lon, to_lat, to_lon):
    """Initial great-circle bearing from the camera to the tree, degrees clockwise from north in [0, 360).

    This is the Street View `heading` that points the camera at the tree.
    """
    lat1, lat2 = math.radians(from_lat), math.radians(to_lat)
    dlon = math.radians(to_lon - from_lon)
    y = math.sin(dlon) * math.cos(lat2)
    x = math.cos(lat1) * math.sin(lat2) - math.sin(lat1) * math.cos(lat2) * math.cos(dlon)
    return (math.degrees(math.atan2(y, x)) + 360) % 360


def angle_diff_deg(a, b):
    """Smallest absolute difference between two headings, in degrees [0, 180]."""
    return abs((a - b + 180) % 360 - 180)


def bbox_centre(bbox):
    """Tree position from a WGS84 crown box.

    The release stores `tree_bbox` as "x1,y1,x2,y2" (lon, lat, lon, lat corners) and uses the box centre as the tree
    location: tree_lat = (y1 + y2) / 2, tree_lon = (x1 + x2) / 2.
    """
    if isinstance(bbox, str):
        bbox = [float(v) for v in bbox.split(",")]
    x1, y1, x2, y2 = bbox
    return (y1 + y2) / 2, (x1 + x2) / 2


def crown_width_m(bbox, lat):
    """Crown box width in metres (east-west extent), as used by the occlusion rule."""
    if isinstance(bbox, str):
        bbox = [float(v) for v in bbox.split(",")]
    x1, _, x2, _ = bbox
    return abs(x2 - x1) * METRES_PER_DEGREE_LAT * math.cos(math.radians(lat))


def pixel_to_lonlat(row, col, transform, crs):
    """Overhead-image pixel (row, col) to WGS84 (lon, lat) with the raster's affine transform and CRS.

    The pipeline applies this to the centre of each detected crown box: row = (y1 + y2) / 2, col = (x1 + x2) / 2.
    Needs `pyproj`; `transform` is a rasterio/affine Affine.
    """
    from pyproj import Transformer
    x, y = transform * (col, row)
    lon, lat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(x, y)
    return lon, lat


def visible(camera_lat, camera_lon, trees):
    """Occlusion rule of the release pipeline.

    `trees` is a list of dicts with `lat`, `lon` and `bbox` (WGS84 "x1,y1,x2,y2"). A tree is occluded when another
    tree is nearer to the camera and lies within a heading threshold of it. The threshold is 1.5 x the tree's angular
    width (at least 3 degrees); beyond 50 m it is reduced to 0.8 x, with a floor of 5 degrees. In the release only
    detections from the same 30 m detection window (confidence >= 0.6) were considered as occluders.

    Returns a list of booleans, one per tree.
    """
    geo = []
    for t in trees:
        d = haversine_m(camera_lat, camera_lon, t["lat"], t["lon"])
        h = bearing_deg(camera_lat, camera_lon, t["lat"], t["lon"])
        geo.append((d, h))
    out = []
    for i, t in enumerate(trees):
        d, h = geo[i]
        width = crown_width_m(t["bbox"], t["lat"])
        angular = max(3.0, math.degrees(math.atan2(width, max(d, 1e-6))))
        threshold = angular * 1.5
        if d > 50:
            threshold = max(5.0, threshold * 0.8)
        hidden = any(j != i and geo[j][0] < d and angle_diff_deg(geo[j][1], h) < threshold for j in range(len(trees)))
        out.append(not hidden)
    return out


def detection_window(lat, lon, half_size_m=15.0):
    """Approximate square window (lon_min, lat_min, lon_max, lat_max) around the camera.

    The release detected trees in the 3 x 3 block of Sentinel-2 10 m pixels around the panorama (about 30 m x 30 m),
    with pixel sizes approximated in degrees as 10 / (111320 * cos(lat)); this helper reproduces that extent.
    """
    dlat = half_size_m / METRES_PER_DEGREE_LAT
    dlon = half_size_m / (METRES_PER_DEGREE_LAT * math.cos(math.radians(lat)))
    return lon - dlon, lat - dlat, lon + dlon, lat + dlat

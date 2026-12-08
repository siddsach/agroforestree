"""Street-level image sources: Google Street View and local geolocated 360-degree (equirectangular) panoramas.

Both expose the same two calls:
  nearest(lat, lon, radius_m)  -> Panorama (id, lat, lon, date) of the camera nearest a point, or None
  view(pano, heading, pitch, fov, size) -> PIL.Image looking from the camera along `heading` (degrees from north)
"""
import csv
import json
import math
import os
import urllib.parse
import urllib.request
from dataclasses import dataclass
from io import BytesIO

import numpy as np

from .geometry import haversine_m

# Capture settings of the release pipeline (image fetched with heading = bearing to the tree).
RELEASE_PITCH, RELEASE_FOV, RELEASE_SIZE = 3, 90, (600, 400)


@dataclass
class Panorama:
    id: str
    lat: float
    lon: float
    date: str = ""
    path: str = ""          # local file (equirectangular sources only)
    yaw: float = 0.0        # heading of the panorama's centre column, degrees from north (equirectangular only)


class GoogleStreetView:
    """Google Street View Static API. Needs an API key with the Street View Static API enabled.

    The key is read from GOOGLE_MAPS_API_KEY unless passed explicitly; it is never stored or logged. Imagery is
    subject to the Google Maps Platform terms (no redistribution; panorama ids may be stored).
    """
    META = "https://maps.googleapis.com/maps/api/streetview/metadata"
    IMAGE = "https://maps.googleapis.com/maps/api/streetview"

    def __init__(self, api_key=None, timeout=30):
        self.key = api_key or os.environ.get("GOOGLE_MAPS_API_KEY")
        if not self.key:
            raise RuntimeError("set GOOGLE_MAPS_API_KEY (Street View Static API) to use Google Street View")
        self.timeout = timeout

    def _get(self, url, params):
        q = urllib.parse.urlencode({**params, "key": self.key})
        with urllib.request.urlopen(f"{url}?{q}", timeout=self.timeout) as r:
            return r.read()

    def nearest(self, lat, lon, radius_m=50):
        """Panorama nearest (lat, lon) within radius_m. The camera position is the one Google returns, not the query
        point (the release used the returned location for headings and distances)."""
        d = json.loads(self._get(self.META, {"location": f"{lat},{lon}", "radius": radius_m}))
        if d.get("status") != "OK":
            return None
        loc = d["location"]
        return Panorama(d["pano_id"], loc["lat"], loc["lng"], d.get("date", ""))

    def view(self, pano, heading, pitch=RELEASE_PITCH, fov=RELEASE_FOV, size=RELEASE_SIZE):
        """Perspective view of a specific panorama (requested by pano id)."""
        from PIL import Image
        pid = pano.id if isinstance(pano, Panorama) else pano
        raw = self._get(self.IMAGE, {"pano": pid, "heading": f"{heading:.4f}", "pitch": pitch, "fov": fov,
                                     "size": f"{size[0]}x{size[1]}"})
        return Image.open(BytesIO(raw)).convert("RGB")


class Equirectangular360:
    """Local geolocated 360-degree panoramas stored as equirectangular images.

    `index` is a CSV with columns: id, path, lat, lon, yaw[, date]. `yaw` is the compass heading (degrees from north)
    that the centre column of the image faces; for most 360 cameras this is the vehicle/camera heading recorded with
    the GPS fix. Paths may be relative to the CSV.
    """

    def __init__(self, index):
        base = os.path.dirname(os.path.abspath(index))
        self.panos = []
        with open(index) as f:
            for r in csv.DictReader(f):
                p = r["path"] if os.path.isabs(r["path"]) else os.path.join(base, r["path"])
                self.panos.append(Panorama(r["id"], float(r["lat"]), float(r["lon"]), r.get("date", ""), p,
                                           float(r.get("yaw") or 0.0)))

    def nearest(self, lat, lon, radius_m=50):
        best = min(self.panos, key=lambda p: haversine_m(lat, lon, p.lat, p.lon), default=None)
        if best is None or haversine_m(lat, lon, best.lat, best.lon) > radius_m:
            return None
        return best

    def view(self, pano, heading, pitch=RELEASE_PITCH, fov=RELEASE_FOV, size=RELEASE_SIZE):
        from PIL import Image
        img = np.asarray(Image.open(pano.path).convert("RGB"))
        return Image.fromarray(equirect_to_perspective(img, heading - pano.yaw, pitch, fov, size))


def equirect_to_perspective(img, yaw_deg, pitch_deg, fov_deg, size):
    """Pinhole view from an equirectangular image (H x W x 3, centre column = yaw 0, top row = +90 deg elevation).

    yaw_deg: view direction relative to the image centre column, clockwise; pitch_deg: up positive; fov_deg:
    horizontal field of view; size: (width, height). Bilinear sampling, longitude wraps around.
    """
    w, h = size
    H, W = img.shape[:2]
    f = (w / 2) / math.tan(math.radians(fov_deg) / 2)
    u, v = np.meshgrid(np.arange(w) - (w - 1) / 2, np.arange(h) - (h - 1) / 2)
    # camera frame: x right, y down, z forward
    d = np.stack([u, v, np.full_like(u, f)], -1)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    p, y = math.radians(pitch_deg), math.radians(yaw_deg)
    rx = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])   # pitch up
    ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])  # yaw right
    d = d @ (ry @ rx).T
    lon = np.arctan2(d[..., 0], d[..., 2])                  # 0 at the centre column, positive to the right
    lat = -np.arcsin(np.clip(d[..., 1], -1, 1))             # positive up
    x = (lon / (2 * math.pi) + 0.5) * W - 0.5
    yy = (0.5 - lat / math.pi) * H - 0.5
    x0 = np.floor(x).astype(int); y0 = np.clip(np.floor(yy).astype(int), 0, H - 1)
    y1 = np.clip(y0 + 1, 0, H - 1); fx = (x - x0)[..., None]; fy = np.clip(yy - y0, 0, 1)[..., None]
    x0w, x1w = x0 % W, (x0 + 1) % W
    top = img[y0, x0w] * (1 - fx) + img[y0, x1w] * fx
    bot = img[y1, x0w] * (1 - fx) + img[y1, x1w] * fx
    return (top * (1 - fy) + bot * fy).round().clip(0, 255).astype(np.uint8)

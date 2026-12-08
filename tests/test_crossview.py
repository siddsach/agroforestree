"""Tests for crossview/. Run: python -m unittest tests.test_crossview

Set TREE_METADATA=/path/to/tree_metadata.csv (Source Cooperative species release) to also check that heading and
distance recomputed from the released coordinates match the stored values for every tree.
"""
import math
import os
import unittest

import numpy as np

from crossview import bbox_centre, bearing_deg, equirect_to_perspective, haversine_m, plan_views, visible
from crossview.pipeline import views_from_release
from crossview.sources import Panorama


class Geometry(unittest.TestCase):
    def test_bearing_cardinal(self):
        self.assertAlmostEqual(bearing_deg(15, 75, 15.001, 75), 0, places=6)
        self.assertAlmostEqual(bearing_deg(15, 75, 15, 75.001), 90, places=3)
        self.assertAlmostEqual(bearing_deg(15, 75, 14.999, 75), 180, places=6)
        self.assertAlmostEqual(bearing_deg(15, 75, 15, 74.999), 270, places=3)

    def test_distance(self):
        self.assertAlmostEqual(haversine_m(0, 0, 0.001, 0), 111.19, places=1)

    def test_bbox_centre(self):
        lat, lon = bbox_centre("75.0,15.2,75.2,15.0")
        self.assertAlmostEqual(lat, 15.1)
        self.assertAlmostEqual(lon, 75.1)

    def test_occlusion(self):
        cam = (15.0, 75.0)
        near = dict(lat=15.0001, lon=75.0, bbox="74.99997,15.00012,75.00003,15.00008")
        far = dict(lat=15.0002, lon=75.0, bbox="74.99997,15.00022,75.00003,15.00018")
        side = dict(lat=15.0, lon=75.0002, bbox="75.00017,15.00002,75.00023,14.99998")
        self.assertEqual(visible(*cam, [near, far, side]), [True, False, True])

    def test_plan(self):
        p = plan_views(Panorama("x", 15.0, 75.0), [dict(bbox="75.0001,15.0001,75.0001,15.0001")])
        self.assertAlmostEqual(p[0]["heading"], 44.0, delta=1.0)


class Equirect(unittest.TestCase):
    def test_yaw_and_pitch(self):
        H, W = 180, 360  # 1 px per degree; column c faces yaw (c + 0.5 - 180) deg, row r elevation (90 - r - 0.5)
        img = np.zeros((H, W, 3), np.uint8)
        img[:, :, 0] = (np.arange(W) % 256)[None, :]
        img[:, :, 1] = np.arange(H)[:, None]
        for yaw in (0, 45, 90, -120):
            v = equirect_to_perspective(img, yaw, 0, 10, (5, 5))
            col = (yaw + 180 - 0.5) % 360
            self.assertLessEqual(abs(int(v[2, 2, 0]) - col % 256), 1)
        v = equirect_to_perspective(img, 0, 30, 10, (5, 5))  # looking 30 deg up -> row 59.5
        self.assertLessEqual(abs(int(v[2, 2, 1]) - 59.5), 1)


@unittest.skipUnless(os.environ.get("TREE_METADATA"), "set TREE_METADATA to check the released metadata")
class Release(unittest.TestCase):
    def test_stored_heading_and_distance(self):
        rows = [r for r in views_from_release(os.environ["TREE_METADATA"]) if r["stored_heading"] is not None]
        self.assertGreater(len(rows), 1000)
        worst_h = worst_d = 0.0
        for r in rows:
            c = r["camera"]
            h = bearing_deg(c.lat, c.lon, r["lat"], r["lon"])
            worst_h = max(worst_h, abs((h - r["stored_heading"] + 180) % 360 - 180))
            worst_d = max(worst_d, abs(haversine_m(c.lat, c.lon, r["lat"], r["lon"]) - r["stored_distance"]))
        print(f"\n{len(rows)} trees: max |heading diff| {worst_h:.2e} deg, max |distance diff| {worst_d:.2e} m")
        self.assertLess(worst_h, 1e-6)
        self.assertLess(worst_d, 1e-3)


if __name__ == "__main__":
    unittest.main()

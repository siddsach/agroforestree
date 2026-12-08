# Cross-view geolocalisation: overhead tree detections to street-level views

Each tree in the species dataset is located from above (a crown detected in SkySat imagery) and photographed from the
street (a Google Street View panorama). This module implements how the two are linked, with the exact rules of the
collection pipeline that built the released dataset, and works with Google Street View or with your own geolocated
360-degree panoramas.

## Algorithm (as used for the release)

For each sampled road point (OpenStreetMap highway nodes inside the SkySat footprint, on cropland/grassland):

1. **Camera.** Query Street View metadata for the nearest panorama within 50 m. The camera position is the location
   Google returns for that panorama (not the query point); its id and capture month are stored.
2. **Trees.** Detect crowns in the SkySat image (Mask R-CNN, score >= 0.6) in the ~30 m x 30 m window formed by the
   3 x 3 Sentinel-2 10 m pixels around the camera. A tree's position is its crown-box centre, converted from pixel to
   WGS84 with the raster's affine transform and CRS (`pixel_to_lonlat`). At most 8 trees per Sentinel-2 pixel.
3. **Occlusion.** Drop a tree if another detected crown is nearer the camera within a heading threshold of
   1.5 x the tree's angular width (minimum 3 degrees; 0.8 x, minimum 5 degrees, beyond 50 m) (`visible`).
4. **View.** Point the camera at each remaining tree: heading = initial great-circle bearing from camera to crown
   centre (`bearing_deg`), pitch 3, field of view 90, 600 x 400 pixels. A CLIP-based classifier rejected non-street
   images; a Sentinel-2 pixel was dropped if any of its images failed.

The released `tree_metadata.csv` stores, per tree, the panorama id and camera position, the crown box and centre, and
the heading and distance. `tests/test_crossview.py` recomputes heading and distance for all 28,853 trees from the
stored coordinates with this module: maximum differences 3e-7 degrees and 2e-9 m.

## Usage

```python
from crossview import GoogleStreetView, Equirectangular360, plan_views
src = GoogleStreetView()                     # key from GOOGLE_MAPS_API_KEY
# src = Equirectangular360("panos.csv")      # own 360 imagery: CSV id,path,lat,lon,yaw[,date]
cam = src.nearest(lat, lon, radius_m=50)
planned = plan_views(cam, [{"id": "t1", "bbox": "x1,y1,x2,y2"}])   # WGS84 crown boxes
img = src.view(cam, planned[0]["heading"])   # pitch 3, fov 90, 600 x 400 by default
```

`yaw` for a 360 image is the compass heading its centre column faces (usually the camera or vehicle heading recorded
with the GPS fix); the crop is a pinhole projection of the equirectangular image (`equirect_to_perspective`).

Example figures (map of camera, crowns, view rays and field of view, plus the street-level view of each tree):
`examples/crossview_demo.py`. Without any key: `examples/make_synthetic_360.py` writes a synthetic panorama whose
compass directions are colour-coded, so the demo's crops can be checked by eye.

## Known limitations of the release pipeline (disclosed)

- The original images were requested by location (nearest panorama), not by panorama id, so the stored panorama id is
  very likely but not guaranteed to be the one photographed. `GoogleStreetView.view` and the hydration code request by
  panorama id.
- The released hydration code (`reproduction/b028_public_reproduction_20261021/hydrate_gsv_strict.py`) uses pitch 0
  and 640 x 640, while the original captures used pitch 3 and 600 x 400; rehydrated images therefore differ slightly in
  framing from the annotated ones.
- Occlusion only considered crowns detected in the same 30 m window; an audit found about 2,000 trees with a nearer
  crown from a neighbouring window within the threshold.
- No minimum camera-to-tree distance or explicit field-of-view check; trees are within roughly 0-28 m of the camera.

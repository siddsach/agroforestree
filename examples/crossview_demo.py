"""Cross-view geolocalisation demo: from an overhead tree location to a street-level view of that tree.

For a few trees of the released dataset it draws a map of the camera (panorama), the tree crown boxes, the camera-to-
tree view rays and the 90-degree field of view, and, when an image source is available, the street-level view
captured with the release settings (heading = bearing to the tree, pitch 3, fov 90, 600 x 400).

  # map only (no key needed); tree_metadata.csv from the Source Cooperative species release
  python examples/crossview_demo.py --metadata tree_metadata.csv --n 4 --out demo_out
  # with Google Street View images (Street View Static API key)
  GOOGLE_MAPS_API_KEY=... python examples/crossview_demo.py --metadata tree_metadata.csv --source gsv --out demo_out
  # with your own geolocated 360 panoramas (CSV: id,path,lat,lon,yaw[,date]) and tree crown boxes (CSV: id,bbox)
  python examples/crossview_demo.py --equirect panos.csv --trees trees.csv --out demo_out
"""
import argparse
import csv
import math
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from crossview import Equirectangular360, GoogleStreetView, plan_views  # noqa: E402
from crossview.pipeline import views_from_release  # noqa: E402


def local_xy(lat0, lon0, lat, lon):
    """Metres east/north of (lat0, lon0)."""
    return (lon - lon0) * 111320 * math.cos(math.radians(lat0)), (lat - lat0) * 111320


def draw(camera, planned, images, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, Wedge
    n = len(images)
    fig = plt.figure(figsize=(max(7, 5 + 4 * n), 5.5))
    ax = fig.add_subplot(1, n + 1, 1)
    ax.plot(0, 0, "k^", ms=10, label="camera (panorama)")
    for t in planned:
        x1, y1, x2, y2 = [float(v) for v in t["bbox"].split(",")]
        ex1, ny1 = local_xy(camera.lat, camera.lon, y1, x1)
        ex2, ny2 = local_xy(camera.lat, camera.lon, y2, x2)
        colour = "tab:green" if t["visible"] else "tab:grey"
        ax.add_patch(Rectangle((min(ex1, ex2), min(ny1, ny2)), abs(ex2 - ex1), abs(ny2 - ny1), fill=False,
                               ec=colour, lw=2))
        tx, ty = local_xy(camera.lat, camera.lon, t["lat"], t["lon"])
        ax.plot([0, tx], [0, ty], "--", color=colour, lw=1)
        ax.annotate(t.get("label", t.get("id", "")), (tx, ty), fontsize=7, xytext=(3, 3), textcoords="offset points")
        if t["visible"]:
            r = max(5.0, t["distance_m"] * 1.2)
            ax.add_patch(Wedge((0, 0), r, 90 - t["heading"] - 45, 90 - t["heading"] + 45, alpha=0.08,
                               color="tab:blue"))
    lim = max([5.0] + [t["distance_m"] * 1.3 for t in planned])
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim), aspect="equal", xlabel="east (m)", ylabel="north (m)")
    ax.set_title("Overhead: camera, crowns, view rays\n(blue = 90 deg field of view)", fontsize=9)
    ax.legend(loc="lower left", fontsize=7)
    for i, (t, img) in enumerate(images):
        a = fig.add_subplot(1, n + 1, i + 2)
        a.imshow(img)
        a.set_axis_off()
        a.set_title(f"{t.get('label', t.get('id', ''))}\nheading {t['heading']:.1f} deg, {t['distance_m']:.1f} m",
                    fontsize=9)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metadata", help="released tree_metadata.csv")
    ap.add_argument("--tree-ids", nargs="*", help="tree_ids to show (default: random)")
    ap.add_argument("--n", type=int, default=3, help="number of example trees when --tree-ids is not given")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--source", choices=["none", "gsv"], default="none", help="image source for --metadata trees")
    ap.add_argument("--equirect", help="CSV index of local 360 panoramas (id,path,lat,lon,yaw[,date])")
    ap.add_argument("--trees", help="with --equirect: CSV of tree crown boxes (id,bbox as 'x1,y1,x2,y2' WGS84)")
    ap.add_argument("--radius", type=float, default=50, help="panorama search radius (m), release: 50")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    if a.equirect:  # own 360 imagery: group trees by nearest panorama, plan and capture
        src = Equirectangular360(a.equirect)
        with open(a.trees) as f:
            trees = [dict(id=r["id"], bbox=r["bbox"]) for r in csv.DictReader(f)]
        from crossview import bbox_centre
        groups = {}
        for t in trees:
            t["lat"], t["lon"] = bbox_centre(t["bbox"])
            cam = src.nearest(t["lat"], t["lon"], a.radius)
            if cam:
                groups.setdefault(cam.id, (cam, []))[1].append(t)
        for cam, ts in groups.values():
            planned = plan_views(cam, ts)
            images = [(t, src.view(cam, t["heading"])) for t in planned if t["visible"]]
            path = os.path.join(a.out, f"crossview_{cam.id}.png")
            draw(cam, planned, images, path, f"360 panorama {cam.id}")
            print("wrote", path)
        return

    rows = views_from_release(a.metadata, set(a.tree_ids) if a.tree_ids else None)
    if not a.tree_ids:
        random.Random(a.seed).shuffle(rows)
        rows = rows[:a.n]
    src = GoogleStreetView() if a.source == "gsv" else None
    for r in rows:
        cam = r["camera"]
        planned = plan_views(cam, [dict(id=r["tree_id"], label=r["species"], lat=r["lat"], lon=r["lon"],
                                        bbox=r["bbox"])], occlusion=False)
        t = planned[0]
        print(f"{r['tree_id']}: {r['species']}; pano {cam.id} ({cam.date}); heading {t['heading']:.2f} "
              f"(stored {r['stored_heading']:.2f}), distance {t['distance_m']:.2f} m (stored {r['stored_distance']:.2f})")
        images = [(t, src.view(cam, t["heading"]))] if src else []
        path = os.path.join(a.out, f"crossview_{r['tree_id']}.png")
        draw(cam, planned, images, path, f"{r['tree_id']} - Street View panorama {cam.id}")
        print("wrote", path)


if __name__ == "__main__":
    main()

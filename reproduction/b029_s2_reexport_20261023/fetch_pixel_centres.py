"""B029 T129 input: S2 pixel centres for every pixel in the public publication manifest.

Reads only the header and first row of each public Source Cooperative S2 CSV (HTTP range request)
and takes the centre of its pixel_west/east/south/north bounds.

usage: fetch_pixel_centres.py PUBLICATION_MANIFEST_CSV OUT_CSV [--workers N]
"""
import argparse
import concurrent.futures as cf
import csv
import io
import os
import time
import urllib.error
import urllib.request

import pandas as pd

BASE = "https://data.source.coop/planet/agroforestry-tree-species-identification-india/sentinel2_pixel_timeseries/pixel_data"
UA = "SpeciesMapping-B029/1.0 (+https://github.com/siddsach/SpeciesMapping)"  # CDN rejects Python's default agent (HTTP 403)


def centre(pid, retries=3):
    url = f"{BASE}/{pid}_sentinel2_timeseries.csv"
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"Range": "bytes=0-8191", "User-Agent": UA})
            text = urllib.request.urlopen(req, timeout=20).read().decode("utf-8", "replace")
            rows = list(csv.reader(io.StringIO(text)))
            if len(rows) < 2:
                return dict(pixel_id=pid, status="empty_or_no_rows")
            r = dict(zip(rows[0], rows[1]))
            if "pixel_west" not in r:  # older public CSV schema without pixel bounds
                return dict(pixel_id=pid, status="no_bounds_in_header")
            w, e, s, n = (float(r[k]) for k in ["pixel_west", "pixel_east", "pixel_south", "pixel_north"])
            return dict(pixel_id=pid, lon=(w + e) / 2, lat=(s + n) / 2, status="ok")
        except urllib.error.HTTPError as ex:
            if ex.code == 404:
                return dict(pixel_id=pid, status="no_public_s2_csv")
            err = f"HTTP {ex.code}"
        except Exception as ex:
            err = f"{type(ex).__name__}: {ex}"
        time.sleep(2 ** attempt)
    return dict(pixel_id=pid, status=f"failed: {err}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest")
    ap.add_argument("out_csv")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    pids = pd.read_csv(a.manifest)["pixel_id"].drop_duplicates().tolist()
    cols = ["pixel_id", "lon", "lat", "status"]
    done = set()
    if os.path.exists(a.out_csv):
        prev = pd.read_csv(a.out_csv)
        done = set(prev.loc[prev.status.isin(["ok", "no_public_s2_csv", "empty_or_no_rows", "no_bounds_in_header"]), "pixel_id"])
    todo = [p for p in pids if p not in done]
    print(f"{len(pids)} pixels, {len(done)} already done, {len(todo)} to fetch", flush=True)
    new_file = not os.path.exists(a.out_csv)
    with open(a.out_csv, "a", newline="") as fh, cf.ThreadPoolExecutor(a.workers) as ex:
        w = csv.DictWriter(fh, fieldnames=cols)
        if new_file:
            w.writeheader()
        t0 = time.time()
        for i, rec in enumerate(ex.map(centre, todo), 1):
            w.writerow({c: rec.get(c, "") for c in cols})
            if i % 500 == 0:
                fh.flush()
                print(f"{i}/{len(todo)} in {time.time() - t0:.0f}s", flush=True)
    out = pd.read_csv(a.out_csv).drop_duplicates("pixel_id", keep="last")
    print(f"{len(pids)} pixels:", out.status.value_counts().to_dict(), flush=True)


if __name__ == "__main__":
    main()

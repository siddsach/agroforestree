"""B029 T130 input: download every public Source Cooperative S2 pixel CSV into one Parquet bundle (unchanged values).

Each file is fetched once, hashed (SHA256 of the downloaded bytes) and parsed as text columns plus the original
header, so the audit sees exactly what the release serves. Writes public_s2.parquet (all rows, column `pixel_file`,
all columns as strings to keep both CSV schemas intact) and public_s2_files.csv (pixel_id, bytes, sha256, n_rows,
schema = the header line). Resumable: finished chunks are kept under chunks/.

usage: fetch_public_s2.py MANIFEST_CSV OUT_DIR [--workers N] [--modality s2|s1|planetscope]
(T131 reuses it for the public S1 and PlanetScope CSVs; outputs are then public_<modality>.parquet/_files.csv.)
"""
import argparse
import concurrent.futures as cf
import hashlib
import io
import os
import time
import urllib.error
import urllib.request

import pandas as pd

ROOT = "https://data.source.coop/planet/agroforestry-tree-species-identification-india"
SOURCES = {"s2": ("sentinel2_pixel_timeseries/pixel_data", "{}_sentinel2_timeseries.csv"),
           "s1": ("sentinel1_pixel_timeseries/pixel_data", "{}_sentinel1_timeseries.csv"),
           "planetscope": ("planetscope_pixel_timeseries/pixel_data", "{}_planetscope_timeseries.csv")}
MODALITY = "s2"
UA = "SpeciesMapping-B029/1.0 (+https://github.com/siddsach/SpeciesMapping)"
CHUNK = 1000


def get(pid, retries=4):
    folder, name = SOURCES[MODALITY]
    url = f"{ROOT}/{folder}/{name.format(pid)}"
    for a in range(retries):
        try:
            data = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=60).read()
            df = pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False)
            header = data.split(b"\n", 1)[0].decode().strip()
            return pid, df.assign(pixel_file=pid), dict(pixel_id=pid, bytes=len(data), sha256=hashlib.sha256(data).hexdigest(),
                                                        n_rows=len(df), schema=header, status="ok")
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return pid, None, dict(pixel_id=pid, status="404")
            err = f"HTTP {e.code}"
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
        time.sleep(2 ** a)
    return pid, None, dict(pixel_id=pid, status=f"failed: {err}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest")
    ap.add_argument("out_dir")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--modality", choices=sorted(SOURCES), default="s2")
    a = ap.parse_args()
    global MODALITY
    MODALITY = a.modality
    cdir = os.path.join(a.out_dir, "chunks")
    os.makedirs(cdir, exist_ok=True)
    pids = pd.read_csv(a.manifest).pixel_id.drop_duplicates().sort_values().tolist()
    t0 = time.time()
    for k in range(0, len(pids), CHUNK):
        part = os.path.join(cdir, f"chunk_{k // CHUNK:03d}")
        if os.path.exists(part + ".files.csv"):
            continue
        with cf.ThreadPoolExecutor(a.workers) as ex:
            res = list(ex.map(get, pids[k:k + CHUNK]))
        frames = [df for _, df, _ in res if df is not None]
        if frames:
            pd.concat(frames, ignore_index=True).to_parquet(part + ".parquet.tmp", index=False)
            os.replace(part + ".parquet.tmp", part + ".parquet")
        pd.DataFrame([r for _, _, r in res]).to_csv(part + ".files.csv.tmp", index=False)
        os.replace(part + ".files.csv.tmp", part + ".files.csv")
        print(f"{min(k + CHUNK, len(pids))}/{len(pids)} files ({time.time() - t0:.0f}s)", flush=True)
    files = pd.concat([pd.read_csv(os.path.join(cdir, f)) for f in sorted(os.listdir(cdir)) if f.endswith(".files.csv")])
    files.to_csv(os.path.join(a.out_dir, f"public_{MODALITY}_files.csv"), index=False)
    parts = [pd.read_parquet(os.path.join(cdir, f)) for f in sorted(os.listdir(cdir)) if f.endswith(".parquet")]
    pd.concat(parts, ignore_index=True).to_parquet(os.path.join(a.out_dir, f"public_{MODALITY}.parquet"), index=False)
    print(files.status.value_counts().to_dict(), "schemas:", files.schema.nunique(), flush=True)


if __name__ == "__main__":
    main()

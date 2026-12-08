"""B028 P3: assemble one create-only, SHA256-manifested GSV image folder for the 17,671-pixel pool from our copies.

Usage: assemble_gsv_images.py POOL_VECTORS_CSV OUT_DIR [--workers N]

POOL_VECTORS_CSV = public Source Cooperative species_classification_vectors_5full sentinel_with_vectors.csv (17,671
rows, `image_filename`). Sources, in preference order:
  1. scratch b021_consumed_assets_20260806/images (byte-identical historical training inputs)
  2. Oak karnataka_streetview/merged_karnataka_rajasthan_v1/images
  3. gs://sidd-biggpu-geomachine-2/DATASET/   (any depth; matched by basename)
  4. gs://sidd_rajasthan/karnataka_gsv/       (any depth; matched by basename)
For every required file, every copy found is compared: local copies by MD5+SHA256, GCS copies by their stored MD5
(no download needed). The preferred copy is placed in OUT_DIR/images (downloaded from GCS only when no local copy
exists, then verified against the GCS MD5). Any byte conflict between sources is reported; conflicting files are NOT
placed (the run fails at the end listing them). Outputs: images/, manifest.csv, conflicts.csv, missing.csv,
summary.json. Never overwrites.
"""
import argparse, base64, collections, hashlib, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import pandas as pd

LOCAL = [("b021_scratch", "/scratch/groups/dlobell/siddsach/data/speciesmapping_dmlr_recovery_dependencies_20260805/"
          "b021_consumed_assets_20260806/images"),
         ("oak_v1", "/oak/stanford/groups/dlobell/siddsach/karnataka_streetview/merged_karnataka_rajasthan_v1/images")]
GCS = [("gcs_biggpu", "sidd-biggpu-geomachine-2", "DATASET/"), ("gcs_rajasthan", "sidd_rajasthan", "karnataka_gsv/")]


def digests(path):
    m, s = hashlib.md5(), hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            m.update(c); s.update(c)
    return m.hexdigest(), s.hexdigest(), os.path.getsize(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("vectors"); ap.add_argument("out"); ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    from google.cloud import storage
    t0 = time.time()
    os.makedirs(a.out, exist_ok=False)
    img_dir = f"{a.out}/images"
    os.makedirs(img_dir)
    v = pd.read_csv(a.vectors, usecols=["pixel_id", "image_filename"])
    req = v.dropna(subset=["image_filename"])
    names = sorted(set(req.image_filename))
    assert len(names) == len(req), "duplicate image filenames in the pool"
    want = set(names)
    copies = collections.defaultdict(list)  # name -> [(source, locator, md5, sha256|None, bytes)]
    # local sources: hash every required file present
    for src, root in LOCAL:
        present = [n for n in names if os.path.exists(f"{root}/{n}")]
        with ThreadPoolExecutor(a.workers) as ex:
            for n, (m, s, b) in zip(present, ex.map(lambda n: digests(f"{root}/{n}"), present)):
                copies[n].append((src, f"{root}/{n}", m, s, b))
        print(src, "present", len(present), round(time.time() - t0), "s", flush=True)
    client = storage.Client(project="povertyparking")
    blobs = {}
    for src, bucket, prefix in GCS:
        n_match, dup = 0, 0
        for bl in client.list_blobs(bucket, prefix=prefix):
            base = bl.name.rsplit("/", 1)[-1]
            if base in want:
                md5 = base64.b64decode(bl.md5_hash).hex() if bl.md5_hash else None
                if any(c[0] == src for c in copies[base]):
                    dup += 1  # same basename at several paths in one bucket: keep all, all compared
                copies[base].append((src, f"gs://{bucket}/{bl.name}", md5, None, bl.size))
                blobs[(src, base)] = bl
                n_match += 1
        print(src, "matches", n_match, "same-source duplicates", dup, round(time.time() - t0), "s", flush=True)
    rows, conflicts, missing, to_download = [], [], [], []
    for n in names:
        cs = copies.get(n, [])
        if not cs:
            missing.append(n)
            continue
        md5s = {c[2] for c in cs}
        sizes = {c[4] for c in cs}
        if len(md5s) > 1 or len(sizes) > 1:
            conflicts.extend(dict(image_filename=n, source=c[0], locator=c[1], md5=c[2], bytes=c[4]) for c in cs)
            continue
        best = cs[0]
        if best[3] is None:
            to_download.append((n, best))
        rows.append(dict(image_filename=n, chosen_source=best[0], chosen_locator=best[1], md5=best[2],
                         sha256=best[3], bytes=best[4], n_copies=len(cs), sources=";".join(sorted({c[0] for c in cs}))))

    def place_local(r):
        dst = f"{img_dir}/{r['image_filename']}"
        with open(r["chosen_locator"], "rb") as f, open(dst, "xb") as g:
            g.write(f.read())
        m, s, b = digests(dst)
        assert (m, s) == (r["md5"], r["sha256"]), f"copy verify failed {dst}"
        return s

    def place_gcs(item):
        n, best = item
        dst = f"{img_dir}/{n}"
        with open(dst, "xb") as g:
            blobs[(best[0], n)].download_to_file(g, checksum="md5")
        m, s, b = digests(dst)
        assert m == best[2] and b == best[4], f"GCS verify failed {dst}"
        return n, s

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(place_local, [r for r in rows if r["sha256"]]))
        got = dict(ex.map(place_gcs, to_download))
    for r in rows:
        if r["sha256"] is None:
            r["sha256"] = got[r["image_filename"]]
    man = pd.DataFrame(rows).merge(req, on="image_filename", how="left")
    man.to_csv(f"{a.out}/manifest.csv", index=False)
    pd.DataFrame(conflicts, columns=["image_filename", "source", "locator", "md5", "bytes"]).to_csv(f"{a.out}/conflicts.csv", index=False)
    pd.DataFrame({"image_filename": missing}).merge(req, on="image_filename").to_csv(f"{a.out}/missing.csv", index=False)
    summ = dict(pool_pixels=len(v), pixels_with_image_filename=len(req), placed=len(rows),
                conflicting_files=len({c["image_filename"] for c in conflicts}), missing=len(missing),
                chosen_by_source=man.chosen_source.value_counts().to_dict(),
                copies_hist=man.n_copies.value_counts().sort_index().to_dict(), downloaded_from_gcs=len(to_download),
                manifest_sha256=hashlib.sha256(open(f"{a.out}/manifest.csv", "rb").read()).hexdigest(),
                seconds=round(time.time() - t0))
    json.dump(summ, open(f"{a.out}/summary.json", "x"), indent=1)
    print(json.dumps(summ), flush=True)
    sys.exit(1 if conflicts or missing else 0)


if __name__ == "__main__":
    main()

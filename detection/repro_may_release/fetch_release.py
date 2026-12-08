#!/usr/bin/env python3
"""Fetch the published 2026-05-05 detection release from Source Cooperative and pin it.

Source: https://source.coop/planet/agroforestry-individual-tree-detection-india
(S3-compatible endpoint https://data.source.coop/planet/<prefix>; there is no commit hash).

  --snapshot-out FILE   write a listing snapshot (key, size, ETag, LastModified) of the whole repo
  --pinned FILE         compare the live listing with a pinned snapshot; abort on any difference
  --dest DIR            download every key except --skip prefixes; verify size, MD5 for single-part
                        ETags, then write SHA256SUMS (relative paths) and FETCH_REPORT.json
  --pinned-sums FILE    after download, every file must match this SHA256SUMS exactly
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

ENDPOINT = "https://data.source.coop/planet"
PREFIX = "agroforestry-individual-tree-detection-india/"
SKIP_DEFAULT = ("cogs/", "stac/items/")  # COG duplicates of geotiffs and per-chip STAC JSONs; recorded in the listing only (stac/items.parquet is fetched)


def http_get(url, tries=6):
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return r.read()
        except Exception as e:  # network hiccup: exponential backoff
            if k == tries - 1:
                raise
            time.sleep(min(60, 2 ** k))
            last = e
    raise last


def listing():
    rows, token = [], None
    while True:
        q = {"list-type": "2", "prefix": PREFIX, "max-keys": "1000"}
        if token:
            q["continuation-token"] = token
        t = http_get(f"{ENDPOINT}?{urllib.parse.urlencode(q)}").decode()
        for blk in re.findall(r"<Contents>(.*?)</Contents>", t, re.S):
            g = lambda tag: re.search(f"<{tag}>(.*?)</{tag}>", blk, re.S).group(1)
            key = g("Key")
            if key.endswith("/"):
                continue
            rows.append({"key": key[len(PREFIX):], "size": int(g("Size")),
                         "etag": g("ETag").replace("&quot;", "").strip('"'), "last_modified": g("LastModified")})
        m = re.search(r"<NextContinuationToken>(.*?)</NextContinuationToken>", t)
        if "<IsTruncated>true</IsTruncated>" in t and m:
            token = m.group(1)
        else:
            break
    return sorted(rows, key=lambda r: r["key"])


def fetch_one(row, dest):
    out = Path(dest) / row["key"]
    out.parent.mkdir(parents=True, exist_ok=True)
    if not out.exists() or out.stat().st_size != row["size"]:
        data = http_get(f"{ENDPOINT}/{PREFIX}{urllib.parse.quote(row['key'])}")
        tmp = out.with_suffix(out.suffix + ".partial")
        tmp.write_bytes(data)
        os.replace(tmp, out)
    data = out.read_bytes()
    if len(data) != row["size"]:
        raise ValueError(f"size mismatch {row['key']}")
    md5_ok = None
    if "-" not in row["etag"]:  # single-part upload: ETag is the MD5
        md5_ok = hashlib.md5(data).hexdigest() == row["etag"]
        if not md5_ok:
            raise ValueError(f"MD5 mismatch {row['key']}")
    return row["key"], hashlib.sha256(data).hexdigest(), md5_ok


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--snapshot-out")
    p.add_argument("--pinned")
    p.add_argument("--dest")
    p.add_argument("--pinned-sums")
    p.add_argument("--skip", nargs="*", default=list(SKIP_DEFAULT))
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()
    rows = listing()
    print(f"live listing: {len(rows)} objects, {sum(r['size'] for r in rows)} bytes")
    if a.snapshot_out:
        Path(a.snapshot_out).write_text(json.dumps({"source": f"{ENDPOINT}/{PREFIX}", "taken_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                                    "objects": rows}, indent=0))
    if a.pinned:
        pinned = {r["key"]: r for r in json.loads(Path(a.pinned).read_text())["objects"]}
        live = {r["key"]: r for r in rows}
        diff = [k for k in set(pinned) | set(live)
                if k not in pinned or k not in live or (pinned[k]["size"], pinned[k]["etag"]) != (live[k]["size"], live[k]["etag"])]
        if diff:
            sys.exit(f"ABORT: live release differs from the pinned snapshot in {len(diff)} objects, e.g. {sorted(diff)[:5]}")
        print("live listing matches the pinned snapshot")
    if a.dest:
        todo = [r for r in rows if not r["key"].startswith(tuple(a.skip))]
        with cf.ThreadPoolExecutor(a.workers) as ex:
            res = sorted(ex.map(lambda r: fetch_one(r, a.dest), todo))
        sums = Path(a.dest) / "SHA256SUMS"
        sums.write_text("".join(f"{h}  {k}\n" for k, h, _ in res))
        report = {"files": len(res), "bytes": sum(r["size"] for r in todo), "md5_verified": sum(1 for *_, m in res if m),
                  "multipart_etag_size_only": sum(1 for *_, m in res if m is None), "skipped_prefixes": a.skip,
                  "sha256sums_sha256": hashlib.sha256(sums.read_bytes()).hexdigest()}
        (Path(a.dest) / "FETCH_REPORT.json").write_text(json.dumps(report, indent=1))
        print(json.dumps(report))
        if a.pinned_sums and Path(a.pinned_sums).read_text() != sums.read_text():
            sys.exit("ABORT: downloaded SHA256SUMS differ from the pinned SHA256SUMS")


if __name__ == "__main__":
    main()

"""Public Source Cooperative access (no credentials): S3 ListObjectsV2 inventory and verified streaming downloads.

Usage: source_coop.py inventory OUT.csv [--prefix sub/]
       source_coop.py get KEY DEST [--sha256 HEX]
"""
import argparse, csv, hashlib, os, sys, time, urllib.parse, urllib.request
import xml.etree.ElementTree as ET

BASE = "https://data.source.coop/planet"
PREFIX = "agroforestry-tree-species-identification-india/"
UA = {"User-Agent": "Mozilla/5.0 (SpeciesMapping B028 reproduction)"}  # the CDN returns 403 to Python's default UA
NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"


def _open(url, tries=5):
    for i in range(tries):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120)
        except Exception as e:  # transient network errors: back off, then fail loudly
            if i == tries - 1:
                raise
            print(f"retry {i + 1} {url}: {e}", file=sys.stderr, flush=True)
            time.sleep(2 ** i)


def list_objects(sub=""):
    token = None
    while True:
        q = {"list-type": "2", "prefix": PREFIX + sub, "max-keys": "1000"}
        if token:
            q["continuation-token"] = token
        root = ET.fromstring(_open(f"{BASE}?{urllib.parse.urlencode(q)}").read())
        for c in root.iter(NS + "Contents"):
            yield dict(key=c.find(NS + "Key").text[len(PREFIX):], bytes=int(c.find(NS + "Size").text),
                       etag=c.find(NS + "ETag").text.strip('"'), last_modified=c.find(NS + "LastModified").text)
        if root.find(NS + "IsTruncated").text != "true":
            return
        token = root.find(NS + "NextContinuationToken").text


def get(key, dest, sha256=None):
    """Stream KEY to DEST (create-only via a .part file), verifying SHA256 when given. Returns (sha256, bytes)."""
    if os.path.exists(dest):
        raise FileExistsError(dest)
    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
    h, n, part = hashlib.sha256(), 0, dest + ".part"
    with _open(f"{BASE}/{PREFIX}{urllib.parse.quote(key)}") as r, open(part, "xb") as f:
        for c in iter(lambda: r.read(1 << 20), b""):
            h.update(c); f.write(c); n += len(c)
    if sha256 and h.hexdigest() != sha256:
        os.remove(part)
        raise ValueError(f"SHA256 mismatch for {key}: {h.hexdigest()} != {sha256}")
    os.rename(part, dest)
    return h.hexdigest(), n


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("inventory"); a.add_argument("out"); a.add_argument("--prefix", default="")
    g = sub.add_parser("get"); g.add_argument("key"); g.add_argument("dest"); g.add_argument("--sha256")
    a = ap.parse_args()
    if a.cmd == "inventory":
        n = 0
        with open(a.out, "x", newline="") as f:
            w = csv.DictWriter(f, ["key", "bytes", "etag", "last_modified"])
            w.writeheader()
            for row in list_objects(a.prefix):
                w.writerow(row); n += 1
                if n % 20000 == 0:
                    print(n, "objects", flush=True)
        print("objects", n)
    else:
        print(get(a.key, a.dest, a.sha256))


if __name__ == "__main__":
    main()

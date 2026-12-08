"""Verify a create-only GCS copy object by object: size and MD5 of every local file vs the uploaded object.

Usage: gcs_verify.py LOCAL_DIR GS_PREFIX RECEIPT_CSV [--gsutil PATH]
Lists GS_PREFIX recursively with `gsutil ls -L` (Content-Length, Hash (md5)), computes each local file's size, MD5
(base64, as GCS reports it) and SHA256, and writes one receipt row per file. Exit 1 if any file is missing, extra or
differs. Read-only on GCS.
"""
import argparse, base64, csv, hashlib, subprocess, sys
from pathlib import Path


def gcs_listing(prefix, gsutil):
    out = subprocess.run([gsutil, "ls", "-L", prefix.rstrip("/") + "/**"], capture_output=True, text=True, check=True).stdout
    objs, cur = {}, None
    for line in out.splitlines():
        if line.startswith("gs://") and line.rstrip().endswith(":"):
            cur = line.rstrip()[:-1]; objs[cur] = {}
        elif cur and ":" in line:
            k, v = line.strip().split(":", 1)
            if k in ("Content-Length", "Hash (md5)"):
                objs[cur][k] = v.strip()
    return objs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("local"); ap.add_argument("prefix"); ap.add_argument("receipt")
    ap.add_argument("--gsutil", default="/share/software/user/open/google-cloud-sdk/448.0.0/bin/gsutil")
    a = ap.parse_args()
    root = Path(a.local)
    objs = gcs_listing(a.prefix, a.gsutil)
    rows, bad = [], 0
    files = sorted(p for p in root.rglob("*") if p.is_file())
    for p in files:
        rel = p.relative_to(root).as_posix()
        url = a.prefix.rstrip("/") + "/" + rel
        data = p.read_bytes()
        md5 = base64.b64encode(hashlib.md5(data).digest()).decode()
        o = objs.pop(url, None)
        ok = o is not None and int(o.get("Content-Length", -1)) == len(data) and o.get("Hash (md5)") == md5
        bad += not ok
        rows.append(dict(object=url, bytes=len(data), md5_b64=md5, sha256=hashlib.sha256(data).hexdigest(),
                         gcs_bytes=o.get("Content-Length") if o else "", gcs_md5=o.get("Hash (md5)") if o else "MISSING", ok=ok))
    for url in objs:  # objects on GCS without a local file
        bad += 1
        rows.append(dict(object=url, bytes="", md5_b64="", sha256="", gcs_bytes=objs[url].get("Content-Length"), gcs_md5="EXTRA", ok=False))
    Path(a.receipt).parent.mkdir(parents=True, exist_ok=True)
    with open(a.receipt, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"{a.prefix}: {len(files)} local files, {sum(r['ok'] for r in rows)} verified, {bad} problems -> {a.receipt}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

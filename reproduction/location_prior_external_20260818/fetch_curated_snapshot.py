#!/usr/bin/env python3
"""B029 T135: obtain the curated iNaturalist core19 snapshot from its published package, SHA256-verified.

Usage: fetch_curated_snapshot.py --dest DATA_ROOT/curated_snapshot [--pin PIN_JSON] [--cache DIR] [--local-zip ZIP]

The package (built by reproduction/inat_curated_snapshot_release_20261026/build_package.py, published on Zenodo by
the dataset owner) is pinned in that folder's package_pin.json: DOI, download URL, zip size and SHA256, curated
manifest SHA256. Steps, all fail-closed:
  1. zip = --local-zip, or a cached copy, or a download from the pinned URL (refused while the pin still holds the
     DOI/URL placeholder); its size and SHA256 must equal the pin;
  2. extract to a fresh sibling of --dest; every file must match the package SHA256SUMS;
  3. curated_snapshot/ must pass the B026 curated-manifest gate (status, batch, estimand, file set, every size and
     SHA256) and its manifest.json SHA256 must equal the pin;
  4. curated_snapshot/ is moved to --dest (create-only) and a fetch record is written next to it.
The result is byte-identical to the B026 T088 curated snapshot, so prepare_training_manifests.py consumes it
unchanged. Standard library only.
"""
import argparse, hashlib, json, os, shutil, sys, tempfile, urllib.request, zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_PIN = HERE.parent / "inat_curated_snapshot_release_20261026" / "package_pin.json"
CORE19 = "9c532a8c693d1cf091fc3eecc1252313e9bdd5f94f374ee1b538498f7fecd8a8"


def sha256(path):
    h = hashlib.sha256()
    with open(str(path), "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def check_zip(path, pin):
    if path.stat().st_size != pin["zip_bytes"] or sha256(path) != pin["zip_sha256"]:
        raise SystemExit("package zip size/SHA256 differs from the pin: {}".format(path))
    return path


def obtain(pin, cache, local_zip):
    if local_zip:
        return check_zip(Path(local_zip), pin)
    cache.mkdir(parents=True, exist_ok=True)
    cached = cache / pin["zip_name"]
    if cached.exists():
        return check_zip(cached, pin)
    url = pin["download_url"]
    if "PLACEHOLDER" in url or "PLACEHOLDER" in pin["doi"]:
        raise SystemExit("the package DOI is not minted yet (pin holds a placeholder); pass --local-zip with the "
                         "archived package or update package_pin.json after publication")
    part = cache / (pin["zip_name"] + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "SpeciesMapping-reproduction/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r, open(str(part), "xb") as out:
        shutil.copyfileobj(r, out, 1 << 20)
    check_zip(part, pin)
    os.replace(str(part), str(cached))
    return cached


def verify_curated(cur, pin):
    m = json.loads((cur / "manifest.json").read_text(encoding="utf-8"))
    if (m.get("status") != "PASS" or m.get("batch") != "B026" or m.get("estimand") != "core19"
            or m.get("core19_label_sha256") != CORE19 or m.get("geographic_exclusion") is not False):
        raise SystemExit("curated manifest gate failed")
    if sha256(cur / "manifest.json") != pin["curated_manifest_sha256"]:
        raise SystemExit("curated manifest SHA256 differs from the pin")
    names = {p.name for p in cur.iterdir() if p.is_file() and p.name != "manifest.json"}
    if names != {f["name"] for f in m["files"]} or any(p.is_dir() for p in cur.iterdir()):
        raise SystemExit("curated file set differs from its manifest")
    for f in m["files"]:
        p = cur / f["name"]
        if p.stat().st_size != f["size"] or sha256(p) != f["sha256"]:
            raise SystemExit("curated file drift: {}".format(f["name"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", type=Path, required=True)
    ap.add_argument("--pin", type=Path, default=DEFAULT_PIN)
    ap.add_argument("--cache", type=Path)
    ap.add_argument("--local-zip")
    a = ap.parse_args()
    pin = json.loads(a.pin.read_text(encoding="utf-8"))
    if a.dest.exists():
        raise SystemExit("create-only: destination exists: {}".format(a.dest))
    a.dest.parent.mkdir(parents=True, exist_ok=True)
    z = obtain(pin, a.cache or (a.dest.parent / "curated_package_cache"), a.local_zip)
    tmp = Path(tempfile.mkdtemp(prefix=".curated_package_", dir=str(a.dest.parent)))
    with zipfile.ZipFile(str(z)) as zf:
        for n in zf.namelist():
            if n.startswith("/") or ".." in Path(n).parts or not n.startswith(pin["name"] + "/"):
                raise SystemExit("unsafe or unexpected zip member: {}".format(n))
        zf.extractall(str(tmp))
    pkg = tmp / pin["name"]
    if sha256(pkg / "SHA256SUMS") != pin["sha256sums_sha256"]:
        raise SystemExit("SHA256SUMS differs from the pin")
    listed = {}
    for line in (pkg / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        h, rel = line.split("  ", 1)
        listed[rel] = h
    present = {p.relative_to(pkg).as_posix() for p in pkg.rglob("*") if p.is_file()} - {"SHA256SUMS"}
    if present != set(listed):
        raise SystemExit("package file set differs from SHA256SUMS")
    for rel, h in listed.items():
        if sha256(pkg / rel) != h:
            raise SystemExit("package file drift: {}".format(rel))
    verify_curated(pkg / "curated_snapshot", pin)
    os.rename(str(pkg / "curated_snapshot"), str(a.dest))
    record = dict(status="PASS", package=pin["name"], doi=pin["doi"], zip=str(z), zip_sha256=pin["zip_sha256"],
                  curated_manifest_sha256=pin["curated_manifest_sha256"], dest=str(a.dest),
                  source="local_zip" if a.local_zip else "download_or_cache", package_extract=str(tmp))
    (a.dest.parent / "curated_package_fetch.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()

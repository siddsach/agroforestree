"""B028 T117: strict Google Street View hydration for outside users (our own run uses the verified P3 copies).

Usage: GSV_API_KEY_FILE=~/.config/gsv/key hydrate_gsv_strict.py VECTORS_CSV TREE_METADATA_CSV OUT_DIR [--limit N]

- The API key is read from the file named by $GSV_API_KEY_FILE (or $GSV_API_KEY); never from the command line, never
  logged, never written (requests are logged without the key).
- Only the ORIGINAL panorama id from the public tree_metadata.csv is requested; there is no nearest-panorama fallback.
- Every request is classified: OK, MISSING (pano no longer served: ZERO_RESULTS / NOT_FOUND), AUTH (REQUEST_DENIED,
  HTTP 401/403), QUOTA (OVER_QUERY_LIMIT, HTTP 429), TRANSIENT (5xx / network; retried with back-off), OTHER.
  AUTH and QUOTA stop the run immediately (exit 3); MISSING is recorded in missing.csv.
- Output: OUT_DIR/images/<image_filename> (create-only), ledger.csv (one row per pool image), summary.json. Exit 2 if
  any pool image is MISSING, because exact benchmark membership cannot then be reproduced (report, do not substitute).
"""
import argparse, csv, hashlib, json, os, sys, time

META = "https://maps.googleapis.com/maps/api/streetview/metadata"
STATIC = "https://maps.googleapis.com/maps/api/streetview"
SIZE, FOV, PITCH = "640x640", 90, 0


class Stop(Exception):
    pass


def api_key(env=os.environ):
    if env.get("GSV_API_KEY_FILE"):
        with open(os.path.expanduser(env["GSV_API_KEY_FILE"])) as f:
            return f.read().strip()
    if env.get("GSV_API_KEY"):
        return env["GSV_API_KEY"].strip()
    raise Stop("AUTH: set GSV_API_KEY_FILE (preferred) or GSV_API_KEY; keys are never accepted as arguments")


def classify(http_status, api_status=None):
    if api_status == "OK" and http_status == 200:
        return "OK"
    if api_status in ("ZERO_RESULTS", "NOT_FOUND"):
        return "MISSING"
    if api_status == "REQUEST_DENIED" or http_status in (401, 403):
        return "AUTH"
    if api_status == "OVER_QUERY_LIMIT" or http_status == 429:
        return "QUOTA"
    if http_status is None or http_status >= 500:
        return "TRANSIENT"
    return "OTHER"


def fetch(session, pano, heading, key, tries=4, sleep=time.sleep):
    """-> (class, image bytes or None). Retries TRANSIENT only."""
    for i in range(tries):
        try:
            r = session.get(META, params={"pano": pano, "key": key}, timeout=20)
            st = r.json().get("status") if r.status_code == 200 else None
            c = classify(r.status_code, st)
            if c == "OK":
                im = session.get(STATIC, params={"pano": pano, "heading": heading, "fov": FOV, "pitch": PITCH,
                                                 "size": SIZE, "key": key}, timeout=30)
                ok_img = im.status_code == 200 and im.headers.get("content-type", "").startswith("image/")
                c = "OK" if ok_img else classify(im.status_code, None)
                if c == "OK":
                    return c, im.content
        except Exception:
            c = "TRANSIENT"
        if c != "TRANSIENT":
            return c, None
        sleep(2 ** i)
    return "TRANSIENT", None


def main(argv=None, session=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("vectors"); ap.add_argument("tree_metadata"); ap.add_argument("out")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    key = api_key()
    if session is None:
        import requests
        session = requests.Session()
    meta = {r["tree_id"]: r for r in csv.DictReader(open(a.tree_metadata))}
    rows = [r for r in csv.DictReader(open(a.vectors)) if r.get("image_filename")]
    if a.limit:
        rows = rows[:a.limit]
    os.makedirs(f"{a.out}/images", exist_ok=True)
    ledger, counts = [], {}
    try:
        for r in rows:
            m = meta.get(r["tree_id"]) or meta.get(r["pixel_id"] + "_0")
            dst = f"{a.out}/images/{r['image_filename']}"
            if os.path.exists(dst):
                c, sha = "PRESENT", hashlib.sha256(open(dst, "rb").read()).hexdigest()
            elif m is None or not m.get("gsv_pano_id"):
                c, sha = "NO_PANO_ID", None
            else:
                c, data = fetch(session, m["gsv_pano_id"], m["heading"], key)
                sha = None
                if c in ("AUTH", "QUOTA"):
                    raise Stop(f"{c} error at pano {m['gsv_pano_id']}: fix credentials/quota, then rerun (resumes)")
                if c == "OK":
                    with open(dst + ".part", "xb") as f:
                        f.write(data)
                    os.rename(dst + ".part", dst)
                    sha = hashlib.sha256(data).hexdigest()
            counts[c] = counts.get(c, 0) + 1
            ledger.append(dict(pixel_id=r["pixel_id"], image_filename=r["image_filename"],
                               pano_id=(m or {}).get("gsv_pano_id"), status=c, sha256=sha))
    except Stop as e:
        print(str(e), file=sys.stderr)
        _write(a.out, ledger, counts)
        return 3
    _write(a.out, ledger, counts)
    return 2 if any(l["status"] not in ("OK", "PRESENT") for l in ledger) else 0


def _write(out, ledger, counts):
    with open(f"{out}/ledger.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["pixel_id", "image_filename", "pano_id", "status", "sha256"])
        w.writeheader(); w.writerows(ledger)
    json.dump(dict(counts=counts, n=len(ledger)), open(f"{out}/summary.json", "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())

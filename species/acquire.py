"""T117: acquire every release input into one verified, create-only input root.

Usage: acquire.py lock  LOCK.json [--only name,...]      # once: hash the archived copies and write the lock
       acquire.py stage [--lock inputs.lock.json] [--only name,...] [--routes source_coop,local,gcs]
       acquire.py verify [--lock inputs.lock.json]       # re-hash everything under input_root; exit 1 on drift

Each input has a relative destination under config `input_root`, an exact SHA256 (files) or tree digest (directories:
sha256 over sorted 'relpath<TAB>bytes<TAB>sha256' lines), and ordered routes:
  source_coop  public Source Cooperative object(s) (no credentials)
  local        the archived Sherlock copy (Oak / $GROUP_SCRATCH)
  gcs          gs:// object in the project's create-only archive (application-default credentials)
  doi          placeholder until minted (the curated iNaturalist package)
`public` says whether a public route exists today; `public_gap` explains when it does not. A public-acceptance run
passes --routes source_coop,doi and must not fall back to private copies.
"""
import argparse, csv, json, os, shutil, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline_common as B  # noqa: E402
import source_coop as SC  # noqa: E402

S = "/scratch/groups/dlobell/siddsach/data"
OAK = "/oak/stanford/groups/dlobell/siddsach/speciesmapping"
X = f"{S}/speciesmapping_s2_reexport_20261023"
MAN = f"{S}/speciesmapping_location_prior_20260818/manifests"
GCS29 = "gs://sidd_rajasthan/results/species_mapping/v3/b029_s2_reexport_20261023"
OUT = "/scratch/groups/dlobell/siddsach/data/agroforestree_outputs/b028_public_reproduction_20261021"
OAKDEP = f"{OAK}/b028_dependencies_20261027"
EE_GAP = "Earth Engine release table; archived copy until it is published (Zenodo)"
SPEC = {
    # public Source Cooperative release
    "sc_publication_manifest": dict(dest="source_coop/manifest/publication_manifest_23156.csv", public=True,
                                    routes=[("source_coop", "manifest/publication_manifest_23156.csv"),
                                            ("local", f"{X}/inputs/publication_manifest_23156.csv")]),
    "sc_tree_metadata": dict(dest="source_coop/tree_metadata.csv", public=True,
                             routes=[("source_coop", "tree_metadata.csv"), ("local", f"{X}/inputs/tree_metadata.csv")]),
    "sc_all_locations": dict(dest="source_coop/all_locations.csv", public=True,
                             routes=[("source_coop", "all_locations.csv"), ("local", f"{X}/inputs/all_locations.csv")]),
    "sc_gsv_pano_ids": dict(dest="source_coop/gsv_pano_ids.csv", public=True, routes=[("source_coop", "gsv_pano_ids.csv")]),
    "sc_sentinel_with_vectors": dict(
        dest="source_coop/species_classification_vectors_5full/metadata/sentinel_with_vectors.csv", public=True,
        routes=[("source_coop", "species_classification_vectors_5full/metadata/sentinel_with_vectors.csv"),
                ("local", f"{X}/inputs/sentinel_with_vectors.csv")]),
    "sc_skysat_crops": dict(dest="source_coop/skysat_crops", kind="dir", public=True,
                            routes=[("source_coop_prefix", "skysat_crops/")]),
    # pool and labels (B026 core19 target manifests; lineage checked against the public vectors file)
    "pool_manifests": dict(dest="pool/manifests", kind="dir", public=False,
                           files=["target_seed42_train.csv", "target_seed42_val.csv", "target_seed42_test.csv",
                                  "label_mapping.csv"],
                           public_gap="derived from historical split files; ship in the repo/release (small) - T126",
                           routes=[("local", MAN)]),
    # B029 release modality tables
    "s2_ee_rows": dict(dest="b029/t129e/release_s2/s2_ee_rows.parquet", public=False, public_gap=EE_GAP,
                       routes=[("local", f"{X}/t129e/release_s2/s2_ee_rows.parquet")]),
    "s1_ee_rows": dict(dest="b029/t129e/release_s1/s1_ee_rows.parquet", public=False, public_gap=EE_GAP,
                       routes=[("local", f"{X}/t129e/release_s1/s1_ee_rows.parquet")]),
    "pixels_b029_ee": dict(dest="b029/inputs/pixels_b029_ee.csv", public=False, public_gap="release centres table (A1)",
                           routes=[("local", f"{X}/inputs/pixels_b029_ee.csv")]),
    "ps_rows_full": dict(dest="b029/export_planetscope/full/rows", kind="dir", public=False,
                         public_gap="PlanetScope rows: redistribution depends on the Planet licence",
                         routes=[("local", f"{OAK}/t131c_planetscope_full_20261026/rows"),
                                 ("local", f"{X}/export_planetscope/full/rows")]),
    "ps_rows_pilot": dict(dest="b029/export_planetscope/pilot/rows", kind="dir", public=False,
                          public_gap="PlanetScope rows: Planet licence",
                          routes=[("local", f"{X}/export_planetscope/pilot/rows")]),
    "alphaearth_pool": dict(dest="b029/t133e/alphaearth_pool.npz", public=False,
                            public_gap="regenerable from Earth Engine GOOGLE/SATELLITE_EMBEDDING (needs an EE account)",
                            routes=[("local", f"{X}/t133e/alphaearth_pool.npz")]),
    # location priors
    "inat_curated_zip": dict(dest="inat/inaturalist_core19_curated_snapshot_20260820_v1.zip", public=False,
                             public_gap="Zenodo DOI not minted yet; --local-zip route until then",
                             routes=[("doi", None),
                                     ("local", f"{S}/speciesmapping_inat_curated_release_20261026/package/"
                                               "inaturalist_core19_curated_snapshot_20260820_v1.zip")]),
    # P3 images, P1 embeddings and pinned model dependencies (durable copies on Oak, job 49808958)
    "gsv_images": dict(dest="gsv", kind="dir", public=False,
                       public_gap="GSV imagery is not redistributed: outside users hydrate it from public pano IDs with "
                                  "their own API key (hydrate_gsv_strict.py); our run uses our verified copies (P3)",
                       routes=[("local", f"{OUT}/p3_gsv_images_20261027")]),
    "tessera_2024": dict(dest="tessera/tessera_v1.0_2024_pool.npz", public=True,
                         public_gap="regenerable from the public TESSERA v1.0 tiles with tessera_embed.py (geotessera 0.11.0)",
                         routes=[("local", f"{OUT}/inputs_v1/tessera/tessera_v1.0_2024_pool.npz")]),
    "presto_weights": dict(dest="deps/presto/default_model.pt", public=True,
                           routes=[("url", "https://huggingface.co/nasaharvest/presto/resolve/"
                                           "1b97f885969da4e2d5834ca8c92707c737911464/default_model.pt"),
                                   ("local", f"{OUT}/inputs_v1/deps/presto/default_model_hf_1b97f885.pt")]),
    "clip_lora_repo": dict(dest="deps/clip_lora_repo", kind="dir", public=True,
                           public_gap="github.com/sidt36/CLIP-LoRA-Species-Mapping commit 38a4922 (archived copy)",
                           routes=[("local", f"{OAKDEP}/clip_lora_repo")]),
    "bioclip_lora_weights": dict(dest="deps/bioclip_lora_weights/bio_clip_model_weights.pt", public=True,
                                 public_gap="derived from imageomics/bioclip-2 rev dd1457e2 open_clip safetensors (SHA256 "
                                            "b7b2bf6f...) by the recovery converter; archived copy",
                                 routes=[("local", f"{OAKDEP}/bioclip_lora_weights/bio_clip_model_weights.pt")]),
    "bioclip_text_bank": dict(dest="deps/location_prior_dependencies/bioclip2_core20_text_bank_2957b322.npz", public=True,
                              routes=[("local", f"{OAKDEP}/location_prior_dependencies/bioclip2_core20_text_bank_2957b322.npz")]),
    "satclip_repo": dict(dest="deps/location_prior_dependencies/satclip_copy_1ead1067e9a00d44b132403b6bb2ce061e48d48e",
                         kind="dir", public=True,
                         routes=[("local", f"{OAKDEP}/location_prior_dependencies/satclip_copy_1ead1067e9a00d44b132403b6bb2ce061e48d48e")]),
    "satclip_ckpt": dict(dest="deps/satclip_ckpt/satclip-vit16-l10.ckpt", public=True,
                         routes=[("local", f"{OAKDEP}/satclip_ckpt/satclip-vit16-l10.ckpt")]),
    "b026_sinr_external_ckpt": dict(dest="deps/b026_runs/sinr_coordinate/external_adapt/checkpoint_epoch_0003.pt",
                                    public=False, public_gap="B026 external SINR checkpoint; retrained in T123 from the "
                                                             "curated iNaturalist package",
                                    routes=[("local", f"{OAKDEP}/b026_sinr_external_adapt/checkpoint_epoch_0003.pt")]),
    "b026_satclip_external_ckpt": dict(dest="deps/b026_runs/satclip_bioclip/external_adapt/checkpoint_epoch_0001.pt",
                                       public=False, public_gap="B026 external SatCLIP-BioCLIP checkpoint; retrained in T123",
                                       routes=[("local", f"{OAKDEP}/b026_satclip_external_adapt/checkpoint_epoch_0001.pt")]),
}


def find_local(root, files=None):
    return Path(root) if Path(root).exists() and (files is None or all((Path(root) / f).exists() for f in files)) else None


def digest(path, kind, files=None):
    if kind == "dir":
        if files:  # a fixed file list inside a shared directory: digest only those
            lines = [f"{f}\t{(Path(path) / f).stat().st_size}\t{B.sha256_file(Path(path) / f)}" for f in sorted(files)]
            import hashlib
            return dict(tree_sha256=hashlib.sha256("\n".join(lines).encode()).hexdigest(), n_files=len(files),
                        bytes=sum((Path(path) / f).stat().st_size for f in files))
        d, n, b = B.tree_digest(path)
        return dict(tree_sha256=d, n_files=n, bytes=b)
    return dict(sha256=B.sha256_file(path), bytes=os.path.getsize(path))


def copy_in(src, dst, kind, files=None):
    dst = Path(dst)
    if dst.exists():
        raise FileExistsError(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if kind == "dir":
        if files:
            dst.mkdir()
            for f in files:
                shutil.copy2(Path(src) / f, dst / f)
        else:
            shutil.copytree(src, dst)
    else:
        shutil.copy2(src, str(dst) + ".part")
        os.rename(str(dst) + ".part", dst)


def fetch_prefix(prefix, dst, workers=16):
    objs = list(SC.list_objects(prefix))
    Path(dst).mkdir(parents=True, exist_ok=False)
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(lambda o: SC.get(o["key"], f"{dst}/{o['key'][len(prefix):]}"), objs))
    return len(objs)


def stage(lock, root, only, routes):
    report = {}
    for name, e in lock["inputs"].items():
        if only and name not in only:
            continue
        dst = Path(root) / e["dest"]
        how = "present"
        if not dst.exists():
            for rtype, loc in e["routes"]:
                if rtype not in routes:
                    continue
                if rtype == "doi":
                    if not loc:
                        continue  # not minted
                if rtype == "local":
                    if find_local(loc, e.get("files")) is None:
                        continue
                    copy_in(loc, dst, e.get("kind", "file"), e.get("files")); how = f"local:{loc}"; break
                if rtype == "source_coop":
                    SC.get(loc, str(dst), e.get("sha256")); how = f"source_coop:{loc}"; break
                if rtype == "source_coop_prefix":
                    fetch_prefix(loc, dst); how = f"source_coop_prefix:{loc}"; break
                if rtype == "url":
                    import urllib.request
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    urllib.request.urlretrieve(loc, str(dst) + ".part"); os.rename(str(dst) + ".part", dst)
                    how = f"url:{loc}"; break
            else:
                report[name] = dict(status="UNAVAILABLE", routes_tried=routes)
                print(name, "UNAVAILABLE via", routes, flush=True)
                continue
        got = digest(dst, e.get("kind", "file"), e.get("files"))
        ok = all(got[k] == e.get(k) for k in got)
        report[name] = dict(status="VERIFIED" if ok else "HASH_DRIFT", how=how, **got)
        print(name, report[name]["status"], how, flush=True)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["lock", "stage", "verify"]); ap.add_argument("lockfile", nargs="?")
    ap.add_argument("--lock", default=str(B.HERE / "inputs.lock.json")); ap.add_argument("--only", default="")
    ap.add_argument("--routes", default="local,source_coop,source_coop_prefix,doi,gcs")
    ap.add_argument("--report"); ap.add_argument("--extend", action="store_true", help="lock: add new SPEC entries")
    a = ap.parse_args()
    only = set(filter(None, a.only.split(",")))
    cfg = B.load_config()
    if a.cmd == "lock":
        inv = {r["key"]: r for r in csv.DictReader(open(cfg["source_coop_inventory"]))}
        prev = json.load(open(a.lockfile)) if a.extend else None
        lock = prev or dict(schema_version=1, created_utc=B.utc(), source_coop=dict(base=SC.BASE + "/" + SC.PREFIX,
                    inventory=cfg["source_coop_inventory"], inventory_sha256=B.sha256_file(cfg["source_coop_inventory"]),
                    n_objects=len(inv)), inputs={})
        for name, e in SPEC.items():
            if (only and name not in only) or (prev and name in prev["inputs"]):
                continue
            e = dict(e, kind=e.get("kind", "file"))
            src = None
            for rtype, loc in e["routes"]:
                if rtype == "local" and find_local(loc, e.get("files")):
                    src = loc; break
            if src is None:  # public-only input (e.g. SkySat crops): staged first, hashed from the input root
                st = stage(dict(inputs={name: dict(e, sha256=None)}), cfg["input_root"], {name},
                           {"source_coop", "source_coop_prefix"})
                src = str(Path(cfg["input_root"]) / e["dest"])
            e.update(digest(src, e["kind"], e.get("files")))
            for rtype, loc in e["routes"]:  # public objects: record the CDN identity too
                if rtype == "source_coop":
                    e["source_coop_object"] = inv[loc]
                    assert inv[loc]["bytes"] == str(e["bytes"]), f"{name}: public size differs from archived copy"
                if rtype == "source_coop_prefix":
                    objs = [r for k, r in inv.items() if k.startswith(loc)]
                    e["source_coop_prefix_objects"] = len(objs)
                    e["source_coop_prefix_bytes"] = sum(int(r["bytes"]) for r in objs)
            e["routes"] = [list(r) for r in e["routes"]]
            lock["inputs"][name] = e
            print(name, {k: e[k] for k in ("sha256", "tree_sha256", "bytes", "n_files") if k in e}, flush=True)
        if prev:
            lock["extended_utc"] = B.utc()
            json.dump(lock, open(a.lockfile + ".tmp", "w"), indent=1); os.replace(a.lockfile + ".tmp", a.lockfile)
        else:
            B.write_json_exclusive(a.lockfile, lock)
        return
    lock = json.load(open(a.lock))
    routes = set(a.routes.split(","))
    if a.cmd == "verify":
        routes = set()
    rep = stage(lock, cfg["input_root"], only, routes)
    out = dict(cmd=a.cmd, utc=B.utc(), lock_sha256=B.sha256_file(a.lock), input_root=cfg["input_root"], inputs=rep)
    if a.report:
        B.write_json_exclusive(a.report, out)
    bad = {k: v["status"] for k, v in rep.items() if v["status"] != "VERIFIED"}
    print(json.dumps(dict(verified=sum(v["status"] == "VERIFIED" for v in rep.values()), not_verified=bad)))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

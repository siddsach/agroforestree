"""Generate release_docs/croissant.json (Croissant 1.0 core + minimal RAI) for the DMLR submission (T142 draft).

Usage: python3 make_croissant.py BUNDLE_DIR LOCK_JSON OUT_JSON
Hashes of public files come from the B028 inputs lock (verified against Source Cooperative); hashes of benchmark files
from the bundle's MANIFEST.csv. Every URL that does not exist yet is a PLACEHOLDER for the authors.
"""
import csv, json, sys
from pathlib import Path

SC = "https://data.source.coop/planet/agroforestry-tree-species-identification-india"
BUNDLE_URL = "https://PLACEHOLDER-benchmark-bundle-url"  # PLACEHOLDER: public URL of the B028 release bundle

CONTEXT = {
    "@language": "en", "@vocab": "https://schema.org/", "sc": "https://schema.org/", "cr": "http://mlcommons.org/croissant/",
    "rai": "http://mlcommons.org/croissant/RAI/", "dct": "http://purl.org/dc/terms/", "prov": "http://www.w3.org/ns/prov#",
    "citeAs": "cr:citeAs", "column": "cr:column", "conformsTo": "dct:conformsTo", "data": {"@id": "cr:data", "@type": "@json"},
    "dataType": {"@id": "cr:dataType", "@type": "@vocab"}, "examples": {"@id": "cr:examples", "@type": "@json"},
    "extract": "cr:extract", "field": "cr:field", "fileProperty": "cr:fileProperty", "fileObject": "cr:fileObject",
    "fileSet": "cr:fileSet", "format": "cr:format", "includes": "cr:includes", "isLiveDataset": "cr:isLiveDataset",
    "jsonPath": "cr:jsonPath", "key": "cr:key", "md5": "cr:md5", "parentField": "cr:parentField", "path": "cr:path",
    "recordSet": "cr:recordSet", "references": "cr:references", "regex": "cr:regex", "repeated": "cr:repeated",
    "replace": "cr:replace", "separator": "cr:separator", "source": "cr:source", "subField": "cr:subField",
    "transform": "cr:transform", "samplingRate": "cr:samplingRate", "equivalentProperty": "cr:equivalentProperty",
}


def fobj(id_, url, sha, fmt="text/csv", desc=""):
    d = {"@type": "cr:FileObject", "@id": id_, "name": id_, "contentUrl": url, "encodingFormat": fmt, "sha256": sha}
    if desc:
        d["description"] = desc
    return d


def fset(id_, url, includes, fmt, desc):
    return [{"@type": "cr:FileObject", "@id": id_ + "_root", "name": id_ + "_root", "contentUrl": url,
             "encodingFormat": "application/x-directory",
             "sha256": "PLACEHOLDER (directory; per-file hashes in the release manifests)"},
            {"@type": "cr:FileSet", "@id": id_, "name": id_, "containedIn": {"@id": id_ + "_root"}, "includes": includes,
             "encodingFormat": fmt, "description": desc}]


def field(rs, name, col, dtype, src, desc=""):
    f = {"@type": "cr:Field", "@id": f"{rs}/{name}", "name": name, "dataType": dtype,
         "source": {"fileObject": {"@id": src}, "extract": {"column": col}}}
    if desc:
        f["description"] = desc
    return f


def main():
    bundle, lock, out = Path(sys.argv[1]), json.load(open(sys.argv[2])), sys.argv[3]
    man = {r["path"]: r["sha256"] for r in csv.DictReader(open(bundle / "MANIFEST.csv")) if r["kind"] == "output"}
    L = lock["inputs"]
    dist = [
        fobj("tree_metadata", f"{SC}/tree_metadata.csv", L["sc_tree_metadata"]["sha256"], desc="One row per tree: detection geometry, GSV panorama id and geometry, species label, label status, modality flags."),
        fobj("publication_manifest", f"{SC}/manifest/publication_manifest_23156.csv", L["sc_publication_manifest"]["sha256"], desc="The 23,156 released examples with species and label provenance."),
        fobj("all_locations", f"{SC}/all_locations.csv", L["sc_all_locations"]["sha256"], desc="Sampled road locations with detection summaries."),
        fobj("gsv_pano_ids", f"{SC}/gsv_pano_ids.csv", L["sc_gsv_pano_ids"]["sha256"], desc="Tree to Street View panorama mapping (no images)."),
        fobj("sentinel_with_vectors", f"{SC}/species_classification_vectors_5full/metadata/sentinel_with_vectors.csv", L["sc_sentinel_with_vectors"]["sha256"]),
    ]
    dist += fset("skysat_crops", f"{SC}/skysat_crops/", "*.jpg", "image/jpeg", "One RGB SkySat crop per pixel, {pixel_id}_0.jpg (23,156).")
    for m in ("sentinel1", "sentinel2", "planetscope"):
        dist += fset(f"{m}_timeseries", f"{SC}/{m}_pixel_timeseries/pixel_data/", "*.csv", "text/csv", f"{m} per-pixel time series, one CSV per pixel (public release).")
    dist += [
        fobj("folds_10km", f"{BUNDLE_URL}/benchmark_splits/folds_10km.csv", "323260685a3bd19ba54e32f28a421f42d3b144c9ab5ea7bd75baa5bbd4c522d0",
             desc="Frozen benchmark folds: 10 km blocked spatial 5-fold CV with inner validation (B028)."),
        fobj("main_results_long", f"{BUNDLE_URL}/paper_items/2_main_modality_x_species_long.csv", man["paper_items/2_main_modality_x_species_long.csv"],
             desc="Benchmark results: per-species AP for every modality and fusion row (FINAL, 3 seeds)."),
        fobj("fewshot_curves", f"{BUNDLE_URL}/paper_items/3_fewshot_curves_per_species.csv", man["paper_items/3_fewshot_curves_per_species.csv"],
             desc="Benchmark results: per-species few-shot AP at k = 1/10/100 on 3 shot seeds plus the all-data point."),
    ]
    rs = [
        {"@type": "cr:RecordSet", "@id": "trees", "name": "trees", "key": {"@id": "trees/tree_id"}, "field": [
            field("trees", "tree_id", "tree_id", "sc:Text", "tree_metadata"),
            field("trees", "location_id", "location_id", "sc:Text", "tree_metadata"),
            field("trees", "state", "state", "sc:Text", "tree_metadata"),
            field("trees", "species_label", "species_label", "sc:Text", "tree_metadata", "Species annotated on street-level imagery."),
            field("trees", "label_status", "label_status", "sc:Text", "tree_metadata"),
            field("trees", "tree_lat", "tree_lat", "sc:Float", "tree_metadata"),
            field("trees", "tree_lon", "tree_lon", "sc:Float", "tree_metadata"),
            field("trees", "gsv_pano_id", "gsv_pano_id", "sc:Text", "tree_metadata"),
            field("trees", "tree_confidence", "tree_confidence", "sc:Float", "tree_metadata"),
        ]},
        {"@type": "cr:RecordSet", "@id": "publication_examples", "name": "publication_examples", "key": {"@id": "publication_examples/tree_id"}, "field": [
            field("publication_examples", "tree_id", "tree_id", "sc:Text", "publication_manifest"),
            field("publication_examples", "pixel_id", "pixel_id", "sc:Text", "publication_manifest"),
            field("publication_examples", "species_name", "species_name", "sc:Text", "publication_manifest"),
            field("publication_examples", "label_source", "label_source", "sc:Text", "publication_manifest"),
        ]},
        {"@type": "cr:RecordSet", "@id": "benchmark_folds", "name": "benchmark_folds", "key": {"@id": "benchmark_folds/pixel_id"}, "field": [
            field("benchmark_folds", "pixel_id", "pixel_id", "sc:Text", "folds_10km"),
            field("benchmark_folds", "loc_group", "loc_group", "sc:Text", "folds_10km", "Location group (atomic in CV)."),
            field("benchmark_folds", "region", "region", "sc:Text", "folds_10km"),
            field("benchmark_folds", "block", "block", "sc:Text", "folds_10km", "10 km UTM 43N block."),
            field("benchmark_folds", "fold", "fold", "sc:Integer", "folds_10km", "Outer test fold 0-4."),
        ] + [field("benchmark_folds", f"inner_{f}", f"inner_{f}", "sc:Integer", "folds_10km", f"Inner fold for outer fold {f} (0 = inner validation, -1 = outer test).") for f in range(5)]},
        {"@type": "cr:RecordSet", "@id": "main_results", "name": "main_results", "field": [
            field("main_results", "section", "section", "sc:Text", "main_results_long"),
            field("main_results", "system", "system", "sc:Text", "main_results_long"),
            field("main_results", "species", "species", "sc:Text", "main_results_long"),
            field("main_results", "positives", "positives", "sc:Integer", "main_results_long"),
            field("main_results", "ap", "ap", "sc:Float", "main_results_long", "Average precision of pooled out-of-fold predictions."),
        ]},
    ]
    doc = {
        "@context": CONTEXT, "@type": "sc:Dataset",
        "conformsTo": ["http://mlcommons.org/croissant/1.0", "http://mlcommons.org/croissant/RAI/1.0"],
        "name": "Agroforestry tree-species identification benchmark (India)",
        "description": ("Individual trees in Karnataka and Rajasthan (India) with species labels annotated on street-level imagery, "
                        "SkySat RGB crops, Sentinel-1/Sentinel-2/PlanetScope time series and Street View panorama ids, plus the "
                        "B028 benchmark: 17,671-pixel core-19 pool, frozen 10 km blocked spatial folds and results for single "
                        "modalities, fusion, few-shot learning, supersampling and pseudo-labels. Raw Street View images are not "
                        "redistributed. Version 1.0.0 = public data release of 2026-05-05 + B028 benchmark of 2026-10-29."),
        "url": "https://source.coop/planet/agroforestry-tree-species-identification-india",
        "sameAs": "PLACEHOLDER (DMLR reviewer URL / DOI)",
        "license": "https://creativecommons.org/licenses/by-nc/4.0/",
        "version": "1.0.0",  # benchmark version; public data release of 2026-05-05 + B028 benchmark of 2026-10-29
        "datePublished": "2026-05-05",
        "creator": [{"@type": "sc:Person", "name": "PLACEHOLDER (author list)"}],
        "citeAs": "PLACEHOLDER (BibTeX of the DMLR paper)",
        "keywords": ["tree species", "agroforestry", "India", "remote sensing", "street-level imagery", "Sentinel-2", "Sentinel-1",
                     "PlanetScope", "SkySat", "multimodal", "few-shot", "benchmark"],
        "isLiveDataset": False,
        "distribution": dist,
        "recordSet": rs,
        "rai:dataCollection": ("Road locations in Karnataka and Rajasthan districts were sampled (PLACEHOLDER: sampling design). Trees were "
                               "detected on SkySat RGB tiles with a Detectron2 detector (confidence >= 0.60), linked to one Google Street "
                               "View panorama per tree (camera heading and distance stored) and to the 10 m Sentinel-2 pixel containing "
                               "the tree. Satellite time series were exported for calendar years 2022-2023."),
        "rai:dataCollectionType": ["Manual Human Curator", "Software Collection", "Secondary Data analysis"],
        "rai:dataCollectionTimeframe": "PLACEHOLDER (Street View capture years); satellite data 2022-2023; annotation batches up to 2026-05",
        "rai:dataAnnotationProtocol": ("Species were annotated by people on the street-level image facing each tree; label_source records the "
                                       "batch (current_5full_release, fresh_cvat_20260504). PLACEHOLDER: guidelines, annotator expertise, "
                                       "agreement checks."),
        "rai:dataAnnotationPlatform": "CVAT for the fresh_cvat_20260504 batch; PLACEHOLDER for the earlier batch.",
        "rai:dataAnnotationAnalysis": ("Automatic audit of 17,941 trees: 116 location-id collisions (fixed in the benchmark re-export), 23% with "
                                       "at least one warning (nearer crown in view, low detector confidence), 1,733 crowns less than half inside "
                                       "the pixel; 12.2% of pool pixels show a SkySat tree whose species differs from the pixel label. Manual "
                                       "error rate: PLACEHOLDER."),
        "rai:dataPreprocessingProtocol": ("Sentinel-2: Earth Engine COPERNICUS/S2_SR_HARMONIZED, every acquisition 2022-2023, per-pixel Cloud "
                                          "Score+ (cs, cs_cdf), deterministic semi-monthly composites. Sentinel-1: Earth Engine COPERNICUS/S1_GRD "
                                          "2022-2023. PlanetScope: every PSScene 2022-2023 with UDM2 clear masks. Embeddings: AlphaEarth, Presto, "
                                          "TESSERA v1.0 (2024)."),
        "rai:dataUseCases": ["Benchmarking single-modality and multimodal tree-species classifiers under spatially blocked evaluation",
                             "Label-efficient (few-shot) learning and scaling studies for rare species",
                             "Designing sampling of rare species (supersampling) and pseudo-labelling from street-level models"],
        "rai:dataLimitations": ["Roadside sample of two Indian states; not representative of all trees or other regions.",
                                "Long-tailed: 12 of the 19 benchmark species have fewer than 500 examples; rare-species AP is low.",
                                "Labels come from street-level images; some trees are occluded or confused with neighbours (see audit).",
                                "Raw Street View images are not redistributed; reproducing image results needs a Google API key and panoramas may disappear.",
                                "CPU-trained neural baselines are bit-reproducible only at a fixed thread count (pooled AP varies by up to 0.014 across thread counts)."],
        "rai:dataBiases": ["Roadside sampling bias: only trees visible from roads covered by Street View are included.",
                           "Geographic and species imbalance (Rajasthan 66% of the pool; Azadirachta indica and Vachellia nilotica are 51% of core-19 labelled pixels).",
                           "Annotators label the tree visible in the street-level image, which can differ from the dominant tree in the satellite pixel."],
        "rai:personalSensitiveInformation": ["No names or personal identifiers.",
                                             "Precise coordinates of trees, many on private farmland or near homes.",
                                             "Street View imagery (not redistributed) can show people, vehicles and houses; Google blurs faces and plates."],
        "rai:dataSocialImpact": ("Species maps can support biodiversity monitoring, agroforestry extension and carbon programmes for smallholders. "
                                 "Risks: use for enforcement or land-tenure decisions about individual landowners, or over-confident maps of rare "
                                 "species; outputs should be validated locally and not used as the sole basis for decisions about people."),
        "rai:hasSyntheticData": False,
        "prov:wasDerivedFrom": [
            {"@type": "sc:Dataset", "name": "Google Street View (panorama ids only; imagery via the Google Maps Platform)"},
            {"@type": "sc:Dataset", "name": "Planet SkySat and PlanetScope imagery (Planet licence; PlanetScope re-export redistribution PLACEHOLDER)"},
            {"@type": "sc:Dataset", "name": "Copernicus Sentinel-1 GRD and Sentinel-2 L2A via Google Earth Engine, with Google Cloud Score+"},
            {"@type": "sc:Dataset", "name": "AlphaEarth satellite embeddings (Earth Engine), Presto weights, TESSERA v1.0 embeddings"},
            {"@type": "sc:Dataset", "name": "iNaturalist research-grade observations (curated core-19 snapshot, CC BY-NC; Zenodo DOI PLACEHOLDER)"}],
        "prov:wasGeneratedBy": [
            {"@type": "prov:Activity", "prov:label": "Collection", "description": "Tree detection on SkySat, Street View linking, pixel assignment."},
            {"@type": "prov:Activity", "prov:label": "Annotation", "description": "Human species annotation on street-level images."},
            {"@type": "prov:Activity", "prov:label": "Preprocessing", "description": "Earth Engine S2/S1 re-export with Cloud Score+, PlanetScope re-export, embeddings, fold construction (code in the repository)."}],
        "rai:dataReleaseMaintenancePlan": "Versioned releases with change notes, updated manifests and Croissant files; contact PLACEHOLDER.",
    }
    json.dump(doc, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()

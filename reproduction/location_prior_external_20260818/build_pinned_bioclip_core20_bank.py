#!/usr/bin/env python3
"""Build one immutable visual-core20 BioCLIP-2 text bank from pinned local bytes."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch


BIOCLIP_REVISION = "2957b322090f9cb17ae72c71981c7218a28d81e0"
CORE20 = [
    (2, "Aegle marmelos"), (3, "Ailanthus excelsa"), (9, "Areca catechu"),
    (13, "Azadirachta indica"), (28, "Cocos nucifera"), (30, "Dalbergia sissoo"),
    (32, "Eucalyptus tereticornis"), (34, "Ficus benghalensis"), (37, "Ficus religiosa"),
    (48, "Mangifera indica"), (54, "Morus alba"), (66, "Pongamia pinnata"),
    (67, "Prosopis cineraria"), (69, "Prosopis juliflora"), (76, "Samanea saman"),
    (78, "Saraca asoca"), (87, "Tamarindus indica"), (89, "Tectona grandis"),
    (95, "Vachellia nilotica"), (97, "Ziziphus jujuba"),
]


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.report.exists():
        raise FileExistsError("create-only BioCLIP bank/report destination already exists")
    config_path = args.snapshot / "open_clip_config.json"
    weights_path = args.snapshot / "open_clip_model.safetensors"
    config = json.loads(config_path.read_text(encoding="utf-8"))

    import open_clip
    import open_clip.factory

    model_name = "bioclip2_pinned_2957b322"
    open_clip.factory._MODEL_CONFIGS[model_name] = config["model_cfg"]
    model = open_clip.create_model(
        model_name, pretrained=str(weights_path), device="cpu", require_pretrained=True
    ).eval()
    tokenizer = open_clip.get_tokenizer(model_name)
    names = [name for _, name in CORE20]
    with torch.no_grad():
        embeddings = model.encode_text(tokenizer(names)).float()
        embeddings = torch.nn.functional.normalize(embeddings, dim=1).cpu().numpy().astype(np.float32)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as handle:
        np.savez(
            handle,
            species_ids=np.asarray([species_id for species_id, _ in CORE20], dtype=np.int64),
            species_names=np.asarray(names, dtype="U32"),
            embeddings=embeddings,
            source_model=np.asarray(["imageomics/bioclip-2"], dtype="U32"),
            source_revision=np.asarray([BIOCLIP_REVISION], dtype="U40"),
        )
    report = {
        "status": "PASS",
        "source": "imageomics/bioclip-2",
        "source_revision": BIOCLIP_REVISION,
        "config_sha256": sha256_file(config_path),
        "weights_sha256": sha256_file(weights_path),
        "visual_estimand": "core20_immutable_endpoint_bank",
        "location_prior_estimand": "core19_runtime_selection_excludes_species_id_78",
        "species_ids": [species_id for species_id, _ in CORE20],
        "embedding_shape": list(embeddings.shape),
        "output": str(args.output),
        "output_size": args.output.stat().st_size,
        "output_sha256": sha256_file(args.output),
        "network_used_during_bank_build": False,
        "overwrite_or_delete": False,
    }
    with args.report.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

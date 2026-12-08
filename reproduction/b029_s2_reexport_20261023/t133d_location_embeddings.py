"""B029 T133d D8(v): frozen location embeddings for the seed-42 train+val pixels (manifest lat/lon; no test pixels).

Usage: t133d_location_embeddings.py OUT_DIR
sinr_ext_emb.npz     256-d penultimate features (after the residual blocks, before the core19 head) of the B026
                     sinr_coordinate external_adapt checkpoint epoch 3 = the initial checkpoint of the external_frozen
                     route (trained on the external iNaturalist occurrences only, never on our target labels).
satclip_emb.npz      the frozen pinned SatCLIP-ViT16-L10 location encoder output (B026 dependency pins).
Both: pixel_ids, xgb = (N, D), series = (N, 1, D).
"""
import hashlib, json, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import t133d_common as C

LP = "/scratch/groups/dlobell/siddsach/agroforestree_experiments/SpeciesMapping/reproduction/location_prior_external_20260818"
sys.path.insert(0, LP)
from location_prior_models import SINRCoordinateModel, load_satclip_encoder  # noqa: E402

CKPT = ("/scratch/groups/dlobell/siddsach/data/agroforestree_outputs/location_prior_external_20260818/runs/b026_core19_v1/"
        "sinr_coordinate/external_adapt/checkpoint_epoch_0003.pt")


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    d = __import__("pandas").concat([C.split("train"), C.split("val")], ignore_index=True)
    ll = torch.tensor(np.column_stack([d.latitude.values, d.longitude.values]), dtype=torch.float64)
    pid = d.pixel_id.values
    meta = {}
    sd = torch.load(CKPT, map_location="cpu")["model_state"]
    width = sd["input.weight"].shape[0]
    blocks = len({k.split(".")[1] for k in sd if k.startswith("residual.")})
    in_dim = sd["input.weight"].shape[1]
    levels = None
    for L in range(1, 64):
        m = SINRCoordinateModel(classes=sd["head.weight"].shape[0], levels=L, width=width, blocks=blocks)
        if m.coordinate_encoding.output_dim == in_dim:
            levels = L
            break
    m.load_state_dict(sd)
    m.eval()
    with torch.no_grad():
        h = m.residual(torch.nn.functional.gelu(m.input(m.coordinate_encoding(ll.float())))).numpy()
        # sanity: head on these features = the model's own forward
        assert np.allclose(m.head(torch.tensor(h)).numpy(), m(ll).numpy(), atol=1e-5)
    np.savez_compressed(f"{out}/sinr_ext_emb.npz", pixel_ids=pid, xgb=h.astype(np.float32), series=h[:, None].astype(np.float32))
    meta["sinr_ext"] = dict(checkpoint=CKPT, sha256=hashlib.sha256(open(CKPT, "rb").read()).hexdigest(), levels=levels,
                            width=int(width), blocks=blocks, dim=int(h.shape[1]))
    pins = json.load(open(f"{LP}/dependency_pins.json"))["satclip"]
    # pinned checkpoint path's HF cache blobs are gone; same file re-downloaded at the pinned revision into t133d/deps,
    # accepted only if size and SHA256 equal the pins
    ck = f"{C.DATA}/t133d/deps/satclip-vit16-l10.ckpt"
    assert os.path.getsize(ck) == pins["checkpoint_size"]
    assert hashlib.sha256(open(ck, "rb").read()).hexdigest() == pins["checkpoint_sha256"]
    enc = load_satclip_encoder(os.path.join(pins["local_repo"], "satclip"), ck, "cpu")
    with torch.no_grad():
        # SatCLIP expects (lon, lat)
        z = torch.cat([enc(ll[i:i + 2048][:, [1, 0]]).float() for i in range(0, len(ll), 2048)]).numpy()
    np.savez_compressed(f"{out}/satclip_emb.npz", pixel_ids=pid, xgb=z.astype(np.float32), series=z[:, None].astype(np.float32))
    meta["satclip"] = dict(pins, used_checkpoint=ck, dim=int(z.shape[1]))
    json.dump(meta, open(f"{out}/location_embeddings_meta.json", "w"), indent=1)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()

"""B029 T133d shared helpers: seed-42 spatial1km train/val (test never loaded), core19 labels, regions, location
groups, coordinate features, metrics and location-cluster bootstrap.

Location group (D1 and bootstrap clusters): pixels with the same street-view stop (pixel_id without its last token)
whose centres lie within 150 m of each other (single linkage). The distance check splits the reused location_ids found
in T129 (same id, different places).
"""
import os

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

# B028 (2026-10-27): roots overridable from the environment so the release pipeline can point at a verified input
# root and a fresh attempt directory; the defaults are the B029 Sherlock paths, unchanged.
MAN = os.environ.get("B029_MANIFESTS", "/scratch/groups/dlobell/siddsach/data/speciesmapping_location_prior_20260818/manifests")
DATA = os.environ.get("B029_DATA", "/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023")
SINR_VAL = ("/scratch/groups/dlobell/siddsach/data/agroforestree_outputs/location_prior_external_20260818/results/"
            "b026_core19_fusion_v1/sinr_coordinate/target_only/seed42/val_predictions.csv")
LINK_M = 150.0


def labels():
    return pd.read_csv(f"{MAN}/label_mapping.csv")  # core19 class order of B026/B027


def location_groups(df):
    stop = df.pixel_id.str.rsplit("_", n=1).str[0]
    out = np.empty(len(df), dtype=object)
    lat, lon = df.latitude.values, df.longitude.values
    for key, idx in pd.Series(np.arange(len(df))).groupby(stop.values):
        idx = idx.values
        comp = -np.ones(len(idx), int)
        c = 0
        for s in range(len(idx)):
            if comp[s] >= 0:
                continue
            comp[s], stack = c, [s]
            while stack:
                k = stack.pop()
                dy = (lat[idx] - lat[idx[k]]) * 111320.0
                dx = (lon[idx] - lon[idx[k]]) * 111320.0 * np.cos(np.radians(lat[idx[k]]))
                for m in np.where((np.hypot(dx, dy) <= LINK_M) & (comp < 0))[0]:
                    comp[m] = c
                    stack.append(m)
            c += 1
        for k, i in enumerate(idx):
            out[i] = f"{key}#{comp[k]}"
    return out


def split(name, seed=42):
    assert name in ("train", "val"), "T133d is validation-only: test rows are never loaded"
    d = pd.read_csv(f"{MAN}/target_seed{seed}_{name}.csv")
    assert d.pixel_id.is_unique
    d["region"] = np.where(d.latitude < 20.0, "Karnataka", "Rajasthan")
    d["loc_group"] = location_groups(d)
    return d.reset_index(drop=True)


def Y(d, lab=None):
    lab = labels() if lab is None else lab
    return np.stack([(d.observed_species_id.values == s).astype(int) for s in lab.dataset_species_id], 1)


def coord_features(d):
    """Coordinates-only inputs: lat, lon and two rotations (lets trees split diagonally)."""
    la, lo = d.latitude.values, d.longitude.values
    return np.column_stack([la, lo, la + lo, la - lo]).astype(np.float32)


def npz_features(path, pids, key="xgb"):
    z = np.load(path, allow_pickle=True)
    row = {str(p): i for i, p in enumerate(z["pixel_ids"])}
    miss = [p for p in pids if p not in row]
    assert not miss, f"{len(miss)} pixels missing from {path}"
    return z[key][[row[p] for p in pids]]


def fast_ap(y, s):
    """Exact sklearn average_precision_score (step-wise, ties grouped at distinct thresholds), vectorized."""
    o = np.argsort(-s, kind="mergesort")
    y, s = y[o], s[o]
    last = np.r_[np.where(np.diff(s) != 0)[0], len(s) - 1]
    tp = np.cumsum(y)[last]
    fp = (last + 1) - tp
    P = tp[-1]
    if P == 0:
        return np.nan
    prec, rec = tp / (tp + fp), tp / P
    return float(np.sum(np.diff(np.r_[0, rec]) * prec))


def macro_ap(y, p, min_pos=1):
    aps = [fast_ap(y[:, k], p[:, k]) for k in range(y.shape[1]) if y[:, k].sum() >= min_pos]
    return float(np.mean(aps)) if aps else np.nan, len(aps)


def per_species_ap(y, p):
    return np.array([average_precision_score(y[:, k], p[:, k]) if y[:, k].sum() else np.nan for k in range(y.shape[1])])


def cluster_bootstrap_delta(y, pa, pb, groups, n_boot=1000, seed=0, min_pos=1):
    """Macro AP(pa) - macro AP(pb) on identical rows; CI by resampling location groups with replacement.
    Species are those with >= min_pos positives in the full sample (fixed across replicates; a replicate where a
    species has no positive drops it from that replicate's mean)."""
    keep = np.where(y.sum(0) >= min_pos)[0]
    y, pa, pb = y[:, keep], pa[:, keep], pb[:, keep]
    a, _ = macro_ap(y, pa)
    b, _ = macro_ap(y, pb)
    g = pd.factorize(groups)[0]
    members = pd.Series(np.arange(len(g))).groupby(g).apply(lambda s: s.values).tolist()
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(members), len(members))
        idx = np.concatenate([members[i] for i in pick])
        ya = y[idx]
        ok = ya.sum(0) > 0
        da = [fast_ap(ya[:, k], pa[idx, k]) - fast_ap(ya[:, k], pb[idx, k])
              for k in np.where(ok)[0]]
        deltas.append(np.mean(da))
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return dict(ap_a=a, ap_b=b, delta=a - b, ci_lo=float(lo), ci_hi=float(hi), n_rows=len(y), n_species=len(keep),
                n_groups=len(members))


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def crossfit_late_fusion(y, p_img, p_loc, groups, weights=np.round(np.arange(0, 1.0001, 0.05), 2), seed=0):
    """Convex logit mixture sigmoid(w*logit(p_img) + (1-w)*logit(p_loc)) with one scalar w (as B027), chosen by macro
    AP on one half of the validation location groups and applied to the other half (2-fold cross-fit), so the
    fused score is never tuned on the rows it is scored on. Returns fused probabilities and the chosen weights."""
    g = pd.factorize(groups)[0]
    rng = np.random.default_rng(seed)
    fold_of_group = rng.permutation(g.max() + 1) % 2
    fold = fold_of_group[g]
    fused = np.zeros_like(p_img)
    chosen = []
    for f in (0, 1):
        tune, apply = fold != f, fold == f
        best = max(weights, key=lambda w: macro_ap(y[tune], 1 / (1 + np.exp(-(w * logit(p_img[tune]) + (1 - w) * logit(p_loc[tune])))))[0])
        fused[apply] = 1 / (1 + np.exp(-(best * logit(p_img[apply]) + (1 - best) * logit(p_loc[apply]))))
        chosen.append(float(best))
    return fused, chosen


def within_location_pairs(y_species, scores, groups, observed, pos_mask=None):
    """D1. For species k: pairs (i, j) in the same location group with observed[i] == species k and observed[j] != k.
    Returns per-group-per-species wins (p_i > p_j, ties 0.5) and pair counts: arrays (n_groups, K). pos_mask (bool per
    row) restricts the positive member i of each pair (D2 strata)."""
    g = pd.factorize(groups)[0]
    G, K = g.max() + 1, y_species.shape[1]
    wins, n = np.zeros((G, K)), np.zeros((G, K))
    order = np.argsort(g, kind="stable")
    bounds = np.r_[0, np.cumsum(np.bincount(g, minlength=G))]
    for gi in range(G):
        idx = order[bounds[gi]:bounds[gi + 1]]
        if len(idx) < 2 or len(set(observed[idx])) < 2:
            continue
        for k in range(K):
            pos = idx[(y_species[idx, k] == 1) & (True if pos_mask is None else pos_mask[idx])]
            neg = idx[y_species[idx, k] == 0]
            if len(pos) == 0 or len(neg) == 0:
                continue
            d = scores[pos, k][:, None] - scores[neg, k][None, :]
            wins[gi, k] = (d > 0).sum() + 0.5 * (d == 0).sum()
            n[gi, k] = d.size
    return wins, n


def within_location_auc(wins, n, min_pairs=10, min_groups=5, n_boot=1000, seed=0):
    """Pooled within-location AUC per species and macro (species with >= min_pairs pairs in >= min_groups groups);
    bootstrap CI over location groups that contribute pairs."""
    ng = (n > 0).sum(0)
    keep = np.where((n.sum(0) >= min_pairs) & (ng >= min_groups))[0]
    auc = wins.sum(0) / np.maximum(n.sum(0), 1)
    active = np.where(n[:, keep].sum(1) > 0)[0]
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        pick = active[rng.integers(0, len(active), len(active))]
        w, c = wins[pick][:, keep].sum(0), n[pick][:, keep].sum(0)
        boots.append(np.nanmean(np.where(c > 0, w / np.maximum(c, 1), np.nan)))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return dict(macro_auc=float(auc[keep].mean()), ci_lo=float(lo), ci_hi=float(hi), n_species=len(keep),
                n_groups=len(active), n_pairs=int(n[:, keep].sum())), auc, keep


def inner_es_split(tr, frac=0.15, seed=0, block_km=1.0):
    """Validation-free early-stopping split: hold out `frac` of the TRAIN rows grouped by block_km grid cells (like the
    spatial1km split), so model selection never sees validation rows. Returns (fit_idx, es_idx)."""
    from sklearn.model_selection import GroupShuffleSplit
    lat, lon = tr.latitude.values, tr.longitude.values
    ky = np.floor(lat * 111.32 / block_km).astype(int)
    kx = np.floor(lon * 111.32 * np.cos(np.radians(lat)) / block_km).astype(int)
    g = np.char.add(np.char.add(ky.astype(str), "_"), kx.astype(str))
    return next(GroupShuffleSplit(1, test_size=frac, random_state=seed).split(np.zeros(len(tr)), groups=g))

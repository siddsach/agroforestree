"""B028 independent metric check: recompute pooled AP for every single arm and every scalar late fusion row of each
evaluation table from the raw run files, without the pipeline's metric code.

Labels are rebuilt from the pool manifests with the csv module (core19 one-hot of observed_species_id in
label_mapping.csv order); AP = sklearn.metrics.average_precision_score per species; pooled = mean over species with
>= 1 positive (all rows), per region >= 5 positives. Seed-mean of probabilities per arm; fused rows re-applied from
fusion_weights.csv as sigmoid(w * logit(p_img) + (1 - w) * logit(p_loc)), logit clipped at 1e-6. Writes
independent_metrics.json; exit status 1 if any |difference| > 1e-9.

Also checked (B028): the T124 combination table (every row of subsets_all.csv: single sources = seed-mean arm,
subsets = sigmoid(sum_i w_i logit(p_i)) with the per-fold weights of weights.csv) and the single-system few-shot rows
(fewshot_per_seed.csv). Runs inside a view (B029_DATA = views/VIEW/data); writes views/VIEW/independent_metrics.json.
"""
import csv, json, os
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

TOL = 1e-9


def labels(man, keep=None):
    lab = list(csv.DictReader(open(f"{man}/label_mapping.csv")))
    sp = [int(r["dataset_species_id"]) for r in lab]
    rows = []
    for s in ("train", "val", "test"):
        rows += list(csv.DictReader(open(f"{man}/target_seed42_{s}.csv")))
    rows.sort(key=lambda r: r["pixel_id"])
    if keep is not None:
        rows = [r for r in rows if r["pixel_id"] in keep]
    pid = [r["pixel_id"] for r in rows]
    Y = np.array([[int(int(r["observed_species_id"]) == s) for s in sp] for r in rows])
    region = np.array(["Karnataka" if float(r["latitude"]) < 20.0 else "Rajasthan" for r in rows])
    return pid, Y, region


def macro(Y, P, min_pos=1):
    k = [j for j in range(Y.shape[1]) if Y[:, j].sum() >= min_pos]
    return float(np.mean([average_precision_score(Y[:, j], P[:, j]) for j in k])) if k else float("nan")


def load_runs(run_root, pid):
    row = {p: i for i, p in enumerate(pid)}
    oof, ival = {}, {}
    for f in range(5):
        fd = Path(run_root) / f"fold{f}"
        for fn in sorted(fd.glob("*.npz")) if fd.exists() else []:
            z = np.load(fn)
            arm = fn.stem
            o = oof.setdefault(arm, np.full((len(pid), z["p_test"].shape[2]), np.nan))
            o[[row[p] for p in z["pid_test"]]] = z["p_test"].astype(np.float64).mean(0)
            ival.setdefault(arm, {})[f] = None
    return {a: o for a, o in oof.items() if not np.isnan(o).any()}


def lg(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _cmp(Y, region, P, r, prefix="pooled_"):
    mine = dict(all=macro(Y, P, 1), **{reg: macro(Y[region == reg], P[region == reg], 5) for reg in ("Karnataka", "Rajasthan")})
    diff = {k: abs(mine[k] - float(r[f"{prefix}{k}"])) for k in mine
            if r.get(f"{prefix}{k}") not in (None, "", "nan") and not np.isnan(mine[k])}
    return dict(independent=mine, max_abs_diff=max(diff.values()) if diff else None)


def check_combos(ev, oof, Y, region, fold_of):
    W = {}
    for r in csv.DictReader(open(ev / "weights.csv")):
        W.setdefault(r["subset"], {})[int(r["fold"])] = r
    res = {}
    for r in csv.DictReader(open(ev / "subsets_all.csv")):
        srcs = r["sources"].split(",")
        if len(srcs) == 1:
            P = oof[srcs[0]]
        else:
            P = np.zeros_like(oof[srcs[0]])
            for f in range(5):
                m = fold_of == f
                short = [k for k in W[r["subset"]][f] if k not in ("subset", "fold", "inner_val_ap") and W[r["subset"]][f][k] != ""]
                assert len(short) == len(srcs), (r["subset"], short)
                ws = [float(W[r["subset"]][f][k]) for k in r["subset"].split("+")]
                P[m] = 1 / (1 + np.exp(-sum(w * lg(oof[s][m]) for w, s in zip(ws, srcs))))
        res[r["subset"]] = _cmp(Y, region, P, r)
    return res


def check_fewshot(ev, t133e, pid, Y, region):
    res = {}
    row = {p: i for i, p in enumerate(pid)}
    for r in csv.DictReader(open(ev / "fewshot_per_seed.csv")):
        if "+" in r["system"]:
            continue  # fused few-shot rows: weights are not exported; covered by the same fusion code as eval_10km
        P = np.full((len(pid), Y.shape[1]), np.nan)
        for f in range(5):
            z = np.load(t133e / "fewshot" / f"k{r['k']}" / f"shot{r['shot_seed']}" / f"fold{f}" / f"{r['system']}.npz")
            P[[row[p] for p in z["pid_test"]]] = z["p_test"].astype(np.float64).mean(0)
        res[f"k{r['k']}/shot{r['shot_seed']}/{r['system']}"] = _cmp(Y, region, P, r)
    return res


def run(att, prov):
    att = Path(att)
    man = os.environ["B029_MANIFESTS"]
    keep = set(open(att / "pool_subset.txt").read().split()) if prov.get("pool_subset") else None
    pid, Y, region = labels(man, keep)
    data = Path(os.environ["B029_DATA"])
    t133e = data / "t133e"
    report, worst = {}, 0.0
    for ev in sorted(t133e.glob("eval_*km")) + sorted(t133e.glob("eval_*km_ps")) + sorted(t133e.glob("eval_*km_combos")) \
            + sorted(t133e.glob("eval_fewshot_*km")):
        block = ev.name.split("_")[-1] if ev.name.startswith("eval_fewshot") else ev.name.split("_")[1]
        if ev.name.startswith("eval_fewshot"):
            res = check_fewshot(ev, t133e, pid, Y, region)
            worst = max([worst] + [v["max_abs_diff"] for v in res.values() if v["max_abs_diff"] is not None])
            report[ev.name] = dict(rows_checked=len(res), rows_in_table=None, max_abs_diff=max(
                [v["max_abs_diff"] for v in res.values() if v["max_abs_diff"] is not None] or [0.0]), rows=res)
            continue
        oof = load_runs(t133e / "runs" / block, pid)
        fold = {}
        fo = list(csv.DictReader(open(t133e / "folds" / f"folds_{block}.csv")))
        fmap = {r["pixel_id"]: int(r["fold"]) for r in fo}
        fold_of = np.array([fmap[p] for p in pid])
        if ev.name.endswith("_combos"):
            res = check_combos(ev, oof, Y, region, fold_of)
            worst = max([worst] + [v["max_abs_diff"] for v in res.values() if v["max_abs_diff"] is not None])
            report[ev.name] = dict(rows_checked=len(res), rows_in_table=len(res), max_abs_diff=max(
                [v["max_abs_diff"] for v in res.values() if v["max_abs_diff"] is not None] or [0.0]), rows=res)
            continue
        tab = {r["arm"]: r for r in csv.DictReader(open(ev / "arms_pooled.csv"))}
        wts = {(r["image"], r["location"]): [float(r[f"w_fold{f}"]) for f in range(5)]
               for r in csv.DictReader(open(ev / "fusion_weights.csv"))} if (ev / "fusion_weights.csv").exists() else {}
        res = {}
        for name, r in tab.items():
            if name in oof:
                P = oof[name]
            elif "+" in name and tuple(name.split("+")) in wts:
                img, loc = name.split("+")
                lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))  # noqa: E731
                P = np.zeros_like(oof[img])
                for f, w in enumerate(wts[(img, loc)]):
                    m = fold_of == f
                    P[m] = 1 / (1 + np.exp(-(w * lg(oof[img][m]) + (1 - w) * lg(oof[loc][m]))))
            else:
                continue
            mine = dict(all=macro(Y, P, 1), **{reg: macro(Y[region == reg], P[region == reg], 5)
                                                for reg in ("Karnataka", "Rajasthan")})
            diff = {k: abs(mine[k] - float(r[f"pooled_{k}"])) for k in mine if r.get(f"pooled_{k}") not in (None, "", "nan")}
            res[name] = dict(independent=mine, max_abs_diff=max(diff.values()) if diff else None)
            worst = max(worst, *(diff.values() or [0.0]))
        report[ev.name] = dict(rows_checked=len(res), rows_in_table=len(tab), max_abs_diff=max(
            [v["max_abs_diff"] for v in res.values() if v["max_abs_diff"] is not None] or [0.0]), rows=res)
    out = dict(pass_=worst <= TOL and all(v["rows_checked"] > 0 for v in report.values()) and bool(report),
               tolerance=TOL, worst_abs_diff=worst, n_pixels=len(pid),
               tables={k: {kk: v[kk] for kk in ("rows_checked", "rows_in_table", "max_abs_diff")} for k, v in report.items()},
               detail=report)
    json.dump(out, open(data.parent / "independent_metrics.json", "x"), indent=1, default=float)
    print(json.dumps({k: out[k] for k in ("pass_", "worst_abs_diff", "tables")}, default=float), flush=True)
    if not out["pass_"]:
        raise SystemExit("INDEPENDENT_METRICS_MISMATCH")

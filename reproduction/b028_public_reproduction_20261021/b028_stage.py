"""B028 stage runner: executes one pipeline stage inside a job, from the attempt's immutable code snapshot.

Usage: b028_stage.py ATTEMPT_DIR STAGE [args...]
  verify_inputs                      re-hash every locked input under the input root (acquire.py verify)
  features                           S2 f4 (deterministic ties), S1 and PlanetScope semi-monthly features; array-equality
                                     check against the B029 features pinned in the release contract
  folds                              regenerate T133e fold files (must equal the contract SHA256s) and write the
                                     attempt's frozen_config.json
  embed_t136                         external location embeddings / frozen priors (T136 embed)
  task cpu|gpu PHASE ELEMENT        array element of a phase (tasks.py): trains every unit of that element, one seed
                                     per unit, into data/t133e/runs_seed{S}/ (few-shot: data/t133e/fewshot/k/shot/)
  collect VIEW                       build views/VIEW/data: runs/ = the view's seeds stacked per (arm, fold) after an
                                     identity check; few-shot = the view's shot seeds; everything else linked
  eval NAME                          (inside a view, B028_VIEW) eval_10km | eval_1km | eval_5km | eval_15km | combos |
                                     t136 | fewshot
  independent                        (inside a view) recompute every table's AP from raw predictions

The attempt's provenance.json fixes roots, mode, seeds and the pool subset (smoke). Environment variables are set
before any B029 module is imported, so every B029 path resolves inside the attempt (data/) or the verified input root.
"""
import json, os, subprocess, sys, time
from pathlib import Path

ATT = Path(sys.argv[1]).resolve()
STAGE = sys.argv[2]
ARGS = sys.argv[3:]
PROV = json.load(open(ATT / "provenance.json"))
CODE = ATT / "code"
B028 = CODE / "reproduction" / "b028_public_reproduction_20261021"
B029 = CODE / "reproduction" / "b029_s2_reexport_20261023"
LP = CODE / "reproduction" / "location_prior_external_20260818"
IN = Path(PROV["input_root"])
VIEW = os.environ.get("B028_VIEW")  # PRELIMINARY (prelim_s42) or FINAL view; training stages run without one
DATA = ATT / "views" / VIEW / "data" if VIEW else ATT / "data"
os.environ["B029_DATA"] = str(DATA)
os.environ["B029_MANIFESTS"] = str(IN / "pool" / "manifests")
os.environ["B026_RUNS"] = str(IN / "deps" / "b026_runs")
os.environ["B028_DEPS"] = str(IN / "deps" / "location_prior_dependencies")
for p in (B028, B029, LP):
    sys.path.insert(0, str(p))
import b028_common as B  # noqa: E402
import t133d_common as C  # noqa: E402
import t133e_cv as E  # noqa: E402

SEEDS = PROV["seeds"]
N_BOOT = PROV["n_boot"]
THREADS = int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))


def subset_pool():
    """Smoke mode: restrict the pool to the declared subset (whole location groups)."""
    full = E._b028_full_pool()
    keep = set(open(ATT / "pool_subset.txt").read().split())
    return full[full.pixel_id.isin(keep)].reset_index(drop=True)


if PROV.get("pool_subset"):
    E._b028_full_pool = E.pool
    E.pool = subset_pool

# P1 frozen-embedding arms (declared before running): the ae_xgb recipe on Presto / TESSERA embeddings
E.FEATS["presto"] = f"{E.OUT}/features_presto/presto_2022_2023.npz"
E.FEATS["tessera"] = f"{E.OUT}/tessera_v1.0_2024_pool.npz"
E.ARMS["presto_xgb"] = ("xgb", ["presto"], False)
E.ARMS["tessera_xgb"] = ("xgb", ["tessera"], False)
LORA = {"gsv_lora": "gsv", "skysat_lora": "skysat"}


def log(**kw):
    kw.update(stage=STAGE, utc=B.utc(), job=os.environ.get("SLURM_JOB_ID"), task=os.environ.get("SLURM_ARRAY_TASK_ID"))
    with open(ATT / "stage_log.jsonl", "a") as f:
        f.write(json.dumps(kw, default=str) + "\n")
    print(json.dumps(kw, default=str), flush=True)


def features():
    import numpy as np
    import pandas as pd
    from multiprocessing import Pool
    import t133_featurize as F
    data, out = ATT / "data", ATT / "data" / "t133e"
    man = os.environ["B029_MANIFESTS"]
    t0 = time.time()
    # S2 f4: the B029 featurizer's own functions, f4 only (f1-f3 are not release inputs)
    F.DATA, F.DETERMINISTIC_TIES = str(data), True
    pids = pd.concat([pd.read_csv(f"{man}/target_seed42_{s}.csv", usecols=["pixel_id"]) for s in ("train", "val", "test")]
                     ).pixel_id.drop_duplicates().tolist()
    fr = F.ee_frames(pids, "t129e/release_s2/s2_ee_rows.parquet")
    assert all(p in fr for p in pids), "pool pixels without EE S2 rows"
    with Pool(THREADS) as pool:
        res = pool.map(F.new_features, [(p, fr[p]) for p in pids], chunksize=32)
    assert [r[0] for r in res] == pids
    S = np.stack([r[1]["f4_semimonth"] for r in res]).astype(np.float32)
    (out / "features").mkdir(parents=True)
    np.savez_compressed(out / "features" / "f4_semimonth.npz", pixel_ids=np.array(pids), series=S,
                        xgb=S.reshape(len(pids), -1))
    pd.DataFrame([r[2] for r in res]).to_csv(out / "features" / "pixel_stats.csv", index=False)
    log(step="s2_f4", seconds=round(time.time() - t0))
    py = sys.executable
    subprocess.run([py, str(B029 / "t133e_featurize_s1.py"), str(data), man, str(out / "features_s1"),
                    "--workers", str(THREADS)], check=True)
    log(step="s1", seconds=round(time.time() - t0))
    subprocess.run([py, str(B029 / "t133e_featurize_ps.py"), str(data / "t131c_planetscope" / "full"), man,
                    str(out / "features_ps"), "--extra-rows", str(data / "t131c_planetscope" / "pilot" / "rows"),
                    "--workers", str(THREADS)], check=True)
    log(step="ps", seconds=round(time.time() - t0))
    # determinism gate: arrays equal the B029 features the contract pins (file bytes are also compared)
    contract = json.load(open(B028 / "release_contract.json"))
    ref_root = Path(PROV["reference_b029_data"]) / "t133e"
    rep = {}
    for k, v in contract["features"].items():
        if k == "ae":
            continue  # AlphaEarth is an input file (Earth Engine), not regenerated here
        new, ref = out / v["file"], ref_root / v["file"]
        a, b = np.load(new, allow_pickle=True), np.load(ref, allow_pickle=True)
        same_ids = (a["pixel_ids"].astype(str) == b["pixel_ids"].astype(str)).all()
        diff = float(np.nanmax(np.abs(a["series"] - b["series"]))) if same_ids else None
        nan_same = bool((np.isnan(a["series"]) == np.isnan(b["series"])).all()) if same_ids else False
        rep[k] = dict(file=v["file"], same_pixel_order=bool(same_ids), max_abs_diff=diff, nan_pattern_equal=nan_same,
                      file_sha256=B.sha256_file(new), file_sha256_equal=B.sha256_file(new) == v["sha256"])
    ok = all(r["same_pixel_order"] and r["max_abs_diff"] == 0.0 and r["nan_pattern_equal"] for r in rep.values())
    B.write_json_exclusive(out / "features_check.json", dict(pass_=ok, features=rep))
    log(step="check", pass_=ok, report=rep)
    if not ok:
        sys.exit("FEATURE_DETERMINISM_FAILED")


def folds():
    out = ATT / "data" / "t133e"
    blocks = [10, 1, 5, 15]
    E.folds(blocks) if not PROV.get("pool_subset") else _folds_full(blocks)
    contract = json.load(open(B028 / "release_contract.json"))
    want = contract["protocol"]["fold_files_sha256"]
    got = {f"folds_{b:g}km.csv": E.sha256(f"{out}/folds/folds_{b:g}km.csv") for b in blocks}
    ok = got == want
    fz = json.load(open(Path(PROV["reference_b029_data"]) / "t133e" / "frozen_config.json"))
    fz.update(frozen_utc=B.utc(), code_commit=PROV["commit"], protocol="B028 release contract (T133e)",
              folds=got, b028_attempt=str(ATT), features={k: dict(path=str(out / v["file"]), sha256=B.sha256_file(out / v["file"]))
                                                           for k, v in contract["features"].items() if (out / v["file"]).exists()},
              manifests={s: E.sha256(f"{C.MAN}/target_seed42_{s}.csv") for s in ("train", "val", "test")})
    B.write_json_exclusive(out / "frozen_config.json", fz)
    log(step="folds", pass_=ok, got=got)
    if not ok:
        sys.exit("FOLD_HASH_DRIFT")


def _folds_full(blocks):
    """Folds are always built on the full pool (smoke subsets only restrict training/evaluation rows)."""
    sub = E.pool
    E.pool = E._b028_full_pool
    try:
        E.folds(blocks)
    finally:
        E.pool = sub


def train(block, fold, arms, runner, seed):
    """One seed into data/t133e/runs_seed{seed}/ (merged per view by `collect`)."""
    block, fold = float(block), int(fold)
    sub = f"runs_seed{seed}"
    os.environ["B028_RUNS_SUBDIR"] = sub
    t0 = time.time()
    if runner == "t136":
        import t136_location_sources as T
        assert block == 10
        T.train(fold, arms, [seed])
    elif runner == "lora":
        import lora_arm
        for arm in arms:
            lora_arm.run(LORA[arm], block, fold, [seed], E, C, str(IN), str(IN / "deps"))
    else:
        E.train(block, fold, arms, [seed])
    # identity check of every output (not just its filename): rows = this fold's inner-val/test pixels, seeds
    import numpy as np
    import pandas as pd
    d = E.pool()
    fo = pd.read_csv(f"{E.OUT}/folds/folds_{block:g}km.csv").set_index("pixel_id").loc[d.pixel_id]
    te = fo.fold.values == fold
    iv = (~te) & (fo[f"inner_{fold}"].values == 0)
    for arm in arms:
        for name in [arm] + ([arm + "_apsel"] if arm == "s2_mlp" else []):
            z = np.load(f"{E.OUT}/{sub}/{block:g}km/fold{fold}/{name}.npz")
            assert (z["pid_test"] == d.pixel_id.values[te]).all() and (z["pid_ival"] == d.pixel_id.values[iv]).all()
            assert np.isfinite(z["p_test"]).all() and np.isfinite(z["p_ival"]).all()
            m = json.loads(str(z["meta"]))
            assert m["arm"] == arm and m["fold"] == fold, (m["arm"], m["fold"])
    log(step="train", block=block, fold=fold, arms=arms, runner=runner, seed=seed, seconds=round(time.time() - t0))


def run_task(kind, phase, element):
    import tasks as TK
    contract = json.load(open(B028 / "release_contract.json"))
    lst = (TK.gpu_tasks if kind == "gpu" else TK.cpu_tasks)(PROV["mode"], contract, phase)
    ch = TK.chunk(PROV["mode"], kind == "gpu")
    for t in lst[element * ch:(element + 1) * ch]:
        t0 = time.time()
        if t["kind"] == "main":
            train(10, t["fold"], t["arms"], "t133e", t["seed"])
            train(10, t["fold"], t["t136_arms"], "t136", t["seed"])
        elif t["kind"] == "sens":
            for f in t["folds"]:
                train(t["block"], f, t["arms"], "t133e", t["seed"])
        elif t["kind"] == "lora":
            train(t["block"], t["fold"], [t["arm"]], "lora", t["seed"])
        elif t["kind"] == "fewshot":
            import fewshot
            fewshot.train(E, C, t["k"], t["shot"], t["arms"], t["folds"], str(IN), LORA)
        log(step="task", phase=phase, element=element, unit=t, seconds=round(time.time() - t0))


def _frozen(meta):
    info = meta.get("info")
    return isinstance(info, list) and bool(info) and isinstance(info[0], dict) and bool(info[0].get("frozen"))


def collect(view):
    """views/VIEW/data: every input linked; runs/ stacked over the view's seeds (identity-checked); fewshot/ = links to
    the view's shot seeds. Frozen external priors (no seed) are taken once from the first seed. Create-only."""
    import numpy as np
    import tasks as TK
    contract = json.load(open(B028 / "release_contract.json"))
    v = TK.views(PROV["mode"], contract)[view]
    src, dst = ATT / "data", ATT / "views" / view / "data"
    dst.mkdir(parents=True)
    for e in src.iterdir():
        if e.name != "t133e":
            os.symlink(e.resolve(), dst / e.name)
    s133, d133 = src / "t133e", dst / "t133e"
    d133.mkdir()
    for e in s133.iterdir():
        if e.name.startswith(("runs", "eval_", "fewshot", "smoke")) or e.name == "t136":
            continue
        os.symlink(e.resolve(), d133 / e.name)
    (d133 / "t136").mkdir()
    for e in (s133 / "t136").iterdir():
        if not e.name.startswith("eval_"):
            os.symlink(e.resolve(), d133 / "t136" / e.name)
    seeds, n = v["seeds"], 0
    base = s133 / f"runs_seed{seeds[0]}"
    for f in sorted(base.glob("*/fold*/*.npz")):
        rel = f.relative_to(base)
        zs = [np.load(f)]
        metas = [json.loads(str(zs[0]["meta"]))]
        if not _frozen(metas[0]):
            for s in seeds[1:]:
                zs.append(np.load(s133 / f"runs_seed{s}" / rel))
                metas.append(json.loads(str(zs[-1]["meta"])))
            assert [m["seeds"] for m in metas] == [[s] for s in seeds], (rel, [m["seeds"] for m in metas])
        for z in zs[1:]:
            assert (z["pid_ival"] == zs[0]["pid_ival"]).all() and (z["pid_test"] == zs[0]["pid_test"]).all(), rel
        out = d133 / "runs" / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        assert not out.exists()
        meta = dict(metas[0], seeds=[m["seeds"][0] for m in metas], seconds=sum(m.get("seconds", 0) for m in metas),
                    info=[i for m in metas for i in m["info"]], b028_view=view,
                    b028_sources=[str(s133 / f"runs_seed{m['seeds'][0]}" / rel) for m in metas])
        np.savez_compressed(out, pid_ival=zs[0]["pid_ival"], pid_test=zs[0]["pid_test"],
                            p_ival=np.concatenate([z["p_ival"] for z in zs]), p_test=np.concatenate([z["p_test"] for z in zs]),
                            meta=json.dumps(meta, default=float))
        n += 1
    for k in contract["fewshot"]["ks"]:
        for s in v["shots"]:
            p = s133 / "fewshot" / f"k{k}" / f"shot{s}"
            if p.exists():
                (d133 / "fewshot" / f"k{k}").mkdir(parents=True, exist_ok=True)
                os.symlink(p, d133 / "fewshot" / f"k{k}" / f"shot{s}")
    B.write_json_exclusive(dst.parent / "view.json", dict(
        view=view, seeds=seeds, shots=v["shots"], run_files=n, preliminary=view != "final", utc=B.utc(),
        note="PRELIMINARY single-seed view (seed 42, shot seed 42); superseded by the final view" if view != "final"
        else "FINAL view: 3-seed probability mean (declared protocol)"))
    log(step="collect", view=view, run_files=n, seeds=seeds, shots=v["shots"])


def presto(step):
    if step == "inputs":
        (ATT / "data" / "t133e" / "features_presto").mkdir(parents=True)
        subprocess.run([sys.executable, str(B028 / "presto_features.py"), "inputs", str(ATT / "data"),
                        os.environ["B029_MANIFESTS"], str(ATT / "data" / "t133e" / "features_presto" / "presto_inputs.npz"),
                        "--workers", str(THREADS)], check=True)
    else:
        subprocess.run([sys.executable, str(B028 / "presto_features.py"), "embed",
                        str(ATT / "data" / "t133e" / "features_presto" / "presto_inputs.npz"),
                        str(IN / "deps" / "presto" / "default_model.pt"), E.FEATS["presto"]], check=True)


def evaluate(name):
    t0 = time.time()
    if name.startswith("eval_") and name.endswith("km"):
        E.evaluate(float(name[5:-2]), N_BOOT, THREADS)
    elif name == "eval_10km_ps":
        E.evaluate(10, N_BOOT, THREADS, "_ps")
    elif name == "fusion":
        import t133e_fusion_addendum as FA
        sys.argv = ["fa", "--block", "10", "--n-boot", str(N_BOOT), "--workers", str(THREADS)]
        FA.main()
    elif name == "t136":
        import t136_location_sources as T
        T.evaluate(N_BOOT, THREADS)
    elif name == "combos":
        import combos
        combos.run(E, C, N_BOOT, THREADS)
    elif name == "fewshot":
        import fewshot
        fewshot.evaluate(E, C, THREADS)
    else:
        raise SystemExit(f"unknown eval {name}")
    log(step="eval", name=name, seconds=round(time.time() - t0))


def main():
    log(step="start", args=ARGS, pid=os.getpid(), host=os.uname().nodename)
    if STAGE == "verify_inputs":
        subprocess.run([sys.executable, str(B028 / "acquire.py"), "verify", "--lock", str(B028 / "inputs.lock.json"),
                        "--report", str(ATT / f"inputs_verify_{os.environ.get('SLURM_JOB_ID', 'local')}.json")],
                       check=True, env=dict(os.environ, B028_CONFIG=PROV["config_path_in_snapshot"]))
    elif STAGE == "features":
        features()
    elif STAGE == "folds":
        folds()
    elif STAGE == "presto":
        presto(ARGS[0])
    elif STAGE == "task":
        run_task(ARGS[0], ARGS[1], int(ARGS[2]))
    elif STAGE == "collect":
        collect(ARGS[0])
    elif STAGE == "embed_t136":
        import t136_location_sources as T
        T.embed()
    elif STAGE == "eval":
        evaluate(ARGS[0])
    elif STAGE == "independent":
        import independent_metrics as IM
        IM.run(ATT, PROV)
    else:
        raise SystemExit(f"unknown stage {STAGE}")
    log(step="done")


if __name__ == "__main__":
    main()

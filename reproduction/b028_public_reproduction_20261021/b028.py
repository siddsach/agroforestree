"""B028 one-command release pipeline (T119): regenerate every release table from the released code.

Usage:
  b028.py plan   [--mode full|smoke]                     print the stage DAG and expected outputs (no side effects)
  b028.py run    --mode full|smoke --attempt NAME [--dry-run] [--allow-unpushed]
  b028.py resume --attempt NAME                           re-submit only stages without a validated receipt
  b028.py status --attempt NAME

`run` refuses a dirty tree or a commit not on origin/main, creates OUTPUT_ROOT/attempts/NAME
(exclusive), snapshots the code with `git archive` (jobs run from the snapshot, never from the working tree), links
the verified inputs into the attempt's data/ tree, writes provenance.json, and submits the finite stage DAG to Slurm
with afterok dependencies. Every submission writes a SUBMITTING receipt before sbatch and the job id after; a receipt
without a validated outcome blocks resubmission until reconciled (`status`). GPU stages pass an aggregate admission
check: GPUs held by all running/pending B028 jobs plus the request must stay <= 8. Smoke mode = the same DAG on a
declared subset of whole location groups, one seed and 100 bootstraps.
"""
import argparse, hashlib, json, os, shlex, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import b028_common as B  # noqa: E402

REF_B029 = "/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023"
SMOKE_GROUP_MOD = 8  # smoke subset: location groups with sha256(group) % 8 == 0 (~1/8 of the pool)


# ------------------------------------------------------------------ DAG
def dag(mode, contract, times=None):
    """-> stages: dict(id, env (container|venv), args, deps, cpus, mem, time, [array], [gpus], [view]).
    Execution order: phase A (seed 42 / shot seed 42) -> PRELIMINARY view + evals + independent check
    -> phase B (seeds 43/44 / shot seeds 43/44) -> FINAL view (3-seed mean) + evals + independent check. GPU stages of
    one attempt are chained serially and each is throttled to %GPU_CAP, so one attempt never exceeds the cap."""
    import tasks as TK
    T = dict(DEFAULT_TIMES[mode], **(times or {}))
    S = []
    add = lambda **k: S.append(k)  # noqa: E731
    add(id="verify_inputs", env="venv", args=["verify_inputs"], deps=[], cpus=4, mem="8G", time=T["verify_inputs"])
    add(id="features", env="venv", args=["features"], deps=["verify_inputs"], cpus=8, mem="48G", time=T["features"])
    add(id="presto_inputs", env="venv", args=["presto", "inputs"], deps=["verify_inputs"], cpus=8, mem="32G",
        time=T["presto_inputs"])
    add(id="presto_embed", env="container", args=["presto", "embed"], deps=["presto_inputs"], cpus=8, mem="32G",
        time=T["presto_embed"])
    add(id="folds", env="container", args=["folds"], deps=["features"], cpus=4, mem="8G", time=T["folds"])
    add(id="embed_t136", env="container", args=["embed_t136"], deps=["folds"], cpus=4, mem="16G", time=T["embed_t136"])
    gate = []
    for ph, view in (("A", "prelim_s42"), ("B", "final")):
        nc = TK.n_elements(len(TK.cpu_tasks(mode, contract, ph)), TK.chunk(mode, False))
        ng = TK.n_elements(len(TK.gpu_tasks(mode, contract, ph)), TK.chunk(mode, True))
        add(id=f"cpu_{ph}", env="container", args=["task", "cpu", ph, "{TASK}"],
            deps=["folds", "embed_t136", "presto_embed"] + gate, array=f"0-{nc - 1}", cpus=4, mem=T["cpu_mem"],
            time=T["cpu_task"])
        add(id=f"gpu_{ph}", env="container", args=["task", "gpu", ph, "{TASK}"], deps=["folds"] + gate,
            array=f"0-{ng - 1}%{B.GPU_CAP}", cpus=8, mem="48G", time=T["gpu_task"], gpus=1)
        add(id=f"collect_{ph}", env="container", args=["collect", view], deps=[f"cpu_{ph}", f"gpu_{ph}"], cpus=2,
            mem="16G", time=T["collect"])
        evs = []
        for name, cpus, mem, t in [("eval_10km", 8, "32G", "eval"), ("combos", 32, "64G", "combos"),
                                   ("t136", 8, "32G", "eval"), ("fewshot", 8, "32G", "eval")] + \
                [(f"eval_{b:g}km", 8, "24G", "eval") for b in contract["protocol"]["sensitivity_blocks_km"]]:
            sid = f"eval_{name}_{ph}" if not name.startswith("eval_") else f"{name}_{ph}"
            add(id=sid, env="container", args=["eval", name], deps=[f"collect_{ph}"], cpus=cpus, mem=mem, time=T[t],
                view=view)
            evs.append(sid)
        add(id=f"independent_{ph}", env="container", args=["independent"], deps=evs, cpus=4, mem="16G",
            time=T["independent"], view=view)
        gate = [f"independent_{ph}"]  # phase B starts only after the PRELIMINARY tables pass their independent check
    return S


# time limits: smoke = bounded guesses (1/8 pool, LoRA 1 epoch); full = measured smoke / first runs + ~50%
DEFAULT_TIMES = dict(
    smoke=dict(verify_inputs="00:45:00", features="01:30:00", presto_inputs="01:00:00", presto_embed="01:00:00",
               folds="00:30:00", embed_t136="00:30:00", cpu_task="02:00:00", cpu_mem="24G", gpu_task="01:30:00",
               collect="00:20:00", eval="01:00:00", combos="02:00:00", independent="00:30:00"),
    full=dict(verify_inputs="00:45:00", features="01:30:00", presto_inputs="01:00:00", presto_embed="01:00:00",
              folds="00:30:00", embed_t136="00:30:00", cpu_task="01:00:00", cpu_mem="24G", gpu_task="02:00:00",
              collect="00:30:00", eval="02:00:00", combos="04:00:00", independent="01:00:00"))


def measured_times(mode):
    """slurm_times.json (committed): measured wall time + ~50% per stage family."""
    p = B.HERE / "slurm_times.json"
    return json.load(open(p)).get(mode, {}) if p.exists() else {}


def topo(stages):
    gpu = [s for s in stages if s.get("gpus")]
    for prev, s in zip(gpu, gpu[1:]):  # serial GPU chain within an attempt
        if prev["id"] not in s["deps"]:
            s["deps"] = s["deps"] + [prev["id"]]
    done, out = set(), []
    while len(out) < len(stages):
        ready = [s for s in stages if s["id"] not in done and all(d in done for d in s["deps"])]
        assert ready, "cycle in DAG"
        for s in ready:
            out.append(s); done.add(s["id"])
    return out


# ------------------------------------------------------------------ Slurm
def squeue_gpus(squeue_text=None, exclude_prefix=None):
    """GPUs requested by this user's running/pending B028 jobs (array tasks expanded), excluding this attempt's own
    serial GPU chain. squeue format: 'name|state|tres' per line."""
    if squeue_text is None:  # GPUs requested with -G sit in tres-per-job, --gres in tres-per-node: read both
        raw = subprocess.check_output(["squeue", "--me", "-h", "-r", "-O",
                                       "Name:250,State:20,tres-per-job:120,tres-per-node:120"], text=True)
        squeue_text = "\n".join(f"{f[0]}|{f[1]}|{','.join(f[2:])}" for f in (l.split() for l in raw.splitlines()) if len(f) >= 3)
    n = 0
    for line in squeue_text.splitlines():
        name, state, tres = (line.split("|") + ["", ""])[:3]
        if exclude_prefix and name.startswith(exclude_prefix):
            continue
        if not name.startswith(B.JOB_PREFIX) or state not in ("RUNNING", "PENDING", "CONFIGURING", "COMPLETING"):
            continue
        for part in tres.replace("gres/", "").split(","):  # e.g. 'gres/gpu:1' or 'gpu:a100:2'
            bits = part.split(":")
            if bits and bits[0] == "gpu":
                n += int(bits[-1]) if bits[-1].isdigit() else 1
    return n


def max_concurrent(array):
    """Concurrent tasks of an array spec '0-N[%T]' = min(T, N + 1); a non-array job = 1."""
    if not array:
        return 1
    rng, _, thr = array.partition("%")
    n = int(rng.split("-")[1]) + 1 if "-" in rng else 1
    return min(int(thr), n) if thr else n


def gpu_admission(request, squeue_text=None, cap=B.GPU_CAP, exclude_prefix=None):
    held = squeue_gpus(squeue_text, exclude_prefix)
    if held + request > cap:
        raise SystemExit(f"GPU_CAP_REFUSED: {held} held by B028 jobs + {request} requested > {cap}")
    return held


def sbatch_script(att, st, cfg, prov):
    code = att / "code"
    stage_py = code / "reproduction" / "b028_public_reproduction_20261021" / "b028_stage.py"
    py = (f"apptainer exec {'--nv ' if st.get('gpus') else ''}-B /scratch -B /oak {shlex.quote(cfg['container'])} python -W ignore"
          if st["env"] == "container" else
          f"{code}/reproduction/b028_public_reproduction_20261021/env/py")
    args = " ".join(shlex.quote(a) for a in st["args"]).replace("'{TASK}'", "$SLURM_ARRAY_TASK_ID").replace("{TASK}", "$SLURM_ARRAY_TASK_ID")
    lines = ["#!/usr/bin/env bash", f"#SBATCH --job-name={B.JOB_PREFIX}{prov['attempt']}-{st['id']}"[:120],
             f"#SBATCH --partition={cfg['slurm']['gpu_partition'] if st.get('gpus') else cfg['slurm']['partition']}",
             "#SBATCH --ntasks=1", f"#SBATCH --cpus-per-task={st['cpus']}", f"#SBATCH --mem={st['mem']}",
             f"#SBATCH --time={st['time']}", f"#SBATCH --output={att}/logs/{st['id']}-%A_%a.out"]
    if st.get("gpus"):
        lines.append(f"#SBATCH -G {st['gpus']}")
    if st.get("array"):
        lines.append(f"#SBATCH --array={st['array']}")
    lines += ["set -euo pipefail", f"export B028_CONFIG={shlex.quote(prov['config_path_in_snapshot'])}",
              f"export B028_LORA_MAX_EPOCHS={1 if prov['mode'] == 'smoke' else 10}",
              *([f"export B028_VIEW={st['view']}"] if st.get("view") else []),
              f"export B028_FEATURIZE_VENV={shlex.quote(cfg['featurize_venv'])}",
              f"{py} {stage_py} {att} {args}"]
    return "\n".join(lines) + "\n"


def receipt_path(att, sid):
    return att / "receipts" / f"{sid}.json"


def submit(att, st, cfg, prov, jobids, dry):
    rp = receipt_path(att, st["id"])
    if rp.exists():
        r = json.load(open(rp))
        if r.get("state") != "SUBMITTED" or not r.get("job_id"):
            raise SystemExit(f"RECEIPT_UNRESOLVED {st['id']}: {r} (reconcile before resubmitting)")
        jobids[st["id"]] = r["job_id"]
        return r["job_id"]
    script = att / "slurm" / f"{st['id']}.sbatch"
    script.write_text(sbatch_script(att, st, cfg, prov))
    dep = [jobids[d] for d in st["deps"]]
    cmd = ["sbatch", "--parsable"] + ([f"--dependency=afterok:{':'.join(dep)}", "--kill-on-invalid-dep=yes"] if dep else []) + [str(script)]
    if dry:
        jobids[st["id"]] = f"DRY{len(jobids)}"
        print("DRY", " ".join(cmd))
        return jobids[st["id"]]
    if st.get("gpus"):
        gpu_admission(st["gpus"] * max_concurrent(st.get("array")), exclude_prefix=f"{B.JOB_PREFIX}{prov['attempt']}-")
    B.write_json_exclusive(rp, dict(state="SUBMITTING", stage=st["id"], cmd=cmd, utc=B.utc()))
    out = subprocess.run(cmd, capture_output=True, text=True)
    if out.returncode != 0:
        json.dump(dict(state="SUBMIT_FAILED", stage=st["id"], cmd=cmd, stderr=out.stderr, utc=B.utc()), open(rp, "w"))
        raise SystemExit(f"sbatch failed for {st['id']}: {out.stderr}")
    jid = out.stdout.strip().split(";")[0]
    json.dump(dict(state="SUBMITTED", stage=st["id"], cmd=cmd, job_id=jid, utc=B.utc()), open(rp, "w"), indent=1)
    jobids[st["id"]] = jid
    print(st["id"], jid, flush=True)
    return jid


# ------------------------------------------------------------------ attempt setup
def link(src, dst):
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(src, dst)


def smoke_subset(input_root):
    import csv
    sys.path.insert(0, str(B.B029))
    rows = []
    for s in ("train", "val", "test"):
        rows += list(csv.DictReader(open(f"{input_root}/pool/manifests/target_seed42_{s}.csv")))
    import pandas as pd
    import t133d_common as C
    d = pd.DataFrame(rows)
    d["latitude"], d["longitude"] = d.latitude.astype(float), d.longitude.astype(float)
    g = C.location_groups(d)
    keep = [p for p, gg in zip(d.pixel_id, g) if int(hashlib.sha256(gg.encode()).hexdigest(), 16) % SMOKE_GROUP_MOD == 0]
    return sorted(keep)


def setup(args, cfg, contract):
    git = B.git_state(allow_unpushed=args.allow_unpushed)
    att = Path(cfg["output_root"]) / "attempts" / args.attempt
    att.mkdir(parents=True, exist_ok=False)
    for d in ("logs", "slurm", "receipts", "data/t133e", "data/t133d/deps"):
        (att / d).mkdir(parents=True)
    (att / "code").mkdir()
    subprocess.run(f"git archive {git['commit']} reproduction | tar -x -C {shlex.quote(str(att / 'code'))}",
                   shell=True, check=True, cwd=B.REPO)
    snap_cfg = att / "config.json"
    snap_cfg.write_text(json.dumps({k: v for k, v in cfg.items() if not k.startswith("_")}, indent=1))
    IN = Path(cfg["input_root"])
    for sub in ("t129e", "t131c_planetscope", "inputs"):
        link(IN / "b029" / sub, att / "data" / sub)
    link(IN / "b029" / "t133e" / "alphaearth_pool.npz", att / "data" / "t133e" / "alphaearth_pool.npz")
    link(IN / "deps" / "satclip_ckpt" / "satclip-vit16-l10.ckpt", att / "data" / "t133d" / "deps" / "satclip-vit16-l10.ckpt")
    link(IN / "tessera" / "tessera_v1.0_2024_pool.npz", att / "data" / "t133e" / "tessera_v1.0_2024_pool.npz")
    lock = B.HERE / "inputs.lock.json"
    prov = dict(attempt=args.attempt, mode=args.mode, created_utc=B.utc(), host=os.uname().nodename,
                user=os.environ.get("USER"), **git, config_sha256=cfg["_sha256"], config_path_in_snapshot=str(snap_cfg),
                contract_sha256=B.sha256_file(B.HERE / "release_contract.json"), inputs_lock_sha256=B.sha256_file(lock),
                input_root=str(IN), reference_b029_data=REF_B029,
                container=cfg["container"], container_sha256=contract["environment"]["container"]["sha256"],
                featurize_venv=cfg["featurize_venv"],
                seeds=[42] if args.mode == "smoke" else contract["protocol"]["seeds"],
                n_boot=100 if args.mode == "smoke" else 1000, pool_subset=args.mode == "smoke", gpu_cap=B.GPU_CAP)
    if args.mode == "smoke":
        keep = smoke_subset(IN)
        (att / "pool_subset.txt").write_text("\n".join(keep) + "\n")
        prov.update(pool_subset_n=len(keep), pool_subset_sha256=B.sha256_file(att / "pool_subset.txt"),
                    pool_subset_rule=f"location groups with int(sha256(group), 16) % {SMOKE_GROUP_MOD} == 0")
    B.write_json_exclusive(att / "provenance.json", prov)
    return att, prov


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "run", "resume", "status"])
    ap.add_argument("--mode", choices=["full", "smoke"], default="full"); ap.add_argument("--attempt")
    ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--allow-unpushed", action="store_true")
    ap.add_argument("--only", default="", help="comma-separated stage ids (with their already-submitted deps)")
    a = ap.parse_args()
    cfg = B.load_config()
    contract = json.load(open(B.HERE / "release_contract.json"))
    stages = topo(dag(a.mode, contract, measured_times(a.mode)))
    if a.cmd == "plan":
        for s in stages:
            print(f"{s['id']:<36} {s['env']:<9} deps={','.join(s['deps']) or '-'} array={s.get('array', '-')} "
                  f"gpus={s.get('gpus', 0)}")
        print(json.dumps(contract["expected"]))
        return
    if a.cmd == "run":
        att, prov = setup(a, cfg, contract)
    else:
        att = Path(cfg["output_root"]) / "attempts" / a.attempt
        prov = json.load(open(att / "provenance.json"))
        stages = topo(dag(prov["mode"], contract, measured_times(prov["mode"])))
    if a.cmd == "status":
        for s in stages:
            rp = receipt_path(att, s["id"])
            r = json.load(open(rp)) if rp.exists() else {}
            st = ""
            if r.get("job_id"):
                st = subprocess.run(["sacct", "-n", "-X", "-j", r["job_id"], "-o", "State"], capture_output=True,
                                    text=True).stdout.split()
                st = ",".join(sorted(set(st)))
            print(f"{s['id']:<36} {r.get('state', 'NOT_SUBMITTED'):<13} {r.get('job_id', ''):<10} {st}")
        return
    only = set(filter(None, a.only.split(",")))
    jobids = {}
    for s in stages:
        if only and s["id"] not in only and not receipt_path(att, s["id"]).exists():
            continue
        submit(att, s, cfg, prov, jobids, a.dry_run)
    print(json.dumps(dict(attempt=str(att), jobs=jobids)))


if __name__ == "__main__":
    main()

"""Submit intermediate-fusion runs (midfusion.py) for one attempt: one array per (config, seed) over the 5 outer folds.

Usage: midfusion_submit.py ATTEMPT_DIR --configs 1 2 3 --seeds 42 [--dependency afterok:ID] [--time-cpu 01:00:00]
       [--time-gpu 02:00:00]
Runs from a `git archive` snapshot of HEAD (refuses a dirty tree or an unpushed commit, as b028.py), stored in
ATTEMPT/midfusion/code/COMMIT. Every submission is appended to ATTEMPT/midfusion/submissions.jsonl (job id, script,
command). Configs 1-2: CPU (8 cores, 16 GB); config 3: 1 GPU (8 cores, 48 GB), GPU admission as in b028.py (cap 16).
"""
import argparse, json, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import b028  # noqa: E402
import b028_common as B  # noqa: E402

GPU_FEATURES = "GPU_MEM:32GB|GPU_MEM:40GB|GPU_MEM:48GB|GPU_MEM:80GB|GPU_MEM:141GB"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("att"); ap.add_argument("--configs", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42]); ap.add_argument("--dependency", default="")
    ap.add_argument("--time-cpu", default="01:00:00"); ap.add_argument("--time-gpu", default="02:00:00")
    ap.add_argument("--fewshot", action="store_true", help="P2 few-shot: --seeds are SHOT seeds (model seed 42); "
                    "configs 1-2 one CPU job per shot seed (all k, all folds); config 3 one GPU job per (k, shot seed)")
    a = ap.parse_args()
    att = Path(a.att).resolve()
    git = B.git_state()
    cfg = json.load(open(att / "config.json"))
    root = att / "midfusion"
    code = root / "code" / git["commit"]
    if not code.exists():
        code.mkdir(parents=True)
        subprocess.run(f"git archive {git['commit']} reproduction | tar -x -C {code}", shell=True, check=True, cwd=B.REPO)
    (root / "slurm").mkdir(exist_ok=True); (root / "logs").mkdir(exist_ok=True)
    py = code / "reproduction" / "b028_public_reproduction_20261021" / "midfusion.py"
    rec = open(root / "submissions.jsonl", "a")
    units = []
    for seed in a.seeds:
        for c in a.configs:
            if not a.fewshot:
                units.append((c, seed, f"mf-c{c}-s{seed}", "#SBATCH --array=0-4", f"$SLURM_ARRAY_TASK_ID {seed}", "%A_%a"))
            elif c != 3:
                units.append((c, seed, f"mf-fs-c{c}-shot{seed}", "", f"all 42 --k 1 10 100 --shot {seed}", "%j"))
            else:
                units += [(c, seed, f"mf-fs-c{c}-k{k}-shot{seed}", "", f"all 42 --k {k} --shot {seed}", "%j") for k in (1, 10, 100)]
    for c, seed, tag, arr, args, pat in units:
        if True:
            gpu = c == 3
            name = f"{B.JOB_PREFIX}{tag}"
            lines = ["#!/usr/bin/env bash", f"#SBATCH --job-name={name}",
                     f"#SBATCH --partition={'serc,gpu' if gpu else cfg['slurm']['partition']}", "#SBATCH --ntasks=1",
                     "#SBATCH --cpus-per-task=8", f"#SBATCH --mem={'48G' if gpu else '16G'}",
                     f"#SBATCH --time={a.time_gpu if gpu else a.time_cpu}",
                     f"#SBATCH --output={root}/logs/{tag}-{pat}.out"] + ([arr] if arr else [])
            if gpu:
                lines += ["#SBATCH -G 1", f"#SBATCH -C {GPU_FEATURES}"]
            lines += ["set -euo pipefail",
                      f"apptainer exec {'--nv ' if gpu else ''}-B /scratch -B /oak {cfg['container']} python -W ignore "
                      f"{py} {att} {c} {args}"]
            script = root / "slurm" / f"{tag}.sbatch"
            assert not script.exists(), f"already submitted: {script}"
            script.write_text("\n".join(lines) + "\n")
            if gpu:
                b028.gpu_admission(5 if arr else 1)
            cmd = ["sbatch", "--parsable"] + ([f"--dependency={a.dependency}"] if a.dependency else []) + [str(script)]
            jid = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
            rec.write(json.dumps(dict(config=c, seed=seed, fewshot=a.fewshot, tag=tag, job_id=jid, script=str(script), cmd=cmd, commit=git["commit"],
                                      utc=B.utc())) + "\n"); rec.flush()
            print(tag, jid, flush=True)


if __name__ == "__main__":
    main()

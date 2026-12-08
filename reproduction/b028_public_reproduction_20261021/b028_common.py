"""B028 shared helpers: hashing, exclusive writes, git provenance, configuration roots.

Every path the pipeline touches derives from a config JSON (`config.sherlock.json` here; a fresh clone writes its own
from `config.example.json`). Nothing is hard-coded to Sherlock beyond that file.
"""
import hashlib, json, os, subprocess, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
B029 = REPO / "reproduction" / "b029_s2_reexport_20261023"
LOCPRIOR = REPO / "reproduction" / "location_prior_external_20260818"
GPU_CAP = 16  # aggregate GPU limit across every B028 job
JOB_PREFIX = "b028-"


def sha256_file(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(chunk), b""):
            h.update(c)
    return h.hexdigest()


def tree_digest(root, pattern="*"):
    """Digest of a directory: sha256 over sorted 'relpath<TAB>bytes<TAB>sha256' lines. -> (digest, n_files, bytes)."""
    root = Path(root)
    lines, total = [], 0
    for p in sorted(x for x in root.rglob(pattern) if x.is_file()):
        size = p.stat().st_size
        total += size
        lines.append(f"{p.relative_to(root).as_posix()}\t{size}\t{sha256_file(p)}")
    return hashlib.sha256("\n".join(lines).encode()).hexdigest(), len(lines), total


def write_json_exclusive(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x") as f:  # never overwrite
        json.dump(payload, f, indent=1, sort_keys=False, default=str)
        f.write("\n")


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def git(*args, cwd=None):
    return subprocess.check_output(["git", *args], cwd=str(cwd or REPO), text=True).strip()


def git_state(allow_unpushed=False):
    """Exact commit; refuses a dirty tree (tracked changes anywhere, untracked files under reproduction/) and, unless
    allow_unpushed, a commit that is not on origin/main (the released code)."""
    commit = git("rev-parse", "HEAD")
    tracked = git("status", "--porcelain", "--untracked-files=no")
    untracked = git("status", "--porcelain", "--untracked-files=all", "--", "reproduction")
    dirty = [l for l in (tracked + "\n" + untracked).splitlines() if l.strip()]
    if dirty:
        raise SystemExit("DIRTY_STATE_REJECTED: commit or remove these first:\n" + "\n".join(dirty[:20]))
    pushed = True
    if not allow_unpushed:
        branches = git("branch", "-r", "--contains", commit)
        pushed = "origin/main" in branches
        if not pushed:
            raise SystemExit(f"UNPUSHED_COMMIT_REJECTED: {commit} is not on origin/main")
    return dict(commit=commit, dirty=False, on_origin=pushed)


def load_config(path=None):
    path = Path(path or os.environ.get("B028_CONFIG", HERE / "config.sherlock.json"))
    cfg = json.load(open(path))
    cfg["_path"] = str(path)
    cfg["_sha256"] = sha256_file(path)
    for k in ("input_root", "output_root"):
        cfg[k] = os.path.expandvars(cfg[k])
    return cfg

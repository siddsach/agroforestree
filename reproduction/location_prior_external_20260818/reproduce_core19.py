#!/usr/bin/env python3
"""Portable staged demo/full driver for the B026 core19 experiment."""

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
LOCK = HERE / "environment.lock.json"
CORE19 = "9c532a8c693d1cf091fc3eecc1252313e9bdd5f94f374ee1b538498f7fecd8a8"
ROOTS = ("repository", "frozen_archive_attempt", "data", "outputs", "visual", "target", "dependencies")
# B029 T135: the external occurrences come from the published curated-snapshot package by default (DOI download,
# SHA256-verified); "frozen_archive" replays the archived Aug 20 iNaturalist archive shards (holders of that copy).
SOURCES = ("curated_package", "frozen_archive")
OPTIONAL_ROOTS = {"curated_package": ("frozen_archive_attempt",), "frozen_archive": ()}
ARCHITECTURES = ("satclip_bioclip", "sinr_coordinate")
ROUTES = ("target_only", "external_frozen", "external_then_target")
SEEDS = (42, 43, 44)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def shell_join(command):
    return " ".join(shlex.quote(str(value)) for value in command)


def resolve_roots(config_path, allow_placeholders):
    config = read_json(config_path)
    if config.get("schema_version") != 1:
        raise SystemExit("unsupported config schema")
    source = config.get("external_occurrence_source", "curated_package")
    if source not in SOURCES:
        raise SystemExit("unknown external_occurrence_source: {}".format(source))
    roots = {}
    for name in ROOTS:
        raw = config.get("roots", {}).get(name)
        if not raw and name in OPTIONAL_ROOTS[source]:
            continue
        if not raw:
            raise SystemExit("missing root: {}".format(name))
        expanded = os.path.expandvars(raw)
        if "${" in expanded:
            if not allow_placeholders:
                raise SystemExit("unresolved root: {}".format(name))
            roots[name] = Path("/PORTABLE") / name
        else:
            roots[name] = Path(expanded).expanduser().resolve()
    return config, roots


def manifest_pass(root, task=None):
    path = root / "manifest.json"
    if not root.exists():
        return False
    if not path.is_file():
        raise SystemExit("existing stage lacks manifest: {}".format(root))
    value = read_json(path)
    if value.get("status") != "PASS" or value.get("core19_label_sha256") != CORE19:
        raise SystemExit("existing stage manifest drift: {}".format(path))
    if task and value.get("task") != task:
        raise SystemExit("existing stage task drift: {}".format(path))
    return True


def stage(name, command=None, output=None, task=None, container=False, completion=None):
    if output is not None and manifest_pass(output, task):
        return {"name": name, "action": "verify_skip", "output": str(output),
                "manifest_sha256": sha256_file(output / "manifest.json")}
    return {"name": name, "action": "run", "command": command, "output": str(output) if output else None,
            "container": container, "completion": str(completion) if completion else None}


def completion_for(cell):
    exact = cell / "completion_epoch_0020.json"
    if exact.is_file():
        value = read_json(exact)
        if value.get("core19_label_sha256") != CORE19 or not Path(value["selected_checkpoint"]).is_file():
            raise SystemExit("completion drift: {}".format(exact))
        return exact
    return None


def model_command(repo, manifests, architecture, phase, seed, output, route=None, initial_completion=None):
    runner = HERE / "run_location_prior.py"
    command = ["python", "-m", "reproduction.location_prior_external_20260818.run_location_prior",
               "--architecture", architecture, "--phase", phase, "--seed", str(seed),
               "--manifests", str(manifests), "--output", str(output),
               "--git-commit", "@GIT_COMMIT", "--runner-sha256", sha256_file(runner),
               "--max-epochs", "20", "--batch-size", "512"]
    if route:
        command.extend(["--route", route])
    if initial_completion:
        command.extend(["--initial-checkpoint", "@SELECTED:{}".format(initial_completion)])
    return command


def full_plan(config, roots):
    repo, data, outputs = roots["repository"], roots["data"], roots["outputs"]
    raw, curated, manifests = data / "raw_snapshot", data / "curated_snapshot", data / "manifests"
    attempts, runs, results = data / "reproduction_attempts", outputs / "runs/b026_core19_reproduction", outputs / "results"
    py = config["runtime"].get("python", "python3")
    stages = []
    if config.get("external_occurrence_source", "curated_package") == "curated_package":
        fetch = [py, str(HERE / "fetch_curated_snapshot.py"), "--dest", str(curated)]
        if config.get("curated_package_local_zip"):
            fetch += ["--local-zip", os.path.expandvars(config["curated_package_local_zip"])]
        stages.append(stage("fetch_curated_package", fetch, curated, "T088"))
    else:
        stages.append(stage("admit_frozen_archive", [py, str(HERE / "admit_inaturalist_core19_snapshot.py"),
            "--source-attempt", str(roots["frozen_archive_attempt"]), "--attempt", str(attempts / "t106"),
            "--final", str(raw), "--result-root-guard", str(outputs / "result_root_guard"),
            "--code-commit", "@GIT_COMMIT"], raw, "T106"))
    if config.get("external_occurrence_source", "curated_package") == "curated_package":
        pass  # the fetched package is the T088 curated snapshot itself
    elif manifest_pass(curated, "T088"):
        stages.append(stage("curate_two_pass", output=curated, task="T088"))
    else:
        for mode, attempt in (("prepare-only", attempts / "t088_primary"), ("replay-only", attempts / "t088_replay"),
                              ("promote-only", attempts / "t088_primary")):
            stages.append(stage("curate_{}".format(mode), [py, str(HERE / "curate_occurrence_snapshot.py"),
                "--raw", str(raw), "--attempt", str(attempt), "--final", str(curated),
                "--code-commit", "@GIT_COMMIT", "--" + mode]))
    stages.append(stage("prepare_shared_manifests", [py, str(HERE / "prepare_training_manifests.py"),
        "--curated", str(curated), "--attempt", str(attempts / "t089"), "--final", str(manifests),
        "--code-commit", "@GIT_COMMIT"], manifests, "T089"))

    external_completions = {}
    for architecture in ARCHITECTURES:
        global_cell, adapt_cell = runs / architecture / "external_global", runs / architecture / "external_adapt"
        completion = completion_for(global_cell)
        stages.append({"name": "{}_external_global".format(architecture), "action": "verify_skip" if completion else "run",
                       "command": None if completion else model_command(repo, manifests, architecture, "external_global", 20260818, global_cell),
                       "output": str(global_cell), "container": True, "completion": str(completion) if completion else None})
        initial = completion or (global_cell / "completion_epoch_0020.json")
        completion = completion_for(adapt_cell)
        stages.append({"name": "{}_external_adapt".format(architecture), "action": "verify_skip" if completion else "run",
                       "command": None if completion else model_command(repo, manifests, architecture, "external_adapt", 20260818, adapt_cell,
                                                                         initial_completion=initial),
                       "output": str(adapt_cell), "container": True, "completion": str(completion) if completion else None})
        external_completions[architecture] = completion or (adapt_cell / "completion_epoch_0020.json")
    for architecture in ARCHITECTURES:
        for route in ROUTES:
            for seed in SEEDS:
                cell = runs / architecture / route / "seed{}".format(seed)
                if route == "external_frozen":
                    report = cell / "target_evaluation_frozen.json"
                    done = report.is_file() and read_json(report).get("core19_label_sha256") == CORE19
                    command = model_command(repo, manifests, architecture, "target", seed, cell, route,
                                            external_completions[architecture])
                else:
                    done = completion_for(cell) is not None
                    command = model_command(repo, manifests, architecture, "target", seed, cell, route,
                                            external_completions[architecture] if route == "external_then_target" else None)
                stages.append({"name": "{}_{}_seed{}".format(architecture, route, seed),
                               "action": "verify_skip" if done else "run", "command": None if done else command,
                               "output": str(cell), "container": True})
    standalone = results / "b026_core19_standalone_reproduction"
    fusion = results / "b026_core19_fusion_reproduction"
    paper = results / "b026_core19_paper_bundle_reproduction"
    stages.append(stage("compile_standalone", ["python", str(HERE / "compile_standalone_core19.py"),
        "--runs-root", str(runs), "--manifests", str(manifests), "--output", str(standalone)], standalone, "T096", True))
    stages.append(stage("fuse_frozen_visual", ["python", str(HERE / "fuse_core19_with_visual.py"),
        "--runs-root", str(runs), "--manifests", str(manifests), "--visual-root", str(roots["visual"]),
        "--target-root", str(roots["target"]), "--output", str(fusion)], fusion, "T097", True))
    stages.append(stage("compile_paper_bundle", ["python", str(HERE / "compile_paper_bundle_core19.py"),
        "--standalone", str(standalone), "--fusion", str(fusion), "--curated", str(curated),
        "--manifests", str(manifests), "--runs-root", str(runs), "--output", str(paper)], paper, "T098", True))
    return stages


def demo_plan(config, roots):
    python = config["runtime"].get("python", "python3")
    tests = ("test_admit_inaturalist_core19_snapshot.py", "test_curate_occurrence_snapshot.py",
             "test_prepare_training_manifests.py", "test_plan_location_prior.py")
    return [{"name": "frozen_fixture_{}".format(path[5:-3]), "action": "run",
             "command": [python, str(HERE / path)], "container": False} for path in tests]


def resolve_command(command, repo):
    resolved = []
    for value in command:
        if value == "@GIT_COMMIT":
            value = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(repo),
                                            universal_newlines=True).strip()
        elif value.startswith("@SELECTED:"):
            completion = Path(value.split(":", 1)[1])
            value = read_json(completion)["selected_checkpoint"]
        resolved.append(value)
    return resolved


def execute(stages, config, roots):
    repo = roots["repository"]
    image = roots["dependencies"] / config["runtime"]["container_relative_path"]
    lock = read_json(LOCK)
    if any(row.get("container") and row["action"] == "run" for row in stages):
        if image.stat().st_size != lock["container"]["size"] or sha256_file(image) != lock["container"]["sha256"]:
            raise SystemExit("container identity drift")
    child_env = dict(os.environ, SPECIESMAPPING_NO_NETWORK="1")
    child_env["PYTHONPATH"] = str(repo) + (os.pathsep + child_env["PYTHONPATH"] if child_env.get("PYTHONPATH") else "")
    for row in stages:
        if row["action"] == "verify_skip":
            continue
        command = resolve_command(row["command"], repo)
        if row.get("container"):
            command = [config["runtime"].get("apptainer", "apptainer"), "exec", "--nv", "--pwd", str(repo),
                       "--env", "PYTHONPATH={},HF_HUB_OFFLINE=1,TRANSFORMERS_OFFLINE=1".format(repo),
                       str(image)] + command
        subprocess.check_call(command, cwd=str(repo), env=child_env)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(HERE / "config.example.json"))
    parser.add_argument("mode", choices=("demo", "full"))
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--dry-run", action="store_true")
    choice.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    config, roots = resolve_roots(Path(args.config), args.dry_run)
    stages = demo_plan(config, roots) if args.mode == "demo" else full_plan(config, roots)
    payload = {"status": "PASS", "mode": args.mode, "dry_run": args.dry_run, "estimand": "core19",
               "network_used": False, "install_used": False, "stages": []}
    for row in stages:
        value = dict(row)
        if value.get("command"):
            value["command"] = shell_join(value["command"])
        payload["stages"].append(value)
    if args.dry_run:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        execute(stages, config, roots)
        payload["dry_run"] = False
        print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

"""Missing model arms (declared before running).

Usage (container):
  extra_arms.py ATTEMPT cpu GROUP FOLD SEED     train one CPU group (see GROUPS) for one outer fold and model seed with the
                                               T133e code (blocked_cv.train), torch threads / XGBoost n_jobs =
                                               SLURM_CPUS_PER_TASK (8 for T144), into ATTEMPT/t144/runs_seed{SEED}/10km/fold{F}/
  extra_arms.py ATTEMPT stack                   stack seeds into ATTEMPT/t144/{final,prelim_s42}/runs/10km/fold{F}/{arm}.npz
                                               (same format as views/*/data/t133e/runs: p_* of shape (n_seeds, n, 19))
"""
import json, os, sys
from pathlib import Path

import numpy as np

NEW_ARMS = {  # arm -> (kind, feature sources, coords) in the blocked_cv.ARMS convention
    "s1_mlp": ("mlp", ["s1"], False), "s1_xgb": ("xgb", ["s1"], False),
    "ps_mlp": ("mlp", ["ps"], False), "ps_xgb": ("xgb", ["ps"], False),
    "s12_mlp": ("mlp", ["s1", "s2"], False), "s12_xgb": ("xgb", ["s1", "s2"], False),
    "s12ps_mlp": ("mlp", ["s1", "s2", "ps"], False), "s12ps_xgb": ("xgb", ["s1", "s2", "ps"], False),
    "s12ps_tcnn": ("nn_tempcnn", ["s1", "s2", "ps"], False),
    "ae_mlp": ("mlp", ["ae"], False), "presto_mlp": ("mlp", ["presto"], False), "tessera_mlp": ("mlp", ["tessera"], False),
}
GROUPS = {"xgb_tcnn": ["s1_xgb", "ps_xgb", "s12_xgb", "s12ps_xgb", "s12ps_tcnn"],
          **{a: [a] for a in NEW_ARMS if a.endswith("_mlp")}}
GPU_ARMS = ["gsv_resnet50", "gsv_vit_b16_lora", "gsv_clip_lora",
            "skysat_resnet50", "skysat_vit_b16_lora", "skysat_clip_lora"]  # skysat_*: T145


def setup(att):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import midfusion as MF
    prov, inp, C, E = MF.setup(att)  # B029_DATA = attempt data tree (features, folds, frozen config)
    E.FEATS["presto"] = f"{E.OUT}/features_presto/presto_2022_2023.npz"  # as stage.py
    E.FEATS["tessera"] = f"{E.OUT}/tessera_v1.0_2024_pool.npz"
    E.ARMS.update(NEW_ARMS)
    return prov, inp, C, E


def cpu(att, group, fold, seed):
    # E.train writes to OUT/<runs subdir>/10km/fold{F}; OUT = ATTEMPT/data/t133e, so this lands in ATTEMPT/t144/runs_seed{S}
    os.environ["B028_RUNS_SUBDIR"] = f"../../t144/runs_seed{seed}"
    prov, inp, C, E = setup(att)
    E.train(10.0, fold, GROUPS[group], [seed])


def stack(att):
    arms = [a for a in NEW_ARMS] + [a[:-4] + "_mlp_apsel" for a in NEW_ARMS if a.endswith("_mlp")] + GPU_ARMS
    for view, seeds in (("final", [42, 43, 44]), ("prelim_s42", [42])):
        for f in range(5):
            od = att / "t144" / view / "runs" / "10km" / f"fold{f}"
            od.mkdir(parents=True, exist_ok=True)
            for a in arms:
                src = [att / "t144" / f"runs_seed{s}" / "10km" / f"fold{f}" / f"{a}.npz" for s in seeds]
                dst = od / f"{a}.npz"
                if dst.exists() or not all(p.exists() for p in src):
                    continue
                zs = [np.load(p) for p in src]
                for z in zs[1:]:
                    assert (z["pid_ival"] == zs[0]["pid_ival"]).all() and (z["pid_test"] == zs[0]["pid_test"]).all()
                meta = dict(arm=a, fold=f, seeds=seeds, stacked_from=[str(p) for p in src],
                            members=[json.loads(str(z["meta"])) for z in zs])
                np.savez_compressed(dst, pid_ival=zs[0]["pid_ival"], pid_test=zs[0]["pid_test"],
                                    p_ival=np.concatenate([z["p_ival"] for z in zs]), p_test=np.concatenate([z["p_test"] for z in zs]),
                                    meta=json.dumps(meta, default=float))
        n = len(list((att / "t144" / view / "runs").rglob("*.npz")))
        print(view, n, "stacked files", flush=True)


if __name__ == "__main__":
    att, cmd = Path(sys.argv[1]).resolve(), sys.argv[2]
    if cmd == "cpu":
        cpu(att, sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
    elif cmd == "stack":
        stack(att)
    else:
        import extra_arms_gpu
        extra_arms_gpu.main(att, sys.argv[2:])

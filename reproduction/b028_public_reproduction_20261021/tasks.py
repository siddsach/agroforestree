"""B028 task lists: phase A = seed 42 / shot seed 42 through the whole DAG, then the
PRELIMINARY view; phase B = seeds 43/44 / shot seeds 43/44, then the FINAL view (3-seed mean). Protocol unchanged.

A task is one unit of training work; array element i of a phase's CPU (or GPU) stage runs tasks
[i * chunk, (i + 1) * chunk). CPU tasks are grouped so that a task lasts >= ~10 minutes on the full pool (Sherlock
scheduler etiquette; B029 measured 1 s - 13 min per arm/fold/seed): main = every P1 CPU arm + the T136 arms of one
(fold, seed); sensitivity = every sensitivity arm and fold of one (block, seed); few-shot CPU = every CPU arm and fold of
one (k, shot seed). GPU tasks: one LoRA (arm, fold, seed), or one few-shot LoRA (arm, k, shot seed) over 5 folds.
"""
K = 5


def phases(mode, contract):
    seeds, shots = contract["protocol"]["seeds"], contract["fewshot"]["shot_seeds"]
    if mode == "smoke":  # both phases and the multi-seed merge are exercised, on one extra seed
        seeds, shots = seeds[:2], shots[:2]
    return dict(A=dict(seeds=seeds[:1], shots=shots[:1]), B=dict(seeds=seeds[1:], shots=shots[1:]))


def views(mode, contract):
    ph = phases(mode, contract)
    return {"prelim_s42": dict(seeds=ph["A"]["seeds"], shots=ph["A"]["shots"]),
            "final": dict(seeds=ph["A"]["seeds"] + ph["B"]["seeds"], shots=ph["A"]["shots"] + ph["B"]["shots"])}


def _fam(contract):
    return {f["id"]: f for f in contract["families"]}


def cpu_tasks(mode, contract, phase):
    fam, fs, ph = _fam(contract), contract["fewshot"], phases(mode, contract)[phase]
    first_seed = contract["protocol"]["seeds"][0]
    out = []
    for seed in ph["seeds"]:
        for fold in range(K):
            out.append(dict(kind="main", seed=seed, fold=fold, block=10, arms=fam["p1_main_10km"]["arms"],
                            t136_arms=fam["t136_location_sources_10km"]["arms"] +
                            (fam["t136_external_frozen_10km"]["arms"] if seed == first_seed else [])))
    for seed in ph["seeds"]:
        for b in contract["protocol"]["sensitivity_blocks_km"]:
            out.append(dict(kind="sens", seed=seed, block=b, folds=list(range(K)),
                            arms=fam[f"t133e_sensitivity_{b:g}km"]["arms"]))
    for shot in ph["shots"]:
        for k in fs["ks"]:
            out.append(dict(kind="fewshot", shot=shot, k=k, folds=list(range(K)), arms=fs["arms_cpu"]))
    return out


def gpu_tasks(mode, contract, phase):
    fam, fs, ph = _fam(contract), contract["fewshot"], phases(mode, contract)[phase]
    out = [dict(kind="lora", seed=seed, arm=arm, fold=fold, block=10)
           for seed in ph["seeds"] for arm in fam["p1_lora_10km"]["arms"] for fold in range(K)]
    out += [dict(kind="fewshot", shot=shot, k=k, folds=list(range(K)), arms=[arm])
            for shot in ph["shots"] for k in fs["ks"] for arm in fs["arms_gpu"]]
    return out


def chunk(mode, gpu):
    """Tasks per array element. Smoke tasks run on 1/8 of the pool, so they are grouped to stay >= ~10 minutes."""
    if mode == "smoke":
        return 4 if gpu else 1000
    return 1


def n_elements(n_tasks, ch):
    return (n_tasks + ch - 1) // ch

"""B028 T120: project the T124 combos evaluator's wall time at a given inner-validation size (synthetic scores).

Times combos._best (one BLAS thread, as in the pool workers) per subset size on random logits with core19-like
prevalence, multiplies by the exact number of (subset, fold) jobs, and divides by the worker count. Also times one
paired location-group bootstrap at the full pool size. Timing only; no result of this script enters any table.
Usage (inside the container): bench_combos.py --rows 2850 --workers 32 [--pool-rows 17671 --groups 5000]
"""
import argparse, itertools, json, math, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "b029_s2_reexport_20261023"))
import combos  # noqa: E402
import t133d_common as C  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=2850)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--pool-rows", type=int, default=17671)
    ap.add_argument("--groups", type=int, default=5000)
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    combos._one_thread()
    rng = np.random.default_rng(0)
    S, n = len(combos.SOURCES), a.rows
    Y = np.zeros((n, 19), int)
    Y[np.arange(n), rng.integers(0, 19, n)] = 1
    combos._G.update(C=C, Lv={0: {s: rng.normal(-3, 1.5, (n, 19)) for s in combos.SOURCES}}, Yv={0: Y})
    per_size, total = {}, 0.0
    for k in range(2, S + 1):
        subset = tuple(combos.SOURCES[:k])
        npts = len(combos.simplex(k, 0.05 if k <= 3 else 0.1))
        reps = max(1, min(npts, 300))
        grid = combos.simplex(k, 0.05 if k <= 3 else 0.1)
        X = np.stack([combos._G["Lv"][0][s] for s in subset])
        t0 = time.perf_counter()
        for w in grid[:reps]:
            C.macro_ap(Y, 1 / (1 + np.exp(-np.tensordot(w, X, 1))))
        per = (time.perf_counter() - t0) / reps
        jobs = math.comb(S, k) * combos.K
        cpu = per * npts * jobs
        per_size[k] = dict(grid_points=npts, sec_per_point=per, subsets=math.comb(S, k), cpu_seconds=cpu)
        total += cpu
    # one paired bootstrap at the full pool size (scaled from 20 replicates)
    N = a.pool_rows
    Yp = np.zeros((N, 19), int)
    Yp[np.arange(N), rng.integers(0, 19, N)] = 1
    pa, pb = rng.random((N, 19)), rng.random((N, 19))
    g = rng.integers(0, a.groups, N)
    t0 = time.perf_counter()
    C.cluster_bootstrap_delta(Yp, pa, pb, g, 20)
    boot_one = (time.perf_counter() - t0) / 20 * a.n_boot
    n_boot_jobs = 27 * 3  # pre-declared comparisons x (all, Karnataka, Rajasthan); regional rows are smaller
    out = dict(rows=n, workers=a.workers, per_size=per_size, grid_cpu_seconds=total,
               grid_wall_seconds=total / a.workers, boot_job_seconds=boot_one,
               boot_wall_seconds_upper=boot_one * math.ceil(n_boot_jobs / a.workers),
               projected_wall_seconds=total / a.workers + boot_one * math.ceil(n_boot_jobs / a.workers))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

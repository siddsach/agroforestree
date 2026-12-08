"""B028 rerun-tolerance check (release_contract.json acceptance.rerun_tolerance, declared 2026-10-27 before any training).

Usage: rerun_tolerance_check.py B028_VIEW_T133E_DIR B029_T133E_DIR OUT_PREFIX
Verifies the B029 reference tables against the contract SHA256s, then compares every arm / fusion row present in both
(pooled macro AP, tolerance 0.003) and every paired delta present in both (same sign and overlapping 95% CI).
Writes OUT_PREFIX_arms.csv, OUT_PREFIX_deltas.csv and OUT_PREFIX.json (verdict). Pure csv/hashlib; no training.
"""
import csv, hashlib, json, sys
from pathlib import Path

TOL = 0.003
PAIRS = [("eval_10km", "eval_10km"), ("eval_10km_ps", "eval_10km"), ("eval_1km", "eval_1km"), ("eval_5km", "eval_5km"),
         ("eval_15km", "eval_15km"), ("t136/eval_10km", "t136/eval_10km")]


def rd(p, key):
    return {tuple(r.get(k, "") for k in key): r for r in csv.DictReader(open(p))}  # T136 tables have no 'comparison'



def main():
    b028, b029, out = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    here = Path(__file__).resolve().parent
    ref = json.load(open(here / "release_contract.json"))["reference_results"]["sha256"]
    bad_hash = [f"{ev}/{fn}" for ev, fs in ref.items() for fn, h in fs.items()
                if hashlib.sha256(open(b029 / ev / fn, "rb").read()).hexdigest() != h]
    arms, deltas = [], []
    for x, f in PAIRS:
        a, b = rd(b029 / x / "arms_pooled.csv", ["arm"]), rd(b028 / f / "arms_pooled.csv", ["arm"])
        for k, r in a.items():
            if k in b:
                d = float(b[k]["pooled_all"]) - float(r["pooled_all"])
                arms.append(dict(b029_table=x, arm=k[0], b029=float(r["pooled_all"]), b028=float(b[k]["pooled_all"]),
                                 diff=d, within_tolerance=abs(d) <= TOL, kind="fusion" if "+" in k[0] else "single"))
        key = ["a", "b", "comparison", "region"]
        pa, pb = rd(b029 / x / "paired_deltas.csv", key), rd(b028 / f / "paired_deltas.csv", key)
        for k, r in pa.items():
            if k in pb:
                s = pb[k]
                same = (float(r["delta"]) > 0) == (float(s["delta"]) > 0)
                ov = not (float(s["ci_hi"]) < float(r["ci_lo"]) or float(r["ci_hi"]) < float(s["ci_lo"]))
                deltas.append(dict(b029_table=x, a=k[0], b=k[1], comparison=k[2], region=k[3], b029_delta=float(r["delta"]),
                                   b029_ci=f"[{float(r['ci_lo']):+.4f}, {float(r['ci_hi']):+.4f}]", b028_delta=float(s["delta"]),
                                   b028_ci=f"[{float(s['ci_lo']):+.4f}, {float(s['ci_hi']):+.4f}]", same_sign=same, ci_overlap=ov))
    for name, rows in (("arms", arms), ("deltas", deltas)):
        with open(f"{out}_{name}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
    over = [r for r in arms if not r["within_tolerance"]]
    dfail = [r for r in deltas if not (r["same_sign"] and r["ci_overlap"])]
    verdict = dict(reference_hashes_ok=not bad_hash, bad_hashes=bad_hash, rows_compared=len(arms), rows_over_tolerance=len(over),
                   max_abs_diff=max(abs(r["diff"]) for r in arms), deltas_compared=len(deltas), delta_failures=len(dfail),
                   pass_=not bad_hash and not over and not dfail, tolerance=TOL)
    json.dump(verdict, open(f"{out}.json", "w"), indent=1)
    print(json.dumps(verdict, indent=1))


if __name__ == "__main__":
    main()

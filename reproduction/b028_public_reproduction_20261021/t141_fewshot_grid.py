"""B028 T141 half-decade few-shot grid + scaling-law fit (declared before running).

Usage (container):
  t141_fewshot_grid.py ATTEMPT train K SHOT --arms a,b [--folds 0,1,...]   P2 protocol (fewshot.train) into
                                                                           ATTEMPT/t141/fewshot/k{K}/shot{SHOT}/fold{F}/
  t141_fewshot_grid.py ATTEMPT fit OUT_DIR                                 curves (8 points), flags, fits, validation
Existing few-shot outputs (k = 1/10/100 under data/t133e/fewshot) are only read.
"""
import argparse, json, os, sys
from pathlib import Path

import numpy as np

NEW_KS = [3, 30, 300, 1000]
ALL_KS = [1, 3, 10, 30, 100, 300, 1000]
ARMS = ["gsv_lora", "s2_tcnn", "ps_tcnn", "lsinr"]


def setup(att):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import midfusion as MF
    prov, inp, C, E = MF.setup(att)  # the attempt's data tree (same environment as b028_stage)
    E.FEATS["presto"] = f"{E.OUT}/features_presto/presto_2022_2023.npz"  # T146: as b028_stage.py
    E.FEATS["tessera"] = f"{E.OUT}/tessera_v1.0_2024_pool.npz"
    E.ARMS["presto_xgb"] = ("xgb", ["presto"], False)
    E.ARMS["tessera_xgb"] = ("xgb", ["tessera"], False)
    return prov, inp, C, E


def train(a):
    att = Path(a.att).resolve()
    prov, inp, C, E = setup(att)
    import fewshot
    folds = [int(f) for f in a.folds.split(",")] if a.folds else list(range(5))
    fewshot.train(E, C, a.k, a.shot, a.arms.split(","), folds, str(inp), {"gsv_lora": "gsv"},
                  out_root=str(att / "t141" / "fewshot"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("att"); sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train"); t.add_argument("k", type=int); t.add_argument("shot", type=int)
    t.add_argument("--arms", default=",".join(ARMS)); t.add_argument("--folds", default="")
    f = sub.add_parser("fit"); f.add_argument("out")
    f.add_argument("--arms", default="", help="subset of arms (default all, incl. gsv_lora)")
    f.add_argument("--ks", default="", help="subset of budgets (T147 preliminary curves)")
    f.add_argument("--curves-only", action="store_true")
    a = ap.parse_args()
    if a.cmd == "train":
        assert a.k in NEW_KS, "T141 trains only the new k values; k = 1/10/100 are read from the P2 runs"
        train(a)
    else:
        import t141_fit
        t141_fit.fit(Path(a.att).resolve(), Path(a.out), setup, [x for x in a.arms.split(",") if x] or None,
                     [int(x) for x in a.ks.split(",") if x] or None, a.curves_only)


if __name__ == "__main__":
    main()

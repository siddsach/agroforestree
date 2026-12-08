#!/usr/bin/env bash
#SBATCH --job-name=b029-t133e-inputs
#SBATCH --partition=serc
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023/t133e/logs/inputs-%j.out
# B029 T133e inputs for the whole blocked-CV pool (seed-42 train + val + test manifests = 17,671 pixels):
# deterministic-tie S2 f1-f4 (f4 = Stage 2 S2 input), S1 semi-monthly, AlphaEarth 2022-2024 annual embeddings.
# Featurization only; no labels are read and nothing is trained here.
set -euo pipefail
REPO=/scratch/groups/dlobell/siddsach/agroforestree_experiments/SpeciesMapping
DATA=/scratch/groups/dlobell/siddsach/data/speciesmapping_s2_reexport_20261023
MAN=/scratch/groups/dlobell/siddsach/data/speciesmapping_location_prior_20260818/manifests
CODE=$REPO/reproduction/b029_s2_reexport_20261023
OUT=$DATA/t133e
(cd "$REPO" && git rev-parse HEAD) > $OUT/logs/code_commit_inputs_${SLURM_JOB_ID}.txt
ml python/3.12
cd $CODE
python3 t133_featurize.py $DATA $MAN $OUT/features --source ee --ee-table t129e/release_s2/s2_ee_rows.parquet \
  --deterministic-ties --splits train val test --workers 8
python3 t133e_featurize_s1.py $DATA $MAN $OUT/features_s1 --workers 8
python3 - <<EOF
import pandas as pd
m = pd.concat([pd.read_csv(f"$MAN/target_seed42_{s}.csv", usecols=["pixel_id"]) for s in ["train", "val", "test"]])
px = pd.read_csv("$DATA/inputs/pixels_b029_ee.csv")
px = px[px.pixel_id.isin(m.pixel_id)]
assert len(px) == m.pixel_id.nunique(), (len(px), m.pixel_id.nunique())
px[["pixel_id", "lon", "lat"]].to_csv("$OUT/pixels_pool.csv", index=False)
EOF
python3 t133d_alphaearth.py $OUT/pixels_pool.csv $OUT/alphaearth_pool.npz --years 2022 2023 2024
# consistency: the train+val rows must equal the T133d inputs
python3 - <<EOF
import numpy as np
def load(p, k):
    z = np.load(p, allow_pickle=True); return dict(zip(z["pixel_ids"].astype(str), z[k]))
for new, old, k in [("$OUT/features/f4_semimonth.npz", "$DATA/t133d/features_dt/f4_semimonth.npz", "series"),
                    ("$OUT/alphaearth_pool.npz", "$DATA/t133d/alphaearth_seed42_trainval.npz", "xgb")]:
    a, b = load(new, k), load(old, k)
    d = max(float(np.nanmax(np.abs(a[p] - b[p]))) if not np.isnan(b[p]).all() else 0.0 for p in b)
    print(new, "trainval pixels", len(b), "max abs diff vs T133d", d)
EOF

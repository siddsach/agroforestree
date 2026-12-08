#!/usr/bin/env bash
# Source in a Slurm allocation. Module-backed runtime for the Plain-DETR runners and scoring.
# Do not pipe these module commands: a pipeline runs them in a subshell.
module purge
module load math
module load py-pytorch/2.4.1_py312 py-torchvision/0.19.1_py312 py-timm/1.0.12_py312 py-scipy/1.12.0_py312
DET_ENV="${DET_ENV:-$GROUP_HOME/siddsach/envs/treeshift-detection-20261117-py312}"
source "$DET_ENV/bin/activate"
# torchrun from the module keeps the module interpreter in its shebang; expose the overlay explicitly.
export PYTHONPATH="$DET_ENV/lib/python3.12/site-packages${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
export HF_HOME="$SCRATCH/treeshift-hf-cache"
export XDG_CACHE_HOME="$SCRATCH/treeshift-xdg-cache"
export WANDB_MODE=disabled

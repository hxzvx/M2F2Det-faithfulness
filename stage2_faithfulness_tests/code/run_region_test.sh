#!/bin/bash
#SBATCH -J region_test
#SBATCH -p gpu
#SBATCH --account=acc-oarif
#SBATCH --qos=gpu-qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=15G
#SBATCH --time=05:00:00
#SBATCH -o %x_%j.log
# Submit from the M2F2_Det repository folder:  sbatch run_region_test.sh
# The log file (%x_%j.log) appears in that folder. Change --account if yours is different.

cd "$SLURM_SUBMIT_DIR"
source ./config.sh
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
export HF_HOME="$HF_CACHE"
export PYTHONPATH="$(pwd):$PYTHONPATH"
export PYTHONUNBUFFERED=1

# Region-removal test (~1.5 h). Needs utils/weights/big-lama.pt and outputs/causal/regions.npz. Resumable.
python region_test.py

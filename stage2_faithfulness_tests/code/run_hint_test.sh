#!/bin/bash
#SBATCH -J hint_test
#SBATCH -p gpu
#SBATCH --account=acc-oarif
#SBATCH --qos=gpu-qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=15G
#SBATCH --time=03:00:00
#SBATCH -o %x_%j.log
# Submit from the M2F2_Det repository folder:  sbatch run_hint_test.sh
# The log file (%x_%j.log) appears in that folder. Change --account if yours is different.

cd "$SLURM_SUBMIT_DIR"
source ./config.sh
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
export HF_HOME="$HF_CACHE"
export PYTHONPATH="$(pwd):$PYTHONPATH"
export PYTHONUNBUFFERED=1

# Suggested-answer test: 144 images x 3 conditions x 2 word orders = 864 queries (~1 h). Resumable.
python hint_test.py
python hint_test_score.py --cf outputs/DDVQA/DDVQA_cf2_c40.jsonl --out outputs/DDVQA/hint_test

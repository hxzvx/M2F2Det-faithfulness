#!/bin/bash
#SBATCH -J hint_test_v1
#SBATCH -p gpu
#SBATCH --account=acc-oarif
#SBATCH --qos=gpu-qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=15G
#SBATCH --time=08:00:00
#SBATCH -o %x_%j.log
# Submit from the M2F2_Det repository folder:  sbatch run_hint_test_v1.sh
# The log file (%x_%j.log) appears in that folder. Change --account if yours is different.

cd "$SLURM_SUBMIT_DIR"
source ./config.sh
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
export HF_HOME="$HF_CACHE"
export PYTHONPATH="$(pwd):$PYTHONPATH"
export PYTHONUNBUFFERED=1

# First version of the hint test (ablation only, ~3-4 h). Copy hint_test_v1*.py to the repo folder first.
python hint_test_v1.py
python hint_test_v1_score.py --orig outputs/DDVQA/DDVQA_exp_c40.jsonl --cf outputs/DDVQA/DDVQA_cf_c40.jsonl --out outputs/DDVQA/cf_results.json

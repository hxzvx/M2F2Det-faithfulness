#!/bin/bash
#SBATCH -J baseline_exp
#SBATCH -p gpu
#SBATCH --account=acc-oarif
#SBATCH --qos=gpu-qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=15G
#SBATCH --time=06:00:00
#SBATCH -o %x_%j.log
# Submit from the M2F2_Det repository folder:  sbatch run_baseline_exp.sh
# The log file (%x_%j.log) appears in that folder. Change --account if yours is different.

cd "$SLURM_SUBMIT_DIR"
source ./config.sh
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
export HF_HOME="$HF_CACHE"
export PYTHONPATH="$(pwd):$PYTHONPATH"
export PYTHONUNBUFFERED=1

# Reproduction, step 1: the authors' explanation run (their llava/serve/cli_DDVQA_exp.py).
# Their script APPENDS to outputs/DDVQA/DDVQA_exp_c40.jsonl, so the file must not exist before the run.
OUT=outputs/DDVQA/DDVQA_exp_c40.jsonl
if [ -e "$OUT" ]; then echo "$OUT exists. Move it away first (see README step 1)."; exit 1; fi
mkdir -p outputs/DDVQA
python -m llava.serve.cli_DDVQA_exp --model-path ./checkpoints/llava-v1.5-7b-M2F2-Det
python check_outputs.py --exp "$OUT"

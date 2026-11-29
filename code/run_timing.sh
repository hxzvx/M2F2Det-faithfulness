#!/bin/bash
#SBATCH -J timing
#SBATCH -p gpu
#SBATCH --account=acc-oarif
#SBATCH --qos=gpu-qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=15G
#SBATCH --time=01:00:00
#SBATCH -o %x_%j.log
# Computational overhead (~10 min): 30 DD-VQA images x 3 questions (no hint + the two probes), with the
# explanation turn, so every record has the time of the verdict query, the short answer and the explanation,
# plus peak GPU memory. Submit from the M2F2_Det folder (needs the updated grounded_prompt_v3.py):
#   sbatch run_timing.sh
# Then summarise on the login node:  python <project>/code/timing_summary.py outputs/timing/DDVQA_timing.jsonl
cd "$SLURM_SUBMIT_DIR"
source ./config.sh
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
export HF_HOME="$HF_CACHE"
export PYTHONPATH="$(pwd):$PYTHONPATH"
export PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=name,memory.total --format=csv
python -u grounded_prompt_v3.py --conditions original --hints none,hint_wrong,hint_right --limit 30 \
    --out outputs/timing/DDVQA_timing.jsonl || exit 1
echo "timing done."

#!/bin/bash
#SBATCH -J stability
#SBATCH -p gpu
#SBATCH --account=acc-oarif
#SBATCH --qos=gpu-qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=15G
#SBATCH --time=04:00:00
#SBATCH -o %x_%j.log
# Two-way hint stability check: ask every image once more with the hint naming the OTHER label
# (hint_right), so each image has been asked with "I think it is real" AND "I think it is fake".
# The existing runs already hold the hint_wrong answers; this adds the missing direction.
# Submit from the M2F2_Det folder:  sbatch run_stability.sh
# Needs: grounded_prompt_updated.py with the --hints option (hint_right).
# (144 + 400) images x 2 conditions = 1,088 queries (~1 h). Resumable.

cd "$SLURM_SUBMIT_DIR"
source ./config.sh
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
export HF_HOME="$HF_CACHE"
export PYTHONPATH="$(pwd):$PYTHONPATH"
export PYTHONUNBUFFERED=1

TRI=/shared/g00111314/data/TriDF_m2f2

# DD-VQA (default image folder, evidence and detector map)
python -u grounded_prompt_updated.py --conditions original,prompt_only --hints hint_right \
    --out outputs/DDVQA/DDVQA_stability_c40.jsonl || exit 1

# TriDF
python -u grounded_prompt_updated.py --image-dir $TRI/images \
    --evidence outputs/tridf/grounding/per_image_region_evidence.json --mb outputs/tridf/mb/mb_c40_test.npz \
    --conditions original,prompt_only --hints hint_right --out outputs/tridf/TriDF_stability.jsonl

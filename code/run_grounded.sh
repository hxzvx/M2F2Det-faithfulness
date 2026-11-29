#!/bin/bash
#SBATCH -J grounded
#SBATCH -p gpu
#SBATCH --account=acc-oarif
#SBATCH --qos=gpu-qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=15G
#SBATCH --time=06:00:00
#SBATCH -o %x_%j.log
# Submit from the M2F2_Det repository folder:  sbatch run_grounded.sh
# If sbatch says "Memory specification can not be satisfied", delete the --mem line above.
# Needs (copied once from the project's results/ folder):
#   outputs/grounding/per_image_region_evidence.json   and   outputs/mb/mb_c40_test.npz

cd "$SLURM_SUBMIT_DIR"
source ./config.sh
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
export HF_HOME="$HF_CACHE"
export PYTHONPATH="$(pwd):$PYTHONPATH"
export PYTHONUNBUFFERED=1

# Detector-grounded prompting: 144 images x 5 conditions x 2 hint settings = 1,440 queries (~3 h).
# Resumable: if the job hits its time limit, submit it again and it continues.
python -u grounded_prompt.py

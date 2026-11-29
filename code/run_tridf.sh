#!/bin/bash
#SBATCH -J tridf
#SBATCH -p gpu
#SBATCH --account=acc-oarif
#SBATCH --qos=gpu-qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=15G
#SBATCH --time=08:00:00
#SBATCH -o %x_%j.log
# TriDF run (no training): 400 prepared images from tridf_prepare.py.
# Submit from the M2F2_Det repository folder:  sbatch run_tridf.sh
# Needs in that folder: config.sh, detector_map_extract.py, grounded_prompt.py (the version with --conditions).
# Resumable: each step skips itself if its output already exists, and step 3 continues where it stopped.

cd "$SLURM_SUBMIT_DIR"
source ./config.sh
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
export HF_HOME="$HF_CACHE"
export PYTHONPATH="$(pwd):$PYTHONPATH"
export PYTHONUNBUFFERED=1

TRI=/shared/g00111314/data/TriDF_m2f2
CODE=/shared/g00111314/projects/M2F2Det_faithfulness_project/code
VENV_PY=/shared/g00111314/envs/mlr512/bin/python
OUT=outputs/tridf
mkdir -p $OUT

# Step 1: detector forgery map M_b and detector probability for each image (~15-30 min).
if [ ! -f $OUT/mb/mb_c40_test.npz ]; then
  python detector_map_extract.py --image-dir $TRI/images --out-dir $OUT/mb || exit 1
fi

# Step 2: face landmarks -> evidence per face part (CPU, a few minutes). Uses our own venv (ai-edge-litert).
if [ ! -f $OUT/grounding/per_image_region_evidence.json ]; then
  module load ml/gpu 2>/dev/null
  $VENV_PY $CODE/landmarks_grounding.py --mb $OUT/mb/mb_c40_test.npz --exp $TRI/tridf_annotations_exp.jsonl \
      --images $TRI/images --landmark-model $CODE/face_landmark.tflite --out $OUT/grounding || exit 1
fi

# Step 3: original vs grounded vs other_regions, each with and without the wrong hint.
# 400 images x 3 conditions x 2 hint settings = 2,400 queries (~3 h).
python -u grounded_prompt.py --image-dir $TRI/images \
    --evidence $OUT/grounding/per_image_region_evidence.json --mb $OUT/mb/mb_c40_test.npz \
    --out $OUT/TriDF_grounded.jsonl --conditions original,other_regions,grounded

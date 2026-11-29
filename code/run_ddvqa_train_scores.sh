#!/bin/bash
#SBATCH -J ddvqa_train
#SBATCH -p gpu
#SBATCH --account=acc-oarif
#SBATCH --qos=gpu-qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH -o %x_%j.log
# Stronger training data for extension 1+2 (GPU ~1.5-2.5 h): score 300 real + 300 fake DD-VQA TRAINING-split
# images (no video shared with the test set) with the same pipeline as the test images - M2F2-Det detector head,
# the two fixed probes + no-hint question (no explanation turn), Effort and GenD - then retrain learned_fusion.py
# on them and test once on the untouched 144 test images. Resumable: finished steps are skipped.
# Submit from the M2F2_Det folder:
#   cp /shared/g00111314/projects/M2F2Det_faithfulness_project/code/{make_ddvqa_train_subset.py,run_ddvqa_train_scores.sh} .
#   sbatch run_ddvqa_train_scores.sh
# Writes outputs/ddvqa_train/, <project>/results/ddvqa_train/ and <project>/results/learned_fusion_trainsplit/.
cd "$SLURM_SUBMIT_DIR"
source ./config.sh
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
export HF_HOME="$HF_CACHE"
export PYTHONPATH="$(pwd):$PYTHONPATH"
export PYTHONUNBUFFERED=1
CODE=/shared/g00111314/projects/M2F2Det_faithfulness_project/code
RES=/shared/g00111314/projects/M2F2Det_faithfulness_project/results
VENV_PY=/shared/g00111314/envs/mlr512/bin/python
GEND_PY=/shared/g00111314/envs/gend/bin/python
TRAIN_SRC=utils/DDVQA_images/c40/train
OUT=outputs/ddvqa_train
IMG=$OUT/images
echo "DD-VQA image folders:"; ls utils/DDVQA_images/c40/
[ -d "$TRAIN_SRC" ] || { echo "STOP: no $TRAIN_SRC folder, so there is no training split to score."; exit 1; }
mkdir -p $OUT $RES/ddvqa_train

# 1. class-balanced subset (symlinks)
[ -d $IMG ] || python make_ddvqa_train_subset.py --src $TRAIN_SRC --test utils/DDVQA_images/c40/test \
    --per-class 300 --out $IMG || exit 1
# 2. M2F2-Det detector head + forgery map
[ -f $OUT/mb/mb_c40_test.npz ] || python detector_map_extract.py --image-dir $IMG --out-dir $OUT/mb || exit 1
# 3. landmarks -> per-part evidence (needed by the prompt script's input check; no region labels)
if [ ! -f $OUT/grounding/per_image_region_evidence.json ]; then
  : > $OUT/no_annotations.jsonl
  module load ml/gpu 2>/dev/null
  $VENV_PY $CODE/landmarks_grounding.py --mb $OUT/mb/mb_c40_test.npz --exp $OUT/no_annotations.jsonl \
      --images $IMG --landmark-model $CODE/face_landmark.tflite --out $OUT/grounding || exit 1
  # keep only images that have evidence (faces the landmark model found)
  python - <<PY
import json, os
ev = {r['image'] for r in json.load(open('$OUT/grounding/per_image_region_evidence.json'))}
gone = [f for f in os.listdir('$IMG') if f not in ev]
for f in gone: os.remove(os.path.join('$IMG', f))
print('images without landmarks removed:', len(gone))
PY
fi
# 4. explainer: no hint + the two fixed probes, no explanation turn (~1 h)
python -u grounded_prompt_v3.py --image-dir $IMG --evidence $OUT/grounding/per_image_region_evidence.json \
    --mb $OUT/mb/mb_c40_test.npz --conditions original --hints none,hint_wrong,hint_right --skip-explanation \
    --out $OUT/DDVQA_train_run.jsonl || exit 1
conda deactivate
module load ml/gpu 2>/dev/null
# 5. Effort and GenD on the same images
E=/shared/g00111314/projects/Effort-AIGI-Detection/DeepfakeBench
[ -f $RES/ddvqa_train/effort_DDVQA_train.json ] || $VENV_PY $CODE/effort_score.py --effort-root $E \
    --weights $E/training/weights/effort_ffpp.pth --landmarks $E/preprocessing/shape_predictor_81_face_landmarks.dat \
    --images $IMG --out $RES/ddvqa_train/effort_DDVQA_train.json || exit 1
[ -f $RES/ddvqa_train/gend_DDVQA_train.json ] || HF_HOME=/shared/g00111314/hf_cache $GEND_PY $CODE/gend_score.py \
    --gend-root /shared/g00111314/projects/GenD --images $IMG --out $RES/ddvqa_train/gend_DDVQA_train.json || exit 1
# 6. retrain the learned gate / fusion on the training split, test on the 144 test images and transfer
M=$(pwd)/outputs
cd $CODE
spec () { echo "$1|main=$2|stab=$3|refs=effort=$4;gend=$5$6"; }
$VENV_PY -u learned_fusion.py \
  --source "$(spec DDVQA $M/DDVQA/DDVQA_grounded_c40.jsonl $M/DDVQA/DDVQA_stability_c40.jsonl ../results/effort/effort_DDVQA.json ../results/gend/gend_DDVQA.json '|grouped')" \
  --train-extra "$(spec DDVQAtrain $M/ddvqa_train/DDVQA_train_run.jsonl $M/ddvqa_train/DDVQA_train_run.jsonl $RES/ddvqa_train/effort_DDVQA_train.json $RES/ddvqa_train/gend_DDVQA_train.json '|grouped')" \
  --target "$(spec TriDF $M/tridf/TriDF_grounded.jsonl $M/tridf/TriDF_stability.jsonl ../results/effort/effort_TriDF_ours.json ../results/gend/gend_TriDF_ours.json)" \
  --target "$(spec CelebDF $M/celebdf/CelebDF_run.jsonl $M/celebdf/CelebDF_run.jsonl ../results/effort/effort_CelebDF.json ../results/gend/gend_CelebDF.json)" \
  --out ../results/learned_fusion_trainsplit || exit 1
echo "ddvqa_train done: send me results/learned_fusion_trainsplit/learned_fusion_summary.txt"

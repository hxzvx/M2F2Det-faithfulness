#!/bin/bash
#SBATCH -J clip_probe
#SBATCH -p gpu
#SBATCH --account=acc-oarif
#SBATCH --qos=gpu-qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:30:00
#SBATCH -o %x_%j.log
# Training extension 6 (GPU ~10-20 min, then CPU ~3 min): a trained image-only referee
# (linear head on frozen CLIP ViT-L/14 embeddings), trained on DD-VQA, tested on TriDF and Celeb-DF vs Effort.
# Uses up to 1,000 real + 1,000 fake DD-VQA TRAINING-split images if that folder exists (no video shared with the
# test set); otherwise cross-validation on the 144 test images.
# Submit from the M2F2_Det folder:
#   cp /shared/g00111314/projects/M2F2Det_faithfulness_project/code/{clip_extract.py,make_ddvqa_train_subset.py,run_clip_probe.sh} .
#   sbatch run_clip_probe.sh
# Writes outputs/clip/ and <project>/results/clip_probe/ (new files only).
cd "$SLURM_SUBMIT_DIR"
source ./config.sh
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
export HF_HOME="$HF_CACHE"
export PYTHONUNBUFFERED=1
CODE=/shared/g00111314/projects/M2F2Det_faithfulness_project/code
VENV_PY=/shared/g00111314/envs/mlr512/bin/python
TRAIN_SRC=utils/DDVQA_images/c40/train
echo "DD-VQA image folders:"; ls utils/DDVQA_images/c40/
SETS="--set DDVQA=utils/DDVQA_images/c40/test --set TriDF=/shared/g00111314/data/TriDF_m2f2/images --set CelebDF=/shared/g00111314/data/CelebDF_m2f2/images"
if [ -d "$TRAIN_SRC" ]; then
  python make_ddvqa_train_subset.py --src $TRAIN_SRC --test utils/DDVQA_images/c40/test --per-class 1000 \
      --out outputs/clip/ddvqa_train_images || exit 1
  SETS="$SETS --set DDVQAtrain=outputs/clip/ddvqa_train_images"
else
  echo "no $TRAIN_SRC folder: the probe will use cross-validation on the 144 test images"
fi
python -u clip_extract.py --out-dir outputs/clip $SETS || exit 1
conda deactivate
module load ml/gpu 2>/dev/null
O=$(pwd)/outputs/clip
cd $CODE
TRAIN_ARG=""
[ -f $O/clip_DDVQAtrain.npz ] && TRAIN_ARG="--train DDVQAtrain=$O/clip_DDVQAtrain.npz"
$VENV_PY -u clip_probe.py --source DDVQA=$O/clip_DDVQA.npz $TRAIN_ARG \
    --target TriDF=$O/clip_TriDF.npz --target CelebDF=$O/clip_CelebDF.npz \
    --effort DDVQA=../results/effort/effort_DDVQA.json --effort TriDF=../results/effort/effort_TriDF_ours.json \
    --effort CelebDF=../results/effort/effort_CelebDF.json --out ../results/clip_probe || exit 1
echo "clip_probe done: send me results/clip_probe/clip_probe_summary.txt and clip_probe_curves.png"

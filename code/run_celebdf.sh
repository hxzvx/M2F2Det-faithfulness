#!/bin/bash
#SBATCH -J celebdf
#SBATCH -p gpu
#SBATCH --account=acc-oarif
#SBATCH --qos=gpu-qos
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=15G
#SBATCH --time=06:00:00
#SBATCH -o %x_%j.log
# Celeb-DF test subset (from celebdf_prepare.py): the same pipeline as TriDF, settings fixed in advance.
# Submit from the M2F2_Det folder:  sbatch run_celebdf.sh
# Needs in that folder: config.sh, detector_map_extract.py, grounded_prompt_updated_v2.py
# Resumable: finished steps are skipped; step 3 continues where it stopped.

cd "$SLURM_SUBMIT_DIR"
source ./config.sh
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$CONDA_ENV"
export HF_HOME="$HF_CACHE"
export PYTHONPATH="$(pwd):$PYTHONPATH"
export PYTHONUNBUFFERED=1

D=/shared/g00111314/data/CelebDF_m2f2
CODE=/shared/g00111314/projects/M2F2Det_faithfulness_project/code
VENV_PY=/shared/g00111314/envs/mlr512/bin/python
OUT=outputs/celebdf
mkdir -p $OUT

# 1. M2F2-Det detector map and probability (~10-20 min)
if [ ! -f $OUT/mb/mb_c40_test.npz ]; then
  python detector_map_extract.py --image-dir $D/images --out-dir $OUT/mb || exit 1
fi

# 2. face landmarks -> per-part evidence (Celeb-DF has no region labels: empty annotation file)
if [ ! -f $OUT/grounding/per_image_region_evidence.json ]; then
  : > $D/no_annotations.jsonl
  module load ml/gpu 2>/dev/null
  $VENV_PY $CODE/landmarks_grounding.py --mb $OUT/mb/mb_c40_test.npz --exp $D/no_annotations.jsonl \
      --images $D/images --landmark-model $CODE/face_landmark.tflite --out $OUT/grounding || exit 1
fi

# 3. explainer: original prompt, no hint + wrong hint + opposite hint (for the stability check)
#    ~400 images x 3 = ~1,200 queries (~1.5 h)
python -u grounded_prompt_updated_v2.py --image-dir $D/images \
    --evidence $OUT/grounding/per_image_region_evidence.json --mb $OUT/mb/mb_c40_test.npz \
    --conditions original --hints none,hint_wrong,hint_right --out $OUT/CelebDF_run.jsonl || exit 1

# 4. Effort detector on the same images (~5 min)
conda deactivate
module load ml/gpu
source /shared/g00111314/envs/mlr512/bin/activate
E=/shared/g00111314/projects/Effort-AIGI-Detection/DeepfakeBench
cd $CODE
python effort_score.py --effort-root $E --weights $E/training/weights/effort_ffpp.pth \
    --landmarks $E/preprocessing/shape_predictor_81_face_landmarks.dat \
    --images $D/images --out ../results/effort/effort_CelebDF.json
echo "Celeb-DF done."
